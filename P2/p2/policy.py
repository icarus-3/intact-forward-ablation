"""Matched visual baselines. Only the public model's native input structure differs."""

from types import SimpleNamespace as NS
import numpy as np
import torch
from torch import nn
from upstream import implementation, locked
from common import harray


# All networks consume the same 112-square head frame, retrieved goal and five 14-D commands.
def config(family, warm=False, steps=16):
    image = NS(shape=(3, 112, 112))
    shared = dict(
        robot_state_feature=NS(shape=(70,)),
        action_feature=NS(shape=(14,)),
        n_obs_steps=1,
        env_state_feature=None,
        image_features={"current": image, "goal": image},
        n_action_steps=5,
        vision_backbone="resnet18",
        pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1" if warm else None,
    )
    if family == "act":
        if warm:
            locked("resnet18")
        return NS(
            **shared,
            chunk_size=35,
            replace_final_stride_with_dilation=False,
            pre_norm=False,
            dim_model=512,
            n_heads=8,
            dim_feedforward=3200,
            feedforward_activation="relu",
            n_encoder_layers=4,
            n_decoder_layers=1,
            use_vae=True,
            latent_dim=32,
            n_vae_encoder_layers=4,
            dropout=0.1,
            kl_weight=10.0,
            temporal_ensemble_coeff=None,
        )
    assert family == "diffusion" and not warm and 1 <= steps <= 100
    return NS(
        **shared,
        horizon=16,
        crop_shape=None,
        crop_is_random=False,
        use_group_norm=True,
        spatial_softmax_num_keypoints=32,
        use_separate_rgb_encoder_per_camera=False,
        down_dims=(128, 256, 512),
        kernel_size=5,
        n_groups=8,
        diffusion_step_embed_dim=128,
        use_film_scale_modulation=True,
        noise_scheduler_type="DDIM",
        num_train_timesteps=100,
        beta_schedule="squaredcos_cap_v2",
        beta_start=0.0001,
        beta_end=0.02,
        prediction_type="epsilon",
        clip_sample=True,
        clip_sample_range=1.0,
        num_inference_steps=steps,
        do_mask_loss_for_padding=True,
    )


def limits(z):
    # Last action index (exclusive) for each possible frame of a demonstration.
    idx = z["index"]
    g = z["group"]
    groups, start, count = np.unique(g, return_index=True, return_counts=True)
    assert np.array_equal(groups, np.arange(len(groups)))
    begin = idx[start]
    end = begin + count + 34
    assert np.array_equal(begin[1:], end[:-1] + 1) and begin[0] == 0 and end[-1] + 1 == len(z["rgb"])
    assert np.array_equal(idx, np.concatenate([np.arange(i, j - 34) for i, j in zip(begin, end)]))
    assert np.all(np.isin(z["goal"], end))
    return begin, end


def scale(z, family, kind):
    begin, end = limits(z)
    starts = np.concatenate([np.arange(s, e - 4) for s, e in zip(begin, end)])
    c = z["commands"]
    low, high = z["low"], z["high"]
    if family == "act":
        hshift = z["mean"]
        hwidth = z["std"]
    else:
        hshift = (low + high) / 2
        hwidth = np.maximum((high - low) / 2, 1.0e-4)
    if kind == "absolute":
        offset, width = hshift, hwidth
    else:
        # Learn five-action increments relative to the last command of each corresponding block.
        assert kind == "relative"
        delta = c[starts, 5:] - c[starts, 4:5]
        offset = np.zeros_like(hshift)
        width = z["delta_std"] if family == "act" else np.abs(delta).max((0, 1)).clip(min=0.001)
    return {
        k: v.tolist()
        for k, v in dict(hshift=hshift, hwidth=hwidth, offset=offset, width=width, low=low, high=high).items()
    }


def minibatches(z, permutations, seed):
    # The same 35-step windows as B/D. Draw one of their seven decision ticks uniformly.
    offset = np.random.default_rng(seed + 605843).integers(0, 7, size=permutations.shape) * 5
    _, end = limits(z)
    idx = z["index"][permutations] + offset
    stop = end[z["group"][permutations]]
    goals = z["goal"][permutations]
    assert (idx + 5 <= stop).all()
    return idx, stop, goals, harray(offset)


class Learner(nn.Module):
    def __init__(self, family, kind, stats, warm=False, ddim_steps=16):
        super().__init__()
        self.family = family
        self.kind = kind
        module = implementation(family)
        c = self.cfg = config(family, warm, ddim_steps)
        self.act = family == "act"
        self.horizon = c.chunk_size if self.act else c.horizon
        self.model = module.ACT(c) if self.act else module.DiffusionModel(c)
        for k, v in stats.items():
            self.register_buffer(k, torch.tensor(v, dtype=torch.float32))
        self.register_buffer("mean_rgb", torch.tensor([0.485, 0.456, 0.406])[:, None, None])
        self.register_buffer("std_rgb", torch.tensor([0.229, 0.224, 0.225])[:, None, None])

    def inputs(self, images, prev):
        # B, 2, H, W, C and B, 5, 14
        x = (images.permute(0, 1, 4, 2, 3).contiguous().float() / 255 - self.mean_rgb) / self.std_rgb
        h = ((prev - self.hshift) / self.hwidth).flatten(1)
        return {
            "observation.images": [x[:, 0], x[:, 1]] if self.act else x[:, None],
            "observation.state": h if self.act else h[:, None],
        }

    def loss(self, images, prev, actions, pad):
        batch = self.inputs(images, prev)
        if self.kind == "relative":
            # The kth five-command block uses the previous block's last command as base.
            anchor = torch.cat([prev[:, -1:], actions[:, 4::5]], 1)
            actions = actions - anchor.repeat_interleave(5, dim=1)[:, : self.horizon]
        target = (actions - self.offset) / self.width
        batch["action"] = torch.where(pad[..., None], 0.0, target) if self.act else target
        batch["action_is_pad"] = pad
        if self.act:
            pred, (mu, logvar) = self.model(batch)
            l1 = (torch.abs(batch["action"] - pred.float()) * ~pad.unsqueeze(-1)).mean()
            mu, logvar = mu.float(), logvar.float()
            kl = (-0.5 * (1 + logvar - mu.square() - logvar.exp())).sum(-1).mean()
            return l1 + self.cfg.kl_weight * kl, l1, kl
        score = self.model.compute_loss(batch)
        return score, score, score.new_zeros(())

    def act5(self, images, prev, noise=None):
        assert not self.training
        batch = self.inputs(images, prev)
        if self.act:
            y = self.model(batch)[0][:, :5]
        else:
            assert noise is not None and noise.shape == (len(prev), self.horizon, 14)
            y = self.model.generate_actions(batch, noise=noise)
        raw = y.float() * self.width + self.offset
        if self.kind == "relative":
            raw = raw + prev[:, 4:5]
        return torch.maximum(self.low, torch.minimum(self.high, raw))


def noise_sequence(seed, scene, step):
    # Random source only. Shared by all diffusion variants. No pixels, state, rewards or future actions.
    r = np.random.default_rng([120319, seed, scene, step])
    return torch.from_numpy(r.standard_normal((1, 16, 14), dtype=np.float32))


def tensors(z, locations, stops, goals, horizon):
    # Debias the last decision by padding the action horizon and masking the true tail.
    at = locations[:, None] + np.arange(horizon)
    pad = at >= stops[:, None]
    at = np.minimum(at, stops[:, None] - 1)
    assert not pad[:, :5].any()
    images = z["rgb"][np.stack((locations, goals), axis=1)]
    prev = z["commands"][locations, :5]
    actions = z["commands"][at, 5]
    np.testing.assert_array_equal(actions[:, :5], z["commands"][locations, 5:])
    return tuple(torch.from_numpy(a) for a in (images, prev, actions, pad))
