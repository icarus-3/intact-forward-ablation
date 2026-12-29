"""FP32 one-block controller. Both prediction modules are removed immediately after strict loading."""

import sys
import numpy as np
import torch
from design import ROOT, digest, read
from locations import PROTOCOL

sys.path.insert(0, str(ROOT / "SADL/src/model"))
sys.path.insert(0, str(ROOT))
from p0.first_block import first_block  # noqa: E402


class Forbidden(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


class Policy:
    def __init__(self, checkpoint, device="cuda", scaler=PROTOCOL / "scaler.json"):
        import stable_pretraining as spt
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from torchvision.transforms import v2
        from torchvision import tv_tensors

        self.device = torch.device(device)
        weights = checkpoint / "weights_epoch_1.pt"
        self.sha = digest(weights)
        model = instantiate(OmegaConf.load(checkpoint / "config.yaml"))
        model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"), strict=True)
        self.counts = dict(
            actor=0, actor_examples=0, actor_core=0, predictor=0, pred_proj=0, prediction_core=0, solver=0
        )

        def stop(name):
            def abort(*a, **k):
                self.counts[name] += 1
                raise RuntimeError("Disallowed evaluation branch " + name)

            return abort

        def core(module, args, kwargs):
            if kwargs.get("actor") is not True:
                stop("prediction_core")()
            self.counts["actor_core"] += 1

        def actor(module, args):
            self.counts["actor"] += 1
            self.counts["actor_examples"] += len(args[0])

        self.original_params = sum(x.numel() for x in model.parameters())
        assert self.original_params == 8961346
        assert model.intent_actor.core is model.shared_core and model.predictor.core is model.shared_core
        model.predictor = Forbidden(stop("predictor"))
        model.pred_proj = Forbidden(stop("pred_proj"))
        self.control_params = sum(x.numel() for x in model.parameters())
        assert self.control_params < self.original_params
        assert not any(k.startswith(("predictor.", "pred_proj.")) for k in model.state_dict())
        for k in ("predict", "get_action", "get_cost", "rollout", "rollout_one_step"):
            object.__setattr__(model, k, stop("solver"))
        model.shared_core.register_forward_pre_hook(core, with_kwargs=True)
        model.intent_actor.register_forward_pre_hook(actor)
        model.eval().requires_grad_(False).to(self.device)
        model.interpolate_pos_encoding = True
        assert model.actor_warmstart and model.intent_mode == "goal_displacement"
        assert next(model.parameters()).dtype == torch.float32
        self.model = model
        stats = read(scaler)
        assert stats["ddof"] == 0
        self.mean = np.array(stats["mean"], dtype=np.float64)
        self.std = np.array(stats["std"], dtype=np.float64)
        self.transform = v2.Compose(
            [
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(**spt.data.dataset_stats.ImageNet),
                v2.Resize(224),
            ]
        )
        # Exact 8-bit LUT of the same native-resolution torchvision transform.
        values = torch.arange(256, dtype=torch.uint8).reshape(1, 16, 16).expand(3, -1, -1).contiguous()
        norm = v2.Compose(
            [
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(**spt.data.dataset_stats.ImageNet),
            ]
        )
        self.table = norm(tv_tensors.Image(values)).reshape(3, 256).as_subclass(torch.Tensor).to(self.device)
        check = (
            torch.arange(3 * 224 * 224, dtype=torch.int64)
            .remainder(256)
            .to(dtype=torch.uint8)
            .view(1, 224, 224, 3)
        )
        assert torch.equal(
            self.images(check.numpy()).cpu()[0, 0],
            self.transform(tv_tensors.Image(check[0].permute(2, 0, 1))),
        )

    def images(self, frames):
        assert frames.shape[1:] == (224, 224, 3) and frames.dtype == np.uint8
        rgb = torch.from_numpy(np.ascontiguousarray(frames) if frames.flags.writeable else frames.copy()).to(
            self.device
        )
        return (
            torch.stack([self.table[k][rgb[..., k].long()] for k in range(3)], dim=1)
            .unsqueeze(1)
            .contiguous()
        )

    @torch.inference_mode()
    def __call__(self, view, goal, history):
        assert len(view) == len(goal) == len(history) and history.shape[1:] == (5, 2)
        h = history.astype(np.float32, copy=True)
        h -= self.mean
        h /= self.std
        info = {
            "pixels": self.images(view),
            "goal": self.images(goal),
            "action": torch.from_numpy(h.reshape(len(h), 1, 10)).to(self.device),
        }
        before = self.counts["actor"]
        command = first_block(self.model, info)
        assert (
            command.shape == (len(view), 1, 10)
            and self.counts["actor"] == self.counts["actor_core"] == before + 1
        )
        out = command.reshape(len(view), 5, 2).cpu().numpy().copy()
        out *= self.std
        out += self.mean
        if not np.isfinite(out).all():
            raise ValueError("Non-finite action")
        return out
