"""Matched B/D training on public clean RoboTwin replays, using the SADL SharedJEPA.
Development and final results have different paths. This is independent 3-D training.
"""

from __future__ import annotations
import sys
from pathlib import Path
import json
import time
import argparse
import hashlib
import numpy as np
import torch
from torch import nn
from rt_data import BASE, RESULTS, SIZE, SKIP, DIM, TASKS, sha, digest, read, write

sys.path.insert(0, str(BASE / "SADL/src"))
sys.path.insert(0, str(BASE / "SADL/src/model"))
from protocol import learning_rate


def config():
    from omegaconf import OmegaConf

    c = OmegaConf.load(BASE / "results/a8/B/model/config.yaml")
    c.encoder.image_size = SIZE
    c.action_encoder.input_dim = SKIP * DIM
    c.intent_actor.action_dim = SKIP * DIM
    c.task_action_dim = SKIP * DIM
    assert not c.encoder.pretrained and c.intent_mode == "goal_displacement"
    return c


def create(seed):
    import stable_pretraining  # noqa: F401
    from hydra.utils import instantiate

    torch.manual_seed(seed)
    return instantiate(config())


def hash_weights(state):
    h = hashlib.sha256()
    for k, v in sorted(state.items()):
        h.update(k.encode())
        h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def grad_norms(model):
    norms = {}
    for name in (
        "encoder",
        "projector",
        "action_encoder",
        "intent_actor",
        "shared_core",
        "predictor",
        "pred_proj",
    ):
        vals = [
            p.grad.float().square().sum() for p in getattr(model, name).parameters() if p.grad is not None
        ]
        norms[name] = float(sum(vals) ** 0.5)
    return norms


class Codec(nn.Module):
    """One representation for absolute commanded history and a parameterization of its next block."""

    def __init__(self, stats, kind):
        super().__init__()
        assert kind in ("relative", "absolute")
        self.relative = kind == "relative"
        for k in ["mean", "std", "delta_std", "low", "high", "home"]:
            self.register_buffer(k, torch.tensor(stats[k], dtype=torch.float32))
        self.register_buffer("mu", torch.tensor([0.485, 0.456, 0.406])[:, None, None])
        self.register_buffer("sigma", torch.tensor([0.229, 0.224, 0.225])[:, None, None])

    def pixels(self, frames):
        x = frames.float().permute(0, 3, 1, 2).contiguous()
        return (x / 255 - self.mu) / self.sigma

    def normalize(self, cmd):
        return (cmd - self.mean) / self.std

    def target(self, a, prev):
        if self.relative:
            return (a - prev[..., 4:5, :]) / self.delta_std
        return self.normalize(a)

    def decode(self, out, previous):
        if self.relative:
            q = previous[..., 4:5, :] + out * self.delta_std
        else:
            q = self.mean + out * self.std
        return torch.maximum(self.low, torch.minimum(self.high, q))


def components(m, z, goal, cmd, codec):
    # This matches engine.MixedModel.task_loss's three-step sliding temporal contexts.
    # Actor goals are detached training reference images shared by a task condition.
    b, t = z.shape[:2]
    now, prev = cmd[:, :, 5:], cmd[:, :, :5]
    action = codec.normalize(now).flatten(2)
    previous = codec.normalize(prev).flatten(2)
    encoded = m.action_encoder(torch.cat((action, previous), 1))
    act, history = encoded.split(t, 1)
    states = torch.cat([z[:, i : i + 3] for i in range(5)])
    actions = torch.cat([act[:, i : i + 3] for i in range(5)])
    raw = m.predictor(states, actions)
    projected = m.pred_proj(raw.flatten(0, 1)).reshape_as(raw)
    chunks = projected.split(b, 0)
    pred = torch.cat([chunks[0]] + [a[:, -1:] for a in chunks[1:]], 1)
    forward = (pred.float() - z[:, 1:].float()).square().mean()
    local = z[:, 1:] - z[:, :-1]
    intent = goal[:, None].detach() - z[:, :-1]
    mean, log_std = m.intent_actor(
        torch.cat((z[:, :-1], z[:, :-1])),
        torch.cat((local, intent)),
        torch.cat((history[:, :-1], history[:, :-1])),
    )
    target = codec.target(now[:, :-1], prev[:, :-1]).flatten(2)
    error = torch.cat((target, target)) - mean.float()
    ls = log_std.float()
    nll = 0.5 * (error.square() * torch.exp(-2 * ls) + 2 * ls)
    ln, gn = nll.mean((1, 2)).chunk(2)
    lm, gm = error.abs().mean((1, 2)).chunk(2)
    return forward, ln.mean(), gn.mean(), lm.mean(), gm.mean()


class Runtime(nn.Module):
    """Actor-only trace. Neither predictor module is registered."""

    def __init__(self, model, codec):
        super().__init__()
        self.encoder = model.encoder
        self.projector = model.projector
        self.action_encoder = model.action_encoder
        self.core = model.shared_core
        self.actor = model.intent_actor
        self.codec = codec
        assert self.actor.core is self.core

    def forward(self, rgbs, previous):
        # rgbs[0] is live camera feedback, rgbs[1] is a fixed training reference.
        hidden = self.encoder(self.codec.pixels(rgbs), interpolate_pos_encoding=True).last_hidden_state[:, 0]
        z = self.projector(hidden)
        prior = self.action_encoder(self.codec.normalize(previous).reshape(1, 1, SKIP * DIM))[:, 0]
        out = self.actor.action_mean(z[:1], z[1:2] - z[:1], prior)
        return self.codec.decode(out.reshape(SKIP, DIM), previous)


def export(m, codec, folder, rgb, cmd, idx, goal):
    import warnings

    p = Runtime(m.eval().cpu(), codec.cpu()).requires_grad_(False).eval()
    assert not any(k.startswith(("pred_proj.", "predictor.")) for k in p.state_dict())
    examples = []
    for i in np.linspace(0, len(idx) - 1, 10, dtype=int):
        examples.append((torch.from_numpy(rgb[[idx[i], goal[i]]]), torch.from_numpy(cmd[idx[i], :SKIP])))
    times = []
    with torch.inference_mode(), warnings.catch_warnings():
        warnings.simplefilter("ignore", torch.jit.TracerWarning)
        scripted = torch.jit.freeze(torch.jit.trace(p, examples[0], strict=True, check_trace=False).eval())
        scripted.save(str(folder / "actor.pt"))
        model = torch.jit.load(str(folder / "actor.pt"), map_location="cpu").eval()
        diff = 0.0
        for img, prev in examples:
            direct = p(img, prev)
            t = time.perf_counter()
            traced = model(img, prev)
            times.append(time.perf_counter() - t)
            diff = max(diff, float((direct - traced).abs().max()))
            torch.testing.assert_close(direct, traced, atol=2e-4, rtol=2e-5)
            assert traced.shape == (SKIP, DIM)
    return dict(
        n_debug=len(examples),
        max_error=diff,
        actor_params=sum(p.numel() for p in p.parameters()),
        actor_sha256=digest(folder / "actor.pt"),
        latency_ms=float(1000 * np.median(times[2:])),
        modules=list(p._modules),
        predictor_calls=0,
    )


def run(a):
    from omegaconf import OmegaConf
    from module import SIGReg

    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.cap, device=0)
    elif a.exp != "smoke":
        raise RuntimeError("Use CPU only for the fixture")
    torch.set_num_threads(2)
    task = a.task
    base = RESULTS / task
    data = base / "data"
    stats = read(data / "data.json")
    assert stats["available"] == 40 and max(stats["train_ids"]) < 40
    assert digest(data / "train.npz") == stats["data_sha256"]
    with np.load(data / "train.npz") as train:
        rgb, cmd, idx, goal = [train[k] for k in ("rgb", "commands", "index", "goal")]
    assert len(idx) == len(goal) == stats["windows"]
    folder = base / a.exp / str(a.seed) / a.group
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "fit.json").exists():
        prior = read(folder / "fit.json")
        assert (
            digest(folder / "weights.pt") == prior["weights"]
            and digest(folder / "actor.pt") == prior["export"]["actor_sha256"]
        )
        assert prior["steps"] == a.steps and prior["kind"] == a.kind and a.batch == prior["batch"]
        print("Already fitted", folder)
        return
    m = create(a.seed)
    init = hash_weights(m.state_dict())
    m = m.to(a.device).train()
    codec = Codec(stats, a.kind).to(a.device)
    OmegaConf.save(config(), folder / "config.yaml")
    params = list(m.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-3, fused=(a.device == "cuda"))
    reg = SIGReg(knots=17, num_proj=1024).to(a.device)
    schedule = {"lr": a.lr, "warmup_fraction": 0.05, "scheduler": "cosine"}
    # Shuffle full windows, cycling through independent permutations as needed.
    rng = np.random.default_rng(a.seed)
    order = np.concatenate(
        [rng.permutation(len(idx)) for _ in range((a.steps * a.batch + len(idx) - 1) // len(idx))]
    )[: a.steps * a.batch].reshape(a.steps, a.batch)
    Fwd = int(a.group == "D")
    setup = dict(
        task=task,
        seed=a.seed,
        group=a.group,
        kind=a.kind,
        exp=a.exp,
        steps=a.steps,
        batch=a.batch,
        init=init,
        order=sha(order),
        parameters=sum(p.numel() for p in params),
        schedule=schedule,
        prediction_weight=Fwd,
        local_weight=0.1,
        goal_weight=0.05,
        sigreg_weight=0.015,
        sadl_weight=0.0,
        data_sha256=stats["data_sha256"],
        goal_sha256=stats["goal_sha256"],
        model_config=digest(folder / "config.yaml"),
        trainer=digest(Path(__file__)),
        device=a.device,
        frames=8,
        chunk=5,
        size=SIZE,
    )
    other = folder.parent / ("D" if a.group == "B" else "B") / "settings.json"
    if other.exists():
        expected = read(other)
        assert setup == dict(expected, group=a.group, prediction_weight=Fwd)
    write(folder / "settings.json", setup)
    print("RUN", setup, flush=True)
    start = time.perf_counter()
    audits = []
    with (folder / "metrics.jsonl").open("w") as f:
        for step, ids in enumerate(order):
            lr = learning_rate(schedule, step, a.steps)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            frames = idx[ids, None] + np.arange(8) * 5
            images = torch.from_numpy(rgb[np.column_stack((frames, goal[ids])).ravel()]).to(a.device)
            control = torch.from_numpy(cmd[frames]).to(a.device)
            with torch.autocast(a.device, dtype=torch.bfloat16, enabled=(a.device == "cuda")):
                raw = m.encoder(codec.pixels(images), interpolate_pos_encoding=True).last_hidden_state[:, 0]
                z = m.projector(raw).reshape(a.batch, 9, 192)
                codes = z[:, :8]
                forward, ln, gn, lm, gm = components(m, codes, z[:, 8], control, codec)
            torch.manual_seed(a.seed + step + 1_000_000)
            sig = reg(codes.float().transpose(0, 1))
            loss = (forward if Fwd else 0.0) + 0.1 * ln + 0.05 * gn + 0.015 * sig
            loss.backward()
            if step in (0, a.steps - 1):
                g = grad_norms(m)
                assert all(
                    np.isfinite(v) and (v > 0) == (n not in ["pred_proj", "predictor"] or bool(Fwd))
                    for n, v in g.items()
                ), g
                audits.append(dict(step=step + 1, gradients=g))
            grad = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if step in (0, a.steps - 1) or (step + 1) % 50 == 0:
                vals = [float(q.detach()) for q in (loss, forward, ln, gn, lm, gm, sig, grad)]
                assert np.isfinite(vals).all()
                row = dict(
                    step=step + 1,
                    lr=lr,
                    seconds=time.perf_counter() - start,
                    loss=vals[0],
                    forward=vals[1],
                    local=vals[2],
                    goal=vals[3],
                    local_mae=vals[4],
                    goal_mae=vals[5],
                    sigreg=vals[6],
                    gradient=vals[7],
                    memory_mib=torch.cuda.max_memory_reserved() / 2**20 if a.device == "cuda" else 0,
                )
                f.write(json.dumps(row) + "\n")
                f.flush()
                print("TRAIN", task, a.seed, a.group, row, flush=True)
    elapsed = time.perf_counter() - start
    torch.save({k: v.detach().cpu() for k, v in m.state_dict().items()}, folder / "weights.pt")
    del opt
    deploy = export(m, codec, folder, rgb, cmd, idx, goal)
    info = dict(
        **setup,
        export=deploy,
        seconds=elapsed,
        metrics=digest(folder / "metrics.jsonl"),
        weights=digest(folder / "weights.pt"),
        audits=audits,
    )
    write(folder / "fit.json", info)
    print("FIT", task, a.seed, a.group, elapsed, deploy, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=TASKS)
    p.add_argument("seed", type=int)
    p.add_argument("group", choices=["B", "D"])
    p.add_argument("--steps", type=int, default=1600)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--kind", choices=["relative", "absolute"], default="relative")
    p.add_argument("--lr", type=float, default=0.0005)
    p.add_argument("--exp", required=True)
    p.add_argument("--cap", type=float, default=0.083)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    run(p.parse_args())
