"""Frozen-vision transfer with a fresh intent actor, shared core and action embedder.

Primary: inherit only the ViT and the visual projector (including its BN buffers).
Secondary localization: inherit only the ViT, learn the projector from scratch too.
The frozen pre-projection CLS features are cached. At evaluation there is no cache.
"""

from __future__ import annotations
import argparse
import gc
from pathlib import Path
import hashlib
import io
import json
import math
import shutil
import sys
import time
from types import SimpleNamespace

import torch
import numpy as np
import h5py
from frozen_cache import (
    ROOT,
    P1,
    TRAIN,
    NFRAMES,
    read,
    write,
    digest,
    orig,
    cache_path,
    subhash,
    check_partition,
)
from design import N, STEPS, conf

sys.path.insert(0, str(ROOT / "SADL/src"))
sys.path.insert(0, str(ROOT / "SADL/src/model"))
from protocol import learning_rate

CONTROL = ("action_encoder", "shared_core", "intent_actor")
UNUSED = ("pred_proj", "predictor")
VISION = ("encoder", "projector")
NAMES = CONTROL + UNUSED + VISION


def npy_hash(a):
    f = io.BytesIO()
    np.save(f, a)
    return hashlib.sha256(f.getvalue()).hexdigest()


class Windows:
    """Exact training windows, including partial and complete reset history."""

    def __init__(self, seed, stats, device):
        with h5py.File(TRAIN, "r", swmr=True) as f:
            check_partition(f)
            self.lengths = f["ep_len"][:].astype(np.int64)
            self.offsets = f["ep_offset"][:].astype(np.int64)
            raw = f["action"][:]
        assert np.isfinite(raw).all() and raw.shape == (NFRAMES, 2)
        assert np.array_equal(self.offsets, self.lengths.cumsum() - self.lengths)
        assert stats["ddof"] == 1
        mean, std = torch.tensor(stats["mean"]), torch.tensor(stats["std"])
        np.testing.assert_array_equal(raw.mean(0), mean.numpy())
        np.testing.assert_array_equal(raw.std(0, ddof=1), std.numpy())
        raw = np.concatenate([raw, np.zeros((1, 2), np.float32)], 0)
        self.norm = ((torch.from_numpy(raw) - mean) / std).to(device)
        counts = np.maximum(0, self.lengths - 39)
        assert counts.sum() == N and N == 1439351
        epi = np.repeat(np.arange(len(counts)), counts)
        offsets = self.offsets[epi]
        starts = np.arange(N) - (counts.cumsum() - counts)[epi]
        where = starts + offsets
        assert np.all((where >= offsets) & (where + 40 <= offsets + self.lengths[epi]))
        train = torch.randperm(N, generator=torch.Generator().manual_seed(seed)).numpy()
        order = np.random.default_rng(seed).permutation(N)
        ids = train[order]
        self.meta = dict(
            train_sha256=npy_hash(train),
            order_sha256=npy_hash(order),
            effective_order_sha256=npy_hash(ids),
            starts_sha256=npy_hash(where),
        )
        if seed == 3072:
            assert (
                self.meta["train_sha256"]
                == "48adcf7413fec0e09a5f24188d6dd26ca1f1c9323b793f16132940086586488d"
            )
            assert (
                self.meta["order_sha256"]
                == "bd31b8e566730d9cc0042ede61e78a45006e008f0d7c485aa7d6f4058fdb087d"
            )
        else:
            expected = read(ROOT / "runs/p1" / str(seed) / "expected/training.json")
            assert all(self.meta[k] == expected[k] for k in ["train_sha256", "order_sha256"])
        self.row = torch.from_numpy(where).to(device)
        self.offset = torch.from_numpy(offsets).to(device)
        self.ids = torch.from_numpy(ids).to(device)
        self.prev_index = torch.arange(-5, 40, device=device)
        self.frame_index = torch.arange(0, 40, 5, device=device)

    def get(self, idx):
        start = self.row[idx, None]
        frame = start + self.frame_index
        raw = start + self.prev_index
        actual = self.norm[torch.where(raw >= self.offset[idx, None], raw, NFRAMES)]
        return frame, actual[:, 5:].reshape(-1, 8, 10), actual[:, :-5].reshape(-1, 8, 10)

    def step(self, i):
        return self.get(self.ids[256 * i : 256 * (i + 1)])


def build(seed, group, mode, device):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    import stable_pretraining  # noqa: F401

    src = orig(seed, group)
    cfg = OmegaConf.load(src / "config.yaml")
    actor_seed = seed + 10000
    torch.manual_seed(actor_seed)
    model = instantiate(cfg).eval().requires_grad_(False)
    assert sum(x.numel() for x in model.parameters()) == 8961346
    assert model.intent_actor.core is model.shared_core
    state = model.state_dict()
    assert {k.split(".")[0] for k in state} == set(NAMES)
    orig_state = torch.load(src / "weights_epoch_1.pt", map_location="cpu", weights_only=True)
    inherit = VISION if mode == "frozen" else ("encoder",)
    new = CONTROL if mode == "frozen" else CONTROL + ("projector",)
    assert mode in ("frozen", "frozen_h")
    random_hashes = {k: subhash(state, [k]) for k in NAMES}
    src_hashes = {k: subhash(orig_state, [k]) for k in NAMES}
    for name in inherit:
        getattr(model, name).load_state_dict(
            {k[len(name) + 1 :]: v for k, v in orig_state.items() if k.startswith(name + ".")}, strict=True
        )
    for name in new:
        getattr(model, name).requires_grad_(True).train()
    del orig_state
    initial = {k: subhash(model.state_dict(), [k]) for k in NAMES}
    assert all(initial[k] == src_hashes[k] for k in inherit)
    assert all(initial[k] == random_hashes[k] and initial[k] != src_hashes[k] for k in new)
    assert all(initial[k] == random_hashes[k] for k in UNUSED)
    assert all(p.requires_grad == (key.split(".")[0] in new) for key, p in model.named_parameters())
    info = dict(
        seed=seed,
        group=group,
        mode=mode,
        actor_seed=actor_seed,
        actor_init_sha256=subhash(model.state_dict(), CONTROL),
        trainable=list(new),
        copied=list(inherit),
        initial=initial,
        original=src_hashes,
        parameters=sum(x.numel() for x in model.parameters() if x.requires_grad),
        source_sha256=digest(src / "weights_epoch_1.pt"),
    )
    return model.to(device), info


def actor_losses(m, z, action, prev):
    from train import construct_intents

    # Same paired local and goal NLL as upstream MixedModel.task_loss.
    pred = m.action_encoder(torch.cat((action, prev), 1))[:, z.size(1) :]
    loc, goal = construct_intents(z, m.intent_mode)
    current = torch.cat((z[:, :-1], z[:, :-1]), 0)
    mean, log_std = m.intent_actor(
        current, torch.cat((loc, goal), 0), torch.cat((pred[:, :-1], pred[:, :-1]), 0)
    )
    mean, log_std = mean.float(), log_std.float()
    target = torch.cat((action[:, :-1], action[:, :-1]), 0).float()
    err = target - mean
    nll = 0.5 * (err.square() * torch.exp(-2 * log_std) + 2 * log_std)
    local_nll, goal_nll = (nll.sum(-1) / target.shape[-1]).mean(1).chunk(2)
    local_mae, goal_mae = err.abs().mean((1, 2)).chunk(2)
    return (0.1 * local_nll + 0.05 * goal_nll).mean(), torch.stack(
        (local_nll.mean(), goal_nll.mean(), local_mae.mean(), goal_mae.mean())
    ).detach()


def reference_windows(w):
    # Exercise the official dataset accessor itself on boundaries and interior clips.
    import train
    from infra_pixels import KeepUint8
    from omegaconf import OmegaConf

    train.get_img_preprocessor = KeepUint8
    cfg = OmegaConf.load(ROOT / "runs/p1/3073/B/pusht_resolved.yaml")
    ds = train.build_dataset(cfg)
    assert len(ds) == N
    examples = np.unique(
        np.r_[
            0:9,
            N - 8 : N,
            np.random.default_rng(1447).integers(N, size=46),
            (w.lengths - 39).cumsum()[::1200] - 1,
        ]
    )
    with h5py.File(TRAIN, "r", swmr=True) as f:
        for i in examples:
            original = ds[int(i)]
            pix, act, prev = w.get(torch.tensor([i]))
            np.testing.assert_array_equal(original["action"].numpy(), act[0].numpy())
            np.testing.assert_array_equal(original["previous_action"].numpy(), prev[0].numpy())
            k = int(pix[0, 0])
            np.testing.assert_array_equal(
                original["pixels"].permute(0, 2, 3, 1).numpy(), f["pixels"][k : k + 40][::5]
            )
    return len(examples)


def reference_actor(m, window):
    from engine import MixedModel

    # This test deliberately evaluates the upstream predictor on a CPU fixture.
    # Comparing the two actor terms ensures the isolated trainer has identical targets.
    holder = SimpleNamespace(
        models=[m],
        cfgs=[
            SimpleNamespace(loss=SimpleNamespace(intent=SimpleNamespace(local_weight=0.1, goal_weight=0.05)))
        ],
        contract={"history_size": 3, "pred_proj_norm": "batch"},
        training=False,
    )
    torch.manual_seed(7703)
    z = torch.randn(13, 8, 192)
    frame, a, p = window.step(0)
    a, p = a[:13], p[:13]
    batch = dict(
        action=a,
        previous_action=p,
        action_dim=torch.full((13,), 10),
        position=torch.arange(13),
        task_id=torch.zeros(13, dtype=torch.long),
    )
    with torch.no_grad():
        expected, pack = MixedModel.task_loss(holder, z, batch, 13)
        loss, metrics = actor_losses(m, z, a, p)
    torch.testing.assert_close(metrics, pack[0, 2:] / 13, rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(expected, loss + pack[0, 1] / 13)
    return float((metrics - pack[0, 2:] / 13).abs().max())


def check():
    sys.path.insert(0, str(ROOT / "SADL/src/kernels"))
    win = Windows(3072, read(orig(3072, "B") / "action_stats.json"), "cpu")
    n = reference_windows(win)
    results = {}
    prior = None
    for mode in ("frozen", "frozen_h"):
        for group in ("B", "D"):
            m, setup = build(3072, group, mode, "cpu")
            assert setup["actor_init_sha256"] == (prior or setup["actor_init_sha256"])
            prior = setup["actor_init_sha256"]
            err = reference_actor(m, win)
            _, a, p = win.step(0)
            z = m.projector(torch.randn(128, 192)).reshape(16, 8, 192)
            loss, metrics = actor_losses(m, z, a[:16], p[:16])
            loss.backward()
            norms = audit_gradients(m, setup)
            results[mode + group] = dict(max_error=err, initial=prior, gradients=norms)
    report = dict(upstream_windows=n, window_order=win.meta, controls=results, source=digest(Path(__file__)))
    write(P1 / "sanity/freeze_reference.json", report)
    print("Sample, NLL, initialization and gradient checks passed", report)


def audit_gradients(m, params):
    result = {}
    for name in NAMES:
        g = [p.grad for p in getattr(m, name).parameters() if p.grad is not None]
        norm = float(sum(x.float().square().sum() for x in g) ** 0.5)
        assert math.isfinite(norm) and (norm > 0) == (name in params["trainable"]), (name, norm)
        if name not in params["trainable"]:
            assert not g
        result[name] = norm
    return result


def blocked(module, args):
    raise RuntimeError("Predictor disallowed during actor refit")


def fit(seed, group, mode, smoke=0, device="cuda"):
    from module import SIGReg

    if device == "cuda":
        # Re-learning the projector also differentiates SIGReg. The primary arm only needs
        # the original, smaller allowance. Both arms leave the joint training job intact.
        torch.cuda.set_per_process_memory_fraction(0.11 if mode == "frozen_h" else 0.084, 0)
        torch.cuda.reset_peak_memory_stats()
    assert device == "cuda" or smoke
    src = orig(seed, group)
    dst = P1 / mode / str(seed) / group if not smoke else ROOT / "smoke/p1" / mode / str(seed) / group
    tr = dst / "train"
    tr.mkdir(parents=True, exist_ok=True)
    done = tr / "frozen.json"
    if done.exists() and not smoke:
        assert read(done)["model_sha256"] == digest(dst / "model/weights_epoch_1.pt")
        print("Verified refit", seed, group, mode, flush=True)
        return
    windows = Windows(seed, read(src / "action_stats.json"), "cpu")
    if not smoke:
        path, meta = cache_path(seed, group)
        assert meta and meta["frames"] == NFRAMES and meta["autocast"] == "bf16"
        h = np.load(path, mmap_mode="r")
        write(tr / "features.json", meta)
    else:
        h = np.random.default_rng(seed).normal(size=(20001, 192)).astype("float32")
    m, setup = build(seed, group, mode, device)
    if not smoke:
        assert setup["original"]["encoder"] == meta["encoder_sha256"]
        assert setup["original"]["projector"] == meta["projector_sha256"]
    m.predictor.register_forward_pre_hook(blocked)
    m.pred_proj.register_forward_pre_hook(blocked)

    def ensure_actor(module, args, kwargs):
        if kwargs.get("actor") is not True:
            raise RuntimeError("Shared predictor path disallowed")

    m.shared_core.register_forward_pre_hook(ensure_actor, with_kwargs=True)
    assert not m.encoder.training and m.projector.training == (mode == "frozen_h")
    train = [p for p in m.parameters() if p.requires_grad]
    config = conf("B", 5)
    optim = torch.optim.AdamW(
        train, lr=config["lr"], weight_decay=config["weight_decay"], fused=(device == "cuda")
    )
    regularizer = SIGReg(knots=17, num_proj=1024).to(device)
    t = time.perf_counter()
    rows = []
    checks = []
    steps = smoke or STEPS
    print(
        "TRAIN",
        mode,
        seed,
        group,
        "parameters",
        setup["parameters"],
        "fresh",
        setup["actor_init_sha256"],
        flush=True,
    )
    # The cached array is mapped on CPU. The card only needs the current batch of
    # 256 x 8 x 192 features, leaving room for the independent end-to-end runs.
    with (tr / "metrics.jsonl").open("w") as log:
        for step in range(steps):
            lr = learning_rate(config, step, STEPS)
            optim.param_groups[0]["lr"] = lr
            frames, action, prev = windows.step(step)
            idx = frames.numpy()
            hfeat = torch.from_numpy(h[idx % len(h) if smoke else idx]).to(device)
            action, prev = action.to(device), prev.to(device)
            optim.zero_grad(set_to_none=True)
            # Evaluation-mode projector with immutable BN statistics for the primary arm.
            z = m.projector(hfeat.flatten(0, 1)).reshape_as(hfeat)
            assert z.requires_grad == (mode == "frozen_h")
            with torch.autocast(device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                task, metrics = actor_losses(m, z, action, prev)
            # Under frozen z this term is constant wrt all trainable weights.
            # Under frozen h it also regularizes the new visual projector.
            torch.manual_seed(seed + 1_000_000 + step)
            reg = regularizer(z.float().transpose(0, 1))
            loss = task + 0.015 * reg
            loss.backward()
            if step in (0, steps - 1):
                checks.append(dict(step=step + 1, gradients=audit_gradients(m, setup)))
            grad = torch.nn.utils.clip_grad_norm_(train, config["grad_clip"])
            optim.step()
            if step in (0, steps - 1) or (step + 1) % 50 == 0:
                stats = [float(q.detach()) for q in (loss, task, reg, grad, *metrics)]
                assert np.isfinite(stats).all()
                rec = dict(
                    step=step + 1,
                    lr=lr,
                    loss=stats[0],
                    task=stats[1],
                    sigreg=stats[2],
                    gradient=stats[3],
                    local_nll=stats[4],
                    goal_nll=stats[5],
                    local_mae=stats[6],
                    goal_mae=stats[7],
                    seconds=time.perf_counter() - t,
                    seen=min((step + 1) * 256, N),
                )
                rows.append(rec)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                if step in (0, steps - 1) or (step + 1) % 500 == 0:
                    print(
                        "ACTOR",
                        mode,
                        seed,
                        group,
                        step + 1,
                        round(stats[7], 5),
                        round(rec["seconds"], 2),
                        round(torch.cuda.max_memory_reserved() / 2**20) if device == "cuda" else 0,
                        flush=True,
                    )
    elapsed = time.perf_counter() - t
    state = {k: v.detach().cpu() for k, v in m.state_dict().items()}
    assert all(torch.isfinite(v).all() for v in state.values())
    final = {k: subhash(state, [k]) for k in NAMES}
    for k in NAMES:
        assert (final[k] != setup["initial"][k]) == (k in setup["trainable"]), k
    model = dst / "model"
    model.mkdir(parents=True, exist_ok=True)
    for file in ["config.yaml", "config.json", "action_stats.json", "eval_scaler.json"]:
        shutil.copyfile(src / file, model / file)
    torch.save(state, model / "weights_epoch_1.pt")
    result = dict(
        **setup,
        **windows.meta,
        steps=steps,
        seconds=elapsed,
        final=final,
        loss=dict(local=0.1, goal=0.05, forward=0.0, sigreg=0.015, sadl=0.0),
        seen=rows[-1]["seen"],
        checks=checks,
        source_code_sha256=digest(Path(__file__)),
        model_sha256=digest(model / "weights_epoch_1.pt"),
        metrics_sha256=digest(tr / "metrics.jsonl"),
        evaluation_heads_reset=True,
        history="raw_zero_then_zscore",
        smoke=bool(smoke),
        peak_gpu_mib=torch.cuda.max_memory_reserved() / 2**20 if device == "cuda" else None,
    )
    if not smoke:
        assert result["seen"] == N
        other = dst.parent / ("D" if group == "B" else "B") / "train/frozen.json"
        if other.exists():
            ref = read(other)
            for k in [
                "actor_seed",
                "actor_init_sha256",
                "trainable",
                "copied",
                "effective_order_sha256",
                "steps",
                "parameters",
                "loss",
            ]:
                assert ref[k] == result[k], k
            for k in result["trainable"]:
                assert ref["initial"][k] == result["initial"][k]
    write(done, result)
    print("REFIT COMPLETE", mode, seed, group, result["model_sha256"], flush=True)
    del m
    gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cells", nargs="*")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--mode", choices=["frozen", "frozen_h"], default="frozen")
    parser.add_argument("--smoke", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    if args.check:
        check()
    for item in args.cells:
        seed, group = int(item[:4]), item[4:]
        assert seed in [3072, 3073, 3074] and group in ["B", "D"]
        fit(seed, group, args.mode, args.smoke, args.device)
