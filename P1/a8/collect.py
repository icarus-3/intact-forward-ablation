"""Validate original training artifacts and export a portable partial or complete result."""

import argparse
import json
import shutil
from pathlib import Path
import numpy as np
from design import ROOT, GROUPS, TRAIN, RESULTS, HELD, SEED, N, STEPS, conf, digest, read, write
from locations import PROTOCOL


def train_summary(path, rows):
    duration = read(path / "COMPLETE.json")["elapsed_seconds"]
    rate = (rows[-2]["step"] - 1) * 256 / (rows[-2]["elapsed_seconds"] - rows[0]["elapsed_seconds"])
    return dict(
        seconds=duration,
        windows_per_second=rate,
        peak_gib=rows[-1]["peak_allocated_gib"],
        z_effective_rank=rows[-1]["z_effective_rank"],
        h_effective_rank=rows[-1]["h_effective_rank"],
        goal_mae_begin=float(np.mean([r["task_metrics"]["pusht"][4] for r in rows[:10]])),
        goal_mae_end=float(np.mean([r["task_metrics"]["pusht"][4] for r in rows[-10:]])),
    )


def collect(label):
    import h5py
    import hdf5plugin  # noqa: F401
    import torch
    from omegaconf import OmegaConf

    root = TRAIN / label
    out = RESULTS / label / "train"
    model = RESULTS / label / "model"
    out.mkdir(parents=True, exist_ok=True)
    model.mkdir(parents=True, exist_ok=True)
    assert read(root / "contract.json") == dict(conf(label), a8_memory="retain")
    c = read(root / "contract.json")
    assert read(root / "COMPLETE.json")["optimizer_steps"] == STEPS
    assert read(root / "budget.json")["total_windows"] == N
    assert read(root / "effective_model.json")["parameters"] == 8961346
    assert read(root / "effective_model.json")["actual_sadl_weight"] == c["sadl_weight"]
    f, l, s = GROUPS[label]
    cfg = OmegaConf.load(root / "pusht_resolved.yaml")
    assert (
        cfg.loss.forward_weight,
        cfg.loss.intent.local_weight,
        cfg.loss.intent.goal_weight,
        cfg.loss.sigreg.weight,
    ) == (float(f), 0.1 * l, 0.05, 0.015)
    ident = read(root / "datasets.json")[0]
    assert Path(ident["path"]).resolve() == (ROOT / "grouped/train.h5").resolve()
    assert ident["total_windows"] == ident["train_windows"] == N
    with h5py.File(ROOT / "grouped/train.h5", "r", swmr=True) as train:
        act = train["action"][:]
        lengths = train["ep_len"][:]
        assert np.maximum(lengths - 39, 0).sum() == N
        assert train["pixels"].is_virtual
        source = Path(train["pixels"].virtual_sources()[0].file_name)
        assert source == (ROOT / "hf/datasets/pusht_expert_train.h5").resolve()
    summary = read(root / "action_stats/pusht.json")
    np.testing.assert_allclose(act.mean(0), summary["mean"], atol=2e-7)
    np.testing.assert_allclose(act.std(0, ddof=1), summary["std"], atol=2e-7)
    scaler = read(PROTOCOL / "scaler.json")
    np.testing.assert_allclose(act.astype("float64").mean(0), scaler["mean"], atol=1e-9)
    np.testing.assert_allclose(act.astype("float64").std(0), scaler["std"], atol=1e-9)
    order = np.load(root / "global_order.npy")
    train = np.load(root / "splits/pusht_train.npy")
    assert not len(np.load(root / "splits/pusht_val.npy"))
    np.testing.assert_array_equal(order, np.random.default_rng(SEED).permutation(N))
    np.testing.assert_array_equal(
        train, torch.randperm(N, generator=torch.Generator().manual_seed(SEED)).numpy()
    )
    sig = {
        "order_sha256": digest(root / "global_order.npy"),
        "train_sha256": digest(root / "splits/pusht_train.npy"),
    }
    original = read(HELD / "training.json")
    assert all(v == original[k] for k, v in sig.items())
    batch = read(root / "first_batch_rank0.json")[0]
    pos = int(np.flatnonzero(order == batch["sample_ids"][0])[0])
    assert pos % (c["checkpoint_every"] * 256) == 0
    assert order[pos : pos + 256].tolist() == batch["sample_ids"]
    assert batch["task_ids"] == [0] * 256 and batch["global_positions"] == list(range(256))
    done = read(root / "COMPLETE.json")
    done.pop("export_dir")
    write(out / "COMPLETE.json", done)
    for name in ["contract.json", "budget.json", "effective_model.json", "first_batch_rank0.json"]:
        shutil.copyfile(root / name, out / name)
    for file in root.glob("audit_*.json"):
        shutil.copyfile(file, out / file.name)
    write(out / "loss.json", OmegaConf.to_container(cfg.loss, resolve=True))
    rows = []
    for line in (root / "metrics.jsonl").read_text().splitlines():
        r = json.loads(line)
        while rows and r["step"] <= rows[-1]["step"]:
            rows.pop()
        rows.append(r)
    assert rows[0]["step"] == 1 and rows[-1]["step"] == STEPS
    (out / "metrics.jsonl").write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
    exp = root / "exports/pusht"
    assert (exp / "weights_epoch_1.pt").resolve() == (root / "shared_weights_epoch_1.pt").resolve()
    for name in ["config.yaml", "config.json", "weights_epoch_1.pt", "action_stats.json"]:
        shutil.copyfile(exp / name, model / name)
    shutil.copyfile(PROTOCOL / "scaler.json", model / "eval_scaler.json")
    weights = torch.load(model / "weights_epoch_1.pt", map_location="cpu", weights_only=True)
    expected = torch.load(ROOT / "model/pusht/weights_epoch_1.pt", map_location="cpu", weights_only=True)
    assert (
        sum(
            v.numel()
            for k, v in weights.items()
            if not k.endswith(("running_mean", "running_var", "num_batches_tracked"))
        )
        == 8961346
    )
    assert all(
        k in expected and v.shape == expected[k].shape and v.isfinite().all() for k, v in weights.items()
    )
    assert len(weights) == len(expected)
    meta = train_summary(out, rows)
    # Only project-specific branch parameters are expected to be unchanged in F-off cells.
    import hashlib

    ph = hashlib.sha256()
    for k, v in weights.items():
        if k.startswith(("predictor.", "pred_proj.")) and not k.endswith(
            ("running_mean", "running_var", "num_batches_tracked")
        ):
            ph.update(k.encode())
            ph.update(v.detach().cpu().numpy().tobytes())
    report = dict(
        **sig,
        **meta,
        group=label,
        parameters=8961346,
        seed=SEED,
        model_sha256=digest(model / "weights_epoch_1.pt"),
        predictor_parameters_sha256=ph.hexdigest(),
        metrics_sha256=digest(out / "metrics.jsonl"),
        training_actions=len(act),
        batch_record_position=pos,
        software={f: digest(ROOT / "a8" / f) for f in ("fit.py", "memory_mode.py", "design.py")},
    )
    write(out / "training.json", report)
    print("Training and export verified", label, meta, flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("group", choices=GROUPS)
    collect(args.parse_args().group)
