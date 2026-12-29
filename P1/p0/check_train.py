"""Verify the actual training budget, finite losses, splits, weights and normalization. Exports a small, portable summary."""

import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  Register HDF5 compression filters.
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)


def read(p):
    return json.loads(p.read_text())


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as s:
        for buf in iter(lambda: s.read(4 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def check(name):
    root = ROOT / "runs" / name
    conf = read(root / "contract.json")
    orig = read(ROOT / "SADL/src/matrix.json")[conf["id"]]
    diff = {k: [orig.get(k), v] for k, v in conf.items() if v != orig.get(k)}
    allowed = {"micro_batch", "world_size", "workers", "prefetch_factor"}
    if name.endswith("-noSADL"):
        allowed.add("sadl_weight")
    if name.endswith("-grouped"):
        allowed.add("train_fraction")
    assert set(diff) <= allowed and conf.keys() == orig.keys(), diff
    assert conf["seed"] in [3072, 3073, 3074] and conf["tasks"] == ["pusht"] and conf["objective"] == "intact"
    assert (
        conf["global_batch"] == conf["micro_batch"] == 256
        and conf["world_size"] == conf["accumulation"] == conf["epochs"] == 1
    )
    assert conf["sigreg_weight"] == 0.015 and conf["sadl_weight"] == (
        0.0 if name.endswith("-noSADL") else 0.01
    )
    assert conf["train_fraction"] == (1.0 if name.endswith("-grouped") else 0.9)
    model = read(root / "effective_model.json")
    assert (
        model["actual_sadl_weight"] == conf["sadl_weight"]
        and model["actual_sigreg_weight"] == conf["sigreg_weight"]
    )
    budget = read(root / "budget.json")
    done = read(root / "COMPLETE.json")
    n = budget["unique_train_windows"]
    steps = budget["optimizer_steps"]
    assert n == done["total_windows"] == budget["total_windows"]
    assert math.ceil(n / 256) == steps == done["optimizer_steps"]
    if not name.endswith("-grouped"):
        assert steps == 5654
    d = read(root / "datasets.json")[0]
    with h5py.File(d["path"], "r", swmr=True) as f:
        lengths = f["ep_len"][:].astype(np.int64)
        total = int(np.maximum(lengths - 39, 0).sum())
        assert total == d["total_windows"] and math.ceil(total * conf["train_fraction"]) == n
        action = f["action"][:]
        action = action[~np.isnan(action).any(axis=1)]
        stats = read(root / "action_stats/pusht.json")
        np.testing.assert_allclose(action.mean(axis=0), stats["mean"], atol=2e-7)
        np.testing.assert_allclose(action.std(axis=0, ddof=1), stats["std"], atol=2e-7)
    order = np.load(root / "global_order.npy")
    tr = np.load(root / "splits/pusht_train.npy")
    va = np.load(root / "splits/pusht_val.npy")
    assert len(tr) == n and len(va) + len(tr) == total
    assert np.array_equal(np.sort(order), np.arange(n))
    assert np.array_equal(
        np.concatenate((tr, va)),
        torch.randperm(total, generator=torch.Generator().manual_seed(conf["seed"])).numpy(),
    )
    assert np.array_equal(order, np.random.default_rng(conf["seed"]).permutation(n))
    first_batch = read(root / "first_batch_rank0.json")[0]
    # The upstream writer refreshes this record after a resume.
    first_position = int(np.flatnonzero(order == first_batch["sample_ids"][0])[0])
    assert first_position % (256 * conf["checkpoint_every"]) == 0
    assert first_batch["sample_ids"] == order[first_position : first_position + 256].tolist()
    metrics = [json.loads(s) for s in (root / "metrics.jsonl").read_text().splitlines()]
    # If a run was resumed, keep the newest complete suffix for any repeated step.
    rows = []
    for r in metrics:
        while rows and rows[-1]["step"] >= r["step"]:
            rows.pop()
        rows.append(r)
    assert rows[0]["step"] == 1 and rows[-1]["step"] == steps and rows[-1]["task_windows"] == [n]
    assert set(range(50, steps + 1, 50)) <= {r["step"] for r in rows}
    records = []
    for r in rows:
        step = r["step"]
        b = min(256, n - 256 * (step - 1))
        # train_mixed only serializes tensor-valued counts. global_count may be a Python int.
        assert (
            r["task_counts"] == r["regularizer_min_group_windows"] == r["regularizer_max_group_windows"] == b
        )
        if "global_count" in r:
            assert r["global_count"] == b
        assert r["regularizer_groups"] == 1 and r["task_windows"] == [min(256 * step, n)]
        assert all(np.isfinite(v) for v in r.values() if isinstance(v, (float, int)))
        pred, local, goal, lmae, gmae = r["task_metrics"]["pusht"]
        assert np.isfinite([pred, local, goal, lmae, gmae]).all()
        np.testing.assert_allclose(r["task_loss"], pred + 0.1 * local + 0.05 * goal, atol=2e-6)
        np.testing.assert_allclose(r["rvp_loss"], conf["sadl_weight"] * r["capacity_gap"] ** 2, atol=2e-6)
        np.testing.assert_allclose(
            r["loss"], r["task_loss"] + 0.015 * r["sigreg_loss"] + r["rvp_loss"], atol=2e-6
        )
        records.append(
            dict(
                step=step,
                lr=r["lr"],
                elapsed_s=r["elapsed_seconds"],
                loss=r["loss"],
                pred_mse=pred,
                local_nll=local,
                goal_nll=goal,
                local_mae=lmae,
                goal_mae=gmae,
                sadl_weighted=r["rvp_loss"],
                sigreg_weighted=r["sigreg_potential"],
                supply=r["mincut_capacity"],
                demand=r["target_capacity"],
                h_rank=r.get("h_effective_rank"),
                z_rank=r.get("z_effective_rank"),
                grad_norm=r["grad_norm"],
            )
        )
    dest = root / "exports/pusht/weights_epoch_1.pt"
    assert dest.resolve() == (root / "shared_weights_epoch_1.pt").resolve()
    state = torch.load(dest, map_location="cpu", weights_only=True)
    ref = ROOT / "hf/checkpoints/intact/single_task/seed3072/pusht/weights_epoch_1.pt"
    released = torch.load(ref, map_location="cpu", weights_only=True)
    assert {k: v.shape for k, v in state.items()} == {k: v.shape for k, v in released.items()}
    assert all(v.isfinite().all() for v in state.values())
    nparams = sum(
        t.numel()
        for k, t in state.items()
        if not k.endswith(("running_mean", "running_var", "num_batches_tracked"))
    )
    assert model["parameters"] == nparams == 8961346 and sha(dest) != sha(ref)
    row = rows[-1]
    report = dict(
        run=name,
        changes=diff,
        seed=conf["seed"],
        parameters=nparams,
        epoch=1,
        steps=steps,
        windows=n,
        total_windows=total,
        batch_record_position=first_position,
        weighted_sadl=conf["sadl_weight"],
        duration=done["elapsed_seconds"],
        peak_GiB=row["peak_allocated_gib"],
        peak_reserved_GiB=row["peak_reserved_gib"],
        num_logs=len(records),
        first=records[0],
        last=records[-1],
        first10={
            k: float(np.mean([r[k] for r in records[:10]]))
            for k in ("pred_mse", "goal_mae", "local_mae", "loss")
        },
        last10={
            k: float(np.mean([r[k] for r in records[-10:]]))
            for k in ("pred_mse", "goal_mae", "local_mae", "loss")
        },
        sha256=sha(dest),
        reference_sha256=sha(ref),
        order_sha256=sha(root / "global_order.npy"),
        train_sha256=sha(root / "splits/pusht_train.npy"),
    )
    target = ROOT / "results" / name
    target.mkdir(exist_ok=True, parents=True)
    (target / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    with (target / "learning.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    print("TRAINING VERIFIED", name, steps, n, round(report["duration"]), report["sha256"])
    print(
        "goal_mae",
        report["first10"]["goal_mae"],
        report["last10"]["goal_mae"],
        "h_rank",
        records[0]["h_rank"],
        records[-1]["h_rank"],
    )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        check(name)
