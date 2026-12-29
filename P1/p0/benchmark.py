"""Compare two implementations of the same emitted first block. Timed only on preprocessed GPU inputs."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  Register HDF5 compression filters.
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "SADL" / "src" / "model"))
import stable_pretraining as spt  # noqa: E402  Resolve the pinned local source first.
from first_block import first_block  # noqa: E402  Resolve the pinned local source first.


@torch.inference_mode()
def run(checkpoint, sidecar, dest, n):
    model = instantiate(OmegaConf.load(checkpoint / "config.yaml"))
    model.load_state_dict(
        torch.load(checkpoint / "weights_epoch_1.pt", map_location="cpu", weights_only=True), strict=True
    )
    model.eval().requires_grad_(False).cuda()
    model.interpolate_pos_encoding = True
    side = json.loads(sidecar.read_text())
    samples = []
    norm = spt.data.dataset_stats.ImageNet
    mean = torch.tensor(norm["mean"])[:, None, None]
    std = torch.tensor(norm["std"])[:, None, None]

    def prep(frame):
        t = torch.as_tensor(frame).permute(2, 0, 1).float() / 255
        return ((t - mean) / std)[None, None].contiguous().cuda()

    with h5py.File(side["dataset_file"], "r") as h:
        act = h["action"][:]
        sc = StandardScaler().fit(act[np.isfinite(act).all(axis=1)])
        off = h["ep_offset"][:]
        for e in side["episodes"]:
            ep, t = e["episode"], e["start_step"]
            k = int(off[ep] + t)
            a = np.zeros((5, 2), np.float32)
            if t:
                a[-min(t, 5) :] = act[k - min(t, 5) : k]
            samples.append(
                dict(
                    pixels=prep(h["pixels"][k]),
                    goal=prep(h["pixels"][k + 25]),
                    action=torch.from_numpy(sc.transform(a).reshape(1, 1, -1)).cuda(),
                )
            )

    def full(v):
        return model.get_action(v, horizon=5)[:, :1]

    def short(v):
        return first_block(model, v)

    errs = []
    for v in samples:
        r = full(v)
        q = short(v)
        errs.append((r - q).abs().max().item())
    assert max(errs) <= 1e-6
    for i in range(20):
        _ = full(samples[i % len(samples)])
        _ = short(samples[i % len(samples)])
    measures = {"plan5": [], "first_only": []}
    for i in range(n):
        v = samples[i % len(samples)]
        for key, fn in [("plan5", full), ("first_only", short)][:: 1 if i % 2 else -1]:
            torch.cuda.synchronize()
            a = time.perf_counter_ns()
            _ = fn(v)
            torch.cuda.synchronize()
            measures[key].append((time.perf_counter_ns() - a) / 1e6)
    result = {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "precision": str(next(model.parameters()).dtype),
        "batch": 1,
        "synchronized": True,
        "images_on_device": True,
        "warmup": 20,
        "n": n,
        "n_examples": len(samples),
        "max_abs_error": max(errs),
        "note": "FP32, two preprocessed GPU images and action history to a GPU tensor. Excludes capture, transforms, simulator and robot I/O.",
        "ms": {
            k: {
                "median": float(np.median(v)),
                "p95": float(np.percentile(v, 95)),
                "mean": float(np.mean(v)),
            }
            for k, v in measures.items()
        },
    }
    print(json.dumps(result))
    dest.write_text(json.dumps(result, indent=2) + "\n")
    np.savetxt(
        dest.with_suffix(".csv"),
        np.column_stack(list(measures.values())),
        delimiter=",",
        header="plan5_ms,first_only_ms",
        comments="",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--sidecar", type=Path, required=True)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--n", type=int, default=300)
    a = p.parse_args()
    run(a.checkpoint, a.sidecar, a.dest, a.n)
