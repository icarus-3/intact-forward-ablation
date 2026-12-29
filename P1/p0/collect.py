"""Export only the relevant metrics, not unrelated host variables or simulator caches."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import h5py
import numpy as np

root = Path(__file__).resolve().parents[1]
os.chdir(root)


def read(f):
    return json.loads(f.read_text())


def write(f, x):
    f.parent.mkdir(exist_ok=True, parents=True)
    f.write_text(json.dumps(x, indent=2, ensure_ascii=False) + "\n")


def sha(f):
    h = hashlib.sha256()
    with f.open("rb") as s:
        for b in iter(lambda: s.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def example(target, source, folder, out, slot=0):
    from sklearn.preprocessing import StandardScaler

    side = read(folder / "evaluation.txt.json")
    ep, t = side["eval_episodes"][slot], side["eval_start_steps"][slot]
    with h5py.File(source, "r") as ds:
        import hdf5plugin  # noqa: F401  Register HDF5 compression filters.

        i = int(ds["ep_offset"][ep] + t)
        pixels, goal = ds["pixels"][i], ds["pixels"][i + 25]
        actions = ds["action"][:]
        scaler = StandardScaler().fit(actions[np.isfinite(actions).all(1)])
        raw = np.zeros((5, 2), dtype=np.float32)
        if t:
            raw[-min(t, 5) :] = actions[i - min(t, 5) : i]
    with np.load(folder / "trace.npz") as z:
        if "histories" in z:
            np.testing.assert_array_equal(raw, z["histories"][0, slot])
        expected = z["actions"][:5, slot]
        initial_state = z["states"][0, slot]
        goal_state = z["goal"][slot]
    write(target / "eval_scaler.json", dict(mean=scaler.mean_.tolist(), std=scaler.scale_.tolist(), ddof=0))
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        out / "example.npz",
        pixels=pixels,
        goal=goal,
        history=raw,
        expected=expected,
        initial_state=initial_state,
        goal_state=goal_state,
        reset_seed=100000 + side["seed"] * 1000 + slot,
        seed=side["seed"],
        slot=slot,
        episode=ep,
        start=t,
    )


def collect(run, base):
    folder = Path("results") / run
    out = base / run
    out.mkdir(exist_ok=True, parents=True)
    audit = read(folder / "audit.json")
    for name in (
        "audit.json",
        "rollouts.csv",
        "case_detail.csv",
        "case_summary.json",
        "training.json",
        "learning.csv",
        "latency.json",
        "latency.csv",
        "snapshots.json",
    ):
        if (folder / name).is_file():
            shutil.copyfile(folder / name, out / name)
    source = Path("runs") / run
    if run != "reference":
        for name in (
            "budget.json",
            "effective_model.json",
            "contract.json",
            "metrics.jsonl",
            "first_batch_rank0.json",
        ):
            shutil.copyfile(source / name, out / name)
        done = read(source / "COMPLETE.json")
        done.pop("export_dir", None)
        write(out / "COMPLETE.json", done)
        write(out / "action_stats.json", read(source / "action_stats/pusht.json"))
        included = np.zeros(read(folder / "training.json")["total_windows"], dtype=bool)
        included[np.load(source / "splits/pusht_train.npy")] = True
        np.save(out / "window_mask.npy", np.packbits(included))
    for tag in audit["results"]:
        data = read(folder / f"{tag}.json")
        data["checkpoint"] = run + ("/snapshots/" + tag if tag.startswith("step") else "")
        write(out / f"{tag}.json", data)
        for seed in (0, 1, 42):
            src = folder / f"{tag}_seed{seed}"
            dst = out / "episodes" / f"{tag}_seed{seed}"
            side = read(src / "evaluation.txt.json")
            for k in ("output_file", "eval_spec", "episode_split_manifest", "dataset_file"):
                side.pop(k, None)
            proc = side["process"]
            side["process"] = {
                k: proc.get(k)
                for k in (
                    "python",
                    "torch",
                    "cuda_runtime",
                    "cudnn",
                    "gpu_name",
                    "gpu_capability",
                    "world_py_sha256",
                )
            }
            side["imported_sources"] = {
                k.rsplit("/", 1)[-1]: v for k, v in side["imported_sources"].items()
            }
            spec = read(src / "spec.json")
            side["p0"] = {
                k: v
                for k, v in spec.items()
                if k
                in (
                    "p0_short",
                    "p0_zero_history",
                    "p0_reset_seed",
                    "p0_blocks",
                    "p0_swap_goals",
                    "p0_episode_origin",
                )
            }
            write(dst / "evaluation.json", side)
            for f in ["trace.npz", "plans.json"]:
                if (src / f).is_file():
                    shutil.copyfile(src / f, dst / f)
    print("exported", run, len(audit["results"]), "conditions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--weights", action="store_true")
    args = parser.parse_args()
    base = Path("evidence")
    for run in args.runs:
        collect(run, base)
    write(base / "episodes.json", read(Path("grouped/episodes.json")))
    shutil.copyfile("grouped/episode_groups.npy", base / "episode_groups.npy")
    with h5py.File("hf/datasets/pusht_expert_train.h5", "r") as data:
        np.save(base / "episode_lengths.npy", data["ep_len"][:].astype(np.int64))
    shutil.copyfile("logs/pytest.log", base / "pytest.txt")
    if args.weights:
        ckpt = Path("runs/INTACT_PUSHT_S3072/exports/pusht")
        target = Path("model/pusht")
        target.mkdir(exist_ok=True, parents=True)
        for f in ["config.yaml", "config.json", "action_stats.json", "weights_epoch_1.pt"]:
            shutil.copyfile(ckpt / f, target / f)
        assert (
            sha(target / "weights_epoch_1.pt") == read(base / "INTACT_PUSHT_S3072/training.json")["sha256"]
        )
        example(
            target,
            Path("hf/datasets/pusht_expert_train.h5"),
            Path("results/INTACT_PUSHT_S3072/fast_seed0"),
            base,
        )
