"""Additional within-PushT check. Hold back all trajectories with the same initial pusher+block pose together.
Writes a zero-copy HDF5 training view and an evaluation manifest. Original .h5 stays read-only.
"""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  Register HDF5 compression filters.
import numpy as np


def sha(a):
    return hashlib.sha256(np.asarray(a, dtype=np.int64).tobytes()).hexdigest()


def build(src, dst, seed=3072):
    src = src.resolve(strict=True)
    dst.mkdir(exist_ok=True, parents=True)
    target = dst / "train.h5"
    if target.exists():
        assert (dst / "episodes.json").exists()
        print("Already built", target)
        return
    with h5py.File(src, "r", swmr=True) as f:
        offsets = f["ep_offset"][:].astype(np.int64)
        lengths = f["ep_len"][:].astype(np.int64)
        assert np.array_equal(offsets, np.cumsum(lengths) - lengths)
        states = f["state"][:]
        start = states[offsets, :5]
        assert np.isfinite(start).all()
        unique, groups, counts = np.unique(start, axis=0, return_inverse=True, return_counts=True)
        groups = groups.reshape(-1)
        n = len(unique)
        held_groups = np.sort(np.random.default_rng(seed).permutation(n)[: max(1, round(n * 0.10))])
        held = np.isin(groups, held_groups)
        tr, te = np.where(~held)[0], np.where(held)[0]
        assert not set(groups[tr]) & set(groups[te])
        assert len(tr) and len(te)
        arrays = dict(train=tr, val=np.array([], dtype=np.int64), test=te)
        windows = np.maximum(0, lengths - 39)
        summary = dict(
            group_by="first frame of episode, exact float32 state[:5]",
            unique_groups=n,
            train_groups=n - len(held_groups),
            test_groups=len(held_groups),
            held_group_ids=held_groups.tolist(),
            train_episodes=len(tr),
            test_episodes=len(te),
            train_windows=int(windows[tr].sum()),
            all_windows=int(windows.sum()),
            row_count=int(lengths.sum()),
            min_per_group=int(counts.min()),
            max_per_group=int(counts.max()),
            group_overlap=0,
        )
        print(json.dumps(summary))
        manifest = dict(
            version=1,
            dataset_name="pusht_expert_train",
            seed=seed,
            num_episodes=len(lengths),
            episode_lengths_sha256=sha(lengths),
            splits={k: v.tolist() for k, v in arrays.items()},
            split_sha256={k: sha(v) for k, v in arrays.items()},
            group_summary=summary,
        )
        (dst / "episodes.json").write_text(json.dumps(manifest, indent=2) + "\n")
        np.save(dst / "episode_groups.npy", groups)
        parts = np.split(tr, 1 + np.where(np.diff(tr) != 1)[0])
        # Above view excludes every pixel and every action from held-out episodes, including scaling.
        new_lengths = lengths[tr]
        new_offsets = np.cumsum(new_lengths) - new_lengths
        temp = dst / "train.h5.build"
        with h5py.File(temp, "w", libver="latest") as out:
            out.create_dataset("ep_len", data=new_lengths.astype(f["ep_len"].dtype))
            out.create_dataset("ep_offset", data=new_offsets.astype(f["ep_offset"].dtype))
            for key in ["action", "pixels"]:
                v = f[key]
                layout = h5py.VirtualLayout(shape=(int(new_lengths.sum()), *v.shape[1:]), dtype=v.dtype)
                vs = h5py.VirtualSource(str(src), key, shape=v.shape)
                i = 0
                for part in parts:
                    lo, hi = int(offsets[part[0]]), int(offsets[part[-1]] + lengths[part[-1]])
                    layout[i : i + hi - lo] = vs[lo:hi]
                    i += hi - lo
                assert i == layout.shape[0]
                out.create_virtual_dataset(key, layout)
        with h5py.File(temp, "r", swmr=True) as g:
            assert np.array_equal(g["ep_len"][:], lengths[tr])
            for j in np.unique(
                np.r_[0, len(tr) - 1, np.where(np.diff(tr) > 1)[0], np.where(np.diff(tr) > 1)[0] + 1]
            ):
                for key in ("pixels", "action"):
                    assert np.array_equal(g[key][new_offsets[j]], f[key][offsets[tr[j]]], equal_nan=True)
            assert np.array_equal(g["action"][:], f["action"][:][np.repeat(~held, lengths)], equal_nan=True)
        temp.replace(target)
        print("Verified training view and disjoint initial-state groups:", target)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=Path("hf/datasets/pusht_expert_train.h5"))
    p.add_argument("--target", type=Path, default=Path("grouped"))
    a = p.parse_args()
    build(a.source, a.target)
