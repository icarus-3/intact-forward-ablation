"""Materialize fixed, paired evaluation inputs before inspecting any of the eight models."""

import hashlib
import time
import numpy as np
from design import ROOT, DATA, HELD, read, write, digest
from locations import CACHE, PROTOCOL


def as_sha(*arrays):
    h = hashlib.sha256()
    for v in arrays:
        a = np.ascontiguousarray(v)
        h.update(str((a.shape, a.dtype)).encode())
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def save_npz(path, **data):
    temp = path.with_suffix(".npz.temp")
    path.parent.mkdir(exist_ok=True, parents=True)
    with temp.open("wb") as f:
        np.savez_compressed(f, **data)
    temp.replace(path)


def read_pixels(src, indices):
    """Read each compressed chunk once, returning the chosen RGB rows in the original order."""
    assert src.dtype == np.uint8 and src.shape[1:] == (224, 224, 3)
    chunksize = src.chunks[0]
    indices = np.asarray(indices)
    order = np.argsort(indices)
    groups = indices[order] // chunksize
    limits = np.r_[0, np.flatnonzero(np.diff(groups)) + 1, len(order)]
    out = np.empty((len(order), 224, 224, 3), np.uint8)
    for begin, end in zip(limits[:-1], limits[1:]):
        items = order[begin:end]
        use = indices[items]
        k = int(use[0])
        out[items] = src[k : int(use[-1]) + 1][use - k]
    return out


def put(name, pixels, goal, initial, target, history, episode, start, cluster, reset_seed, horizon):
    assert pixels.shape == goal.shape == (len(initial), 224, 224, 3)
    assert history.shape == (len(initial), 5, 2)
    assert len(np.unique(reset_seed)) == len(initial)
    assert initial.shape == target.shape == (len(initial), 7)
    path = PROTOCOL / (name + ".npz")
    for k, X in [("view", pixels), ("goal", goal)]:
        np.save(CACHE / f"{name}-{k}.npy", X)
    save_npz(
        path,
        initial=initial,
        target=target,
        history=history,
        episode=episode,
        start=start,
        cluster=cluster,
        reset_seed=reset_seed,
        horizon=horizon,
        rgb_sha256=as_sha(pixels, goal),
    )
    dif = target - initial
    turn = np.abs((dif[:, 4] + np.pi) % (2 * np.pi) - np.pi)
    dist = np.linalg.norm(dif[:, 2:4], axis=-1)
    motion = (dist >= 20) | (turn >= np.pi / 9)
    print(
        name,
        len(initial),
        len(np.unique(cluster)),
        "clusters",
        motion.sum(),
        "motion required",
        np.round(np.median(dist), 2),
        "median displacement",
        digest(path)[:12],
        flush=True,
    )


def load_case(name):
    with np.load(PROTOCOL / (name + ".npz")) as src:
        test = dict(src)
    test.update(
        view=np.load(CACHE / (name + "-view.npy"), mmap_mode="r"),
        goal=np.load(CACHE / (name + "-goal.npy"), mmap_mode="r"),
    )
    assert as_sha(test["view"], test["goal"]) == test["rgb_sha256"].item()
    return test


def select(lengths, tr, te):
    assert len(te) == 1818 and min(lengths[te]) >= 61
    choices = tr[lengths[tr] >= 61]
    rnd = np.random.default_rng(20261224)
    seen = np.sort(rnd.choice(choices, len(te), replace=False))

    def offset(ids):
        return rnd.integers(10, lengths[ids] - 50)

    t = offset(te)
    yield "novel", te, t, 25, np.arange(len(te)) + 600000
    yield "far", te, t, 50, np.arange(len(te)) + 600000
    yield "origin", te, np.zeros_like(te), 25, np.arange(len(te)) + 600000
    yield "seen", seen, offset(seen), 25, np.arange(len(te)) + 600000
    r = []
    starts = []
    episodes = []
    for seed in (0, 1, 42):
        source = read(HELD / f"episodes/group5_seed{seed}/evaluation.json")
        r.extend(100000 + seed * 1000 + np.arange(100))
        starts.extend(source["eval_start_steps"])
        episodes.extend(source["eval_episodes"])
    yield "p0", np.array(episodes), np.array(starts), 25, np.array(r)


def build():
    import h5py
    import hdf5plugin  # noqa: F401
    from sklearn.preprocessing import StandardScaler
    import shutil

    tic = time.perf_counter()
    CACHE.mkdir(parents=True, exist_ok=True)
    PROTOCOL.mkdir(parents=True, exist_ok=True)
    split = read(ROOT / "grouped/episodes.json")
    groups = np.load(ROOT / "grouped/episode_groups.npy").reshape(-1)
    tr, te = [np.asarray(split["splits"][k]) for k in ["train", "test"]]
    for filename in ["episodes.json", "episode_groups.npy", "episode_lengths.npy"]:
        shutil.copyfile(ROOT / "evidence" / filename, PROTOCOL / filename)
    with h5py.File(DATA, "r", swmr=True) as f:
        offsets = f["ep_offset"][:]
        lengths = f["ep_len"][:].astype("int64")
        assert np.array_equal(lengths, np.load(PROTOCOL / "episode_lengths.npy"))
        actions = f["action"][:]
        states = f["state"][:]
        training = np.repeat(np.isin(np.arange(len(groups)), tr), lengths)
        trainactions = actions[training]
        with h5py.File(ROOT / "grouped/train.h5", "r", swmr=True) as subset:
            assert np.array_equal(trainactions, subset["action"][:])
        scale = StandardScaler().fit(trainactions[np.isfinite(trainactions).all(axis=1)])
        write(
            PROTOCOL / "scaler.json",
            dict(
                mean=scale.mean_.tolist(),
                std=scale.scale_.tolist(),
                ddof=0,
                n=int(scale.n_samples_seen_),
                source="training poses only",
            ),
        )
        for name, ep, start, horizon, seeds in select(lengths, tr, te):
            ix = offsets[ep] + start
            assert np.all(start + horizon < lengths[ep])
            assert np.all(training[ix] == (name == "seen"))
            assert np.all(training[ix + horizon] == (name == "seen"))
            hist = actions[ix[:, None] + np.arange(-5, 0)].copy()
            hist[start[:, None] + np.arange(-5, 0) < 0] = 0
            goal = states[ix + horizon]
            if name == "p0":
                for j, seed in enumerate((0, 1, 42)):
                    sl = slice(100 * j, 100 * j + 100)
                    with np.load(HELD / f"episodes/group5_seed{seed}/trace.npz") as trace:
                        np.testing.assert_array_equal(hist[sl], trace["histories"][0])
                        np.testing.assert_array_equal(goal[sl], trace["goal"])
                        np.testing.assert_array_equal(states[ix][sl], trace["states"][0])
            if name == "far":
                rgb = np.load(CACHE / "novel-view.npy", mmap_mode="r")
                target = read_pixels(f["pixels"], ix + horizon)
            else:
                rgb, target = np.split(read_pixels(f["pixels"], np.r_[ix, ix + horizon]), 2)
            for i in [0, 1, len(ix) // 2, len(ix) - 1]:
                np.testing.assert_array_equal(rgb[i], f["pixels"][ix[i]])
                np.testing.assert_array_equal(target[i], f["pixels"][ix[i] + horizon])
            put(name, rgb, target, states[ix], goal, hist, ep, start, groups[ep], seeds, horizon)
            del rgb, target
            print("prepared", name, round(time.perf_counter() - tic, 1), "s", flush=True)


if __name__ == "__main__":
    build()
