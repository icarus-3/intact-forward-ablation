"""Read-only inputs for offline supervised probes, isolated from the closed-loop controller."""

import time
import numpy as np
from cases import as_sha, save_npz, load_case
from design import DATA, read
from locations import CACHE, PROTOCOL


def build():
    import h5py
    import hdf5plugin  # noqa: F401

    tic = time.perf_counter()
    novel = load_case("novel")
    # Same support for the probe fitting and test splits, no goal frames in the visual inputs.
    tr = np.array(read(PROTOCOL / "episodes.json")["splits"]["train"])
    lens = np.load(PROTOCOL / "episode_lengths.npy")
    tr = tr[lens[tr] >= 61]
    valid = novel["episode"]
    assert set(tr).isdisjoint(valid) and len(valid) == 1818
    ep = np.r_[tr, valid]
    offsets = np.cumsum(lens) - lens
    t = np.r_[np.random.default_rng(20260523).integers(10, lens[tr] - 50), novel["start"]]
    ix = t + offsets[ep]
    assert np.all(t >= 10) and np.all(t + 50 < lens[ep])
    with h5py.File(DATA, "r", swmr=True) as f:
        S = f["state"][:].astype("float64")
        A = f["action"][:]
        state = S[ix]
        future5, future25 = S[ix + 5], S[ix + 25]
        past = A[ix[:, None] + np.arange(-5, 0)]
        actions = A[ix[:, None] + np.arange(25)]
        np.testing.assert_array_equal(novel["initial"], state[len(tr) :])
        np.testing.assert_array_equal(novel["target"], future25[len(tr) :])
        np.testing.assert_array_equal(novel["history"], past[len(tr) :])
        path = CACHE / "probe-current.npy"
        frames = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(len(ix), 224, 224, 3))
        pixels = f["pixels"]
        for j, x in enumerate(ix[: len(tr)]):
            frames[j] = pixels[x]
            if (j + 1) % 4000 == 0:
                print(j + 1, "training frames in", round(time.perf_counter() - tic, 1), "s", flush=True)
        frames[len(tr) :] = novel["view"]
        frames.flush()
        for j in [0, 1, 2000, 5500, len(tr) - 1, len(tr), len(ix) - 1]:
            np.testing.assert_array_equal(frames[j], pixels[ix[j]])
    assert np.isfinite(actions).all() and np.isfinite(past).all()
    save_npz(
        PROTOCOL / "probe_input.npz",
        train_n=len(tr),
        ep=ep,
        start=t,
        history=past,
        actions=actions,
        state=state,
        future5=future5,
        future25=future25,
        rgb_sha256=as_sha(frames),
    )
    print(
        "Probe inputs",
        len(tr),
        "train and",
        len(valid),
        "held-out, seconds",
        round(time.perf_counter() - tic, 1),
    )


if __name__ == "__main__":
    build()
