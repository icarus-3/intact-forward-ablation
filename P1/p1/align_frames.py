"""Training-only image pairs. No held-out initial pose is admitted to this file."""

from pathlib import Path
import sys
import numpy as np
import h5py
import hdf5plugin  # noqa: F401
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "a8"))
from design import digest, read, write
from locations import PROTOCOL
from cases import as_sha, save_npz

BASE = ROOT / "results/p1/transfer"
TARGET = ROOT / ".cache/p1/matched.h5"
K = 4


def select(protocol=PROTOCOL):
    info = read(protocol / "episodes.json")
    groups = np.load(protocol / "episode_groups.npy")
    lengths = np.load(protocol / "episode_lengths.npy").astype("int64")
    tr = np.array(info["splits"]["train"])
    test = np.array(info["splits"]["test"])
    assert not set(groups[tr]) & set(groups[test]) and len(tr) == 16867
    train_len = lengths[tr]
    offsets = train_len.cumsum() - train_len
    rng = np.random.default_rng(48570)
    val = np.sort(rng.permutation(np.unique(groups[tr]))[:17])
    use = np.isin(groups[tr], val)
    local = np.vstack([np.sort(rng.choice(n, K, replace=False)) for n in train_len])
    idx = (offsets[:, None] + local).ravel()
    assert (np.diff(idx) > 0).all()
    return dict(
        index=idx,
        episode=np.repeat(tr, K),
        within=local.ravel(),
        group=np.repeat(groups[tr], K),
        val=np.repeat(use, K),
        train_ep=np.repeat(np.arange(len(tr)), K),
    )


def generate():
    target = TARGET
    target.parent.mkdir(exist_ok=True, parents=True)
    d = select()
    index = d["index"]
    n = len(index)
    assert n == 67468 and (~d["val"]).sum() == 60600
    if (BASE / "split.json").exists():
        info = read(BASE / "split.json")
        assert info["frames_sha256"] == digest(target)
        with np.load(BASE / "split.npz") as x:
            for k, v in d.items():
                np.testing.assert_array_equal(x[k], v)
        print("Existing aligned training frames verified", flush=True)
        return
    tmp = target.with_suffix(".temporary")
    t = time.monotonic()
    src = ROOT / "grouped/train.h5"
    assert read(ROOT / "grouped/episodes.json") == read(PROTOCOL / "episodes.json")
    sig = []
    with h5py.File(src, "r", swmr=True) as f, h5py.File(tmp, "w") as out:
        pixels = f["pixels"]
        assert pixels.is_virtual and len(pixels) == 2097164
        assert np.array_equal(d["index"], f["ep_offset"][:][d["train_ep"]] + d["within"])
        arr = out.create_dataset(
            "frames", (n, 224, 224, 3), dtype="uint8", chunks=(20, 224, 224, 3), compression="lzf"
        )
        for key, value in d.items():
            out.create_dataset(key, data=value)
        last = 0
        for lo in range(0, len(pixels), 1000):
            hi = min(lo + 1000, len(pixels))
            begin, end = np.searchsorted(index, [lo, hi])
            assert begin == last
            if end > begin:
                sample = pixels[lo:hi][index[begin:end] - lo]
                sig.append(as_sha(index[begin:end], sample))
                arr[begin:end] = sample
            last = end
            if lo % 100000 == 0:
                print("Gather", lo, end, round(time.monotonic() - t, 1), flush=True)
        assert last == n
        for ix in np.linspace(0, n - 1, 30, dtype=int):
            np.testing.assert_array_equal(arr[ix], pixels[index[ix]])
    tmp.replace(target)
    save_npz(BASE / "split.npz", **d)
    report = dict(
        n=n,
        frames_per_episode=K,
        fit=int((~d["val"]).sum()),
        check=int(d["val"].sum()),
        fit_poses=150,
        check_poses=17,
        selection_seed=48570,
        partition_sha256=digest(PROTOCOL / "episodes.json"),
        split_sha256=digest(BASE / "split.npz"),
        frames_sha256=digest(target),
        pixel_blocks=as_sha(np.asarray(sig)),
        seconds=time.monotonic() - t,
    )
    write(BASE / "split.json", report)
    print("Verified paired frames", report, flush=True)


if __name__ == "__main__":
    generate()
