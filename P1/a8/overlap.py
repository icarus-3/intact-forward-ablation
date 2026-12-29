"""Look for training pairs that meet both endpoint tolerances, independent of the evaluated policies."""

import numpy as np
from scipy.spatial import cKDTree
from cases import save_npz
from locations import PROTOCOL
from design import DATA, N, read, write, digest


def emb(s):
    a = s[:, 4]
    return np.column_stack(
        [s[:, :4] / 20, np.sin(a) / (2 * np.sin(np.pi / 18)), np.cos(a) / (2 * np.sin(np.pi / 18))]
    )


def hit(s, target):
    d = s - target
    return (np.linalg.norm(d[:, :4], axis=1) < 20) & (
        np.abs((d[:, 4] + np.pi) % (2 * np.pi) - np.pi) < np.pi / 9
    )


def main():
    import h5py
    import hdf5plugin  # noqa: F401

    with h5py.File(DATA, "r", swmr=True) as f:
        states = f["state"][:, :5].astype(np.float64)
        lengths = f["ep_len"][:].astype(np.int64)
        offsets = f["ep_offset"][:]
    train = read(PROTOCOL / "episodes.json")["splits"]["train"]
    # A 40-row clip supervising t -> t+25 starts at t-10. Each training window contributes one such pair.
    starts = np.concatenate([np.arange(offsets[e] + 10, offsets[e] + lengths[e] - 29) for e in train])
    assert len(starts) == N
    first = states[starts]
    last = states[starts + 25]
    tree = cKDTree(np.column_stack((emb(first), emb(last))))
    report = {}
    answers = {}
    for k in ["novel", "seen", "p0"]:
        with np.load(PROTOCOL / (k + ".npz")) as d:
            a, b = d["initial"][:, :5].astype("float64"), d["target"][:, :5].astype("float64")
        pairs = np.column_stack([emb(a), emb(b)])
        exact = np.empty(len(a), np.int32)
        near = np.empty_like(exact)
        for i, z in enumerate(pairs):
            # L-infinity is only a necessary prefilter. Check the four-dimensional distance and angle exactly.
            js = np.asarray(tree.query_ball_point(z, 1.000000001, p=np.inf), dtype="int64")
            valid = hit(first[js], a[i]) & hit(last[js], b[i])
            near[i] = int(valid.sum())
            exact[i] = int(np.sum((first[js] == a[i]).all(1) & (last[js] == b[i]).all(1)))
        for i in [0, 71, 132]:
            np.testing.assert_equal(near[i], np.count_nonzero(hit(first, a[i]) & hit(last, b[i])))
        if k == "seen":
            assert (exact >= 1).all()
        answers[k + "_exact"] = exact
        answers[k + "_within"] = near
        report[k] = dict(
            n=len(a),
            exact_both=int((exact > 0).sum()),
            within_both=int((near > 0).sum()),
            without_near_pair=int((near == 0).sum()),
            max_matches=int(near.max()),
        )
        print(k, report[k], flush=True)
    p = PROTOCOL / "overlap.npz"
    save_npz(p, **answers)
    write(
        PROTOCOL / "overlap.json",
        dict(
            results=report,
            train_pairs=N,
            sha256=digest(p),
            criterion="Both t and t+25 satisfy push and object joint position distance <20 and angle difference <20 degrees, ignoring velocity and action history.",
        ),
    )


if __name__ == "__main__":
    main()
