"""Interpret raw and linearly aligned swaps at the first decision, before feedback diverges."""

import numpy as np
from check_push import base, A8, CROSS, SEEDS, SIX, write
from metrics import OUT, table


def load(folder, name):
    with np.load(folder / "traces" / (name + ".npz")) as d:
        u = d["actions"][:, 0].astype("float64")
        assert np.isfinite(u).all()
        return u, d["states"][:, 0], d["histories"][:, 0], d["first"] > 0


def agreement(d, y):
    x, pos, hist, ok = d
    ref, pos0, hist0, ok0 = y
    np.testing.assert_array_equal(pos, pos0)
    np.testing.assert_array_equal(hist, hist0)
    norm = np.linalg.norm(ref, axis=1)
    delta = x - ref
    dist = np.linalg.norm(delta, axis=1)
    mask = (norm > 1e-6) & (np.linalg.norm(x, axis=1) > 1e-6)
    cosine = np.sum(x[mask] * ref[mask], 1) / (norm[mask] * np.linalg.norm(x[mask], axis=1))
    r2 = 1 - np.sum(delta**2) / np.sum((ref - ref.mean(0)) ** 2)
    return dict(
        n=len(x),
        mae=float(np.mean(np.abs(delta))),
        median_l2=float(np.median(dist)),
        p90_l2=float(np.quantile(dist, 0.90)),
        rmse=float(np.sqrt(np.mean(delta**2))),
        cosine=float(cosine.mean()),
        cos_n=int(mask.sum()),
        r2=float(r2),
        mean_norm=float(np.linalg.norm(x, axis=1).mean()),
        reference_norm=float(norm.mean()),
        both=int((ok0 & ok).sum()),
        lost=int((ok0 & ~ok).sum()),
        gained=int((~ok0 & ok).sum()),
    )


def response(ref, other, mode):
    a = load(ref, "novel")
    b = load(ref, mode)
    x = load(other, "novel")
    y = load(other, mode)
    for sample in [b, x, y]:
        np.testing.assert_array_equal(sample[1], a[1])
    np.testing.assert_array_equal(a[2], x[2])
    np.testing.assert_array_equal(b[2], y[2])
    if mode == "far":
        np.testing.assert_array_equal(a[2], b[2])
    else:
        assert mode == "cold" and not b[2].any()
    expected = b[0] - a[0]
    measured = y[0] - x[0]
    n = float(np.sum(expected**2))
    assert n > 0
    return dict(
        skill=1 - float(np.sum((measured - expected) ** 2)) / n,
        relative_size=float(np.linalg.norm(measured) / np.linalg.norm(expected)),
        cosine=float(np.sum(expected * measured) / (np.linalg.norm(expected) * np.linalg.norm(measured))),
        rmse=float(np.mean((expected - measured) ** 2) ** 0.5),
        n=len(a[0]),
    )


def process(seeds=SEEDS, partial=False):
    rows = []
    for seed in seeds:
        for test in SIX:
            if partial and any(not (base(seed) / g / "traces" / (test + ".npz")).is_file() for g in "BD"):
                continue
            native = {g: load(base(seed) / g, test) for g in "BD"}
            for pair in ["BD", "DB"]:
                for suffix in ["", "_lin"]:
                    target = CROSS / str(seed) / (pair + suffix)
                    if partial and not (target / "simulation" / (test + ".json")).is_file():
                        continue
                    data = load(target, test)
                    item = dict(training_seed=seed, test=test, pair=pair, aligned=bool(suffix))
                    for other in pair[::-1]:
                        val = agreement(data, native[other])
                        rows.append(
                            dict(
                                **item,
                                reference=other,
                                source="actor" if other == pair[1] else "encoder",
                                **val,
                            )
                        )
                if seed == 3072:
                    data = load(A8 / pair[1], test)
                    rows.append(
                        dict(
                            training_seed=seed,
                            test=test,
                            pair=pair[1] * 2,
                            aligned=False,
                            reference=pair[1],
                            source="device",
                            **agreement(data, native[pair[1]]),
                        )
                    )
    sensitivity = []
    for seed in seeds:
        for pair in ["BD", "DB"]:
            for suffix in ["", "_lin"]:
                for mode in ["far", "cold"]:
                    other = CROSS / str(seed) / (pair + suffix)
                    if partial and not (other / "simulation" / (mode + ".json")).exists():
                        continue
                    sensitivity.append(
                        dict(
                            seed=seed,
                            pair=pair,
                            aligned=bool(suffix),
                            intervention=mode,
                            **response(base(seed) / pair[1], other, mode),
                        )
                    )
    write(OUT / "response.json", sensitivity)
    table("response.csv", sensitivity)
    table("first_command.csv", rows)
    write(OUT / "first_command.json", rows)
    for r in rows:
        if r["test"] == "novel" and r["source"] == "actor":
            print(
                r["training_seed"],
                r["pair"],
                r["aligned"],
                "RMSE",
                round(r["rmse"], 4),
                "cosine",
                round(r["cosine"], 4),
                "R2",
                round(r["r2"], 4),
            )
    return rows


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    process(partial=a.partial)
