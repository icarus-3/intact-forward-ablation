"""Compare the exact training cache against independent full-precision, raw-image encodings.
Use 4 samples from every training trajectory already drawn for the exchange study.
No new training samples, test examples or controller calls.
"""

import argparse
import numpy as np
from check_push import P1, CROSS, SEEDS, read, write, digest
from cases import save_npz
from metrics import table


def labels(a, b):
    assert a.shape == b.shape == (67468, 192)
    c = a.astype("float64").reshape(-1, 4, 192)
    ref = b.astype("float64").reshape(-1, 4, 192)
    out = {}
    for name, r, q in [("z", ref, c), ("diff", np.diff(ref, axis=1), np.diff(c, axis=1))]:
        out[name + "_error"] = np.sum((r - q) ** 2, axis=(1, 2))
        out[name + "_scale"] = np.sum(r * r, axis=(1, 2))
        out[name + "_other_scale"] = np.sum(q * q, axis=(1, 2))
    return out


def score(d):
    row = {}
    for name in ["z", "diff"]:
        sig, other, err = [d[name + k].sum() for k in ("_scale", "_other_scale", "_error")]
        assert sig > 0 and other > 0 and err >= 0
        row[name + "_relative_l2"] = float(np.sqrt(err / sig))
        row[name + "_cosine"] = float((sig + other - err) / (2 * np.sqrt(sig * other)))
    return row


def run(s, g):
    import torch
    from frozen_cache import cache_path, source, subhash

    src = CROSS / str(s) / "alignment"
    h, meta = cache_path(s, g)
    assert meta
    dst = P1 / "sanity" / f"cache_{s}{g}.npz"
    policy = source(s, g, "cpu")
    model = policy.model
    assert policy.sha == meta["model_sha256"] == read(src / "fit.json")["models"][g]
    assert not model.training and all(not q.training for q in model.projector.modules())
    assert subhash(model.state_dict(), ["projector"]) == meta["projector_sha256"]
    x = np.load(h, mmap_mode="r")
    with np.load(CROSS / "split.npz") as f, np.load(src / "paired_z.npz") as z:
        ids = f["index"]
        assert np.all(np.diff(ids) > 0)
        assert len(ids) == 67468
        with torch.inference_mode():
            y = np.concatenate(
                [model.projector(torch.from_numpy(x[a])).numpy() for a in np.array_split(ids, 140)]
            )
        raw = labels(y, z[g])
    assert not any(policy.counts.values())
    assert subhash(model.state_dict(), ["projector"]) == meta["projector_sha256"]
    save_npz(dst, **raw)
    result = dict(
        seed=s,
        group=g,
        source_cache=meta["sha256"],
        model=policy.sha,
        split=digest(CROSS / "split.npz"),
        z=digest(src / "paired_z.npz"),
        sample_size=len(ids),
        episodes=len(ids) // 4,
        energies=digest(dst),
        **score(raw),
    )
    write(dst.with_suffix(".json"), result)
    print("REVIEWED", s, g, result["z_relative_l2"], result["diff_relative_l2"], flush=True)


def validate(cells):
    rows = []
    for c in cells:
        s, g = c[:4], c[4]
        path = P1 / "sanity" / f"cache_{c}.npz"
        out = read(path.with_suffix(".json"))
        rec = read(P1 / f"frozen/{s}/{g}/train/features.json")
        assert rec["sha256"] == out["source_cache"] and rec["model_sha256"] == out["model"]
        assert out["energies"] == digest(path)
        assert out["z"] == digest(CROSS / s / "alignment/paired_z.npz") and out["split"] == digest(
            CROSS / "split.npz"
        )
        with np.load(path) as d, np.load(CROSS / s / "alignment/paired_z.npz") as z:
            assert all(a.shape == (16867,) for a in d.values())
            ref = z[g].astype("float64").reshape(16867, 4, 192)
            for key, x in [("z", ref), ("diff", np.diff(ref, axis=1))]:
                np.testing.assert_allclose(np.sum(x * x, axis=(1, 2)), d[key + "_scale"], rtol=1e-8)
            for name, v in score(d).items():
                assert np.isclose(v, out[name])
        rows.append(out)
    table("precision.csv", rows)
    print(
        "Matched cache against primary full-precision features",
        [
            (c, round(row["z_relative_l2"], 5), round(row["diff_relative_l2"], 5))
            for c, row in zip(cells, rows)
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["run", "check"])
    p.add_argument("cells", nargs="*")
    a = p.parse_args()
    options = [str(s) + g for s in SEEDS for g in "BD"]
    cells = a.cells or options
    assert set(cells) <= set(options)
    if a.mode == "run":
        for c in cells:
            run(int(c[:4]), c[4])
    else:
        validate(cells)
