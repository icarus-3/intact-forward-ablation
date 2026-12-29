"""Verify independent live re-evaluations against the archived trial slices (NumPy only)."""

import argparse
import numpy as np
from check_push import P1, SEEDS, base, CROSS, read, digest
from cases import as_sha
from metrics import table


def verify_records(seed, full):
    path = P1 / "sanity" / ("recheck_" + str(seed) + ("_full" if full else "") + ".json")
    data = read(path)
    expected = ["BB", "DD", "BD", "DB", "BD_lin", "DB_lin"] + (["frozen_B", "frozen_D"] if full else [])
    assert [d["label"] for d in data] == expected
    rows = []
    for rec in data:
        g = rec["label"]
        assert rec["seed"] == seed and rec["offset"] == 0 and rec["n"] == 100 and rec["condition"] == "novel"
        if g in ("BB", "DD"):
            folder = base(seed) / g[0]
        elif g.startswith("frozen_"):
            folder = P1 / "frozen" / str(seed) / g[-1]
        else:
            folder = CROSS / str(seed) / g
        ref = folder / "traces/novel.npz"
        info = read(ref.with_suffix(".json"))
        assert digest(ref) == info["trace_sha256"] == rec["trace"]
        assert info["signatures"]["model_sha256"] == rec["model"]
        with np.load(ref) as d:
            for field in ("actions", "histories", "states", "first", "active"):
                assert rec["exact"][field] == as_sha(d[field][:100])
            assert int((d["first"][:100] > 0).sum()) == rec["success"]
            counts = rec["count"]
            assert counts["actor_examples"] == int(d["active"][:100].sum())
            assert counts["actor"] == counts["actor_core"] and all(
                counts[x] == 0 for x in ("prediction_core", "pred_proj", "predictor", "solver")
            )
        rows.append(
            dict(
                seed=seed,
                label=g,
                n=100,
                hits=rec["success"],
                blocks=counts["actor_examples"],
                model=rec["model"],
                raw=rec["trace"],
            )
        )
    return rows


def main(partial=False):
    rows = []
    for s in SEEDS:
        if partial and not (P1 / f"sanity/recheck_{s}_full.json").is_file():
            if (P1 / f"sanity/recheck_{s}.json").is_file():
                rows += verify_records(s, False)
            continue
        rows += verify_records(s, True)
    assert rows
    table("repeat_recomposition.csv", rows)
    print(
        "Recomputed from raw images and models, exact replay",
        len(rows) * 100,
        "episodes",
        sum(r["blocks"] for r in rows),
        "blocks",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--partial", action="store_true")
    main(p.parse_args().partial)
