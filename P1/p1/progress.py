"""Where in a rollout does a paired difference appear?
All cases stay in all denominators. This is a timing description, not a feedback-frequency intervention.
"""

import argparse
import numpy as np
from check_push import read, write, SIX, SEEDS
from metrics import OUT, load_cases, ORDER, SOURCES, table, flat, stats


def run(seeds):
    with np.load(OUT / "first.npz") as f:
        raw = dict(f)
    summary = read(OUT / "statistics.json")
    assert seeds == summary["seeds"]
    inputs = load_cases()
    out = {}
    records = []
    by_case = []
    for test in SIX:
        clusters = inputs[SOURCES[test][0]]["cluster"]
        ref = summary["conditions"][test]
        groups = [g for g in ORDER if g in ref["rates"]]
        if not groups:
            continue
        y = {g: np.stack([raw[f"{s}/{g}/{test}"] for s in seeds]) for g in groups}
        assert all(np.all((m >= 0) & (m <= 50)) for m in y.values())
        out[test] = {}
        for stop in range(5, 51, 5):
            scored = {g: (a > 0) & (a <= stop) for g, a in y.items()}
            a = stats(scored, clusters, seeds)
            for kind in ["rates", "effects"]:
                for r in flat(test, kind, a[kind], seeds, ref["n"], ref["clusters"]):
                    records.append(dict(step=stop, **r))
            out[test][str(stop)] = dict(rates=a["rates"], effects=a["effects"])
            if stop == 50:
                for key in ["rates", "effects"]:
                    for g, c in a[key].items():
                        assert np.isclose(c["mean"], ref[key][g]["mean"])
                        np.testing.assert_allclose(c["by_seed"], ref[key][g]["by_seed"], atol=1e-6)
                    assert a[key].keys() == ref[key].keys()
            for i, s in enumerate(seeds):
                for k in np.unique(clusters):
                    idx = clusters == k
                    by_case.append(
                        dict(
                            seed=s,
                            condition=test,
                            cluster=int(k),
                            step=stop,
                            n=int(idx.sum()),
                            **{g: int(scored[g][i, idx].sum()) for g in groups},
                        )
                    )
        final = {g: (v > 5) for g, v in y.items()}
        late = stats(final, clusters, seeds)
        out[test]["after5"] = dict(rates=late["rates"], effects=late["effects"])
        for kind in ("rates", "effects"):
            for k, row in late[kind].items():
                lhs = out[test]["5"][kind][k]["mean"] + row["mean"]
                assert abs(lhs - ref[kind][k]["mean"]) < 1e-6
            for r in flat(test, kind, late[kind], seeds, ref["n"], ref["clusters"]):
                records.append(dict(step="after5", **r))
    table("timing.csv", records)
    table("timing_by_scene.csv", by_case)
    write(OUT / "timing.json", dict(seeds=seeds, tests=out))
    print(
        "First and remaining D-B",
        [(t, round(out["novel"][t]["effects"]["D-B"]["mean"], 2)) for t in ["5", "25", "50", "after5"]],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    run(p.parse_args().seeds)
