"""Paired statistics for fixed training seeds and identical evaluation cases."""

from __future__ import annotations
import argparse
import csv
import numpy as np
from check_push import P1, A8, CROSS, SIX, SEEDS, GROUPS, verify_push, read, write, verify
from locations import SOURCES
from contrasts import aggregate, draws, boot_rates, contrast_stats

OUT = P1 / "summary"
BOOT = 20000
RNG = 20261225
ORDER = [
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "BD",
    "DB",
    "BD_lin",
    "DB_lin",
    "frozen_B",
    "frozen_D",
    "frozen_h_B",
    "frozen_h_D",
]
COMPARISONS = {
    "D-B": {"D": 1, "B": -1},
    "E-D": {"E": 1, "D": -1},
    "frozen_D-B": {"frozen_D": 1, "frozen_B": -1},
    "frozen_change": {"frozen_D": 1, "frozen_B": -1, "D": -1, "B": 1},
    "frozen_B-native": {"frozen_B": 1, "B": -1},
    "frozen_D-native": {"frozen_D": 1, "D": -1},
    "h_D-B": {"frozen_h_D": 1, "frozen_h_B": -1},
    "h_change": {"frozen_h_D": 1, "frozen_h_B": -1, "D": -1, "B": 1},
    "projection_change": {"frozen_h_D": 1, "frozen_h_B": -1, "frozen_D": -1, "frozen_B": 1},
}
for k in ("BD", "DB"):
    native = k[1]
    COMPARISONS[k + "-native"] = {k: 1, native: -1}
    COMPARISONS[k + "_lin-native"] = {k + "_lin": 1, native: -1}
    COMPARISONS[k + "_lin-raw"] = {k + "_lin": 1, k: -1}
    COMPARISONS[k + "_lin-donor"] = {k + "_lin": 1, k[0]: -1}


def table(filename, records):
    if not records:
        return
    p = OUT / filename
    p.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for row in records for key in row))
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows(records)


def line(values, low, high):
    per = np.asarray(values, dtype="float64")
    row = dict(
        mean=float(per.mean()),
        lo=float(low),
        hi=float(high),
        by_seed=per.tolist(),
        pos=int((per > 1e-10).sum()),
        neg=int((per < -1e-10).sum()),
        minimum=float(per.min()),
        maximum=float(per.max()),
    )
    if len(per) > 1:
        loo = (per.sum() - per) / (len(per) - 1)
        row.update(sd=float(per.std(ddof=1)), omit_min=float(loo.min()), omit_max=float(loo.max()))
    return row


def stats(cell, clusters, seeds):
    """cell is seed x episode. Cluster membership stays paired across all training seeds."""
    labels = list(cell)
    x = np.stack([cell[g] for g in labels], axis=-1).astype("float64")
    assert x.ndim == 3 and x.shape[:2] == (len(seeds), len(clusters))
    mean = x.mean(0)
    total, count = aggregate(clusters, mean)
    point = x.mean(1) * 100
    draws_rates = np.vstack([100 * (k @ total) / (k @ count)[:, None] for k in draws(len(count), BOOT, RNG)])
    limits = np.percentile(draws_rates, [2.5, 97.5], axis=0)
    estimates = {}
    for i, g in enumerate(labels):
        estimates[g] = dict(**line(point[:, i], *limits[:, i]), hits=[int(a) for a in x[:, :, i].sum(1)])
    effects = {}
    for name, weights in COMPARISONS.items():
        if not set(weights) <= set(labels):
            continue
        v = np.array([weights.get(g, 0) for g in labels])
        sample = draws_rates @ v
        bounds = np.percentile(sample, [2.5, 97.5])
        item = line(point @ v, *bounds)
        episode = x @ v
        if len(weights) == 2:
            item.update(gains=(episode > 0).sum(1).tolist(), drops=(episode < 0).sum(1).tolist())
        group = total @ v / count
        item.update(
            positive_groups=int((group > 1e-9).sum()),
            negative_groups=int((group < -1e-9).sum()),
            min_group=float(group.min() * 100),
            max_group=float(group.max() * 100),
        )
        effects[name] = item
    recovery = {}
    for key in ("BD", "DB"):
        if {key, key + "_lin", key[1]} <= set(labels):
            gap = estimates[key[1]]["mean"] - estimates[key]["mean"]
            gain = estimates[key + "_lin"]["mean"] - estimates[key]["mean"]
            if gap > 1e-6:
                recovery[key] = gain / gap
    return dict(
        n=len(clusters),
        clusters=len(count),
        seeds=list(seeds),
        rates=estimates,
        effects=effects,
        recovery=recovery,
    )


def flat(condition, kind, values, seeds, n, clusters):
    rows = []
    for name, row in values.items():
        lists = [k for k, v in row.items() if isinstance(v, list)]
        scalar = {k: v for k, v in row.items() if k not in lists}
        item = dict(
            condition=condition, kind=kind, comparison=name, n_per_seed=n, n_clusters=clusters, **scalar
        )
        for k in lists:
            item.update({f"{k}_{q}": v for q, v in zip(seeds, row[k])})
        rows.append(item)
    return rows


def factorial(cell, clusters, seeds):
    labels = list(GROUPS)
    x = np.stack([cell[g] for g in labels], axis=2).astype(float)
    point, leave, samples = boot_rates(x.mean(0), clusters)
    fac = contrast_stats((point, leave, samples))
    from contrasts import CONTRASTS

    for key, r in fac["effects"].items():
        r["by_seed"] = (x.mean(1) @ CONTRASTS[key] * 100).tolist()
    return fac["effects"]


def load_cases():
    cases, _ = verify.protocol(A8)
    return cases


def outcome_condition(data, seeds, name, mask=None):
    labels = [g for g in ORDER if all(f"{seed}/{g}/{name}" in data for seed in seeds)]
    z = {g: np.stack([data[f"{s}/{g}/{name}"] > 0 for s in seeds]) for g in labels}
    if mask is not None:
        z = {g: t[:, mask] for g, t in z.items()}
    return z


def test_splits(cases):
    d = cases["novel"]
    motion = verify.validity(d)
    for name in SIX:
        src = SOURCES[name][0]
        yield name, name, np.ones(len(cases[src]["initial"]), bool)
    yield "novel_motion", "novel", motion
    yield "novel_not_near", "novel", ~d["near"]
    yield "novel_motion_not_near", "novel", motion & ~d["near"]


def summarize(data, cases, seeds):
    result = {}
    compact = []
    for name, test, mask in test_splits(cases):
        cell = outcome_condition(data, seeds, test, mask)
        if not cell:
            continue
        clusters = cases[SOURCES[test][0]]["cluster"][mask]
        st = stats(cell, clusters, seeds)
        result[name] = st
        for k in ("rates", "effects"):
            compact += flat(name, k, st[k], seeds, len(clusters), st["clusters"])
        if name == "novel" and set(GROUPS) <= set(cell):
            st["factorial"] = factorial(cell, clusters, seeds)
            compact += flat(name, "factorial", st["factorial"], seeds, len(clusters), st["clusters"])
    return result, compact


def diagnostic_interactions(data, cases, seeds):
    """Matched condition changes. Positive means larger treatment effect in the second condition."""
    rows = []
    for a, b in [("novel", "cold"), ("novel", "far"), ("standard", "short"), ("standard", "elbow")]:
        u = outcome_condition(data, seeds, a)
        v = outcome_condition(data, seeds, b)
        if not u or not v:
            continue
        c1 = cases[SOURCES[a][0]]
        c2 = cases[SOURCES[b][0]]
        np.testing.assert_array_equal(c1["cluster"], c2["cluster"])
        np.testing.assert_array_equal(c1["initial"], c2["initial"])
        for tag, left, right in [
            ("D-B", "D", "B"),
            ("E-D", "E", "D"),
            ("frozen_D-B", "frozen_D", "frozen_B"),
        ]:
            if {left, right} <= set(u) & set(v):
                d = (v[left].astype(float) - v[right]) - (u[left].astype(float) - u[right])
                t, n = aggregate(c1["cluster"], d.mean(0))
                s = np.concatenate([100 * (w @ t) / (w @ n) for w in draws(len(n), BOOT, RNG)])
                rows.append(
                    dict(start=a, end=b, effect=tag, **line(100 * d.mean(1), *np.percentile(s, [2.5, 97.5])))
                )
    return rows


def device_check(data):
    rows = []
    for g in GROUPS:
        if f"3072/{g}/novel" not in data:
            continue
        a = np.load(A8 / g / "traces/novel.npz")["first"]
        b = data[f"3072/{g}/novel"]
        diff = (b > 0).astype(int) - (a > 0)
        rows.append(
            dict(
                group=g,
                previous_hits=int((a > 0).sum()),
                desktop_hits=int((b > 0).sum()),
                different_hits=int((diff != 0).sum()),
                different_first=int((a != b).sum()),
                gained=int((diff > 0).sum()),
                lost=int((diff < 0).sum()),
                change_pp=float(100 * diff.mean()),
            )
        )
    return rows


def episodes(data, cases):
    with (OUT / "episodes.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["seed", "case", "index", "cluster", "episode", "start", "condition", "success", "first_success"]
        )
        for path, first in sorted(data.items()):
            s, group, name = path.split("/")
            d = cases[SOURCES[name][0]]
            for i, hit in enumerate(first):
                w.writerow(
                    [
                        int(s),
                        name,
                        i,
                        int(d["cluster"][i]),
                        int(d["episode"][i]),
                        int(d["start"][i]),
                        group,
                        int(hit > 0),
                        int(hit),
                    ]
                )


def build(seeds, partial=False):
    data, raw, cases = verify_push(partial)
    table("counts.csv", raw)
    episodes(data, cases)
    report, records = summarize(data, cases, seeds)
    table("paired.csv", records)
    dr = device_check(data)
    table("device.csv", dr)
    aux = diagnostic_interactions(data, cases, seeds)
    rows = []
    for r in aux:
        rows.append(
            {
                **{k: v for k, v in r.items() if k != "by_seed"},
                **{str(s): v for s, v in zip(seeds, r["by_seed"])},
            }
        )
    table("condition_changes.csv", rows)
    align = {}
    for seed in seeds:
        path = CROSS / str(seed) / "alignment/fit.json"
        if path.exists():
            align[str(seed)] = read(path)["checks"]
    payload = dict(
        seeds=seeds,
        conditions=report,
        changes=aux,
        drift=dr,
        alignment=align,
        bootstrap=dict(
            seed=RNG, draws=BOOT, unit="matched scene clusters, fixed training seeds", confidence=0.95
        ),
    )
    write(OUT / "statistics.json", payload)
    for name, z in report.items():
        print(name, z["n"], " ".join(f"{k}={v['mean']:.2f}" for k, v in z["rates"].items()))
    return payload


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    build(a.seeds, a.partial)
