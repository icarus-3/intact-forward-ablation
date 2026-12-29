"""Verify complete 50-start cells, compare paired outcomes and export simple CSV sheets."""

import argparse, csv, math
from pathlib import Path
import numpy as np
from common import OUT, read, write, sha, order, harray, data_path, ROOT, SEEDS
from gate import records, paired
from retained import source, verify
from resume_eval import complete


def interval(k, n):
    assert 0 <= k <= n
    if not n:
        return None, None
    z = 1.959963984540054
    center = (k + z * z / 2) / (n + z * z)
    delta = z * math.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return tuple(round(100 * z, 2) for z in [max(0, center - delta), min(1, center + delta)])


def table(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def audit_episode(path, x):
    with np.load(path) as z:
        a, c, s, b, h = [z[k] for k in ("actions", "commands", "states", "blocks", "history")]
        assert c.shape == (len(a) + 1, 14) and s.shape == (len(c), 12)
        assert len(a) == x["commands"] and b.shape == h.shape == (x["decisions"], 5, 14)
        assert np.isfinite(a).all() and np.isfinite(s).all() and np.isfinite(c).all()
        np.testing.assert_array_equal(h[1:], b[:-1])
        np.testing.assert_array_equal(a, b.reshape(-1, 14)[: len(a)])
        np.testing.assert_array_equal(h[0], np.tile(c[0], (5, 1)))
        assert harray(z["first"]) == x["initial_view_sha256"]
        grip = (c[:, [6, 13]] < 0.2).all(1)
        touch = s[:, 10] > 0
        hits = (s[:, 2] > 0.8) & grip
        np.testing.assert_array_equal(s[:, 11].astype(bool), hits)
        assert not hits[:-1].any() and bool(hits[-1]) == x["success"]
        assert bool((grip & touch).any()) == x["contact_closed"]
        close = np.flatnonzero(grip)
        return dict(
            first_closed=int(close[0]) if len(close) else None,
            max_lift_mm=round(1000 * float((s[:, 2] - s[0, 2]).max()), 2),
        )


def inspect(tag, seed, deep=True):
    folder = source(tag, seed)
    summary, ret = verify(tag, seed)
    q = records(folder)
    stats = read(folder / "fit.json") if tag != "P" else {}
    source_name = "s1" if tag in ("P", "B", "D") else stats["exp"]
    desc = read(data_path(source_name) / "data.json")
    stamp = read(folder / "audit_test.json")
    if tag not in ["B", "D", "P"]:
        complete(tag, seed)
        assert stats["history" if "history" in stats else "metrics"] == sha(folder / "metrics.jsonl")
        assert stats["windows"] == desc["windows"]
        assert stats["train_episodes"] == desc["success"]
        assert harray(order(stats["windows"], seed, stats["steps"], stats["batch"])) == stats["order"]
    if tag != "P":
        assert stats["data_sha256"] == desc["data_sha256"] and stats["goal_sha256"] == desc["goal_sha256"]
        assert stats["seed"] == seed and stats["batch"] == 16
        if stats.get("export"):
            assert stats["export"]["predictor_calls"] == 0 and stats["export"]["actor_sha256"] == sha(
                folder / "actor.pt"
            )
            assert [stats[k] for k in ("goal_weight", "sigreg_weight", "local_weight", "sadl_weight")] == [
                0.05,
                0.015,
                0.1,
                0,
            ]
            assert stats["prediction_weight"] == int(stats.get("condition", tag) == "D")
    details = []
    keys = (
        "seed",
        "model",
        "goal_matches",
        "goal_id",
        "nearest_train_id",
        "contact",
        "contact_closed",
        "grip",
        "grasp",
        "commands",
        "decisions",
        "success",
        "predictor_calls",
        "feedback_interval",
        "trace",
        "actor_sha256",
        "goal_sha256",
        "initial_view_sha256",
        "initial_state_sha256",
    )
    for i, x in enumerate(q):
        assert i == x["index"] and x["training_seed"] == (seed if tag != "P" else 0)
        diag = audit_episode(folder / "runs/test" / f"{i:03d}.npz", x) if deep else {}
        m = ret.get(i, {})
        details.append(
            dict(
                tag=tag,
                train_seed=x["training_seed"],
                dataset=source_name,
                index=i,
                **{k: x[k] for k in keys},
                held=m.get("held", False),
                dual=m.get("native_dual", False),
                hold_ticks=m.get("supported_ticks"),
                **diag,
            )
        )
    n = len(details)
    a = summary["native"]
    h = summary["verified"]

    def median(s):
        return float(np.median(s)) if s else None

    m = dict(
        tag=tag,
        train_seed=details[0]["train_seed"],
        dataset=source_name,
        demonstrations=desc["success"],
        steps=stats.get("steps", 0),
        parameters=stats.get("parameters", 0),
        kind=stats.get("kind", "mean"),
        n=n,
        native=a,
        held=h,
        dual=summary["dual"],
        native_pct=round(100 * a / n, 2),
        held_pct=round(100 * h / n, 2),
        native_lower=interval(a, n)[0],
        native_upper=interval(a, n)[1],
        held_lower=interval(h, n)[0],
        held_upper=interval(h, n)[1],
        **{
            k: sum(bool(x[k]) for x in details)
            for k in ("goal_matches", "contact", "grip", "contact_closed", "grasp")
        },
        **{
            f"model_{m}_{k}": sum(x["model"] == m and (k == "n" or x[k]) for x in details)
            for m in (0, 2)
            for k in ("n", "success", "held")
        },
        successful_median_commands=median([x["commands"] for x in q if x["success"]]),
        commands=sum(x["commands"] for x in q),
        decisions=sum(x["decisions"] for x in q),
        audited_physics=len(stamp["physics"]),
        predictor_calls=sum(x["predictor_calls"] for x in q),
        fit_seconds=round(stats["seconds"], 2) if stats else None,
        windows=desc["windows"],
        order=stats.get("order"),
        init=stats.get("init"),
        data_sha256=desc["data_sha256"],
        bank=desc["goal_sha256"],
        actor_sha256=details[0]["actor_sha256"],
        audit=sha(folder / "audit_test.json"),
    )
    assert sum(x["success"] for x in details) == a and sum(x["held"] for x in details) == h
    return dict(summary=m, rows=details, source=q)


def contrast(a, b):
    one, two = [c["summary"] for c in (a, b)]
    assert one["bank"] == two["bank"]
    if (
        one["dataset"] == two["dataset"]
        and one["steps"] == two["steps"]
        and one["train_seed"] == two["train_seed"]
    ):
        assert one["order"] == two["order"]
    pairs = []
    for metric in ("success", "held"):

        def form(g):
            return [dict(x, success=y[metric]) for x, y in zip(g["source"], g["rows"], strict=True)]

        res = paired(form(a), form(b))
        n = len(a["rows"])
        probs = [res[k] / n for k in ("wins", "losses", "draws")]
        sample = np.random.default_rng(5657).multinomial(n, probs, size=50000)
        ci = np.quantile((sample[:, 0] - sample[:, 1]) * 100 / n, [0.025, 0.975])
        pairs.append(
            dict(
                first=one["tag"],
                other=two["tag"],
                seed=one["train_seed"],
                reference_seed=two["train_seed"],
                metric=metric,
                episodes=n,
                **res,
                low_pp=float(ci[0]),
                high_pp=float(ci[1]),
            )
        )
    return pairs


def save(path, groups):
    table(path / "cells.csv", [x["summary"] for x in groups])
    table(path / "episodes.csv", [r for x in groups for r in x["rows"]])
    pairs = []
    for i, a in enumerate(groups):
        x = a["summary"]
        for b in groups[:i]:
            y = b["summary"]
            if x["bank"] != y["bank"] or (y["train_seed"] and x["train_seed"] != y["train_seed"]):
                continue
            pairs.extend(contrast(a, b))
    table(path / "paired.csv", pairs)
    write(
        path / "summary.json",
        dict(
            cells=[r["summary"] for r in groups],
            pairs=pairs,
            bootstrap="50,000 paired scene resamples within training seed, 95% percentile interval in points. No seed variance or multiple-comparison adjustment.",
            code=sha(ROOT / "p2/evidence.py"),
        ),
    )
    return pairs


if __name__ == "__main__":
    from dispatch import build

    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["short", "official", "endpoints", "middle"])
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=[3073, 3074])
    a = p.parse_args()
    cells = [inspect(tag, seed) for tag, seed, cmd in build(a.phase, a.seeds)]
    output = OUT / "tables" / (a.phase + "-" + "-".join(map(str, a.seeds)))
    save(output, cells)
    print("EXPORTED TABLES", output)
