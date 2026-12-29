"""Estimate the effect of withholding all RGB updates on previously trained 3D controllers."""

import argparse
import numpy as np
from check_push import SEEDS, read, write
from metrics import OUT, BOOT, RNG, draws, stats, line, table
from rt_tables import RT, trial, validate_fit, validate_data, sha


def matched(difference):
    # Different controllers and conditions share the exact same resampled scene ids.
    a = np.asarray(difference, dtype="float64")
    n = a.shape[1]
    assert a.ndim == 2 and n == 50
    estimates = np.concatenate([counts @ a.mean(0) * 100.0 / n for counts in draws(n, BOOT, RNG)])
    out = line(100 * a.mean(1), *np.percentile(estimates, [2.5, 97.5]))
    out.update(positive_scenes=int((a.mean(0) > 0).sum()), negative_scenes=int((a.mean(0) < 0).sum()))
    return out


def feedback(a):
    dg = {g: a["live_" + g] - a["still_" + g] for g in "BD"}
    out = {g: matched(dg[g]) for g in "BD"}
    for g in "BD":
        out[g].update(gains=(dg[g] > 0).sum(1).tolist(), drops=(dg[g] < 0).sum(1).tolist())
    out["D-B"] = matched(dg["D"] - dg["B"])
    return out


def analyze(task, seeds):
    data, bank = validate_data(task)
    primary = read(OUT / f"robotwin/{task}_clean_test.json")
    assert primary["actor_replay"] and primary["n"] == 50
    assert set(seeds) <= set(primary["seeds"])
    observations = []
    for seed in seeds:
        for g in "BD":
            src = RT / task / "clean" / str(seed) / g
            dest = RT / "still" / task / str(seed) / g
            fit = validate_fit(src, data, seed, g)
            audit = read(dest / "audit_test.json")
            assert audit["actor_sha256"] == fit["export"]["actor_sha256"] and audit["episodes"] == 50
            assert audit["actor_max_error"] == 0.0 and audit["first_only"] and audit["same_first_block"]
            assert audit["group"] == g and audit["seed"] == seed and audit["task"] == task
            assert audit["exp"] == "still" and audit["split"] == "test"
            paired = []
            for j in range(50):
                live = trial(src, "test", j, fit, data, bank)
                fixed = trial(dest, "test", j, fit, data, bank)
                assert fixed["image_input"] == "first_only" and fixed["vision_updates_after_reset"] == 0
                assert fixed["exp"] == "still" and live["exp"] == "clean"
                for k in (
                    "seed",
                    "index",
                    "side",
                    "model",
                    "initial_state_sha256",
                    "initial_view_sha256",
                    "goal_sha256",
                    "actor_sha256",
                    "start",
                    "limit",
                    "supplied_prefix",
                    "goal_id",
                    "nearest_train_id",
                    "feedback_interval",
                ):
                    assert fixed[k] == live[k], (seed, g, j, k)
                assert live["seed"] == primary["scene_seeds"][j]
                fn = f"runs/test/{j:03d}.npz"
                with np.load(dest / fn) as a, np.load(src / fn) as b:
                    assert sha(a["views"][0]) == fixed["input_sha256"]
                    for k, u in [
                        ("views", 1),
                        ("history", 1),
                        ("blocks", 1),
                        ("states", 6),
                        ("commands", 6),
                        ("actual", 6),
                    ]:
                        np.testing.assert_array_equal(a[k][:u], b[k][:u])
                paired.append(fixed)
                observations.extend([live, fixed])
            assert audit["decisions"] == sum(x["decisions"] for x in paired)
            assert {a["success"] for a in audit["physics"]} == {f["success"] for f in paired}
            for rec in audit["physics"]:
                assert paired[rec["index"]]["trace"] == rec["trace"] and rec["max_error"] == 0.0
    rows = []
    metrics = {}
    for k in ["success", "contact_closed", "grasp", "sustained"]:
        a = {
            key + "_" + g: np.array(
                [
                    [
                        r[k]
                        for r in observations
                        if r["training_seed"] == s and r["group"] == g and r["exp"] == exp
                    ]
                    for s in seeds
                ],
                dtype="float64",
            )
            for key, exp in [("live", "clean"), ("still", "still")]
            for g in "BD"
        }
        assert all(x.shape == (len(seeds), 50) for x in a.values())
        x = {
            key: stats({g: a[key + "_" + g] for g in "BD"}, np.arange(50), seeds) for key in ("live", "still")
        }
        for g in "BD":
            q = primary["metrics"][k]["rates"][g]["hits"]
            assert x["live"]["rates"][g]["hits"] == [q[primary["seeds"].index(s)] for s in seeds]
        change = feedback(a)
        np.testing.assert_allclose(
            change["D-B"]["mean"],
            x["live"]["effects"]["D-B"]["mean"] - x["still"]["effects"]["D-B"]["mean"],
            atol=1e-8,
        )
        all_zero = all(not u.any() for u in a.values())
        metrics[k] = dict(**x, updates=change, all_zero=all_zero)
        for g in ("B", "D", "D-B"):
            tag = "effects" if g == "D-B" else "rates"
            info = change[g]
            empty = all_zero if g == "D-B" else not (a["live_" + g].any() or a["still_" + g].any())
            rows.append(
                dict(
                    task=task,
                    metric=k,
                    contrast=g,
                    live=x["live"][tag][g]["mean"],
                    first_only=x["still"][tag][g]["mean"],
                    live_minus_first=info["mean"],
                    lower=None if empty else info["lo"],
                    upper=None if empty else info["hi"],
                    all_zero=bool(empty),
                    **{str(s): v for s, v in zip(seeds, info["by_seed"])},
                )
            )
    report = dict(
        task=task,
        seeds=list(seeds),
        n=50,
        paired_trials=len(observations) // 2,
        decisions=sum(r["decisions"] for r in observations if r["exp"] == "still"),
        actions=sum(r["commands"] for r in observations if r["exp"] == "still"),
        tested="no_current_rgb_after_reset",
        first_block_verified=True,
        metrics=metrics,
    )
    table(f"robotwin/{task}_still_raw.csv", observations)
    table(f"robotwin/{task}_still.csv", rows)
    write(OUT / f"robotwin/{task}_still.json", report)
    print(
        "Feedback",
        task,
        report["paired_trials"],
        report["decisions"],
        [
            (r["contrast"], round(r["live"], 2), round(r["first_only"], 2), round(r["live_minus_first"], 2))
            for r in rows[:3]
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["grab_roller", "adjust_bottle"])
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    a = p.parse_args()
    analyze(a.task, a.seeds)
