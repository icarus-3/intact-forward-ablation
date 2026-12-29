"""Offline validation of teacher-forced command estimates. The units differ from closed-loop success."""

import argparse
import numpy as np
from rt_tables import sha, RT, validate_data
from check_push import read, write, digest, SEEDS, ROOT
from metrics import line, OUT, table, BOOT, RNG


def check(task, exp, seeds=SEEDS):
    data, bank = validate_data(task)
    expert = ROOT / "robot/expert" / task
    if not expert.is_dir():
        expert = ROOT / "from-p1/robot/expert" / task
    reference = {}
    rows = []
    for s in seeds:
        for g in "BD":
            folder = RT / task / exp / str(s) / g
            file = folder / "teacher.npz"
            fit = read(folder / "fit.json")
            q = read(file.with_suffix(".json"))
            assert q["task"] == task and q["group"] == g and q["training_seed"] == s and q["exp"] == exp
            assert digest(file) == q["archive"] and q["actor_sha256"] == fit["export"]["actor_sha256"]
            assert q["predictor_calls"] == 0 and [o["index"] for o in q["rows"]] == list(range(40, 50))
            with np.load(file) as z:
                for i, r in enumerate(q["rows"], 40):
                    assert (
                        i not in data["train_ids"]
                        and r["goal_id"] in data["goals"]
                        and r["nearest"] in data["train_ids"]
                    )
                    assert r["goal"] == sha(bank["goals"][list(bank["train_ids"]).index(r["goal_id"])])
                    for k in ["seed", "goal", "windows", "goal_id", "commands", "scene", "nearest"]:
                        assert reference.setdefault((k, i), r[k]) == r[k]
                    p = expert / f"{i:03d}.npz"
                    assert digest(p) == r["scene"]
                    with np.load(p) as d:
                        a = d["actions"]
                    pred, y, fixed, hold = (
                        z[f"{i}_{name}"] for name in ("decoded", "reference", "fixed_view", "hold")
                    )
                    assert len(pred) == len(a) // 5 == r["windows"]
                    assert pred.shape == y.shape == fixed.shape == hold.shape == (len(a) // 5, 5, 14)
                    assert sha(y) == r["commands"]
                    np.testing.assert_array_equal(y.reshape(-1, 14), a[: len(a) // 5 * 5])
                    np.testing.assert_array_equal(hold[0], np.tile(data["home"], (5, 1)))
                    np.testing.assert_array_equal(hold[1:], np.repeat(y[:-1, -1:], 5, axis=1))
                    np.testing.assert_array_equal(pred[0], fixed[0])
                    for metric, x in [
                        ("teacher_mae", pred),
                        ("static_mae", fixed),
                        ("persistence_mae", hold),
                    ]:
                        np.testing.assert_allclose(
                            np.mean(np.abs(x - y) / np.array(data["delta_std"])), r[metric], atol=1e-7
                        )
                    rows.append(
                        dict(**r, training_seed=s, group=g, static_change=r["static_mae"] - r["teacher_mae"])
                    )
    summary = {}
    draws = np.random.default_rng(RNG).multinomial(10, np.full(10, 0.1), BOOT)
    for k in [
        "teacher_mae",
        "arm_mae_rad",
        "finger_mae",
        "static_change",
        "persistence_mae",
        "controlled_change",
    ]:
        x = np.array([r[k] for r in rows]).reshape(len(seeds), 2, 10)
        values = {}
        for label, y in [("B", x[:, 0]), ("D", x[:, 1]), ("D-B", x[:, 1] - x[:, 0])]:
            values[label] = line(y.mean(1), *np.percentile((draws @ y.mean(0)) / 10, [2.5, 97.5]))
        summary[k] = values
    root = f"robotwin/{task}_{exp}_teacher"
    rec = dict(
        task=task,
        exp=exp,
        seeds=seeds,
        episodes=10,
        full_windows=sum(r["windows"] for r in rows[:10]),
        summary=summary,
    )
    table(root + ".csv", rows)
    write(OUT / (root + ".json"), rec)
    print(task, exp, "Teacher-forced MAE", summary["teacher_mae"]["D-B"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task")
    p.add_argument("exp")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    arg = p.parse_args()
    check(arg.task, arg.exp, arg.seeds)
