"""Rebuild the timing schedule from training windows and check all paired interventions."""

from pathlib import Path
from common import read, write, sha, harray, data_path
from evidence import interval, table
from grip_schedule import IDX, T, N, SCHEDULE, START, CONDITIONS, check, fixed
from contextual import exact
import numpy as np


def build(where):
    spec = check()["spec"]
    lock = read(SCHEDULE / "resets.json")
    assert lock["plan"] == sha(SCHEDULE / "plan.json")
    seeds = [q["seed"] for q in lock["accepted"]]
    assert len(seeds) == len(set(seeds)) == N and seeds == sorted(seeds)
    assert set(seeds).isdisjoint(lock["rejected"]) and sorted(seeds + lock["rejected"]) == list(
        range(START, max(seeds) + 1)
    )
    data = data_path("ik_s5")
    assert sha(data / "train.npz") == spec["train"] and sha(data / "goals.npz") == spec["bank"]
    with np.load(data / "goals.npz") as z:
        bank = dict(z)
    cal = fixed(data)
    with np.load(SCHEDULE / "timing.npz") as z:
        assert set(z.files) == set(cal)
        for k, v in cal.items():
            np.testing.assert_array_equal(z[k], v)
    records = []
    res = []
    registry = {}
    initial = {}
    for g in CONDITIONS:
        m = g.split("_")[0]
        paired = []
        for part in range(4):
            audit = read(SCHEDULE / g / f"audit_{part}.json")
            assert audit["plan"] == sha(SCHEDULE / "plan.json") and audit["code"] == sha(
                Path(__file__).with_name("grip_sim.py")
            )
            paired.extend(audit["reports"])
        assert [a["seed"] for a in paired] == seeds
        for item, proof in zip(lock["accepted"], paired, strict=True):
            seed = item["seed"]
            f = SCHEDULE / g / f"{seed}.npz"
            assert sha(f.with_suffix(".json")) == proof["record"]
            doc = read(f.with_suffix(".json"))
            assert doc["seed"] == seed and doc["arm"] == g and doc["lock"] == sha(SCHEDULE / "resets.json")
            assert doc["trace"] == sha(f) == proof["trace"] and doc["predictor_calls"] == 0
            assert doc["actor"] == spec["models"].get(m)
            j = doc["prototype"]
            nearest = doc["nearest"]
            assert bank["prototype"][np.flatnonzero(bank["train_ids"] == nearest).item()] == j
            assert doc["goal"] == harray(bank["goals"][j])
            keys = (doc["model"], doc["goal"], j, nearest)
            assert registry.setdefault(seed, keys) == keys
            with np.load(f) as z:
                assert harray(z["first"]) == item["rgb"]
                x, y, state, action, command, history, touch, tail = [
                    z[k]
                    for k in ["views", "proposed", "states", "actions", "commands", "prev", "touch", "tail"]
                ]
            assert harray(state[0]) == item["state"]
            assert all(np.isfinite(a).all() for a in (x, y, state, action, command, history, touch, tail))
            t = len(action)
            assert t == doc["steps"] and (t == T or doc["success"])
            assert y.shape == history.shape == ((t + 4) // 5, 5, 14) and x.shape == (len(y), 112, 112, 3)
            assert state.shape == (t + 1, 12) and command.shape == (t + 1, 14) and touch.shape == (t + 1, 2)
            np.testing.assert_array_equal(history[0], np.tile(command[0], (5, 1)))
            np.testing.assert_array_equal(history[1:].reshape(-1, 14), action[: 5 * (len(history) - 1)])
            if m in ("B", "D"):
                provenance = (harray(x[0]), harray(y[0]), harray(history[0]))
                assert initial.setdefault((m, seed), provenance) == provenance
            hybrid = y.reshape(-1, 14).copy()
            if m == "mean":
                np.testing.assert_array_equal(hybrid, cal[str(j)][: len(hybrid)])
            if g.endswith("_timed"):
                hybrid[:, IDX] = cal["timing"][: len(hybrid)]
            np.testing.assert_array_equal(action, hybrid[:t])
            grip = np.all(command[:, IDX] < 0.2, axis=1)
            native = grip & (state[:, 2] > 0.8)
            np.testing.assert_array_equal(state[:, 11].astype(bool), native)
            assert bool(native[-1]) == doc["success"] and not native[:-1].any()
            assert bool(grip.any()) == doc["grip"]
            if native[-1]:
                assert tail.shape == (126, 14)
                np.testing.assert_array_equal(tail[0, :12], state[-1])
                np.testing.assert_array_equal(tail[0, 12:], touch[-1])
                good = ((tail[:, 2] - state[0, 2]) >= 0.04) & np.all(tail[:, 12:] >= 1, axis=1)
                assert good[1:].sum() == doc["hold"]["supported_ticks"]
                held = bool(good[0] and good[-1] and good[1:].sum() >= 113)
            else:
                held = False
                assert not len(tail)
            assert held == doc["hold"]["held"]
            records.append(
                dict(
                    arm=g,
                    seed=seed,
                    model=doc["model"],
                    commands=t,
                    closed=bool(grip.any()),
                    first_closed=int(np.flatnonzero(grip)[0]) if grip.any() else None,
                    contact_closed=bool((grip & (state[:, 10] > 0)).any()),
                    native=bool(native[-1]),
                    held=held,
                    goal_sha=doc["goal"],
                    trace_sha=doc["trace"],
                )
            )
        rows = [v for v in records if v["arm"] == g]
        assert [v["seed"] for v in rows] == seeds
        counts = {key: sum(r[key] for r in rows) for key in ["native", "held", "closed", "contact_closed"]}
        res.append(dict(arm=g, n=len(rows), **counts, held_wilson=interval(counts["held"], len(rows))))
    pairs = []
    for g, h in [
        ("B_timed", "B"),
        ("D_timed", "D"),
        ("B_timed", "mean_timed"),
        ("D_timed", "mean_timed"),
        ("D_timed", "B_timed"),
    ]:
        for k in ["held", "native"]:
            a, b = [np.array([v[k] for v in records if v["arm"] == key]) for key in (g, h)]
            x = int((a & ~b).sum())
            y = int((~a & b).sum())
            pairs.append(
                dict(
                    first=g,
                    other=h,
                    metric=k,
                    n=len(a),
                    first_only=x,
                    other_only=y,
                    diff_pp=100 * (x - y) / len(a),
                    mcnemar=exact(x, y),
                )
            )
    table(where / "gripper_trials.csv", records)
    table(where / "gripper_pairs.csv", pairs)
    table(
        where / "gripper_summary.csv",
        [
            {k: v for k, v in x.items() if k != "held_wilson"}
            | dict(lower=x["held_wilson"][0], upper=x["held_wilson"][1])
            for x in res
        ],
    )
    table(
        where / "gripper_schedule.csv",
        [dict(tick=i + 1, left=float(a), right=float(b)) for i, (a, b) in enumerate(cal["timing"])],
    )
    threshold = int(np.flatnonzero((cal["timing"] < 0.2).all(axis=1))[0] + 1)
    report = dict(
        groups=res,
        comparisons=pairs,
        threshold=threshold,
        scenes=seeds,
        matched_checks=len(records),
        plan=sha(SCHEDULE / "plan.json"),
    )
    write(where / "gripper.json", report)
    return report
