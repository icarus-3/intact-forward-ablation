"""Exploratory gripper and timing diagnosis. Never defines task success or alters a command."""

import argparse
import numpy as np
from check_push import read, write, digest, SEEDS, ROOT
from rt_tables import RT
from metrics import OUT, table


def first(a):
    ids = np.flatnonzero(a)
    return int(ids[0] + 1) if len(ids) else None


def record(file, task, meta, source, group, seed):
    with np.load(file) as d:
        command = d["commands"][1:]
        touch = d["states"][1:, 10] > 0
        gripper = command[:, [6, 13]]
        side = meta["side"]
        if task == "adjust_bottle":
            assert side in [0, 1]
            q = gripper[:, side]
        else:
            assert side == -1
            q = gripper.max(1)
        shut = q < 0.2
        assert len(shut) == len(touch)
        if source == "test":
            assert meta["grip"] == bool(shut.any())
            assert meta["contact_closed"] == bool((shut & touch).any())
        return dict(
            task=task,
            source=source,
            group=group,
            seed=seed,
            index=meta["index"],
            scene=meta["seed"],
            model=meta["model"],
            side=side,
            commands=len(q),
            min_open=float(q.min()),
            contact=first(touch),
            close=first(shut),
            contact_closed=first(touch & shut),
            success=int(meta["success"]),
        )


def summarize(rows):
    assert rows
    vals = {}
    for name in ["contact", "close", "contact_closed"]:
        a = [r[name] for r in rows if r[name] is not None]
        vals[name] = dict(
            count=len(a),
            median=float(np.median(a)) if a else None,
            first_quartile=float(np.quantile(a, 0.25)) if a else None,
            last_quartile=float(np.quantile(a, 0.75)) if a else None,
        )
    return dict(
        episodes=len(rows),
        success=sum(r["success"] for r in rows),
        median_min_open=float(np.median([r["min_open"] for r in rows])),
        **vals,
    )


def run(task, seeds):
    ref = read(OUT / f"robotwin/{task}_clean_test.json")
    assert ref["seeds"] == seeds and ref["n"] == 50
    p = RT / task
    data = read(p / "data/data.json")
    base = ROOT / "robot/expert" / task
    if not base.is_dir():
        base = ROOT / "from-p1/robot/expert" / task
    rows = []
    for i in data["train_ids"]:
        assert i < 40
        path = base / f"{i:03}.npz"
        m = data["episodes"][i]
        assert m["index"] == i and m["success"]
        rows.append(record(path, task, m, "train", "expert", None))
    summary = {"expert": summarize(rows)}
    for j, g in enumerate("BD"):
        for n, s in enumerate(seeds):
            path = p / "clean" / str(s) / g / "runs/test"
            start = len(rows)
            for i in range(50):
                f = path / f"{i:03d}.npz"
                x = read(f.with_suffix(".json"))
                assert digest(f) == x["trace"] and x["start"] == 0 and x["feedback_interval"] == 5
                assert x["index"] == i and x["seed"] == ref["scene_seeds"][i]
                rows.append(record(f, task, x, "test", g, s))
            subtotal = summarize(rows[start:])
            assert subtotal["success"] == ref["metrics"]["success"]["rates"][g]["hits"][n]
            assert subtotal["close"]["count"] == ref["metrics"]["grip"]["rates"][g]["hits"][n]
            summary[g + str(s)] = subtotal
        summary[g] = summarize([r for r in rows if r["group"] == g])
    table(f"robotwin/{task}_gripper.csv", rows)
    write(OUT / f"robotwin/{task}_gripper.json", dict(task=task, seeds=seeds, summary=summary))
    print(
        "Gripper",
        task,
        [
            (g, summary[g]["close"]["count"], summary[g]["close"]["median"], summary[g]["median_min_open"])
            for g in ["expert", "B", "D"]
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    a = p.parse_args()
    run(a.task, a.seeds)
