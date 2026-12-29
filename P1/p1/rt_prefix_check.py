"""Confirm the handed-off observation, robot state, previous commands and scene identity.
Compare the three arms of the ten held demonstration scenarios. Excludes official endpoint totals.
"""

import argparse, json
import numpy as np
from check_push import ROOT, SEEDS, read, write, digest
from metrics import OUT, table, stats
from rt_tables import RT
from rt_history import resize


def run(task, seeds):
    folder = ROOT / "robot/expert" / task
    if not folder.is_dir():
        folder = ROOT / "from-p1/robot/expert" / task
    rows = []
    startlog = []
    for j in range(10):
        path = folder / f"{j + 40:03}.npz"
        with np.load(path) as dem:
            q = dem["actions"]
            ident = json.loads(str(dem["meta"]))
            at = int(np.where((q[:, [6, 13]] < 0.99).any(1))[0][0])
            stages = {"held": 0, "approach": (at - 10) // 5 * 5, "pinch": at // 5 * 5}
            assert 5 <= stages["approach"] < stages["pinch"] <= at
            startlog.append(dict(episode=j + 40, scene=ident["seed"], first_close=at, **stages))
            goal = None
            for tag, n in stages.items():
                expected = dem["states"][n]
                image = resize(dem["rgb"][n : n + 1])[0]
                for s in seeds:
                    for g in "BD":
                        p = RT / task / "clean" / str(s) / g / "runs" / tag / f"{j:03}.npz"
                        d = read(p.with_suffix(".json"))
                        assert d["trace"] == digest(p) and d["seed"] == ident["seed"]
                        assert d["start"] == d["supplied_prefix"] == n
                        assert d["commands"] <= 400 - n and d["training_seed"] == s and d["group"] == g
                        assert d["expert_success"] == ident["success"]
                        if goal is None:
                            goal = d["goal_sha256"]
                        assert d["goal_sha256"] == goal
                        with np.load(p) as roll:
                            np.testing.assert_array_equal(roll["first"], dem["rgb"][0])
                            np.testing.assert_array_equal(roll["states"][0], expected)
                            np.testing.assert_array_equal(roll["commands"][0], dem["commands"][n])
                            np.testing.assert_array_equal(roll["actual"][0], dem["actual"][n])
                            assert np.abs(roll["views"][0].astype(float) - image).max() <= 0.501
                            h = q[n - 5 : n] if n else np.tile(dem["commands"][0], (5, 1))
                            np.testing.assert_array_equal(roll["history"][0], h)
                        rows.append(
                            dict(
                                index=j,
                                seed=s,
                                g=g,
                                side=tag,
                                start=n,
                                commands=d["commands"],
                                success=d["success"],
                                grasp=d["grasp"],
                                contact=d["contact"],
                            )
                        )

    def cells(g, k):
        return np.array(
            [
                [it["success"] for it in rows if it["side"] == k and it["g"] == g and it["seed"] == s]
                for s in seeds
            ]
        )

    diffs = {}
    for g in "BD":
        for branch in ["approach", "pinch"]:
            x = stats(dict(B=cells(g, "held"), D=cells(g, branch)), np.arange(10), seeds)
            diffs[g + "_" + branch] = x["effects"]["D-B"]
    out = dict(task=task, seeds=seeds, episodes=len(rows), starts=startlog, changes=diffs)
    table(f"robotwin/{task}_handoff.csv", rows)
    write(OUT / f"robotwin/{task}_handoff.json", out)
    print(task, "matched exact prefix histories and state", len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    a = p.parse_args()
    run(a.task, a.seeds)
