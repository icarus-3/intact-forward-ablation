"""Report pairs requiring block pose changes, failure modes and held-out group detail. All measures use saved evaluation logs."""

import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  Register HDF5 compression filters.
import numpy as np

os.chdir(Path(__file__).resolve().parents[1])


def score(rows):
    successes = sum(int(r["success"]) for r in rows)
    return {"n": len(rows), "success": successes, "pct": 100 * successes / len(rows) if rows else None}


def summarize(name):
    r = Path("results") / name
    rows = list(csv.DictReader((r / "rollouts.csv").open()))
    with h5py.File("hf/datasets/pusht_expert_train.h5") as f:
        s = f["state"][:]
        offsets = f["ep_offset"][:]
    groups = defaultdict(list)
    for row in rows:
        i = offsets[int(row["episode"])] + int(row["start"])
        delta = s[i + 25] - s[i]
        dist = float(np.linalg.norm(delta[2:4]))
        angle = float(np.rad2deg(min(abs(delta[4]), 2 * np.pi - abs(delta[4]))))
        row["block_distance"] = round(dist, 4)
        row["rotation_degrees"] = round(angle, 4)
        row["outside_pose_threshold"] = int(dist >= 20 or angle >= 20)
        groups[row["condition"]].append(row)
    report = {}
    for condition, rr in groups.items():
        res = {}
        for key in ["outside_pose_threshold", "supervised_pair"]:
            if rr[0][key] == "":
                continue
            res[key] = {str(j): score([row for row in rr if int(row[key]) == j]) for j in [0, 1]}
        res["by_initial_group"] = {
            key: score([row for row in rr if row["initial_group"] == key])
            for key in sorted(set(row["initial_group"] for row in rr), key=int)
        }
        res["macro_group_pct"] = float(np.mean([v["pct"] for v in res["by_initial_group"].values()]))
        res["unique_pairs"] = len({(x["episode"], x["start"]) for x in rr})
        res["unique_episodes"] = len({x["episode"] for x in rr})
        report[condition] = res
        print(name, condition, res["outside_pose_threshold"], round(res["macro_group_pct"], 2))
    with (r / "case_detail.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (r / "case_summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        summarize(name)
