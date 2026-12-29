"""Pair episodes exactly. Resample whole initial-pose groups, keeping all runs of each start together."""

from collections import defaultdict
import csv
from pathlib import Path

import numpy as np


def outcomes(folder: Path, condition: str):
    with (folder / "case_detail.csv").open(encoding="utf-8") as f:
        records = [r for r in csv.DictReader(f) if r["condition"] == condition]
    result = {
        tuple(int(r[k]) for k in ("seed", "slot", "episode", "start", "initial_group")): int(r["success"])
        for r in records
    }
    if len(result) != len(records) or len(result) != 300:
        raise ValueError(f"Expected 300 trial records in {folder.name} / {condition}")
    return result


def contrast(evidence: Path, tests, repeats=20000):
    changes = defaultdict(list)
    all_keys = None
    for left, ltag, right, rtag in tests:
        baseline = outcomes(evidence / left, ltag)
        alternative = outcomes(evidence / right, rtag)
        if all_keys is None:
            all_keys = baseline.keys()
        if all_keys != baseline.keys() or all_keys != alternative.keys():
            raise ValueError("Paired comparisons need the same seeds, slots, episodes, times and groups.")
        for key, value in baseline.items():
            changes[key[-1]].append(alternative[key] - value)
    groups = sorted(changes)
    totals = np.asarray([sum(changes[k]) for k in groups], dtype=np.int64)
    counts = np.asarray([len(changes[k]) for k in groups], dtype=np.int64)
    if len(groups) < 2:
        raise ValueError("Expected multiple initial poses")
    rng = np.random.default_rng(20261224)
    resampled = np.empty(repeats)
    for i in range(0, repeats, 500):
        select = rng.integers(len(groups), size=(min(500, repeats - i), len(groups)))
        resampled[i : i + len(select)] = 100 * totals[select].sum(axis=1) / counts[select].sum(axis=1)
    low, high = np.percentile(resampled, [2.5, 97.5])
    return {
        "n": int(counts.sum()),
        "groups": len(groups),
        "gain": sum(v.count(1) for v in changes.values()),
        "loss": sum(v.count(-1) for v in changes.values()),
        "delta": float(100 * totals.sum() / counts.sum()),
        "low": float(low),
        "high": float(high),
    }


if __name__ == "__main__":
    import argparse
    import json

    from verify import BASE, MATCHED

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    folder = parser.parse_args().root / "evidence"
    models = [BASE, "INTACT_PUSHT_S3073"]
    hold = BASE + "-grouped"
    tests = {
        "25_to_5": [(m, "traced", m, "fast") for m in models],
        "remove_history": [(m, "fast", m, "cold") for m in models],
        "hold_out_poses": [(BASE, "group5", hold, "group5")],
        "hold_out_25_to_5": [(hold, "group25", hold, "group5")],
        "enable_sadl": [(MATCHED + "-noSADL", "fast", MATCHED, "fast")],
    }
    for label, pairs in tests.items():
        if all((folder / m / "case_detail.csv").is_file() for p in pairs for m in p[::2]):
            print(label, json.dumps(contrast(folder, pairs)))
