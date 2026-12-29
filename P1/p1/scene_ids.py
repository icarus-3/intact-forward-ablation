"""Validate the complete sequence including every rejected reset."""

from pathlib import Path
from functools import lru_cache
import json


@lru_cache(None)
def scene_ids(task, split):
    base = Path(__file__).resolve().parents[1] / "results/p1/robotwin" / task
    plan = json.loads((base / "scenes" / (split + ".json")).read_text())
    expected, count = {"dev": (200000, 8), "test": (100000, 50)}[split]
    assert plan["task"] == task and plan["split"] == split and plan["first"] == expected
    assert plan["policy_calls"] == plan["expert_attempts"] == 0
    a = plan["accepted"]
    b = plan["rejected"]
    seeds = [x["seed"] for x in a]
    assert len(a) == count and seeds == sorted(set(seeds))
    assert [x["index"] for x in a] == list(range(count))
    assert all(len(x["initial_state_sha256"]) == len(x["initial_view_sha256"]) == 64 for x in a)
    assert all(x["exception"] == "UnStableError" and f"seed({x['seed']})" in x["reason"] for x in b)
    assert sorted(x["seed"] for x in a + b) == list(range(expected, seeds[-1] + 1))
    return a
