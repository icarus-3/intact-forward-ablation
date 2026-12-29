"""Read-only cross-check of the headline numbers. Python standard library only.

Run inside the complete archive or supply a path to the separately distributed
tables ZIP. This script is independent of the training and statistics modules.
"""

import csv
import io
import json
import math
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


SEEDS = (3072, 3073, 3074)
TASKS = ("adjust_bottle", "grab_roller")
FACTORS = ("F", "L", "S", "FL", "FS", "LS", "FLS")
# Enabled training terms (F = Forward, L = Local, S = SADL).
LABEL = {"": "A", "L": "B", "F": "C", "FL": "D", "FLS": "E", "S": "F", "LS": "G", "FS": "H"}


def check_rates(trials, report, n):
    for g in sorted(report["rates"]):
        hits = [sum(trials[g, s].values()) for s in SEEDS]
        record = report["rates"][g]
        assert hits == record["hits"], (g, hits, record["hits"])
        assert abs(100 * sum(hits) / (n * len(SEEDS)) - record["mean"]) < 1e-9
        for value, actual in zip(record["by_seed"], hits, strict=True):
            assert abs(100 * actual / n - value) < 1e-9
    for effect, left, right in (
        ("D-B", "D", "B"),
        ("E-D", "E", "D"),
        ("frozen_D-B", "frozen_D", "frozen_B"),
        ("BD_lin-raw", "BD_lin", "BD"),
        ("DB_lin-raw", "DB_lin", "DB"),
    ):
        if effect not in report["effects"]:
            continue
        differences = report["effects"][effect]
        for j, s in enumerate(SEEDS):
            a, b = trials[left, s], trials[right, s]
            assert a.keys() == b.keys()
            differences_on_cases = Counter(a[k] - b[k] for k in a)
            assert differences_on_cases[1] == differences["gains"][j]
            assert differences_on_cases[-1] == differences["drops"][j]
            net = 100 * (differences_on_cases[1] - differences_on_cases[-1]) / n
            assert abs(net - differences["by_seed"][j]) < 1e-9
        assert abs(mean(differences["by_seed"]) - differences["mean"]) < 1e-9


def factorial(trials, report):
    # Contrast at a vertex is the enabled value minus the corresponding disabled value.
    # Then average over every setting of the untouched factors.
    def difference(seed, switches):
        values = {frozenset(k): 100 * mean(trials[g, seed].values()) for k, g in LABEL.items()}
        for toggle in switches:
            values = {k: values[k | {toggle}] - v for k, v in values.items() if toggle not in k}
        return mean(values.values())

    for term in FACTORS:
        values = [difference(seed, term) for seed in SEEDS]
        f = report["factorial"][term]
        assert all(abs(x - y) < 1e-9 for x, y in zip(values, f["by_seed"], strict=True))
        assert abs(mean(values) - f["effect"]) < 1e-9
        print(term, " ".join(f"{v:+.2f}" for v in values), "mean", f"{mean(values):+.2f}")


def verify(load):
    def rows(name):
        return csv.DictReader(io.StringIO(load(name)))

    stats = json.loads(load("statistics.json"))
    recovered = json.loads(load("recovery.json"))["conditions"]
    assert stats["seeds"] == list(SEEDS)
    all_cases = defaultdict(lambda: defaultdict(dict))
    references = {}
    line_count = 0
    for r in rows("episodes.csv"):
        test, model, seed, index = r["case"], r["condition"], int(r["seed"]), int(r["index"])
        first, hit = int(r["first_success"]), int(r["success"])
        assert 0 <= first <= 50 and hit == int(first > 0) and seed in SEEDS
        tests = all_cases[test][model, seed]
        assert index not in tests
        tests[index] = hit
        scene = tuple(r[k] for k in ("cluster", "episode", "start"))
        assert references.setdefault((test, index), scene) == scene
        line_count += 1
    assert len(all_cases) == 6 and line_count == 228636
    assert sum(map(len, all_cases.values())) == 174
    for test, trials in all_cases.items():
        q = stats["conditions"][test]
        n = q["n"]
        assert all(list(sorted(item)) == list(range(n)) for item in trials.values())
        assert set(trials) == {(g, s) for g in q["rates"] for s in SEEDS}
        check_rates(trials, q, n)
        for pair in ("BD", "DB"):
            groups = (pair[1], pair, pair + "_lin")
            counts = Counter("".join(str(trials[g, s][j]) for g in groups) for j in range(n) for s in SEEDS)
            z = recovered[test][pair]["total"]
            assert counts == Counter(z["patterns"])
            assert z["lost"] == counts["100"] + counts["101"] and z["regained"] == counts["101"]
    print("Verified PushT episodes", line_count)
    factorial(all_cases["novel"], stats["conditions"]["novel"])

    for task in TASKS:
        data = defaultdict(dict)
        snapshots = {}
        for r in rows("robotwin/" + task + "_clean_test_raw.csv"):
            g, s, case = r["group"], int(r["training_seed"]), int(r["seed"])
            assert g in ("B", "D") and s in SEEDS and case not in data[g, s]
            assert r["supplied_prefix"] == r["predictor_calls"] == "0" and r["feedback_interval"] == "5"
            assert math.ceil(int(r["commands"]) / 5) == int(r["decisions"])
            snap = tuple(
                r[k] for k in ("index", "initial_state_sha256", "initial_view_sha256", "goal_sha256")
            )
            assert snapshots.setdefault(case, snap) == snap
            assert r["success"] in ("True", "False")
            data[g, s][case] = int(r["success"] == "True")
        assert len(data) == 6 and len(snapshots) == 50 and all(len(item) == 50 for item in data.values())
        info = json.loads(load("robotwin/" + task + "_clean_test.json"))["metrics"]["success"]
        check_rates(data, info, 50)
        print(task, {g: [sum(data[g, s].values()) for s in SEEDS] for g in "BD"})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    if len(sys.argv) == 1:
        folder = Path(__file__).resolve().parents[1] / "results/p1/summary"
        verify(lambda name: (folder / name).read_text(encoding="utf-8-sig"))
    else:
        assert len(sys.argv) == 2
        with zipfile.ZipFile(sys.argv[1]) as z:
            verify(lambda name: z.read("INTACT-P1-tables/" + name).decode("utf-8-sig"))
