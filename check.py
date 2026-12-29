"""Recompute headline results from exported episode rows. Python 3.10+, no dependencies."""
import csv
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
if not __debug__ or sys.version_info < (3, 10):
    sys.exit("Use Python 3.10 or newer without -O")

def rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)

def table(name):
    return list(rows(f"P2/tables/{name}.csv"))

def flag(s):
    assert s in ("False", "True")
    return int(s == "True")

def pusht():
    subprocess.run([sys.executable, "-B", ROOT / "P1/p1/check_tables.py"], check=True)
    scores = defaultdict(dict)
    for r in rows("P1/results/p1/summary/episodes.csv"):
        if r["case"] != "novel":
            continue
        d = scores[r["condition"]]
        k = (int(r["seed"]), int(r["index"]))
        assert k not in d
        d[k] = int(r["success"])
    for a,b in [("D","B"),("frozen_D","frozen_B"),("E","D")]:
        x,y = scores[a],scores[b]
        assert x.keys() == y.keys() and len(x) == 3*1818
        print(f"PushT {a} - {b}: {100*mean(x.values()):.2f}% - {100*mean(y.values()):.2f}% = {100*mean(x[k]-y[k] for k in x):+.2f} pp")

def roller():
    runs = defaultdict(dict)
    cases = {}
    for r in table("episodes"):
        key = r["tag"],r["train_seed"]
        seed = r["seed"]
        assert seed not in runs[key]
        state = r["initial_state_sha256"],r["initial_view_sha256"]
        assert cases.setdefault(seed,state) == state
        assert int(r["predictor_calls"]) == 0 and int(r["feedback_interval"]) == 5
        runs[key][seed] = (flag(r["success"]),flag(r["held"]),flag(r["dual"]))
    cells = table("cells")
    assert len(runs) == len(cells) == 21 and len(cases) == 50
    for r in cells:
        key = r["tag"],r["train_seed"]
        e = runs[key]
        assert e.keys() == cases.keys() and int(r["n"]) == len(e)
        total = tuple(map(sum,zip(*e.values())))
        assert total == tuple(int(r[k]) for k in ("native","held","dual")), key
        if r['steps'] in ('6400','0'):
            print(f"Roller {key[0]:18} native {total[0]:2}/50  held {total[1]:2}/50")
    pairs = table("paired")
    for p in pairs:
        a = runs[p["first"],p["seed"]]
        b = runs[p["other"],p["reference_seed"]]
        i = ("success","held").index(p["metric"])
        delta = [a[k][i]-b[k][i] for k in cases]
        assert [delta.count(x) for x in (1,-1,0)] == [int(p[k]) for k in ("wins","losses","draws")]
        assert abs(mean(delta)*100-float(p["diff_pp"])) < 1e-6
    assert len(pairs)==152
    for r in table("gripper_summary"):
        data=[t for t in table("gripper_trials") if t["arm"]==r["arm"]]
        assert len(data)==len({t["seed"] for t in data})==int(r["n"])==16
        assert sum(flag(t["held"]) for t in data)==int(r["held"])
    matched = table("retry_matched")
    for r in table("retry_denominators"):
        arm,den = r["arm"],r["denominator"]
        data = [t for t in table("retry_scenes") if t["kind"]=="slip" and t["arm"]==arm]
        if den == "matched":
            data = [t for t in data if t["seed"] in {m["seed"] for m in matched}]
            assert {m["seed"]:flag(m[arm]) for m in matched}=={t["seed"]:flag(t["grounded_retry"]) for t in data}
        elif den == "effective":
            data = [t for t in data if flag(t["effective"])]
        else:
            assert den=="attempted"
        assert len(data)==int(r["n"]) and sum(flag(t["held"]) for t in data)==int(r["held"])
        wins=sum(flag(t["grounded_retry"]) for t in data)
        assert wins==int(r["active_retry_held"])
        if den=="matched":
            print(f"Active retry {arm}: {wins}/{len(data)} matched drops")
    print(f"PASS: {len(runs)} RoboTwin settings, {len(pairs)} paired comparisons, gripper and retry counts.")

if __name__ == "__main__":
    pusht()
    roller()
