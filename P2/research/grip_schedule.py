"""A post-hoc, training-only timing control. No changes to primary models or fixed test."""

import numpy as np
from pathlib import Path
from common import ROOT, TASK, OUT, P1, data_path, read, sha, aliases, harray
from probe_plan import OUTP

SCHEDULE = OUTP / "schedule"
CONDITIONS = ["B", "D", "B_timed", "D_timed", "mean_timed", "ACT"]
T = 400
N = 16
START = 475200
IDX = [6, 13]


def fixed(data):
    # Every time point has equal weight per demonstration. Hold the final training target in the tail.
    with np.load(data / "train.npz") as z:
        k, offset, count = np.unique(z["group"], return_index=True, return_counts=True)
        assert np.array_equal(k, np.arange(1000))
        start = z["index"][offset]
        stop = start + count + 34
        commands = z["commands"][:, 5]
        assert start[0] == 0 and np.array_equal(stop[:-1] + 1, start[1:]) and stop[-1] == len(commands) - 1
    steps = np.minimum(start[:, None] + np.arange(T), stop[:, None] - 1)
    seq = commands[steps]
    assert seq.shape == (1000, T, 14) and np.isfinite(seq).all()
    timing = np.median(seq[:, :, IDX], axis=0).astype("f4")
    proto = np.asarray(read(data / "data.json")["prototype"])
    patterns = {str(p): seq[proto == p].mean(axis=0, dtype=np.float64).astype("f4") for p in np.unique(proto)}
    for k in patterns:
        patterns[k][:, IDX] = timing
    assert len(patterns) == 2
    return dict(timing=timing, **patterns)


def plan():
    d = data_path("ik_s5")
    info = read(d / "data.json")
    assert len(info["train_ids"]) == 1000
    models = {}
    for g in ("B", "D", "ACT"):
        m = read(aliases("ik_s5_" + g) / "3072/fit.json")
        assert m["data_sha256"] == info["data_sha256"] and m["goal_sha256"] == info["goal_sha256"]
        models[g] = m["export"]["actor_sha256"] if g != "ACT" else m["weights"]
    used = set(info["train_ids"])
    for split in ("test", "dev"):
        used.update(r["seed"] for r in read(P1 / TASK / f"scenes/{split}.json")["accepted"])
    for split in ("train", "test", "dropcheck"):
        used.update(r["seed"] for r in read(OUT / "recovery" / f"scenes_{split}.json")["accepted"])
    used.update(r["seed"] for r in read(OUT / "retry/scenes.json")["accepted"])
    used.update(read(OUTP / "plan.json")["holdout"])
    assert set(range(START, START + 64)).isdisjoint(used)
    return dict(
        task=TASK,
        seed=3072,
        horizon=T,
        number=N,
        first=START,
        steps=6400,
        conditions=CONDITIONS,
        models=models,
        train=info["data_sha256"],
        bank=info["goal_sha256"],
        code=sha(Path(__file__)),
        simulation=sha(Path(__file__).with_name("grip_sim.py")),
        hold=sha(ROOT / "p2/verify_grasp.py"),
        evaluation=sha(ROOT / "p2/evaluate.py"),
        note="Exploratory follow-up after the assisted pilot, not model selection. First 16 new stable resets in seed order, no filtering on outcomes. Compare sustained dual support and native success for each original actor vs replacing only the two gripper commands with a common median trajectory from 1000 training scenes. Five issued commands become the next history. A visual template selects the open-loop class mean arm path with identical median grippers as the timing-matched reference. Unmodified ACT is the positive control. All methods see identical starts, use the original 400-step limit and never receive test demonstration commands.",
    )


def check():
    rec = read(SCHEDULE / "plan.json")
    assert rec["spec"] == plan() and rec["data"] == sha(SCHEDULE / "timing.npz")
    return rec


def prepare():
    from lock import immutable

    base = data_path("ik_s5")
    spec = plan()
    assert sha(base / "train.npz") == spec["train"] and sha(base / "goals.npz") == spec["bank"]
    vals = fixed(base)
    SCHEDULE.mkdir(exist_ok=True, parents=True)
    path = SCHEDULE / "timing.npz"
    if not path.exists():
        with path.open("xb") as out:
            np.savez_compressed(out, **vals)
    with np.load(path) as z:
        for k, x in vals.items():
            np.testing.assert_array_equal(x, z[k])
    record = {"spec": spec, "data": sha(path), "arrays": {k: harray(a) for k, a in vals.items()}}
    immutable(SCHEDULE / "plan.json", record)
    return check()


if __name__ == "__main__":
    print("LOCKED SCHEDULE", prepare()["data"])
