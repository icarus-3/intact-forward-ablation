"""Pair one B and D at fixed optimizer/sample budgets for the clean teaching series."""

import argparse, subprocess, sys
from common import P1, OUT, aliases, TASK, SEEDS, sha, read, write, data_path
from lock import immutable
from population import SIZES
from gate import validate, records, paired


def label(n):
    return "ik_s" + str(1 + SIZES.index(n))


def arm(n, g):
    first = read(data_path(label(40)) / "data.json")
    ds = label(n)
    d = read(data_path(ds) / "data.json")
    assert d["success"] == n and d["goal_sha256"] == first["goal_sha256"]
    assert d["train_ids"][:40] == first["train_ids"] and d["digests"][:40] == first["digests"]
    assert d["goal_sha256"] == sha(data_path(ds) / "goals.npz")
    assert d["data_sha256"] == sha(data_path(ds) / "train.npz")
    tag = ds + "_" + g
    lock = dict(
        tag=tag,
        seeds=SEEDS,
        steps=6400,
        batch=16,
        exp=ds,
        condition=g,
        forward=int(g == "D"),
        executed=5,
        history=5,
        source="IK",
        bank_ids=d["template_train_ids"],
        goal_sha256=d["goal_sha256"],
        data_sha256=d["data_sha256"],
        episodes=n,
        windows=d["windows"],
        rules=sha(OUT / "design.json"),
        decision=sha(OUT / "normal.json"),
        scenes=sha(P1 / TASK / "scenes/test.json"),
    )
    immutable(aliases(tag) / "protocol.json", lock)
    return lock


def verify(lock, seed):
    tag = lock["tag"]
    f = aliases(tag) / str(seed)
    x = read(f / "fit.json")
    assert all(
        x[k] == lock[k]
        for k in ["steps", "batch", "exp", "condition", "data_sha256", "goal_sha256", "windows"]
    )
    assert (
        x["train_episodes"] == lock["episodes"]
        and x["prediction_weight"] == lock["forward"]
        and x["group"] == tag
    )
    assert x["kind"] == "relative" and x["export"]["predictor_calls"] == 0 and x["sadl_weight"] == 0
    assert (
        x["seed"] == seed
        and x["goal_weight"] == 0.05
        and x["local_weight"] == 0.1
        and x["sigreg_weight"] == 0.015
    )
    assert x["export"]["actor_sha256"] == sha(f / "actor.pt") and x["weights"] == sha(f / "weights.pt")
    return x


def compare(seed):
    groups = {}
    evidence = {}
    init = set()
    for n in [40, 1000]:
        fits = {}
        by_group = {}
        for g in "BD":
            lock = arm(n, g)
            fits[g] = verify(lock, seed)
            init.add(fits[g]["init"])
            f = aliases(lock["tag"]) / str(seed)
            by_group[g] = records(f)
            assert fits[g]["export"]["actor_sha256"] == by_group[g][0]["actor_sha256"]
        assert fits["B"]["order"] == fits["D"]["order"]
        groups[n] = by_group
        evidence[str(n)] = dict(
            counts={g: sum(r["success"] for r in by_group[g]) for g in "BD"},
            D_vs_B=paired(by_group["D"], by_group["B"]),
            windows=fits["B"]["windows"],
            window_passes=fits["B"]["batch"] * fits["B"]["steps"] / fits["B"]["windows"],
        )
    assert len(init) == 1
    gain = {g: paired(groups[1000][g], groups[40][g]) for g in "BD"}
    delta = [gain[g]["diff_pp"] for g in "BD"]
    yes = sum(delta) / 2 > 5 or max(delta) >= 10
    report = dict(
        seed=seed,
        source_matched=True,
        steps=6400,
        batch=16,
        initial_weight=next(iter(init)),
        cells=evidence,
        gain=gain,
        substantial=yes,
        recommendation="consider full curve only after paired replications"
        if yes
        else "stop before intermediate sizes",
    )
    write(OUT / "scale" / f"{seed}.json", report)
    print(report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["fit", "lock", "compare"])
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("--n", nargs="+", type=int, choices=SIZES, default=[40, 1000])
    p.add_argument("--group", choices=["B", "D", "BD"], default="BD")
    a = p.parse_args()
    validate()
    if a.mode == "compare":
        compare(a.seed)
    else:
        for n in a.n:
            for g in a.group:
                config = arm(n, g)
                if a.mode == "fit":
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "train_bd",
                            config["tag"],
                            config["exp"],
                            g,
                            str(a.seed),
                            "--steps",
                            str(config["steps"]),
                        ],
                        check=True,
                    )
                    verify(config, a.seed)
