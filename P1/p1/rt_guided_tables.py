"""Validate the separately labelled reference and residual-control arms; do not pool with direct runs."""

import argparse
import numpy as np
from check_push import SEEDS, read, write, digest
from metrics import OUT, stats, flat, table
from rt_prior_data import GUIDE, build
from rt_tables import RT, FIXED, validate_data, validate_fit, trial, FIELDS


def check(task, split, cells=True, seeds=SEEDS, doaudit=True):
    data, bank = validate_data(task)
    desc = build(task, check=True)
    src = GUIDE / task / "data"
    f = src / "prior.npz"
    prior = digest(f)
    with np.load(f) as d:
        lookup = {int(bank["train_ids"][i]): x for i, x in zip(d["classes"], d["prior"])}
        assert set(lookup) == set(data["goals"])
    n = FIXED[split][1]
    initial = {}
    rows = []
    fixed = {}
    params = [("reference", 0, "P")]
    if cells:
        params.extend(("residual", s, g) for s in seeds for g in "BD")
    for exp, s, g in params:
        folder = GUIDE / task / exp / f"{s:04d}" / g
        binding = read(folder / "binding.json")
        assert binding["task"] == task and binding["reference"] == prior
        assert binding["goal_bank"] == data["goal_sha256"] and binding["guide_spec"] == digest(
            src / "prior.json"
        )
        if g == "P":
            fit = dict(task=task, group=g, seed=0, export={"actor_sha256": prior})
            assert binding["actor"] == prior and not binding["residual"]
        else:
            fit = validate_fit(folder, desc, s, g)
            assert binding["actor"] == fit["export"]["actor_sha256"] and binding["residual"]
            assert fit["steps"] == 1600 and fit["batch"] == 16 and fit["kind"] == "absolute"
            base = read(RT / task / "clean" / str(s) / g / "fit.json")
            for k in [
                "order",
                "init",
                "steps",
                "batch",
                "parameters",
                "trainer",
                "model_config",
                "goal_sha256",
                "schedule",
            ]:
                assert fit[k] == base[k], k
            for k, v in read(folder / "settings.json").items():
                if k in ("prediction_weight", "group"):
                    continue
                assert fixed.setdefault((k, s), v) == v
        records = []
        for i in range(n):
            r = trial(folder, split, i, fit, data, bank)
            for key in [
                "seed",
                "initial_state_sha256",
                "initial_view_sha256",
                "goal_sha256",
                "nearest_train_id",
            ]:
                assert initial.setdefault((i, key), r[key]) == r[key]
            if g == "P":
                with np.load(folder / "runs" / split / f"{i:03}.npz") as d:
                    np.testing.assert_array_equal(d["actions"], lookup[r["goal_id"]][: r["commands"]])
            records.append(r)
        if doaudit:
            a = read(folder / f"audit_{split}.json")
            assert a["actor_sha256"] == binding["actor"] and a["guide"] == prior
            assert a["camera_decisions"] == sum(m["decisions"] for m in records)
            assert a["actor_max_error"] <= 1e-5 and a["physics"] and a["episodes"] == n
            for r in a["physics"]:
                assert r["trace"] == records[r["index"]]["trace"] and r["max_error"] == 0.0
        rows += records
    summary = {}
    flatrows = []
    for f in FIELDS:
        if f.startswith("max_"):
            continue
        values = np.array([r[f] for r in rows], dtype=float)
        ref = values[:n]
        groups = {"reference_hits": int(ref.sum()), "reference_rate": float(100 * ref.mean())}
        if cells:
            y = values[n:].reshape(len(seeds), 2, n)
            groups["paired"] = stats(dict(B=y[:, 0], D=y[:, 1]), np.arange(n), seeds)
            for k in ["rates", "effects"]:
                flatrows += flat(f, k, groups["paired"][k], seeds, n, n)
            for j, g in enumerate("BD"):
                info = stats(dict(B=np.broadcast_to(ref, (len(seeds), n)), D=y[:, j]), np.arange(n), seeds)
                groups[g + "-reference"] = info["effects"]["D-B"]
        summary[f] = groups
    details = dict(
        task=task,
        split=split,
        n=n,
        seeds=seeds if cells else [],
        summary=summary,
        records=len(rows),
        audit=doaudit,
    )
    root = f"robotwin/{task}_guided_{split}"
    table(root + "_raw.csv", rows)
    table(root + "_paired.csv", flatrows)
    write(OUT / (root + ".json"), details)
    print("Reference", task, split, summary["success"]["reference_hits"], "of", n)
    if cells:
        print("Assisted", summary["success"]["paired"]["effects"]["D-B"])
    return details


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task")
    p.add_argument("split")
    p.add_argument("--reference-only", action="store_true")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--no-audit", action="store_true")
    a = p.parse_args()
    check(a.task, a.split, not a.reference_only, a.seeds, not a.no_audit)
