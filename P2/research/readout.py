"""Build a local result from only complete, authenticated cells. No model imports required."""

from pathlib import Path
import sys, json
import numpy as np

HERE = Path(__file__).resolve().parent
PORTABLE = (HERE.parent / "PACKAGE").is_file()
BASE = HERE.parent if PORTABLE else HERE.parents[1]
WORK = BASE if PORTABLE else BASE / "work"
LOCAL = WORK if PORTABLE else WORK / "from-p2"
PAR = LOCAL / "results/p2"
REC = PAR / "recovery"
DST = BASE / "verification" if PORTABLE else BASE / "outputs/INTACT-P2"
sys.path.insert(0, str(WORK / "p2"))
import common

common.OUT = PAR
common.data_path = lambda name: common.S1 if name == "s1" else LOCAL / "data/p2" / name
from common import aliases, read, write, sha, SEEDS, ROOT, P1, TASK, data_path
import gate, evidence, retained, recovery_stats, lock
from evidence import table

MAIN = "act_img_rel64"
GROUPNAME = {
    "P": "平均轨迹",
    "B": "B",
    "D": "D",
    "act_img_rel": "ACT · 预训练",
    "act_scratch_abs": "ACT · 从头训练",
    "dp_rel": "Diffusion Policy",
    "equal64_B": "B",
    "equal64_D": "D",
    "equal64_ACT": "ACT · 从头训练",
    "act_img_rel64": "ACT · 预训练",
    "dp_rel64": "Diffusion Policy",
    **{f"ik_s{s}_{g}": (g if g != "ACT" else "ACT · 预训练") for s in [1, 5] for g in ["B", "D", "ACT"]},
}
SHORT = ["P", "B", "D", "act_scratch_abs", "act_img_rel", "dp_rel"]
LONG = ["P", "equal64_B", "equal64_D", "equal64_ACT", "act_img_rel64", "dp_rel64"]
IK = [f"ik_s{s}_{g}" for s in [1, 5] for g in ["B", "D", "ACT"]]


def selection(d):
    gate.validate()
    design = read(PAR / "design.json")
    assert design == json.loads(json.dumps(lock.RULES))
    dev = []
    for name, options in design["lists"].items():
        rows = [lock.summarize(t) for t in options]
        result = max(rows, key=lambda r: r["score"])["tag"]
        f = read(aliases(result) / "protocol.json")
        assert f["label"] == name and f["dev"] == rows and f["rules"] == sha(PAR / "design.json")
        for r in rows:
            dev.append(
                dict(
                    category=name,
                    tag=r["tag"],
                    steps=r["args"]["steps"],
                    condition=r["args"]["kind"],
                    seed=4002,
                    episodes=8,
                    success=r["score"][0],
                    sustained=r["score"][1],
                    grasp=r["score"][2],
                    closed_contact=r["score"][3],
                    summed_peak=r["score"][4],
                    selected=r["tag"] == result,
                    training_hash=r["dev_fit"],
                )
            )
    assert len(dev) == 9
    table(d / "development.csv", dev)
    return dev


def gather(d, must):
    cells = {}
    todo = []
    for k in list(dict.fromkeys(SHORT + LONG + IK)):
        for seed in SEEDS if k in ("B", "D") else [3072]:
            label = k if seed == 3072 else f"{k}_{seed}"
            src = retained.source(k, seed)
            hold = PAR / "hold" / k / str(seed) / "summary.json"
            if not (src / "audit_test.json").exists() or not hold.exists():
                todo.append(label)
                continue
            cells[label] = evidence.inspect(k, seed)
            print(label, cells[label]["summary"]["native"], cells[label]["summary"]["held"], flush=True)
    if todo:
        print("Pending", todo)
        assert not must
    combos = [c for c in cells.values()]
    pairs = evidence.save(d, combos)
    if must:
        (d / "summary.json").replace(d / "normal_results.json")
    out = {}
    scenes = read(P1 / TASK / "scenes/test.json")["accepted"]
    assert len(scenes) == 50
    for label, obj in cells.items():
        a = obj["summary"]
        family = a["tag"]
        for x, y in zip(obj["rows"], scenes, strict=True):
            assert x["seed"] == y["seed"] and x["index"] == y["index"] and x["model"] in (0, 2)
        out[label] = dict(
            **a,
            title=GROUPNAME[family],
            trials=[
                {
                    k: v
                    for k, v in x.items()
                    if k
                    in (
                        "seed",
                        "model",
                        "contact",
                        "grip",
                        "contact_closed",
                        "grasp",
                        "commands",
                        "decisions",
                        "success",
                        "held",
                        "dual",
                        "hold_ticks",
                        "max_lift_mm",
                        "first_closed",
                        "goal_matches",
                        "goal_id",
                        "nearest_train_id",
                    )
                }
                for x in obj["rows"]
            ],
        )
        if label.startswith("ik_"):
            assert a["steps"] == 6400 and a["demonstrations"] in (40, 1000)
        if family != "P":
            fit = read(retained.source(family, a["train_seed"]) / "fit.json")
            out[label]["python"] = fit.get("apparatus", {}).get("python", "P1")
    if must:
        assert len(out) == 21
        for x, y in [
            ("B", "D"),
            ("equal64_B", "equal64_D"),
            ("ik_s1_B", "ik_s1_D"),
            ("ik_s5_B", "ik_s5_D"),
            ("B_3073", "D_3073"),
            ("B_3074", "D_3074"),
        ]:
            a, b = out[x], out[y]
            for key in ("data_sha256", "bank", "steps", "init", "order", "windows", "train_seed"):
                assert a[key] == b[key]
            assert a["actor_sha256"] != b["actor_sha256"]
        assert (
            len(
                {
                    out[k]["init"]
                    for k in ("B", "D", "equal64_B", "equal64_D", "ik_s1_B", "ik_s1_D", "ik_s5_B", "ik_s5_D")
                }
            )
            == 1
        )
        assert len({out[k]["order"] for k in LONG[1:]}) == len({out[k]["order"] for k in SHORT[1:]}) == 1
        for size in ("1", "5"):
            trio = [out[f"ik_s{size}_{m}"] for m in ("B", "D", "ACT")]
            for x in ("steps", "order", "bank", "data_sha256", "windows", "train_seed"):
                assert len({r[x] for r in trio}) == 1, x
        assert len({out[k]["bank"] for k in IK}) == 1
        assert len({out[k]["bank"] for k in SHORT + LONG}) == 1
        assert out["ik_s1_B"]["bank"] != out["B"]["bank"]
        for label, cell in out.items():
            assert cell["goal_matches"] == 50
            ids = {x["goal_id"] for x in cell["trials"]}
            assert ids == ({400000, 400004} if label.startswith("ik_") else {0, 5}), (label, ids)
        with np.load(data_path("ik_s1") / "train.npz") as a, np.load(data_path("ik_s5") / "train.npz") as b:
            for key in ("index", "group", "goal", "commands"):
                u = a[key]
                np.testing.assert_array_equal(u, b[key][: len(u)])
    return out, pairs


def training(d):
    r = read(REC / "plan.json")
    data = read(data_path("corrected") / "data.json")
    assert data["plan"] == sha(REC / "plan.json")
    for filename, digest in [("train.npz", "data_sha256"), ("goals.npz", "goal_sha256")]:
        assert sha(data_path("corrected") / filename) == data[digest]
    clip = read(REC / "clip/summary.json")
    assert clip["code"] == sha(ROOT / "p2/clip_check.py")
    truth = {x["source"]: x for x in data["corrections"]}
    check = {x["source"]: x for x in clip["affected"]}
    assert len(truth) == 31 and len(check) == 5
    for x in check.values():
        assert x["evidence"] == sha(REC / "clip" / f"{x['seed']}_{x['kind']}.npz")
    rows = []
    for k in r["kinds"]:
        trials = sorted((REC / "train" / MAIN / k).glob("[0-9]*.json"))
        assert len(trials) == data["trials"][k]
        for f in trials:
            m = read(f)
            q = m["takeover_data"]
            ref = truth.get(m["trace"])
            assert (
                sha(f.with_suffix(".npz")) == m["trace"]
                and bool(ref) == m["correction"]
                and m["for_training"]
            )
            n = ref["expert_steps"] if ref else 0
            if ref:
                with np.load(f.with_suffix(".npz")) as z:
                    assert common.harray(z["expert_u"]) == ref["expert_target_hash"]
                    np.testing.assert_array_equal(z["expert_history"], z["actions"][-5:])
                    assert retained.score(z["teacher_hold"], z["states"][0, 2])["held"] == ref["strict"]
            limit = check.get(m["trace"], {})
            rows.append(
                dict(
                    kind=k,
                    scene=m["seed"],
                    actor=m["actor"],
                    event_trigger=m["triggered"],
                    effective=m["effective"],
                    steps_before_takeover=m["commands"],
                    accepted=m["correction"],
                    reference_held=bool(q.get("teacher_held")),
                    reason=q.get("reason"),
                    expert_labels=n,
                    targets_outside=(ref or {}).get("outside", 0),
                    clipped_steps=limit.get("changed_commands", 0),
                    clipped_replay_held=limit.get("held"),
                    hash=m["trace"],
                )
            )
    assert sum(x["expert_labels"] for x in rows) == data["teacher_commands"]
    table(d / "takeover.csv", rows)
    stats = []
    for k in r["kinds"]:
        q = [x for x in rows if x["kind"] == k]
        stats.append(
            dict(
                kind=k,
                attempts=len(q),
                **{
                    key: sum(x[key] for x in q)
                    for key in (
                        "event_trigger",
                        "effective",
                        "accepted",
                        "reference_held",
                        "expert_labels",
                        "targets_outside",
                        "clipped_steps",
                    )
                },
            )
        )
    return dict(
        training=stats,
        clip=clip,
        over=data["commands_outside"],
        commands=data["teacher_commands"],
        corrections=len(truth),
    )


def populations(d, final):
    desc = []
    for dataset in ("s1", "ik_s1", "ik_s5"):
        path = data_path(dataset)
        if not (path / "data.json").exists():
            assert not final
            continue
        md = read(path / "data.json")
        assert sha(path / "train.npz") == md["data_sha256"] and sha(path / "goals.npz") == md["goal_sha256"]
        with np.load(path / "train.npz") as z:
            ids, counts = np.unique(z["group"], return_counts=True)
            assert len(ids) == md["success"]
            steps = counts + 34
            assert steps.sum() + len(steps) == md["rows"] and counts.sum() == md["windows"]
        desc.append(
            dict(
                dataset=dataset,
                count=md["success"],
                windows=md["windows"],
                frames=md["rows"],
                commands=int(steps.sum()),
                classes_0=md["classes"].count("0_-1"),
                classes_2=md["classes"].count("2_-1"),
                median_len=float(np.median(steps)),
                low_len=int(steps.min()),
                high_len=int(steps.max()),
                passes=round(6400 * 16 / md["windows"], 3),
                train_digest=md["data_sha256"],
                template_digest=md["goal_sha256"],
            )
        )
    table(d / "demonstrations.csv", desc)
    scale = {}
    chk = PAR / "clean_check"
    if final:
        full = read(chk / "plan.json")
        assert full["count"] == 1000 and full["images_disjoint"] and full["ids_disjoint"]
        small, large = [read(data_path("ik_s" + ix) / "data.json") for ix in ("1", "5")]
        assert (
            small["digests"] == large["digests"][:40]
            and small["train_ids"] == large["train_ids"][:40]
            and len(set(large["train_ids"])) == 1000
        )
        assert small["goal_sha256"] == large["goal_sha256"] == full["templates"]
        used = set()
        for s in ["test", "dev"]:
            used.update(x["seed"] for x in read(P1 / TASK / f"scenes/{s}.json")["accepted"])
        for s in ["test", "train", "dropcheck"]:
            a = {x["seed"] for x in read(REC / f"scenes_{s}.json")["accepted"]}
            assert not a & used
            used |= a
        assert not set(large["train_ids"]) & used
        reruns = []
        for sid, i in zip(full["seeds"], full["indices"], strict=True):
            row = read(chk / f"{sid}.json")
            assert (
                row["seed"] == sid == large["train_ids"][i]
                and row["sha"] == large["digests"][i]
                and row["exact"]
            )
            reruns.append(row)
        assert len(reruns) == 16
        table(d / "independent_replays.csv", reruns)
        scale = read(PAR / "scale/3072.json")
        scale.update(
            replay_held=sum(x["held"] for x in reruns),
            replay_n=len(reruns),
            attempts=full["attempts"],
            rejected=large["rejected"],
        )
        table(
            d / "selected_training_seeds.csv",
            [
                dict(
                    position=i + 1,
                    seed=seed,
                    first_level=next(j + 1 for j, n in enumerate([40, 100, 250, 500, 1000]) if i < n),
                    model=label.split("_")[0],
                    source_sha256=h,
                )
                for i, (seed, label, h) in enumerate(
                    zip(large["train_ids"], large["classes"], large["digests"], strict=True)
                )
            ],
        )
    return dict(datasets=desc, scale=scale)


def runtime(final):
    folder = LOCAL / ("build/qa/P2" if final else "build/local02") / "results/p2/startup"
    m = {k: read(folder / (k + ".json")) for k in ["train", "sim", "transfer"]}
    assert (
        m["train"]["environment"]["python"].startswith("3.12.")
        and m["train"]["environment"]["torch"] == "2.9.1+cu128"
    )
    assert m["sim"]["reset"] and m["sim"]["physics"]["max_error"] == 0 and not m["sim"]["other_libs"]
    assert len(m["transfer"]["executed"]) == 4 and all(r["commands"] == 15 for r in m["transfer"]["executed"])
    return m


def readout(final):
    folder = DST / "tables" if final else HERE / "preview"
    folder.mkdir(exist_ok=True, parents=True)
    dev = selection(folder)
    models, pairs = gather(folder, final)
    from spatial import diagnose

    geometry = diagnose(models, folder, final)
    import contextual

    compute = contextual.compute(models, folder)
    stats = dict(
        final=final,
        models=models,
        spatial=geometry,
        compute=compute,
        pairs=pairs,
        development=dev,
        training=training(folder),
        runtime=runtime(final),
        **populations(folder, final),
    )
    if final:
        recovery_stats.DEST = folder
        report, rows, branches = recovery_stats.run()
        (folder / "summary.json").replace(folder / "recovery_results.json")
        import retry_results, probes, sensor_pair, probe_analysis, split_analysis, grip_analysis, grip_media

        ext, attempts = retry_results.report(folder=folder)
        diagnostics = probes.build(folder)
        nested = read(LOCAL / "build/qa/nested.json")
        assert [x["n"] for x in nested] == [40, 100, 250, 500, 1000] and len({x["bank"] for x in nested}) == 1
        assert (
            nested[0]["train"] == models["ik_s1_D"]["data_sha256"]
            and nested[-1]["train"] == models["ik_s5_B"]["data_sha256"]
        )
        table(folder / "five_sizes.csv", nested)
        release = read(LOCAL / "build/release.json")
        platform = read(LOCAL / "build/qa/P2-train/results/p2/startup/train.json")
        assert platform["init"] == stats["runtime"]["train"]["init"]
        stats.update(
            interventions=report,
            observed=rows,
            branches=branches,
            retry=ext,
            retry_rows=attempts,
            sensor=sensor_pair.analyze(folder),
            probes=diagnostics,
            probe=probe_analysis.run(folder),
            assistance=split_analysis.calculate(folder),
            gripper=grip_analysis.build(folder),
            filmed=grip_media.verify(folder),
            nested=nested,
            release=release,
        )
        stats.update(contextual.supplemental(stats, folder))
        assert len(stats["compute"]) == 11
        for g in "BD":
            assert report["plan"] == sha(REC / "plan.json")
            gain = stats["scale"]["gain"][g]
            assert gain["diff_pp"] == models["ik_s5_" + g]["native_pct"] - models["ik_s1_" + g]["native_pct"]
        v = [stats["scale"]["gain"][g]["diff_pp"] for g in "BD"]
        assert stats["scale"]["substantial"] == (np.mean(v) > 5 or max(v) >= 10)
    write(folder / "statistics.json", stats)
    print("Verified", len(models), "cells", len(pairs), "matched contrasts")
    return stats


if __name__ == "__main__":
    readout("--final" in sys.argv)
