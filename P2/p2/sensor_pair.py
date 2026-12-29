"""Exploratory paired sensor readout at equal command history and equal physics time.
No ACT step or extra training. These are static images, not additional control attempts.
"""

import argparse, gc
import numpy as np
from common import TASK, OUT, ROOT, read, write, sha, harray
from evidence import table
from lock import immutable
from retry_filter import closed, score, visual, STATS

FOLDER = OUT / "sensor_pair"
REF = OUT / "retry/test/unchanged/slip"


def source():
    allq = [read(REF / f"{i:03}.json") for i in range(16)]
    return [r for r in allq if r["effective"]]


def design():
    return dict(
        detector=sha(STATS),
        parent=sha(OUT / "retry/protocol.json"),
        included=[dict(index=r["index"], seed=r["seed"], source=r["trace"]) for r in source()],
        protocol="All physically effective drops in the additional 16 ACT control starts. Paired fixed-pose test of the existing RGB detector, not an autonomous trial. Replay to the same eligible point. Hold the previous commands for 160 ticks or inject the same forced drop for 160 ticks. Both then receive the last pre-event control for 160 ticks. Compare actual no-contact table vs held airborne pairs after the common command. Never call ACT after branching.",
        ticks=160,
        hz=250,
        min_height_m=0.02,
        gate="same pre-event 5 actions, both closed",
        code=sha(ROOT / "p2/sensor_pair.py"),
    )


def record(env):
    from rt_adapter import qpos, obj
    from rt_expert import measure
    from verify_grasp import sides

    names = {obj(env).get_name(), env.table.name}
    table_touch = any(
        len(c.points) and {x.entity.name for x in c.bodies} == names for c in env.scene.get_contacts()
    )
    return np.r_[measure(env), sides(env), qpos(env), int(table_touch)]


def run(q, slip):
    from rt_adapter import make, rgb, qpos
    from rt_data import resize
    from rt_expert import write_npz
    from disturb import CONFIG, intervene
    from verify_grasp import freeze_step

    stem = f"{q['index']:03}"
    kind = "release" if slip else "stay"
    p = FOLDER / kind / (stem + ".npz")
    path = REF / (stem + ".npz")
    stamp = sha(FOLDER / "protocol.json")
    assert q["trace"] == sha(path) and q["effective"]
    if p.with_suffix(".json").is_file():
        r = read(p.with_suffix(".json"))
        assert r["protocol"] == stamp and r["trace"] == sha(p)
        return
    ticks = 160
    assert CONFIG["slip_ticks"] == ticks
    env = make(TASK, q["seed"], False)
    try:
        with np.load(path) as f:
            u = f["actions"][: q["event"]["at"]]
            assert harray(rgb(env)) == q["first"] and closed(u[-5:])
            for a in u:
                env.take_action(a)
            pre = record(env)
            before = resize(rgb(env))
            np.testing.assert_array_equal(before, f["before"])
            np.testing.assert_array_equal(pre, f["event_series"][0])
            pose = qpos(env)
            assert max(pose[[6, 13]]) < 0.2
            if slip:
                detail, x = intervene(env, "slip", q["seed"], float(f["states"][0, 2]))
                np.testing.assert_array_equal(x, f["event_series"])
                assert detail == q["event"]
            else:
                values = [pre]
                for j in range(ticks):
                    freeze_step(env, pose)
                    values.append(record(env))
                x = np.asarray(values)
            middle = resize(rgb(env))
            if slip:
                np.testing.assert_array_equal(middle, f["after"])
            second = []
            for j in range(ticks):
                freeze_step(env, pose)
                second.append(record(env))
            end = resize(rgb(env))
            assert env.take_action_cnt == len(u)
            trace = np.concatenate([x, np.asarray(second)])
            write_npz(p, trace=trace, before=before, middle=middle, end=end, prior=u[-5:], hold_command=pose)
            write(
                p.with_suffix(".json"),
                dict(
                    seed=q["seed"],
                    index=q["index"],
                    source=q["trace"],
                    tag=kind,
                    trace=sha(p),
                    protocol=stamp,
                    commands=len(u),
                ),
            )
            print(
                "SENSOR",
                kind,
                q["index"],
                len(u),
                trace[-1, 10],
                trace[-1, -1],
                float(trace[-1, 2] - f["states"][0, 2]),
                flush=True,
            )
    finally:
        env.close_env(clear_cache=False)
        gc.collect()


def analyze(folder=None):
    doc = read(FOLDER / "protocol.json")
    assert design() == doc
    model = read(STATS)
    out = []
    for q in source():
        i = q["index"]
        p = REF / f"{i:03}.npz"
        assert sha(p) == q["trace"]
        row = dict(index=i, seed=q["seed"], model=q["model"], source=q["trace"])
        with np.load(p) as z:
            ground = z["states"][0, 2]
            prior = z["actions"][: q["event"]["at"]][-5:]
            assert closed(prior)
            for kind in ("stay", "release"):
                file = FOLDER / kind / p.name
                m = read(file.with_suffix(".json"))
                assert m == dict(
                    seed=q["seed"],
                    index=i,
                    source=q["trace"],
                    tag=kind,
                    trace=sha(file),
                    protocol=sha(FOLDER / "protocol.json"),
                    commands=q["event"]["at"],
                )
                with np.load(file) as d:
                    t = d["trace"]
                    assert np.isfinite(t).all() and t.shape == (321, 29)
                    np.testing.assert_array_equal(t[0], z["event_series"][0])
                    np.testing.assert_array_equal(d["before"], z["before"])
                    np.testing.assert_array_equal(d["prior"], prior)
                    np.testing.assert_array_equal(d["hold_command"], t[0, 14:28])
                    np.testing.assert_allclose(t[-1, 14:28], t[0, 14:28], rtol=0, atol=2e-4)
                    if kind == "release":
                        np.testing.assert_array_equal(t[:161], z["event_series"])
                        np.testing.assert_array_equal(d["middle"], z["after"])
                    else:
                        assert (t[:, [20, 27]] < 0.2).all()
                    for when in ("middle", "end"):
                        j = 160 if when == "middle" else 320
                        sample = score(visual(d[when]), model)
                        key = kind + "_" + when + "_"
                        row[key + "mm"] = float((t[j, 2] - ground) * 1e3)
                        row[key + "held"] = bool(
                            t[j, -1] == 0 and min(t[j, 12:14]) > 0 and t[j, 2] - ground >= 0.02
                        )
                        row[key + "dropped"] = bool(t[j, -1] > 0 and t[j, 10] == 0)
                        row[key + "score"] = sample
                        row[key + "alarm"] = bool(sample is not None and sample > model["cut"])
                        row[key + "rgb"] = harray(d[when])
                row[kind + "_sha"] = m["trace"]
        row["clear"] = row["stay_end_held"] and row["release_end_dropped"]
        out.append(row)
    matched = [r for r in out if r["clear"]]
    stats = {}
    for when in ("middle", "end"):
        stats[when] = dict(
            hits=sum(q["release_" + when + "_alarm"] for q in matched),
            false_alarms=sum(q["stay_" + when + "_alarm"] for q in matched),
            both_correct=sum(
                q["release_" + when + "_alarm"] and not q["stay_" + when + "_alarm"] for q in matched
            ),
            separated_at_measurement=sum(
                q["release_" + when + "_dropped"] and q["stay_" + when + "_held"] for q in matched
            ),
        )
    report = dict(
        eligible=len(out),
        matched=len(matched),
        scores=stats,
        protocol=sha(FOLDER / "protocol.json"),
        threshold=model["cut"],
    )
    dst = folder if folder else OUT / "tables/sensor"
    write(dst / "sensor.json", report)
    table(dst / "sensor.csv", out)
    return report


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=("collect", "report"))
    a.add_argument("--start", type=int, default=0)
    a.add_argument("--stop", type=int, default=16)
    cfg = a.parse_args()
    if cfg.mode == "collect":
        immutable(FOLDER / "protocol.json", design())
        for q in source():
            if cfg.start <= q["index"] < cfg.stop:
                for flag in (False, True):
                    run(q, flag)
    else:
        print(analyze(), flush=True)
