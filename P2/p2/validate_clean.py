"""Independent checks on all samples, plus a fixed 16-example cross-runtime physical replay."""

import argparse, gc
import numpy as np
from common import ROOT, TASK, OUT, write, read, sha, data_path, P1
from population import prefix, SOURCE
from pack_clean import validate_record
from lock import immutable


def full():
    rows, all_trials = prefix(1000)
    blocked = set()
    for split in ["dev", "test"]:
        blocked |= {x["initial_view_sha256"] for x in read(P1 / TASK / f"scenes/{split}.json")["accepted"]}
    for rec in rows:
        assert rec["rgb0_sha"] not in blocked
        assert rec["ik"] == sha(ROOT / "p2/ik.py") and rec["collector"] == sha(ROOT / "p2/collect.py")
    a, b = [read(data_path(name) / "data.json") for name in ("ik_s1", "ik_s5")]
    assert a["train_ids"] == b["train_ids"][:40] and b["train_ids"] == [r["seed"] for r in rows]
    assert a["goal_sha256"] == b["goal_sha256"]
    pick = np.sort(np.random.default_rng(5566).choice(1000, 16, replace=False))
    spec = dict(
        indices=pick.tolist(),
        seeds=[rows[k]["seed"] for k in pick],
        count=len(rows),
        attempts=len(all_trials),
        trials_in_train=len(rows),
        ids_disjoint=True,
        images_disjoint=True,
        templates=a["goal_sha256"],
        source=sha(SOURCE / "prefix_1000.json"),
    )
    immutable(OUT / "clean_check/plan.json", spec)
    return spec


def replay(index):
    import ik
    from rt_adapter import make, rgb, qpos
    from rt_expert import measure, arm_state
    from rt_data import resize
    from verify_grasp import hold

    ref = read(OUT / "clean_check/plan.json")
    seed = ref["seeds"][index]
    dest = OUT / f"clean_check/{seed}.json"
    path = SOURCE / f"{seed}.npz"
    if dest.exists():
        assert read(dest)["sha"] == sha(path)
        return
    record = read(path.with_suffix(".json"))
    assert record["sha256"] == sha(path)
    env = make(TASK, seed, False)
    try:
        with np.load(path) as d:
            frames = d["rgb"]
            acts = validate_record(record, d)
            np.testing.assert_array_equal(rgb(env), d["first"])
            actual = [arm_state(env)]
            states = [measure(env)]
            commands = [qpos(env)]
            target, parts = ik.commands(states[0][:7].astype(float), env.model_id)
            np.testing.assert_array_equal(acts, target[: len(acts)])
            assert parts == record["phase"]
            for t, u in enumerate(acts):
                if t % 5 == 0:
                    np.testing.assert_array_equal(resize(rgb(env)), frames[t])
                env.take_action(u)
                actual.append(arm_state(env))
                states.append(measure(env))
                commands.append(qpos(env))
            np.testing.assert_array_equal(resize(rgb(env)), frames[-1])
            for key, observed in [("states", states), ("commands", commands), ("actual", actual)]:
                np.testing.assert_array_equal(d[key], observed)
            assert env.eval_success
            quality, _ = hold(env, states[0][2])
            write(
                dest,
                dict(
                    seed=seed, sha=sha(path), exact=True, model=int(env.model_id), ticks=len(acts), **quality
                ),
            )
            print("REPLAYED", seed, len(acts), quality["held"], flush=True)
    finally:
        env.close_env(clear_cache=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["full", "play"])
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=16)
    a = p.parse_args()
    if a.mode == "full":
        print(full())
    else:
        for i in range(a.start, a.stop):
            replay(i)
            gc.collect()
