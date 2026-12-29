"""Audit every free rollout, physical perturbation, paired prefix, and predicted block."""

import argparse, gc
import numpy as np
import torch
from common import OUT, ROOT, TASK, sha, harray, read, write
from recovery import BASE, CLEAN, MIX, N, folder, design
from evaluate import Agent
from rt_adapter import make, rgb, qpos
from rt_expert import measure, arm_state
from rt_roll import recompute
from rt_data import get_example, resize
from disturb import KINDS, eligible, intervene, CONFIG
from verify_grasp import sides, hold


def event_valid(kind, event, series):
    cfg = CONFIG
    assert not series[:, 11].any() and not event["during_success"]
    assert len(series) == 1 + round(250 * event["duration"])
    grounded = series[1:, -1].astype(bool)
    delta = series[0, 2] - series[1:, 2]
    gap = np.linalg.norm(series[0, :2] - series[-1, :2])
    assert abs(event["displacement"] - gap) < 1e-7
    if kind == "move":
        assert event["at"] == 20
        return gap >= 0.055
    if kind == "bump":
        assert not series[0, 10] and min(series[0, [20, 27]]) >= 0.75
        return gap >= cfg["bump_min_displacement"]
    assert kind == "slip"
    assert min(series[0, 12:14]) > 0 and event["initial_lift"] >= cfg["slip_lift"]
    # Trigger is based on height and fingers. A tilted roller can still touch the table.
    # As in the locked disturbance collector, count this as triggered but ineffective.
    airborne = not bool(series[0, -1])
    assert np.max(series[0, [20, 27]]) < 0.2 and min(series[-1, [20, 27]]) > 0.95
    free = series[1:, 10] == 0
    enough = (np.convolve(free.astype(int), np.ones(10, dtype=int), "valid") == 10).any()
    actual_landing = bool(np.any(grounded & free & (delta >= cfg["slip_fall"])))
    return bool(airborne and enough and actual_landing)


def held_check(ground, tail):
    assert tail.shape == (126, 14)
    ok = (tail[:, 2] >= ground + 0.04) & (tail[:, 12] > 0) & (tail[:, 13] > 0)
    return bool(ok[0] and ok[-1] and ok[1:].sum() >= 113)


def replay(scene, kind, q, d):
    env = make(TASK, scene["seed"], False)
    try:
        np.testing.assert_array_equal(d["first"], rgb(env))
        issued = d["actions"]
        views = d["views"]
        ground = float(measure(env)[2])
        states = [measure(env)]
        arms = [arm_state(env)]
        targets = [qpos(env)]
        contacts = [sides(env)]
        change = None
        for t, a in enumerate(issued, 1):
            if (t - 1) % 5 == 0:
                np.testing.assert_array_equal(views[(t - 1) // 5], resize(rgb(env)))
            env.take_action(a)
            if change is None and eligible(env, kind, ground, t):
                np.testing.assert_array_equal(d["before"], resize(rgb(env)))
                change, log = intervene(env, kind, q["seed"], ground)
                assert q["event"] == change
                np.testing.assert_array_equal(d["event_series"], log)
                np.testing.assert_array_equal(d["after"], resize(rgb(env)))
            states.append(measure(env))
            arms.append(arm_state(env))
            targets.append(qpos(env))
            contacts.append(sides(env))
        assert (change is not None) == q["triggered"] and bool(env.eval_success) == q["native"]
        for v, k in [(states, "states"), (arms, "actual"), (targets, "commands"), (contacts, "contacts")]:
            np.testing.assert_array_equal(d[k], v)
        if env.eval_success:
            m, arr = hold(env, ground)
            np.testing.assert_array_equal(arr, d["hold"])
            assert m["held"] == q["held"]
        np.testing.assert_array_equal(d["end"], resize(rgb(env)))
    finally:
        env.close_env(clear_cache=False)
    return dict(
        index=q["index"],
        kind=kind,
        seed=q["seed"],
        trace=q["trace"],
        triggered=q["triggered"],
        effective=q["effective"],
        exact=True,
    )


def review(agent, kind, scene, physics):
    i = scene["index"]
    tag = agent.fit["group"]
    path = folder("test", tag, kind) / f"{i:03d}.json"
    q = read(path)
    assert (
        q["index"] == i
        and q["seed"] == scene["seed"]
        and q["split"] == "test"
        and q["model"] == scene["model"]
    )
    assert (
        not q["for_training"]
        and not q["script"]
        and not q["takeover_data"]
        and q["tag"] == tag
        and q["kind"] == kind
    )
    assert q["actor"] == agent.identity and q["trace"] == sha(path.with_suffix(".npz"))
    assert q["code"] == sha(ROOT / "p2/recovery.py")
    with np.load(path.with_suffix(".npz")) as d:
        assert not any(k.startswith("expert") for k in d.files)
        x, h, u, a, states, c, touch = [
            d[k] for k in ["views", "history", "blocks", "actions", "states", "commands", "contacts"]
        ]
        assert harray(d["first"]) == q["first"] == scene["image"] and harray(states[0]) == scene["x"]
        np.testing.assert_array_equal(resize(d["first"]), x[0])
        b, nn, _ = get_example(agent.bank, d["first"])
        goal = agent.bank["goals"][b]
        assert int(b) == q["goal_idx"] and int(nn) == q["nn"] and harray(goal) == q["goal"]
        assert len(a) == q["commands"] and (len(a) == 400 or q["native"]) and len(a) <= 400
        assert len(x) == q["blocks"] == len(h) == len(u) == (len(a) + 4) // 5
        assert len(states) == len(c) == len(a) + 1 and c.shape[1] == 14
        np.testing.assert_array_equal(np.tile(c[0], (5, 1)), h[0])
        np.testing.assert_array_equal(u[:-1], h[1:])
        np.testing.assert_array_equal(a, u.reshape(-1, 14)[: len(a)])
        ok = recompute(TASK, -1, states, c)
        np.testing.assert_array_equal(ok, states[:, 11].astype(bool))
        assert not ok[:-1].any() and bool(ok[-1]) == q["native"]
        assert q["held"] == bool(q["native"] and held_check(states[0, 2], d["hold"]))
        agent.reset(i)
        for img, past, block in zip(x, h, u, strict=True):
            np.testing.assert_array_equal(agent.predict(img, goal, past), block)
        assert q["triggered"] == bool(q["event"])
        got_view = False
        issued_retry = False
        feedback_grasp = False
        if kind != "clean":
            clean = folder("test", tag, "clean") / f"{i:03d}.npz"
            with np.load(clean) as ref:
                if q["triggered"]:
                    evt = q["event"]
                    t = evt["at"]
                    log = d["event_series"]
                    assert bool(event_valid(kind, evt, log)) == q["effective"] == evt["effective"]
                    np.testing.assert_array_equal(log[0, :12], ref["states"][t])
                    np.testing.assert_array_equal(log[-1, :12], states[t])
                    prefix = min(len(a), len(ref["actions"]), ((t + 4) // 5) * 5)
                    np.testing.assert_array_equal(ref["actions"][:prefix], a[:prefix])
                    np.testing.assert_array_equal(ref["states"][:t], states[:t])
                    edge = ((t + 4) // 5) * 5
                    got_view = bool(len(a) > edge)
                    if got_view:
                        hand = a[edge:][:, [6, 13]]
                        # An intentional open, then close, both issued after the first new image.
                        j = np.flatnonzero((hand > 0.65).all(axis=1))
                        issued_retry = bool(len(j) and np.any((hand[j[0] + 1 :] < 0.2).all(1)))
                        valid = (
                            (np.min(touch, axis=1) > 0)
                            & (np.max(c[:, [6, 13]], axis=1) < 0.2)
                            & (states[:, 2] - states[0, 2] >= 0.02)
                        )
                        assert bool(np.any(valid[t + 1 :]) and q["effective"]) == q["reacquired"]
                        feedback_grasp = bool(np.any(valid[edge + 1 :]))
                else:
                    assert not q["effective"]
                    np.testing.assert_array_equal(ref["actions"], a)
                    np.testing.assert_array_equal(ref["states"], states)
        assert q["recovered"] == bool(q["effective"] and q["native"] and (kind != "slip" or q["reacquired"]))
        assert q["recovered_held"] == bool(q["recovered"] and q["held"])
        strict = bool(
            q["recovered_held"] and got_view and feedback_grasp and (kind != "slip" or issued_retry)
        )
        rel = bool(q["triggered"] and q["effective"] and q["event"]["at"] % 5 != 0)
        sampled = replay(scene, kind, q, d) if physics else None
    return dict(
        index=i,
        seed=q["seed"],
        tag=tag,
        kind=kind,
        model=scene["model"],
        trace=q["trace"],
        blocks=len(u),
        commands=len(a),
        effective=q["effective"],
        native=q["native"],
        held=q["held"],
        triggered=q["triggered"],
        recovered=q["recovered"],
        recovered_held=q["recovered_held"],
        saw_after=got_view,
        after_grasp=feedback_grasp,
        opened_closed=issued_retry,
        mid_block=rel,
        strict=strict,
    ), sampled


def run(tag, kind):
    scene = read(OUT / "recovery/scenes_test.json")["accepted"]
    assert len(scene) == N
    agent = Agent(tag, 3072)
    audit = OUT / "recovery/audit" / tag / f"{kind}.json"
    # Stage-only target for physics selection. Never used for training or filtering.
    q = [read(folder("test", tag, kind) / f"{i:03d}.json") for i in range(N)]
    order = sorted(range(N), key=lambda i: (not q[i]["effective"], not q[i]["held"], not q[i]["native"], i))
    idx = order[0]
    items = []
    reruns = []
    for s in scene:
        r, rerun = review(agent, kind, s, s["index"] == idx)
        if rerun:
            reruns.append(rerun)
            gc.collect()
        items.append(r)
    detail = {
        k: sum(x[k] for x in items)
        for k in [
            "blocks",
            "commands",
            "triggered",
            "effective",
            "native",
            "held",
            "recovered",
            "recovered_held",
            "strict",
        ]
    }
    write(
        audit,
        dict(
            counts=detail,
            rows=items,
            actor=agent.identity,
            protocol=sha(OUT / "recovery/plan.json"),
            reruns=reruns,
            n=N,
            code=sha(__file__),
        ),
    )
    print("REVIEW", tag, kind, detail, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=[BASE, CLEAN, MIX])
    p.add_argument("kind", choices=["clean"] + KINDS)
    a = p.parse_args()
    torch.set_num_threads(1)
    design()
    run(a.tag, a.kind)
