"""Secondary comparison. Same parent trajectory and disturbance, swap at the next observation."""

import argparse, gc, time
import numpy as np
import torch
from recovery import N, BASE, CLEAN, MIX, folder, design
from lock import immutable
from common import OUT, TASK, sha, harray, write, read
from evaluate import Agent
from rt_adapter import make, rgb, qpos
from rt_expert import measure, arm_state, write_npz
from rt_data import resize, get_example
from rt_roll import recompute
from disturb import KINDS, eligible, intervene
from verify_grasp import sides, hold


def protocol():
    rule = dict(
        parent=BASE,
        actors=[CLEAN, MIX],
        kinds=KINDS,
        manifest=sha(OUT / "recovery/plan.json"),
        eligibility="Every effective parent perturbation with a full subsequent decision. No teacher. Disclose n per type.",
        switching="Replay the initial parent commands and perturbation. At the first refresh after the disturbance, use a new controller for the remainder.",
        primary="Native AND sustained dual contact after the replayed disturbance, total <=400 issued actions.",
        slip="Also report active post-feedback opening >0.65 and closing <0.20 followed by stable bilateral regrasp.",
        visual_probe="Change in the first predicted block when replacing only the fresh image with the parent clean image of the same step. Not an outcome measure.",
    )
    immutable(OUT / "recovery/branch.json", rule)


def replay_prefix(env, q, d, edge):
    e = None
    x = d["states"]
    actions = d["actions"]
    views = d["views"]
    for t, u in enumerate(actions[:edge], 1):
        if (t - 1) % 5 == 0:
            np.testing.assert_array_equal(resize(rgb(env)), views[(t - 1) // 5])
        env.take_action(u)
        assert not env.eval_success
        if e is None and eligible(env, q["kind"], x[0, 2], t):
            e, series = intervene(env, q["kind"], q["seed"], x[0, 2])
            assert e == q["event"]
            np.testing.assert_array_equal(series, d["event_series"])
        np.testing.assert_array_equal(x[t], measure(env))
    assert env.take_action_cnt == edge and e is not None
    np.testing.assert_array_equal(resize(rgb(env)), views[edge // 5])
    np.testing.assert_array_equal(qpos(env), d["commands"][edge])
    np.testing.assert_array_equal(arm_state(env), d["actual"][edge])


def run(agent, kind, i):
    parent = folder("test", BASE, kind) / f"{i:03d}.json"
    q = read(parent)
    tag = agent.fit["group"]
    dest = OUT / "recovery/paired" / tag / kind / f"{i:03d}.json"
    if dest.exists():
        r = read(dest)
        assert r["parent"] == q["trace"] and r["actor"] == agent.identity
        if r["eligible"]:
            assert sha(dest.with_suffix(".npz")) == r["trace"]
        return
    assert (
        q["trace"] == sha(parent.with_suffix(".npz"))
        and q["index"] == i
        and not q["script"]
        and not q["for_training"]
    )
    start = 5 * ((q["event"]["at"] + 4) // 5) if q["triggered"] else 0
    valid = q["effective"] and q["commands"] > start and start > 0
    info = dict(
        eligible=valid,
        index=i,
        seed=q["seed"],
        kind=kind,
        tag=tag,
        actor=agent.identity,
        parent=q["trace"],
        switch=start,
        parent_hold=q["recovered_held"],
    )
    if not valid:
        write(dest, info)
        return
    clock = time.time()
    env = make(TASK, q["seed"], False)
    try:
        with np.load(parent.with_suffix(".npz")) as d:
            np.testing.assert_array_equal(rgb(env), d["first"])
            b, _, _ = get_example(agent.bank, d["first"])
            goal = agent.bank["goals"][b]
            assert harray(goal) == q["goal"]
            replay_prefix(env, q, d, start)
            history = d["history"][start // 5]
            ground = float(d["states"][0, 2])
            np.testing.assert_array_equal(history, d["actions"][start - 5 : start])
            base_obs = d["views"][start // 5]
            base_actions = d["blocks"][start // 5]
        states = [measure(env)]
        commands = [qpos(env)]
        contacts = [sides(env)]
        obs = []
        prior = []
        blocks = []
        issued = []
        agent.reset(i)
        while not env.eval_success and env.take_action_cnt < 400:
            obs.append(resize(rgb(env)))
            prior.append(history)
            y = agent.predict(obs[-1], goal, history)
            blocks.append(y)
            for u in y:
                env.take_action(u)
                issued.append(u)
                states.append(measure(env))
                commands.append(qpos(env))
                contacts.append(sides(env))
                if env.eval_success:
                    break
            history = y
        assert start + len(issued) == env.take_action_cnt
        np.testing.assert_array_equal(obs[0], base_obs)
        np.testing.assert_array_equal(issued, np.array(blocks).reshape(-1, 14)[: len(issued)])
        np.testing.assert_array_equal(np.array(prior)[1:], np.array(blocks)[:-1])
        agent.reset(i)
        for x, h, u in zip(obs, prior, blocks, strict=True):
            np.testing.assert_array_equal(u, agent.predict(x, goal, h))
        native = bool(env.eval_success)
        states = np.asarray(states)
        commands = np.asarray(commands)
        ok = recompute(TASK, -1, states, commands)
        np.testing.assert_array_equal(ok, states[:, 11].astype(bool))
        assert not ok[:-1].any() and native == bool(ok[-1])
        extra = {}
        retained = False
        if native:
            m, extra["tail"] = hold(env, ground)
            retained = m["held"]
        hands = np.asarray(issued)[:, [6, 13]]
        j = np.flatnonzero(np.min(hands, axis=1) > 0.65)
        again = bool(len(j) and np.any(np.max(hands[j[0] + 1 :], axis=1) < 0.20))
        renewed = bool(
            np.any(
                (np.min(contacts, axis=1) > 0)[1:]
                & (np.max(commands[1:, [6, 13]], axis=1) < 0.2)
                & (states[1:, 2] > ground + 0.02)
            )
        )
        strict = bool(renewed and retained and (kind != "slip" or again))
        contrast = None
        with np.load(folder("test", BASE, "clean") / f"{i:03d}.npz") as old:
            if len(old["views"]) > start // 5:
                np.testing.assert_array_equal(old["history"][start // 5], prior[0])
                counter = old["views"][start // 5]
                agent.reset(i)
                cf = agent.predict(counter, goal, prior[0])
                dy = np.abs(cf - blocks[0])
                extra.update(no_event_image=counter, no_event_command=cf)
                contrast = dict(
                    arm_rad=float(np.delete(dy, [6, 13], axis=1).mean()), jaw=float(dy[:, [6, 13]].mean())
                )
        file = dest.with_suffix(".npz")
        write_npz(
            file,
            states=states,
            commands=commands,
            contacts=contacts,
            actions=issued,
            views=obs,
            blocks=blocks,
            history=prior,
            **extra,
        )
        info.update(
            trace=sha(file),
            native=native,
            held=retained,
            open_then_close=again,
            reacquired=renewed,
            strict=strict,
            commands=env.take_action_cnt,
            first_view=harray(obs[0]),
            history=harray(prior[0]),
            switch_state=harray(states[0]),
            vs_parent=float(np.abs(base_actions - blocks[0]).mean()),
            visual_change=contrast,
            seconds=round(time.time() - clock, 2),
        )
        write(dest, info)
        print(
            "PAIRED",
            tag,
            kind,
            i,
            start,
            int(native),
            int(retained),
            int(strict),
            info["seconds"],
            flush=True,
        )
    finally:
        env.close_env(clear_cache=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=[CLEAN, MIX])
    p.add_argument("kind", choices=KINDS)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=N)
    p.add_argument("--plan", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    design()
    protocol()
    if not a.plan:
        policy = Agent(a.tag, 3072)
        for i in range(a.start, min(a.stop, N)):
            run(policy, a.kind, i)
            gc.collect()
