"""Post-hoc mechanistic control. Replace only the camera stream with matched no-event views.
No commands, poses or outcomes of the paired clean episode are supplied to the actor.
"""

import argparse, gc
import numpy as np
import torch
from common import OUT, TASK, sha, read, write, harray, aliases
from recovery import BASE, folder
from lock import immutable
from rec_audit import event_valid
from evaluate import Agent
from rt_adapter import make, rgb, qpos
from rt_expert import measure, write_npz
from rt_data import resize, get_example
from rt_roll import recompute
from verify_grasp import hold, sides
from disturb import eligible, intervene

BASE_DIR = OUT / "recovery/visual_control"
KINDS = ["move", "bump", "slip"]


def protocol():
    spec = dict(
        tag=BASE,
        seed=3072,
        actor=sha(aliases(BASE) / "3072/weights.pt"),
        code=sha(__file__),
        plan=sha(OUT / "recovery/plan.json"),
        scenes=sha(OUT / "recovery/scenes_test.json"),
        kinds=KINDS,
        type="Secondary post-hoc probe, no training. All effective parent perturbations, matched no-event camera replay from the same seed. Repeat the final input frame after the paired no-event episode ends. Both policies observe their own command history and keep the same fixed goal.",
        outcomes=[
            "Native success with retained lift within the same 400 commands.",
            "Also compare within the paired clean horizon, before any repeated frame.",
        ],
        rule="The clean and disturbed runs must be identical up to intervention. Participants never receive contact, success, perturbation or object state as policy inputs.",
    )
    immutable(BASE_DIR / "protocol.json", spec)
    return spec


def run(agent, scene, kind, protocol):
    idx = scene["index"]
    ref = folder("test", BASE, "clean") / f"{idx:03d}.json"
    real = folder("test", BASE, kind) / ref.name
    out = BASE_DIR / kind / ref.name
    base = read(ref)
    truth = read(real)
    for p, q in [(ref, base), (real, truth)]:
        assert (
            q["actor"] == protocol["actor"]
            and q["seed"] == scene["seed"]
            and q["index"] == idx
            and q["tag"] == BASE
        )
        assert q["first"] == scene["image"] and q["trace"] == sha(p.with_suffix(".npz"))
        assert not q["script"] and not q["for_training"]
    assert truth["goal"] == base["goal"]
    meta = dict(
        index=idx,
        seed=scene["seed"],
        kind=kind,
        record=truth["trace"],
        nominal=base["trace"],
        nominal_horizon=base["commands"],
        eligible=truth["effective"],
    )
    if out.exists():
        old = read(out)
        assert all(old[k] == v for k, v in meta.items())
        if old["eligible"]:
            assert old["sha"] == sha(out.with_suffix(".npz"))
        return
    if not truth["effective"]:
        write(out, meta)
        return
    env = make(TASK, scene["seed"], False)
    try:
        first = rgb(env)
        assert harray(first) == scene["image"] and harray(measure(env)) == scene["x"]
        goal_idx, _, _ = get_example(agent.bank, first)
        goal = agent.bank["goals"][goal_idx]
        assert harray(goal) == truth["goal"]
        with np.load(ref.with_suffix(".npz")) as d:
            feed = d["views"]
            pristine = d["actions"]
        assert len(feed) == (len(pristine) + 4) // 5 and len(pristine) == base["commands"]
        agent.reset(idx)
        past = np.tile(qpos(env), (5, 1))
        states = [measure(env)]
        hand = [sides(env)]
        commands = [qpos(env)]
        ground = float(states[0][2])
        history = []
        blocks = []
        issued = []
        camera = []
        camera_index = []
        t = 0
        event = None
        last = {}
        while not env.eval_success and t < 400:
            ix = min(t // 5, len(feed) - 1)
            obs = feed[ix]
            actual = resize(rgb(env))
            if event is None:
                np.testing.assert_array_equal(actual, obs)
            camera_index.append(ix)
            camera.append(actual)
            history.append(past)
            block = agent.predict(obs, goal, past)
            blocks.append(block)
            for a in block:
                env.take_action(a)
                issued.append(a)
                t += 1
                if event is None and eligible(env, kind, ground, t):
                    event, series = intervene(env, kind, scene["seed"], ground)
                    assert event == truth["event"] and event_valid(kind, event, series)
                    last["event_series"] = series
                states.append(measure(env))
                commands.append(qpos(env))
                hand.append(sides(env))
                if env.eval_success:
                    break
            past = block
        assert event is not None and t == env.take_action_cnt
        n = min(len(pristine), len(issued))
        np.testing.assert_array_equal(issued[:n], pristine[:n])
        e = event["at"]
        edge = ((e + 4) // 5) * 5
        with np.load(real.with_suffix(".npz")) as d:
            np.testing.assert_array_equal(last["event_series"], d["event_series"])
            m = min(t, edge, truth["commands"])
            np.testing.assert_array_equal(states[: m + 1], d["states"][: m + 1])
            np.testing.assert_array_equal(issued[:m], d["actions"][:m])
            if t > edge and truth["commands"] > edge:
                np.testing.assert_array_equal(camera[edge // 5], d["views"][edge // 5])
                last["control_first_real"] = d["blocks"][edge // 5]
        hit = bool(env.eval_success)
        retained = False
        if hit:
            h, last["tail"] = hold(env, ground)
            retained = h["held"]
        agent.reset(idx)
        for j, (x, y) in enumerate(zip(history, blocks, strict=True)):
            np.testing.assert_array_equal(y, agent.predict(feed[camera_index[j]], goal, x))
        states = np.asarray(states)
        commands = np.asarray(commands)
        ok = recompute(TASK, -1, states, commands)
        np.testing.assert_array_equal(ok, states[:, 11].astype(bool))
        assert bool(ok[-1]) == hit and not ok[:-1].any()
        target = out.with_suffix(".npz")
        write_npz(
            target,
            actions=issued,
            blocks=blocks,
            history=history,
            states=states,
            commands=commands,
            contacts=hand,
            physical_views=camera,
            feed_index=camera_index,
            **last,
        )
        evidence = dict(
            **meta,
            sha=sha(target),
            held=retained,
            native=hit,
            commands=t,
            real_held=truth["held"],
            real_native=truth["native"],
            real_commands=truth["commands"],
            held_same_time=bool(retained and t <= len(pristine)),
            real_held_same_time=bool(truth["held"] and truth["commands"] <= len(pristine)),
            repeats=max(0, len(blocks) - len(feed)),
        )
        write(out, evidence)
        print("VIDEO_CONTROL", kind, idx, truth["held"], retained, t, flush=True)
    finally:
        env.close_env(clear_cache=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["plan"] + KINDS)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=16)
    a = p.parse_args()
    torch.set_num_threads(1)
    spec = protocol()
    if a.kind != "plan":
        agent = Agent(BASE, 3072)
        scenes = read(OUT / "recovery/scenes_test.json")["accepted"]
        for s in scenes[a.start : a.stop]:
            run(agent, s, a.kind, spec)
            gc.collect()
