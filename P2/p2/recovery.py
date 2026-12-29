"""Paired disturbances, autonomous closed loops and expert-only corrections for DAgger."""

import argparse, gc, time
import numpy as np
import torch
from common import TASK, ROOT, OUT, read, write, sha, harray
from gate import validate
from rt_adapter import make, qpos, rgb
from rt_expert import write_npz, measure, arm_state
from rt_data import resize, get_example
from disturb import eligible, intervene, KINDS, CONFIG
from correct import correction
from verify_grasp import sides, hold
from evaluate import Agent
from lock import immutable
import ik

BASE = "act_img_rel64"
CLEAN = "extra_clean"
MIX = "extra_recovery"
TEACHER = "script"
SPLITS = {"dropcheck": 510000, "train": 520000, "train2": 521000, "test": 530000, "dev": 540000}
N = 16


def design():
    gate = validate()
    assert gate["tag"] == BASE and gate["seed"] == 3072
    rules = dict(
        parent=gate,
        kinds=KINDS,
        config=CONFIG,
        evaluation=["clean"] + KINDS,
        allowed_agents=[BASE, CLEAN, MIX],
        demo_start=SPLITS["train"],
        max_stable_scenes=24,
        test_size=N,
        seed=3072,
        test_first=SPLITS["test"],
        allow_privilege="Disturbance trigger and takeover data collection only. No privileged signal to actors.",
        batch=16,
        steps=1600,
        adamw_lr=0.000005,
        clean_fraction=0.5,
        sampler="Half the mixed batch shares the exact sampled clean windows with the 40-only control. For the other half, use actual corrected actions, emphasizing takeover onsets.",
        max_commands=400,
        step=5,
        selection="First twelve effective, natively successful bilateral corrections per disturbance, up to 24 on-policy attempts each.",
        finetuning="Start from the same ACT, optimizer reset, add 1600 updates with official 40 or official 40 plus the labeled successful expert corrections.",
        denominator="Report trigger, effective, native, recovered/attempted, recovered/effective, retained after half a second. No censoring on missed grasp or failed trigger.",
        slip="After >=35 mm bilateral lift, open the fingers. A realised drop requires >=10 consecutive contact-free physics ticks and >=20 mm fall with physical table contact while free of both hands.",
        code={
            name: sha(ROOT / "p2" / name)
            for name in ["correct.py", "disturb.py", "recovery.py", "verify_grasp.py"]
        },
    )
    immutable(OUT / "recovery/plan.json", rules)
    return rules


def plans(split, total):
    assert split in SPLITS and 0 < total <= 200
    path = OUT / "recovery" / ("scenes_" + split + ".json")
    if path.exists():
        data = read(path)
        assert len(data["accepted"]) == total
        return data["accepted"]
    accepted = []
    rejected = []
    for seed in range(SPLITS[split], SPLITS[split] + total + 200):
        try:
            env = make(TASK, seed, False)
        except Exception as error:
            if type(error).__name__ != "UnStableError":
                raise
            rejected.append(seed)
            continue
        try:
            accepted.append(
                dict(
                    index=len(accepted),
                    seed=seed,
                    x=harray(measure(env)),
                    image=harray(rgb(env)),
                    model=int(env.model_id),
                )
            )
        finally:
            env.close_env(clear_cache=False)
        if len(accepted) == total:
            break
        gc.collect()
    assert len(accepted) == total
    write(path, dict(split=split, accepted=accepted, rejected=rejected, policy_calls=0))
    print("SCENES", split, len(accepted), len(rejected), flush=True)
    return accepted


def folder(split, tag, kind):
    assert split in SPLITS and kind in ["clean"] + KINDS
    return OUT / "recovery" / split / tag / kind


def meta(split, tag, kind):
    return [read(f) for f in sorted(folder(split, tag, kind).glob("[0-9][0-9][0-9].json"))]


def attempt(agent, tag, split, kind, scene, takeover):
    i = scene["index"]
    seed = scene["seed"]
    out = folder(split, tag, kind) / f"{i:03d}.json"
    if out.exists():
        q = read(out)
        assert (
            q["actor"] == agent.identity
            and q["for_training"] == takeover
            and q["seed"] == seed
            and sha(out.with_suffix(".npz")) == q["trace"]
        )
        return q
    if split == "test":
        assert not takeover and tag in (BASE, CLEAN, MIX)
    if takeover:
        assert split in ("train", "train2", "dropcheck") and kind != "clean"
    start = time.monotonic()
    env = make(TASK, seed, False)
    try:
        x = measure(env)
        first = rgb(env)
        assert harray(x) == scene["x"] and harray(first) == scene["image"]
        assert env.step_lim == 400 and not env.eval_success
        agent.reset(i)
        ground = float(x[2])
        goal_id, nearest, _ = get_example(agent.bank, first)
        goal = agent.bank["goals"][goal_id]
        history = np.tile(qpos(env), (5, 1))
        states = [x]
        actual = [arm_state(env)]
        commands = [qpos(env)]
        touch = [sides(env)]
        observations = []
        priors = []
        blocks = []
        issued = []
        event = None
        possible = None
        extras = {}
        t = 0
        if tag == TEACHER:
            assert split == "dropcheck"
            possible, _ = ik.commands(x[:7].astype(float), env.model_id)
            possible = np.pad(possible, ((0, 405 - len(possible)), (0, 0)), mode="edge")
        while t < 400 and not env.eval_success:
            obs = resize(first if t == 0 else rgb(env))
            observations.append(obs)
            priors.append(history)
            block = agent.predict(obs, goal, history) if tag != TEACHER else possible[t : t + 5]
            blocks.append(block)
            for u in block:
                env.take_action(u)
                issued.append(u)
                t += 1
                if event is None and eligible(env, kind, ground, t):
                    extras["before"] = resize(rgb(env))
                    event, extras["event_series"] = intervene(env, kind, seed, ground)
                    extras["after"] = resize(rgb(env))
                states.append(measure(env))
                touch.append(sides(env))
                actual.append(arm_state(env))
                commands.append(qpos(env))
                if env.eval_success:
                    break
            history = block
            if takeover and event is not None:
                break
            if tag == TEACHER and t >= 135:
                break
        assert t == env.take_action_cnt and len(observations) == (t + 4) // 5
        native = bool(env.eval_success)
        assert native == bool(states[-1][11])
        effective = bool(event and event["effective"] and not event["during_success"])
        holdinfo = {}
        teach = {}
        if native:
            holdinfo, extras["hold"] = hold(env, ground)
        if takeover and effective and not native and t + 40 <= 400:
            assert t % 5 == 0
            teach, e = correction(env, kind, history)
            extras.update(e)
            if teach["teacher_ok"]:
                assert env.eval_success
                teach_hold, extras["teacher_hold"] = hold(env, ground)
                teach["teacher_held"] = teach_hold["held"]
        extras["end"] = resize(rgb(env))
        # Re-grasp diagnostics are computed after completion, never fed into the learner.
        close = np.max(np.asarray(commands)[:, [6, 13]], axis=1) < 0.2
        both = np.min(touch, axis=1) > 0
        reacquired = False
        if effective:
            after = event["at"] + 1
            reacquired = bool(np.any((close & both & (np.asarray(states)[:, 2] - ground >= 0.02))[after:]))
        held = holdinfo.get("held", False)
        recovered = bool(native and effective and (kind != "slip" or reacquired))
        dst = out.with_suffix(".npz")
        write_npz(
            dst,
            first=first,
            views=observations,
            history=priors,
            blocks=blocks,
            actions=issued,
            states=states,
            commands=commands,
            actual=actual,
            contacts=touch,
            **extras,
        )
        record = dict(
            task=TASK,
            split=split,
            index=i,
            seed=seed,
            tag=tag,
            model=int(env.model_id),
            actor=agent.identity,
            script=tag == TEACHER,
            for_training=takeover,
            kind=kind,
            goal_idx=goal_id,
            nn=int(nearest),
            goal=harray(goal),
            first=scene["image"],
            commands=t,
            blocks=len(blocks),
            native=native,
            held=held,
            triggered=event is not None,
            effective=effective,
            event=event,
            reacquired=reacquired,
            recovered=recovered,
            recovered_held=bool(recovered and held),
            takeover_data=teach,
            correction=bool(teach.get("teacher_ok", False)),
            duration=round(time.monotonic() - start, 2),
            trace=sha(dst),
            code=sha(__file__),
        )
        write(out, record)
        print(
            "DISTURB",
            tag,
            split,
            kind,
            i,
            t,
            int(native),
            int(event is not None),
            int(effective),
            int(recovered),
            int(held),
            "expert",
            int(record["correction"]),
            teach.get("expert_steps", "-"),
            teach.get("reason", ""),
            round(time.monotonic() - start, 1),
            flush=True,
        )
        return record
    finally:
        env.close_env(clear_cache=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=list(SPLITS))
    p.add_argument("tag")
    p.add_argument("--kind", nargs="+", choices=["clean"] + KINDS, default=KINDS)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int)
    p.add_argument("--limit", type=int, default=12)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--plan", action="store_true")
    p.add_argument("--teacher", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    count = dict(test=N, train=24, train2=24, dev=8, dropcheck=4)[a.split]
    if a.split != "dropcheck":
        design()
    else:
        validate()
    scenes = plans(a.split, count)
    if a.plan:
        return
    agent = Agent(a.tag if a.tag != TEACHER else BASE, 3072)
    if a.tag == TEACHER:
        agent.identity = sha(ROOT / "p2/ik.py")
    if a.split in ("train", "train2"):
        assert a.teacher
    if a.split == "train":
        assert a.tag == BASE and a.limit == 12 and a.stride == 1
    for kind in a.kind:
        for scene in scenes[a.start : a.stop : a.stride]:
            if a.teacher and len([r for r in meta(a.split, a.tag, kind) if r["correction"]]) >= a.limit:
                break
            attempt(agent, a.tag, a.split, kind, scene, a.teacher)
            gc.collect()


if __name__ == "__main__":
    main()
