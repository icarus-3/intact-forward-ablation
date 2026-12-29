"""Re-render selected logged control sequences at native camera resolution and verify them."""

import argparse
import numpy as np
import disturb
from common import TASK, ROOT, OUT, aliases, read, sha, write
from rt_adapter import make, rgb, qpos
from rt_expert import measure, write_npz
from rt_data import resize
from recovery import folder
from verify_grasp import freeze_step, sides
from gate import original


def film(a):
    tag, kind, i = a.tag, a.kind, a.index
    source = original(tag) if tag in ("P", "B", "D") else aliases(tag) / "3072"
    if a.split == "official":
        path = source / "runs/test" / f"{i:03d}.json"
    elif a.split == "retry":
        path = OUT / "retry/test" / tag / kind / f"{i:03d}.json"
    else:
        path = folder(a.split, tag, kind) / f"{i:03d}.json"
    q = read(path)
    source = path.with_suffix(".npz")
    assert q["trace"] == sha(source) and i == q["index"]
    name = f"{a.split}_{tag}_{kind}_{i:03d}"
    dest = OUT / "witness" / f"{name}.npz"
    if dest.exists():
        assert read(dest.with_suffix(".json"))["sha256"] == sha(dest)
        return
    env = make(TASK, q["seed"], False)
    frames = []
    stamps = []
    values = []

    def snap(code, sequence):
        pic = rgb(env)
        frames.append(pic)
        stamps.append((env.take_action_cnt, code, sequence))
        values.append(np.r_[measure(env), sides(env), qpos(env)])

    def phase(t):
        if a.split != "retry":
            return 0
        return {"policy": 0, "withdraw": 4, "regrasp": 5}[q["log"][(t - 1) // 5]["mode"]]

    def disturbance():
        j = 0

        def watch(subject, u):
            nonlocal j
            freeze_step(subject, u)
            j += 1
            if j % 5 == 0:
                snap(1, j)

        raw = disturb.freeze_step
        try:
            disturb.freeze_step = watch
            return disturb.intervene(env, kind, q["seed"], values[0][2])
        finally:
            disturb.freeze_step = raw

    try:
        with np.load(source) as d:
            snap(0, 0)
            np.testing.assert_array_equal(frames[-1], d["first"])
            states = d["states"]
            views = d["views"]
            cmds = d["commands"]
            actions = d["actions"]
            event = q.get("event")
            for t, u in enumerate(actions, 1):
                if (t - 1) % 5 == 0:
                    np.testing.assert_array_equal(views[(t - 1) // 5], resize(frames[-1]))
                env.take_action(u)
                if event and t == event["at"]:
                    snap(phase(t), t)
                    np.testing.assert_array_equal(d["before"], resize(frames[-1]))
                    e, table = disturbance()
                    np.testing.assert_array_equal(table, d["event_series"])
                    assert e == event
                    snap(1, len(table) - 1)
                    np.testing.assert_array_equal(d["after"], resize(frames[-1]))
                else:
                    snap(phase(t), t)
                np.testing.assert_array_equal(states[t], measure(env))
                np.testing.assert_array_equal(cmds[t], qpos(env))
            if a.split == "official":
                np.testing.assert_array_equal(frames[-1], d["final"])
            if a.split == "train":
                assert q["correction"] and q["takeover_data"]["takeover"] == len(actions)
                teacher_obs = d["expert_frames"]
                teacher_state = d["expert_x"]
                for t, u in enumerate(d["expert_u"], 1):
                    np.testing.assert_array_equal(resize(frames[-1]), teacher_obs[t - 1])
                    env.take_action(u)
                    np.testing.assert_array_equal(measure(env), teacher_state[t])
                    snap(2, t)
            success = bool(env.eval_success)
            strict = False
            if success:
                if a.split == "official":
                    hdir = OUT / "hold" / tag / "3072"
                    hold_ref = read(hdir / f"{i:03d}.json")
                    assert hold_ref["trace"] == q["trace"]
                    with np.load(hdir / f"{i:03d}.npz") as evidence:
                        ref = evidence["tail"]
                    strict = hold_ref["held"]
                else:
                    ref = d["teacher_hold"] if a.split == "train" else d["hold"]
                    strict = q["takeover_data"]["teacher_held"] if a.split == "train" else q["held"]
                fixed = qpos(env)
                for j in range(1, 126):
                    freeze_step(env, fixed)
                    np.testing.assert_array_equal(ref[j], np.r_[measure(env), sides(env)])
                    if j % 5 == 0:
                        snap(3, j)
            if a.split != "official":
                np.testing.assert_array_equal(resize(frames[-1]), d["end"])
            write_npz(dest, frames=np.asarray(frames), index=stamps, values=values)
            report = dict(
                name=name,
                tag=tag,
                split=a.split,
                kind=kind,
                index=i,
                seed=q["seed"],
                native=success,
                held=strict,
                commands=env.take_action_cnt,
                issued_by_policy=len(actions),
                expert=a.split == "train",
                frames=len(frames),
                event=event,
                source=source.relative_to(ROOT).as_posix(),
                trace=q["trace"],
                sha256=sha(dest),
                codes=["policy", "intervention", "expert", "hold"]
                + (["withdraw", "regrasp"] if a.split == "retry" else []),
            )
            write(dest.with_suffix(".json"), report)
            print("WITNESS", name, success, strict, len(frames))
    finally:
        env.close_env(clear_cache=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["official", "test", "train", "retry"])
    p.add_argument("tag")
    p.add_argument("kind", choices=["clean", "move", "bump", "slip"])
    p.add_argument("index", type=int)
    film(p.parse_args())
