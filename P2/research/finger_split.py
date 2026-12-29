"""Short post-hoc simulator diagnostic. Assisted branches are never autonomous benchmark data."""

import argparse, gc
from pathlib import Path
import numpy as np
from common import ROOT, TASK, read, sha, harray, write, aliases
from probe_plan import OUTP, check

HORIZON = 120
CHOICES = [
    "teacher",
    "B_free",
    "D_free",
    "B_expert_fingers",
    "D_expert_fingers",
    "B_expert_arms",
    "D_expert_arms",
]
FINGERS = [6, 13]
ARMS = [j for j in range(14) if j not in FINGERS]


def document():
    original = check()
    return dict(
        exploratory=True,
        diagnostic="Re-run first eight held-out IK resets. Fixed 120-command budget. Log pure teacher replay, policy only, both expert grippers with the actor arm joints, or all expert arm joints with actor grippers. Expert actions frozen at final target after the end. The model sees only current RGB, fixed retrieved goal and five commands actually sent. No changes to the original test or reported benchmark. Native termination followed by same 125-tick check.",
        seeds=original["holdout"][:8],
        conditions=CHOICES,
        steps=HORIZON,
        training_seed=3072,
        source=sha(OUTP / "plan.json"),
        code=sha(Path(__file__)),
        hold=sha(ROOT / "p2/verify_grasp.py"),
        controller=sha(ROOT / "p2/evaluate.py"),
        agents={g: read(aliases("ik_s5_" + g) / "3072/fit.json")["export"]["actor_sha256"] for g in "BD"},
    )


def template(seq):
    assert len(seq) <= HORIZON
    return np.vstack([seq, np.tile(seq[-1], (HORIZON - len(seq), 1))])


def dims(c):
    return (
        list(range(14))
        if c == "teacher"
        else FINGERS
        if c.endswith("_fingers")
        else ARMS
        if c.endswith("_arms")
        else []
    )


def run(root, actor, c, s):
    from rt_adapter import make, rgb, qpos
    from rt_expert import measure, arm_state, write_npz
    from rt_data import resize, get_example
    from rt_roll import outcomes
    from verify_grasp import hold, sides

    out = root / c / f"{s}.npz"
    out.parent.mkdir(exist_ok=True, parents=True)
    src = OUTP / "ik" / f"{s}.npz"
    q = read(src.with_suffix(".json"))
    assert q["success"] and sha(src) == q["sha256"] and q["seed"] == s
    if out.with_suffix(".json").exists():
        r = read(out.with_suffix(".json"))
        assert r["trace"] == sha(out) and r["plan"] == sha(root / "plan.json")
        return
    with np.load(src) as z:
        start = z["first"]
        states_ref = z["states"]
        teacher = template(z["actions"])
    env = make(TASK, s, False)
    try:
        first = rgb(env)
        np.testing.assert_array_equal(first, start)
        np.testing.assert_array_equal(measure(env), states_ref[0])
        goal_hash = None
        agent = None
        if actor is not None:
            j, _, _ = get_example(actor.bank, first)
            goal = actor.bank["goals"][j]
            goal_hash = harray(goal)
            actor.reset(0)
            agent = actor.identity
        prev = np.tile(qpos(env), (5, 1))
        states = [measure(env)]
        real = [arm_state(env)]
        commanded = [qpos(env)]
        contacts = [sides(env)]
        policy = []
        actions = []
        views = []
        hist = []
        for i in range(0, HORIZON, 5):
            view = resize(first if i == 0 else rgb(env))
            proposed = actor.predict(view, goal, prev) if actor is not None else teacher[i : i + 5].copy()
            block = proposed.copy()
            forced = dims(c)
            block[:, forced] = teacher[i : i + 5, forced]
            views.append(view)
            policy.append(proposed.copy())
            hist.append(prev.copy())
            for u in block:
                env.take_action(u)
                actions.append(u.copy())
                states.append(measure(env))
                real.append(arm_state(env))
                commanded.append(qpos(env))
                contacts.append(sides(env))
                if env.eval_success:
                    break
            prev = block
            if env.eval_success:
                break
        assert len(actions) == env.take_action_cnt
        if c == "teacher":
            np.testing.assert_array_equal(states_ref, states)
        res = outcomes(TASK, -1, np.asarray(states), np.asarray(commanded))
        assert res["success"] == bool(env.eval_success)
        checks, tail = (
            hold(env, float(states[0][2])) if env.eval_success else (dict(held=False), np.empty((0, 14)))
        )
        write_npz(
            out,
            views=views,
            prev=hist,
            policy=policy,
            actions=actions,
            states=states,
            actual=real,
            commands=commanded,
            touch=contacts,
            tail=tail,
        )
        row = dict(
            seed=s,
            model=q["model"],
            condition=c,
            steps=len(actions),
            trace=sha(out),
            source=q["sha256"],
            plan=sha(root / "plan.json"),
            actor=agent,
            goal=goal_hash,
            predictor_calls=0,
            checked=checks,
            **res,
        )
        write(out.with_suffix(".json"), row)
        print(
            "SPLIT",
            s,
            c,
            int(res["grip"]),
            int(res["success"]),
            int(checks["held"]),
            len(actions),
            flush=True,
        )
    finally:
        env.close_env(clear_cache=False)


def main():
    from lock import immutable
    import torch

    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--condition", choices=CHOICES)
    p.add_argument("--part", type=int, choices=(0, 1))
    a = p.parse_args()
    plan = document()
    if a.condition is None:
        immutable(a.out / "plan.json", plan)
        print("LOCKED", sha(a.out / "plan.json"))
        return
    from evaluate import Agent

    assert read(a.out / "plan.json") == plan and not torch.cuda.is_available() and a.part is not None
    c = a.condition
    actor = None if c == "teacher" else Agent("ik_s5_" + c[0], 3072)
    for seed in plan["seeds"][a.part * 4 : a.part * 4 + 4]:
        run(a.out, actor, c, seed)
        gc.collect()


if __name__ == "__main__":
    main()
