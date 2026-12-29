"""Isolate two gripper targets on fresh, autonomous simulated episodes. No test expert required."""

from pathlib import Path
import gc, argparse
import torch
import numpy as np
from common import TASK, read, write, sha, harray, data_path
from grip_schedule import IDX, T, N, SCHEDULE, START, CONDITIONS, check
from rt_adapter import make, rgb, qpos
from rt_data import get_example, resize
from rt_roll import outcomes
from rt_expert import measure, arm_state, write_npz
from verify_grasp import hold, sides
from evaluate import Agent


def lock():
    from lock import immutable

    check()
    f = SCHEDULE / "resets.json"
    if f.exists():
        return
    accepted = []
    rejected = []
    for s in range(START, START + 64):
        try:
            env = make(TASK, s, False)
        except Exception as e:
            if type(e).__name__ != "UnStableError":
                raise
            rejected.append(s)
            continue
        try:
            assert env.step_lim == T
            accepted.append(dict(seed=s, rgb=harray(rgb(env)), state=harray(measure(env))))
            print("STABLE", s, len(accepted), flush=True)
        finally:
            env.close_env(clear_cache=False)
            del env
            gc.collect()
        if len(accepted) == N:
            break
    assert len(accepted) == N
    immutable(f, dict(plan=sha(SCHEDULE / "plan.json"), accepted=accepted, rejected=rejected))


def predict(actor, mode, obs, prev, goal, cal, t, j):
    # Only the retrieved goal, live observation, issued history and an internal counter are used.
    if actor is None:
        assert mode == "mean_timed"
        proposed = cal[str(j)][t : t + 5].copy()
    else:
        proposed = actor.predict(obs, goal, prev)
    block = proposed.copy()
    if mode.endswith("_timed"):
        block[:, IDX] = cal["timing"][t : t + 5]
    return proposed, block


def episode(r, mode, actor, bank, cal, audit):
    seed = r["seed"]
    file = SCHEDULE / mode / f"{seed}.npz"
    file.parent.mkdir(exist_ok=True, parents=True)
    stamp = file.with_suffix(".json")
    assert not audit or stamp.exists()
    identity = actor.identity if actor else None
    if stamp.exists():
        meta = read(stamp)
        assert (
            meta["trace"] == sha(file)
            and meta["actor"] == identity
            and meta["lock"] == sha(SCHEDULE / "resets.json")
        )
        if not audit:
            return
        with np.load(file) as z:
            ref = dict(z)
    env = make(TASK, seed, False)
    try:
        raw = rgb(env)
        assert env.step_lim == T and harray(raw) == r["rgb"] and harray(measure(env)) == r["state"]
        j, nn, _ = get_example(bank, raw)
        goal = bank["goals"][j]
        prev = np.tile(qpos(env), (5, 1))
        if actor:
            actor.reset(0)
        u = []
        a = []
        hist = []
        images = []
        states = [measure(env)]
        cmd = [qpos(env)]
        real = [arm_state(env)]
        touch = [sides(env)]
        for t in range(0, T, 5):
            view = resize(raw if t == 0 else rgb(env))
            p, block = predict(actor, mode, view, prev, goal, cal, t, j)
            assert block.shape == (5, 14) and np.isfinite(block).all()
            hist.append(prev)
            images.append(view)
            a.append(p)
            for target in block:
                env.take_action(target)
                u.append(target.copy())
                states.append(measure(env))
                cmd.append(qpos(env))
                real.append(arm_state(env))
                touch.append(sides(env))
                if env.eval_success:
                    break
            prev = block
            if env.eval_success:
                break
        assert env.take_action_cnt == len(u) and (env.eval_success or len(u) == T)
        score = outcomes(TASK, -1, np.asarray(states), np.asarray(cmd))
        assert score["success"] == bool(env.eval_success)
        durable, tail = (
            hold(env, float(states[0][2])) if env.eval_success else (dict(held=False), np.empty((0, 14)))
        )
        rec = dict(
            seed=seed,
            model=int(env.model_id),
            arm=mode,
            actor=identity,
            goal=harray(goal),
            nearest=nn,
            prototype=j,
            steps=len(u),
            hold=durable,
            predictor_calls=0,
            lock=sha(SCHEDULE / "resets.json"),
            **score,
        )
        vals = dict(
            first=raw,
            views=images,
            prev=hist,
            proposed=a,
            actions=u,
            states=states,
            commands=cmd,
            actual=real,
            touch=touch,
            tail=tail,
        )
        if audit:
            assert rec == {k: v for k, v in meta.items() if k != "trace"}
            assert vals.keys() == ref.keys()
            for key, x in vals.items():
                np.testing.assert_array_equal(ref[key], np.asarray(x), err_msg=key)
        else:
            write_npz(file, **vals)
            write(stamp, dict(trace=sha(file), **rec))
        print(
            "VERIFIED" if audit else "TIMING",
            mode,
            seed,
            int(score["grip"]),
            int(score["success"]),
            int(durable["held"]),
            len(u),
            flush=True,
        )
        return dict(seed=seed, record=sha(stamp), trace=sha(file))
    finally:
        env.close_env(clear_cache=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=CONDITIONS)
    p.add_argument("--part", type=int, choices=range(4))
    p.add_argument("--audit", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    assert not torch.cuda.is_available()
    if a.arm is None:
        lock()
        return
    assert a.part is not None
    plan = check()["spec"]
    resets = read(SCHEDULE / "resets.json")
    assert resets["plan"] == sha(SCHEDULE / "plan.json")
    goals = data_path("ik_s5") / "goals.npz"
    assert sha(goals) == plan["bank"]
    with np.load(goals) as z:
        bank = dict(z)
    with np.load(SCHEDULE / "timing.npz") as z:
        cal = dict(z)
    key = a.arm.split("_")[0]
    actor = Agent("ik_s5_" + key, 3072) if key != "mean" else None
    if actor:
        assert actor.identity == plan["models"][key]
    proof = []
    for r in resets["accepted"][a.part * 4 : a.part * 4 + 4]:
        result = episode(r, a.arm, actor, bank, cal, a.audit)
        proof.append(result)
        gc.collect()
    if a.audit:
        from lock import immutable

        immutable(
            SCHEDULE / a.arm / f"audit_{a.part}.json",
            dict(code=sha(Path(__file__)), plan=sha(SCHEDULE / "plan.json"), reports=proof),
        )


if __name__ == "__main__":
    main()
