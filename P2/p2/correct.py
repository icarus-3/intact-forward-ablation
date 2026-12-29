"""Expert intervention from the live state. No reset, no moving the object or copying a saved recovery."""

import numpy as np
import ik
from rt_adapter import qpos
from rt_expert import measure
from collect import record


def line(a, b, steps, pause=0):
    y = np.linspace(a, b, steps + 1, dtype=np.float32)[1:]
    return [*y] + [b] * pause


def retract(old):
    arms = []
    for i, hand in enumerate("lr"):
        q = old[7 * i : 7 * i + 6].astype(float)
        p, r = ik.fk(q, hand)
        z = np.clip(0.855 - p[2], 0, 0.096)
        if z < 0.004:
            arms.append(q)
            continue
        try:
            x = ik.solve(hand, p + np.array([0, 0, z]), r, q)
        except ik.Unable:
            x = ik.solve(hand, p + np.array([0, 0, z * 0.63]), r, q)
        if np.max(abs(x - q)) > 1.5:
            raise ik.Unable("large retreat")
        arms.append(x)
    return ik.action(arms, 1.0)


def correction(env, kind, history):
    n0 = env.take_action_cnt
    assert n0 % 5 == 0 and n0 > 0 and not env.eval_success
    evidence = [record(env)]
    labels = []

    def play(seq):
        for a in seq:
            if env.eval_success or env.take_action_cnt >= env.step_lim:
                break
            q = np.asarray(a, dtype="f4")
            if not np.isfinite(q).all() or np.max(abs(q)) > 4.21:
                raise ik.Unable("command bound")
            env.take_action(q)
            labels.append(q)
            evidence.append(record(env))

    status = ""
    try:
        # Release and retreat before re-estimating the current grasp points.
        old = qpos(env)
        if kind != "move":
            opened = old.copy()
            opened[[6, 13]] = 1
            if min(old[[6, 13]]) < 0.995:
                play(line(old, opened, 10, 2))
            old = qpos(env)
            target = retract(old)
            n = max(9, int(np.ceil(max(abs(target - old)) / 0.052)))
            play(line(old, target, n, 2))
        phase = len(labels)
        state = measure(env)
        full, segments = ik.commands(state[:7].astype(float), env.model_id)
        pre = full[segments["pre"] - 1]
        old = qpos(env)
        n = int(np.clip(np.ceil(max(abs(pre - old)) / 0.065), 7, 52))
        play(line(old, pre, n, 2))
        close_start = len(labels) + segments["close"] - segments["pre"]
        play(full[segments["pre"] :])
        if env.eval_success:
            if len(labels) <= 35:
                status = "too short"
            elif len(labels) < close_start + 8:
                status = "no second close"
        else:
            status = "native failure"
    except ik.Unable as e:
        status = "unreachable " + str(e)
    if env.take_action_cnt >= env.step_lim and not env.eval_success:
        status = "limit"
    states, actual, cmd, contacts, frames = map(list, zip(*evidence))
    states, actual, cmd, frames = map(np.asarray, [states, actual, cmd, frames])
    u = np.array(labels, dtype=np.float32).reshape(-1, 14)
    dual = all(any(f.startswith(hand) for f in contacts[-1]) for hand in ("fl_", "fr_"))
    if not status and not dual:
        status = "one sided"
    assert env.take_action_cnt == n0 + len(u)
    assert bool(states[-1, 11]) == bool(env.eval_success)
    assert all(np.isfinite(x).all() for x in [states, actual, u, cmd])
    if len(u) > 1 and np.max(abs(cmd[1:-1] - u[:-1])) > 0.0002:
        status = "command tracking"
    out = dict(
        teacher_native=bool(env.eval_success),
        teacher_ok=not status,
        teacher_dual=dual,
        takeover=n0,
        expert_steps=len(u),
        reason=status,
    )
    if not status:
        out.update(replanned_at=phase, close_start=close_start)
    return out, dict(
        expert_u=u,
        expert_history=history,
        expert_x=states,
        expert_actual=actual,
        expert_cmd=cmd,
        expert_frames=frames,
    )
