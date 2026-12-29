"""Exploratory autonomous second attempt on fresh, fixed starts. Never reset the physical scene.
Only the simulator runner sees events. The controller has no access to environment state or success.
"""

import argparse, gc
import torch, numpy as np
from common import TASK, OUT, ROOT, S1, read, write, sha, harray, aliases
from evaluate import Agent
from retry_filter import closed, visual, score, STATS, LOC
from gate import validate
from lock import immutable
from recovery import BASE
from rt_adapter import make, qpos, rgb
from rt_expert import measure, arm_state, write_npz
from rt_data import resize, get_example
from rt_roll import recompute
from disturb import eligible, intervene
from verify_grasp import hold, sides

SIZE = 16
ARMS = ("unchanged", "visual", "timer")
KINDS = ("clean", "slip")
DELAY = 6
FIRST = 550000


def design():
    p = dict(
        arms=ARMS,
        kinds=KINDS,
        actor=validate()["tag"],
        weights=sha(aliases(BASE) / "3072/weights.pt"),
        code={
            s: sha(ROOT / "p2" / s)
            for s in ["retry.py", "retry_filter.py", "retry_collect.py", "disturb.py", "verify_grasp.py"]
        },
        seed=FIRST,
        count=SIZE,
        training_seed=3072,
        perturbation=sha(OUT / "recovery/plan.json"),
        future_predictions=False,
        hypotheses="Exploratory modular retry after ordinary closed-loop ACT. Disjoint test scenes; report all attempts. Not part of the original three trained conditions.",
        commands="All variants have 400 primitive commands and 5-command sensory refresh. Recovery is one explicit 80-command open, withdraw, home sequence and ordinary ACT resumes with the same goal. No scene reset. No pose feedback.",
        control="Base ACT unchanged. Visual detector based solely on current RGB after a block with both jaws commanded closed. Timer comparator counts six such blocks without checking the image. Both see the same nominal stopping rule.",
        criterion="Effective physical drop, fresh observation, both jaws re-opened then closed by the policy, bilateral contact above 20 mm after the new close, native success plus stable bilateral contact after 0.5 s.",
    )
    import json

    immutable(LOC / "protocol.json", json.loads(json.dumps(p)))
    return p


def scenes():
    path = LOC / "scenes.json"
    if path.exists():
        v = read(path)
        assert len(v["accepted"]) == SIZE and v["first"] == FIRST
        return v["accepted"]
    out = []
    rejected = []
    for seed in range(FIRST, FIRST + 100):
        try:
            env = make(TASK, seed, False)
        except Exception as e:
            if type(e).__name__ != "UnStableError":
                raise
            rejected.append(seed)
            continue
        try:
            out.append(
                dict(
                    index=len(out),
                    seed=seed,
                    image=harray(rgb(env)),
                    x=harray(measure(env)),
                    model=int(env.model_id),
                )
            )
        finally:
            env.close_env(clear_cache=False)
        if len(out) == SIZE:
            break
        gc.collect()
    assert len(out) == SIZE
    write(path, dict(first=FIRST, accepted=out, rejected=rejected, policy_calls=0))
    return out


def home_sequence(u, home):
    # Interpolate inside the convex range of commands already available to the actor.
    open_pose = u.copy()
    open_pose[[6, 13]] = 1.0

    def curve(a, b, n):
        t = np.linspace(1 / n, 1, n)
        s = t**3 * (10.0 - 15.0 * t + 6.0 * t**2)
        return ((1 - s[:, None]) * a + s[:, None] * b).astype(np.float32)

    path = np.concatenate((curve(u, open_pose, 10), curve(open_pose, home, 60), np.tile(home, (10, 1))))
    assert path.shape == (80, 14) and np.isfinite(path).all()
    return path.reshape(16, 5, 14)


class Controller:
    def __init__(self, arm):
        assert arm in ARMS
        self.arm = arm
        self.actor = Agent(BASE, 3072)
        with np.load(S1 / "train.npz") as z:
            self.home = z["home"]
        self.model = read(STATS) if arm == "visual" else None
        if self.model:
            assert self.model["s1"] == sha(S1 / "train.npz") and self.model["code"] == sha(
                ROOT / "p2/retry_filter.py"
            )

    def reset(self, i):
        self.actor.reset(i)
        self.remaining = []
        self.used = False
        self.count = 0
        self.log = []

    def predict(self, image, goal, history):
        value = None
        self.count = self.count + 1 if closed(history) else 0
        trigger = False
        if self.count and not self.used:
            if self.arm == "visual":
                value = score(visual(image), self.model)
                trigger = value is not None and value > self.model["cut"]
            elif self.arm == "timer":
                trigger = self.count >= DELAY
            if trigger:
                self.used = True
                self.remaining = list(home_sequence(history[-1], self.home))
        mode = "withdraw" if self.remaining else "regrasp" if self.used else "policy"
        self.log.append(dict(mode=mode, trigger=trigger, value=value, closed_blocks=self.count))
        if self.remaining:
            return self.remaining.pop(0).copy()
        return self.actor.predict(image, goal, history)


def strict_test(q, a, c, states, contacts, ground):
    if not q["effective"]:
        return dict(strict=False, fresh=None, opening=None, closing=None, dual=None)
    edge = 5 * ((q["event"]["at"] + 4) // 5)
    r = dict(fresh=edge if len(a) > edge else None, opening=None, closing=None, dual=None, strict=False)
    jaws = a[:, [6, 13]]
    opening = np.flatnonzero((jaws[edge:] > 0.65).all(1))
    if not len(opening):
        return r
    x = r["opening"] = int(opening[0]) + edge + 1
    close = np.flatnonzero((jaws[x:] < 0.20).all(1))
    if not len(close):
        return r
    y = r["closing"] = int(close[0]) + x + 1
    dual = np.flatnonzero(
        (contacts[y:] > 0).all(1) & (c[y:][:, [6, 13]] < 0.2).all(1) & (states[y:, 2] - ground >= 0.02)
    )
    if not len(dual):
        return r
    r["dual"] = int(dual[0]) + y
    r["strict"] = bool(q["held"] and q["native"])
    return r


def run(policy, kind, s, mode):
    i = s["index"]
    src = LOC / mode / policy.arm / kind / f"{i:03d}.json"
    identity = sha(STATS) if policy.model else None
    if src.exists():
        old = read(src)
        assert (
            old["seed"] == s["seed"]
            and old["trace"] == sha(src.with_suffix(".npz"))
            and old["detector"] == identity
            and old["policy"] == policy.actor.identity
            and old["design"] == sha(LOC / "protocol.json")
        )
        return
    env = make(TASK, s["seed"], False)
    policy.reset(i)
    try:
        first = rgb(env)
        assert harray(first) == s["image"] and harray(measure(env)) == s["x"] and env.step_lim == 400
        gi, _, _ = get_example(policy.actor.bank, first)
        goal = policy.actor.bank["goals"][gi]
        states = [measure(env)]
        c = [qpos(env)]
        actual = [arm_state(env)]
        touches = [sides(env)]
        history = np.tile(c[0], (5, 1))
        np.testing.assert_array_equal(c[0], policy.home)
        ground = float(states[0][2])
        event = None
        extras = {}
        obs, priors, outputs, actions = [], [], [], []
        while env.take_action_cnt < 400 and not env.eval_success:
            obs.append(resize(rgb(env)))
            priors.append(history)
            block = policy.predict(obs[-1], goal, history)
            outputs.append(block)
            for u in block:
                env.take_action(u)
                actions.append(u)
                if event is None and eligible(env, kind, ground, len(actions)):
                    extras["before"] = resize(rgb(env))
                    event, extras["event_series"] = intervene(env, kind, s["seed"], ground)
                    extras["after"] = resize(rgb(env))
                states.append(measure(env))
                c.append(qpos(env))
                actual.append(arm_state(env))
                touches.append(sides(env))
                if env.eval_success:
                    break
            history = block
        hit = bool(env.eval_success)
        retained = False
        if hit:
            metrics, extras["hold"] = hold(env, ground)
            retained = metrics["held"]
        extras["end"] = resize(rgb(env))
        assert len(actions) == env.take_action_cnt and (hit or len(actions) == 400)
        states, c, actions, touches = map(np.asarray, (states, c, actions, touches))
        np.testing.assert_array_equal(actions, np.array(outputs).reshape(-1, 14)[: len(actions)])
        np.testing.assert_array_equal(priors[1:], outputs[:-1])
        ok = recompute(TASK, -1, states, c)
        np.testing.assert_array_equal(ok, states[:, 11].astype(bool))
        assert not np.any(ok[:-1]) and bool(ok[-1]) == hit
        log = policy.log
        policy.reset(i)
        for x, h, u in zip(obs, priors, outputs, strict=True):
            np.testing.assert_array_equal(u, policy.predict(x, goal, h))
        assert log == policy.log
        calls = [j * 5 for j, action in enumerate(log) if action["trigger"]]
        assert len(calls) <= 1
        effective = bool(event and event["effective"] and not event["during_success"])
        file = src.with_suffix(".npz")
        write_npz(
            file,
            first=first,
            views=obs,
            history=priors,
            blocks=outputs,
            actions=actions,
            states=states,
            commands=c,
            actual=actual,
            contacts=touches,
            **extras,
        )
        res = dict(
            seed=s["seed"],
            index=i,
            model=s["model"],
            kind=kind,
            arm=policy.arm,
            split=mode,
            design=sha(LOC / "protocol.json"),
            policy=policy.actor.identity,
            detector=identity,
            trace=sha(file),
            first=s["image"],
            goal=harray(goal),
            goal_idx=int(gi),
            commands=len(actions),
            blocks=len(outputs),
            native=hit,
            held=retained,
            event=event,
            triggered=bool(event),
            effective=effective,
            retry=calls[0] if calls else None,
            log=log,
            history_verified=True,
            actor_verified=True,
        )
        res.update(strict_test(res, actions, c, states, touches, ground))
        write(src, res)
        print(
            "RETRY",
            mode,
            policy.arm,
            kind,
            i,
            res["commands"],
            int(hit),
            int(retained),
            int(effective),
            res["retry"],
            int(res["strict"]),
            flush=True,
        )
    finally:
        env.close_env(clear_cache=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["plan", "trial", "test"])
    p.add_argument("arm", choices=ARMS, nargs="?", default="unchanged")
    p.add_argument("kind", choices=KINDS, nargs="?", default="slip")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=SIZE)
    a = p.parse_args()
    torch.set_num_threads(1)
    design()
    if a.mode == "plan":
        print("Planned", len(scenes()))
    else:
        if a.mode == "trial":
            allowed = [int(f.name) for f in sorted((LOC / "train").glob("[0-9]*"))]
            data = [q for q in read(OUT / "recovery/scenes_train.json")["accepted"] if q["seed"] in allowed]
        else:
            data = scenes()
        actor = Controller(a.arm)
        for case in data[a.start : a.stop]:
            run(actor, a.kind, case, a.mode)
            gc.collect()
