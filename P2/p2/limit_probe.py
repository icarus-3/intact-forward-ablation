"""Post-hoc sensitivity check. Widen only the ACT output clamps to cover *training* corrections.
Never used for model selection or for primary scores. No environmental information enters the policy.
"""

import argparse, gc
import numpy as np
import torch
from common import OUT, TASK, data_path, aliases, read, write, sha, harray
from rt_adapter import make, rgb, qpos
from rt_expert import measure, write_npz
from rt_data import get_example, resize
from rt_roll import recompute
from verify_grasp import hold, sides
from recovery import MIX, folder
from disturb import eligible, intervene
from evaluate import Agent
from lock import immutable
from rec_audit import event_valid

DEST = OUT / "recovery/limit_probe"


def limits():
    ds = data_path("corrected")
    desc = read(ds / "data.json")
    fit = read(aliases(MIX) / "3072/fit.json")
    assert desc["data_sha256"] == sha(ds / "train.npz") == fit["data_sha256"]
    with np.load(ds / "train.npz") as z:
        lo, hi = z["low"], z["high"]
        np.testing.assert_array_equal(fit["scale"]["low"], lo)
        np.testing.assert_array_equal(fit["scale"]["high"], hi)
        all_u = z["commands"][:, 5]
        lows, highs = np.minimum(lo, all_u.min(0)), np.maximum(hi, all_u.max(0))
        assert np.all((lows <= all_u) & (highs >= all_u))
        assert (lows[[6, 13]] == 0).all() and (highs[[6, 13]] == 1).all()
    spec = dict(
        model=MIX,
        seed=3072,
        weight=fit["weights"],
        data=fit["data_sha256"],
        old=[lo.tolist(), hi.tolist()],
        expanded=[lows.tolist(), highs.tolist()],
        scene_list=sha(OUT / "recovery/scenes_test.json"),
        code=sha(__file__),
        method="Secondary analysis only. Identical ACT and observations. Expand the affected arm output clamps to the union of original and successful correction labels. Re-run every episode that touches a changed clamp, reuse all others by exact invariance.",
    )
    immutable(DEST / "protocol.json", spec)
    return spec


def changed(u, old, expanded):
    a, b = np.array(old, dtype="f4")
    x, y = np.array(expanded, dtype="f4")
    assert np.all((u >= a) & (u <= b))
    ix = np.nonzero((((u <= a) & (x < a)) | ((u >= b) & (y > b))).any(axis=1))[0]
    return int(ix[0]) + 1 if len(ix) else 0


def simulate(agent, scene, kind, old, actions, first_diff, out):
    env = make(TASK, scene["seed"], False)
    try:
        i = scene["index"]
        agent.reset(i)
        first = rgb(env)
        assert harray(first) == old["first"] == scene["image"]
        b, _, _ = get_example(agent.bank, first)
        goal = agent.bank["goals"][b]
        assert harray(goal) == old["goal"]
        past = np.tile(qpos(env), (5, 1))
        states = [measure(env)]
        ground = float(states[0][2])
        c = [qpos(env)]
        contact = [sides(env)]
        obs, issued, blocks, hist = [], [], [], []
        extras = {}
        event = None
        while env.take_action_cnt < 400 and not env.eval_success:
            obs.append(resize(rgb(env)))
            hist.append(past)
            u = agent.predict(obs[-1], goal, past)
            blocks.append(u)
            for a in u:
                env.take_action(a)
                issued.append(a)
                t = len(issued)
                if event is None and eligible(env, kind, ground, t):
                    event, series = intervene(env, kind, scene["seed"], ground)
                    assert event_valid(kind, event, series) == event["effective"]
                    extras["event_series"] = series
                states.append(measure(env))
                c.append(qpos(env))
                contact.append(sides(env))
                if env.eval_success:
                    break
            past = u
        assert env.take_action_cnt == len(issued) and len(issued) >= first_diff
        np.testing.assert_array_equal(np.asarray(issued)[: first_diff - 1], actions[: first_diff - 1])
        agent.reset(i)
        for x, h, u in zip(obs, hist, blocks, strict=True):
            np.testing.assert_array_equal(agent.predict(x, goal, h), u)
        success = bool(env.eval_success)
        kept = False
        if success:
            m, extras["tail"] = hold(env, ground)
            kept = m["held"]
        issued = np.asarray(issued)
        c = np.asarray(c)
        states = np.asarray(states)
        ok = recompute(TASK, -1, states, c)
        np.testing.assert_array_equal(ok, states[:, 11].astype(bool))
        assert not ok[:-1].any() and bool(ok[-1]) == success
        valid = bool(event and event["effective"] and not event["during_success"])
        strict = False
        if valid:
            start = 5 * ((event["at"] + 4) // 5)
            hands = issued[start:, [6, 13]]
            opened = np.flatnonzero((hands > 0.65).all(1))
            again = bool(len(opened) and np.any((hands[opened[0] + 1 :] < 0.2).all(1)))
            dual = (
                (np.min(contact, axis=1) > 0)
                & (np.max(c[:, [6, 13]], axis=1) < 0.2)
                & (states[:, 2] - ground >= 0.02)
            )
            strict = bool(kept and np.any(dual[start + 1 :]) and (kind != "slip" or again))
        write_npz(
            out,
            views=obs,
            actions=issued,
            blocks=blocks,
            history=hist,
            states=states,
            commands=c,
            contacts=contact,
            **extras,
        )
        delta = bool(len(issued) != len(actions) or not np.array_equal(issued, actions))
        return dict(
            diverged=delta,
            native=success,
            held=kept,
            triggered=bool(event),
            effective=valid,
            strict=strict,
            event=event,
            trace=sha(out),
            commands=len(issued),
        )
    finally:
        env.close_env(clear_cache=False)


def run(kind, spec):
    keeper = None
    review = read(OUT / f"recovery/audit/{MIX}/{kind}.json")
    assert review["actor"] == spec["weight"]
    scenes = read(OUT / "recovery/scenes_test.json")["accepted"]
    for scene, r in zip(scenes, review["rows"], strict=True):
        i = scene["index"]
        src = folder("test", MIX, kind) / f"{i:03d}.json"
        out = DEST / kind / src.name
        q = read(src)
        assert (
            q["trace"] == r["trace"] == sha(src.with_suffix(".npz"))
            and q["seed"] == scene["seed"]
            and q["actor"] == spec["weight"]
        )
        if out.exists():
            prior = read(out)
            assert prior["original"] == q["trace"]
            if prior["touched"]:
                assert prior["trace"] == sha(out.with_suffix(".npz"))
            continue
        with np.load(src.with_suffix(".npz")) as z:
            a = z["actions"]
        first = changed(a, spec["old"], spec["expanded"])
        summary = {k: r[k] for k in ["native", "held", "strict", "triggered", "effective", "commands"]}
        if first:
            if keeper is None:
                keeper = Agent(MIX, 3072)
                with torch.no_grad():
                    keeper.net.low.copy_(torch.tensor(spec["expanded"][0]))
                    keeper.net.high.copy_(torch.tensor(spec["expanded"][1]))
            result = simulate(keeper, scene, kind, q, a, first, out.with_suffix(".npz"))
            gc.collect()
        else:
            result = dict(**summary, diverged=False, trace=q["trace"])
        write(
            out,
            dict(
                index=i,
                kind=kind,
                seed=scene["seed"],
                original=q["trace"],
                original_scores=summary,
                touched=bool(first),
                first_touch=first,
                **result,
            ),
        )
        print(
            "ENVELOPE",
            kind,
            i,
            first,
            result["diverged"],
            summary["held"],
            result["held"],
            result["strict"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["plan", "clean", "move", "bump", "slip"])
    a = p.parse_args()
    torch.set_num_threads(1)
    spec = limits()
    if a.kind != "plan":
        run(a.kind, spec)
