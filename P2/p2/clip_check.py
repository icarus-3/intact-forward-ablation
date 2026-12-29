"""Replay only affected expert trajectories under the original actor output limits."""

import gc
import numpy as np
from common import OUT, TASK, S1, data_path, read, write, sha, harray
from disturb import eligible, intervene
from rt_adapter import make, rgb, qpos
from rt_expert import measure, write_npz
from verify_grasp import hold, sides


def run():
    dest = OUT / "recovery/clip"
    with np.load(S1 / "train.npz") as z:
        lo, hi = z["low"], z["high"]
    info = read(data_path("corrected") / "data.json")
    parent = read(OUT / "recovery/plan.json")["parent"]["tag"]
    lookup = {r["seed"]: r["index"] for r in read(OUT / "recovery/scenes_train.json")["accepted"]}
    changed = []
    for x in info["corrections"]:
        seed = x["scene"]
        kind = x["kind"]
        src = OUT / "recovery/train" / parent / kind / ("%03d.json" % lookup[seed])
        q = read(src)
        assert q["correction"] and x["source"] == q["trace"] == sha(src.with_suffix(".npz"))
        with np.load(src.with_suffix(".npz")) as d:
            orig = d["expert_u"]
            clipped = np.clip(orig, lo, hi)
            err = np.abs(orig - clipped)
            assert x["outside"] == np.count_nonzero(err > 1.0e-5)
            if err.max() <= 1.0e-5:
                continue
            env = make(TASK, seed, False)
            try:
                ground = measure(env)[2]
                np.testing.assert_array_equal(d["first"], rgb(env))
                event = None
                for t, command in enumerate(d["actions"], 1):
                    env.take_action(command)
                    if event is None and eligible(env, kind, ground, t):
                        event, series = intervene(env, kind, seed, ground)
                        np.testing.assert_array_equal(series, d["event_series"])
                    np.testing.assert_array_equal(measure(env), d["states"][t])
                assert event == q["event"] and env.take_action_cnt == q["commands"]
                np.testing.assert_array_equal(qpos(env), d["commands"][-1])
                states = [measure(env)]
                contact = [sides(env)]
                for command in clipped:
                    assert not env.eval_success
                    env.take_action(command)
                    states.append(measure(env))
                    contact.append(sides(env))
                    if env.eval_success:
                        break
                held = False
                tail = np.empty((0, 14))
                if env.eval_success:
                    metrics, tail = hold(env, ground)
                    held = metrics["held"]
                f = dest / f"{seed}_{kind}.npz"
                write_npz(
                    f, states=np.asarray(states), contact=np.asarray(contact), limited=clipped, tail=tail
                )
                r = dict(
                    seed=seed,
                    kind=kind,
                    source=q["trace"],
                    evidence=sha(f),
                    label_digest=harray(orig),
                    n=len(orig),
                    changed_commands=int((err > 1.0e-5).any(axis=1).sum()),
                    changed_scalars=x["outside"],
                    max_abs=float(err.max()),
                    before_held=x["strict"],
                    native=bool(env.eval_success),
                    held=bool(held),
                    sent=len(states) - 1,
                )
                changed.append(r)
                print("CLIP", kind, seed, r["changed_scalars"], r["native"], r["held"], flush=True)
            finally:
                env.close_env(clear_cache=False)
                gc.collect()
    assert sum(x["changed_scalars"] for x in changed) == info["commands_outside"]
    write(
        dest / "summary.json",
        dict(
            trajectories=len(info["corrections"]),
            labels=info["teacher_commands"],
            valid_before=sum(x["strict"] for x in info["corrections"]),
            affected=changed,
            code=sha(__file__),
        ),
    )


if __name__ == "__main__":
    run()
