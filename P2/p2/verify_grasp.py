"""Secondary diagnostic after native termination. No feedback or new decisions enter the score."""

import argparse, gc
import numpy as np
from common import TASK, OUT, aliases, read, write, sha
from gate import original
from rt_adapter import make, qpos
from rt_expert import measure, arm_state, write_npz
from collect import fingers


def sides(env):
    f = fingers(env)
    return [sum(x.startswith(s) for x in f) for s in ("fl_", "fr_")]


def freeze_step(env, h):
    for j, tag in enumerate(("left", "right")):
        env.robot.set_arm_joints(h[7 * j : 7 * j + 6], np.zeros(6), tag)
        env.robot.set_gripper(float(h[7 * j + 6]), tag)
    env.scene.step()


def hold(env, ground):
    assert env.eval_success and env.check_success()
    pose = qpos(env)
    a = [np.r_[measure(env), sides(env)]]
    assert abs(float(env.scene.get_timestep()) - 0.004) < 1e-7
    for _ in range(125):
        freeze_step(env, pose)
        a.append(np.r_[measure(env), sides(env)])
    a = np.array(a)
    lift = a[:, 2] - ground
    two = np.all(a[:, 12:] >= 1, axis=1)
    ok = two & (lift >= 0.04)
    report = dict(
        native_dual=bool(two[0]),
        final_dual=bool(two[-1]),
        dual_ticks=int(two[1:].sum()),
        min_lift=float(lift.min()),
        final_lift=float(lift[-1]),
        supported_ticks=int(ok[1:].sum()),
        held=bool(ok[0] and ok[-1] and ok[1:].sum() >= 113),
        seconds=0.5,
    )
    return report, a


def positive(folder, q, dest):
    target = dest / f"{q['index']:03d}.json"
    if target.exists():
        old = read(target)
        assert old["trace"] == q["trace"] and old["evidence"] == sha(target.with_suffix(".npz"))
        return old
    src = folder / "runs/test" / target.with_suffix(".npz").name
    assert sha(src) == q["trace"] and q["success"]
    env = make(TASK, q["seed"], False)
    try:
        with np.load(src) as z:
            obs = [measure(env)]
            contacts = [sides(env)]
            for cmd in z["actions"]:
                assert not env.eval_success
                env.take_action(cmd)
                obs.append(measure(env))
                contacts.append(sides(env))
            np.testing.assert_array_equal(z["states"], obs)
            np.testing.assert_array_equal(z["actual"][-1], arm_state(env))
            np.testing.assert_array_equal(z["commands"][-1], qpos(env))
            metrics, tail = hold(env, float(obs[0][2]))
        save = target.with_suffix(".npz")
        write_npz(save, contacts=np.array(contacts, dtype=np.uint8), tail=tail)
        r = dict(
            index=q["index"],
            seed=q["seed"],
            actor=q["actor_sha256"],
            trace=q["trace"],
            evidence=sha(save),
            **metrics,
        )
        write(target, r)
        print(
            "HOLD",
            q["group"],
            q["index"],
            int(r["native_dual"]),
            int(r["held"]),
            r["supported_ticks"],
            round(r["final_lift"], 3),
            flush=True,
        )
        return r
    finally:
        env.close_env(clear_cache=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("seed", type=int, nargs="?", default=3072)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--n", type=int, default=50)
    a = p.parse_args()
    folder = original(a.tag, a.seed) if a.tag in ("B", "D", "P") else aliases(a.tag) / str(a.seed)
    dest = OUT / "hold" / a.tag / str(a.seed)
    q = [read(folder / "runs/test" / f"{i:03d}.json") for i in range(50)]
    subset = [x for x in q if x["success"]][a.start : a.start + a.n]
    for item in subset:
        positive(folder, item, dest)
        gc.collect()
    if a.start + len(subset) >= sum(x["success"] for x in q):
        names = [dest / f"{x['index']:03d}.json" for x in q if x["success"]]
        if all(f.is_file() for f in names):
            rr = [read(f) for f in names]
            s = dict(
                native=len(rr),
                n=50,
                tag=a.tag,
                seed=a.seed,
                verified=sum(x["held"] for x in rr),
                dual=sum(x["native_dual"] for x in rr),
                condition="After native success command zero arm velocity with final position and gripper targets. Require both arms touching and >=40 mm above reset at native time, after 0.5 s and >=113/125 extra physics ticks.",
                code=sha(__file__),
            )
            write(dest / "summary.json", s)
            print("HELD", a.tag, a.seed, len(rr), s["dual"], s["verified"])


if __name__ == "__main__":
    main()
