"""Collect fresh successful demonstrations. The teacher alone observes the object pose."""

import argparse, gc, json, time, resource
import numpy as np
import ik
from common import TASK, sha, write, read, ROOT, harray
from rt_adapter import make, obj, qpos, rgb
from rt_expert import measure, arm_state, write_npz
from rt_data import resize


def fingers(env):
    name = obj(env).get_name()
    names = set()
    for c in env.scene.get_contacts():
        bodies = [b.entity.name for b in c.bodies]
        if name in bodies and len(c.points):
            for b in bodies:
                if b in env.robot.gripper_name:
                    names.add(b)
    return sorted(names)


def record(env, capture=True):
    x = measure(env)
    return (x, arm_state(env), qpos(env), fingers(env), resize(rgb(env)) if capture else None)


def episode(seed, dest):
    start = time.time()
    env = None
    try:
        try:
            env = make(TASK, seed, False)
        except Exception as e:
            if type(e).__name__ != "UnStableError":
                raise
            return dict(success=False, rejected="unstable")
        model = int(env.model_id)
        state = measure(env)
        assert state[11] == 0
        first = rgb(env)
        try:
            u, phase = ik.commands(state[:7].astype(float), model)
        except ik.Unable as e:
            return dict(success=False, rejected=str(e), model=model)
        setup = time.time() - start
        trace = [record(env)]
        assert np.allclose(trace[0][2], u[0], atol=0.0002)
        for k, a in enumerate(u, 1):
            env.take_action(a)
            assert k == env.take_action_cnt
            trace.append(record(env))
            if env.eval_success:
                break
        x, real, commands, links, frames = map(list, zip(*trace))
        x = np.array(x)
        real = np.array(real)
        commands = np.array(commands)
        success = bool(env.eval_success)
        assert success == bool(x[-1, 11])
        assert np.all(np.isfinite(x)) and np.all(np.isfinite(real)) and np.all(np.isfinite(commands))
        sides = [any("fl_" in name for name in links[-1]), any("fr_" in name for name in links[-1])]
        err = np.max(np.abs(commands[1:-1] - u[: k - 1]))
        r = dict(
            success=success,
            model=model,
            phase=phase,
            steps=k,
            first_xyzq=x[0, :7].tolist(),
            last_xyzq=x[-1, :7].tolist(),
            grip=commands[-1, [6, 13]].tolist(),
            links=links[-1],
            both=all(sides),
            peak=max(map(len, links)),
            lift=float(x[:, 2].max() - x[0, 2]),
            setup=round(setup, 3),
            sec=round(time.time() - start, 3),
            err_max=float(err),
            rgb0_sha=harray(first),
            rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
        )
        if not success:
            r["rejected"] = "native"
        if success:
            assert x[-1, 2] > 0.8 and k > 35 and np.array_equal(frames[0], resize(first))
            file = dest.with_suffix(".npz")
            write_npz(
                file,
                seed=seed,
                model=model,
                actions=u[:k],
                first=first,
                rgb=frames,
                commands=commands,
                actual=real,
                states=x,
                links=json.dumps(links),
            )
            r.update(sha256=sha(file), bytes=file.stat().st_size)
        return r
    finally:
        if env is not None:
            env.close_env(clear_cache=False)


def collect(folder, seed):
    out = ROOT / "data/p2/source" / folder / f"{seed:06d}.json"
    cfg = sha(ik.__file__)
    if out.exists():
        r = read(out)
        assert r["ik"] == cfg and r["seed"] == seed
        if r["success"]:
            assert sha(out.with_suffix(".npz")) == r["sha256"]
        return
    r = episode(seed, out)
    r.update(ik=cfg, task=TASK, seed=seed, collector=sha(__file__))
    write(out, r)
    gc.collect()
    print(
        "TEACH",
        seed,
        int(r["success"]),
        r.get("model"),
        r.get("steps"),
        r.get("links"),
        round(r.get("lift", 0), 4),
        r.get("sec"),
        r.get("err_max"),
        r.get("rss"),
        r.get("rejected", ""),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("start", type=int)
    p.add_argument("stop", type=int)
    a = p.parse_args()
    assert a.folder.isalnum() and 310000 <= a.start < a.stop < 500000
    for seed in range(a.start, a.stop):
        collect(a.folder, seed)
