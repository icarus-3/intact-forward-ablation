"""Independent record checks. Read-only inputs. Run from the pinned RoboTwin checkout.
Replay saved blocks from the actual images with torchscript, and separately one
successful and one unsuccessful trajectory with fresh PhysX scenes where available.
"""

import argparse
import gc
import numpy as np
import torch
import time
from rt_data import RESULTS, TASKS, digest, read, write, sha, resize, get_example
from rt_roll import Controller, SPLITS, reset_details
from rt_adapter import make, rgb, qpos
from rt_expert import measure, arm_state


def validate_actor(ctrl, folder, split, total):
    peak = 0.0
    frames = 0
    values = []
    for i in range(total):
        path = folder / "runs" / split / f"{i:03d}.npz"
        meta = read(path.with_suffix(".json"))
        assert meta["trace"] == digest(path)
        assert meta["actor_sha256"] == ctrl.identity
        assert meta["seed"] == reset_details(ctrl.fit["task"], split, i)[0]
        assert meta["index"] == i and meta["predictor_calls"] == 0
        t = meta["commands"]
        with np.load(path) as z:
            first = z["first"]
            k, nn, _ = get_example(ctrl.bank, first)
            goal = ctrl.bank["goals"][k]
            assert meta["initial_view_sha256"] == sha(first)
            assert meta["goal_id"] == int(ctrl.bank["train_ids"][k]) and meta["nearest_train_id"] == nn
            assert meta["goal_sha256"] == sha(goal)
            actions = z["actions"]
            blocks, priors, views = z["blocks"], z["history"], z["views"]
            assert (
                t == len(actions)
                and len(views) == len(blocks) == len(priors) == (len(actions) + 4) // 5 == meta["decisions"]
            )
            if meta["start"] == 0:
                np.testing.assert_array_equal(views[0], resize(first))
                np.testing.assert_array_equal(priors[0], np.repeat(z["commands"][0, None], 5, axis=0))
            np.testing.assert_array_equal(priors[1:], blocks[:-1])
            np.testing.assert_array_equal(actions, blocks.reshape(-1, 14)[:t])
            for pred, obs, past in zip(blocks, views, priors):
                current = ctrl.predict(obs, goal, past)
                err = np.abs(current - pred).max()
                assert err <= 1e-5, (i, frames, err)
                peak = max(peak, float(err))
                frames += 1
            values.append(meta)
    return values, frames, peak


def replay_physics(meta, folder):
    task = meta["task"]
    path = folder / "runs" / meta["split"] / f"{meta['index']:03d}.npz"
    seed, prefix, _ = reset_details(task, meta["split"], meta["index"])
    env = make(task, seed, updates=False)
    with np.load(path) as z:
        np.testing.assert_array_equal(z["first"], rgb(env))
        if prefix is not None:
            for q in prefix:
                env.take_action(q)
        states = [measure(env)]
        actual = [arm_state(env)]
        commands = [qpos(env)]
        images = 0
        views = z["views"]
        for i, a in enumerate(z["actions"]):
            assert not env.eval_success
            if i % 5 == 0:
                np.testing.assert_array_equal(views[i // 5], resize(rgb(env)))
                images += 1
            env.take_action(a)
            states.append(measure(env))
            actual.append(arm_state(env))
            commands.append(qpos(env))
        for key, x in [("states", states), ("actual", actual), ("commands", commands)]:
            np.testing.assert_array_equal(z[key], x)
        np.testing.assert_array_equal(z["final"], rgb(env))
        assert bool(env.eval_success) == meta["success"]
    env.close_env(clear_cache=False)
    return dict(
        index=meta["index"],
        seed=int(seed),
        success=bool(meta["success"]),
        n_actions=len(commands) - 1,
        frames=images,
        max_error=0.0,
        trace=meta["trace"],
    )


def run(task, exp, cell, split, n):
    t = time.monotonic()
    folder = RESULTS / task / exp / cell[:4] / cell[4:]
    ctrl = Controller(folder)
    meta, frames, maxdiff = validate_actor(ctrl, folder, split, n)
    selected = []
    for success in [True, False]:
        item = next((m for m in meta if m["success"] == success), None)
        if item is not None:
            selected.append(replay_physics(item, folder))
            gc.collect()
    result = dict(
        task=task,
        exp=exp,
        cell=cell,
        split=split,
        episodes=len(meta),
        camera_decisions=frames,
        actor_max_error=maxdiff,
        physics=selected,
        actor_sha256=ctrl.identity,
        seconds=time.monotonic() - t,
    )
    write(folder / f"audit_{split}.json", result)
    print(
        "REPLAY",
        task,
        exp,
        cell,
        split,
        frames,
        maxdiff,
        len(selected),
        round(result["seconds"], 1),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=TASKS)
    p.add_argument("exp")
    p.add_argument("cells")
    p.add_argument("split", choices=SPLITS)
    p.add_argument("--n", type=int, default=0)
    a = p.parse_args()
    torch.set_num_threads(1)
    for cell in a.cells.split(","):
        run(a.task, a.exp, cell, a.split, a.n or SPLITS[a.split][1])
        gc.collect()
