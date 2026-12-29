"""Exploratory negative control. The physical trajectory evolves, but the controller only sees the initial image.
Unmodified rt_roll.execute records real camera frames every 5 actions for independent physical replay.
No weight updates, goal changes, or takeover from an expert trajectory.
"""

from __future__ import annotations
import argparse
import gc
import time
import numpy as np
import torch
from rt_roll import Controller, execute, reset_details
from rt_audit import replay_physics
from rt_data import RESULTS, TASKS, read, write, sha, digest, resize, get_example


class FirstFrame(Controller):
    def __init__(self, task, cell):
        self.source = RESULTS / task / "clean" / cell[:4] / cell[4]
        super().__init__(self.source)
        assert self.fit["exp"] == "clean" and self.fit["task"] == task
        self.fit = dict(self.fit, exp="still")
        self.folder = RESULTS / "still" / task / cell[:4] / cell[4]
        self.reset()

    def reset(self):
        self.image = None
        self.calls = 0

    def predict(self, obs, goal, history):
        if self.calls == 0:
            self.image = obs.copy()
        self.calls += 1
        return super().predict(self.image, goal, history)

    def collect(self, split, num):
        self.reset()
        execute(self, split, num)
        path = self.folder / "runs" / split / f"{num:03d}.json"
        m = read(path)
        assert m["exp"] == "still" and m["predictor_calls"] == 0
        if self.calls:
            assert self.calls == m["decisions"]
            m.update(
                image_input="first_only",
                real_views="recorded_not_supplied_after_reset",
                input_sha256=sha(self.image),
                vision_updates_after_reset=0,
            )
            write(path, m)
        assert m["image_input"] == "first_only"


def audit(agent, split, n):
    # Recreate every decision with a separate unwrapped actor and the saved raw initial RGB only.
    t = time.monotonic()
    ctrl = Controller(agent.source)
    outcomes = []
    error = 0.0
    steps = 0
    for i in range(n):
        path = agent.folder / "runs" / split / f"{i:03d}.npz"
        m = read(path.with_suffix(".json"))
        assert m["trace"] == digest(path) and m["actor_sha256"] == ctrl.identity
        assert m["seed"] == reset_details(m["task"], split, i)[0] and m["index"] == i
        assert m["image_input"] == "first_only" and m["vision_updates_after_reset"] == 0
        with np.load(path) as z:
            first = z["first"]
            image = resize(first)
            k, nn, _ = get_example(ctrl.bank, first)
            goal = ctrl.bank["goals"][k]
            assert m["initial_view_sha256"] == sha(first) and m["input_sha256"] == sha(image)
            assert m["goal_sha256"] == sha(goal) and m["nearest_train_id"] == nn
            blocks, priors = z["blocks"], z["history"]
            np.testing.assert_array_equal(z["views"][0], image)
            np.testing.assert_array_equal(priors[0], np.tile(z["commands"][0], (5, 1)))
            np.testing.assert_array_equal(priors[1:], blocks[:-1])
            np.testing.assert_array_equal(z["actions"], blocks.reshape(-1, 14)[: m["commands"]])
            assert len(blocks) == len(priors) == m["decisions"] == (m["commands"] + 4) // 5
            if split == "test":
                with np.load(agent.source / "runs" / split / path.name) as primary:
                    np.testing.assert_array_equal(primary["first"], first)
                    np.testing.assert_array_equal(primary["blocks"][0], blocks[0])
                    np.testing.assert_array_equal(primary["states"][:6], z["states"][:6])
            for b, h in zip(blocks, priors):
                pred = ctrl.predict(image, goal, h)
                error = max(error, float(np.max(np.abs(pred - b))))
                np.testing.assert_array_equal(pred, b)
                steps += 1
        outcomes.append(m)
    replay = []
    for status in [True, False]:
        sample = next((m for m in outcomes if m["success"] == status), None)
        if sample is not None:
            replay.append(replay_physics(sample, agent.folder))
            gc.collect()
    result = dict(
        task=agent.fit["task"],
        group=agent.fit["group"],
        seed=agent.fit["seed"],
        exp="still",
        split=split,
        episodes=n,
        decisions=steps,
        actor_max_error=error,
        actor_sha256=ctrl.identity,
        physics=replay,
        seconds=time.monotonic() - t,
        same_first_block=split == "test",
        first_only=True,
    )
    write(agent.folder / f"audit_{split}.json", result)
    print(
        "STILL CHECK",
        result["task"],
        result["seed"],
        result["group"],
        split,
        sum(m["success"] for m in outcomes),
        steps,
        error,
        len(replay),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=TASKS)
    p.add_argument("seed", type=int, choices=[3072, 3073, 3074])
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--lo", type=int, default=0)
    p.add_argument("--hi", type=int)
    args = p.parse_args()
    torch.set_num_threads(1)
    split, total = ("fixture", 1) if args.fixture else ("test", 50)
    agents = [FirstFrame(args.task, str(args.seed) + g) for g in "BD"]
    if args.audit:
        for agent in agents:
            audit(agent, split, total)
            gc.collect()
    else:
        stop = args.hi or total
        assert 0 <= args.lo < stop <= total
        for i in range(args.lo, stop):
            for agent in agents[:: (-1 if i % 2 else 1)]:
                agent.collect(split, i)
                gc.collect()
