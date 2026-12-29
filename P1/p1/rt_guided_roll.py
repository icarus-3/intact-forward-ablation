"""Secondary control. Add network residuals to a fixed training-mean trajectory at the current tick.
Reference mode bypasses the learner and uses that same trajectory alone.
"""

import argparse
import gc
import numpy as np
import torch
from rt_data import RESULTS, TASKS, sha, read, write, digest, get_example
from rt_roll import SPLITS, Controller, execute
from rt_prior_data import GUIDE
from rt_audit import replay_physics


class Guided:
    def __init__(self, task, exp, cell):
        self.tick = 0
        self.task = task
        src = RESULTS / task / "data"
        self.stats = read(src / "data.json")
        self.bank = dict(np.load(src / "goals.npz"))
        self.folder = GUIDE / task / exp / cell[:4] / cell[4:]
        self.folder.mkdir(parents=True, exist_ok=True)
        guide = GUIDE / task / "data"
        spec = read(guide / "prior.json")
        assert spec["sha"] == digest(guide / "prior.npz") and spec["original"] == self.stats["data_sha256"]
        assert spec["goals"] == digest(src / "goals.npz")
        self.prior_sha = spec["sha"]
        with np.load(guide / "prior.npz") as data:
            self.m = {sha(self.bank["goals"][j]): t for j, t in zip(data["classes"], data["prior"])}
            assert len(self.m) == len(data["classes"])
        self.home = np.asarray(self.stats["home"], np.float32)
        self.lo = np.asarray(self.stats["low"], np.float32)
        self.hi = np.asarray(self.stats["high"], np.float32)
        if exp == "reference":
            assert cell == "0000P"
            self.ctrl = None
            self.fit = dict(group="P", seed=0, task=task, exp=exp)
            self.identity = self.prior_sha
        else:
            assert exp in ("residual", "fixture")
            self.ctrl = Controller(self.folder)
            self.fit = self.ctrl.fit
            self.identity = self.ctrl.identity
            assert self.fit["data_sha256"] == digest(guide / "train.npz")
            assert self.fit["kind"] == "absolute"
        binding = dict(
            task=task,
            exp=exp,
            cell=cell,
            actor=self.identity,
            reference=self.prior_sha,
            goal_bank=spec["goals"],
            guide_spec=digest(guide / "prior.json"),
            step="five raw actions, elapsed command count from reset",
            residual=bool(self.ctrl),
        )
        path = self.folder / "binding.json"
        if path.exists():
            assert read(path) == binding
        else:
            write(path, binding)

    def predict(self, obs, goal, history):
        t = self.tick
        assert 0 <= t < 400 and t % 5 == 0
        mean = self.m[sha(goal)]
        future = mean[t : t + 5]
        if not self.ctrl:
            cmd = future
        else:
            earlier = mean[t - 5 : t] if t else np.tile(self.home, (5, 1))
            past = history - earlier
            if t == 0:
                assert np.all(past == 0)
            change = self.ctrl.predict(obs, goal, past)
            cmd = future + change
        self.tick += 5
        return np.clip(cmd, self.lo, self.hi).astype(np.float32)


def audit(ctrl, split, n):
    summaries = []
    maximum = 0.0
    count = 0
    for i in range(n):
        f = ctrl.folder / "runs" / split / f"{i:03}.npz"
        row = read(f.with_suffix(".json"))
        assert row["trace"] == digest(f) and row["actor_sha256"] == ctrl.identity
        ctrl.tick = 0
        with np.load(f) as z:
            first = z["first"]
            idx, nn, _ = get_example(ctrl.bank, first)
            goal = ctrl.bank["goals"][idx]
            assert nn == row["nearest_train_id"] and sha(goal) == row["goal_sha256"]
            for stored, x, u in zip(z["blocks"], z["views"], z["history"]):
                pred = ctrl.predict(x, goal, u)
                err = float(np.abs(pred - stored).max())
                assert err < 1e-5
                maximum = max(maximum, err)
                count += 1
        assert ctrl.tick == 5 * row["decisions"]
        summaries.append(row)
    checked = []
    for ok in (True, False):
        r = next((r for r in summaries if r["success"] == ok), None)
        if r:
            checked.append(replay_physics(r, ctrl.folder))
            gc.collect()
    record = dict(
        task=ctrl.task,
        exp=ctrl.fit["exp"],
        split=split,
        episodes=n,
        camera_decisions=count,
        actor_max_error=maximum,
        physics=checked,
        actor_sha256=ctrl.identity,
        guide=ctrl.prior_sha,
    )
    write(ctrl.folder / ("audit_" + split + ".json"), record)
    print("Guided audit", ctrl.folder.name, split, count, maximum, len(checked), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=TASKS)
    p.add_argument("exp", choices=["reference", "residual", "fixture"])
    p.add_argument("cells")
    p.add_argument("split", choices=["dev", "test", "fixture"])
    p.add_argument("--lo", type=int, default=0)
    p.add_argument("--hi", type=int)
    p.add_argument("--audit", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    policies = [Guided(a.task, a.exp, c) for c in a.cells.split(",")]
    n = a.hi or SPLITS[a.split][1]
    if a.audit:
        assert a.lo == 0
        for c in policies:
            audit(c, a.split, n)
    else:
        for i in range(a.lo, n):
            for c in policies[:: (-1 if i % 2 else 1)]:
                c.tick = 0
                execute(c, a.split, i)
                gc.collect()


if __name__ == "__main__":
    main()
