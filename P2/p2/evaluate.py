"""Run the existing P1 scene loader, physical evaluator, visual loop and native success unchanged."""

from pathlib import Path
import numpy as np
import torch, time, gc, argparse
from common import data_path, aliases, sha, read, write, TASK, ROOT
from policy import Learner, noise_sequence
from rt_roll import execute, SPLITS, reset_details
from rt_data import resize, get_example, sha as frame_sha
from rt_audit import replay_physics


class Agent:
    def __init__(self, tag, seed):
        self.folder = aliases(tag) / str(seed)
        self.fit = s = read(self.folder / "fit.json")
        assert s["seed"] == seed and s["group"] == tag and s["task"] == TASK
        src = data_path(s["exp"])
        assert sha(src / "goals.npz") == s["goal_sha256"]
        self.bank = dict(np.load(src / "goals.npz"))
        self.stats = read(src / "data.json")
        assert s["data_sha256"] == self.stats["data_sha256"]
        if s.get("family") == "bd":
            self.identity = s["export"]["actor_sha256"]
            assert sha(self.folder / "actor.pt") == self.identity
            self.net = torch.jit.load(str(self.folder / "actor.pt"), map_location="cpu").eval()
            assert not any("predictor" in n for n, m in self.net.named_modules())
        else:
            self.identity = s["weights"]
            assert sha(self.folder / "weights.pt") == self.identity
            for name, file_digest in s["code"].items():
                if name in ("policy.py", "upstream.py"):
                    assert sha(ROOT / "p2" / name) == file_digest
            self.net = Learner(s["family"], s["kind"], s["scale"], False, s["args"]["ddim"])
            self.net.load_state_dict(
                torch.load(self.folder / "weights.pt", map_location="cpu", weights_only=True)
            )
            self.net.eval().requires_grad_(False)

    def reset(self, i):
        self.i = i
        self.t = 0

    @torch.inference_mode()
    def predict(self, obs, goal, history):
        imgs = torch.from_numpy(np.stack([obs, goal]))
        h = torch.from_numpy(history)
        if self.fit.get("family") == "bd":
            a = self.net(imgs, h)
        else:
            # Exogenous noise. The network never sees an index, step or environment seed.
            noise = (
                noise_sequence(self.fit["seed"], self.i, self.t)
                if self.fit["family"] == "diffusion"
                else None
            )
            a = self.net.act5(imgs[None], h[None], noise)[0]
        self.t += 1
        assert a.shape == (5, 14) and torch.isfinite(a).all() and a.dtype == torch.float32
        return a.numpy().copy()


def check(agent, split, i, verify_actions=True):
    path = agent.folder / "runs" / split / f"{i:03d}.npz"
    q = read(path.with_suffix(".json"))
    assert q["trace"] == sha(path) and q["actor_sha256"] == agent.identity
    assert q["seed"] == reset_details(TASK, split, i)[0] and q["index"] == i
    assert q["predictor_calls"] == q["supplied_prefix"] == 0 and q["feedback_interval"] == 5
    assert q["commands"] == q["limit"] or q["success"] or split == "fixture"
    with np.load(path) as d:
        raw = d["first"]
        goal_idx, nn, _ = get_example(agent.bank, raw)
        goal = agent.bank["goals"][goal_idx]
        assert q["initial_view_sha256"] == frame_sha(raw) and q["goal_sha256"] == frame_sha(goal)
        assert q["nearest_train_id"] == nn and q["goal_id"] == int(agent.bank["train_ids"][goal_idx])
        model = agent.fit["exp"]
        if model == "s1":
            assert q["goal_id"] in (0, 5)
        obs, past, blocks = d["views"], d["history"], d["blocks"]
        actions = d["actions"]
        t = len(actions)
        assert t == q["commands"] and len(blocks) == len(obs) == len(past) == (t + 4) // 5 == q["decisions"]
        np.testing.assert_array_equal(actions, blocks.reshape(-1, 14)[:t])
        np.testing.assert_array_equal(past[1:], blocks[:-1])
        np.testing.assert_array_equal(obs[0], resize(raw))
        np.testing.assert_array_equal(past[0], np.repeat(d["commands"][0, None], 5, 0))
        agent.reset(i)
        if verify_actions:
            for x, h, y in zip(obs, past, blocks, strict=True):
                np.testing.assert_array_equal(agent.predict(x, goal, h), y)
    return q


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("seed", type=int)
    p.add_argument("split", choices=["test", "dev", "fixture", "held", "training"])
    p.add_argument("--lo", type=int, default=0)
    p.add_argument("--hi", type=int)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--audit", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    ag = Agent(a.tag, a.seed)
    n = SPLITS[a.split][1]
    if a.split == "test":
        assert a.seed != 4002
        lock = read(ag.folder.parent / "protocol.json")
        assert lock["tag"] == a.tag and lock["data_sha256"] == ag.fit["data_sha256"]
        assert a.seed in lock["seeds"]
        assert not lock.get("steps") or ag.fit["steps"] == lock["steps"]
    if a.audit:
        t = time.time()
        records = [check(ag, a.split, i) for i in range(n)]
        physical = []
        for flag in (True, False):
            case = next((x for x in records if x["success"] == flag), None)
            if case:
                physical.append(replay_physics(case, ag.folder))
                gc.collect()
        ev = dict(
            tag=a.tag,
            seed=a.seed,
            split=a.split,
            episodes=n,
            success=sum(int(x["success"]) for x in records),
            blocks=sum(x["decisions"] for x in records),
            commands=sum(x["commands"] for x in records),
            actor=ag.identity,
            exact=True,
            physics=physical,
            seconds=time.time() - t,
            code=sha(Path(__file__)),
            evaluator=sha(ROOT / "p1/rt_roll.py"),
        )
        write(ag.folder / ("audit_" + a.split + ".json"), ev)
        print("VERIFIED", a.tag, a.seed, ev["success"], n, ev["blocks"])
    else:
        for i in range(a.lo, a.hi or n, a.stride):
            ag.reset(i)
            execute(ag, a.split, i)
            check(ag, a.split, i, False)
            gc.collect()


if __name__ == "__main__":
    main()
