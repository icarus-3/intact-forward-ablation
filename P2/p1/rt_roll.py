"""Run RoboTwin 2.0 ALOHA visual closed loops and record every observation/command.
The agent receives the current head image, one retrieved fixed goal, and its own past commands only.
"""

from __future__ import annotations
import argparse
import gc
import time
import resource
import numpy as np
import torch
from rt_data import RESULTS, TASKS, read, write, digest, sha, resize, get_example, load_expert
from rt_adapter import make, rgb, qpos, demo_info
from rt_expert import measure, arm_state, write_npz
from scene_ids import scene_ids

SPLITS = {
    "dev": (200000, 8),
    "test": (100000, 50),
    "held": (0, 10),
    "approach": (0, 10),
    "pinch": (0, 10),
    "training": (0, 4),
    "fixture": (300000, 1),
}


def reset_details(task, split, index):
    assert split in SPLITS and 0 <= index < SPLITS[split][1]
    if split in ("dev", "test", "fixture"):
        seed = (SPLITS[split][0] + index) if split == "fixture" else scene_ids(task, split)[index]["seed"]
        assert seed not in demo_info(task)[0]
        return seed, None, None
    ep = index + (0 if split == "training" else 40)
    d, meta = load_expert(task, ep)
    prefix = None
    if split in ("approach", "pinch"):
        hand = d["actions"][:, [6, 13]]
        start = int(np.flatnonzero((hand < 0.99).any(1))[0])
        n = (start - (10 if split == "approach" else 0)) // 5 * 5
        assert n >= 5 and hand[:n].min() >= 0.99
        prefix = d["actions"][:n]
    return meta["seed"], prefix, meta["success"]


def recompute(task, side, states, commands):
    if task == "adjust_bottle":
        x, z = states[:, 7], states[:, 9]
        ok = (z > 0.90) & ((x < -0.15) if side == 0 else (x > 0.15))
    else:
        ok = (states[:, 2] > 0.8) & (commands[:, 6] < 0.2) & (commands[:, 13] < 0.2)
    return ok


def outcomes(task, side, states, commands):
    success = recompute(task, side, states, commands)
    np.testing.assert_array_equal(success, states[:, -1].astype(bool))
    assert not success[:-1].any()
    lift = states[:, 2] - states[0, 2]
    contact = states[:, 10] > 0
    closed = commands[:, [6, 13]] < 0.2
    grip = closed[:, side] if task == "adjust_bottle" else closed.all(1)
    grasp = contact & grip & (lift >= 0.02)
    return dict(
        success=bool(success[-1]),
        contact=bool(contact.any()),
        max_lift=float(lift.max()),
        grip=bool(grip.any()),
        contact_closed=bool((grip & contact).any()),
        grasp=bool(grasp.any()),
        grasp_steps=int(grasp.sum()),
        max_grasp_lift=float(lift[contact & grip].max(initial=0.0)),
        sustained=bool(np.any(grasp[2:] & grasp[1:-1] & grasp[:-2])),
    )


class Controller:
    def __init__(self, folder):
        self.folder = folder
        self.fit = read(folder / "fit.json")
        self.identity = self.fit["export"]["actor_sha256"]
        assert digest(folder / "actor.pt") == self.identity
        assert self.fit["export"]["modules"] == [
            "encoder",
            "projector",
            "action_encoder",
            "core",
            "actor",
            "codec",
        ]
        self.net = torch.jit.load(str(folder / "actor.pt"), map_location="cpu").eval()
        assert not any("predictor" in str(m) for m in self.net.named_modules())
        src = RESULTS / self.fit["task"] / "data"
        assert digest(src / "goals.npz") == self.fit["goal_sha256"]
        self.bank = dict(np.load(src / "goals.npz"))
        self.stats = read(src / "data.json")

    @torch.inference_mode()
    def predict(self, obs, goal, history):
        cmd = self.net(torch.from_numpy(np.stack([obs, goal])), torch.from_numpy(history)).cpu().numpy()
        assert np.isfinite(cmd).all() and cmd.shape == (5, 14) and cmd.dtype == np.float32
        return cmd.copy()


def execute(agent, split, num, fixture_steps=15):
    task = agent.fit["task"]
    seed, prefix, expert_success = reset_details(task, split, num)
    dest = agent.folder / "runs" / split / f"{num:03d}.npz"
    if dest.exists() and dest.with_suffix(".json").exists():
        saved = read(dest.with_suffix(".json"))
        if saved["actor_sha256"] != agent.identity or saved["trace"] != digest(dest):
            raise ValueError("Incompatible existing trajectory")
        print("Already verified", task, split, seed, flush=True)
        return
    t = time.perf_counter()
    env = make(task, seed, updates=False)
    assert env.step_lim == 400 and not env.eval_success
    # The controller is never passed an environment handle, state, target pose or reference commands.
    first = rgb(env)
    goal_idx, nn, similarity = get_example(agent.bank, first)
    goal = agent.bank["goals"][goal_idx]
    home = qpos(env)
    np.testing.assert_array_equal(home, np.asarray(agent.stats["home"], dtype=np.float32))
    history = np.repeat(home[None], 5, 0)
    if prefix is not None:
        for q in prefix:
            env.take_action(q)
        assert not env.eval_success
        history = prefix[-5:].copy()
    lim = fixture_steps if split == "fixture" else env.step_lim
    start = env.take_action_cnt
    commands = [qpos(env)]
    actual = [arm_state(env)]
    states = [measure(env)]
    if split in ("dev", "test"):
        locked = scene_ids(task, split)[num]
        assert locked["initial_view_sha256"] == sha(first) and locked["initial_state_sha256"] == sha(
            states[0]
        )
    priors = []
    blocks = []
    views = []
    actions = []
    times = []
    while env.take_action_cnt < lim and not env.eval_success:
        image = first if env.take_action_cnt == 0 else rgb(env)
        obs = resize(image)
        views.append(obs)
        priors.append(history.copy())
        tic = time.perf_counter()
        block = agent.predict(obs, goal, history)
        times.append(time.perf_counter() - tic)
        blocks.append(block)
        for q in block:
            env.take_action(q)
            actions.append(q.copy())
            commands.append(qpos(env))
            actual.append(arm_state(env))
            states.append(measure(env))
            if env.eval_success or env.take_action_cnt >= lim:
                break
        history = block
    assert env.take_action_cnt - start == len(actions)
    assert len(blocks) == (len(actions) + 4) // 5
    # Post hoc diagnostics only. No scene metadata was supplied to the agent.
    side = int(getattr(env, "qpose_tag", -1))
    model = int(env.model_id)
    evidence = outcomes(task, side, np.asarray(states), np.asarray(commands))
    assert evidence["success"] == bool(env.eval_success)
    assert env.eval_success or env.take_action_cnt == lim
    matched = agent.stats["classes"][goal_idx] == f"{model}_{side}"
    summary = dict(
        task=task,
        group=agent.fit["group"],
        training_seed=agent.fit["seed"],
        exp=agent.fit["exp"],
        split=split,
        index=num,
        seed=seed,
        side=side,
        model=model,
        start=start,
        limit=lim,
        supplied_prefix=int(start),
        expert_success=expert_success,
        commands=len(actions),
        decisions=len(blocks),
        predictor_calls=0,
        feedback_interval=5,
        initial_state_sha256=sha(states[0]),
        initial_view_sha256=sha(first),
        actor_sha256=agent.identity,
        nearest_train_id=nn,
        goal_id=int(agent.bank["train_ids"][goal_idx]),
        goal_matches=matched,
        goal_sha256=sha(goal),
        similarity=similarity,
        seconds=time.perf_counter() - t,
        median_inference_ms=1000 * float(np.median(times)),
        **evidence,
    )
    write_npz(
        dest,
        first=first,
        views=views,
        history=priors,
        blocks=blocks,
        actions=actions,
        states=states,
        commands=commands,
        actual=actual,
        times=times,
        final=rgb(env),
    )
    write(dest.with_suffix(".json"), dict(**summary, trace=digest(dest)))
    print(
        "ROLLED",
        task,
        agent.fit["seed"],
        agent.fit["group"],
        split,
        num,
        int(summary["success"]),
        int(summary["grasp"]),
        int(summary["contact"]),
        round(evidence["max_lift"], 3),
        len(actions),
        round(summary["seconds"], 1),
        "mem",
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
        flush=True,
    )
    env.close_env(clear_cache=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=TASKS)
    p.add_argument("exp")
    p.add_argument("cells", help="e.g. 3072B,3072D")
    p.add_argument("split", choices=SPLITS)
    p.add_argument("--lo", type=int, default=0)
    p.add_argument("--hi", type=int)
    p.add_argument("--stride", type=int, default=1)
    a = p.parse_args()
    torch.set_num_threads(1)
    ctrls = [Controller(RESULTS / a.task / a.exp / c[:4] / c[4:]) for c in a.cells.split(",")]
    for num in range(a.lo, a.hi or SPLITS[a.split][1], a.stride):
        for agent in ctrls[:: (-1 if num % 2 else 1)]:
            execute(agent, a.split, num)
            gc.collect()


if __name__ == "__main__":
    main()
