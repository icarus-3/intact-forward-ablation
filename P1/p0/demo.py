"""Single-environment feedback demo with the trained PushT policy. No HDF5, recorded actions or GPU required."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from predict import PushTPolicy
from stable_worldmodel.envs.pusht.env import PushT

ROOT = Path(__file__).resolve().parents[1]


def distances(state, target):
    delta = np.asarray(state) - target
    angle = abs(delta[4])
    return float(np.linalg.norm(delta[:4])), float(np.rad2deg(min(angle, 2 * np.pi - angle)))


def run(policy, example, execute=5, cold=False, check=False):
    if not 1 <= execute <= 5:
        raise ValueError("A predicted block contains five actions.")
    with np.load(example, allow_pickle=False) as x:
        pixels, goal = x["pixels"], x["goal"]
        start, target = x["initial_state"], x["goal_state"]
        seed = int(x["reset_seed"])
        history = np.zeros((5, 2), np.float32) if cold else x["history"].copy()
        episode, offset = int(x["episode"]), int(x["start"])
    # The simulator needs state to initialize the physics and score each command.
    # The policy only receives two images and the last five physical commands.
    env = PushT()
    states, images = [start], [pixels]
    actions, plans, hits = [], [], []
    done = False
    try:
        env.reset(seed=seed)
        env._set_state(start.copy())
        env._set_goal_state(target.copy())
        while len(actions) < 50 and not done:
            plans.append(len(actions))
            block = policy(pixels, goal, history, check_full=check)
            for action in block[: min(execute, 50 - len(actions))]:
                obs, _, hit, truncated, _ = env.step(action.copy())
                if truncated:
                    raise RuntimeError("Unexpected simulator truncation")
                state = np.asarray(obs["state"]).copy()
                pos, angle = distances(state, target)
                if bool(hit) != (pos < 20 and angle < 20):
                    raise RuntimeError("Simulator and independent success tests disagree")
                actions.append(action.copy())
                states.append(state)
                hits.append(bool(hit))
                history = np.concatenate((history[1:], action[None]), axis=0)
                pixels = env.render().copy()
                images.append(pixels)
                if hit:
                    done = True
                    break
    finally:
        env.close()
    if not np.isfinite(states).all() or not np.isfinite(actions).all():
        raise FloatingPointError("Non-finite action or state")
    result = {
        "episode": episode,
        "start": offset,
        "device": str(policy.device),
        "cold": cold,
        "execute": execute,
        "plans": len(plans),
        "steps": len(actions),
        "success": done,
        "position_error": round(pos, 5),
        "angle_error_deg": round(angle, 5),
    }
    trace = {
        "rgb": np.stack(images),
        "goal": goal,
        "states": np.stack(states),
        "goal_state": target,
        "actions": np.stack(actions),
        "success": np.asarray(hits),
        "plan_steps": np.asarray(plans),
    }
    return result, trace


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--example", type=Path, default=ROOT / "evidence/example.npz")
    p.add_argument("--checkpoint", type=Path, default=ROOT / "model/pusht")
    p.add_argument("--execute", type=int, choices=range(1, 6), default=5)
    p.add_argument("--cold", action="store_true", help="Initialize the action history to raw zeros")
    p.add_argument("--check", action="store_true", help="Compare with the original full policy at every replan")
    p.add_argument("--save", type=Path, help="Store the new observations, states and commands as a fresh NPZ")
    args = p.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    policy = PushTPolicy(checkpoint=args.checkpoint, device=args.device)
    summary, arrays = run(policy, args.example, args.execute, args.cold, args.check)
    if args.save:
        with args.save.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
    print(json.dumps(summary, ensure_ascii=False))
