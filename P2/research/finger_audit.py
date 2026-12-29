"""Replay the submitted mixed commands in physics and recompute the policy action before masking."""

from pathlib import Path
import gc, argparse
import numpy as np
from common import TASK, sha, read, write
from probe_plan import OUTP
from finger_split import document, CHOICES, dims, template


def run(root, part, audit, which):
    import torch
    from rt_data import get_example
    from evaluate import Agent
    from rt_adapter import make, qpos
    from rt_expert import measure, arm_state
    from verify_grasp import hold, sides

    torch.set_num_threads(1)
    plan = document()
    assert read(root / "plan.json") == plan and not torch.cuda.is_available()
    evidence = []
    agents = {k: Agent("ik_s5_" + k, 3072) for k in "BD"}
    for c in CHOICES[2 * which : 2 * which + 2]:
        for i, seed in enumerate(plan["seeds"]):
            if i % 2 != part:
                continue
            file = root / c / f"{seed}.npz"
            meta = read(file.with_suffix(".json"))
            with np.load(file) as a:
                z = dict(a)
            assert meta["trace"] == sha(file) and meta["plan"] == sha(root / "plan.json")
            with np.load(OUTP / "ik" / f"{seed}.npz") as data:
                first = data["first"]
                seq = template(data["actions"])
            if c != "teacher":
                actor = agents[c[0]]
                assert actor.identity == meta["actor"]
                actor.reset(0)
                j, _, _ = get_example(actor.bank, first)
                goal = actor.bank["goals"][j]
                proposals = [actor.predict(x, goal, h) for x, h in zip(z["views"], z["prev"], strict=True)]
                np.testing.assert_array_equal(proposals, z["policy"])
            u = z["policy"].reshape(-1, 14)[: meta["steps"]].copy()
            u[:, dims(c)] = seq[: len(u), dims(c)]
            np.testing.assert_array_equal(u, z["actions"])
            physical = True
            if physical:
                env = make(TASK, seed, False)
                try:
                    items = [(measure(env), arm_state(env), qpos(env), sides(env))]
                    for a in u:
                        assert not env.eval_success
                        env.take_action(a)
                        items.append((measure(env), arm_state(env), qpos(env), sides(env)))
                    for k, block in zip(
                        ("states", "actual", "commands", "touch"), zip(*items, strict=True), strict=True
                    ):
                        np.testing.assert_array_equal(z[k], block)
                    assert bool(env.eval_success) == meta["success"]
                    if env.eval_success:
                        check, tail = hold(env, z["states"][0, 2].item())
                        assert check == meta["checked"]
                        np.testing.assert_array_equal(z["tail"], tail)
                finally:
                    env.close_env(clear_cache=False)
                    del env
                    gc.collect()
            evidence.append(
                dict(
                    seed=seed,
                    condition=c,
                    trace=meta["trace"],
                    checked=sha(file.with_suffix(".json")),
                    predictions=len(z["policy"]) if c != "teacher" else 0,
                    commands=len(u),
                    physics=physical,
                )
            )
            print("AUDITED", c, seed, len(u), physical, flush=True)
    assert not audit.exists()
    write(audit, dict(code=sha(Path(__file__)), plan=sha(root / "plan.json"), items=evidence))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=OUTP / "assistance")
    p.add_argument("--part", type=int, choices=(0, 1), required=True)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--pair", type=int, choices=range(4), required=True)
    a = p.parse_args()
    run(a.root, a.part, a.audit, a.pair)
