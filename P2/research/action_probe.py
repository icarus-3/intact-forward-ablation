"""Post-hoc read-only action replay in the simulation runtime. No robot or simulator step is run."""

import gc, argparse
from pathlib import Path
from common import ROOT, read, write, sha, harray
from probe_plan import OUTP, check
import numpy as np
import torch
from evaluate import Agent
from rt_data import get_example, resize


@torch.inference_mode()
def run(path):
    torch.set_num_threads(1)
    assert not torch.cuda.is_available()
    spec = check()
    path.mkdir(parents=True, exist_ok=True)
    assert not any(path.iterdir())
    tags = [f"ik_s{s}_{c}" for s in [1, 5] for c in ("B", "D", "ACT")]
    plan = dict(
        script=sha(Path(__file__)),
        protocol=sha(OUTP / "plan.json"),
        evaluate=sha(ROOT / "p2/evaluate.py"),
        tags=tags,
        holdout=spec["holdout"],
        interventions=["expert", "initial", "self"],
        purpose="On all full 5-command blocks of the same held-out teacher trials, compare absolute 12-joint MAE in radians, two-finger MAE, and simultaneous closure in the block when the teacher first closes both grippers. Repeat with the first image plus teacher command history, or the changing teacher images plus actor-generated command history. This is not an autonomous rollout. No adapted parameters.",
    )
    write(path / "plan.json", plan)
    for tag in tags:
        ctrl = Agent(tag, 3072)
        episode = {}
        report = []
        for i, seed in enumerate(plan["holdout"]):
            file = OUTP / "ik" / f"{seed}.npz"
            q = read(file.with_suffix(".json"))
            if not q["success"]:
                continue
            assert sha(file) == q["sha256"] and q["seed"] == seed
            with np.load(file) as z:
                u = z["actions"]
                x = z["rgb"]
                first = z["first"]
                home = z["commands"][0]
            np.testing.assert_array_equal(resize(first), x[0])
            np.testing.assert_array_equal(np.asarray(ctrl.stats["home"], dtype=np.float32), home)
            j, nn, _ = get_example(ctrl.bank, first)
            goal = ctrl.bank["goals"][j]
            ref = u[: len(u) // 5 * 5].reshape(-1, 5, 14)
            init = np.tile(home, (5, 1))
            outputs = {}
            for cond in plan["interventions"]:
                ctrl.reset(i)
                vals = []
                for step in range(len(ref)):
                    prev = init if step == 0 else (vals[-1] if cond == "self" else ref[step - 1])
                    obs = x[0] if cond == "initial" else x[step * 5]
                    vals.append(ctrl.predict(obs, goal, prev))
                result = np.stack(vals)
                assert result.shape == ref.shape and np.isfinite(result).all()
                outputs[cond] = result
                episode[str(seed) + "_" + cond] = result
            for cond in ("initial", "self"):
                np.testing.assert_array_equal(outputs["expert"][0], outputs[cond][0])
            report.append(
                dict(
                    seed=seed,
                    source=q["sha256"],
                    goal=harray(goal),
                    nearest=nn,
                    blocks=len(ref),
                    target=harray(ref),
                )
            )
        dest = path / (tag + ".npz")
        with dest.open("xb") as f:
            np.savez_compressed(f, **episode)
        write(
            dest.with_suffix(".json"),
            dict(
                tag=tag,
                actor=ctrl.identity,
                plan=sha(path / "plan.json"),
                bank=ctrl.fit["goal_sha256"],
                archive=sha(dest),
                rows=report,
            ),
        )
        print("ACTION REPLAY", tag, len(report), sum(x["blocks"] for x in report), flush=True)
        del ctrl
        gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
