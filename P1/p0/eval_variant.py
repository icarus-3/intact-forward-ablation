"""Use SADL's own evaluation pipeline. Use matched reset seeds for the controlled replanning and history experiments."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "SADL"))
import evaluate as upstream  # noqa: E402  Resolve the pinned local source first.


class RunWithTrace:
    STDOUT = subprocess.STDOUT

    def __init__(self, args):
        self.args = args

    def run(self, cmd, **kw):
        a = self.args
        spec = Path(kw["env"]["EVAL_SPEC"])
        config = json.loads(spec.read_text())
        seed = int(next(v[5:] for v in cmd if v.startswith("seed=")))
        config.update(
            trace_hooks=str(ROOT / "p0/flightlog.py"),
            p0_swap_goals=a.swap_goals,
            p0_episode_origin=a.episode_origin,
            p0_trace_dir=str(spec.parent),
            p0_zero_history=a.zero_history,
            p0_short=a.first_block,
            p0_frames=seed in a.frames,
            p0_blocks=a.blocks,
            p0_reset_seed=100000 + seed * 1000,
        )
        spec.write_text(json.dumps(config, indent=2))
        assert cmd.count("plan_config.receding_horizon=5") == 1
        cmd[cmd.index("plan_config.receding_horizon=5")] = f"plan_config.receding_horizon={a.blocks}"
        if a.first_block:
            assert a.blocks == 1 and "solver._target_=prior_only_solver.PriorOnlySolver" in cmd
            cmd.append("plan_config.horizon=1")
        if a.manifest:
            cmd.append(f"eval.episode_manifest={a.manifest.resolve(strict=True)}")
            cmd.append("eval.episode_split=test")
        if a.episode_origin:
            # Keep exactly the held-out episode draw, but choose t=0 before the causal history is built.
            # Only the generated variant in this run directory is edited.
            assert a.manifest and not a.zero_history and not a.swap_goals
            path = Path(cmd[1])
            source = path.read_text()
            expected = "7680228e6b553848929a14b61554cc37af14b4dc950268d5e7318ddd82e16ff8"
            assert hashlib.sha256(source.encode()).hexdigest() == expected
            old = "eval_start_idx = eval_start_idx[order]"
            assert source.count(old) == 1
            local = spec.parent / "episode_origin.py"
            local.write_text(source.replace(old, "eval_start_idx = np.zeros_like(eval_start_idx[order])"))
            kw["env"]["PYTHONPATH"] += ":" + str(path.parent)
            cmd[1] = str(local)
        return subprocess.run(cmd, **kw)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--blocks", type=int, default=5, choices=[1, 2, 3, 4, 5])
    p.add_argument("--frames", type=int, nargs="*", default=[])
    p.add_argument("--first-block", action="store_true")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--zero-history", action="store_true")
    p.add_argument("--episode-origin", action="store_true", help="Start each sampled test episode at t=0.")
    p.add_argument(
        "--swap-goals",
        action="store_true",
        help="Control only. Cyclically move the target RGB between slots. Keep the true scoring state.",
    )
    p.add_argument("--output", type=Path, required=True)
    a, other = p.parse_known_args()
    upstream.subprocess = RunWithTrace(a)
    sys.argv = [str(ROOT / "SADL/evaluate.py"), *other, "--output", str(a.output.resolve())]
    upstream.main()
    out = json.loads(a.output.read_text())
    out.update(
        executed_blocks=a.blocks,
        primitive_steps_per_plan=5 * a.blocks,
        zero_initial_history=a.zero_history,
        trace=True,
        group_split=bool(a.manifest),
        first_block=a.first_block,
        swap_goals=a.swap_goals,
        episode_origin=a.episode_origin,
    )
    a.output.write_text(json.dumps(out, indent=2) + "\n")
