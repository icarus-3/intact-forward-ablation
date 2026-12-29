"""Trace controlled comparisons. Fix the otherwise unseeded reset before restoring dataset starts."""

import json
import os
from pathlib import Path

import numpy as np
import stable_worldmodel as swm

config = json.loads(Path(os.environ["EVAL_SPEC"]).read_text())
work = Path(config["p0_trace_dir"])
calls = []
actions = []
steps = []
record_frames = config["p0_frames"]
video = []
states = []
goals = []
histories = []
goal_sources = []
replacement = []


def extract(info, k):
    a = np.asarray(info[k])
    if k in ("pixels", "goal"):
        return (a[:, -1] if a.ndim == 5 else a).copy()
    return (a[:, -1] if a.ndim == 3 else a).copy()


def install_model(model):
    realreset = swm.World.reset

    def reset(world, seed=None, options=None):
        # The .h5 has no seed column. Seed the simulator reset before _set_state;
        # otherwise contacts during reset can differ even when replaying identical actions.
        return realreset(world, seed=config["p0_reset_seed"] if seed is None else seed, options=options)

    swm.World.reset = reset
    if config["p0_short"]:
        import sys

        sys.path.append(str(Path(__file__).resolve().parent))
        from first_block import first_block
    raw = model.get_action

    def logged(info, *args, **kw):
        calls.append(
            dict(step=len(actions), batch=int(info["pixels"].shape[0]), horizon=kw.get("horizon", None))
        )
        if config["p0_short"]:
            assert not args and kw == {"horizon": 1}
            return first_block(model, info)
        return raw(info, *args, **kw)

    object.__setattr__(model, "get_action", logged)
    realrun = swm.World._run

    def monitor(world, *args, **kwargs):
        on_step = kwargs.get("on_step")

        def stepped(w):
            if on_step:
                on_step(w)
            steps.append(w.terminateds.copy())
            states.append(extract(w.infos, "state"))
            if record_frames:
                video.append(extract(w.infos, "pixels"))

        kwargs["on_step"] = stepped
        result = realrun(world, *args, **kwargs)
        np.savez_compressed(
            work / "trace.npz",
            actions=np.stack(actions),
            states=np.stack(states),
            goal=goals[0],
            success=np.stack(steps),
            histories=np.stack(histories),
            goal_source=goal_sources[0],
        )
        (work / "plans.json").write_text(json.dumps(calls, indent=2))
        if record_frames:
            np.savez(work / "frames.npz", rgb=np.stack(video), goal=goals[1])
        print("P0_ACTUAL_PLANS", calls, flush=True)
        return result

    swm.World._run = monitor
    return True


def install_history(history_cls):
    raw = history_cls.get_action

    def get(self, info, **kw):
        if not actions:
            if config["p0_zero_history"]:
                self.history.fill(0.0)
            goals.append(extract(info, "goal_state"))
            states.append(extract(info, "state"))
            sources = np.arange(len(goals[0]))
            if config.get("p0_swap_goals"):
                # Applied to policy inputs only, before the wrapped policy filters out terminated slots.
                sources = np.roll(sources, 1)
                true_images = np.asarray(info["goal"])
                replacement.append(true_images[sources].copy())
                assert np.all(np.any((true_images != replacement[0]).reshape(len(sources), -1), axis=1))
            goal_sources.append(sources)
            if record_frames:
                goals.append(extract(info, "goal"))
                video.append(extract(info, "pixels"))
        if replacement:
            info = dict(info, goal=replacement[0].copy())
        a = raw(self, info, **kw)
        histories.append(self.history.copy())
        actions.append(np.asarray(a).copy())
        return a

    history_cls.get_action = get
