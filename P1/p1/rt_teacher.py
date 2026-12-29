"""Secondary readout on the ten held demonstration scenes per task.
All metrics use recorded expert observations and histories (teacher forcing).
No item is combined with the autonomous rollout results or used to train an actor.
"""

import argparse
import numpy as np
import torch
from rt_data import (
    RESULTS,
    TASKS,
    HOLD_IDS,
    load_expert,
    get_example,
    resize,
    sha,
    write,
    digest,
    expert_path,
)
from rt_roll import Controller
from rt_expert import write_npz


def evaluate(ctrl):
    task = ctrl.fit["task"]
    scale = np.asarray(ctrl.stats["delta_std"])
    assert np.all(scale > 0)
    home = np.asarray(ctrl.stats["home"], np.float32)
    outputs = {}
    summaries = []
    for i in HOLD_IDS:
        d, meta = load_expert(task, i)
        assert meta["success"] and i not in ctrl.stats["train_ids"]
        assert d["actions"].shape[1] == 14
        k, nn, sim = get_example(ctrl.bank, d["rgb"][0])
        goal = ctrl.bank["goals"][k]
        first = resize(d["rgb"][0])
        actions = d["actions"]
        prev = np.concatenate((np.tile(home, (5, 1)), actions))
        frames = []
        ref = []
        home_view = []
        hold = []
        steps = []
        for start in range(0, len(actions) - 4, 5):
            view = resize(d["rgb"][start])
            history = prev[start : start + 5]
            now = ctrl.predict(view, goal, history)
            fix = ctrl.predict(first, goal, history)
            if start == 0:
                np.testing.assert_array_equal(now, fix)
            target = actions[start : start + 5].copy()
            ref.append(target)
            frames.append(now)
            home_view.append(fix)
            hold.append(np.tile(history[-1], (5, 1)))
            steps.append(start)
        pred = np.stack(frames)
        y = np.stack(ref)
        static = np.stack(home_view)
        naive = np.stack(hold)
        outputs.update(
            {
                str(i) + "_" + name: z
                for name, z in (("reference", y), ("decoded", pred), ("fixed_view", static), ("hold", naive))
            }
        )

        def value(x):
            return float(np.mean(np.abs(x - y) / scale))

        fingers = [6, 13]
        axis = [n for n in range(14) if n not in fingers]
        summaries.append(
            dict(
                index=i,
                task=task,
                seed=meta["seed"],
                scene=digest(expert_path(task, i)),
                windows=len(steps),
                nearest=nn,
                similarity=sim,
                goal_id=int(ctrl.bank["train_ids"][k]),
                goal=sha(goal),
                commands=sha(y),
                teacher_mae=value(pred),
                static_mae=value(static),
                persistence_mae=value(naive),
                arm_mae_rad=float(np.abs(pred[:, :, axis] - y[:, :, axis]).mean()),
                finger_mae=float(np.abs(pred[:, :, fingers] - y[:, :, fingers]).mean()),
                controlled_change=float(np.mean(np.abs(static - pred) / scale)),
            )
        )
    path = ctrl.folder / "teacher.npz"
    write_npz(path, **outputs)
    doc = dict(
        task=task,
        exp=ctrl.fit["exp"],
        group=ctrl.fit["group"],
        training_seed=ctrl.fit["seed"],
        actor_sha256=ctrl.identity,
        archive=digest(path),
        predictor_calls=0,
        rows=summaries,
    )
    write(path.with_suffix(".json"), doc)
    print(
        "Diagnostic",
        task,
        ctrl.fit["seed"],
        ctrl.fit["group"],
        [
            (k, round(float(np.mean([m[k] for m in summaries])), 5))
            for k in ("teacher_mae", "static_mae", "persistence_mae")
        ],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=TASKS)
    p.add_argument("exp")
    p.add_argument("cells")
    a = p.parse_args()
    torch.set_num_threads(1)
    for c in a.cells.split(","):
        evaluate(Controller(RESULTS / a.task / a.exp / c[:4] / c[4:]))
