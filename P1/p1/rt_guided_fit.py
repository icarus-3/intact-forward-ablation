"""Identical learner on the residual dataset. Scheduling and all neural weights are independent of the reference."""

import argparse
from rt_prior_data import GUIDE, build
import rt_joint


def fit(task, seed, group):
    args = argparse.Namespace(
        task=task,
        seed=seed,
        group=group,
        exp="residual",
        steps=1600,
        batch=16,
        kind="absolute",
        lr=0.0005,
        cap=0.094,
        device="cuda",
    )
    build(task, check=True)
    rt_joint.RESULTS = GUIDE
    rt_joint.run(args)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task")
    p.add_argument("seed", type=int)
    p.add_argument("group", choices=["B", "D"])
    args = p.parse_args()
    fit(args.task, args.seed, args.group)
