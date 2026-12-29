"""Run a fresh PushT one-block episode from any included example using one of eight trained policies."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("INTACT_SKIP_UNUSED_PATCH_MEAN", "1")
import argparse
import numpy as np
import torch
from design import GROUPS, RESULTS, read, digest
from policy import Policy
from roll import run_batch
from locations import SOURCES


def demo(args):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    file = RESULTS / "media/examples.npz"
    assert digest(file) == read(RESULTS / "media/media.json")["examples_sha256"]
    with np.load(file) as data:
        d = dict(data)
    if args.list:
        for n, (name, i) in enumerate(zip(d["source"], d["index"])):
            print(n, name, i)
        return
    index = args.example
    if not 0 <= index < len(d["index"]):
        raise ValueError("Choose an example in --list.")
    name = str(d["source"][index])
    row = int(d["index"][index])
    src, cold = SOURCES[name]
    policy = Policy(RESULTS / args.group / "model", args.device)
    trace, counts = run_batch(policy, d, src, index, index + 1, cold)
    with np.load(RESULTS / args.group / "traces" / f"{name}.npz") as reference:
        t = int(trace["first"][0])
        print("group", args.group, "case", name, row, "first hit in this run (zero for miss)", t)
        print("first hit in original batch (zero for miss)", int(reference["first"][row]))
        print("first command", trace["actions"][0, 0].tolist())
        print("original batch first command", reference["actions"][row, 0].tolist())
        print("plans", counts["actor"], "predictor calls", counts["predictor"])
    if args.save:
        with open(args.save, "xb") as stream:
            np.savez_compressed(stream, **trace)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--group", choices=GROUPS, default="E")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--example", type=int, default=0)
    ap.add_argument("--save")
    demo(ap.parse_args())
