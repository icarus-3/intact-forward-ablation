"""Run any complete fixed evaluation set offline, or compare a slice against the saved traces."""

import argparse
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("INTACT_SKIP_UNUSED_PATCH_MEAN", "1")

import numpy as np
import torch
from design import GROUPS, RESULTS, read, digest
from locations import PROTOCOL, SOURCES, BATCH
from policy import Policy
from roll import run_batch
from views import restore


def run(args):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    group = RESULTS / args.group
    source, cold = SOURCES[args.test]
    saved = group / "traces" / args.test
    info = read(saved.with_suffix(".json"))
    assert digest(PROTOCOL / (source + ".npz")) == info["signatures"]["input_sha256"]
    assert digest(PROTOCOL / "scaler.json") == info["signatures"]["scale_sha256"]
    assert digest(saved.with_suffix(".npz")) == info["trace_sha256"]
    with np.load(saved.with_suffix(".npz")) as r:
        reference = dict(r)
    policy = Policy(group / "model", args.device)
    assert policy.sha == info["signatures"]["model_sha256"]
    data = restore(source)
    total = len(data["initial"])
    end = args.offset + args.limit if args.limit else total
    if not 0 <= args.offset < end <= total or args.batch_size < 1:
        raise ValueError(f"Use an interval inside [0, {total}) and a positive batch size.")
    rows = []
    for i in range(args.offset, end, args.batch_size):
        stop = min(i + args.batch_size, end)
        t, n = run_batch(policy, data, source, i, stop, cold)
        print(
            "cases",
            i,
            "to",
            stop - 1,
            "success",
            np.count_nonzero(t["first"]),
            "decisions",
            n["actor_examples"],
            flush=True,
        )
        rows.append(t)
    result = {k: np.concatenate([v[k] for v in rows]) for k in rows[0]}
    s = slice(args.offset, end)
    new, old = result["first"], reference["first"][s]
    print("group", args.group, "condition", args.test, "episodes", end - args.offset)
    print("success now", int((new > 0).sum()), "original", int((old > 0).sum()))
    print(
        "different outcomes",
        int(((new > 0) != (old > 0)).sum()),
        "different first-hit times",
        int((new != old).sum()),
    )
    for k in ("actions", "states", "histories", "active", "first"):
        exact = np.array_equal(result[k], reference[k][s], equal_nan=True)
        print(k, "identical", exact)
        if args.check_exact:
            assert exact, k
    assert not any(policy.counts[k] for k in ("predictor", "pred_proj", "prediction_core", "solver"))
    print(policy.counts)
    if args.save:
        with open(args.save, "xb") as f:
            np.savez_compressed(f, **result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--group", choices=GROUPS, default="E")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--test", choices=SOURCES, default="novel")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="Zero means all remaining trials.")
    p.add_argument("--batch-size", type=int, default=BATCH)
    p.add_argument(
        "--check-exact", action="store_true", help="Only for identical hardware, batch layout and code."
    )
    p.add_argument("--save", help="Create an independent new .npz file.")
    run(p.parse_args())
