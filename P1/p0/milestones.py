"""Keep the upstream atomic checkpoints for the primary run. Score snapshots after training, never select on score."""

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
NAME = "INTACT_PUSHT_S3072"
STEPS = (1000, 2000, 3000, 4000, 5000)


def read(p):
    return json.loads(p.read_text())


def retain(step):
    root = ROOT / "runs" / NAME
    progress = read(root / "progress.json")["step"]
    assert step in STEPS and step < progress < min(step + 1000, 5654), (step, progress)
    directory = root / "snapshots"
    directory.mkdir(exist_ok=True)
    target = directory / f"step{step}.ckpt"
    # train_mixed writes to a temporary file and replaces last.ckpt atomically.
    if not target.exists():
        os.link(root / "last.ckpt", target)
    print(target.name, "retained", target.stat().st_size, "bytes at step", progress)


def export(smoke):
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    root = ROOT / ("smoke" if smoke else "runs") / NAME
    sys.path.insert(0, str(ROOT / "SADL/src/model"))
    folder = root / "snapshots"
    folder.mkdir(exist_ok=True)
    original = root / "exports/pusht"
    contract = read(root / "contract.json")
    done = read(root / "COMPLETE.json")
    final = torch.load(original / "weights_epoch_1.pt", map_location="cpu", weights_only=True)

    def restore(file, step):
        # These are the experiment's own training states (including optimizer and NumPy RNG).
        x = torch.load(file, map_location="cpu", weights_only=False, mmap=True)
        assert x["contract"] == contract and x["next_step"] == step
        assert x["samples_seen_by_task"].tolist() == [
            min(step * contract["global_batch"], done["total_windows"])
        ]
        return {k[len("models.0.") :]: v for k, v in x["model"].items() if k.startswith("models.0.")}

    restored = restore(root / "last.ckpt", done["optimizer_steps"])
    assert restored.keys() == final.keys() and all(torch.equal(v, final[k]) for k, v in restored.items())
    print("Final checkpoint matches the official export tensor by tensor.")
    model_cfg = OmegaConf.load(original / "config.yaml")
    model_cfg.task_action_dim = 0
    torch.manual_seed(contract["seed"])
    untrained = instantiate(model_cfg).state_dict()
    records = {}
    for step in (0, *(() if smoke else STEPS)):
        state = restore(folder / f"step{step}.ckpt", step) if step else untrained
        assert state.keys() == final.keys() and all(
            v.shape == final[k].shape and torch.isfinite(v).all() for k, v in state.items()
        )
        tag = f"step{step:04d}"
        out = folder / tag / "pusht"
        out.mkdir(parents=True, exist_ok=True)
        for f in ["config.json", "config.yaml", "action_stats.json"]:
            shutil.copyfile(original / f, out / f)
        path = out / "weights_epoch_1.pt"
        if not path.exists():
            torch.save(state, path)
        else:
            prior = torch.load(path, map_location="cpu", weights_only=True)
            assert state.keys() == prior.keys() and all(torch.equal(v, prior[k]) for k, v in state.items())
        records[tag] = dict(
            step=step,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            source="optimizer checkpoint" if step else "same-seed random initialization",
        )
        print(tag, records[tag]["sha256"][:16])
    assert len(set(r["sha256"] for r in records.values())) == len(records)
    if not smoke:
        (ROOT / "results" / NAME / "snapshots.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retain", type=int, choices=STEPS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--capture", action="store_true", help="Retain snapshots while forwarding the official trainer log."
    )
    args = parser.parse_args()
    if args.capture:
        for line in sys.stdin:
            sys.stdout.write(line)
            if line.startswith('{"step":'):
                step = json.loads(line)["step"]
                if step - 50 in STEPS:
                    retain(step - 50)
    elif args.retain:
        retain(args.retain)
    else:
        export(args.smoke)
