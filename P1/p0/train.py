"""Select the official single-task cell. Adapt rank count only, keeping one logical batch per step."""

import argparse
import json
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
os.chdir(root)
repo = root / "SADL"
p = argparse.ArgumentParser()
p.add_argument("--smoke", action="store_true")
p.add_argument("--seed", type=int, choices=[3072, 3073, 3074], default=3072)
p.add_argument("--workers", type=int, default=int(os.environ.get("P0_LOADER_WORKERS", "5")))
p.add_argument("--prefetch", type=int, default=2)
p.add_argument("--tag", default="")
p.add_argument(
    "--grouped",
    action="store_true",
    help="Additional test. Use all windows of training groups, no held-out groups.",
)
p.add_argument(
    "--no-sadl",
    action="store_true",
    help="Only the matched control. Keep SIGReg and all other options fixed.",
)
p.add_argument("--data", type=Path)
a = p.parse_args()
cell = "INTACT_PUSHT_S" + str(a.seed)
conf = json.loads((repo / "src/matrix.json").read_text())[cell]
assert conf["global_batch"] == 256 and conf["accumulation"] == 1 and conf["sadl_weight"] == 0.01
conf.update(world_size=1, micro_batch=256, workers=a.workers, prefetch_factor=a.prefetch)
if a.grouped:
    assert not a.smoke and not a.data and not a.no_sadl
    conf["train_fraction"] = 1.0
    a.data = Path("grouped/train.h5")
    a.tag += "-grouped"
if a.no_sadl:
    conf["sadl_weight"] = 0.0
    a.tag += "-noSADL"
if a.smoke:
    conf.update(log_every=1)
data = (a.data or Path("smoke" if a.smoke else "hf") / "datasets" / "pusht_expert_train.h5").resolve(
    strict=True
)
work = root / ("smoke" if a.smoke else "runs") / (cell + a.tag)
work.mkdir(parents=True, exist_ok=True)
matrix = work / "matrix-single.json"
manifest = work / "manifest.json"
if (work / "COMPLETE.json").exists():
    print("Already complete", work)
    raise SystemExit()
payload = {cell: conf}
for f, d in ((matrix, payload), (manifest, {"pusht": {"train": str(data), "evaluation": str(data)}})):
    if f.exists() and json.loads(f.read_text()) != d:
        raise RuntimeError(f"Configuration changed for {f}. Use a new --tag.")
    f.write_text(json.dumps(d, indent=2) + "\n")
cmd = [
    sys.executable,
    str(repo / "src/train_mixed.py"),
    "--matrix",
    str(matrix),
    "--cell",
    cell,
    "--datasets",
    str(manifest),
    "--output",
    str(work),
]
if (work / "last.ckpt").exists():
    cmd.append("--resume")
elif (work / "contract.json").exists():
    cmd.append("--restart-unstarted")
print("Using", cmd, flush=True)
os.execv(cmd[0], cmd)
