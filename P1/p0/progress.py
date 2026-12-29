"""Short status without starting a CUDA process."""

import json
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])


def read(p):
    return json.loads(p.read_text())


for run in sorted(Path("runs").glob("INTACT*")):
    if (run / "COMPLETE.json").exists():
        d = read(run / "COMPLETE.json")
        print(
            run.name, "complete", d["optimizer_steps"], "steps", round(d["elapsed_seconds"] / 60, 1), "min"
        )
    elif (run / "progress.json").exists():
        d = read(run / "progress.json")
        # Estimate from recent completed intervals to exclude the first compiler invocation.
        prior = [
            json.loads(line)
            for line in (run / "metrics.jsonl").read_text().splitlines()
            if line.endswith("}")
        ]
        recent = [
            r
            for r in prior
            if 0 < d["step"] - r["step"] <= 500 and r["elapsed_seconds"] < d["elapsed_seconds"]
        ]
        eta = "warming up"
        if recent:
            base = recent[0]
            seconds = (
                (d["steps"] - d["step"])
                * (d["elapsed_seconds"] - base["elapsed_seconds"])
                / (d["step"] - base["step"])
            )
            eta = "%.1f min" % (seconds / 60)
        print(
            run.name,
            d["step"],
            "/",
            d["steps"],
            "ETA",
            eta,
            "loss %.4f" % d["loss"],
            "goal_mae %.4f" % d["task_metrics"]["pusht"][-1],
            "%.1f windows/s" % d["samples_per_second"],
            "peak %.2f GiB" % d["peak_allocated_gib"],
        )
    else:
        print(run.name, "initializing")
for folder in sorted(Path("results").glob("*")):
    if not folder.is_dir():
        continue
    done = []
    for f in sorted(folder.glob("*.json")):
        d = read(f)
        if isinstance(d, dict) and "seeds" in d:
            done.append(f"{f.stem}={sum(i['successes'] for i in d['seeds'])}/300")
    print(folder.name, " ".join(done))
