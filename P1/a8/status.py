from design import TRAIN, ORDER, STEPS, read
import json
import statistics
from datetime import datetime, timezone, timedelta
import time

done = []
active = False
left = len(ORDER) * STEPS
for g in ORDER:
    d = TRAIN / g
    if not (d / "metrics.jsonl").is_file():
        if (d / "contract.json").exists():
            print(g, "initializing")
        continue
    logs = [json.loads(l) for l in (d / "metrics.jsonl").read_text().splitlines()]
    r = logs[-1]
    t = read(d / "COMPLETE.json")["elapsed_seconds"] if (d / "COMPLETE.json").is_file() else None
    steps = r["step"]
    rates = [
        (b["elapsed_seconds"] - a["elapsed_seconds"]) / (b["step"] - a["step"])
        for a, b in zip(logs, logs[1:])
        if b["step"] - a["step"] >= 30
    ]
    recent = statistics.median(rates[-8:]) if rates else 0.28
    left -= steps
    if t:
        done.append(t / STEPS)
    else:
        active = recent
    print(
        g,
        steps,
        "of",
        STEPS,
        round(t or r["elapsed_seconds"]),
        "s",
        round(recent, 3),
        "s/step",
        "goal MAE",
        round(r["task_metrics"]["pusht"][-1], 4),
        "done" if t else f"updated {round(time.time() - (d / 'metrics.jsonl').stat().st_mtime)}s ago",
    )
if left:
    per = active or (statistics.mean(done) if done else 0.28)
    remain = left * per + (len(ORDER) - len(done)) * 60
    print(
        "Training ETA UTC",
        (datetime.now(timezone.utc) + timedelta(seconds=remain)).strftime("%H:%M:%S"),
        round(remain / 60, 1),
        "min, excluding evaluations",
    )
