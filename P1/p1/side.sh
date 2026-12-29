#!/usr/bin/env bash
# Run one foreground experiment at a time alongside the primary GPU job.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs/p1
exec 8>logs/p1/side.lock
flock 8
# The first six jobs have their own evaluation stream, already running.
# Avoid entering if the next checkpoint for that stream is due soon.
if [[ -e logs/p1/score1.sh ]]; then
    while [[ ! -e logs/p1/score1.exit ]];do
        if python - <<'PY'
import json
from pathlib import Path
log=Path("logs/p1/score1.out").read_text()
for name in ("3073B","3073D","3073E","3074E","3074D","3074B"):
    if "Verified joint "+name+" " in log:
        continue
    tr=Path("runs/p1")/name[:4]/name[4]
    path=tr/"metrics.jsonl"
    if (tr/"COMPLETE.json").is_file():
        raise SystemExit(1)
    if not path.is_file() or not path.stat().st_size:
        raise SystemExit(0)
    last=json.loads(path.read_text().splitlines()[-1])
    raise SystemExit(int(last["step"]>4250))
PY
        then break; fi
        sleep 20
    done
fi
"$@"
