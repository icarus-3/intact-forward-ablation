#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source p0/env.sh
sha256sum --quiet -c p0/SADL.sha256
mkdir -p runs/p1 logs/p1
if [ "$#" -eq 0 ]; then set -- 3073B 3073D 3073E 3074E 3074D 3074B; fi
for cell in "$@"; do
    [[ "$cell" =~ ^307[34][A-H]$ ]]
    seed=${cell:0:4}
    group=${cell:4}
    if [ -s "runs/p1/$seed/$group/COMPLETE.json" ]; then
        echo "Done $cell"; continue
    fi
    stamp=$(date -u +%Y%m%dT%H%M%S)
    out="logs/p1/train-$cell-$stamp.log"
    echo "Starting $cell $stamp $out"
    python p1/paired.py "$seed" "$group" > "$out" 2>&1 || { tail -32 "$out";exit 1; }
    test -f "runs/p1/$seed/$group/COMPLETE.json"
    echo "Complete $cell $(date -u +%Y%m%dT%H%M%S)"
done
