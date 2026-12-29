#!/usr/bin/env bash
# One matched run per factorial cell, in a fixed order. Save everything before advancing.
set -euo pipefail
cd "$(dirname "$0")/.."
source p0/env.sh
sha256sum --quiet -c p0/SADL.sha256
test -f grouped/train.h5
cmp grouped/episodes.json evidence/episodes.json
cmp grouped/episode_groups.npy evidence/episode_groups.npy
mkdir -p runs/a8 results/a8
if [[ "$#" == 0 ]]; then set -- E A H B D F C G; fi
for label in "$@"; do
    [[ "$label" =~ ^[A-H]$ ]]
    case_dir="runs/a8/$label"
    if [[ -f "$case_dir/COMPLETE.json" ]]; then echo "$label already trained";continue;fi
    stamp=$(date -u +%Y%m%dT%H%M%S)
    echo "$stamp starting cell $label"
    log="logs/a8-$label-$stamp.log"
    python a8/fit.py "$label" --workers 9 --mode retain >"$log" 2>&1 || { tail -36 "$log"; exit 1; }
    test -f "$case_dir/COMPLETE.json"
    test -f "$case_dir/audit_1.json"
    date -u
    echo "cell $label completed"
    tail -1 "$case_dir/metrics.jsonl" | cut -c1-226
done
