#!/usr/bin/env bash
# Full cold reproduction on a single NVIDIA GPU. Includes the separate small speed test.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -e SHA256SUMS ]]; then
    echo 'Use bash a8/reproduce.sh NEW_DIRECTORY for a separate run. The current directory contains verified results.'
    exit 1
fi
bash p0/prepare.sh
source p0/env.sh
# Make the large transient cache private to the current experiment unless the caller selected a location.
export A8_CACHE="${A8_CACHE:-$P0/.cache/a8-experiment}"
python p0/group_split.py
bash a8/benchmark.sh
(
    source a8/env.sh
    python a8/cases.py
    python a8/shapes.py
    python a8/shapes.py --verify
    python a8/views.py --pack
    python a8/probe_input.py
    python a8/intent_probe.py prepare
    python a8/response_data.py
    python a8/overlap.py
    python p0/eval_variant.py --blocks 1 --first-block --manifest "$P0/grouped/episodes.json" --task pusht --planner direct --data-dir "$P0/hf/datasets" --checkpoint "$P0/model/pusht" --seeds 0 --episodes 100 --output "$P0/results/a8_anchor/anchor.json"
    python a8/roll.py anchor
    cp results/a8_anchor/anchor_seed0/trace.npz results/a8/protocol/anchor-trace.npz
    python a8/verify.py --groups
)
bash a8/run.sh
bash a8/score.sh
source a8/env.sh
for g in E A H B D F C G; do
    python a8/physics_audit.py "$g"
done
python a8/analyze.py
python a8/replay.py
python a8/check_tables.py
