#!/usr/bin/env bash
# One full pass on the training split, followed by 3 x 100 fixed starts per evaluation.
set -euo pipefail
source "$(dirname "$0")/env.sh"
seed=${1:-3072}
cell="INTACT_PUSHT_S$seed"
params=(--seed "$seed")
if [[ "${2:-}" == off ]]; then params+=(--no-sadl); cell+="-noSADL"; fi
[[ -s "$P0/hf/datasets/pusht_expert_train.h5" ]]
echo "Starting $cell at $(date -u)"
log="logs/train-$cell-$(date -u +%Y%m%dT%H%M%S).log"
if [[ "$cell" = INTACT_PUSHT_S3072 ]]; then
    bash p0/fit.sh "${params[@]}" 2>&1 | python p0/milestones.py --capture >"$log"
else
    bash p0/fit.sh "${params[@]}" >"$log" 2>&1
fi
cat "runs/$cell/COMPLETE.json"
if [[ "$cell" == INTACT_PUSHT_S3072 ]]; then
    bash p0/evaluate.sh "$cell" direct fast traced short cold cold25 guard pre
else
    bash p0/evaluate.sh "$cell" direct traced fast
fi
echo "Verified training process exited for $cell at $(date -u)"
