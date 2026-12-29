#!/usr/bin/env bash
# Goal-image negative controls. Reuse the same scoring states, reset, history and replanning cadence.
set -euo pipefail
source "$(dirname "$0")/env.sh"
base=INTACT_PUSHT_S3072
bash p0/evaluate.sh "$base" swap group5origin
python p0/check_eval.py "$base"
bash p0/evaluate.sh "$base-grouped" group5swap group5origin
python p0/check_eval.py "$base-grouped"
