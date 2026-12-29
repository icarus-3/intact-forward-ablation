#!/usr/bin/env bash
# Same paired Direct evaluation with 25 real steps per plan, including earlier training points.
set -euo pipefail
source "$(dirname "$0")/env.sh"
python p0/milestones.py
bash p0/evaluate.sh "$P0_CELL" step0000 step1000 step2000 step3000 step4000 step5000
python p0/check_eval.py "$P0_CELL"
