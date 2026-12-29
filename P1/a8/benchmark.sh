#!/usr/bin/env bash
# Recreate the three short, non-scored throughput runs on the same 48 training episodes.
set -euo pipefail
cd "$(dirname "$0")/.."
source p0/env.sh
python p0/smoke_data.py
for workers in 5 9; do
  bash p0/fit.sh --smoke --seed 3074 --workers "$workers" --tag="-w$workers"
done
python a8/memory_mode.py
python a8/speed.py
