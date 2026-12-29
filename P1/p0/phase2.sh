#!/usr/bin/env bash
# Other seeds use the same 300 starts. This changes only the training seed.
set -euo pipefail
source "$(dirname "$0")/env.sh"
if [[ "$#" -eq 0 ]]; then set -- 3073; fi
for seed in "$@"; do
    [[ "$seed" = 3073 || "$seed" = 3074 ]]
    name="INTACT_PUSHT_S$seed"
    bash p0/run_one.sh "$seed"
    bash p0/evaluate.sh "$name" pre cold guard
    if [[ "$seed" = 3074 ]]; then
        bash p0/evaluate.sh "$name" short
        python p0/benchmark.py --checkpoint "runs/$name/exports/pusht" \
            --sidecar "results/$name/direct_seed0/evaluation.txt.json" --dest "results/$name/latency.json"
    fi
    python p0/check_train.py "$name"
    python p0/check_eval.py "$name"
done
