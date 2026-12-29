#!/usr/bin/env bash
# Finite set of previously specified training and assessment runs.
set -euo pipefail
cd "$(dirname "$0")/.."
source p0/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [ "$#" = 0 ]; then set -- 3072B 3072D 3073D 3073B 3074B 3074D; fi
for cell in "$@"; do
    [[ $cell =~ ^307[234][BD]$ ]]
    until [ -s ".cache/p1/cls/$cell.json" ]; do sleep 30; done
    for branch in frozen frozen_h; do
        tests=novel
        if [ "$branch" = frozen ]; then tests='novel cold standard short elbow far'; fi
        echo "REFITTING $cell $branch $(date -u +%s)"
        bash p1/side.sh python p1/frozen.py "$cell" --mode "$branch"
        echo "CHECKING $cell $branch $(date -u +%s)"
        TESTS="$tests" bash p1/side.sh bash p1/evaluate.sh "$branch" "$cell"
        echo "FINISHED $cell $branch $(date -u +%s)"
    done
done
