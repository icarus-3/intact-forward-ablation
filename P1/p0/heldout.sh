#!/usr/bin/env bash
# Extra within-task test, independent of standard results. Write a disjoint view, train on its training groups only.
set -euo pipefail
source "$(dirname "$0")/env.sh"
python p0/group_split.py
name=INTACT_PUSHT_S3072-grouped
bash p0/fit.sh --seed 3072 --grouped >"logs/train-$name-$(date -u +%Y%m%dT%H%M%S).log" 2>&1
python p0/check_train.py "$name"
for cell in "$name" INTACT_PUSHT_S3072; do
    bash p0/evaluate.sh "$cell" group25 group5 group5cold
    python p0/check_eval.py "$cell"
done
