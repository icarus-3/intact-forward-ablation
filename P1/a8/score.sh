#!/usr/bin/env bash
# Sequentially evaluate a fixed set of already exported checkpoints.
set -euo pipefail
cd "$(dirname "$0")/.."
source p0/env.sh
source a8/env.sh
if [[ "$#" == 0 ]]; then set -- E A H B D F C G; fi
for g in "$@"; do
    [[ "$g" =~ ^[A-H]$ ]]
    test -s "runs/a8/$g/COMPLETE.json"
    date -u
    if ! test -s "results/a8/$g/train/training.json"; then nice -n 6 python a8/collect.py "$g"; fi
    if ! test -s "results/a8/$g/probe.json"; then nice -n 6 python a8/probe.py "$g"; fi
    nice -n 6 python a8/roll.py "$g"
    if ! test -s "results/a8/$g/intent.json"; then nice -n 10 python a8/intent_probe.py "$g"; fi
    nice -n 6 python a8/verify.py --groups "$g"
    date -u
done
