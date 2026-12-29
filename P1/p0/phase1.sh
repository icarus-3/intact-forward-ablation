#!/usr/bin/env bash
# Run the full baseline and the main control with the original release checkpoint and S3072 trained here.
set -euo pipefail
source "$(dirname "$0")/env.sh"
sha256sum --quiet -c p0/SADL.sha256 p0/SADL-dc19e23.sha256
if [[ ! -f hf/datasets/pusht_expert_train.h5 ]] || ! grep -qs '46300921856 b6ebd9ac94bbe9e383f6e7a9cd92d74e9aa665ea57b758ed3717b0ee7df8d4fb' logs/download-win.log; then
    python p0/get_data.py
fi
sha256sum -c <<'VERIFY'
c6e833a6744c8457dcdff79cde16e199e5f629d1c07c393e0b031e1c5fd8625b  hf/checkpoints/intact/single_task/seed3072/pusht/weights_epoch_1.pt
VERIFY
date -u
python p0/group_split.py
bash p0/evaluate.sh reference direct traced fast pre
python p0/check_eval.py reference
bash p0/run_one.sh 3072
python p0/check_train.py INTACT_PUSHT_S3072
python p0/check_eval.py INTACT_PUSHT_S3072
python p0/benchmark.py --checkpoint runs/INTACT_PUSHT_S3072/exports/pusht --sidecar results/INTACT_PUSHT_S3072/direct_seed0/evaluation.txt.json --dest results/INTACT_PUSHT_S3072/latency.json
