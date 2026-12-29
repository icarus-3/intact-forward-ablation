#!/usr/bin/env bash
# Refresh the portable evidence after all phases. Run from the actual experiment, not in the distributed copy.
set -euo pipefail
source "$(dirname "$0")/env.sh"
all=(reference INTACT_PUSHT_S3072 INTACT_PUSHT_S3073 INTACT_PUSHT_S3072-grouped )
sha256sum --quiet -c p0/SADL.sha256 p0/SADL-dc19e23.sha256
python p0/inspect_cases.py "${all[@]}"
python p0/collect.py --weights "${all[@]}"
python p0/predict.py
python p0/replays.py
python p0/verify.py
