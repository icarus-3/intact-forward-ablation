#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export P2_PORTABLE=1
source p2/env.sh train
python -m dispatch "$@"
