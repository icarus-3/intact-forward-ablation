#!/usr/bin/env bash
# Run from a fresh copy with the vendor's Python 3.12 / PyTorch 2.9.1 cu128 active.
set -euo pipefail
cd "$(dirname "$0")/.."
export P2_PORTABLE=1
cards=${1:-4}
mode=${2:-all}
[[ "$mode" == all || "$mode" == train ]]
[[ "$cards" =~ ^[1-9][0-9]*$ ]]
if [[ "$mode" == all && ! -x runtime/bin/python ]]; then
  echo 'Only the training package is present. Use bash p2/preflight.sh '"$cards"' train or extract the complete package in a fresh directory.' >&2
  exit 2
fi
if [[ -e MANIFEST.sha256 ]];then
  sha256sum --check --quiet MANIFEST.sha256
fi
(
 source p2/env.sh train
 python -m check_env train --cards "$cards"
)
if [[ "$mode" == all ]];then
 (source p2/env.sh sim; python -m check_env sim)
fi
(
 source p2/env.sh train
 for c in B D;do python -m train_bd startup_"$c" s1 "$c" 3072 --steps 5;done
 python -m train_base startup_ACT act relative 3072 --pretrained --steps 5
 python -m train_base startup_DP diffusion relative 3072 --steps 5
)
if [[ "$mode" == all ]];then
 (source p2/env.sh sim; python -m check_env transfer)
fi
echo "P2 $mode preflight passed on $cards device(s)"
