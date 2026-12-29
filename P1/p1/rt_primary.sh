#!/usr/bin/env bash
# Input is the development result, immutable before any test is launched.
set -euo pipefail
cd "$(dirname "$0")/.."
source p0/env.sh
task=$1
[[ "$task" == adjust_bottle || "$task" == grab_roller ]]
lock=results/p1/robotwin/$task/selection.json
test -s "$lock"
kind=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["kind"])' "$lock")
batch=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["batch"])' "$lock")
steps=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["steps"])' "$lock")
sha256sum "$lock"
for seed in 3072 3073 3074;do
    bash p1/rt_pair.sh "$task" clean "$seed" "$kind" "$batch" "$steps"
done
