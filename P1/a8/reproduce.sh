#!/usr/bin/env bash
# Copy code and the small reference records into a clean folder. Never overwrite the evidence.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "$#" -eq 1 ]]; then
    root="$1"
    mkdir "$root"
else
    root=$(mktemp -d "../new-pusht-a8.XXXXXX")
fi
cp -R SADL SADL-dc19e23 p0 a8 evidence model "$root/"
cd "$root"
echo "Fresh experiment in $(pwd)"
echo 'Use bash a8/full.sh here to train. Set P0_PACKED_CACHE or A8_CACHE before running if needed.'
