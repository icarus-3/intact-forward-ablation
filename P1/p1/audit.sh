#!/usr/bin/env bash
# The archived reports, tables and source records stay untouched.
set -euo pipefail
cd "$(dirname "$0")/.."
base=$PWD
case "${1:-}" in ""|--tables-only) ;; *) echo "Use bash p1/audit.sh [--tables-only]" >&2;exit 2;;esac
if [[ "${1:-}" != --tables-only ]];then
    python p1/integrity.py .
fi
tmp=$(mktemp -d "../p1-check.XXXXXX")
out=$(cd "$tmp" && pwd)
echo "New tables in $out/results/p1/summary"
mkdir -p "$out/results/p1/media" "$out/robot"
cp -R a8 p1 p1report "$out/"
ln -s "$base/robot/expert" "$out/robot/expert"
ln -s "$base/results/a8" "$out/results/a8"
ln -s "$base/SADL" "$out/SADL"
ln -s "$base/evidence" "$out/evidence"
for item in 3073 3074 baseline frozen frozen_h readout robotwin sanity transfer runtime media/3072 media/3073 media/3074;do
    ln -s "$base/results/p1/$item" "$out/results/p1/$item"
done
cd "$out"
bash p1/recount.sh all
python p1/compare.py "$base/results/p1/summary" results/p1/summary
echo "Checked offline report $out/INTACT-P1-checked.html"
