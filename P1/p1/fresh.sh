#!/usr/bin/env bash
# Create a clean, separate workspace from the unpacked complete P1 archive.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# == 1 ]] || { echo 'Use bash p1/fresh.sh ../intact-p1-fresh' >&2;exit 2; }
out="$1"
mkdir "$out"
mkdir -p "$out/results/p1/robotwin" "$out/robot"
cp -R p0 p1 p1report a8 SADL SADL-dc19e23 evidence model "$out/"
cp -R results/a8 "$out/results/"
cp -R results/p1/runtime "$out/results/p1/"
cp -R robot/expert "$out/robot/"
cp results/p1/robotwin/renderer_check.json "$out/results/p1/robotwin/"
for task in adjust_bottle grab_roller;do
    src="results/p1/robotwin/$task"
    dst="$out/$src"
    mkdir -p "$dst"
    cp -R "$src/scenes" "$src/data" "$src/selection.json" "$src/pilot" "$dst/"
    if test -d "$src/pilotabs";then cp -R "$src/pilotabs" "$dst/";fi
done
echo "New experiment under $out. Uses the recorded development decisions and inputs. No formal P1 checkpoint was copied."
