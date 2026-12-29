#!/usr/bin/env bash
# Limit interpreter lifetime to small batches of SAPIEN scenes.
set -euo pipefail
cd "$(dirname "$0")/.."
task=$1;exp=$2;cells=$3;split=$4
[[ $split =~ ^(dev|test|held|approach|pinch)$ ]]
case "$split" in
    dev) n=8 ;;
    test) n=50 ;;
    *) n=10 ;;
esac
source p1/rt_env.sh
LO=${5:-0}
HI=${6:-$n}
STRIDE=${7:-1}
(( LO < HI && LO >= 0 && HI <= n && STRIDE >= 1 ))
for ((i=LO; i<HI; i+=5*STRIDE)); do
    j=$(( i+5*STRIDE ))
    if ((j>HI)); then j=$HI;fi
    nice -n 8 python -m rt_roll "$task" "$exp" "$cells" "$split" --lo "$i" --hi "$j" --stride "$STRIDE"
done
