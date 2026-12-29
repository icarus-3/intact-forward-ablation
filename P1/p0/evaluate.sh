#!/usr/bin/env bash
# Official 3 x 100 PushT evaluations, and clearly separated controls.
set -euo pipefail
source "$(dirname "$0")/env.sh"
name=${1:?provide a run name or reference}
shift
if [[ "$name" = reference ]]; then
    ckpt="$P0_OFFICIAL"
else
    ckpt="$P0/runs/$name/exports/pusht"
fi
[[ -f "$ckpt/weights_epoch_1.pt" ]]
outdir="$P0/results/$name"
mkdir -p "$outdir"
common=(--task pusht --data-dir "$P0/hf/datasets" --checkpoint "$ckpt" --seeds 0 1 42 --episodes 100)
if (( $# == 0 )); then set -- direct fast; fi
for test in "$@"; do
    arguments=("${common[@]}")
    out="$outdir/$test.json"
    if [[ -s "$out" ]]; then echo "$out exists"; continue; fi
    date -u
    echo "Evaluating $name $test"
    case "$test" in
        direct) script=(SADL/evaluate.py --planner direct);;
        guard) script=(SADL/evaluate.py --planner guarded_a);;
        pre) script=(SADL-dc19e23/evaluate.py --planner direct);;
        step[0-5]000)
            [[ "$name" = INTACT_PUSHT_S3072 ]]
            snapshot="$P0/runs/$name/snapshots/$test/pusht"
            [[ -f "$snapshot/weights_epoch_1.pt" ]]
            arguments=("${common[@]/$ckpt/$snapshot}")
            script=(p0/eval_variant.py --planner direct --blocks 5);;
        traced) script=(p0/eval_variant.py --planner direct --blocks 5);;
        short) script=(p0/eval_variant.py --planner direct --blocks 1 --first-block);;
        fast) script=(p0/eval_variant.py --planner direct --blocks 1);;
        group25) script=(p0/eval_variant.py --planner direct --blocks 5 --manifest "$P0/grouped/episodes.json");;
        group5) script=(p0/eval_variant.py --planner direct --blocks 1 --manifest "$P0/grouped/episodes.json");;
        group5cold) script=(p0/eval_variant.py --planner direct --blocks 1 --zero-history --manifest "$P0/grouped/episodes.json");;
        group5swap) script=(p0/eval_variant.py --planner direct --blocks 1 --swap-goals --manifest "$P0/grouped/episodes.json");;
        group5origin) script=(p0/eval_variant.py --planner direct --blocks 1 --episode-origin --manifest "$P0/grouped/episodes.json");;
        swap) script=(p0/eval_variant.py --planner direct --blocks 1 --swap-goals);;
        cold) script=(p0/eval_variant.py --planner direct --blocks 1 --zero-history);;
        cold25) script=(p0/eval_variant.py --planner direct --blocks 5 --zero-history);;
        *) echo "Unknown evaluation: $test" >&2; exit 1;;
    esac
    if [[ "$name" = INTACT_PUSHT_S3072 && ( "$test" = traced || "$test" = fast ) ]]; then
        script+=(--frames 0)
    fi
    python "${script[@]}" "${arguments[@]}" --output "$out"
done
