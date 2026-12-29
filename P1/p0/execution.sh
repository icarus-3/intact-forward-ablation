#!/usr/bin/env bash
# Execute one experiment phase in an isolated tmux session, and wait for its exit.
set -eu
source "$(dirname "$0")/env.sh"
name=${1:?select phase1, phase2, heldout, compare, controls or curve}
case "$name" in phase1|phase2|heldout|compare|controls|curve) ;; *) exit 1;; esac
stamp=$(date -u +%Y%m%dT%H%M%S)
log="$P0/logs/$name-$stamp"
key=intact-p0-20261224
command -v tmux >/dev/null
if tmux -L "$key" has-session -t "p0" 2>/dev/null; then
    echo 'A P0 process is already running.'; exit 1
fi
echo "$log"
tmux -L "$key" new-session -d -c "$P0" -s p0 "bash p0/$name.sh > '$log.log' 2>&1; rc=\$?; echo \$rc > '$log.exit'; tmux -L '$key' wait-for -S '$name'"
tmux -L "$key" wait-for "$name" || [[ -s "$log.exit" ]]
tail -n 16 "$log.log"
exit "$(cat "$log.exit")"
