#!/usr/bin/env bash
# Bound this trainer's file cache on a shared WSL desktop. No global configuration is changed.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cmd=("$P0/.venv/bin/python" "$P0/p0/train.py" "$@")
if [[ "${P0_TRAIN_SCOPE:-auto}" != off ]] && grep -qi microsoft /proc/sys/kernel/osrelease &&
        command -v systemd-run >/dev/null &&
        systemd-run --user --scope --quiet -p MemoryHigh=17G -p MemorySwapMax=4G true </dev/null 2>/dev/null; then
    echo "WSL trainer isolation: MemoryHigh=17G MemorySwapMax=4G"
    exec systemd-run --user --scope --quiet -p MemoryHigh=17G -p MemorySwapMax=4G "${cmd[@]}"
fi
exec "${cmd[@]}"
