#!/usr/bin/env bash
set -euo pipefail
r=$(cd "$(dirname "$0")/.." && pwd)
export NODEVICE_SELECT=1 VK_LOADER_LAYERS_DISABLE="~implicit~"
export PYTHONHOME="$r/sim" PYTHONNOUSERSITE=1
export VK_ICD_FILENAMES="$r/lvp.json" __EGL_VENDOR_LIBRARY_FILENAMES="$r/egl.json"
export LD_LIBRARY_PATH="$r/vk"
unset PYTHONSTARTUP
exec "$r/syslib/ld-linux-x86-64.so.2" --inhibit-cache --library-path "$r/syslib:$r/sim/lib" "$r/sim/bin/python3.10" "$@"
