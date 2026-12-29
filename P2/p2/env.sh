#!/usr/bin/env bash
# Source in a separate shell on Linux/WSL. Leave the caller's GPU assignment intact.
export BASE2="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BASE2"
export PYTHONPATH="$BASE2/p2:$BASE2/p1"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export WANDB_MODE=disabled HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TORCH_HOME="$BASE2/.cache/p2/torch" MPLCONFIGDIR="$BASE2/.cache/p2/mpl"
ulimit -c 0
export PYTHONNOUSERSITE=1
if [[ "${P2_PORTABLE:-0}" = 1 ]];then
 if [[ "${1:-train}" = sim ]];then
    export CUDA_VISIBLE_DEVICES="" LP_NUM_THREADS=${LP_NUM_THREADS:-2}
    export PYTHONPATH="$PYTHONPATH:$BASE2/robot/RoboTwin"
    export PATH="$BASE2/runtime/bin:$PATH"
    test -x "$BASE2/runtime/bin/python" || return 2
    export SIM_PY_EXEC="$BASE2/runtime/bin/python"
    cd "$BASE2/robot/RoboTwin"
 else
    export PYTHONPATH="$PYTHONPATH:$BASE2/runtime/train"
    test -d "$BASE2/runtime/train" || return 2
 fi
elif [[ "${1:-train}" = sim ]]; then
 export CUDA_VISIBLE_DEVICES="" LP_NUM_THREADS=${LP_NUM_THREADS:-2}
 export PYTHONPATH="$PYTHONPATH:$BASE2/robot/render3:$BASE2/robot/RoboTwin"
 export PATH="$BASE2/robot/.venv/bin:$PATH"
 export VK_ICD_FILENAMES=${P2_ICD:-/usr/share/vulkan/icd.d/lvp_icd.json}
 export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
 cd "$BASE2/robot/RoboTwin"
else
 export PATH="$BASE2/.venv/bin:$PATH"
fi
