#!/usr/bin/env bash
# source from any directory
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT/robot/RoboTwin"
ulimit -c 0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export LP_NUM_THREADS=${LP_NUM_THREADS:-3}
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
export PYTHONPATH="$ROOT/robot/render3:$ROOT/p1:$PWD"
export PATH="$ROOT/robot/.venv/bin:$PATH"
export CUDA_VISIBLE_DEVICES=""
export PYTHONUNBUFFERED=1
