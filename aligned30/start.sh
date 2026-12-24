#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export SODA_HOME="${SODA_HOME:-$PWD/.soda-screen30}"
export YOLO_CONFIG_DIR="$SODA_HOME/ultralytics"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}" CUDA_DEVICE_ORDER=PCI_BUS_ID
if [[ -z "$CUDA_VISIBLE_DEVICES" || "$CUDA_VISIBLE_DEVICES" == *,* ]];then echo 'Select one card'; exit 2;fi
mkdir -p "$YOLO_CONFIG_DIR"
if [[ "${1:-}" == batch ]]; then
    shift
    exec "${PYTHON:-python}" -B -u -m aligned30.batch "$@"
fi
exec "${PYTHON:-python}" -B -u -m aligned30.queue "$@"
