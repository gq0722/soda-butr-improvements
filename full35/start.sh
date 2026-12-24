#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export SODA_HOME="${SODA_HOME:-$PWD/.soda-screen30}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}" CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
if [[ -z "$CUDA_VISIBLE_DEVICES" || "$CUDA_VISIBLE_DEVICES" == *,* ]]; then echo 'Select one card'; exit 2; fi
if [[ "${1:-}" == check ]]; then
  exec "${PYTHON:-python}" -B -m unittest full35.test_full
fi
if [[ "${1:-}" == --sync-only ]]; then
  exec "${PYTHON:-python}" -B -u -m full35.run "$@"
fi
export FULL35_LAUNCH="$(date +%s)"
exec timeout -k 30s 125970s "${PYTHON:-python}" -B -u -m full35.run "$@"
