#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}" CUDA_DEVICE_ORDER=PCI_BUS_ID
if [[ "${1:-}" == check ]]; then
  exec "${PYTHON:-python}" -B -m unittest follow30.test_queue
fi
if [[ "${1:-}" != --plan ]]; then
  : "${SODA_HOME:?Set SODA_HOME to the original aligned30 data directory}"
  export SODA_HOME="$(realpath "$SODA_HOME")"
  test -d "$SODA_HOME/aligned30/seed42" || { echo 'Missing original aligned30/seed42'; exit 2; }
  if [[ -z "$CUDA_VISIBLE_DEVICES" || "$CUDA_VISIBLE_DEVICES" == *,* ]]; then echo 'Select one card'; exit 2; fi
fi
exec "${PYTHON:-python}" -B -u -m follow30.run "$@"
