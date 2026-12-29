#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
case "${1:-}" in
  check) exec "${PYTHON:-python}" -B -m unittest -v diagnose.test_replay ;;
  run) shift; exec "${PYTHON:-python}" -B -u -m diagnose.run "$@" ;;
  *) echo 'Usage: bash diagnose/start.sh check | run --source /path/to/seed42-m8 [--out PATH]'; exit 2 ;;
esac
