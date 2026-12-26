#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
case "${1:-}" in
  check) exec "${PYTHON:-python}" -B -u -m pilot.checks ;;
  report) shift; exec "${PYTHON:-python}" -B -u -m pilot.report "$@" ;;
  compare) shift; exec "${PYTHON:-python}" -B -u -m pilot.compare "$@" ;;
  probe|run)
    if [[ -z "$CUDA_VISIBLE_DEVICES" || "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
      echo 'Choose one idle GPU' >&2
      exit 2
    fi ;;
esac
exec "${PYTHON:-python}" -B -u -m pilot.run "$@"
