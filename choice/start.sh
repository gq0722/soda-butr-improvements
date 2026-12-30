#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
case "${1:-}" in
  fast) shift; exec "${PYTHON:-python}" -B -u -m choice.prefetch all "$@" ;;
  check) exec "${PYTHON:-python}" -B -u -m unittest -v choice.tests ;;
  pair|probe|all|report) exec "${PYTHON:-python}" -B -u -m choice.chain "$@" ;;
  *) echo 'Usage: bash choice/start.sh check | pair|probe|all|fast|report --diag DIR [--pilot DIR] [--out DIR] [--push]' >&2; exit 2 ;;
esac
