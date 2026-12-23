#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export SODA_HOME="${SODA_HOME:-$PWD/.soda-screen30}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
py="${PYTHON:-python}"
case "${1:-run}" in
  check)
    "$py" -B -m unittest -v soda_formal.test_adaptive soda_formal.test_worker soda_formal.test_g3m
    "$py" -B -m soda_formal.checks
    "$py" -B -c 'from soda_formal.data import manifests; from soda_formal.train import LABELS; _, ids=manifests(LABELS); print("screen30 / fastdev",len(ids["screen30"]),len(ids["fastdev"]))'
    exit 0 ;;
  run) set -- ;;
  g3m) set -- --g3m ;;
  prepare) set -- --prepare-only ;;
  *) echo 'usage: bash soda_formal/start.sh [check|prepare|run|g3m]' >&2;exit 2 ;;
esac
if [[ -z "$CUDA_VISIBLE_DEVICES" || "$CUDA_VISIBLE_DEVICES" == *,* ]];then echo 'Select one visible GPU.' >&2;exit 2;fi
mkdir -p "$SODA_HOME/worker42"
exec "$py" -B -u -m soda_formal.queue "$@"
