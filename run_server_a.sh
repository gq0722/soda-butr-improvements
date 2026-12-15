#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"

base=${SODA_BASE:-"/root/autodl-tmp/soda_butr_20261207"}
ckpt=${SODA_CHECKPOINT:-"$base/full_baseline/last.pth"}
export SODA_IMAGES=${SODA_IMAGES:-"$base/Images.zip"}
export SODA_PRIOR_GEOMETRY=""
export SODA_BOOTSTRAP_SAMPLES=${SODA_BOOTSTRAP_SAMPLES:-1000}

expected_ckpt_sha="40f104e55022a8513714d41084ed5011257a49c6da0b69f7c437b6f85ba10484"
if [[ "${SODA_SKIP_CKPT_SHA:-0}" != "1" ]]; then
  echo "$expected_ckpt_sha  $ckpt" | sha256sum -c -
fi

if [[ "${1:-}" == "--smoke" ]]; then
  shift
  out=${SODA_OUT:-"$PWD/runs/check-557184"}
  SODA_OUT="$out" bash run_geometry_sweep.sh --checkpoint "$ckpt" --val-images 32 "$@"
  venv/bin/python -u diagnose_predictions.py --labels labels.zip --images "$SODA_IMAGES" --run "$out" --out "$out/diagnostics_AV.json" --export-coco
  exit 0
fi

out=${SODA_OUT:-"$PWD/runs/geometry-sweep-557184"}
SODA_OUT="$out" bash run_geometry_sweep.sh --checkpoint "$ckpt" "$@"
venv/bin/python -u diagnose_predictions.py --labels labels.zip --images "$SODA_IMAGES" --run "$out" --out "$out/diagnostics_AV.json" --export-coco
