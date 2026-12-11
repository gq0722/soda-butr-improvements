#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"

output=${SODA_OUT:-"$PWD/runs/geometry-sweep-270783"}
images=${SODA_IMAGES:-"$PWD/Images.zip"}
prior=${SODA_PRIOR_GEOMETRY-"$PWD/runs/geometry-270783"}
samples=${SODA_BOOTSTRAP_SAMPLES:-300}
python=venv/bin/python

SODA_OUT="$output" bash run_soda_improvements.sh --geometry-sweep "$@"
"$python" -u bootstrap_al.py --run "$output" --images "$images" --samples "$samples" --diagnostics \
  --compare M:A V:A V2:A V4:A S:A P:A V2:V V4:V S:V P:V

if [[ -z "$prior" || "$prior" == "$output" ]]; then
  exit 0
fi
if [[ -f "$prior/metrics.json" && -d "$prior/predictions" ]]; then
  "$python" -u bootstrap_al.py --run "$prior" --images "$images" --samples "$samples" --diagnostics --compare V:A
else
  echo "Previous per-image predictions unavailable at $prior; this run already includes V vs A."
fi
