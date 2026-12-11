#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
py=${PYTHON:-python3}
if [[ ! -x venv/bin/python ]]; then "$py" -m venv --system-site-packages venv; fi
python=venv/bin/python
"$python" -m pip install --upgrade ultralytics
cache=${SODA_YOLO_CACHE:-"$PWD/yolo_soda_cache"}
out=${SODA_YOLO_OUT:-"$PWD/runs/yolo11s-geometry"}
seed=${SODA_YOLO_SEED:-41}
"$python" -u yolo11_soda.py --stage prepare --cache "$cache" "$@"
"$python" -u yolo11_soda.py --stage train --cache "$cache" --seed "$seed" --name "seed$seed" --project "$PWD/runs/yolo11s" "$@"
weights=${SODA_YOLO_WEIGHTS:-"$PWD/runs/yolo11s/seed$seed/weights/best.pt"}
"$python" -u yolo11_soda.py --stage eval --cache "$cache" --weights "$weights" --output "$out/seed$seed" "$@"

