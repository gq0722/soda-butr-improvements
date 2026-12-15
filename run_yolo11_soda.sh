#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"

py=${PYTHON:-python3}
if [[ ! -x venv/bin/python ]]; then
  "$py" -m venv --system-site-packages venv
fi
python=venv/bin/python
if ! "$python" -c "import ultralytics" >/dev/null 2>&1; then
  "$python" -m pip install ultralytics
fi

cache=${SODA_YOLO_CACHE:-"$PWD/yolo_soda_cache"}
out=${SODA_YOLO_OUT:-"$PWD/runs/yolo11s-geometry"}
seed=${SODA_YOLO_SEED:-41}
images=${SODA_IMAGES:-"$PWD/Images.zip"}
labels=${SODA_LABELS:-"$PWD/labels.zip"}
rfs_json=${SODA_YOLO_RFS_JSON:-""}
min_retained=${SODA_YOLO_MIN_RETAINED:-"0.0"}
min_box_px=${SODA_YOLO_MIN_BOX_PX:-"0.0"}
imgsz=${SODA_YOLO_IMGSZ:-"800"}

prep_args=(
  --images "$images"
  --labels "$labels"
  --cache "$cache"
  --seed "$seed"
  --min-retained-ratio "$min_retained"
  --min-box-px "$min_box_px"
)
if [[ -n "$rfs_json" ]]; then
  prep_args+=(--rfs-json "$rfs_json")
fi

"$python" -u yolo11_soda.py --stage prepare "${prep_args[@]}" "$@"
"$python" -u yolo11_soda.py --stage train --cache "$cache" --seed "$seed" --imgsz "$imgsz" --name "seed$seed" --project "$PWD/runs/yolo11s" "$@"

weights=${SODA_YOLO_WEIGHTS:-"$PWD/runs/yolo11s/seed$seed/weights/best.pt"}
"$python" -u yolo11_soda.py --stage eval --images "$images" --labels "$labels" --cache "$cache" --imgsz "$imgsz" --weights "$weights" --output "$out/seed$seed" --export-coco "$@"
"$python" -u diagnose_predictions.py --labels "$labels" --images "$images" --run "$out/seed$seed" --out "$out/seed$seed/diagnostics_AV.json"

last_weights="$PWD/runs/yolo11s/seed$seed/weights/last.pt"
if [[ "${SODA_YOLO_EVAL_LAST:-1}" == "1" && -f "$last_weights" && "$last_weights" != "$weights" ]]; then
  "$python" -u yolo11_soda.py --stage eval --images "$images" --labels "$labels" --cache "$cache" --imgsz "$imgsz" --weights "$last_weights" --output "$out/seed${seed}_last" --export-coco "$@"
fi
