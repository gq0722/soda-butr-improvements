#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"

usage() {
  cat <<'EOF'
Usage:
  bash run_server_b_ablation.sh <E1|E2|E3> [--smoke] [extra yolo11_soda.py args...]

Ablation ladder (all share seed=41, 100 epochs, identical cross-tile eval protocol):
  E1 : YOLO11s (800) + RFS (t=0.25) + sliver filter (ratio>=0.25, side>=2px)
  E2 : YOLO11s-P2-SODA (P2/P3/P4, no P5, 800) + RFS + sliver filter   [Recommended 1st run]
  E3 : YOLO11s-P2-SODA (P2/P3/P4, no P5, 1152) + RFS + sliver filter  [Full high-res model]

Environment overrides:
  SODA_IMAGES      Path to Images.zip (default: $PWD/Images.zip)
  SODA_REUSE_CACHE Existing tile cache with tiles/train_meta.json to symlink JPEGs (auto-detects $PWD/yolo_soda_cache)
  SODA_DEVICE      CUDA devices for training (default: 0,1; smoke uses 0)
  SODA_EPOCHS      Training epochs (default: 100)
  SODA_SEED        Random seed (default: 41)
  SODA_BATCH       Total batch size across GPUs (defaults: E1=64, E2=32, E3=16)
EOF
}

if [[ $# -lt 1 ]]; then
  usage
  exit 1
fi

exp="$1"
shift
smoke=0
if [[ "${1:-}" == "--smoke" ]]; then
  smoke=1
  shift
fi

py=${PYTHON:-python3}
if [[ -x venv/bin/python ]]; then
  python=venv/bin/python
else
  python="$py"
fi

images=${SODA_IMAGES:-"$PWD/Images.zip"}
labels=${SODA_LABELS:-"$PWD/labels.zip"}
seed=${SODA_SEED:-41}
epochs=${SODA_EPOCHS:-100}
device=${SODA_DEVICE:-"0,1"}
rfs_json="$PWD/configs/rfs_train_t025.json"

reuse_cache="${SODA_REUSE_CACHE:-}"
if [[ -z "$reuse_cache" && -f "$PWD/yolo_soda_cache/tiles/train_meta.json" ]]; then
  reuse_cache="$PWD/yolo_soda_cache"
fi

case "$exp" in
  E1)
    model="yolo11s.pt"
    pretrained="yolo11s.pt"
    imgsz=800
    default_batch=64
    tag="e1_rfs_sliver_800"
    ;;
  E2)
    model="$PWD/configs/models/yolo11s-p2-soda.yaml"
    pretrained="yolo11s.pt"
    imgsz=800
    default_batch=32
    tag="e2_p2_rfs_sliver_800"
    ;;
  E3)
    model="$PWD/configs/models/yolo11s-p2-soda.yaml"
    pretrained="yolo11s.pt"
    imgsz=1152
    default_batch=16
    tag="e3_p2_rfs_sliver_1152"
    ;;
  *)
    echo "Unknown experiment: $exp (expected E1, E2, or E3)" >&2
    usage
    exit 1
    ;;
esac

batch=${SODA_BATCH:-$default_batch}
cache="$PWD/cache-${tag}"
project="$PWD/runs/ablation_${tag}"
run_name="seed${seed}"
eval_out="$PWD/runs/eval_${tag}/seed${seed}"
extra_smoke=()

if [[ "$smoke" == "1" ]]; then
  cache="$PWD/cache-smoke-${tag}"
  project="$PWD/runs/smoke_${tag}"
  eval_out="$PWD/runs/smoke_eval_${tag}/seed${seed}"
  epochs=1
  device="0"
  batch=2
  reuse_cache=""
  extra_smoke=(--max-train 8 --max-val 4 --workers 1)
fi

prep_args=(
  --stage prepare
  --images "$images"
  --labels "$labels"
  --cache "$cache"
  --seed "$seed"
  --rfs-json "$rfs_json"
  --min-retained-ratio 0.25
  --min-box-px 2.0
)
if [[ -n "$reuse_cache" ]]; then
  echo "Reusing tile JPEGs from: $reuse_cache"
  prep_args+=(--reuse-images-from "$reuse_cache")
fi

echo "=== [$exp / $tag] Step 1/3: Prepare labels & RFS train.txt ==="
"$python" -u yolo11_soda.py "${prep_args[@]}" "${extra_smoke[@]}" "$@"

echo "=== [$exp / $tag] Step 2/3: Train ($model, imgsz=$imgsz, batch=$batch, device=$device, epochs=$epochs) ==="
"$python" -u yolo11_soda.py \
  --stage train \
  --cache "$cache" \
  --model "$model" \
  --pretrained "$pretrained" \
  --imgsz "$imgsz" \
  --epochs "$epochs" \
  --batch "$batch" \
  --device "$device" \
  --seed "$seed" \
  --project "$project" \
  --name "$run_name" \
  "${extra_smoke[@]}" "$@"

best_weights="$project/$run_name/weights/best.pt"
last_weights="$project/$run_name/weights/last.pt"

echo "=== [$exp / $tag] Step 3/3: Eval & Diagnostics ($best_weights) ==="
"$python" -u yolo11_soda.py \
  --stage eval \
  --images "$images" \
  --labels "$labels" \
  --cache "$cache" \
  --model "$model" \
  --imgsz "$imgsz" \
  --device "$device" \
  --weights "$best_weights" \
  --output "$eval_out" \
  --export-coco \
  "${extra_smoke[@]}" "$@"

"$python" -u diagnose_predictions.py \
  --labels "$labels" \
  --images "$images" \
  --run "$eval_out" \
  --out "$eval_out/diagnostics_AV.json"

if [[ "${SODA_YOLO_EVAL_LAST:-1}" == "1" && -f "$last_weights" && "$smoke" == "0" ]]; then
  "$python" -u yolo11_soda.py \
    --stage eval \
    --images "$images" \
    --labels "$labels" \
    --cache "$cache" \
    --model "$model" \
    --imgsz "$imgsz" \
    --device "$device" \
    --weights "$last_weights" \
    --output "${eval_out}_last" \
    --export-coco "$@"
fi

echo "=== [$exp / $tag] DONE: $eval_out/metrics.json ==="
