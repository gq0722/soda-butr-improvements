#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"

usage() {
  cat <<'EOF'
Usage:
  bash run_server_b_fbrt.sh <F0|F1|F2> [--smoke] [extra fbrt_soda.py args...]

Isolated FBRT-YOLO (AAAI 2025, galaxy-oss/FCM) experiments on SODA-D:
  F0 : FBRT-YOLO-s (800) pure baseline (raw tile labels, no RFS)
  F1 : FBRT-YOLO-s (800) + RFS (t=0.25) + sliver filter (ratio>=0.25, side>=2px)
  F2 : FBRT-YOLO-s (1152) + RFS + sliver filter  [High-resolution comparison]

Isolation guarantee:
  - Clones official galaxy-oss/FCM into third_party/FBRT-YOLO (gitignored).
  - Uses dedicated venv-fbrt/ so YOLO11s's venv/ (ultralytics>=8.3) is never touched.
  - Reuses existing Server B tile JPEGs via --reuse-images-from (zero extra JPEG disk).

Environment overrides:
  SODA_IMAGES      Path to Images.zip (default: $PWD/Images.zip)
  SODA_REUSE_CACHE Existing tile cache with tiles/train_meta.json (auto-detects $PWD/yolo_soda_cache)
  SODA_DEVICE      CUDA devices for training (default: 0,1; smoke uses 0)
  SODA_EPOCHS      Training epochs (default: 150, FBRT trains from scratch unless SODA_FBRT_INIT is set)
  SODA_FBRT_INIT   Optional pretrained FBRT .pt checkpoint path
  SODA_SEED        Random seed (default: 41)
  SODA_BATCH       Total batch size across GPUs (defaults: F0/F1=32, F2=16)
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

export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
fbrt_repo="$PWD/third_party/FBRT-YOLO"
if [[ ! -d "$fbrt_repo/ultralytics" ]]; then
  mkdir -p "$PWD/third_party"
  git clone --depth 1 https://github.com/galaxy-oss/FCM.git "$fbrt_repo"
fi

py=${PYTHON:-python3}
if [[ ! -x "$PWD/venv-fbrt/bin/python" ]]; then
  "$py" -m venv --system-site-packages "$PWD/venv-fbrt"
fi
python="$PWD/venv-fbrt/bin/python"
if ! "$python" -c "import einops, yaml, cv2, pycocotools" >/dev/null 2>&1; then
  "$python" -m pip install --no-cache-dir einops pyyaml opencv-python-headless scipy tqdm psutil matplotlib pycocotools
fi
export PYTHONPATH="$fbrt_repo:${PYTHONPATH:-}"

images=${SODA_IMAGES:-"$PWD/Images.zip"}
labels=${SODA_LABELS:-"$PWD/labels.zip"}
seed=${SODA_SEED:-41}
epochs=${SODA_EPOCHS:-150}
device=${SODA_DEVICE:-"0,1"}
init_w=${SODA_FBRT_INIT:-""}
model="$PWD/configs/models/fbrt_yolov8s_soda.yaml"

reuse_cache="${SODA_REUSE_CACHE:-}"
if [[ -z "$reuse_cache" && -f "$PWD/yolo_soda_cache/tiles/train_meta.json" ]]; then
  reuse_cache="$PWD/yolo_soda_cache"
fi

case "$exp" in
  F0)
    imgsz=800
    default_batch=32
    rfs_json=""
    min_retained="0.0"
    min_box="0.0"
    tag="fbrt_f0_base_800"
    ;;
  F1)
    imgsz=800
    default_batch=32
    rfs_json="$PWD/configs/rfs_train_t025.json"
    min_retained="0.25"
    min_box="2.0"
    tag="fbrt_f1_rfs_sliver_800"
    ;;
  F2)
    imgsz=1152
    default_batch=16
    rfs_json="$PWD/configs/rfs_train_t025.json"
    min_retained="0.25"
    min_box="2.0"
    tag="fbrt_f2_rfs_sliver_1152"
    ;;
  *)
    echo "Unknown experiment: $exp (expected F0, F1, or F2)" >&2
    usage
    exit 1
    ;;
esac

batch=${SODA_BATCH:-$default_batch}
cache="$PWD/cache-${tag}"
project="$PWD/runs/${tag}"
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
  --fbrt-repo "$fbrt_repo"
  --images "$images"
  --labels "$labels"
  --cache "$cache"
  --seed "$seed"
  --min-retained-ratio "$min_retained"
  --min-box-px "$min_box"
)
if [[ -n "$rfs_json" ]]; then
  prep_args+=(--rfs-json "$rfs_json")
fi
if [[ -n "$reuse_cache" ]]; then
  echo "Reusing tile JPEGs from: $reuse_cache"
  prep_args+=(--reuse-images-from "$reuse_cache")
fi

echo "=== [$exp / $tag] Step 1/3: Prepare ==="
"$python" -u fbrt_soda.py "${prep_args[@]}" "${extra_smoke[@]}" "$@"

train_args=(
  --stage train
  --fbrt-repo "$fbrt_repo"
  --cache "$cache"
  --model "$model"
  --imgsz "$imgsz"
  --epochs "$epochs"
  --batch "$batch"
  --device "$device"
  --seed "$seed"
  --project "$project"
  --name "$run_name"
)
if [[ -n "$init_w" ]]; then
  train_args+=(--weights-init "$init_w")
fi

echo "=== [$exp / $tag] Step 2/3: Train ($model, imgsz=$imgsz, batch=$batch, device=$device, epochs=$epochs) ==="
"$python" -u fbrt_soda.py "${train_args[@]}" "${extra_smoke[@]}" "$@"

best_weights="$project/$run_name/weights/best.pt"
last_weights="$project/$run_name/weights/last.pt"

echo "=== [$exp / $tag] Step 3/3: Eval & Diagnostics ($best_weights) ==="
"$python" -u fbrt_soda.py \
  --stage eval \
  --fbrt-repo "$fbrt_repo" \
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
  "$python" -u fbrt_soda.py \
    --stage eval \
    --fbrt-repo "$fbrt_repo" \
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
