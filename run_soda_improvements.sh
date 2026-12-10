#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
root="$PWD"
exec 9>experiment.lock
flock -n 9 || { echo "Another experiment uses $root" >&2; exit 1; }
py=${PYTHON:-python3}
if [[ ! -x venv/bin/python ]]; then "$py" -m venv --system-site-packages venv; fi
py="$PWD/venv/bin/python"
if ! "$py" -c 'import torch, torchvision; assert torch.cuda.is_available(); from torchvision.ops import nms; nms(torch.zeros((1,4),device="cuda"),torch.ones(1,device="cuda"),.5)' >/dev/null 2>&1; then
  "$py" -m pip install --upgrade --force-reinstall torch==2.8.0 torchvision==0.23.0 --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
fi
"$py" -m pip install --no-cache-dir -r requirements.txt
"$py" -c 'import torch; assert torch.cuda.is_available(),"CUDA driver or PyTorch wheel is incompatible"; print(torch.cuda.get_device_name())'
image=${SODA_IMAGES:-"$PWD/Images.zip"}
sha=3d4f55284fc6edc4e13bf30d3f92f42c8fd93be818856c6aa2dbdfbbe827201d
if [[ ! -f "$image" ]]; then
  path=datasets/VoltaLemon/SODA-D/resolve/2f6ae9d52f9aa989aa9fa995a1cb408000b1da54/Images.zip
  for host in https://hf-mirror.com https://huggingface.co; do
    if curl --fail --location --retry 3 --connect-timeout 20 -C - -o "$image.part" "$host/$path?download=true"; then
      if echo "$sha  $image.part" | sha256sum -c -; then mv "$image.part" "$image"; break; fi
      mv "$image.part" "$image.invalid.$(date +%s)"
    fi
  done
fi
echo "$sha  $image" | sha256sum -c -
output="${SODA_OUT:-$PWD/runs/$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$output"
echo "Experiment output: $output"
"$py" -u experiment.py --images "$image" --out "$output" "$@" 2>&1 | tee -a "$output/run.log"
exit 0
