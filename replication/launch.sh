#!/usr/bin/env bash
# Process wrapper for the server operator. SRC and OUT are never inferred.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
: "${SRC:?Set the original choice30 seed42-m8 absolute directory}"
: "${OUT:?Set a separate new output root}"
: "${SODA_IMAGES:?Set Images.zip}"
: "${SODA_WEIGHTS:?Set butr_s_visdrone.pth}"
for p in "$SRC" "$OUT" "$SODA_IMAGES" "$SODA_WEIGHTS"; do
    [[ "$p" == /* ]] || { echo "Expected absolute input and output paths" >&2; exit 2; }
done
test -r "$SRC/export/summary.json"
test -r "$SRC/LocalGate/epoch-05.pt"
test -r "$SODA_IMAGES"
test -r "$SODA_WEIGHTS"
mkdir -p "$OUT"
exec 9>"$OUT/launcher.lock"
flock -n 9 || { echo "Another launcher is running"; exit 2; }
status="$OUT/launch-status.txt"
write_status() {
    printf '%s pid=%s code=%s date=%s\n' "$1" "$$" "$(git rev-parse HEAD)" "$(date -Is)" > "$status.pending"
    mv -- "$status.pending" "$status"
}
trap 'rc=$?; write_status "exit=$rc"' EXIT
write_status RUNNING
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
args=(--source "$SRC" --out "$OUT" --push)
if [[ -n "${OLD_PILOT:-}" ]]; then
    [[ "$OLD_PILOT" == /* && -d "$OLD_PILOT" ]] || { echo 'Invalid OLD_PILOT' >&2; exit 2; }
    args+=(--pilot "$OLD_PILOT")
fi
echo "PREFLIGHT $(date -Is)"
git rev-parse HEAD
bash replication/start.sh check
bash replication/start.sh all "${args[@]}"
bash replication/start.sh status --out "$OUT"
