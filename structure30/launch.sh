#!/usr/bin/env bash
# Run in the foreground under nohup or an existing terminal multiplexer.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
: "${OUT:?set a dedicated absolute OUT}"
: "${SODA_IMAGES:?set the absolute Images.zip path}"
: "${SODA_WEIGHTS:?set the absolute butr_s_visdrone.pth path}"
for p in "$OUT" "$SODA_IMAGES" "$SODA_WEIGHTS"; do
    [[ "$p" == /* ]] || { echo "Use absolute paths" >&2; exit 2; }
done
test -r "$SODA_IMAGES"
test -r "$SODA_WEIGHTS"
if [[ -n "${STRUCTURE_SHA:-}" ]]; then
    [[ "$(git rev-parse HEAD)" == "$STRUCTURE_SHA" ]] || { echo "Wrong commit"; exit 2; }
fi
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
args=(--out "$OUT" --push --hours "${HOURS_BUDGET:-72}")
if [[ -n "${UNTIL:-}" ]]; then args+=(--until "$UNTIL"); fi
if [[ -n "${THROUGH:-}" ]]; then args+=(--through "$THROUGH"); fi
echo "PREFLIGHT $(date -Is)"
git rev-parse HEAD
bash structure30/start.sh check
bash structure30/start.sh run "${args[@]}"
bash structure30/start.sh status --out "$OUT"
