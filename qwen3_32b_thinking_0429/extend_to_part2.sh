#!/usr/bin/env bash
# Watch for kvpress part-1 completion (rows 1-180); when done, automatically
# launch the same sweep against rows 181-555 ("part 2"). Idempotent + resume-safe.
#
# Touched markers:
#   logs/kvpress.done            - written by orchestrator after part 1
#   logs/kvpress_part2.done      - written here after part 2

set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

LOG=$HERE/logs/extend_to_part2.log
DONE=$HERE/logs

log() { printf "[%s] %s\n" "$(date +%H:%M:%S)" "$*" >> "$LOG"; }

log "watcher start; waiting for $DONE/kvpress.done"
until [ -f "$DONE/kvpress.done" ]; do sleep 60; done
log "kvpress.done detected"

if [ -f "$DONE/kvpress_part2.done" ]; then
  log "kvpress_part2.done already present — nothing to do"
  exit 0
fi

log "launching part 2: rows 181-555 of cleaned_combined.csv"
ROW_START=181 ROW_END=555 \
  bash "$HERE/run_scripts/run_kvpress_qwen3_32b.sh" >> "$LOG" 2>&1
log "part 2 returned"

touch "$DONE/kvpress_part2.done"
log "kvpress_part2.done written; watcher exiting"
