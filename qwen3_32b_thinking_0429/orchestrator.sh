#!/usr/bin/env bash
# End-to-end driver for the Qwen3-32B-thinking experiment:
#   1. block until hf_download.done
#   2. run kvpress sweep (kvzip0 + keydiff/knorm/snapkv x 5 rates) on 8 GPUs
#   3. run impress sweep (4 rates) on 8 GPUs
#   4. merge raw CSVs, compute F1 vs base
#   5. tokenize via vllm + overwrite length
# Each phase is logged separately. Resume-safe: each step skips if its output
# already exists, so this script is idempotent.

set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

LOG=$HERE/logs/orchestrator.log
DONE=$HERE/logs
PY=/home/shaoting/openai_generated_questions/.venv/bin/python
mkdir -p "$DONE"

log() { printf "[%s] %s\n" "$(date +%H:%M:%S)" "$*" | tee -a "$LOG"; }

# ---------- Step 0: wait for download ----------
log "STEP 0: waiting for $DONE/hf_download.done"
while [ ! -f "$DONE/hf_download.done" ]; do sleep 30; done
log "STEP 0: download complete"

# Extra: verify all 17 shards present
SNAP=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3-32B/snapshots/*/ 2>/dev/null | head -1)
shards=$(ls "$SNAP"model-*-of-00017.safetensors 2>/dev/null | wc -l)
if [ "$shards" -ne 17 ]; then
  log "STEP 0 ERROR: only $shards/17 shards present in $SNAP"
  exit 1
fi
log "STEP 0: verified 17/17 shards"

# ---------- Step 1: kvpress sweep ----------
if [ ! -f "$DONE/kvpress.done" ]; then
  log "STEP 1: launching kvpress sweep (kvzip0 + keydiff/knorm/snapkv)"
  bash "$HERE/run_scripts/run_kvpress_qwen3_32b.sh" 2>&1 | tee -a "$LOG"
  touch "$DONE/kvpress.done"
  log "STEP 1: kvpress sweep done"
else
  log "STEP 1: skipped (already done)"
fi

# ---------- Step 2: impress sweep ----------
# IMPRESS depends on pre-computed access_tokens_chunk_base/r{rate}/{ds}_{idx}_q{q}_tokens.npy
# files (read by kvpress/presses/scorer_press.py:93-96). For Qwen3-32B these
# don't exist yet — a profiling pass is required first. Skip until then.
if [ -d "$ROOT/access_tokens_chunk_base" ] && [ ! -f "$DONE/impress.done" ]; then
  log "STEP 2: launching impress sweep"
  bash "$HERE/run_scripts/run_impress_qwen3_32b.sh" 2>&1 | tee -a "$LOG"
  touch "$DONE/impress.done"
  log "STEP 2: impress sweep done"
else
  log "STEP 2: skipped (no access_tokens_chunk_base/ for Qwen3-32B yet — needs profiling pass)"
fi

# ---------- Step 3: merge raw CSVs ----------
ANSWERS=$HERE/answers.csv
if [ ! -f "$ANSWERS" ]; then
  log "STEP 3: merging raw CSVs into $ANSWERS"
  $PY merge_csvs.py \
    --input_dir "$HERE/raw" \
    --out "$ANSWERS" 2>&1 | tee -a "$LOG"
  log "STEP 3: merge done"
else
  log "STEP 3: skipped ($ANSWERS exists)"
fi

# ---------- Step 4: F1 quality scoring against base_answer{i} ----------
SCORES=$HERE/scores.csv
if [ ! -f "$SCORES" ]; then
  log "STEP 4: F1 scoring -> $SCORES"
  $PY evaluate_quality_f1.py \
    --in "$ANSWERS" --out "$SCORES" --use-base 2>&1 | tee -a "$LOG"
  $PY calculate_average_quality.py "$SCORES" 2>&1 | tee -a "$LOG"
  log "STEP 4: scoring done"
else
  log "STEP 4: skipped ($SCORES exists)"
fi

# ---------- Step 5: tokenize via vllm + overwrite length ----------
TOKENS=$HERE/tokens.csv
SCORES_TOKENS=$HERE/scores_tokens.csv
if [ ! -f "$SCORES_TOKENS" ]; then
  log "STEP 5: starting vllm serve on :8200"
  VLLM_LOG=$HERE/logs/vllm_serve.log
  /home/shaoting/openai_generated_questions/.venv/bin/vllm serve Qwen/Qwen3-32B \
    --port 8200 --no-enable-prefix-caching > "$VLLM_LOG" 2>&1 &
  VLLM_PID=$!
  log "STEP 5: vllm pid=$VLLM_PID, waiting for /tokenize endpoint"
  # poll for readiness (up to 5 min)
  for i in $(seq 1 60); do
    if curl -sf -m 3 http://localhost:8200/v1/models > /dev/null 2>&1; then
      log "STEP 5: vllm ready after ${i}*5s"
      break
    fi
    sleep 5
  done

  $PY ../end_to_end/count_tokens.py \
    --in models/cleaned_combined.csv \
    --out "$TOKENS" \
    --port 8200 --model Qwen/Qwen3-32B 2>&1 | tee -a "$LOG"

  kill $VLLM_PID 2>/dev/null || true
  log "STEP 5: vllm killed; overwriting length"

  $PY overwrite_length.py "$SCORES" "$TOKENS" -o "$SCORES_TOKENS" 2>&1 | tee -a "$LOG"
  log "STEP 5: $SCORES_TOKENS ready"
else
  log "STEP 5: skipped ($SCORES_TOKENS exists)"
fi

# ---------- Step 6: drop into intermediate_results ----------
DEST_DIR=intermediate_results/Qwen3-32B/workload/ours
mkdir -p "$DEST_DIR"
cp "$SCORES_TOKENS" "$DEST_DIR/0p5.csv" 2>/dev/null || true

log "ALL STEPS COMPLETE. scores_tokens.csv -> $DEST_DIR/"
log "Open simulation_multi_tier.ipynb and add Qwen3-32B to MODELS to render Figure 7."
