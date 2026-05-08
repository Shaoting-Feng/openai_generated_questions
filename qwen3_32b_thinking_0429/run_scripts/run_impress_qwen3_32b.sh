#!/usr/bin/env bash
# IMPRESS (SOTA baseline) sweep on Qwen3-32B with enable_thinking=True.
# Output: qwen3_32b_thinking_0429/raw/presses_impress_r<rate>.csv
#
# Note: filename uses "impress" (not "h2o") since this repo's "h2o_*" CSVs were
# IMPRESS results misnamed; this run is unambiguously IMPRESS for clarity.

set -uo pipefail
HERE="$(cd "$(dirname "$0")"/.. && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

IN="models/cleaned_combined.csv"
OUT_DIR="qwen3_32b_thinking_0429/raw"
LOG_DIR="qwen3_32b_thinking_0429/logs"
MODEL="Qwen/Qwen3-32B"
RUNNER="qwen3_32b_thinking_0429/run_kvpress_thinking.py"
PY="/home/shaoting/openai_generated_questions/.venv/bin/python3"
MAX_NEW=1024
QSTART=1
QEND=100

mkdir -p "$OUT_DIR" "$LOG_DIR"

rates=(0.9 0.97 0.99 0.999)
gpu_pairs=("0" "1" "2" "3" "4" "5" "6" "7")

declare -a ALL_TASKS
for rate in "${rates[@]}"; do
  ALL_TASKS+=("impress,$rate")
done

script_basename="$(basename "$0")"
TASK_QUEUE_FILE="${LOG_DIR}/${script_basename}.queue"
printf "%s\n" "${ALL_TASKS[@]}" > "$TASK_QUEUE_FILE"

run_worker() {
  local worker_id="$1"
  local pair="$2"
  local task_file="$3"

  echo "[worker ${worker_id}] start, GPUs=${pair}"
  while true; do
    local task_line method rate
    task_line=$(flock -x "$task_file" -c "head -n 1 $task_file ; sed -i '1d' $task_file" 2>/dev/null)
    [[ -z "$task_line" ]] && break
    IFS=',' read -r method rate <<< "$task_line"

    rate_tag="${rate/./p}"
    out_file="${OUT_DIR}/presses_${method}_r${rate_tag}.csv"
    log_file="${LOG_DIR}/${method}_r${rate_tag}.log"
    echo "[worker ${worker_id}] method=${method} rate=${rate} GPU=${pair} -> ${out_file}"
    CUDA_VISIBLE_DEVICES="${pair}" \
    "$PY" "$RUNNER" \
      --in "$IN" --out "$out_file" \
      --use "$method" --rates-impress "$rate" \
      --start-question-id "$QSTART" --end-question-id "$QEND" \
      --model "$MODEL" --max-new-tokens "$MAX_NEW" \
      --resume \
      >> "$log_file" 2>&1
  done
  echo "[worker ${worker_id}] finished."
}

num_workers="${#gpu_pairs[@]}"
for ((w = 0; w < num_workers; w++)); do
  run_worker "$w" "${gpu_pairs[$w]}" "$TASK_QUEUE_FILE" &
done
wait
rm -f "$TASK_QUEUE_FILE"
echo "All impress tasks finished."
