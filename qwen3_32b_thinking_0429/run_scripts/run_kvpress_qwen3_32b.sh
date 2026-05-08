#!/usr/bin/env bash
# Qwen3-32B (enable_thinking=True) sweep:
#   - kvzip0 once (produces base_answer{i})
#   - keydiff / knorm / snapkv at 5 rates each
# Output: qwen3_32b_thinking_0429/raw/presses_<method>_r<rate>.csv

# Intentionally NOT 'set -e': a single python OOM/crash should NOT kill the
# bash worker — it should just loop and grab the next task. Use 'set -u'
# only for catching typos.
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
ROW_START=${ROW_START:-1}
ROW_END=${ROW_END:-180}

mkdir -p "$OUT_DIR" "$LOG_DIR"

methods_with_rate=(keydiff knorm snapkv)
rates=(0.1 0.3 0.7 0.9)
methods_no_rate=(kvzip0)
gpu_pairs=("0" "1" "2" "3" "4" "5")

declare -a ALL_TASKS
for method in "${methods_with_rate[@]}"; do
  for rate in "${rates[@]}"; do
    ALL_TASKS+=("$method,$rate")
  done
done
for method in "${methods_no_rate[@]}"; do
  ALL_TASKS+=("$method,")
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

    if [[ -z "$rate" ]]; then
      out_file="${OUT_DIR}/presses_${method}.csv"
      log_file="${LOG_DIR}/${method}.log"
      echo "[worker ${worker_id}] method=${method} GPU=${pair} -> ${out_file}"
      CUDA_VISIBLE_DEVICES="${pair}" \
      "$PY" "$RUNNER" \
        --in "$IN" --out "$out_file" \
        --use "$method" \
        --start-question-id "$QSTART" --end-question-id "$QEND" \
        --start-row "$ROW_START" --end-row "$ROW_END" \
        --model "$MODEL" --max-new-tokens "$MAX_NEW" \
        --resume \
        >> "$log_file" 2>&1
    else
      rate_tag="${rate/./p}"
      out_file="${OUT_DIR}/presses_${method}_r${rate_tag}.csv"
      log_file="${LOG_DIR}/${method}_r${rate_tag}.log"
      echo "[worker ${worker_id}] method=${method} rate=${rate} GPU=${pair} -> ${out_file}"
      CUDA_VISIBLE_DEVICES="${pair}" \
      "$PY" "$RUNNER" \
        --in "$IN" --out "$out_file" \
        --use "$method" --rates-${method} "$rate" \
        --start-question-id "$QSTART" --end-question-id "$QEND" \
        --start-row "$ROW_START" --end-row "$ROW_END" \
        --model "$MODEL" --max-new-tokens "$MAX_NEW" \
        --resume \
        >> "$log_file" 2>&1
    fi
  done
  echo "[worker ${worker_id}] finished."
}

num_workers="${#gpu_pairs[@]}"
for ((w = 0; w < num_workers; w++)); do
  run_worker "$w" "${gpu_pairs[$w]}" "$TASK_QUEUE_FILE" &
done
wait
rm -f "$TASK_QUEUE_FILE"
echo "All keydiff/knorm/snapkv + kvzip0 tasks finished."
