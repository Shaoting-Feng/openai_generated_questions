#!/usr/bin/env bash

# --- Global Configuration (DO NOT MODIFY) ---
IN="models/cleaned_combined.csv"
OUT_DIR="models/longchat7b/raw"
MODEL="lmsys/longchat-7b-v1.5-32k"

# 有 rate 的方法
methods_with_rate=(knorm keydiff snapkv)

# 要 sweep 的压缩率
rates_knorm=(0.1 0.2 0.3 0.4 0.6 0.7 0.8 0.9)
rates_keydiff=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.9)
rates_snapkv=(0.1 0.2 0.3 0.4 0.6 0.7 0.8 0.9)

# 没有 rate 的方法
methods_no_rate=(kvzip0)

# CUDA_VISIBLE_DEVICES=0-7 之间的两个，一共 4 组
gpu_pairs=("1" "2" "3" "4" "5" "6")

###############################
#  构造所有任务: (method, rate)
###############################
declare -a TASK_METHOD
declare -a TASK_RATE

for method in "${methods_with_rate[@]}"; do
  # 通过名字拿到对应的 rates 数组：rates_knorm / rates_keydiff ...
  rate_array_name="rates_${method}[@]"
  for rate in "${!rate_array_name}"; do
    TASK_METHOD+=("$method")
    TASK_RATE+=("$rate")
  done
done

# methods without rate (like kvzip0)
for method in "${methods_no_rate[@]}"; do
  TASK_METHOD+=("$method")
  TASK_RATE+=("")   # empty string = no rate
done

TOTAL_TASKS="${#TASK_METHOD[@]}"

# Combine all tasks into a single list for dynamic assignment
# Format: "method,rate"
declare -a ALL_TASKS
for ((i = 0; i < TOTAL_TASKS; i++)); do
  # Use a comma as a reliable delimiter
  ALL_TASKS+=("${TASK_METHOD[$i]},${TASK_RATE[$i]}")
done

# We will use 'jobs.txt' as a global task queue file.
script_basename="$(basename "$0")"
TASK_QUEUE_FILE="${script_basename}.txt"
printf "%s\n" "${ALL_TASKS[@]}" > "$TASK_QUEUE_FILE"

#################################
# Worker 函数 (MODIFIED FOR DYNAMIC LOAD BALANCING)
#################################
run_worker() {
  local worker_id="$1"
  local pair="$2"
  local task_file="$3"

  echo "[worker ${worker_id}] start, GPUs=${pair}"

  # Loop infinitely, grabbing a task on each iteration
  while true; do
    local task_line method rate

    # Atomically read and delete the first line from the task file using flock.
    # The output is stored in task_line.
    # 2>/dev/null suppresses errors if the file is empty when 'sed' is run.
    task_line=$(flock -x "$task_file" -c "head -n 1 $task_file ; sed -i '1d' $task_file" 2>/dev/null)

    # If task_line is empty, the file is empty, and there are no more jobs.
    if [[ -z "$task_line" ]]; then
      break # Exit the loop
    fi

    # Split the task line into method and rate
    IFS=',' read -r method rate <<< "$task_line"

    # --- Task Execution Logic (Unmodified from Original Script) ---
    if [[ -z "$rate" ]]; then
      # 无 rate，如 kvzip0
      out_file="${OUT_DIR}/presses_${method}.csv"
      echo "[worker ${worker_id}] Running method=${method}, GPUs=${pair} -> ${out_file}"

      CUDA_VISIBLE_DEVICES="${pair}" \
      python3 run_kvpress_comprehensive.py \
        --in "${IN}" \
        --out "${out_file}" \
        --use "${method}" \
        --start-question-id 1 \
        --end-question-id 100 \
        --model "${MODEL}" \
        --resume

    else
      # 有 rate 的方法
      rate_flag="--rates-${method} ${rate}"
      rate_tag="${rate/./p}"
      out_file="${OUT_DIR}/presses_${method}_r${rate_tag}.csv"

      echo "[worker ${worker_id}] Running method=${method}, rate=${rate}, GPUs=${pair} -> ${out_file}"

      CUDA_VISIBLE_DEVICES="${pair}" \
      python3 run_kvpress_comprehensive.py \
        --in "${IN}" \
        --out "${out_file}" \
        --use "${method}" \
        ${rate_flag} \
        --start-question-id 1 \
        --end-question-id 100 \
        --model "${MODEL}" \
        --resume
    fi
  done

  echo "[worker ${worker_id}] finished all tasks."
}

#################################
# 启动 worker pool
#################################
num_workers="${#gpu_pairs[@]}"

for ((w = 0; w < num_workers; w++)); do
  # Pass the unique worker ID, GPU pair, and the shared task file
  run_worker "$w" "${gpu_pairs[$w]}" "$TASK_QUEUE_FILE" &
done

wait
rm -f "$TASK_QUEUE_FILE" # Clean up the temporary task file
echo "All tasks finished."
