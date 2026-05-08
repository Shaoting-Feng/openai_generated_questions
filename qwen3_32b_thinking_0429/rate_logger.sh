#!/usr/bin/env bash
LOG=/home/shaoting/openai_generated_questions/qwen3_32b_thinking_0429/logs/rate_tracker.log
PY=/home/shaoting/openai_generated_questions/.venv/bin/python3
while :; do
  ts=$(date +"%Y-%m-%d %H:%M:%S")
  echo "[$ts] -----" >> "$LOG"
  $PY -c "
import os, pandas as pd, glob
total=0
for f in sorted(glob.glob('/home/shaoting/openai_generated_questions/qwen3_32b_thinking_0429/raw/*.csv')):
    df = pd.read_csv(f)
    print(f'  {len(df):4d}  {os.path.basename(f)}')
    total += len(df)
print(f'  TOTAL = {total}')
" >> "$LOG" 2>&1
  sleep 600
done
