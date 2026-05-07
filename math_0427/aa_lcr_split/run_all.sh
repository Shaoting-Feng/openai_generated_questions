#!/usr/bin/env bash
# End-to-end: generate answers -> F1 score -> simulate -> plot.
# Run from /home/shaoting/openai_generated_questions/math_0427/aa_lcr_split/.

set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
cd "$HERE"

PYTHON=/home/shaoting/openai_generated_questions/.venv-gptoss/bin/python
SCORER=/home/shaoting/openai_generated_questions/evaluate_quality_f1.py

mkdir -p logs

# 1. Generate
log_run() {
  local split="$1" outpath="$2"
  if [ -s "$outpath" ]; then
    echo "[run] $split: $outpath exists, resuming"
    "$PYTHON" run_aa_lcr_gptoss.py --in "$split.csv" --out "$outpath" --resume \
      > "logs/${split}_run.out" 2> "logs/${split}_run.err"
  else
    "$PYTHON" run_aa_lcr_gptoss.py --in "$split.csv" --out "$outpath" \
      > "logs/${split}_run.out" 2> "logs/${split}_run.err"
  fi
}
log_run profiling output_profiling.csv
log_run testing output_testing.csv

# 2. No-garbage check (vs ground truth) on profiling output
"$PYTHON" evaluate_no_garbage.py --in output_profiling.csv \
  --out scores_profiling_vs_gt.csv > logs/no_garbage_check.txt
echo "----- no-garbage check -----"
cat logs/no_garbage_check.txt
echo "----------------------------"

# 3. F1 vs uncompressed (used by the simulator)
"$PYTHON" "$SCORER" --in output_profiling.csv --out scores_profiling.csv --use-base
"$PYTHON" "$SCORER" --in output_testing.csv  --out scores_testing.csv  --use-base

# 4. Simulate and plot
"$PYTHON" simulate.py
