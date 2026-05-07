#!/usr/bin/env bash
# Add only NEW method-rate pairs:
#   snapkv  × {0.4, 0.8, 0.9}
#   knorm   × {0.4, 0.8, 0.9}
#   keydiff × {0.4, 0.8, 0.9}
# = 9 new pairs. Existing {0.3, 0.5, 0.7} pairs reused from final_anchored_split/output_anchored.csv.
set -euo pipefail
cd "$(dirname "$0")"

SCRIPT=run_kvpress.py
# Input questions live in the sibling final_anchored_split dir (same 30 contexts, 40 questions);
# we share the file rather than duplicating it here.
INPUT_CSV=../final_anchored_split/questions_30.csv
OUT_A=output_A_newrates.csv
OUT_B=output_B_newrates.csv
OUT_MERGED=output_newrates.csv

# Process A: snapkv + half of knorm
python3 "$SCRIPT" \
  --in "$INPUT_CSV" \
  --out "$OUT_A" \
  --use snapkv,knorm \
  --rates-snapkv 0.4,0.8,0.9 \
  --rates-knorm 0.4 \
  --resume \
  > log_A.out 2> log_A.err &
PID_A=$!

# Process B: rest of knorm + keydiff
python3 "$SCRIPT" \
  --in "$INPUT_CSV" \
  --out "$OUT_B" \
  --use knorm,keydiff \
  --rates-knorm 0.8,0.9 \
  --rates-keydiff 0.4,0.8,0.9 \
  --resume \
  > log_B.out 2> log_B.err &
PID_B=$!

echo "Launched: A=$PID_A  B=$PID_B"
wait "$PID_A" "$PID_B"

python3 - <<PY
import pandas as pd
a = pd.read_csv("$OUT_A")
b = pd.read_csv("$OUT_B")
key = ["dataset", "index_in_dataset"]
b_only = [c for c in b.columns if c in key or c not in a.columns]
merged = a.merge(b[b_only], on=key, how="outer")
merged.to_csv("$OUT_MERGED", index=False)
print(f"wrote $OUT_MERGED: {len(merged)} rows x {len(merged.columns)} cols")
PY
echo "Done -> $OUT_MERGED"
