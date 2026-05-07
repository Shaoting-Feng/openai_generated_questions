#!/usr/bin/env bash
set -euo pipefail

# Two parallel processes; each pinned across 8 GPUs round-robin.
# Total 10 (press, rate) pairs:
#   kvzip0
#   snapkv  × {0.3, 0.5, 0.7}
#   knorm   × {0.3, 0.5, 0.7}
#   keydiff × {0.3, 0.5, 0.7}
# Split 5+5:
#   A: kvzip0 + snapkv + knorm[0.3]
#   B: knorm[0.5,0.7] + keydiff

cd "$(dirname "$0")"

SCRIPT=run_kvpress.py
OUT_A=output_A.csv
OUT_B=output_B.csv
OUT_MERGED=output_adv.csv

python3 "$SCRIPT" \
  --out "$OUT_A" \
  --use kvzip0,snapkv,knorm \
  --rates-snapkv 0.3,0.5,0.7 \
  --rates-knorm 0.3 \
  --resume \
  > log_A.out 2> log_A.err &
PID_A=$!

python3 "$SCRIPT" \
  --out "$OUT_B" \
  --use knorm,keydiff \
  --rates-knorm 0.5,0.7 \
  --rates-keydiff 0.3,0.5,0.7 \
  --resume \
  > log_B.out 2> log_B.err &
PID_B=$!

echo "Launched: A=$PID_A  B=$PID_B"
echo "Tail logs with: tail -f log_A.err log_B.err"
wait "$PID_A" "$PID_B"
echo "Both processes finished. Merging into $OUT_MERGED ..."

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
