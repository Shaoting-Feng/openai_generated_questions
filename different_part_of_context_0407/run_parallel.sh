#!/usr/bin/env bash
set -euo pipefail

# Two parallel processes so each of the 8 GPUs hosts 2 concurrent (press, rate)
# pipelines. Requires ~2x model weights per GPU of headroom (~32 GB; we have 97 GB).
#
# Total 16 pairs = kvzip0 + (snapkv + knorm + keydiff) x 5 rates, split 8 + 8:
#   A: kvzip0 + snapkv x {0.1,0.3,0.5,0.7,0.9} + knorm x {0.1,0.3}
#   B: knorm   x {0.5,0.7,0.9} + keydiff x {0.1,0.3,0.5,0.7,0.9}

cd "$(dirname "$0")"

SCRIPT=run_kvpress.py
OUT_A=output_A.csv
OUT_B=output_B.csv
OUT_MERGED=output_0418.csv

python3 "$SCRIPT" \
  --out "$OUT_A" \
  --use kvzip0,snapkv,knorm \
  --rates-snapkv 0.1,0.3,0.5,0.7,0.9 \
  --rates-knorm 0.1,0.3 \
  --resume \
  > log_A.out 2> log_A.err &
PID_A=$!

python3 "$SCRIPT" \
  --out "$OUT_B" \
  --use knorm,keydiff \
  --rates-knorm 0.5,0.7,0.9 \
  --rates-keydiff 0.1,0.3,0.5,0.7,0.9 \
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
