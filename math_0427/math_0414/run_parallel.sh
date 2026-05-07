#!/usr/bin/env bash
set -euo pipefail

# Two parallel processes so each of the 8 GPUs hosts 2 concurrent (press, rate)
# pipelines. Requires ~2x model weights per GPU of headroom.
#
# Total 16 pairs = 3 presses x 5 rates + kvzip0, split 8 + 8:
#   A: keydiff x {0.1,0.3,0.5,0.7,0.9}  +  snapkv x {0.1,0.3,0.5}
#   B: knorm   x {0.1,0.3,0.5,0.7,0.9}  +  snapkv x {0.7,0.9}  +  kvzip0

cd "$(dirname "$0")"

# export HF_TOKEN=hf_...   # set this in your shell before running if needed
SCRIPT=run_kvpress_comprehensive.py

python3 "$SCRIPT" \
  --out output_A.csv \
  --use keydiff,snapkv \
  --rates-keydiff 0.1,0.3,0.5,0.7,0.9 \
  --rates-snapkv  0.1,0.3,0.5 \
  > log_A.out 2> log_A.err &
PID_A=$!

python3 "$SCRIPT" \
  --out output_B.csv \
  --use kvzip0,knorm,snapkv \
  --rates-knorm  0.1,0.3,0.5,0.7,0.9 \
  --rates-snapkv 0.7,0.9 \
  > log_B.out 2> log_B.err &
PID_B=$!

echo "Launched: A=$PID_A  B=$PID_B"
echo "Tail logs with: tail -f log_A.err log_B.err"
wait "$PID_A" "$PID_B"
echo "Both processes finished. Merging into output.csv ..."

python3 - <<'PY'
import pandas as pd
a = pd.read_csv("output_A.csv")
b = pd.read_csv("output_B.csv")
key = ["dataset", "index_in_dataset"]
# Keep only B's unique columns plus key, then outer-join.
b_only = [c for c in b.columns if c == key[0] or c == key[1] or c not in a.columns]
merged = a.merge(b[b_only], on=key, how="outer")
merged.to_csv("output.csv", index=False)
print(f"wrote output.csv: {len(merged)} rows x {len(merged.columns)} cols")
PY

echo "Done -> output.csv"
