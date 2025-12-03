#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Randomly sample 20 rows from a CSV, excluding rows where `dataset` is
'multifieldqa_zh', 'dureader', or 'vcsum'.

Input CSV must have columns:
  dataset, index_in_dataset, context, input, answers, length

Usage:
  python sample_rows.py --in input.csv --out sampled.csv
"""

import argparse
import pandas as pd
import random

EXCLUDED_DATASETS = {"multifieldqa_zh", "dureader", "vcsum"}

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="input_csv", required=True, help="Path to input CSV file.")
    ap.add_argument("--out", dest="output_csv", required=True, help="Path to output CSV file.")
    ap.add_argument("--n", type=int, default=20, help="Number of random rows to sample (default=20).")
    return ap.parse_args()

def main():
    args = parse_args()

    # Read input CSV
    df = pd.read_csv(args.input_csv)

    # Validate columns
    required_cols = {"dataset", "index_in_dataset", "context", "input", "answers", "length"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Filter out excluded datasets
    df_filtered = df[~df["dataset"].isin(EXCLUDED_DATASETS)]

    # Sample rows
    n = min(args.n, len(df_filtered))
    df_sampled = df_filtered.sample(n=n, random_state=random.randint(0, 1_000_000))

    # Write output CSV
    df_sampled.to_csv(args.output_csv, index=False)
    print(f"✅ Wrote {n} sampled rows to {args.output_csv}")

if __name__ == "__main__":
    main()
