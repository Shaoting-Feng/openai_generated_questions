#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Concat multiple ratio CSVs on (dataset, index_in_dataset).

Example:
  python concat_ratios.py --out merged.csv file1.csv file2.csv file3.csv

Behavior:
  - Reads multiple CSVs with header lines like:
      dataset, index_in_dataset, duo_0p7_ratio_*, duo_0p5_ratio_*, ...
  - Merges all CSVs by (dataset, index_in_dataset).
  - Unifies all columns across files; fills missing ones with NaN.
  - Case-insensitive header matching and whitespace trimming.
"""

import argparse
import pandas as pd
import sys

def read_csv(path: str) -> pd.DataFrame:
    """Read a CSV robustly, cleaning header names."""
    try:
        df = pd.read_csv(path, encoding='utf-8-sig')
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding='utf-8')
    df.columns = [c.strip().lower() for c in df.columns]
    if not {'dataset', 'index_in_dataset'}.issubset(df.columns):
        sys.exit(f"ERROR: {path} missing required columns (dataset, index_in_dataset)")
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output CSV path")
    ap.add_argument("inputs", nargs="+", help="Input CSV paths")
    args = ap.parse_args()

    merged = None
    for i, path in enumerate(args.inputs):
        df = read_csv(path)
        print(f"[INFO] Reading {path} with {len(df)} rows and {len(df.columns)} columns")
        if merged is None:
            merged = df
        else:
            merged = pd.merge(
                merged,
                df,
                on=["dataset", "index_in_dataset"],
                how="outer",
                suffixes=("", f"_{i+1}")
            )

    print(f"[INFO] Final shape: {merged.shape}")
    merged.to_csv(args.out, index=False, encoding='utf-8-sig')
    print(f"[INFO] Wrote {args.out}")

if __name__ == "__main__":
    main()
