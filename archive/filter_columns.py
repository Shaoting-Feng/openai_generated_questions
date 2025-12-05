#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Filter columns in a CSV, keeping only:
  - dataset
  - index_in_dataset
  - length
  - h2o_0p999_answer{1..100}
  - h2o_0p995_answer{1..100}
  - base_answer{1..100}

Usage:
    python3 filter_columns.py --in input.csv --out output.csv
"""

import argparse
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="input_csv", required=True,
                        help="Input CSV file path")
    parser.add_argument("--out", dest="output_csv", required=True,
                        help="Output CSV file path")
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)

    # Fixed columns
    keep_cols = ["dataset", "index_in_dataset", "length"]

    # Dynamically add answer columns
    for j in range(1, 101):
        keep_cols.append(f"h2o_0p999_answer{j}")
        keep_cols.append(f"h2o_0p995_answer{j}")
        keep_cols.append(f"base_answer{j}")

    # Keep only those that exist in input
    final_cols = [c for c in keep_cols if c in df.columns]

    df_final = df[final_cols]

    df_final.to_csv(args.output_csv, index=False)
    print(f"Saved filtered CSV to {args.output_csv}")


if __name__ == "__main__":
    main()
