#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
This script removes exactly one row from a CSV by matching both:
  • dataset
  • index_in_dataset

All other columns are preserved.

Arguments
---------
--in (required)
    Path to the input CSV.

--out (required)
    Path to the output CSV after deletion.

--dataset (required)
    Dataset name of the row to delete.

--index (required)
    index_in_dataset value of the row to delete.

Example
-------
python3 delete_row.py \
  --in results_3_197/cleaned_200.csv \
  --out results_3_197/cleaned_197.csv \
  --dataset multifieldqa_en \
  --index 132
"""

import argparse
import pandas as pd

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="input_csv", required=True,
                    help="Path to input CSV.")
    ap.add_argument("--out", dest="output_csv", required=True,
                    help="Path to output CSV.")
    ap.add_argument("--dataset", required=True,
                    help="Dataset name to delete.")
    ap.add_argument("--index", type=str, required=True,
                    help="index_in_dataset value to delete (string or int).")
    return ap.parse_args()


def main():
    args = parse_args()

    df = pd.read_csv(args.input_csv, dtype=str)  # read all columns as string

    before_n = len(df)

    # Keep rows that DO NOT match the dataset/index pair
    df_new = df[~((df["dataset"] == args.dataset) &
                  (df["index_in_dataset"] == args.index))]

    after_n = len(df_new)

    print(f"Rows before: {before_n}")
    print(f"Rows after:  {after_n}")
    print(f"Deleted:     {before_n - after_n}")

    df_new.to_csv(args.output_csv, index=False)
    print(f"Saved filtered CSV to {args.output_csv}")


if __name__ == "__main__":
    main()
