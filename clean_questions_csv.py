#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
This script cleans a questions CSV by:
  • removing the columns 'input' and 'answers' (if present)
  • dropping any row where one or more question columns are empty or missing

Arguments
---------
--in (required)
    Path to the input CSV.

--out (required)
    Path to the cleaned output CSV.

Example
-------
python3 clean_questions_csv.py \
    --in results_3_197/enriched_output_200_more.csv \
    --out results_3_197/cleaned_200.csv
"""

import argparse
import pandas as pd

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="Path to input CSV.")
    ap.add_argument("--out", required=True, help="Path to write cleaned CSV.")
    return ap.parse_args()

def main():
    args = parse_args()

    df = pd.read_csv(args.inp)

    # Drop 'input' and 'answers' columns if they exist
    for col in ["input", "answers"]:
        if col in df.columns:
            df = df.drop(columns=[col])

    # Identify all question columns
    question_cols = [c for c in df.columns if c.startswith("question")]

    # Drop rows where any question is missing or empty
    df = df.dropna(subset=question_cols)
    df = df[~df[question_cols].apply(lambda row: row.astype(str).str.strip().eq("").any(), axis=1)]

    # Write out cleaned CSV
    df.to_csv(args.out, index=False)
    print(f"✅ Cleaned CSV saved to {args.out}")

if __name__ == "__main__":
    main()
