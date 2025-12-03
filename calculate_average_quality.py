#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
This script computes the average ROUGE-L score for each method in a scored CSV.
It looks at all columns matching <method>_answer{i} and averages their numeric
values (ignoring NaN).

Arguments
---------
--in (required)
    Path to the input CSV that already contains numeric *_answer{i} scores.

Example
-------
python3 calculate_average_quality.py \
    --in results_2_139/relative_scores_2only.csv
"""

import pandas as pd
import argparse
import re

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_csv", required=True, help="Input CSV with scores.")
    return ap.parse_args()

def main():
    args = parse_args()
    df = pd.read_csv(args.in_csv)

    # Find all methods by grouping prefixes before "_answer"
    pattern = re.compile(r"^(.*?)_answer\d+$")
    method_to_cols = {}
    for c in df.columns:
        m = pattern.match(c)
        if m:
            method = m.group(1)  # e.g., 'base', 'duo_0p75', 'kvzip_0p5'
            method_to_cols.setdefault(method, []).append(c)

    print("Detected methods:", ", ".join(sorted(method_to_cols)))

    results = []
    for method, cols in sorted(method_to_cols.items()):
        # Select only numeric columns
        numeric = pd.to_numeric(df[cols].stack(), errors="coerce")
        avg = numeric.mean()
        results.append((method, avg))

    print("\n=== Average ROUGE-L Scores ===")
    for method, avg in results:
        print(f"{method:15s} : {avg:.4f}")

if __name__ == "__main__":
    main()
