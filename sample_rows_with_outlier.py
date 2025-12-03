#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
This script randomly samples rows from a CSV while automatically removing:
  • any row whose `dataset` is in: multifieldqa_zh, dureader, vcsum
  • any row that also appears in one or more optional exclude CSVs
    (matched by: dataset + index_in_dataset)

The input CSV must contain:
  dataset, index_in_dataset, context, input, answers, length

Arguments
---------
--in (required)
    Path to the input CSV file to sample from.

--out (required)
    Output CSV path for the sampled rows.

--exclude (optional, one or more files)
    Additional CSV file(s) whose rows should be excluded from sampling.

--n (default: 20)
    Number of rows to randomly sample after all exclusions.

Example
-------
python3 sample_rows_with_outlier.py \
    --in longbench_text_qa_summ.csv \
    --out results_3_197/sample200_more.csv \
    --exclude results_1_19/sample20.csv results_2_139/sample200.csv \
    --n 200
"""


import argparse
import pandas as pd
import random

EXCLUDED_DATASETS = {"multifieldqa_zh", "dureader", "vcsum"}

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="input_csv", required=True, help="Path to input CSV file.")
    ap.add_argument("--out", dest="output_csv", required=True, help="Path to output CSV file.")
    ap.add_argument(
        "--exclude",
        nargs="+",
        help="Optional CSV file(s) with rows to exclude."
    )
    ap.add_argument("--n", type=int, default=20, help="Number of random rows to sample (default=20).")
    return ap.parse_args()

def main():
    args = parse_args()

    # Read main input CSV
    df = pd.read_csv(args.input_csv)

    required_cols = {"dataset", "index_in_dataset", "context", "input", "answers", "length"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in --in: {missing}")

    # Filter out excluded datasets
    df_filtered = df[~df["dataset"].isin(EXCLUDED_DATASETS)].copy()

    # If exclude file(s) are provided, remove those rows
    if args.exclude:
        exclude_dfs = []
        for excl_path in args.exclude:
            df_exclude = pd.read_csv(excl_path)
            missing_ex = required_cols - set(df_exclude.columns)
            if missing_ex:
                raise ValueError(f"Missing required columns in --exclude: {missing_ex}")
            exclude_dfs.append(df_exclude[["dataset", "index_in_dataset"]])

        if exclude_dfs:
            df_exclude_all = pd.concat(exclude_dfs, ignore_index=True).drop_duplicates()

            # Drop rows that match on both dataset and index_in_dataset
            before = len(df_filtered)
            df_filtered = df_filtered.merge(
                df_exclude_all,
                on=["dataset", "index_in_dataset"],
                how="left",
                indicator=True
            )
            df_filtered = df_filtered[df_filtered["_merge"] == "left_only"].drop(columns=["_merge"])
            print(f"🧹 Excluded {before - len(df_filtered)} rows that appeared in {', '.join(args.exclude)}")

    # Sample rows
    n = min(args.n, len(df_filtered))
    if n == 0:
        raise ValueError("No rows left to sample after exclusions.")
    df_sampled = df_filtered.sample(n=n, random_state=random.randint(0, 1_000_000))

    # Write output CSV
    df_sampled.to_csv(args.output_csv, index=False)
    print(f"✅ Wrote {n} sampled rows to {args.output_csv}")

if __name__ == "__main__":
    main()
