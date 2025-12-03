#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Merge two CSVs on (dataset, index_in_dataset) and build a combined questions file.

First CSV (summary):
    dataset  index_in_dataset  context  length  question1 ... question50

Second CSV (qa):
    dataset  index_in_dataset  context  length
    question1 answer1 question2 answer2 ... question50 answer50
    question51 ... question100 answer51 ... answer100

Output CSV:
    - Only rows that appear in *both* CSVs (inner join on dataset, index_in_dataset).
    - context, length taken from the summary CSV.
    - question1..question50 from the qa CSV (question1..question50).
    - question51..question100 from the summary CSV (question1..question50, renumbered).
    - Only columns: dataset, index_in_dataset, context, length, question1..question100.
      (Answer columns are intentionally NOT included.)

Usage:
    python merge_questions.py \
        --summary path/to/summary.csv \
        --qa path/to/qa.csv \
        --out path/to/output.csv
"""

import argparse
import sys
import pandas as pd


KEY_COLS = ["dataset", "index_in_dataset"]


def load_csv(path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise RuntimeError(f"Failed to read CSV '{path}': {e}")
    for col in KEY_COLS:
        if col not in df.columns:
            raise ValueError(f"CSV '{path}' is missing required key column '{col}'.")
    return df


def main():
    parser = argparse.ArgumentParser(
        description="Merge summary and QA CSVs on (dataset, index_in_dataset) and "
                    "construct question1..question100."
    )
    parser.add_argument(
        "--summary", required=True,
        help="Path to the first CSV (summary: context, length, question1..question50)."
    )
    parser.add_argument(
        "--qa", required=True,
        help="Path to the second CSV (qa: questions+answers)."
    )
    parser.add_argument(
        "--out", required=True,
        help="Path to output CSV."
    )
    args = parser.parse_args()

    # Load
    summary_df = load_csv(args.summary)
    qa_df = load_csv(args.qa)

    # Sanity-check required columns for summary CSV
    required_summary_cols = ["context", "length"] + [f"question{i}" for i in range(1, 51)]
    missing_summary = [c for c in required_summary_cols if c not in summary_df.columns]
    if missing_summary:
        raise ValueError(
            f"Summary CSV '{args.summary}' is missing required columns: {missing_summary}"
        )

    # Sanity-check required columns for qa CSV
    required_qa_cols = ["context", "length"] + [f"question{i}" for i in range(1, 51)]
    missing_qa = [c for c in required_qa_cols if c not in qa_df.columns]
    if missing_qa:
        raise ValueError(
            f"QA CSV '{args.qa}' is missing required columns: {missing_qa}"
        )

    # Inner join on keys: only keep lines present in BOTH CSVs.
    merged = pd.merge(
        summary_df,
        qa_df,
        on=KEY_COLS,
        how="inner",
        suffixes=("_summary", "_qa"),
    )

    if merged.empty:
        print(
            "Warning: No overlapping (dataset, index_in_dataset) rows between the two CSVs.",
            file=sys.stderr,
        )

    # Build output DataFrame
    out_cols = ["dataset", "index_in_dataset", "context", "length"] + [
        f"question{i}" for i in range(1, 101)
    ]
    out_df = pd.DataFrame(index=merged.index, columns=out_cols)

    # Keys
    out_df["dataset"] = merged["dataset"]
    out_df["index_in_dataset"] = merged["index_in_dataset"]

    # context & length from the summary CSV
    if "context_summary" not in merged.columns or "length_summary" not in merged.columns:
        # In case suffixing didn't happen (e.g., if qa didn't have context/length)
        # fall back to using 'context' and 'length' directly.
        context_col = "context_summary" if "context_summary" in merged.columns else "context"
        length_col = "length_summary" if "length_summary" in merged.columns else "length"
    else:
        context_col = "context_summary"
        length_col = "length_summary"

    out_df["context"] = merged[context_col]
    out_df["length"] = merged[length_col]

    # question1..question50 from QA CSV
    for i in range(1, 51):
        qa_col = f"question{i}_qa" if f"question{i}_qa" in merged.columns else f"question{i}"
        if qa_col not in merged.columns:
            raise ValueError(
                f"After merging, missing expected QA question column '{qa_col}'."
            )
        out_df[f"question{i}"] = merged[qa_col]

    # question51..question100 from summary CSV (renumbered question1..question50)
    for i in range(1, 51):
        src_col = f"question{i}_summary" if f"question{i}_summary" in merged.columns else f"question{i}"
        if src_col not in merged.columns:
            raise ValueError(
                f"After merging, missing expected summary question column '{src_col}'."
            )
        out_df[f"question{50 + i}"] = merged[src_col]

    # Write output
    out_df.to_csv(args.out, index=False)
    print(f"Wrote merged CSV to: {args.out}")


if __name__ == "__main__":
    main()
