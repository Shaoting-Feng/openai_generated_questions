#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
This script merges any number of press CSVs into one unified CSV. Rows are
matched by (dataset, index_in_dataset), and columns are combined according to
well-defined precedence rules.

Key behaviors:
  • Select one CSV as the BASE (kvzip0* preferred, else most base_answer*, else first).
  • base_answer* columns: union across CSVs; BASE wins on conflicts.
  • answer* columns: union across CSVs; BASE wins on conflicts.
  • Drop all non-answer kvzip0* metric columns.
  • Preserve all other metric columns.

Arguments
---------
--csvs (required)
    List of CSV files to merge.

--out (required)
    Path to the merged output CSV.

Example
-------
python3 test_combine_csvs.py \
    --csvs results_1_19/presses_answers_1.csv results_1_19/presses_answers_2.csv results_1_19/presses_answers_3.csv results_1_19/presses_answers_4.csv results_1_19/presses_answers_5.csv \
    --out results_1_19/presses_answers_combined.csv
"""


import argparse
import pandas as pd
import sys
import re
from typing import List, Tuple

# ------------------ Canonicalization helpers ------------------ #

def canon_name(s: str) -> str:
    return (
        s.replace("\ufeff", "")
         .strip()
         .lower()
         .replace(" ", "")
         .replace("-", "")
         .replace("__", "_")
         .replace("_", "")
    )

def normalize_headers(df: pd.DataFrame) -> pd.DataFrame:
    fixed = {}
    for c in df.columns:
        new = c.replace("\ufeff", "").strip()
        if new in fixed:
            i = 2
            tmp = f"{new}__{i}"
            while tmp in fixed:
                i += 1
                tmp = f"{new}__{i}"
            new = tmp
        fixed[c] = new
    return df.rename(columns=fixed)

def ensure_key_columns(df: pd.DataFrame) -> pd.DataFrame:
    required = ["dataset", "index_in_dataset", "length"]
    cols_canon = {canon_name(c): c for c in df.columns}
    variants = {
        "dataset": ["dataset"],
        "index_in_dataset": ["index_in_dataset", "index", "idx", "id", "indexindataset"],
        "length": ["length", "len"],
    }

    colmap = {}
    for key in required:
        found = None
        for cand in variants[key]:
            if canon_name(cand) in cols_canon:
                found = cols_canon[canon_name(cand)]
                break
        if found is None and key in df.columns:
            found = key
        if found is None:
            raise KeyError(f"Required column '{key}' not found in CSV (headers: {list(df.columns)[:10]})")
        if found != key:
            colmap[found] = key

    return df.rename(columns=colmap) if colmap else df

def coerce_key_types(df: pd.DataFrame) -> pd.DataFrame:
    df["dataset"] = df["dataset"].astype(str)
    df["index_in_dataset"] = df["index_in_dataset"].astype(str)
    return df

def dedup_by_keys(df: pd.DataFrame, keys: List[str]) -> pd.DataFrame:
    if df.duplicated(subset=keys).any():
        df = df.drop_duplicates(subset=keys, keep="first")
    return df

# ------------------ kvzip0 detection / dropping ------------------ #

_KVZIP0_PREFIX_RE = re.compile(r"^kvzip0($|[_-])")

def is_kvzip0_metric_col(col: str) -> bool:
    n = col.replace("\ufeff", "").strip().lower()
    return bool(_KVZIP0_PREFIX_RE.match(n))

def contains_kvzip0(df: pd.DataFrame) -> bool:
    return any(is_kvzip0_metric_col(c) for c in df.columns)

def drop_kvzip0_nonanswers(df: pd.DataFrame) -> pd.DataFrame:
    to_drop = [c for c in df.columns if is_kvzip0_metric_col(c) and not c.startswith("base_answer")]
    return df.drop(columns=to_drop, errors="ignore") if to_drop else df

# ------------------ BASE CSV selection ------------------ #

def count_nonempty_base_answers(df: pd.DataFrame) -> int:
    bases = [c for c in df.columns if c.startswith("base_answer")]
    if not bases:
        return 0
    return int(df[bases].replace("", pd.NA).notna().sum().sum())

def choose_base_index(dfs: List[pd.DataFrame]) -> Tuple[int, str]:
    # (1) Prefer kvzip0* CSV
    for i, df in enumerate(dfs):
        if contains_kvzip0(df):
            return i, f"Using CSV{i+1} as BASE (kvzip0* detected)"
    # (2) Most non-empty base_answer*
    counts = [count_nonempty_base_answers(df) for df in dfs]
    if any(c > 0 for c in counts):
        base_idx = max(range(len(dfs)), key=lambda i: counts[i])
        return base_idx, f"Using CSV{base_idx+1} as BASE (most non-empty base_answer*: {counts[base_idx]})"
    # (3) Default
    return 0, "No kvzip0* or base_answer* found — defaulting to CSV1 as BASE"

# ------------------ Main merge logic ------------------ #

ANSWER_COL_RE = re.compile(r"^answer\d+$")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csvs", nargs="+", required=True, help="List of input CSVs (any number).")
    ap.add_argument("--out", required=True, help="Path to save merged CSV.")
    args = ap.parse_args()

    dfs: List[pd.DataFrame] = []
    for path in args.csvs:
        try:
            df = pd.read_csv(path)
        except Exception as e:
            print(f"❌ Failed to read {path}: {e}", file=sys.stderr)
            raise
        df = normalize_headers(df)
        df = ensure_key_columns(df)
        df = coerce_key_types(df)
        df = dedup_by_keys(df, ["dataset", "index_in_dataset"])
        df = drop_kvzip0_nonanswers(df)
        dfs.append(df)

    if not dfs:
        print("No input CSVs provided after reading.", file=sys.stderr)
        sys.exit(1)

    base_idx, reason = choose_base_index(dfs)
    print(f"✅ {reason}")

    base_df = dfs[base_idx].copy()
    meta = ["dataset", "index_in_dataset"]
    extra_meta = [c for c in ["length"] if c in base_df.columns]

    # Start from BASE
    base_df = drop_kvzip0_nonanswers(base_df)
    merged = base_df.copy()

    # Track which base_answer* and answer* names we've already committed to
    base_answer_cols: List[str] = [c for c in merged.columns if c.startswith("base_answer")]
    answer_cols: List[str] = [c for c in merged.columns if ANSWER_COL_RE.fullmatch(c)]

    # Merge remaining CSVs
    for j, df in enumerate(dfs):
        if j == base_idx:
            continue

        df = df.copy()

        # Drop duplicate meta
        drop_cols = [c for c in ["length"] if c in df.columns]

        # Drop base_answer* columns that already exist in union so far
        overlapping_base = [
            c for c in df.columns
            if c.startswith("base_answer") and c in base_answer_cols
        ]
        drop_cols += overlapping_base

        # Drop answer* columns that already exist in union so far
        overlapping_answer = [
            c for c in df.columns
            if ANSWER_COL_RE.fullmatch(c) and c in answer_cols
        ]
        drop_cols += overlapping_answer

        df = df.drop(columns=drop_cols, errors="ignore")
        df = drop_kvzip0_nonanswers(df)

        # Add any new base_answer* / answer* column names to our union trackers
        new_base_answers = [
            c for c in df.columns
            if c.startswith("base_answer") and c not in base_answer_cols
        ]
        base_answer_cols.extend(new_base_answers)

        new_answer_cols = [
            c for c in df.columns
            if ANSWER_COL_RE.fullmatch(c) and c not in answer_cols
        ]
        answer_cols.extend(new_answer_cols)

        # Only bring in columns that merged doesn't already have (except join keys)
        cols_to_add = [c for c in df.columns if c in meta or c not in merged.columns]

        # Ensure join keys present and first
        for key in meta:
            if key not in cols_to_add:
                cols_to_add = [key] + [c for c in cols_to_add if c != key]

        df = df[cols_to_add]

        try:
            merged = pd.merge(
                merged,
                df,
                on=meta,
                how="outer",
                validate="one_to_one",
            )
        except Exception as e:
            print(f"⚠️ Merge issue with CSV{j+1}: {e}", file=sys.stderr)
            merged = dedup_by_keys(merged, meta)
            df = dedup_by_keys(df, meta)
            merged = pd.merge(merged, df, on=meta, how="outer")

    # Final column order: keys -> extra meta -> base_answer* -> answer* -> others (sorted)
    meta_present = [c for c in meta if c in merged.columns]
    extra_meta_present = [c for c in extra_meta if c in merged.columns]

    base_answers_present = [c for c in sorted(set(base_answer_cols)) if c in merged.columns]
    answers_present = [c for c in sorted(set(answer_cols)) if c in merged.columns]

    other_cols = [
        c for c in merged.columns
        if c not in set(meta_present + extra_meta_present + base_answers_present + answers_present)
    ]
    other_cols = sorted(other_cols)

    final_cols = meta_present + extra_meta_present + base_answers_present + answers_present + other_cols
    merged = merged.reindex(columns=final_cols)

    print(f"✅ Final shape: {merged.shape}")
    merged.to_csv(args.out, index=False)
    print(f"💾 Saved to {args.out}")


if __name__ == "__main__":
    main()
