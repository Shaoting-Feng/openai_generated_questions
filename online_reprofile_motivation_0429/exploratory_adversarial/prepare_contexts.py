#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stratified-sample 30 contexts from the 181-row pilot CSV; emit a compact
excerpts CSV for in-session question generation.

Output: contexts_excerpts.csv with columns
    dataset, index_in_dataset, length, num_chars_front, num_chars_rear,
    front_text (first 1000 chars), rear_text (last 1000 chars)
"""
import argparse
from pathlib import Path

import pandas as pd

DEFAULT_IN = Path("/home/shaoting/openai_generated_questions/online_reprofile_motivation_0429/00_foundation/output_with_half_questions_181.csv")
DEFAULT_OUT = Path("/home/shaoting/openai_generated_questions/online_reprofile_motivation_0429/exploratory_adversarial/contexts_excerpts.csv")
N_PER_DATASET = 3   # 12 datasets × 3 = 36; trim to 30 by taking longest-context first
EXCERPT_CHARS = 1000
TARGET_N = 30
SEED = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_csv", default=str(DEFAULT_IN))
    ap.add_argument("--out", dest="out_csv", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    print(f"[load] {args.in_csv}: {len(df)} rows")

    # Stratified sample: take up to N_PER_DATASET per dataset, prefer longer contexts
    df_sorted = df.sort_values("length", ascending=False)
    picks = []
    for ds in sorted(df["dataset"].unique()):
        sub = df_sorted[df_sorted["dataset"] == ds].head(N_PER_DATASET)
        picks.append(sub)
    pool = pd.concat(picks, ignore_index=True)
    print(f"[sample] pool of {len(pool)} contexts (≤ {N_PER_DATASET} per dataset, sorted by length)")

    # Trim to TARGET_N: keep the longest overall (compression matters most for big contexts)
    selected = pool.sort_values("length", ascending=False).head(TARGET_N).reset_index(drop=True)
    print(f"[select] {len(selected)} contexts; length stats:")
    print(f"  mean={selected['length'].mean():.0f}  median={selected['length'].median():.0f}  min={selected['length'].min()}  max={selected['length'].max()}")
    print(f"  per-dataset counts:")
    for ds, n in selected["dataset"].value_counts().items():
        print(f"    {ds}: {n}")

    # Build excerpts
    rows = []
    for _, r in selected.iterrows():
        ctx = str(r["context"])
        front = ctx[:EXCERPT_CHARS]
        rear = ctx[-EXCERPT_CHARS:] if len(ctx) > EXCERPT_CHARS else ""
        rows.append({
            "dataset": r["dataset"],
            "index_in_dataset": r["index_in_dataset"],
            "length": int(r["length"]),
            "num_chars_front": len(front),
            "num_chars_rear": len(rear),
            "front_text": front,
            "rear_text": rear,
        })
    out_df = pd.DataFrame(rows)
    out_df.to_csv(args.out_csv, index=False)
    print(f"[write] {args.out_csv}  ({len(out_df)} rows)")


if __name__ == "__main__":
    main()
