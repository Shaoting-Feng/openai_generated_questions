#!/usr/bin/env python3
"""Merge questions_partial.csv with full contexts from the source pilot CSV
to produce questions_30.csv (input for run_kvpress.py).
"""
from pathlib import Path
import pandas as pd

SRC_CONTEXTS = Path("/home/shaoting/openai_generated_questions/online_reprofile_motivation_0429/00_foundation/output_with_half_questions_181.csv")
PARTIAL = Path(__file__).parent / "questions_partial.csv"
OUT = Path(__file__).parent / "questions_30.csv"


def main():
    src = pd.read_csv(SRC_CONTEXTS)[["dataset", "index_in_dataset", "context", "length"]]
    partial = pd.read_csv(PARTIAL)
    merged = partial.merge(src, on=["dataset", "index_in_dataset"], how="left", validate="one_to_one")
    if merged["context"].isna().any():
        bad = merged[merged["context"].isna()][["dataset", "index_in_dataset"]]
        raise RuntimeError(f"Missing contexts for: {bad.to_dict('records')}")
    cols = ["dataset", "index_in_dataset", "context", "length"] + [f"question{i}" for i in range(1, 25)]
    merged = merged[cols]
    merged.to_csv(OUT, index=False)
    print(f"[write] {OUT}: {len(merged)} rows × {len(merged.columns)} cols")


if __name__ == "__main__":
    main()
