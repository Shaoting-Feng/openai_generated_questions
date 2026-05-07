#!/usr/bin/env python3
"""Merge partial_batch{1..6}.csv with full contexts to produce questions_30.csv."""
from pathlib import Path
import pandas as pd

DIR = Path(__file__).parent
SRC_CTX = Path("/home/shaoting/openai_generated_questions/online_reprofile_motivation_0429/00_foundation/output_with_half_questions_181.csv")
OUT = DIR / "questions_30.csv"


def main():
    parts = []
    for i in range(1, 7):
        p = DIR / f"partial_batch{i}.csv"
        df = pd.read_csv(p)
        parts.append(df)
        print(f"  loaded {p.name}: {len(df)} rows × {len(df.columns)} cols")
    merged_q = pd.concat(parts, ignore_index=True)
    print(f"merged questions: {len(merged_q)} rows")
    if len(merged_q) != 30:
        raise RuntimeError(f"Expected 30 rows total, got {len(merged_q)}")

    src = pd.read_csv(SRC_CTX)[["dataset", "index_in_dataset", "context", "length"]]
    final = merged_q.merge(src, on=["dataset", "index_in_dataset"], how="left", validate="one_to_one")
    if final["context"].isna().any():
        bad = final[final["context"].isna()][["dataset", "index_in_dataset"]]
        raise RuntimeError(f"Missing contexts: {bad.to_dict('records')}")
    cols = ["dataset", "index_in_dataset", "context", "length"] + [f"question{i}" for i in range(1, 41)]
    final = final[cols]
    final.to_csv(OUT, index=False)
    print(f"[write] {OUT}: {len(final)} rows × {len(final.columns)} cols")


if __name__ == "__main__":
    main()
