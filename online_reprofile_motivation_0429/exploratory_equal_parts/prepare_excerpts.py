#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reuse 30 contexts (same set as exploratory_adversarial). For each context,
divide into 10 fractional parts of len(context)//10 characters each.
Emit a CSV with one row per (context, part) showing a 250-char preview of
each part for in-session question generation.

Output: contexts_deciles.csv with columns
  dataset, index_in_dataset, length, part_idx (1..10),
  part_start, part_end, part_chars, preview (250 chars head of part)
"""
from pathlib import Path
import pandas as pd

SRC = Path("/home/shaoting/openai_generated_questions/online_reprofile_motivation_0429/exploratory_adversarial/contexts_excerpts.csv")
SRC_FULL = Path("/home/shaoting/openai_generated_questions/online_reprofile_motivation_0429/00_foundation/output_with_half_questions_181.csv")
OUT = Path(__file__).parent / "contexts_deciles.csv"

NUM_PARTS = 10
PREVIEW_CHARS = 500  # head-of-part preview, for question generation


def main():
    # We need full context. The exploratory_adversarial/contexts_excerpts.csv only has
    # excerpts. So merge with full pilot CSV.
    chosen = pd.read_csv(SRC)[["dataset", "index_in_dataset", "length"]]
    full = pd.read_csv(SRC_FULL)[["dataset", "index_in_dataset", "context"]]
    df = chosen.merge(full, on=["dataset", "index_in_dataset"], how="left", validate="one_to_one")

    rows = []
    for _, r in df.iterrows():
        ctx = str(r["context"])
        L = len(ctx)
        part_size = L // NUM_PARTS
        for i in range(NUM_PARTS):
            start = i * part_size
            end = (i + 1) * part_size if i < NUM_PARTS - 1 else L
            part_text = ctx[start:end]
            preview = part_text[:PREVIEW_CHARS]
            rows.append({
                "dataset": r["dataset"],
                "index_in_dataset": r["index_in_dataset"],
                "length": int(r["length"]),
                "part_idx": i + 1,
                "part_start": start,
                "part_end": end,
                "part_chars": end - start,
                "preview": preview,
            })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT, index=False)
    print(f"[write] {OUT}: {len(out_df)} rows ({len(df)} contexts × {NUM_PARTS} parts)")
    print(f"[stats] median context length: {df['length'].median():.0f} chars")
    print(f"[stats] median part_chars: {out_df['part_chars'].median():.0f} chars")


if __name__ == "__main__":
    main()
