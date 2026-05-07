#!/usr/bin/env python3
"""Merge new method-rate columns from output_newrates.csv into the existing
final_anchored_split/output_anchored.csv to produce a unified output_full.csv
covering all 6 rates × 3 methods + kvzip0.
"""
from pathlib import Path
import pandas as pd

OLD = Path("/home/shaoting/openai_generated_questions/online_reprofile_motivation_0429/final_anchored_split/output_anchored.csv")
NEW = Path("/home/shaoting/openai_generated_questions/online_reprofile_motivation_0429/final_widened_pareto/output_newrates.csv")
OUT = Path("/home/shaoting/openai_generated_questions/online_reprofile_motivation_0429/final_widened_pareto/output_full.csv")


def main():
    old = pd.read_csv(OLD)
    new = pd.read_csv(NEW)
    print(f"old: {old.shape}, new: {new.shape}")
    key = ["dataset", "index_in_dataset"]
    new_only_cols = [c for c in new.columns if c in key or c not in old.columns]
    merged = old.merge(new[new_only_cols], on=key, how="outer")
    merged.to_csv(OUT, index=False)
    print(f"merged: {merged.shape} -> {OUT}")


if __name__ == "__main__":
    main()
