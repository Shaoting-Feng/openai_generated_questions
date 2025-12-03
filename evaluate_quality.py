#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
This script evaluates model answers by computing cosine similarity between
SentenceTransformer embeddings (MiniLM-L6-v2) of reference answers and
hypothesis answers. Text columns ending with `answer{i}` are replaced with
scores.

Behavior:
  • If --use-base: use base_answer{i} as the reference.
  • Otherwise: use answer{i} as the reference.
  • Empty hypothesis -> 0.0 when --keep-empty-zero (default).
  • All plain answer{i} columns are dropped in the final output.

Arguments
---------
--in (required)
    Input CSV file.

--out (required)
    Output CSV with similarity scores.

--keep-empty-zero (default: true)
    Empty hypothesis scores as 0.0.

--use-base (default: false)
    Use base_answer{i} as the gold reference instead of answer{i}.

Example
-------
python3 evaluate_quality.py \
    --in results_2_139/presses_answers_combined_with_h2o_higher.csv \
    --out results_2_139/relative_scores_2only.csv \
    --use-base
"""


import argparse
import math
import re
from typing import List, Tuple, Iterable, Dict, Optional

import pandas as pd
from sentence_transformers import SentenceTransformer, util

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_csv", required=True, help="Path to input CSV.")
    ap.add_argument("--out", dest="out_csv", required=True, help="Path to output CSV.")
    ap.add_argument(
        "--keep-empty-zero",
        action="store_true",
        default=True,
        help="Empty hypothesis -> 0.0 (default: True).",
    )
    ap.add_argument(
        "--use-base",
        action="store_true",
        default=False,
        help=(
            "Use 'base_answer{i}' as gold reference. "
            "If not set, use 'answer{i}' as gold reference (if present)."
        ),
    )
    return ap.parse_args()

# Global embedding model and cache
_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
_EMB_CACHE: Dict[str, "torch.Tensor"] = {}

def _is_empty(text) -> bool:
    """Treat None/NaN/empty-string as empty. Note: strings of only spaces are NOT treated as empty."""
    if text is None:
        return True
    if isinstance(text, float):
        try:
            # pandas NaN check
            return pd.isna(text)
        except Exception:
            pass
    if isinstance(text, str):
        return text == ""
    return False

def _to_str(text) -> str:
    """Convert to string without altering content semantics; caller guarantees not empty/NaN."""
    if isinstance(text, str):
        return text
    return str(text)

def _embed(raw_text: str):
    """Get (and cache) embedding for a raw string."""
    e = _EMB_CACHE.get(raw_text)
    if e is None:
        e = _MODEL.encode(raw_text, convert_to_tensor=True)
        _EMB_CACHE[raw_text] = e
    return e

ANSWER_SUFFIX_RE = re.compile(r"answer(\d+)$")
BARE_ANSWER_RE   = re.compile(r"^answer(\d+)$")
BASE_PREFIX = "base_"

def collect_question_indices(columns: Iterable[str]) -> List[int]:
    """
    Find all question indices i for which there exists at least one column
    whose name ends with 'answer{i}' (e.g., 'answer3', 'base_answer3', 'kvzip_answer3').
    """
    idxs = []
    for col in columns:
        m = ANSWER_SUFFIX_RE.search(col)
        if m:
            idxs.append(int(m.group(1)))
    return sorted(set(idxs))

def columns_for_question(
    columns: Iterable[str], q_idx: int, use_base: bool
) -> Tuple[Optional[str], List[str]]:
    """
    For a question index and mode, return:
      - ref_col: name of the reference column for this question
      - other_cols: list of all columns ending with 'answer{q_idx}' except ref_col

    Mode:
      * use_base = True  -> ref_col = 'base_answer{q_idx}' (if exists)
      * use_base = False -> ref_col = 'answer{q_idx}' (if exists)

    If the appropriate ref_col does not exist, returns (None, []).
    """
    cols = list(columns)
    suffix = f"answer{q_idx}"
    base_col = f"base_answer{q_idx}"
    bare_col = f"answer{q_idx}"

    if use_base:
        # Must have base_answer{i} as reference
        if base_col not in cols:
            return None, []
        ref_col = base_col
    else:
        # Must have bare answer{i} as reference
        if bare_col not in cols:
            return None, []
        ref_col = bare_col

    others = []
    for c in cols:
        if c.endswith(suffix) and c != ref_col:
            others.append(c)
    return ref_col, sorted(others)

def main():
    args = parse_args()
    df = pd.read_csv(args.in_csv)
    cols = list(df.columns)

    # Determine question indices by presence of any *answer{i}-suffixed* columns
    q_indices = collect_question_indices(cols)
    if not q_indices:
        raise ValueError("No '...answer{i}' columns found in the CSV.")

    # Build per-question column mappings
    per_q_cols: Dict[int, Tuple[str, List[str]]] = {}
    total_targets = 0
    for qi in q_indices:
        ref_col, other_cols = columns_for_question(cols, qi, args.use_base)
        if ref_col is None:
            continue
        per_q_cols[qi] = (ref_col, other_cols)
        total_targets += len(other_cols)

    if not per_q_cols:
        print("No valid questions with usable reference columns found; nothing to evaluate.")
        # Drop bare answer{i} columns before writing
        final_drop = [c for c in df.columns if BARE_ANSWER_RE.fullmatch(c)]
        if final_drop:
            df = df.drop(columns=final_drop, errors="ignore")
        df.to_csv(args.out_csv, index=False)
        print(len(df.columns))
        return

    if total_targets == 0:
        print("No non-reference answer columns detected; nothing to evaluate.")
        # Drop bare answer{i} columns before writing
        final_drop = [c for c in df.columns if BARE_ANSWER_RE.fullmatch(c)]
        if final_drop:
            df = df.drop(columns=final_drop, errors="ignore")
        df.to_csv(args.out_csv, index=False)
        print(len(df.columns))
        return

    # Process row by row to avoid pandas fragmentation
    for ridx in range(len(df)):
        row = df.iloc[ridx]
        for qi, (ref_col, other_cols) in per_q_cols.items():
            ref_text = row.get(ref_col, None)

            # If reference missing/empty, set all targets to NaN (cannot score)
            if _is_empty(ref_text):
                for oc in other_cols:
                    df.iat[ridx, df.columns.get_loc(oc)] = float("nan")
                # When ref is empty, set ref to NaN to reflect unusable reference.
                df.iat[ridx, df.columns.get_loc(ref_col)] = float("nan")
                continue

            ref_str = _to_str(ref_text)
            ref_emb = _embed(ref_str)

            # Score all other columns for this question
            for oc in other_cols:
                hyp_text = row.get(oc, None)
                if args.keep_empty_zero and _is_empty(hyp_text):
                    score = 0.0
                else:
                    hyp_str = _to_str(hyp_text)
                    hyp_emb = _embed(hyp_str)
                    score = float(util.cos_sim(ref_emb, hyp_emb).item())
                df.iat[ridx, df.columns.get_loc(oc)] = round(float(score), 4)

            # Always set reference column to 1.0 when reference exists
            df.iat[ridx, df.columns.get_loc(ref_col)] = 1.0

        if (ridx + 1) % 50 == 0:
            print(f"Processed {ridx + 1}/{len(df)} rows...")

    # Always drop bare 'answer{i}' columns in the final output
    final_drop = [c for c in df.columns if BARE_ANSWER_RE.fullmatch(c)]
    if final_drop:
        df = df.drop(columns=final_drop, errors="ignore")

    # Write output
    df.to_csv(args.out_csv, index=False)

    # Print number of columns in output CSV (only the integer)
    print(len(df.columns))

    print(f"Done. Wrote scores to: {args.out_csv}")

if __name__ == "__main__":
    main()
