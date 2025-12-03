#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Evaluate predicted answers against ground-truth `answer{i}` using cosine similarity
of SentenceTransformer embeddings (MiniLM-L6-v2), and replace prediction texts with scores.

Key points:
- Ground truth:       answer{i}            (exactly this column name)
- Predictions:        any column that endswith `answer{i}` but is NOT `answer{i}` itself
                      and NOT starting with `base_`?  (No—`base_answer{i}` IS a prediction)
- Includes `base_answer{i}` and e.g. `duo_0p5_answer{i}`, `kvdiff_0p3_answer{i}`, etc.
- Output:             drop all ground-truth `answer{i}` columns from the CSV.
- Empty prediction -> score 0.0 (no CLI flag; default behavior)
- Missing/empty ground truth -> set scores for that question to NaN.
"""

import argparse
import re
from typing import Dict, Iterable, List, Tuple

import pandas as pd
from sentence_transformers import SentenceTransformer, util


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_csv", required=True, help="Path to input CSV.")
    ap.add_argument("--out", dest="out_csv", required=True, help="Path to output CSV.")
    return ap.parse_args()


# Global embedding model and cache
_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
_EMB_CACHE: Dict[str, "torch.Tensor"] = {}


def _is_empty(val) -> bool:
    """Treat None/NaN/empty-string as empty (spaces-only strings are NOT empty)."""
    if val is None:
        return True
    if isinstance(val, float):
        try:
            return pd.isna(val)
        except Exception:
            pass
    if isinstance(val, str):
        return val == ""
    return False


def _to_str(val) -> str:
    if isinstance(val, str):
        return val
    return str(val)


def _embed(text: str):
    e = _EMB_CACHE.get(text)
    if e is None:
        e = _MODEL.encode(text, convert_to_tensor=True)
        _EMB_CACHE[text] = e
    return e


# Regex helpers
GT_COL_RE = re.compile(r"^answer(?P<q>\d+)$")                 # exactly "answer{i}"
ANY_ANS_RE = re.compile(r"answer(?P<q>\d+)$")                  # endswith "answer{i}"
BASE_PREFIX = "base_"                                          # base_answer{i} also prediction


def collect_questions(columns: Iterable[str]) -> List[int]:
    """
    Prefer discovering questions by presence of *ground truth* answer{i}.
    If none found, fall back to any column ending with answer{i} (e.g., base_answer{i} only).
    """
    q_from_gt = []
    q_from_any = []

    for col in columns:
        m_gt = GT_COL_RE.match(col)
        if m_gt:
            q_from_gt.append(int(m_gt.group("q")))
        m_any = ANY_ANS_RE.search(col)
        if m_any:
            q_from_any.append(int(m_any.group("q")))

    if q_from_gt:
        return sorted(set(q_from_gt))
    return sorted(set(q_from_any))


def columns_for_question(columns: Iterable[str], q: int) -> Tuple[str, List[str]]:
    """
    For question q, return:
      - ground truth column: 'answer{q}'  (may be missing)
      - prediction columns: all columns that endwith 'answer{q}' AND are not exactly 'answer{q}'
        (this includes 'base_answer{q}' and any 'method_rate_answer{q}', etc.)
    """
    gt = f"answer{q}"
    suffix = f"answer{q}"
    preds: List[str] = []
    for c in columns:
        if c.endswith(suffix) and c != gt:
            preds.append(c)
    preds.sort()
    return gt, preds


def main():
    args = parse_args()
    df = pd.read_csv(args.in_csv)
    cols = list(df.columns)

    q_indices = collect_questions(cols)
    if not q_indices:
        raise ValueError("No columns matching 'answer{i}' (GT) or '*answer{i}' (predictions) found.")

    # Build mapping per question
    per_q: Dict[int, Tuple[str, List[str]]] = {}
    total_preds = 0
    for q in q_indices:
        gt_col, pred_cols = columns_for_question(cols, q)
        if not pred_cols:
            continue  # nothing to score for this question
        per_q[q] = (gt_col, pred_cols)
        total_preds += len(pred_cols)

    if not per_q:
        print("No prediction columns found to evaluate; writing input back unchanged.")
        df.to_csv(args.out_csv, index=False)
        return

    for ridx in range(len(df)):
        row = df.iloc[ridx]
        for q, (gt_col, pred_cols) in per_q.items():
            gt_text = row.get(gt_col, None)
            if _is_empty(gt_text):
                # No ground truth → can't score; set predictions to NaN
                for pc in pred_cols:
                    df.iat[ridx, df.columns.get_loc(pc)] = float("nan")
                continue

            gt_str = _to_str(gt_text)
            gt_emb = _embed(gt_str)

            for pc in pred_cols:
                hyp_text = row.get(pc, None)
                if _is_empty(hyp_text):
                    score = 0.0
                else:
                    hyp_str = _to_str(hyp_text)
                    hyp_emb = _embed(hyp_str)
                    score = float(util.cos_sim(hyp_emb, gt_emb).item())
                df.iat[ridx, df.columns.get_loc(pc)] = round(score, 4)

        if (ridx + 1) % 50 == 0:
            print(f"Processed {ridx + 1}/{len(df)} rows...")

    # Drop all GT columns `answer{i}` from output
    drop_gt = [f"answer{q}" for q, (gt_col, _) in per_q.items() if gt_col in df.columns]
    df = df.drop(columns=drop_gt, errors="ignore")

    df.to_csv(args.out_csv, index=False)
    print(f"Done. Scored {total_preds} prediction columns. Wrote: {args.out_csv}")


if __name__ == "__main__":
    main()
