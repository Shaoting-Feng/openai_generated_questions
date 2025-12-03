#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute per-context utility sums from:
  1) First CSV: contains answers/utilities for base, duo_*, kvzip_* per question.
  2) Second CSV: contains upper-triangular pairwise similarities between questions.

Outputs:
  - --plot: bar chart of average utility across contexts for all strategies

Changes:
  - Strict mode always ON.
  - num_questions inferred per-row.
  - Removed random/average variants.
  - neighbor_method_sum → query_based
  - best_method_per_context_sum → context_based
  - Removed per-context print preview.
"""

import argparse
import math
import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ANSWER_COL_RE = re.compile(r"^(?P<method>.+)_answer(?P<q>\d+)$")
SIM_COL_RE = re.compile(r"^sim_q(?P<i>\d+)_q(?P<j>\d+)$")

def parse_args():
    p = argparse.ArgumentParser(description="Per-context utility sums from answers and similarities.")
    p.add_argument("--first", required=True, help="First CSV (answers/utilities)")
    p.add_argument("--sims", required=True, help="Second CSV (pairwise similarities, upper triangular)")
    p.add_argument("--plot", required=True, help="Output image path for the summary bar chart")
    p.add_argument("--seed", type=int, default=123, help="Random seed (for reproducibility)")
    return p.parse_args()

def discover_methods(answer_cols: List[str]) -> List[str]:
    methods, seen = [], set()
    for c in answer_cols:
        m = ANSWER_COL_RE.match(c)
        if m:
            method = m.group("method")
            if method not in seen:
                seen.add(method)
                methods.append(method)
    base_first = [m for m in methods if m == "base"]
    others = sorted([m for m in methods if m != "base"])
    return base_first + others

def infer_num_questions_from_index(idx) -> int:
    max_q = 0
    for col in idx:
        m = ANSWER_COL_RE.match(col)
        if m:
            q = int(m.group("q"))
            max_q = max(max_q, q)
    return max_q

def build_sim_lookup(sim_row: pd.Series, n_q: int) -> np.ndarray:
    S = np.full((n_q, n_q), -np.inf, dtype=float)
    np.fill_diagonal(S, 1.0)
    for col, val in sim_row.items():
        m = SIM_COL_RE.match(col)
        if not m:
            continue
        i = int(m.group("i")); j = int(m.group("j"))
        if i < 1 or j < 1 or i > n_q or j > n_q or i >= j:
            continue
        try:
            v = float(val)
        except Exception:
            v = float("nan")
        if not math.isnan(v):
            S[i-1, j-1] = v
            S[j-1, i-1] = v
    return S

def per_row_utilities(row: pd.Series, methods: List[str], n_q: int) -> Dict[str, np.ndarray]:
    """Strict ON: any missing <method>_answer{q} column raises."""
    utils: Dict[str, np.ndarray] = {}
    for method in methods:
        arr = np.full(n_q, np.nan, dtype=float)
        for q in range(1, n_q + 1):
            col = f"{method}_answer{q}"
            if col not in row:
                raise KeyError(f"Missing column: {col}")
            try:
                arr[q - 1] = float(row[col])
            except Exception:
                arr[q - 1] = np.nan
        utils[method] = arr
    return utils

def argmax_ignore_nan(values: np.ndarray) -> int:
    x = values.copy()
    mask_nan = np.isnan(x)
    if mask_nan.all():
        return 0
    x[mask_nan] = -np.inf
    return int(np.nanargmax(x))

def best_method_index_per_question(utils: Dict[str, np.ndarray]) -> np.ndarray:
    methods = list(utils.keys())
    U = np.stack([utils[m] for m in methods], axis=1)
    n_q, _ = U.shape
    return np.array([argmax_ignore_nan(U[j]) for j in range(n_q)], dtype=int)

def compute_query_based_sum(utils: Dict[str, np.ndarray], S: np.ndarray) -> float:
    """query_based = neighbor_method_sum"""
    methods = list(utils.keys())
    U = np.stack([utils[m] for m in methods], axis=1)
    n_q, _ = U.shape
    best_m_for_j = best_method_index_per_question(utils)
    total = 0.0
    for i in range(n_q):
        sims = S[i].copy()
        sims[i] = -np.inf
        j = int(np.nanargmax(sims))
        v = U[i, best_m_for_j[j]]
        if not np.isnan(v):
            total += float(v)
    return total

def compute_fixed_sums(utils: Dict[str, np.ndarray]) -> Dict[str, float]:
    return {f"{m}_sum": float(np.nansum(arr)) for m, arr in utils.items()}

def compute_best_sum(utils: Dict[str, np.ndarray]) -> float:
    U = np.stack([utils[m] for m in utils], axis=1)
    per_q_max = np.nanmax(U, axis=1)
    per_q_max[np.isnan(per_q_max)] = 0.0
    return float(np.sum(per_q_max))

def best_fixed_method_index_and_sum(utils: Dict[str, np.ndarray]) -> Tuple[int, float]:
    methods = list(utils.keys())
    sums = np.array([np.nansum(utils[m]) for m in methods], dtype=float)
    idx = int(np.nanargmax(sums)) if sums.size else 0
    val = float(sums[idx]) if sums.size else 0.0
    return idx, val

def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    df_ans = pd.read_csv(args.first)
    df_sims = pd.read_csv(args.sims)

    key_cols = ["dataset", "index_in_dataset"]
    if not set(key_cols).issubset(df_ans.columns) or not set(key_cols).issubset(df_sims.columns):
        raise ValueError("Both CSVs must include 'dataset' and 'index_in_dataset' columns.")

    keep_cols = [c for c in df_ans.columns if ANSWER_COL_RE.match(c)]
    methods = discover_methods(keep_cols)
    if not methods:
        raise ValueError("No *_answer{q} columns found in the first CSV.")
    sims_map = df_sims.set_index(key_cols)

    rows = []
    for _, row in df_ans.iterrows():
        key = tuple(row[c] for c in key_cols)
        if key not in sims_map.index:
            continue
        n_q = infer_num_questions_from_index(row.index)
        if n_q == 0:
            continue

        utils = per_row_utilities(row, methods, n_q)
        sim_row = sims_map.loc[key]
        S = build_sim_lookup(sim_row, n_q)

        fixed_sums = compute_fixed_sums(utils)
        best_sum = compute_best_sum(utils)
        query_based = compute_query_based_sum(utils, S)
        _, best_fixed_val = best_fixed_method_index_and_sum(utils)
        context_based = float(best_fixed_val)

        out = {
            "dataset": row["dataset"],
            "index_in_dataset": row["index_in_dataset"],
            "num_questions": n_q,
            "best_sum": best_sum,
            "query_based": query_based,
            "context_based": context_based,
        }
        out.update(fixed_sums)
        rows.append(out)

    if not rows:
        raise ValueError("No overlapping contexts or valid rows found.")
    df_out = pd.DataFrame(rows)

    strategy_cols = ["best_sum", "query_based", "context_based"]
    strategy_cols += [c for c in df_out.columns if c.endswith("_sum") and c not in strategy_cols]

    means = df_out[strategy_cols].mean(numeric_only=True)
    print("\n=== Average utility across contexts ===")
    print(means.sort_values(ascending=False).to_string())

    plt.figure(figsize=(max(8, 0.5 * len(means)), 5))
    plt.bar(range(len(means)), means.values)
    plt.xticks(range(len(means)), means.index, rotation=45, ha="right")
    plt.ylabel("Average utility sum (across contexts)")
    plt.title("Utility comparison: best / query_based / context_based / fixed methods")
    plt.tight_layout()
    plt.savefig(args.plot, dpi=200)
    plt.close()
    print(f"\nPlot saved to: {args.plot}")

if __name__ == "__main__":
    main()
