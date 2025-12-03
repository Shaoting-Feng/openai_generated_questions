#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Average Score vs. Effective Length (single figure, with train/test split)

Scores (Y) from --csv answers. Effective Length (X) = length × (1 − rate).

We output ONE figure:
--out: method lines + context_based:<tag> (for each utility CSV)

Legend tag <tag> is extracted from filenames like: test_scores.<xxx>.utility.csv
(dots preserved).

Changes in this version:
- Removed MAX_Q cap entirely.
- num_questions not required.
- Duo method removed from plotting and selection.
- Ratios CSV removed.
- REMOVED oracle_best, query_based, and neighbor_or_context.
- REMOVED --sims and all sim-related code.
- Collapsed to a single output (--out). No --out-noc.
- NEW: Train/test split controlled by --train-ratio (default 0.6 = 3:2).
  For each context and (method, rate):
    * Sort question indices ascending.
    * Use front train_ratio fraction of questions (utility) to choose best (method, rate).
    * Use remaining questions (answers) to evaluate score and effective length.
"""

import argparse
import os
import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# Parse "base_answer7" and "method_0p5_answer12" etc.
COL_RE = re.compile(r"^(?P<method>[A-Za-z0-9]+)(?:_(?P<rate>0p\d+))?_answer(?P<q>\d+)$")
# Extract <xxx> from "test_scores.<xxx>.utility.csv"
UTIL_TAG_RE = re.compile(r"^test_scores\.(?P<tag>.+)\.utility$")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to input answers CSV (wide)")
    ap.add_argument(
        "--csv-utility",
        required=True,
        nargs="+",
        help="One or more utility CSVs (wide; same column families as answers). "
             "Used ONLY to choose winners.",
    )
    ap.add_argument("--out", default="avg_score_vs_efflen.png", help="Output PNG path")
    ap.add_argument(
        "--train-ratio",
        type=float,
        default=0.6,
        help=(
            "Fraction of questions used for training (choosing best method). "
            "Remaining questions are used for testing. "
            "Must be in (0, 1). Default: 0.6 (≈3:2 split)."
        ),
    )
    return ap.parse_args()


def rate_token_to_float(tok: Optional[str]) -> float:
    if not tok:
        return 0.0
    # "0p3" -> 0.3
    return float(tok.replace("p", "."))


def build_schema(columns: List[str]):
    cols_by_combo: Dict[Tuple[str, Optional[str]], List[str]] = defaultdict(list)
    colmap_by_combo_q: Dict[Tuple[str, Optional[str]], Dict[int, str]] = defaultdict(dict)
    qs = set()
    for c in columns:
        m = COL_RE.match(c)
        if not m:
            continue
        method = m.group("method")
        rate_tok = m.group("rate")  # None for base
        q = int(m.group("q"))
        cols_by_combo[(method, rate_tok)].append(c)
        colmap_by_combo_q[(method, rate_tok)][q] = c
        qs.add(q)
    combos = sorted(cols_by_combo.keys(), key=lambda x: (x[0], str(x[1])))
    return combos, cols_by_combo, colmap_by_combo_q, sorted(qs)


def eff_length_for(ans_row: pd.Series, method: str, rate_token: Optional[str]) -> float:
    length = float(ans_row["length"])
    rate = rate_token_to_float(rate_token)
    return length * (1.0 - rate)


def compute_method_points(df_ans: pd.DataFrame) -> pd.DataFrame:
    combos_ans, cols_by_combo_ans, _, _ = build_schema(df_ans.columns)
    rows = []
    for (method, rate_token) in sorted(combos_ans, key=lambda x: (x[0], str(x[1]))):
        # skip Duo curves entirely
        if str(method).lower() == "duo":
            continue
        cols = cols_by_combo_ans[(method, rate_token)]
        per_row_mean_score = df_ans[cols].mean(axis=1, skipna=True)
        y_avg = float(per_row_mean_score.mean(skipna=True))
        eff_len_row = df_ans.apply(lambda r: eff_length_for(r, method, rate_token), axis=1)
        x_avg = float(eff_len_row.mean(skipna=True))
        rate_sort = rate_token_to_float(rate_token)
        rows.append(
            {
                "method": method,
                "rate_token": rate_token or "0p0",
                "x_avg_efflen": x_avg,
                "y_avg_score": y_avg,
                "rate_sort": rate_sort,
            }
        )
    return pd.DataFrame(rows).sort_values(["method", "rate_sort"]).reset_index(drop=True)


def extract_utility_tag(filepath: str) -> str:
    base = os.path.basename(filepath)
    stem, _ = os.path.splitext(base)
    m = UTIL_TAG_RE.match(stem)
    if m:
        return m.group("tag")
    return stem


def compute_context_point(
    df_util_m: pd.DataFrame,
    df_ans_m: pd.DataFrame,
    train_ratio: float,
) -> Tuple[float, float]:
    """
    Choose one combo per context by training on a prefix of questions (utility)
    and testing on the remaining questions (answers), excluding Duo.

    For each context (dataset, index_in_dataset):

      1) From utility CSV:
         - For each (method, rate), get all question indices (q).
         - Sort q ascending, split into (train_qs, test_qs) using train_ratio:
             * train_qs: first floor(train_ratio * n), clipped to [1, n-1]
             * test_qs : rest
         - Use ONLY train_qs of utility to compute a sum and select best (method, rate).
           Combos with no test_qs are ignored for that context.

      2) From answers CSV:
         - For the chosen best (method, rate), find the corresponding answer columns.
         - Sort q ascending and split again similarly into (train_qs_ans, test_qs_ans).
         - Use ONLY test_qs_ans to compute the context's average score.
         - Effective length is computed once per context using eff_length_for
           and the chosen (method, rate).

      3) Aggregate:
         - Return:
             cb_x = mean of effective length over contexts
             cb_y = mean of average scores over contexts
    """
    def split_qs(qs_sorted: List[int]) -> Tuple[List[int], List[int]]:
        """
        Given sorted question indices, split into train/test using train_ratio.
        Ensures at least one question in each split if total >= 2.
        """
        n = len(qs_sorted)
        if n < 2:
            return qs_sorted, []  # caller will skip contexts with no test_qs

        n_train = int(len(qs_sorted) * train_ratio)
        # ensure at least one train and one test
        n_train = max(1, min(n - 1, n_train))

        train_qs = qs_sorted[:n_train]
        test_qs = qs_sorted[n_train:]
        return train_qs, test_qs

    combos_u, _, colmap_u_by_combo_q, _ = build_schema(df_util_m.columns)
    _, _, colmap_a_by_combo_q, _ = build_schema(df_ans_m.columns)

    # exclude Duo from candidate combos for selection
    combos_u = [c for c in combos_u if str(c[0]).lower() != "duo"]

    df_ans_idx = df_ans_m.set_index(["dataset", "index_in_dataset"])

    cb_scores_means, cb_xs = [], []

    for _, util_row in df_util_m.iterrows():
        key = (util_row["dataset"], util_row["index_in_dataset"])
        if key not in df_ans_idx.index:
            continue
        ans_row = df_ans_idx.loc[key]

        best_sum, best_combo = None, None

        # 1) Train on a prefix of questions from utility to choose best combo
        for combo in combos_u:
            qmap = colmap_u_by_combo_q[combo]  # {q -> col_name} in utility
            if not qmap:
                continue

            qs_sorted = sorted(qmap.keys())
            train_qs, test_qs = split_qs(qs_sorted)
            if not test_qs:
                # no test_qs → we cannot evaluate this combo for this context
                continue

            vals = [util_row.get(qmap[q], pd.NA) for q in train_qs]
            arr = pd.to_numeric(pd.Series(vals), errors="coerce")
            if not arr.notna().any():
                continue

            s = float(arr.sum(skipna=True))
            if (best_sum is None) or (s > best_sum):
                best_sum, best_combo = s, combo

        if best_combo is None:
            continue

        # 2) Evaluate using answers on the test part
        a_qmap = colmap_a_by_combo_q.get(best_combo, {})
        if not a_qmap:
            continue

        qs_sorted_ans = sorted(a_qmap.keys())
        train_qs_ans, test_qs_ans = split_qs(qs_sorted_ans)
        if not test_qs_ans:
            # no test questions for this context → skip
            continue

        a_cols = [a_qmap[q] for q in test_qs_ans]
        arr_scores = pd.to_numeric(
            pd.Series([ans_row.get(c, pd.NA) for c in a_cols]),
            errors="coerce",
        )
        if not arr_scores.notna().any():
            continue

        cb_scores_means.append(float(arr_scores.mean(skipna=True)))

        mth, rtok = best_combo
        cb_xs.append(eff_length_for(ans_row, mth, rtok))

    if len(cb_scores_means) == 0:
        raise ValueError(
            "Could not compute context_based: no valid rows with answer scores "
            "after applying train/test split."
        )

    cb_y = float(pd.Series(cb_scores_means).mean(skipna=True))
    cb_x = float(pd.Series(cb_xs).mean(skipna=True))
    return (cb_x, cb_y)


def plot_methods_plus_context(ax, pts, csv_utility_paths, df_util_list, df_ans, train_ratio: float):
    # Method curves
    for method, sub in pts.groupby("method"):
        sub = sub.sort_values("rate_sort")
        ax.plot(
            sub["x_avg_efflen"],
            sub["y_avg_score"],
            marker="o",
            linestyle="-",
            label=method,
        )

    # Context-based points (one per tag), color-coded by tag
    cmap = cm.get_cmap("tab10")
    colors = [cmap(i % 10) for i in range(len(csv_utility_paths))]
    S_CONTEXT = 90

    for idx, (util_path, df_util_raw) in enumerate(zip(csv_utility_paths, df_util_list)):
        tag = extract_utility_tag(util_path)
        color = colors[idx]
        cb_x, cb_y = compute_context_point(df_util_raw, df_ans, train_ratio=train_ratio)
        ax.scatter(
            [cb_x],
            [cb_y],
            marker="P",
            s=S_CONTEXT,
            edgecolors="black",
            linewidths=0.6,
            color=color,
            label=f"context_based: {tag}",
        )

    ax.set_xlabel("Average Effective Length = mean(length × (1 − rate))")
    ax.set_ylabel("Average Score (from --csv)")
    ax.set_title("Average Score vs. Effective Length (methods + context_based)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(title="Method / Benchmarks", fontsize=9, ncols=2)


def main():
    args = parse_args()

    if not (0.0 < args.train_ratio < 1.0):
        raise ValueError("--train-ratio must be in (0, 1).")

    # Load base CSV
    df_ans_raw = pd.read_csv(args.csv)
    need_ans = {"dataset", "index_in_dataset", "length"}
    if not need_ans.issubset(df_ans_raw.columns):
        raise ValueError("Answers CSV must include 'dataset', 'index_in_dataset', 'length'.")

    df_ans = df_ans_raw.copy()

    # Points for method lines
    pts = compute_method_points(df_ans)

    # Load all utility CSVs up-front
    df_utils = []
    for util_path in args.csv_utility:
        df_util_raw = pd.read_csv(util_path)
        if not {"dataset", "index_in_dataset"}.issubset(df_util_raw.columns):
            raise ValueError(
                f"Utility CSV '{util_path}' must include 'dataset' and 'index_in_dataset'."
            )
        df_utils.append(df_util_raw)

    # Single figure
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_methods_plus_context(ax, pts, args.csv_utility, df_utils, df_ans, train_ratio=args.train_ratio)
    fig.tight_layout()
    fig.savefig(args.out, dpi=300)
    print(f"✅ Saved plot (methods + context_based) to {args.out}")

    # Console summary
    print("\nPer-(method,rate) points (from --csv):")
    print(pts[["method", "rate_token", "x_avg_efflen", "y_avg_score"]].to_string(index=False))


if __name__ == "__main__":
    main()
