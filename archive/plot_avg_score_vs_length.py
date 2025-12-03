#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Average Score vs. Effective Length (two plots)

Scores (Y) always from --csv. Effective Length (X) = length × (1 − rate).
For Duo methods, the per-row effective rate uses the available *_ratio_mean
column if present (e.g., duo_0p3_ratio_mean); otherwise we fall back to the
numeric value implied by the rate token (e.g., 0p3 -> 0.3).

We output TWO figures:
1) --out:          method lines + oracle_best:<tag>, context_based:<tag>, query_based:<tag>
2) --out-noc:      same as #1 PLUS neighbor_or_context@{0.5,0.6,0.7,0.8,0.9}:<tag>

Legend tag <tag> is extracted from filenames like: test_scores.<xxx>.utility.csv
(dots preserved).

Changes in this version:
- Removed the MAX_Q cap entirely.
- num_questions is no longer required; if missing, qmax is inferred per-row
  from sim_qi_qj columns and from available *_answer{q} columns in utility/answers.
"""

import argparse
import os
import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# Parse "base_answer7" and "duo_0p5_answer12" etc.
COL_RE = re.compile(r"^(?P<method>[A-Za-z0-9]+)(?:_(?P<rate>0p\d+))?_answer(?P<q>\d+)$")

# Discover Duo per-row ratio-mean columns from the dataframe columns
DUO_MEAN_RE = re.compile(r"^duo_(?P<rate>0p\d+)_ratio_mean$")

# Extract <xxx> from "test_scores.<xxx>.utility.csv"
UTIL_TAG_RE = re.compile(r"^test_scores\.(?P<tag>.+)\.utility$")

# sim column name pattern
SIM_RE = re.compile(r"^sim_q(?P<i>\d+)_q(?P<j>\d+)$")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to input answers CSV (wide)")
    ap.add_argument("--ratios", required=True, help="Path to Duo ratios CSV")
    ap.add_argument("--sims", required=True, help="Path to similarity upper-triangular CSV for queries (per-row)")
    ap.add_argument("--csv-utility", required=True, nargs="+",
                    help="One or more utility CSVs (wide; same column families as answers). Used ONLY to choose winners.")
    ap.add_argument("--out", default="avg_score_vs_efflen_core.png",
                    help="Output PNG without neighbor_or_context points")
    ap.add_argument("--out-noc", default="avg_score_vs_efflen_with_noc.png",
                    help="Output PNG with neighbor_or_context@{0.5..0.9} points")
    return ap.parse_args()


def rate_token_to_float(tok: Optional[str]) -> float:
    if not tok:
        return 0.0
    # "0p3" -> "0.3"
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


def discover_duo_ratio_mean_cols(df_rat: pd.DataFrame) -> Dict[str, str]:
    """
    Return a mapping { '0p3': 'duo_0p3_ratio_mean', '0p5': 'duo_0p5_ratio_mean', ... }
    discovered from the provided ratios dataframe columns.
    """
    out: Dict[str, str] = {}
    for c in df_rat.columns:
        m = DUO_MEAN_RE.match(c)
        if m:
            out[m.group("rate")] = c
    return out


def eff_length_for(ans_row: pd.Series, method: str, rate_token: Optional[str],
                   duo_ratio_mean_cols: Dict[str, str]) -> float:
    length = float(ans_row["length"])
    if method.lower() == "duo":
        if rate_token:
            # Prefer discovered per-row mean column if present; otherwise use numeric fallback
            col = duo_ratio_mean_cols.get(rate_token)
            if col is not None and (col in ans_row) and pd.notna(ans_row[col]):
                rate = float(ans_row[col])
            else:
                rate = rate_token_to_float(rate_token)
        else:
            rate = 0.0
    else:
        rate = rate_token_to_float(rate_token)
    return length * (1.0 - rate)


def compute_method_points(df_ans: pd.DataFrame, duo_ratio_mean_cols: Dict[str, str]) -> pd.DataFrame:
    combos_ans, cols_by_combo_ans, _, _ = build_schema(df_ans.columns)
    rows = []
    for (method, rate_token) in sorted(combos_ans, key=lambda x: (x[0], str(x[1]))):
        cols = cols_by_combo_ans[(method, rate_token)]
        per_row_mean_score = df_ans[cols].mean(axis=1, skipna=True)
        y_avg = float(per_row_mean_score.mean(skipna=True))
        eff_len_row = df_ans.apply(lambda r: eff_length_for(r, method, rate_token, duo_ratio_mean_cols), axis=1)
        x_avg = float(eff_len_row.mean(skipna=True))

        # Sort key for line ordering: for Duo, try the *mean* of discovered per-row ratios if present
        if method.lower() == "duo" and rate_token:
            col = duo_ratio_mean_cols.get(rate_token)
            if col and (col in df_ans.columns):
                rate_sort = float(pd.to_numeric(df_ans[col], errors="coerce").mean(skipna=True))
            else:
                rate_sort = rate_token_to_float(rate_token)
        else:
            rate_sort = rate_token_to_float(rate_token)

        rows.append({
            "method": method,
            "rate_token": rate_token or "0p0",
            "x_avg_efflen": x_avg,
            "y_avg_score": y_avg,
            "rate_sort": rate_sort,
        })
    return pd.DataFrame(rows).sort_values(["method", "rate_sort"]).reset_index(drop=True)


def extract_utility_tag(filepath: str) -> str:
    base = os.path.basename(filepath)
    stem, _ = os.path.splitext(base)
    m = UTIL_TAG_RE.match(stem)
    if m:
        return m.group("tag")
    return stem


def sim_col_name(i: int, j: int) -> str:
    a, b = (i, j) if i < j else (j, i)
    return f"sim_q{a}_q{b}"


def argmax_neighbor_with_val(sims_row: pd.Series, q: int, qmax: int) -> Tuple[Optional[int], Optional[float]]:
    best_j, best_val = None, None
    for j in range(1, qmax + 1):
        if j == q:
            continue
        col = sim_col_name(q, j)
        v = sims_row.get(col, np.nan)
        if pd.isna(v):
            continue
        v = float(v)
        if (best_val is None) or (v > best_val):
            best_val, best_j = v, j
    return best_j, best_val


def infer_qmax_for_row(
    sims_row: pd.Series,
    ans_row: pd.Series,
    colmap_u_by_combo_q: Dict[Tuple[str, Optional[str]], Dict[int, str]],
    colmap_a_by_combo_q: Dict[Tuple[str, Optional[str]], Dict[int, str]],
) -> int:
    """
    Determine qmax for this row using the following precedence:
    1) num_questions from sims_row (if present and valid)
    2) from sims_row's sim_qi_qj columns (largest i or j with a non-NaN value)
    3) from utility column maps (largest q seen in any combo)
    4) from answers column maps (largest q seen in any combo)
    Returns >=1; if nothing found, raises ValueError.
    """
    # 1) explicit num_questions
    if "num_questions" in sims_row and pd.notna(sims_row["num_questions"]):
        try:
            qmax = int(sims_row["num_questions"])
            if qmax >= 1:
                return qmax
        except Exception:
            pass

    candidates = []

    # 2) parse sim columns present and non-NaN in this row
    for name, val in sims_row.items():
        m = SIM_RE.match(str(name))
        if m and pd.notna(val):
            i = int(m.group("i"))
            j = int(m.group("j"))
            candidates.append(max(i, j))

    # 3) from utility schema (largest q index across combos)
    if colmap_u_by_combo_q:
        max_q_util = max((max(d.keys()) for d in colmap_u_by_combo_q.values() if d), default=None)
        if max_q_util is not None:
            candidates.append(max_q_util)

    # 4) from answers schema
    if colmap_a_by_combo_q:
        max_q_ans = max((max(d.keys()) for d in colmap_a_by_combo_q.values() if d), default=None)
        if max_q_ans is not None:
            candidates.append(max_q_ans)

    if not candidates:
        raise ValueError("Unable to infer qmax: no num_questions, no sim_qi_qj, and no *_answer{q} columns found.")
    return int(max(candidates))


def compute_oracle_and_context_points(df_util_m: pd.DataFrame,
                                      df_ans_m: pd.DataFrame,
                                      duo_ratio_mean_cols: Dict[str, str]):
    combos_u, _, colmap_u_by_combo_q, all_qs = build_schema(df_util_m.columns)
    _, _, colmap_a_by_combo_q, _ = build_schema(df_ans_m.columns)
    df_ans_idx = df_ans_m.set_index(["dataset", "index_in_dataset"])

    # Oracle
    oracle_scores, oracle_xs = [], []
    for _, util_row in df_util_m.iterrows():
        key = (util_row["dataset"], util_row["index_in_dataset"])
        if key not in df_ans_idx.index:
            continue
        ans_row = df_ans_idx.loc[key]
        for q in all_qs:
            best_val, best_combo = None, None
            for combo in combos_u:
                col = colmap_u_by_combo_q[combo].get(q)
                if not col:
                    continue
                v = util_row.get(col, np.nan)
                if pd.isna(v):
                    continue
                v = float(v)
                if (best_val is None) or (v > best_val):
                    best_val, best_combo = v, combo
            if best_combo is None:
                continue
            ans_col = colmap_a_by_combo_q.get(best_combo, {}).get(q)
            if not ans_col:
                continue
            score = ans_row.get(ans_col, np.nan)
            if pd.isna(score):
                continue
            oracle_scores.append(float(score))
            mth, rtok = best_combo
            oracle_xs.append(eff_length_for(ans_row, mth, rtok, duo_ratio_mean_cols))

    if len(oracle_scores) == 0:
        raise ValueError("Could not compute oracle_best: no valid selections with answer scores found.")
    oracle_y = float(np.nanmean(oracle_scores))
    oracle_x = float(np.nanmean(oracle_xs))

    # Context-based (choose one combo per row)
    cb_scores_means, cb_xs = [], []
    for _, util_row in df_util_m.iterrows():
        key = (util_row["dataset"], util_row["index_in_dataset"])
        if key not in df_ans_idx.index:
            continue
        ans_row = df_ans_idx.loc[key]

        best_sum, best_combo = None, None
        for combo in combos_u:
            qmap = colmap_u_by_combo_q[combo]
            vals = [util_row.get(c, np.nan) for c in qmap.values()]
            arr = pd.to_numeric(pd.Series(vals), errors="coerce")
            if not arr.notna().any():
                continue
            s = float(arr.sum(skipna=True))
            if (best_sum is None) or (s > best_sum):
                best_sum, best_combo = s, combo
        if best_combo is None:
            continue

        a_qmap = colmap_a_by_combo_q.get(best_combo, {})
        a_cols = [c for _, c in sorted(a_qmap.items())]
        if not a_cols:
            continue
        arr_scores = pd.to_numeric(pd.Series([ans_row.get(c, np.nan) for c in a_cols]), errors="coerce")
        if not arr_scores.notna().any():
            continue
        cb_scores_means.append(float(arr_scores.mean(skipna=True)))
        mth, rtok = best_combo
        cb_xs.append(eff_length_for(ans_row, mth, rtok, duo_ratio_mean_cols))

    if len(cb_scores_means) == 0:
        raise ValueError("Could not compute context_based: no valid rows with answer scores.")
    cb_y = float(np.nanmean(cb_scores_means))
    cb_x = float(np.nanmean(cb_xs))

    return (oracle_x, oracle_y), (cb_x, cb_y)


def compute_query_based_point(
    df_util_m: pd.DataFrame,
    df_ans_m: pd.DataFrame,
    df_sims: pd.DataFrame,
    duo_ratio_mean_cols: Dict[str, str],
) -> Tuple[float, float]:
    combos_u, _, colmap_u_by_combo_q, _ = build_schema(df_util_m.columns)
    _, _, colmap_a_by_combo_q, _ = build_schema(df_ans_m.columns)

    df_ans_idx = df_ans_m.set_index(["dataset", "index_in_dataset"])
    df_sims_idx = df_sims.set_index(["dataset", "index_in_dataset"])

    scores, efflens = [], []

    for _, util_row in df_util_m.iterrows():
        key = (util_row["dataset"], util_row["index_in_dataset"])
        if key not in df_ans_idx.index or key not in df_sims_idx.index:
            continue
        ans_row = df_ans_idx.loc[key]
        sims_row = df_sims_idx.loc[key]

        qmax = infer_qmax_for_row(sims_row, ans_row, colmap_u_by_combo_q, colmap_a_by_combo_q)

        for q in range(1, qmax + 1):
            j_star, _ = argmax_neighbor_with_val(sims_row, q, qmax)
            if j_star is None:
                continue

            # Argmax method×rate on neighbor j*
            best_val, best_combo = None, None
            for combo in combos_u:
                col = colmap_u_by_combo_q[combo].get(j_star)
                if not col:
                    continue
                v = util_row.get(col, np.nan)
                if pd.isna(v):
                    continue
                v = float(v)
                if (best_val is None) or (v > best_val):
                    best_val, best_combo = v, combo
            if best_combo is None:
                continue

            ans_col = colmap_a_by_combo_q.get(best_combo, {}).get(q)
            if not ans_col:
                continue
            score = ans_row.get(ans_col, np.nan)
            if pd.isna(score):
                continue
            scores.append(float(score))
            mth, rtok = best_combo
            efflens.append(eff_length_for(ans_row, mth, rtok, duo_ratio_mean_cols))

    if len(scores) == 0:
        raise ValueError("Could not compute query_based: no valid (row,q) after similarity + selection.")
    y_avg = float(np.nanmean(scores))
    x_avg = float(np.nanmean(efflens))
    return x_avg, y_avg


def compute_neighbor_or_context_point(
    df_util_m: pd.DataFrame,
    df_ans_m: pd.DataFrame,
    df_sims: pd.DataFrame,
    thresh: float,
    duo_ratio_mean_cols: Dict[str, str],
) -> Tuple[float, float]:
    """For each (row,q), if max neighbor sim ≥ thresh use query_based; else use row's context_based combo."""
    combos_u, _, colmap_u_by_combo_q, _ = build_schema(df_util_m.columns)
    _, _, colmap_a_by_combo_q, _ = build_schema(df_ans_m.columns)

    df_ans_idx = df_ans_m.set_index(["dataset", "index_in_dataset"])
    df_sims_idx = df_sims.set_index(["dataset", "index_in_dataset"])

    scores, efflens = [], []

    for _, util_row in df_util_m.iterrows():
        key = (util_row["dataset"], util_row["index_in_dataset"])
        if key not in df_ans_idx.index or key not in df_sims_idx.index:
            continue
        ans_row = df_ans_idx.loc[key]
        sims_row = df_sims_idx.loc[key]

        # Precompute the row's context-based best combo
        best_sum, cb_combo = None, None
        for combo in combos_u:
            qmap = colmap_u_by_combo_q[combo]
            vals = [util_row.get(c, np.nan) for c in qmap.values()]
            arr = pd.to_numeric(pd.Series(vals), errors="coerce")
            if not arr.notna().any():
                continue
            s = float(arr.sum(skipna=True))
            if (best_sum is None) or (s > best_sum):
                best_sum, cb_combo = s, combo

        qmax = infer_qmax_for_row(sims_row, ans_row, colmap_u_by_combo_q, colmap_a_by_combo_q)

        for q in range(1, qmax + 1):
            chosen_combo = None

            # Find neighbor and decide
            j_star, sim_val = argmax_neighbor_with_val(sims_row, q, qmax)
            if j_star is not None and (sim_val is not None) and (sim_val >= thresh):
                # Use neighbor's argmax combo at j*
                best_val, best_combo = None, None
                for combo in combos_u:
                    col = colmap_u_by_combo_q[combo].get(j_star)
                    if not col:
                        continue
                    v = util_row.get(col, np.nan)
                    if pd.isna(v):
                        continue
                    v = float(v)
                    if (best_val is None) or (v > best_val):
                        best_val, best_combo = v, combo
                chosen_combo = best_combo
            else:
                # Fall back to context-based combo
                chosen_combo = cb_combo

            if chosen_combo is None:
                continue

            ans_col = colmap_a_by_combo_q.get(chosen_combo, {}).get(q)
            if not ans_col:
                continue
            score = ans_row.get(ans_col, np.nan)
            if pd.isna(score):
                continue
            scores.append(float(score))
            mth, rtok = chosen_combo
            efflens.append(eff_length_for(ans_row, mth, rtok, duo_ratio_mean_cols))

    if len(scores) == 0:
        raise ValueError("Could not compute neighbor_or_context: no valid (row,q) after rule application.")
    y_avg = float(np.nanmean(scores))
    x_avg = float(np.nanmean(efflens))
    return x_avg, y_avg


def plot_core(ax, pts, csv_utility_paths, df_util_list, df_ans, df_sims, duo_ratio_mean_cols):
    """Plot method lines + oracle_best/context_based/query_based (NO neighbor_or_context)."""
    # method lines
    for method, sub in pts.groupby("method"):
        sub = sub.sort_values("rate_sort")
        ax.plot(sub["x_avg_efflen"], sub["y_avg_score"], marker="o", linestyle="-", label=method)

    # color map per utility file
    cmap = cm.get_cmap("tab10")
    colors = [cmap(i % 10) for i in range(len(csv_utility_paths))]

    # small markers
    S_ORACLE = 100
    S_CONTEXT = 90
    S_QUERY = 80

    for idx, (util_path, df_util_raw) in enumerate(zip(csv_utility_paths, df_util_list)):
        tag = extract_utility_tag(util_path)
        color = colors[idx]

        # oracle & context
        (oracle_x, oracle_y), (cb_x, cb_y) = compute_oracle_and_context_points(df_util_raw, df_ans, duo_ratio_mean_cols)
        ax.scatter([oracle_x], [oracle_y], marker="*", s=S_ORACLE, edgecolors="black",
                   linewidths=0.6, color=color, label=f"oracle_best: {tag}")
        ax.scatter([cb_x], [cb_y], marker="P", s=S_CONTEXT, edgecolors="black",
                   linewidths=0.6, color=color, label=f"context_based: {tag}")

        # query_based
        qb_x, qb_y = compute_query_based_point(df_util_raw, df_ans, df_sims, duo_ratio_mean_cols)
        ax.scatter([qb_x], [qb_y], marker="X", s=S_QUERY, edgecolors="black",
                   linewidths=0.6, color=color, label=f"query_based: {tag}")

    ax.set_xlabel("Average Effective Length = mean(length × (1 − rate))")
    ax.set_ylabel("Average Score (from --csv)")
    ax.set_title("Average Score vs. Effective Length (core)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(title="Method / Benchmarks", fontsize=9, ncols=2)


def plot_with_noc(ax, pts, csv_utility_paths, df_util_list, df_ans, df_sims, duo_ratio_mean_cols):
    """Same as core, plus neighbor_or_context@{0.5..0.9}."""
    # method lines
    for method, sub in pts.groupby("method"):
        sub = sub.sort_values("rate_sort")
        ax.plot(sub["x_avg_efflen"], sub["y_avg_score"], marker="o", linestyle="-", label=method)

    cmap = cm.get_cmap("tab10")
    colors = [cmap(i % 10) for i in range(len(csv_utility_paths))]

    # small markers
    S_ORACLE = 100
    S_CONTEXT = 90
    S_QUERY = 80
    S_THRESH = 70

    thresh_values = [0.5, 0.6, 0.7, 0.8, 0.9]
    thresh_markers = {
        0.5: "d",   # thin diamond
        0.6: "v",   # triangle down
        0.7: "^",   # triangle up
        0.8: "s",   # square
        0.9: "D",   # thick diamond
    }

    for idx, (util_path, df_util_raw) in enumerate(zip(csv_utility_paths, df_util_list)):
        tag = extract_utility_tag(util_path)
        color = colors[idx]

        # oracle & context
        (oracle_x, oracle_y), (cb_x, cb_y) = compute_oracle_and_context_points(df_util_raw, df_ans, duo_ratio_mean_cols)
        ax.scatter([oracle_x], [oracle_y], marker="*", s=S_ORACLE, edgecolors="black",
                   linewidths=0.6, color=color, label=f"oracle_best: {tag}")
        ax.scatter([cb_x], [cb_y], marker="P", s=S_CONTEXT, edgecolors="black",
                   linewidths=0.6, color=color, label=f"context_based: {tag}")

        # query_based
        qb_x, qb_y = compute_query_based_point(df_util_raw, df_ans, df_sims, duo_ratio_mean_cols)
        ax.scatter([qb_x], [qb_y], marker="X", s=S_QUERY, edgecolors="black",
                   linewidths=0.6, color=color, label=f"query_based: {tag}")

        # neighbor_or_context @ multiple thresholds
        for t in thresh_values:
            noc_x, noc_y = compute_neighbor_or_context_point(df_util_raw, df_ans, df_sims, thresh=t,
                                                             duo_ratio_mean_cols=duo_ratio_mean_cols)
            ax.scatter([noc_x], [noc_y], marker=thresh_markers[t], s=S_THRESH,
                       edgecolors="black", linewidths=0.6, color=color,
                       label=f"neighbor_or_context@{t:.1f}: {tag}")

    ax.set_xlabel("Average Effective Length = mean(length × (1 − rate))")
    ax.set_ylabel("Average Score (from --csv)")
    ax.set_title("Average Score vs. Effective Length (+ neighbor_or_context@{0.5..0.9})")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(title="Method / Benchmarks", fontsize=9, ncols=2)


def main():
    args = parse_args()

    # Load base CSVs
    df_ans_raw = pd.read_csv(args.csv)
    df_rat = pd.read_csv(args.ratios)
    df_sims = pd.read_csv(args.sims)

    need_ans = {"dataset", "index_in_dataset", "length"}
    if not need_ans.issubset(df_ans_raw.columns):
        raise ValueError("Answers CSV must include 'dataset', 'index_in_dataset', 'length'.")
    if not {"dataset", "index_in_dataset"}.issubset(df_rat.columns):
        raise ValueError("Ratios CSV must include 'dataset' and 'index_in_dataset'.")
    # NOTE: num_questions is no longer required in df_sims
    if not {"dataset", "index_in_dataset"}.issubset(df_sims.columns):
        raise ValueError("Sims CSV must include at least 'dataset' and 'index_in_dataset' plus sim_q*_q* columns.")

    # Merge Duo means into answers (only the *_ratio_mean columns we need)
    available_duo_means = [c for c in df_rat.columns if c.startswith("duo_") and c.endswith("_ratio_mean")]
    keep_cols = ["dataset", "index_in_dataset"] + available_duo_means
    df_ans = pd.merge(df_ans_raw, df_rat[keep_cols],
                      on=["dataset", "index_in_dataset"],
                      how="left", validate="one_to_one")

    # Dynamically discover Duo mean columns, e.g., {'0p3': 'duo_0p3_ratio_mean', ...}
    duo_ratio_mean_cols = discover_duo_ratio_mean_cols(df_ans)

    # Points for method lines
    pts = compute_method_points(df_ans, duo_ratio_mean_cols)

    # Load all utility CSVs up-front
    df_utils = []
    for util_path in args.csv_utility:
        df_util_raw = pd.read_csv(util_path)
        if not {"dataset", "index_in_dataset"}.issubset(df_util_raw.columns):
            raise ValueError(f"Utility CSV '{util_path}' must include 'dataset' and 'index_in_dataset'.")
        df_utils.append(df_util_raw)

    # Figure #1: core
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    plot_core(ax1, pts, args.csv_utility, df_utils, df_ans, df_sims, duo_ratio_mean_cols)
    fig1.tight_layout()
    fig1.savefig(args.out, dpi=300)
    print(f"✅ Saved core plot (no neighbor_or_context) to {args.out}")

    # Figure #2: with neighbor_or_context thresholds
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    plot_with_noc(ax2, pts, args.csv_utility, df_utils, df_ans, df_sims, duo_ratio_mean_cols)
    fig2.tight_layout()
    fig2.savefig(args.out_noc, dpi=300)
    print(f"✅ Saved plot with neighbor_or_context@{{0.5..0.9}} to {args.out_noc}")

    # Console summary
    print("\nPer-(method,rate) points (from --csv):")
    print(pts[["method", "rate_token", "x_avg_efflen", "y_avg_score"]].to_string(index=False))


if __name__ == "__main__":
    main()
