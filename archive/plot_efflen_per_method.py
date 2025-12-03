#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Average Score vs. Effective Length — per-method pages, concatenated into PDFs.

- **No MAX_Q, no --num-questions**: the script auto-detects question indices
  by scanning column names in --csv/--csv-utility ("*_answer{q}") and --sims
  ("sim_q{i}_q{j}").
- **DUO rates detected dynamically**: any per-row column named
  "duo_<rate_token>_ratio_mean" (e.g., duo_0p3_ratio_mean, duo_0p7_ratio_mean)
  will be discovered and used automatically. If a specific per-row column is
  missing for a token, we fall back to the token value (e.g., 0p7 -> 0.7).
- Outputs two PDFs:
    1) --out-pdf:     method lines + oracle_best:<tag>, context_based:<tag>, query_based:<tag>
    2) --out-pdf-noc: same as #1 PLUS neighbor_or_context@{0.5,0.6,0.7,0.8,0.9}:<tag>
- On EACH per-method page, the three points (oracle_best/context_based/query_based)
  are computed by choosing ONLY among {base, <this_page_method>} combinations.
"""

import argparse
import os
import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Set

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.backends.backend_pdf import PdfPages

# Parse "base_answer7" and "duo_0p5_answer12" etc.
COL_RE = re.compile(r"^(?P<method>[A-Za-z0-9]+)(?:_(?P<rate>0p\d+))?_answer(?P<q>\d+)$")

# Extract <xxx> from "test_scores.<xxx>.utility.csv"
UTIL_TAG_RE = re.compile(r"^test_scores\.(?P<tag>.+)\.utility$")

# Similarity column like sim_q3_q17
SIM_RE = re.compile(r"^sim_q(\d+)_q(\d+)$")

# DUO per-row column pattern; captures the rate token (e.g., 0p3)
DUO_MEAN_RE = re.compile(r"^duo_(0p\d+)_ratio_mean$")


# -------------------------
# CLI
# -------------------------

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to input answers CSV (wide)")
    ap.add_argument("--ratios", required=True, help="Path to Duo ratios CSV (per-row *_ratio_mean columns)")
    ap.add_argument("--sims", required=True, help="Path to similarity upper-triangular CSV for queries (per-row)")
    ap.add_argument("--csv-utility", required=True, nargs="+",
                    help="One or more utility CSVs (wide; same column families as answers). Used ONLY to choose winners.")
    ap.add_argument("--out-pdf", default="avg_score_vs_efflen_core_per_method.pdf",
                    help="Output PDF (per-method pages) WITHOUT neighbor_or_context thresholds")
    ap.add_argument("--out-pdf-noc", default="avg_score_vs_efflen_with_noc_per_method.pdf",
                    help="Output PDF (per-method pages) WITH neighbor_or_context@{0.5..0.9}")
    return ap.parse_args()


# -------------------------
# Helpers
# -------------------------

def rate_token_to_float(tok: Optional[str]) -> float:
    if not tok:
        return 0.0
    return float(tok.replace("p", "."))


def duo_ratio_col_name(rate_token: str) -> str:
    """Map a rate token like '0p7' -> 'duo_0p7_ratio_mean'."""
    return f"duo_{rate_token}_ratio_mean"


def detect_duo_rate_tokens(df_rat: pd.DataFrame) -> Set[str]:
    """Find all available DUO per-row mean columns and return their tokens set.
    Example: {'0p3', '0p5', '0p7', '0p75', ...}
    """
    toks: Set[str] = set()
    for c in df_rat.columns:
        m = DUO_MEAN_RE.match(c)
        if m:
            toks.add(m.group(1))
    return toks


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


def detect_question_indices(df_util_m: pd.DataFrame, df_ans_m: pd.DataFrame, df_sims: pd.DataFrame) -> List[int]:
    """Auto-detect the set of question indices by inspecting column names in
    utilities, answers, and sims (no num_questions fallback)."""
    qset: Set[int] = set()

    # From utilities/answers
    for cols in (df_util_m.columns, df_ans_m.columns):
        for c in cols:
            m = COL_RE.match(c)
            if m:
                qset.add(int(m.group("q")))

    # From similarity columns
    for c in df_sims.columns:
        m = SIM_RE.match(c)
        if m:
            qset.add(int(m.group(1)))
            qset.add(int(m.group(2)))

    if not qset:
        raise ValueError("Could not detect any question indices from columns. Expect *_answer{q} or sim_qi_qj columns.")

    return sorted(qset)


def eff_length_for(ans_row: pd.Series, method: str, rate_token: Optional[str]) -> float:
    """Compute effective length for a given (row, method, rate_token).
    DUO uses per-row actual compression when available; otherwise falls back to token value.
    """
    length = float(ans_row["length"])
    if method.lower() == "duo":
        if rate_token:
            col = duo_ratio_col_name(rate_token)
            if (col in ans_row) and pd.notna(ans_row[col]):
                rate = float(ans_row[col])            # per-row actual compression rate
            else:
                rate = rate_token_to_float(rate_token)  # fallback to nominal token
        else:
            rate = 0.0
    else:
        rate = rate_token_to_float(rate_token)
    return length * (1.0 - rate)


def compute_method_points(df_ans: pd.DataFrame, allowed_methods: Set[str]) -> pd.DataFrame:
    """Compute x/y points for ONLY the (method,rate) combos whose 'method' is in allowed_methods."""
    combos_ans, cols_by_combo_ans, _, _ = build_schema(df_ans.columns)
    rows = []
    allowed_lower = {m.lower() for m in allowed_methods}
    for (method, rate_token) in sorted(combos_ans, key=lambda x: (x[0], str(x[1]))):
        if method.lower() not in allowed_lower:
            continue
        cols = cols_by_combo_ans[(method, rate_token)]
        if not cols:
            continue
        per_row_mean_score = df_ans[cols].mean(axis=1, skipna=True)
        y_avg = float(per_row_mean_score.mean(skipna=True))
        eff_len_row = df_ans.apply(lambda r: eff_length_for(r, method, rate_token), axis=1)
        x_avg = float(eff_len_row.mean(skipna=True))
        if method.lower() == "duo" and rate_token:
            col = duo_ratio_col_name(rate_token)
            if col in df_ans.columns:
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
    if not rows:
        return pd.DataFrame(columns=["method", "rate_token", "x_avg_efflen", "y_avg_score", "rate_sort"])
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


def argmax_neighbor_with_val(sims_row: pd.Series, q: int, q_indices: List[int]) -> Tuple[Optional[int], Optional[float]]:
    best_j, best_val = None, None
    for j in q_indices:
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


def filter_df_to_methods(df: pd.DataFrame, allowed_methods: Set[str]) -> pd.DataFrame:
    """Keep only needed columns for {base and allowed_methods} in *_answer{q} layout.
    Always keep 'dataset', 'index_in_dataset', 'length', and any 'duo_*_ratio_mean' columns.
    """
    keep = []
    base_cols = {"dataset", "index_in_dataset", "length"}
    keep.extend([c for c in df.columns if c in base_cols])
    keep.extend([c for c in df.columns if c.startswith("duo_") and c.endswith("_ratio_mean")])

    allowed_lower = {m.lower() for m in allowed_methods}
    for c in df.columns:
        m = COL_RE.match(c)
        if not m:
            continue
        method = m.group("method")
        if method.lower() in allowed_lower:
            keep.append(c)
    keep = list(dict.fromkeys(keep))  # dedupe preserving order
    return df[[c for c in keep if c in df.columns]].copy()


def compute_oracle_and_context_points(df_util_m: pd.DataFrame, df_ans_m: pd.DataFrame):
    combos_u, _, colmap_u_by_combo_q, _ = build_schema(df_util_m.columns)
    _, _, colmap_a_by_combo_q, _ = build_schema(df_ans_m.columns)
    df_ans_idx = df_ans_m.set_index(["dataset", "index_in_dataset"])

    # Oracle
    oracle_scores, oracle_xs = [], []
    for _, util_row in df_util_m.iterrows():
        key = (util_row["dataset"], util_row["index_in_dataset"])
        if key not in df_ans_idx.index:
            continue
        ans_row = df_ans_idx.loc[key]
        for q in sorted({q for d in colmap_u_by_combo_q.values() for q in d.keys()}):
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
            oracle_xs.append(eff_length_for(ans_row, mth, rtok))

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
        cb_xs.append(eff_length_for(ans_row, mth, rtok))

    if len(cb_scores_means) == 0:
        raise ValueError("Could not compute context_based: no valid rows with answer scores.")
    cb_y = float(np.nanmean(cb_scores_means))
    cb_x = float(np.nanmean(cb_xs))

    return (oracle_x, oracle_y), (cb_x, cb_y)


def compute_query_based_point(
    df_util_m: pd.DataFrame,
    df_ans_m: pd.DataFrame,
    df_sims: pd.DataFrame,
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

        q_indices = detect_question_indices(df_util_m, df_ans_m, df_sims)

        for q in q_indices:
            j_star, _ = argmax_neighbor_with_val(sims_row, q, q_indices)
            if j_star is None:
                continue

            # Argmax method×rate on neighbor j* (restricted to df_util_m's columns)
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
            efflens.append(eff_length_for(ans_row, mth, rtok))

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
) -> Tuple[float, float]:
    """For each (row,q), if max neighbor sim ≥ thresh use query_based; else use row's context_based combo.
       All choices are restricted to the combos present in df_util_m/df_ans_m (i.e., {base, this_method})."""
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

        # Precompute the row's context-based best combo (restricted set)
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

        q_indices = detect_question_indices(df_util_m, df_ans_m, df_sims)

        for q in q_indices:
            chosen_combo = None

            # Find neighbor and decide
            j_star, sim_val = argmax_neighbor_with_val(sims_row, q, q_indices)
            if j_star is not None and (sim_val is not None) and (sim_val >= thresh):
                # Use neighbor's argmax combo at j* (restricted set)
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
            efflens.append(eff_length_for(ans_row, mth, rtok))

    if len(scores) == 0:
        raise ValueError("Could not compute neighbor_or_context: no valid (row,q) after rule application.")
    y_avg = float(np.nanmean(scores))
    x_avg = float(np.nanmean(efflens))
    return x_avg, y_avg


def plot_core_page(ax, pts, csv_utility_paths, df_util_list, df_ans, df_sims):
    """Plot method lines + oracle_best/context_based/query_based (restricted to page methods)."""
    # method lines
    for method, sub in pts.groupby("method"):
        sub = sub.sort_values("rate_sort")
        ax.plot(sub["x_avg_efflen"], sub["y_avg_score"], marker="o", linestyle="-", label=method)

    # color per utility file
    cmap = cm.get_cmap("tab10")
    colors = [cmap(i % 10) for i in range(len(csv_utility_paths))]

    # small markers
    S_ORACLE = 100
    S_CONTEXT = 90
    S_QUERY = 80

    for idx, (util_path, df_util_raw) in enumerate(zip(csv_utility_paths, df_util_list)):
        tag = extract_utility_tag(util_path)
        color = colors[idx]

        # IMPORTANT: restrict utility to the same methods present in pts
        allowed = set(pts["method"].str.lower().unique().tolist())
        # build restricted dataframes
        df_util = filter_df_to_methods(df_util_raw, allowed)
        df_ans_m = filter_df_to_methods(df_ans, allowed)

        (oracle_x, oracle_y), (cb_x, cb_y) = compute_oracle_and_context_points(df_util, df_ans_m)
        ax.scatter([oracle_x], [oracle_y], marker="*", s=S_ORACLE, edgecolors="black",
                   linewidths=0.6, color=color, label=f"oracle_best: {tag}")
        ax.scatter([cb_x], [cb_y], marker="P", s=S_CONTEXT, edgecolors="black",
                   linewidths=0.6, color=color, label=f"context_based: {tag}")

        qb_x, qb_y = compute_query_based_point(df_util, df_ans_m, df_sims)
        ax.scatter([qb_x], [qb_y], marker="X", s=S_QUERY, edgecolors="black",
                   linewidths=0.6, color=color, label=f"query_based: {tag}")

    ax.set_xlabel("Average Effective Length = mean(length × (1 − rate))")
    ax.set_ylabel("Average Score (from --csv)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(title="Method / Benchmarks", fontsize=9, ncols=2)


def plot_with_noc_page(ax, pts, csv_utility_paths, df_util_list, df_ans, df_sims):
    """Same as core, plus neighbor_or_context@{0.5..0.9} (restricted to page methods)."""
    for method, sub in pts.groupby("method"):
        sub = sub.sort_values("rate_sort")
        ax.plot(sub["x_avg_efflen"], sub["y_avg_score"], marker="o", linestyle="-", label=method)

    cmap = cm.get_cmap("tab10")
    colors = [cmap(i % 10) for i in range(len(csv_utility_paths))]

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

        allowed = set(pts["method"].str.lower().unique().tolist())
        df_util = filter_df_to_methods(df_util_raw, allowed)
        df_ans_m = filter_df_to_methods(df_ans, allowed)

        (oracle_x, oracle_y), (cb_x, cb_y) = compute_oracle_and_context_points(df_util, df_ans_m)
        ax.scatter([oracle_x], [oracle_y], marker="*", s=S_ORACLE, edgecolors="black",
                   linewidths=0.6, color=color, label=f"oracle_best: {tag}")
        ax.scatter([cb_x], [cb_y], marker="P", s=S_CONTEXT, edgecolors="black",
                   linewidths=0.6, color=color, label=f"context_based: {tag}")

        qb_x, qb_y = compute_query_based_point(df_util, df_ans_m, df_sims)
        ax.scatter([qb_x], [qb_y], marker="X", s=S_QUERY, edgecolors="black",
                   linewidths=0.6, color=color, label=f"query_based: {tag}")

        for t in thresh_values:
            noc_x, noc_y = compute_neighbor_or_context_point(df_util, df_ans_m, df_sims, thresh=t)
            ax.scatter([noc_x], [noc_y], marker=thresh_markers[t], s=S_THRESH,
                       edgecolors="black", linewidths=0.6, color=color,
                       label=f"neighbor_or_context@{t:.1f}: {tag}")

    ax.set_xlabel("Average Effective Length = mean(length × (1 − rate))")
    ax.set_ylabel("Average Score (from --csv)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(title="Method / Benchmarks", fontsize=9, ncols=2)


# -------------------------
# Main
# -------------------------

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
    if not {"dataset", "index_in_dataset"}.issubset(df_sims.columns):
        raise ValueError("Sims CSV must include 'dataset' and 'index_in_dataset' and sim_q*_q* columns.")

    # Detect available DUO tokens (informational; merge keeps the actual columns)
    duo_tokens = detect_duo_rate_tokens(df_rat)
    if duo_tokens:
        print("[info] detected DUO per-row tokens:", ", ".join(sorted(duo_tokens)))

    # Merge duo means into answers (keep only duo_*_ratio_mean)
    duo_mean_cols = [c for c in df_rat.columns if DUO_MEAN_RE.match(c)]
    keep_cols = ["dataset", "index_in_dataset"] + duo_mean_cols
    df_ans = pd.merge(df_ans_raw, df_rat[keep_cols],
                      on=["dataset", "index_in_dataset"],
                      how="left", validate="one_to_one")

    # Load utility CSVs
    df_utils_raw = []
    for util_path in args.csv_utility:
        df_util_raw = pd.read_csv(util_path)
        if not {"dataset", "index_in_dataset"}.issubset(df_util_raw.columns):
            raise ValueError(f"Utility CSV '{util_path}' must include 'dataset' and 'index_in_dataset'.")
        df_utils_raw.append(df_util_raw)

    # Discover methods present in ANSWERS csv
    combos_all, _, _, _ = build_schema(df_ans.columns)
    methods_all = sorted({m for (m, _) in combos_all}, key=str.lower)

    # Require 'base' to exist
    if "base" not in {m.lower() for m in methods_all}:
        raise ValueError("Expected 'base_*_answer{q}' columns in answers CSV.")

    # Per-method pages: for each method != base, create a page with (base + method)
    targets = [m for m in methods_all if m.lower() != "base"]
    if not targets:
        raise ValueError("No non-base methods found; nothing to plot per-method.")

    # Generate CORE PDF
    with PdfPages(args.out_pdf) as pdf_core:
        for meth in targets:
            allowed_set = {"base", meth}
            pts = compute_method_points(filter_df_to_methods(df_ans, allowed_set), allowed_set)
            if pts.empty:
                continue

            fig, ax = plt.subplots(figsize=(10, 6))
            plot_core_page(ax, pts, args.csv_utility, df_utils_raw, df_ans, df_sims)
            ax.set_title(f"Average Score vs. Effective Length — methods: base + {meth}")
            fig.tight_layout()
            pdf_core.savefig(fig)
            plt.close(fig)

    print(f"✅ Wrote per-method CORE PDF to {args.out_pdf}")

    # Generate NOC PDF
    with PdfPages(args.out_pdf_noc) as pdf_noc:
        for meth in targets:
            allowed_set = {"base", meth}
            pts = compute_method_points(filter_df_to_methods(df_ans, allowed_set), allowed_set)
            if pts.empty:
                continue

            fig, ax = plt.subplots(figsize=(10, 6))
            plot_with_noc_page(ax, pts, args.csv_utility, df_utils_raw, df_ans, df_sims)
            ax.set_title(f"Average Score vs. Effective Length (+ neighbor_or_context) — base + {meth}")
            fig.tight_layout()
            pdf_noc.savefig(fig)
            plt.close(fig)

    print(f"✅ Wrote per-method WITH-NOC PDF to {args.out_pdf_noc}")

    # Console summary for quick inspection
    print("\nDetected methods (from --csv):", ", ".join(methods_all))
    print("Per-method pages generated for:", ", ".join(targets))


if __name__ == "__main__":
    main()
