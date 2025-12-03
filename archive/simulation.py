#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Average Score vs. TTFT (with length threshold, dual plots, train/test split)

Plot contents in each figure:
- All (method, rate) where rate > 0 (no base / 0p0 points)
- Global "no compression" baseline
- Global "full prefill" baseline
- Alpha (context-based) points

Axes:
- x-axis: "Total TTFT (s)"
- y-axis: "Average Relative Score"

TTFT models (seconds):
- Fast model (for compressed / threshold-fitting contexts):
    TTFT_fast = 4.0690e-06 * eff_len + 3.8207e-02
- Full prefill model (global baseline, no threshold logic):
    TTFT_full = 3.6648e-05 * length - 3.3655e-02
- Overflow model (for contexts that do NOT fit under the length threshold):
    TTFT_over = 3.4040e-05 * length + 5.7000e-02

Length threshold feature (methods, "no compression", alphas):
- Use a global length_threshold over the SUM of compressed length
  eff_len = length * (1 - rate).
- Sort contexts by eff_len ascending and greedily pack as many as possible
  with cumulative eff_len <= length_threshold.
    * Packed contexts use TTFT_fast(eff_len).
    * Remaining (overflow) contexts use TTFT_over(length).

Full prefill baseline:
- Uses TTFT_full on all contexts (no threshold logic).

Two output figures:
1) args.out
   - Shows ALL alpha points (even if sum of effective length exceeds threshold).
   - x for alphas is TTFT computed with the threshold packing logic.

2) args.out with "_filtered" suffix
   - Same as (1), but alphas are shown ONLY if:
        sum_effective_length <= length_threshold

Printed alpha table:
- Shows total_effective_length (sum of eff_len over all contexts), NOT TTFT.

Train/test split for alphas (per context):
- Controlled by --train-ratio (default 0.6)
- For each context and each (method, rate):
    * Sort question indices q ascending.
    * Use front train_ratio fraction of questions (train) of utility
      to choose the best (method, rate).
    * Use back fraction (1 - train_ratio) of questions (test) of answers
      to evaluate the score.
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

COL_RE = re.compile(r"^(?P<method>[A-Za-z0-9]+)(?:_(?P<rate>0p\d+))?_answer(?P<q>\d+)$")
UTIL_TAG_RE = re.compile(r"^test_scores\.(?P<tag>.+)\.utility$")
LEGEND_TAG_RE = re.compile(r"^relative_scores\.(?P<tag>.+)\.utility$")

# TTFT models (seconds)
TTFT_A = 4.0690e-06
TTFT_B = 3.8207e-02
TTFT_FULL_PREFILL_A = 3.6648e-05
TTFT_FULL_PREFILL_B = -3.3655e-02

# Overflow TTFT model (for contexts that cannot fit under length threshold)
TTFT_OVER_A = 3.4040e-05
TTFT_OVER_B = 5.7000e-02


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to input answers CSV (wide)")
    ap.add_argument(
        "--csv-utility",
        required=True,
        nargs="+",
        help=(
            "One or more utility CSVs (wide; same column families as answers). "
            "Used ONLY to choose winners (context-based alpha points)."
        ),
    )
    ap.add_argument(
        "--out",
        default="avg_score_vs_ttft_core.png",
        help="Output PNG base filename for main plot (unfiltered). "
             "A second plot with filtered alphas will be saved with '_filtered' suffix.",
    )
    ap.add_argument(
        "--length-threshold",
        type=float,
        required=True,
        help=(
            "Length threshold for packing contexts under the fast TTFT model. "
            "Uses sum of compressed length (length * (1 - rate)); contexts that "
            "do not fit use the overflow TTFT model."
        ),
    )
    ap.add_argument(
        "--train-ratio",
        type=float,
        default=0.6,
        help=(
            "Fraction of questions used for training (choosing best method). "
            "Remaining questions are used for testing. "
            "Default: 0.6 (i.e., 3:2 split)."
        ),
    )
    return ap.parse_args()


def rate_token_to_float(tok: Optional[str]) -> float:
    if not tok:
        return 0.0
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
        rate_tok = m.group("rate")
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


def eff_ttft_for(ans_row: pd.Series, method: str, rate_token: Optional[str]) -> float:
    eff_len = eff_length_for(ans_row, method, rate_token)
    return TTFT_A * eff_len + TTFT_B


def _unique_context_df(df_ans: pd.DataFrame) -> pd.DataFrame:
    return (
        df_ans[["dataset", "index_in_dataset", "length"]]
        .drop_duplicates(subset=["dataset", "index_in_dataset"])
        .reset_index(drop=True)
    )


def _sum_ttft_with_threshold(
    df_ctx: pd.DataFrame,
    rate: float,
    length_threshold: Optional[float],
) -> float:
    """
    Sum TTFT over unique contexts for a fixed method with given rate.

    If length_threshold is None:
        Uses the fast TTFT model on all contexts with compressed length.
    Else:
        - Compute compressed length eff_len = length * (1 - rate)
        - Sort contexts by eff_len (ascending)
        - Pack as many contexts as possible such that sum(eff_len) <= length_threshold
          -> these use TTFT_fast = TTFT_A * eff_len + TTFT_B
        - Remaining contexts use overflow TTFT:
          TTFT_over = TTFT_OVER_A * length + TTFT_OVER_B
    """
    lengths = df_ctx["length"].astype(float)
    eff_len = lengths * (1.0 - rate)

    if length_threshold is None:
        # All contexts use fast model
        return float((TTFT_A * eff_len + TTFT_B).sum())

    tmp = pd.DataFrame(
        {
            "length": lengths.values,
            "eff_len": eff_len.values,
        }
    ).sort_values("eff_len", ascending=True)

    cum_eff = 0.0
    ttft_sum = 0.0

    for _, row in tmp.iterrows():
        eff = float(row["eff_len"])
        raw = float(row["length"])
        if cum_eff + eff <= length_threshold:
            cum_eff += eff
            ttft_sum += TTFT_A * eff + TTFT_B
        else:
            ttft_sum += TTFT_OVER_A * raw + TTFT_OVER_B

    return float(ttft_sum)


def compute_method_points(
    df_ans: pd.DataFrame,
    length_threshold: Optional[float],
) -> pd.DataFrame:
    """
    Method lines:

    - y: average score over all rows/questions (unchanged)
    - x: SUM total TTFT over UNIQUE contexts, using:
        * _sum_ttft_with_threshold with the given rate and length_threshold.

    Only methods with rate > 0 are kept (no base / 0p0 points).
    """
    combos_ans, cols_by_combo_ans, _, _ = build_schema(df_ans.columns)
    rows = []

    df_ctx = _unique_context_df(df_ans)

    for (method, rate_token) in sorted(combos_ans, key=lambda x: (x[0], str(x[1]))):
        if str(method).lower() == "duo":
            continue

        rate_sort = rate_token_to_float(rate_token)
        # Only keep rate > 0 points; skip base / 0p0 / None
        if rate_sort <= 0.0:
            continue

        cols = cols_by_combo_ans[(method, rate_token)]
        per_row_mean_score = df_ans[cols].mean(axis=1, skipna=True)
        y_avg = float(per_row_mean_score.mean(skipna=True))

        x_sum_ttft = _sum_ttft_with_threshold(df_ctx, rate_sort, length_threshold)

        rows.append(
            {
                "method": method,
                "rate_token": rate_token or "0p0",
                "x_sum_ttft": x_sum_ttft,
                "y_avg_score": y_avg,
                "rate_sort": rate_sort,
            }
        )

    return pd.DataFrame(rows).sort_values(["method", "rate_sort"]).reset_index(drop=True)


def extract_utility_tag(filepath: str) -> str:
    base = os.path.basename(filepath)
    stem, _ = os.path.splitext(base)
    m = LEGEND_TAG_RE.match(stem) or UTIL_TAG_RE.match(stem)
    if not m:
        return stem
    tag = m.group("tag")
    m_alpha = re.search(r"alpha(\d+(?:\.\d+)?)", tag)
    if m_alpha:
        return f"alpha={m_alpha.group(1)}"
    return tag


def _ttft_from_len_map(
    ctx_len_map: Dict[Tuple[str, int], Tuple[float, float]],
    length_threshold: Optional[float],
) -> float:
    """
    Given a map of context -> (raw_len, eff_len),
    compute TTFT using the same length-threshold packing logic.
    """
    if length_threshold is None:
        ttft_sum = 0.0
        for raw_len, eff_len in ctx_len_map.values():
            ttft_sum += TTFT_A * eff_len + TTFT_B
        return float(ttft_sum)

    items = [
        {"raw_len": raw_len, "eff_len": eff_len}
        for (raw_len, eff_len) in ctx_len_map.values()
    ]
    items.sort(key=lambda d: d["eff_len"])

    cum_eff = 0.0
    ttft_sum = 0.0
    for item in items:
        eff = float(item["eff_len"])
        raw = float(item["raw_len"])
        if cum_eff + eff <= length_threshold:
            cum_eff += eff
            ttft_sum += TTFT_A * eff + TTFT_B
        else:
            ttft_sum += TTFT_OVER_A * raw + TTFT_OVER_B

    return float(ttft_sum)


def compute_alpha_stats(
    df_util_m: pd.DataFrame,
    df_ans_m: pd.DataFrame,
    length_threshold: Optional[float],
    train_ratio: float,
) -> Dict[str, float]:
    """
    Compute stats for one alpha (one utility CSV) with configurable train/test split.

    For each context (dataset, index_in_dataset):

      1) In the utility CSV:
         - For each (method, rate), get all available questions.
         - Sort question indices ascending.
         - Split into train/test using train_ratio:
             * train_qs  = first floor(train_ratio * n) (clipped to [1, n-1])
             * test_qs   = remaining questions
         - Use ONLY train_qs utility to choose best (method, rate).

      2) In the answers CSV:
         - For the chosen best (method, rate), find corresponding answer columns.
         - Sort question indices ascending, and split similarly.
         - Use ONLY test_qs answers to compute per-context mean score.
         - Aggregate per-context scores by averaging => y_score.

      3) Length / eff_len:
         - raw_len = ans_row["length"]
         - rate    = rate_token_to_float(rtok)
         - eff_len = raw_len * (1 - rate)
         - ctx_len_map feeds into _ttft_from_len_map for TTFT with threshold.
    """

    def split_qs(qs_sorted: List[int]) -> Tuple[List[int], List[int]]:
        """
        Given sorted question indices, split into train/test using train_ratio.
        Ensures at least one question in each split if total >= 2.
        """
        n = len(qs_sorted)
        if n < 2:
            return qs_sorted, []  # caller will usually skip due to no test_qs

        n_train = int(np.floor(n * train_ratio))
        # ensure at least one train and one test
        n_train = max(1, min(n - 1, n_train))

        train_qs = qs_sorted[:n_train]
        test_qs = qs_sorted[n_train:]
        return train_qs, test_qs

    combos_u, _, colmap_u_by_combo_q, _ = build_schema(df_util_m.columns)
    _, _, colmap_a_by_combo_q, _ = build_schema(df_ans_m.columns)

    # remove duo
    combos_u = [c for c in combos_u if str(c[0]).lower() != "duo"]

    # index answers by (dataset, index_in_dataset)
    df_ans_idx = df_ans_m.set_index(["dataset", "index_in_dataset"])

    cb_scores_means: List[float] = []
    ctx_len_map: Dict[Tuple[str, int], Tuple[float, float]] = {}

    for _, util_row in df_util_m.iterrows():
        key = (util_row["dataset"], util_row["index_in_dataset"])
        if key not in df_ans_idx.index:
            continue
        ans_row = df_ans_idx.loc[key]

        best_sum, best_combo = None, None

        # === 1) Use utility train questions to choose best (method, rate) ===
        for combo in combos_u:
            qmap_u = colmap_u_by_combo_q[combo]   # {q -> col_name} in utility
            if not qmap_u:
                continue

            qs_sorted = sorted(qmap_u.keys())
            train_qs, test_qs = split_qs(qs_sorted)
            if not test_qs:
                # no test questions, skip this combo for this context
                continue

            vals = [util_row.get(qmap_u[q], np.nan) for q in train_qs]
            arr = pd.to_numeric(pd.Series(vals), errors="coerce")
            if not arr.notna().any():
                continue

            s = float(arr.sum(skipna=True))
            if (best_sum is None) or (s > best_sum):
                best_sum, best_combo = s, combo

        if best_combo is None:
            continue

        # === 2) Use answers test questions for evaluation ===
        a_qmap = colmap_a_by_combo_q.get(best_combo, {})
        if not a_qmap:
            continue

        qs_sorted_ans = sorted(a_qmap.keys())
        train_qs_ans, test_qs_ans = split_qs(qs_sorted_ans)
        if not test_qs_ans:
            # no test questions, skip this context
            continue

        a_cols = [a_qmap[q] for q in test_qs_ans]
        arr_scores = pd.to_numeric(
            pd.Series([ans_row.get(c, np.nan) for c in a_cols]),
            errors="coerce",
        )
        if not arr_scores.notna().any():
            continue

        cb_scores_means.append(float(arr_scores.mean(skipna=True)))

        # === 3) Record length / eff_len using best_combo rate ===
        mth, rtok = best_combo
        raw_len = float(ans_row["length"])
        rate = rate_token_to_float(rtok)
        eff_len = raw_len * (1.0 - rate)
        ctx_len_map[key] = (raw_len, eff_len)

    if len(cb_scores_means) == 0:
        raise ValueError(
            "Could not compute context_based: no valid rows with answer scores "
            "after applying train/test split."
        )

    cb_y = float(np.nanmean(cb_scores_means))
    total_eff_len = float(sum(eff for (_, eff) in ctx_len_map.values()))
    x_ttft = _ttft_from_len_map(ctx_len_map, length_threshold)
    n_ctx = len(ctx_len_map)

    return {
        "x_ttft": x_ttft,
        "y_score": cb_y,
        "n_ctx": n_ctx,
        "total_eff_len": total_eff_len,
    }


def _baseline_y_uncompressed(df_ans: pd.DataFrame) -> float:
    """Average score using all uncompressed (rate=None or 0p0) columns across methods."""
    combos, cols_by_combo, _, _ = build_schema(df_ans.columns)
    base_cols = []
    for (method, rate_token), cols in cols_by_combo.items():
        if (rate_token is None) or (rate_token == "0p0"):
            base_cols.extend(cols)
    if not base_cols:
        raise ValueError("No uncompressed columns found to compute baseline quality.")
    per_row_mean_score = df_ans[base_cols].mean(axis=1, skipna=True)
    return float(per_row_mean_score.mean(skipna=True))


def _sum_ttft_no_compression(
    df_ans: pd.DataFrame,
    length_threshold: Optional[float],
) -> float:
    """
    Sum TTFT over unique contexts with NO compression for the 'no compression'
    special point, using the length-threshold packing logic.

    Uses:
        rate = 0.0
        _sum_ttft_with_threshold(df_ctx, rate, length_threshold)
    """
    df_ctx = _unique_context_df(df_ans)
    return _sum_ttft_with_threshold(df_ctx, rate=0.0, length_threshold=length_threshold)


def _sum_ttft_full_prefill(df_ans: pd.DataFrame) -> float:
    """
    Sum TTFT over unique contexts for FULL PREFILL model,
    using its TTFT coefficients on raw length (no threshold logic).
    """
    df_ctx = _unique_context_df(df_ans)
    lengths = df_ctx["length"].astype(float)
    return float((TTFT_FULL_PREFILL_A * lengths + TTFT_FULL_PREFILL_B).sum())


def plot_core(
    ax,
    pts: pd.DataFrame,
    alpha_entries: List[Dict[str, float]],
    length_threshold: Optional[float],
    filter_alphas_by_efflen: bool,
):
    """
    Plot methods, baselines, and alphas onto the given axis.

    alpha_entries: list of dicts:
        {
            "tag": str,
            "x_ttft": float,
            "y_score": float,
            "total_eff_len": float,
        }

    If filter_alphas_by_efflen is True, only alphas with
        total_eff_len <= length_threshold
    are plotted.
    """
    # Baseline fixed method lines (only rate > 0)
    for method, sub in pts.groupby("method"):
        sub = sub.sort_values("rate_sort")
        ax.plot(
            sub["x_sum_ttft"],
            sub["y_avg_score"],
            marker="o",
            linestyle="-",
            label=method,
        )

    cmap = cm.get_cmap("tab10")
    S_CONTEXT = 100
    S_BASELINE = 40  # size for "no compression" and "full prefill"

    # Alpha (context-based) points
    for idx, entry in enumerate(alpha_entries):
        if filter_alphas_by_efflen and (entry["total_eff_len"] > length_threshold):
            continue  # skip this alpha in filtered plot

        color = cmap(idx % 10)
        ax.scatter(
            [entry["x_ttft"]],
            [entry["y_score"]],
            marker="P",
            s=S_CONTEXT,
            edgecolors="black",
            linewidths=0.6,
            color=color,
            label=entry["tag"],
        )

    # Special baseline points (same marker shape/size as methods, different colors)
    y_base = _baseline_y_uncompressed(df_ans_global)
    x_no_comp = _sum_ttft_no_compression(df_ans_global, length_threshold=length_threshold)
    x_full_prefill = _sum_ttft_full_prefill(df_ans_global)

    ax.scatter(
        [x_no_comp],
        [y_base],
        marker="o",
        s=S_BASELINE,
        edgecolors="black",
        linewidths=0.6,
        color="#888888",  # gray
        label="no compression",
    )
    ax.scatter(
        [x_full_prefill],
        [y_base],
        marker="o",
        s=S_BASELINE,
        edgecolors="black",
        linewidths=0.6,
        color="#000000",  # black
        label="full prefill",
    )

    ax.set_xlabel("Total TTFT (s)")
    ax.set_ylabel("Average Relative Score")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(title="Method / Benchmarks", fontsize=9, ncols=2)
    ax.set_xlim(left=0)


# We'll store df_ans globally so plot_core can access it for baselines
df_ans_global: Optional[pd.DataFrame] = None


def main():
    global df_ans_global

    args = parse_args()
    df_ans_raw = pd.read_csv(args.csv)

    need_ans = {"dataset", "index_in_dataset", "length"}
    if not need_ans.issubset(df_ans_raw.columns):
        raise ValueError("Answers CSV must include 'dataset', 'index_in_dataset', 'length'.")

    # basic sanity for train_ratio
    if not (0.0 < args.train_ratio < 1.0):
        raise ValueError("--train-ratio must be in (0, 1).")

    df_ans_global = df_ans_raw.copy()
    pts = compute_method_points(df_ans_global, length_threshold=args.length_threshold)

    # Compute alpha stats for each utility file
    alpha_entries: List[Dict[str, float]] = []
    alpha_rows: List[Dict[str, object]] = []

    for util_path in args.csv_utility:
        df_util_raw = pd.read_csv(util_path)
        if not {"dataset", "index_in_dataset"}.issubset(df_util_raw.columns):
            raise ValueError(
                f"Utility CSV '{util_path}' must include 'dataset' and 'index_in_dataset'."
            )

        tag = extract_utility_tag(util_path)
        stats = compute_alpha_stats(
            df_util_raw,
            df_ans_global,
            length_threshold=args.length_threshold,
            train_ratio=args.train_ratio,
        )

        alpha_entries.append(
            {
                "tag": tag,
                "x_ttft": stats["x_ttft"],
                "y_score": stats["y_score"],
                "total_eff_len": stats["total_eff_len"],
            }
        )
        alpha_rows.append(
            {
                "tag": tag,
                "total_effective_length": stats["total_eff_len"],
                "avg_score": stats["y_score"],
                "contexts_used": stats["n_ctx"],
                "file": os.path.basename(util_path),
            }
        )

    alpha_df = pd.DataFrame(alpha_rows).sort_values(by=["tag"]).reset_index(drop=True)

    # === Plot 1: all alphas (no filtering by total effective length) ===
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    plot_core(
        ax1,
        pts,
        alpha_entries,
        length_threshold=args.length_threshold,
        filter_alphas_by_efflen=False,
    )
    ax1.set_title("Average Relative Score vs. Total TTFT (all alphas)")
    fig1.tight_layout()
    fig1.savefig(args.out, dpi=300)
    print(f"✅ Saved plot with all alphas to {args.out}")

    # === Plot 2: filtered alphas (sum_eff_len <= length_threshold only) ===
    base, ext = os.path.splitext(args.out)
    out_filtered = f"{base}_filtered{ext or '.png'}"
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    plot_core(
        ax2,
        pts,
        alpha_entries,
        length_threshold=args.length_threshold,
        filter_alphas_by_efflen=True,
    )
    ax2.set_title(
        "Average Relative Score vs. Total TTFT "
        f"(alphas with total effective length ≤ {args.length_threshold:g})"
    )
    fig2.tight_layout()
    fig2.savefig(out_filtered, dpi=300)
    print(f"✅ Saved filtered plot to {out_filtered}")

    # Print alpha points table (using total_effective_length, not TTFT)
    print("\nAlpha points (context-based):")
    with pd.option_context(
        "display.max_colwidth",
        None,
        "display.float_format",
        "{:,.6f}".format,
    ):
        print(
            alpha_df[
                ["tag", "total_effective_length", "avg_score", "contexts_used"]
            ].to_string(index=False)
        )

    # Print the two special baseline points
    y_base = _baseline_y_uncompressed(df_ans_global)
    print("\nSpecial baseline points:")
    print(
        f"no compression : total_ttft={_sum_ttft_no_compression(df_ans_global, length_threshold=args.length_threshold):.6f}  "
        f"avg_score={y_base:.6f}"
    )
    print(
        f"full prefill   : total_ttft={_sum_ttft_full_prefill(df_ans_global):.6f}  "
        f"avg_score={y_base:.6f}"
    )


if __name__ == "__main__":
    main()
