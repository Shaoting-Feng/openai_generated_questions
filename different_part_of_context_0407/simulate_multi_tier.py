#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-tier KV storage simulation for the 181-row half-context pilot
(different_part_of_context_0407/).

Ported from ../simulation_multi_tier.ipynb. Differences:
  - Drops the IMPRESS baseline (per instruction).
  - Produces TWO plots:
      Plot 1: profiling on Q1-20 (first-half), testing on Q21-40 (second-half).
      Plot 2: profiling on random 20 of Q1-40, testing on the remaining 20.
  - Token counts per context are computed from the actual Llama-3.1-8B
    tokenizer on the source context (not char/4 approximation), so the
    per-context size in GB is accurate.
  - CPU / SSD capacity are auto-sized from total working-set size so there
    is a meaningful tiering tradeoff (full-cache doesn't just fit in CPU).

Inputs:
  - F1 score CSV: scores_0418_f1.csv (output of evaluate_quality_f1.py)
  - Context CSV:  output_with_half_questions_181.csv (raw contexts for tokenization)
  - TTFT profile: ../../bandwidth_vs_quality/speed_profile_llama8b.csv

Outputs (in different_part_of_context_0407/sim_results/):
  - tokens_per_context.csv           -- per-context token counts (cached)
  - plot_sequential/                 -- Plot 1 intermediate results
  - plot_random/                     -- Plot 2 intermediate results
  - plot_sequential.png, plot_random.png
"""

import contextlib
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ============================== Config ==============================

REPO_ROOT = Path("/home/shaoting/openai_generated_questions")
DATASET_DIR = REPO_ROOT / "different_part_of_context_0407"
SCORES_CSV = DATASET_DIR / "scores_0418_f1.csv"
CONTEXT_CSV = DATASET_DIR / "output_with_half_questions_181.csv"
TTFT_CSV = REPO_ROOT / "bandwidth_vs_quality/speed_profile_llama8b.csv"
OUT_DIR = DATASET_DIR / "sim_results"

MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct"
# bf16 KV per token, 32 layers × 8 KV heads × 128 head_dim × 2 bytes ≈ 0.1221 / 1000 GB
TOKENS_TO_GB = 0.1221 / 1000.0

METHOD_RATES = {
    "snapkv":  [0.1, 0.3, 0.5, 0.7, 0.9],
    "knorm":   [0.1, 0.3, 0.5, 0.7, 0.9],
    "keydiff": [0.1, 0.3, 0.5, 0.7, 0.9],
}
ALPHAS = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
RANDOM_SEED = 42

# CPU / SSD sized as a fraction of total working-set so the simulation has signal.
CPU_FRAC_OF_TOTAL = 0.15   # ~15% of total context fits in "GPU/CPU" tier
SSD_FRAC_OF_TOTAL = 0.45   # +45% fits in "SSD" tier; rest spills to "remote"

# ============================== Helpers ==============================

ALL_RATES = sorted({r for rs in METHOD_RATES.values() for r in rs})
ALL_RATES_INCLUDING_ZERO = [0.0] + ALL_RATES


def rate_to_suffix(r: float) -> str:
    """0.1 -> '0p1', 0.9 -> '0p9'."""
    return f"{r:.1f}".replace(".", "p")


SUFFIX_TO_RATE = {rate_to_suffix(r): r for r in ALL_RATES_INCLUDING_ZERO}
RATE_MAP = {r: rate_to_suffix(r) for r in ALL_RATES_INCLUDING_ZERO}


def numeric_mean(df: pd.DataFrame, cols: List[str]) -> pd.Series:
    """Row-wise mean of given columns, coercing non-numeric to NaN."""
    present = [c for c in cols if c in df.columns]
    if not present:
        return pd.Series(np.nan, index=df.index)
    sub = df[present].apply(pd.to_numeric, errors="coerce")
    return sub.mean(axis=1)


# ============================== Token counting ==============================

def compute_tokens_per_context(context_csv: Path, cache_csv: Path) -> pd.DataFrame:
    """Tokenize each context with the Llama-3.1-8B tokenizer. Cache to disk."""
    if cache_csv.exists():
        print(f"[tokens] Loading cached token counts from {cache_csv}")
        return pd.read_csv(cache_csv)

    print(f"[tokens] Loading tokenizer {MODEL}...")
    from transformers import AutoTokenizer  # local import; heavy
    tok = AutoTokenizer.from_pretrained(MODEL)

    df = pd.read_csv(context_csv)
    print(f"[tokens] Tokenizing {len(df)} contexts...")
    token_counts = []
    for i in range(len(df)):
        ctx = str(df.iloc[i]["context"])
        n = len(tok.encode(ctx, add_special_tokens=False))
        token_counts.append(n)
        if (i + 1) % 50 == 0:
            print(f"  tokenized {i+1}/{len(df)}")

    out = df[["dataset", "index_in_dataset", "length"]].copy()
    out["num_tokens"] = token_counts
    out.to_csv(cache_csv, index=False)
    print(f"[tokens] Wrote {cache_csv}")
    return out


# ============================== Size-score tradeoff ==============================

def build_size_score(scores_df: pd.DataFrame, token_df: pd.DataFrame,
                     train_qs: List[int]) -> pd.DataFrame:
    """
    For each context and each rate, take the MAX across methods of the mean F1
    score over train_qs. Returns a DataFrame with:
      dataset, index_in_dataset,
      length_0p0, score_0p0,
      length_{suf}, score_{suf}, method_{suf} for each compressed rate.
    length_* is in tokens.
    """
    df = scores_df.merge(
        token_df[["dataset", "index_in_dataset", "num_tokens"]],
        on=["dataset", "index_in_dataset"],
        how="left",
        validate="one_to_one",
    )
    df["length_0p0"] = df["num_tokens"].astype(float)

    # Base (rate = 0) score: mean over train_qs of base_answer* (should be 1.0 for all)
    base_cols = [f"base_answer{i}" for i in train_qs]
    df["score_0p0"] = numeric_mean(df, base_cols)

    for rate in ALL_RATES:
        suf = rate_to_suffix(rate)
        method_means = []
        available_methods = []
        for method, rates in METHOD_RATES.items():
            if rate not in rates:
                continue
            cols = [f"{method}_{suf}_answer{i}" for i in train_qs]
            method_means.append(numeric_mean(df, cols))
            available_methods.append(method)

        if method_means:
            stacked = pd.concat(method_means, axis=1)
            stacked.columns = available_methods
            best_scores = stacked.max(axis=1)
            best_methods = stacked.idxmax(axis=1)
            best_methods = best_methods.where(best_scores.notna(), np.nan)
            df[f"score_{suf}"] = best_scores
            df[f"method_{suf}"] = best_methods
        else:
            df[f"score_{suf}"] = np.nan
            df[f"method_{suf}"] = np.nan

        df[f"length_{suf}"] = df["length_0p0"] * (1.0 - rate)

    out_cols = ["dataset", "index_in_dataset", "length_0p0", "score_0p0"]
    for suf in [rate_to_suffix(r) for r in ALL_RATES]:
        out_cols += [f"length_{suf}", f"score_{suf}", f"method_{suf}"]
    return df[out_cols].copy()


# ============================== TTFT ==============================

def load_ttft_params(path: Path) -> Dict[str, Tuple[float, float]]:
    """Returns {device: (A, B)} with device in {'prefill', 'cpu', 'ssd', 'remote'}."""
    d = pd.read_csv(path)
    d["device"] = d["device"].fillna("prefill")
    return {row["device"]: (row["A"], row["B"]) for _, row in d.iterrows()}


def ttft(params: Dict[str, Tuple[float, float]], device: str,
         num_context_tokens: float, rate: float) -> float:
    """Linear TTFT: A * tokens * (1 - rate) + B."""
    A, B = params[device]
    return A * num_context_tokens * (1.0 - rate) + B


# ============================== "Ours" policy ==============================

def run_ours(size_score_df: pd.DataFrame, scores_df: pd.DataFrame,
             test_qs: List[int], alphas: List[float],
             cpu_gb: float, ssd_gb: float,
             ttft_params: Dict[str, Tuple[float, float]],
             label: str = "ours") -> pd.DataFrame:
    """
    For each alpha: assign each context to (device, rate) using the
    StorageManager policy driven by scores in size_score_df (profiled on
    whichever question set size_score_df was built from), then evaluate
    mean F1 on test_qs. Returns DataFrame with rows: {alpha, total_ttft, avg_score}.

    When size_score_df is built from train_qs, this yields the "ours" curve.
    When size_score_df is built from test_qs, this yields the "oracle" upper
    bound (perfect profiling transfer).
    """
    sys.path.insert(0, str(REPO_ROOT.parent))  # so `end_to_end.components` is importable
    from end_to_end.components import Object, StorageManager

    row_by_ctx = {(r["dataset"], r["index_in_dataset"]): r
                  for _, r in size_score_df.iterrows()}

    results = []
    nq = len(test_qs)

    for alpha in alphas:
        os.environ["CPU_SIZE"] = str(cpu_gb)
        os.environ["SSD_SIZE"] = str(ssd_gb)
        os.environ["ALPHA"] = str(alpha)
        os.environ["TTFT_CSV"] = str(TTFT_CSV)
        os.environ["MODEL"] = MODEL

        manager = StorageManager()

        for ctx, row in row_by_ctx.items():
            num_tokens = float(row["length_0p0"])
            rate_score = {}
            for rate, suf in RATE_MAP.items():
                v = row[f"score_{suf}"]
                if pd.isna(v):
                    # fill missing with something safe — rate=0 baseline score
                    v = row["score_0p0"] if not pd.isna(row["score_0p0"]) else 0.0
                rate_score[float(rate)] = float(v)
            obj = Object(
                name=f"{ctx[0]}__{ctx[1]}",
                num_context_tokens=num_tokens,
                rate=0.0,
                rate_score=rate_score,
            )
            with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
                manager.policy(obj)

        # Build assignment
        assignments = []
        stored = set()
        for obj in manager.storages.values():
            ds, idx_s = obj.name.split("__", 1)
            idx = int(idx_s)
            stored.add((ds, idx))
            assignments.append({
                "dataset": ds,
                "index_in_dataset": idx,
                "device": obj.device,
                "rate": float(obj.rate),
            })
        # Unstored → prefill every time (no tiering benefit)
        for ctx in row_by_ctx.keys():
            if ctx not in stored:
                assignments.append({
                    "dataset": ctx[0],
                    "index_in_dataset": ctx[1],
                    "device": "prefill",
                    "rate": 0.0,
                })
        assign_df = pd.DataFrame(assignments)

        # Evaluate on test_qs: TTFT per context, F1 per (context, q)
        total_ttft = 0.0
        score_list = []
        for _, arow in assign_df.iterrows():
            ctx = (arow["dataset"], arow["index_in_dataset"])
            row = row_by_ctx[ctx]
            tokens = float(row["length_0p0"])
            rate = float(arow["rate"])
            device = arow["device"]
            total_ttft += ttft(ttft_params, device, tokens, rate)

            if rate == 0.0:
                cols = [f"base_answer{q}" for q in test_qs]
            else:
                suf = RATE_MAP[rate]
                method = row[f"method_{suf}"]
                if not isinstance(method, str):
                    continue
                cols = [f"{method}_{suf}_answer{q}" for q in test_qs]

            sc_row = scores_df[(scores_df["dataset"] == ctx[0]) &
                               (scores_df["index_in_dataset"] == ctx[1])]
            if sc_row.empty:
                continue
            vals = pd.to_numeric(sc_row.iloc[0][cols], errors="coerce").dropna()
            score_list.extend(vals.tolist())

        total_ttft *= nq  # one context × nq questions
        avg_score = float(np.mean(score_list)) if score_list else float("nan")
        results.append({"alpha": alpha, "total_ttft": total_ttft, "avg_score": avg_score})
        print(f"  {label} alpha={alpha}: ttft={total_ttft:.2f}s avg_score={avg_score:.4f}")

    return pd.DataFrame(results).sort_values("alpha").reset_index(drop=True)


# ============================== Baselines ==============================

def run_baselines(size_score_df: pd.DataFrame, scores_df: pd.DataFrame,
                  test_qs: List[int],
                  cpu_gb: float, ssd_gb: float,
                  ttft_params: Dict[str, Tuple[float, float]]
                  ) -> Dict[str, pd.DataFrame]:
    """
    For each baseline method (snapkv, knorm, keydiff) and each rate,
    assign contexts greedily by size (large first) to CPU → SSD → remote,
    compute per-context TTFT and avg F1 over test_qs.
    Also compute offload (rate=0, tiered) and prefill (rate=0, all-prefill) baselines.
    """
    methods = list(METHOD_RATES.keys())
    nq = len(test_qs)

    def tier_assign(lengths: pd.Series, rate: float):
        # Greedy: large first, pack CPU, then SSD, rest remote.
        order = lengths.sort_values(ascending=False).index.tolist()
        devices = {}
        cpu_used = ssd_used = 0.0
        for idx in order:
            size_gb = lengths.loc[idx] * (1.0 - rate) * TOKENS_TO_GB
            if cpu_used + size_gb <= cpu_gb:
                devices[idx] = "cpu"
                cpu_used += size_gb
            elif ssd_used + size_gb <= ssd_gb:
                devices[idx] = "ssd"
                ssd_used += size_gb
            else:
                devices[idx] = "remote"
        return pd.Series(devices).reindex(lengths.index)

    baseline_rows = []

    for method in methods:
        for rate in [0.0] + METHOD_RATES[method]:
            dev = tier_assign(size_score_df["length_0p0"], rate)
            # TTFT: linear per-context, times NQ questions
            total_ttft = 0.0
            for i in range(len(size_score_df)):
                tokens = float(size_score_df.iloc[i]["length_0p0"])
                total_ttft += ttft(ttft_params, dev.iloc[i], tokens, rate)
            total_ttft *= nq

            # avg_score on test_qs
            if rate == 0.0:
                cols = [f"base_answer{q}" for q in test_qs]
            else:
                suf = rate_to_suffix(rate)
                cols = [f"{method}_{suf}_answer{q}" for q in test_qs]
            vals = []
            for i in range(len(size_score_df)):
                ctx = (size_score_df.iloc[i]["dataset"],
                       size_score_df.iloc[i]["index_in_dataset"])
                sc_row = scores_df[(scores_df["dataset"] == ctx[0]) &
                                   (scores_df["index_in_dataset"] == ctx[1])]
                if sc_row.empty:
                    continue
                v = pd.to_numeric(sc_row.iloc[0][cols], errors="coerce").dropna()
                vals.extend(v.tolist())
            avg = float(np.mean(vals)) if vals else float("nan")
            baseline_rows.append({"method": method, "rate": rate,
                                  "total_ttft": total_ttft, "avg_score": avg})

    # Prefill-only baseline (no tiering, no compression)
    total_ttft = 0.0
    for i in range(len(size_score_df)):
        tokens = float(size_score_df.iloc[i]["length_0p0"])
        total_ttft += ttft(ttft_params, "prefill", tokens, 0.0)
    total_ttft *= nq
    cols = [f"base_answer{q}" for q in test_qs]
    vals = []
    for i in range(len(size_score_df)):
        ctx = (size_score_df.iloc[i]["dataset"],
               size_score_df.iloc[i]["index_in_dataset"])
        sc_row = scores_df[(scores_df["dataset"] == ctx[0]) &
                           (scores_df["index_in_dataset"] == ctx[1])]
        if sc_row.empty:
            continue
        v = pd.to_numeric(sc_row.iloc[0][cols], errors="coerce").dropna()
        vals.extend(v.tolist())
    baseline_rows.append({"method": "prefill", "rate": 0.0,
                          "total_ttft": total_ttft,
                          "avg_score": float(np.mean(vals)) if vals else float("nan")})

    df_all = pd.DataFrame(baseline_rows)

    # Offload baseline = rate=0 row (same for every method — they all use base_answer).
    offload = df_all[df_all["rate"] == 0].head(1).copy()
    offload["method"] = "offload"

    result = {"prefill": df_all[df_all["method"] == "prefill"][["rate", "total_ttft", "avg_score"]],
              "offload": offload[["rate", "total_ttft", "avg_score"]]}
    for m in methods:
        sub = df_all[(df_all["method"] == m) & (df_all["rate"] != 0)]
        result[m] = sub[["rate", "total_ttft", "avg_score"]].sort_values("rate").reset_index(drop=True)
    return result


# ============================== Plotting ==============================

def make_plot(ours_df: pd.DataFrame, baselines: Dict[str, pd.DataFrame],
              title: str, out_png: Path,
              oracle_df: pd.DataFrame = None):
    fig, ax = plt.subplots(figsize=(8, 6))

    series = [("ours", ours_df, "o-", "tab:red", 8)]
    if oracle_df is not None:
        series.append(("oracle (profile on test)", oracle_df, "o--", "tab:red", 7))
    for name, df in baselines.items():
        if name == "prefill":
            series.append((name, df, "*", "black", 16))
        elif name == "offload":
            series.append((name, df, "s", "tab:gray", 10))
        elif name == "snapkv":
            series.append((name, df, "v-", "tab:blue", 6))
        elif name == "knorm":
            series.append((name, df, "^-", "tab:green", 6))
        elif name == "keydiff":
            series.append((name, df, "D-", "tab:purple", 6))

    for name, df, fmt, color, ms in series:
        d = df.dropna(subset=["total_ttft", "avg_score"]).sort_values("total_ttft")
        if d.empty:
            continue
        ax.plot(d["total_ttft"], d["avg_score"], fmt, label=name,
                color=color, markersize=ms, linewidth=1.5)

    ax.set_xlabel("Total TTFT (s)")
    ax.set_ylabel("Average F1 score on test questions")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower right", ncol=2)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    print(f"[plot] wrote {out_png}")
    plt.close(fig)


# ============================== Run one split ==============================

def run_split(label: str, train_qs: List[int], test_qs: List[int],
              scores_df: pd.DataFrame, token_df: pd.DataFrame,
              ttft_params: Dict[str, Tuple[float, float]]):
    print(f"\n======= Split: {label} =======")
    print(f"  train_qs ({len(train_qs)}): {train_qs[:10]}{'...' if len(train_qs)>10 else ''}")
    print(f"  test_qs  ({len(test_qs)}): {test_qs[:10]}{'...' if len(test_qs)>10 else ''}")

    size_score_df = build_size_score(scores_df, token_df, train_qs)
    total_tokens = size_score_df["length_0p0"].sum()
    total_gb = total_tokens * TOKENS_TO_GB
    cpu_gb = total_gb * CPU_FRAC_OF_TOTAL
    ssd_gb = total_gb * SSD_FRAC_OF_TOTAL
    print(f"  total_tokens={int(total_tokens):,}  total_gb={total_gb:.3f}")
    print(f"  CPU_SIZE={cpu_gb:.3f} GB (fits ~{CPU_FRAC_OF_TOTAL:.0%})")
    print(f"  SSD_SIZE={ssd_gb:.3f} GB (fits ~{SSD_FRAC_OF_TOTAL:.0%})")

    out_sub = OUT_DIR / label
    out_sub.mkdir(parents=True, exist_ok=True)

    # "Ours": profile on train_qs, evaluate on test_qs
    ours_df = run_ours(size_score_df, scores_df, test_qs, ALPHAS,
                       cpu_gb, ssd_gb, ttft_params, label="ours")
    ours_df.to_csv(out_sub / "ours.csv", index=False)

    # "Oracle": profile on test_qs directly (upper bound for perfect profiling transfer)
    size_score_df_oracle = build_size_score(scores_df, token_df, test_qs)
    oracle_df = run_ours(size_score_df_oracle, scores_df, test_qs, ALPHAS,
                        cpu_gb, ssd_gb, ttft_params, label="oracle")
    oracle_df.to_csv(out_sub / "oracle.csv", index=False)

    baselines = run_baselines(size_score_df, scores_df, test_qs,
                              cpu_gb, ssd_gb, ttft_params)
    for name, df in baselines.items():
        df.to_csv(out_sub / f"{name}.csv", index=False)

    make_plot(ours_df, baselines, f"Quality vs TTFT — {label}",
              OUT_DIR / f"plot_{label}.png", oracle_df=oracle_df)


# ============================== Main ==============================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[load] scores + ttft params")
    scores_df = pd.read_csv(SCORES_CSV)
    ttft_params = load_ttft_params(TTFT_CSV)
    print(f"  ttft devices: {list(ttft_params.keys())}")

    # Token counts (cached)
    token_df = compute_tokens_per_context(CONTEXT_CSV, OUT_DIR / "tokens_per_context.csv")
    print(f"  tokens per context: median={token_df['num_tokens'].median():.0f}"
          f"  min={token_df['num_tokens'].min()}  max={token_df['num_tokens'].max()}")

    # --- Plot 1: sequential split (first half profile, second half test) ---
    run_split("sequential",
              train_qs=list(range(1, 21)),
              test_qs=list(range(21, 41)),
              scores_df=scores_df,
              token_df=token_df,
              ttft_params=ttft_params)

    # --- Plot 2: random 20 / 20 split ---
    random.seed(RANDOM_SEED)
    all_qs = list(range(1, 41))
    random.shuffle(all_qs)
    rand_train = sorted(all_qs[:20])
    rand_test = sorted(all_qs[20:])
    run_split("random",
              train_qs=rand_train,
              test_qs=rand_test,
              scores_df=scores_df,
              token_df=token_df,
              ttft_params=ttft_params)

    print("\n[done] results in", OUT_DIR)


if __name__ == "__main__":
    main()
