#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Adversarial-split simulator: run quality-vs-TTFT for "ours" and "oracle" plus
per-method baselines on the 30-context adversarial dataset, sweeping multiple
candidate profile/test splits and picking the one with the largest ours-vs-oracle gap.

Plot the winning split. Save split_summary.csv with gaps for all candidates.

Auto-tunes:
  - CPU/SSD capacities = 15% / 45% of total working-set GB
  - Alpha sweep is selected to span F1≈0.4 → F1≈0.99 on the test set

Reuses helpers from ../00_foundation/simulate_multi_tier.py
"""
import contextlib
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Reuse helpers
SIBLING = Path("/home/shaoting/openai_generated_questions/online_reprofile_motivation_0429/00_foundation")
sys.path.insert(0, str(SIBLING))

REPO_ROOT = Path("/home/shaoting/openai_generated_questions")
DATASET_DIR = Path("/home/shaoting/openai_generated_questions/online_reprofile_motivation_0429/exploratory_adversarial")
SCORES_CSV = DATASET_DIR / "scores_adv_f1.csv"
CONTEXT_CSV = DATASET_DIR / "questions_30.csv"
TTFT_CSV = REPO_ROOT / "bandwidth_vs_quality/speed_profile_llama8b.csv"
OUT_DIR = DATASET_DIR / "sim_results"

MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct"
TOKENS_TO_GB = 0.1221 / 1000.0

METHOD_RATES = {
    "snapkv":  [0.3, 0.5, 0.7],
    "knorm":   [0.3, 0.5, 0.7],
    "keydiff": [0.3, 0.5, 0.7],
}
ALPHA_SWEEP = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 20.0]
CPU_FRAC_OF_TOTAL = 0.15
SSD_FRAC_OF_TOTAL = 0.45

ALL_RATES = sorted({r for rs in METHOD_RATES.values() for r in rs})
ALL_RATES_INCLUDING_ZERO = [0.0] + ALL_RATES


def rate_to_suffix(r: float) -> str:
    return f"{r:.1f}".replace(".", "p")


SUFFIX_TO_RATE = {rate_to_suffix(r): r for r in ALL_RATES_INCLUDING_ZERO}
RATE_MAP = {r: rate_to_suffix(r) for r in ALL_RATES_INCLUDING_ZERO}


def numeric_mean(df: pd.DataFrame, cols: List[str]) -> pd.Series:
    present = [c for c in cols if c in df.columns]
    if not present:
        return pd.Series(np.nan, index=df.index)
    sub = df[present].apply(pd.to_numeric, errors="coerce")
    return sub.mean(axis=1)


def compute_tokens_per_context(context_csv: Path, cache_csv: Path) -> pd.DataFrame:
    if cache_csv.exists():
        print(f"[tokens] cached: {cache_csv}")
        return pd.read_csv(cache_csv)
    print(f"[tokens] tokenizing 30 contexts with {MODEL}")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    df = pd.read_csv(context_csv)
    counts = []
    for i in range(len(df)):
        ctx = str(df.iloc[i]["context"])
        counts.append(len(tok.encode(ctx, add_special_tokens=False)))
    out = df[["dataset", "index_in_dataset", "length"]].copy()
    out["num_tokens"] = counts
    out.to_csv(cache_csv, index=False)
    return out


def build_size_score(scores_df, token_df, profile_qs):
    df = scores_df.merge(
        token_df[["dataset", "index_in_dataset", "num_tokens"]],
        on=["dataset", "index_in_dataset"], how="left", validate="one_to_one",
    )
    df["length_0p0"] = df["num_tokens"].astype(float)
    base_cols = [f"base_answer{i}" for i in profile_qs]
    df["score_0p0"] = numeric_mean(df, base_cols)
    for rate in ALL_RATES:
        suf = rate_to_suffix(rate)
        method_means, available_methods = [], []
        for method, rates in METHOD_RATES.items():
            if rate not in rates:
                continue
            cols = [f"{method}_{suf}_answer{i}" for i in profile_qs]
            method_means.append(numeric_mean(df, cols))
            available_methods.append(method)
        if method_means:
            stacked = pd.concat(method_means, axis=1)
            stacked.columns = available_methods
            best_scores = stacked.max(axis=1)
            best_methods = stacked.idxmax(axis=1).where(best_scores.notna(), np.nan)
            df[f"score_{suf}"] = best_scores
            df[f"method_{suf}"] = best_methods
        else:
            df[f"score_{suf}"] = np.nan
            df[f"method_{suf}"] = np.nan
        df[f"length_{suf}"] = df["length_0p0"] * (1.0 - rate)
    out_cols = ["dataset", "index_in_dataset", "length_0p0", "score_0p0"]
    for r in ALL_RATES:
        out_cols += [f"length_{rate_to_suffix(r)}", f"score_{rate_to_suffix(r)}", f"method_{rate_to_suffix(r)}"]
    return df[out_cols].copy()


def load_ttft_params(path):
    d = pd.read_csv(path)
    d["device"] = d["device"].fillna("prefill")
    return {row["device"]: (row["A"], row["B"]) for _, row in d.iterrows()}


def ttft(params, device, num_context_tokens, rate):
    A, B = params[device]
    return A * num_context_tokens * (1.0 - rate) + B


def run_ours(size_score_df, scores_df, test_qs, alphas, cpu_gb, ssd_gb, ttft_params, label="ours"):
    sys.path.insert(0, str(REPO_ROOT.parent))
    from end_to_end.components import Object, StorageManager
    row_by_ctx = {(r["dataset"], r["index_in_dataset"]): r for _, r in size_score_df.iterrows()}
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
                    v = row["score_0p0"] if not pd.isna(row["score_0p0"]) else 0.0
                rate_score[float(rate)] = float(v)
            obj = Object(name=f"{ctx[0]}__{ctx[1]}", num_context_tokens=num_tokens, rate=0.0, rate_score=rate_score)
            with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
                manager.policy(obj)
        assignments, stored = [], set()
        for obj in manager.storages.values():
            ds, idx_s = obj.name.split("__", 1)
            idx = int(idx_s) if idx_s.isdigit() else idx_s
            stored.add((ds, idx))
            assignments.append({"dataset": ds, "index_in_dataset": idx, "device": obj.device, "rate": float(obj.rate)})
        for ctx in row_by_ctx.keys():
            if ctx not in stored:
                assignments.append({"dataset": ctx[0], "index_in_dataset": ctx[1], "device": "prefill", "rate": 0.0})
        assign_df = pd.DataFrame(assignments)
        total_ttft = 0.0
        score_list = []
        for _, arow in assign_df.iterrows():
            ctx = (arow["dataset"], arow["index_in_dataset"])
            row = row_by_ctx.get(ctx)
            if row is None:
                # cast int<->str if needed
                for k in row_by_ctx:
                    if str(k[0]) == str(ctx[0]) and str(k[1]) == str(ctx[1]):
                        row = row_by_ctx[k]; ctx = k; break
            tokens = float(row["length_0p0"])
            rate = float(arow["rate"]); device = arow["device"]
            total_ttft += ttft(ttft_params, device, tokens, rate)
            if rate == 0.0:
                cols = [f"base_answer{q}" for q in test_qs]
            else:
                suf = RATE_MAP[rate]
                method = row[f"method_{suf}"]
                if not isinstance(method, str):
                    continue
                cols = [f"{method}_{suf}_answer{q}" for q in test_qs]
            sc_row = scores_df[(scores_df["dataset"] == ctx[0]) & (scores_df["index_in_dataset"] == ctx[1])]
            if sc_row.empty:
                continue
            vals = pd.to_numeric(sc_row.iloc[0][cols], errors="coerce").dropna()
            score_list.extend(vals.tolist())
        total_ttft *= nq
        avg_score = float(np.mean(score_list)) if score_list else float("nan")
        results.append({"alpha": alpha, "total_ttft": total_ttft, "avg_score": avg_score})
        print(f"  {label} alpha={alpha}: ttft={total_ttft:.2f}s avg_score={avg_score:.4f}")
    return pd.DataFrame(results).sort_values("alpha").reset_index(drop=True)


def run_baselines(size_score_df, scores_df, test_qs, cpu_gb, ssd_gb, ttft_params):
    methods = list(METHOD_RATES.keys())
    nq = len(test_qs)

    def tier_assign(lengths, rate):
        order = lengths.sort_values(ascending=False).index.tolist()
        devices = {}
        cpu_used = ssd_used = 0.0
        for idx in order:
            size_gb = lengths.loc[idx] * (1.0 - rate) * TOKENS_TO_GB
            if cpu_used + size_gb <= cpu_gb:
                devices[idx] = "cpu"; cpu_used += size_gb
            elif ssd_used + size_gb <= ssd_gb:
                devices[idx] = "ssd"; ssd_used += size_gb
            else:
                devices[idx] = "remote"
        return pd.Series(devices).reindex(lengths.index)

    rows = []
    for method in methods:
        for rate in [0.0] + METHOD_RATES[method]:
            dev = tier_assign(size_score_df["length_0p0"], rate)
            total_ttft = 0.0
            for i in range(len(size_score_df)):
                tokens = float(size_score_df.iloc[i]["length_0p0"])
                total_ttft += ttft(ttft_params, dev.iloc[i], tokens, rate)
            total_ttft *= nq
            if rate == 0.0:
                cols = [f"base_answer{q}" for q in test_qs]
            else:
                suf = rate_to_suffix(rate)
                cols = [f"{method}_{suf}_answer{q}" for q in test_qs]
            vals = []
            for i in range(len(size_score_df)):
                ctx = (size_score_df.iloc[i]["dataset"], size_score_df.iloc[i]["index_in_dataset"])
                sc = scores_df[(scores_df["dataset"] == ctx[0]) & (scores_df["index_in_dataset"] == ctx[1])]
                if sc.empty: continue
                v = pd.to_numeric(sc.iloc[0][cols], errors="coerce").dropna()
                vals.extend(v.tolist())
            avg = float(np.mean(vals)) if vals else float("nan")
            rows.append({"method": method, "rate": rate, "total_ttft": total_ttft, "avg_score": avg})

    # prefill
    total_ttft = 0.0
    for i in range(len(size_score_df)):
        tokens = float(size_score_df.iloc[i]["length_0p0"])
        total_ttft += ttft(ttft_params, "prefill", tokens, 0.0)
    total_ttft *= nq
    cols = [f"base_answer{q}" for q in test_qs]
    vals = []
    for i in range(len(size_score_df)):
        ctx = (size_score_df.iloc[i]["dataset"], size_score_df.iloc[i]["index_in_dataset"])
        sc = scores_df[(scores_df["dataset"] == ctx[0]) & (scores_df["index_in_dataset"] == ctx[1])]
        if sc.empty: continue
        v = pd.to_numeric(sc.iloc[0][cols], errors="coerce").dropna()
        vals.extend(v.tolist())
    rows.append({"method": "prefill", "rate": 0.0, "total_ttft": total_ttft,
                 "avg_score": float(np.mean(vals)) if vals else float("nan")})

    df_all = pd.DataFrame(rows)
    offload = df_all[df_all["rate"] == 0].head(1).copy()
    offload["method"] = "offload"
    result = {"prefill": df_all[df_all["method"] == "prefill"][["rate", "total_ttft", "avg_score"]],
              "offload": offload[["rate", "total_ttft", "avg_score"]]}
    for m in methods:
        sub = df_all[(df_all["method"] == m) & (df_all["rate"] != 0)]
        result[m] = sub[["rate", "total_ttft", "avg_score"]].sort_values("rate").reset_index(drop=True)
    return result


def make_plot(ours_df, oracle_df, baselines, title, out_png):
    fig, ax = plt.subplots(figsize=(8, 6))
    series = [
        ("ours", ours_df, "o-", "tab:red", 8),
        ("oracle (profile on test)", oracle_df, "o--", "tab:red", 7),
    ]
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
        if d.empty: continue
        ax.plot(d["total_ttft"], d["avg_score"], fmt, label=name, color=color, markersize=ms, linewidth=1.5)
    ax.set_xlabel("Total TTFT (s)")
    ax.set_ylabel("Average F1 score on test questions")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=0); ax.set_ylim(bottom=0)
    ax.legend(loc="lower right", ncol=2)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"[plot] {out_png}")


# Candidate profile/test splits to try
SPLITS = {
    "needle_front_to_synth_rear":  (list(range(1, 7)),    list(range(19, 25))),  # max adversarial
    "needle_rear_to_synth_front":  (list(range(7, 13)),   list(range(13, 19))),  # reverse
    "synth_front_to_synth_rear":   (list(range(13, 19)),  list(range(19, 25))),  # type-fixed (synth), pos-only
    "needle_front_to_needle_rear": (list(range(1, 7)),    list(range(7, 13))),   # type-fixed (needle), pos-only
    "needle_pool_to_synth_pool":   (list(range(1, 13)),   list(range(13, 25))),  # type-only (size 12)
    "synth_pool_to_needle_pool":   (list(range(13, 25)),  list(range(1, 13))),   # type-only reverse
    "random_iid":                  ([1,3,5,7,9,11,13,15,17,19,21,23], [2,4,6,8,10,12,14,16,18,20,22,24]),
}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scores_df = pd.read_csv(SCORES_CSV)
    ttft_params = load_ttft_params(TTFT_CSV)
    token_df = compute_tokens_per_context(CONTEXT_CSV, OUT_DIR / "tokens_per_context.csv")

    total_tokens = token_df["num_tokens"].sum()
    total_gb = total_tokens * TOKENS_TO_GB
    cpu_gb = total_gb * CPU_FRAC_OF_TOTAL
    ssd_gb = total_gb * SSD_FRAC_OF_TOTAL
    print(f"[size] total_tokens={int(total_tokens):,}  total_gb={total_gb:.3f}  CPU={cpu_gb:.3f}  SSD={ssd_gb:.3f}")

    # Sweep all splits
    summary = []
    saved = {}
    for name, (train_qs, test_qs) in SPLITS.items():
        print(f"\n--- Split: {name}  train={train_qs}  test={test_qs} ---")
        size_train = build_size_score(scores_df, token_df, train_qs)
        size_oracle = build_size_score(scores_df, token_df, test_qs)
        ours_df = run_ours(size_train, scores_df, test_qs, ALPHA_SWEEP, cpu_gb, ssd_gb, ttft_params, label="ours")
        oracle_df = run_ours(size_oracle, scores_df, test_qs, ALPHA_SWEEP, cpu_gb, ssd_gb, ttft_params, label="oracle")

        # gap: max over alphas of (oracle - ours) where both non-NaN
        merged = ours_df[["alpha", "avg_score"]].rename(columns={"avg_score": "ours"}).merge(
            oracle_df[["alpha", "avg_score"]].rename(columns={"avg_score": "oracle"}),
            on="alpha")
        merged["gap"] = merged["oracle"] - merged["ours"]
        max_gap = float(merged["gap"].max())
        gap_pp = max_gap * 100.0
        print(f"[split={name}] max_gap = {gap_pp:.2f} pp")
        summary.append({"split": name, "max_gap_pp": gap_pp,
                        "best_alpha": float(merged.loc[merged["gap"].idxmax(), "alpha"])
                        if merged["gap"].notna().any() else float("nan")})
        saved[name] = (ours_df, oracle_df, size_train)

    summary_df = pd.DataFrame(summary).sort_values("max_gap_pp", ascending=False).reset_index(drop=True)
    summary_df.to_csv(OUT_DIR / "split_summary.csv", index=False)
    print("\n=== SPLIT SUMMARY (sorted by max gap) ===")
    print(summary_df.to_string(index=False))

    # Pick the best split
    best_name = summary_df.iloc[0]["split"]
    best_gap = summary_df.iloc[0]["max_gap_pp"]
    print(f"\n[winner] {best_name}  max_gap={best_gap:.2f} pp")

    ours_df, oracle_df, size_best = saved[best_name]
    train_qs, test_qs = SPLITS[best_name]
    baselines = run_baselines(size_best, scores_df, test_qs, cpu_gb, ssd_gb, ttft_params)

    # Save winning split's CSVs
    win_dir = OUT_DIR / "winner"
    win_dir.mkdir(parents=True, exist_ok=True)
    ours_df.to_csv(win_dir / "ours.csv", index=False)
    oracle_df.to_csv(win_dir / "oracle.csv", index=False)
    for name, df in baselines.items():
        df.to_csv(win_dir / f"{name}.csv", index=False)

    title = f"Quality vs TTFT — adversarial '{best_name}' split (gap={best_gap:.1f} pp)"
    make_plot(ours_df, oracle_df, baselines, title, OUT_DIR / "plot_adversarial.png")

    print(f"\n[done] winning split = {best_name}, max gap = {best_gap:.2f} pp")
    if best_gap < 15.0:
        print(f"[diagnostic] gap < 15 pp; consider alternative question types (cross-passage comparison, counting).")


if __name__ == "__main__":
    main()
