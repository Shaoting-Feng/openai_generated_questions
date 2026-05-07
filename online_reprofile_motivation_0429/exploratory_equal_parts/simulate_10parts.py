#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
10-parts split simulation. Splits each context into 10 fractional parts; 4
questions per part. Q1-4=part1, Q5-8=part2, ..., Q37-40=part10.

Primary split (advisor's design): profile=Q1-20 (parts 1-5), test=Q21-40 (parts 6-10).
Also try ablations: interleaved (odd/even parts) and random.

Auto-tunes CPU/SSD = 15%/45% of total token-GB.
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

REPO_ROOT = Path("/home/shaoting/openai_generated_questions")
DATASET_DIR = REPO_ROOT / "online_reprofile_motivation_0429" / "exploratory_equal_parts"
SCORES_CSV = DATASET_DIR / "scores_10parts_f1.csv"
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


def numeric_mean(df, cols):
    present = [c for c in cols if c in df.columns]
    if not present:
        return pd.Series(np.nan, index=df.index)
    sub = df[present].apply(pd.to_numeric, errors="coerce")
    return sub.mean(axis=1)


def compute_tokens_per_context(context_csv, cache_csv):
    if cache_csv.exists():
        return pd.read_csv(cache_csv)
    print(f"[tokens] tokenizing {MODEL}")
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
            if rate not in rates: continue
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
        total_ttft, score_list = 0.0, []
        for _, arow in assign_df.iterrows():
            ctx = (arow["dataset"], arow["index_in_dataset"])
            row = row_by_ctx.get(ctx)
            if row is None:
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
                if not isinstance(method, str): continue
                cols = [f"{method}_{suf}_answer{q}" for q in test_qs]
            sc_row = scores_df[(scores_df["dataset"] == ctx[0]) & (scores_df["index_in_dataset"] == ctx[1])]
            if sc_row.empty: continue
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
        devices = {}; cpu_used = ssd_used = 0.0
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
    total_ttft = 0.0
    for i in range(len(size_score_df)):
        tokens = float(size_score_df.iloc[i]["length_0p0"])
        total_ttft += ttft(ttft_params, "prefill", tokens, 0.0)
    total_ttft *= nq
    cols = [f"base_answer{q}" for q in test_qs]; vals = []
    for i in range(len(size_score_df)):
        ctx = (size_score_df.iloc[i]["dataset"], size_score_df.iloc[i]["index_in_dataset"])
        sc = scores_df[(scores_df["dataset"] == ctx[0]) & (scores_df["index_in_dataset"] == ctx[1])]
        if sc.empty: continue
        v = pd.to_numeric(sc.iloc[0][cols], errors="coerce").dropna()
        vals.extend(v.tolist())
    rows.append({"method": "prefill", "rate": 0.0, "total_ttft": total_ttft,
                 "avg_score": float(np.mean(vals)) if vals else float("nan")})
    df_all = pd.DataFrame(rows)
    offload = df_all[df_all["rate"] == 0].head(1).copy(); offload["method"] = "offload"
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
    fig.tight_layout(); fig.savefig(out_png, dpi=200); plt.close(fig)
    print(f"[plot] {out_png}")


# Decile-based splits.
PARTS = list(range(1, 11))
def part_questions(part):  # 1-indexed: part 1 -> Q1-4, part 2 -> Q5-8, ...
    return [4*(part-1) + i for i in (1, 2, 3, 4)]

SPLITS = {
    "halves_1to5_vs_6to10": (
        sum((part_questions(p) for p in [1,2,3,4,5]), []),
        sum((part_questions(p) for p in [6,7,8,9,10]), []),
    ),
    "halves_6to10_vs_1to5": (
        sum((part_questions(p) for p in [6,7,8,9,10]), []),
        sum((part_questions(p) for p in [1,2,3,4,5]), []),
    ),
    "interleaved_odd_vs_even": (
        sum((part_questions(p) for p in [1,3,5,7,9]), []),
        sum((part_questions(p) for p in [2,4,6,8,10]), []),
    ),
    "extreme_1and2_vs_9and10": (
        sum((part_questions(p) for p in [1,2]), []),
        sum((part_questions(p) for p in [9,10]), []),
    ),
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

    summary, saved = [], {}
    for name, (train_qs, test_qs) in SPLITS.items():
        print(f"\n--- Split: {name}  (|train|={len(train_qs)}, |test|={len(test_qs)}) ---")
        size_train = build_size_score(scores_df, token_df, train_qs)
        size_oracle = build_size_score(scores_df, token_df, test_qs)
        ours_df = run_ours(size_train, scores_df, test_qs, ALPHA_SWEEP, cpu_gb, ssd_gb, ttft_params, label="ours")
        oracle_df = run_ours(size_oracle, scores_df, test_qs, ALPHA_SWEEP, cpu_gb, ssd_gb, ttft_params, label="oracle")
        merged = ours_df[["alpha","avg_score"]].rename(columns={"avg_score":"ours"}).merge(
            oracle_df[["alpha","avg_score"]].rename(columns={"avg_score":"oracle"}), on="alpha")
        merged["gap"] = merged["oracle"] - merged["ours"]
        max_gap = float(merged["gap"].max())
        print(f"[split={name}] max_gap = {max_gap*100:.2f} pp")
        summary.append({"split": name, "max_gap_pp": max_gap*100,
                        "best_alpha": float(merged.loc[merged["gap"].idxmax(), "alpha"])
                        if merged["gap"].notna().any() else float("nan")})
        saved[name] = (ours_df, oracle_df, size_train)

    summary_df = pd.DataFrame(summary).sort_values("max_gap_pp", ascending=False).reset_index(drop=True)
    summary_df.to_csv(OUT_DIR / "split_summary.csv", index=False)
    print("\n=== SPLIT SUMMARY ===")
    print(summary_df.to_string(index=False))

    # PRIMARY: advisor's design = halves_1to5_vs_6to10
    primary = "halves_1to5_vs_6to10"
    primary_gap = float(summary_df[summary_df["split"] == primary]["max_gap_pp"].iloc[0])
    print(f"\n[primary] {primary}  gap = {primary_gap:.2f} pp")

    ours_df, oracle_df, size_best = saved[primary]
    train_qs, test_qs = SPLITS[primary]
    baselines = run_baselines(size_best, scores_df, test_qs, cpu_gb, ssd_gb, ttft_params)

    win_dir = OUT_DIR / "primary"
    win_dir.mkdir(parents=True, exist_ok=True)
    ours_df.to_csv(win_dir / "ours.csv", index=False)
    oracle_df.to_csv(win_dir / "oracle.csv", index=False)
    for name, df in baselines.items():
        df.to_csv(win_dir / f"{name}.csv", index=False)

    title = f"Quality vs TTFT — 10-parts halves split (parts 1-5 → 6-10, gap={primary_gap:.1f} pp)"
    make_plot(ours_df, oracle_df, baselines, title, OUT_DIR / "plot_10parts_primary.png")

    # Also plot the maximum-gap split for ablation
    if summary_df.iloc[0]["split"] != primary:
        best = summary_df.iloc[0]["split"]
        best_gap = summary_df.iloc[0]["max_gap_pp"]
        ours_df, oracle_df, size_best = saved[best]
        train_qs, test_qs = SPLITS[best]
        baselines2 = run_baselines(size_best, scores_df, test_qs, cpu_gb, ssd_gb, ttft_params)
        title2 = f"Quality vs TTFT — best split '{best}' (gap={best_gap:.1f} pp)"
        make_plot(ours_df, oracle_df, baselines2, title2, OUT_DIR / "plot_10parts_best.png")
        amb_dir = OUT_DIR / "best"
        amb_dir.mkdir(parents=True, exist_ok=True)
        ours_df.to_csv(amb_dir / "ours.csv", index=False)
        oracle_df.to_csv(amb_dir / "oracle.csv", index=False)
        for name, df in baselines2.items():
            df.to_csv(amb_dir / f"{name}.csv", index=False)

    print(f"\n[done] primary gap = {primary_gap:.2f} pp")


if __name__ == "__main__":
    main()
