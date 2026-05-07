#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prove that Q1-20 (first-half-targeted) and Q21-40 (second-half-targeted)
are genuinely different question sets — not just labeled differently.

Produces three plots in sim_results/half_comparison/:

  1) halves_vs_rate.png
       Mean F1 vs compression rate, one line per half (Q1-20 / Q21-40),
       faceted by method. Diverging lines prove halves retain info
       asymmetrically under compression.

  2) halves_scatter.png
       Per-context scatter of mean F1 on Q1-20 vs Q21-40 at a fixed rate
       (keydiff @ 0.5). Points off the y=x diagonal prove that per-context
       first-half quality does NOT predict second-half quality.

  3) profile_transfer_gap.png
       For each context, oracle-select the best (method, rate) on the
       profile set and measure the quality loss when applying that choice
       to the test set. Compares sequential split (Q1-20 -> Q21-40) to
       random split (20 random -> other 20). Sequential gap > random gap
       is direct proof that profiling on the first half poorly predicts
       behavior on the second half.
"""

import random
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ============================== Config ==============================

DATASET_DIR = Path("/home/shaoting/openai_generated_questions/online_reprofile_motivation_0429/00_foundation")
SCORES_CSV = DATASET_DIR / "scores_0418_f1.csv"
OUT_DIR = DATASET_DIR / "sim_results" / "half_comparison"

METHODS = ["snapkv", "knorm", "keydiff"]
RATES = [0.1, 0.3, 0.5, 0.7, 0.9]
SCATTER_METHOD = "keydiff"
SCATTER_RATE = 0.5
RANDOM_SEED = 42

FIRST_HALF = list(range(1, 21))    # Q1-20
SECOND_HALF = list(range(21, 41))  # Q21-40


def rate_to_suffix(r: float) -> str:
    return f"{r:.1f}".replace(".", "p")


# ============================== Helpers ==============================

def mean_f1(scores: pd.DataFrame, row_idx: int, method: str, rate: float,
            qs: List[int]) -> float:
    """Mean F1 for one context over given questions under one (method, rate)."""
    suf = rate_to_suffix(rate)
    cols = [f"{method}_{suf}_answer{q}" for q in qs]
    vals = pd.to_numeric(scores.iloc[row_idx][cols], errors="coerce").dropna()
    return float(vals.mean()) if len(vals) else float("nan")


# ============================== Plot 1: halves vs rate ==============================

def plot_halves_vs_rate(scores: pd.DataFrame, out_png: Path):
    """One panel per method. Two curves per panel: mean F1 on Q1-20, mean F1 on Q21-40."""
    fig, axes = plt.subplots(1, len(METHODS), figsize=(14, 4.2), sharey=True)

    summary_rows = []

    for ax, method in zip(axes, METHODS):
        f1_first, f1_second = [], []
        for rate in RATES:
            means_first, means_second = [], []
            for i in range(len(scores)):
                m_first = mean_f1(scores, i, method, rate, FIRST_HALF)
                m_second = mean_f1(scores, i, method, rate, SECOND_HALF)
                if not np.isnan(m_first):
                    means_first.append(m_first)
                if not np.isnan(m_second):
                    means_second.append(m_second)
            f1_first.append(np.mean(means_first) if means_first else float("nan"))
            f1_second.append(np.mean(means_second) if means_second else float("nan"))
            summary_rows.append({
                "method": method, "rate": rate,
                "Q1-20_mean": f1_first[-1], "Q21-40_mean": f1_second[-1],
                "gap_pp": 100 * (f1_first[-1] - f1_second[-1]),
            })

        ax.plot(RATES, f1_first, "o-", label="Q1-20 (first-half targeted)",
                color="tab:blue", markersize=7, linewidth=2)
        ax.plot(RATES, f1_second, "s--", label="Q21-40 (second-half targeted)",
                color="tab:orange", markersize=7, linewidth=2)
        ax.set_title(f"{method}")
        ax.set_xlabel("Compression rate")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)
        ax.set_xticks(RATES)

    axes[0].set_ylabel("Mean F1 vs uncompressed baseline")
    axes[0].legend(loc="lower left", fontsize=9)
    fig.suptitle("First-half vs second-half questions degrade asymmetrically under KV compression",
                 y=1.02, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] {out_png}")

    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "halves_vs_rate.csv", index=False)


# ============================== Plot 2: per-context scatter ==============================

def plot_scatter(scores: pd.DataFrame, out_png: Path,
                 method: str = SCATTER_METHOD, rate: float = SCATTER_RATE):
    """Per-context scatter of Q1-20 mean F1 vs Q21-40 mean F1 at one (method, rate)."""
    pts_x, pts_y, labels = [], [], []
    for i in range(len(scores)):
        x = mean_f1(scores, i, method, rate, FIRST_HALF)
        y = mean_f1(scores, i, method, rate, SECOND_HALF)
        if np.isnan(x) or np.isnan(y):
            continue
        pts_x.append(x); pts_y.append(y)
        labels.append(scores.iloc[i]["dataset"])

    pts_x, pts_y = np.array(pts_x), np.array(pts_y)

    fig, ax = plt.subplots(figsize=(7, 7))

    unique_ds = sorted(set(labels))
    cmap = plt.get_cmap("tab20", len(unique_ds))
    colors = {ds: cmap(i) for i, ds in enumerate(unique_ds)}
    for ds in unique_ds:
        mask = np.array([l == ds for l in labels])
        ax.scatter(pts_x[mask], pts_y[mask], label=ds, alpha=0.7,
                   s=45, color=colors[ds], edgecolor="k", linewidth=0.3)

    ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="y = x (if halves were identical)")

    # Regression line + Pearson r
    if len(pts_x) > 2:
        slope, intercept = np.polyfit(pts_x, pts_y, 1)
        xx = np.linspace(0, 1, 50)
        ax.plot(xx, slope * xx + intercept, "r-", linewidth=1.5,
                label=f"fit: y={slope:.2f}x+{intercept:.2f}")
        r = np.corrcoef(pts_x, pts_y)[0, 1]
    else:
        r = float("nan")

    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel(f"Mean F1 on Q1-20 (first-half) | {method} @ rate={rate}")
    ax.set_ylabel(f"Mean F1 on Q21-40 (second-half) | {method} @ rate={rate}")
    ax.set_title(f"Per-context first-half vs second-half F1  (Pearson r = {r:.3f})")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] {out_png}  (Pearson r = {r:.3f}, n = {len(pts_x)} contexts)")


# ============================== Plot 3: profile-transfer gap ==============================

def compute_profile_transfer(scores: pd.DataFrame,
                             train_qs: List[int], test_qs: List[int]
                             ) -> Dict[str, float]:
    """
    Per context: find best (method, rate) on train_qs AND best on test_qs.
    Compare. Returns aggregate metrics:
      - transfer_score:   mean test-F1 of profile-picked (method, rate)
      - oracle_score:     mean test-F1 of oracle-picked (method, rate) on test
      - choice_acc:       fraction of contexts where (method, rate) matches exactly
      - method_acc:       fraction where method matches
      - rate_acc:         fraction where rate matches
      - within_eps_acc:   fraction where profile choice's test-F1 is within 0.01 of oracle
    """
    transfer, oracle = [], []
    exact_match = method_match = rate_match = within_eps = 0
    n = 0
    for i in range(len(scores)):
        best_train_score = -1.0
        best_train_choice = None
        best_train_test_score = float("nan")
        best_test_score = -1.0
        best_test_choice = None
        for method in METHODS:
            for rate in RATES:
                s_train = mean_f1(scores, i, method, rate, train_qs)
                s_test = mean_f1(scores, i, method, rate, test_qs)
                if np.isnan(s_train) or np.isnan(s_test):
                    continue
                if s_train > best_train_score:
                    best_train_score = s_train
                    best_train_choice = (method, rate)
                    best_train_test_score = s_test
                if s_test > best_test_score:
                    best_test_score = s_test
                    best_test_choice = (method, rate)
        if best_train_choice is None or best_test_choice is None:
            continue
        n += 1
        transfer.append(best_train_test_score)
        oracle.append(best_test_score)
        if best_train_choice == best_test_choice:
            exact_match += 1
        if best_train_choice[0] == best_test_choice[0]:
            method_match += 1
        if best_train_choice[1] == best_test_choice[1]:
            rate_match += 1
        if abs(best_test_score - best_train_test_score) <= 0.01:
            within_eps += 1

    if n == 0:
        return {"transfer_score": float("nan"), "oracle_score": float("nan"),
                "choice_acc": float("nan"), "method_acc": float("nan"),
                "rate_acc": float("nan"), "within_eps_acc": float("nan"), "n": 0}
    return {
        "transfer_score": float(np.mean(transfer)),
        "oracle_score": float(np.mean(oracle)),
        "choice_acc": exact_match / n,
        "method_acc": method_match / n,
        "rate_acc": rate_match / n,
        "within_eps_acc": within_eps / n,
        "n": n,
    }


def plot_profile_transfer(scores: pd.DataFrame, out_gap_png: Path, out_acc_png: Path):
    """Two variants of profile-transfer evidence for three splits (seq / reverse / random)."""
    # Sequential
    seq = compute_profile_transfer(scores, FIRST_HALF, SECOND_HALF)
    # Reverse
    rev = compute_profile_transfer(scores, SECOND_HALF, FIRST_HALF)
    # Random (avg 10 splits to reduce noise)
    rng = random.Random(RANDOM_SEED)
    all_qs = list(range(1, 41))
    rand_runs = []
    n_splits = 10
    for _ in range(n_splits):
        shuffled = all_qs[:]
        rng.shuffle(shuffled)
        train = sorted(shuffled[:20])
        test = sorted(shuffled[20:])
        rand_runs.append(compute_profile_transfer(scores, train, test))
    # Average numeric metrics across the 10 random splits
    rand = {k: float(np.mean([r[k] for r in rand_runs])) for k in rand_runs[0]
            if k != "n"}
    rand["n"] = int(np.mean([r["n"] for r in rand_runs]))

    splits = {"Sequential (Q1-20 → Q21-40)": seq,
              "Sequential reverse (Q21-40 → Q1-20)": rev,
              f"Random (avg of {n_splits} splits)": rand}

    print("\n[profile-transfer]")
    for name, r in splits.items():
        print(f"  {name}")
        print(f"    oracle={r['oracle_score']:.4f}  transfer={r['transfer_score']:.4f}  "
              f"gap={r['oracle_score']-r['transfer_score']:.4f}")
        print(f"    choice_acc={r['choice_acc']:.3f}  method_acc={r['method_acc']:.3f}  "
              f"rate_acc={r['rate_acc']:.3f}  within_eps_acc={r['within_eps_acc']:.3f}")

    # -------- Plot A: original gap (F1 delta) --------
    fig, ax = plt.subplots(figsize=(8, 5.5))
    labels = list(splits.keys())
    short_labels = [s.replace(" ", "\n", 1) for s in labels]
    oracles = [splits[s]["oracle_score"] for s in labels]
    transfers = [splits[s]["transfer_score"] for s in labels]
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w/2, oracles, w, label="Oracle (best if we could profile on test)",
           color="tab:green", alpha=0.8, edgecolor="k")
    ax.bar(x + w/2, transfers, w, label="Transfer (profile on train, apply to test)",
           color="tab:red", alpha=0.8, edgecolor="k")
    for i, (o, t) in enumerate(zip(oracles, transfers)):
        ax.annotate(f"gap\n{o - t:.4f}", xy=(i, max(o, t) + 0.01), ha="center",
                    fontsize=10,
                    bbox=dict(boxstyle="round,pad=0.3", fc="yellow", alpha=0.6))
    ax.set_xticks(x); ax.set_xticklabels(short_labels)
    ax.set_ylabel("Mean F1 on test questions (per-context oracle selection)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Profile-transfer gap: sequential split loses more quality than random split")
    ax.legend(loc="lower right"); ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(out_gap_png, dpi=200, bbox_inches="tight")
    plt.close(fig); print(f"[plot] {out_gap_png}")

    # -------- Plot B: selection accuracy --------
    fig, ax = plt.subplots(figsize=(9, 5.5))
    metric_keys = ["choice_acc", "method_acc", "rate_acc", "within_eps_acc"]
    metric_pretty = ["Exact (method, rate)", "Method only", "Rate only",
                     "Near-optimal (≤0.01 F1 gap)"]
    random_baselines = {
        "choice_acc": 1.0 / (len(METHODS) * len(RATES)),
        "method_acc": 1.0 / len(METHODS),
        "rate_acc": 1.0 / len(RATES),
        "within_eps_acc": None,
    }

    xm = np.arange(len(metric_keys))
    w = 0.25
    colors = ["tab:blue", "tab:orange", "tab:gray"]
    offsets = [-w, 0.0, w]
    for (name, r), off, color in zip(splits.items(), offsets, colors):
        vals = [r[k] for k in metric_keys]
        ax.bar(xm + off, vals, w, label=name, color=color, alpha=0.85, edgecolor="k")
        for i, v in enumerate(vals):
            ax.annotate(f"{v*100:.1f}%", xy=(xm[i] + off, v + 0.015),
                        ha="center", fontsize=8.5)

    for i, k in enumerate(metric_keys):
        b = random_baselines[k]
        if b is not None:
            ax.hlines(b, xm[i] - 1.5*w, xm[i] + 1.5*w,
                      colors="red", linestyles="dashed", linewidth=1.2)
            ax.annotate(f"uniform\n{b*100:.1f}%", xy=(xm[i] + 1.6*w, b),
                        ha="left", va="center", fontsize=7.5, color="red")

    ax.set_xticks(xm); ax.set_xticklabels(metric_pretty, fontsize=9)
    ax.set_ylabel("Selection accuracy across contexts (higher = profile transfers well)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Selection accuracy: how often does profile-picked (method, rate) equal the oracle?")
    ax.legend(loc="upper left", fontsize=9); ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(out_acc_png, dpi=200, bbox_inches="tight")
    plt.close(fig); print(f"[plot] {out_acc_png}")

    # CSV dumps
    rows = []
    for name, r in splits.items():
        row = {"split": name}; row.update(r)
        row["gap"] = r["oracle_score"] - r["transfer_score"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT_DIR / "profile_transfer.csv", index=False)


# ============================== Main ==============================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[load] {SCORES_CSV}")
    scores = pd.read_csv(SCORES_CSV)
    print(f"  rows: {len(scores)}")

    plot_halves_vs_rate(scores, OUT_DIR / "halves_vs_rate.png")
    plot_scatter(scores, OUT_DIR / "halves_scatter.png")
    plot_profile_transfer(scores,
                          OUT_DIR / "profile_transfer_gap.png",
                          OUT_DIR / "profile_transfer_accuracy.png")

    print(f"\n[done] plots in {OUT_DIR}")


if __name__ == "__main__":
    main()
