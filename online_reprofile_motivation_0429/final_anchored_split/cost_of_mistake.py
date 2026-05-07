#!/usr/bin/env python3
"""For each context, compute the F1 cost of picking wrong on each axis:
  - wrong_rate_cost   = oracle_F1 - max(F1 with right method, wrong rate)
  - wrong_method_cost = oracle_F1 - max(F1 with right rate, wrong method)

This separates "how often does ours mis-pick on this axis" (frequency, not what we want)
from "what is the F1 penalty when ours mis-picks on this axis" (cost-of-mistake).

Test set = parts 6-10 (Q21-Q40).
"""
from pathlib import Path
import pandas as pd
import numpy as np

SCORES = pd.read_csv("/home/shaoting/openai_generated_questions/online_reprofile_motivation_0429/final_anchored_split/scores_anchored_f1.csv")
TEST_QS = list(range(21, 41))
METHODS = ["snapkv", "knorm", "keydiff"]
RATES = [0.3, 0.5, 0.7]

def f1_mean(row, method, rate, qs):
    suf = f"{rate:.1f}".replace(".", "p")
    cols = [f"{method}_{suf}_answer{q}" for q in qs]
    vals = pd.to_numeric(row[cols], errors="coerce").dropna()
    return float(vals.mean()) if len(vals) else float("nan")

per_ctx = []
for i in range(len(SCORES)):
    row = SCORES.iloc[i]
    grid = {}  # (m, r) -> F1 on test
    for m in METHODS:
        for r in RATES:
            grid[(m, r)] = f1_mean(row, m, r, TEST_QS)
    if any(np.isnan(v) for v in grid.values()):
        continue
    # Oracle
    (best_m, best_r), oracle_f1 = max(grid.items(), key=lambda kv: kv[1])

    # If forced to use wrong rate (best method, any other rate)
    other_rate_f1 = max([v for (mm, rr), v in grid.items() if mm == best_m and rr != best_r], default=float("nan"))
    wrong_rate_cost = oracle_f1 - other_rate_f1

    # If forced to use wrong method (best rate, any other method)
    other_method_f1 = max([v for (mm, rr), v in grid.items() if rr == best_r and mm != best_m], default=float("nan"))
    wrong_method_cost = oracle_f1 - other_method_f1

    # Range across axes (more general): fix the other axis at oracle's optimum
    rates_at_best_m = [grid[(best_m, r)] for r in RATES]
    methods_at_best_r = [grid[(m, best_r)] for m in METHODS]

    per_ctx.append({
        "dataset": row["dataset"], "idx": row["index_in_dataset"],
        "oracle_pick": f"{best_m}@{best_r}",
        "oracle_f1": oracle_f1,
        "best_other_rate_f1": other_rate_f1,
        "best_other_method_f1": other_method_f1,
        "wrong_rate_cost":   wrong_rate_cost,
        "wrong_method_cost": wrong_method_cost,
        "f1_range_across_rates_at_best_method":   max(rates_at_best_m) - min(rates_at_best_m),
        "f1_range_across_methods_at_best_rate":   max(methods_at_best_r) - min(methods_at_best_r),
    })

df = pd.DataFrame(per_ctx)
df.to_csv("/home/shaoting/openai_generated_questions/online_reprofile_motivation_0429/final_anchored_split/sim_results/cost_of_mistake.csv", index=False)

print("=" * 78)
print(f"Cost-of-mistake analysis (test = Q21-40, n={len(df)} contexts)")
print("=" * 78)
print()
print("Method 1: oracle_F1 - 'best F1 if FORCED to pick wrong on that axis'")
print(f"  Wrong rate cost   (right method, wrong rate):   mean={df['wrong_rate_cost'].mean()*100:.2f} pp,  median={df['wrong_rate_cost'].median()*100:.2f} pp,  max={df['wrong_rate_cost'].max()*100:.2f} pp")
print(f"  Wrong method cost (right rate,   wrong method): mean={df['wrong_method_cost'].mean()*100:.2f} pp,  median={df['wrong_method_cost'].median()*100:.2f} pp,  max={df['wrong_method_cost'].max()*100:.2f} pp")
print()
print("Method 2: F1 range when we sweep the named axis (other axis at oracle-optimal)")
print(f"  Range across rates   (best method fixed):   mean={df['f1_range_across_rates_at_best_method'].mean()*100:.2f} pp,  median={df['f1_range_across_rates_at_best_method'].median()*100:.2f} pp")
print(f"  Range across methods (best rate fixed):     mean={df['f1_range_across_methods_at_best_rate'].mean()*100:.2f} pp,  median={df['f1_range_across_methods_at_best_rate'].median()*100:.2f} pp")
print()
print("Interpretation: bigger range = bigger cost-of-mistake on that axis.")
print()
print("Top-10 contexts where wrong-method cost > wrong-rate cost (method choice matters more):")
df["delta"] = df["wrong_method_cost"] - df["wrong_rate_cost"]
print(df.nlargest(10, "delta")[["dataset","idx","oracle_pick","wrong_rate_cost","wrong_method_cost","delta"]].to_string(index=False))
print()
print("Top-5 contexts where wrong-rate cost > wrong-method cost (rate matters more):")
print(df.nsmallest(5, "delta")[["dataset","idx","oracle_pick","wrong_rate_cost","wrong_method_cost","delta"]].to_string(index=False))
