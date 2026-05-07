#!/usr/bin/env python3
"""For the winning split (needle_front Q1-6 -> synth_rear Q19-24), show
per-context what 'ours' picks vs what 'oracle' picks WHEN COMPRESSION IS FORCED.

We force compression by restricting the candidate pool to {snapkv,knorm,keydiff} ×
{0.3, 0.5, 0.7} — i.e., no kvzip0/base.  This emulates what happens in the
simulator at low alpha when the storage capacity forces every context to be
compressed.

Under that constraint:
  ours    = argmax F1 on PROFILE questions (Q1-6)
  oracle  = argmax F1 on TEST questions (Q19-24)
"""
import pandas as pd
import numpy as np

SCORES = pd.read_csv("/home/shaoting/openai_generated_questions/online_reprofile_motivation_0429/exploratory_adversarial/scores_adv_f1.csv")
PROFILE_QS = list(range(1, 7))    # needle, front
TEST_QS    = list(range(19, 25))  # synthesis, rear
METHODS = ["snapkv", "knorm", "keydiff"]
RATES = [0.3, 0.5, 0.7]

def f1_mean(row, method, rate, qs):
    suf = f"{rate:.1f}".replace(".", "p")
    cols = [f"{method}_{suf}_answer{q}" for q in qs]
    vals = pd.to_numeric(row[cols], errors="coerce").dropna()
    return float(vals.mean()) if len(vals) else float("nan")

results = []
for i in range(len(SCORES)):
    row = SCORES.iloc[i]
    candidates = []
    for m in METHODS:
        for r in RATES:
            pf1 = f1_mean(row, m, r, PROFILE_QS)
            tf1 = f1_mean(row, m, r, TEST_QS)
            candidates.append((m, r, pf1, tf1))

    ours_pick   = max(candidates, key=lambda x: (x[2], -x[1]))   # by profile F1
    oracle_pick = max(candidates, key=lambda x: (x[3], -x[1]))   # by test F1

    results.append({
        "dataset": row["dataset"],
        "idx": row["index_in_dataset"],
        "ours_pick":     f"{ours_pick[0]}@{ours_pick[1]}",
        "ours_profile_f1": ours_pick[2],
        "ours_test_f1":    ours_pick[3],
        "oracle_pick":   f"{oracle_pick[0]}@{oracle_pick[1]}",
        "oracle_test_f1": oracle_pick[3],
        "gap_pp": (oracle_pick[3] - ours_pick[3]) * 100,
        "agree":   ours_pick[:2] == oracle_pick[:2],
    })

df = pd.DataFrame(results)
df = df.sort_values("gap_pp", ascending=False).reset_index(drop=True)
df.to_csv("/home/shaoting/openai_generated_questions/online_reprofile_motivation_0429/exploratory_adversarial/sim_results/per_context_picks.csv", index=False)

print(f"Forced-compression picks (rate ∈ {{0.3, 0.5, 0.7}}, 9 candidates per context)")
print("=" * 78)
print(f"Total contexts:           {len(df)}")
print(f"Ours == Oracle:           {df['agree'].sum()}/{len(df)} ({100*df['agree'].mean():.0f}%)")
print(f"Avg ours test F1:         {df['ours_test_f1'].mean():.3f}")
print(f"Avg oracle test F1:       {df['oracle_test_f1'].mean():.3f}")
print(f"Avg gap (oracle − ours):  {df['gap_pp'].mean():.1f} pp")
print(f"Median gap:               {df['gap_pp'].median():.1f} pp")
print(f"Max gap:                  {df['gap_pp'].max():.1f} pp")

print("\n--- Top-10 contexts where ours mis-picks the most ---")
print(df[["dataset","idx","ours_pick","ours_test_f1","oracle_pick","oracle_test_f1","gap_pp"]].head(10).to_string(index=False))

print("\n--- 5 contexts where ours and oracle agree ---")
agree_df = df[df["agree"]].head(5)
if len(agree_df):
    print(agree_df[["dataset","idx","ours_pick","ours_test_f1","oracle_test_f1"]].to_string(index=False))
else:
    print("(none)")

print("\n--- What ours picks (counts) ---")
print(df["ours_pick"].value_counts().to_string())
print("\n--- What oracle picks (counts) ---")
print(df["oracle_pick"].value_counts().to_string())

# Confusion matrix: ours rows × oracle columns
print("\n--- Pick confusion matrix (rows=ours, cols=oracle) ---")
cm = pd.crosstab(df["ours_pick"], df["oracle_pick"])
print(cm.to_string())
