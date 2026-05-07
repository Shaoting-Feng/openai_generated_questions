#!/usr/bin/env python3
"""Replot the primary 10-parts anchored result, dropping the offload baseline
so the x-axis can zoom in on the interesting region (the other curves)."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

DIR = Path("/home/shaoting/openai_generated_questions/online_reprofile_motivation_0429/final_anchored_split/sim_results/primary")
OUT = Path("/home/shaoting/openai_generated_questions/online_reprofile_motivation_0429/final_anchored_split/sim_results/plot_anchored_primary_no_offload.png")

ours    = pd.read_csv(DIR / "ours.csv")
oracle  = pd.read_csv(DIR / "oracle.csv")
snapkv  = pd.read_csv(DIR / "snapkv.csv")
knorm   = pd.read_csv(DIR / "knorm.csv")
keydiff = pd.read_csv(DIR / "keydiff.csv")
prefill = pd.read_csv(DIR / "prefill.csv")

fig, ax = plt.subplots(figsize=(8, 6))
series = [
    ("ours",                    ours,    "o-",  "tab:red",    8),
    ("oracle (profile on test)",oracle,  "o--", "tab:red",    7),
    ("prefill",                 prefill, "*",   "black",     16),
    ("snapkv",                  snapkv,  "v-",  "tab:blue",   6),
    ("knorm",                   knorm,   "^-",  "tab:green",  6),
    ("keydiff",                 keydiff, "D-",  "tab:purple", 6),
]
for name, df, fmt, color, ms in series:
    d = df.dropna(subset=["total_ttft", "avg_score"]).sort_values("total_ttft")
    if d.empty:
        continue
    ax.plot(d["total_ttft"], d["avg_score"], fmt, label=name, color=color, markersize=ms, linewidth=1.5)

ax.set_xlabel("Total TTFT (s)")
ax.set_ylabel("Average F1 score on test questions")
ax.set_title("Quality vs TTFT — 10-parts halves split (no offload, gap=31.4 pp)")
ax.grid(True, alpha=0.3)
ax.set_xlim(left=0)
ax.set_ylim(bottom=0, top=1.05)
ax.legend(loc="lower right", ncol=2)
fig.tight_layout()
fig.savefig(OUT, dpi=200)
plt.close(fig)
print(f"[plot] {OUT}")
