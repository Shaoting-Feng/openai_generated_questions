#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# ============================
# Styling (safe default font)
# ============================
font_sz = 8
plt.rcParams["font.family"] = "Arial"   # avoid findfont error
plt.rcParams["font.size"] = font_sz

# --- CONFIGURATION ---
file_1_path = '/home/tensormesh/shaotingf/cacheserve/openai_generated_questions/periodic_updates/w.csv'
file_2_path = '/home/tensormesh/shaotingf/cacheserve/openai_generated_questions/periodic_updates/wo.csv'
file_3_path = '/home/tensormesh/shaotingf/cacheserve/end_to_end/real_trace/Azure_w.csv'
file_4_path = '/home/tensormesh/shaotingf/cacheserve/end_to_end/real_trace/Azure_wo.csv'

WINDOW_SCORE = 600
WINDOW_LATENCY = 10

COLOR_SCORE_DIFF = 'tab:blue'
COLOR_LAT_DIFF = 'tab:purple'
COLOR_UPDATE = 'red'

# --- LOAD ---
df1 = pd.read_csv(file_1_path, low_memory=False)
df2 = pd.read_csv(file_2_path, low_memory=False)
df3 = pd.read_csv(file_3_path, low_memory=False)
df4 = pd.read_csv(file_4_path, low_memory=False)

df3.columns = df3.columns.str.lower()
df4.columns = df4.columns.str.lower()

# --- TIMESTAMP (seconds → datetime) ---
df3["timestamp"] = pd.to_datetime(df3["timestamp"], unit="s")
if "timestamp" in df4.columns:
    df4["timestamp"] = pd.to_datetime(df4["timestamp"], unit="s")
else:
    df4["timestamp"] = df4.index

df3 = df3.sort_values("timestamp").reset_index(drop=True)
df4 = df4.sort_values("timestamp").reset_index(drop=True)

# --- LATENCY METRIC ---
for df in (df3, df4):
    if "ttft" in df.columns and "itl" in df.columns:
        df["composite"] = df["ttft"] + 10 * df["itl"]
    else:
        df["composite"] = 0.0

# --- UPDATE FLAGS ---
df1["is_update_entry"] = df1["is_update_entry"].astype(bool)

# --- ALIGN LENGTH ---
limit = int(min(len(df1), len(df2), len(df3), len(df4)) * 0.5)

# --- BUILD X AXIS (minutes) ---
x_ts = df3["timestamp"].iloc[:limit]
t0 = x_ts.iloc[0]
x = (x_ts - t0).dt.total_seconds() / 60.0

# --- DATA ---
score_w = df1["score"].iloc[:limit]
score_wo = df2["score"].iloc[:limit]
score_diff = (
    score_w.rolling(WINDOW_SCORE).mean()
    - score_wo.rolling(WINDOW_SCORE).mean()
)

lat_w = df3["composite"].iloc[:limit]
lat_wo = df4["composite"].iloc[:limit]
lat_diff = (
    lat_w.rolling(WINDOW_LATENCY).mean()
    - lat_wo.rolling(WINDOW_LATENCY).mean()
)

updates = df1["is_update_entry"].iloc[:limit]

# ============================================================
# FIGURE: Score (top) + Latency (bottom)
# ============================================================

fig, (ax_score, ax_latency) = plt.subplots(
    2, 1, figsize=(3.5, 2.5), sharex=True
)
plt.subplots_adjust(hspace=0.18)

# === Tightened title to reduce white space ===
fig.suptitle(
    "Difference (with − without periodic update)",
    fontsize=font_sz,
    y=0.9        # push title upward to remove empty space
)

# ------------------------------
# SCORE (TOP)
# ------------------------------
ax_score.plot(x, score_diff, color=COLOR_SCORE_DIFF, linewidth=1.0)

if updates.any():
    ax_score.fill_between(
        x, 0, 1, where=updates,
        color=COLOR_UPDATE, alpha=0.1,
        transform=ax_score.get_xaxis_transform(),
    )

ax_score.set_ylabel("Quality score", fontsize=font_sz, labelpad=1)
ax_score.grid(True, alpha=0.3, linewidth=0.5)
ax_score.tick_params(axis='both', which='major', pad=1)
ax_score.set_title("")

if ax_score.get_legend():
    ax_score.legend().remove()

ax_score.set_ylim(0.05, 0.13)

# ------------------------------
# LATENCY (BOTTOM)
# ------------------------------
ax_latency.plot(x, lat_diff, color=COLOR_LAT_DIFF, linewidth=1.0)
ax_latency.axhline(0, color='gray', linewidth=0.5, linestyle='--')

if updates.any():
    ax_latency.fill_between(
        x, 0, 1, where=updates,
        color=COLOR_UPDATE, alpha=0.1,
        transform=ax_latency.get_xaxis_transform(),
    )

ax_latency.set_ylabel("Latency (s)", fontsize=font_sz, labelpad=1)
ax_latency.set_xlabel("Minutes since start", fontsize=font_sz, labelpad=1)
ax_latency.grid(True, alpha=0.3, linewidth=0.5)
ax_latency.tick_params(axis='both', which='major', pad=1)

ax_latency.set_xlim(2.5, 4.5)
ax_latency.xaxis.set_major_locator(MultipleLocator(1))

if ax_latency.get_legend():
    ax_latency.legend().remove()

# === Tighter top margin to reduce whitespace ===
plt.tight_layout(rect=[0, 0.03, 1, 0.94])

# --- Save PDF ---
outname = "score_and_latency_diff_clean.pdf"
plt.savefig(outname, bbox_inches="tight")
plt.close(fig)
print("Saved", outname)
