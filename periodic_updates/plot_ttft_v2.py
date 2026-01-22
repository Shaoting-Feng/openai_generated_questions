#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D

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
# FIGURE: Score Diff (top) + Latency Diff (bottom)
# ============================================================

fig, (ax_score, ax_latency) = plt.subplots(2, 1, figsize=(24, 10), sharex=True)
plt.subplots_adjust(hspace=0.12)

# ------------------------------
# SCORE DIFF (TOP)
# ------------------------------
ax_score.plot(
    x, score_diff,
    color=COLOR_SCORE_DIFF,
    linewidth=2,
)

if updates.any():
    ax_score.fill_between(
        x, 0, 1,
        where=updates,
        color=COLOR_UPDATE, alpha=0.1,
        transform=ax_score.get_xaxis_transform(),
    )

# Polished academic label
ax_score.set_ylabel(
    "Quality score diff (periodic − no-update)",
    fontsize=14,
    weight="bold"
)

ax_score.grid(True, linestyle="--", alpha=0.3)

# Remove legend and title (caption)
ax_score.set_title("")
ax_score.legend().remove() if ax_score.get_legend() else None

# ------------------------------
# LATENCY DIFF (BOTTOM)
# ------------------------------
ax_latency.plot(
    x, lat_diff,
    color=COLOR_LAT_DIFF,
    linewidth=2,
)

ax_latency.axhline(0, color='gray', linewidth=1, linestyle='--')

if updates.any():
    ax_latency.fill_between(
        x, 0, 1,
        where=updates,
        color=COLOR_UPDATE, alpha=0.1,
        transform=ax_latency.get_xaxis_transform(),
    )

# Polished academic label
ax_latency.set_ylabel(
    "Latency diff (periodic − no-update)",
    fontsize=14,
    weight="bold"
)

ax_latency.set_xlabel("Minutes since start", fontsize=14)
ax_latency.grid(True, linestyle="--", alpha=0.3)
ax_latency.set_xlim(2.5, 15)

# Remove legend
ax_latency.legend().remove() if ax_latency.get_legend() else None

# X tick every 1 minute
ax_latency.xaxis.set_major_locator(ticker.MultipleLocator(1))

plt.tight_layout(rect=[0, 0.03, 1, 0.98])

outname = "score_and_latency_diff_clean.png"
plt.savefig(outname)
plt.close(fig)
print("Saved", outname)
