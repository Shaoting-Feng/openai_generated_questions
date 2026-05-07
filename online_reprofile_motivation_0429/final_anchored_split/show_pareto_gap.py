#!/usr/bin/env python3
"""Compute the Pareto-frontier vertical gap between ours and oracle at matched
TTFT values. This is the visually-intuitive "how much higher F1 at the same
compute budget" interpretation.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DIR = Path("/home/shaoting/openai_generated_questions/online_reprofile_motivation_0429/final_anchored_split/sim_results/primary")
ours = pd.read_csv(DIR / "ours.csv").sort_values("total_ttft").reset_index(drop=True)
oracle = pd.read_csv(DIR / "oracle.csv").sort_values("total_ttft").reset_index(drop=True)

# Build a TTFT grid spanning both curves; interpolate F1 for each.
xs_ours = ours["total_ttft"].to_numpy()
ys_ours = ours["avg_score"].to_numpy()
xs_or  = oracle["total_ttft"].to_numpy()
ys_or  = oracle["avg_score"].to_numpy()

lo = max(xs_ours.min(), xs_or.min())
hi = min(xs_ours.max(), xs_or.max())
grid = np.linspace(lo, hi, 100)
ours_at = np.interp(grid, xs_ours, ys_ours)
oracle_at = np.interp(grid, xs_or, ys_or)
gap_at = oracle_at - ours_at

print(f"Pareto vertical gap (oracle - ours), TTFT grid [{lo:.0f}, {hi:.0f}]s, 100 points:")
print(f"  max gap = {gap_at.max()*100:.2f} pp at TTFT ≈ {grid[gap_at.argmax()]:.0f}s")
print(f"  mean gap = {gap_at.mean()*100:.2f} pp")
print(f"  min gap = {gap_at.min()*100:.2f} pp")

# Plot: F1 vs TTFT (ours and oracle), plus the gap as a shaded region between them.
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
ax1.plot(xs_ours, ys_ours, "o-", color="tab:red", markersize=8, linewidth=1.5, label="ours")
ax1.plot(xs_or, ys_or, "o--", color="tab:red", markersize=7, linewidth=1.5, label="oracle (profile on test)")
ax1.fill_between(grid, ours_at, oracle_at, color="orange", alpha=0.25, label=f"vertical gap (max {gap_at.max()*100:.1f} pp)")
ax1.set_ylabel("Average F1 score on test questions")
ax1.set_title("Ours vs Oracle — Pareto frontier with vertical gap shaded")
ax1.grid(True, alpha=0.3)
ax1.set_ylim(0, 1.05)
ax1.legend(loc="lower right")

ax2.plot(grid, gap_at * 100, "-", color="tab:red", linewidth=2)
ax2.axhline(0, color="k", linewidth=0.5)
ax2.fill_between(grid, 0, gap_at * 100, color="orange", alpha=0.4)
ax2.set_xlabel("Total TTFT (s)")
ax2.set_ylabel("Pareto gap (pp)")
ax2.grid(True, alpha=0.3)

fig.tight_layout()
out_png = DIR.parent / "pareto_gap.png"
fig.savefig(out_png, dpi=200)
plt.close(fig)
print(f"[plot] {out_png}")
