import pandas as pd
import matplotlib
# Force matplotlib to not use any Xwindows/GUI backend
matplotlib.use('Agg') 
import matplotlib.pyplot as plt

# --- CONFIGURATION ---
file_1_path = '/home/tensormesh/shaotingf/cacheserve/openai_generated_questions/periodic_updates/w.csv'       # Score (With)
file_2_path = '/home/tensormesh/shaotingf/cacheserve/openai_generated_questions/periodic_updates/wo.csv'      # Score (Without)
file_3_path = '/home/tensormesh/shaotingf/cacheserve/end_to_end/real_trace/Azure_w.csv'  # Time/Lat (With)
file_4_path = '/home/tensormesh/shaotingf/cacheserve/end_to_end/real_trace/Azure_wo.csv' # Time/Lat (Without)

# Labels
label_w = "With Cache"
label_wo = "Without Cache"

# Windows
WINDOW_SCORE = 60
WINDOW_LATENCY = 10

# Colors
COLOR_WITH = 'tab:blue'      # 蓝色系
COLOR_WITHOUT = 'tab:orange' # 橙色系
COLOR_UPDATE = 'red'         # Color for the update period background

print(f"Configuration: Score Window = {WINDOW_SCORE}, Latency Window = {WINDOW_LATENCY}")

# --- LOAD DATASETS ---
print("Loading datasets...")
df1 = pd.read_csv(file_1_path, low_memory=False)
df2 = pd.read_csv(file_2_path, low_memory=False)
df3 = pd.read_csv(file_3_path, low_memory=False)
df4 = pd.read_csv(file_4_path, low_memory=False)

# --- PREPARE DATA ---

# 1. Parse Timestamps
# Apply the parsing logic from the original script
for df in [df3, df4]:
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
    else:
        # Assuming index is a proxy for time if 'timestamp' is missing
        df['timestamp'] = df.index

# 2. Calculate Composite Metric (Latency)
for df in [df3, df4]:
    if 'ttft' in df.columns and 'itl' in df.columns:
        # Original calculation: ttft + 10 * itl
        df['composite'] = df['ttft'] + 10 * df['itl']
    else:
        df['composite'] = 0

# 3. Ensure 'is_update_entry' is boolean
for df in [df1, df2]:
    if 'is_update_entry' in df.columns:
        df['is_update_entry'] = df['is_update_entry'].astype(bool)
    else:
        df['is_update_entry'] = False

# --- DATA ALIGNMENT & SLICING (First 50%) ---

# === Pair 1: With Cache ===
len_w_total = min(len(df1), len(df3))
limit_w = int(len_w_total * 0.5) 

x_w = df3['timestamp'].iloc[:limit_w]
y_score_w = df1['score'].iloc[:limit_w]
y_lat_w = df3['composite'].iloc[:limit_w]
updates_w = df1['is_update_entry'].iloc[:limit_w]

# === Pair 2: Without Cache ===
len_wo_total = min(len(df2), len(df4))
limit_wo = int(len_wo_total * 0.5)

x_wo = df4['timestamp'].iloc[:limit_wo]
y_score_wo = df2['score'].iloc[:limit_wo]
y_lat_wo = df4['composite'].iloc[:limit_wo]
updates_wo = df2['is_update_entry'].iloc[:limit_wo]

print(f"Data prepared (First 50%). Generating plot...")

# --- GENERATE PLOT (2 Rows, 1 Column) ---

# Create a figure and a set of subplots
# sharex=True is crucial for time alignment
fig, (ax_score, ax_latency) = plt.subplots(2, 1, figsize=(24, 10), sharex=True)
plt.subplots_adjust(hspace=0.1) # Reduce vertical space between subplots

# --- AXIS 1 (TOP): SCORE ---
# Calculate Moving Averages for Score
score_w_ma = y_score_w.rolling(window=WINDOW_SCORE).mean()
score_wo_ma = y_score_wo.rolling(window=WINDOW_SCORE).mean()

# Plot Score lines
l1, = ax_score.plot(x_w, score_w_ma, color=COLOR_WITH, linestyle='-', linewidth=2, label=f'Score: {label_w}')
l2, = ax_score.plot(x_wo, score_wo_ma, color=COLOR_WITHOUT, linestyle='-', linewidth=2, label=f'Score: {label_wo}')

# Highlight Updates (Red Background) - CORRECTED USAGE
if updates_w.any():
    # Fill between the y-range 0 and 1, anchored to the X-axis of ax_score
    ax_score.fill_between(x_w, 0, 1, where=updates_w, 
                          color=COLOR_UPDATE, alpha=0.1, transform=ax_score.get_xaxis_transform(),
                          label='Update Period')

# Settings for Score Axis
ax_score.set_ylim(0, 1.02) 
ax_score.set_ylabel(f'Score (MA={WINDOW_SCORE})', color='black', fontsize=12, weight='bold')
ax_score.tick_params(axis='y', labelcolor='black')
ax_score.grid(True, linestyle='--', alpha=0.3)
ax_score.set_title(f'Performance Metrics Over Time (First 50% of Trace)', fontsize=16)

# --- AXIS 2 (BOTTOM): LATENCY ---
# Calculate Moving Averages for Latency
lat_w_ma = y_lat_w.rolling(window=WINDOW_LATENCY).mean()
lat_wo_ma = y_lat_wo.rolling(window=WINDOW_LATENCY).mean()

# Plot Latency lines
l3, = ax_latency.plot(x_w, lat_w_ma, color=COLOR_WITH, linestyle='--', linewidth=1.5, label=f'Lat: {label_w}')
l4, = ax_latency.plot(x_wo, lat_wo_ma, color=COLOR_WITHOUT, linestyle='--', linewidth=1.5, label=f'Lat: {label_wo}')

# Highlight Updates (Red Background) - CRUCIAL FIX: Use ax_latency.get_xaxis_transform()
if updates_w.any():
    # Fill between the y-range 0 and 1, anchored to the X-axis of ax_latency
    # This correctly spans the height of the latency plot (y=0 to y=1 normalized)
    ax_latency.fill_between(x_w, 0, 1, where=updates_w, 
                            color=COLOR_UPDATE, alpha=0.1, transform=ax_latency.get_xaxis_transform(),
                            # Use a non-legend label here to avoid duplication in the final legend
                            label='_nolegend_')

# Settings for Latency Axis
ax_latency.set_ylim(0, 8)
ax_latency.set_xlabel('Timestamp', fontsize=12)
ax_latency.set_ylabel(f'Latency (MA={WINDOW_LATENCY})', color='black', fontsize=12, weight='bold')
ax_latency.tick_params(axis='y', labelcolor='black')
ax_latency.grid(True, linestyle='--', alpha=0.3)

# --- COMBINED LEGEND ---
# Get lines/labels from both subplots for a unified legend
lines = [l1, l3, l2, l4]
# Sort for a clean legend: Score W, Lat W, Score WO, Lat WO
lines_sorted = [l1, l2, l3, l4]
labels = [l.get_label() for l in lines_sorted]

# Add the Update Period to the legend manually from ax_score
# Create a dummy line for the legend entry for the update period
from matplotlib.lines import Line2D
update_patch = Line2D([0], [0], color=COLOR_UPDATE, linewidth=0, marker='s', 
                      markersize=10, markerfacecolor=COLOR_UPDATE, alpha=0.2, label='Update Period')
lines_sorted.append(update_patch)
labels.append('Update Period')

# Place the legend on the top subplot (ax_score)
ax_score.legend(lines_sorted, labels, loc='upper right', framealpha=0.9, fontsize=10)

plt.tight_layout(rect=[0, 0.03, 1, 0.98]) # Adjust layout to make room for title

# --- SAVE ---
filename = 'mixed_window_2_row_plot.png'
plt.savefig(filename)
print(f"Saved: {filename}")
plt.close(fig)

print("Done! Plot generated with 2-row subplot structure and correct update periods.")