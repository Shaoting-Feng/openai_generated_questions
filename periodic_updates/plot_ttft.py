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

print(f"Configuration: Score Window = {WINDOW_SCORE}, Latency Window = {WINDOW_LATENCY}")

# --- LOAD DATASETS ---
print("Loading datasets...")
df1 = pd.read_csv(file_1_path, low_memory=False)
df2 = pd.read_csv(file_2_path, low_memory=False)
df3 = pd.read_csv(file_3_path, low_memory=False)
df4 = pd.read_csv(file_4_path, low_memory=False)

# --- PREPARE DATA ---

# 1. Parse Timestamps
if 'timestamp' in df3.columns:
    df3['timestamp'] = pd.to_datetime(df3['timestamp'])
else:
    df3['timestamp'] = df3.index

if 'timestamp' in df4.columns:
    df4['timestamp'] = pd.to_datetime(df4['timestamp'])
else:
    df4['timestamp'] = df4.index

# 2. Calculate Composite Metric (Latency)
for df in [df3, df4]:
    if 'ttft' in df.columns and 'itl' in df.columns:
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

# --- GENERATE PLOT ---

# Long plot format
fig, ax1 = plt.subplots(figsize=(24, 7))
ax2 = ax1.twinx()

# ==========================================
# AXIS 1 (LEFT): SCORE (Solid Lines)
# Window = 60
# ==========================================

score_w_ma = y_score_w.rolling(window=WINDOW_SCORE).mean()
score_wo_ma = y_score_wo.rolling(window=WINDOW_SCORE).mean()

# With Cache (Blue, Solid)
l1, = ax1.plot(x_w, score_w_ma, color=COLOR_WITH, linestyle='-', linewidth=2, label=f'Score: {label_w}')

# Without Cache (Orange, Solid)
l2, = ax1.plot(x_wo, score_wo_ma, color=COLOR_WITHOUT, linestyle='-', linewidth=2, label=f'Score: {label_wo}')

# Highlight Updates (Red Background)
if updates_w.any():
    ax1.fill_between(x_w, 0, 1, where=updates_w, 
                     color='red', alpha=0.1, transform=ax1.get_xaxis_transform(),
                     label='Update Period')

# Settings for Left Axis
ax1.set_ylim(0, 1.02) 
ax1.set_xlabel('Timestamp', fontsize=12)
ax1.set_ylabel(f'Score (MA={WINDOW_SCORE})', color='black', fontsize=12, weight='bold')
ax1.tick_params(axis='y', labelcolor='black')
ax1.grid(True, linestyle='--', alpha=0.3)

# ==========================================
# AXIS 2 (RIGHT): LATENCY (Dashed Lines)
# Window = 10
# ==========================================

lat_w_ma = y_lat_w.rolling(window=WINDOW_LATENCY).mean()
lat_wo_ma = y_lat_wo.rolling(window=WINDOW_LATENCY).mean()

# With Cache (Blue, Dashed)
l3, = ax2.plot(x_w, lat_w_ma, color=COLOR_WITH, linestyle='--', linewidth=1.5, label=f'Lat: {label_w}')

# Without Cache (Orange, Dashed)
l4, = ax2.plot(x_wo, lat_wo_ma, color=COLOR_WITHOUT, linestyle='--', linewidth=1.5, label=f'Lat: {label_wo}')

# Settings for Right Axis
ax2.set_ylim(0, 8)
ax2.set_ylabel(f'Latency (MA={WINDOW_LATENCY})', color='black', fontsize=12, weight='bold')
ax2.tick_params(axis='y', labelcolor='black')

# --- COMBINED LEGEND ---
# Manually ordering logic: Group by With Cache then Without Cache
lines = [l1, l3, l2, l4]
labels = [l.get_label() for l in lines]

ax1.legend(lines, labels, loc='center right', framealpha=0.9, bbox_to_anchor=(0.98, 0.5))

plt.title(f'Color by Experiment: Blue={label_w}, Orange={label_wo}\nSolid=Score, Dashed=Latency', fontsize=16)
plt.tight_layout()

# --- SAVE ---
filename = 'mixed_window_color_by_type.png'
plt.savefig(filename)
print(f"Saved: {filename}")
plt.close(fig)

print("Done! Plot generated with unified color scheme.")