import pandas as pd
import matplotlib
# Force matplotlib to not use any Xwindows/GUI backend
matplotlib.use('Agg') 
import matplotlib.pyplot as plt

# Load the dataset
# Replace '1p7.csv' with your actual file name
df = pd.read_csv('1p7.csv')

# List of window sizes to generate
window_sizes = [200, 500, 1000, 2000]

for window in window_sizes:
    print(f"Generating plot for window size: {window}...")
    
    # --- Calculate Moving Averages ---
    # We use different column names so they don't overwrite each other if you were keeping them
    ttft_col = f'ttft_ma_{window}'
    score_col = f'score_ma_{window}'
    
    df[ttft_col] = df['ttft'].rolling(window=window).mean()
    df[score_col] = df['score'].rolling(window=window).mean()

    # --- Plotting ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    # 1. Plot TTFT
    ax1.plot(df.index, df['ttft'], color='lightblue', label='Raw TTFT', alpha=0.6)
    ax1.plot(df.index, df[ttft_col], color='blue', linewidth=2, label=f'TTFT ({window}-line Avg)')
    ax1.set_ylabel('TTFT')
    ax1.set_title(f'TTFT: Moving Average (Window = {window})')
    ax1.legend(loc='upper right')
    ax1.grid(True, linestyle='--', alpha=0.5)

    # 2. Plot Score
    ax2.plot(df.index, df['score'], color='lightcoral', label='Raw Score', alpha=0.6)
    ax2.plot(df.index, df[score_col], color='red', linewidth=2, label=f'Score ({window}-line Avg)')
    ax2.set_xlabel('Line Number (Index)')
    ax2.set_ylabel('Score')
    ax2.set_title(f'Score: Moving Average (Window = {window})')
    ax2.legend(loc='upper right')
    ax2.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()

    # --- SAVE instead of SHOW ---
    filename = f'plot_window_{window}.png'
    plt.savefig(filename)
    print(f"Saved: {filename}")
    
    # Close the plot to free up memory
    plt.close(fig) 

print("Done! Check your folder for the .png files.")