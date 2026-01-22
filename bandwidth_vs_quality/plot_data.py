import os
import re
import pandas as pd
import matplotlib.pyplot as plt

def plot_quality_vs_bandwidth(directory_path):
    """
    Reads CSV files in a directory, extracts bandwidth from the filename 
    (assumes the number at the start is the GB/s bandwidth, e.g., '5csv.csv' -> 5.0),
    calculates the average quality ("avg_score"), and saves the plot as a PNG file.
    
    Args:
        directory_path (str): The path to the directory containing the CSV files.
    """
    
    bandwidths = []
    qualities = []
    
    # 🚨 REGEX PATTERN: Looks for a number (integer or float) at the 
    # START of the filename (^), e.g., '10csv.csv' -> '10'
    bandwidth_pattern = re.compile(r'^(\d+\.?\d*)', re.IGNORECASE)

    print(f"--- Scanning directory: {directory_path} ---")

    # 1. Iterate through all files in the directory
    for filename in os.listdir(directory_path):
        if filename.endswith('.csv'):
            file_path = os.path.join(directory_path, filename)
            
            # --- Extract Bandwidth from Filename ---
            match = bandwidth_pattern.search(filename)
            
            if match:
                try:
                    bandwidth = float(match.group(1))
                except ValueError:
                    print(f"Skipping file '{filename}': Could not convert bandwidth part to a number.")
                    continue
            else:
                print(f"Skipping file '{filename}': Bandwidth number not found at the start of the filename.")
                continue

            # --- Extract Quality from CSV ---
            try:
                df = pd.read_csv(file_path)
                
                if 'avg_score' in df.columns:
                    avg_quality = df['avg_score'].mean()
                    
                    bandwidths.append(bandwidth)
                    qualities.append(avg_quality)
                    
                    print(f"Processed: '{filename}' -> Bandwidth: {bandwidth:.2f} GB/s, Quality: {avg_quality:.2f}")
                else:
                    print(f"Skipping file '{filename}': 'avg_score' column not found.")
            
            except pd.errors.EmptyDataError:
                print(f"Skipping file '{filename}': File is empty.")
            except Exception as e:
                print(f"An error occurred while reading '{filename}': {e}")


    # 2. Plot and Save the results
    if not bandwidths:
        print("\n❌ No valid data points found to plot.")
        return

    # Create the plot 
    plt.figure(figsize=(10, 6))
    plt.scatter(bandwidths, qualities, color='blue', marker='o')
    
    # Add labels for each point 
    for i, (b, q) in enumerate(zip(bandwidths, qualities)):
        plt.annotate(f'{b:.1f} GB/s', (b, q), textcoords="offset points", xytext=(5,5), ha='center')

    # Set titles and labels
    plt.title('Quality Score vs. SSD Bandwidth (Data Extracted from Filename Start)', fontsize=16)
    plt.xlabel('SSD Bandwidth (GB/s)', fontsize=14)
    plt.ylabel('Average Quality Score', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # 💥 SAVE FIGURE TO FILE 💥
    output_filename = 'quality_vs_bandwidth_plot.png'
    plt.savefig(output_filename) 
    print(f"\n✅ Plot successfully saved to file: {output_filename}")
    
    # plt.show() is commented out to prevent a popup window
    # plt.show() 

# --- Script Execution ---
if __name__ == "__main__":
    target_directory = './results' 
    
    # --- Demonstration Data Setup (Creates files if directory is empty) ---
    if not os.path.exists(target_directory) or not os.listdir(target_directory):
        if not os.path.exists(target_directory):
             os.makedirs(target_directory)
        
        print(f"\nCreating demonstration files (e.g., 5csv.csv) in '{target_directory}'...")
        
        example_data = {
            '1csv.csv': [3.0, 3.1, 3.2],
            '5csv.csv': [4.5, 4.6, 4.4],
            '10csv.csv': [6.0, 6.1, 5.9]
        }
        
        for name, scores in example_data.items():
            df_ex = pd.DataFrame({'timestamp': range(len(scores)), 'avg_score': scores, 'other_data': [1, 2, 3]})
            df_ex.to_csv(os.path.join(target_directory, name), index=False)
            
        print("Demonstration files created. Running script...\n")
    # --------------------------------

    plot_quality_vs_bandwidth(target_directory)