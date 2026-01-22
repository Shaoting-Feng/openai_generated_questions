import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np # Standard practice, though not strictly required if only pd is used for sums

def get_impress_rate_avg(rate_file):
    """
    Loads an impress rate CSV, finds the column ending with '_ratio_mean',
    and calculates the average of that column.
    
    Args:
        rate_file (str): The file path for the impress rate CSV.
    
    Returns:
        float or None: The average rate, or None if an error occurs.
    """
    try:
        df = pd.read_csv(rate_file)
        # Find columns that end with '_ratio_mean'
        ratio_mean_cols = [col for col in df.columns if col.endswith('_ratio_mean')]
        if not ratio_mean_cols:
            print(f"Error: Column ending with '_ratio_mean' not found in {rate_file}. Returning None.")
            return None

        # Use the first matching column found
        rate_column = ratio_mean_cols[0]
        # Calculate the mean of the column
        avg_rate = df[rate_column].mean()
        return avg_rate

    except FileNotFoundError:
        print(f"Error: Impress rate file not found: {rate_file}. Returning None.")
        return None
    except Exception as e:
        print(f"An error occurred while reading impress rate file {rate_file}: {e}. Returning None.")
        return None

def process_and_plot_csvs_modified(csv_file1, csv_file2, impress_rate_file1, impress_rate_file2, label1_name, label2_name, output_filename="cpu_token_comparison_modified.png"):
    """
    Loads two main CSV files, sums the 'cpu_token' column of each.
    The sum for the 'impress' group is modified by multiplying it by (1 - avg_impress_rate).
    Saves the plot of the sums in a bar chart to a file.

    Args:
        csv_file1 (str): The file path for the first main CSV (e.g., 'ours').
        csv_file2 (str): The file path for the second main CSV (e.g., 'impress').
        impress_rate_file1 (str): The file path for the first impress rate CSV.
        impress_rate_file2 (str): The file path for the second impress rate CSV.
        label1_name (str): The name to use for the first CSV in the plot (e.g., 'ours').
        label2_name (str): The name to use for the second CSV in the plot (e.g., 'impress').
        output_filename (str): The name for the output image file.
    """
    
    # --- 1. Load and Process Main CSVs ---
    
    # Process CSV 1 ('ours')
    try:
        df1 = pd.read_csv(csv_file1)
        if 'cpu_token' in df1.columns:
            sum1 = df1['cpu_token'].sum()
        else:
            print(f"Error: Column 'cpu_token' not found in {csv_file1}. Exiting.")
            return
    except Exception as e:
        print(f"An error occurred while reading {csv_file1}: {e}. Exiting.")
        return

    # Process CSV 2 ('impress')
    try:
        df2 = pd.read_csv(csv_file2)
        if 'cpu_token' in df2.columns:
            sum2 = df2['cpu_token'].sum()
        else:
            print(f"Error: Column 'cpu_token' not found in {csv_file2}. Exiting.")
            return
    except Exception as e:
        print(f"An error occurred while reading {csv_file2}: {e}. Exiting.")
        return

    # --- 2. Calculate Average Impress Rate ---
    rate1 = get_impress_rate_avg(impress_rate_file1)
    rate2 = get_impress_rate_avg(impress_rate_file2)

    if rate1 is None or rate2 is None:
        print("❌ Could not calculate one or both impress rates. Plotting aborted.")
        return

    avg_impress_rate = (rate1 + rate2) / 2
    print(f"Calculated Rates: Rate 1 = {rate1:.4f}, Rate 2 = {rate2:.4f}")
    print(f"Average Impress Rate: {avg_impress_rate:.4f}")
    
    # --- 3. Apply Adjustment to 'impress' sum ---
    if label2_name.lower() == 'impress':
        original_sum2 = sum2
        sum2 = original_sum2 * (1 - avg_impress_rate)
        print(f"Impress Sum Adjusted: {original_sum2:,.2f} * (1 - {avg_impress_rate:.4f}) = {sum2:,.2f}")
    
    # --- 4. Prepare Data and Plot ---
    data = {
        'CSV File': [label1_name, label2_name],
        'Total CPU Tokens': [sum1, sum2]
    }
    plot_df = pd.DataFrame(data)

    plt.figure(figsize=(8, 6))
    bars = plt.bar(plot_df['CSV File'], plot_df['Total CPU Tokens'], color=['skyblue', 'salmon'])
    
    # Add the sum value on top of each bar
    for bar in bars:
        yval = bar.get_height()
        buffer = 0.02 * yval if yval != 0 else 0.1 
        plt.text(bar.get_x() + bar.get_width()/2, yval + buffer, 
                 f'{yval:,.2f}', ha='center', va='bottom')

    plt.xlabel('CSV Group Name')
    plt.ylabel('Total CPU Tokens (Sum of "cpu_token" column)')
    plt.title(f'Comparison of Total CPU Tokens: {label1_name} vs. {label2_name} (Adjusted)')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    try:
        plt.savefig(output_filename)
        print(f"\n✅ Plot successfully saved to {output_filename}")
    except Exception as e:
        print(f"❌ Error saving plot to file {output_filename}: {e}")
        
    plt.close()


if __name__ == "__main__":
    
    # =====================================================================
    # === REPLACE ALL 4 PATHS BELOW WITH YOUR ACTUAL FILE LOCATIONS ===
    # =====================================================================
    
    # File 1 (Base data for 'ours')
    file1_path = "/home/tensormesh/shaotingf/cacheserve/openai_generated_questions/intermediate_results/Mistral-7B-Instruct-v0p3/workload/ours/0p3.csv"
    label1_name = "ours"
    
    # File 2 (Base data for 'impress')
    file2_path = "/home/tensormesh/shaotingf/cacheserve/openai_generated_questions/intermediate_results/Mistral-7B-Instruct-v0p3/workload/impress/0p97.csv"
    label2_name = "impress"
    
    # Impress Rate File 1 (Must contain a column ending with '_ratio_mean')
    impress_rate_file1_path = "/home/tensormesh/shaotingf/cacheserve/openai_generated_questions/models/mistral7b/h2o_rates/presses_h2o_r0p97_rates.csv"
    
    # Impress Rate File 2 (Must contain a column ending with '_ratio_mean')
    impress_rate_file2_path = "/home/tensormesh/shaotingf/cacheserve/openai_generated_questions/models/mistral7b/h2o_rates2/presses_h2o_r0p97_rates.csv"
    
    output_file = "cpu_token_comparison_modified.png"
    
    # Execute the modified function
    print("Starting CPU Token Comparison Plot Generation...")
    process_and_plot_csvs_modified(
        file1_path, 
        file2_path, 
        impress_rate_file1_path, 
        impress_rate_file2_path, 
        label1_name, 
        label2_name,
        output_file
    )