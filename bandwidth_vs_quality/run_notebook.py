import papermill as pm
import os

# Define the common base path for your CSV files
BASE_PATH = "/home/tensormesh/shaotingf/cacheserve/openai_generated_questions/bandwidth_vs_quality"

# Iterate over the notebook indices (1 through 10)
for i in range(1, 11):
    # 1. Dynamically create the unique CSV file path (e.g., 1.csv, 2.csv, etc.)
    csv_filename = f'{i}.csv'
    ttft_csv_path = os.path.join(BASE_PATH, csv_filename)
    
    # 2. Create unique input and output notebook names
    input_filename = f'varying_bandwidth.ipynb'
    output_filename = f'notebooks/executed_notebook_{i}.ipynb'
    
    print(f"\nRunning {input_filename} (Index: {i})...")
    print(f"   Passing TTFT_CSV: {ttft_csv_path}")
    
    # 3. Run the notebook and pass the parameters
    try:
        pm.execute_notebook(
            input_filename, 
            output_filename, 
            parameters={
                'TTFT_CSV': ttft_csv_path, # This parameter changes each loop iteration
                'NOTEBOOK_INDEX': i 
            }
        )
        print(f"✅ Success. Output saved to {output_filename}")
    except Exception as e:
        print(f"❌ Error executing {input_filename}: {e}")