import papermill as pm

for value in [True, False]:
    # 1. Create a unique name based on the current value
    output_filename = f'output_{value}.ipynb'
    
    print(f"Running with {value}... Saving to {output_filename}")
    
    # 2. Run and save to that specific file
    pm.execute_notebook(
        'input.ipynb', 
        output_filename, 
        parameters={'with_periodic_updates': value}
    )