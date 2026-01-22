import pandas as pd

# Define the name of the input file
file_to_read = 'speed_profile_llama8b.csv'

try:
    # Read the data from the CSV file, setting 'device' as the index column
    df_original = pd.read_csv(file_to_read, index_col='device')
except FileNotFoundError:
    print(f"Error: The file '{file_to_read}' was not found.")
    print("Please make sure you have saved your data into a file with this name.")
    exit()

# Generate 10 CSVs for i = 1 to 10
for i in range(1, 11):
    # Create a copy of the original DataFrame to modify
    df_new = df_original.copy()

    # Calculate the new 'A' value for 'ssd': 0.1221 / 1000 / i
    new_a_value = 0.1221 / 1000 / i

    # Modify the 'A' column value for the 'ssd' row
    # The .loc accessor is used to access the row by index name ('ssd') and column name ('A')
    df_new.loc['ssd', 'A'] = new_a_value

    # Define the output file name (1.csv, 2.csv, ..., 10.csv)
    file_name = f"{i}.csv"

    # Save the modified DataFrame to a CSV file. 
    # index=True ensures the 'device' column (which is the index) is included in the output file.
    df_new.to_csv(file_name, index=True)

    print(f"Generated file: {file_name} with 'ssd' A value: {new_a_value:.10f}")

print("\nSuccessfully generated 10 CSV files by reading from 'input_data.csv'.")