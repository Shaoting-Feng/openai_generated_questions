#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import argparse
import sys


def analyze_token_usage(csv_file_path):
    """
    Analyzes token usage data from a CSV file to calculate percentages 
    and average scores for CPU and SSD tokens.

    Args:
        csv_file_path (str): The path to the input CSV file.
    """
    
    # 1. Load the data
    try:
        print(f"Attempting to load data from: {csv_file_path}")
        df = pd.read_csv(csv_file_path)
    except FileNotFoundError:
        print(f"Error: The file '{csv_file_path}' was not found.")
        sys.exit(1)  # Exit with an error code
    except Exception as e:
        print(f"An error occurred while reading the CSV: {e}")
        sys.exit(1)

    # 2. Define the key token columns for analysis
    token_cols = ['prefill_token', 'cpu_token', 'ssd_token', 'remote_token']
    non_prefill_cols = ['cpu_token', 'ssd_token', 'remote_token']

    # 3. Data Validation: Check for the "only one non-zero" rule
    #    (This is just a sanity check / warning. We still proceed.)

    # Check 1: Ensure the sum of tokens in the specified columns is non-zero
    df['total_tokens'] = df[token_cols].sum(axis=1)

    # Check 2: Count how many of the token columns are greater than 0
    df['non_zero_count'] = (df[token_cols] > 0).sum(axis=1)

    # Check 3: Identify invalid rows where the rule is violated
    invalid_rows = df[df['non_zero_count'] > 1]

    if not invalid_rows.empty:
        print("--- ⚠️ WARNING: Data Validation Failed ⚠️ ---")
        print(f"Found {len(invalid_rows)} row(s) that violate the rule (more than one token column is non-zero):")
        try:
            print(invalid_rows[['dataset', 'q_id'] + token_cols].head())
        except KeyError:
            # If dataset/q_id not in columns, just print token columns
            print(invalid_rows[token_cols].head())
        print("-------------------------------------------\n")
    else:
        print("--- ✅ Data Validation Passed: All rows adhere to the 'only one non-zero token' rule. ---\n")

    # 4. Prepare for Analysis
    #    We focus on rows where cpu/ssd/remote have at least one non-zero token.
    df['non_prefill_total'] = df[non_prefill_cols].sum(axis=1)
    analysis_df = df[df['non_prefill_total'] > 0].copy()

    if analysis_df.empty:
        print("No rows found with non-zero cpu/ssd/remote tokens. Cannot proceed with calculations.")
        return

    # "Valid rows" here means rows where at least one of cpu/ssd/remote is used.
    total_valid_rows = len(analysis_df)

    # Overall token sum for percentage-of-tokens metric.
    # This includes prefill_token; change to non_prefill_total.sum() if you want only cpu/ssd/remote.
    total_tokens_sum = analysis_df[token_cols].sum().sum()

    # 5. Perform the calculations for CPU and SSD
    results = {}

    for resource in ['cpu', 'ssd']:
        token_col = f'{resource}_token'

        # Metric 1: Resource % of Tokens
        resource_tokens_sum = analysis_df[token_col].sum()
        percent_tokens = (resource_tokens_sum / total_tokens_sum) * 100 if total_tokens_sum > 0 else 0.0

        # Metric 2: Resource % of Rows (weighted by token share)
        # row_weight = resource_token / (cpu + ssd + remote)
        row_weights = (analysis_df[token_col] / analysis_df['non_prefill_total']).fillna(0.0)
        resource_row_weight_sum = row_weights.sum()
        percent_rows = (resource_row_weight_sum / total_valid_rows) * 100 if total_valid_rows > 0 else 0.0

        # Metric 3: Average Score of Resource Rows (token-weighted)
        # Only consider rows where this resource has > 0 tokens.
        resource_mask = analysis_df[token_col] > 0
        resource_scores = analysis_df.loc[resource_mask, 'score']
        resource_weights = (
            analysis_df.loc[resource_mask, token_col] /
            analysis_df.loc[resource_mask, 'non_prefill_total']
        ).fillna(0.0)

        total_weight = resource_weights.sum()
        if total_weight > 0:
            avg_score = (resource_scores * resource_weights).sum() / total_weight
        else:
            avg_score = float('nan')

        results[resource] = {
            'Total Tokens Sum': resource_tokens_sum,
            '% of Tokens': percent_tokens,
            '% of Rows': percent_rows,
            'Average Score': avg_score,
        }

    # 6. Output the results
    print("-" * 50)
    print(f"### 📈 Overall Token Analysis")
    print(f"Total Valid Rows Analyzed (cpu/ssd/remote > 0): {total_valid_rows}")
    print(f"Total Tokens Analyzed (all token_cols): {total_tokens_sum:,.0f}")
    print("-" * 50)

    for resource, data in results.items():
        print(f"## 📊 {resource.upper()} Analysis")
        print(f"    * {resource.upper()} % of Tokens: {data['% of Tokens']:.2f}%")
        print(f"    * {resource.upper()} % of Rows (weighted): {data['% of Rows']:.2f}%")
        print(f"    * Average Score of {resource.upper()} Rows (token-weighted): {data['Average Score']:.4f}")
        print("-" * 50)


if __name__ == "__main__":
    # Create the parser
    parser = argparse.ArgumentParser(
        description="Analyze token usage data from a CSV file to calculate CPU and SSD metrics."
    )

    # Add the file path argument
    parser.add_argument(
        '--path',
        type=str,
        required=True,
        help="The path to the input CSV file (e.g., 'dataset.csv')."
    )

    # Parse the arguments
    args = parser.parse_args()

    # Call the main analysis function with the provided path
    analyze_token_usage(args.path)
