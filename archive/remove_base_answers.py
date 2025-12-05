#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import pandas as pd
import re

def main():
    parser = argparse.ArgumentParser(description="Remove all base_answer{j} columns.")
    parser.add_argument("--in", dest="input_csv", required=True, help="Input CSV file")
    parser.add_argument("--out", dest="output_csv", required=True, help="Output CSV file")
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)

    # 匹配 base_answer{数字}
    pattern = re.compile(r"^base_answer\d+$")

    cols_to_drop = [c for c in df.columns if pattern.match(c)]
    print(f"Removing {len(cols_to_drop)} columns: {cols_to_drop}")

    df = df.drop(columns=cols_to_drop)

    df.to_csv(args.output_csv, index=False)
    print(f"Saved cleaned CSV to {args.output_csv}")

if __name__ == "__main__":
    main()
