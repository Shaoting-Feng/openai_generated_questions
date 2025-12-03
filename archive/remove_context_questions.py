#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Remove 'context' and all 'question{i}' columns.
Print only: <before_count> <after_count>
"""

import argparse
import re
import pandas as pd


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_csv", required=True)
    ap.add_argument("--out", dest="out_csv", required=True)
    return ap.parse_args()


def main():
    args = parse_args()

    df = pd.read_csv(args.in_csv)

    before = len(df.columns)

    drop_cols = [
        col for col in df.columns
        if col == "context" or re.fullmatch(r"question\d+", col)
    ]

    df = df.drop(columns=drop_cols, errors="ignore")

    after = len(df.columns)

    df.to_csv(args.out_csv, index=False)

    print(before, after)


if __name__ == "__main__":
    main()
