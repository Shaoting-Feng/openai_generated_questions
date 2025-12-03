#!/usr/bin/env python3

"""
This script overwrites the `length` column in csv1 using the
`num_context_tokens` column from csv2, matched by (dataset, index_in_dataset).

Arguments
---------
csv1 (required)
    Base CSV containing a 'length' column.

csv2 (required)
    Source CSV containing 'num_context_tokens'.

-o, --output (default: updated.csv)
    Path to save the updated CSV.

Example
-------
python3 overwrite_length.py \
    results_1_19/relative_scores_final_with_h2o_46to50_higher.csv \
    ../end_to_end/pre_process/tokens_1_19.csv \
    -o results_1_19/relative_scores_final_with_h2o_46to50_higher.csv
"""


import argparse
import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description="Use (dataset, index_in_dataset) to match rows and "
                    "overwrite length in csv1 with num_context_tokens from csv2."
    )
    parser.add_argument("csv1", help="Base CSV: has column 'length'.")
    parser.add_argument("csv2", help="Source CSV: has column 'num_context_tokens'.")
    parser.add_argument(
        "-o", "--output",
        default="updated.csv",
        help="Output CSV path (default: updated.csv)."
    )
    args = parser.parse_args()

    # 读入两个表
    df1 = pd.read_csv(args.csv1)
    df2 = pd.read_csv(args.csv2)

    # 用这两个列当 key（就是你说的前两列）
    key_cols = ["dataset", "index_in_dataset"]

    for k in key_cols:
        if k not in df1.columns:
            raise ValueError(f"{args.csv1} 里缺少列: {k}")
        if k not in df2.columns:
            raise ValueError(f"{args.csv2} 里缺少列: {k}")
    if "num_context_tokens" not in df2.columns:
        raise ValueError(f"{args.csv2} 里没有 num_context_tokens 这一列")
    if "length" not in df1.columns:
        raise ValueError(f"{args.csv1} 里没有 length 这一列")

    # 只保留 csv2 里的 key + num_context_tokens
    df2_small = df2[key_cols + ["num_context_tokens"]].copy()

    # 设 index，方便对齐
    df1_idx = df1.set_index(key_cols)
    df2_idx = df2_small.set_index(key_cols)

    # 找交集的 key
    common_idx = df1_idx.index.intersection(df2_idx.index)

    # 用 num_context_tokens 覆盖 length
    df1_idx.loc[common_idx, "length"] = df2_idx.loc[common_idx, "num_context_tokens"]

    # 写回文件
    df_out = df1_idx.reset_index()
    df_out.to_csv(args.output, index=False)

    print(
        f"完成：在 {len(common_idx)} 行上，用 csv2.num_context_tokens 覆盖了 csv1.length\n"
        f"输出文件: {args.output}"
    )


if __name__ == "__main__":
    main()
