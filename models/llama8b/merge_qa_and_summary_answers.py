#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
This script merges two CSVs by filling missing answer columns:

  • For each <method>_answer51–100 found in csv1, copy
    <method>_answer1–50 from csv2.

  • For base answers: if csv1 contains base_answer51–100,
    copy base_answer1–50 from csv2.

Only rows that exist in both files (matched by columns
dataset + index_in_dataset) are processed.

Arguments
---------
--csv1 (required)
    CSV containing answer51–100.
--csv2 (required)
    CSV containing answer1–50.
--out  (required)
--base-only (optional flag)
    If set, only base_answer columns are processed; all <method_rate>_* are ignored.
"""

import argparse
import re
import sys
import pandas as pd

# 固定主键列
KEY_COLS = ["dataset", "index_in_dataset"]

# 匹配 per-method 列：<method_rate>_answerN
METHOD_ANSWER_RE = re.compile(r"^(?P<meth>.+)_answer(?P<idx>\d+)$")

# 匹配全局 base 列：base_answerN
BASE_ANSWER_RE = re.compile(r"^base_answer(?P<idx>\d+)$")


def parse_method_answer_cols(columns):
    mapping = {}
    for col in columns:
        m = METHOD_ANSWER_RE.match(col)
        if not m:
            continue
        method = m.group("meth")
        idx = int(m.group("idx"))
        mapping.setdefault(method, {})[idx] = col
    return mapping


def parse_base_answer_cols(columns):
    mapping = {}
    for col in columns:
        m = BASE_ANSWER_RE.match(col)
        if not m:
            continue
        idx = int(m.group("idx"))
        mapping[idx] = col
    return mapping


def main():
    parser = argparse.ArgumentParser(
        description=(
            "遍历 csv1 中所有 <method_rate> 和 base_answer，"
            "从 csv2 中补全 answer/base_answer 1-50。"
            "主键固定为 (dataset, index_in_dataset)。"
        )
    )
    parser.add_argument("--csv1", required=True)
    parser.add_argument("--csv2", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--base-only",
        action="store_true",
        help="只处理 base_answer，不处理任何 <method_rate>_*",
    )
    args = parser.parse_args()

    df1 = pd.read_csv(args.csv1)
    df2 = pd.read_csv(args.csv2)

    # 检查主键
    for c in KEY_COLS:
        if c not in df1.columns:
            sys.exit(f"❌ csv1 缺少主键列: {c}")
        if c not in df2.columns:
            sys.exit(f"❌ csv2 缺少主键列: {c}")

    df1_keyed = df1.set_index(KEY_COLS).sort_index()
    df2_keyed = df2.set_index(KEY_COLS).sort_index()

    if not df1_keyed.index.equals(df2_keyed.index):
        sys.exit("❌ csv1 和 csv2 的主键集合不一致，无法对齐")

    out_df = df1_keyed.copy()

    # 解析列
    method_cols_1 = parse_method_answer_cols(df1_keyed.columns)
    base_cols_1 = parse_base_answer_cols(df1_keyed.columns)

    method_cols_2 = parse_method_answer_cols(df2_keyed.columns)
    base_cols_2 = parse_base_answer_cols(df2_keyed.columns)

    # ============================================================
    # 1) 处理 base_answer
    # ============================================================
    if base_cols_1:
        idx_51_100 = [i for i in base_cols_1 if 51 <= i <= 100]
        if idx_51_100:
            missing = [i for i in range(1, 51) if i not in base_cols_2]
            if missing:
                sys.exit(
                    "❌ csv2 缺少 base_answer1-50: "
                    + ", ".join(map(str, missing))
                )

            for i in range(1, 51):
                col_name = f"base_answer{i}"
                if col_name not in out_df.columns:
                    out_df[col_name] = df2_keyed[base_cols_2[i]]

    # ============================================================
    # 2) 若开启 base-only，跳过所有 method 补全
    # ============================================================
    if args.base_only:
        out_df.reset_index().to_csv(args.out, index=False)
        print(f"✅ 已只处理 base_answer，输出: {args.out}")
        return

    # ============================================================
    # 3) 正常处理各 method（但跳过 h2o）
    # ============================================================
    if not method_cols_1:
        sys.exit("❌ csv1 中未找到 <method_rate>_answerN 列")

    for method, idx_to_col1 in sorted(method_cols_1.items()):
        # skip h2o
        if "h2o" in method.lower():
            continue

        idx_51_100 = [i for i in idx_to_col1 if 51 <= i <= 100]
        if not idx_51_100:
            continue

        idx_to_col2 = method_cols_2.get(method, {})
        missing = [i for i in range(1, 51) if i not in idx_to_col2]
        if missing:
            sys.exit(
                f"❌ csv2 中 {method}_answer1-50 缺少: "
                + ", ".join(map(str, missing))
            )

        for i in range(1, 51):
            col_name = f"{method}_answer{i}"
            source_col = idx_to_col2[i]
            if col_name not in out_df.columns:
                out_df[col_name] = df2_keyed[source_col]

    out_df.reset_index().to_csv(args.out, index=False)
    print(f"✅ 已写出合并后的 CSV: {args.out}")


if __name__ == "__main__":
    main()
