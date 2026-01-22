#!/usr/bin/env python3

"""
This script merges multiple relative_scores.csv files. It supports two modes:

  • Row-wise merge (when all input CSVs have disjoint contexts).
  • Column-wise merge (when all input CSVs share exactly the same
    (dataset, index_in_dataset) keys), with detailed conflict-resolution rules.

Key behaviors:
  • Remove any column containing "_mean".
  • If contexts differ partially → stop with an error.
  • For identical contexts:
      - Merge all non-key columns.
      - Enforce strict rules for answer* and base_answer* columns.
      - Merge length columns with conflict detection.
      - Drop kvzip0_ metric columns before merging.

Arguments
---------
--inputs
    List of CSV files to merge.

--input_dir
    Directory containing CSV files to merge (all *.csv inside).

--out (required)
    Path to the merged output CSV.

Example
-------
python3 merge_csvs.py \
    --inputs results_3_197/presses_answers_{x}.csv \
    --out results_3_197/presses_answers_combined.csv

python3 merge_csvs.py \
    --inputs results_1_19/relative_scores_final_with_h2o_46to50_higher.csv results_2_139/relative_scores_2only.csv \
    --out results_2_139/relative_scores_1and2.csv

python3 merge_csvs.py \
    --inputs results_1_19/presses_rates_h2o_combined.csv results_2_139/presses_rates_h2o_2only.csv \
    --out results_2_139/presses_rates_h2o_1and2.csv

python3 merge_csvs.py \
    --input_dir models/mistral7b \
    --out models/answers_mistral7b.csv
"""


import argparse
import pandas as pd
import sys
import re
import os
import glob

KEY_COLS = ["dataset", "index_in_dataset"]

def load_df(path):
    df = pd.read_csv(path)
    for col in KEY_COLS:
        if col not in df.columns:
            raise ValueError(f"{path} does not contain required column '{col}'.")
    return df

def main():
    parser = argparse.ArgumentParser(
        description="Merge multiple relative_scores.csv files. "
                    "If contexts are disjoint, rows are concatenated. "
                    "If all files share the same contexts and non-key columns "
                    "are distinct, columns are concatenated on (dataset, index_in_dataset)."
    )
    parser.add_argument(
        "--inputs", nargs="*", default=[],
        help="List of relative_scores.csv files to merge."
    )
    parser.add_argument(
        "--input_dir",
        help="Directory containing CSV files to merge (all *.csv)."
    )
    parser.add_argument(
        "--out", required=True,
        help="Path to output merged CSV."
    )
    args = parser.parse_args()

    # ================================
    # Collect CSV paths from args
    # ================================
    paths = []

    # Explicit file list
    if args.inputs:
        paths.extend(args.inputs)

    # Directory-based discovery
    if args.input_dir:
        if not os.path.isdir(args.input_dir):
            print(f"❌ input_dir is not a directory: {args.input_dir}")
            sys.exit(1)
        dir_csvs = sorted(glob.glob(os.path.join(args.input_dir, "*.csv")))
        if not dir_csvs:
            print(f"❌ No .csv files found in directory: {args.input_dir}")
            sys.exit(1)
        print(f"📁 Detected {len(dir_csvs)} CSV files in {args.input_dir}:")
        for p in dir_csvs:
            print(f"   - {p}")
        paths.extend(dir_csvs)

    if not paths:
        print("❌ You must provide at least one CSV via --inputs or a directory via --input_dir.")
        sys.exit(1)

    dfs = []
    key_sets = []

    # Load all dataframes and collect key sets
    for path in paths:
        df = load_df(path)

        # ===========================================
        # 🆕 Check for duplicated keys inside this CSV
        # ===========================================
        dup_keys = df[df.duplicated(KEY_COLS, keep=False)]

        if not dup_keys.empty:
            # group by keys and inspect rows
            for (ds, idx), group in dup_keys.groupby(KEY_COLS):
                # all rows except KEY columns
                non_key_cols = [c for c in df.columns if c not in KEY_COLS]

                # drop KEY columns for equality check
                uniq_rows = group[non_key_cols].drop_duplicates()

                if len(uniq_rows) == 1:
                    # identical → deduplicate by keeping the first one
                    print(f"⚠️  {path}: duplicated key (dataset={ds}, index_in_dataset={idx}) "
                          f"but rows identical → keeping 1 row.")
                    # drop duplicates, keep first
                    df = df.drop_duplicates(subset=KEY_COLS, keep="first")
                else:
                    # conflict → error
                    print(f"❌ ERROR: {path} contains conflicting duplicate rows for key:\n"
                          f"    dataset={ds}, index_in_dataset={idx}\n")
                    print("Showing conflicting rows:\n", group)
                    sys.exit(1)

        # ===========================================
        # 🔥 Remove all columns containing "_mean"
        # ===========================================
        mean_cols = [c for c in df.columns if "_mean" in c]
        if mean_cols:
            print(f"⚠️  Removing _mean columns from {path}: {mean_cols}")
            df = df.drop(columns=mean_cols)

        dfs.append(df)
        key_sets.append(set(zip(df["dataset"], df["index_in_dataset"])))

    # Determine whether contexts are disjoint or overlapping
    union_all = set().union(*key_sets)
    total_keys = sum(len(s) for s in key_sets)

    # Case 1: Disjoint contexts -> old behavior (row-wise concat)
    if total_keys == len(union_all):
        merged = pd.concat(dfs, ignore_index=True)
        merged.to_csv(args.out, index=False)
        print(f"✅ Merged (row-wise, disjoint contexts) into {args.out}")
        print(f"Total contexts: {len(merged)}")
        return

    # From here on, there is at least some overlap.
    # New feature: check if ALL files have EXACTLY the same contexts,
    # and then do a column-wise merge if columns are compatible.
    first_keys = key_sets[0]
    all_same_contexts = all(s == first_keys for s in key_sets[1:])

    if not all_same_contexts:
        # Partial overlaps: error with details
        print("❌ Context overlap detected, and not all files share the same contexts.")
        print("Cannot safely merge. Overlaps by file pair:")
        for i, (path_i, keys_i) in enumerate(zip(paths, key_sets)):
            for j in range(i + 1, len(paths)):
                inter = keys_i & key_sets[j]
                if inter:
                    print(f"\nOverlap between {paths[i]} and {paths[j]}:")
                    for ds, idx in sorted(inter):
                        print(f"  dataset={ds}, index_in_dataset={idx}")
        sys.exit(1)

    # At this point: all files share the same set of (dataset, index_in_dataset).
    # New length behavior (row-wise resolution after merge):
    # - If all non-null lengths for a row agree -> keep that value.
    # - If they disagree -> set length = -1.
    # - If only one CSV has length -> use that value.
    # - If no CSV has length -> no length column in output.

    # Columns to ignore when checking collisions (length is treated specially later)
    key_and_len = set(KEY_COLS + ["length"])

    # ============================
    # special rule for answer*
    # ============================
    answer_re = re.compile(r"^answer\d+$")

    # Collect answer* columns per df
    answer_cols_per_df = []
    for df in dfs:
        answer_cols_per_df.append({c for c in df.columns if answer_re.match(c)})

    # Indices of dfs that have any answer* columns
    answer_dfs = [i for i, s in enumerate(answer_cols_per_df) if s]

    if len(answer_dfs) > 1:
        # Require that all these dfs have exactly the same set of answer* columns
        ref_i = answer_dfs[0]
        ref_cols = answer_cols_per_df[ref_i]
        for i in answer_dfs[1:]:
            if answer_cols_per_df[i] != ref_cols:
                print("❌ answer* column sets differ between files that contain answer columns.")
                print(f"Reference file: {paths[ref_i]} has columns: {sorted(ref_cols)}")
                print(f"File {paths[i]} has columns: {sorted(answer_cols_per_df[i])}")
                sys.exit(1)

        # Require that the contents of answer* columns are identical row-wise
        ref_cols_sorted = sorted(ref_cols)
        ref_df = dfs[ref_i].set_index(KEY_COLS)
        ref_sub = ref_df[ref_cols_sorted].sort_index()

        for i in answer_dfs[1:]:
            df_i = dfs[i].set_index(KEY_COLS)
            sub_i = df_i[ref_cols_sorted].sort_index()
            if not ref_sub.equals(sub_i):
                print("❌ answer* column contents differ between files that contain answer columns.")
                print(f"Reference file: {paths[ref_i]}")
                print(f"Different file:  {paths[i]}")
                sys.exit(1)

        # They are identical: drop answer* columns from all but the first,
        # so there is no column-name collision later.
        for i in answer_dfs[1:]:
            dfs[i] = dfs[i].drop(columns=list(answer_cols_per_df[i]))

    # ============================
    # base_answer* collision policy
    # ============================
    base_answer_name_re = re.compile(r"^base_answer\d+$")

    # 👉👉 这里加一段：在 column-wise merge 前，统一删掉 kvzip0_ 前缀的列
    for idx in range(len(dfs)):
        df = dfs[idx]
        kvzip_cols = [c for c in df.columns if c.lower().startswith("kvzip0_")]
        if kvzip_cols:
            print(f"⚠️  Removing kvzip0_ columns from {paths[idx]}: {kvzip_cols}")
            dfs[idx] = df.drop(columns=kvzip_cols)
    # 👆👆 只在 column-wise 分支执行，不影响 row-wise concat

    # Check column name uniqueness (excluding dataset/index_in_dataset/length and base_answer*)
    extra_col_sets = []
    for df in dfs:
        extra = {
            c for c in df.columns
            if c not in key_and_len and not base_answer_name_re.match(c)
        }
        extra_col_sets.append(extra)

    common_extra = set.intersection(*extra_col_sets) if len(extra_col_sets) > 1 else set()
    if common_extra:
        print("❌ Column name collision detected across files (excluding dataset/index_in_dataset/length and base_answer*).")
        print("Conflicting columns:", ", ".join(sorted(common_extra)))
        sys.exit(1)

    # Perform column-wise merge on (dataset, index_in_dataset)
    # To implement the length semantics, we:
    #   1) Temporarily rename each file's length column to a unique name.
    #   2) Join all dataframes on KEY_COLS.
    #   3) Resolve a single 'length' column row-wise according to the rules.
    #   4) Drop the temporary per-file length columns.

    dfs_for_merge = []
    length_col_names = []

    for i, df in enumerate(dfs):
        df2 = df.copy()
        # handle length
        if "length" in df2.columns:
            tmp_name = f"__length_{i}"
            df2 = df2.rename(columns={"length": tmp_name})
            length_col_names.append(tmp_name)
        else:
            length_col_names.append(None)

        # rename base_answer* to be unique per file to avoid overlap error
        for c in list(df2.columns):
            if base_answer_name_re.match(c):
                df2 = df2.rename(columns={c: f"{c}__src{i}"})

        df2.set_index(KEY_COLS, inplace=True)
        dfs_for_merge.append(df2)

    base = dfs_for_merge[0]

    for other in dfs_for_merge[1:]:
        base = base.join(other)

    # Resolve final 'length' column
    length_cols = [c for c in length_col_names if c is not None and c in base.columns]

    if length_cols:
        def resolve_length_row(row):
            vals = [v for v in row if pd.notna(v)]
            if not vals:
                return pd.NA
            uniq = set(vals)
            if len(uniq) == 1:
                # All non-null lengths agree -> keep that value
                return vals[0]
            # Conflict -> set to -1
            return -1

        base["length"] = base[length_cols].apply(resolve_length_row, axis=1)
        base = base.drop(columns=length_cols)

    # ========= special merge logic for base_answer{id} =========
    # After renaming, we have e.g. base_answer1__src0, base_answer1__src1, ...
    base_answer_group_re = re.compile(r"^base_answer(\d+)(?:_.+)?$")

    # Group base_answer* columns by question id
    ba_groups = {}
    for col in list(base.columns):
        m = base_answer_group_re.match(col)
        if m:
            qid = m.group(1)  # e.g. "1", "2", ...
            ba_groups.setdefault(qid, []).append(col)

    for qid, cols in ba_groups.items():
        if not cols:
            continue

        def resolve_base_answer_row(row):
            # Only look at the base_answer* variant columns
            vals = []
            for c in cols:
                v = row[c]
                if pd.isna(v):
                    continue
                if isinstance(v, str):
                    if v.strip() == "":
                        continue
                    v_norm = v.strip()
                else:
                    v_norm = v
                vals.append(v_norm)

            if len(vals) == 0:
                # No non-empty values: keep empty string
                return ""

            # 去重后的值集合
            uniq = set(vals)

            if len(uniq) == 1:
                # 所有非空值完全一致 → 保留这个值
                return vals[0]

            # 有多个不同的非空值 → 违反「只允许一个答案」规则
            idx = row.name
            if isinstance(idx, tuple) and len(idx) == 2:
                ds, idx_in_ds = idx
            else:
                ds, idx_in_ds = idx, "<unknown>"

            raise ValueError(
                f"Row (dataset={ds}, index_in_dataset={idx_in_ds}) has conflicting "
                f"non-empty values for base_answer{qid}: {[(c, row[c]) for c in cols]}"
            )


        final_col = f"base_answer{qid}"
        base[final_col] = base[cols].apply(resolve_base_answer_row, axis=1)

        # 如果整列都是空（"" 或 NaN），就删掉这个 base_answer{id} 列
        col_series = base[final_col]
        is_all_empty = col_series.replace("", pd.NA).isna().all()
        if is_all_empty:
            base = base.drop(columns=[final_col])
            # 既然整列都删了，后面也不需要再删 variants，只删 variants 就行
            drop_these = [c for c in cols]
        else:
            # 删掉变体列，保留 canonical 列
            drop_these = [c for c in cols if c != final_col]

        if drop_these:
            base = base.drop(columns=drop_these)

    base.reset_index(inplace=True)
    merged = base

    # ========= 调整列顺序：length 放在 index_in_dataset 后面 =========
    cols = list(merged.columns)
    ordered = []
    for key in KEY_COLS:
        if key in cols:
            ordered.append(key)
    if "length" in cols:
        ordered.append("length")
    rest = [c for c in cols if c not in ordered]
    merged = merged[ordered + rest]

    merged.to_csv(args.out, index=False)
    print(f"✅ Merged (column-wise, identical contexts) into {args.out}")
    print(f"Total contexts: {len(merged)}")
    print(f"Total columns: {len(merged.columns)}")

if __name__ == "__main__":
    main()
