#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import numpy as np

# 修改为你的 BASE 路径
BASE_DIR = "/home/tensormesh/shaotingf/cacheserve/openai_generated_questions/access_tokens_chunk_base"
TAGS = ["r0p8", "r0p96", "r0p98"]   # 当前要检查的 tag


def parse_filename(fname: str):
    """
    支持 dataset 中包含多个 '_'。
    文件名格式:
        {dataset}_{idx}_q{q}_tokens.npy
    返回: (dataset, idx, q_id)
    """
    if not fname.endswith(".npy"):
        return None

    core = fname[:-4]  # 去掉 .npy
    parts = core.split("_")

    if len(parts) < 4:
        return None

    # 最后一部分必须是 tokens
    if parts[-1] != "tokens":
        return None

    # 倒数第二部分必须是 qXX
    q_part = parts[-2]
    if not (q_part.startswith("q") and q_part[1:].isdigit()):
        return None
    q_id = int(q_part[1:])

    # 倒数第三部分必须是 idx 数字
    idx_part = parts[-3]
    if not idx_part.isdigit():
        return None
    idx = int(idx_part)

    # 剩下的全是 dataset
    dataset = "_".join(parts[:-3])

    return dataset, idx, q_id


def compute_compression_rate(arr: np.ndarray) -> float:
    """
    根据 access 数组计算该 query 的 compression rate。

    约定：
      - 如果 arr.dtype == bool，则:
          sum_tokens = arr.size
          accessed_tokens = arr.sum()
      - 否则（比如存的是 chunk 下标列表）:
          accessed_tokens = arr.size
          sum_tokens = arr.max() + 1   # 假设从 0 开始连续编号
    """
    arr = np.asarray(arr)

    if arr.size == 0:
        # 空的就直接返回 0 压缩率（或者你想跳过也行）
        return 0.0

    if arr.dtype == bool:
        sum_tokens = arr.size
        accessed_tokens = int(arr.sum())
    else:
        accessed_tokens = arr.size
        sum_tokens = int(arr.max()) + 1

    if sum_tokens == 0:
        return 0.0

    compression_rate = 1.0 - (accessed_tokens / sum_tokens)
    return compression_rate


def main():
    for tag in TAGS:
        tag_dir = os.path.join(BASE_DIR, tag)
        if not os.path.isdir(tag_dir):
            print(f"[skip] directory not found: {tag_dir}")
            continue

        print(f"===== TAG = {tag} =====")

        total_rate = 0.0
        num_queries = 0

        for fname in sorted(os.listdir(tag_dir)):
            parsed = parse_filename(fname)
            if parsed is None:
                continue

            dataset, idx, q_id = parsed
            path = os.path.join(tag_dir, fname)
            arr = np.load(path)

            # 单个 query 的 compression rate
            cr = compute_compression_rate(arr)
            total_rate += cr
            num_queries += 1

        if num_queries > 0:
            avg_rate = total_rate / num_queries
            print(
                f"[TAG {tag}] queries = {num_queries}, "
                f"average compression rate = {avg_rate:.4f}"
            )
        else:
            print(f"[TAG {tag}] no valid queries found.")


if __name__ == "__main__":
    main()
