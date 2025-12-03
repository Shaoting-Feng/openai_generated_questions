#!/usr/bin/env python3
import pandas as pd
import glob

paths = sorted(glob.glob("models/qwen14b/*.csv"))

key_sets = {}
for p in paths:
    df = pd.read_csv(p, usecols=["dataset", "index_in_dataset"])
    keys = set(zip(df["dataset"], df["index_in_dataset"]))
    key_sets[p] = keys
    print(f"{p}: {len(keys)} keys")

print("\n==== Compare each file to the first one ====")
ref_path = paths[0]
ref_keys = key_sets[ref_path]
print(f"Reference file: {ref_path}, {len(ref_keys)} keys\n")

for p in paths[1:]:
    ks = key_sets[p]
    missing = ref_keys - ks   # ref 有但当前文件没有
    extra   = ks - ref_keys   # 当前文件有但 ref 没有
    if not missing and not extra:
        print(f"[OK]   {p} has exactly the same keys as reference.")
    else:
        print(f"[DIFF] {p}")
        if missing:
            print(f"  - missing vs ref (show up to 10): {list(sorted(missing))[:10]}")
        if extra:
            print(f"  - extra vs ref (show up to 10):   {list(sorted(extra))[:10]}")
