#!/usr/bin/env python3
"""Measure gpt-oss-20b prefill TTFT on vLLM at several context lengths and
fit a linear model TTFT(N) = A * N + B.

Builds the long-context prompt from real AA-LCR documents (so the prompt is
realistic content, not random tokens — vLLM's prefix caching is disabled to
avoid hits across trials).

Output: prints A, B, and updates speed_profile_gptoss20b.csv (None row) if
--update-csv is passed.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

# Lazy import so a missing vllm doesn't break --help
def _vllm():
    from vllm import LLM, SamplingParams
    return LLM, SamplingParams


HERE = Path(__file__).resolve().parent
# Reuse the sibling math_0414/ experiment's lcr/ corpus (no duplication).
LCR_ROOT = HERE.parent / "math_0414" / "lcr"


def build_prompt_to_target_tokens(tokenizer, target_tokens: int) -> str:
    """Concatenate AA-LCR documents until we hit target_tokens (over-shoot,
    then truncate exactly via tokenizer)."""
    chunks: list[str] = []
    total_chars = 0
    # Greedy walk; AA-LCR has plenty of content.
    for cat_dir in sorted(LCR_ROOT.iterdir()):
        if not cat_dir.is_dir():
            continue
        for set_dir in sorted(cat_dir.iterdir()):
            if not set_dir.is_dir():
                continue
            for fp in sorted(set_dir.iterdir()):
                if fp.suffix == ".txt":
                    text = fp.read_text(encoding="utf-8", errors="ignore")
                    chunks.append(text)
                    total_chars += len(text)
                    # ~4 chars/token rough heuristic; over-shoot
                    if total_chars > target_tokens * 6:
                        break
            if total_chars > target_tokens * 6:
                break
        if total_chars > target_tokens * 6:
            break
    full = "\n\n".join(chunks) + "\n\nQuestion: Summarize."
    ids = tokenizer.encode(full)
    if len(ids) < target_tokens:
        # pad by repeating the last document (rare with the AA-LCR corpus)
        pad = tokenizer.decode(ids[-2000:])
        while len(ids) < target_tokens:
            full += "\n" + pad
            ids = tokenizer.encode(full)
    ids = ids[:target_tokens]
    return tokenizer.decode(ids), len(ids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    ap.add_argument("--lengths", default="8000,16000,32000,64000,96000",
                    help="comma-separated target token counts")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--update-csv", action="store_true",
                    help="Write fitted A,B back to speed_profile_gptoss20b.csv")
    args = ap.parse_args()

    LLM, SamplingParams = _vllm()
    print(f"loading {args.model} on vLLM...")
    t0 = time.time()
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        # disable prefix caching so each trial pays full prefill
        enable_prefix_caching=False,
        # large enough max_model_len for our longest target
        max_model_len=131072,
        gpu_memory_utilization=0.85,
    )
    print(f"  loaded in {time.time()-t0:.1f}s")
    tokenizer = llm.get_tokenizer()

    targets = [int(x) for x in args.lengths.split(",")]
    sp = SamplingParams(max_tokens=1, temperature=0.0)

    rows = []
    # one warmup at the smallest target so kernel jit / caches are hot
    warmup_prompt, _ = build_prompt_to_target_tokens(tokenizer, targets[0])
    print("warmup...")
    llm.generate([warmup_prompt], sp)

    for n in targets:
        prompt, actual = build_prompt_to_target_tokens(tokenizer, n)
        print(f"target={n} actual_tokens={actual}")
        ttfts = []
        for t in range(args.trials):
            t0 = time.time()
            llm.generate([prompt], sp)
            dt = time.time() - t0
            ttfts.append(dt)
            print(f"  trial {t+1}: {dt:.4f} s")
        rows.append({"tokens": actual, "ttft_mean": float(np.mean(ttfts)),
                     "ttft_min": float(np.min(ttfts)), "ttft_max": float(np.max(ttfts))})

    # Fit linear: y = A x + B (use trial means)
    xs = np.array([r["tokens"] for r in rows], dtype=float)
    ys = np.array([r["ttft_mean"] for r in rows], dtype=float)
    A, B = np.polyfit(xs, ys, deg=1)
    print()
    print("=== fit ===")
    for r in rows:
        print(f"  tokens={r['tokens']:>7d} ttft_mean={r['ttft_mean']:.4f}s "
              f"min={r['ttft_min']:.4f} max={r['ttft_max']:.4f}")
    print(f"  TTFT(N) = {A:.6e} * N + {B:.6e}")

    if args.update_csv:
        csv_path = HERE / "outputs" / "speed_profile_gptoss20b.csv"
        with csv_path.open() as f:
            existing = list(csv.DictReader(f))
        # Update / insert the None row
        found = False
        for row in existing:
            if row.get("device", "").strip() in ("", "None"):
                row["A"] = f"{A:.4E}"
                row["B"] = f"{B:.4E}"
                found = True
                break
        if not found:
            existing.insert(0, {"device": "None", "A": f"{A:.4E}", "B": f"{B:.4E}"})
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["device", "A", "B"])
            w.writeheader()
            for row in existing:
                w.writerow(row)
        print(f"  wrote prefill (None) row to {csv_path}")


if __name__ == "__main__":
    main()
