"""
Time decomposition for the kvpress thinking pipeline:
  - model load
  - pipeline preprocess (chat template + tokenize)
  - prefill (with the press wrapping the model)
  - per-question decode (the hot loop)

Measures on ONE context with 100 questions on whatever GPU is visible.
Uses kvzip0 (no compression cost) as the best-case baseline.
"""

from __future__ import annotations

import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pipeline_thinking  # registers the thinking task
from kvpress import KVzipPress
from transformers import pipeline

INPUT_CSV = "/home/shaoting/openai_generated_questions/models/cleaned_combined.csv"
MODEL_ID = "Qwen/Qwen3-32B"
ROW_INDEX = 21          # 0-based; pick something representative — multi_news/40
N_QUESTIONS = 100
MAX_NEW = 1024


def t():
    return time.time()


def main():
    df = pd.read_csv(INPUT_CSV)
    row = df.iloc[ROW_INDEX]
    ctx = str(row["context"])
    qs = []
    for i in range(1, N_QUESTIONS + 1):
        v = row.get(f"question{i}")
        if pd.notna(v) and str(v).strip():
            qs.append(str(v).strip())
    print(f"context: {row['dataset']}/{row['index_in_dataset']}, len_chars={len(ctx)}, n_questions={len(qs)}", flush=True)

    t0 = t()
    pipe = pipeline(
        "kv-press-thinking-text-generation",
        model=MODEL_ID,
        torch_dtype="bfloat16",
        device=0,
    )
    t1 = t()
    print(f"[load model] {t1-t0:6.1f} s", flush=True)

    # Build context prompt the same way the runner does
    sys_prompt = (
        "You are a precise assistant. Use only the provided context to answer the question.\n"
        "Output only the answer itself — no notes, explanations, or repeated words.\n"
        "If the context does not include the answer, respond exactly with 'UNKNOWN'.\n\n"
        f"Context:\n{ctx}\n\n"
    )

    # Time just the preprocess (chat template + tokenize for context + each question)
    t2_start = t()
    inputs = pipe.preprocess(
        sys_prompt,
        questions=[q + "\n\nAnswer:" for q in qs],
        answer_prefix="",
        max_context_length=int(1e9),
    )
    t2_end = t()
    ctx_tokens = inputs["context_ids"].shape[1]
    print(f"[preprocess] {t2_end-t2_start:6.2f} s   (context tokens: {ctx_tokens})", flush=True)

    # Time prefill (run model.model with the press)
    press = KVzipPress(compression_ratio=0.0)
    cache = None  # let pipeline create one
    t3_start = t()
    forward_kwargs = {"press": press, "max_new_tokens": MAX_NEW, "cache": cache}
    out = pipe._forward(inputs, **forward_kwargs)
    t3_end = t()
    print(f"[full _forward (prefill + 100 q decode)] {t3_end-t3_start:6.1f} s   ({(t3_end-t3_start)/len(qs):.2f} s / question)", flush=True)

    # Now time JUST one question's decode in isolation (no compression in cache),
    # to isolate decode cost from the per-row prefill amortization.
    # Re-run the pipeline preprocess for a single question to time that path.
    one_q_in = pipe.preprocess(
        sys_prompt,
        questions=[qs[0] + "\n\nAnswer:"],
        answer_prefix="",
        max_context_length=int(1e9),
    )
    t4_start = t()
    pipe._forward(one_q_in, press=press, max_new_tokens=MAX_NEW, cache=None)
    t4_end = t()
    print(f"[single-question forward (incl prefill)] {t4_end-t4_start:6.2f} s", flush=True)

    # Print sample answers + their token counts
    print("\nfirst 3 answers (post strip):")
    answers = out if isinstance(out, list) else out.get("answers", [])
    for i, a in enumerate(answers[:3]):
        print(f"  q{i+1}: {a!r}")

    # Memory snapshot
    print(f"\nGPU 0 max memory used: {torch.cuda.max_memory_allocated()/1e9:.1f} GB")


if __name__ == "__main__":
    main()
