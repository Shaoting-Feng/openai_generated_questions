"""
Measure how many tokens Qwen3-32B spends on the <think>...</think> trace
vs the actual answer, on a representative sample of contexts/questions from
cleaned_combined.csv.

Loads the model on whatever CUDA device the script sees (set
CUDA_VISIBLE_DEVICES before launching).
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd

# Ensure we can import pipeline_thinking (registers the HF task) and reach kvpress.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# We do NOT want strip_think to run for this measurement — bypass the registered
# thinking pipeline and use the base kvpress pipeline directly, with our own
# enable_thinking patch on apply_chat_template.
from transformers import AutoTokenizer, pipeline

MODEL_ID = "Qwen/Qwen3-32B"
INPUT_CSV = "/home/shaoting/openai_generated_questions/models/cleaned_combined.csv"
MAX_NEW_TOKENS = 2048
SAMPLES_PER_DATASET = 2          # contexts to sample per dataset
QUESTIONS_PER_CONTEXT = 3        # how many questions to probe per context
DATASETS = ["triviaqa", "2wikimqa", "multi_news", "qmsum", "narrativeqa", "qasper", "multifieldqa_en", "samsum"]

OUT_JSONL = HERE / "logs" / "thinking_length_probe.jsonl"
OUT_JSONL.parent.mkdir(exist_ok=True)


def main():
    # Load tokenizer first so we can split-and-count without re-decoding.
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    end_think = tok.encode("</think>", add_special_tokens=False)
    print(f"</think> token ids: {end_think}", flush=True)

    # Build a base text-generation pipeline (NOT kv-press) — simpler & faster
    # for this measurement; we just want raw generation lengths.
    print(f"loading {MODEL_ID} on cuda:0 of CUDA_VISIBLE_DEVICES ...", flush=True)
    gen = pipeline(
        "text-generation",
        model=MODEL_ID,
        tokenizer=tok,
        torch_dtype="bfloat16",
        device=0,
    )
    print("model loaded", flush=True)

    # Sample some rows.
    df = pd.read_csv(INPUT_CSV)
    rng_rows = []
    for ds in DATASETS:
        sub = df[df["dataset"] == ds].head(SAMPLES_PER_DATASET)
        rng_rows.append(sub)
    df_sample = pd.concat(rng_rows).reset_index(drop=True)
    print(f"will probe {len(df_sample)} contexts x {QUESTIONS_PER_CONTEXT} questions = {len(df_sample)*QUESTIONS_PER_CONTEXT} samples", flush=True)

    results = []
    out_f = open(OUT_JSONL, "w")
    t0 = time.time()
    for ridx, row in df_sample.iterrows():
        ctx = str(row["context"])
        ds = row["dataset"]
        idx = row["index_in_dataset"]
        for q_id in range(1, QUESTIONS_PER_CONTEXT + 1):
            qcol = f"question{q_id}"
            if qcol not in row.index:
                continue
            q = row.get(qcol)
            if pd.isna(q) or not str(q).strip():
                continue

            # Build chat-templated prompt with thinking enabled.
            user_text = (
                "You are a precise assistant. Use only the provided context to answer the question.\n"
                "Output only the answer itself — no notes, explanations, or repeated words.\n"
                "If the context does not include the answer, respond exactly with 'UNKNOWN'.\n\n"
                f"Context:\n{ctx}\n\n"
                f"Question: {str(q).strip()}\n\nAnswer:"
            )
            prompt = tok.apply_chat_template(
                [{"role": "user", "content": user_text}],
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=True,
            )
            t_start = time.time()
            out = gen(
                prompt,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                temperature=1.0,
                return_full_text=False,
            )
            t_gen = time.time() - t_start
            generated = out[0]["generated_text"]

            # Tokenize generated to count.
            gen_ids = tok.encode(generated, add_special_tokens=False)
            total_tokens = len(gen_ids)

            # Find </think> in generated text. Some Qwen3 templates emit
            # the closing tag as a single token, others split. Use string match.
            m = re.search(r"</think>", generated)
            if m is None:
                think_tokens = total_tokens  # whole thing is thinking (truncated)
                answer_tokens = 0
                closed = False
            else:
                # Count tokens up through end of </think> using the substring.
                think_text = generated[: m.end()]
                answer_text = generated[m.end():].lstrip()
                think_tokens = len(tok.encode(think_text, add_special_tokens=False))
                answer_tokens = len(tok.encode(answer_text, add_special_tokens=False))
                closed = True

            row_result = {
                "dataset": ds,
                "idx": int(idx),
                "q_id": q_id,
                "question": str(q)[:120],
                "ctx_chars": len(ctx),
                "total_tokens": total_tokens,
                "think_tokens": think_tokens,
                "answer_tokens": answer_tokens,
                "closed_think": closed,
                "gen_seconds": round(t_gen, 1),
                "answer_preview": str(generated[m.end():] if m else generated)[:160],
            }
            results.append(row_result)
            out_f.write(json.dumps(row_result) + "\n")
            out_f.flush()
            print(
                f"[{int(time.time()-t0):4d}s] {ds:>16s} idx={idx} q={q_id:2d}  "
                f"think={think_tokens:4d}  answer={answer_tokens:4d}  closed={closed}  gen={t_gen:.1f}s",
                flush=True,
            )

    out_f.close()

    # Summary
    if not results:
        print("no results")
        return
    df_r = pd.DataFrame(results)
    print()
    print("=== summary ===")
    for col in ["think_tokens", "answer_tokens", "total_tokens"]:
        s = df_r[col]
        print(f"{col:>15s}  min={s.min():4d} p25={int(s.quantile(.25)):4d} p50={int(s.median()):4d} p75={int(s.quantile(.75)):4d} p95={int(s.quantile(.95)):4d} max={s.max():4d}  mean={s.mean():.1f}")
    closed_rate = df_r["closed_think"].mean()
    print(f"closed_think_rate (</think> emitted within {MAX_NEW_TOKENS}): {closed_rate*100:.0f}%")
    print(f"\nper-dataset means:")
    print(df_r.groupby("dataset")[["think_tokens", "answer_tokens", "total_tokens"]].mean().round(1))


if __name__ == "__main__":
    main()
