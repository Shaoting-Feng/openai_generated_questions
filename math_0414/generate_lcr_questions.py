#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate math and regular Q&As for each document in the lcr/ directory.

For each .txt file:
  - Generate 10 math questions (requiring numerical reasoning) → question1..question10
  - Generate 10 regular questions (comprehension)              → question11..question20

Output CSV columns: dataset, index_in_dataset, context, length, question1..question20

Usage:
  export OPENAI_API_KEY=sk-...
  python generate_lcr_questions.py \
      --dir ./lcr \
      --out lcr_questions.csv \
      --model gpt-5 \
      --rows 230 --start-row 0 --resume
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import pandas as pd

try:
    from openai import OpenAI
except Exception:
    print(
        "Please install the official OpenAI Python client:\n  pip install --upgrade openai",
        file=sys.stderr,
    )
    raise

DEFAULT_MODEL = "gpt-5"
NUM_MATH_QUESTIONS = 10
NUM_REGULAR_QUESTIONS = 10
TOTAL_QUESTIONS = NUM_MATH_QUESTIONS + NUM_REGULAR_QUESTIONS

MATH_SYSTEM_PROMPT = """\
You are an expert dataset enricher. Given a passage, generate exactly {num_q} math-oriented questions.

Rules:
- Use ONLY the provided text as evidence. Do not add external facts.
- Each question MUST require numerical reasoning, calculation, or quantitative comparison \
using numbers found in the passage (e.g., percentages, differences, ratios, growth rates, sums, \
unit conversions, comparisons of figures).
- Include the step-by-step calculation and final answer as part of the question's value, \
formatted as: "Q: <question> A: <answer with calculation>"
- If the passage has very few numbers, create questions about any quantitative or \
chronological details available (dates, counts, ordering, durations).
- Avoid duplicate or near-duplicate questions.
- Return **valid JSON only** with keys {key_list}.
"""

REGULAR_SYSTEM_PROMPT = """\
You are an expert dataset enricher. Given a passage, generate exactly {num_q} diverse comprehension questions.

Rules:
- Use ONLY the provided text as evidence. Do not add external facts.
- Questions should vary (who/what/when/where/why/how, definitions, entities, events, causal, comparisons, quotes).
- Include the answer as part of the question's value, formatted as: "Q: <question> A: <answer>"
- Your questions must be specifically about the content in the provided passage. \
The answers to these questions should be findable in this passage.
- Avoid duplicate or near-duplicate questions.
- Return **valid JSON only** with keys {key_list}.
"""

USER_PROMPT_TEMPLATE = """\
Given the following passage, generate {num_q} {q_type} questions about it.

[METADATA]
dataset: {dataset}
index_in_dataset: {index}
original_length: {length}

[PASSAGE]
{passage}

Return ONLY the JSON object.
"""


def safe_str(x: Any) -> str:
    if x is None:
        return ""
    s = str(x)
    return "" if s == "nan" else s


def call_openai_chat(
    client: OpenAI,
    model: str,
    system: str,
    user: str,
    expected_keys: list,
    retries: int = 5,
) -> Dict[str, Any]:
    last_exc = None
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            text = (resp.choices[0].message.content or "").strip()
            s, e = text.find("{"), text.rfind("}")
            if s != -1 and e != -1:
                text = text[s : e + 1]
            data = json.loads(text)

            for k in expected_keys:
                if k not in data:
                    data[k] = ""
            return data

        except Exception as e:
            last_exc = e
            time.sleep(1.5**attempt)

    raise RuntimeError(f"OpenAI call failed after {retries} retries: {last_exc}")


def collect_documents(dir_path: str) -> List[Dict[str, str]]:
    """Walk the directory and collect all .txt files as documents."""
    docs = []
    base = Path(dir_path)
    for txt_path in sorted(base.rglob("*.txt")):
        rel = txt_path.relative_to(base)
        # dataset = parent directory path (e.g. "Company_Documents/co_dc_2Q23")
        dataset = str(rel.parent)
        # index_in_dataset = filename without extension
        index_in_dataset = txt_path.stem
        context = txt_path.read_text(encoding="utf-8", errors="replace")
        docs.append({
            "dataset": dataset,
            "index_in_dataset": index_in_dataset,
            "context": context,
            "length": len(context),
        })
    return docs


def _print_progress(done: int, total: int, width: int = 30):
    pct = 0 if total == 0 else done / total
    fill = int(width * pct)
    bar = "#" * fill + "-" * (width - fill)
    print(f"\r[{bar}] {done}/{total} ({pct:.0%})", end="", flush=True)


def _load_processed_keys(out_path: str) -> Set[Tuple[str, str]]:
    if not os.path.exists(out_path):
        return set()
    try:
        out_df = pd.read_csv(out_path, usecols=["dataset", "index_in_dataset"])
    except Exception as e:
        print(
            f"WARNING: Failed to read existing output file for resume ({e}), "
            "treating as no previous progress.",
            file=sys.stderr,
        )
        return set()
    keys: Set[Tuple[str, str]] = set()
    for _, r in out_df.iterrows():
        keys.add((safe_str(r["dataset"]), safe_str(r["index_in_dataset"])))
    return keys


def main():
    ap = argparse.ArgumentParser(
        description="Generate math and regular Q&As for documents in a directory."
    )
    ap.add_argument("--dir", required=True, help="Directory containing .txt files (e.g. ./lcr)")
    ap.add_argument("--out", required=True, help="Output CSV path")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--rows", type=int, default=None)
    ap.add_argument("--start-row", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY is not set.", file=sys.stderr)
        sys.exit(2)

    # Collect all documents
    docs = collect_documents(args.dir)
    print(f"Found {len(docs)} documents in {args.dir}", file=sys.stderr)

    if not docs:
        print("No .txt files found. Exiting.", file=sys.stderr)
        sys.exit(1)

    client = OpenAI()

    # Build output columns
    out_cols = ["dataset", "index_in_dataset", "context", "length"]
    for i in range(1, TOTAL_QUESTIONS + 1):
        out_cols.append(f"question{i}")

    n_docs = len(docs)
    start = max(0, min(args.start_row, n_docs))
    remaining = n_docs - start
    to_process = remaining if args.rows is None else min(args.rows, remaining)

    # Resume logic
    processed_keys: Set[Tuple[str, str]] = set()
    if args.resume:
        processed_keys = _load_processed_keys(args.out)
        if processed_keys:
            print(f"[resume] Loaded {len(processed_keys)} processed keys.", file=sys.stderr)

    out_exists = os.path.exists(args.out)
    if args.resume:
        write_header = not out_exists
    else:
        write_header = not (start > 0 and out_exists)

    if write_header:
        pd.DataFrame(columns=out_cols).to_csv(args.out, index=False, encoding="utf-8")

    # Math question keys: question1..question10
    math_keys = [f"question{i}" for i in range(1, NUM_MATH_QUESTIONS + 1)]
    math_key_list = ", ".join(math_keys)
    math_system = MATH_SYSTEM_PROMPT.format(
        num_q=NUM_MATH_QUESTIONS, key_list=math_key_list
    )

    # Regular question keys: question11..question20
    regular_keys = [f"question{i}" for i in range(NUM_MATH_QUESTIONS + 1, TOTAL_QUESTIONS + 1)]
    regular_key_list = ", ".join(regular_keys)
    regular_system = REGULAR_SYSTEM_PROMPT.format(
        num_q=NUM_REGULAR_QUESTIONS, key_list=regular_key_list
    )

    done = 0
    _print_progress(done, to_process)

    for i in range(start, start + to_process):
        doc = docs[i]
        ds = doc["dataset"]
        idx = doc["index_in_dataset"]
        key = (ds, idx)

        if args.resume and key in processed_keys:
            done += 1
            _print_progress(done, to_process)
            continue

        context = doc["context"]
        length = doc["length"]

        out_row = {
            "dataset": ds,
            "index_in_dataset": idx,
            "context": context,
            "length": length,
        }
        for k in math_keys + regular_keys:
            out_row[k] = ""

        # --- Math questions: question1..question10 ---
        user_prompt_math = USER_PROMPT_TEMPLATE.format(
            num_q=NUM_MATH_QUESTIONS,
            q_type="math-oriented (requiring numerical reasoning or calculation)",
            dataset=ds,
            index=idx,
            length=length,
            passage=context,
        )

        try:
            data_math = call_openai_chat(
                client, args.model, math_system, user_prompt_math, math_keys
            )
            for k in math_keys:
                out_row[k] = data_math.get(k, "")
        except Exception as e:
            print(f"\n[Doc {i}] Math API error: {e}", file=sys.stderr)

        # --- Regular questions: question11..question20 ---
        user_prompt_regular = USER_PROMPT_TEMPLATE.format(
            num_q=NUM_REGULAR_QUESTIONS,
            q_type="comprehension",
            dataset=ds,
            index=idx,
            length=length,
            passage=context,
        )

        try:
            data_regular = call_openai_chat(
                client, args.model, regular_system, user_prompt_regular, regular_keys
            )
            for k in regular_keys:
                out_row[k] = data_regular.get(k, "")
        except Exception as e:
            print(f"\n[Doc {i}] Regular API error: {e}", file=sys.stderr)

        pd.DataFrame([out_row], columns=out_cols).to_csv(
            args.out, mode="a", header=False, index=False, encoding="utf-8"
        )

        done += 1
        _print_progress(done, to_process)

    print()
    print(f"Wrote enriched CSV to: {args.out}")


if __name__ == "__main__":
    main()
