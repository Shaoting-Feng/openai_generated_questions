#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate 10 context-dependent math questions for each document in the lcr/ directory.

v2: Questions must NOT embed the numbers from the context into the question itself.
    The model must read the context to find the numbers needed to answer.

For each .txt file:
  - Generate 10 math questions that require retrieving numbers FROM the context
  - Questions reference what to compute but do NOT give away the values
  - Each question comes with a ground-truth answer (with calculation)

Output CSV columns: dataset, index_in_dataset, context, length,
                    question1, answer1, final_answer1, ..., question10, answer10, final_answer10

Usage:
  export OPENAI_API_KEY=sk-...
  python generate_lcr_questions_v2.py \
      --dir ./lcr \
      --out lcr_questions_v2.csv \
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
NUM_QUESTIONS = 10

SYSTEM_PROMPT = """\
You are an expert benchmark creator for evaluating long-context retrieval in language models.

Your task: given a passage, generate exactly {num_q} math reasoning questions that \
**force the reader to retrieve specific numbers from the passage** in order to answer.

CRITICAL RULES:
1. The question text must **NEVER contain the numerical values** needed to solve it. \
The question should describe WHAT to compute and WHERE to find the data (e.g., \
"What was the year-over-year revenue growth in Q3?"), but the actual numbers \
(e.g., "$245.9 million", "$200.1 million") must NOT appear in the question.
2. Each question MUST require at least one arithmetic step (e.g., difference, ratio, \
percentage change, sum, average, unit conversion, margin calculation).
3. All numbers used in the answer MUST come from the passage. Do not invent figures.
4. Reference the data precisely enough that there is exactly one correct interpretation \
(e.g., specify the quarter, year, metric name, entity, or table).
5. Vary the math operations across questions: mix percentages, differences, ratios, \
growth rates, sums, averages, margins, and multi-step calculations.
6. Avoid duplicate or near-duplicate questions.
7. You MUST always generate exactly {num_q} questions. If the passage has very few numbers, \
use whatever quantitative or chronological details are available (dates, counts, durations, \
orderings, word/sentence counts, etc.) to fill all {num_q} slots.

For each question i, return three fields:
- "question{{i}}": The question text only. No "Q:" prefix, no answer, no numbers from the passage.
- "answer{{i}}": The step-by-step reasoning and calculation, citing the specific numbers \
retrieved from the passage.
- "final_answer{{i}}": The final numerical answer only (e.g., "22.9%", "$37.7 million", "3.5x", "14 days").

Return **valid JSON only** with keys: {all_key_list}.

EXAMPLE (do NOT copy — just shows the format):
  "question1": "What was the year-over-year percentage increase in total revenue for Q3 FY2024?",
  "answer1": "Q3 FY2024 revenue = $245.9M (from passage). Q3 FY2023 revenue = $200.1M (from passage). Growth = (245.9 - 200.1) / 200.1 × 100 ≈ 22.9%.",
  "final_answer1": "22.9%"

BAD EXAMPLE (numbers leaked into the question — DO NOT do this):
  "question1": "Given Q3 revenue of $245.9M and prior-year revenue of $200.1M, what was the growth rate?"
"""

USER_PROMPT_TEMPLATE = """\
Generate {num_q} context-dependent math reasoning questions for the passage below.

Remember: the question text must NOT contain any of the numbers from the passage. \
The reader must look up the numbers in the passage to answer.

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
        dataset = str(rel.parent)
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
        description="Generate context-dependent math Q&As for documents (v2)."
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

    docs = collect_documents(args.dir)
    print(f"Found {len(docs)} documents in {args.dir}", file=sys.stderr)

    if not docs:
        print("No .txt files found. Exiting.", file=sys.stderr)
        sys.exit(1)

    client = OpenAI()

    # Build column names: question1, answer1, final_answer1, question2, answer2, ...
    qa_cols = []
    all_keys = []
    for i in range(1, NUM_QUESTIONS + 1):
        qa_cols.extend([f"question{i}", f"answer{i}", f"final_answer{i}"])
        all_keys.extend([f"question{i}", f"answer{i}", f"final_answer{i}"])

    out_cols = ["dataset", "index_in_dataset", "context", "length"] + qa_cols

    # Build system prompt
    all_key_list = ", ".join(all_keys)
    system = SYSTEM_PROMPT.format(
        num_q=NUM_QUESTIONS, all_key_list=all_key_list
    )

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
        for k in all_keys:
            out_row[k] = ""

        user_prompt = USER_PROMPT_TEMPLATE.format(
            num_q=NUM_QUESTIONS,
            dataset=ds,
            index=idx,
            length=length,
            passage=context,
        )

        try:
            data = call_openai_chat(
                client, args.model, system, user_prompt, all_keys
            )
            for k in all_keys:
                out_row[k] = data.get(k, "")
        except Exception as e:
            print(f"\n[Doc {i}] API error: {e}", file=sys.stderr)

        pd.DataFrame([out_row], columns=out_cols).to_csv(
            args.out, mode="a", header=False, index=False, encoding="utf-8"
        )

        done += 1
        _print_progress(done, to_process)

    print()
    print(f"Wrote enriched CSV to: {args.out}")


if __name__ == "__main__":
    main()
