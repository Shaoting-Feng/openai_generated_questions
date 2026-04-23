#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate questions targeting different halves of a context.

For each row in the input CSV:
  - Split the context into first half and second half (by character count)
  - Generate 20 questions about the FIRST half  → question1..question20
  - Generate 20 questions about the SECOND half → question21..question40

Input CSV must include: dataset, index_in_dataset, context, length

Usage:
  export OPENAI_API_KEY=sk-...
  python generate_half_questions.py \
      --in ../path/to/input.csv \
      --out output_with_half_questions.csv \
      --model gpt-4.1-mini \
      --rows 100 --start-row 0 --resume

Example:
    python3 generate_half_questions.py \
        --in /home/shaoting/openai_generated_questions/models/cleaned_combined.csv \
        --out output_with_half_questions.csv \
        --model gpt-5
"""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, Set, Tuple

import pandas as pd

try:
    from openai import OpenAI
except Exception:
    print(
        "Please install the official OpenAI Python client:\n  pip install --upgrade openai",
        file=sys.stderr,
    )
    raise

DEFAULT_MODEL = "gpt-4.1-mini"
NUM_QUESTIONS_PER_HALF = 20

SYSTEM_PROMPT_TEMPLATE = """\
You are an expert dataset enricher. Given a passage and its metadata, generate exactly {num_q} diverse questions.

Rules:
- Use ONLY the provided text (the passage below) as evidence. Do not add external facts.
- Questions should vary (who/what/when/where/why/how, definitions, entities, events, causal, comparisons, numbers, chronology, quotes).
- Your questions must be specifically about the content in the provided passage. \
The answers to these questions should be findable in this passage.
- Avoid duplicate or near-duplicate questions.
- Return **valid JSON only** with keys {key_list}.
"""

USER_PROMPT_TEMPLATE = """\
Given the following passage, generate {num_q} questions about it.

[METADATA]
dataset: {dataset}
index_in_dataset: {index}
original_length: {length}
half: {half_label}

[PASSAGE ({half_label} of the full context)]
{passage}

Return ONLY the JSON object.
"""


@dataclass
class RowText:
    dataset: str
    index: Any
    context: str
    length: Any


def safe_str(x: Any) -> str:
    if x is None:
        return ""
    s = str(x)
    return "" if s == "nan" else s


def split_context(context: str) -> Tuple[str, str]:
    """Split context into first half and second half by character midpoint."""
    mid = len(context) // 2
    return context[:mid], context[mid:]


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


def ensure_output_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols = list(df.columns)
    total_q = NUM_QUESTIONS_PER_HALF * 2
    for i in range(1, total_q + 1):
        qk = f"question{i}"
        if qk not in df.columns:
            df[qk] = ""
            cols.append(qk)
    return df[cols]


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
        description="Generate questions targeting first half and second half of context."
    )
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="out", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--rows", type=int, default=None)
    ap.add_argument("--start-row", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY is not set.", file=sys.stderr)
        sys.exit(2)

    df = pd.read_csv(args.inp)
    required = ["dataset", "index_in_dataset", "context", "length"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"ERROR: Missing required columns: {missing}", file=sys.stderr)
        sys.exit(2)

    client = OpenAI()

    # Only keep metadata columns, discard any existing question/answer columns
    keep_cols = ["dataset", "index_in_dataset", "context", "length"]
    df = df[keep_cols].copy()
    df = ensure_output_columns(df)

    n_rows = len(df)
    start = max(0, min(args.start_row, n_rows))
    remaining = n_rows - start
    to_process = remaining if args.rows is None else min(args.rows, remaining)

    out_cols = list(df.columns)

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

    # Build prompts for first half (question1..question20)
    first_half_keys = [f"question{i}" for i in range(1, NUM_QUESTIONS_PER_HALF + 1)]
    first_half_key_list = ", ".join(first_half_keys)
    first_half_system = SYSTEM_PROMPT_TEMPLATE.format(
        num_q=NUM_QUESTIONS_PER_HALF, key_list=first_half_key_list
    )

    # Build prompts for second half (question21..question40)
    second_half_keys = [f"question{i}" for i in range(NUM_QUESTIONS_PER_HALF + 1, NUM_QUESTIONS_PER_HALF * 2 + 1)]
    second_half_key_list = ", ".join(second_half_keys)
    second_half_system = SYSTEM_PROMPT_TEMPLATE.format(
        num_q=NUM_QUESTIONS_PER_HALF, key_list=second_half_key_list
    )

    done = 0
    _print_progress(done, to_process)

    for i in range(start, start + to_process):
        row = df.iloc[i]
        ds = safe_str(row["dataset"])
        idx = safe_str(row["index_in_dataset"])
        key = (ds, idx)

        if args.resume and key in processed_keys:
            done += 1
            _print_progress(done, to_process)
            continue

        context = safe_str(row["context"])
        first_half, second_half = split_context(context)

        rt = RowText(
            dataset=row["dataset"],
            index=row["index_in_dataset"],
            context=row["context"],
            length=row["length"],
        )

        out_row = row.to_dict()

        # --- First half: question1..question20 ---
        user_prompt_first = USER_PROMPT_TEMPLATE.format(
            num_q=NUM_QUESTIONS_PER_HALF,
            dataset=safe_str(rt.dataset),
            index=safe_str(rt.index),
            length=safe_str(rt.length),
            half_label="first half",
            passage=first_half,
        )

        try:
            data_first = call_openai_chat(
                client, args.model, first_half_system, user_prompt_first, first_half_keys
            )
            for k in first_half_keys:
                out_row[k] = data_first.get(k, "")
        except Exception as e:
            print(f"\n[Row {i}] First-half API error: {e}", file=sys.stderr)

        # --- Second half: question21..question40 ---
        user_prompt_second = USER_PROMPT_TEMPLATE.format(
            num_q=NUM_QUESTIONS_PER_HALF,
            dataset=safe_str(rt.dataset),
            index=safe_str(rt.index),
            length=safe_str(rt.length),
            half_label="second half",
            passage=second_half,
        )

        try:
            data_second = call_openai_chat(
                client, args.model, second_half_system, user_prompt_second, second_half_keys
            )
            for k in second_half_keys:
                out_row[k] = data_second.get(k, "")
        except Exception as e:
            print(f"\n[Row {i}] Second-half API error: {e}", file=sys.stderr)

        pd.DataFrame([out_row], columns=out_cols).to_csv(
            args.out, mode="a", header=False, index=False, encoding="utf-8"
        )

        done += 1
        _print_progress(done, to_process)

    print()
    print(f"Wrote enriched CSV to: {args.out}")


if __name__ == "__main__":
    main()
