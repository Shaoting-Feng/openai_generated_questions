#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate N additional questions per CSV row using OpenAI Chat Completions API,
avoiding redundancy with existing questions.

Input CSV must have columns:
  dataset,index_in_dataset,context,length,question1,... (questionN auto-detected)

Usage:
  pip install --upgrade openai pandas python-dotenv
  export OPENAI_API_KEY=sk-...
  python generate_more_questions.py \
      --in input_with_questions.csv \
      --out enriched_more.csv \
      --model gpt-4.1-mini \
      --rows 100 --start-row 0 \
      --new 10
"""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List

import pandas as pd

try:
    from openai import OpenAI
except Exception:
    print("Please install the official OpenAI Python client:\n  pip install --upgrade openai", file=sys.stderr)
    raise

DEFAULT_MODEL = "gpt-4.1-mini"
MAX_CHARS = 20000  # for context truncation

SYSTEM_PROMPT_TEMPLATE = """\
You are an expert dataset enricher. Given a passage, its metadata, and a list of existing questions,
generate exactly {num_new} additional, diverse questions.

Rules:
- Use ONLY the provided text (context) as evidence. Do not add external facts.
- New questions MUST NOT be duplicates or near-duplicates of the existing questions.
- New questions should cover different angles: who/what/when/where/why/how, definitions, entities, events,
  causal relations, comparisons, numbers, chronology, quotes, etc.
- Stay faithful to the text; do not hallucinate details not implied or stated in the passage.
- Return **valid JSON only** with keys:
  question1, question2, ..., question{num_new}.
- Do not include markdown, labels, or commentary—return the JSON object only.
"""

USER_PROMPT_TEMPLATE = """\
Given the following row, generate {num_new} additional questions that are not redundant with the existing ones.

[METADATA]
dataset: {dataset}
index_in_dataset: {index}
length: {length}

[TEXT FIELDS]
context:
{context}

[EXISTING QUESTIONS]
{existing_questions_block}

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

def truncate_middle(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    keep = max_chars // 2
    return text[:keep] + "\n...\n" + text[-keep:]

def build_existing_questions_block(questions: List[str]) -> str:
    """Format existing questions as a numbered list block for the prompt."""
    if not questions:
        return "(none)"
    lines = []
    for i, q in enumerate(questions, start=1):
        if q.strip():
            lines.append(f"{i}. {q.strip()}")
    return "\n".join(lines) if lines else "(none)"

def build_user_prompt(row: RowText, existing_questions: List[str], num_new: int) -> str:
    return USER_PROMPT_TEMPLATE.format(
        num_new=num_new,
        dataset=safe_str(row.dataset),
        index=safe_str(row.index),
        length=safe_str(row.length),
        context=truncate_middle(safe_str(row.context), MAX_CHARS),
        existing_questions_block=build_existing_questions_block(existing_questions),
    )

def call_openai_chat(
    client: OpenAI,
    model: str,
    system: str,
    user: str,
    num_new: int,
    retries: int = 5,
) -> Dict[str, Any]:
    """
    Call Chat Completions with retries; extract the outermost JSON object and parse it.
    Expect keys question1..question{num_new}.
    """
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
                text = text[s:e+1]
            data = json.loads(text)

            # Ensure keys exist
            for i in range(1, num_new + 1):
                qk = f"question{i}"
                if qk not in data:
                    data[qk] = ""
            return data

        except Exception as e:
            last_exc = e
            time.sleep(1.5 ** attempt)

    raise RuntimeError(f"OpenAI call failed after {retries} retries: {last_exc}")

def detect_question_columns(df: pd.DataFrame) -> List[str]:
    """Detect existing questionN columns, sorted by numeric suffix."""
    question_cols = []
    for col in df.columns:
        if col.startswith("question"):
            suffix = col[len("question") :]
            if suffix.isdigit():
                question_cols.append((int(suffix), col))
    question_cols.sort(key=lambda x: x[0])
    return [c for _, c in question_cols]

def ensure_output_columns(df: pd.DataFrame, existing_q_cols: List[str], num_new: int) -> pd.DataFrame:
    """
    Add new question columns question{max_existing+1}..question{max_existing+num_new}
    if they don't already exist.
    """
    cols = list(df.columns)
    max_existing = 0
    if existing_q_cols:
        max_existing = max(int(c[len("question"):]) for c in existing_q_cols if c[len("question"):].isdigit())

    for offset in range(1, num_new + 1):
        new_idx = max_existing + offset
        qk = f"question{new_idx}"
        if qk not in df.columns:
            df[qk] = ""
            cols.append(qk)

    return df[cols]

def _print_progress(done: int, total: int, width: int = 30):
    pct = 0 if total == 0 else done / total
    fill = int(width * pct)
    bar = "#" * fill + "-" * (width - fill)
    print(f"\r[{bar}] {done}/{total} ({pct:.0%})", end="", flush=True)

def main():
    ap = argparse.ArgumentParser(description="Append N additional questions per row using OpenAI Chat Completions.")
    ap.add_argument("--in", dest="inp", required=True, help="Input CSV with existing questions.")
    ap.add_argument("--out", dest="out", required=True, help="Output CSV path.")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"OpenAI model (default: {DEFAULT_MODEL})")
    ap.add_argument("--rows", type=int, default=None, help="If set, process only first N rows (after start-row).")
    ap.add_argument("--start-row", type=int, default=0, help="Start processing from this 0-based row index.")
    ap.add_argument("--new", dest="num_new", type=int, default=10, help="Number of new questions per row.")
    args = ap.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY is not set.", file=sys.stderr)
        sys.exit(2)

    if args.num_new <= 0:
        print("ERROR: --new must be a positive integer.", file=sys.stderr)
        sys.exit(2)

    df = pd.read_csv(args.inp)
    required = ["dataset", "index_in_dataset", "context", "length"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"ERROR: Missing required columns: {missing}", file=sys.stderr)
        sys.exit(2)

    # Detect existing question columns
    existing_q_cols = detect_question_columns(df)
    if not existing_q_cols:
        print("WARNING: No existing questionN columns detected. Proceeding as if there are none.", file=sys.stderr)

    client = OpenAI()

    # Ensure new output columns exist
    df = ensure_output_columns(df, existing_q_cols, args.num_new)

    # After adding columns, recompute output column order
    out_cols = list(df.columns)

    n_rows = len(df)
    start = max(0, min(args.start_row, n_rows))
    remaining = n_rows - start
    to_process = remaining if args.rows is None else min(args.rows, remaining)

    write_header = not (start > 0 and os.path.exists(args.out))
    if write_header:
        pd.DataFrame(columns=out_cols).to_csv(args.out, index=False, encoding="utf-8")

    done = 0
    _print_progress(done, to_process)

    # Precompute system prompt for this num_new
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(num_new=args.num_new)

    # Compute max existing index (for assigning new columns)
    max_existing_idx = 0
    if existing_q_cols:
        max_existing_idx = max(int(c[len("question"):]) for c in existing_q_cols if c[len("question"):].isdigit())

    for i in range(start, start + to_process):
        row = df.iloc[i]

        # Collect existing questions for this row (non-empty ones)
        existing_questions = []
        for col in existing_q_cols:
            q_text = safe_str(row.get(col, ""))
            if q_text.strip():
                existing_questions.append(q_text)

        rt = RowText(
            dataset=row["dataset"],
            index=row["index_in_dataset"],
            context=row["context"],
            length=row["length"],
        )
        user_prompt = build_user_prompt(rt, existing_questions, args.num_new)

        try:
            data = call_openai_chat(
                client=client,
                model=args.model,
                system=system_prompt,
                user=user_prompt,
                num_new=args.num_new,
            )
        except Exception as e:
            print(f"\n[Row {i}] API error: {e}", file=sys.stderr)
            done += 1
            _print_progress(done, to_process)
            continue

        out_row = row.to_dict()
        # Map returned question1..question{num_new} -> question{max_existing_idx+1}..question{max_existing_idx+num_new}
        for offset in range(1, args.num_new + 1):
            src_key = f"question{offset}"
            dst_idx = max_existing_idx + offset
            dst_key = f"question{dst_idx}"
            out_row[dst_key] = data.get(src_key, "")

        pd.DataFrame([out_row], columns=out_cols).to_csv(
            args.out, mode="a", header=False, index=False, encoding="utf-8"
        )

        done += 1
        _print_progress(done, to_process)

    print()
    print(f"Wrote enriched CSV with additional questions to: {args.out}")

if __name__ == "__main__":
    main()
