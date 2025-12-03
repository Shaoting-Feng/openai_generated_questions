#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate 50 question/answer pairs per CSV row using OpenAI Chat Completions API,
and append columns question1..question50 & answer1..answer50 to the CSV.

Required input columns:
  dataset,index_in_dataset,context,input,answers,length

Usage:
  pip install --upgrade openai pandas python-dotenv
  export OPENAI_API_KEY=sk-...
  python generate_qa_pairs_chat_50.py \
      --in input.csv --out enriched.csv \
      --model gpt-4.1-mini --max-chars 20000 \
      --rows 100 --start-row 0 --rate-limit 0.2

Notes:
- Pure Q&A: no summaries, word-lists, or special items.
- Answers must be grounded in the provided text; if not answerable, use "Not specified".
- Retries with exponential backoff on transient errors.
- Writes incrementally (append-mode) to support resumability.
"""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import pandas as pd

# OpenAI client (works with v0.28+ and v1.x)
try:
    from openai import OpenAI
except Exception:
    print("Please install the official OpenAI Python client:\n  pip install --upgrade openai", file=sys.stderr)
    raise

DEFAULT_MODEL = "gpt-4.1-mini"
NUM_PAIRS = 50

SYSTEM_PROMPT = f"""\
You are an expert dataset enricher. Given a passage and its metadata, generate exactly {NUM_PAIRS} diverse question/answer pairs.
Rules:
- Use ONLY the provided text (context, input, answers) as evidence. Do not add external facts.
- Questions should vary (who/what/when/where/why/how, definitions, entities, events, causal, comparisons, numbers, chronology, quotes), but remain faithful to the text.
- Keep each answer concise (<= 1–2 sentences) and directly answer the question.
- If the text does not specify the answer, respond with "Not specified" (still keep the question relevant to the text).
- Avoid duplicate or near-duplicate questions; cover different parts/topics mentioned in the text.
- Return **valid JSON only** with keys:
  question1, answer1, question2, answer2, ..., question{NUM_PAIRS}, answer{NUM_PAIRS}.
- Do not include markdown, labels, or commentary—return the JSON object only.
"""

USER_PROMPT_TEMPLATE = """\
Given the following row from a dataset, generate {num_pairs} QA pairs per the system instructions.

[METADATA]
dataset: {dataset}
index_in_dataset: {index}
length: {length}

[TEXT FIELDS]
context:
{context}

input:
{input}

answers:
{answers}

Return ONLY the JSON object per the schema.
"""

@dataclass
class RowText:
    dataset: str
    index: Any
    context: str
    input_text: str
    answers: str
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

def build_user_prompt(row: RowText, max_chars: int) -> str:
    return USER_PROMPT_TEMPLATE.format(
        num_pairs=NUM_PAIRS,
        dataset=safe_str(row.dataset),
        index=safe_str(row.index),
        length=safe_str(row.length),
        context=truncate_middle(safe_str(row.context), max_chars),
        input=truncate_middle(safe_str(row.input_text), max_chars),
        answers=truncate_middle(safe_str(row.answers), max_chars),
    )

def call_openai_chat(
    client: OpenAI,
    model: str,
    system: str,
    user: str,
    retries: int = 5,
    temperature: float = 0.3,
    max_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Call Chat Completions with retries; extract the outermost JSON object and parse it.
    """
    last_exc: Optional[Exception] = None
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
            # Extract outermost JSON block in case of stray text
            s, e = text.find("{"), text.rfind("}")
            if s != -1 and e != -1:
                text = text[s : e + 1]
            data = json.loads(text)

            # Soft schema normalization: ensure keys exist for all 50 pairs
            for i in range(1, NUM_PAIRS + 1):
                qk, ak = f"question{i}", f"answer{i}"
                if qk not in data:
                    data[qk] = ""
                if ak not in data:
                    data[ak] = ""
            return data
        except Exception as e:
            last_exc = e
            # Exponential backoff
            time.sleep(1.5 ** attempt)
    raise RuntimeError(f"OpenAI call failed after {retries} retries: {last_exc}")

def ensure_output_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols = list(df.columns)
    for i in range(1, NUM_PAIRS + 1):
        qk, ak = f"question{i}", f"answer{i}"
        if qk not in df.columns:
            df[qk] = ""
            cols.append(qk)
        if ak not in df.columns:
            df[ak] = ""
            cols.append(ak)
    # Keep existing order + appended new columns
    return df[cols]

def _print_progress(done: int, total: int, width: int = 30) -> None:
    """Simple in-place progress bar."""
    pct = 0 if total == 0 else done / total
    fill = int(width * pct)
    bar = "#" * fill + "-" * (width - fill)
    print(f"\r[{bar}] {done}/{total} ({pct:.0%})", end="", flush=True)

def main():
    ap = argparse.ArgumentParser(description=f"Append {NUM_PAIRS} QA pairs per row using OpenAI Chat Completions.")
    ap.add_argument("--in", dest="inp", required=True, help="Input CSV with columns: dataset,index_in_dataset,context,input,answers,length")
    ap.add_argument("--out", dest="out", required=True, help="Output CSV path")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"OpenAI model (default: {DEFAULT_MODEL})")
    ap.add_argument("--max-chars", type=int, default=20000, help="Max characters per text field")
    ap.add_argument("--rows", type=int, default=None, help="If set, process only first N rows (after start-row)")
    ap.add_argument("--rate-limit", type=float, default=0.0, help="Seconds to sleep between calls")
    ap.add_argument("--start-row", type=int, default=0, help="Start processing from this 0-based row index (default: 0)")
    ap.add_argument("--temperature", type=float, default=0.3, help="Sampling temperature (lower = more deterministic)")
    ap.add_argument("--max-tokens", type=int, default=None, help="Max tokens for the response (model-dependent)")
    args = ap.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY is not set.", file=sys.stderr)
        sys.exit(2)

    df = pd.read_csv(args.inp)
    required = ["dataset", "index_in_dataset", "context", "input", "answers", "length"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"ERROR: Missing required columns: {missing}", file=sys.stderr)
        sys.exit(2)

    client = OpenAI()
    df = ensure_output_columns(df)

    n_rows = len(df)
    start = max(0, min(args.start_row, n_rows))
    remaining = n_rows - start
    to_process = remaining if args.rows is None else min(args.rows, remaining)

    # Preserve column order after ensure_output_columns
    out_cols = list(df.columns)

    # Write header if starting fresh; otherwise append rows
    write_header = True
    if start > 0 and os.path.exists(args.out):
        write_header = False
    if write_header:
        pd.DataFrame(columns=out_cols).to_csv(args.out, index=False, encoding="utf-8")

    done = 0
    _print_progress(done, to_process)

    for i in range(start, start + to_process):
        row = df.iloc[i]
        rt = RowText(
            dataset=row.get("dataset", ""),
            index=row.get("index_in_dataset", ""),
            context=row.get("context", ""),
            input_text=row.get("input", ""),
            answers=row.get("answers", ""),
            length=row.get("length", ""),
        )
        user_prompt = build_user_prompt(rt, args.max_chars)

        try:
            data = call_openai_chat(
                client=client,
                model=args.model,
                system=SYSTEM_PROMPT,
                user=user_prompt,
                retries=5,
            )
        except Exception as e:
            print(f"\n[Row {i}] API error: {e}", file=sys.stderr)
            done += 1
            _print_progress(done, to_process)
            if args.rate_limit > 0:
                time.sleep(args.rate_limit)
            continue

        # Build output row dict, then populate QAs
        row_out = row.to_dict()
        for j in range(1, NUM_PAIRS + 1):
            qk, ak = f"question{j}", f"answer{j}"
            if qk in data:
                row_out[qk] = str(data[qk])
            if ak in data:
                row_out[ak] = str(data[ak])

        # Append this row immediately
        pd.DataFrame([row_out], columns=out_cols).to_csv(
            args.out, mode="a", header=False, index=False, encoding="utf-8"
        )

        done += 1
        _print_progress(done, to_process)

        if args.rate_limit > 0:
            time.sleep(args.rate_limit)

    print()  # newline after progress bar
    print(f"Wrote enriched CSV to: {args.out}")

if __name__ == "__main__":
    main()
