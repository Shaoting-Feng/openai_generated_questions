#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
This script uses the OpenAI Chat Completions API to generate **50 questions**
for each row in a CSV, then appends new columns question1..question50 and
writes the enriched rows to an output CSV.

The input CSV must include:
  dataset, index_in_dataset, context, length

Arguments
---------
--in (required)
    Path to the input CSV.

--out (required)
    Path to the output enriched CSV.

--model (default: gpt-4.1-mini)
    OpenAI model name to use for question generation.

--rows (optional)
    Number of rows to process (starting from --start-row).  
    If omitted, process all remaining rows.

--start-row (default: 0)
    Row index to start processing from.

Environment
-----------
Requires OPENAI_API_KEY to be set.

Example
-------
python3 generate_questions.py \
    --in results3_197/sample200_more.csv \
    --out results3_197/enriched_output_200_more.csv \
    --model gpt-5
"""


import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import pandas as pd

try:
    from openai import OpenAI
except Exception:
    print("Please install the official OpenAI Python client:\n  pip install --upgrade openai", file=sys.stderr)
    raise

DEFAULT_MODEL = "gpt-4.1-mini"
NUM_PAIRS = 50

SYSTEM_PROMPT = f"""\
You are an expert dataset enricher. Given a passage and its metadata, generate exactly {NUM_PAIRS} diverse **summary questions**.

Definition:
- A *summary question* is a high-level question that asks about the main ideas, overall meaning,
  or key relationships in the passage (rather than tiny local details).
- Different summary questions can focus on different sections, topics, or aspects of the passage,
  so that together they summarize the whole text from multiple angles.

Rules:
- Use ONLY the provided text (context) as evidence. Do not add external facts.
- Cover different parts of the passage: overall theme, main arguments, important events,
  key entities and their relationships, causes / consequences, comparisons, etc.
- Avoid duplicate or near-duplicate questions.
- Return **valid JSON only** with keys question1..question{NUM_PAIRS}.
"""

USER_PROMPT_TEMPLATE = """\
Given the following row, generate {num_pairs} **summary questions**.

A summary question should:
- Ask about the main ideas, important relationships, or high-level structure of the passage.
- Optionally focus on different sections or topics within the passage,
  so that the set of questions together summarizes the context from multiple perspectives.

[METADATA]
dataset: {dataset}
index_in_dataset: {index}
length: {length}

[TEXT FIELDS]
context:
{context}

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

def build_user_prompt(row: RowText) -> str:
    return USER_PROMPT_TEMPLATE.format(
        num_pairs=NUM_PAIRS,
        dataset=safe_str(row.dataset),
        index=safe_str(row.index),
        length=safe_str(row.length),
        context=safe_str(row.context),
    )

def call_openai_chat(
    client: OpenAI,
    model: str,
    system: str,
    user: str,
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
                text = text[s:e+1]
            data = json.loads(text)

            for i in range(1, NUM_PAIRS + 1):
                qk = f"question{i}"
                if qk not in data:
                    data[qk] = ""
            return data

        except Exception as e:
            last_exc = e
            time.sleep(1.5 ** attempt)

    raise RuntimeError(f"OpenAI call failed after {retries} retries: {last_exc}")

def ensure_output_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols = list(df.columns)
    for i in range(1, NUM_PAIRS + 1):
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

def main():
    ap = argparse.ArgumentParser(description="Append 50 questions per row using OpenAI Chat Completions.")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="out", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--rows", type=int, default=None)
    ap.add_argument("--start-row", type=int, default=0)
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
    df = ensure_output_columns(df)

    n_rows = len(df)
    start = max(0, min(args.start_row, n_rows))
    remaining = n_rows - start
    to_process = remaining if args.rows is None else min(args.rows, remaining)

    out_cols = list(df.columns)
    write_header = not (start > 0 and os.path.exists(args.out))

    if write_header:
        pd.DataFrame(columns=out_cols).to_csv(args.out, index=False, encoding="utf-8")

    done = 0
    _print_progress(done, to_process)

    for i in range(start, start + to_process):
        row = df.iloc[i]
        rt = RowText(
            dataset=row["dataset"],
            index=row["index_in_dataset"],
            context=row["context"],
            length=row["length"],
        )
        user_prompt = build_user_prompt(rt)

        try:
            data = call_openai_chat(client, args.model, SYSTEM_PROMPT, user_prompt)
        except Exception as e:
            print(f"\n[Row {i}] API error: {e}", file=sys.stderr)
            done += 1
            _print_progress(done, to_process)
            continue

        out_row = row.to_dict()
        for j in range(1, NUM_PAIRS + 1):
            out_row[f"question{j}"] = data.get(f"question{j}", "")

        pd.DataFrame([out_row], columns=out_cols).to_csv(
            args.out, mode="a", header=False, index=False, encoding="utf-8"
        )

        done += 1
        _print_progress(done, to_process)

    print()
    print(f"Wrote enriched CSV to: {args.out}")

if __name__ == "__main__":
    main()
