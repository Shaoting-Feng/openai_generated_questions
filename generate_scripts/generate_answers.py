#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate answers for existing questions in a CSV using OpenAI Chat Completions API.

Intended input:
  - Output of Script B (generate_more_questions.py), i.e. a CSV with:
      dataset,index_in_dataset,context,length,question1,...,questionN

Behavior:
  - For each row, for question IDs in [start-question-id, end-question-id],
    the script asks the model to generate concise, grounded answers using ONLY
    the 'context' field as evidence.
  - Answers are written to columns answer<id>, e.g. answer51 for question51,
    in the same style as Script A.

Usage:
  pip install --upgrade openai pandas python-dotenv
  export OPENAI_API_KEY=sk-...
  python generate_answers_for_questions.py \
      --in input_with_questions.csv \
      --out enriched_with_answers.csv \
      --model gpt-4.1-mini \
      --start-question-id 51 \
      --end-question-id 60 \
      --rows 100 --start-row 0
"""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List

import pandas as pd

# OpenAI client
try:
    from openai import OpenAI
except Exception:
    print("Please install the official OpenAI Python client:\n  pip install --upgrade openai", file=sys.stderr)
    raise

DEFAULT_MODEL = "gpt-4.1-mini"
MAX_CHARS = 20000  # for context truncation

SYSTEM_PROMPT_TEMPLATE = """\
You are an expert dataset enricher. Given a passage, its metadata, and a list of questions,
generate concise answers for each question using ONLY the passage as evidence.

Rules:
- Use ONLY the provided text (context) as evidence. Do not add external facts.
- Each answer must be concise (<= 1–2 sentences) and directly answer the question.
- If the passage does not specify the answer, respond with "Not specified".
- Stay faithful to the text; do not hallucinate details not implied or stated in the passage.
- Return **valid JSON only** with keys:
  {answer_keys}
- Do not include markdown, labels, or commentary—return the JSON object only.
"""

USER_PROMPT_TEMPLATE = """\
Given the following row, answer each question listed below using ONLY the context.

[METADATA]
dataset: {dataset}
index_in_dataset: {index}
length: {length}

[CONTEXT]
{context}

[QUESTIONS TO ANSWER]
{questions_block}

Return ONLY the JSON object as specified in the system instructions.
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

def build_questions_block(qid_to_question: Dict[int, str]) -> str:
    """
    Format questions as numbered lines with their original IDs, e.g.:
      51. What is ...?
      52. How does ...?
    """
    if not qid_to_question:
        return "(none)"
    lines = []
    for qid in sorted(qid_to_question.keys()):
        q = qid_to_question[qid].strip()
        if q:
            lines.append(f"{qid}. {q}")
    return "\n".join(lines) if lines else "(none)"

def build_user_prompt(row: RowText, qid_to_question: Dict[int, str]) -> str:
    return USER_PROMPT_TEMPLATE.format(
        dataset=safe_str(row.dataset),
        index=safe_str(row.index),
        length=safe_str(row.length),
        context=truncate_middle(safe_str(row.context), MAX_CHARS),
        questions_block=build_questions_block(qid_to_question),
    )

def call_openai_chat(
    client: OpenAI,
    model: str,
    system: str,
    user: str,
    answer_keys: List[str],
    retries: int = 5,
) -> Dict[str, Any]:
    """
    Call Chat Completions with retries; extract the outermost JSON object and parse it.
    Ensure that all answer_keys exist in the resulting dict.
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

            # Extract outermost JSON block in case of stray text
            s, e = text.find("{"), text.rfind("}")
            if s != -1 and e != -1:
                text = text[s : e + 1]

            data = json.loads(text)

            # Ensure all answer keys exist
            for k in answer_keys:
                if k not in data:
                    data[k] = ""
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

def ensure_answer_columns(df: pd.DataFrame, start_qid: int, end_qid: int) -> pd.DataFrame:
    """
    Ensure that answer<id> columns exist for all ids in [start_qid, end_qid].
    """
    cols = list(df.columns)
    for qid in range(start_qid, end_qid + 1):
        ak = f"answer{qid}"
        if ak not in df.columns:
            df[ak] = ""
            cols.append(ak)
    return df[cols]

def _print_progress(done: int, total: int, width: int = 30) -> None:
    pct = 0 if total == 0 else done / total
    fill = int(width * pct)
    bar = "#" * fill + "-" * (width - fill)
    print(f"\r[{bar}] {done}/{total} ({pct:.0%})", end="", flush=True)

def main():
    ap = argparse.ArgumentParser(description="Generate answers for existing questions using OpenAI Chat Completions.")
    ap.add_argument("--in", dest="inp", required=True, help="Input CSV (output of Script B) with questionN columns.")
    ap.add_argument("--out", dest="out", required=True, help="Output CSV path.")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"OpenAI model (default: {DEFAULT_MODEL})")
    ap.add_argument("--rows", type=int, default=None, help="If set, process only first N rows (after start-row).")
    ap.add_argument("--start-row", type=int, default=0, help="Start processing from this 0-based row index.")
    ap.add_argument("--start-question-id", type=int, required=True, help="First question ID (inclusive) to answer.")
    ap.add_argument("--end-question-id", type=int, required=True, help="Last question ID (inclusive) to answer.")
    args = ap.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY is not set.", file=sys.stderr)
        sys.exit(2)

    if args.start_question_id <= 0 or args.end_question_id <= 0:
        print("ERROR: --start-question-id and --end-question-id must be positive integers.", file=sys.stderr)
        sys.exit(2)

    if args.end_question_id < args.start_question_id:
        print("ERROR: --end-question-id must be >= --start-question-id.", file=sys.stderr)
        sys.exit(2)

    df = pd.read_csv(args.inp)
    required = ["dataset", "index_in_dataset", "context", "length"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"ERROR: Missing required columns: {missing}", file=sys.stderr)
        sys.exit(2)

    # Check that at least some question columns exist in the requested range
    existing_q_cols = detect_question_columns(df)
    existing_qids = {int(c[len("question"):]) for c in existing_q_cols if c[len("question"):].isdigit()}
    requested_qids = {qid for qid in range(args.start_question_id, args.end_question_id + 1)}
    available_target_qids = sorted(existing_qids.intersection(requested_qids))

    if not available_target_qids:
        print(
            f"ERROR: No questionN columns in the requested ID range "
            f"[{args.start_question_id}, {args.end_question_id}] were found.",
            file=sys.stderr,
        )
        sys.exit(2)

    client = OpenAI()

    # Ensure answer columns exist for the full requested range
    df = ensure_answer_columns(df, args.start_question_id, args.end_question_id)
    out_cols = list(df.columns)

    n_rows = len(df)
    start = max(0, min(args.start_row, n_rows))
    remaining = n_rows - start
    to_process = remaining if args.rows is None else min(args.rows, remaining)

    write_header = not (start > 0 and os.path.exists(args.out))
    if write_header:
        pd.DataFrame(columns=out_cols).to_csv(args.out, index=False, encoding="utf-8")

    done = 0    # number of processed rows
    _print_progress(done, to_process)

    for i in range(start, start + to_process):
        row = df.iloc[i]

        # Collect questions for this row in the requested ID range
        qid_to_question: Dict[int, str] = {}
        for qid in range(args.start_question_id, args.end_question_id + 1):
            col = f"question{qid}"
            if col in df.columns:
                q_text = safe_str(row.get(col, ""))
                if q_text.strip():
                    qid_to_question[qid] = q_text

        out_row = row.to_dict()

        # If no questions for this row in the range, just write row unchanged
        if not qid_to_question:
            pd.DataFrame([out_row], columns=out_cols).to_csv(
                args.out, mode="a", header=False, index=False, encoding="utf-8"
            )
            done += 1
            _print_progress(done, to_process)
            continue

        rt = RowText(
            dataset=row["dataset"],
            index=row["index_in_dataset"],
            context=row["context"],
            length=row["length"],
        )

        user_prompt = build_user_prompt(rt, qid_to_question)

        # Build answer_keys list, e.g. ["answer51", "answer52", ...]
        answer_keys = [f"answer{qid}" for qid in sorted(qid_to_question.keys())]

        # Build system prompt specific to these answer keys
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            answer_keys=", ".join(answer_keys)
        )

        try:
            data = call_openai_chat(
                client=client,
                model=args.model,
                system=system_prompt,
                user=user_prompt,
                answer_keys=answer_keys,
                retries=5,
            )
        except Exception as e:
            print(f"\n[Row {i}] API error: {e}", file=sys.stderr)
            # Still write the row (without new answers) to keep row count aligned
            pd.DataFrame([out_row], columns=out_cols).to_csv(
                args.out, mode="a", header=False, index=False, encoding="utf-8"
            )
            done += 1
            _print_progress(done, to_process)
            continue

        # Fill answers into answer<qid> columns
        for qid in qid_to_question.keys():
            ak = f"answer{qid}"
            out_row[ak] = safe_str(data.get(ak, ""))

        pd.DataFrame([out_row], columns=out_cols).to_csv(
            args.out, mode="a", header=False, index=False, encoding="utf-8"
        )

        done += 1
        _print_progress(done, to_process)

    print()
    print(f"Wrote enriched CSV with answers to: {args.out}")

if __name__ == "__main__":
    main()
