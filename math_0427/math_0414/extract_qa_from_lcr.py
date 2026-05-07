#!/usr/bin/env python3
"""
Extract QA questions (question11-question20) from lcr_questions.csv,
parse the "Q: ... A: ..." format into separate columns, and output a new CSV.

Output columns: dataset, index_in_dataset, context, length,
                question1, answer1, final_answer1, ..., question10, answer10, final_answer10

Input question11 -> output question1, etc.
"""

import csv
import re
import sys

csv.field_size_limit(sys.maxsize)

INPUT_CSV = "/home/shaoting/openai_generated_questions/math_0427/math_0414/lcr_questions.csv"
OUTPUT_CSV = "/home/shaoting/openai_generated_questions/math_0427/math_0414/lcr_questions_qa.csv"

SRC_START = 11  # source columns start at question11
SRC_END = 20    # source columns end at question20
NUM_OUT = 10    # number of output question slots


def parse_qa(text: str):
    """Parse 'Q: <question> A: <answer>' into (question, answer).

    Returns (question, answer). If parsing fails, returns (text, "").
    """
    if not text or not text.strip():
        return ("", "")

    text = text.strip()

    # Try to split on " A: " pattern — use the first occurrence
    # Pattern: starts with optional "Q: " then question, then " A: " then answer
    m = re.match(r"^(?:Q:\s*)?(.*?)\s+A:\s+(.*)", text, re.DOTALL)
    if m:
        question = m.group(1).strip()
        answer = m.group(2).strip()
        return (question, answer)

    # Fallback: strip "Q: " prefix if present
    if text.startswith("Q:"):
        text = text[2:].strip()
    return (text, "")


def main():
    # Build output header (indices 11-20)
    out_header = ["dataset", "index_in_dataset", "context", "length"]
    for i in range(SRC_START, SRC_END + 1):
        out_header.extend([f"question{i}", f"answer{i}", f"final_answer{i}"])

    rows_written = 0

    with open(INPUT_CSV, "r", encoding="utf-8") as fin, \
         open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as fout:

        reader = csv.DictReader(fin)
        writer = csv.DictWriter(fout, fieldnames=out_header)
        writer.writeheader()

        for row_num, row in enumerate(reader, start=1):
            out_row = {
                "dataset": row["dataset"],
                "index_in_dataset": row["index_in_dataset"],
                "context": row["context"],
                "length": row["length"],
            }

            for i in range(SRC_START, SRC_END + 1):
                src_col = f"question{i}"
                raw = row.get(src_col, "")
                question, answer = parse_qa(raw)

                out_row[f"question{i}"] = question
                out_row[f"answer{i}"] = answer
                out_row[f"final_answer{i}"] = answer  # same as answer for QA

            writer.writerow(out_row)
            rows_written += 1

            if rows_written % 10000 == 0:
                print(f"  processed {rows_written} rows ...", file=sys.stderr)

    print(f"Done. Wrote {rows_written} rows to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
