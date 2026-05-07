#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Unified KVPress runner WITH Duo & SimLayerKV real-ratio export (wide CSVs) and
multi-GPU concurrency (one pipeline per CUDA device; each (press,rate) pinned to a GPU).

INPUT (via --in):
  CSV columns (fixed-layout, up to N Qs; NO num_questions):
    dataset, index_in_dataset, context, length,
    question1, answer1, question2, answer2, ..., questionN, answerN
  - Some questioni/answeri pairs may be missing; we auto-detect.

OUTPUT (via --out):
  - Same row order as input, appended incrementally.
  - Drops 'context' and every 'question*' column.
  - Keeps your original 'answer*' columns from input.
  - Adds:
      base_answer{i}  (kvzip0 @ 0.0 ratio; “baseline”)
      {press}_{rateTag}_answer{i} for every selected press@rate, i in the chosen question range
    where rateTag 0.75->"0p75", 0.5->"0p5", 1.0->"1p0".

OPTIONAL RATIO EXPORTS:
  --out-rates-duo: writes DuoAttentionPress real ratios (mean + per-question).
  --out-rates-simlayerkv: writes SimLayerKV real ratios (mean + per-question).
  --out-rates-h2o: writes h2o (DecodingPress) real ratios (mean + per-question).

Multi-GPU:
  - One HF pipeline per visible CUDA device; each (press,rate) is pinned round-robin to a device.
  - Per-row concurrency across (question × press × rate) with a thread pool.

Notes:
  - Requires a transformers Pipeline "kv-press-text-generation" and kvpress presses in your env.
  - EOS/PAD id is 128001 (Llama 3.* safe pad).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List, Tuple, Optional, Union

import pandas as pd

from transformers import pipeline
from kvpress import (
    KVzipPress,
    DuoAttentionPress,
    SnapKVPress,
    KnormPress,
    ThinKPress,
    SimLayerKVPress,
    KeyDiffPress,
    ObservedAttentionPress,
    DecodingPress,
    ImpressPress,
)

QUESTION_PREFIX = "question"
BASE_COLS = ["dataset", "index_in_dataset", "context", "length"]

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")


# ----------------------- Utilities -----------------------
def _rate_tag(rate: float) -> str:
    # 0.75 -> "0p75", 0.5 -> "0p5", 1.0 -> "1p0"
    s = f"{rate:.4f}".rstrip("0").rstrip(".")
    if "." not in s:
        s = f"{s}.0"
    return s.replace(".", "p")


def _detect_qmax(columns) -> int:
    qs = []
    for c in columns:
        if isinstance(c, str) and c.startswith(QUESTION_PREFIX):
            suf = c[len(QUESTION_PREFIX):]
            if suf.isdigit():
                qs.append(int(suf))
    if not qs:
        return 0
    # No artificial upper limit: use the actual max question index present
    return max(qs)


def _clean_text(x) -> str:
    if x is None:
        return ""
    return str(x).strip()


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def build_prompt_context(context: str) -> str:
    ctx = (context or "").strip()
    context_part = (
        "You are a precise assistant. Use only the provided context to answer the question.\n"
        "Output only the answer itself — no notes, explanations, or repeated words.\n\n"
        f"Context:\n{ctx}\n\n"
    )
    return context_part


def build_prompt_question(question: str) -> str:
    q = (question or "").strip()
    question_part = f"Question: {q}\n\nAnswer:"
    return question_part


def _dtype_from_str(s: Optional[str]):
    if not s or s == "none":
        return None
    try:
        import torch  # type: ignore
        return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}.get(s)
    except Exception:
        return None


def _parse_rates(s: str) -> List[float]:
    if not s:
        return []
    out: List[float] = []
    for tok in s.split(","):
        tok = tok.strip()
        if tok:
            out.append(float(tok))
    return out


def _available_cuda_devices() -> List[int]:
    try:
        import torch
        if torch.cuda.is_available():
            return list(range(torch.cuda.device_count()))
    except Exception:
        pass
    return []


# ----------------- GenPipe wrapper -----------------
import threading


class GenPipe:
    """A thin wrapper that couples an HF pipeline with a lock (thread-safe)."""
    def __init__(self, pipe):
        self.pipe = pipe
        self.lock = threading.Lock()


def mk_kvpress_pipe(model: str, torch_dtype: Optional[str], device: Union[int, str]) -> GenPipe:
    """
    Build a pipeline on a specific device (GPU index int, 'cuda:X', or -1 for CPU).
    """
    dtype = _dtype_from_str(torch_dtype)
    if model == "meta-llama/Meta-Llama-3.1-70B-Instruct" or model == "Qwen/Qwen3-30B-A3B-Instruct-2507":    
        model_kwargs={
            "low_cpu_mem_usage": True,
            "offload_state_dict": True,
            "device_map": "auto",
        }
        p = pipeline(
            "kv-press-text-generation",
            model=model,
            torch_dtype=dtype,
            model_kwargs=model_kwargs,
        )
    else:
        p = pipeline(
            "kv-press-text-generation",
            model=model,
            torch_dtype=dtype,
            device=device,
        )
    return GenPipe(p)


# ------------- generation helpers -------------
def generate_with_press(genpipe: GenPipe, context: str, questions: list[str], press, temperature: float, max_new_tokens: int) -> str:
    """Generic generation that returns only the answer string."""
    with genpipe.lock:
        res = genpipe.pipe(
            context,
            questions=questions,
            press=press,
            do_sample=(temperature > 0.0),
            temperature=temperature if temperature > 0.0 else 1.0,
            max_new_tokens=max_new_tokens,
        )
    return (res.get("answers", "") or "")


def generate_with_press_question(genpipe: GenPipe, context: str, question: str, press, temperature: float, question_idx: int, max_new_tokens: int) -> str:
    with genpipe.lock:
        res = genpipe.pipe(
            context,
            question=question,
            press=press,
            do_sample=(temperature > 0.0),
            temperature=temperature if temperature > 0.0 else 1.0,
            question_idx=question_idx,
            max_new_tokens=max_new_tokens,
        )
    ans = (res.get("answer", "") or "").strip()
    return ans


def generate_press_with_ratio(genpipe: GenPipe, context: str, question: str, press, temperature: float, question_idx: int, max_new_tokens: int):
    with genpipe.lock:
        res = genpipe.pipe(
            context,
            question=question,
            press=press,
            do_sample=(temperature > 0.0),
            temperature=temperature if temperature > 0.0 else 1.0,
            question_idx=question_idx,
            max_new_tokens=max_new_tokens,
        )
        ratios = press.pop_logged_ratios() if hasattr(press, "pop_logged_ratios") else []
    ans = (res.get("answer", "") or "").strip()
    if type(ratios) == list:
        ratios = float(ratios[-1])
    return ans, ratios


# ----------------------- Output helpers -----------------------
def _load_done_ids(out_csv: str) -> set:
    try:
        if os.path.exists(out_csv) and os.path.getsize(out_csv) > 0:
            tmp = pd.read_csv(out_csv, usecols=["dataset", "index_in_dataset"])
            return set(zip(tmp["dataset"].astype(str), tmp["index_in_dataset"].astype(str)))
    except Exception:
        pass
    return set()


def _init_out_csv(out_csv: str, main_cols: List[str], resume: bool):
    if not resume:
        pd.DataFrame(columns=main_cols).to_csv(out_csv, index=False)
    else:
        if not os.path.exists(out_csv) or os.path.getsize(out_csv) == 0:
            pd.DataFrame(columns=main_cols).to_csv(out_csv, index=False)


def _init_out_rates_duo_csv(out_rates_csv: str,
                            duo_rates: List[float],
                            q_start: int,
                            q_end: int,
                            resume: bool):
    """
    Build header for Duo:
      dataset,index_in_dataset,
      duo_<rate_tag>_ratio_mean, duo_<rate_tag>_ratio_q_start..q_end
    """
    cols = ["dataset", "index_in_dataset"]
    for r in duo_rates:
        tag = f"duo_{_rate_tag(r)}_ratio"
        cols.append(f"{tag}_mean")
        for i in range(q_start, q_end + 1):
            cols.append(f"{tag}_{i}")
    if not resume:
        pd.DataFrame(columns=cols).to_csv(out_rates_csv, index=False)
    else:
        if not os.path.exists(out_rates_csv) or os.path.getsize(out_rates_csv) == 0:
            pd.DataFrame(columns=cols).to_csv(out_rates_csv, index=False)
    return cols  # return exact header order


def _init_out_rates_sim_csv(out_rates_csv: str,
                            sim_rates: List[float],
                            q_start: int,
                            q_end: int,
                            resume: bool):
    """
    Build header for SimLayerKV:
      dataset,index_in_dataset,
      simlayerkv_<rate_tag>_ratio_mean, simlayerkv_<rate_tag>_ratio_q_start..q_end
    """
    cols = ["dataset", "index_in_dataset"]
    for r in sim_rates:
        tag = f"simlayerkv_{_rate_tag(r)}_ratio"
        cols.append(f"{tag}_mean")
        for i in range(q_start, q_end + 1):
            cols.append(f"{tag}_{i}")
    if not resume:
        pd.DataFrame(columns=cols).to_csv(out_rates_csv, index=False)
    else:
        if not os.path.exists(out_rates_csv) or os.path.getsize(out_rates_csv) == 0:
            pd.DataFrame(columns=cols).to_csv(out_rates_csv, index=False)
    return cols


def _init_out_rates_h2o_csv(out_rates_csv: str,
                            h2o_rates: List[float],
                            q_start: int,
                            q_end: int,
                            resume: bool):
    """
    Build header for h2o (DecodingPress):
      dataset,index_in_dataset,
      h2o_<rate_tag>_ratio_mean, h2o_<rate_tag>_ratio_q_start..q_end
    """
    cols = ["dataset", "index_in_dataset"]
    for r in h2o_rates:
        tag = f"h2o_{_rate_tag(r)}_ratio"
        cols.append(f"{tag}_mean")
        for i in range(q_start, q_end + 1):
            cols.append(f"{tag}_{i}")
    if not resume:
        pd.DataFrame(columns=cols).to_csv(out_rates_csv, index=False)
    else:
        if not os.path.exists(out_rates_csv) or os.path.getsize(out_rates_csv) == 0:
            pd.DataFrame(columns=cols).to_csv(out_rates_csv, index=False)
    return cols


def precreate_output_columns(df: pd.DataFrame,
                             selections: Dict[str, List[float]],
                             q_start: int,
                             q_end: int) -> pd.DataFrame:
    """Batch-create missing columns to avoid fragmentation; return a new DataFrame.

    Only creates columns for questions in [q_start, q_end].
    """
    q_start = max(1, q_start)
    q_end = max(q_start, q_end)

    newcols: Dict[str, pd.Series] = {}

    # 1) 只有在 selections 里有 kvzip0 时才建 baseline 列
    if "kvzip0" in selections:
        for i in range(q_start, q_end + 1):
            bcol = f"base_answer{i}"
            if bcol not in df.columns and bcol not in newcols:
                newcols[bcol] = pd.Series([""] * len(df), index=df.index, dtype="object")

    # 2) 其它 press 的 answer 列（显式跳过 kvzip0，不建 kvzip0_0p0_answer{i}）
    for name, rates in selections.items():
        if name == "kvzip0":
            continue  # kvzip0 只用 base_answer{i}，不需要 kvzip0_* 列

        for rate in rates:
            tag = f"{name}_{_rate_tag(rate)}"
            for i in range(q_start, q_end + 1):
                col = f"{tag}_answer{i}"
                if col not in df.columns and col not in newcols:
                    newcols[col] = pd.Series([""] * len(df), index=df.index, dtype="object")

    if newcols:
        df = pd.concat([df, pd.DataFrame(newcols)], axis=1)
        df = df.copy()
    return df


def iter_questions_for_row(row: pd.Series, q_start: int, q_end: int) -> List[int]:
    """
    Fixed-layout (no num_questions): return q indices in [q_start, q_end]
    that actually have 'questioni' columns.
    """
    q_indices: List[int] = []
    for i in range(q_start, q_end + 1):
        if f"{QUESTION_PREFIX}{i}" in row.index:
            q_indices.append(i)
    return q_indices


# ---------------------- Main ----------------------
def main():
    from concurrent.futures import ThreadPoolExecutor

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--in",
        dest="in_csv",
        default="/home/shaoting/openai_generated_questions/online_reprofile_motivation_0429/final_anchored_split/questions_30.csv",
        help="Input CSV path. Defaults to the shared questions_30.csv in final_anchored_split (same MD5 as widened previously had).",
    )
    ap.add_argument("--out", dest="out_csv", required=True,
                    help="Main output CSV path (answers, base cols; NO context/question*).")
    ap.add_argument("--out-rates-duo", dest="out_rates_duo_csv", default="",
                    help=("Wide CSV for Duo ratios: dataset,index_in_dataset,"
                          "duo_<rate>_ratio_mean,duo_<rate>_ratio_q_start..q_end (per each Duo rate)"))
    ap.add_argument("--out-rates-simlayerkv", dest="out_rates_sim_csv", default="",
                    help=("Wide CSV for SimLayerKV ratios: dataset,index_in_dataset,"
                          "simlayerkv_<rate>_ratio_mean,simlayerkv_<rate>_ratio_q_start..q_end (per each SimLayerKV rate)"))
    ap.add_argument("--out-rates-h2o", dest="out_rates_h2o_csv", default="",
                    help=("Wide CSV for h2o ratios: dataset,index_in_dataset,"
                          "h2o_<rate>_ratio_mean,h2o_<rate>_ratio_q_start..q_end (per each h2o rate)"))

    ap.add_argument("--model", type=str, default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    ap.add_argument("--torch-dtype", type=str, default="bfloat16",
                    choices=["bfloat16", "float16", "float32", "none"])
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-new-tokens", dest="max_new_tokens", type=int, default=256,
                    help="Max tokens generated per answer. Raise if answers truncate.")

    # Which presses to run (comma-separated keys)
    ap.add_argument(
        "--use",
        type=str,
        default="kvzip0,duo,kvzip",
        help=("Comma-separated press keys to run. Supported: "
              "kvzip0,kvzip,duo,snapkv,knorm,think,simlayerkv,keydiff,h2o,impress")
    )

    # Per-press rate strings (empty disables that press unless it's kvzip0)
    ap.add_argument("--rates-kvzip", type=str, default="0.70,0.50,0.30")
    ap.add_argument("--rates-duo", type=str, default="0.75,0.50,0.25")
    ap.add_argument("--rates-snapkv", type=str, default="0.7,0.5,0.3")
    ap.add_argument("--rates-knorm", type=str, default="0.3")
    ap.add_argument("--rates-think", type=str, default="0.3")
    ap.add_argument("--rates-simlayerkv", type=str, default="0.9,0.6,0.3")
    ap.add_argument("--rates-keydiff", type=str, default="0.3")
    ap.add_argument("--rates-h2o", type=str, default="0.3")
    ap.add_argument("--rates-impress", type=str, default="0.9")
    # kvzip0 ignores provided rates and always runs with [0.0]

    ap.add_argument(
        "--start-row",
        type=int,
        default=1,
        help="1-based inclusive start row index to process."
    )
    ap.add_argument(
        "--end-row",
        type=int,
        default=None,
        help="1-based inclusive end row index to process. Default: process to end."
    )
    ap.add_argument("--resume", action="store_true",
                    help="If set, previously written rows found in --out are skipped; files are appended to.")

    # NEW: question range selection
    ap.add_argument(
        "--start-question-id",
        type=int,
        default=None,
        help="1-based inclusive start question id (e.g., 1). Default: 1."
    )
    ap.add_argument(
        "--end-question-id",
        type=int,
        default=None,
        help="1-based inclusive end question id (e.g., 50). Default: max question index detected in the CSV."
    )

    args = ap.parse_args()

    # Normalize selection
    requested = [x.strip().lower() for x in args.use.split(",") if x.strip()]
    supported = {"kvzip0", "kvzip", "duo", "snapkv", "knorm", "think", "simlayerkv", "keydiff", "h2o", "impress"}
    for x in requested:
        if x not in supported:
            raise ValueError(f"Unknown press key '{x}'. Supported: {sorted(supported)}")

    # ---- FAIL FAST on missing ratio CSV paths when press selected ----
    if "duo" in requested and not args.out_rates_duo_csv:
        raise ValueError("--out-rates-duo must be set when using 'duo'")
    if "simlayerkv" in requested and not args.out_rates_sim_csv:
        raise ValueError("--out-rates-simlayerkv must be set when using 'simlayerkv'")
    if "h2o" in requested and not args.out_rates_h2o_csv:
        raise ValueError("--out-rates-h2o must be set when using 'h2o'")

    # Build per-press rates
    selections: Dict[str, List[float]] = {}
    if "kvzip0" in requested:
        selections["kvzip0"] = [0.0]  # forced
    if "kvzip" in requested:
        rs = _parse_rates(args.rates_kvzip)
        if not rs:
            raise ValueError("kvzip selected but --rates-kvzip is empty.")
        selections["kvzip"] = rs
    if "duo" in requested:
        rs = _parse_rates(args.rates_duo)
        if not rs:
            raise ValueError("duo selected but --rates-duo is empty.")
        selections["duo"] = rs
    if "snapkv" in requested:
        rs = _parse_rates(args.rates_snapkv)
        if not rs:
            raise ValueError("snapkv selected but --rates-snapkv is empty.")
        selections["snapkv"] = rs
    if "knorm" in requested:
        rs = _parse_rates(args.rates_knorm)
        if not rs:
            raise ValueError("knorm selected but --rates-knorm is empty.")
        selections["knorm"] = rs
    if "impress" in requested:
        rs = _parse_rates(args.rates_impress)
        if not rs:
            raise ValueError("impress selected but --rates-impress is empty.")
        selections["impress"] = rs
    if "think" in requested:
        rs = _parse_rates(args.rates_think)
        if not rs:
            raise ValueError("think selected but --rates-think is empty.")
        selections["think"] = rs
    if "simlayerkv" in requested:
        rs = _parse_rates(args.rates_simlayerkv)
        if not rs:
            raise ValueError("simlayerkv selected but --rates-simlayerkv is empty.")
        selections["simlayerkv"] = rs
    if "keydiff" in requested:
        rs = _parse_rates(args.rates_keydiff)
        if not rs:
            raise ValueError("keydiff selected but --rates-keydiff is empty.")
        selections["keydiff"] = rs
    if "h2o" in requested:
        rs = _parse_rates(args.rates_h2o)
        if not rs:
            raise ValueError("h2o selected but --rates-h2o is empty.")
        selections["h2o"] = rs

    df_in = pd.read_csv(args.in_csv)

    # --- Apply start-row / end-row slicing (1-based indices) ---
    start = args.start_row
    end = args.end_row if args.end_row is not None else len(df_in)

    if start < 1:
        raise ValueError("--start-row must be >= 1")
    if end < start:
        raise ValueError("--end-row must be >= --start-row")
    if end > len(df_in):
        raise ValueError(f"--end-row ({end}) exceeds number of rows ({len(df_in)}) in input CSV")

    # Convert to 0-based slicing
    df_in = df_in.iloc[start - 1 : end].copy()
    df = df_in.copy()

    # Detect questions
    detected_qmax = _detect_qmax(df.columns)
    if detected_qmax == 0:
        raise ValueError("No question columns detected. Expect columns named question1..questionN.")

    # Determine question range to run
    q_start = args.start_question_id if args.start_question_id is not None else 1
    q_end = args.end_question_id if args.end_question_id is not None else detected_qmax

    if q_start < 1:
        raise ValueError("--start-question-id must be >= 1")
    if q_end < q_start:
        raise ValueError("--end-question-id must be >= --start-question-id")
    if q_end > detected_qmax:
        raise ValueError(
            f"--end-question-id ({q_end}) cannot exceed detected max question id "
            f"({detected_qmax}) from columns"
        )

    # Pre-create answer columns only in [q_start, q_end]
    df = precreate_output_columns(df, selections, q_start, q_end)

    # Prepare I/O schema
    # Remove 'context' and all 'question*' columns from the OUT CSV
    drop_cols = {"context"}
    main_cols = [c for c in df.columns if not (c in drop_cols or (isinstance(c, str) and c.startswith(QUESTION_PREFIX)))]
    _init_out_csv(args.out_csv, main_cols, resume=args.resume)

    # Prepare Duo header (only when requested)
    duo_rates = selections.get("duo", [])
    out_rates_header_duo: List[str] = []
    if duo_rates and args.out_rates_duo_csv:
        out_rates_header_duo = _init_out_rates_duo_csv(
            args.out_rates_duo_csv, duo_rates, q_start, q_end, resume=args.resume
        )

    # Prepare SimLayerKV header (only when requested)
    sim_rates = selections.get("simlayerkv", [])
    out_rates_header_sim: List[str] = []
    if sim_rates and args.out_rates_sim_csv:
        out_rates_header_sim = _init_out_rates_sim_csv(
            args.out_rates_sim_csv, sim_rates, q_start, q_end, resume=args.resume
        )

    # Prepare h2o header (only when requested)
    h2o_rates = selections.get("h2o", [])
    out_rates_header_h2o: List[str] = []
    if h2o_rates and args.out_rates_h2o_csv:
        out_rates_header_h2o = _init_out_rates_h2o_csv(
            args.out_rates_h2o_csv, h2o_rates, q_start, q_end, resume=args.resume
        )

    # Resume bookkeeping
    done_ids = _load_done_ids(args.out_csv) if args.resume else set()

    # Build press constructors per selection
    def make_press(name: str, rate: float):
        if name == "kvzip0":
            return KVzipPress(compression_ratio=0.0)
        if name == "kvzip":
            return KVzipPress(compression_ratio=rate)
        if name == "duo":
            return DuoAttentionPress(head_compression_ratio=rate)
        if name == "snapkv":
            return SnapKVPress(compression_ratio=rate)
        if name == "knorm":
            return KnormPress(compression_ratio=rate)
        if name == "impress":
            return ImpressPress(compression_ratio=rate)
        if name == "think":
            return ThinKPress(key_channel_compression_ratio=2 * rate)
        if name == "simlayerkv":
            return SimLayerKVPress(lazy_threshold=rate)
        if name == "keydiff":
            return KeyDiffPress(compression_ratio=rate)
        if name == "h2o":
            return DecodingPress(base_press=ObservedAttentionPress(compression_ratio=rate),compression_interval=1)
        raise ValueError(f"Unhandled press name: {name}")

    # Pre-instantiate all presses (one per (name, rate))
    press_map: Dict[Tuple[str, float], object] = {}
    for name, rates in selections.items():
        for r in rates:
            press_map[(name, r)] = make_press(name, r)
            print(f"[INIT] {name} rate={r}", file=sys.stderr)

    # --- Build one shared pipeline per CUDA device (fallback to CPU) ---
    cuda_ids = _available_cuda_devices()
    if not cuda_ids:
        print(f"[{_now()}] [INIT] No CUDA found → using CPU only; runs will be serialized on CPU.", file=sys.stderr)
        genpipes = [mk_kvpress_pipe(args.model, args.torch_dtype, device=-1)]  # CPU
        pipe_descr = ["cpu"]
    else:
        genpipes = []
        pipe_descr = []
        for did in cuda_ids:
            print(f"[{_now()}] [INIT] Building pipeline on cuda:{did} ...", file=sys.stderr)
            genpipes.append(mk_kvpress_pipe(args.model, args.torch_dtype, device=did))
            pipe_descr.append(f"cuda:{did}")
        print(f"[{_now()}] [INIT] {len(genpipes)} GPU pipeline(s) ready: {cuda_ids}", file=sys.stderr)

    num_pipes = len(genpipes)

    # --- Assign each (press, rate) to a pipeline (round-robin across GPUs) ---
    press_pairs = sorted(list(press_map.keys()))  # stable order
    pair_to_pipeidx: Dict[Tuple[str, float], int] = {}
    for i, pair in enumerate(press_pairs):
        pair_to_pipeidx[pair] = i % num_pipes
        name, r = pair
        print(f"[PIN ] {name}@{r} → pipe#{pair_to_pipeidx[pair]} ({pipe_descr[pair_to_pipeidx[pair]]})",
              file=sys.stderr)

    # Thread pool sized to keep GPUs busy without flooding
    total_pairs = sum(len(rates) for rates in selections.values())
    workers_cap = max(1, min(32, max(num_pipes, total_pairs)))
    exec_pool = ThreadPoolExecutor(max_workers=workers_cap)

    nrows = len(df)
    print(
        f"[{_now()}] [START] rows={nrows}, q_range=[{q_start},{q_end}], pairs={total_pairs}, pipes={num_pipes}",
        file=sys.stderr,
    )

    try:
        import math

        for ridx in range(nrows):
            row = df.iloc[ridx]
            ds = str(row.get("dataset", ""))
            idx_in_ds = str(row.get("index_in_dataset", ""))
            row_key = (ds, idx_in_ds)

            if args.resume and row_key in done_ids:
                print(f"[{_now()}] [SKIP] row {ridx+1}/{nrows} dataset={ds} id={idx_in_ds}", file=sys.stderr, flush=True)
                continue

            print(f"[{_now()}] [ROW ] {ridx+1}/{nrows} dataset={ds} id={idx_in_ds} ...", file=sys.stderr, flush=True)

            context = _clean_text(row.get("context", ""))
            q_indices = iter_questions_for_row(row, q_start, q_end)
            if not q_indices:
                # still append consistent empty main row, no ratios row
                df.loc[[ridx], main_cols].to_csv(args.out_csv, index=False, mode="a", header=False)
                print(f"[{_now()}] [DONE] row {ridx+1}/{nrows} (no questions) → appended", file=sys.stderr, flush=True)
                continue

            futures = []            # list of Futures for special presses (impress/duo/simlayerkv/h2o)
            meta = []               # (name, rate, qi) aligned 1:1 with `futures`
            batch_futures = []      # (name, rate, fut, qis) for non-special presses (batched over questions)

            question_prompts = []
            kept_q_indices = []
            context_prompt = build_prompt_context(context)
            for qi in q_indices:
                qcol = f"{QUESTION_PREFIX}{qi}"
                question = _clean_text(row.get(qcol, ""))
                if not question:
                    # Fill empties for answers; ratios remain NaN
                    if "kvzip0" in selections:
                        if q_start <= qi <= q_end:
                            df.at[ridx, f"base_answer{qi}"] = ""
                    for name, rates in selections.items():
                        if name == "kvzip0":
                            continue
                        for r in rates:
                            tag = f"{name}_{_rate_tag(r)}"
                            if q_start <= qi <= q_end:
                                df.at[ridx, f"{tag}_answer{qi}"] = ""
                    continue

                question_prompt = build_prompt_question(question)
                question_prompts.append(question_prompt)
                kept_q_indices.append(qi)

            for name, rates in selections.items():
                for r in rates:
                    press = press_map[(name, r)]
                    pipe_idx = pair_to_pipeidx[(name, r)]
                    bound_pipe = genpipes[pipe_idx]

                    if name == "simlayerkv" or name == "h2o" or name == "duo":
                        for qi, question_prompt in zip(kept_q_indices, question_prompts):
                            os.environ["PREFIX"] = f"positions/{args.model.rsplit("/", 1)[-1]}/r{r}/{ds}_{idx_in_ds}/".replace(".", "p")
                            futures.append(
                                exec_pool.submit(
                                    generate_press_with_ratio,
                                    bound_pipe,
                                    context_prompt,
                                    question_prompt,
                                    press,
                                    args.temperature,
                                    qi,
                                    args.max_new_tokens,
                                )
                            )
                            meta.append((name, r, qi))
                    elif name == "impress":
                        for qi, question_prompt in zip(kept_q_indices, question_prompts):
                            os.environ["IMPRESS_PREFIX"] = f"access_tokens_chunk_base/r{r}/{ds}_{idx_in_ds}_".replace(".", "p")
                            futures.append(
                                exec_pool.submit(
                                    generate_with_press_question,
                                    bound_pipe,
                                    context_prompt,
                                    question_prompt,
                                    press,
                                    args.temperature,
                                    qi,
                                    args.max_new_tokens,
                                )
                            )
                            meta.append((name, r, qi))
                    else:
                        # Batched per press: one future returns a list of N answers (one per question).
                        # Track separately so multiple non-special presses don't clobber each other.
                        fut = exec_pool.submit(
                            generate_with_press,
                            bound_pipe,
                            context_prompt,
                            list(question_prompts),
                            press,
                            args.temperature,
                            args.max_new_tokens,
                        )
                        batch_futures.append((name, r, fut, list(kept_q_indices)))
            question_prompts = []

            # Prepare Duo ratio accumulators for this row
            duo_rates_list = selections.get("duo", [])
            duo_ratio_map: Dict[float, List[float]] = {
                r: [float("nan")] * (q_end + 1) for r in duo_rates_list
            }

            # Prepare SimLayerKV ratio accumulators for this row
            sim_rates_list = selections.get("simlayerkv", [])
            sim_ratio_map: Dict[float, List[float]] = {
                r: [float("nan")] * (q_end + 1) for r in sim_rates_list
            }

            # Prepare h2o ratio accumulators for this row
            h2o_rates_list = selections.get("h2o", [])
            h2o_ratio_map: Dict[float, List[float]] = {
                r: [float("nan")] * (q_end + 1) for r in h2o_rates_list
            }

            # Collect results — batched non-special presses first, then special presses.
            for bname, brate, bfut, bqis in batch_futures:
                answers_list = bfut.result()
                if not isinstance(answers_list, list):
                    answers_list = [answers_list]
                for qi, ans in zip(bqis, answers_list):
                    ans = (ans or "").strip() if isinstance(ans, str) else ""
                    if bname == "kvzip0":
                        if q_start <= qi <= q_end:
                            df.at[ridx, f"base_answer{qi}"] = ans
                    else:
                        tag = f"{bname}_{_rate_tag(brate)}"
                        df.at[ridx, f"{tag}_answer{qi}"] = ans

            for fut, (name, rate, qi) in zip(futures, meta):
                tag = f"{name}_{_rate_tag(rate)}"
                if name == "duo":
                    ans, real_ratio = fut.result()
                    df.at[ridx, f"{tag}_answer{qi}"] = ans
                    if rate in duo_ratio_map and q_start <= qi <= q_end:
                        duo_ratio_map[rate][qi] = real_ratio
                elif name == "simlayerkv":
                    ans, real_ratio = fut.result()
                    df.at[ridx, f"{tag}_answer{qi}"] = ans
                    if rate in sim_ratio_map and q_start <= qi <= q_end:
                        sim_ratio_map[rate][qi] = real_ratio
                elif name == "h2o":
                    ans, real_ratio = fut.result()
                    df.at[ridx, f"{tag}_answer{qi}"] = ans
                    if rate in h2o_ratio_map and q_start <= qi <= q_end:
                        h2o_ratio_map[rate][qi] = real_ratio
                elif name == "impress":
                    ans = fut.result()
                    df.at[ridx, f"{tag}_answer{qi}"] = ans

            # ----- Incremental write: main answers row (without context/question*) -----
            df.loc[[ridx], main_cols].to_csv(args.out_csv, index=False, mode="a", header=False)

            # ----- Incremental write: wide Duo-ratios row -----
            if duo_rates_list and out_rates_header_duo:
                row_vals = {k: "" for k in out_rates_header_duo}
                row_vals["dataset"] = ds
                row_vals["index_in_dataset"] = idx_in_ds

                for r in duo_rates_list:
                    tag_prefix = f"duo_{_rate_tag(r)}_ratio"
                    ratios = duo_ratio_map.get(r, [])
                    valid: List[float] = []
                    if ratios:
                        upper = min(q_end, len(ratios) - 1)
                        for i in range(q_start, upper + 1):
                            x = ratios[i]
                            if not (isinstance(x, float) and math.isnan(x)):
                                valid.append(x)
                    mean_val = (sum(valid) / len(valid)) if valid else float("nan")
                    row_vals[f"{tag_prefix}_mean"] = mean_val
                    for i in range(q_start, q_end + 1):
                        key = f"{tag_prefix}_{i}"
                        idx = i if i < len(ratios) else None
                        val = ratios[idx] if idx is not None else float("nan")
                        row_vals[key] = val

                pd.DataFrame([row_vals], columns=out_rates_header_duo).to_csv(
                    args.out_rates_duo_csv, index=False, mode="a", header=False
                )

            # ----- Incremental write: wide SimLayerKV-ratios row -----
            if sim_rates_list and out_rates_header_sim:
                row_vals = {k: "" for k in out_rates_header_sim}
                row_vals["dataset"] = ds
                row_vals["index_in_dataset"] = idx_in_ds

                for r in sim_rates_list:
                    tag_prefix = f"simlayerkv_{_rate_tag(r)}_ratio"
                    ratios = sim_ratio_map.get(r, [])
                    valid: List[float] = []
                    if ratios:
                        upper = min(q_end, len(ratios) - 1)
                        for i in range(q_start, upper + 1):
                            x = ratios[i]
                            if not (isinstance(x, float) and math.isnan(x)):
                                valid.append(x)
                    mean_val = (sum(valid) / len(valid)) if valid else float("nan")
                    row_vals[f"{tag_prefix}_mean"] = mean_val
                    for i in range(q_start, q_end + 1):
                        key = f"{tag_prefix}_{i}"
                        idx = i if i < len(ratios) else None
                        val = ratios[idx] if idx is not None else float("nan")
                        row_vals[key] = val

                pd.DataFrame([row_vals], columns=out_rates_header_sim).to_csv(
                    args.out_rates_sim_csv, index=False, mode="a", header=False
                )

            # ----- Incremental write: wide h2o-ratios row -----
            if h2o_rates_list and out_rates_header_h2o:
                row_vals = {k: "" for k in out_rates_header_h2o}
                row_vals["dataset"] = ds
                row_vals["index_in_dataset"] = idx_in_ds

                for r in h2o_rates_list:
                    tag_prefix = f"h2o_{_rate_tag(r)}_ratio"
                    ratios = h2o_ratio_map.get(r, [])
                    valid: List[float] = []
                    if ratios:
                        upper = min(q_end, len(ratios) - 1)
                        for i in range(q_start, upper + 1):
                            x = ratios[i]
                            if not (isinstance(x, float) and math.isnan(x)):
                                valid.append(x)
                    mean_val = (sum(valid) / len(valid)) if valid else float("nan")
                    row_vals[f"{tag_prefix}_mean"] = mean_val
                    for i in range(q_start, q_end + 1):
                        key = f"{tag_prefix}_{i}"
                        idx = i if i < len(ratios) else None
                        val = ratios[idx] if idx is not None else float("nan")
                        row_vals[key] = val

                pd.DataFrame([row_vals], columns=out_rates_header_h2o).to_csv(
                    args.out_rates_h2o_csv, index=False, mode="a", header=False
                )

            print(f"[{_now()}] [DONE] row {ridx+1}/{nrows} → appended", file=sys.stderr, flush=True)

        print(f"[{_now()}] [ALL DONE] rows={nrows}", file=sys.stderr)

    finally:
        exec_pool.shutdown(wait=True)


if __name__ == "__main__":
    main()
