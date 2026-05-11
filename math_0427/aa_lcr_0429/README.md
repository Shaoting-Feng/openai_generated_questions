# aa_lcr — quality-vs-TTFT trade-off on AA-LCR with gpt-oss-20b

A Pareto study that compares an *adaptive per-context KV-cache placement
policy* ("ours") against fixed (method, rate) baselines on the
[AA-LCR](https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR)
long-context benchmark (100 questions over ~100k-token document sets).
Target model: `openai/gpt-oss-20b`. KV compression via kvpress
(`knorm`, `keydiff`, `snapkv`). Serving stack: vLLM + LMCache (multi-tier
offload across prefill / CPU DRAM / SSD / mock-remote).

The runner originally targeted gpt-oss-120b; HANDOFF.md keeps that
history. The kvpress library is the compression tool (installed via
`pip install -e /path/to/kvpress`); this experiment lives in
`openai_generated_questions/` and imports kvpress like any third-party
package. `simulate.py`'s `StorageManager` is imported from the sibling
`end_to_end` repo at `../../../end_to_end/`. The AA-LCR document
corpus is reused from the sibling `math_0414/lcr/` directory — no
duplication.

## Layout

- `data/` — frozen inputs you provide once. Won't change run-to-run.
  - `AA-LCR_Dataset.csv` (the raw 100-question HF dataset)
  - `profiling.csv` / `testing.csv` (the 48/47 split, output of `split_by_context.py`)
  - (the 230-document corpus lives at `../math_0414/lcr/` and is referenced from there)
- `outputs/` — pipeline-generated intermediates. Produced by `run_aa_lcr_gptoss.py`, the `evaluate_*` scorers, and `bench_vllm_prefill.py`. Re-runnable.
  - `output_{profiling,testing}.csv` (raw model answers per cell)
  - `scores_{profiling,testing}.csv` (F1 vs `base_answer`, consumed by `simulate.py`)
  - `scores_profiling_vs_gt.csv` (the no-garbage sanity check)
  - `speed_profile_gptoss20b.csv` + `.md` (the TTFT model)
- `results/` — final outputs from `simulate.py`. The headline.
  - `quality_vs_ttft.png` (the chart)
  - `per_method/{ours,snapkv,keydiff,knorm,offload,prefill}.csv` (per-method (TTFT, F1) tables that feed the chart)
  - `ours_vs_snapkv_per_context.csv` (per-context "where ours wins" breakdown)

Top-level Python files are the scripts. Two scorers worth distinguishing:

- `evaluate_no_garbage.py` — SQuAD-F1 of *uncompressed* answers vs AA-LCR **ground truth**. One-time sanity check: if these are already wrong, the rest of the experiment is meaningless. Output is human-readable + `outputs/scores_profiling_vs_gt.csv`.
- `evaluate_quality_f1.py --use-base` — SQuAD-F1 of *compressed* answers vs the **uncompressed `base_answer`**. This is what `simulate.py` consumes; it isolates compression-induced degradation from baseline model error.

## How it works (high level)

Three independent knobs: **method** ∈ {knorm, keydiff, snapkv}, **rate** ∈ {0.3, 0.6, 0.9}, **tier** ∈ {prefill, cpu, ssd, remote}.

Baselines pick one method + one rate and apply it uniformly. "Ours" picks (method, rate, tier) **per context** to maximize utility `α·score − TTFT(device, tokens, rate)` under per-tier capacity budgets. Sweeping α traces the Pareto curve.

- `profiling` questions estimate per-(context, rate) F1 → drives the policy decision.
- `testing` questions report the actual quality at the chosen placements (held-out).

## How to run

```bash
# One-shot pipeline (generate → score → simulate → plot):
ATTN_IMPL=kernels-community/vllm-flash-attn3 ./run_all.sh   # Hopper FA3
# (defaults to ATTN_IMPL=eager + chunked prefill on non-Hopper hardware)
```

Or step-by-step:

```bash
# 0. (one-time, only if data/ needs regenerating)
python split_by_context.py

# 1. Generate per-(context, method, rate) answers
python run_aa_lcr_gptoss.py --in data/profiling.csv --out outputs/output_profiling.csv \
    --attn-impl kernels-community/vllm-flash-attn3 --resume
python run_aa_lcr_gptoss.py --in data/testing.csv   --out outputs/output_testing.csv \
    --attn-impl kernels-community/vllm-flash-attn3 --resume

# 2. Score
python evaluate_no_garbage.py --in outputs/output_profiling.csv \
    --out outputs/scores_profiling_vs_gt.csv
python evaluate_quality_f1.py --in outputs/output_profiling.csv \
    --out outputs/scores_profiling.csv --use-base
python evaluate_quality_f1.py --in outputs/output_testing.csv \
    --out outputs/scores_testing.csv  --use-base

# 3. (Re)measure prefill TTFT against your local vLLM
python bench_vllm_prefill.py --update-csv

# 4. Simulate + plot
python simulate.py
```

## Reading the result

`results/quality_vs_ttft.png` plots average F1 (testing split) vs total TTFT. The **red "ours" curve** sweeps α and should dominate every per-method baseline: at any TTFT budget it hits higher F1 than `snapkv`, `keydiff`, or `knorm` at a single rate. `offload` (green dot, F1=1.0) is the no-compression upper bound; the `prefill` series (no caching, TTFT ≈ 535 s) is filtered out of the headline plot for readability.
