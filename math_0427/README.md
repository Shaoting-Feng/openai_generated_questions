# Math + AA-LCR experiments (deprecated)

Two AA-LCR-flavored experiments, both shelved. Kept for reference / future sanity-check.

## What's here

### `math_0414/` — math-reasoning over long contexts (Apr 14)
Self-generated math + comprehension questions on the AA-LCR document corpus, run through kvpress compression.

| File | What |
|---|---|
| `lcr/` | The 230-document AA-LCR text corpus (~13 MB; 7 categories: Academia, Company_Documents, Government_Consultations, Industry_Reports, Legal, Marketing, Survey_Reports) |
| `generate_lcr_questions.py` / `_v2.py` | OpenAI-API question generators (v1: 10 math + 10 QA per doc; v2: math-only, numbers-must-be-retrieved-from-context) |
| `extract_qa_from_lcr.py` | Extracts QA-only subset from v1 output |
| `lcr_questions_combined.csv` | Final merged question set (questions + answers + final_answers + contexts inline) |
| `run_kvpress_comprehensive.py` + `run_parallel.sh` | Math-aware runner (Q1..MATH_Q_END as math; rest as comprehension) |
| `output_0417.csv` | Model answers across compression methods × rates (the experimental result) |

### `aa_lcr_split/` — AA-LCR official questions on gpt-oss-120b (Apr 27, paused on Blackwell)
Replicates the quality-vs-TTFT trade-off study using AA-LCR's native benchmark questions, targeting gpt-oss-120b. **Paused mid-run** — Blackwell GPU compatibility issues (FA3 needs Hopper, flex-attn miscomputes, eager OOMs at 100k tokens). Smoke and partial profiling runs failed.

| File | What |
|---|---|
| `HANDOFF.md` | The actual handoff doc — describes what failed, smoke-test recipe, full re-run sequence for resuming on H200 |
| `AA-LCR_Dataset.csv` | The 100 official benchmark questions |
| `profiling.csv` / `testing.csv` | Profile/test split (every (category, set_id) appears in both halves) |
| `split_by_context.py` | Produces the split |
| `run_aa_lcr_gptoss.py` | Bespoke gpt-oss-120b runner (chunked-eager + 8-GPU device_map; FA3 via `--attn-impl`) |
| `simulate.py` | Multi-tier simulator adapted for gpt-oss-120b |
| `evaluate_no_garbage.py` | Sanity check vs ground truth |
| `run_all.sh` | End-to-end orchestrator |
| `speed_profile_gptoss120b.csv` + `.md` | TTFT model parameters |
| `output_profiling.csv` | **1 row** — what little ran before it crashed |

## Cross-dir dependency

`aa_lcr_split/run_aa_lcr_gptoss.py:63` references `math_0414/lcr/` as `LCR_ROOT`. Both dirs were moved together so the path is preserved.

## Notes

- `math_0414/extract_qa_from_lcr.py` references `lcr_questions.csv` which was deleted in cleanup (the v1 precursor is redundant — `lcr_questions_combined.csv` is the merged final). The script would now fail; left in place for documentation of the workflow.
- Why `math_0427/` (and not e.g. `math_aa_lcr/`)? Date suffix matches the latest of the two experiments (aa_lcr_split, Apr 27). Keeps the naming consistent with `online_reprofile_motivation_0429/`.
- Despite the parent dir being called `math_0427/`, only `math_0414/` is math-specific. `aa_lcr_split/` uses AA-LCR's general comprehension/reasoning questions.
