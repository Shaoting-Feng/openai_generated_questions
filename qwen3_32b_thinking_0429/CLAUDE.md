# CLAUDE.md — qwen3_32b_thinking_0429 notes for future-Claude

This file captures decisions and gotchas for the Qwen3-32B thinking sweep
that aren't obvious from reading the code, so a future-me (or another
contributor) doesn't pay the same debugging tax twice.

User-facing usage lives in `README.md`. This file is design-rationale and
land-mines. Read this before changing anything in this directory.

For the IMPRESS-specific pipeline (Stage A profiling → Stage B notebook
conversion → Stage C IMPRESS sweep), defer to `../IMPRESS_ARCHITECTURE.md`.

---

## 1. Why this directory exists separately from `../models/`

The other five models in the EvicPress comparison (Llama-3.1-8B, Qwen2.5-14B,
Mistral-7B-v0.3, longchat-7b-v1.5-32k, Qwen3-30B-A3B-Instruct-2507) all use
`../run_kvpress_comprehensive.py` and produce non-thinking generations.

Qwen3-32B is different in two ways that we did **not** want bleeding into
the existing runner:

- It's a thinking model. The Qwen3 chat template has an `enable_thinking`
  Jinja flag, and the model emits a `<think>...</think>` reasoning block
  before the real answer. Quality must be scored on the post-`</think>`
  text only.
- The kvpress pipeline (`/home/shaoting/kvpress/kvpress/pipeline.py:150`)
  hard-codes `enable_thinking=False` in `apply_chat_template`. To flip it
  we subclass the pipeline rather than patch upstream.

Hence: a sibling directory with `pipeline_thinking.py` (the subclass) and
`run_kvpress_thinking.py` (a near-clone of the parent runner). The shared
input CSV is `../models/cleaned_combined.csv` (555 contexts × 100 questions).

## 2. `max_new_tokens=1024` — how this number was chosen

Earlier non-thinking models ran with kvpress's default budget (~50). For a
thinking model that's nowhere near enough; the reasoning trace alone is often
hundreds of tokens.

`measure_thinking_length.py` ran a 32-sample probe across 8 LongBench
datasets (`probe_data/thinking_length_probe.jsonl`):

| | think | answer |
|---|---|---|
| p50 | 218 | 6 |
| p95 | 565 | 47 |
| p99 | 1261 | 66 |
| max | 1561 | 74 |

So **answer is tiny — thinking is the cost driver**. We chose `1024 = round-up of (think_p99 + answer_p95)` minus a small margin. Generations that
exceed 1024 emit no `</think>` and `strip_think()` returns `""` → F1 = 0,
which is the correct "model failed" signal. This matches the failure mode
of the other models' tight budgets.

If you ever rerun this on a different model, **redo the probe**. Don't
assume 1024.

## 3. `strip_think()` returns `""` on truncation, not partial text

`pipeline_thinking.py` strips through the **last** `</think>`. If `</think>`
never appeared (truncation), it returns empty. We tried "return partial text"
once; F1 picked up junk reasoning tokens by chance and gave misleadingly
positive scores. Keep the strict semantics.

The regex uses `re.DOTALL` and is greedy, so `<think>a</think>b<think>c</think>d`
correctly returns `d`, not `b<think>c</think>d`. Tested in
`pipeline_thinking.py` import-time smoke + the smoke during initial setup.

## 4. The two pipe() paths inside kvpress, and why we use the multi-question one

`KVPressTextGenerationPipeline` accepts either `question=str, question_idx=int`
or `questions=list[str]`. They go through the same `_forward`, but:

- `pipe(questions=[...])`: prefill ONCE on the context, decode all N
  questions sequentially with cache rollback between. **One** prefill cost
  per row.
- `pipe(question=q, question_idx=i)`: a separate `pipe()` call per question.
  `_sanitize_parameters` writes `os.environ["QUESTION_INDEX"]` per call, and
  `_forward` re-runs prefill from scratch. **N** prefill costs per row.

The IMPRESS / h2o / duo / simlayerkv branches in the runner all use the
singular path because their compress fn reads or writes a per-question
artifact via the `QUESTION_INDEX` env var. The kvpress code even
**hard-rejects** multi-question with `DecodingPress` (line 202).

For our sweep (keydiff / knorm / snapkv / kvzip0), we use the multi-question
path → no wasted prefill cost. If you add a press that depends on per-question
state, you'll be forced into the singular path and pay 100× prefill. Plan
the time budget accordingly.

## 5. Speed reality on Qwen3-32B

A single-GPU, no-contention probe (`profile_decode.py` → 1 ctx × 100 q ×
kvzip0 on dedicated GPU 0) clocked **2257 s = 22.6 s/question = 37.6 min/row**.
Production with 6 GPUs concurrent: ~44 min/row. So 6-way contention adds
roughly 20 %; the rest is intrinsic batch-1 decode.

Math: ~400 generated tokens × ~55 ms/token = ~22 s/q. That's just what
Qwen3-32B does at batch size 1 on a single H100.

If you want it faster, the *only* meaningful options are:
- **Patch kvpress for batched decode of N questions sharing the prefilled
  cache.** Roughly 5-10× speedup; non-trivial code work; user previously
  declined ("NO you shouldn't").
- **Switch the inference backend to vLLM**. Doesn't compose with kvpress
  (kvpress hooks into HF `model.forward`); you'd lose compression.
- **TP across 2 GPUs/task.** Halves task parallelism, faster decode per task
  → wash.

Trimming workload (fewer questions, smaller `max_new_tokens`, fewer rows) is
the only zero-code lever. We already capped `max_new_tokens=1024` and split
into part 1 (180 rows, 3-day target) + part 2 (181-555).

## 6. The `set -e` gotcha that wasted a day

The first version of `run_scripts/run_kvpress_qwen3_32b.sh` had `set -euo
pipefail`. With `set -e`, when a python runner exits non-zero (OOM, CUDA
error, etc.), bash terminates the calling worker function instead of looping
to the next task in the queue. Result: a single OOM permanently retires that
GPU's worker for the rest of the run.

We hit this when `pytest` was running on someone else's task on GPU 0 and
held ~9 GB; Qwen3-32B in bf16 needs ~92 GB and there wasn't enough headroom.
Two `keydiff` tasks crashed with CUDA OOM, and bash workers 0 and 2 silently
exited. The sweep ran for ~24 hours with only 4/6 GPUs producing rows
before anyone noticed.

**Fix and rule:** keep `set -uo pipefail` (typo + pipe-failure detection)
but **never** `set -e` in a worker pool. Add the `health_watchdog.sh` from
day one of any new sweep — its only job is "kill + restart the orchestrator
if runner count is below GPU pool size for 3 minutes".

## 7. `--resume` semantics (and what it does NOT preserve)

The runner skips a row if its `(dataset, index_in_dataset)` is already in the
output CSV. The CSV is appended to *only* when a row's 100 questions all
finish, so:

- Killing a runner mid-row loses that row's in-progress questions; they will
  be re-run on resume.
- Mixed-budget data is fine (row N might have been generated under
  `max_new_tokens=2048`, row N+1 under 1024). The CSV doesn't record which
  budget produced each cell. The strip + F1 logic only sees text.
- The orchestrator's `<step>.done` markers are **independent** of the runner
  CSVs. Don't manually `touch kvpress.done` to "skip" the kvpress sweep
  unless the CSVs are actually populated to the target row count.

## 8. The orphan `*_r0p5.csv` story

Early in the sweep we ran 5 rates `{0.1, 0.3, 0.5, 0.7, 0.9}` per method.
Later we trimmed to 4 rates `{0.1, 0.3, 0.7, 0.9}` to fit the time budget.
The 0.5 CSVs were left on disk as orphans (they have a few rows of valid data
but won't be extended). They were deleted in the cleanup commit. If you want
0.5 rate data again, add it back to `rates=(...)` in the run script and
relaunch — `--resume` will start from row 1 (since no CSV exists yet).

## 9. Daemon ecology

There are four shell daemons. They're meant to run `setsid`'d and detached.

```
orchestrator.sh         drives the multi-step pipeline
extend_to_part2.sh      polls for kvpress.done, then launches part 2
health_watchdog.sh      restarts orchestrator if GPU runners are stuck below pool size
rate_logger.sh          row-count snapshot every 10 min for an offline rate curve
```

Order of kill on pause: **watchdog FIRST**, otherwise it auto-restarts the
orchestrator you just killed. Then the others.

```bash
# proper pause
for p in $(pgrep -f "health_watchdog.sh"); do kill -KILL $p; done
for p in $(pgrep -f "extend_to_part2.sh|rate_logger.sh"); do kill -KILL $p; done
for p in $(pgrep -f "orchestrator.sh|run_kvpress_qwen3_32b.sh|run_impress_qwen3_32b.sh|run_kvpress_thinking.py"); do kill -KILL $p; done
```

## 10. IMPRESS is not yet wired up for Qwen3-32B

The orchestrator has a STEP 2 for the IMPRESS sweep. It silently skips when
`access_tokens_chunk_base/` doesn't exist for this model. To enable it you
need the three-stage pipeline described in `../IMPRESS_ARCHITECTURE.md`:
- Stage A: `--use h2o` profiling sweep at the IMPRESS rates → writes
  `positions/Qwen3-32B/r<rate>/...`
- Stage B: notebook cell 12 of `../simulation_multi_tier.ipynb` reads those
  per-layer files and writes `access_tokens_chunk_base/r<rate>/<ds>_<idx>_q<q>_tokens.npy`.
  The relevant `np.save(...)` block is currently commented out — **you have
  to uncomment it**.
- Stage C: `--use impress` (the existing `run_impress_qwen3_32b.sh`).

Plan the time: Stage A uses the per-question singular path (see §4) so
expect 100× prefill per row, materially slower than the keydiff/knorm/snapkv
sweep.
