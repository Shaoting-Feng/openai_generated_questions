# Qwen3-32B (with `enable_thinking=True`) for Figure 7

Sixth model for the EvicPress Figure-7 sweep. Quality is measured on the
**post-`</think>` real answer**; TTFT comes from the simulation notebook
using real Qwen3 tokenizer-counted lengths.

## Layout

| Path | Role |
|---|---|
| `pipeline_thinking.py` | Subclass of `KVPressTextGenerationPipeline`. Flips `enable_thinking=True` in the chat template and post-strips the `<think>...</think>` block from each answer. Registers HF task `kv-press-thinking-text-generation`. |
| `run_kvpress_thinking.py` | Clone of `../run_kvpress_comprehensive.py` that uses the thinking pipeline and threads `--max-new-tokens` through every generation helper. |
| `run_scripts/run_kvpress_qwen3_32b.sh` | 6-GPU sweep: `keydiff` / `knorm` / `snapkv` at rates `{0.1, 0.3, 0.7, 0.9}` plus `kvzip0` baseline (13 tasks). Honors `ROW_START` / `ROW_END` env vars. |
| `run_scripts/run_impress_qwen3_32b.sh` | IMPRESS at rates `{0.9, 0.97, 0.99, 0.999}` (4 tasks). **Will fail until the access-token files exist** — see `../IMPRESS_ARCHITECTURE.md`. |
| `orchestrator.sh` | Top-level driver. Waits on `logs/hf_download.done`, runs kvpress sweep, runs IMPRESS sweep (skipped if `access_tokens_chunk_base/` is missing), then merges → F1 → tokenize → length-overwrite. Each step is gated by a `logs/<step>.done` marker, so it is fully resume-safe. |
| `extend_to_part2.sh` | Watcher that fires `ROW_START=181 ROW_END=555` after `logs/kvpress.done` lands. |
| `health_watchdog.sh` | Watchdog. If runner count stays below the GPU pool size for 3 consecutive minutes (e.g. silent OOM), it kills + restarts the orchestrator. |
| `rate_logger.sh` | Appends a row-count snapshot to `logs/rate_tracker.log` every 10 min. |
| `measure_thinking_length.py` | Probe used to size `--max-new-tokens`. Generates with `enable_thinking=True`, no strip, on a sample of contexts; reports think/answer token distribution. Output: `probe_data/thinking_length_probe.jsonl` (32 samples). |
| `profile_decode.py` | Single-context, single-GPU timer for the kvpress decode loop. Used to confirm the slow rate is intrinsic batch-1 decode, not contention. |
| `probe_data/thinking_length_probe.jsonl` | 32-sample think/answer token distribution that justifies `max_new_tokens=1024` (p98). |
| `raw/` | `presses_<method>_r<rate>.csv` outputs, one wide CSV per (method, rate). **Tracked in git** because the sweep is multi-day; partial results are valuable. |
| `logs/` | Runtime logs (per-task stdout/stderr, queue files, daemon logs). gitignored. |

## Prerequisites

1. **Download Qwen3-32B** (~64 GB):
   ```bash
   /home/shaoting/openai_generated_questions/.venv/bin/hf download Qwen/Qwen3-32B --max-workers 1
   ```
   Single worker matters: `systemd-resolved` stub at `127.0.0.53` flakes under
   parallel `getaddrinfo` calls. With multi-worker downloads, expect retry
   loops on `Errno -3 Temporary failure in name resolution`. Loop the call
   until 17/17 safetensor shards are present — `hf download` has been seen to
   exit 0 with the repo only ~50 % populated.
2. Activate the venv: `source /home/shaoting/openai_generated_questions/.venv/bin/activate`.
3. The `kvpress` package is installed editable; the `_editable_impl_kvpress.pth`
   points at `/home/shaoting/kvpress` (currently a symlink to `kvpress-master`).
   If imports break, recreate the symlink.

## Launch

```bash
cd /home/shaoting/openai_generated_questions

# Touch the download marker if Qwen3-32B is already present
touch qwen3_32b_thinking_0429/logs/hf_download.done

# Drive the whole pipeline (resume-safe)
setsid ./qwen3_32b_thinking_0429/orchestrator.sh \
  </dev/null >qwen3_32b_thinking_0429/logs/orchestrator.out 2>&1 &
disown

# Optional supporting daemons
setsid ./qwen3_32b_thinking_0429/health_watchdog.sh </dev/null >/dev/null 2>&1 & disown
setsid ./qwen3_32b_thinking_0429/rate_logger.sh    </dev/null >/dev/null 2>&1 & disown
setsid ./qwen3_32b_thinking_0429/extend_to_part2.sh </dev/null >/dev/null 2>&1 & disown
```

Default range is `ROW_START=1 ROW_END=180` (part 1, ~3-day budget). For
part 2 (rows 181-555) the `extend_to_part2.sh` watcher launches automatically
once `logs/kvpress.done` lands.

## Configuration knobs that are NOT in CLI flags

- `MAX_NEW=1024` (in both run scripts). Chosen from `probe_data/thinking_length_probe.jsonl`:
  think p99 = 1261, p95 = 565, max = 1561; with answer p95 = 47, 1024 covers
  ~98 % of the distribution. Generations that exceed the budget produce
  empty post-`</think>` text → F1 = 0, which is the correct "model failed"
  signal.
- `gpu_pairs=("0" "1" "2" "3" "4" "5")` — 6 GPUs. Add 6 / 7 if you have headroom.
- `set -uo pipefail` (intentionally **not** `-e`): a single python OOM/crash
  must NOT terminate the bash worker — workers should loop and pick the next
  task. See `CLAUDE.md`.

## Monitoring

```bash
tail -f qwen3_32b_thinking_0429/logs/orchestrator.log
tail -f qwen3_32b_thinking_0429/logs/rate_tracker.log
tail -f qwen3_32b_thinking_0429/logs/health.log

# row counts vs target
python3 -c "
import os, pandas as pd, glob
for f in sorted(glob.glob('qwen3_32b_thinking_0429/raw/*.csv')):
    print(f'{len(pd.read_csv(f)):4d}  {os.path.basename(f)}')"
```

## Post-run pipeline (matches the other 5 models)

```bash
# 1. Concat answers
python3 merge_csvs.py --input_dir qwen3_32b_thinking_0429/raw \
                     --out      qwen3_32b_thinking_0429/answers.csv

# 2. F1 vs base_answer{i}
python3 evaluate_quality_f1.py --in  qwen3_32b_thinking_0429/answers.csv \
                              --out qwen3_32b_thinking_0429/scores.csv --use-base
python3 calculate_average_quality.py qwen3_32b_thinking_0429/scores.csv

# 3. Real Qwen3-tokenizer length
vllm serve Qwen/Qwen3-32B --port 8200 &
python3 ../end_to_end/count_tokens.py \
  --in models/cleaned_combined.csv --out qwen3_32b_thinking_0429/tokens.csv \
  --port 8200 --model Qwen/Qwen3-32B
python3 overwrite_length.py qwen3_32b_thinking_0429/scores.csv \
        qwen3_32b_thinking_0429/tokens.csv -o qwen3_32b_thinking_0429/scores_tokens.csv

# 4. Drop into the simulation
mkdir -p intermediate_results/Qwen3-32B/workload/ours
cp qwen3_32b_thinking_0429/scores_tokens.csv intermediate_results/Qwen3-32B/workload/ours/
# Open simulation_multi_tier.ipynb, add Qwen3-32B to MODELS, re-run.
```

## Status as of last pause

Part 1 (rows 1-180), 6 GPUs, 13 active tasks; sweep paused mid-flight.
On-disk row counts: 119-168 across the active tasks (see `raw/`).
IMPRESS phase has not started — needs the access-token profiling pass first.
Resume by relaunching the orchestrator; `--resume` skips done rows.

See `CLAUDE.md` for design rationale and gotchas a future contributor (or
future-Claude) shouldn't have to re-discover.
