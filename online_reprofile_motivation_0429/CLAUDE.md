# Notes for Claude (not for the user)

The user's `README.md` in this dir is intentionally short. This file carries the design context, dependency warnings, and re-run instructions that don't belong in the user's README. Read this before grep-and-editing experiments here.

## What these experiments test

The system under test is `StorageManager.policy()` in `/home/shaoting/end_to_end/components.py` — a multi-tier (CPU/SSD/remote) KV-cache placement profiler. It picks per-context (tier, compression rate, method) optimizing utility(F1, TTFT) under capacity constraints.

Hypothesis: the profiler is "single-shot" (decides at startup based on profile questions). If runtime test queries differ from profile queries, the placement is wrong. The five experiments measure the **ours-vs-oracle gap** (ours: profiler sees only profile questions; oracle: cheats, sees test questions). Large gap → motivates online re-profiling.

## Headline numbers (cross-check against `sim_results/split_summary.csv`)

| Experiment | Best split | same-α | Pareto max | Pareto mean |
|---|---|---:|---:|---:|
| `exploratory_adversarial` | needle_front_to_synth_rear | 35.5 pp | — | — |
| `exploratory_equal_parts` | extreme_1and2_vs_9and10 | 9.7 pp | — | — |
| `final_anchored_split` | halves_1to5_vs_6to10 | 31.4 pp | — | — |
| `final_widened_pareto` | halves_1to5_vs_6to10 | 31.4 pp | 11.87 pp | 9.89 pp |

## Dependency graph — DO NOT delete dependencies

```
00_foundation                     ← root: dataset (output_with_half_questions_181.csv)
    │                                + simulator helpers (simulate_multi_tier.py)
    ├─ exploratory_adversarial    (deprecated; depends only on dataset)
    ├─ exploratory_equal_parts    (deprecated; depends only on dataset)
    └─ final_anchored_split
            └─ final_widened_pareto   ← headline; reuses anchored's output_anchored.csv + questions_30.csv
```

Deleting `00_foundation/` or `final_anchored_split/` breaks `final_widened_pareto/`.

## Re-run sequence

Inside any experiment dir:
```bash
bash run_parallel_*.sh                                            # answers (multi-GPU; long)
python3 ../../evaluate_quality_f1.py --in <out>.csv --out <scores>.csv --use-base
python3 simulate_*.py                                             # gap numbers + plots
```

`final_widened_pareto/run_parallel_newrates.sh` only adds 9 new (method, rate) pairs; assumes `final_anchored_split/output_anchored.csv` already exists. `final_widened_pareto/merge_outputs.py` merges anchored + new before `simulate_widened.py` runs.

## Cross-dir wiring (from May 2026 cleanup)

`final_widened_pareto/run_kvpress.py` `--in` default and `final_widened_pareto/run_parallel_newrates.sh` `INPUT_CSV` both point at `../final_anchored_split/questions_30.csv`. The file is shared, not duplicated. MD5 was identical before dedup.

## Gotchas

- **`REPO_ROOT`** in every simulator stays `/home/shaoting/openai_generated_questions/` even though the experiments now live one level down. It's used to find `bandwidth_vs_quality/speed_profile_*.csv` (TTFT model) and `end_to_end/components.py` (via `REPO_ROOT.parent`). DATASET_DIR uses `REPO_ROOT / "online_reprofile_motivation_0429" / "<experiment>"`.
- **`exploratory_adversarial/contexts_excerpts.csv` was deleted** in cleanup; `exploratory_equal_parts/prepare_excerpts.py:16` still references it. Doesn't matter unless someone re-runs prepare_excerpts.py — both dirs are exploratory and the user said don't intend to re-run.
- **`exploratory_equal_parts/contexts_deciles.csv` was deleted** — was only consumed by its own producer (`prepare_excerpts.py`).
- **`00_foundation/output_with_half_questions.csv` (un-trimmed precursor) was deleted**; only `output_with_half_questions_181.csv` (the trimmed version) survives. Every downstream consumer uses `_181`.
- **Dir naming convention:** `_NNNN` suffix = MMDD of the experiment's date (or for the parent dir `_0429`, the date of the latest child experiment).
- **IMPRESS is NOT the subject** of these experiments. There's a separate `IMPRESS_ARCHITECTURE.md` doc in the parent dir (`/home/shaoting/openai_generated_questions/`) for that. IMPRESS was an earlier baseline that got dropped from these simulators (see `00_foundation/simulate_multi_tier.py:8`: "Drops the IMPRESS baseline (per instruction)"). The simulators here test the StorageManager profiler with snapkv/knorm/keydiff as the candidate methods.

## What was cleaned up (May 2026)

The dirs were moved into `online_reprofile_motivation_0429/` and aggressively cleaned:

| Action | Affected files |
|---|---|
| Removed log files | `log_*.{out,err}` from all 5 dirs |
| Aggressive cleanup of exploratory dirs | output_*.csv, scores_*.csv, questions_*.csv, sim_results/{best,primary,winner}/ — kept source code + headline plot/split_summary |
| Removed cascade waste | `final_anchored_split/output_{A,B}.csv` (per-process shards), `final_widened_pareto/output_{A,B}_newrates.csv` + `output_newrates.csv` (intermediate merges), `final_anchored_split/partial_batch{1..6}.csv` (merged into questions_30.csv) |
| Removed un-trimmed precursor | `00_foundation/output_with_half_questions.csv` (25.9 MB) — `_181` version is the one downstream uses |
| Cross-dir dedup | `final_widened_pareto/questions_30.csv` (MD5-identical to anchored's; widened now uses `--in ../final_anchored_split/questions_30.csv`) |

Total reclaimed: ~50 MB. Final dir size: ~34 MB.

## Verify before relying on this doc

This file captures state at cleanup time (May 2026). Before recommending an action:
- Re-run `ls` on cited paths
- `grep` for cited line references
- Check the dependency graph still holds (the user may have done further consolidation since)

Treat as design intent + post-cleanup snapshot, not a current line-accurate index.
