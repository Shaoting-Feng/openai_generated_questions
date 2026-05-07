# Online Re-profile Motivation

## Headline result — `final_widened_pareto/`

Pareto-frontier vertical gap **11.87 pp** (mean 9.89 pp), same-α gap **31.4 pp**, on the advisor's split (Q1-20 profile, Q21-40 test).

| File | What |
|---|---|
| `final_widened_pareto/sim_results/split_summary.csv` | gap numbers |
| `final_widened_pareto/sim_results/plot_widened.png` | quality vs TTFT, all methods, all rates |
| `final_widened_pareto/sim_results/plot_widened_no_offload.png` | same, offload baseline removed |
| `final_widened_pareto/output_full.csv` | 18 method-rate × 30 contexts × 40 questions, answers |
| `final_widened_pareto/scores_full_f1.csv` | F1 derived from `output_full.csv` |
| `final_widened_pareto/simulate_widened.py` | the simulator |

## What's in each subdirectory

### `00_foundation/` — base dataset + simulator helpers
181-row pilot. `output_with_half_questions_181.csv` is the source of all later contexts. `simulate_multi_tier.py` defines helpers imported by every other simulator. `sim_results/half_comparison/` has pilot's quality-vs-rate plots.

### `exploratory_adversarial/` — deprecated
Adversarial split finder. Established gap can reach 35.5 pp under cherry-picked splits. Source-only, plus `sim_results/{split_summary.csv, plot_adversarial.png}`.

### `exploratory_equal_parts/` — deprecated, negative result
Equal-size 10-parts splits. Gap stayed small (9.7 pp). Source-only, plus headline.

### `final_anchored_split/` — gap-reliable experiment
Q1-4 about part 1, Q5-8 about part 2, …, Q37-40 about part 10. Same-α gap 31.4 pp on `halves_1to5_vs_6to10`. `output_anchored.csv` + `scores_anchored_f1.csv` are also reused by `final_widened_pareto`. `questions_30.csv` is shared with `final_widened_pareto` via `--in ../final_anchored_split/questions_30.csv`.

### `final_widened_pareto/` — headline (see top)
Inherits anchored's 9 method-rate pairs; adds 9 new ones via `run_parallel_newrates.sh`; merges via `merge_outputs.py`. Adds Pareto metric. Point here for the paper.
