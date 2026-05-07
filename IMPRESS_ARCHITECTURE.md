# IMPRESS Architecture & Run Notes

This file is the source of truth for the IMPRESS experimental pipeline as it actually runs across the kvpress fork, this `openai_generated_questions/` directory, and the transformers fork. Read this before modifying any of those three repos in IMPRESS-related ways.

## What IMPRESS is (and isn't)

IMPRESS is **not a generic KV-cache compression algorithm**. It's an **oracle evaluator for chunk-aligned multi-tier KV-cache placement**. Given:

- a measured importance signal per (question, layer) — from real attention weights, not a learned predictor
- a chunked KV-cache layout where the chunk-grouping is by importance rank (not position)
- tier capacities for fast (CPU) / medium (SSD) / slow (remote) memory

…it answers: *"if a real serving system used these chunk placements, what's the answer-quality ceiling?"* Any *online* compression policy (predicting access from prefill-only signals) is bounded above by IMPRESS's curve. The directory `improvement_over_impress/` exists precisely because IMPRESS is the baseline-to-beat.

Sweeping the compression ratio `r` produces a curve in (quality, fast-tier-budget) space. That curve is the headline output of the apparatus.

## Three-stage pipeline (high level)

```
   per-question pipe() call                         per-question pipe() call
┌──────────────────────────┐                    ┌────────────────────────────────┐
│ Stage A (RUN-TIME)       │ ──→ disk files ──→ │ Stage C (RUN-TIME)             │
│ DecodingPress(           │      │             │ bare ImpressPress              │
│   ObservedAttentionPress,│      │             │                                │
│   compression_interval=1)│      │             │ compresses during prefill,     │
│ runs eager attention,    │      │             │ before question forward        │
│ writes per-(q, layer)    │      │             │                                │
│ keep-sets                │      │             │ no use_eager,                  │
└──────────────────────────┘      │             │ fast attention backend         │
                                  │             └────────────────┬───────────────┘
                                  │                              │
                                  ▼                              │
                       ┌──────────────────────┐                  ▼
                       │ Stage B (OFFLINE)    │           F1 scored against
                       │ Notebook simulation  │           reference answers
                       │ writes per-q         │
                       │ access-token files   │
                       └──────────────────────┘
```

Stages A and C are kvpress runs of the same model on the same context. Stage B is purely offline numpy/notebook code that reads Stage A's output and writes Stage C's input.

---

## Stage A — Per-(question, layer) keep-set recording

### Press configuration (in runner)

```python
DecodingPress(base_press=ObservedAttentionPress(compression_ratio=r), compression_interval=1)
```

Found at `/home/shaoting/openai_generated_questions/<exp_dir>/run_kvpress*.py:613` in current runners. Also `run_kvpress_comprehensive.py:604`.

The runner refers to this press as `"h2o"` (legacy naming — *not* the H2O algorithm from the paper, just inspired by it).

### Why `compression_interval=1`

`DecodingPress.forward_hook` only fires when `cache_position[-1] > q_len` (i.e., post-prefill). It accumulates per-layer step counts; compression triggers when a layer's count reaches `compression_interval`. With `interval=1`, compression fires on the **very first** post-prefill forward at each layer — which is the **question forward** (because the context is already in the cache when the question arrives).

After compression fires, the layer's step count is set to `-inf` (one-shot per `reset()`).

### Why `use_eager=True` matters here

`pipeline.py:103` checks `isinstance(press, DecodingPress)` → sets `h2o_flag=True` → `pipeline.py:300` calls `model(..., use_eager=True)` for the question forward. That's what your `transformers` `use_eager` patch (in `Shaoting-Feng/transformers` main, commit `Apply changes to h2o`) consumes — it forces eager attention so attention scores are materialized for `ObservedAttentionPress.score()`.

`output_attentions=True` is also wired up via `pipeline.output_attentions(self, press)` returning `True` when `h2o_flag`.

### What happens per (question, layer) — `scorer_press.py:118-149`

```python
scores = self.score(...)                       # shape [B, num_kv_heads, seq_len], from attention weights
scores = scores[:, :3, :]                      # SLICED to first 3 KV-heads (in ObservedAttentionPress.score)
indices = scores.topk(n_kept, dim=-1).indices  # [B, 3, n_kept]

# Jaccard agreement check across the 3 KV-heads:
h0, h1, h2 = unique(indices[0,0]), unique(indices[0,1]), unique(indices[0,2])
sim = mean(jac(h0,h1), jac(h0,h2), jac(h1,h2))
threshold = ((1-r) / (1+r)) ** 0.6

if sim >= threshold:
    merged = unique(h0 ∪ h1 ∪ h2)
    np.save(f"{PREFIX}q{Q}/l{L}.npy", merged)        # compressed keep-set
    indices = merged.repeat across all KV heads
else:
    np.save(f"{PREFIX}q{Q}/l{L}.npy", arange(k_len)) # full range — heads disagree, don't trust signal
    return keys, values                              # NO compression for this layer/query
```

Layer 0 also writes `q{Q}/seq_length.npy` with the context length.

### Why first-3-KV-heads only

Hardcoded heuristic. For Llama-8B (8 KV heads, 32 attention heads in groups of 4), it's 3/8. The user found 3 heads enough to estimate inter-head agreement cheaply. **Brittle across models** — for any model with <3 KV heads this would index out of range; for models with very many KV heads (e.g., gpt-oss-120b's 8 KV heads) it's still 3/8 of the signal.

### The `r`-coupled Jaccard threshold

`threshold = ((1-r)/(1+r))^0.6`. Tabulated:

| r | threshold | implied behavior |
|---|---|---|
| 0.1 | 0.890 | very high bar — heads almost never agree → most layers save full range (no compression) |
| 0.5 | 0.510 | moderate — about half agree |
| 0.9 | 0.114 | very low bar — heads usually "agree" → most layers compress aggressively |
| 0.95 | 0.060 | almost any agreement passes |

The exponent `0.6` is empirical — not derived. If you change `r`'s effect on Stage A behavior, this is the formula to revisit.

### Output

Files written to `{PREFIX}q{Q}/l{L}.npy` and `{PREFIX}q{Q}/seq_length.npy` where `PREFIX` = `os.environ["PREFIX"]` set by the runner per-(model, dataset, idx, rate).

Runner sets:
```python
os.environ["PREFIX"] = f"positions/{model.split('/')[-1]}/r{r}/{ds}_{idx}/"  # dots in r replaced with 'p'
```

---

## Stage B — Multi-tier KV-cache simulation (offline notebook)

Lives in `simulation_multi_tier.ipynb` and `no_idea_what_it_is/dataset_wise.ipynb`. Pure numpy/pandas — no GPU, no model.

### Step 1: Aggregate Stage A's per-layer files into per-query token sets

```python
q_to_tokset = defaultdict(set)
for q_dir in q_dirs:
    for L in range(NUM_LAYERS):
        visits = np.load(f"{q_dir}/l{L}.npy")
        q_to_tokset[q_id].update(visits.tolist())     # union across layers

q_tokens[(s, q_id)] = sorted(t for t in q_to_tokset[q_id] if 0 <= t < seq_len)
```

`q_tokens[(s, q_id)] = T` = the set of context positions this query attended to anywhere across all layers.

### Step 2: Per-token importance

```python
tok_importance[t] = number of queries q for which t in q_tokens[(s, q)]
```

A token's importance is the **count of queries that need it**, not its attention magnitude.

### Step 3: Importance-rank chunking (NOT POSITIONAL)

```python
sorted_tok_ids = np.argsort(-tok_imp, kind="stable")
ranks[sorted_tok_ids] = np.arange(seq_len)
token_to_chunk[s] = ranks // CHUNK_SIZE
```

So for sample `s`:
- The 16 tokens with **highest importance** (most queries care about them) → chunk 0
- The next 16 → chunk 1
- ...

Chunks are **importance cohorts**, scattered in actual position. This models the "ideal" placement a real system would aim for. It's part of why IMPRESS is a *ceiling* — real systems page contiguously.

### Step 4: Per-query chunk access mask

```python
tokens = q_tokens[(s, q_id)]                       # T
local_chunk_ids = np.unique(token_to_chunk[s][tokens])
q_access[(s, q_id)][global_chunk_indices] = True
```

For each query: which importance-rank chunks contain any of T's tokens.

### Step 5: Tier placement (capacity simulation)

Two storage layers, with **separate placement strategies**:

| Layer | Per-token size | Placement strategy | Purpose |
|---|---|---|---|
| **Profile** | `PROFILE_OVERHEAD = 3/16` | sample order (first samples → CPU first) | per-chunk metadata/signature; small, used for "should we load this chunk?" lookup |
| **Body** | `BODY_SIZE = 1.0` | importance order (most-important chunk → CPU first) | actual K/V tensors |

Capacities `cpu_cap` and `ssd_cap` are filled **profile first, then body**. Anything that doesn't fit goes to "remote."

```python
total_profile_units = N_total_tokens * PROFILE_OVERHEAD
profile_on_cpu = min(cpu_cap, total_profile_units)
profile_on_ssd = min(ssd_cap, total_profile_units - profile_on_cpu)

cpu_body_cap = cpu_cap - profile_on_cpu
ssd_body_cap = ssd_cap - profile_on_ssd

# greedy place body by importance:
for idx in argsort(-importance):
    if cpu_body_cap >= chunk_unit: body_device[idx] = "cpu"; cpu_body_cap -= chunk_unit
    elif ssd_body_cap >= chunk_unit: body_device[idx] = "ssd"; ssd_body_cap -= chunk_unit
    else: pass  # stays "remote"
```

### Step 6: Per-query bandwidth tally

For each `(s, q_id)`, counts:
- `access_cpu_tokens`, `access_ssd_tokens`, `access_remote_tokens` — body bandwidth by tier
- `profile_units_cpu`, `profile_units_ssd`, `profile_units_remote` — profile bandwidth by tier

Saved to `intermediate_results/{model_dir}/impress_chunk_alloc/{tag}.csv`.

### Step 7: Per-query keep-set save (the file Stage C reads)

**This is the connection to Stage C. CURRENTLY COMMENTED OUT in both notebooks.** Past experiments produced these files, but the current notebook re-runs don't overwrite them.

```python
# token_mask = np.isin(token_to_chunk[s], local_chunk_ids)
# accessed_token_ids = np.nonzero(token_mask)[0]      # T'
# np.save(f"access_tokens_chunk_base/{tag}/{s}_q{q_id}_tokens.npy", accessed_token_ids)
```

Per `git log -p -S 'access_tokens_chunk_base'` → commit `dcb657b "Clean repo: reset history without large files"` had this UNcommented. Was commented out in `5ae4916 "Maybe it is correct for OSDI submission"`. So existing files contain **T' = chunk-expanded set**.

### **Critical: tier placement does NOT filter what gets saved**

`local_chunk_ids` is computed without referencing `body_device`. **Every chunk a query accesses is in the saved set, regardless of tier.** The tier classification only feeds the bandwidth-cost CSV, not the IMPRESS file. So:

- A chunk in remote tier → its tokens still enter Stage C attention if this query needs them.
- The "remote tier" represents *expensive bandwidth*, not *evicted*.

### T vs T′

- **T = q_tokens[(s, q_id)]** = the per-query important tokens (just this query's needs).
- **T′ = accessed_token_ids** = all tokens in chunks containing any T-token. Chunk-expanded. T′ ⊇ T.
- **T′ is what's saved to disk** (in past experiments, per git history) → **T′ is what Stage C attention uses**.

The user remembers: "in Stage C only some K/V come into calculation, not all chunks retrieved from memory." Reconcile:
- Across queries, the multi-tier system has many chunks resident in CPU/SSD.
- For a *single* query, only T′ enters that query's attention — chunks unrelated to this query (held in CPU/SSD for *other* queries) don't contribute.
- So "some K/V" = T′, "chunks retrieved" = the union over all queries' accessed chunks.

---

## Stage C — Replay with bare ImpressPress

### Press configuration (in runner)

```python
ImpressPress(compression_ratio=r)
```

**No DecodingPress wrapper.** Found at `run_kvpress*.py:605` (and `run_kvpress_comprehensive.py:596`).

### Consequences of being a bare ScorerPress (not DecodingPress)

- `BasePress.forward_hook` runs (not `DecodingPress.forward_hook`).
- That hook compresses **only during prefill** (`if cache_position[-1] > q_len: return`).
- ImpressPress.compress fires once per layer **during context prefill**.
- By the time the question forward runs, the cache is already trimmed.
- `pipeline.h2o_flag = False` (because not a DecodingPress) → **no `use_eager=True`** in the question forward → fast attention backend (FA2/SDPA) is used.

So the `transformers` `use_eager` plumbing is ONLY consumed by Stage A. Stage C never touches it. (My earlier suggestion to "drop use_eager=True for ImpressPress" was a non-issue — already correct.)

### What ImpressPress.compress does — `scorer_press.py:92-110`

```python
prefix = os.getenv("IMPRESS_PREFIX")
question_index = os.getenv("QUESTION_INDEX")
arr = np.load(f"{prefix}q{question_index}_tokens.npy")    # = T'

valid_mask = (arr >= 0) & (arr < k_len)   # bounds-check only
keep = arr[valid_mask]

base_indices = torch.tensor(keep, ...).view(1, 1, -1)
indices = base_indices.expand(B, num_kv_heads, -1)
# ... below ...
keys = keys.gather(2, indices.unsqueeze(-1).expand(...))
values = values.gather(2, ...)
return keys, values
```

ImpressPress.score returns `None` and is never called on this path.

### Where the env vars come from

- `os.environ["IMPRESS_PREFIX"]` set by runner before each per-question pipe() call:
  ```python
  os.environ["IMPRESS_PREFIX"] = f"access_tokens_chunk_base/r{r}/{ds}_{idx}_"  # dots → 'p'
  ```
- `os.environ["QUESTION_INDEX"]` set by `pipeline.py:88`:
  ```python
  question_idx = kwargs.get("question_idx", None)
  if question_idx:
      os.environ["QUESTION_INDEX"] = str(question_idx)
  ```
  The runner passes `question_idx=qi` into `genpipe.pipe(...)`.

---

## File / artifact layout (what files exist and who owns them)

### Stage A output

```
positions/{model_short}/r{r_p}/{ds}_{idx}/
  q{Q}/
    l{L}.npy           # per-layer keep-set
    seq_length.npy     # context length (only at L=0)
```

Where `r_p` = `r` with `.` replaced by `p`. Layer count `L` ranges over `range(NUM_LAYERS)`. Some layer files are full-range arrays (= "didn't trust"); others are merged keep-sets.

### Stage B output

```
intermediate_results/{model_dir}/impress_chunk_alloc/{tag}.csv     # bandwidth tally
access_tokens_chunk_base/r{r_p}/{ds}_{idx}_q{Q}_tokens.npy         # IMPRESS keep-sets (currently re-run from cache)
```

### Stage C input/output

```
INPUT:  access_tokens_chunk_base/...  (Stage B's output, set via IMPRESS_PREFIX env)
OUTPUT: an answer string per (sample, question), persisted to result CSVs by the runner
```

Then `evaluate_quality_f1.py` token-level F1-scores answers against ground truth (SQuAD-style normalization: lowercase, strip articles, strip punctuation, collapse whitespace, then unigram-overlap F1).

---

## Code locations (reference)

### Press logic
- `kvpress-master/kvpress/presses/scorer_press.py:92` — IMPRESS branch (Stage C replay)
- `kvpress-master/kvpress/presses/scorer_press.py:118` — ObservedAttention branch (Stage A 3-head Jaccard)
- `kvpress-master/kvpress/presses/impress_press.py` — ImpressPress class (28 lines, score returns None)
- `kvpress-master/kvpress/presses/observed_attention_press.py` — score() with `[:, :3, :]` slice
- `kvpress-master/kvpress/presses/decoding_press.py` — forward_hook (decode-phase, compression_interval gate, one-shot)
- `kvpress-master/kvpress/presses/base_press.py` — forward_hook (prefill-phase only)

### Pipeline plumbing
- `kvpress-master/kvpress/pipeline.py:86-88` — sets `QUESTION_INDEX` env from `question_idx` kwarg
- `kvpress-master/kvpress/pipeline.py:103-105` — sets `h2o_flag` based on `isinstance(press, DecodingPress)`
- `kvpress-master/kvpress/pipeline.py:294-302` — passes `use_eager=True` on question forward when `h2o_flag`
- `kvpress-master/kvpress/pipeline.py:332-335` — `output_attentions(self, press)` returns `True` when `h2o_flag`

### transformers patch
- `Shaoting-Feng/transformers` main, commits:
  - `Apply changes to h2o` — Llama `use_eager` plumbing (6 sites: 3 forwards × 2 each: signature param + propagation)
  - `Manual eager kernel selection for qwen and mistral` — same pattern for Qwen2 + Mistral
  - `Customize eager selection for qwen30b` — same pattern for Qwen3MoE
- The `transformers` use_eager param is **only** consumed by `pipeline.py:300` for Stage A.
- `masking_utils.py` was added at root in the (now-rewritten) "Apply changes to h2o" commit but was an untouched older snapshot — committed only as an import-path filler. NOT a real edit.

### Runners
- `openai_generated_questions/run_kvpress_comprehensive.py` — original generic runner
- `openai_generated_questions/{adversarial_split_0425, ten_parts_*, widen_gap_0429, qwen3_32b_thinking, math_0414, different_part_of_context_0407}/run_kvpress*.py` — experiment-specific variants. Most diverge only in dataset slicing.

### Notebooks
- `openai_generated_questions/simulation_multi_tier.ipynb` — main Stage B simulation
- `openai_generated_questions/no_idea_what_it_is/dataset_wise.ipynb` — variant
- The save-to-`access_tokens_chunk_base/` line is commented out in both. To regenerate the IMPRESS files, uncomment lines ~2820-2825 (simulation_multi_tier) or ~3527-3531 (dataset_wise).

### Eval
- `openai_generated_questions/evaluate_quality_f1.py` — SQuAD-style token-overlap F1
- `openai_generated_questions/evaluate_quality.py` — older cosine-similarity version (not used in published results per the docstring)
- `openai_generated_questions/maybe_important_evaluation_script/calculate_impress_rate.py` — computes per-query compression rate from saved IMPRESS files

---

## Things to remember (gotchas & invariants)

### Never re-port masking_utils.py changes from the broken fork main
The `models/llama/modeling_llama.py` and `masking_utils.py` files at the *root* of the broken fork main (now stored as `backup/old-broken-main` on `Shaoting-Feng/transformers`) were dropped from an older transformers snapshot. The h2o edits live entirely in the `use_eager` plumbing of llama/modeling_llama.py — `masking_utils.py` was untouched. Don't re-port its diff.

### Stage A and Stage C are separate runs
They are not chained within one `pipe()` call. The runner schedules Stage A runs (via `name=="h2o"` branch) and Stage C runs (via `name=="impress"` branch) as separate futures, possibly across different `r` values, possibly on different machines. Stage B runs offline in between.

### The keep-set file format is per-(sample, question)
NOT per-(sample, question, layer) — Stage B aggregates layer files into a single union. Stage C applies the same set to all layers' caches. So the "per-layer-individual" eviction granularity from Stage A is collapsed by Stage B's union step. **This is intentional**: a real chunked KV cache server would page at chunk-granularity uniformly across layers, not pick different chunks per layer.

### `r` couples three knobs
Same `r` controls:
1. `n_kept = int(k_len * (1-r))` for Stage A's per-head topk size
2. The Jaccard agreement threshold via `((1-r)/(1+r))^0.6`
3. (Indirectly) Stage B's chunk access mask via the `q_tokens` it derives from Stage A
4. Stage C's compression target (passed to the press, but ImpressPress branch ignores it and uses file content)

If you want to vary one without the others, you'll need to add a separate parameter.

### `compression_interval=1` is critical for Stage A
The default of 128 would mean compression fires after 128 generated tokens, far past when the question's attention pattern is still meaningful. Don't lose `compression_interval=1` if reorganizing runners.

### DecodingPress is one-shot per layer per `reset()`
After firing, `layer_step_counts[layer_idx] = -float("inf")`. The runner must call `press.reset()` between questions to re-arm. Look for `reset()` calls in the runner before changing question scope.

### ObservedAttentionPress assumes ≥3 KV heads
Slicing `scores[:, :3, :]` → IndexError on models with fewer KV heads. The 3-head Jaccard assumes you have 3 distinct KV heads to compare. Check this for any new model integration.

### Importance-rank chunking is the system's secret sauce
Real serving systems can't physically reorder tokens by importance for paging — they're stuck with positional pages. IMPRESS's chunking is virtual/idealized. Anything labeled "improvement_over_impress" should ask: *can this online policy match the importance-clustered placement that IMPRESS gets for free?*

### `use_eager` is only for Stage A
`Shaoting-Feng/transformers` main has `use_eager` plumbed through Llama / Mistral / Qwen2 / Qwen3MoE. It's exposed as a parameter on `Attention.forward`, `DecoderLayer.forward`, `Model.forward` for each model. **Only `pipeline.py:300`** passes `use_eager=True`, **only for the Stage A question forward**. Stage C never sees it. Don't rip it out — but also don't expect it to matter for any other code path.

### DecodingPress.compress runs `_find_target_compression_ratio` even for ImpressPress
A binary search to handle integer rounding when picking n_kept tokens. For ImpressPress this work is wasted because the IMPRESS branch ignores `compression_ratio` (uses file content directly). Mostly harmless — just don't be surprised seeing it in profiles.

---

## Open questions / things still uncertain

### What actually wrote the on-disk `access_tokens_chunk_base/...npy` files?

Both notebooks have the save commented out. Git history shows commit `dcb657b "Clean repo: reset history without large files"` had it uncommented, then `5ae4916 "Maybe it is correct for OSDI submission"` likely commented it back. So existing files were produced by an earlier notebook state. If you need to regenerate them, the simplest way is to uncomment the save block in `simulation_multi_tier.ipynb` (lines ~2820-2825) and re-run the affected cell.

### The `improvement_over_impress/` direction

Only `plot_cpu_hit_tokens.py` is in there — a plotting script. The actual "better than IMPRESS" code is presumably in one of the experiment dirs (likely `widen_gap_0429/` based on naming). Worth investigating before claiming what the user's *current* method does.

### Multi-machine paths

`maybe_important_evaluation_script/calculate_impress_rate.py` has a hardcoded `BASE_DIR = "/home/tensormesh/shaotingf/cacheserve/openai_generated_questions/access_tokens_chunk_base"` — that's a different machine's path, suggesting the production data lived elsewhere. Local machine `/home/shaoting/` doesn't have any `access_tokens_chunk_base/` directory. Be careful trusting "no files exist" as evidence about absent code paths.

---

## Mental model summary

Picture a KV-cache server:
- It pages context KV in chunks (16 tokens per chunk).
- Chunks are virtually re-ordered by importance — chunk 0 = top-16 by importance across all expected queries on this context.
- Chunks are placed across CPU/SSD/remote tiers by importance ranking, with a small per-chunk profile/index in fast memory.
- When a query arrives, the system identifies which importance-rank chunks contain its needed tokens, retrieves those chunks (paying tier-dependent bandwidth), and runs attention over them.

IMPRESS measures: *if such a server existed, what's the answer-quality?* The answer is the F1 score Stage C produces.

The transformers `use_eager` patch exists because Stage A's measurement of "needed tokens" requires materializing attention scores, which only the eager kernel does. Without that patch, Stage A would silently use FA2/SDPA, get `attentions=None`, and fail the assert in `ObservedAttentionPress.score()`.

That's the whole machine.
