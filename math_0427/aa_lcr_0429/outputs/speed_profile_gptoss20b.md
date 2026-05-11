# speed_profile_gptoss20b.csv — derivation (vLLM + LMCache target)

The CSV is read by `components.py::StorageManager._load_ttft_params`
and supplies `(A, B)` for the linear model

```
TTFT(device, num_context_tokens, rate) = A * num_context_tokens * (1 - rate) + B
```

with `device ∈ {None=prefill, cpu, ssd, remote}`. The serving target is
**vLLM + LMCache** (vLLM provides the prefill engine and the hybrid KV cache
manager that caps each sliding-window layer at 128 tokens; LMCache provides
the multi-tier offload from GPU → CPU DRAM → SSD → remote).

## Bytes per token (vLLM hybrid cache)

vLLM's
[Hybrid KV Cache Manager](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/)
allocates only `sliding_window_size = 128` slots for each sliding-window
layer, regardless of context length. For gpt-oss-20b's 24-layer
sliding/full alternation that means:

| layer type | count | per-token bytes (bf16) | grows with seq_len? |
|---|---:|---:|---|
| full-attention | 12 | 12 * 2 * 8 * 64 * 2 B = **24 576 B/token** | yes |
| sliding-window (window=128) | 12 | 0 per token; constant 12 * 128 * 2 * 8 * 64 * 2 B = **3.0 MB/request** | no |

LMCache transfer at each tier scales with `num_tokens * (1 - rate) * 24 576 B/token`,
plus a constant 3.0 MB for the sliding cache folded into the device `B` offset.

## Prefill (None row) — measured

Measured on this H200 with `bench_vllm_prefill.py` against vLLM 0.20.0,
`enable_prefix_caching=False`, gpt-oss-20b in bf16+MXFP4. Five samples at
the AA-LCR context lengths (71 424 / 88 320 / 97 024 / 108 288 / 114 176
tokens) × 3 trials each:

| tokens | mean TTFT (s) | min | max |
|---:|---:|---:|---:|
|  71 424 | 2.192 | 2.188 | 2.196 |
|  88 320 | 3.061 | 3.033 | 3.105 |
|  97 024 | 3.613 | 3.506 | 3.824 |
| 108 288 | 4.207 | 4.185 | 4.246 |
| 114 176 | 4.588 | 4.566 | 4.633 |

Linear fit `TTFT(N) = A·N + B`:
- **A = 5.5987e-05** s/token
- **B = -1.8341** s

(B is large negative because there is a fixed compute floor below the
linear trend at very small N; the fit is calibrated for the AA-LCR range
70–115k tokens where it's accurate to <2%.)

## CPU / SSD / remote rows — derived from cross-model LMCache profiles

The CPU/SSD/remote rows of `/home/shaoting/end_to_end/speed_profile_*.csv`
were measured end-to-end against vLLM+LMCache on this hardware via
`/home/shaoting/end_to_end/run.py`, with `{"lmcache.skip_save": True}` and
non-prefix cache hits. Implied bandwidth per tier (= `bytes_per_token / A`):

| model | bytes/tok | implied GB/s_cpu | implied GB/s_ssd | implied MB/s_remote |
|---|---:|---:|---:|---:|
| Qwen3-30B-A3B-Instruct-2507 |  98 304 | 28.92 |  5.56 | 523 |
| Qwen2.5-14B-Instruct        | 196 608 | 32.28 |  5.34 | 526 |
| Mistral-7B-Instruct-v0.3    | 131 072 | 36.26 |  5.41 | 525 |
| longchat-7b-v1.5-32k        | 524 288 | 45.02 |  5.78 | 516 |

**SSD** (5.34–5.78 GB/s) and **remote** (516–526 MB/s) are tight across
models — bottlenecked by NVMe and the mock-remote 0.5 GB/s respectively.
For gpt-oss-20b:
- A_ssd = 24 576 / 5.55 GB/s = **4.428e-6** (median bandwidth)
- A_remote = 24 576 / 0.5 GB/s = **4.9152e-5** (mock://0.5GB/s, exact from `three_tier.yaml`)

**CPU bandwidth** rises with bytes/token (better amortisation of LMCache's
per-call overhead at larger payloads). A log-log fit
`log(GB/s) = 0.238 · log(bytes/tok) + 0.665` yields **21.5 GB/s** at
gpt-oss-20b's 24 576 B/tok:
- A_cpu = 24 576 / 21.5 GB/s = **1.1430e-6**

### B offsets (per-request fixed cost)

The Qwen30B B values capture LMCache's per-request setup time. The 3.0 MB
sliding-window-cache constant is added at each tier:
- B_cpu = 0.0542 + 3 MB / 21.5 GB/s ≈ **0.05429**
- B_ssd = 0.0519 + 3 MB / 5.55 GB/s ≈ **0.05242**
- B_remote = 0.0327 + 3 MB / 0.5 GB/s = **0.0387**

Only the remote tier is materially affected by the sliding-window add (~6 ms).
