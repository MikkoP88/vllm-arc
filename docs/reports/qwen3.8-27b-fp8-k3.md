# Qwen3.8-27B on 2x Intel Arc Pro B70 — FP8, MTP k3

| Field | Value |
|---|---|
| Organization | Qwen (Alibaba) |
| Parameters | 27B dense hybrid-GDN (+MTP head) |
| Precision | FP8 (fp8 checkpoint, compressed-tensors) |
| Accelerators | 2x Intel Arc Pro B70 (BMG-G31, 32 GB each, 64 GB total), TP2 |
| Host RAM | 64 GB (close-out F posture: --shm-size 16g, 16 GB LMCache CPU tier) |
| Engine | vLLM v0.30.0 — vllm-arc fork, image v0.30.0-b70-cert32 — the certified release; every default-posture face unchanged on it (capture provenance below), XPU graphs |
| KV cache dtype | fp8_e4m3 |
| Speculative decoding | MTP k3, probabilistic drafting |
| Max model len | 262144 |
| KV pool (this boot) | 398,363 tokens (r287 serve.log) |
| Date | 2026-11-30 |
| Cell outcome | FACES_OK |

## Executive summary

Infrastructure decisions require real performance data. This report measures user-facing performance — how many concurrent requests the configuration supports at a given context length before streaming speed or first-token wait degrade below the user-experience bands.

This benchmark evaluates **Qwen3.8-27B** (Qwen (Alibaba); 27B parameters, dense hybrid-GDN) running **FP8 (fp8 checkpoint, compressed-tensors)** on **2x Intel Arc Pro B70** (32 GB each, TP2) — the certified incumbent posture.

Test parameters: context lengths 1K–128K tokens; concurrency 1–8; 600 output tokens per request; unique seeded-random prompts (cold prefill, no prefix-cache hits); MTP k3 (probabilistic drafting); KV cache `fp8_e4m3`; temperature 0.0 with paired 1.0 faces.

| Metric | Result |
|---|---|
| Generation speed, single request | 93.8 tok/s (1K) → 74.4 tok/s (128K) |
| TTFT, single request | 8.07 (1K) → 105.7 (128K) |
| TTFT warm (prefix-cached twin) | 0.66 (1K) → 2.64 (128K) — re-sent byte-identical prompts, cache-hit-proved |
| Peak per-user speed (solo) | **93.8 tok/s** @ 1K ctx (**very fast**) |
| Peak system throughput | **376 tok/s** @ 8 concurrent, 1K ctx — ≈ 1.35 M tokens/hour |
| Throughput scaling (1 → 8, 1K ctx) | 3.9x (49% of ideal linear) |
| Interactive chat capacity (8K) | ~3 concurrent requests (estimated between the measured 3 and 4 points) |
| Long-context assistant (RAG) capacity (32K) | thresholds exceeded at concurrency 1 - not recommended |
| Document processing (batch) capacity (128K) | 3 concurrent requests |
| Success rate | **100.0%** across 92 requests (34 faces green) |

> Every concurrent request models one user session holding a full generation (prompt prefill + 600 streamed tokens), barrier-started together — the worst-case burst. Interactive sessions idle between turns, so sustained user counts run well below request concurrency. Full definitions: [METHODOLOGY.md](METHODOLOGY.md).

## Use case guidance

The table maps this configuration to common deployment scenarios. Capacity limits are where TTFT or streaming speed fall below the accepted thresholds for a comfortable user experience (the band edges of the UX classification below).

| Use case | Context | Thresholds | Capacity |
|---|---|---|---|
| Interactive chat | 8K | TTFT < 10s · speed >= 15 tok/s | ~3 concurrent requests (estimated between the measured 3 and 4 points) |
| Long-context assistant (RAG) | 32K | TTFT < 10s · speed >= 15 tok/s | thresholds exceeded at concurrency 1 - not recommended |
| Document processing (batch) | 128K | speed >= 15 tok/s | 3 concurrent requests |

The limits are conservative: past them the system keeps serving with slower response times that may still be acceptable for your workload.

## System throughput

Aggregate token generation across all concurrent requests (output tokens only; prefill excluded). Measured as n × 600 / wall — the wall includes the barrier start and the slowest-user tail, so it is the honest saturated-burst number.

| Condition | Aggregate throughput |
|---|---|
| Peak (1K, 8 req) | 376 tok/s |
| 8K ctx, 4 req | 111 tok/s |
| 8K ctx, 8 req | 136 tok/s |
| 32K ctx, 4 req | 33 tok/s |
| 32K ctx, 8 req | 35 tok/s |

At the peak point this configuration produces approximately **1.35 M tokens/hour** — the number that matters for batch workloads (document processing, synthetic-data generation, offline analysis).

![Aggregate throughput vs context length, one line per concurrency — FP8, MTP k3](charts/qwen3.8-27b-fp8-k3_agg_ctx.svg)

<i>Aggregate throughput vs context length, one line per concurrency — FP8, MTP k3</i>

*Interpretation:* throughput peaks at 376 tok/s (8 requests, 1K); at 128K the heaviest measured load (3 requests) yields 6 tok/s (2% of peak) — long-context KV residency shrinks the resident batch. Batch workloads should batch short and parallel; long-context work is bound by KV residency, not compute.

## Per-user generation speed

The streaming rate each user experiences. As concurrency rises, per-user speed falls because the accelerators are shared; with MTP, multiple accepted tokens ride one stream chunk (spec-aware accounting).

| Context | Solo (tok/s) | class | Best @ conc (tok/s) | @ conc 8 (tok/s) | class |
|---|---|---|---|---|---|
| 1024 (1K) | 93.8 | **very fast** | 99.2 | 61.2 | **very fast** |
| 8192 (8K) | 93.0 | **very fast** | 96.5 | 37.9 | fast |
| 32768 (32K) | 91.4 | **very fast** | 93.2 | 15.0 | acceptable |
| 65536 (64K) | 85.4 | **very fast** | 84.5 | - | - |
| 131072 (128K) | 74.4 | **very fast** | 76.1 | - | - |

### How fast is this?

| Speed | User experience |
|---|---|
| < 15 tok/s | Slow - may be slower than reading speed |
| 15-25 tok/s | Acceptable - keeps pace with reading |
| 25-50 tok/s | Fast - exceeds reading speed |
| >= 50 tok/s | Very fast - text appears nearly instantly |

Solo speed spans **74.4–93.8 tok/s** (128K to 1K context); at concurrency 8 the floor is 15.0 tok/s (32K ctx).

![Per-user decode speed vs context length (solo) — FP8, MTP k3](charts/qwen3.8-27b-fp8-k3_decode.svg)

<i>Per-user decode speed vs context length (solo) — FP8, MTP k3</i>

![Per-user speed vs context length, one line per concurrency — FP8, MTP k3](charts/qwen3.8-27b-fp8-k3_speed_ctx.svg)

<i>Per-user speed vs context length, one line per concurrency — FP8, MTP k3</i>

![Per-user speed range: the band every deployment concurrency lands in — FP8, MTP k3](charts/qwen3.8-27b-fp8-k3_range_speed.svg)

<i>Per-user speed range: the band every deployment concurrency lands in — FP8, MTP k3</i>

*Interpretation:* at 128K the band tops at 76.1 tok/s for a single request while 3 requests share down to 28.3 tok/s (37% of the band top); at 8K the spread is 37.9-96.5 tok/s — every concurrency you deploy lands between the band edges; the bands below classify the streaming feel.

## Time to first token

Time from request submission to the first streamed token — the primary responsiveness metric. Client-side on the rig loopback, it decomposes into queue wait (rising with concurrency) and prefill (rising with context); the technical analysis below separates the two.

| Context | Solo (s) | class | Warm (s) | proof | @ conc 8 mean (s) | @ conc 8 worst (s) | class |
|---|---|---|---|---|---|---|---|
| 1024 (1K) | 8.07 | slow | 0.66 | hit | 1.45 | 1.63 | responsive |
| 8192 (8K) | 4.33 | noticeable | 0.77 | hit | 16.3 | 25.6 | frustrating |
| 32768 (32K) | 16.3 | frustrating | 1.43 | hit | 72.5 | 124.4 | frustrating |
| 65536 (64K) | 39.0 | frustrating | 1.62 | hit | - | - | - |
| 131072 (128K) | 105.7 | frustrating | 2.64 | hit | - | - | - |

### How responsive is this?

| TTFT | User experience |
|---|---|
| < 0.5 s | Feels instant |
| 0.5-2 s | Feels responsive |
| 2-5 s | Noticeable but still acceptable |
| 5-10 s | Feels slow; acceptable at higher context |
| > 10 s | Can be frustrating; users may retry or abandon |

> **Caching note — measured.** Every cold face uses a unique seeded-random prompt (a deliberate full prefill, the worst case); the **Warm** column is its byte-identical re-send on the same boot — TTFT with the prompt KV served from the prefix cache, the production incremental-conversation path. The `proof` column is the face's own /metrics counter delta (`hit` = cached tokens served, banked in every face JSON).

![TTFT vs context length (solo) — FP8, MTP k3 — gold cold; warm = the byte-identical prefix-cached re-send](charts/qwen3.8-27b-fp8-k3_ttft.svg)

<i>TTFT vs context length (solo) — FP8, MTP k3 — gold cold; warm = the byte-identical prefix-cached re-send</i>

![TTFT vs context length, one line per concurrency — FP8, MTP k3](charts/qwen3.8-27b-fp8-k3_ttft_ctx.svg)

<i>TTFT vs context length, one line per concurrency — FP8, MTP k3</i>

![TTFT range: single request (bottom) to worst user at max concurrency (top) — FP8, MTP k3](charts/qwen3.8-27b-fp8-k3_range_ttft.svg)

<i>TTFT range: single request (bottom) to worst user at max concurrency (top) — FP8, MTP k3</i>

*Interpretation:* at 128K the first token takes 98.3 for a single request but up to 307.8 for the worst user under 3 requests — 68% of the loaded wait is queue+prefill stagger, the sharing cost the capacity tables price below.

## Capacity analysis

### Interactive chat (8K context)

Conversational assistant sessions: system prompt plus a few turns fit 8K. Both first-token wait and streaming speed matter. Thresholds: TTFT < 10s · speed >= 15 tok/s.

| Metric | @ 1 | @ 2 | @ 3 | @ 4 | @ 8 |
|---|---|---|---|---|---|
| TTFT worst user (s) | 3.00 | 6.05 | 9.48 | 12.5 *(exceeded)* | 25.6 *(exceeded)* |
| Per-user mean speed (tok/s) | 96.5 | 75.9 | 69.3 | 59.5 | 37.9 |

![Interactive chat (8K): per-user speed by concurrency; the dashed line marks the 15.0 tok/s use-case floor](charts/qwen3.8-27b-fp8-k3_uc_chat8_speed.svg)

<i>Interactive chat (8K): per-user speed by concurrency; the dashed line marks the 15.0 tok/s use-case floor</i>

![Interactive chat (8K): worst-user TTFT by concurrency; the dashed line marks the 10.0 s use-case bar](charts/qwen3.8-27b-fp8-k3_uc_chat8_ttft.svg)

<i>Interactive chat (8K): worst-user TTFT by concurrency; the dashed line marks the 10.0 s use-case bar</i>

**Capacity limit: ~3 concurrent requests (estimated between the measured 3 and 4 points)**

### Long-context assistant (RAG) (32K context)

Retrieval-augmented / large-prompt assistants at 32K context. Thresholds: TTFT < 10s · speed >= 15 tok/s.

| Metric | @ 1 | @ 2 | @ 3 | @ 4 | @ 8 |
|---|---|---|---|---|---|
| TTFT worst user (s) | 15.2 *(exceeded)* | 30.6 *(exceeded)* | 45.3 *(exceeded)* | 60.7 *(exceeded)* | 124.4 *(exceeded)* |
| Per-user mean speed (tok/s) | 93.2 | 56.6 | 39.1 | 27.7 | 15.0 |

![Long-context assistant (RAG) (32K): per-user speed by concurrency; the dashed line marks the 15.0 tok/s use-case floor](charts/qwen3.8-27b-fp8-k3_uc_assist32_speed.svg)

<i>Long-context assistant (RAG) (32K): per-user speed by concurrency; the dashed line marks the 15.0 tok/s use-case floor</i>

![Long-context assistant (RAG) (32K): worst-user TTFT by concurrency; the dashed line marks the 10.0 s use-case bar](charts/qwen3.8-27b-fp8-k3_uc_assist32_ttft.svg)

<i>Long-context assistant (RAG) (32K): worst-user TTFT by concurrency; the dashed line marks the 10.0 s use-case bar</i>

**Capacity limit: thresholds exceeded at concurrency 1 - not recommended**

### Document processing (batch) (128K context)

Offline summarization / extraction at the largest measured context. Turnaround matters, not first-token wait: the bar is streaming speed (and total throughput). Thresholds: speed >= 15 tok/s.

| Metric | @ 1 | @ 2 | @ 3 |
|---|---|---|---|
| TTFT worst user (s) | 98.3 | 198.4 | 307.8 |
| Per-user mean speed (tok/s) | 76.1 | 32.6 | 28.3 |

![Document processing (batch) (128K): per-user speed by concurrency; the dashed line marks the 15.0 tok/s use-case floor](charts/qwen3.8-27b-fp8-k3_uc_docmax_speed.svg)

<i>Document processing (batch) (128K): per-user speed by concurrency; the dashed line marks the 15.0 tok/s use-case floor</i>

**Capacity limit: 3 concurrent requests**

### KV pool (the whole-pool bound)

This boot exposed a KV pool of **398,363 tokens** (r287 serve.log). A session occupies ctx + 664 (output + scheduler slack), so the pool holds:

| Context | Pool capacity (sessions) | Measured green @ conc | c8 fully resident? |
|---|---|---|---|
| 1024 (1K) | 235 | 8 (green) | yes |
| 8192 (8K) | 44 | 8 (green) | yes |
| 32768 (32K) | 11 | 8 (green) | yes |
| 65536 (64K) | 6 | 6 (green) | marginal |
| 131072 (128K) | 3 | 3 (green) | no |

*Sessions are the whole-pool bound; `--max-num-seqs 64` bounds the running batch above it. TurboQuant dtypes multiply the pool up to 3.68x: see the [KV-cache dtype report](qwen3.8-27b-fp8-kv-cache-dtype.md).*

## Technical analysis

### Queue + prefill decomposition (derived)

At concurrency 1 the queue is empty, so solo TTFT is pure prefill. Under the barrier burst the added first-token wait — `ttft_mean(n) − ttft_mean(1)` — is the queue+prefill-share stagger the Nth user pays. Derived client-side; engine-internal queueing is not exported by this engine version. The x-axis keeps the canonical rung ladder up to the highest measured context — an empty slot marks a rung the concurrency measurements skip; no stagger exists there.

| Context | added wait @ n2 | @ n3 | @ n4 | @ n8 |
|---|---|---|---|---|
| 1024 (1K) | +0.1 s | +0.4 s | +0.3 s | +1.2 s |
| 8192 (8K) | +1.5 s | +4.1 s | +6.1 s | +13.3 s |
| 32768 (32K) | +10.4 s | +18.1 s | +26.0 s | +57.3 s |
| 65536 (64K) | +20.4 s | +39.0 s | +58.6 s | - |
| 131072 (128K) | +52.5 s | +104.8 s | - | - |

![Added first-token wait vs context length, one line per concurrency (derived queue+prefill stagger) — FP8, MTP k3](charts/qwen3.8-27b-fp8-k3_queue_ctx.svg)

<i>Added first-token wait vs context length, one line per concurrency (derived queue+prefill stagger) — FP8, MTP k3</i>

*Interpretation:* the loaded-request stagger grows from +1.2 s at 1K to +57.3 s at 32K (8 requests) — the context-carrying requests serialize behind each other's prefill.

### Per-user prefill speed

Rate at which input context is processed before the first token. Client-observed (ctx / TTFT at queue ~0); the engine-side device rate is higher — the client view includes chunk drain and the decode-transition tail. The single-request line spans **every measured context** (sweep plus solo faces); loaded lines cover the contexts the concurrency sweep measured.

| Context | prefill @ n1 (tok/s) | @ n4 | @ n8 |
|---|---|---|---|
| 1024 (1K) | 4719 | 1870 | 704 |
| 8192 (8K) | 2729 | 903 | 503 |
| 32768 (32K) | 2153 | 796 | 452 |
| 65536 (64K) | 1799 | 690 | - |
| 131072 (128K) | 1334 | - | - |

![Client-observed prefill rate vs context length, one line per concurrency — FP8, MTP k3](charts/qwen3.8-27b-fp8-k3_prefill.svg)

<i>Client-observed prefill rate vs context length, one line per concurrency — FP8, MTP k3</i>

*Interpretation:* prefill peaks at 4,719 tok/s (1K) and eases as context grows — chunked prefill batches more work per pass at length, trading first-token wait for decode-window protection.

### Inter-token latency

Time between consecutive streamed tokens — the smoothness of streaming. Solo p50 spans **39.1 ms** (1K) to 51.0 ms; the worst observed p99 is **64 ms** (128K). With MTP one chunk can carry multiple accepted tokens, so the perceived stream is smoother than the raw chunk gap.

![Inter-token latency vs context length (solo) — FP8, MTP k3](charts/qwen3.8-27b-fp8-k3_itl.svg)

<i>Inter-token latency vs context length (solo) — FP8, MTP k3</i>

### Scaling efficiency

Percentage of ideal linear scaling achieved as concurrency rises (100% = n× the concurrency-1 throughput with no per-user cost). Real efficiency is always lower — the accelerators are shared; high efficiency at your target concurrency signals headroom. The x-axis keeps the canonical rung ladder up to the highest measured context — an empty slot marks a rung the concurrency measurements skip.

![Scaling efficiency vs context length, one line per concurrency — FP8, MTP k3](charts/qwen3.8-27b-fp8-k3_eff_ctx.svg)

<i>Scaling efficiency vs context length, one line per concurrency — FP8, MTP k3</i>

*Interpretation:* efficiency holds at 49% at 1K but falls to 16% at 32K under 8 requests — high efficiency signals headroom; a sharp drop signals the accelerators are already saturated.

## Temperature analysis (MTP k3)

Higher sampling temperature lowers draft acceptance (tok/step falls), so decode speed drops as sampling sharpens — the certified probabilistic drafting keeps the target distribution correct at every temperature.

| Temp | TTFT (s) | Decode (tok/s) | Tok/step | ITL p50 (ms) | ITL p90 (ms) |
|---|---|---|---|---|---|
| 0.0 | 3.50 | 94.4 | 3.85 | 40.5 | 40.5 |
| 0.2 | 3.44 | 94.1 | 3.90 | 41.1 | 41.2 |
| 0.4 | 3.46 | 89.4 | 3.73 | 41.1 | 41.3 |
| 0.6 | 3.49 | 91.8 | 3.80 | 41.1 | 41.2 |
| 0.8 | 3.49 | 76.4 | 3.28 | 41.1 | 41.3 |
| 1.0 | 3.49 | 79.7 | 3.45 | 41.1 | 41.2 |

![Decode speed by sampling temperature — MTP k3](charts/qwen3.8-27b-fp8-k3_temp_decode.svg)

<i>Decode speed by sampling temperature — MTP k3</i>

*Interpretation:* decode falls 16% from t0.0 (94.4 tok/s, 3.85 tok/step) to t1.0 (79.7 tok/s, 3.45 tok/step) — hotter sampling lowers draft acceptance, so fewer speculative tokens ride each step; the target distribution stays exact at every temperature.

### Temperature 0.0 vs 1.0 (per context)

![Solo decode speed t0.0 vs t1.0 — FP8, MTP k3](charts/qwen3.8-27b-fp8-k3_temp_cmp.svg)

<i>Solo decode speed t0.0 vs t1.0 — FP8, MTP k3</i>

## Results — detail tables

### Context sweep (solo, temperature 0.0)

| Context | TTFT (s) | TTFT warm (s) | Prefill (tok/s) | Decode (tok/s) | Tok/step | ITL p50 (ms) | ITL p90 (ms) | ITL p99 (ms) | Decode @ t1.0 (tok/s) |
|---|---|---|---|---|---|---|---|---|---|
| 1024 (1K) | 8.07 | 0.66 | 127 | 93.8 | 3.87 | 39.7 | 39.9 | 64.4 | 92.8 |
| 8192 (8K) | 4.33 | 0.77 | 1,891 | 93.0 | 3.80 | 40.5 | 40.5 | 59.2 | 78.6 |
| 32768 (32K) | 16.29 | 1.43 | 2,012 | 91.4 | 3.90 | 42.7 | 42.8 | 52.7 | 83.5 |
| 65536 (64K) | 38.97 | 1.62 | 1,682 | 85.4 | 3.90 | 45.7 | 45.7 | 49.4 | 77.4 |
| 131072 (128K) | 105.73 | 2.64 | 1,240 | 74.4 | 3.77 | 51.4 | 51.6 | 65.4 | 54.3 |

### Concurrency sweep — 1024 (1K) context (temperature 0.0)

| Concurrency | TTFT mean (s) | TTFT max (s) | Per-user mean (tok/s) | Per-user worst (tok/s) | Aggregate (tok/s) | Scaling eff. | ITL p50 med (ms) | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.22 | 0.22 | 99.2 | 99.2 | 96 | 100% | 39.1 | 39.3 |
| 2 | 0.34 | 0.46 | 76.8 | 66.9 | 131 | 68% | 41.0 | 41.3 |
| 3 | 0.61 | 0.81 | 76.5 | 62.7 | 184 | 64% | 43.1 | 43.4 |
| 4 | 0.55 | 0.66 | 70.0 | 44.4 | 169 | 44% | 45.8 | 46.1 |
| 8 | 1.45 | 1.63 | 61.2 | 50.7 | 376 | 49% | 56.1 | 59.1 |

### Concurrency sweep — 8192 (8K) context (temperature 0.0)

| Concurrency | TTFT mean (s) | TTFT max (s) | Per-user mean (tok/s) | Per-user worst (tok/s) | Aggregate (tok/s) | Scaling eff. | ITL p50 med (ms) | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | 3.00 | 3.00 | 96.5 | 96.5 | 65 | 100% | 40.4 | 40.5 |
| 2 | 4.52 | 6.05 | 75.9 | 61.9 | 94 | 72% | 43.5 | 43.6 |
| 3 | 7.09 | 9.48 | 69.3 | 44.2 | 109 | 56% | 46.2 | 46.3 |
| 4 | 9.07 | 12.5 | 59.5 | 32.2 | 111 | 43% | 48.9 | 49.1 |
| 8 | 16.3 | 25.6 | 37.9 | 19.0 | 136 | 26% | 61.2 | 61.5 |

### Concurrency sweep — 32768 (32K) context (temperature 0.0)

| Concurrency | TTFT mean (s) | TTFT max (s) | Per-user mean (tok/s) | Per-user worst (tok/s) | Aggregate (tok/s) | Scaling eff. | ITL p50 med (ms) | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | 15.2 | 15.2 | 93.2 | 93.2 | 28 | 100% | 42.6 | 42.6 |
| 2 | 25.6 | 30.6 | 56.6 | 34.6 | 31 | 57% | 47.6 | 47.9 |
| 3 | 33.3 | 45.3 | 39.1 | 17.5 | 33 | 40% | 52.5 | 54.5 |
| 4 | 41.2 | 60.7 | 27.7 | 12.2 | 33 | 30% | 57.1 | 82.6 |
| 8 | 72.5 | 124.4 | 15.0 | 5.1 | 35 | 16% | 77.2 | 3607.1 |

### Concurrency sweep — 65536 (64K) context (temperature 0.0)

| Concurrency | TTFT mean (s) | TTFT max (s) | Per-user mean (tok/s) | Per-user worst (tok/s) | Aggregate (tok/s) | Scaling eff. | ITL p50 med (ms) | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | 36.4 | 36.4 | 84.5 | 84.5 | 14 | 100% | 45.4 | 45.5 |
| 2 | 56.9 | 73.1 | 41.1 | 14.8 | 15 | 53% | 53.1 | 53.8 |
| 3 | 75.5 | 110.6 | 27.7 | 7.6 | 15 | 36% | 61.0 | 3296.2 |
| 4 | 95.0 | 149.7 | 19.9 | 5.1 | 15 | 27% | 68.0 | 4124.9 |
| 6 | 135.3 | 237.9 | 17.4 | 3.6 | 15 | 18% | 78.6 | 4452.0 |

### Concurrency sweep — 131072 (128K) context (temperature 0.0)

| Concurrency | TTFT mean (s) | TTFT max (s) | Per-user mean (tok/s) | Per-user worst (tok/s) | Aggregate (tok/s) | Scaling eff. | ITL p50 med (ms) | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | 98.3 | 98.3 | 76.1 | 76.1 | 6 | 100% | 51.0 | 51.0 |
| 2 | 150.8 | 198.4 | 32.6 | 5.6 | 6 | 51% | 64.1 | 86.8 |
| 3 | 203.1 | 307.8 | 28.3 | 5.4 | 6 | 34% | 64.1 | 3476.8 |

*Scaling eff. = aggregate / (n x aggregate-at-1): 100% = perfect linear scaling. ITL p50 med = median of per-request p50s; ITL p90 max = worst user. Aggregate is wall-clock (n x 600 tokens / wall) and includes the slowest-user tail.*

## Configuration (copy & run on your own hardware)

### Validated invocation (skin-law corrected)

```bash
# image vllm-arc:v0.30.0-b70-cert31 ; 2026-11-30 ; TP2 on 2x Arc Pro B70 ; reproduce on vllm-arc:v0.30.0-b70-cert32 (byte-identical default posture)
ARC_IMAGE=vllm-arc:v0.30.0-b70-cert32 ARC_NAME=arc-b70 \
  ARC_MODEL=/models/qwen3.8-27b-fp8 ARC_SERVED=qwen3.8-27b-fp8 ARC_GRAPH=1 ARC_LMC=1 ARC_FP8=1 ARC_SPEC=3 \
  bash serve_arc_b70.sh     # tools/serve_arc_b70.sh in this repo
```

The wrapper is the audited source of truth (banked posture echo: `qf3/posture.txt`). What it expands to:

```bash
# 1) container boot layer  [serve_arc_b70.sh:310-328]
docker run -d --name arc-b70 \
  --label arc_skin=__qwen_default__ \
  --privileged --network host --ipc host \
  --shm-size 16g \              # close-out F: 64 GB-RAM hosts
  -v /models/qwen3.8-27b-fp8:/models/target:ro \
  -v <repo>/assets/chat_template_qwen38_high.jinja:/root/chat_template_qwen38_high.jinja:ro \
  -v /root/build/neo_cache:/root/.neo_cache -v /root/build/triton_cache:/root/.triton_cache \
  -v /root/build/inductor_cache:/root/.inductor_cache \
  -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  --entrypoint /bin/bash vllm-arc:v0.30.0-b70-cert32 -c 'sleep infinity'

# 2) engine layer (docker exec)  [serve_arc_b70.sh:472-547]
export PYTHONHASHSEED=0 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=300 ZE_AFFINITY_MASK=0,1
export CCL_ENABLE_SYCL_KERNELS=1 CCL_ZE_IPC_EXCHANGE=pidfd CCL_TOPO_P2P_ACCESS=1
export CCL_TOPO_FABRIC_VERTEX_CONNECTION_CHECK=0 CCL_SYCL_ALLGATHERV_SMALL_THRESHOLD=131072
export CCL_SYCL_ALLGATHERV_SCALEOUT_THRESHOLD=1048576 CCL_SYCL_ALLGATHERV_TMP_BUF=0 CCL_SYCL_ALLREDUCE_TMP_BUF=0
export ARC_TRACE_FLIP=1 VLLM_XPU_ENABLE_XPU_GRAPH=1   # decode-only XPU graphs
export CCL_SYCL_ALLREDUCE_FP8=1                    # the quantized-AR layer
export LMCACHE_USE_EXPERIMENTAL_API=True LMCACHE_MAX_LOCAL_CPU_SIZE=16 LMCACHE_LOCAL_CPU=True
export LMCACHE_EVICT_POLICY=lr_u LMCACHE_CHUNK_SIZE=1024 LMCACHE_SAVE_DECODE_CACHE=True
export LMCACHE_MIN_RETRIEVE_TOKENS=1024 LMCACHE_LOG_LEVEL=INFO LMCACHE_DISABLE_PINNED_MEMORY=1
export LMCACHE_TRACK_USAGE=false                   # close-out F: 16 GB CPU tier
exec vllm serve --model /models/target \
  --served-model-name qwen3.8-27b-fp8 --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.8 --max-model-len 262144 \
  --max-num-batched-tokens 8192 --max-num-seqs 64 --block-size 64 \
  --dtype float16   \
  --kv-cache-dtype fp8_e4m3 \
  --mamba-ssm-cache-dtype float16 --mamba-cache-mode=align \
  --enable-prefix-caching --trust-remote-code \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder --enable-auto-tool-choice \
  --chat-template /root/chat_template_qwen38_high.jinja \   # OpenAI reasoning_effort compat
  --no-disable-hybrid-kv-cache-manager \
  --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both","kv_connector_extra_config":{"use_native":true,"lmcache.extra_config":{"mamba_pool_ratio":2}},"engine_id":"arc-p40"}' \
  --compilation-config '{"mode":"none","cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1..320]}' \   # 64-size discipline, see wrapper
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"draft_sample_method":"probabilistic"}' \
  --port 8000
```

## Test parameters

- Context lengths: 1K, 8K, 32K, 64K, 128K tokens (prompt + template) — the full ladder this report covers, annex rungs included. Solo faces: concurrency 1, 600 output tokens, `ignore_eos`.
- Concurrency sweeps: 1/2/3/4/8 at contexts 1K, 8K, 32K, 64K, 128K — barrier-started simultaneous requests, 600 output tokens each, temperature 0.0, plus one temperature-1.0 solo face per context.
- Temperature sweep (MTP acceptance): 0.0, 0.2, 0.4, 0.6, 0.8, 1.0 at 8K context.
- Prompts: seeded random-token contexts, unique per face and per request slot (`p138_face.py` / `p139_conc.py`, tag-seeded) — every GOLD face is a cold prefill (no prefix-cache hits); the WARM twins are the byte-identical re-sends that measure the prefix-cached path (hit-proved by the /metrics counter deltas banked in each face JSON).
- Client-side timing on the rig loopback; TTFT includes the full engine prefill window (at c=1 queue wait ~0; at c=N the TTFT spread IS the queue+prefill stagger).

## Notes

- Per-user speed = output tokens / decode window (spec-decode aware; with MTP one stream chunk carries multiple accepted tokens). Aggregate = n x 600 tokens / wall clock.
- The r240b 1K t0.0 face runs first after the boot warmup at a cold spec-verify batch shape — its acceptance (2.8 tok/step) sits below the family norm (3.8 at 8K); the 8K/32K faces are the steady reference. Temperature comparisons are within-harness (r240 sweep vs r240b faces, both reported).
- Prefill rate is the client-observed ctx/TTFT; the engine-side device rate (P6.36 decomposition) is ~2.1–2.9k tok/s at fp8 — the client view includes chunk drain and the decode-transition tail.
- Metric definitions, UX bands, use-case thresholds and the honest-limits statement: [METHODOLOGY.md](METHODOLOGY.md).
- Banks: `results/2026-11-29-p649-r287-complete/` (r287, the completion bank: solo gold + warm twins, per-boot master env census), `results/2026-11-24-p647-r240-reports/` (r240 solo + temperature faces), `results/2026-11-30-p649-r288-conc-gemma/`, `results/2026-11-30-p649-r290-conc-qwen/` (the conc-completion battery: the conc grids — gemma half r288, qwen half r290) plus the superseded cert28 conc banks `results/2026-11-24-p647-r240b-conc/`, `results/2026-11-25-p647-r241-mxkv-lmcfree/` (historical record); tools `tools/ar/p138/p138_face.py`, `tools/ar/p139/p139_conc.py`.
