# Qwen3.8-27B on 2x Intel Arc Pro B70 — MXFP8, MTP k3

| Field | Value |
|---|---|
| Organization | Qwen (Alibaba) |
| Parameters | 27B dense hybrid-GDN (+MTP head) |
| Precision | MXFP8 (online, bf16 base checkpoint) |
| Accelerators | 2x Intel Arc Pro B70 (BMG-G31, 32 GB each, 64 GB total), TP2 |
| Host RAM | 64 GB (close-out F posture: --shm-size 16g, 16 GB LMCache CPU tier) |
| Engine | vLLM v0.30.0 — vllm-arc fork, image v0.30.0-b70-cert32 — the certified release; every default-posture face unchanged on it (capture provenance below), XPU graphs |
| KV cache dtype | fp8_e4m3 |
| Speculative decoding | MTP k3, probabilistic drafting |
| Max model len | 262144 |
| KV pool (this boot) | 306,494 tokens (r287 serve.log) |
| Date | 2026-11-30 |
| Cell outcome | FACES_OK |

## Executive summary

Infrastructure decisions require real performance data. This report measures user-facing performance — how many concurrent requests the configuration supports at a given context length before streaming speed or first-token wait degrade below the user-experience bands.

This benchmark evaluates **Qwen3.8-27B** (Qwen (Alibaba); 27B parameters, dense hybrid-GDN) running **MXFP8 (online, bf16 base checkpoint)** on **2x Intel Arc Pro B70** (32 GB each, TP2) — the online-MXFP8 lane.

Test parameters: context lengths 1K–128K tokens; concurrency 1–8; 600 output tokens per request; unique seeded-random prompts (cold prefill, no prefix-cache hits); MTP k3 (probabilistic drafting); KV cache `fp8_e4m3`; temperature 0.0 with paired 1.0 faces.

| Metric | Result |
|---|---|
| Generation speed, single request | 72.4 tok/s (1K) → 68.7 tok/s (128K) |
| TTFT, single request | 8.28 (1K) → 110.6 (128K) |
| TTFT warm (prefix-cached twin) | 0.64 (1K) → 2.67 (128K) — re-sent byte-identical prompts, cache-hit-proved |
| Peak per-user speed (solo) | **81.1 tok/s** @ 32K ctx (**very fast**) |
| Peak system throughput | **373 tok/s** @ 8 concurrent, 1K ctx — ≈ 1.34 M tokens/hour |
| Throughput scaling (1 → 8, 1K ctx) | 4.3x (54% of ideal linear) |
| Interactive chat capacity (8K) | ~2 concurrent requests (estimated between the measured 2 and 3 points) |
| Long-context assistant (RAG) capacity (32K) | thresholds exceeded at concurrency 1 - not recommended |
| Document processing (batch) capacity (128K) | 2 concurrent requests |
| Success rate | **100.0%** across 83 requests (32 faces green) |

> Every concurrent request models one user session holding a full generation (prompt prefill + 600 streamed tokens), barrier-started together — the worst-case burst. Interactive sessions idle between turns, so sustained user counts run well below request concurrency. Full definitions: [METHODOLOGY.md](METHODOLOGY.md).

## Use case guidance

The table maps this configuration to common deployment scenarios. Capacity limits are where TTFT or streaming speed fall below the accepted thresholds for a comfortable user experience (the band edges of the UX classification below).

| Use case | Context | Thresholds | Capacity |
|---|---|---|---|
| Interactive chat | 8K | TTFT < 10s · speed >= 15 tok/s | ~2 concurrent requests (estimated between the measured 2 and 3 points) |
| Long-context assistant (RAG) | 32K | TTFT < 10s · speed >= 15 tok/s | thresholds exceeded at concurrency 1 - not recommended |
| Document processing (batch) | 128K | speed >= 15 tok/s | 2 concurrent requests |

The limits are conservative: past them the system keeps serving with slower response times that may still be acceptable for your workload.

## System throughput

Aggregate token generation across all concurrent requests (output tokens only; prefill excluded). Measured as n × 600 / wall — the wall includes the barrier start and the slowest-user tail, so it is the honest saturated-burst number.

| Condition | Aggregate throughput |
|---|---|
| Peak (1K, 8 req) | 373 tok/s |
| 8K ctx, 4 req | 103 tok/s |
| 8K ctx, 8 req | 118 tok/s |
| 32K ctx, 4 req | 32 tok/s |
| 32K ctx, 8 req | 31 tok/s |

At the peak point this configuration produces approximately **1.34 M tokens/hour** — the number that matters for batch workloads (document processing, synthetic-data generation, offline analysis).

![Aggregate throughput vs context length, one line per concurrency — MXFP8, MTP k3](charts/qwen3.8-27b-mxfp8-k3_agg_ctx.svg)

<i>Aggregate throughput vs context length, one line per concurrency — MXFP8, MTP k3</i>

*Interpretation:* throughput peaks at 373 tok/s (8 requests, 1K); at 128K the heaviest measured load (2 requests) yields 5 tok/s (1% of peak) — long-context KV residency shrinks the resident batch. Batch workloads should batch short and parallel; long-context work is bound by KV residency, not compute.

## Per-user generation speed

The streaming rate each user experiences. As concurrency rises, per-user speed falls because the accelerators are shared; with MTP, multiple accepted tokens ride one stream chunk (spec-aware accounting).

| Context | Solo (tok/s) | class | Best @ conc (tok/s) | @ conc 8 (tok/s) | class |
|---|---|---|---|---|---|
| 1024 (1K) | 72.4 | **very fast** | 89.9 | 53.9 | **very fast** |
| 8192 (8K) | 80.2 | **very fast** | 83.1 | 33.3 | fast |
| 32768 (32K) | 81.1 | **very fast** | 79.6 | 16.2 | acceptable |
| 65536 (64K) | 74.7 | **very fast** | 58.7 | - | - |
| 131072 (128K) | 68.7 | **very fast** | 68.1 | - | - |

### How fast is this?

| Speed | User experience |
|---|---|
| < 15 tok/s | Slow - may be slower than reading speed |
| 15-25 tok/s | Acceptable - keeps pace with reading |
| 25-50 tok/s | Fast - exceeds reading speed |
| >= 50 tok/s | Very fast - text appears nearly instantly |

Solo speed spans **68.7–81.1 tok/s** (128K to 32K context); at concurrency 8 the floor is 16.2 tok/s (32K ctx).

![Per-user decode speed vs context length (solo) — MXFP8, MTP k3](charts/qwen3.8-27b-mxfp8-k3_decode.svg)

<i>Per-user decode speed vs context length (solo) — MXFP8, MTP k3</i>

![Per-user speed vs context length, one line per concurrency — MXFP8, MTP k3](charts/qwen3.8-27b-mxfp8-k3_speed_ctx.svg)

<i>Per-user speed vs context length, one line per concurrency — MXFP8, MTP k3</i>

![Per-user speed range: the band every deployment concurrency lands in — MXFP8, MTP k3](charts/qwen3.8-27b-mxfp8-k3_range_speed.svg)

<i>Per-user speed range: the band every deployment concurrency lands in — MXFP8, MTP k3</i>

*Interpretation:* at 128K the band tops at 68.1 tok/s for a single request while 2 requests share down to 30.5 tok/s (45% of the band top); at 8K the spread is 33.3-83.1 tok/s — every concurrency you deploy lands between the band edges; the bands below classify the streaming feel.

## Time to first token

Time from request submission to the first streamed token — the primary responsiveness metric. Client-side on the rig loopback, it decomposes into queue wait (rising with concurrency) and prefill (rising with context); the technical analysis below separates the two.

| Context | Solo (s) | class | Warm (s) | proof | @ conc 8 mean (s) | @ conc 8 worst (s) | class |
|---|---|---|---|---|---|---|---|
| 1024 (1K) | 8.28 | slow | 0.64 | hit | 1.09 | 1.22 | responsive |
| 8192 (8K) | 4.09 | noticeable | 0.83 | hit | 18.0 | 28.2 | frustrating |
| 32768 (32K) | 17.6 | frustrating | 1.14 | hit | 79.4 | 146.9 | frustrating |
| 65536 (64K) | 41.5 | frustrating | 1.64 | hit | - | - | - |
| 131072 (128K) | 110.6 | frustrating | 2.67 | hit | - | - | - |

### How responsive is this?

| TTFT | User experience |
|---|---|
| < 0.5 s | Feels instant |
| 0.5-2 s | Feels responsive |
| 2-5 s | Noticeable but still acceptable |
| 5-10 s | Feels slow; acceptable at higher context |
| > 10 s | Can be frustrating; users may retry or abandon |

> **Caching note — measured.** Every cold face uses a unique seeded-random prompt (a deliberate full prefill, the worst case); the **Warm** column is its byte-identical re-send on the same boot — TTFT with the prompt KV served from the prefix cache, the production incremental-conversation path. The `proof` column is the face's own /metrics counter delta (`hit` = cached tokens served, banked in every face JSON).

![TTFT vs context length (solo) — MXFP8, MTP k3 — gold cold; warm = the byte-identical prefix-cached re-send](charts/qwen3.8-27b-mxfp8-k3_ttft.svg)

<i>TTFT vs context length (solo) — MXFP8, MTP k3 — gold cold; warm = the byte-identical prefix-cached re-send</i>

![TTFT vs context length, one line per concurrency — MXFP8, MTP k3](charts/qwen3.8-27b-mxfp8-k3_ttft_ctx.svg)

<i>TTFT vs context length, one line per concurrency — MXFP8, MTP k3</i>

![TTFT range: single request (bottom) to worst user at max concurrency (top) — MXFP8, MTP k3](charts/qwen3.8-27b-mxfp8-k3_range_ttft.svg)

<i>TTFT range: single request (bottom) to worst user at max concurrency (top) — MXFP8, MTP k3</i>

*Interpretation:* at 128K the first token takes 103.1 for a single request but up to 207.6 for the worst user under 2 requests — 50% of the loaded wait is queue+prefill stagger, the sharing cost the capacity tables price below.

## Capacity analysis

### Interactive chat (8K context)

Conversational assistant sessions: system prompt plus a few turns fit 8K. Both first-token wait and streaming speed matter. Thresholds: TTFT < 10s · speed >= 15 tok/s.

| Metric | @ 1 | @ 2 | @ 3 | @ 4 | @ 8 |
|---|---|---|---|---|---|
| TTFT worst user (s) | 3.36 | 7.01 | 10.3 *(exceeded)* | 13.9 *(exceeded)* | 28.2 *(exceeded)* |
| Per-user mean speed (tok/s) | 83.1 | 60.9 | 55.9 | 51.3 | 33.3 |

![Interactive chat (8K): per-user speed by concurrency; the dashed line marks the 15.0 tok/s use-case floor](charts/qwen3.8-27b-mxfp8-k3_uc_chat8_speed.svg)

<i>Interactive chat (8K): per-user speed by concurrency; the dashed line marks the 15.0 tok/s use-case floor</i>

![Interactive chat (8K): worst-user TTFT by concurrency; the dashed line marks the 10.0 s use-case bar](charts/qwen3.8-27b-mxfp8-k3_uc_chat8_ttft.svg)

<i>Interactive chat (8K): worst-user TTFT by concurrency; the dashed line marks the 10.0 s use-case bar</i>

**Capacity limit: ~2 concurrent requests (estimated between the measured 2 and 3 points)**

### Long-context assistant (RAG) (32K context)

Retrieval-augmented / large-prompt assistants at 32K context. Thresholds: TTFT < 10s · speed >= 15 tok/s.

| Metric | @ 1 | @ 2 | @ 3 | @ 4 | @ 8 |
|---|---|---|---|---|---|
| TTFT worst user (s) | 16.5 *(exceeded)* | 32.7 *(exceeded)* | 49.1 *(exceeded)* | 65.5 *(exceeded)* | 146.9 *(exceeded)* |
| Per-user mean speed (tok/s) | 79.6 | 49.4 | 35.7 | 28.0 | 16.2 |

![Long-context assistant (RAG) (32K): per-user speed by concurrency; the dashed line marks the 15.0 tok/s use-case floor](charts/qwen3.8-27b-mxfp8-k3_uc_assist32_speed.svg)

<i>Long-context assistant (RAG) (32K): per-user speed by concurrency; the dashed line marks the 15.0 tok/s use-case floor</i>

![Long-context assistant (RAG) (32K): worst-user TTFT by concurrency; the dashed line marks the 10.0 s use-case bar](charts/qwen3.8-27b-mxfp8-k3_uc_assist32_ttft.svg)

<i>Long-context assistant (RAG) (32K): worst-user TTFT by concurrency; the dashed line marks the 10.0 s use-case bar</i>

**Capacity limit: thresholds exceeded at concurrency 1 - not recommended**

### Document processing (batch) (128K context)

Offline summarization / extraction at the largest measured context. Turnaround matters, not first-token wait: the bar is streaming speed (and total throughput). Thresholds: speed >= 15 tok/s.

| Metric | @ 1 | @ 2 |
|---|---|---|
| TTFT worst user (s) | 103.1 | 207.6 |
| Per-user mean speed (tok/s) | 68.1 | 30.5 |

![Document processing (batch) (128K): per-user speed by concurrency; the dashed line marks the 15.0 tok/s use-case floor](charts/qwen3.8-27b-mxfp8-k3_uc_docmax_speed.svg)

<i>Document processing (batch) (128K): per-user speed by concurrency; the dashed line marks the 15.0 tok/s use-case floor</i>

**Capacity limit: 2 concurrent requests**

### KV pool (the whole-pool bound)

This boot exposed a KV pool of **306,494 tokens** (r287 serve.log). A session occupies ctx + 664 (output + scheduler slack), so the pool holds:

| Context | Pool capacity (sessions) | Measured green @ conc | c8 fully resident? |
|---|---|---|---|
| 1024 (1K) | 181 | 8 (green) | yes |
| 8192 (8K) | 34 | 8 (green) | yes |
| 32768 (32K) | 9 | 8 (green) | yes |
| 65536 (64K) | 4 | 4 (green) | marginal |
| 131072 (128K) | 2 | 2 (green) | no |

*Sessions are the whole-pool bound; `--max-num-seqs 64` bounds the running batch above it. TurboQuant dtypes multiply the pool up to 3.68x: see the [KV-cache dtype report](qwen3.8-27b-fp8-kv-cache-dtype.md).*

## Technical analysis

### Queue + prefill decomposition (derived)

At concurrency 1 the queue is empty, so solo TTFT is pure prefill. Under the barrier burst the added first-token wait — `ttft_mean(n) − ttft_mean(1)` — is the queue+prefill-share stagger the Nth user pays. Derived client-side; engine-internal queueing is not exported by this engine version. The x-axis keeps the canonical rung ladder up to the highest measured context — an empty slot marks a rung the concurrency measurements skip; no stagger exists there.

| Context | added wait @ n2 | @ n3 | @ n4 | @ n8 |
|---|---|---|---|---|
| 1024 (1K) | +0.1 s | +0.3 s | +0.3 s | +0.8 s |
| 8192 (8K) | +1.8 s | +4.4 s | +6.7 s | +14.6 s |
| 32768 (32K) | +10.9 s | +19.7 s | +28.0 s | +62.8 s |
| 65536 (64K) | +21.5 s | +41.4 s | +62.0 s | - |
| 131072 (128K) | +54.9 s | - | - | - |

![Added first-token wait vs context length, one line per concurrency (derived queue+prefill stagger) — MXFP8, MTP k3](charts/qwen3.8-27b-mxfp8-k3_queue_ctx.svg)

<i>Added first-token wait vs context length, one line per concurrency (derived queue+prefill stagger) — MXFP8, MTP k3</i>

*Interpretation:* the loaded-request stagger grows from +0.8 s at 1K to +62.8 s at 32K (8 requests) — the context-carrying requests serialize behind each other's prefill.

### Per-user prefill speed

Rate at which input context is processed before the first token. Client-observed (ctx / TTFT at queue ~0); the engine-side device rate is higher — the client view includes chunk drain and the decode-transition tail. The single-request line spans **every measured context** (sweep plus solo faces); loaded lines cover the contexts the concurrency sweep measured.

| Context | prefill @ n1 (tok/s) | @ n4 | @ n8 |
|---|---|---|---|
| 1024 (1K) | 4021 | 1768 | 936 |
| 8192 (8K) | 2437 | 814 | 455 |
| 32768 (32K) | 1984 | 736 | 413 |
| 65536 (64K) | 1688 | 650 | - |
| 131072 (128K) | 1271 | - | - |

![Client-observed prefill rate vs context length, one line per concurrency — MXFP8, MTP k3](charts/qwen3.8-27b-mxfp8-k3_prefill.svg)

<i>Client-observed prefill rate vs context length, one line per concurrency — MXFP8, MTP k3</i>

*Interpretation:* prefill peaks at 4,021 tok/s (1K) and eases as context grows — chunked prefill batches more work per pass at length, trading first-token wait for decode-window protection.

### Inter-token latency

Time between consecutive streamed tokens — the smoothness of streaming. Solo p50 spans **44.0 ms** (1K) to 55.9 ms; the worst observed p99 is **84 ms** (128K). With MTP one chunk can carry multiple accepted tokens, so the perceived stream is smoother than the raw chunk gap.

![Inter-token latency vs context length (solo) — MXFP8, MTP k3](charts/qwen3.8-27b-mxfp8-k3_itl.svg)

<i>Inter-token latency vs context length (solo) — MXFP8, MTP k3</i>

### Scaling efficiency

Percentage of ideal linear scaling achieved as concurrency rises (100% = n× the concurrency-1 throughput with no per-user cost). Real efficiency is always lower — the accelerators are shared; high efficiency at your target concurrency signals headroom. The x-axis keeps the canonical rung ladder up to the highest measured context — an empty slot marks a rung the concurrency measurements skip.

![Scaling efficiency vs context length, one line per concurrency — MXFP8, MTP k3](charts/qwen3.8-27b-mxfp8-k3_eff_ctx.svg)

<i>Scaling efficiency vs context length, one line per concurrency — MXFP8, MTP k3</i>

*Interpretation:* efficiency holds at 54% at 1K but falls to 15% at 32K under 8 requests — high efficiency signals headroom; a sharp drop signals the accelerators are already saturated.

## Temperature analysis (MTP k3)

Higher sampling temperature lowers draft acceptance (tok/step falls), so decode speed drops as sampling sharpens — the certified probabilistic drafting keeps the target distribution correct at every temperature.

| Temp | TTFT (s) | Decode (tok/s) | Tok/step | ITL p50 (ms) | ITL p90 (ms) |
|---|---|---|---|---|---|
| 0.0 | 3.84 | 76.0 | 3.47 | 45.4 | 45.5 |
| 0.2 | 3.83 | 80.9 | 3.75 | 46.1 | 46.1 |
| 0.4 | 3.81 | 84.0 | 3.90 | 46.0 | 46.1 |
| 0.6 | 3.83 | 84.6 | 3.92 | 46.1 | 46.1 |
| 0.8 | 3.84 | 57.4 | 2.65 | 46.1 | 46.1 |
| 1.0 | 3.85 | 82.0 | 3.82 | 46.0 | 46.1 |

![Decode speed by sampling temperature — MTP k3](charts/qwen3.8-27b-mxfp8-k3_temp_decode.svg)

<i>Decode speed by sampling temperature — MTP k3</i>

*Interpretation:* decode falls -8% from t0.0 (76.0 tok/s, 3.47 tok/step) to t1.0 (82.0 tok/s, 3.82 tok/step) — hotter sampling lowers draft acceptance, so fewer speculative tokens ride each step; the target distribution stays exact at every temperature.

### Temperature 0.0 vs 1.0 (per context)

![Solo decode speed t0.0 vs t1.0 — MXFP8, MTP k3](charts/qwen3.8-27b-mxfp8-k3_temp_cmp.svg)

<i>Solo decode speed t0.0 vs t1.0 — MXFP8, MTP k3</i>

## Results — detail tables

### Context sweep (solo, temperature 0.0)

| Context | TTFT (s) | TTFT warm (s) | Prefill (tok/s) | Decode (tok/s) | Tok/step | ITL p50 (ms) | ITL p90 (ms) | ITL p99 (ms) | Decode @ t1.0 (tok/s) |
|---|---|---|---|---|---|---|---|---|---|
| 1024 (1K) | 8.28 | 0.64 | 124 | 72.4 | 3.23 | 44.6 | 44.9 | 57.3 | 78.8 |
| 8192 (8K) | 4.09 | 0.83 | 2,001 | 80.2 | 3.66 | 45.4 | 45.5 | 47.7 | 82.7 |
| 32768 (32K) | 17.62 | 1.14 | 1,860 | 81.1 | 3.85 | 47.7 | 47.7 | 49.9 | 74.4 |
| 65536 (64K) | 41.48 | 1.64 | 1,580 | 74.7 | 3.77 | 50.6 | 50.7 | 52.8 | 59.1 |
| 131072 (128K) | 110.62 | 2.67 | 1,185 | 68.7 | 3.82 | 56.4 | 56.6 | 70.0 | 55.5 |

### Concurrency sweep — 1024 (1K) context (temperature 0.0)

| Concurrency | TTFT mean (s) | TTFT max (s) | Per-user mean (tok/s) | Per-user worst (tok/s) | Aggregate (tok/s) | Scaling eff. | ITL p50 med (ms) | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.25 | 0.25 | 89.9 | 89.9 | 87 | 100% | 44.0 | 44.2 |
| 2 | 0.34 | 0.46 | 74.9 | 67.3 | 128 | 74% | 46.1 | 46.3 |
| 3 | 0.53 | 0.69 | 62.1 | 56.7 | 160 | 61% | 50.2 | 50.6 |
| 4 | 0.58 | 0.70 | 67.4 | 66.0 | 245 | 71% | 53.0 | 53.6 |
| 8 | 1.09 | 1.22 | 53.9 | 48.1 | 373 | 54% | 66.0 | 66.8 |

### Concurrency sweep — 8192 (8K) context (temperature 0.0)

| Concurrency | TTFT mean (s) | TTFT max (s) | Per-user mean (tok/s) | Per-user worst (tok/s) | Aggregate (tok/s) | Scaling eff. | ITL p50 med (ms) | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | 3.36 | 3.36 | 83.1 | 83.1 | 57 | 100% | 45.3 | 45.4 |
| 2 | 5.19 | 7.01 | 60.9 | 54.0 | 76 | 67% | 48.6 | 48.7 |
| 3 | 7.77 | 10.3 | 55.9 | 37.8 | 90 | 53% | 53.3 | 53.5 |
| 4 | 10.1 | 13.9 | 51.3 | 31.9 | 103 | 45% | 56.0 | 56.2 |
| 8 | 18.0 | 28.2 | 33.3 | 16.1 | 118 | 26% | 70.9 | 71.2 |

### Concurrency sweep — 32768 (32K) context (temperature 0.0)

| Concurrency | TTFT mean (s) | TTFT max (s) | Per-user mean (tok/s) | Per-user worst (tok/s) | Aggregate (tok/s) | Scaling eff. | ITL p50 med (ms) | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | 16.5 | 16.5 | 79.6 | 79.6 | 25 | 100% | 47.5 | 47.6 |
| 2 | 27.4 | 32.7 | 49.4 | 32.1 | 29 | 58% | 52.7 | 53.0 |
| 3 | 36.2 | 49.1 | 35.7 | 16.8 | 30 | 40% | 59.7 | 62.4 |
| 4 | 44.5 | 65.5 | 28.0 | 11.3 | 32 | 32% | 63.9 | 87.8 |
| 8 | 79.4 | 146.9 | 16.2 | 4.7 | 31 | 15% | 83.3 | 3719.6 |

### Concurrency sweep — 65536 (64K) context (temperature 0.0)

| Concurrency | TTFT mean (s) | TTFT max (s) | Per-user mean (tok/s) | Per-user worst (tok/s) | Aggregate (tok/s) | Scaling eff. | ITL p50 med (ms) | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | 38.8 | 38.8 | 58.7 | 58.7 | 12 | 100% | 50.3 | 50.4 |
| 2 | 60.3 | 77.5 | 38.2 | 13.8 | 14 | 56% | 58.1 | 60.0 |
| 3 | 80.2 | 117.4 | 24.1 | 7.2 | 14 | 38% | 68.1 | 3571.9 |
| 4 | 100.8 | 158.5 | 18.9 | 4.8 | 14 | 29% | 74.8 | 4381.5 |

### Concurrency sweep — 131072 (128K) context (temperature 0.0)

| Concurrency | TTFT mean (s) | TTFT max (s) | Per-user mean (tok/s) | Per-user worst (tok/s) | Aggregate (tok/s) | Scaling eff. | ITL p50 med (ms) | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | 103.1 | 103.1 | 68.1 | 68.1 | 5 | 100% | 55.9 | 56.0 |
| 2 | 158.0 | 207.6 | 30.5 | 5.5 | 5 | 51% | 68.9 | 3769.5 |

*Scaling eff. = aggregate / (n x aggregate-at-1): 100% = perfect linear scaling. ITL p50 med = median of per-request p50s; ITL p90 max = worst user. Aggregate is wall-clock (n x 600 tokens / wall) and includes the slowest-user tail.*

## Configuration (copy & run on your own hardware)

### Validated invocation (skin-law corrected)

```bash
# image vllm-arc:v0.30.0-b70-cert31 ; 2026-11-30 ; TP2 on 2x Arc Pro B70 ; reproduce on vllm-arc:v0.30.0-b70-cert32 (byte-identical default posture)
ARC_IMAGE=vllm-arc:v0.30.0-b70-cert32 ARC_NAME=arc-b70 \
  ARC_MODEL=/models/qwen3.8-27b ARC_SERVED=qwen3.8-27b ARC_QUANTCFG={"ignore":["*visual*","*linear_attn*","mtp.fc"]} ARC_GMU=0.85 ARC_GRAPH=1 ARC_LMC=1 ARC_FP8=0 ARC_QUANT=mxfp8 ARC_SPEC=3 \
  bash serve_arc_b70.sh     # tools/serve_arc_b70.sh in this repo
```

The wrapper is the audited source of truth (banked posture echo: `q83/posture.txt`). What it expands to:

```bash
# 1) container boot layer  [serve_arc_b70.sh:310-328]
docker run -d --name arc-b70 \
  --label arc_skin=__qwen_default__ \
  --privileged --network host --ipc host \
  --shm-size 16g \              # close-out F: 64 GB-RAM hosts
  -v /models/qwen3.8-27b:/models/target:ro \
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
export LMCACHE_USE_EXPERIMENTAL_API=True LMCACHE_MAX_LOCAL_CPU_SIZE=16 LMCACHE_LOCAL_CPU=True
export LMCACHE_EVICT_POLICY=lr_u LMCACHE_CHUNK_SIZE=1024 LMCACHE_SAVE_DECODE_CACHE=True
export LMCACHE_MIN_RETRIEVE_TOKENS=1024 LMCACHE_LOG_LEVEL=INFO LMCACHE_DISABLE_PINNED_MEMORY=1
export LMCACHE_TRACK_USAGE=false                   # close-out F: 16 GB CPU tier
exec vllm serve --model /models/target \
  --served-model-name qwen3.8-27b --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.85 --max-model-len 262144 \
  --max-num-batched-tokens 8192 --max-num-seqs 64 --block-size 64 \
  --dtype float16 --quantization mxfp8 --quantization-config '{"ignore":["*visual*","*linear_attn*","mtp.fc"]}' \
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
