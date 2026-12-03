# Qwen3.8-27B on 2x Intel Arc Pro B70 — MXFP4 W4A16, MTP k3

| Field | Value |
|---|---|
| Organization | Qwen (Alibaba) |
| Parameters | 27B dense hybrid-GDN (+MTP head) |
| Precision | MXFP4 W4A16 (online, bf16 base checkpoint) |
| Accelerators | 2x Intel Arc Pro B70 (BMG-G31, 32 GB each, 64 GB total), TP2 |
| Host RAM | 64 GB (close-out F posture: --shm-size 16g, 16 GB LMCache CPU tier) |
| Engine | vLLM v0.30.0 — vllm-arc fork, image v0.30.0-b70-cert32 — the certified release; every default-posture face unchanged on it (capture provenance below), XPU graphs |
| KV cache dtype | fp8_e4m3 |
| Speculative decoding | MTP k3, probabilistic drafting |
| Max model len | 262144 |
| KV pool (this boot) | 599,525 tokens (r287 serve.log) |
| Date | 2026-11-30 |
| Cell outcome | FACES_OK |

## Executive summary

Infrastructure decisions require real performance data. This report measures user-facing performance — how many concurrent requests the configuration supports at a given context length before streaming speed or first-token wait degrade below the user-experience bands.

This benchmark evaluates **Qwen3.8-27B** (Qwen (Alibaba); 27B parameters, dense hybrid-GDN) running **MXFP4 W4A16 (online, bf16 base checkpoint)** on **2x Intel Arc Pro B70** (32 GB each, TP2) — the decode champion posture (P6.35-V winner).

Test parameters: context lengths 1K–128K tokens; concurrency 1–8; 600 output tokens per request; unique seeded-random prompts (cold prefill, no prefix-cache hits); MTP k3 (probabilistic drafting); KV cache `fp8_e4m3`; temperature 0.0 with paired 1.0 faces.

| Metric | Result |
|---|---|
| Generation speed, single request | 77.0 tok/s (1K) → 79.8 tok/s (128K) |
| TTFT, single request | 16.1 (1K) → 110.9 (128K) |
| TTFT warm (prefix-cached twin) | 0.65 (1K) → 2.74 (128K) — re-sent byte-identical prompts, cache-hit-proved |
| Peak per-user speed (solo) | **103.4 tok/s** @ 8K ctx (**very fast**) |
| Peak system throughput | **389 tok/s** @ 8 concurrent, 1K ctx — ≈ 1.40 M tokens/hour |
| Throughput scaling (1 → 8, 1K ctx) | 4.2x (52% of ideal linear) |
| Interactive chat capacity (8K) | ~2 concurrent requests (estimated between the measured 2 and 3 points) |
| Long-context assistant (RAG) capacity (32K) | thresholds exceeded at concurrency 1 - not recommended |
| Document processing (batch) capacity (128K) | ~3 concurrent requests (estimated between the measured 3 and 4 points) |
| Success rate | **100.0%** across 98 requests (35 faces green) |

> Every concurrent request models one user session holding a full generation (prompt prefill + 600 streamed tokens), barrier-started together — the worst-case burst. Interactive sessions idle between turns, so sustained user counts run well below request concurrency. Full definitions: [METHODOLOGY.md](METHODOLOGY.md).

## Use case guidance

The table maps this configuration to common deployment scenarios. Capacity limits are where TTFT or streaming speed fall below the accepted thresholds for a comfortable user experience (the band edges of the UX classification below).

| Use case | Context | Thresholds | Capacity |
|---|---|---|---|
| Interactive chat | 8K | TTFT < 10s · speed >= 15 tok/s | ~2 concurrent requests (estimated between the measured 2 and 3 points) |
| Long-context assistant (RAG) | 32K | TTFT < 10s · speed >= 15 tok/s | thresholds exceeded at concurrency 1 - not recommended |
| Document processing (batch) | 128K | speed >= 15 tok/s | ~3 concurrent requests (estimated between the measured 3 and 4 points) |

The limits are conservative: past them the system keeps serving with slower response times that may still be acceptable for your workload.

## System throughput

Aggregate token generation across all concurrent requests (output tokens only; prefill excluded). Measured as n × 600 / wall — the wall includes the barrier start and the slowest-user tail, so it is the honest saturated-burst number.

| Condition | Aggregate throughput |
|---|---|
| Peak (1K, 8 req) | 389 tok/s |
| 8K ctx, 4 req | 109 tok/s |
| 8K ctx, 8 req | 128 tok/s |
| 32K ctx, 4 req | 32 tok/s |
| 32K ctx, 8 req | 33 tok/s |
| 128K ctx, 4 req | 5 tok/s |

At the peak point this configuration produces approximately **1.40 M tokens/hour** — the number that matters for batch workloads (document processing, synthetic-data generation, offline analysis).

![Aggregate throughput vs context length, one line per concurrency — MXFP4 W4A16, MTP k3](charts/qwen3.8-27b-mxfp4-k3_agg_ctx.svg)

<i>Aggregate throughput vs context length, one line per concurrency — MXFP4 W4A16, MTP k3</i>

*Interpretation:* throughput peaks at 389 tok/s (8 requests, 1K); at 128K the heaviest measured load (4 requests) yields 5 tok/s (1% of peak) — long-context KV residency shrinks the resident batch. Batch workloads should batch short and parallel; long-context work is bound by KV residency, not compute.

## Per-user generation speed

The streaming rate each user experiences. As concurrency rises, per-user speed falls because the accelerators are shared; with MTP, multiple accepted tokens ride one stream chunk (spec-aware accounting).

| Context | Solo (tok/s) | class | Best @ conc (tok/s) | @ conc 8 (tok/s) | class |
|---|---|---|---|---|---|
| 1024 (1K) | 77.0 | **very fast** | 98.3 | 65.1 | **very fast** |
| 8192 (8K) | 103.4 | **very fast** | 103.4 | 37.8 | fast |
| 32768 (32K) | 98.6 | **very fast** | 97.6 | 15.7 | acceptable |
| 65536 (64K) | 89.6 | **very fast** | 87.1 | 9.1 | slow |
| 131072 (128K) | 79.8 | **very fast** | 83.4 | - | - |

### How fast is this?

| Speed | User experience |
|---|---|
| < 15 tok/s | Slow - may be slower than reading speed |
| 15-25 tok/s | Acceptable - keeps pace with reading |
| 25-50 tok/s | Fast - exceeds reading speed |
| >= 50 tok/s | Very fast - text appears nearly instantly |

Solo speed spans **77.0–103.4 tok/s** (1K to 8K context); at concurrency 8 the floor is 9.1 tok/s (64K ctx).

![Per-user decode speed vs context length (solo) — MXFP4 W4A16, MTP k3](charts/qwen3.8-27b-mxfp4-k3_decode.svg)

<i>Per-user decode speed vs context length (solo) — MXFP4 W4A16, MTP k3</i>

![Per-user speed vs context length, one line per concurrency — MXFP4 W4A16, MTP k3](charts/qwen3.8-27b-mxfp4-k3_speed_ctx.svg)

<i>Per-user speed vs context length, one line per concurrency — MXFP4 W4A16, MTP k3</i>

![Per-user speed range: the band every deployment concurrency lands in — MXFP4 W4A16, MTP k3](charts/qwen3.8-27b-mxfp4-k3_range_speed.svg)

<i>Per-user speed range: the band every deployment concurrency lands in — MXFP4 W4A16, MTP k3</i>

*Interpretation:* at 128K the band tops at 83.4 tok/s for a single request while 4 requests share down to 12.1 tok/s (14% of the band top); at 8K the spread is 37.8-103.4 tok/s — every concurrency you deploy lands between the band edges; the bands below classify the streaming feel.

## Time to first token

Time from request submission to the first streamed token — the primary responsiveness metric. Client-side on the rig loopback, it decomposes into queue wait (rising with concurrency) and prefill (rising with context); the technical analysis below separates the two.

| Context | Solo (s) | class | Warm (s) | proof | @ conc 8 mean (s) | @ conc 8 worst (s) | class |
|---|---|---|---|---|---|---|---|
| 1024 (1K) | 16.1 | frustrating | 0.65 | hit | 1.35 | 1.52 | responsive |
| 8192 (8K) | 3.95 | noticeable | 0.85 | hit | 18.1 | 28.3 | frustrating |
| 32768 (32K) | 18.1 | frustrating | 1.16 | hit | 78.6 | 134.5 | frustrating |
| 65536 (64K) | 41.6 | frustrating | 1.64 | hit | 185.2 | 330.2 | frustrating |
| 131072 (128K) | 110.9 | frustrating | 2.74 | hit | - | - | - |

### How responsive is this?

| TTFT | User experience |
|---|---|
| < 0.5 s | Feels instant |
| 0.5-2 s | Feels responsive |
| 2-5 s | Noticeable but still acceptable |
| 5-10 s | Feels slow; acceptable at higher context |
| > 10 s | Can be frustrating; users may retry or abandon |

> **Caching note — measured.** Every cold face uses a unique seeded-random prompt (a deliberate full prefill, the worst case); the **Warm** column is its byte-identical re-send on the same boot — TTFT with the prompt KV served from the prefix cache, the production incremental-conversation path. The `proof` column is the face's own /metrics counter delta (`hit` = cached tokens served, banked in every face JSON).

![TTFT vs context length (solo) — MXFP4 W4A16, MTP k3 — gold cold; warm = the byte-identical prefix-cached re-send](charts/qwen3.8-27b-mxfp4-k3_ttft.svg)

<i>TTFT vs context length (solo) — MXFP4 W4A16, MTP k3 — gold cold; warm = the byte-identical prefix-cached re-send</i>

![TTFT vs context length, one line per concurrency — MXFP4 W4A16, MTP k3](charts/qwen3.8-27b-mxfp4-k3_ttft_ctx.svg)

<i>TTFT vs context length, one line per concurrency — MXFP4 W4A16, MTP k3</i>

![TTFT range: single request (bottom) to worst user at max concurrency (top) — MXFP4 W4A16, MTP k3](charts/qwen3.8-27b-mxfp4-k3_range_ttft.svg)

<i>TTFT range: single request (bottom) to worst user at max concurrency (top) — MXFP4 W4A16, MTP k3</i>

*Interpretation:* at 128K the first token takes 103.1 for a single request but up to 426.4 for the worst user under 4 requests — 76% of the loaded wait is queue+prefill stagger, the sharing cost the capacity tables price below.

## Capacity analysis

### Interactive chat (8K context)

Conversational assistant sessions: system prompt plus a few turns fit 8K. Both first-token wait and streaming speed matter. Thresholds: TTFT < 10s · speed >= 15 tok/s.

| Metric | @ 1 | @ 2 | @ 3 | @ 4 | @ 8 |
|---|---|---|---|---|---|
| TTFT worst user (s) | 3.38 | 6.82 | 10.5 *(exceeded)* | 14.0 *(exceeded)* | 28.3 *(exceeded)* |
| Per-user mean speed (tok/s) | 103.4 | 73.7 | 67.9 | 60.0 | 37.8 |

![Interactive chat (8K): per-user speed by concurrency; the dashed line marks the 15.0 tok/s use-case floor](charts/qwen3.8-27b-mxfp4-k3_uc_chat8_speed.svg)

<i>Interactive chat (8K): per-user speed by concurrency; the dashed line marks the 15.0 tok/s use-case floor</i>

![Interactive chat (8K): worst-user TTFT by concurrency; the dashed line marks the 10.0 s use-case bar](charts/qwen3.8-27b-mxfp4-k3_uc_chat8_ttft.svg)

<i>Interactive chat (8K): worst-user TTFT by concurrency; the dashed line marks the 10.0 s use-case bar</i>

**Capacity limit: ~2 concurrent requests (estimated between the measured 2 and 3 points)**

### Long-context assistant (RAG) (32K context)

Retrieval-augmented / large-prompt assistants at 32K context. Thresholds: TTFT < 10s · speed >= 15 tok/s.

| Metric | @ 1 | @ 2 | @ 3 | @ 4 | @ 8 |
|---|---|---|---|---|---|
| TTFT worst user (s) | 16.6 *(exceeded)* | 33.0 *(exceeded)* | 49.3 *(exceeded)* | 65.9 *(exceeded)* | 134.5 *(exceeded)* |
| Per-user mean speed (tok/s) | 97.6 | 60.3 | 40.5 | 31.4 | 15.7 |

![Long-context assistant (RAG) (32K): per-user speed by concurrency; the dashed line marks the 15.0 tok/s use-case floor](charts/qwen3.8-27b-mxfp4-k3_uc_assist32_speed.svg)

<i>Long-context assistant (RAG) (32K): per-user speed by concurrency; the dashed line marks the 15.0 tok/s use-case floor</i>

![Long-context assistant (RAG) (32K): worst-user TTFT by concurrency; the dashed line marks the 10.0 s use-case bar](charts/qwen3.8-27b-mxfp4-k3_uc_assist32_ttft.svg)

<i>Long-context assistant (RAG) (32K): worst-user TTFT by concurrency; the dashed line marks the 10.0 s use-case bar</i>

**Capacity limit: thresholds exceeded at concurrency 1 - not recommended**

### Document processing (batch) (128K context)

Offline summarization / extraction at the largest measured context. Turnaround matters, not first-token wait: the bar is streaming speed (and total throughput). Thresholds: speed >= 15 tok/s.

| Metric | @ 1 | @ 2 | @ 3 | @ 4 |
|---|---|---|---|---|
| TTFT worst user (s) | 103.1 | 207.9 | 315.0 | 426.4 |
| Per-user mean speed (tok/s) | 83.4 | 34.5 | 19.6 | 12.1 *(below)* |

![Document processing (batch) (128K): per-user speed by concurrency; the dashed line marks the 15.0 tok/s use-case floor](charts/qwen3.8-27b-mxfp4-k3_uc_docmax_speed.svg)

<i>Document processing (batch) (128K): per-user speed by concurrency; the dashed line marks the 15.0 tok/s use-case floor</i>

**Capacity limit: ~3 concurrent requests (estimated between the measured 3 and 4 points)**

### KV pool (the whole-pool bound)

This boot exposed a KV pool of **599,525 tokens** (r287 serve.log). A session occupies ctx + 664 (output + scheduler slack), so the pool holds:

| Context | Pool capacity (sessions) | Measured green @ conc | c8 fully resident? |
|---|---|---|---|
| 1024 (1K) | 355 | 8 (green) | yes |
| 8192 (8K) | 67 | 8 (green) | yes |
| 32768 (32K) | 17 | 8 (green) | yes |
| 65536 (64K) | 9 | 8 (green) | yes |
| 131072 (128K) | 4 | 4 (green) | marginal |

*Sessions are the whole-pool bound; `--max-num-seqs 64` bounds the running batch above it. TurboQuant dtypes multiply the pool up to 3.68x: see the [KV-cache dtype report](qwen3.8-27b-fp8-kv-cache-dtype.md).*

## Technical analysis

### Queue + prefill decomposition (derived)

At concurrency 1 the queue is empty, so solo TTFT is pure prefill. Under the barrier burst the added first-token wait — `ttft_mean(n) − ttft_mean(1)` — is the queue+prefill-share stagger the Nth user pays. Derived client-side; engine-internal queueing is not exported by this engine version. The x-axis keeps the canonical rung ladder up to the highest measured context — an empty slot marks a rung the concurrency measurements skip; no stagger exists there.

| Context | added wait @ n2 | @ n3 | @ n4 | @ n8 |
|---|---|---|---|---|
| 1024 (1K) | +0.1 s | +0.2 s | +0.3 s | +1.1 s |
| 8192 (8K) | +1.7 s | +4.5 s | +6.8 s | +14.7 s |
| 32768 (32K) | +11.0 s | +19.8 s | +28.2 s | +62.0 s |
| 65536 (64K) | +21.7 s | +41.7 s | +62.5 s | +146.3 s |
| 131072 (128K) | +55.0 s | +108.7 s | +162.9 s | - |

![Added first-token wait vs context length, one line per concurrency (derived queue+prefill stagger) — MXFP4 W4A16, MTP k3](charts/qwen3.8-27b-mxfp4-k3_queue_ctx.svg)

<i>Added first-token wait vs context length, one line per concurrency (derived queue+prefill stagger) — MXFP4 W4A16, MTP k3</i>

*Interpretation:* the loaded-request stagger grows from +1.1 s at 1K to +146.3 s at 64K (8 requests) — the context-carrying requests serialize behind each other's prefill.

### Per-user prefill speed

Rate at which input context is processed before the first token. Client-observed (ctx / TTFT at queue ~0); the engine-side device rate is higher — the client view includes chunk drain and the decode-transition tail. The single-request line spans **every measured context** (sweep plus solo faces); loaded lines cover the contexts the concurrency sweep measured.

| Context | prefill @ n1 (tok/s) | @ n4 | @ n8 |
|---|---|---|---|
| 1024 (1K) | 4241 | 1841 | 758 |
| 8192 (8K) | 2425 | 806 | 452 |
| 32768 (32K) | 1971 | 732 | 417 |
| 65536 (64K) | 1684 | 646 | 354 |
| 131072 (128K) | 1271 | 493 | - |

![Client-observed prefill rate vs context length, one line per concurrency — MXFP4 W4A16, MTP k3](charts/qwen3.8-27b-mxfp4-k3_prefill.svg)

<i>Client-observed prefill rate vs context length, one line per concurrency — MXFP4 W4A16, MTP k3</i>

*Interpretation:* prefill peaks at 4,241 tok/s (1K) and eases as context grows — chunked prefill batches more work per pass at length, trading first-token wait for decode-window protection.

### Inter-token latency

Time between consecutive streamed tokens — the smoothness of streaming. Solo p50 spans **35.9 ms** (1K) to 47.8 ms; the worst observed p99 is **60 ms** (128K). With MTP one chunk can carry multiple accepted tokens, so the perceived stream is smoother than the raw chunk gap.

![Inter-token latency vs context length (solo) — MXFP4 W4A16, MTP k3](charts/qwen3.8-27b-mxfp4-k3_itl.svg)

<i>Inter-token latency vs context length (solo) — MXFP4 W4A16, MTP k3</i>

### Scaling efficiency

Percentage of ideal linear scaling achieved as concurrency rises (100% = n× the concurrency-1 throughput with no per-user cost). Real efficiency is always lower — the accelerators are shared; high efficiency at your target concurrency signals headroom. The x-axis keeps the canonical rung ladder up to the highest measured context — an empty slot marks a rung the concurrency measurements skip.

![Scaling efficiency vs context length, one line per concurrency — MXFP4 W4A16, MTP k3](charts/qwen3.8-27b-mxfp4-k3_eff_ctx.svg)

<i>Scaling efficiency vs context length, one line per concurrency — MXFP4 W4A16, MTP k3</i>

*Interpretation:* efficiency holds at 52% at 1K but falls to 13% at 64K under 8 requests — high efficiency signals headroom; a sharp drop signals the accelerators are already saturated.

## Temperature analysis (MTP k3)

Higher sampling temperature lowers draft acceptance (tok/step falls), so decode speed drops as sampling sharpens — the certified probabilistic drafting keeps the target distribution correct at every temperature.

| Temp | TTFT (s) | Decode (tok/s) | Tok/step | ITL p50 (ms) | ITL p90 (ms) |
|---|---|---|---|---|---|
| 0.0 | 3.87 | 103.8 | 3.90 | 37.2 | 37.3 |
| 0.2 | 3.87 | 100.3 | 3.85 | 37.9 | 38.0 |
| 0.4 | 3.86 | 102.7 | 3.92 | 37.9 | 38.0 |
| 0.6 | 3.86 | 103.3 | 3.95 | 37.9 | 38.0 |
| 0.8 | 3.84 | 73.8 | 2.82 | 37.9 | 38.0 |
| 1.0 | 3.86 | 79.4 | 3.03 | 37.9 | 38.0 |

![Decode speed by sampling temperature — MTP k3](charts/qwen3.8-27b-mxfp4-k3_temp_decode.svg)

<i>Decode speed by sampling temperature — MTP k3</i>

*Interpretation:* decode falls 24% from t0.0 (103.8 tok/s, 3.90 tok/step) to t1.0 (79.4 tok/s, 3.03 tok/step) — hotter sampling lowers draft acceptance, so fewer speculative tokens ride each step; the target distribution stays exact at every temperature.

### Temperature 0.0 vs 1.0 (per context)

![Solo decode speed t0.0 vs t1.0 — MXFP4 W4A16, MTP k3](charts/qwen3.8-27b-mxfp4-k3_temp_cmp.svg)

<i>Solo decode speed t0.0 vs t1.0 — MXFP4 W4A16, MTP k3</i>

## Results — detail tables

### Context sweep (solo, temperature 0.0)

| Context | TTFT (s) | TTFT warm (s) | Prefill (tok/s) | Decode (tok/s) | Tok/step | ITL p50 (ms) | ITL p90 (ms) | ITL p99 (ms) | Decode @ t1.0 (tok/s) |
|---|---|---|---|---|---|---|---|---|---|
| 1024 (1K) | 16.14 | 0.65 | 63 | 77.0 | 2.80 | 36.5 | 36.7 | 37.4 | 99.1 |
| 8192 (8K) | 3.95 | 0.85 | 2,076 | 103.4 | 3.90 | 37.2 | 37.3 | 56.9 | 87.4 |
| 32768 (32K) | 18.08 | 1.16 | 1,812 | 98.6 | 3.87 | 39.5 | 39.5 | 42.7 | 90.4 |
| 65536 (64K) | 41.60 | 1.64 | 1,575 | 89.6 | 3.80 | 42.5 | 42.5 | 47.5 | 65.0 |
| 131072 (128K) | 110.91 | 2.74 | 1,182 | 79.8 | 3.82 | 48.3 | 48.5 | 61.5 | 73.3 |

### Concurrency sweep — 1024 (1K) context (temperature 0.0)

| Concurrency | TTFT mean (s) | TTFT max (s) | Per-user mean (tok/s) | Per-user worst (tok/s) | Aggregate (tok/s) | Scaling eff. | ITL p50 med (ms) | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.24 | 0.24 | 96.7 | 96.7 | 93 | 100% | 35.9 | 36.1 |
| 2 | 0.30 | 0.41 | 98.3 | 96.8 | 187 | 100% | 37.9 | 38.1 |
| 3 | 0.45 | 0.57 | 84.2 | 68.1 | 200 | 72% | 42.0 | 42.3 |
| 4 | 0.56 | 0.68 | 81.1 | 73.0 | 285 | 77% | 44.7 | 45.2 |
| 8 | 1.35 | 1.52 | 65.1 | 55.4 | 389 | 52% | 54.0 | 55.1 |

### Concurrency sweep — 8192 (8K) context (temperature 0.0)

| Concurrency | TTFT mean (s) | TTFT max (s) | Per-user mean (tok/s) | Per-user worst (tok/s) | Aggregate (tok/s) | Scaling eff. | ITL p50 med (ms) | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | 3.38 | 3.38 | 103.4 | 103.4 | 65 | 100% | 37.2 | 37.2 |
| 2 | 5.10 | 6.82 | 73.7 | 62.4 | 86 | 66% | 40.3 | 40.5 |
| 3 | 7.87 | 10.5 | 67.9 | 40.6 | 99 | 50% | 45.1 | 45.2 |
| 4 | 10.2 | 14.0 | 60.0 | 33.9 | 109 | 42% | 47.8 | 48.0 |
| 8 | 18.1 | 28.3 | 37.8 | 17.8 | 128 | 24% | 59.2 | 59.4 |

### Concurrency sweep — 32768 (32K) context (temperature 0.0)

| Concurrency | TTFT mean (s) | TTFT max (s) | Per-user mean (tok/s) | Per-user worst (tok/s) | Aggregate (tok/s) | Scaling eff. | ITL p50 med (ms) | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | 16.6 | 16.6 | 97.6 | 97.6 | 26 | 100% | 39.3 | 39.4 |
| 2 | 27.6 | 33.0 | 60.3 | 34.1 | 30 | 57% | 44.5 | 44.6 |
| 3 | 36.4 | 49.3 | 40.5 | 17.3 | 31 | 40% | 51.4 | 56.3 |
| 4 | 44.8 | 65.9 | 31.4 | 11.6 | 32 | 31% | 55.9 | 77.1 |
| 8 | 78.6 | 134.5 | 15.7 | 4.9 | 33 | 16% | 75.6 | 3948.9 |

### Concurrency sweep — 65536 (64K) context (temperature 0.0)

| Concurrency | TTFT mean (s) | TTFT max (s) | Per-user mean (tok/s) | Per-user worst (tok/s) | Aggregate (tok/s) | Scaling eff. | ITL p50 med (ms) | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | 38.9 | 38.9 | 87.1 | 87.1 | 13 | 100% | 42.2 | 42.3 |
| 2 | 60.6 | 77.9 | 44.7 | 14.2 | 14 | 53% | 49.9 | 51.5 |
| 3 | 80.6 | 117.9 | 28.8 | 7.2 | 14 | 36% | 60.0 | 3580.5 |
| 4 | 101.4 | 159.3 | 20.6 | 4.8 | 14 | 27% | 66.9 | 4390.9 |
| 8 | 185.2 | 330.2 | 9.1 | 2.0 | 14 | 13% | 97.2 | 5320.1 |

### Concurrency sweep — 131072 (128K) context (temperature 0.0)

| Concurrency | TTFT mean (s) | TTFT max (s) | Per-user mean (tok/s) | Per-user worst (tok/s) | Aggregate (tok/s) | Scaling eff. | ITL p50 med (ms) | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | 103.1 | 103.1 | 83.4 | 83.4 | 5 | 100% | 47.8 | 47.8 |
| 2 | 158.1 | 207.9 | 34.5 | 5.5 | 6 | 51% | 61.0 | 82.9 |
| 3 | 211.8 | 315.0 | 19.6 | 2.8 | 6 | 34% | 76.6 | 6367.6 |
| 4 | 266.0 | 426.4 | 12.1 | 1.8 | 5 | 25% | 89.7 | 6637.3 |

*Scaling eff. = aggregate / (n x aggregate-at-1): 100% = perfect linear scaling. ITL p50 med = median of per-request p50s; ITL p90 max = worst user. Aggregate is wall-clock (n x 600 tokens / wall) and includes the slowest-user tail.*

## Configuration (copy & run on your own hardware)

### Validated invocation (skin-law corrected)

```bash
# image vllm-arc:v0.30.0-b70-cert31 ; 2026-11-30 ; TP2 on 2x Arc Pro B70 ; reproduce on vllm-arc:v0.30.0-b70-cert32 (byte-identical default posture)
ARC_IMAGE=vllm-arc:v0.30.0-b70-cert32 ARC_NAME=arc-b70 \
  ARC_MODEL=/models/qwen3.8-27b ARC_SERVED=qwen3.8-27b ARC_QUANTCFG={"ignore":["*visual*","*linear_attn*","mtp.fc"]} ARC_GMU=0.85 ARC_GRAPH=1 ARC_LMC=1 ARC_FP8=0 ARC_QUANT=mxfp4 ARC_MXFP4_MODE=w4a16 ARC_SPEC=3 \
  bash serve_arc_b70.sh     # tools/serve_arc_b70.sh in this repo
```

The wrapper is the audited source of truth (banked posture echo: `q43/posture.txt`). What it expands to:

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
export ARC_MXFP4_MODE=w4a16                        # weights-only MXFP4 lane
export LMCACHE_USE_EXPERIMENTAL_API=True LMCACHE_MAX_LOCAL_CPU_SIZE=16 LMCACHE_LOCAL_CPU=True
export LMCACHE_EVICT_POLICY=lr_u LMCACHE_CHUNK_SIZE=1024 LMCACHE_SAVE_DECODE_CACHE=True
export LMCACHE_MIN_RETRIEVE_TOKENS=1024 LMCACHE_LOG_LEVEL=INFO LMCACHE_DISABLE_PINNED_MEMORY=1
export LMCACHE_TRACK_USAGE=false                   # close-out F: 16 GB CPU tier
exec vllm serve --model /models/target \
  --served-model-name qwen3.8-27b --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.85 --max-model-len 262144 \
  --max-num-batched-tokens 8192 --max-num-seqs 64 --block-size 64 \
  --dtype float16 --quantization mxfp4 --quantization-config '{"ignore":["*visual*","*linear_attn*","mtp.fc"]}' \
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
