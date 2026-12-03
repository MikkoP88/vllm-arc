# Performance reports — 2x Intel Arc Pro B70 (vllm-arc cert32)

World-class close-out reports per model x quantization x MTP posture: executive summary and key findings, use-case guidance with capacity verdicts, system throughput, UX-banded speed and TTFT, capacity analysis, technical analysis (queue decomposition, prefill, ITL, scaling efficiency), concurrency sweeps {1,2,3,4,8}, temperature analysis, the full copyable configuration, and charts. Every line chart measures context length on the x-axis (concurrency is the series), range bands span the measured envelope, and each section carries its table, its chart, and an interpretation together. Generated 2026-11-30 from the r287 completion bank (`results/2026-11-29-p649-r287-complete/`) — the reports-completion-law re-measurement: solo GOLD (cold) + WARM prefix-cached twins at every rung (1K/8K/32K/64K/128K), per-boot master env census, and the gemma MX-KV lanes serving (the r278 windowed-Triton reroute) — plus the r240 solo bank (`results/2026-11-24-p647-r240-reports/`), `results/2026-11-30-p649-r288-conc-gemma/`, `results/2026-11-30-p649-r290-conc-qwen/` (the conc-completion battery: the conc grids — gemma half r288, qwen half r290), the superseded cert28 conc banks (r241/r240b/r240c — the historical record; the gm8x 8-bit 128K control keeps its r240c refusal rows, deliberately not re-measured: the refusal IS the capacity fact).

Shipped at the cert32 release (`rel/v0.30.0-b70-cert32`): every default-posture ladder above is unchanged on cert32 (the release's only engine delta is the default-off fp8-KV continuation override), and the cert32-defining lane is the annex section of [`qwen3.8-27b-fp8-kv-cache-dtype.md`](qwen3.8-27b-fp8-kv-cache-dtype.md) — opt-in `ARC_FP8_CONT=1`, TTFT −23.3 % at the 131072 rung (`results/2026-12-01-p649-r299-fp8cont/` + `results/2026-12-01-p649-cert32-battery-r301/`, the fpc cell).

Metric definitions, UX bands and thresholds: [METHODOLOGY.md](METHODOLOGY.md).

## Qwen3.8-27B (dense hybrid-GDN, MTP k3 and no-MTP)

| Report | Precision | MTP | Peak decode (solo) | Per-user @ c8, 8K | Agg @ c8, 8K | Tokens/hr @ c8 | TTFT max @ c8 (s) | Chat capacity (8K) | Outcome |
|---|---|---|---|---|---|---|---|---|---|
| [qwen3.8-27b-fp8-k3](qwen3.8-27b-fp8-k3.md) | FP8 (fp8 checkpoint, compressed-tensors) | MTP k3 | 93.8 tok/s @ 1K | 37.9 | 136 | 490K | 25.6 | ~3 concurrent requests | FACES_OK |
| [qwen3.8-27b-fp8-k0](qwen3.8-27b-fp8-k0.md) | FP8 (fp8 checkpoint, compressed-tensors) | no MTP | 33.9 tok/s @ 1K | 21.5 | 108 | 387K | 23.4 | ~3 concurrent requests | FACES_OK |
| [qwen3.8-27b-mxfp8-k3](qwen3.8-27b-mxfp8-k3.md) | MXFP8 (online, bf16 base checkpoint) | MTP k3 | 81.1 tok/s @ 32K | 33.3 | 118 | 425K | 28.2 | ~2 concurrent requests | FACES_OK |
| [qwen3.8-27b-mxfp8-k0](qwen3.8-27b-mxfp8-k0.md) | MXFP8 (online, bf16 base checkpoint) | no MTP | 28.7 tok/s @ 1K | 19.0 | 96 | 345K | 25.8 | ~3 concurrent requests | FACES_OK |
| [qwen3.8-27b-mxfp4-k3](qwen3.8-27b-mxfp4-k3.md) | MXFP4 W4A16 (online, bf16 base checkpoint) | MTP k3 | 103.4 tok/s @ 8K | 37.8 | 128 | 459K | 28.3 | ~2 concurrent requests | FACES_OK |
| [qwen3.8-27b-mxfp4-k0](qwen3.8-27b-mxfp4-k0.md) | MXFP4 W4A16 (online, bf16 base checkpoint) | no MTP | 36.9 tok/s @ 1K | 22.4 | 105 | 378K | 26.1 | ~3 concurrent requests | FACES_OK |

## Gemma-4-31B (dense hybrid, no MTP head; 128K annex on MXFP4)

| Report | Precision | MTP | Peak decode (solo) | Per-user @ c8, 8K | Agg @ c8, 8K | Tokens/hr @ c8 | TTFT max @ c8 (s) | Chat capacity (8K) | Outcome | 128K annex |
|---|---|---|---|---|---|---|---|---|---|---|
| [gemma-4-31b-fp8](gemma-4-31b-fp8.md) | FP8 (online, bf16 base checkpoint) | no MTP | 27.0 tok/s @ 1K | - | - | - | - | ~2 concurrent requests | FACES_OK | FACES_OK |
| [gemma-4-31b-mxfp8](gemma-4-31b-mxfp8.md) | MXFP8 (online, bf16 base checkpoint) | no MTP | 26.5 tok/s @ 1K | - | - | - | - | ~2 concurrent requests | FACES_OK | FACES_OK |
| [gemma-4-31b-mxfp4](gemma-4-31b-mxfp4.md) | MXFP4 W4A16 (online, bf16 base checkpoint) | no MTP | 38.0 tok/s @ 1K | 18.2 | 92 | 331K | 28.7 | ~2 concurrent requests | FACES_OK | 28.4 tok/s solo · cap 2 |

## Cross-cutting

- [KV-cache dtype comparison — both models + TurboQuant + capacity cliffs](qwen3.8-27b-fp8-kv-cache-dtype.md)
- [KV-cache dtype comparison — gemma-4-31B: the attempted MX KV lanes (refused at decode: hd512) + the auto/e5m2 refusals](gemma-4-31b-kv-cache-dtype.md)
- [Benchmark methodology](METHODOLOGY.md)

![Qwen: solo decode speed vs context (all configs)](charts/qwen3.8-27b_all_decode.svg)

<i>Qwen: solo decode speed vs context (all configs)</i>

The chart's own per-rung values (every labeled point on every line — the same solo faces):

| Config | 1K | 8K | 32K | 64K | 128K |
|---|---|---|---|---|---|
| FP8 MTP k3 | 94 | 93 | 91 | 85 | 74 |
| FP8 no MTP | 34 | 33 | 31 | 29 | 25 |
| MXFP8 MTP k3 | 72 | 80 | 81 | 75 | 69 |
| MXFP8 no MTP | 29 | 29 | 27 | 25 | 22 |
| MXFP4 W4A16 MTP k3 | 77 | 103 | 99 | 90 | 80 |
| MXFP4 W4A16 no MTP | 37 | 37 | 34 | 31 | 27 |

![Qwen: TTFT vs context (all configs)](charts/qwen3.8-27b_all_ttft.svg)

<i>Qwen: TTFT vs context (all configs)</i>

The chart's own per-rung values (every labeled point on every line — the same solo faces):

| Config | 1K | 8K | 32K | 64K | 128K |
|---|---|---|---|---|---|
| FP8 MTP k3 | 8.1 | 4.3 | 16.3 | 39.0 | 105.7 |
| FP8 no MTP | 7.3 | 4.2 | 15.8 | 38.2 | 101.5 |
| MXFP8 MTP k3 | 8.3 | 4.1 | 17.6 | 41.5 | 110.6 |
| MXFP8 no MTP | 6.6 | 4.3 | 17.3 | 40.8 | 106.4 |
| MXFP4 W4A16 MTP k3 | 16.1 | 3.9 | 18.1 | 41.6 | 110.9 |
| MXFP4 W4A16 no MTP | 6.7 | 4.3 | 17.6 | 40.7 | 106.6 |

![Gemma: solo decode speed vs context (all configs)](charts/gemma-4-31b_all_decode.svg)

<i>Gemma: solo decode speed vs context (all configs)</i>

The chart's own per-rung values (every labeled point on every line — the same solo faces):

| Config | 1K | 8K | 32K | 128K |
|---|---|---|---|---|
| FP8 no MTP | 27 | 27 | 25 | - |
| MXFP8 no MTP | 26 | 26 | 25 | - |
| MXFP4 W4A16 no MTP | 38 | 37 | 35 | 28 |

![Gemma: TTFT vs context (all configs)](charts/gemma-4-31b_all_ttft.svg)

<i>Gemma: TTFT vs context (all configs)</i>

The chart's own per-rung values (every labeled point on every line — the same solo faces):

| Config | 1K | 8K | 32K | 128K |
|---|---|---|---|---|
| FP8 no MTP | 5.2 | 4.0 | 21.7 | - |
| MXFP8 no MTP | 5.4 | 4.0 | 21.9 | - |
| MXFP4 W4A16 no MTP | 5.0 | 4.1 | 22.2 | 176.0 |

The @ c8 bars below draw the summary tables' own **Per-user @ c8, 8K** and **Agg @ c8, 8K** columns — the same concurrency-8 faces, one bar per config.

![Qwen: per-user speed @ c8 (8K ctx)](charts/qwen3.8-27b_all_c8user.svg)

<i>Qwen: per-user speed @ c8 (8K ctx)</i>

![Qwen: aggregate throughput @ c8 (8K ctx)](charts/qwen3.8-27b_all_c8agg.svg)

<i>Qwen: aggregate throughput @ c8 (8K ctx)</i>

![Gemma: per-user speed @ c8 (8K ctx)](charts/gemma-4-31b_all_c8user.svg)

<i>Gemma: per-user speed @ c8 (8K ctx)</i>

![Gemma: aggregate throughput @ c8 (8K ctx)](charts/gemma-4-31b_all_c8agg.svg)

<i>Gemma: aggregate throughput @ c8 (8K ctx)</i>

## Reading the numbers

- **Per-user speed (streaming UX)**: < 15 tok/s slow · 15–25 acceptable · 25–50 fast · ≥ 50 very fast.
- **TTFT**: < 0.5 s instant · 0.5–2 s responsive · 2–5 s noticeable · 5–10 s slow · > 10 s frustrating.
- **Concurrency**: the conc-completion battery (r290 qwen / r288 gemma) barrier-starts N simultaneous requests, each a full cold prefill + 600 streamed tokens — the worst-case burst; sustained interactive user counts run well below request concurrency.
- Solo faces: the r287 completion bank (gold cold + warm twins) — concurrency 1, 600 output tokens, temperature 0.0 unless stated; unique per-face prompts (cold prefill). MTP lanes add the 6-point temperature sweep (r240 bank); the batteries add a t1.0 solo face per context on every config.
- Hardware: 2x Arc Pro B70 (32 GB each, one card per socket, TP2), host 64 GB RAM; close-out F defaults (--shm-size 16g, 16 GB LMCache CPU tier).
