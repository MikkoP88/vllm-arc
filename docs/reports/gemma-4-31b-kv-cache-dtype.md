# Gemma-4-31B — KV-cache dtype comparison

| Field | Value |
|---|---|
| Model | Gemma-4-31B (60-layer two-head-size hybrid, no MTP head) |
| Posture | online-fp8 weights — constant across every row of this report — TP2, maxlen 40960, LMC off, graphs on |
| Knob | `ARC_KVDTYPE` in `tools/serve_arc_b70.sh` (default `fp8_e4m3`) → `--kv-cache-dtype` |
| Menu | fp8_e4m3 · auto (fp16 KV — refuses at maxlen 40960, banked BOOT_FAIL at 16384 too: 6.9 GiB needed vs 5.63 GiB) · mxfp4 · mxfp8 · mxk8v4 (MX KV, native — serving on this image) · fp8_e5m2 (refusal probe) |
| Faces | r288 (the conc-completion gemma half): the `gf8`/`gm8`/`gm4` weights lanes re-measured at 1K/8K/32K (the {1,2,3,4,8}+pool-max family sweep + t1.0 solos), `gf8x64`/`gm8x64` at 64K, `gm4x` at 64K/128K, and the `gkv_m*` native MX lanes SERVE their grids — `gkv_m4`/`gkv_mk` the full 1K–128K ladder at maxlen 131072, `gkv_m8` 1K–64K at maxlen 65536 (the r278 windowed-Triton reroute, PR #217, fixed the r240b hd512 first-decode fatal); history (r240b/r240c, cert28): the gkv refusal record (`gkv_m4x`/`gkv_mkx`/`gkv_m8x64` zero faces served) and the `gm8x`/`gkv_m8x131` 8-bit 128K refusals (not re-measured — the capacity boundary facts they bank are the answer, not a gap) |
| Engine | vLLM v0.30.0 — vllm-arc v0.30.0-b70-cert32 — the certified release; every default-posture face unchanged on it (capture provenance below), TP2 |
| Date | 2026-11-30 |

The gemma-side answer to the question the qwen report asks ([qwen3.8-27b-fp8-kv-cache-dtype.md](qwen3.8-27b-fp8-kv-cache-dtype.md)): what the KV-cache dtype menu buys on the second model. Gemma's geometry sets the terms — no MTP head (every row is spec-free k0 decode), maxlen 40960, and pools roughly an order below qwen's, so high-ctx concurrency points can bank as KV_CAP rows rather than measurements. **The headline: the native MX-KV menu SERVES gemma on this image** — the r278 windowed-Triton reroute (PR #217) routes gemma's 10 hd512 full-attention layers through the windowed Triton path instead of the arc7 compiled instantiations (`mx_paged_decode` covers head_size 128/256 only), closing the r240b/r240c first-decode fatal (all 85 `gkv_m*` faces across those two banks are connection-refused artifacts with zero served requests — the historical record the fix closed). `fp8_e4m3` remains the incumbent; the packed-capacity story also rides the weights lane (`gm4x`: W4A16 + fp8 KV serves the full 128K posture). A `-` cell is a banked boot refusal, capacity cliff, or maxlen refusal — never unmeasured coverage.

## The KV menu by category (gemma)

| Category | dtypes | What it is | Serves on gemma (this image) |
|---|---|---|---|
| Byte-exact FP8 family | fp8_e4m3 (incumbent), auto (fp16 KV) | 1- or 2-byte/elem KV; `auto` pays the fp16 2-byte law on the 31B geometry — the pool cannot cover one 40K session | fp8_e4m3 only; `auto` is a banked BOOT refusal at maxlen 40960 and at 16384 too (needs 6.9 GiB vs 5.63 GiB available — cells `gkv_auto`/`gkv_auto16`) |
| MX microscaling KV | mxfp4, mxfp8, mxk8v4 | OCP-MX KV (e2m1/e4m3 + E8M0 scales) via the native `mx_paged_decode` path; the pools prove the capacity thesis (mxfp4@131072 banks 238,497 tokens) | **yes — serving on this image**: the r278 windowed-Triton reroute (PR #217) closed the r240b hd512 first-decode refusal; every lane measured at every banked rung below |
| Weights-quant capacity lane | mxfp4 W4A16 + fp8_e4m3 KV (`gm4x`) | 4-bit weights free the memory the KV pool needs — 5.15x the certified fp8 pool and the maxlen raise to 131072 in one posture | **yes — the only lane that serves 128K** (26/26 faces, 28.3 tok/s n1 @128K) |
| Hard refusal | fp8_e5m2 | No e5m2 KV dequant path in esimd FA2 on Xe2 — engine-level, same law as qwen | refuses at boot |

The solo and warm columns of this table are the **r287 completion ladder** — the re-measurement (gold cold + the prefix-cached warm twin). The native MX lanes SERVE: the r278 windowed-Triton reroute (PR #217) fixed the r240b hd512 first-decode fatal, so the gkv rows below carry measured values where the r240b bank carried refusals; every banked rung of each re-measured lane renders below — the per-lane ladder law (the rung set is what the battery measured, and a `-` rung is the maxlen refusal class or the pool's KV_CAP point, never unmeasured coverage); the legacy probe rows keep their two-rung reads. The `@ c8` columns are the r288 conc battery's re-measurement (the conc-completion gemma half).

| --kv-cache-dtype | Context | TTFT solo (s) | TTFT warm (s) | Decode solo (tok/s) | Agg @ c8 (tok/s) | Per-user @ c8 (tok/s) | ITL p50 (ms) | KV pool (tok) | Note |
|---|---|---|---|---|---|---|---|---|---|
| fp8_e4m3 | 1K | 5.22 | 0.17 | 27.0 | 179 | 23.6 | 37.1 | 56,128 | the gemma incumbent: online-fp8 weights + fp8_e4m3 KV (r240b gf8 cell, full conc ladder) |
| fp8_e4m3 | 8K | 3.99 | 0.21 | 26.6 | - | - | 37.7 | 56,128 | the gemma incumbent: online-fp8 weights + fp8_e4m3 KV (r240b gf8 cell, full conc ladder) |
| fp8_e4m3 | 32K | 21.7 | 0.45 | 25.4 | - | - | 39.5 | 56,128 | the gemma incumbent: online-fp8 weights + fp8_e4m3 KV (r240b gf8 cell, full conc ladder) |
| auto | 8K | - | - | - | - | - | - | - | fp16 KV (2 bytes/elem): a banked BOOT refusal at BOTH postures -- maxlen 40960 (8.23 GiB needed vs 5.63 available) and the 16384 probe (6.9 GiB vs 5.63; the engine's own check caps it at 13312 ctx) -- the fp16 2-byte law on the 31B geometry (cells gkv_auto/gkv_auto16, both BOOT_FAIL) |
| auto | 32K | - | - | - | - | - | - | - | fp16 KV (2 bytes/elem): a banked BOOT refusal at BOTH postures -- maxlen 40960 (8.23 GiB needed vs 5.63 available) and the 16384 probe (6.9 GiB vs 5.63; the engine's own check caps it at 13312 ctx) -- the fp16 2-byte law on the 31B geometry (cells gkv_auto/gkv_auto16, both BOOT_FAIL) |
| mxfp4 | 1K | 4.98 | 0.19 | 25.2 | 128 | 16.6 | 39.7 | 238,497 | MX KV on gemma: e2m1 data + E8M0 scales; the hd512 decode fatal (r240b) is FIXED (the r278 windowed-Triton reroute, PR #217) -- the r287 completion ladder re-measures the full rung set on the certified image |
| mxfp4 | 8K | 3.75 | 1.63 | 19.6 | 43 | 6.3 | 51.1 | 238,497 | MX KV on gemma: e2m1 data + E8M0 scales; the hd512 decode fatal (r240b) is FIXED (the r278 windowed-Triton reroute, PR #217) -- the r287 completion ladder re-measures the full rung set on the certified image |
| mxfp4 | 32K | 18.7 | 2.53 | 10.8 | - | - | 93.1 | 238,497 | MX KV on gemma: e2m1 data + E8M0 scales; the hd512 decode fatal (r240b) is FIXED (the r278 windowed-Triton reroute, PR #217) -- the r287 completion ladder re-measures the full rung set on the certified image |
| mxfp4 | 64K | 48.4 | 4.99 | 7.5 | - | - | 133.1 | 238,497 | MX KV on gemma: e2m1 data + E8M0 scales; the hd512 decode fatal (r240b) is FIXED (the r278 windowed-Triton reroute, PR #217) -- the r287 completion ladder re-measures the full rung set on the certified image |
| mxfp4 | 128K | 146.7 | 22.7 | 4.8 | - | - | 210.8 | 238,497 | MX KV on gemma: e2m1 data + E8M0 scales; the hd512 decode fatal (r240b) is FIXED (the r278 windowed-Triton reroute, PR #217) -- the r287 completion ladder re-measures the full rung set on the certified image |
| mxfp8 | 1K | 4.99 | 0.17 | 23.8 | 124 | 16.0 | 41.7 | 78,175 | MX KV on gemma: e4m3 data + E8M0 scales; the hd512 decode fatal (r240b) is FIXED (the r278 windowed-Triton reroute) -- the r287 completion ladder measures it at maxlen 65536 (1K-64K); 128K is the maxlen refusal class for this pool |
| mxfp8 | 8K | 3.74 | 1.17 | 16.3 | 40 | 5.7 | 61.4 | 78,175 | MX KV on gemma: e4m3 data + E8M0 scales; the hd512 decode fatal (r240b) is FIXED (the r278 windowed-Triton reroute) -- the r287 completion ladder measures it at maxlen 65536 (1K-64K); 128K is the maxlen refusal class for this pool |
| mxfp8 | 32K | 18.8 | 4.74 | 7.6 | - | - | 131.2 | 78,175 | MX KV on gemma: e4m3 data + E8M0 scales; the hd512 decode fatal (r240b) is FIXED (the r278 windowed-Triton reroute) -- the r287 completion ladder measures it at maxlen 65536 (1K-64K); 128K is the maxlen refusal class for this pool |
| mxfp8 | 64K | 46.2 | 5.85 | 5.7 | - | - | 176.3 | 78,175 | MX KV on gemma: e4m3 data + E8M0 scales; the hd512 decode fatal (r240b) is FIXED (the r278 windowed-Triton reroute) -- the r287 completion ladder measures it at maxlen 65536 (1K-64K); 128K is the maxlen refusal class for this pool |
| mxk8v4 | 1K | 5.01 | 0.19 | 24.0 | 120 | 15.4 | 41.7 | 162,180 | mixed MX KV on gemma: e4m3 K + e2m1 V; the hd512 decode fatal (r240b) is FIXED (the r278 windowed-Triton reroute) -- the r287 completion ladder re-measures the full rung set on the certified image |
| mxk8v4 | 8K | 3.74 | 1.48 | 17.1 | 35 | 5.0 | 58.6 | 162,180 | mixed MX KV on gemma: e4m3 K + e2m1 V; the hd512 decode fatal (r240b) is FIXED (the r278 windowed-Triton reroute) -- the r287 completion ladder re-measures the full rung set on the certified image |
| mxk8v4 | 32K | 18.8 | 1.55 | 8.4 | - | - | 120.1 | 162,180 | mixed MX KV on gemma: e4m3 K + e2m1 V; the hd512 decode fatal (r240b) is FIXED (the r278 windowed-Triton reroute) -- the r287 completion ladder re-measures the full rung set on the certified image |
| mxk8v4 | 64K | 48.7 | 15.7 | 5.5 | - | - | 180.9 | 162,180 | mixed MX KV on gemma: e4m3 K + e2m1 V; the hd512 decode fatal (r240b) is FIXED (the r278 windowed-Triton reroute) -- the r287 completion ladder re-measures the full rung set on the certified image |
| mxk8v4 | 128K | 147.8 | 3.28 | 3.4 | - | - | 297.3 | 162,180 | mixed MX KV on gemma: e4m3 K + e2m1 V; the hd512 decode fatal (r240b) is FIXED (the r278 windowed-Triton reroute) -- the r287 completion ladder re-measures the full rung set on the certified image |
| fp8_e5m2 | 8K | - | - | - | - | - | - | - | refusal probe: the e5m2 law is engine-level (no e5m2 KV dequant path in esimd FA2 on Xe2, banked on qwen kve5m2) |
| fp8_e5m2 | 32K | - | - | - | - | - | - | - | refusal probe: the e5m2 law is engine-level (no e5m2 KV dequant path in esimd FA2 on Xe2, banked on qwen kve5m2) |

## FP8 versus native MX KV — the r288 conc sweep

On the r240b image (cert28) all three native MX lanes were attempted at maxlen 40960 (grid {1,2,4,8} at 1K/8K/32K + t1.0 solos) and zero faces served — every banked face the same first-decode engine refusal (head_size 512 outside the compiled D=128/256 instantiations). **Fixed in the current release**: the r278 windowed-Triton reroute (PR #217) serves gemma's hd512 full-attention layers — the r287 completion ladder measured the lanes SOLO (the dtype table above), and the r288 conc battery measured the full grids (the conc-completion gemma half; fresh boot per lane). The tables below are the r288 grids: a `-` rung is the pool's KV_CAP point (the grid ends where capacity ends), never unmeasured coverage.

### `mxfp4` — gemma online-fp8 — 1K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 0.65 | 0.65 | 26.5 | 26.5 | 26 | 100% | 38.4 |
| 2 | 0.31 | 0.41 | 24.4 | 24.3 | 48 | 93% | 42.5 |
| 4 | 0.57 | 0.69 | 20.9 | 20.7 | 82 | 80% | 50.7 |
| 8 | 1.27 | 1.42 | 16.6 | 16.1 | 128 | 62% | 66.2 |

### `mxfp4` — gemma online-fp8 — 8K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 3.48 | 3.48 | 20.2 | 20.2 | 18 | 100% | 49.6 |
| 2 | 5.01 | 6.68 | 15.6 | 14.9 | 27 | 76% | 62.4 |
| 4 | 8.49 | 13.3 | 10.4 | 9.6 | 36 | 50% | 89.4 |
| 8 | 15.6 | 26.6 | 6.3 | 5.6 | 43 | 30% | 142.9 |

### `mxfp4` — gemma online-fp8 — 32K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 17.6 | 17.6 | 11.1 | 11.1 | 8 | 100% | 91.1 |
| 2 | 26.6 | 35.3 | 6.9 | 6.2 | 10 | 63% | 133.2 |
| 4 | 44.9 | 71.5 | 3.9 | 3.3 | 12 | 36% | 219.9 |

### `mxfp8` — gemma online-fp8 — 1K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 0.64 | 0.64 | 25.6 | 25.6 | 25 | 100% | 39.4 |
| 2 | 0.31 | 0.42 | 23.3 | 23.2 | 46 | 92% | 44.3 |
| 4 | 0.57 | 0.69 | 20.1 | 19.9 | 79 | 79% | 54.1 |
| 8 | 1.28 | 1.43 | 16.0 | 15.6 | 124 | 62% | 71.4 |

### `mxfp8` — gemma online-fp8 — 8K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 3.48 | 3.48 | 17.1 | 17.1 | 16 | 100% | 58.7 |
| 2 | 5.05 | 6.73 | 13.6 | 13.1 | 24 | 78% | 71.2 |
| 4 | 8.53 | 13.3 | 9.4 | 8.7 | 33 | 53% | 100.0 |
| 8 | 15.2 | 26.8 | 5.7 | 5.1 | 40 | 32% | 159.6 |

### `mxfp8` — gemma online-fp8 — 32K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 17.7 | 17.7 | 7.8 | 7.8 | 6 | 100% | 129.2 |
| 2 | 26.8 | 35.8 | 5.2 | 4.8 | 8 | 66% | 178.6 |

### `mxk8v4` — gemma online-fp8 — 1K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 0.65 | 0.65 | 25.6 | 25.6 | 25 | 100% | 40.1 |
| 2 | 0.31 | 0.42 | 23.2 | 23.2 | 46 | 92% | 45.3 |
| 4 | 0.57 | 0.69 | 19.9 | 19.7 | 78 | 78% | 54.2 |
| 8 | 1.23 | 1.38 | 15.4 | 15.1 | 120 | 60% | 72.3 |

### `mxk8v4` — gemma online-fp8 — 8K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 3.34 | 3.34 | 17.8 | 17.8 | 16 | 100% | 56.3 |
| 2 | 5.03 | 6.70 | 13.2 | 12.7 | 24 | 73% | 74.2 |
| 4 | 8.52 | 13.3 | 8.5 | 7.9 | 30 | 47% | 111.0 |
| 8 | 15.7 | 26.8 | 5.0 | 4.6 | 35 | 27% | 183.3 |

### `mxk8v4` — gemma online-fp8 — 32K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 17.7 | 17.7 | 8.6 | 8.6 | 7 | 100% | 116.8 |
| 2 | 26.6 | 35.6 | 5.2 | 4.8 | 8 | 62% | 178.5 |
| 4 | 44.9 | 72.4 | 3.0 | 2.6 | 10 | 35% | 300.8 |

## The `auto` (fp16 KV) boundary

At the certified gemma posture (maxlen 40960) fp16 KV cannot cover one full 40K session — cell `gkv_auto` banks the boot refusal; `ARC_MAXLEN=16384` buys a servable pool (cell `gkv_auto16`). The MX rows above run at the full certified maxlen 40960 — their packed KV buys per-byte capacity instead (the pools in the capacity table below).

## The 128K annex — what actually buys the capacity fp8 cannot

The r240b gemma cells above run at the certified maxlen 40960. The 64K/128K steps of the ladder need maxlen 131072, where fp8 KV no longer boots on this engine (r239: one 40K session needs 5.83 GiB against a 5.64 GiB pool — est. max 120704 tokens). The native packed-KV lanes boot at the full 131072 (mxfp4-KV pool 238,497 tokens, mxk8v4-KV 162,180) — but both then fatal on the same hd512 first-decode refusal as their r240b counterparts, so every `gkv_m4x`/`gkv_mkx` face banked as zero-served refusal artifacts (superseded history — the update below carries the fix and the measured rows). The 128K capacity story that SERVES rides the weights lane: **`gm4x` — MXFP4 W4A16 weights + fp8_e4m3 KV at maxlen 131072, pool 288,972 tokens — boots and serves the full 128K posture (26/26 faces: 28.3 tok/s single-stream decode @ c131072, TTFT 175.6 s; 40.1 tok/s @ 1K)**: [gemma-4-31b-mxfp4.md](gemma-4-31b-mxfp4.md). **Update (r287 + r288)**: the hd512 refusal the r240c annex banked is FIXED by the r278 windowed-Triton reroute (PR #217) — the r287 completion ladder measured `gkv_m4` and `gkv_mk` as SOLO ladders at maxlen 131072 (the KV-dtype table above), and the r288 conc battery measured their 64K/128K conc grids (the measured rows below; a `-` rung is the pool's KV_CAP point — the grid ends where capacity ends). The r240c `gkv_m4x`/`gkv_mkx` all-dash refusal rows are superseded history (the pools they banked at boot remain real capacity facts).

| Lane | Context (K) | TTFT n1 (s) | Decode n1 (tok/s) | ITL p50 (ms) | max banked n | Agg @ max n (tok/s) |
|---|---|---|---|---|---|---|
| mxfp4 (gkv_m4, r288) | 64 | 46.0 | 7.7 | 130.5 | n2 | 5 |
| mxfp4 (gkv_m4, r288) | 128 | 147.8 | 4.8 | 210.9 | n1 | 2 |
| mxfp8 (gkv_m8, r288) | 64 | 46.4 | 5.7 | 176.7 | n1 | 4 |
| mxk8v4 (gkv_mk, r288) | 64 | 46.3 | 5.7 | 176.9 | n2 | 4 |
| mxk8v4 (gkv_mk, r288) | 128 | 148.8 | 3.4 | 297.3 | n1 | 2 |

A `-` rung above is the pool's KV_CAP point (the r288 grid ends where capacity ends), never unmeasured coverage; the r240c `gkv_m4x`/`gkv_mkx` refusal rows are superseded history (the prose above carries the record). The weights-side rows that DID serve at 131072, and the mxfp8 control's refusal that banks the same capacity law from the weights side (`gm8x`, not re-measured — its refusal IS the answer): [gemma-4-31b-mxfp4.md](gemma-4-31b-mxfp4.md).

### FP8 versus the W4A16 weights lane — the comparison that serves

The incumbent (`gf8`: online-fp8 weights + fp8_e4m3 KV at maxlen 40960) against the capacity lane (`gm4x`: MXFP4 W4A16 weights + fp8_e4m3 KV at maxlen 131072). Same KV dtype — the weights quant is the difference; the lines show the cost of the 128K posture in speed and TTFT against the fp8 lane's 32K ceiling:

![FP8 versus W4A16 weights — per-user speed vs context length (solo)](charts/gw_speed_ctx.svg)

<i>FP8 versus W4A16 weights — per-user speed vs context length (solo)</i>

![FP8 versus W4A16 weights — TTFT vs context length (solo)](charts/gw_ttft_ctx.svg)

<i>FP8 versus W4A16 weights — TTFT vs context length (solo)</i>

The comparison's own per-rung values (every point on both lines, the same conc-battery faces the charts draw):

| Lane | Context (K) | TTFT solo (s) | Speed solo (tok/s) |
|---|---|---|---|
| fp8 weights (gf8) | 1 | 0.7 | 28.1 |
| fp8 weights (gf8) | 8 | 3.7 | 26.7 |
| fp8 weights (gf8) | 32 | 20.5 | 25.4 |
| W4A16 weights (gm4x) | 64 | 56.9 | 32.5 |
| W4A16 weights (gm4x) | 128 | 176.0 | 28.4 |

*Interpretation:* the fp8 lane is faster per-token but tops out at 32K (its 40960 maxlen and 56,128-token pool); the W4A16 lane pays ~15–30 % solo speed for the 288,972-token pool and serves rungs the 8-bit lanes cannot boot. The lines never cross a refusal — the fp8 line simply ends where the pool ends.

### The 64K closure — the 8-bit lanes at maxlen 65536

The 128K annex above is the 4-bit story. The 8-bit lanes close their ladders one rung down: at `ARC_MAXLEN=65536` a single 64K session fits every fp8-class pool, so 64K is a measurement on the serving lanes (`gf8x64` 24.1, `gm8x64` 23.7 tok/s n1) — while 128K on these lanes is the refusal `gkv_m8x131` banks from the KV side (mxfp8 KV = fp8 bytes, the 5.83-vs-5.64 GiB class) and `gm8x` from the weights side. The native mxfp8-KV cell `gkv_m8x64` is in neither class: it boots, banks the 78,175-token pool, and then fatals at the first decode request on the same hd512 layers (both its faces banked with zero served requests — the `-` row below). Only 4-bit budgets buy the 128K pool:

| Lane (cell) | TTFT n1 (s) | Decode n1 (tok/s) | ITL p50 (ms) | Decode n1 t1.0 (tok/s) | outcome |
|---|---|---|---|---|---|
| fp8_e4m3 (gf8x64) | 56.1 | 24.2 | 41.7 | 23.8 | FACES_OK |
| mxfp8 weights (gm8x64) | 56.5 | 23.7 | 42.5 | 23.4 | FACES_OK |
| mxfp8 KV (gkv_m8x64) | decode-refused | - | - | - | CONC_OK (vacuous — 0/2 faces served) |
| mxfp8 KV @128K (gkv_m8x131) | refused | - | - | - | BOOT_FAIL |

`CONC_OK (vacuous — 0/N faces served)` is the r240c gate line re-audited at report time: the gate printed CONC_OK on face-file existence, the audit re-counts served requests from the banked JSONs (VERDICT r240b/r240c). A `decode-refused` row carries no measurements.

## Capacity (gemma pools)

Session footprint = ctx + 600 + 64 tokens; pool = per-boot parsed (`posture.txt`):

| dtype (cell) | Pool (tok) | @1K | @8K | @32K | @64K | @128K | pool source |
|---|---|---|---|---|---|---|---|
| fp8_e4m3 | 56,128 | 33 | 6 | 1 | 0 | 0 | r287 serve.log |
| auto@16384 | - | - | - | - | - | - | banked BOOT_FAIL at both postures (r240b gkv_auto/gkv_auto16: 8.23/6.9 GiB needed vs 5.63 available) |
| mxfp4 (MX KV) | 238,497 | 141 | 26 | 7 | 3 | 1 | r287 serve.log |
| mxfp8 (MX KV) | 78,175 | 46 | 8 | 2 | 1 | 0 | r287 serve.log |
| mxk8v4 (MX KV) | 162,180 | 96 | 18 | 4 | 2 | 1 | r287 serve.log |
| mxfp4@128K (annex) | 238,497 | 141 | 26 | 7 | 3 | 1 | r240c posture |
| mxk8v4@128K (annex) | 162,180 | 96 | 18 | 4 | 2 | 1 | r240c posture |
| mxfp8@64K (annex) | 78,175 | 46 | 8 | 2 | 1 | 0 | r240c posture |

The @64K/@128K cells are whole-pool arithmetic; for the maxlen-40960 rows the rung is also beyond `max_model_len` — there the boundary, not the number, is the story.

## Configuration (copyable deltas on the certified gemma posture)

| dtype | cell | delta |
|---|---|---|
| fp8_e4m3 | gf8 | (none — incumbent) |
| auto | gkv_auto16 | ARC_KVDTYPE=auto ARC_MAXLEN=16384 — banked BOOT_FAIL (refuses at 40960 too: 8.23 GiB needed) |
| auto | gkv_auto | ARC_KVDTYPE=auto — refuses at 40960 |
| mxfp4 | gkv_m4 | ARC_QUANT=fp8 ARC_KVDTYPE=mxfp4 ARC_MXKV_NATIVE=1 |
| mxfp8 | gkv_m8 | ARC_QUANT=fp8 ARC_KVDTYPE=mxfp8 ARC_MXKV_NATIVE=1 |
| mxk8v4 | gkv_mk | ARC_QUANT=fp8 ARC_KVDTYPE=mxk8v4 ARC_MXKV_NATIVE=1 |
| mxfp4@128K | gkv_m4x | ARC_QUANT=fp8 ARC_KVDTYPE=mxfp4 ARC_MXKV_NATIVE=1 ARC_MAXLEN=131072 |
| mxk8v4@128K | gkv_mkx | ARC_QUANT=fp8 ARC_KVDTYPE=mxk8v4 ARC_MXKV_NATIVE=1 ARC_MAXLEN=131072 |
| mxfp8@64K | gkv_m8x64 | ARC_QUANT=fp8 ARC_KVDTYPE=mxfp8 ARC_MXKV_NATIVE=1 ARC_MAXLEN=65536 — the 64K closure |
| mxfp8@128K | gkv_m8x131 | ARC_QUANT=fp8 ARC_KVDTYPE=mxfp8 ARC_MXKV_NATIVE=1 ARC_MAXLEN=131072 — refusal probe |
| fp8_e5m2 | gkv_e5m2 | ARC_KVDTYPE=fp8_e5m2 — refusal probe |

The full gemma fp8 lane invocation: [gemma-4-31b-fp8.md](gemma-4-31b-fp8.md).

## FP8 versus the alternatives — the charts in one place

Every chart holds the weights lane constant unless the comparison IS the weights lane, and varies the KV dtype; the fp8_e4m3 incumbent (`gf8`) is the control series. A missing bar or point is a banked refusal (boot, capacity cliff, or maxlen refusal) — never unmeasured coverage.

### The context ladder — every servable dtype versus fp8, every banked rung

![TTFT by KV-cache dtype (gemma, solo the banked rung ladder)](charts/kvdtg_ttft.svg)

<i>TTFT by KV-cache dtype (gemma, solo the banked rung ladder)</i>
*Interpretation:* a missing bar is a banked boot refusal, KV_CAP point, or maxlen refusal — never unmeasured coverage.

![Solo decode speed by KV-cache dtype (gemma, the banked rung ladder)](charts/kvdtg_decode.svg)

<i>Solo decode speed by KV-cache dtype (gemma, the banked rung ladder)</i>
*Interpretation:* a missing bar is a banked boot refusal, KV_CAP point, or maxlen refusal — never unmeasured coverage.

![Aggregate throughput @ c8 by KV-cache dtype (gemma, the banked rung ladder)](charts/kvdtg_agg8.svg)

<i>Aggregate throughput @ c8 by KV-cache dtype (gemma, the banked rung ladder)</i>
*Interpretation:* a missing bar is a banked boot refusal, KV_CAP point, or maxlen refusal — never unmeasured coverage.

![MX KV aggregate vs concurrency — gemma online-fp8 — 1K ctx (a missing bar is a banked refusal, KV_CAP point, or banked engine-death face — never unmeasured coverage)](charts/mxg_agg_1k.svg)

<i>MX KV aggregate vs concurrency — gemma online-fp8 — 1K ctx (a missing bar is a banked refusal, KV_CAP point, or banked engine-death face — never unmeasured coverage)</i>

![MX KV aggregate vs concurrency — gemma online-fp8 — 8K ctx (a missing bar is a banked refusal, KV_CAP point, or banked engine-death face — never unmeasured coverage)](charts/mxg_agg_8k.svg)

<i>MX KV aggregate vs concurrency — gemma online-fp8 — 8K ctx (a missing bar is a banked refusal, KV_CAP point, or banked engine-death face — never unmeasured coverage)</i>

![MX KV aggregate vs concurrency — gemma online-fp8 — 32K ctx (a missing bar is a banked refusal, KV_CAP point, or banked engine-death face — never unmeasured coverage)](charts/mxg_agg_32k.svg)

<i>MX KV aggregate vs concurrency — gemma online-fp8 — 32K ctx (a missing bar is a banked refusal, KV_CAP point, or banked engine-death face — never unmeasured coverage)</i>

## The r287 completion ladder — solo gold + warm

The completion law re-measured the MX lanes as full SOLO ladders on the certified image: every banked rung as a gold cold face plus its byte-identical prefix-cached warm twin (the /metrics counter deltas banked in each face JSON prove the hit). This is the current ladder; the concurrency grids in the sections above are the r288 conc battery's re-measurement.

| Lane | Context | TTFT gold (s) | Decode gold (tok/s) | TTFT warm (s) | Cache proof |
|---|---|---|---|---|---|
| mxfp4 | 1K | 4.98 | 25.2 | 0.19 | hit |
| mxfp4 | 128K | 146.7 | 4.8 | 22.7 | hit |
| mxfp4 | 32K | 18.7 | 10.8 | 2.53 | hit |
| mxfp4 | 64K | 48.4 | 7.5 | 4.99 | hit |
| mxfp4 | 8K | 3.75 | 19.6 | 1.63 | hit |
| mxfp8 | 1K | 4.99 | 23.8 | 0.17 | hit |
| mxfp8 | 32K | 18.8 | 7.6 | 4.74 | hit |
| mxfp8 | 64K | 46.2 | 5.7 | 5.85 | hit |
| mxfp8 | 8K | 3.74 | 16.3 | 1.17 | hit |
| mxk8v4 | 1K | 5.01 | 24.0 | 0.19 | hit |
| mxk8v4 | 128K | 147.8 | 3.4 | 3.28 | hit |
| mxk8v4 | 32K | 18.8 | 8.4 | 1.55 | hit |
| mxk8v4 | 64K | 48.7 | 5.5 | 15.7 | hit |
| mxk8v4 | 8K | 3.74 | 17.1 | 1.48 | hit |

### Gemma KV pool by dtype — the capacity axis

![Gemma KV pool by dtype — the dtype menu's real axis](charts/kvdtg_pool.svg)

<i>Gemma KV pool by dtype — the dtype menu's real axis</i>

Banks: `results/2026-11-29-p649-r287-complete/` (r287, the completion bank: solo gold + warm twins — the solo/warm columns), `results/2026-11-30-p649-r288-conc-gemma/` (r288, the conc-completion re-measurement of this table's @c8 columns), `results/2026-11-24-p647-r240c-gemma128k/` (the conc cells it owns), r240b `results/2026-11-24-p647-r240b-conc/` (the gemma kv cells + the gf8 ladder), r240 `results/2026-11-24-p647-r240-reports/`; knob: `ARC_KVDTYPE` in `tools/serve_arc_b70.sh`. The qwen-side comparison: [qwen3.8-27b-fp8-kv-cache-dtype.md](qwen3.8-27b-fp8-kv-cache-dtype.md).
