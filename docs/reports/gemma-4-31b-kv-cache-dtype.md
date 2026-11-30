# Gemma-4-31B — KV-cache dtype comparison

| Field | Value |
|---|---|
| Model | Gemma-4-31B (60-layer two-head-size hybrid, no MTP head) |
| Posture | online-fp8 weights — constant across every row of this report — TP2, maxlen 40960, LMC off, graphs on |
| Knob | `ARC_KVDTYPE` in `tools/serve_arc_b70.sh` (default `fp8_e4m3`) → `--kv-cache-dtype` |
| Menu | fp8_e4m3 · auto (fp16 KV, maxlen-capped) · mxfp4 · mxfp8 · mxk8v4 (MX KV, native) · fp8_e5m2 (refusal probe) |
| Faces | r240b: the `gf8` ctrl full ladder {1,2,3,4,5,6,7,8} at 1K/8K/32K + t1.0 (14/14 served); the `gkv_m*` MX lanes banked the {1,2,4,8} grid + t1.0 solos but ZERO faces served (hd512 decode refusal below); r240c annex: `gm4x` (W4A16 weights + fp8 KV at maxlen 131072, 26/26 served) carries the 128K story, `gf8x64`/`gm8x64` close the 64K rung (2/2 each), `gkv_m4x`/`gkv_mkx`/`gkv_m8x64` banked the native MX grids but zero faces served, and `gm8x`/`gkv_m8x131` bank the 8-bit 128K refusals |
| Engine | vLLM v0.30.0 — vllm-arc v0.30.0-b70-cert31, TP2 |
| Date | 2026-11-29 |

The gemma-side answer to the question the qwen report asks ([qwen3.8-27b-fp8-kv-cache-dtype.md](qwen3.8-27b-fp8-kv-cache-dtype.md)): what the KV-cache dtype menu buys on the second model. Gemma's geometry sets the terms — no MTP head (every row is spec-free k0 decode), maxlen 40960, and pools roughly an order below qwen's, so high-ctx concurrency points can bank as KV_CAP rows rather than measurements. **The r240b/r240c outcome sets the headline: the native MX-KV menu does not serve gemma on this image.** Every `gkv_m*` lane boots and banks its pool, but the FIRST decode request fatals — gemma's 10 hd512 full-attention layers sit outside the arc7 compiled instantiations (`mx_paged_decode` covers head_size 128/256 only), so all 85 banked `gkv_m*` faces across r240b + r240c are connection-refused artifacts with zero served requests. On gemma, `fp8_e4m3` is the only servable KV dtype; the packed-capacity story rides the weights lane instead (`gm4x`: W4A16 + fp8 KV serves the full 128K posture). A `-` cell is a banked boot refusal, capacity cliff, or this banked decode refusal — never unmeasured coverage.

## The KV menu by category (gemma)

| Category | dtypes | What it is | Serves on gemma (this image) |
|---|---|---|---|
| Byte-exact FP8 family | fp8_e4m3 (incumbent), auto (fp16 KV) | 1- or 2-byte/elem KV; `auto` pays the fp16 2-byte law on the 31B geometry — the pool cannot cover one 40K session | fp8_e4m3 only; `auto` refuses at maxlen 40960, serves at 16384 |
| MX microscaling KV | mxfp4, mxfp8, mxk8v4 | OCP-MX KV (e2m1/e4m3 + E8M0 scales) via the native `mx_paged_decode` path; the pools prove the capacity thesis (mxfp4@131072 banks 238,497 tokens) | **no — the hd512 decode refusal**: gemma's 10 full-attention layers are head_size 512, outside the compiled D=128/256 instantiations; every face is a banked first-decode refusal |
| Weights-quant capacity lane | mxfp4 W4A16 + fp8_e4m3 KV (`gm4x`) | 4-bit weights free the memory the KV pool needs — 5.15x the certified fp8 pool and the maxlen raise to 131072 in one posture | **yes — the only lane that serves 128K** (26/26 faces, 28.3 tok/s n1 @128K) |
| Hard refusal | fp8_e5m2 | No e5m2 KV dequant path in esimd FA2 on Xe2 — engine-level, same law as qwen | refuses at boot |

The solo and warm columns of this table are the **r287 completion ladder** — the cert31 re-measurement (gold cold + the prefix-cached warm twin). On cert31 the native MX lanes SERVE: the r278 windowed-Triton reroute (PR #217) fixed the r240b-era hd512 first-decode fatal, so the gkv rows below carry measured values where the r240b bank carried refusals; the `@ c8` columns ride the r240b conc bank (its gemma MX grids banked refusals) until the r288 conc battery re-measures them.

| --kv-cache-dtype | Context | TTFT solo (s) | TTFT warm (s) | Decode solo (tok/s) | Agg @ c8 (tok/s) | Per-user @ c8 (tok/s) | ITL p50 (ms) | KV pool (tok) | Note |
|---|---|---|---|---|---|---|---|---|---|
| fp8_e4m3 | 8K | 3.99 | 0.21 | 26.6 | - | - | 37.7 | 56,128 | the gemma incumbent: online-fp8 weights + fp8_e4m3 KV (r240b gf8 cell, full conc ladder) |
| fp8_e4m3 | 32K | 21.7 | 0.45 | 25.4 | - | - | 39.5 | 56,128 | the gemma incumbent: online-fp8 weights + fp8_e4m3 KV (r240b gf8 cell, full conc ladder) |
| auto | 8K | - | - | - | - | - | - | - | fp16 KV; refuses at max_model_len 40960 (the certified gemma posture), servable at 16384 |
| auto | 32K | - | - | - | - | - | - | - | fp16 KV; refuses at max_model_len 40960 (the certified gemma posture), servable at 16384 |
| mxfp4 | 8K | 3.75 | 1.63 | 19.6 | - | - | 51.1 | 238,497 | MX KV on gemma: e2m1 data + E8M0 scales; the r240b-era hd512 decode fatal is FIXED on cert31 (the r278 windowed-Triton reroute, PR #217) -- the r287 completion ladder re-measures the full rung set on the certified image |
| mxfp4 | 32K | 18.7 | 2.53 | 10.8 | - | - | 93.1 | 238,497 | MX KV on gemma: e2m1 data + E8M0 scales; the r240b-era hd512 decode fatal is FIXED on cert31 (the r278 windowed-Triton reroute, PR #217) -- the r287 completion ladder re-measures the full rung set on the certified image |
| mxfp8 | 8K | 3.74 | 1.17 | 16.3 | - | - | 61.4 | 78,175 | MX KV on gemma: e4m3 data + E8M0 scales; the r240b-era hd512 decode fatal is FIXED on cert31 (the r278 windowed-Triton reroute) -- the r287 completion ladder measures it at maxlen 65536 (1K-64K); 128K is the maxlen refusal class for this pool |
| mxfp8 | 32K | 18.8 | 4.74 | 7.6 | - | - | 131.2 | 78,175 | MX KV on gemma: e4m3 data + E8M0 scales; the r240b-era hd512 decode fatal is FIXED on cert31 (the r278 windowed-Triton reroute) -- the r287 completion ladder measures it at maxlen 65536 (1K-64K); 128K is the maxlen refusal class for this pool |
| mxk8v4 | 8K | 3.74 | 1.48 | 17.1 | - | - | 58.6 | 162,180 | mixed MX KV on gemma: e4m3 K + e2m1 V; the r240b-era hd512 decode fatal is FIXED on cert31 (the r278 windowed-Triton reroute) -- the r287 completion ladder re-measures the full rung set on the certified image |
| mxk8v4 | 32K | 18.8 | 1.55 | 8.4 | - | - | 120.1 | 162,180 | mixed MX KV on gemma: e4m3 K + e2m1 V; the r240b-era hd512 decode fatal is FIXED on cert31 (the r278 windowed-Triton reroute) -- the r287 completion ladder re-measures the full rung set on the certified image |
| fp8_e5m2 | 8K | - | - | - | - | - | - | - | refusal probe: the e5m2 law is engine-level (no e5m2 KV dequant path in esimd FA2 on Xe2, banked on qwen kve5m2) |
| fp8_e5m2 | 32K | - | - | - | - | - | - | - | refusal probe: the e5m2 law is engine-level (no e5m2 KV dequant path in esimd FA2 on Xe2, banked on qwen kve5m2) |

## FP8 versus native MX KV — the r240b refusal record and the cert31 fix

On the r240b image all three native MX lanes were attempted at maxlen 40960 (grid {1,2,4,8} at 1K/8K/32K + t1.0 solos) and zero faces served — every banked face the same first-decode engine refusal (head_size 512 outside the compiled D=128/256 instantiations). **Cert31 fixes it**: the r278 windowed-Triton reroute (PR #217) serves gemma's hd512 full-attention layers, and the r287 completion ladder re-measures the lanes SOLO on the certified image — the measured rows in the dtype table above. The conc grids remain the r288 battery's rung; the refusal-summary table below is the r240b-era record, kept as the historical census (the pools it banked at boot remain real capacity facts).

### Lane/ctx pairs with banked faces but zero served requests

| Lane | Context (K) | Banked faces | Outcome |
|---|---|---|---|
| mxfp4 | 1 | 5 | first-decode engine refusal (r240b) |
| mxfp4 | 8 | 5 | first-decode engine refusal (r240b) |
| mxfp4 | 32 | 3 | first-decode engine refusal (r240b) |
| mxfp8 | 1 | 5 | first-decode engine refusal (r240b) |
| mxfp8 | 8 | 4 | first-decode engine refusal (r240b) |
| mxfp8 | 32 | 2 | first-decode engine refusal (r240b) |
| mxk8v4 | 1 | 5 | first-decode engine refusal (r240b) |
| mxk8v4 | 8 | 5 | first-decode engine refusal (r240b) |
| mxk8v4 | 32 | 3 | first-decode engine refusal (r240b) |

Outcome detail: first-decode engine refusal (r240b): the engine fatals on gemma's hd512 full-attention layers the instant the first decode request reaches the native MX path (head_size 512 outside the compiled D=128/256 instantiations) -- every face of this lane banks as a connection-refused artifact.

## The `auto` (fp16 KV) boundary

At the certified gemma posture (maxlen 40960) fp16 KV cannot cover one full 40K session — cell `gkv_auto` banks the boot refusal; `ARC_MAXLEN=16384` buys a servable pool (cell `gkv_auto16`). The MX rows above run at the full certified maxlen 40960 — their packed KV buys per-byte capacity instead (the pools in the capacity table below).

## The 128K annex — what actually buys the capacity fp8 cannot

The r240b gemma cells above run at the certified maxlen 40960. The 64K/128K steps of the ladder need maxlen 131072, where fp8 KV no longer boots on this engine (r239: one 40K session needs 5.83 GiB against a 5.64 GiB pool — est. max 120704 tokens). The native packed-KV lanes boot at the full 131072 (mxfp4-KV pool 238,497 tokens, mxk8v4-KV 162,180) — but both then fatal on the same hd512 first-decode refusal as their r240b counterparts, so every `gkv_m4x`/`gkv_mkx` face banked with zero served requests (the all-dash rows below). The 128K capacity story that SERVES rides the weights lane: **`gm4x` — MXFP4 W4A16 weights + fp8_e4m3 KV at maxlen 131072, pool 288,972 tokens — boots and serves the full 128K posture (26/26 faces: 28.3 tok/s single-stream decode @ c131072, TTFT 175.6 s; 40.1 tok/s @ 1K)**: [gemma-4-31b-mxfp4.md](gemma-4-31b-mxfp4.md). **Cert31 update (r287)**: the hd512 refusal the r240c annex banked is FIXED by the r278 windowed-Triton reroute (PR #217) — the r287 completion ladder re-measures `gkv_m4` and `gkv_mk` as SOLO ladders at maxlen 131072 on the certified image, so the native packed-KV lanes now serve the 64K/128K rungs too (the KV-dtype table above); the all-dash rows below remain the r240c-era refusal record.

| Lane | Context (K) | TTFT n1 (s) | Decode n1 (tok/s) | ITL p50 (ms) | max banked n | Agg @ max n (tok/s) |
|---|---|---|---|---|---|---|
| mxfp4 (gkv_m4x) | 1 | - | - | - | - | - |
| mxfp4 (gkv_m4x) | 8 | - | - | - | - | - |
| mxfp4 (gkv_m4x) | 32 | - | - | - | - | - |
| mxfp4 (gkv_m4x) | 64 | - | - | - | - | - |
| mxfp4 (gkv_m4x) | 128 | - | - | - | - | - |
| mxk8v4 (gkv_mkx) | 1 | - | - | - | - | - |
| mxk8v4 (gkv_mkx) | 8 | - | - | - | - | - |
| mxk8v4 (gkv_mkx) | 32 | - | - | - | - | - |
| mxk8v4 (gkv_mkx) | 64 | - | - | - | - | - |
| mxk8v4 (gkv_mkx) | 128 | - | - | - | - | - |

Every `-` row above is the same banked first-decode refusal (hd512 outside the compiled D=128/256 instantiations) — attempted, never served. The weights-side rows that DID serve at 131072, and the mxfp8 controls' refusal that banks the same capacity law from the weights side: [gemma-4-31b-mxfp4.md](gemma-4-31b-mxfp4.md).

### FP8 versus the W4A16 weights lane — the comparison that serves

The incumbent (`gf8`: online-fp8 weights + fp8_e4m3 KV at maxlen 40960) against the capacity lane (`gm4x`: MXFP4 W4A16 weights + fp8_e4m3 KV at maxlen 131072). Same KV dtype — the weights quant is the difference; the lines show the cost of the 128K posture in speed and TTFT against the fp8 lane's 32K ceiling:

![FP8 versus W4A16 weights — per-user speed vs context length (solo)](charts/gw_speed_ctx.svg)

<i>FP8 versus W4A16 weights — per-user speed vs context length (solo)</i>

![FP8 versus W4A16 weights — TTFT vs context length (solo)](charts/gw_ttft_ctx.svg)

<i>FP8 versus W4A16 weights — TTFT vs context length (solo)</i>

![FP8 versus W4A16 weights — aggregate @ c8 vs context length](charts/gw_agg8_ctx.svg)

<i>FP8 versus W4A16 weights — aggregate @ c8 vs context length</i>

*Interpretation:* the fp8 lane is faster per-token but tops out at 32K (its 40960 maxlen and 56,128-token pool); the W4A16 lane pays ~15–30 % solo speed for the 288,972-token pool and serves rungs the 8-bit lanes cannot boot. The lines never cross a refusal — the fp8 line simply ends where the pool ends.

### The 64K closure — the 8-bit lanes at maxlen 65536

The 128K annex above is the 4-bit story. The 8-bit lanes close their ladders one rung down: at `ARC_MAXLEN=65536` a single 64K session fits every fp8-class pool, so 64K is a measurement on the serving lanes (`gf8x64` 24.1, `gm8x64` 23.7 tok/s n1) — while 128K on these lanes is the refusal `gkv_m8x131` banks from the KV side (mxfp8 KV = fp8 bytes, the 5.83-vs-5.64 GiB class) and `gm8x` from the weights side. The native mxfp8-KV cell `gkv_m8x64` is in neither class: it boots, banks the 78,175-token pool, and then fatals at the first decode request on the same hd512 layers (both its faces banked with zero served requests — the `-` row below). Only 4-bit budgets buy the 128K pool:

| Lane (cell) | TTFT n1 (s) | Decode n1 (tok/s) | ITL p50 (ms) | Decode n1 t1.0 (tok/s) | outcome |
|---|---|---|---|---|---|
| fp8_e4m3 (gf8x64) | 56.0 | 24.1 | 41.7 | 23.8 | FACES_OK |
| mxfp8 weights (gm8x64) | 56.4 | 23.7 | 42.5 | 23.4 | FACES_OK |
| mxfp8 KV (gkv_m8x64) | decode-refused | - | - | - | CONC_OK (vacuous — 0/2 faces served) |
| mxfp8 KV @128K (gkv_m8x131) | refused | - | - | - | BOOT_FAIL |

`CONC_OK (vacuous — 0/N faces served)` is the r240c gate line re-audited at report time: the gate printed CONC_OK on face-file existence, the audit re-counts served requests from the banked JSONs (VERDICT r240b/r240c). A `decode-refused` row carries no measurements.

## Capacity (gemma pools)

Session footprint = ctx + 600 + 64 tokens; pool = per-boot parsed (`posture.txt`):

| dtype (cell) | Pool (tok) | @1K | @8K | @32K | @64K | @128K | pool source |
|---|---|---|---|---|---|---|---|
| fp8_e4m3 | 56,128 | 33 | 6 | 1 | 0 | 0 | r287 serve.log |
| auto@16384 | - | - | - | - | - | - |  |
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
| auto | gkv_auto16 | ARC_KVDTYPE=auto ARC_MAXLEN=16384 |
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

Every chart holds the weights lane constant unless the comparison IS the weights lane, and varies the KV dtype; the fp8_e4m3 incumbent (`gf8`) is the control series. A missing bar or point is a banked refusal (boot, capacity cliff, or the hd512 first-decode refusal) — never unmeasured coverage.

### The 8K/32K snapshot — every servable dtype versus fp8

![TTFT by KV-cache dtype (gemma, solo 8K/32K)](charts/kvdtg_ttft.svg)

<i>TTFT by KV-cache dtype (gemma, solo 8K/32K)</i>
*Interpretation:* a missing bar is a banked boot refusal, KV_CAP point, or the hd512 first-decode refusal — never unmeasured coverage.

![Solo decode speed by KV-cache dtype (gemma, 8K/32K)](charts/kvdtg_decode.svg)

<i>Solo decode speed by KV-cache dtype (gemma, 8K/32K)</i>
*Interpretation:* a missing bar is a banked boot refusal, KV_CAP point, or the hd512 first-decode refusal — never unmeasured coverage.

## The r287 completion ladder — solo gold + warm (cert31)

The completion law re-measured the MX lanes as full SOLO ladders on the certified image: every banked rung as a gold cold face plus its byte-identical prefix-cached warm twin (the /metrics counter deltas banked in each face JSON prove the hit). This is the current-era ladder; the concurrency grids in the sections above ride the r241/r240b-era banks until the r288 conc battery re-measures them on cert31.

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

Banks: `results/2026-11-29-p649-r287-complete/` (r287, the completion bank: solo gold + warm twins — the solo/warm columns), `results/2026-11-24-p647-r240c-gemma128k/` (the conc cells it owns), r240b `results/2026-11-24-p647-r240b-conc/` (the gemma kv cells + the gf8 ladder), r240 `results/2026-11-24-p647-r240-reports/`; knob: `ARC_KVDTYPE` in `tools/serve_arc_b70.sh`. The qwen-side comparison: [qwen3.8-27b-fp8-kv-cache-dtype.md](qwen3.8-27b-fp8-kv-cache-dtype.md).
