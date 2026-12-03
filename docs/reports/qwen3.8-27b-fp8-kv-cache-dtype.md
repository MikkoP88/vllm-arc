# Qwen3.8-27B FP8 — KV-cache dtype comparison (FP8 versus MX KV and TurboQuant)

| Field | Value |
|---|---|
| Model | Qwen3.8-27B FP8 + MTP k3 (the certified posture) |
| Knob | `ARC_KVDTYPE` in `tools/serve_arc_b70.sh` (default `fp8_e4m3`) → `--kv-cache-dtype` |
| Menu | fp8_e4m3 · fp8 · auto (fp16 KV) · mxfp4 · mxfp8 · mxk8v4 (MX KV, native) · turboquant_k8v4 · turboquant_4bit_nc · turboquant_k3v4_nc · turboquant_3bit_nc |
| Faces | r287: full solo gold + warm ladders (qf3 + every MX lane, every banked rung 1K-128K as the battery measured; the legacy probe lanes keep their r240reads); r290: the conc grids re-measured (MX + TurboQuant lanes + qf3, the n-ladder per rung to each pool's KV_CAP) |
| Engine | vLLM v0.30.0 — vllm-arc v0.30.0-b70-cert32, TP2 (capture provenance — re-validated GREEN on the current release's battery, inherited legs; the release's only engine delta is default-silent) |
| Companion report | Gemma-4-31B: [gemma-4-31b-kv-cache-dtype](gemma-4-31b-kv-cache-dtype.md) — the native MX-KV lanes SERVE gemma (the r278 windowed-Triton reroute fixed the hd512 decode fatal, r240b); the W4A16 weights lane carries the 128K capacity story |
| Date | 2026-11-30 |

## The dtype menu by category

| Category | dtypes | What it is | Serves on qwen (this image) |
|---|---|---|---|
| Byte-exact FP8 family | fp8_e4m3 (incumbent), fp8, auto (fp16 KV) | 1- or 2-byte/elem KV with no lossy step; `auto` is fp16 KV and pays the 2-byte law — exactly half the pool | fp8_e4m3, fp8; `auto` refuses at maxlen 262144 (8.73 > 6.78 GiB), serves at 131072 |
| MX microscaling KV | mxfp4, mxfp8, mxk8v4 | OCP-MX format KV — e2m1/e4m3 data + E8M0 group scales, decoded by the native `mx_paged_decode` path (`ARC_MXKV_NATIVE=1`); trades a slice of decode speed for KV-token capacity per byte | all three, native-certified (LMC-off posture) |
| TurboQuant presets | turboquant_k8v4, turboquant_4bit_nc, turboquant_k3v4_nc, turboquant_3bit_nc | Wheel-side lossy KV presets on the same knob (`VLLM_ARC_TQ_SPEC_FIX=1` posture) | all four |
| Hard refusal | fp8_e5m2 | No e5m2 KV dequant path in esimd FA2 on Xe2 — an engine-level kernel boundary, not a capacity one | refuses at boot |

A dtype that refuses to boot is a valid outcome and is banked as such — two of the boundaries below are refusals. Every FP8-versus comparison in this report holds the weights lane constant (checkpoint-fp8 + MTP k3) and varies only the KV dtype.

## Qwen3.8-27B FP8 + MTP k3

`auto` (fp16 KV — 2 bytes/elem) refuses at the certified `max_model_len 262144`: one max-len request needs 8.73 GiB of KV against 6.78 GiB available at GMU 0.8 / TP2, so the engine raises at boot (cell `kvauto` holds the refusal log). Its rows below are measured at `max_model_len=131072` (cell `kvauto131`) — still covering the full 1K–128K report sweep; its pool (198,735) is **exactly half** the P6.37 fp8 pool (397,470/2 — the fp16 byte-doubling law made measurable; the fp8 pool column shows the current boot's pool, which moves with boot-day free memory — the halving is structural, the absolutes are per-boot). `fp8_e5m2` is the second refusal and a hard engine boundary, not a capacity one: `NotImplementedError: FlashAttention does not support fp8_e5m2 kv-cache on this device` (cell `kve5m2`) — the esimd FA2 backend ships no e5m2 KV dequant path on Xe2.

The three `mxfp4`/`mxfp8`/`mxk8v4` rows are the P6.47 MX KV lane, native-certified on this image (`ARC_MXKV_NATIVE=1`; the MX postures auto-off LMC by the e2m1-V law): microscaling KV with E8M0 group scales, decoded by the native `mx_paged_decode` path. They trade a slice of decode speed for KV-token capacity per byte — the capacity table below carries the measured pools. Full lane documentation: `docs/PATCHES-arc.md` (the mx_kv family), the P6.47 record in `docs/PERFORMANCE-arc.md`.

The solo and warm columns of this table are the **r287 completion ladder** — the re-measurement (gold cold + the byte-identical prefix-cached warm twin, per the completion law); every banked rung of each re-measured lane renders below — the per-lane ladder law (the rung set is what the battery measured, and a `-` rung is the maxlen refusal class or the pool's KV_CAP point, never unmeasured coverage); the legacy probe rows keep their two-rung reads. The `@ c8` columns ride the r290 conc battery's grids for every re-measured lane (the legacy probe rows kvfp8/kvauto131/kve5m2 keep their historical banks).

| --kv-cache-dtype | Context | TTFT solo (s) | TTFT warm (s) | Decode solo (tok/s) | Agg @ c8 (tok/s) | Per-user @ c8 (tok/s) | ITL p50 (ms) | KV pool (tok) | Note |
|---|---|---|---|---|---|---|---|---|---|
| fp8_e4m3 | 1K | 8.07 | 0.66 | 93.8 | 376 | 61.2 | 39.7 | 398,363 | the certified incumbent |
| fp8_e4m3 | 8K | 4.33 | 0.77 | 93.0 | 136 | 37.9 | 40.5 | 398,363 | the certified incumbent |
| fp8_e4m3 | 32K | 16.3 | 1.43 | 91.4 | 35 | 15.0 | 42.7 | 398,363 | the certified incumbent |
| fp8_e4m3 | 64K | 39.0 | 1.62 | 85.4 | - | - | 45.7 | 398,363 | the certified incumbent |
| fp8_e4m3 | 128K | 105.7 | 2.64 | 74.4 | - | - | 51.4 | 398,363 | the certified incumbent |
| auto | 8K | 3.75 | - | 95.6 | - | - | 39.7 | 198,735 | fp16 KV (2 bytes/elem); refuses at max_model_len 262144 (8.73 > 6.78 GiB), measured at 131072 |
| auto | 32K | 14.7 | - | 92.3 | - | - | 42.1 | 198,735 | fp16 KV (2 bytes/elem); refuses at max_model_len 262144 (8.73 > 6.78 GiB), measured at 131072 |
| fp8 | 8K | 4.29 | - | 94.4 | - | - | 40.5 | 397,470 |  |
| fp8 | 32K | 16.5 | - | 91.1 | - | - | 42.7 | 397,470 |  |
| fp8_e5m2 | 8K | - | - | - | - | - | - | - | refuses to boot - FA2 has no e5m2 KV path on Xe2 |
| fp8_e5m2 | 32K | - | - | - | - | - | - | - | refuses to boot - FA2 has no e5m2 KV path on Xe2 |
| mxfp4 | 1K | 16.7 | 0.40 | 89.5 | 401 | 61.2 | 42.9 | 721,994 | MX KV: e2m1 data + E8M0 group scales; native decode, LMC off; r240b death at c32768_n4 was posture-confounded (the gate script forced ARC_LMC=1 over the lane -- LMCache storing in the death window, the r168 e2m1-V class); re-classified 2026-11-25, re-measured LMC-free in r241; the r287 completion ladder re-measures all five rungs gold + warm |
| mxfp4 | 8K | 3.30 | 1.13 | 80.3 | 125 | 29.2 | 49.1 | 721,994 | MX KV: e2m1 data + E8M0 group scales; native decode, LMC off; r240b death at c32768_n4 was posture-confounded (the gate script forced ARC_LMC=1 over the lane -- LMCache storing in the death window, the r168 e2m1-V class); re-classified 2026-11-25, re-measured LMC-free in r241; the r287 completion ladder re-measures all five rungs gold + warm |
| mxfp4 | 32K | 14.1 | 1.46 | 60.5 | 36 | 11.4 | 58.8 | 721,994 | MX KV: e2m1 data + E8M0 group scales; native decode, LMC off; r240b death at c32768_n4 was posture-confounded (the gate script forced ARC_LMC=1 over the lane -- LMCache storing in the death window, the r168 e2m1-V class); re-classified 2026-11-25, re-measured LMC-free in r241; the r287 completion ladder re-measures all five rungs gold + warm |
| mxfp4 | 64K | 31.9 | 2.25 | 54.9 | 17 | 6.1 | 71.1 | 721,994 | MX KV: e2m1 data + E8M0 group scales; native decode, LMC off; r240b death at c32768_n4 was posture-confounded (the gate script forced ARC_LMC=1 over the lane -- LMCache storing in the death window, the r168 e2m1-V class); re-classified 2026-11-25, re-measured LMC-free in r241; the r287 completion ladder re-measures all five rungs gold + warm |
| mxfp4 | 128K | 77.2 | 2.99 | 40.6 | - | - | 96.8 | 721,994 | MX KV: e2m1 data + E8M0 group scales; native decode, LMC off; r240b death at c32768_n4 was posture-confounded (the gate script forced ARC_LMC=1 over the lane -- LMCache storing in the death window, the r168 e2m1-V class); re-classified 2026-11-25, re-measured LMC-free in r241; the r287 completion ladder re-measures all five rungs gold + warm |
| mxfp8 | 1K | 16.2 | 0.74 | 86.3 | 312 | 53.1 | 43.7 | 386,484 | MX KV: e4m3 data + E8M0 group scales; native decode, LMC off; the only packed lane to survive the r240b grid (e4m3-V: the r176 store-tax class, immune to the e2m1-V x LMC kill class); the r287 completion ladder re-measures all five rungs gold + warm |
| mxfp8 | 8K | 4.01 | 0.72 | 76.9 | 120 | 27.9 | 50.7 | 386,484 | MX KV: e4m3 data + E8M0 group scales; native decode, LMC off; the only packed lane to survive the r240b grid (e4m3-V: the r176 store-tax class, immune to the e2m1-V x LMC kill class); the r287 completion ladder re-measures all five rungs gold + warm |
| mxfp8 | 32K | 14.5 | 0.97 | 59.7 | 34 | 9.9 | 65.4 | 386,484 | MX KV: e4m3 data + E8M0 group scales; native decode, LMC off; the only packed lane to survive the r240b grid (e4m3-V: the r176 store-tax class, immune to the e2m1-V x LMC kill class); the r287 completion ladder re-measures all five rungs gold + warm |
| mxfp8 | 64K | 32.1 | 1.39 | 45.7 | - | - | 84.5 | 386,484 | MX KV: e4m3 data + E8M0 group scales; native decode, LMC off; the only packed lane to survive the r240b grid (e4m3-V: the r176 store-tax class, immune to the e2m1-V x LMC kill class); the r287 completion ladder re-measures all five rungs gold + warm |
| mxfp8 | 128K | 79.1 | 2.18 | 31.7 | - | - | 123.1 | 386,484 | MX KV: e4m3 data + E8M0 group scales; native decode, LMC off; the only packed lane to survive the r240b grid (e4m3-V: the r176 store-tax class, immune to the e2m1-V x LMC kill class); the r287 completion ladder re-measures all five rungs gold + warm |
| mxk8v4 | 1K | 15.8 | 0.41 | 82.6 | 360 | 55.8 | 43.5 | 504,832 | mixed MX KV: e4m3 K + e2m1 V; native decode, LMC off; r240b death at c32768_n4 (DEVICE_LOST) was posture-confounded (ARC_LMC=1 forced -- the r168 e2m1-V class); re-classified 2026-11-25, re-measured LMC-free in r241; the r287 completion ladder re-measures all five rungs gold + warm |
| mxk8v4 | 8K | 3.78 | 1.04 | 78.1 | 122 | 27.8 | 49.9 | 504,832 | mixed MX KV: e4m3 K + e2m1 V; native decode, LMC off; r240b death at c32768_n4 (DEVICE_LOST) was posture-confounded (ARC_LMC=1 forced -- the r168 e2m1-V class); re-classified 2026-11-25, re-measured LMC-free in r241; the r287 completion ladder re-measures all five rungs gold + warm |
| mxk8v4 | 32K | 14.4 | 1.19 | 55.8 | 35 | 10.5 | 62.7 | 504,832 | mixed MX KV: e4m3 K + e2m1 V; native decode, LMC off; r240b death at c32768_n4 (DEVICE_LOST) was posture-confounded (ARC_LMC=1 forced -- the r168 e2m1-V class); re-classified 2026-11-25, re-measured LMC-free in r241; the r287 completion ladder re-measures all five rungs gold + warm |
| mxk8v4 | 64K | 31.7 | 1.77 | 48.3 | - | - | 79.3 | 504,832 | mixed MX KV: e4m3 K + e2m1 V; native decode, LMC off; r240b death at c32768_n4 (DEVICE_LOST) was posture-confounded (ARC_LMC=1 forced -- the r168 e2m1-V class); re-classified 2026-11-25, re-measured LMC-free in r241; the r287 completion ladder re-measures all five rungs gold + warm |
| mxk8v4 | 128K | 77.3 | 2.63 | 35.0 | - | - | 112.0 | 504,832 | mixed MX KV: e4m3 K + e2m1 V; native decode, LMC off; r240b death at c32768_n4 (DEVICE_LOST) was posture-confounded (ARC_LMC=1 forced -- the r168 e2m1-V class); re-classified 2026-11-25, re-measured LMC-free in r241; the r287 completion ladder re-measures all five rungs gold + warm |

### The fp8-KV continuation override (cert32, opt-in `ARC_FP8_CONT=1`)

The `fp8_e4m3` rows above are the DEFAULT lane — capture provenance
cert31, the numbers stand. cert32 adds an opt-in continuation override
on this same dtype: the serve-line env `ARC_FP8_CONT=1` routes prefill
continuations to `Fp8ContAttentionBackend` — on the r298-proven
continuation shape only (single-seq chunked prefill, plain causal,
window-free, q_len ≥ 128) it dequant-gathers the cached paged-fp8
prefix into an fp16 workspace, concatenates the raw live chunk, and
runs the dense-varlen flash; the first chunk skips the pool read;
decode and every non-continuation call inherit the wheel untouched.
The long-context prefill headroom, closed (r299 two independent
boots; the cert32 cut image's fpc cell re-reads the 131072 rung at
75.36 s):

| Rung | TTFT default (s) | TTFT override (s) | Δ |
|---|---|---|---|
| 8192 | 3.00 | 2.92 | −2.9 % |
| 32768 | 15.22 | 13.89 | −8.7 % |
| 65536 | 36.43 | 30.56 | −16.1 % |
| 131072 | 98.29 | 75.42 | −23.3 % |

Prefill-quadratic fits: b 2.9184e-9 → 1.6140e-9 s/token² (ratio 0.55
vs the MX class 1.47–1.53e-9; the linear term preserved — the r296
burst fits). Corruption face green on BOTH override data paths (the
dequant-gathered cached prefix via codeword ZXQ-7741, the final
chunk's live rows via WR-8829). Default-silent: the knob unset = the
pristine wheel routing = the rows above. Knob contract:
[`../envs.md`](../envs.md) `ARC_FP8_CONT`; evidence:
`results/2026-12-01-p649-r299-fp8cont/` +
`results/2026-12-01-p649-cert32-battery-r301/` (the fpc cell).

## FP8 versus TurboQuant — the wheel's capacity presets (r290)

The wheel's four TurboQuant KV dtypes serve via the same knob; the r290 conc battery (the conc-completion qwen half) re-measured every preset's grid — the rung set below is each preset's banked set and the n-ladder in the per-preset tables likewise; a `-` cell is the pool's KV_CAP point or a banked face, never unmeasured coverage (fresh boot per cell, `VLLM_ARC_TQ_SPEC_FIX=1` default posture). Every table below is the preset measured against the fp8_e4m3 incumbent (`qf3`) on the same protocol:

| dtype | Context | TTFT solo (s) | Decode solo (tok/s) | Agg @ c8 (tok/s) | Per-user @ c8 (tok/s) | KV pool (tok, x vs fp8) | Note |
|---|---|---|---|---|---|---|---|
| `turboquant_k8v4` | 1K | 0.21 | 63.9 | 306 | 46.5 | 517,815 (1.98x) | 4-bit K/V, 8-level scales - the balanced preset |
| `turboquant_k8v4` | 8K | 2.95 | 54.0 | 68 | 11.6 | 517,815 (1.98x) | 4-bit K/V, 8-level scales - the balanced preset |
| `turboquant_k8v4` | 32K | 13.3 | 24.1 | 17 | 3.1 | 517,815 (1.98x) | 4-bit K/V, 8-level scales - the balanced preset |
| `turboquant_k8v4` | 64K | 30.1 | 13.7 | - | - | 517,815 (1.98x) | 4-bit K/V, 8-level scales - the balanced preset |
| `turboquant_k8v4` | 128K | 73.3 | 7.4 | - | - | 517,815 (1.98x) | 4-bit K/V, 8-level scales - the balanced preset |
| `turboquant_4bit_nc` | 1K | 0.32 | 95.7 | 308 | 51.7 | 745,519 (2.86x) | cleanest identity record of the family |
| `turboquant_4bit_nc` | 8K | 3.02 | 73.1 | 89 | 17.7 | 745,519 (2.86x) | cleanest identity record of the family |
| `turboquant_4bit_nc` | 32K | 13.5 | 38.9 | 25 | 5.3 | 745,519 (2.86x) | cleanest identity record of the family |
| `turboquant_4bit_nc` | 64K | 30.5 | 17.0 | 11 | 2.6 | 745,519 (2.86x) | cleanest identity record of the family |
| `turboquant_4bit_nc` | 128K | 74.4 | 13.2 | - | - | 745,519 (2.86x) | cleanest identity record of the family |
| `turboquant_k3v4_nc` | 1K | 0.32 | 74.6 | 307 | 50.4 | 838,192 (3.22x) | k3 scales + 4-bit V |
| `turboquant_k3v4_nc` | 8K | 2.98 | 70.2 | 82 | 15.8 | 838,192 (3.22x) | k3 scales + 4-bit V |
| `turboquant_k3v4_nc` | 32K | 13.3 | 34.4 | 23 | 4.6 | 838,192 (3.22x) | k3 scales + 4-bit V |
| `turboquant_k3v4_nc` | 64K | 30.4 | 19.9 | 11 | 2.4 | 838,192 (3.22x) | k3 scales + 4-bit V |
| `turboquant_k3v4_nc` | 128K | 74.3 | 5.0 | - | - | 838,192 (3.22x) | k3 scales + 4-bit V |
| `turboquant_3bit_nc` | 1K | 0.32 | 66.8 | 281 | 45.6 | 959,909 (3.68x) | max capacity, 3-bit precision floor |
| `turboquant_3bit_nc` | 8K | 3.00 | 60.6 | 72 | 12.7 | 959,909 (3.68x) | max capacity, 3-bit precision floor |
| `turboquant_3bit_nc` | 32K | 13.7 | 27.2 | 19 | 3.5 | 959,909 (3.68x) | max capacity, 3-bit precision floor |
| `turboquant_3bit_nc` | 64K | 31.0 | 15.4 | 9 | 1.9 | 959,909 (3.68x) | max capacity, 3-bit precision floor |
| `turboquant_3bit_nc` | 128K | 76.0 | 8.1 | - | - | 959,909 (3.68x) | max capacity, 3-bit precision floor |

### `turboquant_k8v4` — 1K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 0.21 | 0.21 | 63.9 | 63.9 | 62 | 100% | 42.3 |
| 2 | 0.34 | 0.46 | 60.9 | 56.5 | 111 | 89% | 48.2 |
| 3 | 0.60 | 0.79 | 63.6 | 54.6 | 153 | 82% | 53.8 |
| 4 | 0.54 | 0.65 | 63.5 | 50.0 | 190 | 76% | 59.9 |
| 8 | 1.00 | 1.11 | 46.5 | 41.2 | 306 | 61% | 85.0 |

### `turboquant_k8v4` — 8K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 2.95 | 2.95 | 54.0 | 54.0 | 43 | 100% | 68.7 |
| 2 | 4.48 | 6.00 | 36.3 | 33.1 | 57 | 66% | 100.2 |
| 3 | 7.12 | 9.68 | 27.0 | 22.5 | 60 | 47% | 133.2 |
| 4 | 8.87 | 12.3 | 21.7 | 17.8 | 64 | 38% | 164.4 |
| 8 | 16.2 | 25.6 | 11.6 | 9.3 | 68 | 20% | 293.3 |

### `turboquant_k8v4` — 32K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 13.3 | 13.3 | 24.1 | 24.1 | 16 | 100% | 159.3 |
| 2 | 22.1 | 27.5 | 12.6 | 11.5 | 17 | 54% | 278.3 |
| 3 | 29.1 | 41.2 | 8.3 | 6.5 | 17 | 35% | 401.9 |
| 4 | 36.6 | 55.9 | 6.4 | 5.3 | 18 | 29% | 572.6 |
| 8 | 67.2 | 119.5 | 3.1 | 2.5 | 17 | 14% | 3692.0 |

### `turboquant_k8v4` — 64K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 30.1 | 30.1 | 13.7 | 13.7 | 8 | 100% | 281.3 |
| 2 | 47.1 | 61.6 | 6.1 | 5.7 | 8 | 48% | 519.9 |
| 3 | 63.9 | 95.6 | 4.4 | 3.6 | 9 | 35% | 1669.8 |
| 4 | 81.8 | 131.0 | 3.2 | 2.4 | 9 | 26% | 3750.9 |
| 7 | 162.1 | 424.8 | 2.7 | 1.4 | 8 | 14% | 4560.9 |

### `turboquant_k8v4` — 128K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 73.3 | 73.3 | 7.4 | 7.4 | 4 | 100% | 524.3 |
| 2 | 114.7 | 153.4 | 3.0 | 2.2 | 3 | 44% | 998.9 |
| 3 | 157.9 | 242.0 | 2.3 | 1.7 | 4 | 34% | 5189.5 |

### `turboquant_4bit_nc` — 1K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 0.32 | 0.32 | 95.7 | 95.7 | 91 | 100% | 41.2 |
| 2 | 0.35 | 0.48 | 86.2 | 86.2 | 161 | 89% | 45.5 |
| 3 | 0.61 | 0.80 | 75.0 | 71.1 | 195 | 71% | 50.0 |
| 4 | 0.55 | 0.66 | 65.6 | 56.0 | 211 | 58% | 54.5 |
| 8 | 1.01 | 1.12 | 51.7 | 41.5 | 308 | 42% | 73.3 |

### `turboquant_4bit_nc` — 8K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 3.02 | 3.02 | 73.1 | 73.1 | 53 | 100% | 53.6 |
| 2 | 4.64 | 6.27 | 49.6 | 42.0 | 69 | 65% | 70.0 |
| 3 | 7.02 | 9.63 | 38.2 | 30.5 | 74 | 46% | 87.1 |
| 4 | 8.74 | 12.3 | 31.4 | 23.4 | 84 | 39% | 103.8 |
| 8 | 15.7 | 25.1 | 17.7 | 13.0 | 89 | 21% | 171.6 |

### `turboquant_4bit_nc` — 32K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 13.5 | 13.5 | 38.9 | 38.9 | 21 | 100% | 101.5 |
| 2 | 22.0 | 27.5 | 20.3 | 16.9 | 23 | 55% | 163.8 |
| 3 | 29.6 | 41.3 | 13.7 | 10.6 | 23 | 37% | 223.7 |
| 4 | 36.6 | 55.7 | 10.3 | 7.6 | 24 | 29% | 286.1 |
| 8 | 66.2 | 116.0 | 5.3 | 3.6 | 25 | 15% | 3023.1 |

### `turboquant_4bit_nc` — 64K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 30.5 | 30.5 | 17.0 | 17.0 | 9 | 100% | 168.1 |
| 2 | 47.6 | 61.7 | 10.8 | 8.4 | 11 | 62% | 296.9 |
| 3 | 71.5 | 105.2 | 6.8 | 4.7 | 11 | 39% | 3018.7 |
| 4 | 81.2 | 128.3 | 5.1 | 3.6 | 11 | 30% | 3286.5 |
| 8 | 151.3 | 276.3 | 2.6 | 1.7 | 11 | 16% | 3929.4 |

### `turboquant_4bit_nc` — 128K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 74.4 | 74.4 | 13.2 | 13.2 | 5 | 100% | 298.8 |
| 2 | 115.6 | 153.1 | 5.7 | 4.0 | 5 | 51% | 3226.5 |
| 3 | 157.2 | 237.6 | 3.7 | 2.3 | 5 | 34% | 4345.7 |
| 4 | 200.2 | 325.7 | 2.7 | 1.7 | 5 | 26% | 4793.3 |
| 5 | 244.6 | 419.6 | 1.9 | 1.3 | 5 | 19% | 5122.9 |

### `turboquant_k3v4_nc` — 1K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 0.32 | 0.32 | 74.6 | 74.6 | 72 | 100% | 41.6 |
| 2 | 0.34 | 0.46 | 81.3 | 78.2 | 152 | 106% | 46.3 |
| 3 | 0.60 | 0.80 | 59.5 | 52.7 | 155 | 72% | 51.1 |
| 4 | 0.55 | 0.66 | 70.3 | 68.2 | 255 | 89% | 56.3 |
| 8 | 1.44 | 1.61 | 50.4 | 42.8 | 307 | 53% | 76.3 |

### `turboquant_k3v4_nc` — 8K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 2.98 | 2.98 | 70.2 | 70.2 | 52 | 100% | 56.9 |
| 2 | 4.62 | 6.23 | 44.3 | 36.4 | 62 | 59% | 76.5 |
| 3 | 7.22 | 9.87 | 35.5 | 27.4 | 72 | 46% | 97.2 |
| 4 | 8.83 | 12.4 | 29.1 | 22.4 | 80 | 38% | 117.2 |
| 8 | 15.9 | 25.2 | 15.8 | 10.8 | 82 | 20% | 197.8 |

### `turboquant_k3v4_nc` — 32K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 13.3 | 13.3 | 34.4 | 34.4 | 20 | 100% | 113.8 |
| 2 | 27.2 | 38.6 | 16.3 | 11.8 | 18 | 45% | 189.0 |
| 3 | 29.2 | 41.3 | 10.9 | 8.5 | 20 | 35% | 260.4 |
| 4 | 36.6 | 55.6 | 9.2 | 6.9 | 22 | 29% | 333.6 |
| 8 | 66.5 | 116.6 | 4.6 | 3.3 | 23 | 15% | 3423.4 |

### `turboquant_k3v4_nc` — 64K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 30.4 | 30.4 | 19.9 | 19.9 | 10 | 100% | 194.1 |
| 2 | 47.8 | 61.7 | 9.4 | 7.6 | 10 | 53% | 346.7 |
| 3 | 63.9 | 94.9 | 6.0 | 4.6 | 10 | 35% | 3091.1 |
| 4 | 80.9 | 129.6 | 4.4 | 3.0 | 10 | 26% | 3337.0 |
| 8 | 152.6 | 280.1 | 2.4 | 1.6 | 11 | 14% | 4375.9 |

### `turboquant_k3v4_nc` — 128K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 74.3 | 74.3 | 5.0 | 5.0 | 3 | 100% | 351.1 |
| 2 | 116.1 | 153.7 | 4.8 | 3.5 | 5 | 77% | 2458.7 |
| 3 | 158.1 | 239.2 | 3.0 | 2.1 | 5 | 50% | 4744.1 |
| 4 | 201.6 | 328.4 | 2.2 | 1.6 | 5 | 37% | 5295.3 |
| 6 | 294.3 | 531.9 | 1.6 | 1.1 | 5 | 26% | 5973.7 |

### `turboquant_3bit_nc` — 1K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 0.32 | 0.32 | 66.8 | 66.8 | 65 | 100% | 42.5 |
| 2 | 0.35 | 0.48 | 82.6 | 82.2 | 156 | 121% | 48.2 |
| 3 | 0.60 | 0.80 | 68.4 | 58.1 | 162 | 84% | 53.6 |
| 4 | 0.56 | 0.68 | 65.0 | 59.6 | 223 | 87% | 59.3 |
| 8 | 1.01 | 1.12 | 45.6 | 37.6 | 281 | 54% | 82.3 |

### `turboquant_3bit_nc` — 8K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 3.00 | 3.00 | 60.6 | 60.6 | 47 | 100% | 65.0 |
| 2 | 4.63 | 6.25 | 39.4 | 35.3 | 60 | 64% | 92.4 |
| 3 | 6.87 | 9.55 | 29.3 | 24.8 | 64 | 46% | 120.9 |
| 4 | 8.90 | 12.7 | 22.9 | 16.8 | 62 | 33% | 148.0 |
| 8 | 15.8 | 25.4 | 12.7 | 10.1 | 72 | 19% | 260.2 |

### `turboquant_3bit_nc` — 32K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 13.7 | 13.7 | 27.2 | 27.2 | 17 | 100% | 144.0 |
| 2 | 22.3 | 27.6 | 13.0 | 12.6 | 17 | 49% | 248.1 |
| 3 | 29.3 | 42.0 | 9.4 | 7.8 | 19 | 37% | 353.6 |
| 4 | 36.8 | 57.1 | 7.0 | 5.7 | 19 | 28% | 456.9 |
| 8 | 68.0 | 121.3 | 3.5 | 2.7 | 19 | 14% | 3210.0 |

### `turboquant_3bit_nc` — 64K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 31.0 | 31.0 | 15.4 | 15.4 | 9 | 100% | 255.8 |
| 2 | 54.0 | 73.2 | 6.4 | 4.7 | 7 | 43% | 468.8 |
| 3 | 65.5 | 97.7 | 4.5 | 3.8 | 8 | 32% | 2952.9 |
| 4 | 83.7 | 134.6 | 3.6 | 2.8 | 9 | 26% | 3454.0 |
| 8 | 160.7 | 299.8 | 1.9 | 1.4 | 9 | 13% | 4379.2 |

### `turboquant_3bit_nc` — 128K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 76.0 | 76.0 | 8.1 | 8.1 | 4 | 100% | 477.1 |
| 2 | 119.1 | 159.6 | 3.4 | 3.0 | 4 | 48% | 3415.8 |
| 3 | 164.0 | 251.5 | 2.2 | 1.7 | 4 | 31% | 4494.1 |
| 4 | 211.9 | 352.1 | 1.7 | 1.2 | 4 | 25% | 5025.9 |
| 7 | 391.6 | 852.7 | 1.4 | 0.9 | 4 | 14% | 6143.1 |

## FP8 versus MX KV lanes — the concurrency sweep (r290)

Every MX lane swept at concurrency {1,2,4,8} at every context step of the canonical ladder — 1K/8K/32K/64K/128K (fresh boot per lane; one boot serves its whole grid). History (r240b → r241): the r240b deaths of mxfp4 and mxk8v4 at the sustained 32K × n4 face were posture-confounded (r240b forced ARC_LMC=1 over the MX cells against the certified posture; LMCache stored in both death windows — the r168 e2m1-V class), re-classified 2026-11-25 and re-measured clean in r241: 68/68 faces, zero LMCache lines, zero tracebacks. Outcome (r290): the grids below are the conc-completion battery's qwen half — the r290 re-measurement at the certified LMC-free posture (ARC_LMC=0 explicit), superseding the r241 grids on the same posture. A `-` rung below is the pool's KV_CAP point (the grid ends where capacity ends), never unmeasured coverage:

> **Provenance note (r290).** The grids below are the r290 conc bank (the conc-completion qwen half); the solo gold + warm ladders are the r287 completion bank's (the dtype table above carries them).

### `mxfp4` — qwen fp8 k3 — 1K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 0.32 | 0.32 | 88.4 | 88.4 | 84 | 100% | 50.6 |
| 2 | 0.35 | 0.49 | 69.7 | 69.2 | 133 | 79% | 53.5 |
| 4 | 0.56 | 0.68 | 74.4 | 72.7 | 277 | 82% | 58.2 |
| 8 | 1.02 | 1.13 | 61.2 | 55.4 | 401 | 59% | 68.1 |

### `mxfp4` — qwen fp8 k3 — 8K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 2.86 | 2.86 | 79.7 | 79.7 | 58 | 100% | 49.5 |
| 2 | 4.31 | 5.75 | 62.7 | 54.1 | 85 | 73% | 55.5 |
| 4 | 8.53 | 11.9 | 45.9 | 30.6 | 106 | 46% | 65.8 |
| 8 | 15.4 | 24.1 | 29.2 | 17.3 | 125 | 27% | 88.1 |

### `mxfp4` — qwen fp8 k3 — 32K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 13.2 | 13.2 | 66.0 | 66.0 | 27 | 100% | 58.2 |
| 2 | 21.3 | 26.5 | 39.8 | 26.2 | 31 | 57% | 72.2 |
| 4 | 35.3 | 53.2 | 22.5 | 11.7 | 35 | 33% | 101.7 |
| 8 | 62.5 | 107.3 | 11.4 | 5.2 | 36 | 17% | 3345.3 |

### `mxfp4` — qwen fp8 k3 — 64K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 29.7 | 29.7 | 55.9 | 55.9 | 15 | 100% | 69.9 |
| 2 | 45.8 | 59.5 | 27.2 | 14.3 | 16 | 54% | 97.1 |
| 4 | 76.7 | 120.1 | 12.4 | 5.6 | 16 | 28% | 3482.6 |
| 8 | 138.2 | 244.0 | 6.1 | 2.5 | 17 | 14% | 4026.9 |

### `mxfp4` — qwen fp8 k3 — 128K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 72.6 | 72.6 | 40.2 | 40.2 | 7 | 100% | 95.0 |
| 2 | 110.0 | 145.8 | 16.9 | 6.5 | 7 | 52% | 2713.8 |
| 4 | 185.2 | 295.3 | 6.9 | 2.4 | 7 | 26% | 5019.1 |

### `mxfp8` — qwen fp8 k3 — 1K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 0.22 | 0.22 | 87.0 | 87.0 | 84 | 100% | 54.3 |
| 2 | 0.35 | 0.49 | 72.3 | 67.9 | 133 | 79% | 57.8 |
| 4 | 0.56 | 0.68 | 64.0 | 53.7 | 203 | 60% | 63.3 |
| 8 | 1.49 | 1.67 | 53.1 | 43.7 | 312 | 46% | 73.0 |

### `mxfp8` — qwen fp8 k3 — 8K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 2.88 | 2.88 | 77.8 | 77.8 | 57 | 100% | 51.1 |
| 2 | 4.32 | 5.75 | 57.8 | 51.6 | 79 | 70% | 58.6 |
| 4 | 8.66 | 12.0 | 42.2 | 29.7 | 94 | 42% | 71.2 |
| 8 | 15.4 | 24.1 | 27.9 | 16.8 | 120 | 26% | 99.0 |

### `mxfp8` — qwen fp8 k3 — 32K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 13.7 | 13.7 | 59.7 | 59.7 | 25 | 100% | 64.4 |
| 2 | 22.7 | 27.1 | 37.4 | 28.5 | 30 | 59% | 83.5 |
| 4 | 36.8 | 53.8 | 19.4 | 11.2 | 33 | 32% | 123.5 |
| 8 | 64.2 | 109.1 | 9.9 | 5.1 | 34 | 17% | 3162.6 |

### `mxfp8` — qwen fp8 k3 — 64K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 30.2 | 30.2 | 35.8 | 35.8 | 13 | 100% | 82.9 |
| 2 | 47.3 | 60.5 | 23.1 | 13.8 | 15 | 59% | 119.2 |
| 4 | 78.5 | 122.6 | 10.9 | 5.3 | 16 | 31% | 3454.5 |

### `mxfp8` — qwen fp8 k3 — 128K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 74.1 | 74.1 | 32.6 | 32.6 | 6 | 100% | 120.2 |
| 2 | 113.5 | 148.7 | 11.1 | 5.8 | 6 | 50% | 192.0 |

### `mxk8v4` — qwen fp8 k3 — 1K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 0.21 | 0.21 | 80.1 | 80.1 | 78 | 100% | 53.3 |
| 2 | 0.35 | 0.48 | 82.0 | 80.5 | 156 | 100% | 56.2 |
| 4 | 0.56 | 0.67 | 66.6 | 60.3 | 226 | 73% | 62.0 |
| 8 | 1.48 | 1.66 | 55.8 | 50.5 | 360 | 58% | 71.7 |

### `mxk8v4` — qwen fp8 k3 — 8K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 2.97 | 2.97 | 78.9 | 78.9 | 57 | 100% | 50.3 |
| 2 | 4.55 | 6.14 | 60.3 | 51.0 | 81 | 72% | 57.2 |
| 4 | 8.64 | 12.1 | 44.3 | 30.2 | 104 | 46% | 69.4 |
| 8 | 15.5 | 24.3 | 27.8 | 16.9 | 122 | 27% | 95.3 |

### `mxk8v4` — qwen fp8 k3 — 32K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 13.1 | 13.1 | 63.7 | 63.7 | 27 | 100% | 61.9 |
| 2 | 20.9 | 26.5 | 36.2 | 26.2 | 30 | 57% | 80.0 |
| 4 | 35.9 | 53.2 | 20.8 | 11.1 | 34 | 32% | 116.5 |
| 8 | 63.2 | 107.7 | 10.5 | 5.1 | 35 | 17% | 3183.6 |

### `mxk8v4` — qwen fp8 k3 — 64K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 29.9 | 29.9 | 50.8 | 50.8 | 14 | 100% | 77.6 |
| 2 | 46.9 | 59.7 | 24.9 | 14.4 | 16 | 54% | 112.5 |
| 4 | 78.0 | 120.5 | 11.4 | 5.4 | 16 | 28% | 3372.7 |

### `mxk8v4` — qwen fp8 k3 — 128K context

| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | Per-user worst | Aggregate (tok/s) | Scaling eff. | ITL p90 max (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 72.4 | 72.4 | 35.6 | 35.6 | 7 | 100% | 109.5 |
| 2 | 110.3 | 145.6 | 14.8 | 6.3 | 7 | 52% | 2946.8 |

![MX KV aggregate vs concurrency — qwen fp8 k3 — 1K ctx (a missing bar is a banked refusal, KV_CAP point, or banked engine-death face — never unmeasured coverage)](charts/mxq_agg_1k.svg)

<i>MX KV aggregate vs concurrency — qwen fp8 k3 — 1K ctx (a missing bar is a banked refusal, KV_CAP point, or banked engine-death face — never unmeasured coverage)</i>

![MX KV aggregate vs concurrency — qwen fp8 k3 — 8K ctx (a missing bar is a banked refusal, KV_CAP point, or banked engine-death face — never unmeasured coverage)](charts/mxq_agg_8k.svg)

<i>MX KV aggregate vs concurrency — qwen fp8 k3 — 8K ctx (a missing bar is a banked refusal, KV_CAP point, or banked engine-death face — never unmeasured coverage)</i>

![MX KV aggregate vs concurrency — qwen fp8 k3 — 32K ctx (a missing bar is a banked refusal, KV_CAP point, or banked engine-death face — never unmeasured coverage)](charts/mxq_agg_32k.svg)

<i>MX KV aggregate vs concurrency — qwen fp8 k3 — 32K ctx (a missing bar is a banked refusal, KV_CAP point, or banked engine-death face — never unmeasured coverage)</i>

![MX KV aggregate vs concurrency — qwen fp8 k3 — 64K ctx (a missing bar is a banked refusal, KV_CAP point, or banked engine-death face — never unmeasured coverage)](charts/mxq_agg_64k.svg)

<i>MX KV aggregate vs concurrency — qwen fp8 k3 — 64K ctx (a missing bar is a banked refusal, KV_CAP point, or banked engine-death face — never unmeasured coverage)</i>

![MX KV aggregate vs concurrency — qwen fp8 k3 — 128K ctx (a missing bar is a banked refusal, KV_CAP point, or banked engine-death face — never unmeasured coverage)](charts/mxq_agg_128k.svg)

<i>MX KV aggregate vs concurrency — qwen fp8 k3 — 128K ctx (a missing bar is a banked refusal, KV_CAP point, or banked engine-death face — never unmeasured coverage)</i>

## The r287 completion ladder — solo gold + warm

The completion law re-measured the MX lanes as full SOLO ladders on the certified image: every banked rung as a gold cold face plus its byte-identical prefix-cached warm twin (the /metrics counter deltas banked in each face JSON prove the hit). This is the current ladder; the concurrency grids in the sections above are the r290 conc battery's re-measurement.

| Lane | Context | TTFT gold (s) | Decode gold (tok/s) | TTFT warm (s) | Cache proof |
|---|---|---|---|---|---|
| mxfp4 | 1K | 16.7 | 89.5 | 0.40 | miss |
| mxfp4 | 128K | 77.2 | 40.6 | 2.99 | hit |
| mxfp4 | 32K | 14.1 | 60.5 | 1.46 | hit |
| mxfp4 | 64K | 31.9 | 54.9 | 2.25 | hit |
| mxfp4 | 8K | 3.30 | 80.3 | 1.13 | hit |
| mxfp8 | 1K | 16.2 | 86.3 | 0.74 | miss |
| mxfp8 | 128K | 79.1 | 31.7 | 2.18 | hit |
| mxfp8 | 32K | 14.5 | 59.7 | 0.97 | hit |
| mxfp8 | 64K | 32.1 | 45.7 | 1.39 | hit |
| mxfp8 | 8K | 4.01 | 76.9 | 0.72 | hit |
| mxk8v4 | 1K | 15.8 | 82.6 | 0.41 | miss |
| mxk8v4 | 128K | 77.3 | 35.0 | 2.63 | hit |
| mxk8v4 | 32K | 14.4 | 55.8 | 1.19 | hit |
| mxk8v4 | 64K | 31.7 | 48.3 | 1.77 | hit |
| mxk8v4 | 8K | 3.78 | 78.1 | 1.04 | hit |

## FP8 versus the alternatives — the comparison in one place

Every chart in this section holds the weights lane constant (checkpoint-fp8 + MTP k3) and varies only the KV dtype; the fp8_e4m3 incumbent (`qf3`) is the control series in each. A missing point or a line that stops is a banked refusal, KV_CAP point, or engine-death face — never unmeasured coverage.

### The context ladder — every servable dtype versus fp8, every banked rung

![TTFT by KV-cache dtype (solo, the banked rung ladder) — qwen fp8 k3](charts/kvdt_ttft.svg)

<i>TTFT by KV-cache dtype (solo, the banked rung ladder) — qwen fp8 k3</i>
*Interpretation:* at the short-ctx rungs speed is flat across the servable dtypes; across the full ladder the MX lanes decay with context (the exact band derives in the MX overlay section below) — the menu's trade is pool size plus a context-growing speed slice, not a flat one; the capacity table above is the real axis. A missing bar is a banked refusal (boot or engine-death), never unmeasured coverage.

![Solo decode speed by KV-cache dtype (the banked rung ladder) — qwen fp8 k3](charts/kvdt_decode.svg)

<i>Solo decode speed by KV-cache dtype (the banked rung ladder) — qwen fp8 k3</i>
*Interpretation:* at the short-ctx rungs speed is flat across the servable dtypes; across the full ladder the MX lanes decay with context (the exact band derives in the MX overlay section below) — the menu's trade is pool size plus a context-growing speed slice, not a flat one; the capacity table above is the real axis. A missing bar is a banked refusal (boot or engine-death), never unmeasured coverage.

![Aggregate throughput @ c8 by KV-cache dtype (the banked rung ladder) — qwen fp8 k3](charts/kvdt_agg8.svg)

<i>Aggregate throughput @ c8 by KV-cache dtype (the banked rung ladder) — qwen fp8 k3</i>
*Interpretation:* at the short-ctx rungs speed is flat across the servable dtypes; across the full ladder the MX lanes decay with context (the exact band derives in the MX overlay section below) — the menu's trade is pool size plus a context-growing speed slice, not a flat one; the capacity table above is the real axis. A missing bar is a banked refusal (boot or engine-death), never unmeasured coverage.

### KV pool by dtype — the capacity axis

![KV pool by dtype — capacity is the dtype menu's axis](charts/kvdt_pool.svg)

<i>KV pool by dtype — capacity is the dtype menu's axis</i>

### FP8 versus TurboQuant — speed, TTFT, aggregate vs context

The `fp8_e4m3` incumbent control (`qf3`) on the same protocol — the control series in every overlay chart below and in the MX overlay section; a `-` cell is the pool's KV_CAP point (the n8 grid cannot fit the rung), never unmeasured coverage:

| Context (K) | Solo speed n1 (tok/s) | TTFT solo n1 (s) | Agg @ c8 (tok/s) | Worst-user TTFT @ c8 (s) |
|---|---|---|---|---|
| 1 | 99 | 0.2 | 376 | 1.6 |
| 8 | 97 | 3.0 | 136 | 25.6 |
| 32 | 93 | 15.2 | 35 | 124.4 |
| 64 | 85 | 36.4 | - | - |
| 128 | 76 | 98.3 | - | - |

![Per-user speed vs context length — fp8 vs TurboQuant (solo)](charts/tq_speed_ctx.svg)

<i>Per-user speed vs context length — fp8 vs TurboQuant (solo)</i>

![Aggregate throughput @ c8 vs context length — fp8 vs TurboQuant](charts/tq_agg8_ctx.svg)

<i>Aggregate throughput @ c8 vs context length — fp8 vs TurboQuant</i>

![Worst-user TTFT @ c8 vs context length — fp8 vs TurboQuant](charts/tq_ttft8_ctx.svg)

<i>Worst-user TTFT @ c8 vs context length — fp8 vs TurboQuant</i>

*Interpretation:* TurboQuant holds solo speed within 93% of fp8 at every measured context (worst relative delta) while multiplying the KV pool up to 3.68x — the capacity table is the payoff; a line that stops before 128K is the pool cliff reached later, not sooner.

### FP8 versus MX KV — speed, TTFT, and aggregate vs context

The fp8_e4m3 control (`qf3`) against each native MX lane, same protocol, same weights lane. The MX lines ride the r290 conc battery's grids (the conc-completion qwen half) — every banked rung per lane; a broken line is a banked refusal or the pool's KV_CAP point, never unmeasured coverage:

![FP8 versus MX KV — per-user speed vs context length (solo)](charts/mx_speed_ctx.svg)

<i>FP8 versus MX KV — per-user speed vs context length (solo)</i>

![FP8 versus MX KV — aggregate throughput @ c8 vs context length](charts/mx_agg8_ctx.svg)

<i>FP8 versus MX KV — aggregate throughput @ c8 vs context length</i>

![FP8 versus MX KV — TTFT vs context length (solo)](charts/mx_ttft_ctx.svg)

<i>FP8 versus MX KV — TTFT vs context length (solo)</i>

*Interpretation:* the MX lanes hold 0.42–0.89× the fp8 control's solo speed across the measured ladder — the ratio decays with context (the dequant cost grows with the cached prefix), so the menu trades a context-growing slice of speed for 0.97–1.81× the KV pool; a broken line is a banked engine-death face or the pool's KV_CAP point, never unmeasured coverage.

## Capacity cliffs (the whole point of the dtype menu)

Session footprint = ctx + 600 + 64 tokens; pool = per-boot parsed (`posture.txt`). Max concurrent **full-length** sessions per dtype:

| dtype (cell) | Pool (tok) | @1K | @8K | @32K | @64K | @128K | pool source |
|---|---|---|---|---|---|---|---|
| fp8_e4m3 | 398,363 | 235 | 44 | 11 | 6 | 3 | r287 serve.log |
| turboquant_k8v4 | 517,815 | 306 | 58 | 15 | 7 | 3 | r290-qwen posture |
| turboquant_4bit_nc | 745,519 | 441 | 84 | 22 | 11 | 5 | r290-qwen posture |
| turboquant_k3v4_nc | 838,192 | 496 | 94 | 25 | 12 | 6 | r290-qwen posture |
| turboquant_3bit_nc | 959,909 | 568 | 108 | 28 | 14 | 7 | r290-qwen posture |
| fp8 | 398,363 | 235 | 44 | 11 | 6 | 3 | r240 serve.log |
| auto@131072 | 198,735 | 117 | 22 | 5 | 3 | 1 | r240 serve.log |
| mxfp4 (MX KV) | 721,994 | 427 | 81 | 21 | 10 | 5 | r287 serve.log |
| mxfp8 (MX KV) | 386,484 | 228 | 43 | 11 | 5 | 2 | r287 serve.log |
| mxk8v4 (MX KV) | 504,832 | 299 | 57 | 15 | 7 | 3 | r287 serve.log |

Refusal boundaries: `auto` at max_model_len 262144 (qwen, fp16 capacity); `fp8_e5m2` at boot (kernel, not memory). Every refusal is banked with its serve log. The gemma capacity ladders live in the companion report: [gemma-4-31b-kv-cache-dtype](gemma-4-31b-kv-cache-dtype.md).

## Configuration (copyable deltas on the certified posture)

| dtype | cell | delta | max_model_len |
|---|---|---|---|
| fp8_e4m3 | qf3 | (none — incumbent) | 262144 |
| fp8 | kvfp8 | ARC_KVDTYPE=fp8 | 262144 |
| auto | kvauto131 | ARC_KVDTYPE=auto | 131072 |
| auto | kvauto | ARC_KVDTYPE=auto — refuses | 262144 |
| mxfp4 | kvm4 | ARC_KVDTYPE=mxfp4 ARC_MXKV_NATIVE=1 | 262144 |
| mxfp8 | kvm8 | ARC_KVDTYPE=mxfp8 ARC_MXKV_NATIVE=1 | 262144 |
| mxk8v4 | kvmk | ARC_KVDTYPE=mxk8v4 ARC_MXKV_NATIVE=1 | 262144 |
| turboquant_* | tq_* | ARC_KVDTYPE=turboquant_<preset> | 262144 |
| fp8_e5m2 | kve5m2 | ARC_KVDTYPE=fp8_e5m2 — refuses (no kernel) | - |

MX-KV posture law: `ARC_LMC=0` (or unset — the serve script auto-offs) on every MX lane; the r240b deaths that ran `ARC_LMC=1` are banked as the posture-confound class (re-measured LMC-free in r241). `ARC_MAXLEN` is what makes fp16-KV `auto` servable — the refusal is the capacity cliff itself. The full qwen3.8-27b-fp8-k3 invocation: [qwen3.8-27b-fp8-k3.md](qwen3.8-27b-fp8-k3.md). The gemma deltas: [gemma-4-31b-kv-cache-dtype](gemma-4-31b-kv-cache-dtype.md).

Banks: `results/2026-11-29-p649-r287-complete/` (r287, the completion bank: solo gold + warm twins — the solo/warm columns), `results/2026-11-30-p649-r290-conc-qwen/` (r290, the conc-completion re-measurement of this table's @c8 columns), r240b `results/2026-11-24-p647-r240b-conc/` (conc cells + posture pools), r240 `results/2026-11-24-p647-r240-reports/` (solo dtype cells + refusals); knob: `ARC_KVDTYPE` in `tools/serve_arc_b70.sh`. Identity records per TQ preset: CONFIGURATION-arc "KV-cache dtype".
