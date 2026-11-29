# VERDICT — r287 the completion battery (reports-completion law, cert31)

**Outcome: GREEN end-to-end. 18/18 cells, 162/162 faces (gold cold + warm
twin at every banked rung), 18/18 per-boot master env censuses, zero
refusals, zero deaths. The battery closed at 2026-11-29T21:42:25Z
(R287_DONE cells=18 faces_ok=162/162 census=18/18) after a 16:31:31Z
launch — 5h11m wall. docs/reports/ regenerated from this bank on the
same day (53 files, P139_R287=1).**

## What this leg is

The owner's reports-completion law (2026-11-29, mid-turn directive):
every docs/reports/ test up to date on the LATEST certified image
(cert31), captured at EVERY ctx step (1K/8K/32K/64K/128K, older and
existing tests included), gold (cold) + warm values. The battery
re-measured all 18 report cells as SOLO ladders — gold + its
byte-identical prefix-cached warm twin per rung — on one boot per cell
(vllm-arc:v0.30.0-b70-cert31), with the gemma MX-KV lanes (gkv_m4 /
gkv_mk full 5-rung ladders at maxlen 131072; gkv_m8 at maxlen 65536)
serving for the first time (the r278 windowed-Triton reroute, PR #217
— these lanes banked 100% first-decode refusals in r240b/r240c).

## Headline measurements (the cert31 era of record)

**Qwen record lanes (spec k3, 600 out tokens, all five rungs):**

| cell | rung set | decode 1K/128K (tok/s) | TTFT gold 128K | TTFT warm 128K | warm proof |
|---|---|---|---|---|---|
| qf3 (fp8 k3) | 5/5 gold+warm | 93.8 / 74.4 | 105.73 s | 2.64 s | 135,616 hit tokens |
| q43 (mxfp4 W4A16 k3) | 5/5 gold+warm | 77.0 / 79.8 | 110.91 s | 2.74 s | 135,616 hit tokens |

The warm twin halves the story: at 128K the byte-identical re-send
returns first token in 2.6-2.7 s vs 105-111 s cold — the prefix cache
carries the entire prompt (the per-face /metrics deltas bank the hit
counters: prefix_cache_hits and external_hits summed; the 1K warm
faces prove their hits via the LMCache external tier).

**Qwen MX KV lanes (native, LMC-off posture, all five rungs):**
kvm4 89.5/40.6, kvm8 86.3/31.7, kvmk 82.6/35.0 tok/s at 1K/128K —
the MX decode price holds on cert31 (mxfp4 the fastest packed lane at
every rung). Pools (engine's own serve.log echo): kvm4 721,994 /
kvm8 386,484 / kvmk 504,832 tokens.

**Gemma weights lanes (1K/8K/32K @ maxlen 40960 + the 64K/128K
annexes):** gf8 27.0→24.1 tok/s (1K→64K), gm8 25.4→(64K), gm4
38.0→34.9 + gm4x 32.3 @64K / 28.4 @128K (warm 0.78 s / 1.52 s — the
weights lane's 128K warm path is a measurement now, not an estimate).

**Gemma MX KV lanes — the first real performance data (r278 fix
proven in production):**

| lane | rungs served | decode 1K→128K (tok/s) | pool |
|---|---|---|---|
| gkv_m4 (e2m1) | 10/10 (full 1K-128K @ maxlen 131072) | 25.2 → 4.8 | 238,497 |
| gkv_m8 (e4m3) | 8/8 (1K-64K @ maxlen 65536) | 23.8 → 5.7 | 78,175 |
| gkv_mk (e4m3 K + e2m1 V) | 10/10 (full 1K-128K @ maxlen 131072) | 24.0 → 3.4 | 162,180 |

The lanes SERVE end-to-end (every face green, every warm twin
hit-proved) — and the honest price is measured: the windowed-Triton
correctness path costs ~4-6x decode versus the fp8-KV weights lane at
the same rungs (gm4x 28.4 vs gkv_m4 4.8 tok/s @ 128K). The completion
law's requirement — these tests exist at every rung on the certified
image with real values — is met; the reports state the price, they do
not hide it.

**Phase-4 data banked (MTP-acceptance x KV-K precision, for the next
phase's analysis leg):** acceptance (tok/step) at steady rungs:
kvm4 (e2m1 K) 3.87-3.90 at 64K/128K but 3.53 at 32K; kvm8 (e4m3 K)
3.82-3.87; kvmk (e4m3 K + e2m1 V) 3.80-3.90. The e2m1-K acceptance
cost shows at 32K (~9%, matching the acceptance-K-precision law's
~10%) and washes into noise at 64K/128K on this battery; V-precision
stays free for acceptance at every rung (kvmk ~= kvm8).

## Census (the r286 disposition, fixed forward)

18/18 censuses captured from the MASTER pid (pgrep -x vllm, source
self-labeled `master-proctitle`, 15-16 vars per boot — the wrapper's
full export chain: CCL_*, VLLM_* incl. VLLM_XPU_ENABLE_XPU_GRAPH=1,
ZE_AFFINITY_MASK=0,1, LMCACHE_*, ARC_TRACE_FLIP, PYTHONHASHSEED).
The r286 finding — EngineCore /proc-environ is spawn-scrubbed to 2
image-level vars — is confirmed on every boot of this battery; the
master-pid capture is the only truthful census target.

## Warm-twin protocol (the face JSON shape)

Every warm face banks its own /metrics counter deltas (`cache` block):
prefix_cache_queries/hits, external_queries/hits, prompt_tokens_cached
— the hit is PROVEN per face (sum > 0). The 1K warm twins hit via the
external (LMCache CPU-tier) counter where the block-level prefix
cache missed; the 8K+ twins hit via prefix_cache_hits. Honest misses
render as misses; none occurred on this battery (162/162 with proof).

## The docs regeneration (same day, the law's second half)

`P139_R287=1 python tools/ar/p139/p139_report.py <this bank> <r240
solo bank> docs/reports <r241> <r240b> <r240c> 2026-11-29` — 53 files
regenerated (10 report md + README + METHODOLOGY + 41 charts). The
generator's law-10 oracle (flag-off byte-identical 210/210 vs HEAD)
is banked in `p139-r287-generator-oracle.txt` in this dir; the
completion-ladder tables (the full MX solo ladders, gold + warm,
data-gated) render in both KV reports. The `@ c8` concurrency columns
and the conc-grid sections ride the r241/r240b/r240c banks
(cert28-era) and every such section carries an era note naming the
r288 conc battery as the re-measurement rung. Pool columns read the
r287 serve.log engine echoes (`r287 serve.log` source labels) — the
battery's posture.txt carries no parsed pool line, so the generator
parses the engine's own `XPU KV cache size: N tokens` line from the
banked log (one per boot).

## Bank integrity

291 files, SHA256SUMS complete; the 18 serve.logs were the only
host-address carriers (8 rig + 7 client literals each; 15/14 on the
two double-bind gkv boots) — byte-exact python redaction (newline
counts asserted unchanged, pre-redaction sha256 in SHA256SUMS.rig,
post in SHA256SUMS.serve-post), zero surviving literals in both byte
forms, leak_sweep clean on all three passes after. Bank pulled via
tar (md5 b0998f8ea188502a4ccf36d80e82fcfc both sides), 3.6 MB.

## Rig posture (close-out)

The battery's EXIT trap restored W14 (radiance-test) at 21:42-21:44Z;
verified health 200 + identity qwen3.8-flashnext on 127.0.0.1:8000.
No foreign container touched (vxk-arc3-builder, litellm-proxy). The
rig never sat on an arc image past the battery's own window.
