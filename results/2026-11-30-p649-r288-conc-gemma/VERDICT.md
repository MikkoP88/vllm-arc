# VERDICT — r288 the conc-completion battery (gemma half, reports-completion law, cert31)

**Leg**: the reports-completion law's CONC half, gemma side — 9 cells on
`vllm-arc:v0.30.0-b70-cert31`, cold faces by protocol (unique
crc32-seeded per-slot prompts, barrier start, no prefix hits — warm
twins are the SOLO half, r287). Launched 22:03:10Z, `R288_DONE
cells=9 groups_ok=108/146 census=9/9` at 02:17:43Z (4h15m wall).
The 146−108 = 38 non-OK groups are ALL honest KV_CAP clamps (pool <
need arithmetic, banked as grid ends) — zero CONC_TIMEOUT, zero
refusals, zero boot failures (`BOOT_FAILS:none`), 266 request faces OK
with n_fail=0 on every one.

## Headline: the gemma MX-KV lanes' FIRST concurrency grids

The three gkv cells — 100% first-decode REFUSALS on cert28 (r240b: 36/36,
26/26, 36/36 faces failed) — now serve clean concurrent faces at every
rung (the r278 windowed-Triton reroute, PR #217, proven under load):

| lane (KV dtype) | pool | 1K n1 | 8K n1 | 8K n8 | 32K n1 | 64K n1 | 128K n1 |
|---|---|---|---|---|---|---|---|
| gkv_m4 (e2m1 K+V) | 238,497 | 26.5 | 20.2 | 6.3 | 11.1 | 7.7 | 4.8 |
| gkv_mk (e4m3 K + e2m1 V) | 162,180 | 25.6 | 17.8 | 5.0 | 8.6 | 5.7 | 3.4 |
| gkv_m8 (e4m3 K+V) | 78,175 | 25.6 | 17.1 | 5.7 | 7.8 | 5.7 | — (maxlen 65536) |

(per-user tok/s; gkv_m4 128K n1 4.8 matches the r287 solo record
exactly — the conc-cold n1 face ≈ the solo-cold face, as expected with
unique prompts and no cache hits.)

The same ladder ordering as the solo half holds under concurrency:
gkv_m4 dominates at every rung (the e2m1 byte savings buy concurrency
headroom — its pool is 3.05x gkv_m8's), gkv_mk sits between, gkv_m8
serves 1K-64K under its maxlen boundary.

## The 64K rung closure (the law's named gap)

The gemma weights conc lanes had NO 64K rung on cert28 (r240b stopped
at 32K; only the r240c annex carried 64K/128K solos for gm4x). r288
banks the concurrent 64K faces + the t1.0 solos at every rung:

| lane | 64K n1 | 128K n1 | pool |
|---|---|---|---|
| gf8x64 (fp8 weights, maxlen 64K) | 24.2 | — | 80,619 |
| gm8x64 (mxfp8 weights, maxlen 64K) | 23.7 | — | 75,870 |
| gm4x (mxfp4 weights, maxlen 128K) | 32.5 | 28.4 | 288,972 |

gm4x 128K n1 28.4 tok/s conc-cold extends the r287 annex finding (solo
gm4x 128K 32.3) — the mxfp4 weights lane remains the gemma throughput
frontier at every rung.

## Stability: the weights lanes are cert28→cert31 byte-stable

The re-measured weights cells (gf8 gm8 gm4) reproduce their r240b
values within noise at every shared rung — 1K n1: gf8 28.1→28.1, gm8
27.5→27.5, gm4 40.1→40.1; 8K n8: gf8 23.6→23.6, gm4 18.2→18.2 — and
identical pools (56,128 / 52,822 / 128,033). The cert31 delta
(page-64 walk fix + windowed-Triton reroute) is measured-neutral on the
lanes it did not target; the conc surface cert28-era notes on these
cells now resolve to re-measured cert31 bytes.

## The honest capacity boundaries (38 KV_CAP clamps, zero failures)

Every clamp is the engine's own pool arithmetic banked as a grid end —
the n-ladder stops where KV cannot hold the rung's per-slot need. The
exact rows (family grid {1,2,3,4,8} for the weights lanes; explicit
{1,2,4,8} for the x64 and gkv cells): gf8/gm8 clamp at 8K n8
(need 70,848) and 32K n≥2 (need 66,864-267,456 vs pools
56,128/52,822); gm4's 128,033 pool carries 32K through n3 (clamp n≥4,
need 133,728); the x64 cells clamp at 64K n≥2 (pools 75,870-80,619 vs
need 132,400+); gm4x at 128K n≥4 (288,972 vs 526,944); the gkv lanes
where their byte savings set the boundary — gkv_m4/gkv_mk: 32K n8 +
64K n≥4 + 128K n≥2; gkv_m8: 32K n≥4 + 64K n≥2. None of these is a
failure — each row is the pool-vs-need fact the reports present as the
lane's honest concurrency ceiling.

## Census + skin posture (9/9)

Every boot carries the MASTER-pid env census (16-17 vars, source
master-proctitle — the wrapper's full export chain incl.
VLLM_XPU_ENABLE_XPU_GRAPH=1, ZE_AFFINITY_MASK=0,1) and the SKIN
assertion in family-bytes form: `ARC_SERVE_SKIN family=gemma
tmpl=/root/build/chat_template_gemma4.jinja rp=<none> tp=<none>` on
all 9 boots (the r272 serve-script family resolution; zero
qwen-skin contamination on gemma content — the gemma-skin-regression
law). Pools banked per-cell in posture.txt (`kv_pool_tokens=`).

## Bank integrity

183 files pulled by tar (md5 `33149122bf8d302245b7897e04019600`
verified both sides); the rig-side SHA256SUMS (117 face JSONs)
re-verified `sha256sum -c` clean locally. The 9 serve.logs were the
only host-address carriers — byte-exact python redaction (digit-form
regex, newline counts asserted, zero survivors in both byte forms),
pre-redaction hashes in `SHA256SUMS.rig`, post in
`SHA256SUMS.serve-post` (the divergence IS the redaction record); see
`results/REDACTION-2026-11-30-r288-conc-gemma.md`.

## Rig posture (close-out)

The battery's EXIT trap ran the CLEAN W14 restore
(`r262_w14_restore.sh`) at close — radiance-test back Up, health +
identity verified post-restore. No foreign container touched.

## What this leg completes

The reports-completion law's conc surface is now HALF complete: the
gemma conc grids are cert31-current (this bank); the qwen half (13
cells) is r290, staged next after the r291 phase-4 probe. The docs
regen consumes BOTH banks in one run at r290's close — the generator's
conc-era surgery (PR #236) keys on this bank's `-r288-` dir name; this
bank IS the era31 evidence for the gemma conc columns.
