# VERDICT — r290 the conc-completion battery (qwen half, reports-completion law, cert31)

**Leg**: the reports-completion law's CONC half, qwen side — 13 cells
(6 config + 4 turboquant + 3 MX KV) on
`vllm-arc:v0.30.0-b70-cert31`, cold faces by protocol (unique
crc32-seeded per-slot prompts, barrier start, no prefix hits — warm
twins are the SOLO half, r287). Launched 03:06:26Z, `R290_DONE
cells=13 groups_ok=355/383 census=13/13` at 15:34:38Z (12h28m wall).
The 383−355 = 28 non-OK groups are ALL honest KV_CAP clamps (pool <
need arithmetic, banked as grid ends) — zero CONC_TIMEOUT, zero
refusals, zero boot failures (`BOOT_FAILS:none`), 983 request faces
OK with n_fail=0 on every one (355 green face groups + the t1.0
temperature solos).

## The completion-law closure: the qwen conc surface is cert31-current

The 13 cells whose conc grids the docs rode cert28-era banks (r240b
for the config+turbo lanes, r241 for the MX KV lanes) re-measured on
cert31. The re-measured lanes reproduce their cert28 values within
noise at every shared anchor rung — 1K n1: qf3 99.3→99.2, qf0
34.1→34.1, q43 96.7→96.7, q40 37.7→37.7, q83 89.9→89.9, q80
29.2→29.2; 8K n8: qf3 36.5→37.9, q43 37.8→37.8, qf0 21.5→21.5, q40
22.4→22.4 — with identical pools (398,363 / 494,979 / 599,525 /
708,277 / 306,494 / 439,620 / 517,815 / 745,519 / 838,192 /
959,909 — every lane byte-stable). The cert31 delta (page-64 walk
fix + windowed-Triton reroute, PR #217) is measured-neutral on the
qwen lanes it did not target; every cert28-era note on the qwen conc
columns now resolves to re-measured cert31 bytes.

The known variance class holds, not new instability: the tq lanes'
single-sample n1 faces at the 64K/128K rungs swing with MTP acceptance
(the acceptance-K-precision law) — tq_k3v4 128K n1 11.2→5.0 is
chunk-count variance (154→344 stream chunks for the same 600-token
face, identical 74.3s TTFT: acceptance-at-extreme-rungs is
position- and seed-dependent), while the steady anchors (1K/8K/32K)
reproduce within noise across every lane.

## The MX KV lanes: cert31 conc grids at the certified LMC-free posture

The kvm cells run ARC_LMC=0 explicit (the certified posture, r241 law)
— `lmc_lines=0` banked in every posture.txt (the clean-cell
signature; the LMC=1 lanes carry 187-191 lines) and an 18-var census
(the LMCache env vars absent) — vs their r241 values:

| lane (KV dtype) | pool | 1K n1 | 8K n1 | 8K n8 | 32K n1 | 64K n1 | 128K n1 |
|---|---|---|---|---|---|---|---|
| kvm4 (e2m1 K+V) | 721,994 | 88.5→88.4 | 79.7→79.7 | 29.6→29.2 | 63.7→66.0 | 54.6→55.9 | 34.6→40.2 |
| kvm8 (e4m3 K+V) | 386,484 | 86.8→87.0 | 77.8→77.8 | 27.8→27.9 | 59.7→59.7 | 35.9→35.8 | 32.7→32.6 |
| kvmk (e4m3 K + e2m1 V) | 504,832 | 79.9→80.1 | 78.8→78.9 | 27.5→27.8 | 63.5→63.7 | 50.6→50.8 | 35.2→35.6 |

(r241 value → r290 value, per-user tok/s. kvm4's long-rung faces gain:
128K n1 34.6→40.2 (+16%), 32K n1 63.7→66.0 — the mxfp4-KV lane's
byte savings buy more at the deep rungs on cert31; the 8-bit and
hybrid lanes reproduce exactly. The r240b kvm cells — the ARC_LMC=1
posture-confound era, 32 red faces — never enter the comparison.)

## The honest capacity boundaries (28 KV_CAP clamps, zero failures)

Every clamp is the engine's own pool arithmetic banked as a grid end —
the n-ladder stops where KV cannot hold the rung's per-slot need.
Per-cell clamp counts: qf3 3 / qf0 3 / q43 1 / q40 1 / q83 4 / q80 3 /
tq_k8v4 3 / tq_4bit 1 / tq_k3v4 1 / tq_3bit 1 / kvm4 1 / kvm8 3 /
kvmk 3. The cert28 boundaries reproduce exactly: the fp8 lanes stop
64K at the pool-maxf rung (qf3/qf0/q80 n6, q83 n4-class pool) and
128K at n2-n3; the mxfp4 lanes carry 64K through n8 (q43/q40's
599-708K pools); the tq lanes stop at their pool-maxf rungs (n5-n7 at
128K); kvm4 clamps one face (128K n4+), kvm8/kvmk three (64K n4+ /
128K n4+). None of these is a failure — each row is the pool-vs-need
fact the reports present as the lane's honest concurrency ceiling.

## Census + skin posture (13/13)

Every boot carries the MASTER-pid env census (18 vars on the kvm lanes
/ 26-27 on the LMC lanes, source master-proctitle — the wrapper's
full export chain incl. VLLM_XPU_ENABLE_XPU_GRAPH=1,
ZE_AFFINITY_MASK=0,1) and the family-bytes SKIN assertion on all 13
boots: `ARC_SERVE_SKIN family=qwen tmpl=__qwen_default__ rp=<none>
tp=<none>` — the r290 SKIN_FAIL-grade check (stronger than r288's
presence check; zero failures banked). Pools banked per-cell in
posture.txt (`kv_pool_tokens=`); the kvm cells bank `lmc_lines=0`.

## Bank integrity

462 files pulled by tar (md5 `5bb06561dfd45ac049a5c0cc7578916a`
verified both sides); the rig-side SHA256SUMS (355 face JSONs + 13
serve.logs) re-verified `sha256sum -c` clean locally on raw bytes
before any redaction. The 13 serve.logs were the only host-address
carriers — byte-exact python redaction (digit-form regex, newline
counts asserted, zero survivors in both byte forms), pre-redaction
hashes in `SHA256SUMS.rig`, post in `SHA256SUMS.serve-post` (the
divergence IS the redaction record); see
`results/REDACTION-2026-11-30-r290-conc-qwen.md`.

## Rig posture (close-out)

The battery's EXIT trap ran the CLEAN W14 restore
(`r262_w14_restore.sh`) at close — `W14_RESTORE rc=0` at 15:39:12Z,
radiance-test back Up, health + one real generation verified
post-restore (`W14_GEN_OK ... Helsinki, which is also the
country's`). No foreign container touched.

## What this leg completes

The reports-completion law's conc surface is now COMPLETE: the gemma
half banked r288 (PR #232), the qwen half this bank. The ONE docs
regen consumes BOTH conc banks in a single run — the r290 bank enters
the argv after r288 and before r241/r240b/r240c, so `cell_owner`
resolves every qwen conc cell to this bank (argv-order precedence,
proven on the mock dry-run: the full 8-bank argv runs clean, era
notes + footers + posture labels flip to r290 ownership, and the
r293 truthcheck passes 128/128 on the regen'd tree). This bank IS the
era31 evidence for the qwen conc columns.
