# r429 — THE KVTAG LADDER GREEN ON THE RE-LEG (GATE_FAIL=0): THE ENGINE KV-DTYPE IDENTITY TAG RODE EVERY KEY THROUGH EVERY SEAT (keys=6782 tagged=6782 untagged=0 lost=0 — THE WHOLE-LOG FUNNEL CONVICTION), THE CAP LADDER LIVE (cap 32/58/966/546, judged=1 rt=1 — the stored digest == the retrieved bytes), AND RUN1's ONE RED — THE ENGINE-CORE's STRUCTURALLY-DOOMED SEED WAITER — IDENTIFIED BY ROLE AT BOOT ON THE IMAGE'S OWN BYTES, FIXED, AND RETIRED WITHOUT TOUCHING A HEALTHY SEAT (R429_KVTAG_VERDICT GREEN 2026-12-15T06:04:56Z)

Two legs ran. Run1 (the RED, 2026-12-15T04:39:52Z) failed exactly ONE
gate — `R429_TAG_WRAP` with `seed_fail=1` — while every other seat was
green. The fix was found in the evidence, proven on the image's own
bytes, applied overlay-side only, and the re-leg (the GREEN,
2026-12-15T06:04:56Z) passed all eight gates with the serve build
never touched twice. This verdict banks BOTH runs: the GREEN leg's
full corpus under `leg/`, and run1's defect-evidence set under
`run1-red/` — including the truncation record below, a close-out
finding about the launch recipe itself.

## THE LANE + THE CHAIN

- Model `qwen4-35b-a3b-fp8` (`/models/qwen4-35b-a3b-fp8`), TP2 on dual
  Arc Pro B70, image `vllm-arc:v0.30.0-b70-p74t`, container
  `arc-p74t`, champion posture fp8 main-KV + fp8 idx, MTP spec=3,
  PLE 15g, graph on, LMCache ON (`ARC_LMC=1`) — the qwen4 lane's
  first full LMC leg.
- The serve build on the rig: the r429 build
  `24017a9544c43d3b0397e3003bfcdbd3` — the r386 build
  `c02fa7a2ea0b999eb6c74b3316e53ecc` plus the two engine-side arm
  passthroughs (`VLLM_ARC_R429_LADDER` / `VLLM_ARC_LMC_KVTAG`) —
  applied in place by `tools/ar/r429_serve_delta.sh` (delta wrapper
  md5 `b2142b2a244de16c6f95e32e4a9706bb`, .r386bak verified), and
  never re-applied: the fix round was overlay-side only.
- The as-run vehicle chain (this bank's `as_run_tools/md5s.txt`):
  runner `r429_kvtag_ladder_p74t.sh`
  `698f5d4063b6c491f1c0242045d79566`, overlay
  `r429_kvtag_probe_det.py`
  `ea6156c4711f17c478417c97af0a713e` (the re-emitted fix round;
  run1 executed its predecessor `d829388f…` — the ONLY byte delta is
  the boot-time role discriminator, commit `a44ed4b3`), tag proof
  `5f51503170439cb8aea0a65d21ea63a9`, adapter
  `a7b3bbf6ac5d6f5270550bdc09dd444e`, the carried vehicles
  `52cef638be7e194a0e3baacf780c246f` /
  `32b40915eda205fce5852e53a59de784` /
  `7efb846eb1563d9e356d0db29e038f2d` /
  `eb7a54157215e5c90bc9b72cd5237bbe` /
  `c79136a8be650be7059fea1a45be73da` /
  `069a8539e39e6b353e17b43b3386c3db` — every one byte-pinned and
  re-verified at ship time.
- The preflight leg banked separately at
  `results/2026-12-15-p77-r429-preflight/` — all four offline proofs
  GREEN in-image before the first boot
  (`R429_PREFLIGHT_PF=0`: probeproof 42/0, rtproof 33/0, mxproof
  52/0, tagproof 53/0 at its full in-image form).

## THE EIGHT GATES — GREEN (the re-leg, banked under `leg/`)

`leg/leg.log` L520–L527, byte-exact:

```text
R429_TAG_FORM_OK (pfx=16967 nopfx=1 stray=0 -- every tagged kvtag registry line READ: the prefix law the mx census carries, over the r429 block's own forms [kvkey / kvop / kvhit / cap1-4 / kvwrap / kvseedwrap] + the patched adapter's [kvtag] / [kvtag-true] lines)
R429_TAG_WRAP_OK (wrap=3 conn4/4=3 wrap_fail=0 seed=2 seats=2 seed_fail=0 -- the r429 block booted ARMED in the live serve: the key seat + the engine ops + the storage-manager seats + the 4/4 connector seats; the seed wrap over the real module seats)
R429_TAG_ADAPTER_OK (adapter=3 worker=2 sched=1 sig_none=0 compose_err=0 nsigs=1 -- the patched adapter's funnel live in BOTH roles: every boot line composed a REAL signature and the role lines + the [kvtag-true] inventory lines carry ONE sig [the scheduler's lookup keys and the worker's store keys are one string by construction]; no compose error, no sig=none)
R429_TAG_TRUE_OK (true=2 engines=3 sig_none=0 rows_bad=0 dt_bad=0 -- the [kvtag-true] registry inventory: every worker process reported the builder registry with the composed signature, the metadata row == the pool row on every engine [the r248 triage law], the lane's dtype claim held [attention at the resolved storage dtype, the byte-opaque idx / mamba engines at uint8])
R429_TAG_KEYS_OK (keys=6782 tagged=6782 untagged=0 lost=0 keyfail=0 keycap=0 -- THE WHOLE-LOG FUNNEL CONVICTION: every key the live leg made through every seat carried the tag [the lookup-server thread + the mamba tier included]; lost=0 = the F1-class seat-drop CLOSED; keycap = the KEYMAX ceiling's CAP line count [fires once per process at 60000 keys])
R429_TAG_OPS_OK (ops=1278 store=970 lookup=182 retrieve=126 tagged_ops=1278 op_bad=0 opfail=0 kn=3391 ret=13824 -- the engine ops through their seats: the tag rode the keys, the kn==kt+ku conservation held on every line, a lookup AND a retrieve answered [the lane is the load: a retrieve seat that never printed is a BLIND seat, never a green])
R429_TAG_HITS_OK (hits=140 hit_sum=504 hit_zero=98 hitfail=0 -- the prefix-hit authority live: the scheduler's promised depth answered, the tag rode the hit path)
R429_TAG_CAPS_OK (cap1=32 cap2=58 cap3=966 cap4=546 capfail=0 judged=1 rt=1 -- THE CAP LADDER LIVE: every capture seat fired [the armed pass-1 stores' gather + digest, the gets' readback judged against the armed registry, the loads' pool readback + the mamba seed writes], the byte round trip EXACT [rt=1: the stored digest == the retrieved bytes])
```

The verdict line, `leg/leg.log` L533, byte-exact:

```text
R429_KVTAG_VERDICT GREEN GATE_FAIL=0 CELLC=fm2_714clean+0concurrent_of_714_seam_714_nz_714_null_0_fm3_22/22_null3_0_r421_hook_4_wrap_4_walk_1_ec_1_hmok_3_idx11_3_reg=2_unreg=0_mtp=class=RECOVERED_rep=class=CLEAN_rt_hit_25344_rt_miss_0_rt_rows_25344_rt_zhit_0_rt_store_714_rt_load_22_rt_lineage_IDENTITY_bat_HELD-NONINF_chunk_EXACT_cload_EXACT_mx_loaded_win_21_empty_0_loads_504_miss_0_posk_462_posm_42_posunk_0_p1n_504_nat_0_armed_idx_26_armed_mam_6_p2_24_24_p1win_32_32_26_6_wrap_3_poski_462_posmi_0_poskm_0_posmm_42_pfx_4018_nopfx_0_stray_0_mam_s0_134_mam_s1_0_kvtag_keys_6782_tagged_6782_untagged_0_lost_0_ops_1278_store_970_lookup_182_retrieve_126_hits_140_hitsum_504_cap_32_58_966_546_judged_1_rt_1_wrap_3_3_seed_2_adapter_3_true_2_nsigs_1_pfx_16967_stray_0_idv_HELD_seat_instance_3_module_0_pending_0 loads_c=2_churn_cum_c=402566_churn_target=396110_pool_c=316888 KVFMT_C=2_STRIDED_C=2_FORM_C=2_XFER_C=2 SEEDDROP_C=0_EXTHR_C=1_SEEDGUARD_C=0 2026-12-15T06:04:56Z
```

Readings: the carried lanes all held (fm2 714 clean / 0 concurrent,
fm3 22/22, rt lineage IDENTITY with 25344 rows, chunk EXACT, the mx
census `pfx_4018 stray_0`, the battery `HELD-NONINF` — both sides
coherent). `idv_HELD`: the churn pass-pair answered identically on
the re-leg (run1's `idv_OPEN` was the answer-split pair covariate —
a RECORDED covariate, never a gate leg; the re-leg's coherent pair
retired it). `SEEDDROP_C=0 SEEDGUARD_C=0` — no seed drop anywhere.

## RUN1 RED — THE ONE DEFECT (the EngineCore's structurally-doomed seed waiter)

Run1's verdict (transcript-preserved; see the truncation record for
why this line is not in a banked log):

```text
R429_KVTAG_VERDICT RED GATE_FAIL=1 CELLC=fm2_714clean+0concurrent_of_714_seam_714_nz_714_null_0_fm3_22/22_null3_0_r421_hook_4_wrap_4_walk_1_ec_1_hmok_3_idx11_3_reg=2_unreg=0_mtp=class=RECOVERED_rep=class=CLEAN_rt_hit_25344_rt_miss_0_rt_rows_25344_rt_zhit_0_rt_store_714_rt_load_22_rt_lineage_IDENTITY_bat_HELD-KNOWN_chunk_EXACT_cload_EXACT_mx_loaded_win_21_empty_0_loads_504_miss_0_posk_462_posm_42_posunk_0_p1n_504_nat_0_armed_idx_26_armed_mam_4_p2_24_24_p1win_30_30_26_4_wrap_3_poski_462_posmi_0_poskm_0_posmm_42_pfx_4038_nopfx_0_stray_0_mam_s0_144_mam_s1_0_kvtag_keys_6792_tagged_6792_untagged_0_lost_0_ops_1288_store_980_lookup_182_retrieve_126_hits_140_hitsum_504_cap_30_56_966_546_judged_1_rt_1_wrap_3_3_seed_2_adapter_3_true_2_nsigs_1_pfx_16999_stray_0_idv_OPEN_seat_instance_3_module_0_pending_0 loads_c=2 KVFMT_C=2_FORM_C=2_XFER_C=2_SEEDDROP_C=0_EXTHR_C=1 2026-12-15T04:39:52Z
```

Every kvtag term was ALREADY green in run1 — keys 6792/6792, lost 0,
ops 1288 all-tagged, the cap ladder `judged=1 rt=1`, pfx 16999 with
0 stray — EXCEPT one term: `seed_fail=1`. The FAIL line (leg.log
L521, transcript-preserved; its own tail names the evidence seat):

```text
R429_TAG_WRAP: FAIL (wrap=3 wrap_full=3 wrap_fail=0 seed=2 seed_fail=1 -- the overlay's boot seats absent or degraded: the arm env [VLLM_ARC_R429_LADDER=1] or the ARC_PD_LMCDIAG_DET bind; read /root/build/p77_r429_kvtag_ladder/kvtag_boot_lines.txt + the [kvwrap] / [kvseedwrap] lines in /root/build/p77_r429_kvtag_ladder/serveC_afterbat.log + the kvtag_boot line in /root/build/p77_r429_kvtag_ladder/kvtag_census.txt)
```

The banked run1 evidence reads the defect completely:

- `run1-red/kvtag_boot_lines.txt` L3–L4: BOTH workers installed their
  seats whole — `[kvseedwrap] installed seats=2
  at=vllm.v1.worker.mamba_utils,vllm_gaudi.xpu.patches.mamba_lmcache_glue
  deferred=0` (Worker_TP0 pid=963, Worker_TP1 pid=1070). L10: the
  EngineCore's own boot form — `[kvseedwrap] deferred seed-absent
  pid=719`.
- `run1-red/serveC_afterbat.log` L5466 — THE SMOKING GUN, 600 s after
  the deferred line: `(EngineCore pid=719) [kvseedwrap] NOT-INSTALLED
  timeout seed-absent pid=719` — the waiter armed in the EngineCore
  and timed out; the census (`run1-red/kvtag_census.txt` L43)
  counted it: `seed=2 seed_seats=2 seed_fail=1 seed_deferred=1`.
- The census's whole-log funnel — keys 6792, ops 1288, `pfx=16999
  stray=0` — was green AROUND the defect: the tag itself never broke.

Root cause (commit `a44ed4b3`): the `[kvseedwrap]` seat wraps the p41
glue `_lmc_seed_write` + `vllm.v1.worker.mamba_utils` — both import
in the TP workers' init ONLY, never in the EngineCore. The overlay's
`_kv_boot()` armed a 600-s seed waiter in EVERY process, so the
EngineCore's waiter could only ever end NOT-INSTALLED — and the
census cannot tell a structurally-doomed waiter from a genuinely
broken worker seat. The discriminator was PROBED ON THE IMAGE'S OWN
BYTES: `docker run --rm --network none` over
`vllm-arc:v0.30.0-b70-p74t` (the oneAPI env form) importing
`vllm.v1.worker.gpu_worker` — `vllm.v1.engine.core` is in
sys.modules in the EngineCore before lmcache's chain fires there,
and the worker graph never imports it (the probe's two checks both
False).

## THE FIX — IDENTIFY BY ROLE AT BOOT (commit `a44ed4b3` + `3a832786`)

The overlay's seed section now arms the waiter only where the seed
can still appear:

```python
if "vllm.v1.engine.core" not in sys.modules:
    threading.Thread(target=_kv_poll_seed, name="r429kvs",
                     daemon=True).start()
```

The EngineCore's deferred seed-absent line becomes its healthy
TERMINAL form (a census term never gated); a genuinely broken worker
still times out LOUD (`seed_fail >= 1` -> `R429_TAG_WRAP: FAIL`).
The pin cascade held end-to-end: the block source edited, the overlay
re-emitted by its generator (`d829388f…` -> `ea6156c4…`, src bytes
49512 unchanged, the block 999 bytes richer), the derive gate's
commit-first demand honored (the overlay committed at its new pin
before the chain re-emitted), the runner + ship re-emitted with ONLY
the pin lines moved (`217e9b1c…` -> `698f5d40…`,
`eee8d14f…` -> `9734b046…`), the gates selftest re-pinned and GREEN
twice byte-identical (`R429_GATES_SELFTEST_OK A8 B35 C32 D13 E19 F27
G28 H2`), ruff 0.17.5 clean. The re-ship moved only the overlay +
runner bytes; the serve build was never re-delta'd — the two
passthroughs were already in place from run1.

The re-leg's boot reads the fix exactly as authored: the EngineCore
printed its terminal deferred line and NO waiter fired there; both
workers installed `seats=2 deferred=0`; the WRAP gate held
`seed_fail=0`.

## THE TRUNCATION RECORD — run1's leg.log (a launch-window law)

The one defect of the CLOSE-OUT, found while banking: run1's leg.log
(534 lines, the RED verdict record) was destroyed by the re-leg's
own launch. The launch command's `> leg.log` redirect opened and
truncated the file BEFORE the runner's `R429_STALE_LEGDIR` gate could
refuse the re-leg into a dirty directory — the runner's stale gate
protects the prior leg's ARTIFACTS (it exits before writing anything
else) but the log file is the redirect's hostage. The banked
`run1-red/leg.log` is therefore the 1-line stale-refusal record:

```text
R429_STALE_LEGDIR: FAIL (/root/build/p77_r429_kvtag_ladder holds a prior leg's artifacts -- move it aside first; a re-leg is a new leg)
```

What survived untouched (the runner exits at the stale gate before
any write): `run1-red/kvtag_census.txt` (44 lines, the full census),
`run1-red/kvtag_boot_lines.txt` (12 lines, the boot extraction),
`run1-red/markers.txt` (311 lines, the census summary lines),
`run1-red/w14_restore.log` (run1's own close-out: W14_STOPPED
03:38:20Z -> HEALTH_OK 04:48:16Z, W14_FINAL rc=0 — the outage 4196 s
= 69 min 56 s, the trap restore clean after the RED verdict). The
smoking-gun serve segment was banked at close-out from the extracted
pull tree (`run1-red/serveC_afterbat.log`, born-redacted per the
REDACTION note). What is preserved ONLY in the session transcript
(the as-run-counts-from-transcript law): the RED verdict line, the
TAG_WRAP FAIL line, and the seven gate-OK head forms — quoted
byte-exact above and in the section below. THE LAW: a re-leg's
launch recipe must move the prior leg directory aside BEFORE the
redirect opens — `mv` first, `mkdir` fresh, then launch — never point
a fresh launch's `>` at a prior leg's dir on the strength of the
stale gate.

Run1's seven other gates, all OK (transcript-preserved; the terms
also embedded in the RED verdict line):

```text
R429_TAG_FORM_OK (pfx=16999 nopfx=2 stray=0 ...)
R429_TAG_ADAPTER_OK (adapter=3 worker=2 sched=1 sig_none=0 compose_err=0 nsigs=1 ...)
R429_TAG_TRUE_OK (true=2 engines=3 rows_bad=0 dt_bad=0 ...)
R429_TAG_KEYS_OK (keys=6792 tagged=6792 untagged=0 lost=0 ...)
R429_TAG_OPS_OK (ops=1288 store=980 lookup=182 retrieve=126 tagged_ops=1288 op_bad=0 opfail=0 kn=3396 ret=13824 ...)
R429_TAG_HITS_OK (hits=140 hit_sum=504 hit_zero=98 hitfail=0 ...)
R429_TAG_CAPS_OK (cap1=30 cap2=56 cap3=966 cap4=546 capfail=0 judged=1 rt=1 ...)
```

Run-to-run census deltas (both green-class, named here so they are
not misread): keys 6792 vs 6782, ops 1288 vs 1278, cap1/cap2 30/56
vs 32/58 — the capture seats' armed-window content varies with the
battery's own store timing; `bat_HELD-KNOWN` + `idv_OPEN` (run1's
churn pair split on the answer term) vs `bat_HELD-NONINF` +
`idv_HELD` (the re-leg's coherent pair) — the idv term is the
RECORDED pair covariate, never a gate leg, and the re-leg retired
it.

## THE W14 CLOSE-OUT

The EXIT-trap W14 restore ran after the re-leg and verified with a
real generation: container `radiance-test` healthy at identity
`qwen3.8-flashnext`, evidence `leg/w14_restore.log` +
`closeout/w14_restore.log` (rig side
`/root/build/logs/w14_restore_20261215_060456`) — KERNEL_EVENTS n=0,
HEALTH_OK 2026-12-15T06:13:20Z, W14_FINAL rc=0; the re-leg's outage
W14_STOPPED 05:05:25Z -> 06:13:20Z = 4075 s = 67 min 55 s. Run1's own
close-out is banked under `run1-red/w14_restore.log` (the outage
4196 s). No arc container left running. The rig's serve build remains
the r429 build with its `.r386bak` — the r430 leg reuses it as-is.

## HYGIENE

- Born-redaction (law 8): NINE banked files carried real host
  addresses at birth — `leg/serveC_afterbat.log`,
  `leg/serveC_final.log`, the five `leg/bat/win/{L2,L3,N6,NS2,R3N}.log`
  window logs, `leg/chunkwin/pre.log`, and the close-out-joined
  `run1-red/serveC_afterbat.log`. Eight were caught + redacted at
  staging, byte-exact, all BEFORE the bank's first commit. The NINTH
  — `leg/bat/win/L2.log` — the staging census MISSED (a found-set
  re-check, not a full-dir census; the pre-add sweep is structurally
  blind to gitignored `*.log` files, so the census was the only
  pre-add line of defense). The post-add staged re-sweep (the
  leak-sweep operational law: re-run after every `git add -f`) caught
  its 7 pool-form lines before the commit — redacted CR-verified
  (0 -> 0), then a fresh full-dir census over every banked file read
  ZERO rfc1918 bytes anywhere. CR counts verified identical
  before/after every substitution; the record is
  `results/REDACTION-2026-12-15-p77-r429.md`. THE LAW this bank pays
  for: a close-out address census is a fresh full-dir grep, never a
  found-set re-check.
- The pull archive `r429_legs.tgz` and the one-off in-image probe file
  were removed on BOTH sides after the extracted trees were proven
  complete (md5 both sides) — the compressed-transport law.
- Every byte in this bank is the runner's own output or the vehicles'
  own bytes: the census spans were span-extracted, never retyped;
  the as-run tool set under `as_run_tools/` is md5-pinned
  (`md5s.txt`); the four proofs are the preflight bank's own
  outputs re-run in-image.

## THE r428 LANDING STAGE LOG (a commit cannot carry the record of its own merge)

Derived from the LIVE gh record (`gh pr view 416` + `git log 8646e389`,
never drafting memory): PR #416, head `feat/arc-p77-r428-genfix-mxrt`
→ base `main`, 3 commits, body empty, MERGED 2026-12-14T15:59:25Z →
squash `8646e389`, subject-only ZERO trailers (verified: one body line,
zero trailer lines, 8742 bytes), pushed to BOTH remotes (origin main +
github main == `8646e389`), the branch absent on both remotes. The
landed subject is the PR head commit's own subject BYTE-EXACT (`f48ff41e`
== `8646e389`, `cmp` identical — the three-way proof held). The landing
rode the gated tool end-to-end (`tools/ar/r422_land_gated.py` — every
stage refuses on a gate miss; the merge's existence is the receipt).

## POSTURE + NEXT

The qwen4 lane's first full LMC leg is GREEN end-to-end: the KV
identity tag rode every key, every op, the hit path, and the byte
round trip; the seed-wrap defect class is closed with a structural
discriminator (role at boot), not a band-aid. The LMCache matrix now
reads: qwen3.8-27b fp8+fp8KV certified GREEN; **qwen4-35b fp8 GREEN
(this leg)**; the qwen4 MX lanes (mxfp8 / mxfp4 / mxk8v4) and the
gemma4-31b LMC lane still to leg. NEXT per the ladder: **r430** —
the qwen4 per-lane LMC matrix (fp8 / mxfp8 / mxfp4 / mxk8v4), then
r431 (gemma LMC), then r432 (the qwen3.8 MX-lane ladder re-proof).
