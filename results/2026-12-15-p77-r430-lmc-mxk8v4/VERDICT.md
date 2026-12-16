# VERDICT — r430 the qwen4 per-lane LMC matrix, lane 2/3 run 1: mxk8v4 RED, NO VERDICT LINE

**The engine crashed at the FIRST LMC store on the 400-B asymmetric row;
the runner then died at its own bare C-preserve seat BEFORE its verdict
line — `line 3560: STORES1: unbound variable`, 2026-12-15T21:26:39Z,
lane=mxk8v4_400_25600.** This bank is the honest record of BOTH layers,
each red on its own evidence: the ENGINE red (the first-ever `ARC_LMC=1`
on mxk8v4 killed the EngineCore mid-warm-generation) and the RUNNER red
(the FAIL arm never reached the verdict — a runner defect, root-caused
byte-exact and fixed through the authoring chain in the salvage round
that follows this bank).

## The lane and the launch chain (all GREEN to the boot)

- Image `vllm-arc:v0.30.0-b70-p74t` (the working candidate, unchanged),
  model `qwen4-35b-a3b-fp8`, **KV cache dtype `mxk8v4`**, slot_bytes
  **400**, page_bytes **25600** — the banked r376 QSA construction
  constants.
- `R430_LMC_BEGIN` 21:11:39Z; the manifest + serve-script + layer/MTP/
  FA/PLE/overlay/control gates all OK; **the four offline CPU proofs
  GREEN on the preflight**: `R420_PROBEPROOF_OK 42/0` +
  `R424_RTPROOF_OK 33/0` + `R428_MXPROOF_OK 52/0` + `R429_TAGPROOF_OK
  53/0` (the last two incl. arm T, the prefix coupling, mounting THIS
  runner's census seats).
- `R430_W14_STOPPED 21:13:00Z` → `ARC_SERVE_LAUNCHED 21:13:03Z` →
  `R430_C_BOOT_OK 21:21:10Z` + `R430_C_IDENTITY_OK` — the identity gate
  held (the responder was THIS leg's own live EngineCore at the identity
  `qwen4-35b-a3b-fp8`).
- **The lane-form gates GREEN**: `R430_C_KNOBS_OK` (`kvdtype=mxk8v4` at
  the serve layer), `R430_C_LMCFORCE_OK` (the serve tool's own NOTE
  line: `ARC_LMC=1 forced on ARC_KVDTYPE=mxk8v4`),
  `R430_C_MXREC_OK` (the QSA packed-row construction record **x2 TP
  ranks, `format=mxk8v4 slot_bytes=400 page_bytes=25600`, zero
  divergent**), `R430_C_F2REC_OK` (the running image's own `mx_layout`
  derives `slot_bytes=400` LIVE in-container).
- The boot censuses GREEN: `r421_boot_census walk_handoff=1 wrap=4
  hook_ok=4 hook_failed=0 lines=42`; `R430_TAG_BOOT_OK` (`wrap_installed=3
  role_sched=1 role_worker=2 distinct_sigs=1 lines=12`, one sig, zero
  probe failures); `pool_c=392183 tokens`;
  `bootinv_boot_capture lines=0` — the honest MX-lane diagnostic (the
  `[fmreg]` announce is a first-store event; no store had fired at the
  boot seat).

## THE ENGINE DEATH — the first LMC store on the only asymmetric row

The warm trigger's warm generation (the first request that exercises an
LMC store seat on this lane) hung its full 300 s window and returned
**zero bytes** (`bat_warm_resp.json` 0 B); `warm_trigger ...
stores_now=0 polls=3` at 21:26:39Z — **zero store events fired**. The
pass-1 churn probe then got an **instant 0-byte refusal**
(`CHURN1_PARSE_FAIL`, `churn_pass1_resp.json` 0 B): the port was
already closed — the process was dead, not hung.

- **The death is python-level, NOT a kernel fault**: the restore's
  dmesg window is empty (`dmesg_new.txt` 0 B, the fault grep found
  nothing) and `W14_KERNEL_EVENTS n=0`.
- **The traceback was LOST with the container**: the serve process
  death ended the `--rm` container, `docker ps -a` shows no `arc-p74t`,
  and `/root/serve_full.log` died with it — the close-out captures read
  the container LIVE, so on a mid-leg engine death they bank nothing.
  The mirror instrument (the salvage round) exists for exactly this
  class.
- **The r376 exoneration**: the bare engine (no `ARC_LMC=1`) ran mxk8v4
  end-to-end GREEN (`results/2026-12-07-p76f-r376-mxk8v4-green/` —
  boots, serves, generates, +25.1% capacity). Tonight was the
  first-ever `ARC_LMC=1` on k8v4: **the failure is in the LMC handover
  path, not the engine's own k8v4 kernels**.
- **The named suspects** (the fix awaits the traceback — law 6, no
  unevidenced engine change): (1) the stale
  `supports_kv_cache_dtype` gate
  (`vllm_gaudi/xpu/patches/mx_kv/engine.py:539-543`,
  `kv_cache_dtype.startswith("mxfp")` — **rejects `mxk8v4`**,
  contradicting its own ClassVar `supported_kv_cache_dtypes` at L499
  which lists all three lanes; on the tree since the P6.47 landing,
  never widened when r376 added the lane — a consulted-at-attach-seat
  refusal is a leading crash-seat candidate); (2) an uncaught raise in
  the `_arc_attn_pool_view` branches (the LBNHC-contiguity refusal
  L3077 / the r43 permute-contiguity refusal L3117) inside the
  synchronous in-step store seats (`register_kv_caches`, `save_kv_layer`,
  `wait_for_save`, `_lmc_flush_body`, `start_load_kv`); (3) the TQ
  handover on the asymmetric row (K 264 B + V 136 B — mxk8v4 is the
  only lane whose slot packs unequal K/V parts).

## THE RUNNER DEATH — the FAIL arm that never reached the verdict

`R430_A_CHURN1: FAIL` fired, `churn_cell` returned on its early-FAIL
arm — which sets `CHURN_CUM` but leaves `STORES1`/`LOADS0`/`LOADS2`
unset — and the post-churn C-preserve captures read them **bare**:
`/root/build/r430_lmc_matrix_p74t.sh: line 3560: STORES1: unbound
variable`. The pre-churn A-preserve row is `:-`guarded (the r420
cell-A fix); the post-churn C row is not. **The verdict line never
printed** — a runner defect, not evidence: the pre-churn A row proves
the guard class was designed for exactly this FAIL arm and simply never
reached the C seat.

## The salvage round (the fix, through the authoring chain)

Two runner defects + one instrument, authored in
`tools/ar/r430_shell_blocks.py` + spliced in `tools/ar/r430_gen_splice.py`
(the never-retype law), emitted strict `R430_EMIT_OK` (runner md5
`f01368cfee76beb3e1d38865c2843950`, ship `e5a6dd819afe3222c94505d85e83a826`,
idempotent x2, the emitted-tool parse gate green, `--measure` problems=0,
ruff clean):

1. **The C-preserve guard** — `CHURN_CUM_C=${CHURN_CUM:-NA}; ...` (the
   A row's own class; every reader of the _C row is itself `:-`guarded,
   so NA reads NA). **The mechanism proof reproduced the exact kill
   chain byte-exact**: the OLD bare form under `set -u` with the
   counters unset prints `STORES1: unbound variable` rc=127 — the exact
   error + variable from this leg's `leg.log` — and the guarded form
   reaches the verdict line rc=0 with the honest
   `churn_cum_c=0 loads_c=NA`.
2. **THE LIVE SERVE-LOG MIRROR** — a HOST-side redirect over
   `docker exec $CNAME tail -n +1 -F /root/serve_full.log`, started at
   the launcher seat (the maximal-coverage seat: the boot window and
   every later phase). Every byte the engine already wrote is on the
   host when the engine dies — **the traceback survives the container**.
   The file (`serve_live_tail.log`) joins the bank either way.
3. **THE TRAP CLOSE-OUT** — the trap kills the mirror BEFORE the
   restore's `docker rm` and prints the salvage line
   (`SERVE_TAIL_MIRROR bytes=N`); every deref guarded (`${D:-}`,
   `${TAIL_PID:-}`; never `kill 0` — that would signal the process
   group).

## The W14 close-out — clean on the first attempt

The EXIT trap fired at the runner's death: `W14_ATTEMPT 1 21:26:54Z`
→ `W14_ENGINE_SETTLE 241s` (the r425 bcs-reset guard) →
`W14_SERVE_LAUNCHED 21:30:55Z` → `W14_HEALTH_OK 21:35:18Z` →
`W14_KERNEL_EVENTS n=0` → one real generation
(`W14_GEN_OK text=" Helsinki, which is also the country's"`) →
`W14_FINAL rc=0` → `W14_RESTORE rc=0 21:35:24Z`. **The outage window
21:13:00Z → 21:35:24Z = 1344 s = 22 min 24 s**, one clean attempt; the
rig left on the W14 incumbent (identity verified at health + the real
generation).

## Provenance and hygiene

- The as-run runner is the banked fix-round emit, md5
  `1c063a2eec995b48ed7ae8e69acd5dee` (the `0e241854` tree, byte-identical
  to the mxfp8 re-leg bank's `as_run_tools` copy and to the rig's own
  `/root/build/r430_lmc_matrix_p74t.sh`, md5-verified at the pull).
- Born redaction BEFORE the first commit (law 8): ONE banked file, two
  address classes — `<rig-addr>` 15 + `<rig-addr2>` 14, both in
  `closeout/w14_restore_20261215_212653/serve_posture_before.log` —
  byte-exact perl, the re-sweep zero, the 51 CR bytes of the
  as-captured posture untouched; see
  `results/REDACTION-2026-12-15-p77-r430-mxk8v4.md`.
- The 135-file leg dir + the 11-file restore evidence dir pulled via
  one tgz, md5-verified both sides, the archive deleted BOTH SIDES
  after the extracted tree proven complete.

## NEXT

The salvage-round commit (the three fixes over the tracked chain), then
**the mxk8v4 re-leg** — the traceback lands in `serve_live_tail.log`
this time regardless of the engine's fate, the FAIL arm reaches the
verdict, and the exact crash seat names the engine-side fix (the stale
`supports_kv_cache_dtype` gate widening to the ClassVar's own list is
the leading candidate — ONLY on the traceback's evidence). Then lane
3/3 mxfp4 (272/17408, symmetric like mxfp8 — the asymmetric-row class
should not reach it), then r431 the gemma LMC leg. The fp8_e4m3 lane
is r429's own banked GREEN, never re-run. p74t remains a WORKING
CANDIDATE, UNGATED — law 11, the WIDENED all-models precondition
stands.
