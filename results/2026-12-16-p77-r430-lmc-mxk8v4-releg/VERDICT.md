# VERDICT — the mxk8v4 lane, run 2: the device-level crash CAPTURED this time — an honest engine red, the two reader reds closed at fixround-2

**Lane `mxk8v4_400_25600` — HONEST RED, no verdict line at the leg
(the runner died at its own `MTP_E1` seat, the same D21 class as
run-1) — 2026-12-16T00:20:43Z → 00:41:56Z (the trap close-out), the
W14 restore green at 00:50:40Z.**

Run-2 of the mxk8v4 lane on the salvage-round runner (the
crash-evidence round: the host-side serve-log mirror
`serve_live_tail.log` — a `tail -n +1 -F` of `/root/serve_full.log`
started at the launch seat — plus the trap close-out). Run-1 died the
same death and lost its traceback with the `--rm` container; run-2
DIED THE SAME WAY and this time the evidence survived: the mirror
(243,777 B) holds every byte the engine wrote through its death —
the five tracebacks, the store-worker `level_zero backend failed with
error: 20` (DEVICE_LOST) lines at 00:30:51, the EngineCore
`TimeoutError: RPC call to sample_tokens timed out` at 00:35:24 —
and the driver banked the devcoredump of the hung engine
(`devcoredump/card2_devcoredump.bin`, 512,776 B).

## THE ENGINE STORY — the device-level crash, captured

The timeline, byte-anchored in the banked evidence:

- **00:30:14Z** — `R430_C_BOOT_OK` (cell C health-200, the probe
  overlay mounted) + `R430_C_IDENTITY_OK` (`qwen4-35b-a3b-fp8`). The
  lane-form gates all green (KNOBS `kvdtype=mxk8v4`, MXREC the QSA
  packed-row construction record x2 TP ranks `format=mxk8v4
  slot_bytes=400 page_bytes=25600` zero divergent, F2REC the image's
  own `mx_layout` deriving 400).
- **00:30:19Z** — the driver resets a HUNG COMPUTE ENGINE on TP1's
  card: `[905643.635442] xe 0000:da:00.0: [drm] Tile0: GT0: Engine
  reset: engine_class=ccs, logical_mask: 0x1, guc_id=32` — one second
  into the first LMC-armed generate. The devcoredump's hung-job
  record: `Job: seqno=599, fence=0, finished=0` (the job NEVER
  finished), `Reason: LR job cleanup, guc_id=32`, IPEHR `0x0e009003`,
  `ROW_INSTDONE[0..2] = 0x00000000` — the row/DPAS units read ZERO
  while the sampler/SC units read `0xffffffff`: a kernel stuck at its
  row stage, a DEPENDENCY-WAIT signature, not a data fault.
  `RING_BBADDR 0x0000d556a6af6b35`, head 332 / tail 990.
- **00:30:51Z** — DEVICE_LOST surfaces in the app: both store
  workers die with `RuntimeError: level_zero backend failed with
  error: 20` at the store path's `slot_mapping.to(device)`
  (`vllm_v1_adapter.py:4858`, `wait_for_save`) — five tracebacks in
  the mirror, the store workers had been ACTIVE at 00:30:20 (the
  `LMCache store` thread lines, `Pinned host allocations disabled
  via LMCACHE_DISABLE_PINNED_MEMORY` — the D2H gather ran on PAGEABLE
  host memory).
- **00:35:24Z** — the EngineCore dies of `TimeoutError: RPC call to
  sample_tokens timed out` (the hung engine never returned the
  sample).
- **No `[fmreg]` line ever fired** — the first LMC store never
  completed on EITHER rank (`warm_trigger ... stores_now=0` at both
  probes; the bootinv capture banked empty, the honest MX-lane
  first-store-event diagnostic).

**RUN-1'S RECORD IS CORRECTED HERE**: run-1 was THE SAME FAULT —
`[894300.048588] xe 0000:da:00.0: Engine reset: engine_class=ccs,
logical_mask: 0x1, guc_id=32`, the SAME engine class, the SAME card,
the SAME guc_id, 11343 kernel-seconds before run-2's reset = exactly
the 3 h 09 m 04 s between the two legs' crashes (21:21:15 →
00:30:19). Run-1's "python-level NOT kernel" attribution was a DMESG
READER-WINDOW DEFECT (the evidence was read only inside the restore
window, after the fault; the correct window shows the same ccs
reset). The mxk8v4 lane's engine death is ONE fault class, seen
twice: a ccs (compute) engine hang on TP1's card one second into the
first LMC-armed generate.

r376 exonerated the bare engine (`results/2026-12-07-p76f-r376-mxk8v4-green`:
mxk8v4 e2e GREEN without `ARC_LMC`) — the failure is the LMC-ARMED
path on the asymmetric row (mxk8v4 is the ONLY lane with unequal
K/V parts: K 264 B + V 136 B = 400 B slot), not the engine's own
k8v4 kernels.

## THE LANE CHAIN GREEN TO THE DEATH

The manifest + serve-script + layer/MTP/FA/PLE/overlay/control gates
OK; the four offline CPU proofs GREEN on the preflight
(`R430_PROBEPROOF_OK` 42/0, `R424_RTPROOF_OK` 33/0,
`R428_MXPROOF_OK` 52/0, `R429_TAGPROOF_OK` 53/0);
`R430_W14_STOPPED 00:22:04Z` (no process, host port unbound);
`R430_C_BOOT_OK` + `R430_C_IDENTITY_OK`; KNOBS + LMCFORCE
(`ARC_LMC=1` forced, the r176 auto-off overridden) + MXREC + F2REC
green; the r421 boot census `walk_handoff=1 wrap=4 hook_ok=4
hook_failed=0 hybrid_prefix=0 lines=42`;
`R430_TAG_BOOT_OK` distinct_sigs=1 zero probe failures;
`pool_c=392183`; `bootinv_boot_capture lines=0` (the honest MX-lane
diagnostic — the announce is a first-store event and no store ever
fired).

## THE REDS, DECOMPOSED

- **THE ENGINE RED (real)**: `R430_A_CHURN1: FAIL` (the pass-1 probe
  returned nothing — the engine died mid-probe) +
  `R430_C_TRACEBACK: FAIL` (5 in the probe cell serve log) + every
  C-cell census gate red in the HONEST-VACUOUS class: FM2/FM3
  `lines=0` (no store ever completed, so no transfer-verify line
  exists to count), RTCOUNT/RTMISS/RTLINE (the registry saw nothing),
  MTPACC `p1_acc=0` over thin evidence, KVFMT/FORM/XFER_PRESENT
  absent-class (the fix's detector never engaged because no store
  fired), EXTHR 0.0% (no retrieval engaged). **The walk was NOT
  among the real reds** —
- **D19 — the R421WALK needle (a READER defect, closed)**: the gate
  red'd `walk_total=1 handoff=0` while the log's own bytes hold the
  walk CORRECT — `source=handoff (fa_gidx=6 fa_gidxs=[6]
  idx_layers=11)` exactly once in the EngineCore, the hybrid sibling
  printing the same 6. The needle pinned `fa_gidx=5` — LANE GEOMETRY,
  not truth (the kv-cache group list is page-size ordered; mxk8v4's
  25600-B page makes the full-attention group index 6). Fixed +
  proven at fixround-2
  (`results/2026-12-16-p77-r430-fixround2/`): the pinned needle read
  0 over the same mirror bytes where the form-tolerant needle + the
  fa cross-check read `walk=1 walk_fa=6 hm_fa=6` GREEN. The
  wrong-slot-plan → OOB → hang hypothesis is DEAD — the walk seated
  the right slot plan for this lane.
- **D21 — the bare MTP window markers (the verdict line lost)**: the
  engine died mid-probe so the early-FAIL arm returned before
  `MTP_E1` was assigned, and `bat_census` read it BARE under `set -u`
  — `line 1322: MTP_E1: unbound variable` (banked `leg.log` L155) —
  the runner died at its own verdict assembly, again. Fixed at
  fixround-2 (skip-if-unset guards; the naive `:-0` form rejected —
  `sed -n "1,0p"` prints line 1, a proven vacuity trap).

## THE W14 CLOSE-OUT

`W14_ATTEMPT 1 00:41:56Z` → `W14_ENGINE_SETTLE 241s` (the r425
bcs-reset guard — no boot inside 240 s of the restart) →
`W14_SERVE_LAUNCHED 00:45:57Z` → `W14_HEALTH_OK 00:50:40Z` (identity
`qwen3.8-flashnext` + one real generation:
`W14_GEN_OK text=" Helsinki, which is also the country's"
finish=length`) → `W14_KERNEL_EVENTS n=0` → `W14_FINAL rc=0`. One
clean attempt. **The outage 00:22:04Z → 00:50:40Z = 1716 s = 28 min
36 s.** The rig left on the W14 incumbent.

## THE BANK + HYGIENE

The as-run tools banked with exact provenance: the runner
`r430_lmc_matrix_p74t.sh` (md5 `f01368cf...`) + the ship
`r430_ship_lmc_matrix.sh` (md5 `e5a6dd81...`) extracted from git
`de1f1984` (the salvage-round commit) and cross-checked against the
rig's launched copy — exact match. **Born redaction BEFORE the first
commit**: 144 main-LAN rig-form bytes + 140 request-source pool-form
bytes across exactly four files
(`closeout/.../serve_posture_before.log` 120 + 119,
`serve_live_tail.log` 8 + 7, `serveC_final.log` 8 + 7,
`serveC_afterbat.log` 8 + 7) — byte-exact perl; the re-sweep reads
zero; the 51 CR bytes of the as-captured W14 posture form preserved
untouched; `results/REDACTION-2026-12-16-p77-r430-mxk8v4-releg.md`
the scope + method + closeout-convention note. The transport tgz
deleted BOTH SIDES after the extracted trees proven complete
(267-file legdir + the 11-file closeout tree).

## THE DISPOSITION (law 6 — only on captured evidence)

- **Landed with this leg's analysis**: the stale
  `supports_kv_cache_dtype` predicate (`engine.py`) now reads its own
  ClassVar — the predicate contradicted the ClassVar since the r376
  lane addition (it kept the `mxfp` prefix and would have REJECTED
  the mxk8v4 lane in any consumer that consults it, e.g. the wheel's
  backend-validation path). A latent rejection risk, closed; NOT
  the hang mechanism (it never fired on either leg).
- **Known-necessary, NOT established as the hang mechanism**: the
  r410 FA2 branch's EVEN-SPLIT row view (`_arc_attn_pool_view`'s
  `_hs = shape[3] // 2` = 200) is byte-WRONG at the K/V boundary on
  the asymmetric row (true K 264 | V 136) — a corruption-class
  defect for this lane, to be fixed by true per-part extents
  regardless; but it is a pure self-consistent view (no OOB, cannot
  itself hang a kernel).
- **The hang seat, OPEN**: the candidates on the captured evidence —
  (1) the first LMC-armed forward/store device work on the packed
  asymmetric row (the QSA kernels with LMC armed), (2) the
  store-worker D2H gather on PAGEABLE host memory
  (`LMCACHE_DISABLE_PINNED_MEMORY` was set), (3) the interplay of the
  store path's `slot_mapping.to(device)` H2D with the hung compute
  engine's reset. The named kernel is required before any engine
  change (law 6).

## NEXT

The mxfp4 lane (272/17408 — symmetric like mxfp8, the
asymmetric-row class does not reach it), then r431 the gemma LMC
leg; fp8_e4m3 = r429's banked GREEN never re-run. The mxk8v4 engine
analysis continues in parallel on the captured evidence. p74t
remains a WORKING CANDIDATE, UNGATED — law 11, the WIDENED
all-models precondition stands.
