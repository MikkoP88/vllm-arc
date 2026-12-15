# VERDICT — r430 the qwen4 per-lane LMC matrix, lane 1/3 re-leg: mxfp8 GREEN

**`R430_LMC_VERDICT GREEN GATE_FAIL=0 lane=mxfp8_528_33792` — 2026-12-15T20:43:45Z**

THE FIRST MX PACKED-ROW `ARC_LMC=1` LANE GREEN, END TO END. The run-1
honest RED is closed exactly as root-caused: both FAIL arms were reader
defects, both fixed through the authoring chain
(`264efffc`, the D18+O1 fix round, proven over the banked run-1 bytes
by `R430_FIXROUND_REPLAY GREEN proofs=4/4`), and this re-leg proves
them LIVE on the engine — the same image, the same model, the same
lane, the same corpus discipline, `GATE_FAIL=0` over all 83 gate arms.

## The lane

- Image `vllm-arc:v0.30.0-b70-p74t` (the working candidate, unchanged),
  model `qwen4-35b-a3b-fp8`, **KV cache dtype `mxfp8`**, slot_bytes
  **528**, page_bytes **33792** — the banked r375 QSA construction
  constants, held EXACT by the running engine (x2 TP ranks, zero
  divergent constructions).
- `R430_LMC_BEGIN` (launch) 19:43:22Z → verdict 20:43:45Z; W14 outage
  window 19:44:43Z → 20:52:16Z = **4033 s = 67 min 13 s**, one clean
  attempt (settle guard held, `W14_HEALTH_OK 20:52:10Z` identity
  qwen3.8-flashnext + one real generation, `KERNEL_EVENTS n=0`,
  `W14_FINAL rc=0`, `W14_RESTORE rc=0`).

## The two run-1 RED arms, closed live

- **`R430_C_BOOTINV_OK`** — the row-width triad held **at the
  post-first-store seat**: the image's `mx_layout` slot_bytes == the
  QSA construction record == every `[fmreg]` announce's
  **`strides[1]`** — `bootinv_census fmreg_row_ok=2 fmreg_tot=2 tp0=1
  tp1=1 fmreg_bad=0 fmreg_fail=0 want_slot=528 seat=post-first-store`,
  the O1 fix's exact law on both TP ranks (each exactly once); the
  boot-seat capture banked its honest diagnostic
  (`bootinv_boot_capture lines=0` — the announce is a first-store
  event; the MX lanes fire it at the pass-1 chunk window).
- **`R430_C_MTPACC_OK`** — the loaded path RESTORED the draft
  acceptance on a **NON-REPETITIVE** output: the r423 rep_guard CLEAN
  on both records (`p1_zr=0.3430 p2_zr=0.5618 class=CLEAN`), the
  sample-dependence of run 1's honest REFUSAL confirmed exactly as
  diagnosed — the same discriminator drew run 1's repetitive sample
  and refused; this re-leg drew a clean sample and the acceptance
  certified (`mtp=class=RECOVERED rep=class=CLEAN` in the verdict
  line).

## GREEN — the lane-form gates

- **`R430_C_KNOBS_OK`** — `kvdtype=mxfp8` resolved at the serve layer.
- **`R430_C_LMCFORCE_OK`** — the serve tool's own NOTE line:
  `ARC_LMC=1` forced on the MX lane (the r176 auto-off posture
  overridden; the r249-repealed legality on the record).
- **`R430_C_MXREC_OK`** — the QSA packed-row construction record x2 TP
  ranks: `format=mxfp8 slot_bytes=528 page_bytes=33792
  source=cache_dtype`, zero divergent.
- **`R430_C_F2REC_OK`** — the running image's own `mx_layout` derives
  `slot_bytes=528` for mxfp8 at head_size 256, LIVE in-container.

## GREEN — the packed-slot byte-fidelity funnel (the lane deliverable)

- **fm2 690/690 clean**, zero concurrent writers, zero null blocks;
  **fm3 22/22**; the r421 posture whole: `hook_4 wrap_4 walk_1 ec_1
  hmok_3 idx11_3`; `reg=2 unreg=0` (both TP ranks' registry, the O1
  seat).
- **`R430_A_P1WINDOW_OK`** — `pre=EXACT win=EXACT cross=LAND s1eq=1`
  (the legitimate r427 crossing class, 22-line window form).
- **`R430_A_CHURNSTORE_OK`** — the STORE events fired x32; the
  churn-score pair covariate `class=HELD` (recorded, never a gate
  leg).
- **`R430_A_CHUNKLOAD` EXACT** — loads x2, k-set exact; chunk pre/window
  EXACT, `cross=LAND`.
- **rt census** — `rt_hit=25344 rt_miss=0 rt_rows=25344 rt_zhit=0`,
  **`rt_lineage IDENTITY`**, store 690 / load 22, the content round
  trip identity on MX packed slots.
- **`R430_C_MX*` all OK** — the mx census v2 whole-log: `pfx=3990
  nopfx=0 stray=0` (the prefix law, zero column-0 blind), `loads=504
  miss=0 posk=462 posm=42 posunk=0`, `poski=462 posmi=0 poskm=0
  posmm=42` (the idx-tier key-lineage law held whole-log; the mam seat
  `mam_s0=132 mam_s1=0` the adapter's cumulative-dummy span, the r428
  record), `p1n=504`, armed_idx 26 / armed_mam 6, the loaded windows
  21 with `lwin0=0` (no empty loaded pass), `nloads=0` (no native
  external load).
- **`R430_TAG_*` all OK** — the kvtag census:
  `keys=6704 tagged=6704 untagged=0 lost=0 keyfail=0`,
  `ops=1258 store=952 lookup=180 retrieve=126`, `op_bad=0`
  (conservation whole), `hits=138 hitsum=504`, `pfx=16864 stray=0`,
  `true=2 rows_bad=0 dt_bad=0` (the engine KV-dtype identity inventory
  agrees with the lane claim), `nsigs=1` —
  `sigs=v1,kv-mxfp8,dt-bfloat16,attn-L11G1Tuint8,idx-L11Tfloat8_e4m3fn,mam-Dbfloat16+float16MalignP589824x1152`.
- **`R430_TAG_CAPS_OK` — the D18 per-object judge LIVE**:
  `cap1=32 cap2=58 cap3=966 cap4=546 capfail=0 judged=1 rt=1
  **bad3=0 ranks=2**` — every capture seat fired, every one of the 966
  get-events read back byte-exact **per object**, the rank join naming
  both TP ranks — the max() mask that run 1's census could only
  roll up is closed on the engine, and it masked nothing (the corpus
  is clean per object).
- **`R430_BAT_CONTRACT_OK`** — `HELD-KNOWN`: no isolation conviction,
  no real loaded-side rate enrichment, the loaded side not inferior,
  the answer term a majority (the robust contract; the battery ran
  whole: 42 window logs, the loaded + native sides).
- **The battery signature / oracle / EXTHR / SEED seats** —
  `KVFMT_C=2 STRIDED_C=2 FORM_C=2 XFER_C=2`, `SEEDDROP_C=0
  SEEDGUARD_C=0 EXTHR_C=1` (the engine cumulative only), `idv_HELD`,
  `seat_instance_3 module_0 pending_0`.

## The preflight (all four offline CPU proofs GREEN on the first run)

`R420_PROBEPROOF_OK 42/0` + `R424_RTPROOF_OK 33/0` +
`R428_MXPROOF_OK 52/0` + `R429_TAGPROOF_OK 53/0` — the last two incl.
arm T: the prefix coupling, the proofs mounting THIS runner's census
seats.

## Provenance

- The as-run runner is the tracked fix-round emit, md5
  `1c063a2eec995b48ed7ae8e69acd5dee` (the ship's 10-file md5 gate
  verified it on the rig BEFORE the launch; the bank's
  `as_run_tools/` copy is byte-identical).
- Run 1's leg dir was moved aside BEFORE this re-leg's redirect opened
  (`p77_r430_lmc_mxfp8_run1_banked`, the re-leg truncation law); run
  1's bank stands untouched at
  `results/2026-12-15-p77-r430-lmc-mxfp8/`.
- Born redaction BEFORE the first commit (law 8): ten banked files,
  `<rig-addr>` 263 across 7 + `<rig-addr2>` 273 across 8 — see
  `results/REDACTION-2026-12-15-p77-r430-releg.md`; the post-pass
  re-sweep reads zero. The restore evidence dir
  (`closeout/w14_restore_20261215_204345/`, 11 files) joins the bank
  at close-out per the run-1 convention (told in the REDACTION note).
- The transport archives deleted BOTH SIDES after the extracted trees
  were proven complete (332/332 + 11/11).

## NEXT

Lane 2/3: **mxk8v4** (400/25600), then lane 3/3 **mxfp4**
(272/17408) — the same runner takes the lane argv; the ship's tool set
is on the rig and the lane dirs are pre-made. The fp8_e4m3 lane is
r429's own banked GREEN, never re-run.
