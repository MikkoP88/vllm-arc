# VERDICT — r430 the qwen4 per-lane LMC matrix, lane 1/3: mxfp8

**`R430_LMC_VERDICT RED GATE_FAIL=2 lane=mxfp8_528_33792` — 2026-12-15T15:16:51Z**

The FIRST MX packed-row `ARC_LMC=1` boot on the qwen4 lane. An honest
RED: the packed-slot byte-fidelity story — the deliverable the lane
exists to prove — is GREEN on the live bytes end-to-end; the two FAIL
arms are (1) the leg's own BOOT-INV census reading too early (a
reader-model gap, the r427 class — the engine clean, the observed
announce proves the triad held) and (2) the honest MTP acceptance
discriminator refusing a REPETITIVE battery sample (the recorded
covariate, never an engine defect). Both fixes are named below; one
fix round + re-leg closes the lane.

## The lane

- Image `vllm-arc:v0.30.0-b70-p74t` (the working candidate, unchanged),
  model `qwen4-35b-a3b-fp8`, **KV cache dtype `mxfp8`** (the FIRST MX
  packed-row LMC-ON boot on this model), slot_bytes **528**,
  page_bytes **33792** — the banked r375 QSA construction constants,
  held EXACT by the running engine (x2 TP ranks, zero divergent
  constructions).
- `R430_LMC_BEGIN 14:20:22Z` → verdict `15:16:51Z`; W14 outage window
  14:21:44Z → 15:25:42Z = **3838 s = 63 min 58 s**, one clean attempt
  (settle 241 s, `W14_HEALTH_OK 15:25:36Z`, one real generation,
  `KERNEL_EVENTS n=0`, `W14_FINAL rc=0`, `W14_RESTORE rc=0`).

## GREEN — the lane-form gates (the r430 deliverable)

- **`R430_C_KNOBS_OK`** — `kvdtype=mxfp8` resolved at the serve layer
  (`--kv-cache-dtype mxfp8`): the lane argv reached the engine args.
- **`R430_C_LMCFORCE_OK`** — the serve tool's own NOTE line:
  `ARC_LMC=1` forced on the MX lane (the r176 MX auto-off posture
  overridden by EXPLICIT ARC_LMC=1; the r249-repealed legality on the
  record).
- **`R430_C_MXREC_OK`** — the QSA packed-row construction record x2 TP
  ranks: `format=mxfp8 slot_bytes=528 page_bytes=33792
  source=cache_dtype`, zero divergent mxfp8 constructions.
- **`R430_C_F2REC_OK`** — the running image's own `mx_layout` derives
  `slot_bytes=528` for mxfp8 at head_size 256, LIVE in-container
  (`f2_record.txt`); the scales ride the slot BY CONSTRUCTION.

## GREEN — the carried r429 chain on the MX lane

- **FM2** `fm2=690 seam=690 clean=690 nz=690 nullblk=0
  concurrent_writer=0` — every store transfer byte-true on the packed
  MX slots, zero null-block labels.
- **FM3** `fm3=22 clean3=22 nz3=22 nullblk3=0` — every load byte-true.
- **Round trip** `rt_census store=690/690 load=22/22 rows=25344
  hit=25344 miss=0` + `rt_lineage lineage=IDENTITY p1=25344 nonp1=0` —
  THE CONTENT ROUND TRIP IS IDENTITY at the armed attention tier on
  MX packed slots: stored-object == retrieved-object, the probe's own
  rows.
- **Chunk plan** `pre=EXACT win=EXACT cross=LAND s1eq=1` (stored 22 ==
  2×(10 + mam_dec 1), the r427 crossing-step class); **chunk load**
  EXACT (`loads=2 ks=11`).
- **MX census v2** `pfx=4010 nopfx=0 stray=0 loads=504 miss=0
  p1n=504 posk=462 posm=42 posunk=0 poski=462 posmi=0 mam_s0=142
  mam_s1=0 armed_idx=26 armed_mam=6` — the whole-log prefix law held,
  the idx-tier key-lineage law held, zero wrong-object loads, the mam
  seat's structural start=0 record carried.
- **KV-dtype identity tag** `keys=6714 tagged=6714 untagged=0 lost=0
  ops=1268 store=962 lookup=180 retrieve=126 hits=138 hitsum=504
  cap=32/58/966/546 judged=1 rt=1 wrap=3/3 seed=2 adapter=3 true=2
  nsigs=1 pfx=16904 stray=0` — every key through every seat tagged
  `kv-mxfp8`, THE BYTE ROUND TRIP EXACT (rt=1), the cross-lane
  isolation STRUCTURAL by construction.
- **Battery** `R430_BAT_CONTRACT contract=HELD-NONINF` — the loaded
  side not inferior to native (majority 1400 vs 1400, atcap 0,
  deg 2/17 vs 2/17, fisher_p=1.0, iso 1/4 vs 1/4, parsed 21+21
  non-vacuous, sigbad=0).
- r421 hook/wrap/walk/quiet all OK (`hook_4 wrap_4 walk_1 ec_1
  hmok=3 idx11=3`), KVFMT/FORM/XFER 2/2/2, SEEDDROP 0, SEEDGUARD 0,
  EXTHR non-vacuous (external hit rate 3.0%), RAM/KHEALTH clean.

## RED — the two arms, root-caused

### 1. `R430_C_BOOTINV: FAIL` — the census read too early (reader-model gap)

`fmreg_row_ok=0 of tot=0` — the triad's census read
`/root/serve_full.log` at the boot-gate seat (14:29:48), but the
`[fmreg]` announce is a **first-store event** (`_FM_REG_SAID`, once per
process, at the probe's first store-path call) — on this MX lane the
first store fired at the pass-1 window (14:32), NOT at the boot probe.
The fp8 lanes stored during the boot probe, which is why the r429 bank
read tot=2.

**The observed announce proves the triad HELD** (banked at
`chunkwin/pre.log` lines 816–817):

```
(Worker_TP0 pid=962) [fmreg] reg_n=11 shape=(293, 1152, 2, 264) strides=(7096320, 528, 264, 1) fromptr_strides=(608256, 528, 264, 1) pitch0_ratio=11.6667
(Worker_TP1 pid=1068) [fmreg] reg_n=11 shape=(293, 1152, 2, 264) strides=(7096320, 528, 264, 1) ...
```

metadata row (mx_layout.slot_bytes=528) == pool-view row
(`strides[1]=528`) == the QSA record's slot_bytes (528) — both TP
ranks, reg_n=11. The engine is clean; the gate's read seat and its
row-bytes law are the defect (two parts):
1. **The read seat**: the census must re-read at a post-first-store
   seat (after the pass-1 chunk window, where the announce has fired).
2. **The row-bytes law**: the emitted awk judges
   `stride[-2] × stride[-1]` = 264 × 1 = 264 ≠ 528 — WRONG for the
   observed form. The registered pool view is the fp8-element form
   `(pages, tokens, 2, head_size+scale)` where the slot =
   `strides[1]` = 528 B directly. The law must be
   **`strides[1] == slot_bytes`** (holds on both observed lane forms:
   fp8 512, mxfp8 528). The header prose's "packed uint8 LBNHC view"
   assumption does not describe this register path's view.

The verdict's `reg=0` term is the same root cause (the FMREG
retirement's LIVE successor count rode the same too-early read).

### 2. `R430_C_MTPACC: FAIL` — REP-INFLATED, the honest discriminator

`rep_guard len_p1=3741 len_p2=649 p1_dom=0.0136 p1_zr=0.0700
p2_dom=0.0170 p2_zr=0.5618 class=REPETITION` — the p2 battery sample
emitted repetitive prose (the manifest-count prompt repeating "The
answer is 1400.0" through the whole output, visible in the banked
`N9_FULL` record). The r423 discriminator honestly refuses to read
MTP acceptance on a repetitive output — a draft trivially predicts a
repeated token. The RECORDED covariate (`mtp=class=RECOVERED
ratio=0.8087`), never a gate leg; the robust verdict is the battery
contract (HELD-NONINF, green). Sample-dependent: r428/r429 drew clean
samples (`rep class=CLEAN`).

## The honest record

- `churn_class BROKEN` — the single-read pair covariate, never a gate
  leg (the robust contract is the battery).
- No oom, no kernel faults, no seed-wrap failures (`seed_fail=0`),
  no lane refusal; the four offline CPU proof preflights GREEN
  (PROBEPROOF 42/0, RTPROOF 33/0, MXPROOF 52/0, TAGPROOF 53/0)
  before the boot.

## The fix round (next, after owner analysis)

1. BOOTINV: re-site the census read to a post-first-store seat
   (post-chunk-window), law `strides[1] == $EXP_SLOT`; re-tell the
   header's triad prose to the observed view form; keep the boot-time
   capture point as the banked announce record (never a gate).
2. MTPACC: no engine fix — the discriminator is working as designed.
   If the re-leg draws a clean sample the lane lands GREEN; if
   REPETITION repeats, the lane lands with the covariate recorded and
   HELD-NONINF as the robust verdict (the established battery law).
3. Then the remaining lanes: mxk8v4 (400/25600), mxfp4 (272/17408),
   one lane per launch; the fp8_e4m3 lane is r429's own banked GREEN,
   never re-run.

## Bank contents

- `leg.log` + the full marker/census corpora (`markers.txt`,
  `mx_census.txt`, `kvtag_census.txt`, `f2_record.txt`,
  `fmreg_shapes_boot.txt`, `rt_*`, `chunkwin/`, `bat/`,
  `cellC_churn/`, `churn/`)
- `bootC.txt`, `serveC_final.log`, `serveC_afterbat.log`
- `closeout/w14_restore_20261215_151651/` — the restore evidence
- `as_run_tools/r430_lmc_matrix_p74t.sh` — the as-run runner (md5
  `5409d954c9e4c35a57aa3b883ab3a428`, byte-identical to the tracked
  `tools/ar/r430_lmc_matrix_p74t.sh`)
- Born-redaction: `results/REDACTION-2026-12-15-p77-r430.md` (417 +
  418 byte occurrences, two address classes, zero residual)

p74t remains a WORKING CANDIDATE, UNGATED — law 11, the WIDENED
all-models precondition stands.
