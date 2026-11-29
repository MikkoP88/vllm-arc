# VERDICT — P6.47 r277: the prefill-path oracle + ownership registry

    R277_DONE rc=0 2026-11-29T01:51:40Z   W14_FINAL rc=0 01:56:13Z (health-200 + one real gen)
    red=5 (T1 T2 T3 T4a_france T5a; the "Out of range float values are not JSON compliant: nan" 400 class)
    arms=[T1] [T2] [T3] [T5a] VICTIM_ONLY-labeled; [T4a_france] NO_DATA (burst) — RECLASSIFIED below: the
    zq1 class is a KERNEL-BIRTH signature, not a pool-victim class. See section 2.

**The one true unknown this leg targeted — the nan birth site — is ANSWERED:
the birth is the NATIVE WINDOWED DECODE KERNEL producing nan from all-finite
inputs, content-dependent, first at T1's first decode step. The prefill path
is exonerated end-to-end. The r276 hypothesis (nan born in prefill compute)
is REFUTED by direct measurement.**

## 0. Run record

- Posture: mkg (ARC_KVDTYPE=mxk8v4 ARC_MXKV_NATIVE=1, graphs 0), g3 skin
  (family=gemma asserted at boot, empty parsers), image cert30
  (`vllm-arc:v0.30.0-b70-cert30`).
- Overlay: built from the image's OWN mx_kv copy; the r276 edit set applied
  BY IMPORT from the banked p276_overlay_build.py (byte-exact by
  construction), plus five anchored r277 edits. engine_md5
  `30ce0647b11905f66860c9b1d51fe486` byte-identical local vs rig build.
  triton_mx_decode md5 `e33aa7b7` (the r269-fixed bytes, asserted in the
  runner).
- Byte-exact reproduction vs the r276 bank:
  `decxchk=44040 storec=45360 sdiff_nan=31918 preq=1560 preout=16560
  pfbl=120 btf=51480 err={}` and the r276 zero-signature split reproduced
  exactly (`zsig_qfin0=24826 zsig_qfin1=408 zsig_skip=120`) — the corrected
  join's classification validates against the r276 hand-verified census.
- Instrument health: `err={}` (zero instrument exceptions), the preout
  oracle discriminates (clean_ref_omax 0.010324 vs the RED cells'
  0.0099-0.0103 all inside the healthy flash-vs-SDPA bf16 band), and the
  120 `omax=SKIP` lines are exactly the warmup profile rows (q=128 > 512
  keeps the finiteness canary only — by design).

## 1. The prefill exoneration (the r276 hypothesis refuted)

- **preq** (entry canary, 1,560 lines): ZERO lines with `qfin=0`, ZERO with
  `kfin=0`, ZERO with `vfin=0` (direct greps over the raw trace). Query, K
  and V are finite at every prefill attention entry, every cell.
- **preout** (the first-chunk SDPA oracle, 16,560 lines, all fast-path —
  every disc prompt fits one chunk): `pof0=0` on every cell; `omax` at the
  clean band everywhere (0.0099-0.0103; clean_ref 0.010324). No prefill
  attention output was ever nonfinite, and no finite-input kernel deviation
  beyond the precision band exists on the first-chunk lane (the xcheck3
  bulk class is ABSENT here).
- All prefill-era **stores** are clean: the first `kfin=0` store in the
  entire trace sits at the first DECODE step (01:49:33), not in any prefill.
- The r276 pillar-3 chain ("healthy prefill store, nan first-decode store
  40 ms later → prefill compute births the nan") is dissolved: the real
  chronology is a healthy prefill, then a DECODE-KERNEL birth at the first
  decode step (section 2). The "40 ms" gap was the prefill-to-decode
  scheduling gap, not an unmeasured prefill compute region.

## 2. THE SEED — runtime-pinned at the first decode step

The first nonfinite event of the whole trace (line 68,843), at **T1's
FIRST DECODE STEP** (01:49:33, `sl=[42]`, one second after T1's bracket
opens), the 7th attention call of the step:

- impl `id=135602912392352`, slide pool (`win=1024`,
  `cache=(2956, 64, 8, 400)`), row `bt0=[705, 624, 9, 8]`
- its own store, seconds earlier (line 68,835): **clean** (`kfin=1`,
  `sdiff=1.140625`)
- its query: **finite** (`qfin=1`)
- its walked rows, all provably finite at that moment: rows 0-40 = this
  pool's own prefill stores (all clean before this second — section 1),
  row 41 = its own just-stored clean bytes
- its measured OUTPUT: **nonfinite** (`ofin=0`)

The pool was NOT poisoned when this nan was born. The join's `zq1` class
label ("finite-query nan-walks; poisoned pool reads, not a source") is
therefore a MISNOMER for the seed event and the class generally: these are
**kernel births** — the kernel's own output tensor went nonfinite from
all-finite inputs.

**The twin control (the single cleanest fact in this bank):** call 1 of the
same step (`id=135602912386256`) walked the byte-identical row
(`bt0=[705, 624, 9, 8]`, including the identical stale row-buffer junk)
with a different layer's query and came out **clean** (`qfin=1 ofin=1`,
`dmax` finite). Same pool bytes, same lane, different query content: one
clean, one nan. The deciding variable is the **query x kernel content**.

**The lane isolation:** ALL 530 `zq1`-class events (both workers) are
`lane=nat`. ZERO on `lane=tri` (the r269-fixed Triton decode, byte-exact
static since r273). The cascade class (`qfin=0` — nan query entering, nan
out, the expected downstream of any nan stream) appears on both lanes
(26,432 nat + 5,486 tri) and is not a lane indictment. **The native
windowed decode kernel is the sole birth site; the Triton implementation of
the same math is clean on the same content.**

**Content- and layer-dependence:** the birth layer MIGRATES with the
evolving tokens — T1's opening steps at `...392352` (5 events), then
`...386256` (31), the dominant `...083344` (222), `...680464` (2). T2/T3
(the same prompt family; first decode at `sl=[45]`) birth at `...386256` —
same prompt → same hot layer → the byte-exact cross-boot RED reproduction
explained. Head-half selectivity is visible: TP0 carries 260 zq1 events vs
TP1's 148 (the hot head(s) sit in one worker's half; the TP all-reduce
still propagates the nan to both workers' residual streams, which is why
both workers' cascades appear).

## 3. The amplification anatomy (traced line-by-line)

Birth at call 7 (`ofin=0`, 68,843) → the residual stream nonfinite → call 8
(`id=135601247680464`): its K/V projection nonfinite → **the first
`kfin=0` store** (68,847) and `qfin=0` (68,855) → every subsequent call of
the step stores and attends nan (C', D', E', F'... the visible cascade in
~20 lines). From there:

- **31,918 nan stores** across the trace — nonfinite K/V handed to stores
  by every downstream layer of every poisoned step.
- **The per-step re-birth loop:** one zq1 per step per worker across T1
  (`sl=42` → `97`; 118 events both workers). Each new step's input token
  resets the stream to finite (any token id → finite embedding); the token
  sampled from nonfinite logits is deterministic (argmax over nan), so the
  same content re-triggers the birth every step. This is the engine-level
  kin of the r275 REP-LOOP attractor (the same garbage-token loop at the
  generation level, on the V=e2m1 lanes).
- **Cross-request transmission:** poisoned pages are freed on cell
  completion and legitimately re-allocated to later requests (per-pool
  block-id recycling — section 4), which routes nan rows into later
  requests' walks: the state-conditional RED/CLEAN face and the recovery as
  poisoned pages age out of live sets (the r276 first-hit/re-hit classes).
- **T5b (the clean re-hit)**: its own stores went nonfinite (`kfin0=114`,
  `zq0=116`) inside its 9-second window while its response still passed —
  the poisoned CACHED-PREFIX class: T5b re-walks T5a's cached prefix rows
  (T5a's cascade wrote nonfinite bytes into the shared prefix-cache
  blocks) during its continuation prefill. NOTE the instrument boundary:
  the preout oracle models the in-tensor (no-pool) part only, so its omax
  stayed at the clean band while the engine's real kernel read the cached
  nonfinite rows — the cached-continuation lane needs a pool-side monitor
  (r278 instrument item).

## 4. The registry read — two instrument-level corrections

- **The DA census is a second-resolution artifact, NOT a double-alloc.**
  The 11 flagged blocks (11 x 20 impl ids at 01:51:17, slots [0,1]) come
  from the `(id, wall-second)` key colliding ~25 decode steps (~40 ms each)
  of legitimate allocation churn: at that second the two co-decoding
  requests (T4a_france's tail + the boundary health gen, `sl=102/101`)
  show DISJOINT per-step block rows. No single step ever held one block
  under both slots. The T4a_france NO_DATA annotation (burst-window
  bracket overlap) is unaffected.
- **The per-layer-pool discovery (the registry conflation).** Two
  different impls (`...386256` vs `...392352`) hold byte-identical rows
  `bt0=[705, 624, 9, 8]` — the SAME block ids including the same stale
  junk — because EVERY LAYER has its OWN pool (identical shapes recur:
  slide `(2956, 64, 8, 400)`, glob `(2956, 128, 2, 800)`), and the
  allocator recycles the same id sequence per pool. Consequences:
  (a) a shape-keyed "block 623" is up to ~46 different physical pages —
  the r276 "transmission hub" reading of 623 dissolves into ordinary
  per-pool reuse; the r274 block-set law's direction (cross-request reuse
  within a pool transmits poison) still holds, refined to per-pool;
  (b) the btf rows' descending prealloc sequence (618, 617, 616... per
  impl) confirms each layer's pool pre-allocates its own next block —
  the allocation anatomy the pfbl instrument was built for.
- Registry lessons for the next join: step-ordinal keys (a counter in the
  emitters), not wall-seconds; key pools by impl id, not cache shape.

## 5. Cell chronology (brackets from disc.json)

| cell | bracket | ok | first-nan | per-cell evidence |
| --- | --- | --- | --- | --- |
| T0 | 01:48:43-01:49:32 | 200 | none | fully clean: qfin0=0 kfin0=0 zq1=0 |
| T1 | 01:49:32-01:49:57 | 400 | 01:49:33 (first decode, sl=42) | zq1=118 kfin0=7180 omax=0.009958 |
| T2 | 01:49:57-01:50:21 | 400 | ~01:50:00 (sl=45) | zq1=124 kfin0=7240 omax=0.010122 |
| T3 | 01:50:21-01:50:45 | 400 | same shape | zq1=124 kfin0=7242 omax=0.010010 |
| T4a_fib | 01:50:45-01:51:18 | 200 | none (own rows finite throughout) | zq1=8 zq0=472 = france's shared-batch flagging; kfin0=7564 = the shared bracket carrying france's cascade |
| T4a_france | (same bracket) | 400 | burst era | NO_DATA (join attribution artifact; the r276 law held) |
| T5a | 01:51:18-01:51:27 | 400 | 01:51:00 era (sl=[69,68], two-slot burst) | zq1=34 kfin0=2578 |
| T5b | 01:51:27-01:51:36 | 200 | inside window (cached-prefix class) | kfin0=114 zq0=116, response passed |

The r276 bank's "fib's first-decode store nan at 00:55:26" cell attribution
is corrected: 00:55:26 was that boot's T0-window-end = T1's first decode
moment. The healthy-prefill → nan-first-decode chronology belongs to T1.
Banks are immutable; this is the record (the r274 raw-slot-retraction
precedent). The block-623 correction (runner header, PR #212) stands, with
section 4's per-pool refinement.

## 6. Why the mkg lane (the dtype axis, for r278)

e4m3-K (max magnitude 448) reaches score space that e2m1-K (max 6.0)
mathematically cannot — consistent with a score/softmax overflow mode in
the nat kernel that the e4m3-K lanes can hit and the e2m1-K lanes cannot.
This matches the posture table: mkg (e4m3 K + e2m1 V) RED on this disc face,
m4g (e2m1 K+V) never RED, and the battery-green of m8g does NOT exonerate
its disc face — the disc face has only ever been run on mkg. The r278
controls test the axis directly: the m8g disc (e4m3 K; prediction RED) and
the m4g disc (e2m1 K; prediction clean).

## 7. The remaining surface (r278, evidence-ordered)

1. **The fix path — the nat-kernel nan mode.** Two vehicles, cheapest
   first: (a) ROUTE the windowed decode to the Triton lane (the e33aa7b7
   bytes: byte-exact static r273, zero births runtime in this bank) and run
   the mkg disc + battery on the routed posture — if green, the mkg lane
   flips GREEN with the nat lane's nan mode documented; (b) the offline
   repro: extract the birth step's (q, k, v) and replay through the native
   kernel with intermediate probes (score max, exp2 input, PV
   accumulation) — the candidates are the no-max-subtraction exp2 class,
   the additive-mask inf class, and the mixed-dtype dequant scratch (the
   fmha-decode-softmax-precision law family).
2. The dtype-axis controls (section 6).
3. Instrument refinements from this bank: decxchk records ref-side
   finiteness (splits out-nan vs ref-nan cleanly — the zero-signature's
   last ambiguity); step-ordinal counters in the emitters; registry keyed
   by impl id; a pool-side monitor for the cached-continuation prefill
   (the T5b blind spot).
4. CLOSED, not open: the store chain (r276), both decode kernels'
   finite-step fidelity (dmax floors), the prefill path (this bank), the
   Triton lane (this bank), the prefill-compute hypothesis (refuted here).

## 8. Law-11 posture

Unchanged: **m8g GREEN m4g GREEN mkg RED**. No cert cut. The path to
CERT_CUT_ALLOWED runs through r278: the nat-lane fix (or the tri-lane
routing) → the mkg disc clean → the full battery on the fixed posture →
the R264_CERT_PRECONDITION gate.

## 9. Bank record

- `out/`: disc.json, disc.out, p277_join.txt, serve.log (296,752 lines,
  8 host-address occurrences redacted byte-exact pre-bank — see
  `results/REDACTION-2026-11-29-r277.md`), trace_disc.txt (46,290,320
  bytes).
- `logs/`: boot.out, launch.log, w14_restore_r277.log.
- `SHA256SUMS` over all banked artifacts.
- Gates: leak_sweep rc=0 (re-run in staged mode after the `git add -f` of
  the gitignored `*.log` files — the PR #208 standing rule),
  check_currency rc=0, validate_docs 0 errors.
- W14: restored via the clean recipe, health-200 + one real generation
  verified (w14_restore_r277.log).
