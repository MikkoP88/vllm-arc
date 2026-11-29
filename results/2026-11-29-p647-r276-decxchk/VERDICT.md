# r276 — the mkg decode-path runtime oracle (P6.47)

**Leg**: `R276_DONE rc=0 00:57:29Z` — the r274 disc byte-exact (8 cells,
red=5 reproduced: T1/T2/T3/T4a_france/T5a 400-nan; T0/T4a_fib/T5b
CLEAN), run on the cert30 image with the r276 oracle overlay
(`engine_md5=046bb713`, triton `e33aa7b7` = the r269-fixed bytes,
built from the image's own mx_kv module; `_TRACE=True`). W14 restored
(`W14_FINAL rc=0`, health-200 at close-out). The overlay emitters:
**storec** (per store call: pool bytes AT the just-written slots vs
the raw K/V handed in) and **decxchk** (per decode call: the shipping
output vs a byte-law eager decode over the SAME pool rows, both
lanes, plus q/out finiteness monitors) — 44,040 decxchk + 45,360
storec lines banked (storec: 13,442 finite-sdiff + 31,918
`sdiff=nan`).

## 1. The decision-tree answer: OUTSIDE the per-call MX lane

The join printed `NONFINITE_LOCUS` for the RED cells (the monitors
fired — qfin=0/ofin=0 at 93-98% of calls) but the deep read of the
banked lines reverses the arm's naive reading: **the monitors flag
the VICTIM rows; the ORIGIN is upstream of the entire per-call MX
attention lane.** The three pillars:

1. **The store lane is healthy when handed healthy bytes.** sdiff
   (pool-vs-raw readback) lands at 3.95-3.98 uniformly across clean
   AND RED cells — that is the **e2m1-V live-magnitude quant floor**
   (live V values ~10-30; e2m1 carries 1 mantissa bit = up to ~25%
   relative error — the r273 static-oracle floor 0.112 was measured on
   synthetic small-magnitude fills; live magnitudes retire that
   number as the floor estimate). Address-correct stores (r274,
   58,440/58,440) are now also CONTENT-correct at runtime within the
   format's true floor.
2. **The decode lane is healthy when fed healthy inputs.** dmax
   (shipping-vs-byte-law-oracle over the same pool rows) ≤ 0.21 on
   every cell INCLUDING the RED cells' finite steps; T0's entire
   window is fully finite. The r273 static kernel proofs hold at
   runtime.
3. **The nonfinites are born in the MODEL FORWARD, upstream of
   `_store_kv`.** From 00:55:26 (T1's first step) through 00:57:17:
   **31,918 stores received already-nonfinite raw K/V (kfin=0,
   sdiff=nan)** — zero before. The RED cells' FIRST-decode Q/K/V were
   already nonfinite ⇒ **their prefills' output hidden states were
   already nan**: fib's prefill STORE was healthy (`kfin=1`,
   `sdiff=1.99`, slots 39680-39720 contiguous — last-8 `39713..39720`,
   smax 39720) yet its first-decode store 40 ms later is `kfin=0
   sdiff=nan`. The nan was born between the prefill store and the
   first decode's projection — i.e. in the **prefill compute path**
   (uninstrumented until now: decxchk covers `_decode_attention` only).

## 2. The two monitor traps (harness corrections, banked for r277)

- **The nan-comparison trap**: `if dm > dmax` with `dm=nan` is
  silently False, and Python `max(0.0, nan)` returns 0.0 — so a
  checked row whose diff went all-nan prints
  `dmax=0.000000 hworst=-1 hmed=0.000000` instead of `dmax=nan`
  (zero `dmax=nan`/`dmax=inf` strings exist — the trap consumed
  them). The verified split of the 25,354 zero-signature lines:
  **24,826 with qfin=0/oskip=0** — the row's QUERY is nonfinite (the
  RED cells' own rows; the model's hidden state, not the kernel);
  **408 with qfin=1/oskip=0** — the query was FINITE but the walked
  rows' oracle diff went nan = **nonfinite bytes read from the POOL
  during otherwise-healthy walks: the transmission-victim class,
  direct evidence for pillar 3 below**; 120 oskip>0 all-skip lines
  (vacuous — no row checked). r277 emits per-row nan counts
  explicitly.
- **Whole-tensor finiteness on shared batches**: qfin/ofin test the
  full tensor, so a nan batch partner flags every call in the step.
  The T4 burst (fib+france decoding together, `q=2 sl=[k,k-1]`
  walking to `sl=[99,98]`, 118 pool-lines per step) shows T4a_fib
  CLEAN-text with qfin0=95% — france's nan rows flag the shared
  tensor while fib's own rows stayed finite (nonzero dmax — the
  7,092 qfin0 lines with real dmax are exactly these two-row steps).
  r277 moves to per-row finiteness.

## 3. The block-623 epicenter (the transmission hub, on the record)

Block 623 is referenced by MULTIPLE live requests across the leg:

- **T0's second block** (its decode tail writes slots 39872-39935 =
  623:0-63 from 00:55:11; T0 completes ~00:55:25 CLEAN).
- **The interlock's second block** — the serve-script health
  generation (~95-token prompt; its decodes ride every cell boundary:
  sl=[99] already at T0's start 00:54:35, sl=[100..104] at each later
  boundary): `bt0=[709, 623, 131, 132]` at 00:55:26, its tokens
  64-103 LIVE at 623:0-39, and its rows are FINITE at the T1
  boundary (qfin=1, 480 lines at 00:55:25-26).
- **Fib's second block** (`bt0=[620, 623, ...]`; its decode-token
  slots land in 623 from 00:55:40 — slot 39884 = 623:12) — **handed
  to fib at 00:55:26 while the interlock still live-held it**.
- Also visible in later rows: T2's group row `[710, 623]`, T3's
  `[705, 623]` (per-group tables — six groups, each with its own
  block-id row for the same request).

The collision plays out live: fib's decode stores write 623:12+
(from 00:55:40) **over the interlock's live rows**; the next
interlock generation (T2 boundary, 00:55:48) is qfin=0 from its
first lines — its walk reads 623 rows now carrying fib's nan-coded
bytes. Timing fits: fib's first 623 writes 00:55:40 → interlock nan
onset 00:55:48.

## 4. The corrected severe-face model (end-to-end)

1. **Nan birth**: a fresh request's PREFILL COMPUTE produces nan
   from healthy inputs (fib: pre-store kfin=1 → first-decode kfin=0;
   the first nan event of the entire boot; nothing before 00:55:26).
2. **Pool transmission**: the nan hidden state ⇒ nan K/V handed to
   `_store_kv` ⇒ **NaN-code payload bytes written into the pool at
   live slots** (the e4m3 0x7F/0xFF codes the quantizer normally
   clamps away — r273d) — 31,918 such stores. The poison PERSISTS.
3. **The block-accounting hub**: the freed-vs-live-vs-cached
   disagreement over block 623 (and its class) routes poisoned pages
   into other requests' walks (the interlock's nan onset; T3's
   france-replay RED reads T0's cached prefix corrupted by fib's 623
   overwrite; T2's group row carries 623; and the 408
   finite-query/nan-walk decxchk calls are the victim census of
   exactly this routing).
4. **State-conditional face**: RED = the request's block set
   intersects poisoned/foreign-live pages; CLEAN = it does not
   (T4a_fib, T5b, and T0 which ran before any nan existed). This is
   the r274 "the RED/CLEAN discriminator is the BLOCK SET not the
   prompt" fact with its mechanism.
5. **Recovery**: the interlock is finite again by 00:57:08 (T5b
   era) — poisoned pages age out of the allocation path; T5b clean
   — the first-hit-dirty/clean-rehit law, now with the nonfinite
   mechanism.

## 5. What remains open (evidence-ordered, r277)

- **The prefill nan birth site** (the one true unknown): fib's
  prefill — fresh request, healthy K/V, healthy pool state, no
  prefix-cache read — produced a nan output. Candidates:
  (a) the prefill walk touching the pre-allocated second block's
  FOREIGN LIVE rows (the PAGE_GRANULAR law at prefill: 623 held the
  interlock's tokens; a page-granular prefill walk over the bt row
  reads them as if fib's context);
  (b) shared-workspace contamination (the narrowed r274 surface: one
  dequant-buffer set across layers; the interlock's adjacent-step
  decode state);
  (c) a prefill-kernel defect at mkg geometry.
  r277 instruments the prefill path directly: per-chunk
  out-vs-eager-oracle + input/output finiteness + cached_len + the
  step roster (which requests shared each step).
- **The block-ownership audit**: per-request live block-set
  registry × prefix-cache cross-check — the double-allocation
  detector (623-in-two-live-rows is the proven instance).
- **Join hardening**: per-row finiteness; the nan-trap fix (count
  nan rows explicitly, emit parseable `dmax=nan`); burst-cell
  window attribution (T4a_france's aggregate lives inside T4a_fib —
  `window_of` picks the first cell whose bracket contains the ts;
  the burst pair shares one bracket).

## 6. Rig posture

Boot mkg posture (k8v4, g3 skin, graph=0, ARC_MXKV_OVERLAY), skin
asserted, identity-verified health (gemma4-31b). The disc reproduced
the r274 ledger byte-exactly on the oracle-taxed boot (the overlay's
per-call D2H syncs slow decode ~2.4 tok/s — evidence the instrument
was live, not a perturbation of the verdict faces). EXIT-trap W14
restore completed (`W14_FINAL rc=0`, health-200, radiance-test Up).
Foreign containers untouched.

## 7. Bank

`out/`: disc.json/disc.out (the byte-exact ledger), p276_join.txt
(per-cell aggregates + decision lines), serve.log + trace_disc.txt
(37 MB each — the full 88k+ line trace: dec/decx/decxchk/store/
storec/pre), all under SHA256SUMS. Law-8: raw host forms scrubbed
pre-bank; leak_sweep re-run POST `git add -f` staging (rc=0).
