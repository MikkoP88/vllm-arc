# r409 — the qwen4 attn-tier transfer-path analysis (the EIGHTH defect's site located by banked evidence)

2026-12-10, P7.7 (the r394f follow-up). Analysis leg: NO rig contact, NO new
image — the evidence is the r394f/r394e banks + the kit/lmcache source. The
deliverable: the eighth defect's (retrieved-CONTENT corruption) prime site
NAMED from banked evidence, the probe design sharpened to the two remaining
live-only unknowns, and the r43xfer-path absence proven across every qwen4
bank.

## The finding

**The fork's byte-true attn-tier KV transfer path — the r43 machinery — has
NEVER ENGAGED on any qwen4 LMC leg.** Both of its unconditional announce
prints are absent from all NINE qwen4 leg banks (r388 through r394f) while
the raw-print channel is proven live in the same logs:

- `[r43kvfmt]` — the kit's detector override (`lmc_kvfmt_detector.py::
  _arc_discover`) printing when it maps the pool views to
  `NL_X_NB_BS_NH_TWO_HS`;
- `[r43xfer]` — the kit's transfer shadow (`lmc_twohs_transfer.py::
  _arc_multi_layer_kv_transfer`) printing on the first TWO_HS-branch transfer.

Evidence: `r409_marker_census_qwen4.txt` (all nine banks: r43-markers=0,
src-override-prints present — the print channel is captured), and
`r409_marker_census_control.txt` (295 banks elsewhere carry the markers —
the qwen3.8-27b dense lane as recently as 2026-12-04, where the announces
read `NB=493 BS=1600 TWO=2 HS=272` / `L=17 H=272 nslots=1600 dir=D2H` —
the machinery is proven functional on this image class and this kit).

## The dispatch chain (code reads, all paths verified against the installed-era sources)

1. The kit's adapter builds the attn engine's connector as
   `VLLMPagedMemXPUConnectorV2` (`vllm_gaudi/xpu/patches/lmcint/
   vllm_v1_adapter.py:999`) — lmcache 0.5.6's XPU-native paged connector.
2. At the first to_gpu/from_gpu, its `_initialize_pointers` runs
   `normalize_kv_and_discover_format` → `VLLM_Detector.discover` — which
   the kit overrides (wheel hook, platform.py:124).
3. The override's guard requires a CONTIGUOUS dim-5 tensor with
   `shape[3] == 2` and `shape[4] >= 128` — i.e. the 5-D view
   `(NB, BS, 1, TWO=2, HS)` that `_arc_attn_pool_view` produces for the
   INTERLEAVED pool class (raw pool dim-4 `(NB, 2, BS, kvdim)`, per-token
   K/V interleaving — the class proven byte-true on the qwen3.8-27b lane).
4. `_arc_attn_pool_view` has exactly two producing branches: the TQ branch
   (flag-gated, off on this lane) and the r43 branch (requires raw pool
   `dim() == 4 and shape[1] == 2`). **Both fall through SILENTLY for any
   other pool class** — the raw tensor is handed to stock discovery
   unviewed.
5. Whichever format stock discovery returns then rides the stock
   transfer (`_ORIG` — the torch_ops generic branches, or the native XPU
   ops under `use_native: True`) — a layout-mismatched transfer that is
   **SELF-CONSISTENT** (store and load make the same wrong addressing
   moves, so the bytes round-trip) but **kernel-incompatible** (the
   attention kernel reads the pool in the engine's true layout — the
   loaded rows carry wrong bytes).

## Why this is the prime candidate for the eighth defect

The r394f record: the pass-2 LMC-loaded record is TOTAL multilingual salad
from token 1 while every mechanical instrument is GREEN (counts, sizes,
equalities — 11 chunks x 1152, idx==attn, the seed guard quiet). A
layout-wrong transfer produces exactly that signature: the byte VOLUMES and
slot addresses are all "correct" for the (wrong) route, the round-trip is
self-consistent, and the content the kernel actually reads is garbage.
The r43 header documents this exact class from the r43 era: "the generic
else-branch ... folds every page P onto page P//2 — storing/loading
garbage while remaining self-consistent" (the N2/N4-class warm re-hit
integrity break).

The r394f candidate set CONVERGES: the "store-side gather scramble" and
the "load-side scatter misplacement" are the SAME defect when the transfer
route itself is layout-wrong — both directions move bytes through the same
mismatched addressing. The seed-content-order candidate stays second-order
(covered by the probe unchanged).

## Why the qwen4 lane differs (and why it was invisible until r394f)

- The qwen4 lane runs a DIFFERENT attention stack: FlashAttention version 2
  (boot log `flash_attn.py:1116`) + the QSA metadata builder + MTP fused
  draft decode (W13b) — not the hybrid FA-XPU class the r43 view was written
  against. The registered `kv_shape=(11, 2, 1152, 1, 256)` derives from the
  model config; the raw POOL tensor's dim/strides are the live-only fact.
- Two possible fall-through forms: (a) the raw pool is dim-5
  `(NB, 2, BS, NH, HS)` — the override's `shape[3]==2` sees NH (1 on this
  lane) and rejects, so stock discovery runs; (b) the raw pool is a
  K-plane/V-plane (non-interleaved) layout the r43 branch's `shape[1]==2`
  could accept by shape but whose permute would be NON-contiguous — the
  r396 guard would then have RAISED at register; it never raised, so if the
  pool were dim-4 the branch either matched (impossible — the markers would
  exist) or the dim-4/shape test itself failed. The dim-5 form is favored.
- Invisibility: the native phases never read the stored bytes (the r394f
  LOADVACUITY gate proves every pre-load phase recomputed natively), the
  load path's mechanical defects (r394d/e/f — six of the seven) stood in
  front of it, and NO leg ever verified store bytes against pool bytes
  (the r394f lesson verbatim).

## The probe design — r409b, the live leg (capture points recorded BEFORE the run, one per failure mode, per the 2026-12-05 + 2026-12-10 owner directives)

- **FM1 — wrong transfer route (the expected one):**
  - `R409_VIEWCLASS`: register-time dump of the RAW attn pool per layer
    (dim, shape, strides, dtype, data_ptr, is_contiguous) + which
    `_arc_attn_pool_view` branch produced the handed view. Names the
    fall-through precisely.
  - `R409_HOOK`: prove the exec-wrap hooks installed (the detector module's
    `VLLM_Detector.discover` identity + the torch_ops shadow's
    installation) — disposes the "hooks never installed" alternative
    (strongly disfavored already: the wheel-hook mechanism carries the MX
    dtype map on this same image, green since cert11).
  - `R409_DISCOVER`: the stock discovery's actual return on this pool
    (engine_kv_format + the connector's block_size / head_size /
    block_stride_elems) — the exact wrong-format mapping.
  - `R409_XFERROUTE`: per-transfer route logging (the shadow's pass-through
    count vs TWO_HS vs `_ORIG`) with byte counts, both directions.
- **FM2 — zero/partial store (the timing race):** `R409_STOREEQ` — the
  stored-object byte census at store time (zero-row fraction, per-layer
  hashes) + the pool-row re-read at the same slots.
- **FM3 — mis-placed load:** `R409_LOADEQ` — after each load, the written
  pool rows re-read and diffed against the object bytes.
- **FM4 — seed content order:** `R409_SEEDEQ` — per-layer slice hashes at
  store time vs at the load-side write.
- **FM5 — base corruption (the 2026-12-10 owner compare-test law):** the
  LMC-OFF control arm runs alongside every compare test — the native base
  proven corruption-free, so any corruption isolates to the LMC path.
- **Vehicle**: the probe kit overlay (container-layer `docker cp` before
  boot — the p74p image is NEVER modified; the overlay = the committed
  p74p kit + the env-gated `ARC_R409_VERIFY` capture block; the byte-diff
  derived and banked per the delta-overlay discipline). The image gates
  (the needle set) still run against the IMAGE bytes, untouched.

## Expected outcome and the fix shape

If FM1 fires (expected — the marker absence already convicts the route),
the fix is the qwen4 pool-class view + detector extension: teach
`_arc_attn_pool_view` to produce the byte-true 5-D view for the FA2 pool
class the qwen4 lane actually allocates (and/or extend the override's guard
to that shape), exactly the pattern that made the qwen3.8-27b lane byte-true
at r43 — then the r394g re-leg with the score-level identity contract (the
pass-2 record must carry the KNOWN ANSWER 1400).

## What this analysis does NOT yet prove

The raw pool's actual dim/strides and the stock discovery's format choice
are live-only facts — the probe's first gates capture them. The analysis
proves the byte-true path was NOT taken (the announces are unconditional
prints at the only entry to that path, and the print channel is proven
live in the same logs); it does not yet prove which wrong path ran.

NEXT: the r409b probe leg (the overlay + the runner, derived from the
r394f as-run runner) on the p74p image, then the fix + the r394g re-leg,
then the per-lane LMC matrix (the MX menu: fp8/mxfp8/mxfp4/mxk8v4), the
dense qwen3.8 churn-cell load proof (zero-ring expectation), the NEW gemma
LMC leg, the multimodal + compile-lane rungs, P7.8 the faces battery,
P7.8b the professionalization sweep, P7.9 cert (the WIDENED all-models
precondition), P7.10 the docs-currency final phase (the LAST phase).
