# R414 VERDICT — THE ROUND-TRIP TRANSFER PROOF GREEN (17/17 PASS, the tenth-defect hunt CLOSED at the seam)

- **Leg**: `r414_xferproof` — the end-to-end round-trip transfer proof the
  owner's deep-research directive (2026-12-10/11) requires BEFORE the
  r394h re-leg: the REAL kit transfer op exercised store -> storage ->
  load -> compare on the exact banked r394g geometry, with a value
  capture point at every phase boundary (CP0-CP5) so any corruption is
  LOCALIZED to the phase between two capture points — run as a CPU-torch
  proof in a transient `docker run --rm` container on the p74r CONVERGED
  image's own environment (`vllm-arc:v0.30.0-b70-p74r`, fork sha
  166e69b8, built by r413; torch 2.13.0+xpu, no GPU, no engine boot, no
  container stopped or started).
- **As-run**: `r414_proof.out` (md5 `04a41bba3f980547126998628835c59a`,
  42 lines, verified BOTH sides in SEPARATE ssh calls) —
  `[r414proof] tally: 17/17 PASS`, `RUN_RC=0`, `R414_XFERPROOF_OK`.
- **The tool under proof**: `tools/ar/r414_xferproof.py` (md5
  `5da303c760f2ba450766d11c5c39a856`, ruff-clean under the repo face,
  py_compile OK, LF-pure; the as-run copy byte-identical at
  `as_run_tools/r414_xferproof.py`).

## The verdict

**No tenth defect at the transfer seam.** The r43 shadow — the ONLY
TWO_HS-capable transfer route on this stack, installed through the
standing wheel hook and carrying every post-r412 store/load — is
byte-true end to end on the exact r394g geometry: the write-side ground
truth (a 2,074,558,464-byte deterministic pattern backing, md5
`d5081a9dc49ea0ee86108a77f5b9682b`), the D2H store-out gather (bundle
md5 `5eefa90ce45ce0402912ce021fafbb27`), the server-side storage
clone, the H2D load-in scatter into a FRESH backing carrying different
residue bytes, the ghost regions untouched, and the full round trip —
every sampled slot, every one of the 11 layers, K = the row's first
half / V = the second (the wheel's own flash_attn key-first law). The
load-served-content class (every mechanical instrument green, the
served record salad) does NOT live in the transfer machinery.

## The honest first-run failure (narrated, the r412 precedent)

The first run (`RUN_RC=1`, the honest-RED authoring-defect class)
crashed on ONE module-resolution defect in the proof tool itself: the
kit file is NOT a package-importable module in the installed tree —
`import vllm_gaudi.xpu.patches.lmcint.lmc_twohs_transfer` raises
`ImportError` because the kit lands through the p41b **exec_module**
pattern (the wheel hook announces
`wheel hook torch_ops <- patches.lmcint.lmc_twohs_transfer OK` and
execs the FILE, never registering the package path). The route check
itself PASSED on that run (the installed qualname was already
`_arc_multi_layer_kv_transfer`). The fix is the cleaner law: the
installed function's `__globals__` IS the live namespace the wheel hook
exec'd — reading `_TWO_HS`/`_H2D` and swapping `_ORIG` through it
operates on the LIVE seam directly (a fresh file-loaded copy would
carry a dead `_ORIG=None` and prove nothing). One edit; the re-ship;
the re-run green.

## The live census (recorded values, the telemetry law)

- The installed shadow's own globals: `_TWO_HS=11`
  (`EngineKVFormat.NL_X_NB_BS_NH_TWO_HS`), `_H2D=0`, `_ORIG =
  multi_layer_kv_transfer` (the stock torch baseline), `_TENSOR_FROM_PTR
  = _tensor_from_ptr` with signature `(ptr: int, shape: tuple[int,
  ...], dtype: torch.dtype, device: torch.device | str | None = None)`
  — exactly the 4-positional call the shadow's ptr branch makes.
- The `[r43xfer]` announce fired LIVE on the first transfer call:
  `NB=301 BS=1152 L=11 H=256 nslots=64 dir=D2H` — the caller's
  `page_buffer_size` is in TOKEN units (`NB*BS`), confirmed on the seam
  itself (the shadow derives `num_blocks = page_buffer_size // block_size`
  and the count came out 301), matching the 295 dense-lane banks whose
  announce printed NB=493 BS=1600.
- The `EngineKVFormat` member census (all 15 `NL_*` forms) — including
  `NL_X_NB_BS_NH_CS` (the v0.5.6 deprecation target class, the r412
  observation) and `NL_X_NB_BS_NH_TWO_HS` (this lane's format,
  upstream's forward packed direction per #4160).

## The proof (17 named checks, every frame in the as-run output)

1. **(1) THE ROUTE**: the shadow installs through the standing wheel
   hook (`_install_wheel_hooks()` + `torch_ops` first import) — the
   installed symbol IS `_arc_multi_layer_kv_transfer` (a kit that
   compiles but never installs is the r409b shadow=False class).
2. **CP0a/CP0b THE GROUND TRUTH**: the 11 per-layer views alias ONE
   backing at bases `L*589,824` with the engine-derived singleton axis
   at the torch-2.13 NATURAL stride `bs*row` (589,824 — the quirk that
   lets the recovery's descending sort move it; the construction
   reproduces the banked strides, never the minimal ones), and the
   sampled rows read the per-element pattern law — the algebra gate
   every later comparison rides.
3. **(2a)/(2b) THE :113 RESHAPE VIEW-NESS on BOTH register forms**: the
   stock recovery re-run returns the dim1rec form (the store-time
   periodicity, data_ptr preserved), and the shadow's
   `paged.reshape((NB, BS, 2, HS))` is a VIEW (data_ptr identity +
   strides) on BOTH the canonical r412 form and the recovered dim1rec
   form — a silent reshape copy would read/write a THIRD buffer:
   self-consistent, never the engine's bytes (the r409b conviction
   shape).
4. **CP1/CP2/CP3/CP4/CP5 THE PHASE CHAIN** (the capture-point map: a
   defect is localized to the phase between two capture points):
   D2H store-out byte-exact per slot/layer with the K/V axis order law;
   the storage clone md5-identical; the H2D scatter lands the storage
   bytes at the true rows of a fresh residue backing; the ghost rows
   outside the addressed ranges keep the residue pattern (no
   cross-request bleed); the ROUND TRIP holds — load-in rows
   byte-identical the write-side ground truth, the transfer half of
   the r394h score-level identity contract.
5. **(4a)/(4b) THE MASK CONTRACTS**: `skip_prefix_n_tokens` masks the
   head slot entries and ONLY them; slot -1 rows never move (the
   padding-slot law — the source masks `slots_kv >= 0`, proven
   behaviorally, the exact class a negative-slot fold would corrupt).
6. **(5) THE PASS-THROUGH CONTRACT**: a non-TWO_HS format hands the
   call to the stock baseline unchanged (the dense lanes' immunity;
   the module-global `_ORIG` read at call time, swapped and restored
   through the live namespace).
7. **(6) THE PTR BRANCH on its valid class**: byte-true on a
   CONTIGUOUS per-layer pool (the dense-lane class); this lane's
   interleaved pool cannot ride it (a contiguous ptr-view would fold
   the block pitch) — the connector hands the LIST of kit views, which
   CP1 proved byte-true. Both branches of the seam dispositioned.
8. **(7) THE FM WRAP SEAT**: a value-capturing wrapper lands OVER the
   installed shadow (the r394g fmwrap pattern — the seam the r394h
   FM2/FM3 probe rides) and its captures agree with CP1 — the probe's
   seat is proven, so a zero-capture on the leg means NO TRANSFER RAN
   (the r394g [fmwrap] verdict class), never a broken probe.
9. **(8) THE RECOVERY PERIODICITY**: the round trip holds through the
   dim1rec form too — the form the transfer can receive at store time
   when the register-time recovery re-runs (the adapter's flush passes
   the kit views into every store).

## The research synthesis (the directive's fourth leg, banked in the
tool docstring + upstream issues fetched in full)

The four upstream silent-corruption classes in the SAME hybrid +
fp8-KV + MTP family, and this fork's divergence at every one:

- **#4247** (silent shared-prefix salad): upstream root causes = the
  silent failed-retrieve ACK (fixed #4600), the `ndim==5` layout-gate
  bug (fixed #4253), the hybrid scheduler `max(per_group_hits)` class
  (vLLM #48425), and the MP path never consuming `save_unfull_chunk`
  (#2206/#2207). This fork: every load shortfall RAISES (the #4600
  class closed fail-loud); the format gate is the kit's own detector
  (r410/r412-proven on both register forms); the joint lookup clamps
  hits to the deepest BANKED mamba boundary (the consecutive-prefix
  assumption never made).
- **#4984** (MTP multi-step retrieve corruption: step-merging skips the
  last cacheable align-mode boundary -> a speculative scratch page
  banked as state): this fork's store banks CPU boundary seeds frozen
  at materialization — a never-materialized boundary NEVER BANKS ->
  clean recompute; the #4984 class is unreachable BY CONSTRUCTION.
- **#4160** (CacheBlend V3 on TWO_HS): the packed layout is upstream's
  forward direction; the CS deprecation is a spec-class refactor, not a
  format removal — our format choice is aligned; no action.
- **The ONE soft path the census found** (phase F, CONSUME):
  `_lmc_seed_write`'s drop branch (`mamba_lmcache_glue.py:190`): on a
  `want_idx != prev_state_idx` mismatch it WARNS and returns — the
  request is already booked B computed and would resume from an
  unwritten carry page. The r394h leg gates that warning line ABSENT
  in every load-served cell (a capture point the map adds to the leg's
  standing gate set), and the leg's other new discriminators from the
  same map: external hit rate non-zero (the false-pass law), greedy
  temperature=0, and the `completion_tokens==max_tokens` discriminator
  (the #4247 lesson: the degenerate-repetition corruption form emits no
  alien characters — the completion-cap is the cleaner tell).

## What this proof does NOT yet prove (the honest scope)

The engine-side live chain — the lane's discovery returning TWO_HS
under the real register->store->load traffic, the load FIRING, the
byte fidelity AT THE SEAM under the real connector's calling
convention (not just the tool's), and the score-level identity contract
(pass-2 vs pass-1's own content class) — is ALL the r394h re-leg on this
image. This proof is a construction proof of the device-independent
byte law, on the image class the re-leg will boot.

## Hygiene

No container stopped or started (`docker run --rm` transient CPU
containers only, all exited; the first-run crash container exited
cleanly); radiance-test (W14) health-200 before AND after the leg
(gated on `/v1/models`); vxk-arc3-builder / litellm-proxy untouched;
the rig never on an arc image this increment (no boot, no GPU); no
redaction owed (the banked output carries only in-container paths,
the site-packages tree paths, and the torch version — zero rig
addresses, zero credentials); the tool md5-verified at every ship
(the ssh-ship-race law, SEPARATE ssh calls).

## NEXT

The r394h re-leg on THIS image (the champion posture unchanged: the
r370-established fp8 main-KV + the r372-established fp8 idx + the PLE
15 GiB tier + mamba align + the r386 FULL_DECODE_ONLY graphs x4 +
W13B armed x2): the churn cell (pass 1 store -> CHURN until
native-GPU-prefix eviction -> pass 2 local hit 0, external full, THE
LOAD FIRES) + the score-level identity contract (pass-2 vs pass-1's
OWN content class, the known-answer check as secondary evidence) +
the `[r43kvfmt] strided=True form=dim1rec` + `[r43xfer]` presence
gates + the FM2/FM3 store/load byte-fidelity probe at the shadow seam
(the (7)-proven wrap seat) + the LMC-off control cell (the 2026-12-10
compare-test law) + the new capture points from this increment's map
(the `_lmc_seed_write` drop-branch warning gated ABSENT; the external
hit rate non-zero gate; the completion-cap discriminator) -> the
per-lane LMC matrix (fp8/mxfp8/mxfp4/mxk8v4 — the r405+r407 fixes
dtype-general so every lane inherits them) -> the dense qwen3.8
churn-cell load proof (the zero-ring expectation) -> the NEW gemma LMC
leg (the excluded-layer register census + the gemma skin law) -> the
multimodal + compile-lane rungs -> P7.8 the faces battery -> P7.8b the
professionalization sweep -> P7.9 cert (the WIDENED all-models
precondition) -> P7.10 the docs-currency final phase (the LAST phase).
