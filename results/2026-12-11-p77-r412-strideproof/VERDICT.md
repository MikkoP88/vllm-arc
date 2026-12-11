# R412 VERDICT — THE NINTH-DEFECT FIX CONSTRUCTION-PROVEN GREEN (25/25 PASS)

- **Leg**: `r412_strideproof` — the construction proof of the ninth-defect
  fix (the r394g-located register-time stock-recovery re-sort), run as a
  CPU-torch proof in a transient `docker run --rm` container on the p74q
  CONVERGED image's own environment (`vllm-arc:v0.30.0-b70-p74q`,
  fork sha 5b724a4f, built by r411; torch 2.13.0+xpu, no GPU, no engine
  boot, no container stopped or started).
- **As-run**: `r412proof_p74q.out` (md5 `8a05319b77bcd7925661e31ee98bfa92`,
  verified BOTH sides in SEPARATE ssh calls) —
  `[r412proof] tally: 0 FAIL / 25 PASS of 25`, `RUN_RC=0`.
- **The fixed bytes under proof**: `lmc_kvfmt_detector.py` 113 -> 155 lines
  (md5 `ed68d3793e481417bd5cfd8977b88169`, the ONLY modified tracked file
  in the increment; the 89-line diff banked end-to-end-read at
  `kit_r412.diff`) vs the image's own installed r410 bytes (md5
  `bc109e4751473fc6eae9f2d360fd54dc`, md5-gated by the tool itself).

## The honest derivation (the first run failed; the proof's own gates
caught it)

The first run (`RUN_RC=1`, 26 lines, narrated — not banked: the second
run overwrote the rig-side output path) failed on TWO module-resolution
defects in the proof tool itself, both resolved from the installed bytes,
never guessed:

1. `EngineType` lives in `lmcache/utils.py:685` (an `Enum`), imported by
   `detection.py:13` as `from lmcache.utils import EngineType` — NOT in
   `lmcache.lmcache_native` (the tool's first crash:
   `AttributeError: module 'lmcache.lmcache_native' has no attribute
   'EngineType'`). `EngineKVFormat` — the kit's own import — IS in
   `lmcache_native`; the two names live in different modules.
2. The kit's `_install` hooks the module carrying the `VLLM_Detector`
   CLASS — `lmcache/v1/gpu_connector/kv_format/detectors/vllm.py:49`
   (`vars(mod.VLLM_Detector)`) — the exact target the live wheel hook
   patches (the r411 DETECTOR_OK assert); `detection.py` does NOT carry
   the class (the first run's honest FAIL line:
   `hasattr(det_core, "VLLM_Detector")` false).

The fixes: import `lmcache.utils` + `detectors.vllm`, install both kits
over the REAL class module, save/restore the stock discover around the
old-kit crash replay (the new kit installs over the TRUE original, never
over the old kit's shadow), and the phase-6 idempotence check tightened
to re-run the recovery ON the recovered form (the identity
`detect_format`'s own internal re-recovery relies on). All six edits
landed before the re-ship; the re-run green.

## The proof (8 phases, 25 checks, every frame in the as-run output)

1. **The stock recovery replay** (the REAL
   `attempt_permute_to_contiguous_view`, imported from the installed
   lmcache, never reimplemented): the kit's r410 5-D views
   `(301, 1152, 1, 2, 256)` ARE re-sorted NH dim-2 -> dim-1 to
   `(301, 1, 1152, 2, 256)` strides `(6893568, 589824, 512, 256, 1)` —
   the ninth defect's geometry reproduced from the live bytes,
   metadata-only (data_ptr preserved, dim-0-padded accept, never
   `.contiguous()`).
2. **The old-detector crash replay**: the image's OWN installed r410
   detector rejects the recovered form (the convicted arithmetic
   `589,824 != 512`), falls to stock discovery, and the REAL
   `detect_format` on the recovered set raises the live
   `ValueError('unsupported kv_caches structure for EngineType.VLLM')`
   (detection.py:68) — the exact r394g banked crash chain, reproduced at
   construction level.
3. **The fix's acceptance**: with the r412 bytes mounted (md5-gated),
   the REAL `detect_format` returns
   `EngineKVFormat.NL_X_NB_BS_NH_TWO_HS` + the canonical
   `(301, 1152, 1, 2, 256)` set — data_ptr preserved (the metadata-only
   `permute(0, 2, 1, 3, 4)`), semantic strides pinned (s0/s1/s3/s4; s2
   free per the torch-2.13 size-1 quirk law), the announce carrying
   `strided=True` + `form=dim1rec` — the r394h re-leg's presence-gate
   strings.
4. **The size derivation**: the stock `get_num_blocks`/`get_block_size`
   on the canonical set read 301/1152; the counterfactual on the
   UN-canonicalized recovered form reads block_size 1 — the exact
   misaddressing the canonicalization prevents (printed arithmetic).
5. **Byte equivalence**: the canonical set and the pre-recovery kit views
   address the SAME bytes — full-vectorized identity over 176M elements
   + 64-slot exact-row identity; the canonical squeeze reshape is a
   view (the shadow's own geometry).
6. **The store-time periodicity**: the recovery is idempotent ON the
   recovered form (the already-descending stride order makes the sort
   the identity — the cycle the store-time re-run rides), and the fixed
   discover accepts the re-recovered form every time.
7. **The dense/TQ regressions**: the contiguous dim-2 class (the dense
   r43 lane's form) accepted BYTE-UNCHANGED, no permute (`form=dim2`);
   the contiguous dim-1 class accepted + canonicalized view-preserved
   (`form=dim1rec`, `strided=False`) — the r410 paths hold.
8. **The census**: the sites the r410 seam survey missed, recorded —
   `gpu_connectors.py:137/:145` (the register-time recovery),
   `detection.py:47/:68` (the raise), `contiguity.py:43/:110` (the
   recovery's own law).

**An honest upstream observation (no action this increment)**: the proof
surfaced a stock lmcache v0.5.6 deprecation warning —
`NL_X_NB_BS_NH_TWO_HS_Spec.__init__ is deprecated: NL_X_NB_BS_NH_TWO_HS
is superseded by NL_X_NB_BS_NH_CS` (utils.py:764). The format functions
(the dense lane has run it since r43); the notice is upstream's own
forward direction (the raw 4-D content-size layout), a future-lane
consideration recorded here, not a defect.

## What this proof does NOT yet prove (the honest scope)

The engine-side live confirmation — the lane's discovery returning
TWO_HS under the real register->store->load chain, the shadow announcing
`[r43xfer]`, the store/load byte fidelity at the seam, the load firing,
and the score-level identity contract — is ALL the r394h re-leg on the
p74r image carrying this fix. This proof is a construction proof of a
device-independent view, on the image class the re-leg will boot.

## Hygiene

No container stopped or started (`docker run --rm` transient CPU
containers only, all exited); radiance-test (W14) / vxk-arc3-builder /
litellm-proxy untouched; the rig never on an arc image this increment
(no boot, no GPU); no redaction owed (the banked output carries only
in-container paths, the site-packages tree paths, and the torch version
— zero rig addresses, zero credentials); the tool pair md5-verified at
every ship (the ssh-ship-race law, SEPARATE ssh calls).

## NEXT

The p74r CONVERGED image build (the needle set derived per the r397 law
against the actual committed bytes + the local embedded-assert dry-run)
-> the r394h re-leg on it (the churn cell + THE LOAD with the
score-level identity contract + the `[strided=True form=...]` +
`[r43xfer]` presence gates + the FM2/FM3 seam fidelity + the LMC-off
control cell) -> the per-lane LMC matrix per the all-MX-and-FP8 directive
(fp8/mxfp8/mxfp4/mxk8v4) -> the dense qwen3.8 churn-cell load proof ->
the NEW gemma LMC leg -> the multimodal + compile-lane rungs -> P7.8 the
faces battery -> P7.8b the professionalization sweep -> P7.9 cert (the
WIDENED all-models precondition) -> P7.10 the docs-currency final phase
(the LAST phase).
