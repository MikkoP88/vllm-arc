# R413 VERDICT — THE p74r CONVERGED IMAGE BUILD GREEN ON THE FIRST ATTEMPT

- **Leg**: `r413` — the validation image carrying the r412 ninth-defect-fix
  kit (the improvement-convergence law: a re-leg on p74q would reproduce the
  convicted ValueError crash the r394g leg banked live). Built + banked:
  `vllm-arc:v0.30.0-b70-p74r` = p74q + the **1-FILE** lmcint kit overlay (the
  detector) of the `166e69b8` content commit (PR #398).
  `p74r_fork_sha=166e69b8f10557c14e3796fff67d6f8352dff0e8`,
  `p74r_built=2026-12-11T04:50:47Z`, `p74r_built_by=r413`, parent p74q
  (`5b724a4f`, built by r411), grandparent p74p (`c95a9744`), great-grandparent
  p74o (`6281109a`). **R413_DONE 2026-12-11T04:51:11Z** — the SEVENTH
  consecutive first-attempt rig build (r399, r401, r403, r406, r408, r411,
  r413). WORKING CANDIDATE, not a certificate (law 11, the WIDENED all-models
  precondition stands).
- **The overlay returns to the 1-FILE form** (the p74j-through-p74p
  convention; p74q was the 2-file exception): the r412 commit changed exactly
  ONE `vllm_gaudi` file — `lmc_kvfmt_detector.py` (md5 `bc109e47` ->
  `ed68d379`, 113 -> 155 lines); the adapter (md5 `1c4ae5e9`, 5,431 lines) is
  BYTE-IDENTICAL to the p74q bytes — proven by the derivation, not assumed —
  and joins the INHERITED set (7 -> **8** files). The build extracts the base
  image's installed adapter via `docker run --rm` cat and pins it at the
  r410-kit md5 BEFORE any needle reads it; the in-image 8-md5 assert re-proves
  the whole inherited set after the build.
- **As-run**: `p74r_r413_build.log` (md5 `29ab5738119338bbbee2868e893cce2b`,
  verified BOTH sides in SEPARATE ssh calls; 153 lines, born-CLEAN — zero
  rig-address hits both forms, zero CR bytes, LF-pure, NO redaction owed).
  All **19** in-image assert markers fired exactly once: `P74R_BYTES_OK`
  (1 file installed byte-identical) + `P74R_INHERITED_OK` (the 8 kit md5s) +
  `P74R_KIT_FORM_OK` (the 255-form set) + `P74R_AST_OK` + the seven ordering
  chains (`P74R_R398_ORDER_OK` .. `P74R_R410_ORDER_OK` + the NEW
  `P74R_R412_ORDER_OK`: the r410 comment before the stride read before the
  r412 ninth-defect comment before the `_nh2` flag before the `_nh1` flag
  before the disjunction gate before the metadata-only canonicalization
  before the bs resolve before the announce — the `strided=` tail before the
  `form=` tail, the `form=` LAST) + `P74R_PYCOMPILE_OK` + `P74R_ITEMSIZE_OK`
  (the r393 law re-proven on this image's torch 2.13.0+xpu) +
  `P74R_REGISTRATION_OK` (4 lazy paths) + `P74R_ADAPTER_OK` (qwen4_moe) +
  `P74R_IMPORT_OK` (the ENGINE path, src-override finder first) + the
  EXTENDED `P74R_DETECTOR_OK` (the wheel-hook install route:
  `VLLM_Detector.discover.__qualname__ == "_arc_discover"`; the `_nh1` flag +
  the metadata-only permute + the `form=` tail LIVE in the installed override
  source; BOTH GONE forms asserted — the p74p-era `t.is_contiguous()` gate AND
  the r410-era dim-1-only pair-row triple, the ninth-defect crash class) +
  `P74R_IDXDTYPE_OK` (the r372 resolver) + `P74R_IMAGE_ASSERTS_OK`.

## The needle set DERIVED NOT ASSERTED (the r397 law)

`tools/ar/r413_derive_needles.py` (banked in `as_run_tools/`, report +
emitted blocks banked) re-derived the r411 236-pin set against BOTH detector
generations and the actual `166e69b8` bytes:

- **201 adapter needles CARRIED at identical counts** — the file byte-identical
  p74q -> pin, proven (including the fall-through count law
  `needA 3 "        return t"`, the r411 COUNT class).
- **31 detector positive pins**: 12 carried r410 + **19 NEW r412 forms**, each
  proven `new == expected AND old == 0` vs BOTH prior generations (the
  vacuous-needle refusal).
- **23 GONE refusals**: 16 carried adapter (3 p74j-era + 3 p74k-era + 4
  p74l-era + 3 p74m-era + 2 p74n-era + 1 p74o-era) + 4 p74p-era detector
  carried + **3 NEW p74q-era detector forms** — the r410 pair-row triple
  `int(_s[4]) == 1 and int(_s[3]) == _hs and int(_s[1]) == 2 * _hs` (now
  replaced by the `_nh2`/`_nh1` disjunction), the convicted
  no-canonicalize header line, and the silent-copy-law tail — each proven
  present in the era it discriminates (`new == 0 AND old >= 1`).
- **Stale-image refusal arithmetic (mechanical)**: a p74q-bytes tarball fails
  19 missing + 3 stale-present; the p74p bytes fail worse (detector 31 + 4,
  adapter 32 + 0).

## The tracked generator (the r409b precedent, transcription-free)

`tools/ar/r413_make_tool_pair.py` — the pair is assembled from mechanically
EXTRACTED verbatim blocks (the r411 ship needle region + the r411 in-image
assert heredoc) plus the emitted r413 blocks and authored sections. Every
extraction asserts its exact boundary (a moved or edited marker refuses
generation); every replacement asserts the needle matches exactly once; the
census gate must equal the derivation's counts
`{'needA': 201, 'needD': 31, 'GONEA': 16, 'GONED': 7}`; the tool-pair
consistency gate re-parses BOTH generated tools' needle lines and refuses on
any byte difference (**255 needle lines byte-identical across the pair**).

### The honest first-run failures (all caught at generation time, fixed in place)

- TWO `SyntaxError`s in the generator itself: an unterminated string literal
  at the assert-heredoc boundary computation (a concatenated fragment lost
  its closing quote) and the same class in the RSV serve-pin emission line —
  caught by the first `python` invocation, never reaching the outputs.
- The `FORMS_DE` splice marker matched 2 times — the count==1 refusal caught a
  genuine ambiguity (`FORMS_DE = [` is a substring of `GONE_FORMS_DE = [`);
  the marker re-anchored to the preceding newline with the newline re-supplied
  in the splice.
- The ruff `--fix` pass (21 mechanical `%` -> `.format()` conversions +
  default-mode `open` drops) proven behavior-preserving by the byte-identical
  regeneration oracle diff (`md5sum -c` OK on the pre-fix pair).

## The local embedded-assert dry-run (before ANY rig contact)

`p74r_dryrun.out` (DRYRUN_RC=0, 12 `P74R_*_OK` markers) — the build tool's
in-image assert extracted VERBATIM, only the two path constants (SP/ST)
re-pointed at a materialized `git archive 166e69b8` tree, cut before the
torch import (the ITEMSIZE probe and later sections need the rig image's
torch 2.13.0+xpu). Sections 1-5 green locally — BYTES + INHERITED (8 md5s) +
KIT_FORM (255 forms) + AST + the R398/R400/R402/R405/R407/R410/**R412** order
chains + PYCOMPILE — the reason the rig build passed on the first attempt.

## The rig-side sequence (all gates green, as-run log banked)

- **Ship** (`tools/ar/r413_ship_p74r.sh`): `R413_DELTA_OK` (the p74q -> pin
  delta names exactly 1 `vllm_gaudi` file; the 8 inherited kit files gated
  byte-unchanged) + `R413_PIN_KIT_OK` (232 forms at expected counts + 23 GONE
  on the pinned bytes) + `R413_SERVE_FORM_OK` (the rig's serve vehicle — the
  r386 build `c02fa7a2`, never re-shipped) + the tarball
  `p74r_delta_r413.tar` (md5 `5f39edff21fbedfbea1039f1c71159a6`) cut from the
  COMMITTED bytes via `git archive` (the r300 content-pin law), md5-verified
  rig-side in SEPARATE ssh calls.
- **Build** (`tools/ar/r413_build_p74r.sh`, rig-side md5
  `77089ae0a239743226c84fa3a4a3c094`): `R413_STAGE_OK` -> the base refuses
  green (p74q on `5b724a4f`, built by r411) -> `R413_CONTEXT_OK` (1 file
  extracted at the overlay md5 + the base adapter extracted + pinned at
  `1c4ae5e9` BEFORE any needle reads it; the full needle preflight on the
  EXTRACTED bytes) -> docker build -> `R413_P74R_BUILT` -> the manifest
  quintet verify + the installed-kit md5 verify x2 -> `R413_IMAGE_OK` ->
  `R413_DONE`.

## Hygiene

NO container stopped or started (docker build only; `docker run --rm`
transients for the base refuses, all exited). W14 health-200 verified BEFORE
and AFTER the leg; `radiance-test` (W14) / `vxk-arc3-builder` /
`litellm-proxy` untouched (verified in the same pre- and post-flight
censuses). The rig never on an arc image (no boot, no GPU this increment).
NO redaction owed (the banked log carries only in-container paths; zero
rig-address hits both forms).

### THE LAW-8 CATCH AT BANK TIME (fixed in place before the commit)

The leak_sweep STAGED re-run after the `git add` caught the username literal
in the two tracked tools' hard-coded temp-path constants
(`r413_derive_needles.py` / `r413_make_tool_pair.py`, the `D =` line) plus
the banked dry-run output's two driver-path lines (the tarfile
DeprecationWarning prefix + the dry-run-script print) — the r394c/r394d/r394f
lesson class repeating. Born-fixes (the bank not yet committed): the two
constants re-derived env-based via `tempfile.gettempdir()` (resolving to the
SAME materialization dir — the emitted blocks + the regenerated pair proven
BYTE-IDENTICAL, the oracle: ship `4fca5e9b` / build `77089ae0` unchanged),
the driver's `extractall` gaining the exact-behavior `filter="tar"` (kills the
DeprecationWarning path line) + basename-only prints, the dry-run output
REGENERATED (the same 12 `P74R_*_OK` markers, DRYRUN_RC=0, zero identity
strings, CR-clean), the `as_run_tools/` copies re-synced to the fixed working
tree, the sweep re-run clean.

## NEXT (the boss-directive strengthened sequence, then the re-leg)

1. **The r414 offline round-trip transfer proof** — BEFORE any engine boot on
   p74r: the REAL kit transfer ops on the p74r image's own environment
   (store bytes out -> load bytes back -> compare against ground truth, on
   the exact r394g geometry: NB=301, BS=1152, row=512, HS=256, page stride
   6,893,568, the recovered (301, 1, 1152, 2, 256) / strides
   (6893568, 589824, 512, 256, 1) class) — the class where a tenth defect
   would hide, killed offline.
2. **The FM2/FM3 seam census** naming the exact transfer op the byte-fidelity
   probe wraps (post-fix the r43 shadow owns the transfer — NOT
   `multi_layer_kv_transfer`, which this lane never calls; the r409b lesson)
   + **the failure-mode -> capture-point map** for the r394h leg (the standing
   telemetry law) + **external research** on upstream lmcache strided-pool
   handling and the `NL_X_NB_BS_NH_TWO_HS` -> `NL_X_NB_BS_NH_CS` deprecation
   direction.
3. **The r394h re-leg** on THIS image: the churn cell (pass 1 store -> CHURN
   until native-GPU-prefix eviction -> pass 2 local hit 0, external full, THE
   LOAD FIRES) + the score-level identity contract (pass-2 vs pass-1's OWN
   content class, the known-answer secondary — the r409b greedy-divergence
   finding) + the `[r43kvfmt] strided=True form=dim1rec` + `[r43xfer]`
   presence gates + the FM2/FM3 store/load byte-fidelity probe at the shadow
   seam + the LMC-off control cell (the 2026-12-10 compare-test law) — the
   champion env posture unchanged (the r370-established fp8 main-KV + the
   r372-established fp8 idx + the PLE 15 GiB tier + mamba align + the r386
   FULL_DECODE_ONLY graphs x4 + W13B armed x2).
4. Then the per-lane LMC matrix (the MX menu: fp8/mxfp8/mxfp4/mxk8v4 — the
   r405+r407 fixes dtype-general so every lane inherits them) -> the dense
   qwen3.8 churn-cell load proof (the zero-ring expectation) -> the NEW gemma
   LMC leg (the excluded-layer register census + the gemma skin law) -> the
   multimodal + compile-lane rungs, P7.8 the faces battery, P7.8b the
   professionalization sweep, P7.9 cert (the WIDENED all-models
   precondition), P7.10 the docs-currency final phase (the LAST phase).

(r413) (2026-12-11)
