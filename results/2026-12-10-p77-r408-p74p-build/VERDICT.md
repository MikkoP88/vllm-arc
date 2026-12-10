# r408 — the p74p CONVERGED image build (P7.7b, the r407 kit)

**VERDICT: GREEN ON THE FIRST ATTEMPT** — the fifth consecutive one-attempt
build (r399, r401, r403, r406, r408).

- Image: `vllm-arc:v0.30.0-b70-p74p` = p74o + the 1-file lmcint kit overlay
  of the **c95a9744eddb61184c7d3530bd8e1e24491ee8a5** content commit (PR
  #390, the r407 load-side seed-expectation fix — the ONLY vllm_gaudi bytes
  that differ from the p74o content commit 6281109a; installed kit md5
  **7454b6392fc3825c4317a7a6e44d6d2b**, 5,359 lines).
- Manifest: `p74p_fork_sha=c95a9744eddb61184c7d3530bd8e1e24491ee8a5` +
  `p74p_built=2026-12-10T15:13:50Z` + `p74p_built_by=r408` + parent
  `p74o_fork_sha=6281109abd73a764179be7429bb4136c20d39298` (grandparent
  p74n 9e0cbbe1, great-grandparent p74m 9f644424).
- **R408_DONE 2026-12-10T15:14:11Z.**
- **WORKING CANDIDATE, not a certificate** (law 11 — the WIDENED all-models
  precondition stands).

## Why this image (the improvement-convergence law)

The r394e leg PROVED a re-leg on p74o dies at the load-side seed guard one
second after the first load event any lane ever fired: `Mamba seed size
17399808 != expected 17776640` (the banked traceback is the proof — results/
2026-12-10-p77-r394e-lmc-releg/). The r407 fix closed the SEVENTH
first-execution defect (the chain: r388 → r392 → r394 → r394b → r394c →
r394d → r394e, each one site deeper; six fixed, r407 the seventh). This
build converges the fix into the validation image.

## The needle set — DERIVED NOT ASSERTED (the r397 law)

- **169 positive forms** = 152 carried from the r406 set at IDENTICAL
  counts (carried=152 changed=0 vanished=0) + **17 new r407 forms**, each
  proven new=1/old=0 against the 6281109a (p74o) bytes at generation time.
- **16 stale forms GONE** = the 15 prior + the 16th
  `self._mamba_page_size_bytes * len(self._mamba_layer_names)` (the p74o
  one-line legacy load-side product, the r394e seed-guard death form).
- Stale-image refusal arithmetic, proven at generation time: the p74o
  bytes fail **17 missing + 1 stale-present**; the p74n bytes fail
  **26 missing + 3 stale-present**; the c95a9744 bytes pass 0/0.
- Kit numstat p74o → c95a9744: **+25/-1** (verified).
- Tool-pair consistency gate GREEN: the 169 need + 16 GONE lines
  byte-identical across ship + build tools (shlex-parsed).
- **The local embedded-assert dry-run** ran the build tool's in-image
  assert VERBATIM (extracted from the heredoc, only the two path constants
  re-pointed at a materialized git archive c95a9744 tree, cut before the
  torch import) — sections 1–5 all green locally BEFORE any rig contact:
  P74P_BYTES_OK + P74P_INHERITED_OK (the 8 kit md5s) + P74P_KIT_FORM_OK
  (185 forms) + P74P_AST_OK + the R398/R400/R402/R405/R407 ORDER chains +
  P74P_PYCOMPILE_OK — **THE REASON the rig build passed on the first
  attempt**.
- The generator carried the r408 honesty pass: every era pointer repaired
  to the actual base/parent eras of this rung (the p74o content commit in
  the overlay comment, the six-era GONE census, the r408 ship-step label,
  the manifest `p74p_built_by=r408`), all caught in the end-to-end diff
  read (the r389/r390 law) before any ship.

## The rig-side sequence (as-run log banked: p74p_r408_build_asrun.log,
md5 110a2938a773dfd6bd5ee03625be2c48, verified BOTH sides in SEPARATE ssh
calls)

1. **Ship** (`ARC_RIG=… tools/ar/r408_ship_p74p.sh`): R408_DELTA_OK
   (p74o → pin: exactly 1 vllm_gaudi file, the 8 inherited kit files
   hard-gated byte-unchanged) + R408_PIN_KIT_OK (169 forms at expected
   counts, the 16 stale forms GONE) + R408_SERVE_FORM_OK (the rig's serve
   vehicle VERIFIED IN PLACE, the r386 build c02fa7a2, never re-shipped) +
   the tarball `p74p_delta_r408.tar` md5 e9803729f213139760041b7e8fb22d4e
   cut from the COMMITTED bytes via git archive (the r300 content-pin
   law), md5-verified rig-side in SEPARATE ssh calls (the ssh-ship-race
   law) + R408_BUILD_MD5 31bfcaf743c9f6f00aef1cc9e3f0698d.
2. **Build** (separate ssh call, nohup setsid): R408_STAGE_OK → base
   refuses green (p74o on 6281109a, built by r406) → R408_CONTEXT_OK (1
   file extracted = the r407 kit md5 7454b639…; the 169+16 preflight on
   the EXTRACTED bytes) → docker build with all SIXTEEN in-image assert
   markers on the image's OWN installed bytes —
   P74P_BYTES/INHERITED/KIT_FORM (185 forms = 169 positive + 16 stale
   GONE)/AST/R398_ORDER/R400_ORDER/R402_ORDER/R405_ORDER/**R407_ORDER**
   (NEW: the assignment head before the seventh-defect comment before the
   nested getattr before the sum read; the fixed expectation lands BEFORE
   the guard pair that consumes it)/PYCOMPILE/ITEMSIZE (the r393 law
   re-proven on this image)/REGISTRATION/ADAPTER/IMPORT (the ENGINE path,
   src-override finder first)/IDXDTYPE (the r372 resolver)/IMAGE_ASSERTS
   → R408_P74P_BUILT 2026-12-10T15:14:09Z → manifest tail + fork_sha +
   installed-kit md5 verified → R408_IMAGE_OK → R408_DONE.
   The six grep "fail" hits in the log are all benign: 4 = the manifest
   narrative echo ("fail-loud guard" prose), 2 = the known import-smoke
   warnings (Triton disabled in-image — same as every prior build).

## Hygiene

- NO container stopped or started (docker build only; W14 health 200
  verified BEFORE and AFTER the leg; the rig left on the incumbent
  radiance-test; no foreign container touched).
- The build log born-CLEAN: zero rig-address/credential/username hits
  (both address forms enumerated at scan time — 0/0), zero CR bytes,
  LF-pure — NO redaction pass owed.
- The banked derivation records identity-scrubbed to `<local-tmp>` at
  file-write time (zero identity literals in the bytes, verified) and
  LF-normalized (19 CRLF pairs from the Windows stdout redirect → 0).
- The as-run tool pair banked byte-exact (md5-identical to the working-
  tree copies AND the rig-side copies: ship 4304b66e, build 31bfcaf7).

## NEXT

The **r394f qwen4 re-leg on THIS image** — the churn-cell gate (pass 1
store → CHURN until native-GPU-prefix eviction → pass 2 local hit 0,
external full, **THE LOAD FIRES**) + the score-level identity contract
(the pass-2 record CARRIES the KNOWN ANSWER 1400; the r394e pass-1 native
record already carries it) + the STOREWORKER gate read post-churn + the
mixed-source arm + the LCM assertion + the four re-derived census forms
11/31/11 + the LMCINIT gate + the align-mode assert, on the champion env
posture unchanged (the r370-established fp8 main-KV + the r372-established
fp8 idx + the PLE 15 GiB tier + mamba align + the r386 graph posture).
Then the per-lane LMC matrix (the MX menu: fp8/mxfp8/mxfp4/mxk8v4 — the
r405+r407 fixes dtype-general so every lane inherits them), then the
dense qwen3.8 churn-cell load proof (the zero-ring expectation), then the
NEW gemma LMC leg (the excluded-layer register census + the gemma skin
law), then the multimodal + compile-lane rungs, P7.8 the faces battery,
P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency
final phase (the LAST phase).
