# VERDICT — r403: the p74n CONVERGED image build GREEN ON THE FIRST ATTEMPT

**Date**: 2026-12-09 (R403_DONE 2026-12-09T12:04:28Z)
**Leg**: P7.7b (the qwen4 LMC lane repair, the all-models LMC directive)
**Result**: **GREEN** — `vllm-arc:v0.30.0-b70-p74n` built + verified, all
14 in-image assert markers green, all rig gates green, hygiene clean.
WORKING CANDIDATE, not a certificate (law 11 — the WIDENED all-models
precondition stands).

## The image

`vllm-arc:v0.30.0-b70-p74n` = p74m + the 1-file lmcint kit overlay of the
`9e0cbbe10dbe9c635cfd5b861c141529a06671e8` content commit (PR #385 — the
r402 per-layer seed-sizing fix, the ONLY `vllm_gaudi` bytes that differ
from the p74m content commit `9f644424`). Installed kit md5
`0365d6e4f3b0e272391fd96a94a91b25` (5,321 lines / 255,284 B, +115/−24).
Manifest: `p74n_fork_sha=9e0cbbe1` + `p74n_built_by=r403` + parent
`p74m_fork_sha=9f644424` + grandparent `p74l_fork_sha=50c4f075` +
great-grandparent `p74k_fork_sha=3d367f82`. The improvement-convergence
law: the r394c re-leg PROVED a re-leg on p74m dies at the mamba store
guard (232 guarded refusals banked) — this image carries the r402 fix,
so the r394d re-leg can reach the churn-cell gate with THE LOAD FIRES.

## Why it passed on the FIRST attempt (the r397/r399/r401 lessons applied)

The needle set was DERIVED NOT ASSERTED against the ACTUAL 9e0cbbe1
bytes: 143 positive forms (118 carried from the r401 set at IDENTICAL
counts + 25 new r402 bash forms — 23 single-line probe forms + 2
bash-literal tails standing in for the probe's python-newline
exception-wipe pair, the bash-literal newline law) + 13 stale forms GONE
(3 p74j-era + 3 p74k-era + 4 p74l-era + 3 p74m-era; the 4th p74m-era
GONE needle, the old multi-line row head, is SUBSUMED by the
`-layer_page_bytes` operand form) = 156 needles, with the stale-kit
discrimination arithmetic derived (p74m bytes fail 25 missing + 3
stale-present; p74l bytes fail 40 missing + 7 stale-present) and the
tool-pair consistency gate GREEN (the 143+13 needle lines
byte-identical across the ship tool and the build tool — the
surrounding GONE() function bodies differ BY DESIGN, the needle DATA
must never diverge). Then the local embedded-assert dry-run ran the
build tool's in-image assert — extracted VERBATIM from the heredoc,
only the two path constants re-pointed at a materialized
`git archive 9e0cbbe1` tree — sections 1-5 against the REAL committed
bytes BEFORE any rig contact: BYTES + INHERITED (the 8 kit md5s) +
KIT_FORM (156 forms) + AST + R398_ORDER + R400_ORDER + the NEW R402_ORDER
+ PYCOMPILE all green locally. **The dry-run CAUGHT a lone-comma
SyntaxError in the FORMS/GONE insert joins — a defect bash -n cannot
see, the exact class the law exists for** — fixed in the generator and
re-proven before any ship. An AST-parse proves syntax, never semantics
— the dry-run is the reason the rig build passed first-attempt (the
third consecutive one-attempt build: r399, r401, r403).

The local `overlay.md5` was regenerated in the rig's two-space
text-mode form before the run (the MSYS md5sum binary-mode catch,
re-applied from r401).

## The byte-truth figure corrections (banked with this PR)

The landed r394c/r402 records claimed "+116/−24, 5,230 → 5,322 lines" —
header-inclusive diff counts recorded before a final logger-rewrap edit,
never re-derived. Re-derived at r403 against the committed 9e0cbbe1
bytes: **+115/−24, 5,230 → 5,321 lines / 255,284 B** (numstat + wc + md5
re-run, block D of the derivation records). The prior banks are
immutable — the corrections land forward in the five tracked docs:
the two canonical narrative sites (CHANGELOG, STATUS-arc) carry the
full correction clause; the three history tables carry the corrected
figures. Post-edit sweeps: zero residual `+116/−24`/`5,322` sites
outside `results/`; validate_docs 0/0; the awk per-row cell census
uniform (MIGRATION/TESTING 3, STATUS 4).

## The rig-side sequence (all gates green, as-run log banked)

- Ship (`tools/ar/r403_ship_p74n.sh`): `R403_DELTA_OK` (p74m → pin:
  exactly 1 `vllm_gaudi` file, the kit adapter — the 8 inherited kit
  files byte-unchanged, hard-gated) + `R403_PIN_KIT_OK` (the pinned
  adapter carries the CONVERGED set: 143 forms at expected counts, the
  13 stale forms GONE) + `R403_SERVE_FORM_OK` (the rig's serve vehicle
  VERIFIED IN PLACE, the r386 build `c02fa7a2`, never re-shipped; the
  r383 backup restorable `3039353f`) + the tarball
  `p74n_delta_r403.tar` md5 `46034124141e4a1a0a9d12568a942bd8` cut
  from the COMMITTED bytes via `git archive` (the r300 content-pin law)
  + the build runner `34699b0478ccc21e0a5250c98e573175` — all md5
  verified rig-side in SEPARATE ssh calls (the ssh-ship-race law).
- Build (`tools/ar/r403_build_p74n.sh`, launched in its own ssh call,
  log `p74n_r403_build.log` md5 `452e7184` verified BOTH sides):
  `R403_STAGE_OK` → base refuses green (p74m on `9f644424`, built by
  r401) → `R403_CONTEXT_OK` (1 file extracted = the r402 kit md5; the
  143+13 preflight on the EXTRACTED bytes) → docker build with ALL 14
  in-image assert markers on the image's OWN installed bytes:
  `P74N_BYTES_OK` + `P74N_INHERITED_OK` (the 8 inherited kit md5s) +
  `P74N_KIT_FORM_OK` (156 forms at expected counts, 13 stale GONE —
  the stale-image refusal) + `P74N_AST_OK` (the connector's 8 methods,
  the module-level engine builders, the walk isinstance LINE order in
  BOTH arms: wrapper FIRST + MLA-compressed before every Full/Sliding)
  + `P74N_R398_ORDER_OK` (the carried chains) + `P74N_R400_ORDER_OK`
  + **`P74N_R402_ORDER_OK` (NEW: the get_shape law comment before the
  sum read; the canary before the r31 tolerance guard; the register
  comment before the measurement before the row derivs before the
  connector field set before the row block before the census log; the
  census before the r400 regions code)** + `P74N_PYCOMPILE_OK` +
  `P74N_ITEMSIZE_OK` (the r393 law re-proven ON THIS IMAGE) +
  `P74N_REGISTRATION_OK` + `P74N_ADAPTER_OK` + `P74N_IMPORT_OK` (the
  ENGINE path, src-override finder first — the resolution-order law) +
  `P74N_IDXDTYPE_OK` (the r372 resolver) + `P74N_IMAGE_ASSERTS_OK` →
  `R403_P74N_BUILT` 2026-12-09T12:04:26Z → manifest tail + fork_sha +
  installed-kit md5 verified → `R403_IMAGE_OK` → `R403_DONE`
  2026-12-09T12:04:28Z.

## Hygiene

NO container stopped or started (docker build only; W14 health 200
before AND after the leg). No arc container running. The build log
born-CLEAN (zero rig-address/credential/username hits — no redaction
pass owed; grep-verified on the pulled copy). The banked
`derivation_records.txt` local scratch paths scrubbed to `<local-tmp>`
at file-write time (the leak-sweep identity class, verified: zero
identity literals in the bytes) and born LF (CR-byte count 0). The
banked `*.log` member git add -f'd (the results-log convention). The
as-run tool pair banked byte-exact (md5-identical to the working-tree
copies; first-ever tracked this PR).

## Bank members

- `VERDICT.md` — this file.
- `p74n_r403_build.log` — the as-run rig-side build log (md5 verified
  both sides).
- `derivation_records.txt` — the five as-run local proof blocks (A the
  needle derivation; B the tool-pair consistency gate; C the local
  embedded-assert dry-run with the lone-comma catch; D the byte-truth
  figure re-derivation; E the correction-site census).
- `tools/r403_ship_p74n.sh` + `tools/r403_build_p74n.sh` — the as-run
  tool pair.
- `SHA256SUMS` — the bank manifest.

## NEXT

The r394d qwen4 re-leg on THIS image — a separate leg: the churn-cell
gate with **THE LOAD FIRES** (pass 1 store → CHURN until
native-GPU-prefix eviction → pass 2 local hit 0, external full — the
first actual LMC retrieval on any lane, the mamba tier now stores under
the r402 fix) + the native-vs-native identity control pair (the
CHURNIDENT lesson: an identity gate can only claim corruption against
a measured native divergence baseline) + the STOREWORKER gate read
re-pointed post-battery (the lazy-worker timing lesson) + the
acceptance battery widened on a B_ACCEPT recurrence (the small-sample
lesson) + the NEW mixed-source arm (local hit at depth X + a deeper
external tail, MTP-enabled retrieve the sharpest probe,
completion_tokens == max_tokens the salad discriminator) + the LCM
assertion + the four re-derived census forms 11/31/11 + the LMCINIT
gate + the acceptance windows in the r383 band (the r384 determinism
law) on the champion env posture unchanged (the r370-established fp8
main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba
align + the r386 graph posture), then the dense qwen3.8 churn-cell load
proof, then the NEW gemma LMC leg (first-ever ARC_LMC=1 boot under the
fixed kit + the gemma skin law), then the multimodal + compile-lane
rungs, P7.8 the faces battery, P7.9 cert (the WIDENED all-models
precondition), P7.10 the docs-currency final phase (the LAST phase).
