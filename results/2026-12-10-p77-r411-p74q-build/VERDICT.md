# r411 — the p74q CONVERGED image build (P7.7b, the r410 kit)

**VERDICT: GREEN ON THE FIRST ATTEMPT** — the sixth consecutive one-attempt
build (r399, r401, r403, r406, r408, r411).

- Image: `vllm-arc:v0.30.0-b70-p74q` = p74p + the **2-FILE** lmcint kit
  overlay of the **5b724a4fdef693300955621df4530ac93311d148** content
  commit (PR #395, the r410 eighth-defect fix — the ONLY vllm_gaudi bytes
  that differ from the p74p content commit c95a9744). The FIRST 2-file
  overlay in the p74-era chain: the adapter 5,359 -> 5,431 lines (md5
  **1c4ae5e92f6179db074c93952d89a869**) + the detector 85 -> 113 lines
  (md5 **bc109e4751473fc6eae9f2d360fd54dc**).
- Manifest: `p74q_fork_sha=5b724a4fdef693300955621df4530ac93311d148` +
  `p74q_built=2026-12-10T19:52:47Z` + `p74q_built_by=r411` + parent
  `p74p_fork_sha=c95a9744eddb61184c7d3530bd8e1e24491ee8a5` (grandparent
  p74o 6281109a, great-grandparent p74n 9e0cbbe1).
- **R411_DONE 2026-12-10T19:53:09Z.**
- **WORKING CANDIDATE, not a certificate** (law 11 — the WIDENED all-models
  precondition stands).

## Why this image (the improvement-convergence law)

The r409b probe leg on p74p PROVED the p74p bytes fall through 22/22
(`[r409view] 22 ENTRY / 0 R43 / 22 FALLTHROUGH` — the raw FA2 pool
returned unviewed at the convicted silent fall-through on every
hand-off), so a re-leg there would reproduce the convicted route
exactly. The r410 fix closed the EIGHTH defect at construction level
(tools/ar/r410_strideproof.py, 17/17 PASS on the EXACT r409b banked
geometry): the FA2-pool byte-true 5-D view + the fail-loud refusal for
unknown classes + the detector pair-row guard. This build converges the
fix into the validation image the r394g re-leg runs on.

## The needle set — DERIVED NOT ASSERTED (the r397 law)

**216 positive forms at expected counts** + **20 stale forms GONE**,
every figure mechanically computed by the derivation script (its full
output banked as derivation_records.txt):

- **169 carried adapter forms at IDENTICAL counts**, proven against the
  ACTUAL 5b724a4f bytes (carried=169 changed=0 vanished=0 — the r389
  walk + r390 third class + r393 itemsize + r396 per-attention-group +
  r398 + r400 + r402 + r405 + r407 sets).
- **31 new r410 adapter forms + 1 fall-through count law + 15 new
  r410 detector forms**, each proven new=1/old=0 vs the p74p bytes. The
  fall-through law is a COUNT form, not a GONE form: `        return t`
  old=4 / new=3 — the 4th site was the convicted fall-through.
- **16 carried GONE adapter forms** (3 p74j-era + 3 p74k-era + 4
  p74l-era + 3 p74m-era + 2 p74n-era + 1 p74o-era) + **4 NEW
  p74p-era detector forms** — every stale form PRESENT in the era it
  discriminates (proven mechanically per form).
- **The stale-image refusal arithmetic**: a p74p-bytes tarball fails
  this set with **46 missing + 1 count-drift + 4 stale-present** (the
  derive script computes the figure; it is printed, not asserted).

**THE DERIVE DEFECT CAUGHT AT GENERATION TIME**: the 4th p74p-era GONED
form was initially authored without the f-string's closing double-quote
(`TWO=2 HS={int(t.shape[4])}),` instead of the byte-true tail
`TWO=2 HS={int(t.shape[4])})",`) — a VACUOUS needle (old=0 new=0,
discriminating nothing). The derive script's mechanical stale-present
census caught it (expected 4, computed 3), and the form was fixed to the
byte-true p74p tail before any ship. This is the needle-law working as
designed: hand-authored needles are proven, never trusted.

## The tool-pair consistency + the local dry-run

- The rendered build tool's bash needle blocks are the RAW ship-tool
  lines (byte-identity by construction; the derive script verifies all
  236 lines byte-identical across both tools), and the in-image assert's
  python FORMS tuples mirror the same parsed set.
- The local embedded-assert dry-run ran the build tool's in-image
  assert VERBATIM (extracted from the heredoc, only the two path
  constants re-pointed at a materialized git archive 5b724a4f tree, cut
  before the torch import) sections 1-5 — BYTES / INHERITED / KIT_FORM
  / AST + the R398/R400/R402/R405/R407/R410 order chains / PYCOMPILE —
  all green locally BEFORE any rig contact. THE REASON the rig build
  passed on the FIRST attempt.

## The in-image assert — EIGHTEEN markers, all fired

The rig-side census (grep over the as-run build log): 18 distinct
`P74Q_*_OK` markers, each exactly once — the carried set
(BYTES/INHERITED[7 files — the detector left the inherited set into the
overlay]/KIT_FORM[236 forms]/AST + the five carried ORDER chains
/PYCOMPILE/ITEMSIZE the r393 law re-proven on this image/REGISTRATION/
ADAPTER/IMPORT the ENGINE path/IDXDTYPE the r372 resolver) + the TWO
NEW:

- **P74Q_R410_ORDER_OK** — the per-file ordering chains: the adapter
  (the r43 branch before the FA2 branch, the comment before the
  row-even guard before the view before the data_ptr proof, the
  in-branch refusal before the fail-loud tail refusal before the next
  method) + the detector (the header lane-class line before the
  function, the comment before the stride read before the triple gate
  before the bs resolve before the announce — the strided= tail lands
  LAST in the branch).
- **P74Q_DETECTOR_OK** — the DETECTOR ROUTE PROOF: the eighth-defect
  fix's detector half installs through the ENGINE-path wheel hook
  (`_install_wheel_hooks()` + the detectors.vllm import ->
  `VLLM_Detector.discover.__qualname__ == "_arc_discover"`, the
  `strided={not t.is_contiguous()}` announce live in its source, the
  p74p-era `t.is_contiguous() and int(t.shape[0])` gate GONE) — the
  exact registration route the eighth-defect fix rides, probe-proven
  CPU-only pre-build on the p74p image (a kit detector that compiles
  but never installs — the r409b `shadow=False` class — refuses HERE).

## The rig-side sequence (all gates green, the as-run log banked)

ship (`tools/ar/r411_ship_p74q.sh`): R411_DELTA_OK exactly 2 vllm_gaudi
files (the 7 inherited kit files byte-unchanged, hard-gated) +
R411_PIN_KIT_OK the 216+20 set on the pinned bytes + R411_SERVE_FORM_OK
(the rig's serve_arc_b70.sh == the r386 build c02fa7a2, VERIFIED IN
PLACE, never re-shipped) + the tarball `p74q_delta_r411.tar` md5
**a28f6d44** cut from the COMMITTED bytes via git archive (the r300
content-pin law), md5-verified rig-side in SEPARATE ssh calls (the
ssh-ship-race law). One ship-time refusal honestly recorded and fixed
in place before the ship ran: the delta-file order gate expected the
alphabetical order backwards (the sorted diff lists the detector first);
the gate now names the true sorted pair.

build (`tools/ar/r411_build_p74q.sh`, the rig-side runner md5
**4514ea1e** verified before launch): R411_STAGE_OK -> the base refusal
green (p74p on c95a9744, built by r408) -> R411_CONTEXT_OK (2 files
extracted at the overlay md5s, the full needle preflight on the
EXTRACTED bytes) -> docker build with all EIGHTEEN in-image assert
markers on the image's OWN installed bytes -> R411_P74Q_BUILT
2026-12-10T19:53:06Z -> manifest verify + installed-kit md5 verify x2 ->
R411_IMAGE_OK -> R411_DONE 2026-12-10T19:53:09Z.

## Hygiene

- NO container stopped or started (docker build only; W14 health-200
  before AND after the leg; radiance-test / vxk-arc3-builder /
  litellm-proxy untouched, verified in the same pre- and post-flight
  censuses; the rig never on an arc image — no boot this increment).
- The as-run build log born-CLEAN: **zero rig-address hits** (both
  forms scanned), **zero CR bytes**, LF-pure, 153 lines — NO redaction
  pass owed. The build log md5-verified BOTH sides in SEPARATE ssh
  calls (rig-side **f52227e3**, local copy identical).
- The derivation records born-clean (0 identity hits, 0 rig addresses,
  0 CR bytes — no scrub pass owed).
- The as-run tool pair banked byte-exact (ship md5 **05c21239**, build
  md5 **4514ea1e** — identical to the working-tree AND rig-side copies;
  the derive re-run proves the regeneration byte-stable).

## Honest scope — what this increment does NOT yet prove

The engine-side live confirmation is ALL the r394g re-leg on THIS
image: the lane's discovery returning the r410 strided class
(`[r43kvfmt] strided=True`), the r43 shadow announcing itself
(`[r43xfer]` presence), the store/load byte fidelity at the shadow seam
(the FM2/FM3 probe), and the score-level identity contract (pass-2
compared against pass-1's OWN content class with the known-answer
check as secondary evidence, per the r409b greedy-divergence finding) —
plus the LMC-off control cell per the 2026-12-10 compare-test law. The
champion posture is unchanged throughout (the r370-established fp8
main-KV + the r372-established fp8 idx; the fix touches only the
transfer view machinery).

## NEXT

The r394g re-leg on THIS image — then the per-lane LMC matrix (the MX
menu: fp8/mxfp8/mxfp4/mxk8v4), then the dense qwen3.8 churn-cell load
proof, then the NEW gemma LMC leg, then the multimodal + compile-lane
rungs, P7.8 the faces battery, P7.8b the professionalization sweep,
P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency
final phase (the LAST phase).
