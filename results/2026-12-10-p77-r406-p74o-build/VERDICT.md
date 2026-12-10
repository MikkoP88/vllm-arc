# VERDICT — r406: the p74o CONVERGED image build GREEN ON THE FIRST ATTEMPT

**Date**: 2026-12-10 (R406_DONE 2026-12-10T08:04:14Z)
**Leg**: P7.7b (the qwen4 LMC lane repair, the all-MX-and-fp8 LMC
directive)
**Result**: **GREEN** — `vllm-arc:v0.30.0-b70-p74o` built + verified,
all FIFTEEN in-image assert markers green, all rig gates green,
hygiene clean. WORKING CANDIDATE, not a certificate (law 11 — the
WIDENED all-models precondition stands).

## The image

`vllm-arc:v0.30.0-b70-p74o` = p74n + the 1-file lmcint kit overlay of
the `6281109abd73a764179be7429bb4136c20d39298` content commit (PR
#388 — the r405 load-path byte-view fix, the ONLY `vllm_gaudi` bytes
that differ from the p74n content commit `9e0cbbe1`). Installed kit
md5 `ecddffc99a178f4b9c4484169279e90a` (5,335 lines, +19/−5).
Manifest: `p74o_fork_sha=6281109a` + `p74o_built_by=r406` + parent
`p74n_fork_sha=9e0cbbe1` + grandparent `p74m_fork_sha=9f644424` +
great-grandparent `p74l_fork_sha=50c4f075`. The improvement-convergence
law: the r394d leg PROVED a re-leg on p74n dies at the idx-tier pool
write (the banked `index_copy_xpu` traceback is the proof) — this
image carries the r405 fix, so the r394e re-leg can reach THE LOAD
FIRES.

## Why it passed on the FIRST attempt (the fourth consecutive: r399,
r401, r403, r406)

The needle set was DERIVED NOT ASSERTED against the actual `6281109a`
bytes: 152 positive forms (143 carried from the r403 set at IDENTICAL
counts — the r406 derivation proved carried=143 changed=0 vanished=0 —
+ 9 new r405 forms) + 15 stale forms GONE (3 p74j-era + 3 p74k-era + 4
p74l-era + 3 p74m-era + **2 p74n-era — the dtype-viewed rows chain
tail + the dtype-typed pool write, the exact r394d death lines**),
with the stale-image refusal arithmetic derived (p74n bytes fail 9
missing + 2 stale-present; p74m bytes fail 34 missing + 5
stale-present) and the tool-pair consistency gate GREEN (the 152+15
needle lines byte-identical across the ship + build tools). Then the
local embedded-assert dry-run ran the build tool's in-image assert —
extracted VERBATIM from the heredoc, only the two path constants
re-pointed at a materialized `git archive 6281109a` tree — sections
1-5 against the REAL committed bytes BEFORE any rig contact: BYTES +
INHERITED (the 8 kit md5s) + KIT_FORM (167 forms) + AST + R398_ORDER +
R400_ORDER + R402_ORDER + **the NEW R405_ORDER** + PYCOMPILE all green
locally. The dry-run is the reason the rig build passed first-attempt.

## The rig-side sequence (all gates green, as-run log banked)

- Ship (`tools/ar/r406_ship_p74o.sh`): `R406_DELTA_OK` (p74n → pin:
  exactly 1 `vllm_gaudi` file, the kit adapter — the 8 inherited kit
  files byte-unchanged, hard-gated) + `R406_PIN_KIT_OK` (the pinned
  adapter carries the CONVERGED set: 152 forms at expected counts, the
  15 stale forms GONE) + `R406_SERVE_FORM_OK` (the rig's serve vehicle
  VERIFIED IN PLACE, the r386 build `c02fa7a2`, never re-shipped) +
  the tarball `p74o_delta_r406.tar` md5 `72526196dd82277fa89f8b6947cbc2a0`
  cut from the COMMITTED bytes via `git archive` (the r300 content-pin
  law) — md5-verified rig-side in SEPARATE ssh calls (the ssh-ship-race
  law).
- Build (`tools/ar/r406_build_p74o.sh`, launched in its own ssh call,
  log `p74o_r406_build.log` md5 `01e2b48f` verified BOTH sides):
  `R406_STAGE_OK` → base refuses green (p74n on `9e0cbbe1`, built by
  r403) → `R406_CONTEXT_OK` (1 file extracted = the r405 kit md5; the
  152+15 preflight on the EXTRACTED bytes) → docker build with all
  FIFTEEN in-image assert markers on the image's OWN installed bytes:
  `P74O_BYTES_OK` + `P74O_INHERITED_OK` + `P74O_KIT_FORM_OK` (167
  forms, 15 stale GONE) + `P74O_AST_OK` + `P74O_R398_ORDER_OK` +
  `P74O_R400_ORDER_OK` + `P74O_R402_ORDER_OK` + **`P74O_R405_ORDER_OK`
  (NEW: the sixth-defect comment before the byte rows deriv before
  the byte-view write)** + `P74O_PYCOMPILE_OK` + `P74O_ITEMSIZE_OK`
  (the r393 law re-proven on this image) + `P74O_REGISTRATION_OK` +
  `P74O_ADAPTER_OK` + `P74O_IMPORT_OK` (the ENGINE path, src-override
  finder first) + `P74O_IDXDTYPE_OK` (the r372 resolver) +
  `P74O_IMAGE_ASSERTS_OK` → `R406_P74O_BUILT` 2026-12-10T08:04:11Z →
  manifest tail + fork_sha + installed-kit md5 verified →
  `R406_IMAGE_OK` → `R406_DONE` 2026-12-10T08:04:14Z.

## Hygiene

NO container stopped or started (docker build only; W14 health 200
before AND after the leg). No arc container running. The build log
born-CLEAN (zero rig-address/credential/username hits — no redaction
pass owed) and LF-pure. The banked `derivation_records.txt` local
scratch paths scrubbed to `<local-tmp>` at file-write time (verified:
zero identity literals in the bytes). The banked `*.log` member
`git add -f`'d (the results-log convention). The as-run tool pair
banked byte-exact (md5-identical to the working-tree copies;
first-ever tracked this PR).

## Bank members

- `VERDICT.md` — this file.
- `p74o_r406_build.log` — the as-run rig-side build log (md5 verified
  both sides).
- `derivation_records.txt` — the four as-run local proof blocks (A the
  needle derivation; B the tool-pair consistency gate; C the local
  embedded-assert dry-run; D the kit byte figures).
- `tools/r406_ship_p74o.sh` + `tools/r406_build_p74o.sh` — the as-run
  tool pair.
- `SHA256SUMS` — the bank manifest.

## NEXT

The r394e qwen4 re-leg on THIS image — the churn-cell gate with
**THE LOAD FIRES** (the first actual LMC retrieval on any lane; the
load path's write now byte-view-routed for every dtype) + the
score-level identity contract (the native record carries the KNOWN
ANSWER 1400; the byte comparison banked per the twice-confirmed
not-bit-exact law) + the STOREWORKER gate read post-churn + the
mixed-source arm (the #4247 class probed; the score-level salad
discriminator) + the LCM assertion + the four re-derived census forms
11/31/11 + the LMCINIT gate + the align-mode assert on the champion
env posture unchanged (the r370-established fp8 main-KV + the
r372-established fp8 idx + the PLE 15 GiB tier + mamba align + the
r386 graph posture), then the per-lane LMC matrix (the MX menu — the
r405 fix dtype-general so every lane inherits it), then the dense
qwen3.8 churn-cell load proof (the zero-ring expectation), then the
NEW gemma LMC leg (the excluded-layer register census + the gemma
skin law), then the multimodal + compile-lane rungs, P7.8 the faces
battery, P7.9 cert (the WIDENED all-models precondition), P7.10 the
docs-currency final phase (the LAST phase).
