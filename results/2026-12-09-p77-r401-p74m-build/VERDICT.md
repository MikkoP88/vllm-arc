# VERDICT — r401: the p74m CONVERGED image build GREEN ON THE FIRST ATTEMPT

**Date**: 2026-12-09 (R401_DONE 2026-12-09T03:02:58Z)
**Leg**: P7.7b (the qwen4 LMC lane repair, the all-models LMC directive)
**Result**: **GREEN** — `vllm-arc:v0.30.0-b70-p74m` built + verified, all
13 in-image assert markers green, all rig gates green, hygiene clean.
WORKING CANDIDATE, not a certificate (law 11 — the WIDENED all-models
precondition stands).

## The image

`vllm-arc:v0.30.0-b70-p74m` = p74l + the 1-file lmcint kit overlay of the
`9f64442479d0bea3efdcfd8b4abb4f010683e9fd` content commit (PR #383 — the
r400 block-outermost stride-law fix, the ONLY `vllm_gaudi` bytes that
differ from the p74l content commit `50c4f075`). Installed kit md5
`ee107df6fba88ec104a9370f94ea395c` (5,230 lines). Manifest:
`p74m_fork_sha=9f644424` + `p74m_built_by=r401` + parent
`p74l_fork_sha=50c4f075` + grandparent `p74k_fork_sha=3d367f82` +
great-grandparent `p74j_fork_sha=12c3fd7c`. The improvement-convergence
law: the r394b re-leg PROVED a re-leg on p74l dies at the r398 page-stride
guard — this image carries the r400 fix, so the r394c re-leg can reach
past the fourth register site.

## Why it passed on the FIRST attempt (the r397/r399 lessons applied)

The needle set was DERIVED NOT ASSERTED against the ACTUAL 9f644424 bytes:
118 positive forms (102 carried from the r399 set at identical counts +
1 r398 backbone anchor from the r400 structure probe + 15 new r400 forms)
+ 10 stale forms GONE (3 p74j-era + 3 p74k-era + 4 p74l-era), with the
stale-kit discrimination PROVEN against BOTH prior generations before
shipping (p74l fails 15 missing + 4 stale; p74k fails 62 missing + 3
stale) and the tool-pair consistency gate GREEN (the needle block
byte-identical across ship preflight, build preflight, the in-image
FORMS/GONE_FORMS blocks, and the generated blocks — 118 + 10 in each).
Then the local embedded-assert dry-run ran the build tool's in-image
assert — extracted VERBATIM from the heredoc, only the two path
constants re-pointed at a materialized `git archive 9f644424` tree —
sections 1-5 against the REAL committed bytes BEFORE any rig contact:
BYTES + INHERITED (the 8 kit md5s) + KIT_FORM (128 forms) + AST +
R398_ORDER + the NEW R400_ORDER + PYCOMPILE all green locally. An
AST-parse proves syntax, never semantics — the dry-run is the reason
the rig build passed first-attempt (the same one-attempt result as
r399, against r397's two).

Needle corrections recorded this rung: the structure probe's
`the dense (B,L) page-grid law broke` GONE needle was WRONG-PREFIX
(vacuous — matched nothing in ANY generation); the byte-true vanished
r399 positive is `dense (B,L) page-grid law broke on group `. And a
python real-newline needle (`+ len(g_layers) * _g_psb\n`) cannot
transfer to a bash double-quoted `need` line (bash `\n` is the literal
2-char sequence) — the no-newline form discriminates and is what the
tools pin. The derivation script's own count line says 117 because the
backbone anchor was added after it ran (recorded in the derivation
records block A note + the tool-pair commit message).

## The rig-side sequence (all gates green, as-run log banked)

- Ship (`tools/ar/r401_ship_p74m.sh`): `R401_DELTA_OK` (p74l → pin:
  exactly 1 `vllm_gaudi` file, the kit adapter — the 8 inherited kit
  files byte-unchanged, hard-gated) + `R401_PIN_KIT_OK` (the pinned
  adapter carries the converged set: 118 forms at expected counts, the
  10 stale forms GONE) + `R401_SERVE_FORM_OK` (the rig's serve vehicle
  VERIFIED IN PLACE, the r386 build `c02fa7a2`, never re-shipped; the
  r383 backup restorable `3039353f`) + the tarball
  `p74m_delta_r401.tar` md5 `ea7370de541edcb221f076362cb9e12c` cut
  from the COMMITTED bytes via `git archive` (the r300 content-pin law)
  + the build runner `6bb0d6b4053f26f8ed4e87dddf21e474` — all md5
  verified rig-side in SEPARATE ssh calls (the ssh-ship-race law).
- Build (`tools/ar/r401_build_p74m.sh`, launched in its own ssh call,
  log `p74m_r401_build.log` md5 `fb5cfbe2` verified BOTH sides):
  `R401_STAGE_OK` → base refuses green (p74l on `50c4f075`, built by
  r399) → `R401_CONTEXT_OK` (1 file extracted = the r400 kit md5; the
  118+10 preflight on the EXTRACTED bytes) → docker build with ALL 13
  in-image assert markers on the image's OWN installed bytes:
  `P74M_BYTES_OK` + `P74M_INHERITED_OK` (the 8 inherited kit md5s) +
  `P74M_KIT_FORM_OK` (128 forms at expected counts, 10 stale GONE —
  the stale-image refusal) + `P74M_AST_OK` (the connector's 8 methods,
  the module-level engine builders, the `_arc_attn_pool_view` METHOD on
  the impl class, the walk isinstance LINE order in BOTH arms: wrapper
  FIRST + MLA-compressed before every Full/Sliding) + `P74M_R398_ORDER_OK`
  (the carried chains) + `P74M_R400_ORDER_OK` (NEW: the exact gate
  before the r400 law head; the two-pool-classes comment before the
  pool-pitch derivation before the span assert before the strided
  append; the strided branch BEFORE the else stride law; the else
  region bound BEFORE the `.view` append; the loop closes BEFORE the
  census log) + `P74M_PYCOMPILE_OK` + `P74M_ITEMSIZE_OK` (the r393 law
  re-proven ON THIS IMAGE) + `P74M_REGISTRATION_OK` + `P74M_ADAPTER_OK`
  + `P74M_IMPORT_OK` (the ENGINE path, src-override finder first — the
  resolution-order law) + `P74M_IDXDTYPE_OK` (the r372 resolver) +
  `P74M_IMAGE_ASSERTS_OK` → `R401_P74M_BUILT` 2026-12-09T03:02:56Z →
  manifest tail + fork_sha + installed-kit md5 verified →
  `R401_IMAGE_OK` → `R401_DONE` 2026-12-09T03:02:58Z.

## Hygiene

NO container stopped or started (docker build only; W14 health 200
before AND after the leg). No arc container running. The build log
born-CLEAN (zero rig-address/credential hits — no redaction pass owed).
The banked `derivation_records.txt` local scratch paths scrubbed to
`<local-tmp>` at file-write time (the leak-sweep identity class) and
born LF. The banked `*.log` member git add -f'd (the results-log
convention). The as-run tool pair banked byte-exact (md5-identical to
the committed copies; first-ever tracked this PR).

## Bank members

- `VERDICT.md` — this file.
- `p74m_r401_build.log` — the as-run rig-side build log (md5 verified
  both sides).
- `derivation_records.txt` — the four as-run local proof blocks (A the
  needle derivation; B/C the stale-kit discrimination vs p74l and p74k;
  D the local embedded-assert dry-run with the MSYS md5sum binary-mode
  environment catch).
- `r401_ship_p74m.sh` + `r401_build_p74m.sh` — the as-run tool pair.
- `SHA256SUMS` — the bank manifest.

## NEXT

The r394c qwen4 re-leg on THIS image — a separate leg: the churn-cell
gate (pass 1 store → CHURN until native-GPU-prefix eviction → pass 2
local hit 0, external full, THE LOAD FIRES + byte-identity — the first
actual LMC retrieval on any lane) + the NEW mixed-source arm (local hit
at depth X + a deeper external tail, MTP-enabled retrieve the sharpest
probe, completion_tokens == max_tokens the salad discriminator) + the
LCM assertion + the four re-derived census forms 11/31/11 + the
LMCINIT gate + the STORES1 guard + the acceptance windows in the r383
band (the r384 determinism law) on the champion env posture unchanged
(the r370-established fp8 main-KV + the r372-established fp8 idx + the
PLE 15 GiB tier + mamba align + the r386 graph posture), then the
dense qwen3.8 churn-cell load proof, then the NEW gemma LMC leg
(first-ever ARC_LMC=1 boot under the fixed kit + the gemma skin law),
then the multimodal + compile-lane rungs, P7.8 the faces battery,
P7.9 cert (the WIDENED all-models precondition), P7.10 the
docs-currency final phase (the LAST phase).
