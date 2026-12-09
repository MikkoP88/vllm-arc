# R399 — the p74l CONVERGED image build GREEN (first attempt)

**Date:** 2026-12-09 (build 2026-12-09T00:48:24Z → R399_DONE 00:48:45Z)
**Image:** `vllm-arc:v0.30.0-b70-p74l` — **WORKING CANDIDATE, not a
certificate** (law 11; the WIDENED all-models precondition stands).

## What was built

`vllm-arc:v0.30.0-b70-p74l` = **p74k** + the **1-file lmcint kit
overlay** of the `50c4f0758467bf39210a939633817255dd2a9326` content
commit (PR #381, the **r398 mamba pool-view fix** — the ONLY
`vllm_gaudi` bytes that differ from the p74k content commit
`3d367f82`; the delta gate hard-proved it on the committed bytes at
ship time: exactly 1 `vllm_gaudi` file, the 8 inherited kit files
byte-unchanged). Installed kit md5
`c3d6c9973fbee61ae74b9e89e611ba81` (5180 lines, +200/-15 vs the p74k
kit `df6127f9`, 4995 lines).

The improvement-convergence law: the r394 re-leg on p74k died at the
kit's mamba whole-pool view (the HMA shared-buffer law) — **a re-leg
on p74k dies at this same view**; p74l carries the r398 fix so the
r394b re-leg can run past the third register site.

**Manifest chain** (verified in-image):
`p74l_fork_sha=50c4f0758467bf39210a939633817255dd2a9326`,
`p74l_built_by=r399`, `p74l_parent=p74k_fork_sha=3d367f824f265ccf91f0cf4cf2ba86b5b3a3da44`,
`p74l_grandparent=p74j_fork_sha=12c3fd7cc6f43d5565e4adedafab7583c038b758`,
`p74l_greatgrandparent=p74i_fork_sha=62e9c60c0ce5166ebdab8fad7b583169481490fa`.

## The needle set — derived, not asserted (the r397 law)

**103 positive forms + 6 stale forms GONE** (3 p74j-era + 3 NEW
p74k-era). The r398-class stale forms are the discriminating set for
this rung:

- `pool_view = raw.view(torch.uint8).view(num_blocks, page_bytes)` —
  the p74k-era **unconditional** legacy view (the r394 death form;
  r398 keeps the same view byte form but GATED inside the exact
  branch);
- `seen.setdefault(t.untyped_storage().data_ptr(), t)` — the bare
  `data_ptr()` dedup key (r398 replaces it with the tuple
  `(data_ptr, storage_offset, shape)`);
- `[pool_view]` — the single-view wiring.

**The derivation is proven against BOTH generations pre-ship**
(`derivation_records.txt`, the census as-run): every r398 form
**absent** from the p74k-era bytes (OLD=0 on all 48 new forms), every
stale form **present** there (the unconditional view OLD=1, the bare
dedup OLD=1, `[pool_view]` OLD=3) — the set discriminates the
generations by construction, so a p74j OR p74k tarball fails the ship
gate at `R399_PIN_KIT_OK` and the build at
`R399_STAGED_KIT_FORM_WRONG` / the in-image `P74L_KIT_FORM_OK`. All
55 r397 forms carry forward with identical counts (r398 is additive
on the r396 base).

**The tool-pair consistency gate GREEN:** the needle set is
byte-identical in all THREE places — the ship preflight, the build
preflight, and the in-image `FORMS`/`GONE_FORMS` (shlex + ast parsed,
no regex games; 103 + 6 in each, same order, same counts).

**The embedded-assert LOCAL dry-run GREEN before shipping** (the r397
lesson applied: an AST-parse proves syntax, never semantics): the
extracted assert's sections 1–4b ran locally against the REAL p74l
kit bytes (a materialized `git archive 50c4f075 -- vllm_gaudi/xpu/patches/`
tree) — BYTES + INHERITED + KIT_FORM + AST + the new R398_ORDER all
green, which also proves the occurrence-semantics (`text.count`)
agreement of every expected count and the 8 inherited kit md5s at the
p74l commit.

## The ship (as-run, all green)

`ARC_RIG=root@<rig> tools/ar/r399_ship_p74l.sh`:

- `R399_DELTA_OK` — the p74k→pin `vllm_gaudi` delta names exactly the
  kit adapter (1 file; the 8 inherited kit files byte-unchanged);
- `R399_PIN_KIT_OK` — the pinned adapter carries the CONVERGED set
  (r389 walk + r390 third class + r393 itemsize + r396
  per-attention-group + r398 mamba pool-view end-to-end — 103 forms
  at expected counts, the 6 stale forms GONE);
- `R399_SERVE_FORM_OK` — the rig's `serve_arc_b70.sh` == the r386
  build `c02fa7a2ea0b999eb6c74b3316e53ecc` + the r383 backup
  restorable @ `3039353f870d7912c489d1ee00357833` — **VERIFIED IN
  PLACE, never re-shipped** (the r388/r391 precedent);
- tarball `p74l_delta_r399.tar` md5 `65e66f1a73d3523011bc36f0dbf1ec63`
  + sidecar, cut from the COMMITTED bytes via `git archive` (content
  pin, never HEAD; the r300 law);
- the build runner `45f3d29c43480f4ad335a4983bf18d8e` — md5-verified
  rig-side in SEPARATE ssh calls (the ssh-ship-race law), identical to
  the staged local `tools/ar/r399_build_p74l.sh`.

## The build (as-run, GREEN on the FIRST attempt)

Unlike the r397 build (which took two attempts — attempt 1's in-image
assert checked the MODULE namespace for a METHOD), this build passed
on the first attempt; the r397 lesson (the local dry-run of the
extracted assert against real bytes before shipping) is the reason.
All TWELVE in-image assert markers fired on the image's OWN installed
bytes:

| Marker | Proof |
| --- | --- |
| `P74L_BYTES_OK` | the 1-file overlay installed byte-identical (md5 `c3d6c997…`) |
| `P74L_INHERITED_OK` | the 8 inherited kit md5s (the r387-proven set) |
| `P74L_KIT_FORM_OK` | 109 forms at expected counts, 6 stale GONE (the stale-image refusal) |
| `P74L_AST_OK` | the connector's 8 methods, the module-level engine builders, the walk isinstance LINE order (wrapper FIRST, MLA before Full/Sliding — the subclass trap) |
| `P74L_R398_ORDER_OK` | **NEW**: the r398 ordering chains (the padded capture before the exact gate before the region loop before the census log before the wiring; the store guard before the load guard; the tuple key before the dedup collapse; the field decls before the walk capture before the register read) |
| `P74L_PYCOMPILE_OK` | the r398 kit + the whole lmcint tree + the inherited patch files |
| `P74L_ITEMSIZE_OK` | the r393 law re-proven ON THIS IMAGE (`torch.uint8.itemsize == 1`, not callable; fp8_e4m3fn 1; bfloat16 2) |
| `P74L_REGISTRATION_OK` | the 4 qwen4 lazy paths in `ModelRegistry` |
| `P74L_ADAPTER_OK` | `qwen4_moe` in `_CONFIG_REGISTRY` |
| `P74L_IMPORT_OK` | the kit imports through the ENGINE path (src-override finder first — the resolution-order law) |
| `P74L_IDXDTYPE_OK` | the r372 resolver (unset → bfloat16/auto; fp8 → float8_e4m3fn) |
| `P74L_IMAGE_ASSERTS_OK` | the close marker |

Then `R399_P74L_BUILT 2026-12-09T00:48:43Z` → the manifest tail
verify → the installed-kit md5 verify → `R399_IMAGE_OK` →
**`R399_DONE 2026-12-09T00:48:45Z`**.

## Local gates (all green, pre-ship)

- `bash -n` both tools;
- the CR-byte scan NONE across the authored pair (the Write-tool +
  perl verify path);
- the needle census on both generations (above);
- the embedded-assert dry-run sections 1–4b (above);
- the three-way tool-pair consistency gate (above).

## Hygiene

- **No container stopped or started** (docker build only; W14
  undisturbed — `radiance-test` health **200** before the ship and
  after the build);
- the build log **born-CLEAN** (zero rig-address, credential, and
  username hits — no redaction pass owed on it); the banked
  `derivation_records.txt` carried one local scratch-path username
  occurrence from the dry-run output — the leak_sweep identity class
  — replaced with `<local-tmp>` at file-write time with the in-file
  redaction note (the r398 bank precedent); the same file's census
  section was born CRLF (captured under the Windows python) and was
  normalized to LF bytes pre-commit (130 pairs — the repo-wide
  banked-text convention) with the bank `SHA256SUMS` re-cut and the
  r342 manifest pin re-spliced; the bank law holds (every fix lands
  before the bank's first commit);
- the build-log tarball md5 `b17d8ffc468e09e6b753c743c2c9675a`
  verified on BOTH sides in SEPARATE ssh calls;
- the as-run tool pair banked byte-exact (the staged local bytes ==
  the rig-side md5s the ship verified);
- the banked `*.log` member is `git add -f`'d per the results-log
  convention;
- no GPU contact this leg (build + asserts are CPU-only; the
  standing serve vehicle untouched).

## Bank members (5 in SHA256SUMS)

`VERDICT.md` + `p74l_r399_build.log` (the as-run build log, born-clean)
+ `derivation_records.txt` (the census + dry-run + consistency as-run
outputs) + `tools/r399_ship_p74l.sh` + `tools/r399_build_p74l.sh`
(the as-run pair). The two r399 tools are first-ever tracked this PR.

## NEXT

The **r394b qwen4 re-leg on THIS image** (a separate leg): the runner
updated with the p74l pins + the LMCINSTALL gate re-pointed to the
LMCINIT binding form (`LMCache initialized for role` — the r394 leg
re-located the stale llm-scaler-era install print) + the four
re-derived census forms 11/31/11 + the `${STORES1:-NA}` guard + THE
CHURN-CELL GATE (pass 1 store → CHURN until native-GPU-prefix
eviction → pass 2 local hit 0, external full, **THE LOAD FIRES** +
byte-identity — the first actual LMC retrieval on any lane) + the NEW
mixed-source arm (local hit at depth X + a deeper external tail,
MTP-enabled retrieve the sharpest probe, `completion_tokens ==
max_tokens` the salad discriminator) + the LCM assertion + the
acceptance windows in the r383 band (the r384 determinism law) on the
champion env posture unchanged (the r370-established fp8 main-KV +
the r372-established fp8 idx + the PLE 15 GiB tier + mamba align +
the r386 graph posture) — then the dense qwen3.8 churn-cell load
proof, then the NEW gemma LMC leg (first-ever `ARC_LMC=1` boot under
the fixed kit + the gemma skin law), then the multimodal +
compile-lane rungs, P7.8 the faces battery, P7.9 cert (the WIDENED
all-models precondition), P7.10 the docs-currency final phase (the
LAST phase).
