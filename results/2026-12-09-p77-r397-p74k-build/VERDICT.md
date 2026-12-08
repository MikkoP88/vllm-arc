# VERDICT — r397: the p74k CONVERGED image build GREEN (P7.7c)

**Leg**: P7.7c r397 — the CONVERGED image build (the
improvement-convergence law: the validation legs must run on an image
carrying ALL the landed fixes, never an older-cert image).
**Date**: 2026-12-09 (rig UTC 2026-12-08 22:37:22Z DONE).
**Class**: the rig build leg — docker build only, NO container stopped
or started, W14 untouched throughout (health 200 before and after),
the serve vehicle UNCHANGED.

## 1. What this image is

`vllm-arc:v0.30.0-b70-p74k` = **p74j + the 1-file lmcint kit overlay of
the 3d367f82 content commit** (PR #379, the r396 gemma two-head-size
fix + the r393 itemsize fix — the ONLY vllm_gaudi bytes that differ
from the p74j content commit 12c3fd7c). Kit adapter md5 on the image:
`df6127f9fc6c9fea6673ed98b0cdbf9c` (4995 lines, +724/-64 vs the p74j
kit). Manifest: `p74k_fork_sha=3d367f82`, `p74k_built_by=r397`,
`p74k_parent=p74j_fork_sha=12c3fd7c`, grandparent p74i `62e9c60c`,
great-grandparent p74g `7c6bdf08`.

Why p74k and not a re-leg on p74j: p74j carries r389+r390 ONLY. The
r393 itemsize fix (the r392 cell-A death — torch.dtype objects carry
no element_size on torch 2.13.0+xpu; the first fp8-KV register) and
the r396 per-attention-group fix (the gemma headline) both landed
after it. A re-leg on p74j would die at the same register defect the
r392 leg already located.

## 2. The ship (tools/ar/r397_ship_p74k.sh, as-run, twice)

- **The 1-file delta law proven on the committed bytes**: the
  vllm_gaudi delta p74j `12c3fd7c` -> pin `3d367f82` names EXACTLY
  the kit adapter; the 8 inherited kit files gated byte-unchanged.
- **The 58-form needle set** verified on the pinned bytes: the r389
  walk anchors + the r390 third-cache-class anchors (inherited), the
  r393 itemsize anchors, and the 38 r396 per-attention-group anchors
  (engines/register/store/flush/load/instrument/guards) — each at its
  expected count (1/1/1... with 2 for the per-arm census append and
  the primary layer-names law, 4 for the two call-site forms).
- **The stale-kit discrimination** (the r363b law, byte-form keys):
  the 3 p74j-era forms PROVEN GONE — the one-line load-event
  instrument (`...idx=%d tokens",` — now split + extended to
  `extras=`), the dtype `element_size()` calls (the r392 death class
  and its r393 latent twin). The 2 TENSOR `element_size()` calls stay
  BY DESIGN (r393: tensors carry the method; the defect was the
  dtype-object call).
- **The needle-set derivation proven against BOTH kit generations**
  pre-ship: every needle's count verified on the current bytes AND on
  the p74j bytes (58/58 — the set discriminates the generations by
  construction, not by assertion).
- **The serve-build law**: the rig's `serve_arc_b70.sh` VERIFIED IN
  PLACE (the r386 build `c02fa7a2`, the r383 backup restorable) —
  never re-shipped; ARC_LMC is the base script's own knob.
- Tarball md5 `ce8607e30ba0c4ff5e83b0b89d51bf68` + sidecar + the
  build runner md5-verified in SEPARATE ssh calls (the ssh-ship-race
  law).

## 3. The honest two-run build

- **Attempt 1 RED** — the in-image assert died at its OWN namespace
  defect: `assert "_arc_attn_pool_view" in funcs` checked the MODULE
  namespace, but `_arc_attn_pool_view` is a METHOD of
  `LMCacheConnectorV1Impl` (kit :2540). The first THREE sections were
  already GREEN (P74K_BYTES_OK / P74K_INHERITED_OK / P74K_KIT_FORM_OK
  — the overlay byte-identity + the 58 forms + the 3 stale forms
  GONE, all proven on the INSTALLED bytes), so the kit was never in
  question; the defect was in the generated gate. The captured
  excerpt is banked at `attempt1_red/` (the full attempt-1 log was
  clobbered by the attempt-2 standard relaunch redirect — the r391
  launch form; the multi-attempt story is told here, the FINAL log is
  banked, per the r391 precedent).
- **Located + fixed + proven BEFORE the relaunch** (the
  locate-then-fix law): the AST census re-pointed at the impl class
  body, the import-smoke `hasattr` re-pointed at
  `kit.LMCacheConnectorV1Impl`; then the extracted assert's sections
  1-5 were DRY-RUN locally against the real kit bytes (SP re-pointed
  at the repo, ST at a fresh overlay.md5) — GREEN. The local dry-run
  is the gate class this defect always deserved: an AST-parse of the
  embedded assert proves SYNTAX, never NAMESPACE.
- **Attempt 2 GREEN** — the corrected build runner
  (md5 `72c8021ab499a8a1f3065ab585391b2b`) re-shipped (md5-verified)
  and relaunched.

## 4. The GREEN build (p74k_r397_build.log, as-run, md5 f8db98ea)

All ten in-image assert markers, on the image's OWN installed bytes:

1. `P74K_BYTES_OK` — 1 file installed byte-identical, md5
   `df6127f9fc6c9fea6673ed98b0cdbf9c`.
2. `P74K_INHERITED_OK` — the 8 inherited kit files byte-identical to
   the r387-proven set (the overlay is 1 file).
3. `P74K_KIT_FORM_OK` — the 58 converged forms at expected counts,
   the 3 p74j-era stale forms GONE (the stale-image refusal: an image
   carrying the pre-r393/r396 bytes cannot pass this build).
4. `P74K_AST_OK` — the connector's 8 methods, the module-level engine
   builders (`_init_qsa_idx_engine`, `_init_lmcache_engine`), the
   `_arc_attn_pool_view` METHOD on the impl class, the walk isinstance
   LINE order in BOTH arms (wrapper branch FIRST, MLA-compressed
   before every Full/Sliding — the subclass trap).
5. `P74K_PYCOMPILE_OK` — the overlay + the whole lmcint tree + the
   inherited patch files.
6. `P74K_ITEMSIZE_OK` — the r393 law re-proven ON THIS IMAGE:
   `torch.uint8.itemsize == 1` (not callable), bfloat16=2, float16=2,
   float32=4, fp8_e4m3fn=1, fp8_e5m2=1.
7. `P74K_REGISTRATION_OK` — the 4 qwen4 lazy paths live in
   ModelRegistry.
8. `P74K_ADAPTER_OK` — qwen4_moe registered in _CONFIG_REGISTRY.
9. `P74K_IMPORT_OK` — the converged kit imports through the ENGINE
   path (src-override finder first, the lmcint sources swapped in;
   QSAIdxPageConnector + _init_qsa_idx_engine + _init_lmcache_engine
   module-level + _arc_attn_pool_view on the impl class).
10. `P74K_IDXDTYPE_OK` — the r372 resolver (unset -> bfloat16/auto;
    fp8 -> float8_e4m3fn).

Then `R397_P74K_BUILT` + `R397_IMAGE_OK` + `R397_DONE`
(2026-12-08T22:37:22Z). WORKING CANDIDATE, not a certificate (law 11).

## 5. Gates and hygiene

- The tool-pair consistency gate (local): the needle set IDENTICAL in
  all three places (ship bash, build preflight, in-image FORMS — 55
  positive + 3 GONE), every needle verified against the pinned bytes;
  bash -n on both tools; the embedded assert AST-parses; the
  sections-1-5 local dry-run GREEN.
- The build log born-CLEAN: zero hits for the rig address or
  credentials; W14 health 200 before and after the leg; no container
  stopped or started; no redaction pass owed.
- The as-run tools banked byte-exact: the ship tool (unchanged
  between the two runs) + the attempt-2 build runner
  (`72c8021ab499a8a1f3065ab585391b2b`).

## 6. NEXT

The r394 qwen4 re-leg on THIS image — the runner to write (a separate
leg): the r392 runner with the p74k pins (image + kit md5) + the four
re-derived census forms (11/31/11 — the MTP draft layer's own QSA
indexer is the 11th compressed cache) + the `${STORES1:-NA}` guard +
THE CHURN-CELL GATE (pass 1 store -> CHURN until native-GPU-prefix
eviction -> pass 2 local hit 0, external full, THE LOAD FIRES — the
first actual LMC retrieval on any lane) + the NEW mixed-source arm
(local hit at depth X + a deeper external tail; MTP-enabled retrieve
the sharpest probe; completion_tokens==max_tokens the salad
discriminator) + the LCM assertion + the acceptance windows in the
r383 band (the r384 determinism law) on the champion env posture
unchanged (the r370-established fp8 main-KV + the r372-established
fp8 idx + the PLE 15 GiB tier + mamba align + the r386 graph
posture). Then the dense qwen3.8 churn-cell load proof, then the NEW
gemma LMC leg (first-ever ARC_LMC=1 boot under the fixed kit + the
gemma skin law), then the multimodal + compile-lane rungs.
