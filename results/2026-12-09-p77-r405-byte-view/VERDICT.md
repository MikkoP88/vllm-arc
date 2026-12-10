# VERDICT — r405: the load-path byte-view fix WRITTEN + probe-proven
# (the sixth first-execution register→load defect, root-caused live)

**Date**: 2026-12-09/10
**Leg**: P7.7b (the qwen4 LMC lane repair, the all-MX-and-fp8 LMC
directive)
**Result**: **GREEN — the fix authored, probe-proven XPU-live on the
p74n image's own torch, fully gated locally.** The sixth defect
(located live in the r394d leg, banked in
[`../2026-12-09-p77-r394d-lmc-releg/`](../2026-12-09-p77-r394d-lmc-releg/))
is the load path's first runtime death: torch-XPU ships no
`index_copy_xpu` kernel for `Float8_e4m3fn`, and the kit's idx-tier
`to_gpu` wrote the fp8-typed pool through the dtype-typed
`index_copy_`.

## The defect (the r394d record)

The first AUTHORIZED external lookup of any lane (the mamba CPU tier
populated for the first time under the r402 fix → the joint prefix
lookup authorized a retrieval) ran the load path's first runtime
execution; both TP workers died at 22:31:34Z at the kit's
`vllm_v1_adapter.py:1457` (`_tt.index_copy_(0, ids, rows)` writing the
fp8-typed idx pool — the r372 champion idx posture; the main-attn tier
is uint8-typed and the mamba tier rides the seed path, which is why
only the idx tier died). The store side gathers OUT of the pool
(`index_select` — reads work on any dtype); only the load-side write
hit the missing kernel.

## The fix (one site, +19/−5)

`to_gpu`'s pool write now routes through the **uint8 byte view** for
every dtype:

- `row_bytes == width_elems × itemsize`, so the pool's byte view is
  shape-identical to the byte rows and the copy moves the same bytes.
- fp8 (itemsize 1, the r393 itemsize law) and bfloat16 (itemsize 2, the
  unset-lane idx posture) and every MX lane inherit the same route —
  the fix is dtype-general by construction (the all-MX-and-fp8
  directive: the LMC-green set spans ALL quant lanes, and this was
  exactly a dtype-lane defect).
- The uint8 `index_copy_` is the proven class (the probe: the kernel
  exists, writes correct bytes, and the death form raises exactly as
  banked).

## The probe (R405_PROBE_ALL_GREEN, as-run on the p74n image, XPU-live)

Six checks, every one green (the probe law — never assume a kernel):

1. `FP8_DTYPE_COPY_RAISES_AS_BANKED` — the dtype-typed form raises the
   exact banked `NotImplementedError` (the r394d death reproduced
   on-command, the smallest possible reproduction).
2. `UINT8_INDEX_COPY_XPU_OK` — the uint8 kernel exists on torch
   2.13.0+xpu and writes the correct rows (untouched rows stay zero).
3. `FP8_VIEW_ROUTE_OK` — the fix form writes correct bytes through the
   byte view on the fp8 pool.
4. `BF16_VIEW_ROUTE_OK` — the unset-lane idx posture inherits the
   route (bf16 itemsize 2, both views doubled identically, bytes
   exact).
5. `KIT_SHAPE_PATH_OK` — the EXACT kit data path (uint8 src → byte
   rows → the byte-view write) verified row-for-row.
6. `ITEMSIZE_LAW` — fp8/uint8 itemsize 1, bf16 itemsize 2, re-proven
   on this torch.

## Gates (all green locally)

- py_compile OK; CR-byte 0.
- ruff: the finding set byte-identical to the banked r402 HEAD baseline
  (1 E501, 5 F821, 1 F841, 1 SIM102, 2 SIM108, 2 UP031 — 12/12
  ZERO-NEW).
- The full diff read end-to-end before banking (the r389/r390 law): one
  functional site, one comment block, nothing else.
- The kit: 5,335 lines / md5 `ecddffc99a178f4b9c4484169279e90a` — the
  r405 delta over the r402 kit (5,321 lines / `0365d6e4`).

## The register→load chain (now six)

r388 (walk, fixed r389) → r392 (dtype element_size, fixed r393) → r394
(pool view, fixed r398) → r394b (stride, fixed r400) → r394c (obj row
sizing, fixed r402 — PASSED LIVE) → **r394d (the load-path fp8 pool
write, fixed r405)** — each defect one site deeper; the load path is
the terminal class (the path is now end-to-end exercised: register →
store → lookup → retrieve → the pool write).

## NEXT

The p74o CONVERGED image build carrying the r405 kit (the
improvement-convergence law: a re-leg on p74n dies at this same write —
the banked traceback is the proof), then the r394e re-leg with THE LOAD
FIRES as the target (every r394d gate stays; the churn-cell arithmetic
proven; the score-level contract proven — the native record carries
1400), then the per-lane LMC matrix per the widened directive (the MX
menu), then the dense qwen3.8 load proof (the zero-ring expectation),
then the NEW gemma LMC leg, then P7.8/P7.9/P7.10.

## Bank members

- `VERDICT.md` — this file.
- `kit_r405.diff` — the full one-site diff.
- `probe_asrun.out` — the probe's as-run output on the p74n image.
- `r405_probe.py` — the probe itself (byte-identical to what ran).
- `SHA256SUMS` — the bank manifest.
