# r402 — the mamba per-layer seed-sizing fix (the FIFTH first-execution defect class, written + gated)

The fix for the defect the r394c leg located live (bank
`results/2026-12-09-p77-r394c-lmc-releg/`): every qwen4 mamba store
refused by the kit's own consistency guard — `Mamba store seed size
mismatch: 17399808 vs obj 17777664` x232, zero corruptions — because
`MambaPageConnector.get_shape` sized the chunk object's row as
`ceil(psb x L / tpp) = ceil(573,440 x 31 / 1152) = 15,432 B/token` while
the boundary seed is the per-LAYER true page sum `30 x 573,440 + 196,608
(PLE) = 17,399,808 B/chunk` = 15,104 B/token. The PLE singleton's
short-conv page is 376,832 B smaller than a GDN page; the spec walk
cannot see this (GDN + PLE publish the identical PADDED spec page
589,824 via the platform's max->pad->inject) and the v136b override
re-points psb to the GDN true page then multiplies by ALL 31 layers.
Over-allocation 377,856 B/chunk (376,832 + the 1,024 B ceil slack) —
the guard's (end - start) tolerance could never absorb it.

## The fix (four sites, +116/-24, one tracked file)

`vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py` (the lmcint kit,
5,230 -> 5,322 lines at this working tree; the ONLY modified tracked
file; the full 202-line diff is banked as kit_r402.diff and was read
end-to-end before banking — the r389/r390 law):

1. **The register-time measurement** (the v136b site extended): measure
   EVERY mamba layer's first-block true bytes — the register-time twin
   of `_lmc_snap_boundary`'s own page collection, so the object and the
   seed share sizing terms BY CONSTRUCTION — summed into
   `_seed_sum`, with the per-layer census `_layer_pages` logged
   (`distinct pages [196608, 573440]` on qwen4); the exception path
   wipes the sum and falls to the exact legacy semantics.
2. **`MambaPageConnector.get_shape`**: the row is
   `ceil(seed_page_bytes_sum / tpp)` when the register walk measured it,
   `ceil(psb x L / tpp)` (the byte-identical legacy form) until then —
   the dense-GDN lanes byte-preserved (row 24,906 on the r383 fp8 lane,
   both forms equal; the r31 CEIL law carried: floor drops the deepest
   layer's last 256 B on 858112x48).
3. **`metadata.kv_shape` re-point**: the r31 CEIL form applied to the
   SUM terms — fires when `_sum_bpt != _legacy_bpt` OR the v136b dtype
   drift alone (qwen4 fires on the row drift: 15,432 -> 15,104); every
   consumer re-pointed BEFORE any store/retrieve allocates.
4. **The full-chunk drift canary** (`batched_from_gpu`): a full-chunk
   seed whose size != the register-time sum refuses loudly — a future
   layout drift can never ride the r31 tolerance guard's pad allowance
   into silent truncation.

The scheduler-side mamba lookup `kv_shape` mirror (`:2245-2252`) is
UNCHANGED — the lookup pair's chain-hash matches the pre-register
row; the register-time re-point makes the WORKER's metadata diverge
from the scheduler's mirror exactly as the v136b dtype drift already
does on the dense fp8 lanes (the live-proven green path — the same
divergence class, never a hash participant at store time). Recorded
as the honest-risks note for the p74n re-leg.

## The sizing arithmetic (r402_sizing_arithmetic.out, all closed)

- qwen4: seed 17,399,808 == the live seed; obj row 15,432 (the observed
  15,432) -> 15,104; full-chunk obj numel 17,399,808 == seed (the guard
  hits dst==src, NO tolerance slack); per-chunk over-allocation 377,856
  -> 0.
- dense fp8-GDN (the r383 lane): sum == psb x L, row 24,906 both forms,
  BYTE-IDENTICAL — the certified dense lanes byte-preserved.
- r31 ceil lane: 858112 x 48 = 896 x 45970 + 256 — floor drops 256 B,
  ceil row 897 keeps them; the r31 law preserved under the sum form.

## Gates (all local, all green)

- py_compile OK; CR-byte scan 0 across the diff.
- ruff: the HEAD baseline finding set byte-identical 12/12 ZERO-NEW
  (1 E501, 5 F821, 1 F841, 1 SIM102, 2 SIM108, 2 UP031 — same codes,
  same order, every shift a pure insertion offset).
- The r402 structure probe (r402_structure_probe.py, the p74n build's
  needle-set derivation input per the r397 derived-not-asserted law):
  **R402_STRUCTURE_ALL_GREEN** — 23 new r402 positive forms + 12
  preserved backbone forms (v136b/r31/r400/r398/sched/guard) + 4 GONE
  p74m-era stale forms (the layer[0]-only measurement, the old row
  operand, the old zero-init, the old multi-line row head — the
  stale-kit discrimination) + 10 ordering chains; as-run output banked
  (r402_structure_probe.out).
- The full 202-line diff read end-to-end before banking.

## Bank members

VERDICT.md + kit_r402.diff (the full diff) + r402_structure_probe.py
(the needle-set derivation input) + r402_structure_probe.out (as-run)
+ r402_sizing_arithmetic.out (as-run) + SHA256SUMS.

## NEXT

The p74n CONVERGED image build carrying the r402 kit (the improvement-
convergence law: a re-leg on p74m dies at the mamba store guard, 232
refusals banked) — the ship/build tool pair with the needle set derived
from the structure probe + the local embedded-assert dry-run against the
real committed bytes (the r397 law: an AST-parse proves syntax, never
semantics) — then the r394d re-leg on p74n (the churn-cell gate with
THE LOAD FIRES — the first actual LMC retrieval on any lane — + the
native-vs-native identity control, the CHURNIDENT lesson + the
STOREWORKER gate re-pointed post-battery, the timing lesson), then the
dense qwen3.8 churn-cell load proof, then the NEW gemma LMC leg, then
the multimodal + compile-lane rungs, P7.8 the faces battery, P7.9 cert
(the WIDENED all-models precondition), P7.10 the docs-currency final
phase.
