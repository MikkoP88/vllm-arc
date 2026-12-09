# r400 — the block-outermost stride law (the r394b honest RED, fixed)

VERDICT: GREEN (the NO-GPU code-repair increment per the r389/r390/r393
class — no serve, no rig state change; runtime proof owed at the r394c
re-leg on the p74m image).

## What died and where

The r394b re-leg (banked this same PR at
`results/2026-12-09-p77-r394b-lmc-releg/`) located the FOURTH
first-execution register defect live: both TP workers died at 01:25:19Z
in cell A's boot on the p74l CONVERGED kit at the r398 page-stride
guard, exactly ONE register site deeper than the r394 death —

    AssertionError: arc r398: mamba layer page stride 6893568 B is
    neither L*psb (10*589824) nor psb -- the dense (B,L) page-grid law
    broke on group head language_model.model.layers.0.linear_attn

The register chain, each defect dying one site further: r388 (the
wrapper-blind walk, fixed r389) -> r392 (the dtype element_size death,
fixed r393 itemsize) -> r394 (the whole-storage pool view, fixed r398)
-> r394b (the page-row stride guard -- the r398 fail-loud fired EXACTLY
as designed, refusing at boot instead of corrupting at first store).

## The root cause, proven empirically (the layout probe)

`r400_layout_probe.py` (run CPU-only in the p74l image, as-run output
banked) reconstructs the qwen4 TP2-rank spec topology (11
FullAttentionSpec block_size=1152 pages 589,824 + 11 MLAAttentionSpec
QSA-idx pages 36,864 + 30 GDN MambaSpec padded pages 589,824 + 1 PLE
MambaSpec singleton, tp_replicated) and runs the WHEEL'S OWN
`get_kv_cache_groups` + `get_kv_cache_config_from_groups` on a 2,074,963,968-byte
budget. It reproduces the LIVE numbers EXACTLY:

- GROUPS: 5 — g0 the 22-layer attn+idx UniformType wrapper (page_b
  6,893,568); g1/g2/g3 ten GDN layers each; g4 the PLE singleton
  (the live census's 6th group is the non-mamba circular-buffer
  bucket, invisible to the mamba stride law).
- bytes_per_block=6893568 num_blocks=301 tensors=6
  buffer=2074963968 — the live allocation to the byte.
- EVERY group's tensor at offset 0 with bstride=6,893,568 and its
  layers psb-pitch inner (lstride 589,824 attn / 36,864 idx);
  TOTAL_PAIRWISE_OVERLAPS=64.

THE BLOCK-OUTERMOST STRIDE LAW: the live layout is BLNHC (the banked
cell-A serve log :276 "Using BLNHC KV cache layout."). On
block-outermost layouts the wheel's assembly sets
interleaved_block_stride = bytes_per_block = the WIDEST group's
per-block sum (11 attn pages x 589,824 + 11 idx pages x 36,864 =
6,893,568) and the groups alias from byte 0 of each block pitch (the
wheel's own assembly comment). Runtime safety is EXCLUSIVE BLOCK-ID
OWNERSHIP across groups — one shared free list,
`KVCacheConfig.num_blocks_of` returns the shared 301 for every device
tensor, and `needs_kv_cache_zeroing`'s own docstring names the "block
reused across groups" reinterpretation hazard, proving the aliasing is
by-design.

The r398 guard encoded only the layer-outer/dense grid forms
({L*psb, psb}); on this pool every group's per-layer views stride(0)
at the POOL's bytes-per-block. The `_g_psb` cross-check PASSED live
(the layers are psb-pitch inner within each block) — the guard caught
the missing stride form exactly where designed.

## The fix (the tracked kit, +50 net lines: 5,180 -> 5,230)

`vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py` (the ONLY modified
tracked file; full diff banked as `kit_r400.diff`, 143 lines, read
end-to-end before banking). Three accepted page-row stride forms:

1. THE POOL PITCH (block-outermost): `_pool_bpb = storage.nbytes() //
   _npages` on exact division; when `_stride0_b == _pool_bpb` the
   byte-true per-group view is a STRIDED window —
   `torch.as_strided(_raw_u8, (_npages, len(g_layers), _g_psb),
   (_stride0_b, _g_psb, 1), _off0_b)` — with a span bounds assert
   (`_off0_b + (_npages-1)*_stride0_b + L*_g_psb <= nbytes`).
2. L*psb (dense B-major grid: layers inner) — the r398 contiguous
   region slice, byte-unchanged.
3. psb (layer-outer pools / single-layer groups) — the r398 form,
   byte-unchanged.

Anything else refuses loudly at boot (every assert text renamed
r398 -> r400 for the new law). The exact/legacy whole-storage branch
gates FIRST and is untouched; the walk census log is untouched.

## Why strided views are SAFE (the seed-path law, re-proven)

Both live mamba store/load paths ride the v136 boundary SEEDS
(`batched_from_gpu` with `lmc_seed_bytes`, `batched_to_gpu` with the
`lmc_seed` holder) and never touch pool pages; the views serve only the
ptr/device role in registration. `LMCacheEngine.post_init` is
shape-agnostic. The seedless single-view `to_gpu`/`from_gpu` refuse
(`arc r398: seedless mamba store/load on a padded multi-group pool`)
stays armed.

## The dedup consequence (correct by construction)

The three GDN groups produce byte-identical strided views (same storage
ptr, offset 0, shape (301, 10, 589824)) — the r398 tuple dedup key
`(data_ptr, storage_offset, shape)` collapses them to ONE view, which
is CORRECT: they address the same bytes (true aliases under exclusive
block-id ownership). The PLE group (301, 1, 589824) stays distinct ->
2 pool_views -> the seedless refuse (len != 1) stays armed.

## The semantic dry-run (the r397 lesson applied: prove SEMANTICS, not syntax)

`r400_dryrun_probe.py` (run CPU-only in the p74l image, as-run output
banked) allocates the REAL 2,074,963,968-byte pool on CPU and runs the
fix's exact code path:

- ALIAS_OK: 6 (b,l) probes incl. (300, 9) map the true pool bytes
  (write through the raw buffer, read through the view; and reverse).
- IDX_ISOLATION_OK: the fa group's idx pages [6,488,064, 6,893,568)
  are invisible to every view page.
- NONCONTIG_OK: the strided views are non-contiguous — expected and
  accepted (the seedless pool paths refuse; the seed paths ride copies).
- DEDUP_OK: 4 groups -> 2 views (3 byte-identical GDN regions
  collapse; PLE L=1 distinct); the seedless refuse still fires.
- PLE_OK / DENSE_FORM_OK: the L=1 view and the untouched dense branch.

R400_DRYRUN_ALL_GREEN.

## Gates

- py_compile OK; CR-byte scan 0 (250,027 B, LF).
- ruff: the HEAD (r398-content) baseline 12/12 byte-identical finding
  set — same codes, same order; every finding at/after the edited
  region a pure +50 insertion offset; ZERO-NEW
  (gates/ruff_zeronew.record).
- The structure probe 38/38 — 30 presence/multiplicity pins (the new
  r400 forms + the preserved dense forms + the r398 backbone carried
  unchanged + the four p74l-era GONE forms that discriminate a stale
  kit) + 8 ordering chains (gates/pycompile_crsan.record +
  r400_structure_probe.out). This probe is the p74m build needle-set
  derivation input (the r397 derived-not-asserted law).

## Bank members

VERDICT.md + kit_r400.diff + r400_layout_probe.{py,out} +
r400_dryrun_probe.{py,out} + r400_structure_probe.{py,out} + gates/
(pycompile_crsan.record + ruff_zeronew.record). Born-CLEAN: no serve
logs, no host-address classes arise, no redaction pass owed.

## NEXT

The p74m CONVERGED image build carrying the r400 kit (the
improvement-convergence law: a re-leg on p74l dies at this same stride
defect), then the r394c re-leg — the churn-cell gate (pass 1 store ->
CHURN until native-GPU-prefix eviction -> pass 2 local hit 0, external
full, THE LOAD FIRES + byte-identity) + the mixed-source arm (local
hit at depth X + deeper external tail, MTP-enabled retrieve the
sharpest probe, completion_tokens == max_tokens the salad
discriminator) + the LCM assertion + the four re-derived census forms
(11/31/11) + the acceptance windows in the r383 band on the champion
env posture unchanged.
