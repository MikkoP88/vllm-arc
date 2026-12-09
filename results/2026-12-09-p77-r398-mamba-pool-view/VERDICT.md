# VERDICT — r398: the mamba per-group pool-view fix (P7.7b, the all-models LMC lane)

**Date**: 2026-12-09 · **Kind**: NO-GPU code-repair increment (no rig
contact, W14 untouched, zero serve) · **File**:
`vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py` (+200/-15, the ONLY
modified tracked file) · **Runtime proof owed at**: the r394b re-leg on the
next CONVERGED image (p74l, the improvement-convergence law — a re-leg on
p74k dies at this same view defect)

## The defect (located live by the r394 leg, the honest-RED-locate-fix-iterate chain)

The r394 qwen4 churn-cell re-leg booted cell A on the p74k CONVERGED kit
(r393 itemsize + r396 per-attention-group) and BOTH TP workers died at
23:23:09Z at the mamba pool view — the THIRD first-execution latent
defect in the register chain (after the r388 wrapper-blind walk and the
r392 dtype `element_size` death, each found exactly this way: the boot
advances one site further and the next un-executed assumption dies):

```
RuntimeError: shape '[3517, 589981]' is invalid for input of size 2074963968
```

The leg's own live numbers name the whole failure: the shared hybrid
buffer is 2,074,963,968 B (≈ the whole "Available KV cache memory:
1.94 GiB" budget), `num_blocks=3517` (prime — `floor(storage/589824)`),
`page_bytes=589,981` (the floor artifact `storage//3517`, NOT the padded
page 589,824). `3517 × 589,981 = 2,074,963,177 ≠ 2,074,963,968` (off by
791): **the legacy whole-storage `[num_blocks, page_bytes]` view cannot
exist on this pool by construction.**

## The root cause — every assumption of the legacy view is false on qwen4's HMA wheel

The legacy view (landed r383-era, green on every dense-GDN leg since)
assumed the mamba pool is a DEDICATED, UNPADDED, single-geometry storage.
On qwen4's HMA wheel all three are false, each proven by the r394 boot
log itself:

1. **NOT dedicated** — the wheel's KVCacheManager allocates ONE raw
   buffer for ALL pool classes (attn + mamba + idx + draft); a mamba
   layer's `untyped_storage()` spans the ENTIRE 1.94 GiB buffer. The
   config-derived `num_blocks` (3517, prime) is meaningless for it.
2. **NOT unpadded** — the interface aligns page sizes:
   "Setting attention block size to 1152 tokens..." +
   "Padding mamba page size by 2.86%..." — true content 573,440 → padded
   589,824 (`MambaSpec.page_size_bytes` returns the PADDED value;
   `real_page_size_bytes` the true one — the v136b override re-points the
   kit's `_mamba_page_size_bytes` to 573,440 at register, which is why the
   walk now also captures the padded value in a NEW field).
3. **NOT single-geometry** — the 31 recurrent layers ride FOUR interleave
   groups (`mamba_gidxs=[0, 1, 2, 3]` in the live census), each group at
   its own buffer offset with its own page grid.

## The fix

- **The legacy view survives, gated** — taken ONLY when
  `num_blocks * page_bytes == storage.nbytes()` AND
  `page_bytes == _psb_padded` (the walk's spec capture). Every proven
  dense-GDN lane (r383/r386: storage = rows × 858112 exactly, unpadded)
  keeps byte-identical behavior. On any pool where the legacy view would
  have RAISED (the r394 class), the new path runs instead — no
  regression class exists.
- **Per-GROUP dense page-REGION views, derived from the tensors
  themselves — never from config counts**: group head tensor's
  `storage_offset × element_size` → region start; the second layer's
  offset delta → `_g_psb`, cross-checked against the walk's padded-page
  capture (a layout drift REFUSES at boot, never corrupts at first
  store); `stride(0) ∈ {L×psb, psb}` (both page-grid orders — the wheel's
  own `compute_layout_strides` page-grid assert makes each group's (B,L)
  grid dense at the padded page); region `pages×layers×psb`
  bounds-checked against the storage; view
  `[pages×layers, psb_padded]` uint8. One view per group.
- **The seed-path law (why region views are safe)**: BOTH live mamba
  store/load paths ride the v136 boundary SEEDS (`batched_from_gpu` with
  `lmc_seed_bytes`, `batched_to_gpu` with the `lmc_seed` holder dict) and
  never touch the pool pages — the per-group views serve the ptr/device
  role only. The seedless single-view `to_gpu`/`from_gpu` now REFUSE
  LOUDLY on multi-view pools (fail-loud beats silent cross-page
  corruption; a future seedless boot names this class at the first call).
- **The connector dedup trap** — `initialize_kvcaches_ptr` deduped by
  bare storage `data_ptr()`, which would collapse the FOUR DISTINCT
  per-group region views of the one shared buffer down to the first,
  silently losing three pools. The dedup key is now the tuple
  `(data_ptr, storage_offset, shape)`.
- **New walk captures**: `_mamba_group_layers` (per-group layer lists in
  walk order, both spec arms) + `_mamba_page_size_padded` (the SPEC's
  padded page at classification time) — the register-time derivation needs
  the padded value after the v136b override re-points
  `_mamba_page_size_bytes` to the TRUE content page.

## The live GREEN record this fix rides on (the r394 leg, banked separately)

The boot died DEEPER than any prior qwen4 LMC boot, with the r389/r390/
r393/r396 chain LIVE-PROVEN before the death: both 11/31 census forms ×2
TP ranks, the chunk clamp 1024→1152, the 11/11 register lines, the mamba
CPU pool scale 16→8 GB, the QSA idx pool scale 16→1 GB, the v136b
override line, `XPU KV cache size: 316,888 tokens`, ZERO `arc r396:`
lines (the absence set held). The full evidence banks with the r394 leg.

## Gates (all GREEN, local)

- `py_compile` OK.
- **ruff zero-new PROVEN**: the finding set is byte-identical to the HEAD
  baseline — 12/12, same codes, same columns, same order; every line shift
  a pure insertion offset (+11/+25/+32/+32/+32/+55, +185 past the
  register site). Zero new findings.
- **Structure probe 44/44** (`probe_r398_structure.py` → `.out`, banked
  as-run): 43 presence/multiplicity pins + 4 ordering chains (the
  exact-branch gate order, the else-branch derivation chain, the walk
  capture chain, the dedup tuple order) + the seedless-guard-before-pool
  law.
- The full 305-line diff read end-to-end before banking (the r389/r390
  law).

## Hygiene

Born-CLEAN bank: local code increment, no serve logs, no host-address
classes arise, no redaction owed. No container stopped or started. W14
untouched by this increment (the r394 leg's own EXIT trap owns the
restore).

## NEXT

The p74l CONVERGED image build (the r397 build tool pattern updated with
this kit content — a re-leg on p74k dies at this same defect), then the
r394b re-leg: the churn-cell gate (pass 1 store → CHURN until eviction →
pass 2 local hit 0, external full, THE LOAD FIRES) + the mixed-source
arm + the LCM assertion + the 11/31/11 censuses + the acceptance
windows in the r383 band, on the champion env posture unchanged.
