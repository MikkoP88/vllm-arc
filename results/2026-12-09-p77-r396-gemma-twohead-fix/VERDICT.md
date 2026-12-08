# r396 — the P7.7c gemma two-head-size fix WRITTEN (the all-models LMC directive, increment 4)

**Bank**: `results/2026-12-09-p77-r396-gemma-twohead-fix/` (2026-12-09)
**Class**: the NO-GPU code-repair increment (the r389/r390/r393 precedent) —
NO GPU, NO serve, NO rig contact, W14 untouched, docker never invoked. The
runtime proof is owed at the legs (the p74k converged image + the r394
qwen4 re-leg + the NEW gemma LMC leg), per the improvement-convergence law.
**Edit surface**: ONE file — `vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py`,
+724/-64 vs `main` `a93d6567` (the r393-era kit, the r391-overlay lineage).
The full diff is banked byte-exact at `kit_r396.diff` (1099 diff lines) and
was READ END-TO-END before banking (the r389/r390 law).

---

## 1. What this fixes

The gemma4-31b ARC_LMC=0 structural refusal (the HEADLINE of the r395
consolidated ledger) is RETIRED: the kit now carries ONE LMCache engine per
ATTENTION GROUP, so a two-head-size model (50 sliding hd256 + 10 global
hd512 layers) stores and retrieves every group's rows byte-true through its
own geometry-addressed engine. The dense lane (qwen3.8) is byte-preserved:
the walk never runs there (`has_mamba_layers` False AND
`len(kv_cache_groups) == 1`), so `_attn_groups` stays `[]`,
`_attn_block_size` stays `None` (every new consumer gates on the new
bookkeeping being truthy), and the walk-less register keeps the historical
whole-pool p628 gate text verbatim.

## 2. THE DESIGN CORRECTION — per-IDENTITY became per-GROUP (honest record)

The r395-derived design said: bucket attention layers by fork-form identity
`(num_kv_heads, head_size, block_size, dtype)` and build ONE engine per
identity. Implementing against the banked wheel evidence proved that
granularity WRONG and the correction is recorded here as part of the
increment:

- `get_kv_cache_groups` (kv_cache_utils.py:2252, the r387 survey) tries the
  uniform single group, then `UniformTypeKVCacheSpecs.from_specs`, then
  glm5, then `_get_packed_kv_cache_groups` — which returns None when
  `len(page_sizes) <= 1` (the packed path needs MIXED page sizes) — then
  falls to `unify_kv_cache_spec_page_size` +
  `_get_kv_cache_groups_uniform_page_size`.
- gemma-4's `_align_heterogeneous_kv_block_size` (interface.py:654) bumps
  per-group block sizes until page sizes EQUALIZE, so the packed path
  returns None and `_get_kv_cache_groups_uniform_page_size` splits the 60
  attention layers into SIX plain-spec attention groups (5 sliding-hd256 +
  1 full-hd512, 10 layers each per the equal-layer-count law), EACH WITH
  ITS OWN BLOCK TABLE.
- Identity is uniform WITHIN a group (assembly law) but REPEATS ACROSS
  groups: the five sliding groups share one identity yet never share block
  ids. A per-identity engine could not address its groups' independent
  tables with one slot mapping. Engines are therefore PER GROUP: the FIRST
  attention group is the PRIMARY (the zmq lookup authority, the bare
  `ENGINE_NAME`), every later group gets `{ENGINE_NAME}-attn{g}` (the
  mamba/qsa_idx multi-engine precedents) with no lookup pair of its own.

Every site follows per-group bookkeeping (`_attn_groups` list of dicts with
`group_idx`/`block_size`/`num_kv_heads`/`head_size`/`dtype`/`layer_names`).

## 3. THE LATENT QWEN4 MAPPING DEFECT found and fixed by this increment

Pre-r396, `ReqMeta.from_request_tracker` computed the primary attention
slot mapping as `block_id * block_size + off` with `block_size` =
`cache_config.block_size` (64 on qwen4) — while the attention group's
blocks are 1152-token pages after `_align_hybrid_block_size`
("Setting attention block size to 1152 tokens", interface.py:933) and the
kit already forces chunk 1024 -> 1152 to match. A 64-granular mapping
against 1152-token pages is misaligned by construction — every stored
chunk would land at wrong offsets. It was never runtime-exercised: both
qwen4 LMC boots (r388, r392 cell A) died at register-time defects BEFORE
the first store. r396 fixes it structurally: the factory now takes
`attn_block_size` (the primary group's OWN spec block) and governs the
mapping with it; `None` (every walk-less lane) keeps the caller's
`block_size` exactly as before — the dense lane's certified mapping is
byte-identical. The r394 re-leg would have hit this at the first store;
it is now fixed before the image build.

## 4. The implementation inventory (all verified on disk by the probe)

- **ReqMeta + factory**: the `attn_extra_slot_mappings` field (per-extra-
  group slot mappings, built from each group's OWN
  `allocated_block_ids[g]` and block size); the `attn_block_size` +
  `attn_extra_groups` factory params; `_attn_bs` governing the primary
  mapping arithmetic (both size reports + offsets + slot math); a per-extra
  size sanity log mirroring the primary's.
- **`_init_lmcache_engine`**: `engine_name`/`num_kv_heads_override`/
  `head_size_override`/`pool_scale_ratio` params; identity-keyed builder
  name `_lm_name` (primary None = bare `ENGINE_NAME`, byte-exact);
  geometry overrides resolved BEFORE the TQ/MX packed branches (they are
  head-size-dependent) and at the kv_head site; the extras config flavor —
  a deepcopy with `enable_async_loading=False` + `local_disk=None` (the
  qsa_idx/mamba sync flavor; the kit drives extras inline) and optional
  pool scaling (NOT passed on gemma: equal page sizes = equal per-chunk
  cost, unscaled pools keep horizons synchronized, divergence surfaces as
  the load-time mask equality); the engine-id suffix law
  `rpc_engine_id = engine_name.replace(ENGINE_NAME, rpc_engine_id, 1)`.
- **The walk**: entry widened to `has_mamba_layers OR
  len(kv_cache_groups) > 1` (gemma has NO mamba layers — the old gate never
  fired there, the connector fell back to the dense chains, the first real
  store misaddressed the pool = the r108w wedge); per-group census
  accumulators in BOTH arms (wrapper + plain-spec); the r389 subclass-trap
  guard extended to the plain arm (`MLAAttentionSpec` SUBCLASSES
  `FullAttentionSpec` — the compressed idx class classified BEFORE the
  attn arm there too); primary bookkeeping (`_attn_layer_names` = the
  FIRST group's layers, `_attn_primary_geom`, `_attn_block_size`,
  `_attn_extra_groups`).
- **The chunk LCM law** (fail-loud at boot): `chunk_size` must be a
  multiple of EVERY attention group's block size — the mixed-geometry
  chunk-shrink class (upstream's gemma halving: "stored 440 KiB/token
  where the model's own geometry says 880, the retrieved KV decoded to
  garbage", SILENT because every chunk divides cleanly) cannot fire. The
  mamba forcing runs first, so the check sees the final chunk. Multi-group
  lanes also get layerwise/blending disabled with an INFO census log.
- **Scheduler metadata**: the lookup pair mirrors the PRIMARY engine's
  kv_shape (the primary group's layer count + geometry; single-group
  hybrids equal the old model_config values — qwen4 unchanged).
- **Worker init**: the primary build's overrides widened to the
  walk-ran condition; the extras loop building one engine per extra group
  with its geometry + an INFO census log per engine.
- **Register**: the p628 uniform-row gate repurposed PER GROUP (within a
  group the width is uniform by construction; the gate catches a
  cross-group mixup before a store misaddresses the pool — the r108w
  wedge); the WHOLE-POOL two-head-size refusal text RETIRED per the
  directive (the walk-less lane keeps it verbatim); a new pure-attention
  multi-group register branch (gemma never produces a wrapper group —
  equal page sizes); extras registration hoisted after the branch chain
  with a MISSING-tensor boot raise (the engine's kv_shape counts them);
  the generalized VACUITY guard (every built extra engine must have its
  tensors wired — the r388b silent-no-op class).
- **THE r43 VIEW GUARD** (new fail-loud): the p614 TQ branch's
  layout-drift law extended to the r43 branch — `reshape` of a
  NON-contiguous permute silently COPIES (a store would write the copy,
  never the pool), so any layout drift — including a padded
  `page_size_padded` pool of the heterogeneous-align class the gemma lane
  may ride — refuses loudly at register instead of corrupting silently.
  Every proven lane permutes contiguous, so behavior there is identical.
- **Store paths**: the lag path captures per-extra "ax" tuples in
  lockstep (element 7 = the extra index; the "a"/"i" tuples carry None
  there and the mamba replay reads pmap only for kind "m" — all forms
  verified); the flush replays mamba -> idx -> EXTRAS -> primary LAST,
  any extra failure dropping the primary store (attn-hit-implies-extra-
  hit per group; extra rows without the primary are harmless dead bytes
  — the scheduler looks up the primary only); the immediate (non-lag)
  path stores extras BEFORE the primary with the same consistency law.
- **Load path**: per-extra retrieve with each group's OWN slot mapping
  under the store-lock guard; a mask-equality raise per extra (an attn hit
  must imply an extra-group hit); the non-vacuity instrument extended to
  `"LMCache load event: req=%s attn=%d idx=%d extras=%d tokens"` — the
  re-leg's churn-cell gate now counts the extras served.
- **All four `from_request_tracker` call sites** pass
  `attn_block_size=self._attn_block_size` +
  `attn_extra_groups=(self._attn_extra_groups or None)`.

## 5. Gates (the code-repair gate set, all GREEN)

- `python -m py_compile` — OK.
- **The full-diff end-to-end read** — the 1099-line diff read hunk-by-
  hunk against the design before banking (the r389/r390 law), with three
  extra spot-checks on the live file: the lag-tuple element-7 forms
  ("a"/"i" carry None — the flush replay's `isinstance(xidx, int)` skip
  tolerates them), the `.metadata.kv_shape` idiom (the mamba branch's own
  established form), and the lock-guard match (primary/idx/extras all
  under `_lmc_lock_guard`), plus the 8-tuple re-queue in the flush.
- **ruff** — the worktree finding set vs the `a93d6567` HEAD baseline
  (itself the 12c3fd7c-identical set per the r393 landing): the RULE SET
  IS IDENTICAL — 12/12 findings, ZERO new. One new UP031 (percent-format
  in an f-string-idiom raise) surfaced at the first run and was fixed
  in-file before freezing; both outputs banked at `gates/`.
- **The structure probe** — `tools/r396_structure_probe.py`, 71 checks
  (66 presence/multiplicity + 5 ordering laws: flush extras AFTER idx and
  BEFORE the primary loop; immediate extras BEFORE the primary store;
  census BEFORE bookkeeping; gate BEFORE the branch chain): **71/71 OK**.
  Output banked at `gates/r396_probe_out.txt`.
- CR-byte scan + leak sweep + check_currency + validate_docs run at the
  landing (the close-out record carries their verdicts).

## 6. Hygiene

Born-CLEAN: a pure local-code bank — no serve logs, no rig contact, no
host-address classes arise, NO redaction pass owed. The bank is
recursively complete (every file listed in SHA256SUMS). Sliding-window
rows are stored as-is per the design (upstream XPU CI SWA precedent,
`hma_swa_correctness` on gemma-3-270m-it, CHUNK 64 < window 512) —
correctness is proven at the leg, and the new view guard converts any
padded-layout drift into a boot-time refusal rather than a silent copy.

## 7. NEXT

The p74k CONVERGED image build (r393 + r396 — the improvement-convergence
law; the r391 ship tool refuses a dirty kit, and this bank's commit IS the
fix's landing), then the r394 qwen4 re-leg (the churn-cell gate: pass 1
store -> CHURN until native-GPU-prefix eviction -> pass 2 local hit 0,
external full, THE LOAD FIRES — the first actual LMC retrieval on any
lane) + the NEW mixed-source arm (local prefix + deeper external tail,
MTP-enabled retrieve the sharpest probe, `completion_tokens ==
max_tokens` the salad discriminator) + the four re-derived census forms
(11/31/11) + the STORES1 guard + the acceptance windows in the r383 band
(the r384 determinism law) on the champion env posture unchanged (the
r370-established fp8 main-KV + the r372-established fp8 idx + the PLE
15 GiB tier + mamba align + the r386 graph posture), then the dense
qwen3.8 churn-cell load proof, then the NEW gemma LMC leg (first-ever
ARC_LMC=1 boot + the churn-cell gate under the gemma skin law), then the
multimodal + compile-lane rungs, P7.8 the faces battery, P7.9 cert (the
WIDENED all-models precondition — the gemma LMC lane joins the set once
green), P7.10 the docs-currency final phase (the LAST phase).
