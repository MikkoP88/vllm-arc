# r395 — the P7.7c all-models LMC root-issue master survey — VERDICT GREEN

Date: 2026-12-08. Class: the r379 read-only research law (NO GPU, NO serve,
W14 untouched — health-verified before and after; docker-run cat/grep only,
ZERO python execution by any census tool). Owner major directive 2026-12-08:
ALL certified models must support LMCache; find ALL possible root issues via
superior deep analysis and research using LOCAL AND EXTERNAL sources and
solve all. This survey is the P7.7c program's deliverable: the consolidated
issue ledger + the derived fix designs, everything the fix increments and the
p74k converged build need.

## THE CONSOLIDATED ISSUE LEDGER (every located root issue)

### FIXED (banked + proven)

1. **The wrapper-blind walk (r388 RED -> r389 FIXED -> r392 LIVE-PROVEN).**
   The kit's group classification did raw `isinstance(group.kv_cache_spec,
   ...)` on the `UniformTypeKVCacheSpecs` wrapper and matched nothing on the
   qwen4 hybrid form; metadata fell back to the dense form; the p628 census
   raised. The r389 fix iterates per-layer `(name, spec)` via the wrapper's
   own `kv_cache_specs.items()` convention; LIVE-PROVEN on the p74j image
   (r392: all four census instruments fired x2 TP ranks, the dense-fallback
   form gone). EXTERNAL VALIDATION (this survey): upstream
   `kv_cache_groups.py` unwraps `UniformTypeKVCacheSpecs` first with one leaf
   sufficient — "it does not derive from AttentionSpec itself"; the wheel's
   own `iter_layer_specs()` docstring carries the identical rationale
   ("so callers do not have to special-case the wrapper").
2. **The store set missing the compressed idx cache (r388b located -> r390
   FIXED -> r392 LIVE-PROVEN).** The compressed QSA idx states were never
   stored/loaded; an external hit restored attn+mamba but left idx rows as
   unzeroed freed-block residue — a silent topk-quality corruption class.
   The r390 fix added the QSAIdxPageConnector third cache class (block-
   granular, index-share law, dtype-true row bytes, the load-event
   instrument, the vacuity guard). LIVE-PROVEN r392 (census 11 = 10 target
   attn + 1 MTP-draft QSA indexer; the chunk clamp; the merged mamba
   engine). EXTERNAL VALIDATION: upstream serves compressed specs by the
   same signature (`compress_ratio > 1` / `tq_slot_size > 0`, the "group N:
   compressed (tokens_per_block=..., slots_per_block=...)" INFO line — the
   same form r388b derived from the wheel); upstream HEAD cf5f3930 now
   REGISTERS QSA indexer buffers in its SGLang adapter (#7227). The
   residue class is closed BY CONSTRUCTION once every prefix-hash
   participant is stored (the r390 invariant "attn-hit-implies-idx-hit");
   the churn-cell leg must prove the load path fires with the guard live.
3. **The dtype itemsize defect (r392 located -> r393 FIXED).**
   `torch.dtype` objects carry no `element_size()` on torch 2.13.0+xpu;
   the first execution on the real wheel killed both TP workers at the idx
   sizing site. The r393 fix: `.itemsize` (INT attribute, probe-proven on
   the p74j image BEFORE shipping) + the fail-loud `hasattr` guard + the
   latent :1941 twin. Lands in the p74k build. EXTERNAL VALIDATION:
   upstream 8452df01 "[Bugfix][MP] Carry the engine KV dtype in the
   request tags (#6701)" — the same dtype-awareness class.
4. **The interleaved-pool transfer order (r43, historical dense lane).**
   The hybrid FA-XPU pool's physical (NB, BS, TWO, HS) order vs the
   adapter's 5-D view folded pages onto half-planes — the warm re-hit
   integrity break; fixed by `lmc_twohs_transfer.py` (banked kit module,
   r43). Carried forward as the proven per-engine uniform-geometry
   transfer primitive the gemma fix reuses.

### OWED (the open items, each with its fix path)

5. **The load-path vacuity — UNTESTED ON EVERY LANE (r388b).** Zero actual
   LMC retrievals have EVER fired on any lane (the native-hit preemption
   law: remote <= local -> num_external_computed_tokens = 0; plus the
   retrieve-gate pattern collision). The r394 churn-cell gate is the
   deliverable: pass-1 store -> CHURN until native GPU-prefix eviction ->
   pass-2 local hit 0 + external full -> THE LOAD FIRES (the r390 load-
   event instrument). EXTERNAL TEMPLATE (this survey): upstream's
   `hma-lm-eval.sh` is the same design — store run -> reset ONLY vLLM's
   local APC via the dev-mode endpoint -> retrieve run -> score match +
   NON-VACUOUS assert ("A run without external hits proves nothing" is
   upstream's own recorded false-pass trap, twice-bitten in #4247: the
   0.5.2.dev50 downgrade and the Wumpi02 --max-workers=1 arm both looked
   clean while being no-ops). The fork's churn-cell forces the external
   consumption WITHOUT dev mode; the non-vacuity instrument stays
   mandatory either way.
6. **The mixed local+external prefix corruption class (NEW capture point
   for r394, from upstream #4247's ext>0 saga).** Upstream evidence: GDN
   hybrids corrupt when a nonzero LOCAL APC prefix is extended by a deeper
   EXTERNAL tail (malaiwah's deterministic matrix: 0 local/46k external =
   stable; 36,864 local + 9,216 external = corrupted; myshytf's
   local-inference-lab#32 fail-closed guard returns ZERO external tokens
   in that case rather than risk it). The current upstream releases still
   carry the open case (Wumpi02 TP2: 6/12 corrupted with the layout fix
   applied; uraniumchonk: "sticky reasoning / near-garbage" after multi-
   session switching; kavehs87: no-MTP retrieves clean but MTP multi-step
   corrupts deterministically -> filed as upstream #4984). FORK ACTION:
   the r394 runner gains a mixed-source arm (local hit at depth X + a
   deeper external tail) beside the full-external churn cell; the MTP-
   enabled retrieve is the sharpest probe (kavehs87's 0/10) and the qwen4
   lane IS MTP-enabled — the acceptance windows per the r384 determinism
   law are the readout. The fork's lag-path design (store in lockstep,
   ordered replay, the equality check idx != attn -> RuntimeError) is the
   structural defense; the leg must prove it under the mixed arm.
7. **The gemma two-head-size refusal — THE HEADLINE (root issue fully
   located, three layers deep; the fix design derived, see below).** The
   cert17-era disposition (ARC_LMC=0, structural refusal) is RETIRED per
   the owner directive; upstream has gemma-4-31B-it as a VALIDATED hybrid
   correctness model, so the fix is possible and lawful.
8. **The mixed-geometry chunk-shrink bug (NEW, upstream's own gemma bug,
   recorded for the fork's chunk math).** Upstream's
   `test_engine_driven_mixed_geometry.py`: when groups have different
   block sizes, deriving the chunk from the first layer's block size
   silently stores a FRACTION of every chunk — "gemma-4 (five sliding
   groups at 32-token blocks, one global at 64) lost half of every chunk's
   KV: the tier stored 440.00 KiB/token where the model's own geometry
   says 880.00, and the retrieved KV decoded to garbage"; silent because
   128 was divisible by both 32 and 64. The upstream fix: chunk =
   blocks_in_chunk x LCM(all group block sizes), every group registers
   exactly that many tokens. FORK ACTION: the r396 chunk math asserts
   chunk % every group's tokens_per_block == 0 (upstream's
   `_validate_block_chunk_size_config` form); the r394 runner gains the
   assertion for the qwen4 lane (single attn block today -> holds
   trivially, but the gate form lands with the runner repair).

### CONTEXT (located, no fork action beyond what is already in flight)

9. **Upstream #4247's MP-corruption root chain is NOT our architecture**
   (no MP server, no FlashInfer, no `kv_cache_group_edits`, in-process
   path, torch-baseline transfers) — but its LESSONS transfer: the
   false-pass trap (item 5), the mixed-source corruption (item 6), the
   completion_tokens/max_tokens discriminator as the cleanest corruption
   tell (add to the churn-cell readouts), and the restart requirement
   (the L1 survives the process only cross-restart in MP mode; the fork's
   local_cpu-only store dies with the process — a future lane, out of
   scope as banked in r388b).
10. **The fork kit is now solely fork-owned.** Upstream v0.5.6 (the pinned
    base) is the LAST tag with the in-process `vllm_v1_adapter.py`
    (removed in v0.5.7; isolated 032e23da 2026-10-21; deleted 5b9db86f
    2026-11-06 "Remove in-tree InProcess implementation"). No upstream
    in-process fix will ever arrive; the upstream TEMPLATES live in the
    MP path (KVLayerGroupsManager + the object-group model) and are
    ported fork-native per the fork-model law (read-only extraction,
    provenance recorded).

## THE GEMMA FIX (the derived design — r396, fork kit, NO-GPU increment)

Root issue, three layers (all banked: cert17-era r108w wedge, the p628
gate text, this survey's wheel census):
- **Layer 1 — the kit's single-geometry assumption (upstream-inherited).**
  The 0.5.6 upstream V1 adapter and our fork kit derive ONE global
  num_kv_heads/head_size from `model_config.get_num_kv_heads()/
  get_head_size()` — the engine mixes groups. On the 0.30 wheel gemma-4-31b
  publishes per-layer specs: 50 sliding layers at head_dim 256 + 10 full
  layers at global_head_dim 512 (config.json: `head_dim 256`,
  `global_head_dim 512`; gemma4.py :591 "Gemma4 uses different head
  dimensions for sliding vs full attention", head_dim per layer_config).
  The wheel ALREADY solves the pool geometry natively:
  `platforms/interface.py:654 _align_heterogeneous_kv_block_size` bumps
  per-group block sizes until page sizes equalize and records each padded
  spec's `page_size_padded` (the recipe's sliding-32/full-16 law — E4B
  form; the exact values for 31b land at the leg), and the runner carries
  per-group `block_sizes` lists (gpu_model_runner.py :7279-7290).
- **Layer 2 — the p628 gate.** The uniform-row requirement across ALL
  attention layers is the wrong scope (correct fail-loud instinct, one
  group too wide): within a group the width IS uniform by construction.
- **Layer 3 — the r108w wedge beneath.** The old-wheel uniform pool at
  (60,2,1024,8,512) matched neither group; the first real store
  misaddressed the pool, fell into the stock-lmcache python fallback's
  blocking cross-device copy under `_lmc_store_lock`, both EngineCore
  MainThreads blocked, watchdog. A wrong-geometry store is a WEDGE, not
  an error — the gate exists to prevent exactly this, and stays (scoped
  per group).

The design (upstream-blueprinted object-group separation, ported
fork-native into the in-process kit):
1. **The walk (extends r389).** The per-layer classification buckets
   ATTENTION layers by a fork-form of upstream's `LayerGroupIdentity`:
   (num_kv_heads, head_size, block_size, dtype) per layer spec — the same
   fields upstream's `group_layers_by_identity` keys on (kv_size,
   num_heads, head_size, block_size, engine_group_idx, dtype, format,
   stride; the fork's in-process form drops format/stride — the
   torch-baseline transfer path). Dense models produce EXACTLY ONE
   identity -> the dense lane's certified path is byte-preserved (the
   r389/r390 preservation proof pattern, re-proven the same way).
2. **Per-group engines.** One LMCache engine per attention identity
   (`{ENGINE_NAME}-attn{g}`, the mamba-merge and qsa_idx precedents:
   the kit already builds and registers multiple engines with distinct
   geometries). Each engine's metadata carries ITS group's kv_shape
   (layer count, kv_heads, head_size, block_size); each register obeys
   the r390 three laws (structural states/width match, dtype-true row
   bytes, index-share block count) within its group.
3. **The store/retrieve set per group.** Each group stores/retrieves its
   own layers with its own row width (the proven per-engine transfer —
   the r43 TWO_HS module handles a uniform-geometry engine correctly).
   The failure-propagation consistency laws extend per group: any group's
   store failure drops the request's stores in EVERY group (no partial
   prefix ever banked — the r390 invariant generalized).
4. **The chunk law (upstream's mixed-geometry fix).** One shared chunk
   across all engines; chunk % every group's tokens_per_block == 0
   asserted fail-loud at boot (upstream's validation form + the LCM
   sizing so no group ever stores a fraction of a chunk — the 440 vs
   880 KiB/token bug cannot fire).
5. **The p628 gate repurposed.** Uniform row width enforced WITHIN each
   identity group (always true by construction at boot; the gate fires
   only on a walk defect — the fail-loud scope shrinks to the true
   invariant). The boot refusal for two-head-size hybrids is REMOVED
   (the directive); the gate's raise text and the r108w provenance stay.
6. **The sliding-window semantics.** The sliding group's rows are stored
   as-is; vLLM itself evicts blocks beyond the window (the runner's
   common-prefix capping; the wheel's SlidingWindowSpec carries the
   window). The correctness readout is the leg's, not the store's:
   the churn-cell score match + the byte-identity windows per the r384
   determinism law. Upstream's XPU CI precedent: `hma_swa_correctness`
   (gemma-3-270m, CHUNK 64 < window 512 to exercise multi-chunk SWA
   lookup, `VLLM_KV_LOAD_FAILURE_POLICY=fail`).
7. **The gemma leg (r397-class, after the p74k build).** First-ever
   ARC_LMC=1 gemma boot under the fixed kit: the gemma skin law (own
   template/parsers, SKIN assertion every boot), the boot capture points
   (the per-group engines built, the per-group registers, the chunk LCM
   line, the p628 per-group pass), then the churn-cell gate + the
   acceptance/determinism windows. The cert-cut precondition gains the
   gemma LMC lane once green (every later cut enumerates it).

## THE WHEEL CENSUS (run 2 GREEN; run 1 honest RED — the entrypoint law)

Run 1 (r395, md5 5f53830c): every docker-run arm died inside the image
ENTRYPOINT (oneAPI setvars auto-init -> a vllm import -> the known libsycl
`urDeviceWaitExp` symbol death) — the transient-probe law's named trap;
run1_red/ preserved verbatim (Q0 host-side was GREEN). Run 2 (r395b, md5
84a0fbc1, `--entrypoint /bin/bash` on every docker run): GREEN, all
eight captures. Key answers (census/q*.txt):
- q00: the staged gemma4-31b config — `head_dim 256` / `global_head_dim
  512`, layer_types sliding_attention x 50 (+ 10 global), sliding_window
  (value in the file), hidden 5376. The models root also holds
  gemma4-31b-it and gemma4-31b-mxfp8fp8kv (the quant-parity lanes).
- q02/q03: the 0.30 spec classes — FullAttentionSpec / SlidingWindowSpec
  (both AttentionSpec subclasses carrying num_kv_heads, head_size,
  head_size_v, page_size_padded), MLAAttentionSpec SUBCLASSES
  FullAttentionSpec (the r389 subclass-trap re-confirmed), and
  `_align_heterogeneous_kv_block_size` (interface.py :654) — the
  per-group block-size bump + page_size_padded law, quoted verbatim in
  the census file.
- q05/q06: the p74j image's installed kit = the r391 kit (adapter md5
  f080d912; the r393 fix is NOT in the image yet — the p74k build
  carries it, kit md5 886a2f89 at the r393 commit); the p628 gate text
  verbatim; the kit md5 census (5 files; lmc_twohs_transfer.py =
  the r43 module, tree-identical).
- q07: the runner's per-group block_sizes lists (:7279-7290) + the
  per-layer spec lookup through the wrapper (:7089).

## THE EXTERNAL EVIDENCE (upstream clone at C:\Projects\lmcache-upstream)

Clone: full refs, blob-filtered, READ-ONLY (the fork-model law: never a
donor remote, never merged from; extraction with provenance only). HEAD
cf5f3930. Banked files under external/upstream/ with the commit
provenance in upstream_head_commit.txt:
- `kv_cache_groups.py` — the registration-side grouping (wrapper unwrap,
  scratch/per-request-state detection, tokens-per-block under DCP).
- `kv_layer_groups.py` — the KVLayerGroupsManager: LayerGroupIdentity,
  group_layers_by_identity, _detect_object_groups ((recurrent,
  sw_size_chunks) bucketing; extras sort last), _validate_block_chunk_
  size_config (the chunk divisibility laws + the compressed INFO line).
- `test_engine_driven_mixed_geometry.py` — the mixed-geometry LCM fix
  test (the 440-vs-880 KiB/token gemma halving).
- `hma-lm-eval.sh` — the upstream correctness procedure (store -> reset
  local APC only -> retrieve -> score match + non-vacuous asserts;
  gemma-4-31B-it as THE model; SEPARATE_OBJECT_GROUPS explicit).
- `pipeline.yml` — the XPU multiprocess CI lanes (hma_swa_correctness on
  gemma-3; hma_kda_mla on kimi-linear; the GDN 544->576 XPU rounding
  note; 1- and 2-XPU pods).
- `vllm_v1_adapter_v0.5.6.py` — the kit's pristine upstream base (the
  r388b census compared the installed wheel's form; this banks the tag's
  form for provenance).
- Docs/issues read this survey (URLs, not re-banked — the key excerpts
  are quoted in this VERDICT and the ledger items): the hybrid-models
  doc (docs.lmcache.ai/mp/hybrid_models.html — the validated table incl.
  Gemma 4 and Qwen3.8-Flash-Next; object-group separation; mamba align
  requirement; the reset_prefix_cache verification procedure), the
  Gemma 4 recipe (docs.lmcache.ai/recipes/gemma4.html — the validated
  commands, the MTP-via-assistant-checkpoint + TRITON_ATTN requirement,
  the heterogeneous-block-size caveat, cross-layer KV sharing), issue
  #3106 (the MemoryObj single-shape root + the ~8 single-shape callers
  + the gemma-4-31B-it-FP8-block group table 16x256 / 4x512), issue
  #4247 (the MP corruption saga: the subpaged-attention-view ndim gate,
  the four-arm ladder, the ext>0 open case, the false-pass traps, the
  MTP multi-step corruption -> upstream #4984).

## HYGIENE

Born-CLEAN: read-only research bank (no serve logs, no engine lines, no
host-address classes — the census tools run ON the rig and carry no
address; the W14 health check is 127.0.0.1). No redaction pass owed.
leak_sweep clean at bank time; both as-run census tools banked
byte-exact (r395 5f53830c, r395b 84a0fbc1), both tarballs md5-verified
both sides in SEPARATE ssh calls (run1 ba84a5d4, run2 6fc648bd).

## VERDICT

**GREEN** — the master survey delivers the owner directive's demands:
every located root issue is in ONE ledger with its state (four fixed and
proven, four owed with derived fix paths, two context items), the gemma
root issue is located three layers deep with the fix design derived
(per-identity attention groups — the upstream object-group blueprint
ported fork-native), and the validation program is fully specified
(r394 with the NEW mixed-source arm + the LCM assertion; the dense
churn-cell; the gemma leg under the skin law). NEXT: r396 the gemma fix
(NO-GPU kit increment), then the p74k converged build (r393 + r396),
then r394 re-leg + the dense churn-cell + the gemma LMC leg, then the
multimodal + compile rungs, then P7.8/P7.9 (the WIDENED cert precondition
now + the gemma LMC lane once green)/P7.10.
