# R387 VERDICT — GREEN (the P7.7b LMCache interop pre-leg survey)

**Class**: the r382/r385 read-only research leg — NO GPU allocation, NO serve,
NO engine boot, W14 untouched throughout (docker-run cat/grep reads over the
pinned p74i wheel + the staged checkpoint host files, zero python execution,
the r379 law). The design for the FIRST-EVER qwen4 LMCache boot derived
entirely from recorded values BEFORE any GPU spend.

## The honest run record (three legs + the closing captures)

1. **Run 1 RED GATE_FAIL=2, preserved verbatim** (`run1_red/` + `logs/run1_red_leg.log`):
   the instrument defect — the kv_cache_utils capture hardcoded
   `$SP/vllm/v1/kv_cache_utils.py`, but the 0.30 wheel holds the module at
   `vllm/v1/core/kv_cache_utils.py` (the r383-banked warning's logger name
   shows only the basename). The capture came back empty; the dependent gate
   failed and an empty-file integer test printed its own shell warning.
   **The repair**: locate-by-content — `grep -rln '<the r383-banked warning
   bytes>' --include=kv_cache_utils.py` (the r385 T0 pattern), never a
   hardcoded path. Run 1 banked as `p77_r387_lmcsurvey_run1_red/` before
   run 2 wrote a single byte.
2. **Run 2 GREEN** (`R387_LMCSURVEY_DONE 2026-12-08T16:33:26Z LEG_RC=0`): the
   7-question survey, all instruments green. Its own recorded defect: the Q3
   HMA capture took the `__pycache__/factory.cpython-312.pyc` (binary noise)
   — the follow-up captured the `.py` source instead.
3. **The r387b follow-up GREEN** (`R387B_FOLLOWUP_DONE 2026-12-08T16:35:00Z`):
   Q8-Q12 (the questions the main survey OPENED). Its own recorded defect:
   the Q9 "interface align" capture read `vllm/v1/kv_cache_interface.py`
   :925-975 instead of `platforms/interface.py` — an unexpected gain (the
   `SlidingWindowMLASpec`/`KpoolTailSpec` class census, the idx-family spec
   classes) but NOT the padding sites.
4. **The closing captures** (the same session, three docker-run reads into
   the bank): `fu_platform_padding.txt` (platforms/interface.py:905-985),
   `fu_mamba_abstract.txt` (model_executor/layers/mamba/abstract.py:30-110),
   `fu_padded_sites.txt` (the wheel-wide `mamba_page_size_padded` census) —
   the three links that closed the mamba-geometry chain (Q9's true answer).

## The findings (every value from banked bytes)

- **Q1 the installed surface**: lmcache `0.5.6+arc1` on p74i; ALL SEVEN kit
  file md5s byte-identical between the image and the fork tree
  (`kit_md5.txt` — the kit last changed at r253, byte-identity the
  expectation, now PROVEN on the image the serve leg will boot).
- **Q2 the group assembly**: `kv_cache_utils.py` lives at `vllm/v1/core/`
  (2882 lines); the r383-banked `:2206` draft-group warning site present on
  the pinned wheel; the KVCacheTensor assembly groups layers by spec with
  per-spec strides (`layers_by_spec` + `compute_layout_strides`).
- **Q3 the spec classes**: the qwen4 QSA attention owner publishes
  **FullAttentionSpec** (`amd/qsa.py:319`, "FullAttentionSpec backend used
  by the merged QSA owner") — covered by the kit's attn-name walk; the QSA
  idx cache publishes **MLAAttentionSpec** (`qsa_cache.py:867`, the r373
  pin re-proven at the publish site) — INVISIBLE to the kit's
  Mamba/Full/Sliding classification: it can never enter the uniform-row
  census nor the mamba merge. ONE attn row width for the whole model (the
  r383-banked warmup: `load head=256 nqh=8 nkvh=1 page=1152`) — the
  gemma4 two-head-SIZE structural refusal does NOT apply.
- **Q4 the factory HMA gate**: `factory.py:55-56`
  `hma_enabled = not config.scheduler_config.disable_hybrid_kv_cache_manager;
  if hma_enabled and not cls.supports_hma_config(kv_transfer_config): raise` —
  the qwen4 lane boots HMA-enabled (hybrid KV manager); the fork's
  `lmcache_hma_connector` declares support (the p41b port; the dense lane
  runs this exact gate green, certified).
- **Q5/Q11 the mamba engine surface**: the wheel's own
  `lmcache/integration/vllm/vllm_v1_adapter.py:910` consumes
  `mamba_pool_ratio` from extra_config; `lmcache/v1/kv_layer_groups.py`
  captured (497 lines); the kit's mamba branch (fork
  `lmcint/vllm_v1_adapter.py:1316-1393`) merges uniform-geometry mamba
  groups into ONE mamba engine and forces chunk-size to mamba
  tokens_per_page.
- **Q6/Q12 the register input**: `gpu_model_runner.py:7474`
  `kv_transfer_group.register_kv_caches(kv_caches)` — the dict from
  `initialize_kv_caches`; the dense-lane record form:
  "Hybrid register_kv_caches: 17 attn tensors (engine expects 17 layers)".
- **Q7 the layer census**: `num_hidden_layers: 40` (the r384 pin re-proven;
  the second `1` is the draft's mtp block — the r382 finding),
  `head_dim: 256`, layer_types = **10 full_attention + 30 linear_attention**
  (+1 draft full_attention riding index-share per the r383 `:2206` warning).
- **Q8 the TWO mamba spec classes**: GDN layers
  `MambaSpec(shapes=get_gdn_mamba_state_shape_from_config(...), dtypes=...,
  block_size=-1)`; the PLE short_conv layer
  `MambaSpec(shapes=get_ple_mamba_state_shape_from_config(...), dtypes=...,
  block_size=-1, tp_replicated=True)`; the wheel docstring: "The PLE layer
  uses a separate short_conv MambaSpec whose page_size_bytes may exceed the
  GDN spec; callers should take the maximum."
- **Q9 THE LOAD-BEARING ANSWER — the max->pad->inject chain** (the open
  question this survey existed to answer: whether the two mamba spec
  classes reach the kit's walk with DIFFERING geometry and trip its
  "Mamba groups with differing page geometry are not supported" raise):
  1. `platforms/interface.py:868-875` — the explicit comment "Qwen4Exp has
     multiple Mamba state layouts with different sizes" ->
     `mamba_page_size = max(spec.page_size_bytes for spec in
     model_cls.get_mamba_specs_from_config(vllm_config))` — ONE scalar for
     the whole mamba side.
  2. align mode: `cache_config.mamba_block_size = cache_config.block_size`
     (:930-931).
  3. The padding: `cache_config.mamba_page_size_padded = attn_page_size`
     (:950-953) — the r383-banked "Padding mamba page size by 2.86% to
     ensure that mamba page size and attention page size are exactly
     equal" line fires ONCE for the whole mamba side.
  4. THE INJECTION: `model_executor/layers/mamba/abstract.py:69-70` — EVERY
     mamba layer's own `get_kv_cache_spec` passes
     `page_size_padded = cache_config.mamba_page_size_padded` into its
     MambaSpec, and `MambaSpec.page_size_bytes` returns the padded scalar
     when set (asserting it covers the native size — guaranteed, the
     scalar is the MAX).
  => GDN and PLE both publish page_size_bytes = the padded attention page
  (1152 banked r383) and the same block_size — **IDENTICAL page geometry at
  the kit's walk. The merge raise CANNOT fire on qwen4.** The two-layout
  "problem" is solved natively by the wheel (max -> pad -> inject), not a
  qwen4-vs-kit conflict. The kit's own comment anticipates the group SPLIT
  ("Uniform-page-size grouping may split the recurrent layers across
  several groups with identical specs. Merge them into one logical mamba
  engine") — built for exactly this shape.
  - Corroborating sites: `platforms/xpu.py:420-435` (the XPU platform's
    own re-pad of `mamba_page_size_padded` — the arc page math),
    `platforms/interface.py:742-764` (the shared_page normalization).
- **Q10 the factory source** banked clean (248 lines, the `.py` — the
  run-2 `.pyc` capture defect repaired).

## THE DERIVED P7.7b SERVE-LEG DESIGN (zero fork edits)

- **Cell A**: the champion env posture (the r370-established fp8 main-KV +
  the r372-established fp8 idx + the PLE 15 GiB tier + mamba align + topk
  fused) + the r383 spec flags (ARC_SPEC=3 ARC_SPEC_INDEX_SHARE=1) + the
  r386 fused draft loop (IEXP_W13B=1) + the r386 graph posture
  (VLLM_XPU_ENABLE_XPU_GRAPH=1 + cudagraph_mode FULL_DECODE_ONLY + the r26
  107-size ladder + --compilation-config mode:none) + **ARC_LMC=1** (the
  serve script's model-agnostic LMC block: the certified 10-var
  LMCACHE_* chain + the kv-transfer-config JSON with mamba_pool_ratio 2).
- **Cell B**: the r386 cell-A posture VERBATIM (LMC-off) — the A/B isolation
  for the pool delta and the acceptance band.
- **The expected register census at the kit walk**: 10 attn tensors (the 10
  QSA layers, merged hd256 5-D views), 30 mamba tensors -> ONE merged
  mamba engine, 0 idx-cache tensors visible (MLAAttentionSpec outside the
  classification), 0 draft tensors (the `:2206` warning, r383-banked).

## The capture points (named BEFORE the serve leg — the telemetry law)

1. The kit register lines: "Registering KV caches" + "Hybrid
   register_kv_caches: 10 attn tensors (engine expects 10 layers)".
2. The mamba engine merge construction + the chunk-size forcing lines; the
   "differing page geometry" raise ABSENT (pass-by-absence + construction
   present).
3. The P628 uniform-row gate NOT firing (pass-by-absence).
4. The pool delta vs the r386 323,205 (the LMC memory cost: mamba_pool_ratio
   2 + the storage backend).
5. The acceptance windows in the r383 band both cells (the r384
   determinism law: in-band acceptance = the W13b closure's correctness
   proof).
6. The W13b armed banner + the capture census holding under LMC (the r386
   posture).
7. The LMC warm re-hit integrity: a second identical prompt retrieving
   from cache with byte-identical output (the N2/N4-class law).
8. Hygiene: zero oom/kernel-fault/traceback; the process-environ census
   ARC_LMC=1 + IEXP_W13B=1 + VLLM_XPU_ENABLE_XPU_GRAPH=1 across the serve
   processes.

## Hygiene

A pure read-only survey: no serve logs, no engine lines, no host addresses
(the docker-run reads reference wheel paths only) — the bank born-CLEAN,
no redaction pass owed. The tarball md5 `ee1b49e3855e5ba38d2c79335fbd20db`
verified both sides in SEPARATE ssh calls. The two as-run tools banked
byte-identical (`0a3aec10e232697c6466fc1cb412e652` the repaired survey,
`b60a691965799d3e230632ab1c0a9fc4` the follow-up). W14 untouched
throughout (read-only docker-run against the p74i image; radiance-test
never stopped).

NEXT: the P7.7b LMCache serve leg — cell A the derived posture with
ARC_LMC=1 on the UNCHANGED p74i image, cell B the r386 posture verbatim,
the eight capture points above.
