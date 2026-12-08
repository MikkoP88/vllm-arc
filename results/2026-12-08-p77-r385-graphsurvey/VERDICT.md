# VERDICT — P7.7 r385: the spec+graph lane pre-leg survey GREEN — the P7.7 serve-leg design DERIVED from recorded values (the r382 survey class: a pure read-only research leg, NO GPU, NO serve, NO engine boot, W14 untouched; docker-run cat/grep over the pinned p74i wheel only, zero python execution — immune to the arc image's .pth torch auto-import, the r379 law)

Leg class: research (bank-only). Image UNCHANGED `vllm-arc:v0.30.0-b70-p74i`.
Runs (the honest four-run instrument record, r382/r383 class):

| run | tool | verdict |
|---|---|---|
| A (2026-12-08T11:18:04Z) | r385_graph_survey_run.sh | GREEN — R385_SURVEY_DONE, R385_FALLBACK_SITE_OK + R385_SUPPORTFLAG_READ_OK + R385_W13B_SYMBOLS_OK |
| B run 1 (11:27:56Z) | r385b_graph_survey_followup.sh | RED on its OWN instrument — the `[ -gt 100 ]` threshold tripped on a SUCCESSFUL 71-line capture (the wheel's autoregressive/cudagraph_utils.py is a thin subclass; the machinery lives in the parent). Every run-B capture SUCCEEDED and stays banked verbatim; the gates after the threshold never ran (honest cascade). Preserved verbatim: followup_run1_red.txt |
| B run 2 (14:47:10Z) | r385b2_parent_capture.sh | GREEN — R385B2_FOLLOWUP2_DONE: the parent captured (1026 lines, all machinery symbols) + the run-1 captures re-verified |
| C (14:48:45Z) | r385b3_cgsupport_probe.sh | GREEN — R385B3_FOLLOWUP3_DONE: the cg-support declaration surface recorded |

All 52 capture files banked with EMPTY .err sides (clean docker-run captures).
The bank born-CLEAN: zero host addresses by construction (cat/grep captures of wheel
source; no serve logs, the mq_connect_ip / uvicorn classes cannot arise).

## Q1 — the speculator's fused path (speculator.py, 1006 lines, banked whole)

- `_configure_fused_multi_step_decode` (:101-126): k==1 → False;
  `advance_draft_positions` False (Gemma4 MTP class) → True unconditionally;
  else (standard MTP — this lane, True at r383) requires EVERY attn group's
  builder `supports_draft_decode_metadata_update`; any missing → the :120
  fallback warning (the r383-banked line) + `use_fused_multi_step_decode=False`.
- Dispatch (:376-390): `decode_fn = _fused_multi_step_decode if
  use_fused_multi_step_decode else _multi_step_decode`.
- The fused loop `_generate_fused_drafts` (:605-645): attn metadata built ONCE
  (step 1, `_build_uniform_attn_metadata`), then per draft step:
  `_generate_draft` + `attn_group.update_draft_decode_metadata(attn_metadata)`
  — NO host metadata rebuild between steps. Under `cg_mode == FULL` the whole
  loop is ONE captured graph (`decode_cudagraph_manager.run_fullgraph(batch_desc)`
  :593-596) and the per-step update hooks fire INSIDE the replay.
- The fallback `_multi_step_decode` (:508-555): per-step `compute_slot_mappings`
  + `_build_uniform_attn_metadata` (every step when `advance_draft_positions`
  is True) — the r383-banked posture, the W13a v2 finding's ~81% draft share.
- The capture (:150-201): "Capturing model for speculator..." (:151) → prefill
  manager capture ("Capturing prefill CUDA graphs") → `decode_fn = (
  _generate_fused_drafts if use_fused_multi_step_decode else _generate_draft)`
  captured by the decode manager ("Capturing decode CUDA graphs"). A k==1
  speculator returns after the prefill capture (:180-182).
- Managers (:127-141): prefill manager gets the caller's mode with
  `num_speculative_steps + 1` buffers; the decode manager: `decode_mode() ==
  FULL → FULL_DECODE_ONLY, else NONE` ("PIECEWISE cudagraphs are not supported
  for draft decodes" — the fork's speculator_full_capture.py coercion patch
  composes BEFORE this, PIECEWISE-family → FULL, the defect-a law).

## Q2 — the XPU graph gate + the runner surface

- `XPUPlatform.check_and_update_config` (platforms/xpu.py :284-, banked as
  gf_vllm_platforms_xpu.txt): `supports_xpu_graph()` False → NONE;
  `!envs.VLLM_XPU_ENABLE_XPU_GRAPH` → NONE + the :303 warning (the line banked
  in every eager champion lane — r370/r372/r383); else the :309 warning "XPU
  Graph support is experimental and currently only supports single-GPU
  execution" — A WARNING ONLY, never a gate: TP2 proceeds. The TP2 proof is
  the dense lane's banked record (r26: mode_in=FULL_DECODE_ONLY at TP2, 27
  decode sizes captured, pos1 0.9122 GREEN).
- The boot order (model_runner.py, 2345 lines banked): :705
  `resolve_cudagraph_mode_and_sizes(attn_cg_support.min_cg_support, ...)`
  → :719 ModelCudaGraphManager (the TARGET's decode manager) → :742
  `speculator.init_cudagraph_manager(cudagraph_mode)` (the SAME resolved
  mode) → at capture time :1001 `capture_decoder =
  self.cudagraph_manager.needs_capture()`; :1009 if the target needs no
  capture the block returns 0 early with "to enable decoder capture, ensure
  `cudagraph_mode` is not `NONE`" → **THE CELL-C LAW: `speculator.capture()`
  (:1045, under `use_workspace_lane(self._draft_workspace_lane)`) runs ONLY
  when the TARGET's graphs captured — target NONE = the speculator graphs
  never exist. The spec+graph posture is all-or-nothing through the env flag.**
- The parent machinery (v1/worker/gpu/cudagraph_utils.py, 1026 lines banked):
  `CudaGraphManager.__init__` :141 — `use_breakable_cg =
  is_breakable_cudagraph_enabled() and cudagraph_mode.has_piecewise_cudagraphs()`
  (False on the FULL_DECODE_ONLY posture: no piecewise phase → the breakable
  path never engages); the shared pool `current_platform.get_global_graph_pool()`
  (the fork's graph_exec_doublebuffer patch composes here); `capture()` :398
  — PIECEWISE first then FULL, warmup OUTSIDE the graph, capture inside
  `with torch.cuda.graph(graph, self.pool, stream=self._capture_stream(desc))`;
  `run_fullgraph` :529 — `get_offloader().sync_prev_onload()` +
  `graphs[desc].replay()`.
- The enum (config/compilation.py, 1599 lines banked):
  `CUDAGraphMode.FULL_DECODE_ONLY = (FULL, NONE)` :62 — decode FULL, prefill
  NONE (the target PREFILL stays eager — the r364-lawful eager prefill
  posture intact); `decode_mode()` :65.

## Q3 — the W13B vehicle's symbol surface + THE LOAD-BEARING cg-support answer

- `QSAMetadataBuilder` (models/qwen4_exp/common/qsa_cache.py :599, banked
  whole): the fork's patch target PRESENT;
  `_cudagraph_support = AttentionCGSupport.UNIFORM_BATCH` :602 — the
  declaration is ALREADY the spec-decode class (the enum docstring at
  backend.py:564-572: UNIFORM_BATCH = 2, "can be used for spec-decode, i.e.
  'decodes' are 1 + num_speculative_tokens").
- `_build_qsa_metadata_kernel` + its launch-argument surface present (the
  T1 gate R385_W13B_SYMBOLS_OK; the launch signature matches the fork's
  relaunch closure argument-for-argument).
- `QSAStateBackend.get_name()` :741 = "QWEN4_EXP_EXP_QSA_STATE" — the exact
  name the r383 fallback warning carried.
- The flag census (sf_* files + the b3 probe): base default
  `supports_draft_decode_metadata_update: bool = False` (backend.py:591),
  delegated at worker/utils.py:319-320. The wheel declares True in exactly
  TWO builders: `TritonAttentionMetadataBuilder`
  (triton_attn.py:102 — "Step-dependent fields reference persistent input
  buffers directly", `_cudagraph_support = ALWAYS` :101) and the MLA
  sparse_swa builder (:418). gdn_attn (:84) and mamba_attn (:93) declare
  UNIFORM_BATCH but NOT the update flag. The r383 warning named exactly ONE
  unsupported backend → the qwen4 composite's full-attention group rides
  TritonAttentionMetadataBuilder (True) and ONLY the QSA state group blocks
  the fused path. **With IEXP_W13B=1 the QSAMetadataBuilder patch empties
  the unsupported set → use_fused_multi_step_decode=True.**
- **The mode-resolution answer (b3): `attn_cg_support` is the MIN over the
  model's builders, narrowed at model_runner.py:645. The qwen4 composite
  min = UNIFORM_BATCH (QSA :602) — ABOVE the FULL-decode requirement
  (UNIFORM_SINGLE_TOKEN_DECODE = 1); FULL_DECODE_ONLY's mixed_mode() is not
  FULL so the ALWAYS check does not trip. `resolve_cudagraph_mode_and_sizes`
  (compilation.py:1382-) does NOT downgrade the posture. The r383 leg never
  exercised this (the env flag off → mode=None → the :1397 early-return to
  NONE); the spec+graph cell A resolves it for the first time — with the
  recorded declaration, the expectation is FULL_DECODE_ONLY SURVIVES.**

## Q4 — the graph-cache hash surface

Banked at r382 (wheel_speculative_src.txt :635-642): `SpeculativeConfig.
compute_hash` carries the mtp + `index_share_for_mtp_iteration` factor — the
graph/compile artifact caches key the spec posture separately from spec-off;
the champion `cache_dir=''` means no persistent cache is involved. No further
action; the factor's only consequence is in-memory key separation (no
cross-posture collision possible).

## THE DERIVED P7.7 SPEC+GRAPH SERVE-LEG DESIGN

- **Zero fork edits.** The vehicle is in-tree:
  `IEXP_W13B=1` → `draft_quant.py:maybe_arm_draft_mxfp4` (the
  Qwen4ExpMTP.load_weights seam, mtp.py:496) → `_install_fused_draft()`:
  QSAMetadataBuilder declares `supports_draft_decode_metadata_update = True`
  + the per-metadata relaunch closure (the frozen `_build_qsa_metadata_kernel`
  launch re-fired over the persistent buffers) + the armed banner
  "W13b fused draft decode armed: ... speculator will fuse the k-step draft
  loop into one FULL graph [IEXP_W13B=1]". The arm is INDEPENDENT of the
  r384-closed W13 (draft mxfp4) — separate `if _W13B:` branch (:558-564).
- **The serve-script delta** (the r383 delta class, a NEW knob on the r372
  champion build which has NO --compilation-config): an env-gated
  `--compilation-config '{"mode":"none","cudagraph_mode":"FULL_DECODE_ONLY",
  "cudagraph_capture_sizes":[...]}'` + `VLLM_XPU_ENABLE_XPU_GRAPH=1` in the
  env posture. `mode` stays `none` — the r24/p32 compile law (compile kills
  acceptance, two falsifications) is NOT reopened: capture-replay is a
  different mechanism (kernels unchanged; the r26 dense-lane proof pos1
  0.9122 under FULL graphs), and the sizes list is the r26 banked 107-size
  decode ladder (cudagraph_capture_sizes [1..16,20..64,65..320] — covers the
  spec target-decode width num_reqs*(k+1) ≤ 256 at max_num_seqs=64).
- **The cell posture**: champion env + the r383 spec flags
  (ARC_SPEC=3 + ARC_SPEC_INDEX_SHARE=1, the composed recipe CLI unchanged)
  + IEXP_W13B=1 + VLLM_XPU_ENABLE_XPU_GRAPH=1 + the FULL_DECODE_ONLY
  compilation-config. Cell B = the r383 spec posture VERBATIM (graphs off)
  — the A/B axis isolates the graph cost + the fused-vs-fallback draft cost.
- **The capture points, named BEFORE the leg (the end-to-end telemetry law)**:
  1. The ArcXpuPlatform posture line: `cudagraph_mode=FULL_DECODE_ONLY
     ... (VLLM_XPU_ENABLE_XPU_GRAPH=True)` — the resolution SURVIVED proof.
  2. The W13b armed banner x2 TP ranks (the install proof).
  3. "Capturing model for speculator..." + the two capture progress bars +
     the captured-sizes census (the p33 probe class).
  4. The :120 fallback warning ABSENT (the fused path taken — its absence
     IS the gate; its presence = the W13B arm failed = RED).
  5. The acceptance windows in the r383 band (mean 2.45-2.67, pos1
     0.818-0.884; the r384 determinism finding: single-run A/Bs suffice,
     both r383 runs identical at every position). A drop = the wrong-logits
     family = RED (the r24/p32 signature: pos1 collapse).
  6. THE FIXED-RESIDUE CAPTURE POINT (the r384-named split): the graph pools
     now allocate (the shared pool + the target/speculator captures) — a NEW
     memory consumer the 0.63 GiB unattributed residue must be re-split
     against; the pool A/B (cell A vs cell B) measures it.
  7. THE TIMED FACE (the r384-named unmeasured axis): acceptance → wall-clock
     — the fused graph's step-wall A/B vs the r383 fallback posture (the
     P7.8 battery member; NOT a this-leg gate — the capture points 1-6 are).
- **The honest risks named BEFORE the leg**: (a) the W13B closure's
  capture-path proof is the leg itself — the metadata built at capture time
  must carry the relaunch closure for the REPLAYED graph (the fork's `_build`
  wrapper attaches per-metadata; the wheel's `build_for_cudagraph_capture`
  inherits `build()`, so the wrapper composes — but the proof is the replay);
  (b) the draft KV groups during capture (the r383 banked
  kv_cache_utils.py:2206 warning class); (c) XPU-graph memory: pools +
  107 sizes × (target + speculator prefill + speculator decode) — capture
  point 6 splits it; (d) the first-request warmup order (the
  first_request_warmup patch composes with the speculator's dummy runs).

## Hygiene

- W14 untouched the whole leg (read-only docker-run; verified healthy before
  and at close-out — health-200, the qwen3.8-flashnext identity).
- The tarball md5 verified both sides in SEPARATE ssh calls (the ship-race
  law); the as-run tools banked byte-exact (the r380 convention).
- No secrets, no host addresses in any banked byte (leak_sweep at bank time).

NEXT: the r386 spec+graph SERVE leg — the derived posture (champion +
ARC_SPEC=3 + ARC_SPEC_INDEX_SHARE=1 + IEXP_W13B=1 + VLLM_XPU_ENABLE_XPU_GRAPH=1
+ the FULL_DECODE_ONLY compilation-config) on the UNCHANGED p74i image, the
serve-script delta the r383 class (backup + md5 + bash -n + the default-
identical proof), then the boot + the capture points 1-7, then P7.7b LMCache.
