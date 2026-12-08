# r382 — the P7.7 MTP k=3 pre-leg survey (read-only research, GREEN at run 4)

**VERDICT: GREEN** — `R382_SURVEY_DONE 2026-12-08T05:08:34Z`, `LEG_RC=0`, zero
FAIL/GATE_FAIL lines. A pure read-only leg (NO GPU allocation, NO serve, NO
engine boot, W14 untouched — the r378/r379 research class) that answers all
four P7.7 design questions from recorded values BEFORE any serve spend, on
the UNCHANGED p74i image (`sha256:d0d649933f5c880e2d997bce6378356f968e6a86b26069905e0b83965776843c`)
and the staged FP8 checkpoint (`/models/qwen4-35b-a3b-fp8`, 33 shards).

## The four questions, answered

**Q2 — the recipe's field: PRESENT.** The pinned wheel (vllm 0.30.0) carries
`index_share_for_mtp_iteration: bool | None = None` at
`vllm/config/speculative.py:430` (T1 source capture, 1966 lines, 8 hits),
the live pydantic census says `R382_SPEC_HAS_INDEX_SHARE True`, and the
exact recipe command shape constructs with it:
`R382_SPEC_BUILT_OK` + `R382_SPEC_INDEX_SHARE True` under
`method="mtp", num_speculative_tokens=3, index_share_for_mtp_iteration=True`,
tp=2. The plain form (no index_share) also builds (`R382_SPEC_PLAIN_BUILT_OK`).
The post-init override (`:1555-1561`) enforces `method='mtp'` and writes the
value into the draft's hf_config; the draft-cache-hash factors include it
(`:635-639` — the compile/graph cache keys on it).

**Q3 — the draft architecture: `['Qwen4ExpMTP']` — EXACTLY this fork's own
registered class.** The live construction records
`R382_DRAFT_ARCH ['Qwen4ExpMTP']`, `R382_DRAFT_MODEL_TYPE qwen4_exp_mtp`,
`R382_DRAFT_QUANT fp8`. The wheel's mtp-resolution branch
(`speculative.py:832-850`, banked byte-exact) fires on
`model_type in {"qwen4_exp", "qwen4_exp_text"}` — the fork's qwen4_moe_config
adapter rewrites the composite checkpoint's `qwen4_moe` to `qwen4_exp`
(proven live: `R382_TARGET_MODEL_TYPE qwen4_exp` on
`R382_TARGET_ARCH ['Qwen4MoeForConditionalGeneration']`), so the chain
composes: checkpoint `qwen4_moe` → adapter → `qwen4_exp` → mtp branch →
`qwen4_exp_mtp` + `architectures ["Qwen4ExpMTP"]`. `Qwen4ExpMTP` is
registered by this fork's `register_model()` to
`vllm_gaudi.xpu.qwen4.mtp:Qwen4ExpMTP` (the P7.2 radiance-donor draft
implementation already in-tree). The branch derives
`n_predict = text_config.mtp_num_hidden_layers` (=1),
`share_mtp_indices = text_config.index_share_for_mtp_iteration` (default
False), and `hc_mult = int(text_config.hc_count)` (the 4-stream HC feedback —
matching the draft's `[4, 8192]` HC tensors).

**Q1 — the draft weights: ALL PRESENT in the staged FP8 checkpoint, 1-layer
draft, experts checkpoint block-fp8.** The T3 safetensors-header census
(host stdlib, 33 shards):

- `R382_MTP_TENSOR_COUNT 1565` (`R382_MTP_LAYER_IDX [0]` — the 1-layer draft),
  distributed 1542 in shard 31 / 9 in shard 32 / 14 in shard 33.
- The per-family census closes exactly:
  `mtp.layers.0.mlp 1541` = 256 experts x 6 (3 weights + 3 `weight_scale_inv`)
  + shared_expert 3 + `mlp.gate` 1 + `shared_expert_gate` 1;
  `mtp.layers.0.self_attn 9` (q/k/v/o + q_norm + k_norm + the QSA indexer's
  `index_qk_proj` + its q/k layernorms — the draft layer is a full-attention
  layer WITH the indexer); `attn_hyper_connection 4` + `mlp_hyper_connection 4`
  (block_inject/input_mix_down/input_mix_up/hc_norm); plus 7 mtp-level
  tensors (`fc_embedding` [2048,2048], `fc_hidden` [2048,2048],
  `pre_fc_norm_embedding` [2048], `pre_fc_norm_hidden` [8192], the
  hyper_connection_mixer trio). 1541+9+4+4+7 = 1565.
- Quant posture: `R382_MTP_SCALE_COUNT 768` = 256 experts x 3 projections,
  F32 `[4,16]`/`[16,4]` = the [128,128] block-fp8 shape on [512,2048]/
  [2048,512] expert weights — the draft's experts arrive in the SAME
  checkpoint block-fp8 posture as the target's. The NON-expert draft modules
  stay BF16 via exactly the 20 mtp entries of `modules_to_not_convert`
  (809 total): `mtp.fc_embedding`, `mtp.fc_hidden`, the
  `hyper_connection_mixer` pair, the per-layer attn/HC families, the
  shared_expert trio + gate, the shared_expert_gate, and the draft self_attn
  (q/k/v/o + the indexer proj).
- Head question: `R382_SHARED_HEAD_COUNT 0`, main
  `lm_head.weight BF16 [248320, 2048]` at shard 32,
  `R382_CFG_TIE_WORD_EMBEDDINGS False`,
  `R382_CFG_MTP_DEDICATED_EMBED False` — the draft loads its head from the
  main lm_head (the donor remap) and its input projections from
  fc_embedding/fc_hidden, no separate vocab embedding.

**Q4 — the wheel's own mtp-resolution source: BANKED.** The full
`speculative.py` capture (1966 lines) + the grep censuses (183 mtp hits, the
28-entry `MTPModelTypes` list with `qwen4_exp_mtp` at :50, the 8
index_share lines, the qwen4 branch at :832-850). The composite-config
finding (run 1's miss, recorded): the staged checkpoint's config.json is the
COMPOSITE form — `R382_CFG_TOP_MTP {}` (empty at top level) vs
`R382_CFG_TC_MTP {"hybrid": true, "layer_types": ["full_attention"],
"mtp_use_hidden_state_from_layer": null, "num_hidden_layers": 1,
"rope_theta": 10000000}` — the mtp block lives under `text_config`;
`R382_CFG_MTP_NUM_LAYERS 1` + `R382_CFG_MTP_DEDICATED_EMBED False` read
through the text_config-first chain.

## The honest 4-run instrument convergence (every run preserved verbatim)

- **run 1** (`run1_instrument_miss/`, LEG_RC=1 `R382_CFG_MTP_FIELDS_MISSING`):
  two probe defects — the mtp block read at top level instead of under
  `text_config`, and the `mtp.<idx>` layer pattern instead of the real
  `mtp.layers.<idx>` naming. All findings still recorded (the r378/r379
  record-never-die convention); the wheel source capture + field census
  already answered Q2/Q4.
- **run 2** (`run2_adapter_half/`, LEG_RC=0 with 2 recorded R382_FAILs): the
  config-adapter half alone — ModelConfig still died at the architecture
  check: `architectures ['Qwen4MoeForConditionalGeneration'] are not
  supported`. The probe needs the FULL plugin chain a serve process runs.
- **run 3** (`run3_register_model/`, LEG_RC=0 with 2 recorded R382_FAILs):
  `register_model()` applied — ModelConfig constructs (`R382_TARGET_MODEL_TYPE
  qwen4_exp`); the probes then died on `ParallelConfig(tp_size=2)` — the
  vllm-0.30 field rename (`tensor_parallel_size`, the cache_dtype-rename
  class; verified from the wheel's own parallel.py:124).
- **run 4** (top level, GREEN): zero FAILs — the complete answer set above.

The one cosmetic echo miss kept honest: the runner's T2 echo grep names the
old `ADAPTER` prefix, so `R382_REGISTER_MODEL_APPLIED` is not echoed into
leg.log — it is banked in `wheel_survey.txt` (the authoritative artifact).
leg.log carries 168 `R382_` lines: 30 unique markers, 3 unique `_OK`
(`WEIGHTS_DONE_OK` / `CFG_MTP_FIELDS_OK` / `SPEC_BUILT_OK`), the T1/T2 tier
`_DONE` markers, the terminal `R382_SURVEY_DONE`, zero FAIL lines.

## The P7.7 serve-leg design (derived from these recorded values)

1. The recipe command is lawful as-is — `--speculative-config
   '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'`
   — zero fork edits: the wheel builds it live against the staged checkpoint.
2. The draft loads through the fork's own `Qwen4ExpMTP` (already registered);
   the weights need NO staging leg — every tensor is in the FP8 checkpoint,
   experts block-fp8, non-experts bf16.
3. The champion env posture composes: `mamba_cache_mode: 'align'` (the donor
   mtp.py constraint), fp8 main-KV + fp8 idx + the PLE tier. The
   draft-cache-hash factor (:635-639) means the graph/compile cache keys on
   index_share — the XPU-graph law (VLLM_XPU_ENABLE_XPU_GRAPH) needs its own
   leg after the eager face.
4. The W13 draft-quant axis stays a measured decision (acceptance is the
   arbiter, the k-precision law — the dense lane's e2m1-K caveat does not
   transfer; a draft-side arm runs only if acceptance demands it).

## Hygiene

- W14 untouched: no GPU, no serve, no containers killed; radiance-test
  health-200 (qwen3.8-flashnext identity) before the leg and at close-out.
- The bank born-clean: zero host addresses across all 33 pulled files (no
  serve logs this leg — the mq_connect_ip class cannot arise); no redaction
  pass needed.
- Provenance: the tarball md5 `4a566642dc238cc7033e4c326b28e0cc` verified both
  sides in SEPARATE ssh calls; the two as-run tools banked byte-identical
  (`r382_survey_run.sh` d5039b69b4ad2604166078f73ad35630,
  `r382_mtp_survey.py` 0d3980ef6fe8e710813a9605d3e7a985); the
  heredoc-extracted `.py` differs from the tools copy only by the bash
  heredoc trailing newline (the known class, recorded).

**NEXT: the P7.7 MTP k=3 serve leg** — the recipe command on the champion
env posture, boot + face + acceptance measured e2e, then P7.7b LMCache.
