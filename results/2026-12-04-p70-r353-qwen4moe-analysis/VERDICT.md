# r353 — the qwen4-35b-a3b lane opens: the deep analysis + research (P7.0)

**Increment:** P7.0 r353 (the QWEN4-35B-A3B LANE, the owner's second
target model)
**Date:** 2026-12-04
**Landing:** analysis + the plan/law amendments + the records re-tell
(no engine bytes, no tool bytes, no gate wiring)
**Owner directive:** implement, validate, and certify
Qwen/Qwen4-35B-A3B per https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B,
start-to-end, all phases added to the plan (P7); law 1 amended
(CLAUDE.local 1a — the qwen4_moe machinery lawful FOR THIS LANE).

## The question

The qwen3.8-27b-fp8 arc rests, every phase dispositioned. The owner
directed a second target model: the just-released Qwen4-35B-A3B
multimodal MoE. The analysis question: **what is the true
implementation surface, what vehicle carries it, and is it feasible
on the dual-B70 rig?** — answered by verification, not adoption: every
load-bearing claim of the provided ecosystem analysis checked against
its primary source, and every local claim regenerated into the bank
(the config-parity standard: claims traced to bytes, never
shorthand-copied).

## The verified ground truth

1. **The recipe page** (`recipe_page.txt`, fetched verbatim): the
   serve flags exactly as the analysis stated —
   `vllm/vllm-openai:qwen4` image ONLY (no tagged vllm release
   carries qwen4_moe), `--kv-cache-dtype nvfp4`,
   `--attention-config.indexer_kv_dtype fp8`,
   `--enable-prefix-caching`, tool/reasoning parsers `qwen4`, MTP
   k=3 with `index_share_for_mtp_iteration: true`; FP8 = 39.7 GB
   GPU weights + 20.5 GB n-gram table **host-RAM-offloaded by
   default**; text-only mode skips the vision encoder; the official
   hardware list has NO Intel GPU (H200/B200/B300/GB200/GB300,
   MI350X/MI355X, Zhenwu PPU) — this project builds that. Two facts
   the analysis called out, verified byte-exact: **the GB10
   precedent** (hardware without NVFP4 KV support serves FP8 KV
   instead — the upstream-documented fallback posture Xe2 starts
   from) and the MI350X re-quantize-at-load precedent (routed experts
   to MXFP4 at load — relevant later, our stack holds MXFP4 weight
   support).
2. **The model config** (`config_json.txt`, byte-exact, validated as
   parsed JSON): `Qwen4MoeForConditionalGeneration`, model_type
   `qwen4_moe`, transformers 5.26.0.dev0; 40 layers,
   full_attention_interval 4 (the SAME 3× GDN : 1× QSA micro-block
   family our fork already serves on qwen3.8-27b-fp8), hc_count 4;
   **256 experts / 8 active** (moe_intermediate 512, shared expert
   512); the **PLE at layer 2** (ngram_size 3, vocab 10M base, embed
   2048, heads_per_ngram 8); **NVFP4 KV QAT-trained** +
   FP8 indexer cache (budget 2048, kv_heads 1, head_dim 128); the
   **ViT tower** (depth 27, hidden 1152, patch 16, merge 2, the
   Qwen3_VisionTransformer family); **built-in MTP** (1 full-attention
   layer, hybrid, no dedicated embeddings, rope_theta 1e7); vocab
   248320; 16 heads × head_dim 256, 2 KV heads, partial RoPE 0.25,
   mrope interleaved [11,11,10]; ctx 1,048,576.
3. **The donor inventory** (`donor_inventory.txt`, scrubbed,
   regenerated): radiance holds the ONLY Intel/XPU qwen4-family
   implementation — `vllm_gaudi/models/qwen4_exp/xpu/` (13 modules +
   ops/{hc,qsa}.py + host_view_ext.cpp; model.py 1216 lines,
   expert_offload.py 2652, ple_layer.py 1557, telemetry.py 778,
   draft_quant.py 560, qsa.py 665, mtp.py 497, indexer_qsa.py 337,
   hyperconnection.py 205, model_state.py 170, low_latency_gemm.py
   15). **qwen4_moe exists in NO local donor** (content search:
   radiance 0 files, our fork 0 files, tcclaviger per the provided
   analysis; the only implementation anywhere is inside the public
   `vllm/vllm-openai:qwen4` image). Our bd1a278 base predates qwen4
   entirely (zero qwen4-named entries in our tree outside
   docs/results prose).
4. **THE VEHICLE FACT** (the decisive finding):
   **our fork and radiance pin the SAME vllm core commit**
   (`VLLM_STABLE_COMMIT ced6857afa0ea7b2e3f0846a62e1394e90f15607`,
   byte-identical in both trees). The vllm core our certified images
   install ALREADY carries every tree radiance's qwen4_exp composes
   from: core `qwen3_5` (the dense hybrid family — which our
   qwen3.8-27b-fp8 serves through core's own implementation, with
   our HPU/XPU GDN ops wired in `vllm_gaudi/models/qwen3_5.py`),
   `qwen3_next` (the sparse-MoE block), `qwen3_vl` (the vision
   tower), the GDN/mamba layer stack, the hybrid-cache interfaces,
   and `vllm.models.qwen4_exp.config`. **No vllm bump, no base move,
   no torch/oneCCL change is needed for the lane** (the closed
   negative torch215 upgrade verdict is untouched — that lane stays
   closed). The port is three layers:
   (a) the qwen4_moe core-side config/modeling files, ported from the
   public qwen4 image as extraction-cited reference files (P7.1);
   (b) the XPU override layer, ported from radiance's
   `qwen4_exp/xpu` — the shared-components lane already lawful under
   law 1's radiance clause (QSA/GDN machinery, exactly the clause's
   named class);
   (c) the lazy registration pattern (radiance's
   `vllm_gaudi/models/__init__.py` 3-name override — core ships
   CUDA/ROCm vendor branches only and raises NotImplementedError on
   XPU, so the fork overrides the architecture names) extended to
   the qwen4_moe names. Radiance's xpu model.py is COMPOSITION from
   core trees, and the qwen4_moe port follows the same shape.

## The B70 feasibility budget (dual Arc Pro B70, 32 GB each, TP2)

- **Weights**: FP8 39.7 GB → ~19.9 GB/rank; MTP ~2B → ~1 GB/rank;
  both fit with ~10 GB/rank headroom.
- **KV** (10 full-attn layers of 40; 2 KV heads → 1 head/rank at
  TP2): fp8 ≈ 5.1 KB/token/rank → the headroom holds well past the 1M
  window; BF16 ≈ 10.2 KB/token/rank → ~1M tokens. **KV is not the
  binding constraint at fp8.**
- **GDN state**: 16 value-heads/rank × 128×128 × fp32 ≈ 1
  MB/layer/seq → ~30 MB/seq/rank over the 30 GDN layers → max_num_seqs
  64 holds ~1.9 GB/rank.
- **The PLE 20.5 GB table**: host RAM (the recipe's own default
  posture; radiance's /pleoffload machinery is the donor) — rig RAM
  verified live at P7.1.
- **Honest expectation-setting**: performance is a P7.8 measurement,
  never a promise. The recipe's ~330 tok/s single / ~2,660 tok/s @64
  is ONE H200 (a 141 GB-class GPU); our banked qwen3.8-27b numbers
  are the honest reference class for dual B70.

## The decisions (recorded, with their laws)

1. **KV posture: FP8 KV first.** Xe2 has no native FP4 dot (the r252
   verdict — which closed the W4A8 DOT lane, a different question
   from KV STORAGE). The recipe itself documents the fallback for
   hardware without NVFP4 KV support (GB10 serves FP8). The nvfp4
   dequant-on-read lane is an improvement lane decided by
   measurement under the always-loop law — never a blocker.
2. **Text-only first.** The recipe's own text-only mode skips the
   vision encoder; the ViT tower is a later phase. The skin-law
   symmetry governs every boot: qwen4 gets its OWN env/templates/
   parsers — never under qwen3.8's or gemma's.
3. **The transformers pin is an open question closed empirically**
   (P7.4 first-boot load test), never assumed: the config parses
   through vllm's own transformers_utils (the ported class), the
   tokenizer is standard HF form.
4. **Certification unchanged**: the cert-cut precondition law
   (gemma MX lanes + LMCache lane green on the candidate image plus
   the full battery) governs; the qwen4 lane joins the battery rather
   than replacing it.

## The phase set (plan P7; renumber as measurement dictates)

P7.0 (this bank) → P7.1 the reference extraction (pull the public
qwen4 image ON THE RIG, read-only — never run its server; export the
vllm qwen4_moe files + image labels + tokenizer with provenance; rig
RAM/disk checks; stage the FP8 checkpoint download) → P7.2 the
shared-machinery port (radiance qwen4_exp/xpu → vllm_gaudi/xpu/qwen4/
as files with provenance headers) → P7.3 the qwen4_moe wiring (config
+ composition + lazy registration, text-only) → P7.4 the build +
first-serve leg (W14 restore discipline per arc leg) → P7.5 the PLE
host-offload leg → P7.6 the KV/indexer dtype leg (fp8 first, nvfp4
by measurement) → P7.7 the MTP k=3 leg → P7.8 the validation battery
→ P7.9 certification (cert tag + gh release + docs currency).

## The bank

- `recipe_page.txt` — the recipe capture (every flag claim traced).
- `config_json.txt` — the model's own config, byte-exact, parse-
  validated (the architecture table).
- `donor_inventory.txt` — the local donor map + the vehicle fact +
  the negative claim (no qwen4_moe locally), scrubbed.
- `instruments.txt` — the standing-instrument capture at the final
  tree (the r345 convention).
- `changed_files.txt`, `SHA256SUMS` — the bankchain products.

The plan carries the full phase set (plan P7 section); CLAUDE.local
law 1a records the scope amendment; the memory record
(qwen4moe-lane-directive) carries the lane for every future tick.
No docs/reports corpus bytes; no law-10 oracle legs (no generator
touched); the evidence-count claim sites re-told in the same PR
(334 evidence dirs / 305 VERDICTs of record — check_currency derives
them from the tree).

## The verdict

**The lane is feasible, the vehicle is already pinned, and the
surface is named.** The same-vllm-commit fact dissolves the scariest
risk (a base move); the radiance donor covers the shared machinery;
the only novel implementation (qwen4_moe core-side) is a public
image pull away; and the B70 arithmetic holds with margin at FP8.
The first rig leg (P7.1) extracts the reference and verifies the RAM
budget. The lane proceeds under all standing laws — fork-model law,
skin symmetry, W14 restore discipline, cert-cut precondition — and
every increment banks, commits, and lands through the full gates.
