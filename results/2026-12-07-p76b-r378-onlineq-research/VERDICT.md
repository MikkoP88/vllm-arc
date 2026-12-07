# r378 — the ONLINE-QUANT parity research: the P7.6b lane shape (qwen4)

**Increment:** P7.6b r378 (the P7 LANE, the online-quant rung's
research — no engine bytes, no tool bytes, no gate wiring)
**Date:** 2026-12-07
**Landing:** research only — the survey bank + the findings + the
plan/records amendment (the lane reshape) + the rung delta list
**Owner directive:** the quant-parity menu (2026-12-06): qwen4
must support fp8, mxfp8, mxfp4, and mxk8v4 on BOTH online
quantization AND KV-cache quantization (plan P7.6/P7.6b). The KV
half is COMPLETE (r370-r377a: fp8/mxfp8/mxk8v4/mxfp4 all landed
and e2e-proven on real weights, the r377a two-run record the last
rung). nvfp4 stays CLOSED unconditionally.

## The question

What is the EXACT shape of the qwen4 online weight-quant menu the
pinned wheel admits — which of the plan's P7.6b lanes (a)/(b)/(c)
are real vehicles, by what mechanism, and what is the delta set
to make each lane REAL at the engine? Answered from RECORDED
sources only: three read-only docker-run surveys on the p74i
image (vllm-arc:v0.30.0-b70-p74i, pure import+inspect — no serve
boot, no GPU touch; probes r378a/r378b/r378c, home
/root/build/p76b_r378/), the fork tree's own patches + serve
surface, the banked checkpoint census (r353), and the qwen3.8
online-lane precedent — the config-parity standard: every claim
traced to bytes, never shorthand-copied.

## The recorded answers

1. **The composition law is single-sited and absolute**
   (`survey/u1_base_config.py:285-325`, wheel bytes verbatim):
   `resolve_quant_method` is the only composition site — every
   LinearBase and every RoutedExperts resolve through it
   (`survey/t7_routed_experts.py:197`). Online quantization
   applies ONLY to layers the checkpoint scheme leaves
   UNQUANTIZED; a checkpoint-quantized layer with an online
   target RAISES ValueError. Embeddings + ParallelLMHead are
   online-UNREACHABLE outright. Fp8Config itself never consults
   the online args (0 hits, `u5_fp8_hits_*` empty) — composition
   is solely this function.

2. **The plan's lane (a) is STRUCTURALLY REFUTED.** The FP8
   checkpoint's routed experts are checkpoint-serialized
   (block-FP8 [128,128]) — `--quantization-config
   '{"moe":"mxfp4"}'` on them hits the ValueError at the first
   experts prefix. The refusal is the wheel working as designed
   (the caller-contract class, the r377 flag-contract law's
   cousin). Online composition on the FP8 checkpoint reaches
   ONLY its unquantized 809-entry residue (GDN/HC/gates/shared)
   — NOT the parity menu (qwen3.8's online lanes quantize the
   whole dense model and IGNORE the GDN). The plan's premise
   "lane (a) covers the parity claim" is dead; the amendment
   lands in this increment's records re-tell.

3. **The deferred-shorthand corollary agrees**
   (`survey/s4_config_quantization.py:228-263`):
   `_DEFERRED_ONLINE_SHORTHANDS = {mxfp4, mxfp8}` — the online
   config resolves ONLY when checkpoint quant metadata is
   ABSENT. FP8 checkpoint: metadata present -> the shorthand
   yields to the checkpoint scheme. BF16 base: absent ->
   `--quantization mxfp4` becomes ONLINE over the whole model.
   BOTH CLI routes converge: **lane (b) — the BF16 base — is the
   only parity vehicle.** Bare "fp8" is not a shorthand (the
   qwen plain-fp8 online dead-end stands; qwen4's fp8 parity
   entry is the live checkpoint-fp8 posture itself).

4. **The wheel machinery is COMPLETE and XPU-native — this is a
   staging + wiring + leg-design rung, not a kernel rung.**
   The online methods dispatch by QuantKey (`s1`/`s6d`);
   the linear methods call `init_mxfp4/mxfp8/fp8_linear_kernel`
   (`s2`/`s3`/`s8` -> `t4:701/882/932`) — the SAME factory whose
   kernel classes the fork's mxfp4_w4a16/mxfp8_w8a16 reroute
   patches intercept, so the proven fork routes COMPOSE
   unchanged. The MoE vehicles are wheel-native
   (`t1_xpu_moe.py`): XPUExpertsMxFp4 W4A16
   `[(kMxfp4Static,None),(kMxfp4Static,kMxfp4Dynamic)]`, the
   Xe2-gated XpuFusedMoe with the "mxfp4"/"mxfp8"/"fp8block"
   native recipes (`u4`, NATIVE_MXFP8/BLOCK_FP8 default-on), the
   oracles `is_xpu() -> [XPU]` (`s6`/`t2`/`t3`), and
   OnlineMoEMethodBase's meta-device QeRL layerwise load (`t6`).
   `Mxfp4OnlineMoEMethod._setup_kernel` uses the SAME
   oracle+kernel machinery the fork's expert_offload.py has
   ALREADY proven on the B70. The boot line the legs gate on:
   **"Quantized %d layers of types: %s"** (`u7`,
   base_loader.py:122, fed by quantized_layer_summaries).

5. **The menu's four entries, dispositioned.** fp8 online = the
   live checkpoint-fp8 (nothing to build). mxfp4/mxfp8 online =
   lane (b) on the BF16 base, the fork W4A16/W8A16 reroutes
   composing. **mxk8v4 online = NONEXISTENT wheel-wide** (the
   empty census `s6b_wheel_mxk8v4.txt`, 0 hits; KV-only across
   the whole recorded corpus) — exactly matching qwen3.8, whose
   mxk8v4 is also a KV-cache-dtype lane only; the online half of
   the parity menu for mxk8v4 is satisfied BY THE KV-ONLY ROLE,
   and this finding IS that entry's deliverable. nvfp4 CLOSED
   (the directive, unconditional).

6. **The owner-go reading, recorded for the owner.** The plan
   wrote lane (b) "Staged only on an owner go" when lane (a)
   was presumed to cover parity. The quant-parity directive
   (2026-12-06) mandates the online half — and this research
   proves lane (b) is its only lawful vehicle — so the BF16-base
   staging (~72.7 GB weights + the 41 GB host-table variant)
   proceeds under the directive as the next rung's first step,
   with the checkpoint source determined AT staging (an HF BF16
   artifact vs a dequant conversion from the FP8 checkpoint —
   the [128,128] block scales are in the checkpoint; the staging
   leg records which).

7. **The qwen4 ignore-list surface is derived** (findings 8):
   the qwen3.8 precedent maps as "*linear_attn*" (GDN stays
   bf16 — the parity match is exact) + "*ple*" (the PLE table
   family) + the draft names at P7.7; lm_head/embed are
   law-unreachable (no ignore entry needed); the
   attention-projections question (MI350X default keeps them
   bf16) is the leg's recorded A/B, never assumed. The serve
   vehicle needs ZERO edits (ARC_QUANT/ARC_QUANTCFG lawful
   pass-through since r358c, `s9_serve_quant.txt`).

## The honest misses

S5A/S5B/S5C (the r112-era linear-kernel paths, FileNotFoundError
x3) banked in `survey/_probe_errors.txt` with the corrected T4/
T4B captures; the U2 region-regex miss (the full ModelConfig
resolution lives in model_arch_config — the hits file records
the lines; the law needed no more); the u5 empty hit-files
(themselves the recorded fact that Fp8Config never consults
online args); the s5 platform pattern-miss (the whole file
banked instead). All kept verbatim, the r373 convention.

## Bank contents

- `findings_onlineq.txt` — the local half: the composition law,
  the lane-(a) refutation, the deferred-shorthand corollary, the
  owner-go reading, the machinery completeness map, the
  four-entry dispositions, the ignore-list census, the delta
  list D1-D6, the honest misses.
- `survey/` (50 files) — the wheel half, read-only on the p74i
  image: the online framework (base/mxfp4/mxfp8/fp8/int8/nvfp4),
  the config law (quantization.py), the XPU kernel vehicles
  (xpu_moe, XpuFusedMoe, the linear factory), the oracles, the
  composition semantics (base_config/routed_experts/moe_base/
  base_loader), the platform + registry + envs censuses, the
  serve surface, the mxk8v4 empty census.
- Rig home: `/root/build/p76b_r378/` (the three probe scripts +
  outputs; read-only container runs; the survey homes preserved).

## NEXT

The P7.6b implementation opens at D1 — the BF16-base staging leg
(r379): the checkpoint source determination + the rig staging +
the recorded census (quantization_config ABSENT — the
deferred-shorthand trigger). Then D2 the online mxfp4 leg (r380:
the BF16 base + ARC_QUANT=mxfp4 + the finding-8 ignore list, the
"Quantized %d layers" boot-line gate + the battery + the A/B vs
the FP8-checkpoint champion — the r369 cross-image law), then D3
the online mxfp8 leg (r381). mxk8v4 online is closed-by-finding;
nvfp4 closed by directive. The convergence law holds: the full
battery only at convergence. Then P7.7 MTP k=3.
