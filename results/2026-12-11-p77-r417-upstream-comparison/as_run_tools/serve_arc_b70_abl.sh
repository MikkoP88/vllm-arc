#!/bin/bash
# serve_arc_b70.sh — uniform boot interface for vllm-arc on the dual-B70 rig
# (plan §1 harness law: ONE boot script per image; arc_matrix.sh drives legs
# through this interface).
#
# Posture knobs (environment; defaults = P1 gate posture, plan §10):
#   ARC_IMAGE   image tag            (default vllm-arc:v0.30.0-b70)
#   ARC_NAME    container name       (default arc-test)
#   ARC_GRAPH   0 eager | 1 VLLM_XPU_ENABLE_XPU_GRAPH=1 graph posture
#               (standing rig law: every graph leg runs with it set)
#   ARC_SPEC    MTP depth = num_speculative_tokens (0 = MTP off, default 3
#               = the r46t recommendation; 4 = the D-champion alternative)
#               — appends --speculative-config (method mtp; rig
#               /root/serve_lmc_v133.sh:53 parity). Spec-config law:
#               CLI flag, not env (plan p30). P2-candidate posture — the
#               §10 P2 gate ("FULL graph + MTP boots and survives first
#               request") is proven by the P2 spec legs, not assumed.
#   ARC_SPEC_METHOD  draft-sampling posture (P6.17; default unset =
#               probabilistic = the CERTIFIED posture). Appends
#               "draft_sample_method":"probabilistic" to the spec config —
#               sampled drafts + rejection-ratio verify: the superior lane
#               on every measured face (p617 certification: t1.0 agg +29%
#               fp8 over greedy, uniform solo streams, mathematically
#               correct target distribution — the P6.17 certified default).
#               =greedy is the OPT-OUT historical posture (pre-P6.17
#               certified bytes). Any other value = default posture.
#               Evidence: results/2026-11-03-p617a-probcert/ (+p616 lineage).
#   ARC_SPEC_INDEX_SHARE  r383 (P7.7 qwen4 recipe): 1 appends
#               index_share_for_mtp_iteration:true to the spec config
#               (recipes.vllm.ai/Qwen/Qwen4-35B-A3B; the r382 survey
#               bank). Default UNSET = the r372 byte form (the
#               default-identical law; the knob composes ONLY inside
#               the ARC_SPEC!=0 branch -- inert at ARC_SPEC=0).
#   IEXP_W13B  r386 (P7.7 qwen4 spec+graph): 1 arms the W13b fused
#               draft decode (the r385 survey bank: the QSAMetadata
#               Builder patch -> the speculator's fused draft loop
#               in ONE captured FULL graph, the :120 fallback
#               bypassed). Rig-host env, forwarded via the r386
#               passthrough (the engine reads it in-container).
#               Default UNSET = no env line, the served env
#               byte-identical to the r383 build (the
#               default-identity law).
#   ARC_LMC     0 no LMCache | 1 D-champion kv-transfer config (P3; default —
#               the certified posture: LMCacheConnectorV1 + the 10-var
#               LMCACHE_* chain, keep as a set). P6.47 exception: on ALL
#               ARC_KVDTYPE MX lanes (mxfp4/mxk8v4/mxfp8) the DEFAULT is 0
#               (auto-off). P-H4 review (r253): the r168 correctness
#               reason was REPEALED at P-H2 — the root cause was the
#               adapter's standard-geometry misclassification of MX
#               packed-row pools (32 B/token cumulative misaddress),
#               fixed and validated r249 (re-hit A/A byte-equal; the
#               exact r240b kill sequence clean); the lane is LEGAL
#               since the P-H4 posture-aware engine gate. The auto-off
#               now rides ONLY the Phase-6 perf posture (r176 clean A/B
#               on mxfp8: LMC-off leaves ITL unchanged — 67.28->67.25
#               ms @8K, 95.76->95.78 @32K — and saves the 26/259 ms
#               TTFT store tax while freeing the store worker + its
#               fp16-expanded blob capacity; the r249 re-hit win —
#               6.18->1.89 s wall on warm re-hit — is available by
#               explicit ARC_LMC=1, with a NOTE)
#   ARC_GMU     --gpu-memory-utilization (default 0.8, D-champion certified
#               posture — V1227_GMU lineage, plan Appendix F)
#   ARC_MAXLEN  --max-model-len (default 262144 = the certified incumbent
#               context, exact fit for qwen3.8's KV/token). P6.28: gemma-4's
#               heterogeneous head dims (full_attention 512 vs sliding 256)
#               double the per-token KV on full layers — at GMU 0.8 the pool
#               supports only ~120k. Legs needing a lower cap set this knob;
#               all G2 faces top out at U64k so a 120k cap costs nothing.
#   ARC_MNBT    --max-num-batched-tokens (default 8192, D champion)
#   ARC_KVDTYPE --kv-cache-dtype (default fp8_e4m3 = the certified
#               incumbent; close-out G 2026-11-10 adds the knob so the
#               kv-dtype report sweep can drive auto/fp8/fp8_e5m2 without
#               editing the wrapper)
#   ARC_MAXSEQS --max-num-seqs (default 64, D champion)
#   ARC_PORT    serve port (default 8000)
#   ARC_MODEL   host model dir mounted at /models/target (default
#               /models/qwen3.8-27b-fp8 — the certified incumbent). P6.26:
#               mxfp4 legs point this at their staged checkpoints. Changing
#               it force-recreates the container (mount is part of the
#               freshness law below — a stale /models/target silently serves
#               the wrong weights).
#   ARC_SERVED  --served-model-name (default qwen3.8-27b-fp8)
#   ARC_QUANT   --quantization value (default fp8 = the incumbent's native
#               method). EMPTY STRING = omit the flag entirely so the
#               checkpoint's own quantization_config drives resolution
#               (P6.26 mxfp4 legs: compressed-tensors / quark must come
#               from the checkpoint, not a CLI override). r358c: on a
#               qwen4-family boot an UNSET value resolves to the EMPTY
#               string (the checkpoint-native posture) -- the Qwen4-35B-
#               A3B-FP8 recipe command passes NO --quantization flag (its
#               config ships fp8 with weight_block_size [128,128], and a
#               --quantization fp8 override NULLIFIES the parsed
#               quantization_config: the r358b paged re-leg printed
#               quantization=fp8, quantization_config=None and the experts
#               were built without block-scale params -- the W8A16-rename
#               death's other half). An EXPLICIT value still wins (leg
#               overrides stay possible).
#   ARC_FP8     0 (default) = stock allreduce — the certified posture | 1 =
#               export CCL_SYCL_ALLREDUCE_FP8=1: the P6.24 cert10 oneCCL
#               overlay opt-in (e4m3-wire large-ring AR — 1.65x at the
#               dominant AR, every p65 TTFT face beats cert9; decode/spec
#               neutral, task-level quality parity). No-op on images
#               without the overlay (<= cert9). Default adds NO env line
#               (the expansion slot expands blank; the served process env
#               is byte-identical to the pre-knob script).
#               Evidence: results/2026-11-05-p624-fp8-ar/ (r96-r100).
#   VLLM_ARC_XG_COMPACT=1  appends --structured-outputs-config
#               {"backend":"xgrammar","disable_any_whitespace":true}
#               (port of D's V1227_XGCOMPACT; core-0.30 native surface —
#               patch p06)
#   ARC_DTYPE   --dtype (r266). Default float16 = the certified bytes on
#               every model. A/B knob: a bfloat16 checkpoint logs "Casting
#               torch.bfloat16 to torch.float16" on every float16 boot.
#               qwen4 family (r362): UNSET resolves to checkpoint-native
#               (flag omitted -- the engine auto reads the checkpoint's
#               own text_config.dtype='bfloat16'; an explicit value still
#               wins).
#   ARC_ATTN_FA2  passed into the serve env when set (r266 A/B knob):
#               0 restores the pure-triton attention path by disabling
#               BOTH FA2 dispatch routes (full head-512 + sliding head-256,
#               external_patches/vllm/patch_arc_xpu_fa2_route.py:88 and
#               patch_arc_xpu_fa2_slide_route.py:40); unset = no env line,
#               the patches' own default (routes on).
#   ARC_TEXTONLY 1 = append --language-model-only (r358, the P7.4 qwen4
#               first serve): the pinned core's NATIVE text-only mode
#               (engine/arg_utils.py:1367 -> MultiModalConfig.
#               language_model_only, config/multimodal.py:91) = the
#               recipe's "enable Text only to skip the vision encoder"
#               (recipes.vllm.ai Qwen4-35B-A3B serving notes); the model
#               builds the vision tower as StageMissingLayer and no ViT
#               weights load (qwen4 model.py:1039 language_model_only
#               branch). Unset/0 = no flag, the stock multimodal
#               posture byte-identical.
#   ARC_PLE_NVME  host dir holding the staged PLE n-gram int6 store
#               (r358b, the qwen4 lane's PAGED PLE posture): mounts the
#               dir read-only at the FIXED in-container path /pleoffload
#               and exports VLLM_PLE_NVME_DIR=/pleoffload -- the port's
#               own design for the 20.5 GB qwen4 n-gram table
#               (ple_layer.py: the full fp16 table can never be dense on
#               32 GB B70s; the pager serves the int6 store through the
#               host LRU tier, cache_gb default 8). Unset = no mount, no
#               env line, the dense posture byte-identical. The store is
#               STAGED by tools/ar/r358b_stage_ple_qwen4.py from the
#               checkpoint's fp8 shards + per-tensor scale (128 x
#               [1,250,028 x 128] = 160,003,584 rows; the r358 first
#               dense boot died boot-loud: ValueError 'no module or
#               parameter named ngram_embedding.weight_scale' -- the
#               core's dense PLEVocabParallelEmbedding allocates weight
#               only, and the size cannot be dense anyway). The mount is
#               part of the container identity (the arc_ple label joins
#               the freshness law): toggling the knob recreates.
#   ARC_PLE_CACHE_GB  host-cache budget override for the paged PLE
#               posture (r368, the P7.5 whole-table-cache leg): exports
#               VLLM_PLE_CACHE_GB -- the pager's host LRU tier budget
#               in GiB (ple_nvme.py PleCacheConfig.from_env, donor
#               default 8; the tier caches int6 TABLE pages only, the
#               scales file reads direct). The staged store is
#               15,360,344,064 B = exactly 3,750,084 whole 4 KiB pages,
#               so 15 (16,106,127,360 B = 3,932,160 pages) covers the
#               ENTIRE table with headroom: past first touch every
#               lookup is a host-RAM hit and the NVMe read path retires
#               in steady state. The rig budget is trivial (377 GB
#               total, ~280 GB available at the r367 baseline -- the
#               15 GiB ceiling is ~5%). Unset = no env line, the 8 GB
#               donor default byte-identical. Family-neutral like
#               ARC_PLE_NVME (only the qwen4 paged PLE path reads it);
#               meaningful only with the store mounted. Renders on the
#               ARC_SERVE_P7 plecache= field.
#
# r358 SKIN-LAW SYMMETRY (P7.4, 2026-12-05): the qwen4 FAMILY joins the
# gemma law's fully-native default. A qwen4 boot (ARC_SERVED/ARC_MODEL
# matching *qwen4*) NEVER inherits the qwen3.8 skin: UNSET template
# resolves to the CHECKPOINT-NATIVE posture (no template mount -- the
# qwen38 default template is ANOTHER MODEL's template), UNSET parsers
# omit both flags, and explicit qwen3-family template/parser values on
# a qwen4 boot die boot-loud -- the same "never another model's skin"
# class as the r272 gemma directive. The qwen4-35b-a3b checkpoint ships
# its own chat template (tokenizer-compat/chat_template.jinja); the
# first serve boots template-less (the raw completions face gates the
# boot; the chat/template surface is its own later increment).
# r358c EXTENSION: the QUANT posture joins the symmetry -- UNSET
# ARC_QUANT on a qwen4 boot resolves to checkpoint-native (the flag
# omitted; the recipe's own serve command passes no --quantization),
# the same never-inherit-the-qwen38-default class.
# r360 EXTENSION: the COMPILE posture joins too -- a qwen4 EAGER boot
# (ARC_GRAPH=0) carries mode:none (TRUE eager), because the engine
# default (VLLM_COMPILE + inductor + aot) wraps the qwen4 text model
# and dies boot-loud at dynamo ConstraintViolationError
# "(input_ids.size()[0], positions.size()[1])" (the p74b re-leg proof:
# weights load GREEN under the r358c fixes, the death purely in the
# compile lane). The qwen38 incumbent compiles cleanly under the same
# default -- qwen4 compile support is its own later measured rung.
# The resolved posture renders on the ARC_SERVE_P7 compile= field.
# r364 EXTENSION: the QSA SELECTION-path posture joins too -- UNSET on a
# qwen4 boot exports IEXP_QSA_FUSED_TOPK=0 (the torch.topk chain), the
# same never-inherit-the-qwen38-engine-default class: the fused kernel's
# runtime-rank form (r363) is oracle-RED at the qwen4 indexer geometry
# (block_topk=512 at rows=1088: knockout census short, late-rank -1-
# block junk surviving past the fill, run-to-run nondeterministic -- the
# probe17 miscompile signature at scale, evidence
# /root/build/logs/r363_probe_20261205_173023), while the chain it
# replaces is correct by construction and shape-agnostic
# (qsa_top_k_per_row_xpu: masked_fill + torch.topk + copy_; the
# grid-parallel expand compiled 1-2 s at qwen4 geometry in the r362
# boot). First-serve runs the known-correct chain; the fused-kernel fix
# is its own later measured rung (the r360 compile-lane deferral
# pattern). UNSET on qwen38/gemma = NO export line (the engine default
# "1" = fused, the qwen38 certified perf backbone, byte-identical). An
# EXPLICIT ARC_QSA_FUSED value always wins on every family (1 = fused,
# 0 = chain). The resolved posture renders on the ARC_SERVE_P7 topk=
# field.
#
# Model flags are the D-champion surface for qwen3.8-27b-fp8 (rig
# /root/serve_lmc_v133.sh, plan Appendix F): TP2, block 64, fp8 quant +
# fp8_e4m3 KV, float16 mamba SSM cache, prefix caching, hybrid KV manager on.
# Certified env = the 25-var chain: 23 exported in the exec block below
# (13 runtime/system incl. ARC_TRACE_FLIP + 10 LMCACHE_*) + 2 at boot
# (-e VLLM_ALLOW_LONG_MAX_MODEL_LEN / VLLM_WORKER_MULTIPROC_METHOD).
# P6.3: LMCACHE_TRACK_USAGE=false joined the chain — LMCache usage
# telemetry is DEFAULT-ON (usage_telemetry/identity.py:25), and the
# ungated per-request usage-context creation also raised the dual-engine
# "different metadata" ERROR ×2/boot (observability.py:1965; gated
# wheel-side by e04-usage-tlm-gate.patch — env + patch together).
# --compilation-config carries mode:none (no torch.compile) + the explicit
# 85-entry capture list — [1..320] shorthand is INVALID JSON, never ship it.
set -euo pipefail

#   ARC_MXFP4_MODE  passed into the serve env when set (p630 FIX-P A/B:
#                  w4a4 = stock W4A4 control; unset = patch default w4a16)
#   ARC_SKINNY_M   passed into the serve env when set (p633: on = the
#                  M<=8 skinny kernels opt-in; unset/off = stock routes,
#                  the certified default after the r127 e2e falsification)
#   ARC_MXKV_VERIFY_DECODER / ARC_MXKV_K2 / ARC_MXKV_K3 passed into the
#                  serve env when set (p647 decode-parity directive: the
#                  verify-decoder v2->v5 flip A/B and the K2/K3 packed-
#                  dequant reverts at serve time; unset = the engine's
#                  per-format defaults — v2 for mxfp4, v5+K2/K3 for
#                  mxfp8/mxk8v4 — the certified cert25zb line).
#   ARC_MXKV_V5_TFLOOR / ARC_MXKV_V5_SPLITS / ARC_MXKV_V5_BN passed
#                  into the serve env when set (p647 Phase 7 closing
#                  rung: the v5 split-depth/tile tune surface — TFLOOR=2
#                  is the r193 banked winner, pending e2e/default flip;
#                  unset = certified defaults 4/256/per-format BN).
#   VLLM_ARC_GRAPH_EXEC_DB passed into the serve env when set (p635 D1:
#                  unset = patch default ON (graphs captured x2 into the
#                  shared pool, replays alternate — torch 2.13 same-exec
#                  replay blocks on the prior launch); 0 = stock
#                  single-buffer replay, the A/B control)
ARC_IMAGE=${ARC_IMAGE:-vllm-arc:v0.30.0-b70}
ARC_NAME=${ARC_NAME:-arc-test}
ARC_GRAPH=${ARC_GRAPH:-0}
ARC_SPEC=${ARC_SPEC:-3}
# P6.47 posture (r168 discriminator, 2026-11-13): LMCache's prefix-reload
# path re-quantizes V on write-back; e2m1-V (mxfp4/mxk8v4) does not survive
# the second quantization — r161 m4q ARC_LMC=1 banked essay-rehit REP-LOOP
# garble on full+rehit faces while r168's byte-identical posture with
# ARC_LMC=0 came back CLEAN on all 4 classes with deterministic hashes.
# P-H2 ROOT-CAUSE REPEAL (r249, 2026-11-26): the r168 garble was NOT
# re-quantization — the lmcint adapter classed MX packed-row pools as
# standard geometry (512 vs 544 B/token, a 32 B/token cumulative
# store/restore misaddress); fixed in the fork-owned adapter and
# validated byte-exact (re-hit A/A, zero transfer errors, the exact
# r240b kill sequence clean). LEGAL since the P-H4 posture-aware
# engine gate (r253); the auto-off default survives on perf grounds
# only (below). P6.47 Phase 5, r176 amendment (2026-11-13): the
# earlier class-wide auto-off was narrowed back to the e2m1-V lanes.
# The r176 clean A/B on cert25za (replica vs ARC_LMC=0, m8, rungs
# {8192,32768} n1) measured the LMCache store cost at 26 ms TTFT @8K
# / 259 ms @32K with ITL unchanged — the p620 off-thread store worker
# keeps the fp16-expanded stores OFF the prefill critical path
# (stores overlap decode), so the r172 m8 TTFT +2.97 s reading
# (instrumented leg, first-request cold effects) does not reproduce
# under matched clean conditions. P6.47 Phase 6 (2026-11-18)
# extends the auto-off to ALL MX lanes including mxfp8: the r176 A/B
# shows LMC-off is e2e-neutral-to-positive on mxfp8 (ITL unchanged,
# TTFT −26/−259 ms, store worker + blob capacity freed), and the
# decode-parity goal runs the MX lanes LMCache-free by posture. The
# r249 re-hit win (6.18->1.89 s wall on warm re-hit) is the measured
# upside available at explicit ARC_LMC=1. F1b (MX-native LMCache
# storage, pinned dep) stays a documented lane for future
# cross-request prefix-reuse workloads.
KVD_EFF=${ARC_KVDTYPE:-fp8_e4m3}
case "$KVD_EFF" in
  mxfp4|mxk8v4|mxfp8) MX_LANE=1 ;;
  *) MX_LANE=0 ;;
esac
if [ -z "${ARC_LMC:-}" ] && [ "$MX_LANE" = 1 ]; then
  ARC_LMC=0
  echo "NOTE: ARC_LMC auto-off for ARC_KVDTYPE=$KVD_EFF (MX lane perf posture r176: ITL unchanged, 26/259 ms TTFT store tax saved; the r168 garble reason repealed at P-H2/r249 — the lane is legal + byte-exact under the P-H4 posture-aware gate)"
elif [ "${ARC_LMC:-1}" = 1 ] && [ "$MX_LANE" = 1 ]; then
  echo "NOTE: ARC_LMC=1 forced on ARC_KVDTYPE=$KVD_EFF — legal + byte-exact since the r249 interop (P-H4 posture-aware gate); r176 store tax on cold faces, r249 re-hit win 6.18->1.89 s on warm"
fi
ARC_LMC=${ARC_LMC:-1}
ARC_GMU=${ARC_GMU:-0.8}
ARC_MAXLEN=${ARC_MAXLEN:-262144}
ARC_MNBT=${ARC_MNBT:-8192}
ARC_MAXSEQS=${ARC_MAXSEQS:-64}
ARC_PORT=${ARC_PORT:-8000}
ARC_MODEL=${ARC_MODEL:-/models/qwen3.8-27b-fp8}
ARC_SERVED=${ARC_SERVED:-qwen3.8-27b-fp8}
# NOTE: unset-only default (`-`, not `:-`) — an explicitly EMPTY ARC_QUANT is
# the config-driven posture (P6.26) and must not collapse to fp8.
# r358c: capture caller-unset BEFORE the fp8 default so the qwen4 family
# resolution below (checkpoint-native) can distinguish "leg did not say"
# from "leg said fp8 explicitly".
ARC_QUANT_WAS_SET=${ARC_QUANT+set}
ARC_QUANT=${ARC_QUANT-fp8}
ARC_FP8=${ARC_FP8:-0}
# r362: capture caller-unset BEFORE the float16 default (the qwen38 lane's
# certified bytes, r266) so the qwen4 family resolution below
# (checkpoint-native) can distinguish "leg did not say" from "leg said
# float16 explicitly" -- the r358c ARC_QUANT pattern verbatim.
ARC_DTYPE_WAS_SET=${ARC_DTYPE+set}
ARC_DTYPE=${ARC_DTYPE:-float16}
ARC_SPEC_METHOD=${ARC_SPEC_METHOD:-}
# r358 (P7.4 qwen4 first serve): 1 = append --language-model-only (the
# pinned core's NATIVE text-only mode -- the header knob doc above).
# 0/unset emits NO flag: the stock multimodal posture byte-identical.
ARC_TEXTONLY=${ARC_TEXTONLY:-0}
RIG=/root/build

# Refusal posture (p30 merge): MTP-on (ARC_SPEC>0) is a P2-candidate
# posture — allowed by default; its validation IS the §10 P2 spec-leg row.
# (The pre-P3 ARC_LMC refusal gate is retired: p40..p43 landed and the
# cache posture is certified — ARC_LMC=1 is now the default.)
if [ "$ARC_SPEC" != 0 ] && [ "$ARC_GRAPH" = 0 ]; then
  echo "NOTE: ARC_SPEC=$ARC_SPEC with ARC_GRAPH=0 — non-champion combo (D v133 runs MTP"
  echo "with FULL_DECODE_ONLY graphs); allowed for spec-eager A/B isolation only."
fi
# Depth guard (no-unevidenced law): only depths with certification legs
# (r42 k4 / r43 k5 / r46t k3) are bootable; 0 = MTP off.
case "$ARC_SPEC" in
  0|3|4|5) ;;
  *) echo "REFUSE: ARC_SPEC='$ARC_SPEC' — expected 0 (off) or MTP depth 3/4/5"; exit 3;;
esac

# --- container: create if absent (W14 pattern: persistent container, serve
# via exec — fast re-boots between legs; same device/ipc/net posture as the
# validated radiance-test container). privileged + oneCCL env = the universal
# validated TP2 posture on this rig: both donor lines boot it identically
# (radiance-test W14 env == lsv-test iexperimental v1.0.0 env, byte-compared
# 2026-10-27; CCL_ZE_IPC_EXCHANGE=pidfd is what keeps oneCCL's ze_fd_manager
# off the opendir device walk that kills non-privileged TP2 init). ---
# Container freshness law: the serve container must come from $ARC_IMAGE. A
# stale container from a previous leg's image silently runs old code — the
# p2r3 leg (2026-10-27) reproduced a fixed defect verbatim because the new
# image was built but the old container was reused (zero new-code log lines
# was the tell). Recreate whenever the container is missing OR its image
# differs from the requested one.
WANT_IMG_ID=$(docker image inspect "$ARC_IMAGE" --format '{{.Id}}') || {
  echo "REFUSE: image $ARC_IMAGE not present" >&2; exit 2; }
# Model-mount freshness (P6.26): the /models/target bind source is part of
# the container identity — a container built for another ARC_MODEL serves
# the wrong weights just as silently as a stale image does.
HAVE_IMG_ID=$(docker inspect "$ARC_NAME" --format '{{.Image}}' 2>/dev/null || true)
HAVE_MODEL_SRC=$(docker inspect "$ARC_NAME" --format '{{range .Mounts}}{{if eq .Destination "/models/target"}}{{.Source}}{{end}}{{end}}' 2>/dev/null || true)
# skin label: template changes with same image+model must also recreate
# (P6.28 — label-based, mirrors the model-mount freshness law)
HAVE_SKIN=$(docker inspect "$ARC_NAME" --format '{{index .Config.Labels "arc_skin"}}' 2>/dev/null || true)
# r358b: the PLE store mount joins the container identity the same way
# (a container built without the /pleoffload mount would silently miss
# the paged PLE store; a container built WITH it must not keep serving
# dense when the knob clears)
HAVE_PLE=$(docker inspect "$ARC_NAME" --format '{{index .Config.Labels "arc_ple"}}' 2>/dev/null || true)
# Chat template (OPTIONAL, in-repo copy at assets/chat_template_qwen38_high.jinja):
# without it the engine uses the checkpoint's own template — default xhigh
# thinking is identical; only OpenAI-style reasoning_effort high/max/none
# requests differ (they 400 without the shim). On the rig the template is
# present and the certified line mounts it (r43_serve_k5.sh parity).
#
# P6.28 serving-skin knobs (ARC_TEMPLATE / ARC_RPARSER / ARC_TPARSER):
# UNSET = the certified qwen skin, byte-identical (defaults below) -- ON
# QWEN BOOTS ONLY. EMPTY (e.g. `ARC_RPARSER= `) omits the flag so the
# model-native skin applies -- gemma-4 has no reasoning channel and ships
# no chat template. A PATH in ARC_TEMPLATE mounts that file for
# --chat-template (gemma-4 route: assets/chat_template_gemma4.jinja,
# canonical start_of_turn format).
# r272 GEMMA SKIN LAW (standing directive 2026-11-28): a gemma boot NEVER
# inherits the qwen defaults. Mixing the qwen chat template or the qwen
# parsers into gemma testing is forbidden ("violence"): explicit qwen
# template/parser values on a gemma boot die boot-loud, and where no
# matching gemma skin is provided the skin is FULLY REMOVED -- no
# template mount, no parser flags, the checkpoint-native posture --
# never substituted with a foreign one.
# r272: the skin defaults resolve per model family
# r358: the qwen4 family joins (the skin-law symmetry -- see the header)
case "${ARC_SERVED:-x}|${ARC_MODEL:-x}" in
  *gemma*) ARC_FAMILY=gemma ;;
  *qwen4*|*Qwen4*) ARC_FAMILY=qwen4 ;;  # capital variant: a HF-default-style
  # "Qwen4-..." mount must not silently fall to family=qwen and inherit the
  # qwen38 skin -- the skin guards key off the family resolution
  *)       ARC_FAMILY=qwen ;;
esac
if [ "$ARC_FAMILY" = gemma ] && [ "${ARC_TEMPLATE+set}" != set ]; then
  # UNSET on gemma = fully removed (never the qwen default template). An
  # EXPLICIT __qwen_default__ or qwen path on a gemma boot is NOT the
  # removed class -- it reaches the FATAL guards in the case block below.
  ARC_TEMPLATE=""
fi
if [ "$ARC_FAMILY" = qwen4 ] && [ "${ARC_TEMPLATE+set}" != set ]; then
  # r358 skin-law symmetry: UNSET on qwen4 = checkpoint-native (never the
  # qwen38 default template -- ANOTHER MODEL's). An EXPLICIT
  # __qwen_default__ or qwen3-family path reaches the FATAL guards below.
  ARC_TEMPLATE=""
fi
if [ "$ARC_FAMILY" = qwen4 ] && [ "$ARC_QUANT_WAS_SET" != set ]; then
  # r358c: the skin-law symmetry extended to the QUANT posture. The
  # Qwen4-35B-A3B-FP8 recipe command passes NO --quantization flag: the
  # checkpoint's own fp8 block scheme ([128,128], activation dynamic) IS
  # the serving posture, and a CLI --quantization fp8 override NULLIFIES
  # the parsed quantization_config (the r358b paged re-leg printed
  # quantization=fp8, quantization_config=None -- the experts were built
  # without block-scale params, the other half of the W8A16-rename death).
  # UNSET on qwen4 = checkpoint-native (empty = flag omitted). An EXPLICIT
  # value (any) still wins -- leg-level re-quant overrides stay possible.
  ARC_QUANT=""
fi
if [ "$ARC_FAMILY" = qwen4 ] && [ "$ARC_DTYPE_WAS_SET" != set ]; then
  # r362: the skin-law symmetry extended to the DTYPE posture. The recipe
  # command passes NO --dtype flag, and the checkpoint declares its native
  # dtype via the NEW transformers field (text_config.dtype='bfloat16') --
  # the pinned core's ModelArchConfigConvertorBase.get_torch_dtype reads
  # exactly that (the r362 live probe in the p74b image:
  # R362_ENGINE_DTYPE_READ torch.bfloat16), so the engine auto-resolves
  # bf16. The qwen38 lane's certified float16 default OVERRIDES that to
  # fp16, and the official nvidia reference hardcodes
  # params_dtype=torch.bfloat16 for every HyperConnectionConfig (the r354
  # extraction nvidia/model.py:353/:561 -- our port byte-faithful), so an
  # fp16 engine meets bf16 HC weights and the FIRST real forward dies:
  # hyperconnection.py:144 "expected mat1 and mat2 to have the same dtype,
  # but got: c10::Half != c10::BFloat16" (the r360 re-leg profile-run RED;
  # the defect hid behind the three earlier deaths -- the profile run had
  # never executed a real forward before). UNSET on qwen4 =
  # checkpoint-native (empty = flag omitted). An EXPLICIT value still
  # wins -- dtype-override legs stay possible.
  ARC_DTYPE=""
fi
ARC_TEMPLATE=${ARC_TEMPLATE-__qwen_default__}
CT_SRC="$RIG/v127_stage/chat_template_qwen38_high.jinja"
CT_MOUNT=""
CT_FLAG=""
case "$ARC_TEMPLATE" in
  __qwen_default__)
    if [ "$ARC_FAMILY" = gemma ]; then
      echo "FATAL: ARC_TEMPLATE=__qwen_default__ on a gemma boot -- the qwen chat"
      echo "template is forbidden on gemma (skin law, standing directive 2026-11-28);"
      echo "set ARC_TEMPLATE=<gemma template> or leave it unset for the fully-removed skin"
      exit 1
    fi
    if [ "$ARC_FAMILY" = qwen4 ]; then
      echo "FATAL: ARC_TEMPLATE=__qwen_default__ on a qwen4 boot -- the qwen3.8 chat"
      echo "template is ANOTHER MODEL's skin (the r358 skin-law symmetry); leave it"
      echo "unset for the checkpoint-native qwen4 skin"
      exit 1
    fi
    if [ -f "$CT_SRC" ]; then
      CT_MOUNT="-v $CT_SRC:/root/chat_template_qwen38_high.jinja:ro"
      CT_FLAG="--chat-template /root/chat_template_qwen38_high.jinja"
    else
      echo "NOTE: chat template not found at $CT_SRC — serving WITHOUT it (optional"
      echo "OpenAI reasoning_effort compat; in-repo copy: assets/chat_template_qwen38_high.jinja)"
    fi ;;
  "") : ;;  # explicitly no template — checkpoint-native skin (also the
      # gemma/qwen4-unset resolution: the fully-removed lawful skin)
  *)  if [ "$ARC_FAMILY" = gemma ]; then
        case "$(basename "$ARC_TEMPLATE")" in
          *qwen*)
            echo "FATAL: qwen chat template '$ARC_TEMPLATE' on a gemma boot --"
            echo "forbidden (skin law, standing directive 2026-11-28); use a gemma"
            echo "template (assets/chat_template_gemma4.jinja) or unset for native"
            exit 1 ;;
        esac
      fi
      if [ "$ARC_FAMILY" = qwen4 ]; then
        case "$(basename "$ARC_TEMPLATE")" in
          *qwen3*)
            echo "FATAL: qwen3-family chat template '$ARC_TEMPLATE' on a qwen4 boot --"
            echo "ANOTHER MODEL's skin (the r358 skin-law symmetry); use the qwen4"
            echo "checkpoint's own template or leave it unset for checkpoint-native"
            exit 1 ;;
        esac
      fi
      if [ -f "$ARC_TEMPLATE" ]; then
        CT_BASE=$(basename "$ARC_TEMPLATE")
        CT_MOUNT="-v $ARC_TEMPLATE:/root/$CT_BASE:ro"
        CT_FLAG="--chat-template /root/$CT_BASE"
      else
        echo "FATAL: ARC_TEMPLATE path not found: $ARC_TEMPLATE"; exit 1
      fi ;;
esac
if [ "$HAVE_IMG_ID" != "$WANT_IMG_ID" ] || [ "$HAVE_MODEL_SRC" != "$ARC_MODEL" ] || [ "$HAVE_SKIN" != "$ARC_TEMPLATE" ] || [ "$HAVE_PLE" != "${ARC_PLE_NVME:-}" ]; then
  HAVE_SRC=${HAVE_IMG_ID:7:12}
  [ -n "$HAVE_SRC" ] || HAVE_SRC=none
  docker rm -f "$ARC_NAME" >/dev/null 2>&1 || true
  echo "ARC_CONTAINER_FRESH image=$ARC_IMAGE id=${WANT_IMG_ID:7:12} model=$ARC_MODEL ple=${ARC_PLE_NVME:-none} (recreated from $HAVE_SRC)"
  # Boot block = the validated bytes (rig r46t_campaign.sh:54-63 /
  # r42/r46_soak.sh:33-42): --privileged --network host --ipc host, 5
  # mounts, and the 2 boot-layer -e vars of the 25-var chain (the other
  # 23 are exported in the exec block below). --shm-size 16g: the 64g of
  # the r42/r46 rigs is far beyond TP2 IPC need and breaks 64 GB-RAM
  # hosts (close-out F, 2026-11-10; validated by the r138 report run).
  docker run -d --name "$ARC_NAME" \
    --label arc_skin="$ARC_TEMPLATE" \
    --label arc_ple="${ARC_PLE_NVME:-}" \
    --privileged --network host --ipc host \
    --shm-size 16g \
    -v "$ARC_MODEL":/models/target:ro \
    ${ARC_PLE_NVME:+-v "$ARC_PLE_NVME":/pleoffload:ro} \
    ${ARC_MXKV_OVERLAY:+-v "$ARC_MXKV_OVERLAY":/opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/mx_kv:ro} \
    ${ARC_PD_PLATFORM:+-v "$ARC_PD_PLATFORM":/opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/platform.py:ro} \
    ${ARC_PD_ENVS:+-v "$ARC_PD_ENVS":/opt/venv/lib/python3.12/site-packages/vllm_gaudi/envs.py:ro} \
    ${ARC_PD_GATE:+-v "$ARC_PD_GATE":/opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmc_mx_boot_gate.py:ro} \
    ${ARC_PD_LMCDIAG_DET:+-v "$ARC_PD_LMCDIAG_DET":/opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py:ro} \
    ${ARC_PD_LMCDIAG_AD:+-v "$ARC_PD_LMCDIAG_AD":/opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py:ro} \
    ${ARC_MXKV_WHEEL_DIR:+-v "$ARC_MXKV_WHEEL_DIR":/wheels:ro} \
    $CT_MOUNT \
    -v /root/build/neo_cache:/root/.neo_cache \
    -v /root/build/triton_cache:/root/.triton_cache \
    -v /root/build/inductor_cache:/root/.inductor_cache \
    -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
    -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
    --entrypoint /bin/bash "$ARC_IMAGE" -c 'sleep infinity'
fi
# r299 (fp8-KV continuation override leg): opt-in file hook. The
# override's impl module is NEW in the image's patches/ tree, so unlike
# the ARC_PD_* single-FILE mounts (existing paths) it cannot ride a -v
# bind (docker shadows a nonexistent dest as a directory); docker cp
# into the just-created container is race-free -- the engine has not
# started. Unset = no line, the container is byte-identical to stock.
# LAUNCH LAW (r299 launch-3 fix, 2026-12-01): the `${...:+...;}` form is
# FORBIDDEN for top-level commands -- a `;` inside a parameter expansion
# is a LITERAL character in the expanded word (expansion results are
# never re-parsed as syntax), so the original one-liner ran
#   docker cp <src> arc-r299:...patches/fp8_cont.py';'
# and wrote the module as "fp8_cont.py;" -- a silent wrong-name file and
# ModuleNotFoundError in both workers (the exec-block env passthroughs
# with the same shape are SAFE: the inner `bash -c` re-parses the `;`).
# The explicit if-form also banks the landing md5 into boot.txt (the
# evidence that would have caught this at launch-1).
if [ -n "${ARC_FP8_CONT_FILE:-}" ]; then
  docker cp "$ARC_FP8_CONT_FILE" "$ARC_NAME":/opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/fp8_cont.py
  docker exec "$ARC_NAME" md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/fp8_cont.py
fi
docker exec "$ARC_NAME" pkill -f "vllm serve" 2>/dev/null || true
# Wait out the old engine: /health can answer for seconds after pkill, and a
# fresh leg's health probe would race it and "pass" against a corpse.
for _ in $(seq 1 60); do
  curl -sf "http://127.0.0.1:$ARC_PORT/health" >/dev/null 2>&1 || break
  sleep 1
done
sleep 2

GRAPH_ENV=""
COMPILATION_FLAG=""
if [ "$ARC_GRAPH" = 1 ]; then
  # Standing rig law (plan Appendix F): VLLM_XPU_ENABLE_XPU_GRAPH=1 on all
  # graph legs. P1 posture = FULL_DECODE_ONLY pool identical to the
  # D-champion certified set (54/64-size discipline lands with p12/p32).
  GRAPH_ENV="export VLLM_XPU_ENABLE_XPU_GRAPH=1;"
  # "mode":"none" is part of the certified line (rig r43_serve_k5.sh /
  # r46t active_serve3.sh): NO torch.compile — decode-only cudagraphs only.
  COMPILATION_FLAG="--compilation-config '{\"mode\":\"none\",\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,20,25,30,35,40,45,48,50,55,60,64,65,70,75,80,85,90,95,96,100,105,110,112,115,120,125,128,130,135,140,145,150,155,160,165,170,175,180,185,190,192,195,200,205,210,215,220,224,225,230,235,240,245,250,255,256,260,265,270,275,280,285,290,295,300,305,310,315,320]}'"
fi
# r360 (P7.4): on a qwen4-family boot with ARC_GRAPH=0 the compilation
# flag carries mode:none too -- TRUE eager, no torch.compile. The bare
# ARC_GRAPH=0 posture passes NO flag, so the engine default
# (VLLM_COMPILE + inductor + the aot path) wraps the qwen4 text model
# -- and the p74b first-serve re-leg proved boot-loud that the trace
# dies at torch dynamo ConstraintViolationError "(input_ids.size()[0],
# positions.size()[1])" inside vllm/compilation/decorators.py:674
# aot_compile (the weights load itself SUCCEEDED -- the r358c fixes
# both proven; the death is purely the compile lane). The qwen38
# incumbent compiles cleanly under the same default; qwen4 compile
# support is its own later measured rung (P7.8 battery prep). The
# skin-law symmetry extended: the qwen4 eager posture never inherits
# the default compile any more than the qwen38 template.
if [ "$ARC_FAMILY" = qwen4 ] && [ "$ARC_GRAPH" != 1 ]; then
  COMPILATION_FLAG="--compilation-config '{\"mode\":\"none\"}'"
fi
# the resolved compile posture for the P7 posture line (trailing field,
# prefix-parse-safe: the r358 leg gates grep "ARC_SERVE_P7 textonly=")
P7_COMPILE=default
if [ "$ARC_FAMILY" = qwen4 ]; then
  if [ "$ARC_GRAPH" = 1 ]; then P7_COMPILE=graph; else P7_COMPILE=none; fi
fi

# r364 (P7.4): the QSA selection-path posture -- the skin-law symmetry
# extended to the SELECTION path (the fourth application). UNSET on qwen4 =
# the torch.topk chain (IEXP_QSA_FUSED_TOPK=0): the fused kernel's
# runtime-rank form is oracle-RED at the qwen4 indexer geometry
# (block_topk=512 at rows=1088 -- knockout census short, late-rank -1-block
# junk surviving past the fill, run-to-run nondeterministic, the probe17
# signature at scale; tools/ar/r363_topk_dynamic_probe.py, evidence
# /root/build/logs/r363_probe_20261205_173023), while the chain it
# replaces (W13I: qsa_top_k_per_row_xpu masked_fill+topk + the
# grid-parallel expand) is correct by construction and shape-agnostic --
# the expand compiled in 1-2 s at qwen4 geometry in the r362 boot (a
# request-time lazy specialization is a tolerable one-off spike, unlike
# the fused topk's minutes-long one that blew the 60 s sample_tokens RPC
# timeout). UNSET on qwen38/gemma = NO export line: the engine default
# ("1" = fused) is the qwen38 certified perf backbone and stays
# byte-identical. An EXPLICIT ARC_QSA_FUSED value always wins on every
# family (1 = fused -- the fixed-kernel re-leg override; 0 = chain).
# The export rides the exec block (the ${...:+...;} literal-; law is
# safe there -- the inner bash -c re-parses it; $FP8_ENV/$GRAPH_ENV
# precedent).
QSA_TOPK_EXPORT=""
if [ "$ARC_FAMILY" = qwen4 ] && [ "${ARC_QSA_FUSED:-0}" != 1 ]; then
  QSA_TOPK_EXPORT="export IEXP_QSA_FUSED_TOPK=0;"
elif [ -n "${ARC_QSA_FUSED:-}" ]; then
  QSA_TOPK_EXPORT="export IEXP_QSA_FUSED_TOPK=${ARC_QSA_FUSED};"
fi
P7_TOPK=default
if [ "$ARC_FAMILY" = qwen4 ]; then
  if [ "${ARC_QSA_FUSED:-0}" = 1 ]; then P7_TOPK=fused; else P7_TOPK=chain; fi
fi

# r368 (P7.5): the PLE host-cache budget -- the WHOLE-TABLE-CACHE
# posture. The pager's host LRU tier defaults to the donor's 8 GB
# (ple_nvme.py PleCacheConfig.from_env, VLLM_PLE_CACHE_GB default 8;
# the tier caches int6 table pages only -- the scales file reads
# direct), but the staged qwen4 int6 store is 15,360,344,064 B =
# exactly 3,750,084 whole 4 KiB pages; 15 GiB (3,932,160 pages) covers
# the entire table with headroom, so past first touch every PLE
# lookup is a host-RAM hit and the NVMe read path retires in steady
# state. The live rig budget is trivial (377 GB total / ~280 GB
# available at the r367 baseline; the 15 GiB ceiling is ~5% of
# available). Family-neutral like ARC_PLE_NVME (only the qwen4 paged
# PLE path reads the env) and meaningful only when the store is
# mounted; unset exports NO line and the 8 GB donor default stands
# byte-identical. The export rides the exec block ($QSA_TOPK_EXPORT
# precedent); the resolved posture renders on the ARC_SERVE_P7
# plecache= field.
PLE_CACHE_EXPORT=""
P7_PLEC=default
if [ -n "${ARC_PLE_CACHE_GB:-}" ]; then
  PLE_CACHE_EXPORT="export VLLM_PLE_CACHE_GB=${ARC_PLE_CACHE_GB};"
  P7_PLEC="${ARC_PLE_CACHE_GB}g"
fi

# r372 indexer-KV-dtype knob (P7.6): the compressed QSA indexer cache's
# element dtype. Upstream recipe form (recipes.vllm.ai/Qwen/Qwen4-35B-A3B):
# `--attention-config.indexer_kv_dtype fp8` -- the COMPRESSED cache only;
# the raw key ring stays BF16 ALWAYS (the r371 form probe: FORM_PICK=
# implicit, zero kernel edits -- the shipped store/scorer kernels carry
# fp8 storage bit-exact). Our pinned base wheel carries no --attention-
# config arg surface, so the same semantic rides the family-neutral env
# pass-through (the ARC_PLE_CACHE_GB precedent): accepted values
# auto/bfloat16 (the byte-identical donor default) and fp8/fp8_e4m3
# (float8_e4m3fn storage; the wheel's own QSAStateBackend menu carries
# the same four strings). Only the qwen4 QSA path reads the env
# (indexer_qsa.py resolve); unset exports NO line and the bf16 default
# stands byte-identical. The export rides the exec block
# ($PLE_CACHE_EXPORT precedent); the resolved posture renders on the
# ARC_SERVE_P7 idxdtype= field and the engine's own construction-time
# record proves the resolved dtype in the worker voice (x2 ranks).
IDX_DTYPE_EXPORT=""
P7_IDXD=default
if [ -n "${ARC_INDEXER_KV_DTYPE:-}" ]; then
  IDX_DTYPE_EXPORT="export VLLM_QSA_INDEXER_KV_DTYPE=${ARC_INDEXER_KV_DTYPE};"
  P7_IDXD="${ARC_INDEXER_KV_DTYPE}"
fi

XG_FLAG=""
if [ "${VLLM_ARC_XG_COMPACT:-0}" = 1 ]; then
  XG_FLAG="--structured-outputs-config '{\"backend\":\"xgrammar\",\"disable_any_whitespace\":true}'"
fi

# r358 text-only flag (P7.4): --language-model-only ONLY when explicitly
# requested; 0/unset emits NO flag (the stock multimodal posture is
# byte-identical to the pre-knob script).
TEXTONLY_FLAG=""
if [ "$ARC_TEXTONLY" = 1 ]; then
  TEXTONLY_FLAG="--language-model-only"
fi

# Quantization flag (P6.26): default emits the incumbent's certified
# --quantization fp8. ARC_QUANT="" (empty) omits the flag so the
# checkpoint's quantization_config resolves the method itself — required
# for compressed-tensors/quark legs where a CLI override would either
# misresolve or bypass the checkpoint's own scheme map.
QUANT_FLAG="--quantization $ARC_QUANT"
if [ -z "$ARC_QUANT" ]; then
  QUANT_FLAG=""
fi

# r362: dtype flag. ARC_DTYPE="" (empty -- the qwen4 checkpoint-native
# resolution above) omits the flag so the engine's auto resolution reads
# the checkpoint's own dtype (get_torch_dtype -> text_config.dtype). Every
# other lane keeps its certified explicit --dtype float16 byte-identical.
DTYPE_FLAG="--dtype $ARC_DTYPE"
if [ -z "$ARC_DTYPE" ]; then
  DTYPE_FLAG=""
fi

# Online-quant ignore list (P6.30): upstream-native --quantization-config
# JSON passed through to the engine (resolve_quantization_config merges
# quantization_config.ignore over the online shorthand base,
# config/quantization.py:276). Used by online-MX legs on the qwen VL
# checkpoint: the vision tower MLP (linear_fc2 input 4304 -> 2152 @TP2)
# violates the MX block-32 rule (online/mxfp4.py:102); the validated
# offline mxfp8 checkpoint additionally keeps all GDN linear_attn
# projections and mtp.fc in bf16 — this knob mirrors that exclusion set.
# JSON quoting mirrors SPEC_FLAG (single quotes survive the bash -c layer).
QUANTCFG_FLAG=""
if [ -n "${ARC_QUANTCFG:-}" ]; then
  QUANTCFG_FLAG="--quantization-config '${ARC_QUANTCFG}'"
fi

# Parser skin (P6.28): unset = the certified qwen3 parsers -- ON QWEN
# BOOTS ONLY; EMPTY (`ARC_RPARSER= ` / `ARC_TPARSER= `) omits the flag(s)
# for models with no reasoning channel / tool format (gemma-4). Tool-
# choice rides the tool parser (enable-auto-tool-choice requires one).
# r272 skin law: on gemma, unset = FULLY REMOVED (no parser flags) and
# qwen parser values die boot-loud -- never the qwen defaults.
if [ "$ARC_FAMILY" = gemma ]; then
  case "${ARC_RPARSER-}" in *qwen*)
    echo "FATAL: ARC_RPARSER='$ARC_RPARSER' (qwen reasoning parser) on a gemma"
    echo "boot -- forbidden (skin law, standing directive 2026-11-28); set a gemma"
    echo "parser or leave it unset for the fully-removed skin"
    exit 1 ;;
  esac
  case "${ARC_TPARSER-}" in *qwen*)
    echo "FATAL: ARC_TPARSER='$ARC_TPARSER' (qwen tool parser) on a gemma boot --"
    echo "forbidden (skin law, standing directive 2026-11-28); set a gemma parser or"
    echo "leave it unset for the fully-removed skin"
    exit 1 ;;
  esac
  RP_FLAG=""; TP_FLAG=""
  if [ -n "${ARC_RPARSER-}" ]; then RP_FLAG="--reasoning-parser $ARC_RPARSER"; fi
  if [ -n "${ARC_TPARSER-}" ]; then TP_FLAG="--tool-call-parser $ARC_TPARSER --enable-auto-tool-choice"; fi
elif [ "$ARC_FAMILY" = qwen4 ]; then
  # r358 skin-law symmetry: qwen4's UNSET parser posture = fully removed
  # (no flags -- the checkpoint-native skin; an explicit parser name
  # passes through for the CORE's own registry to validate at boot).
  # qwen3-family parser values are ANOTHER MODEL's parsers -- FATAL.
  case "${ARC_RPARSER-}" in *qwen3*)
    echo "FATAL: ARC_RPARSER='$ARC_RPARSER' (a qwen3 reasoning parser) on a qwen4"
    echo "boot -- ANOTHER MODEL's skin (the r358 skin-law symmetry)"
    exit 1 ;; esac
  case "${ARC_TPARSER-}" in *qwen3*)
    echo "FATAL: ARC_TPARSER='$ARC_TPARSER' (a qwen3 tool parser) on a qwen4 boot --"
    echo "ANOTHER MODEL's skin (the r358 skin-law symmetry)"
    exit 1 ;; esac
  RP_FLAG=""; TP_FLAG=""
  if [ -n "${ARC_RPARSER-}" ]; then RP_FLAG="--reasoning-parser $ARC_RPARSER"; fi
  if [ -n "${ARC_TPARSER-}" ]; then TP_FLAG="--tool-call-parser $ARC_TPARSER --enable-auto-tool-choice"; fi
else
  RP_FLAG="--reasoning-parser ${ARC_RPARSER-qwen3}"
  if [ -z "${ARC_RPARSER-unset}" ]; then RP_FLAG=""; fi
  TP_FLAG="--tool-call-parser ${ARC_TPARSER-qwen3_coder} --enable-auto-tool-choice"
  if [ -z "${ARC_TPARSER-unset}" ]; then TP_FLAG=""; fi
fi

# P6.24 opt-in pass-through (cert10 overlay): default 0 emits NO env line —
# the certified default posture serves the stock allreduce (proven
# FP8_ENV_SET=0 at the cert10 gate). =1 appends the single overlay env to
# the exec block (read by the patched libccl at the first large AR).
# r417 ablation passthrough: overrides the RESOLVED compilation flag (the
# pure-eager leg keeps mode:none with no XPU-graph env line).
if [ -n "${ARC_ABL_COMPILATION_FLAG:-}" ]; then
  COMPILATION_FLAG="$ARC_ABL_COMPILATION_FLAG"
fi
FP8_ENV=""
if [ "$ARC_FP8" = 1 ]; then
  FP8_ENV="export CCL_SYCL_ALLREDUCE_FP8=1;"
fi

# MTP (p30): spec config, CLI flag not env — rig /root/serve_lmc_v133.sh:53
# parity. Depth = ARC_SPEC — default 3 (r46t recommendation), 4 = the certified
# D value (plan Appendix F champion chain). The draft side resolves entirely inside
# upstream 0.30: qwen3_5 model_type -> Qwen3_5MTP arch, n_predict from
# text_config.mtp_num_hidden_layers (p30 README assessment) — no draft-model
# path, the head ships inside the target checkpoint (mtp.* weights).
#
# P6.17 CERTIFIED draft-sampling posture (upstream-config-native on the
# pinned 0.30.0 wheel; spec config key draft_sample_method,
# config/speculative.py:588): DEFAULT (unset) = probabilistic drafting =
# sampled drafts + rejection-ratio verify — the certified posture on every
# measured face (p617 campaign: t1.0-xhigh 4-way agg +29% over greedy at
# fp8, uniform solo streams — no 26-tok/s collapse legs — and the
# mathematically-correct target distribution; greedy drafts + sampled
# verify is biased at temperature). ARC_SPEC_METHOD=greedy is the OPT-OUT
# historical posture (the pre-P6.17 certified bytes, behavior
# byte-identical at t0: drafts are plain argmax at temp 0 (gumbel.py:102,117)
# and verify accepts iff draft==target argmax
# (rejection_sampler_utils.py:571-585) — measured in-band on every dtype).
# Residual on TQ dtypes: rare divergent-trajectory requests can still
# collapse (~26 tok/s) — worst-case-sensitive fleets use fp8 (whose sampled
# face improves under this posture) or cooler sampling. Any value other
# than "greedy" = default posture (no unevidenced config surface).
SPEC_METHOD_FLAG=",\"draft_sample_method\":\"probabilistic\""
if [ "$ARC_SPEC_METHOD" = "greedy" ]; then
  SPEC_METHOD_FLAG=""
fi
# r383 (P7.7): the recipe index-share knob. Default-identical: UNSET
# (or any value other than 1) leaves the spec config at the r372 byte
# form; ARC_SPEC_INDEX_SHARE=1 appends the qwen4 recipe field (the
# r382 survey: the wheel has it at speculative.py:430, the staged
# checkpoint config does NOT -- a real CLI override, never native).
SPEC_INDEX_FLAG=""
if [ "${ARC_SPEC_INDEX_SHARE:-}" = "1" ]; then
  SPEC_INDEX_FLAG=",\"index_share_for_mtp_iteration\":true"
fi
SPEC_FLAG=""
if [ "$ARC_SPEC" != 0 ]; then
  SPEC_FLAG="--speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":$ARC_SPEC$SPEC_METHOD_FLAG$SPEC_INDEX_FLAG}'"
fi

# LMCache (P3, certified posture): the D-champion kv-transfer config — exact
# bytes of the certified line (rig /root/build/r42/r43_serve_k5.sh:53) — plus
# the 10-var LMCACHE_* chain as one set (plan Appendix E; keep as a set).
# P6.3 adds the 10th: LMCACHE_TRACK_USAGE=false (telemetry default-ON law,
# header comment above).
LMC_ENV=""
LMC_FLAG=""
if [ "$ARC_LMC" = 1 ]; then
  # LMCACHE_MAX_LOCAL_CPU_SIZE=16 (GB): close-out F 2026-11-10 — the 100 GB
  # virtual reservation of the r42 rig breaks 64 GB-RAM hosts; 16 GB keeps
  # a meaningful CPU tier with headroom for weights load + page cache.
  LMC_ENV="export LMCACHE_USE_EXPERIMENTAL_API=True; export LMCACHE_MAX_LOCAL_CPU_SIZE=16; export LMCACHE_LOCAL_CPU=True; export LMCACHE_EVICT_POLICY=lr_u; export LMCACHE_CHUNK_SIZE=1024; export LMCACHE_SAVE_DECODE_CACHE=True; export LMCACHE_MIN_RETRIEVE_TOKENS=1024; export LMCACHE_LOG_LEVEL=INFO; export LMCACHE_DISABLE_PINNED_MEMORY=1; export LMCACHE_TRACK_USAGE=false;"
  LMC_FLAG="--kv-transfer-config '{\"kv_connector\":\"LMCacheConnectorV1\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"use_native\":true,\"lmcache.extra_config\":{\"mamba_pool_ratio\":2}},\"engine_id\":\"arc-p40\"}'"
fi

# arc7 native fastcycle (r212a): optional wheel pre-install -- inert
# unless ARC_MXKV_WHEEL is set (path INSIDE the container).
if [ -n "${ARC_MXKV_WHEEL:-}" ]; then
  docker exec "$ARC_NAME" /opt/venv/bin/pip install --quiet --force-reinstall --no-deps "$ARC_MXKV_WHEEL" \
    || { echo "ARC_MXKV_WHEEL_INSTALL_FAIL"; exit 1; }
fi

docker exec -d "$ARC_NAME" bash -c "
export PYTHONHASHSEED=0
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=${ARC_RPC_TIMEOUT:-${ARC_RPC:-300}}  # p628: ARC_RPC_TIMEOUT knob (300 stock; envs.py:242 execute-model RPC watchdog; r108y face120k died at 300.5s); ARC_RPC accepted as the legacy alias -- ~20 r127-r266 runners/gates pass the short name, so without it the 1200 s watchdog never applied (r264 banked the no-op)
export ZE_AFFINITY_MASK=0,1
export LD_LIBRARY_PATH=/opt/venv/lib:/opt/venv/lib/python3.12/site-packages/torch/lib
# oneCCL TP2 block — identical in W14 incumbent and D lsv-test (validated
# posture, cited above); provenance: rig container env inspect 2026-10-27.
export CCL_ENABLE_SYCL_KERNELS=1
export CCL_ZE_IPC_EXCHANGE=pidfd
export CCL_TOPO_P2P_ACCESS=1
export CCL_TOPO_FABRIC_VERTEX_CONNECTION_CHECK=0
export CCL_SYCL_ALLGATHERV_SMALL_THRESHOLD=131072
export CCL_SYCL_ALLGATHERV_SCALEOUT_THRESHOLD=1048576
export CCL_SYCL_ALLGATHERV_TMP_BUF=0
export CCL_SYCL_ALLREDUCE_TMP_BUF=0
$FP8_ENV
export ARC_TRACE_FLIP=1
${ARC_MXFP4_MODE:+export ARC_MXFP4_MODE=${ARC_MXFP4_MODE};}
${ARC_MXFP8_MODE:+export ARC_MXFP8_MODE=${ARC_MXFP8_MODE};}
${ARC_SKINNY_M:+export ARC_SKINNY_M=${ARC_SKINNY_M};}
${VLLM_ARC_LMC_MX_GATE:+export VLLM_ARC_LMC_MX_GATE=${VLLM_ARC_LMC_MX_GATE};}
${VLLM_ARC_GRAPH_EXEC_DB:+export VLLM_ARC_GRAPH_EXEC_DB=${VLLM_ARC_GRAPH_EXEC_DB};}
${ARC_MXKV_VERIFY_DECODER:+export ARC_MXKV_VERIFY_DECODER=${ARC_MXKV_VERIFY_DECODER};}
${ARC_MXKV_NATIVE:+export ARC_MXKV_NATIVE=${ARC_MXKV_NATIVE};}
${ARC_MXKV_NATIVE_MINLEN:+export ARC_MXKV_NATIVE_MINLEN=${ARC_MXKV_NATIVE_MINLEN};}
${ARC_MXKV_VPROBE:+export ARC_MXKV_VPROBE=${ARC_MXKV_VPROBE};}
${ARC_MXKV_DIRECTBF16:+export ARC_MXKV_DIRECTBF16=${ARC_MXKV_DIRECTBF16};}
${ARC_MXKV_NSPLIT:+export ARC_MXKV_NSPLIT=${ARC_MXKV_NSPLIT};}
${ARC_MXKV_P64NATIVE:+export ARC_MXKV_P64NATIVE=${ARC_MXKV_P64NATIVE};}
${ARC_MXKV_K2:+export ARC_MXKV_K2=${ARC_MXKV_K2};}
${ARC_MXKV_K3:+export ARC_MXKV_K3=${ARC_MXKV_K3};}
# r229: the r224a ARC_MXKV_AB diagnostic instrument passthrough
# (engine env-gated default-off; AB_N caps banked payloads, AB_MINSL is
# the seqlen floor — cert27 bakes the instrument, the serve script
# forwards its knobs; r229a first run aborted ab_armed=0 without these)
${ARC_MXKV_AB:+export ARC_MXKV_AB=${ARC_MXKV_AB};}
${ARC_MXKV_AB_N:+export ARC_MXKV_AB_N=${ARC_MXKV_AB_N};}
${ARC_MXKV_AB_MINSL:+export ARC_MXKV_AB_MINSL=${ARC_MXKV_AB_MINSL};}
# P6.47 Phase 7 closing rung (r193 verdict): the v5 split-depth/tile
# tune surface — TFLOOR 2 banked the universal winner at the T1 cells
# (-9..-13% at <=8K G1, neutral 32K/G8); SPLITS/BN ride along for
# future tuning legs. Unset = certified defaults (4/256/per-format).
${ARC_MXKV_V5_TFLOOR:+export ARC_MXKV_V5_TFLOOR=${ARC_MXKV_V5_TFLOOR};}
${ARC_MXKV_V5_SPLITS:+export ARC_MXKV_V5_SPLITS=${ARC_MXKV_V5_SPLITS};}
${ARC_MXKV_V5_BN:+export ARC_MXKV_V5_BN=${ARC_MXKV_V5_BN};}
# r266: the FA2 dispatch-route A/B knob (see the header). Unset = no env
# line, the served process env is byte-identical to the pre-knob script.
${ARC_ATTN_FA2:+export ARC_ATTN_FA2=${ARC_ATTN_FA2};}
# r417 ablation passthrough (a LEG-DERIVED copy of the r386 harness; the
# standing harness is never edited); the value is export-ready inner text.
${ARC_ABL_ENV:+export ${ARC_ABL_ENV};}
# r299: the fp8-KV continuation-override opt-in (the routing branch in
# vllm_gaudi/xpu/platform.py reads it; 1 = route fp8/fp8_e4m3 KV to the
# Fp8Cont backend). Unset = no env line, stock routing byte-identical.
${ARC_FP8_CONT:+export ARC_FP8_CONT=${ARC_FP8_CONT};}
# r358b: the PLE NVMe pager dir (the qwen4 lane's paged PLE posture --
# the header knob doc; the in-container path is FIXED at /pleoffload so
# the port's pager finds the staged store). Unset = no env line, the
# dense posture byte-identical.
${ARC_PLE_NVME:+export VLLM_PLE_NVME_DIR=/pleoffload;}
# r386 (P7.7 spec+graph): the W13b fused-draft arm passthrough.
# draft_quant.py reads IEXP_W13B at MODULE level (:48, inside the
# serve process) -- the rig-host env never crosses docker exec;
# this line is the only vehicle. 1 -> _install_fused_draft() at the
# Qwen4ExpMTP.load_weights seam (mtp.py:496) patches
# QSAMetadataBuilder: supports_draft_decode_metadata_update=True +
# the per-metadata relaunch closure -> the speculator's fused draft
# loop :605-645 runs the k steps inside ONE captured FULL decode
# graph, the :120 per-step-rebuild fallback bypassed (the r385
# survey bank, results/2026-12-08-p77-r385-graphsurvey). UNSET = no
# env line, the served env byte-identical (the default-identity
# law); the arm rides the draft load path -- inert on spec-off.
${IEXP_W13B:+export IEXP_W13B=${IEXP_W13B};}
$PLE_CACHE_EXPORT
$IDX_DTYPE_EXPORT
$LMC_ENV
$GRAPH_ENV
$QSA_TOPK_EXPORT
exec /opt/venv/bin/vllm serve --model /models/target \
  --served-model-name $ARC_SERVED \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization $ARC_GMU \
  --max-model-len $ARC_MAXLEN \
  --max-num-batched-tokens $ARC_MNBT \
  --max-num-seqs $ARC_MAXSEQS \
  --block-size 64 \
  $DTYPE_FLAG \
  $QUANT_FLAG \
  $QUANTCFG_FLAG \
  --kv-cache-dtype ${ARC_KVDTYPE:-fp8_e4m3} \
  --mamba-ssm-cache-dtype float16 \
  --mamba-cache-mode=align \
  --enable-prefix-caching \
  --trust-remote-code \
  $RP_FLAG \
  $TP_FLAG \
  $CT_FLAG \
  $TEXTONLY_FLAG \
  --no-disable-hybrid-kv-cache-manager \
  $LMC_FLAG \
  $COMPILATION_FLAG \
  $SPEC_FLAG \
  $XG_FLAG \
  --port $ARC_PORT \
  > /root/serve_full.log 2>&1"

echo "ARC_SERVE_LAUNCHED image=$ARC_IMAGE name=$ARC_NAME model=$ARC_MODEL served=$ARC_SERVED quant=${ARC_QUANT:-<config-driven>} qcfg=${ARC_QUANTCFG:-} graph=$ARC_GRAPH spec=$ARC_SPEC gmu=$ARC_GMU maxlen=$ARC_MAXLEN mnbt=$ARC_MNBT seqs=$ARC_MAXSEQS fp8=$ARC_FP8 xgc=${VLLM_ARC_XG_COMPACT:-0} tmpl=${ARC_TEMPLATE-__qwen_default__} rp=${ARC_RPARSER-<qwen3>} tp=${ARC_TPARSER-<qwen3_coder>} port=$ARC_PORT $(date +%H:%M:%S)"
# r266: the A/B knobs on their own line (the launch line above keeps its
# byte layout — gates and pull tools parse it).
echo "ARC_SERVE_KNOBS dtype=${ARC_DTYPE:-<config-driven>} kvdtype=${ARC_KVDTYPE:-fp8_e4m3} attn_fa2=${ARC_ATTN_FA2:-1} $(date +%H:%M:%S)"
# r272: the RESOLVED skin on its own line -- the family + the effective
# template/parser posture AFTER the skin-law resolution (the launch
# line's tmpl/rp/tp literals are the raw-env renders; on gemma-unset
# they do not show the removal). tmpl=<native> rp=<none> tp=<none> =
# the fully-removed lawful gemma skin; p266_skin_audit.py reads this
# line as the resolved posture proof.
echo "ARC_SERVE_SKIN family=$ARC_FAMILY tmpl=${ARC_TEMPLATE:-<native>} rp=${ARC_RPARSER:-<none>} tp=${ARC_TPARSER:-<none>} $(date +%H:%M:%S)"
# r358: the P7 text-only posture on its own line (the launch/knobs/skin
# lines keep their byte layouts -- pull tools parse them).
# r360: the resolved COMPILE posture joins as a trailing field (the
# qwen4 eager boot resolves to none -- see the r360 block above).
# r364: the resolved QSA SELECTION posture joins as the trailing field
# (chain on qwen4-unset -- the fused kernel is oracle-RED at block_topk
# 512; default = fused on the other lanes).
# r368: the resolved PLE host-cache posture joins as the trailing
# field (default = the donor 8 GB LRU budget; <N>g = the explicit
# whole-table-cache budget).
echo "ARC_SERVE_P7 textonly=$ARC_TEXTONLY compile=$P7_COMPILE topk=$P7_TOPK plecache=$P7_PLEC idxdtype=$P7_IDXD $(date +%H:%M:%S)"
