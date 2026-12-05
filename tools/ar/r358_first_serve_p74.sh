#!/bin/bash
# r358_first_serve_p74.sh -- the P7.4 FIRST SERVE of Qwen4-35B-A3B on the
# p74b candidate image (vllm-arc:v0.30.0-b70-p74b, the r359 build on the
# r358c content commit 3b51130d). The P7 phase set: P7.0 analysis (r353)
# -> P7.1 reference extraction (r354) -> P7.2 radiance port (r355) ->
# P7.3 qwen4_moe wiring (r356) -> P7.4 build (r357 p74 + the r358c
# fixes + the r359 p74b re-cut) + THIS leg (the re-leg; the r358 dense
# RED and the r358b paged RED are banked history at their own rig
# homes).
#
# WHAT THIS LEG PROVES (the r356 VERDICT's designed boundary): the lazy
# registration paths resolve against OUR REAL INSTALL (not the harness
# importlib forms) and resolve_model_cls runs against a real ModelConfig:
# the boot itself is the gate -- a broken lazy path, a broken config
# adapter, or a weights-load failure all die boot-loud. Then the first
# real generations on the raw completions face (template-less, the r358
# skin-law symmetry: UNSET template = checkpoint-native, UNSET parsers =
# both flags omitted -- the chat/template surface is its own later
# increment; the checkpoint ships its own template at
# tokenizer-compat/chat_template.jinja).
#
# R358B (the PLE-pager enablement, 2026-12-05): the FIRST dense boot died
# boot-loud at the weights loader -- ValueError 'no module or parameter
# named ngram_embedding.weight_scale' -- because the checkpoint ships
# the 20.5 GB n-gram table as 128 fp8 shards + a BF16 per-tensor scale
# and the core's dense PLEVocabParallelEmbedding allocates `weight`
# only (the dense path could never hold the table on 32 GB B70s anyway:
# the port's own design serves it from the staged int6 store). The
# re-leg runs the PAGED posture: ARC_PLE_NVME=/pleoffload_q4a3b (staged
# by tools/ar/r358b_stage_ple_qwen4.py, R358B_STAGE_OK + the
# random-2000 re-read content gate; sizes 15,360,344,064 B int6 +
# 1,280,028,672 B scales, exact) -> mounted read-only at the fixed
# in-container /pleoffload + VLLM_PLE_NVME_DIR exported (the
# ple_layer.py pager + PleScalesFile; cache_gb 8 default). The boot's
# ngram_embedding.* tensors are consumed without allocation (paged
# mode); the pager serves lookups through the host LRU tier.
#
# R358C (the paged-RED root-cause fixes, PR #322 -- THIS re-leg runs
# on the p74b image, the r359 re-cut): the r358b paged boot proved the
# pager (the PLE ValueError GONE; the serve.log envs.py WARNING
# "Unknown vLLM environment variable detected: VLLM_PLE_NVME_DIR" is
# the positive proof the env reached the serve process) then died one
# layer deeper at the routed-experts load -- TWO defects, both fixed:
#   (1) IMAGE-side, the r359 re-cut: model.py carried the radiance
#       flash-next W8A16-rename crutch (_normalize_w8a16_scale_suffix)
#       renaming checkpoint .weight_scale_inv -> .weight_scale; this
#       checkpoint ships plain fp8 BLOCK quant ([128,128], dynamic)
#       whose names are already the load-time param names (the
#       official r354-extracted load_weights applies no rename).  The
#       crutch is REMOVED; the p74b in-image assert proves it absent.
#   (2) SERVE-side, the r358c quant posture: the boot passed
#       --quantization fp8 (the qwen38 lane default) which NULLIFIES
#       the parsed quantization_config (the engine config printed
#       quantization=fp8, quantization_config=None -- experts built
#       without block-scale params).  serve_arc_b70.sh now resolves
#       UNSET ARC_QUANT on a qwen4 boot to checkpoint-native (the
#       flag omitted -- the recipe's own command); the launch line
#       renders quant=<config-driven>, gated by R358_QUANT_OK.
# The leg gates fixed with it: R358_PLE_ENV now greps the SERVE.LOG
# envs.py WARNING (the docker-exec env census probed a FRESH shell,
# not the serve process -- the r358b gate false-fail class), and the
# r359 re-leg banked at p74_r359_firstserve_p74b (its own RED record:
# the r358c fixes proven live, the weights load GREEN, the compile
# death) and the r360 re-leg banked at p74_r360_firstserve (its own RED
# record: the compile fix PROVEN live -- the engine config printed
# CompilationMode.NONE -- and the boot one layer deeper again). Each
# re-leg banks at its own home -- banks immutable: the r358 dense-RED,
# r358b paged-RED, r359 compile-RED and r360 dtype-RED evidence stay
# untouched at p74_r358_firstserve_dense_red + p74_r358_firstserve +
# p74_r359_firstserve_p74b + p74_r360_firstserve; THIS rung
# banks at p74_r362_firstserve.
#
# R360 (the compile-posture fix, serve-script-side -- the p74b image
# bytes are UNCHANGED): the r359 re-leg proved BOTH r358c fixes live
# -- the routed-experts weights load SUCCEEDED (the W8A16 rename gone
# + the checkpoint-driven quant resolution; the engine config printed
# quantization=fp8 with the CLI flag omitted) -- and then died ONE
# LAYER DEEPER in the profile run: the bare ARC_GRAPH=0 posture passes
# NO --compilation-config, so the engine default (VLLM_COMPILE mode 3
# + inductor + the aot path, decorators.py:674) wrapped OUR ported
# Qwen4ExpModel and its trace died boot-loud at dynamo
# ConstraintViolationError "(input_ids.size()[0], positions.size()[1])"
# (the @support_torch_compile dynamic_arg_dims marking -- the SAME
# decorator form the official r354 reference carries; the qwen38
# incumbent compiles cleanly under the same default). serve_arc_b70.sh
# r360: a qwen4-family EAGER boot carries mode:none (TRUE eager -- the
# compile lane is its own later measured rung; the certified graph
# posture already carries mode:none). Gates: R358_COMPILE_OK boots on
# the ARC_SERVE_P7 compile=none line (pre-launch) AND the engine's own
# CompilationMode.NONE in serve.log (post-boot, the positive proof).
#
# R362 (the dtype-posture fix, serve-script-side -- the p74b image bytes
# UNCHANGED): the r360 re-leg proved the compile fix live (the engine
# config printed CompilationMode.NONE) and then died ONE LAYER DEEPER
# again, at the FIRST REAL FORWARD: hyperconnection.py:144
# "expected mat1 and mat2 to have the same dtype, but got: c10::Half !=
# c10::BFloat16" (profile_run -> _dummy_run -> model.py:1152 -> :613 ->
# :380 attn_hc.mix) -- the engine ran dtype=torch.float16 while the
# hyper-connection linears' weights are bf16. The port is exonerated:
# the official r354-extracted nvidia/model.py:353/:561 hardcodes
# params_dtype=torch.bfloat16 in every HyperConnectionConfig (our port
# byte-faithful), so the official engine must resolve bf16 for this
# checkpoint -- and it does: the checkpoint declares its dtype via the
# NEW transformers field text_config.dtype='bfloat16' (no torch_dtype
# anywhere), the pinned core's ModelArchConfigConvertorBase
# .get_torch_dtype reads exactly that, and the live r362 probe
# (tools/ar/r362_dtype_probe.py, run in the p74b image against the
# released config.json through the REAL adapter wiring) printed
# R362_ENGINE_DTYPE_READ torch.bfloat16. The fp16 came from
# serve_arc_b70.sh's own ARC_DTYPE float16 DEFAULT -- the qwen38 lane's
# certified bytes (r266) leaking into the qwen4 boot, the r358c defect
# class a third time (the recipe's own command passes NO --dtype; the
# defect had hidden behind the three earlier deaths -- the profile run
# had never executed a real forward before r360). serve_arc_b70.sh
# r362: the skin-law symmetry extended to the DTYPE posture -- UNSET
# ARC_DTYPE on a qwen4 boot resolves to checkpoint-native (empty = the
# flag omitted); an EXPLICIT value still wins (dtype-override legs stay
# possible); the knobs line renders dtype=<config-driven>. Gates:
# R358_DTYPE_OK boots on the ARC_SERVE_KNOBS dtype=<config-driven> line
# (pre-launch) AND the engine's own dtype=torch.bfloat16 in serve.log
# (post-boot, the positive proof -- the r360 RED engine line read
# dtype=torch.float16).
#
# R364 (the QSA selection-path posture, serve-script-side -- the p74b
# image bytes UNCHANGED, the r360 deferral pattern): the r362 re-leg
# booted GREEN END-TO-END (health-200, identity, dtype=bfloat16, TRUE
# eager, PLE env) and died at the FIRST REAL GENERATION -- and the r363
# GPU oracle (run 3, the r363c instrumented build, evidence
# /root/build/logs/r363_probe_20261205_173023) proved the runtime-rank
# fused kernel BROKEN at the qwen4 indexer geometry: block_topk=512 at
# rows=1088 fails on THREE independent capture points -- the knockout
# census short (post-call -inf count 424757 vs 424876 expected), late-
# rank -1-block junk (-4/-3/-2) surviving where the fill must have
# covered, and same-input re-runs differing run-to-run (the probe17
# "knockout stores unobserved, nondeterministic selections" signature
# at scale; every rows<=9 cell bit-exact, including the same kernel at
# block_topk=16). The COMPILE side of r363 is PROVEN (FORM_OK, every
# first call < 15 s vs the minutes-long unroll), but correctness at
# scale is not there yet -- the fused-kernel fix is its own measured
# rung. First-serve runs the KNOWN-CORRECT chain the fused kernel
# replaces (W13I: qsa_top_k_per_row_xpu masked_fill+torch.topk+copy_ +
# the grid-parallel expand -- both shape-agnostic; the expand compiled
# 1-2 s at qwen4 geometry in the r362 boot, so its request-time lazy
# specialization is a tolerable one-off spike, unlike the fused topk's
# minutes-long one that blew the 60 s sample_tokens RPC timeout).
# serve_arc_b70.sh r364: the skin-law symmetry extended to the
# SELECTION path -- UNSET on qwen4 exports IEXP_QSA_FUSED_TOPK=0 (the
# chain); UNSET on qwen38/gemma = NO export line (the engine default
# "1" = fused, the qwen38 certified perf backbone, byte-identical); an
# EXPLICIT ARC_QSA_FUSED value always wins (1 = fused, the fixed-kernel
# re-leg override). Gates: R358_TOPK_OK boots on the ARC_SERVE_P7
# topk=chain line (pre-launch) + the fused-kernel name count 0 in
# serve.log (the fused path never taken, banked telemetry) + PROMPT_OK
# (the end-to-end arbiter -- a real generation is impossible through
# the RED fused path at this geometry).
#
# POSTURE (the uniform boot interface, defaults = certified posture
# unless a leg needs otherwise):
#   ARC_TEXTONLY=1  --language-model-only, the pinned core's NATIVE
#                  text-only mode (the recipe's own "enable Text only
#                  to skip the vision encoder"): the vision tower builds
#                  as StageMissingLayer and no ViT weights load. The
#                  unused-weights warning listing the vision weights is
#                  the POSITIVE evidence of the skip (banked, no gate).
#   ARC_PLE_NVME=/pleoffload_q4a3b  the staged int6 PLE store (the
#                  r358b paged posture -- see the R358B block above;
#                  the leg PREFLIGHT gates the store's existence and
#                  exact sizes before anything boots).
#   ARC_SPEC=0    MTP off -- MTP is P7.7 (the mtp block ships in the
#                  checkpoint: hybrid full_attention, 1 layer).
#   ARC_GRAPH=0   eager first, the radiance first-serve precedent
#                  (RADIANCE_PORT.md v13f) -- graphs later.
#   ARC_LMC=0     the LMCache lane is NOT part of the first serve (the
#                  connector interop with the qwen4 MoE KV geometry is
#                  unmeasured; explicit 0 because the script default
#                  is 1).
#   ARC_KVDTYPE unset -> fp8_e4m3 (the fp8-first r353/GB10 precedent;
#                  nvfp4-by-measurement is P7.6).
#   ARC_QUANT UNSET (the r358c posture): the qwen4 family resolution
#                  in serve_arc_b70.sh omits --quantization entirely =
#                  checkpoint-native (the recipe's own serve command;
#                  the r358c fix -- a CLI fp8 override NULLIFIES the
#                  parsed quantization_config, the r358b paged death's
#                  other half; config md5 e60c338b9d205870348ee0a3f09a2c6d,
#                  the released config.json the r359 in-image assert
#                  parses with its fp8 block scheme asserted).
#   ARC_DTYPE UNSET (the r362 posture): the qwen4 family resolution in
#                  serve_arc_b70.sh omits --dtype entirely =
#                  checkpoint-native bf16 (the engine auto reads the
#                  checkpoint's own text_config.dtype='bfloat16' -- the
#                  r362 probe proof R362_ENGINE_DTYPE_READ; the explicit
#                  fp16 default built a Half engine against the bf16
#                  hyper-connection weights and the first real forward
#                  died at hyperconnection.py:144, the r360 RED).
#   IEXP_* unset -- the qwen4 tree's own defaults: IEXP_EXPERT_OFFLOAD
#                  OFF (experts resident at TP2), IEXP_W8I_PLE_PREFETCH
#                  ON (the W8j step-start PLE staging; rig RAM 379G/279G
#                  available vs the 20.5G n-gram table posture).
#                  THE ONE DELIBERATE EXCEPTION (r364):
#                  IEXP_QSA_FUSED_TOPK=0 exported by the serve script's
#                  qwen4 resolution (see the R364 block) -- the
#                  torch.topk chain until the fused-kernel rung lands.
#
# W14 discipline: docker stop radiance-test before the leg (it owns
# host port 8000 -- W14-owns-port-8000 law: gate health on /v1/models
# IDENTITY, never /health alone); the EXIT trap restores W14 via the
# CLEAN recipe (r262_w14_restore.sh: restart -> lock-only dir cleanup ->
# GPU-free wait -> serve -> health + ONE REAL generation; never stop a
# restore boot inside its first ~3 min -- stale-baton law). Foreign
# containers (radiance-test, vxk-arc3-builder, litellm-proxy) are
# never killed -- radiance-test is STOPPED (docker stop, graceful) and
# RESTORED by the trap.
#
# Gates (GATE_FAIL is a count; LEG_VERDICT GREEN = zero):
#   R358_MANIFEST_OK     p74b_fork_sha=3b51130d + built_by=r359 (the
#                        r358c content commit, the crutch-free model.py)
#   R358_SERVESCRIPT_OK  the rig's serve_arc_b70.sh = the r364 build
#                        e959ac5db16c923b56d3093e46346ac1 (the skin-law
#                        symmetry + ARC_TEXTONLY + ARC_PLE_NVME knobs
#                        + the qwen4 checkpoint-native QUANT posture
#                        + the qwen4 eager compile=none posture
#                        + the qwen4 checkpoint-native DTYPE posture
#                        + the qwen4 topk=chain selection posture)
#   R358_PLE_STORE_OK    the staged int6 store exists at exact sizes
#                        (preflight refuse -- run the r358b staging first)
#   R358_PLE_MOUNT/ENV   the container created WITH the /pleoffload
#                        mount (the FRESH ple= echo) + the serve.log
#                        envs.py WARNING line proving the serve
#                        process itself read VLLM_PLE_NVME_DIR (the
#                        r358c gate fix: the docker-exec env census
#                        probed a fresh shell, not the serve process)
#   R358_SKIN_OK         boot.txt shows family=qwen4 tmpl=<native>
#                        rp=<none> tp=<none> + ARC_SERVE_P7 textonly=1
#   R358_QUANT_OK        boot.txt shows quant=<config-driven> on the
#                        ARC_SERVE_LAUNCHED line (the r358c posture:
#                        the --quantization flag omitted, the
#                        checkpoint's own fp8 block scheme drives)
#   R358_COMPILE_OK      boot.txt shows compile=none on the ARC_SERVE_P7
#                        line (the r360 posture) + serve.log shows the
#                        engine's own CompilationMode.NONE (TRUE eager,
#                        no torch.compile wrap of the qwen4 text model)
#   R358_DTYPE_OK        boot.txt shows dtype=<config-driven> on the
#                        ARC_SERVE_KNOBS line (the r362 posture) +
#                        serve.log shows the engine's own
#                        dtype=torch.bfloat16 (the r360 RED engine line
#                        read dtype=torch.float16)
#   R358_TOPK_OK         boot.txt shows topk=chain on the ARC_SERVE_P7
#                        line (the r364 posture) + the fused-kernel
#                        name count 0 in serve.log (the path never
#                        taken) + PROMPT_OK (the end-to-end arbiter)
#   R358_BOOT_OK         health-200 + EngineCore alive + tracebacks=0
#   R358_IDENTITY_OK     /v1/models carries the served name (the
#                        port-8000 corpse law)
#   R358_TEXT_OK         3x PROMPT_OK + LP_NAN 0 + LP_N>=1 + no
#                        traceback (the r149/r271 battery form, abs mode)
#   R358_PARIS_OK        the temp-0 capital probe answers Paris (the
#                        qwen absolute form; a raw-face miss is banked
#                        RED and steers the chat/template increment)
#   R358_KHEALTH_OK      zero kernel-fault dmesg lines at/after the
#                        leg mark (the r264 form)
#   R358_W14_RESTORE_OK  the trap restore reached HEALTH_OK/GEN_OK or
#                        ALREADY_HEALTHY
# Banked evidence (no gate, the record): the arch string in serve.log,
# the unused-vision-weights warning (the text-only skip proof), the
# IEXP_* container-env census (expect ZERO lines -- the r364 selection
# env lives in the SERVE PROCESS env, not the container env; the
# r358c fresh-shell lesson: the census proves nothing about the serve
# process posture -- that proof is the P7 topk=chain line + the fused
# name count + PROMPT_OK), the fused-kernel name count in serve.log
# (expect 0 -- the path never taken; the r362 bank showed the
# jit_monitor lines), RAM before/after, the full serve.log docker-cp'd
# to the bank dir.
#
# Launch (ship + launch in SEPARATE ssh calls, md5-verified ship -- the
# serve script + this runner ship together; the image is the r359 p74b,
# unchanged by r360/r362/r364):
#   scp tools/serve_arc_b70.sh rig:/root/build/
#   scp tools/ar/r358_first_serve_p74.sh rig:/root/build/
#   ssh rig: md5sum /root/build/serve_arc_b70.sh   # e959ac5d...
#   ssh rig: md5sum /root/build/r358_first_serve_p74.sh   # verify
#   ssh rig: mkdir -p /root/build/p74_r364_firstserve
#   ssh rig: nohup setsid bash /root/build/r358_first_serve_p74.sh \
#     > /root/build/p74_r364_firstserve/leg.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -uo pipefail
R=/root/build
IMG=vllm-arc:v0.30.0-b70-p74b
CNAME=arc-p74
MODEL=/models/qwen4-35b-a3b-fp8
SERVED=qwen4-35b-a3b-fp8
D=$R/p74_r364_firstserve
GATE_FAIL=0
SERVE_MD5=e959ac5db16c923b56d3093e46346ac1   # the r364 build (the qwen4 topk=chain selection posture)
PLE_DIR=/pleoffload_q4a3b
mkdir -p "$D"

# ---- the r301 canonical forms (kernel health, W14 restore, boot wait,
# the text battery) ----
kmark() { cut -d' ' -f1 /proc/uptime | cut -d. -f1; }
khealth() {  # $1 = bank dir $2 = kernel mark $3 = label
  local T0=$2 N=""
  dmesg 2>/dev/null | awk -v t0="$T0" \
    '{ s = $1; gsub(/[][]/, "", s); if ((s + 0) >= (t0 + 0)) print }' \
    | grep -E 'Engine reset|exec queue reset|devcoredump|GPU HANG|[Dd]evice lost' \
    > "$1/kernel_faults.txt" || true
  N=$(wc -l < "$1/kernel_faults.txt")
  echo "kernel_fault_lines=$N" >> "$1/markers.txt" 2>/dev/null || true
  echo "KHEALTH: $3 kernel_fault_lines=$N (label $3)"
  [ "$N" = "0" ]
}

w14_restore() {
  docker rm -f $CNAME >/dev/null 2>&1
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
    echo "W14_RESTORE_SKIPPED (arc leg in flight -- its trap owns the restore)"
    return 0
  fi
  # the clean recipe (r264/r262): restart, delete the lock-only JIT dirs,
  # GPU-free wait, serve, health + ONE REAL generation. r262 blocks until
  # healthy or FAIL -- never stop it inside its first ~3 min.
  mkdir -p $R/logs
  bash $R/r262_w14_restore.sh > $D/w14_restore.log 2>&1
  local rc=$?
  grep -hE "^W14_(STALE_BATON_DIRS_REMOVED|SERVE_LAUNCHED|HEALTH_OK|GEN_OK|GEN_FAIL|RESTORE_FAIL|FINAL|ALREADY_HEALTHY)" \
    $D/w14_restore.log || true
  echo "W14_RESTORE rc=$rc $(date -u +%Y-%m-%dT%H:%M:%SZ) log=$D/w14_restore.log"
}
trap w14_restore EXIT

gcount() {
  local c
  c=$(docker exec $CNAME grep -c "$1" /root/serve_full.log 2>/dev/null)
  echo "${c:-0}" | head -1
}

boot_wait() {  # $1 = label; 210 polls x 10s = 35 min
  local i=0 ok="" SEEN=0 ABSENT=0
  while [ $i -lt 210 ]; do
    curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1 && { ok=1; break; }
    if ! docker inspect $CNAME >/dev/null 2>&1; then
      ABSENT=$((ABSENT+1)); [ "$ABSENT" -gt 5 ] && { echo "[$1] CONTAINER_ABSENT poll=$i"; break; }
    else ABSENT=0; fi
    if docker exec $CNAME pgrep -f EngineCore >/dev/null 2>&1; then SEEN=1; else
      local tb; tb=$(gcount "Traceback (most recent call last)")
      [ "${tb:-0}" -gt 0 ] && { echo "[$1] TRACEBACK poll=$i"; break; }
      [ "$SEEN" = 1 ] && [ $i -gt 12 ] && { echo "[$1] ENGINE_DEAD poll=$i"; break; }
    fi
    i=$((i + 1)); sleep 10
  done
  [ "$ok" = "1" ]
}

text_battery() {  # $1 = leg dir $2 = served model -- the r149 3-prompt
  # temp-0 battery, completions face, abs mode: every request rides
  # logprobs=1 (the r271 law) and the battery gates LP_NAN==0 + LP_N>=1
  # per prompt + 3x PROMPT_OK + no traceback + P1 Paris.
  local CD=$1 mdl=$2
  : > "$CD/probe.out"
  for q in "What is the capital of France? Answer with just the city name." \
           "Write a Python function that returns the n-th Fibonacci number using iteration." \
           "Name three chemical elements that are gases at room temperature."; do
    curl -s -m 180 http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
      -d "{\"model\":\"$mdl\",\"prompt\":\"$q\",\"max_tokens\":64,\"temperature\":0,\"logprobs\":1}" \
      | python3 -c 'import json,math,sys
r=json.load(sys.stdin); c=r["choices"][0]; t=c.get("text") or ""
lp=(c.get("logprobs") or {}); vals=[x for x in (lp.get("token_logprobs") or []) if x is not None]
n=sum(1 for v in vals if isinstance(v,float) and math.isnan(v))
print("PROMPT_OK", len(t), repr(t[:160]), "LP_N", len(vals), "LP_NAN", n)' >> "$CD/probe.out" 2>&1
  done
  cat "$CD/probe.out"
  grep -q "PROMPT_OK" "$CD/probe.out" || { echo "TEXT_BATTERY: FAIL (no PROMPT_OK) $CD"; GATE_FAIL=$((GATE_FAIL+1)); return; }
  [ "$(grep -c PROMPT_OK "$CD/probe.out" || true)" = "3" ] || { echo "TEXT_BATTERY: FAIL (missing answers) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  local LPNAN LPN0
  LPNAN=$(grep -cE "LP_NAN [1-9]" "$CD/probe.out" || true)
  LPN0=$(grep -cE "LP_N 0 " "$CD/probe.out" || true)
  [ "${LPNAN:-0}" = "0" ] || { echo "LP_NAN: FAIL ($LPNAN prompts with nan logprobs -- the r268c corruption class) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  [ "${LPN0:-0}" = "0" ] || { echo "LP_NAN: FAIL ($LPN0 prompts returned no logprobs -- vacuous logprob gate) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  grep -q "Paris" "$CD/probe.out" || { echo "P1_PARIS: FAIL $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  grep -q "Traceback" "$CD/probe.out" && { echo "TEXT_BATTERY: FAIL (traceback) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  sha256sum "$CD/probe.out" > "$CD/probe.sha256"
}

# ---- preflight ----
echo "R358_FIRSTSERVE_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG model=$MODEL served=$SERVED bank=$D"
KM=$(kmark); echo "kernel_mark=$KM"
free -g > "$D/ram_before.txt" 2>/dev/null || true

docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74b_fork_sha=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74b_fork_sha=3b51130d" \
  || { echo "R358_MANIFEST_STALE (no p74b_fork_sha=3b51130d -- the r358c content commit)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74b_built_by=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74b_built_by=r359" \
  || { echo "R358_NOT_THE_R359_BUILD"; exit 1; }
# the crutch-absence preflight: grep -c prints the count even on exit 1
# (zero matches), so the capture is the count; NO grep -q pipeline (the
# pipefail SIGPIPE false-negative law) and empty output = file absent
CRUTCHN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "_normalize_w8a16_scale_suffix(" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/model.py' 2>/dev/null)
CRUTCHN=$(echo "${CRUTCHN:-MODEL_PY_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$CRUTCHN" = "0" ] \
  || { echo "R358_MANIFEST_CRUTCH_PRESENT (count='$CRUTCHN' -- the p74 defect in the image, wrong build)"; exit 1; }
echo "R358_MANIFEST_OK (p74b @ 3b51130d, r359 build, crutch-free model.py)"

RM=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1)
[ "${RM:-x}" = "$SERVE_MD5" ] \
  || { echo "R358_SERVESCRIPT_REFUSED (rig=$RM want=$SERVE_MD5 -- the r362 skin-law + TEXTONLY + PLE-pager + checkpoint-native-QUANT + eager-compile-none + checkpoint-native-DTYPE build)"; exit 1; }
echo "R358_SERVESCRIPT_OK ($SERVE_MD5)"

# ---- the staged PLE store (the r358b paged posture): refuse a missing
# or wrong-sized store BEFORE anything boots -- a truncated table would
# surface as short-page reads mid-serve, boot-loud is cheaper here. ----
PT=$(stat -c %s "$PLE_DIR/ple_ngram.int6" 2>/dev/null || echo -n)
[ "$PT" = "15360344064" ] \
  || { echo "R358_PLE_STORE_REFUSED (int6 size '${PT:-absent}' != 15360344064 -- run the r358b staging first)"; exit 1; }
PS=$(stat -c %s "$PLE_DIR/ple_ngram.scales.f16" 2>/dev/null || echo -n)
[ "$PS" = "1280028672" ] \
  || { echo "R358_PLE_STORE_REFUSED (scales size '${PS:-absent}' != 1280028672)"; exit 1; }
echo "R358_PLE_STORE_OK ($PLE_DIR: int6 $PT B + scales $PS B)"

if docker ps --format '{{.Names}}' | grep -q '^arc-'; then
  echo "R358_REFUSED (an arc leg is already live -- never a second leg)"; exit 1
fi

# ---- W14 stop (owns host port 8000; stopped, never killed) ----
docker stop radiance-test
echo "R358_W14_STOPPED $(date -u +%H:%M:%SZ)"

# ---- the serve launch (the uniform boot interface; the launch echoes
# land in boot.txt -- the SKIN + P7 lines are GATES, the posture record) ----
env ARC_IMAGE=$IMG ARC_NAME=$CNAME \
    ARC_MODEL=$MODEL ARC_SERVED=$SERVED \
    ARC_TEXTONLY=1 ARC_SPEC=0 ARC_GRAPH=0 ARC_LMC=0 \
    ARC_PLE_NVME=$PLE_DIR \
    bash $R/serve_arc_b70.sh > "$D/boot.txt" 2>&1
grep -q "ARC_CONTAINER_FRESH .*ple=$PLE_DIR" "$D/boot.txt" \
  || { echo "R358_PLE_MOUNT: FAIL (the container was not created with the $PLE_DIR mount)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_SKIN family=qwen4 tmpl=<native> rp=<none> tp=<none>" "$D/boot.txt" \
  || { echo "R358_SKIN: FAIL (the resolved skin is not the qwen4 checkpoint-native posture)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_P7 textonly=1" "$D/boot.txt" \
  || { echo "R358_SKIN: FAIL (ARC_SERVE_P7 textonly=1 missing)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED" "$D/boot.txt" \
  || { echo "R358_LAUNCH: FAIL (no launch echo -- serve script died pre-launch)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -qE "FATAL: ARC_TEMPLATE|FATAL: ARC_RPARSER|FATAL: ARC_TPARSER" "$D/boot.txt" \
  && { echo "R358_SKIN: FAIL (a skin guard fired on the lawful posture)"; GATE_FAIL=$((GATE_FAIL+1)); }
if grep -q "ARC_SERVE_SKIN family=qwen4" "$D/boot.txt"; then echo "R358_SKIN_OK"; else echo "R358_SKIN: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); fi
# the r358c quant-posture gate: the --quantization flag omitted on the
# qwen4 boot (the launch line renders quant=<config-driven> -- the
# checkpoint's own fp8 block scheme drives; a CLI fp8 override would
# nullify it, the r358b paged death's other half)
if grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven>" "$D/boot.txt"; then
  echo "R358_QUANT_OK (the --quantization flag omitted -- checkpoint-native)"
else
  echo "R358_QUANT: FAIL (the launch line does not show quant=<config-driven>)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# the r360 compile-posture gate, pre-launch half: the resolved posture
# renders on the ARC_SERVE_P7 line (TRUE eager -- mode:none)
if grep -q "ARC_SERVE_P7 textonly=1 compile=none" "$D/boot.txt"; then
  echo "R358_COMPILE_OK (boot: the qwen4 eager posture, compile=none)"
else
  echo "R358_COMPILE: FAIL (the ARC_SERVE_P7 line does not show compile=none -- the engine default would torch.compile the qwen4 text model)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# the r362 dtype-posture gate, pre-launch half: the resolved posture
# renders on the ARC_SERVE_KNOBS line (the --dtype flag omitted =
# checkpoint-native bf16 -- the engine reads the checkpoint's own
# text_config.dtype)
if grep -q "ARC_SERVE_KNOBS dtype=<config-driven>" "$D/boot.txt"; then
  echo "R358_DTYPE_OK (boot: the qwen4 checkpoint-native dtype posture, --dtype omitted)"
else
  echo "R358_DTYPE: FAIL (the ARC_SERVE_KNOBS line does not show dtype=<config-driven> -- the qwen38 float16 default would build a Half engine against the bf16 HC weights)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- the r364 selection-posture gate, pre-launch half: the resolved
# chain posture on the ARC_SERVE_P7 line (UNSET ARC_QSA_FUSED on qwen4
# -> IEXP_QSA_FUSED_TOPK=0 in the serve process env -> the torch.topk
# chain; the fused kernel is oracle-RED at block_topk=512 -- the R364
# docstring block) ----
if grep -q "ARC_SERVE_P7 textonly=1 compile=none topk=chain" "$D/boot.txt"; then
  echo "R358_TOPK_OK (boot: the qwen4 torch-chain selection posture, the fused kernel off)"
else
  echo "R358_TOPK: FAIL (the ARC_SERVE_P7 line does not show topk=chain -- the engine default would run the fused kernel, oracle-RED at the qwen4 geometry)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- boot wait ----
if boot_wait "firstserve"; then
  echo "R358_BOOT_OK (health-200) $(date -u +%H:%M:%SZ)"
else
  echo "R358_BOOT: FAIL $(date -u +%H:%M:%SZ)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- identity (the port-8000 corpse law: /v1/models, not /health) ----
if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED"; then
  echo "R358_IDENTITY_OK ($SERVED)"
else
  echo "R358_IDENTITY: FAIL (no served name on /v1/models)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- the r360 compile-posture gate, post-boot half: the engine's own
# CompilationMode.NONE in serve.log (the positive proof the mode:none
# flag took; the r359 RED printed <CompilationMode.VLLM_COMPILE: 3> and
# died in dynamo aot_compile) ----
CNONE=$(gcount "CompilationMode.NONE")
[ "${CNONE:-0}" -ge 1 ] \
  || { echo "R358_COMPILE: FAIL (no CompilationMode.NONE in serve.log -- the mode:none flag did not take)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${CNONE:-0}" -ge 1 ] && echo "R358_COMPILE_OK (serve.log: CompilationMode.NONE -- TRUE eager, no torch.compile)"

# ---- the r362 dtype-posture gate, post-boot half: the engine's own
# dtype=torch.bfloat16 in serve.log (the positive proof the omitted
# --dtype let the engine read the checkpoint's own dtype; the r360 RED
# engine line read dtype=torch.float16 and the first real forward died
# at hyperconnection.py:144 c10::Half != c10::BFloat16) ----
DBF=$(gcount "dtype=torch.bfloat16")
[ "${DBF:-0}" -ge 1 ] \
  || { echo "R358_DTYPE: FAIL (no dtype=torch.bfloat16 in serve.log -- the engine did not resolve the checkpoint-native dtype)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${DBF:-0}" -ge 1 ] && echo "R358_DTYPE_OK (serve.log: dtype=torch.bfloat16 -- the checkpoint-native engine dtype)"

# ---- the r364 selection-posture gate, post-boot half: the fused-kernel
# name count in serve.log must be ZERO (the path never taken: no jit
# compile lines, no jit_monitor flag -- the r362 bank showed them; the
# r364 export routed selection to the torch chain) + PROMPT_OK as the
# end-to-end arbiter (a real generation cannot go through the RED
# fused path at this geometry). Recorded as telemetry: gcount of the
# torch chain's expand sibling (its 1-2 s lazy compiles are expected
# and tolerable) ----
FUSEDN=$(gcount "_qsa_topk_expand")
echo "R364_FUSED_KERNEL_LINES=${FUSEDN:-0} (expect 0 -- the fused path never taken; the r362 bank showed the jit_monitor lines)"
if [ "${FUSEDN:-0}" = "0" ]; then
  echo "R358_TOPK_OK (serve.log: zero _qsa_topk_expand lines -- the torch-chain posture is live)"
else
  echo "R358_TOPK: FAIL (serve.log carries ${FUSEDN} _qsa_topk_expand lines -- the fused path ran despite the r364 export)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- the IEXP_* census (expect ZERO lines: the tree's own defaults)
# + the VLLM_PLE_* container-config census (BANKED, no gate -- the
# r358c lesson: a docker-exec env census probes a FRESH shell, never
# the serve process; the r364 IEXP_QSA_FUSED_TOPK=0 export lives in the
# SERVE PROCESS env and cannot appear here -- its proofs are the P7
# topk=chain line + the fused-name count + PROMPT_OK) ----
docker exec $CNAME bash -c 'env | grep -c "^IEXP_"' > "$D/iexp_env_count.txt" 2>/dev/null || true
echo "IEXP_ENV_LINES=$(cat "$D/iexp_env_count.txt" 2>/dev/null || echo NA) (expect 0 -- container-env defaults; the serve-process r364 selection env is proven by the topk=chain line + the fused count + PROMPT_OK)"
docker exec $CNAME bash -c 'env | grep "^VLLM_PLE_"' > "$D/ple_env.txt" 2>/dev/null || true
cat "$D/ple_env.txt"
# R358_PLE_ENV (the r358c gate fix): the POSITIVE proof the SERVE
# PROCESS saw the pager env is the serve.log envs.py WARNING (the
# unknown-variable tell fires at envs import, before any weights load,
# so it is present even on a boot that dies later -- the r358b paged
# RED carried it at serve.log line 25).  gcount greps the container's
# /root/serve_full.log; grep -c prints the count even on zero matches.
PLEWARN=$(gcount "Unknown vLLM environment variable detected: VLLM_PLE_NVME_DIR")
[ "${PLEWARN:-0}" -ge 1 ] \
  || { echo "R358_PLE_ENV: FAIL (no envs.py VLLM_PLE_NVME_DIR warning in serve.log -- the serve process never saw the pager env)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${PLEWARN:-0}" -ge 1 ] && echo "R358_PLE_ENV_OK (serve.log envs.py warning x$PLEWARN -- the serve process read VLLM_PLE_NVME_DIR)"

# ---- the first real generations ----
text_battery "$D" "$SERVED"

# ---- banked wiring evidence (no gate -- boot-loud is the wiring gate) ----
docker cp $CNAME:/root/serve_full.log "$D/serve.log" >/dev/null 2>&1 || \
  docker exec $CNAME cat /root/serve_full.log > "$D/serve.log" 2>/dev/null || true
echo "== wiring evidence greps (bank, no gate) ==" | tee -a "$D/wiring_evidence.txt"
grep -m3 -n "Qwen4MoeForConditionalGeneration" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "arch_string_absent" >> "$D/wiring_evidence.txt"
grep -m2 -n "language_model_only" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "language_model_only_line_absent" >> "$D/wiring_evidence.txt"
grep -m4 -n -i "vision_tower" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "vision_tower_lines_absent" >> "$D/wiring_evidence.txt"
grep -m2 -n -i "not used\|unused" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "unused_weights_warning_absent" >> "$D/wiring_evidence.txt"
# the r358c evidence: the engine config's quantization lines (the fix's
# positive record -- quantization_config must NOT be None now; the
# r358b RED printed "quantization=fp8, quantization_config=None")
grep -m4 -n "quantization" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "quantization_lines_absent" >> "$D/wiring_evidence.txt"
# the r362 evidence: the engine config's dtype lines (the fix's
# positive record -- dtype=torch.bfloat16 now; the r360 RED engine line
# read dtype=torch.float16 and died at the first real forward)
grep -m3 -n "dtype=torch" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "dtype_lines_absent" >> "$D/wiring_evidence.txt"
cat "$D/wiring_evidence.txt"
free -g > "$D/ram_after.txt" 2>/dev/null || true

TB=$(gcount "Traceback (most recent call last)")
[ "${TB:-0}" = "0" ] || { echo "R358_TRACEBACK: FAIL ($TB in serve.log)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- kernel health ----
if khealth "$D" "$KM" "firstserve"; then
  echo "R358_KHEALTH_OK"
else
  echo "R358_KHEALTH: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- verdict (the EXIT trap restores W14 -- r262 blocks until healthy) ----
if [ "$GATE_FAIL" = "0" ]; then
  echo "R358_FIRSTSERVE_VERDICT GREEN GATE_FAIL=0 $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R358_NEXT: the close-out (pull, redaction pass, bank, freeze chain, PR) -- then P7.5 (the PLE host-offload leg)"
else
  echo "R358_FIRSTSERVE_VERDICT RED GATE_FAIL=$GATE_FAIL $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R358_NEXT: read $D/serve.log + $D/boot.txt, fix boot-loud, re-leg"
fi
