#!/bin/bash
# r380_online_mxfp4_ab.sh -- the P7.6b D2 ONLINE MXFP4 leg: the
# two-cell A/B of the BF16 BASE + online mxfp4 routed experts vs the
# FP8-CHECKPOINT champion, on the UNCHANGED p74i image
# (vllm-arc:v0.30.0-b70-p74i, the r377a build) and the UNCHANGED r372
# serve build (SERVE_MD5 e344f6fa95a20a626416155eab87a0bf).
#
# THE LANE (plan P7.6b, the r378 research's delta D2): the online-quant
# parity menu's mxfp4 entry. THE HONEST TWO-RUN RECORD (the r377a
# class): run 1 (2026-12-07 20:32Z, RED GATE_FAIL=8, the bank
# /root/build/p76b_r380_onlineq/ preserved verbatim) REFUTED the
# scoped-form-without-a-name posture LOUD at the KV line: ARC_QUANTCFG
# '{"moe":"mxfp4"}' with ARC_QUANT UNSET loaded the BF16 base FULLY
# UNQUANTIZED (72.7 GB / TP2 -> "Available KV cache memory: -5.41 GiB"
# -> EngineCore died at _initialize_kv_caches; ZERO "Quantized" boot
# lines -- while every champion axis held: dtype bfloat16, the fp8 KV
# echo + store line, zero MX records, mamba float16/1088, the 15 GiB
# tier, the idx records x2 -- the failure is EXACTLY the quant-config
# construction, nothing else). The wheel bytes close the mechanism:
# the resolved args RIDE a --quantization METHOD, they cannot CREATE
# one. engine/arg_utils.py:832 resolves the pair at EngineArgs build
# (the merge law returns {linear: None, moe: kMxfp4Static} CORRECTLY
# for the config-only form -- the resolution was never the defect),
# but model_loader/weight_utils.py get_quant_config:249 raises "Model
# quantization method is not specified in the config" on
# quantization=None BEFORE any online construction -- with no method
# name and no checkpoint metadata (the r379 census:
# quantization_config ABSENT) there is NO config object for the args
# to attach to, and the silent no-op is the whole defect class (no
# boot-loud error from the quant path, just the -5.41 GiB arithmetic
# of an unquantized load).
# THE CORRECTED POSTURE (proven from the wheel bytes BEFORE any GPU
# spend -- the flag-contract law; the same UNCHANGED p74i image, the
# defect was the POSTURE, never the image): ARC_QUANT=online +
# ARC_QUANTCFG='{"moe":"mxfp4"}'. The chain, every link recorded:
#   - s4:223-226 "online" IS in ONLINE_QUANT_SHORTHAND_NAMES but is
#     NOT a _ONLINE_SHORTHANDS KEY -> base=None -> the args return
#     DIRECTLY with linear=None (the scoped form SURVIVES; the
#     mxfp4-NAME forms CANNOT deliver moe-only: the :273 `or` merge
#     pulls linear back to kMxfp4Static, and bare ARC_QUANT=mxfp4
#     resolves the FULL shorthand at load -- attention-inclusive
#     either way, finding 8's other arm, never the MI350X default),
#   - weight_utils:248 get_quant_config passes the quantization=None
#     guard; get_quantization_config("online") -> OnlineQuantization-
#     Config (t5:179); the raw-online branch :375-378 "if quant_cls is
#     OnlineQuantizationConfig and online_args is not None: return
#     OnlineQuantizationConfig(args=online_args)" constructs the
#     moe-only config DIRECTLY (no checkpoint metadata read),
#   - "online" is a lawful method name: t5:39 a QuantizationMethods
#     member + xpu.py:126 an XPUPlatform.supported_quantization
#     member (the fork inherits the list +quark, platform.py:551),
#   - s1:370-393 the %d semantics: resolve_quant_method_cls returns
#     non-None ONLY for the 40 RoutedExperts (one registration per
#     decoder layer, source=moe); every LinearBase with linear=None
#     falls to UnquantizedLinearMethod() with NO registration ->
#     "Quantized 40 layers of types:" with the (from moe: summaries.
# THIS IS THE MI350X DEFAULT the upstream recipe records verbatim
# ("The default command serves the BF16 checkpoint with
# --quantization mxfp4, which quantizes them at load; its
# --quantization-config keeps attention and the other linear layers
# in BF16" -- recipes.vllm.ai/Qwen/Qwen4-35B-A3B, pulled 2026-12-07):
# attention, GDN, PLE, shared experts and the hyper-connections ALL
# stay BF16 (STRUCTURALLY -- linear=None, no ignore list needed at
# all), the routed experts ONLINE-QUANTIZED to mxfp4 at load. The
# r378 findings' finding-8 recorded both forms lawful with the
# MI350X attention-bf16 default; run 1 + the wheel bytes close the
# decision: THE SCOPED FORM UNDER THE "online" NAME.
#
# THE PLE STORE PAIRING (this leg's staging prerequisite -- run
# r380_stage_ple_run.sh FIRST): the champion's /pleoffload_q4a3b store
# is staged from the FP8 CHECKPOINT's F8_E4M3 table; the BF16 base's
# table is a different value set (raw bf16, no per-tensor scale, the
# r379 census). Cell A points ARC_PLE_NVME at the NEW
# /pleoffload_q4a3b-bf16 store staged from the base's OWN native
# table (byte-exact the same sizes -- the row count drives them -- so
# the tier record cache_pages=3932160 rides identically). Pointing
# the BF16-base serve at the FP8-derived store would silently feed
# fp8-quantized table values to the bf16-native model and confound
# the A/B axis; the per-model store pairing is the law.
#
# THE W4A16 REROUTE IS INERT ON THIS LANE (recorded, not gated): the
# fork's mxfp4_w4a16 patch intercepts init_mxfp4_linear_kernel --
# the LINEAR factory -- and this lane quantizes ZERO linear layers
# (the scoped form). The experts ride the XPUExpertsMxFp4 ->
# XpuFusedMoE native recipe path (the r378 finding 6b/6c/6f: the SAME
# oracle machinery expert_offload.py already proved on the B70).
# ARC_MXFP4_MODE stays UNSET (the w4a16 install default) -- no linear
# weight ever reaches the reroute.
#
#   CELL A (the rung's cell): the staged BF16 BASE
#     (/models/qwen4-35b-a3b-bf16, the r379 staging) + ARC_QUANT=online
#     + ARC_QUANTCFG '{"moe":"mxfp4"}' (the corrected posture) + the
#     champion KV posture
#     (ARC_KVDTYPE=fp8_e4m3 + ARC_INDEXER_KV_DTYPE=fp8 -- the
#     r370/r372 champion; the KV axis is COMPLETE since r377a, this
#     leg isolates the WEIGHTS/quant axis) + the BF16 PLE store. THE
#     RUNG'S OWN GATES, from the RECORDED engine lines:
#       - the launch echo: quant=online qcfg={"moe":"mxfp4"} (the
#         corrected posture at the serve layer -- ARC_QUANT ->
#         --quantization at :667, ARC_QUANTCFG -> --quantization-config
#         at :691-692, zero serve-side edits, the r378 finding),
#       - THE QUANT BOOT LINE (the leg's primary gate, the r378
#         finding 6e): log_online_quantization emits "Quantized %d
#         layers of types: %s" (base_loader.py:122) fed by
#         quantized_layer_summaries -- the engine's OWN recorded
#         per-layer census of what actually quantized. The %d must
#         equal the staged config's text_config.num_hidden_layers
#         (preflight-derived N=40, the r354 parse record -- never
#         boot-line-predicted), the summary must carry "(from moe: "
#         (the OnlineQuantizationSource.moe enum value "moe", the
#         s1_base.py:81 capture), and the TOTAL Quantized-lines must
#         equal the exact-form count (no foreign quantization record);
#         the FULL lines banked verbatim (the quant_key_str renders
#         str(kMxfp4Static) -- the QUANT_KEY_NAMES reverse lookup has
#         NO name for kMxfp4Static, so the tail form is banked, never
#         pattern-gated),
#       - the champion KV axes ride identically (kv_cache_dtype=
#         fp8_e4m3 echo + the fp8 store line + ZERO "QSA main-KV
#         cache:" records -- the MX branch is OFF on this lane),
#       - the pool: >= 500,000 tokens (the catastrophic floor -- the
#         unquantized experts would OOM the boot LOUD, a partial
#         quant fails the boot-line count; the EXPECTED direction is
#         a LARGER pool than the champion's 574,619 by the weights
#         arithmetic [the experts drop fp8->mxfp4 ~4.25 bits, the
#         non-expert tree grows fp8->bf16 x2; the net is the
#         MEASUREMENT, never the gate -- the r369 law]),
#       - the e2e face: the 3-prompt temp-0 battery (LP_NAN==0 +
#         LP_N>=1 + 3x PROMPT_OK + P1 Paris) -- real generations
#         through the ONLINE-QUANTIZED experts end-to-end.
#   CELL B (the champion-identity cell): the exact r377a cell B
#     posture -- the FP8 checkpoint + the champion store + NO
#     ARC_QUANTCFG (the launch echo must show qcfg= EMPTY). The
#     default-identical law: the env-only overlay disturbs NOTHING
#     when the quant flag is absent. The pool band >= 500,000
#     (expected ~= 574,619, the SIXTH consecutive exact reproduction).
#   The A-vs-B pool delta is MEASURED (the weights-footprint record:
#     the online-mxfp4 lane vs the checkpoint-fp8 champion); the
#     cross-cell temp-0 generation diff is the RECORD (identity never
#     a gate -- the r369 cross-image law; mxfp4 experts vs fp8
#     experts carry different weights, divergence is expected and is
#     the P7.8 faces' quality measurement).
#
# Gates (GATE_FAIL is a count; R380_ONLINEQ_VERDICT GREEN = zero):
#   R380_MANIFEST_OK      the p74i manifest quartet (fork_sha/
#                         built_by/parent/grandparent) + the installed
#                         FORM pins this lane DEPENDS ON (the idx-dtype
#                         record + the layerlog + the flag-contract
#                         pair -- the MX kernel constexpr set is NOT
#                         carried: this lane's KV is the champion fp8,
#                         the MX branch is OFF, and the image is pinned
#                         by the manifest quartet; the r363b re-proof
#                         law keys the leg's OWN dependencies)
#   R380_SERVESCRIPT_OK  the rig's serve_arc_b70.sh = the r372 build
#   R380_NLAYERS_OK       the staged config's text_config.
#                         num_hidden_layers == 40 (host python3, the
#                         r379 host-probe law -- stdlib-only parses
#                         NEVER run inside the arc image's .pth torch
#                         auto-import)
#   R380_PLESTORE_A_OK   the BF16 PLE store at the byte-exact sizes
#   R380_PLESTORE_B_OK   the champion store at the byte-exact sizes
#   R380_QA_BOOT_OK       bootA: quant=online
#                         qcfg={"moe":"mxfp4"} + kvdtype=fp8_e4m3
#   R380_QUANTLINE_OK     THE RUNG'S OWN GATE: "Quantized 40 layers
#                         of types:.*(from moe:" >= 1 AND total
#                         Quantized-lines == the exact count
#   R380_POOL_OK          cell A: XPU KV cache size >= 500,000 tokens
#   R380_TEXT_OK          cell A battery: 3x PROMPT_OK + LP_NAN 0 +
#                         LP_N>=1 + P1 Paris
#   R380_IDXD_*           the idx-fp8 champion record + environ +
#                         envs.py warning (both cells)
#   R380_MAMBA/LAYERLOG/  the champion axes on cell A (mamba dtype
#   TOPK/SKIN/DTYPE/      float16 + block size 1088, the 15 GiB tier
#   COMPILE_OK            cache_pages=3932160, topk fused, qwen4 skin,
#                         config-driven dtype, TRUE eager)
#   R380_CELLB_*          the champion identity: qcfg EMPTY on the
#                         launch echo + the fp8 store line + ZERO
#                         main-KV records + the pool band + battery
#   R380_RAM_OK/KHEALTH   zero oom/kill + zero kernel-fault dmesg
#   R380_W14_RESTORE_OK   the trap restore reached HEALTH_OK/GEN_OK or
#                         ALREADY_HEALTHY
# Banked evidence (no gate, the record): the Quantized lines + counts,
# the moe-path census grep (the wheel prints NO MoE-path boot record
# -- the r378 survey found zero logger forms in t1/u3/u4/s2; the boot
# line + the battery + the pool ARE the machinery proof, the census
# bank is the belt), the store-line census, the idx records for BOTH
# cells, the KV pool lines for BOTH cells, the A-vs-B pool delta +
# the per-prompt temp-0 diff (ab_compare.txt), the process-environ
# captures, the RAM trio + docker stats, the full serve logs
# docker-cp'd to the bank dir.
#
# W14 discipline: docker stop radiance-test before the leg (it owns
# host port 8000 -- the W14-owns-port-8000 law: gate health on
# /v1/models IDENTITY, never /health alone); the EXIT trap restores
# W14 via the CLEAN recipe (r262_w14_restore.sh). Foreign containers
# (radiance-test, vxk-arc3-builder, litellm-proxy) are never killed.
#
# Launch (the PLE staging FIRST -- r380_stage_ple_run.sh; then ship +
# launch in SEPARATE ssh calls, md5-verified ship):
#   ssh rig: md5sum /root/build/r380_online_mxfp4_ab.sh  # verify the ship
#   ssh rig: md5sum /root/build/serve_arc_b70.sh          # SERVE_MD5
#   ssh rig: nohup setsid bash /root/build/r380_online_mxfp4_ab.sh \
#     > /root/build/p76b_r380a_onlineq/leg.log 2>&1 &
set -uo pipefail
R=/root/build
IMG=vllm-arc:v0.30.0-b70-p74i
CNAME=arc-p74i
MODELA=/models/qwen4-35b-a3b-bf16
SERVEDA=qwen4-35b-a3b-bf16
MODELB=/models/qwen4-35b-a3b-fp8
SERVEDB=qwen4-35b-a3b-fp8
PLE_A=/pleoffload_q4a3b-bf16
PLE_B=/pleoffload_q4a3b
CACHE_GB=15
D=$R/p76b_r380a_onlineq   # run 2's OWN bank (the run-1 RED bundle at p76b_r380_onlineq is PRESERVED verbatim, never overwritten -- the r377a law)
GATE_FAIL=0
SERVE_MD5=e344f6fa95a20a626416155eab87a0bf   # the r372 build (UNCHANGED this rung)
PIN=62e9c60c0ce5166ebdab8fad7b583169481490fa
PARENT=1a6b9123f428ca9f7647f10672bd92804caf4808
GRAND=7c6bdf08aac14f544ae3f4d5441831132932d268
INT6_BYTES=15360344064
SCALES_BYTES=1280028672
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
      [ "$SEEN" = "1" ] && [ $i -gt 12 ] && { echo "[$1] ENGINE_DEAD poll=$i"; break; }
    fi
    i=$((i + 1)); sleep 10
  done
  [ "$ok" = "1" ]
}

text_battery() {  # $1 = leg dir $2 = served model -- the r149 3-prompt
  # temp-0 battery, completions face, abs mode: every request rides
  # logprobs=1 (the r271 law) and the battery gates LP_NAN==0 + LP_N>=1
  # per prompt + 3x PROMPT_OK + no traceback + P1 Paris. Each answer
  # ALSO writes a PROMPT_FULL line (the complete repr) -- the
  # cross-cell comparison record for THIS rung (the A/B is the
  # measurement; identity is never a gate).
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
print("PROMPT_OK", len(t), repr(t[:160]), "LP_N", len(vals), "LP_NAN", n)
print("PROMPT_FULL", repr(t))' >> "$CD/probe.out" 2>&1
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

kv_pool_capture() {  # $1 = serve log $2 = out file -- the recorded pool
  # arithmetic (Available KV cache memory / XPU KV cache size /
  # Maximum concurrency). Never a gate on the exact numbers: the
  # champion band is gated in the caller, everything is BANKED here.
  local L=$1 O=$2
  : > "$O"
  grep -m2 -n "Available KV cache memory" "$L" >> "$O" 2>/dev/null || echo "avail_line_absent" >> "$O"
  grep -m2 -n "XPU KV cache size" "$L" >> "$O" 2>/dev/null || echo "size_line_absent" >> "$O"
  grep -m2 -n "Maximum concurrency" "$L" >> "$O" 2>/dev/null || echo "concurrency_line_absent" >> "$O"
  grep -m2 -n "Setting attention block size" "$L" >> "$O" 2>/dev/null || true
  grep -m2 -n "Padding mamba page size" "$L" >> "$O" 2>/dev/null || true
  cat "$O"
}

kv_tokens() {  # $1 = serve log -- the first XPU KV cache token count
  grep -m1 -o "XPU KV cache size: [0-9,]* tokens" "$1" 2>/dev/null \
    | grep -o "[0-9,]*" | tail -1 | tr -d ',' || true
}

idx_record_capture() {  # $1 = leg dir $2 = out file -- the full
  # construction-time idx records, BANKED with counts (the
  # recorded-value discipline: the verdict comes from the printed
  # bytes, never from an inferred environ)
  docker exec $CNAME grep -n "QSA indexer cache:" /root/serve_full.log \
    > "$2" 2>/dev/null || true
  cat "$2"
}

quantline_capture() {  # $1 = leg dir $2 = out file -- the FULL
  # "Quantized ... layers of types:" boot lines, BANKED verbatim with
  # counts (the rung's own record: the exact %d + the summary tail --
  # the quant_key_str renders str(kMxfp4Static), a form with NO
  # QUANT_KEY_NAMES name, so the tail is BANKED, never pattern-gated)
  docker exec $CNAME grep -n "Quantized .* layers of types:" /root/serve_full.log \
    > "$2" 2>/dev/null || true
  cat "$2"
}

moe_census_capture() {  # $1 = leg dir $2 = out file -- the belt-record
  # census of every MoE-path line the boot prints (the r378 survey
  # found ZERO logger forms in the wheel's MoE path -- t1/u3/u4/s2;
  # whatever DOES print is banked for the record, never gated)
  docker exec $CNAME grep -inE "mxfp4|XpuFusedMoe|RoutedExperts|fused moe|recipe" /root/serve_full.log \
    > "$2" 2>/dev/null || true
  cat "$2"
}

# ---- preflight ----
echo "R380_ONLINEQ_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG cellA=$MODELA+ARC_QUANT=online+ARC_QUANTCFG='{\"moe\":\"mxfp4\"}' cellB=$MODELB(champion,no-qcfg) kv=fp8_e4m3 idx=fp8 bank=$D run2 (the honest two-run record; run 1 RED banked at p76b_r380_onlineq)"
KM=$(kmark); echo "kernel_mark=$KM"
free -g > "$D/ram_before.txt" 2>/dev/null || true

docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74i_fork_sha=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74i_fork_sha=$PIN" \
  || { echo "R380_MANIFEST_STALE (no p74i_fork_sha=$PIN -- the r377a flag-fix content commit)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74i_built_by=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74i_built_by=r377a" \
  || { echo "R380_NOT_THE_R377A_BUILD"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74i_parent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74i_parent=p74h_fork_sha=$PARENT" \
  || { echo "R380_PARENT_PIN_MISMATCH (need the p74h parent pin 1a6b9123)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74i_grandparent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74i_grandparent=p74g_fork_sha=$GRAND" \
  || { echo "R380_GRANDPARENT_PIN_MISMATCH (need the p74g grandparent pin 7c6bdf08)"; exit 1; }
# the installed FORM pins THIS LANE DEPENDS ON (the r363b law: the leg
# re-proves its own dependencies on the installed bytes; the MX kernel
# constexpr set is not carried -- this lane's KV is the champion fp8,
# the MX branch is OFF, the image is pinned by the manifest quartet)
IDXN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^                \"QSA indexer cache: raw_key=bfloat16 compressed=%s source=%s\",$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/indexer_qsa.py' 2>/dev/null)
IDXN=$(echo "${IDXN:-IDX_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$IDXN" = "1" ] \
  || { echo "R380_IDXDTYPE_FORM_STALE (installed indexer_qsa.py record-message count='$IDXN' != 1 -- the image is not the r372 idx-dtype build; byte-form keys are indentation-anchored, the r363b law)"; exit 1; }
TLOGN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^        logger.info($" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/offload/ple_nvme.py' 2>/dev/null)
TLOGN=$(echo "${TLOGN:-PLEF_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$TLOGN" = "1" ] \
  || { echo "R380_LAYERLOG_FORM_STALE (installed ple_nvme.py logger.info count='$TLOGN' != 1 -- the image is not the r369 layer-voice build; byte-form keys are indentation-anchored, the r363b law)"; exit 1; }
# the flag-contract pair (both cells construct the QSA backend; the
# fp8 posture derives the default tuple off the FIXED in-tuple line)
FLAGV4N=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^            self.mx_v4 = self.kv_cache_dtype in (\"mxk8v4\", \"mxfp4\")$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/qsa.py' 2>/dev/null)
FLAGV4N=$(echo "${FLAGV4N:-QSA_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$FLAGV4N" = "1" ] \
  || { echo "R380_FLAGCONTRACT_FORM_STALE (installed qsa.py in-tuple mx_v4 derivation count='$FLAGV4N' != 1 -- the image is NOT the r377a fix build)"; exit 1; }
OLDDV4N=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^            self.mx_v4 = self.kv_cache_dtype == \"mxk8v4\"$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/qsa.py' 2>/dev/null)
OLDDV4N=$(echo "${OLDDV4N:-0}" | head -1 | tr -d '[:space:]')
[ "$OLDDV4N" = "0" ] \
  || { echo "R380_P74H_BYTES_REFUSED (installed qsa.py carries the p74h narrow derivation count='$OLDDV4N' -- refusing BEFORE any boot, the r376a stale-image precedent)"; exit 1; }
echo "R380_MANIFEST_OK (p74i @ $PIN, the r377a build, p74h parent, p74g grandparent; the lane's own installed-byte dependencies re-proven: the idx-dtype record + the layerlog + the FIXED flag-contract derivation [the p74h narrow line GONE])"

RM=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1)
[ "${RM:-x}" = "$SERVE_MD5" ] \
  || { echo "R380_SERVESCRIPT_REFUSED (rig=$RM want=$SERVE_MD5 -- the UNCHANGED r372 build; a drifted serve script must be reconciled before the leg)"; exit 1; }
echo "R380_SERVESCRIPT_OK ($SERVE_MD5, the r372 build -- UNCHANGED: ARC_QUANTCFG passes --quantization-config through at :691-692, zero serve-side edits)"

# ---- the staged-config layer-count derivation (the boot-line %d's
# ground truth; the r379 HOST-PROBE law: stdlib-only parses run under
# the HOST python3, never inside the arc image's .pth torch
# auto-import) ----
[ -f "$MODELA/config.json" ] \
  || { echo "R380_NLAYERS_REFUSED (the staged BF16 base's config.json absent at $MODELA -- run the r379 staging first)"; exit 1; }
NL=$(python3 -c 'import json
c = json.load(open("'"$MODELA"'/config.json"))
t = c.get("text_config") or c
print(t["num_hidden_layers"])' 2>&1 | tail -1)
case "$NL" in
  ''|*[!0-9]*) echo "R380_NLAYERS_REFUSED (the derivation failed: '$NL' -- the config parse must yield a positive integer before any boot)"; exit 1;;
esac
[ "$NL" = "40" ] \
  || { echo "R380_NLAYERS_REFUSED (num_hidden_layers='$NL' != 40 -- the r354 parse record pins the released checkpoint's text layer count at 40; a different value means this is not the staged base)"; exit 1; }
echo "R380_NLAYERS_OK (the staged config's text_config.num_hidden_layers=$NL -- the quant boot line's %d ground truth, host python3, the r379 law)"

# ---- the PLE stores (the per-model pairing law; the r380 staging
# prerequisite) ----
TA=$(stat -c %s "$PLE_A/ple_ngram.int6" 2>/dev/null || echo -n)
SA=$(stat -c %s "$PLE_A/ple_ngram.scales.f16" 2>/dev/null || echo -n)
[ "$TA" = "$INT6_BYTES" ] && [ "$SA" = "$SCALES_BYTES" ] \
  || { echo "R380_PLESTORE_A_REFUSED (the BF16 store at $PLE_A: int6 '${TA:-absent}' scales '${SA:-absent}' -- run r380_stage_ple_run.sh FIRST; the cell A serve must read its OWN native table)"; exit 1; }
echo "R380_PLESTORE_A_OK ($PLE_A: int6 $TA B + scales $SA B -- the BF16-native store, byte-exact the champion's sizes)"
TB=$(stat -c %s "$PLE_B/ple_ngram.int6" 2>/dev/null || echo -n)
SB=$(stat -c %s "$PLE_B/ple_ngram.scales.f16" 2>/dev/null || echo -n)
[ "$TB" = "$INT6_BYTES" ] && [ "$SB" = "$SCALES_BYTES" ] \
  || { echo "R380_PLESTORE_B_REFUSED (the champion store at $PLE_B: int6 '${TB:-absent}' scales '${SB:-absent}' -- run the r358b staging first)"; exit 1; }
echo "R380_PLESTORE_B_OK ($PLE_B: int6 $TB B + scales $SB B -- the champion store, cell B's own pairing)"
[ -f "$MODELB/model.safetensors.index.json" ] \
  || { echo "R380_CHAMPION_MODEL_REFUSED ($MODELB absent -- the champion cell's model)"; exit 1; }

if docker ps --format '{{.Names}}' | grep -q '^arc-'; then
  echo "R380_REFUSED (an arc leg is already live -- never a second leg)"; exit 1
fi

# ---- W14 stop (owns host port 8000; stopped, never killed) ----
docker stop radiance-test
echo "R380_W14_STOPPED $(date -u +%H:%M:%SZ)"

# ===================== CELL A: the BF16 base + online mxfp4 routed experts =====================
# The champion posture UNCHANGED (text-only, TRUE eager, the fp8
# main-KV + idx-fp8 champion KV axes, the fused topk, the 15 GiB
# whole-table PLE tier) + the rung's TWO-axis lane posture: the BF16
# BASE model (the r379 staging) + ARC_QUANT=online + ARC_QUANTCFG
# '{"moe":"mxfp4"}' (the CORRECTED posture: --quantization online gives
# the caller its METHOD NAME -> get_quant_config's raw-online branch
# constructs OnlineQuantizationConfig({linear: None, moe: kMxfp4Static})
# -- every linear layer structurally unquantized, the routed experts
# ONLINE-QUANTIZED at load) + the BF16-native PLE store (the
# per-model pairing law).
env ARC_IMAGE=$IMG ARC_NAME=$CNAME \
    ARC_MODEL=$MODELA ARC_SERVED=$SERVEDA \
    ARC_TEXTONLY=1 ARC_SPEC=0 ARC_GRAPH=0 ARC_LMC=0 \
    ARC_PLE_NVME=$PLE_A \
    ARC_PLE_CACHE_GB=$CACHE_GB \
    ARC_QSA_FUSED=1 \
    ARC_INDEXER_KV_DTYPE=fp8 \
    ARC_KVDTYPE=fp8_e4m3 \
    ARC_QUANT=online \
    ARC_QUANTCFG='{"moe":"mxfp4"}' \
    bash $R/serve_arc_b70.sh > "$D/bootA.txt" 2>&1
grep -q "ARC_SERVE_P7 textonly=1 compile=none topk=fused plecache=15g idxdtype=fp8" "$D/bootA.txt" \
  || { echo "R380_IDXD_BOOT: FAIL (the P7 line does not show idxdtype=fp8 -- the champion idx posture lost)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_P7 textonly=1 compile=none topk=fused plecache=15g idxdtype=fp8" "$D/bootA.txt" \
  && echo "R380_IDXD_BOOT_OK (bootA: idxdtype=fp8 -- the champion idx-fp8 posture resolved at the serve layer)"
grep -q "ARC_SERVE_KNOBS dtype=<config-driven> kvdtype=fp8_e4m3" "$D/bootA.txt" \
  || { echo "R380_KVD_BOOT: FAIL (the KNOBS line does not show kvdtype=fp8_e4m3 -- the champion main-KV posture lost)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_KNOBS dtype=<config-driven> kvdtype=fp8_e4m3" "$D/bootA.txt" \
  && echo "R380_KVD_BOOT_OK (bootA: kvdtype=fp8_e4m3 -- the champion main-KV posture; this leg's axis is the WEIGHTS, never the KV)"
grep -q 'ARC_SERVE_LAUNCHED .*quant=online qcfg={"moe":"mxfp4"}' "$D/bootA.txt" \
  || { echo "R380_QA_BOOT: FAIL (the launch echo does not show quant=online qcfg={\"moe\":\"mxfp4\"} -- the corrected online-quant posture did not resolve at the serve layer)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q 'ARC_SERVE_LAUNCHED .*quant=online qcfg={"moe":"mxfp4"}' "$D/bootA.txt" \
  && echo "R380_QA_BOOT_OK (bootA: quant=online qcfg={\"moe\":\"mxfp4\"} -- the METHOD NAME rides --quantization, the scoped spec rides --quantization-config; the corrected run-2 posture)"
grep -q "ARC_SERVE_SKIN family=qwen4 tmpl=<native> rp=<none> tp=<none>" "$D/bootA.txt" \
  || { echo "R380_SKIN: FAIL (the resolved skin is not the qwen4 checkpoint-native posture)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_P7 textonly=1" "$D/bootA.txt" \
  || { echo "R380_SKIN: FAIL (ARC_SERVE_P7 textonly=1 missing)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED" "$D/bootA.txt" \
  || { echo "R380_LAUNCH: FAIL (no launch echo -- serve script died pre-launch)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -qE "FATAL: ARC_TEMPLATE|FATAL: ARC_RPARSER|FATAL: ARC_TPARSER" "$D/bootA.txt" \
  && { echo "R380_SKIN: FAIL (a skin guard fired on the lawful posture)"; GATE_FAIL=$((GATE_FAIL+1)); }
if grep -q "ARC_SERVE_SKIN family=qwen4" "$D/bootA.txt"; then echo "R380_SKIN_OK"; else echo "R380_SKIN: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); fi
if grep -q "ARC_SERVE_LAUNCHED .*model=$MODELA" "$D/bootA.txt"; then
  echo "R380_MODELA_OK (the launch echo carries the BF16 base dir)"
else
  echo "R380_MODELA: FAIL (the launch echo does not carry $MODELA)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- cell A boot wait ----
if boot_wait "cellA_bf16base_onlinemxfp4"; then
  echo "R380_BOOT_OK (cell A health-200 -- the BF16 base + the online-quantized experts boot; a failure mode here is boot-loud: the unquantized 72.7 GB tree would OOM, a config/JSON failure dies at the argparse, a wheel composition failure dies at resolve_quant_method) $(date -u +%H:%M:%SZ)"
else
  echo "R380_BOOT: FAIL (cell A did not reach health -- read $D/bootA.txt: the scoped form is derived from the wheel's own merge law [s4 resolve_quantization_config: quantization unset -> base=None -> the args return directly]; a traceback at resolve_quant_method means the composition law found a checkpoint-quantized layer -- impossible on the quantization_config-ABSENT staged base, the r379 census CONFIRMED the trigger) $(date -u +%H:%M:%SZ)"; GATE_FAIL=$((GATE_FAIL+1))
fi
free -g > "$D/ram_after_bootA.txt" 2>/dev/null || true

if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVEDA"; then
  echo "R380_IDENTITY_OK ($SERVEDA)"
else
  echo "R380_IDENTITY: FAIL (no served name on /v1/models)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- cell A serve.log posture gates (the champion axes ride) ----
CNONE=$(gcount "CompilationMode.NONE")
[ "${CNONE:-0}" -ge 1 ] \
  || { echo "R380_COMPILE: FAIL (no CompilationMode.NONE in serve.log)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${CNONE:-0}" -ge 1 ] && echo "R380_COMPILE_OK (serve.log: CompilationMode.NONE -- TRUE eager)"

DBF=$(gcount "dtype=torch.bfloat16")
[ "${DBF:-0}" -ge 1 ] \
  || { echo "R380_DTYPE: FAIL (no dtype=torch.bfloat16 in serve.log)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${DBF:-0}" -ge 1 ] && echo "R380_DTYPE_OK (serve.log: dtype=torch.bfloat16 -- the checkpoint-native engine dtype, the BF16 base's own)"

KVEA=$(gcount "kv_cache_dtype=fp8_e4m3")
[ "${KVEA:-0}" -ge 1 ] \
  || { echo "R380_KVD_ECHO: FAIL (no kv_cache_dtype=fp8_e4m3 in serve.log -- the champion KV posture did not reach the engine config)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${KVEA:-0}" -ge 1 ] && echo "R380_KVD_ECHO_OK (serve.log: kv_cache_dtype=fp8_e4m3 x$KVEA -- the champion main-KV posture on the online-quant cell)"

# the champion fp8 store line (the standard resolve path) + ZERO MX
# records (the MX branch is OFF on this lane -- fp8 KV, not mxfp4-KV)
KVSA=$(gcount "Using fp8_e4m3 data type to store kv cache")
[ "${KVSA:-0}" -ge 1 ] \
  || { echo "R380_KVD_STORE: FAIL (no fp8 store line in cell A serve.log -- the champion KV resolve path lost)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${KVSA:-0}" -ge 1 ] && echo "R380_KVD_STORE_OK (serve.log: the fp8 store line x$KVSA -- the standard resolve path, the champion KV posture)"
MXTOTA=$(gcount "QSA main-KV cache:")
[ "${MXTOTA:-0}" = "0" ] \
  || { echo "R380_MXOFF: FAIL ($MXTOTA 'QSA main-KV cache:' records on the fp8-KV cell -- the MX branch ran where it must not)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${MXTOTA:-0}" = "0" ] && echo "R380_MXOFF_OK (serve.log: ZERO main-KV records -- the MX branch is OFF, this lane's KV is the champion fp8)"

# ---- THE RUNG'S OWN GATE (cell A): the quant boot line -- the
# engine's OWN recorded census of what quantized. The %d must equal
# the preflight-derived N (40 = the staged config's layer count, one
# RoutedExperts per decoder layer), the summary must carry the moe
# source byte form, and the TOTAL Quantized-lines must equal the
# exact-form count (no foreign quantization record -- e.g. a linear
# leak would render a second summary entry and a linear-sourced
# record). The FULL lines are BANKED verbatim: the summary tail
# renders str(kMxfp4Static) -- a form with NO QUANT_KEY_NAMES name --
# so the tail is the banked record, never the pattern gate ----
QA=$(gcount "Quantized $NL layers of types:")
QAM=$(gcount "Quantized $NL layers of types:.*(from moe:")
QTT=$(gcount "Quantized .* layers of types:")
quantline_capture "$D" "$D/quantlines_cellA.txt"
echo "quantlines_cellA: exact=$QA moe_form=$QAM total=$QTT (derived N=$NL)" | tee -a "$D/markers.txt"
if [ "${QA:-0}" -ge 1 ] && [ "${QAM:-0}" = "${QA:-0}" ] && [ "${QTT:-0}" = "${QA:-0}" ]; then
  echo "R380_QUANTLINE_OK (the RECORDED census: $QA boot line(s) at 'Quantized $NL layers of types:' carrying the (from moe: source, total Quantized-lines=$QTT -- no linear-sourced or foreign-format record; the engine's own proof the $NL RoutedExperts quantized ONLINE and NOTHING else did)"
else
  echo "R380_QUANTLINE: FAIL (exact='$QA' moe_form='$QAM' total='$QTT' -- the boot line does not prove the scoped experts-only posture; read $D/quantlines_cellA.txt; a %d != $NL means a partial experts quant, a linear-sourced record means the linear spec leaked past the scoped form)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# the belt-record census (no gate: the wheel prints no MoE-path boot
# record -- the r378 survey; the boot line + battery + pool are the
# machinery proof)
moe_census_capture "$D" "$D/moe_census_cellA.txt"
echo "moe_census_cellA banked ($(wc -l < "$D/moe_census_cellA.txt" 2>/dev/null || echo 0) lines)" | tee -a "$D/markers.txt"

MSD=$(gcount "mamba_ssm_cache_dtype': 'float16'")
MSB=$(gcount "Setting attention block size to 1088")
if [ "${MSD:-0}" -ge 1 ] && [ "${MSB:-0}" -ge 1 ]; then
  echo "R380_MAMBA_DTYPE_OK (serve.log: mamba_ssm_cache_dtype float16 x$MSD + the align block-size lines x$MSB -- the PAGE=1088 geometry)"
else
  echo "R380_MAMBA_DTYPE: FAIL (mamba dtype echo='$MSD' block-size lines='$MSB')"; GATE_FAIL=$((GATE_FAIL+1))
fi

TLG=$(gcount "cache_pages=3932160")
TLB=$(gcount "cache_pages=2097152")
if [ "${TLG:-0}" -ge 1 ] && [ "${TLB:-0}" = "0" ]; then
  echo "R380_LAYERLOG_OK (serve.log: the 15 GiB tier x$TLG + zero 8 GB defaults -- the same-size BF16 store renders the same tier arithmetic; the r369 engine-side proof rides along)"
else
  echo "R380_LAYERLOG: FAIL (tier lines='$TLG' default lines='$TLB')"; GATE_FAIL=$((GATE_FAIL+1))
fi
docker exec $CNAME grep -m2 -n "PLE paged tier:" /root/serve_full.log > "$D/ple_tierlog_linesA.txt" 2>/dev/null || true

# ---- the idx-fp8 champion record rides (the r372 posture both cells
# hold, so the ONE axis is the weights/online-quant posture) ----
IDXA=$(gcount "QSA indexer cache: raw_key=bfloat16 compressed=float8_e4m3fn source=fp8")
IDXAD=$(gcount "QSA indexer cache: raw_key=bfloat16 compressed=bfloat16 source=auto")
idx_record_capture "$D" "$D/idx_records_cellA.txt"
echo "idx_records_cellA: fp8_lines=$IDXA auto_lines=$IDXAD" | tee -a "$D/markers.txt"
if [ "${IDXA:-0}" -ge 1 ] && [ "${IDXAD:-0}" = "0" ]; then
  echo "R380_IDXD_RECORD_OK (the champion idx posture: $IDXA construction(s) resolved compressed=float8_e4m3fn source=fp8, zero resolved the bf16 default)"
else
  echo "R380_IDXD_RECORD: FAIL (fp8 records='$IDXA' default records='$IDXAD' -- the champion idx-fp8 posture did not hold on the online-quant cell; read $D/idx_records_cellA.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- the serve process environ carries the champion idx env (the
# front-end half of the r372 posture; the engine-side half is the
# record above) ----
docker exec $CNAME bash -c 'for p in $( (pgrep -f "vllm serve"; pgrep -f EngineCore) | sort -un ); do c=$(cat /proc/$p/comm 2>/dev/null); [ "$c" = bash ] && continue; echo "== pid $p comm=$c"; tr "\0" "\n" < /proc/$p/environ | grep -E "^(VLLM_QSA_INDEXER_KV_DTYPE|VLLM_PLE_CACHE_GB|IEXP_QSA_FUSED_TOPK)="; done' \
  > "$D/process_idx_env.txt" 2>&1 || true
cat "$D/process_idx_env.txt"
if grep -q "^VLLM_QSA_INDEXER_KV_DTYPE=fp8$" "$D/process_idx_env.txt"; then
  echo "R380_IDXD_ENV_OK (the serve PROCESS environ carries VLLM_QSA_INDEXER_KV_DTYPE=fp8 -- the champion idx posture rode the online-quant cell)"
else
  echo "R380_IDXD_ENV: FAIL (the serve process environ lacks the idx-dtype env -- the champion posture never reached the process; read $D/process_idx_env.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
IDXW=$(gcount "Unknown vLLM environment variable detected: VLLM_QSA_INDEXER_KV_DTYPE")
[ "${IDXW:-0}" -ge 1 ] \
  || { echo "R380_IDXD_ENVWARN: FAIL (no envs.py VLLM_QSA_INDEXER_KV_DTYPE warning in serve.log -- the serve process never saw the knob env)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${IDXW:-0}" -ge 1 ] && echo "R380_IDXD_ENVWARN_OK (serve.log envs.py warning x$IDXW)"

docker cp $CNAME:/root/serve_full.log "$D/serve.log" >/dev/null 2>&1 || \
  docker exec $CNAME cat /root/serve_full.log > "$D/serve.log" 2>/dev/null || true
echo "== cell A KV pool arithmetic (bank) ==" | tee "$D/kv_pool_cellA.txt"
kv_pool_capture "$D/serve.log" "$D/kv_pool_cellA.txt"
TOKA=$(kv_tokens "$D/serve.log")
echo "kv_tokens_cellA=${TOKA:-absent} (the champion cell B measures its own; the EXPECTED direction is a larger pool than the champion's 574,619 by the weights arithmetic -- the experts drop fp8->mxfp4 ~4.25 bits/elem, the non-expert tree grows fp8->bf16 2x, the net is THIS cell's MEASUREMENT, never the gate -- the r369 law)" | tee -a "$D/markers.txt"
if [ -n "${TOKA:-}" ] && [ "$TOKA" -ge 500000 ]; then
  echo "R380_POOL_OK (cell A: $TOKA tokens >= the 500,000 catastrophic floor; the unquantized experts tree would have OOM'd the boot LOUD and a partial quant fails the boot-line count -- the pool arithmetic IS the weights-footprint record)"
elif [ -n "${TOKA:-}" ]; then
  echo "R380_POOL: FAIL (cell A: $TOKA tokens < 500,000 -- a capacity regression far beyond the weights arithmetic; read $D/kv_pool_cellA.txt)"; GATE_FAIL=$((GATE_FAIL+1))
else
  echo "R380_POOL: FAIL (no XPU KV cache size line in cell A serve.log -- the wheel's page byte math never ran; read $D/kv_pool_cellA.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- cell A generations (the e2e arbiter: real temp-0 generations
# THROUGH the online-quantized experts -- a coherent battery + the
# P1 Paris gate is the fork's standing minimal-coherence bar; garbage
# or nan logprobs is the r268c/r373-5b landmine class. The deeper
# mxfp4-experts quality question is the P7.8 faces' measurement,
# never this battery's) ----
text_battery "$D" "$SERVEDA"
cp "$D/probe.out" "$D/probe_cellA.out" 2>/dev/null || true
cp "$D/probe.sha256" "$D/probe_cellA.sha256" 2>/dev/null || true

# ---- the fused-selection gate (rides along) ----
FUSEDN=$(gcount "_qsa_topk_expand")
echo "R380_FUSED_KERNEL_LINES=${FUSEDN:-0} (expect >= 1 -- the r367 champion selection rides along)"
docker exec $CNAME grep -m6 -n "_qsa_topk_expand" /root/serve_full.log > "$D/fused_kernel_lines.txt" 2>/dev/null || true
cat "$D/fused_kernel_lines.txt"
if [ "${FUSEDN:-0}" -ge 1 ]; then
  echo "R380_TOPK_FUSED_OK (serve.log: ${FUSEDN} _qsa_topk_expand lines -- the fused selection stays live over the online-quant weights)"
else
  echo "R380_TOPK_FUSED: FAIL (zero _qsa_topk_expand lines -- the fused path never ran)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- banked wiring evidence (no gate -- boot-loud is the wiring gate) ----
echo "== cell A wiring + posture evidence greps (bank, no gate) ==" | tee -a "$D/wiring_evidence.txt"
grep -m3 -n "Qwen4MoeForConditionalGeneration" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "arch_string_absent" >> "$D/wiring_evidence.txt"
grep -m2 -n "language_model_only" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "language_model_only_line_absent" >> "$D/wiring_evidence.txt"
grep -m3 -n "dtype=torch" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "dtype_lines_absent" >> "$D/wiring_evidence.txt"
grep -m2 -n "Unknown vLLM environment variable detected: VLLM_QSA" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "idx_envwarn_absent" >> "$D/wiring_evidence.txt"
grep -c "_qsa_topk_expand" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "fused_count_absent" >> "$D/wiring_evidence.txt"
grep -n "QSA indexer cache:" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "idx_records_absent" >> "$D/wiring_evidence.txt"
grep -n "to store kv cache" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "store_lines_absent" >> "$D/wiring_evidence.txt"
grep -n "Quantized .* layers of types:" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "quantlines_absent" >> "$D/wiring_evidence.txt"
cat "$D/wiring_evidence.txt"

# ===================== CELL B: the champion-identity cell =====================
echo "R380_CELLB_BEGIN (the FP8-checkpoint champion + NO ARC_QUANTCFG -- the default-identical law: the env-only overlay must disturb NOTHING when the quant flag is absent; the pool expected ~= 574,619, the SIXTH consecutive exact reproduction [r372/r375/r376/r377-run1/r377a])"
docker rm -f $CNAME >/dev/null 2>&1
docker stats --no-stream $CNAME > "$D/ctr_stats_cellA.txt" 2>/dev/null || true
free -g > "$D/ram_between_cells.txt" 2>/dev/null || true
env ARC_IMAGE=$IMG ARC_NAME=$CNAME \
    ARC_MODEL=$MODELB ARC_SERVED=$SERVEDB \
    ARC_TEXTONLY=1 ARC_SPEC=0 ARC_GRAPH=0 ARC_LMC=0 \
    ARC_PLE_NVME=$PLE_B \
    ARC_PLE_CACHE_GB=$CACHE_GB \
    ARC_QSA_FUSED=1 \
    ARC_INDEXER_KV_DTYPE=fp8 \
    ARC_KVDTYPE=fp8_e4m3 \
    bash $R/serve_arc_b70.sh > "$D/bootB.txt" 2>&1
grep -q "ARC_SERVE_P7 textonly=1 compile=none topk=fused plecache=15g idxdtype=fp8" "$D/bootB.txt" \
  || { echo "R380_CELLB_IDXD: FAIL (the P7 line does not show idxdtype=fp8)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_P7 textonly=1 compile=none topk=fused plecache=15g idxdtype=fp8" "$D/bootB.txt" \
  && echo "R380_CELLB_IDXD_BOOT_OK (bootB: idxdtype=fp8 -- the champion idx posture resolved)"
grep -q "ARC_SERVE_KNOBS dtype=<config-driven> kvdtype=fp8_e4m3" "$D/bootB.txt" \
  || { echo "R380_CELLB_KVD: FAIL (the KNOBS line does not show kvdtype=fp8_e4m3 -- the champion main-KV posture lost)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_KNOBS dtype=<config-driven> kvdtype=fp8_e4m3" "$D/bootB.txt" \
  && echo "R380_CELLB_KVD_BOOT_OK (bootB: kvdtype=fp8_e4m3 -- the fp8 champion identity)"
grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven> qcfg= graph=" "$D/bootB.txt" \
  || { echo "R380_CELLB_QCFG: FAIL (the launch echo does not show the EMPTY qcfg -- the champion cell must carry NO quantization-config)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven> qcfg= graph=" "$D/bootB.txt" \
  && echo "R380_CELLB_QCFG_OK (bootB: qcfg EMPTY -- the champion posture, the overlay inert when the quant flag is absent)"
grep -q "ARC_SERVE_LAUNCHED" "$D/bootB.txt" \
  || { echo "R380_CELLB_LAUNCH: FAIL (no launch echo on the champion cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_SKIN family=qwen4" "$D/bootB.txt" \
  || { echo "R380_CELLB_SKIN: FAIL (the champion cell lost the qwen4 skin)"; GATE_FAIL=$((GATE_FAIL+1)); }

if boot_wait "cellB_fp8champion"; then
  echo "R380_CELLB_BOOT_OK (cell B health-200 -- the fp8 champion boots undisturbed) $(date -u +%H:%M:%SZ)"
else
  echo "R380_CELLB_BOOT: FAIL (cell B did not reach health -- the champion path broke; read $D/bootB.txt) $(date -u +%H:%M:%SZ)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVEDB"; then
  echo "R380_CELLB_IDENTITY_OK"
else
  echo "R380_CELLB_IDENTITY: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi
docker cp $CNAME:/root/serve_full.log "$D/serveB.log" >/dev/null 2>&1 || \
  docker exec $CNAME cat /root/serve_full.log > "$D/serveB.log" 2>/dev/null || true

# the champion-identity gates: the fp8 config echo + the fp8 store line
# (the standard resolve path the champion rides) + ZERO main-KV
# records (the MX record prints in the MX branch only) + ZERO
# Quantized lines (the champion is checkpoint-native quant -- NO
# online quantization record may exist on the identity cell)
KVEB=$(grep -c "kv_cache_dtype=fp8_e4m3" "$D/serveB.log" 2>/dev/null || true)
KVEB=$(echo "${KVEB:-0}" | head -1)
if [ "${KVEB:-0}" -ge 1 ]; then
  echo "R380_CELLB_KVD_ECHO_OK (serveB: kv_cache_dtype=fp8_e4m3 x$KVEB -- the r370 champion main-KV posture)"
else
  echo "R380_CELLB_KVD_ECHO: FAIL (no kv_cache_dtype=fp8_e4m3 in serveB.log)"; GATE_FAIL=$((GATE_FAIL+1))
fi
KVS=$(grep -c "Using fp8_e4m3 data type to store kv cache" "$D/serveB.log" 2>/dev/null || true)
KVS=$(echo "${KVS:-0}" | head -1)
if [ "${KVS:-0}" -ge 1 ]; then
  echo "R380_CELLB_KVD_STORE_OK (serveB: the main-KV fp8 store line x$KVS -- the standard resolve path the champion rides)"
else
  echo "R380_CELLB_KVD_STORE: FAIL (no fp8 store line in serveB.log -- the champion identity lost)"; GATE_FAIL=$((GATE_FAIL+1))
fi
MXB=$(grep -c "QSA main-KV cache:" "$D/serveB.log" 2>/dev/null || true)
MXB=$(echo "${MXB:-0}" | head -1)
echo "mx_records_cellB: total_lines=$MXB (must be 0)" | tee -a "$D/markers.txt"
if [ "${MXB:-0}" = "0" ]; then
  echo "R380_CELLB_MXOFF_OK (serveB: ZERO main-KV records)"
else
  echo "R380_CELLB_MXOFF: FAIL ($MXB 'QSA main-KV cache:' records on the fp8 cell -- read $D/serveB.log)"; GATE_FAIL=$((GATE_FAIL+1))
fi
QTB=$(grep -c "Quantized .* layers of types:" "$D/serveB.log" 2>/dev/null || true)
QTB=$(echo "${QTB:-0}" | head -1)
echo "quantlines_cellB: total_lines=$QTB (must be 0 -- the champion is checkpoint-native quant; an online-quant record on the identity cell means the overlay leaked)" | tee -a "$D/markers.txt"
if [ "${QTB:-0}" = "0" ]; then
  echo "R380_CELLB_QUANTOFF_OK (serveB: ZERO Quantized lines -- the identity cell carries no online quantization, the overlay inert mode-off)"
else
  echo "R380_CELLB_QUANTOFF: FAIL ($QTB 'Quantized ...' lines on the champion cell -- read $D/serveB.log)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# the champion idx record rides identically
IDXB=$(grep -c "QSA indexer cache: raw_key=bfloat16 compressed=float8_e4m3fn source=fp8" "$D/serveB.log" 2>/dev/null || true)
IDXB=$(echo "${IDXB:-0}" | head -1)
grep -n "QSA indexer cache:" "$D/serveB.log" > "$D/idx_records_cellB.txt" 2>/dev/null || true
cat "$D/idx_records_cellB.txt"
echo "idx_records_cellB: fp8_lines=$IDXB" | tee -a "$D/markers.txt"
if [ "${IDXB:-0}" -ge 1 ]; then
  echo "R380_CELLB_IDXD_OK (serveB: $IDXB fp8 idx construction(s) -- the champion idx posture reproduced)"
else
  echo "R380_CELLB_IDXD: FAIL (no fp8 idx records in serveB.log)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# the champion process environ census (pids_seen guard -- never a
# vacuous green)
docker exec $CNAME bash -c 'for p in $( (pgrep -f "vllm serve"; pgrep -f EngineCore) | sort -un ); do c=$(cat /proc/$p/comm 2>/dev/null); [ "$c" = bash ] && continue; echo "== pid $p comm=$c"; tr "\0" "\n" < /proc/$p/environ | grep -E "^VLLM_QSA_INDEXER_KV_DTYPE="; done' \
  > "$D/process_idx_envB.txt" 2>&1 || true
PIDSEEN=$(grep -c "^== pid" "$D/process_idx_envB.txt" 2>/dev/null || true)
PIDSEEN=$(echo "${PIDSEEN:-0}" | head -1)
IDXENVB=$(grep -c "^VLLM_QSA_INDEXER_KV_DTYPE=fp8$" "$D/process_idx_envB.txt" 2>/dev/null || true)
IDXENVB=$(echo "${IDXENVB:-0}" | head -1)
echo "cellB_environ_census: pids_seen=$PIDSEEN idx_env_lines=$IDXENVB" | tee -a "$D/markers.txt"
if [ "$PIDSEEN" -ge 1 ] && [ "${IDXENVB:-0}" -ge 1 ]; then
  echo "R380_CELLB_ENV_OK ($PIDSEEN serve/EngineCore processes censused, the idx env present -- the champion posture rode cell B too)"
else
  echo "R380_CELLB_ENV: FAIL (census pids='$PIDSEEN' idx_env_lines='$IDXENVB' -- vacuous census or the idx env missing; read $D/process_idx_envB.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# the champion axes re-proven on the identity cell (mamba dtype + block
# size + the 15 GiB tier)
MSDB=$(grep -c "mamba_ssm_cache_dtype': 'float16'" "$D/serveB.log" 2>/dev/null || true)
MSBB=$(grep -c "Setting attention block size to 1088" "$D/serveB.log" 2>/dev/null || true)
if [ "${MSDB:-0}" -ge 1 ] && [ "${MSBB:-0}" -ge 1 ]; then
  echo "R380_CELLB_MAMBA_OK (serveB: mamba dtype x$MSDB + block-size lines x$MSBB)"
else
  echo "R380_CELLB_MAMBA: FAIL (mamba dtype='$MSDB' block-size='$MSBB')"; GATE_FAIL=$((GATE_FAIL+1))
fi
TLGB=$(grep -c "cache_pages=3932160" "$D/serveB.log" 2>/dev/null || true)
TLBB=$(grep -c "cache_pages=2097152" "$D/serveB.log" 2>/dev/null || true)
if [ "${TLGB:-0}" -ge 1 ] && [ "${TLBB:-0}" = "0" ]; then
  echo "R380_CELLB_LAYERLOG_OK (serveB: the 15 GiB tier x$TLGB + zero 8 GB defaults)"
else
  echo "R380_CELLB_LAYERLOG: FAIL (tier='$TLGB' default='$TLBB')"; GATE_FAIL=$((GATE_FAIL+1))
fi

echo "== cell B KV pool arithmetic (bank -- the champion-identity evidence) ==" | tee "$D/kv_pool_cellB.txt"
kv_pool_capture "$D/serveB.log" "$D/kv_pool_cellB.txt"
TOKB=$(kv_tokens "$D/serveB.log")
echo "kv_tokens_cellB=${TOKB:-absent} (expected ~= 574,619 -- the r372 cell-A reproduction the r375, r376, r377-run1, AND r377a cells reproduced EXACTLY, the FIFTH consecutive; this leg's cell B is the SIXTH)" | tee -a "$D/markers.txt"
if [ -n "${TOKB:-}" ] && [ "$TOKB" -ge 500000 ]; then
  echo "R380_CELLB_POOL_OK (cell B: $TOKB tokens >= the 500,000 band; expected ~= 574,619 -- the pool is the identity base)"
elif [ -n "${TOKB:-}" ]; then
  echo "R380_CELLB_POOL: FAIL (cell B: $TOKB tokens < 500,000 -- the champion identity lost capacity)"; GATE_FAIL=$((GATE_FAIL+1))
else
  echo "R380_CELLB_POOL: FAIL (no XPU KV cache size line in cell B serve.log)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# the champion cell battery: MUST generate (a broken champion path = a
# leg failure, not a measurement)
text_battery "$D" "$SERVEDB"
cp "$D/probe.out" "$D/probe_cellB.out" 2>/dev/null || true
cp "$D/probe.sha256" "$D/probe_cellB.sha256" 2>/dev/null || true
PNB=$(grep -c PROMPT_OK "$D/probe_cellB.out" 2>/dev/null || true)
if [ "${PNB:-0}" = "3" ]; then
  echo "R380_CELLB_TEXT_OK (3x PROMPT_OK on the champion cell)"
else
  echo "R380_CELLB_TEXT: FAIL (PROMPT_OK count='$PNB' on the champion cell -- the fp8 path cannot generate)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- the A/B comparison record (identity is a RECORD, never a gate:
# the online-mxfp4 experts carry e2m1 nibbles + per-32-group E8M0
# scales vs the champion's checkpoint-fp8 block-quantized experts, so
# temp-0 divergence is expected and is the quality record the P7.8
# faces measure properly; the r369 cross-image law) ----
if [ -s "$D/probe_cellB.out" ]; then
  {
    echo "== online-mxfp4 A/B temp-0 comparison (BF16 base + online mxfp4 experts vs the FP8-checkpoint champion), 3 prompts =="
    diff <(grep "^PROMPT_FULL" "$D/probe_cellA.out") <(grep "^PROMPT_FULL" "$D/probe_cellB.out") \
      && echo "COMPARE: BYTE-IDENTICAL generations on all 3 prompts (the online-mxfp4 experts indistinguishable from the champion on this battery)" \
      || echo "COMPARE: DIVERGED (see the diff above -- the per-prompt online-mxfp4-vs-checkpoint-fp8 divergence record, expected from the weights-format difference; the P7.8 faces measure the quality properly)"
    echo "kv_tokens cellA(bf16base+mxfp4experts)=${TOKA:-absent} cellB(fp8champion)=${TOKB:-absent}"
    if [ -n "${TOKA:-}" ] && [ -n "${TOKB:-}" ]; then
      echo "ab_pool_delta=$((TOKA - TOKB)) tokens (cell A minus cell B -- the MEASURED weights-footprint record: the experts fp8->mxfp4 shrink vs the non-expert tree fp8->bf16 growth; the r372 champion baseline 574,619)"
    fi
  } > "$D/ab_compare.txt" 2>&1
  cat "$D/ab_compare.txt"
fi
[ -n "${TOKA:-}" ] && [ -n "${TOKB:-}" ] \
  && echo "ab_pool_delta=$((TOKA - TOKB)) tokens (A=$TOKA bf16base+mxfp4 vs B=$TOKB fp8champion; the champion baseline 574,619)" | tee -a "$D/markers.txt"

docker rm -f $CNAME >/dev/null 2>&1
free -g > "$D/ram_after.txt" 2>/dev/null || true

TB=$(grep -c "Traceback (most recent call last)" "$D/serve.log" 2>/dev/null || true)
TB=$(echo "${TB:-0}" | head -1)
[ "$TB" = "0" ] || { echo "R380_TRACEBACK: FAIL ($TB in cell A serve.log -- a traceback on the online-quant cell is the composition law firing or a NEW defect class)"; GATE_FAIL=$((GATE_FAIL+1)); }
TBB=$(grep -c "Traceback (most recent call last)" "$D/serveB.log" 2>/dev/null || true)
TBB=$(echo "${TBB:-0}" | head -1)
[ "$TBB" = "0" ] || { echo "R380_CELLB_TRACEBACK: FAIL ($TBB in cell B serveB.log)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- the RAM-budget gate ----
dmesg 2>/dev/null | awk -v t0="$KM" \
  '{ s = $1; gsub(/[][]/, "", s); if ((s + 0) >= (t0 + 0)) print }' \
  | grep -iE "out of memory|oom-kill|oom_reaper|killed process" \
  > "$D/oom_scan.txt" || true
OOMN=$(wc -l < "$D/oom_scan.txt")
echo "oom_lines=$OOMN" >> "$D/markers.txt" 2>/dev/null || true
echo "RAM: oom_lines=$OOMN"
if [ "$OOMN" = "0" ]; then
  echo "R380_RAM_OK (zero oom/kill lines at/after the leg mark)"
else
  echo "R380_RAM: FAIL ($OOMN oom/kill lines at/after the leg mark -- read $D/oom_scan.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- kernel health ----
if khealth "$D" "$KM" "onlineq_mxfp4_ab"; then
  echo "R380_KHEALTH_OK"
else
  echo "R380_KHEALTH: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- verdict (the EXIT trap restores W14 -- r262 blocks until healthy) ----
if [ "$GATE_FAIL" = "0" ]; then
  echo "R380_ONLINEQ_VERDICT GREEN GATE_FAIL=0 CELL_A=bf16base_mxfp4experts_tokens_${TOKA:-NA} CELL_B=fp8champion_tokens_${TOKB:-NA}$( [ -n "${TOKA:-}" ] && [ -n "${TOKB:-}" ] && echo _pool_delta_$((TOKA - TOKB)) ) $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R380_NEXT: the GREEN close-out (pull, bank, VERDICT + SHA256SUMS + born-redaction + the docs re-tells [CHANGELOG P7.6b D2 + STATUS-arc + the three history rows + both evidence-total claim sites] + the r342/r346/r347/r348 freeze chain + instruments + the banking PR) -- the online-quant parity menu's mxfp4 entry LANDED, then D3 (r381) the online mxfp8 leg (the same vehicle, ARC_QUANT=online + ARC_QUANTCFG='{\"moe\":\"mxfp8\"}'), then P7.7 MTP k=3"
else
  echo "R380_ONLINEQ_VERDICT RED GATE_FAIL=$GATE_FAIL CELL_A=bf16base_mxfp4experts_tokens_${TOKA:-NA} CELL_B=fp8champion_tokens_${TOKB:-NA} $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R380_NEXT: read $D/serve.log + $D/serveB.log + $D/bootA.txt + $D/bootB.txt + $D/quantlines_cellA.txt + $D/moe_census_cellA.txt + $D/idx_records_cellA.txt, fix boot-loud, re-leg (the PLE staging's bank $D/stage_ple.log rides the same dir; the r377a honest-two-run-record class)"
fi
