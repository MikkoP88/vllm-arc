#!/bin/bash
# r370_kvdtype_ab.sh -- the P7.6 KV-DTYPE A/B leg of Qwen4-35B-A3B on the
# UNCHANGED p74d champion image (vllm-arc:v0.30.0-b70-p74d, the r369
# build on the 0bb0040a content commit) and the UNCHANGED r368 serve
# build (6d048b02cf17ea615e0c6a685b1447a0). No rebuild, no serve-script
# change: the KV dtype is the serve arg ARC_KVDTYPE (the exec block's
# --kv-cache-dtype), already family-neutral in the script, and the
# resolved posture renders on the ARC_SERVE_KNOBS kvdtype= field.
#
# WHAT THIS LEG PROVES (plan P7.6, the KV/indexer dtype leg): the fp8
# KV posture has been the LIVE champion since r367 (every banked
# serve.log resolves kv_cache_dtype=fp8_e4m3) but NO leg gate ever
# owned the axis. This leg converts it into a positively-gated,
# recorded-value proof and closes the lane's dtype decisions by
# measurement:
#   CELL A (the champion, ARC_KVDTYPE unset = fp8_e4m3): the full
#     posture gates ride (skin/quant/compile/dtype/topk/plecache) plus
#     THE RUNG'S OWN KV GATES, all from the RECORDED engine lines
#     (the end-to-end telemetry law):
#       - the EngineCore config echo kv_cache_dtype=fp8_e4m3,
#       - the cache.py store line "Using fp8_e4m3 data type to store
#         kv cache" (the quantize-at-write path),
#       - the mamba state dtype echo mamba_ssm_cache_dtype float16 +
#         the align block-size lines (the GDN-side state axis),
#       - the KV pool arithmetic: XPU KV cache size >= 500,000 tokens
#         (the one-sided regression band under the r369 banked
#         baseline 543,162; the exact recorded value + the
#         concurrency line are BANKED, never gate-derived).
#   CELL B (the comparison, ARC_KVDTYPE=auto = BF16 KV): the upstream
#     no-quantization reference cell on the same image + posture.
#     Two honest outcomes, both MEASUREMENTS (the cell never fails the
#     leg on capacity):
#       - FITS: the bf16 pool tokens recorded (the fp8-vs-bf16 capacity
#         ratio MEASURED, not derived), the 3-prompt battery runs
#         (PROMPT_OK x3 REQUIRED -- a booted bf16 cell that cannot
#         generate means the comparison path is broken), and the
#         temp-0 generation bytes are diffed against cell A
#         (kvdtype_compare.txt -- identity or divergence is the
#         RECORD, never a gate: cross-dtype temp-0 identity is not a
#         claim, the r369 cross-image law).
#       - REFUSES (bf16 pool < max_model_len 262144): the engine's
#         refusal lines banked; CELL_B=REFUSED_CAPACITY -- the fp8
#         posture's capacity necessity proven BY MEASUREMENT.
#
# THE LANE'S DECISIONS (recorded in the bank's findings_p76.txt with
# the arithmetic + reopening conditions, closed by this leg's evidence):
#   - fp8 KV: VALIDATED as the champion (cell A's gates + cell B's
#     comparison). The plan P7.0 line "KV is NOT the binding constraint
#     at fp8" (2.07x concurrency at 262,144) holds.
#   - fp8 QSA indexer: CLOSED-NEGATIVE at this posture. The upstream
#     reference (P7.1 extraction, nvidia/qsa_indexer.py) applies
#     indexer_kv_dtype fp8 to the COMPRESSED cache only (plain E4M3,
#     no scales, fp8 x fp8 direct dots; the raw key cache stays BF16
#     always) -- a Blackwell-class dot-SPEED play. Xe2 has no native
#     fp8 dot (the r252 verdict), the compressed cache is ~1-2% of the
#     per-token pool (main KV fp8 = 10 QSA layers x 2 x 1 head/rank x
#     256 x 1 B = 5,120 B/token/rank), and the pinned wheel carries NO
#     indexer_kv_dtype axis at all. Reopens: a native xe2 fp8-dot
#     kernel class, or a battery-scale measurement naming the
#     compressed cache a bottleneck.
#   - nvfp4 KV: CLOSED-NEGATIVE at this posture. The QAT-native
#     recipe posture would cut main-KV ~1.78x (e2m1 + per-16 scales),
#     but KV is not binding (P7.0 arithmetic + the banked full-util
#     line: 8.26 GiB fully-utilized = ~1.7M fp8 tokens) and the cost
#     is a new nvfp4 KV-store + dequant-on-read kernel class in the
#     sparse QSA owner. Reopens: the 1M-window posture becomes the
#     target, or the xe2 kernel class changes (the r252 form).
#
# Gates (GATE_FAIL is a count; LEG_VERDICT GREEN = zero):
#   R370_MANIFEST_OK     p74d_fork_sha=0bb0040a + built_by=r369 + the
#                        p74c parent pin 0c1d9347 + the installed
#                        kernel FORM + layerlog FORM checks
#   R370_SERVESCRIPT_OK  the rig's serve_arc_b70.sh = the r368 build
#                        6d048b02cf17ea615e0c6a685b1447a0 (UNCHANGED)
#   R370_PLE_STORE_OK    the staged int6 store at exact sizes
#   R370_KVD_BOOT_OK     bootA.txt shows kvdtype=fp8_e4m3 on the
#                        ARC_SERVE_KNOBS line (cell A resolved)
#   R370_KVD_ECHO_OK     serve.log kv_cache_dtype=fp8_e4m3 (>= 1)
#   R370_KVD_STORE_OK    serve.log "Using fp8_e4m3 data type to store
#                        kv cache" (>= 1 -- the store path)
#   R370_MAMBA_DTYPE_OK  serve.log mamba_ssm_cache_dtype float16 +
#                        the attention-block-size align lines (>= 1)
#   R370_KV_POOL_OK      XPU KV cache size >= 500,000 tokens (the
#                        regression band; exact value banked)
#   R370_TOPK_FUSED_OK   topk=fused on the P7 line + the fused-kernel
#                        name count >= 1 (the r367 champion rides)
#   R370_PLECBOOT_OK     plecache=15g on the P7 line (the r368
#                        whole-table posture rides)
#   R370_LAYERLOG_OK     cache_pages=3932160 >= 1 AND
#                        cache_pages=2097152 == 0 (the r369 tier
#                        record corroborates at the engine)
#   R370_SKIN_OK         family=qwen4 tmpl=<native> rp=<none> tp=<none>
#                        + ARC_SERVE_P7 textonly=1
#   R370_QUANT_OK        quant=<config-driven> (the flag omitted)
#   R370_COMPILE_OK      compile=none (boot) + CompilationMode.NONE
#   R370_DTYPE_OK         dtype=<config-driven> (boot) +
#                        dtype=torch.bfloat16 (serve.log)
#   R370_BOOT_OK          health-200 + EngineCore alive + tracebacks=0
#   R370_IDENTITY_OK      /v1/models carries the served name
#   R370_TEXT_OK          3x PROMPT_OK + LP_NAN 0 + LP_N>=1 + P1 Paris
#   R370_CELLB_KVD_OK    (when cell B boots) bootB kvdtype=auto +
#                        serveB kv_cache_dtype=auto + the fp8 store
#                        line == 0 (the discriminator)
#   R370_CELLB_TEXT_OK   (when cell B boots) 3x PROMPT_OK + LP gates
#   R370_RAM_OK           zero oom/kill dmesg lines at/after the mark
#   R370_KHEALTH_OK       zero kernel-fault dmesg lines at/after the
#                         mark
#   R370_W14_RESTORE_OK   the trap restore reached HEALTH_OK/GEN_OK or
#                         ALREADY_HEALTHY
# Banked evidence (no gate, the record): the KV pool lines for BOTH
# cells (Available KV cache memory / XPU KV cache size / Maximum
# concurrency), kvdtype_compare.txt (the per-prompt temp-0 diff), the
# cell-B refusal lines when it refuses, the full serve logs, the
# fused-kernel telemetry, the RAM trio + docker stats, the arch string.
#
# W14 discipline: docker stop radiance-test before the leg (it owns
# host port 8000 -- the W14-owns-port-8000 law: gate health on
# /v1/models IDENTITY, never /health alone); the EXIT trap restores
# W14 via the CLEAN recipe (r262_w14_restore.sh). Foreign containers
# (radiance-test, vxk-arc3-builder, litellm-proxy) are never killed.
#
# Launch (ship + launch in SEPARATE ssh calls, md5-verified ship --
# tools/ar/r370_ship_kvdtype.sh ships this runner; the serve script is
# UNCHANGED on the rig):
#   ssh rig: md5sum /root/build/r370_kvdtype_ab.sh   # verify
#   ssh rig: mkdir -p /root/build/p76_r370_kvdtype
#   ssh rig: nohup setsid bash /root/build/r370_kvdtype_ab.sh \
#     > /root/build/p76_r370_kvdtype/leg.log 2>&1 &
set -uo pipefail
R=/root/build
IMG=vllm-arc:v0.30.0-b70-p74d
CNAME=arc-p74d
MODEL=/models/qwen4-35b-a3b-fp8
SERVED=qwen4-35b-a3b-fp8
D=$R/p76_r370_kvdtype
GATE_FAIL=0
SERVE_MD5=6d048b02cf17ea615e0c6a685b1447a0   # the UNCHANGED r368 build
PLE_DIR=/pleoffload_q4a3b
CACHE_GB=15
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

# ---- preflight ----
echo "R370_KVDTYPE_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG model=$MODEL served=$SERVED bank=$D cells=A:fp8_e4m3(default),B:bf16(ARC_KVDTYPE=auto)"
KM=$(kmark); echo "kernel_mark=$KM"
free -g > "$D/ram_before.txt" 2>/dev/null || true

docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74d_fork_sha=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74d_fork_sha=0bb0040a" \
  || { echo "R370_MANIFEST_STALE (no p74d_fork_sha=0bb0040a -- the r369 content commit)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74d_built_by=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74d_built_by=r369" \
  || { echo "R370_NOT_THE_R369_BUILD"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74d_parent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74d_parent=p74c_fork_sha=0c1d9347" \
  || { echo "R370_PARENT_PIN_MISMATCH (need the p74c parent pin 0c1d9347)"; exit 1; }
# the in-image kernel-form preflight (the r367 build assert already
# proved it; the leg re-proves cheaply on the INSTALLED bytes -- the
# same byte-form keys the r366 oracle FORM gate checks)
FORMN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^        if (block >= 0) | (k < complete_blocks):$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/ops/qsa.py' 2>/dev/null)
FORMN=$(echo "${FORMN:-QSA_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$FORMN" = "1" ] \
  || { echo "R370_KERNEL_FORM_STALE (three-region guard count='$FORMN' != 1 -- the installed kernel is not the r366 fix; byte-form keys are indentation-anchored, the r363b law)"; exit 1; }
TLOGN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^        logger.info($" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/offload/ple_nvme.py' 2>/dev/null)
TLOGN=$(echo "${TLOGN:-PLEF_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$TLOGN" = "1" ] \
  || { echo "R370_LAYERLOG_FORM_STALE (installed ple_nvme.py logger.info count='$TLOGN' != 1 -- the image is not the r369 layer-voice build; byte-form keys are indentation-anchored, the r363b law)"; exit 1; }
echo "R370_MANIFEST_OK (p74d @ 0bb0040a, r369 build, p74c parent, the r366 kernel fix + the r369 tier record installed)"

RM=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1)
[ "${RM:-x}" = "$SERVE_MD5" ] \
  || { echo "R370_SERVESCRIPT_REFUSED (rig=$RM want=$SERVE_MD5 -- the UNCHANGED r368 build)"; exit 1; }
echo "R370_SERVESCRIPT_OK ($SERVE_MD5, the unchanged r368 build)"

PT=$(stat -c %s "$PLE_DIR/ple_ngram.int6" 2>/dev/null || echo -n)
[ "$PT" = "15360344064" ] \
  || { echo "R370_PLE_STORE_REFUSED (int6 size '${PT:-absent}' != 15360344064 -- run the r358b staging first)"; exit 1; }
PS=$(stat -c %s "$PLE_DIR/ple_ngram.scales.f16" 2>/dev/null || echo -n)
[ "$PS" = "1280028672" ] \
  || { echo "R370_PLE_STORE_REFUSED (scales size '${PS:-absent}' != 1280028672)"; exit 1; }
echo "R370_PLE_STORE_OK ($PLE_DIR: int6 $PT B + scales $PS B; the ${CACHE_GB} GiB whole-table tier rides along)"

if docker ps --format '{{.Names}}' | grep -q '^arc-'; then
  echo "R370_REFUSED (an arc leg is already live -- never a second leg)"; exit 1
fi

# ---- W14 stop (owns host port 8000; stopped, never killed) ----
docker stop radiance-test
echo "R370_W14_STOPPED $(date -u +%H:%M:%SZ)"

# ===================== CELL A: the fp8 champion =====================
# The r369 champion posture UNCHANGED (ARC_KVDTYPE deliberately unset:
# the serve default fp8_e4m3 IS the posture under proof).
env ARC_IMAGE=$IMG ARC_NAME=$CNAME \
    ARC_MODEL=$MODEL ARC_SERVED=$SERVED \
    ARC_TEXTONLY=1 ARC_SPEC=0 ARC_GRAPH=0 ARC_LMC=0 \
    ARC_PLE_NVME=$PLE_DIR \
    ARC_PLE_CACHE_GB=$CACHE_GB \
    ARC_QSA_FUSED=1 \
    bash $R/serve_arc_b70.sh > "$D/bootA.txt" 2>&1
grep -q "ARC_SERVE_KNOBS dtype=<config-driven> kvdtype=fp8_e4m3" "$D/bootA.txt" \
  || { echo "R370_KVD_BOOT: FAIL (the KNOBS line does not show kvdtype=fp8_e4m3 -- the champion dtype did not resolve)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_KNOBS dtype=<config-driven> kvdtype=fp8_e4m3" "$D/bootA.txt" \
  && echo "R370_KVD_BOOT_OK (bootA: kvdtype=fp8_e4m3 -- the champion KV dtype resolved at the serve layer)"
grep -q "ARC_SERVE_SKIN family=qwen4 tmpl=<native> rp=<none> tp=<none>" "$D/bootA.txt" \
  || { echo "R370_SKIN: FAIL (the resolved skin is not the qwen4 checkpoint-native posture)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_P7 textonly=1" "$D/bootA.txt" \
  || { echo "R370_SKIN: FAIL (ARC_SERVE_P7 textonly=1 missing)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED" "$D/bootA.txt" \
  || { echo "R370_LAUNCH: FAIL (no launch echo -- serve script died pre-launch)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -qE "FATAL: ARC_TEMPLATE|FATAL: ARC_RPARSER|FATAL: ARC_TPARSER" "$D/bootA.txt" \
  && { echo "R370_SKIN: FAIL (a skin guard fired on the lawful posture)"; GATE_FAIL=$((GATE_FAIL+1)); }
if grep -q "ARC_SERVE_SKIN family=qwen4" "$D/bootA.txt"; then echo "R370_SKIN_OK"; else echo "R370_SKIN: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); fi
if grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven>" "$D/bootA.txt"; then
  echo "R370_QUANT_OK (the --quantization flag omitted -- checkpoint-native)"
else
  echo "R370_QUANT: FAIL (the launch line does not show quant=<config-driven>)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if grep -q "ARC_SERVE_P7 textonly=1 compile=none topk=fused plecache=15g" "$D/bootA.txt"; then
  echo "R370_PLECBOOT_OK (bootA: the whole-table PLE cache + the fused topk ride along -- topk=fused plecache=15g)"
else
  echo "R370_PLECBOOT: FAIL (the ARC_SERVE_P7 line does not show topk=fused plecache=15g)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if grep -q "ARC_SERVE_KNOBS dtype=<config-driven>" "$D/bootA.txt"; then
  echo "R370_DTYPE_OK (bootA: the qwen4 checkpoint-native dtype posture, --dtype omitted)"
else
  echo "R370_DTYPE: FAIL (the ARC_SERVE_KNOBS line does not show dtype=<config-driven>)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- cell A boot wait ----
if boot_wait "cellA_fp8"; then
  echo "R370_BOOT_OK (cell A health-200) $(date -u +%H:%M:%SZ)"
else
  echo "R370_BOOT: FAIL (cell A did not reach health) $(date -u +%H:%M:%SZ)"; GATE_FAIL=$((GATE_FAIL+1))
fi
free -g > "$D/ram_after_bootA.txt" 2>/dev/null || true

if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED"; then
  echo "R370_IDENTITY_OK ($SERVED)"
else
  echo "R370_IDENTITY: FAIL (no served name on /v1/models)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- cell A serve.log posture gates ----
CNONE=$(gcount "CompilationMode.NONE")
[ "${CNONE:-0}" -ge 1 ] \
  || { echo "R370_COMPILE: FAIL (no CompilationMode.NONE in serve.log)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${CNONE:-0}" -ge 1 ] && echo "R370_COMPILE_OK (serve.log: CompilationMode.NONE -- TRUE eager)"

DBF=$(gcount "dtype=torch.bfloat16")
[ "${DBF:-0}" -ge 1 ] \
  || { echo "R370_DTYPE: FAIL (no dtype=torch.bfloat16 in serve.log)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${DBF:-0}" -ge 1 ] && echo "R370_DTYPE_OK (serve.log: dtype=torch.bfloat16 -- the checkpoint-native engine dtype)"

# ---- THE RUNG'S OWN KV-DTYPE GATES (cell A, from the recorded lines) ----
KVE=$(gcount "kv_cache_dtype=fp8_e4m3")
[ "${KVE:-0}" -ge 1 ] \
  || { echo "R370_KVD_ECHO: FAIL (no kv_cache_dtype=fp8_e4m3 in serve.log -- the engine never resolved the champion dtype)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${KVE:-0}" -ge 1 ] && echo "R370_KVD_ECHO_OK (serve.log: kv_cache_dtype=fp8_e4m3 x$KVE -- the EngineCore config echo)"

KVS=$(gcount "Using fp8_e4m3 data type to store kv cache")
[ "${KVS:-0}" -ge 1 ] \
  || { echo "R370_KVD_STORE: FAIL (no cache.py fp8 store line -- the quantize-at-write path never fired)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${KVS:-0}" -ge 1 ] && echo "R370_KVD_STORE_OK (serve.log: the fp8 store line x$KVS)"

MSD=$(gcount "mamba_ssm_cache_dtype': 'float16'")
MSB=$(gcount "Setting attention block size to 1088")
if [ "${MSD:-0}" -ge 1 ] && [ "${MSB:-0}" -ge 1 ]; then
  echo "R370_MAMBA_DTYPE_OK (serve.log: mamba_ssm_cache_dtype float16 x$MSD + the align block-size lines x$MSB -- the GDN-side state axis recorded)"
else
  echo "R370_MAMBA_DTYPE: FAIL (mamba dtype echo='$MSD' block-size lines='$MSB')"; GATE_FAIL=$((GATE_FAIL+1))
fi

docker cp $CNAME:/root/serve_full.log "$D/serve.log" >/dev/null 2>&1 || \
  docker exec $CNAME cat /root/serve_full.log > "$D/serve.log" 2>/dev/null || true
echo "== cell A KV pool arithmetic (bank) ==" | tee "$D/kv_pool_cellA.txt"
kv_pool_capture "$D/serve.log" "$D/kv_pool_cellA.txt"
TOKA=$(kv_tokens "$D/serve.log")
echo "kv_tokens_cellA=${TOKA:-absent}" | tee -a "$D/markers.txt"
if [ -n "${TOKA:-}" ] && [ "$TOKA" -ge 500000 ]; then
  echo "R370_KV_POOL_OK (cell A: $TOKA tokens >= the 500,000 regression band under the r369 baseline 543,162)"
elif [ -n "${TOKA:-}" ]; then
  echo "R370_KV_POOL: FAIL (cell A: $TOKA tokens < 500,000 -- a capacity regression vs the r369 baseline 543,162)"; GATE_FAIL=$((GATE_FAIL+1))
else
  echo "R370_KV_POOL: FAIL (no XPU KV cache size line in cell A serve.log)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- the r369 tier record corroborates (the PLE posture rides along) ----
TLG=$(gcount "cache_pages=3932160")
TLB=$(gcount "cache_pages=2097152")
if [ "${TLG:-0}" -ge 1 ] && [ "${TLB:-0}" = "0" ]; then
  echo "R370_LAYERLOG_OK (serve.log: the 15 GiB tier x$TLG + zero 8 GB defaults -- the r369 engine-side proof rides along)"
else
  echo "R370_LAYERLOG: FAIL (tier lines='$TLG' default lines='$TLB')"; GATE_FAIL=$((GATE_FAIL+1))
fi
docker exec $CNAME grep -m2 -n "PLE paged tier:" /root/serve_full.log > "$D/ple_tierlog_lines.txt" 2>/dev/null || true

# ---- cell A generations ----
text_battery "$D" "$SERVED"
cp "$D/probe.out" "$D/probe_cellA.out" 2>/dev/null || true
cp "$D/probe.sha256" "$D/probe_cellA.sha256" 2>/dev/null || true

# ---- the fused-selection gate (rides along) ----
FUSEDN=$(gcount "_qsa_topk_expand")
echo "R370_FUSED_KERNEL_LINES=${FUSEDN:-0} (expect >= 1 -- the r367 champion selection rides along)"
docker exec $CNAME grep -m6 -n "_qsa_topk_expand" /root/serve_full.log > "$D/fused_kernel_lines.txt" 2>/dev/null || true
if [ "${FUSEDN:-0}" -ge 1 ]; then
  echo "R370_TOPK_FUSED_OK (serve.log: ${FUSEDN} _qsa_topk_expand lines -- the fixed fused kernel stays live)"
else
  echo "R370_TOPK_FUSED: FAIL (zero _qsa_topk_expand lines -- the fused path never ran)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- banked wiring evidence (no gate -- boot-loud is the wiring gate) ----
echo "== cell A wiring + posture evidence greps (bank, no gate) ==" | tee -a "$D/wiring_evidence.txt"
grep -m3 -n "Qwen4MoeForConditionalGeneration" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "arch_string_absent" >> "$D/wiring_evidence.txt"
grep -m2 -n "language_model_only" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "language_model_only_line_absent" >> "$D/wiring_evidence.txt"
grep -m3 -n "dtype=torch" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "dtype_lines_absent" >> "$D/wiring_evidence.txt"
grep -m2 -n "Unknown vLLM environment variable detected: VLLM_PLE" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "ple_envwarn_absent" >> "$D/wiring_evidence.txt"
grep -c "_qsa_topk_expand" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "fused_count_absent" >> "$D/wiring_evidence.txt"
cat "$D/wiring_evidence.txt"

# ===================== CELL B: the bf16 comparison =====================
echo "R370_CELLB_BEGIN (ARC_KVDTYPE=auto -- the BF16 reference cell; the same image + posture, the ONE dtype axis changed)"
docker rm -f $CNAME >/dev/null 2>&1
docker stats --no-stream $CNAME > "$D/ctr_stats_cellA.txt" 2>/dev/null || true
free -g > "$D/ram_between_cells.txt" 2>/dev/null || true
env ARC_IMAGE=$IMG ARC_NAME=$CNAME \
    ARC_MODEL=$MODEL ARC_SERVED=$SERVED \
    ARC_TEXTONLY=1 ARC_SPEC=0 ARC_GRAPH=0 ARC_LMC=0 \
    ARC_PLE_NVME=$PLE_DIR \
    ARC_PLE_CACHE_GB=$CACHE_GB \
    ARC_QSA_FUSED=1 \
    ARC_KVDTYPE=auto \
    bash $R/serve_arc_b70.sh > "$D/bootB.txt" 2>&1
grep -q "ARC_SERVE_KNOBS dtype=<config-driven> kvdtype=auto" "$D/bootB.txt" \
  || { echo "R370_CELLB_KVD: FAIL (the KNOBS line does not show kvdtype=auto)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_KNOBS dtype=<config-driven> kvdtype=auto" "$D/bootB.txt" \
  && echo "R370_CELLB_KVD_BOOT_OK (bootB: kvdtype=auto -- the comparison dtype resolved at the serve layer)"
grep -q "ARC_SERVE_LAUNCHED" "$D/bootB.txt" \
  || { echo "R370_CELLB_LAUNCH: FAIL (no launch echo on the comparison cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_SKIN family=qwen4" "$D/bootB.txt" \
  || { echo "R370_CELLB_SKIN: FAIL (the comparison cell lost the qwen4 skin)"; GATE_FAIL=$((GATE_FAIL+1)); }

CELLB_OUTCOME="unset"
if boot_wait "cellB_bf16"; then
  echo "R370_CELLB_BOOT_OK (cell B health-200 -- the bf16 KV pool FITS max_model_len 262144) $(date -u +%H:%M:%SZ)"
  if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED"; then
    echo "R370_CELLB_IDENTITY_OK"
  else
    echo "R370_CELLB_IDENTITY: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
  fi
  docker cp $CNAME:/root/serve_full.log "$D/serveB.log" >/dev/null 2>&1 || \
    docker exec $CNAME cat /root/serve_full.log > "$D/serveB.log" 2>/dev/null || true
  KDE=$(grep -c "kv_cache_dtype=auto" "$D/serveB.log" 2>/dev/null || true)
  KDE=$(echo "${KDE:-0}" | head -1)
  KVS0=$(grep -c "Using fp8_e4m3 data type to store kv cache" "$D/serveB.log" 2>/dev/null || true)
  KVS0=$(echo "${KVS0:-0}" | head -1)
  if [ "$KDE" -ge 1 ] && [ "$KVS0" = "0" ]; then
    echo "R370_CELLB_KVD_OK (serveB: kv_cache_dtype=auto x$KDE + ZERO fp8 store lines -- the bf16 posture is the discriminator's clean side)"
    echo "R370_CELLB_KVD_ECHO_OK" | tee -a "$D/markers.txt"
  else
    echo "R370_CELLB_KVD: FAIL (echo='$KDE' fp8_store_lines='$KVS0' -- the comparison cell is not bf16-resolved)"; GATE_FAIL=$((GATE_FAIL+1))
  fi
  echo "== cell B KV pool arithmetic (bank -- the MEASUREMENT) ==" | tee "$D/kv_pool_cellB.txt"
  kv_pool_capture "$D/serveB.log" "$D/kv_pool_cellB.txt"
  TOKB=$(kv_tokens "$D/serveB.log")
  echo "kv_tokens_cellB=${TOKB:-absent}" | tee -a "$D/markers.txt"
  if [ -n "${TOKB:-}" ]; then
    echo "R370_CELLB_POOL_RECORDED (cell B: $TOKB bf16 tokens vs cell A $TOKA fp8 tokens -- the capacity ratio MEASURED)"
    CELLB_OUTCOME="FIT"
  else
    echo "R370_CELLB_POOL: FAIL (no XPU KV cache size line in cell B serve.log despite the boot)"; GATE_FAIL=$((GATE_FAIL+1))
    CELLB_OUTCOME="FIT"
  fi
  # the comparison battery: a booted bf16 cell MUST generate (a broken
  # comparison path is a leg failure, not a measurement)
  text_battery "$D" "$SERVED"
  cp "$D/probe.out" "$D/probe_cellB.out" 2>/dev/null || true
  cp "$D/probe.sha256" "$D/probe_cellB.sha256" 2>/dev/null || true
  PNB=$(grep -c PROMPT_OK "$D/probe_cellB.out" 2>/dev/null || true)
  if [ "${PNB:-0}" = "3" ]; then
    echo "R370_CELLB_TEXT_OK (3x PROMPT_OK on the bf16 cell)"
  else
    echo "R370_CELLB_TEXT: FAIL (PROMPT_OK count='$PNB' on the booted bf16 cell -- the comparison path cannot generate)"; GATE_FAIL=$((GATE_FAIL+1))
  fi
else
  # the refusal path: the bf16 pool cannot hold max_model_len 262144 --
  # a MEASURED outcome, banked, never a gate failure
  docker cp $CNAME:/root/serve_full.log "$D/serveB.log" >/dev/null 2>&1 || true
  [ -s "$D/serveB.log" ] || docker logs $CNAME > "$D/serveB.log" 2>&1 || true
  echo "== cell B refusal evidence (bank) ==" | tee "$D/cellB_refusal.txt"
  grep -m4 -n -iE "max seq len|larger than the maximum number of tokens|KV cache" "$D/serveB.log" \
    >> "$D/cellB_refusal.txt" 2>/dev/null || echo "refusal_line_greps_empty" >> "$D/cellB_refusal.txt"
  tail -30 "$D/serveB.log" >> "$D/cellB_refusal.txt" 2>/dev/null || true
  cat "$D/cellB_refusal.txt"
  if grep -qiE "max seq len" "$D/cellB_refusal.txt" 2>/dev/null; then
    echo "R370_CELLB_REFUSED_CAPACITY (the bf16 KV pool cannot hold max_model_len 262144 at gpu_memory_utilization 0.8 -- the fp8 posture's capacity NECESSITY measured; the engine's refusal is banked in cellB_refusal.txt)"
    echo "cellB_refused_capacity=1" | tee -a "$D/markers.txt"
    CELLB_OUTCOME="REFUSED_CAPACITY"
  else
    echo "R370_CELLB_BOOT: FAIL (cell B died WITHOUT the capacity refusal -- a non-capacity bf16 boot failure: the comparison path is broken; read $D/cellB_refusal.txt)"; GATE_FAIL=$((GATE_FAIL+1))
    CELLB_OUTCOME="BOOT_FAIL"
  fi
fi

# ---- the A/B comparison record (identity is a RECORD, never a gate:
# cross-dtype temp-0 identity is not a claim -- the r369 law) ----
if [ "$CELLB_OUTCOME" = "FIT" ] && [ -s "$D/probe_cellB.out" ]; then
  {
    echo "== kvdtype A/B temp-0 comparison (fp8_e4m3 vs bf16), 3 prompts =="
    diff <(grep "^PROMPT_FULL" "$D/probe_cellA.out") <(grep "^PROMPT_FULL" "$D/probe_cellB.out") \
      && echo "COMPARE: BYTE-IDENTICAL generations on all 3 prompts (fp8 KV is temp-0 indistinguishable from bf16 on this battery)" \
      || echo "COMPARE: DIVERGED (see the diff above -- the per-prompt fp8-vs-bf16 divergence record)"
    echo "kv_tokens cellA(fp8)=${TOKA:-absent} cellB(bf16)=${TOKB:-absent}"
  } > "$D/kvdtype_compare.txt" 2>&1
  cat "$D/kvdtype_compare.txt"
fi

docker rm -f $CNAME >/dev/null 2>&1
free -g > "$D/ram_after.txt" 2>/dev/null || true
docker stats --no-stream $CNAME > "$D/ctr_stats_after.txt" 2>/dev/null || true

TB=$(grep -c "Traceback (most recent call last)" "$D/serve.log" 2>/dev/null || true)
TB=$(echo "${TB:-0}" | head -1)
[ "$TB" = "0" ] || { echo "R370_TRACEBACK: FAIL ($TB in cell A serve.log)"; GATE_FAIL=$((GATE_FAIL+1)); }
TBB=$(grep -c "Traceback (most recent call last)" "$D/serveB.log" 2>/dev/null || true)
TBB=$(echo "${TBB:-0}" | head -1)
[ "$CELLB_OUTCOME" = "REFUSED_CAPACITY" ] || [ "$TBB" = "0" ] \
  || { echo "R370_CELLB_TRACEBACK: FAIL ($TBB in cell B serveB.log)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- the RAM-budget gate ----
dmesg 2>/dev/null | awk -v t0="$KM" \
  '{ s = $1; gsub(/[][]/, "", s); if ((s + 0) >= (t0 + 0)) print }' \
  | grep -iE "out of memory|oom-kill|oom_reaper|killed process" \
  > "$D/oom_scan.txt" || true
OOMN=$(wc -l < "$D/oom_scan.txt")
echo "oom_lines=$OOMN" >> "$D/markers.txt" 2>/dev/null || true
echo "RAM: oom_lines=$OOMN"
if [ "$OOMN" = "0" ]; then
  echo "R370_RAM_OK (zero oom/kill lines at/after the leg mark)"
else
  echo "R370_RAM: FAIL ($OOMN oom/kill lines at/after the leg mark -- read $D/oom_scan.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- kernel health ----
if khealth "$D" "$KM" "kvdtype_ab"; then
  echo "R370_KHEALTH_OK"
else
  echo "R370_KHEALTH: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- verdict (the EXIT trap restores W14 -- r262 blocks until healthy) ----
if [ "$GATE_FAIL" = "0" ]; then
  echo "R370_KVDTYPE_VERDICT GREEN GATE_FAIL=0 CELL_A=fp8_tokens_${TOKA:-NA} CELL_B=${CELLB_OUTCOME:-NA}$( [ -n "${TOKB:-}" ] && echo _bf16_tokens_${TOKB} ) $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R370_NEXT: the close-out (pull, redaction pass, bank + the P7.6 dtype-decision record, freeze chain, PR) -- then P7.6b the online-quant lane"
else
  echo "R370_KVDTYPE_VERDICT RED GATE_FAIL=$GATE_FAIL CELL_A=fp8_tokens_${TOKA:-NA} CELL_B=${CELLB_OUTCOME:-NA} $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R370_NEXT: read $D/serve.log + $D/serveB.log + $D/bootA.txt + $D/bootB.txt, fix boot-loud, re-leg"
fi
