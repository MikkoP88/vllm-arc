#!/bin/bash
# r372_idxdtype_ab.sh -- the P7.6 IDX-DTYPE A/B leg of Qwen4-35B-A3B on
# the p74e candidate image (vllm-arc:v0.30.0-b70-p74e, the r372 build
# on the 319252535c2f6f4a91eff7007c81ae550ed03528 content commit = p74d + the 1-file
# indexer_qsa.py overlay) and the CHANGED r372 serve build
# (SERVE_MD5 e344f6fa95a20a626416155eab87a0bf -- the set-gated ARC_INDEXER_KV_DTYPE
# knob; the posture renders on the ARC_SERVE_P7 idxdtype= field).
#
# r372a (2026-12-06, the probe-harness fix -- the r371 two-run law): the
# first leg run banked its cells GREEN over every engine gate but counted
# the cell-A record gate RED on this script's own defect -- the gate
# pattern expected the MENU STRING (compressed=fp8_e4m3) while the engine
# record truthfully renders the RESOLVED torch dtype
# (compressed=float8_e4m3fn, str(dtype) minus the torch. prefix) -- so the
# pattern matched nothing and both counters read 0. The engine and the
# image were correct (serve.log held the fp8 record x2 worker ranks); the
# gate arithmetic was the only defect. Fixed in place (both fp8 patterns
# carry the resolved-dtype byte form) and re-proven over the SAME BANKED
# boot logs -- the boots were never re-run: the recorded values are the
# proof, and the banked first-run RED + the corrected re-proof are both
# kept (never hidden).
#
# WHAT THIS LEG PROVES (plan P7.6, the r371 form probe's edit leg): the
# recipe's model-native indexer_kv_dtype semantic, carried as our
# family-neutral knob, lands END-TO-END: the env-derived compressed
# cache boots, serves, and selects on real weights over real pages
# (the r371 probe proved the kernels on synthetic cells -- the probe
# is engine-SHAPE-blind; the e2e boot-and-face is the arbiter). The
# r369/r370 champion posture rides UNCHANGED (text-only, TRUE eager,
# checkpoint-native quant/dtype, kv_cache_dtype=fp8_e4m3, the fused
# topk, the 15 GiB whole-table PLE tier).
#   CELL A (the rung's cell, ARC_INDEXER_KV_DTYPE=fp8): the fp8
#     compressed indexer cache posture. THE RUNG'S OWN GATES, from the
#     RECORDED engine lines (the end-to-end telemetry law):
#       - the construction-time record "QSA indexer cache:
#         raw_key=bfloat16 compressed=float8_e4m3fn source=fp8" >= 1
#         (the RESOLVED torch dtype renders, str() minus the torch.
#         prefix -- the r372a byte-form fix; expected 2, one per worker
#         rank; the full lines BANKED),
#       - the discriminator: ZERO "source=auto" records (the knob
#         reached EVERY worker construction or none of the posture
#         holds) + ZERO compressed=bfloat16 lines,
#       - the serve process environ carries VLLM_QSA_INDEXER_KV_DTYPE
#         (the front-end half) + the envs.py env-checker warning,
#       - the pool arithmetic: XPU KV cache size >= 500,000 tokens
#         (the one-sided regression band under the r370 baseline
#         543,162; the fp8 compressed cache frees ~1-2% of the
#         per-token side-cache bytes -- the delta is RECORDED, never
#         promised),
#       - every r369/r370 posture gate rides (skin/quant/compile/
#         dtype/topk/plecache/tierlog/kv-echo/kv-store/mamba).
#   CELL B (the default-identity cell, ARC_INDEXER_KV_DTYPE unset):
#     the byte-identical donor default posture the edit must not
#     disturb. Gates: "idxdtype=default" on the P7 line + the record
#     "compressed=bfloat16 source=auto" >= 1 + ZERO source=fp8
#     records + the pool band >= 500,000 (expected ~= the 543,162
#     r370 baseline -- byte-stable pool = the identity evidence) + the
#     battery MUST generate (a broken default path is a leg failure).
#     The A-vs-B pool delta is the MEASURED compressed-cache
#     contribution; the cross-cell temp-0 generation diff is the
#     RECORD (identity never a gate -- the r369 cross-image law).
#
# Gates (GATE_FAIL is a count; LEG_VERDICT GREEN = zero):
#   R372_MANIFEST_OK     p74e_fork_sha=<PIN> + built_by=r372 + the p74d
#                        parent pin 0bb0040a + the installed kernel/
#                        layerlog/idxdtype FORM checks
#   R372_SERVESCRIPT_OK  the rig's serve_arc_b70.sh = the r372 build
#                        SERVE_MD5 (the CHANGED vehicle)
#   R372_PLE_STORE_OK    the staged int6 store at exact sizes
#   R372_IDXD_BOOT_OK    bootA shows idxdtype=fp8 on the ARC_SERVE_P7
#                        line (cell A resolved)
#   R372_IDXD_RECORD_OK  serve.log: the fp8 record (the resolved-dtype
#                        byte form compressed=float8_e4m3fn) >= 1 AND
#                        source=auto == 0 (THE RUNG'S OWN GATE)
#   R372_IDXD_ENV_OK     the serve PROCESS environ carries
#                        VLLM_QSA_INDEXER_KV_DTYPE=fp8 + the envs.py
#                        warning (the front-end half)
#   R372_KV_POOL_OK      cell A: XPU KV cache size >= 500,000 tokens
#   R372_KVD_ECHO/STORE  kv_cache_dtype=fp8_e4m3 + the fp8 store line
#                        (the r370 champion KV posture rides)
#   R372_MAMBA_DTYPE_OK  mamba_ssm_cache_dtype float16 + the align
#                        block-size lines
#   R372_LAYERLOG_OK      the r369 15 GiB tier record + zero 8 GB
#   R372_TOPK_FUSED_OK   topk=fused + the fused-kernel name count >= 1
#   R372_PLECBOOT_OK     plecache=15g on the P7 line
#   R372_SKIN/QUANT/     family=qwen4 tmpl=<native> + quant/dtype
#   COMPILE/DTYPE_OK      config-driven + compile=none
#   R372_BOOT_OK         health-200 + EngineCore alive
#   R372_IDENTITY_OK     /v1/models carries the served name
#   R372_TEXT_OK         3x PROMPT_OK + LP_NAN 0 + LP_N>=1 + P1 Paris
#   R372_CELLB_*         bootB idxdtype=default + the auto record >= 1
#                        + zero fp8 records + the pool band + the
#                        battery
#   R372_RAM_OK/KHEALTH  zero oom/kill + zero kernel-fault dmesg lines
#   R372_W14_RESTORE_OK  the trap restore reached HEALTH_OK/GEN_OK or
#                        ALREADY_HEALTHY
# Banked evidence (no gate, the record): the idx records for BOTH cells
# + counts, the KV pool lines for BOTH cells (Available KV cache
# memory / XPU KV cache size / Maximum concurrency), the A-vs-B pool
# delta line, idxdtype_compare.txt (the per-prompt temp-0 diff), the
# process-environ captures, the fused-kernel telemetry, the RAM trio +
# docker stats, the full serve logs docker-cp'd to the bank dir.
#
# W14 discipline: docker stop radiance-test before the leg (it owns
# host port 8000 -- the W14-owns-port-8000 law: gate health on
# /v1/models IDENTITY, never /health alone); the EXIT trap restores W14
# via the CLEAN recipe (r262_w14_restore.sh). Foreign containers
# (radiance-test, vxk-arc3-builder, litellm-proxy) are never killed.
#
# Launch (ship + build + launch in SEPARATE ssh calls, md5-verified
# ship -- tools/ar/r372_ship_p74e.sh ships this runner + the build
# runner + the CHANGED serve build; then run the build runner first):
#   ssh rig: md5sum /root/build/r372_idxdtype_ab.sh   # verify
#   ssh rig: md5sum /root/build/serve_arc_b70.sh       # SERVE_MD5
#   ssh rig: mkdir -p /root/build/p76_r372_idxdtype
#   ssh rig: nohup setsid bash /root/build/r372_idxdtype_ab.sh \
#     > /root/build/p76_r372_idxdtype/leg.log 2>&1 &
set -uo pipefail
R=/root/build
IMG=vllm-arc:v0.30.0-b70-p74e
CNAME=arc-p74e
MODEL=/models/qwen4-35b-a3b-fp8
SERVED=qwen4-35b-a3b-fp8
D=$R/p76_r372_idxdtype
GATE_FAIL=0
SERVE_MD5=e344f6fa95a20a626416155eab87a0bf   # the r372 build (CHANGED -- the knob + the field)
PIN=319252535c2f6f4a91eff7007c81ae550ed03528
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

idx_record_capture() {  # $1 = leg dir $2 = out file -- the full
  # construction-time records, BANKED with counts (the recorded-value
  # discipline: the verdict comes from the printed bytes, never from
  # an inferred environ)
  docker exec $CNAME grep -n "QSA indexer cache:" /root/serve_full.log \
    > "$2" 2>/dev/null || true
  cat "$2"
}

# ---- preflight ----
echo "R372_IDXDTYPE_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG model=$MODEL served=$SERVED bank=$D cells=A:fp8(ARC_INDEXER_KV_DTYPE=fp8),B:default(unset)"
KM=$(kmark); echo "kernel_mark=$KM"
free -g > "$D/ram_before.txt" 2>/dev/null || true

docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74e_fork_sha=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74e_fork_sha=$PIN" \
  || { echo "R372_MANIFEST_STALE (no p74e_fork_sha=$PIN -- the r372 content commit)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74e_built_by=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74e_built_by=r372" \
  || { echo "R372_NOT_THE_R372_BUILD"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74e_parent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74e_parent=p74d_fork_sha=0bb0040a" \
  || { echo "R372_PARENT_PIN_MISMATCH (need the p74d parent pin 0bb0040a)"; exit 1; }
# the in-image kernel-form preflight (the r367 build assert already
# proved it; the leg re-proves cheaply on the INSTALLED bytes -- the
# same byte-form keys the r366 oracle FORM gate checks)
FORMN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^        if (block >= 0) | (k < complete_blocks):$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/ops/qsa.py' 2>/dev/null)
FORMN=$(echo "${FORMN:-QSA_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$FORMN" = "1" ] \
  || { echo "R372_KERNEL_FORM_STALE (three-region guard count='$FORMN' != 1 -- the installed kernel is not the r366 fix; byte-form keys are indentation-anchored, the r363b law)"; exit 1; }
TLOGN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^        logger.info($" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/offload/ple_nvme.py' 2>/dev/null)
TLOGN=$(echo "${TLOGN:-PLEF_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$TLOGN" = "1" ] \
  || { echo "R372_LAYERLOG_FORM_STALE (installed ple_nvme.py logger.info count='$TLOGN' != 1 -- the image is not the r369 layer-voice build; byte-form keys are indentation-anchored, the r363b law)"; exit 1; }
# the in-image idx-dtype FORM preflight (the r372 build assert already
# proved it; the leg re-proves on the INSTALLED bytes -- the rung's
# own record form)
IDXN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^                \"QSA indexer cache: raw_key=bfloat16 compressed=%s source=%s\",$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/indexer_qsa.py' 2>/dev/null)
IDXN=$(echo "${IDXN:-IDX_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$IDXN" = "1" ] \
  || { echo "R372_IDXDTYPE_FORM_STALE (installed indexer_qsa.py record-message count='$IDXN' != 1 -- the image is not the r372 idx-dtype build; byte-form keys are indentation-anchored, the r363b law)"; exit 1; }
echo "R372_MANIFEST_OK (p74e @ $PIN, r372 build, p74d parent, the r366 kernel fix + the r369 tier record + the r372 idx-dtype record installed)"

RM=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1)
[ "${RM:-x}" = "$SERVE_MD5" ] \
  || { echo "R372_SERVESCRIPT_REFUSED (rig=$RM want=$SERVE_MD5 -- the CHANGED r372 build)"; exit 1; }
echo "R372_SERVESCRIPT_OK ($SERVE_MD5, the r372 build -- the set-gated knob + the idxdtype= field)"

# ---- the staged PLE store (the paged posture): refuse a missing or
# wrong-sized store BEFORE anything boots ----
PT=$(stat -c %s "$PLE_DIR/ple_ngram.int6" 2>/dev/null || echo -n)
[ "$PT" = "15360344064" ] \
  || { echo "R372_PLE_STORE_REFUSED (int6 size '${PT:-absent}' != 15360344064 -- run the r358b staging first)"; exit 1; }
PS=$(stat -c %s "$PLE_DIR/ple_ngram.scales.f16" 2>/dev/null || echo -n)
[ "$PS" = "1280028672" ] \
  || { echo "R372_PLE_STORE_REFUSED (scales size '${PS:-absent}' != 1280028672)"; exit 1; }
echo "R372_PLE_STORE_OK ($PLE_DIR: int6 $PT B + scales $PS B; the ${CACHE_GB} GiB whole-table tier rides along)"

if docker ps --format '{{.Names}}' | grep -q '^arc-'; then
  echo "R372_REFUSED (an arc leg is already live -- never a second leg)"; exit 1
fi

# ---- W14 stop (owns host port 8000; stopped, never killed) ----
docker stop radiance-test
echo "R372_W14_STOPPED $(date -u +%H:%M:%SZ)"

# ===================== CELL A: the fp8 indexer posture =====================
# The r369/r370 champion posture UNCHANGED + the ONE new axis: the
# compressed QSA indexer cache resolves fp8 (the rung's own cell).
env ARC_IMAGE=$IMG ARC_NAME=$CNAME \
    ARC_MODEL=$MODEL ARC_SERVED=$SERVED \
    ARC_TEXTONLY=1 ARC_SPEC=0 ARC_GRAPH=0 ARC_LMC=0 \
    ARC_PLE_NVME=$PLE_DIR \
    ARC_PLE_CACHE_GB=$CACHE_GB \
    ARC_QSA_FUSED=1 \
    ARC_INDEXER_KV_DTYPE=fp8 \
    bash $R/serve_arc_b70.sh > "$D/bootA.txt" 2>&1
grep -q "ARC_SERVE_P7 textonly=1 compile=none topk=fused plecache=15g idxdtype=fp8" "$D/bootA.txt" \
  || { echo "R372_IDXD_BOOT: FAIL (the P7 line does not show idxdtype=fp8 -- the knob did not resolve)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_P7 textonly=1 compile=none topk=fused plecache=15g idxdtype=fp8" "$D/bootA.txt" \
  && echo "R372_IDXD_BOOT_OK (bootA: idxdtype=fp8 -- the fp8 indexer posture resolved at the serve layer)"
grep -q "ARC_SERVE_KNOBS dtype=<config-driven> kvdtype=fp8_e4m3" "$D/bootA.txt" \
  || { echo "R372_KVD_BOOT: FAIL (the KNOBS line does not show kvdtype=fp8_e4m3 -- the champion main-KV posture lost)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_SKIN family=qwen4 tmpl=<native> rp=<none> tp=<none>" "$D/bootA.txt" \
  || { echo "R372_SKIN: FAIL (the resolved skin is not the qwen4 checkpoint-native posture)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_P7 textonly=1" "$D/bootA.txt" \
  || { echo "R372_SKIN: FAIL (ARC_SERVE_P7 textonly=1 missing)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED" "$D/bootA.txt" \
  || { echo "R372_LAUNCH: FAIL (no launch echo -- serve script died pre-launch)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -qE "FATAL: ARC_TEMPLATE|FATAL: ARC_RPARSER|FATAL: ARC_TPARSER" "$D/bootA.txt" \
  && { echo "R372_SKIN: FAIL (a skin guard fired on the lawful posture)"; GATE_FAIL=$((GATE_FAIL+1)); }
if grep -q "ARC_SERVE_SKIN family=qwen4" "$D/bootA.txt"; then echo "R372_SKIN_OK"; else echo "R372_SKIN: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); fi
if grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven>" "$D/bootA.txt"; then
  echo "R372_QUANT_OK (the --quantization flag omitted -- checkpoint-native)"
else
  echo "R372_QUANT: FAIL (the launch line does not show quant=<config-driven>)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if grep -q "ARC_SERVE_KNOBS dtype=<config-driven>" "$D/bootA.txt"; then
  echo "R372_DTYPE_OK (bootA: the qwen4 checkpoint-native dtype posture, --dtype omitted)"
else
  echo "R372_DTYPE: FAIL (the ARC_SERVE_KNOBS line does not show dtype=<config-driven>)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- cell A boot wait ----
if boot_wait "cellA_fp8idx"; then
  echo "R372_BOOT_OK (cell A health-200) $(date -u +%H:%M:%SZ)"
else
  echo "R372_BOOT: FAIL (cell A did not reach health) $(date -u +%H:%M:%SZ)"; GATE_FAIL=$((GATE_FAIL+1))
fi
free -g > "$D/ram_after_bootA.txt" 2>/dev/null || true

if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED"; then
  echo "R372_IDENTITY_OK ($SERVED)"
else
  echo "R372_IDENTITY: FAIL (no served name on /v1/models)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- cell A serve.log posture gates (the champion axes ride) ----
CNONE=$(gcount "CompilationMode.NONE")
[ "${CNONE:-0}" -ge 1 ] \
  || { echo "R372_COMPILE: FAIL (no CompilationMode.NONE in serve.log)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${CNONE:-0}" -ge 1 ] && echo "R372_COMPILE_OK (serve.log: CompilationMode.NONE -- TRUE eager)"

DBF=$(gcount "dtype=torch.bfloat16")
[ "${DBF:-0}" -ge 1 ] \
  || { echo "R372_DTYPE: FAIL (no dtype=torch.bfloat16 in serve.log)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${DBF:-0}" -ge 1 ] && echo "R372_DTYPE_OK (serve.log: dtype=torch.bfloat16 -- the checkpoint-native engine dtype)"

KVE=$(gcount "kv_cache_dtype=fp8_e4m3")
[ "${KVE:-0}" -ge 1 ] \
  || { echo "R372_KVD_ECHO: FAIL (no kv_cache_dtype=fp8_e4m3 in serve.log -- the r370 champion main-KV posture lost)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${KVE:-0}" -ge 1 ] && echo "R372_KVD_ECHO_OK (serve.log: kv_cache_dtype=fp8_e4m3 x$KVE)"

KVS=$(gcount "Using fp8_e4m3 data type to store kv cache")
[ "${KVS:-0}" -ge 1 ] \
  || { echo "R372_KVD_STORE: FAIL (no cache.py fp8 store line -- the main-KV quantize-at-write path never fired)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${KVS:-0}" -ge 1 ] && echo "R372_KVD_STORE_OK (serve.log: the main-KV fp8 store line x$KVS)"

MSD=$(gcount "mamba_ssm_cache_dtype': 'float16'")
MSB=$(gcount "Setting attention block size to 1088")
if [ "${MSD:-0}" -ge 1 ] && [ "${MSB:-0}" -ge 1 ]; then
  echo "R372_MAMBA_DTYPE_OK (serve.log: mamba_ssm_cache_dtype float16 x$MSD + the align block-size lines x$MSB)"
else
  echo "R372_MAMBA_DTYPE: FAIL (mamba dtype echo='$MSD' block-size lines='$MSB')"; GATE_FAIL=$((GATE_FAIL+1))
fi

TLG=$(gcount "cache_pages=3932160")
TLB=$(gcount "cache_pages=2097152")
if [ "${TLG:-0}" -ge 1 ] && [ "${TLB:-0}" = "0" ]; then
  echo "R372_LAYERLOG_OK (serve.log: the 15 GiB tier x$TLG + zero 8 GB defaults -- the r369 engine-side proof rides along)"
else
  echo "R372_LAYERLOG: FAIL (tier lines='$TLG' default lines='$TLB')"; GATE_FAIL=$((GATE_FAIL+1))
fi
docker exec $CNAME grep -m2 -n "PLE paged tier:" /root/serve_full.log > "$D/ple_tierlog_lines.txt" 2>/dev/null || true

# ---- THE RUNG'S OWN GATE (cell A, from the RECORDED record): the
# construction-time idx records must show the fp8 resolve in EVERY
# worker process, and NO construction may have resolved the default.
# One record per worker rank (TP2 -> 2); the gate holds at >= 1 and
# BANKS the full lines + counts (the recorded-value discipline) ----
IDXA=$(gcount "QSA indexer cache: raw_key=bfloat16 compressed=float8_e4m3fn source=fp8")
IDXAD=$(gcount "QSA indexer cache: raw_key=bfloat16 compressed=bfloat16 source=auto")
idx_record_capture "$D" "$D/idx_records_cellA.txt"
echo "idx_records_cellA: fp8_lines=$IDXA auto_lines=$IDXAD" | tee -a "$D/markers.txt"
if [ "${IDXA:-0}" -ge 1 ] && [ "${IDXAD:-0}" = "0" ]; then
  echo "R372_IDXD_RECORD_OK (the RECORDED dtype: $IDXA construction(s) resolved compressed=float8_e4m3fn source=fp8, zero resolved the bf16 default -- the engine-side proof of the fp8 indexer posture, from the layer's own voice)"
else
  echo "R372_IDXD_RECORD: FAIL (fp8 records='$IDXA' default records='$IDXAD' -- the recorded dtype does not prove the fp8 posture at the engine; read $D/idx_records_cellA.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- the serve process environ carries the knob (the front-end half;
# the engine-side half is the record above) ----
docker exec $CNAME bash -c 'for p in $( (pgrep -f "vllm serve"; pgrep -f EngineCore) | sort -un ); do c=$(cat /proc/$p/comm 2>/dev/null); [ "$c" = bash ] && continue; echo "== pid $p comm=$c"; tr "\0" "\n" < /proc/$p/environ | grep -E "^(VLLM_QSA_INDEXER_KV_DTYPE|VLLM_PLE_CACHE_GB|IEXP_QSA_FUSED_TOPK)="; done' \
  > "$D/process_idx_env.txt" 2>&1 || true
cat "$D/process_idx_env.txt"
if grep -q "^VLLM_QSA_INDEXER_KV_DTYPE=fp8$" "$D/process_idx_env.txt"; then
  echo "R372_IDXD_ENV_OK (the serve PROCESS environ carries VLLM_QSA_INDEXER_KV_DTYPE=fp8 -- the front-end half; the engine-side half is the recorded idx record)"
else
  echo "R372_IDXD_ENV: FAIL (the serve process environ lacks the idx-dtype env -- the knob never reached the process; read $D/process_idx_env.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
IDXW=$(gcount "Unknown vLLM environment variable detected: VLLM_QSA_INDEXER_KV_DTYPE")
[ "${IDXW:-0}" -ge 1 ] \
  || { echo "R372_IDXD_ENVWARN: FAIL (no envs.py VLLM_QSA_INDEXER_KV_DTYPE warning in serve.log -- the serve process never saw the knob env)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${IDXW:-0}" -ge 1 ] && echo "R372_IDXD_ENVWARN_OK (serve.log envs.py warning x$IDXW)"

docker cp $CNAME:/root/serve_full.log "$D/serve.log" >/dev/null 2>&1 || \
  docker exec $CNAME cat /root/serve_full.log > "$D/serve.log" 2>/dev/null || true
echo "== cell A KV pool arithmetic (bank) ==" | tee "$D/kv_pool_cellA.txt"
kv_pool_capture "$D/serve.log" "$D/kv_pool_cellA.txt"
TOKA=$(kv_tokens "$D/serve.log")
echo "kv_tokens_cellA=${TOKA:-absent}" | tee -a "$D/markers.txt"
if [ -n "${TOKA:-}" ] && [ "$TOKA" -ge 500000 ]; then
  echo "R372_KV_POOL_OK (cell A: $TOKA tokens >= the 500,000 regression band under the r370 baseline 543,162; the fp8-vs-default pool delta is the MEASURED record)"
elif [ -n "${TOKA:-}" ]; then
  echo "R372_KV_POOL: FAIL (cell A: $TOKA tokens < 500,000 -- a capacity regression vs the r370 baseline 543,162)"; GATE_FAIL=$((GATE_FAIL+1))
else
  echo "R372_KV_POOL: FAIL (no XPU KV cache size line in cell A serve.log)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- cell A generations (the e2e arbiter: the r371 probe proved the
# kernels on synthetic cells; THIS is the real-weights face) ----
text_battery "$D" "$SERVED"
cp "$D/probe.out" "$D/probe_cellA.out" 2>/dev/null || true
cp "$D/probe.sha256" "$D/probe_cellA.sha256" 2>/dev/null || true

# ---- the fused-selection gate (rides along) ----
FUSEDN=$(gcount "_qsa_topk_expand")
echo "R372_FUSED_KERNEL_LINES=${FUSEDN:-0} (expect >= 1 -- the r367 champion selection rides along)"
docker exec $CNAME grep -m6 -n "_qsa_topk_expand" /root/serve_full.log > "$D/fused_kernel_lines.txt" 2>/dev/null || true
cat "$D/fused_kernel_lines.txt"
if [ "${FUSEDN:-0}" -ge 1 ]; then
  echo "R372_TOPK_FUSED_OK (serve.log: ${FUSEDN} _qsa_topk_expand lines -- the fixed fused kernel stays live over the fp8 indexer storage)"
else
  echo "R372_TOPK_FUSED: FAIL (zero _qsa_topk_expand lines -- the fused path never ran)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- banked wiring evidence (no gate -- boot-loud is the wiring gate) ----
echo "== cell A wiring + posture evidence greps (bank, no gate) ==" | tee -a "$D/wiring_evidence.txt"
grep -m3 -n "Qwen4MoeForConditionalGeneration" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "arch_string_absent" >> "$D/wiring_evidence.txt"
grep -m2 -n "language_model_only" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "language_model_only_line_absent" >> "$D/wiring_evidence.txt"
grep -m3 -n "dtype=torch" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "dtype_lines_absent" >> "$D/wiring_evidence.txt"
grep -m2 -n "Unknown vLLM environment variable detected: VLLM_QSA" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "idx_envwarn_absent" >> "$D/wiring_evidence.txt"
grep -c "_qsa_topk_expand" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "fused_count_absent" >> "$D/wiring_evidence.txt"
grep -n "QSA indexer cache:" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "idx_records_absent" >> "$D/wiring_evidence.txt"
cat "$D/wiring_evidence.txt"

# ===================== CELL B: the default-identity cell =====================
echo "R372_CELLB_BEGIN (ARC_INDEXER_KV_DTYPE unset -- the default-identity cell; the same image + posture, the ONE axis changed)"
docker rm -f $CNAME >/dev/null 2>&1
docker stats --no-stream $CNAME > "$D/ctr_stats_cellA.txt" 2>/dev/null || true
free -g > "$D/ram_between_cells.txt" 2>/dev/null || true
env ARC_IMAGE=$IMG ARC_NAME=$CNAME \
    ARC_MODEL=$MODEL ARC_SERVED=$SERVED \
    ARC_TEXTONLY=1 ARC_SPEC=0 ARC_GRAPH=0 ARC_LMC=0 \
    ARC_PLE_NVME=$PLE_DIR \
    ARC_PLE_CACHE_GB=$CACHE_GB \
    ARC_QSA_FUSED=1 \
    bash $R/serve_arc_b70.sh > "$D/bootB.txt" 2>&1
grep -q "ARC_SERVE_P7 textonly=1 compile=none topk=fused plecache=15g idxdtype=default" "$D/bootB.txt" \
  || { echo "R372_CELLB_IDXD: FAIL (the P7 line does not show idxdtype=default)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_P7 textonly=1 compile=none topk=fused plecache=15g idxdtype=default" "$D/bootB.txt" \
  && echo "R372_CELLB_IDXD_BOOT_OK (bootB: idxdtype=default -- the unset knob resolved to the default posture)"
grep -q "ARC_SERVE_LAUNCHED" "$D/bootB.txt" \
  || { echo "R372_CELLB_LAUNCH: FAIL (no launch echo on the default cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_SKIN family=qwen4" "$D/bootB.txt" \
  || { echo "R372_CELLB_SKIN: FAIL (the default cell lost the qwen4 skin)"; GATE_FAIL=$((GATE_FAIL+1)); }

if boot_wait "cellB_default"; then
  echo "R372_CELLB_BOOT_OK (cell B health-200 -- the default posture boots undisturbed) $(date -u +%H:%M:%SZ)"
else
  echo "R372_CELLB_BOOT: FAIL (cell B did not reach health -- the default path is broken by the edit) $(date -u +%H:%M:%SZ)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED"; then
  echo "R372_CELLB_IDENTITY_OK"
else
  echo "R372_CELLB_IDENTITY: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi
docker cp $CNAME:/root/serve_full.log "$D/serveB.log" >/dev/null 2>&1 || \
  docker exec $CNAME cat /root/serve_full.log > "$D/serveB.log" 2>/dev/null || true

# the default-identity record gate: the auto resolve in EVERY worker,
# zero fp8 resolves
IDXB=$(grep -c "QSA indexer cache: raw_key=bfloat16 compressed=bfloat16 source=auto" "$D/serveB.log" 2>/dev/null || true)
IDXB=$(echo "${IDXB:-0}" | head -1)
IDXBF=$(grep -c "QSA indexer cache: raw_key=bfloat16 compressed=float8_e4m3fn source=fp8" "$D/serveB.log" 2>/dev/null || true)
IDXBF=$(echo "${IDXBF:-0}" | head -1)
grep -n "QSA indexer cache:" "$D/serveB.log" > "$D/idx_records_cellB.txt" 2>/dev/null || true
cat "$D/idx_records_cellB.txt"
echo "idx_records_cellB: auto_lines=$IDXB fp8_lines=$IDXBF" | tee -a "$D/markers.txt"
if [ "${IDXB:-0}" -ge 1 ] && [ "${IDXBF:-0}" = "0" ]; then
  echo "R372_CELLB_RECORD_OK (serveB: $IDXB default construction(s) resolved compressed=bfloat16 source=auto, zero fp8 -- the byte-identical donor default, proven at the engine)"
else
  echo "R372_CELLB_RECORD: FAIL (auto records='$IDXB' fp8 records='$IDXBF' -- the default posture is not what the record says)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# the process environ on cell B must NOT carry the idx env (the unset
# knob exports NO line -- the byte-identity half)
docker exec $CNAME bash -c 'for p in $( (pgrep -f "vllm serve"; pgrep -f EngineCore) | sort -un ); do c=$(cat /proc/$p/comm 2>/dev/null); [ "$c" = bash ] && continue; echo "== pid $p comm=$c"; tr "\0" "\n" < /proc/$p/environ | grep -E "^VLLM_QSA_INDEXER_KV_DTYPE="; done' \
  > "$D/process_idx_envB.txt" 2>&1 || true
# the census must have SEEN processes (>= 1 "== pid" header -- never a
# vacuous green on an empty capture) AND found no idx env line
PIDSEEN=$(grep -c "^== pid" "$D/process_idx_envB.txt" 2>/dev/null || true)
PIDSEEN=$(echo "${PIDSEEN:-0}" | head -1)
IDXLEAK=$(grep -c "^VLLM_QSA_INDEXER_KV_DTYPE=" "$D/process_idx_envB.txt" 2>/dev/null || true)
IDXLEAK=$(echo "${IDXLEAK:-0}" | head -1)
echo "cellB_environ_census: pids_seen=$PIDSEEN idx_env_lines=$IDXLEAK" | tee -a "$D/markers.txt"
if [ "$PIDSEEN" -ge 1 ] && [ "$IDXLEAK" = "0" ]; then
  echo "R372_CELLB_ENVLEAK_OK ($PIDSEEN serve/EngineCore processes carry NO VLLM_QSA_INDEXER_KV_DTYPE -- the unset knob exports no line, the byte-identity half)"
else
  echo "R372_CELLB_ENVLEAK: FAIL (census pids='$PIDSEEN' idx_env_lines='$IDXLEAK' -- the default cell's serve process carries the knob env, or the census is vacuous; read $D/process_idx_envB.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

echo "== cell B KV pool arithmetic (bank -- the identity evidence) ==" | tee "$D/kv_pool_cellB.txt"
kv_pool_capture "$D/serveB.log" "$D/kv_pool_cellB.txt"
TOKB=$(kv_tokens "$D/serveB.log")
echo "kv_tokens_cellB=${TOKB:-absent}" | tee -a "$D/markers.txt"
if [ -n "${TOKB:-}" ] && [ "$TOKB" -ge 500000 ]; then
  echo "R372_CELLB_POOL_OK (cell B: $TOKB tokens >= the 500,000 band; the r370 baseline was 543,162 -- the default-identity pool is the comparison base)"
elif [ -n "${TOKB:-}" ]; then
  echo "R372_CELLB_POOL: FAIL (cell B: $TOKB tokens < 500,000 -- the default posture LOST capacity vs the r370 baseline 543,162; the edit disturbed the default)"; GATE_FAIL=$((GATE_FAIL+1))
else
  echo "R372_CELLB_POOL: FAIL (no XPU KV cache size line in cell B serve.log)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# the default cell battery: MUST generate (the default path broken = a
# leg failure, not a measurement)
text_battery "$D" "$SERVED"
cp "$D/probe.out" "$D/probe_cellB.out" 2>/dev/null || true
cp "$D/probe.sha256" "$D/probe_cellB.sha256" 2>/dev/null || true
PNB=$(grep -c PROMPT_OK "$D/probe_cellB.out" 2>/dev/null || true)
if [ "${PNB:-0}" = "3" ]; then
  echo "R372_CELLB_TEXT_OK (3x PROMPT_OK on the default cell)"
else
  echo "R372_CELLB_TEXT: FAIL (PROMPT_OK count='$PNB' on the booted default cell -- the default path cannot generate)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- the A/B comparison record (identity is a RECORD, never a gate:
# cross-dtype temp-0 identity is not a claim -- the r369 law; the r371
# probe's bit-identical select predicts identity, the diff is the
# engine-side test) ----
if [ -s "$D/probe_cellB.out" ]; then
  {
    echo "== idx-dtype A/B temp-0 comparison (compressed fp8 vs default bf16), 3 prompts =="
    diff <(grep "^PROMPT_FULL" "$D/probe_cellA.out") <(grep "^PROMPT_FULL" "$D/probe_cellB.out") \
      && echo "COMPARE: BYTE-IDENTICAL generations on all 3 prompts (the fp8 indexer is temp-0 indistinguishable from bf16 on this battery -- the r371 bit-exact prediction held at the engine)" \
      || echo "COMPARE: DIVERGED (see the diff above -- the per-prompt fp8-vs-bf16 divergence record)"
    echo "kv_tokens cellA(fp8idx)=${TOKA:-absent} cellB(bf16idx)=${TOKB:-absent}"
    if [ -n "${TOKA:-}" ] && [ -n "${TOKB:-}" ]; then
      echo "idx_pool_delta=$((TOKA - TOKB)) tokens (cell A minus cell B -- the fp8 compressed cache's MEASURED capacity contribution; the r370 arithmetic bounded the compressed side cache at ~1-2% of the per-token pool)"
    fi
  } > "$D/idxdtype_compare.txt" 2>&1
  cat "$D/idxdtype_compare.txt"
fi
[ -n "${TOKA:-}" ] && [ -n "${TOKB:-}" ] \
  && echo "idx_pool_delta=$((TOKA - TOKB)) tokens (A=$TOKA fp8idx vs B=$TOKB bf16idx; the r370 baseline 543,162)" | tee -a "$D/markers.txt"

docker rm -f $CNAME >/dev/null 2>&1
free -g > "$D/ram_after.txt" 2>/dev/null || true

TB=$(grep -c "Traceback (most recent call last)" "$D/serve.log" 2>/dev/null || true)
TB=$(echo "${TB:-0}" | head -1)
[ "$TB" = "0" ] || { echo "R372_TRACEBACK: FAIL ($TB in cell A serve.log)"; GATE_FAIL=$((GATE_FAIL+1)); }
TBB=$(grep -c "Traceback (most recent call last)" "$D/serveB.log" 2>/dev/null || true)
TBB=$(echo "${TBB:-0}" | head -1)
[ "$TBB" = "0" ] || { echo "R372_CELLB_TRACEBACK: FAIL ($TBB in cell B serveB.log)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- the RAM-budget gate ----
dmesg 2>/dev/null | awk -v t0="$KM" \
  '{ s = $1; gsub(/[][]/, "", s); if ((s + 0) >= (t0 + 0)) print }' \
  | grep -iE "out of memory|oom-kill|oom_reaper|killed process" \
  > "$D/oom_scan.txt" || true
OOMN=$(wc -l < "$D/oom_scan.txt")
echo "oom_lines=$OOMN" >> "$D/markers.txt" 2>/dev/null || true
echo "RAM: oom_lines=$OOMN"
if [ "$OOMN" = "0" ]; then
  echo "R372_RAM_OK (zero oom/kill lines at/after the leg mark)"
else
  echo "R372_RAM: FAIL ($OOMN oom/kill lines at/after the leg mark -- read $D/oom_scan.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- kernel health ----
if khealth "$D" "$KM" "idxdtype_ab"; then
  echo "R372_KHEALTH_OK"
else
  echo "R372_KHEALTH: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- verdict (the EXIT trap restores W14 -- r262 blocks until healthy) ----
if [ "$GATE_FAIL" = "0" ]; then
  echo "R372_IDXDTYPE_VERDICT GREEN GATE_FAIL=0 CELL_A=fp8idx_tokens_${TOKA:-NA} CELL_B=bf16idx_tokens_${TOKB:-NA}$( [ -n "${TOKA:-}" ] && [ -n "${TOKB:-}" ] && echo _pool_delta_$((TOKA - TOKB)) ) $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R372_NEXT: the close-out (pull, bank + the idx-dtype decision record, freeze chain, PR) -- then the MX KV lanes (the QSA backend menu + the sparse kernel MX decode) per the parity rungs"
else
  echo "R372_IDXDTYPE_VERDICT RED GATE_FAIL=$GATE_FAIL CELL_A=fp8idx_tokens_${TOKA:-NA} CELL_B=bf16idx_tokens_${TOKB:-NA} $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R372_NEXT: read $D/serve.log + $D/serveB.log + $D/bootA.txt + $D/bootB.txt + $D/idx_records_cellA.txt + $D/idx_records_cellB.txt, fix boot-loud, re-leg"
fi
