#!/bin/bash
# r369_ple_layerlog_releg.sh -- the P7.5b LAYER-VOICE re-leg of
# Qwen4-35B-A3B on the p74d candidate image (vllm-arc:v0.30.0-b70-p74d,
# the r369 build on the 0bb0040a content commit = p74c + the 1-file
# ple_nvme.py overlay). The r368 champion posture boots UNCHANGED (the
# r368 serve build 6d048b02cf17ea615e0c6a685b1447a0): text-only,
# ARC_SPEC=0, ARC_GRAPH=0 (TRUE eager), ARC_LMC=0,
# ARC_PLE_NVME=/pleoffload_q4a3b, ARC_QUANT/ARC_DTYPE UNSET
# (checkpoint-native), ARC_TEXTONLY=1, ARC_QSA_FUSED=1 (the fixed fused
# selection, the r367 champion) -- and ARC_PLE_CACHE_GB=15 (the
# whole-table host-cache budget this rung PROVES at the engine).
#
# WHAT THIS LEG PROVES (plan P7.5 leg 2, the r368 instrument finding's
# remedy): the r368 leg proved the whole-table posture RESOLVED at the
# serve layer and the front-end process environ, but the tier the
# ENGINE actually built went UNRECORDED (the /proc/<pid>/environ channel
# unfaithful for titled engine processes; ple_nvme.py silent at
# construction; the demand-grown tier invisible to a RAM delta on a
# 3-prompt battery). The p74d overlay adds the consumer's own voice:
# ONE logger.info in PleNvmePager.__init__ naming the resolved tier.
# The R369_LAYERLOG_OK gate reads the RECORDED VALUE from serve.log:
#   - "PLE paged tier: ple_ngram.int6 cache_pages=3932160" present
#     (>= 1; expected 2 -- one per worker rank; the full lines are
#     BANKED as ple_tierlog_lines.txt, the count banked on the marker);
#   - NO construction resolved the 8 GB donor default: zero
#     cache_pages=2097152 lines (the discriminator -- the knob reached
#     every construction or none of the posture holds).
# The verdict is therefore FROM THE RECORDED VALUE (the end-to-end
# telemetry law), not from the environ channel: the 15 GiB whole-table
# claim at the engine finally has its proof. Every r368 gate rides along
# unchanged (the whole-table posture, the fused selection, the skin/
# quant/compile/dtype posture, the RAM budget, W14 restore).
#
# Gates (GATE_FAIL is a count; LEG_VERDICT GREEN = zero):
#   R369_MANIFEST_OK     p74d_fork_sha=0bb0040a + built_by=r369 (the
#                        r369 content commit; the p74c parent pin
#                        0c1d9347) + the installed-kernel FORM check +
#                        the installed-layerlog FORM check
#   R369_SERVESCRIPT_OK  the rig's serve_arc_b70.sh = the r368 build
#                        6d048b02cf17ea615e0c6a685b1447a0 (UNCHANGED)
#   R369_PLE_STORE_OK   the staged int6 store at exact sizes
#   R369_LAYERLOG_OK    the RECORDED tier: cache_pages=3932160 lines
#                        >= 1 in serve.log + cache_pages=2097152 lines
#                        == 0 (THE RUNG'S OWN GATE)
#   R369_PLECACHE_BOOT_OK  boot.txt shows plecache=15g on the
#                       ARC_SERVE_P7 line (the posture RESOLVED)
#   R369_PLECACHE_ENV_OK  the serve-PROCESS environ carries
#                       VLLM_PLE_CACHE_GB=15 + VLLM_PLE_NVME_DIR (the
#                       front-end capture -- CORROBORATING since r369:
#                       the primary engine-side proof is the layer's
#                       own voice; the capture still banks
#                       IEXP_QSA_FUSED_TOPK=1)
#   R369_TOPK_FUSED_OK  topk=fused on the P7 line + the fused-kernel
#                       name count >= 1 in serve.log (the r367 champion
#                       selection rides along)
#   R369_PLE_MOUNT/ENV  the /pleoffload mount + BOTH envs.py warnings
#   R369_SKIN_OK         family=qwen4 tmpl=<native> rp=<none> tp=<none>
#                       + ARC_SERVE_P7 textonly=1
#   R369_QUANT_OK        quant=<config-driven> (the flag omitted)
#   R369_COMPILE_OK      compile=none (boot) + CompilationMode.NONE
#                       (serve.log)
#   R369_DTYPE_OK        dtype=<config-driven> (boot) +
#                       dtype=torch.bfloat16 (serve.log)
#   R369_BOOT_OK         health-200 + EngineCore alive + tracebacks=0
#   R369_IDENTITY_OK     /v1/models carries the served name
#   R369_TEXT_OK         3x PROMPT_OK + LP_NAN 0 + LP_N>=1 + P1 Paris
#                       + no traceback
#   R369_RAM_OK          zero oom/kill dmesg lines at/after the leg
#                       mark (the free trio + docker stats are BANKED
#                       as the budget record)
#   R369_KHEALTH_OK      zero kernel-fault dmesg lines at/after the
#                       leg mark
#   R369_W14_RESTORE_OK  the trap restore reached HEALTH_OK/GEN_OK or
#                       ALREADY_HEALTHY
# Banked evidence (no gate, the record): the tierlog lines + count, the
# free before/after-boot/after trio, docker stats at boot and after the
# battery, the process-environ capture, the fused-kernel compile
# telemetry, the IEXP_* container-env census, the full serve.log
# docker-cp'd to the bank dir.
#
# W14 discipline: docker stop radiance-test before the leg (it owns
# host port 8000 -- W14-owns-port-8000 law: gate health on /v1/models
# IDENTITY, never /health alone); the EXIT trap restores W14 via the
# CLEAN recipe (r262_w14_restore.sh: restart -> lock-only dir cleanup
# -> GPU-free wait -> serve -> health + ONE REAL generation; never
# stop a restore boot inside its first ~3 min -- stale-baton law).
# Foreign containers (radiance-test, vxk-arc3-builder, litellm-proxy)
# are never killed -- radiance-test is STOPPED (docker stop, graceful)
# and RESTORED by the trap.
#
# Launch (ship + build + launch in SEPARATE ssh calls, md5-verified
# ship -- tools/ar/r369_ship_p74d.sh ships this runner + the build
# runner + the unchanged r368 serve build; then run the build runner):
#   ssh rig: md5sum /root/build/r369_ple_layerlog_releg.sh   # verify
#   ssh rig: md5sum /root/build/serve_arc_b70.sh   # 6d048b02...
#   ssh rig: mkdir -p /root/build/p75_r369_plelayerlog
#   ssh rig: nohup setsid bash /root/build/r369_ple_layerlog_releg.sh \
#     > /root/build/p75_r369_plelayerlog/leg.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -uo pipefail
R=/root/build
IMG=vllm-arc:v0.30.0-b70-p74d
CNAME=arc-p74d
MODEL=/models/qwen4-35b-a3b-fp8
SERVED=qwen4-35b-a3b-fp8
D=$R/p75_r369_plelayerlog
GATE_FAIL=0
SERVE_MD5=6d048b02cf17ea615e0c6a685b1447a0   # the r368 build (UNCHANGED -- the leg boots the r368 champion posture)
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
  # per prompt + 3x PROMPT_OK + no traceback + P1 Paris. The FIRST
  # prompt also rides the fused kernel's request-time lazy compile
  # (~14 s per the r366 oracle; the 180 s curl timeout absorbs the
  # one-off spike).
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
echo "R369_PLELAYERLOG_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG model=$MODEL served=$SERVED bank=$D cache_gb=$CACHE_GB"
KM=$(kmark); echo "kernel_mark=$KM"
free -g > "$D/ram_before.txt" 2>/dev/null || true

docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74d_fork_sha=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74d_fork_sha=0bb0040a" \
  || { echo "R369_MANIFEST_STALE (no p74d_fork_sha=0bb0040a -- the r369 content commit)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74d_built_by=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74d_built_by=r369" \
  || { echo "R369_NOT_THE_R369_BUILD"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74d_parent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74d_parent=p74c_fork_sha=0c1d9347" \
  || { echo "R369_PARENT_PIN_MISMATCH (need the p74c parent pin 0c1d9347)"; exit 1; }
# the in-image kernel-form preflight (the r367 build assert already
# proved it; the leg re-proves cheaply on the INSTALLED bytes -- the
# same byte-form keys the r366 oracle FORM gate checks)
FORMN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^        if (block >= 0) | (k < complete_blocks):$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/ops/qsa.py' 2>/dev/null)
FORMN=$(echo "${FORMN:-QSA_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$FORMN" = "1" ] \
  || { echo "R369_KERNEL_FORM_STALE (three-region guard count='$FORMN' != 1 -- the installed kernel is not the r366 fix; byte-form keys are indentation-anchored, the r363b law)"; exit 1; }
# the in-image layerlog-form preflight (the r369 build assert already
# proved it; the leg re-proves on the INSTALLED bytes -- the byte-form
# keys of the rung's own record)
TLOGN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^        logger.info($" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/offload/ple_nvme.py' 2>/dev/null)
TLOGN=$(echo "${TLOGN:-PLEF_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$TLOGN" = "1" ] \
  || { echo "R369_LAYERLOG_FORM_STALE (installed ple_nvme.py logger.info count='$TLOGN' != 1 -- the image is not the r369 layer-voice build; byte-form keys are indentation-anchored, the r363b law)"; exit 1; }
echo "R369_MANIFEST_OK (p74d @ 0bb0040a, r369 build, p74c parent, the r366 kernel fix + the r369 tier record installed)"

RM=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1)
[ "${RM:-x}" = "$SERVE_MD5" ] \
  || { echo "R369_SERVESCRIPT_REFUSED (rig=$RM want=$SERVE_MD5 -- the unchanged r368 build)"; exit 1; }
echo "R369_SERVESCRIPT_OK ($SERVE_MD5, the unchanged r368 build)"

# ---- the staged PLE store (the paged posture): refuse a missing or
# wrong-sized store BEFORE anything boots ----
PT=$(stat -c %s "$PLE_DIR/ple_ngram.int6" 2>/dev/null || echo -n)
[ "$PT" = "15360344064" ] \
  || { echo "R369_PLE_STORE_REFUSED (int6 size '${PT:-absent}' != 15360344064 -- run the r358b staging first)"; exit 1; }
PS=$(stat -c %s "$PLE_DIR/ple_ngram.scales.f16" 2>/dev/null || echo -n)
[ "$PS" = "1280028672" ] \
  || { echo "R369_PLE_STORE_REFUSED (scales size '${PS:-absent}' != 1280028672)"; exit 1; }
PAGES=$((PT / 4096))
echo "R369_PLE_STORE_OK ($PLE_DIR: int6 $PT B + scales $PS B; int6 = $PAGES whole 4 KiB pages; the ${CACHE_GB} GiB tier holds $((CACHE_GB * 1024 * 1024 * 1024 / 4096)) pages -- the whole table with headroom)"

if docker ps --format '{{.Names}}' | grep -q '^arc-'; then
  echo "R369_REFUSED (an arc leg is already live -- never a second leg)"; exit 1
fi

# ---- W14 stop (owns host port 8000; stopped, never killed) ----
docker stop radiance-test
echo "R369_W14_STOPPED $(date -u +%H:%M:%SZ)"

# ---- the serve launch (the r368 champion posture VERBATIM -- the
# layer-voice leg adds nothing to the posture: the record it gates on
# is printed by the image's own construction path) ----
env ARC_IMAGE=$IMG ARC_NAME=$CNAME \
    ARC_MODEL=$MODEL ARC_SERVED=$SERVED \
    ARC_TEXTONLY=1 ARC_SPEC=0 ARC_GRAPH=0 ARC_LMC=0 \
    ARC_PLE_NVME=$PLE_DIR \
    ARC_PLE_CACHE_GB=$CACHE_GB \
    ARC_QSA_FUSED=1 \
    bash $R/serve_arc_b70.sh > "$D/boot.txt" 2>&1
grep -q "ARC_CONTAINER_FRESH .*ple=$PLE_DIR" "$D/boot.txt" \
  || { echo "R369_PLE_MOUNT: FAIL (the container was not created with the $PLE_DIR mount)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_SKIN family=qwen4 tmpl=<native> rp=<none> tp=<none>" "$D/boot.txt" \
  || { echo "R369_SKIN: FAIL (the resolved skin is not the qwen4 checkpoint-native posture)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_P7 textonly=1" "$D/boot.txt" \
  || { echo "R369_SKIN: FAIL (ARC_SERVE_P7 textonly=1 missing)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED" "$D/boot.txt" \
  || { echo "R369_LAUNCH: FAIL (no launch echo -- serve script died pre-launch)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -qE "FATAL: ARC_TEMPLATE|FATAL: ARC_RPARSER|FATAL: ARC_TPARSER" "$D/boot.txt" \
  && { echo "R369_SKIN: FAIL (a skin guard fired on the lawful posture)"; GATE_FAIL=$((GATE_FAIL+1)); }
if grep -q "ARC_SERVE_SKIN family=qwen4" "$D/boot.txt"; then echo "R369_SKIN_OK"; else echo "R369_SKIN: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); fi
if grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven>" "$D/boot.txt"; then
  echo "R369_QUANT_OK (the --quantization flag omitted -- checkpoint-native)"
else
  echo "R369_QUANT: FAIL (the launch line does not show quant=<config-driven>)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if grep -q "ARC_SERVE_P7 textonly=1 compile=none" "$D/boot.txt"; then
  echo "R369_COMPILE_OK (boot: the qwen4 eager posture, compile=none)"
else
  echo "R369_COMPILE: FAIL (the ARC_SERVE_P7 line does not show compile=none)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if grep -q "ARC_SERVE_KNOBS dtype=<config-driven>" "$D/boot.txt"; then
  echo "R369_DTYPE_OK (boot: the qwen4 checkpoint-native dtype posture, --dtype omitted)"
else
  echo "R369_DTYPE: FAIL (the ARC_SERVE_KNOBS line does not show dtype=<config-driven>)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if grep -q "ARC_SERVE_P7 textonly=1 compile=none topk=fused" "$D/boot.txt"; then
  echo "R369_TOPK_FUSED_OK (boot: the explicit fused selection posture -- the r367 champion rides along)"
else
  echo "R369_TOPK_FUSED: FAIL (the ARC_SERVE_P7 line does not show topk=fused)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- the whole-table-cache gate, pre-launch half (rides along): the
# resolved posture must render plecache=15g on the ARC_SERVE_P7 line ----
if grep -q "ARC_SERVE_P7 textonly=1 compile=none topk=fused plecache=15g" "$D/boot.txt"; then
  echo "R369_PLECACHE_BOOT_OK (boot: the whole-table-cache posture resolved, plecache=15g)"
else
  echo "R369_PLECACHE_BOOT: FAIL (the ARC_SERVE_P7 line does not show plecache=15g -- the knob did not resolve; grep boot.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- boot wait ----
if boot_wait "plelayerlog"; then
  echo "R369_BOOT_OK (health-200) $(date -u +%H:%M:%SZ)"
else
  echo "R369_BOOT: FAIL $(date -u +%H:%M:%SZ)"; GATE_FAIL=$((GATE_FAIL+1))
fi
free -g > "$D/ram_after_boot.txt" 2>/dev/null || true
docker stats --no-stream $CNAME > "$D/ctr_stats_boot.txt" 2>/dev/null || true

# ---- identity (the port-8000 corpse law: /v1/models, not /health) ----
if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED"; then
  echo "R369_IDENTITY_OK ($SERVED)"
else
  echo "R369_IDENTITY: FAIL (no served name on /v1/models)"; GATE_FAIL=$((GATE_FAIL+1))
fi

CNONE=$(gcount "CompilationMode.NONE")
[ "${CNONE:-0}" -ge 1 ] \
  || { echo "R369_COMPILE: FAIL (no CompilationMode.NONE in serve.log)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${CNONE:-0}" -ge 1 ] && echo "R369_COMPILE_OK (serve.log: CompilationMode.NONE -- TRUE eager)"

DBF=$(gcount "dtype=torch.bfloat16")
[ "${DBF:-0}" -ge 1 ] \
  || { echo "R369_DTYPE: FAIL (no dtype=torch.bfloat16 in serve.log)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${DBF:-0}" -ge 1 ] && echo "R369_DTYPE_OK (serve.log: dtype=torch.bfloat16 -- the checkpoint-native engine dtype)"

# ---- THE RUNG'S OWN GATE, on the RECORDED VALUE (post-boot): the
# layer's construction-time tier record must be in serve.log with the
# whole-table value, and NO construction may have resolved the 8 GB
# donor default. One PLE n-gram module constructs per worker rank, so
# the expected count is 2 (Worker_TP0 + Worker_TP1); the gate holds at
# >= 1 and BANKS the full lines + the count (the recorded-value
# discipline: the verdict comes from the printed bytes, never from an
# inferred environ) ----
TL15=$(gcount "PLE paged tier: ple_ngram.int6 cache_pages=3932160")
docker exec $CNAME grep -n "PLE paged tier:" /root/serve_full.log > "$D/ple_tierlog_lines.txt" 2>/dev/null || true
TLDEF=$(grep -c "cache_pages=2097152" "$D/ple_tierlog_lines.txt" || true)
echo "tierlog_15g_lines=$TL15 tierlog_8g_lines=$TLDEF" >> "$D/markers.txt" 2>/dev/null || true
cat "$D/ple_tierlog_lines.txt"
echo "R369_TIERLOG_LINES=${TL15:-0}x3932160 ${TLDEF:-0}x2097152 (expect >= 1 whole-table line, one per worker rank; 0 default lines)"
if [ "${TL15:-0}" -ge 1 ] && [ "${TLDEF:-0}" = "0" ]; then
  echo "R369_LAYERLOG_OK (the RECORDED tier: $TL15 construction(s) resolved the whole-table 15 GiB (cache_pages=3932160), zero resolved the 8 GB donor default -- the engine-side proof of the r368 posture, from the layer's own voice)"
else
  echo "R369_LAYERLOG: FAIL (whole-table lines='${TL15:-0}' default lines='${TLDEF:-0}' -- the recorded tier does not prove the 15 GiB posture at the engine; read $D/ple_tierlog_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- the front-end process-environ capture (CORROBORATING since
# r369: the primary engine-side proof is the layer's own voice above;
# the capture still proves the exec-block exports reached the serve
# process + banks IEXP_QSA_FUSED_TOPK=1 -- the r367 fused posture
# re-proven at process level. comm=bash processes are skipped (the
# pgrep -f self-match class)) ----
docker exec $CNAME bash -c 'for p in $( (pgrep -f "vllm serve"; pgrep -f EngineCore) | sort -un ); do c=$(cat /proc/$p/comm 2>/dev/null); [ "$c" = bash ] && continue; echo "== pid $p comm=$c"; tr "\0" "\n" < /proc/$p/environ | grep -E "^(VLLM_PLE_|IEXP_QSA_)"; done' \
  > "$D/process_ple_env.txt" 2>&1 || true
cat "$D/process_ple_env.txt"
if grep -q "^VLLM_PLE_CACHE_GB=15$" "$D/process_ple_env.txt" && \
   grep -q "^VLLM_PLE_NVME_DIR=/pleoffload$" "$D/process_ple_env.txt"; then
  echo "R369_PLECACHE_ENV_OK (the serve PROCESS environ carries VLLM_PLE_CACHE_GB=15 + VLLM_PLE_NVME_DIR=/pleoffload -- the front-end half corroborates; the engine-side half is the recorded tierlog above)"
else
  echo "R369_PLECACHE_ENV: FAIL (the serve process environ lacks the PLE cache env -- the knob never reached the process; read $D/process_ple_env.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- the first real generations (through the r368 champion posture
# under the whole-table-cache budget, now with the engine-side tier
# RECORDED) ----
text_battery "$D" "$SERVED"

# ---- the fused-selection gate, post-boot half (rides along): the
# fused-kernel name count in serve.log must be >= 1 (the path TAKEN;
# the full lines are BANKED as the compile-cost telemetry) ----
FUSEDN=$(gcount "_qsa_topk_expand")
echo "R369_FUSED_KERNEL_LINES=${FUSEDN:-0} (expect >= 1 -- the r367 champion selection rides along)"
docker exec $CNAME grep -m6 -n "_qsa_topk_expand" /root/serve_full.log > "$D/fused_kernel_lines.txt" 2>/dev/null || true
cat "$D/fused_kernel_lines.txt"
if [ "${FUSEDN:-0}" -ge 1 ]; then
  echo "R369_TOPK_FUSED_OK (serve.log: ${FUSEDN} _qsa_topk_expand lines -- the fixed fused kernel stays live)"
else
  echo "R369_TOPK_FUSED: FAIL (zero _qsa_topk_expand lines -- the fused path never ran)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- BOTH envs.py warnings (rides along: the serve process read both
# pager envs through vllm's own env checker) ----
PLEWARN=$(gcount "Unknown vLLM environment variable detected: VLLM_PLE_NVME_DIR")
[ "${PLEWARN:-0}" -ge 1 ] \
  || { echo "R369_PLE_ENV: FAIL (no envs.py VLLM_PLE_NVME_DIR warning in serve.log)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${PLEWARN:-0}" -ge 1 ] && echo "R369_PLE_ENV_OK (serve.log envs.py warning x$PLEWARN -- the serve process read VLLM_PLE_NVME_DIR)"
PLEWARN2=$(gcount "Unknown vLLM environment variable detected: VLLM_PLE_CACHE_GB")
[ "${PLEWARN2:-0}" -ge 1 ] \
  || { echo "R369_PLE_CACHE_ENVWARN: FAIL (no envs.py VLLM_PLE_CACHE_GB warning in serve.log -- the serve process never saw the cache env)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${PLEWARN2:-0}" -ge 1 ] && echo "R369_PLE_CACHE_ENVWARN_OK (serve.log envs.py warning x$PLEWARN2 -- the serve process read VLLM_PLE_CACHE_GB)"

# ---- the IEXP_* census (expect ZERO lines at CONTAINER level: the
# posture exports ride the serve process's exec block, not the
# container env; the process-level proofs are the environ capture
# above + the P7 posture line + the fused count) ----
docker exec $CNAME bash -c 'env | grep -c "^IEXP_"' > "$D/iexp_env_count.txt" 2>/dev/null || true
echo "IEXP_ENV_LINES=$(cat "$D/iexp_env_count.txt" 2>/dev/null || echo NA) (expect 0 at container level -- the posture exports live in the serve process environ, see process_ple_env.txt)"
docker exec $CNAME bash -c 'env | grep "^VLLM_PLE_"' > "$D/ple_env.txt" 2>/dev/null || true
cat "$D/ple_env.txt"

# ---- banked wiring evidence (no gate -- boot-loud is the wiring gate) ----
docker cp $CNAME:/root/serve_full.log "$D/serve.log" >/dev/null 2>&1 || \
  docker exec $CNAME cat /root/serve_full.log > "$D/serve.log" 2>/dev/null || true
echo "== wiring + posture evidence greps (bank, no gate) ==" | tee -a "$D/wiring_evidence.txt"
grep -m3 -n "Qwen4MoeForConditionalGeneration" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "arch_string_absent" >> "$D/wiring_evidence.txt"
grep -m2 -n "language_model_only" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "language_model_only_line_absent" >> "$D/wiring_evidence.txt"
grep -m4 -n -i "vision_tower" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "vision_tower_lines_absent" >> "$D/wiring_evidence.txt"
grep -m2 -n -i "not used\|unused" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "unused_weights_warning_absent" >> "$D/wiring_evidence.txt"
grep -m4 -n "quantization" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "quantization_lines_absent" >> "$D/wiring_evidence.txt"
grep -m3 -n "dtype=torch" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "dtype_lines_absent" >> "$D/wiring_evidence.txt"
grep -m2 -n "Unknown vLLM environment variable detected: VLLM_PLE" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "ple_envwarn_absent" >> "$D/wiring_evidence.txt"
grep -c "_qsa_topk_expand" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "fused_count_absent" >> "$D/wiring_evidence.txt"
grep -n "PLE paged tier:" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "tierlog_absent" >> "$D/wiring_evidence.txt"
cat "$D/wiring_evidence.txt"
free -g > "$D/ram_after.txt" 2>/dev/null || true
docker stats --no-stream $CNAME > "$D/ctr_stats_after.txt" 2>/dev/null || true

TB=$(gcount "Traceback (most recent call last)")
[ "${TB:-0}" = "0" ] || { echo "R369_TRACEBACK: FAIL ($TB in serve.log)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- the RAM-budget gate (rides along): zero oom/kill dmesg lines at/
# after the leg mark (the free trio + docker stats are the BANKED
# budget record) ----
dmesg 2>/dev/null | awk -v t0="$KM" \
  '{ s = $1; gsub(/[][]/, "", s); if ((s + 0) >= (t0 + 0)) print }' \
  | grep -iE "out of memory|oom-kill|oom_reaper|killed process" \
  > "$D/oom_scan.txt" || true
OOMN=$(wc -l < "$D/oom_scan.txt")
echo "oom_lines=$OOMN" >> "$D/markers.txt" 2>/dev/null || true
echo "RAM: oom_lines=$OOMN (free before/after-boot/after banked; the cache tier is demand-grown -- the ceiling is the bound)"
if [ "$OOMN" = "0" ]; then
  echo "R369_RAM_OK (zero oom/kill lines at/after the leg mark)"
else
  echo "R369_RAM: FAIL ($OOMN oom/kill lines at/after the leg mark -- read $D/oom_scan.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- kernel health ----
if khealth "$D" "$KM" "plelayerlog"; then
  echo "R369_KHEALTH_OK"
else
  echo "R369_KHEALTH: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- verdict (the EXIT trap restores W14 -- r262 blocks until healthy) ----
if [ "$GATE_FAIL" = "0" ]; then
  echo "R369_PLELAYERLOG_VERDICT GREEN GATE_FAIL=0 $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R369_NEXT: the close-out (pull, redaction pass, bank, freeze chain, PR) -- the whole-table posture is then proven at the ENGINE by the recorded value; then P7.6 (the qwen4 KV-dtype lane)"
else
  echo "R369_PLELAYERLOG_VERDICT RED GATE_FAIL=$GATE_FAIL $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R369_NEXT: read $D/serve.log + $D/boot.txt + $D/ple_tierlog_lines.txt + $D/process_ple_env.txt, fix boot-loud, re-leg"
fi
