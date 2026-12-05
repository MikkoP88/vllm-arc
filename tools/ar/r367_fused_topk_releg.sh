#!/bin/bash
# r367_fused_topk_releg.sh -- the P7.4 FUSED-TOPK RE-LEG of
# Qwen4-35B-A3B on the p74c candidate image (vllm-arc:v0.30.0-b70-p74c,
# the r367 build on the 0c1d9347 content commit). The r364 first serve
# ran GREEN on the torch-chain selection posture with the fused topk
# DEFERRED to this measured rung; the rung's analysis chain: the r363
# GPU oracle convicted the runtime-rank fused kernel at the qwen4
# indexer geometry (knockout census short, fill-region junk,
# nondeterministic selections at rows=1088 x block_topk=512), the
# r365 differential named the fix (variant E: the knockout barrier;
# variant B: the design itself unsafe at scale, both defects OLDER
# than the r363 dynamic-rank conversion), the r366 landing (be3fef7f)
# shipped it (the rank axis in THREE DISJOINT out regions -- every out
# lane written exactly once, no store-order left to lose; the
# tl.debug_barrier() after the knockout store inside the block>=0
# scalar guard -- the knockout VISIBLE to the next rank's strip load),
# and the r366b oracle re-run PROVED it GREEN (evidence
# /root/build/logs/r366_oracle_20261205_225557: fail_count=0
# tie_benign_rows=8 -- census EXACT at every cell and scale, zero
# UNWRITTEN/GUARD, all five exhaustion cells green, DET_OK, FRESH_OK,
# compile <= 13.97 s; the residual mismatches are the benign
# TIE-ORDER class, adjacent-rank swaps of bit-equal scores the device
# topk's small-k sort network flips -- set-equal selection, unobservable
# downstream, and the qwen4 production geometry bt512/prefill1088
# fully bit-exact).
#
# WHAT THIS LEG PROVES: the FIXED fused kernel LIVE IN THE ENGINE at
# the qwen4 indexer geometry -- the ARC_QSA_FUSED=1 explicit override
# (the r364 serve build: "an EXPLICIT value always wins on every
# family") boots the fused selection path INSTEAD of the chain, the
# fused-kernel name count in serve.log must be >= 1 (the path TAKEN --
# the r364 gate INVERTED), and the three real generations must land
# PROMPT_OK + LP_NAN 0 THROUGH the fused path (the end-to-end arbiter:
# the r362 RED died at the first generation with a minutes-long
# compile blowing the 60 s sample_tokens RPC timeout; the r363
# runtime-rank fix holds compile at ~14 s and the fix's correctness is
# oracle-proven -- this leg is the engine-level confirmation, the
# probe/e2e sign-inversion law: the oracle is engine-SHAPE-blind, the
# boot-and-face is the arbiter).
#
# POSTURE (identical to the r364 GREEN leg except the ONE selection
# knob): text-only, ARC_SPEC=0, ARC_GRAPH=0 (TRUE eager), ARC_LMC=0,
# ARC_PLE_NVME=/pleoffload_q4a3b (the staged int6 store), ARC_QUANT
# UNSET (checkpoint-native), ARC_DTYPE UNSET (checkpoint-native bf16),
# ARC_TEXTONLY=1 -- and THE ONE DELIBERATE EXCEPTION: ARC_QSA_FUSED=1
# (EXPLICIT -- the fused selection; the r364 leg's UNSET posture
# exported IEXP_QSA_FUSED_TOPK=0, the chain, and its gates demanded
# the fused count ZERO; this leg INVERTS both: topk=fused on the P7
# line + fused count >= 1).
#
# Gates (GATE_FAIL is a count; LEG_VERDICT GREEN = zero):
#   R367_MANIFEST_OK     p74c_fork_sha=0c1d9347 + built_by=r367 (the
#                        r366+r366b content commit; the p74b parent
#                        pin 3b51130d)
#   R367_SERVESCRIPT_OK  the rig's serve_arc_b70.sh = the r364 build
#                        e959ac5db16c923b56d3093e46346ac1 (UNCHANGED
#                        -- its explicit ARC_QSA_FUSED override is the
#                        re-leg vehicle)
#   R367_PLE_STORE_OK   the staged int6 store at exact sizes
#   R367_TOPK_FUSED_OK  boot.txt shows topk=fused on the ARC_SERVE_P7
#                       line (pre-launch) + the fused-kernel name count
#                       >= 1 in serve.log (the path TAKEN, post-boot)
#                       + PROMPT_OK (the end-to-end arbiter)
#   R367_PLE_MOUNT/ENV  the /pleoffload mount + the serve.log envs.py
#                       WARNING (the serve process read VLLM_PLE_NVME_DIR)
#   R367_SKIN_OK         family=qwen4 tmpl=<native> rp=<none> tp=<none>
#                       + ARC_SERVE_P7 textonly=1
#   R367_QUANT_OK        quant=<config-driven> (the flag omitted)
#   R367_COMPILE_OK      compile=none (boot) + CompilationMode.NONE
#                       (serve.log)
#   R367_DTYPE_OK        dtype=<config-driven> (boot) +
#                       dtype=torch.bfloat16 (serve.log)
#   R367_BOOT_OK         health-200 + EngineCore alive + tracebacks=0
#   R367_IDENTITY_OK     /v1/models carries the served name
#   R367_TEXT_OK         3x PROMPT_OK + LP_NAN 0 + LP_N>=1 + P1 Paris
#                       + no traceback
#   R367_KHEALTH_OK      zero kernel-fault dmesg lines at/after the
#                       leg mark
#   R367_W14_RESTORE_OK  the trap restore reached HEALTH_OK/GEN_OK or
#                       ALREADY_HEALTHY
# Banked evidence (no gate, the record): the fused-kernel compile
# telemetry (the first _qsa_topk_expand lines + their count + the
# first-request latency class -- the r362 RED was minutes-long, the
# r363 fix holds ~14 s), the arch string, the unused-vision-weights
# warning, the IEXP_* container-env census, RAM before/after, the
# full serve.log docker-cp'd to the bank dir.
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
# Launch (ship + launch in SEPARATE ssh calls, md5-verified ship -- the
# r367 ship step stages the image build; this runner + the serve
# script ship together):
#   ssh rig: md5sum /root/build/r367_fused_topk_releg.sh   # verify
#   ssh rig: md5sum /root/build/serve_arc_b70.sh   # e959ac5d...
#   ssh rig: mkdir -p /root/build/p74_r367_fusedtopk
#   ssh rig: nohup setsid bash /root/build/r367_fused_topk_releg.sh \
#     > /root/build/p74_r367_fusedtopk/leg.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -uo pipefail
R=/root/build
IMG=vllm-arc:v0.30.0-b70-p74c
CNAME=arc-p74c
MODEL=/models/qwen4-35b-a3b-fp8
SERVED=qwen4-35b-a3b-fp8
D=$R/p74_r367_fusedtopk
GATE_FAIL=0
SERVE_MD5=e959ac5db16c923b56d3093e46346ac1   # the r364 build (UNCHANGED -- its explicit ARC_QSA_FUSED override is the vehicle)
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
  # (the r363 fix holds it at ~14 s vs the r362 minutes-long class) --
  # the 180 s curl timeout absorbs the one-off spike.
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
echo "R367_FUSEDTOPK_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG model=$MODEL served=$SERVED bank=$D"
KM=$(kmark); echo "kernel_mark=$KM"
free -g > "$D/ram_before.txt" 2>/dev/null || true

docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74c_fork_sha=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74c_fork_sha=0c1d9347" \
  || { echo "R367_MANIFEST_STALE (no p74c_fork_sha=0c1d9347 -- the r366+r366b content commit)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74c_built_by=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74c_built_by=r367" \
  || { echo "R367_NOT_THE_R367_BUILD"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74c_parent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74c_parent=p74b_fork_sha=3b51130d" \
  || { echo "R367_PARENT_PIN_MISMATCH (need the p74b parent pin 3b51130d)"; exit 1; }
# the in-image kernel-form preflight (the r367 build assert already
# proved it; the leg re-proves cheaply on the INSTALLED bytes -- the
# same byte-form keys the r366 oracle FORM gate checks)
FORMN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^        if (block >= 0) | (k < complete_blocks):$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/ops/qsa.py' 2>/dev/null)
FORMN=$(echo "${FORMN:-QSA_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$FORMN" = "1" ] \
  || { echo "R367_KERNEL_FORM_STALE (three-region guard count='$FORMN' != 1 -- the installed kernel is not the r366 fix; byte-form keys are indentation-anchored, the r363b law)"; exit 1; }
echo "R367_MANIFEST_OK (p74c @ 0c1d9347, r367 build, p74b parent, the r366 fix installed)"

RM=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1)
[ "${RM:-x}" = "$SERVE_MD5" ] \
  || { echo "R367_SERVESCRIPT_REFUSED (rig=$RM want=$SERVE_MD5 -- the UNCHANGED r364 build whose explicit ARC_QSA_FUSED override is the vehicle)"; exit 1; }
echo "R367_SERVESCRIPT_OK ($SERVE_MD5, the r364 build UNCHANGED)"

# ---- the staged PLE store (the paged posture): refuse a missing or
# wrong-sized store BEFORE anything boots ----
PT=$(stat -c %s "$PLE_DIR/ple_ngram.int6" 2>/dev/null || echo -n)
[ "$PT" = "15360344064" ] \
  || { echo "R367_PLE_STORE_REFUSED (int6 size '${PT:-absent}' != 15360344064 -- run the r358b staging first)"; exit 1; }
PS=$(stat -c %s "$PLE_DIR/ple_ngram.scales.f16" 2>/dev/null || echo -n)
[ "$PS" = "1280028672" ] \
  || { echo "R367_PLE_STORE_REFUSED (scales size '${PS:-absent}' != 1280028672)"; exit 1; }
echo "R367_PLE_STORE_OK ($PLE_DIR: int6 $PT B + scales $PS B)"

if docker ps --format '{{.Names}}' | grep -q '^arc-'; then
  echo "R367_REFUSED (an arc leg is already live -- never a second leg)"; exit 1
fi

# ---- W14 stop (owns host port 8000; stopped, never killed) ----
docker stop radiance-test
echo "R367_W14_STOPPED $(date -u +%H:%M:%SZ)"

# ---- the serve launch (the uniform boot interface + THE ONE selection
# override: ARC_QSA_FUSED=1 EXPLICIT -- the fixed fused kernel; the
# launch echoes land in boot.txt, the SKIN + P7 lines are GATES) ----
env ARC_IMAGE=$IMG ARC_NAME=$CNAME \
    ARC_MODEL=$MODEL ARC_SERVED=$SERVED \
    ARC_TEXTONLY=1 ARC_SPEC=0 ARC_GRAPH=0 ARC_LMC=0 \
    ARC_PLE_NVME=$PLE_DIR \
    ARC_QSA_FUSED=1 \
    bash $R/serve_arc_b70.sh > "$D/boot.txt" 2>&1
grep -q "ARC_CONTAINER_FRESH .*ple=$PLE_DIR" "$D/boot.txt" \
  || { echo "R367_PLE_MOUNT: FAIL (the container was not created with the $PLE_DIR mount)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_SKIN family=qwen4 tmpl=<native> rp=<none> tp=<none>" "$D/boot.txt" \
  || { echo "R367_SKIN: FAIL (the resolved skin is not the qwen4 checkpoint-native posture)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_P7 textonly=1" "$D/boot.txt" \
  || { echo "R367_SKIN: FAIL (ARC_SERVE_P7 textonly=1 missing)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED" "$D/boot.txt" \
  || { echo "R367_LAUNCH: FAIL (no launch echo -- serve script died pre-launch)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -qE "FATAL: ARC_TEMPLATE|FATAL: ARC_RPARSER|FATAL: ARC_TPARSER" "$D/boot.txt" \
  && { echo "R367_SKIN: FAIL (a skin guard fired on the lawful posture)"; GATE_FAIL=$((GATE_FAIL+1)); }
if grep -q "ARC_SERVE_SKIN family=qwen4" "$D/boot.txt"; then echo "R367_SKIN_OK"; else echo "R367_SKIN: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); fi
if grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven>" "$D/boot.txt"; then
  echo "R367_QUANT_OK (the --quantization flag omitted -- checkpoint-native)"
else
  echo "R367_QUANT: FAIL (the launch line does not show quant=<config-driven>)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if grep -q "ARC_SERVE_P7 textonly=1 compile=none" "$D/boot.txt"; then
  echo "R367_COMPILE_OK (boot: the qwen4 eager posture, compile=none)"
else
  echo "R367_COMPILE: FAIL (the ARC_SERVE_P7 line does not show compile=none)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if grep -q "ARC_SERVE_KNOBS dtype=<config-driven>" "$D/boot.txt"; then
  echo "R367_DTYPE_OK (boot: the qwen4 checkpoint-native dtype posture, --dtype omitted)"
else
  echo "R367_DTYPE: FAIL (the ARC_SERVE_KNOBS line does not show dtype=<config-driven>)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- the fused-selection gate, pre-launch half (the r364 gate
# INVERTED): the resolved posture must render topk=fused on the
# ARC_SERVE_P7 line -- the EXPLICIT ARC_QSA_FUSED=1 override wins on
# every family, the serve script exports IEXP_QSA_FUSED_TOPK=1 (or
# omits the export -- the engine default "1"), and the FIXED fused
# kernel takes the selection path ----
if grep -q "ARC_SERVE_P7 textonly=1 compile=none topk=fused" "$D/boot.txt"; then
  echo "R367_TOPK_FUSED_OK (boot: the explicit fused selection posture -- the fixed kernel takes the path)"
else
  echo "R367_TOPK_FUSED: FAIL (the ARC_SERVE_P7 line does not show topk=fused -- the override did not resolve; grep boot.txt for the resolved posture)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- boot wait ----
if boot_wait "fusedtopk"; then
  echo "R367_BOOT_OK (health-200) $(date -u +%H:%M:%SZ)"
else
  echo "R367_BOOT: FAIL $(date -u +%H:%M:%SZ)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- identity (the port-8000 corpse law: /v1/models, not /health) ----
if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED"; then
  echo "R367_IDENTITY_OK ($SERVED)"
else
  echo "R367_IDENTITY: FAIL (no served name on /v1/models)"; GATE_FAIL=$((GATE_FAIL+1))
fi

CNONE=$(gcount "CompilationMode.NONE")
[ "${CNONE:-0}" -ge 1 ] \
  || { echo "R367_COMPILE: FAIL (no CompilationMode.NONE in serve.log)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${CNONE:-0}" -ge 1 ] && echo "R367_COMPILE_OK (serve.log: CompilationMode.NONE -- TRUE eager)"

DBF=$(gcount "dtype=torch.bfloat16")
[ "${DBF:-0}" -ge 1 ] \
  || { echo "R367_DTYPE: FAIL (no dtype=torch.bfloat16 in serve.log)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${DBF:-0}" -ge 1 ] && echo "R367_DTYPE_OK (serve.log: dtype=torch.bfloat16 -- the checkpoint-native engine dtype)"

# ---- the first real generations (THROUGH the fused path: the first
# prompt rides the kernel's request-time lazy compile, ~14 s at the
# 8192-column bt512 specialization per the r366 oracle COMPILE gate --
# the r362 minutes-long class stays closed) ----
text_battery "$D" "$SERVED"

# ---- the fused-selection gate, post-boot half (the r364 gate
# INVERTED): the fused-kernel name count in serve.log must be >= 1
# (the path TAKEN: the triton jit compile lines carry the kernel name;
# the r364 leg banked ZERO, the chain posture) + PROMPT_OK already
# gated by the battery (the end-to-end arbiter). The full lines are
# BANKED as the compile-cost telemetry ----
FUSEDN=$(gcount "_qsa_topk_expand")
echo "R367_FUSED_KERNEL_LINES=${FUSEDN:-0} (expect >= 1 -- the fused path TAKEN; the r364 chain leg banked 0)"
docker exec $CNAME grep -m6 -n "_qsa_topk_expand" /root/serve_full.log > "$D/fused_kernel_lines.txt" 2>/dev/null || true
cat "$D/fused_kernel_lines.txt"
if [ "${FUSEDN:-0}" -ge 1 ]; then
  echo "R367_TOPK_FUSED_OK (serve.log: ${FUSEDN} _qsa_topk_expand lines -- the fixed fused kernel is live in the engine)"
else
  echo "R367_TOPK_FUSED: FAIL (zero _qsa_topk_expand lines -- the fused path never ran despite the topk=fused posture)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- the IEXP_* census (expect ZERO lines: the container env stays
# default; the EXPLICIT ARC_QSA_FUSED=1 override resolves in the serve
# script and the serve-process env carries the posture -- its proofs
# are the P7 topk=fused line + the fused-name count + PROMPT_OK) ----
docker exec $CNAME bash -c 'env | grep -c "^IEXP_"' > "$D/iexp_env_count.txt" 2>/dev/null || true
echo "IEXP_ENV_LINES=$(cat "$D/iexp_env_count.txt" 2>/dev/null || echo NA) (expect 0 -- container-env defaults; the fused posture is proven by the topk=fused line + the fused count + PROMPT_OK)"
docker exec $CNAME bash -c 'env | grep "^VLLM_PLE_"' > "$D/ple_env.txt" 2>/dev/null || true
cat "$D/ple_env.txt"
PLEWARN=$(gcount "Unknown vLLM environment variable detected: VLLM_PLE_NVME_DIR")
[ "${PLEWARN:-0}" -ge 1 ] \
  || { echo "R367_PLE_ENV: FAIL (no envs.py VLLM_PLE_NVME_DIR warning in serve.log -- the serve process never saw the pager env)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${PLEWARN:-0}" -ge 1 ] && echo "R367_PLE_ENV_OK (serve.log envs.py warning x$PLEWARN -- the serve process read VLLM_PLE_NVME_DIR)"

# ---- banked wiring evidence (no gate -- boot-loud is the wiring gate) ----
docker cp $CNAME:/root/serve_full.log "$D/serve.log" >/dev/null 2>&1 || \
  docker exec $CNAME cat /root/serve_full.log > "$D/serve.log" 2>/dev/null || true
echo "== wiring + fused-path evidence greps (bank, no gate) ==" | tee -a "$D/wiring_evidence.txt"
grep -m3 -n "Qwen4MoeForConditionalGeneration" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "arch_string_absent" >> "$D/wiring_evidence.txt"
grep -m2 -n "language_model_only" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "language_model_only_line_absent" >> "$D/wiring_evidence.txt"
grep -m4 -n -i "vision_tower" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "vision_tower_lines_absent" >> "$D/wiring_evidence.txt"
grep -m2 -n -i "not used\|unused" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "unused_weights_warning_absent" >> "$D/wiring_evidence.txt"
grep -m4 -n "quantization" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "quantization_lines_absent" >> "$D/wiring_evidence.txt"
grep -m3 -n "dtype=torch" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "dtype_lines_absent" >> "$D/wiring_evidence.txt"
# the fused-path compile telemetry: every _qsa_topk_expand line class
# (the count + the first 6 lines banked above in fused_kernel_lines.txt)
grep -c "_qsa_topk_expand" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "fused_count_absent" >> "$D/wiring_evidence.txt"
cat "$D/wiring_evidence.txt"
free -g > "$D/ram_after.txt" 2>/dev/null || true

TB=$(gcount "Traceback (most recent call last)")
[ "${TB:-0}" = "0" ] || { echo "R367_TRACEBACK: FAIL ($TB in serve.log)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- kernel health ----
if khealth "$D" "$KM" "fusedtopk"; then
  echo "R367_KHEALTH_OK"
else
  echo "R367_KHEALTH: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- verdict (the EXIT trap restores W14 -- r262 blocks until healthy) ----
if [ "$GATE_FAIL" = "0" ]; then
  echo "R367_FUSEDTOPK_VERDICT GREEN GATE_FAIL=0 $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R367_NEXT: the close-out (pull, redaction pass, bank, freeze chain, PR -- the r365 + r366 evidence together) -- then P7.5 (the PLE host-offload leg)"
else
  echo "R367_FUSEDTOPK_VERDICT RED GATE_FAIL=$GATE_FAIL $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R367_NEXT: read $D/serve.log + $D/boot.txt + $D/fused_kernel_lines.txt, fix boot-loud, re-leg"
fi
