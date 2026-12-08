#!/bin/bash
# r383_mtp_k3_ab.sh -- the P7.7 MTP k=3 SERVE leg (RUN 2): the first
# Intel-GPU boot of the qwen4 DRAFT (Qwen4ExpMTP, the in-tree
# radiance-donor implementation) end-to-end -- boot + face + ACCEPTANCE
# measured, on the UNCHANGED p74i image (vllm-arc:v0.30.0-b70-p74i, the
# r377a build) + the r383-v2 serve build (SERVE_MD5
# 3039353f870d7912c489d1ee00357833 = the r372 build + the ONE
# default-identical delta: the ARC_SPEC_INDEX_SHARE knob,
# r383_serve_delta.py, +882 bytes, the r372 bytes backed up at
# serve_arc_b70.sh.r372bak md5 e344f6fa...).
#
# THE RUN-1 RECORD (bank p77_r383_mtpk3 on the rig, preserved verbatim;
# this run banks separately at p77_r383_mtpk3_run2): run 1 proved the
# SPEC CORE LIVE -- cell A booted health-200, the composed CLI JSON in
# the args echo (all 4 fields incl. index_share True), the EngineCore
# SpeculativeConfig echo, the battery 3x PROMPT_OK coherent, and THE
# FIRST INTEL DRAFT ACCEPTANCE (mean 2.41-2.62, Accepted 31-68 per
# window, first-position rate 0.833-0.875) -- but the leg went RED on:
#   (a) MY delta's set -u bug -- the knob line was a bare
#       $ARC_SPEC_INDEX_SHARE reference; the serve script runs set -u
#       and never defaults the var, so every knob-UNSET boot died at
#       line 788 `unbound variable` -- cell B never launched. The proof
#       harness sourced the region posture-less, so every proof passed
#       while the live script was fatal. THE LAW (now in the delta +
#       selftest): the proof harness must replicate the TARGET's shell
#       posture. The v2 knob line is the ${ARC_SPEC_INDEX_SHARE:-}
#       form; the v2 proofs + selftest run set -u with the knob absent.
#   (b) MY gate-class errors, all fixed in THIS runner from run 1's
#       RECORDED bytes: the drafter-load surface is NOT the wheel's
#       "Loading drafter model..." -- it is the fork's own resolution
#       line `Resolved architecture: Qwen4ExpMTP` (model.py:692) plus
#       `Overriding draft model max model len from 1048576 to 262144`
#       (speculative.py:1651); the wheel-proposer "Detected MTP model.
#       Sharing ..." lines are NOT in this path (the fork draft wires
#       its own embed/lm_head); the spec posture renders attention
#       block size 1152 (NOT the champion's 1088 -- the draft's
#       full-attention layer reshapes the page geometry) + `Padding
#       mamba page size by 2.86%`; the measured pool is 323,205 tokens
#       (Available KV cache memory 1.97 GiB -- the draft + speculator
#       state consume the budget; the run-1 400k floor was unevidenced).
#
# THE RUNG (plan P7.7; the r382 pre-leg survey bank
# results/2026-12-08-p77-r382-mtpsurvey derived EVERY design link from
# recorded values BEFORE this spend):
#   - the recipe command is lawful as-is: the wheel carries
#     index_share_for_mtp_iteration (speculative.py:430,
#     R382_SPEC_HAS_INDEX_SHARE True) and the EXACT recipe shape
#     constructs live at tp=2 (R382_SPEC_BUILT_OK + R382_SPEC_INDEX_SHARE
#     True); the staged checkpoint's config.json carries ZERO
#     index_share keys (the r353 capture) -- the recipe's `true` is a
#     REAL CLI override, hence the serve-script delta (the knob above).
#   - the draft resolves through THIS FORK's own registered class:
#     checkpoint qwen4_moe -> the fork's config adapter -> qwen4_exp
#     (R382_TARGET_MODEL_TYPE) -> the wheel's mtp branch :832-850 ->
#     qwen4_exp_mtp + architectures ['Qwen4ExpMTP'] = registered to
#     vllm_gaudi.xpu.qwen4.mtp:Qwen4ExpMTP (register_model; the P7.2
#     radiance-donor draft ALREADY IN-TREE -- zero fork edits).
#   - the draft weights are ALL in the FP8 checkpoint (1565 mtp
#     tensors; 1541 mlp [256 experts x 6, BLOCK-FP8 -- 768 scales =
#     256 x 3 projections, the SAME checkpoint posture as the target] +
#     9 self_attn [WITH the QSA indexer] + 4+4 HC + 7 mtp-level; the
#     NON-expert draft modules BF16 via the 20 mtp modules_to_not_convert
#     entries; no shared_head tensors, lm_head BF16 tie False -- the
#     draft head loads from the main lm_head through the wheel's share).
#   - the champion env posture composes UNCHANGED (the r370-established
#     fp8 main-KV + the r372-established fp8 idx + the PLE tier +
#     mamba_cache_mode 'align' the donor mtp.py constraint -- the serve
#     script passes --mamba-cache-mode=align unconditionally at :878).
#   - the W13 draft-quant axis is a MEASURED decision: this leg runs
#     the draft AS-LOADED (experts block-fp8, non-experts bf16) and
#     ACCEPTANCE IS THE ARBITER (the k-precision law; a draft-side arm
#     only ever runs if acceptance demands it).
#
# THE BOOT-LINE GATES are derived from RECORDED bytes (never guessed;
# run 1 corrected the surface from its own measured log): the DRAFT-LOAD
# proof is the fork's own resolution line "Resolved architecture:
# Qwen4ExpMTP" (model.py:692) + "Overriding draft model max model len
# from 1048576 to 262144" (speculative.py:1651) -- the wheel's
# gpu_model_runner "Loading drafter model..." and the proposer share
# lines are NOT in this path (the fork draft builds inline; all four
# wheel-form lines recorded 0 in run 1, banked as expected-absent);
# speculative.py:1362 the k>1
# warning "Enabling num_speculative_tokens > 1 will run"; the
# api_utils.py:273 non-default args echo carries the RAW CLI JSON
# ('speculative_config': {'method': 'mtp', 'num_speculative_tokens': 3,
# 'draft_sample_method': 'probabilistic', 'index_share_for_mtp_iteration':
# True} -- the composed posture: the qwen4 recipe's index_share field ON
# TOP of the P6.17-certified probabilistic draft-sampling, the serve
# script's own default posture); the EngineCore echo carries
# speculative_config=SpeculativeConfig(method='mtp', ...,
# num_spec_tokens=3) (the repr is HARDCODED to 3 fields at
# speculative.py:1952-1966 -- index_share does NOT appear there, the
# args echo is the knob's boot proof).
#
# THE ACCEPTANCE RECORD (the rung's own gate): the wheel's
# v1/spec_decode/metrics.py:121-128 "SpecDecoding metrics: Mean
# acceptance length: %.2f, ... Per-position acceptance rate: <k
# values>, Avg Draft acceptance rate: %.1f%%" (the periodic stats
# logger; fires only once drafts exist). GATED: the line EXISTS with
# Accepted > 0 (a never-accepting draft = a wiring defect) and the
# per-position count == 3 (k=3). RECORDED (never gated, the first Intel
# measurement): the mean acceptance length + the 3 rates + the Avg
# Draft % -- the A/B axis every later spec rung tunes.
#
# THE EXPECTED-ABSENT records (derived from the FORK's own bytes,
# banked with counts, never gated): "Shared target model lm_head with
# MTP shared_head.head." (the fork's draft layers carry NO shared_head
# module -- the mtp.py remap handles checkpoint names, the module tree
# has none) + "Detected MTP model with topk_indices_buffer." (no
# model-level topk_indices_buffer in the fork's Qwen4Exp -- the buffer
# lives on attention/indexer modules only). If either FIRES it is a
# finding recorded in the bank, not a failure.
#
#   CELL A (the rung's cell): the FP8 CHECKPOINT champion model
#     (/models/qwen4-35b-a3b-fp8, the SAME model the champion identity
#     cell runs -- NO staging leg, the draft is IN the checkpoint) +
#     ARC_SPEC=3 ARC_SPEC_INDEX_SHARE=1 + the champion KV/idx/PLE axes.
#     ARC_QUANT/ARC_QUANTCFG UNSET (the checkpoint-native fp8; the
#     r380/r381 online-quant menu is a DIFFERENT lane -- the champion
#     identity gates ZERO Quantized lines here too).
#   CELL B (the champion-identity cell): the EXACT champion posture,
#     ARC_SPEC=0, the knob UNSET -- the DEFAULT-IDENTICAL law: the
#     r383 delta must disturb NOTHING when the knob is absent. The
#     pool band >= 500,000 (expected ~= 574,619, the EIGHTH
#     consecutive exact reproduction: r372/r375/r376/r377-run1/r377a/
#     r380/r381) + the EngineCore echo speculative_config=None + ZERO
#     drafter lines. This cell is the delta's own proof.
#   The A-vs-B pool delta is the SPEC MEMORY COST record (the draft
#     weights + the draft's KV layer share); the temp-0 cross-cell diff
#     is the RECORD (the probabilistic draft sampling changes the
#     sampled path -- divergence EXPECTED, never a gate; the r369 law).
#
# Gates (GATE_FAIL is a count; R383_MTPK3_VERDICT GREEN = zero):
#   R383_MANIFEST_OK      the p74i manifest quartet + the installed
#                         FORM pins (the r381 set verbatim: the idx-dtype
#                         record + the layerlog + the flag-contract pair)
#   R383_SERVESCRIPT_OK   the r383 build (44a3d84f...) + the knob block
#                         present + the r372 backup on disk
#   R383_NLAYERS_OK       the checkpoint's text_config.
#                         num_hidden_layers == 40 (host python3)
#   R383_MTPCFG_OK        the checkpoint's mtp layer count == 1 (the
#                         draft's ground truth, host python3)
#   R383_PLESTORE_OK      the champion store at the byte-exact sizes
#   R383_A_*              cell A: the launch echo spec=3 + the champion
#                         bootA forms (P7/KNOBS/SKIN) + health-200 +
#                         the champion axes (compile NONE, dtype bf16,
#                         kv fp8 echo+store, ZERO main-KV records,
#                         mamba float16 + the SPEC-posture geometry
#                         (block 1152 + the 2.86% padding -- run 1's
#                         recorded form; the champion's 1088 is the
#                         SPEC-OFF geometry), the 15 GiB tier, idx fp8
#                         record+env+envwarn, topk fused, ZERO
#                         Quantized lines) + THE SPEC GATES (args echo
#                         4-field, EngineCore echo, the draft
#                         resolution Qwen4ExpMTP + the draft max-len
#                         override, the k>1 warning)
#                         + pool band >= 250,000 (run 1 MEASURED
#                         323,205 -- the spec memory cost recorded,
#                         never the exact gate) + the 3-prompt
#                         battery + THE ACCEPTANCE GATE (the metrics
#                         line + Accepted>0 + per-position count 3)
#   R383_B_*              cell B: the champion identity (qcfg EMPTY +
#                         spec=0 echo + EngineCore speculative_config=None
#                         + ZERO drafter lines + ZERO SpecDecoding lines +
#                         the pool band >= 500,000 [expected ~= 574,619,
#                         the EIGHTH] + the battery 3x + the champion
#                         axis set)
#   R383_RAM_OK/KHEALTH   zero oom/kill + zero kernel-fault dmesg
#   R383_W14_RESTORE_OK   the trap restore reached HEALTH_OK/GEN_OK or
#                         ALREADY_HEALTHY
# Banked evidence (no gate, the record): the draft-load window (the boot
# lines around "Loading drafter model..."), the expected-absent counts
# (shared_head.head + topk_indices_buffer), the NOTE (spec+eager
# non-champion combo -- allowed for this isolation leg; the graph lane
# is a LATER leg: the draft-cache-hash factor :635-639 means the
# graph/compile cache keys on index_share), the FULL SpecDecoding
# metrics lines, the A-vs-B pool delta + per-prompt temp-0 diff
# (ab_compare.txt), the KV pool lines for BOTH cells, the idx records,
# the process-environ captures, the RAM trio + docker stats, the full
# serve logs docker-cp'd to the bank dir.
#
# W14 discipline: docker stop radiance-test before the leg (it owns
# host port 8000 -- the W14-owns-port-8000 law: gate health on
# /v1/models IDENTITY, never /health alone); the EXIT trap restores
# W14 via the CLEAN recipe (r262_w14_restore.sh). Foreign containers
# (radiance-test, vxk-arc3-builder, litellm-proxy) are never killed.
#
# Launch (NO staging step -- the draft is IN the checkpoint, the PLE
# store is the champion's own; ship + launch in SEPARATE ssh calls,
# md5-verified ship; pre-mkdir the bank dir BEFORE the launch -- the
# rig-window launch law):
#   ssh rig: md5sum /root/build/r383_mtp_k3_ab.sh  # verify the ship
#   ssh rig: md5sum /root/build/serve_arc_b70.sh   # SERVE_MD5 44a3d84f
#   ssh rig: mkdir -p /root/build/p77_r383_mtpk3
#   ssh rig: nohup setsid bash /root/build/r383_mtp_k3_ab.sh \
#     > /root/build/p77_r383_mtpk3/leg.log 2>&1 &
set -uo pipefail
R=/root/build
IMG=vllm-arc:v0.30.0-b70-p74i
CNAME=arc-p74i
MODELM=/models/qwen4-35b-a3b-fp8
SERVED=qwen4-35b-a3b-fp8
PLE=/pleoffload_q4a3b
CACHE_GB=15
D=$R/p77_r383_mtpk3_run2   # RUN 2's bank (run 1's record preserved
                      # verbatim at p77_r383_mtpk3; the r382 survey
                      # bank is a separate dir, preserved verbatim)
GATE_FAIL=0
SERVE_MD5=3039353f870d7912c489d1ee00357833   # the r383-v2 build (r372 +
                      # the default-identical ARC_SPEC_INDEX_SHARE
                      # delta, the ${:-} set -u-safe form)
SERVE_BAK_MD5=e344f6fa95a20a626416155eab87a0bf  # the r372 backup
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
  # measurement; identity is never a gate). On cell A every generation
  # rides the DRAFT end-to-end (spec on every request).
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

# ---- preflight ----
echo "R383_MTPK3_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG cellA=$MODELM+ARC_SPEC=3+ARC_SPEC_INDEX_SHARE=1 cellB=$MODELM(champion,spec=0,knob-unset) kv=fp8_e4m3 idx=fp8 bank=$D (the P7.7 MTP k=3 SERVE leg -- the r382-survey-derived posture, the draft IN the checkpoint, zero fork edits, zero staging)"
KM=$(kmark); echo "kernel_mark=$KM"
free -g > "$D/ram_before.txt" 2>/dev/null || true

docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74i_fork_sha=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74i_fork_sha=$PIN" \
  || { echo "R383_MANIFEST_STALE (no p74i_fork_sha=$PIN -- the r377a flag-fix content commit)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74i_built_by=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74i_built_by=r377a" \
  || { echo "R383_NOT_THE_R377A_BUILD"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74i_parent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74i_parent=p74h_fork_sha=$PARENT" \
  || { echo "R383_PARENT_PIN_MISMATCH (need the p74h parent pin 1a6b9123)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74i_grandparent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74i_grandparent=p74g_fork_sha=$GRAND" \
  || { echo "R383_GRANDPARENT_PIN_MISMATCH (need the p74g grandparent pin 7c6bdf08)"; exit 1; }
# the installed FORM pins this lane DEPENDS ON (the r363b law: the leg
# re-proves its own dependencies on the installed bytes -- the SAME
# r381 set: the draft loads through the SAME idx/QSA machinery)
IDXN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^                \"QSA indexer cache: raw_key=bfloat16 compressed=%s source=%s\",$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/indexer_qsa.py' 2>/dev/null)
IDXN=$(echo "${IDXN:-IDX_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$IDXN" = "1" ] \
  || { echo "R383_IDXDTYPE_FORM_STALE (installed indexer_qsa.py record-message count='$IDXN' != 1 -- the image is not the r372 idx-dtype build; byte-form keys are indentation-anchored, the r363b law)"; exit 1; }
TLOGN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^        logger.info($" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/offload/ple_nvme.py' 2>/dev/null)
TLOGN=$(echo "${TLOGN:-PLEF_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$TLOGN" = "1" ] \
  || { echo "R383_LAYERLOG_FORM_STALE (installed ple_nvme.py logger.info count='$TLOGN' != 1 -- the image is not the r369 layer-voice build; byte-form keys are indentation-anchored, the r363b law)"; exit 1; }
FLAGV4N=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^            self.mx_v4 = self.kv_cache_dtype in (\"mxk8v4\", \"mxfp4\")$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/qsa.py' 2>/dev/null)
FLAGV4N=$(echo "${FLAGV4N:-QSA_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$FLAGV4N" = "1" ] \
  || { echo "R383_FLAGCONTRACT_FORM_STALE (installed qsa.py in-tuple mx_v4 derivation count='$FLAGV4N' != 1 -- the image is NOT the r377a fix build)"; exit 1; }
OLDDV4N=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^            self.mx_v4 = self.kv_cache_dtype == \"mxk8v4\"$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/qsa.py' 2>/dev/null)
OLDDV4N=$(echo "${OLDDV4N:-0}" | head -1 | tr -d '[:space:]')
[ "$OLDDV4N" = "0" ] \
  || { echo "R383_P74H_BYTES_REFUSED (installed qsa.py carries the p74h narrow derivation count='$OLDDV4N' -- refusing BEFORE any boot, the r376a stale-image precedent)"; exit 1; }
echo "R383_MANIFEST_OK (p74i @ $PIN, the r377a build, p74h parent, p74g grandparent; the lane's own installed-byte dependencies re-proven: the idx-dtype record + the layerlog + the FIXED flag-contract derivation [the p74h narrow line GONE])"

# ---- the r383-v2 serve build: the r372 bytes + the ONE default-identical
# delta (the ARC_SPEC_INDEX_SHARE knob, the ${:-} set -u-safe form) --
# the delta's own proofs ran at apply time (r383_serve_delta.py: the
# set -u posture proof + default-identity at every lawful combo + the
# recipe-exact knob-on form + inert-at-0 + bash -n); here the PIN + the
# knob-block presence (the ${:-} FORM byte-checked -- run 1's defect was
# a bare $VAR line that passed a posture-less pin) + the r372 backup ----
RM=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1)
[ "${RM:-x}" = "$SERVE_MD5" ] \
  || { echo "R383_SERVESCRIPT_REFUSED (rig=$RM want=$SERVE_MD5 -- the r383-v2 build = the r372 bytes + the ARC_SPEC_INDEX_SHARE delta, the \${:-} form; re-run r383_serve_delta.py from the .r372bak restore if the build drifted)"; exit 1; }
KNOBN=$(grep -c 'SPEC_INDEX_FLAG=""' $R/serve_arc_b70.sh 2>/dev/null || true)
KNOBN=$(echo "${KNOBN:-0}" | head -1)
[ "$KNOBN" = "1" ] \
  || { echo "R383_SERVESCRIPT_REFUSED (the SPEC_INDEX_FLAG block count='$KNOBN' != 1 -- the pinned md5 without the knob bytes is impossible; the script drifted)"; exit 1; }
KNOBSAFE=$(grep -Fc 'if [ "${ARC_SPEC_INDEX_SHARE:-}" = "1" ]; then' $R/serve_arc_b70.sh 2>/dev/null || true)
KNOBSAFE=$(echo "${KNOBSAFE:-0}" | head -1)
[ "$KNOBSAFE" = "1" ] \
  || { echo "R383_SERVESCRIPT_REFUSED (the knob condition is NOT the \${ARC_SPEC_INDEX_SHARE:-} form (count='$KNOBSAFE' != 1) -- run 1's set -u death class; refusing BEFORE any boot)"; exit 1; }
BAKM=$(md5sum $R/serve_arc_b70.sh.r372bak 2>/dev/null | cut -d' ' -f1)
[ "${BAKM:-x}" = "$SERVE_BAK_MD5" ] \
  || { echo "R383_SERVESCRIPT_BAK_REFUSED (the r372 backup md5='$BAKM' != $SERVE_BAK_MD5 -- the restore path must stay byte-exact)"; exit 1; }
echo "R383_SERVESCRIPT_OK ($SERVE_MD5 = the r372 build + the default-identical ARC_SPEC_INDEX_SHARE delta [+882 bytes, the \${:-} set -u-safe form, the knob-block FORM byte-checked]; the r372 bytes restorable byte-exact from serve_arc_b70.sh.r372bak @ $SERVE_BAK_MD5)"

# ---- the staged-config derivations (the r379 HOST-PROBE law:
# stdlib-only parses run under the HOST python3, never inside the arc
# image's .pth torch auto-import) ----
[ -f "$MODELM/config.json" ] \
  || { echo "R383_NLAYERS_REFUSED (the champion checkpoint's config.json absent at $MODELM)"; exit 1; }
NL=$(python3 -c 'import json
c = json.load(open("'"$MODELM"'/config.json"))
t = c.get("text_config") or c
print(t["num_hidden_layers"])' 2>&1 | tail -1)
case "$NL" in
  ''|*[!0-9]*) echo "R383_NLAYERS_REFUSED (the derivation failed: '$NL' -- the config parse must yield a positive integer before any boot)"; exit 1;;
esac
[ "$NL" = "40" ] \
  || { echo "R383_NLAYERS_REFUSED (num_hidden_layers='$NL' != 40 -- the r354 parse record pins the released checkpoint's text layer count at 40)"; exit 1; }
echo "R383_NLAYERS_OK (the checkpoint's text_config.num_hidden_layers=$NL, host python3, the r379 law)"
MTPN=$(python3 -c 'import json
c = json.load(open("'"$MODELM"'/config.json"))
t = c.get("text_config") or c
m = t.get("mtp") or {}
v = t.get("mtp_num_hidden_layers", m.get("num_hidden_layers", "ABSENT"))
print(v)' 2>&1 | tail -1)
[ "$MTPN" = "1" ] \
  || { echo "R383_MTPCFG_REFUSED (the mtp layer derivation='$MTPN' != 1 -- the r382 survey recorded the composite config's mtp block at text_config.mtp.num_hidden_layers=1, the draft's ground truth; a different value means the draft posture changed)"; exit 1; }
echo "R383_MTPCFG_OK (the checkpoint's mtp layer count=1 -- the 1-layer draft, the r382 weights census ground truth: 1565 mtp tensors = 1541 mlp + 9 self_attn + 4+4 HC + 7 mtp-level)"
[ -f "$MODELM/model.safetensors.index.json" ] \
  || { echo "R383_CHAMPION_MODEL_REFUSED ($MODELM absent -- the champion model both cells run)"; exit 1; }

# ---- the PLE store (the champion's own, both cells) ----
TB=$(stat -c %s "$PLE/ple_ngram.int6" 2>/dev/null || echo -n)
SB=$(stat -c %s "$PLE/ple_ngram.scales.f16" 2>/dev/null || echo -n)
[ "$TB" = "$INT6_BYTES" ] && [ "$SB" = "$SCALES_BYTES" ] \
  || { echo "R383_PLESTORE_REFUSED (the champion store at $PLE: int6 '${TB:-absent}' scales '${SB:-absent}' -- run the r358b staging first)"; exit 1; }
echo "R383_PLESTORE_OK ($PLE: int6 $TB B + scales $SB B -- the champion store, BOTH cells' own pairing)"

if docker ps --format '{{.Names}}' | grep -q '^arc-'; then
  echo "R383_REFUSED (an arc leg is already live -- never a second leg)"; exit 1
fi

# ---- W14 stop (owns host port 8000; stopped, never killed) ----
docker stop radiance-test
echo "R383_W14_STOPPED $(date -u +%H:%M:%SZ)"

# ===================== CELL A: the champion model + MTP k=3 + index_share =====================
# The champion posture UNCHANGED (text-only, TRUE eager, the fp8
# main-KV + idx-fp8 champion KV axes, the fused topk, the 15 GiB
# whole-table PLE tier, the champion store) + the rung's spec posture:
# ARC_SPEC=3 (the recipe depth) + ARC_SPEC_INDEX_SHARE=1 (the recipe's
# field -- the r383 serve delta) -- the CLI JSON composes to
# {"method":"mtp","num_speculative_tokens":3,"draft_sample_method":
# "probabilistic","index_share_for_mtp_iteration":true} (the P6.17
# certified draft-sampling posture + the qwen4 recipe's index-share).
# ARC_QUANT/ARC_QUANTCFG UNSET: the checkpoint-native fp8 (the draft's
# experts arrive block-fp8 IN the checkpoint, the r382 census).
env ARC_IMAGE=$IMG ARC_NAME=$CNAME \
    ARC_MODEL=$MODELM ARC_SERVED=$SERVED \
    ARC_TEXTONLY=1 ARC_SPEC=3 ARC_SPEC_INDEX_SHARE=1 ARC_GRAPH=0 ARC_LMC=0 \
    ARC_PLE_NVME=$PLE \
    ARC_PLE_CACHE_GB=$CACHE_GB \
    ARC_QSA_FUSED=1 \
    ARC_INDEXER_KV_DTYPE=fp8 \
    ARC_KVDTYPE=fp8_e4m3 \
    bash $R/serve_arc_b70.sh > "$D/bootA.txt" 2>&1
grep -q "ARC_SERVE_P7 textonly=1 compile=none topk=fused plecache=15g idxdtype=fp8" "$D/bootA.txt" \
  || { echo "R383_A_IDXD_BOOT: FAIL (the P7 line does not show idxdtype=fp8 -- the champion idx posture lost)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_P7 textonly=1 compile=none topk=fused plecache=15g idxdtype=fp8" "$D/bootA.txt" \
  && echo "R383_A_IDXD_BOOT_OK (bootA: idxdtype=fp8 -- the champion idx-fp8 posture resolved at the serve layer)"
grep -q "ARC_SERVE_KNOBS dtype=<config-driven> kvdtype=fp8_e4m3" "$D/bootA.txt" \
  || { echo "R383_A_KVD_BOOT: FAIL (the KNOBS line does not show kvdtype=fp8_e4m3 -- the champion main-KV posture lost)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_KNOBS dtype=<config-driven> kvdtype=fp8_e4m3" "$D/bootA.txt" \
  && echo "R383_A_KVD_BOOT_OK (bootA: kvdtype=fp8_e4m3 -- the champion main-KV posture; this leg's axis is the DRAFT, never the KV)"
grep -q "ARC_SERVE_LAUNCHED .*spec=3 gmu=" "$D/bootA.txt" \
  || { echo "R383_A_SPEC_LAUNCH: FAIL (the launch echo does not show spec=3 -- the MTP depth did not resolve at the serve layer)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED .*spec=3 gmu=" "$D/bootA.txt" \
  && echo "R383_A_SPEC_LAUNCH_OK (bootA: the launch echo spec=3 -- the MTP k=3 posture)"
grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven> qcfg= graph=0" "$D/bootA.txt" \
  || { echo "R383_A_QCFG_BOOT: FAIL (the launch echo does not show the UNSET quant posture on the spec cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven> qcfg= graph=0" "$D/bootA.txt" \
  && echo "R383_A_QCFG_BOOT_OK (bootA: qcfg EMPTY + graph=0 -- the checkpoint-native quant + TRUE eager, the champion axes)"
grep -q "ARC_SERVE_SKIN family=qwen4 tmpl=<native> rp=<none> tp=<none>" "$D/bootA.txt" \
  || { echo "R383_A_SKIN: FAIL (the resolved skin is not the qwen4 checkpoint-native posture)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_P7 textonly=1" "$D/bootA.txt" \
  || { echo "R383_A_SKIN: FAIL (ARC_SERVE_P7 textonly=1 missing)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED" "$D/bootA.txt" \
  || { echo "R383_A_LAUNCH: FAIL (no launch echo -- serve script died pre-launch)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -qE "FATAL: ARC_TEMPLATE|FATAL: ARC_RPARSER|FATAL: ARC_TPARSER" "$D/bootA.txt" \
  && { echo "R383_A_SKIN: FAIL (a skin guard fired on the lawful posture)"; GATE_FAIL=$((GATE_FAIL+1)); }
if grep -q "ARC_SERVE_SKIN family=qwen4" "$D/bootA.txt"; then echo "R383_A_SKIN_OK"; else echo "R383_A_SKIN: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); fi
if grep -q "ARC_SERVE_LAUNCHED .*model=$MODELM" "$D/bootA.txt"; then
  echo "R383_A_MODEL_OK (the launch echo carries the champion FP8 checkpoint dir)"
else
  echo "R383_A_MODEL: FAIL (the launch echo does not carry $MODELM)"; GATE_FAIL=$((GATE_FAIL+1))
fi
grep -n "NOTE: ARC_SPEC=3 with ARC_GRAPH=0" "$D/bootA.txt" > "$D/spec_eager_note.txt" 2>/dev/null || true
grep -q "NOTE: ARC_SPEC=3 with ARC_GRAPH=0" "$D/bootA.txt" \
  && echo "R383_A_EAGER_NOTE (the spec+eager NOTE recorded -- the isolation posture this leg runs; the graph lane is a LATER leg: the draft-cache-hash factor :635-639 keys the graph cache on index_share)" \
  || echo "R383_A_EAGER_NOTE_ABSENT (the serve script's spec+eager NOTE did not print -- the serve build drifted; the SERVESCRIPT pin above already proved otherwise, recorded)"

# ---- cell A boot wait ----
if boot_wait "cellA_mtp_k3_indexshare"; then
  echo "R383_A_BOOT_OK (cell A health-200 -- the champion + the 1-layer draft boot; a failure mode here is boot-loud: the draft weights are IN the checkpoint [the r382 census: 1565 mtp tensors], the wheel resolves ['Qwen4ExpMTP'] through the fork's own registered class, the config-adapter chain was proven live at r382) $(date -u +%H:%M:%SZ)"
else
  echo "R383_A_BOOT: FAIL (cell A did not reach health -- read $D/bootA.txt + the serve.log traceback class: the draft resolution chain [checkpoint qwen4_moe -> the fork adapter -> qwen4_exp -> the wheel mtp branch :832-850 -> qwen4_exp_mtp] was proven live at r382, so a death here is a NEW defect class to record honestly) $(date -u +%H:%M:%SZ)"; GATE_FAIL=$((GATE_FAIL+1))
fi
free -g > "$D/ram_after_bootA.txt" 2>/dev/null || true

if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED"; then
  echo "R383_A_IDENTITY_OK ($SERVED)"
else
  echo "R383_A_IDENTITY: FAIL (no served name on /v1/models)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- cell A THE SPEC GATES (the wheel's own recorded boot surfaces;
# every form byte-derived, never guessed) ----
ARGS4=0
for pat in "'speculative_config': {'method': 'mtp'" \
           "'num_speculative_tokens': 3" \
           "'draft_sample_method': 'probabilistic'" \
           "'index_share_for_mtp_iteration': True"; do
  if [ "$(gcount "$pat")" -ge 1 ]; then ARGS4=$((ARGS4+1)); fi
done
echo "spec_args_echo_fields=$ARGS4/4" | tee -a "$D/markers.txt"
if [ "$ARGS4" = "4" ]; then
  echo "R383_A_ARGS_SPEC_OK (the api_utils non-default args echo carries the composed CLI JSON: method mtp + num_speculative_tokens 3 + draft_sample_method probabilistic + index_share_for_mtp_iteration True -- THE KNOB'S BOOT PROOF; the SpeculativeConfig repr is hardcoded to 3 fields at :1952-1966, this echo is where the field is visible)"
else
  echo "R383_A_ARGS_SPEC: FAIL ($ARGS4/4 of the composed-posture fields in the args echo -- read $D/serve.log; a missing index_share field means the delta knob never reached the CLI)"; GATE_FAIL=$((GATE_FAIL+1))
fi
ECSP=$(gcount "speculative_config=SpeculativeConfig(method='mtp'")
ECNP=$(gcount "num_spec_tokens=3")
if [ "${ECSP:-0}" -ge 1 ] && [ "${ECNP:-0}" -ge 1 ]; then
  echo "R383_A_ECHO_SPEC_OK (the EngineCore echo: speculative_config=SpeculativeConfig(method='mtp', ...) x$ECSP + num_spec_tokens=3 x$ECNP -- the config object the engine constructed)"
else
  echo "R383_A_ECHO_SPEC: FAIL (EngineCore echo spec-config lines='$ECSP' npredict='$ECNP')"; GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- THE DRAFT-LOAD GATES (run 1's RECORDED surface -- the wheel's
# "Loading drafter model..." + the proposer share lines are NOT in this
# path: the draft builds INLINE through the fork's own registered
# class; the true forms are the resolution line + the max-len override;
# the run-1 bank p77_r383_mtpk3 holds the 0-count records for the
# wheel-form lines, both derived-absent) ----
DRES=$(gcount "Resolved architecture: Qwen4ExpMTP")
TRES=$(gcount "Resolved architecture: Qwen4MoeForConditionalGeneration")
docker exec $CNAME grep -n -B3 -A8 "Resolved architecture: Qwen4" /root/serve_full.log > "$D/draftload_window_cellA.txt" 2>/dev/null || true
docker exec $CNAME grep -n -B2 -A4 "Overriding draft model max model len" /root/serve_full.log >> "$D/draftload_window_cellA.txt" 2>/dev/null || true
echo "draft_resolution: draft=Qwen4ExpMTP:$DRES target=Qwen4MoeForConditionalGeneration:$TRES (run 1 recorded 1 and 1 -- one resolution line each)" | tee -a "$D/markers.txt"
if [ "${DRES:-0}" = "1" ] && [ "${TRES:-0}" -ge 1 ]; then
  echo "R383_A_DRAFTRES_OK (the fork's own model.py:692 resolution: the TARGET resolved Qwen4MoeForConditionalGeneration x$TRES + the DRAFT resolved Qwen4ExpMTP x$DRES -- the chain live: checkpoint qwen4_moe -> the fork adapter -> qwen4_exp -> the wheel mtp branch -> qwen4_exp_mtp; the draft-load window banked at draftload_window_cellA.txt)"
else
  echo "R383_A_DRAFTRES: FAIL (draft-resolution='$DRES' target-resolution='$TRES' -- the draft did not resolve through the fork's registered class; read $D/draftload_window_cellA.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
DLEN=$(gcount "Overriding draft model max model len from 1048576 to 262144")
[ "${DLEN:-0}" -ge 1 ] \
  && echo "R383_A_DRAFTLEN_OK (speculative.py:1651 x$DLEN -- the draft model's own config clamped to the engine's maxlen; the draft config object the wheel built)" \
  || { echo "R383_A_DRAFTLEN: FAIL (draft max-len override lines='$DLEN' -- the draft config was never constructed)"; GATE_FAIL=$((GATE_FAIL+1)); }
DLW=$(gcount "Loading drafter model")
SHE=$(gcount "Detected MTP model. Sharing target model embedding weights")
SHL=$(gcount "Detected MTP model. Sharing target model lm_head weights")
echo "expected_absent_records: wheel_drafter_line=$DLW share_embed=$SHE share_lm_head=$SHL shared_head_head=$(gcount "Shared target model lm_head with MTP shared_head.head.") topk_indices_buffer=$(gcount "Detected MTP model with topk_indices_buffer.") (run 1 measured ALL ZERO -- the wheel-form lines are not in the fork-draft path: the draft builds inline, wires its own embed/lm_head, and carries no shared_head module or model-level topk buffer; any nonzero is a finding banked, never a failure)" | tee -a "$D/markers.txt"
KW=$(gcount "Enabling num_speculative_tokens > 1 will run")
[ "${KW:-0}" -ge 1 ] \
  && echo "R383_A_KWARN_OK (the wheel's k>1 warning x$KW -- speculative.py:1362, informational: k=3 runs 3 forwards on the 1-layer draft, the acceptance measurement decides the posture)" \
  || { echo "R383_A_KWARN: FAIL (the k>1 warning absent -- the spec config the engine built is not k>1)"; GATE_FAIL=$((GATE_FAIL+1)); }

# the spec-posture RECORD lines (run 1's recorded bytes, banked with
# counts, never gated): the draft-KV-group warning + the multi-step
# fastpath fallback -- both are perf-relevant records for the later
# graph/compile lane, not defects
DKW=$(gcount "is enabled but no KV cache group could be identified as the draft model's")
FBO=$(gcount "Fused multi-step draft decode is not supported")
echo "spec_posture_records: draft_kv_group_warn=$DKW multistep_fallback=$FBO (run 1 recorded 1 and 1: kv_cache_utils.py:2206 cannot identify a separate draft KV group in the hybrid layout, and speculator.py:120 falls back from fused multi-step draft decode to per-step metadata rebuild on the QWEN4_EXP_EXP_QSA_STATE backend -- the graph lane's own axis)" | tee -a "$D/markers.txt"

# ---- cell A serve.log posture gates (the champion axes ride) ----
CNONE=$(gcount "CompilationMode.NONE")
[ "${CNONE:-0}" -ge 1 ] \
  || { echo "R383_A_COMPILE: FAIL (no CompilationMode.NONE in serve.log)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${CNONE:-0}" -ge 1 ] && echo "R383_A_COMPILE_OK (serve.log: CompilationMode.NONE -- TRUE eager)"

DBF=$(gcount "dtype=torch.bfloat16")
[ "${DBF:-0}" -ge 1 ] \
  || { echo "R383_A_DTYPE: FAIL (no dtype=torch.bfloat16 in serve.log -- the champion engine dtype lost)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${DBF:-0}" -ge 1 ] && echo "R383_A_DTYPE_OK (serve.log: dtype=torch.bfloat16 x$DBF -- the checkpoint-native engine dtype)"

KVEA=$(gcount "kv_cache_dtype=fp8_e4m3")
[ "${KVEA:-0}" -ge 1 ] \
  || { echo "R383_A_KVD_ECHO: FAIL (no kv_cache_dtype=fp8_e4m3 in serve.log -- the champion KV posture did not reach the engine config)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${KVEA:-0}" -ge 1 ] && echo "R383_A_KVD_ECHO_OK (serve.log: kv_cache_dtype=fp8_e4m3 x$KVEA -- the champion main-KV posture on the spec cell)"

KVSA=$(gcount "Using fp8_e4m3 data type to store kv cache")
[ "${KVSA:-0}" -ge 1 ] \
  || { echo "R383_A_KVD_STORE: FAIL (no fp8 store line in cell A serve.log -- the champion KV resolve path lost)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${KVSA:-0}" -ge 1 ] && echo "R383_A_KVD_STORE_OK (serve.log: the fp8 store line x$KVSA -- the standard resolve path, the champion KV posture)"
MXTOTA=$(gcount "QSA main-KV cache:")
[ "${MXTOTA:-0}" = "0" ] \
  || { echo "R383_A_MXOFF: FAIL ($MXTOTA 'QSA main-KV cache:' records on the fp8-KV cell -- the MX branch ran where it must not)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${MXTOTA:-0}" = "0" ] && echo "R383_A_MXOFF_OK (serve.log: ZERO main-KV records -- the MX branch is OFF, this lane's KV is the champion fp8)"

QTA=$(gcount "Quantized .* layers of types:")
echo "quantlines_cellA: total_lines=$QTA (must be 0 -- the champion is checkpoint-native quant; the draft's block-fp8 experts arrive IN the checkpoint, an ONLINE-quant record on this cell means the quant overlay leaked)" | tee -a "$D/markers.txt"
if [ "${QTA:-0}" = "0" ]; then
  echo "R383_A_QUANTOFF_OK (serve.log: ZERO Quantized lines -- the checkpoint-native fp8, spec changes NOTHING about the quant posture)"
else
  echo "R383_A_QUANTOFF: FAIL ($QTA 'Quantized ...' lines on the spec cell -- read $D/serve.log)"; GATE_FAIL=$((GATE_FAIL+1))
fi

MSD=$(gcount "mamba_ssm_cache_dtype': 'float16'")
MSB=$(gcount "Setting attention block size to 1152 tokens")
MSP=$(gcount "Padding mamba page size by 2.86%")
if [ "${MSD:-0}" -ge 1 ] && [ "${MSB:-0}" -ge 2 ] && [ "${MSP:-0}" -ge 2 ]; then
  echo "R383_A_MAMBA_OK (serve.log: mamba dtype x$MSD + the SPEC-posture geometry: block size 1152 x$MSB + the 2.86% padding x$MSP [run 1's recorded form -- the champion's 1088 is the SPEC-OFF geometry; the draft's full-attention layer reshapes the page math to 1152]; --mamba-cache-mode=align unconditional at :878, the donor mtp.py constraint satisfied)"
else
  echo "R383_A_MAMBA: FAIL (mamba dtype echo='$MSD' 1152-lines='$MSB' padding-lines='$MSP' -- run 1 recorded 1/2/2; a deviation is a real geometry finding, fix the gate from the recorded value in the re-leg)"; GATE_FAIL=$((GATE_FAIL+1))
fi

TLG=$(gcount "cache_pages=3932160")
TLB=$(gcount "cache_pages=2097152")
if [ "${TLG:-0}" -ge 1 ] && [ "${TLB:-0}" = "0" ]; then
  echo "R383_A_LAYERLOG_OK (serve.log: the 15 GiB tier x$TLG + zero 8 GB defaults)"
else
  echo "R383_A_LAYERLOG: FAIL (tier lines='$TLG' default lines='$TLB')"; GATE_FAIL=$((GATE_FAIL+1))
fi
docker exec $CNAME grep -m2 -n "PLE paged tier:" /root/serve_full.log > "$D/ple_tierlog_linesA.txt" 2>/dev/null || true

# ---- the idx-fp8 champion record rides ----
IDXA=$(gcount "QSA indexer cache: raw_key=bfloat16 compressed=float8_e4m3fn source=fp8")
IDXAD=$(gcount "QSA indexer cache: raw_key=bfloat16 compressed=bfloat16 source=auto")
idx_record_capture "$D" "$D/idx_records_cellA.txt"
echo "idx_records_cellA: fp8_lines=$IDXA auto_lines=$IDXAD" | tee -a "$D/markers.txt"
if [ "${IDXA:-0}" -ge 1 ] && [ "${IDXAD:-0}" = "0" ]; then
  echo "R383_A_IDXD_RECORD_OK (the champion idx posture: $IDXA construction(s) resolved compressed=float8_e4m3fn source=fp8, zero resolved the bf16 default -- the draft self_attn carries the QSA indexer, the r382 census)"
else
  echo "R383_A_IDXD_RECORD: FAIL (fp8 records='$IDXA' default records='$IDXAD' -- the champion idx-fp8 posture did not hold on the spec cell; read $D/idx_records_cellA.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- the serve process environ carries the champion idx env ----
docker exec $CNAME bash -c 'for p in $( (pgrep -f "vllm serve"; pgrep -f EngineCore) | sort -un ); do c=$(cat /proc/$p/comm 2>/dev/null); [ "$c" = bash ] && continue; echo "== pid $p comm=$c"; tr "\0" "\n" < /proc/$p/environ | grep -E "^(VLLM_QSA_INDEXER_KV_DTYPE|VLLM_PLE_CACHE_GB|IEXP_QSA_FUSED_TOPK)="; done' \
  > "$D/process_idx_env.txt" 2>&1 || true
cat "$D/process_idx_env.txt"
if grep -q "^VLLM_QSA_INDEXER_KV_DTYPE=fp8$" "$D/process_idx_env.txt"; then
  echo "R383_A_IDXD_ENV_OK (the serve PROCESS environ carries VLLM_QSA_INDEXER_KV_DTYPE=fp8 -- the champion posture rode the spec cell)"
else
  echo "R383_A_IDXD_ENV: FAIL (the serve process environ lacks the idx-dtype env; read $D/process_idx_env.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
IDXW=$(gcount "Unknown vLLM environment variable detected: VLLM_QSA_INDEXER_KV_DTYPE")
[ "${IDXW:-0}" -ge 1 ] \
  || { echo "R383_A_IDXD_ENVWARN: FAIL (no envs.py VLLM_QSA_INDEXER_KV_DTYPE warning in serve.log -- the serve process never saw the knob env)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${IDXW:-0}" -ge 1 ] && echo "R383_A_IDXD_ENVWARN_OK (serve.log envs.py warning x$IDXW)"

docker cp $CNAME:/root/serve_full.log "$D/serve.log" >/dev/null 2>&1 || \
  docker exec $CNAME cat /root/serve_full.log > "$D/serve.log" 2>/dev/null || true
echo "== cell A KV pool arithmetic (bank) =="
kv_pool_capture "$D/serve.log" "$D/kv_pool_cellA.txt"
TOKA=$(kv_tokens "$D/serve.log")
echo "kv_tokens_cellA=${TOKA:-absent} (run 1 MEASURED 323,205 -- the spec-posture pool; the mechanism recorded: Available KV cache memory 1.97 GiB, the draft [bf16 non-experts + block-fp8 experts + its own vocab-wide lm_head] + the speculator state consume the budget; the champion identity cell B measures its own ~574,619 -- the A/B delta is the SPEC MEMORY COST record)" | tee -a "$D/markers.txt"
if [ -n "${TOKA:-}" ] && [ "$TOKA" -ge 250000 ]; then
  echo "R383_A_POOL_OK (cell A: $TOKA tokens >= the 250,000 floor [run 1 measured 323,205; the floor is the honest band under it, never a threshold to tune]; the spec memory cost recorded at the A/B delta below)"
elif [ -n "${TOKA:-}" ]; then
  echo "R383_A_POOL: FAIL (cell A: $TOKA tokens < 250,000 -- run 1 measured 323,205, so this is a REAL capacity regression beyond the recorded spec cost, not a gate artifact; read $D/kv_pool_cellA.txt)"; GATE_FAIL=$((GATE_FAIL+1))
else
  echo "R383_A_POOL: FAIL (no XPU KV cache size line in cell A serve.log -- the wheel's page byte math never ran; read $D/kv_pool_cellA.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- cell A generations (the e2e arbiter: real temp-0 generations
# THROUGH the draft+verify path end-to-end; the battery gates the
# standing minimal-coherence bar; the deeper acceptance question is the
# gate below) ----
text_battery "$D" "$SERVED"
cp "$D/probe.out" "$D/probe_cellA.out" 2>/dev/null || true
cp "$D/probe.sha256" "$D/probe_cellA.sha256" 2>/dev/null || true

# ---- THE RUNG'S OWN GATE: the ACCEPTANCE record (the wheel's
# v1/spec_decode/metrics.py:121-128 periodic line; fires only once
# drafts exist -- the battery guaranteed drafts on every request) ----
sleep 20
docker exec $CNAME grep -n "SpecDecoding metrics:" /root/serve_full.log > "$D/spec_metrics_cellA.txt" 2>/dev/null || true
docker cp $CNAME:/root/serve_full.log "$D/serve.log" >/dev/null 2>&1 || true
grep -n "SpecDecoding metrics:" "$D/serve.log" >> "$D/spec_metrics_cellA.txt" 2>/dev/null || true
sort -u -o "$D/spec_metrics_cellA.txt" "$D/spec_metrics_cellA.txt"
cat "$D/spec_metrics_cellA.txt"
ACCPARSE=$(python3 -c '
import re, sys
lines = open(sys.argv[1], encoding="utf-8", errors="replace").read().strip().splitlines()
last = lines[-1] if lines else ""
m = re.search(r"Per-position acceptance rate: (.*?), Avg Draft acceptance rate: ([0-9.]+)%", last)
rates = [x for x in ((m.group(1).split(", ") if m else [])) if x]
ma = re.search(r"Mean acceptance length: ([0-9.]+)", last)
ac = re.search(r"Accepted: (\d+) tokens", last)
dr = re.search(r"Drafted: (\d+) tokens", last)
print("R383_A_ACCEPT_PARSE lines={} mean_len={} rates_n={} accepted={} drafted={} avg_pct={}".format(
    len(lines), ma.group(1) if ma else "NA", len(rates), ac.group(1) if ac else "NA",
    dr.group(1) if dr else "NA", m.group(2) if m else "NA"))
' "$D/spec_metrics_cellA.txt" 2>&1 | tail -1)
echo "$ACCPARSE" | tee -a "$D/markers.txt"
ACLN=$(echo "$ACCPARSE" | grep -o "lines=[0-9]*" | cut -d= -f2)
ACAC=$(echo "$ACCPARSE" | grep -o "accepted=[0-9]*" | cut -d= -f2)
ACRN=$(echo "$ACCPARSE" | grep -o "rates_n=[0-9]*" | cut -d= -f2)
if [ -n "${ACLN:-}" ] && [ "$ACLN" -ge 1 ] && [ -n "${ACAC:-}" ] && [ "$ACAC" -gt 0 ] && [ "${ACRN:-x}" = "3" ]; then
  echo "R383_A_ACCEPT_OK (THE FIRST INTEL-GPU qwen4 DRAFT MEASUREMENT: the wheel's SpecDecoding line fired with Accepted=$ACAC tokens > 0 and $ACRN per-position rates (== k=3) -- the draft VERIFIES, the wiring is live end-to-end; the recorded numbers [$ACCPARSE] are the A/B axis every later spec rung tunes, never a threshold gate this leg)"
else
  echo "R383_A_ACCEPT: FAIL (the acceptance record is absent or vacuous: lines='${ACLN:-absent}' accepted='${ACAC:-absent}' rates_n='${ACRN:-absent}' -- a never-accepting draft or a missing metrics line is a WIRING DEFECT class, read $D/spec_metrics_cellA.txt + $D/serve.log)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- the fused-selection gate (rides along) ----
FUSEDN=$(gcount "_qsa_topk_expand")
echo "R383_A_FUSED_KERNEL_LINES=${FUSEDN:-0} (expect >= 1 -- the r367 champion selection rides along)" | tee -a "$D/markers.txt"
docker exec $CNAME grep -m6 -n "_qsa_topk_expand" /root/serve_full.log > "$D/fused_kernel_lines.txt" 2>/dev/null || true
cat "$D/fused_kernel_lines.txt"
if [ "${FUSEDN:-0}" -ge 1 ]; then
  echo "R383_A_TOPK_FUSED_OK (serve.log: ${FUSEDN} _qsa_topk_expand lines -- the fused selection stays live under the spec path)"
else
  echo "R383_A_TOPK_FUSED: FAIL (zero _qsa_topk_expand lines -- the fused path never ran)"; GATE_FAIL=$((GATE_FAIL+1))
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
grep -n "Loading drafter model" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "draftload_absent" >> "$D/wiring_evidence.txt"
grep -n "Detected MTP model" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "mtp_share_absent" >> "$D/wiring_evidence.txt"
grep -n "speculative_config" "$D/serve.log" | head -6 >> "$D/wiring_evidence.txt" 2>/dev/null || true
cat "$D/wiring_evidence.txt"

# ===================== CELL B: the champion-identity cell =====================
echo "R383_CELLB_BEGIN (the FP8-checkpoint champion, ARC_SPEC=0, the knob UNSET -- the DEFAULT-IDENTICAL LAW: the r383 delta must disturb NOTHING when the knob is absent; the pool expected ~= 574,619, the EIGHTH consecutive exact reproduction [r372/r375/r376/r377-run1/r377a/r380/r381])"
docker rm -f $CNAME >/dev/null 2>&1
docker stats --no-stream $CNAME > "$D/ctr_stats_cellA.txt" 2>/dev/null || true
free -g > "$D/ram_between_cells.txt" 2>/dev/null || true
env ARC_IMAGE=$IMG ARC_NAME=$CNAME \
    ARC_MODEL=$MODELM ARC_SERVED=$SERVED \
    ARC_TEXTONLY=1 ARC_SPEC=0 ARC_GRAPH=0 ARC_LMC=0 \
    ARC_PLE_NVME=$PLE \
    ARC_PLE_CACHE_GB=$CACHE_GB \
    ARC_QSA_FUSED=1 \
    ARC_INDEXER_KV_DTYPE=fp8 \
    ARC_KVDTYPE=fp8_e4m3 \
    bash $R/serve_arc_b70.sh > "$D/bootB.txt" 2>&1
grep -q "ARC_SERVE_P7 textonly=1 compile=none topk=fused plecache=15g idxdtype=fp8" "$D/bootB.txt" \
  || { echo "R383_B_IDXD: FAIL (the P7 line does not show idxdtype=fp8)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_P7 textonly=1 compile=none topk=fused plecache=15g idxdtype=fp8" "$D/bootB.txt" \
  && echo "R383_B_IDXD_BOOT_OK (bootB: idxdtype=fp8 -- the champion idx posture resolved)"
grep -q "ARC_SERVE_KNOBS dtype=<config-driven> kvdtype=fp8_e4m3" "$D/bootB.txt" \
  || { echo "R383_B_KVD: FAIL (the KNOBS line does not show kvdtype=fp8_e4m3 -- the champion main-KV posture lost)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_KNOBS dtype=<config-driven> kvdtype=fp8_e4m3" "$D/bootB.txt" \
  && echo "R383_B_KVD_BOOT_OK (bootB: kvdtype=fp8_e4m3 -- the fp8 champion identity)"
grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven> qcfg= graph=0 spec=0 gmu=" "$D/bootB.txt" \
  || { echo "R383_B_LAUNCH_ECHO: FAIL (the launch echo does not show the spec=0 champion form with qcfg EMPTY)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven> qcfg= graph=0 spec=0 gmu=" "$D/bootB.txt" \
  && echo "R383_B_LAUNCH_ECHO_OK (bootB: spec=0 + qcfg EMPTY -- the champion posture, the delta inert when the knob is absent)"
grep -q "ARC_SERVE_LAUNCHED" "$D/bootB.txt" \
  || { echo "R383_B_LAUNCH: FAIL (no launch echo on the champion cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_SKIN family=qwen4" "$D/bootB.txt" \
  || { echo "R383_B_SKIN: FAIL (the champion cell lost the qwen4 skin)"; GATE_FAIL=$((GATE_FAIL+1)); }

if boot_wait "cellB_fp8champion_spec0"; then
  echo "R383_B_BOOT_OK (cell B health-200 -- the champion boots undisturbed by the delta) $(date -u +%H:%M:%SZ)"
else
  echo "R383_B_BOOT: FAIL (cell B did not reach health -- the champion path broke; read $D/bootB.txt) $(date -u +%H:%M:%SZ)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED"; then
  echo "R383_B_IDENTITY_OK"
else
  echo "R383_B_IDENTITY: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi
docker cp $CNAME:/root/serve_full.log "$D/serveB.log" >/dev/null 2>&1 || \
  docker exec $CNAME cat /root/serve_full.log > "$D/serveB.log" 2>/dev/null || true

# ---- THE DEFAULT-IDENTICAL GATES (the delta's own proof at the
# champion identity): spec OFF everywhere the wheel records it ----
ECB=$(grep -c "speculative_config=None" "$D/serveB.log" 2>/dev/null || true)
ECB=$(echo "${ECB:-0}" | head -1)
if [ "${ECB:-0}" -ge 1 ]; then
  echo "R383_B_SPECOFF_OK (serveB: EngineCore echo speculative_config=None x$ECB -- the 0.30 form, spec absent at the engine)"
else
  echo "R383_B_SPECOFF: FAIL (no speculative_config=None in the EngineCore echo -- read $D/serveB.log)"; GATE_FAIL=$((GATE_FAIL+1))
fi
DLB=$(grep -c "Loading drafter model" "$D/serveB.log" 2>/dev/null || true)
DLB=$(echo "${DLB:-0}" | head -1)
SDB=$(grep -c "SpecDecoding metrics:" "$D/serveB.log" 2>/dev/null || true)
SDB=$(echo "${SDB:-0}" | head -1)
echo "cellB_spec_records: drafter_lines=$DLB spec_metrics_lines=$SDB (both must be 0)" | tee -a "$D/markers.txt"
if [ "${DLB:-0}" = "0" ] && [ "${SDB:-0}" = "0" ]; then
  echo "R383_B_NOSPEC_OK (serveB: ZERO drafter-load lines + ZERO SpecDecoding lines -- the champion identity carries no spec machinery)"
else
  echo "R383_B_NOSPEC: FAIL (drafter='$DLB' spec_metrics='$SDB' on the champion cell -- the spec overlay leaked into the identity cell)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# the champion-identity gates: the fp8 config echo + the fp8 store line
# + ZERO main-KV records + ZERO Quantized lines (the checkpoint-native
# quant; the r381 identity form)
KVEB=$(grep -c "kv_cache_dtype=fp8_e4m3" "$D/serveB.log" 2>/dev/null || true)
KVEB=$(echo "${KVEB:-0}" | head -1)
if [ "${KVEB:-0}" -ge 1 ]; then
  echo "R383_B_KVD_ECHO_OK (serveB: kv_cache_dtype=fp8_e4m3 x$KVEB -- the r370 champion main-KV posture)"
else
  echo "R383_B_KVD_ECHO: FAIL (no kv_cache_dtype=fp8_e4m3 in serveB.log)"; GATE_FAIL=$((GATE_FAIL+1))
fi
KVS=$(grep -c "Using fp8_e4m3 data type to store kv cache" "$D/serveB.log" 2>/dev/null || true)
KVS=$(echo "${KVS:-0}" | head -1)
if [ "${KVS:-0}" -ge 1 ]; then
  echo "R383_B_KVD_STORE_OK (serveB: the main-KV fp8 store line x$KVS -- the standard resolve path the champion rides)"
else
  echo "R383_B_KVD_STORE: FAIL (no fp8 store line in serveB.log -- the champion identity lost)"; GATE_FAIL=$((GATE_FAIL+1))
fi
MXB=$(grep -c "QSA main-KV cache:" "$D/serveB.log" 2>/dev/null || true)
MXB=$(echo "${MXB:-0}" | head -1)
echo "mx_records_cellB: total_lines=$MXB (must be 0)" | tee -a "$D/markers.txt"
if [ "${MXB:-0}" = "0" ]; then
  echo "R383_B_MXOFF_OK (serveB: ZERO main-KV records)"
else
  echo "R383_B_MXOFF: FAIL ($MXB 'QSA main-KV cache:' records on the fp8 cell -- read $D/serveB.log)"; GATE_FAIL=$((GATE_FAIL+1))
fi
QTB=$(grep -c "Quantized .* layers of types:" "$D/serveB.log" 2>/dev/null || true)
QTB=$(echo "${QTB:-0}" | head -1)
echo "quantlines_cellB: total_lines=$QTB (must be 0 -- the champion is checkpoint-native quant)" | tee -a "$D/markers.txt"
if [ "${QTB:-0}" = "0" ]; then
  echo "R383_B_QUANTOFF_OK (serveB: ZERO Quantized lines -- the identity cell carries no online quantization)"
else
  echo "R383_B_QUANTOFF: FAIL ($QTB 'Quantized ...' lines on the champion cell -- read $D/serveB.log)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# the champion idx record rides identically
IDXB=$(grep -c "QSA indexer cache: raw_key=bfloat16 compressed=float8_e4m3fn source=fp8" "$D/serveB.log" 2>/dev/null || true)
IDXB=$(echo "${IDXB:-0}" | head -1)
grep -n "QSA indexer cache:" "$D/serveB.log" > "$D/idx_records_cellB.txt" 2>/dev/null || true
cat "$D/idx_records_cellB.txt"
echo "idx_records_cellB: fp8_lines=$IDXB" | tee -a "$D/markers.txt"
if [ "${IDXB:-0}" -ge 1 ]; then
  echo "R383_B_IDXD_OK (serveB: $IDXB fp8 idx construction(s) -- the champion idx posture reproduced)"
else
  echo "R383_B_IDXD: FAIL (no fp8 idx records in serveB.log)"; GATE_FAIL=$((GATE_FAIL+1))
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
  echo "R383_B_ENV_OK ($PIDSEEN serve/EngineCore processes censused, the idx env present -- the champion posture rode cell B too)"
else
  echo "R383_B_ENV: FAIL (census pids='$PIDSEEN' idx_env_lines='$IDXENVB' -- vacuous census or the idx env missing; read $D/process_idx_envB.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# the champion axes re-proven on the identity cell (mamba dtype + block
# size + the 15 GiB tier)
MSDB=$(grep -c "mamba_ssm_cache_dtype': 'float16'" "$D/serveB.log" 2>/dev/null || true)
MSBB=$(grep -c "Setting attention block size to 1088" "$D/serveB.log" 2>/dev/null || true)
if [ "${MSDB:-0}" -ge 1 ] && [ "${MSBB:-0}" -ge 1 ]; then
  echo "R383_B_MAMBA_OK (serveB: mamba dtype x$MSDB + block-size lines x$MSBB)"
else
  echo "R383_B_MAMBA: FAIL (mamba dtype='$MSDB' block-size='$MSBB')"; GATE_FAIL=$((GATE_FAIL+1))
fi
TLGB=$(grep -c "cache_pages=3932160" "$D/serveB.log" 2>/dev/null || true)
TLBB=$(grep -c "cache_pages=2097152" "$D/serveB.log" 2>/dev/null || true)
if [ "${TLGB:-0}" -ge 1 ] && [ "${TLBB:-0}" = "0" ]; then
  echo "R383_B_LAYERLOG_OK (serveB: the 15 GiB tier x$TLGB + zero 8 GB defaults)"
else
  echo "R383_B_LAYERLOG: FAIL (tier='$TLGB' default='$TLBB')"; GATE_FAIL=$((GATE_FAIL+1))
fi

echo "== cell B KV pool arithmetic (bank -- the champion-identity evidence) =="
kv_pool_capture "$D/serveB.log" "$D/kv_pool_cellB.txt"
TOKB=$(kv_tokens "$D/serveB.log")
echo "kv_tokens_cellB=${TOKB:-absent} (expected ~= 574,619 -- the r372 cell-A reproduction the r375, r376, r377-run1, r377a, r380, AND r381 cells reproduced EXACTLY, the SEVENTH consecutive; this leg's cell B is the EIGHTH)" | tee -a "$D/markers.txt"
if [ -n "${TOKB:-}" ] && [ "$TOKB" -ge 500000 ]; then
  echo "R383_B_POOL_OK (cell B: $TOKB tokens >= the 500,000 band; expected ~= 574,619 -- the pool is the identity base, THE DELTA'S OWN DEFAULT-IDENTITY PROOF at the champion arithmetic)"
elif [ -n "${TOKB:-}" ]; then
  echo "R383_B_POOL: FAIL (cell B: $TOKB tokens < 500,000 -- the champion identity lost capacity; the delta disturbed the default path: read serve_arc_b70.sh.r372bak and reconcile)"; GATE_FAIL=$((GATE_FAIL+1))
else
  echo "R383_B_POOL: FAIL (no XPU KV cache size line in cell B serve.log)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# the champion cell battery: MUST generate (a broken champion path = a
# leg failure, not a measurement)
text_battery "$D" "$SERVED"
cp "$D/probe.out" "$D/probe_cellB.out" 2>/dev/null || true
cp "$D/probe.sha256" "$D/probe_cellB.sha256" 2>/dev/null || true
PNB=$(grep -c PROMPT_OK "$D/probe_cellB.out" 2>/dev/null || true)
if [ "${PNB:-0}" = "3" ]; then
  echo "R383_B_TEXT_OK (3x PROMPT_OK on the champion cell)"
else
  echo "R383_B_TEXT: FAIL (PROMPT_OK count='$PNB' on the champion cell -- the fp8 path cannot generate)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- the A/B comparison record (identity is a RECORD, never a gate:
# the probabilistic draft sampling changes the sampled path, so temp-0
# cross-cell divergence is EXPECTED; the acceptance numbers are the
# A/B axis the later spec rungs tune; the r369 law) ----
if [ -s "$D/probe_cellB.out" ]; then
  {
    echo "== MTP k=3 A/B temp-0 comparison (champion+spec vs the champion identity), 3 prompts =="
    diff <(grep "^PROMPT_FULL" "$D/probe_cellA.out") <(grep "^PROMPT_FULL" "$D/probe_cellB.out") \
      && echo "COMPARE: BYTE-IDENTICAL generations on all 3 prompts (the draft+verify path reproduced the identity outputs exactly on this battery)" \
      || echo "COMPARE: DIVERGED (see the diff above -- the per-prompt spec-vs-identity divergence record, EXPECTED from the probabilistic draft sampling; the P7.8 faces measure the quality properly)"
    echo "kv_tokens cellA(champion+mtpk3+index_share)=${TOKA:-absent} cellB(champion_identity)=${TOKB:-absent}"
    if [ -n "${TOKA:-}" ] && [ -n "${TOKB:-}" ]; then
      echo "ab_pool_delta=$((TOKA - TOKB)) tokens (cell A minus cell B -- the MEASURED spec memory cost: the draft weights [block-fp8 experts + bf16 non-experts, the 1565-tensor census] + the draft's full-attention KV layer share; the champion baseline 574,619)"
    fi
    echo "acceptance_record_cellA: $ACCPARSE"
  } > "$D/ab_compare.txt" 2>&1
  cat "$D/ab_compare.txt"
fi
[ -n "${TOKA:-}" ] && [ -n "${TOKB:-}" ] \
  && echo "ab_pool_delta=$((TOKA - TOKB)) tokens (A=$TOKA champion+mtpk3 vs B=$TOKB champion_identity; the spec memory cost record)" | tee -a "$D/markers.txt"

docker rm -f $CNAME >/dev/null 2>&1
free -g > "$D/ram_after.txt" 2>/dev/null || true

TB=$(grep -c "Traceback (most recent call last)" "$D/serve.log" 2>/dev/null || true)
TB=$(echo "${TB:-0}" | head -1)
[ "$TB" = "0" ] || { echo "R383_A_TRACEBACK: FAIL ($TB in cell A serve.log -- a traceback on the spec cell is a draft-wiring defect class or a NEW finding; read $D/serve.log)"; GATE_FAIL=$((GATE_FAIL+1)); }
TBB=$(grep -c "Traceback (most recent call last)" "$D/serveB.log" 2>/dev/null || true)
TBB=$(echo "${TBB:-0}" | head -1)
[ "$TBB" = "0" ] || { echo "R383_B_TRACEBACK: FAIL ($TBB in cell B serveB.log)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- the RAM-budget gate ----
dmesg 2>/dev/null | awk -v t0="$KM" \
  '{ s = $1; gsub(/[][]/, "", s); if ((s + 0) >= (t0 + 0)) print }' \
  | grep -iE "out of memory|oom-kill|oom_reaper|killed process" \
  > "$D/oom_scan.txt" || true
OOMN=$(wc -l < "$D/oom_scan.txt")
echo "oom_lines=$OOMN" >> "$D/markers.txt" 2>/dev/null || true
echo "RAM: oom_lines=$OOMN"
if [ "$OOMN" = "0" ]; then
  echo "R383_RAM_OK (zero oom/kill lines at/after the leg mark)"
else
  echo "R383_RAM: FAIL ($OOMN oom/kill lines at/after the leg mark -- read $D/oom_scan.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- kernel health ----
if khealth "$D" "$KM" "mtp_k3_ab"; then
  echo "R383_KHEALTH_OK"
else
  echo "R383_KHEALTH: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- verdict (the EXIT trap restores W14 -- r262 blocks until healthy) ----
if [ "$GATE_FAIL" = "0" ]; then
  echo "R383_MTPK3_VERDICT GREEN GATE_FAIL=0 CELL_A=champion_mtpk3_indexshare_tokens_${TOKA:-NA}_accepted_${ACAC:-NA} CELL_B=champion_identity_tokens_${TOKB:-NA}$( [ -n "${TOKA:-}" ] && [ -n "${TOKB:-}" ] && echo _pool_delta_$((TOKA - TOKB)) ) $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R383_NEXT: the GREEN close-out (pull, bank, VERDICT + SHA256SUMS + born-redaction [the serve logs carry the mq_connect_ip class] + the docs re-tells [CHANGELOG P7.7 + STATUS-arc + the three history rows + both evidence-total claim sites] + the r342/r346/r347/r348 freeze chain + instruments + the banking PR) -- THE FIRST INTEL-GPU qwen4 MTP BOOT LANDED (the draft through the fork's own Qwen4ExpMTP, the recipe's index-share knob, the acceptance record banked); the deep analysis then measures the acceptance numbers against the dense lane's record and decides the W13 draft-quant axis, then P7.7b LMCache"
else
  echo "R383_MTPK3_VERDICT RED GATE_FAIL=$GATE_FAIL CELL_A=champion_mtpk3_indexshare_tokens_${TOKA:-NA} CELL_B=champion_identity_tokens_${TOKB:-NA} $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R383_NEXT: read $D/serve.log + $D/serveB.log + $D/bootA.txt + $D/bootB.txt + $D/draftload_window_cellA.txt + $D/spec_metrics_cellA.txt + $D/markers.txt, fix boot-loud, re-leg (the honest record; the r372 bytes restorable at serve_arc_b70.sh.r372bak if the serve build itself is the suspect)"
fi
