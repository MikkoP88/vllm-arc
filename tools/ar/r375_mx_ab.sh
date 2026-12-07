#!/bin/bash
# r375_mx_ab.sh -- the P7.6 MX-KV A/B leg of Qwen4-35B-A3B on the p74f
# candidate image (vllm-arc:v0.30.0-b70-p74f, the r375 build on the
# ad6ce2f1a6a452737664536a888613e0bf30ffec content commit = p74e + the
# 2-file qsa overlay: THE MXFP8 PACKED MAIN-KV MODE) and the UNCHANGED
# r372 serve build (SERVE_MD5 e344f6fa95a20a626416155eab87a0bf --
# ARC_KVDTYPE passes --kv-cache-dtype through verbatim, so mxfp8 needs
# ZERO serve-side edits; the md5 is re-verified on the rig).
#
# r375a (2026-12-07, the gate-pattern fix -- the r372a two-run law): the
# first leg run banked every engine gate GREEN over both cells (the
# mxfp8 construction record x2 ranks, the pool arithmetic 558,891 =
# the 512/528 slot ratio holding, the champion identity 574,619
# EXACT, both batteries coherent, the W14 CLEAN restore) but counted
# the record gate RED on this script's own defect -- the exact-form
# pattern transcribed page_bytes=574464 (the r374 bank's POST-alignment
# page, 1088 x 528) while the engine record truthfully renders the
# CONSTRUCTION-TIME page_bytes=33792 = 64 x 1 x 528 (cache_config
# .block_size still the config default 64 at backend __init__, BEFORE
# the "Setting attention block size to 1088" alignment prints later in
# the boot -- the phase-truth law: gate the engine's true render at
# the record's phase, never a number derived at a different boot
# phase). The engine and the image were correct; the gate arithmetic
# was the only defect (the r372a resolved-dtype class exactly). Fixed
# in place in the committed runner and re-proven over the SAME BANKED
# boot logs -- the boots were never re-run: the recorded values are
# the proof, and the banked first-run RED verdict + the corrected
# re-proof are both kept (never hidden).
#
# WHAT THIS LEG PROVES (plan P7.6(e), the r373 survey + the r374
# mechanism proof landed as WIRING, now the e2e arbiter): the mxfp8
# packed main-KV mode boots, serves, and generates on real weights over
# real pages -- the probe/e2e sign-inversion law: the r374 form probe
# proved the mechanisms on synthetic cells at the REAL QSA geometry
# (D=256, HK=1 kv head/GPU at TP2, HQ=8 GQA 8:1, PAGE=1088; store
# bit-exact vs the mx_quant reference pack, both decoders <=1e-3 of the
# fp32 softmax reference, the wheel's FullAttentionSpec consuming
# state_content_bytes=528 verbatim); THIS leg is the boot-and-face.
# The r369/r370/r372 champion posture rides UNCHANGED (text-only, TRUE
# eager, checkpoint-native quant/dtype, the idx-fp8 compressed indexer
# cache, the fused topk, the 15 GiB whole-table PLE tier) so the ONE
# axis between the cells is the main-KV dtype.
#   CELL A (the rung's cell, ARC_KVDTYPE=mxfp8): the packed mxfp8
#     main-KV posture. THE RUNG'S OWN GATES, from the RECORDED engine
#     lines (the end-to-end telemetry law):
#       - the KNOBS render: ARC_SERVE_KNOBS kvdtype=mxfp8 (the CLI
#         surface reached the engine args -- --kv-cache-dtype mxfp8,
#         the dense MX lane's own menu string),
#       - the construction-time record "QSA main-KV cache:
#         format=mxfp8 slot_bytes=528 page_bytes=33792
#         source=cache_dtype" >= 1 (one logger.info per worker process
#         -- the indexer_qsa.py:221 latch idiom; expected 2, one per TP2
#         rank; the TOTAL "QSA main-KV cache:" line count must equal the
#         exact-form count -- no record of any other format; the full
#         lines BANKED). page_bytes = cache_config.block_size x
#         num_kv_heads x slot_bytes = 64 x 1 x 528 = 33792 at the
#         record's PHASE: the owner gate runs at backend __init__
#         BEFORE kv_cache_utils' attention-block alignment (the
#         "Setting attention block size to 1088" lines print LATER in
#         the boot), so cache_config.block_size still holds the config
#         default 64 -- the CONSTRUCTION-TIME page. The r374 bank's
#         574,464 B/page (1088 x 528) is the POST-alignment page the
#         wheel's pool allocation rides on; both numbers are true pages
#         at their own boot phases, and this gate keys the
#         construction-time one (r375a, the r372a resolved-dtype
#         precedent: gate the engine's true render, never a number
#         derived at a different phase),
#       - the discriminator: ZERO "Using fp8_e4m3 data type to store kv
#         cache" lines (the MX branch skips the standard resolve path
#         the wheel-side print rides on) -- and every "to store kv
#         cache" line the wheel DOES print for mxfp8 is BANKED from
#         the recorded log, never guessed (the recorded-value
#         discipline: whether the wheel prints an mxfp8 store line is
#         read from the boot log, not asserted),
#       - the config echo: kv_cache_dtype=mxfp8 in serve.log,
#       - the pool arithmetic: XPU KV cache size >= 500,000 tokens
#         (expected ~= 557,206 = 574,619 x 512/528 -- the FIDELITY
#         format: the 528 B slot is 1.03125x the fp8 champion's 512 B,
#         so the byte win is NOT the claim at this geometry; the delta
#         is RECORDED, never promised),
#       - the idx-fp8 champion record rides ("QSA indexer cache:
#         raw_key=bfloat16 compressed=float8_e4m3fn source=fp8" >= 1 +
#         zero source=auto + the process environ + the envs.py
#         warning),
#       - the e2e face: the 3-prompt temp-0 battery with logprobs
#         (LP_NAN==0 + LP_N>=1 + 3x PROMPT_OK + P1 Paris) -- THE
#         correctness arbiter for the whole lane: if the MX read
#         mis-addressed the pool the IEXP_QSA_DENSE landmine class
#         (flash_attn_varlen reading packed bytes as values, the r373
#         5b record) or a bad decode/store surfaced as garbage output
#         or nan logprobs here. The dense fast path is UNREACHABLE
#         under MX by construction (the early return precedes the
#         dense branch), and a coherent battery proves the split-K
#         MX_M8 decode end-to-end.
#   CELL B (the champion-identity cell, ARC_KVDTYPE=fp8_e4m3): the
#     r372 cell-A champion posture reproduced on the p74f image -- the
#     2-file qsa overlay must disturb NOTHING when the mode is off.
#     Gates: KNOBS kvdtype=fp8_e4m3 + the config echo + the fp8 store
#     line >= 1 + ZERO "QSA main-KV cache:" records (the MX record
#     prints in the MX branch only -- the mode-off identity half) + the
#     idx-fp8 record + the pool band >= 500,000 (expected ~= 574,619,
#     the r372 cell-A reproduction) + the battery MUST generate + the
#     mamba dtype/block-size + layerlog tier lines (the champion axes
#     re-proven on the new image).
#   The A-vs-B pool delta is MEASURED (expected ~= -17,413 tokens =
#     the 528-vs-512 slot arithmetic); the cross-cell temp-0 generation
#     diff is the RECORD (identity never a gate -- the r369 cross-image
#     law; mxfp8 carries per-32-group E8M0 scales vs fp8's per-layer
#     scales, so divergence is expected and is the quality record the
#     P7.8 faces measure properly).
#
# Gates (GATE_FAIL is a count; R375_MXKV_VERDICT GREEN = zero):
#   R375_MANIFEST_OK     p74f_fork_sha=<PIN> + built_by=r375 + the p74e
#                        parent pin 31925253 + the p74d grandparent pin
#                        0bb0040a + the installed kernel/layerlog/
#                        idxdtype/MX FORM checks
#   R375_SERVESCRIPT_OK  the rig's serve_arc_b70.sh = the r372 build
#                        SERVE_MD5 (the UNCHANGED vehicle)
#   R375_PLE_STORE_OK    the staged int6 store at exact sizes
#   R375_MX_BOOT_OK      bootA shows kvdtype=mxfp8 on the KNOBS line +
#                        idxdtype=fp8 on the P7 line (cell A resolved)
#   R375_MX_RECORD_OK    serve.log: the mxfp8 construction record
#                        (exact form, page_bytes=33792 -- the
#                        construction-time 64 x 1 x 528, pre-alignment)
#                        >= 1 AND total
#                        main-KV records == exact (THE RUNG'S OWN GATE)
#   R375_MX_STORE_OFF_OK zero fp8 store lines on the mxfp8 cell (all
#                        "to store kv cache" lines banked verbatim)
#   R375_MX_ECHO_OK      serve.log: kv_cache_dtype=mxfp8
#   R375_MX_POOL_OK      cell A: XPU KV cache size >= 500,000 tokens
#   R375_IDXD_*          the idx-fp8 champion record + environ + envs.py
#                        warning ride in BOTH cells
#   R375_MAMBA/LAYERLOG/ the champion axes on cell A (mamba dtype
#   TOPK/SKIN/QUANT/     float16 + block size 1088, the 15 GiB tier,
#   DTYPE/COMPILE_OK     topk fused, qwen4 skin, config-driven
#                        quant/dtype, TRUE eager)
#   R375_BOOT/IDENTITY   health-200 + EngineCore alive + /v1/models
#   R375_TEXT_OK         3x PROMPT_OK + LP_NAN 0 + LP_N>=1 + P1 Paris
#   R375_CELLB_*         bootB kvdtype=fp8_e4m3 + the fp8 store line +
#                        ZERO main-KV records + the pool band + the
#                        battery + the champion axes
#   R375_RAM_OK/KHEALTH  zero oom/kill + zero kernel-fault dmesg lines
#   R375_W14_RESTORE_OK  the trap restore reached HEALTH_OK/GEN_OK or
#                        ALREADY_HEALTHY
# Banked evidence (no gate, the record): the MX records for cell A +
# counts, the store-line census for cell A (whatever the wheel prints
# for mxfp8), the idx records for BOTH cells, the KV pool lines for
# BOTH cells (Available KV cache memory / XPU KV cache size / Maximum
# concurrency), the A-vs-B pool delta line, mx_compare.txt (the
# per-prompt temp-0 diff), the process-environ captures, the
# fused-kernel telemetry, the RAM trio + docker stats, the full serve
# logs docker-cp'd to the bank dir.
#
# W14 discipline: docker stop radiance-test before the leg (it owns
# host port 8000 -- the W14-owns-port-8000 law: gate health on
# /v1/models IDENTITY, never /health alone); the EXIT trap restores W14
# via the CLEAN recipe (r262_w14_restore.sh). Foreign containers
# (radiance-test, vxk-arc3-builder, litellm-proxy) are never killed.
#
# Launch (ship + build + launch in SEPARATE ssh calls, md5-verified
# ship -- tools/ar/r375_ship_p74f.sh ships this runner + the build
# runner + the UNCHANGED serve build; run the build runner first and
# wait for R375_DONE):
#   ssh rig: md5sum /root/build/r375_mx_ab.sh    # verify (the ship md5)
#   ssh rig: md5sum /root/build/serve_arc_b70.sh  # SERVE_MD5
#   ssh rig: mkdir -p /root/build/p76_r375_mxkv
#   ssh rig: nohup setsid bash /root/build/r375_mx_ab.sh \
#     > /root/build/p76_r375_mxkv/leg.log 2>&1 &
set -uo pipefail
R=/root/build
IMG=vllm-arc:v0.30.0-b70-p74f
CNAME=arc-p74f
MODEL=/models/qwen4-35b-a3b-fp8
SERVED=qwen4-35b-a3b-fp8
D=$R/p76_r375_mxkv
GATE_FAIL=0
SERVE_MD5=e344f6fa95a20a626416155eab87a0bf   # the r372 build (UNCHANGED this rung)
PIN=ad6ce2f1a6a452737664536a888613e0bf30ffec
PARENT=319252535c2f6f4a91eff7007c81ae550ed03528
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
  # construction-time idx records, BANKED with counts (the
  # recorded-value discipline: the verdict comes from the printed
  # bytes, never from an inferred environ)
  docker exec $CNAME grep -n "QSA indexer cache:" /root/serve_full.log \
    > "$2" 2>/dev/null || true
  cat "$2"
}

mx_record_capture() {  # $1 = leg dir $2 = out file -- the full
  # construction-time MAIN-KV records, BANKED with counts (the rung's
  # own record: the exact mxfp8 form + the total line count so a
  # foreign-format record cannot hide)
  docker exec $CNAME grep -n "QSA main-KV cache:" /root/serve_full.log \
    > "$2" 2>/dev/null || true
  cat "$2"
}

store_lines_capture() {  # $1 = leg dir $2 = out file -- EVERY line the
  # wheel prints about the KV store dtype on the MX cell, BANKED
  # verbatim from the recorded log (never guessed: whether the wheel
  # prints an mxfp8 store line is a recorded fact, and the gate below
  # keys only the fp8-specific literal)
  docker exec $CNAME grep -n "to store kv cache" /root/serve_full.log \
    > "$2" 2>/dev/null || true
  cat "$2"
}

# ---- preflight ----
echo "R375_MXKV_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG model=$MODEL served=$SERVED bank=$D cells=A:mxfp8(ARC_KVDTYPE=mxfp8),B:fp8_champion(ARC_KVDTYPE=fp8_e4m3),both:idxdtype=fp8"
KM=$(kmark); echo "kernel_mark=$KM"
free -g > "$D/ram_before.txt" 2>/dev/null || true

docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74f_fork_sha=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74f_fork_sha=$PIN" \
  || { echo "R375_MANIFEST_STALE (no p74f_fork_sha=$PIN -- the r375 content commit)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74f_built_by=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74f_built_by=r375" \
  || { echo "R375_NOT_THE_R375_BUILD"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74f_parent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74f_parent=p74e_fork_sha=31925253" \
  || { echo "R375_PARENT_PIN_MISMATCH (need the p74e parent pin 31925253)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74f_grandparent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74f_grandparent=p74d_fork_sha=0bb0040a" \
  || { echo "R375_GRANDPARENT_PIN_MISMATCH (need the p74d grandparent pin 0bb0040a)"; exit 1; }
# the in-image kernel-form preflights (the r375 build assert already
# proved them; the leg re-proves cheaply on the INSTALLED bytes -- the
# same byte-form keys, the r363b law)
FORMN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^        if (block >= 0) | (k < complete_blocks):$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/ops/qsa.py' 2>/dev/null)
FORMN=$(echo "${FORMN:-QSA_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$FORMN" = "1" ] \
  || { echo "R375_KERNEL_FORM_STALE (three-region guard count='$FORMN' != 1 -- the installed kernel is not the r366 fix; byte-form keys are indentation-anchored, the r363b law)"; exit 1; }
TLOGN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^        logger.info($" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/offload/ple_nvme.py' 2>/dev/null)
TLOGN=$(echo "${TLOGN:-PLEF_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$TLOGN" = "1" ] \
  || { echo "R375_LAYERLOG_FORM_STALE (installed ple_nvme.py logger.info count='$TLOGN' != 1 -- the image is not the r369 layer-voice build; byte-form keys are indentation-anchored, the r363b law)"; exit 1; }
IDXN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^                \"QSA indexer cache: raw_key=bfloat16 compressed=%s source=%s\",$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/indexer_qsa.py' 2>/dev/null)
IDXN=$(echo "${IDXN:-IDX_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$IDXN" = "1" ] \
  || { echo "R375_IDXDTYPE_FORM_STALE (installed indexer_qsa.py record-message count='$IDXN' != 1 -- the image is not the r372 idx-dtype build; byte-form keys are indentation-anchored, the r363b law)"; exit 1; }
MXTUPN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^QSA_MX_KV_DTYPES = (\"mxfp8\",)$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/qsa.py' 2>/dev/null)
MXTUPN=$(echo "${MXTUPN:-QSA_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$MXTUPN" = "1" ] \
  || { echo "R375_MXTUPLE_FORM_STALE (installed qsa.py QSA_MX_KV_DTYPES count='$MXTUPN' != 1 -- the image is not the r375 MX build; byte-form keys are indentation-anchored, the r363b law)"; exit 1; }
MXRECN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^                    \"QSA main-KV cache: format=%s slot_bytes=%d \"$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/qsa.py' 2>/dev/null)
MXRECN=$(echo "${MXRECN:-QSA_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$MXRECN" = "1" ] \
  || { echo "R375_MXRECORD_FORM_STALE (installed qsa.py main-KV record-message count='$MXRECN' != 1 -- the image is not the r375 MX build; byte-form keys are indentation-anchored, the r363b law)"; exit 1; }
MXKBRN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^        if MX_M8:$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/ops/qsa.py' 2>/dev/null)
MXKBRN=$(echo "${MXKBRN:-QSA_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$MXKBRN" = "1" ] \
  || { echo "R375_MXKERNEL_FORM_STALE (installed ops/qsa.py MX_M8 branch count='$MXKBRN' != 1 -- the image is not the r375 MX build; byte-form keys are indentation-anchored, the r363b law)"; exit 1; }
echo "R375_MANIFEST_OK (p74f @ $PIN, r375 build, p74e parent, p74d grandparent, the r366 kernel fix + the r369 tier record + the r372 idx-dtype record + the r375 MX wiring installed)"

RM=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1)
[ "${RM:-x}" = "$SERVE_MD5" ] \
  || { echo "R375_SERVESCRIPT_REFUSED (rig=$RM want=$SERVE_MD5 -- the UNCHANGED r372 build; a drifted serve script must be reconciled before the leg)"; exit 1; }
echo "R375_SERVESCRIPT_OK ($SERVE_MD5, the r372 build -- UNCHANGED: ARC_KVDTYPE passes --kv-cache-dtype through verbatim)"

# ---- the staged PLE store (the paged posture): refuse a missing or
# wrong-sized store BEFORE anything boots ----
PT=$(stat -c %s "$PLE_DIR/ple_ngram.int6" 2>/dev/null || echo -n)
[ "$PT" = "15360344064" ] \
  || { echo "R375_PLE_STORE_REFUSED (int6 size '${PT:-absent}' != 15360344064 -- run the r358b staging first)"; exit 1; }
PS=$(stat -c %s "$PLE_DIR/ple_ngram.scales.f16" 2>/dev/null || echo -n)
[ "$PS" = "1280028672" ] \
  || { echo "R375_PLE_STORE_REFUSED (scales size '${PS:-absent}' != 1280028672)"; exit 1; }
echo "R375_PLE_STORE_OK ($PLE_DIR: int6 $PT B + scales $PS B; the ${CACHE_GB} GiB whole-table tier rides along)"

if docker ps --format '{{.Names}}' | grep -q '^arc-'; then
  echo "R375_REFUSED (an arc leg is already live -- never a second leg)"; exit 1
fi

# ---- W14 stop (owns host port 8000; stopped, never killed) ----
docker stop radiance-test
echo "R375_W14_STOPPED $(date -u +%H:%M:%SZ)"

# ===================== CELL A: the mxfp8 packed main-KV posture =====================
# The r369/r370/r372 champion posture UNCHANGED + the ONE new axis:
# --kv-cache-dtype mxfp8 (the dense MX lane's own CLI surface; the
# rung's cell).
env ARC_IMAGE=$IMG ARC_NAME=$CNAME \
    ARC_MODEL=$MODEL ARC_SERVED=$SERVED \
    ARC_TEXTONLY=1 ARC_SPEC=0 ARC_GRAPH=0 ARC_LMC=0 \
    ARC_PLE_NVME=$PLE_DIR \
    ARC_PLE_CACHE_GB=$CACHE_GB \
    ARC_QSA_FUSED=1 \
    ARC_INDEXER_KV_DTYPE=fp8 \
    ARC_KVDTYPE=mxfp8 \
    bash $R/serve_arc_b70.sh > "$D/bootA.txt" 2>&1
grep -q "ARC_SERVE_P7 textonly=1 compile=none topk=fused plecache=15g idxdtype=fp8" "$D/bootA.txt" \
  || { echo "R375_IDXD_BOOT: FAIL (the P7 line does not show idxdtype=fp8 -- the champion idx posture lost)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_P7 textonly=1 compile=none topk=fused plecache=15g idxdtype=fp8" "$D/bootA.txt" \
  && echo "R375_IDXD_BOOT_OK (bootA: idxdtype=fp8 -- the champion idx-fp8 posture resolved at the serve layer)"
grep -q "ARC_SERVE_KNOBS dtype=<config-driven> kvdtype=mxfp8" "$D/bootA.txt" \
  || { echo "R375_MX_BOOT: FAIL (the KNOBS line does not show kvdtype=mxfp8 -- the MX selection did not reach the engine args)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_KNOBS dtype=<config-driven> kvdtype=mxfp8" "$D/bootA.txt" \
  && echo "R375_MX_BOOT_OK (bootA: kvdtype=mxfp8 -- the rung's axis resolved at the serve layer, --kv-cache-dtype mxfp8)"
grep -q "ARC_SERVE_SKIN family=qwen4 tmpl=<native> rp=<none> tp=<none>" "$D/bootA.txt" \
  || { echo "R375_SKIN: FAIL (the resolved skin is not the qwen4 checkpoint-native posture)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_P7 textonly=1" "$D/bootA.txt" \
  || { echo "R375_SKIN: FAIL (ARC_SERVE_P7 textonly=1 missing)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED" "$D/bootA.txt" \
  || { echo "R375_LAUNCH: FAIL (no launch echo -- serve script died pre-launch)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -qE "FATAL: ARC_TEMPLATE|FATAL: ARC_RPARSER|FATAL: ARC_TPARSER" "$D/bootA.txt" \
  && { echo "R375_SKIN: FAIL (a skin guard fired on the lawful posture)"; GATE_FAIL=$((GATE_FAIL+1)); }
if grep -q "ARC_SERVE_SKIN family=qwen4" "$D/bootA.txt"; then echo "R375_SKIN_OK"; else echo "R375_SKIN: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); fi
if grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven>" "$D/bootA.txt"; then
  echo "R375_QUANT_OK (the --quantization flag omitted -- checkpoint-native)"
else
  echo "R375_QUANT: FAIL (the launch line does not show quant=<config-driven>)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if grep -q "ARC_SERVE_KNOBS dtype=<config-driven>" "$D/bootA.txt"; then
  echo "R375_DTYPE_OK (bootA: the qwen4 checkpoint-native dtype posture, --dtype omitted)"
else
  echo "R375_DTYPE: FAIL (the ARC_SERVE_KNOBS line does not show dtype=<config-driven>)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- cell A boot wait ----
if boot_wait "cellA_mxfp8"; then
  echo "R375_BOOT_OK (cell A health-200) $(date -u +%H:%M:%SZ)"
else
  echo "R375_BOOT: FAIL (cell A did not reach health -- read $D/bootA.txt for the engine's own refusal: a menu/registration failure would die here) $(date -u +%H:%M:%SZ)"; GATE_FAIL=$((GATE_FAIL+1))
fi
free -g > "$D/ram_after_bootA.txt" 2>/dev/null || true

if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED"; then
  echo "R375_IDENTITY_OK ($SERVED)"
else
  echo "R375_IDENTITY: FAIL (no served name on /v1/models)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- cell A serve.log posture gates (the champion axes ride) ----
CNONE=$(gcount "CompilationMode.NONE")
[ "${CNONE:-0}" -ge 1 ] \
  || { echo "R375_COMPILE: FAIL (no CompilationMode.NONE in serve.log)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${CNONE:-0}" -ge 1 ] && echo "R375_COMPILE_OK (serve.log: CompilationMode.NONE -- TRUE eager)"

DBF=$(gcount "dtype=torch.bfloat16")
[ "${DBF:-0}" -ge 1 ] \
  || { echo "R375_DTYPE: FAIL (no dtype=torch.bfloat16 in serve.log)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${DBF:-0}" -ge 1 ] && echo "R375_DTYPE_OK (serve.log: dtype=torch.bfloat16 -- the checkpoint-native engine dtype)"

MXE=$(gcount "kv_cache_dtype=mxfp8")
[ "${MXE:-0}" -ge 1 ] \
  || { echo "R375_MX_ECHO: FAIL (no kv_cache_dtype=mxfp8 in serve.log -- the engine config did not carry the MX selection)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${MXE:-0}" -ge 1 ] && echo "R375_MX_ECHO_OK (serve.log: kv_cache_dtype=mxfp8 x$MXE -- the engine config carries the MX selection)"

# ---- THE RUNG'S OWN GATE (cell A, from the RECORDED record): the
# construction-time main-KV record must show the mxfp8 packed posture
# in EVERY worker process, and NO record of any other format may
# exist. One record per worker rank (TP2 -> 2; the module-level latch
# keeps it to one per process); the gate holds at >= 1 and BANKS the
# full lines + counts (the recorded-value discipline). page_bytes must
# render 33792 = 64 x 1 x 528 (the CONSTRUCTION-TIME page:
# cache_config.block_size still the config default 64 at backend
# __init__, before the 1088 attention-block alignment prints later in
# the boot -- the r375a phase-truth fix, the r372a resolved-dtype
# precedent; the post-alignment 574,464 B/page is the r374 bank's
# number, a different boot phase; any other rendered number IS a real
# geometry defect) ----
MXA=$(gcount "QSA main-KV cache: format=mxfp8 slot_bytes=528 page_bytes=33792 source=cache_dtype")
MXTOT=$(gcount "QSA main-KV cache:")
mx_record_capture "$D" "$D/mx_records_cellA.txt"
echo "mx_records_cellA: exact_lines=$MXA total_lines=$MXTOT" | tee -a "$D/markers.txt"
if [ "${MXA:-0}" -ge 1 ] && [ "${MXTOT:-0}" = "${MXA:-0}" ]; then
  echo "R375_MX_RECORD_OK (the RECORDED posture: $MXA construction(s) resolved format=mxfp8 slot_bytes=528 page_bytes=33792 source=cache_dtype, total main-KV records=$MXTOT -- no foreign-format record; the engine-side proof of the packed mode, from the layer's own voice, expected x2 TP2 ranks; page_bytes = the construction-time 64 x 1 x 528, pre-alignment)"
else
  echo "R375_MX_RECORD: FAIL (exact='$MXA' total='$MXTOT' -- the recorded main-KV posture does not prove the mxfp8 packed mode at the engine; read $D/mx_records_cellA.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- the store discriminator: the MX branch skips the standard
# resolve path, so the fp8-specific store line must be ABSENT; every
# store line the wheel DOES print is banked verbatim (whether the
# wheel prints an mxfp8 store line is a RECORDED fact, never guessed)
store_lines_capture "$D" "$D/store_lines_cellA.txt"
SFP8=$(gcount "Using fp8_e4m3 data type to store kv cache")
echo "store_lines_cellA: fp8_store_lines=$SFP8 (see $D/store_lines_cellA.txt for the full census)" | tee -a "$D/markers.txt"
if [ "${SFP8:-0}" = "0" ]; then
  echo "R375_MX_STORE_OFF_OK (zero fp8 store lines on the mxfp8 cell -- the packed mode bypassed the standard resolve path; the full store-line census is banked)"
else
  echo "R375_MX_STORE_OFF: FAIL ($SFP8 'Using fp8_e4m3 data type to store kv cache' lines on the mxfp8 cell -- the standard fp8 store path ran alongside or instead of the MX mode; read $D/store_lines_cellA.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

MSD=$(gcount "mamba_ssm_cache_dtype': 'float16'")
MSB=$(gcount "Setting attention block size to 1088")
if [ "${MSD:-0}" -ge 1 ] && [ "${MSB:-0}" -ge 1 ]; then
  echo "R375_MAMBA_DTYPE_OK (serve.log: mamba_ssm_cache_dtype float16 x$MSD + the align block-size lines x$MSB -- the PAGE=1088 geometry the record's page_bytes arithmetic rides on)"
else
  echo "R375_MAMBA_DTYPE: FAIL (mamba dtype echo='$MSD' block-size lines='$MSB')"; GATE_FAIL=$((GATE_FAIL+1))
fi

TLG=$(gcount "cache_pages=3932160")
TLB=$(gcount "cache_pages=2097152")
if [ "${TLG:-0}" -ge 1 ] && [ "${TLB:-0}" = "0" ]; then
  echo "R375_LAYERLOG_OK (serve.log: the 15 GiB tier x$TLG + zero 8 GB defaults -- the r369 engine-side proof rides along)"
else
  echo "R375_LAYERLOG: FAIL (tier lines='$TLG' default lines='$TLB')"; GATE_FAIL=$((GATE_FAIL+1))
fi
docker exec $CNAME grep -m2 -n "PLE paged tier:" /root/serve_full.log > "$D/ple_tierlog_lines.txt" 2>/dev/null || true

# ---- the idx-fp8 champion record rides (the r372 posture both cells
# hold, so the ONE axis is the main-KV dtype) ----
IDXA=$(gcount "QSA indexer cache: raw_key=bfloat16 compressed=float8_e4m3fn source=fp8")
IDXAD=$(gcount "QSA indexer cache: raw_key=bfloat16 compressed=bfloat16 source=auto")
idx_record_capture "$D" "$D/idx_records_cellA.txt"
echo "idx_records_cellA: fp8_lines=$IDXA auto_lines=$IDXAD" | tee -a "$D/markers.txt"
if [ "${IDXA:-0}" -ge 1 ] && [ "${IDXAD:-0}" = "0" ]; then
  echo "R375_IDXD_RECORD_OK (the champion idx posture: $IDXA construction(s) resolved compressed=float8_e4m3fn source=fp8, zero resolved the bf16 default)"
else
  echo "R375_IDXD_RECORD: FAIL (fp8 records='$IDXA' default records='$IDXAD' -- the champion idx-fp8 posture did not hold on the MX cell; read $D/idx_records_cellA.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- the serve process environ carries the champion idx env (the
# front-end half of the r372 posture; the engine-side half is the
# record above) ----
docker exec $CNAME bash -c 'for p in $( (pgrep -f "vllm serve"; pgrep -f EngineCore) | sort -un ); do c=$(cat /proc/$p/comm 2>/dev/null); [ "$c" = bash ] && continue; echo "== pid $p comm=$c"; tr "\0" "\n" < /proc/$p/environ | grep -E "^(VLLM_QSA_INDEXER_KV_DTYPE|VLLM_PLE_CACHE_GB|IEXP_QSA_FUSED_TOPK)="; done' \
  > "$D/process_idx_env.txt" 2>&1 || true
cat "$D/process_idx_env.txt"
if grep -q "^VLLM_QSA_INDEXER_KV_DTYPE=fp8$" "$D/process_idx_env.txt"; then
  echo "R375_IDXD_ENV_OK (the serve PROCESS environ carries VLLM_QSA_INDEXER_KV_DTYPE=fp8 -- the champion idx posture rode the MX cell)"
else
  echo "R375_IDXD_ENV: FAIL (the serve process environ lacks the idx-dtype env -- the champion posture never reached the process; read $D/process_idx_env.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
IDXW=$(gcount "Unknown vLLM environment variable detected: VLLM_QSA_INDEXER_KV_DTYPE")
[ "${IDXW:-0}" -ge 1 ] \
  || { echo "R375_IDXD_ENVWARN: FAIL (no envs.py VLLM_QSA_INDEXER_KV_DTYPE warning in serve.log -- the serve process never saw the knob env)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${IDXW:-0}" -ge 1 ] && echo "R375_IDXD_ENVWARN_OK (serve.log envs.py warning x$IDXW)"

docker cp $CNAME:/root/serve_full.log "$D/serve.log" >/dev/null 2>&1 || \
  docker exec $CNAME cat /root/serve_full.log > "$D/serve.log" 2>/dev/null || true
echo "== cell A KV pool arithmetic (bank) ==" | tee "$D/kv_pool_cellA.txt"
kv_pool_capture "$D/serve.log" "$D/kv_pool_cellA.txt"
TOKA=$(kv_tokens "$D/serve.log")
echo "kv_tokens_cellA=${TOKA:-absent} (expected ~= 557,206 = 574,619 x 512/528 -- the FIDELITY format: the 528 B slot is 1.03125x the fp8 champion's 512 B)" | tee -a "$D/markers.txt"
if [ -n "${TOKA:-}" ] && [ "$TOKA" -ge 500000 ]; then
  echo "R375_MX_POOL_OK (cell A: $TOKA tokens >= the 500,000 regression band; expected ~= 557,206 -- the 528-vs-512 slot arithmetic; the fidelity format's pool cost is the MEASURED record)"
elif [ -n "${TOKA:-}" ]; then
  echo "R375_MX_POOL: FAIL (cell A: $TOKA tokens < 500,000 -- a capacity regression far beyond the 1.03125x slot arithmetic; read $D/kv_pool_cellA.txt)"; GATE_FAIL=$((GATE_FAIL+1))
else
  echo "R375_MX_POOL: FAIL (no XPU KV cache size line in cell A serve.log -- the wheel's page byte math never consumed the spec; read $D/kv_pool_cellA.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- cell A generations (the e2e arbiter: the r374 probe proved the
# mechanisms on synthetic cells; THIS is the real-weights face -- a
# coherent battery proves the MX_M8 decode + the triton_mx_store +
# the uint8 pool addressing end-to-end; the IEXP_QSA_DENSE dense fast
# path is unreachable under MX by construction, and garbage output or
# nan logprobs here is exactly the r373 5b landmine class) ----
text_battery "$D" "$SERVED"
cp "$D/probe.out" "$D/probe_cellA.out" 2>/dev/null || true
cp "$D/probe.sha256" "$D/probe_cellA.sha256" 2>/dev/null || true

# ---- the fused-selection gate (rides along) ----
FUSEDN=$(gcount "_qsa_topk_expand")
echo "R375_FUSED_KERNEL_LINES=${FUSEDN:-0} (expect >= 1 -- the r367 champion selection rides along)"
docker exec $CNAME grep -m6 -n "_qsa_topk_expand" /root/serve_full.log > "$D/fused_kernel_lines.txt" 2>/dev/null || true
cat "$D/fused_kernel_lines.txt"
if [ "${FUSEDN:-0}" -ge 1 ]; then
  echo "R375_TOPK_FUSED_OK (serve.log: ${FUSEDN} _qsa_topk_expand lines -- the fused selection stays live over the packed main-KV pool)"
else
  echo "R375_TOPK_FUSED: FAIL (zero _qsa_topk_expand lines -- the fused path never ran)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- banked wiring evidence (no gate -- boot-loud is the wiring gate) ----
echo "== cell A wiring + posture evidence greps (bank, no gate) ==" | tee -a "$D/wiring_evidence.txt"
grep -m3 -n "Qwen4MoeForConditionalGeneration" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "arch_string_absent" >> "$D/wiring_evidence.txt"
grep -m2 -n "language_model_only" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "language_model_only_line_absent" >> "$D/wiring_evidence.txt"
grep -m3 -n "dtype=torch" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "dtype_lines_absent" >> "$D/wiring_evidence.txt"
grep -m2 -n "Unknown vLLM environment variable detected: VLLM_QSA" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "idx_envwarn_absent" >> "$D/wiring_evidence.txt"
grep -c "_qsa_topk_expand" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "fused_count_absent" >> "$D/wiring_evidence.txt"
grep -n "QSA indexer cache:" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "idx_records_absent" >> "$D/wiring_evidence.txt"
grep -n "QSA main-KV cache:" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "mx_records_absent" >> "$D/wiring_evidence.txt"
grep -n "to store kv cache" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "store_lines_absent" >> "$D/wiring_evidence.txt"
cat "$D/wiring_evidence.txt"

# ===================== CELL B: the champion-identity cell =====================
echo "R375_CELLB_BEGIN (ARC_KVDTYPE=fp8_e4m3 -- the r372 cell-A champion posture reproduced on the p74f image; the 2-file qsa overlay must disturb NOTHING when the MX mode is off)"
docker rm -f $CNAME >/dev/null 2>&1
docker stats --no-stream $CNAME > "$D/ctr_stats_cellA.txt" 2>/dev/null || true
free -g > "$D/ram_between_cells.txt" 2>/dev/null || true
env ARC_IMAGE=$IMG ARC_NAME=$CNAME \
    ARC_MODEL=$MODEL ARC_SERVED=$SERVED \
    ARC_TEXTONLY=1 ARC_SPEC=0 ARC_GRAPH=0 ARC_LMC=0 \
    ARC_PLE_NVME=$PLE_DIR \
    ARC_PLE_CACHE_GB=$CACHE_GB \
    ARC_QSA_FUSED=1 \
    ARC_INDEXER_KV_DTYPE=fp8 \
    ARC_KVDTYPE=fp8_e4m3 \
    bash $R/serve_arc_b70.sh > "$D/bootB.txt" 2>&1
grep -q "ARC_SERVE_P7 textonly=1 compile=none topk=fused plecache=15g idxdtype=fp8" "$D/bootB.txt" \
  || { echo "R375_CELLB_IDXD: FAIL (the P7 line does not show idxdtype=fp8)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_P7 textonly=1 compile=none topk=fused plecache=15g idxdtype=fp8" "$D/bootB.txt" \
  && echo "R375_CELLB_IDXD_BOOT_OK (bootB: idxdtype=fp8 -- the champion idx posture resolved)"
grep -q "ARC_SERVE_KNOBS dtype=<config-driven> kvdtype=fp8_e4m3" "$D/bootB.txt" \
  || { echo "R375_CELLB_KVD: FAIL (the KNOBS line does not show kvdtype=fp8_e4m3 -- the champion main-KV posture lost)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_KNOBS dtype=<config-driven> kvdtype=fp8_e4m3" "$D/bootB.txt" \
  && echo "R375_CELLB_KVD_BOOT_OK (bootB: kvdtype=fp8_e4m3 -- the fp8 champion identity)"
grep -q "ARC_SERVE_LAUNCHED" "$D/bootB.txt" \
  || { echo "R375_CELLB_LAUNCH: FAIL (no launch echo on the champion cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_SKIN family=qwen4" "$D/bootB.txt" \
  || { echo "R375_CELLB_SKIN: FAIL (the champion cell lost the qwen4 skin)"; GATE_FAIL=$((GATE_FAIL+1)); }

if boot_wait "cellB_fp8champion"; then
  echo "R375_CELLB_BOOT_OK (cell B health-200 -- the fp8 champion boots undisturbed on the overlay image) $(date -u +%H:%M:%SZ)"
else
  echo "R375_CELLB_BOOT: FAIL (cell B did not reach health -- the 2-file overlay broke the fp8 champion path) $(date -u +%H:%M:%SZ)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED"; then
  echo "R375_CELLB_IDENTITY_OK"
else
  echo "R375_CELLB_IDENTITY: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi
docker cp $CNAME:/root/serve_full.log "$D/serveB.log" >/dev/null 2>&1 || \
  docker exec $CNAME cat /root/serve_full.log > "$D/serveB.log" 2>/dev/null || true

# the champion-identity gates: the fp8 config echo + the fp8 store line
# (the standard resolve path the champion rides) + ZERO main-KV
# records (the MX record prints in the MX branch only -- the mode-off
# identity half)
KVEB=$(grep -c "kv_cache_dtype=fp8_e4m3" "$D/serveB.log" 2>/dev/null || true)
KVEB=$(echo "${KVEB:-0}" | head -1)
if [ "${KVEB:-0}" -ge 1 ]; then
  echo "R375_CELLB_KVD_ECHO_OK (serveB: kv_cache_dtype=fp8_e4m3 x$KVEB -- the r370 champion main-KV posture)"
else
  echo "R375_CELLB_KVD_ECHO: FAIL (no kv_cache_dtype=fp8_e4m3 in serveB.log)"; GATE_FAIL=$((GATE_FAIL+1))
fi
KVS=$(grep -c "Using fp8_e4m3 data type to store kv cache" "$D/serveB.log" 2>/dev/null || true)
KVS=$(echo "${KVS:-0}" | head -1)
if [ "${KVS:-0}" -ge 1 ]; then
  echo "R375_CELLB_KVD_STORE_OK (serveB: the main-KV fp8 store line x$KVS -- the standard resolve path the champion rides)"
else
  echo "R375_CELLB_KVD_STORE: FAIL (no fp8 store line in serveB.log -- the champion identity lost)"; GATE_FAIL=$((GATE_FAIL+1))
fi
MXB=$(grep -c "QSA main-KV cache:" "$D/serveB.log" 2>/dev/null || true)
MXB=$(echo "${MXB:-0}" | head -1)
echo "mx_records_cellB: total_lines=$MXB (must be 0 -- the MX record prints in the MX branch only)" | tee -a "$D/markers.txt"
if [ "${MXB:-0}" = "0" ]; then
  echo "R375_CELLB_MXOFF_OK (serveB: ZERO main-KV records -- the mode-off identity holds, the record is MX-branch-only)"
else
  echo "R375_CELLB_MXOFF: FAIL ($MXB 'QSA main-KV cache:' records on the fp8 cell -- the MX branch ran where it must not; read $D/serveB.log)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# the champion idx record rides identically
IDXB=$(grep -c "QSA indexer cache: raw_key=bfloat16 compressed=float8_e4m3fn source=fp8" "$D/serveB.log" 2>/dev/null || true)
IDXB=$(echo "${IDXB:-0}" | head -1)
grep -n "QSA indexer cache:" "$D/serveB.log" > "$D/idx_records_cellB.txt" 2>/dev/null || true
cat "$D/idx_records_cellB.txt"
echo "idx_records_cellB: fp8_lines=$IDXB" | tee -a "$D/markers.txt"
if [ "${IDXB:-0}" -ge 1 ]; then
  echo "R375_CELLB_IDXD_OK (serveB: $IDXB fp8 idx construction(s) -- the champion idx posture reproduced)"
else
  echo "R375_CELLB_IDXD: FAIL (no fp8 idx records in serveB.log)"; GATE_FAIL=$((GATE_FAIL+1))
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
  echo "R375_CELLB_ENV_OK ($PIDSEEN serve/EngineCore processes censused, the idx env present -- the champion posture rode cell B too)"
else
  echo "R375_CELLB_ENV: FAIL (census pids='$PIDSEEN' idx_env_lines='$IDXENVB' -- vacuous census or the idx env missing; read $D/process_idx_envB.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# the champion axes re-proven on the new image (mamba dtype + block
# size + the 15 GiB tier)
MSDB=$(grep -c "mamba_ssm_cache_dtype': 'float16'" "$D/serveB.log" 2>/dev/null || true)
MSBB=$(grep -c "Setting attention block size to 1088" "$D/serveB.log" 2>/dev/null || true)
if [ "${MSDB:-0}" -ge 1 ] && [ "${MSBB:-0}" -ge 1 ]; then
  echo "R375_CELLB_MAMBA_OK (serveB: mamba dtype x$MSDB + block-size lines x$MSBB)"
else
  echo "R375_CELLB_MAMBA: FAIL (mamba dtype='$MSDB' block-size='$MSBB')"; GATE_FAIL=$((GATE_FAIL+1))
fi
TLGB=$(grep -c "cache_pages=3932160" "$D/serveB.log" 2>/dev/null || true)
TLBB=$(grep -c "cache_pages=2097152" "$D/serveB.log" 2>/dev/null || true)
if [ "${TLGB:-0}" -ge 1 ] && [ "${TLBB:-0}" = "0" ]; then
  echo "R375_CELLB_LAYERLOG_OK (serveB: the 15 GiB tier x$TLGB + zero 8 GB defaults)"
else
  echo "R375_CELLB_LAYERLOG: FAIL (tier='$TLGB' default='$TLBB')"; GATE_FAIL=$((GATE_FAIL+1))
fi

echo "== cell B KV pool arithmetic (bank -- the champion-identity evidence) ==" | tee "$D/kv_pool_cellB.txt"
kv_pool_capture "$D/serveB.log" "$D/kv_pool_cellB.txt"
TOKB=$(kv_tokens "$D/serveB.log")
echo "kv_tokens_cellB=${TOKB:-absent} (expected ~= 574,619 -- the r372 cell-A reproduction)" | tee -a "$D/markers.txt"
if [ -n "${TOKB:-}" ] && [ "$TOKB" -ge 500000 ]; then
  echo "R375_CELLB_POOL_OK (cell B: $TOKB tokens >= the 500,000 band; expected ~= 574,619, the r372 cell-A reproduction -- the pool is the identity base)"
elif [ -n "${TOKB:-}" ]; then
  echo "R375_CELLB_POOL: FAIL (cell B: $TOKB tokens < 500,000 -- the champion identity lost capacity on the overlay image)"; GATE_FAIL=$((GATE_FAIL+1))
else
  echo "R375_CELLB_POOL: FAIL (no XPU KV cache size line in cell B serve.log)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# the champion cell battery: MUST generate (a broken champion path on
# the overlay image = a leg failure, not a measurement)
text_battery "$D" "$SERVED"
cp "$D/probe.out" "$D/probe_cellB.out" 2>/dev/null || true
cp "$D/probe.sha256" "$D/probe_cellB.sha256" 2>/dev/null || true
PNB=$(grep -c PROMPT_OK "$D/probe_cellB.out" 2>/dev/null || true)
if [ "${PNB:-0}" = "3" ]; then
  echo "R375_CELLB_TEXT_OK (3x PROMPT_OK on the champion cell)"
else
  echo "R375_CELLB_TEXT: FAIL (PROMPT_OK count='$PNB' on the champion cell -- the fp8 path cannot generate on the overlay image)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- the A/B comparison record (identity is a RECORD, never a gate:
# mxfp8 carries per-32-group E8M0 scales vs the champion's per-layer
# fp8 scales, so temp-0 divergence is expected and is the quality
# record the P7.8 faces measure properly -- the r369 cross-image law) ----
if [ -s "$D/probe_cellB.out" ]; then
  {
    echo "== main-KV MX A/B temp-0 comparison (mxfp8 packed vs fp8_e4m3 champion), 3 prompts =="
    diff <(grep "^PROMPT_FULL" "$D/probe_cellA.out") <(grep "^PROMPT_FULL" "$D/probe_cellB.out") \
      && echo "COMPARE: BYTE-IDENTICAL generations on all 3 prompts (mxfp8 temp-0 indistinguishable from the fp8 champion on this battery)" \
      || echo "COMPARE: DIVERGED (see the diff above -- the per-prompt mxfp8-vs-fp8 divergence record, expected from the scale-granularity difference)"
    echo "kv_tokens cellA(mxfp8)=${TOKA:-absent} cellB(fp8_e4m3)=${TOKB:-absent}"
    if [ -n "${TOKA:-}" ] && [ -n "${TOKB:-}" ]; then
      echo "mx_pool_delta=$((TOKA - TOKB)) tokens (cell A minus cell B -- the MEASURED 528-vs-512 slot arithmetic; expected ~= -17,413 = 574,619 x (512/528 - 1); the FIDELITY format: the byte win NOT the claim at this geometry)"
    fi
  } > "$D/mx_compare.txt" 2>&1
  cat "$D/mx_compare.txt"
fi
[ -n "${TOKA:-}" ] && [ -n "${TOKB:-}" ] \
  && echo "mx_pool_delta=$((TOKA - TOKB)) tokens (A=$TOKA mxfp8 vs B=$TOKB fp8_e4m3; expected ~= -17,413; the r372 champion baseline 574,619)" | tee -a "$D/markers.txt"

docker rm -f $CNAME >/dev/null 2>&1
free -g > "$D/ram_after.txt" 2>/dev/null || true

TB=$(grep -c "Traceback (most recent call last)" "$D/serve.log" 2>/dev/null || true)
TB=$(echo "${TB:-0}" | head -1)
[ "$TB" = "0" ] || { echo "R375_TRACEBACK: FAIL ($TB in cell A serve.log)"; GATE_FAIL=$((GATE_FAIL+1)); }
TBB=$(grep -c "Traceback (most recent call last)" "$D/serveB.log" 2>/dev/null || true)
TBB=$(echo "${TBB:-0}" | head -1)
[ "$TBB" = "0" ] || { echo "R375_CELLB_TRACEBACK: FAIL ($TBB in cell B serveB.log)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- the RAM-budget gate ----
dmesg 2>/dev/null | awk -v t0="$KM" \
  '{ s = $1; gsub(/[][]/, "", s); if ((s + 0) >= (t0 + 0)) print }' \
  | grep -iE "out of memory|oom-kill|oom_reaper|killed process" \
  > "$D/oom_scan.txt" || true
OOMN=$(wc -l < "$D/oom_scan.txt")
echo "oom_lines=$OOMN" >> "$D/markers.txt" 2>/dev/null || true
echo "RAM: oom_lines=$OOMN"
if [ "$OOMN" = "0" ]; then
  echo "R375_RAM_OK (zero oom/kill lines at/after the leg mark)"
else
  echo "R375_RAM: FAIL ($OOMN oom/kill lines at/after the leg mark -- read $D/oom_scan.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- kernel health ----
if khealth "$D" "$KM" "mxkv_ab"; then
  echo "R375_KHEALTH_OK"
else
  echo "R375_KHEALTH: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- verdict (the EXIT trap restores W14 -- r262 blocks until healthy) ----
if [ "$GATE_FAIL" = "0" ]; then
  echo "R375_MXKV_VERDICT GREEN GATE_FAIL=0 CELL_A=mxfp8_tokens_${TOKA:-NA} CELL_B=fp8_tokens_${TOKB:-NA}$( [ -n "${TOKA:-}" ] && [ -n "${TOKB:-}" ] && echo _pool_delta_$((TOKA - TOKB)) ) $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R375_NEXT: the close-out (pull, bank + the r373 D3 conflation correction recorded in the findings, freeze chain, docs re-tells, PR) -- then mxk8v4 (the champion candidate: the 4-bit V decode leg + the QSA_MX_KV_DTYPES extension), then mxfp4 (max capacity)"
else
  echo "R375_MXKV_VERDICT RED GATE_FAIL=$GATE_FAIL CELL_A=mxfp8_tokens_${TOKA:-NA} CELL_B=fp8_tokens_${TOKB:-NA} $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R375_NEXT: read $D/serve.log + $D/serveB.log + $D/bootA.txt + $D/bootB.txt + $D/mx_records_cellA.txt + $D/store_lines_cellA.txt + $D/idx_records_cellA.txt, fix boot-loud, re-leg"
fi
