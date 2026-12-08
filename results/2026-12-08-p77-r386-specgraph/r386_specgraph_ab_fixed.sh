#!/bin/bash
# r386_specgraph_ab.sh -- the P7.7 SPEC+GRAPH SERVE leg: the FIRST
# Intel-GPU boot of the qwen4 speculator under FULL_DECODE_ONLY graphs
# with the W13b fused-draft arm -- the r385-survey-derived posture on
# the UNCHANGED p74i image (vllm-arc:v0.30.0-b70-p74i, the r377a
# build).
#
# THE HONOROUS DELTA RECORD (vs the r385 VERDICT's derived design): the
# design called for "an env-gated --compilation-config mode:none +
# cudagraph_mode:FULL_DECODE_ONLY + the r26 107-size ladder +
# VLLM_XPU_ENABLE_XPU_GRAPH=1" -- ALL of that turned out ALREADY WIRED
# in the serve script: ARC_GRAPH=1 composes GRAPH_ENV
# (export VLLM_XPU_ENABLE_XPU_GRAPH=1, :550) + COMPILATION_FLAG (the
# byte-exact r26 107-size FULL_DECODE_ONLY ladder, :553) into the CLI
# (:902). The delta actually needed was the ONE missing piece: the
# IEXP_W13B PASSTHROUGH (r386_serve_delta.py, applied on the rig BEFORE
# this runner, SERVE_MD5 c02fa7a2ea0b999eb6c74b3316e53ecc = the r383
# build 3039353f... + 1364 bytes; the r383 bytes restorable at
# serve_arc_b70.sh.r383bak @ 3039353f...) -- draft_quant.py reads
# IEXP_W13B at MODULE level (:48) inside the serve container, and the
# rig-host env never crosses a docker exec; the ${IEXP_W13B:+...}
# opt-in line is the only vehicle. The delta's own executable proofs
# ran at apply time (the set -euo pipefail posture + default-identity
# byte form + the container-sim env identity + the knob-on export form
# + bash -n).
#
# THE RUNG (plan P7.7, the spec+graph sub-lane; the r385 survey bank
# results/2026-12-08-p77-r385-graphsurvey derived EVERY link from
# recorded values):
#   - THE FUSED-PATH LAW (speculator.py :101-126): standard MTP needs
#     EVERY attn group's builder supports_draft_decode_metadata_update;
#     the qwen4 composite's only missing one is the QSA state backend
#     (the r383-banked :120 fallback line named exactly ONE unsupported
#     backend: QWEN4_EXP_EXP_QSA_STATE). IEXP_W13B=1 ->
#     _install_fused_draft() at the Qwen4ExpMTP.load_weights seam
#     (mtp.py:496 -> draft_quant.py:559-561) patches QSAMetadataBuilder:
#     the flag (:500) + the per-metadata relaunch closure -> the
#     unsupported set EMPTIES -> use_fused_multi_step_decode=True -> the
#     fused loop :605-645 runs the k draft steps inside ONE captured
#     FULL decode graph (the :120 fallback bypassed).
#   - THE CELL-C LAW (model_runner.py :1001/:1009/:1045):
#     speculator.capture() runs ONLY when the TARGET's graphs captured;
#     the posture is all-or-nothing through VLLM_XPU_ENABLE_XPU_GRAPH.
#     Cell A (ARC_GRAPH=1) captures target+speculator; cell B
#     (ARC_GRAPH=0, the r383 posture verbatim) captures NOTHING (the
#     r383 record: zero "Capturing model for speculator" lines).
#   - THE cg-support resolution (the r385 b3 probe): the composite min
#     = UNIFORM_BATCH (QSAMetadataBuilder :602), ABOVE the
#     FULL-decode requirement; resolve_cudagraph_mode_and_sizes does
#     NOT downgrade FULL_DECODE_ONLY -- the r383 leg never exercised
#     this resolution (env off -> mode None -> the :1397 early return);
#     cell A resolves it for the FIRST time: the expectation (from the
#     recorded declaration) is FULL_DECODE_ONLY SURVIVES.
#   - The XPU "experimental single-GPU" line (:309) is a WARNING ONLY,
#     never a gate: the TP2 proof is the dense lane's banked r26 record
#     (pos1 0.9122 GREEN at TP2, the fused decode replay 9.99 ms,
#     steps 1-3 in ONE graph).
#   - The r24/p32 compile law is NOT reopened: mode stays "none" (the
#     ladder JSON carries it); capture-replay changes no kernels (the
#     r26 dense-lane proof: pos1 0.9122 under FULL graphs).
#
# THE SEVEN CAPTURE POINTS (named BEFORE the leg, the end-to-end
# telemetry law; points 1-6 are gates/records THIS leg, point 7 banks
# for P7.8 and gates NOTHING here):
#   1. The ArcXpuPlatform posture line (platform.py:626, the r26-banked
#      byte form): "ArcXpuPlatform: graph posture cudagraph_mode=FULL_DECODE_ONLY
#      capture_sizes=(... 107 sizes ...) (VLLM_XPU_ENABLE_XPU_GRAPH=True)."
#      -- THE RESOLUTION-SURVIVED PROOF. Cell B's expected form: the
#      r383-banked "cudagraph_mode=NONE ... (VLLM_XPU_ENABLE_XPU_GRAPH=False)".
#   2. The W13b armed banner x2 TP ranks (draft_quant.py:502-505):
#      "W13b fused draft decode armed: ... [IEXP_W13B=1]"; the
#      install-failure line (:563 "W13b install failed, draft stays
#      per-step") gated ABSENT; the relaunch-closure refusal
#      (:492-494 "W13b: metadata without a relaunch closure") gated
#      ABSENT.
#   3. "Capturing model for speculator..." (speculator.py:151) x2 TP
#      ranks + the target capture bars ("Capturing CUDA graphs (FULL):")
#      + the speculator's own prefill/decode bar descriptions (:177/:199)
#      -- the capture-window bytes BANKED verbatim (the sizes census is
#      a THIS-RUN derivation, never guessed from the dense lane).
#   4. THE :120 FALLBACK WARNING ABSENT on cell A ("Fused multi-step
#      draft decode is not supported") -- its absence IS the fused-path
#      gate; its presence = the W13B arm failed = RED. Cell B: the
#      line PRESENT (the r383 record, the fallback posture).
#   5. The acceptance windows IN THE r383 BAND (run 2 banked: mean
#      2.45-2.67, pos1 0.818-0.884; the r384 determinism finding: both
#      r383 runs IDENTICAL at every position under temp-0 -- single-run
#      A/Bs suffice). THE BAND GATE: last-window mean >= 2.30 AND pos1
#      >= 0.75 (the honest floors under the band minimum; the wrong-
#      logits family collapses MASSIVELY -- the r24/p32 signature pos1
#      0.4697 -- these floors catch it with wide margin, never a
#      threshold to tune). A drop = the W13b closure corrupted the
#      draft logits = RED.
#   6. THE FIXED-RESIDUE SPLIT (the r384-named capture point): the
#      graph pools are a NEW memory consumer (the shared pool + the
#      target/speculator captures) -- cell A's pool vs cell B's pool
#      (both spec-on) IS the graph+capture memory cost record; the
#      r384 residue arithmetic (1.05 GiB fixed + 0.425 GiB/GPU draft
#      weights + the 0.63 GiB unattributed) gets re-split against it
#      at the analysis. Pool band >= 250,000 on BOTH cells (the r383
#      measured 323,205; the floor is the honest band, never a tune).
#   7. THE TIMED FACE (the r384-named unmeasured axis: acceptance ->
#      wall-clock): BANKED (the periodic throughput lines over the
#      battery + the capture window timing), NEVER a gate this leg --
#      the P7.8 battery member.
#
#   CELL A (the rung's cell): the champion FP8 checkpoint
#     (/models/qwen4-35b-a3b-fp8) + the champion env posture verbatim
#     (text-only, fp8 main-KV + fp8 idx + the PLE tier + mamba align +
#     fused topk) + ARC_SPEC=3 ARC_SPEC_INDEX_SHARE=1 (the r383 spec
#     posture) + IEXP_W13B=1 + ARC_GRAPH=1 (the graph posture).
#   CELL B (the r383 spec posture VERBATIM): the SAME champion env +
#     ARC_SPEC=3 ARC_SPEC_INDEX_SHARE=1, ARC_GRAPH=0, IEXP_W13B unset
#     -- the default-identity proof of the r386 delta at the spec
#     posture + the graph-off baseline of the A/B. Expected: the
#     r383 records reproduced (fallback=1, zero capture lines, pool
#     ~= 323,205, the acceptance band).
#   The A/B axes: the fused-vs-fallback draft cost (point 4), the
#     graph memory cost (point 6), the acceptance identity (point 5 --
#     deterministic per r384: identical logits through the fused path
#     = the W13b closure's correctness proof, the strongest single
#     signal this leg can produce).
#
# Gates (GATE_FAIL is a count; R386_SPECGRAPH_VERDICT GREEN = zero):
#   R386_MANIFEST_OK      the p74i manifest quartet + the installed
#                         FORM pins (the r381 set + THE W13B ARM SET:
#                         the module-level env read + _install_fused_draft
#                         + the arm branch + the banner text in the
#                         installed draft_quant.py; the QSAMetadataBuilder
#                         UNIFORM_BATCH declaration in the installed
#                         qsa_cache.py -- the patch target + the
#                         r385-recorded declaration)
#   R386_SERVESCRIPT_OK   the r386 build (c02fa7a2...) + the passthrough
#                         FORM byte-checked + the r383 backup on disk
#   R386_NLAYERS_OK       40 text layers (host python3)
#   R386_MTPCFG_OK        the mtp layer count == 1 (host python3)
#   R386_PLESTORE_OK      the champion store at the byte-exact sizes
#   R386_A_*              cell A: the launch echo graph=1 spec=3 + the
#                         P7 line compile=graph + the champion axes +
#                         the spec gates (r383 set) + THE GRAPH GATES
#                         (posture line x2 + speculator capture x2 +
#                         the bars + banner x2 + install-fail 0 +
#                         relaunch-refusal 0 + fallback 0) + the env
#                         census (IEXP_W13B=1 + VLLM_XPU_ENABLE_XPU_GRAPH=1
#                         + the idx env) + pool >= 250,000 + the
#                         battery + THE ACCEPTANCE GATE (line +
#                         accepted>0 + rates_n=3 + the band: mean
#                         >= 2.30 + pos1 >= 0.75)
#   R386_B_*              cell B: the r383 spec posture reproduced (the
#                         spec gates + fallback=1 + banner=0 + capture
#                         lines=0 + the posture line NONE form + the
#                         champion axes + pool >= 250,000 + the battery
#                         + the acceptance band)
#   R386_ABTHEO_OK        the A/B record written (pool delta + the
#                         acceptance pair + the fused/fallback pair)
#   R386_RAM_OK/KHEALTH   zero oom/kill + zero kernel-fault dmesg
#   R386_W14_RESTORE_OK   the trap restore reached HEALTH_OK/GEN_OK or
#                         ALREADY_HEALTHY
# Banked evidence (no gate): the capture-window bytes BOTH cells (the
# bars verbatim + the posture lines + the sizes tuples), the memory
# lines (the pool arithmetic + the free-memory lines), the throughput
# lines over the battery (the timed-face record for P7.8), the draft
# windows, the expected-absent counts, the process-environ captures,
# the full serve logs docker-cp'd to the bank dir.
#
# W14 discipline: docker stop radiance-test before the leg (it owns
# host port 8000); the EXIT trap restores W14 via the CLEAN recipe
# (r262_w14_restore.sh). Foreign containers (radiance-test,
# vxk-arc3-builder, litellm-proxy) are never killed.
#
# Launch (NO staging: the draft + the champion store are the
# checkpoint's and the PLE tier's own; ship + launch in SEPARATE ssh
# calls, md5-verified ship; pre-mkdir the bank dir BEFORE the launch):
#   ssh rig: md5sum /root/build/r386_specgraph_ab.sh
#   ssh rig: md5sum /root/build/serve_arc_b70.sh   # SERVE_MD5 c02fa7a2
#   ssh rig: mkdir -p /root/build/p77_r386_specgraph
#   ssh rig: nohup setsid bash /root/build/r386_specgraph_ab.sh \
#     > /root/build/p77_r386_specgraph/leg.log 2>&1 &
set -uo pipefail
R=/root/build
IMG=vllm-arc:v0.30.0-b70-p74i
CNAME=arc-p74i
MODELM=/models/qwen4-35b-a3b-fp8
SERVED=qwen4-35b-a3b-fp8
PLE=/pleoffload_q4a3b
CACHE_GB=15
D=$R/p77_r386_specgraph
GATE_FAIL=0
SERVE_MD5=c02fa7a2ea0b999eb6c74b3316e53ecc   # the r386 build (r383 +
                      # the default-identical IEXP_W13B passthrough)
SERVE_BAK_MD5=3039353f870d7912c489d1ee00357833  # the r383 backup
PASS_FORM='${IEXP_W13B:+export IEXP_W13B=${IEXP_W13B};}'
PIN=62e9c60c0ce5166ebdab8fad7b583169481490fa
PARENT=1a6b9123f428ca9f7647f10672bd92804caf4808
GRAND=7c6bdf08aac14f544ae3f4d5441831132932d268
INT6_BYTES=15360344064
SCALES_BYTES=1280028672
mkdir -p "$D"

# ---- the r301 canonical forms (kernel health, W14 restore, boot wait,
# the text battery) -- the r383 runner's own bytes ----
kmark() { cut -d' ' -f1 /proc/uptime | cut -d. -f1; }
khealth() {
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
  mkdir -p $R/logs
  bash $R/r262_w14_restore.sh > "$D/w14_restore.log" 2>&1
  local rc=$?
  grep -hE "^W14_(STALE_BATON_DIRS_REMOVED|SERVE_LAUNCHED|HEALTH_OK|GEN_OK|GEN_FAIL|RESTORE_FAIL|FINAL|ALREADY_HEALTHY)" \
    "$D/w14_restore.log" || true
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
  [ "${LPNAN:-0}" = "0" ] || { echo "LP_NAN: FAIL ($LPNAN prompts with nan logprobs) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  [ "${LPN0:-0}" = "0" ] || { echo "LP_NAN: FAIL ($LPN0 prompts returned no logprobs) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  grep -q "Paris" "$CD/probe.out" || { echo "P1_PARIS: FAIL $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  grep -q "Traceback" "$CD/probe.out" && { echo "TEXT_BATTERY: FAIL (traceback) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  sha256sum "$CD/probe.out" > "$CD/probe.sha256"
}

kv_pool_capture() {  # $1 = serve log $2 = out file
  local L=$1 O=$2
  : > "$O"
  grep -m2 -n "Available KV cache memory" "$L" >> "$O" 2>/dev/null || echo "avail_line_absent" >> "$O"
  grep -m2 -n "XPU KV cache size" "$L" >> "$O" 2>/dev/null || echo "size_line_absent" >> "$O"
  grep -m2 -n "Maximum concurrency" "$L" >> "$O" 2>/dev/null || echo "concurrency_line_absent" >> "$O"
  grep -m2 -n "Setting attention block size" "$L" >> "$O" 2>/dev/null || true
  grep -m2 -n "Padding mamba page size" "$L" >> "$O" 2>/dev/null || true
  cat "$O"
}

kv_tokens() {
  grep -m1 -o "XPU KV cache size: [0-9,]* tokens" "$1" 2>/dev/null \
    | grep -o "[0-9,]*" | tail -1 | tr -d ',' || true
}

# accept_parse <file>: prints the r383 parse PLUS pos1 (the band gate's
# axis) from the LAST SpecDecoding window
accept_parse() {
  python3 -c '
import re, sys
lines = open(sys.argv[1], encoding="utf-8", errors="replace").read().strip().splitlines()
last = lines[-1] if lines else ""
m = re.search(r"Per-position acceptance rate: (.*?), Avg Draft acceptance rate: ([0-9.]+)%", last)
rates = [x for x in ((m.group(1).split(", ") if m else [])) if x]
ma = re.search(r"Mean acceptance length: ([0-9.]+)", last)
ac = re.search(r"Accepted: (\d+) tokens", last)
dr = re.search(r"Drafted: (\d+) tokens", last)
try:
    pos1 = "{:.4f}".format(float(rates[0])) if rates else "NA"
except ValueError:
    pos1 = "NA"
print("PARSE lines={} mean_len={} rates_n={} accepted={} drafted={} avg_pct={} pos1={}".format(
    len(lines), ma.group(1) if ma else "NA", len(rates), ac.group(1) if ac else "NA",
    dr.group(1) if dr else "NA", m.group(2) if m else "NA", pos1))
' "$1" 2>&1 | tail -1
}

# the capture-window bank (cell A's own derivation, never the dense
# lane's): the posture lines + the speculator/target capture lines +
# the bar bytes verbatim
capture_window_bank() {  # $1 = out file
  local O=$1
  : > "$O"
  docker exec $CNAME grep -n "ArcXpuPlatform: graph posture" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n -B1 -A3 "Capturing model for speculator" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -c "Capturing CUDA graphs (FULL)" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -o "Capturing CUDA graphs (FULL): *[0-9]*%|[^ ]* *| [0-9]*/[0-9]*" /root/serve_full.log \
    | tail -3 >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Capturing prefill CUDA graphs" /root/serve_full.log | head -2 >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Capturing decode CUDA graphs" /root/serve_full.log | head -2 >> "$O" 2>/dev/null || true
  cat "$O"
}

# ---- preflight ----
echo "R386_SPECGRAPH_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG cellA=$MODELM+ARC_SPEC=3+ARC_SPEC_INDEX_SHARE=1+IEXP_W13B=1+ARC_GRAPH=1 cellB=the-r383-spec-posture(graph=0,W13B-unset) kv=fp8_e4m3 idx=fp8 bank=$D (the P7.7 SPEC+GRAPH SERVE leg -- the r385-survey-derived posture, the fused-draft arm + the FULL_DECODE_ONLY graphs, the FIRST speculator capture on Intel GPUs)"
KM=$(kmark); echo "kernel_mark=$KM"
free -g > "$D/ram_before.txt" 2>/dev/null || true

docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74i_fork_sha=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74i_fork_sha=$PIN" \
  || { echo "R386_MANIFEST_STALE (no p74i_fork_sha=$PIN)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74i_built_by=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74i_built_by=r377a" \
  || { echo "R386_NOT_THE_R377A_BUILD"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74i_parent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74i_parent=p74h_fork_sha=$PARENT" \
  || { echo "R386_PARENT_PIN_MISMATCH (need the p74h parent pin 1a6b9123)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74i_grandparent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74i_grandparent=p74g_fork_sha=$GRAND" \
  || { echo "R386_GRANDPARENT_PIN_MISMATCH (need the p74g grandparent pin 7c6bdf08)"; exit 1; }
# the installed FORM pins the lane DEPENDS ON (the r363b law): the r383
# trio verbatim (the idx-dtype record + the layerlog + the flag-contract)
IDXN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^                \"QSA indexer cache: raw_key=bfloat16 compressed=%s source=%s\",$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/indexer_qsa.py' 2>/dev/null)
IDXN=$(echo "${IDXN:-IDX_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$IDXN" = "1" ] \
  || { echo "R386_IDXDTYPE_FORM_STALE (installed indexer_qsa.py record-message count='$IDXN' != 1)"; exit 1; }
TLOGN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^        logger.info($" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/offload/ple_nvme.py' 2>/dev/null)
TLOGN=$(echo "${TLOGN:-PLEF_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$TLOGN" = "1" ] \
  || { echo "R386_LAYERLOG_FORM_STALE (installed ple_nvme.py logger.info count='$TLOGN' != 1)"; exit 1; }
FLAGV4N=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^            self.mx_v4 = self.kv_cache_dtype in (\"mxk8v4\", \"mxfp4\")$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/qsa.py' 2>/dev/null)
FLAGV4N=$(echo "${FLAGV4N:-QSA_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$FLAGV4N" = "1" ] \
  || { echo "R386_FLAGCONTRACT_FORM_STALE (installed qsa.py in-tuple mx_v4 derivation count='$FLAGV4N' != 1 -- NOT the r377a fix build)"; exit 1; }
# THE W13B ARM SET (the r386 lane's own installed-byte dependencies --
# the arm landed at r355, well before the p74i cut; these pins prove it
# LIVE in the image, the stale-image refusal class)
WENVN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^_W13B = os.environ.get(\"IEXP_W13B\", \"0\") == \"1\"$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WENVN=$(echo "${WENVN:-W13B_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$WENVN" = "1" ] \
  || { echo "R386_W13B_ARM_STALE (installed draft_quant.py module-level env read count='$WENVN' != 1 -- the arm is NOT in the image; refusing BEFORE any boot, the r376a precedent)"; exit 1; }
WINSTN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^def _install_fused_draft() -> None:$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WINSTN=$(echo "${WINSTN:-0}" | head -1 | tr -d '[:space:]')
[ "$WINSTN" = "1" ] \
  || { echo "R386_W13B_ARM_STALE (installed _install_fused_draft count='$WINSTN' != 1)"; exit 1; }
WARBN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "W13b fused draft decode armed" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WARBN=$(echo "${WARBN:-0}" | head -1 | tr -d '[:space:]')
[ "$WARBN" = "1" ] \
  || { echo "R386_W13B_ARM_STALE (installed armed-banner text count='$WARBN' != 1)"; exit 1; }
WAMRN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^    if _W13B:$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WAMRN=$(echo "${WAMRN:-0}" | head -1 | tr -d '[:space:]')
[ "$WAMRN" = "1" ] \
  || { echo "R386_W13B_ARM_STALE (installed arm branch count='$WAMRN' != 1)"; exit 1; }
# the r385-recorded byte form (:602, the ClassVar annotation included) --
# -F: the literal [ in the type annotation is a BRE class otherwise (the
# r383 form-law)
WQSAN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -Fc "    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH" /opt/venv/lib/python3.12/site-packages/vllm/models/qwen4_exp/common/qsa_cache.py' 2>/dev/null)
WQSAN=$(echo "${WQSAN:-0}" | head -1 | tr -d '[:space:]')
[ "$WQSAN" = "1" ] \
  || { echo "R386_W13B_TARGET_STALE (installed wheel qsa_cache.py QSAMetadataBuilder UNIFORM_BATCH declaration count='$WQSAN' != 1 -- the r385-recorded patch target form)"; exit 1; }
echo "R386_MANIFEST_OK (p74i @ $PIN, the r377a build, p74h parent, p74g grandparent; the lane's installed-byte dependencies re-proven: the r383 trio + THE W13B ARM SET [the module env read + _install_fused_draft + the banner + the arm branch in draft_quant.py; the QSAMetadataBuilder UNIFORM_BATCH declaration in the wheel's qsa_cache.py -- the r385-recorded forms])"

# ---- the r386 serve build: the r383 bytes + the ONE default-identical
# delta (the IEXP_W13B passthrough) ----
RM=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1)
[ "${RM:-x}" = "$SERVE_MD5" ] \
  || { echo "R386_SERVESCRIPT_REFUSED (rig='$RM' want='$SERVE_MD5' -- the r386 build = the r383 build + the IEXP_W13B passthrough; run r386_serve_delta.py from the .r383bak restore if the build drifted)"; exit 1; }
PASSN=$(grep -Fc "$PASS_FORM" $R/serve_arc_b70.sh 2>/dev/null || true)
PASSN=$(echo "${PASSN:-0}" | head -1)
[ "$PASSN" = "1" ] \
  || { echo "R386_SERVESCRIPT_REFUSED (the passthrough FORM count='$PASSN' != 1 -- the pinned md5 without the passthrough bytes is impossible; the script drifted)"; exit 1; }
BAKM=$(md5sum $R/serve_arc_b70.sh.r383bak 2>/dev/null | cut -d' ' -f1)
[ "${BAKM:-x}" = "$SERVE_BAK_MD5" ] \
  || { echo "R386_SERVESCRIPT_BAK_REFUSED (the r383 backup md5='$BAKM' != $SERVE_BAK_MD5 -- the restore path must stay byte-exact)"; exit 1; }
echo "R386_SERVESCRIPT_OK ($SERVE_MD5 = the r383 build 3039353f... + the default-identical IEXP_W13B passthrough [+1364 bytes, the \${...:+} set -u-safe form, the FORM byte-checked]; the r383 bytes restorable from serve_arc_b70.sh.r383bak @ $SERVE_BAK_MD5)"

# ---- the staged-config derivations (the r379 HOST-PROBE law) ----
[ -f "$MODELM/config.json" ] \
  || { echo "R386_NLAYERS_REFUSED (config.json absent at $MODELM)"; exit 1; }
NL=$(python3 -c 'import json
c = json.load(open("'"$MODELM"'/config.json"))
t = c.get("text_config") or c
print(t["num_hidden_layers"])' 2>&1 | tail -1)
case "$NL" in
  ''|*[!0-9]*) echo "R386_NLAYERS_REFUSED (derivation failed: '$NL')"; exit 1;;
esac
[ "$NL" = "40" ] \
  || { echo "R386_NLAYERS_REFUSED (num_hidden_layers='$NL' != 40)"; exit 1; }
echo "R386_NLAYERS_OK (text_config.num_hidden_layers=$NL, host python3)"
MTPN=$(python3 -c 'import json
c = json.load(open("'"$MODELM"'/config.json"))
t = c.get("text_config") or c
m = t.get("mtp") or {}
v = t.get("mtp_num_hidden_layers", m.get("num_hidden_layers", "ABSENT"))
print(v)' 2>&1 | tail -1)
[ "$MTPN" = "1" ] \
  || { echo "R386_MTPCFG_REFUSED (the mtp layer derivation='$MTPN' != 1)"; exit 1; }
echo "R386_MTPCFG_OK (the mtp layer count=1 -- the 1-layer draft)"
[ -f "$MODELM/model.safetensors.index.json" ] \
  || { echo "R386_CHAMPION_MODEL_REFUSED ($MODELM absent)"; exit 1; }

# ---- the PLE store ----
TB=$(stat -c %s "$PLE/ple_ngram.int6" 2>/dev/null || echo -n)
SB=$(stat -c %s "$PLE/ple_ngram.scales.f16" 2>/dev/null || echo -n)
[ "$TB" = "$INT6_BYTES" ] && [ "$SB" = "$SCALES_BYTES" ] \
  || { echo "R386_PLESTORE_REFUSED (the champion store at $PLE: int6 '${TB:-absent}' scales '${SB:-absent}')"; exit 1; }
echo "R386_PLESTORE_OK ($PLE: int6 $TB B + scales $SB B)"

if docker ps --format '{{.Names}}' | grep -q '^arc-'; then
  echo "R386_REFUSED (an arc leg is already live -- never a second leg)"; exit 1
fi

# ---- W14 stop (owns host port 8000; stopped, never killed) ----
docker stop radiance-test
echo "R386_W14_STOPPED $(date -u +%H:%M:%SZ)"

# ===================== CELL A: champion + spec + W13b + graphs =====================
env ARC_IMAGE=$IMG ARC_NAME=$CNAME \
    ARC_MODEL=$MODELM ARC_SERVED=$SERVED \
    ARC_TEXTONLY=1 ARC_SPEC=3 ARC_SPEC_INDEX_SHARE=1 ARC_GRAPH=1 ARC_LMC=0 \
    IEXP_W13B=1 \
    ARC_PLE_NVME=$PLE \
    ARC_PLE_CACHE_GB=$CACHE_GB \
    ARC_QSA_FUSED=1 \
    ARC_INDEXER_KV_DTYPE=fp8 \
    ARC_KVDTYPE=fp8_e4m3 \
    bash $R/serve_arc_b70.sh > "$D/bootA.txt" 2>&1
grep -q "ARC_SERVE_P7 textonly=1 compile=graph topk=fused plecache=15g idxdtype=fp8" "$D/bootA.txt" \
  || { echo "R386_A_P7LINE: FAIL (the P7 line does not show compile=graph -- the resolved graph posture lost at the serve layer)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_P7 textonly=1 compile=graph topk=fused plecache=15g idxdtype=fp8" "$D/bootA.txt" \
  && echo "R386_A_P7LINE_OK (bootA: compile=graph -- the P7_COMPILE=graph posture, the serve script's own resolution at :575)"
grep -q "ARC_SERVE_KNOBS dtype=<config-driven> kvdtype=fp8_e4m3" "$D/bootA.txt" \
  || { echo "R386_A_KVD_BOOT: FAIL (kvditecho lost)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_KNOBS dtype=<config-driven> kvdtype=fp8_e4m3" "$D/bootA.txt" \
  && echo "R386_A_KVD_BOOT_OK (bootA: kvdtype=fp8_e4m3)"
grep -q "ARC_SERVE_LAUNCHED .*graph=1 spec=3 gmu=" "$D/bootA.txt" \
  || { echo "R386_A_LAUNCH: FAIL (the launch echo does not show graph=1 spec=3 -- the composite posture did not resolve)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED .*graph=1 spec=3 gmu=" "$D/bootA.txt" \
  && echo "R386_A_LAUNCH_OK (bootA: graph=1 spec=3 -- the spec+graph composite posture)"
grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven> qcfg= graph=1" "$D/bootA.txt" \
  || { echo "R386_A_QCFG_BOOT: FAIL (the UNSET quant posture lost on the graph cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_SKIN family=qwen4" "$D/bootA.txt" \
  || { echo "R386_A_SKIN: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED" "$D/bootA.txt" \
  || { echo "R386_A_LAUNCH: FAIL (no launch echo)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -qE "FATAL: ARC_TEMPLATE|FATAL: ARC_RPARSER|FATAL: ARC_TPARSER" "$D/bootA.txt" \
  && { echo "R386_A_SKIN: FAIL (a skin guard fired)"; GATE_FAIL=$((GATE_FAIL+1)); }
if grep -q "ARC_SERVE_LAUNCHED .*model=$MODELM" "$D/bootA.txt"; then
  echo "R386_A_MODEL_OK (the champion FP8 checkpoint dir in the launch echo)"
else
  echo "R386_A_MODEL: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- cell A boot wait ----
if boot_wait "cellA_spec_graph"; then
  echo "R386_A_BOOT_OK (cell A health-200 -- the champion + the draft under FULL_DECODE_ONLY graphs + the W13b fused-draft arm) $(date -u +%H:%M:%SZ)"
else
  echo "R386_A_BOOT: FAIL (cell A did not reach health -- the capture is the new failure surface: read $D/bootA.txt + the serve log for the capture-window traceback [the r385 honest risks: the closure's capture-path proof, the draft KV groups during capture, the graph-pool memory]; the r383 spec core is proven, so a death here is a NEW graph-path defect class to record honestly) $(date -u +%H:%M:%SZ)"; GATE_FAIL=$((GATE_FAIL+1))
fi
free -g > "$D/ram_after_bootA.txt" 2>/dev/null || true

if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED"; then
  echo "R386_A_IDENTITY_OK ($SERVED)"
else
  echo "R386_A_IDENTITY: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- THE GRAPH GATES (the r385 capture points 1-4; every form from
# recorded bytes: the r26 bank + the r385 bank + the wheel source) ----
GPL=$(gcount "graph posture cudagraph_mode=FULL_DECODE_ONLY")
echo "graph_posture_FULL_lines=$GPL (expect >= 2: the APIServer + the EngineCore/worker echoes -- the r26-banked form)" | tee -a "$D/markers.txt"
[ "${GPL:-0}" -ge 2 ] \
  && echo "R386_A_POSTURE_OK (the graph posture line x$GPL: cudagraph_mode=FULL_DECODE_ONLY -- THE RESOLUTION-SURVIVED PROOF, the r385 expectation [the composite min UNIFORM_BATCH does not downgrade it] measured live)" \
  || { echo "R386_A_POSTURE: FAIL (FULL_DECODE_ONLY posture lines='$GPL' < 2 -- the resolver downgraded or the flag never reached the engine; read $D/bootA.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }
GPT=$(gcount "(VLLM_XPU_ENABLE_XPU_GRAPH=True)")
[ "${GPT:-0}" -ge 2 ] \
  || { echo "R386_A_GRAPHTOKEN: FAIL (the posture lines do not carry True: '$GPT')"; GATE_FAIL=$((GATE_FAIL+1)); }
W13BAN=$(gcount "W13b fused draft decode armed")
echo "w13b_banner_lines=$W13BAN (expect >= 2: one per TP rank -- the arm fires at the Qwen4ExpMTP.load_weights seam in each worker)" | tee -a "$D/markers.txt"
[ "${W13BAN:-0}" -ge 2 ] \
  && echo "R386_A_W13B_ARMED_OK (the armed banner x$W13BAN -- _install_fused_draft() patched QSAMetadataBuilder in both workers: the flag + the relaunch closure attached)" \
  || { echo "R386_A_W13B_ARMED: FAIL (banner lines='$W13BAN' < 2 -- the arm never fired or fired on one rank only; read the serve log for 'W13b install failed')"; GATE_FAIL=$((GATE_FAIL+1)); }
W13BF=$(gcount "W13b install failed")
[ "${W13BF:-0}" = "0" ] \
  || { echo "R386_A_W13B_INSTALL: FAIL (install-failure lines='$W13BF' -- the arm failed, the draft stays per-step)"; GATE_FAIL=$((GATE_FAIL+1)); }
W13BR=$(gcount "W13b: metadata without a relaunch closure")
[ "${W13BR:-0}" = "0" ] \
  || { echo "R386_A_W13B_REFUSAL: FAIL (relaunch-closure refusal lines='$W13BR' -- the closure map lost a metadata; the honest runtime guard fired)"; GATE_FAIL=$((GATE_FAIL+1)); }
FBFALL=$(gcount "Fused multi-step draft decode is not supported")
echo "fused_fallback_lines_cellA=$FBFALL (MUST be 0 -- THE FUSED-PATH GATE: the :120 fallback's ABSENCE is the proof the unsupported set EMPTIED under the W13b patch)" | tee -a "$D/markers.txt"
if [ "${FBFALL:-1}" = "0" ]; then
  echo "R386_A_FUSEDPATH_OK (ZERO :120 fallback lines -- the fused path taken: QSAMetadataBuilder declares the update flag, the speculator's fused loop runs the k steps in ONE captured FULL graph)"
else
  echo "R386_A_FUSEDPATH: FAIL ($FBFALL fallback lines on the W13b cell -- the arm failed to empty the unsupported set; read the W13b banner counts + the serve log)"; GATE_FAIL=$((GATE_FAIL+1))
fi
SPECAP=$(gcount "Capturing model for speculator")
echo "speculator_capture_lines=$SPECAP (expect >= 2: one per TP rank -- the CELL-C law satisfied: the target captured, so the speculator captured)" | tee -a "$D/markers.txt"
[ "${SPECAP:-0}" -ge 2 ] \
  && echo "R386_A_SPECCAP_OK (the speculator capture x$SPECAP -- speculator.py:151 under use_workspace_lane, the target's needs_capture() True first)" \
  || { echo "R386_A_SPECCAP: FAIL (speculator capture lines='$SPECAP' < 2 -- the speculator graphs never captured; read the capture window)"; GATE_FAIL=$((GATE_FAIL+1)); }
TGTBAR=$(gcount "Capturing CUDA graphs (FULL)")
SPECBARS=$(gcount "Capturing prefill CUDA graphs")
SPECBARS2=$(gcount "Capturing decode CUDA graphs")
echo "capture_bars_cellA: target_FULL_bars=$TGTBAR spec_prefill=$SPECBARS spec_decode=$SPECBARS2 (the target decode manager + the speculator's prefill/decode managers -- the sizes census BANKED raw, derived at the analysis from THIS run's bytes)" | tee -a "$D/markers.txt"
if [ "${TGTBAR:-0}" -ge 1 ] && [ "${SPECBARS:-0}" -ge 1 ] && [ "${SPECBARS2:-0}" -ge 1 ]; then
  echo "R386_A_BARS_OK (all three capture surfaces present: the target FULL bars + the speculator prefill + decode bars)"
else
  echo "R386_A_BARS: FAIL (target='$TGTBAR' prefill='$SPECBARS' decode='$SPECBARS2' -- a capture surface missing; the sizes census derives from the banked window either way)"; GATE_FAIL=$((GATE_FAIL+1))
fi
capture_window_bank "$D/capture_window_cellA.txt"

# ---- cell A THE SPEC GATES (the r383 set verbatim) ----
ARGS4=0
for pat in "'speculative_config': {'method': 'mtp'" \
           "'num_speculative_tokens': 3" \
           "'draft_sample_method': 'probabilistic'" \
           "'index_share_for_mtp_iteration': True"; do
  if [ "$(gcount "$pat")" -ge 1 ]; then ARGS4=$((ARGS4+1)); fi
done
echo "spec_args_echo_fields=$ARGS4/4" | tee -a "$D/markers.txt"
[ "$ARGS4" = "4" ] \
  && echo "R386_A_ARGS_SPEC_OK (the args echo carries the composed CLI JSON 4/4)" \
  || { echo "R386_A_ARGS_SPEC: FAIL ($ARGS4/4)"; GATE_FAIL=$((GATE_FAIL+1)); }
ECSP=$(gcount "speculative_config=SpeculativeConfig(method='mtp'")
ECNP=$(gcount "num_spec_tokens=3")
if [ "${ECSP:-0}" -ge 1 ] && [ "${ECNP:-0}" -ge 1 ]; then
  echo "R386_A_ECHO_SPEC_OK (the EngineCore echo pair)"
else
  echo "R386_A_ECHO_SPEC: FAIL ('$ECSP'/'$ECNP')"; GATE_FAIL=$((GATE_FAIL+1))
fi
DRES=$(gcount "Resolved architecture: Qwen4ExpMTP")
TRES=$(gcount "Resolved architecture: Qwen4MoeForConditionalGeneration")
docker exec $CNAME grep -n -B3 -A8 "Resolved architecture: Qwen4" /root/serve_full.log > "$D/draftload_window_cellA.txt" 2>/dev/null || true
docker exec $CNAME grep -n -B2 -A4 "Overriding draft model max model len" /root/serve_full.log >> "$D/draftload_window_cellA.txt" 2>/dev/null || true
echo "draft_resolution: draft=Qwen4ExpMTP:$DRES target=Qwen4MoeForConditionalGeneration:$TRES" | tee -a "$D/markers.txt"
if [ "${DRES:-0}" = "1" ] && [ "${TRES:-0}" -ge 1 ]; then
  echo "R386_A_DRAFTRES_OK (the fork's own resolution pair)"
else
  echo "R386_A_DRAFTRES: FAIL ('$DRES'/'$TRES')"; GATE_FAIL=$((GATE_FAIL+1))
fi
DLEN=$(gcount "Overriding draft model max model len from 1048576 to 262144")
[ "${DLEN:-0}" -ge 1 ] \
  && echo "R386_A_DRAFTLEN_OK (the draft max-len clamp x$DLEN)" \
  || { echo "R386_A_DRAFTLEN: FAIL ('$DLEN')"; GATE_FAIL=$((GATE_FAIL+1)); }
KW=$(gcount "Enabling num_speculative_tokens > 1 will run")
[ "${KW:-0}" -ge 1 ] \
  && echo "R386_A_KWARN_OK (the k>1 warning x$KW)" \
  || { echo "R386_A_KWARN: FAIL ('$KW')"; GATE_FAIL=$((GATE_FAIL+1)); }
DKW=$(gcount "is enabled but no KV cache group could be identified as the draft model's")
echo "spec_posture_records_cellA: draft_kv_group_warn=$DKW (banked, never gated -- the kv_cache_utils.py:2206 class)" | tee -a "$D/markers.txt"

# ---- cell A champion axes (the r383 set verbatim) ----
CNONE=$(gcount "CompilationMode.NONE")
[ "${CNONE:-0}" -ge 1 ] \
  || { echo "R386_A_COMPILE: FAIL (no CompilationMode.NONE -- mode:none lost; the ladder JSON carries it)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${CNONE:-0}" -ge 1 ] && echo "R386_A_COMPILE_OK (CompilationMode.NONE -- NO torch.compile, the r24/p32 law intact under graphs)"
DBF=$(gcount "dtype=torch.bfloat16")
[ "${DBF:-0}" -ge 1 ] || { echo "R386_A_DTYPE: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${DBF:-0}" -ge 1 ] && echo "R386_A_DTYPE_OK (dtype=torch.bfloat16 x$DBF)"
KVEA=$(gcount "kv_cache_dtype=fp8_e4m3")
[ "${KVEA:-0}" -ge 1 ] || { echo "R386_A_KVD_ECHO: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${KVEA:-0}" -ge 1 ] && echo "R386_A_KVD_ECHO_OK (kv_cache_dtype=fp8_e4m3 x$KVEA)"
KVSA=$(gcount "Using fp8_e4m3 data type to store kv cache")
[ "${KVSA:-0}" -ge 1 ] || { echo "R386_A_KVD_STORE: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${KVSA:-0}" -ge 1 ] && echo "R386_A_KVD_STORE_OK (the fp8 store line x$KVSA)"
MXTOTA=$(gcount "QSA main-KV cache:")
[ "${MXTOTA:-0}" = "0" ] \
  || { echo "R386_A_MXOFF: FAIL ($MXTOTA main-KV records on the fp8 cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${MXTOTA:-0}" = "0" ] && echo "R386_A_MXOFF_OK (ZERO main-KV records)"
QTA=$(gcount "Quantized .* layers of types:")
echo "quantlines_cellA: total_lines=$QTA (must be 0)" | tee -a "$D/markers.txt"
if [ "${QTA:-0}" = "0" ]; then
  echo "R386_A_QUANTOFF_OK (ZERO Quantized lines)"
else
  echo "R386_A_QUANTOFF: FAIL ($QTA)"; GATE_FAIL=$((GATE_FAIL+1))
fi
MSD=$(gcount "mamba_ssm_cache_dtype': 'float16'")
MSB=$(gcount "Setting attention block size to 1152 tokens")
MSP=$(gcount "Padding mamba page size by 2.86%")
if [ "${MSD:-0}" -ge 1 ] && [ "${MSB:-0}" -ge 2 ] && [ "${MSP:-0}" -ge 2 ]; then
  echo "R386_A_MAMBA_OK (mamba dtype + the SPEC-posture geometry 1152/2.86% -- the r383-recorded spec geometry holds under graphs)"
else
  echo "R386_A_MAMBA: FAIL (dtype='$MSD' 1152='$MSB' padding='$MSP' -- the r383 record 1/2/2)"; GATE_FAIL=$((GATE_FAIL+1))
fi
TLG=$(gcount "cache_pages=3932160")
TLB=$(gcount "cache_pages=2097152")
if [ "${TLG:-0}" -ge 1 ] && [ "${TLB:-0}" = "0" ]; then
  echo "R386_A_LAYERLOG_OK (the 15 GiB tier x$TLG + zero 8 GB defaults)"
else
  echo "R386_A_LAYERLOG: FAIL ('$TLG'/'$TLB')"; GATE_FAIL=$((GATE_FAIL+1))
fi
IDXA=$(gcount "QSA indexer cache: raw_key=bfloat16 compressed=float8_e4m3fn source=fp8")
IDXAD=$(gcount "QSA indexer cache: raw_key=bfloat16 compressed=bfloat16 source=auto")
docker exec $CNAME grep -n "QSA indexer cache:" /root/serve_full.log > "$D/idx_records_cellA.txt" 2>/dev/null || true
echo "idx_records_cellA: fp8_lines=$IDXA auto_lines=$IDXAD" | tee -a "$D/markers.txt"
if [ "${IDXA:-0}" -ge 1 ] && [ "${IDXAD:-0}" = "0" ]; then
  echo "R386_A_IDXD_RECORD_OK (the champion idx posture)"
else
  echo "R386_A_IDXD_RECORD: FAIL ('$IDXA'/'$IDXAD')"; GATE_FAIL=$((GATE_FAIL+1))
fi
IDXW=$(gcount "Unknown vLLM environment variable detected: VLLM_QSA_INDEXER_KV_DTYPE")
[ "${IDXW:-0}" -ge 1 ] || { echo "R386_A_IDXD_ENVWARN: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${IDXW:-0}" -ge 1 ] && echo "R386_A_IDXD_ENVWARN_OK (x$IDXW)"

# ---- cell A the process-environ census (THE PASSTHROUGH PROOF at the
# process level + the graph flag + the idx env; pids_seen guard) ----
docker exec $CNAME bash -c 'for p in $( (pgrep -f "vllm serve"; pgrep -f EngineCore) | sort -un ); do c=$(cat /proc/$p/comm 2>/dev/null); [ "$c" = bash ] && continue; echo "== pid $p comm=$c"; tr "\0" "\n" < /proc/$p/environ | grep -E "^(VLLM_QSA_INDEXER_KV_DTYPE|VLLM_PLE_CACHE_GB|IEXP_QSA_FUSED_TOPK|IEXP_W13B|VLLM_XPU_ENABLE_XPU_GRAPH)="; done' \
  > "$D/process_env_cellA.txt" 2>&1 || true
cat "$D/process_env_cellA.txt"
PIDSA=$(grep -c "^== pid" "$D/process_env_cellA.txt" 2>/dev/null || true)
PIDSA=$(echo "${PIDSA:-0}" | head -1)
W13BENV=$(grep -c "^IEXP_W13B=1$" "$D/process_env_cellA.txt" 2>/dev/null || true)
W13BENV=$(echo "${W13BENV:-0}" | head -1)
XPUENV=$(grep -c "^VLLM_XPU_ENABLE_XPU_GRAPH=1$" "$D/process_env_cellA.txt" 2>/dev/null || true)
XPUENV=$(echo "${XPUENV:-0}" | head -1)
IDXENVA=$(grep -c "^VLLM_QSA_INDEXER_KV_DTYPE=fp8$" "$D/process_env_cellA.txt" 2>/dev/null || true)
IDXENVA=$(echo "${IDXENVA:-0}" | head -1)
echo "cellA_environ_census: pids=$PIDSA w13b_env=$W13BENV xpu_graph_env=$XPUENV idx_env=$IDXENVA" | tee -a "$D/markers.txt"
if [ "${PIDSA:-0}" -ge 1 ] && [ "${W13BENV:-0}" -ge 1 ] && [ "${XPUENV:-0}" -ge 1 ] && [ "${IDXENVA:-0}" -ge 1 ]; then
  echo "R386_A_ENV_OK ($PIDSA processes censused: IEXP_W13B=1 [THE PASSTHROUGH PROOF -- the r386 delta's only job] + VLLM_XPU_ENABLE_XPU_GRAPH=1 + the idx env all present in the serve process environ)"
else
  echo "R386_A_ENV: FAIL (pids='$PIDSA' w13b='$W13BENV' xpu='$XPUENV' idx='$IDXENVA' -- the passthrough or the graph env never reached the serve process; read $D/process_env_cellA.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

docker cp $CNAME:/root/serve_full.log "$D/serve.log" >/dev/null 2>&1 || \
  docker exec $CNAME cat /root/serve_full.log > "$D/serve.log" 2>/dev/null || true
echo "== cell A KV pool arithmetic (bank) =="
kv_pool_capture "$D/serve.log" "$D/kv_pool_cellA.txt"
TOKA=$(kv_tokens "$D/serve.log")
echo "kv_tokens_cellA=${TOKA:-absent} (the r383 spec-off-graph cell measured 323,205; the graph pools are a NEW consumer -- the A/B delta at cell B splits it, capture point 6)" | tee -a "$D/markers.txt"
if [ -n "${TOKA:-}" ] && [ "$TOKA" -ge 250000 ]; then
  echo "R386_A_POOL_OK (cell A: $TOKA tokens >= the 250,000 floor)"
elif [ -n "${TOKA:-}" ]; then
  echo "R386_A_POOL: FAIL (cell A: $TOKA < 250,000 -- the graph capture consumed the KV budget beyond the honest band; read $D/kv_pool_cellA.txt)"; GATE_FAIL=$((GATE_FAIL+1))
else
  echo "R386_A_POOL: FAIL (no XPU KV cache size line)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- cell A generations (the e2e proof THROUGH the captured fused
# draft loop -- the battery is the first-request warmup order proof,
# risk (d)) ----
text_battery "$D" "$SERVED"
cp "$D/probe.out" "$D/probe_cellA.out" 2>/dev/null || true
cp "$D/probe.sha256" "$D/probe_cellA.sha256" 2>/dev/null || true

# ---- THE ACCEPTANCE GATE (capture point 5: the line + accepted>0 +
# rates_n=3 + THE BAND: mean >= 2.30 + pos1 >= 0.75 -- the r383 band
# 2.45-2.67/0.818-0.884 with the honest floor margin; the r384
# determinism law makes the fused path's acceptance the W13b closure's
# correctness proof: identical logits = identical acceptance) ----
sleep 20
docker exec $CNAME grep -n "SpecDecoding metrics:" /root/serve_full.log > "$D/spec_metrics_cellA.txt" 2>/dev/null || true
docker cp $CNAME:/root/serve_full.log "$D/serve.log" >/dev/null 2>&1 || true
grep -n "SpecDecoding metrics:" "$D/serve.log" >> "$D/spec_metrics_cellA.txt" 2>/dev/null || true
sort -u -o "$D/spec_metrics_cellA.txt" "$D/spec_metrics_cellA.txt"
cat "$D/spec_metrics_cellA.txt"
ACCPARSE_A=$(accept_parse "$D/spec_metrics_cellA.txt")
echo "R386_A_$ACCPARSE_A" | tee -a "$D/markers.txt"
ACLN_A=$(echo "$ACCPARSE_A" | grep -o "lines=[0-9]*" | cut -d= -f2)
ACAC_A=$(echo "$ACCPARSE_A" | grep -o "accepted=[0-9]*" | cut -d= -f2)
ACRN_A=$(echo "$ACCPARSE_A" | grep -o "rates_n=[0-9]*" | cut -d= -f2)
ACMEAN_A=$(echo "$ACCPARSE_A" | grep -o "mean_len=[0-9.]*" | cut -d= -f2)
ACPOS1_A=$(echo "$ACCPARSE_A" | grep -o "pos1=[0-9.]*" | cut -d= -f2)
BANDOK=1
[ -n "${ACLN_A:-}" ] && [ "${ACLN_A:-0}" -ge 1 ] || BANDOK=0
[ -n "${ACAC_A:-}" ] && [ "${ACAC_A:-0}" -gt 0 ] || BANDOK=0
[ "${ACRN_A:-x}" = "3" ] || BANDOK=0
python3 -c 'import sys
ok = 1
try:
    if float(sys.argv[1]) < 2.30: ok = 0
    if float(sys.argv[2]) < 0.75: ok = 0
except (ValueError, IndexError):
    ok = 0
sys.exit(0 if ok else 1)' "${ACMEAN_A:-NA}" "${ACPOS1_A:-NA}" || BANDOK=0
if [ "$BANDOK" = "1" ]; then
  echo "R386_A_ACCEPT_OK (THE ACCEPTANCE GATE GREEN: lines=$ACLN_A accepted=$ACAC_A rates_n=$ACRN_A mean=$ACMEAN_A pos1=$ACPOS1_A -- IN the r383 band class [run 2 banked mean 2.45-2.67, pos1 0.818-0.884; the r384 law: deterministic under temp-0, so the fused path's acceptance is the closure's correctness proof]; a collapse would fail the band MASSIVELY, these floors never tune)"
else
  echo "R386_A_ACCEPT: FAIL (lines='${ACLN_A:-absent}' accepted='${ACAC_A:-absent}' rates_n='${ACRN_A:-absent}' mean='${ACMEAN_A:-absent}' pos1='${ACPOS1_A:-absent}' -- a never-accepting draft is a wiring defect; a BELOW-BAND value is the wrong-logits family [the r24/p32 signature] = the W13b closure corrupted the draft path = RED; read $D/spec_metrics_cellA.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# the fused-selection + throughput records (bank)
FUSEDN=$(gcount "_qsa_topk_expand")
echo "R386_A_FUSED_KERNEL_LINES=${FUSEDN:-0}" | tee -a "$D/markers.txt"
docker exec $CNAME grep -n "Avg generation throughput" /root/serve_full.log > "$D/throughput_cellA.txt" 2>/dev/null || true
docker stats --no-stream $CNAME > "$D/ctr_stats_cellA.txt" 2>/dev/null || true

# ===================== CELL B: the r383 spec posture VERBATIM =====================
echo "R386_CELLB_BEGIN (the r383 spec posture on the r386 build: ARC_SPEC=3 + ARC_SPEC_INDEX_SHARE=1, graph=0, IEXP_W13B unset -- the delta's default-identity proof at the spec posture + the graph-off baseline of the A/B)"
docker rm -f $CNAME >/dev/null 2>&1
free -g > "$D/ram_between_cells.txt" 2>/dev/null || true
env ARC_IMAGE=$IMG ARC_NAME=$CNAME \
    ARC_MODEL=$MODELM ARC_SERVED=$SERVED \
    ARC_TEXTONLY=1 ARC_SPEC=3 ARC_SPEC_INDEX_SHARE=1 ARC_GRAPH=0 ARC_LMC=0 \
    ARC_PLE_NVME=$PLE \
    ARC_PLE_CACHE_GB=$CACHE_GB \
    ARC_QSA_FUSED=1 \
    ARC_INDEXER_KV_DTYPE=fp8 \
    ARC_KVDTYPE=fp8_e4m3 \
    bash $R/serve_arc_b70.sh > "$D/bootB.txt" 2>&1
grep -q "ARC_SERVE_P7 textonly=1 compile=none topk=fused plecache=15g idxdtype=fp8" "$D/bootB.txt" \
  || { echo "R386_B_P7LINE: FAIL (the P7 line does not show compile=none on the graph-off cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_P7 textonly=1 compile=none topk=fused plecache=15g idxdtype=fp8" "$D/bootB.txt" \
  && echo "R386_B_P7LINE_OK (bootB: compile=none -- the r383 eager posture)"
grep -q "ARC_SERVE_LAUNCHED .*graph=0 spec=3 gmu=" "$D/bootB.txt" \
  || { echo "R386_B_LAUNCH: FAIL (the launch echo does not show graph=0 spec=3)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED .*graph=0 spec=3 gmu=" "$D/bootB.txt" \
  && echo "R386_B_LAUNCH_OK (bootB: graph=0 spec=3 -- the r383 posture verbatim)"
grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven> qcfg= graph=0" "$D/bootB.txt" \
  || { echo "R386_B_QCFG_BOOT: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_SKIN family=qwen4" "$D/bootB.txt" \
  || { echo "R386_B_SKIN: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED" "$D/bootB.txt" \
  || { echo "R386_B_LAUNCH: FAIL (no launch echo)"; GATE_FAIL=$((GATE_FAIL+1)); }

if boot_wait "cellB_spec_eager"; then
  echo "R386_B_BOOT_OK (cell B health-200 -- the r383 spec posture on the r386 build) $(date -u +%H:%M:%SZ)"
else
  echo "R386_B_BOOT: FAIL (cell B did not reach health -- the delta disturbed the DEFAULT path: read $D/bootB.txt + the r383 bytes at serve_arc_b70.sh.r383bak) $(date -u +%H:%M:%SZ)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED"; then
  echo "R386_B_IDENTITY_OK"
else
  echo "R386_B_IDENTITY: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi
docker cp $CNAME:/root/serve_full.log "$D/serveB.log" >/dev/null 2>&1 || \
  docker exec $CNAME cat /root/serve_full.log > "$D/serveB.log" 2>/dev/null || true

# ---- cell B THE W13B-UNSET PROOFS (the delta's default-identity at
# the engine surface) ----
W13BB=$(grep -c "W13b fused draft decode armed" "$D/serveB.log" 2>/dev/null || true)
W13BB=$(echo "${W13BB:-0}" | head -1)
echo "w13b_banner_lines_cellB=$W13BB (must be 0 -- the knob unset, the arm inert)" | tee -a "$D/markers.txt"
[ "${W13BB:-0}" = "0" ] \
  && echo "R386_B_W13B_UNSET_OK (ZERO armed banners -- the default path carries no arm)" \
  || { echo "R386_B_W13B_UNSET: FAIL ($W13BB banners on the knob-unset cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
FBFB=$(grep -c "Fused multi-step draft decode is not supported" "$D/serveB.log" 2>/dev/null || true)
FBFB=$(echo "${FBFB:-0}" | head -1)
echo "fused_fallback_lines_cellB=$FBFB (expect >= 1 -- the r383 record: the :120 fallback fires per rank on the unpatched builder)" | tee -a "$D/markers.txt"
[ "${FBFB:-0}" -ge 1 ] \
  && echo "R386_B_FALLBACK_OK (the :120 fallback x$FBFB -- the r383 fallback posture reproduced on the r386 build)" \
  || { echo "R386_B_FALLBACK: FAIL ('$FBFB' -- the fallback line ABSENT on the graph-off W13b-unset cell: either the arm leaked or the posture changed)"; GATE_FAIL=$((GATE_FAIL+1)); }
SPECAPB=$(grep -c "Capturing model for speculator" "$D/serveB.log" 2>/dev/null || true)
SPECAPB=$(echo "${SPECAPB:-0}" | head -1)
echo "speculator_capture_lines_cellB=$SPECAPB (must be 0 -- the cell-C law: graph-off = no speculator graphs)" | tee -a "$D/markers.txt"
[ "${SPECAPB:-0}" = "0" ] \
  && echo "R386_B_NOGRAPH_OK (ZERO speculator capture lines -- the r383 record reproduced)" \
  || { echo "R386_B_NOGRAPH: FAIL ($SPECAPB capture lines on the graph-off cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
GPLB=$(grep -c "graph posture cudagraph_mode=NONE" "$D/serveB.log" 2>/dev/null || true)
GPLB=$(echo "${GPLB:-0}" | head -1)
[ "${GPLB:-0}" -ge 1 ] \
  && echo "R386_B_POSTURE_OK (the NONE posture line x$GPLB -- the r383-banked form)" \
  || { echo "R386_B_POSTURE: FAIL ('$GPLB' NONE posture lines)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- cell B the spec gates (the r383 set) ----
# r386 fix (post-run): the as-run form incremented ARGB while the init
# and the test read ARGS_B -- a self-referential counter that can only
# ever read 0 (the as-run RED's one gate; the substance re-derived 4/4
# on the banked serveB.log before this fix -- the prove-gates-on-
# banked-logs law). ONE name (BARGS_N) at init, increment, and test.
BARGS_N=0
for pat in "'speculative_config': {'method': 'mtp'" \
           "'num_speculative_tokens': 3" \
           "'draft_sample_method': 'probabilistic'" \
           "'index_share_for_mtp_iteration': True"; do
  if [ "$(grep -c -F "$pat" "$D/serveB.log" 2>/dev/null || true)" -ge 1 ]; then BARGS_N=$((BARGS_N+1)); fi
done
[ "$BARGS_N" = "4" ] \
  && echo "R386_B_ARGS_SPEC_OK (4/4)" \
  || { echo "R386_B_ARGS_SPEC: FAIL ($BARGS_N/4)"; GATE_FAIL=$((GATE_FAIL+1)); }
DRESB=$(grep -c "Resolved architecture: Qwen4ExpMTP" "$D/serveB.log" 2>/dev/null || true)
DRESB=$(echo "${DRESB:-0}" | head -1)
[ "${DRESB:-0}" = "1" ] \
  && echo "R386_B_DRAFTRES_OK" \
  || { echo "R386_B_DRAFTRES: FAIL ('$DRESB')"; GATE_FAIL=$((GATE_FAIL+1)); }
KW_B=$(grep -c "Enabling num_speculative_tokens > 1 will run" "$D/serveB.log" 2>/dev/null || true)
[ "${KW_B:-0}" -ge 1 ] || { echo "R386_B_KWARN: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- cell B the champion axes ----
KVEB=$(grep -c "kv_cache_dtype=fp8_e4m3" "$D/serveB.log" 2>/dev/null || true)
KVEB=$(echo "${KVEB:-0}" | head -1)
[ "${KVEB:-0}" -ge 1 ] || { echo "R386_B_KVD_ECHO: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
KVS=$(grep -c "Using fp8_e4m3 data type to store kv cache" "$D/serveB.log" 2>/dev/null || true)
[ "${KVS:-0}" -ge 1 ] || { echo "R386_B_KVD_STORE: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
MXB=$(grep -c "QSA main-KV cache:" "$D/serveB.log" 2>/dev/null || true)
[ "${MXB:-0}" = "0" ] || { echo "R386_B_MXOFF: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
QTB=$(grep -c "Quantized .* layers of types:" "$D/serveB.log" 2>/dev/null || true)
[ "${QTB:-0}" = "0" ] || { echo "R386_B_QUANTOFF: FAIL ($QTB)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${QTB:-0}" = "0" ] && echo "R386_B_QUANTOFF_OK (ZERO Quantized lines)"
MSBB=$(grep -c "Setting attention block size to 1152 tokens" "$D/serveB.log" 2>/dev/null || true)
[ "${MSBB:-0}" -ge 2 ] || { echo "R386_B_MAMBA: FAIL (1152 lines='$MSBB')"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${MSBB:-0}" -ge 2 ] && echo "R386_B_MAMBA_OK (the spec geometry 1152 reproduced)"
TLGB=$(grep -c "cache_pages=3932160" "$D/serveB.log" 2>/dev/null || true)
[ "${TLGB:-0}" -ge 1 ] || { echo "R386_B_LAYERLOG: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
IDXB=$(grep -c "QSA indexer cache: raw_key=bfloat16 compressed=float8_e4m3fn source=fp8" "$D/serveB.log" 2>/dev/null || true)
[ "${IDXB:-0}" -ge 1 ] || { echo "R386_B_IDXD: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }

# cell B the environ census (IEXP_W13B MUST be absent -- the knob-unset
# proof at the process level)
docker exec $CNAME bash -c 'for p in $( (pgrep -f "vllm serve"; pgrep -f EngineCore) | sort -un ); do c=$(cat /proc/$p/comm 2>/dev/null); [ "$c" = bash ] && continue; echo "== pid $p comm=$c"; tr "\0" "\n" < /proc/$p/environ | grep -E "^(VLLM_QSA_INDEXER_KV_DTYPE|IEXP_W13B|VLLM_XPU_ENABLE_XPU_GRAPH)="; done' \
  > "$D/process_env_cellB.txt" 2>&1 || true
W13BENVB=$(grep -c "^IEXP_W13B=" "$D/process_env_cellB.txt" 2>/dev/null || true)
W13BENVB=$(echo "${W13BENVB:-0}" | head -1)
PIDSB=$(grep -c "^== pid" "$D/process_env_cellB.txt" 2>/dev/null || true)
PIDSB=$(echo "${PIDSB:-0}" | head -1)
IDXENVB=$(grep -c "^VLLM_QSA_INDEXER_KV_DTYPE=fp8$" "$D/process_env_cellB.txt" 2>/dev/null || true)
IDXENVB=$(echo "${IDXENVB:-0}" | head -1)
echo "cellB_environ_census: pids=$PIDSB w13b_env_lines=$W13BENVB idx_env=$IDXENVB" | tee -a "$D/markers.txt"
if [ "${PIDSB:-0}" -ge 1 ] && [ "${W13BENVB:-1}" = "0" ] && [ "${IDXENVB:-0}" -ge 1 ]; then
  echo "R386_B_ENV_OK ($PIDSB processes censused: ZERO IEXP_W13B lines -- the knob-unset proof at the process level + the idx env present)"
else
  echo "R386_B_ENV: FAIL (pids='$PIDSB' w13b='$W13BENVB' idx='$IDXENVB')"; GATE_FAIL=$((GATE_FAIL+1))
fi

echo "== cell B KV pool arithmetic (bank) =="
kv_pool_capture "$D/serveB.log" "$D/kv_pool_cellB.txt"
TOKB=$(kv_tokens "$D/serveB.log")
echo "kv_tokens_cellB=${TOKB:-absent} (the r383 cell A measured 323,205 -- the graph-off spec pool; the A/B delta vs cell A is the graph+capture memory cost record)" | tee -a "$D/markers.txt"
if [ -n "${TOKB:-}" ] && [ "$TOKB" -ge 250000 ]; then
  echo "R386_B_POOL_OK (cell B: $TOKB tokens >= the 250,000 floor; the r383 band 323,205)"
elif [ -n "${TOKB:-}" ]; then
  echo "R386_B_POOL: FAIL (cell B: $TOKB < 250,000 -- the spec posture lost capacity vs the r383 record)"; GATE_FAIL=$((GATE_FAIL+1))
else
  echo "R386_B_POOL: FAIL (no XPU KV cache size line)"; GATE_FAIL=$((GATE_FAIL+1))
fi

text_battery "$D" "$SERVED"
cp "$D/probe.out" "$D/probe_cellB.out" 2>/dev/null || true
cp "$D/probe.sha256" "$D/probe_cellB.sha256" 2>/dev/null || true

# cell B the acceptance record + THE BAND (the r383 posture's own band)
sleep 20
docker exec $CNAME grep -n "SpecDecoding metrics:" /root/serve_full.log > "$D/spec_metrics_cellB.txt" 2>/dev/null || true
grep -n "SpecDecoding metrics:" "$D/serveB.log" >> "$D/spec_metrics_cellB.txt" 2>/dev/null || true
sort -u -o "$D/spec_metrics_cellB.txt" "$D/spec_metrics_cellB.txt"
cat "$D/spec_metrics_cellB.txt"
ACCPARSE_B=$(accept_parse "$D/spec_metrics_cellB.txt")
echo "R386_B_$ACCPARSE_B" | tee -a "$D/markers.txt"
ACLN_B=$(echo "$ACCPARSE_B" | grep -o "lines=[0-9]*" | cut -d= -f2)
ACAC_B=$(echo "$ACCPARSE_B" | grep -o "accepted=[0-9]*" | cut -d= -f2)
ACRN_B=$(echo "$ACCPARSE_B" | grep -o "rates_n=[0-9]*" | cut -d= -f2)
ACMEAN_B=$(echo "$ACCPARSE_B" | grep -o "mean_len=[0-9.]*" | cut -d= -f2)
ACPOS1_B=$(echo "$ACCPARSE_B" | grep -o "pos1=[0-9.]*" | cut -d= -f2)
BANDBOK=1
[ -n "${ACLN_B:-}" ] && [ "${ACLN_B:-0}" -ge 1 ] || BANDBOK=0
[ -n "${ACAC_B:-}" ] && [ "${ACAC_B:-0}" -gt 0 ] || BANDBOK=0
[ "${ACRN_B:-x}" = "3" ] || BANDBOK=0
python3 -c 'import sys
ok = 1
try:
    if float(sys.argv[1]) < 2.30: ok = 0
    if float(sys.argv[2]) < 0.75: ok = 0
except (ValueError, IndexError):
    ok = 0
sys.exit(0 if ok else 1)' "${ACMEAN_B:-NA}" "${ACPOS1_B:-NA}" || BANDBOK=0
if [ "$BANDBOK" = "1" ]; then
  echo "R386_B_ACCEPT_OK (the r383-posture acceptance IN the band: lines=$ACLN_B accepted=$ACAC_B rates_n=$ACRN_B mean=$ACMEAN_B pos1=$ACPOS1_B)"
else
  echo "R386_B_ACCEPT: FAIL (lines='${ACLN_B:-absent}' accepted='${ACAC_B:-absent}' rates_n='${ACRN_B:-absent}' mean='${ACMEAN_B:-absent}' pos1='${ACPOS1_B:-absent}' -- the graph-off cell left the r383 band; read $D/spec_metrics_cellB.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
docker exec $CNAME grep -n "Avg generation throughput" /root/serve_full.log > "$D/throughput_cellB.txt" 2>/dev/null || true
docker stats --no-stream $CNAME > "$D/ctr_stats_cellB.txt" 2>/dev/null || true

# ---- THE A/B RECORD (never a gate on identity; the deltas are the
# deliverable) ----
if [ -s "$D/probe_cellB.out" ] && [ -s "$D/probe_cellA.out" ]; then
  {
    echo "== spec+graph A/B (cell A: W13b+FULL_DECODE_ONLY vs cell B: the r383 spec posture), 3 prompts =="
    diff <(grep "^PROMPT_FULL" "$D/probe_cellA.out") <(grep "^PROMPT_FULL" "$D/probe_cellB.out") \
      && echo "COMPARE: BYTE-IDENTICAL generations on all 3 prompts (the fused captured path reproduced the fallback outputs exactly -- the strongest correctness signal, deterministic per the r384 law)" \
      || echo "COMPARE: DIVERGED (the fused-vs-fallback sampled-path divergence record; identity is never a gate; the P7.8 faces measure quality)"
    echo "kv_tokens cellA(W13b+graph)=${TOKA:-absent} cellB(r383_spec_posture)=${TOKB:-absent}"
    if [ -n "${TOKA:-}" ] && [ -n "${TOKB:-}" ]; then
      echo "ab_pool_delta=$((TOKA - TOKB)) tokens (cell A minus cell B -- THE GRAPH+CAPTURE MEMORY COST, capture point 6: the graph pools + the 107-size capture sets re-attributed against the r384 residue split)"
    fi
    echo "acceptance cellA: $ACCPARSE_A"
    echo "acceptance cellB: $ACCPARSE_B"
    echo "fused/fallback: cellA_fallback_lines=$FBFALL cellB_fallback_lines=$FBFB cellA_banner=$W13BAN cellB_banner=$W13BB"
  } > "$D/ab_compare.txt" 2>&1
  cat "$D/ab_compare.txt"
fi
[ -n "${TOKA:-}" ] && [ -n "${TOKB:-}" ] \
  && echo "ab_pool_delta=$((TOKA - TOKB)) tokens (A=$TOKA W13b+graph vs B=$TOKB r383-spec; the graph+capture memory cost record)" | tee -a "$D/markers.txt"

docker rm -f $CNAME >/dev/null 2>&1
free -g > "$D/ram_after.txt" 2>/dev/null || true

TBA=$(grep -c "Traceback (most recent call last)" "$D/serve.log" 2>/dev/null || true)
TBA=$(echo "${TBA:-0}" | head -1)
[ "$TBA" = "0" ] || { echo "R386_A_TRACEBACK: FAIL ($TBA in cell A serve.log -- the capture window is the new surface: the r385 honest risks)"; GATE_FAIL=$((GATE_FAIL+1)); }
TBB=$(grep -c "Traceback (most recent call last)" "$D/serveB.log" 2>/dev/null || true)
TBB=$(echo "${TBB:-0}" | head -1)
[ "$TBB" = "0" ] || { echo "R386_B_TRACEBACK: FAIL ($TBB in cell B serveB.log)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- the RAM-budget gate ----
dmesg 2>/dev/null | awk -v t0="$KM" \
  '{ s = $1; gsub(/[][]/, "", s); if ((s + 0) >= (t0 + 0)) print }' \
  | grep -iE "out of memory|oom-kill|oom_reaper|killed process" \
  > "$D/oom_scan.txt" || true
OOMN=$(wc -l < "$D/oom_scan.txt")
echo "oom_lines=$OOMN" >> "$D/markers.txt" 2>/dev/null || true
echo "RAM: oom_lines=$OOMN"
if [ "$OOMN" = "0" ]; then
  echo "R386_RAM_OK (zero oom/kill lines at/after the leg mark)"
else
  echo "R386_RAM: FAIL ($OOMN oom/kill lines)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- kernel health ----
if khealth "$D" "$KM" "specgraph_ab"; then
  echo "R386_KHEALTH_OK"
else
  echo "R386_KHEALTH: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- verdict (the EXIT trap restores W14 -- r262 blocks until healthy) ----
if [ "$GATE_FAIL" = "0" ]; then
  echo "R386_SPECGRAPH_VERDICT GREEN GATE_FAIL=0 CELL_A=spec_graph_tokens_${TOKA:-NA}_mean_${ACMEAN_A:-NA}_pos1_${ACPOS1_A:-NA} CELL_B=r383_spec_tokens_${TOKB:-NA}_mean_${ACMEAN_B:-NA}_pos1_${ACPOS1_B:-NA}$( [ -n "${TOKA:-}" ] && [ -n "${TOKB:-}" ] && echo _graph_cost_delta_$((TOKA - TOKB)) ) $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R386_NEXT: the GREEN close-out (pull, bank, VERDICT + SHA256SUMS + born-redaction [the serve logs carry the mq_connect_ip class] + the docs re-tells + the r342/r346/r347/r348 freeze chain + instruments + the banking PR) -- THE FIRST INTEL-GPU SPECULATOR CAPTURE + THE FUSED DRAFT LOOP IN ONE FULL GRAPH (the W13b closure proven at the replay; the acceptance band the correctness proof; the graph memory cost the r384 residue split's new input), then P7.7b LMCache"
else
  echo "R386_SPECGRAPH_VERDICT RED GATE_FAIL=$GATE_FAIL CELL_A=spec_graph_tokens_${TOKA:-NA} CELL_B=r383_spec_tokens_${TOKB:-NA} $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R386_NEXT: read $D/serve.log + $D/serveB.log + $D/bootA.txt + $D/bootB.txt + $D/capture_window_cellA.txt + $D/spec_metrics_cellA.txt + $D/markers.txt, fix boot-loud, re-leg (the honest record; the r383 bytes restorable at serve_arc_b70.sh.r383bak if the serve build itself is the suspect)"
fi
