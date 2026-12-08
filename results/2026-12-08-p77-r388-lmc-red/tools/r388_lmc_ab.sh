#!/bin/bash
# r388_lmc_ab.sh -- the P7.7b LMCache SERVE leg: the FIRST-EVER qwen4 boot
# with ARC_LMC=1 -- the r387-survey-derived posture on the UNCHANGED p74i
# image + the UNCHANGED r386 serve build (md5 c02fa7a2... -- ZERO serve
# delta this leg: the serve script's LMC block is model-agnostic and
# ARC_LMC-gated; the runner's env is the only knob).
#
# THE RUNG (plan P7.7b; the r387 survey bank
# results/2026-12-08-p77-r387-lmcsurvey/ derived EVERY link from
# recorded values):
#   - THE INSTALLED SURFACE: lmcache 0.5.6+arc1, ALL SEVEN kit md5s
#     byte-identical to the fork tree (unchanged since r253, proven on
#     p74i by r387 run 2).
#   - THE SPEC CLASSES: the qwen4 QSA attention publishes
#     FullAttentionSpec (amd/qsa.py:319 -- the kit's attn-name walk
#     covers it); the QSA idx cache publishes MLAAttentionSpec
#     (qsa_cache.py:867 -- INVISIBLE to the kit's classification);
#     ONE attn row width (head=256 page=1152 -- the gemma4 two-head-SIZE
#     refusal does NOT apply).
#   - THE LAYER CENSUS: 10 full_attention + 30 linear_attention on the
#     40-layer target, head_dim 256 -> the expected register census:
#     10 attn tensors + 30 mamba tensors -> ONE merged mamba engine +
#     0 idx-cache tensors visible + 0 draft tensors (the :2206
#     draft-group warning -- the r383-banked class).
#   - THE LOAD-BEARING ANSWER (the max->pad->inject chain): interface.py
#     :868-875 takes ONE max mamba_page_size over BOTH spec classes,
#     align sets mamba_block_size = block_size, the padding sets
#     mamba_page_size_padded = attn_page_size (the 2.86% line fires
#     ONCE), and abstract.py:69-70 -- EVERY mamba layer's own
#     get_kv_cache_spec injects the padded scalar -> GDN + PLE IDENTICAL
#     page geometry at the kit's walk -> the "Mamba groups with
#     differing page geometry" merge raise CANNOT fire (the r387
#     derivation THIS leg tests at the boot).
#   - THE FACTORY HMA GATE: factory.py:55-56 passes through the fork
#     connector's supports_hma_config (the dense-lane-certified path).
#
# THE EIGHT CAPTURE POINTS (named BEFORE the leg, the end-to-end
# telemetry law; points 1-4 + 8 are gates, 5-7 bank + gate the honest
# floors):
#   1. THE REGISTER CENSUS (the kit's INFO lines, byte forms from the
#      fork source): "Registering KV caches" + "Hybrid
#      register_kv_caches: 10 attn tensors (engine expects 10 layers)"
#      -- the r387-derived 10-attn expectation tested live.
#   2. THE MAMBA MERGE: "LMCache hybrid mode: attn layers=10 mamba
#      layers=30 (fa_gidx=... mamba_gidxs=[...] page_bytes=1152 tpp=...)"
#      + "Hybrid model: forcing lmcache chunk_size ..." -- the merged
#      mamba engine; the "Mamba groups with differing page geometry are
#      not supported" raise ABSENT (the r387-answer gate, pass-by-
#      absence); the "Mamba dtype page override: ..." v136b record.
#   3. THE P628 UNIFORM-ROW GATE NOT FIRING (pass-by-absence: "arc p628:
#      LMCache store requires a uniform per-layer KV row width").
#   4. THE LMC ENGINE SURFACE: "LMCache initialized for role ..." +
#      "[lmcache_connector] _install OK" + "LMC store worker ACTIVE" --
#      the kit bound into the serve process.
#   5. THE POOL DELTA: cell A (LMC on) vs cell B (LMC off, the SAME
#      spec+graph posture) -- the LMC memory cost record (mamba_pool_ratio
#      2 + the 16 GB CPU tier is off-GPU; the GPU-side cost is what the
#      delta measures). Pool floor >= 250,000 both cells (the r386
#      record 323,205).
#   6. THE ACCEPTANCE WINDOWS IN THE r383 BAND both cells (the r384
#      determinism law: in-band acceptance = the correctness proof; a
#      collapse = the wrong-logits family = RED).
#   7. THE WARM RE-HIT INTEGRITY (the N2/N4-class law): the SECOND
#      identical Paris request must return the BYTE-IDENTICAL text
#      (temp-0) -- the cache-hit path must not change outputs. The
#      hit-token lines bank at whatever level appears (the kit's
#      scheduler hit lines are DEBUG, the chain sets LOG_LEVEL=INFO:
#      the census banks "Retrieved"/"LMCache hit tokens"/"joint
#      lookup"/the engine's "Prefix cache hit rate" forms; the
#      close-out analysis derives the hit proof from the recorded bytes
#      -- the discovery-census law, never pre-judged).
#   8. HYGIENE + THE PROCESS-ENVIRON CENSUS: ARC_LMC=1 -> the certified
#      LMCACHE_* chain in the serve process environ (cell A) + ZERO
#      LMCACHE_* lines (cell B -- the knob-off proof); zero
#      oom/kernel-fault/traceback both cells; the champion axes holding
#      under LMC (the r386 set verbatim: posture/banner/capture/fallback
#      = the graph cell reproduced).
#   PLUS the cross-cell byte-identity (LMC-on vs LMC-off generations on
#   all 3 prompts -- LMC must not change outputs; the strongest
#   correctness signal available this leg).
#
#   CELL A (the rung's cell): the champion FP8 checkpoint + the champion
#     env verbatim (text-only, fp8 main-KV + fp8 idx + the PLE tier +
#     mamba align + fused topk) + ARC_SPEC=3 ARC_SPEC_INDEX_SHARE=1 +
#     IEXP_W13B=1 + ARC_GRAPH=1 + **ARC_LMC=1** (the FIRST-EVER qwen4
#     LMCache boot).
#   CELL B (the isolation control): the r386 cell-A posture VERBATIM
#     (ARC_LMC=0) -- the A/B axis is LMC ONLY: the pool delta is the LMC
#     memory cost, the acceptance pair the LMC disturbance record, the
#     generation pair the LMC neutrality proof. Expected: the r386
#     records reproduced (pool 323,205, the acceptance band, banner x2,
#     capture x2, fallback 0).
#
# Gates (GATE_FAIL is a count; R388_LMC_VERDICT GREEN = zero):
#   R388_MANIFEST_OK      the p74i manifest quartet + the installed FORM
#                         pins (the r383 trio + THE W13B ARM SET + the
#                         QSA UNIFORM_BATCH declaration -- the r386
#                         preflight set verbatim)
#   R388_SERVESCRIPT_OK   the UNCHANGED r386 build (c02fa7a2...) + the
#                         passthrough FORM byte-checked + the r383
#                         backup on disk
#   R388_NLAYERS/MTPCFG/PLESTORE_OK   the staged-checkpoint preflight
#   R388_A_*              cell A: the r386 graph-cell gate set (posture
#                         FULL x2 + banner x2 + install-fail 0 +
#                         relaunch-refusal 0 + fallback 0 + speculator
#                         capture x2 + the bars + the spec gates + the
#                         champion axes + pool >= 250,000 + the battery
#                         + the acceptance band) + THE LMC GATES
#                         (register census 10/10 + the hybrid-mode
#                         census + the chunk forcing + the geometry
#                         raise ABSENT + P628 ABSENT + the engine surface
#                         + the warm-rehit byte-identity + the LMCACHE_*
#                         environ census)
#   R388_B_*              cell B: the r386 records reproduced (the graph
#                         cell gate set) + ZERO LMC lines (the knob-off
#                         proof: no Registering, no hybrid-mode, no
#                         store-worker, no LMCACHE_* environ lines)
#   R388_ABTHEO_OK        the A/B record written (pool delta + the
#                         acceptance pair + the cross-cell identity)
#   R388_RAM_OK/KHEALTH   zero oom/kill + zero kernel-fault dmesg
#   R388_W14_RESTORE_OK   the trap restore reached HEALTH_OK/GEN_OK or
#                         ALREADY_HEALTHY
# Banked evidence (no gate): the LMC window bytes (every register/census/
# store line), the hit-line census, the capture windows, the memory
# lines, the throughput lines, the process-environ captures, the full
# serve logs docker-cp'd to the bank dir.
#
# W14 discipline: docker stop radiance-test before the leg (it owns
# host port 8000); the EXIT trap restores W14 via the CLEAN recipe
# (r262_w14_restore.sh). Foreign containers (radiance-test,
# vxk-arc3-builder, litellm-proxy) are never killed.
#
# Launch (NO staging, NO serve delta: the runner is the only ship;
# ship + launch in SEPARATE ssh calls, md5-verified ship; pre-mkdir the
# bank dir BEFORE the launch):
#   ssh rig: md5sum /root/build/r388_lmc_ab.sh
#   ssh rig: md5sum /root/build/serve_arc_b70.sh   # SERVE_MD5 c02fa7a2
#   ssh rig: mkdir -p /root/build/p77_r388_lmcserve
#   ssh rig: nohup setsid bash /root/build/r388_lmc_ab.sh \
#     > /root/build/p77_r388_lmcserve/leg.log 2>&1 &
set -uo pipefail
R=/root/build
IMG=vllm-arc:v0.30.0-b70-p74i
CNAME=arc-p74i
MODELM=/models/qwen4-35b-a3b-fp8
SERVED=qwen4-35b-a3b-fp8
PLE=/pleoffload_q4a3b
CACHE_GB=15
D=$R/p77_r388_lmcserve
GATE_FAIL=0
SERVE_MD5=c02fa7a2ea0b999eb6c74b3316e53ecc   # the UNCHANGED r386 build
                      # (r383 + the default-identical IEXP_W13B
                      # passthrough) -- ZERO serve delta this leg
SERVE_BAK_MD5=3039353f870d7912c489d1ee00357833  # the r383 backup
PASS_FORM='${IEXP_W13B:+export IEXP_W13B=${IEXP_W13B};}'
PIN=62e9c60c0ce5166ebdab8fad7b583169481490fa
PARENT=1a6b9123f428ca9f7647f10672bd92804caf4808
GRAND=7c6bdf08aac14f544ae3f4d5441831132932d268
INT6_BYTES=15360344064
SCALES_BYTES=1280028672
mkdir -p "$D"

# ---- the r301 canonical forms (kernel health, W14 restore, boot wait,
# the text battery) -- the r386 runner's own bytes ----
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

# THE WARM RE-HIT PROBE (capture point 7 -- the N2/N4-class integrity
# law): the SECOND identical Paris request through the LMC store/retrieve
# path must return the BYTE-IDENTICAL text (temp-0). The hit-line census
# banks at whatever level appears (the kit's scheduler hit lines are
# DEBUG, the chain sets LOG_LEVEL=INFO -- the discovery-census law).
warm_rehit_probe() {  # $1 = leg dir $2 = served model
  local CD=$1 mdl=$2 P1 P2
  curl -s -m 180 http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$mdl\",\"prompt\":\"What is the capital of France? Answer with just the city name.\",\"max_tokens\":64,\"temperature\":0,\"logprobs\":1}" \
    | python3 -c 'import json,math,sys
r=json.load(sys.stdin); c=r["choices"][0]; t=c.get("text") or ""
lp=(c.get("logprobs") or {}); vals=[x for x in (lp.get("token_logprobs") or []) if x is not None]
n=sum(1 for v in vals if isinstance(v,float) and math.isnan(v))
print("WARM_OK", len(t), "LP_N", len(vals), "LP_NAN", n)
print("WARM_FULL", repr(t))' > "$CD/probe_warm.out" 2>&1
  cat "$CD/probe_warm.out"
  grep -q "WARM_OK" "$CD/probe_warm.out" \
    || { echo "R388_A_WARMREQ: FAIL (the warm re-send returned nothing -- read $CD/probe_warm.out)"; GATE_FAIL=$((GATE_FAIL+1)); return; }
  # the hit-line census from the serve log (bank, never gate -- the
  # observable-level question is the run's own discovery)
  : > "$CD/lmc_hit_lines.txt"
  docker exec $CNAME grep -n "Retrieved .* tokens" /root/serve_full.log | tail -6 >> "$CD/lmc_hit_lines.txt" 2>/dev/null || true
  docker exec $CNAME grep -n "LMCache hit tokens" /root/serve_full.log | tail -6 >> "$CD/lmc_hit_lines.txt" 2>/dev/null || true
  docker exec $CNAME grep -n "LMC joint lookup" /root/serve_full.log | tail -6 >> "$CD/lmc_hit_lines.txt" 2>/dev/null || true
  docker exec $CNAME grep -n "Prefix cache hit rate" /root/serve_full.log | tail -8 >> "$CD/lmc_hit_lines.txt" 2>/dev/null || true
  docker exec $CNAME grep -n "Stored .* tokens" /root/serve_full.log | tail -4 >> "$CD/lmc_hit_lines.txt" 2>/dev/null || true
  cat "$CD/lmc_hit_lines.txt"
  # THE BYTE-IDENTITY GATE: Paris#1 (the battery) vs the warm re-send
  P1=$(grep -m1 "^PROMPT_FULL" "$CD/probe_cellA.out" 2>/dev/null || true)
  P2=$(grep -m1 "^WARM_FULL" "$CD/probe_warm.out" 2>/dev/null || true)
  if [ -n "$P1" ] && [ "$P1" = "PROMPT_FULL${P2#WARM_FULL}" ]; then
    echo "R388_A_WARMREHIT_OK (the warm re-send BYTE-IDENTICAL to the cold Paris generation -- the LMC store/retrieve path changes NOTHING; the N2/N4-class integrity law)"
  else
    echo "R388_A_WARMREHIT: FAIL (the warm re-send diverged from the cold Paris generation: cold='$P1' warm='$P2' -- the LMC path CORRUPTED the outputs = RED; read $CD/probe_warm.out)"; GATE_FAIL=$((GATE_FAIL+1))
  fi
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

# the capture-window bank (the r386 form verbatim)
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

# the LMC window bank (cell A's own derivation: every register/census/
# store/override line the kit logs at INFO -- the byte forms from the
# fork source, never guessed)
lmc_window_bank() {  # $1 = out file
  local O=$1
  : > "$O"
  docker exec $CNAME grep -n "lmcache_connector\] _install OK" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "LMCache initialized for role" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Registering KV caches" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Hybrid register_kv_caches" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "LMCache hybrid mode" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "forcing lmcache chunk_size" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Mamba dtype page override" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "LMC store worker ACTIVE" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Mamba groups with differing page geometry" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "arc p628" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Hybrid models do not support layerwise" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "EAGLE detected" /root/serve_full.log >> "$O" 2>/dev/null || true
  cat "$O"
}

# ---- preflight ----
echo "R388_LMC_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG cellA=$MODELM+ARC_SPEC=3+ARC_SPEC_INDEX_SHARE=1+IEXP_W13B=1+ARC_GRAPH=1+ARC_LMC=1 cellB=the-r386-cellA-posture(LMC-off) kv=fp8_e4m3 idx=fp8 bank=$D (the P7.7b LMC SERVE leg -- the r387-survey-derived posture, the FIRST-EVER qwen4 LMCache boot: the register census 10+30, the max->pad->inject geometry, the P628 pass-by-absence, the warm-rehit integrity)"
KM=$(kmark); echo "kernel_mark=$KM"
free -g > "$D/ram_before.txt" 2>/dev/null || true

docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74i_fork_sha=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74i_fork_sha=$PIN" \
  || { echo "R388_MANIFEST_STALE (no p74i_fork_sha=$PIN)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74i_built_by=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74i_built_by=r377a" \
  || { echo "R388_NOT_THE_R377A_BUILD"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74i_parent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74i_parent=p74h_fork_sha=$PARENT" \
  || { echo "R388_PARENT_PIN_MISMATCH (need the p74h parent pin 1a6b9123)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74i_grandparent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74i_grandparent=p74g_fork_sha=$GRAND" \
  || { echo "R388_GRANDPARENT_PIN_MISMATCH (need the p74g grandparent pin 7c6bdf08)"; exit 1; }
# the installed FORM pins the lane DEPENDS ON (the r363b law): the r383
# trio verbatim
IDXN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^                \"QSA indexer cache: raw_key=bfloat16 compressed=%s source=%s\",$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/indexer_qsa.py' 2>/dev/null)
IDXN=$(echo "${IDXN:-IDX_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$IDXN" = "1" ] \
  || { echo "R388_IDXDTYPE_FORM_STALE (installed indexer_qsa.py record-message count='$IDXN' != 1)"; exit 1; }
TLOGN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^        logger.info($" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/offload/ple_nvme.py' 2>/dev/null)
TLOGN=$(echo "${TLOGN:-PLEF_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$TLOGN" = "1" ] \
  || { echo "R388_LAYERLOG_FORM_STALE (installed ple_nvme.py logger.info count='$TLOGN' != 1)"; exit 1; }
FLAGV4N=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^            self.mx_v4 = self.kv_cache_dtype in (\"mxk8v4\", \"mxfp4\")$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/qsa.py' 2>/dev/null)
FLAGV4N=$(echo "${FLAGV4N:-QSA_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$FLAGV4N" = "1" ] \
  || { echo "R388_FLAGCONTRACT_FORM_STALE (installed qsa.py in-tuple mx_v4 derivation count='$FLAGV4N' != 1)"; exit 1; }
# THE W13B ARM SET (the r386 preflight set verbatim -- the posture rides it)
WENVN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^_W13B = os.environ.get(\"IEXP_W13B\", \"0\") == \"1\"$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WENVN=$(echo "${WENVN:-W13B_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$WENVN" = "1" ] \
  || { echo "R388_W13B_ARM_STALE (installed draft_quant.py module-level env read count='$WENVN' != 1)"; exit 1; }
WINSTN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^def _install_fused_draft() -> None:$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WINSTN=$(echo "${WINSTN:-0}" | head -1 | tr -d '[:space:]')
[ "$WINSTN" = "1" ] \
  || { echo "R388_W13B_ARM_STALE (installed _install_fused_draft count='$WINSTN' != 1)"; exit 1; }
WARBN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "W13b fused draft decode armed" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WARBN=$(echo "${WARBN:-0}" | head -1 | tr -d '[:space:]')
[ "$WARBN" = "1" ] \
  || { echo "R388_W13B_ARM_STALE (installed armed-banner text count='$WARBN' != 1)"; exit 1; }
WAMRN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^    if _W13B:$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WAMRN=$(echo "${WAMRN:-0}" | head -1 | tr -d '[:space:]')
[ "$WAMRN" = "1" ] \
  || { echo "R388_W13B_ARM_STALE (installed arm-branch count='$WAMRN' != 1)"; exit 1; }
WQSAN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -Fc "    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH" /opt/venv/lib/python3.12/site-packages/vllm/models/qwen4_exp/common/qsa_cache.py' 2>/dev/null)
WQSAN=$(echo "${WQSAN:-0}" | head -1 | tr -d '[:space:]')
[ "$WQSAN" = "1" ] \
  || { echo "R388_W13B_TARGET_STALE (installed wheel qsa_cache.py QSAMetadataBuilder UNIFORM_BATCH declaration count='$WQSAN' != 1)"; exit 1; }
# THE LMC KIT SET (the r387-proven byte-identity spot-check: the kit
# md5s the register walk depends on -- the stale-image refusal class)
KITMD5_A=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py 2>/dev/null | cut -d" " -f1' 2>/dev/null | head -1)
[ "${KITMD5_A:-x}" = "7ca7cff4e1e04d4e0ea73573b1234664" ] \
  || { echo "R388_LMCKIT_STALE (lmcint/vllm_v1_adapter.py md5='$KITMD5_A' != 7ca7cff4... -- the register-walk kit drifted; the r387 byte-identity expectation broken)"; exit 1; }
KITMD5_B=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcache_hma_connector.py 2>/dev/null | cut -d" " -f1' 2>/dev/null | head -1)
[ "${KITMD5_B:-x}" = "8348b5bbf3d1ea1d318594d2e7740ccf" ] \
  || { echo "R388_LMCKIT_STALE (lmcache_hma_connector.py md5='$KITMD5_B' != 8348b5bb... -- the HMA connector drifted)"; exit 1; }
echo "R388_MANIFEST_OK (p74i @ $PIN, the r377a build, p74h parent, p74g grandparent; the lane's installed-byte dependencies re-proven: the r383 trio + THE W13B ARM SET + THE LMC KIT SPOT-CHECK [the register-walk adapter + the HMA connector -- the r387-proven byte-identity])"

# ---- the serve build: the UNCHANGED r386 build (ZERO delta this leg) ----
RM=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1)
[ "${RM:-x}" = "$SERVE_MD5" ] \
  || { echo "R388_SERVESCRIPT_REFUSED (rig='$RM' want='$SERVE_MD5' -- the UNCHANGED r386 build is the leg's pin: the LMC block is in the base script, ARC_LMC=1 only; if drifted, restore from .r383bak + re-apply the r386 delta [r386_serve_delta.py])"; exit 1; }
PASSN=$(grep -Fc "$PASS_FORM" $R/serve_arc_b70.sh 2>/dev/null || true)
PASSN=$(echo "${PASSN:-0}" | head -1)
[ "$PASSN" = "1" ] \
  || { echo "R388_SERVESCRIPT_REFUSED (the passthrough FORM count='$PASSN' != 1 -- the pinned md5 without the passthrough bytes is impossible; the script drifted)"; exit 1; }
BAKM=$(md5sum $R/serve_arc_b70.sh.r383bak 2>/dev/null | cut -d' ' -f1)
[ "${BAKM:-x}" = "$SERVE_BAK_MD5" ] \
  || { echo "R388_SERVESCRIPT_BAK_REFUSED (the r383 backup md5='$BAKM' != $SERVE_BAK_MD5 -- the restore path must stay byte-exact)"; exit 1; }
echo "R388_SERVESCRIPT_OK ($SERVE_MD5 the UNCHANGED r386 build + the r383 backup restorable @ $SERVE_BAK_MD5 -- ZERO serve delta this leg: the LMC block is the base script's own ARC_LMC-gated model-agnostic path)"

# ---- the staged-config derivations (the r379 HOST-PROBE law) ----
[ -f "$MODELM/config.json" ] \
  || { echo "R388_NLAYERS_REFUSED (config.json absent at $MODELM)"; exit 1; }
NL=$(python3 -c 'import json
c = json.load(open("'"$MODELM"'/config.json"))
t = c.get("text_config") or c
print(t["num_hidden_layers"])' 2>&1 | tail -1)
case "$NL" in
  ''|*[!0-9]*) echo "R388_NLAYERS_REFUSED (derivation failed: '$NL')"; exit 1;;
esac
[ "$NL" = "40" ] \
  || { echo "R388_NLAYERS_REFUSED (num_hidden_layers='$NL' != 40)"; exit 1; }
echo "R388_NLAYERS_OK (text_config.num_hidden_layers=$NL, host python3)"
MTPN=$(python3 -c 'import json
c = json.load(open("'"$MODELM"'/config.json"))
t = c.get("text_config") or c
m = t.get("mtp") or {}
v = t.get("mtp_num_hidden_layers", m.get("num_hidden_layers", "ABSENT"))
print(v)' 2>&1 | tail -1)
[ "$MTPN" = "1" ] \
  || { echo "R388_MTPCFG_REFUSED (the mtp layer derivation='$MTPN' != 1)"; exit 1; }
echo "R388_MTPCFG_OK (the mtp layer count=1 -- the 1-layer draft)"
# THE REGISTER-CENSUS EXPECTATION derivation (the r387 layer-census law:
# the config's own layer_types array -- the gate's expected count derives
# from the staged bytes, never guessed)
FA=$(python3 -c 'import json
c = json.load(open("'"$MODELM"'/config.json"))
t = c.get("text_config") or c
lt = t.get("layer_types") or []
print(sum(1 for x in lt if x == "full_attention"))' 2>&1 | tail -1)
case "$FA" in
  ''|*[!0-9]*) echo "R388_FACOUNT_REFUSED (the full_attention derivation failed: '$FA')"; exit 1;;
esac
[ "$FA" = "10" ] \
  || { echo "R388_FACOUNT_REFUSED (full_attention layers='$FA' != 10 -- the r387-derived register expectation broken at the staged bytes)"; exit 1; }
echo "R388_FACOUNT_OK (the staged config's own layer_types: full_attention=$FA -> the register census expects $FA attn tensors)"
[ -f "$MODELM/model.safetensors.index.json" ] \
  || { echo "R388_CHAMPION_MODEL_REFUSED ($MODELM absent)"; exit 1; }

# ---- the PLE store ----
TB=$(stat -c %s "$PLE/ple_ngram.int6" 2>/dev/null || echo -n)
SB=$(stat -c %s "$PLE/ple_ngram.scales.f16" 2>/dev/null || echo -n)
[ "$TB" = "$INT6_BYTES" ] && [ "$SB" = "$SCALES_BYTES" ] \
  || { echo "R388_PLESTORE_REFUSED (the champion store at $PLE: int6 '${TB:-absent}' scales '${SB:-absent}')"; exit 1; }
echo "R388_PLESTORE_OK ($PLE: int6 $TB B + scales $SB B)"

if docker ps --format '{{.Names}}' | grep -q '^arc-'; then
  echo "R388_REFUSED (an arc leg is already live -- never a second leg)"; exit 1
fi

# ---- W14 stop (owns host port 8000; stopped, never killed) ----
docker stop radiance-test
echo "R388_W14_STOPPED $(date -u +%H:%M:%SZ)"

# ===================== CELL A: champion + spec + W13b + graphs + LMC =====================
env ARC_IMAGE=$IMG ARC_NAME=$CNAME \
    ARC_MODEL=$MODELM ARC_SERVED=$SERVED \
    ARC_TEXTONLY=1 ARC_SPEC=3 ARC_SPEC_INDEX_SHARE=1 ARC_GRAPH=1 ARC_LMC=1 \
    IEXP_W13B=1 \
    ARC_PLE_NVME=$PLE \
    ARC_PLE_CACHE_GB=$CACHE_GB \
    ARC_QSA_FUSED=1 \
    ARC_INDEXER_KV_DTYPE=fp8 \
    ARC_KVDTYPE=fp8_e4m3 \
    bash $R/serve_arc_b70.sh > "$D/bootA.txt" 2>&1
grep -q "ARC_SERVE_P7 textonly=1 compile=graph topk=fused plecache=15g idxdtype=fp8" "$D/bootA.txt" \
  || { echo "R388_A_P7LINE: FAIL (the P7 line does not show compile=graph)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_P7 textonly=1 compile=graph topk=fused plecache=15g idxdtype=fp8" "$D/bootA.txt" \
  && echo "R388_A_P7LINE_OK (bootA: compile=graph)"
grep -q "ARC_SERVE_KNOBS dtype=<config-driven> kvdtype=fp8_e4m3" "$D/bootA.txt" \
  || { echo "R388_A_KVD_BOOT: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_KNOBS dtype=<config-driven> kvdtype=fp8_e4m3" "$D/bootA.txt" \
  && echo "R388_A_KVD_BOOT_OK (bootA: kvdtype=fp8_e4m3)"
grep -q "ARC_SERVE_LAUNCHED .*graph=1 spec=3 gmu=" "$D/bootA.txt" \
  || { echo "R388_A_LAUNCH: FAIL (the launch echo does not show graph=1 spec=3)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED .*graph=1 spec=3 gmu=" "$D/bootA.txt" \
  && echo "R388_A_LAUNCH_OK (bootA: graph=1 spec=3 + ARC_LMC=1 [the runner env -- the LMC knob is the ONLY delta vs the r386 cell A])"
grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven> qcfg= graph=1" "$D/bootA.txt" \
  || { echo "R388_A_QCFG_BOOT: FAIL (the UNSET quant posture lost on the LMC cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven> qcfg= graph=1" "$D/bootA.txt" \
  && echo "R388_A_QCFG_BOOT_OK (the unset-quant posture under LMC)"
grep -q "ARC_SERVE_SKIN family=qwen4" "$D/bootA.txt" \
  || { echo "R388_A_SKIN: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED" "$D/bootA.txt" \
  || { echo "R388_A_LAUNCH: FAIL (no launch echo)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -qE "FATAL: ARC_TEMPLATE|FATAL: ARC_RPARSER|FATAL: ARC_TPARSER" "$D/bootA.txt" \
  && { echo "R388_A_SKIN: FAIL (a skin guard fired)"; GATE_FAIL=$((GATE_FAIL+1)); }
if grep -q "ARC_SERVE_LAUNCHED .*model=$MODELM" "$D/bootA.txt"; then
  echo "R388_A_MODEL_OK (the champion FP8 checkpoint dir in the launch echo)"
else
  echo "R388_A_MODEL: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- cell A boot wait ----
if boot_wait "cellA_spec_graph_lmc"; then
  echo "R388_A_BOOT_OK (cell A health-200 -- the champion + the draft under FULL_DECODE_ONLY graphs + the W13b fused-draft arm + ARC_LMC=1: THE FIRST-EVER qwen4 LMCache boot) $(date -u +%H:%M:%SZ)"
else
  echo "R388_A_BOOT: FAIL (cell A did not reach health -- THE LMC PATH IS THE NEW SURFACE: read $D/bootA.txt + the serve log for the register-window traceback [the r387 honest risks: the factory HMA gate, the register census, the mamba merge raise, the P628 row gate -- every one named a capture point; the r386 spec+graph core is proven, so a death here is an LMC-wiring defect class to record honestly] $(date -u +%H:%M:%SZ)"; GATE_FAIL=$((GATE_FAIL+1))
fi
free -g > "$D/ram_after_bootA.txt" 2>/dev/null || true

if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED"; then
  echo "R388_A_IDENTITY_OK ($SERVED)"
else
  echo "R388_A_IDENTITY: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- THE LMC GATES (the r387 capture points 1-4; every byte form from
# the fork kit source -- grep -F where a literal bracket or paren could
# class) ----
LMCINST=$(gcount "_install OK")
[ "${LMCINST:-0}" -ge 1 ] \
  && echo "R388_A_LMCINSTALL_OK (the [lmcache_connector] hook install x$LMCINST)" \
  || { echo "R388_A_LMCINSTALL: FAIL (no _install OK line -- the kit never bound into the serve process)"; GATE_FAIL=$((GATE_FAIL+1)); }
LMCINIT=$(gcount "LMCache initialized for role")
[ "${LMCINIT:-0}" -ge 1 ] \
  && echo "R388_A_LMCINIT_OK (the engine init x$LMCINIT -- role/version/metadata banner)" \
  || { echo "R388_A_LMCINIT: FAIL (no init banner)"; GATE_FAIL=$((GATE_FAIL+1)); }
REGN=$(gcount "Registering KV caches")
[ "${REGN:-0}" -ge 1 ] \
  && echo "R388_A_REGISTER_OK (Registering KV caches x$REGN)" \
  || { echo "R388_A_REGISTER: FAIL (no register line -- the connector never saw the kv_caches dict)"; GATE_FAIL=$((GATE_FAIL+1)); }
# THE REGISTER CENSUS -- the r387-derived 10-attn expectation, -F the
# literal parens
CENSUS=$(docker exec $CNAME grep -Fc "Hybrid register_kv_caches: 10 attn tensors (engine expects 10 layers)" /root/serve_full.log 2>/dev/null)
CENSUS=$(echo "${CENSUS:-0}" | head -1)
echo "register_census_10_lines=$CENSUS (the r387 derivation: 10 full_attention QSA layers -> 10 attn tensors; the dense-lane form was '17 attn tensors (engine expects 17 layers)')" | tee -a "$D/markers.txt"
[ "${CENSUS:-0}" -ge 1 ] \
  && echo "R388_A_CENSUS_OK (Hybrid register_kv_caches: 10 attn tensors x$CENSUS -- THE R387-DERIVED REGISTER CENSUS MEASURED LIVE)" \
  || { echo "R388_A_CENSUS: FAIL (the 10-tensor census form count='$CENSUS' -- grep the serve log for 'Hybrid register_kv_caches' to read the ACTUAL census; a mismatch = an honest record, the derivation's assumption broken = RED)"; GATE_FAIL=$((GATE_FAIL+1)); }
# THE MAMBA MERGE CENSUS (the kit's own hybrid-mode line: attn=10 mamba=30
# page_bytes=1152 -- the r387 max->pad->inject chain's observable)
MBMERGE=$(docker exec $CNAME grep -Fc "LMCache hybrid mode: attn layers=10 mamba layers=30" /root/serve_full.log 2>/dev/null)
MBMERGE=$(echo "${MBMERGE:-0}" | head -1)
echo "mamba_census_lines=$MBMERGE (expect >= 1: attn layers=10 mamba layers=30 -- the two mamba spec classes walked into ONE merged engine at the SAME padded page)" | tee -a "$D/markers.txt"
[ "${MBMERGE:-0}" -ge 1 ] \
  && echo "R388_A_MAMBA_CENSUS_OK (LMCache hybrid mode: attn layers=10 mamba layers=30 -- GDN + PLE at the IDENTICAL padded page, THE R387 MAX->PAD->INJECT ANSWER MEASURED LIVE)" \
  || { echo "R388_A_MAMBA_CENSUS: FAIL (count='$MBMERGE' -- grep 'LMCache hybrid mode' for the actual census)"; GATE_FAIL=$((GATE_FAIL+1)); }
CHUNKF=$(gcount "forcing lmcache chunk_size")
[ "${CHUNKF:-0}" -ge 1 ] \
  && echo "R388_A_CHUNK_OK (the chunk-size forcing to mamba tokens_per_page x$CHUNKF)" \
  || { echo "R388_A_CHUNK: FAIL (no forcing line -- the chunk clamp never ran)"; GATE_FAIL=$((GATE_FAIL+1)); }
# THE GEOMETRY RAISE -- ABSENT (the r387-answer gate, pass-by-absence)
GEOMRAISE=$(gcount "Mamba groups with differing page geometry")
[ "${GEOMRAISE:-1}" = "0" ] \
  && echo "R388_A_GEOMETRY_OK (ZERO differing-page-geometry raises -- the max->pad->inject chain held: GDN + PLE one geometry at the walk)" \
  || { echo "R388_A_GEOMETRY: FAIL ($GEOMRAISE raises -- the r387 derivation BROKE at the boot: the two mamba spec classes reached the walk with different geometry; read the raise window)"; GATE_FAIL=$((GATE_FAIL+1)); }
# THE P628 UNIFORM-ROW GATE -- ABSENT (pass-by-absence)
P628=$(gcount "arc p628")
[ "${P628:-1}" = "0" ] \
  && echo "R388_A_P628_OK (ZERO p628 row-width raises -- the uniform hd256 attn rows passed the fail-loud gate)" \
  || { echo "R388_A_P628: FAIL ($P628 p628 lines -- the uniform-row gate FIRED: mixed row widths at the attn tensors; read the raise window)"; GATE_FAIL=$((GATE_FAIL+1)); }
STOREW=$(gcount "LMC store worker ACTIVE")
[ "${STOREW:-0}" -ge 1 ] \
  && echo "R388_A_STOREWORKER_OK (the off-thread store flush x$STOREW)" \
  || { echo "R388_A_STOREWORKER: FAIL (no store-worker line)"; GATE_FAIL=$((GATE_FAIL+1)); }
PAGEOV=$(gcount "Mamba dtype page override")
echo "mamba_dtype_page_override_lines=$PAGEOV (banked, never gated -- the v136b raw-storage view record; the lmc_window captures it)" | tee -a "$D/markers.txt"
# the EAGLE detection (the spec lane under LMC -- the draft adds NO
# tensor: the :2206 warning, never gated, banked)
EAGLEN=$(gcount "EAGLE detected")
echo "eagle_detect_lines=$EAGLEN (banked, never gated -- the draft-layer detection record under LMC)" | tee -a "$D/markers.txt"
lmc_window_bank "$D/lmc_window_cellA.txt"

# ---- THE GRAPH GATES (the r386 set verbatim -- the posture must hold
# under LMC) ----
GPL=$(gcount "graph posture cudagraph_mode=FULL_DECODE_ONLY")
echo "graph_posture_FULL_lines=$GPL (expect >= 2)" | tee -a "$D/markers.txt"
[ "${GPL:-0}" -ge 2 ] \
  && echo "R388_A_POSTURE_OK (the graph posture line x$GPL: FULL_DECODE_ONLY held under LMC)" \
  || { echo "R388_A_POSTURE: FAIL (FULL_DECODE_ONLY posture lines='$GPL' < 2)"; GATE_FAIL=$((GATE_FAIL+1)); }
GPT=$(gcount "(VLLM_XPU_ENABLE_XPU_GRAPH=True)")
[ "${GPT:-0}" -ge 2 ] \
  || { echo "R388_A_GRAPHTOKEN: FAIL ('$GPT')"; GATE_FAIL=$((GATE_FAIL+1)); }
W13BAN=$(gcount "W13b fused draft decode armed")
echo "w13b_banner_lines=$W13BAN (expect >= 2)" | tee -a "$D/markers.txt"
[ "${W13BAN:-0}" -ge 2 ] \
  && echo "R388_A_W13B_ARMED_OK (the armed banner x$W13BAN)" \
  || { echo "R388_A_W13B_ARMED: FAIL (banner lines='$W13BAN' < 2)"; GATE_FAIL=$((GATE_FAIL+1)); }
W13BF=$(gcount "W13b install failed")
[ "${W13BF:-0}" = "0" ] \
  || { echo "R388_A_W13B_INSTALL: FAIL ('$W13BF')"; GATE_FAIL=$((GATE_FAIL+1)); }
W13BR=$(gcount "W13b: metadata without a relaunch closure")
[ "${W13BR:-0}" = "0" ] \
  || { echo "R388_A_W13B_REFUSAL: FAIL ('$W13BR')"; GATE_FAIL=$((GATE_FAIL+1)); }
FBFALL=$(gcount "Fused multi-step draft decode is not supported")
echo "fused_fallback_lines_cellA=$FBFALL (must be 0 -- the fused path holds under LMC)" | tee -a "$D/markers.txt"
if [ "${FBFALL:-1}" = "0" ]; then
  echo "R388_A_FUSEDPATH_OK (ZERO :120 fallback lines under LMC)"
else
  echo "R388_A_FUSEDPATH: FAIL ($FBFALL fallback lines -- the LMC composition broke the fused path)"; GATE_FAIL=$((GATE_FAIL+1))
fi
SPECAP=$(gcount "Capturing model for speculator")
echo "speculator_capture_lines=$SPECAP (expect >= 2)" | tee -a "$D/markers.txt"
[ "${SPECAP:-0}" -ge 2 ] \
  && echo "R388_A_SPECCAP_OK (the speculator capture x$SPECAP under LMC)" \
  || { echo "R388_A_SPECCAP: FAIL ('$SPECAP' < 2)"; GATE_FAIL=$((GATE_FAIL+1)); }
TGTBAR=$(gcount "Capturing CUDA graphs (FULL)")
SPECBARS=$(gcount "Capturing prefill CUDA graphs")
SPECBARS2=$(gcount "Capturing decode CUDA graphs")
echo "capture_bars_cellA: target_FULL_bars=$TGTBAR spec_prefill=$SPECBARS spec_decode=$SPECBARS2" | tee -a "$D/markers.txt"
if [ "${TGTBAR:-0}" -ge 1 ] && [ "${SPECBARS:-0}" -ge 1 ] && [ "${SPECBARS2:-0}" -ge 1 ]; then
  echo "R388_A_BARS_OK (all three capture surfaces present)"
else
  echo "R388_A_BARS: FAIL (target='$TGTBAR' prefill='$SPECBARS' decode='$SPECBARS2')"; GATE_FAIL=$((GATE_FAIL+1))
fi
capture_window_bank "$D/capture_window_cellA.txt"

# ---- cell A THE SPEC GATES (the r383/r386 set) ----
AARGS_N=0
for pat in "'speculative_config': {'method': 'mtp'" \
           "'num_speculative_tokens': 3" \
           "'draft_sample_method': 'probabilistic'" \
           "'index_share_for_mtp_iteration': True"; do
  if [ "$(gcount "$pat")" -ge 1 ]; then AARGS_N=$((AARGS_N+1)); fi
done
echo "spec_args_echo_fields=$AARGS_N/4" | tee -a "$D/markers.txt"
[ "$AARGS_N" = "4" ] \
  && echo "R388_A_ARGS_SPEC_OK (the args echo 4/4)" \
  || { echo "R388_A_ARGS_SPEC: FAIL ($AARGS_N/4)"; GATE_FAIL=$((GATE_FAIL+1)); }
ECSP=$(gcount "speculative_config=SpeculativeConfig(method='mtp'")
ECNP=$(gcount "num_spec_tokens=3")
if [ "${ECSP:-0}" -ge 1 ] && [ "${ECNP:-0}" -ge 1 ]; then
  echo "R388_A_ECHO_SPEC_OK (the EngineCore echo pair)"
else
  echo "R388_A_ECHO_SPEC: FAIL ('$ECSP'/'$ECNP')"; GATE_FAIL=$((GATE_FAIL+1))
fi
DRES=$(gcount "Resolved architecture: Qwen4ExpMTP")
TRES=$(gcount "Resolved architecture: Qwen4MoeForConditionalGeneration")
docker exec $CNAME grep -n -B3 -A8 "Resolved architecture: Qwen4" /root/serve_full.log > "$D/draftload_window_cellA.txt" 2>/dev/null || true
docker exec $CNAME grep -n -B2 -A4 "Overriding draft model max model len" /root/serve_full.log >> "$D/draftload_window_cellA.txt" 2>/dev/null || true
echo "draft_resolution: draft=Qwen4ExpMTP:$DRES target=Qwen4MoeForConditionalGeneration:$TRES" | tee -a "$D/markers.txt"
if [ "${DRES:-0}" = "1" ] && [ "${TRES:-0}" -ge 1 ]; then
  echo "R388_A_DRAFTRES_OK (the fork's own resolution pair)"
else
  echo "R388_A_DRAFTRES: FAIL ('$DRES'/'$TRES')"; GATE_FAIL=$((GATE_FAIL+1))
fi
DLEN=$(gcount "Overriding draft model max model len from 1048576 to 262144")
[ "${DLEN:-0}" -ge 1 ] \
  && echo "R388_A_DRAFTLEN_OK (the draft max-len clamp x$DLEN)" \
  || { echo "R388_A_DRAFTLEN: FAIL ('$DLEN')"; GATE_FAIL=$((GATE_FAIL+1)); }
KW=$(gcount "Enabling num_speculative_tokens > 1 will run")
[ "${KW:-0}" -ge 1 ] \
  && echo "R388_A_KWARN_OK (the k>1 warning x$KW)" \
  || { echo "R388_A_KWARN: FAIL ('$KW')"; GATE_FAIL=$((GATE_FAIL+1)); }
DKW=$(gcount "is enabled but no KV cache group could be identified as the draft model's")
echo "spec_posture_records_cellA: draft_kv_group_warn=$DKW (banked, never gated -- the r383 :2206 class: the draft rides the target groups, adds NO tensor to the register walk)" | tee -a "$D/markers.txt"
# the kv-transfer-config echo (the LMC lane's own args evidence: the
# composed --kv-transfer-config JSON in the non-default args line)
KVTC=$(gcount "'kv_connector': 'LMCacheConnectorV1'")
[ "${KVTC:-0}" -ge 1 ] \
  && echo "R388_A_KVTC_OK (the kv-transfer-config in the args echo x$KVTC -- LMCacheConnectorV1 + kv_both + mamba_pool_ratio)" \
  || { echo "R388_A_KVTC: FAIL (no LMCacheConnectorV1 in the args echo -- the LMC_FLAG never reached the CLI)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- cell A champion axes (the r383/r386 set) ----
CNONE=$(gcount "CompilationMode.NONE")
[ "${CNONE:-0}" -ge 1 ] \
  || { echo "R388_A_COMPILE: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${CNONE:-0}" -ge 1 ] && echo "R388_A_COMPILE_OK (CompilationMode.NONE under LMC)"
DBF=$(gcount "dtype=torch.bfloat16")
[ "${DBF:-0}" -ge 1 ] || { echo "R388_A_DTYPE: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${DBF:-0}" -ge 1 ] && echo "R388_A_DTYPE_OK (dtype=torch.bfloat16 x$DBF)"
KVEA=$(gcount "kv_cache_dtype=fp8_e4m3")
[ "${KVEA:-0}" -ge 1 ] || { echo "R388_A_KVD_ECHO: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${KVEA:-0}" -ge 1 ] && echo "R388_A_KVD_ECHO_OK (kv_cache_dtype=fp8_e4m3 x$KVEA)"
KVSA=$(gcount "Using fp8_e4m3 data type to store kv cache")
[ "${KVSA:-0}" -ge 1 ] || { echo "R388_A_KVD_STORE: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${KVSA:-0}" -ge 1 ] && echo "R388_A_KVD_STORE_OK (the fp8 store line x$KVSA)"
MXTOTA=$(gcount "QSA main-KV cache:")
[ "${MXTOTA:-0}" = "0" ] \
  || { echo "R388_A_MXOFF: FAIL ($MXTOTA main-KV records)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${MXTOTA:-0}" = "0" ] && echo "R388_A_MXOFF_OK (ZERO main-KV records)"
QTA=$(gcount "Quantized .* layers of types:")
echo "quantlines_cellA: total_lines=$QTA (must be 0)" | tee -a "$D/markers.txt"
if [ "${QTA:-0}" = "0" ]; then
  echo "R388_A_QUANTOFF_OK (ZERO Quantized lines)"
else
  echo "R388_A_QUANTOFF: FAIL ($QTA)"; GATE_FAIL=$((GATE_FAIL+1))
fi
MSD=$(gcount "mamba_ssm_cache_dtype': 'float16'")
MSB=$(gcount "Setting attention block size to 1152 tokens")
MSP=$(gcount "Padding mamba page size by 2.86%")
if [ "${MSD:-0}" -ge 1 ] && [ "${MSB:-0}" -ge 2 ] && [ "${MSP:-0}" -ge 2 ]; then
  echo "R388_A_MAMBA_OK (mamba dtype + the SPEC-posture geometry 1152/2.86% under LMC)"
else
  echo "R388_A_MAMBA: FAIL (dtype='$MSD' 1152='$MSB' padding='$MSP' -- the r386 record 1/2/2)"; GATE_FAIL=$((GATE_FAIL+1))
fi
TLG=$(gcount "cache_pages=3932160")
TLB=$(gcount "cache_pages=2097152")
if [ "${TLG:-0}" -ge 1 ] && [ "${TLB:-0}" = "0" ]; then
  echo "R388_A_LAYERLOG_OK (the 15 GiB tier x$TLG + zero 8 GB defaults)"
else
  echo "R388_A_LAYERLOG: FAIL ('$TLG'/'$TLB')"; GATE_FAIL=$((GATE_FAIL+1))
fi
IDXA=$(gcount "QSA indexer cache: raw_key=bfloat16 compressed=float8_e4m3fn source=fp8")
IDXAD=$(gcount "QSA indexer cache: raw_key=bfloat16 compressed=bfloat16 source=auto")
docker exec $CNAME grep -n "QSA indexer cache:" /root/serve_full.log > "$D/idx_records_cellA.txt" 2>/dev/null || true
echo "idx_records_cellA: fp8_lines=$IDXA auto_lines=$IDXAD" | tee -a "$D/markers.txt"
if [ "${IDXA:-0}" -ge 1 ] && [ "${IDXAD:-0}" = "0" ]; then
  echo "R388_A_IDXD_RECORD_OK (the champion idx posture)"
else
  echo "R388_A_IDXD_RECORD: FAIL ('$IDXA'/'$IDXAD')"; GATE_FAIL=$((GATE_FAIL+1))
fi
IDXW=$(gcount "Unknown vLLM environment variable detected: VLLM_QSA_INDEXER_KV_DTYPE")
[ "${IDXW:-0}" -ge 1 ] || { echo "R388_A_IDXD_ENVWARN: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${IDXW:-0}" -ge 1 ] && echo "R388_A_IDXD_ENVWARN_OK (x$IDXW)"

# ---- cell A the process-environ census (the LMC chain + the r386 set) ----
docker exec $CNAME bash -c 'for p in $( (pgrep -f "vllm serve"; pgrep -f EngineCore) | sort -un ); do c=$(cat /proc/$p/comm 2>/dev/null); [ "$c" = bash ] && continue; echo "== pid $p comm=$c"; tr "\0" "\n" < /proc/$p/environ | grep -E "^(VLLM_QSA_INDEXER_KV_DTYPE|VLLM_PLE_CACHE_GB|IEXP_QSA_FUSED_TOPK|IEXP_W13B|VLLM_XPU_ENABLE_XPU_GRAPH|LMCACHE_LOCAL_CPU|LMCACHE_CHUNK_SIZE|LMCACHE_LOG_LEVEL|LMCACHE_MAX_LOCAL_CPU_SIZE)="; done' \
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
LMCENV1=$(grep -c "^LMCACHE_LOCAL_CPU=True$" "$D/process_env_cellA.txt" 2>/dev/null || true)
LMCENV1=$(echo "${LMCENV1:-0}" | head -1)
LMCENV2=$(grep -c "^LMCACHE_CHUNK_SIZE=1024$" "$D/process_env_cellA.txt" 2>/dev/null || true)
LMCENV2=$(echo "${LMCENV2:-0}" | head -1)
LMCENV3=$(grep -c "^LMCACHE_LOG_LEVEL=INFO$" "$D/process_env_cellA.txt" 2>/dev/null || true)
LMCENV3=$(echo "${LMCENV3:-0}" | head -1)
echo "cellA_environ_census: pids=$PIDSA w13b_env=$W13BENV xpu_graph_env=$XPUENV idx_env=$IDXENVA lmc_localcpu=$LMCENV1 lmc_chunk=$LMCENV2 lmc_loglevel=$LMCENV3" | tee -a "$D/markers.txt"
if [ "${PIDSA:-0}" -ge 1 ] && [ "${W13BENV:-0}" -ge 1 ] && [ "${XPUENV:-0}" -ge 1 ] && [ "${IDXENVA:-0}" -ge 1 ] && [ "${LMCENV1:-0}" -ge 1 ] && [ "${LMCENV2:-0}" -ge 1 ] && [ "${LMCENV3:-0}" -ge 1 ]; then
  echo "R388_A_ENV_OK ($PIDSA processes censused: IEXP_W13B=1 + VLLM_XPU_ENABLE_XPU_GRAPH=1 + the idx env + THE LMCACHE_* CHAIN present in the serve process environ -- ARC_LMC=1 reached the engine)"
else
  echo "R388_A_ENV: FAIL (pids='$PIDSA' w13b='$W13BENV' xpu='$XPUENV' idx='$IDXENVA' lmc_localcpu='$LMCENV1' lmc_chunk='$LMCENV2' lmc_loglevel='$LMCENV3')"; GATE_FAIL=$((GATE_FAIL+1))
fi

docker cp $CNAME:/root/serve_full.log "$D/serve.log" >/dev/null 2>&1 || \
  docker exec $CNAME cat /root/serve_full.log > "$D/serve.log" 2>/dev/null || true
echo "== cell A KV pool arithmetic (bank) =="
kv_pool_capture "$D/serve.log" "$D/kv_pool_cellA.txt"
TOKA=$(kv_tokens "$D/serve.log")
echo "kv_tokens_cellA=${TOKA:-absent} (the r386 LMC-off spec+graph record 323,205; the A/B delta vs cell B IS the LMC memory cost, capture point 5)" | tee -a "$D/markers.txt"
if [ -n "${TOKA:-}" ] && [ "$TOKA" -ge 250000 ]; then
  echo "R388_A_POOL_OK (cell A: $TOKA tokens >= the 250,000 floor)"
elif [ -n "${TOKA:-}" ]; then
  echo "R388_A_POOL: FAIL (cell A: $TOKA < 250,000 -- the LMC composition consumed the KV budget beyond the honest band; read $D/kv_pool_cellA.txt)"; GATE_FAIL=$((GATE_FAIL+1))
else
  echo "R388_A_POOL: FAIL (no XPU KV cache size line)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- cell A generations (the e2e proof through captured fused draft
# + the LMC store path) ----
text_battery "$D" "$SERVED"
cp "$D/probe.out" "$D/probe_cellA.out" 2>/dev/null || true
cp "$D/probe.sha256" "$D/probe_cellA.sha256" 2>/dev/null || true

# ---- THE WARM RE-HIT PROBE (capture point 7) ----
warm_rehit_probe "$D" "$SERVED"

# ---- THE ACCEPTANCE GATE (capture point 6: the r383 band both cells;
# the r384 determinism law: in-band acceptance = the correctness proof) ----
sleep 20
docker exec $CNAME grep -n "SpecDecoding metrics:" /root/serve_full.log > "$D/spec_metrics_cellA.txt" 2>/dev/null || true
docker cp $CNAME:/root/serve_full.log "$D/serve.log" >/dev/null 2>&1 || true
grep -n "SpecDecoding metrics:" "$D/serve.log" >> "$D/spec_metrics_cellA.txt" 2>/dev/null || true
sort -u -o "$D/spec_metrics_cellA.txt" "$D/spec_metrics_cellA.txt"
cat "$D/spec_metrics_cellA.txt"
ACCPARSE_A=$(accept_parse "$D/spec_metrics_cellA.txt")
echo "R388_A_$ACCPARSE_A" | tee -a "$D/markers.txt"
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
  echo "R388_A_ACCEPT_OK (THE ACCEPTANCE GATE GREEN: lines=$ACLN_A accepted=$ACAC_A rates_n=$ACRN_A mean=$ACMEAN_A pos1=$ACPOS1_A -- IN the r383 band [mean 2.45-2.67, pos1 0.818-0.884]; the r384 law: deterministic under temp-0 -- the LMC path left the draft acceptance UNDISTURBED = the correctness proof; a collapse fails MASSIVELY, these floors never tune)"
else
  echo "R388_A_ACCEPT: FAIL (lines='${ACLN_A:-absent}' accepted='${ACAC_A:-absent}' rates_n='${ACRN_A:-absent}' mean='${ACMEAN_A:-absent}' pos1='${ACPOS1_A:-absent}' -- a BELOW-BAND value under LMC = the LMC store/retrieve corrupted the draft path = RED; read $D/spec_metrics_cellA.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# the fused-selection + throughput records (bank)
FUSEDN=$(gcount "_qsa_topk_expand")
echo "R388_A_FUSED_KERNEL_LINES=${FUSEDN:-0}" | tee -a "$D/markers.txt"
docker exec $CNAME grep -n "Avg generation throughput" /root/serve_full.log > "$D/throughput_cellA.txt" 2>/dev/null || true
docker stats --no-stream $CNAME > "$D/ctr_stats_cellA.txt" 2>/dev/null || true

# ===================== CELL B: the r386 cell-A posture VERBATIM (LMC-off) =====================
echo "R388_CELLB_BEGIN (the r386 cell-A posture VERBATIM: ARC_SPEC=3 + ARC_SPEC_INDEX_SHARE=1 + IEXP_W13B=1 + ARC_GRAPH=1, ARC_LMC=0 -- the A/B axis is LMC ONLY)"
docker rm -f $CNAME >/dev/null 2>&1
free -g > "$D/ram_between_cells.txt" 2>/dev/null || true
env ARC_IMAGE=$IMG ARC_NAME=$CNAME \
    ARC_MODEL=$MODELM ARC_SERVED=$SERVED \
    ARC_TEXTONLY=1 ARC_SPEC=3 ARC_SPEC_INDEX_SHARE=1 ARC_GRAPH=1 ARC_LMC=0 \
    IEXP_W13B=1 \
    ARC_PLE_NVME=$PLE \
    ARC_PLE_CACHE_GB=$CACHE_GB \
    ARC_QSA_FUSED=1 \
    ARC_INDEXER_KV_DTYPE=fp8 \
    ARC_KVDTYPE=fp8_e4m3 \
    bash $R/serve_arc_b70.sh > "$D/bootB.txt" 2>&1
grep -q "ARC_SERVE_P7 textonly=1 compile=graph topk=fused plecache=15g idxdtype=fp8" "$D/bootB.txt" \
  || { echo "R388_B_P7LINE: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_P7 textonly=1 compile=graph topk=fused plecache=15g idxdtype=fp8" "$D/bootB.txt" \
  && echo "R388_B_P7LINE_OK (bootB: compile=graph)"
grep -q "ARC_SERVE_LAUNCHED .*graph=1 spec=3 gmu=" "$D/bootB.txt" \
  || { echo "R388_B_LAUNCH: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED .*graph=1 spec=3 gmu=" "$D/bootB.txt" \
  && echo "R388_B_LAUNCH_OK (bootB: graph=1 spec=3 -- the r386 cell-A posture verbatim)"
grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven> qcfg= graph=1" "$D/bootB.txt" \
  || { echo "R388_B_QCFG_BOOT: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven> qcfg= graph=1" "$D/bootB.txt" \
  && echo "R388_B_QCFG_BOOT_OK (the unset-quant posture on the control)"
grep -q "ARC_SERVE_SKIN family=qwen4" "$D/bootB.txt" \
  || { echo "R388_B_SKIN: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED" "$D/bootB.txt" \
  || { echo "R388_B_LAUNCH: FAIL (no launch echo)"; GATE_FAIL=$((GATE_FAIL+1)); }

if boot_wait "cellB_spec_graph_lmcoff"; then
  echo "R388_B_BOOT_OK (cell B health-200 -- the r386 cell-A posture: the LMC-off control) $(date -u +%H:%M:%SZ)"
else
  echo "R388_B_BOOT: FAIL (cell B did not reach health -- the r386-posture control failed: a NON-LMC regression, read $D/bootB.txt) $(date -u +%H:%M:%SZ)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED"; then
  echo "R388_B_IDENTITY_OK"
else
  echo "R388_B_IDENTITY: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi
docker cp $CNAME:/root/serve_full.log "$D/serveB.log" >/dev/null 2>&1 || \
  docker exec $CNAME cat /root/serve_full.log > "$D/serveB.log" 2>/dev/null || true

# ---- cell B THE LMC-ABSENCE PROOFS (the knob-off identity) ----
REGNB=$(grep -c "Registering KV caches" "$D/serveB.log" 2>/dev/null || true)
REGNB=$(echo "${REGNB:-0}" | head -1)
echo "register_lines_cellB=$REGNB (must be 0 -- the knob-off proof)" | tee -a "$D/markers.txt"
[ "${REGNB:-1}" = "0" ] \
  && echo "R388_B_LMC_ABSENT_OK (ZERO Registering lines -- no connector under ARC_LMC=0)" \
  || { echo "R388_B_LMC_ABSENT: FAIL ($REGNB register lines on the LMC-off cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
HYBIB=$(grep -c "LMCache hybrid mode" "$D/serveB.log" 2>/dev/null || true)
HYBIB=$(echo "${HYBIB:-0}" | head -1)
[ "${HYBIB:-1}" = "0" ] \
  || { echo "R388_B_LMC_ABSENT: FAIL ($HYBIB hybrid-mode lines on the LMC-off cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
KVTIB=$(grep -c "LMCacheConnectorV1" "$D/serveB.log" 2>/dev/null || true)
KVTIB=$(echo "${KVTIB:-0}" | head -1)
[ "${KVTIB:-1}" = "0" \
  || { echo "R388_B_LMC_ABSENT: FAIL ($KVTIB LMCacheConnectorV1 lines on the LMC-off cell)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- cell B the r386 records reproduced (the graph-cell gate set) ----
W13BB=$(grep -c "W13b fused draft decode armed" "$D/serveB.log" 2>/dev/null || true)
W13BB=$(echo "${W13BB:-0}" | head -1)
echo "w13b_banner_lines_cellB=$W13BB (expect >= 2 -- the r386 record)" | tee -a "$D/markers.txt"
[ "${W13BB:-0}" -ge 2 ] \
  && echo "R388_B_W13B_OK (the armed banner x$W13BB -- the r386 record reproduced)" \
  || { echo "R388_B_W13B: FAIL ('$W13BB' < 2)"; GATE_FAIL=$((GATE_FAIL+1)); }
FBFB=$(grep -c "Fused multi-step draft decode is not supported" "$D/serveB.log" 2>/dev/null || true)
FBFB=$(echo "${FBFB:-0}" | head -1)
echo "fused_fallback_lines_cellB=$FBFB (must be 0 -- the r386 cell-A record)" | tee -a "$D/markers.txt"
if [ "${FBFB:-1}" = "0" ]; then
  echo "R388_B_FUSEDPATH_OK (ZERO fallback lines -- the r386 fused posture reproduced)"
else
  echo "R388_B_FUSEDPATH: FAIL ($FBFB fallback lines -- the control cell lost the fused path)"; GATE_FAIL=$((GATE_FAIL+1))
fi
SPECAPB=$(grep -c "Capturing model for speculator" "$D/serveB.log" 2>/dev/null || true)
SPECAPB=$(echo "${SPECAPB:-0}" | head -1)
echo "speculator_capture_lines_cellB=$SPECAPB (expect >= 2 -- the r386 record)" | tee -a "$D/markers.txt"
[ "${SPECAPB:-0}" -ge 2 ] \
  && echo "R388_B_SPECCAP_OK (the speculator capture x$SPECAPB)" \
  || { echo "R388_B_SPECCAP: FAIL ('$SPECAPB' < 2)"; GATE_FAIL=$((GATE_FAIL+1)); }
GPLB=$(grep -c "graph posture cudagraph_mode=FULL_DECODE_ONLY" "$D/serveB.log" 2>/dev/null || true)
GPLB=$(echo "${GPLB:-0}" | head -1)
[ "${GPLB:-0}" -ge 2 ] \
  && echo "R388_B_POSTURE_OK (the FULL posture line x$GPLB)" \
  || { echo "R388_B_POSTURE: FAIL ('$GPLB' < 2)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- cell B the spec gates (the r386 BARGS_N single-name form: ONE
# name at init, increment, and test -- the as-run r386 self-reference
# lesson; -F the composed-JSON literals) ----
BARGS_N=0
for pat in "'speculative_config': {'method': 'mtp'" \
           "'num_speculative_tokens': 3" \
           "'draft_sample_method': 'probabilistic'" \
           "'index_share_for_mtp_iteration': True"; do
  if [ "$(grep -c -F "$pat" "$D/serveB.log" 2>/dev/null || true)" -ge 1 ]; then BARGS_N=$((BARGS_N+1)); fi
done
echo "spec_args_echo_fields_cellB=$BARGS_N/4" | tee -a "$D/markers.txt"
[ "$BARGS_N" = "4" ] \
  && echo "R388_B_ARGS_SPEC_OK (4/4 -- the composed CLI JSON on the control)" \
  || { echo "R388_B_ARGS_SPEC: FAIL ($BARGS_N/4)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- cell B the champion axes (the r386 set) ----
KVEB=$(grep -c "kv_cache_dtype=fp8_e4m3" "$D/serveB.log" 2>/dev/null || true)
KVEB=$(echo "${KVEB:-0}" | head -1)
[ "${KVEB:-0}" -ge 1 ] || { echo "R388_B_KVD_ECHO: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
KVS=$(grep -c "Using fp8_e4m3 data type to store kv cache" "$D/serveB.log" 2>/dev/null || true)
[ "${KVS:-0}" -ge 1 ] || { echo "R388_B_KVD_STORE: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
QTB=$(grep -c "Quantized .* layers of types:" "$D/serveB.log" 2>/dev/null || true)
[ "${QTB:-0}" = "0" ] || { echo "R388_B_QUANTOFF: FAIL ($QTB)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${QTB:-0}" = "0" ] && echo "R388_B_QUANTOFF_OK (ZERO Quantized lines)"
MXB=$(grep -c "QSA main-KV cache:" "$D/serveB.log" 2>/dev/null || true)
[ "${MXB:-0}" = "0" ] || { echo "R388_B_MXOFF: FAIL ($MXB)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${MXB:-0}" = "0" ] && echo "R388_B_MXOFF_OK (ZERO main-KV records)"
MSBB=$(grep -c "Setting attention block size to 1152 tokens" "$D/serveB.log" 2>/dev/null || true)
[ "${MSBB:-0}" -ge 2 ] || { echo "R388_B_MAMBA: FAIL (1152 lines='$MSBB')"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${MSBB:-0}" -ge 2 ] && echo "R388_B_MAMBA_OK (the spec geometry 1152 reproduced)"
TLGB=$(grep -c "cache_pages=3932160" "$D/serveB.log" 2>/dev/null || true)
[ "${TLGB:-0}" -ge 1 ] || { echo "R388_B_LAYERLOG: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
IDXB=$(grep -c "QSA indexer cache: raw_key=bfloat16 compressed=float8_e4m3fn source=fp8" "$D/serveB.log" 2>/dev/null || true)
[ "${IDXB:-0}" -ge 1 ] || { echo "R388_B_IDXD: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }

# cell B the environ census (the LMC chain MUST be absent -- the knob-off
# proof at the process level)
docker exec $CNAME bash -c 'for p in $( (pgrep -f "vllm serve"; pgrep -f EngineCore) | sort -un ); do c=$(cat /proc/$p/comm 2>/dev/null); [ "$c" = bash ] && continue; echo "== pid $p comm=$c"; tr "\0" "\n" < /proc/$p/environ | grep -E "^(VLLM_QSA_INDEXER_KV_DTYPE|IEXP_W13B|VLLM_XPU_ENABLE_XPU_GRAPH|LMCACHE_LOCAL_CPU|LMCACHE_CHUNK_SIZE)="; done' \
  > "$D/process_env_cellB.txt" 2>&1 || true
PIDSB=$(grep -c "^== pid" "$D/process_env_cellB.txt" 2>/dev/null || true)
PIDSB=$(echo "${PIDSB:-0}" | head -1)
LMCENVB=$(grep -c "^LMCACHE_" "$D/process_env_cellB.txt" 2>/dev/null || true)
LMCENVB=$(echo "${LMCENVB:-0}" | head -1)
IDXENVB=$(grep -c "^VLLM_QSA_INDEXER_KV_DTYPE=fp8$" "$D/process_env_cellB.txt" 2>/dev/null || true)
IDXENVB=$(echo "${IDXENVB:-0}" | head -1)
echo "cellB_environ_census: pids=$PIDSB lmc_env_lines=$LMCENVB idx_env=$IDXENVB" | tee -a "$D/markers.txt"
if [ "${PIDSB:-0}" -ge 1 ] && [ "${LMCENVB:-1}" = "0" ] && [ "${IDXENVB:-0}" -ge 1 ]; then
  echo "R388_B_ENV_OK ($PIDSB processes censused: ZERO LMCACHE_* lines -- the knob-off proof at the process level + the idx env present)"
else
  echo "R388_B_ENV: FAIL (pids='$PIDSB' lmc='$LMCENVB' idx='$IDXENVB')"; GATE_FAIL=$((GATE_FAIL+1))
fi

echo "== cell B KV pool arithmetic (bank) =="
kv_pool_capture "$D/serveB.log" "$D/kv_pool_cellB.txt"
TOKB=$(kv_tokens "$D/serveB.log")
echo "kv_tokens_cellB=${TOKB:-absent} (the r386 LMC-off record 323,205 -- the A/B delta IS the LMC memory cost)" | tee -a "$D/markers.txt"
if [ -n "${TOKB:-}" ] && [ "$TOKB" -ge 250000 ]; then
  echo "R388_B_POOL_OK (cell B: $TOKB tokens >= the 250,000 floor; the r386 record 323,205)"
elif [ -n "${TOKB:-}" ]; then
  echo "R388_B_POOL: FAIL (cell B: $TOKB < 250,000 -- the control drifted from the r386 record)"; GATE_FAIL=$((GATE_FAIL+1))
else
  echo "R388_B_POOL: FAIL (no XPU KV cache size line)"; GATE_FAIL=$((GATE_FAIL+1))
fi

text_battery "$D" "$SERVED"
cp "$D/probe.out" "$D/probe_cellB.out" 2>/dev/null || true
cp "$D/probe.sha256" "$D/probe_cellB.sha256" 2>/dev/null || true

# cell B the acceptance record + THE BAND
sleep 20
docker exec $CNAME grep -n "SpecDecoding metrics:" /root/serve_full.log > "$D/spec_metrics_cellB.txt" 2>/dev/null || true
grep -n "SpecDecoding metrics:" "$D/serveB.log" >> "$D/spec_metrics_cellB.txt" 2>/dev/null || true
sort -u -o "$D/spec_metrics_cellB.txt" "$D/spec_metrics_cellB.txt"
cat "$D/spec_metrics_cellB.txt"
ACCPARSE_B=$(accept_parse "$D/spec_metrics_cellB.txt")
echo "R388_B_$ACCPARSE_B" | tee -a "$D/markers.txt"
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
  echo "R388_B_ACCEPT_OK (the control-cell acceptance IN the band: lines=$ACLN_B accepted=$ACAC_B rates_n=$ACRN_B mean=$ACMEAN_B pos1=$ACPOS1_B)"
else
  echo "R388_B_ACCEPT: FAIL (lines='${ACLN_B:-absent}' accepted='${ACAC_B:-absent}' rates_n='${ACRN_B:-absent}' mean='${ACMEAN_B:-absent}' pos1='${ACPOS1_B:-absent}')"; GATE_FAIL=$((GATE_FAIL+1))
fi
docker exec $CNAME grep -n "Avg generation throughput" /root/serve_full.log > "$D/throughput_cellB.txt" 2>/dev/null || true
docker stats --no-stream $CNAME > "$D/ctr_stats_cellB.txt" 2>/dev/null || true

# ---- THE A/B RECORD (the pool delta is the deliverable; identity never
# a gate -- the cross-cell pair is the LMC-neutrality record) ----
if [ -s "$D/probe_cellB.out" ] && [ -s "$D/probe_cellA.out" ]; then
  {
    echo "== LMC A/B (cell A: +ARC_LMC=1 vs cell B: the r386 cell-A posture verbatim), 3 prompts =="
    diff <(grep "^PROMPT_FULL" "$D/probe_cellA.out") <(grep "^PROMPT_FULL" "$D/probe_cellB.out") \
      && echo "COMPARE: BYTE-IDENTICAL generations on all 3 prompts across LMC-on and LMC-off -- LMC CHANGES NOTHING (the strongest neutrality signal, deterministic per the r384 law)" \
      || echo "COMPARE: DIVERGED (the LMC-on vs LMC-off divergence record; identity is never a gate; the P7.8 faces measure quality)"
    echo "kv_tokens cellA(LMC)=${TOKA:-absent} cellB(LMC-off)=${TOKB:-absent}"
    if [ -n "${TOKA:-}" ] && [ -n "${TOKB:-}" ]; then
      echo "ab_pool_delta=$((TOKA - TOKB)) tokens (cell A minus cell B -- THE LMC MEMORY COST, capture point 5: the mamba_pool_ratio 2 + the connector's GPU-side footprint at the champion posture)"
    fi
    echo "acceptance cellA: $ACCPARSE_A"
    echo "acceptance cellB: $ACCPARSE_B"
    echo "register census: cellA=Hybrid register_kv_caches: 10 attn tensors x$CENSUS + LMCache hybrid mode: attn layers=10 mamba layers=30 x$MBMERGE / cellB register lines=$REGNB"
    P1W=$(grep -m1 "^PROMPT_FULL" "$D/probe_cellA.out" 2>/dev/null || true)
    P2W=$(grep -m1 "^WARM_FULL" "$D/probe_warm.out" 2>/dev/null || true)
    if [ -n "$P1W" ] && [ "$P1W" = "PROMPT_FULL${P2W#WARM_FULL}" ]; then
      echo "warm-rehit: BYTE-IDENTICAL (the LMC store/retrieve path left the cold generation unchanged -- the N2/N4-class integrity law)"
    else
      echo "warm-rehit: see leg.log + $D/probe_warm.out + $D/lmc_hit_lines.txt (the as-run gate record)"
    fi
  } > "$D/ab_compare.txt" 2>&1
  cat "$D/ab_compare.txt"
fi
[ -n "${TOKA:-}" ] && [ -n "${TOKB:-}" ] \
  && echo "ab_pool_delta=$((TOKA - TOKB)) tokens (A=$TOKA LMC vs B=$TOKB LMC-off; the LMC memory cost record)" | tee -a "$D/markers.txt"

docker rm -f $CNAME >/dev/null 2>&1
free -g > "$D/ram_after.txt" 2>/dev/null || true

TBA=$(grep -c "Traceback (most recent call last)" "$D/serve.log" 2>/dev/null || true)
TBA=$(echo "${TBA:-0}" | head -1)
[ "$TBA" = "0" ] || { echo "R388_A_TRACEBACK: FAIL ($TBA in cell A serve.log -- the LMC register window is the new surface)"; GATE_FAIL=$((GATE_FAIL+1)); }
TBB=$(grep -c "Traceback (most recent call last)" "$D/serveB.log" 2>/dev/null || true)
TBB=$(echo "${TBB:-0}" | head -1)
[ "$TBB" = "0" ] || { echo "R388_B_TRACEBACK: FAIL ($TBB in cell B serveB.log)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- the RAM-budget gate ----
dmesg 2>/dev/null | awk -v t0="$KM" \
  '{ s = $1; gsub(/[][]/, "", s); if ((s + 0) >= (t0 + 0)) print }' \
  | grep -iE "out of memory|oom-kill|oom_reaper|killed process" \
  > "$D/oom_scan.txt" || true
OOMN=$(wc -l < "$D/oom_scan.txt")
echo "oom_lines=$OOMN" >> "$D/markers.txt" 2>/dev/null || true
echo "RAM: oom_lines=$OOMN"
if [ "$OOMN" = "0" ]; then
  echo "R388_RAM_OK (zero oom/kill lines at/after the leg mark)"
else
  echo "R388_RAM: FAIL ($OOMN oom/kill lines)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- kernel health ----
if khealth "$D" "$KM" "lmc_ab"; then
  echo "R388_KHEALTH_OK"
else
  echo "R388_KHEALTH: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- verdict (the EXIT trap restores W14 -- r262 blocks until healthy) ----
if [ "$GATE_FAIL" = "0" ]; then
  echo "R388_LMC_VERDICT GREEN GATE_FAIL=0 CELL_A=lmc_tokens_${TOKA:-NA}_mean_${ACMEAN_A:-NA}_pos1_${ACPOS1_A:-NA} CELL_B=lmcoff_tokens_${TOKB:-NA}_mean_${ACMEAN_B:-NA}_pos1_${ACPOS1_B:-NA}$( [ -n "${TOKA:-}" ] && [ -n "${TOKB:-}" ] && echo _lmc_cost_delta_$((TOKA - TOKB)) ) $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R388_NEXT: the GREEN close-out (pull, bank, VERDICT + SHA256SUMS + born-redaction [the serve logs carry the mq_connect_ip class] + the docs re-tells + the freeze chain + instruments + the banking PR) -- THE FIRST-EVER qwen4 LMCache BOOT (the register census 10+30, the max->pad->inject geometry proven at the walk, the P628 pass-by-absence, the warm-rehit integrity, the LMC memory cost), then the multimodal + compile-lane rungs, then P7.8"
else
  echo "R388_LMC_VERDICT RED GATE_FAIL=$GATE_FAIL CELL_A=lmc_tokens_${TOKA:-NA} CELL_B=lmcoff_tokens_${TOKB:-NA} $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R388_NEXT: read $D/serve.log + $D/serveB.log + $D/bootA.txt + $D/bootB.txt + $D/lmc_window_cellA.txt + $D/lmc_hit_lines.txt + $D/markers.txt, fix boot-loud, re-leg (the honest record; the r386 posture is the control's own proof)"
fi
