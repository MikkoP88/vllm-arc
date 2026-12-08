#!/bin/bash
# r392_lmc_releg_ab.sh -- the P7.7b LMCache RE-LEG on the REPAIRED KIT
# (the r389+r390 image p74j): the walk healed + the third cache class +
# THE CHURN-CELL GATE -- the first ACTUAL LMC retrieval on any lane.
#
# THE RUNG (plan P7.7b; the r388 leg + the r388b survey + the r389/r390
# repair, banks results/2026-12-08-p77-r388-lmc-red/ +
# results/2026-12-08-p77-r388b-idxsurvey/ +
# results/2026-12-08-p77-r389-r390-kitrepair/):
#   - the r388 leg ran the FIRST-EVER qwen4 LMCache boot on the
#     UNCHANGED p74i wheel-kit and BOTH TP workers died ~3 min in at
#     the kit's own fail-loud p628 gate: the classification walk is
#     WRAPPER-BLIND -- the 0.30 hybrid-manager assembly wraps each
#     group's spec in UniformTypeKVCacheSpecs, so the kit's raw
#     isinstance chain matched NOTHING (attn_names=[], the dense-form
#     metadata fallback, the five-width raise [128, 140, 512, 196608,
#     573440]). Cell B (LMC-off) reproduced the r386/r388 records clean
#     (pool 323,205, the acceptance band, banner x2, capture x2) -- the
#     environment was proven; the LMC wiring was the defect.
#   - the r388b survey located BOTH root defects from the pinned wheel
#     bytes: (1) the wrapper-blind walk (upstream-inherited -- the wheel
#     ships its own fix pattern, iter_layer_specs() :1278-1287 +
#     is_full_attention_spec() :1290-1304), and (2) the attn+mamba-only
#     store/retrieve set (the compressed QSA idx cache NEVER joins --
#     externally hit tokens are never re-processed so idx states cannot
#     be re-derived, and the unloaded external region holds UNZEROED
#     freed-block residue that can win topk slots = SILENT QUALITY
#     CORRUPTION) -- and the dense-lane vacuity: the r249-class 'etriev'
#     retrieval gates were defeated TWICE-OVER (the pattern collision
#     with the Creating-LMCacheEngine config dumps + the scheduler's
#     preemption law: remote <= local -> loads nothing external), so
#     ZERO actual LMC retrievals have EVER fired on ANY lane; the LMC
#     load path was UNTESTED everywhere.
#   - the r389+r390 repair (the fork kit, +619/-2 at the 12c3fd7c
#     content commit, PR #376): r389 the per-layer (name, spec) walk --
#     the UniformTypeKVCacheSpecs branch FIRST iterating
#     kv_cache_specs.items() (the wheel's own convention), the
#     MLAAttentionSpec idx THIRD CLASS classified BEFORE the Full/
#     Sliding branch (it SUBCLASSES FullAttentionSpec -- the subclass
#     trap), the CircularBufferSpec ring skipped (prefix_cacheable
#     False), the plain chains kept VERBATIM below (the dense lane's
#     certified ARC_LMC=0 path byte-preserved); r390 the third cache
#     class end-to-end -- QSAIdxPageConnector (block-granular, the
#     index-share law: ONE block-id space), the CPU-only sync dedicated
#     engine (the FLOORED pool ratio: the idx horizon >= the attn
#     horizon, the attn engine the lookup authority), the register laws
#     + the register-tail VACUITY guard, the lockstep lag-path i-tuple
#     capture + the mamba -> idx -> attn flush replay with the
#     failure-propagation consistency laws, the idx-first immediate
#     store, the retrieve equality check, and THE LOAD-EVENT INSTRUMENT
#     ("LMCache load event: req=%s attn=%d idx=%d tokens" -- fires ONLY
#     when rows actually landed; lmcache 0.5.6 has NO INFO-level
#     retrieval event).
#   - THIS leg rides the NEW image p74j (the improvement-convergence
#     law: the UNCHANGED-p74i pin is r388's record; the kit fix rides
#     the build -- vllm-arc:v0.30.0-b70-p74j = p74i + the 1-file lmcint
#     overlay of the 12c3fd7c content commit, built_by=r391; the 8
#     inherited kit files byte-identical, the serve vehicle UNCHANGED:
#     the rig's r386 build c02fa7a2, VERIFIED IN PLACE, never
#     re-shipped).
#
# THE CHURN-CELL GATE (the r388b-design NON-VACUOUS LMC-only gate; the
# end-to-end telemetry law -- the load path finally measured):
#   PASS 1  a long probe (~8k tokens, deterministic corpus) through
#           the NATIVE path -- fresh prompt, no cache anywhere; on
#           completion the lag-path store captures + flushes ->
#           "Stored N out of total N tokens." events fire (the probe's
#           prefix chunks land in the 16 GiB CPU store).
#   CHURN   unique prompts (~8k tokens each) until the accumulated
#           prompt tokens exceed pool*5/4 (the LMC-on pool record
#           316,888; the native GPU prefix cache is LRU -- every cached
#           block from BEFORE the churn evicts once the churn exceeds
#           the pool; the CPU store survives: ~6 GB << 16 GiB, the
#           probe's chunks stay banked).
#   PASS 2  the SAME probe again: native local hit 0 (evicted), the LMC
#           external lookup full (>= the 1024-token MIN_RETRIEVE
#           floor) -> THE LOAD FIRES: the kit's load-event line -- the
#           FIRST ACTUAL LMC retrieval recorded on any lane -- and the
#           LMC-served generation must be BYTE-IDENTICAL to the pass-1
#           native-path record (the externally restored attn+idx+mamba
#           rows reproduce the native computation exactly -- the
#           correctness proof the vacuity era never had).
#   THE VACUITY CONTROL (two-sided): ZERO load events through the
#           whole native phase -- battery + warm-rehit + the entire
#           churn (fresh or native-hit requests never fire the
#           instrument); the instrument reads 0, then fires exactly
#           when the external path serves. A cross-restart variant is
#           OUT of scope (local_cpu-only store dies with the process
#           -- a future lane).
#
# THE CAPTURE POINTS (named BEFORE the leg):
#   1. THE WALK CENSUS: "LMCache compressed idx layers: 10 (third cache
#      class; block=... head=... tokens_per_state=... dtype=...)" -- the
#      MLAAttentionSpec third class classified (10 compressed idx
#      layers on the 40-layer target).
#   2. THE REGISTER CENSUS: "Hybrid register_kv_caches: 10 attn tensors
#      (engine expects 10 layers)" + "QSA idx register: 10 tensors
#      (blocks=..., states_per_block=..., width=..., row_bytes=...)"
#      -- the index-share law live (ONE block-id space).
#   3. THE IDX ENGINE SURFACE: "QSA idx engine CPU pool scaled 16 GB ->
#      N GB (ratio=...)" + the qsa_idx engine ids + "Mamba engine CPU
#      pool scaled" (the merged mamba engine) + "LMCache hybrid mode:
#      attn layers=10 mamba layers=30" (NOT the r388 dense fallback).
#   4. THE DENSE-FALLBACK BANNER GONE: the r388 signature
#      "kv_shape=(41, 2, 1024, 1, 256)" ABSENT (pass-by-absence -- the
#      r388 death mode's own metadata line).
#   5. THE FAIL-LOUD SET ALL SILENT (pass-by-absence): the p628
#      uniform-row gate, the mamba differing-page-geometry raise, the
#      idx differing-geometry raise, the r390 vacuity guard, the
#      idx retrieve mismatch.
#   6. THE STORE FIRES (churn pass 1): "Stored N out of total N
#      tokens." events.
#   7. THE LOAD-EVENT INSTRUMENT: 0 pre-pass-2, >= 1 post-pass-2, and
#      every fired line carries idx == attn (the lockstep invariant's
#      observable).
#   8. THE LMC-SERVED BYTE-IDENTITY: pass 2 == pass 1, byte-for-byte.
#   9. THE POOL DELTA: cell A (LMC on) vs cell B (LMC off, the same
#      posture) -- the LMC memory cost (the r388 record -6,317); pool
#      floor >= 250,000 both cells.
#  10. THE ACCEPTANCE WINDOWS IN THE r383 BAND both cells (the r384
#      determinism law: in-band acceptance = the correctness proof; a
#      collapse = the wrong-logits family = RED).
#  11. HYGIENE + THE PROCESS-ENVIRON CENSUS: the 10-var LMCACHE_*
#      chain in the serve process environ (cell A) + ZERO LMCACHE_*
#      (cell B -- the knob-off proof) + zero oom/kernel-fault/
#      traceback both cells + the champion axes holding under LMC
#      (the r386 set verbatim).
#  PLUS the cross-cell battery byte-identity (LMC changes nothing) and
#  the warm-rehit byte-identity (the native cache-hit path).
#
# THE REPAIRED INSTRUMENTS (the r388 honest-record defects, fixed here):
#   - KVTC: the r388 dict-form grep ("'kv_connector': '...") can never
#     match the args echo's OBJECT form -- the repaired gate greps
#     "KVTransferConfig(kv_connector='LMCacheConnectorV1'" (the byte
#     form proven in the r388 bank serve.log).
#   - KVTIB: the r388 test line was missing its closing "]" -- '['
#     errored exit 2 and the || branch fired as a FALSE FAIL; the
#     repaired line is a complete test.
#
# Gates (GATE_FAIL is a count; R392_LMC_VERDICT GREEN = zero):
#   R392_MANIFEST_OK      the p74j manifest quartet (fork_sha
#                         12c3fd7c / built_by=r391 / p74i parent /
#                         p74g grandparent) + the installed FORM pins
#                         (the r383 trio + THE W13B ARM SET) + THE LMC
#                         KIT SET (the repaired adapter md5 f080d912 +
#                         the unchanged HMA connector -- the stale-
#                         image refusal)
#   R392_SERVESCRIPT_OK   the rig's r386 build (c02fa7a2) + the
#                         passthrough FORM byte-checked + the r383
#                         backup on disk
#   R392_NLAYERS/MTPCFG/FACOUNT/PLESTORE_OK   the staged-checkpoint
#                         preflight
#   R392_A_*              cell A: the r386 graph-cell gate set + the
#                         LMC engine surface + the register census +
#                         THE IDX CENSUS SET (1-5) + the REPAIRED KVTC
#                         + the champion axes + the environ census +
#                         pool + the battery + the warm-rehit + the
#                         acceptance band + THE CHURN-CELL GATES (6-8)
#   R392_B_*              cell B (LMC-off control): the r386 records
#                         reproduced + the LMC-absence proofs (no
#                         Registering, no hybrid-mode, no store
#                         worker, no idx census lines, no load events,
#                         no LMCacheConnectorV1 [the REPAIRED KVTIB],
#                         no LMCACHE_* environ lines)
#   R392_ABTHEO_OK        the A/B record (pool delta + the acceptance
#                         pair + the cross-cell identity)
#   R392_RAM_OK/KHEALTH   zero oom/kill + zero kernel-fault dmesg
#   R392_W14_RESTORE_OK   the trap restore reached HEALTH_OK/GEN_OK or
#                         ALREADY_HEALTHY
# Banked evidence (no gate): the LMC window bytes (every register/
# census/store/override line), the load-event lines, the churn corpus
# arithmetic + the hit-rate lines, the capture windows, the memory
# lines, the throughput lines, the process-environ captures, the full
# serve logs docker-cp'd to the bank dir.
#
# THE HONEST-RISKS NOTE (the r388 protocol): if cell A dies at boot
# again, the capture points locate the class -- a death INSIDE the
# register window with the walk census ABSENT = the stale-image class
# (the manifest/kit-md5 preflight should have caught it); a death with
# the walk census PRESENT and the register census ABSENT = a NEW
# register-path defect class (the vacuity guard / the index-share
# raise are fail-loud and their lines name themselves). If the load
# never fires in pass 2: either the eviction arithmetic fell short
# (honest record: cum vs pool, raise the churn target) or the external
# path broke (the r388b preemption law re-read from the banked bytes).
# Every failure is an honest recorded RED, never a gate fudge.
#
# W14 discipline: docker stop radiance-test before the leg (it owns
# host port 8000); the EXIT trap restores W14 via the CLEAN recipe
# (r262_w14_restore.sh). Foreign containers (radiance-test,
# vxk-arc3-builder, litellm-proxy) are never killed.
#
# Launch (ship + build + launch in SEPARATE ssh calls, md5-verified;
# pre-mkdir the log dir BEFORE the launch):
#   local:  ARC_RIG=<user>@<rig> tools/ar/r391_ship_p74j.sh
#   ssh rig: nohup setsid bash /root/build/r391_build_p74j.sh \
#     > /root/build/p74j_r391_build.log 2>&1 &   # poll R391_DONE
#   ssh rig: md5sum /root/build/r392_lmc_releg_ab.sh   # == the ship's
#     R391_LEG_MD5; and /root/build/serve_arc_b70.sh == c02fa7a2
#   ssh rig: mkdir -p /root/build/p77_r392_lmc_releg
#   ssh rig: nohup setsid bash /root/build/r392_lmc_releg_ab.sh \
#     > /root/build/p77_r392_lmc_releg/leg.log 2>&1 &
set -uo pipefail
R=/root/build
IMG=vllm-arc:v0.30.0-b70-p74j
CNAME=arc-p74j
MODELM=/models/qwen4-35b-a3b-fp8
SERVED=qwen4-35b-a3b-fp8
PLE=/pleoffload_q4a3b
CACHE_GB=15
D=$R/p77_r392_lmc_releg
GATE_FAIL=0
SERVE_MD5=c02fa7a2ea0b999eb6c74b3316e53ecc   # the rig's r386 build
                      # (the r372 repo form + the r383 rig-side delta +
                      # the default-identical IEXP_W13B passthrough) --
                      # VERIFIED IN PLACE, never re-shipped
SERVE_BAK_MD5=3039353f870d7912c489d1ee00357833  # the r383 backup
PASS_FORM='${IEXP_W13B:+export IEXP_W13B=${IEXP_W13B};}'
PIN=12c3fd7cc6f43d5565e4adedafab7583c038b758      # p74j (the r391 build)
PARENT=62e9c60c0ce5166ebdab8fad7b583169481490fa   # p74i
GRAND=7c6bdf08aac14f544ae3f4d5441831132932d268    # p74g
KIT_MD5=f080d9121e887058dd26296238112995          # the REPAIRED kit adapter
HMA_MD5=8348b5bbf3d1ea1d318594d2e7740ccf          # the unchanged HMA connector
INT6_BYTES=15360344064
SCALES_BYTES=1280028672
CHURN_CORPUS_N=110     # unique churn prompts (~8k tokens each)
CHURN_TARGET=400000     # raised to pool*5/4 once the cell-A pool is read
mkdir -p "$D"

# ---- the r301 canonical forms (kernel health, W14 restore, boot wait,
# the text battery) -- the r388 runner's own bytes ----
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

# THE WARM RE-HIT PROBE (the native cache-hit integrity law): the
# SECOND identical Paris request through the resident native prefix
# cache must return the BYTE-IDENTICAL text (temp-0).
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
    || { echo "R392_A_WARMREQ: FAIL (the warm re-send returned nothing -- read $CD/probe_warm.out)"; GATE_FAIL=$((GATE_FAIL+1)); return; }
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
    echo "R392_A_WARMREHIT_OK (the warm re-send BYTE-IDENTICAL to the cold Paris generation -- the native cache-hit path changes NOTHING; the N2/N4-class integrity law)"
  else
    echo "R392_A_WARMREHIT: FAIL (the warm re-send diverged from the cold Paris generation: cold='$P1' warm='$P2' -- the cache path CORRUPTED the outputs = RED; read $CD/probe_warm.out)"; GATE_FAIL=$((GATE_FAIL+1))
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
# fork kit source, never guessed; the r392 additions cover the whole
# third-class surface)
lmc_window_bank() {  # $1 = out file
  local O=$1
  : > "$O"
  docker exec $CNAME grep -n "lmcache_connector] _install OK" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "LMCache initialized for role" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Registering KV caches" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Hybrid register_kv_caches" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "LMCache hybrid mode" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "forcing lmcache chunk_size" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Mamba dtype page override" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Mamba engine CPU pool scaled" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "LMC store worker ACTIVE" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "LMCache compressed idx layers" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "QSA idx register" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "QSA idx engine CPU pool scaled" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "QSA idx dtype override" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "qsa_idx" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "LMCache load event" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "arc r390" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Mamba groups with differing page geometry" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Compressed idx layers with differing geometry" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "arc p628" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Hybrid models do not support layerwise" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "EAGLE detected" /root/serve_full.log >> "$O" 2>/dev/null || true
  cat "$O"
}

# ---- THE CHURN-CELL MACHINERY (the r388b design) ----
build_churn_corpus() {  # $1 = dir -- deterministic unique prompts,
  # ~8k tokens each (the probe spans ~7 LMC chunks and ~6 hash blocks,
  # both far beyond the 1024-token MIN_RETRIEVE floor)
  mkdir -p "$1"
  python3 - "$1" <<'PYEOF'
import json, sys
d = sys.argv[1]
def words(seed, n):
    base = ["alpha","bravo","charlie","delta","echo","foxtrot","golf","hotel",
            "india","juliet","kilo","lima","mike","november","oscar","papa",
            "quebec","romeo","sierra","tango","uniform","victor","whiskey",
            "xray","yankee","zulu"]
    x = (seed * 7919 + 13) % (2**31)
    out = []
    for i in range(n):
        x = (x * 1103515245 + 12345) % (2**31)
        out.append(base[x % 26] + "-" + str(i) + "-" + str(x % 9973))
    return " ".join(out)
probe = ("The following is a technical inventory manifest. "
         + words(1, 1400)
         + " END OF MANIFEST. Based solely on this manifest, state its total item count as a single number.")
with open(d + "/churn_probe.json", "w", newline="\n") as f:
    json.dump({"prompt": probe, "max_tokens": 64, "temperature": 0,
               "logprobs": 1}, f)
for s in range(110):
    p = ("Reference ledger " + str(s) + ". " + words(1000 + s, 1400)
         + " End of ledger. Reply with the single word: done.")
    with open(d + "/churn_%02d.json" % s, "w", newline="\n") as f:
        json.dump({"prompt": p, "max_tokens": 2, "temperature": 0}, f)
PYEOF
}

churn_probe_pass() {  # $1 = tag (CHURN1/CHURN2) $2 = out file -- the
  # long probe through the completions API; records the full text +
  # usage + the nan-logprob canary
  curl -s -m 600 http://127.0.0.1:8000/v1/completions \
    -H 'Content-Type: application/json' --data-binary @"$D/churn/churn_probe.json" \
    | python3 -c '
import json, math, sys
tag = sys.argv[1]
try:
    r = json.load(sys.stdin)
except Exception as e:
    print(tag + "_PARSE_FAIL", str(e)); sys.exit(0)
u = r.get("usage") or {}
c = (r.get("choices") or [{}])[0]
t = c.get("text") or ""
lp = (c.get("logprobs") or {})
vals = [x for x in (lp.get("token_logprobs") or []) if x is not None]
n = sum(1 for v in vals if isinstance(v, float) and math.isnan(v))
print(tag + "_OK", "prompt_tokens", u.get("prompt_tokens"),
      "completion_tokens", u.get("completion_tokens"),
      "LP_N", len(vals), "LP_NAN", n)
print(tag + "_FULL", repr(t))' "$1" > "$2" 2>&1
  cat "$2"
}

churn_cell() {  # THE CHURN-CELL GATE: pass 1 (native + store) ->
  # CHURN (LRU eviction) -> pass 2 (THE LOAD FIRES + byte-identity)
  local cum=0
  local pt=0
  local i=0
  local t0=0
  local P1C=""
  local P2C=""
  build_churn_corpus "$D/churn"
  echo "R392_CHURN_BEGIN (target=$CHURN_TARGET tokens vs pool=${TOKA:-NA} -- the LRU eviction arithmetic; corpus=$CHURN_CORPUS_N prompts)"
  # PASS 1 -- the long probe through the NATIVE path (fresh: no cache
  # anywhere; the store events fire on completion)
  churn_probe_pass CHURN1 "$D/churn_pass1.out"
  grep -q "^CHURN1_OK" "$D/churn_pass1.out" \
    || { echo "R392_A_CHURN1: FAIL (pass 1 returned nothing -- read $D/churn_pass1.out)"; GATE_FAIL=$((GATE_FAIL+1)); CHURN_CUM=$cum; return; }
  grep -qE "LP_NAN [1-9]" "$D/churn_pass1.out" \
    && { echo "R392_A_CHURN1_NAN: FAIL (nan logprobs on the native-path probe)"; GATE_FAIL=$((GATE_FAIL+1)); }
  sleep 20   # the lag-path store flush (off-thread) completes
  STORES1=$(gcount "Stored .* out of total .* tokens")
  echo "churn_pass1_store_lines=$STORES1 (expect >= 1: the probe's prefix chunks stored to the CPU tier)" | tee -a "$D/markers.txt"
  [ "${STORES1:-0}" -ge 1 ] \
    && echo "R392_A_CHURNSTORE_OK (the STORE events fired x$STORES1 -- the lag-path capture + the mamba -> idx -> attn flush replay through the repaired walk)" \
    || { echo "R392_A_CHURNSTORE: FAIL (no store events for the probe -- the store set never captured; read the serve log store window)"; GATE_FAIL=$((GATE_FAIL+1)); }
  # CHURN -- unique prompts until cum >= CHURN_TARGET (the native GPU
  # prefix cache is LRU: once the churn exceeds the pool every cached
  # block from before the churn -- the probe's included -- evicts)
  : > "$D/churn_cum.txt"
  while [ $i -lt $CHURN_CORPUS_N ] && [ "$cum" -lt "$CHURN_TARGET" ]; do
    t0=$(date +%s)
    pt=$(curl -s -m 900 http://127.0.0.1:8000/v1/completions \
      -H 'Content-Type: application/json' --data-binary @"$D/churn/$(printf '%02d' $i).json" \
      | python3 -c '
import json, sys
try:
    r = json.load(sys.stdin)
    print((r.get("usage") or {}).get("prompt_tokens") or 0)
except Exception:
    print(0)' 2>&1 | tail -1)
    case "$pt" in ''|*[!0-9]*) pt=0;; esac
    cum=$((cum + pt))
    echo "CHURN i=$i prompt_tokens=$pt cum=$cum dt=$(( $(date +%s) - t0 ))s" >> "$D/churn_cum.txt"
    i=$((i+1))
  done
  tail -4 "$D/churn_cum.txt"
  echo "churn_total_tokens=$cum (target $CHURN_TARGET; the GPU pool ${TOKA:-NA} -- the probe's blocks are LRU-evicted once cum exceeds the pool)" | tee -a "$D/markers.txt"
  # THE VACUITY CONTROL (the two-sided proof's negative side): ZERO
  # load events through the ENTIRE native phase -- the battery + the
  # warm-rehit + the whole churn (fresh or native-hit requests never
  # fire the instrument)
  LOADS0=$(gcount "LMCache load event: req=")
  echo "load_events_pre_pass2=$LOADS0 (must be 0 -- the instrument's vacuity control)" | tee -a "$D/markers.txt"
  [ "${LOADS0:-1}" = "0" ] \
    && echo "R392_A_LOADVACUITY_OK (ZERO load events through the whole native phase -- the instrument is not vacuous; it fires ONLY when the external path actually serves)" \
    || { echo "R392_A_LOADVACUITY: FAIL ($LOADS0 load events before pass 2 -- the instrument fired outside the LMC path; read the lines)"; GATE_FAIL=$((GATE_FAIL+1)); }
  # PASS 2 -- the SAME probe: the native blocks evicted -> local hit 0,
  # the LMC external lookup full -> THE LOAD FIRES
  churn_probe_pass CHURN2 "$D/churn_pass2.out"
  grep -q "^CHURN2_OK" "$D/churn_pass2.out" \
    || { echo "R392_A_CHURN2: FAIL (pass 2 returned nothing -- read $D/churn_pass2.out)"; GATE_FAIL=$((GATE_FAIL+1)); CHURN_CUM=$cum; return; }
  grep -qE "LP_NAN [1-9]" "$D/churn_pass2.out" \
    && { echo "R392_A_CHURN2_NAN: FAIL (nan logprobs on the LMC-loaded probe -- the loaded rows corrupted the path)"; GATE_FAIL=$((GATE_FAIL+1)); }
  docker exec $CNAME grep -n "LMCache load event: req=" /root/serve_full.log > "$D/load_event_lines.txt" 2>/dev/null || true
  cat "$D/load_event_lines.txt"
  LOADS2=$(wc -l < "$D/load_event_lines.txt")
  echo "load_events_after_pass2=$LOADS2 (expect >= 1 -- THE FIRST ACTUAL LMC RETRIEVAL ON ANY LANE)" | tee -a "$D/markers.txt"
  [ "${LOADS2:-0}" -ge 1 ] \
    && echo "R392_A_CHURNLOAD_OK (THE LOAD FIRED x$LOADS2 -- the churn cell's non-vacuity proof: the probe served from the LMC store, the first actual retrieval any lane has ever recorded; the r388b vacuity era CLOSED)" \
    || { echo "R392_A_CHURNLOAD: FAIL (the load never fired: cum=$cum vs pool=${TOKA:-NA} -- either the eviction fell short [honest: record + raise the churn target] or the external path broke; read $D/churn_cum.txt + the serve log)"; GATE_FAIL=$((GATE_FAIL+1)); }
  # the load-event equality law (the lockstep invariant's observable:
  # every fired line carries idx == attn -- the kit raises on mismatch,
  # so a fired mismatched line would be a contradiction)
  MISM=$(sed 's/.*attn=\([0-9][0-9]*\) idx=\([0-9][0-9]*\).*/\1 \2/' "$D/load_event_lines.txt" 2>/dev/null | awk '$1 != $2' | wc -l)
  [ "${MISM:-0}" = "0" ] \
    && echo "R392_A_LOADEQ_OK (every fired load event carries idx == attn -- the lockstep store/retrieve invariant held)" \
    || { echo "R392_A_LOADEQ: FAIL ($MISM mismatched load-event lines)"; GATE_FAIL=$((GATE_FAIL+1)); }
  # THE BYTE-IDENTITY GATE: pass 1 (the native-path record) vs pass 2
  # (the LMC-served generation) -- the externally restored rows must
  # reproduce the native computation exactly
  P1C=$(grep -m1 "^CHURN1_FULL" "$D/churn_pass1.out" 2>/dev/null || true)
  P2C=$(grep -m1 "^CHURN2_FULL" "$D/churn_pass2.out" 2>/dev/null || true)
  if [ -n "$P1C" ] && [ "$P1C" = "CHURN1_FULL${P2C#CHURN2_FULL}" ]; then
    echo "R392_A_CHURNIDENT_OK (the LMC-SERVED generation BYTE-IDENTICAL to the native-path record -- the externally restored attn+idx+mamba rows reproduce the native computation exactly; the churn cell's correctness proof)"
  else
    echo "R392_A_CHURNIDENT: FAIL (the LMC-served generation diverged from the native-path record: native='$P1C' lmc='$P2C' -- the loaded rows corrupted the output = RED; read $D/churn_pass1.out $D/churn_pass2.out)"; GATE_FAIL=$((GATE_FAIL+1))
  fi
  # the eviction/hit-rate + store evidence (bank)
  docker exec $CNAME grep -n "Prefix cache hit rate" /root/serve_full.log | tail -8 > "$D/churn_hitrate.txt" 2>/dev/null || true
  cat "$D/churn_hitrate.txt"
  docker exec $CNAME grep -n "Stored .* out of total .* tokens" /root/serve_full.log | tail -12 > "$D/churn_store_lines.txt" 2>/dev/null || true
  docker exec $CNAME grep -n "SpecDecoding metrics:" /root/serve_full.log | tail -4 > "$D/spec_metrics_churn.txt" 2>/dev/null || true
  sha256sum "$D/churn/churn_probe.json" > "$D/churn_probe.sha256" 2>/dev/null || true
  CHURN_CUM=$cum
}

# ---- preflight ----
echo "R392_LMC_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG cellA=$MODELM+ARC_SPEC=3+ARC_SPEC_INDEX_SHARE=1+IEXP_W13B=1+ARC_GRAPH=1+ARC_LMC=1 (the REPAIRED KIT p74j) cellB=the-r386-cellA-posture(LMC-off) kv=fp8_e4m3 idx=fp8 bank=$D (the P7.7b LMCache RE-LEG: the r389 walk + the r390 third cache class + THE CHURN-CELL GATE -- pass 1 store, CHURN to LRU eviction, pass 2 THE LOAD FIRES + the LMC-served byte-identity; the first actual LMC retrieval on any lane)"
KM=$(kmark); echo "kernel_mark=$KM"
free -g > "$D/ram_before.txt" 2>/dev/null || true

docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74j_fork_sha=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74j_fork_sha=$PIN" \
  || { echo "R392_MANIFEST_STALE (no p74j_fork_sha=$PIN -- not the r391 build)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74j_built_by=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74j_built_by=r391" \
  || { echo "R392_NOT_THE_R391_BUILD"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74j_parent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74j_parent=p74i_fork_sha=$PARENT" \
  || { echo "R392_PARENT_PIN_MISMATCH (need the p74i parent pin 62e9c60c)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74j_grandparent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74j_grandparent=p74g_fork_sha=$GRAND" \
  || { echo "R392_GRANDPARENT_PIN_MISMATCH (need the p74g grandparent pin 7c6bdf08)"; exit 1; }
# the installed FORM pins the lane DEPENDS ON (the r363b law): the r383
# trio verbatim (unchanged bytes -- the p74j overlay touched only the
# kit adapter)
IDXN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^                \"QSA indexer cache: raw_key=bfloat16 compressed=%s source=%s\",$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/indexer_qsa.py' 2>/dev/null)
IDXN=$(echo "${IDXN:-IDX_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$IDXN" = "1" ] \
  || { echo "R392_IDXDTYPE_FORM_STALE (installed indexer_qsa.py record-message count='$IDXN' != 1)"; exit 1; }
TLOGN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^        logger.info($" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/offload/ple_nvme.py' 2>/dev/null)
TLOGN=$(echo "${TLOGN:-PLEF_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$TLOGN" = "1" ] \
  || { echo "R392_LAYERLOG_FORM_STALE (installed ple_nvme.py logger.info count='$TLOGN' != 1)"; exit 1; }
FLAGV4N=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^            self.mx_v4 = self.kv_cache_dtype in (\"mxk8v4\", \"mxfp4\")$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/qsa.py' 2>/dev/null)
FLAGV4N=$(echo "${FLAGV4N:-QSA_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$FLAGV4N" = "1" ] \
  || { echo "R392_FLAGCONTRACT_FORM_STALE (installed qsa.py in-tuple mx_v4 derivation count='$FLAGV4N' != 1)"; exit 1; }
# THE W13B ARM SET (the r386 preflight set verbatim -- the posture rides it)
WENVN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^_W13B = os.environ.get(\"IEXP_W13B\", \"0\") == \"1\"$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WENVN=$(echo "${WENVN:-W13B_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$WENVN" = "1" ] \
  || { echo "R392_W13B_ARM_STALE (installed draft_quant.py module-level env read count='$WENVN' != 1)"; exit 1; }
WINSTN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^def _install_fused_draft() -> None:$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WINSTN=$(echo "${WINSTN:-0}" | head -1 | tr -d '[:space:]')
[ "$WINSTN" = "1" ] \
  || { echo "R392_W13B_ARM_STALE (installed _install_fused_draft count='$WINSTN' != 1)"; exit 1; }
WARBN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "W13b fused draft decode armed" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WARBN=$(echo "${WARBN:-0}" | head -1 | tr -d '[:space:]')
[ "$WARBN" = "1" ] \
  || { echo "R392_W13B_ARM_STALE (installed armed-banner text count='$WARBN' != 1)"; exit 1; }
WAMRN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^    if _W13B:$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WAMRN=$(echo "${WAMRN:-0}" | head -1 | tr -d '[:space:]')
[ "$WAMRN" = "1" ] \
  || { echo "R392_W13B_ARM_STALE (installed arm-branch count='$WAMRN' != 1)"; exit 1; }
WQSAN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -Fc "    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH" /opt/venv/lib/python3.12/site-packages/vllm/models/qwen4_exp/common/qsa_cache.py' 2>/dev/null)
WQSAN=$(echo "${WQSAN:-0}" | head -1 | tr -d '[:space:]')
[ "$WQSAN" = "1" ] \
  || { echo "R392_W13B_TARGET_STALE (installed wheel qsa_cache.py QSAMetadataBuilder UNIFORM_BATCH declaration count='$WQSAN' != 1)"; exit 1; }
# THE LMC KIT SET (the stale-image refusal): the repaired adapter md5 +
# the unchanged HMA connector -- the r391 build's in-image asserts
# re-proved the full set; the runner spot-checks the two files the
# register walk itself depends on
KITMD5_A=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py 2>/dev/null | cut -d" " -f1' 2>/dev/null | head -1)
[ "${KITMD5_A:-x}" = "$KIT_MD5" ] \
  || { echo "R392_LMCKIT_STALE (lmcint/vllm_v1_adapter.py md5='$KITMD5_A' != $KIT_MD5 -- the r389+r390 repair did NOT land; the stale-kit arm fired)"; exit 1; }
KITMD5_B=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcache_hma_connector.py 2>/dev/null | cut -d" " -f1' 2>/dev/null | head -1)
[ "${KITMD5_B:-x}" = "$HMA_MD5" ] \
  || { echo "R392_LMCKIT_STALE (lmcache_hma_connector.py md5='$KITMD5_B' != $HMA_MD5 -- the HMA connector drifted)"; exit 1; }
echo "R392_MANIFEST_OK (p74j @ $PIN, the r391 build, p74i parent, p74g grandparent; the lane's installed-byte dependencies re-proven: the r383 trio + THE W13B ARM SET + THE LMC KIT SET [the repaired adapter $KIT_MD5 + the HMA connector $HMA_MD5])"

# ---- the serve build: the rig's r386 build (ZERO serve delta this leg;
# the r388 precedent -- verified in place, never re-shipped) ----
RM=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1)
[ "${RM:-x}" = "$SERVE_MD5" ] \
  || { echo "R392_SERVESCRIPT_REFUSED (rig='$RM' want='$SERVE_MD5' -- the r386 build is the leg's pin; if drifted, restore from .r383bak + re-apply the r383 spec-flag delta + the r386 passthrough [the banked as-run tools]; NEVER ship the repo's r372-lineage copy over it)"; exit 1; }
PASSN=$(grep -Fc "$PASS_FORM" $R/serve_arc_b70.sh 2>/dev/null || true)
PASSN=$(echo "${PASSN:-0}" | head -1)
[ "$PASSN" = "1" ] \
  || { echo "R392_SERVESCRIPT_REFUSED (the passthrough FORM count='$PASSN' != 1 -- the pinned md5 without the passthrough bytes is impossible; the script drifted)"; exit 1; }
BAKM=$(md5sum $R/serve_arc_b70.sh.r383bak 2>/dev/null | cut -d' ' -f1)
[ "${BAKM:-x}" = "$SERVE_BAK_MD5" ] \
  || { echo "R392_SERVESCRIPT_BAK_REFUSED (the r383 backup md5='$BAKM' != $SERVE_BAK_MD5 -- the restore path must stay byte-exact)"; exit 1; }
echo "R392_SERVESCRIPT_OK ($SERVE_MD5 the rig's r386 build + the r383 backup restorable @ $SERVE_BAK_MD5 -- ZERO serve delta this leg: the LMC block is the base script's own ARC_LMC-gated model-agnostic path)"

# ---- the staged-config derivations (the r379 HOST-PROBE law) ----
[ -f "$MODELM/config.json" ] \
  || { echo "R392_NLAYERS_REFUSED (config.json absent at $MODELM)"; exit 1; }
NL=$(python3 -c 'import json
c = json.load(open("'"$MODELM"'/config.json"))
t = c.get("text_config") or c
print(t["num_hidden_layers"])' 2>&1 | tail -1)
case "$NL" in
  ''|*[!0-9]*) echo "R392_NLAYERS_REFUSED (derivation failed: '$NL')"; exit 1;;
esac
[ "$NL" = "40" ] \
  || { echo "R392_NLAYERS_REFUSED (num_hidden_layers='$NL' != 40)"; exit 1; }
echo "R392_NLAYERS_OK (text_config.num_hidden_layers=$NL, host python3)"
MTPN=$(python3 -c 'import json
c = json.load(open("'"$MODELM"'/config.json"))
t = c.get("text_config") or c
m = t.get("mtp") or {}
v = t.get("mtp_num_hidden_layers", m.get("num_hidden_layers", "ABSENT"))
print(v)' 2>&1 | tail -1)
[ "$MTPN" = "1" ] \
  || { echo "R392_MTPCFG_REFUSED (the mtp layer derivation='$MTPN' != 1)"; exit 1; }
echo "R392_MTPCFG_OK (the mtp layer count=1 -- the 1-layer draft)"
# THE REGISTER-CENSUS EXPECTATION derivation (the r387 layer-census law:
# the config's own layer_types array -- the gate's expected count derives
# from the staged bytes, never guessed)
FA=$(python3 -c 'import json
c = json.load(open("'"$MODELM"'/config.json"))
t = c.get("text_config") or c
lt = t.get("layer_types") or []
print(sum(1 for x in lt if x == "full_attention"))' 2>&1 | tail -1)
case "$FA" in
  ''|*[!0-9]*) echo "R392_FACOUNT_REFUSED (the full_attention derivation failed: '$FA')"; exit 1;;
esac
[ "$FA" = "10" ] \
  || { echo "R392_FACOUNT_REFUSED (full_attention layers='$FA' != 10 -- the r387-derived register expectation broken at the staged bytes)"; exit 1; }
echo "R392_FACOUNT_OK (the staged config's own layer_types: full_attention=$FA -> the register census expects $FA attn tensors)"
[ -f "$MODELM/model.safetensors.index.json" ] \
  || { echo "R392_CHAMPION_MODEL_REFUSED ($MODELM absent)"; exit 1; }

# ---- the PLE store ----
TB=$(stat -c %s "$PLE/ple_ngram.int6" 2>/dev/null || echo -n)
SB=$(stat -c %s "$PLE/ple_ngram.scales.f16" 2>/dev/null || echo -n)
[ "$TB" = "$INT6_BYTES" ] && [ "$SB" = "$SCALES_BYTES" ] \
  || { echo "R392_PLESTORE_REFUSED (the champion store at $PLE: int6 '${TB:-absent}' scales '${SB:-absent}')"; exit 1; }
echo "R392_PLESTORE_OK ($PLE: int6 $TB B + scales $SB B)"

if docker ps --format '{{.Names}}' | grep -q '^arc-'; then
  echo "R392_REFUSED (an arc leg is already live -- never a second leg)"; exit 1
fi

# ---- W14 stop (owns host port 8000; stopped, never killed) ----
docker stop radiance-test
echo "R392_W14_STOPPED $(date -u +%H:%M:%SZ)"

# ===================== CELL A: champion + spec + W13b + graphs + LMC (the REPAIRED kit) =====================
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
  || { echo "R392_A_P7LINE: FAIL (the P7 line does not show compile=graph)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_P7 textonly=1 compile=graph topk=fused plecache=15g idxdtype=fp8" "$D/bootA.txt" \
  && echo "R392_A_P7LINE_OK (bootA: compile=graph)"
grep -q "ARC_SERVE_KNOBS dtype=<config-driven> kvdtype=fp8_e4m3" "$D/bootA.txt" \
  || { echo "R392_A_KVD_BOOT: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_KNOBS dtype=<config-driven> kvdtype=fp8_e4m3" "$D/bootA.txt" \
  && echo "R392_A_KVD_BOOT_OK (bootA: kvdtype=fp8_e4m3)"
grep -q "ARC_SERVE_LAUNCHED .*graph=1 spec=3 gmu=" "$D/bootA.txt" \
  || { echo "R392_A_LAUNCH: FAIL (the launch echo does not show graph=1 spec=3)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED .*graph=1 spec=3 gmu=" "$D/bootA.txt" \
  && echo "R392_A_LAUNCH_OK (bootA: graph=1 spec=3 + ARC_LMC=1 [the runner env -- the LMC knob is the ONLY delta vs the r386 cell A])"
grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven> qcfg= graph=1" "$D/bootA.txt" \
  || { echo "R392_A_QCFG_BOOT: FAIL (the UNSET quant posture lost on the LMC cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven> qcfg= graph=1" "$D/bootA.txt" \
  && echo "R392_A_QCFG_BOOT_OK (the unset-quant posture under LMC)"
grep -q "ARC_SERVE_SKIN family=qwen4" "$D/bootA.txt" \
  || { echo "R392_A_SKIN: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED" "$D/bootA.txt" \
  || { echo "R392_A_LAUNCH: FAIL (no launch echo)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -qE "FATAL: ARC_TEMPLATE|FATAL: ARC_RPARSER|FATAL: ARC_TPARSER" "$D/bootA.txt" \
  && { echo "R392_A_SKIN: FAIL (a skin guard fired)"; GATE_FAIL=$((GATE_FAIL+1)); }
if grep -q "ARC_SERVE_LAUNCHED .*model=$MODELM" "$D/bootA.txt"; then
  echo "R392_A_MODEL_OK (the champion FP8 checkpoint dir in the launch echo)"
else
  echo "R392_A_MODEL: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- cell A boot wait ----
if boot_wait "cellA_spec_graph_lmc_releg"; then
  echo "R392_A_BOOT_OK (cell A health-200 -- the champion + the draft under FULL_DECODE_ONLY graphs + the W13b fused-draft arm + ARC_LMC=1 ON THE REPAIRED KIT: the walk survived the register, the third cache class live) $(date -u +%H:%M:%SZ)"
else
  echo "R392_A_BOOT: FAIL (cell A did not reach health -- THE RE-LEG'S OWN SURFACE: read $D/bootA.txt + the serve log for the register window [the capture points locate the class: the walk census ABSENT = the stale-image class; the walk census PRESENT + the register census ABSENT = a NEW register-path defect; every fail-loud line names itself] $(date -u +%H:%M:%SZ)"; GATE_FAIL=$((GATE_FAIL+1))
fi
free -g > "$D/ram_after_bootA.txt" 2>/dev/null || true

if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED"; then
  echo "R392_A_IDENTITY_OK ($SERVED)"
else
  echo "R392_A_IDENTITY: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- THE LMC GATES (the r387/r388 set + THE IDX CENSUS SET; every byte
# form from the fork kit source -- grep -F where a literal bracket or
# paren could class) ----
LMCINST=$(gcount "_install OK")
[ "${LMCINST:-0}" -ge 1 ] \
  && echo "R392_A_LMCINSTALL_OK (the [lmcache_connector] hook install x$LMCINST)" \
  || { echo "R392_A_LMCINSTALL: FAIL (no _install OK line -- the kit never bound into the serve process)"; GATE_FAIL=$((GATE_FAIL+1)); }
LMCINIT=$(gcount "LMCache initialized for role")
[ "${LMCINIT:-0}" -ge 1 ] \
  && echo "R392_A_LMCINIT_OK (the engine init x$LMCINIT -- role/version/metadata banner)" \
  || { echo "R392_A_LMCINIT: FAIL (no init banner)"; GATE_FAIL=$((GATE_FAIL+1)); }
REGN=$(gcount "Registering KV caches")
[ "${REGN:-0}" -ge 1 ] \
  && echo "R392_A_REGISTER_OK (Registering KV caches x$REGN)" \
  || { echo "R392_A_REGISTER: FAIL (no register line -- the connector never saw the kv_caches dict)"; GATE_FAIL=$((GATE_FAIL+1)); }
# THE REGISTER CENSUS -- the r387-derived 10-attn expectation, -F the
# literal parens
CENSUS=$(docker exec $CNAME grep -Fc "Hybrid register_kv_caches: 10 attn tensors (engine expects 10 layers)" /root/serve_full.log 2>/dev/null)
CENSUS=$(echo "${CENSUS:-0}" | head -1)
echo "register_census_10_lines=$CENSUS (the r387 derivation: 10 full_attention QSA layers -> 10 attn tensors; the dense-lane form was '17 attn tensors (engine expects 17 layers)')" | tee -a "$D/markers.txt"
[ "${CENSUS:-0}" -ge 1 ] \
  && echo "R392_A_CENSUS_OK (Hybrid register_kv_caches: 10 attn tensors x$CENSUS -- THE R387-DERIVED REGISTER CENSUS MEASURED LIVE ON THE REPAIRED KIT)" \
  || { echo "R392_A_CENSUS: FAIL (the 10-tensor census form count='$CENSUS' -- grep the serve log for 'Hybrid register_kv_caches' to read the ACTUAL census; a mismatch = an honest record, the derivation's assumption broken = RED)"; GATE_FAIL=$((GATE_FAIL+1)); }
# THE MAMBA MERGE CENSUS (the kit's own hybrid-mode line: attn=10 mamba=30
# page_bytes=1152 -- the r387 max->pad->inject chain's observable)
MBMERGE=$(docker exec $CNAME grep -Fc "LMCache hybrid mode: attn layers=10 mamba layers=30" /root/serve_full.log 2>/dev/null)
MBMERGE=$(echo "${MBMERGE:-0}" | head -1)
echo "mamba_census_lines=$MBMERGE (expect >= 1: attn layers=10 mamba layers=30 -- the two mamba spec classes walked into ONE merged engine at the SAME padded page, AND the wrapper-group walk classified the full set)" | tee -a "$D/markers.txt"
[ "${MBMERGE:-0}" -ge 1 ] \
  && echo "R392_A_MAMBA_CENSUS_OK (LMCache hybrid mode: attn layers=10 mamba layers=30 -- THE R389 WALK CLASSIFIED THROUGH THE WRAPPER: GDN + PLE at the IDENTICAL padded page, the r387 max->pad->inject answer + the r389 per-layer walk BOTH measured live)" \
  || { echo "R392_A_MAMBA_CENSUS: FAIL (count='$MBMERGE' -- grep 'LMCache hybrid mode' for the actual census; 0 lines = the wrapper-blind r388 failure mode REFIREING = the stale kit, read the manifest/kit-md5 preflight output)"; GATE_FAIL=$((GATE_FAIL+1)); }
# ---- THE IDX CENSUS SET (the r390 third cache class live) ----
IDXC=$(docker exec $CNAME grep -Fc "LMCache compressed idx layers: 10 (third cache class; " /root/serve_full.log 2>/dev/null)
IDXC=$(echo "${IDXC:-0}" | head -1)
echo "idx_walk_census_lines=$IDXC (expect >= 1: 10 compressed idx layers -- the MLAAttentionSpec third class classified BEFORE the Full/Sliding branch)" | tee -a "$D/markers.txt"
[ "${IDXC:-0}" -ge 1 ] \
  && echo "R392_A_IDXWALK_OK (LMCache compressed idx layers: 10 x$IDXC -- THE R389 THIRD-CLASS WALK CENSUS: the compressed QSA idx cache classified, the r388 wrapper-blind death mode's exact missing observable)" \
  || { echo "R392_A_IDXWALK: FAIL (the walk census count='$IDXC' -- the idx layers never classified; grep 'LMCache compressed idx layers' for the actual census)"; GATE_FAIL=$((GATE_FAIL+1)); }
IDXREG=$(docker exec $CNAME grep -Fc "QSA idx register: 10 tensors (" /root/serve_full.log 2>/dev/null)
IDXREG=$(echo "${IDXREG:-0}" | head -1)
echo "idx_register_census_lines=$IDXREG (expect >= 1: 10 idx tensors under the index-share law -- ONE block-id space, the QSA pages packed beside the main KV pages)" | tee -a "$D/markers.txt"
[ "${IDXREG:-0}" -ge 1 ] \
  && echo "R392_A_IDXREG_OK (QSA idx register: 10 tensors x$IDXREG -- THE R390 REGISTER CENSUS: the third cache class wired into the store/retrieve set, the register-tail vacuity guard passed)" \
  || { echo "R392_A_IDXREG: FAIL (the idx register census count='$IDXREG' -- grep 'QSA idx register' for the actual census; absent with the engine built = the vacuity guard should have fired [find its line])"; GATE_FAIL=$((GATE_FAIL+1)); }
IDXPOOL=$(docker exec $CNAME grep -Fc "QSA idx engine CPU pool scaled " /root/serve_full.log 2>/dev/null)
IDXPOOL=$(echo "${IDXPOOL:-0}" | head -1)
echo "idx_pool_scale_lines=$IDXPOOL (expect >= 1: the dedicated CPU-only sync engine, the FLOORED attn/idx ratio -- the idx horizon >= the attn horizon)" | tee -a "$D/markers.txt"
[ "${IDXPOOL:-0}" -ge 1 ] \
  && echo "R392_A_IDXPOOL_OK (the idx engine CPU pool scale line x$IDXPOOL -- the third engine built, the attn engine the lookup authority)" \
  || { echo "R392_A_IDXPOOL: FAIL (no idx pool scale line -- the dedicated engine never built despite the idx classification; read the register window)"; GATE_FAIL=$((GATE_FAIL+1)); }
IDXDTO=$(gcount "QSA idx dtype override")
echo "idx_dtype_override_lines=$IDXDTO (banked, never gated -- fires only when the spec's declared row bytes LIE about the registered tensor dtype; the register census's row_bytes value is the dtype-true record either way)" | tee -a "$D/markers.txt"
# THE DENSE-FALLBACK BANNER GONE (the r388 death signature, pass-by-absence)
DENSEFB=$(gcount "kv_shape=(41, 2, 1024, 1, 256)")
echo "dense_fallback_banner_lines=$DENSEFB (must be 0 -- the r388 metadata fallback form)" | tee -a "$D/markers.txt"
[ "${DENSEFB:-1}" = "0" ] \
  && echo "R392_A_DENSEFALLBACK_GONE (ZERO r388 dense-fallback banners -- the metadata carries the TRUE hybrid walk, the wrapper-blind signature absent)" \
  || { echo "R392_A_DENSEFALLBACK: FAIL ($DENSEFB dense-fallback banner lines -- the r388 metadata fallback REFIREING: the walk classified nothing; read the manifest/kit-md5 preflight output)"; GATE_FAIL=$((GATE_FAIL+1)); }
# THE FAIL-LOUD SET -- ALL SILENT (pass-by-absence)
CHUNKF=$(gcount "forcing lmcache chunk_size")
[ "${CHUNKF:-0}" -ge 1 ] \
  && echo "R392_A_CHUNK_OK (the chunk-size forcing to mamba tokens_per_page x$CHUNKF)" \
  || { echo "R392_A_CHUNK: FAIL (no forcing line -- the chunk clamp never ran)"; GATE_FAIL=$((GATE_FAIL+1)); }
GEOMRAISE=$(gcount "Mamba groups with differing page geometry")
[ "${GEOMRAISE:-1}" = "0" ] \
  && echo "R392_A_GEOMETRY_OK (ZERO differing-page-geometry raises -- the max->pad->inject chain held: GDN + PLE one geometry at the walk)" \
  || { echo "R392_A_GEOMETRY: FAIL ($GEOMRAISE raises -- the r387 derivation BROKE at the boot: the two mamba spec classes reached the walk with different geometry; read the raise window)"; GATE_FAIL=$((GATE_FAIL+1)); }
IDXGEOMRAISE=$(gcount "Compressed idx layers with differing geometry")
[ "${IDXGEOMRAISE:-1}" = "0" ] \
  && echo "R392_A_IDXGEOM_OK (ZERO idx differing-geometry raises -- the cross-layer idx uniformity held)" \
  || { echo "R392_A_IDXGEOM: FAIL ($IDXGEOMRAISE raises -- the idx layers reached the walk with differing geometry)"; GATE_FAIL=$((GATE_FAIL+1)); }
P628=$(gcount "arc p628")
[ "${P628:-1}" = "0" ] \
  && echo "R392_A_P628_OK (ZERO p628 row-width raises -- the uniform hd256 attn rows passed the fail-loud gate THE R388 BOOT DIED AT)" \
  || { echo "R392_A_P628: FAIL ($P628 p628 lines -- the uniform-row gate FIRED: mixed row widths at the attn tensors; read the raise window)"; GATE_FAIL=$((GATE_FAIL+1)); }
VACGUARD=$(gcount "arc r390: QSA idx engine built but no idx tensors")
[ "${VACGUARD:-1}" = "0" ] \
  && echo "R392_A_VACGUARD_QUIET (ZERO vacuity-guard raises -- the idx engine's tensors wired)" \
  || { echo "R392_A_VACGUARD: FAIL ($VACGUARD vacuity-guard raises -- the engine built but its tensors never registered; read the raise window)"; GATE_FAIL=$((GATE_FAIL+1)); }
RETMIS=$(gcount "QSA idx retrieve mismatch")
[ "${RETMIS:-1}" = "0" ] \
  && echo "R392_A_RETMIS_QUIET (ZERO retrieve-mismatch raises -- the lockstep invariant held through every retrieval)" \
  || { echo "R392_A_RETMIS: FAIL ($RETMIS retrieve-mismatch raises -- an attn hit without its idx hit; read the raise window)"; GATE_FAIL=$((GATE_FAIL+1)); }
STOREW=$(gcount "LMC store worker ACTIVE")
[ "${STOREW:-0}" -ge 1 ] \
  && echo "R392_A_STOREWORKER_OK (the off-thread store flush x$STOREW)" \
  || { echo "R392_A_STOREWORKER: FAIL (no store-worker line)"; GATE_FAIL=$((GATE_FAIL+1)); }
PAGEOV=$(gcount "Mamba dtype page override")
echo "mamba_dtype_page_override_lines=$PAGEOV (banked, never gated -- the v136b raw-storage view record; the lmc_window captures it)" | tee -a "$D/markers.txt"
# the EAGLE detection (the spec lane under LMC -- the draft adds NO
# tensor: the :2206 warning, never gated, banked)
EAGLEN=$(gcount "EAGLE detected")
echo "eagle_detect_lines=$EAGLEN (banked, never gated -- the draft-layer detection record under LMC)" | tee -a "$D/markers.txt"
lmc_window_bank "$D/lmc_window_cellA.txt"

# ---- THE GRAPH GATES (the r386 set verbatim -- the posture must hold
# under LMC + the third cache class) ----
GPL=$(gcount "graph posture cudagraph_mode=FULL_DECODE_ONLY")
echo "graph_posture_FULL_lines=$GPL (expect >= 2)" | tee -a "$D/markers.txt"
[ "${GPL:-0}" -ge 2 ] \
  && echo "R392_A_POSTURE_OK (the graph posture line x$GPL: FULL_DECODE_ONLY held under LMC)" \
  || { echo "R392_A_POSTURE: FAIL (FULL_DECODE_ONLY posture lines='$GPL' < 2)"; GATE_FAIL=$((GATE_FAIL+1)); }
GPT=$(gcount "(VLLM_XPU_ENABLE_XPU_GRAPH=True)")
[ "${GPT:-0}" -ge 2 ] \
  || { echo "R392_A_GRAPHTOKEN: FAIL ('$GPT')"; GATE_FAIL=$((GATE_FAIL+1)); }
W13BAN=$(gcount "W13b fused draft decode armed")
echo "w13b_banner_lines=$W13BAN (expect >= 2)" | tee -a "$D/markers.txt"
[ "${W13BAN:-0}" -ge 2 ] \
  && echo "R392_A_W13B_ARMED_OK (the armed banner x$W13BAN)" \
  || { echo "R392_A_W13B_ARMED: FAIL (banner lines='$W13BAN' < 2)"; GATE_FAIL=$((GATE_FAIL+1)); }
W13BF=$(gcount "W13b install failed")
[ "${W13BF:-0}" = "0" ] \
  || { echo "R392_A_W13B_INSTALL: FAIL ('$W13BF')"; GATE_FAIL=$((GATE_FAIL+1)); }
W13BR=$(gcount "W13b: metadata without a relaunch closure")
[ "${W13BR:-0}" = "0" ] \
  || { echo "R392_A_W13B_REFUSAL: FAIL ('$W13BR')"; GATE_FAIL=$((GATE_FAIL+1)); }
FBFALL=$(gcount "Fused multi-step draft decode is not supported")
echo "fused_fallback_lines_cellA=$FBFALL (must be 0 -- the fused path holds under LMC + the idx engine)" | tee -a "$D/markers.txt"
if [ "${FBFALL:-1}" = "0" ]; then
  echo "R392_A_FUSEDPATH_OK (ZERO :120 fallback lines under LMC)"
else
  echo "R392_A_FUSEDPATH: FAIL ($FBFALL fallback lines -- the LMC composition broke the fused path)"; GATE_FAIL=$((GATE_FAIL+1))
fi
SPECAP=$(gcount "Capturing model for speculator")
echo "speculator_capture_lines=$SPECAP (expect >= 2)" | tee -a "$D/markers.txt"
[ "${SPECAP:-0}" -ge 2 ] \
  && echo "R392_A_SPECCAP_OK (the speculator capture x$SPECAP under LMC)" \
  || { echo "R392_A_SPECCAP: FAIL ('$SPECAP' < 2)"; GATE_FAIL=$((GATE_FAIL+1)); }
TGTBAR=$(gcount "Capturing CUDA graphs (FULL)")
SPECBARS=$(gcount "Capturing prefill CUDA graphs")
SPECBARS2=$(gcount "Capturing decode CUDA graphs")
echo "capture_bars_cellA: target_FULL_bars=$TGTBAR spec_prefill=$SPECBARS spec_decode=$SPECBARS2" | tee -a "$D/markers.txt"
if [ "${TGTBAR:-0}" -ge 1 ] && [ "${SPECBARS:-0}" -ge 1 ] && [ "${SPECBARS2:-0}" -ge 1 ]; then
  echo "R392_A_BARS_OK (all three capture surfaces present)"
else
  echo "R392_A_BARS: FAIL (target='$TGTBAR' prefill='$SPECBARS' decode='$SPECBARS2')"; GATE_FAIL=$((GATE_FAIL+1))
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
  && echo "R392_A_ARGS_SPEC_OK (the args echo 4/4)" \
  || { echo "R392_A_ARGS_SPEC: FAIL ($AARGS_N/4)"; GATE_FAIL=$((GATE_FAIL+1)); }
ECSP=$(gcount "speculative_config=SpeculativeConfig(method='mtp'")
ECNP=$(gcount "num_spec_tokens=3")
if [ "${ECSP:-0}" -ge 1 ] && [ "${ECNP:-0}" -ge 1 ]; then
  echo "R392_A_ECHO_SPEC_OK (the EngineCore echo pair)"
else
  echo "R392_A_ECHO_SPEC: FAIL ('$ECSP'/'$ECNP')"; GATE_FAIL=$((GATE_FAIL+1))
fi
DRES=$(gcount "Resolved architecture: Qwen4ExpMTP")
TRES=$(gcount "Resolved architecture: Qwen4MoeForConditionalGeneration")
docker exec $CNAME grep -n -B3 -A8 "Resolved architecture: Qwen4" /root/serve_full.log > "$D/draftload_window_cellA.txt" 2>/dev/null || true
docker exec $CNAME grep -n -B2 -A4 "Overriding draft model max model len" /root/serve_full.log >> "$D/draftload_window_cellA.txt" 2>/dev/null || true
echo "draft_resolution: draft=Qwen4ExpMTP:$DRES target=Qwen4MoeForConditionalGeneration:$TRES" | tee -a "$D/markers.txt"
if [ "${DRES:-0}" = "1" ] && [ "${TRES:-0}" -ge 1 ]; then
  echo "R392_A_DRAFTRES_OK (the fork's own resolution pair)"
else
  echo "R392_A_DRAFTRES: FAIL ('$DRES'/'$TRES')"; GATE_FAIL=$((GATE_FAIL+1))
fi
DLEN=$(gcount "Overriding draft model max model len from 1048576 to 262144")
[ "${DLEN:-0}" -ge 1 ] \
  && echo "R392_A_DRAFTLEN_OK (the draft max-len clamp x$DLEN)" \
  || { echo "R392_A_DRAFTLEN: FAIL ('$DLEN')"; GATE_FAIL=$((GATE_FAIL+1)); }
KW=$(gcount "Enabling num_speculative_tokens > 1 will run")
[ "${KW:-0}" -ge 1 ] \
  && echo "R392_A_KWARN_OK (the k>1 warning x$KW)" \
  || { echo "R392_A_KWARN: FAIL ('$KW')"; GATE_FAIL=$((GATE_FAIL+1)); }
DKW=$(gcount "is enabled but no KV cache group could be identified as the draft model's")
echo "spec_posture_records_cellA: draft_kv_group_warn=$DKW (banked, never gated -- the r383 :2206 class: the draft rides the target groups, adds NO tensor to the register walk)" | tee -a "$D/markers.txt"
# THE KV-TRANSFER-CONFIG ECHO -- THE REPAIRED KVTC (the r388 instrument
# defect fixed: the args echo prints the OBJECT form, never the dict
# form -- the byte shape proven in the r388 bank serve.log)
KVTC=$(gcount "KVTransferConfig(kv_connector='LMCacheConnectorV1'")
[ "${KVTC:-0}" -ge 1 ] \
  && echo "R392_A_KVTC_OK (the kv-transfer-config OBJECT form in the args echo x$KVTC -- LMCacheConnectorV1 + kv_both + mamba_pool_ratio; the REPAIRED gate form, the r388 dict-form blind spot closed)" \
  || { echo "R392_A_KVTC: FAIL (no KVTransferConfig(kv_connector='LMCacheConnectorV1' in the args echo -- the LMC_FLAG never reached the CLI)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- cell A champion axes (the r383/r386 set) ----
CNONE=$(gcount "CompilationMode.NONE")
[ "${CNONE:-0}" -ge 1 ] \
  || { echo "R392_A_COMPILE: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${CNONE:-0}" -ge 1 ] && echo "R392_A_COMPILE_OK (CompilationMode.NONE under LMC)"
DBF=$(gcount "dtype=torch.bfloat16")
[ "${DBF:-0}" -ge 1 ] || { echo "R392_A_DTYPE: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${DBF:-0}" -ge 1 ] && echo "R392_A_DTYPE_OK (dtype=torch.bfloat16 x$DBF)"
KVEA=$(gcount "kv_cache_dtype=fp8_e4m3")
[ "${KVEA:-0}" -ge 1 ] || { echo "R392_A_KVD_ECHO: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${KVEA:-0}" -ge 1 ] && echo "R392_A_KVD_ECHO_OK (kv_cache_dtype=fp8_e4m3 x$KVEA)"
KVSA=$(gcount "Using fp8_e4m3 data type to store kv cache")
[ "${KVSA:-0}" -ge 1 ] || { echo "R392_A_KVD_STORE: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${KVSA:-0}" -ge 1 ] && echo "R392_A_KVD_STORE_OK (the fp8 store line x$KVSA)"
MXTOTA=$(gcount "QSA main-KV cache:")
[ "${MXTOTA:-0}" = "0" ] \
  || { echo "R392_A_MXOFF: FAIL ($MXTOTA main-KV records)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${MXTOTA:-0}" = "0" ] && echo "R392_A_MXOFF_OK (ZERO main-KV records)"
QTA=$(gcount "Quantized .* layers of types:")
echo "quantlines_cellA: total_lines=$QTA (must be 0)" | tee -a "$D/markers.txt"
if [ "${QTA:-0}" = "0" ]; then
  echo "R392_A_QUANTOFF_OK (ZERO Quantized lines)"
else
  echo "R392_A_QUANTOFF: FAIL ($QTA)"; GATE_FAIL=$((GATE_FAIL+1))
fi
MSD=$(gcount "mamba_ssm_cache_dtype': 'float16'")
MSB=$(gcount "Setting attention block size to 1152 tokens")
MSP=$(gcount "Padding mamba page size by 2.86%")
if [ "${MSD:-0}" -ge 1 ] && [ "${MSB:-0}" -ge 2 ] && [ "${MSP:-0}" -ge 2 ]; then
  echo "R392_A_MAMBA_OK (mamba dtype + the SPEC-posture geometry 1152/2.86% under LMC)"
else
  echo "R392_A_MAMBA: FAIL (dtype='$MSD' 1152='$MSB' padding='$MSP' -- the r386 record 1/2/2)"; GATE_FAIL=$((GATE_FAIL+1))
fi
TLG=$(gcount "cache_pages=3932160")
TLB=$(gcount "cache_pages=2097152")
if [ "${TLG:-0}" -ge 1 ] && [ "${TLB:-0}" = "0" ]; then
  echo "R392_A_LAYERLOG_OK (the 15 GiB tier x$TLG + zero 8 GB defaults)"
else
  echo "R392_A_LAYERLOG: FAIL ('$TLG'/'$TLB')"; GATE_FAIL=$((GATE_FAIL+1))
fi
IDXA=$(gcount "QSA indexer cache: raw_key=bfloat16 compressed=float8_e4m3fn source=fp8")
IDXAD=$(gcount "QSA indexer cache: raw_key=bfloat16 compressed=bfloat16 source=auto")
docker exec $CNAME grep -n "QSA indexer cache:" /root/serve_full.log > "$D/idx_records_cellA.txt" 2>/dev/null || true
echo "idx_records_cellA: fp8_lines=$IDXA auto_lines=$IDXAD" | tee -a "$D/markers.txt"
if [ "${IDXA:-0}" -ge 1 ] && [ "${IDXAD:-0}" = "0" ]; then
  echo "R392_A_IDXD_RECORD_OK (the champion idx posture)"
else
  echo "R392_A_IDXD_RECORD: FAIL ('$IDXA'/'$IDXAD')"; GATE_FAIL=$((GATE_FAIL+1))
fi
IDXW=$(gcount "Unknown vLLM environment variable detected: VLLM_QSA_INDEXER_KV_DTYPE")
[ "${IDXW:-0}" -ge 1 ] || { echo "R392_A_IDXD_ENVWARN: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${IDXW:-0}" -ge 1 ] && echo "R392_A_IDXD_ENVWARN_OK (x$IDXW)"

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
LMCENV4=$(grep -c "^LMCACHE_MAX_LOCAL_CPU_SIZE=16$" "$D/process_env_cellA.txt" 2>/dev/null || true)
LMCENV4=$(echo "${LMCENV4:-0}" | head -1)
echo "cellA_environ_census: pids=$PIDSA w13b_env=$W13BENV xpu_graph_env=$XPUENV idx_env=$IDXENVA lmc_localcpu=$LMCENV1 lmc_chunk=$LMCENV2 lmc_loglevel=$LMCENV3 lmc_maxcpusize=$LMCENV4" | tee -a "$D/markers.txt"
if [ "${PIDSA:-0}" -ge 1 ] && [ "${W13BENV:-0}" -ge 1 ] && [ "${XPUENV:-0}" -ge 1 ] && [ "${IDXENVA:-0}" -ge 1 ] && [ "${LMCENV1:-0}" -ge 1 ] && [ "${LMCENV2:-0}" -ge 1 ] && [ "${LMCENV3:-0}" -ge 1 ] && [ "${LMCENV4:-0}" -ge 1 ]; then
  echo "R392_A_ENV_OK ($PIDSA processes censused: IEXP_W13B=1 + VLLM_XPU_ENABLE_XPU_GRAPH=1 + the idx env + THE LMCACHE_* CHAIN present in the serve process environ -- ARC_LMC=1 reached the engine)"
else
  echo "R392_A_ENV: FAIL (pids='$PIDSA' w13b='$W13BENV' xpu='$XPUENV' idx='$IDXENVA' lmc_localcpu='$LMCENV1' lmc_chunk='$LMCENV2' lmc_loglevel='$LMCENV3' lmc_maxcpusize='$LMCENV4')"; GATE_FAIL=$((GATE_FAIL+1))
fi

docker cp $CNAME:/root/serve_full.log "$D/serve.log" >/dev/null 2>&1 || \
  docker exec $CNAME cat /root/serve_full.log > "$D/serve.log" 2>/dev/null || true
echo "== cell A KV pool arithmetic (bank) =="
kv_pool_capture "$D/serve.log" "$D/kv_pool_cellA.txt"
TOKA=$(kv_tokens "$D/serve.log")
echo "kv_tokens_cellA=${TOKA:-absent} (the r388 LMC-on record 316,888 -- the third cache class is CPU-side, the GPU pool should reproduce it; the A/B delta vs cell B IS the LMC memory cost)" | tee -a "$D/markers.txt"
if [ -n "${TOKA:-}" ] && [ "$TOKA" -ge 250000 ]; then
  echo "R392_A_POOL_OK (cell A: $TOKA tokens >= the 250,000 floor)"
elif [ -n "${TOKA:-}" ]; then
  echo "R392_A_POOL: FAIL (cell A: $TOKA < 250,000 -- the LMC composition consumed the KV budget beyond the honest band; read $D/kv_pool_cellA.txt)"; GATE_FAIL=$((GATE_FAIL+1))
else
  echo "R392_A_POOL: FAIL (no XPU KV cache size line)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# THE CHURN TARGET derivation (pool*5/4 -- the LRU eviction arithmetic
# self-calibrates to the measured pool)
if [ -n "${TOKA:-}" ] && [ "$TOKA" -ge 250000 ]; then
  CHURN_TARGET=$(( TOKA * 5 / 4 ))
  echo "churn_target=pool*5/4=$CHURN_TARGET tokens (the LRU eviction margin)" | tee -a "$D/markers.txt"
fi

# ---- cell A generations (the e2e proof through captured fused draft
# + the LMC store path) ----
text_battery "$D" "$SERVED"
cp "$D/probe.out" "$D/probe_cellA.out" 2>/dev/null || true
cp "$D/probe.sha256" "$D/probe_cellA.sha256" 2>/dev/null || true

# ---- THE WARM RE-HIT PROBE (the native cache-hit integrity) ----
warm_rehit_probe "$D" "$SERVED"

# ---- THE ACCEPTANCE GATE (capture point 10: the r383 band; the r384
# determinism law: in-band acceptance = the correctness proof; captured
# BEFORE the churn cell so the band reads the battery's windows, never
# the churn requests') ----
sleep 20
docker exec $CNAME grep -n "SpecDecoding metrics:" /root/serve_full.log > "$D/spec_metrics_cellA.txt" 2>/dev/null || true
docker cp $CNAME:/root/serve_full.log "$D/serve.log" >/dev/null 2>&1 || true
grep -n "SpecDecoding metrics:" "$D/serve.log" >> "$D/spec_metrics_cellA.txt" 2>/dev/null || true
sort -u -o "$D/spec_metrics_cellA.txt" "$D/spec_metrics_cellA.txt"
cat "$D/spec_metrics_cellA.txt"
ACCPARSE_A=$(accept_parse "$D/spec_metrics_cellA.txt")
echo "R392_A_$ACCPARSE_A" | tee -a "$D/markers.txt"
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
  echo "R392_A_ACCEPT_OK (THE ACCEPTANCE GATE GREEN: lines=$ACLN_A accepted=$ACAC_A rates_n=$ACRN_A mean=$ACMEAN_A pos1=$ACPOS1_A -- IN the r383 band [mean 2.45-2.67, pos1 0.818-0.884]; the r384 law: deterministic under temp-0 -- the LMC path + the third cache class left the draft acceptance UNDISTURBED = the correctness proof; a collapse fails MASSIVELY, these floors never tune)"
else
  echo "R392_A_ACCEPT: FAIL (lines='${ACLN_A:-absent}' accepted='${ACAC_A:-absent}' rates_n='${ACRN_A:-absent}' mean='${ACMEAN_A:-absent}' pos1='${ACPOS1_A:-absent}' -- a BELOW-BAND value under LMC = the LMC store/retrieve corrupted the draft path = RED; read $D/spec_metrics_cellA.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- THE CHURN-CELL GATE (capture points 6-8: THE LOAD PATH MEASURED
# -- the first actual LMC retrieval on any lane) ----
churn_cell

# the fused-selection + throughput records (bank)
FUSEDN=$(gcount "_qsa_topk_expand")
echo "R392_A_FUSED_KERNEL_LINES=${FUSEDN:-0}" | tee -a "$D/markers.txt"
docker exec $CNAME grep -n "Avg generation throughput" /root/serve_full.log > "$D/throughput_cellA.txt" 2>/dev/null || true
docker stats --no-stream $CNAME > "$D/ctr_stats_cellA.txt" 2>/dev/null || true
docker cp $CNAME:/root/serve_full.log "$D/serveA_final.log" >/dev/null 2>&1 || true

# ===================== CELL B: the r386 cell-A posture VERBATIM (LMC-off) =====================
echo "R392_CELLB_BEGIN (the r386 cell-A posture VERBATIM: ARC_SPEC=3 + ARC_SPEC_INDEX_SHARE=1 + IEXP_W13B=1 + ARC_GRAPH=1, ARC_LMC=0 -- the A/B axis is LMC ONLY)"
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
  || { echo "R392_B_P7LINE: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_P7 textonly=1 compile=graph topk=fused plecache=15g idxdtype=fp8" "$D/bootB.txt" \
  && echo "R392_B_P7LINE_OK (bootB: compile=graph)"
grep -q "ARC_SERVE_LAUNCHED .*graph=1 spec=3 gmu=" "$D/bootB.txt" \
  || { echo "R392_B_LAUNCH: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED .*graph=1 spec=3 gmu=" "$D/bootB.txt" \
  && echo "R392_B_LAUNCH_OK (bootB: graph=1 spec=3 -- the r386 cell-A posture verbatim)"
grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven> qcfg= graph=1" "$D/bootB.txt" \
  || { echo "R392_B_QCFG_BOOT: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven> qcfg= graph=1" "$D/bootB.txt" \
  && echo "R392_B_QCFG_BOOT_OK (the unset-quant posture on the control)"
grep -q "ARC_SERVE_SKIN family=qwen4" "$D/bootB.txt" \
  || { echo "R392_B_SKIN: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED" "$D/bootB.txt" \
  || { echo "R392_B_LAUNCH: FAIL (no launch echo)"; GATE_FAIL=$((GATE_FAIL+1)); }

if boot_wait "cellB_spec_graph_lmcoff"; then
  echo "R392_B_BOOT_OK (cell B health-200 -- the r386 cell-A posture: the LMC-off control) $(date -u +%H:%M:%SZ)"
else
  echo "R392_B_BOOT: FAIL (cell B did not reach health -- the r386-posture control failed: a NON-LMC regression, read $D/bootB.txt) $(date -u +%H:%M:%SZ)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED"; then
  echo "R392_B_IDENTITY_OK"
else
  echo "R392_B_IDENTITY: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi
docker cp $CNAME:/root/serve_full.log "$D/serveB.log" >/dev/null 2>&1 || \
  docker exec $CNAME cat /root/serve_full.log > "$D/serveB.log" 2>/dev/null || true

# ---- cell B THE LMC-ABSENCE PROOFS (the knob-off identity -- the
# repaired KVTIB + the idx census lines) ----
REGNB=$(grep -c "Registering KV caches" "$D/serveB.log" 2>/dev/null || true)
REGNB=$(echo "${REGNB:-0}" | head -1)
echo "register_lines_cellB=$REGNB (must be 0 -- the knob-off proof)" | tee -a "$D/markers.txt"
[ "${REGNB:-1}" = "0" ] \
  && echo "R392_B_LMC_ABSENT_OK (ZERO Registering lines -- no connector under ARC_LMC=0)" \
  || { echo "R392_B_LMC_ABSENT: FAIL ($REGNB register lines on the LMC-off cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
HYBIB=$(grep -c "LMCache hybrid mode" "$D/serveB.log" 2>/dev/null || true)
HYBIB=$(echo "${HYBIB:-0}" | head -1)
[ "${HYBIB:-1}" = "0" ] \
  || { echo "R392_B_LMC_ABSENT: FAIL ($HYBIB hybrid-mode lines on the LMC-off cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
# THE REPAIRED KVTIB (the r388 instrument defect fixed: the test line
# now carries its closing bracket -- the r388 '[' exit-2 FALSE FAIL
# class closed; the substance was GREEN on the r388 banked bytes)
KVTIB=$(grep -c "LMCacheConnectorV1" "$D/serveB.log" 2>/dev/null || true)
KVTIB=$(echo "${KVTIB:-0}" | head -1)
[ "${KVTIB:-1}" = "0" ] \
  || { echo "R392_B_LMC_ABSENT: FAIL ($KVTIB LMCacheConnectorV1 lines on the LMC-off cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
# the idx census lines -- ABSENT on the control (the whole third-class
# surface lives inside the connector)
IDXWALKB=$(grep -c "LMCache compressed idx layers" "$D/serveB.log" 2>/dev/null || true)
IDXWALKB=$(echo "${IDXWALKB:-0}" | head -1)
[ "${IDXWALKB:-1}" = "0" ] \
  || { echo "R392_B_LMC_ABSENT: FAIL ($IDXWALKB idx-walk census lines on the LMC-off cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
IDXREGB=$(grep -c "QSA idx register" "$D/serveB.log" 2>/dev/null || true)
IDXREGB=$(echo "${IDXREGB:-0}" | head -1)
[ "${IDXREGB:-1}" = "0" ] \
  || { echo "R392_B_LMC_ABSENT: FAIL ($IDXREGB idx register census lines on the LMC-off cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
LOADEVB=$(grep -c "LMCache load event" "$D/serveB.log" 2>/dev/null || true)
LOADEVB=$(echo "${LOADEVB:-0}" | head -1)
[ "${LOADEVB:-1}" = "0" ] \
  || { echo "R392_B_LMC_ABSENT: FAIL ($LOADEVB load-event lines on the LMC-off cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
STOREWB=$(grep -c "LMC store worker ACTIVE" "$D/serveB.log" 2>/dev/null || true)
STOREWB=$(echo "${STOREWB:-0}" | head -1)
[ "${STOREWB:-1}" = "0" ] \
  && echo "R392_B_LMC_ABSENT_OK (no connector, no hybrid-mode, no idx census lines, no load events, no LMCacheConnectorV1, no store worker -- the knob-off identity proven with the REPAIRED KVTIB form)" \
  || { echo "R392_B_LMC_ABSENT: FAIL ($STOREWB store-worker lines on the LMC-off cell)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- cell B the r386 records reproduced (the graph-cell gate set) ----
W13BB=$(grep -c "W13b fused draft decode armed" "$D/serveB.log" 2>/dev/null || true)
W13BB=$(echo "${W13BB:-0}" | head -1)
echo "w13b_banner_lines_cellB=$W13BB (expect >= 2 -- the r386 record)" | tee -a "$D/markers.txt"
[ "${W13BB:-0}" -ge 2 ] \
  && echo "R392_B_W13B_OK (the armed banner x$W13BB -- the r386 record reproduced)" \
  || { echo "R392_B_W13B: FAIL ('$W13BB' < 2)"; GATE_FAIL=$((GATE_FAIL+1)); }
FBFB=$(grep -c "Fused multi-step draft decode is not supported" "$D/serveB.log" 2>/dev/null || true)
FBFB=$(echo "${FBFB:-0}" | head -1)
echo "fused_fallback_lines_cellB=$FBFB (must be 0 -- the r386 cell-A record)" | tee -a "$D/markers.txt"
if [ "${FBFB:-1}" = "0" ]; then
  echo "R392_B_FUSEDPATH_OK (ZERO fallback lines -- the r386 fused posture reproduced)"
else
  echo "R392_B_FUSEDPATH: FAIL ($FBFB fallback lines -- the control cell lost the fused path)"; GATE_FAIL=$((GATE_FAIL+1))
fi
SPECAPB=$(grep -c "Capturing model for speculator" "$D/serveB.log" 2>/dev/null || true)
SPECAPB=$(echo "${SPECAPB:-0}" | head -1)
echo "speculator_capture_lines_cellB=$SPECAPB (expect >= 2 -- the r386 record)" | tee -a "$D/markers.txt"
[ "${SPECAPB:-0}" -ge 2 ] \
  && echo "R392_B_SPECCAP_OK (the speculator capture x$SPECAPB)" \
  || { echo "R392_B_SPECCAP: FAIL ('$SPECAPB' < 2)"; GATE_FAIL=$((GATE_FAIL+1)); }
GPLB=$(grep -c "graph posture cudagraph_mode=FULL_DECODE_ONLY" "$D/serveB.log" 2>/dev/null || true)
GPLB=$(echo "${GPLB:-0}" | head -1)
[ "${GPLB:-0}" -ge 2 ] \
  && echo "R392_B_POSTURE_OK (the FULL posture line x$GPLB)" \
  || { echo "R392_B_POSTURE: FAIL ('$GPLB' < 2)"; GATE_FAIL=$((GATE_FAIL+1)); }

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
  && echo "R392_B_ARGS_SPEC_OK (4/4 -- the composed CLI JSON on the control)" \
  || { echo "R392_B_ARGS_SPEC: FAIL ($BARGS_N/4)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- cell B the champion axes (the r386 set) ----
KVEB=$(grep -c "kv_cache_dtype=fp8_e4m3" "$D/serveB.log" 2>/dev/null || true)
KVEB=$(echo "${KVEB:-0}" | head -1)
[ "${KVEB:-0}" -ge 1 ] || { echo "R392_B_KVD_ECHO: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
KVS=$(grep -c "Using fp8_e4m3 data type to store kv cache" "$D/serveB.log" 2>/dev/null || true)
[ "${KVS:-0}" -ge 1 ] || { echo "R392_B_KVD_STORE: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
QTB=$(grep -c "Quantized .* layers of types:" "$D/serveB.log" 2>/dev/null || true)
[ "${QTB:-0}" = "0" ] || { echo "R392_B_QUANTOFF: FAIL ($QTB)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${QTB:-0}" = "0" ] && echo "R392_B_QUANTOFF_OK (ZERO Quantized lines)"
MXB=$(grep -c "QSA main-KV cache:" "$D/serveB.log" 2>/dev/null || true)
[ "${MXB:-0}" = "0" ] || { echo "R392_B_MXOFF: FAIL ($MXB)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${MXB:-0}" = "0" ] && echo "R392_B_MXOFF_OK (ZERO main-KV records)"
MSBB=$(grep -c "Setting attention block size to 1152 tokens" "$D/serveB.log" 2>/dev/null || true)
[ "${MSBB:-0}" -ge 2 ] || { echo "R392_B_MAMBA: FAIL (1152 lines='$MSBB')"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${MSBB:-0}" -ge 2 ] && echo "R392_B_MAMBA_OK (the spec geometry 1152 reproduced)"
TLGB=$(grep -c "cache_pages=3932160" "$D/serveB.log" 2>/dev/null || true)
[ "${TLGB:-0}" -ge 1 ] || { echo "R392_B_LAYERLOG: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
IDXB=$(grep -c "QSA indexer cache: raw_key=bfloat16 compressed=float8_e4m3fn source=fp8" "$D/serveB.log" 2>/dev/null || true)
[ "${IDXB:-0}" -ge 1 ] || { echo "R392_B_IDXD: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }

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
  echo "R392_B_ENV_OK ($PIDSB processes censused: ZERO LMCACHE_* lines -- the knob-off proof at the process level + the idx env present)"
else
  echo "R392_B_ENV: FAIL (pids='$PIDSB' lmc='$LMCENVB' idx='$IDXENVB')"; GATE_FAIL=$((GATE_FAIL+1))
fi

echo "== cell B KV pool arithmetic (bank) =="
kv_pool_capture "$D/serveB.log" "$D/kv_pool_cellB.txt"
TOKB=$(kv_tokens "$D/serveB.log")
echo "kv_tokens_cellB=${TOKB:-absent} (the r386/r388 LMC-off record 323,205 -- the A/B delta IS the LMC memory cost)" | tee -a "$D/markers.txt"
if [ -n "${TOKB:-}" ] && [ "$TOKB" -ge 250000 ]; then
  echo "R392_B_POOL_OK (cell B: $TOKB tokens >= the 250,000 floor; the r386 record 323,205)"
elif [ -n "${TOKB:-}" ]; then
  echo "R392_B_POOL: FAIL (cell B: $TOKB < 250,000 -- the control drifted from the r386 record)"; GATE_FAIL=$((GATE_FAIL+1))
else
  echo "R392_B_POOL: FAIL (no XPU KV cache size line)"; GATE_FAIL=$((GATE_FAIL+1))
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
echo "R392_B_$ACCPARSE_B" | tee -a "$D/markers.txt"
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
  echo "R392_B_ACCEPT_OK (the control-cell acceptance IN the band: lines=$ACLN_B accepted=$ACAC_B rates_n=$ACRN_B mean=$ACMEAN_B pos1=$ACPOS1_B)"
else
  echo "R392_B_ACCEPT: FAIL (lines='${ACLN_B:-absent}' accepted='${ACAC_B:-absent}' rates_n='${ACRN_B:-absent}' mean='${ACMEAN_B:-absent}' pos1='${ACPOS1_B:-absent}')"; GATE_FAIL=$((GATE_FAIL+1))
fi
docker exec $CNAME grep -n "Avg generation throughput" /root/serve_full.log > "$D/throughput_cellB.txt" 2>/dev/null || true
docker stats --no-stream $CNAME > "$D/ctr_stats_cellB.txt" 2>/dev/null || true

# ---- THE A/B RECORD (the pool delta + the churn record + identity
# never a gate -- the cross-cell pair is the LMC-neutrality record) ----
if [ -s "$D/probe_cellB.out" ] && [ -s "$D/probe_cellA.out" ]; then
  {
    echo "== LMC RE-LEG A/B (cell A: +ARC_LMC=1 on the REPAIRED kit vs cell B: the r386 cell-A posture verbatim), 3 prompts =="
    diff <(grep "^PROMPT_FULL" "$D/probe_cellA.out") <(grep "^PROMPT_FULL" "$D/probe_cellB.out") \
      && echo "COMPARE: BYTE-IDENTICAL generations on all 3 prompts across LMC-on and LMC-off -- LMC CHANGES NOTHING (the strongest neutrality signal, deterministic per the r384 law)" \
      || echo "COMPARE: DIVERGED (the LMC-on vs LMC-off divergence record; identity is never a gate; the P7.8 faces measure quality)"
    echo "kv_tokens cellA(LMC)=${TOKA:-absent} cellB(LMC-off)=${TOKB:-absent}"
    if [ -n "${TOKA:-}" ] && [ -n "${TOKB:-}" ]; then
      echo "ab_pool_delta=$((TOKA - TOKB)) tokens (cell A minus cell B -- THE LMC MEMORY COST: the r388 record -6,317)"
    fi
    echo "acceptance cellA: $ACCPARSE_A"
    echo "acceptance cellB: $ACCPARSE_B"
    echo "register census: cellA=Hybrid register_kv_caches: 10 attn tensors x$CENSUS + LMCache compressed idx layers: 10 x$IDXC + QSA idx register: 10 tensors x$IDXREG / cellB register lines=$REGNB"
    echo "churn cell: cum=${CHURN_CUM:-NA} tokens (target $CHURN_TARGET) store_lines=$STORES1 load_events_pre_pass2=${LOADS0:-NA} load_events_post_pass2=${LOADS2:-NA}"
    P1W=$(grep -m1 "^PROMPT_FULL" "$D/probe_cellA.out" 2>/dev/null || true)
    P2W=$(grep -m1 "^WARM_FULL" "$D/probe_warm.out" 2>/dev/null || true)
    if [ -n "$P1W" ] && [ "$P1W" = "PROMPT_FULL${P2W#WARM_FULL}" ]; then
      echo "warm-rehit: BYTE-IDENTICAL (the native cache-hit path left the cold generation unchanged -- the N2/N4-class integrity law)"
    else
      echo "warm-rehit: see leg.log + $D/probe_warm.out + $D/lmc_hit_lines.txt (the as-run gate record)"
    fi
    P1C_R=$(grep -m1 "^CHURN1_FULL" "$D/churn_pass1.out" 2>/dev/null || true)
    P2C_R=$(grep -m1 "^CHURN2_FULL" "$D/churn_pass2.out" 2>/dev/null || true)
    if [ -n "$P1C_R" ] && [ "$P1C_R" = "CHURN1_FULL${P2C_R#CHURN2_FULL}" ]; then
      echo "churn-pass2: BYTE-IDENTICAL (the LMC-served pass-2 generation == the native-path pass-1 record -- the churn cell's correctness proof)"
    else
      echo "churn-pass2: see $D/churn_pass1.out + $D/churn_pass2.out + $D/load_event_lines.txt (the as-run churn-cell gate record)"
    fi
  } > "$D/ab_compare.txt" 2>&1
  cat "$D/ab_compare.txt"
fi
[ -n "${TOKA:-}" ] && [ -n "${TOKB:-}" ] \
  && echo "ab_pool_delta=$((TOKA - TOKB)) tokens (A=$TOKA LMC vs B=$TOKB LMC-off; the LMC memory cost record) -- the r388 record -6,317" | tee -a "$D/markers.txt"

docker rm -f $CNAME >/dev/null 2>&1
free -g > "$D/ram_after.txt" 2>/dev/null || true

TBA=$(grep -c "Traceback (most recent call last)" "$D/serveA_final.log" 2>/dev/null || true)
TBA=$(echo "${TBA:-0}" | head -1)
[ "$TBA" = "0" ] || { echo "R392_A_TRACEBACK: FAIL ($TBA in cell A serve log -- the LMC register window is the re-leg's surface)"; GATE_FAIL=$((GATE_FAIL+1)); }
TBB=$(grep -c "Traceback (most recent call last)" "$D/serveB.log" 2>/dev/null || true)
TBB=$(echo "${TBB:-0}" | head -1)
[ "$TBB" = "0" ] || { echo "R392_B_TRACEBACK: FAIL ($TBB in cell B serveB.log)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- the RAM-budget gate ----
dmesg 2>/dev/null | awk -v t0="$KM" \
  '{ s = $1; gsub(/[][]/, "", s); if ((s + 0) >= (t0 + 0)) print }' \
  | grep -iE "out of memory|oom-kill|oom_reaper|killed process" \
  > "$D/oom_scan.txt" || true
OOMN=$(wc -l < "$D/oom_scan.txt")
echo "oom_lines=$OOMN" >> "$D/markers.txt" 2>/dev/null || true
echo "RAM: oom_lines=$OOMN"
if [ "$OOMN" = "0" ]; then
  echo "R392_RAM_OK (zero oom/kill lines at/after the leg mark)"
else
  echo "R392_RAM: FAIL ($OOMN oom/kill lines)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- kernel health ----
if khealth "$D" "$KM" "lmc_releg_ab"; then
  echo "R392_KHEALTH_OK"
else
  echo "R392_KHEALTH: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- verdict (the EXIT trap restores W14 -- r262 blocks until healthy) ----
if [ "$GATE_FAIL" = "0" ]; then
  echo "R392_LMC_VERDICT GREEN GATE_FAIL=0 CELL_A=lmc_tokens_${TOKA:-NA}_mean_${ACMEAN_A:-NA}_pos1_${ACPOS1_A:-NA} CELL_B=lmcoff_tokens_${TOKB:-NA}_mean_${ACMEAN_B:-NA}_pos1_${ACPOS1_B:-NA} CHURN=cum_${CHURN_CUM:-NA}_loads_${LOADS2:-NA}_pre_${LOADS0:-NA}$( [ -n "${TOKA:-}" ] && [ -n "${TOKB:-}" ] && echo _lmc_cost_delta_$((TOKA - TOKB)) ) $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R392_NEXT: the GREEN close-out (pull, bank, VERDICT + SHA256SUMS + born-redaction [the serve logs carry the mq_connect_ip class] + the docs re-tells with the span law + the freeze chain + instruments + the banking PR) -- THE RE-LEG'S DELIVERABLES: the r389 walk + the r390 third cache class proven live (the walk census, the idx register, the dedicated engine, the dense fallback GONE, P628 quiet), THE LOAD PATH FINALLY MEASURED (the churn cell: the store fired, the load FIRED -- the first actual LMC retrieval on any lane, idx == attn, the LMC-served generation byte-identical), the pool cost re-recorded -- then the multimodal + compile-lane rungs, then P7.8 the faces battery, P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase)"
else
  echo "R392_LMC_VERDICT RED GATE_FAIL=$GATE_FAIL CELL_A=lmc_tokens_${TOKA:-NA}_loads_${LOADS2:-NA} CELL_B=lmcoff_tokens_${TOKB:-NA} $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R392_NEXT: read $D/serve.log + $D/serveA_final.log + $D/serveB.log + $D/bootA.txt + $D/bootB.txt + $D/lmc_window_cellA.txt + $D/load_event_lines.txt + $D/churn_cum.txt + $D/markers.txt, fix boot-loud, re-leg (the honest record; the capture points name the class)"
fi
