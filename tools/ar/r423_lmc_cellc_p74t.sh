#!/usr/bin/env bash
# r423_lmc_cellc_p74t.sh -- THE r423 CELL-C RE-LEG: THE r421 WRONG-SLOT-PLAN
# FIX AT THE LIVE SEAM
#
# DERIVED, NEVER HAND-EDITED (the r409b derivation law): the output of
# tools/ar/r423_make_runner.py over the BANKED r420 as-run
# (results/2026-12-12-p77-r420-lmc-cellc/as_run_tools/
# r420_lmc_cellc_p74s.sh, md5 78ed6fb4a845acd28bd44b1d9fad09f1) -- every
# edit is a count-asserted anchor replace or a full-line replace, the
# derivation diff ships beside it, and the generator's census pins every
# stale-id needle to zero before the file is written.
#
# THE LEG (r423): the qwen4 lane (qwen4-35b-a3b-fp8) at the cell-A
# posture (ARC_SPEC=3 kv=fp8_e4m3 idx=fp8), cell C = the LMCache churn
# cell, on the image vllm-arc:v0.30.0-b70-p74t -- the r422 build: the
# p74s image + the 3-FILE overlay of the r421 content (the adapter + the
# NEW wheel hook patches/sched_kv_config_handoff.py + platform.py's
# _WHEEL_HOOKS entry), fork sha fad813da (the r421 landing). The r420
# vehicle is BYTE-IDENTICAL: the committed r418 detector overlay (the
# capture block: the SEAT-FIXED instance-attribute wrap + the
# REGISTERED-VIEW readback), the r416 control, and the offline CPU proof
# preflight.
#
# THE CONVICTION THIS LEG CLOSES (r421, the offline scheduler replay):
# upstream v0.30.0's generate_scheduler_kv_cache_config deep-copies the
# worker KVCacheConfig and flattens every UniformTypeKVCacheSpecs wrapper
# group to its FIRST per-layer spec; on qwen4 the group-5 wrapper over the
# 22 attention specs (the 11 compressed idx members first) became a bare
# idx spec, so the SCHEDULER-role walk of the installed adapter
# classified idx layers with NO full-attention group: _fa_group_idx left
# at its initializer 0 (a MAMBA tracker table), and the slot formula read
# the WRONG TABLE -- per rank 174 of 368 attention events on the
# request's mamba group-0 rows and 194 on the null block 0, NOT ONE on a
# block the request holds in its real full-attention group. The r420 leg
# had proven the SEAM byte-true (712/714 stores + 22/22 loads on the
# registered view) OVER that wrong plan.
#
# THE FIX'S GATES (each a gate line + a FAIL line, each FAIL counted):
#   R423_C_R421HOOK   the wheel hook armed (the platform OK line for
#                     patches/sched_kv_config_handoff) + the wrap printed
#   R423_C_R421WALK   the scheduler-role walk line in its handoff form
#                     (walk source=handoff, fa_gidx=5, fa_gidxs=[5],
#                     idx_layers=11) exactly once, on an (EngineCore
#                     pid=N) line, with the sibling hybrid/idx lines in
#                     their fixed shapes (11 attention layers, 11 idx
#                     layers, x3: two workers + the EngineCore)
#   R423_C_R421QUIET  six absences: the r421 fail-loud ValueError text,
#                     the scheduler-config fallback form of the walk
#                     line, the pre-fix hybrid prefix (fa_gidx=0 + an
#                     empty fa_gidxs list), the idx-22 shape, every
#                     wheel-hook FAILED line, the hook attach-failure
#                     text -- all under fail-closed defaults
#   the LABEL terms   zero null-block labels in the FM2/FM3 lines (the
#                     r420 bank held 368 zero-only stores + 20 zero-only
#                     loads) -- the VISIBLE half of the defect
# THE MAMBA-ROW HALF of the defect is INVISIBLE at the label level (real
# block ids): the walk gate + the outcome gates decide it.
#
# THE FM ORACLE + THE CORRECTED CENSUS LAW (the r420 lesson): one term,
# one meaning. fm2 lines (TOT) == the full route + readback form (SEAM)
# == the non-vacuous lines (NZN); the post-read census is EXHAUSTIVE
# (clean + concurrent_writer == TOT: a frozen=11/11 store with a
# non-empty fails list is the offline-proven N3b concurrent-writer class
# -- BANKED, never gated); green needs >= 1 fully clean store. The r420
# runner's clean grep embedded the per-line nz=1 (a POPULATION term) and
# printed 344/714 while the bytes held 712/714.
#
# THE OUTCOME GATES (the decision points, cross-read against the plan
# verdict in the r423_hypotheses ledger line): the score-level identity
# contract (the CHURNSCORE gate) + the MTP acceptance discriminator
# (R423_C_MTPACC). A RED outcome verdict over a FIXED plan is the honest
# result -- the next hunt's input.
#
# THE KNOWN LIMIT, GATED FORWARD: the hook attaches on EVERY model
# (_WHEEL_HOOKS is unconditional); the dense qwen3.8 + gemma walk lines
# are gated by the FOLLOWING leg (r424) on this same image, never assumed.
#
# THE OFFLINE PROOF PREFLIGHT gates the vehicle BEFORE any boot: the proof
# file is the r420 bytes (tools/ar/r420_probeproof_p74s.py --
# image-agnostic: its installed-byte gate pins ONLY the detector +
# transfer shadow pair, byte-identical on p74t) and prints ITS OWN
# R420_PROBEPROOF_OK marker, which this runner greps by that name.
#
# THE PIN SET (every value derived by the generator through THREE readers
# -- the r422 bank's installed-kit md5 file, the tree working files, the
# r422 build log -- the r397 law; a drift refuses the derivation):
#   image     vllm-arc:v0.30.0-b70-p74t    (CNAME arc-p74t)
#   fork sha  p74t_fork_sha=fad813dae7e9aa82b0123c46dc614f4a6b6a99f3
#             (the r422 build; parents p74s 0646e706 / p74r 166e69b8 /
#             p74q 5b724a4f / p74p c95a9744)
#   kit       adapter 49f4d10b + hook 83b4baa1 + platform 6dc9ad4b (the
#             r422 3-FILE overlay) + detector 56383217 + transfer shadow
#             6c4dd9f4 (the r418 pair, byte-identical to the p74s bytes)
#             + the HMA connector 8348b5bb (unchanged)
#   serve     SERVE_MD5 c02fa7a2 (the backup 3039353f)
#   vehicles  under $R/r423/: r420_probe_det.py e249f56e + the r416
#             control eb7a5415 + the proof c79136a8 (all byte-identical
#             to the tracked files)
#
# THE RECIPE (the rig; the launch in its OWN ssh call -- the ssh-ship-race
# law; the ship tool tools/ar/r423_ship_cellc.sh prints the exact line):
#   ARC_RIG=<user>@<rig-host> tools/ar/r423_ship_cellc.sh
#   ssh <user>@<rig-host> 'nohup setsid bash /root/build/r423_lmc_cellc_p74t.sh > /root/build/p77_r423_lmc_cellc/leg.log 2>&1 < /dev/null &' < /dev/null
#   poll /root/build/p77_r423_lmc_cellc/leg.log for R423_LMC_VERDICT; the
#   EXIT trap runs the W14 CLEAN restore (r262_w14_restore.sh) at close-out
set -uo pipefail
R=/root/build
IMG=vllm-arc:v0.30.0-b70-p74t
CNAME=arc-p74t
MODELM=/models/qwen4-35b-a3b-fp8
SERVED=qwen4-35b-a3b-fp8
PLE=/pleoffload_q4a3b
CACHE_GB=15
D=$R/p77_r423_lmc_cellc
GATE_FAIL=0
SERVE_MD5=c02fa7a2ea0b999eb6c74b3316e53ecc   # the rig's r386 build
                      # (the r372 repo form + the r383 rig-side delta +
                      # the default-identical IEXP_W13B passthrough) --
                      # VERIFIED IN PLACE, never re-shipped
SERVE_BAK_MD5=3039353f870d7912c489d1ee00357833  # the r383 backup
PASS_FORM='${IEXP_W13B:+export IEXP_W13B=${IEXP_W13B};}'
PIN=fad813dae7e9aa82b0123c46dc614f4a6b6a99f3      # p74t (the r422 build)
PARENT=0646e7066dceae57a1454660de5d1b714f6371eb   # p74s
GRAND=166e69b8f10557c14e3796fff67d6f8352dff0e8   # p74r
GREAT=5b724a4fdef693300955621df4530ac93311d148   # p74q
GGREAT=c95a9744eddb61184c7d3530bd8e1e24491ee8a5   # p74p
KIT_MD5=49f4d10b7920539151493044fbaab328         # the r421 kit adapter (the p74s CONVERGED set + the r421 scheduler-role worker-config handoff walk + the fail-loud gate) -- the r422 3-FILE overlay
HOOK_MD5=83b4baa183958a4e44618fa0e3c0a062        # the r421 wheel hook patches/sched_kv_config_handoff.py (the worker-config handoff on vllm.v1.engine.core) -- the 5th kit-md5 gate
PLAT_MD5=6dc9ad4bab035cc5955ba2454011070e        # platform.py carrying the _WHEEL_HOOKS r421 entry -- the 6th kit-md5 gate
DET_MD5=563832177444610436af5d15639ed46c         # the r418 kit detector (the registry publish: the certified page views keyed by data_ptr into lmcache_native._arc_pool_page_views; byte-identical to the p74s bytes)
XFER_MD5=6c4dd9f4372b895a8bfa7811b3ab9619        # the r418 transfer shadow (the ptrs-branch page-view consume, shape-guarded + the loud unregistered fallback; byte-identical to the p74s bytes)
HMA_MD5=8348b5bbf3d1ea1d318594d2e7740ccf          # the unchanged HMA connector
OVERLAY_DET=$R/r423/r420_probe_det.py  # the cell-C FM2/FM3
                        # probe overlay (the committed r418
                        # detector bytes + the appended SEAT-FIXED
                        # + REGISTERED-READBACK capture block;
                        # container-layer bind, the image bytes
                        # never touched)
OVERLAY_DET_MD5=e249f56e1db9ce48e5cafa6ac78c93c6
R416_DET=$R/r423/r416_probe_det.py   # the committed r416 control
                        # overlay (the N2 twin: the offline proof's
                        # inertness + RED controls -- the stride-
                        # blind readback stays inert beside the r420
                        # wrap)
R416_DET_MD5=eb7a54157215e5c90bc9b72cd5237bbe
PROOF=$R/r423/r420_probeproof_p74s.py  # the offline CPU proof (the
                        # r418 recipe: docker run --rm --network
                        # none, NO engine boot, NO GPU -- the proof
                        # of the probe vehicle on the image's own
                        # bytes BEFORE the live leg)
PROOF_MD5=c79136a8be650be7059fea1a45be73da
INT6_BYTES=15360344064
SCALES_BYTES=1280028672
CHURN_CORPUS_N=110     # unique churn prompts (~8k tokens each)
CHURN_TARGET=400000     # raised to pool*5/4 once the cell-A pool is read
MIXMIXW=600            # MIX1's word count -- a strict prefix of the probe's
                       # 1400 (the deterministic generator makes words(1,600)
                       # a prefix of words(1,1400))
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
    || { echo "R423_A_WARMREQ: FAIL (the warm re-send returned nothing -- read $CD/probe_warm.out)"; GATE_FAIL=$((GATE_FAIL+1)); return; }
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
    echo "R423_A_WARMREHIT_OK (the warm re-send BYTE-IDENTICAL to the cold Paris generation -- the native cache-hit path changes NOTHING; the N2/N4-class integrity law)"
  else
    echo "R423_A_WARMREHIT: FAIL (the warm re-send diverged from the cold Paris generation: cold='$P1' warm='$P2' -- the cache path CORRUPTED the outputs = RED; read $CD/probe_warm.out)"; GATE_FAIL=$((GATE_FAIL+1))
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

accept_traffic() {  # $1 = leg dir $2 = served model $3 = tag -- THE
  # ACCEPTANCE-BATTERY WIDENER (the r394c B_ACCEPT lesson: the
  # control cell read mean 2.27 / pos1 0.80 over drafted=45, a
  # small-sample marginal with byte-identical outputs; 24
  # deterministic UNIQUE prompts drive more decode windows before
  # the band read so the acceptance gates see a real sample. THE
  # FLOORS NEVER CHANGE -- this widens the sample only. Seeds
  # 3000+ are disjoint from the churn 1000+/5000+ corpora and each
  # prompt is ~90 tokens, far under the store floor: no store, no
  # churn pollution.)
  local CD=$1 mdl=$2 tag=$3 i=0
  mkdir -p "$CD/accept_traffic"
  python3 - "$CD/accept_traffic" <<'PYEOF'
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
for s in range(24):
    p = ("Briefing " + str(s) + ". " + words(3000 + s, 60)
         + " End of briefing. Summarize the briefing in one sentence.")
    with open(d + "/at_%02d.json" % s, "w", newline="\n") as f:
        json.dump({"prompt": p, "max_tokens": 48, "temperature": 0,
                   "logprobs": 1}, f)
PYEOF
  : > "$CD/accept_traffic_$tag.out"
  for i in $(seq 0 23); do
    curl -s -m 120 http://127.0.0.1:8000/v1/completions \
      -H 'Content-Type: application/json' --data-binary @"$CD/accept_traffic/at_$(printf '%02d' $i).json" \
      | python3 -c 'import json,math,sys
try:
    r=json.load(sys.stdin); c=r["choices"][0]; t=c.get("text") or ""
    lp=(c.get("logprobs") or {}); vals=[x for x in (lp.get("token_logprobs") or []) if x is not None]
    n=sum(1 for v in vals if isinstance(v,float) and math.isnan(v))
    print("AT_OK", len(t), "LP_NAN", n)
except Exception:
    print("AT_FAIL")' >> "$CD/accept_traffic_$tag.out" 2>&1
  done
  local ATN
  ATN=$(grep -c "AT_OK" "$CD/accept_traffic_$tag.out" 2>/dev/null || true)
  echo "accept_traffic_$tag: ${ATN:-0}/24 completions (the acceptance sample widener -- BANKED)" | tee -a "$D/markers.txt"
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
  # (r394b re-location: the llm-scaler-era '[lmcache_connector]
  #  _install OK' print is NOT on the current serve path -- the kit
  #  binds via the src-override finder BEFORE that legacy print
  #  fires; the binding record is the LMCINIT line below, never this
  #  retired form)
  docker exec $CNAME grep -n "LMCache initialized for role" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Registering KV caches" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Hybrid register_kv_caches" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "LMCache hybrid mode" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "forcing lmcache chunk_size" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Mamba dtype page override" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n -F "Mamba pool" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "arc r398: " /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "arc r400: " /root/serve_full.log >> "$O" 2>/dev/null || true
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
  # both far beyond the 1024-token MIN_RETRIEVE floor). ALSO writes
  # mix1_probe.json: the probe's FIRST $MIXMIXW generator words -- a
  # STRICT token prefix (words(1,600) is a prefix of words(1,1400):
  # the generator is deterministic per (seed, i)), the mixed-source
  # arm's shallow local layer.
  mkdir -p "$1"
  python3 - "$1" "$MIXMIXW" <<'PYEOF'
import json, sys
d = sys.argv[1]
mixw = int(sys.argv[2])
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
    json.dump({"prompt": probe, "max_tokens": 512, "temperature": 0,
               "logprobs": 1}, f)
# MIX1 -- the probe's first MIXMIXW words: a strict token prefix (the
# same preamble + words(1, MIXMIXW), a prefix of the same word list)
mix1 = ("The following is a technical inventory manifest. " + words(1, mixw))
with open(d + "/mix1_probe.json", "w", newline="\n") as f:
    json.dump({"prompt": mix1, "max_tokens": 64, "temperature": 0,
               "logprobs": 1}, f)
for s in range(110):
    p = ("Reference ledger " + str(s) + ". " + words(1000 + s, 1400)
         + " End of ledger. Reply with the single word: done.")
    with open(d + "/churn_%02d.json" % s, "w", newline="\n") as f:
        json.dump({"prompt": p, "max_tokens": 2, "temperature": 0}, f)
PYEOF
}

build_churn_corpus2() {  # $1 = dir -- the MIXED-ARM churn batch: fresh
  # seeds (5000+, disjoint from the 1000+ batch) so every prompt is
  # unique content -> real eviction pressure on the GPU LRU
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
for s in range(110):
    p = ("Reference digest " + str(s) + ". " + words(5000 + s, 1400)
         + " End of digest. Reply with the single word: done.")
    with open(d + "/churn2_%02d.json" % s, "w", newline="\n") as f:
        json.dump({"prompt": p, "max_tokens": 2, "temperature": 0}, f)
PYEOF
}

churn_probe_pass() {  # $1 = tag (CHURN1/CHURN2/MIX1/MIX2) $2 = out file
  # [$3 = the json payload, default the churn probe] -- the long probe
  # through the completions API; records the full text + usage + the
  # nan-logprob canary
  local J="${3:-$D/churn/churn_probe.json}"
  curl -s -m 600 http://127.0.0.1:8000/v1/completions \
    -H 'Content-Type: application/json' --data-binary @"$J" \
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

# ---- THE MTP WINDOW MARKS + THE DISCRIMINATOR (r420 NEW: the
# third r418 UNPROVEN inference -- the zero draft acceptance on
# the loaded pass [the r394i bank: p1 native 238-of-426 accepted
# vs p2 loaded 1-of-1,338] -- gets its deciding gate: logmark takes
# the serve log's line count, the marks inside churn_cell bound the
# pass-1 [native] + pass-2 [loaded] windows, spec_window extracts
# each window's SpecDecoding interval lines, and mtp_class sums
# accepted/drafted per window and discriminates RECOVERED [>= half
# the native rate] from DEGENERATE [< a tenth] from UNRESOLVED [a
# thin window -- never green over thin evidence]) ----
logmark() {  # the serve log's current line count (a window bound)
  docker exec $CNAME wc -l /root/serve_full.log 2>/dev/null | awk '{print $1}' | head -1
}
spec_window() {  # $1 from-line $2 to-line $3 out: the window's SpecDecoding lines
  docker exec $CNAME sed -n "${1},${2}p" /root/serve_full.log 2>/dev/null \
    | grep "SpecDecoding metrics" > "$D/$3" || true
}
mtp_class() {  # $1 $2 window files, $3 $4 window spans -> the discriminator line
  python3 -c '
import re, sys
def rd(p):
    acc = dr = 0
    try:
        with open(p, "r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                a = re.search(r"Accepted: (\d+) tokens", ln)
                d = re.search(r"Drafted: (\d+) tokens", ln)
                if a and d:
                    acc += int(a.group(1))
                    dr += int(d.group(1))
    except OSError:
        pass
    return acc, dr
a1, d1 = rd(sys.argv[1])
a2, d2 = rd(sys.argv[2])
r1 = (a1 / d1) if d1 else 0.0
r2 = (a2 / d2) if d2 else 0.0
ratio = (r2 / r1) if r1 else 0.0
if d1 >= 60 and d2 >= 60 and ratio >= 0.5:
    cls = "RECOVERED"
elif d1 >= 60 and d2 >= 60 and ratio < 0.1:
    cls = "DEGENERATE"
else:
    cls = "UNRESOLVED"
print("p1_acc={} p1_dr={} p1_rate={:.4f} p1_win={} | p2_acc={} p2_dr={} p2_rate={:.4f} p2_win={} | ratio={:.4f} | class={}".format(a1, d1, r1, sys.argv[3], a2, d2, r2, sys.argv[4], ratio, cls))' "$1" "$2" "$3" "$4"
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
  echo "R423_CHURN_BEGIN (target=$CHURN_TARGET tokens vs pool=${TOKC:-NA} -- the LRU eviction arithmetic; corpus=$CHURN_CORPUS_N prompts)"
  # PASS 1 -- the long probe through the NATIVE path (fresh: no cache
  # anywhere; the store events fire on completion)
  MTP_S1=$(logmark)
  echo "mtp_mark s1=$MTP_S1 (the pass-1 native window opens)" | tee -a "$D/markers.txt"
  churn_probe_pass CHURN1 "$D/churn_pass1.out"
  grep -q "^CHURN1_OK" "$D/churn_pass1.out" \
    || { echo "R423_A_CHURN1: FAIL (pass 1 returned nothing -- read $D/churn_pass1.out)"; GATE_FAIL=$((GATE_FAIL+1)); CHURN_CUM=$cum; return; }
  grep -qE "LP_NAN [1-9]" "$D/churn_pass1.out" \
    && { echo "R423_A_CHURN1_NAN: FAIL (nan logprobs on the native-path probe)"; GATE_FAIL=$((GATE_FAIL+1)); }
  sleep 20   # the lag-path store flush (off-thread) completes
  MTP_E1=$(logmark)
  echo "mtp_mark e1=$MTP_E1 (the pass-1 native window closes; the banked shape: rate ~0.5x)" | tee -a "$D/markers.txt" 
  STORES1=$(gcount "Stored .* out of total .* tokens")
  echo "churn_pass1_store_lines=$STORES1 (expect >= 1: the probe's prefix chunks stored to the CPU tier)" | tee -a "$D/markers.txt"
  [ "${STORES1:-0}" -ge 1 ] \
    && echo "R423_A_CHURNSTORE_OK (the STORE events fired x$STORES1 -- the lag-path capture + the mamba -> idx -> attn flush replay through the repaired walk)" \
    || { echo "R423_A_CHURNSTORE: FAIL (no store events for the probe -- the store set never captured; read the serve log store window)"; GATE_FAIL=$((GATE_FAIL+1)); }
  # CHURN -- unique prompts until cum >= CHURN_TARGET (the native GPU
  # prefix cache is LRU: once the churn exceeds the pool every cached
  # block from before the churn -- the probe's included -- evicts)
  : > "$D/churn_cum.txt"
  while [ $i -lt $CHURN_CORPUS_N ] && [ "$cum" -lt "$CHURN_TARGET" ]; do
    t0=$(date +%s)
    pt=$(curl -s -m 900 http://127.0.0.1:8000/v1/completions \
      -H 'Content-Type: application/json' --data-binary @"$D/churn/churn_$(printf '%02d' $i).json" \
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
  echo "churn_total_tokens=$cum (target $CHURN_TARGET; the GPU pool ${TOKC:-NA} -- the probe's blocks are LRU-evicted once cum exceeds the pool)" | tee -a "$D/markers.txt"
  # THE VACUITY CONTROL (the two-sided proof's negative side): ZERO
  # load events through the ENTIRE native phase -- the battery + the
  # warm-rehit + the whole churn (fresh or native-hit requests never
  # fire the instrument)
  LOADS0=$(gcount "LMCache load event: req=")
  echo "load_events_pre_pass2=$LOADS0 (must be 0 -- the instrument's vacuity control)" | tee -a "$D/markers.txt"
  [ "${LOADS0:-1}" = "0" ] \
    && echo "R423_A_LOADVACUITY_OK (ZERO load events through the whole native phase -- the instrument is not vacuous; it fires ONLY when the external path actually serves)" \
    || { echo "R423_A_LOADVACUITY: FAIL ($LOADS0 load events before pass 2 -- the instrument fired outside the LMC path; read the lines)"; GATE_FAIL=$((GATE_FAIL+1)); }
  # PASS 2 -- the SAME probe: the native blocks evicted -> local hit 0,
  # the LMC external lookup full -> THE LOAD FIRES
  MTP_S2=$(logmark)
  echo "mtp_mark s2=$MTP_S2 (the pass-2 loaded window opens)" | tee -a "$D/markers.txt"
  churn_probe_pass CHURN2 "$D/churn_pass2.out"
  grep -q "^CHURN2_OK" "$D/churn_pass2.out" \
    || { echo "R423_A_CHURN2: FAIL (pass 2 returned nothing -- read $D/churn_pass2.out)"; GATE_FAIL=$((GATE_FAIL+1)); CHURN_CUM=$cum; return; }
  grep -qE "LP_NAN [1-9]" "$D/churn_pass2.out" \
    && { echo "R423_A_CHURN2_NAN: FAIL (nan logprobs on the LMC-loaded probe -- the loaded rows corrupted the path)"; GATE_FAIL=$((GATE_FAIL+1)); }
  sleep 12   # the loaded pass's last 10s spec interval flushes
  MTP_E2=$(logmark)
  echo "mtp_mark e2=$MTP_E2 (the pass-2 loaded window closes; the discriminator reads it)" | tee -a "$D/markers.txt"
  spec_window "$(( ${MTP_S1:-0} + 1 ))" "${MTP_E1:-0}" "spec_win_p1.txt"
  spec_window "$(( ${MTP_S2:-0} + 1 ))" "${MTP_E2:-0}" "spec_win_p2.txt"
  docker exec $CNAME grep -n "LMCache load event: req=" /root/serve_full.log > "$D/load_event_lines.txt" 2>/dev/null || true
  cat "$D/load_event_lines.txt"
  LOADS2=$(wc -l < "$D/load_event_lines.txt")
  echo "load_events_after_pass2=$LOADS2 (expect >= 1 -- the retrieval must fire AND the workers survive it)" | tee -a "$D/markers.txt"
  [ "${LOADS2:-0}" -ge 1 ] \
    && echo "R423_A_CHURNLOAD_OK (THE LOAD FIRED x$LOADS2 -- the churn cell's non-vacuity proof: the probe served from the LMC store AND the workers SURVIVED the load -- the r394e death site passed, the seventh defect closed live; the r388b vacuity era CLOSED)" \
    || { echo "R423_A_CHURNLOAD: FAIL (the load never fired: cum=$cum vs pool=${TOKC:-NA} -- either the eviction fell short [honest: record + raise the churn target] or the external path broke; read $D/churn_cum.txt + the serve log)"; GATE_FAIL=$((GATE_FAIL+1)); }
  # the load-event equality law (the lockstep invariant's observable:
  # every fired line carries idx == attn -- the kit raises on mismatch,
  # so a fired mismatched line would be a contradiction)
  MISM=$(sed 's/.*attn=\([0-9][0-9]*\) idx=\([0-9][0-9]*\).*/\1 \2/' "$D/load_event_lines.txt" 2>/dev/null | awk '$1 != $2' | wc -l)
  [ "${MISM:-0}" = "0" ] \
    && echo "R423_A_LOADEQ_OK (every fired load event carries idx == attn -- the lockstep store/retrieve invariant held)" \
    || { echo "R423_A_LOADEQ: FAIL ($MISM mismatched load-event lines)"; GATE_FAIL=$((GATE_FAIL+1)); }
  # THE SCORE-LEVEL IDENTITY GATE, r394h-CALIBRATED (the r404 audit
  # law F.1 + the r409b greedy-divergence finding): the contract is
  # CLASS + ANSWER-IDENTITY, never the known-answer literal -- the
  # native pass-1 record on this probe class answered 1400 (r394f)
  # and 1001 (r409b: the coherent greedy-divergence class upstream
  # XPU CI tolerates by disabling completion comparison), so the
  # load-faithful proof is: BOTH records COHERENT by the CALIBRATED
  # script-class detector + answer(pass-2) == answer(pass-1's OWN
  # answer) + pass-2 did NOT run to the 512 cap (the salad
  # run-to-cap signature). THE CLASS DETECTOR is calibrated on the
  # four banked records (the replay-band law: bands from full
  # populations, ZERO overlap): coherent == (script transitions
  # < 8 AND distinct non-ascii script classes <= 2) -- the
  # coherent pair 0/1 transitions with <=1 distinct class, the
  # salad pair 31/32 transitions with 5 distinct classes. The
  # KNOWN ANSWER 1400 figures stay BANKED secondary evidence; the
  # BYTE comparison stays BANKED, never gated (the twice-confirmed
  # not-bit-exact law).
  P1C=$(grep -m1 "^CHURN1_FULL" "$D/churn_pass1.out" 2>/dev/null || true)
  P2C=$(grep -m1 "^CHURN2_FULL" "$D/churn_pass2.out" 2>/dev/null || true)
  if [ "$P1C" = "CHURN1_FULL${P2C#CHURN2_FULL}" ]; then
    echo "churn_identity: BYTE-IDENTICAL (the strongest signal -- banked, never gated)" | tee -a "$D/markers.txt"
  else
    echo "churn_identity: byte-diverged (BANKED never gated -- the twice-confirmed not-bit-exact law; native='$P1C' lmc='$P2C')" | tee -a "$D/markers.txt"
  fi
  CT1C=$(grep -m1 "^CHURN1_OK" "$D/churn_pass1.out" 2>/dev/null | grep -o "completion_tokens [0-9]*" | cut -d' ' -f2 || true)
  CT2C=$(grep -m1 "^CHURN2_OK" "$D/churn_pass2.out" 2>/dev/null | grep -o "completion_tokens [0-9]*" | cut -d' ' -f2 || true)
  echo "churn_completion_tokens: native=$CT1C lmc=$CT2C (BANKED -- lengths may differ natively; the 512-cap term is the contract's third leg)" | tee -a "$D/markers.txt"
  S1C=$(printf '%s\n' "$P1C" | grep -c "1400" || true)
  S2C=$(printf '%s\n' "$P2C" | grep -c "1400" || true)
  echo "churn_known_answer_1400: native=${S1C:-0} lmc=${S2C:-0} (BANKED secondary evidence, never gated -- the r409b greedy-divergence law: the load-faithful proof is answer-IDENTITY, not the literal)" | tee -a "$D/markers.txt"
  PYOUT=$(python3 -c 'import sys, unicodedata
def extract(line):
    i = line.find("FULL ")
    s = line[i + 5:] if i >= 0 else line
    q = chr(39)
    if s.startswith(q):
        s = s[1:]
    if s.endswith(q):
        s = s[:-1]
    return s
def sclass(ch):
    o = ord(ch)
    if o < 128:
        return "A"
    try:
        name = unicodedata.name(ch)
    except ValueError:
        return "O"
    if "LATIN" in name:
        return "L"
    for k in ("CJK", "HIRAGANA", "KATAKANA", "HANGUL", "YI", "TANGUT"):
        if k in name:
            return "C"
    for k, tag in (("ARABIC", "R"), ("CYRILLIC", "Y"),
                   ("GREEK", "G"), ("HEBREW", "H")):
        if k in name:
            return tag
    for k in ("THAI", "LAO", "DEVANAGARI"):
        if k in name:
            return "T"
    return "O"
def metrics(text):
    seq = []
    for ch in text:
        s = sclass(ch)
        if s != "A":
            seq.append(s)
    trans = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
    return len(seq), len(set(seq)), trans
def answer(text):
    best = None
    cur = ""
    for ch in text:
        if "0" <= ch <= "9":
            cur = cur + ch
        else:
            if cur:
                best = cur
            cur = ""
    if cur:
        best = cur
    return best
p1 = extract(sys.argv[1] if len(sys.argv) > 1 else "")
p2 = extract(sys.argv[2] if len(sys.argv) > 2 else "")
n1, d1, t1 = metrics(p1)
n2, d2, t2 = metrics(p2)
c1 = t1 < 8 and d1 <= 2
c2 = t2 < 8 and d2 <= 2
a1 = answer(p1)
a2 = answer(p2)
ct2 = sys.argv[3] if len(sys.argv) > 3 else ""
tag = sys.argv[4] if len(sys.argv) > 4 else "churn_class"
ok = (c1 and c2 and a1 is not None and a1 == a2
      and ct2 != "" and ct2 != "512")
def fmt(tag, n, d, t, c, a):
    return (tag + " nonascii=" + str(n) + " distinct=" + str(d)
            + " trans=" + str(t)
            + " class=" + ("coherent" if c else "SALAD")
            + " answer=" + str(a))
print(tag + ": "
      + fmt("p1", n1, d1, t1, c1, a1) + " | "
      + fmt("p2", n2, d2, t2, c2, a2)
      + " | p2_ct=" + ct2
      + " | contract=" + ("HELD" if ok else "BROKEN"))
sys.exit(0 if ok else 1)' "$P1C" "$P2C" "$CT2C" 2>&1 || true)
  printf '%s\n' "$PYOUT" | tee -a "$D/markers.txt" >/dev/null
  case "$PYOUT" in
    *"contract=HELD"*)
      echo "R423_A_CHURNSCORE_OK (the CALIBRATED identity contract held: both records coherent by the script-class bands + answer-identity + no salad run-to-cap -- the loaded attn+idx+mamba rows preserved the ANSWER through the external path; the calibration line banked in markers.txt; the KNOWN ANSWER figures banked as secondary evidence)"
      ;;
    *)
      echo "R423_A_CHURNSCORE: FAIL (the calibrated contract broke: read the churn_class line in markers.txt -- a SALAD class on p2 [or p1: the base itself, cross-read cell B per the 2026-12-10 compare-test law] or an answer split or the 512 cap = the eighth defect's residue or a NEW class = RED)"; GATE_FAIL=$((GATE_FAIL+1))
      ;;
  esac
  # the eviction/hit-rate + store evidence (bank)
  docker exec $CNAME grep -n "Prefix cache hit rate" /root/serve_full.log | tail -8 > "$D/churn_hitrate.txt" 2>/dev/null || true
  cat "$D/churn_hitrate.txt"
  docker exec $CNAME grep -n "Stored .* out of total .* tokens" /root/serve_full.log | tail -12 > "$D/churn_store_lines.txt" 2>/dev/null || true
  docker exec $CNAME grep -n "SpecDecoding metrics:" /root/serve_full.log | tail -4 > "$D/spec_metrics_churn.txt" 2>/dev/null || true
  sha256sum "$D/churn/churn_probe.json" > "$D/churn_probe.sha256" 2>/dev/null || true
  CHURN_CUM=$cum
}

churn_cell_mixed() {  # THE MIXED-SOURCE ARM (NEW r394): the upstream-
  # #4247 corruption class probed on the fork kit -- a nonzero LOCAL
  # native prefix extended by a deeper EXTERNAL tail in ONE request
  # (upstream's matrix: 0-local/46k-ext stable, 36864-local/9216-ext
  # CORRUPTED on GDN hybrids; MTP multi-step retrieve the sharpest
  # probe and this lane IS MTP-enabled). RIDES the kit's own token_mask
  # mechanism (vllm_cached // chunk * chunk masked False -> the
  # retrieve over [0, joint) lands ONLY the unmasked tail) -- never
  # exercised on the fork: every prior external was from=0.
  # PRECONDITION: the churn cell's pass-1 record exists (the native
  # baseline for the byte-identity); the probe's CPU-store chunks are
  # LRU-fresh (pass 2's full-prefix lookup pinned + touched them -- the
  # v0.5.6 update_on_hit -> move_to_end chain) so they survive the
  # mix-churn's own CPU pressure.
  local cum=0
  local pt=0
  local i=0
  local t0=0
  local MIXBASE=0
  local MIXTOT=0
  local MIX1_LOADS=0
  local MIX2_LOADS=0
  local PASS2_ATTN=0
  local MIX1_ATTN=0
  local MIX2_ATTN=0
  local MIX1C=""
  local MIX2C=""
  local P1C_MX=""
  if ! grep -q "^CHURN1_OK" "$D/churn_pass1.out" 2>/dev/null; then
    echo "R423_MIXARM_SKIPPED (no pass-1 native record -- the churn cell already recorded its failure; the mixed arm has no baseline)" | tee -a "$D/markers.txt"
    return
  fi
  build_churn_corpus2 "$D/churn2"
  docker exec $CNAME grep -n "LMCache load event: req=" /root/serve_full.log > "$D/load_event_all.txt" 2>/dev/null || true
  MIXBASE=$(wc -l < "$D/load_event_all.txt" 2>/dev/null || echo 0)
  echo "R423_MIX_BEGIN (mix_base_loads=$MIXBASE target=$CHURN_TARGET tokens -- evicts the probe's pass-2-loaded GPU blocks; corpus2=110 fresh-seed prompts; the probe's CPU chunks LRU-fresh from pass 2's pinned lookup)" | tee -a "$D/markers.txt"
  # MIX-CHURN -- fresh-seed prompts until cum >= CHURN_TARGET (the GPU
  # LRU evicts the probe's pass-2 blocks -- the newest -- LAST)
  : > "$D/mix_churn_cum.txt"
  while [ $i -lt $CHURN_CORPUS_N ] && [ "$cum" -lt "$CHURN_TARGET" ]; do
    t0=$(date +%s)
    pt=$(curl -s -m 900 http://127.0.0.1:8000/v1/completions \
      -H 'Content-Type: application/json' --data-binary @"$D/churn2/churn2_$(printf '%02d' $i).json" \
      | python3 -c '
import json, sys
try:
    r = json.load(sys.stdin)
    print((r.get("usage") or {}).get("prompt_tokens") or 0)
except Exception:
    print(0)' 2>&1 | tail -1)
    case "$pt" in ''|*[!0-9]*) pt=0;; esac
    cum=$((cum + pt))
    echo "MIXCHURN i=$i prompt_tokens=$pt cum=$cum dt=$(( $(date +%s) - t0 ))s" >> "$D/mix_churn_cum.txt"
    i=$((i+1))
  done
  tail -4 "$D/mix_churn_cum.txt"
  echo "mix_churn_total_tokens=$cum (target $CHURN_TARGET -- everything GPU-resident from pass 2 evicted)" | tee -a "$D/markers.txt"
  # MIX1 -- the probe's STRICT PREFIX: local 0 (all evicted), external
  # = the chunk-aligned prefix -> THE LOAD FIRES + MIX1's blocks become
  # GPU-resident = the shallow local layer. MIX1's own completion is a
  # RECORD (the truncation carries no question -- never compared).
  churn_probe_pass MIX1 "$D/mix1_pass.out" "$D/churn/mix1_probe.json"
  grep -q "^MIX1_OK" "$D/mix1_pass.out" \
    || { echo "R423_A_MIX1: FAIL (the strict-prefix probe returned nothing -- read $D/mix1_pass.out)"; GATE_FAIL=$((GATE_FAIL+1)); return; }
  grep -qE "LP_NAN [1-9]" "$D/mix1_pass.out" \
    && { echo "R423_A_MIX1_NAN: FAIL (nan logprobs on the prefix probe)"; GATE_FAIL=$((GATE_FAIL+1)); }
  docker exec $CNAME grep -n "LMCache load event: req=" /root/serve_full.log > "$D/load_event_all.txt" 2>/dev/null || true
  MIXTOT=$(wc -l < "$D/load_event_all.txt" 2>/dev/null || echo 0)
  MIX1_LOADS=$(( MIXTOT - MIXBASE ))
  echo "mix1_load_events=$MIX1_LOADS (expect >= 1: the prefix's external load -- the shallow layer)" | tee -a "$D/markers.txt"
  [ "${MIX1_LOADS:-0}" -ge 1 ] \
    && echo "R423_A_MIX1LOAD_OK (MIX1's external load fired x$MIX1_LOADS -- the strict prefix served from the LMC store)" \
    || { echo "R423_A_MIX1LOAD: FAIL (0 loads for MIX1 -- the probe's CPU chunks evicted under the mix-churn [the CPU-LRU class: the refresh derivation broke] OR the local layer swallowed the prefix [the N-class blocks not evicted]); read $D/mix_churn_cum.txt + $D/load_event_all.txt"; GATE_FAIL=$((GATE_FAIL+1)); return; }
  # MIX2 -- the FULL probe: local = MIX1's block-aligned resident span,
  # external = the DEEPER TAIL -> THE MASKED MIXED ASSEMBLY
  churn_probe_pass MIX2 "$D/mix2_pass.out" "$D/churn/churn_probe.json"
  grep -q "^MIX2_OK" "$D/mix2_pass.out" \
    || { echo "R423_A_MIX2: FAIL (the full probe returned nothing -- read $D/mix2_pass.out)"; GATE_FAIL=$((GATE_FAIL+1)); return; }
  grep -qE "LP_NAN [1-9]" "$D/mix2_pass.out" \
    && { echo "R423_A_MIX2_NAN: FAIL (nan logprobs on the mixed-assembly probe -- the loaded tail corrupted the path)"; GATE_FAIL=$((GATE_FAIL+1)); }
  docker exec $CNAME grep -n "LMCache load event: req=" /root/serve_full.log > "$D/load_event_all.txt" 2>/dev/null || true
  MIXTOT=$(wc -l < "$D/load_event_all.txt" 2>/dev/null || echo 0)
  MIX2_LOADS=$(( MIXTOT - MIXBASE - MIX1_LOADS ))
  echo "mix2_load_events=$MIX2_LOADS (expect >= 1: the DEEPER TAIL from the LMC store -- the mixed assembly)" | tee -a "$D/markers.txt"
  [ "${MIX2_LOADS:-0}" -ge 1 ] \
    && echo "R423_A_MIX2LOAD_OK (MIX2's tail load fired x$MIX2_LOADS -- LOCAL + EXTERNAL in one request, the #4247 class probed)" \
    || { echo "R423_A_MIX2LOAD: FAIL (0 tail loads for MIX2 -- the local layer swallowed the whole external span [joint == local: the mask-depth boundary] OR the store lookup missed; read $D/load_event_all.txt + $D/mix2_pass.out)"; GATE_FAIL=$((GATE_FAIL+1)); return; }
  # THE ARITHMETIC TRIPLE (the mask-depth law): PASS2_ATTN (the full-
  # external span, local 0) - MIX2_ATTN (the tail-only span, local =
  # MIX1's resident blocks) ~= MIX1's chunk-aligned external span
  # (MIX1_ATTN). Tolerance one chunk (1152) for the mamba boundary
  # clamp's chunk drift.
  local MIX1_END=0
  MIX1_END=$(( MIXBASE + MIX1_LOADS ))
  PASS2_ATTN=$(sed -n "${MIXBASE}p" "$D/load_event_all.txt" 2>/dev/null | sed 's/.*attn=\([0-9][0-9]*\).*/\1/')
  MIX1_ATTN=$(sed -n "$((MIXBASE+1)),${MIX1_END}p" "$D/load_event_all.txt" 2>/dev/null | sed 's/.*attn=\([0-9][0-9]*\).*/\1/' | tail -1)
  MIX2_ATTN=$(sed -n "$((MIX1_END+1)),${MIXTOT}p" "$D/load_event_all.txt" 2>/dev/null | sed 's/.*attn=\([0-9][0-9]*\).*/\1/' | tail -1)
  case "$PASS2_ATTN" in ''|*[!0-9]*) PASS2_ATTN=0;; esac
  case "$MIX1_ATTN" in ''|*[!0-9]*) MIX1_ATTN=0;; esac
  case "$MIX2_ATTN" in ''|*[!0-9]*) MIX2_ATTN=0;; esac
  echo "mix_arithmetic: pass2_attn=$PASS2_ATTN mix2_attn=$MIX2_ATTN mix1_attn=$MIX1_ATTN (mask_depth=$(( PASS2_ATTN - MIX2_ATTN )) vs mix1_attn=$MIX1_ATTN, tolerance 1152)" | tee -a "$D/markers.txt"
  python3 -c 'import sys
a, b, c = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
sys.exit(0 if abs((a - b) - c) <= 1152 and a > b > 0 else 1)' \
    "$PASS2_ATTN" "$MIX2_ATTN" "$MIX1_ATTN" \
    && echo "R423_A_MIXARITH_OK (the mask-depth law held: pass2_attn=$PASS2_ATTN - mix2_attn=$MIX2_ATTN = $(( PASS2_ATTN - MIX2_ATTN )) ~= mix1_attn=$MIX1_ATTN -- the local layer masked EXACTLY the shallow span, the external landed the deeper tail: THE MIXED ASSEMBLY PROVEN BY TELEMETRY)" \
    || { echo "R423_A_MIXARITH: FAIL (pass2=$PASS2_ATTN mix2=$MIX2_ATTN mix1=$MIX1_ATTN -- the spans do not decompose; read $D/load_event_all.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }
  # THE EXTRAS=0 CENSUS on every fired line so far (the qwen4 single-
  # attn-group record -- gated here because a NONZERO extras on qwen4
  # would mean the group census changed = a defect, and extras>0 with
  # attn==idx would still pass the equality law -- this is the only
  # place the extras field is censused)
  MIXEXTRA=$(sed -n "1,${MIXTOT}p" "$D/load_event_all.txt" 2>/dev/null | grep -vc "extras=0 " || true)
  [ "${MIXEXTRA:-0}" = "0" ] \
    && echo "R423_A_MIXEXTRAS_OK (every fired load event carries extras=0 -- the qwen4 single-attn-group record held through the mixed path)" \
    || { echo "R423_A_MIXEXTRAS: FAIL ($MIXEXTRA fired lines without extras=0 -- qwen4 must carry NO extras engines; the group census changed = read the boot census)"; GATE_FAIL=$((GATE_FAIL+1)); }
  # THE MIXED-SOURCE SALAD DISCRIMINATOR, r394h-CALIBRATED (the
  # same contract as the churn cell -- the r409b greedy-divergence
  # law applies to MIX2 identically: it is the SAME probe file, and
  # a coherent native answer of 1001 [the r409b record class]
  # would false-red a literal-1400 gate while a load-faithful
  # mixed assembly answers p1's OWN answer; the nan canary stays
  # gated at the pass, the #4247 corruption class caught by the
  # CLASS bands + the answer split + the run-to-cap signature,
  # never byte equality)
  P1C_MX=$(grep -m1 "^CHURN1_FULL" "$D/churn_pass1.out" 2>/dev/null || true)
  MIX2C=$(grep -m1 "^MIX2_FULL" "$D/mix2_pass.out" 2>/dev/null || true)
  if [ "$P1C_MX" = "CHURN1_FULL${MIX2C#MIX2_FULL}" ]; then
    echo "mix_identity: BYTE-IDENTICAL (banked -- the strongest signal)" | tee -a "$D/markers.txt"
  else
    echo "mix_identity: byte-diverged (BANKED never gated -- the not-bit-exact law; native='$P1C_MX' mixed='$MIX2C')" | tee -a "$D/markers.txt"
  fi
  CT1=$(grep -m1 "^CHURN1_OK" "$D/churn_pass1.out" 2>/dev/null | grep -o "completion_tokens [0-9]*" | cut -d' ' -f2 || true)
  CT2=$(grep -m1 "^MIX2_OK" "$D/mix2_pass.out" 2>/dev/null | grep -o "completion_tokens [0-9]*" | cut -d' ' -f2 || true)
  echo "mix_completion_tokens: native=$CT1 mixed=$CT2 (BANKED -- lengths may differ natively)" | tee -a "$D/markers.txt"
  S2M=$(printf '%s\n' "$MIX2C" | grep -c "1400" || true)
  echo "mix_known_answer_1400: mixed=${S2M:-0} (BANKED secondary evidence, never gated -- the same greedy-divergence law as the churn cell)" | tee -a "$D/markers.txt"
  PYMIX=$(python3 -c 'import sys, unicodedata
def extract(line):
    i = line.find("FULL ")
    s = line[i + 5:] if i >= 0 else line
    q = chr(39)
    if s.startswith(q):
        s = s[1:]
    if s.endswith(q):
        s = s[:-1]
    return s
def sclass(ch):
    o = ord(ch)
    if o < 128:
        return "A"
    try:
        name = unicodedata.name(ch)
    except ValueError:
        return "O"
    if "LATIN" in name:
        return "L"
    for k in ("CJK", "HIRAGANA", "KATAKANA", "HANGUL", "YI", "TANGUT"):
        if k in name:
            return "C"
    for k, tag in (("ARABIC", "R"), ("CYRILLIC", "Y"),
                   ("GREEK", "G"), ("HEBREW", "H")):
        if k in name:
            return tag
    for k in ("THAI", "LAO", "DEVANAGARI"):
        if k in name:
            return "T"
    return "O"
def metrics(text):
    seq = []
    for ch in text:
        s = sclass(ch)
        if s != "A":
            seq.append(s)
    trans = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
    return len(seq), len(set(seq)), trans
def answer(text):
    best = None
    cur = ""
    for ch in text:
        if "0" <= ch <= "9":
            cur = cur + ch
        else:
            if cur:
                best = cur
            cur = ""
    if cur:
        best = cur
    return best
p1 = extract(sys.argv[1] if len(sys.argv) > 1 else "")
p2 = extract(sys.argv[2] if len(sys.argv) > 2 else "")
n1, d1, t1 = metrics(p1)
n2, d2, t2 = metrics(p2)
c1 = t1 < 8 and d1 <= 2
c2 = t2 < 8 and d2 <= 2
a1 = answer(p1)
a2 = answer(p2)
ct2 = sys.argv[3] if len(sys.argv) > 3 else ""
tag = sys.argv[4] if len(sys.argv) > 4 else "churn_class"
ok = (c1 and c2 and a1 is not None and a1 == a2
      and ct2 != "" and ct2 != "512")
def fmt(tag, n, d, t, c, a):
    return (tag + " nonascii=" + str(n) + " distinct=" + str(d)
            + " trans=" + str(t)
            + " class=" + ("coherent" if c else "SALAD")
            + " answer=" + str(a))
print(tag + ": "
      + fmt("p1", n1, d1, t1, c1, a1) + " | "
      + fmt("p2", n2, d2, t2, c2, a2)
      + " | p2_ct=" + ct2
      + " | contract=" + ("HELD" if ok else "BROKEN"))
sys.exit(0 if ok else 1)' "$P1C_MX" "$MIX2C" "$CT2" mix_class 2>&1 || true)
  printf '%s\n' "$PYMIX" | tee -a "$D/markers.txt" >/dev/null
  case "$PYMIX" in
    *"contract=HELD"*)
      echo "R423_A_MIXSCORE_OK (the CALIBRATED mixed-source contract held: the native anchor + the mixed-assembled record both coherent by the script-class bands + answer-identity + no salad run-to-cap -- the #4247 corruption class closed at the score level on the fork kit; byte + length comparisons banked)"
      ;;
    *)
      echo "R423_A_MIXSCORE: FAIL (the calibrated mixed-source contract broke: read the mix_class line in markers.txt -- a SALAD class on MIX2 [or the anchor p1: the base itself, cross-read cell B per the 2026-12-10 compare-test law] or an answer split or the 512 cap = the #4247 signature = RED; read $D/mix2_pass.out + $D/load_event_all.txt)"; GATE_FAIL=$((GATE_FAIL+1))
      ;;
  esac
  # the bank evidence (records, never gates): MIX1's full completion +
  # the mix load-event lines + the hit-rate tail
  cp "$D/load_event_all.txt" "$D/mix_load_events.txt" 2>/dev/null || true
  docker exec $CNAME grep -n "Prefix cache hit rate" /root/serve_full.log | tail -6 > "$D/mix_hitrate.txt" 2>/dev/null || true
  MIX_CUM=$cum
}

# ---- preflight ----
echo "R423_LMC_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG cellC=$MODELM+ARC_SPEC=3+ARC_SPEC_INDEX_SHARE=1+IEXP_W13B=1+ARC_GRAPH=1+ARC_LMC=1+ARC_PD_LMCDIAG_DET(the-r420-REGISTERED-READBACK-probe:instance-attr-wrap) kv=fp8_e4m3 idx=fp8 bank=$D (the r423 LIVE CELL-C RE-LEG ON p74t: THE r421 WRONG-SLOT-PLAN FIX AT THE LIVE SEAM -- the r421 PRESENCE gates [the hook installed + the wrap printed] + the SHAPE gate [the walk source=handoff fa_gidx=5 fa_gidxs=[5] idx_layers=11 exactly once, in the EngineCore] + the ABSENCE gates [the fail-loud ValueError, the scheduler-config fallback, every wheel-hook FAILED line] + NO null-block attention label + the FM overlay through the REGISTERED view under the CORRECTED census law + the score-level identity contract + the MTP acceptance discriminator + the EXTHR pattern; the offline proof preflight gates the vehicle BEFORE the boot)"
KM=$(kmark); echo "kernel_mark=$KM"
free -g > "$D/ram_before.txt" 2>/dev/null || true

docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74t_fork_sha=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74t_fork_sha=$PIN" \
  || { echo "R423_MANIFEST_STALE (no p74t_fork_sha=$PIN -- not the r422 build)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74t_built_by=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74t_built_by=r422" \
  || { echo "R423_NOT_THE_R422_BUILD"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74t_parent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74t_parent=p74s_fork_sha=$PARENT" \
  || { echo "R423_PARENT_PIN_MISMATCH (need the p74s parent pin 0646e706)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74t_grandparent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74t_grandparent=p74r_fork_sha=$GRAND" \
  || { echo "R423_GRANDPARENT_PIN_MISMATCH (need the p74r grandparent pin 166e69b8)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74t_greatgrandparent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74t_greatgrandparent=p74q_fork_sha=$GREAT" \
  || { echo "R423_GREATGRANDPARENT_PIN_MISMATCH (need the p74q great-grandparent pin 5b724a4f)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74t_greatgreatgrandparent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74t_greatgreatgrandparent=p74p_fork_sha=$GGREAT" \
  || { echo "R423_GREATGREATGRANDPARENT_PIN_MISMATCH (need the p74p great-great-grandparent pin c95a9744)"; exit 1; }
# the installed FORM pins the lane DEPENDS ON (the r363b law): the r383
# trio verbatim (unchanged bytes -- the
# p74m/p74n/p74o/p74p/p74q/p74r/p74s/p74t
# overlays: p74q touched the adapter + the detector; p74r the detector
# only; p74s the detector + the transfer shadow -- the 2-FILE lmcint
# overlay of the r418 fix; p74t the adapter + the NEW r421 wheel hook
# + platform.py [the _WHEEL_HOOKS entry] -- the first overlay outside
# lmcint/, the three r383-pinned files untouched in every generation)
IDXN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^                \"QSA indexer cache: raw_key=bfloat16 compressed=%s source=%s\",$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/indexer_qsa.py' 2>/dev/null)
IDXN=$(echo "${IDXN:-IDX_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$IDXN" = "1" ] \
  || { echo "R423_IDXDTYPE_FORM_STALE (installed indexer_qsa.py record-message count='$IDXN' != 1)"; exit 1; }
TLOGN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^        logger.info($" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/offload/ple_nvme.py' 2>/dev/null)
TLOGN=$(echo "${TLOGN:-PLEF_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$TLOGN" = "1" ] \
  || { echo "R423_LAYERLOG_FORM_STALE (installed ple_nvme.py logger.info count='$TLOGN' != 1)"; exit 1; }
FLAGV4N=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^            self.mx_v4 = self.kv_cache_dtype in (\"mxk8v4\", \"mxfp4\")$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/qsa.py' 2>/dev/null)
FLAGV4N=$(echo "${FLAGV4N:-QSA_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$FLAGV4N" = "1" ] \
  || { echo "R423_FLAGCONTRACT_FORM_STALE (installed qsa.py in-tuple mx_v4 derivation count='$FLAGV4N' != 1)"; exit 1; }
# THE W13B ARM SET (the r386 preflight set verbatim -- the posture rides it)
WENVN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^_W13B = os.environ.get(\"IEXP_W13B\", \"0\") == \"1\"$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WENVN=$(echo "${WENVN:-W13B_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$WENVN" = "1" ] \
  || { echo "R423_W13B_ARM_STALE (installed draft_quant.py module-level env read count='$WENVN' != 1)"; exit 1; }
WINSTN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^def _install_fused_draft() -> None:$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WINSTN=$(echo "${WINSTN:-0}" | head -1 | tr -d '[:space:]')
[ "$WINSTN" = "1" ] \
  || { echo "R423_W13B_ARM_STALE (installed _install_fused_draft count='$WINSTN' != 1)"; exit 1; }
WARBN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "W13b fused draft decode armed" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WARBN=$(echo "${WARBN:-0}" | head -1 | tr -d '[:space:]')
[ "$WARBN" = "1" ] \
  || { echo "R423_W13B_ARM_STALE (installed armed-banner text count='$WARBN' != 1)"; exit 1; }
WAMRN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^    if _W13B:$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WAMRN=$(echo "${WAMRN:-0}" | head -1 | tr -d '[:space:]')
[ "$WAMRN" = "1" ] \
  || { echo "R423_W13B_ARM_STALE (installed arm-branch count='$WAMRN' != 1)"; exit 1; }
WQSAN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -Fc "    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH" /opt/venv/lib/python3.12/site-packages/vllm/models/qwen4_exp/common/qsa_cache.py' 2>/dev/null)
WQSAN=$(echo "${WQSAN:-0}" | head -1 | tr -d '[:space:]')
[ "$WQSAN" = "1" ] \
  || { echo "R423_W13B_TARGET_STALE (installed wheel qsa_cache.py QSAMetadataBuilder UNIFORM_BATCH declaration count='$WQSAN' != 1)"; exit 1; }
# THE LMC KIT SET (the stale-image refusal): the r421 adapter + hook +
# platform md5s + the r418 detector + transfer shadow md5s + the
# unchanged HMA connector -- the r422 build's in-image asserts
# re-proven the full derived needle set (410 pins = 383 positive + 27
# GONE, derived not asserted); the runner spot-checks the SIX files
# the register walk + the scheduler-role handoff walk depend on
KITMD5_A=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py 2>/dev/null | cut -d" " -f1' 2>/dev/null | head -1)
[ "${KITMD5_A:-x}" = "$KIT_MD5" ] \
  || { echo "R423_LMCKIT_STALE (lmcint/vllm_v1_adapter.py md5='$KITMD5_A' != $KIT_MD5 -- the r421 adapter [the p74s CONVERGED set + the scheduler-role worker-config handoff walk + the fail-loud gate] did NOT land; the stale-kit arm fired)"; exit 1; }
KITMD5_B=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcache_hma_connector.py 2>/dev/null | cut -d" " -f1' 2>/dev/null | head -1)
[ "${KITMD5_B:-x}" = "$HMA_MD5" ] \
  || { echo "R423_LMCKIT_STALE (lmcache_hma_connector.py md5='$KITMD5_B' != $HMA_MD5 -- the HMA connector drifted)"; exit 1; }
KITMD5_C=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py 2>/dev/null | cut -d" " -f1' 2>/dev/null | head -1)
[ "${KITMD5_C:-x}" = "$DET_MD5" ] \
  || { echo "R423_LMCKIT_STALE (lmcint/lmc_kvfmt_detector.py md5='$KITMD5_C' != $DET_MD5 -- the r418 detector [the registry publish: the certified page views keyed by data_ptr] did NOT land; the stale-kit arm fired)"; exit 1; }
KITMD5_D=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py 2>/dev/null | cut -d" " -f1' 2>/dev/null | head -1)
[ "${KITMD5_D:-x}" = "$XFER_MD5" ] \
  || { echo "R423_LMCKIT_STALE (lmcint/lmc_twohs_transfer.py md5='$KITMD5_D' != $XFER_MD5 -- the r418 transfer shadow [the ptrs-branch page-view consume + the loud unregistered fallback] did NOT land; the stale-kit arm fired)"; exit 1; }
KITMD5_E=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/sched_kv_config_handoff.py 2>/dev/null | cut -d" " -f1' 2>/dev/null | head -1)
[ "${KITMD5_E:-x}" = "$HOOK_MD5" ] \
  || { echo "R423_LMCKIT_STALE (patches/sched_kv_config_handoff.py md5='$KITMD5_E' != $HOOK_MD5 -- the r421 wheel hook [the worker-config handoff on vllm.v1.engine.core] did NOT land; the stale-kit arm fired)"; exit 1; }
KITMD5_F=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/platform.py 2>/dev/null | cut -d" " -f1' 2>/dev/null | head -1)
[ "${KITMD5_F:-x}" = "$PLAT_MD5" ] \
  || { echo "R423_LMCKIT_STALE (xpu/platform.py md5='$KITMD5_F' != $PLAT_MD5 -- the _WHEEL_HOOKS r421 entry did NOT land [the hook file would sit UNLOADED]; the stale-kit arm fired)"; exit 1; }
echo "R423_MANIFEST_OK (p74t @ $PIN, the r422 build, p74s parent, p74r grandparent, p74q great-grandparent, p74p great-great-grandparent; the lane's installed-byte dependencies re-proven: the r383 trio + THE W13B ARM SET + THE LMC KIT SET [the r421 adapter $KIT_MD5 + the r421 hook $HOOK_MD5 + platform.py $PLAT_MD5 + the r418 detector $DET_MD5 + the r418 transfer shadow $XFER_MD5 + the HMA connector $HMA_MD5])"

# ---- the serve build: the rig's r386 build (ZERO serve delta this leg;
# the r388 precedent -- verified in place, never re-shipped) ----
RM=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1)
[ "${RM:-x}" = "$SERVE_MD5" ] \
  || { echo "R423_SERVESCRIPT_REFUSED (rig='$RM' want='$SERVE_MD5' -- the r386 build is the leg's pin; if drifted, restore from .r383bak + re-apply the r383 spec-flag delta + the r386 passthrough [the banked as-run tools]; NEVER ship the repo's r372-lineage copy over it)"; exit 1; }
PASSN=$(grep -Fc "$PASS_FORM" $R/serve_arc_b70.sh 2>/dev/null || true)
PASSN=$(echo "${PASSN:-0}" | head -1)
[ "$PASSN" = "1" ] \
  || { echo "R423_SERVESCRIPT_REFUSED (the passthrough FORM count='$PASSN' != 1 -- the pinned md5 without the passthrough bytes is impossible; the script drifted)"; exit 1; }
BAKM=$(md5sum $R/serve_arc_b70.sh.r383bak 2>/dev/null | cut -d' ' -f1)
[ "${BAKM:-x}" = "$SERVE_BAK_MD5" ] \
  || { echo "R423_SERVESCRIPT_BAK_REFUSED (the r383 backup md5='$BAKM' != $SERVE_BAK_MD5 -- the restore path must stay byte-exact)"; exit 1; }
echo "R423_SERVESCRIPT_OK ($SERVE_MD5 the rig's r386 build + the r383 backup restorable @ $SERVE_BAK_MD5 -- ZERO serve delta this leg: the LMC block is the base script's own ARC_LMC-gated model-agnostic path)"

# ---- the staged-config derivations (the r379 HOST-PROBE law) ----
[ -f "$MODELM/config.json" ] \
  || { echo "R423_NLAYERS_REFUSED (config.json absent at $MODELM)"; exit 1; }
NL=$(python3 -c 'import json
c = json.load(open("'"$MODELM"'/config.json"))
t = c.get("text_config") or c
print(t["num_hidden_layers"])' 2>&1 | tail -1)
case "$NL" in
  ''|*[!0-9]*) echo "R423_NLAYERS_REFUSED (derivation failed: '$NL')"; exit 1;;
esac
[ "$NL" = "40" ] \
  || { echo "R423_NLAYERS_REFUSED (num_hidden_layers='$NL' != 40)"; exit 1; }
echo "R423_NLAYERS_OK (text_config.num_hidden_layers=$NL, host python3)"
MTPN=$(python3 -c 'import json
c = json.load(open("'"$MODELM"'/config.json"))
t = c.get("text_config") or c
m = t.get("mtp") or {}
v = t.get("mtp_num_hidden_layers", m.get("num_hidden_layers", "ABSENT"))
print(v)' 2>&1 | tail -1)
[ "$MTPN" = "1" ] \
  || { echo "R423_MTPCFG_REFUSED (the mtp layer derivation='$MTPN' != 1)"; exit 1; }
echo "R423_MTPCFG_OK (the mtp layer count=1 -- the 1-layer draft)"
# THE REGISTER-CENSUS EXPECTATION derivation (the r387 layer-census law:
# the config's own layer_types array -- the gate's expected count derives
# from the staged bytes, never guessed)
FA=$(python3 -c 'import json
c = json.load(open("'"$MODELM"'/config.json"))
t = c.get("text_config") or c
lt = t.get("layer_types") or []
print(sum(1 for x in lt if x == "full_attention"))' 2>&1 | tail -1)
case "$FA" in
  ''|*[!0-9]*) echo "R423_FACOUNT_REFUSED (the full_attention derivation failed: '$FA')"; exit 1;;
esac
[ "$FA" = "10" ] \
  || { echo "R423_FACOUNT_REFUSED (full_attention layers='$FA' != 10 -- the r387-derived register expectation broken at the staged bytes)"; exit 1; }
echo "R423_FACOUNT_OK (the staged config's own layer_types: full_attention=$FA -> the register census expects $FA attn tensors)"
[ -f "$MODELM/model.safetensors.index.json" ] \
  || { echo "R423_CHAMPION_MODEL_REFUSED ($MODELM absent)"; exit 1; }

# ---- the PLE store ----
TB=$(stat -c %s "$PLE/ple_ngram.int6" 2>/dev/null || echo -n)
SB=$(stat -c %s "$PLE/ple_ngram.scales.f16" 2>/dev/null || echo -n)
[ "$TB" = "$INT6_BYTES" ] && [ "$SB" = "$SCALES_BYTES" ] \
  || { echo "R423_PLESTORE_REFUSED (the champion store at $PLE: int6 '${TB:-absent}' scales '${SB:-absent}')"; exit 1; }
echo "R423_PLESTORE_OK ($PLE: int6 $TB B + scales $SB B)"

if docker ps --format '{{.Names}}' | grep -q '^arc-'; then
  echo "R423_REFUSED (an arc leg is already live -- never a second leg)"; exit 1
fi

# ---- THE r420 OVERLAY + CONTROL + PROOF PREFLIGHT (the cell-C
# probe vehicle: the derived files must be in place at their
# derivation md5s BEFORE the cell-C boot -- the docker file-bind on
# a missing source auto-creates an EMPTY DIR and the boot dies loud
# [the rig-model-dir-names law]; the p74t IMAGE bytes are never
# touched, every image-side gate below still runs against the
# image) ----
OMD=$(md5sum "$OVERLAY_DET" 2>/dev/null | cut -d' ' -f1)
if [ "$OMD" = "$OVERLAY_DET_MD5" ]; then
  echo "R423_OVERLAY_OK (the probe kit in place: detector $OMD -- container-layer bind over the installed detector path, the image bytes untouched)"
else
  echo "R423_OVERLAY: FAIL (detector=$OMD want=$OVERLAY_DET_MD5 -- ship tools/ar/r420_overlays/r420_probe_det.py to $R/r423/ first, md5-verified, in its own ssh call; the cell-C boot will die loud on the missing bind without it)"; GATE_FAIL=$((GATE_FAIL+1))
fi
RMD=$(md5sum "$R416_DET" 2>/dev/null | cut -d' ' -f1)
if [ "$RMD" = "$R416_DET_MD5" ]; then
  echo "R423_R416CONTROL_OK (the committed r416 control overlay in place @ $RMD -- the offline proof's N2 twin: the inertness + RED controls)"
else
  echo "R423_R416CONTROL: FAIL (r416=$RMD want=$R416_DET_MD5 -- ship tools/ar/r416_overlays/r416_probe_det.py to $R/r423/ too; the offline proof REFUSES without it)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- THE OFFLINE CPU PROOF (the r418 recipe: a docker run --rm
# --network none transient over the image's OWN bytes -- NO engine
# boot, NO GPU, W14 still up): the probe vehicle's complete offline
# proof BEFORE the live leg; its FAIL is a REFUSAL (no live leg on
# a broken vehicle -- the proof is deterministic on the shipped
# bytes; a RAM-class death is distinguishable in the output [the
# allocation error], re-run once after checking free -g) ----
PMD=$(md5sum "$PROOF" 2>/dev/null | cut -d' ' -f1)
if [ "$PMD" != "$PROOF_MD5" ]; then
  echo "R423_PROBEPROOF: REFUSED (proof=$PMD want=$PROOF_MD5 -- ship tools/ar/r420_probeproof_p74s.py to $R/r423/ first, md5-verified, in its own ssh call)"; exit 1
fi
docker run --rm --network none \
  -v "$PROOF":/tmp/x.py:ro \
  -v "$OVERLAY_DET":/tmp/ov.py:ro \
  -v "$R416_DET":/tmp/r416.py:ro \
  --entrypoint /bin/bash "$IMG" -c \
  'SP=/opt/venv/lib/python3.12/site-packages; find $SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true; export LD_LIBRARY_PATH=/opt/venv/lib:$SP/torch/lib; /opt/venv/bin/python /tmp/x.py --overlay /tmp/ov.py --overlay-md5 '"$OVERLAY_DET_MD5"' --r416 /tmp/r416.py --r416-md5 '"$R416_DET_MD5" \
  > "$D/probeproof.txt" 2>&1 || true
tail -3 "$D/probeproof.txt" 2>/dev/null || true
if grep -q "^R420_PROBEPROOF_OK" "$D/probeproof.txt" 2>/dev/null; then
  echo "R423_PROBEPROOF_OK (the offline CPU proof GREEN on this image's own bytes + the shipped overlay + the r416 control -- the wheel-hook route, the registry geometry, the D2H/H2D byte classes, the registered readback, the unregistered loud fallback, the r416 inertness + RED twin, the shape refusal; the full run banked at $D/probeproof.txt)"
else
  echo "R423_PROBEPROOF: REFUSED (the offline proof did not reach R420_PROBEPROOF_OK -- read $D/probeproof.txt; NO live leg on a broken vehicle: a deterministic byte-class FAIL convicts the shipped bytes [fix + re-ship], a RAM-class death shows as the allocation error [re-run after free -g])"; exit 1
fi

# ---- W14 stop (owns host port 8000; stopped, never killed) ----
docker stop radiance-test
echo "R423_W14_STOPPED $(date -u +%H:%M:%SZ)"

# ===================== CELL C (r423: THE r421 FIX RE-LEG) =====================
# THE VEHICLE is the r420 leg's, BYTE-IDENTICAL: the probe derives from
# the COMMITTED r418 detector bytes + the appended SEAT-FIXED +
# REGISTERED-READBACK capture block, md5-gated at the preflight,
# mounted container-layer via the serve script's ARC_PD_LMCDIAG_DET knob
# (the r409b mechanism, probe-proven live at r420; the image bytes
# untouched). The wrap ADDS capture, never behavior; the shadow runs as
# installed (the r418 fix pair); the seat is the DeviceOps INSTANCE
# attribute (the e01 re-pin's own bind point, the route the stock
# caller walks -- the r394h conviction closed at r394i). A green
# [fm2]/[fm3] line is a TRUE byte-fidelity proof [reg= the registered
# page view, slice= the independent basic-indexing slices, frozen= the
# D2H-only pre-transfer snapshot] and nz=1 is the non-vacuity term.
# WHAT r420 PROVED, AND WHAT IT MISSED: the seam byte-true (712/714
# stores fully clean + 2 concurrent-writer stores; 22/22 loads; zero
# unregistered fallbacks) OVER A WRONG SLOT PLAN -- r421 convicted it
# offline on the REAL scheduler: the scheduler-role walk consumed
# upstream v0.30.0's FLATTENED config, _fa_group_idx stayed at 0 (a
# MAMBA tracker table), and per rank 174 of 368 attention events
# addressed mamba group-0 rows and 194 the null block 0 -- NOT ONE a
# block the request holds in its real full-attention group. THIS LEG
# reads the plan at TWO levels: the LABEL level (zero blk=0-x labels:
# the r420 bank held 368 zero-only stores + 20 zero-only loads -- an
# ABSENCE gate) and the walk level (the r421 gates: the hook armed,
# the handoff walk shape, six absences). The mamba-row half of the
# defect is INVISIBLE at the label level [real block ids] -- the walk
# gate + the outcome gates decide it. The CPU store is container-local
# (LMCACHE_LOCAL_CPU=True in the serve environ): the fresh boot starts
# EMPTY, pass 1 native. The store->churn->load cycle runs the carried
# churn_cell recipe VERBATIM (the single call site) with the MTP window
# marks + the discriminator at the cell gates; its internal gate echoes
# keep the _A_-tagged convention VERBATIM from r394h -- the labels are
# cosmetic at a single call site (the carried-convention record; the
# attribution is the call position); the cellA_* preserve/restore guards
# around the call are NO-OPS by construction (the cell never ran; every
# move is [ -f ]-guarded) and the cellC_* copies stay banked as the
# probe evidence. THE EXPECTED HONEST SHAPE: the r421 walk gates green
# [the scheduler-role connector's table selector is the REAL
# full-attention group] + zero null-block labels = the plan corrected
# LIVE at the walk + label levels [a per-event table identity is not
# observable at the label level]; the
# score-level identity contract and the MTP acceptance discriminator
# are THE DECISION POINTS (cross-read against the slot-plan verdict in
# the r423_hypotheses ledger line) -- a RED outcome verdict over a
# FIXED plan is the honest result, the next hunt's input.
free -g > "$D/ram_between_cellsBC.txt" 2>/dev/null || true
echo "R423_CELLC_BEGIN (the FM2/FM3 byte-fidelity probe boot: the cell-A posture + ARC_LMC=1 + the probe overlay via ARC_PD_LMCDIAG_DET; the image untouched, the bind over the installed detector path)"
env ARC_IMAGE=$IMG ARC_NAME=$CNAME \
    ARC_MODEL=$MODELM ARC_SERVED=$SERVED \
    ARC_TEXTONLY=1 ARC_SPEC=3 ARC_SPEC_INDEX_SHARE=1 ARC_GRAPH=1 ARC_LMC=1 \
    IEXP_W13B=1 \
    ARC_PLE_NVME=$PLE \
    ARC_PLE_CACHE_GB=$CACHE_GB \
    ARC_QSA_FUSED=1 \
    ARC_INDEXER_KV_DTYPE=fp8 \
    ARC_KVDTYPE=fp8_e4m3 \
    ARC_PD_LMCDIAG_DET=$OVERLAY_DET \
    bash $R/serve_arc_b70.sh > "$D/bootC.txt" 2>&1
grep -q "ARC_SERVE_P7 textonly=1 compile=graph topk=fused plecache=15g idxdtype=fp8" "$D/bootC.txt" \
  || { echo "R423_C_P7LINE: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED .*graph=1 spec=3 gmu=" "$D/bootC.txt" \
  || { echo "R423_C_LAUNCH: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_SKIN family=qwen4" "$D/bootC.txt" \
  || { echo "R423_C_SKIN: FAIL (the skin law: family=qwen4 REQUIRED on every boot)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven> qcfg= graph=1" "$D/bootC.txt" \
  || { echo "R423_C_QCFG_BOOT: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
if boot_wait "cellC_probe_fmfid"; then
  echo "R423_C_BOOT_OK (cell C health-200 -- the probe overlay mounted: the detector bind over the installed kit path, the image bytes untouched) $(date -u +%H:%M:%SZ)"
else
  echo "R423_C_BOOT: FAIL (cell C did not reach health -- the probe-overlay class: read $D/bootC.txt; the overlay derives from the COMMITTED detector bytes [the preflight md5-gated], so a boot death here is the knob/mount class, never the image) $(date -u +%H:%M:%SZ)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED"; then
  echo "R423_C_IDENTITY_OK"
else
  echo "R423_C_IDENTITY: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- the r421 BOOT census (r423: a CAPTURE POINT, never a gate -- the
# gated counts run post-churn over the full serve log; this copy is
# taken the moment the boot is healthy, so a LATER death still leaves
# the hook-install evidence banked. Expected shape here: the hook + the
# wrap installed, the walk line ALREADY printed [the scheduler-role
# connector inits at the END of the engine init -- the r420 bank: "init
# engine ... took 644.35 s" at 07:05:46, the walk's sibling lines at
# 07:05:48]) ----
docker exec $CNAME grep -E "arc r421: |LMCache scheduler walk source|LMCache hybrid mode|LMCache compressed idx layers|ArcXpuPlatform: .*wheel hook" /root/serve_full.log > "$D/r421_boot_lines.txt" 2>/dev/null || true
R421_BWALK=$(grep -c "LMCache scheduler walk source=handoff" "$D/r421_boot_lines.txt" || true)
R421_BWRAP=$(grep -c "generate_scheduler_kv_cache_config wrapped" "$D/r421_boot_lines.txt" || true)
R421_BHOOK=$(grep -c "sched_kv_config_handoff OK" "$D/r421_boot_lines.txt" || true)
R421_BHFAIL=$(grep -c "wheel hook .* FAILED" "$D/r421_boot_lines.txt" || true)
R421_BHBAD=$(grep -c "fa_gidx=0 fa_gidxs=\[\]" "$D/r421_boot_lines.txt" || true)
echo "r421_boot_census walk_handoff=$R421_BWALK wrap=$R421_BWRAP hook_ok=$R421_BHOOK hook_failed=$R421_BHFAIL hybrid_prefix=$R421_BHBAD lines=$(wc -l < "$D/r421_boot_lines.txt" 2>/dev/null || echo 0)" | tee -a "$D/markers.txt"

# ---- THE CHURN-TARGET RE-HOME (r420: cell A's pool-read derivation
# [pool*5/4, the LRU eviction arithmetic self-calibrates to the
# measured pool] excised with the cell -- re-homed to THIS boot's own
# read: the static 400,000 default is the floor, the measured pool
# drives the true target; the probe boot's posture + kit are
# identical to the banked cell A's) ----
docker exec $CNAME grep -m2 "XPU KV cache size" /root/serve_full.log > "$D/kv_pool_cellC.txt" 2>/dev/null || true
TOKC=$(kv_tokens "$D/kv_pool_cellC.txt")
echo "pool_c=${TOKC:-NA} tokens (the probe boot's own pool read)" | tee -a "$D/markers.txt"
if [ -n "${TOKC:-}" ] && [ "$TOKC" -ge 250000 ]; then
  CHURN_TARGET=$(( TOKC * 5 / 4 ))
  echo "churn_target=pool*5/4=$CHURN_TARGET tokens (the LRU eviction margin, cell C's own read)" | tee -a "$D/markers.txt"
fi
# preserve cell A's churn artifacts + globals (churn_cell re-writes them;
# r420: cell A excised -> the four bare reads die under set -u before the
# first churn [the first-run death the failed leg banked: CHURN_CUM:
# unbound variable; the [ -f ] guards cover the ARTIFACT copies, not the
# bare global preserves]; the :-guarded form carries NA when no prior cell
# ran -- the restore below + the _C capture are the only readers, both set
# by the time they fire)
CHURN_CUM_A=${CHURN_CUM:-NA}; STORES1_A=${STORES1:-NA}; LOADS0_A=${LOADS0:-NA}; LOADS2_A=${LOADS2:-NA}
for f in churn_pass1.out churn_pass2.out churn_cum.txt churn_hitrate.txt churn_store_lines.txt spec_metrics_churn.txt churn_probe.sha256 load_event_lines.txt; do
  [ -f "$D/$f" ] && mv "$D/$f" "$D/cellA_$f" 2>/dev/null || true
done
[ -d "$D/churn" ] && mv "$D/churn" "$D/cellA_churn" 2>/dev/null || true
# the store->churn->load cycle under the probe (the markers fire
# at the seam: [fmwrap] at the first store's overlay import, [fm2] per store transfer, [fm3] per load transfer)
churn_cell
CHURN_CUM_C=$CHURN_CUM; STORES1_C=$STORES1; LOADS0_C=$LOADS0; LOADS2_C=$LOADS2
# ---- THE FMWRAP SEAT GATE (r420: the wrap installed at THE
# INSTANCE SEAT -- the r416 seat law: the stock connector invokes
# the DeviceOps INSTANCE attribute, which the e01 re-pin binds at
# ensure_native [setattr(self, _op, getattr(torch_ops, _op))]; the
# r394h probe wrapped the torch_ops MODULE attribute the live call
# never read -- zero captures while [r43xfer] x2 proved the
# transfers ran, the conviction; the instance-dict discriminator
# [never a bare getattr: the class-delegate fallback would nest
# the funnel into itself] + the def-time idempotence mark are the
# r420 overlay's own bytes [the r416-lineage seat mechanism], md5-gated at the preflight) ----
FMW=$(gcount "\[fmwrap\] installed seat=instance shadow=True")
FMSI=$(gcount "\[fmwrap\] installed seat=instance")
FMSM=$(gcount "\[fmwrap\] installed seat=module")
FMSP=$(gcount "\[fmwrap\] pending")
FMSPF=$(gcount "\[fmwrap\] PROBE-FAIL")
echo "fmwrap_seat instance=$FMSI module=$FMSM pending=$FMSP probe_fail=$FMSPF (the seat census: the instance seat is the live route; module = the class-delegate window; pending = the shadow not yet landed)" | tee -a "$D/markers.txt"
if [ "${FMW:-0}" -ge 1 ]; then
  echo "R423_C_FMWRAP_OK (the seat-fixed probe wrap installed at THE INSTANCE SEAT over the r43 shadow x$FMW -- the live route the stock caller walks; the r394h module-seat conviction CLOSED live: the captures can now fire)"
else
  FMP=$(gcount "\[fmwrap\]")
  echo "R423_C_FMWRAP: FAIL (no seat=instance shadow=True line; total=${FMP:-0} instance=$FMSI module=$FMSM pending=$FMSP probe_fail=$FMSPF -- seat=module = the class-delegate window [the e01 re-pin ABSENT: the ImportError branch fired]; pending = the shadow never landed [the twohs _install path]; NO-ATTR/PROBE-FAIL = the mount/import class: read $D/fm_capture_lines.txt + $D/serveC_final.log)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- THE r421 SLOT-PLAN GATES (r423 NEW: THE FIX AT THE LIVE SEAM. The
# r420 leg proved the seam byte-true over a WRONG slot plan; r421
# convicted the cause offline on the REAL scheduler -- the scheduler-
# role walk of the installed adapter classified upstream v0.30.0's
# FLATTENED config with NO full-attention group [_fa_group_idx=0, a
# MAMBA tracker table] and the null block 0. The p74t image carries the
# fix: the wheel hook attaches the ORIGINAL worker config to the
# scheduler config and the scheduler-role walk reads it. THREE GATES:
# R421HOOK = the hook ARMED [the platform OK line for the hook module +
# the wrap line; counts BANKED, >= 1 each -- the hook-install line
# prints once per process that installs the wheel hooks]; R421WALK =
# the SHAPE -- the walk line [scheduler role only: one scheduler-role
# connector init per engine] in its handoff form, on an (EngineCore
# pid= line; the sibling hybrid + idx lines MUST follow -- they print
# the SAME classification variables [the adapter source], so the fixed
# walk forces the fixed shapes x3 [two workers + the EngineCore: the
# r420 bank's own x3 count]; R421QUIET = six absences under fail-closed
# defaults [an unset count reads 1, never a silent zero]. The LABEL
# half of the defect [null-block transfers] is gated by the FM2/FM3
# terms below. THE MAMBA-ROW HALF is INVISIBLE at the label level [real
# block ids]: the walk gate + the outcome gates decide it. The boot-
# time copy of this census [r421_boot_census, taken the moment the boot
# is healthy] is a CAPTURE POINT, never a gate) ----
R421_HOOK=$(gcount "wheel hook core <- patches.sched_kv_config_handoff OK")
R421_WRAP=$(gcount "arc r421: generate_scheduler_kv_cache_config wrapped")
R421_WALK_TOT=$(gcount "LMCache scheduler walk source=")
R421_WALK=$(gcount "LMCache scheduler walk source=handoff (fa_gidx=5 fa_gidxs=\[5\] idx_layers=11)")
R421_WALK_EC=$(gcount "^(EngineCore pid=[0-9]*) .*LMCache scheduler walk source=")
R421_SRCFALL=$(gcount "LMCache scheduler walk source=scheduler-config")
R421_HM_OK=$(gcount "LMCache hybrid mode: attn layers=11 mamba layers=31 (fa_gidx=5 fa_gidxs=\[5\] ")
R421_HM_BAD=$(gcount "fa_gidx=0 fa_gidxs=\[\]")
R421_IDX11=$(gcount "LMCache compressed idx layers: 11 ")
R421_IDX22=$(gcount "LMCache compressed idx layers: 22 ")
R421_RAISE=$(gcount "arc r421: LMCache scheduler-role walk classified")
R421_HKFAIL=$(gcount "wheel hook .* FAILED")
R421_ATTRFAIL=$(gcount "arc r421: sched_kv_config_handoff could not attach")
docker exec $CNAME grep -E "arc r421: |LMCache scheduler walk source|LMCache hybrid mode|LMCache compressed idx layers|ArcXpuPlatform: .*wheel hook" /root/serve_full.log > "$D/r421_lines.txt" 2>/dev/null || true
echo "r421_census hook_ok=$R421_HOOK wrap=$R421_WRAP walk=$R421_WALK walk_total=$R421_WALK_TOT walk_enginecore=$R421_WALK_EC source_fallback=$R421_SRCFALL hybrid_ok=$R421_HM_OK hybrid_prefix=$R421_HM_BAD idx11=$R421_IDX11 idx22=$R421_IDX22 raise=$R421_RAISE hook_failed=$R421_HKFAIL attach_failed=$R421_ATTRFAIL lines=$(wc -l < "$D/r421_lines.txt" 2>/dev/null || echo 0)" | tee -a "$D/markers.txt"
if [ "${R421_HOOK:-0}" -ge 1 ] && [ "${R421_WRAP:-0}" -ge 1 ]; then
  echo "R423_C_R421HOOK_OK (the r421 hook ARMED: the platform wheel-hook OK line x$R421_HOOK + the wrap printed x$R421_WRAP -- the worker-config handoff is installed on this engine)"
else
  echo "R423_C_R421HOOK: FAIL (hook_ok=${R421_HOOK:-NA} wrap=${R421_WRAP:-NA} hook_failed=${R421_HKFAIL:-NA} attach_failed=${R421_ATTRFAIL:-NA} -- the r421 hook is NOT armed: zero = the _WHEEL_HOOKS entry or the hook file never loaded [the kit-md5 preflight names which]; a FAILED line = the patch raised at install = the unhooked flatten LIVE = RED)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${R421_WALK_TOT:-0}" = "1" ] && [ "${R421_WALK:-0}" = "1" ] && [ "${R421_WALK_EC:-0}" = "1" ] && [ "${R421_HM_OK:-0}" = "3" ] && [ "${R421_IDX11:-0}" = "3" ]; then
  echo "R423_C_R421WALK_OK (THE r421 FIX AT THE LIVE SEAM: the scheduler-role walk read the worker-config handoff -- walk source=handoff, fa_gidx=5 [the REAL full-attention group], fa_gidxs=[5], idx_layers=11 -- exactly once, in the EngineCore; the hybrid + idx sibling lines in their fixed shapes x$R421_HM_OK / x$R421_IDX11 [two workers + the EngineCore])"
else
  echo "R423_C_R421WALK: FAIL (walk_total=${R421_WALK_TOT:-NA} handoff=${R421_WALK:-NA} enginecore=${R421_WALK_EC:-NA} source_fallback=${R421_SRCFALL:-NA} hybrid_fixed=${R421_HM_OK:-NA} hybrid_prefix=${R421_HM_BAD:-NA} idx11=${R421_IDX11:-NA} idx22=${R421_IDX22:-NA} -- total 0 = no scheduler-role walk line [never printed, or a pre-r421 adapter]; source_fallback>0 or the prefix shape = the WRONG-SLOT-PLAN CLASS LIVE [the walk consumed the flattened config]; total>1 = more than one scheduler-role init; read $D/r421_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${R421_RAISE:-1}" = "0" ] && [ "${R421_SRCFALL:-1}" = "0" ] && [ "${R421_HM_BAD:-1}" = "0" ] && [ "${R421_IDX22:-1}" = "0" ] && [ "${R421_HKFAIL:-1}" = "0" ] && [ "${R421_ATTRFAIL:-1}" = "0" ]; then
  echo "R423_C_R421QUIET_OK (six absences: no fail-loud raise, no scheduler-config fallback walk, no pre-fix hybrid prefix, no idx-22 shape, no wheel-hook FAILED line, no hook attach failure -- the unhooked-flatten class ABSENT)"
else
  echo "R423_C_R421QUIET: FAIL (raise=${R421_RAISE:-NA} source_fallback=${R421_SRCFALL:-NA} hybrid_prefix=${R421_HM_BAD:-NA} idx22=${R421_IDX22:-NA} hook_failed=${R421_HKFAIL:-NA} attach_failed=${R421_ATTRFAIL:-NA} -- a pre-fix class fired: read $D/r421_lines.txt + $D/serveC_final.log)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- THE FM2/FM3 FIDELITY GATES (the r420 REGISTERED-READBACK re-leg,
# re-told r423 under the CORRECTED CENSUS LAW -- the r420 lesson: the
# clean-count grep embedded the per-line nz=1, a POPULATION term, and
# printed 344/714 + 2/22 while the bytes held 712/714 + 22/22. ONE TERM,
# ONE MEANING: TOT = every transfer-verify line of the family [the only
# print site of the tag]; SEAM = the full route + readback form; CLN =
# fully clean [11/11 on every readback, empty fails]; N3B = the offline-
# proven concurrent-writer class [frozen=11/11 with a NON-EMPTY fails
# list -- a writer raced the snapshot mid-sweep; the bundle byte-
# faithful at gather time] -- BANKED, never gated, no bound invented;
# NZN = the non-vacuous population [nz=1: max block >= 1 -- block 0 is
# the one block both the true and the C-contiguous view address alike,
# so a clean line at nz=0 is NOT a stride proof]; NULL = a transfer
# whose block span starts at block 0 [vLLM's pinned null block, never
# allocated -- the r420 wrong-slot-plan signature: 368 zero-only stores
# + 20 zero-only loads]. The post-read census is EXHAUSTIVE [CLN + N3B
# == TOT]; FM2 green iff TOT >= 1 AND SEAM == TOT AND SEAM == NZN AND
# NULL == 0 AND zero capture fails AND the census exhaustive AND at
# least one fully clean store; FM3 green iff TOT == CLN == NZN >= 1 AND
# NULL == 0. The readbacks: the registered page view [reg=], the
# independent basic-indexing slices [slice=], and -- D2H only -- the
# frozen pre-transfer snapshot [frozen=; H2D lines print frozen=0/0]) ----
FM2_TOT=$(gcount "\[fm2\]")
FM2_SEAM=$(gcount "\[fm2\] D2H layers=[0-9]*/11 views=11/11 n=[0-9]* form=ptrs readback=reg=11/11 slice=[0-9]*/11 frozen=11/11 nz=[0-9] blk=[0-9]*-[0-9]*of[0-9]* fails=")
FM2_CLN=$(gcount "\[fm2\] D2H layers=11/11 views=11/11 n=[0-9]* form=ptrs readback=reg=11/11 slice=11/11 frozen=11/11 nz=[0-9] blk=[0-9]*-[0-9]*of[0-9]* fails=\[\]")
FM2_N3B=$(gcount "\[fm2\] D2H layers=[0-9]*/11 .*frozen=11/11 nz=[0-9] blk=[0-9]*-[0-9]*of[0-9]* fails=\['")
FM2_NZN=$(gcount "\[fm2\] D2H .*nz=1 blk=")
FM2_NULL=$(gcount "\[fm2\].*blk=0-[0-9]*of")
FM3_TOT=$(gcount "\[fm3\]")
FM3_CLN=$(gcount "\[fm3\] H2D layers=11/11 views=11/11 n=[0-9]* form=ptrs readback=reg=11/11 slice=11/11 frozen=0/0 nz=[0-9] blk=[0-9]*-[0-9]*of[0-9]* fails=\[\]")
FM3_NZN=$(gcount "\[fm3\] H2D .*nz=1 blk=")
FM3_NULL=$(gcount "\[fm3\].*blk=0-[0-9]*of")
FMCAPN=$(gcount "\[fmcap\]")
FMSKIPN=$(gcount "\[fmskip\]")
FMRTN=$(gcount "\[fmroute\]")
echo "fm_census fm2=$FM2_TOT seam=$FM2_SEAM clean=$FM2_CLN concurrent_writer=$FM2_N3B nz=$FM2_NZN nullblk=$FM2_NULL fm3=$FM3_TOT clean3=$FM3_CLN nz3=$FM3_NZN nullblk3=$FM3_NULL fmcap=$FMCAPN fmskip=$FMSKIPN fmroute=$FMRTN" | tee -a "$D/markers.txt"
if [ "${FM2_TOT:-0}" -ge 1 ] && [ "${FM2_TOT:-0}" = "${FM2_SEAM:-0}" ] && [ "${FM2_SEAM:-0}" = "${FM2_NZN:-0}" ] && [ "${FM2_NULL:-1}" = "0" ] && [ "${FMCAPN:-1}" = "0" ] && [ "$(( ${FM2_CLN:-0} + ${FM2_N3B:-0} ))" = "${FM2_TOT:-0}" ] && [ "${FM2_CLN:-0}" -ge 1 ]; then
  echo "R423_C_FM2_OK (the STORE seam byte-true, ZERO null-block labels: x$FM2_TOT store transfers, every one on the full route + readback form, $FM2_CLN fully clean [layers/views/reg/slice/frozen all 11/11, empty fails] + $FM2_N3B concurrent-writer class [frozen=11/11, banked not gated], every transfer NON-VACUOUS [nz=1 x$FM2_NZN], ZERO null-block labels [$FM2_NULL: no store spanned block 0 -- the label-visible half of the wrong slot plan] -- the stored object rows == the pool rows on every TRUE readback)"
else
  echo "R423_C_FM2: FAIL (lines=$FM2_TOT seam=$FM2_SEAM clean=$FM2_CLN concurrent_writer=$FM2_N3B nz=$FM2_NZN nullblk=$FM2_NULL fmcap=$FMCAPN -- nullblk>0 = a store addressed through the null block [the wrong slot plan LIVE: cross-read the r421 walk gate]; seam<lines = a line off the full route/readback form; clean+concurrent_writer<lines = an unclassified line [a frozen DIVERGENCE = a real store-side scramble: read the fails= entries]; clean=0 = no fully clean store; nz<lines = a vacuous transfer; fmcap>0 = a capture fail: read $D/fm_capture_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${FM3_TOT:-0}" -ge 1 ] && [ "${FM3_TOT:-0}" = "${FM3_CLN:-0}" ] && [ "${FM3_CLN:-0}" = "${FM3_NZN:-0}" ] && [ "${FM3_NULL:-1}" = "0" ]; then
  echo "R423_C_FM3_OK (the LOAD fidelity on the REGISTERED readback: x$FM3_TOT load transfers, ALL byte-true per layer [the registered view + the independent slices 11/11, empty fails] AND every one non-vacuous [nz=1], ZERO null-block labels [$FM3_NULL: no load spanned block 0] -- the written pool rows == the source bytes on every TRUE readback -- THE LIVE XPU PROOF OF STRIDED ADVANCED INDEXING; the slot-plan verdict is the r421 walk gate's, cross-read in the ledger)"
else
  echo "R423_C_FM3: FAIL (lines=$FM3_TOT clean=$FM3_CLN nz=$FM3_NZN nullblk=$FM3_NULL -- nullblk>0 = a load addressed through the null block [the wrong slot plan LIVE: cross-read the r421 walk gate]; clean<lines = a load-side misplacement at the seam on the true readbacks; nz<clean = a vacuous load [block 0 is no stride proof]: read $D/fm_capture_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- THE FMREG GEOMETRY GATE (r420: the registry's once-per-process
# announce -- every [fmreg] line must carry the TRUE pool geometry,
# strides (6893568, 512, 256, 1) [the per-token interleave page
# pitch, NOT the C-contiguous 589,824 the from-ptr reconstruction
# assumed]; a FROMPTR-FAIL/ANNOUNCE-FAIL line is the announce's own
# failure class, gated) ----
FMREG_TOT=$(gcount "\[fmreg\] reg_n=")
FMREG_OK=$(gcount "\[fmreg\] reg_n=[0-9]* shape=(301, 1152, 2, 256) strides=(6893568, 512, 256, 1)")
FMREG_FAILN=$(gcount "\[fmreg\] .*-FAIL")
echo "fmreg_census tot=$FMREG_TOT ok=$FMREG_OK fail=$FMREG_FAILN" | tee -a "$D/markers.txt"
if [ "${FMREG_TOT:-0}" -ge 1 ] && [ "${FMREG_TOT:-0}" = "${FMREG_OK:-0}" ] && [ "${FMREG_FAILN:-1}" = "0" ]; then
  echo "R423_C_FMREG_OK (the registry announce x$FMREG_TOT, every line carrying the TRUE strides (6893568, 512, 256, 1) -- the registered views ARE the certified page views, never from-ptr reconstructions)"
else
  echo "R423_C_FMREG: FAIL (fmreg lines=${FMREG_TOT:-0} true-stride=${FMREG_OK:-0} fail=${FMREG_FAILN:-NA} -- the registry geometry diverged or the announce failed: read $D/fm_capture_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- THE UNREGISTERED-FALLBACK ABSENCE GATE (r420: the r418 fix's
# loud C-contiguous fallback [the shadow's once-only line] + the
# overlay's readback gap marker [UNREG-READBACK in a fails list] --
# on the live path EVERY pool pointer must carry a REGISTERED page
# view [the detector publishes them at discover]; any fallback line
# = a pointer the registry never saw = the misaddressing class LIVE
# = RED) ----
UNREG_C=$(gcount "UNREGISTERED pool ptr")
UNREGV_C=$(gcount "UNREG-READBACK")
echo "unreg_census shadow_fallback=$UNREG_C readback_gap=$UNREGV_C" | tee -a "$D/markers.txt"
if [ "${UNREG_C:-1}" = "0" ] && [ "${UNREGV_C:-1}" = "0" ]; then
  echo "R423_C_UNREGISTERED_QUIET (zero unregistered-pool-ptr fallbacks + zero readback gaps -- every live pool pointer carried a REGISTERED page view: the r418 registry publish covered the whole live path)"
else
  echo "R423_C_UNREGISTERED: FAIL (shadow_fallback=${UNREG_C:-NA} readback_gap=${UNREGV_C:-NA} -- a pool pointer reached the transfer UNREGISTERED: the loud C-contiguous fallback fired [byte-true only on a per-layer-contiguous pool -- NOT this pool] or the probe's own readback hit a registry miss; read $D/fm_capture_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- THE MTP ACCEPTANCE DISCRIMINATOR GATE (r420 NEW; re-told r423: the
# marks bound the windows inside churn_cell; the class is a DECISION
# POINT cross-read against the slot-plan verdict -- RECOVERED = the
# loaded path restored the draft's acceptance on this leg [the r420
# 0-of-1536 collapse did not reproduce -- CONSISTENT with the
# wrong-slot-plan cause, ONE leg, never a proof of it]; DEGENERATE = the
# collapse persists [a correct walk + DEGENERATE = a NEW class beyond the
# slot plan, the load path breaking the draft by another mechanism --
# the next hunt's input; a wrong walk = the fix never engaged live];
# UNRESOLVED = thin windows, never green over thin evidence) ----
MTPCLS=$(mtp_class "$D/spec_win_p1.txt" "$D/spec_win_p2.txt" "$(( ${MTP_E1:-0} - ${MTP_S1:-0} ))" "$(( ${MTP_E2:-0} - ${MTP_S2:-0} ))" 2>&1 | tail -1)
printf '%s\n' "$MTPCLS" | tee -a "$D/markers.txt" >/dev/null
MTP_CLS_C=$(printf '%s\n' "$MTPCLS" | grep -o "class=[A-Z]*$" || true)
case "$MTP_CLS_C" in
  "class=RECOVERED")
    echo "R423_C_MTPACC_OK (the loaded path RESTORED the draft acceptance with the walk fix engaged -- the r420 0-of-1536 collapse did not reproduce on this leg [consistent with the wrong-slot-plan cause; ONE leg, cross-read the r421 walk gate]; $MTPCLS)"
    ;;
  "class=DEGENERATE")
    echo "R423_C_MTPACC: FAIL (the acceptance collapse PERSISTED over the corrected slot plan -- cross-read the r421 gates: a correct walk + DEGENERATE = a NEW class [the load path breaking the draft by a mechanism beyond the slot plan -- the next hunt's input]; a wrong walk = the fix never engaged live; $MTPCLS)"; GATE_FAIL=$((GATE_FAIL+1))
    ;;
  *)
    echo "R423_C_MTPACC: FAIL (the windows are too thin to discriminate -- never green over thin evidence; $MTPCLS)"; GATE_FAIL=$((GATE_FAIL+1))
    ;;
esac
# ---- THE HYPOTHESIS LEDGER (r423: the r421 wrong-slot-plan fix at the
# live seam -- each verdict DERIVED from this leg's own counts -- the
# bank's primary record; the docs re-tell reads it verbatim) ----
SPFIX=0
if [ "${R421_WALK_EC:-0}" = "1" ] && [ "${R421_WALK:-0}" = "1" ] && [ "${FM2_NULL:-1}" = "0" ] && [ "${FM3_NULL:-1}" = "0" ] && [ "${FM2_NZN:-0}" = "${FM2_TOT:-x}" ] && [ "${FM2_TOT:-0}" -ge 1 ] && [ "${FM3_TOT:-0}" -ge 1 ]; then
  SPFIX=1
  SPV="FIXED (the scheduler-role walk through the handoff in the EngineCore -- fa_gidx=5, the REAL full-attention table, the selector the slot formula reads -- + ZERO null-block labels across $FM2_TOT store + $FM3_TOT load transfers; a per-event table identity is not observable at the label level -- the outcome verdicts are the cross-read)"
else
  SPV="BROKEN (walk_enginecore=${R421_WALK_EC:-NA} walk=${R421_WALK:-NA} nullblk2=${FM2_NULL:-NA} nullblk3=${FM3_NULL:-NA} nz2=${FM2_NZN:-NA}/${FM2_TOT:-NA} nz3=${FM3_NZN:-NA}/${FM3_TOT:-NA} -- the wrong plan or an unhooked walk: read the r421_census line)"
fi
case "$MTP_CLS_C" in
  "class=RECOVERED")
    MTV="RECOVERED (the loaded pass restored the draft acceptance -- the r420 0-of-1536 collapse did not reproduce on this leg; consistent with the wrong-slot-plan cause, ONE leg)"
    ;;
  "class=DEGENERATE")
    MTV="DEGENERATE (the collapse persists over the corrected plan -- a NEW class beyond the slot plan: the next hunt's input)"
    ;;
  *)
    MTV="UNRESOLVED (thin windows)"
    ;;
esac
if [ "$SPFIX" = "1" ]; then
  HELD_TXT="the p2-SALAD class CLOSED by the r421 fix"
  OPEN_TXT="with the slot plan FIXED the r409b consumer set re-opens on real evidence"
else
  HELD_TXT="held WITHOUT the walk fix engaged -- a run-to-run class, not a proof of the fix [the r420 SALAD did not reproduce]"
  OPEN_TXT="the r420 state can reproduce [the fix never engaged: the slot plan is not corrected]"
fi
case "${PYOUT:-}" in
  *"contract=HELD"*)
    IDV="HELD (p2 coherent + answer-identity + no run-to-cap -- $HELD_TXT)"
    ;;
  *)
    IDV="OPEN (the contract broke or fired partially -- $OPEN_TXT; read the churn_class line)"
    ;;
esac
echo "r423_hypotheses: slot_plan=$SPV | mtp_acceptance=$MTV | identity_contract=$IDV | fm2_postread=clean_${FM2_CLN:-NA}_concurrent_writer_${FM2_N3B:-NA}_of_${FM2_TOT:-NA}" | tee -a "$D/markers.txt"

# ---- THE r43 PRESENCE + FORM/MAP GATES RE-HOMED (r420: cell A's
# post-churn gates excised with the cell -- re-homed to THIS cell's
# own log: the fix chain's ENGAGEMENT proof must fire in the leg's
# ONLY boot, read POST-CHURN where the stores/loads fired [the
# announces fire at the first store inside churn_cell; the overlay
# carries the byte-identical detector prefix so the [r43kvfmt]
# announce is the overlay's own bytes]) ----
KVF_C=$(gcount "\[r43kvfmt\] arc interleaved attn pool")
KVFS_C=$(gcount "strided=True")
KVFF_C=$(gcount "form=dim1rec")
XFERP_C=$(gcount "\[r43xfer\] TWO_HS interleaved branch live")
echo "r43_presence_c kvfmt=$KVF_C strided=$KVFS_C form=$KVFF_C xfer=$XFERP_C" | tee -a "$D/markers.txt"
if [ "${KVF_C:-0}" -ge 1 ] && [ "${KVFS_C:-0}" -ge 1 ]; then
  echo "R423_C_KVFMT_PRESENT_OK (the detector's [r43kvfmt] announce x$KVF_C + the strided=True tail x$KVFS_C in the PROBE cell's own log -- the FA2 pool class ADMITTED through the extended pair-row guard)"
else
  echo "R423_C_KVFMT_PRESENT: FAIL (kvfmt=$KVF_C strided=$KVFS_C -- the announce ABSENT in the probe boot = the fix's detector half never engaged: read the discovery window + the kit-md5 preflight)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${KVFF_C:-0}" -ge 1 ]; then
  echo "R423_C_FORM_PRESENT_OK (the form=dim1rec tail x$KVFF_C -- the ninth-defect fix's canonicalization ENGAGED in the probe cell: the register-time recovery's re-sorted dim-1 form admitted through the _nh1 flag + canonicalized back metadata-only)"
else
  echo "R423_C_FORM_PRESENT: FAIL (form=dim1rec absent -- the r412 canonicalization never engaged on the probe boot; NOTE a form=dim2 tail with the rest green = the AS-HANDED class [this boot's register recovery did NOT re-sort] -- cross-read the banked r394g hand-off record before touching anything)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${XFERP_C:-0}" -ge 1 ]; then
  echo "R423_C_XFER_PRESENT_OK (the shadow's [r43xfer] announce x$XFERP_C in the probe cell -- the fork's byte-true transfer branch FIRED under the wrap: the captures ride a REAL transfer)"
else
  echo "R423_C_XFER_PRESENT: FAIL (zero [r43xfer] lines in the probe boot -- the shadow never fired a transfer: the FM gates would be vacuous; read the transfer window + the [fmwrap] seat census)"; GATE_FAIL=$((GATE_FAIL+1))
fi
SEEDDROP_C=$(gcount "LMC seed mismatch")
if [ "${SEEDDROP_C:-1}" = "0" ]; then
  echo "R423_C_SEEDDROP_QUIET (zero glue drop-warnings under the probe -- the _lmc_seed_write want_idx branch never fired: every retrieved mamba seed written through)"
else
  echo "R423_C_SEEDDROP: FAIL (${SEEDDROP_C:-NA} drop-warning lines -- the ONE soft path the r414 map found: a seed silently dropped, the resume reads unseeded pages = RED; read the drop window + $D/load_event_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
EXTHR_OKV_C=0
EXTHR1_C=$(docker exec $CNAME grep "External prefix cache hit rate" /root/serve_full.log 2>/dev/null | grep -v "External prefix cache hit rate: 0.0%" | head -1 || true)
if [ -n "$EXTHR1_C" ]; then
  EXTHR_OKV_C=1
  echo "R423_C_EXTHR_OK (the external hit rate ticked NON-ZERO under the probe -- the load-side gates NON-VACUOUS: $EXTHR1_C)"
else
  echo "R423_C_EXTHR: FAIL (every External prefix cache hit rate line reads 0.0% -- the false-pass law: no external retrieval engaged, every load gate vacuous = RED; read $D/churn_hitrate.txt + $D/load_event_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- the cell-C seed-guard read (the r407 fix under the probe) ----
SEEDGUARD_C=$(gcount "Mamba seed size")
[ "${SEEDGUARD_C:-1}" = "0" ] \
  && echo "R423_C_SEEDGUARD_QUIET (zero raises under the probe cell too -- the r407 fix green under the overlay)" \
  || { echo "R423_C_SEEDGUARD: FAIL (${SEEDGUARD_C:-NA} raise lines under the probe -- the r394e death class on the FIXED bytes: read the raise window)"; GATE_FAIL=$((GATE_FAIL+1)); }
# the corpus bank (the seam evidence)
docker exec $CNAME grep "\[fm" /root/serve_full.log > "$D/fm_capture_lines.txt" 2>/dev/null || true
echo "fm_captures=$(wc -l < "$D/fm_capture_lines.txt" 2>/dev/null || echo 0)" | tee -a "$D/markers.txt"
docker cp $CNAME:/root/serve_full.log "$D/serveC_final.log" >/dev/null 2>&1 || true
TBC=$(grep -c "Traceback (most recent call last)" "$D/serveC_final.log" 2>/dev/null || true)
TBC=$(echo "${TBC:-0}" | head -1)
[ "$TBC" = "0" ] \
  || { echo "R423_C_TRACEBACK: FAIL ($TBC in the probe cell serve log -- the overlay window)"; GATE_FAIL=$((GATE_FAIL+1)); }
docker rm -f $CNAME >/dev/null 2>&1
free -g > "$D/ram_after_cellC.txt" 2>/dev/null || true
# restore cell A's churn artifacts + globals (the verdict + the
# A/B record read cell A's; cell C's copies stay banked as cellC_*)
for f in churn_pass1.out churn_pass2.out churn_cum.txt churn_hitrate.txt churn_store_lines.txt spec_metrics_churn.txt churn_probe.sha256 load_event_lines.txt; do
  mv "$D/$f" "$D/cellC_$f" 2>/dev/null || true
  mv "$D/cellA_$f" "$D/$f" 2>/dev/null || true
done
[ -d "$D/churn" ] && mv "$D/churn" "$D/cellC_churn" 2>/dev/null || true
[ -d "$D/cellA_churn" ] && mv "$D/cellA_churn" "$D/churn" 2>/dev/null || true
CHURN_CUM=$CHURN_CUM_A; STORES1=$STORES1_A; LOADS0=$LOADS0_A; LOADS2=$LOADS2_A
echo "cellC_record: fm2=${FM2_CLN:-NA}clean+${FM2_N3B:-NA}concurrent/${FM2_TOT:-NA} fm3=${FM3_CLN:-NA}/${FM3_TOT:-NA} nullblk2=${FM2_NULL:-NA} nullblk3=${FM3_NULL:-NA} fmwrap=$FMW loads_c=${LOADS2_C:-NA} churn_cum_c=${CHURN_CUM_C:-NA} (the seam-fidelity cross-check record)" | tee -a "$D/markers.txt"


# ---- the RAM-budget gate ----
dmesg 2>/dev/null | awk -v t0="$KM" \
  '{ s = $1; gsub(/[][]/, "", s); if ((s + 0) >= (t0 + 0)) print }' \
  | grep -iE "out of memory|oom-kill|oom_reaper|killed process" \
  > "$D/oom_scan.txt" || true
OOMN=$(wc -l < "$D/oom_scan.txt")
echo "oom_lines=$OOMN" >> "$D/markers.txt" 2>/dev/null || true
echo "RAM: oom_lines=$OOMN"
if [ "$OOMN" = "0" ]; then
  echo "R423_RAM_OK (zero oom/kill lines at/after the leg mark)"
else
  echo "R423_RAM: FAIL ($OOMN oom/kill lines)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- kernel health ----
if khealth "$D" "$KM" "lmc_cellc"; then
  echo "R423_KHEALTH_OK"
else
  echo "R423_KHEALTH: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- verdict (the EXIT trap restores W14 -- r262 blocks until healthy) ----
if [ "$GATE_FAIL" = "0" ]; then
  echo "R423_LMC_VERDICT GREEN GATE_FAIL=0 CELLC=fm2_${FM2_CLN:-NA}clean+${FM2_N3B:-NA}concurrent_of_${FM2_TOT:-NA}_seam_${FM2_SEAM:-NA}_nz_${FM2_NZN:-NA}_null_${FM2_NULL:-NA}_fm3_${FM3_CLN:-NA}/${FM3_TOT:-NA}_null3_${FM3_NULL:-NA}_r421_hook_${R421_HOOK:-NA}_wrap_${R421_WRAP:-NA}_walk_${R421_WALK:-NA}_ec_${R421_WALK_EC:-NA}_hmok_${R421_HM_OK:-NA}_idx11_${R421_IDX11:-NA}_reg=${FMREG_TOT:-NA}_unreg=${UNREG_C:-NA}_mtp=${MTP_CLS_C:-NA}_seat_instance_${FMW:-NA}_module_${FMSM:-NA}_pending_${FMSP:-NA} loads_c=${LOADS2_C:-NA}_churn_cum_c=${CHURN_CUM_C:-NA}_churn_target=${CHURN_TARGET:-NA}_pool_c=${TOKC:-NA} KVFMT_C=${KVF_C:-NA}_STRIDED_C=${KVFS_C:-NA}_FORM_C=${KVFF_C:-NA}_XFER_C=${XFERP_C:-NA} SEEDDROP_C=${SEEDDROP_C:-NA}_EXTHR_C=${EXTHR_OKV_C:-NA}_SEEDGUARD_C=${SEEDGUARD_C:-NA} $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R423_NEXT: the GREEN close-out through THE GATED LANDING TOOL (pull, bank, VERDICT + SHA256SUMS + born-redaction [the serve log carries the address classes -- the STAGED leak_sweep re-run is the arbiter] + the bank-time two-reader recounts over r421_boot_lines.txt / r421_lines.txt / fm_capture_lines.txt + the docs re-tells with the span law + the freeze chain) -- THE RE-LEG'S DELIVERABLES: THE r421 FIX PROVEN AT THE LIVE SEAM (the hook armed + the walk source=handoff fa_gidx=5 fa_gidxs=[5] idx_layers=11 exactly once in the EngineCore + six absences + ZERO null-block labels + the FM2/FM3 transfers byte-true on the registered view, the independent slices, the frozen pre-transfer snapshot, every transfer non-vacuous) + THE r423_hypotheses VERDICTS (the slot plan / the MTP acceptance / the identity contract -- a RED outcome verdict over a FIXED plan is the honest result, the next hunt's input) -- then r424: the dense qwen3.8 + gemma walk-line gate on p74t (the hook attaches on EVERY model -- never assumed), then the frozen-snapshot compare, then the EXTHR window-accounting capture point + the MIX1 CPU-LRU class, then the per-lane LMC matrix (fp8/mxfp8/mxfp4/mxk8v4), then the dense qwen3.8 churn-cell load proof, then the NEW gemma LMC leg, then the multimodal + compile-lane rungs, P7.8 the faces battery (the pre-upgrade baseline), P8 the v0.33.0 base upgrade (P8.0-P8.6), P7.8b the professionalization sweep, P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE), P7.10 the docs-currency final phase (the LAST phase)"
else
  echo "R423_LMC_VERDICT RED GATE_FAIL=$GATE_FAIL CELLC=fm2_${FM2_CLN:-NA}clean+${FM2_N3B:-NA}concurrent_of_${FM2_TOT:-NA}_seam_${FM2_SEAM:-NA}_nz_${FM2_NZN:-NA}_null_${FM2_NULL:-NA}_fm3_${FM3_CLN:-NA}/${FM3_TOT:-NA}_null3_${FM3_NULL:-NA}_r421_hook_${R421_HOOK:-NA}_wrap_${R421_WRAP:-NA}_walk_${R421_WALK:-NA}_ec_${R421_WALK_EC:-NA}_hmok_${R421_HM_OK:-NA}_idx11_${R421_IDX11:-NA}_reg=${FMREG_TOT:-NA}_unreg=${UNREG_C:-NA}_mtp=${MTP_CLS_C:-NA}_seat_instance_${FMW:-NA}_module_${FMSM:-NA}_pending_${FMSP:-NA} loads_c=${LOADS2_C:-NA} KVFMT_C=${KVF_C:-NA}_FORM_C=${KVFF_C:-NA}_XFER_C=${XFERP_C:-NA} SEEDDROP_C=${SEEDDROP_C:-NA}_EXTHR_C=${EXTHR_OKV_C:-NA} $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R423_NEXT: read the corpora FIRST -- $D/probeproof.txt [the preflight proof] + $D/markers.txt [the r421_boot_census + fmwrap_seat + r421_census + fm_census + fmreg_census + unreg_census + the mtp marks + the discriminator line + the r423_hypotheses ledger + the r43_presence_c record + the cellC_record] + $D/r421_boot_lines.txt + $D/r421_lines.txt + $D/fm_capture_lines.txt + $D/serveC_final.log + $D/spec_win_p1.txt + $D/spec_win_p2.txt + $D/churn_pass1.out + $D/churn_pass2.out + $D/load_event_lines.txt + $D/bootC.txt -- the honest decomposition: a PROBEPROOF REFUSAL = the shipped bytes (fix + re-ship, no boot happened); the R421HOOK FAIL = the r421 hook never armed (zero lines = the _WHEEL_HOOKS entry or the hook file absent [the kit-md5 preflight names which]; a FAILED line = the patch raised at install); the R421WALK FAIL = the scheduler-role walk is not the handoff form exactly once in the EngineCore (source_fallback>0 or the pre-fix hybrid shape = the WRONG-SLOT-PLAN CLASS LIVE; total 0 = no scheduler-role walk line; total>1 = more than one scheduler-role init); the R421QUIET FAIL = a pre-fix class fired (the fail-loud raise BLOCKED the boot on the unhooked flatten -- read the traceback); a null-block label with the walk gate green = the plan is right and a transfer still addressed block 0 (a NEW class: read the line's blk= span against the r421 replay's labels); the FMWRAP seat FAIL with module>0 = the class-delegate window (the e01 re-pin ABSENT); pending>0 = the shadow never landed; the FM2/FM3 FAIL = the seam itself on the TRUE readbacks (seam<lines = a line off the full route/readback form; clean+concurrent_writer<lines = a frozen DIVERGENCE = a real store-side scramble; nz<lines = a vacuous transfer; nullblk>0 = the wrong slot plan; read the fails= entries); the FMREG FAIL = the registry geometry or the announce class; the UNREGISTERED FAIL = the loud fallback FIRED (a pool ptr the registry never saw -- the C-contiguous class LIVE = RED); the MTPACC DEGENERATE with the plan FIXED = a NEW class (the load path breaks the draft by a mechanism beyond the slot plan); MTPACC UNRESOLVED = thin windows (never green); the CHURNSCORE RED with the plan FIXED = the r409b consumer set re-opens on real evidence (the identity contract is the decision point); the CHURNSCORE green = the p2-SALAD class CLOSED by the r421 fix; the KVFMT/FORM/XFER presence FAIL = the fix never engaged (read the kit-md5 preflight); the SEEDDROP/SEEDGUARD/EXTHR/ traceback/RAM/KHEALTH classes carry the r394i capture points; a boot death = the overlay/mount class or the r421 fail-loud raise (the preflight md5 + the knob + the serve traceback), fix, re-leg (the honest record; the capture points name the class)"
fi
