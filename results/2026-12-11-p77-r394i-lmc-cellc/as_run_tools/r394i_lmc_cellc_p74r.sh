#!/bin/bash
# r394i_lmc_cellc_p74r.sh -- THE P7.7b CELL-C FM2/FM3 LIVE SEAM PROOF
# (THE SEAT-FIXED RE-LEG) on the p74r CONVERGED IMAGE (the r413 build:
# p74q + the 1-FILE lmcint kit overlay of the 166e69b8 content commit
# [PR #398, the r412 fix] -- the image bytes IDENTICAL to the r394h
# leg's; no image change this leg).
#
# THE STORY: the r394h leg convicted C_FM2/C_FM3 as a PROBE-SEAT
# DEFECT, not a seam verdict: the stock caller invokes
# device_ops.multi_layer_kv_transfer -- the DeviceOps INSTANCE
# attribute -- which the fork's own e01 wheel patch re-pins at
# ensure_native (setattr(self, _op, getattr(torch_ops, _op))); the
# r394h probe wrapped the torch_ops MODULE attribute the live call
# never reads: [fmwrap] installed shadow=True x3 with ZERO [fm2]/
# [fm3] captures while [r43xfer] x2 + loads x2 proved the shadow
# transfers RAN. The r414 offline zero-capture law ("no capture =
# no transfer") does NOT transfer to the live path (the offline
# proof called through the module attr). The r416 overlay is the
# SEAT-FIXED probe: the INSTANCE-dict discriminator (never a bare
# getattr -- the class-delegate fallback would nest the funnel into
# itself), the module seat for the class-delegate window, the
# pending wrap over the twohs _install, and the idempotence mark
# moved to the WRAPPER at def time. THIS leg re-runs cell C with the
# r416 overlay mounted -- the LIVE store/load byte-fidelity verdict
# the r394h honest RED could not deliver.
#
# THE SCOPE LAW (cells A/B NOT re-run -- the improvement-convergence
# law): a re-leg measures the DELTA. The r394h leg banked cells A/B
# on THIS SAME IMAGE (results/2026-12-11-p77-r394h-lmc-releg): cell
# B (the LMC-off control) FULLY GREEN end-to-end per the 2026-12-10
# compare-test law; cell A's p2-SALAD consumer class + the EXTHR
# 10s-window artifact + the MIX1 CPU-LRU class recorded honestly
# OPEN (three separate hunts, none probe-seat-dependent). The
# r394i leg's deliverable is THE SEAM: the FM2/FM3 captures at the
# fixed seat. Cells A/B carry no probe seat -- re-running them
# re-banks nothing new and costs two boots; this runner derives
# from the r394h as-run with cells A/B excised (the derivation
# diff banks the excision) and every carried byte proven.
#
# THE EXPECTED HONEST SHAPE: RED on the churn-cell score gate is
# the KNOWN-OPEN p2-SALAD consumer class re-firing (the probe adds
# capture, never behavior -- the class cannot move on this leg; its
# fresh captures under the probe are the p2-SALAD hunt's input).
# GREEN expected on: the FMWRAP SEAT gate ([fmwrap] installed
# seat=instance shadow=True), the FM2/FM3 fidelity gates (per-layer
# byte-true, zero capture fails), the r43 presence gates re-homed
# to the probe cell's own log, the map gates, the seed guard, the
# traceback scan, RAM + kernel health + the W14 restore.
#
# THE CAPTURE POINTS (one per failure mode): the seat classes ->
# the fmwrap_seat census (module>0 = the class-delegate window
# [the e01 re-pin absent]; pending>0 = the shadow never landed;
# PROBE-FAIL = the mount/import class); the seam scramble class ->
# the [fm2]/[fm3] per-layer eq + fails entries; the
# probe-instrument class -> the [fmcap] capture-fail lines
# (gated); the fix-never-engaged class -> the [r43kvfmt]/
# [r43xfer] presence gates (this cell's own log); the glue soft
# path -> the SEEDDROP gate; the false-pass class -> the EXTHR
# gate; the churn-target class -> the pool_c read + the pool*5/4
# re-derivation (re-homed from the excised cell A).
#
# THE HONEST VERDICT LAW: every FAIL is an honest recorded RED with
# its capture point naming the class (read the gate text: it names
# its own window). The churn_cell function is carried VERBATIM from
# r394h: its internal gate echoes keep the _A_-tagged convention
# (cosmetic at a single call site -- the r394h carried-convention
# record; the attribution is the call position).
#
# Gates (GATE_FAIL is a count; R394I_LMC_VERDICT GREEN = zero):
#   R394I_MANIFEST_OK     the p74r manifest quintet (fork_sha
#                         166e69b8 / built_by=r413 / p74q parent
#                         5b724a4f / p74p grandparent c95a9744 /
#                         p74o great-grandparent 6281109a) + the
#                         installed FORM pins + THE LMC KIT SET (the
#                         r410 adapter md5 1c4ae5e9 + the r412
#                         detector md5 ed68d379 + the unchanged HMA
#                         connector -- the stale-image refusal)
#   R394I_SERVESCRIPT_OK  the rig's r386 build (c02fa7a2) + the
#                         passthrough FORM byte-checked + the r383
#                         backup on disk
#   R394I_NLAYERS/MTPCFG/FACOUNT/PLESTORE_OK   the staged-checkpoint
#                         preflight
#   R394I_OVERLAY_OK      the cell-C probe kit preflight (the r416
#                         SEAT-FIXED overlay at its derivation md5
#                         eb7a5415, in place at
#                         $R/r394i/ before the boot: the committed
#                         detector bytes + the appended seat-fixed
#                         capture block)
#   R394I_C_BOOT/IDENTITY the probe boot health + served identity
#   R394I_C_FMWRAP_OK     the wrap installed at THE INSTANCE SEAT
#                         over the r43 shadow (seat=instance
#                         shadow=True) + the fmwrap_seat census
#                         banked
#   R394I_C_FM2/FM3       every store transfer [fm2 D2H] and every
#                         load transfer [fm3 H2D] byte-true per
#                         layer (layers=11/11 views=11/11, zero
#                         capture fails) -- THE LEG'S DELIVERABLE
#   R394I_C_KVFMT/FORM/XFER_PRESENT_OK   the fix chain's engagement
#                         on the PROBE CELL'S OWN LOG (read
#                         POST-CHURN: [r43kvfmt] arc interleaved
#                         attn pool + strided=True + form=dim1rec +
#                         [r43xfer] TWO_HS interleaved branch live)
#   R394I_C_SEEDDROP_QUIET / R394I_C_EXTHR_OK   the r414 map gates
#                         re-homed (the glue drop-warning ABSENT +
#                         the external hit rate NON-ZERO)
#   R394I_C_SEEDGUARD_QUIET   zero Mamba-seed-size raises
#   R394I_C_TRACEBACK     zero tracebacks in the probe serve log
#   the churn-cell gates  carried VERBATIM (CHURN1/CHURN2/NAN/
#                         CHURNSTORE/LOADVACUITY/CHURNLOAD/LOADEQ/
#                         CHURNSCORE under the _A_-tagged convention)
#   R394I_RAM_OK/KHEALTH  zero oom/kill + zero kernel-fault dmesg
#   R394I_W14_RESTORE_OK  the trap restore reached HEALTH_OK/GEN_OK
#                         or ALREADY_HEALTHY
# Banked evidence (no gate): the LMC window bytes, the load-event
# lines, the churn corpus arithmetic + the hit-rate lines, the fm
# capture lines, the capture windows, the memory lines, the full
# serve log docker-cp'd, the pool_c read, the seat census.
#
# THE HONEST-RISKS NOTE (the r388 protocol): a cell-C boot death =
# the overlay/mount class (the preflight md5 gates the overlay
# bytes; the knob gates the bind -- read bootC.txt; the overlay
# derives from the COMMITTED detector bytes, so a death here is
# never the image). The FMWRAP seat FAIL classes are named by the
# census. A [fmcap] line = the probe's own failure class (gated);
# zero [fm2]/[fm3] with the seat green = NO TRANSFER RAN (the r414
# zero-capture law -- never a broken probe once the seat is
# proven). The FM2/FM3 FAIL with fails= entries = a REAL byte
# divergence at the seam: read the fails= lines, compare the r414
# offline proof (17/17 -- a live divergence here names a class the
# offline proof's environment could not reach). If the load never
# fires in pass 2: the churn-target arithmetic (pool_c read) or
# the external path. Every failure is an honest recorded RED,
# never a gate fudge.
#
# W14 discipline: docker stop radiance-test before the leg (it owns
# host port 8000); the EXIT trap restores W14 via the CLEAN recipe
# (r262_w14_restore.sh). Foreign containers (radiance-test,
# vxk-arc3-builder, litellm-proxy) are never killed.
#
# Launch (ship + launch in SEPARATE ssh calls, md5-verified;
# pre-mkdir the log dir BEFORE the launch):
#   local:  scp tools/ar/r416_overlays/r416_probe_det.py <rig>:/root/build/r394i/
#   local:  scp tools/ar/r394i_lmc_cellc_p74r.sh <rig>:/root/build/
#           (each ship + the launch NEVER one ssh call -- the
#            ssh-ship-race law; md5 verify both sides)
#   ssh rig: md5sum /root/build/r394i/r416_probe_det.py  # eb7a5415...
#   ssh rig: md5sum /root/build/r394i_lmc_cellc_p74r.sh   # == the
#             local md5; and /root/build/serve_arc_b70.sh == c02fa7a2
#   ssh rig: mkdir -p /root/build/r394i /root/build/p77_r394i_lmc_cellc
#   ssh rig: nohup setsid bash /root/build/r394i_lmc_cellc_p74r.sh \
#     > /root/build/p77_r394i_lmc_cellc/leg.log 2>&1 &
set -uo pipefail
R=/root/build
IMG=vllm-arc:v0.30.0-b70-p74r
CNAME=arc-p74r
MODELM=/models/qwen4-35b-a3b-fp8
SERVED=qwen4-35b-a3b-fp8
PLE=/pleoffload_q4a3b
CACHE_GB=15
D=$R/p77_r394i_lmc_cellc
GATE_FAIL=0
SERVE_MD5=c02fa7a2ea0b999eb6c74b3316e53ecc   # the rig's r386 build
                      # (the r372 repo form + the r383 rig-side delta +
                      # the default-identical IEXP_W13B passthrough) --
                      # VERIFIED IN PLACE, never re-shipped
SERVE_BAK_MD5=3039353f870d7912c489d1ee00357833  # the r383 backup
PASS_FORM='${IEXP_W13B:+export IEXP_W13B=${IEXP_W13B};}'
PIN=166e69b8f10557c14e3796fff67d6f8352dff0e8      # p74r (the r413 build)
PARENT=5b724a4fdef693300955621df4530ac93311d148   # p74q
GRAND=c95a9744eddb61184c7d3530bd8e1e24491ee8a5   # p74p
GREAT=6281109abd73a764179be7429bb4136c20d39298   # p74o
KIT_MD5=1c4ae5e92f6179db074c93952d89a869         # the CONVERGED kit adapter (r393+r396+r398+r400+r402+r405+r407+r410)
DET_MD5=ed68d3793e481417bd5cfd8977b88169         # the r412 kit detector (the BOTH-positions guard + the dim1rec canonicalization + the form= announce)
HMA_MD5=8348b5bbf3d1ea1d318594d2e7740ccf          # the unchanged HMA connector
OVERLAY_DET=$R/r394i/r416_probe_det.py  # the cell-C FM2/FM3
                        # probe overlay (the committed detector
                        # bytes + the appended capture block;
                        # container-layer bind, the image bytes
                        # never touched)
OVERLAY_DET_MD5=eb7a54157215e5c90bc9b72cd5237bbe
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
    || { echo "R394I_A_WARMREQ: FAIL (the warm re-send returned nothing -- read $CD/probe_warm.out)"; GATE_FAIL=$((GATE_FAIL+1)); return; }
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
    echo "R394I_A_WARMREHIT_OK (the warm re-send BYTE-IDENTICAL to the cold Paris generation -- the native cache-hit path changes NOTHING; the N2/N4-class integrity law)"
  else
    echo "R394I_A_WARMREHIT: FAIL (the warm re-send diverged from the cold Paris generation: cold='$P1' warm='$P2' -- the cache path CORRUPTED the outputs = RED; read $CD/probe_warm.out)"; GATE_FAIL=$((GATE_FAIL+1))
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

churn_cell() {  # THE CHURN-CELL GATE: pass 1 (native + store) ->
  # CHURN (LRU eviction) -> pass 2 (THE LOAD FIRES + byte-identity)
  local cum=0
  local pt=0
  local i=0
  local t0=0
  local P1C=""
  local P2C=""
  build_churn_corpus "$D/churn"
  echo "R394I_CHURN_BEGIN (target=$CHURN_TARGET tokens vs pool=${TOKC:-NA} -- the LRU eviction arithmetic; corpus=$CHURN_CORPUS_N prompts)"
  # PASS 1 -- the long probe through the NATIVE path (fresh: no cache
  # anywhere; the store events fire on completion)
  churn_probe_pass CHURN1 "$D/churn_pass1.out"
  grep -q "^CHURN1_OK" "$D/churn_pass1.out" \
    || { echo "R394I_A_CHURN1: FAIL (pass 1 returned nothing -- read $D/churn_pass1.out)"; GATE_FAIL=$((GATE_FAIL+1)); CHURN_CUM=$cum; return; }
  grep -qE "LP_NAN [1-9]" "$D/churn_pass1.out" \
    && { echo "R394I_A_CHURN1_NAN: FAIL (nan logprobs on the native-path probe)"; GATE_FAIL=$((GATE_FAIL+1)); }
  sleep 20   # the lag-path store flush (off-thread) completes
  STORES1=$(gcount "Stored .* out of total .* tokens")
  echo "churn_pass1_store_lines=$STORES1 (expect >= 1: the probe's prefix chunks stored to the CPU tier)" | tee -a "$D/markers.txt"
  [ "${STORES1:-0}" -ge 1 ] \
    && echo "R394I_A_CHURNSTORE_OK (the STORE events fired x$STORES1 -- the lag-path capture + the mamba -> idx -> attn flush replay through the repaired walk)" \
    || { echo "R394I_A_CHURNSTORE: FAIL (no store events for the probe -- the store set never captured; read the serve log store window)"; GATE_FAIL=$((GATE_FAIL+1)); }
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
    && echo "R394I_A_LOADVACUITY_OK (ZERO load events through the whole native phase -- the instrument is not vacuous; it fires ONLY when the external path actually serves)" \
    || { echo "R394I_A_LOADVACUITY: FAIL ($LOADS0 load events before pass 2 -- the instrument fired outside the LMC path; read the lines)"; GATE_FAIL=$((GATE_FAIL+1)); }
  # PASS 2 -- the SAME probe: the native blocks evicted -> local hit 0,
  # the LMC external lookup full -> THE LOAD FIRES
  churn_probe_pass CHURN2 "$D/churn_pass2.out"
  grep -q "^CHURN2_OK" "$D/churn_pass2.out" \
    || { echo "R394I_A_CHURN2: FAIL (pass 2 returned nothing -- read $D/churn_pass2.out)"; GATE_FAIL=$((GATE_FAIL+1)); CHURN_CUM=$cum; return; }
  grep -qE "LP_NAN [1-9]" "$D/churn_pass2.out" \
    && { echo "R394I_A_CHURN2_NAN: FAIL (nan logprobs on the LMC-loaded probe -- the loaded rows corrupted the path)"; GATE_FAIL=$((GATE_FAIL+1)); }
  docker exec $CNAME grep -n "LMCache load event: req=" /root/serve_full.log > "$D/load_event_lines.txt" 2>/dev/null || true
  cat "$D/load_event_lines.txt"
  LOADS2=$(wc -l < "$D/load_event_lines.txt")
  echo "load_events_after_pass2=$LOADS2 (expect >= 1 -- the retrieval must fire AND the workers survive it)" | tee -a "$D/markers.txt"
  [ "${LOADS2:-0}" -ge 1 ] \
    && echo "R394I_A_CHURNLOAD_OK (THE LOAD FIRED x$LOADS2 -- the churn cell's non-vacuity proof: the probe served from the LMC store AND the workers SURVIVED the load -- the r394e death site passed, the seventh defect closed live; the r388b vacuity era CLOSED)" \
    || { echo "R394I_A_CHURNLOAD: FAIL (the load never fired: cum=$cum vs pool=${TOKC:-NA} -- either the eviction fell short [honest: record + raise the churn target] or the external path broke; read $D/churn_cum.txt + the serve log)"; GATE_FAIL=$((GATE_FAIL+1)); }
  # the load-event equality law (the lockstep invariant's observable:
  # every fired line carries idx == attn -- the kit raises on mismatch,
  # so a fired mismatched line would be a contradiction)
  MISM=$(sed 's/.*attn=\([0-9][0-9]*\) idx=\([0-9][0-9]*\).*/\1 \2/' "$D/load_event_lines.txt" 2>/dev/null | awk '$1 != $2' | wc -l)
  [ "${MISM:-0}" = "0" ] \
    && echo "R394I_A_LOADEQ_OK (every fired load event carries idx == attn -- the lockstep store/retrieve invariant held)" \
    || { echo "R394I_A_LOADEQ: FAIL ($MISM mismatched load-event lines)"; GATE_FAIL=$((GATE_FAIL+1)); }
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
      echo "R394I_A_CHURNSCORE_OK (the CALIBRATED identity contract held: both records coherent by the script-class bands + answer-identity + no salad run-to-cap -- the loaded attn+idx+mamba rows preserved the ANSWER through the external path; the calibration line banked in markers.txt; the KNOWN ANSWER figures banked as secondary evidence)"
      ;;
    *)
      echo "R394I_A_CHURNSCORE: FAIL (the calibrated contract broke: read the churn_class line in markers.txt -- a SALAD class on p2 [or p1: the base itself, cross-read cell B per the 2026-12-10 compare-test law] or an answer split or the 512 cap = the eighth defect's residue or a NEW class = RED)"; GATE_FAIL=$((GATE_FAIL+1))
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
    echo "R394I_MIXARM_SKIPPED (no pass-1 native record -- the churn cell already recorded its failure; the mixed arm has no baseline)" | tee -a "$D/markers.txt"
    return
  fi
  build_churn_corpus2 "$D/churn2"
  docker exec $CNAME grep -n "LMCache load event: req=" /root/serve_full.log > "$D/load_event_all.txt" 2>/dev/null || true
  MIXBASE=$(wc -l < "$D/load_event_all.txt" 2>/dev/null || echo 0)
  echo "R394I_MIX_BEGIN (mix_base_loads=$MIXBASE target=$CHURN_TARGET tokens -- evicts the probe's pass-2-loaded GPU blocks; corpus2=110 fresh-seed prompts; the probe's CPU chunks LRU-fresh from pass 2's pinned lookup)" | tee -a "$D/markers.txt"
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
    || { echo "R394I_A_MIX1: FAIL (the strict-prefix probe returned nothing -- read $D/mix1_pass.out)"; GATE_FAIL=$((GATE_FAIL+1)); return; }
  grep -qE "LP_NAN [1-9]" "$D/mix1_pass.out" \
    && { echo "R394I_A_MIX1_NAN: FAIL (nan logprobs on the prefix probe)"; GATE_FAIL=$((GATE_FAIL+1)); }
  docker exec $CNAME grep -n "LMCache load event: req=" /root/serve_full.log > "$D/load_event_all.txt" 2>/dev/null || true
  MIXTOT=$(wc -l < "$D/load_event_all.txt" 2>/dev/null || echo 0)
  MIX1_LOADS=$(( MIXTOT - MIXBASE ))
  echo "mix1_load_events=$MIX1_LOADS (expect >= 1: the prefix's external load -- the shallow layer)" | tee -a "$D/markers.txt"
  [ "${MIX1_LOADS:-0}" -ge 1 ] \
    && echo "R394I_A_MIX1LOAD_OK (MIX1's external load fired x$MIX1_LOADS -- the strict prefix served from the LMC store)" \
    || { echo "R394I_A_MIX1LOAD: FAIL (0 loads for MIX1 -- the probe's CPU chunks evicted under the mix-churn [the CPU-LRU class: the refresh derivation broke] OR the local layer swallowed the prefix [the N-class blocks not evicted]); read $D/mix_churn_cum.txt + $D/load_event_all.txt"; GATE_FAIL=$((GATE_FAIL+1)); return; }
  # MIX2 -- the FULL probe: local = MIX1's block-aligned resident span,
  # external = the DEEPER TAIL -> THE MASKED MIXED ASSEMBLY
  churn_probe_pass MIX2 "$D/mix2_pass.out" "$D/churn/churn_probe.json"
  grep -q "^MIX2_OK" "$D/mix2_pass.out" \
    || { echo "R394I_A_MIX2: FAIL (the full probe returned nothing -- read $D/mix2_pass.out)"; GATE_FAIL=$((GATE_FAIL+1)); return; }
  grep -qE "LP_NAN [1-9]" "$D/mix2_pass.out" \
    && { echo "R394I_A_MIX2_NAN: FAIL (nan logprobs on the mixed-assembly probe -- the loaded tail corrupted the path)"; GATE_FAIL=$((GATE_FAIL+1)); }
  docker exec $CNAME grep -n "LMCache load event: req=" /root/serve_full.log > "$D/load_event_all.txt" 2>/dev/null || true
  MIXTOT=$(wc -l < "$D/load_event_all.txt" 2>/dev/null || echo 0)
  MIX2_LOADS=$(( MIXTOT - MIXBASE - MIX1_LOADS ))
  echo "mix2_load_events=$MIX2_LOADS (expect >= 1: the DEEPER TAIL from the LMC store -- the mixed assembly)" | tee -a "$D/markers.txt"
  [ "${MIX2_LOADS:-0}" -ge 1 ] \
    && echo "R394I_A_MIX2LOAD_OK (MIX2's tail load fired x$MIX2_LOADS -- LOCAL + EXTERNAL in one request, the #4247 class probed)" \
    || { echo "R394I_A_MIX2LOAD: FAIL (0 tail loads for MIX2 -- the local layer swallowed the whole external span [joint == local: the mask-depth boundary] OR the store lookup missed; read $D/load_event_all.txt + $D/mix2_pass.out)"; GATE_FAIL=$((GATE_FAIL+1)); return; }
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
    && echo "R394I_A_MIXARITH_OK (the mask-depth law held: pass2_attn=$PASS2_ATTN - mix2_attn=$MIX2_ATTN = $(( PASS2_ATTN - MIX2_ATTN )) ~= mix1_attn=$MIX1_ATTN -- the local layer masked EXACTLY the shallow span, the external landed the deeper tail: THE MIXED ASSEMBLY PROVEN BY TELEMETRY)" \
    || { echo "R394I_A_MIXARITH: FAIL (pass2=$PASS2_ATTN mix2=$MIX2_ATTN mix1=$MIX1_ATTN -- the spans do not decompose; read $D/load_event_all.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }
  # THE EXTRAS=0 CENSUS on every fired line so far (the qwen4 single-
  # attn-group record -- gated here because a NONZERO extras on qwen4
  # would mean the group census changed = a defect, and extras>0 with
  # attn==idx would still pass the equality law -- this is the only
  # place the extras field is censused)
  MIXEXTRA=$(sed -n "1,${MIXTOT}p" "$D/load_event_all.txt" 2>/dev/null | grep -vc "extras=0 " || true)
  [ "${MIXEXTRA:-0}" = "0" ] \
    && echo "R394I_A_MIXEXTRAS_OK (every fired load event carries extras=0 -- the qwen4 single-attn-group record held through the mixed path)" \
    || { echo "R394I_A_MIXEXTRAS: FAIL ($MIXEXTRA fired lines without extras=0 -- qwen4 must carry NO extras engines; the group census changed = read the boot census)"; GATE_FAIL=$((GATE_FAIL+1)); }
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
      echo "R394I_A_MIXSCORE_OK (the CALIBRATED mixed-source contract held: the native anchor + the mixed-assembled record both coherent by the script-class bands + answer-identity + no salad run-to-cap -- the #4247 corruption class closed at the score level on the fork kit; byte + length comparisons banked)"
      ;;
    *)
      echo "R394I_A_MIXSCORE: FAIL (the calibrated mixed-source contract broke: read the mix_class line in markers.txt -- a SALAD class on MIX2 [or the anchor p1: the base itself, cross-read cell B per the 2026-12-10 compare-test law] or an answer split or the 512 cap = the #4247 signature = RED; read $D/mix2_pass.out + $D/load_event_all.txt)"; GATE_FAIL=$((GATE_FAIL+1))
      ;;
  esac
  # the bank evidence (records, never gates): MIX1's full completion +
  # the mix load-event lines + the hit-rate tail
  cp "$D/load_event_all.txt" "$D/mix_load_events.txt" 2>/dev/null || true
  docker exec $CNAME grep -n "Prefix cache hit rate" /root/serve_full.log | tail -6 > "$D/mix_hitrate.txt" 2>/dev/null || true
  MIX_CUM=$cum
}

# ---- preflight ----
echo "R394I_LMC_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG cellC=$MODELM+ARC_SPEC=3+ARC_SPEC_INDEX_SHARE=1+IEXP_W13B=1+ARC_GRAPH=1+ARC_LMC=1+ARC_PD_LMCDIAG_DET(the-r416-SEAT-FIXED-probe:instance-attr-wrap) kv=fp8_e4m3 idx=fp8 bank=$D (the r394i CELL-C RE-LEG: THE LIVE STORE/LOAD BYTE-FIDELITY VERDICT -- cells A/B NOT re-run: their verdicts are banked on THIS image at r394h [cell B fully green; cell A's p2-SALAD/EXTHR-window/MIX1 classes honestly open]; this leg's deliverable = the FM2/FM3 captures at the FIXED seat + the fix-chain presence gates re-homed to the probe cell's own log; the honest expected shape: the churn-cell score gate RE-FIRES the KNOWN-OPEN p2-SALAD consumer class [the probe adds capture never behavior -- the class cannot move here; its captures steer the NEXT hunt], every OTHER gate green)"
KM=$(kmark); echo "kernel_mark=$KM"
free -g > "$D/ram_before.txt" 2>/dev/null || true

docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74r_fork_sha=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74r_fork_sha=$PIN" \
  || { echo "R394I_MANIFEST_STALE (no p74r_fork_sha=$PIN -- not the r413 build)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74r_built_by=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74r_built_by=r413" \
  || { echo "R394I_NOT_THE_R413_BUILD"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74r_parent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74r_parent=p74q_fork_sha=$PARENT" \
  || { echo "R394I_PARENT_PIN_MISMATCH (need the p74q parent pin 5b724a4f)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74r_grandparent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74r_grandparent=p74p_fork_sha=$GRAND" \
  || { echo "R394I_GRANDPARENT_PIN_MISMATCH (need the p74p grandparent pin c95a9744)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74r_greatgrandparent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74r_greatgrandparent=p74o_fork_sha=$GREAT" \
  || { echo "R394I_GREATGRANDPARENT_PIN_MISMATCH (need the p74o great-grandparent pin 6281109a)"; exit 1; }
# the installed FORM pins the lane DEPENDS ON (the r363b law): the r383
# trio verbatim (unchanged bytes -- the
# p74m/p74n/p74o/p74p/p74q/p74r
# overlays touched only the lmcint kit [p74q: the adapter + the
# detector; p74r: the detector only -- the 1-FILE form back, the
# p74j-through-p74p convention])
IDXN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^                \"QSA indexer cache: raw_key=bfloat16 compressed=%s source=%s\",$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/indexer_qsa.py' 2>/dev/null)
IDXN=$(echo "${IDXN:-IDX_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$IDXN" = "1" ] \
  || { echo "R394I_IDXDTYPE_FORM_STALE (installed indexer_qsa.py record-message count='$IDXN' != 1)"; exit 1; }
TLOGN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^        logger.info($" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/offload/ple_nvme.py' 2>/dev/null)
TLOGN=$(echo "${TLOGN:-PLEF_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$TLOGN" = "1" ] \
  || { echo "R394I_LAYERLOG_FORM_STALE (installed ple_nvme.py logger.info count='$TLOGN' != 1)"; exit 1; }
FLAGV4N=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^            self.mx_v4 = self.kv_cache_dtype in (\"mxk8v4\", \"mxfp4\")$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/qsa.py' 2>/dev/null)
FLAGV4N=$(echo "${FLAGV4N:-QSA_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$FLAGV4N" = "1" ] \
  || { echo "R394I_FLAGCONTRACT_FORM_STALE (installed qsa.py in-tuple mx_v4 derivation count='$FLAGV4N' != 1)"; exit 1; }
# THE W13B ARM SET (the r386 preflight set verbatim -- the posture rides it)
WENVN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^_W13B = os.environ.get(\"IEXP_W13B\", \"0\") == \"1\"$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WENVN=$(echo "${WENVN:-W13B_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$WENVN" = "1" ] \
  || { echo "R394I_W13B_ARM_STALE (installed draft_quant.py module-level env read count='$WENVN' != 1)"; exit 1; }
WINSTN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^def _install_fused_draft() -> None:$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WINSTN=$(echo "${WINSTN:-0}" | head -1 | tr -d '[:space:]')
[ "$WINSTN" = "1" ] \
  || { echo "R394I_W13B_ARM_STALE (installed _install_fused_draft count='$WINSTN' != 1)"; exit 1; }
WARBN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "W13b fused draft decode armed" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WARBN=$(echo "${WARBN:-0}" | head -1 | tr -d '[:space:]')
[ "$WARBN" = "1" ] \
  || { echo "R394I_W13B_ARM_STALE (installed armed-banner text count='$WARBN' != 1)"; exit 1; }
WAMRN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^    if _W13B:$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WAMRN=$(echo "${WAMRN:-0}" | head -1 | tr -d '[:space:]')
[ "$WAMRN" = "1" ] \
  || { echo "R394I_W13B_ARM_STALE (installed arm-branch count='$WAMRN' != 1)"; exit 1; }
WQSAN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -Fc "    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH" /opt/venv/lib/python3.12/site-packages/vllm/models/qwen4_exp/common/qsa_cache.py' 2>/dev/null)
WQSAN=$(echo "${WQSAN:-0}" | head -1 | tr -d '[:space:]')
[ "$WQSAN" = "1" ] \
  || { echo "R394I_W13B_TARGET_STALE (installed wheel qsa_cache.py QSAMetadataBuilder UNIFORM_BATCH declaration count='$WQSAN' != 1)"; exit 1; }
# THE LMC KIT SET (the stale-image refusal): the r410 adapter md5 +
# the r412 detector md5 + the unchanged HMA connector -- the r413
# build's in-image asserts re-proved the full set (the 201 carried
# adapter forms + 31 detector [12 carried r410 + 19 new r412] + the
# count law + the 23 stale forms GONE); the runner spot-checks the
# three files the register walk itself depends on
KITMD5_A=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py 2>/dev/null | cut -d" " -f1' 2>/dev/null | head -1)
[ "${KITMD5_A:-x}" = "$KIT_MD5" ] \
  || { echo "R394I_LMCKIT_STALE (lmcint/vllm_v1_adapter.py md5='$KITMD5_A' != $KIT_MD5 -- the r393+r396+r398+r400+r402+r405+r407+r410+r412 converged kit did NOT land; the stale-kit arm fired)"; exit 1; }
KITMD5_B=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcache_hma_connector.py 2>/dev/null | cut -d" " -f1' 2>/dev/null | head -1)
[ "${KITMD5_B:-x}" = "$HMA_MD5" ] \
  || { echo "R394I_LMCKIT_STALE (lmcache_hma_connector.py md5='$KITMD5_B' != $HMA_MD5 -- the HMA connector drifted)"; exit 1; }
KITMD5_C=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py 2>/dev/null | cut -d" " -f1' 2>/dev/null | head -1)
[ "${KITMD5_C:-x}" = "$DET_MD5" ] \
  || { echo "R394I_LMCKIT_STALE (lmcint/lmc_kvfmt_detector.py md5='$KITMD5_C' != $DET_MD5 -- the r412 detector [the BOTH-positions guard + the dim1rec canonicalization + the form= announce] did NOT land; the stale-kit arm fired)"; exit 1; }
echo "R394I_MANIFEST_OK (p74r @ $PIN, the r413 build, p74q parent, p74p grandparent, p74o great-grandparent; the lane's installed-byte dependencies re-proven: the r383 trio + THE W13B ARM SET + THE LMC KIT SET [the r410 adapter $KIT_MD5 + the r412 detector $DET_MD5 + the HMA connector $HMA_MD5])"

# ---- the serve build: the rig's r386 build (ZERO serve delta this leg;
# the r388 precedent -- verified in place, never re-shipped) ----
RM=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1)
[ "${RM:-x}" = "$SERVE_MD5" ] \
  || { echo "R394I_SERVESCRIPT_REFUSED (rig='$RM' want='$SERVE_MD5' -- the r386 build is the leg's pin; if drifted, restore from .r383bak + re-apply the r383 spec-flag delta + the r386 passthrough [the banked as-run tools]; NEVER ship the repo's r372-lineage copy over it)"; exit 1; }
PASSN=$(grep -Fc "$PASS_FORM" $R/serve_arc_b70.sh 2>/dev/null || true)
PASSN=$(echo "${PASSN:-0}" | head -1)
[ "$PASSN" = "1" ] \
  || { echo "R394I_SERVESCRIPT_REFUSED (the passthrough FORM count='$PASSN' != 1 -- the pinned md5 without the passthrough bytes is impossible; the script drifted)"; exit 1; }
BAKM=$(md5sum $R/serve_arc_b70.sh.r383bak 2>/dev/null | cut -d' ' -f1)
[ "${BAKM:-x}" = "$SERVE_BAK_MD5" ] \
  || { echo "R394I_SERVESCRIPT_BAK_REFUSED (the r383 backup md5='$BAKM' != $SERVE_BAK_MD5 -- the restore path must stay byte-exact)"; exit 1; }
echo "R394I_SERVESCRIPT_OK ($SERVE_MD5 the rig's r386 build + the r383 backup restorable @ $SERVE_BAK_MD5 -- ZERO serve delta this leg: the LMC block is the base script's own ARC_LMC-gated model-agnostic path)"

# ---- the staged-config derivations (the r379 HOST-PROBE law) ----
[ -f "$MODELM/config.json" ] \
  || { echo "R394I_NLAYERS_REFUSED (config.json absent at $MODELM)"; exit 1; }
NL=$(python3 -c 'import json
c = json.load(open("'"$MODELM"'/config.json"))
t = c.get("text_config") or c
print(t["num_hidden_layers"])' 2>&1 | tail -1)
case "$NL" in
  ''|*[!0-9]*) echo "R394I_NLAYERS_REFUSED (derivation failed: '$NL')"; exit 1;;
esac
[ "$NL" = "40" ] \
  || { echo "R394I_NLAYERS_REFUSED (num_hidden_layers='$NL' != 40)"; exit 1; }
echo "R394I_NLAYERS_OK (text_config.num_hidden_layers=$NL, host python3)"
MTPN=$(python3 -c 'import json
c = json.load(open("'"$MODELM"'/config.json"))
t = c.get("text_config") or c
m = t.get("mtp") or {}
v = t.get("mtp_num_hidden_layers", m.get("num_hidden_layers", "ABSENT"))
print(v)' 2>&1 | tail -1)
[ "$MTPN" = "1" ] \
  || { echo "R394I_MTPCFG_REFUSED (the mtp layer derivation='$MTPN' != 1)"; exit 1; }
echo "R394I_MTPCFG_OK (the mtp layer count=1 -- the 1-layer draft)"
# THE REGISTER-CENSUS EXPECTATION derivation (the r387 layer-census law:
# the config's own layer_types array -- the gate's expected count derives
# from the staged bytes, never guessed)
FA=$(python3 -c 'import json
c = json.load(open("'"$MODELM"'/config.json"))
t = c.get("text_config") or c
lt = t.get("layer_types") or []
print(sum(1 for x in lt if x == "full_attention"))' 2>&1 | tail -1)
case "$FA" in
  ''|*[!0-9]*) echo "R394I_FACOUNT_REFUSED (the full_attention derivation failed: '$FA')"; exit 1;;
esac
[ "$FA" = "10" ] \
  || { echo "R394I_FACOUNT_REFUSED (full_attention layers='$FA' != 10 -- the r387-derived register expectation broken at the staged bytes)"; exit 1; }
echo "R394I_FACOUNT_OK (the staged config's own layer_types: full_attention=$FA -> the register census expects $FA attn tensors)"
[ -f "$MODELM/model.safetensors.index.json" ] \
  || { echo "R394I_CHAMPION_MODEL_REFUSED ($MODELM absent)"; exit 1; }

# ---- the PLE store ----
TB=$(stat -c %s "$PLE/ple_ngram.int6" 2>/dev/null || echo -n)
SB=$(stat -c %s "$PLE/ple_ngram.scales.f16" 2>/dev/null || echo -n)
[ "$TB" = "$INT6_BYTES" ] && [ "$SB" = "$SCALES_BYTES" ] \
  || { echo "R394I_PLESTORE_REFUSED (the champion store at $PLE: int6 '${TB:-absent}' scales '${SB:-absent}')"; exit 1; }
echo "R394I_PLESTORE_OK ($PLE: int6 $TB B + scales $SB B)"

if docker ps --format '{{.Names}}' | grep -q '^arc-'; then
  echo "R394I_REFUSED (an arc leg is already live -- never a second leg)"; exit 1
fi

# ---- THE r416 OVERLAY PREFLIGHT (the cell-C probe vehicle: the
# derived file must be in place at its derivation md5 BEFORE the
# cell-C boot -- the docker file-bind on a missing source
# auto-creates an EMPTY DIR and the boot dies loud [the
# rig-model-dir-names law]; the p74r IMAGE bytes are never touched,
# every image-side gate below still runs against the image) ----
OMD=$(md5sum "$OVERLAY_DET" 2>/dev/null | cut -d' ' -f1)
if [ "$OMD" = "$OVERLAY_DET_MD5" ]; then
  echo "R394I_OVERLAY_OK (the probe kit in place: detector $OMD -- container-layer bind over the installed detector path, the image bytes untouched)"
else
  echo "R394I_OVERLAY: FAIL (detector=$OMD want=$OVERLAY_DET_MD5 -- ship tools/ar/r416_overlays/r416_probe_det.py to $R/r394i/ first, md5-verified, in its own ssh call; the cell-C boot will die loud on the missing bind without it)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- W14 stop (owns host port 8000; stopped, never killed) ----
docker stop radiance-test
echo "R394I_W14_STOPPED $(date -u +%H:%M:%SZ)"

# ===================== CELL C (NEW r394i): THE FM2/FM3 SEAM PROBE =====================
# THE SEAT-FIXED RE-LEG (the r416 overlay): the probe derives from
# the COMMITTED detector bytes + the appended SEAT-FIXED capture
# block, md5-gated at the preflight, mounted container-layer via
# the serve script's ARC_PD_LMCDIAG_DET knob (the r409b mechanism,
# probe-proven live; the image bytes untouched). The wrap ADDS
# capture, never behavior; the shadow runs UNMODIFIED; the seat is
# the DeviceOps INSTANCE attribute (the e01 re-pin's own bind
# point, the route the stock caller walks -- the r394h conviction
# closed here). The CPU store is container-local
# (LMCACHE_LOCAL_CPU=True in the serve environ): the fresh boot
# starts EMPTY, pass 1 native. The store->churn->load cycle runs
# the carried churn_cell recipe VERBATIM (the single call site);
# its internal gate echoes keep the _A_-tagged convention VERBATIM
# from r394h -- the labels are cosmetic at a single call site (the
# carried-convention record; the attribution is the call position);
# the cellA_* preserve/restore guards around the call are NO-OPS by
# construction (the cell never ran; every move is [ -f ]-guarded)
# and the cellC_* copies stay banked as the probe evidence. THE
# EXPECTED HONEST SHAPE: the churn-cell score gate re-fires the
# KNOWN-OPEN p2-SALAD consumer class (the probe adds capture never
# behavior -- the class cannot move on this leg); every OTHER gate
# green = the seam proven byte-true live.
free -g > "$D/ram_between_cellsBC.txt" 2>/dev/null || true
echo "R394I_CELLC_BEGIN (the FM2/FM3 byte-fidelity probe boot: the cell-A posture + ARC_LMC=1 + the probe overlay via ARC_PD_LMCDIAG_DET; the image untouched, the bind over the installed detector path)"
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
  || { echo "R394I_C_P7LINE: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED .*graph=1 spec=3 gmu=" "$D/bootC.txt" \
  || { echo "R394I_C_LAUNCH: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_SKIN family=qwen4" "$D/bootC.txt" \
  || { echo "R394I_C_SKIN: FAIL (the skin law: family=qwen4 REQUIRED on every boot)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven> qcfg= graph=1" "$D/bootC.txt" \
  || { echo "R394I_C_QCFG_BOOT: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
if boot_wait "cellC_probe_fmfid"; then
  echo "R394I_C_BOOT_OK (cell C health-200 -- the probe overlay mounted: the detector bind over the installed kit path, the image bytes untouched) $(date -u +%H:%M:%SZ)"
else
  echo "R394I_C_BOOT: FAIL (cell C did not reach health -- the probe-overlay class: read $D/bootC.txt; the overlay derives from the COMMITTED detector bytes [the preflight md5-gated], so a boot death here is the knob/mount class, never the image) $(date -u +%H:%M:%SZ)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED"; then
  echo "R394I_C_IDENTITY_OK"
else
  echo "R394I_C_IDENTITY: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- THE CHURN-TARGET RE-HOME (r394i: cell A's pool-read derivation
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
# r394i: cell A excised -> the four bare reads die under set -u before the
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
# ---- THE FMWRAP SEAT GATE (r394i: the wrap installed at THE
# INSTANCE SEAT -- the r416 seat law: the stock connector invokes
# the DeviceOps INSTANCE attribute, which the e01 re-pin binds at
# ensure_native [setattr(self, _op, getattr(torch_ops, _op))]; the
# r394h probe wrapped the torch_ops MODULE attribute the live call
# never read -- zero captures while [r43xfer] x2 proved the
# transfers ran, the conviction; the instance-dict discriminator
# [never a bare getattr: the class-delegate fallback would nest
# the funnel into itself] + the def-time idempotence mark are the
# r416 overlay's own bytes, md5-gated at the preflight) ----
FMW=$(gcount "\[fmwrap\] installed seat=instance shadow=True")
FMSI=$(gcount "\[fmwrap\] installed seat=instance")
FMSM=$(gcount "\[fmwrap\] installed seat=module")
FMSP=$(gcount "\[fmwrap\] pending")
FMSPF=$(gcount "\[fmwrap\] PROBE-FAIL")
echo "fmwrap_seat instance=$FMSI module=$FMSM pending=$FMSP probe_fail=$FMSPF (the seat census: the instance seat is the live route; module = the class-delegate window; pending = the shadow not yet landed)" | tee -a "$D/markers.txt"
if [ "${FMW:-0}" -ge 1 ]; then
  echo "R394I_C_FMWRAP_OK (the seat-fixed probe wrap installed at THE INSTANCE SEAT over the r43 shadow x$FMW -- the live route the stock caller walks; the r394h module-seat conviction CLOSED live: the captures can now fire)"
else
  FMP=$(gcount "\[fmwrap\]")
  echo "R394I_C_FMWRAP: FAIL (no seat=instance shadow=True line; total=${FMP:-0} instance=$FMSI module=$FMSM pending=$FMSP probe_fail=$FMSPF -- seat=module = the class-delegate window [the e01 re-pin ABSENT: the ImportError branch fired]; pending = the shadow never landed [the twohs _install path]; NO-ATTR/PROBE-FAIL = the mount/import class: read $D/fm_capture_lines.txt + $D/serveC_final.log)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- THE FM2/FM3 FIDELITY GATES (the fix chain's live seam proof [the
# r410 view + the r412 guard]:
# every store transfer [fm2 D2H] and every load transfer [fm3 H2D]
# byte-true per layer -- the pool rows re-read at the same slots
# == the object rows, the view-ness law enforced [views==layers];
# a capture-fail line is the probe's own failure class, gated) ----
FM2_TOT=$(gcount "\[fm2\]")
FM2_OKN=$(gcount "\[fm2\] D2H layers=11/11 views=11/11")
FM3_TOT=$(gcount "\[fm3\]")
FM3_OKN=$(gcount "\[fm3\] H2D layers=11/11 views=11/11")
FMCAPN=$(gcount "\[fmcap\]")
FMSKIPN=$(gcount "\[fmskip\]")
FMRTN=$(gcount "\[fmroute\]")
echo "fm_census fm2=$FM2_TOT clean=$FM2_OKN fm3=$FM3_TOT clean3=$FM3_OKN fmcap=$FMCAPN fmskip=$FMSKIPN fmroute=$FMRTN" | tee -a "$D/markers.txt"
if [ "${FM2_TOT:-0}" -ge 1 ] && [ "${FM2_TOT:-0}" = "${FM2_OKN:-0}" ] && [ "${FMCAPN:-1}" = "0" ]; then
  echo "R394I_C_FM2_OK (the STORE fidelity: x$FM2_TOT store transfers, ALL byte-true [layers=11/11 views=11/11] -- the stored object rows == the pool rows the shadow gathered, per layer; the view-ness law held; zero capture fails)"
else
  echo "R394I_C_FM2: FAIL (fm2 lines=${FM2_TOT:-0} clean=${FM2_OKN:-0} fmcap=${FMCAPN:-NA} -- a store-side scramble, a view-copy, or a capture fail fired: read $D/fm_capture_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${FM3_TOT:-0}" -ge 1 ] && [ "${FM3_TOT:-0}" = "${FM3_OKN:-0}" ]; then
  echo "R394I_C_FM3_OK (the LOAD fidelity: x$FM3_TOT load transfers, ALL byte-true -- the written pool rows == the source bytes; the load-side misplacement class ABSENT at the seam)"
else
  echo "R394I_C_FM3: FAIL (fm3 lines=${FM3_TOT:-0} clean=${FM3_OKN:-0} -- a load-side misplacement fired at the seam: read $D/fm_capture_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- THE r43 PRESENCE + FORM/MAP GATES RE-HOMED (r394i: cell A's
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
  echo "R394I_C_KVFMT_PRESENT_OK (the detector's [r43kvfmt] announce x$KVF_C + the strided=True tail x$KVFS_C in the PROBE cell's own log -- the FA2 pool class ADMITTED through the extended pair-row guard)"
else
  echo "R394I_C_KVFMT_PRESENT: FAIL (kvfmt=$KVF_C strided=$KVFS_C -- the announce ABSENT in the probe boot = the fix's detector half never engaged: read the discovery window + the kit-md5 preflight)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${KVFF_C:-0}" -ge 1 ]; then
  echo "R394I_C_FORM_PRESENT_OK (the form=dim1rec tail x$KVFF_C -- the ninth-defect fix's canonicalization ENGAGED in the probe cell: the register-time recovery's re-sorted dim-1 form admitted through the _nh1 flag + canonicalized back metadata-only)"
else
  echo "R394I_C_FORM_PRESENT: FAIL (form=dim1rec absent -- the r412 canonicalization never engaged on the probe boot; NOTE a form=dim2 tail with the rest green = the AS-HANDED class [this boot's register recovery did NOT re-sort] -- cross-read the banked r394g hand-off record before touching anything)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${XFERP_C:-0}" -ge 1 ]; then
  echo "R394I_C_XFER_PRESENT_OK (the shadow's [r43xfer] announce x$XFERP_C in the probe cell -- the fork's byte-true transfer branch FIRED under the wrap: the captures ride a REAL transfer)"
else
  echo "R394I_C_XFER_PRESENT: FAIL (zero [r43xfer] lines in the probe boot -- the shadow never fired a transfer: the FM gates would be vacuous; read the transfer window + the [fmwrap] seat census)"; GATE_FAIL=$((GATE_FAIL+1))
fi
SEEDDROP_C=$(gcount "LMC seed mismatch")
if [ "${SEEDDROP_C:-1}" = "0" ]; then
  echo "R394I_C_SEEDDROP_QUIET (zero glue drop-warnings under the probe -- the _lmc_seed_write want_idx branch never fired: every retrieved mamba seed written through)"
else
  echo "R394I_C_SEEDDROP: FAIL (${SEEDDROP_C:-NA} drop-warning lines -- the ONE soft path the r414 map found: a seed silently dropped, the resume reads unseeded pages = RED; read the drop window + $D/load_event_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
EXTHR_OKV_C=0
EXTHR1_C=$(docker exec $CNAME grep "External prefix cache hit rate" /root/serve_full.log 2>/dev/null | grep -v "rate: 0.0%" | head -1 || true)
if [ -n "$EXTHR1_C" ]; then
  EXTHR_OKV_C=1
  echo "R394I_C_EXTHR_OK (the external hit rate ticked NON-ZERO under the probe -- the load-side gates NON-VACUOUS: $EXTHR1_C)"
else
  echo "R394I_C_EXTHR: FAIL (every External prefix cache hit rate line reads 0.0% -- the false-pass law: no external retrieval engaged, every load gate vacuous = RED; read $D/churn_hitrate.txt + $D/load_event_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- the cell-C seed-guard read (the r407 fix under the probe) ----
SEEDGUARD_C=$(gcount "Mamba seed size")
[ "${SEEDGUARD_C:-1}" = "0" ] \
  && echo "R394I_C_SEEDGUARD_QUIET (zero raises under the probe cell too -- the r407 fix green under the overlay)" \
  || { echo "R394I_C_SEEDGUARD: FAIL (${SEEDGUARD_C:-NA} raise lines under the probe -- the r394e death class on the FIXED bytes: read the raise window)"; GATE_FAIL=$((GATE_FAIL+1)); }
# the corpus bank (the seam evidence)
docker exec $CNAME grep "\[fm" /root/serve_full.log > "$D/fm_capture_lines.txt" 2>/dev/null || true
echo "fm_captures=$(wc -l < "$D/fm_capture_lines.txt" 2>/dev/null || echo 0)" | tee -a "$D/markers.txt"
docker cp $CNAME:/root/serve_full.log "$D/serveC_final.log" >/dev/null 2>&1 || true
TBC=$(grep -c "Traceback (most recent call last)" "$D/serveC_final.log" 2>/dev/null || true)
TBC=$(echo "${TBC:-0}" | head -1)
[ "$TBC" = "0" ] \
  || { echo "R394I_C_TRACEBACK: FAIL ($TBC in the probe cell serve log -- the overlay window)"; GATE_FAIL=$((GATE_FAIL+1)); }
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
echo "cellC_record: fm2=${FM2_OKN:-NA}/${FM2_TOT:-NA} fm3=${FM3_OKN:-NA}/${FM3_TOT:-NA} fmwrap=$FMW loads_c=${LOADS2_C:-NA} churn_cum_c=${CHURN_CUM_C:-NA} (the seam-fidelity cross-check record)" | tee -a "$D/markers.txt"


# ---- the RAM-budget gate ----
dmesg 2>/dev/null | awk -v t0="$KM" \
  '{ s = $1; gsub(/[][]/, "", s); if ((s + 0) >= (t0 + 0)) print }' \
  | grep -iE "out of memory|oom-kill|oom_reaper|killed process" \
  > "$D/oom_scan.txt" || true
OOMN=$(wc -l < "$D/oom_scan.txt")
echo "oom_lines=$OOMN" >> "$D/markers.txt" 2>/dev/null || true
echo "RAM: oom_lines=$OOMN"
if [ "$OOMN" = "0" ]; then
  echo "R394I_RAM_OK (zero oom/kill lines at/after the leg mark)"
else
  echo "R394I_RAM: FAIL ($OOMN oom/kill lines)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- kernel health ----
if khealth "$D" "$KM" "lmc_cellc"; then
  echo "R394I_KHEALTH_OK"
else
  echo "R394I_KHEALTH: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- verdict (the EXIT trap restores W14 -- r262 blocks until healthy) ----
if [ "$GATE_FAIL" = "0" ]; then
  echo "R394I_LMC_VERDICT GREEN GATE_FAIL=0 CELLC=fm2_${FM2_OKN:-NA}/${FM2_TOT:-NA}_fm3_${FM3_OKN:-NA}/${FM3_TOT:-NA}_seat_instance_${FMW:-NA}_module_${FMSM:-NA}_pending_${FMSP:-NA} loads_c=${LOADS2_C:-NA}_churn_cum_c=${CHURN_CUM_C:-NA}_churn_target=${CHURN_TARGET:-NA}_pool_c=${TOKC:-NA} KVFMT_C=${KVF_C:-NA}_STRIDED_C=${KVFS_C:-NA}_FORM_C=${KVFF_C:-NA}_XFER_C=${XFERP_C:-NA} SEEDDROP_C=${SEEDDROP_C:-NA}_EXTHR_C=${EXTHR_OKV_C:-NA}_SEEDGUARD_C=${SEEDGUARD_C:-NA} $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R394I_NEXT: the GREEN close-out (pull, bank, VERDICT + SHA256SUMS + born-redaction [the serve log carries BOTH address classes -- the main-LAN + the container-bridge form the r394f/r394g/r394h banks caught by the STAGED leak_sweep re-run, the sweep is the arbiter] + the docs re-tells with the span law + the freeze chain + the banking PR) -- THE SEAM-PROOF LEG'S DELIVERABLES: THE SEAT CONVICTION CLOSED LIVE (the [fmwrap] installed seat=instance shadow=True + the [fm2]/[fm3] per-layer byte-true captures + zero [fmcap] fails: the store/load seam proven byte-fidelity LIVE at the instance seat, the r414 offline proof's live twin) + the fix chain engaged in the probe cell (the [r43kvfmt] strided=True form=dim1rec + [r43xfer] presence + the seed-guard + the map gates) + the churn cell's loads re-fired with the workers surviving -- then the p2-SALAD hunt on THESE captures (the r409b consumer candidate set), then the EXTHR window-accounting capture point + the MIX1 CPU-LRU class, then the per-lane LMC matrix (fp8/mxfp8/mxfp4/mxk8v4), then the dense qwen3.8 churn-cell load proof, then the NEW gemma LMC leg, then the multimodal + compile-lane rungs, P7.8 the faces battery (the pre-upgrade baseline), P8 the v0.33.0 base upgrade (P8.0-P8.6), P7.8b the professionalization sweep, P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE), P7.10 the docs-currency final phase (the LAST phase)"
else
  echo "R394I_LMC_VERDICT RED GATE_FAIL=$GATE_FAIL CELLC=fm2_${FM2_OKN:-NA}/${FM2_TOT:-NA}_fm3_${FM3_OKN:-NA}/${FM3_TOT:-NA}_seat_instance_${FMW:-NA}_module_${FMSM:-NA}_pending_${FMSP:-NA} loads_c=${LOADS2_C:-NA} KVFMT_C=${KVF_C:-NA}_FORM_C=${KVFF_C:-NA}_XFER_C=${XFERP_C:-NA}_SEEDDROP_C=${SEEDDROP_C:-NA}_EXTHR_C=${EXTHR_OKV_C:-NA} $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R394I_NEXT: read the corpora FIRST -- $D/markers.txt [the fmwrap_seat census + the fm_census + the r43_presence_c record + the churn_class calibration line + the cellC_record] + $D/fm_capture_lines.txt + $D/serveC_final.log + $D/churn_pass1.out + $D/churn_pass2.out + $D/load_event_lines.txt + $D/bootC.txt -- the honest decomposition: the FMWRAP seat FAIL with module>0 = the class-delegate window (the e01 re-pin ABSENT -- the ImportError branch fired: read the lmcache.xpu_ops import window in the serve log); pending>0 = the shadow never landed (the twohs _install path: read the wheel-hook window); PROBE-FAIL = the overlay mount/import class (read the ARC_PD_LMCDIAG_DET bind + bootC.txt); the FM2/FM3 FAIL with fails= entries = the seam itself (a REAL byte divergence: read the fails= lines + the view-ness lines, compare the r414 offline proof); zero [fm2]/[fm3] with the seat green = NO TRANSFER RAN (the r414 zero-capture law -- never a broken probe once the seat is proven); the churn-cell score gate p2-SALAD = the KNOWN-OPEN consumer class (the r394h isolation: the seam byte-true + the base clean + the route engaged -- the p2-SALAD hunt is the NEXT chain item on these captures); the KVFMT/FORM/XFER presence FAIL = the fix never engaged in the probe boot (read the kit-md5 preflight + the discovery window); the SEEDDROP FAIL = the glue soft path fired; the EXTHR FAIL = zero external hits (the false-pass law); a boot death = the overlay/mount class (the preflight md5 + the knob), fix, re-leg (the honest record; the capture points name the class)"
fi
