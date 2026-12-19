#!/usr/bin/env bash
# r436_dense_churn_load.sh -- THE DENSE qwen3.8 CHURN-CELL LOAD PROOF
# (THE ZERO-RING EXPECTATION) -- the r394i-authored churn machinery re-run
# on the DENSE lane (qwen3.8-27b-fp8, p74t, TP2, MTP k3, ARC_LMC
# default-ON over kv fp8_e4m3 -- the r433 ctrl posture VERBATIM) over the
# r435 instrument vehicle (the per-(pid,tier,backend) pool census + the
# fill sampler + VLLM_ARC_R435_EVICT=1 + VLLM_ARC_R429_LADDER=1).
#
# THE EMIT LAW: this file is DERIVED from the committed r435 runner BYTES
# by .scratch/r436_derive.py, never typed -- every carried region (the
# churn machinery, the harness primitives, the W14 STOP GATE, the boot +
# identity HARD STOP + the r421/KBT kvtag census, the ARGS spec gates, the
# closures) is the r435 runner's own proven bytes, needle-edited ONLY at
# the declared sites (the posture env, the boot gates, the ARGS form, the
# dense topology + zero-ring census, the post-battery transfer-marker
# census (the launch-1 first-use lesson), the LOADEQ dense form, the mix
# tolerance, the ARC quiesce), every removal proven by the derivation
# diff; the embedded KITPROOF span byte-frozen (its md5 pin survives).
#
# THE ZERO-RING EXPECTATION (r404 VERDICT.md section H, THE SCRATCH-RING
# LAW): a scratch group (prefix_cacheable=False) covers no tokens --
# registration forms no info and no kernel group -- so the QSA COMPRESSOR
# RING never enters the storable set and the load path must be served by
# the storable tiers ALONE: the 17-layer dense attn group + the mamba
# tier. THIS LEG PROVES IT LIVE: the engine census (vllm-instance +
# vllm-instance-mamba per worker, ZERO qsa_idx, ZERO extras), zero
# scratch/ring materialization lines, and every fired load event idx=0
# extras=0 with attn>0 -- the load served by the attention tier alone.
#
# THE PINNED SET (md5-gated in the preflight, unchanged from r435 -- the
# same image + the same binds): the committed serve build 8c538bc5, the
# r435 instrument overlay d66d4d7d (bound over the detector path), the
# committed patched adapter 3f166045 (bound over the adapter path), p74t's
# INSTALLED r418 shadow 6c4dd9f4 (NO XFER bind -- censused in-image; the
# r429 wrap rides it), the embedded KITPROOF d351c9d3.
#
# THE DENSE POSTURE (the r433 ctrl posture VERBATIM -- the certified
# defaults): ARC_MODEL=/models/qwen3.8-27b-fp8 ARC_SERVED=qwen3.8-27b-fp8
# ARC_GRAPH=1 ARC_SPEC=3 ARC_FP8=1 -- NO ARC_KVDTYPE (serve default
# fp8_e4m3), NO ARC_LMC (default ON), NO ARC_TEXTONLY (textonly=0), NO
# qwen4-lane knobs (IEXP_W13B / ARC_QSA_FUSED / ARC_PLE_* /
# ARC_INDEXER_KV_DTYPE / ARC_SPEC_INDEX_SHARE all absent -- the dense args
# echo carries the 3-field composed posture AND NO index_share field).
#
# THE MIX1 EXPECTATION: the dense model is hybrid-GDN with the SAME
# capture rule (vllm_gaudi/xpu/patches/mamba_lmcache_glue.py,
# _arc_p41_preprocess_mamba: one boundary state per chunked-prefill STEP
# end) -- MIX1's class-B structural miss (mam=0 -> ret=0) is the EXPECTED
# dense form, the p2-SALAD consumer class stays KNOWN-OPEN, and the lane
# RED over a GREEN instrument is this leg's honest expected shape.
#
# THE HOT-CHAIN LAW (the owner's ruling): same image + a NEW POSTURE ->
# the parked head removed -> THE ARC QUIESCE wait (GPU-free + the settle
# period) -> the next boot, W14 untouched; the close keeps the arc server
# SERVING (health + identity + ONE REAL GENERATION) for the chain's next
# leg; the EXIT trap restores W14 only past this leg's own W14 stop or on
# a dead engine.
#
# THE STALE-LEGDIR LAW: a leg dir holding anything but leg.log REFUSES
# (exit 2) -- the launch redirect's OPEN leg.log lives there; the SHIPPER
# moves a stale dir aside (.stale.<ts>), never the runner.
#
# USAGE (rig; the shipper tools/ar/r436_ship_validation.sh stages + verifies):
#   ssh rig: nohup setsid bash /root/build/r436/r436_dense_churn_load.sh \
#     > /root/build/p77_r436_dense_churn_load/leg.log 2>&1 &
set -uo pipefail
R=${R:-/root/build}
IMG=${IMG:-vllm-arc:v0.30.0-b70-p74t}
CNAME=arc-r436
MODELM=/models/qwen3.8-27b-fp8
SERVED=qwen3.8-27b-fp8
D=$R/p77_r436_dense_churn_load
OVERLAY_DET=$R/r436/r435_evict_probe_det.py
ADAPTER_PATCH=$R/r436/vllm_v1_adapter.py
KP=/opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint
SERVE_MD5=8c538bc534cf94d038a8f337dd16205c
DET_MD5=d66d4d7db4a8b3852cc96baab90d58be
ADAPTER_MD5=3f16604588d11a3286b13baedf225c1f
XFER_MD5=6c4dd9f4372b895a8bfa7811b3ab9619
KITPROOF_MD5=d351c9d3ba21e7b3f1aee10b5eed04bb
PIN=p74t_fork_sha=fad813dae7e9aa82b0123c46dc614f4a6b6a99f3
CHURN_CORPUS_N=110    # unique churn prompts (~8k tokens each)
CHURN_TARGET=400000    # raised to pool*5/4 once this boot's pool is read
MIXMIXW=600            # MIX1's word count -- a strict prefix of the probe's 1400
GATE_FAIL=0   # the LANE counter
I_FAIL=0      # the INSTRUMENT counter
R436_MIX1_OPEN=0
R436_MIX1_CLASS=unset
R436_MIX1_SEV=NONE
R436_CHAIN=0
mkdir -p "$D"

# ---- THE EXIT TRAP, ARMED FROM THE START (the launch-2 lesson) ----
# every exit prints its W14 disposition -- never silence: a preflight
# refusal prints R436_EXIT_CLEAN (W14 never touched, no restore owed),
# the green keep prints HOT_CHAIN_CLOSE, any exit past the leg's own
# docker stop restores W14. Launch 2's refusal exited BEFORE the trap
# was armed (the trap sat down in the function-definition block, armed
# at line ~206 vs the one-runner law at ~113) -- the refusal printed
# NOTHING, and the silence was misread as a mid-flight restore (none
# ran: no restore log existed, W14 stayed up from the prior leg's
# GEN_OK). Armed here, before the first law. w14_restore/hotchain_ok
# stay defined below -- the preflight path calls neither (R436_CHAIN=0
# and R436_W14_TOUCHED unset until the leg's own stop).
on_exit() {
  local rc=$?
  if [ "${R436_CHAIN:-0}" = "1" ] && hotchain_ok; then
    echo "HOT_CHAIN_CLOSE OK $(date -u +%Y-%m-%dT%H:%M:%SZ) (exit rc=$rc) -- $CNAME left SERVING: health-200 + the identity $SERVED + ONE REAL GENERATION (Paris); W14 NOT restored (the owner's hot-chain ruling); the next leg's preflight removes this chain head"
    return 0
  fi
  if [ "${R436_W14_TOUCHED:-0}" != "1" ]; then
    # a PRE-STOP refusal (stale leg dir / one-runner / md5 census /
    # KITPROOF): the leg died BEFORE the W14 stop -- W14 was never
    # touched, no restore is owed
    echo "R436_EXIT_CLEAN (rc=$rc -- a preflight refusal: W14 never touched, no restore owed; the rig stands as the shipper left it)"
    return 0
  fi
  w14_restore
}
trap on_exit EXIT

# ---- THE STALE-LEGDIR LAW (the launch redirect's OPEN leg.log lives in
# $D -- everything else is a prior leg's residue and refuses) ----
STALE=$(ls -A "$D" 2>/dev/null | grep -v '^leg\.log$' | head -6 | tr '\n' ' ')
[ -z "$STALE" ] \
  || { echo "R436_STALE_LEGDIR (the leg dir $D holds a prior leg's files: $STALE-- move it aside [the shipper's .stale.<ts> form] and relaunch; never two legs into one dir)"; exit 2; }

# ---- THE ONE-RUNNER LAW (the hot-chain: a live runner owns the rig) ----
SELF=${0##*/}
BUSY=""
for p in $(pgrep -f 'r4[0-9][0-9]_[a-z0-9_]*\.sh' 2>/dev/null); do
  # stderr FIRST, then the input redirect: the ghost pid's file is gone
  # by read time, and bash processes redirects left to right -- the
  # trailing form printed the open failure to leg.log (launch 3, its
  # line 1) before 2>/dev/null took effect; proven both ways on MSYS
  # 5.2.37 + the rig's 5.2.21 (same cl="" rc=1, the noise gone)
  cl=$(tr '\0' ' ' 2>/dev/null < /proc/$p/cmdline)
  # the empty-cmdline candidate is a DEAD/TRANSIENT pid (a $( ) fork that
  # raced its own listing -- the launch-race class seen live on the rig;
  # an unreaped zombie reads empty too) -- never a LIVE foreign runner;
  # a live runner's cmdline is always readable + carries its script name.
  # TWO SEPARATE TESTS, never a case alternation: in `""|"*$SELF"*` the
  # leading glob lands INSIDE the quotes (a literal asterisk) -- the
  # self-match arm silently dead on BOTH bashes (launch 2: the runner's
  # own live pid refused by its own law)
  [ -z "$cl" ] && continue
  case "$cl" in *"$SELF"*) continue ;; esac
  BUSY="$BUSY$p[$cl] "
done
[ -z "$BUSY" ] \
  || { echo "R436_BUSY (another runner is live: $BUSY-- never two legs at once; wait for it)"; exit 2; }
# ---- kernel health (r264): every dmesg line at/after the leg's kernel
# mark matching the fault patterns is banked and MUST number zero ----
kmark() { cut -d' ' -f1 /proc/uptime | cut -d. -f1; }
khealth() {  # $1 = bank dir $2 = kernel mark $3 = label
  local T0=$2 N=""
  dmesg 2>/dev/null | awk -v t0="$T0" \
    '{ s = $1; gsub(/[][]/, "", s); if ((s + 0) >= (t0 + 0)) print }' \
    | grep -E 'Engine reset|exec queue reset|devcoredump|GPU HANG|[Dd]evice lost' \
    > "$1/kernel_faults.txt" || true
  N=$(wc -l < "$1/kernel_faults.txt")
  echo "kernel_fault_lines=$N" >> "$1/markers.txt" 2>/dev/null || true
  echo "KERNEL_HEALTH[$3]: $([ "$N" = "0" ] && echo OK || echo FAIL) fault_lines=$N (dmesg since uptime ${T0}s)"
  if [ "$N" != "0" ]; then
    GATE_FAIL=$((GATE_FAIL+1))
    head -6 "$1/kernel_faults.txt" | cut -c1-160
  fi
}

w14_restore() {
  docker rm -f $CNAME >/dev/null 2>&1
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
    echo "W14_RESTORE_SKIPPED (arc leg in flight -- its trap owns the restore)"
    return 0
  fi
  # the clean recipe (r262, the stale-baton law): restart, delete the
  # lock-only JIT build dirs, GPU-free wait, serve, health + ONE REAL
  # generation. The script blocks until healthy or FAIL; never stop a
  # restore boot inside its first ~3 min.
  mkdir -p $R/logs
  bash $R/r262_w14_restore.sh > $R/logs/w14_restore_r436.log 2>&1
  local rc=$?
  grep -hE "^W14_(STALE_BATON_DIRS_REMOVED|SERVE_LAUNCHED|ENGINE_SETTLE|BOOT_STALL|GPU_MEM_BEFORE_BOOT|KERNEL_EVENTS|ATTEMPT|HEALTH_OK|GEN_OK|GEN_FAIL|RESTORE_FAIL|FINAL|ALREADY_HEALTHY)" \
    $R/logs/w14_restore_r436.log || true
  echo "W14_RESTORE rc=$rc $(date -u +%Y-%m-%dT%H:%M:%SZ) log=$R/logs/w14_restore_r436.log"
  if [ "$rc" = "0" ]; then
    echo "W14_FINAL rc=0 GEN_OK $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  else
    echo "W14_FINAL FAIL rc=$rc (read $R/logs/w14_restore_r436.log)"
  fi
}

# ---- the phase marks (the window-accounting census: the serve-log line
# number + the /metrics external counters at every phase boundary) ----
r436_phasemark() {  # $1 = NAME
  echo "PHASE $1 t=$(date +%s) logline=$(gcount '')" >> "$D/phase_marks.txt"
  curl -s -m 10 http://127.0.0.1:8000/metrics > "$D/metrics_$1.txt" 2>/dev/null || true
}

hotchain_ok() {  # the close-time liveness proof: health-200 + the identity
  # + the EngineCore alive + ONE REAL GENERATION (the owner's hot-chain law)
  docker inspect $CNAME >/dev/null 2>&1 || return 1
  curl -sf -m 10 http://127.0.0.1:8000/health >/dev/null 2>&1 || return 1
  docker exec $CNAME pgrep -f EngineCore >/dev/null 2>&1 || return 1
  curl -sf -m 10 http://127.0.0.1:8000/v1/models 2>/dev/null | grep -q "$SERVED" || return 1
  curl -s -m 180 http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED\",\"prompt\":\"What is the capital of France? Answer with just the city name.\",\"max_tokens\":16,\"temperature\":0}" \
    2>/dev/null | grep -q "Paris"
}

gcount() {
  local c
  c=$(docker exec $CNAME grep -c "$1" /root/serve_full.log 2>/dev/null)
  echo "${c:-0}" | head -1
}

boot_wait() {
  local i=0 ok="" SEEN=0 ABSENT=0
  while [ $i -lt 210 ]; do
    curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1 && { ok=1; break; }
    if ! docker inspect $CNAME >/dev/null 2>&1; then
      ABSENT=$((ABSENT+1)); [ "$ABSENT" -gt 5 ] && { echo "[$1] CONTAINER_ABSENT poll=$i"; break; }
    else ABSENT=0; fi
    if docker exec $CNAME pgrep -f EngineCore >/dev/null 2>&1; then SEEN=1; else
      local tb; tb=$(gcount "Traceback (most recent call last)")
      [ "${tb:-0}" -gt 0 ] && { echo "[$1] TRACEBACK poll=$i"; break; }
      [ "$SEEN" = 1 ] && [ $i -gt 12 ] && { echo "[$1] ENGINE_DEAD poll=$i"; break; }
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

# ---- CLOSURE (1): THE MIX1 ATTRIBUTION (the r394i open class resolved
# from the instrument's own lines; called at the MIX1 seat when the
# carried count read 0 -- the inline block inside churn_cell_mixed -- and
# once post-hoc when no MIX1 record exists) ----
r436_mix1_attr() {
  sleep 5   # the log-line lag grace: a raced count reads 0 while the line lands
  docker exec $CNAME grep -nE "\[r435(match|alloc|look|mwalk)\]|\[r435store\]|\[r435evict\]|LMCache load event" /root/serve_full.log > "$D/r436_match_lines.txt" 2>/dev/null || true
  R436_MIX1_ATTR=$(python3 - "$D/phase_marks.txt" "$D/mix1_pass.out" "$D/r436_match_lines.txt" "$D/r436_iboot_census.txt" "${MIX1_LOADS:-NA}" <<'RATEOF'
import re, sys
marks = {}
try:
    with open(sys.argv[1], encoding="utf-8", errors="replace") as f:
        for ln in f:
            m = re.match(r"PHASE (\S+) t=(\d+) logline=(\d+)", ln)
            if m:
                marks[m.group(1)] = int(m.group(3))
except Exception:
    pass
def rd(p):
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            return f.read()
    except Exception:
        return ""
m = re.search(r"^MIX1_OK prompt_tokens (\d+)", rd(sys.argv[2]), re.M)
if not m:
    print("R436_MIX1_ATTR req=- ntok=- window=- class=S (no MIX1_OK record -- the mixed arm was skipped or MIX1 returned nothing; nothing to attribute)")
    print("R436_MIX1_CLASS S: SKIPPED -- no MIX1 record in mix1_pass.out")
    print("R436_MIX1_SEVERITY NONE")
    sys.exit(0)
ptok = int(m.group(1))
ext = []
try:
    with open(sys.argv[3], encoding="utf-8", errors="replace") as f:
        for ln in f:
            n, sep, rest = ln.partition(":")
            if sep and n.strip().isdigit():
                ext.append((int(n), rest.rstrip("\n")))
except Exception:
    pass
census = rd(sys.argv[4])
carried = sys.argv[5] if len(sys.argv) > 5 else "NA"
epid = "-"
m = re.search(r"R436_IBOOT_ENGINE_PID (\d+)", census)
if m:
    epid = m.group(1)
b = marks.get("MIX1_BEGIN", 0)
e = marks.get("MIX1_END", 0)
def fields(s):
    return dict(re.findall(r"(\w+)=(\S+)", s))
matches = [(n, fields(s)) for n, s in ext if "[r435match] req=" in s]
inwin = [(n, d) for n, d in matches if b < n <= e]
near = [(n, d) for n, d in inwin if d.get("ntok", "").isdigit() and abs(int(d["ntok"]) - ptok) <= 16]
window = "in"
if not near and len(inwin) == 1:
    near, window = inwin, "in-ntok-miss"
if not near:
    g = [(n, d) for n, d in matches if d.get("ntok", "").isdigit() and abs(int(d["ntok"]) - ptok) <= 16]
    if len(g) == 1:
        near, window = g, "window-miss,global"
if not near:
    print("R436_MIX1_ATTR req=- ntok=" + str(ptok) + " window=" + window + " class=UNRESOLVED")
    print("R436_MIX1_CLASS UNRESOLVED: no unique [r435match] line for MIX1 (in-window=" + str(len(inwin)) + " over log lines " + str(b + 1) + ".." + str(e) + ", match_lines_total=" + str(len(matches)) + ") -- the attribution is blind; read r436_match_lines.txt")
    print("R436_MIX1_SEVERITY IFAIL")
    sys.exit(0)
n, d = near[-1]
req = d.get("req", "?")
attn = d.get("attn", "-")
mam = d.get("mam", "-")
ret = d.get("ret", "?")
local = d.get("local", "?")
pid = d.get("pid", "?")
prole = "EngineCore" if pid != "?" and pid == epid else "not-the-engine-pid(" + pid + ")"
allocs = [fields(s) for _, s in ext if "[r435alloc] req=" in s and (" req=" + req + " ") in s]
extn = allocs[-1].get("ext", "-") if allocs else "-"
loads = [s for _, s in ext if ("LMCache load event: req=" + req + " ") in s]
loads_inwin = [s for n2, s in ext if "LMCache load event" in s and b < n2 <= e]
mwalk = sum(1 for n2, s in ext if "[r435mwalk]" in s and b < n2 <= e)
cands = sum(1 for _, s in ext if "[r435evict] cand" in s)
real = sum(1 for _, s in ext if "[r435evict] store" in s or "[r435evict] load" in s or "[r435evict] force" in s)
def num(x):
    return int(x) if re.fullmatch(r"-?\d+", x or "") else None
a_, m_, r_, l_ = num(attn), num(mam), num(ret), num(local)
if attn == "-":
    cls, why = "N", "the adapter returned BEFORE the lookup client (degraded mode / kv_producer posture / mock request) -- no lookup was ever attempted"
elif a_ is not None and a_ <= 0 or attn == "None":
    cls, why = "A", ("the attention lookup returned NOTHING (attn=0/None) -- the probe's CPU chunks ABSENT at lookup: the CPU-LRU eviction class"
                     + (" (evictions recorded -- the pressure was REAL)" if real else " (NO eviction ever fired -- an absence/key-class miss, never pressure)"))
elif m_ is not None and m_ == 0 and (r_ is None or r_ == 0):
    cls, why = "B", "the attention hit (attn=" + attn + ") was clamped to a ZERO joint depth by the mamba boundary walk (mam=0) -- the m-walk missed the mamba suffix"
elif r_ is not None and r_ > 0 and (loads or loads_inwin):
    cls, why = "L", ("the scheduler promised " + ret + " external tokens AND load events fired x" + str(len(loads) or len(loads_inwin)) + " (" + ("req-matched" if loads else "in-window -- the load-event req= id space can differ from the match line's; read r436_match_lines.txt") + ") -- the external path WORKED at MIX1 (the carried line-count read " + carried + " -- a log-write race; the authoritative window holds the lines)")
elif r_ is not None and r_ > 0:
    cls, why = "D", "the scheduler promised " + ret + " external tokens (alloc ext=" + extn + ") but NO load event fired (req-matched=0 in-window=0 over log lines " + str(b + 1) + ".." + str(e) + ") -- the worker-side load never ran (a defect class)"
elif r_ is not None and r_ == 0 and l_ is not None and l_ > 0:
    cls, why = "C", "the native local prefix (local=" + local + ") covered the whole external span (attn=" + attn + ") -- benign for the kit; the MIX arm's eviction precondition failed (local must be 0 at MIX1)"
else:
    cls, why = "UNRESOLVED", "an uncatalogued form (attn=" + attn + " mam=" + mam + " ret=" + ret + " local=" + local + " loads=" + str(len(loads)) + ")"
sev = "GATE" if cls in ("N", "A", "B", "D") else ("IFAIL" if cls == "UNRESOLVED" else "NONE")
print("R436_MIX1_ATTR req=" + req + " ntok=" + str(d.get("ntok", "?")) + " local=" + local + " attn=" + attn + " mam=" + mam + " ret=" + ret + " ext=" + extn + " loads=" + str(len(loads)) + " loads_inwin=" + str(len(loads_inwin)) + " window=" + window + " pid=" + pid + " pid_role=" + prole + " carried=" + carried + " class=" + cls)
print("R436_MIX1_CLASS " + cls + ": " + why + " | evidence: evict_cand_total=" + str(cands) + " evict_real_total=" + str(real) + " mwalk_in_window=" + str(mwalk) + " loads_inwin=" + str(len(loads_inwin)))
print("R436_MIX1_SEVERITY " + sev)
RATEOF
  ) || R436_MIX1_ATTR="R436_MIX1_ATTR req=- ntok=- window=- class=UNRESOLVED (the attribution heredoc exited non-zero)
R436_MIX1_CLASS UNRESOLVED: the attribution heredoc failed -- the instrument census is blind
R436_MIX1_SEVERITY IFAIL"
  printf '%s\n' "$R436_MIX1_ATTR" | tee -a "$D/markers.txt"
  R436_MIX1_CLASS=$(printf '%s\n' "$R436_MIX1_ATTR" | sed -n 's/^R436_MIX1_ATTR .* class=\([A-Z]*\).*/\1/p' | head -1)
  R436_MIX1_SEV=$(printf '%s\n' "$R436_MIX1_ATTR" | sed -n 's/^R436_MIX1_SEVERITY \(.*\)$/\1/p' | head -1)
  case "$R436_MIX1_SEV" in IFAIL) I_FAIL=$((I_FAIL+1)) ;; esac
}

# ---- the verdict-field parser (the closures emit a FIELD line whose
# values are DIGITS ONLY -- the guard keeps eval safe; the verdicts
# read the globals with :-NA) ----
r436_fields() {  # $1 = the FIELD-line prefix $2 = the attr text
  local t
  for t in $(printf '%s\n' "$2" | sed -n "s/^$1 //p"); do
    case "$t" in
      [a-z_]*=*) ;;
      *) continue ;;
    esac
    case "${t#*=}" in
      ''|*[!0-9]*) continue ;;
    esac
    eval "${t%%=*}=\${t#*=}"
  done
}

# ---- CLOSURE (2): THE CPU-POOL EVICTION CLOSURE (the fill curve x the
# eviction lines -> REFUTED | REAL | SILENT | REKEY-LATENT | PHANTOM |
# NO-DATA; the fill per occ cell = count / the MIN budget across pool
# rows with the same tier/be [conservative for the REFUTED verdict --
# an overstated fill makes the never-filled claim HARDER]; the ratio
# per line = the max over cells; per-phase fill = the last occ line at
# or before each phase mark) ----
r436_evict_closure() {
  docker exec $CNAME grep -nE "\[r435pool\]|\[r435occ\]|\[r435evict\]|Local cpu memory is under pressure" /root/serve_full.log > "$D/r436_evict_lines.txt" 2>/dev/null || true
  R436_EVICT_ATTR=$(python3 - "$D/r436_evict_lines.txt" "$D/phase_marks.txt" <<'RVEOF'
import re, sys
def rd(p):
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            return f.read()
    except Exception:
        return ""
lines = []
for ln in rd(sys.argv[1]).split("\n"):
    n, sep, rest = ln.partition(":")
    if sep and n.strip().isdigit():
        lines.append((int(n), rest))
marks = {}
for ln in rd(sys.argv[2]).split("\n"):
    m = re.match(r"PHASE (\S+) t=(\d+) logline=(\d+)", ln)
    if m:
        marks[m.group(1)] = int(m.group(3))
def fields(s):
    return dict(re.findall(r"(\w+)=(\S+)", s))
def num(x):
    return int(x) if re.fullmatch(r"-?\d+", x or "") else None
# THE PER-POOL BUDGET LAW (the launch-3 lesson): the census runs in EVERY
# armed process -- both workers hold an engine + a CPU backend -- so a
# budget is keyed by (pid, tier, backend) and every occ sample is divided
# by ITS OWN process's budget. The first cut keyed (tier, backend) alone
# with a cross-row minimum: a second pool with a different budget would
# have had its fill computed against the other pool's denominator.
def pid_of(s):
    m = re.search(r"\bpid=(\d+)", s)
    return m.group(1) if m else "-"
pools = [dict(fields(s), _pid=pid_of(s)) for _, s in lines
         if "[r435pool]" in s and "PROBE-FAIL" not in s
         and "NOT-CENSUSED" not in s]
budget = {}
for d in pools:
    tb = (d["_pid"], d.get("tier", "?"), d.get("be", "?"))
    b = num(d.get("budget", ""))
    if b is not None and b > 0 and (tb not in budget or b < budget[tb]):
        budget[tb] = b
occ = [(n, s) for n, s in lines if "[r435occ]" in s and "PROBE-FAIL" not in s]
ratios = []
for n, s in occ:
    p = pid_of(s)
    best = None
    for tier, be, cnt in re.findall(r"(\w+)/(\w+)=(\d+)", s):
        b = budget.get((p, tier, be))
        if b:
            r = int(cnt) / b
            if best is None or r > best:
                best = r
    if best is not None:
        ratios.append((n, best))
fill_max = max((r for _, r in ratios), default=None)
cand = [(n, fields(s)) for n, s in lines if "[r435evict] cand" in s]
cand_got = sum(1 for _, d in cand if (num(d.get("got", "0")) or 0) > 0)
n_store = sum(1 for _, s in lines if "[r435evict] store" in s)
n_load = sum(1 for _, s in lines if "[r435evict] load" in s)
n_force = sum(1 for _, s in lines if "[r435evict] force" in s)
evict_cand = len(cand)
evict_real = cand_got + n_store + n_load + n_force
first_ev = min((n for n, d in cand if (num(d.get("got", "0")) or 0) > 0), default=None)
for n, s in lines:
    if "[r435evict] store" in s or "[r435evict] load" in s or "[r435evict] force" in s:
        if first_ev is None or n < first_ev:
            first_ev = n
fill_first = None
if first_ev is not None:
    pre = [r for n, r in ratios if n < first_ev]
    fill_first = pre[-1] if pre else None
pressure = sum(1 for _, s in lines if "under pressure" in s)
probe_fail = sum(1 for _, s in lines if "PROBE-FAIL" in s)
bmap = ",".join("%s:%s/%s:%d" % (p, t, be, v) for (p, t, be), v in sorted(budget.items()))
if not pools and not occ and evict_cand == 0:
    verdict, ifail = "NO-DATA", 1
    why = "no [r435pool]/[r435occ]/[r435evict] lines in the serve log -- the instrument never fired (read the NOTE-FAIL/PROBE-FAIL lines + $D/r436_iboot_census.txt)"
elif evict_cand == 0 and evict_real == 0:
    if fill_max is not None and fill_max < 0.98:
        verdict, ifail = "REFUTED", 0
        why = "the CPU-LRU class REFUTED LIVE: " + str(len(ratios)) + " fill samples over " + str(len(pools)) + " budget rows [" + bmap + "], max fill " + ("%.3f" % fill_max) + " (< 0.98 -- the pool NEVER filled) and ZERO eviction candidates ever asked -- the r394i '0 loads for MIX1' was never CPU pressure"
    else:
        verdict, ifail = "SILENT", 1
        why = "no candidate was ever asked (cand=0) and the pool " + ("reached fill " + ("%.3f" % fill_max) if fill_max is not None else "fill UNKNOWN [no usable occ samples]") + " -- the CPU-LRU class UNTESTED live: either the hot cache kept everything resident below the eviction ask, or the sampler window missed the pressure; the MIX1 attribution cross-reads the class"
elif evict_real == 0:
    verdict, ifail = "REKEY-LATENT", 1
    why = str(evict_cand) + " eviction candidates proposed but NOTHING freed (store=0 load=0 force=0, got=0 on every cand) at fill " + ("%.3f" % fill_max if fill_max is not None else "UNKNOWN") + " -- the split_layers re-key latent LIVE: a chunk-keyed hot cache can never match a layerwise candidate's key (the KITPROOF rekey record: eq=0 hash_eq=0 in_chunk_dict=0); a FULL non-layerwise pool could never free under pressure (latent; unreachable at a low fill)"
elif fill_first is None or fill_first < 0.50:
    verdict, ifail = "PHANTOM", 1
    why = str(evict_real) + " evictions fired at first-event fill " + ("%.3f" % fill_first if fill_first is not None else "UNKNOWN (no occ sample precedes the first event)") + " -- below the 0.50 line: evictions from a nearly-empty pool are not LRU pressure (a by-hand purge, a CAP clamp, or a store-path re-key); read the [r435evict] windows in $D/r436_evict_lines.txt"
else:
    verdict, ifail = "REAL", 0
    why = str(evict_real) + " evictions under REAL pressure (first at fill " + ("%.3f" % fill_first) + ", max " + ("%.3f" % fill_max) + " over " + str(len(ratios)) + " samples, pressure lines=" + str(pressure) + ") -- the CPU-LRU class CONFIRMED live; the MIX1 attribution must cross-read the [r435evict] window"
fm = int(round(fill_max * 1000)) if fill_max is not None else -1
ff = int(round(fill_first * 1000)) if fill_first is not None else -1
print("R436_EVICT_CENSUS pools=%d occ=%d budget=%s cand=%d cand_got=%d store=%d load=%d force=%d real=%d fill_max=%s fill_first_event=%s pressure=%d probe_fail=%d" % (len(pools), len(occ), bmap or "-", evict_cand, cand_got, n_store, n_load, n_force, evict_real, ("%.3f" % fill_max) if fill_max is not None else "none", ("%.3f" % fill_first) if fill_first is not None else "none", pressure, probe_fail))
print("R436_EVICT_FIELD evict_pools=%d evict_occ=%d evict_cand=%d evict_cand_got=%d evict_store=%d evict_load=%d evict_force=%d evict_real=%d evict_fill_max_permille=%d evict_fill_first_permille=%d evict_pressure=%d evict_probe_fail=%d" % (len(pools), len(occ), evict_cand, cand_got, n_store, n_load, n_force, evict_real, fm, ff, pressure, probe_fail))
for name in ("TEXT_END", "PASS1_END", "CHURN_END", "PASS2_END", "MIXCHURN_END", "MIX1_END", "MIX2_END", "FINAL"):
    if name in marks:
        ml = marks[name]
        rs = [r for n, r in ratios if n <= ml]
        print("R436_EVICT_FILL %s logline=%d fill=%s samples=%d" % (name, ml, ("%.3f" % rs[-1]) if rs else "none", len(rs)))
print("R436_EVICT_VERDICT " + verdict + ": " + why)
print("R436_EVICT_IFAIL " + str(ifail))
RVEOF
  ) || R436_EVICT_ATTR="R436_EVICT_CENSUS pools=0 occ=0 budget=- cand=0 cand_got=0 store=0 load=0 force=0 real=0 fill_max=none fill_first_event=none pressure=0 probe_fail=0
R436_EVICT_FIELD evict_pools=0 evict_occ=0 evict_cand=0 evict_cand_got=0 evict_store=0 evict_load=0 evict_force=0 evict_real=0 evict_fill_max_permille=-1 evict_fill_first_permille=-1 evict_pressure=0 evict_probe_fail=0
R436_EVICT_VERDICT NO-DATA: the closure heredoc failed
R436_EVICT_IFAIL 1"
  printf '%s\n' "$R436_EVICT_ATTR" | tee -a "$D/markers.txt"
  r436_fields R436_EVICT_FIELD "$R436_EVICT_ATTR"
  R436_EVICT_CLASS=$(printf '%s\n' "$R436_EVICT_ATTR" | sed -n 's/^R436_EVICT_VERDICT \([A-Z-]*\):.*/\1/p' | head -1)
  EIC=$(printf '%s\n' "$R436_EVICT_ATTR" | sed -n 's/^R436_EVICT_IFAIL \([0-9][0-9]*\)$/\1/p' | head -1)
  EIC=${EIC:-1}
  [ "$EIC" = "0" ] || I_FAIL=$((I_FAIL+1))
}

# ---- CLOSURE (3): THE EXTERNAL-FIELD EXTHR GATE (the r394i erratum
# corrected: their gate grepped the external line then dropped every
# line matching 'rate: 0.0%' -- the NATIVE field on the SAME line --
# so a meter line with native 0.0% and a NON-ZERO external field was
# dropped; this gate reads the EXTERNAL field VALUE + the /metrics
# external counters; the meter's CachingMetrics deque evicts a
# per-observe() entry only when aggregated_requests > 1000 -- a
# 1000-REQUEST window, time-INDEPENDENT, so fewer requests read
# CUMULATIVE) ----
r436_exthr() {
  docker exec $CNAME grep -n "External prefix cache hit rate" /root/serve_full.log > "$D/meter_lines.txt" 2>/dev/null || true
  # THE CASE-COLLISION LAW (the launch-3 staging lesson): this read was
  # metrics_final.txt -- the phase mark's metrics_FINAL.txt
  # (r436_phasemark FINAL) with ONLY its case differing.  The rig's ext4
  # holds both; the scp'd staging tree (NTFS) collapsed them into ONE
  # file and the staged bank lost a /metrics snapshot.  The close read is
  # metrics_close.txt; the twin's static gate proves every leg-dir write
  # target case-unique.
  curl -s -m 10 http://127.0.0.1:8000/metrics > "$D/metrics_close.txt" 2>/dev/null || true
  R436_EXT_ATTR=$(python3 - "$D/meter_lines.txt" "$D/phase_marks.txt" "$D/metrics_close.txt" "$D" <<'RXEOF'
import os, re, sys
def rd(p):
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            return f.read()
    except Exception:
        return ""
meter = []
for ln in rd(sys.argv[1]).split("\n"):
    n, sep, rest = ln.partition(":")
    if sep and n.strip().isdigit():
        meter.append((int(n), rest))
marks = {}
for ln in rd(sys.argv[2]).split("\n"):
    m = re.match(r"PHASE (\S+) t=(\d+) logline=(\d+)", ln)
    if m:
        marks[m.group(1)] = int(m.group(3))
def extval(s):
    m = re.search(r"External prefix cache hit rate: (\d+(?:\.\d+)?)%", s)
    return float(m.group(1)) if m else None
def natval(s):
    m = re.search(r"(?<!External )Prefix cache hit rate: (\d+(?:\.\d+)?)%", s)
    return float(m.group(1)) if m else None
rows = [(n, extval(s), natval(s)) for n, s in meter]
vals = [e for _, e, _t in rows if e is not None]
extnz = sum(1 for _, e, _t in rows if e is not None and e >= 0.1)
extmax = max(vals) if vals else None
dropped = sum(1 for _, e, t in rows if e is not None and e >= 0.1 and t == 0.0)
def counters(path):
    meq = meh = None
    for ln in rd(path).split("\n"):
        m = re.search(r"vllm:external_prefix_cache_queries_total(?:\{[^}]*\})?\s+(\S+)", ln)
        if m:
            try:
                meq = float(m.group(1))
            except Exception:
                pass
        m = re.search(r"vllm:external_prefix_cache_hits_total(?:\{[^}]*\})?\s+(\S+)", ln)
        if m:
            try:
                meh = float(m.group(1))
            except Exception:
                pass
    return meq, meh
meq, meh = counters(sys.argv[3])
gate = "GREEN" if (extnz > 0 or ((meq or 0) > 0 and (meh or 0) > 0)) else "RED"
print("R436_EXT_CENSUS meter_lines=%d ext_nz=%d ext_max=%s dropped_class=%d meq=%s meh=%s" % (len(meter), extnz, ("%.1f" % extmax) if extmax is not None else "none", dropped, meq, meh))
print("R436_EXT_FIELD ext_meter=%d ext_nz=%d ext_max_permille=%d ext_dropped_class=%d ext_meq=%d ext_meh=%d" % (len(meter), extnz, int(round((extmax or 0) * 1000)), dropped, int(meq or 0), int(meh or 0)))
for name in sorted(marks):
    q, h = counters(os.path.join(sys.argv[4], "metrics_%s.txt" % name))
    if q is not None or h is not None:
        print("R436_EXT_PHASE %s queries=%s hits=%s" % (name, q, h))
err = ("R436_EXTHR_ERRATUM (the r394h/r394i 'cell A external all-0.0%' claim was a GATE ARTIFACT: their gate grepped 'External prefix cache hit rate' then dropped every line matching 'rate: 0.0%' -- the NATIVE field on the SAME line -- so every meter line whose native prefix-cache rate read 0.0% was dropped EVEN WHEN the external field on that line was non-zero [the r394h serveA bank: 59/123 meter lines carried a non-zero external field (up to 2.8%) while their native field read 0.0% -- every one dropped by their gate]; the CachingMetrics deque behind the meter evicts a per-observe() entry only when aggregated_requests > 1000 -- a 1000-REQUEST window, time-INDEPENDENT, so fewer requests than that read CUMULATIVE, never a window; this leg's own shape: meter_lines="
       + str(len(meter)) + ", external-non-zero=" + str(extnz) + ", max=" + (("%.1f" % extmax) if extmax is not None else "none") + "%, dropped-by-their-gate=" + str(dropped) + ", /metrics queries=" + str(meq) + " hits=" + str(meh) + " -- the frozen banks stay frozen [never edited]; THIS bank carries the erratum)")
print(err)
print("R436_EXT_GATE " + gate)
RXEOF
  ) || R436_EXT_ATTR="R436_EXT_CENSUS meter_lines=0 ext_nz=0 ext_max=none dropped_class=0 meq=none meh=none
R436_EXT_FIELD ext_meter=0 ext_nz=0 ext_max_permille=0 ext_dropped_class=0 ext_meq=0 ext_meh=0
R436_EXT_GATE RED"
  printf '%s\n' "$R436_EXT_ATTR" | tee -a "$D/markers.txt"
  r436_fields R436_EXT_FIELD "$R436_EXT_ATTR"
  XG=$(printf '%s\n' "$R436_EXT_ATTR" | sed -n 's/^R436_EXT_GATE \(.*\)$/\1/p' | head -1)
  if [ "${XG:-RED}" = "GREEN" ]; then
    echo "R436_EXT_GATE_OK (the external field read non-zero live -- the load-side gates NON-VACUOUS; the r394i gate artifact corrected: the EXTERNAL field value + the /metrics counters, never the -v 0.0% form)"
  else
    echo "R436_EXT_GATE: FAIL (zero external hits by BOTH readings -- the external field all 0.0% AND the /metrics counters 0: the load gates vacuous = RED, the false-pass law)"; GATE_FAIL=$((GATE_FAIL+1))
  fi
}

# ---- CLOSURE (0): THE INSTRUMENT BOOT CENSUS (the per-process poll's
# own record: the arm lines, the installed seats per process, the pool
# geometry rows, the fill samples -- the ENGINE's pid derives from the
# adapter=2 line [the adapter group marks the scheduler; the match/alloc
# seats live there]; a timeout line is BANKED never gated -- an
# unseated process [the API server, if it imports the overlay] has an
# EMPTY census by design and its poll spins to its 1800 s deadline) ----
r436_iboot_census() {
  local n=0 C=0
  while [ "$n" -lt 360 ]; do
    C=$(docker exec $CNAME grep -c "\[r435wrap\] installed" /root/serve_full.log 2>/dev/null || true)
    C=$(echo "${C:-0}" | head -1)
    [ "$C" -ge 3 ] && break
    docker exec $CNAME pgrep -f EngineCore >/dev/null 2>&1 \
      || { echo "R436_IBOOT_ENGINE_DEAD (the engine died before the seats installed -- read $D/boot.txt)"; break; }
    sleep 10
    n=$((n+1))
  done
  docker exec $CNAME grep -nE "\[r435wrap\]|\[r435\] eviction|\[r435pool\]|\[r435occ\]|NOTE-FAIL|PROBE-FAIL" /root/serve_full.log > "$D/r436_iboot_census.txt" 2>/dev/null || true
  R436_IBOOT_ATTR=$(python3 - "$D/r436_iboot_census.txt" <<'RIBEOF'
import re, sys
def rd(p):
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            return f.read()
    except Exception:
        return ""
raw = rd(sys.argv[1]).split("\n")
def fields(s):
    return dict(re.findall(r"(\w+)=(\S+)", s))
inst_raw = [l for l in raw if "[r435wrap] installed" in l]
inst = [fields(l) for l in inst_raw]
seated = [d for d in inst if d.get("seats") == "6"]
timed = [d for d in inst if d.get("timeout") == "1"]
boot = [l for l in raw if "[r435wrap] boot" in l]
armed = [l for l in raw if "[r435] eviction+lookup instrument armed" in l]
pools = [fields(l) for l in raw if "[r435pool]" in l and "PROBE-FAIL" not in l and "NOT-CENSUSED" not in l]
pool_bad = [l for l in raw if "[r435pool]" in l and ("PROBE-FAIL" in l or "NOT-CENSUSED" in l)]
occ = [l for l in raw if "[r435occ]" in l and "PROBE-FAIL" not in l]
nf = [l for l in raw if "NOTE-FAIL" in l]
pf = [l for l in raw if "PROBE-FAIL" in l]
adapters = [d for d in seated if d.get("adapter") == "2"]
epid = adapters[0].get("pid", "?") if adapters else "?"
budgets = []
for d in pools:
    b = d.get("budget", "")
    if re.fullmatch(r"\d+", b) and int(b) > 0 and d.get("be") == "LocalCPUBackend":
        budgets.append(int(b))
fails = []
if len(armed) < 3:
    fails.append("armed=" + str(len(armed)) + " (<3 -- the overlay never armed in the engine+workers; read $D/boot.txt)")
if len(seated) < 2:
    fails.append("seated=" + str(len(seated)) + " (<2 -- the store/load seats missing in the seated processes)")
if not adapters:
    fails.append("adapter_group_absent (no seated line with adapter=2 -- the EngineCore's adapter group never landed: the module-identity law class)")
if not budgets:
    fails.append("no_pool_budget (no [r435pool] row with be=LocalCPUBackend + a numeric budget)")
if not occ:
    fails.append("no_occ_samples (zero [r435occ] lines)")
if nf or pf:
    fails.append("note_fail=" + str(len(nf)) + " probe_fail=" + str(len(pf)))
for d in seated:
    if d.get("deferred") != "1" or d.get("timeout") == "1":
        fails.append("seated_but_malformed pid=" + d.get("pid", "?"))
pids = ",".join(sorted(set(d.get("pid", "?") for d in seated)))
print("R436_IBOOT_CENSUS boot=%d armed=%d installed=%d seated=%d timeout=%d pids=%s adapters=%d pools=%d pool_bad=%d occ=%d note_fail=%d probe_fail=%d" % (len(boot), len(armed), len(inst), len(seated), len(timed), pids, len(adapters), len(pools), len(pool_bad), len(occ), len(nf), len(pf)))
print("R436_IBOOT_FIELD ib_armed=%d ib_installed=%d ib_seated=%d ib_timeout=%d ib_pools=%d ib_occ=%d ib_note_fail=%d ib_probe_fail=%d ib_adapter=%d ib_engine_pid=%d" % (len(armed), len(inst), len(seated), len(timed), len(pools), len(occ), len(nf), len(pf), len(adapters), int(epid) if epid.isdigit() else 0))
for l in inst_raw:
    d = fields(l)
    m = re.search(r"\((EngineCore|Worker_TP\d|Worker) pid=(\d+)\)", l)
    pre = (m.group(1) + ":" + m.group(2)) if m else "prefix-raced"
    print("R436_IBOOT_ROLE pid=%s prefix_role=%s seats=%s adapter=%s deferred=%s timeout=%s" % (d.get("pid", "?"), pre, d.get("seats", "?"), d.get("adapter", "?"), d.get("deferred", "?"), d.get("timeout", "0")))
if epid != "?":
    print("R436_IBOOT_ENGINE_PID " + epid)
if fails:
    print("R436_IBOOT_IFAIL " + str(len(fails)) + " (" + "; ".join(fails) + ")")
else:
    print("R436_IBOOT_OK (the instrument live in " + str(len(seated)) + " seated processes; the adapter group at pid " + epid + "; " + str(len(pools)) + " pool rows, " + str(len(occ)) + " occ samples; " + str(len(timed)) + " unseated timeout lines banked)")
    print("R436_IBOOT_IFAIL 0")
RIBEOF
  ) || R436_IBOOT_ATTR="R436_IBOOT_CENSUS boot=0 armed=0 installed=0 seated=0 timeout=0 pids= adapters=0 pools=0 pool_bad=0 occ=0 note_fail=0 probe_fail=0
R436_IBOOT_FIELD ib_armed=0 ib_installed=0 ib_seated=0 ib_timeout=0 ib_pools=0 ib_occ=0 ib_note_fail=0 ib_probe_fail=0 ib_adapter=0
R436_IBOOT_IFAIL 1 (the census heredoc failed)"
  printf '%s\n' "$R436_IBOOT_ATTR" | tee -a "$D/markers.txt"
  r436_fields R436_IBOOT_FIELD "$R436_IBOOT_ATTR"
  IEP=$(printf '%s\n' "$R436_IBOOT_ATTR" | sed -n 's/^R436_IBOOT_ENGINE_PID \([0-9][0-9]*\)$/\1/p' | head -1)
  [ -n "${IEP:-}" ] && printf 'R436_IBOOT_ENGINE_PID %s\n' "$IEP" >> "$D/r436_iboot_census.txt"
  IBC=$(printf '%s\n' "$R436_IBOOT_ATTR" | sed -n 's/^R436_IBOOT_IFAIL \([0-9][0-9]*\).*/\1/p' | head -1)
  IBC=${IBC:-1}
  [ "$IBC" = "0" ] || I_FAIL=$((I_FAIL+1))
}
# ---- THE CHURN-CELL MACHINERY (the r388b design) ----
build_churn_corpus() {  # $1 = dir -- deterministic unique prompts,
  # ~8k tokens each (the probe spans ~18 LMC chunks at the dense 832,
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
  echo "R436_CHURN_BEGIN (target=$CHURN_TARGET tokens vs pool=${TOKC:-NA} -- the LRU eviction arithmetic; corpus=$CHURN_CORPUS_N prompts)"
  # PASS 1 -- the long probe through the NATIVE path (fresh: no cache
  # anywhere; the store events fire on completion)
  r436_phasemark PASS1_BEGIN
  churn_probe_pass CHURN1 "$D/churn_pass1.out"
  r436_phasemark PASS1_END
  grep -q "^CHURN1_OK" "$D/churn_pass1.out" \
    || { echo "R436_A_CHURN1: FAIL (pass 1 returned nothing -- read $D/churn_pass1.out)"; GATE_FAIL=$((GATE_FAIL+1)); CHURN_CUM=$cum; return; }
  grep -qE "LP_NAN [1-9]" "$D/churn_pass1.out" \
    && { echo "R436_A_CHURN1_NAN: FAIL (nan logprobs on the native-path probe)"; GATE_FAIL=$((GATE_FAIL+1)); }
  sleep 20   # the lag-path store flush (off-thread) completes
  STORES1=$(gcount "Stored .* out of total .* tokens")
  echo "churn_pass1_store_lines=$STORES1 (expect >= 1: the probe's prefix chunks stored to the CPU tier)" | tee -a "$D/markers.txt"
  [ "${STORES1:-0}" -ge 1 ] \
    && echo "R436_A_CHURNSTORE_OK (the STORE events fired x$STORES1 -- the lag-path capture + the mamba -> idx -> attn flush replay through the repaired walk)" \
    || { echo "R436_A_CHURNSTORE: FAIL (no store events for the probe -- the store set never captured; read the serve log store window)"; GATE_FAIL=$((GATE_FAIL+1)); }
  r436_phasemark CHURN_BEGIN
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
  r436_phasemark CHURN_END
  tail -4 "$D/churn_cum.txt"
  echo "churn_total_tokens=$cum (target $CHURN_TARGET; the GPU pool ${TOKC:-NA} -- the probe's blocks are LRU-evicted once cum exceeds the pool)" | tee -a "$D/markers.txt"
  # THE VACUITY CONTROL (the two-sided proof's negative side): ZERO
  # load events through the ENTIRE native phase -- the battery + the
  # warm-rehit + the whole churn (fresh or native-hit requests never
  # fire the instrument)
  LOADS0=$(gcount "LMCache load event: req=")
  echo "load_events_pre_pass2=$LOADS0 (must be 0 -- the instrument's vacuity control)" | tee -a "$D/markers.txt"
  [ "${LOADS0:-1}" = "0" ] \
    && echo "R436_A_LOADVACUITY_OK (ZERO load events through the whole native phase -- the instrument is not vacuous; it fires ONLY when the external path actually serves)" \
    || { echo "R436_A_LOADVACUITY: FAIL ($LOADS0 load events before pass 2 -- the instrument fired outside the LMC path; read the lines)"; GATE_FAIL=$((GATE_FAIL+1)); }
  # PASS 2 -- the SAME probe: the native blocks evicted -> local hit 0,
  # the LMC external lookup full -> THE LOAD FIRES
  r436_phasemark PASS2_BEGIN
  churn_probe_pass CHURN2 "$D/churn_pass2.out"
  r436_phasemark PASS2_END
  grep -q "^CHURN2_OK" "$D/churn_pass2.out" \
    || { echo "R436_A_CHURN2: FAIL (pass 2 returned nothing -- read $D/churn_pass2.out)"; GATE_FAIL=$((GATE_FAIL+1)); CHURN_CUM=$cum; return; }
  grep -qE "LP_NAN [1-9]" "$D/churn_pass2.out" \
    && { echo "R436_A_CHURN2_NAN: FAIL (nan logprobs on the LMC-loaded probe -- the loaded rows corrupted the path)"; GATE_FAIL=$((GATE_FAIL+1)); }
  docker exec $CNAME grep -n "LMCache load event: req=" /root/serve_full.log > "$D/load_event_lines.txt" 2>/dev/null || true
  cat "$D/load_event_lines.txt"
  LOADS2=$(wc -l < "$D/load_event_lines.txt")
  echo "load_events_after_pass2=$LOADS2 (expect >= 1 -- the retrieval must fire AND the workers survive it)" | tee -a "$D/markers.txt"
  [ "${LOADS2:-0}" -ge 1 ] \
    && echo "R436_A_CHURNLOAD_OK (THE LOAD FIRED x$LOADS2 -- the churn cell's non-vacuity proof: the probe served from the LMC store AND the workers SURVIVED the load -- the r394e death site passed, the seventh defect closed live; the r388b vacuity era CLOSED)" \
    || { echo "R436_A_CHURNLOAD: FAIL (the load never fired: cum=$cum vs pool=${TOKC:-NA} -- either the eviction fell short [honest: record + raise the churn target] or the external path broke; read $D/churn_cum.txt + the serve log)"; GATE_FAIL=$((GATE_FAIL+1)); }
  # the load-event equality law (the lockstep invariant's observable:
  # every fired line carries idx == attn -- the kit raises on mismatch,
  # so a fired mismatched line would be a contradiction)
  MISM=$(sed 's/.*attn=\([0-9][0-9]*\) idx=\([0-9][0-9]*\) extras=\([0-9][0-9]*\).*/\2 \3/' "$D/load_event_lines.txt" 2>/dev/null | awk '$1 != 0 || $2 != 0' | wc -l)
  ATTNPOS=$(sed 's/.*attn=\([0-9][0-9]*\).*/\1/' "$D/load_event_lines.txt" 2>/dev/null | awk '$1 > 0' | wc -l)
  [ "${MISM:-0}" = "0" ] && [ "${ATTNPOS:-0}" -ge 1 ] \
    && echo "R436_A_LOADEQ_OK (every fired load event carries idx=0 extras=0 -- the DENSE no-indexer form [no qsa_idx engine on this lane, one attn group: the kit prints idx=max(-1,0)=0]; $ATTNPOS fired lines with attn>0 -- the load served by the ATTENTION tier, the storable set alone, exactly the zero-ring expectation at the load path)" \
    || { echo "R436_A_LOADEQ: FAIL ($MISM fired lines with idx!=0 or extras!=0, attn_pos_lines=${ATTNPOS:-0} -- the dense lane must fire idx=0 extras=0 loads with attn>0: read $D/load_event_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }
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
      echo "R436_A_CHURNSCORE_OK (the CALIBRATED identity contract held: both records coherent by the script-class bands + answer-identity + no salad run-to-cap -- the loaded attn+idx+mamba rows preserved the ANSWER through the external path; the calibration line banked in markers.txt; the KNOWN ANSWER figures banked as secondary evidence)"
      ;;
    *)
      echo "R436_A_CHURNSCORE: FAIL (the calibrated contract broke: read the churn_class line in markers.txt -- a SALAD class on p2 [or p1: the base itself, cross-read cell B per the 2026-12-10 compare-test law] or an answer split or the 512 cap = the eighth defect's residue or a NEW class = RED)"; GATE_FAIL=$((GATE_FAIL+1))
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
    echo "R436_MIXARM_SKIPPED (no pass-1 native record -- the churn cell already recorded its failure; the mixed arm has no baseline)" | tee -a "$D/markers.txt"
    return
  fi
  build_churn_corpus2 "$D/churn2"
  docker exec $CNAME grep -n "LMCache load event: req=" /root/serve_full.log > "$D/load_event_all.txt" 2>/dev/null || true
  MIXBASE=$(wc -l < "$D/load_event_all.txt" 2>/dev/null || echo 0)
  echo "R436_MIX_BEGIN (mix_base_loads=$MIXBASE target=$CHURN_TARGET tokens -- evicts the probe's pass-2-loaded GPU blocks; corpus2=110 fresh-seed prompts; the probe's CPU chunks LRU-fresh from pass 2's pinned lookup)" | tee -a "$D/markers.txt"
  # MIX-CHURN -- fresh-seed prompts until cum >= CHURN_TARGET (the GPU
  # LRU evicts the probe's pass-2 blocks -- the newest -- LAST)
  r436_phasemark MIXCHURN_BEGIN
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
  r436_phasemark MIXCHURN_END
  tail -4 "$D/mix_churn_cum.txt"
  echo "mix_churn_total_tokens=$cum (target $CHURN_TARGET -- everything GPU-resident from pass 2 evicted)" | tee -a "$D/markers.txt"
  # MIX1 -- the probe's STRICT PREFIX: local 0 (all evicted), external
  # = the chunk-aligned prefix -> THE LOAD FIRES + MIX1's blocks become
  # GPU-resident = the shallow local layer. MIX1's own completion is a
  # RECORD (the truncation carries no question -- never compared).
  r436_phasemark MIX1_BEGIN
  churn_probe_pass MIX1 "$D/mix1_pass.out" "$D/churn/mix1_probe.json"
  r436_phasemark MIX1_END
  grep -q "^MIX1_OK" "$D/mix1_pass.out" \
    || { echo "R436_A_MIX1: FAIL (the strict-prefix probe returned nothing -- read $D/mix1_pass.out)"; GATE_FAIL=$((GATE_FAIL+1)); return; }
  grep -qE "LP_NAN [1-9]" "$D/mix1_pass.out" \
    && { echo "R436_A_MIX1_NAN: FAIL (nan logprobs on the prefix probe)"; GATE_FAIL=$((GATE_FAIL+1)); }
  docker exec $CNAME grep -n "LMCache load event: req=" /root/serve_full.log > "$D/load_event_all.txt" 2>/dev/null || true
  MIXTOT=$(wc -l < "$D/load_event_all.txt" 2>/dev/null || echo 0)
  MIX1_LOADS=$(( MIXTOT - MIXBASE ))
  echo "mix1_load_events=$MIX1_LOADS (expect >= 1: the prefix's external load -- the shallow layer)" | tee -a "$D/markers.txt"
  [ "${MIX1_LOADS:-0}" -ge 1 ] \
    && echo "R436_A_MIX1LOAD_OK (MIX1's external load fired x$MIX1_LOADS -- the strict prefix served from the LMC store)" \
    || { echo "R436_MIX1LOAD_OPEN (0 loads for MIX1 in the carried count -- the attribution block below resolves the class from the instrument's own [r435match]/[r435alloc]/load-event lines)"; R436_MIX1_OPEN=1; r436_mix1_attr; case "$R436_MIX1_CLASS" in L|C) echo "R436_MIX1_CONTINUE (class $R436_MIX1_CLASS is benign -- L the load-line log race [ret>0 with the load events in the instrument window], C the native local prefix covered the span [the shallow layer resident]; MIX2 runs)";; *) GATE_FAIL=$((GATE_FAIL+1)); return;; esac; }
  # MIX2 -- the FULL probe: local = MIX1's block-aligned resident span,
  # external = the DEEPER TAIL -> THE MASKED MIXED ASSEMBLY
  r436_phasemark MIX2_BEGIN
  churn_probe_pass MIX2 "$D/mix2_pass.out" "$D/churn/churn_probe.json"
  r436_phasemark MIX2_END
  grep -q "^MIX2_OK" "$D/mix2_pass.out" \
    || { echo "R436_A_MIX2: FAIL (the full probe returned nothing -- read $D/mix2_pass.out)"; GATE_FAIL=$((GATE_FAIL+1)); return; }
  grep -qE "LP_NAN [1-9]" "$D/mix2_pass.out" \
    && { echo "R436_A_MIX2_NAN: FAIL (nan logprobs on the mixed-assembly probe -- the loaded tail corrupted the path)"; GATE_FAIL=$((GATE_FAIL+1)); }
  docker exec $CNAME grep -n "LMCache load event: req=" /root/serve_full.log > "$D/load_event_all.txt" 2>/dev/null || true
  MIXTOT=$(wc -l < "$D/load_event_all.txt" 2>/dev/null || echo 0)
  MIX2_LOADS=$(( MIXTOT - MIXBASE - MIX1_LOADS ))
  echo "mix2_load_events=$MIX2_LOADS (expect >= 1: the DEEPER TAIL from the LMC store -- the mixed assembly)" | tee -a "$D/markers.txt"
  [ "${MIX2_LOADS:-0}" -ge 1 ] \
    && echo "R436_A_MIX2LOAD_OK (MIX2's tail load fired x$MIX2_LOADS -- LOCAL + EXTERNAL in one request, the #4247 class probed)" \
    || { echo "R436_A_MIX2LOAD: FAIL (0 tail loads for MIX2 -- the local layer swallowed the whole external span [joint == local: the mask-depth boundary] OR the store lookup missed; read $D/load_event_all.txt + $D/mix2_pass.out)"; GATE_FAIL=$((GATE_FAIL+1)); return; }
  # THE ARITHMETIC TRIPLE (the mask-depth law): PASS2_ATTN (the full-
  # external span, local 0) - MIX2_ATTN (the tail-only span, local =
  # MIX1's resident blocks) ~= MIX1's chunk-aligned external span
  # (MIX1_ATTN). Tolerance one chunk (832 -- the DENSE chunk) for the mamba boundary
  # clamp's chunk drift.
  if [ "${R436_MIX1_OPEN:-0}" = "1" ]; then
    echo "R436_A_MIXARITH_SKIPPED (MIX1's carried load count was 0 -- class $R436_MIX1_CLASS; the mask-depth triple needs MIX1's load-event attn lines, absent in the open class; the attribution block above names the class)" | tee -a "$D/markers.txt"
  else
  local MIX1_END=0
  MIX1_END=$(( MIXBASE + MIX1_LOADS ))
  PASS2_ATTN=$(sed -n "${MIXBASE}p" "$D/load_event_all.txt" 2>/dev/null | sed 's/.*attn=\([0-9][0-9]*\).*/\1/')
  MIX1_ATTN=$(sed -n "$((MIXBASE+1)),${MIX1_END}p" "$D/load_event_all.txt" 2>/dev/null | sed 's/.*attn=\([0-9][0-9]*\).*/\1/' | tail -1)
  MIX2_ATTN=$(sed -n "$((MIX1_END+1)),${MIXTOT}p" "$D/load_event_all.txt" 2>/dev/null | sed 's/.*attn=\([0-9][0-9]*\).*/\1/' | tail -1)
  case "$PASS2_ATTN" in ''|*[!0-9]*) PASS2_ATTN=0;; esac
  case "$MIX1_ATTN" in ''|*[!0-9]*) MIX1_ATTN=0;; esac
  case "$MIX2_ATTN" in ''|*[!0-9]*) MIX2_ATTN=0;; esac
  echo "mix_arithmetic: pass2_attn=$PASS2_ATTN mix2_attn=$MIX2_ATTN mix1_attn=$MIX1_ATTN (mask_depth=$(( PASS2_ATTN - MIX2_ATTN )) vs mix1_attn=$MIX1_ATTN, tolerance 832)" | tee -a "$D/markers.txt"
  python3 -c 'import sys
a, b, c = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
sys.exit(0 if abs((a - b) - c) <= 832 and a > b > 0 else 1)' \
    "$PASS2_ATTN" "$MIX2_ATTN" "$MIX1_ATTN" \
    && echo "R436_A_MIXARITH_OK (the mask-depth law held: pass2_attn=$PASS2_ATTN - mix2_attn=$MIX2_ATTN = $(( PASS2_ATTN - MIX2_ATTN )) ~= mix1_attn=$MIX1_ATTN -- the local layer masked EXACTLY the shallow span, the external landed the deeper tail: THE MIXED ASSEMBLY PROVEN BY TELEMETRY)" \
    || { echo "R436_A_MIXARITH: FAIL (pass2=$PASS2_ATTN mix2=$MIX2_ATTN mix1=$MIX1_ATTN -- the spans do not decompose; read $D/load_event_all.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }
  fi
  # THE EXTRAS=0 CENSUS on every fired line so far (the dense single-
  # attn-group record -- gated here because a NONZERO extras on the dense
  # would mean the group census changed = a defect, and extras>0 with
  # attn==idx would still pass the equality law -- this is the only
  # place the extras field is censused)
  MIXEXTRA=$(sed -n "1,${MIXTOT}p" "$D/load_event_all.txt" 2>/dev/null | grep -vc "extras=0 " || true)
  [ "${MIXEXTRA:-0}" = "0" ] \
    && echo "R436_A_MIXEXTRAS_OK (every fired load event carries extras=0 -- the dense single-attn-group record held through the mixed path (no extras engines on the qwen3.8 lane))" \
    || { echo "R436_A_MIXEXTRAS: FAIL ($MIXEXTRA fired lines without extras=0 -- the dense lane must carry NO extras engines; the group census changed = read the boot census)"; GATE_FAIL=$((GATE_FAIL+1)); }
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
      echo "R436_A_MIXSCORE_OK (the CALIBRATED mixed-source contract held: the native anchor + the mixed-assembled record both coherent by the script-class bands + answer-identity + no salad run-to-cap -- the #4247 corruption class closed at the score level on the fork kit; byte + length comparisons banked)"
      ;;
    *)
      echo "R436_A_MIXSCORE: FAIL (the calibrated mixed-source contract broke: read the mix_class line in markers.txt -- a SALAD class on MIX2 [or the anchor p1: the base itself, cross-read cell B per the 2026-12-10 compare-test law] or an answer split or the 512 cap = the #4247 signature = RED; read $D/mix2_pass.out + $D/load_event_all.txt)"; GATE_FAIL=$((GATE_FAIL+1))
      ;;
  esac
  # the bank evidence (records, never gates): MIX1's full completion +
  # the mix load-event lines + the hit-rate tail
  cp "$D/load_event_all.txt" "$D/mix_load_events.txt" 2>/dev/null || true
  docker exec $CNAME grep -n "Prefix cache hit rate" /root/serve_full.log | tail -6 > "$D/mix_hitrate.txt" 2>/dev/null || true
  MIX_CUM=$cum
}

# ============================== MAIN ==============================
# ---- preflight: the staged bytes pinned (the shipper staged + verified;
# this re-pins -- a drifted stage refuses BEFORE any GPU work) ----
GOTSS=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1)
case "$GOTSS" in
  "$SERVE_MD5") ;;
  *) echo "R436_SERVESCRIPT_REFUSED (md5 $GOTSS != $SERVE_MD5 -- the committed build with the RESTORED index-share knob; run tools/ar/r436_ship_validation.sh first)"; exit 1 ;;
esac
GOTDET=$(md5sum $OVERLAY_DET 2>/dev/null | cut -d' ' -f1)
case "$GOTDET" in
  "$DET_MD5") ;;
  *) echo "R436_DET_REFUSED (md5 $GOTDET != $DET_MD5 -- the r435 instrument overlay; run the shipper first)"; exit 1 ;;
esac
GOTAD=$(md5sum $ADAPTER_PATCH 2>/dev/null | cut -d' ' -f1)
case "$GOTAD" in
  "$ADAPTER_MD5") ;;
  *) echo "R436_ADAPTER_REFUSED (md5 $GOTAD != $ADAPTER_MD5 -- the committed patched adapter; run the shipper first)"; exit 1 ;;
esac
[ -f $R/r262_w14_restore.sh ] || { echo "R436_NO_RESTORE_RECIPE ($R/r262_w14_restore.sh -- ship it first)"; exit 1; }
docker image inspect "$IMG" >/dev/null 2>&1 || { echo "R436_NO_IMAGE ($IMG -- not on this rig)"; exit 1; }
MF_SHA=$(docker run --rm --entrypoint /bin/bash "$IMG" -c 'grep -o "p74t_fork_sha=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null) || MF_SHA=""
echo "$MF_SHA" | grep -q "$PIN" \
  || { echo "R436_MANIFEST_STALE ($MF_SHA vs $PIN -- not the p74t build)"; exit 1; }
# the in-image kit census (NO binds: the INSTALLED bytes -- the r418
# shadow MUST be the committed 6c4dd9f4 [the r429 wrap rides it; NO
# XFER bind this leg]; the installed detector/adapter are informational
# -- the boot binds override them)
docker run --rm --network none --entrypoint /bin/bash "$IMG" -c "md5sum $KP/lmc_twohs_transfer.py $KP/lmc_kvfmt_detector.py $KP/vllm_v1_adapter.py" > "$D/image_kit_census.txt" 2>&1 || true
grep -q "$XFER_MD5" "$D/image_kit_census.txt" \
  || { echo "R436_SHADOW_ABSENT (the in-image r418 shadow is NOT the committed 6c4dd9f4 -- read $D/image_kit_census.txt; the r429 wrap depends on it)"; exit 1; }
echo "R436_PREFLIGHT_OK (serve=$SERVE_MD5 overlay=$DET_MD5 adapter=$ADAPTER_MD5 shadow=$XFER_MD5-in-image image=$IMG @ $PIN)"

# ---- THE EMBEDDED KITPROOF (the r434 law: prove the binds IMPORTABLE
# + ARMED on the image's own venv, over the FINAL overlay bytes, BEFORE
# touching W14 or the GPU; GPU-less, --network none, W14 untouched; the
# buffering/os._exit law: python -u in the driver) ----
cat > "$D/r436_kitproof.py" <<'KPEOF'
import importlib
import inspect
import os
import sys
import threading
import types

ARM = os.environ.get("VLLM_ARC_R435_EVICT") == "1"


def build(cls, vals):
    # construct with the keys the signature names (never a guessed arity)
    names = [p for p in inspect.signature(cls.__init__).parameters
             if p != "self"]
    return cls(**{p: vals[p] for p in names if p in vals})


def orig(w, name):
    for c in getattr(w, "__closure__", None) or ():
        v = c.cell_contents
        if isinstance(v, types.FunctionType) and v.__name__ == name:
            return v
    return None


try:
    from vllm_gaudi.xpu.patches.lmcache_hma_connector import (
        _install_src_overrides,
    )
    _install_src_overrides()
    print("KITPROOF src_overrides_installed")
    d = importlib.import_module(
        "vllm_gaudi.xpu.patches.lmcint.lmc_kvfmt_detector")
    a = importlib.import_module(
        "vllm_gaudi.xpu.patches.lmcint.vllm_v1_adapter")
    t = importlib.import_module(
        "vllm_gaudi.xpu.patches.lmcint.lmc_twohs_transfer")
    print("KITPROOF det_import ok arm_r435=%s arm_r429=%s rebind=%d" % (
        getattr(d, "_R435_ARM", None), getattr(d, "_KV_ARM", None),
        hasattr(d, "_r435_note_key")))
    print("KITPROOF adapter_import ok impl=%s xfer_install=%s" % (
        hasattr(a, "LMCacheConnectorV1Impl"), hasattr(t, "_install")))
    if not ARM:
        base_note = getattr(d, "_kv_note_key", None)
        print("INERT arm_r435=%s note_is_base=%d" % (
            getattr(d, "_R435_ARM", None),
            int(getattr(base_note, "__name__", "") == "_kv_note_key")))
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    import time

    # the late imports a worker's engine build brings (here by hand)
    for m in ("lmcache.v1.token_database", "lmcache.v1.cache_engine",
              "lmcache.v1.storage_backend.storage_manager",
              "lmcache.v1.storage_backend.local_cpu_backend",
              "lmcache.v1.storage_backend.cache_policy.lru"):
        importlib.import_module(m)
    import lmcache.v1.cache_engine as ce
    import lmcache.v1.storage_backend.cache_policy.lru as lru
    import lmcache.v1.storage_backend.local_cpu_backend as lcb
    import lmcache.v1.storage_backend.storage_manager as smm

    # THE CENSUS STAND-IN (the launch-3 class, proven HERE GPU-less): the
    # pool census + fill sampler never started live -- a role guess
    # encoded as an import test ("vllm.v1.engine.core" not in
    # sys.modules) that the platform's r421 exec-hook made false in every
    # process. The thread now starts in every armed process; this stand-in
    # is the shape _r435_rows() reads (LMCacheEngineBuilder._instances ->
    # storage_manager.storage_backends -> backend.cache_policy) -- the
    # census thread must find it, print its [r435pool] row with the
    # budget below, and the sampler must print [r435occ] within the 7-s
    # wait (the real backends arrive only with a worker's engine build)
    class Cfg:
        max_local_cpu_size = 4
        chunk_size = 256

    class Back:
        cache_policy = build(lru.LRUCachePolicy, {})
        use_hot = True
        config = Cfg()
        layerwise = False
        memory_allocator = types.SimpleNamespace(size=1024)
        hot_cache = {}

        def get_full_chunk_size_bytes(self):
            return 4096

        def calculate_chunk_budget(self):
            return 1024

    ce.LMCacheEngineBuilder._instances["vllm-instance-r435proof"] = (
        types.SimpleNamespace(
            storage_manager=types.SimpleNamespace(
                storage_backends={"LocalCPUBackend": Back()}),
            gpu_connector=None))

    # the r429 seats by hand (offline the poll has no engine build to wait
    # for): the engine seats must land ONLY over these
    print("KITPROOF r429_lmcache_seats %r" % (d._kv_install_lmcache(),))

    class FC:
        def __init__(self, v):
            self.v = v

        def lookup(self, tokens, lookup_id=None, request_configs=None):
            return self.v

    class Self:
        lookup_client = FC(5760)
        _mamba_lookup_client = FC(5760)

    class Req:
        request_id = "proof-req"
        num_tokens = 6176

    def fake_match(self, request, n):
        # a stand-in body that CALLS the clients (the recording's exercise)
        at = self.lookup_client.lookup(request)
        mm = self._mamba_lookup_client.lookup(request)
        return min(at, mm) - n

    s = Self()
    w = d._r435_wrap_match(fake_match)
    r = w(s, Req(), 0)
    left = sum("lookup" in o.__dict__
               for o in (s.lookup_client, s._mamba_lookup_client))
    print("KITPROOF match_form ok ret=%r lookup_left=%d" % (r, left))
    assert r == 5760, r

    class K:
        chunk_hash = 123456789
        layer_id = 0

    pol = build(lru.LRUCachePolicy, {})
    got = pol.get_evict_candidates({}, 1)
    pol.update_on_force_evict(K())
    print("KITPROOF evict_forms ok got=%r" % (got,))

    try:
        import torch
        from lmcache.utils import CacheEngineKey
        # dtype is a torch.dtype (utils.py:423), validated against the
        # TORCH_DTYPE_TO_STR_DTYPE keys -- never a string
        k = build(CacheEngineKey, dict(model_name="m", world_size=2,
                                       worker_id=0, chunk_hash=123456789,
                                       dtype=torch.float16,
                                       request_configs=None))
        lk = k.split_layers(1)[0]
        hot = {k: 1}
        print("KITPROOF rekey layer_type=%s eq=%d in_chunk_dict=%d "
              "hash_eq=%d" % (type(lk).__name__, int(lk == k),
                              int(lk in hot), int(hash(lk) == hash(k))))
    except Exception as e:  # noqa: BLE001
        print("KITPROOF rekey FAIL %r" % (e,))

    time.sleep(7.0)  # the poll's 5-s stability + margin
    # THE MODULE-IDENTITY LAW (the first armed proof's own defect): the
    # scheduler's class lives in sys.modules[_MX_ADAPTER] -- the VENDORED
    # name the src-override finder serves -- NOT in the kit-path module
    # object; read the marks there, and record the identity facts
    am = sys.modules[d._MX_ADAPTER]
    print("KITPROOF adapter_identity same_module=%d v1_is_impl=%d "
          "impl_mro=%s" % (
              int(am is a),
              int(getattr(am, "LMCacheConnectorV1", None)
                  is getattr(am, "LMCacheConnectorV1Impl", None)),
              ",".join(c.__name__ for c in am.LMCacheConnectorV1Impl.__mro__[:3])))
    marks = {
        "cand": lru.LRUCachePolicy.__dict__.get("get_evict_candidates"),
        "fevict": lru.LRUCachePolicy.__dict__.get("update_on_force_evict"),
        "remove": lcb.LocalCPUBackend.__dict__.get("remove"),
        "sm_contains": smm.StorageManager.__dict__.get("contains"),
        "eng_lookup": ce.LMCacheEngine.__dict__.get("lookup"),
        "eng_store": ce.LMCacheEngine.__dict__.get("store"),
        "adapter_match": am.LMCacheConnectorV1Impl.__dict__.get(
            "get_num_new_matched_tokens"),
        "adapter_alloc": am.LMCacheConnectorV1Impl.__dict__.get(
            "update_state_after_alloc"),
    }
    print("KITPROOF seats %s" % " ".join(
        "%s=%d" % (k2, int(getattr(v, "_arc_r435_mark", False)))
        for k2, v in marks.items()))
    for name in ("adapter_match", "adapter_alloc", "eng_lookup", "eng_store"):
        o = orig(marks[name], marks[name].__name__)
        print("KITPROOF sig %s %s" % (name, inspect.signature(o)
                                      if o is not None else "NOT-FOUND"))
    # THE CENSUS THREAD START (the launch-3 regression pin): the thread
    # must be ALIVE past the 7-s wait (it found the stand-in and is in its
    # sampler loop; a dead thread = a raised census = the silent family).
    # engine_core_in_sys_modules is a RECORDED FACT, never a gate: under
    # the retired import-test condition THIS proof context decided whether
    # the thread started here while the live rig decided otherwise.
    census_n = sum(1 for t in threading.enumerate() if t.name == "r435c")
    print("KITPROOF census_thread alive=%d engine_core_in_sys_modules=%d "
          "proc=%s" % (
              census_n,
              int("vllm.v1.engine.core" in sys.modules),
              __import__("multiprocessing").current_process().name))
except Exception as e:  # noqa: BLE001
    print("KITPROOF FAIL %r" % (e,))
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
KPEOF
GOTKP=$(md5sum "$D/r436_kitproof.py" 2>/dev/null | cut -d' ' -f1)
case "$GOTKP" in
  "$KITPROOF_MD5") ;;
  *) echo "R436_KITPROOF_EMBED_FAIL (md5 $GOTKP != $KITPROOF_MD5 -- the embedded proof drifted from the measured bytes)"; exit 1 ;;
esac
docker run --rm --network none \
  -v "$OVERLAY_DET":$KP/lmc_kvfmt_detector.py:ro \
  -v "$ADAPTER_PATCH":$KP/vllm_v1_adapter.py:ro \
  -v "$D/r436_kitproof.py":/r436_kitproof.py:ro \
  --entrypoint /bin/bash "$IMG" -c '/opt/venv/bin/python -u /r436_kitproof.py 2>&1' > "$D/kitproof_inert.txt" 2>&1
KPIRC=$?
if grep -q "KITPROOF FAIL" "$D/kitproof_inert.txt" || [ "$KPIRC" != "0" ]; then
  echo "R436_KITPROOF_INERT_FAIL (rc=$KPIRC -- read $D/kitproof_inert.txt)"; exit 1
fi
grep -q "INERT arm_r435=False" "$D/kitproof_inert.txt" \
  || { echo "R436_KITPROOF_INERT_SHAPE (no INERT marker -- read $D/kitproof_inert.txt)"; exit 1; }
KPI35=$(grep -c "\[r435" "$D/kitproof_inert.txt" || true); KPI35=$(echo "${KPI35:-0}" | head -1)
[ "$KPI35" = "0" ] \
  || { echo "R436_KITPROOF_INERT_LEAK ($KPI35 r435-family lines with NO arm env -- the ARM law violated: read $D/kitproof_inert.txt)"; exit 1; }
docker run --rm --network none \
  -e VLLM_ARC_R429_LADDER=1 -e VLLM_ARC_R435_EVICT=1 \
  -v "$OVERLAY_DET":$KP/lmc_kvfmt_detector.py:ro \
  -v "$ADAPTER_PATCH":$KP/vllm_v1_adapter.py:ro \
  -v "$D/r436_kitproof.py":/r436_kitproof.py:ro \
  --entrypoint /bin/bash "$IMG" -c '/opt/venv/bin/python -u /r436_kitproof.py 2>&1' > "$D/kitproof_armed.txt" 2>&1
KPARC=$?
if grep -q "KITPROOF FAIL" "$D/kitproof_armed.txt" || [ "$KPARC" != "0" ]; then
  echo "R436_KITPROOF_ARMED_FAIL (rc=$KPARC -- read $D/kitproof_armed.txt)"; exit 1
fi
grep -q "arm_r435=True arm_r429=True rebind=1" "$D/kitproof_armed.txt" \
  || { echo "R436_KITPROOF_ARMED_SHAPE (the arms did not flip -- read $D/kitproof_armed.txt)"; exit 1; }
grep -q "installed seats=6 adapter=2 deferred=1" "$D/kitproof_armed.txt" \
  || { echo "R436_KITPROOF_ARMED_WEAK (no terminal poll line seats=6 adapter=2 -- read $D/kitproof_armed.txt)"; exit 1; }
grep -q "adapter_match=1 adapter_alloc=1" "$D/kitproof_armed.txt" \
  || { echo "R436_KITPROOF_ARMED_SEATS (the adapter match/alloc seats missing -- read $D/kitproof_armed.txt)"; exit 1; }
# THE CENSUS-THREAD PROOF (the launch-3 regression pin -- the pool/occ
# families were SILENT for a whole live leg while every other family ran:
# the census thread never started behind a dead import-test role guess.
# Proven here, GPU-less, before any boot: the thread ALIVE past the wait +
# the [r435pool] row over the stand-in backend with its exact budget +
# at least one [r435occ] sample -- the emission path end-to-end)
grep -q "KITPROOF census_thread alive=1 " "$D/kitproof_armed.txt" \
  || { echo "R436_KITPROOF_ARMED_NOCENSUS (the census thread is not alive past the wait -- read $D/kitproof_armed.txt)"; exit 1; }
grep -q "\[r435pool\] eng=r435proof tier=attn be=LocalCPUBackend .*policy=LRUCachePolicy .*budget=1024 .*hot=0 pid=" "$D/kitproof_armed.txt" \
  || { echo "R436_KITPROOF_ARMED_NOPOOLROW (no [r435pool] row over the stand-in backend -- the census never found a policy-bearing backend; read $D/kitproof_armed.txt)"; exit 1; }
grep -q "\[r435occ\] t=.*attn/LocalCPUBackend=0 pid=" "$D/kitproof_armed.txt" \
  || { echo "R436_KITPROOF_ARMED_NOOCC (no [r435occ] sample over the stand-in backend -- the fill sampler never ticked; read $D/kitproof_armed.txt)"; exit 1; }
echo "R436_KITPROOF_OK (both arms green over the FINAL overlay bytes: INERT [arm_r435=False, zero r435-family lines] + ARMED [arm_r435=True rebind=1, seats=6 adapter=2 deferred=1, the adapter match/alloc seats, THE CENSUS THREAD alive=1 + the r435proof pool row budget=1024 + its occ sample]; banked kitproof_inert.txt + kitproof_armed.txt)"

# ---- THE HOT-CHAIN HEAD REMOVAL (the owner's hot-chain law: a prior
# leg may leave an arc container parked SERVING with W14 down; this
# leg's binds are creation-time and the CPU store must start EMPTY, so
# every leg boots FRESH; the W14 stop gate below reads the port's
# owner AFTER the head is gone) ----
if docker ps -a --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
  echo "R436_CHAIN_HEAD_REMOVED ($(docker ps -a --format '{{.Names}} {{.Status}}' | grep '^arc-' | tr '\n' ' '))- a prior hot-chain head; removed for a FRESH boot)"
  docker rm -f $(docker ps -a --format '{{.Names}}' | grep '^arc-') >/dev/null 2>&1 || true
fi

# ---- THE ARC QUIESCE (the owner's hot-chain law: same image + a NEW
# POSTURE -> arc stop -> the GPU-free wait + the settle period -> the next
# boot, W14 untouched. The parked head's engine died at the rm above; the
# driver's memory reclaim can lag the kill -- the xe-blitter-reset class
# [the w14 bcs lesson]. Bounded: 24x5 s of GPU-free polling + a 60 s
# settle; a busy timeout is RECORDED, never a stop -- the boot census owns
# the failure class) ----
QGPU=0; QN=0
while [ $QN -lt 24 ]; do
  MB0=$(xpu-smi dump --device 0 --metrics MEMORY --number 1 2>/dev/null | tail -1 | awk -F',' '{printf "%d", $5}')
  MB1=$(xpu-smi dump --device 1 --metrics MEMORY --number 1 2>/dev/null | tail -1 | awk -F',' '{printf "%d", $5}')
  if [ "${MB0:-99999}" -lt 2000 ] && [ "${MB1:-99999}" -lt 2000 ]; then QGPU=1; break; fi
  sleep 5; QN=$((QN+1))
done
sleep 60
echo "R436_ARC_QUIESCE gpu_free=$QGPU polls=$QN settle=60 $(date -u +%H:%M:%SZ) (the post-kill GPU reclaim window before the dense boot; gpu_free=0 [busy timeout] is a recorded finding -- read the boot census if the boot then fails)"
# ---- W14 stop (owns host port 8000; stopped, never killed) ----
# VERIFIED r427 (the attempt-1 record): a stop whose host lines a
# quoting defect swallowed left W14 serving port 8000 -- the arc server
# died on "Address already in use" and every face measured W14's
# engine. The stop is a GATE: the leg STOPS unless radiance-test is
# gone AND host port 8000 has no listener (the EXIT trap restores W14).
docker stop radiance-test >/dev/null 2>&1
R436_W14_TOUCHED=1  # the trap's restore gate: past the STOP the leg OWNS
                    # the W14 restore; every earlier refusal leaves the
                    # rig untouched and must NOT restore (launch 2: the
                    # trap fired a full 5-min W14 reboot on a clean
                    # preflight refusal that never touched it)
if docker ps --format '{{.Names}}' | grep -qx radiance-test; then
  echo "R436_W14_STOP: FAIL (radiance-test still running after docker stop -- never boot the arc server beside the port owner; the leg STOPS HERE, the trap restores W14)"; exit 1
fi
command -v ss >/dev/null 2>&1 \
  || { echo "R436_W14_STOP: FAIL (ss absent -- the host port gate cannot read; never boot blind; the leg STOPS HERE, the trap restores W14)"; exit 1; }
if ss -ltn 2>/dev/null | grep -qE ':8000[[:space:]]'; then
  echo "R436_W14_STOP: FAIL (host port 8000 still has a listener after the W14 stop -- an unknown server owns the port; never boot beside it; the leg STOPS HERE, the trap restores W14)"; exit 1
fi
echo "R436_W14_STOPPED $(date -u +%H:%M:%SZ) (verified: no radiance-test process, host port 8000 unbound)"
KM=$(kmark)
echo "R436_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG model=$MODELM ARC_GRAPH=1 ARC_SPEC=3 ARC_FP8=1 kv=fp8_e4m3-default LMC=default-ON arm=VLLM_ARC_R435_EVICT=1+VLLM_ARC_R429_LADDER=1 bank=$D (THE DENSE qwen3.8 CHURN-CELL LOAD PROOF -- THE ZERO-RING EXPECTATION: the r394i-authored churn machinery on the DENSE lane over the r435 instrument vehicle, the r433 ctrl posture VERBATIM [ARC_MODEL=qwen3.8-27b-fp8 ARC_GRAPH=1 ARC_SPEC=3 ARC_FP8=1, kv fp8_e4m3 by serve default, LMC default-ON, NO qwen4-lane knobs]; the deliverables = THE DENSE LOAD PROOF [the load FIRES on the dense lane: pass-2 load events with attn>0, idx=0 extras=0 -- the storable tiers alone] + THE ZERO-RING EXPECTATION [zero scratch/ring materialization + zero qsa_idx engines -- the r404 section-H scratch-ring law live] + THE DENSE TOPOLOGY CENSUS [kv_shape=(17,2,832,2,256), attn layers=17 mamba layers=48, the r43xfer/r43kvfmt transfer markers -- first-use lines, censused POST-BATTERY] + the carried closures [the MIX1 attribution + the eviction census + the EXTHR field]; the honest expected shape: the MIX1 class-B structural miss RE-FIRES [the dense hybrid-GDN model carries the SAME mamba capture rule -- MIX1 5760 tokens precedes the first boundary snapshot] and the p2-SALAD consumer class stays KNOWN-OPEN, so the lane RED over a GREEN instrument is this leg EXPECTED shape, every OTHER gate green)"
free -g > "$D/ram_before.txt" 2>/dev/null || true
docker rm -f $CNAME >/dev/null 2>&1 || true
env ARC_IMAGE=$IMG ARC_NAME=$CNAME \
    ARC_MODEL=$MODELM ARC_SERVED=$SERVED \
    ARC_GRAPH=1 ARC_SPEC=3 ARC_FP8=1 \
    ARC_PD_LMCDIAG_DET=$OVERLAY_DET \
    ARC_PD_LMCDIAG_AD=$ADAPTER_PATCH \
    VLLM_ARC_R429_LADDER=1 \
    VLLM_ARC_R435_EVICT=1 \
    bash $R/serve_arc_b70.sh > "$D/boot.txt" 2>&1
grep -q "ARC_SERVE_P7 textonly=0 compile=default topk=default plecache=default idxdtype=default" "$D/boot.txt" \
  || { echo "R436_P7LINE: FAIL (the dense P7 census must show the qwen3.8 defaults -- read $D/boot.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED .*served=qwen3.8-27b-fp8 .*quant=fp8 .*graph=1 spec=3 gmu=0.8 .*fp8=1 " "$D/boot.txt" \
  || { echo "R436_LAUNCH: FAIL (the dense launch line: served=qwen3.8-27b-fp8 quant=fp8 graph=1 spec=3 gmu=0.8 fp8=1 -- read $D/boot.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_SKIN family=qwen" "$D/boot.txt" \
  || { echo "R436_SKIN: FAIL (the skin law: family=qwen REQUIRED on the dense qwen3.8 lane -- NEVER qwen4: read $D/boot.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_KNOBS dtype=float16 kvdtype=fp8_e4m3" "$D/boot.txt" \
  || { echo "R436_KNOBS: FAIL (the dense knobs line: dtype=float16 [the serve default] + kvdtype=fp8_e4m3 [the serve default]: read $D/boot.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "NOTE: ARC_LMC" "$D/boot.txt" \
  && { echo "R436_LMC_NOTE: FAIL (an ARC_LMC NOTE line on the dense fp8 lane -- fp8_e4m3 is not an MX lane; a NOTE here is a posture drift: read $D/boot.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }
if boot_wait "r436_dense_load"; then
  echo "R436_BOOT_OK (health-200 -- the instrument overlay + the patched adapter mounted: the two binds over the installed kit paths, the image bytes untouched) $(date -u +%H:%M:%SZ)"
else
  echo "R436_BOOT: FAIL (the leg did not reach health -- the overlay class: read $D/boot.txt; the overlay + adapter derive from the COMMITTED bytes [the preflight md5-gated], so a boot death here is the knob/mount class, never the image) $(date -u +%H:%M:%SZ)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# r427: THE IDENTITY GATE IS A HARD STOP (the attempt-1 record): W14's own
# health-200 answered boot_wait while the arc server lay dead on "Address
# already in use" -- this gate FAILED and the leg merely COUNTED it: every
# cell measured W14's engine. The responder on host port 8000 must be THIS
# leg's identity AND this leg's own live EngineCore; anything else stops
# the leg (the EXIT trap restores W14).
if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED" \
   && docker exec $CNAME pgrep -f EngineCore >/dev/null 2>&1; then
  echo "R436_IDENTITY_OK (the responder on host port 8000 is $CNAME's own live EngineCore at the identity $SERVED)"
else
  echo "R436_IDENTITY: FAIL (the responder on host port 8000 is NOT this leg's own live EngineCore at the identity $SERVED -- ANOTHER SERVER OWNS THE PORT or the engine died; every cell would measure the wrong engine; the leg STOPS HERE, the trap restores W14; read $D/boot.txt + $CNAME:/root/serve_full.log)"; exit 1
fi
R436_CHAIN=1
# ---- cell A THE SPEC GATES (the wheel's own recorded boot surfaces;
# every form byte-derived, never guessed) ----
ARGS3=0
for pat in "'speculative_config': {'method': 'mtp'" \
           "'num_speculative_tokens': 3" \
           "'draft_sample_method': 'probabilistic'"; do
  if [ "$(gcount "$pat")" -ge 1 ]; then ARGS3=$((ARGS3+1)); fi
done
ARGXS=$(gcount "'index_share_for_mtp_iteration'")
echo "spec_args_echo_fields=$ARGS3/3 index_share_fields=$ARGXS" | tee -a "$D/markers.txt"
if [ "$ARGS3" = "3" ] && [ "$ARGXS" = "0" ]; then
  echo "R436_ARGS_SPEC_OK (the api_utils non-default args echo carries the dense composed CLI JSON: method mtp + num_speculative_tokens 3 + draft_sample_method probabilistic -- AND ZERO index_share fields: the qwen4 recipe knob ABSENT from the dense posture -- the r433 ctrl posture VERBATIM)"
else
  echo "R436_ARGS_SPEC: FAIL ($ARGS3/3 dense composed-posture fields, index_share_fields=$ARGXS -- read $D/boot.txt; a MISSING field means the spec composition broke; a PRESENT index_share field means a qwen4-lane knob leaked into the dense posture -- never boot the dense lane under qwen4 recipe knobs)"; GATE_FAIL=$((GATE_FAIL+1))
fi
ECSP=$(gcount "speculative_config=SpeculativeConfig(method='mtp'")
ECNP=$(gcount "num_spec_tokens=3")
if [ "${ECSP:-0}" -ge 1 ] && [ "${ECNP:-0}" -ge 1 ]; then
  echo "R436_ECHO_SPEC_OK (the EngineCore echo: speculative_config=SpeculativeConfig(method='mtp', ...) x$ECSP + num_spec_tokens=3 x$ECNP -- the config object the engine constructed)"
else
  echo "R436_ECHO_SPEC: FAIL (EngineCore echo spec-config lines='$ECSP' npredict='$ECNP')"; GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- THE DENSE TOPOLOGY + ZERO-RING CENSUS (this rung's deliverable
# face): the dense lane's storable set is the 17-layer attn group + the
# mamba tier ONLY -- the QSA compressor ring is a SCRATCH group (r404
# section H: a scratch group covers no tokens; registration forms no
# info and no kernel group) so the load path must be served by the
# storable tiers alone. The census reads the ENGINE's log at the
# healthy boot ----
docker exec $CNAME grep -nE "LMCache hybrid mode|Hybrid model: forcing|kv_shape=|Creating LMCacheEngine instance|CircularBufferSpec|is_scratch_spec|prefix_cacheable|participates_in_prefix_caching|r43kvfmt|r43xfer" /root/serve_full.log > "$D/dense_topology.txt" 2>/dev/null || true
HYB=$(grep -c "LMCache hybrid mode: attn layers=17 mamba layers=48" "$D/dense_topology.txt" || true)
HYBC=$(grep -c "Hybrid model: forcing lmcache chunk_size 1024 -> 832" "$D/dense_topology.txt" || true)
KVS=$(grep -cF "kv_shape=(17, 2, 832, 2, 256)" "$D/dense_topology.txt" || true)
CHS=$(grep -cF "chunk_size=832" "$D/dense_topology.txt" || true)
ENG_T=$(grep -c "Creating LMCacheEngine instance" "$D/dense_topology.txt" || true)
ENG_A=$(grep -c "Creating LMCacheEngine instance vllm-instance " "$D/dense_topology.txt" || true)
ENG_M=$(grep -c "Creating LMCacheEngine instance vllm-instance-mamba" "$D/dense_topology.txt" || true)
ENG_I=$(grep "Creating LMCacheEngine instance" "$D/dense_topology.txt" 2>/dev/null | grep -c "qsa_idx" || true)
RING=$(grep -cE "CircularBufferSpec|is_scratch_spec|prefix_cacheable|participates_in_prefix_caching" "$D/dense_topology.txt" || true)
# the two transfer-marker families below are FIRST-USE lines (the installed
# r418 shadow prints them when the FIRST request's KV format is detected,
# ~8 s AFTER health-200) -- this boot read is INFORMATIONAL (expected 0);
# the POST-BATTERY census R436_TOPOLOGY_TRANSFER owns the gate
XFER_M=$(grep -c "r43xfer] TWO_HS interleaved branch live: NB=503 BS=832 L=17 H=512 nslots=832 dir=D2H" "$D/dense_topology.txt" || true)
KVFMT=$(grep -c "r43kvfmt] arc interleaved attn pool -> NL_X_NB_BS_NH_TWO_HS (NB=503 BS=832 TWO=2 HS=512" "$D/dense_topology.txt" || true)
echo "dense_topology_live hybrid=$HYB force832=$HYBC kvshape=$KVS chunk832=$CHS eng_total=$ENG_T eng_attn=$ENG_A eng_mamba=$ENG_M eng_idx=$ENG_I ring_lines=$RING xfer=$XFER_M kvfmt=$KVFMT" | tee -a "$D/markers.txt"
if [ "${HYB:-0}" -ge 2 ] && [ "${HYBC:-0}" -ge 2 ] && [ "${KVS:-0}" -ge 2 ] && [ "${ENG_T:-9}" = "4" ] && [ "${ENG_A:-9}" = "2" ] && [ "${ENG_M:-9}" = "2" ]; then
  echo "R436_TOPOLOGY_OK (the dense engine topology EXACTLY as the r433 bank: vllm-instance + vllm-instance-mamba per worker [eng_total=4], the kv metadata kv_shape=(17, 2, 832, 2, 256) chunk 832 per worker, the hybrid census attn layers=17 mamba layers=48 tpp=832 [EngineCore + both workers]; the first-use transfer markers [r43xfer]/[r43kvfmt] are gated by the POST-BATTERY census R436_TOPOLOGY_TRANSFER -- emitted at the first request, never at boot)"
else
  echo "R436_TOPOLOGY: FAIL (hybrid=$HYB force832=$HYBC kvshape=$KVS eng_total=$ENG_T eng_attn=$ENG_A eng_mamba=$ENG_M -- the dense BOOT-TIME topology drifted from the r433-banked forms: read $D/dense_topology.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${RING:-1}" = "0" ] && [ "${ENG_I:-1}" = "0" ]; then
  echo "R436_ZERORING_OK (THE ZERO-RING EXPECTATION HELD LIVE: zero scratch/ring materialization lines [ring_lines=0 -- CircularBufferSpec / is_scratch_spec / prefix_cacheable / participates_in_prefix_caching all absent from the engine log] AND zero qsa_idx engine lines [eng_idx=0] -- the r404 section-H scratch-ring law: the QSA compressor ring covers no tokens, never stores, never retrieves; the dense load path is served by the storable tiers ALONE, the 17-layer attn group + the mamba tier)"
else
  echo "R436_ZERORING: FAIL (ring_lines=$RING eng_idx=$ENG_I -- a scratch/ring line MATERIALIZED in the engine log or an index-tier engine exists on the dense lane: EITHER CONTRADICTS the r404 section-H scratch-ring expectation [a scratch group forms no kernel group and never enters the store/load path]; read $D/dense_topology.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- the iboot census (carried; its thresholds are lane-agnostic) ----
r436_iboot_census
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
# ---- THE r429 KVTAG BOOT GATE (a capture point over the ENGINE's own
# log, /root/serve_full.log inside the container -- the serve script's
# stdout [boot.txt] carries ONLY the script's own echoes [the r428 bank:
# 6 lines, zero engine lines], so the tag evidence is read from the
# engine's log the moment the boot is healthy, beside the r421 boot
# census. The overlay imports early in EVERY process [the r428 bank:
# the wrap lines at the workers' L329-333 and the EngineCore's L621,
# all final ~100 lines later, long before "init engine took 650 s"]:
# its [kvwrap] seat installs at once or DEFERRED to the daemon poll
# [deadline 600 s < the engine's own init]; by health every seat is
# final. The adapter's [kvtag] role line prints in the connector's own
# __init__ in both roles. THE ROLE-SYMMETRY TERM: the sigs over the
# role lines are ONE value -- the scheduler's lookup keys and the
# worker's store keys are one string by construction) ----
docker exec $CNAME grep -E "\[kvwrap\] |\[kvseedwrap\] |\[kvtag\] role=|\[kvtag\] compose_error" /root/serve_full.log > "$D/kvtag_boot_lines.txt" 2>/dev/null || true
KBT_WI=$(grep -c "\[kvwrap\] installed" "$D/kvtag_boot_lines.txt" || true)
KBT_WF=$(grep -c "\[kvwrap\] installed.*conn=4/4" "$D/kvtag_boot_lines.txt" || true)
KBT_WD=$(grep -cE "\[kvwrap\] (deferred|NOT-INSTALLED)" "$D/kvtag_boot_lines.txt" || true)
KBT_FP=$(grep -c "\[kvwrap\] PROBE-FAIL" "$D/kvtag_boot_lines.txt" || true)
KBT_SI=$(grep -c "\[kvseedwrap\] installed" "$D/kvtag_boot_lines.txt" || true)
KBT_RS=$(grep -c "\[kvtag\] role=scheduler sig=" "$D/kvtag_boot_lines.txt" || true)
KBT_RW=$(grep -c "\[kvtag\] role=worker sig=" "$D/kvtag_boot_lines.txt" || true)
KBT_RN=$(grep -c "\[kvtag\] role=.* sig=none" "$D/kvtag_boot_lines.txt" || true)
KBT_CE=$(grep -c "\[kvtag\] compose_error" "$D/kvtag_boot_lines.txt" || true)
KBT_SIG=$(grep -oE "\[kvtag\] role=(worker|scheduler) sig=[^ ]+" "$D/kvtag_boot_lines.txt" 2>/dev/null | sed 's/.* sig=//' | sort -u | wc -l | awk '{print $1}')
echo "kvtag_boot_live wrap_installed=${KBT_WI:-NA} wrap_full=${KBT_WF:-NA} wrap_deferred_or_absent=${KBT_WD:-NA} wrap_probe_fail=${KBT_FP:-NA} seedwrap_installed=${KBT_SI:-NA} role_sched=${KBT_RS:-NA} role_worker=${KBT_RW:-NA} sig_none=${KBT_RN:-NA} compose_err=${KBT_CE:-NA} distinct_sigs=${KBT_SIG:-NA} lines=$(wc -l < "$D/kvtag_boot_lines.txt" 2>/dev/null || echo 0)" | tee -a "$D/markers.txt"
if [ "${KBT_WI:-0}" -ge 1 ] && [ "${KBT_RS:-0}" -ge 1 ] && [ "${KBT_RW:-0}" -ge 1 ] && [ "${KBT_FP:-1}" = "0" ] && [ "${KBT_RN:-1}" = "0" ] && [ "${KBT_CE:-1}" = "0" ] && [ "${KBT_SIG:-0}" = "1" ]; then
  echo "R436_TAG_BOOT_OK (the overlay's [kvwrap] installed seat + the adapter's [kvtag] role line in BOTH roles in the ENGINE's log at the healthy boot, ONE sig over the role lines, zero PROBE-FAIL / sig=none / compose_error -- the arm env VLLM_ARC_R429_LADDER=1 + BOTH binds live: ARC_PD_LMCDIAG_DET the overlay, ARC_PD_LMCDIAG_AD the adapter patch; the boot lines banked at $D/kvtag_boot_lines.txt)"
else
  echo "R436_TAG_BOOT: FAIL (wrap_installed=${KBT_WI:-NA} role_sched=${KBT_RS:-NA} role_worker=${KBT_RW:-NA} wrap_probe_fail=${KBT_FP:-NA} sig_none=${KBT_RN:-NA} compose_err=${KBT_CE:-NA} distinct_sigs=${KBT_SIG:-NA} -- the overlay's [kvwrap] installed line or the adapter's [kvtag] role line absent from the engine log at the healthy boot, a PROBE-FAIL / compose_error, or the role sigs DISAGREE [the lookup keys and the store keys would be two strings]; the arm env [VLLM_ARC_R429_LADDER=1 through the serve passthrough], the ARC_PD_LMCDIAG_DET bind, the ARC_PD_LMCDIAG_AD bind; read $D/kvtag_boot_lines.txt)"
  GATE_FAIL=$((GATE_FAIL+1))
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
text_battery "$D" "$SERVED"
r436_phasemark TEXT_END
churn_cell
r436_phasemark CHURNCELL_END
churn_cell_mixed
r436_phasemark MIXCELL_END
if [ "$R436_MIX1_CLASS" = "unset" ]; then
  echo "R436_MIX1_NO_RECORD (the mixed arm never produced a MIX1 record -- the attribution runs once for the class census)" | tee -a "$D/markers.txt"
  r436_mix1_attr
fi
docker cp $CNAME:/root/serve_full.log "$D/serve_final.log" >/dev/null 2>&1 || true
TBC=$(grep -c "Traceback (most recent call last)" "$D/serve_final.log" 2>/dev/null || true)
TBC=$(echo "${TBC:-0}" | head -1)
[ "$TBC" = "0" ] \
  || { echo "R436_TRACEBACK: FAIL ($TBC in the serve log -- the instrument window)"; GATE_FAIL=$((GATE_FAIL+1)); }
# ---- THE POST-BATTERY TRANSFER-MARKER CENSUS (first-use lines: emitted at
# the first request's KV format detection, never at boot -- read from the
# COMPLETE serve log after the battery; the boot read is informational)
XFER_P=$(grep -c "r43xfer] TWO_HS interleaved branch live: NB=503 BS=832 L=17 H=512 nslots=832 dir=D2H" "$D/serve_final.log" || true)
KVFMT_P=$(grep -c "r43kvfmt] arc interleaved attn pool -> NL_X_NB_BS_NH_TWO_HS (NB=503 BS=832 TWO=2 HS=512" "$D/serve_final.log" || true)
grep -nE "r43xfer|r43kvfmt" "$D/serve_final.log" > "$D/dense_transfer_post.txt" 2>/dev/null || true
echo "dense_transfer_post xfer=$XFER_P kvfmt=$KVFMT_P boot_xfer=${XFER_M:-NA} boot_kvfmt=${KVFMT:-NA} (the post-battery read of the first-use transfer markers from the complete serve log; the boot read is informational)" | tee -a "$D/markers.txt"
if [ "${XFER_P:-0}" -ge 1 ] && [ "${KVFMT_P:-0}" -ge 1 ]; then
  echo "R436_TOPOLOGY_TRANSFER_OK (the D2H transfer branch live [r43xfer] + the interleaved pool format [r43kvfmt] in the COMPLETE log -- first-use lines, read after the battery [the launch-1 boot-census lesson]; boot read xfer=${XFER_M:-NA} kvfmt=${KVFMT:-NA})"
else
  echo "R436_TOPOLOGY_TRANSFER: FAIL (xfer=$XFER_P kvfmt=$KVFMT_P -- the transfer/format markers never materialized through the whole battery: the installed r418 shadow's D2H branch is NOT live on this boot; read $D/dense_transfer_post.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
r436_phasemark FINAL
r436_evict_closure
r436_exthr
# ---- the RAM-budget gate ----
dmesg 2>/dev/null | awk -v t0="$KM" \
  '{ s = $1; gsub(/[][]/, "", s); if ((s + 0) >= (t0 + 0)) print }' \
  | grep -iE "out of memory|oom-kill|oom_reaper|killed process" \
  > "$D/oom_scan.txt" || true
OOMN=$(wc -l < "$D/oom_scan.txt")
echo "oom_lines=$OOMN" >> "$D/markers.txt" 2>/dev/null || true
echo "RAM: oom_lines=$OOMN"
if [ "$OOMN" = "0" ]; then
  echo "R436_RAM_OK (zero oom/kill lines at/after the leg mark)"
else
  echo "R436_RAM: FAIL ($OOMN oom/kill lines)"; GATE_FAIL=$((GATE_FAIL+1))
fi
khealth "$D" "$KM" r436
MATCH_N=$(docker exec $CNAME grep -c "\[r435match\]" /root/serve_full.log 2>/dev/null || true); MATCH_N=$(echo "${MATCH_N:-0}" | head -1)
if [ "$I_FAIL" = "0" ]; then
  echo "R436_INSTRUMENT_VERDICT GREEN I_FAIL=0 armed=${ib_armed:-NA} installed=${ib_installed:-NA} engine_pid=${ib_engine_pid:-NA} seated=${ib_seated:-NA} pools=${evict_pools:-NA} occ=${evict_occ:-NA} match_lines=$MATCH_N evict_cand=${evict_cand:-NA} evict_real=${evict_real:-NA} fill_max=${evict_fill_max_permille:-NA} exthr_nz=${ext_nz:-NA} exthr_max=${ext_max_permille:-NA} mix1_class=$R436_MIX1_CLASS"
else
  echo "R436_INSTRUMENT_VERDICT RED I_FAIL=$I_FAIL armed=${ib_armed:-NA} installed=${ib_installed:-NA} engine_pid=${ib_engine_pid:-NA} seated=${ib_seated:-NA} pools=${evict_pools:-NA} occ=${evict_occ:-NA} match_lines=$MATCH_N evict_cand=${evict_cand:-NA} evict_real=${evict_real:-NA} fill_max=${evict_fill_max_permille:-NA} exthr_nz=${ext_nz:-NA} exthr_max=${ext_max_permille:-NA} mix1_class=$R436_MIX1_CLASS -- read $D/markers.txt [the iboot census] + $D/r436_match_lines.txt + $D/r436_evict_lines.txt"
fi
if [ "$GATE_FAIL" = "0" ] && [ "$I_FAIL" = "0" ]; then
  echo "R436_DENSE_LOAD_VERDICT GREEN GATE_FAIL=0 I_FAIL=0 loads2=${LOADS2:-NA} mix1_class=$R436_MIX1_CLASS evict_cand=${evict_cand:-NA} evict_real=${evict_real:-NA} fill_max=${evict_fill_max_permille:-NA} exthr_nz=${ext_nz:-NA} exthr_max=${ext_max_permille:-NA} meter=${ext_meter:-NA} dropped_class=${ext_dropped_class:-NA} pool_c=${TOKC:-NA} churn_target=${CHURN_TARGET:-NA} $(date -u +%Y-%m-%dT%H:%M:%SZ) -- THE THREE CLOSURES GREEN: the MIX1 class $R436_MIX1_CLASS, the eviction ${R436_EVICT_CLASS:-NA}, the external field non-zero"
else
  echo "R436_DENSE_LOAD_VERDICT RED GATE_FAIL=$GATE_FAIL I_FAIL=$I_FAIL loads2=${LOADS2:-NA} mix1_class=$R436_MIX1_CLASS evict_cand=${evict_cand:-NA} evict_real=${evict_real:-NA} fill_max=${evict_fill_max_permille:-NA} exthr_nz=${ext_nz:-NA} exthr_max=${ext_max_permille:-NA} meter=${ext_meter:-NA} dropped_class=${ext_dropped_class:-NA} pool_c=${TOKC:-NA} churn_target=${CHURN_TARGET:-NA} $(date -u +%Y-%m-%dT%H:%M:%SZ) -- the honest decomposition: the churn-cell p2-SALAD score gate is the KNOWN-OPEN consumer class and the MIX1 class-B structural miss is the EXPECTED dense form [the dense hybrid-GDN model carries the SAME mamba capture rule; the instrument adds capture never behavior -- neither class can move here; a RED over a GREEN instrument is this leg's expected shape]; the MIX1 GATE classes [N/A/B/D] are the lane contract; the instrument I_FAIL classes are the boot census / the attribution blindness / the closure verdicts [SILENT, REKEY-LATENT, PHANTOM, NO-DATA] -- read $D/markers.txt + $D/r436_match_lines.txt + $D/r436_evict_lines.txt + $D/meter_lines.txt + $D/boot.txt"
fi
