#!/usr/bin/env bash
# r434_gemma_fp8both_lmc_validation.sh -- THE gemma fp8-both x LMC
# validation leg (the 2026-12-18 FP8-BOTH LMC RE-PLAN directive, law 12;
# the r432 census's named leg #2). ONE leg covers BOTH gemma cells by
# the r429 one-posture precedent: the g0 posture VERBATIM (online-fp8
# weights + kv fp8_e4m3, the certified gemma lane form) with the ONE
# flip ARC_LMC=1 -- one boot validates weights-fp8 x LMC AND kv-fp8 x
# LMC, the two cells the census classified NEEDS LEG (never run: the
# r431 leg ran the m8g MX lane and PARKED at launch-6 per the directive;
# this leg is NOT an MX lane, so it is CURRENT queue, never P8 work).
#
# THE VEHICLES (the r431-committed fix bytes, their FIRST on-rig live
# validation at the fp8 posture -- the fp8-both queue pulling the P8.5
# resumption class forward onto the fp8 lane): the r431 gemma overlay
# (tools/ar/r431_overlays/r431_gemma_probe_det.py, 9eeaa3d4 -- the
# caller-coherent registry + the wrap-seat reseat + the per-pool
# [fmreg] announce + the [fmcap1] records, derived from the committed
# r429 vehicle) over the detector path, the committed patched adapter
# (vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py, 3f166045 -- the
# r421 kit adapter + the engine KV-dtype identity tag funnel + the r431
# multi-head LBNHC view branch) over the adapter path, and the committed
# r418 transfer shadow (lmc_twohs_transfer.py, 6c4dd9f4) over the shadow
# path -- all three via the committed serve build's ARC_PD_LMCDIAG_*
# file knobs (the XFER knob committed for this leg, e824a9ee) with the
# arming passthroughs (VLLM_ARC_R431_GEMMA=1 + VLLM_ARC_R429_LADDER=1,
# the same channel). The read-only image census (this authoring round,
# no GPU, no serve, W14 untouched) proved cert32's effective kit becomes
# byte-equal the launch-6-proven set under these binds (cert32's
# installed kit is the r300-era set -- detector 6ecc121e, shadow
# 51c89c63, adapter 7ca7cff4 -- with utils.py + __init__.py identical
# both images AND byte-equal the repo bytes; lmcache 0.5.6 in BOTH; the
# r421 sched_kv_config_handoff absent in cert32 and SOFT in the patched
# adapter [the getattr fallback walks the flattened scheduler config --
# lossless for gemma's homogeneous per-geometry groups]; the registry
# attr created at RUNTIME by the detector, never an image dependency).
#
# THE FACES (a validation leg at the r433 depth, PLUS the gemma-seat
# census the r431 chain banked): the offline cert32 kit-proof preflight
# (the bound set imports on cert32's OWN venv, NO engine boot, NO GPU),
# the boot census (lmcache/gate-on lines, the SIX-ENGINE census -- six
# LMC engines per rank, two geometries, page equality at the fp8 slot
# law 2*hs, layers sum 60 -- the r396 per-group assembly live, the D19
# law: pin structure, never geometry), the reseat census ([r431seat]
# reseat >= 3 processes: EngineCore + both TP workers), the refusal
# census (zero r410 unrecognized-pool-class lines -- the r418 defect
# class GONE), the posture boot-line gates (the g0 banked forms), the
# text battery (Paris + the logprob nan gates), the r113 decode
# battery, G2 the p139 clean face, G3 THE WARM/COLD RETRIEVAL FACE (the
# byte-equal A/A re-hit -- THE seat this leg validates: the gemma LMC
# load path at fp8_e4m3), G4 the r240b death sequence (c32768: n1 ->
# rehit -> n2 -> n4), G5 clean transfers, and the POST census re-counted
# AFTER the suite (the RE-SITE LAW: the [r431side] coerced gate rides the
# POST-BATTERY seat -- the coerce lines fire at the FIRST TRANSFERS,
# never at health; launch 6 proved the fix live while a health+34s
# reader reded timing-vacuously -- the census-fix law f08a9e53):
# coerced >= 1 with every [r431side] line a coerced-class line, the
# kvop store/retrieve census, kvhit >= 1, fm3 loads >= 1, stores >= 1,
# the posture held (gate_on_lines_post >= 2), tracebacks 0.
#
# Expected GREEN: fp8 is not an MX lane (no ARC_LMC NOTE, no auto-off),
# the gate=on kv_dtype=fp8_e4m3 form (never interop-live -- mxfp4-only),
# mx_backend_lines=0, refusals=0, the reseat + coerced lines live (the
# launch-6 shape at the fp8 posture), the kv-shape lines at
# num_mtp_layers: 0 (MTP structurally absent on gemma, ARC_SPEC=0) with
# the mxfp4 packed-row class absent.
#
# Rig laws carried (the r430/r433 hardened forms): the W14 stop is a
# GATE (radiance-test owns host port 8000; stopped, never killed, the
# port verified unbound -- never boot beside the port owner); the
# identity gate is a HARD STOP (the responder must be this leg's own
# live EngineCore at gemma4-31b); the EXIT trap restores W14 CLEAN (the
# r262 recipe; never stop a restore boot inside its first ~3 min); ship
# + launch in SEPARATE ssh calls with md5 verify; never kill the leg
# mid-flight.
#
# Bank: /root/build/p77_r434_gemma_fp8both_lmc/ (leg log: leg.log via
# launch redirect). Verdict: R434_GEMMA_FP8BOTH_LMC_VERDICT GREEN|RED
# GATE_FAIL=<n>.
set -uo pipefail
R=${R:-/root/build}
D=$R/p77_r434_gemma_fp8both_lmc
IMG=${IMG:-vllm-arc:v0.30.0-b70-cert32}
CNAME=arc-r434
SERVED=gemma4-31b
# the cert32 content commit (the r300 build, PR #260) the image manifest
# must still carry
FORK_SHA=39302ee15879b9b2a3c9ab860a22277f82cb751f
# the CURRENT committed serve build (e824a9ee -- the r434 diag channel
# round: the ARC_PD_LMCDIAG_XFER bind + the lmcint arming passthroughs;
# shipped + md5-verified by r434_ship_validation.sh; the
# improvement-convergence law: the battery runs with the CURRENT
# committed harness)
SS_MD5=e824a9eeb3f47fa9d76baefbf0a0e72d
# the p139 probe (the repo's committed bytes, shipped by the shipper)
P139_MD5=da39fb155d4bf691911a5697e3094aa5
# THE VEHICLES (the r431-committed fix bytes, shipped by the shipper to
# $R/r434/ and md5-verified by this runner's preflight)
GEMMA_DET_MD5=9eeaa3d4f2cfdba4619c255fe0676625
ADAPTER_MD5=3f16604588d11a3286b13baedf225c1f
XFER_MD5=6c4dd9f4372b895a8bfa7811b3ab9619
# the gemma chat template (the base-checkpoint law: gemma4-31b ships NO
# chat_template; the r301 legs' own template file, riding $R so the
# local twin's R override reaches it -- on the rig R=/root/build and
# the value is byte-identical the banked g0 form)
CT_FILE=$R/chat_template_gemma4.jinja
GATE_FAIL=0
mkdir -p "$D"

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
  bash $R/r262_w14_restore.sh > $R/logs/w14_restore_r434.log 2>&1
  local rc=$?
  grep -hE "^W14_(STALE_BATON_DIRS_REMOVED|SERVE_LAUNCHED|ENGINE_SETTLE|BOOT_STALL|GPU_MEM_BEFORE_BOOT|KERNEL_EVENTS|ATTEMPT|HEALTH_OK|GEN_OK|GEN_FAIL|RESTORE_FAIL|FINAL|ALREADY_HEALTHY)" \
    $R/logs/w14_restore_r434.log || true
  echo "W14_RESTORE rc=$rc $(date -u +%Y-%m-%dT%H:%M:%SZ) log=$R/logs/w14_restore_r434.log"
  if [ "$rc" = "0" ]; then
    echo "W14_FINAL rc=0 GEN_OK $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  else
    echo "W14_FINAL FAIL rc=$rc (read $R/logs/w14_restore_r434.log)"
  fi
}
trap w14_restore EXIT

verify_removed() {
  local i=0
  while [ $i -lt 15 ]; do
    [ -z "$(docker ps -a --filter name=^/"$CNAME"$ -q)" ] && return 0
    sleep 2; i=$((i + 1))
  done
  echo "GATE_FAIL_STALE_CONTAINER $CNAME"; return 1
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

text_battery() {  # $1 = leg dir $2 = served model $3 = endpoint
  # (completions|chat) -- the r301 dual-endpoint battery BYTE-EXACT, the
  # launch-2 P1_PARIS root cause fixed: gemma is chat-only at the probe
  # layer -- the raw /v1/completions endpoint has document-continuation
  # semantics there (m8g run: prompt-echo + further questions,
  # dtype-INDEPENDENT -- an endpoint artifact, not KV corruption; the
  # launch-2 probe answers were exactly the quiz-list echo class), so
  # gemma legs use the chat endpoint with the message content identical.
  # $4 = mode (abs|gemma, default abs): gemma's baseline degenerates into
  # think-spam even on NATIVE fp8 KV (r164 g0 disposition 2026-11-12 --
  # the native control fails P1_PARIS), so gemma mode gates response
  # SHAPE only (3x PROMPT_OK with non-empty text, no traceback); content
  # quality is the comparative gemma_compare verdict.
  # r271 (r268c law): every request rides logprobs (chat: logprobs=true
  # + top_logprobs=1; completions: logprobs=1 -- the p266 matrix probe's
  # validated forms) and the battery gates LP_NAN == 0 + LP_N >= 1 per
  # prompt. The gemma corruption class read WRONG KV addresses: the
  # engine surfaced nan logprobs -> the API 400s the request (the
  # "400-nan" class, http_err in every r268b RED cell). Without logprobs
  # a silently-wrong-read generation can still be shape-clean, so a
  # shape-only battery is vacuous against exactly this class.
  local CD=$1 mdl=$2 EP=${3:-completions} MODE=${4:-abs}
  : > "$CD/probe.out"
  for q in "What is the capital of France? Answer with just the city name." \
           "Write a Python function that returns the n-th Fibonacci number using iteration." \
           "Name three chemical elements that are gases at room temperature."; do
    if [ "$EP" = chat ]; then
      curl -s -m 180 http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
        -d "{\"model\":\"$mdl\",\"messages\":[{\"role\":\"user\",\"content\":\"$q\"}],\"max_tokens\":64,\"temperature\":0,\"logprobs\":true,\"top_logprobs\":1}" \
        | python3 -c 'import json,math,sys
r=json.load(sys.stdin); c=r["choices"][0]; m=c.get("message",{})
t=m.get("content") or m.get("reasoning_content") or m.get("reasoning") or ""
lp=(c.get("logprobs") or {}); vals=[d.get("logprob") for d in (lp.get("content") or [])]
n=sum(1 for v in vals if isinstance(v,float) and math.isnan(v))
print("PROMPT_OK", len(t), repr(t[:160]), "LP_N", len(vals), "LP_NAN", n)' >> "$CD/probe.out" 2>&1
    else
      curl -s -m 180 http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
        -d "{\"model\":\"$mdl\",\"prompt\":\"$q\",\"max_tokens\":64,\"temperature\":0,\"logprobs\":1}" \
        | python3 -c 'import json,math,sys
r=json.load(sys.stdin); c=r["choices"][0]; t=c.get("text") or ""
lp=(c.get("logprobs") or {}); vals=[x for x in (lp.get("token_logprobs") or []) if x is not None]
n=sum(1 for v in vals if isinstance(v,float) and math.isnan(v))
print("PROMPT_OK", len(t), repr(t[:160]), "LP_N", len(vals), "LP_NAN", n)' >> "$CD/probe.out" 2>&1
    fi
  done
  cat "$CD/probe.out"
  grep -q "PROMPT_OK" "$CD/probe.out" || { echo "TEXT_BATTERY: FAIL (no PROMPT_OK) $CD"; GATE_FAIL=$((GATE_FAIL+1)); return; }
  [ "$(grep -c PROMPT_OK "$CD/probe.out" || true)" = "3" ] || { echo "TEXT_BATTERY: FAIL (missing answers) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  # logprob gates: nan anywhere = the corruption class; LP_N 0 = the
  # engine refused/omitted the logprobs fields (vacuous check)
  local LPNAN LPN0
  LPNAN=$(grep -cE "LP_NAN [1-9]" "$CD/probe.out" || true)
  LPN0=$(grep -cE "LP_N 0 " "$CD/probe.out" || true)
  [ "${LPNAN:-0}" = "0" ] || { echo "LP_NAN: FAIL ($LPNAN prompts with nan logprobs -- the r268c corruption class) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  [ "${LPN0:-0}" = "0" ] || { echo "LP_NAN: FAIL ($LPN0 prompts returned no logprobs -- vacuous logprob gate) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  if [ "$MODE" = abs ]; then
    grep -q "Paris" "$CD/probe.out" || { echo "P1_PARIS: FAIL $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  else
    # gemma shape gate: non-empty text on every answer (baseline
    # think-spam still emits reasoning; EMPTY = a lane defect)
    local nonempty
    nonempty=$(grep -cE "^PROMPT_OK [1-9]" "$CD/probe.out" || true)
    [ "$nonempty" = "3" ] || { echo "TEXT_BATTERY: FAIL (empty answers: ${nonempty:-0}/3) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  fi
  # shape errors surface as python tracebacks inside probe.out (2>&1)
  grep -q "Traceback" "$CD/probe.out" && { echo "TEXT_BATTERY: FAIL (traceback) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  sha256sum "$CD/probe.out" > "$CD/probe.sha256"
}

GATE_K0=$(kmark)
echo "R434_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG fork_sha=$FORK_SHA bank=$D served=$SERVED (the gemma fp8-both x LMC validation leg -- ONE boot validates BOTH gemma cells, the r432 census's leg #2)"

# ---- preflight: no second arc leg, byte-pinned harness + vehicles ----
if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
  echo "R434_BUSY (arc leg in flight)"; exit 2
fi
GOTSS=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d" " -f1)
case "$GOTSS" in
  "$SS_MD5") ;;
  *) echo "R434_SERVESCRIPT_REFUSED ($GOTSS != the committed build $SS_MD5 -- run tools/ar/r434_ship_validation.sh first)"; exit 1 ;;
esac
GOTP=$(md5sum $R/p139_conc.py 2>/dev/null | cut -d" " -f1)
[ "$GOTP" = "$P139_MD5" ] \
  || { echo "R434_P139_STALE ($GOTP != $P139_MD5 -- run tools/ar/r434_ship_validation.sh first)"; exit 1; }
GOTDET=$(md5sum $R/r434/r431_gemma_probe_det.py 2>/dev/null | cut -d" " -f1)
[ "$GOTDET" = "$GEMMA_DET_MD5" ] \
  || { echo "R434_DET_STALE ($GOTDET != $GEMMA_DET_MD5 -- run tools/ar/r434_ship_validation.sh first)"; exit 1; }
GOTAD=$(md5sum $R/r434/vllm_v1_adapter.py 2>/dev/null | cut -d" " -f1)
[ "$GOTAD" = "$ADAPTER_MD5" ] \
  || { echo "R434_ADAPTER_STALE ($GOTAD != $ADAPTER_MD5 -- run tools/ar/r434_ship_validation.sh first)"; exit 1; }
GOTXF=$(md5sum $R/r434/lmc_twohs_transfer.py 2>/dev/null | cut -d" " -f1)
[ "$GOTXF" = "$XFER_MD5" ] \
  || { echo "R434_XFER_STALE ($GOTXF != $XFER_MD5 -- run tools/ar/r434_ship_validation.sh first)"; exit 1; }
[ -f "$CT_FILE" ] || { echo "R434_NO_CHAT_TEMPLATE $CT_FILE (the base-checkpoint law: the r301 legs' template file -- ship/restore it first)"; exit 1; }
for f in $R/r113_battery.py $R/r262_w14_restore.sh; do
  [ -f "$f" ] || { echo "R434_NO_PROBE $f (ship it first)"; exit 1; }
done
docker image inspect "$IMG" >/dev/null 2>&1 || { echo "R434_NO_IMAGE $IMG"; exit 1; }
MF_SHA=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "cert32_fork_sha=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null) || MF_SHA=""
echo "$MF_SHA" | grep -q "cert32_fork_sha=$FORK_SHA" \
  || { echo "R434_FORK_SHA_MISMATCH ($MF_SHA vs cert32_fork_sha=$FORK_SHA)"; exit 1; }
echo "R434_PREFLIGHT_OK (serve script $SS_MD5, p139 $P139_MD5, det $GEMMA_DET_MD5, adapter $ADAPTER_MD5, xfer $XFER_MD5, template present, image $IMG @ $FORK_SHA)"

# ---- THE OFFLINE CERT32 KIT-PROOF (the r431 proof class, adapted to
# the cert32 image: the bound set's import + armed-class surface on
# cert32's OWN venv, NO engine boot, NO GPU, --network none. The
# cert32-vs-p74t delta is real (the image census banked the r300-era
# installed kit under the binds), so the bind set proves ITSELF on the
# target image's venv BEFORE any GPU spend -- a REFUSAL here aborts
# before the W14 stop. THE SRC-OVERRIDE PRECONDITION (proven live on
# cert32, the first r434 launch's KITPROOF refusal): the adapter's
# import chain crosses vllm's VENDORED lmcache_integration package
# (the :55 utils import), whose stock __init__ hard-imports
# multi_process_adapter -> CudaIPCWrapper -- a name that exists only
# in lmcache MAIN; cert32's lmcache 0.5.6 renamed it DeviceIPCWrapper,
# so the bare import is IMPOSSIBLE there. Every green serve boot
# survives because the arc platform installs the _SrcOverrideFinder
# meta-path hook (lmcache_hma_connector._install_src_overrides -- the
# platform patch table platform.py:117 calls it via _install), which
# execs the kit's own lmcint source in place of the vendored modules
# (the kit __init__ DROPS the multi_process import). The proof installs
# the SAME finder FIRST -- the serve-context import surface -- then
# imports the three bound files: without it the proof refuses a set
# the serve would have imported green, with it the proof is faithful) ----
KPROOF=$(docker run --rm --network none \
  -v "$R/r434/r431_gemma_probe_det.py":/opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py:ro \
  -v "$R/r434/vllm_v1_adapter.py":/opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py:ro \
  -v "$R/r434/lmc_twohs_transfer.py":/opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py:ro \
  -e VLLM_ARC_R431_GEMMA=1 -e VLLM_ARC_R429_LADDER=1 \
  --entrypoint /bin/bash "$IMG" -c '/opt/venv/bin/python - << "KPYEOF"
import importlib
try:
    from vllm_gaudi.xpu.patches.lmcache_hma_connector import (
        _install_src_overrides,
    )
    _install_src_overrides()
    print("KITPROOF src_overrides_installed")
    d = importlib.import_module(
        "vllm_gaudi.xpu.patches.lmcint.lmc_kvfmt_detector")
    print("KITPROOF det_import ok arm_r431=%s arm_r429=%s" % (
        getattr(d, "_R431_ARM", None), getattr(d, "_KV_ARM", None)))
    a = importlib.import_module(
        "vllm_gaudi.xpu.patches.lmcint.vllm_v1_adapter")
    print("KITPROOF adapter_import ok impl=%s" % hasattr(
        a, "LMCacheConnectorV1Impl"))
    t = importlib.import_module(
        "vllm_gaudi.xpu.patches.lmcint.lmc_twohs_transfer")
    print("KITPROOF xfer_import ok install=%s" % hasattr(t, "_install"))
except Exception as e:
    print("KITPROOF FAIL %r" % (e,))
KPYEOF' 2>&1) || KPROOF=""
echo "$KPROOF" | grep -q "KITPROOF src_overrides_installed" \
  || { echo "R434_KITPROOF: FAIL (the arc src-override finder did not install on cert32 own venv -- the serve-context import surface is absent, never boot on a set the proof cannot even load; the proof output: $KPROOF)"; exit 1; }
echo "$KPROOF" | grep -q "KITPROOF det_import ok arm_r431=True arm_r429=True" \
  || { echo "R434_KITPROOF: FAIL (the bound set did not import ARMED on cert32 own venv -- never boot on it; the proof output: $KPROOF)"; exit 1; }
echo "$KPROOF" | grep -q "KITPROOF adapter_import ok impl=True" \
  || { echo "R434_KITPROOF: FAIL (the patched adapter did not import on cert32 own venv -- $KPROOF)"; exit 1; }
echo "$KPROOF" | grep -q "KITPROOF xfer_import ok install=True" \
  || { echo "R434_KITPROOF: FAIL (the r418 shadow did not import on cert32 own venv -- $KPROOF)"; exit 1; }
echo "$KPROOF" | grep "KITPROOF" > "$D/kitproof.txt" 2>/dev/null || true
echo "R434_KITPROOF_OK (the three-file bind set imports ARMED on cert32's own venv under the serve-context import surface -- the src-override finder installed first: det + adapter + xfer, no GPU, no engine)"

# ---- W14 stop (owns host port 8000; stopped, never killed) ----
# VERIFIED r427 (the attempt-1 record): a stop whose host lines a
# quoting defect swallowed left W14 serving port 8000 -- the arc server
# died on "Address already in use" and every face measured W14's
# engine. The stop is a GATE: the leg STOPS unless radiance-test is
# gone AND host port 8000 has no listener (the EXIT trap restores W14).
docker stop radiance-test >/dev/null 2>&1
if docker ps --format '{{.Names}}' | grep -qx radiance-test; then
  echo "R434_W14_STOP: FAIL (radiance-test still running after docker stop -- never boot the arc server beside the port owner; the leg STOPS HERE, the trap restores W14)"; exit 1
fi
command -v ss >/dev/null 2>&1 \
  || { echo "R434_W14_STOP: FAIL (ss absent -- the host port gate cannot read; never boot blind; the leg STOPS HERE, the trap restores W14)"; exit 1; }
if ss -ltn 2>/dev/null | grep -qE ':8000[[:space:]]'; then
  echo "R434_W14_STOP: FAIL (host port 8000 still has a listener after the W14 stop -- an unknown server owns the port; never boot beside it; the leg STOPS HERE, the trap restores W14)"; exit 1
fi
echo "R434_W14_STOPPED $(date -u +%H:%M:%SZ) (verified: no radiance-test process, host port 8000 unbound)"

# ---- boot: the g0 posture VERBATIM + the ONE flip ARC_LMC=1 + the
# r431 vehicle binds + the arming passthroughs (the r301 g0 leg_env
# byte-exact: ARC_QUANT=fp8 ARC_FP8=0 ARC_SPEC=0 [MTP structurally
# absent], the gemma template, the EMPTY parsers [set-but-empty = the
# lawful gemma skin, the qwen parsers REMOVED]; kv = the serve default
# fp8_e4m3 -- NO ARC_KVDTYPE) ----
{ echo "leg=r434 image=$IMG served=$SERVED cell=gemma-fp8both-x-lmc"; \
  echo "env=[ARC_MODEL=/models/gemma4-31b ARC_SERVED=$SERVED ARC_QUANT=fp8 ARC_FP8=0 ARC_GMU=0.8 ARC_GRAPH=1 ARC_SPEC=0 ARC_LMC=1 ARC_RPC_TIMEOUT=1200 ARC_MAXLEN=40960 ARC_TEMPLATE=$CT_FILE ARC_RPARSER= ARC_TPARSER=] (the g0 leg_env VERBATIM + the ONE flip ARC_LMC=1; NO ARC_KVDTYPE -- serve default fp8_e4m3)"; \
  echo "binds=[ARC_PD_LMCDIAG_DET=$R/r434/r431_gemma_probe_det.py ARC_PD_LMCDIAG_AD=$R/r434/vllm_v1_adapter.py ARC_PD_LMCDIAG_XFER=$R/r434/lmc_twohs_transfer.py VLLM_ARC_R431_GEMMA=1 VLLM_ARC_R429_LADDER=1] (the r431-committed fix bytes, their first on-rig live validation at the fp8 posture)"; } > "$D/leg_env.txt"
echo "=== [r434] boot $(date +%H:%M:%S) (the g0 posture + ARC_LMC=1 + the r431 vehicle binds) ==="
nohup env ARC_IMAGE="$IMG" ARC_NAME=$CNAME \
  ARC_MODEL=/models/gemma4-31b ARC_SERVED=$SERVED \
  ARC_QUANT=fp8 ARC_FP8=0 ARC_GMU=0.8 ARC_GRAPH=1 ARC_SPEC=0 \
  ARC_LMC=1 ARC_RPC_TIMEOUT=1200 ARC_MAXLEN=40960 \
  ARC_TEMPLATE=$CT_FILE ARC_RPARSER= ARC_TPARSER= \
  ARC_PD_LMCDIAG_DET=$R/r434/r431_gemma_probe_det.py \
  ARC_PD_LMCDIAG_AD=$R/r434/vllm_v1_adapter.py \
  ARC_PD_LMCDIAG_XFER=$R/r434/lmc_twohs_transfer.py \
  VLLM_ARC_R431_GEMMA=1 VLLM_ARC_R429_LADDER=1 \
  bash $R/serve_arc_b70.sh > "$D/boot.txt" 2>&1 &
if ! boot_wait r434; then
  echo "R434_BOOT: FAIL (no health -- read $D/boot.txt; the boot census below banks the tail)"
  docker cp $CNAME:/root/serve_full.log "$D/serve.log" >/dev/null 2>&1 || true
  docker exec $CNAME tail -40 /root/serve_full.log 2>/dev/null
  GATE_FAIL=$((GATE_FAIL+1)); khealth "$D" "$GATE_K0" r434
  echo "R434_GEMMA_FP8BOTH_LMC_VERDICT RED GATE_FAIL=$GATE_FAIL boot=FAIL $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  exit 1
fi
echo "R434_BOOT_OK (health-200) $(date -u +%H:%M:%SZ)"
# the posture boot-line gates (the r301 g0 banked forms): the launch
# line must show the g0 quant posture (quant=fp8 fp8=0 -- ONLINE fp8
# over the BASE checkpoint, never the checkpoint-fp8 lane), the knobs
# line the certified KV default, the skin line the lawful gemma skin
# (family=gemma, the template, the REMOVED qwen parsers).
grep -q "ARC_SERVE_LAUNCHED .*served=$SERVED .*quant=fp8 .*spec=0 .*fp8=0" "$D/boot.txt" \
  || { echo "R434_LAUNCHLINE: FAIL (no ARC_SERVE_LAUNCHED quant=fp8 spec=0 fp8=0 line -- read $D/boot.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_KNOBS dtype=float16 kvdtype=fp8_e4m3" "$D/boot.txt" \
  || { echo "R434_KVDTYPE_KNOB: FAIL (the knobs line lacks dtype=float16 kvdtype=fp8_e4m3 -- read $D/boot.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_SKIN family=gemma tmpl=$CT_FILE rp=<none> tp=<none>" "$D/boot.txt" \
  || { echo "R434_SKIN: FAIL (the skin law: family=gemma + the template + the REMOVED qwen parsers REQUIRED on every gemma boot -- read $D/boot.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "NOTE: ARC_LMC" "$D/boot.txt" \
  && { echo "R434_LMC_NOTE: FAIL (an LMC NOTE line on a NON-MX lane -- the default-ON posture prints no note; read $D/boot.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }
# r427: THE IDENTITY GATE IS A HARD STOP -- the responder on host port
# 8000 must be THIS leg's identity AND this leg's own live EngineCore;
# anything else stops the leg (the EXIT trap restores W14).
if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED" \
   && docker exec $CNAME pgrep -f EngineCore >/dev/null 2>&1; then
  echo "R434_IDENTITY_OK (the responder on host port 8000 is $CNAME's own live EngineCore at the identity $SERVED)"
else
  echo "R434_IDENTITY: FAIL (the responder on host port 8000 is NOT this leg's own live EngineCore at the identity $SERVED -- ANOTHER SERVER OWNS THE PORT or the engine died; every face would measure the wrong engine; the leg STOPS HERE, the trap restores W14; read $D/boot.txt)"; exit 1
fi

# ---- the boot census (the fp8-KV forms + the gemma-seat terms) ----
sleep 5
{
  echo "lmcache_lines=$(gcount 'LMCacheConnector')"
  echo "gate_on_lines=$(gcount 'ARC_LMC_MX_POSTURE gate=on connector=LMCacheConnectorV1 kv_dtype=fp8_e4m3')"
  echo "interop_live_lines=$(gcount 'gate=interop-live')"
  echo "mx_backend_lines=$(gcount 'Using MX KV attention backend')"
  echo "native_lines=$(gcount 'MXKV native call')"
  echo "tracebacks=$(gcount 'Traceback (most recent call last)')"
  echo "refusal_lines=$(gcount 'r410: unrecognized attn pool class')"
  echo "wref_lines=$(gcount 'refusing to reshape')"
  echo "reseat_lines=$(gcount '\[r431seat\] reseat')"
  echo "walk_source_lines=$(gcount 'LMCache scheduler walk source')"
  docker exec $CNAME grep -E "GPU KV cache size|Maximum concurrency" /root/serve_full.log 2>/dev/null | head -4
} > "$D/markers.txt"
cat "$D/markers.txt"
grep -Eq "lmcache_lines=[1-9][0-9]*" "$D/markers.txt" \
  || { echo "R434_POSTURE: FAIL (LMCacheConnector not engaged -- the LMC seat is dead at boot)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -Eq "gate_on_lines=[1-9][0-9]*" "$D/markers.txt" \
  || { echo "R434_POSTURE: FAIL (no ARC_LMC_MX_POSTURE gate=on kv_dtype=fp8_e4m3 line -- the boot-posture census reds; the r301 ctrl banked this exact form)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "mx_backend_lines=0" "$D/markers.txt" \
  || { echo "R434_MX_BACKEND: FAIL (the MX backend engaged on a NON-MX lane -- wrong posture)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "tracebacks=0" "$D/markers.txt" \
  || { echo "R434_BOOT_TRACEBACKS: FAIL (tracebacks at boot)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "refusal_lines=0" "$D/markers.txt" \
  || { echo "R434_REFUSALS: FAIL ($(grep -o 'refusal_lines=[0-9]*' "$D/markers.txt" | head -1) unrecognized-pool-class lines at boot -- THE r418 DEFECT CLASS: the multi-head LBNHC pool never registered; read the r410 raise lines in the engine log)"; GATE_FAIL=$((GATE_FAIL+1)); }
# the wrap-seat reseat census: three processes re-bound the connector's
# live call seat by identity (EngineCore + both TP workers -- the
# launch-6 banked shape: reseat n=1 at pids 483, 727, 728)
RESEAT=$(grep -o 'reseat_lines=[0-9]*' "$D/markers.txt" | head -1 | cut -d= -f2)
if [ "${RESEAT:-0}" -ge 3 ]; then
  echo "R434_RESEAT_OK reseat_lines=$RESEAT (the wrap-seat fix live: $RESEAT processes re-bound the connector's live call seat -- the launch-5 defect repaired, the launch-6 shape at the fp8 posture)"
else
  echo "R434_RESEAT: FAIL reseat_lines=${RESEAT:-0} (fewer than 3 [r431seat] reseat lines -- the wrap never reached the connector's live call seat in every process; read the [r431seat] / [fmwrap] lines in the engine log)"; GATE_FAIL=$((GATE_FAIL+1))
fi
grep -q "wref_lines=0" "$D/markers.txt" \
  || { echo "R434_WATCHEDSEATS: FAIL ($(grep -o 'wref_lines=[0-9]*' "$D/markers.txt" | head -1) permute-contiguity refusal lines -- the padded per-group pool views landed non-contiguous and the register refused LOUDLY; read the arc r396 / p614 raise lines)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -Eq "walk_source_lines=[1-9][0-9]*" "$D/markers.txt" \
  || { echo "R434_WALK_SOURCE: FAIL (no LMCache scheduler walk source line -- the connector's scheduler-role walk never ran; read the engine log)"; GATE_FAIL=$((GATE_FAIL+1)); }
docker exec $CNAME grep -m1 "LMCache scheduler walk source" /root/serve_full.log 2>/dev/null | tee -a "$D/markers.txt" >/dev/null

# ---- THE KVTAG BOOT CENSUS (the r431 gate VERBATIM): the overlay's
# [kvwrap] installed seat + the adapter's [kvtag] role lines in BOTH
# roles, ONE sig, zero PROBE-FAIL / sig=none / compose_error -- THE
# arm-channel liveness proof on cert32 (whose stock kit is the r300-era
# set: a silent bind failure would leave a healthy STOCK boot, and only
# these lines distinguish the overlay from stock) ----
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
  echo "R434_TAG_BOOT_OK (the overlay's [kvwrap] installed seat + the adapter's [kvtag] role line in BOTH roles, ONE sig over the role lines, zero PROBE-FAIL / sig=none / compose_error -- the arm env VLLM_ARC_R429_LADDER=1 + the DET + AD binds LIVE on cert32; the boot lines banked at $D/kvtag_boot_lines.txt)"
else
  echo "R434_TAG_BOOT: FAIL (wrap_installed=${KBT_WI:-NA} role_sched=${KBT_RS:-NA} role_worker=${KBT_RW:-NA} wrap_probe_fail=${KBT_FP:-NA} sig_none=${KBT_RN:-NA} compose_err=${KBT_CE:-NA} distinct_sigs=${KBT_SIG:-NA} -- the overlay's [kvwrap] install line or the adapter's [kvtag] role line absent at the healthy boot, a PROBE-FAIL / compose_error, or the role sigs DISAGREE [the lookup keys and the store keys would be two strings]; read $D/kvtag_boot_lines.txt -- the bind arms: VLLM_ARC_R429_LADDER + ARC_PD_LMCDIAG_DET + ARC_PD_LMCDIAG_AD)"
  GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- THE SIX-ENGINE CENSUS (the r396 per-group assembly live at the
# fp8 posture -- the r431 census VERBATIM with the fp8 slot probe: the
# D19 law -- the slot widths derive from the RUNNING image's own bytes,
# live in-container, and the census reads the probe's f2g lines, NEVER
# its own math. At fp8_e4m3 the per-(token,head) slot is the image's
# own BYTES_FP8_KV law -- K + V at 1 B/elem, no scale blocks -- and the
# probe proves LIVE that mx_layout.slot_bytes carries NO fp8 branch
# [ValueError on any non-MX fmt: fp8_e4m3 is not an MX lane, the engine
# never routes the fp8 slot through slot_bytes]; the structural laws:
# six engines per rank, equal per-group layer counts summing 60, TWO
# distinct (kvh,hs) geoms, PAGE EQUALITY across all six groups) ----
docker exec $CNAME sh -c "grep -E 'LMCache (multi-group attention:|attn extra engine built:)' /root/serve_full.log" > "$D/sixeng.txt" 2>/dev/null || true
GEMMA_HS_SET=$(grep -oE "hs=[0-9]+" "$D/sixeng.txt" 2>/dev/null | sed 's/hs=//' | sort -nu | tr '\n' ' ' | sed 's/ $//')
echo "sixeng_hs_set=${GEMMA_HS_SET:-absent} (the distinct head sizes from the engine's own announce lines)" | tee -a "$D/markers.txt" >/dev/null
if [ -z "${GEMMA_HS_SET:-}" ]; then
  echo "R434_SIXENG: FAIL (no multi-group announce lines at all -- the r396 assembly never announced; read $D/sixeng.txt)"
  GATE_FAIL=$((GATE_FAIL+1))
else
  docker exec -e LD_LIBRARY_PATH=/opt/venv/lib:/opt/venv/lib/python3.12/site-packages/torch/lib \
    -i $CNAME /opt/venv/bin/python - "$GEMMA_HS_SET" > "$D/f2_record.txt" 2>&1 <<'PYEOF' || true
import sys
from vllm_gaudi.xpu.patches.mx_kv.mx_layout import (D_DEFAULT, BYTES_FP8_KV, slot_bytes)
print("f2_base BYTES_FP8_KV=%d D_DEFAULT=%d" % (BYTES_FP8_KV, D_DEFAULT))
if BYTES_FP8_KV != 2 * D_DEFAULT:
    raise SystemExit("f2_base law_drift: BYTES_FP8_KV != 2*D_DEFAULT")
try:
    slot_bytes(128, "fp8_e4m3")
    print("f2_nofp8 slot_bytes_fp8_branch=PRESENT")
except ValueError:
    print("f2_nofp8 slot_bytes_fp8_branch=absent")
hss = sorted(set(int(x) for x in sys.argv[1].split()))
for hs in hss:
    print("f2g hs=%d slot_bytes=%d" % (hs, 2 * hs))
PYEOF
  grep -E "^f2" "$D/f2_record.txt" | tee -a "$D/markers.txt" >/dev/null
  SIXENG=$(python3 - "$D/sixeng.txt" "$D/f2_record.txt" <<'PYEOF'
import itertools
import re
import sys
try:
    six = open(sys.argv[1], encoding="utf-8", errors="replace").read()
    f2 = open(sys.argv[2], encoding="utf-8", errors="replace").read()
except OSError:
    print("sixeng_census class=UNREADABLE why=nofile")
    sys.exit(0)
slot = {int(m.group(1)): int(m.group(2))
        for m in re.finditer(r"^f2g hs=(\d+) slot_bytes=(\d+)$", f2, re.M)}
def rank(ln):
    m = re.search(r"\(Worker_TP(\d+) pid=", ln)
    return m.group(1) if m else "?"
ranks = {}
orphans = []  # extra-engine lines that lost their Worker_TP prefix (the
# vLLM logger prefix race, the bare-line-vs-live-prefix law class): the
# ENGINE WAS BUILT -- the line exists, only the process tag was lost.
# Proven live on the r434 launch-2 boot: TP0's g=1 extra line printed
# unprefixed at 16:27:39,794 while every neighbor kept its prefix. The
# census DISTRIBUTES orphans (below) instead of dropping them. Announces
# stay per-rank strict: a rank whose ANNOUNCE lost its prefix has no
# prim and reds no-multi-group-line -- never credited from the pool.
for ln in six.splitlines():
    rk = rank(ln)
    m = re.search(r"LMCache multi-group attention: (\d+) groups, primary g=(\d+) "
                  r"bs=(\d+) kvh=(\d+) hs=(\d+) dtype=(\S+) \((\d+) layers\)", ln)
    if m:
        if rk == "?":
            continue  # the scheduler-role announce (no Worker_TP prefix):
            # a KNOWN extra; the census reads the ENGINE processes only
        ranks.setdefault(rk, {"n": 0, "prim": None, "ex": []})
        g = ranks[rk]
        g["n"] = int(m.group(1))
        g["prim"] = tuple(int(m.group(i)) for i in (2, 3, 4, 5, 7)) + (m.group(6),)
        continue
    m = re.search(r"LMCache attn extra engine built: g=(\d+) bs=(\d+) kvh=(\d+) "
                  r"hs=(\d+) dtype=(\S+) \((\d+) layers\)", ln)
    if m:
        tup = tuple(int(m.group(i)) for i in (1, 2, 3, 4, 6)) + (m.group(5),)
        if rk == "?":
            orphans.append(tup)
        else:
            ranks.setdefault(rk, {"n": 0, "prim": None, "ex": []})
            ranks[rk]["ex"].append(tup)

def verdict(g, extra):
    # the r431 structural laws UNCHANGED -- n==6, six engines, equal
    # layers, two geoms, page equality at the F2G-derived slots -- judged
    # over the rank's own prefixed engines + its share of the orphan pool
    if g["prim"] is None:
        return None, "no-multi-group-line"
    eng = [g["prim"]] + list(g["ex"]) + list(extra)
    if g["n"] != 6 or len(eng) != 6:
        return None, "groups=%d engines=%d" % (g["n"], len(eng))
    layers = {e[4] for e in eng}
    if len(layers) != 1:
        return None, "unequal-layers=%s" % sorted(layers)
    geoms = {(e[2], e[3]) for e in eng}
    if len(geoms) != 2:
        return None, "distinct-geoms=%d" % len(geoms)
    pages = set()
    for e in eng:
        if e[3] not in slot:
            return None, "hs-%d-not-in-f2g" % e[3]
        pages.add(e[1] * e[2] * slot[e[3]])
    if len(pages) != 1:
        return None, "pages=%s" % sorted(pages)
    return eng, None

rk_list = sorted(ranks)
# THE ORPHAN DISTRIBUTION (prefix-loss tolerance, NEVER vacuity): EXACT
# iff SOME assignment of the orphans to the ranks passes EVERY law in
# EVERY rank. A truly-missing engine has NO line anywhere -- no
# assignment fills it, the census stays DRIFT (the N1 arm); a spurious
# extra overflows its rank's engine count under every assignment; a
# wrong-geometry orphan fails the geoms/pages laws wherever it lands.
# >12 orphans = a logging catastrophe that must red, never distribute.
why0 = {}
for rk in rk_list:
    w = verdict(ranks[rk], [])[1]
    if w is not None:
        why0[rk] = [w]
ok0 = len(rk_list) - len(why0)
exact = None
if len(orphans) > 12:
    why0 = {rk: ["orphan-flood=%d" % len(orphans)] for rk in rk_list}
else:
    for assign in itertools.product(rk_list, repeat=len(orphans)):
        parts = {rk: [] for rk in rk_list}
        for o, a in zip(orphans, assign):
            parts[a].append(o)
        v = {rk: verdict(ranks[rk], parts[rk]) for rk in rk_list}
        if all(x[0] is not None for x in v.values()):
            exact = {rk: v[rk][0] for rk in rk_list}
            break
nrk = len(rk_list)
if exact is not None and nrk == 2:
    prim = ranks["0"]["prim"]
    eng0 = exact["0"]
    print("sixeng_census class=EXACT ranks=%d ok=%d prim_bs=%d prim_kvh=%d "
          "prim_hs=%d page=%d layers=%d layers_sum=%d geoms=%s "
          "orphan_prefix=%d" % (
              nrk, nrk, prim[1], prim[2], prim[3],
              sorted({e[1] * e[2] * slot[e[3]] for e in eng0})[0],
              prim[4], sum(e[4] for e in eng0),
              sorted({(e[2], e[3]) for e in eng0}), len(orphans)))
else:
    print("sixeng_census class=DRIFT ranks=%d ok=%d why=%s" % (
        nrk, ok0, ";".join("%s:%s" % (rk, ",".join(why0[rk]))
                           for rk in rk_list if rk in why0) or "-"))
PYEOF
)
  printf '%s\n' "$SIXENG" | tee -a "$D/markers.txt" >/dev/null
  SIX_CLS=$(printf '%s\n' "$SIXENG" | sed -n 's/^sixeng_census class=\([A-Z]*\) .*/\1/p' | head -1)
  if [ "${SIX_CLS:-UNREAD}" = "EXACT" ]; then
    echo "R434_SIXENG_OK ($SIXENG -- the r396 per-group assembly PROVEN LIVE at fp8_e4m3: six engines per rank, equal per-group layer counts, TWO distinct (kvh,hs) geometries, PAGE EQUALITY across all six groups at the F2G-derived fp8 slots [K+V at 1 B/elem, the image's own BYTES_FP8_KV law])"
  else
    echo "R434_SIXENG: FAIL ($SIXENG -- read $D/sixeng.txt + $D/f2_record.txt; the r396 assembly's structural laws: six groups, equal layers, two geoms, page-equal; a line that lost its Worker_TP prefix is an ORPHAN the census distributes across ranks before judging -- a drift here means a line is truly ABSENT, never merely unprefixed)"
    GATE_FAIL=$((GATE_FAIL+1))
  fi
fi
# THE MXREC ABSENT-CLASS RECORD (the dense-lane law): the QSA
# construction record is the qwen4 QSA path's OWN print; gemma4-31b is
# DENSE standard attention and the record NEVER fires on its boots. A
# phantom record = a wrong-path execution (the qwen4 lane machinery
# must never run under a gemma skin).
MXREC=$(gcount "QSA main-KV cache: ")
if [ "${MXREC:-0}" = "0" ]; then
  echo "R434_MXREC_OK (zero QSA construction records -- THE ABSENT-CLASS LAW held)"
else
  echo "R434_MXREC: FAIL ($MXREC QSA construction records on a DENSE gemma boot -- a phantom QSA path)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- the kv-shape census (the adapter's own per-engine print: six
# lines expected -- the two geometries; num_mtp_layers: 0 on every one
# [MTP structurally absent on gemma, ARC_SPEC=0]; the mxfp4 packed-row
# class ABSENT -- a non-MX lane; the exact tuples are BANKED for the
# next legs' pins, never byte-pinned on the first fp8 boot) ----
docker exec $CNAME grep -i "kv shape" /root/serve_full.log > "$D/kvshape_lines.txt" 2>/dev/null || true
cat "$D/kvshape_lines.txt" 2>/dev/null | head -8
# the grep -c counts ride head -1 (the gcount idiom): grep -c PRINTS 0 and
# exits 1 on zero matches, so `|| echo 0` would append a second 0 and the
# string gate would red on a clean boot (the grep -c clobbers || class --
# the r434 twin's POS arm caught exactly this on the zero-match BAD count)
KVSHAPE_N=$(wc -l < "$D/kvshape_lines.txt" 2>/dev/null || echo 0)
KVSHAPE_MTP0=$(grep -c "num_mtp_layers: 0" "$D/kvshape_lines.txt" 2>/dev/null | head -1)
KVSHAPE_BAD=$(grep -cE "num_mtp_layers: [1-9]" "$D/kvshape_lines.txt" 2>/dev/null | head -1)
if [ "${KVSHAPE_N:-0}" -ge 2 ] && [ "${KVSHAPE_MTP0:-0}" = "${KVSHAPE_N:-0}" ] && [ "${KVSHAPE_BAD:-0}" = "0" ]; then
  echo "R434_KVSHAPE_OK (n=$KVSHAPE_N lines, every one num_mtp_layers: 0 -- the gemma two-geometry form at fp8_e4m3, banked for the next legs' pins)"
else
  echo "R434_KVSHAPE: FAIL (n=${KVSHAPE_N:-0} mtp0=$KVSHAPE_MTP0 mtpbad=$KVSHAPE_BAD -- read $D/kvshape_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- warmup + the text battery + the decode battery ----
curl -s -m 120 http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d "{\"model\":\"$SERVED\",\"prompt\":\"warmup\",\"max_tokens\":16,\"temperature\":0}" > /dev/null
sleep 3
text_battery "$D" "$SERVED" chat gemma
python3 $R/r113_battery.py decode "$SERVED" > "$D/battery.txt" 2>&1 || echo "BATTERY_NONZERO_EXIT r434"
tail -6 "$D/battery.txt"
grep -q "DECODE_BATTERY_DONE" "$D/battery.txt" \
  || { echo "R434_DECODE_BATTERY: FAIL (no DECODE_BATTERY_DONE -- read $D/battery.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- G2: the p139 clean face through the LMC lane ----
docker cp $R/p139_conc.py $CNAME:/root/p139_conc.py >/dev/null 2>&1
docker exec $CNAME rm -f /root/p139_conc_r434.json
docker exec -d $CNAME /opt/venv/bin/python /root/p139_conc.py 8192 64 1 r434 "$SERVED" 0.0
i=0
while [ $i -lt 90 ]; do
  docker exec $CNAME test -f /root/p139_conc_r434.json 2>/dev/null && break
  if ! docker exec $CNAME pgrep -f EngineCore >/dev/null 2>&1; then echo "R434_G2_ENGINE_DEAD"; break; fi
  sleep 5; i=$((i+1))
done
docker cp $CNAME:/root/p139_conc_r434.json "$D/" >/dev/null 2>&1 || true
NA=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['n_ok'])" "$D/p139_conc_r434.json" 2>/dev/null || echo 0)
if [ "${NA:-0}" -ge 1 ]; then
  echo "R434_G2_CLEAN_FACE_OK n_ok=$NA"
else
  echo "R434_G2_FAIL n_ok=${NA:-?} (see $D/p139_conc_r434.json)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- G3: THE WARM/COLD RETRIEVAL FACE (the byte-equal A/A re-hit --
# THE seat this leg validates: the gemma LMC load path at fp8_e4m3; the
# r433 face byte-exact, the model the gemma identity) ----
PROMPT_JSON="$D/aaprompt.json"
python3 - "$PROMPT_JSON" << 'PYEOF'
import json, sys
# a long deterministic prompt (~30K chars / several 1600-token chunks):
# the store path banks full chunks, the re-hit retrieves them above
# min_retrieve_tokens=1024; same bytes both passes, greedy temp 0.
# (identical bytes to the r249 aaprompt -- the r433 leg's own G1
# geometry form.)
words = ["alpha","beta","gamma","delta","epsilon","zeta","eta","theta"]
prompt = " ".join(f"({i}) the {words[i % len(words)]} sequence continues {i} * {i+1};" for i in range(700))
json.dump({"model": "gemma4-31b", "prompt": prompt,
           "max_tokens": 64, "temperature": 0, "ignore_eos": True}, open(sys.argv[1], "w"))
PYEOF
docker cp $PROMPT_JSON $CNAME:/root/aaprompt.json >/dev/null 2>&1
T1=$(curl -s -m 600 -o "$D/aa1.json" -w '%{time_total}' http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' -d @"$PROMPT_JSON")
# RET_BASE: retrieval-line count AFTER pass 1 (stores only) -- the
# delta vs post-pass-2 is the hit
RET_BASE=$(gcount "etriev")
sleep 10
T2=$(curl -s -m 600 -o "$D/aa2.json" -w '%{time_total}' http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' -d @"$PROMPT_JSON")
sleep 2
RET2=$(gcount "etriev")
X1=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['choices'][0]['text'])" "$D/aa1.json" 2>/dev/null || echo AA1_EMPTY)
X2=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['choices'][0]['text'])" "$D/aa2.json" 2>/dev/null || echo AA2_EMPTY)
echo "$X1" > "$D/aa1.text"; echo "$X2" > "$D/aa2.text"
echo "t1=$T1 t2=$T2 retrieve_before=$RET_BASE retrieve_after=$RET2" | tee "$D/aa_times.txt"
DELTA=$(( ${RET2:-0} - ${RET_BASE:-0} ))
SPEEDUP=$(python3 -c "print(1 if float('${T2:-999}') < 0.5 * float('${T1:-1}') else 0)" 2>/dev/null || echo 0)
if [ "$X1" = "$X2" ] && [ "$X1" != "AA1_EMPTY" ]; then
  if [ "$DELTA" -gt 0 ]; then
    echo "R434_G3_REHIT_AA_OK retrieve_delta=$DELTA texts_byte_equal=yes t1=$T1 t2=$T2"
  elif [ "$SPEEDUP" = "1" ]; then
    echo "R434_G3_REHIT_AA_OK_QUIETLOG (texts equal + wall ${T2}s < 50% of ${T1}s = functional hit)"
  else
    echo "R434_G3_FAIL_NO_HIT_PROOF retrieve_delta=$DELTA t1=$T1 t2=$T2 (the warm/cold face never fired a hit -- THE seat this leg validates)"; GATE_FAIL=$((GATE_FAIL+1))
  fi
elif [ "$DELTA" -gt 0 ]; then
  echo "R434_G3_FAIL_TEXT_DRIFT (retrieved but generations differ -- corrupt restore)"
  GATE_FAIL=$((GATE_FAIL+1))
else
  echo "R434_G3_FAIL texts_differ_no_retrieve (t1=$T1 t2=$T2 delta=$DELTA)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- G4: the r240b death sequence (c32768: n1 -> rehit -> n2 -> n4) ----
G4="G4_OK"
RUN=0
for spec in "1 r434_n1" "1 r434_n1" "2 r434_n2" "4 r434_n4"; do
  set -- $spec; NN=$1; TAG=$2; RUN=$((RUN+1))
  docker exec $CNAME rm -f /root/p139_conc_$TAG.json
  docker exec -d $CNAME /opt/venv/bin/python /root/p139_conc.py 32768 600 $NN $TAG "$SERVED" 0.0
  i=0; DONE=0
  while [ $i -lt 170 ]; do
    if docker exec $CNAME test -f /root/p139_conc_$TAG.json 2>/dev/null; then DONE=1; break; fi
    if ! docker exec $CNAME pgrep -f EngineCore >/dev/null 2>&1; then
      echo "R434_G4_ENGINE_DEAD tag=$TAG poll=$i"; DONE=0; break
    fi
    sleep 5; i=$((i+1))
  done
  docker cp $CNAME:/root/p139_conc_$TAG.json "$D/p139_conc_${TAG}_run${RUN}.json" >/dev/null 2>&1 || true
  if [ "$DONE" = "1" ]; then
    NOK=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['n_ok'])" "$D/p139_conc_${TAG}_run${RUN}.json" 2>/dev/null || echo 0)
    if [ "${NOK:-0}" -ge "$NN" ]; then
      echo "G4 cell $TAG run$RUN n_ok=$NOK OK"
    else
      echo "G4 cell $TAG run$RUN PARTIAL n_ok=${NOK:-?}/$NN"
      G4="G4_FAIL_partial"
    fi
  else
    echo "G4 cell $TAG run$RUN HUNG (no JSON in $((170*5))s)"
    G4="G4_FAIL_hung_${TAG}_run${RUN}"
    break
  fi
done
TO=$(gcount "TimeoutError")
DL=$(gcount "UR_RESULT_ERROR_DEVICE_LOST")
if [ "$G4" = "G4_OK" ] && [ "${TO:-0}" = "0" ] && [ "${DL:-0}" = "0" ]; then
  echo "R434_G4_DEATH_SEQUENCE_CLEAN (no wedge, no device-lost, no watchdog)"
else
  echo "R434_G4_FAIL ($G4 timeouts=$TO device_lost=$DL)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- G5: clean transfers + the POST census (the RE-SITE LAW: every
# load-path reader re-counted AFTER the suite -- the coerce lines fire
# at the FIRST TRANSFERS, never at health, so the [r431side] census
# rides THIS seat, never the boot census) + posture.txt ----
docker cp $CNAME:/root/serve_full.log "$D/serve.log" >/dev/null 2>&1 || echo "serve.log MISSING r434"
# mkv: a banked marker's BARE value (line-anchored, so store_lines never
# matches inside kvop_store_lines) -- the r433 verdict form doubled the key
# (lmcache=lmcache_lines=7); the banked r434 line reads lmcache=7
mkv() { grep -o "^$1=[0-9]*" "$2" 2>/dev/null | head -1 | cut -d= -f2; }
TB=$(gcount "Traceback (most recent call last)")
LE=$(gcount "LMCache ERROR")
if [ "${TB:-0}" = "0" ] && [ "${LE:-0}" = "0" ]; then
  echo "R434_G5_CLEAN_TRANSFERS_OK (zero tracebacks, zero LMCache ERROR lines)"
else
  echo "R434_G5_FAIL tracebacks=$TB lmc_error_lines=$LE (transfer-path exceptions -- see $D/serve.log)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
{
  echo "store_lines=$(gcount 'Stored')"
  echo "retrieve_lines=$(gcount 'etriev')"
  echo "kvop_store_lines=$(gcount '\[kvop\] op=store')"
  echo "kvop_lookup_lines=$(gcount '\[kvop\] op=lookup')"
  echo "kvop_retrieve_lines=$(gcount '\[kvop\] op=retrieve')"
  echo "kvhit_lines=$(gcount '\[kvhit\]')"
  echo "fmwrap_lines=$(gcount '\[fmwrap\] installed')"
  echo "fm2_lines=$(gcount '\[fm2\]')"
  echo "fm3_lines=$(gcount '\[fm3\]')"
  echo "coerced_lines=$(gcount '\[r431side\] coerced')"
  echo "r431side_total=$(gcount '\[r431side\]')"
  echo "refusal_lines_post=$(gcount 'r410: unrecognized attn pool class')"
  echo "wref_lines_post=$(gcount 'refusing to reshape')"
  echo "lmc_error_lines=$(gcount 'LMCache ERROR')"
  echo "gate_on_lines_post=$(gcount 'ARC_LMC_MX_POSTURE gate=on connector=LMCacheConnectorV1 kv_dtype=fp8_e4m3')"
  echo "interop_live_lines_post=$(gcount 'gate=interop-live')"
  echo "tracebacks_post=$(gcount 'Traceback (most recent call last)')"
  echo "mx_backend_lines_post=$(gcount 'Using MX KV attention backend')"
} > "$D/posture.txt"
cat "$D/posture.txt"
# THE POST CENSUS LAWS (launch-2's re-site round -- every gate now rides
# the family the fp8 SERVING lane actually fires, proven by the
# launch-2 log: [kvop] op=lookup x1218 + [kvhit] x1218 + 12 Retrieved
# INFO lines + G3 byte-equal = the LOAD path live at every level the
# fp8 lane rides; [fmwrap] installed x3 + [fm2] D2H x2928 = the shadow
# BOUND in every process with the two-geometry STORE transfers verified
# through it. THE LANE-CLASS LAWS: [kvop] op=retrieve fires only on
# EXPLICIT LMCacheEngine.retrieve API calls (the r429 ops-ladder probe
# family -- launch-2 banked 0 on the serving path, r429's 126 came from
# the ladder's own python probe); [fm3] is the MX-lane H2D load-transfer
# family (launch-6 proved it at m8g -- at fp8_e4m3 the loads ride the
# connector path while the stores ride the shadow; both censuses stay
# BANKED as the observed lane facts, never gated) -- the coerced >= 1
# law (every [r431side] line a coerced-class line -- an unclassed form
# is a RESEAT-FAIL), refusals zero, the posture HELD, interop-live NEVER
grep -q "store_lines=[1-9][0-9]*" "$D/posture.txt" 2>/dev/null \
  || { echo "R434_STORES: FAIL (zero Stored lines -- the LMC store path never fired; the G3 face stores chunks)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "kvop_lookup_lines=[1-9][0-9]*" "$D/posture.txt" 2>/dev/null \
  || { echo "R434_LOADPATH: FAIL (zero [kvop] op=lookup lines -- the engine-level lookup path never fired; the fp8 serving lane proves its loads by the lookup family, never by [kvop] op=retrieve [the explicit-API family])"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "retrieve_lines=[1-9][0-9]*" "$D/posture.txt" 2>/dev/null \
  || { echo "R434_LOADPATH: FAIL (zero retrieve INFO lines -- the connector-level retrieve never fired)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "kvhit_lines=[1-9][0-9]*" "$D/posture.txt" 2>/dev/null \
  || { echo "R434_KVHIT: FAIL (zero [kvhit] lines -- the lookup path never fired or never hit)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "fmwrap_lines=[3-9]" "$D/posture.txt" 2>/dev/null \
  || { echo "R434_SHADOW: FAIL (fmwrap=$(mkv fmwrap_lines "$D/posture.txt") installed lines -- the shadow bind never wrapped every process; launch-2 banked 3 [fmwrap] installed seat=instance shadow=True lines, one per process)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "fm2_lines=[1-9][0-9]*" "$D/posture.txt" 2>/dev/null \
  || { echo "R434_SHADOW: FAIL (zero [fm2] D2H transfer lines -- the two-geometry store transfers never verified through the shadow; launch-2 banked 2928)"; GATE_FAIL=$((GATE_FAIL+1)); }
COERCED=$(grep -o 'coerced_lines=[0-9]*' "$D/posture.txt" | head -1 | cut -d= -f2)
SIDE_TOT=$(grep -o 'r431side_total=[0-9]*' "$D/posture.txt" | head -1 | cut -d= -f2)
if [ "${COERCED:-0}" -ge 1 ] && [ "${SIDE_TOT:-0}" = "${COERCED:-0}" ]; then
  echo "R434_C_SIDE_OK (the caller-coherent re-publish fired live x$COERCED at the post-first-store seat -- the shared-pool registry collision repaired at the transfer wrap seat: every transfer finds the CALLING engine's own geometry at its own ptrs)"
else
  echo "R434_C_SIDE: FAIL (coerced=${COERCED:-0} total=${SIDE_TOT:-0} -- the re-publish never fired [the side table empty: a publish never reached the r431 wrapper] or the WRAP never reached the live call seat [read the [r431seat] lines] or an unclassed [r431side] form printed [read the [r431side] lines])"
  GATE_FAIL=$((GATE_FAIL+1))
fi
grep -q "refusal_lines_post=0" "$D/posture.txt" \
  || { echo "R434_REFUSALS_POST: FAIL (unrecognized-pool-class lines fired through the suite -- the r418 defect class resurfaced under load)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "wref_lines_post=0" "$D/posture.txt" \
  || { echo "R434_WATCHEDSEATS_POST: FAIL (permute-contiguity refusal lines fired through the suite -- read the arc r396 / p614 raise lines in $D/serve.log)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -Eq "gate_on_lines_post=([2-9]|1[0-9]+)" "$D/posture.txt" \
  || { echo "R434_POST_GATE_ON: FAIL (fewer than 2 gate=on lines post-suite -- the posture did not hold through the faces)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "interop_live_lines_post=0" "$D/posture.txt" \
  || { echo "R434_POST_INTEROP_LIVE: FAIL (the mxfp4 packed-row interop-live form fired on the fp8_e4m3 lane -- wrong posture)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "tracebacks_post=0" "$D/posture.txt" \
  || { echo "R434_POST_TRACEBACKS: FAIL (tracebacks in the post-suite log)"; GATE_FAIL=$((GATE_FAIL+1)); }
curl -s -m 10 http://127.0.0.1:8000/metrics > "$D/metrics.txt" || true

# ---- teardown + the kernel census + the verdict ----
docker exec $CNAME bash -c "pkill -f 'vllm serve'" >/dev/null 2>&1
sleep 8
docker rm -f $CNAME >/dev/null 2>&1
verify_removed || { GATE_FAIL=$((GATE_FAIL+1)); echo "R434_TEARDOWN: FAIL (stale container $CNAME)"; }
sleep 22
khealth "$D" "$GATE_K0" r434
echo "=== [r434] faces complete $(date -u +%Y-%m-%dT%H:%M:%SZ) -- the EXIT trap restores W14 ==="
if [ "$GATE_FAIL" = "0" ]; then
  echo "R434_GEMMA_FP8BOTH_LMC_VERDICT GREEN GATE_FAIL=0 lmcache=$(mkv lmcache_lines "$D/markers.txt") reseat=$(mkv reseat_lines "$D/markers.txt") coerced=$(mkv coerced_lines "$D/posture.txt") stores=$(mkv store_lines "$D/posture.txt") retrieves=$(mkv retrieve_lines "$D/posture.txt") lookup=$(mkv kvop_lookup_lines "$D/posture.txt") kvhit=$(mkv kvhit_lines "$D/posture.txt") fmwrap=$(mkv fmwrap_lines "$D/posture.txt") fm2=$(mkv fm2_lines "$D/posture.txt") fm3=$(mkv fm3_lines "$D/posture.txt") refusals=$(mkv refusal_lines_post "$D/posture.txt") gate_on_post=$(mkv gate_on_lines_post "$D/posture.txt") sixeng=$(printf '%s\n' "$SIXENG" | head -1 | cut -c1-60) $(cat "$D/aa_times.txt") $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R434_NEXT: the W14 CLEAN restore (the EXIT trap), then the bank tarball + md5 both sides in SEPARATE ssh calls, then the P7.9 law-11 enumeration amendment naming the fp8-both seats per model"
else
  echo "R434_GEMMA_FP8BOTH_LMC_VERDICT RED GATE_FAIL=$GATE_FAIL (read the R434_* FAIL lines above + $D/markers.txt + $D/posture.txt + $D/serve.log) $(date -u +%Y-%m-%dT%H:%M:%SZ)"
fi
