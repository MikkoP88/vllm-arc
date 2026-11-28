#!/bin/bash
# r275_capture.sh -- P6.47 r275: the e2m1-V loop-face RAW capture leg.
#
# THE r271 FACT this leg follows: the compare leg banked RED
# failed_checks=1 -- m4g/simple AND mkg/simple carry NEW flag modes
# ['REP-LOOP'] vs the clean g0 baseline -- while all-e4m3 m8g is
# BYTE-IDENTICAL to g0 there (0c1750eb4ee9 x3 both), so the face is
# pure e2m1-V quality drift (m4g = mxfp4 = e2m1 K+V deterministic;
# mkg = mxk8v4 = e4m3 K + e2m1 V, cold 12c0e71e5be4 vs rehits
# cf75d9ad1812).  The gate's longprobe is DERIVED from p618
# (r271_cert30_gate.sh:684) which banks NO window stats and NO raw
# text, so the flag CANNOT be dispositioned from the bank: the close-
# out decision (engineer the loop away vs lawfully re-classify with
# evidence) needs the loop TOPOLOGY -- pathological (one window
# hundreds of times) vs benign (>=4 quoting of a repetitive passage)
# -- and that needs the raw text.  p647_longprobe.py v4 was written
# for exactly this disposition and did not run.
#
# THIS leg boots the byte-mirrored m4g + mkg postures (the battery's
# own env: cert30 image, g3 skin, ARC_GRAPH=1 default -- the posture
# the banked hashes came from) and runs p275_e2m1v_capture.py: the
# byte-exact p618 simple prompt + gen() body (temp 0, mt 1536,
# enable_thinking False, no logprobs/seed) 3x per leg, re-deriving
# the BANKED hash form -- m4g should reproduce c01e5824b6f7 x3;
# a divergence there is itself a finding -- banking the RAW combined
# text per run + v4-semantics window topology (top-3 windows, n,
# span_pct, first/last offset).  No PATHOLOGICAL/BENIGN script
# verdict: that call is the close-out analysis over the banked raw.
#
# ORDER GATE: this leg runs AFTER the r274 trace chain (r273 voracle
# -> r274 trace) -- never a second GPU leg while one is live.  If the
# r274 launch log exists it must carry R274_DONE first.
#
# Artifacts -> /root/build/p647/r275_e2m1v/{out,logs}.  W14 quiesce
# before the leg loop, clean-recipe trap restore after.  Launch
# (ship + launch in SEPARATE ssh calls, md5-verified ship):
#   ARC_RIG=root@<rig> tools/ar/r275_ship.sh
#   ssh rig: nohup setsid bash /root/build/r275/r275_capture.sh \
#     > /root/build/p647/r275_e2m1v/logs/launch.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -uo pipefail
R=/root/build
P=$R/p647/r275_e2m1v
S=$R/r275
IMG=vllm-arc:v0.30.0-b70-cert30
LOG271=$R/p647/cert30_r271/logs/launch.log
LOG274=$R/p647/r274_trace/logs/launch.log
LEGS=${R275_LEGS:-"m4g mkg"}
GRAPH=${R275_GRAPH:-1}

[ -f "$S/p275_e2m1v_capture.py" ] || { echo "R275_NO_DISC (ship p275_e2m1v_capture.py first)"; exit 1; }
docker image inspect "$IMG" >/dev/null 2>&1 || { echo "R275_NO_IMAGE $IMG"; exit 1; }

# GPU law: the battery must be complete first.
if [ -f "$LOG271" ]; then
  grep -q '^R271_DONE' "$LOG271" || { echo "R275_REFUSED (battery still live -- no R271_DONE)"; exit 2; }
else
  echo "R275_REFUSED (no r271 launch log at $LOG271)"; exit 2
fi
# Order gate: once the r274 chain has a log, it must be DONE (the
# staged close-out order is r273 -> r274 -> r275).
if [ -f "$LOG274" ]; then
  grep -q '^R274_DONE' "$LOG274" || { echo "R275_REFUSED (r274 trace leg staged first -- no R274_DONE)"; exit 2; }
fi
if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
  echo "R275_BUSY (arc leg in flight)"; exit 2
fi
# Serve-script gate: either known-good hash (r271 pin or the r272 law
# bytes) -- the boot env below must ride bytes that reproduce the
# battery's posture.
SVMD5=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1 || true)
case "$SVMD5" in
  c2db777506e776a86426852b6bb80de4|892f298c6d4c52d136b72fe361b2b75d) ;;
  *) echo "R275_REFUSED (unknown serve script md5 $SVMD5 -- ship r272 or verify)"; exit 2 ;;
esac

w14_restore() {
  if [ "${R275_KEEP_DOWN:-0}" = "1" ]; then
    echo "W14_LEFT_DOWN (debug batch mode -- restore manually when done)"
    return 0
  fi
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
    echo "W14_RESTORE_SKIPPED (arc leg in flight -- its trap owns the restore)"
    return 0
  fi
  bash $R/r262_w14_restore.sh > $P/logs/w14_restore_r275.log 2>&1
  rc=$?
  grep -E "^W14_" $P/logs/w14_restore_r275.log | tail -3 || true
  echo "W14_RESTORE rc=$rc $(date -u +%Y-%m-%dT%H:%M:%SZ) log=$P/logs/w14_restore_r275.log"
}
trap w14_restore EXIT

mkdir -p $P/logs $P/out
echo "R275_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG legs=[$LEGS] graph=$GRAPH serve_md5=$SVMD5 disc_md5=$(md5sum $S/p275_e2m1v_capture.py | cut -d' ' -f1)"

echo "=== [r275] W14 quiesce $(date +%H:%M:%S) ==="
docker stop radiance-test >/dev/null 2>&1 || true
Q=0
while [ $Q -lt 90 ]; do
  ss -tln 2>/dev/null | grep -q ':8000 ' || break
  sleep 2; Q=$((Q+1))
done
ss -tln 2>/dev/null | grep -q ':8000 ' && echo "R275_WARN_PORT8000_STILL_HELD"
sleep 5

for LEG in $LEGS; do
  case "$LEG" in
    m4g) KVD=mxfp4 ;;   # e2m1 K + e2m1 V (2.58x)
    mkg) KVD=mxk8v4 ;;  # e4m3 K + e2m1 V (1.75x) -- the r271 RED lane
    *) echo "R275_LEG_UNKNOWN $LEG (legs: m4g mkg)"; exit 2 ;;
  esac
  CNAME=arc-r275-$LEG
  echo "=== [r275] boot $LEG posture (kvd=$KVD, g3 skin, graph=$GRAPH) $(date +%H:%M:%S) ==="
  docker rm -f $CNAME >/dev/null 2>&1 || true
  nohup env \
    ARC_IMAGE=$IMG ARC_NAME=$CNAME \
    ARC_MODEL=/models/gemma4-31b ARC_SERVED=gemma4-31b \
    ARC_QUANT=fp8 ARC_GMU=0.8 ARC_GRAPH=$GRAPH ARC_SPEC=0 ARC_LMC=0 \
    ARC_RPC_TIMEOUT=1200 ARC_MAXLEN=40960 ARC_FP8=0 \
    ARC_TEMPLATE=/root/build/chat_template_gemma4.jinja \
    ARC_RPARSER= ARC_TPARSER= \
    ARC_KVDTYPE=$KVD ARC_MXKV_NATIVE=1 \
    bash $R/serve_arc_b70.sh > $P/logs/boot_$LEG.out 2>&1 &
  BOOTPID=$!
  B=0
  while [ $B -lt 60 ]; do
    grep -q "ARC_SERVE_LAUNCHED" $P/logs/boot_$LEG.out 2>/dev/null && break
    kill -0 $BOOTPID 2>/dev/null || break
    sleep 2; B=$((B+1))
  done
  grep -E "ARC_SERVE_LAUNCHED|ARC_SERVE_SKIN" $P/logs/boot_$LEG.out | head -2 | cut -c1-240 || true
  if ! grep -q "ARC_SERVE_LAUNCHED" $P/logs/boot_$LEG.out 2>/dev/null; then
    echo "R275_BOOT_FAIL $LEG (no serve line after $((B*2))s)"; tail -20 $P/logs/boot_$LEG.out; exit 3
  fi

  echo "=== [r275] $LEG health poll (identity-verified) ==="
  H=0; HEALTH=""
  while [ $H -lt 1500 ]; do
    M=$(curl -s --max-time 3 http://127.0.0.1:8000/v1/models 2>/dev/null || true)
    echo "$M" | grep -q "gemma4-31b" && { HEALTH="$M"; break; }
    sleep 3; H=$((H+1))
  done
  [ -n "$HEALTH" ] || { echo "R275_HEALTH_FAIL $LEG (no gemma4-31b identity after $((H*3))s)"; exit 4; }
  echo "HEALTH_OK_r275_$LEG $(date -u +%H:%M:%SZ) (identity-verified)"

  echo "=== [r275] $LEG capture: 3x the byte-exact simple face ==="
  python3 $S/p275_e2m1v_capture.py $P/out/capture_$LEG.json --leg $LEG \
    > $P/out/capture_$LEG.out 2>&1
  CRC=$?
  cat $P/out/capture_$LEG.out
  # the gate-line form (tick polling greps this): the disposition
  # inputs per leg -- identical + shas + rep_loop count + top window
  grep -E "^P275_CAPTURE" $P/out/capture_$LEG.out | sed "s/^P275_CAPTURE/R275_LEG [$LEG]/" || true
  TOPN=$(python3 -c "
import json
d = json.load(open('$P/out/capture_$LEG.json'))
t = d['runs'][0].get('topology', {}).get('top_windows') or [{}]
print(t[0].get('n', 0))" 2>/dev/null || echo NA)
  echo "R275_LEG_DONE $LEG capture_rc=$CRC topwin_n=$TOPN $(date -u +%H:%M:%SZ)"

  docker cp $CNAME:/root/serve_full.log $P/out/serve_$LEG.log >/dev/null 2>&1 || echo "R275_SERVE_LOG_MISSING $LEG"
  docker rm -f $CNAME >/dev/null 2>&1
done

echo "R275_DONE rc=0 $(date -u +%Y-%m-%dT%H:%M:%SZ) legs=[$LEGS]"
exit 0
