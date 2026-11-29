#!/bin/bash
# r281_capture.sh -- the r281 evidence-capture leg (run on the rig):
# reproduce the r280 battery's simple-class longprobe rides on FOUR
# lanes (m4g mkg m8g g0) and bank the RAW combined text + the
# classifier's own window census, so the GEMMA_COMPARE REP-LOOP flags
# (m4g/mkg flagged, g0/m8g clean -- RED on both the cert30 and cert31
# batteries, hash-stable across every phase and image) can be
# CLASSIFIED from evidence instead of inferred from flags. The probe
# (p281_ramble_capture.py) replays the EXACT longprobe request (gemma
# g3 skin, chat endpoint, temperature 0.0, max_tokens 1536,
# enable_thinking False, the build_simple() prompt verbatim) and the
# leg pins each lane's capture sha against the r280-banked hash:
#   m4g c01e5824b6f7  mkg cf75d9ad1812  m8g 0c1750eb4ee9  g0 0c1750eb4ee9
# A sha match = the census reads the EXACT bytes the battery flagged.
# NO verdict is issued here about think-spam vs defect -- this leg
# only banks evidence (the classification call is the next rung, on
# the owner's comparative law). Teardown: EXIT-trap W14 restore
# (r262_w14_restore.sh, the stale-baton clean recipe).
# Ship first (separate ssh calls, md5-verified): tools/ar/r281_ship.sh
#   ARC_RIG=root@<rig> tools/ar/r281_ship.sh
# Launch (SEPARATE ssh call, pre-mkdir'd log dir):
#   ssh rig: mkdir -p /root/build/p647/r281_ramble/logs && \
#     nohup setsid bash /root/build/p281/r281_capture.sh \
#       > /root/build/p647/r281_ramble/logs/launch.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -uo pipefail
R=/root/build
P=$R/p647/r281_ramble
IMG=${IMG:-vllm-arc:v0.30.0-b70-cert31}
CNAME=arc-c31r
PROBE=$R/p281/p281_ramble_capture.py
[ -f "$PROBE" ] || { echo "R281_NO_PROBE $PROBE (run r281_ship.sh)"; exit 1; }
[ -f $R/serve_arc_b70.sh ] || { echo "R281_NO_SERVE_SCRIPT"; exit 1; }
GOTSS=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d" " -f1)
case "$GOTSS" in
  c2db777506e776a86426852b6bb80de4|892f298c6d4c52d136b72fe361b2b75d) ;;
  *) echo "R281_SERVE_SCRIPT_STALE ($GOTSS)"; exit 1 ;;
esac
if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
  echo "R281_BUSY (arc leg in flight)"; exit 2
fi
docker image inspect "$IMG" >/dev/null 2>&1 || { echo "R281_NO_IMAGE $IMG"; exit 1; }
mkdir -p "$P/logs"
echo "R281_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG bank=$P legs=[${*:-m4g mkg m8g g0}]"

GEMMA_NAT="ARC_MODEL=/models/gemma4-31b ARC_SERVED=gemma4-31b ARC_QUANT=fp8 ARC_GMU=0.8 ARC_GRAPH=1 ARC_SPEC=0 ARC_LMC=0 ARC_RPC_TIMEOUT=1200 ARC_MAXLEN=40960 ARC_FP8=0 ARC_TEMPLATE=/root/build/chat_template_gemma4.jinja ARC_RPARSER= ARC_TPARSER="

w14_restore() {
  docker rm -f $CNAME >/dev/null 2>&1
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
    echo "W14_RESTORE_SKIPPED (arc leg in flight)"
    return 0
  fi
  mkdir -p $R/logs
  bash $R/r262_w14_restore.sh > $R/logs/w14_restore_r281.log 2>&1
  local rc=$?
  grep -hE "^W14_(STALE_BATON_DIRS_REMOVED|SERVE_LAUNCHED|HEALTH_OK|GEN_OK|GEN_FAIL|RESTORE_FAIL|FINAL|ALREADY_HEALTHY)" \
    $R/logs/w14_restore_r281.log || true
  echo "W14_RESTORE rc=$rc $(date -u +%Y-%m-%dT%H:%M:%SZ) log=$R/logs/w14_restore_r281.log"
}
trap w14_restore EXIT

verify_removed() {
  local i=0
  while [ $i -lt 15 ]; do
    [ -z "$(docker ps -a --filter name=^/"$CNAME"$ -q)" ] && return 0
    sleep 2; i=$((i + 1))
  done
  echo "R281_STALE_CONTAINER $CNAME"; return 1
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

# never stop W14 inside a restore boot's first minutes (stale-baton law)
if ! curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1; then
  echo "R281_W14_NOT_HEALTHY at entry -- waiting for its boot to settle"
  i=0
  while [ $i -lt 100 ]; do
    curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1 && break
    i=$((i + 1)); sleep 10
  done
  if ! curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "R281_W14_STILL_DOWN -- running the clean restore first"
    bash $R/r262_w14_restore.sh > $R/logs/w14_restore_r281_entry.log 2>&1 || true
  fi
fi
docker stop radiance-test >/dev/null 2>&1
sleep 5

# $1 = lane $2 = expected sha (the r280-banked hash) $3 = extra env
capture_leg() {
  local LEGN=$1 WANT=$2 EXTRA=$3
  local CD=$P/$LEGN
  mkdir -p "$CD"
  { echo "leg=$LEGN image=$IMG expected_sha=$WANT"; echo "env=[$EXTRA]"; } > "$CD/leg_env.txt"
  echo "=== [$LEGN] boot $(date +%H:%M:%S) expected_sha=$WANT ==="
  nohup env ARC_IMAGE="$IMG" ARC_NAME=$CNAME $GEMMA_NAT $EXTRA \
    bash $R/serve_arc_b70.sh > "$CD/boot.txt" 2>&1 &
  if ! boot_wait "$LEGN"; then
    echo "R281_BOOT_FAIL_$LEGN"
    docker cp $CNAME:/root/serve_full.log "$CD/serve.log" >/dev/null 2>&1 || true
    docker exec $CNAME tail -30 /root/serve_full.log 2>/dev/null
    docker rm -f $CNAME >/dev/null 2>&1; verify_removed || true
    R281_FAIL=$((R281_FAIL+1)); return 1
  fi
  echo "HEALTH_OK_$LEGN $(date +%H:%M:%S)"
  sleep 5
  {
    echo "mx_backend_lines=$(gcount 'Using MX KV attention backend')"
    echo "skin_template_lines=$(gcount 'chat_template_gemma4.jinja')"
    echo "tracebacks=$(gcount 'Traceback (most recent call last)')"
  } > "$CD/markers.txt"
  cat "$CD/markers.txt"
  ARC_PROBE_MODEL=gemma4-31b python3 "$PROBE" "$CD" "$LEGN" \
    > "$CD/capture.out" 2>&1 || true
  cat "$CD/capture.out"
  local GOT
  GOT=$(grep -oE "sha=[0-9a-f]{12}" "$CD/capture.out" | head -1 | cut -d= -f2)
  local DET
  DET=$(grep -oE "deterministic=[A-Za-z]+" "$CD/capture.out" | head -1 | cut -d= -f2)
  if [ "${GOT:-none}" = "$WANT" ]; then
    echo "CAPTURE_SHA_OK[$LEGN]: got=$GOT want=$WANT (the census reads the EXACT banked bytes)"
  else
    echo "CAPTURE_SHA_MISMATCH[$LEGN]: got=${GOT:-none} want=$WANT -- the ride did NOT reproduce the battery bytes (bank the capture anyway; investigate)"
    R281_FAIL=$((R281_FAIL+1))
  fi
  [ "${DET:-False}" = "True" ] || { echo "CAPTURE_NONDET[$LEGN]: the two rides differ"; R281_FAIL=$((R281_FAIL+1)); }
  docker cp $CNAME:/root/serve_full.log "$CD/serve.log" >/dev/null 2>&1 || true
  docker exec $CNAME bash -c "pkill -f 'vllm serve'" >/dev/null 2>&1
  sleep 8
  docker rm -f $CNAME >/dev/null 2>&1
  verify_removed || { R281_FAIL=$((R281_FAIL+1)); return 1; }
  echo "=== [$LEGN] done $(date +%H:%M:%S) ==="
}

R281_FAIL=0
LEGS=${*:-"m4g mkg m8g g0"}
for spec in $LEGS; do
  case $spec in
    m4g) capture_leg m4g c01e5824b6f7 "ARC_KVDTYPE=mxfp4 ARC_MXKV_NATIVE=1" || true ;;
    mkg) capture_leg mkg cf75d9ad1812 "ARC_KVDTYPE=mxk8v4 ARC_MXKV_NATIVE=1" || true ;;
    m8g) capture_leg m8g 0c1750eb4ee9 "ARC_KVDTYPE=mxfp8 ARC_MXKV_NATIVE=1" || true ;;
    g0)  capture_leg g0  0c1750eb4ee9 "" || true ;;
    *) echo "R281_UNKNOWN_LEG $spec"; R281_FAIL=$((R281_FAIL+1)) ;;
  esac
done

# the census table: every lane's hot-window summary, one block for the
# classification call (the raw JSONs carry the full context + channels)
for spec in $LEGS; do
  echo "--- census[$spec]:"
  grep -E "^P281_RIDE|^  WIN|^  CTX" "$P/$spec/capture.out" 2>/dev/null | head -11
done

cd "$P"
find . -type f \( -name "*.json" -o -name "*.raw" -o -name "*.out" -o -name "*.txt" -o -name "serve.log" -o -name "markers.txt" \) -exec sha256sum {} \; > SHA256SUMS 2>/dev/null || true
echo "R281_DONE rc=$([ $R281_FAIL = 0 ] && echo 0 || echo $R281_FAIL) $(date -u +%Y-%m-%dT%H:%M:%SZ) bank=$P (evidence banked; classification = the next rung)"
[ $R281_FAIL = 0 ] || exit 1
exit 0
