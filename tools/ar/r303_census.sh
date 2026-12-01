#!/bin/bash
# r303_census.sh -- the r303 T1-census leg (run on the rig): the
# evidence capture for the r301 battery's single RED check
# (`LONGRETURN: FAIL code: garble flags [['REP-LOOP']]` -- the T1
# seed-1234 SAMPLED pair on the fpc leg; the greedy T0 path clean,
# hash-stable a7d34c8b1646 across cycles + churn rehits). The probe
# (r303_t1census.py) EXECS the shipped p647 longprobe bytes (md5
# pinned) -- the exact request path that flagged -- and banks, per
# posture:
#   fpc  (ARC_FP8_CONT=1, the r301 fpc leg env byte-exact):
#     - T0 raw text per class, pinned vs the r301-banked hashes
#     - the T1 seed-1234 pair per class, pinned vs the banked t1
#       hashes (the flagged code draw: dcd30e997792)
#     - the window census on the flagged code T1 text (WHAT
#       repeated, with context)
#     - a 12-seed T1 base-rate sample (code class)
#   ctrl (the same env minus ARC_FP8_CONT -- default fp8 routing on
#     the same image): the same faces unpinned (the ctrl leg never
#     ran the suite; no banked expectation) -- the base-rate control.
# The fpc-vs-ctrl base-rate differential + the flagged text's
# coherence are the r283-form conditions for the r304 amendment. NO
# VERDICT is issued here -- evidence only (the r281 law).
# Teardown: EXIT-trap W14 restore (r262_w14_restore.sh, the
# stale-baton clean recipe). Ship first: tools/ar/r303_ship.sh.
set -uo pipefail
R=/root/build
P=$R/p649/r303_t1census
IMG=${IMG:-vllm-arc:v0.30.0-b70-cert32}
CNAME=arc-c32r3
PROBE=$R/p303/r303_t1census.py
[ -f "$PROBE" ] || { echo "R303_NO_PROBE $PROBE (run r303_ship.sh)"; exit 1; }
[ -f $R/serve_arc_b70.sh ] || { echo "R303_NO_SERVE_SCRIPT"; exit 1; }
GOTSS=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d" " -f1)
case "$GOTSS" in
  56b913da04b787ee4a3de87991bf0e6c) ;;
  *) echo "R303_SERVE_SCRIPT_STALE ($GOTSS -- need the r299 build: the ARC_FP8_CONT passthrough hook)"; exit 1 ;;
esac
if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
  echo "R303_BUSY (arc leg in flight)"; exit 2
fi
docker image inspect "$IMG" >/dev/null 2>&1 || { echo "R303_NO_IMAGE $IMG"; exit 1; }
mkdir -p "$P/logs"
echo "R303_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG bank=$P postures=[fpc ctrl]"

# the r301 fpc/ctrl leg env, byte-exact from the banked leg_env.txt
QWEN_FP8="ARC_MODEL=/models/qwen3.8-27b-fp8 ARC_SERVED=qwen3.8-27b-fp8 ARC_GRAPH=1 ARC_SPEC=3 ARC_FP8=1"

w14_restore() {
  docker rm -f $CNAME >/dev/null 2>&1
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
    echo "W14_RESTORE_SKIPPED (arc leg in flight)"
    return 0
  fi
  mkdir -p $R/logs
  bash $R/r262_w14_restore.sh > $R/logs/w14_restore_r303.log 2>&1
  local rc=$?
  grep -hE "^W14_(STALE_BATON_DIRS_REMOVED|SERVE_LAUNCHED|HEALTH_OK|GEN_OK|GEN_FAIL|RESTORE_FAIL|FINAL|ALREADY_HEALTHY)" \
    $R/logs/w14_restore_r303.log || true
  echo "W14_RESTORE rc=$rc $(date -u +%Y-%m-%dT%H:%M:%SZ) log=$R/logs/w14_restore_r303.log"
}
trap w14_restore EXIT

verify_removed() {
  local i=0
  while [ $i -lt 15 ]; do
    [ -z "$(docker ps -a --filter name=^/"$CNAME"$ -q)" ] && return 0
    sleep 2; i=$((i + 1))
  done
  echo "R303_STALE_CONTAINER $CNAME"; return 1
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
  echo "R303_W14_NOT_HEALTHY at entry -- waiting for its boot to settle"
  i=0
  while [ $i -lt 100 ]; do
    curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1 && break
    i=$((i + 1)); sleep 10
  done
  if ! curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "R303_W14_STILL_DOWN -- running the clean restore first"
    bash $R/r262_w14_restore.sh > $R/logs/w14_restore_r303_entry.log 2>&1 || true
  fi
fi
docker stop radiance-test >/dev/null 2>&1
sleep 5

# $1 = posture (fpc|ctrl) $2 = pin_t0 $3 = pin_t1 $4 = extra env
census_leg() {
  local POST=$1 PINT0=$2 PINT1=$3 EXTRA=$4
  local CD=$P/$POST
  mkdir -p "$CD"
  { echo "posture=$POST image=$IMG pin_t0=$PINT0 pin_t1=$PINT1"; echo "env=[$QWEN_FP8 $EXTRA]"; } > "$CD/leg_env.txt"
  echo "=== [$POST] boot $(date +%H:%M:%S) extra=[$EXTRA] ==="
  nohup env ARC_IMAGE="$IMG" ARC_NAME=$CNAME $QWEN_FP8 $EXTRA \
    bash $R/serve_arc_b70.sh > "$CD/boot.txt" 2>&1 &
  if ! boot_wait "$POST"; then
    echo "R303_BOOT_FAIL_$POST"
    docker cp $CNAME:/root/serve_full.log "$CD/serve.log" >/dev/null 2>&1 || true
    docker exec $CNAME tail -30 /root/serve_full.log 2>/dev/null
    docker rm -f $CNAME >/dev/null 2>&1; verify_removed || true
    R303_FAIL=$((R303_FAIL+1)); return 1
  fi
  echo "HEALTH_OK_$POST $(date +%H:%M:%S)"
  sleep 5
  {
    echo "act_route_lines=$(gcount 'Using fp8 continuation-override backend')"
    echo "act_impl_lines=$(gcount 'Using fp8 continuation override')"
    echo "mx_backend_lines=$(gcount 'Using MX KV attention backend')"
    echo "lmcache_lines=$(gcount 'LMCacheConnector')"
    echo "tracebacks=$(gcount 'Traceback (most recent call last)')"
  } > "$CD/markers.txt"
  cat "$CD/markers.txt"
  # posture proof (fail-loud: the census text is only the flagged
  # lane's bytes if the override ENGAGED on fpc and STAYED OFF on ctrl)
  if [ "$POST" = fpc ]; then
    grep -Eq "act_route_lines=[1-9]" "$CD/markers.txt" \
      && grep -Eq "act_impl_lines=[1-9]" "$CD/markers.txt" \
      || { echo "POSTURE_FAIL[$POST]: the override did NOT engage"; R303_FAIL=$((R303_FAIL+1)); }
  else
    grep -q "act_route_lines=0" "$CD/markers.txt" \
      && grep -q "act_impl_lines=0" "$CD/markers.txt" \
      || { echo "POSTURE_FAIL[$POST]: the override engaged on the DEFAULT lane"; R303_FAIL=$((R303_FAIL+1)); }
  fi
  (cd "$CD" && ARC_PROBE_MODEL=qwen3.8-27b-fp8 python3 "$PROBE" \
     "$POST" "$PINT0" "$PINT1" > census.out 2>&1) || true
  grep -E "^P303_(SRC_MD5|T0 |T1P |WIN_CENSUS|BASE_RATE|DONE)" "$CD/census.out" || true
  local PF
  PF=$(grep -oE "fails=[0-9]+" "$CD/census.out" | head -1 | cut -d= -f2)
  if [ "${PF:-1}" = 0 ]; then
    echo "CENSUS_PINS_OK[$POST]: every pin + determinism check green (the census reads the banked bytes)"
  else
    echo "CENSUS_FAIL[$POST]: probe fails=${PF:-none} (pins or determinism; bank the capture anyway -- investigate)"
    R303_FAIL=$((R303_FAIL+1))
  fi
  docker cp $CNAME:/root/serve_full.log "$CD/serve.log" >/dev/null 2>&1 || true
  docker exec $CNAME bash -c "pkill -f 'vllm serve'" >/dev/null 2>&1
  sleep 8
  docker rm -f $CNAME >/dev/null 2>&1
  verify_removed || { R303_FAIL=$((R303_FAIL+1)); return 1; }
  echo "=== [$POST] done $(date +%H:%M:%S) ==="
}

R303_FAIL=0
census_leg fpc a7d34c8b1646 dcd30e997792 "ARC_FP8_CONT=1" || true
census_leg ctrl - - "" || true

# the census table: both postures' pinned faces, the flagged window,
# and the base-rate differential, one block for the classification
for spec in fpc ctrl; do
  echo "--- census[$spec]:"
  grep -E "^P303_(T0 |T1P |WIN |CTX|BASE )" "$P/$spec/census.out" 2>/dev/null | head -46
done

cd "$P"
find . -type f \( -name "*.json" -o -name "*.raw" -o -name "*.out" -o -name "*.txt" -o -name "serve.log" -o -name "markers.txt" \) -exec sha256sum {} \; > SHA256SUMS 2>/dev/null || true
echo "R303_DONE rc=$([ $R303_FAIL = 0 ] && echo 0 || echo $R303_FAIL) $(date -u +%Y-%m-%dT%H:%M:%SZ) bank=$P (evidence banked; classification = the next rung)"
[ $R303_FAIL = 0 ] || exit 1
exit 0
