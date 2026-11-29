#!/bin/bash
# r286_qwen_record.sh -- the qwen record-face re-measurement on the
# cert31 shipping image (the improvement-convergence law: record lines
# cite the image that ships, and the r138/q138 record faces were
# measured on cert23) + the r285 env-read census piggyback (bank the
# engine's ACTUAL runtime environ per boot via /proc/<pid>/environ of
# EngineCore -- the face the r285 source-level census could not see).
#
# Two cells, byte-exact r138 postures (the banked r138 faces are the
# cert23 comparison base, same tag scheme so standard tooling loads
# these faces):
#   qf3  qwen fp8 checkpoint + MTP k3      (the certified incumbent)
#   q43  qwen mxfp4 W4A16 online + MTP k3   (the decode champion)
# Protocol = the r138 close-out faces byte-for-byte: p138_face.py ctx
# sweep 1K/8K/32K/64K/128K @ temperature 0.0, 600 out tokens, per-tag
# crc32-seeded unique prompts (LMCache cache-hit law), same tag scheme
# <cell>_c<ctx>_t0.0.
#
# Refuses: live arc container (two-legs law), stale serve script (md5
# e4e7fd4a -- the r282 attribution-sweep bytes; functional parity with
# the rig's 892f298c proven by diff: 5 comment/echo lines only),
# missing image. W14 entry quiesce + EXIT-trap restore
# (r262_w14_restore.sh; never stop a restore boot in its first ~3 min).
#
# Ship first (SEPARATE ssh calls, md5-verified): tools/ar/r286_ship.sh
# Launch (SEPARATE ssh call, pre-mkdir'd log dir):
#   ssh rig: mkdir -p /root/build/p647/r286_qwen_record/logs && \
#     nohup setsid bash /root/build/p286/r286_qwen_record.sh \
#       > /root/build/p647/r286_qwen_record/logs/launch.log 2>&1 &
set -uo pipefail
R=/root/build
P=$R/p647/r286_qwen_record
IMG=${IMG:-vllm-arc:v0.30.0-b70-cert31}
CNAME=arc-r286
CTXS="1024 8192 32768 65536 131072"

# ------------------------------------------------------------ refuse stack
[ -f $R/p138_face.py ] || { echo "R286_NO_PROBE (run r286_ship.sh)"; exit 1; }
[ -f $R/serve_arc_b70.sh ] || { echo "R286_NO_SERVE_SCRIPT"; exit 1; }
GOTSS=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d" " -f1)
[ "$GOTSS" = "e4e7fd4a80f8046798d6170e276f5dc8" ] \
  || { echo "R286_SERVE_SCRIPT_STALE ($GOTSS)"; exit 1; }
if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
  echo "R286_BUSY (arc leg in flight)"; exit 2
fi
docker image inspect "$IMG" >/dev/null 2>&1 \
  || { echo "R286_NO_IMAGE $IMG"; exit 1; }
mkdir -p "$P/logs"
echo "R286_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG bank=$P"
md5sum $R/serve_arc_b70.sh $R/p138_face.py > "$P/shipped.md5" 2>/dev/null

# r138 postures, byte-exact (p138_report.py QF8/QMX + ARC_SPEC=3)
QF3="ARC_MODEL=/models/qwen3.8-27b-fp8 ARC_SERVED=qwen3.8-27b-fp8 ARC_GRAPH=1 ARC_LMC=1 ARC_FP8=1 ARC_SPEC=3"
Q43='ARC_MODEL=/models/qwen3.8-27b ARC_SERVED=qwen3.8-27b ARC_QUANTCFG={"ignore":["*visual*","*linear_attn*","mtp.fc"]} ARC_GMU=0.85 ARC_GRAPH=1 ARC_LMC=1 ARC_FP8=0 ARC_QUANT=mxfp4 ARC_MXFP4_MODE=w4a16 ARC_SPEC=3'

w14_restore() {
  docker rm -f $CNAME >/dev/null 2>&1
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
    echo "W14_RESTORE_SKIPPED (arc leg in flight)"
    return 0
  fi
  mkdir -p $R/logs
  bash $R/r262_w14_restore.sh > $R/logs/w14_restore_r286.log 2>&1
  local rc=$?
  grep -hE "^W14_(STALE_BATON_DIRS_REMOVED|SERVE_LAUNCHED|HEALTH_OK|GEN_OK|GEN_FAIL|RESTORE_FAIL|FINAL|ALREADY_HEALTHY)" \
    $R/logs/w14_restore_r286.log || true
  echo "W14_RESTORE rc=$rc $(date -u +%Y-%m-%dT%H:%M:%SZ) log=$R/logs/w14_restore_r286.log"
}
trap w14_restore EXIT

verify_removed() {
  local i=0
  while [ $i -lt 15 ]; do
    [ -z "$(docker ps -a --filter name=^/"$CNAME"$ -q)" ] && return 0
    sleep 2; i=$((i + 1))
  done
  echo "R286_STALE_CONTAINER $CNAME"; return 1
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
  echo "R286_W14_NOT_HEALTHY at entry -- waiting for its boot to settle"
  i=0
  while [ $i -lt 100 ]; do
    curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1 && break
    i=$((i + 1)); sleep 10
  done
  if ! curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "R286_W14_STILL_DOWN -- running the clean restore first"
    bash $R/r262_w14_restore.sh > $R/logs/w14_restore_r286_entry.log 2>&1 || true
  fi
fi
docker stop radiance-test >/dev/null 2>&1
sleep 5

FACES_OK=0; FACES_TOT=0

# $1 cell  $2 served name  $3 env string
face_sweep() {
  local CELL=$1 SERVED=$2 ENVV=$3
  local CD=$P/$CELL n_ok=0 n_tot=0 first=1
  mkdir -p "$CD"
  echo "cell=$CELL image=$IMG served=$SERVED" > "$CD/leg_env.txt"
  echo "env=[$ENVV]" >> "$CD/leg_env.txt"
  echo "=== [$CELL] boot $(date +%H:%M:%S) ==="
  nohup env ARC_IMAGE="$IMG" ARC_NAME=$CNAME $ENVV \
    bash $R/serve_arc_b70.sh > "$CD/boot.txt" 2>&1 &
  if ! boot_wait "$CELL"; then
    echo "[$CELL] BOOT_FAIL"
    docker cp $CNAME:/root/serve_full.log "$CD/serve.log" >/dev/null 2>&1 || true
    grep -m1 "^ARC_SERVE" "$CD/boot.txt" > "$CD/posture.txt" 2>/dev/null || true
    echo "BOOT_FAIL" > "$CD/outcome.txt"
    docker rm -f $CNAME >/dev/null 2>&1
    verify_removed || true
    echo "R286_CELL_DONE $CELL outcome=BOOT_FAIL"
    return 0
  fi
  # identity gate (W14-owns-port-8000 law): the engine we just booted
  curl -s -m 8 http://127.0.0.1:8000/v1/models > "$CD/models.json" 2>/dev/null || true
  if ! grep -q "\"$SERVED\"" "$CD/models.json" 2>/dev/null; then
    echo "[$CELL] IDENTITY_MISMATCH (expected $SERVED)"
    docker cp $CNAME:/root/serve_full.log "$CD/serve.log" >/dev/null 2>&1 || true
    grep -m1 "^ARC_SERVE" "$CD/boot.txt" > "$CD/posture.txt" 2>/dev/null || true
    echo "IDENTITY_FAIL" > "$CD/outcome.txt"
    docker rm -f $CNAME >/dev/null 2>&1
    verify_removed || true
    echo "R286_CELL_DONE $CELL outcome=IDENTITY_FAIL"
    return 0
  fi
  # posture + the env-read census (EngineCore's actual runtime environ)
  grep -m1 "^ARC_SERVE" "$CD/boot.txt" > "$CD/posture.txt" || true
  grep -m1 "^ARC_SERVE_SKIN" "$CD/boot.txt" >> "$CD/posture.txt" 2>/dev/null || true
  ECPID=$(docker exec $CNAME pgrep -f EngineCore 2>/dev/null | head -1)
  [ -z "$ECPID" ] && ECPID=$(docker exec $CNAME pgrep -f "vllm serve" 2>/dev/null | head -1)
  if [ -n "$ECPID" ]; then
    docker exec $CNAME cat /proc/$ECPID/environ 2>/dev/null \
      | tr '\0' '\n' | grep -E '^(ARC_|VLLM_|LMCACHE_|CCL_|ZE_)' | sort > "$CD/engine_environ.txt"
    echo "[$CELL] census pid=$ECPID vars=$(wc -l < "$CD/engine_environ.txt")"
  else
    echo "[$CELL] census MISSING (no EngineCore/vllm pid)"
    : > "$CD/engine_environ.txt"
  fi
  docker cp $R/p138_face.py $CNAME:/root/p138_face.py
  local ctx TAG TMO i got
  for ctx in $CTXS; do
    TAG="${CELL}_c${ctx}_t0.0"
    TMO=90; [ $first = 1 ] && TMO=150
    docker exec $CNAME rm -f /root/p138_face_$TAG.json
    echo "[$CELL] face ctx=$ctx (poll max ${TMO}0s)"
    docker exec -d $CNAME /opt/venv/bin/python /root/p138_face.py \
      $ctx 600 "$TAG" "$SERVED" 0.0
    i=0; got=""
    while [ $i -lt $TMO ]; do
      if docker exec $CNAME test -s /root/p138_face_$TAG.json; then got=1; break; fi
      i=$((i + 1)); sleep 10
    done
    n_tot=$((n_tot + 1))
    if [ "$got" = 1 ]; then
      docker cp $CNAME:/root/p138_face_$TAG.json "$CD/" >/dev/null 2>&1 \
        && n_ok=$((n_ok + 1)) && echo "[$CELL] face ok ctx=$ctx"
    else
      echo "[$CELL] face MISS ctx=$ctx"
    fi
    first=0
  done
  docker cp $CNAME:/root/serve_full.log "$CD/serve.log" >/dev/null 2>&1 || true
  docker rm -f $CNAME >/dev/null 2>&1
  verify_removed || true
  [ "$n_ok" = "$n_tot" ] && echo "FACES_OK" > "$CD/outcome.txt" \
    || echo "FACES_PART $n_ok/$n_tot" > "$CD/outcome.txt"
  echo "R286_CELL_DONE $CELL faces_ok=$n_ok/$n_tot"
  FACES_OK=$((FACES_OK + n_ok)); FACES_TOT=$((FACES_TOT + n_tot))
}

face_sweep qf3 qwen3.8-27b-fp8 "$QF3"
face_sweep q43 qwen3.8-27b "$Q43"

CENSUS_N=$(ls $P/*/engine_environ.txt 2>/dev/null | wc -l)
echo "R286_DONE cells=2 faces_ok=$FACES_OK/$FACES_TOT census=$CENSUS_N/2 $(date -u +%Y-%m-%dT%H:%M:%SZ)"
