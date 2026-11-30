#!/bin/bash
# r291_probe_battery.sh -- THE PHASE-4 DECISIVE ACCEPTANCE PROBE (the
# r289 verdict's named continuation; owner arc phase C's closure
# instrument). The r289 analysis leg proved single-face acceptance is
# content-determined -- no causal handle on KV-precision from the
# r287 e2e faces. This probe fixes the content: the r238 counter
# method (acc/step = accepted_tokens/drafts from /metrics deltas)
# applied with ONE byte-identical prompt across all three MX KV
# lanes (r291_probe.py, the SAME-PROMPT law -- Random(20261129), no
# tag/slot seed), at the hinted rung 32K + the 8K steady control,
# n1 + n8 each, k3 spec, MT=600. The n1 faces carry ~155 drafts; the
# n8 faces ~1240 (the r238 base had ~300/lane and resolved a 0.03
# V-effect, so the n8 faces alone are decisive).
#
# 3 cells (one boot each; vmatrix law):
#   kvm4 (e2m1 K + e2m1 V) / kvm8 (e4m3 K + e4m3 V) / kvmk (e4m3 K +
#   e2m1 V) at the r241 CERTIFIED LMC-free posture (ARC_LMC=0 explicit)
#   on cert31. Reading: kvm4-vs-kvm8 isolates BOTH-K precision; kvmk
#   vs kvm8 isolates V alone (K fixed e4m3); kvmk vs kvm4 isolates K
#   alone (V fixed e2m1) -- the 2x2 factorial the r238 mining ran.
#
# VERDICT LAWS (the r289 verdict):
#   probe clean (acceptance within the r238 bands: K-cost ~6%, V sub-
#   noise) -> phase 4 CLOSES (mxfp4 KV dominant at every measured
#   operating point; the hybrid mxk8v4 dominated) and the arc
#   proceeds to phase 5 (W4A8);
#   a real 32K-specific V/K effect -> the hybrid gains its case at
#   that rung and the implementation leg proceeds as specified.
# The probe's JSONs are analysis evidence, NEVER report faces (the
# same-prompt law breaks the face-tag seed law on purpose).
#
# Env census + posture (pool + lmc_lines) + skin family-bytes (q) on
# every boot. Refuses: live arc container, stale serve script (md5
# e4e7fd4a), missing probe, missing image. W14 entry quiesce +
# EXIT-trap restore via the CLEAN recipe (r262_w14_restore.sh).
#
# Ship first (SEPARATE ssh calls, md5-verified): tools/ar/r291_ship.sh
# Launch (SEPARATE ssh call, pre-mkdir'd log dir; ~45 min class):
#   ssh rig: mkdir -p /root/build/p647/r291_accept/logs && \
#     nohup setsid bash /root/build/p291/r291_probe_battery.sh \
#       > /root/build/p647/r291_accept/logs/launch.log 2>&1 &
set -uo pipefail
R=/root/build
P=$R/p647/r291_accept
IMG=${IMG:-vllm-arc:v0.30.0-b70-cert31}
CNAME=arc-r291
MT=600
FACES="8192:1 8192:8 32768:1 32768:8"

# ------------------------------------------------------------ refuse stack
[ -f $R/r291_probe.py ] || { echo "R291_NO_PROBE (run r291_ship.sh)"; exit 1; }
[ -f $R/serve_arc_b70.sh ] || { echo "R291_NO_SERVE_SCRIPT"; exit 1; }
GOTSS=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d" " -f1)
[ "$GOTSS" = "e4e7fd4a80f8046798d6170e276f5dc8" ] \
  || { echo "R291_SERVE_SCRIPT_STALE ($GOTSS)"; exit 1; }
if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
  echo "R291_BUSY (arc leg in flight)"; exit 2
fi
docker image inspect "$IMG" >/dev/null 2>&1 \
  || { echo "R291_NO_IMAGE $IMG"; exit 1; }
mkdir -p "$P/logs"
echo "R291_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG bank=$P"
md5sum $R/serve_arc_b70.sh $R/r291_probe.py > "$P/shipped.md5" 2>/dev/null

QKV0="ARC_MODEL=/models/qwen3.8-27b-fp8 ARC_SERVED=qwen3.8-27b-fp8 ARC_GRAPH=1 ARC_LMC=0 ARC_FP8=1"

w14_restore() {
  docker rm -f $CNAME >/dev/null 2>&1
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
    echo "W14_RESTORE_SKIPPED (arc leg in flight)"
    return 0
  fi
  mkdir -p $R/logs
  bash $R/r262_w14_restore.sh > $R/logs/w14_restore_r291.log 2>&1
  local rc=$?
  grep -hE "^W14_(STALE_BATON_DIRS_REMOVED|SERVE_LAUNCHED|HEALTH_OK|GEN_OK|GEN_FAIL|RESTORE_FAIL|FINAL|ALREADY_HEALTHY)" \
    $R/logs/w14_restore_r291.log || true
  echo "W14_RESTORE rc=$rc $(date -u +%Y-%m-%dT%H:%M:%SZ) log=$R/logs/w14_restore_r291.log"
}
trap w14_restore EXIT

verify_removed() {
  local i=0
  while [ $i -lt 15 ]; do
    [ -z "$(docker ps -a --filter name=^/"$CNAME"$ -q)" ] && return 0
    sleep 2; i=$((i + 1))
  done
  echo "R291_STALE_CONTAINER $CNAME"; return 1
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
  echo "R291_W14_NOT_HEALTHY at entry -- waiting for its boot to settle"
  i=0
  while [ $i -lt 100 ]; do
    curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1 && break
    i=$((i + 1)); sleep 10
  done
  if ! curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "R291_W14_STILL_DOWN -- running the clean restore first"
    bash $R/r262_w14_restore.sh > $R/logs/w14_restore_r291_entry.log 2>&1 || true
  fi
fi
docker stop radiance-test >/dev/null 2>&1
sleep 5

F_OK=0; F_N=0; CENSUS_N=0; FAILED=""

# probe_face ctx n tag -> ok|miss (wait cap: the r240b law)
probe_face() {
  local CTX=$1 NC=$2 TAG=$3 FNAME="r291_probe_$3.json"
  F_N=$((F_N + 1))
  if [ -f "$CD/$FNAME" ]; then
    echo "PROBE_SKIP_$TAG (banked)"
    F_OK=$((F_OK + 1))
    return 0
  fi
  docker exec $CNAME rm -f /root/$FNAME
  docker exec -d $CNAME /opt/venv/bin/python /root/r291_probe.py \
    "$CTX" "$MT" "$NC" "$TAG" "$SERVED"
  local cap=$(( 300 + CTX / 8192 * 90 + 120 ))
  local i=0 got=""
  while [ $i -lt $((cap / 4)) ]; do
    docker exec $CNAME test -s /root/$FNAME && { got=1; break; }
    docker inspect $CNAME >/dev/null 2>&1 || break
    sleep 4; i=$((i+1))
  done
  if [ "$got" = 1 ]; then
    docker cp $CNAME:/root/$FNAME "$CD/" >/dev/null 2>&1 \
      && { F_OK=$((F_OK + 1)); echo "PROBE_OK_$TAG"; } || echo "PROBE_CP_FAIL_$TAG"
  else
    echo "PROBE_TIMEOUT_$TAG (cap=${cap}s)"
  fi
}

# $1=cell $2..=env
probe_cell() {
  CELLN=$1; shift
  CD=$P/$CELLN
  if [ -f "$CD/outcome.txt" ]; then
    echo "=== [r291:$CELLN] CELL_SKIP (outcome banked) ==="
    return 0
  fi
  mkdir -p "$CD"
  echo "cell=$CELLN image=$IMG" > "$CD/leg_env.txt"
  echo "env=[$*]" >> "$CD/leg_env.txt"
  echo "=== [r291:$CELLN] boot $(date +%H:%M:%S) env=[$*] ==="
  nohup env ARC_IMAGE="$IMG" ARC_NAME=$CNAME "$@" \
    bash $R/serve_arc_b70.sh > "$CD/boot.txt" 2>&1 &
  if ! boot_wait "$CELLN"; then
    echo "[r291:$CELLN] BOOT_FAIL -- banking log, matrix continues"
    docker cp $CNAME:/root/serve_full.log "$CD/serve.log" >/dev/null 2>&1 || true
    grep -m1 "^ARC_SERVE" "$CD/boot.txt" > "$CD/posture.txt" 2>/dev/null || true
    echo "BOOT_FAIL" > "$CD/outcome.txt"
    docker rm -f $CNAME >/dev/null 2>&1; verify_removed || true
    FAILED="$FAILED $CELLN"
    sleep 3; SERVED=""
    return 0
  fi
  SERVED=qwen3.8-27b-fp8
  # identity gate (W14-owns-port-8000 law)
  curl -s -m 8 http://127.0.0.1:8000/v1/models > "$CD/models.json" 2>/dev/null || true
  if ! grep -q "\"$SERVED\"" "$CD/models.json" 2>/dev/null; then
    echo "[r291:$CELLN] IDENTITY_MISMATCH (expected $SERVED)"
    docker cp $CNAME:/root/serve_full.log "$CD/serve.log" >/dev/null 2>&1 || true
    grep -m1 "^ARC_SERVE" "$CD/boot.txt" > "$CD/posture.txt" 2>/dev/null || true
    echo "IDENTITY_FAIL" > "$CD/outcome.txt"
    docker rm -f $CNAME >/dev/null 2>&1; verify_removed || true
    FAILED="$FAILED $CELLN"
    sleep 3; SERVED=""
    return 0
  fi
  grep -m1 "^ARC_SERVE" "$CD/boot.txt" > "$CD/posture.txt" || true
  grep -m1 "^ARC_SERVE_SKIN" "$CD/boot.txt" >> "$CD/posture.txt" 2>/dev/null || true
  # skin law, family-bytes form
  if ! grep -q "^ARC_SERVE_SKIN family=qwen" "$CD/posture.txt" 2>/dev/null; then
    echo "[r291:$CELLN] SKIN_FAIL (expected family=qwen)"
    echo "SKIN_FAIL" > "$CD/outcome.txt"
    docker cp $CNAME:/root/serve_full.log "$CD/serve.log" >/dev/null 2>&1 || true
    docker rm -f $CNAME >/dev/null 2>&1; verify_removed || true
    FAILED="$FAILED $CELLN"
    sleep 3; SERVED=""
    return 0
  fi
  # env census (every boot): MASTER pid first (r286/r287 disposition)
  local ECPID CSRC
  ECPID=$(docker exec $CNAME pgrep -x vllm 2>/dev/null | head -1)
  CSRC=master-proctitle
  [ -z "$ECPID" ] && { ECPID=$(docker exec $CNAME pgrep -f "vllm serve" 2>/dev/null | head -1); CSRC=master-cmdline; }
  [ -z "$ECPID" ] && { ECPID=$(docker exec $CNAME pgrep -f EngineCore 2>/dev/null | head -1); CSRC=enginecore-scrubbed; }
  if [ -n "$ECPID" ]; then
    docker exec $CNAME cat /proc/$ECPID/environ 2>/dev/null \
      | tr '\0' '\n' | grep -E '^(ARC_|VLLM_|LMCACHE_|CCL_|ZE_)' | sort > "$CD/engine_environ.txt"
    echo "# census_src=$CSRC pid=$ECPID" >> "$CD/engine_environ.txt"
    CENSUS_N=$((CENSUS_N + 1))
    echo "[r291:$CELLN] census pid=$ECPID src=$CSRC vars=$(grep -cE '^(ARC_|VLLM_|LMCACHE_|CCL_|ZE_)' "$CD/engine_environ.txt" || true)"
  else
    echo "[r291:$CELLN] census MISSING"
    : > "$CD/engine_environ.txt"
  fi
  local POOL LMC_LINES
  POOL=$(docker exec $CNAME grep -o "KV cache size: [0-9,]* tokens" /root/serve_full.log 2>/dev/null | head -1)
  POOL=${POOL#KV cache size: }; POOL=${POOL% tokens}; POOL=${POOL//,/}
  echo "kv_pool_tokens=${POOL:-0}" >> "$CD/posture.txt"
  LMC_LINES=$(gcount "LMCache")
  echo "lmc_lines=$LMC_LINES" >> "$CD/posture.txt"
  cat "$CD/posture.txt"
  sleep 5
  # warmup (pre-faces; every probe DELTAS its own counters)
  curl -s -m 120 http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED\",\"prompt\":\"warmup\",\"max_tokens\":16,\"temperature\":0}" > /dev/null
  sleep 3
  docker cp $R/r291_probe.py $CNAME:/root/r291_probe.py
  # the face set: 8K steady control + the hinted 32K rung, n1 + n8
  local f fx fn
  for f in $FACES; do
    fx=${f%%:*}; fn=${f#*:}
    probe_face "$fx" "$fn" "${CELLN}_c${fx}_n${fn}"
  done
  docker cp $CNAME:/root/serve_full.log "$CD/serve.log" >/dev/null 2>&1 || true
  docker exec $CNAME bash -c "pkill -f 'vllm serve'" >/dev/null 2>&1
  sleep 8
  docker rm -f $CNAME >/dev/null 2>&1
  verify_removed || true
  echo "PROBE_OK" > "$CD/outcome.txt"
  sleep 3
  echo "=== [r291:$CELLN] done $(date +%H:%M:%S) ==="
  SERVED=""
}

# ---------------- the 3-cell factorial plan ---------------------------
probe_cell kvm4 $QKV0 ARC_SPEC=3 ARC_KVDTYPE=mxfp4  ARC_MXKV_NATIVE=1
probe_cell kvm8 $QKV0 ARC_SPEC=3 ARC_KVDTYPE=mxfp8  ARC_MXKV_NATIVE=1
probe_cell kvmk $QKV0 ARC_SPEC=3 ARC_KVDTYPE=mxk8v4 ARC_MXKV_NATIVE=1

cd "$P"
find . -name "r291_probe_*.json" -exec sha256sum {} \; > SHA256SUMS 2>/dev/null
find . -name "serve.log" -exec sha256sum {} \; >> SHA256SUMS 2>/dev/null
echo "BOOT_FAILS:${FAILED:-none}"
echo "R291_DONE cells=3 faces_ok=$F_OK/$F_N census=$CENSUS_N/3 $(date -u +%Y-%m-%dT%H:%M:%SZ) -- pull + verdict next"
