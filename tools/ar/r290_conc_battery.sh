#!/bin/bash
# r290_conc_battery.sh -- THE CONC-COMPLETION BATTERY, QWEN HALF (the
# reports-completion law's conc rung; owner directive 2026-11-29). The
# r288 battery re-measured the GEMMA half on cert31 (PR #232); this
# battery re-measures the QWEN conc surface on vllm-arc:v0.30.0-b70-
# cert31 -- the 13 cells whose conc grids the docs still ride
# cert28-era banks (r240b for the 6 config + 4 turbo lanes, r241 for
# the 3 MX KV lanes at the certified LMC-free posture) and every such
# section's era note names as the re-measurement rung. 13 cells, one
# boot each; vmatrix law (a boot failure banks as a valid outcome).
#
# NUMBERING NOTE (the r289 bank's law): PR #232's prose called this
# battery "r289" before the phase-4 analysis leg took that number --
# this battery is r290. The docs regen that consumes both halves runs
# at THIS battery's close (one regen, both conc banks, per the
# reports-completion law: the conc surface is complete only when both
# halves land).
#
# Scope law (byte-exact from r288): conc faces are COLD by protocol
# (unique crc32-seeded prompts per slot, barrier-started, no prefix
# hits -- the saturated-burst test; warm twins are the solo ladders'
# half, banked in r287). n-grids: the family sweep {1,2,3,4,8}+
# pool-maxf (r240b law) for the 6 config + 4 turbo lanes; the kvface
# n {1,2,4,8} + t1.0-solo convention (r241 byte-exact) for the MX KV
# lanes. Infeasible (ctx,n) points bank as KV_CAP rows -- the grid
# ends where capacity ends, never unmeasured coverage.
#
# Skin law, family-bytes form: every boot must assert its
# ARC_SERVE_SKIN family=qwen line (the r287 disposition: qwen boots
# print family=qwen with the default template; a missing or wrong-
# family line is a SKIN_FAIL -- stronger than r288's presence check,
# which the banked posture.txt still audits).
#
# Env census on every boot (MASTER pid; the r286/r287 disposition).
# The kvm cells run the r241 CERTIFIED LMC-FREE posture (ARC_LMC=0
# explicit -- r240b's ARC_LMC=1 over MX was the posture confound)
# and bank the LMC-line count in posture.txt (the clean-cell
# signature: zero LMCache lines).
#
# Refuses: live arc container, stale serve script (md5 e4e7fd4a),
# missing probe, missing image. W14 entry quiesce (never stop a
# restore boot inside its first ~3 min -- stale-baton law) + EXIT-trap
# restore via the CLEAN recipe (r262_w14_restore.sh).
#
# Ship first (SEPARATE ssh calls, md5-verified): tools/ar/r290_ship.sh
# Launch (SEPARATE ssh call, pre-mkdir'd log dir):
#   ssh rig: mkdir -p /root/build/p647/r290_conc/logs && \
#     nohup setsid bash /root/build/p290/r290_conc_battery.sh \
#       > /root/build/p647/r290_conc/logs/launch.log 2>&1 &
set -uo pipefail
R=/root/build
P=$R/p647/r290_conc
IMG=${IMG:-vllm-arc:v0.30.0-b70-cert31}
CNAME=arc-r290
MT=600

# ------------------------------------------------------------ refuse stack
[ -f $R/p139_conc.py ] || { echo "R290_NO_PROBE (run r290_ship.sh)"; exit 1; }
[ -f $R/serve_arc_b70.sh ] || { echo "R290_NO_SERVE_SCRIPT"; exit 1; }
GOTSS=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d" " -f1)
[ "$GOTSS" = "e4e7fd4a80f8046798d6170e276f5dc8" ] \
  || { echo "R290_SERVE_SCRIPT_STALE ($GOTSS)"; exit 1; }
if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
  echo "R290_BUSY (arc leg in flight)"; exit 2
fi
docker image inspect "$IMG" >/dev/null 2>&1 \
  || { echo "R290_NO_IMAGE $IMG"; exit 1; }
mkdir -p "$P/logs"
echo "R290_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG bank=$P"
md5sum $R/serve_arc_b70.sh $R/p139_conc.py > "$P/shipped.md5" 2>/dev/null

QCFG='{"ignore":["*visual*","*linear_attn*","mtp.fc"]}'
QF8="ARC_MODEL=/models/qwen3.8-27b-fp8 ARC_SERVED=qwen3.8-27b-fp8 ARC_GRAPH=1 ARC_LMC=1 ARC_FP8=1"
QMX="ARC_MODEL=/models/qwen3.8-27b ARC_SERVED=qwen3.8-27b ARC_QUANTCFG=$QCFG ARC_GMU=0.85 ARC_GRAPH=1 ARC_LMC=1 ARC_FP8=0"
QKV0="ARC_MODEL=/models/qwen3.8-27b-fp8 ARC_SERVED=qwen3.8-27b-fp8 ARC_GRAPH=1 ARC_LMC=0 ARC_FP8=1"

w14_restore() {
  docker rm -f $CNAME >/dev/null 2>&1
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
    echo "W14_RESTORE_SKIPPED (arc leg in flight)"
    return 0
  fi
  mkdir -p $R/logs
  bash $R/r262_w14_restore.sh > $R/logs/w14_restore_r290.log 2>&1
  local rc=$?
  grep -hE "^W14_(STALE_BATON_DIRS_REMOVED|SERVE_LAUNCHED|HEALTH_OK|GEN_OK|GEN_FAIL|RESTORE_FAIL|FINAL|ALREADY_HEALTHY)" \
    $R/logs/w14_restore_r290.log || true
  echo "W14_RESTORE rc=$rc $(date -u +%Y-%m-%dT%H:%M:%SZ) log=$R/logs/w14_restore_r290.log"
}
trap w14_restore EXIT

verify_removed() {
  local i=0
  while [ $i -lt 15 ]; do
    [ -z "$(docker ps -a --filter name=^/"$CNAME"$ -q)" ] && return 0
    sleep 2; i=$((i + 1))
  done
  echo "R290_STALE_CONTAINER $CNAME"; return 1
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

kv_pool() {  # the engine's own "XPU KV cache size: N tokens" echo (1/boot)
  local v
  v=$(docker exec $CNAME grep -o "KV cache size: [0-9,]* tokens" /root/serve_full.log 2>/dev/null | head -1)
  v=${v#KV cache size: }; v=${v% tokens}; v=${v//,/}
  echo "${v:-0}"
}

# never stop W14 inside a restore boot's first minutes (stale-baton law)
if ! curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1; then
  echo "R290_W14_NOT_HEALTHY at entry -- waiting for its boot to settle"
  i=0
  while [ $i -lt 100 ]; do
    curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1 && break
    i=$((i + 1)); sleep 10
  done
  if ! curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "R290_W14_STILL_DOWN -- running the clean restore first"
    bash $R/r262_w14_restore.sh > $R/logs/w14_restore_r290_entry.log 2>&1 || true
  fi
fi
docker stop radiance-test >/dev/null 2>&1
sleep 5

G_OK=0; G_N=0; CENSUS_N=0; FAILED=""

# group ctx conc tag [temp] -- one conc face; KV_CAP banks the pool's
# honest clamp; resume law skips a banked JSON; timeout caps (r240b
# law: 300 + 90/8K-of-ctx + 120 s) bank CONC_TIMEOUT and move on.
group() {
  local CTX=$1 NC=$2 TAG=$3 TP=${4:-0.0}
  G_N=$((G_N + 1))
  if [ -n "$CELL_DEAD" ]; then
    echo "KV_SKIP_ENGINE_DEAD $CELLN $TAG" | tee -a "$CD/conc.log"
    return 0
  fi
  if [ -f "$CD/p139_conc_$TAG.json" ]; then
    echo "CONC_SKIP_$TAG (banked)" | tee -a "$CD/conc.log"
    G_OK=$((G_OK + 1))
    return 0
  fi
  local need=$(( NC * (CTX + MT + 64) ))
  if [ "$POOL" -gt 0 ] && [ "$need" -gt "$POOL" ]; then
    echo "KV_CAP $CELLN c$CTX n$NC POOL=$POOL NEED=$need" | tee -a "$CD/conc.log"
    return 0
  fi
  docker exec $CNAME rm -f /root/p139_conc_$TAG.json
  docker exec -d $CNAME /opt/venv/bin/python /root/p139_conc.py \
    "$CTX" "$MT" "$NC" "$TAG" "$SERVED" "$TP"
  local cap=$(( 300 + CTX / 8192 * 90 + 120 ))
  local i=0
  while [ $i -lt $((cap / 4)) ]; do
    docker exec $CNAME test -f /root/p139_conc_$TAG.json && break
    docker inspect $CNAME >/dev/null 2>&1 || { CELL_DEAD=1; break; }
    sleep 4; i=$((i+1))
  done
  if ! docker exec $CNAME test -f /root/p139_conc_$TAG.json 2>/dev/null; then
    echo "CONC_TIMEOUT_$TAG (cap=${cap}s dead=$CELL_DEAD)" | tee -a "$CD/conc.log"
    [ -n "$CELL_DEAD" ] && docker exec $CNAME tail -5 /root/serve_full.log 2>/dev/null | tee -a "$CD/conc.log"
    return 0
  fi
  docker cp $CNAME:/root/p139_conc_$TAG.json "$CD/" >/dev/null 2>&1 \
    && { G_OK=$((G_OK + 1)); echo "CONC_OK_$TAG" | tee -a "$CD/conc.log"; } \
    || echo "CONC_CP_FAIL_$TAG" | tee -a "$CD/conc.log"
}

# n-ladder for a family rung: {1,2,3,4,8} + pool-maxf, deduped (r240b
# family law byte-exact), then the t1.0 solo pair-face.
sweep_ctx() {
  local CTX=$1 ran="" c maxf=0
  for c in 1 2 3 4 5 6 7 8; do
    [ $(( c * (CTX + MT + 64) )) -le "$POOL" ] && maxf=$c
  done
  for c in 1 2 3 4 8 $maxf; do
    case " $ran " in *" $c "*) continue ;; esac
    ran="$ran $c"
    group "$CTX" "$c" "${CELLN}_c${CTX}_n${c}"
  done
  group "$CTX" 1 "${CELLN}_c${CTX}_n1_t1.0" 1.0
}

# $1=cell $2=served $3=spec (family|kvface) $4=faces-or-rungs
# $5=skin(q|g) $6..=env
run_cell() {
  CELLN=$1; SERVED=$2; local SPEC=$3; shift 3
  local SKIN=$1; shift
  local FAM=${SPEC%%:*} KVFACES=${SPEC#*:}
  CD=$P/$CELLN
  if [ -f "$CD/outcome.txt" ]; then
    echo "=== [r290:$CELLN] CELL_SKIP (outcome banked) ==="
    return 0
  fi
  mkdir -p "$CD"
  echo "cell=$CELLN image=$IMG spec=$SPEC skin=$SKIN" > "$CD/leg_env.txt"
  echo "env=[$*]" >> "$CD/leg_env.txt"
  echo "=== [r290:$CELLN] boot $(date +%H:%M:%S) env=[$*] ==="
  nohup env ARC_IMAGE="$IMG" ARC_NAME=$CNAME "$@" \
    bash $R/serve_arc_b70.sh > "$CD/boot.txt" 2>&1 &
  if ! boot_wait "$CELLN"; then
    echo "[r290:$CELLN] BOOT_FAIL -- banking log, matrix continues"
    docker cp $CNAME:/root/serve_full.log "$CD/serve.log" >/dev/null 2>&1 || true
    grep -m1 "^ARC_SERVE" "$CD/boot.txt" > "$CD/posture.txt" 2>/dev/null || true
    echo "BOOT_FAIL" > "$CD/outcome.txt"
    docker rm -f $CNAME >/dev/null 2>&1; verify_removed || true
    FAILED="$FAILED $CELLN"
    sleep 3; SERVED=""
    return 0
  fi
  # identity gate (W14-owns-port-8000 law)
  curl -s -m 8 http://127.0.0.1:8000/v1/models > "$CD/models.json" 2>/dev/null || true
  if ! grep -q "\"$SERVED\"" "$CD/models.json" 2>/dev/null; then
    echo "[r290:$CELLN] IDENTITY_MISMATCH (expected $SERVED)"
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
  # skin law, family-bytes form: the SKIN line must name the cell's family
  if ! grep -q "^ARC_SERVE_SKIN family=$SKIN" "$CD/posture.txt" 2>/dev/null; then
    echo "[r290:$CELLN] SKIN_FAIL (expected family=$SKIN)"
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
    echo "[r290:$CELLN] census pid=$ECPID src=$CSRC vars=$(grep -cE '^(ARC_|VLLM_|LMCACHE_|CCL_|ZE_)' "$CD/engine_environ.txt" || true)"
  else
    echo "[r290:$CELLN] census MISSING"
    : > "$CD/engine_environ.txt"
  fi
  POOL=$(kv_pool)
  echo "kv_pool_tokens=$POOL" >> "$CD/posture.txt"
  [ "$POOL" = "0" ] && echo "POOL_PARSE_FAIL -- sweep runs ungated" >> "$CD/posture.txt"
  # the MX cells' clean-cell signature (r241 law): zero LMCache lines
  local LMC_LINES
  LMC_LINES=$(gcount "LMCache")
  echo "lmc_lines=$LMC_LINES" >> "$CD/posture.txt"
  cat "$CD/posture.txt"
  sleep 5
  # warmup (one small completion; the census/probe stay pre-load)
  curl -s -m 120 http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED\",\"prompt\":\"warmup\",\"max_tokens\":16,\"temperature\":0}" > /dev/null
  sleep 3
  docker cp $R/p139_conc.py $CNAME:/root/p139_conc.py
  CELL_DEAD=""

  if [ "$FAM" = "kvface" ]; then
    # explicit face list "ctx:conc[:temp] ..." -- tag law: t0.0 faces
    # carry NO _t suffix (p139_report.load_conc reads
    # p139_conc_<cell>_c<ctx>_n<nc>.json at temp 0.0)
    local f fx rest fn ft tsuf
    for f in $KVFACES; do
      # local-multiassign law: one binding per command
      fx=${f%%:*}; rest=${f#*:}; fn=${rest%%:*}; ft=${rest#*:}
      [ "$ft" = "$rest" ] && ft=0.0
      tsuf="_t${ft}"
      [ "$ft" = "0.0" ] && tsuf=""
      group "$fx" "$fn" "${CELLN}_c${fx}_n${fn}${tsuf}" "$ft"
    done
  else
    # family sweep: every rung the boot's maxlen permits
    local CTX
    for CTX in $KVFACES; do
      sweep_ctx "$CTX"
    done
  fi

  docker cp $CNAME:/root/serve_full.log "$CD/serve.log" >/dev/null 2>&1 || true
  docker exec $CNAME bash -c "pkill -f 'vllm serve'" >/dev/null 2>&1
  sleep 8
  docker rm -f $CNAME >/dev/null 2>&1
  verify_removed || true
  if [ -n "$CELL_DEAD" ]; then
    echo "CONC_ENGINE_DEAD" > "$CD/outcome.txt"
    FAILED="$FAILED $CELLN"
  else
    echo "CONC_OK" > "$CD/outcome.txt"
  fi
  sleep 3
  echo "=== [r290:$CELLN] done $(date +%H:%M:%S) outcome=$(cat "$CD/outcome.txt") ==="
  SERVED=""
}

# ---------------- the 13-cell qwen conc plan -------------------------
# the 6 config cells (r240b grid, cert31 era; order = report priority)
run_cell qf3 qwen3.8-27b-fp8 "family:1024 8192 32768 65536 131072" q $QF8 ARC_SPEC=3
run_cell qf0 qwen3.8-27b-fp8 "family:1024 8192 32768 65536 131072" q $QF8 ARC_SPEC=0
run_cell q43 qwen3.8-27b     "family:1024 8192 32768 65536 131072" q $QMX ARC_QUANT=mxfp4 ARC_MXFP4_MODE=w4a16 ARC_SPEC=3
run_cell q40 qwen3.8-27b     "family:1024 8192 32768 65536 131072" q $QMX ARC_QUANT=mxfp4 ARC_MXFP4_MODE=w4a16 ARC_SPEC=0
run_cell q83 qwen3.8-27b     "family:1024 8192 32768 65536 131072" q $QMX ARC_QUANT=mxfp8 ARC_SPEC=3
run_cell q80 qwen3.8-27b     "family:1024 8192 32768 65536 131072" q $QMX ARC_QUANT=mxfp8 ARC_SPEC=0
# the 4 turboquant cells (qwen-fp8 certified posture, KV preset knob)
run_cell tq_k8v4 qwen3.8-27b-fp8 "family:1024 8192 32768 65536 131072" q $QF8 ARC_SPEC=3 ARC_KVDTYPE=turboquant_k8v4
run_cell tq_4bit qwen3.8-27b-fp8 "family:1024 8192 32768 65536 131072" q $QF8 ARC_SPEC=3 ARC_KVDTYPE=turboquant_4bit_nc
run_cell tq_k3v4 qwen3.8-27b-fp8 "family:1024 8192 32768 65536 131072" q $QF8 ARC_SPEC=3 ARC_KVDTYPE=turboquant_k3v4_nc
run_cell tq_3bit qwen3.8-27b-fp8 "family:1024 8192 32768 65536 131072" q $QF8 ARC_SPEC=3 ARC_KVDTYPE=turboquant_3bit_nc
# the 3 MX KV cells (r241 byte-exact grid, CERTIFIED LMC-free posture:
# QKV0 carries ARC_LMC=0 explicit -- r240b's ARC_LMC=1 over MX was the
# posture confound; the clean-cell signature banks in posture.txt)
run_cell kvm4 qwen3.8-27b-fp8 "kvface:1024:1:0.0 1024:2:0.0 1024:4:0.0 1024:8:0.0 8192:1:0.0 8192:2:0.0 8192:4:0.0 8192:8:0.0 32768:1:0.0 32768:2:0.0 32768:4:0.0 32768:8:0.0 65536:1:0.0 65536:2:0.0 65536:4:0.0 65536:8:0.0 131072:1:0.0 131072:2:0.0 131072:4:0.0 131072:8:0.0 1024:1:1.0 8192:1:1.0 32768:1:1.0 65536:1:1.0 131072:1:1.0" q $QKV0 ARC_SPEC=3 ARC_KVDTYPE=mxfp4 ARC_MXKV_NATIVE=1
run_cell kvm8 qwen3.8-27b-fp8 "kvface:1024:1:0.0 1024:2:0.0 1024:4:0.0 1024:8:0.0 8192:1:0.0 8192:2:0.0 8192:4:0.0 8192:8:0.0 32768:1:0.0 32768:2:0.0 32768:4:0.0 32768:8:0.0 65536:1:0.0 65536:2:0.0 65536:4:0.0 65536:8:0.0 131072:1:0.0 131072:2:0.0 131072:4:0.0 131072:8:0.0 1024:1:1.0 8192:1:1.0 32768:1:1.0 65536:1:1.0 131072:1:1.0" q $QKV0 ARC_SPEC=3 ARC_KVDTYPE=mxfp8 ARC_MXKV_NATIVE=1
run_cell kvmk qwen3.8-27b-fp8 "kvface:1024:1:0.0 1024:2:0.0 1024:4:0.0 1024:8:0.0 8192:1:0.0 8192:2:0.0 8192:4:0.0 8192:8:0.0 32768:1:0.0 32768:2:0.0 32768:4:0.0 32768:8:0.0 65536:1:0.0 65536:2:0.0 65536:4:0.0 65536:8:0.0 131072:1:0.0 131072:2:0.0 131072:4:0.0 131072:8:0.0 1024:1:1.0 8192:1:1.0 32768:1:1.0 65536:1:1.0 131072:1:1.0" q $QKV0 ARC_SPEC=3 ARC_KVDTYPE=mxk8v4 ARC_MXKV_NATIVE=1

cd "$P"
find . -name "p139_conc_*.json" -exec sha256sum {} \; > SHA256SUMS 2>/dev/null
find . -name "serve.log" -exec sha256sum {} \; >> SHA256SUMS 2>/dev/null
echo "BOOT_FAILS:${FAILED:-none}"
echo "R290_DONE cells=13 groups_ok=$G_OK/$G_N census=$CENSUS_N/13 $(date -u +%Y-%m-%dT%H:%M:%SZ) -- pull + regen (both conc banks) next"
