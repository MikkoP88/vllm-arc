#!/bin/bash
# r288_conc_battery.sh -- THE CONC-COMPLETION BATTERY, GEMMA HALF (the
# reports-completion law's conc rung; owner directive 2026-11-29). The
# r287 battery re-measured every SOLO ladder gold+warm on cert31; the
# docs' conc sections (@ c8 columns, conc grids, annex n-grids) still
# ride cert28-era banks. This battery re-measures the GEMMA conc
# surface on vllm-arc:v0.30.0-b70-cert31 -- including the two gaps the
# owner named: (1) the gemma weights conc lanes have NO 64K rung
# (gf8/gm8 stop at 32K, maxlen 40960; the annex cells carry 64K/128K
# grids per the r240c precedent); (2) the gemma MX-KV conc grids are
# cert28 refusal records -- the lanes SERVE since cert31 (r278
# windowed-Triton reroute, PR #217), so their grids re-measure as real
# performance for the first time.
#
# Scope law: CONC faces are COLD by protocol (unique seeded prompts,
# barrier-started, no prefix-cache hits -- the docs' conc sections are
# the saturated-burst test; warm twins are the SOLO ladders' half of
# the completion law, banked in r287). n-grids: the family sweep
# {1,2,3,4,8}+pool-maxf (r240b law) for the weights lanes; the kvface
# n {1,2,4,8}+t1.0 convention for the MX cells (r241/r240c law).
# Infeasible (ctx,n) points bank as KV_CAP rows -- the grid ends where
# capacity ends, never unmeasured coverage.
#
# 9 cells (one boot each; vmatrix law -- a boot failure banks as a
# valid outcome, never aborts):
#   gemma weights main (maxlen 40960): gf8 gm8 gm4 -- 1K/8K/32K grids
#   gemma weights annex: gf8x64 gm8x64 (maxlen 65536, the 64K rung
#     the report names MISSING) + gm4x (maxlen 131072, 64K+128K rungs
#     the r240c precedent; fp8/mxfp8-KV gemma cannot hold 128K -- the
#     r239 capacity law, cited not re-booted)
#   gemma MX-KV (SERVE since cert31): gkv_m4 gkv_mk (maxlen 131072,
#     the full 1K-128K ladders) + gkv_m8 (maxlen 65536, 1K-64K -- the
#     128K rung stays the banked maxlen refusal)
#
# Skin law on EVERY boot (gemma: ARC_TEMPLATE + empty parsers + the
# serve-log ARC_SERVE_SKIN assertion). Per-slot crc32-seeded unique
# prompts (face-tag law, applied per REQUEST inside p139_conc.py v2).
# Env census on every boot (engine_environ.txt from the MASTER pid --
# the r286/r287 disposition: EngineCore /proc environ is spawn-scrubbed
# to the 2 image-level vars; master-pid is the only truthful census).
#
# Refuses: live arc container, stale serve script (md5 e4e7fd4a),
# missing probe, missing image. W14 entry quiesce (never stop a
# restore boot inside its first ~3 min -- stale-baton law) + EXIT-trap
# restore via the CLEAN recipe (r262_w14_restore.sh).
#
# Ship first (SEPARATE ssh calls, md5-verified): tools/ar/r288_ship.sh
# Launch (SEPARATE ssh call, pre-mkdir'd log dir):
#   ssh rig: mkdir -p /root/build/p647/r288_conc/logs && \
#     nohup setsid bash /root/build/p288/r288_conc_battery.sh \
#       > /root/build/p647/r288_conc/logs/launch.log 2>&1 &
set -uo pipefail
R=/root/build
P=$R/p647/r288_conc
IMG=${IMG:-vllm-arc:v0.30.0-b70-cert31}
CNAME=arc-r288
MT=600

# ------------------------------------------------------------ refuse stack
[ -f $R/p139_conc.py ] || { echo "R288_NO_PROBE (run r288_ship.sh)"; exit 1; }
[ -f $R/serve_arc_b70.sh ] || { echo "R288_NO_SERVE_SCRIPT"; exit 1; }
GOTSS=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d" " -f1)
[ "$GOTSS" = "e4e7fd4a80f8046798d6170e276f5dc8" ] \
  || { echo "R288_SERVE_SCRIPT_STALE ($GOTSS)"; exit 1; }
if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
  echo "R288_BUSY (arc leg in flight)"; exit 2
fi
docker image inspect "$IMG" >/dev/null 2>&1 \
  || { echo "R288_NO_IMAGE $IMG"; exit 1; }
mkdir -p "$P/logs"
echo "R288_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG bank=$P"
md5sum $R/serve_arc_b70.sh $R/p139_conc.py > "$P/shipped.md5" 2>/dev/null

# gemma family env: the r287 skin-law form (template + empty parsers;
# ARC_RPC_TIMEOUT, not the ARC_RPC no-op name)
GEM40="ARC_MODEL=/models/gemma4-31b ARC_SERVED=gemma4-31b ARC_GMU=0.8 ARC_GRAPH=1 ARC_SPEC=0 ARC_LMC=0 ARC_RPC_TIMEOUT=1200 ARC_MAXLEN=40960 ARC_FP8=0 ARC_TEMPLATE=/root/build/chat_template_gemma4.jinja ARC_RPARSER= ARC_TPARSER="
GEM64="ARC_MODEL=/models/gemma4-31b ARC_SERVED=gemma4-31b ARC_GMU=0.8 ARC_GRAPH=1 ARC_SPEC=0 ARC_LMC=0 ARC_RPC_TIMEOUT=1200 ARC_MAXLEN=65536 ARC_FP8=0 ARC_TEMPLATE=/root/build/chat_template_gemma4.jinja ARC_RPARSER= ARC_TPARSER="
GEM128="ARC_MODEL=/models/gemma4-31b ARC_SERVED=gemma4-31b ARC_GMU=0.8 ARC_GRAPH=1 ARC_SPEC=0 ARC_LMC=0 ARC_RPC_TIMEOUT=1200 ARC_MAXLEN=131072 ARC_FP8=0 ARC_TEMPLATE=/root/build/chat_template_gemma4.jinja ARC_RPARSER= ARC_TPARSER="

w14_restore() {
  docker rm -f $CNAME >/dev/null 2>&1
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
    echo "W14_RESTORE_SKIPPED (arc leg in flight)"
    return 0
  fi
  mkdir -p $R/logs
  bash $R/r262_w14_restore.sh > $R/logs/w14_restore_r288.log 2>&1
  local rc=$?
  grep -hE "^W14_(STALE_BATON_DIRS_REMOVED|SERVE_LAUNCHED|HEALTH_OK|GEN_OK|GEN_FAIL|RESTORE_FAIL|FINAL|ALREADY_HEALTHY)" \
    $R/logs/w14_restore_r288.log || true
  echo "W14_RESTORE rc=$rc $(date -u +%Y-%m-%dT%H:%M:%SZ) log=$R/logs/w14_restore_r288.log"
}
trap w14_restore EXIT

verify_removed() {
  local i=0
  while [ $i -lt 15 ]; do
    [ -z "$(docker ps -a --filter name=^/"$CNAME"$ -q)" ] && return 0
    sleep 2; i=$((i + 1))
  done
  echo "R288_STALE_CONTAINER $CNAME"; return 1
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
  echo "R288_W14_NOT_HEALTHY at entry -- waiting for its boot to settle"
  i=0
  while [ $i -lt 100 ]; do
    curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1 && break
    i=$((i + 1)); sleep 10
  done
  if ! curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "R288_W14_STILL_DOWN -- running the clean restore first"
    bash $R/r262_w14_restore.sh > $R/logs/w14_restore_r288_entry.log 2>&1 || true
  fi
fi
docker stop radiance-test >/dev/null 2>&1
sleep 5

G_OK=0; G_N=0; CENSUS_N=0; FAILED=""

# group ctx conc tag [temp] -- one concurrency face; KV_CAP banks the
# pool's honest clamp; resume law skips a banked JSON; timeout caps
# (r240b law: 300 + 90/8K-of-ctx + 120 s) bank CONC_TIMEOUT and move on.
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

# n-ladder for a weights-lane rung: {1,2,3,4,8} + pool-maxf, deduped
# (r240b family law byte-exact), then the t1.0 solo pair-face.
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

# $1=cell $2=served $3=spec (weights|kvface) $4=faces-or-rungs $5..=env
run_cell() {
  CELLN=$1; SERVED=$2; local SPEC=$3; shift 3
  local FAM=${SPEC%%:*} KVFACES=${SPEC#*:}
  CD=$P/$CELLN
  if [ -f "$CD/outcome.txt" ]; then
    echo "=== [r288:$CELLN] CELL_SKIP (outcome banked) ==="
    return 0
  fi
  mkdir -p "$CD"
  echo "cell=$CELLN image=$IMG spec=$SPEC" > "$CD/leg_env.txt"
  echo "env=[$*]" >> "$CD/leg_env.txt"
  echo "=== [r288:$CELLN] boot $(date +%H:%M:%S) env=[$*] ==="
  nohup env ARC_IMAGE="$IMG" ARC_NAME=$CNAME "$@" \
    bash $R/serve_arc_b70.sh > "$CD/boot.txt" 2>&1 &
  if ! boot_wait "$CELLN"; then
    echo "[r288:$CELLN] BOOT_FAIL -- banking log, matrix continues"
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
    echo "[r288:$CELLN] IDENTITY_MISMATCH (expected $SERVED)"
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
  # skin law: every gemma boot must carry the SKIN assertion line
  if ! grep -q "^ARC_SERVE_SKIN" "$CD/posture.txt" 2>/dev/null; then
    echo "[r288:$CELLN] SKIN_FAIL (no ARC_SERVE_SKIN line)"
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
    echo "[r288:$CELLN] census pid=$ECPID src=$CSRC vars=$(grep -cE '^(ARC_|VLLM_|LMCACHE_|CCL_|ZE_)' "$CD/engine_environ.txt" || true)"
  else
    echo "[r288:$CELLN] census MISSING"
    : > "$CD/engine_environ.txt"
  fi
  POOL=$(kv_pool)
  echo "kv_pool_tokens=$POOL" >> "$CD/posture.txt"
  [ "$POOL" = "0" ] && echo "POOL_PARSE_FAIL -- sweep runs ungated" >> "$CD/posture.txt"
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
    # weights-lane family sweep: every rung the boot's maxlen permits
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
  echo "=== [r288:$CELLN] done $(date +%H:%M:%S) outcome=$(cat "$CD/outcome.txt") ==="
  SERVED=""
}

# ---------------- the 9-cell gemma conc plan -------------------------
# weights main (the r240b grids re-measured on cert31)
run_cell gf8    gemma4-31b "weights:1024 8192 32768" $GEM40 ARC_QUANT=fp8
run_cell gm8    gemma4-31b "weights:1024 8192 32768" $GEM40 ARC_QUANT=mxfp8
run_cell gm4    gemma4-31b "weights:1024 8192 32768" $GEM40 ARC_QUANT=mxfp4 ARC_MXFP4_MODE=w4a16
# weights annex: the owner-named MISSING 64K rung + the gm4x 64K/128K
# grid (r240c precedent; fp8/mxfp8-KV gemma cannot hold 128K -- r239
# capacity law, cited not re-booted)
run_cell gf8x64 gemma4-31b "kvface:65536:1:0.0 65536:2:0.0 65536:4:0.0 65536:8:0.0 65536:1:1.0" $GEM64 ARC_QUANT=fp8
run_cell gm8x64 gemma4-31b "kvface:65536:1:0.0 65536:2:0.0 65536:4:0.0 65536:8:0.0 65536:1:1.0" $GEM64 ARC_QUANT=mxfp8
run_cell gm4x   gemma4-31b "kvface:65536:1:0.0 65536:2:0.0 65536:4:0.0 65536:8:0.0 65536:1:1.0 131072:1:0.0 131072:2:0.0 131072:4:0.0 131072:8:0.0 131072:1:1.0" $GEM128 ARC_QUANT=mxfp4 ARC_MXFP4_MODE=w4a16
# MX-KV lanes (SERVE since cert31): the first real gemma MX-KV conc
# grids -- gkv_m4/gkv_mk full 1K-128K ladders; gkv_m8 1K-64K (the 128K
# rung stays the banked maxlen refusal, maxlen 65536)
run_cell gkv_m4 gemma4-31b "kvface:1024:1:0.0 1024:2:0.0 1024:4:0.0 1024:8:0.0 8192:1:0.0 8192:2:0.0 8192:4:0.0 8192:8:0.0 32768:1:0.0 32768:2:0.0 32768:4:0.0 32768:8:0.0 65536:1:0.0 65536:2:0.0 65536:4:0.0 65536:8:0.0 131072:1:0.0 131072:2:0.0 131072:4:0.0 131072:8:0.0 1024:1:1.0 8192:1:1.0 32768:1:1.0 65536:1:1.0 131072:1:1.0" $GEM128 ARC_QUANT=fp8 ARC_KVDTYPE=mxfp4 ARC_MXKV_NATIVE=1
run_cell gkv_mk gemma4-31b "kvface:1024:1:0.0 1024:2:0.0 1024:4:0.0 1024:8:0.0 8192:1:0.0 8192:2:0.0 8192:4:0.0 8192:8:0.0 32768:1:0.0 32768:2:0.0 32768:4:0.0 32768:8:0.0 65536:1:0.0 65536:2:0.0 65536:4:0.0 65536:8:0.0 131072:1:0.0 131072:2:0.0 131072:4:0.0 131072:8:0.0 1024:1:1.0 8192:1:1.0 32768:1:1.0 65536:1:1.0 131072:1:1.0" $GEM128 ARC_QUANT=fp8 ARC_KVDTYPE=mxk8v4 ARC_MXKV_NATIVE=1
run_cell gkv_m8 gemma4-31b "kvface:1024:1:0.0 1024:2:0.0 1024:4:0.0 1024:8:0.0 8192:1:0.0 8192:2:0.0 8192:4:0.0 8192:8:0.0 32768:1:0.0 32768:2:0.0 32768:4:0.0 32768:8:0.0 65536:1:0.0 65536:2:0.0 65536:4:0.0 65536:8:0.0 1024:1:1.0 8192:1:1.0 32768:1:1.0 65536:1:1.0" $GEM64 ARC_QUANT=fp8 ARC_KVDTYPE=mxfp8 ARC_MXKV_NATIVE=1

cd "$P"
find . -name "p139_conc_*.json" -exec sha256sum {} \; > SHA256SUMS 2>/dev/null
find . -name "serve.log" -exec sha256sum {} \; >> SHA256SUMS 2>/dev/null
echo "BOOT_FAILS:${FAILED:-none}"
echo "R288_DONE cells=9 groups_ok=$G_OK/$G_N census=$CENSUS_N/9 $(date -u +%Y-%m-%dT%H:%M:%SZ) -- pull + regen next"
