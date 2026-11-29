#!/bin/bash
# r287_battery.sh -- THE REPORTS-COMPLETION BATTERY (owner directive
# 2026-11-29): every performance-analyzed test re-measured on the
# LATEST certified image (cert31) at EVERY context step 1K/8K/32K/64K/
# 128K where servable, with GOLD (cold first-touch) + WARM (cache-hit
# twin) faces -- closing the audit's three gaps: (1) the whole
# docs/reports tree carries cert28-era values; (2) the gemma lanes have
# no 64K/128K rungs (maxlen 40960) and the gemma MX-KV lanes have zero
# served values (pre-cert31 they refused at first decode); (3) NO bank
# anywhere carries warm faces.
#
# 18 cells (one boot each; the vmatrix law -- a boot failure banks as
# a valid outcome, never aborts):
#   qwen:  qf3 qf0 q43 q40 q83 q80  full 5-rung ladders cold+warm
#          (k3 lanes + the t0.0..t1.0 gold temp sweep at 8K, r138 tag
#           scheme byte-exact so p138/p139 tooling reads the faces)
#   qwen KV: kvm4 kvm8 kvmk  the r280-law postures (fp8 ckpt, spec3,
#          ARC_KVDTYPE + ARC_MXKV_NATIVE=1, no LMC -- the P-D gate
#          refuses LMC x MX) full ladders cold+warm
#   gemma weights: gf8 gm8 gm4 @maxlen 40960 (1K/8K/32K) cold+warm;
#          gf8x64 gm8x64 @65536 (64K); gm4x @131072 (64K+128K) --
#          the r240c x-cell precedent; gf8/gm8 128K stays the banked
#          refusal (fp8-class KV capacity, cited not re-booted)
#   gemma MX-KV (SERVE since cert31): gkv_m4 gkv_mk @131072 FULL
#          ladders cold+warm (the first real gemma MX-KV performance
#          ladders); gkv_m8 @65536 (1K-64K; 128K = the banked refusal)
#
# Skin law on every gemma boot (g3 template + empty parsers + the
# serve-log ARC_SERVE_SKIN assertion). Per-tag crc32-seeded unique
# prompts (face-tag law). Warm pass = byte-identical prompt re-send of
# its cold twin, same boot (p138_face.py pass=warm, _warm suffix --
# neither twin masks the other). Env census on EVERY boot
# (engine_environ.txt from the MASTER vllm pid /proc/<pid>/environ --
# the wrapper's full export chain; the EngineCore pid's /proc environ
# is spawn-scrubbed to the 2 image-level LMCACHE vars, dispositioned
# on r286 qf3: master 27 vars, EngineCore 2).
#
# Refuses: live arc container (two-legs law -- r286 must close first),
# stale serve script (md5 e4e7fd4a), missing image.
# W14 entry quiesce + EXIT-trap restore (r262_w14_restore.sh).
#
# Ship first (SEPARATE ssh calls, md5-verified): tools/ar/r287_ship.sh
# Launch (SEPARATE ssh call, pre-mkdir'd log dir):
#   ssh rig: mkdir -p /root/build/p647/r287_complete/logs && \
#     nohup setsid bash /root/build/p287/r287_battery.sh \
#       > /root/build/p647/r287_complete/logs/launch.log 2>&1 &
set -uo pipefail
R=/root/build
P=$R/p647/r287_complete
IMG=${IMG:-vllm-arc:v0.30.0-b70-cert31}
CNAME=arc-r287
TEMPS="0.0 0.2 0.4 0.6 0.8 1.0"
QCTXS="1024 8192 32768 65536 131072"
G3="1024 8192 32768"
QCFG='{"ignore":["*visual*","*linear_attn*","mtp.fc"]}'

# ------------------------------------------------------------ refuse stack
[ -f $R/p138_face.py ] || { echo "R287_NO_PROBE (run r287_ship.sh)"; exit 1; }
[ -f $R/serve_arc_b70.sh ] || { echo "R287_NO_SERVE_SCRIPT"; exit 1; }
GOTSS=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d" " -f1)
[ "$GOTSS" = "e4e7fd4a80f8046798d6170e276f5dc8" ] \
  || { echo "R287_SERVE_SCRIPT_STALE ($GOTSS)"; exit 1; }
if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
  echo "R287_BUSY (arc leg in flight)"; exit 2
fi
docker image inspect "$IMG" >/dev/null 2>&1 \
  || { echo "R287_NO_IMAGE $IMG"; exit 1; }
mkdir -p "$P/logs"
echo "R287_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG bank=$P"
md5sum $R/serve_arc_b70.sh $R/p138_face.py > "$P/shipped.md5" 2>/dev/null

QF8="ARC_MODEL=/models/qwen3.8-27b-fp8 ARC_SERVED=qwen3.8-27b-fp8 ARC_GRAPH=1 ARC_LMC=1 ARC_FP8=1"
QMX="ARC_MODEL=/models/qwen3.8-27b ARC_SERVED=qwen3.8-27b ARC_QUANTCFG=$QCFG ARC_GMU=0.85 ARC_GRAPH=1 ARC_LMC=1 ARC_FP8=0"
QKV="ARC_MODEL=/models/qwen3.8-27b-fp8 ARC_SERVED=qwen3.8-27b-fp8 ARC_GRAPH=1 ARC_SPEC=3 ARC_FP8=1"
GEM="ARC_MODEL=/models/gemma4-31b ARC_SERVED=gemma4-31b ARC_GMU=0.8 ARC_GRAPH=1 ARC_SPEC=0 ARC_LMC=0 ARC_RPC_TIMEOUT=1200 ARC_FP8=0 ARC_TEMPLATE=/root/build/chat_template_gemma4.jinja ARC_RPARSER= ARC_TPARSER="

# cell|env|rungs|temps|skin   (skin=g => gemma: SKIN assertion required)
CELLS="
qf3|$QF8 ARC_SPEC=3|$QCTXS|t|q
qf0|$QF8 ARC_SPEC=0|$QCTXS||q
q43|$QMX ARC_QUANT=mxfp4 ARC_MXFP4_MODE=w4a16 ARC_SPEC=3|$QCTXS|t|q
q40|$QMX ARC_QUANT=mxfp4 ARC_MXFP4_MODE=w4a16 ARC_SPEC=0|$QCTXS||q
q83|$QMX ARC_QUANT=mxfp8 ARC_SPEC=3|$QCTXS|t|q
q80|$QMX ARC_QUANT=mxfp8 ARC_SPEC=0|$QCTXS||q
kvm4|$QKV ARC_KVDTYPE=mxfp4 ARC_MXKV_NATIVE=1|$QCTXS||q
kvm8|$QKV ARC_KVDTYPE=mxfp8 ARC_MXKV_NATIVE=1|$QCTXS||q
kvmk|$QKV ARC_KVDTYPE=mxk8v4 ARC_MXKV_NATIVE=1|$QCTXS||q
gf8|$GEM ARC_QUANT=fp8 ARC_MAXLEN=40960|$G3||g
gm8|$GEM ARC_QUANT=mxfp8 ARC_MAXLEN=40960|$G3||g
gm4|$GEM ARC_QUANT=mxfp4 ARC_MXFP4_MODE=w4a16 ARC_MAXLEN=40960|$G3||g
gf8x64|$GEM ARC_QUANT=fp8 ARC_MAXLEN=65536|65536||g
gm8x64|$GEM ARC_QUANT=mxfp8 ARC_MAXLEN=65536|65536||g
gm4x|$GEM ARC_QUANT=mxfp4 ARC_MXFP4_MODE=w4a16 ARC_MAXLEN=131072|65536 131072||g
gkv_m4|$GEM ARC_QUANT=fp8 ARC_KVDTYPE=mxfp4 ARC_MXKV_NATIVE=1 ARC_MAXLEN=131072|$QCTXS||g
gkv_mk|$GEM ARC_QUANT=fp8 ARC_KVDTYPE=mxk8v4 ARC_MXKV_NATIVE=1 ARC_MAXLEN=131072|$QCTXS||g
gkv_m8|$GEM ARC_QUANT=fp8 ARC_KVDTYPE=mxfp8 ARC_MXKV_NATIVE=1 ARC_MAXLEN=65536|1024 8192 32768 65536||g
"

w14_restore() {
  docker rm -f $CNAME >/dev/null 2>&1
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
    echo "W14_RESTORE_SKIPPED (arc leg in flight)"
    return 0
  fi
  mkdir -p $R/logs
  bash $R/r262_w14_restore.sh > $R/logs/w14_restore_r287.log 2>&1
  local rc=$?
  grep -hE "^W14_(STALE_BATON_DIRS_REMOVED|SERVE_LAUNCHED|HEALTH_OK|GEN_OK|GEN_FAIL|RESTORE_FAIL|FINAL|ALREADY_HEALTHY)" \
    $R/logs/w14_restore_r287.log || true
  echo "W14_RESTORE rc=$rc $(date -u +%Y-%m-%dT%H:%M:%SZ) log=$R/logs/w14_restore_r287.log"
}
trap w14_restore EXIT

verify_removed() {
  local i=0
  while [ $i -lt 15 ]; do
    [ -z "$(docker ps -a --filter name=^/"$CNAME"$ -q)" ] && return 0
    sleep 2; i=$((i + 1))
  done
  echo "R287_STALE_CONTAINER $CNAME"; return 1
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
  echo "R287_W14_NOT_HEALTHY at entry -- waiting for its boot to settle"
  i=0
  while [ $i -lt 100 ]; do
    curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1 && break
    i=$((i + 1)); sleep 10
  done
  if ! curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "R287_W14_STILL_DOWN -- running the clean restore first"
    bash $R/r262_w14_restore.sh > $R/logs/w14_restore_r287_entry.log 2>&1 || true
  fi
fi
docker stop radiance-test >/dev/null 2>&1
sleep 5

# run one face (cold or warm) and wait for its json. $1 tag $2 ctx $3 served
# $4 pass  -> echoes ok|miss.  The api-length rule decides the budget
# face-by-face: a rung whose server-side prompt (~1.026x gemma inflation)
# + 600 out tokens would exceed the cell's maxlen runs P138_BUDGET=1 (the
# trim-to-fit law); every other face stays default = same-prompt bytes
# as its historical twin.
run_face() {
  local TAG=$1 CTX=$2 SERVED=$3 PASS=$4 FNAME i=0 got="" BFLAG=""
  if [ "$PASS" = "warm" ]; then FNAME="p138_face_${TAG}_warm.json"; else FNAME="p138_face_${TAG}.json"; fi
  if [ $(( CTX * 1030 / 1000 + 600 )) -gt "$MLEN" ]; then BFLAG="-e P138_BUDGET=1"; fi
  docker exec $CNAME rm -f /root/$FNAME
  if [ "$PASS" = "warm" ]; then
    docker exec -d $BFLAG $CNAME /opt/venv/bin/python /root/p138_face.py \
      "$CTX" 600 "$TAG" "$SERVED" 0.0 warm
  else
    docker exec -d $BFLAG $CNAME /opt/venv/bin/python /root/p138_face.py \
      "$CTX" 600 "$TAG" "$SERVED" 0.0
  fi
  while [ $i -lt 150 ]; do
    if docker exec $CNAME test -s /root/$FNAME; then got=1; break; fi
    i=$((i + 1)); sleep 10
  done
  if [ "$got" = 1 ]; then
    docker cp $CNAME:/root/$FNAME "$CD/" >/dev/null 2>&1 && echo ok || echo miss
  else
    echo miss
  fi
}

TOT_OK=0; TOT_N=0

# $1 cell $2 env $3 rungs $4 temps(t|q) $5 skin(g|q)
cell_sweep() {
  local CELL=$1 ENVV=$2 RUNGS=$3 TEMPS_FLAG=$4 SKIN=$5
  local CD=$P/$CELL SERVED n_ok=0 n_tot=0 ctx TAG r
  mkdir -p "$CD"
  echo "cell=$CELL image=$IMG skin=$SKIN" > "$CD/leg_env.txt"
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
    echo "R287_CELL_DONE $CELL outcome=BOOT_FAIL"
    return 0
  fi
  SERVED=$(echo "$ENVV" | grep -oE 'ARC_SERVED=[^ ]+' | cut -d= -f2)
  # identity gate (W14-owns-port-8000 law)
  curl -s -m 8 http://127.0.0.1:8000/v1/models > "$CD/models.json" 2>/dev/null || true
  if ! grep -q "\"$SERVED\"" "$CD/models.json" 2>/dev/null; then
    echo "[$CELL] IDENTITY_MISMATCH (expected $SERVED)"
    docker cp $CNAME:/root/serve_full.log "$CD/serve.log" >/dev/null 2>&1 || true
    grep -m1 "^ARC_SERVE" "$CD/boot.txt" > "$CD/posture.txt" 2>/dev/null || true
    echo "IDENTITY_FAIL" > "$CD/outcome.txt"
    docker rm -f $CNAME >/dev/null 2>&1
    verify_removed || true
    echo "R287_CELL_DONE $CELL outcome=IDENTITY_FAIL"
    return 0
  fi
  grep -m1 "^ARC_SERVE" "$CD/boot.txt" > "$CD/posture.txt" || true
  grep -m1 "^ARC_SERVE_SKIN" "$CD/boot.txt" >> "$CD/posture.txt" 2>/dev/null || true
  if [ "$SKIN" = "g" ]; then
    # skin law: every gemma boot must carry the SKIN assertion line
    if ! grep -q "^ARC_SERVE_SKIN" "$CD/posture.txt" 2>/dev/null; then
      echo "[$CELL] SKIN_FAIL (no ARC_SERVE_SKIN line)"
      echo "SKIN_FAIL" > "$CD/outcome.txt"
      docker cp $CNAME:/root/serve_full.log "$CD/serve.log" >/dev/null 2>&1 || true
      docker rm -f $CNAME >/dev/null 2>&1
      verify_removed || true
      echo "R287_CELL_DONE $CELL outcome=SKIN_FAIL"
      return 0
    fi
  fi
  # env census (every boot): MASTER pid first -- it carries the wrapper's
  # full export chain; the EngineCore pid's /proc environ is spawn-scrubbed
  # to 2 vars (r286 qf3 disposition: master 27, EngineCore 2), so it is the
  # LAST resort and the artifact self-labels its source.
  local ECPID CSRC
  ECPID=$(docker exec $CNAME pgrep -x vllm 2>/dev/null | head -1)
  CSRC=master-proctitle
  [ -z "$ECPID" ] && { ECPID=$(docker exec $CNAME pgrep -f "vllm serve" 2>/dev/null | head -1); CSRC=master-cmdline; }
  [ -z "$ECPID" ] && { ECPID=$(docker exec $CNAME pgrep -f EngineCore 2>/dev/null | head -1); CSRC=enginecore-scrubbed; }
  if [ -n "$ECPID" ]; then
    docker exec $CNAME cat /proc/$ECPID/environ 2>/dev/null \
      | tr '\0' '\n' | grep -E '^(ARC_|VLLM_|LMCACHE_|CCL_|ZE_)' | sort > "$CD/engine_environ.txt"
    echo "# census_src=$CSRC pid=$ECPID" >> "$CD/engine_environ.txt"
    echo "[$CELL] census pid=$ECPID src=$CSRC vars=$(grep -cE '^(ARC_|VLLM_|LMCACHE_|CCL_|ZE_)' "$CD/engine_environ.txt" || true)"
  else
    echo "[$CELL] census MISSING"
    : > "$CD/engine_environ.txt"
  fi
  docker cp $R/p138_face.py $CNAME:/root/p138_face.py
  # the cell's maxlen (serve default 262144) drives the per-face budget
  MLEN=$(echo "$ENVV" | grep -oE 'ARC_MAXLEN=[0-9]+' | cut -d= -f2)
  [ -z "$MLEN" ] && MLEN=262144
  # rungs: gold (cold) + warm twin each
  for ctx in $RUNGS; do
    TAG="${CELL}_c${ctx}_t0.0"
    n_tot=$((n_tot + 2))
    r=$(run_face "$TAG" "$ctx" "$SERVED" cold); [ "$r" = ok ] && n_ok=$((n_ok + 1))
    echo "[$CELL] c${ctx} cold=$r"
    r=$(run_face "$TAG" "$ctx" "$SERVED" warm); [ "$r" = ok ] && n_ok=$((n_ok + 1))
    echo "[$CELL] c${ctx} warm=$r"
  done
  # temp sweep (gold only) on k3 lanes, r138 tag scheme
  if [ "$TEMPS_FLAG" = "t" ]; then
    local t
    for t in $TEMPS; do
      TAG="${CELL}_s8192_t${t}"
      n_tot=$((n_tot + 1))
      docker exec $CNAME rm -f /root/p138_face_${TAG}.json
      docker exec -d $CNAME /opt/venv/bin/python /root/p138_face.py \
        8192 600 "$TAG" "$SERVED" "$t"
      local i=0 got=""
      while [ $i -lt 150 ]; do
        docker exec $CNAME test -s /root/p138_face_${TAG}.json && { got=1; break; }
        i=$((i + 1)); sleep 10
      done
      if [ "$got" = 1 ]; then
        docker cp $CNAME:/root/p138_face_${TAG}.json "$CD/" >/dev/null 2>&1 \
          && n_ok=$((n_ok + 1)) && echo "[$CELL] t${t} ok"
      else
        echo "[$CELL] t${t} MISS"
      fi
    done
  fi
  docker cp $CNAME:/root/serve_full.log "$CD/serve.log" >/dev/null 2>&1 || true
  docker rm -f $CNAME >/dev/null 2>&1
  verify_removed || true
  [ "$n_ok" = "$n_tot" ] && echo "FACES_OK" > "$CD/outcome.txt" \
    || echo "FACES_PART $n_ok/$n_tot" > "$CD/outcome.txt"
  echo "R287_CELL_DONE $CELL faces_ok=$n_ok/$n_tot"
  TOT_OK=$((TOT_OK + n_ok)); TOT_N=$((TOT_N + n_tot))
}

while IFS='|' read -r CELL ENVV RUNGS TEMPS_FLAG SKIN; do
  [ -z "$CELL" ] && continue
  cell_sweep "$CELL" "$ENVV" "$RUNGS" "$TEMPS_FLAG" "$SKIN"
done << EOF
$CELLS
EOF

CENSUS_N=$(ls $P/*/engine_environ.txt 2>/dev/null | wc -l)
echo "R287_DONE cells=18 faces_ok=$TOT_OK/$TOT_N census=$CENSUS_N/18 $(date -u +%Y-%m-%dT%H:%M:%SZ)"
