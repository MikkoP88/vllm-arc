#!/bin/bash
# r299_fastcycle.sh -- THE fp8-KV CONTINUATION-OVERRIDE FAST-CYCLE LEG
# (the r298 bank's lever, first engine cycle; improvement fast-cycle
# directive: <=30 min class, full battery only at convergence).
#
# WHAT IT MEASURES: the qf3 lane (fp8_e4m3 KV, spec 3, LMC 1 -- the
# byte-exact r290 family env) booted with the r299 override ACTIVE
# (ARC_FP8_CONT=1 routing + the fp8_cont.py impl overlay + the
# platform.py routing branch via ARC_PD_PLATFORM), then:
#   1. activation census -- the serve log must carry BOTH override
#      lines ("Using fp8 continuation-override backend" from the
#      platform routing, "Using fp8 continuation override" from the
#      impl) plus the qwen skin line and the fp8-LMC gate line;
#   2. the codeword corruption face (r299_codeword.py) -- CODE_A in
#      the dequant-gathered cached prefix, CODE_B in the live chunk
#      of the final continuation chunk, both must survive greedily;
#   3. the r290-protocol p139 n1 t0.0 TTFT faces at 8192/32768/65536/
#      131072 (warmup curl first, ascending order, MT 600 -- the same
#      probe bytes, the same cold protocol, the same image), compared
#      against the banked r290 qf3 baselines 3.00 / 15.22 / 36.43 /
#      98.29 s (results/2026-11-30-p649-r290-conc-qwen/qf3/), where
#      the r296 fits put the fp8 lanes' prefill quadratic at ~2x the
#      MX lanes'. The r298 probe projects the override cuts the
#      continuation flash stage ~1.9x -> the 131072 TTFT should land
#      in the MX-lane class (~72-80 s, -20..-27%).
#
# The override's platform.py is a PURE +18-line overlay (verified: the
# shipped file's base = the image's own platform.py md5 0733f0b8...),
# and fp8_cont.py is docker-cp'd into the container before the engine
# starts (the new-serve-script ARC_FP8_CONT_FILE hook; a -v bind
# cannot create a new file dest without shadowing it as a directory).
#
# W14 window law: entry quiesce + stop radiance-test, EXIT-trap CLEAN
# restore (r262_w14_restore.sh). Never stop a restore boot inside its
# first ~3 min (stale-baton law). Health gates on /v1/models identity
# (W14 owns port 8000).
#
# Refuses: stale serve script (md5 56b913da... -- launch-3 form: the
# docker-cp hook is an explicit if + landing-md5 print; the launch-1/2
# `${...:+...;}` one-liner wrote the module as "fp8_cont.py;" -- a
# literal `;` in the expansion word -- and both workers died with
# ModuleNotFoundError), overlay md5 drift (fp8_cont.py 44f81664... --
# launch-4 form: the rank-strict descale fix -- launch-3's 4D
# view(1,-1,1,1) scale against the 3D k_pre raised "output [6656,2,256]
# doesn't match the broadcast shape [1,6656,2,256]" and killed both
# workers on the engine-warmup continuation chunk; plus the census
# logger fix: "vllm.platforms.arc", not __name__ -- module loggers
# outside the configured vllm tree silently drop INFO),
# live arc container, missing p139 probe / image / overlay files, and
# an image platform.py that no longer matches the overlay base (the
# pure-overlay guard).
#
# Ship first (SEPARATE ssh calls, md5-verified): tools/ar/r299_ship.sh
# Launch (SEPARATE ssh call, pre-mkdir'd log dir):
#   ssh rig: mkdir -p /root/build/p647/r299_fp8cont/logs && \
#     nohup setsid bash /root/build/r299/r299_fastcycle.sh \
#       > /root/build/p647/r299_fp8cont/logs/launch.log 2>&1 &
set -uo pipefail
R=/root/build
P=$R/p647/r299_fp8cont
S299=$R/r299
IMG=${IMG:-vllm-arc:v0.30.0-b70-cert31}
CNAME=arc-r299
MT=600
SERVED=qwen3.8-27b-fp8

# ---------------- refuse stack ----------------
[ -f $R/p139_conc.py ]      || { echo "R299_NO_PROBE (run r299_ship.sh)"; exit 1; }
[ -f $R/serve_arc_b70.sh ]  || { echo "R299_NO_SERVE_SCRIPT"; exit 1; }
GOTSS=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d" " -f1)
[ "$GOTSS" = "56b913da04b787ee4a3de87991bf0e6c" ] \
  || { echo "R299_SERVE_SCRIPT_STALE ($GOTSS)"; exit 1; }
[ -f $S299/fp8_cont.py ]    || { echo "R299_NO_OVERLAY fp8_cont.py (run r299_ship.sh)"; exit 1; }
[ -f $S299/platform.py ]    || { echo "R299_NO_OVERLAY platform.py (run r299_ship.sh)"; exit 1; }
[ -f $S299/r299_codeword.py ] || { echo "R299_NO_CODEWORD_PROBE"; exit 1; }
GOTF=$(md5sum $S299/fp8_cont.py | cut -d" " -f1)
[ "$GOTF" = "44f81664be1a5b18ce396c67498ab0bc" ] \
  || { echo "R299_FP8_CONT_MD5_DRIFT ($GOTF)"; exit 1; }
GOTP=$(md5sum $S299/platform.py | cut -d" " -f1)
[ "$GOTP" = "c92d5dc2d8212f29342364b9b6120604" ] \
  || { echo "R299_PLATFORM_MD5_DRIFT ($GOTP)"; exit 1; }
if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
  echo "R299_BUSY (arc leg in flight)"; exit 2
fi
docker image inspect "$IMG" >/dev/null 2>&1 \
  || { echo "R299_NO_IMAGE $IMG"; exit 1; }
# pure-overlay guard: the shipped platform.py must be the image's own
# bytes + the routing branch only.
IMGPF=$(docker run --rm --entrypoint /usr/bin/md5sum "$IMG" \
  /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/platform.py 2>/dev/null \
  | cut -d" " -f1)
[ "$IMGPF" = "0733f0b8c7dd2fb89422bafa56ec35f5" ] \
  || { echo "R299_IMAGE_BASE_DRIFT ($IMGPF != 0733f0b8) -- rebase the overlay on the image's own platform.py"; exit 3; }
mkdir -p "$P/logs" "$P/out"
echo "R299_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG bank=$P"
md5sum $R/serve_arc_b70.sh $R/p139_conc.py $S299/fp8_cont.py $S299/platform.py $S299/r299_codeword.py > "$P/shipped.md5" 2>/dev/null

# ---------------- W14 window ----------------
w14_restore() {
  docker rm -f $CNAME >/dev/null 2>&1
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
    echo "W14_RESTORE_SKIPPED (arc leg in flight)"
    return 0
  fi
  mkdir -p $R/logs
  bash $R/r262_w14_restore.sh > $R/logs/w14_restore_r299.log 2>&1
  local rc=$?
  grep -hE "^W14_(STALE_BATON_DIRS_REMOVED|SERVE_LAUNCHED|HEALTH_OK|GEN_OK|GEN_FAIL|RESTORE_FAIL|FINAL|ALREADY_HEALTHY)" \
    $R/logs/w14_restore_r299.log || true
  echo "W14_RESTORE rc=$rc $(date -u +%Y-%m-%dT%H:%M:%SZ) log=$R/logs/w14_restore_r299.log"
}
trap w14_restore EXIT

# never stop W14 inside a restore boot's first minutes (stale-baton law)
if ! curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1; then
  echo "R299_W14_NOT_HEALTHY at entry -- waiting for its boot to settle"
  i=0
  while [ $i -lt 100 ]; do
    curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1 && break
    i=$((i + 1)); sleep 10
  done
  if ! curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "R299_W14_STILL_DOWN -- running the clean restore first"
    bash $R/r262_w14_restore.sh > $R/logs/w14_restore_r299_entry.log 2>&1 || true
  fi
fi
docker stop radiance-test >/dev/null 2>&1
sleep 5

# ---------------- boot (qf3 family env + the r299 opt-ins) ----------------
echo "=== [r299] boot qf3 + ARC_FP8_CONT=1 + overlays $(date -u +%H:%M:%S) ==="
nohup env \
  ARC_IMAGE=$IMG ARC_NAME=$CNAME \
  ARC_MODEL=/models/qwen3.8-27b-fp8 ARC_SERVED=qwen3.8-27b-fp8 \
  ARC_GRAPH=1 ARC_LMC=1 ARC_FP8=1 ARC_SPEC=3 \
  ARC_FP8_CONT=1 \
  ARC_FP8_CONT_FILE=$S299/fp8_cont.py \
  ARC_PD_PLATFORM=$S299/platform.py \
  bash $R/serve_arc_b70.sh > $P/boot.txt 2>&1 &
BOOTPID=$!
B=0
while [ $B -lt 60 ]; do
  grep -q "ARC_SERVE_LAUNCHED" $P/boot.txt 2>/dev/null && break
  kill -0 $BOOTPID 2>/dev/null || break
  sleep 2; B=$((B+1))
done
grep -E "ARC_SERVE_LAUNCHED|ARC_SERVE_SKIN" $P/boot.txt | head -2 | cut -c1-240 || true
if ! grep -q "ARC_SERVE_LAUNCHED" $P/boot.txt 2>/dev/null; then
  echo "R299_BOOT_FAIL (no serve line after $((B*2))s)"; tail -20 $P/boot.txt; exit 3
fi

echo "=== [r299] health poll (identity-verified) ==="
H=0; HEALTH=""
while [ $H -lt 1500 ]; do
  M=$(curl -s --max-time 3 http://127.0.0.1:8000/v1/models 2>/dev/null || true)
  echo "$M" | grep -q "$SERVED" && { HEALTH="$M"; break; }
  if ! docker inspect $CNAME >/dev/null 2>&1; then
    echo "R299_CONTAINER_ABSENT poll=$H"; break
  fi
  if docker exec $CNAME grep -q "Traceback (most recent call last)" /root/serve_full.log 2>/dev/null; then
    echo "R299_TRACEBACK poll=$H"
    # BANK THE FULL LOG while the container lives -- the worker's root-cause
    # traceback sits ABOVE the EngineCore re-raise wrapper at the log's end
    # (launch-1 lost it: tail-only + the EXIT-trap's docker rm destroyed it).
    docker cp $CNAME:/root/serve_full.log $P/out/serve.log >/dev/null 2>&1 || true
    docker exec $CNAME awk '/Traceback \(most recent call last\)/{f=1} f{print; n++} n>=45{exit}' \
      /root/serve_full.log 2>/dev/null || true
    echo "R299_TRACEBACK_TAIL (end of log):"
    docker exec $CNAME tail -12 /root/serve_full.log 2>/dev/null || true
    break
  fi
  sleep 3; H=$((H+1))
done
if [ -z "$HEALTH" ]; then
  echo "R299_HEALTH_FAIL (no $SERVED identity after $((H*3))s)"
  docker cp $CNAME:/root/serve_full.log $P/out/serve.log >/dev/null 2>&1 || true
  docker exec $CNAME tail -25 /root/serve_full.log 2>/dev/null || true
  exit 4
fi
echo "$HEALTH" > $P/models.json
echo "HEALTH_OK_r299 $(date -u +%H:%M:%SZ) (identity-verified)"

# ---------------- activation + posture census ----------------
ACT_ROUTE=$(docker exec $CNAME grep -c "Using fp8 continuation-override backend" /root/serve_full.log 2>/dev/null || true)
ACT_IMPL=$(docker exec $CNAME grep -c "Using fp8 continuation override" /root/serve_full.log 2>/dev/null || true)
LMC_GATE=$(docker exec $CNAME grep -c "lmc_mx_boot_gate" /root/serve_full.log 2>/dev/null || true)
POOL=$(docker exec $CNAME grep -o "KV cache size: [0-9,]* tokens" /root/serve_full.log 2>/dev/null | head -1)
{
  grep -m1 "^ARC_SERVE" $P/boot.txt || true
  grep -m1 "^ARC_SERVE_SKIN" $P/boot.txt || true
  echo "act_route_lines=${ACT_ROUTE:-0} act_impl_lines=${ACT_IMPL:-0}"
  echo "lmc_gate_lines=${LMC_GATE:-0}"
  echo "kv_pool=$POOL"
  echo "cell=qf3+fp8cont image=$IMG spec=3 skin=q"
  echo "env=[ARC_MODEL=/models/qwen3.8-27b-fp8 ARC_SERVED=qwen3.8-27b-fp8 ARC_GRAPH=1 ARC_LMC=1 ARC_FP8=1 ARC_SPEC=3 ARC_FP8_CONT=1]"
} > $P/posture.txt
cat $P/posture.txt
ACT_OK=0
[ "${ACT_ROUTE:-0}" -ge 1 ] && [ "${ACT_IMPL:-0}" -ge 1 ] && ACT_OK=1
[ "$ACT_OK" = 1 ] || echo "R299_ACT_INACTIVE (route=$ACT_ROUTE impl=$ACT_IMPL) -- FACES STILL RUN (diagnostic)"

# env census (MASTER pid first; r286/r287/r290 disposition)
ECPID=$(docker exec $CNAME pgrep -x vllm 2>/dev/null | head -1)
CSRC=master-proctitle
[ -z "$ECPID" ] && { ECPID=$(docker exec $CNAME pgrep -f "vllm serve" 2>/dev/null | head -1); CSRC=master-cmdline; }
[ -z "$ECPID" ] && { ECPID=$(docker exec $CNAME pgrep -f EngineCore 2>/dev/null | head -1); CSRC=enginecore-scrubbed; }
if [ -n "$ECPID" ]; then
  docker exec $CNAME cat /proc/$ECPID/environ 2>/dev/null \
    | tr '\0' '\n' | grep -E '^(ARC_|VLLM_|LMCACHE_|CCL_|ZE_)' | sort > $P/engine_environ.txt
  echo "# census_src=$CSRC pid=$ECPID" >> $P/engine_environ.txt
else
  : > $P/engine_environ.txt
  echo "R299_CENSUS_MISSING"
fi

# ---------------- warmup + the codeword corruption face ----------------
sleep 5
curl -s -m 120 http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d "{\"model\":\"$SERVED\",\"prompt\":\"warmup\",\"max_tokens\":16,\"temperature\":0}" > /dev/null
sleep 3
docker cp $S299/r299_codeword.py $CNAME:/root/r299_codeword.py >/dev/null 2>&1
docker exec $CNAME /opt/venv/bin/python /root/r299_codeword.py 127.0.0.1:8000 "$SERVED" \
  > $P/out/codeword.out 2>&1
CW_RC=$?
cat $P/out/codeword.out
CODE_OK=0; [ $CW_RC -eq 0 ] && CODE_OK=1

# ---------------- the r290-protocol TTFT faces (n1 t0.0, MT 600) ----------------
docker cp $R/p139_conc.py $CNAME:/root/p139_conc.py >/dev/null 2>&1
FACES_OK=0; FACES_N=0; CELL_DEAD=""
face() {
  local CTX=$1 TAG=$2 BASE=$3
  FACES_N=$((FACES_N + 1))
  if [ -n "$CELL_DEAD" ]; then echo "FACE_SKIP_ENGINE_DEAD $TAG"; return 0; fi
  docker exec $CNAME rm -f /root/p139_conc_$TAG.json
  docker exec -d $CNAME /opt/venv/bin/python /root/p139_conc.py \
    "$CTX" "$MT" 1 "$TAG" "$SERVED" 0.0
  local cap=$(( 300 + CTX / 8192 * 90 + 120 ))
  local i=0
  while [ $i -lt $((cap / 4)) ]; do
    docker exec $CNAME test -f /root/p139_conc_$TAG.json && break
    docker inspect $CNAME >/dev/null 2>&1 || { CELL_DEAD=1; break; }
    sleep 4; i=$((i+1))
  done
  if ! docker exec $CNAME test -f /root/p139_conc_$TAG.json 2>/dev/null; then
    echo "FACE_TIMEOUT_$TAG (cap=${cap}s dead=$CELL_DEAD)"
    return 0
  fi
  docker cp $CNAME:/root/p139_conc_$TAG.json "$P/out/" >/dev/null 2>&1 \
    && { FACES_OK=$((FACES_OK + 1)); echo "FACE_OK_$TAG"; } \
    || echo "FACE_CP_FAIL_$TAG"
  local TTFT DELTA NOK
  TTFT=$(grep -o '"ttft_mean_s": [0-9.]*' "$P/out/p139_conc_$TAG.json" 2>/dev/null | head -1 | grep -o '[0-9.]*$')
  NOK=$(grep -o '"n_ok": [0-9]*' "$P/out/p139_conc_$TAG.json" 2>/dev/null | head -1 | grep -o '[0-9]*$')
  if [ -n "$TTFT" ]; then
    DELTA=$(awk -v t="$TTFT" -v b="$BASE" 'BEGIN { printf "%+.1f", (t - b) / b * 100 }')
    echo "R299_FACE $TAG ttft=${TTFT}s n_ok=${NOK:-NA} base=${BASE}s delta=${DELTA}%"
  fi
}
face 8192   r299f_c8192_n1   3.00
face 32768  r299f_c32768_n1  15.22
face 65536  r299f_c65536_n1  36.43
face 131072 r299f_c131072_n1 98.29

# ---------------- bank + verdict ----------------
docker cp $CNAME:/root/serve_full.log $P/out/serve.log >/dev/null 2>&1 || echo "R299_SERVE_LOG_MISSING"
echo "=== [r299] faces done $(date -u +%H:%M:%S) -- verdict ==="
GREEN=0
[ "$ACT_OK" = 1 ] && [ "$CODE_OK" = 1 ] && [ "$FACES_OK" = 4 ] && GREEN=1
T131=$(grep -o '"ttft_mean_s": [0-9.]*' "$P/out/p139_conc_r299f_c131072_n1.json" 2>/dev/null | head -1 | grep -o '[0-9.]*$')
GAIN131=""
[ -n "$T131" ] && GAIN131=$(awk -v t="$T131" 'BEGIN { printf "%.1f", (98.29 - t) / 98.29 * 100 }')
echo "R299_VERDICT act=$ACT_OK codeword=$CODE_OK faces=$FACES_OK/$FACES_N ttft131072=${T131:-NA}s base131072=98.29 gain=${GAIN131:-NA}% green=$GREEN -- green=1: activation + corruption-clean + 4/4 faces banked (the gain% line is the r296-class headroom check: projected ~20-27% per the r298 1.9x flash-stage bound); next = the b-refit on the banked faces (r296 tooling) + convergence decision"
echo "R299_DONE rc=$((1-GREEN)) $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit $((1-GREEN))
