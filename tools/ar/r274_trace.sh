#!/bin/bash
# r274_trace.sh -- P6.47 r274: the mkg/k8v4 ENGINE-ROUTING trace leg.
#
# THE r271 FACT this leg follows: mkg (gemma + kv_cache_dtype=mxk8v4)
# banked RED failed_checks=4 (text prompts 2/3 died 400-nan; garbage
# state_stability first-hit 'HEALTH our our our' with a clean re-hit)
# while its uniform siblings m8g/m4g went GREEN on the same posture,
# and prompt-1 ran clean -- the wrong-ADDRESS read class (state-
# conditional), not a quality class.  Static scoping eliminated the
# shared page walk (m8g/m4g GREEN on the r269 fix), the intra-slot
# offsets (byte-identical v_off keyed on K4), pool allocation, the
# stride bridge, and the skin.  The untested surface: the k8v4
# COMBINATION -- e4m3 K reg-copy + e2m1 V dtile-walk on the wheel's
# WINDOWED masked twin (slide layers, stride 3200 = slot 400 x Hk 8)
# + the Triton decoder on the glob layers (D=512 page 128).
#
# The r273 voracle settles the STATIC question offline on identical
# bytes; THIS leg boots the REAL mkg posture (the battery's own env,
# cert30 image, g3 skin, ARC_GRAPH configurable -- default 0/eager
# so the per-decode-step MXKVTRACE lines actually fire; under graph
# replay python does not re-run) with an overlay BUILT from the
# image's OWN mx_kv module by p274_overlay_build.py (the _TRACE=True
# flip -- the curated export list drops ARC_MXKV_TRACE, the r268
# dead letter -- PLUS the decx decode-metadata emitter the stock
# module lacks: per-decode pool id, cache shape/page size, route
# window, fmt, live seq_lens, bt rows; anchored inserts + count
# asserts, refuse on drift) and fires
# p274_mkg_disc.py: T0 the battery's clean prompt-1 (reference
# bt/seq_lens), T1/T2 the battery's own RED prompts, T3 T0-replay on
# the dirty pool (state-conditional face), T4 2-way burst, T5 the
# 'HEALTH our our our' reproducer first-hit vs re-hit.  Every request
# rides logprobs (the r268c law).  T0's trace values are the correct
# reference; a divergence on a RED cell NAMES the wrong metadata
# value (pool id / cache shape / bt rows / seq_lens) directly.
#
# GATES: refuses unless the r271 battery is DONE (GPU contention
# law -- never a second leg while one is live) and the live serve
# script is one of the two known-good hashes (the r271 gate's pin
# c2db7775 or the r272 law bytes 892f298c).  The overlay build
# ASSERTS the copied triton_mx_decode.py is the r269-fixed bytes
# (md5 e33aa7b7) -- the copy must carry the page fix the mkg leg
# actually ran, or the trace is of different code.
#
# Artifacts -> /root/build/p647/r274_trace/{out,logs}.  Exit 0 =
# banked.  W14 quiesce before, clean-recipe trap restore after.
# Launch (ship + launch in SEPARATE ssh calls, md5-verified ship):
#   mkdir -p /root/build/p647/r274_trace/logs /root/build/r274
#   scp p274_mkg_disc.py p274_overlay_build.py r274_trace.sh -> /root/build/r274/
#   nohup setsid bash /root/build/r274/r274_trace.sh \
#     > /root/build/p647/r274_trace/logs/launch.log 2>&1 &
# Graph-1 confirm rung (only if eager comes back clean -- the RED is
# then graph-conditioned): R274_GRAPH=1 bash /root/build/r274/r274_trace.sh
# NOTE: under graph replay python does not re-run, so decx fires only
# during capture/early steps -- the graph rung is a REPRODUCTION
# discriminator (does the RED reproduce with graphs at all), not a
# trace rung; if it reproduces there, the next instrument is the
# r224-style payload replay on the graph posture.
set -uo pipefail
R=/root/build
P=$R/p647/r274_trace
S=$R/r274
OV=$R/r274_overlay
IMG=vllm-arc:v0.30.0-b70-cert30
CNAME=arc-r274
LOG271=$R/p647/cert30_r271/logs/launch.log
GRAPH=${R274_GRAPH:-0}

[ -f "$S/p274_mkg_disc.py" ] || { echo "R274_NO_DISC (ship p274_mkg_disc.py first)"; exit 1; }
docker image inspect "$IMG" >/dev/null 2>&1 || { echo "R274_NO_IMAGE $IMG"; exit 1; }

# GPU law: the battery (and ANY arc leg) must be complete first.
if [ -f "$LOG271" ]; then
  grep -q '^R271_DONE' "$LOG271" || { echo "R274_REFUSED (battery still live -- no R271_DONE)"; exit 2; }
else
  echo "R274_REFUSED (no r271 launch log at $LOG271)"; exit 2
fi
if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
  echo "R274_BUSY (arc leg in flight)"; exit 2
fi

# Serve-script gate: either known-good hash (r271 pin or the r272 law
# bytes; both reproduce the mkg RED under the battery's explicit g3
# template posture -- the r272 change is family-resolution only).
SVMD5=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1 || true)
case "$SVMD5" in
  c2db777506e776a86426852b6bb80de4|892f298c6d4c52d136b72fe361b2b75d) ;;
  *) echo "R274_REFUSED (unknown serve script md5 $SVMD5 -- ship r272 or verify)"; exit 2 ;;
esac

w14_restore() {
  docker rm -f $CNAME >/dev/null 2>&1
  if [ "${R274_KEEP_DOWN:-0}" = "1" ]; then
    echo "W14_LEFT_DOWN (debug batch mode -- restore manually when done)"
    return 0
  fi
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
    echo "W14_RESTORE_SKIPPED (arc leg in flight -- its trap owns the restore)"
    return 0
  fi
  bash $R/r262_w14_restore.sh > $P/logs/w14_restore_r274.log 2>&1
  rc=$?
  grep -E "^W14_" $P/logs/w14_restore_r274.log | tail -3 || true
  echo "W14_RESTORE rc=$rc $(date -u +%Y-%m-%dT%H:%M:%SZ) log=$P/logs/w14_restore_r274.log"
}
trap w14_restore EXIT

mkdir -p $P/logs $P/out
echo "R274_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG graph=$GRAPH serve_md5=$SVMD5 disc_md5=$(md5sum $S/p274_mkg_disc.py | cut -d' ' -f1)"

echo "=== [r274] build the overlay from the image's OWN mx_kv module ==="
rm -rf $OV; mkdir -p $OV
docker run --rm -v $OV:/ov --entrypoint bash "$IMG" \
  -c 'cp -a /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/mx_kv/. /ov/' \
  || { echo "R274_OVERLAY_COPY_FAIL"; exit 3; }
# the copy must carry the r269 page fix (the exact bytes the mkg leg ran)
TRMD5=$(md5sum $OV/triton_mx_decode.py | cut -d' ' -f1)
case "$TRMD5" in
  e33aa7b7*) echo "R274_TRITON_MD5_OK $TRMD5 (r269-fixed bytes)" ;;
  *) echo "R274_REFUSED (overlay triton_mx_decode md5 $TRMD5 != e33aa7b7 -- the copy is NOT the bytes the mkg leg ran)"; exit 3 ;;
esac
# BUILD the overlay: the stock module has NO decx emitter (the
# per-decode bt/seq_lens/cache trace was an r268c-overlay ADDITION,
# not stock) -- a bare _TRACE flip would bank store/path/dec lines
# but stay BLIND on exactly the decode metadata under hunt.  The
# builder patches the COPY with anchored inserts + count asserts and
# refuses on drift (also does the _TRACE=True flip; triton md5 gate
# above already ran).
BUILDOUT=$(python3 $S/p274_overlay_build.py $OV 2>&1) || {
  echo "$BUILDOUT"; echo "R274_OVERLAY_BUILD_FAIL (builder exited nonzero)"; exit 3; }
echo "$BUILDOUT" | grep -q '^R274_OVERLAY_BUILD_OK' || {
  echo "$BUILDOUT"; echo "R274_OVERLAY_BUILD_FAIL (no OK line)"; exit 3; }
echo "$BUILDOUT" | grep '^R274_OVERLAY_BUILD_OK'
echo "R274_OVERLAY_OK triton_md5=$TRMD5"

echo "=== [r274] W14 quiesce $(date +%H:%M:%S) ==="
docker stop radiance-test >/dev/null 2>&1 || true
Q=0
while [ $Q -lt 90 ]; do
  ss -tln 2>/dev/null | grep -q ':8000 ' || break
  sleep 2; Q=$((Q+1))
done
ss -tln 2>/dev/null | grep -q ':8000 ' && echo "R274_WARN_PORT8000_STILL_HELD"
sleep 5

docker rm -f $CNAME >/dev/null 2>&1 || true

echo "=== [r274] boot mkg posture (k8v4, g3 skin, graph=$GRAPH) + overlay $(date +%H:%M:%S) ==="
# byte-mirror the r271 mkg leg env + ARC_MXKV_OVERLAY; the trace
# overlay is :ro so the pyc cache just skips writes (imports fine).
nohup env \
  ARC_IMAGE=$IMG ARC_NAME=$CNAME \
  ARC_MODEL=/models/gemma4-31b ARC_SERVED=gemma4-31b \
  ARC_QUANT=fp8 ARC_GMU=0.8 ARC_GRAPH=$GRAPH ARC_SPEC=0 ARC_LMC=0 \
  ARC_RPC_TIMEOUT=1200 ARC_MAXLEN=40960 ARC_FP8=0 \
  ARC_TEMPLATE=/root/build/chat_template_gemma4.jinja \
  ARC_RPARSER= ARC_TPARSER= \
  ARC_KVDTYPE=mxk8v4 ARC_MXKV_NATIVE=1 \
  ARC_MXKV_OVERLAY=$OV \
  bash $R/serve_arc_b70.sh > $P/logs/boot.out 2>&1 &
BOOTPID=$!
B=0
while [ $B -lt 60 ]; do
  grep -q "ARC_SERVE_LAUNCHED" $P/logs/boot.out 2>/dev/null && break
  kill -0 $BOOTPID 2>/dev/null || break
  sleep 2; B=$((B+1))
done
grep -E "ARC_SERVE_LAUNCHED|ARC_SERVE_SKIN" $P/logs/boot.out | head -2 | cut -c1-240 || true
if ! grep -q "ARC_SERVE_LAUNCHED" $P/logs/boot.out 2>/dev/null; then
  echo "R274_BOOT_FAIL (no serve line after $((B*2))s)"; tail -20 $P/logs/boot.out; exit 3
fi

echo "=== [r274] health poll (identity-verified) ==="
H=0; HEALTH=""
while [ $H -lt 1500 ]; do
  M=$(curl -s --max-time 3 http://127.0.0.1:8000/v1/models 2>/dev/null || true)
  echo "$M" | grep -q "gemma4-31b" && { HEALTH="$M"; break; }
  sleep 3; H=$((H+1))
done
[ -n "$HEALTH" ] || { echo "R274_HEALTH_FAIL (no gemma4-31b identity after $((H*3))s)"; exit 4; }
echo "HEALTH_OK_r274 $(date -u +%H:%M:%SZ) (identity-verified)"

echo "=== [r274] the trace discriminator set ==="
python3 $S/p274_mkg_disc.py $P/out/disc.json --host 127.0.0.1:8000 > $P/out/disc.out 2>&1
DRC=$?
cat $P/out/disc.out

echo "=== [r274] bank: serve.log + trace extraction ==="
docker cp $CNAME:/root/serve_full.log $P/out/serve.log >/dev/null 2>&1 || echo "R274_SERVE_LOG_MISSING"
docker rm -f $CNAME >/dev/null 2>&1
TRACE_N=$(grep -c "MXKVTRACE" $P/out/serve.log 2>/dev/null || echo 0)
TRACE_STORE=$(grep -c "MXKVTRACE store" $P/out/serve.log 2>/dev/null || echo 0)
TRACE_DECX=$(grep -c "MXKVTRACE decx" $P/out/serve.log 2>/dev/null || echo 0)
grep "MXKVTRACE" $P/out/serve.log > $P/out/trace_disc.txt 2>/dev/null || true
NRED=$(grep -E "^P274_MKG_DISC" $P/out/disc.out | sed 's/.* red=//' | cut -d' ' -f1)
T0C=$(grep -E "^P274_MKG_DISC" $P/out/disc.out | sed 's/.* t0_clean=//' | cut -d' ' -f1)
echo "trace lines: $TRACE_N total, $TRACE_STORE store, $TRACE_DECX decx"
echo "R274_DISC cells=$(grep -E '^P274_MKG_DISC' $P/out/disc.out | sed 's/.* cells=//' | cut -d' ' -f1) red=${NRED:-NA} t0_clean=${T0C:-NA}"
echo "R274_TRACE n=$TRACE_N store=$TRACE_STORE decx=$TRACE_DECX"
if [ "${NRED:-0}" != "0" ] && [ "$TRACE_N" -gt 0 ] 2>/dev/null; then
  echo "R274_VERDICT RED_REPRODUCED_TRACED (red=$NRED on graph=$GRAPH) -- join trace_disc.txt vs disc.json cells (T0 is the reference); next: name the wrong metadata value"
elif [ "${NRED:-0}" != "0" ]; then
  echo "R274_VERDICT RED_REPRODUCED_TRACE_DEAD (red=$NRED but n=$TRACE_N) -- the overlay did not emit; inspect mount/import"
elif [ "$TRACE_N" -gt 0 ] 2>/dev/null; then
  if [ "$GRAPH" = "0" ]; then
    echo "R274_VERDICT CLEAN_EAGER_TRACED -- the RED is graph-conditioned; next: R274_GRAPH=1 confirm rung"
  else
    echo "R274_VERDICT CLEAN_GRAPH_TRACED -- the RED did not reproduce on this boot; compare env vs the r271 mkg leg line"
  fi
else
  echo "R274_VERDICT CLEAN_TRACE_DEAD (n=0) -- inspect overlay mount before any conclusion"
fi

echo "R274_DONE rc=$DRC $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit 0
