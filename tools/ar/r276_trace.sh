#!/bin/bash
# r276_trace.sh -- P6.47 r276: the mkg DECODE-PATH RUNTIME ORACLE leg.
#
# THE r274 BANK this leg follows (PR #207): every static surface is
# clean -- all 50,760 decode + 7,680 prefill store entries
# OWN_CORRECT (address-exact) across all 8 disc cells including all
# five REDs; the static decode kernels masked + walk-bounded (r273f);
# r273 voracle triton=0.0000.  The xcheck3 existence proof (the
# warmup continuation: the production bulk/flash arm deviates at the
# MEDIAN head on inputs byte-proven clean while the shipping wheel
# arm matches the byte-law oracle to 0.004) names the LIVE class:
# "all static sub-checks clean + runtime output O(1)-wrong".  r276
# runs exactly that instrument class on the DECODE + STORE sites of
# the RED cells' own steps:
#
#   storec (per store call): dequant the bytes AT the slots just
#     written vs the raw K/V handed the store -- r274 proved the
#     ADDRESSES; storec proves the CONTENT.
#   decxchk (per decode call, q<=4, sl<=512): byte-law eager decode
#     over the SAME pool rows vs the SHIPPING output, per lane
#     (windowed native / Triton), plus the q/out finiteness monitor.
#
#   Decision tree (p276_join.py reads it off the bank):
#     sdiff >> clean-ref -> STORE_CONTENT (wrong bytes, right address)
#     dmax  >> clean-ref -> READ_PATH (shipping vs oracle over same pool)
#     qfin/ofin/kfin = 0 -> NONFINITE_LOCUS (pool id names the layer)
#     all clean on RED  -> OUTSIDE_PERCALL_LANE (upstream/downstream)
#
# Overlay BUILT from the image's OWN mx_kv module by
# p276_overlay_build.py (anchored inserts + count asserts, refuse on
# drift; _TRACE=True flip; the r274 decx emitter kept byte-identical
# so the banked p274c/p274d joins stay applicable to this trace).
# Disc = p274_mkg_disc.py BYTE-EXACT (the same 8 cells -- the r274
# ledger maps 1:1: T0 control, T1/T2 the RED faces, T3 dirty-pool
# replay, T4 2-way burst, T5 first-hit/re-hit).
#
# GATES: refuses unless the r271 battery is DONE, the r275 capture is
# DONE (once its log exists), no arc container is live, and the live
# serve script is one of the two known-good hashes.  The overlay
# build ASSERTS the copied triton_mx_decode.py is the r269-fixed
# bytes (md5 e33aa7b7).
#
# Artifacts -> /root/build/p647/r276_decxchk/{out,logs}.  W14 quiesce
# before, clean-recipe trap restore after.  Exit 0 = banked.
# Launch (ship + launch in SEPARATE ssh calls, md5-verified ship):
#   ARC_RIG=root@<rig> tools/ar/r276_ship.sh
#   ssh rig: nohup setsid bash /root/build/r276/r276_trace.sh \
#     > /root/build/p647/r276_decxchk/logs/launch.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -uo pipefail
R=/root/build
P=$R/p647/r276_decxchk
S=$R/r276
OV=$R/r276_overlay
IMG=vllm-arc:v0.30.0-b70-cert30
CNAME=arc-r276
LOG271=$R/p647/cert30_r271/logs/launch.log
LOG275=$R/p647/r275_e2m1v/logs/launch.log
GRAPH=${R276_GRAPH:-0}

[ -f "$S/p276_overlay_build.py" ] || { echo "R276_NO_BUILDER"; exit 1; }
[ -f "$S/p276_join.py" ] || { echo "R276_NO_JOIN"; exit 1; }
[ -f "$S/p274_mkg_disc.py" ] || { echo "R276_NO_DISC (ship p274_mkg_disc.py too)"; exit 1; }
docker image inspect "$IMG" >/dev/null 2>&1 || { echo "R276_NO_IMAGE $IMG"; exit 1; }

# GPU law: the battery, the r275 capture, and ANY arc leg must be done.
if [ -f "$LOG271" ]; then
  grep -q '^R271_DONE' "$LOG271" || { echo "R276_REFUSED (battery still live -- no R271_DONE)"; exit 2; }
else
  echo "R276_REFUSED (no r271 launch log at $LOG271)"; exit 2
fi
if [ -f "$LOG275" ]; then
  grep -q '^R275_DONE' "$LOG275" || { echo "R276_REFUSED (r275 capture still live -- no R275_DONE)"; exit 2; }
fi
if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
  echo "R276_BUSY (arc leg in flight)"; exit 2
fi

# Serve-script gate: either known-good hash (r271 pin or the r272 law
# bytes -- both reproduce the mkg RED on the g3 template posture).
SVMD5=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1 || true)
case "$SVMD5" in
  c2db777506e776a86426852b6bb80de4|892f298c6d4c52d136b72fe361b2b75d) ;;
  *) echo "R276_REFUSED (unknown serve script md5 $SVMD5 -- ship r272 or verify)"; exit 2 ;;
esac

w14_restore() {
  docker rm -f $CNAME >/dev/null 2>&1
  if [ "${R276_KEEP_DOWN:-0}" = "1" ]; then
    echo "W14_LEFT_DOWN (debug batch mode -- restore manually when done)"
    return 0
  fi
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
    echo "W14_RESTORE_SKIPPED (arc leg in flight -- its trap owns the restore)"
    return 0
  fi
  bash $R/r262_w14_restore.sh > $P/logs/w14_restore_r276.log 2>&1
  rc=$?
  grep -E "^W14_" $P/logs/w14_restore_r276.log | tail -3 || true
  echo "W14_RESTORE rc=$rc $(date -u +%Y-%m-%dT%H:%M:%SZ) log=$P/logs/w14_restore_r276.log"
}
trap w14_restore EXIT

mkdir -p $P/logs $P/out
echo "R276_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG graph=$GRAPH serve_md5=$SVMD5 builder_md5=$(md5sum $S/p276_overlay_build.py | cut -d' ' -f1) disc_md5=$(md5sum $S/p274_mkg_disc.py | cut -d' ' -f1)"

echo "=== [r276] build the overlay from the image's OWN mx_kv module ==="
rm -rf $OV; mkdir -p $OV
docker run --rm -v $OV:/ov --entrypoint bash "$IMG" \
  -c 'cp -a /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/mx_kv/. /ov/' \
  || { echo "R276_OVERLAY_COPY_FAIL"; exit 3; }
# the copy must carry the r269 page fix (the exact bytes the mkg leg ran)
TRMD5=$(md5sum $OV/triton_mx_decode.py | cut -d' ' -f1)
case "$TRMD5" in
  e33aa7b7*) echo "R276_TRITON_MD5_OK $TRMD5 (r269-fixed bytes)" ;;
  *) echo "R276_REFUSED (overlay triton_mx_decode md5 $TRMD5 != e33aa7b7)"; exit 3 ;;
esac
BUILDOUT=$(python3 $S/p276_overlay_build.py $OV 2>&1) || {
  echo "$BUILDOUT"; echo "R276_OVERLAY_BUILD_FAIL (builder exited nonzero)"; exit 3; }
echo "$BUILDOUT" | grep -q '^R276_OVERLAY_BUILD_OK' || {
  echo "$BUILDOUT"; echo "R276_OVERLAY_BUILD_FAIL (no OK line)"; exit 3; }
echo "$BUILDOUT" | grep '^R276_OVERLAY_BUILD_OK'
echo "R276_OVERLAY_OK triton_md5=$TRMD5"

echo "=== [r276] W14 quiesce $(date +%H:%M:%S) ==="
docker stop radiance-test >/dev/null 2>&1 || true
Q=0
while [ $Q -lt 90 ]; do
  ss -tln 2>/dev/null | grep -q ':8000 ' || break
  sleep 2; Q=$((Q+1))
done
ss -tln 2>/dev/null | grep -q ':8000 ' && echo "R276_WARN_PORT8000_STILL_HELD"
sleep 5

docker rm -f $CNAME >/dev/null 2>&1 || true

echo "=== [r276] boot mkg posture (k8v4, g3 skin, graph=$GRAPH) + oracle overlay $(date +%H:%M:%S) ==="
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
  echo "R276_BOOT_FAIL (no serve line after $((B*2))s)"; tail -20 $P/logs/boot.out; exit 3
fi

echo "=== [r276] health poll (identity-verified) ==="
H=0; HEALTH=""
while [ $H -lt 1500 ]; do
  M=$(curl -s --max-time 3 http://127.0.0.1:8000/v1/models 2>/dev/null || true)
  echo "$M" | grep -q "gemma4-31b" && { HEALTH="$M"; break; }
  sleep 3; H=$((H+1))
done
[ -n "$HEALTH" ] || { echo "R276_HEALTH_FAIL (no gemma4-31b identity after $((H*3))s)"; exit 4; }
echo "HEALTH_OK_r276 $(date -u +%H:%M:%SZ) (identity-verified)"

echo "=== [r276] the oracle discriminator run (the r274 disc, byte-exact) ==="
python3 $S/p274_mkg_disc.py $P/out/disc.json --host 127.0.0.1:8000 > $P/out/disc.out 2>&1
DRC=$?
cat $P/out/disc.out

echo "=== [r276] bank: serve.log + trace extraction + the join ==="
docker cp $CNAME:/root/serve_full.log $P/out/serve.log >/dev/null 2>&1 || echo "R276_SERVE_LOG_MISSING"
docker rm -f $CNAME >/dev/null 2>&1
grep "MXKVTRACE" $P/out/serve.log > $P/out/trace_disc.txt 2>/dev/null || true
TRACE_N=$(grep -c "MXKVTRACE" $P/out/serve.log 2>/dev/null || echo 0)
CHK_N=$(grep -c "MXKVTRACE decxchk" $P/out/serve.log 2>/dev/null || echo 0)
STO_N=$(grep -c "MXKVTRACE storec" $P/out/serve.log 2>/dev/null || echo 0)
echo "R276_TRACE n=$TRACE_N decxchk=$CHK_N storec=$STO_N"
python3 $S/p276_join.py $P/out/disc.json $P/out/trace_disc.txt > $P/out/p276_join.txt 2>&1
JRC=$?
cat $P/out/p276_join.txt
NRED=$(grep -E "^P274_MKG_DISC" $P/out/disc.out | sed 's/.* red=//' | cut -d' ' -f1)
ARMS=$(grep -A8 "^P276_DECISION" $P/out/p276_join.txt | grep "OUTSIDE_PERCALL_LANE\|STORE_CONTENT\|READ_PATH\|NONFINITE_LOCUS\|NO_DATA" | sed 's/^  //' | tr '\n' ';')
echo "R276_VERDICT red=${NRED:-NA} decxchk=$CHK_N storec=$STO_N join_rc=$JRC arms=${ARMS:-NONE} -- bank + read the decision tree per RED cell vs the clean refs"
echo "R276_DONE rc=$DRC $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit 0
