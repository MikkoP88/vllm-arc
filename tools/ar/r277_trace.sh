#!/bin/bash
# r277_trace.sh -- P6.47 r277: the mkg PREFILL-PATH ORACLE +
# OWNERSHIP-REGISTRY leg.
#
# THE r276 BANK this leg follows (PR #211): the decode-path runtime
# oracle REFUSED both pre-registered discriminators -- storec sdiff
# sits at the e2m1-V live-magnitude quant floor (3.95-3.98, clean AND
# RED cells alike), decxchk dmax <= 0.21 everywhere including the RED
# cells' finite steps -- so the store chain and both decode kernels
# are faithful, and the nonfinites are born UPSTREAM: 31,918 stores
# received already-nonfinite raw K/V (sdiff=nan kfin=0; zero before
# 00:55:26).  Fib's prefill STORE was healthy (kfin=1) yet its
# first-decode store input was nan 40 ms later: the PREFILL COMPUTE
# (uninstrumented in r276: decxchk covers decode only) produced nan
# from healthy inputs.  THE ONE TRUE UNKNOWN = the prefill nan birth
# site.
#
# THE BLOCK-623 CORRECTION (verified against the banked r276 trace
# before this leg was designed; the banked VERDICT's "T0's second
# block / handed to fib while the interlock still live-held it"
# attribution is corrected HERE because results banks are immutable
# except host-address bytes -- the r274 raw-slot retraction is the
# precedent): fib's group-C row [620, 623] is verified (stores into
# 623 from 00:55:35; row at sl=93-94 over 00:55:40-46), but the
# previous 623 holder was T0 ITSELF (row [709, 623]; T0's window-end
# 00:55:26 is its completion; T0-era advancing writes hit 624:7-36,
# not 623) -- fib's 623 use was reuse-after-free of T0's
# prefix-CACHED block, NOT a live double-hold, and the boundary
# health-gens cannot read 623 at prefill (first-chunk reads no
# pool), so their nan is the same prefill-compute birth.  This leg's
# registry settles the allocation-order question with line-ordered
# evidence instead of the second-resolution guess.
#
# INSTRUMENTS (p277_overlay_build.py, built from the image's OWN
# mx_kv module; the r276 edit set applied BY IMPORT from the banked
# p276_overlay_build.py -- byte-exact by construction, the r274 decx
# emitter kept byte-identical so the banked joins stay applicable):
#   preq   entry canary per _prefill_attention call: q/k/v finiteness
#          (query = the layer input hidden state's projection -- the
#          nan-birth chronology; storec proves k/v at store only).
#   preout the FIRST-CHUNK prefill oracle: plain SDPA over the SAME
#          in-tensor q/k/v with the wheel's causal+window law (flash
#          runs window_size=(W-1,0); the mask mirrors it: q-k < W),
#          on the batch fast path and the loop's firstchunk branch
#          -- both read NO pool by construction.  q<=512 full oracle;
#          bigger chunks keep the finiteness canary.  synth/bulk
#          continuation rows carry output-finiteness monitors.
#   pfbl   per-request FULL live block row at prefill entry (the
#          allocation-moment datum; first ceil(sl/bs) entries).
#   btf    decode-side FULL live block rows per request per step.
#
#   Decision tree (p277_join.py reads it off the bank):
#     preout ofin=0, q/k/v fin=1  -> PREFILL_COMPUTE_BIRTH (nan born
#                                    on a no-pool-read path)
#     preq qfin=0                 -> RESIDUAL_BIRTH (upstream of
#                                    attention; first offender id)
#     preout omax >> clean-ref    -> KERNEL_SKEW (xcheck3 class)
#     registry same-step overlap  -> DOUBLE_ALLOC
#     only zero-sig qfin=1 walks  -> VICTIM_ONLY (poisoned pool reads)
#     all clean                   -> OUTSIDE_INSTRUMENTED
#
# Disc = p274_mkg_disc.py BYTE-EXACT (the same 8 cells -- the r274
# ledger maps 1:1).  GATES: refuses unless the r276 leg is DONE, no
# arc container is live, and the live serve script is one of the two
# known-good hashes.  The overlay build ASSERTS the copied
# triton_mx_decode.py is the r269-fixed bytes (md5 e33aa7b7).
#
# Artifacts -> /root/build/p647/r277_prefill/{out,logs}.  W14 quiesce
# before, clean-recipe trap restore after.  Exit 0 = banked.
# Launch (ship + launch in SEPARATE ssh calls, md5-verified ship):
#   ARC_RIG=root@<rig> tools/ar/r277_ship.sh
#   ssh rig: nohup setsid bash /root/build/r277/r277_trace.sh \
#     > /root/build/p647/r277_prefill/logs/launch.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -uo pipefail
R=/root/build
P=$R/p647/r277_prefill
S=$R/r277
OV=$R/r277_overlay
IMG=vllm-arc:v0.30.0-b70-cert30
CNAME=arc-r277
LOG276=$R/p647/r276_decxchk/logs/launch.log
GRAPH=${R277_GRAPH:-0}

[ -f "$S/p276_overlay_build.py" ] || { echo "R277_NO_R276_BUILDER (ship it too -- the p277 builder imports it)"; exit 1; }
[ -f "$S/p277_overlay_build.py" ] || { echo "R277_NO_BUILDER"; exit 1; }
[ -f "$S/p277_join.py" ] || { echo "R277_NO_JOIN"; exit 1; }
[ -f "$S/p274_mkg_disc.py" ] || { echo "R277_NO_DISC (ship p274_mkg_disc.py too)"; exit 1; }
docker image inspect "$IMG" >/dev/null 2>&1 || { echo "R277_NO_IMAGE $IMG"; exit 1; }

# GPU law: the r276 leg (and anything else) must be done.
if [ -f "$LOG276" ]; then
  grep -q '^R276_DONE' "$LOG276" || { echo "R277_REFUSED (r276 leg still live -- no R276_DONE)"; exit 2; }
else
  echo "R277_REFUSED (no r276 launch log at $LOG276)"; exit 2
fi
if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
  echo "R277_BUSY (arc leg in flight)"; exit 2
fi

# Serve-script gate: either known-good hash (r271 pin or the r272 law
# bytes -- both reproduce the mkg RED on the g3 template posture).
SVMD5=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1 || true)
case "$SVMD5" in
  c2db777506e776a86426852b6bb80de4|892f298c6d4c52d136b72fe361b2b75d) ;;
  *) echo "R277_REFUSED (unknown serve script md5 $SVMD5 -- ship r272 or verify)"; exit 2 ;;
esac

w14_restore() {
  docker rm -f $CNAME >/dev/null 2>&1
  if [ "${R277_KEEP_DOWN:-0}" = "1" ]; then
    echo "W14_LEFT_DOWN (debug batch mode -- restore manually when done)"
    return 0
  fi
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
    echo "W14_RESTORE_SKIPPED (arc leg in flight -- its trap owns the restore)"
    return 0
  fi
  bash $R/r262_w14_restore.sh > $P/logs/w14_restore_r277.log 2>&1
  rc=$?
  grep -E "^W14_" $P/logs/w14_restore_r277.log | tail -3 || true
  echo "W14_RESTORE rc=$rc $(date -u +%Y-%m-%dT%H:%M:%SZ) log=$P/logs/w14_restore_r277.log"
}
trap w14_restore EXIT

mkdir -p $P/logs $P/out
echo "R277_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG graph=$GRAPH serve_md5=$SVMD5 builder_md5=$(md5sum $S/p277_overlay_build.py | cut -d' ' -f1) r276_builder_md5=$(md5sum $S/p276_overlay_build.py | cut -d' ' -f1) disc_md5=$(md5sum $S/p274_mkg_disc.py | cut -d' ' -f1)"

echo "=== [r277] build the overlay from the image's OWN mx_kv module ==="
rm -rf $OV; mkdir -p $OV
docker run --rm -v $OV:/ov --entrypoint bash "$IMG" \
  -c 'cp -a /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/mx_kv/. /ov/' \
  || { echo "R277_OVERLAY_COPY_FAIL"; exit 3; }
# the copy must carry the r269 page fix (the exact bytes the mkg leg ran)
TRMD5=$(md5sum $OV/triton_mx_decode.py | cut -d' ' -f1)
case "$TRMD5" in
  e33aa7b7*) echo "R277_TRITON_MD5_OK $TRMD5 (r269-fixed bytes)" ;;
  *) echo "R277_REFUSED (overlay triton_mx_decode md5 $TRMD5 != e33aa7b7)"; exit 3 ;;
esac
BUILDOUT=$(python3 $S/p277_overlay_build.py $OV 2>&1) || {
  echo "$BUILDOUT"; echo "R277_OVERLAY_BUILD_FAIL (builder exited nonzero)"; exit 3; }
echo "$BUILDOUT" | grep -q '^R277_OVERLAY_BUILD_OK' || {
  echo "$BUILDOUT"; echo "R277_OVERLAY_BUILD_FAIL (no OK line)"; exit 3; }
echo "$BUILDOUT" | grep '^R277_OVERLAY_BUILD_OK'
echo "R277_OVERLAY_OK triton_md5=$TRMD5"

echo "=== [r277] W14 quiesce $(date +%H:%M:%S) ==="
docker stop radiance-test >/dev/null 2>&1 || true
Q=0
while [ $Q -lt 90 ]; do
  ss -tln 2>/dev/null | grep -q ':8000 ' || break
  sleep 2; Q=$((Q+1))
done
ss -tln 2>/dev/null | grep -q ':8000 ' && echo "R277_WARN_PORT8000_STILL_HELD"
sleep 5

docker rm -f $CNAME >/dev/null 2>&1 || true

echo "=== [r277] boot mkg posture (k8v4, g3 skin, graph=$GRAPH) + oracle overlay $(date +%H:%M:%S) ==="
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
  echo "R277_BOOT_FAIL (no serve line after $((B*2))s)"; tail -20 $P/logs/boot.out; exit 3
fi

echo "=== [r277] health poll (identity-verified) ==="
H=0; HEALTH=""
while [ $H -lt 1500 ]; do
  M=$(curl -s --max-time 3 http://127.0.0.1:8000/v1/models 2>/dev/null || true)
  echo "$M" | grep -q "gemma4-31b" && { HEALTH="$M"; break; }
  sleep 3; H=$((H+1))
done
[ -n "$HEALTH" ] || { echo "R277_HEALTH_FAIL (no gemma4-31b identity after $((H*3))s)"; exit 4; }
echo "HEALTH_OK_r277 $(date -u +%H:%M:%SZ) (identity-verified)"

echo "=== [r277] the prefill-oracle discriminator run (the r274 disc, byte-exact) ==="
python3 $S/p274_mkg_disc.py $P/out/disc.json --host 127.0.0.1:8000 > $P/out/disc.out 2>&1
DRC=$?
cat $P/out/disc.out

echo "=== [r277] bank: serve.log + trace extraction + the join ==="
docker cp $CNAME:/root/serve_full.log $P/out/serve.log >/dev/null 2>&1 || echo "R277_SERVE_LOG_MISSING"
docker rm -f $CNAME >/dev/null 2>&1
grep "MXKVTRACE" $P/out/serve.log > $P/out/trace_disc.txt 2>/dev/null || true
# grep -c prints 0 itself on zero matches (pipefail law: || true, not || echo)
TRACE_N=$(grep -c "MXKVTRACE" $P/out/serve.log 2>/dev/null || true)
CHK_N=$(grep -c "MXKVTRACE decxchk" $P/out/serve.log 2>/dev/null || true)
STO_N=$(grep -c "MXKVTRACE storec" $P/out/serve.log 2>/dev/null || true)
PRE_N=$(grep -c "MXKVTRACE preq" $P/out/serve.log 2>/dev/null || true)
POUT_N=$(grep -c "MXKVTRACE preout" $P/out/serve.log 2>/dev/null || true)
PF_N=$(grep -c "MXKVTRACE pfbl" $P/out/serve.log 2>/dev/null || true)
BTF_N=$(grep -c "MXKVTRACE btf" $P/out/serve.log 2>/dev/null || true)
echo "R277_TRACE n=$TRACE_N decxchk=$CHK_N storec=$STO_N preq=$PRE_N preout=$POUT_N pfbl=$PF_N btf=$BTF_N"
python3 $S/p277_join.py $P/out/disc.json $P/out/trace_disc.txt > $P/out/p277_join.txt 2>&1
JRC=$?
cat $P/out/p277_join.txt
NRED=$(grep -E "^P274_MKG_DISC" $P/out/disc.out | sed 's/.* red=//' | cut -d' ' -f1)
ARMS=$(grep -A9 "^P277_DECISION" $P/out/p277_join.txt | grep "PREFILL_COMPUTE_BIRTH\|RESIDUAL_BIRTH\|KERNEL_SKEW\|DOUBLE_ALLOC\|VICTIM_ONLY\|OUTSIDE_INSTRUMENTED\|NO_DATA" | sed 's/^  //' | tr '\n' ';')
echo "R277_VERDICT red=${NRED:-NA} preq=$PRE_N preout=$POUT_N pfbl=$PF_N btf=$BTF_N join_rc=$JRC arms=${ARMS:-NONE} -- bank + read the decision tree per RED cell vs the clean refs"
echo "R277_DONE rc=$DRC $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit 0
