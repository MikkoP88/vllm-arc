#!/bin/bash
# r278_trace.sh -- P6.47 r278: the WINDOWED-TRITON FIX leg (the mkg
# severe-face fix, evidence = the r277 bank).
#
# THE r277 BANK this leg acts on (PR #213): the seed of the mkg disc
# RED face is the NATIVE windowed decode kernel -- it births nan from
# ALL-FINITE inputs (content-dependent; first at T1's first decode
# step; own store clean sd=1.14, query finite, every walked row
# provably finite, measured out=nan). ALL 530 births are lane=nat,
# ZERO on the r269-fixed Triton lane; the twin control (different
# impl, byte-identical row, different query -> clean) pins QUERY x
# KERNEL content as the deciding variable. The prefill is exonerated
# end-to-end (preq/preout never fired; all prefill stores clean).
#
# THE FIX (p278_fix_build.py, anchored/count-asserted/compile-checked):
# give the PROVEN-CLEAN Triton lane the window surface it lacked (the
# P-C2 hard-fork's own stated reason for native-only routing) and
# reroute the engine's windowed decode to it -- the floor is flash's
# window law (keys [seq_len-W, seq_len) attend; window_size=(W-1,0)):
#   triton_mx_decode.py: WINDOW constexpr on the solo/v2/v3 kernels;
#     the solo walk starts at max(seq_len-W, 0); the v2/v3 splits
#     clamp split_start to the floor (below-floor splits park empty
#     via the existing guard; W >= seq_len = clamp no-op = the
#     certified bytes); mx_decode gains sliding_window; the
#     rows/rows_dot verify entries are UNTOUCHED (windowless-only,
#     env-dormant, spec-off on the gemma posture).
#   engine.py: BOTH windowed native sites (the solo decode branch and
#     the synth eager-continuation branch) reroute to mx_decode with
#     sliding_window; the native-windowed-raises guard goes with the
#     lane (windowed no longer requires ARC_MXKV_NATIVE); the
#     env-dormant verify-batch native site is deliberately untouched.
#
# THE LADDER (fail-loud, cheapest first):
#   1. overlay build from the image's OWN mx_kv copy (triton pinned
#      to the r269 md5 e33aa7b7 PRE-edit; the builder refuses on drift)
#   2. the in-image HARNESS smoke (p278_smoke.py): the canary's own
#      byte chain -- slot layout, scatter, decode_kv boundaries,
#      ref_attn math -- on the real device, NO kernel launches. A
#      smoke FAIL = the harness is wrong; a canary FAIL = the kernel
#      math is wrong (the first rig run proved the class: the canary
#      crashed at a CPU-cache/xpu-index scatter before any kernel).
#   3. the OFFLINE floor-oracle canary (p278_canary.py, inside the
#      image, XPU): the floor == fp64 window-masked reference on all
#      three kernels; WINDOW=0 == the certified semantics; the
#      stride-0 expand bt (the synth path's r262 law) holds. A canary
#      FAIL aborts BEFORE the W14 quiesce -- the rig stays untouched
#      on the healthy incumbent.
#   4. the byte-exact r274 mkg disc on the FIXED posture -- the leg's
#      gate is red=0 (the r276/r277 banks ran red=5; prediction: the
#      births are gone, the 400-nan class dies with them).
#   Law-11 posture: this leg validates the FIX on mkg; the in-tree
#   landing + the m8g/m4g/mkg + lmc full battery + cert cut are the
#   NEXT rungs (CERT_CUT_ALLOWED only on all-green).
#
# GATES: refuses unless the r277 leg is DONE, no arc container is
# live, and the live serve script is one of the two known-good
# hashes. W14 quiesce before the serve, clean-recipe trap restore
# after (the trap SKIPS the restore when radiance-test is still up --
# a canary abort must not bounce a healthy incumbent).
# Artifacts -> /root/build/p647/r278_fix/{out,logs}. Exit 0 = banked.
# Launch (ship + launch in SEPARATE ssh calls, md5-verified ship):
#   ARC_RIG=root@<rig> tools/ar/r278_ship.sh
#   ssh rig: nohup setsid bash /root/build/r278/r278_trace.sh \
#     > /root/build/p647/r278_fix/logs/launch.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -uo pipefail
R=/root/build
P=$R/p647/r278_fix
S=$R/r278
OV=$R/r278_overlay
IMG=vllm-arc:v0.30.0-b70-cert30
CNAME=arc-r278
LOG277=$R/p647/r277_prefill/logs/launch.log
GRAPH=${R278_GRAPH:-0}

[ -f "$S/p278_fix_build.py" ] || { echo "R278_NO_BUILDER"; exit 1; }
[ -f "$S/p278_canary.py" ] || { echo "R278_NO_CANARY"; exit 1; }
[ -f "$S/p278_smoke.py" ] || { echo "R278_NO_SMOKE"; exit 1; }
[ -f "$S/p274_mkg_disc.py" ] || { echo "R278_NO_DISC (ship p274_mkg_disc.py too)"; exit 1; }
docker image inspect "$IMG" >/dev/null 2>&1 || { echo "R278_NO_IMAGE $IMG"; exit 1; }

# GPU law: the r277 leg (and anything else) must be done.
if [ -f "$LOG277" ]; then
  grep -q '^R277_DONE' "$LOG277" || { echo "R278_REFUSED (r277 leg still live -- no R277_DONE)"; exit 2; }
else
  echo "R278_REFUSED (no r277 launch log at $LOG277)"; exit 2
fi
if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
  echo "R278_BUSY (arc leg in flight)"; exit 2
fi

# Serve-script gate: either known-good hash (r271 pin or the r272 law
# bytes -- both reproduce the mkg RED on the g3 template posture).
SVMD5=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1 || true)
case "$SVMD5" in
  c2db777506e776a86426852b6bb80de4|892f298c6d4c52d136b72fe361b2b75d) ;;
  *) echo "R278_REFUSED (unknown serve script md5 $SVMD5 -- ship r272 or verify)"; exit 2 ;;
esac

w14_restore() {
  docker rm -f $CNAME >/dev/null 2>&1
  if [ "${R278_KEEP_DOWN:-0}" = "1" ]; then
    echo "W14_LEFT_DOWN (debug batch mode -- restore manually when done)"
    return 0
  fi
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^radiance-test$'; then
    echo "W14_RESTORE_SKIP_ALREADY_UP (leg aborted before the quiesce)"
    return 0
  fi
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
    echo "W14_RESTORE_SKIPPED (arc leg in flight -- its trap owns the restore)"
    return 0
  fi
  bash $R/r262_w14_restore.sh > $P/logs/w14_restore_r278.log 2>&1
  rc=$?
  grep -E "^W14_" $P/logs/w14_restore_r278.log | tail -3 || true
  echo "W14_RESTORE rc=$rc $(date -u +%Y-%m-%dT%H:%M:%SZ) log=$P/logs/w14_restore_r278.log"
}
trap w14_restore EXIT

mkdir -p $P/logs $P/out $P/out/canary
echo "R278_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG graph=$GRAPH serve_md5=$SVMD5 builder_md5=$(md5sum $S/p278_fix_build.py | cut -d' ' -f1) canary_md5=$(md5sum $S/p278_canary.py | cut -d' ' -f1) disc_md5=$(md5sum $S/p274_mkg_disc.py | cut -d' ' -f1)"

echo "=== [r278] build the fix overlay from the image's OWN mx_kv module ==="
rm -rf $OV; mkdir -p $OV
docker run --rm -v $OV:/ov --entrypoint bash "$IMG" \
  -c 'cp -a /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/mx_kv/. /ov/' \
  || { echo "R278_OVERLAY_COPY_FAIL"; exit 3; }
# the copy must carry the r269 page fix (the exact bytes the mkg legs ran)
TRMD5=$(md5sum $OV/triton_mx_decode.py | cut -d' ' -f1)
case "$TRMD5" in
  e33aa7b7*) echo "R278_TRITON_MD5_OK $TRMD5 (r269-fixed bytes, pre-edit)" ;;
  *) echo "R278_REFUSED (overlay triton_mx_decode md5 $TRMD5 != e33aa7b7)"; exit 3 ;;
esac
BUILDOUT=$(python3 $S/p278_fix_build.py $OV 2>&1) || {
  echo "$BUILDOUT"; echo "R278_FIX_BUILD_FAIL (builder exited nonzero)"; exit 3; }
echo "$BUILDOUT" | grep -q '^P278_FIX_BUILD_OK' || {
  echo "$BUILDOUT"; echo "R278_FIX_BUILD_FAIL (no OK line)"; exit 3; }
echo "$BUILDOUT" | grep '^P278_FIX_BUILD_OK'
NEWTRI=$(md5sum $OV/triton_mx_decode.py | cut -d' ' -f1)
case "$NEWTRI" in
  e33aa7b7*) echo "R278_FIX_BUILD_FAIL (triton md5 unchanged -- edits did not land)"; exit 3 ;;
  *) echo "R278_OVERLAY_OK pre_triton=e33aa7b7 post_triton=$NEWTRI" ;;
esac

echo "=== [r278] in-image harness smoke: the canary byte chain, pre-canary $(date +%H:%M:%S) ==="
# The smoke runs the canary's OWN build_pool/ref_attn on the real device
# WITHOUT launching any Triton kernel: a smoke FAIL = the HARNESS is
# wrong (device flow, slot layout, decode boundaries), a canary FAIL =
# the KERNEL math is wrong. The first rig run proved the class -- the
# canary crashed at a CPU-cache/xpu-index scatter before any kernel
# was reached; the ladder now separates the two failure families.
docker rm -f r278-smoke >/dev/null 2>&1 || true
docker run --rm --name r278-smoke \
  --device /dev/dri --group-add video \
  -e ZES_ENABLE_SYSMAN=1 -e DISABLE_VECLIB=1 \
  -e LD_LIBRARY_PATH=/opt/venv/lib:/opt/venv/lib/python3.12/site-packages/torch/lib \
  -v "$OV":/ov:ro -v "$S":/ship:ro -v "$P/out/canary":/out \
  --entrypoint /bin/bash \
  $IMG -c "/opt/venv/bin/python /ship/p278_smoke.py /ov /out" \
  > $P/logs/smoke.out 2>&1
SRC=$?
grep -E "^\[smoke\]|^P278_SMOKE|^FAIL" $P/logs/smoke.out || true
[ $SRC -eq 0 ] || { echo "R278_SMOKE_FAIL rc=$SRC (rig untouched; bank at $P/out/canary)"; exit 5; }
grep -q '^P278_SMOKE_OK' $P/logs/smoke.out || { echo "R278_SMOKE_FAIL (no OK line)"; exit 5; }

echo "=== [r278] the offline floor-oracle canary (W14 untouched) $(date +%H:%M:%S) ==="
docker rm -f r278-canary >/dev/null 2>&1 || true
docker run --rm --name r278-canary \
  --device /dev/dri --group-add video \
  -e ZES_ENABLE_SYSMAN=1 -e DISABLE_VECLIB=1 \
  -e LD_LIBRARY_PATH=/opt/venv/lib:/opt/venv/lib/python3.12/site-packages/torch/lib \
  -v "$OV":/ov:ro -v "$S":/ship:ro -v "$P/out/canary":/out \
  --entrypoint /bin/bash \
  $IMG -c "/opt/venv/bin/python /ship/p278_canary.py /ov /out" \
  > $P/logs/canary.out 2>&1
CRC=$?
grep -E "^\[p278\]|^P278_CANARY" $P/logs/canary.out || true
[ $CRC -eq 0 ] || { echo "R278_CANARY_FAIL rc=$CRC (rig untouched; bank at $P/out/canary)"; exit 5; }
grep -q '^P278_CANARY_OK' $P/logs/canary.out || { echo "R278_CANARY_FAIL (no OK line)"; exit 5; }

echo "=== [r278] W14 quiesce $(date +%H:%M:%S) ==="
docker stop radiance-test >/dev/null 2>&1 || true
Q=0
while [ $Q -lt 90 ]; do
  ss -tln 2>/dev/null | grep -q ':8000 ' || break
  sleep 2; Q=$((Q+1))
done
ss -tln 2>/dev/null | grep -q ':8000 ' && echo "R278_WARN_PORT8000_STILL_HELD"
sleep 5

docker rm -f $CNAME >/dev/null 2>&1 || true

echo "=== [r278] boot mkg posture (k8v4, g3 skin, graph=$GRAPH) + fix overlay $(date +%H:%M:%S) ==="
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
  echo "R278_BOOT_FAIL (no serve line after $((B*2))s)"; tail -20 $P/logs/boot.out; exit 3
fi

echo "=== [r278] health poll (identity-verified) ==="
H=0; HEALTH=""
while [ $H -lt 1500 ]; do
  M=$(curl -s --max-time 3 http://127.0.0.1:8000/v1/models 2>/dev/null || true)
  echo "$M" | grep -q "gemma4-31b" && { HEALTH="$M"; break; }
  sleep 3; H=$((H+1))
done
[ -n "$HEALTH" ] || { echo "R278_HEALTH_FAIL (no gemma4-31b identity after $((H*3))s)"; exit 4; }
echo "HEALTH_OK_r278 $(date -u +%H:%M:%SZ) (identity-verified)"

echo "=== [r278] the fix-gate disc (the r274 disc, byte-exact) ==="
python3 $S/p274_mkg_disc.py $P/out/disc.json --host 127.0.0.1:8000 > $P/out/disc.out 2>&1
DRC=$?
cat $P/out/disc.out

echo "=== [r278] bank: serve.log + verdict ==="
docker cp $CNAME:/root/serve_full.log $P/out/serve.log >/dev/null 2>&1 || echo "R278_SERVE_LOG_MISSING"
docker rm -f $CNAME >/dev/null 2>&1
NRED=$(grep -E "^P274_MKG_DISC" $P/out/disc.out | sed 's/.* red=//' | cut -d' ' -f1)
CAN=$(grep -c '^P278_CANARY_OK' $P/logs/canary.out 2>/dev/null || true)
SMK=$(grep -c '^P278_SMOKE_OK' $P/logs/smoke.out 2>/dev/null || true)
echo "R278_VERDICT red=${NRED:-NA} smoke_ok=$SMK canary_ok=$CAN pre_triton=e33aa7b7 post_triton=$NEWTRI join_rc=NA -- red=0 = the fix holds on the mkg disc face; bank + the Law-11 next rungs (in-tree landing -> m8g/m4g/mkg + lmc battery -> CERT_CUT_ALLOWED)"
echo "R278_DONE rc=$DRC $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit 0
