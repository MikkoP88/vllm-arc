#!/bin/bash
# r279_build_cert31.sh -- P6.47 cert31 CANDIDATE (run on the rig):
# vllm-arc:v0.30.0-b70-cert31 = the cert30 + the TWO-file vllm_gaudi
# delta of the e6d87de9 content commit (PR #217): the r278
# windowed-Triton fix in mx_kv/ (triton_mx_decode.py + engine.py).
# Seed (r277, banked results/2026-11-29-p647-r277-prefill): the
# NATIVE windowed decode kernel births nan from ALL-FINITE inputs
# (content-dependent; 530/530 births lane=nat, 0 on the r269-fixed
# Triton base, which carried no window surface -- the P-C2 hard
# fork's own stated reason for native-only routing; twin control pins
# QUERY x KERNEL content; prefill exonerated end-to-end). The fix:
# the Triton base gains the window surface (WINDOW constexpr on the
# solo/v2/v3 kernels only; the solo walk starts at max(seq_len-W, 0);
# the v2/v3 splits clamp split_start to the floor after split_end --
# below-floor splits park empty via the existing guard + lse=-inf,
# the straddling split starts AT the floor, disjoint coverage of
# [floor, seq_len); W >= seq_len = clamp no-op = the certified bytes;
# window law = flash's own, keys [seq_len-W, seq_len) attend) and BOTH
# windowed engine sites reroute to mx_decode with sliding_window= (the
# _decode_attention solo branch + the synth eager-continuation branch;
# the per-call native-windowed-raises guard goes with the lane; the
# env-dormant verify-batch native site untouched, spec-off on gemma).
# Validated by the r278 only-delta A/B (banked
# results/2026-11-29-p647-r278-fix, PR #216): same cert30 image, same
# byte-exact r274 disc, same mkg posture -- red=5 -> red=0, 8/8 cells
# CLEAN, lp_nan=0 everywhere, T5 stability identical; the offline
# ladder green below the engine (harness smoke n_fail=0 + floor-oracle
# canary 22 faces: wide d~1e-8 vs the fp64 window-masked reference,
# ident d=0.0 bitwise = the certified bytes, expand d=0.0 = the
# stride-0 law holds on the Triton lane). The landed bytes are
# BYTE-IDENTICAL to the rig-validated overlay, so this image =
# exactly the validated runtime (triton d02d703e + engine 59ceed49).
# Wheel half unchanged (inherited from cert29/cert30: build34 arc7mx,
# page-128 admission; installed .so md5s re-asserted in-image here).
# FORK_SHA must be passed explicitly (cert-release-sequence law:
# manifest fork_sha = the content commit = the PR #217 squash merge).
# 906e8326 (cert30) is refused -- it is the BASE image, not this
# delta. af62cedd (the r278 bank commit) is refused -- the bank is
# evidence, not the landing.
# Ship step (separate ssh call, md5-verified both sides) stages the
# two delta files at /root/build/cert31stage_r279 BEFORE this runner
# (tools/ar/r279_ship_cert31.sh):
#   triton_mx_decode.py  d02d703edff96f79a4671b0e639bb5c5
#   engine.py            59ceed4965d156f36bca5ab65d28cc90
set -euo pipefail
R=/root/build
CTX=$R/cert31ctx_r279
STAGE=$R/cert31stage_r279
IMG=vllm-arc:v0.30.0-b70-cert31
BASE=vllm-arc:v0.30.0-b70-cert30
FORK_SHA=${1:?usage: r279_build_cert31.sh <FORK_SHA>}
TMD5=d02d703edff96f79a4671b0e639bb5c5
EMD5=59ceed4965d156f36bca5ab65d28cc90
CERT30_SHA=906e8326661a447d1c0cec49575aad3249912f49
EXPECT_SHA=e6d87de957b6d6c0eb8d942123b7ac6da619a308
REFUSED_BANK=af62cedd

[ "$FORK_SHA" != "$CERT30_SHA" ] \
  || { echo "R279_REFUSED_CERT30_SHA (906e8326 is the base image, not this delta)"; exit 1; }
[ "$FORK_SHA" != "$REFUSED_BANK" ] \
  || { echo "R279_REFUSED_BANK_SHA (af62cedd is the r278 bank commit -- the bank is evidence, not the landing)"; exit 1; }
[ "$FORK_SHA" = "$EXPECT_SHA" ] \
  || { echo "R279_REFUSED_UNEXPECTED_SHA (expected the PR #217 content commit e6d87de9)"; exit 1; }

# --- base image refuses: cert30 with the PR #188 content commit ---
docker image inspect "$BASE" >/dev/null 2>&1 \
  || { echo "R279_NO_BASE (cert30)"; exit 1; }
MFB=$(docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'grep -o "cert30_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1')
[ "$MFB" = "cert30_fork_sha=$CERT30_SHA" ] \
  || { echo "R279_BASE_STALE ($MFB -- need cert30 built on 906e8326)"; exit 1; }
if docker image inspect "$IMG" >/dev/null 2>&1; then
  MFOLD=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
    'grep -o "cert31_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1' 2>/dev/null) || MFOLD=""
  case "$MFOLD" in
    "cert31_fork_sha=$FORK_SHA")
      echo "R279_ALREADY_BUILT ($MFOLD) -- rebuilding the same content commit" ;;
    "")
      echo "R279_PRIOR_TAG_UNMARKED -- refusing to move an unknown image"; exit 1 ;;
    *)
      echo "R279_UNEXPECTED_CERT31_TAG ($MFOLD) -- refusing"; exit 1 ;;
  esac
fi

# --- evidence refuses (banked on the rig): seed + fix A/B + ladder ---
LOG=$R/p647/r278_fix/logs/launch.log
grep -q "^R277_DONE rc=0" "$R/p647/r277_prefill/logs/launch.log" 2>/dev/null \
  || { echo "R279_NO_SEED_EVIDENCE (r277 prefill-oracle leg)"; exit 1; }
grep -q "^P278_SMOKE_OK n_fail=0" "$LOG" 2>/dev/null \
  || { echo "R279_NO_SMOKE_EVIDENCE (the r278 harness smoke)"; exit 1; }
grep -q "^P278_CANARY_OK n_faces=22" "$LOG" 2>/dev/null \
  || { echo "R279_NO_CANARY_EVIDENCE (the r278 floor-oracle)"; exit 1; }
grep -q "^P274_MKG_DISC cells=8 red=0 t0_clean=True" "$LOG" 2>/dev/null \
  || { echo "R279_NO_DISC_EVIDENCE (the r278 fix gate)"; exit 1; }
grep -q "^R278_VERDICT red=0 smoke_ok=1 canary_ok=1" "$LOG" 2>/dev/null \
  || { echo "R279_NO_VERDICT_EVIDENCE (the r278 verdict arms line)"; exit 1; }
grep -q "^R278_DONE rc=0" "$LOG" 2>/dev/null \
  || { echo "R279_NO_FIX_EVIDENCE (the r278 fix leg)"; exit 1; }
grep -q "^W14_RESTORE rc=0" "$LOG" 2>/dev/null \
  || { echo "R279_NO_RESTORE_EVIDENCE (the r278 close-out)"; exit 1; }
echo "R279_EVIDENCE_OK (r277 seed + r278 fix A/B red=5 -> red=0 + the offline ladder)"

# --- staged delta refuses ---
[ -f "$STAGE/triton_mx_decode.py" ] \
  || { echo "R279_NO_STAGED_FILE triton_mx_decode.py (run the ship step)"; exit 1; }
[ -f "$STAGE/engine.py" ] \
  || { echo "R279_NO_STAGED_FILE engine.py (run the ship step)"; exit 1; }
GOT=$(md5sum "$STAGE/triton_mx_decode.py" | cut -d" " -f1)
[ "$GOT" = "$TMD5" ] \
  || { echo "R279_MD5_MISMATCH triton_mx_decode.py $GOT != $TMD5"; exit 1; }
GOT=$(md5sum "$STAGE/engine.py" | cut -d" " -f1)
[ "$GOT" = "$EMD5" ] \
  || { echo "R279_MD5_MISMATCH engine.py $GOT != $EMD5"; exit 1; }
echo "R279_STAGE_OK both delta files md5-verified (the r278 fix bytes)"

rm -rf "$CTX"
mkdir -p "$CTX"
cp "$STAGE/triton_mx_decode.py" "$CTX/"
cp "$STAGE/engine.py" "$CTX/"
cat > "$CTX/Dockerfile" <<DOCKERFILE_EOF
# SPDX-License-Identifier: Apache-2.0
# Dockerfile.cert31 (r279) -- P6.47 cert31 candidate: cert30 + the
# TWO-file vllm_gaudi delta of the \${FORK_SHA} content commit (PR
# #217) = the r278 windowed-Triton fix in mx_kv/: the Triton base
# gains the window surface (WINDOW constexpr on solo/v2/v3 only; solo
# walk starts at max(seq_len-W, 0); v2/v3 splits clamp split_start to
# the floor after split_end -- below-floor splits park empty via the
# existing guard, the straddling split starts AT the floor, W >=
# seq_len = clamp no-op) and BOTH windowed engine sites reroute to
# mx_decode with sliding_window= (the native windowed kernel that
# births nan from all-finite inputs -- the r277 bank's seed -- is no
# longer reachable from the engine's windowed paths). Validated r278
# (banked results/2026-11-29-p647-r278-fix): only-delta A/B, mkg disc
# red=5 -> red=0, 8/8 cells CLEAN, offline ladder green (harness smoke
# + floor-oracle 22 faces). Landed bytes BYTE-IDENTICAL to the
# validated overlay, so this image = exactly the validated runtime.
# triton_mx_decode.py md5 \${TMD5} + engine.py md5 \${EMD5} asserted
# in-image; wheel + .so pins inherited from the cert29/cert30 builds
# and re-asserted here.
FROM vllm-arc:v0.30.0-b70-cert30

ARG FORK_SHA=unknown
ARG BUILT=unknown
ARG TMD5=unknown
ARG EMD5=unknown

COPY triton_mx_decode.py engine.py /tmp/vg/

RUN set -euxo pipefail; \\
    SP=/opt/venv/lib/python3.12/site-packages; \\
    cp /tmp/vg/triton_mx_decode.py \$SP/vllm_gaudi/xpu/patches/mx_kv/triton_mx_decode.py; \\
    cp /tmp/vg/engine.py \$SP/vllm_gaudi/xpu/patches/mx_kv/engine.py; \\
    rm -rf /tmp/vg; \\
    find \$SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + || true; \\
    export LD_LIBRARY_PATH=/opt/venv/lib:\$SP/torch/lib; \\
    /opt/venv/bin/python -c \\
      "import hashlib, inspect, os, pathlib;\\
       os.environ.pop('ARC_MXKV_NATIVE', None);\\
       import vllm_gaudi.xpu.patches.mx_kv.triton_mx_decode as t;\\
       import vllm_gaudi.xpu.patches.mx_kv.engine as e;\\
       import vllm_xpu_kernels;\\
       tsrc = inspect.getsource(t);\\
       esrc = inspect.getsource(e);\\
       assert tsrc.count('WINDOW: tl.constexpr') == 3, 'r278: three kernel WINDOWs';\\
       assert tsrc.count('tl.maximum(split_start, seq_len - WINDOW)') == 2, 'r278: v2+v3 floor clamps';\\
       assert tsrc.count('_start = tl.maximum(seq_len - WINDOW, 0)') == 1, 'r278: solo floor';\\
       assert tsrc.count('window: int = 0,') == 2, 'r278: wrapper sigs';\\
       assert tsrc.count('int(sliding_window or 0)') == 2, 'r278: entry threading';\\
       assert esrc.count('sliding_window=self.sliding_window') == 3, 'r278: three window passes';\\
       assert esrc.count('out = mx_decode_native(') == 1, 'r278: only the verify path stays native';\\
       tmd5 = hashlib.md5(pathlib.Path(t.__file__).read_bytes()).hexdigest();\\
       assert tmd5 == '\${TMD5}', 'triton_mx_decode.py bytes ' + tmd5;\\
       emd5 = hashlib.md5(pathlib.Path(e.__file__).read_bytes()).hexdigest();\\
       assert emd5 == '\${EMD5}', 'engine.py bytes ' + emd5;\\
       vp = pathlib.Path(vllm_xpu_kernels.__file__).parent;\\
       md5 = lambda nm: hashlib.md5((vp / nm).read_bytes()).hexdigest();\\
       assert md5('libattn_kernels_xe_2.so') == 'c20ca75550f29513a0f73b70ebb1243a', 'build34 libattn pin (inherited)';\\
       assert md5('_vllm_fa2_C.abi3.so') == '046e915ebce0eb33a37832377f8c2aed', 'build34 fa2 stub pin (inherited)';\\
       mqa = sorted(vp.rglob('libmqa_logits*.so'));\\
       assert mqa and hashlib.md5(mqa[0].read_bytes()).hexdigest() == '190e261edc79b3b497d8d8e801e65757', 'libmqa pin (inherited)';\\
       print('CERT31_DELTA_LIVE asserts OK triton_mx_decode.py', tmd5, 'engine.py', emd5)"; \\
    { cat /etc/vllm-arc/IMAGE_MANIFEST; \\
      echo "cert31=P6.47 -- the cert30 + the TWO-file vllm_gaudi delta of the \${FORK_SHA} content commit (PR #217): the r278 windowed-Triton fix (mx_kv/triton_mx_decode.py + mx_kv/engine.py). Seed r277 (banked results/2026-11-29-p647-r277-prefill): the NATIVE windowed decode kernel births nan from ALL-FINITE inputs (content-dependent; 530/530 births lane=nat, 0 on the r269-fixed Triton base which carried no window surface; the twin control pins QUERY x KERNEL content; prefill exonerated end-to-end). Fix: the Triton base gains the window surface (WINDOW constexpr on solo/v2/v3 only; solo walk starts at max(seq_len-W, 0); v2/v3 splits clamp split_start to the floor after split_end -- below-floor splits park empty, the straddling split starts AT the floor, W >= seq_len = clamp no-op = the certified bytes; window law = flash's own, keys [seq_len-W, seq_len) attend) and BOTH windowed engine sites reroute to mx_decode with sliding_window= (solo decode branch + synth eager-continuation branch; the per-call native-windowed-raises guard goes with the lane; the env-dormant verify-batch native site untouched, spec-off on gemma). Validated r278 (banked results/2026-11-29-p647-r278-fix, PR #216): only-delta A/B on the same cert30 image/posture/disc -- red=5 -> red=0, 8/8 cells CLEAN, lp_nan=0 everywhere, T5 stability identical; offline ladder green (harness smoke n_fail=0 + floor-oracle 22 faces: wide d~1e-8, ident d=0.0 bitwise, expand d=0.0). Landed bytes BYTE-IDENTICAL to the validated overlay. triton_mx_decode.py \${TMD5}, engine.py \${EMD5}, wheel + .so pins inherited from cert29/cert30."; \\
      echo "cert31_fork_sha=\${FORK_SHA}"; \\
      echo "cert31_built=\${BUILT}"; \\
      echo "cert31_built_by=r279"; \\
    } > /etc/vllm-arc/IMAGE_MANIFEST.p647; \\
    mv /etc/vllm-arc/IMAGE_MANIFEST.p647 /etc/vllm-arc/IMAGE_MANIFEST; \\
    cat /etc/vllm-arc/IMAGE_MANIFEST
DOCKERFILE_EOF

BUILT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
echo "=== [r279] building $IMG FORK_SHA=$FORK_SHA BUILT=$BUILT ==="
docker build \
  --build-arg FORK_SHA="$FORK_SHA" \
  --build-arg BUILT="$BUILT" \
  --build-arg TMD5="$TMD5" \
  --build-arg EMD5="$EMD5" \
  -t "$IMG" \
  "$CTX"
echo "R279_CERT31_BUILT $(date -u +%Y-%m-%dT%H:%M:%SZ)"
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'tail -4 /etc/vllm-arc/IMAGE_MANIFEST'
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'cat /etc/vllm-arc/IMAGE_MANIFEST' | grep -q "^cert31_fork_sha=$FORK_SHA\$" \
  || { echo "R279_MANIFEST_FORK_SHA_MISMATCH"; exit 1; }
for f in triton_mx_decode.py engine.py; do
  docker run --rm --entrypoint /bin/bash "$IMG" -c \
    "md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/mx_kv/$f"
done > $CTX/installed_md5.txt
grep -q "$TMD5" $CTX/installed_md5.txt \
  || { echo "R279_INSTALLED_BYTES_MISMATCH (triton)"; exit 1; }
grep -q "$EMD5" $CTX/installed_md5.txt \
  || { echo "R279_INSTALLED_BYTES_MISMATCH (engine)"; exit 1; }
echo "R279_IMAGE_OK $IMG cert31_fork_sha=$FORK_SHA"
echo "R279_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) -- candidate cut; NEXT: the cert31 battery (m8g/m4g/mkg + lmc) then R264_CERT_PRECONDITION"
