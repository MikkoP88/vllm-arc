#!/bin/bash
# r300_build_cert32.sh -- P6.49 cert32 CANDIDATE (run on the rig):
# vllm-arc:v0.30.0-b70-cert32 = the cert31 + the TWO-file vllm_gaudi
# delta of the 39302ee1 content commit (PR #260): the r299 fp8-KV
# continuation override (patches/fp8_cont.py NEW + platform.py with
# the ARC_FP8_CONT=1 routing hunks ONLY).
# Seed (r296/r297/r298, banked): the fp8-KV lanes' prefill quadratic
# b = 2.69-2.92e-9 s/token^2 is 2x the MX lanes' class (1.47-1.53e-9);
# r298 closed the mechanism -- fp8_e4m3 KV runs the STANDARD
# FlashAttention backend on a paged fp8 pool and the whole 2x is the
# IN-KERNEL fp8 dtype path (conversion-bound; no native FP8 dot on
# Xe2). The fix: an opt-in continuation override -- the subclass
# dequant-gathers the cached paged-fp8 prefix via the engine's own
# view chain into a fp16 workspace (descales applied OUT of kernel via
# the rank-safe _descale forms), concatenates the raw live chunk, and
# runs the dense-varlen flash in the r298 byte-exact form; the first
# chunk skips the pool read; decode and every non-continuation call
# inherit the wheel untouched; platform.py routes fp8/fp8_e4m3 to it
# ONLY under ARC_FP8_CONT=1 (default = pristine wheel routing =
# cert31 behavior byte-for-byte). Validated by the r299 fast-cycle leg
# (banked results/2026-12-01-p649-r299-fp8cont): GREEN on TWO
# independent boots -- TTFT gain -23.3%/-23.6% at 131072 (projected
# band -20..-27% per the r298 1.9x flash-stage bound), b 2.9184e-9 ->
# 1.614/1.632e-9 (ratio 0.553/0.559), linear term preserved, and the
# codeword corruption face proves BOTH override data paths (the
# cached-prefix dequant-gather + the final chunk's live rows). The
# three-launch arc banked its laws: the rank-strict in-place descale
# crash (out-of-kernel mul_ requires the joint broadcast to match
# self's shape INCLUDING rank), the vllm-plugin logger tree (house
# form init_logger("vllm.platforms.arc") -- a bare init_logger(__name__)
# is a top-level logger OUTSIDE the configured vllm tree and silently
# drops INFO), the literal-semicolon ${...:+...;} docker-cp trap, and
# the probe-budget law (qwen3.8's think block needs max_tokens 256).
# The landed bytes are BYTE-IDENTICAL to the rig-validated overlay
# (the launch-5 shipped.md5 records fp8_cont.py 44f81664be1a5b18ce396c67498ab0bc
# + platform.py c92d5dc2d8212f29342364b9b6120604 -- the exact md5s
# below), so this image = exactly the validated runtime.
# Wheel half unchanged (inherited from cert29/cert30/cert31: build34
# arc7mx, page-128 admission; installed .so md5s re-asserted in-image
# here). FORK_SHA must be passed explicitly (cert-release-sequence law:
# manifest fork_sha = the content commit = the PR #260 squash merge).
# e6d87de9 (cert31) is refused -- it is the BASE image's content, not
# this delta. 39a915b7 (the r298 PR #259 merge) is refused -- the bank
# is evidence, not the landing.
# Ship step (separate ssh call, md5-verified both sides) stages the
# two delta files at /root/build/cert32stage_r300 BEFORE this runner
# (tools/ar/r300_ship_cert32.sh):
#   fp8_cont.py  44f81664be1a5b18ce396c67498ab0bc
#   platform.py  c92d5dc2d8212f29342364b9b6120604
set -euo pipefail
R=/root/build
CTX=$R/cert32ctx_r300
STAGE=$R/cert32stage_r300
IMG=vllm-arc:v0.30.0-b70-cert32
BASE=vllm-arc:v0.30.0-b70-cert31
FORK_SHA=${1:?usage: r300_build_cert32.sh <FORK_SHA>}
FMD5=44f81664be1a5b18ce396c67498ab0bc
PMD5=c92d5dc2d8212f29342364b9b6120604
CERT31_SHA=e6d87de957b6d6c0eb8d942123b7ac6da619a308
EXPECT_SHA=39302ee15879b9b2a3c9ab860a22277f82cb751f
REFUSED_R298=39a915b7

[ "$FORK_SHA" != "$CERT31_SHA" ] \
  || { echo "R300_REFUSED_CERT31_SHA (e6d87de9 is the base image's content, not this delta)"; exit 1; }
[ "$FORK_SHA" != "$REFUSED_R298" ] \
  || { echo "R300_REFUSED_R298_SHA (39a915b7 is the r298 bank/probe merge -- evidence, not the landing)"; exit 1; }
[ "$FORK_SHA" = "$EXPECT_SHA" ] \
  || { echo "R300_REFUSED_UNEXPECTED_SHA (expected the PR #260 content commit 39302ee1)"; exit 1; }

# --- base image refuses: cert31 built on the e6d87de9 content commit ---
docker image inspect "$BASE" >/dev/null 2>&1 \
  || { echo "R300_NO_BASE (cert31)"; exit 1; }
MFB=$(docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'grep -o "cert31_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1')
[ "$MFB" = "cert31_fork_sha=$CERT31_SHA" ] \
  || { echo "R300_BASE_STALE ($MFB -- need cert31 built on e6d87de9)"; exit 1; }
if docker image inspect "$IMG" >/dev/null 2>&1; then
  MFOLD=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
    'grep -o "cert32_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1' 2>/dev/null) || MFOLD=""
  case "$MFOLD" in
    "cert32_fork_sha=$FORK_SHA")
      echo "R300_ALREADY_BUILT ($MFOLD) -- rebuilding the same content commit" ;;
    "")
      echo "R300_PRIOR_TAG_UNMARKED -- refusing to move an unknown image"; exit 1 ;;
    *)
      echo "R300_UNEXPECTED_CERT32_TAG ($MFOLD) -- refusing"; exit 1 ;;
  esac
fi

# --- evidence refuses (banked on the rig): the r299 GREEN leg ---
LOG=$R/p647/r299_fp8cont/logs/launch.log
grep -q "^R299_VERDICT act=1 codeword=1 faces=4/4.*green=1" "$LOG" 2>/dev/null \
  || { echo "R300_NO_GREEN_EVIDENCE (the r299 launch-5 verdict line)"; exit 1; }
grep -q "^R299_DONE rc=0" "$LOG" 2>/dev/null \
  || { echo "R300_NO_DONE_EVIDENCE (the r299 leg close)"; exit 1; }
grep -q "^W14_RESTORE rc=0" "$LOG" 2>/dev/null \
  || { echo "R300_NO_RESTORE_EVIDENCE (the r299 close-out)"; exit 1; }
echo "R300_EVIDENCE_OK (r299 launch-5 GREEN: act=1 codeword both-paths 4/4 faces, W14 restored)"

# --- staged delta refuses ---
[ -f "$STAGE/fp8_cont.py" ] \
  || { echo "R300_NO_STAGED_FILE fp8_cont.py (run the ship step)"; exit 1; }
[ -f "$STAGE/platform.py" ] \
  || { echo "R300_NO_STAGED_FILE platform.py (run the ship step)"; exit 1; }
GOT=$(md5sum "$STAGE/fp8_cont.py" | cut -d" " -f1)
[ "$GOT" = "$FMD5" ] \
  || { echo "R300_MD5_MISMATCH fp8_cont.py $GOT != $FMD5"; exit 1; }
GOT=$(md5sum "$STAGE/platform.py" | cut -d" " -f1)
[ "$GOT" = "$PMD5" ] \
  || { echo "R300_MD5_MISMATCH platform.py $GOT != $PMD5"; exit 1; }
echo "R300_STAGE_OK both delta files md5-verified (the r299 override bytes)"

rm -rf "$CTX"
mkdir -p "$CTX"
cp "$STAGE/fp8_cont.py" "$CTX/"
cp "$STAGE/platform.py" "$CTX/"
cat > "$CTX/Dockerfile" <<DOCKERFILE_EOF
# SPDX-License-Identifier: Apache-2.0
# Dockerfile.cert32 (r300) -- P6.49 cert32 candidate: cert31 + the
# TWO-file vllm_gaudi delta of the \${FORK_SHA} content commit (PR
# #260) = the r299 fp8-KV continuation override: patches/fp8_cont.py
# (NEW: Fp8ContAttentionBackend/Fp8ContAttentionImpl subclassing the
# wheel FlashAttention backend; gates on the r298-proven continuation
# shape, dequant-gathers the cached paged-fp8 prefix into fp16 via the
# engine's own view chain, applies the rank-safe _descale forms OUT
# of kernel, concatenates the raw live chunk, dense-varlen flash
# fa_version=2; first chunk skips the pool read; decode + all
# non-continuation calls inherit the wheel) and platform.py (the
# ARC_FP8_CONT=1 routing hunks ONLY -- default = pristine wheel
# routing, byte-for-byte cert31 behavior). Validated r299 (banked
# results/2026-12-01-p649-r299-fp8cont): GREEN on two independent
# boots, TTFT gain -23.3%/-23.6% at 131072, b ratio 0.553/0.559,
# codeword both data paths OK. Landed bytes BYTE-IDENTICAL to the
# rig-validated overlay (the launch-5 shipped.md5), so this image =
# exactly the validated runtime. fp8_cont.py md5 \${FMD5} +
# platform.py md5 \${PMD5} asserted in-image; wheel + .so pins
# inherited from the cert29/cert30/cert31 builds and re-asserted here.
FROM vllm-arc:v0.30.0-b70-cert31

ARG FORK_SHA=unknown
ARG BUILT=unknown
ARG FMD5=unknown
ARG PMD5=unknown

COPY fp8_cont.py platform.py /tmp/vg/

RUN set -euxo pipefail; \\
    SP=/opt/venv/lib/python3.12/site-packages; \\
    cp /tmp/vg/fp8_cont.py \$SP/vllm_gaudi/xpu/patches/fp8_cont.py; \\
    cp /tmp/vg/platform.py \$SP/vllm_gaudi/xpu/platform.py; \\
    rm -rf /tmp/vg; \\
    find \$SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + || true; \\
    export LD_LIBRARY_PATH=/opt/venv/lib:\$SP/torch/lib; \\
    /opt/venv/bin/python -c \\
      "import hashlib, inspect, os, pathlib;\\
       os.environ.pop('ARC_FP8_CONT', None);\\
       import vllm_gaudi.xpu.patches.fp8_cont as fc;\\
       import vllm_gaudi.xpu.platform as pf;\\
       import vllm_xpu_kernels;\\
       fsrc = inspect.getsource(fc);\\
       psrc = inspect.getsource(pf);\\
       assert fsrc.count('_descale') == 6, 'r299: the rank-safe descale helper + callsites';\\
       assert fsrc.count('vllm.platforms.arc') == 2, 'r299: the logger-tree law (code + comment)';\\
       assert fsrc.count('init_logger(') == 2, 'r299: logger init + the house-convention comment';\\
       assert fsrc.count('fa_version=2') == 2, 'r299: the r298 byte-exact flash form';\\
       assert fsrc.count('cached_len == 0') == 2, 'r299: the first-chunk fast path';\\
       assert fsrc.count('Fp8ContAttentionBackend') == 1, 'r299: the backend class';\\
       assert fsrc.count('xpu_ops.flash_attn_varlen_func') == 1, 'r299: one dense-varlen call';\\
       assert psrc.count('_FP8_CONT_DTYPES') == 2, 'r299: dtype tuple + routing gate';\\
       assert psrc.count('_FP8_CONT_BACKEND_PATH') == 2, 'r299: the backend path string';\\
       assert psrc.count('ARC_FP8_CONT') == 3, 'r299: the opt-in env gate';\\
       assert psrc.count('Fp8ContAttentionBackend') == 1, 'r299: one routing reference';\\
       fmd5 = hashlib.md5(pathlib.Path(fc.__file__).read_bytes()).hexdigest();\\
       assert fmd5 == '\${FMD5}', 'fp8_cont.py bytes ' + fmd5;\\
       pmd5 = hashlib.md5(pathlib.Path(pf.__file__).read_bytes()).hexdigest();\\
       assert pmd5 == '\${PMD5}', 'platform.py bytes ' + pmd5;\\
       vp = pathlib.Path(vllm_xpu_kernels.__file__).parent;\\
       md5 = lambda nm: hashlib.md5((vp / nm).read_bytes()).hexdigest();\\
       assert md5('libattn_kernels_xe_2.so') == 'c20ca75550f29513a0f73b70ebb1243a', 'build34 libattn pin (inherited)';\\
       assert md5('_vllm_fa2_C.abi3.so') == '046e915ebce0eb33a37832377f8c2aed', 'build34 fa2 stub pin (inherited)';\\
       mqa = sorted(vp.rglob('libmqa_logits*.so'));\\
       assert mqa and hashlib.md5(mqa[0].read_bytes()).hexdigest() == '190e261edc79b3b497d8d8e801e65757', 'libmqa pin (inherited)';\\
       print('CERT32_DELTA_LIVE asserts OK fp8_cont.py', fmd5, 'platform.py', pmd5)"; \\
    { cat /etc/vllm-arc/IMAGE_MANIFEST; \\
      echo "cert32=P6.49 -- the cert31 + the TWO-file vllm_gaudi delta of the \${FORK_SHA} content commit (PR #260): the r299 fp8-KV continuation override (patches/fp8_cont.py NEW + platform.py ARC_FP8_CONT=1 routing hunks). Seed r296/r298 (banked): the fp8-KV prefill quadratic b=2.69-2.92e-9 is 2x the MX class, ALL of it the in-kernel fp8 dtype path of the paged-fp8 flash walk (conversion-bound, no native FP8 dot on Xe2). Fix: the opt-in override -- dequant-gather the cached paged-fp8 prefix into a fp16 workspace (rank-safe out-of-kernel _descale), concat the raw live chunk, dense-varlen flash fa_version=2; first chunk skips the pool read; decode + non-continuation calls inherit the wheel; platform routes fp8 ONLY under ARC_FP8_CONT=1 (default = pristine wheel routing = cert31 behavior byte-for-byte). Validated r299 (banked results/2026-12-01-p649-r299-fp8cont, PR #260): GREEN on two independent boots -- TTFT gain -23.3%/-23.6% at 131072 (projected -20..-27%), b 2.9184e-9 -> 1.614/1.632e-9 (ratio 0.553/0.559), linear term preserved, codeword corruption face proves BOTH data paths (cached-prefix dequant-gather + final-chunk live rows). Landed bytes BYTE-IDENTICAL to the rig-validated overlay (launch-5 shipped.md5). fp8_cont.py \${FMD5}, platform.py \${PMD5}, wheel + .so pins inherited from cert29/cert30/cert31."; \\
      echo "cert32_fork_sha=\${FORK_SHA}"; \\
      echo "cert32_built=\${BUILT}"; \\
      echo "cert32_built_by=r300"; \\
    } > /etc/vllm-arc/IMAGE_MANIFEST.p649; \\
    mv /etc/vllm-arc/IMAGE_MANIFEST.p649 /etc/vllm-arc/IMAGE_MANIFEST; \\
    cat /etc/vllm-arc/IMAGE_MANIFEST
DOCKERFILE_EOF

BUILT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
echo "=== [r300] building $IMG FORK_SHA=$FORK_SHA BUILT=$BUILT ==="
docker build \
  --build-arg FORK_SHA="$FORK_SHA" \
  --build-arg BUILT="$BUILT" \
  --build-arg FMD5="$FMD5" \
  --build-arg PMD5="$PMD5" \
  -t "$IMG" \
  "$CTX"
echo "R300_CERT32_BUILT $(date -u +%Y-%m-%dT%H:%M:%SZ)"
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'tail -4 /etc/vllm-arc/IMAGE_MANIFEST'
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'cat /etc/vllm-arc/IMAGE_MANIFEST' | grep -q "^cert32_fork_sha=$FORK_SHA\$" \
  || { echo "R300_MANIFEST_FORK_SHA_MISMATCH"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  "md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/fp8_cont.py /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/platform.py" > $CTX/installed_md5.txt
grep -q "$FMD5" $CTX/installed_md5.txt \
  || { echo "R300_INSTALLED_BYTES_MISMATCH (fp8_cont)"; exit 1; }
grep -q "$PMD5" $CTX/installed_md5.txt \
  || { echo "R300_INSTALLED_BYTES_MISMATCH (platform)"; exit 1; }
echo "R300_IMAGE_OK $IMG cert32_fork_sha=$FORK_SHA"
echo "R300_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) -- candidate cut; NEXT: the cert32 battery (m8g/m4g/mkg + lmc + ctrl + the qwen MX lanes + the fp8cont validation cell) then R264_CERT_PRECONDITION"
