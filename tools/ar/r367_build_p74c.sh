#!/bin/bash
# r367_build_p74c.sh -- P7.4c FUSED-TOPK-candidate image (run on the
# rig): vllm-arc:v0.30.0-b70-p74c = p74b + the 1-file qsa.py overlay of
# the 0c1d9347 content commit (the r366 + r366b landings):
#   - THE R366 KERNEL FIX in vllm_gaudi/xpu/qwen4/ops/qsa.py (the ONLY
#     vllm_gaudi byte that differs from the p74b content commit
#     3b51130d): defect 6b -- the rank axis restructured into three
#     DISJOINT out regions (selected [0, min(vis,cb)) write real block
#     values; EXHAUSTED ranks keep the -1 marker store -- the
#     reference's own `ranks < cb AND ranks < vis` invalid class, final
#     chain bytes at lanes strictly below ec, never touched by tail or
#     fill; only the k >= cb lanes skip, covered exactly by the tail
#     [ec, ec+tc) + the fill [fill_after, WIDTH)) so every out lane is
#     written exactly once and no out-store ordering remains at all;
#     defect 6a -- tl.debug_barrier() after the knockout store inside
#     the block>=0 scalar guard (uniform per program, legal placement),
#     so the -inf knockout is VISIBLE to the next rank's strip load
#     (r365 variant E vs A: the barrier made the census EXACT at every
#     cell and scale);
#   - THE R366b TIE-ORDER docstring paragraph (the oracle run 1
#     finding: the residual adjacent-rank swaps are bit-equal-score
#     ties the device topk's small-k sort network flips -- set-equal
#     selection, unobservable downstream; the qwen4 production
#     geometry bt512/prefill1088 fully bit-exact).
# The fix is PROVEN by the r366 oracle re-run (r366b, evidence
# /root/build/logs/r366_oracle_20261205_225557): GREEN fail_count=0
# tie_benign_rows=8 -- the knockout census EXACT at every cell and
# scale (prefill1088 430977/430977, rows1088 440504/440504, bt512
# 463407/463407, bt16 17255/17255), zero UNWRITTEN, zero GUARD, the
# fill-region junk GONE, all five exhaustion cells green, DET_OK
# same-input byte-identical, FRESH_OK, compile <= 13.97 s (the r362
# minutes class stays closed). This build re-proves the fix's FORM
# against the image's own INSTALLED bytes (the live kernel-form
# assert) + the registration/adapter/config chain (inherited from the
# p74b assert -- the overlay touched only ops/qsa.py, but the assert
# re-proves the package still imports and registers cleanly).
# The serve-side vehicle is UNCHANGED: serve_arc_b70.sh r364
# (e959ac5db16c923b56d3093e46346ac1) whose EXPLICIT ARC_QSA_FUSED=1
# always wins on every family -- the fused-topk re-leg boots with the
# explicit override on the qwen4 candidate posture.
# Overlay follows the r300 staged-delta pattern (md5-verified files
# OVER the installed wheel bytes, __pycache__ purged in-image). This
# is a WORKING CANDIDATE, not a certificate -- law 11: a candidate
# image may exist ungated; the certificate is the cut. No container is
# stopped or started by this script (docker build only; W14
# undisturbed). Ship step (separate ssh call, md5-verified both
# sides) staged the delta tarball + sidecar at /root/build/p74stage_
# r367 BEFORE this runner (tools/ar/r367_ship_p74c.sh).
set -euo pipefail
R=/root/build
CTX=$R/p74cctx_r367
STAGE=$R/p74stage_r367
IMG=vllm-arc:v0.30.0-b70-p74c
BASE=vllm-arc:v0.30.0-b70-p74b
FORK_SHA=0c1d9347b8958f3c8ac2458b44822da20c99e2dd
P74B_SHA=3b51130dda2112bbba3ebec3d7d13c2a4f35fe77
QSA=vllm_gaudi/xpu/qwen4/ops/qsa.py

# --- base image refuses: p74b built on the 3b51130d content commit ---
docker image inspect "$BASE" >/dev/null 2>&1 \
  || { echo "R367_NO_BASE (p74b)"; exit 1; }
MFB=$(docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'grep -o "p74b_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1')
[ "$MFB" = "p74b_fork_sha=$P74B_SHA" ] \
  || { echo "R367_BASE_STALE ($MFB -- need p74b built on 3b51130d)"; exit 1; }
if docker image inspect "$IMG" >/dev/null 2>&1; then
  MFOLD=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
    'grep -o "p74c_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1' 2>/dev/null) || MFOLD=""
  case "$MFOLD" in
    "p74c_fork_sha=$FORK_SHA")
      echo "R367_ALREADY_BUILT ($MFOLD) -- rebuilding the same content commit" ;;
    "")
      echo "R367_PRIOR_TAG_UNMARKED -- refusing to move an unknown image"; exit 1 ;;
    *)
      echo "R367_UNEXPECTED_P74C_TAG ($MFOLD) -- refusing"; exit 1 ;;
  esac
fi

# --- staged delta refuses (the r367 ship step) ---
[ -f "$STAGE/p74c_delta_r367.tar" ] \
  || { echo "R367_NO_STAGED_TARBALL (run the ship step tools/ar/r367_ship_p74c.sh)"; exit 1; }
[ -f "$STAGE/p74c_delta_r367.tar.md5" ] \
  || { echo "R367_NO_STAGED_SIDECAR"; exit 1; }
EXP_MD5=$(cut -d' ' -f1 "$STAGE/p74c_delta_r367.tar.md5")
GOT_MD5=$(md5sum "$STAGE/p74c_delta_r367.tar" | cut -d' ' -f1)
[ "$GOT_MD5" = "$EXP_MD5" ] \
  || { echo "R367_TARBALL_MD5_MISMATCH rig=$GOT_MD5 sidecar=$EXP_MD5"; exit 1; }
echo "R367_STAGE_OK tarball md5-verified ($GOT_MD5)"

# --- build context: extract the committed bytes + the md5 manifest ---
rm -rf "$CTX"
mkdir -p "$CTX"
tar -xf "$STAGE/p74c_delta_r367.tar" -C "$CTX"
[ -f "$CTX/$QSA" ] \
  || { echo "R367_EXTRACT_MISSING $QSA"; exit 1; }
( cd "$CTX" && md5sum "$QSA" ) > "$CTX/overlay.md5"
[ "$(wc -l < "$CTX/overlay.md5")" = "1" ] \
  || { echo "R367_OVERLAY_MANIFEST_LEN ($(wc -l < "$CTX/overlay.md5")) != 1"; exit 1; }
# the r366 FORM preflight: the staged bytes must carry the fix BEFORE
# the build spends anything on them (byte-form keys, the r363b law)
GUARD=$(grep -c '^        if (block >= 0) | (k < complete_blocks):$' "$CTX/$QSA" || true)
BAR12=$(grep -c '^            tl.debug_barrier()$' "$CTX/$QSA" || true)
KOGUARD=$(grep -c '^        if block >= 0:$' "$CTX/$QSA" || true)
OLDADJ=$(grep -A1 '^            block = -1$' "$CTX/$QSA" | grep -c '^        out_cols = k \* COMPRESS_RATIO' || true)
[ "$GUARD" = "1" ] && [ "$BAR12" = "1" ] && [ "$KOGUARD" = "1" ] && [ "$OLDADJ" = "0" ] \
  || { echo "R367_STAGED_FORM_WRONG (guard=$GUARD barrier12=$BAR12 koguard=$KOGUARD oldadj=$OLDADJ -- not the r366 fix bytes)"; exit 1; }
echo "R367_CONTEXT_OK (1 file extracted, manifest cut, the r366 fix forms present)"

# --- the in-image assert (staged as a FILE: no docker-arg escaping) ---
cat > "$CTX/p74c_image_assert.py" <<'ASSERT_EOF'
"""p74c_image_assert.py -- the r367 P7.4c-candidate in-image proof.
Runs INSIDE the image build (and is byte-staged, not arg-templated).
Proves against the image's OWN INSTALLED bytes: the 1-file qsa.py
overlay installed byte-identical to the staged committed bytes; the
r366 kernel fix's FORM live in the installed kernel (the three-region
out-store guard + the 12-space knockout-barrier call present, the OLD
unguarded adjacency absent -- the same byte-form keys the r366
oracle's FORM gate checks); py_compile clean; and the inherited
registration/adapter/config chain still whole (the overlay touched
only ops/qsa.py -- the re-proves guard against an overlay that broke
the package import).  CPU-only (no device dependency at config/
registry time)."""
import hashlib
import pathlib
import py_compile

SP = pathlib.Path("/opt/venv/lib/python3.12/site-packages")
ST = pathlib.Path("/tmp/p74st")

# 1) the byte law: the staged file installed byte-identical
man = {}
for ln in (ST / "overlay.md5").read_text(encoding="utf-8").splitlines():
    md5, _, rel = ln.partition("  ")
    man[rel.lstrip("*").strip()] = md5
assert len(man) == 1, "manifest files {} != 1".format(len(man))
for rel in sorted(man):
    p = SP / rel
    assert p.is_file(), "missing installed {}".format(rel)
    got = hashlib.md5(p.read_bytes()).hexdigest()
    assert got == man[rel], "{}: installed {} != staged {}".format(
        rel, got, man[rel])
print("P74C_BYTES_OK 1 file installed byte-identical (ops/qsa.py)")

# 2) THE LIVE KERNEL-FORM ASSERT: the r366 fix present in the
# INSTALLED kernel -- byte-form keys, never bare tokens (the r363b
# law; the docstring legitimately names both forms)
kq = (SP / "vllm_gaudi/xpu/qwen4/ops/qsa.py").read_text(encoding="utf-8")
lines = kq.splitlines()
def count_form(prefix):
    return sum(1 for ln in lines if ln == prefix)
guard = count_form("        if (block >= 0) | (k < complete_blocks):")
bar12 = count_form("            tl.debug_barrier()")
koguard = count_form("        if block >= 0:")
assert guard == 1, "three-region out-store guard count {} != 1".format(guard)
assert bar12 == 1, "12-space knockout-barrier call count {} != 1".format(bar12)
assert koguard == 1, "knockout guard count {} != 1".format(koguard)
oldadj = 0
for i, ln in enumerate(lines[:-1]):
    if ln == "            block = -1" and \
            lines[i + 1] == "        out_cols = k * COMPRESS_RATIO + off":
        oldadj += 1
assert oldadj == 0, "the OLD unguarded out-store adjacency is STILL installed"
print("P74C_KERNEL_FORM_OK the r366 fix live in the installed kernel"
      " (three-region guard x1, 12-space barrier x1, knockout guard x1,"
      " old unguarded adjacency x0)")

# 3) py_compile the overlay + the whole qwen4 tree (the overlay must not
# break the package)
py_compile.compile(str(SP / "vllm_gaudi/xpu/qwen4/ops/qsa.py"), doraise=True)
q4py = [p for p in (SP / "vllm_gaudi/xpu/qwen4").rglob("*.py")]
assert len(q4py) == 18, "qwen4 .py count {} != 18".format(len(q4py))
for p in sorted(q4py):
    py_compile.compile(str(p), doraise=True)
print("P74C_PYCOMPILE_OK ops/qsa.py + the qwen4 tree 18 .py")

# 4) the inherited chain re-proves: the registration + the adapter
# (the overlay touched only ops/qsa.py -- these prove the package
# still imports and wires cleanly on top of the new bytes)
import vllm_gaudi.models as m  # noqa: E402
assert m._HPU_AVAILABLE is False, "expected no habana on the arc image"
m.register_model()
from vllm.model_executor.models.registry import ModelRegistry  # noqa: E402
for name in ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration",
             "Qwen4ExpMTP", "Qwen4MoeForConditionalGeneration"):
    assert name in ModelRegistry.models, "unregistered: " + name
print("P74C_REGISTRATION_OK 4 lazy paths live in ModelRegistry")
from vllm.transformers_utils.config import _CONFIG_REGISTRY  # noqa: E402
assert "qwen4_moe" in _CONFIG_REGISTRY, "adapter not applied"
assert _CONFIG_REGISTRY["qwen4_moe"].model_type == "qwen4_moe"
print("P74C_ADAPTER_OK qwen4_moe registered")
# the fused kernel itself imports from the INSTALLED bytes (the oracle
# ran against a mounted file; this proves the in-image module loads)
import vllm_gaudi.xpu.qwen4.ops.qsa as ops_qsa  # noqa: E402
assert hasattr(ops_qsa, "qsa_top_k_per_row_xpu"), "the QSA topk surface absent"
print("P74C_QSA_IMPORT_OK the installed ops.qsa module imports,"
      " qsa_top_k_per_row_xpu present")
print("P74C_IMAGE_ASSERTS_OK")
ASSERT_EOF

cat > "$CTX/Dockerfile" <<DOCKERFILE_EOF
# SPDX-License-Identifier: Apache-2.0
# Dockerfile.p74c (r367) -- P7.4c FUSED-TOPK CANDIDATE: p74b + the
# 1-file qsa.py overlay of the \${FORK_SHA} content commit (the r366 +
# r366b landings): THE R366 KERNEL FIX (defect 6b -- the rank axis in
# three DISJOINT out regions, every out lane written exactly once, no
# store-order left to lose; defect 6a -- tl.debug_barrier() after the
# knockout store inside the block>=0 scalar guard, the knockout
# VISIBLE to the next rank's strip load) + the r366b TIE-ORDER
# docstring finding. Fix PROVEN by the r366 oracle re-run (r366b,
# GREEN fail_count=0 tie_benign_rows=8, evidence /root/build/logs/
# r366_oracle_20261205_225557). Serve vehicle UNCHANGED (serve_arc_
# b70.sh r364, e959ac5d -- the EXPLICIT ARC_QSA_FUSED=1 override).
# The in-image assert re-proves the FORM against the installed bytes +
# the inherited registration/adapter chain.  WORKING CANDIDATE --
# NOT a certificate (law 11).  Wheel + .so pins inherited from p74b.
FROM vllm-arc:v0.30.0-b70-p74b

ARG FORK_SHA=unknown
ARG BUILT=unknown

COPY vllm_gaudi /tmp/p74st/vllm_gaudi
COPY overlay.md5 p74c_image_assert.py /tmp/p74st/

RUN set -euxo pipefail; \\
    SP=/opt/venv/lib/python3.12/site-packages; \\
    cp /tmp/p74st/vllm_gaudi/xpu/qwen4/ops/qsa.py \\
       \$SP/vllm_gaudi/xpu/qwen4/ops/qsa.py; \\
    find \$SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + || true; \\
    export LD_LIBRARY_PATH=/opt/venv/lib:\$SP/torch/lib; \\
    /opt/venv/bin/python /tmp/p74st/p74c_image_assert.py; \\
    { cat /etc/vllm-arc/IMAGE_MANIFEST; \\
      echo "p74c=P7.4c FUSED-TOPK CANDIDATE -- p74b + the 1-file qsa.py overlay of the \${FORK_SHA} content commit (the r366 + r366b landings): THE R366 KERNEL FIX in ops/qsa.py (defect 6b: the rank axis restructured into three DISJOINT out regions -- selected [0, min(vis,cb)) write real block values; EXHAUSTED ranks keep the -1 marker store, the reference's own ranks < cb AND ranks < vis invalid class, final chain bytes at lanes strictly below ec never touched by tail or fill; only the k >= cb lanes skip, covered exactly by the tail [ec, ec+tc) + the fill [fill_after, WIDTH) -- every out lane written exactly once, no out-store ordering remains; defect 6a: tl.debug_barrier() after the knockout store inside the block>=0 scalar guard, the knockout VISIBLE to the next rank's strip load) + the r366b TIE-ORDER docstring finding (the residual adjacent-rank swaps are bit-equal-score ties the device topk small-k sort network flips -- set-equal selection, unobservable downstream; the qwen4 production geometry fully bit-exact). Fix PROVEN by the r366 oracle re-run (r366b GREEN fail_count=0 tie_benign_rows=8, evidence /root/build/logs/r366_oracle_20261205_225557). Serve vehicle UNCHANGED (serve_arc_b70.sh r364 e959ac5d, the EXPLICIT ARC_QSA_FUSED=1 override). WORKING CANDIDATE -- NOT a certificate (law 11): the fused-topk re-leg = ARC_QSA_FUSED=1 on the qwen4 candidate posture, W14 restore discipline."; \\
      echo "p74c_fork_sha=\${FORK_SHA}"; \\
      echo "p74c_built=\${BUILT}"; \\
      echo "p74c_built_by=r367"; \\
      echo "p74c_parent=p74b_fork_sha=$P74B_SHA"; \\
    } > /etc/vllm-arc/IMAGE_MANIFEST.p74c; \\
    mv /etc/vllm-arc/IMAGE_MANIFEST.p74c /etc/vllm-arc/IMAGE_MANIFEST; \\
    rm -rf /tmp/p74st; \\
    tail -5 /etc/vllm-arc/IMAGE_MANIFEST
DOCKERFILE_EOF

BUILT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
echo "=== [r367] building $IMG FORK_SHA=$FORK_SHA BUILT=$BUILT (docker build only -- W14 undisturbed) ==="
docker build \
  --build-arg FORK_SHA="$FORK_SHA" \
  --build-arg BUILT="$BUILT" \
  -t "$IMG" \
  "$CTX"
echo "R367_P74C_BUILT $(date -u +%Y-%m-%dT%H:%M:%SZ)"
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'tail -4 /etc/vllm-arc/IMAGE_MANIFEST'
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'cat /etc/vllm-arc/IMAGE_MANIFEST' | grep -q "^p74c_fork_sha=$FORK_SHA\$" \
  || { echo "R367_MANIFEST_FORK_SHA_MISMATCH"; exit 1; }
docker run -i --rm --entrypoint /bin/bash "$IMG" -c \
  'cd /opt/venv/lib/python3.12/site-packages && md5sum -c -' \
  < "$CTX/overlay.md5" \
  || { echo "R367_INSTALLED_BYTES_MISMATCH"; exit 1; }
echo "R367_IMAGE_OK $IMG p74c_fork_sha=$FORK_SHA (1 file verified installed, the r366 kernel fix live)"
echo "R367_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) -- P7.4c candidate cut; NEXT: the fused-topk re-leg (ARC_QSA_FUSED=1 on the qwen4 posture: text-only, checkpoint-native quant, paged PLE, TRUE eager, checkpoint-native dtype, the FIXED fused selection; W14 restore discipline)"
