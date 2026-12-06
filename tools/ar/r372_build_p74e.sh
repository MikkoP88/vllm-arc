#!/bin/bash
# r372_build_p74e.sh -- P7.6 IDX-DTYPE image (run on the rig):
# vllm-arc:v0.30.0-b70-p74e = p74d + the 1-file indexer_qsa.py overlay of
# the 319252535c2f6f4a91eff7007c81ae550ed03528 content commit:
#   - THE R372 ENV-DERIVED COMPRESSED-CACHE DTYPE in
#     vllm_gaudi/xpu/qwen4/indexer_qsa.py (the ONLY vllm_gaudi byte that
#     differs from the p74d content commit 0bb0040a): the
#     QSACompressedKeyCache construction dtype resolves from
#     VLLM_QSA_INDEXER_KV_DTYPE (the upstream recipe's
#     `--attention-config.indexer_kv_dtype fp8` semantic, recipes.vllm.ai/
#     Qwen/Qwen4-35B-A3B -- the compressed cache only; our pinned base
#     wheel carries no --attention-config arg surface, so the
#     family-neutral serve knob ARC_INDEXER_KV_DTYPE exports the env).
#     Accepted strings mirror the wheel's own QSAStateBackend menu
#     (auto/bfloat16 = the BF16 default byte-identical; fp8/fp8_e4m3 =
#     float8_e4m3fn storage). The raw QSAKeyStateCache ring is BF16
#     ALWAYS. The r371 form probe banked FORM_PICK=implicit with ZERO
#     kernel edits: the shipped _store_qsa_rows_kernel writes bf16 rows
#     into fp8 storage bit-exact via Triton's implicit tl.store
#     conversion, the shipped _qsa_mqa_paged_kernel widens fp8 loads
#     before its dots (LOGITS_MAXDELTA=0.00000000), the select chain
#     agrees 64/64.
#   - THE R369-PRECEDENT CONSTRUCTION-TIME RECORD: ONE logger.info per
#     worker process in the indexer __init__ (TP2 boots print it x2):
#     "QSA indexer cache: raw_key=bfloat16 compressed=<X> source=<S>" --
#     the engine's own voice proving the side-cache dtype this process
#     resolved (unset boots print compressed=bfloat16 source=auto;
#     ARC_INDEXER_KV_DTYPE=fp8 boots print compressed=fp8_e4m3
#     source=fp8). INFO rides vllm's own logger object (from
#     vllm.logger import logger -- the ple_nvme.py:21 precedent):
#     vllm-namespace INFO lands formatted from worker processes while a
#     __name__-scoped logger only surfaces lastResort WARNING-only.
# This build re-proves the edit's FORM against the image's OWN INSTALLED
# bytes (the live resolver-form assert) + the resolver ARITHMETIC the
# leg gate depends on (resolve_indexer_kv_dtype on synthetic environ
# values: unset -> bfloat16/auto, fp8 -> float8_e4m3fn/fp8, garbage ->
# ValueError) + the registration/adapter/config chain (inherited from
# the p74d assert -- the overlay touched only indexer_qsa.py, but the
# assert re-proves the package still imports and registers cleanly).
# The serve-side vehicle CHANGES this rung: serve_arc_b70.sh r372 gains
# the set-gated ARC_INDEXER_KV_DTYPE knob (the export rides the exec
# block; the resolved posture renders on the ARC_SERVE_P7 idxdtype=
# field) -- shipped + md5-pinned by the ship step.
# Overlay follows the r300 staged-delta pattern (md5-verified files
# OVER the installed wheel bytes, __pycache__ purged in-image). This is
# a WORKING CANDIDATE, not a certificate -- law 11: a candidate image
# may exist ungated; the certificate is the cut. No container is
# stopped or started by this script (docker build only; W14
# undisturbed). Ship step (separate ssh call, md5-verified both sides)
# staged the delta tarball + sidecar at /root/build/p74stage_r372
# BEFORE this runner (tools/ar/r372_ship_p74e.sh).
set -euo pipefail
R=/root/build
CTX=$R/p74ectx_r372
STAGE=$R/p74stage_r372
IMG=vllm-arc:v0.30.0-b70-p74e
BASE=vllm-arc:v0.30.0-b70-p74d
FORK_SHA=319252535c2f6f4a91eff7007c81ae550ed03528
P74D_SHA=0bb0040a300f658958c6759bf84365efbce36e87
IDXF=vllm_gaudi/xpu/qwen4/indexer_qsa.py

# --- base image refuses: p74d built on the 0bb0040a content commit ---
docker image inspect "$BASE" >/dev/null 2>&1 \
  || { echo "R372_NO_BASE (p74d)"; exit 1; }
MFB=$(docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'grep -o "p74d_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1')
[ "$MFB" = "p74d_fork_sha=$P74D_SHA" ] \
  || { echo "R372_BASE_STALE ($MFB -- need p74d built on 0bb0040a)"; exit 1; }
if docker image inspect "$IMG" >/dev/null 2>&1; then
  MFOLD=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
    'grep -o "p74e_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1' 2>/dev/null) || MFOLD=""
  case "$MFOLD" in
    "p74e_fork_sha=$FORK_SHA")
      echo "R372_ALREADY_BUILT ($MFOLD) -- rebuilding the same content commit" ;;
    "")
      echo "R372_PRIOR_TAG_UNMARKED -- refusing to move an unknown image"; exit 1 ;;
    *)
      echo "R372_UNEXPECTED_P74E_TAG ($MFOLD) -- refusing"; exit 1 ;;
  esac
fi

# --- staged delta refuses (the r372 ship step) ---
[ -f "$STAGE/p74e_delta_r372.tar" ] \
  || { echo "R372_NO_STAGED_TARBALL (run the ship step tools/ar/r372_ship_p74e.sh)"; exit 1; }
[ -f "$STAGE/p74e_delta_r372.tar.md5" ] \
  || { echo "R372_NO_STAGED_SIDECAR"; exit 1; }
EXP_MD5=$(cut -d' ' -f1 "$STAGE/p74e_delta_r372.tar.md5")
GOT_MD5=$(md5sum "$STAGE/p74e_delta_r372.tar" | cut -d' ' -f1)
[ "$GOT_MD5" = "$EXP_MD5" ] \
  || { echo "R372_TARBALL_MD5_MISMATCH rig=$GOT_MD5 sidecar=$EXP_MD5"; exit 1; }
echo "R372_STAGE_OK tarball md5-verified ($GOT_MD5)"

# --- build context: extract the committed bytes + the md5 manifest ---
rm -rf "$CTX"
mkdir -p "$CTX"
tar -xf "$STAGE/p74e_delta_r372.tar" -C "$CTX"
[ -f "$CTX/$IDXF" ] \
  || { echo "R372_EXTRACT_MISSING $IDXF"; exit 1; }
( cd "$CTX" && md5sum "$IDXF" ) > "$CTX/overlay.md5"
[ "$(wc -l < "$CTX/overlay.md5")" = "1" ] \
  || { echo "R372_OVERLAY_MANIFEST_LEN ($(wc -l < "$CTX/overlay.md5")) != 1"; exit 1; }
# the r372 FORM preflight: the staged bytes must carry the env-derived
# dtype + the record BEFORE the build spends anything on them
# (byte-form keys, the r363b law)
RESDEF=$(grep -c '^def resolve_indexer_kv_dtype() -> tuple\[torch.dtype, str\]:$' "$CTX/$IDXF" || true)
LOGIMP=$(grep -c '^from vllm.logger import logger$' "$CTX/$IDXF" || true)
RESCALL=$(grep -c '^        compressed_kv_dtype, compressed_kv_source = resolve_indexer_kv_dtype()$' "$CTX/$IDXF" || true)
CDT=$(grep -c '^            dtype=compressed_kv_dtype,$' "$CTX/$IDXF" || true)
RAWBF=$(grep -c '^            dtype=torch.bfloat16,$' "$CTX/$IDXF" || true)
RECORD=$(grep -c '^            logger.info($' "$CTX/$IDXF" || true)
RMSG=$(grep -c '^                "QSA indexer cache: raw_key=bfloat16 compressed=%s source=%s",$' "$CTX/$IDXF" || true)
HDR=$(grep -c '^# Rewrites: r372' "$CTX/$IDXF" || true)
[ "$RESDEF" = "1" ] && [ "$LOGIMP" = "1" ] && [ "$RESCALL" = "1" ] && [ "$CDT" = "1" ] \
  && [ "$RAWBF" = "1" ] && [ "$RECORD" = "1" ] && [ "$RMSG" = "1" ] && [ "$HDR" = "1" ] \
  || { echo "R372_STAGED_FORM_WRONG (resolver=$RESDEF import=$LOGIMP call=$RESCALL cdtype=$CDT raw=$RAWBF record=$RECORD msg=$RMSG hdr=$HDR -- not the r372 idx-dtype bytes)"; exit 1; }
echo "R372_CONTEXT_OK (1 file extracted, manifest cut, the r372 resolver + record forms present)"

# --- the in-image assert (staged as a FILE: no docker-arg escaping) ---
cat > "$CTX/p74e_image_assert.py" <<'ASSERT_EOF'
"""p74e_image_assert.py -- the r372 P7.6-candidate in-image proof.
Runs INSIDE the image build (byte-staged, not arg-templated). Proves
against the image's OWN INSTALLED bytes: the 1-file indexer_qsa.py
overlay installed byte-identical to the staged committed bytes; the
r372 resolver + record FORM live in the installed indexer (byte-form
keys, never bare tokens, the r363b law); the resolver ARITHMETIC the
leg gate depends on (resolve_indexer_kv_dtype on synthetic environ
values -- CPU-only, no device, no vllm_config); py_compile clean over
the qwen4 tree; the inherited registration/adapter chain still whole.
CPU-only (no device dependency; the resolve check never constructs
the indexer)."""
import os
import pathlib
import py_compile

SP = pathlib.Path("/opt/venv/lib/python3.12/site-packages")
ST = pathlib.Path("/tmp/p74st")

# 1) the byte law: the staged file installed byte-identical
import hashlib  # noqa: E402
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
print("P74E_BYTES_OK 1 file installed byte-identical (xpu/qwen4/indexer_qsa.py)")

# 2) THE LIVE RESOLVER/RECORD-FORM ASSERT: the r372 edit present in the
# INSTALLED indexer -- byte-form keys, never bare tokens (the r363b law)
ki = (SP / "vllm_gaudi/xpu/qwen4/indexer_qsa.py").read_text(
    encoding="utf-8")
lines = ki.splitlines()
def count_form(form):
    return sum(1 for ln in lines if ln == form)
hdr = sum(1 for ln in lines if ln.startswith("# Rewrites: r372"))
resdef = count_form("def resolve_indexer_kv_dtype() -> tuple[torch.dtype, str]:")
logimp = count_form("from vllm.logger import logger")
rescall = count_form("        compressed_kv_dtype, compressed_kv_source"
                     " = resolve_indexer_kv_dtype()")
cdtype = count_form("            dtype=compressed_kv_dtype,")
rawbf = count_form("            dtype=torch.bfloat16,")
record = count_form("            logger.info(")
rmsg = count_form('                "QSA indexer cache: raw_key=bfloat16'
                  ' compressed=%s source=%s",')
assert hdr == 1, "header rewrite record count {} != 1".format(hdr)
assert resdef == 1, "resolver def count {} != 1".format(resdef)
assert logimp == 1, "vllm-logger import count {} != 1".format(logimp)
assert rescall == 1, "resolver call count {} != 1".format(rescall)
assert cdtype == 1, "compressed dtype kwarg count {} != 1".format(cdtype)
assert rawbf == 1, "raw ring bf16 kwarg count {} != 1".format(rawbf)
assert record == 1, "12-space logger.info count {} != 1".format(record)
assert rmsg == 1, "record message count {} != 1".format(rmsg)
print("P74E_IDXDTYPE_FORM_OK the r372 resolver + record live in the"
      " installed indexer (header x1, def x1, import x1, call x1,"
      " cdtype x1, raw-bf16 x1, record x1, message x1)")

# 3) THE RESOLVER ARITHMETIC (the leg gate depends on these exact
# resolves): synthetic environ values, CPU-only, never constructs the
# indexer. unset -> bfloat16/auto; fp8 -> e4m3/fp8; fp8_e4m3 -> e4m3;
# auto/bfloat16 -> bf16; garbage -> ValueError (fail loud, never a
# silent bf16 fallback)
import torch  # noqa: E402
from vllm_gaudi.xpu.qwen4.indexer_qsa import (  # noqa: E402
    _INDEXER_KV_DTYPE_MENU,
    resolve_indexer_kv_dtype,
)
assert _INDEXER_KV_DTYPE_MENU == {
    "auto": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp8": torch.float8_e4m3fn,
    "fp8_e4m3": torch.float8_e4m3fn,
}, "menu drifted: {}".format(_INDEXER_KV_DTYPE_MENU)
os.environ.pop("VLLM_QSA_INDEXER_KV_DTYPE", None)
dt, src = resolve_indexer_kv_dtype()
assert dt is torch.bfloat16 and src == "auto", \
    "unset resolve {} {} != bfloat16/auto".format(dt, src)
for raw in ("fp8", "fp8_e4m3", "FP8", "FP8_E4M3"):
    os.environ["VLLM_QSA_INDEXER_KV_DTYPE"] = raw
    dt, src = resolve_indexer_kv_dtype()
    assert dt is torch.float8_e4m3fn, "fp8 resolve {} != e4m3 ({})".format(dt, raw)
    assert src == raw, "source {} != {}".format(src, raw)
for raw in ("auto", "bfloat16"):
    os.environ["VLLM_QSA_INDEXER_KV_DTYPE"] = raw
    dt, src = resolve_indexer_kv_dtype()
    assert dt is torch.bfloat16, "bf16 resolve {} != bfloat16 ({})".format(dt, raw)
os.environ["VLLM_QSA_INDEXER_KV_DTYPE"] = "nvfp4"
try:
    resolve_indexer_kv_dtype()
    raise SystemExit("garbage value RESOLVED silently -- the loud raise is dead")
except ValueError as e:
    assert "nvfp4" in str(e) and "auto/bfloat16/fp8/fp8_e4m3" in str(e), \
        "ValueError text drifted: {}".format(e)
os.environ.pop("VLLM_QSA_INDEXER_KV_DTYPE", None)
print("P74E_RESOLVER_OK resolve arithmetic exact (unset -> bfloat16/"
      "auto; fp8/fp8_e4m3 -> float8_e4m3fn; auto/bfloat16 -> bfloat16;"
      " garbage -> ValueError, never a silent fallback)")

# 4) py_compile the overlay + the whole qwen4 tree (the overlay must
# not break the package)
py_compile.compile(str(SP / "vllm_gaudi/xpu/qwen4/indexer_qsa.py"),
                   doraise=True)
q4py = [p for p in (SP / "vllm_gaudi/xpu/qwen4").rglob("*.py")]
assert len(q4py) == 18, "qwen4 .py count {} != 18".format(len(q4py))
for p in sorted(q4py):
    py_compile.compile(str(p), doraise=True)
print("P74E_PYCOMPILE_OK xpu/qwen4/indexer_qsa.py + the qwen4 tree 18 .py")

# 5) the inherited chain re-proves: the registration + the adapter
# (the overlay touched only indexer_qsa.py -- these prove the package
# still imports and wires cleanly on top of the new bytes)
import vllm_gaudi.models as m  # noqa: E402
assert m._HPU_AVAILABLE is False, "expected no habana on the arc image"
m.register_model()
from vllm.model_executor.models.registry import ModelRegistry  # noqa: E402
for name in ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration",
             "Qwen4ExpMTP", "Qwen4MoeForConditionalGeneration"):
    assert name in ModelRegistry.models, "unregistered: " + name
print("P74E_REGISTRATION_OK 4 lazy paths live in ModelRegistry")
from vllm.transformers_utils.config import _CONFIG_REGISTRY  # noqa: E402
assert "qwen4_moe" in _CONFIG_REGISTRY, "adapter not applied"
assert _CONFIG_REGISTRY["qwen4_moe"].model_type == "qwen4_moe"
print("P74E_ADAPTER_OK qwen4_moe registered")
print("P74E_IMAGE_ASSERTS_OK")
ASSERT_EOF

cat > "$CTX/Dockerfile" <<DOCKERFILE_EOF
# SPDX-License-Identifier: Apache-2.0
# Dockerfile.p74e (r372) -- P7.6 IDX-DTYPE CANDIDATE: p74d + the 1-file
# indexer_qsa.py overlay of the \${FORK_SHA} content commit: THE R372
# ENV-DERIVED COMPRESSED-CACHE DTYPE (VLLM_QSA_INDEXER_KV_DTYPE -- the
# upstream recipe's indexer_kv_dtype semantic, the compressed cache
# only, the raw ring BF16 ALWAYS; the r371 form probe: FORM_PICK=
# implicit, zero kernel edits) + THE CONSTRUCTION-TIME DTYPE RECORD
# (one logger.info per worker process -- "QSA indexer cache:
# raw_key=bfloat16 compressed=<X> source=<S>"; the r369 ple_nvme.py
# precedent, vllm's own logger object so worker records land
# formatted). The in-image assert re-proves the edit's FORM against
# the installed bytes + the resolver arithmetic + the inherited
# registration/adapter chain. Serve vehicle: serve_arc_b70.sh r372
# (the set-gated ARC_INDEXER_KV_DTYPE knob; the posture renders on the
# ARC_SERVE_P7 idxdtype= field). WORKING CANDIDATE -- NOT a certificate
# (law 11). Wheel + .so pins inherited from p74d.
FROM vllm-arc:v0.30.0-b70-p74d

ARG FORK_SHA=unknown
ARG BUILT=unknown

COPY vllm_gaudi /tmp/p74st/vllm_gaudi
COPY overlay.md5 p74e_image_assert.py /tmp/p74st/

RUN set -euxo pipefail; \\
    SP=/opt/venv/lib/python3.12/site-packages; \\
    cp /tmp/p74st/vllm_gaudi/xpu/qwen4/indexer_qsa.py \\
       \$SP/vllm_gaudi/xpu/qwen4/indexer_qsa.py; \\
    find \$SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + || true; \\
    export LD_LIBRARY_PATH=/opt/venv/lib:\$SP/torch/lib; \\
    /opt/venv/bin/python /tmp/p74st/p74e_image_assert.py; \\
    { cat /etc/vllm-arc/IMAGE_MANIFEST; \\
      echo "p74e=P7.6 IDX-DTYPE CANDIDATE -- p74d + the 1-file indexer_qsa.py overlay of the \${FORK_SHA} content commit: THE R372 ENV-DERIVED COMPRESSED-CACHE DTYPE (VLLM_QSA_INDEXER_KV_DTYPE, the upstream recipe's indexer_kv_dtype semantic -- auto/bfloat16 = the BF16 default byte-identical, fp8/fp8_e4m3 = float8_e4m3fn storage; the raw key ring BF16 ALWAYS; the r371 form probe banked FORM_PICK=implicit with ZERO kernel edits: the shipped store writes bf16 rows into fp8 storage bit-exact via Triton's implicit tl.store conversion, the shipped scorer widens fp8 loads before its dots, the select chain agrees 64/64) + THE CONSTRUCTION-TIME DTYPE RECORD (one logger.info per worker process -- 'QSA indexer cache: raw_key=bfloat16 compressed=<X> source=<S>'; the r369 ple_nvme.py layer-voice precedent; INFO rides vllm's own logger object so worker records land formatted, a __name__-scoped logger only surfaces lastResort WARNING-only). In-image asserts: the overlay installed byte-identical; the live resolver/record FORM on the installed bytes; the resolver arithmetic (unset -> bfloat16/auto, fp8 -> float8_e4m3fn/fp8, garbage -> ValueError -- fail loud, never a silent fallback); py_compile over the 18-file qwen4 tree; the registration/adapter chain. Serve vehicle CHANGES this rung: serve_arc_b70.sh r372 (the set-gated ARC_INDEXER_KV_DTYPE knob riding the exec block, the posture renders on the ARC_SERVE_P7 idxdtype= field). WORKING CANDIDATE -- NOT a certificate (law 11)."; \\
      echo "p74e_fork_sha=\${FORK_SHA}"; \\
      echo "p74e_built=\${BUILT}"; \\
      echo "p74e_built_by=r372"; \\
      echo "p74e_parent=p74d_fork_sha=$P74D_SHA"; \\
    } > /etc/vllm-arc/IMAGE_MANIFEST.p74e; \\
    mv /etc/vllm-arc/IMAGE_MANIFEST.p74e /etc/vllm-arc/IMAGE_MANIFEST; \\
    rm -rf /tmp/p74st; \\
    tail -5 /etc/vllm-arc/IMAGE_MANIFEST
DOCKERFILE_EOF

BUILT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
echo "=== [r372] building $IMG FORK_SHA=$FORK_SHA BUILT=$BUILT (docker build only -- W14 undisturbed) ==="
docker build \
  --build-arg FORK_SHA="$FORK_SHA" \
  --build-arg BUILT="$BUILT" \
  -t "$IMG" \
  "$CTX"
echo "R372_P74E_BUILT $(date -u +%Y-%m-%dT%H:%M:%SZ)"
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'tail -4 /etc/vllm-arc/IMAGE_MANIFEST'
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'cat /etc/vllm-arc/IMAGE_MANIFEST' | grep -q "^p74e_fork_sha=$FORK_SHA\$" \
  || { echo "R372_MANIFEST_FORK_SHA_MISMATCH"; exit 1; }
docker run -i --rm --entrypoint /bin/bash "$IMG" -c \
  'cd /opt/venv/lib/python3.12/site-packages && md5sum -c -' \
  < "$CTX/overlay.md5" \
  || { echo "R372_INSTALLED_BYTES_MISMATCH"; exit 1; }
echo "R372_IMAGE_OK $IMG p74e_fork_sha=$FORK_SHA (1 file verified installed, the r372 env-derived idx dtype + the construction record live)"
echo "R372_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) -- P7.6 idx-dtype candidate cut; NEXT: the idx-dtype A/B leg (cell A ARC_INDEXER_KV_DTYPE=fp8, cell B unset-default -- the record x2 per cell, the pool delta MEASURED, the full posture set riding; W14 restore discipline)"
