#!/bin/bash
# r375_build_p74f.sh -- P7.6 MX-KV image (run on the rig):
# vllm-arc:v0.30.0-b70-p74f = p74e + the 2-file qsa overlay of the
# ad6ce2f1a6a452737664536a888613e0bf30ffec content commit:
#   - THE MxFP8 PACKED MAIN-KV MODE in vllm_gaudi/xpu/qwen4/qsa.py +
#     vllm_gaudi/xpu/qwen4/ops/qsa.py (the ONLY vllm_gaudi bytes that
#     differ from the p74e content commit 31925253): selection rides
#     --kv-cache-dtype mxfp8 (the dense MX lane's own CLI surface; the
#     platform's P6.47 leg-B patch already appends the MX strings to
#     the wheel's CacheDType Literal at register time), the mode
#     branches INSIDE the existing QSA backend (never a new registry
#     member -- the r373 5d routing law), defaults stay byte-identical,
#     mxk8v4/mxfp4 stay refused until their own rungs.
#   - THE READ: forward_qsa's early MX return feeds ONE uint8 pool
#     view to BOTH k_cache and v_cache (the HND pool transposed NHD
#     exactly as the bf16/fp8 path; the kernel derives the V offsets
#     from the mx_layout geometry), which makes the IEXP_QSA_DENSE
#     dense fast path UNREACHABLE under MX (flash_attn_varlen has no
#     packed-slot cache-dtype term -- the r373 5b landmine, the rung's
#     FIRST correctness gate).
#   - THE DECODE: the split-K kernel's MX_M8 constexpr branch decodes
#     every tile in place (bitcast e4m3 -> f32 widen -> x exp2(code -
#     127) -> bf16, the r374-proven E8M0 idiom) with the group scales
#     read in-slot -- NO k_scale/v_scale anywhere (the scale-free law,
#     r374 P7). The MQA paged kernel needs NO branch: it walks the
#     COMPRESSED INDEXER cache, never the main-KV pool (the r373 D3
#     survey conflation, corrected by omission).
#   - THE STORE: triton_mx_store at the QSA geometry (the r374 P3
#     bit-exact proof; negative slots skipped inside the kernel, the
#     P6.47 guard; pure-device tok_block/tok_pos arithmetic).
#   - THE SPEC + THE RECORD: FullAttentionSpec(dtype=uint8,
#     state_content_bytes=528) -- the wheel's own page byte math
#     consumes it verbatim (r374 P5: 574,464 vs the fp8 champion's
#     557,056 B/page, 1.03125x) + the construction-time record
#     "QSA main-KV cache: format=%s slot_bytes=%d page_bytes=%d
#     source=cache_dtype" (one logger.info per worker process over
#     vllm's own logger -- the indexer_qsa.py:221 latch idiom).
# This build re-proves the edit's FORM against the image's OWN
# INSTALLED bytes (the live wiring-form assert) + the mx_layout
# ARITHMETIC the record and the kernel offsets depend on (slot_bytes
# and offsets at D=256 for all three formats + the loud ValueError on
# garbage) + the inherited registration/adapter/config chain and the
# r372 idx-dtype resolver (the overlay touches only the two qsa
# files -- the assert re-proves the package still imports and
# registers cleanly). The serve-side vehicle is UNCHANGED (the r372
# build e344f6fa -- ARC_KVDTYPE passes mxfp8 through verbatim).
# Overlay follows the r300 staged-delta pattern (md5-verified files
# OVER the installed wheel bytes, __pycache__ purged in-image). This is
# a WORKING CANDIDATE, not a certificate -- law 11: a candidate image
# may exist ungated; the certificate is the cut. No container is
# stopped or started by this script (docker build only; W14
# undisturbed). Ship step (separate ssh call, md5-verified both sides)
# staged the delta tarball + sidecar at /root/build/p74stage_r375
# BEFORE this runner (tools/ar/r375_ship_p74f.sh).
set -euo pipefail
R=/root/build
CTX=$R/p74fctx_r375
STAGE=$R/p74stage_r375
IMG=vllm-arc:v0.30.0-b70-p74f
BASE=vllm-arc:v0.30.0-b70-p74e
FORK_SHA=ad6ce2f1a6a452737664536a888613e0bf30ffec
P74E_SHA=319252535c2f6f4a91eff7007c81ae550ed03528
P74D_SHA=0bb0040a300f658958c6759bf84365efbce36e87
QSAF=vllm_gaudi/xpu/qwen4/qsa.py
OQSAF=vllm_gaudi/xpu/qwen4/ops/qsa.py

# --- base image refuses: p74e built on the 31925253 content commit ---
docker image inspect "$BASE" >/dev/null 2>&1 \
  || { echo "R375_NO_BASE (p74e)"; exit 1; }
MFB=$(docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'grep -o "p74e_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1')
[ "$MFB" = "p74e_fork_sha=$P74E_SHA" ] \
  || { echo "R375_BASE_STALE ($MFB -- need p74e built on 31925253)"; exit 1; }
MBB=$(docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'grep -o "p74e_built_by=[a-z0-9]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1')
[ "$MBB" = "p74e_built_by=r372" ] \
  || { echo "R375_BASE_NOT_R372_BUILT ($MBB)"; exit 1; }
if docker image inspect "$IMG" >/dev/null 2>&1; then
  MFOLD=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
    'grep -o "p74f_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1' 2>/dev/null) || MFOLD=""
  case "$MFOLD" in
    "p74f_fork_sha=$FORK_SHA")
      echo "R375_ALREADY_BUILT ($MFOLD) -- rebuilding the same content commit" ;;
    "")
      echo "R375_PRIOR_TAG_UNMARKED -- refusing to move an unknown image"; exit 1 ;;
    *)
      echo "R375_UNEXPECTED_P74F_TAG ($MFOLD) -- refusing"; exit 1 ;;
  esac
fi

# --- staged delta refuses (the r375 ship step) ---
[ -f "$STAGE/p74f_delta_r375.tar" ] \
  || { echo "R375_NO_STAGED_TARBALL (run the ship step tools/ar/r375_ship_p74f.sh)"; exit 1; }
[ -f "$STAGE/p74f_delta_r375.tar.md5" ] \
  || { echo "R375_NO_STAGED_SIDECAR"; exit 1; }
EXP_MD5=$(cut -d' ' -f1 "$STAGE/p74f_delta_r375.tar.md5")
GOT_MD5=$(md5sum "$STAGE/p74f_delta_r375.tar" | cut -d' ' -f1)
[ "$GOT_MD5" = "$EXP_MD5" ] \
  || { echo "R375_TARBALL_MD5_MISMATCH rig=$GOT_MD5 sidecar=$EXP_MD5"; exit 1; }
echo "R375_STAGE_OK tarball md5-verified ($GOT_MD5)"

# --- build context: extract the committed bytes + the md5 manifest ---
rm -rf "$CTX"
mkdir -p "$CTX"
tar -xf "$STAGE/p74f_delta_r375.tar" -C "$CTX"
[ -f "$CTX/$QSAF" ] \
  || { echo "R375_EXTRACT_MISSING $QSAF"; exit 1; }
[ -f "$CTX/$OQSAF" ] \
  || { echo "R375_EXTRACT_MISSING $OQSAF"; exit 1; }
( cd "$CTX" && md5sum "$QSAF" "$OQSAF" ) > "$CTX/overlay.md5"
[ "$(wc -l < "$CTX/overlay.md5")" = "2" ] \
  || { echo "R375_OVERLAY_MANIFEST_LEN ($(wc -l < "$CTX/overlay.md5")) != 2"; exit 1; }
# the r375 FORM preflight: the staged bytes must carry the wiring
# BEFORE the build spends anything on them (byte-form keys, the r363b
# law)
MXTUP=$(grep -c '^QSA_MX_KV_DTYPES = ("mxfp8",)$' "$CTX/$QSAF" || true)
MENU=$(grep -c '^        "mxfp8",$' "$CTX/$QSAF" || true)
RMS1=$(grep -c '^                    "QSA main-KV cache: format=%s slot_bytes=%d "$' "$CTX/$QSAF" || true)
RMS2=$(grep -c '^                    "page_bytes=%d source=cache_dtype",$' "$CTX/$QSAF" || true)
MLIMP=$(grep -c '^            from vllm_gaudi.xpu.patches.mx_kv.mx_layout import slot_bytes$' "$CTX/$QSAF" || true)
MSIMP=$(grep -c '^            from vllm_gaudi.xpu.patches.mx_kv.triton_mx_store import mx_store$' "$CTX/$QSAF" || true)
SCB=$(grep -c '^                state_content_bytes=self.mx_slot_bytes,$' "$CTX/$QSAF" || true)
POOL=$(grep -c '^            pool = kv_cache.transpose(1, 2)$' "$CTX/$QSAF" || true)
KSN=$(grep -c '^                k_scale=None,$' "$CTX/$QSAF" || true)
MXT=$(grep -c '^                mx_m8=True,$' "$CTX/$QSAF" || true)
[ "$MXTUP" = "1" ] && [ "$MENU" = "1" ] && [ "$RMS1" = "1" ] && [ "$RMS2" = "1" ] \
  && [ "$MLIMP" = "1" ] && [ "$MSIMP" = "1" ] && [ "$SCB" = "1" ] && [ "$POOL" = "1" ] \
  && [ "$KSN" = "1" ] && [ "$MXT" = "1" ] \
  || { echo "R375_STAGED_QSA_FORM_WRONG (tuple=$MXTUP menu=$MENU record1=$RMS1 record2=$RMS2 mxlayout=$MLIMP mxstore=$MSIMP spec=$SCB pool=$POOL kscale=$KSN mxm8=$MXT -- not the r375 wiring bytes)"; exit 1; }
KXT=$(grep -c '^    MX_M8: tl.constexpr,$' "$CTX/$OQSAF" || true)
KBR=$(grep -c '^        if MX_M8:$' "$CTX/$OQSAF" || true)
KLW=$(grep -c '^        MX_M8=mx_m8,$' "$CTX/$OQSAF" || true)
DSIG=$(grep -c '^    mx_m8: bool = False,$' "$CTX/$OQSAF" || true)
DIMP=$(grep -c '^        from vllm_gaudi.xpu.patches.mx_kv.mx_layout import slot_bytes$' "$CTX/$OQSAF" || true)
VFREE=$(grep -c '^                "QSA mxfp8 KV cache is scale-free: pass no k_scale/v_scale")$' "$CTX/$OQSAF" || true)
VSB=$(grep -c '^            raise ValueError("QSA mxfp8 pool slot bytes do not match head dim")$' "$CTX/$OQSAF" || true)
[ "$KXT" = "1" ] && [ "$KBR" = "1" ] && [ "$KLW" = "1" ] && [ "$DSIG" = "1" ] \
  && [ "$DIMP" = "1" ] && [ "$VFREE" = "1" ] && [ "$VSB" = "1" ] \
  || { echo "R375_STAGED_OPS_FORM_WRONG (mxm8_constexpr=$KXT branch=$KBR launch=$KLW sig=$DSIG import=$DIMP scalefree=$VFREE slotbytes=$VSB -- not the r375 kernel bytes)"; exit 1; }
echo "R375_CONTEXT_OK (2 files extracted, manifest cut, the r375 wiring forms present)"

# --- the in-image assert (staged as a FILE: no docker-arg escaping) ---
cat > "$CTX/p74f_image_assert.py" <<'ASSERT_EOF'
"""p74f_image_assert.py -- the r375 P7.6-MX-KV candidate in-image proof.
Runs INSIDE the image build (byte-staged, not arg-templated). Proves
against the image's OWN INSTALLED bytes: the 2-file qsa overlay
installed byte-identical to the staged committed bytes; the r375
wiring FORM live in the installed modules (byte-form keys, never bare
tokens, the r363b law); the mx_layout ARITHMETIC the record, the
kernel offsets, and the next rungs depend on (slot_bytes + offsets at
D=256 for all three formats; the loud ValueError on garbage);
py_compile clean over the qwen4 tree; the inherited
registration/adapter chain + the r372 idx-dtype resolver. CPU-only
(no device dependency; nothing constructs an attention backend)."""
import pathlib
import py_compile

SP = pathlib.Path("/opt/venv/lib/python3.12/site-packages")
ST = pathlib.Path("/tmp/p74st")

# 1) the byte law: the staged files installed byte-identical
import hashlib  # noqa: E402
man = {}
for ln in (ST / "overlay.md5").read_text(encoding="utf-8").splitlines():
    md5, _, rel = ln.partition("  ")
    man[rel.lstrip("*").strip()] = md5
assert len(man) == 2, "manifest files {} != 2".format(len(man))
for rel in sorted(man):
    p = SP / rel
    assert p.is_file(), "missing installed {}".format(rel)
    got = hashlib.md5(p.read_bytes()).hexdigest()
    assert got == man[rel], "{}: installed {} != staged {}".format(
        rel, got, man[rel])
print("P74F_BYTES_OK 2 files installed byte-identical (xpu/qwen4/qsa.py"
      " + xpu/qwen4/ops/qsa.py)")

# 2) THE LIVE WIRING-FORM ASSERT: the r375 edit present in the
# INSTALLED modules -- byte-form keys, never bare tokens (r363b law)
def count_form(lines, form):
    return sum(1 for ln in lines if ln == form)

kq = (SP / "vllm_gaudi/xpu/qwen4/qsa.py").read_text(encoding="utf-8").splitlines()
mxtup = count_form(kq, 'QSA_MX_KV_DTYPES = ("mxfp8",)')
menu = count_form(kq, '        "mxfp8",')
rms1 = count_form(kq, '                    "QSA main-KV cache: format=%s slot_bytes=%d "')
rms2 = count_form(kq, '                    "page_bytes=%d source=cache_dtype",')
mlimp = count_form(kq, '            from vllm_gaudi.xpu.patches.mx_kv.mx_layout import slot_bytes')
msimp = count_form(kq, '            from vllm_gaudi.xpu.patches.mx_kv.triton_mx_store import mx_store')
scb = count_form(kq, '                state_content_bytes=self.mx_slot_bytes,')
pool = count_form(kq, '            pool = kv_cache.transpose(1, 2)')
ksn = count_form(kq, '                k_scale=None,')
mxt = count_form(kq, '                mx_m8=True,')
assert mxtup == 1, "QSA_MX_KV_DTYPES count {} != 1".format(mxtup)
assert menu == 1, "menu mxfp8 count {} != 1".format(menu)
assert rms1 == 1, "record line 1 count {} != 1".format(rms1)
assert rms2 == 1, "record line 2 count {} != 1".format(rms2)
assert mlimp == 1, "mx_layout import count {} != 1".format(mlimp)
assert msimp == 1, "mx_store import count {} != 1".format(msimp)
assert scb == 1, "spec state_content_bytes count {} != 1".format(scb)
assert pool == 1, "MX pool transpose count {} != 1".format(pool)
assert ksn == 1, "k_scale=None count {} != 1".format(ksn)
assert mxt == 1, "mx_m8=True count {} != 1".format(mxt)
print("P74F_QSA_FORM_OK the r375 wiring lives in the installed backend"
      " (tuple x1, menu x1, record x2 lines, mx_layout x1, mx_store x1,"
      " spec x1, pool x1, scale-free call x2 lines)")

ko = (SP / "vllm_gaudi/xpu/qwen4/ops/qsa.py").read_text(
    encoding="utf-8").splitlines()
kxt = count_form(ko, "    MX_M8: tl.constexpr,")
kbr = count_form(ko, "        if MX_M8:")
klw = count_form(ko, "        MX_M8=mx_m8,")
dsig = count_form(ko, "    mx_m8: bool = False,")
dimp = count_form(ko, "        from vllm_gaudi.xpu.patches.mx_kv.mx_layout import slot_bytes")
vfree = count_form(ko, '                "QSA mxfp8 KV cache is scale-free: pass no k_scale/v_scale")')
vsb = count_form(ko, '            raise ValueError("QSA mxfp8 pool slot bytes do not match head dim")')
assert kxt == 1, "MX_M8 constexpr count {} != 1".format(kxt)
assert kbr == 1, "kernel MX branch count {} != 1".format(kbr)
assert klw == 1, "launch MX_M8 kwarg count {} != 1".format(klw)
assert dsig == 1, "dispatcher mx_m8 param count {} != 1".format(dsig)
assert dimp == 1, "dispatcher mx_layout import count {} != 1".format(dimp)
assert vfree == 1, "scale-free ValueError count {} != 1".format(vfree)
assert vsb == 1, "slot-bytes ValueError count {} != 1".format(vsb)
print("P74F_OPS_FORM_OK the MX_M8 decode branch + the dispatcher"
      " validation live in the installed kernel module")

# 3) THE MX_LAYOUT ARITHMETIC (the record's slot/page bytes, the
# kernel's V-offsets, and the next rungs' geometry all derive from the
# PARAMETRIC source -- never a transcribed constant, the r374 P1
# display-slip law)
from vllm_gaudi.xpu.patches.mx_kv.mx_layout import (  # noqa: E402
    offsets,
    slot_bytes,
)
assert slot_bytes(256, "mxfp8") == 528, \
    "mxfp8 slot {} != 528".format(slot_bytes(256, "mxfp8"))
assert offsets(256, "mxfp8") == {"k": 0, "ks": 256, "v": 264, "vs": 520}, \
    "mxfp8 offsets {} != k0/ks256/v264/vs520".format(offsets(256, "mxfp8"))
assert slot_bytes(256, "mxk8v4") == 400, \
    "mxk8v4 slot {} != 400".format(slot_bytes(256, "mxk8v4"))
assert offsets(256, "mxk8v4") == {"k": 0, "ks": 256, "v": 264, "vs": 392}, \
    "mxk8v4 offsets {} != k0/ks256/v264/vs392".format(offsets(256, "mxk8v4"))
assert slot_bytes(256, "mxfp4") == 272, \
    "mxfp4 slot {} != 272".format(slot_bytes(256, "mxfp4"))
assert offsets(256, "mxfp4") == {"k": 0, "ks": 128, "v": 136, "vs": 264}, \
    "mxfp4 offsets {} != k0/ks128/v136/vs264".format(offsets(256, "mxfp4"))
try:
    slot_bytes(256, "nvfp4")
    raise SystemExit("garbage format RESOLVED silently -- the loud raise is dead")
except ValueError as e:
    assert "nvfp4" in str(e), "ValueError text drifted: {}".format(e)
print("P74F_MXLAYOUT_OK slot/offset arithmetic exact at D=256 (mxfp8"
      " 528B k0/ks256/v264/vs520; mxk8v4 400B; mxfp4 272B -- the next"
      " rungs' geometry; garbage -> ValueError)")

# 4) py_compile the overlays + the whole qwen4 tree (the overlay must
# not break the package)
py_compile.compile(str(SP / "vllm_gaudi/xpu/qwen4/qsa.py"), doraise=True)
py_compile.compile(str(SP / "vllm_gaudi/xpu/qwen4/ops/qsa.py"), doraise=True)
q4py = [p for p in (SP / "vllm_gaudi/xpu/qwen4").rglob("*.py")]
assert len(q4py) == 18, "qwen4 .py count {} != 18".format(len(q4py))
for p in sorted(q4py):
    py_compile.compile(str(p), doraise=True)
print("P74F_PYCOMPILE_OK xpu/qwen4/qsa.py + ops/qsa.py + the qwen4"
      " tree 18 .py")

# 5) the inherited chain re-proofs: the registration + the adapter +
# the r372 idx-dtype resolver (the overlay touched only the two qsa
# files -- these prove the package still imports and wires cleanly on
# top of the new bytes)
import vllm_gaudi.models as m  # noqa: E402
assert m._HPU_AVAILABLE is False, "expected no habana on the arc image"
m.register_model()
from vllm.model_executor.models.registry import ModelRegistry  # noqa: E402
for name in ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration",
             "Qwen4ExpMTP", "Qwen4MoeForConditionalGeneration"):
    assert name in ModelRegistry.models, "unregistered: " + name
print("P74F_REGISTRATION_OK 4 lazy paths live in ModelRegistry")
from vllm.transformers_utils.config import _CONFIG_REGISTRY  # noqa: E402
assert "qwen4_moe" in _CONFIG_REGISTRY, "adapter not applied"
assert _CONFIG_REGISTRY["qwen4_moe"].model_type == "qwen4_moe"
print("P74F_ADAPTER_OK qwen4_moe registered")
import os  # noqa: E402
import torch  # noqa: E402
from vllm_gaudi.xpu.qwen4.indexer_qsa import (  # noqa: E402
    resolve_indexer_kv_dtype,
)
os.environ.pop("VLLM_QSA_INDEXER_KV_DTYPE", None)
dt, src = resolve_indexer_kv_dtype()
assert dt is torch.bfloat16 and src == "auto", \
    "unset resolve {} {} != bfloat16/auto".format(dt, src)
os.environ["VLLM_QSA_INDEXER_KV_DTYPE"] = "fp8"
dt, src = resolve_indexer_kv_dtype()
assert dt is torch.float8_e4m3fn and src == "fp8", \
    "fp8 resolve {} {} != float8_e4m3fn/fp8".format(dt, src)
os.environ.pop("VLLM_QSA_INDEXER_KV_DTYPE", None)
print("P74F_IDXDTYPE_OK the r372 resolver still resolves (unset ->"
      " bfloat16/auto; fp8 -> float8_e4m3fn)")
print("P74F_IMAGE_ASSERTS_OK")
ASSERT_EOF

cat > "$CTX/Dockerfile" <<DOCKERFILE_EOF
# SPDX-License-Identifier: Apache-2.0
# Dockerfile.p74f (r375) -- P7.6 MX-KV CANDIDATE: p74e + the 2-file qsa
# overlay of the \${FORK_SHA} content commit: THE MXFP8 PACKED MAIN-KV
# MODE (selection via --kv-cache-dtype mxfp8 -- the dense MX lane's own
# CLI surface; the mode branches INSIDE the existing QSA backend, never
# a new registry member; defaults byte-identical; mxk8v4/mxfp4 refused
# until their own rungs). THE READ: forward_qsa's early MX return (ONE
# uint8 pool view for K and V -- the IEXP_QSA_DENSE dense fast path
# becomes unreachable under MX, the r373 5b landmine, the rung's FIRST
# correctness gate). THE DECODE: the split-K kernel's MX_M8 inline-E8M0
# branch (scale-free -- the group scales travel in-slot; the MQA paged
# kernel needs no branch: it walks the compressed indexer cache, never
# the main-KV pool -- the r373 D3 conflation corrected by omission).
# THE STORE: triton_mx_store at the QSA geometry (the r374 P3
# bit-exact proof). THE SPEC + THE RECORD:
# FullAttentionSpec(dtype=uint8, state_content_bytes=528) consumed
# verbatim by the wheel's page byte math (r374 P5: 574,464 vs the fp8
# champion's 557,056 B/page, 1.03125x) + the construction-time record
# in the engine's voice x2 ranks. In-image asserts: the overlay
# installed byte-identical; the live wiring FORM on the installed
# bytes; the mx_layout arithmetic (slot/offset at D=256 for all three
# formats + the loud ValueError); py_compile over the 18-file qwen4
# tree; the registration/adapter chain + the r372 resolver. Serve
# vehicle UNCHANGED (the r372 build -- ARC_KVDTYPE passes mxfp8
# through verbatim). WORKING CANDIDATE -- NOT a certificate (law 11).
# Wheel + .so pins inherited from p74e.
FROM vllm-arc:v0.30.0-b70-p74e

ARG FORK_SHA=unknown
ARG BUILT=unknown

COPY vllm_gaudi /tmp/p74st/vllm_gaudi
COPY overlay.md5 p74f_image_assert.py /tmp/p74st/

RUN set -euxo pipefail; \\
    SP=/opt/venv/lib/python3.12/site-packages; \\
    cp /tmp/p74st/vllm_gaudi/xpu/qwen4/qsa.py \\
       \$SP/vllm_gaudi/xpu/qwen4/qsa.py; \\
    cp /tmp/p74st/vllm_gaudi/xpu/qwen4/ops/qsa.py \\
       \$SP/vllm_gaudi/xpu/qwen4/ops/qsa.py; \\
    find \$SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + || true; \\
    export LD_LIBRARY_PATH=/opt/venv/lib:\$SP/torch/lib; \\
    /opt/venv/bin/python /tmp/p74st/p74f_image_assert.py; \\
    { cat /etc/vllm-arc/IMAGE_MANIFEST; \\
      echo "p74f=P7.6 MX-KV CANDIDATE -- p74e + the 2-file qsa overlay of the \${FORK_SHA} content commit: THE MXFP8 PACKED MAIN-KV MODE (selection via --kv-cache-dtype mxfp8, the dense MX lane's own CLI surface; the mode branches INSIDE the existing QSA backend, never a new registry member; defaults byte-identical; mxk8v4/mxfp4 refused until their own rungs). THE READ: forward_qsa's early MX return feeds ONE uint8 pool view to both k_cache and v_cache (the HND pool transposed NHD exactly as the bf16/fp8 path), making the IEXP_QSA_DENSE dense fast path UNREACHABLE under MX (flash_attn_varlen has no packed-slot cache-dtype term -- the r373 5b landmine, the rung's FIRST correctness gate). THE DECODE: the split-K kernel's MX_M8 constexpr branch decodes every tile in place (bitcast e4m3 -> f32 widen -> x exp2(code - 127) -> bf16, the r374-proven E8M0 idiom), group scales read in-slot, NO k_scale/v_scale anywhere (the scale-free law); the MQA paged kernel needs no branch (it walks the compressed indexer cache, never the main-KV pool -- the r373 D3 conflation corrected by omission). THE STORE: triton_mx_store at the QSA geometry (the r374 P3 bit-exact proof; negative slots skipped inside the kernel, the P6.47 guard). THE SPEC: FullAttentionSpec(dtype=uint8, state_content_bytes=528) consumed verbatim by the wheel's page byte math (r374 P5: 574,464 vs the fp8 champion's 557,056 B/page, 1.03125x -- the FIDELITY format, the byte win NOT the claim at this geometry). THE RECORD: 'QSA main-KV cache: format=%s slot_bytes=%d page_bytes=%d source=cache_dtype', one logger.info per worker process (the indexer_qsa.py:221 latch idiom, x2 ranks at TP2). In-image asserts: the overlay installed byte-identical; the live wiring FORM on the installed bytes; the mx_layout arithmetic at D=256 (mxfp8 528 / mxk8v4 400 / mxfp4 272 + offsets + the loud ValueError); py_compile over the 18-file qwen4 tree; the registration/adapter chain + the r372 resolver. Serve vehicle UNCHANGED (the r372 build e344f6fa -- ARC_KVDTYPE passes mxfp8 through verbatim). WORKING CANDIDATE -- NOT a certificate (law 11)."; \\
      echo "p74f_fork_sha=\${FORK_SHA}"; \\
      echo "p74f_built=\${BUILT}"; \\
      echo "p74f_built_by=r375"; \\
      echo "p74f_parent=p74e_fork_sha=$P74E_SHA"; \\
      echo "p74f_grandparent=p74d_fork_sha=$P74D_SHA"; \\
    } > /etc/vllm-arc/IMAGE_MANIFEST.p74f; \\
    mv /etc/vllm-arc/IMAGE_MANIFEST.p74f /etc/vllm-arc/IMAGE_MANIFEST; \\
    rm -rf /tmp/p74st; \\
    tail -6 /etc/vllm-arc/IMAGE_MANIFEST
DOCKERFILE_EOF

BUILT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
echo "=== [r375] building $IMG FORK_SHA=$FORK_SHA BUILT=$BUILT (docker build only -- W14 undisturbed) ==="
docker build \
  --build-arg FORK_SHA="$FORK_SHA" \
  --build-arg BUILT="$BUILT" \
  -t "$IMG" \
  "$CTX"
echo "R375_P74F_BUILT $(date -u +%Y-%m-%dT%H:%M:%SZ)"
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'tail -5 /etc/vllm-arc/IMAGE_MANIFEST'
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'cat /etc/vllm-arc/IMAGE_MANIFEST' | grep -q "^p74f_fork_sha=$FORK_SHA\$" \
  || { echo "R375_MANIFEST_FORK_SHA_MISMATCH"; exit 1; }
docker run -i --rm --entrypoint /bin/bash "$IMG" -c \
  'cd /opt/venv/lib/python3.12/site-packages && md5sum -c -' \
  < "$CTX/overlay.md5" \
  || { echo "R375_INSTALLED_BYTES_MISMATCH"; exit 1; }
echo "R375_IMAGE_OK $IMG p74f_fork_sha=$FORK_SHA (2 files verified installed, the r375 mxfp8 packed main-KV wiring live)"
echo "R375_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) -- P7.6 MX-KV candidate cut; NEXT: the MX-KV A/B leg (cell A ARC_KVDTYPE=mxfp8, cell B ARC_KVDTYPE=fp8_e4m3 the champion identity, both at the idx-fp8 champion posture -- the construction record x2 per cell, the pool delta MEASURED, the full posture set riding; W14 restore discipline)"
