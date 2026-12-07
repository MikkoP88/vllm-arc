#!/bin/bash
# r376_build_p74g.sh -- P7.6 mxk8v4 image (run on the rig):
# vllm-arc:v0.30.0-b70-p74g = p74f + the 2-file qsa overlay of the
# 7c6bdf08aac14f544ae3f4d5441831132932d268 content commit:
#   - THE MXK8V4 PACKED MAIN-KV MODE in vllm_gaudi/xpu/qwen4/qsa.py +
#     vllm_gaudi/xpu/qwen4/ops/qsa.py (the ONLY vllm_gaudi bytes that
#     differ from the p74f content commit ad6ce2f1): the BYTE WIN
#     candidate -- K stays e4m3 (the K decode branch byte-identical to
#     the r375 mxfp8 path), V drops to e2m1 nibbles, the 400 B slot =
#     0.78125x the fp8 champion's 512 B (offsets(256, "mxk8v4") =
#     {k:0, ks:256, v:264, vs:392}), selection rides --kv-cache-dtype
#     mxk8v4 (the same CLI surface; QSA_MX_KV_DTYPES extends to
#     ("mxfp8", "mxk8v4"); the mode branches INSIDE the existing QSA
#     backend, never a new registry member; mxfp8 stays byte-identical
#     -- the default-identical law).
#   - THE DECODE: the split-K kernel's MX_V4 constexpr branch unpacks
#     the V nibbles with the dense lane's certified _mx_dequant_e2m1
#     f32 idiom (imported verbatim at module level, the never-restyle
#     law; proven in the r374 P8A store+decode cycle at this exact
#     geometry), the V group scales read in-slot at v_off + D//2 -- NO
#     k_scale/v_scale anywhere (the scale-free law). The r376a
#     join-width fix rides the pin: the nibble payload loads ONE byte
#     per two elements -- (BLOCK_N, HEAD_DIM // 2), the dense lane's
#     certified load-width form (triton_mx_decode.py:1022) -- so the
#     lo/hi join is element-exact and the reshape compiles; the first
#     cut's full-width duplicated load would have died at Triton
#     compile on the first mxk8v4 decode (caught at analysis, before
#     any GPU spend).
#   - THE STORE + THE SPEC RIDE FREE: the dense triton_mx_store
#     infers the format from the slot width (V4=fmt in ("mxfp4",
#     "mxk8v4")) and the spec's state_content_bytes derives from
#     mx_layout.slot_bytes -- so the store writes the 400 B slots and
#     the wheel's page byte math consumes them verbatim (the pool
#     arithmetic: ~735,512 = 574,619 x 512/400 tokens, the 1.28x
#     capacity gain, MEASURED at the leg).
#   - THE RECORD: "QSA main-KV cache: format=%s slot_bytes=%d
#     page_bytes=%d source=cache_dtype" renders format=mxk8v4
#     slot_bytes=400 page_bytes=25600 at the CONSTRUCTION-TIME phase
#     (the r375 phase-truth law: cache_config.block_size still the
#     config default 64 at backend __init__ -- 64 x 1 x 400 = 25600;
#     the post-alignment 1088-page arithmetic is a different boot
#     phase, never the gate's number).
# This build re-proves the edit's FORM against the image's OWN
# INSTALLED bytes (the live wiring-form assert, all 33 r376 forms) +
# the mx_layout ARITHMETIC the record and the kernel offsets depend on
# (slot_bytes and offsets at D=256 for all three formats + the loud
# ValueError on garbage) + the inherited registration/adapter/config
# chain and the r372 idx-dtype resolver (the overlay touches only the
# two qsa files -- the assert re-proves the package still imports and
# registers cleanly). The serve-side vehicle is UNCHANGED (the r372
# build e344f6fa -- ARC_KVDTYPE passes mxk8v4 through verbatim).
# Overlay follows the r300 staged-delta pattern (md5-verified files
# OVER the installed wheel bytes, __pycache__ purged in-image). This is
# a WORKING CANDIDATE, not a certificate -- law 11: a candidate image
# may exist ungated; the certificate is the cut. No container is
# stopped or started by this script (docker build only; W14
# undisturbed). Ship step (separate ssh call, md5-verified both sides)
# staged the delta tarball + sidecar at /root/build/p74stage_r376
# BEFORE this runner (tools/ar/r376_ship_p74g.sh).
set -euo pipefail
R=/root/build
CTX=$R/p74gctx_r376
STAGE=$R/p74stage_r376
IMG=vllm-arc:v0.30.0-b70-p74g
BASE=vllm-arc:v0.30.0-b70-p74f
FORK_SHA=7c6bdf08aac14f544ae3f4d5441831132932d268
P74F_SHA=ad6ce2f1a6a452737664536a888613e0bf30ffec
P74E_SHA=319252535c2f6f4a91eff7007c81ae550ed03528
QSAF=vllm_gaudi/xpu/qwen4/qsa.py
OQSAF=vllm_gaudi/xpu/qwen4/ops/qsa.py

# --- base image refuses: p74f built on the ad6ce2f1 content commit ---
docker image inspect "$BASE" >/dev/null 2>&1 \
  || { echo "R376_NO_BASE (p74f)"; exit 1; }
MFB=$(docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'grep -o "p74f_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1')
[ "$MFB" = "p74f_fork_sha=$P74F_SHA" ] \
  || { echo "R376_BASE_STALE ($MFB -- need p74f built on ad6ce2f1)"; exit 1; }
MBB=$(docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'grep -o "p74f_built_by=[a-z0-9]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1')
[ "$MBB" = "p74f_built_by=r375" ] \
  || { echo "R376_BASE_NOT_R375_BUILT ($MBB)"; exit 1; }
if docker image inspect "$IMG" >/dev/null 2>&1; then
  MFOLD=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
    'grep -o "p74g_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1' 2>/dev/null) || MFOLD=""
  case "$MFOLD" in
    "p74g_fork_sha=$FORK_SHA")
      echo "R376_ALREADY_BUILT ($MFOLD) -- rebuilding the same content commit" ;;
    "")
      echo "R376_PRIOR_TAG_UNMARKED -- refusing to move an unknown image"; exit 1 ;;
    *)
      echo "R376_UNEXPECTED_P74G_TAG ($MFOLD) -- refusing"; exit 1 ;;
  esac
fi

# --- staged delta refuses (the r376 ship step) ---
[ -f "$STAGE/p74g_delta_r376.tar" ] \
  || { echo "R376_NO_STAGED_TARBALL (run the ship step tools/ar/r376_ship_p74g.sh)"; exit 1; }
[ -f "$STAGE/p74g_delta_r376.tar.md5" ] \
  || { echo "R376_NO_STAGED_SIDECAR"; exit 1; }
EXP_MD5=$(cut -d' ' -f1 "$STAGE/p74g_delta_r376.tar.md5")
GOT_MD5=$(md5sum "$STAGE/p74g_delta_r376.tar" | cut -d' ' -f1)
[ "$GOT_MD5" = "$EXP_MD5" ] \
  || { echo "R376_TARBALL_MD5_MISMATCH rig=$GOT_MD5 sidecar=$EXP_MD5"; exit 1; }
echo "R376_STAGE_OK tarball md5-verified ($GOT_MD5)"

# --- build context: extract the committed bytes + the md5 manifest ---
rm -rf "$CTX"
mkdir -p "$CTX"
tar -xf "$STAGE/p74g_delta_r376.tar" -C "$CTX"
[ -f "$CTX/$QSAF" ] \
  || { echo "R376_EXTRACT_MISSING $QSAF"; exit 1; }
[ -f "$CTX/$OQSAF" ] \
  || { echo "R376_EXTRACT_MISSING $OQSAF"; exit 1; }
( cd "$CTX" && md5sum "$QSAF" "$OQSAF" ) > "$CTX/overlay.md5"
[ "$(wc -l < "$CTX/overlay.md5")" = "2" ] \
  || { echo "R376_OVERLAY_MANIFEST_LEN ($(wc -l < "$CTX/overlay.md5")) != 2"; exit 1; }
# the r376 FORM preflight: the staged bytes must carry the wiring
# BEFORE the build spends anything on them (byte-form keys, the r363b
# law)
MXTUP=$(grep -c '^QSA_MX_KV_DTYPES = ("mxfp8", "mxk8v4")$' "$CTX/$QSAF" || true)
MENUG=$(grep -c '^        "mxfp8",$' "$CTX/$QSAF" || true)
MENUK=$(grep -c '^        "mxk8v4",$' "$CTX/$QSAF" || true)
IMPLV4=$(grep -c '^    mx_v4: bool = False$' "$CTX/$QSAF" || true)
SETV4=$(grep -c '^            self.mx_v4 = self.kv_cache_dtype == "mxk8v4"$' "$CTX/$QSAF" || true)
OFFV4=$(grep -c '^            self.mx_v4 = False$' "$CTX/$QSAF" || true)
RMS1=$(grep -c '^                    "QSA main-KV cache: format=%s slot_bytes=%d "$' "$CTX/$QSAF" || true)
RMS2=$(grep -c '^                    "page_bytes=%d source=cache_dtype",$' "$CTX/$QSAF" || true)
MLIMP=$(grep -c '^            from vllm_gaudi.xpu.patches.mx_kv.mx_layout import slot_bytes$' "$CTX/$QSAF" || true)
MSIMP=$(grep -c '^            from vllm_gaudi.xpu.patches.mx_kv.triton_mx_store import mx_store$' "$CTX/$QSAF" || true)
SCB=$(grep -c '^                state_content_bytes=self.mx_slot_bytes,$' "$CTX/$QSAF" || true)
POOL=$(grep -c '^            pool = kv_cache.transpose(1, 2)$' "$CTX/$QSAF" || true)
KSN=$(grep -c '^                k_scale=None,$' "$CTX/$QSAF" || true)
MXT=$(grep -c '^                mx_m8=True,$' "$CTX/$QSAF" || true)
V4CALL=$(grep -c '^                mx_v4=self.mx_v4,$' "$CTX/$QSAF" || true)
OWNERTUP=$(grep -c '^            \*QSA_MX_KV_DTYPES,$' "$CTX/$QSAF" || true)
[ "$MXTUP" = "1" ] && [ "$MENUG" = "1" ] && [ "$MENUK" = "1" ] && [ "$IMPLV4" = "1" ] \
  && [ "$SETV4" = "1" ] && [ "$OFFV4" = "1" ] && [ "$RMS1" = "1" ] && [ "$RMS2" = "1" ] \
  && [ "$MLIMP" = "1" ] && [ "$MSIMP" = "1" ] && [ "$SCB" = "1" ] && [ "$POOL" = "1" ] \
  && [ "$KSN" = "1" ] && [ "$MXT" = "1" ] && [ "$V4CALL" = "1" ] && [ "$OWNERTUP" = "1" ] \
  || { echo "R376_STAGED_QSA_FORM_WRONG (tuple=$MXTUP menu_g=$MENUG menu_k=$MENUK impl_v4=$IMPLV4 set_v4=$SETV4 off_v4=$OFFV4 record1=$RMS1 record2=$RMS2 mxlayout=$MLIMP mxstore=$MSIMP spec=$SCB pool=$POOL kscale=$KSN mxm8=$MXT v4call=$V4CALL ownertuple=$OWNERTUP -- not the r376 wiring bytes)"; exit 1; }
DEIMP=$(grep -c '^from vllm_gaudi.xpu.patches.mx_kv.triton_mx_decode import _mx_dequant_e2m1$' "$CTX/$OQSAF" || true)
KXT=$(grep -c '^    MX_M8: tl.constexpr,$' "$CTX/$OQSAF" || true)
KV4XT=$(grep -c '^    MX_V4: tl.constexpr,$' "$CTX/$OQSAF" || true)
KBR=$(grep -c '^        if MX_M8:$' "$CTX/$OQSAF" || true)
KV4BR=$(grep -c '^            if MX_V4:$' "$CTX/$OQSAF" || true)
KLW=$(grep -c '^        MX_M8=mx_m8,$' "$CTX/$OQSAF" || true)
KV4LW=$(grep -c '^        MX_V4=mx_v4,$' "$CTX/$OQSAF" || true)
DSIG=$(grep -c '^    mx_m8: bool = False,$' "$CTX/$OQSAF" || true)
DV4SIG=$(grep -c '^    mx_v4: bool = False,$' "$CTX/$OQSAF" || true)
DIMP=$(grep -c '^        from vllm_gaudi.xpu.patches.mx_kv.mx_layout import slot_bytes$' "$CTX/$OQSAF" || true)
FMTD=$(grep -c '^        fmt = "mxk8v4" if mx_v4 else "mxfp8"$' "$CTX/$OQSAF" || true)
VFREE=$(grep -c '^                "QSA MX KV cache is scale-free: pass no k_scale/v_scale")$' "$CTX/$OQSAF" || true)
VSB=$(grep -c '^            raise ValueError("QSA MX pool slot bytes do not match head dim")$' "$CTX/$OQSAF" || true)
HALFLOAD=$(grep -c '^                    + tl.arange(0, HEAD_DIM // 2)\[None, :\],$' "$CTX/$OQSAF" || true)
VLO=$(grep -c '^                v_lo = _mx_dequant_e2m1(v_half & 0xF)$' "$CTX/$OQSAF" || true)
VHI=$(grep -c '^                v_hi = _mx_dequant_e2m1(v_half >> 4)$' "$CTX/$OQSAF" || true)
JOIN=$(grep -c '^                    tl.reshape(tl.join(v_lo, v_hi), (BLOCK_N, HEAD_DIM))$' "$CTX/$OQSAF" || true)
[ "$DEIMP" = "1" ] && [ "$KXT" = "1" ] && [ "$KV4XT" = "1" ] && [ "$KBR" = "1" ] \
  && [ "$KV4BR" = "1" ] && [ "$KLW" = "1" ] && [ "$KV4LW" = "1" ] && [ "$DSIG" = "1" ] \
  && [ "$DV4SIG" = "1" ] && [ "$DIMP" = "1" ] && [ "$FMTD" = "1" ] && [ "$VFREE" = "1" ] \
  && [ "$VSB" = "1" ] && [ "$HALFLOAD" = "1" ] && [ "$VLO" = "1" ] && [ "$VHI" = "1" ] \
  && [ "$JOIN" = "1" ] \
  || { echo "R376_STAGED_OPS_FORM_WRONG (e2m1_import=$DEIMP mxm8_constexpr=$KXT mxv4_constexpr=$KV4XT mxm8_branch=$KBR mxv4_branch=$KV4BR mxm8_launch=$KLW mxv4_launch=$KV4LW mxm8_sig=$DSIG mxv4_sig=$DV4SIG import=$DIMP fmt=$FMTD scalefree=$VFREE slotbytes=$VSB halfload=$HALFLOAD vlo=$VLO vhi=$VHI join=$JOIN -- not the r376a-fixed kernel bytes)"; exit 1; }
echo "R376_CONTEXT_OK (2 files extracted, manifest cut, the r376 wiring forms + the r376a join-width fix present)"

# --- the in-image assert (staged as a FILE: no docker-arg escaping) ---
cat > "$CTX/p74g_image_assert.py" <<'ASSERT_EOF'
"""p74g_image_assert.py -- the r376 P7.6-mxk8v4 candidate in-image proof.
Runs INSIDE the image build (byte-staged, not arg-templated). Proves
against the image's OWN INSTALLED bytes: the 2-file qsa overlay
installed byte-identical to the staged committed bytes; the r376
wiring FORM live in the installed modules -- including the r376a
join-width load form and the corrected scale-free message (byte-form
keys, never bare tokens, the r363b law); the mx_layout ARITHMETIC the
record, the kernel offsets, and the next rungs depend on (slot_bytes +
offsets at D=256 for all three formats; the loud ValueError on
garbage); py_compile clean over the qwen4 tree; the inherited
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
print("P74G_BYTES_OK 2 files installed byte-identical (xpu/qwen4/qsa.py"
      " + xpu/qwen4/ops/qsa.py)")

# 2) THE LIVE WIRING-FORM ASSERT: the r376 edit present in the
# INSTALLED modules -- byte-form keys, never bare tokens (r363b law)
def count_form(lines, form):
    return sum(1 for ln in lines if ln == form)

kq = (SP / "vllm_gaudi/xpu/qwen4/qsa.py").read_text(encoding="utf-8").splitlines()
mxtup = count_form(kq, 'QSA_MX_KV_DTYPES = ("mxfp8", "mxk8v4")')
menug = count_form(kq, '        "mxfp8",')
menuk = count_form(kq, '        "mxk8v4",')
implv4 = count_form(kq, '    mx_v4: bool = False')
setv4 = count_form(kq, '            self.mx_v4 = self.kv_cache_dtype == "mxk8v4"')
offv4 = count_form(kq, '            self.mx_v4 = False')
rms1 = count_form(kq, '                    "QSA main-KV cache: format=%s slot_bytes=%d "')
rms2 = count_form(kq, '                    "page_bytes=%d source=cache_dtype",')
mlimp = count_form(kq, '            from vllm_gaudi.xpu.patches.mx_kv.mx_layout import slot_bytes')
msimp = count_form(kq, '            from vllm_gaudi.xpu.patches.mx_kv.triton_mx_store import mx_store')
scb = count_form(kq, '                state_content_bytes=self.mx_slot_bytes,')
pool = count_form(kq, '            pool = kv_cache.transpose(1, 2)')
ksn = count_form(kq, '                k_scale=None,')
mxt = count_form(kq, '                mx_m8=True,')
v4call = count_form(kq, '                mx_v4=self.mx_v4,')
ownertup = count_form(kq, '            *QSA_MX_KV_DTYPES,')
assert mxtup == 1, "QSA_MX_KV_DTYPES count {} != 1".format(mxtup)
assert menug == 1, "menu mxfp8 count {} != 1".format(menug)
assert menuk == 1, "menu mxk8v4 count {} != 1".format(menuk)
assert implv4 == 1, "impl mx_v4 flag count {} != 1".format(implv4)
assert setv4 == 1, "mx_v4 set count {} != 1".format(setv4)
assert offv4 == 1, "mx_v4 off count {} != 1".format(offv4)
assert rms1 == 1, "record line 1 count {} != 1".format(rms1)
assert rms2 == 1, "record line 2 count {} != 1".format(rms2)
assert mlimp == 1, "mx_layout import count {} != 1".format(mlimp)
assert msimp == 1, "mx_store import count {} != 1".format(msimp)
assert scb == 1, "spec state_content_bytes count {} != 1".format(scb)
assert pool == 1, "MX pool transpose count {} != 1".format(pool)
assert ksn == 1, "k_scale=None count {} != 1".format(ksn)
assert mxt == 1, "mx_m8=True count {} != 1".format(mxt)
assert v4call == 1, "mx_v4 dispatch kwarg count {} != 1".format(v4call)
assert ownertup == 1, "owner-gate tuple spread count {} != 1".format(ownertup)
print("P74G_QSA_FORM_OK the r376 wiring lives in the installed backend"
      " (tuple x1, menu mxfp8 x1 + mxk8v4 x1, the mx_v4 flag pair, the"
      " record x2 lines, mx_layout x1, mx_store x1, spec x1, pool x1,"
      " scale-free call x2 lines + the v4 kwarg)")

ko = (SP / "vllm_gaudi/xpu/qwen4/ops/qsa.py").read_text(
    encoding="utf-8").splitlines()
deimp = count_form(ko, "from vllm_gaudi.xpu.patches.mx_kv.triton_mx_decode import _mx_dequant_e2m1")
kxt = count_form(ko, "    MX_M8: tl.constexpr,")
kv4xt = count_form(ko, "    MX_V4: tl.constexpr,")
kbr = count_form(ko, "        if MX_M8:")
kv4br = count_form(ko, "            if MX_V4:")
klw = count_form(ko, "        MX_M8=mx_m8,")
kv4lw = count_form(ko, "        MX_V4=mx_v4,")
dsig = count_form(ko, "    mx_m8: bool = False,")
dv4sig = count_form(ko, "    mx_v4: bool = False,")
dimp = count_form(ko, "        from vllm_gaudi.xpu.patches.mx_kv.mx_layout import slot_bytes")
fmtd = count_form(ko, '        fmt = "mxk8v4" if mx_v4 else "mxfp8"')
vfree = count_form(ko, '                "QSA MX KV cache is scale-free: pass no k_scale/v_scale")')
vsb = count_form(ko, '            raise ValueError("QSA MX pool slot bytes do not match head dim")')
halfload = count_form(ko, "                    + tl.arange(0, HEAD_DIM // 2)[None, :],")
vlo = count_form(ko, "                v_lo = _mx_dequant_e2m1(v_half & 0xF)")
vhi = count_form(ko, "                v_hi = _mx_dequant_e2m1(v_half >> 4)")
join = count_form(ko, "                    tl.reshape(tl.join(v_lo, v_hi), (BLOCK_N, HEAD_DIM))")
assert deimp == 1, "e2m1 module-level import count {} != 1".format(deimp)
assert kxt == 1, "MX_M8 constexpr count {} != 1".format(kxt)
assert kv4xt == 1, "MX_V4 constexpr count {} != 1".format(kv4xt)
assert kbr == 1, "kernel MX_M8 branch count {} != 1".format(kbr)
assert kv4br == 1, "kernel MX_V4 branch count {} != 1".format(kv4br)
assert klw == 1, "launch MX_M8 kwarg count {} != 1".format(klw)
assert kv4lw == 1, "launch MX_V4 kwarg count {} != 1".format(kv4lw)
assert dsig == 1, "dispatcher mx_m8 param count {} != 1".format(dsig)
assert dv4sig == 1, "dispatcher mx_v4 param count {} != 1".format(dv4sig)
assert dimp == 1, "dispatcher mx_layout import count {} != 1".format(dimp)
assert fmtd == 1, "fmt derivation count {} != 1".format(fmtd)
assert vfree == 1, "scale-free ValueError count {} != 1".format(vfree)
assert vsb == 1, "slot-bytes ValueError count {} != 1".format(vsb)
assert halfload == 1, "r376a join-width load count {} != 1".format(halfload)
assert vlo == 1, "v_lo nibble extract count {} != 1".format(vlo)
assert vhi == 1, "v_hi nibble extract count {} != 1".format(vhi)
assert join == 1, "lo/hi join reshape count {} != 1".format(join)
print("P74G_OPS_FORM_OK the MX_V4 decode leg + the r376a join-width"
      " load + the dispatcher validation live in the installed kernel"
      " module")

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
print("P74G_MXLAYOUT_OK slot/offset arithmetic exact at D=256 (mxfp8"
      " 528B k0/ks256/v264/vs520; mxk8v4 400B k0/ks256/v264/vs392 --"
      " the rung's geometry, vs:392 the V-scale offset the kernel's"
      " v_off + D//2 load rides; mxfp4 272B -- the next rung; garbage"
      " -> ValueError)")

# 4) py_compile the overlays + the whole qwen4 tree (the overlay must
# not break the package)
py_compile.compile(str(SP / "vllm_gaudi/xpu/qwen4/qsa.py"), doraise=True)
py_compile.compile(str(SP / "vllm_gaudi/xpu/qwen4/ops/qsa.py"), doraise=True)
q4py = [p for p in (SP / "vllm_gaudi/xpu/qwen4").rglob("*.py")]
assert len(q4py) == 18, "qwen4 .py count {} != 18".format(len(q4py))
for p in sorted(q4py):
    py_compile.compile(str(p), doraise=True)
print("P74G_PYCOMPILE_OK xpu/qwen4/qsa.py + ops/qsa.py + the qwen4"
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
print("P74G_REGISTRATION_OK 4 lazy paths live in ModelRegistry")
from vllm.transformers_utils.config import _CONFIG_REGISTRY  # noqa: E402
assert "qwen4_moe" in _CONFIG_REGISTRY, "adapter not applied"
assert _CONFIG_REGISTRY["qwen4_moe"].model_type == "qwen4_moe"
print("P74G_ADAPTER_OK qwen4_moe registered")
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
print("P74G_IDXDTYPE_OK the r372 resolver still resolves (unset ->"
      " bfloat16/auto; fp8 -> float8_e4m3fn)")
print("P74G_IMAGE_ASSERTS_OK")
ASSERT_EOF

cat > "$CTX/Dockerfile" <<DOCKERFILE_EOF
# SPDX-License-Identifier: Apache-2.0
# Dockerfile.p74g (r376) -- P7.6 MX-KV CANDIDATE: p74f + the 2-file qsa
# overlay of the \${FORK_SHA} content commit: THE MXK8V4 PACKED MAIN-KV
# MODE (selection via --kv-cache-dtype mxk8v4 -- the same CLI surface;
# the mode branches INSIDE the existing QSA backend, never a new
# registry member; mxfp8 stays byte-identical). THE DECODE: the
# split-K kernel's MX_V4 constexpr branch -- K e4m3 byte-identical to
# the r375 path, V e2m1 nibbles via the dense lane's certified
# _mx_dequant_e2m1 with the r376a JOIN-WIDTH load (one byte per two
# elements, the certified load-width form -- the first cut's
# full-width load would have died at Triton compile), group scales
# read in-slot at v_off + D//2, NO k_scale/v_scale anywhere (the
# scale-free law). THE STORE + THE SPEC RIDE FREE (triton_mx_store
# infers the format from the slot width; state_content_bytes derives
# from mx_layout) -- the 400 B slot = 0.78125x the fp8 champion's 512
# B, pool arithmetic ~735,512 = 574,619 x 512/400 tokens (the 1.28x
# capacity gain, MEASURED at the leg). THE RECORD renders
# format=mxk8v4 slot_bytes=400 page_bytes=25600 at the CONSTRUCTION-TIME
# phase (cache_config.block_size still the config default 64 at
# backend __init__ -- the r375 phase-truth law). In-image asserts: the
# overlay installed byte-identical; the 33 live wiring FORMs on the
# installed bytes; the mx_layout arithmetic (slot/offset at D=256 for
# all three formats + the loud ValueError); py_compile over the
# 18-file qwen4 tree; the registration/adapter chain + the r372
# resolver. Serve vehicle UNCHANGED (the r372 build -- ARC_KVDTYPE
# passes mxk8v4 through verbatim). WORKING CANDIDATE -- NOT a
# certificate (law 11). Wheel + .so pins inherited from p74f.
FROM vllm-arc:v0.30.0-b70-p74f

ARG FORK_SHA=unknown
ARG BUILT=unknown

COPY vllm_gaudi /tmp/p74st/vllm_gaudi
COPY overlay.md5 p74g_image_assert.py /tmp/p74st/

RUN set -euxo pipefail; \\
    SP=/opt/venv/lib/python3.12/site-packages; \\
    cp /tmp/p74st/vllm_gaudi/xpu/qwen4/qsa.py \\
       \$SP/vllm_gaudi/xpu/qwen4/qsa.py; \\
    cp /tmp/p74st/vllm_gaudi/xpu/qwen4/ops/qsa.py \\
       \$SP/vllm_gaudi/xpu/qwen4/ops/qsa.py; \\
    find \$SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + || true; \\
    export LD_LIBRARY_PATH=/opt/venv/lib:\$SP/torch/lib; \\
    /opt/venv/bin/python /tmp/p74st/p74g_image_assert.py; \\
    { cat /etc/vllm-arc/IMAGE_MANIFEST; \\
      echo "p74g=P7.6 MX-KV CANDIDATE -- p74f + the 2-file qsa overlay of the \${FORK_SHA} content commit: THE MXK8V4 PACKED MAIN-KV MODE (selection via --kv-cache-dtype mxk8v4, the same CLI surface; QSA_MX_KV_DTYPES extends to (mxfp8, mxk8v4); the mode branches INSIDE the existing QSA backend, never a new registry member; mxfp8 stays byte-identical -- the default-identical law). THE DECODE: the split-K kernel's MX_V4 constexpr branch -- K e4m3 byte-identical to the r375 mxfp8 path, V e2m1 nibbles via the dense lane's certified _mx_dequant_e2m1 f32 idiom imported verbatim at module level (the never-restyle law, proven in the r374 P8A store+decode cycle at this exact geometry: v1 0.000801086 / v2 0.000869751 at slot 400), the V group scales read in-slot at v_off + D//2 (the vs:392 geometry), NO k_scale/v_scale anywhere (the scale-free law). THE r376a JOIN-WIDTH FIX rides the pin: the nibble payload loads ONE byte per two elements -- (BLOCK_N, HEAD_DIM // 2), the dense lane's certified load-width form (triton_mx_decode.py:1022) -- so the lo/hi join is element-exact and the reshape compiles; the first cut's full-width duplicated load (main 2c9334f7) would have died at Triton compile on the first mxk8v4 decode, caught at analysis before any GPU spend (the derive-never-transcribe law). THE STORE + THE SPEC RIDE FREE: triton_mx_store infers the format from the slot width (V4=fmt in (mxfp4, mxk8v4)) and the spec's state_content_bytes derives from mx_layout -- the 400 B slot = 0.78125x the fp8 champion's 512 B, pool arithmetic ~735,512 = 574,619 x 512/400 (the 1.28x capacity gain, MEASURED at the leg, never promised by the gate). THE RECORD: 'QSA main-KV cache: format=%s slot_bytes=%d page_bytes=%d source=cache_dtype' renders format=mxk8v4 slot_bytes=400 page_bytes=25600 at the CONSTRUCTION-TIME phase (cache_config.block_size still the config default 64 at backend __init__ -- the r375 phase-truth law; the post-alignment 1088-page arithmetic is a different boot phase, never the gate's number). mxfp4 stays REFUSED until its own rung. In-image asserts: the overlay installed byte-identical; the 33 live wiring FORMs; the mx_layout arithmetic at D=256 (mxfp8 528 / mxk8v4 400 / mxfp4 272 + offsets + the loud ValueError); py_compile over the 18-file qwen4 tree; the registration/adapter chain + the r372 resolver. Serve vehicle UNCHANGED (the r372 build e344f6fa -- ARC_KVDTYPE passes mxk8v4 through verbatim). WORKING CANDIDATE -- NOT a certificate (law 11)."; \\
      echo "p74g_fork_sha=\${FORK_SHA}"; \\
      echo "p74g_built=\${BUILT}"; \\
      echo "p74g_built_by=r376"; \\
      echo "p74g_parent=p74f_fork_sha=$P74F_SHA"; \\
      echo "p74g_grandparent=p74e_fork_sha=$P74E_SHA"; \\
    } > /etc/vllm-arc/IMAGE_MANIFEST.p74g; \\
    mv /etc/vllm-arc/IMAGE_MANIFEST.p74g /etc/vllm-arc/IMAGE_MANIFEST; \\
    rm -rf /tmp/p74st; \\
    tail -6 /etc/vllm-arc/IMAGE_MANIFEST
DOCKERFILE_EOF

BUILT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
echo "=== [r376] building $IMG FORK_SHA=$FORK_SHA BUILT=$BUILT (docker build only -- W14 undisturbed) ==="
docker build \
  --build-arg FORK_SHA="$FORK_SHA" \
  --build-arg BUILT="$BUILT" \
  -t "$IMG" \
  "$CTX"
echo "R376_P74G_BUILT $(date -u +%Y-%m-%dT%H:%M:%SZ)"
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'tail -5 /etc/vllm-arc/IMAGE_MANIFEST'
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'cat /etc/vllm-arc/IMAGE_MANIFEST' | grep -q "^p74g_fork_sha=$FORK_SHA\$" \
  || { echo "R376_MANIFEST_FORK_SHA_MISMATCH"; exit 1; }
docker run -i --rm --entrypoint /bin/bash "$IMG" -c \
  'cd /opt/venv/lib/python3.12/site-packages && md5sum -c -' \
  < "$CTX/overlay.md5" \
  || { echo "R376_INSTALLED_BYTES_MISMATCH"; exit 1; }
echo "R376_IMAGE_OK $IMG p74g_fork_sha=$FORK_SHA (2 files verified installed, the r376 mxk8v4 packed main-KV wiring live with the r376a join-width fix)"
echo "R376_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) -- P7.6 mxk8v4 candidate cut; NEXT: the mxk8v4 A/B leg (cell A ARC_KVDTYPE=mxk8v4 -- the construction record x2 ranks at page_bytes=25600 the construction-time phase, the pool band expected ~735,512 = the 1.28x capacity gain MEASURED, the 3-prompt battery; cell B ARC_KVDTYPE=fp8_e4m3 the champion identity reproduction; W14 restore discipline)"
