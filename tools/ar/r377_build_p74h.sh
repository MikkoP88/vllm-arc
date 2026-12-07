#!/bin/bash
# r377_build_p74h.sh -- P7.6(g) mxfp4 image (run on the rig):
# vllm-arc:v0.30.0-b70-p74h = p74g + the 2-file qsa overlay of the
# 1a6b9123f428ca9f7647f10672bd92804caf4808 content commit:
#   - THE MXFP4 PACKED MAIN-KV MODE (the max-capacity rung completing
#     the parity menu's KV half) in vllm_gaudi/xpu/qwen4/qsa.py +
#     vllm_gaudi/xpu/qwen4/ops/qsa.py (the ONLY vllm_gaudi bytes that
#     differ from the p74g content commit 7c6bdf08): BOTH sides drop
#     to e2m1 nibbles, the 272 B slot = 0.53125x the fp8 champion's
#     512 B (offsets(256, "mxfp4") = {k:0, ks:128, v:136, vs:264}),
#     selection rides --kv-cache-dtype mxfp4 (the same CLI surface;
#     QSA_MX_KV_DTYPES extends to ("mxfp8", "mxk8v4", "mxfp4"); the
#     mode branches INSIDE the existing QSA backend, never a new
#     registry member; mxfp8/mxk8v4 stay byte-identical -- the
#     default-identical law per flag).
#   - THE K LEG (the rung's only kernel edit -- the dense kernel's
#     certified K4 form, DERIVED not transcribed): the MX_K4 constexpr
#     branch loads the K nibble payload in the (BLOCK_N, HEAD_DIM // 2)
#     orientation -- ONE byte per two elements, this kernel's own
#     v_slot idiom, and REQUIRED: tl.join's new axis is LAST, so the
#     reshape to (BLOCK_N, HEAD_DIM) is element-exact only with the K
#     axis ADJACENT -- a join on this kernel's transposed (HEAD_DIM,
#     BLOCK_N) K tile would merge the join axis with the non-adjacent
#     token axis and SCRAMBLE (the r376a element-exactness law in a
#     subtler form, caught at the r377 FORM-derivation pass BEFORE any
#     GPU spend); the lo/hi join + reshape + the in-slot E8M0 scale
#     multiply reuse _mx_dequant_e2m1, then tl.trans for the scores
#     dot (the dense kernel's own idiom), producing exactly the
#     (HEAD_DIM, BLOCK_N) keys orientation every existing branch emits.
#   - THE V-REGION PARAMETRIZATION: v_off = (D//2 if K4 else D) + D/32
#     -- the dense kernel's own v_off line (mx_layout: V follows
#     [K payload][Ks], so a 4-bit K moves the whole V region up by
#     D//2): mxfp4 renders 136, mxk8v4/mxfp8 keep 264 byte-for-byte.
#     mxfp4's V side IS the MX_V4 nibble branch at the mxfp4 offsets;
#     a k4-without-v4 call would decode e4m3 tiles at mxfp4 offsets
#     (silent garbage) and is REFUSED up front (the impossible-pair
#     ValueError).
#   - THE STORE + THE SPEC RIDE FREE: the dense triton_mx_store's
#     want-map covers all three formats (K4=fmt in ("mxfp4",),
#     V4=fmt in ("mxfp4", "mxk8v4") -- the r374 P8A store+decode cycle
#     bit-exact at slot 272 at the REAL geometry) and the spec's
#     state_content_bytes derives from mx_layout.slot_bytes -- so the
#     store writes the 272 B slots and the wheel's page byte math
#     consumes them verbatim (the pool arithmetic: ~1,081,636 =
#     574,619 x 512/272 tokens, the 1.88x capacity gain, MEASURED at
#     the leg).
#   - THE RECORD: "QSA main-KV cache: format=%s slot_bytes=%d
#     page_bytes=%d source=cache_dtype" renders format=mxfp4
#     slot_bytes=272 page_bytes=17408 at the CONSTRUCTION-TIME phase
#     (the r375 phase-truth law: cache_config.block_size still the
#     config default 64 at backend __init__ -- 64 x 1 x 272 = 17408;
#     the post-alignment 1088-page arithmetic is a different boot
#     phase, never the gate's number).
# This build re-proves the edit's FORM against the image's OWN
# INSTALLED bytes (the live wiring-form assert, all 55 r377 forms: 21
# qsa.py + 34 ops/qsa.py) + the mx_layout ARITHMETIC the record and the
# kernel offsets depend on (slot_bytes and offsets at D=256 for all
# three formats, RE-DERIVED the way the kernel derives them + the loud
# ValueError on garbage) + the inherited registration/adapter/config
# chain and the r372 idx-dtype resolver (the overlay touches only the
# two qsa files -- the assert re-proves the package still imports and
# registers cleanly). The serve-side vehicle is UNCHANGED (the r372
# build e344f6fa -- ARC_KVDTYPE passes mxfp4 through verbatim).
# Overlay follows the r300 staged-delta pattern (md5-verified files
# OVER the installed wheel bytes, __pycache__ purged in-image). This is
# a WORKING CANDIDATE, not a certificate -- law 11: a candidate image
# may exist ungated; the certificate is the cut. No container is
# stopped or started by this script (docker build only; W14
# undisturbed). Ship step (separate ssh call, md5-verified both sides)
# staged the delta tarball + sidecar at /root/build/p74stage_r377
# BEFORE this runner (tools/ar/r377_ship_p74h.sh).
set -euo pipefail
R=/root/build
CTX=$R/p74hctx_r377
STAGE=$R/p74stage_r377
IMG=vllm-arc:v0.30.0-b70-p74h
BASE=vllm-arc:v0.30.0-b70-p74g
FORK_SHA=1a6b9123f428ca9f7647f10672bd92804caf4808
P74G_SHA=7c6bdf08aac14f544ae3f4d5441831132932d268
P74F_SHA=ad6ce2f1a6a452737664536a888613e0bf30ffec
QSAF=vllm_gaudi/xpu/qwen4/qsa.py
OQSAF=vllm_gaudi/xpu/qwen4/ops/qsa.py

# --- base image refuses: p74g built on the 7c6bdf08 content commit ---
docker image inspect "$BASE" >/dev/null 2>&1 \
  || { echo "R377_NO_BASE (p74g)"; exit 1; }
MFB=$(docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'grep -o "p74g_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1')
[ "$MFB" = "p74g_fork_sha=$P74G_SHA" ] \
  || { echo "R377_BASE_STALE ($MFB -- need p74g built on 7c6bdf08)"; exit 1; }
MBB=$(docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'grep -o "p74g_built_by=[a-z0-9]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1')
[ "$MBB" = "p74g_built_by=r376" ] \
  || { echo "R377_BASE_NOT_R376_BUILT ($MBB)"; exit 1; }
if docker image inspect "$IMG" >/dev/null 2>&1; then
  MFOLD=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
    'grep -o "p74h_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1' 2>/dev/null) || MFOLD=""
  case "$MFOLD" in
    "p74h_fork_sha=$FORK_SHA")
      echo "R377_ALREADY_BUILT ($MFOLD) -- rebuilding the same content commit" ;;
    "")
      echo "R377_PRIOR_TAG_UNMARKED -- refusing to move an unknown image"; exit 1 ;;
    *)
      echo "R377_UNEXPECTED_P74H_TAG ($MFOLD) -- refusing"; exit 1 ;;
  esac
fi

# --- staged delta refuses (the r377 ship step) ---
[ -f "$STAGE/p74h_delta_r377.tar" ] \
  || { echo "R377_NO_STAGED_TARBALL (run the ship step tools/ar/r377_ship_p74h.sh)"; exit 1; }
[ -f "$STAGE/p74h_delta_r377.tar.md5" ] \
  || { echo "R377_NO_STAGED_SIDECAR"; exit 1; }
EXP_MD5=$(cut -d' ' -f1 "$STAGE/p74h_delta_r377.tar.md5")
GOT_MD5=$(md5sum "$STAGE/p74h_delta_r377.tar" | cut -d' ' -f1)
[ "$GOT_MD5" = "$EXP_MD5" ] \
  || { echo "R377_TARBALL_MD5_MISMATCH rig=$GOT_MD5 sidecar=$EXP_MD5"; exit 1; }
echo "R377_STAGE_OK tarball md5-verified ($GOT_MD5)"

# --- build context: extract the committed bytes + the md5 manifest ---
rm -rf "$CTX"
mkdir -p "$CTX"
tar -xf "$STAGE/p74h_delta_r377.tar" -C "$CTX"
[ -f "$CTX/$QSAF" ] \
  || { echo "R377_EXTRACT_MISSING $QSAF"; exit 1; }
[ -f "$CTX/$OQSAF" ] \
  || { echo "R377_EXTRACT_MISSING $OQSAF"; exit 1; }
( cd "$CTX" && md5sum "$QSAF" "$OQSAF" ) > "$CTX/overlay.md5"
[ "$(wc -l < "$CTX/overlay.md5")" = "2" ] \
  || { echo "R377_OVERLAY_MANIFEST_LEN ($(wc -l < "$CTX/overlay.md5")) != 2"; exit 1; }
# the r377 FORM preflight: the staged bytes must carry the wiring
# BEFORE the build spends anything on them (byte-form keys, the r363b
# law -- the 55-form set the ship proved on the pinned bytes, re-proved
# on the EXTRACTED bytes so a tampered tarball refuses before docker)
MXTUP=$(grep -c '^QSA_MX_KV_DTYPES = ("mxfp8", "mxk8v4", "mxfp4")$' "$CTX/$QSAF" || true)
OLDTUP=$(grep -c '^QSA_MX_KV_DTYPES = ("mxfp8", "mxk8v4")$' "$CTX/$QSAF" || true)
MENUG=$(grep -c '^        "mxfp8",$' "$CTX/$QSAF" || true)
MENUK=$(grep -c '^        "mxk8v4",$' "$CTX/$QSAF" || true)
MENU4=$(grep -c '^        "mxfp4",$' "$CTX/$QSAF" || true)
IMPLV4=$(grep -c '^    mx_v4: bool = False$' "$CTX/$QSAF" || true)
IMPLK4=$(grep -c '^    mx_k4: bool = False$' "$CTX/$QSAF" || true)
SETV4=$(grep -c '^            self.mx_v4 = self.kv_cache_dtype == "mxk8v4"$' "$CTX/$QSAF" || true)
SETK4=$(grep -c '^            self.mx_k4 = self.kv_cache_dtype == "mxfp4"$' "$CTX/$QSAF" || true)
OFFV4=$(grep -c '^            self.mx_v4 = False$' "$CTX/$QSAF" || true)
OFFK4=$(grep -c '^            self.mx_k4 = False$' "$CTX/$QSAF" || true)
RMS1=$(grep -c '^                    "QSA main-KV cache: format=%s slot_bytes=%d "$' "$CTX/$QSAF" || true)
RMS2=$(grep -c '^                    "page_bytes=%d source=cache_dtype",$' "$CTX/$QSAF" || true)
MLIMP=$(grep -c '^            from vllm_gaudi.xpu.patches.mx_kv.mx_layout import slot_bytes$' "$CTX/$QSAF" || true)
MSIMP=$(grep -c '^            from vllm_gaudi.xpu.patches.mx_kv.triton_mx_store import mx_store$' "$CTX/$QSAF" || true)
SCB=$(grep -c '^                state_content_bytes=self.mx_slot_bytes,$' "$CTX/$QSAF" || true)
POOL=$(grep -c '^            pool = kv_cache.transpose(1, 2)$' "$CTX/$QSAF" || true)
KSN=$(grep -c '^                k_scale=None,$' "$CTX/$QSAF" || true)
MXT=$(grep -c '^                mx_m8=True,$' "$CTX/$QSAF" || true)
V4CALL=$(grep -c '^                mx_v4=self.mx_v4,$' "$CTX/$QSAF" || true)
K4CALL=$(grep -c '^                mx_k4=self.mx_k4,$' "$CTX/$QSAF" || true)
OWNERTUP=$(grep -c '^            \*QSA_MX_KV_DTYPES,$' "$CTX/$QSAF" || true)
[ "$MXTUP" = "1" ] && [ "$OLDTUP" = "0" ] && [ "$MENUG" = "1" ] && [ "$MENUK" = "1" ] \
  && [ "$MENU4" = "1" ] && [ "$IMPLV4" = "1" ] && [ "$IMPLK4" = "1" ] \
  && [ "$SETV4" = "1" ] && [ "$SETK4" = "1" ] && [ "$OFFV4" = "1" ] && [ "$OFFK4" = "1" ] \
  && [ "$RMS1" = "1" ] && [ "$RMS2" = "1" ] \
  && [ "$MLIMP" = "1" ] && [ "$MSIMP" = "1" ] && [ "$SCB" = "1" ] && [ "$POOL" = "1" ] \
  && [ "$KSN" = "1" ] && [ "$MXT" = "1" ] && [ "$V4CALL" = "1" ] && [ "$K4CALL" = "1" ] \
  && [ "$OWNERTUP" = "1" ] \
  || { echo "R377_STAGED_QSA_FORM_WRONG (tuple=$MXTUP old_tuple=$OLDTUP menu_g=$MENUG menu_k=$MENUK menu_4=$MENU4 impl_v4=$IMPLV4 impl_k4=$IMPLK4 set_v4=$SETV4 set_k4=$SETK4 off_v4=$OFFV4 off_k4=$OFFK4 record1=$RMS1 record2=$RMS2 mxlayout=$MLIMP mxstore=$MSIMP spec=$SCB pool=$POOL kscale=$KSN mxm8=$MXT v4call=$V4CALL k4call=$K4CALL ownertuple=$OWNERTUP -- not the r377 wiring bytes)"; exit 1; }
DEIMP=$(grep -c '^from vllm_gaudi.xpu.patches.mx_kv.triton_mx_decode import _mx_dequant_e2m1$' "$CTX/$OQSAF" || true)
OLDFMT=$(grep -c '^        fmt = "mxk8v4" if mx_v4 else "mxfp8"$' "$CTX/$OQSAF" || true)
KXT=$(grep -c '^    MX_M8: tl.constexpr,$' "$CTX/$OQSAF" || true)
KV4XT=$(grep -c '^    MX_V4: tl.constexpr,$' "$CTX/$OQSAF" || true)
KK4XT=$(grep -c '^    MX_K4: tl.constexpr,$' "$CTX/$OQSAF" || true)
KBR=$(grep -c '^        if MX_M8:$' "$CTX/$OQSAF" || true)
KK4BR=$(grep -c '^            if MX_K4:$' "$CTX/$OQSAF" || true)
KV4BR=$(grep -c '^            if MX_V4:$' "$CTX/$OQSAF" || true)
KLW=$(grep -c '^        MX_M8=mx_m8,$' "$CTX/$OQSAF" || true)
KV4LW=$(grep -c '^        MX_V4=mx_v4,$' "$CTX/$OQSAF" || true)
KK4LW=$(grep -c '^        MX_K4=mx_k4,$' "$CTX/$OQSAF" || true)
DSIG=$(grep -c '^    mx_m8: bool = False,$' "$CTX/$OQSAF" || true)
DV4SIG=$(grep -c '^    mx_v4: bool = False,$' "$CTX/$OQSAF" || true)
DK4SIG=$(grep -c '^    mx_k4: bool = False,$' "$CTX/$OQSAF" || true)
DIMP=$(grep -c '^        from vllm_gaudi.xpu.patches.mx_kv.mx_layout import slot_bytes$' "$CTX/$OQSAF" || true)
IMPOSS=$(grep -c '^                    "pass mx_v4 together with mx_k4")$' "$CTX/$OQSAF" || true)
FMTK4=$(grep -c '^            fmt = "mxfp4"$' "$CTX/$OQSAF" || true)
FMTELIF=$(grep -c '^        elif mx_v4:$' "$CTX/$OQSAF" || true)
FMTK8=$(grep -c '^            fmt = "mxk8v4"$' "$CTX/$OQSAF" || true)
FMTELSE=$(grep -c '^            fmt = "mxfp8"$' "$CTX/$OQSAF" || true)
VFREE=$(grep -c '^                "QSA MX KV cache is scale-free: pass no k_scale/v_scale")$' "$CTX/$OQSAF" || true)
VSB=$(grep -c '^            raise ValueError("QSA MX pool slot bytes do not match head dim")$' "$CTX/$OQSAF" || true)
KSLOTT=$(grep -c '^                k_slot_t = ($' "$CTX/$OQSAF" || true)
KHALF=$(grep -c '^                k_half = tl.load($' "$CTX/$OQSAF" || true)
KHALFLOAD=$(grep -c '^                    k_slot_t + tl.arange(0, HEAD_DIM // 2)\[None, :\],$' "$CTX/$OQSAF" || true)
KLO=$(grep -c '^                k_lo = _mx_dequant_e2m1(k_half & 0xF)$' "$CTX/$OQSAF" || true)
KHI=$(grep -c '^                k_hi = _mx_dequant_e2m1(k_half >> 4)$' "$CTX/$OQSAF" || true)
KSCT=$(grep -c '^                k_sc_t = tl.load($' "$CTX/$OQSAF" || true)
KTRANS=$(grep -c '^                keys = tl.trans($' "$CTX/$OQSAF" || true)
KJOIN=$(grep -c '^                        tl.reshape(tl.join(k_lo, k_hi), (BLOCK_N, HEAD_DIM))$' "$CTX/$OQSAF" || true)
VOFF=$(grep -c '^            v_off = (HEAD_DIM // 2 if MX_K4 else HEAD_DIM) + HEAD_DIM // 32$' "$CTX/$OQSAF" || true)
HALFLOAD=$(grep -c '^                    + tl.arange(0, HEAD_DIM // 2)\[None, :\],$' "$CTX/$OQSAF" || true)
VLO=$(grep -c '^                v_lo = _mx_dequant_e2m1(v_half & 0xF)$' "$CTX/$OQSAF" || true)
VHI=$(grep -c '^                v_hi = _mx_dequant_e2m1(v_half >> 4)$' "$CTX/$OQSAF" || true)
VJOIN=$(grep -c '^                    tl.reshape(tl.join(v_lo, v_hi), (BLOCK_N, HEAD_DIM))$' "$CTX/$OQSAF" || true)
[ "$DEIMP" = "1" ] && [ "$OLDFMT" = "0" ] && [ "$KXT" = "1" ] && [ "$KV4XT" = "1" ] \
  && [ "$KK4XT" = "1" ] && [ "$KBR" = "1" ] && [ "$KK4BR" = "1" ] && [ "$KV4BR" = "1" ] \
  && [ "$KLW" = "1" ] && [ "$KV4LW" = "1" ] && [ "$KK4LW" = "1" ] && [ "$DSIG" = "1" ] \
  && [ "$DV4SIG" = "1" ] && [ "$DK4SIG" = "1" ] && [ "$DIMP" = "1" ] && [ "$IMPOSS" = "1" ] \
  && [ "$FMTK4" = "1" ] && [ "$FMTELIF" = "1" ] && [ "$FMTK8" = "1" ] && [ "$FMTELSE" = "1" ] \
  && [ "$VFREE" = "1" ] && [ "$VSB" = "1" ] && [ "$KSLOTT" = "1" ] && [ "$KHALF" = "1" ] \
  && [ "$KHALFLOAD" = "1" ] && [ "$KLO" = "1" ] && [ "$KHI" = "1" ] && [ "$KSCT" = "1" ] \
  && [ "$KTRANS" = "1" ] && [ "$KJOIN" = "1" ] && [ "$VOFF" = "1" ] && [ "$HALFLOAD" = "1" ] \
  && [ "$VLO" = "1" ] && [ "$VHI" = "1" ] && [ "$VJOIN" = "1" ] \
  || { echo "R377_STAGED_OPS_FORM_WRONG (e2m1_import=$DEIMP old_fmt=$OLDFMT mxm8_constexpr=$KXT mxv4_constexpr=$KV4XT mxk4_constexpr=$KK4XT mxm8_branch=$KBR k4_branch=$KK4BR mxv4_branch=$KV4BR mxm8_launch=$KLW mxv4_launch=$KV4LW mxk4_launch=$KK4LW mxm8_sig=$DSIG mxv4_sig=$DV4SIG mxk4_sig=$DK4SIG import=$DIMP impossible_pair=$IMPOSS fmt_k4=$FMTK4 fmt_elif=$FMTELIF fmt_k8=$FMTK8 fmt_else=$FMTELSE scalefree=$VFREE slotbytes=$VSB kslot_t=$KSLOTT k_half=$KHALF k_halfload=$KHALFLOAD k_lo=$KLO k_hi=$KHI k_sc=$KSCT k_trans=$KTRANS k_join=$KJOIN v_off=$VOFF halfload=$HALFLOAD v_lo=$VLO v_hi=$VHI v_join=$VJOIN -- not the r377 wiring bytes)"; exit 1; }
echo "R377_CONTEXT_OK (2 files extracted, manifest cut, the 55 r377 wiring forms present: the MX_K4 K leg + the V-region parametrization + the impossible-pair refusal + the r376 MX_V4 leg + the r376a join-width load)"

# --- the in-image assert (staged as a FILE: no docker-arg escaping) ---
cat > "$CTX/p74h_image_assert.py" <<'ASSERT_EOF'
"""p74h_image_assert.py -- the r377 P7.6(g)-mxfp4 candidate in-image
proof. Runs INSIDE the image build (byte-staged, not arg-templated).
Proves against the image's OWN INSTALLED bytes: the 2-file qsa overlay
installed byte-identical to the staged committed bytes; the 55 r377
wiring FORMs live in the installed modules -- the MX_K4 K-side decode
leg (the transposed-K join-scramble hazard's certified path: the
(BLOCK_N, HEAD_DIM // 2) nibble load + the lo/hi join + reshape + the
in-slot E8M0 scales + tl.trans), the V-region offset parametrization,
the impossible-pair refusal, the r376 MX_V4 leg + the r376a join-width
load (byte-form keys, never bare tokens, the r363b law); the mx_layout
ARITHMETIC the record, the kernel offsets, and the pool math depend on
(slot_bytes + offsets at D=256 for all three formats, RE-DERIVED the
way the kernel derives them + the loud ValueError on garbage);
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
print("P74H_BYTES_OK 2 files installed byte-identical (xpu/qwen4/qsa.py"
      " + xpu/qwen4/ops/qsa.py)")

# 2) THE LIVE WIRING-FORM ASSERT: the r377 edit present in the
# INSTALLED modules -- byte-form keys, never bare tokens (r363b law)
def count_form(lines, form):
    return sum(1 for ln in lines if ln == form)

kq = (SP / "vllm_gaudi/xpu/qwen4/qsa.py").read_text(encoding="utf-8").splitlines()
qsa_forms = [
    ('QSA_MX_KV_DTYPES = ("mxfp8", "mxk8v4", "mxfp4")', "3-entry tuple"),
    ('        "mxfp8",', "menu mxfp8"),
    ('        "mxk8v4",', "menu mxk8v4"),
    ('        "mxfp4",', "menu mxfp4"),
    ('    mx_v4: bool = False', "impl mx_v4 flag"),
    ('    mx_k4: bool = False', "impl mx_k4 flag"),
    ('            self.mx_v4 = self.kv_cache_dtype == "mxk8v4"', "mx_v4 set"),
    ('            self.mx_k4 = self.kv_cache_dtype == "mxfp4"', "mx_k4 set"),
    ('            self.mx_v4 = False', "mx_v4 off"),
    ('            self.mx_k4 = False', "mx_k4 off"),
    ('                    "QSA main-KV cache: format=%s slot_bytes=%d "', "record line 1"),
    ('                    "page_bytes=%d source=cache_dtype",', "record line 2"),
    ('            from vllm_gaudi.xpu.patches.mx_kv.mx_layout import slot_bytes', "mx_layout import"),
    ('            from vllm_gaudi.xpu.patches.mx_kv.triton_mx_store import mx_store', "mx_store import"),
    ('                state_content_bytes=self.mx_slot_bytes,', "spec state_content_bytes"),
    ('            pool = kv_cache.transpose(1, 2)', "MX pool transpose"),
    ('                k_scale=None,', "k_scale=None"),
    ('                mx_m8=True,', "mx_m8=True"),
    ('                mx_v4=self.mx_v4,', "mx_v4 dispatch kwarg"),
    ('                mx_k4=self.mx_k4,', "mx_k4 dispatch kwarg"),
    ('            *QSA_MX_KV_DTYPES,', "owner-gate tuple spread"),
]
for form, label in qsa_forms:
    n = count_form(kq, form)
    assert n == 1, "qsa.py {} count {} != 1 ({!r})".format(label, n, form)
old = count_form(kq, 'QSA_MX_KV_DTYPES = ("mxfp8", "mxk8v4")')
assert old == 0, "dead 2-entry tuple still present"
print("P74H_QSA_FORM_OK the r377 wiring lives in the installed backend"
      " (the 3-entry tuple x1, all three menu entries, the mx_v4/mx_k4"
      " flag pairs, the record x2 lines, mx_layout x1, mx_store x1,"
      " spec x1, pool x1, the scale-free call x2 lines + the v4/k4"
      " kwargs; the 2-entry tuple GONE)")

ko = (SP / "vllm_gaudi/xpu/qwen4/ops/qsa.py").read_text(
    encoding="utf-8").splitlines()
ops_forms = [
    ("from vllm_gaudi.xpu.patches.mx_kv.triton_mx_decode import _mx_dequant_e2m1", "e2m1 module-level import"),
    ("    MX_M8: tl.constexpr,", "MX_M8 constexpr"),
    ("    MX_V4: tl.constexpr,", "MX_V4 constexpr"),
    ("    MX_K4: tl.constexpr,", "MX_K4 constexpr"),
    ("        if MX_M8:", "kernel MX_M8 branch"),
    ("            if MX_K4:", "kernel MX_K4 branch"),
    ("            if MX_V4:", "kernel MX_V4 branch"),
    ("        MX_M8=mx_m8,", "launch MX_M8 kwarg"),
    ("        MX_V4=mx_v4,", "launch MX_V4 kwarg"),
    ("        MX_K4=mx_k4,", "launch MX_K4 kwarg"),
    ("    mx_m8: bool = False,", "dispatcher mx_m8 param"),
    ("    mx_v4: bool = False,", "dispatcher mx_v4 param"),
    ("    mx_k4: bool = False,", "dispatcher mx_k4 param"),
    ("        from vllm_gaudi.xpu.patches.mx_kv.mx_layout import slot_bytes", "dispatcher mx_layout import"),
    ('                    "pass mx_v4 together with mx_k4")', "impossible-pair refusal"),
    ('            fmt = "mxfp4"', "fmt mxfp4"),
    ("        elif mx_v4:", "fmt elif"),
    ('            fmt = "mxk8v4"', "fmt mxk8v4"),
    ('            fmt = "mxfp8"', "fmt mxfp8"),
    ('                "QSA MX KV cache is scale-free: pass no k_scale/v_scale")', "scale-free ValueError"),
    ('            raise ValueError("QSA MX pool slot bytes do not match head dim")', "slot-bytes ValueError"),
    ("                k_slot_t = (", "the K transposed-orientation slot base"),
    ("                k_half = tl.load(", "K nibble payload load"),
    ("                    k_slot_t + tl.arange(0, HEAD_DIM // 2)[None, :],", "the K HALFLOAD join-width line"),
    ("                k_lo = _mx_dequant_e2m1(k_half & 0xF)", "k_lo nibble extract"),
    ("                k_hi = _mx_dequant_e2m1(k_half >> 4)", "k_hi nibble extract"),
    ("                k_sc_t = tl.load(", "K group-scale load"),
    ("                keys = tl.trans(", "the K trans for the scores dot"),
    ("                        tl.reshape(tl.join(k_lo, k_hi), (BLOCK_N, HEAD_DIM))", "the K lo/hi join reshape"),
    ("            v_off = (HEAD_DIM // 2 if MX_K4 else HEAD_DIM) + HEAD_DIM // 32", "the V-region offset parametrization"),
    ("                    + tl.arange(0, HEAD_DIM // 2)[None, :],", "r376a join-width load"),
    ("                v_lo = _mx_dequant_e2m1(v_half & 0xF)", "v_lo nibble extract"),
    ("                v_hi = _mx_dequant_e2m1(v_half >> 4)", "v_hi nibble extract"),
    ("                    tl.reshape(tl.join(v_lo, v_hi), (BLOCK_N, HEAD_DIM))", "lo/hi join reshape"),
]
for form, label in ops_forms:
    n = count_form(ko, form)
    assert n == 1, "ops/qsa.py {} count {} != 1 ({!r})".format(label, n, form)
old = count_form(ko, '        fmt = "mxk8v4" if mx_v4 else "mxfp8"')
assert old == 0, "dead one-liner fmt derivation still present"
print("P74H_OPS_FORM_OK the MX_K4 K-side decode leg (the certified"
      " join orientation + tl.trans) + the V-region parametrization +"
      " the impossible-pair refusal + the r376 MX_V4 leg + the r376a"
      " join-width load live in the installed kernel module")

# 3) THE MX_LAYOUT ARITHMETIC (the record's slot/page bytes and the
# kernel's K/V offsets all derive from the PARAMETRIC source -- never a
# transcribed constant, the r374 P1 display-slip law; re-derived HERE
# the way the kernel derives them so the parametrization itself is
# proven against mx_layout for every landed format)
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
D = 256
for fmt, k4, v4 in (("mxfp8", False, False),
                    ("mxk8v4", False, True),
                    ("mxfp4", True, True)):
    v_off = (D // 2 if k4 else D) + D // 32          # the kernel's v_off line
    v_sc_off = v_off + (D // 2 if v4 else D)          # the kernel's V-scale load
    k_sc_off = D // 2 if k4 else D                    # the kernel's K-scale load
    o = offsets(D, fmt)
    assert o["k"] == 0, fmt
    assert o["ks"] == k_sc_off, "{} ks {} != {}".format(fmt, o["ks"], k_sc_off)
    assert o["v"] == v_off, "{} v {} != {}".format(fmt, o["v"], v_off)
    assert o["vs"] == v_sc_off, "{} vs {} != {}".format(fmt, o["vs"], v_sc_off)
    assert v_sc_off + D // 32 == slot_bytes(D, fmt), fmt
try:
    slot_bytes(256, "nvfp4")
    raise SystemExit("garbage format RESOLVED silently -- the loud raise is dead")
except ValueError as e:
    assert "nvfp4" in str(e), "ValueError text drifted: {}".format(e)
print("P74H_MXLAYOUT_OK slot/offset arithmetic exact at D=256 (mxfp8"
      " 528B k0/ks256/v264/vs520; mxk8v4 400B k0/ks256/v264/vs392;"
      " mxfp4 272B k0/ks128/v136/vs264 -- THE RUNG's geometry, the"
      " ks:128 offset the kernel's K-scale load rides and v_off 136 the"
      " V region start; every landed format's offsets RE-DERIVED from"
      " the kernel's own parametric lines; garbage -> ValueError)")

# 4) py_compile the overlays + the whole qwen4 tree (the overlay must
# not break the package)
py_compile.compile(str(SP / "vllm_gaudi/xpu/qwen4/qsa.py"), doraise=True)
py_compile.compile(str(SP / "vllm_gaudi/xpu/qwen4/ops/qsa.py"), doraise=True)
q4py = [p for p in (SP / "vllm_gaudi/xpu/qwen4").rglob("*.py")]
assert len(q4py) == 18, "qwen4 .py count {} != 18".format(len(q4py))
for p in sorted(q4py):
    py_compile.compile(str(p), doraise=True)
print("P74H_PYCOMPILE_OK xpu/qwen4/qsa.py + ops/qsa.py + the qwen4"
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
print("P74H_REGISTRATION_OK 4 lazy paths live in ModelRegistry")
from vllm.transformers_utils.config import _CONFIG_REGISTRY  # noqa: E402
assert "qwen4_moe" in _CONFIG_REGISTRY, "adapter not applied"
assert _CONFIG_REGISTRY["qwen4_moe"].model_type == "qwen4_moe"
print("P74H_ADAPTER_OK qwen4_moe registered")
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
print("P74H_IDXDTYPE_OK the r372 resolver still resolves (unset ->"
      " bfloat16/auto; fp8 -> float8_e4m3fn)")
print("P74H_IMAGE_ASSERTS_OK")
ASSERT_EOF

cat > "$CTX/Dockerfile" <<DOCKERFILE_EOF
# SPDX-License-Identifier: Apache-2.0
# Dockerfile.p74h (r377) -- P7.6(g) MX-KV CANDIDATE: p74g + the 2-file
# qsa overlay of the \${FORK_SHA} content commit: THE MXFP4 PACKED
# MAIN-KV MODE (the max-capacity rung completing the parity menu's KV
# half; selection via --kv-cache-dtype mxfp4 -- the same CLI surface;
# the mode branches INSIDE the existing QSA backend, never a new
# registry member; mxfp8/mxk8v4 stay byte-identical -- the
# default-identical law per flag). THE K LEG: the MX_K4 constexpr
# branch -- the dense kernel's certified K4 join form DERIVED not
# transcribed: the nibble payload loads in the (BLOCK_N, HEAD_DIM // 2)
# orientation (ONE byte per two elements; a join on this kernel's
# transposed K tile would SCRAMBLE -- tl.join's new axis is LAST and
# only reshapes element-exact against the ADJACENT axis, the r376a law
# in a subtler form, caught at the r377 FORM-derivation pass before
# any GPU spend), the lo/hi join + reshape + the in-slot E8M0 scale
# multiply, then tl.trans for the scores dot (the dense kernel's own
# idiom). THE V-REGION PARAMETRIZATION: v_off = (D//2 if K4 else D) +
# D/32, behavior-identical for every landed format; mxfp4's V side IS
# the MX_V4 nibble branch at the mxfp4 offsets, the impossible
# k4-without-v4 pair REFUSED up front. THE STORE + THE SPEC RIDE FREE
# (triton_mx_store's want-map covers all three formats;
# state_content_bytes derives from mx_layout) -- the 272 B slot =
# 0.53125x the fp8 champion's 512 B, pool arithmetic ~1,081,636 =
# 574,619 x 512/272 tokens (the 1.88x capacity gain, MEASURED at the
# leg). THE RECORD renders format=mxfp4 slot_bytes=272 page_bytes=17408
# at the CONSTRUCTION-TIME phase (cache_config.block_size still the
# config default 64 at backend __init__ -- the r375 phase-truth law).
# In-image asserts: the overlay installed byte-identical; the 55 live
# wiring FORMs on the installed bytes; the mx_layout arithmetic at
# D=256 for all three formats RE-DERIVED from the kernel's own
# parametric lines + the loud ValueError; py_compile over the 18-file
# qwen4 tree; the registration/adapter chain + the r372 resolver.
# Serve vehicle UNCHANGED (the r372 build -- ARC_KVDTYPE passes mxfp4
# through verbatim). WORKING CANDIDATE -- NOT a certificate (law 11).
# Wheel + .so pins inherited from p74g.
FROM vllm-arc:v0.30.0-b70-p74g

ARG FORK_SHA=unknown
ARG BUILT=unknown

COPY vllm_gaudi /tmp/p74st/vllm_gaudi
COPY overlay.md5 p74h_image_assert.py /tmp/p74st/

RUN set -euxo pipefail; \\
    SP=/opt/venv/lib/python3.12/site-packages; \\
    cp /tmp/p74st/vllm_gaudi/xpu/qwen4/qsa.py \\
       \$SP/vllm_gaudi/xpu/qwen4/qsa.py; \\
    cp /tmp/p74st/vllm_gaudi/xpu/qwen4/ops/qsa.py \\
       \$SP/vllm_gaudi/xpu/qwen4/ops/qsa.py; \\
    find \$SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + || true; \\
    export LD_LIBRARY_PATH=/opt/venv/lib:\$SP/torch/lib; \\
    /opt/venv/bin/python /tmp/p74st/p74h_image_assert.py; \\
    { cat /etc/vllm-arc/IMAGE_MANIFEST; \\
      echo "p74h=P7.6(g) MX-KV CANDIDATE -- p74g + the 2-file qsa overlay of the \${FORK_SHA} content commit: THE MXFP4 PACKED MAIN-KV MODE, the max-capacity rung completing the parity menu's KV half (BOTH sides drop to e2m1 nibbles: the slot 2D + 2D/32 -> D/2 + D/32 + D/2 + D/32 = 272 B at D=256, 0.53125x the fp8 champion's 512 B; the 4-bit-K quality question this lane measures at the P7.8 faces, never the dense lane's recorded caveat transferred). Selection rides --kv-cache-dtype mxfp4 (the same CLI surface, the platform's CacheDType Literal patch already appending the string -- ZERO platform edits); QSA_MX_KV_DTYPES extends to (mxfp8, mxk8v4, mxfp4) so every parametric consumer picks the format up; the backend menu gains the third entry (64 x 1 x 272 = 17408 at the PRE-alignment record); the impl gains the mx_k4 flag (derived at construction; every landed format keeps the flags it does not use False -- mxfp8 and mxk8v4 call bytes UNCHANGED). THE K LEG (the rung's only kernel edit -- the dense kernel's certified K4 form, derived not transcribed): the MX_K4 constexpr branch loads the K nibble payload in the (BLOCK_N, HEAD_DIM // 2) orientation -- ONE byte per two elements, REQUIRED because tl.join's new axis is LAST so the reshape is element-exact only with the K axis ADJACENT (a join on this kernel's transposed (HEAD_DIM, BLOCK_N) K tile would merge the join axis with the non-adjacent token axis and SCRAMBLE -- the r376a element-exactness law in a subtler form, caught at the r377 FORM-derivation pass before any GPU spend); the lo/hi join + reshape + the in-slot E8M0 scale multiply reuse _mx_dequant_e2m1 with the even-element-low interleave matching the store pack; tl.trans for the scores dot is the dense kernel's own idiom. THE V REGION PARAMETRIZATION: v_off = (HEAD_DIM // 2 if MX_K4 else HEAD_DIM) + HEAD_DIM // 32 -- the dense kernel's own v_off line (mx_layout: V follows [K payload][Ks], so a 4-bit K moves the whole V region up by D//2): mxfp4 renders 136, mxk8v4/mxfp8 keep 264 byte-for-byte; mxfp4's V side IS the MX_V4 nibble branch at the mxfp4 offsets (a k4-without-v4 call would decode e4m3 tiles at mxfp4 offsets and is REFUSED up front, the impossible-pair ValueError). THE STORE + THE SPEC RIDE FREE: triton_mx_store's want-map covers all three formats (K4=fmt in (mxfp4,), V4=fmt in (mxfp4, mxk8v4) -- the r374 P8A store+decode cycle bit-exact at slot 272 at the REAL geometry) and the spec's state_content_bytes derives from mx_layout.slot_bytes -- the pool arithmetic ~1,081,636 = 574,619 x 512/272 (the 1.88x capacity gain, MEASURED at the leg, never promised by the gate). THE RECORD: 'QSA main-KV cache: format=%s slot_bytes=%d page_bytes=%d source=cache_dtype' renders format=mxfp4 slot_bytes=272 page_bytes=17408 at the CONSTRUCTION-TIME phase (cache_config.block_size still the config default 64 at backend __init__ -- the r375 phase-truth law; the post-alignment 1088-page arithmetic is a different boot phase, never the gate's number). In-image asserts: the overlay installed byte-identical; the 55 live wiring FORMs; the mx_layout arithmetic at D=256 (mxfp8 528 / mxk8v4 400 / mxfp4 272 + offsets RE-DERIVED from the kernel's own parametric lines + the loud ValueError); py_compile over the 18-file qwen4 tree; the registration/adapter chain + the r372 resolver. Serve vehicle UNCHANGED (the r372 build e344f6fa -- ARC_KVDTYPE passes mxfp4 through verbatim). WORKING CANDIDATE -- NOT a certificate (law 11)."; \\
      echo "p74h_fork_sha=\${FORK_SHA}"; \\
      echo "p74h_built=\${BUILT}"; \\
      echo "p74h_built_by=r377"; \\
      echo "p74h_parent=p74g_fork_sha=$P74G_SHA"; \\
      echo "p74h_grandparent=p74f_fork_sha=$P74F_SHA"; \\
    } > /etc/vllm-arc/IMAGE_MANIFEST.p74h; \\
    mv /etc/vllm-arc/IMAGE_MANIFEST.p74h /etc/vllm-arc/IMAGE_MANIFEST; \\
    rm -rf /tmp/p74st; \\
    tail -6 /etc/vllm-arc/IMAGE_MANIFEST
DOCKERFILE_EOF

BUILT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
echo "=== [r377] building $IMG FORK_SHA=$FORK_SHA BUILT=$BUILT (docker build only -- W14 undisturbed) ==="
docker build \
  --build-arg FORK_SHA="$FORK_SHA" \
  --build-arg BUILT="$BUILT" \
  -t "$IMG" \
  "$CTX"
echo "R377_P74H_BUILT $(date -u +%Y-%m-%dT%H:%M:%SZ)"
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'tail -5 /etc/vllm-arc/IMAGE_MANIFEST'
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'cat /etc/vllm-arc/IMAGE_MANIFEST' | grep -q "^p74h_fork_sha=$FORK_SHA\$" \
  || { echo "R377_MANIFEST_FORK_SHA_MISMATCH"; exit 1; }
docker run -i --rm --entrypoint /bin/bash "$IMG" -c \
  'cd /opt/venv/lib/python3.12/site-packages && md5sum -c -' \
  < "$CTX/overlay.md5" \
  || { echo "R377_INSTALLED_BYTES_MISMATCH"; exit 1; }
echo "R377_IMAGE_OK $IMG p74h_fork_sha=$FORK_SHA (2 files verified installed, the r377 mxfp4 packed main-KV wiring live with the MX_K4 K leg + the V-region parametrization + the impossible-pair refusal)"
echo "R377_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) -- P7.6(g) mxfp4 candidate cut; NEXT: the mxfp4 A/B leg (cell A ARC_KVDTYPE=mxfp4 -- the construction record x2 ranks at page_bytes=17408 the construction-time phase, the pool band expected ~1,081,636 = the 1.88x capacity gain MEASURED, the 3-prompt battery; cell B ARC_KVDTYPE=fp8_e4m3 the champion identity reproduction; W14 restore discipline)"
