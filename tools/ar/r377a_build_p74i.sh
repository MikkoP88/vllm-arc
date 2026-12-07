#!/bin/bash
# r377a_build_p74i.sh -- the P7.6(g) r377a mxfp4 flag-fix image (run on
# the rig): vllm-arc:v0.30.0-b70-p74i = p74h + the 1-file qsa overlay
# of the 62e9c60c0ce5166ebdab8fad7b583169481490fa content commit (PR
# #361, the mxfp4 caller flag-contract fix -- the ONLY vllm_gaudi
# bytes that differ from the p74h content commit 1a6b9123):
#   - THE FIX (one line): self.mx_v4 = self.kv_cache_dtype in
#     ("mxk8v4", "mxfp4") -- mxfp4's V side IS the MX_V4 nibble branch
#     at the mxfp4 offsets (the dispatcher's documented contract: k4
#     demands v4), so the caller must derive (True, True) for mxfp4.
#     The FIRST p74h leg crashed cell A boot-loud at the engine's own
#     warmup on the impossible-pair refusal (the refusal working as
#     designed -- the defect was the too-narrow caller derivation,
#     invisible to any FORM-shape pass; the new FLAG-CONTRACT derivation
#     pass is the law this rung records). The default-identical law
#     PRESERVED: mxfp8 (False, False) and mxk8v4 (True, False) call
#     bytes UNCHANGED -- the only changed behavior is mxfp4's mx_v4.
#   - ops/qsa.py is BYTE-UNCHANGED p74h->pin (the 1-file delta law,
#     hard-gated at the ship + re-proved here on the extracted-vs-
#     installed bytes); the inherited ops wiring (the MX_K4 K leg, the
#     V-region parametrization, the impossible-pair refusal, the r376
#     MX_V4 leg, the r376a join-width load) is re-proved IN-IMAGE on
#     the INSTALLED bytes.
# This build re-proves the fix's FORM against the image's OWN
# INSTALLED bytes: the in-tuple derivation PRESENT and the p74h narrow
# line PROVEN GONE (the stale-image refusal -- an image carrying the
# defect line must fail the build, the r376a precedent) + the full 21
# qsa forms + the 34 inherited ops forms + the mx_layout ARITHMETIC
# (slot/offsets at D=256 for all three formats, RE-DERIVED the way the
# kernel derives them + the loud ValueError) + the inherited
# registration/adapter chain + the r372 idx-dtype resolver. The
# serve-side vehicle is UNCHANGED (the r372 build e344f6fa).
# Overlay follows the r300 staged-delta pattern. WORKING CANDIDATE,
# not a certificate -- law 11. No container is stopped or started
# (docker build only; W14 undisturbed). Ship step (separate ssh call)
# staged the delta tarball + sidecar at /root/build/p74stage_r377a
# BEFORE this runner (tools/ar/r377a_ship_p74i.sh).
set -euo pipefail
R=/root/build
CTX=$R/p74ictx_r377a
STAGE=$R/p74stage_r377a
IMG=vllm-arc:v0.30.0-b70-p74i
BASE=vllm-arc:v0.30.0-b70-p74h
FORK_SHA=62e9c60c0ce5166ebdab8fad7b583169481490fa
P74H_SHA=1a6b9123f428ca9f7647f10672bd92804caf4808
P74G_SHA=7c6bdf08aac14f544ae3f4d5441831132932d268
QSAF=vllm_gaudi/xpu/qwen4/qsa.py
OQSAF=vllm_gaudi/xpu/qwen4/ops/qsa.py

# --- base image refuses: p74h built on the 1a6b9123 content commit ---
docker image inspect "$BASE" >/dev/null 2>&1 \
  || { echo "R377A_NO_BASE (p74h)"; exit 1; }
MFB=$(docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'grep -o "p74h_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1')
[ "$MFB" = "p74h_fork_sha=$P74H_SHA" ] \
  || { echo "R377A_BASE_STALE ($MFB -- need p74h built on 1a6b9123)"; exit 1; }
MBB=$(docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'grep -o "p74h_built_by=[a-z0-9]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1')
[ "$MBB" = "p74h_built_by=r377" ] \
  || { echo "R377A_BASE_NOT_R377_BUILT ($MBB)"; exit 1; }
if docker image inspect "$IMG" >/dev/null 2>&1; then
  MFOLD=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
    'grep -o "p74i_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1' 2>/dev/null) || MFOLD=""
  case "$MFOLD" in
    "p74i_fork_sha=$FORK_SHA")
      echo "R377A_ALREADY_BUILT ($MFOLD) -- rebuilding the same content commit" ;;
    "")
      echo "R377A_PRIOR_TAG_UNMARKED -- refusing to move an unknown image"; exit 1 ;;
    *)
      echo "R377A_UNEXPECTED_P74I_TAG ($MFOLD) -- refusing"; exit 1 ;;
  esac
fi

# --- staged delta refuses (the r377a ship step) ---
[ -f "$STAGE/p74i_delta_r377a.tar" ] \
  || { echo "R377A_NO_STAGED_TARBALL (run the ship step tools/ar/r377a_ship_p74i.sh)"; exit 1; }
[ -f "$STAGE/p74i_delta_r377a.tar.md5" ] \
  || { echo "R377A_NO_STAGED_SIDECAR"; exit 1; }
EXP_MD5=$(cut -d' ' -f1 "$STAGE/p74i_delta_r377a.tar.md5")
GOT_MD5=$(md5sum "$STAGE/p74i_delta_r377a.tar" | cut -d' ' -f1)
[ "$GOT_MD5" = "$EXP_MD5" ] \
  || { echo "R377A_TARBALL_MD5_MISMATCH rig=$GOT_MD5 sidecar=$EXP_MD5"; exit 1; }
echo "R377A_STAGE_OK tarball md5-verified ($GOT_MD5)"

# --- build context: extract the committed bytes + the md5 manifest ---
rm -rf "$CTX"
mkdir -p "$CTX"
tar -xf "$STAGE/p74i_delta_r377a.tar" -C "$CTX"
[ -f "$CTX/$QSAF" ] \
  || { echo "R377A_EXTRACT_MISSING $QSAF"; exit 1; }
[ ! -f "$CTX/$OQSAF" ] \
  || { echo "R377A_EXTRACT_UNEXPECTED $OQSAF (the overlay is 1 file -- ops/qsa.py is inherited from p74h)"; exit 1; }
( cd "$CTX" && md5sum "$QSAF" ) > "$CTX/overlay.md5"
[ "$(wc -l < "$CTX/overlay.md5")" = "1" ] \
  || { echo "R377A_OVERLAY_MANIFEST_LEN ($(wc -l < "$CTX/overlay.md5")) != 1"; exit 1; }
# the r377a FORM preflight: the staged bytes must carry the FIX (and
# NOT the p74h defect line) BEFORE the build spends anything on them
# (byte-form keys, the r363b law -- the same form set the ship proved
# on the pinned bytes, re-proved on the EXTRACTED bytes)
MXTUP=$(grep -c '^QSA_MX_KV_DTYPES = ("mxfp8", "mxk8v4", "mxfp4")$' "$CTX/$QSAF" || true)
OLDTUP=$(grep -c '^QSA_MX_KV_DTYPES = ("mxfp8", "mxk8v4")$' "$CTX/$QSAF" || true)
MENUG=$(grep -c '^        "mxfp8",$' "$CTX/$QSAF" || true)
MENUK=$(grep -c '^        "mxk8v4",$' "$CTX/$QSAF" || true)
MENU4=$(grep -c '^        "mxfp4",$' "$CTX/$QSAF" || true)
IMPLV4=$(grep -c '^    mx_v4: bool = False$' "$CTX/$QSAF" || true)
IMPLK4=$(grep -c '^    mx_k4: bool = False$' "$CTX/$QSAF" || true)
SETV4=$(grep -c '^            self.mx_v4 = self.kv_cache_dtype in ("mxk8v4", "mxfp4")$' "$CTX/$QSAF" || true)
OLDV4=$(grep -c '^            self.mx_v4 = self.kv_cache_dtype == "mxk8v4"$' "$CTX/$QSAF" || true)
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
  && [ "$SETV4" = "1" ] && [ "$OLDV4" = "0" ] && [ "$SETK4" = "1" ] \
  && [ "$OFFV4" = "1" ] && [ "$OFFK4" = "1" ] \
  && [ "$RMS1" = "1" ] && [ "$RMS2" = "1" ] \
  && [ "$MLIMP" = "1" ] && [ "$MSIMP" = "1" ] && [ "$SCB" = "1" ] && [ "$POOL" = "1" ] \
  && [ "$KSN" = "1" ] && [ "$MXT" = "1" ] && [ "$V4CALL" = "1" ] && [ "$K4CALL" = "1" ] \
  && [ "$OWNERTUP" = "1" ] \
  || { echo "R377A_STAGED_QSA_FORM_WRONG (tuple=$MXTUP old_tuple=$OLDTUP set_v4_in_tuple=$SETV4 old_v4_narrow=$OLDV4 (must be 0 -- the p74h defect line) -- not the r377a fix bytes)"; exit 1; }
echo "R377A_CONTEXT_OK (1 file extracted, manifest cut, the FLAG-CONTRACT fix present with the p74h narrow derivation GONE + the full r377 wiring)"

# --- the in-image assert (staged as a FILE: no docker-arg escaping) ---
cat > "$CTX/p74i_image_assert.py" <<'ASSERT_EOF'
"""p74i_image_assert.py -- the r377a P7.6(g) flag-fix candidate
in-image proof. Runs INSIDE the image build (byte-staged, not
arg-templated). Proves against the image's OWN INSTALLED bytes: the
1-file qsa overlay installed byte-identical to the staged committed
bytes; the FIX form live (the in-tuple mx_v4 derivation) and the p74h
defect form PROVEN GONE (the stale-image refusal); the 21 qsa wiring
forms; the 34 INHERITED ops/qsa.py forms (the MX_K4 K leg, the
V-region parametrization, the impossible-pair refusal, the r376 MX_V4
leg, the r376a join-width load -- byte-form keys, never bare tokens,
the r363b law); the mx_layout ARITHMETIC (slot_bytes + offsets at
D=256 for all three formats, RE-DERIVED the way the kernel derives
them + the loud ValueError on garbage); py_compile clean over the
qwen4 tree; the inherited registration/adapter chain + the r372
idx-dtype resolver. CPU-only (no device dependency)."""
import pathlib
import py_compile

SP = pathlib.Path("/opt/venv/lib/python3.12/site-packages")
ST = pathlib.Path("/tmp/p74st")

# 1) the byte law: the staged file installed byte-identical (1 file)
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
print("P74I_BYTES_OK 1 file installed byte-identical (xpu/qwen4/qsa.py)")

# 2) THE LIVE WIRING-FORM ASSERT: the r377a fix present in the
# INSTALLED module, the p74h defect form GONE -- the stale-image
# refusal (byte-form keys, never bare tokens, the r363b law)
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
    ('            self.mx_v4 = self.kv_cache_dtype in ("mxk8v4", "mxfp4")', "THE FLAG-CONTRACT FIX: the in-tuple mx_v4 derivation"),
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
old = count_form(kq, '            self.mx_v4 = self.kv_cache_dtype == "mxk8v4"')
assert old == 0, "THE P74H DEFECT LINE STILL PRESENT (narrow mx_v4 derivation) -- this image would crash the mxfp4 leg at warmup"
old = count_form(kq, 'QSA_MX_KV_DTYPES = ("mxfp8", "mxk8v4")')
assert old == 0, "dead 2-entry tuple still present"
print("P74I_QSA_FORM_OK the r377a fix lives in the installed backend"
      " (the in-tuple mx_v4 derivation x1, the p74h narrow line GONE,"
      " the full r377 wiring: the 3-entry tuple, all three menu"
      " entries, the flag pairs, the record x2 lines, the spec, the"
      " pool, the scale-free call, the v4/k4 dispatch kwargs)")

# 3) the INHERITED ops/qsa.py forms (byte-unchanged p74h->pin, but
# re-proved HERE on the INSTALLED bytes so a corrupted base refuses)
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
print("P74I_OPS_FORM_OK the inherited MX_K4 K-side decode leg + the"
      " V-region parametrization + the impossible-pair refusal + the"
      " r376 MX_V4 leg + the r376a join-width load live in the"
      " installed kernel module (byte-unchanged from p74h)")

# 4) THE MX_LAYOUT ARITHMETIC (unchanged p74h->pin, re-proved on the
# installed bytes; the record's slot/page bytes and the kernel's K/V
# offsets all derive from the PARAMETRIC source -- never a transcribed
# constant, the r374 P1 display-slip law)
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
print("P74I_MXLAYOUT_OK slot/offset arithmetic exact at D=256 (mxfp8"
      " 528B; mxk8v4 400B; mxfp4 272B k0/ks128/v136/vs264 -- every"
      " landed format's offsets RE-DERIVED from the kernel's own"
      " parametric lines; garbage -> ValueError)")

# 5) py_compile the overlay + the whole qwen4 tree
py_compile.compile(str(SP / "vllm_gaudi/xpu/qwen4/qsa.py"), doraise=True)
py_compile.compile(str(SP / "vllm_gaudi/xpu/qwen4/ops/qsa.py"), doraise=True)
q4py = [p for p in (SP / "vllm_gaudi/xpu/qwen4").rglob("*.py")]
assert len(q4py) == 18, "qwen4 .py count {} != 18".format(len(q4py))
for p in sorted(q4py):
    py_compile.compile(str(p), doraise=True)
print("P74I_PYCOMPILE_OK xpu/qwen4/qsa.py + ops/qsa.py + the qwen4"
      " tree 18 .py")

# 6) the inherited chain re-proofs: the registration + the adapter +
# the r372 idx-dtype resolver
import vllm_gaudi.models as m  # noqa: E402
assert m._HPU_AVAILABLE is False, "expected no habana on the arc image"
m.register_model()
from vllm.model_executor.models.registry import ModelRegistry  # noqa: E402
for name in ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration",
             "Qwen4ExpMTP", "Qwen4MoeForConditionalGeneration"):
    assert name in ModelRegistry.models, "unregistered: " + name
print("P74I_REGISTRATION_OK 4 lazy paths live in ModelRegistry")
from vllm.transformers_utils.config import _CONFIG_REGISTRY  # noqa: E402
assert "qwen4_moe" in _CONFIG_REGISTRY, "adapter not applied"
assert _CONFIG_REGISTRY["qwen4_moe"].model_type == "qwen4_moe"
print("P74I_ADAPTER_OK qwen4_moe registered")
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
print("P74I_IDXDTYPE_OK the r372 resolver still resolves (unset ->"
      " bfloat16/auto; fp8 -> float8_e4m3fn)")
print("P74I_IMAGE_ASSERTS_OK")
ASSERT_EOF

cat > "$CTX/Dockerfile" <<DOCKERFILE_EOF
# SPDX-License-Identifier: Apache-2.0
# Dockerfile.p74i (r377a) -- the P7.6(g) MX-KV FLAG-FIX CANDIDATE:
# p74h + the 1-file qsa overlay of the \${FORK_SHA} content commit (PR
# #361, the mxfp4 caller flag-contract fix): mxfp4's V side IS the
# MX_V4 nibble branch at the mxfp4 offsets, so the caller now derives
# the (mx_v4, mx_k4) = (True, True) tuple the dispatcher's documented
# contract demands -- the FIRST p74h leg crashed cell A boot-loud at
# the engine's own warmup on the impossible-pair refusal (the refusal
# working as designed; the defect was the too-narrow caller derivation
# invisible to any FORM-shape pass -- the FLAG-CONTRACT derivation pass
# is the law this rung records). Default-identical law PRESERVED:
# mxfp8/mxk8v4 call bytes UNCHANGED. ops/qsa.py byte-unchanged
# (inherited from p74h, re-proved in-image). Serve vehicle UNCHANGED
# (the r372 build e344f6fa). WORKING CANDIDATE -- NOT a certificate
# (law 11). Wheel + .so pins inherited from p74h.
FROM vllm-arc:v0.30.0-b70-p74h

ARG FORK_SHA=unknown
ARG BUILT=unknown

COPY vllm_gaudi /tmp/p74st/vllm_gaudi
COPY overlay.md5 p74i_image_assert.py /tmp/p74st/

RUN set -euxo pipefail; \\
    SP=/opt/venv/lib/python3.12/site-packages; \\
    cp /tmp/p74st/vllm_gaudi/xpu/qwen4/qsa.py \\
       \$SP/vllm_gaudi/xpu/qwen4/qsa.py; \\
    find \$SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + || true; \\
    export LD_LIBRARY_PATH=/opt/venv/lib:\$SP/torch/lib; \\
    /opt/venv/bin/python /tmp/p74st/p74i_image_assert.py; \\
    { cat /etc/vllm-arc/IMAGE_MANIFEST; \\
      echo "p74i=P7.6(g) MX-KV FLAG-FIX CANDIDATE -- p74h + the 1-file qsa overlay of the \${FORK_SHA} content commit (PR #361, the mxfp4 caller flag-contract fix): mxfp4's V side IS the MX_V4 nibble branch at the mxfp4 offsets, so the caller derives the (mx_v4, mx_k4) = (True, True) tuple the dispatcher's documented contract demands -- the FIRST p74h leg crashed cell A boot-loud at the engine's own warmup on the impossible-pair refusal (the refusal WORKING AS DESIGNED; the defect was the too-narrow mx_v4 derivation, invisible to any FORM-shape pass -- the FLAG-CONTRACT derivation pass: caller tuple vs dispatcher acceptance map vs kernel geometry vs store want-map, proven per format BEFORE any GPU spend, is the law this rung records). The fix is ONE line: self.mx_v4 = self.kv_cache_dtype in (mxk8v4, mxfp4) -- the default-identical law PRESERVED (mxfp8 (False,False) / mxk8v4 (True,False) call bytes UNCHANGED, the ONLY changed behavior mxfp4's mx_v4). ops/qsa.py BYTE-UNCHANGED p74h->pin (the inherited MX_K4 K leg + the V-region parametrization + the impossible-pair refusal + the r376 MX_V4 leg + the r376a join-width load re-proved in-image on the installed bytes). FIRST-LEG FACTS RIDE THE RECORD: cell A pool 1,004,544 tokens = +74.8% over the champion, the construction records x2 ranks EXACT at format=mxfp4 slot_bytes=272 page_bytes=17408 (the phase-truth corollary held ON RUN 1), cell B the champion identity 574,619 EXACTLY the FOURTH consecutive. In-image asserts: the overlay installed byte-identical; the fix form PRESENT + the p74h defect line PROVEN GONE (the stale-image refusal); the 21 qsa forms + the 34 inherited ops forms; the mx_layout arithmetic at D=256 for all three formats RE-DERIVED from the kernel's own parametric lines + the loud ValueError; py_compile over the 18-file qwen4 tree; the registration/adapter chain + the r372 resolver. Serve vehicle UNCHANGED (the r372 build e344f6fa). WORKING CANDIDATE -- NOT a certificate (law 11)."; \\
      echo "p74i_fork_sha=\${FORK_SHA}"; \\
      echo "p74i_built=\${BUILT}"; \\
      echo "p74i_built_by=r377a"; \\
      echo "p74i_parent=p74h_fork_sha=$P74H_SHA"; \\
      echo "p74i_grandparent=p74g_fork_sha=$P74G_SHA"; \\
    } > /etc/vllm-arc/IMAGE_MANIFEST.p74i; \\
    mv /etc/vllm-arc/IMAGE_MANIFEST.p74i /etc/vllm-arc/IMAGE_MANIFEST; \\
    rm -rf /tmp/p74st; \\
    tail -6 /etc/vllm-arc/IMAGE_MANIFEST
DOCKERFILE_EOF

BUILT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
echo "=== [r377a] building $IMG FORK_SHA=$FORK_SHA BUILT=$BUILT (docker build only -- W14 undisturbed) ==="
docker build \
  --build-arg FORK_SHA="$FORK_SHA" \
  --build-arg BUILT="$BUILT" \
  -t "$IMG" \
  "$CTX"
echo "R377A_P74I_BUILT $(date -u +%Y-%m-%dT%H:%M:%SZ)"
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'tail -5 /etc/vllm-arc/IMAGE_MANIFEST'
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'cat /etc/vllm-arc/IMAGE_MANIFEST' | grep -q "^p74i_fork_sha=$FORK_SHA\$" \
  || { echo "R377A_MANIFEST_FORK_SHA_MISMATCH"; exit 1; }
docker run -i --rm --entrypoint /bin/bash "$IMG" -c \
  'cd /opt/venv/lib/python3.12/site-packages && md5sum -c -' \
  < "$CTX/overlay.md5" \
  || { echo "R377A_INSTALLED_BYTES_MISMATCH"; exit 1; }
echo "R377A_IMAGE_OK $IMG p74i_fork_sha=$FORK_SHA (1 file verified installed, the r377a flag-contract fix live with the p74h defect line GONE + the inherited MX_K4/MX_V4 wiring re-proved on the installed bytes)"
echo "R377A_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) -- P7.6(g) mxfp4 flag-fix candidate cut; NEXT: the mxfp4 A/B re-leg (cell A ARC_KVDTYPE=mxfp4 -- the construction record x2 ranks at page_bytes=17408, the pool band expected ~1,081,636 with the first leg's -77k boot residual as the precedent band, the 3-prompt battery now exercising the FIXED (True, True) tuple; cell B ARC_KVDTYPE=fp8_e4m3 the champion identity; W14 restore discipline)"
