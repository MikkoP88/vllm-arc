#!/usr/bin/env bash
# r377_ship_p74h.sh -- ship the P7.6(g) mxfp4 main-KV image delta to the
# rig (the staging step BEFORE tools/ar/r377_build_p74h.sh runs there).
#
# WHY THIS RUNG (the parity menu's KV half COMPLETED: the max-capacity
# rung, every mechanism r374-P8A-proven at the REAL QSA geometry):
# mxfp4 packs BOTH sides as e2m1 nibbles -- the 272 B slot at D=256 =
# 0.53125x the fp8 champion's 512 B (mx_layout the parametric source of
# truth: offsets(256, "mxfp4") = {k:0, ks:128, v:136, vs:264}), so the
# pool arithmetic promises ~1,081,636 = 574,619 x 512/272 tokens -- the
# 1.88x capacity gain, MEASURED at the leg, never promised by the gate.
# The 4-bit-K quality question is THIS lane's own measurement at the
# P7.8 faces -- never the dense lane's recorded caveat transferred.
# Zero new kernels, pure WIRING on the r375/r376 packed mode: the K-side
# 4-bit decode leg (the MX_K4 constexpr branch -- the dense kernel's
# certified K4 join form, DERIVED not transcribed) + the V-region offset
# parametrization (v_off = (D//2 if K4 else D) + D/32, the dense
# kernel's own v_off line) + the impossible-pair refusal; the store and
# the spec RIDE FREE (triton_mx_store's want-map already covers all
# three formats; state_content_bytes derives from mx_layout).
#
# THE TRANSPOSED-K JOIN-SCRAMBLE HAZARD caught at the r377
# FORM-derivation pass BEFORE any GPU spend (the r376a derive-never-
# transcribe law class, one subtler door): this kernel's K tile is
# TRANSPOSED ((HEAD_DIM, BLOCK_N) via dim_offsets[:, None]), and
# tl.join's new axis is LAST, so the reshape to (BLOCK_N, HEAD_DIM) is
# element-exact only with the K axis ADJACENT -- a join on the
# transposed tile would merge the join axis with the non-adjacent
# token axis and SCRAMBLE silently. The certified path the pin carries:
# the K nibble load in the (BLOCK_N, HEAD_DIM // 2) orientation (this
# kernel's own v_slot idiom, ONE byte per two elements), the lo/hi
# join + reshape + the in-slot E8M0 scale multiply, then tl.trans for
# the scores dot (the dense kernel's own idiom), producing exactly the
# (HEAD_DIM, BLOCK_N) keys orientation every existing branch emits.
#
# THE SERVE VEHICLE IS UNCHANGED THIS RUNG (the r375/r376 precedent):
# --kv-cache-dtype passes through ARC_KVDTYPE verbatim and the
# platform's P6.47 leg-B patch already appends "mxfp4" to the wheel's
# CacheDType Literal at register time -- so the r372 serve build
# e344f6fa95a20a626416155eab87a0bf carries the cell with ZERO
# serve-side edits (the md5 is re-verified both sides anyway).
#
# WHAT SHIPS (md5-verified in SEPARATE ssh calls -- the ssh-ship-race
# law):
#   - the 2-file qsa delta tarball + .md5 sidecar, cut from the
#     COMMITTED bytes via git archive (vllm_gaudi/xpu/qwen4/qsa.py +
#     vllm_gaudi/xpu/qwen4/ops/qsa.py -- the ONLY vllm_gaudi bytes that
#     differ from the p74g content commit 7c6bdf08; the r376 close-out
#     banks/docs ride the tree but never the image);
#   - tools/ar/r377_build_p74h.sh (the rig-side build runner);
#   - tools/serve_arc_b70.sh (UNCHANGED -- the r372 build; md5 == the
#     leg's SERVE_MD5 pin, re-verified from the committed bytes);
#   - tools/ar/r377_mx_ab.sh (the two-cell A/B leg runner: cell A
#     ARC_KVDTYPE=mxfp4 the rung's cell, cell B ARC_KVDTYPE=fp8_e4m3
#     the champion identity -- both cells at the r372-validated idx-fp8
#     champion posture so the ONE axis is the main-KV dtype).
#
# Provenance/laws: the overlay follows the r300 staged-delta pattern
# (a CONTENT pin, never a HEAD pin). WORKING CANDIDATE, not a
# certificate (law 11): the candidate may exist ungated; the
# certificate is the cut.
#
# Then build + launch in SEPARATE ssh calls:
#   ARC_RIG=root@<rig> tools/ar/r377_ship_p74h.sh
#   ssh rig: nohup setsid bash /root/build/r377_build_p74h.sh \
#     > /root/build/p74h_r377_build.log 2>&1 &
#   ssh rig: (after the build prints R377_DONE) the leg launch per the
#     r377_mx_ab.sh header.
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/p74stage_r377
PINNED_SHA=1a6b9123f428ca9f7647f10672bd92804caf4808
P74G_SHA=7c6bdf08aac14f544ae3f4d5441831132932d268
QSAF=vllm_gaudi/xpu/qwen4/qsa.py
OQSAF=vllm_gaudi/xpu/qwen4/ops/qsa.py
SERVE_MD5=e344f6fa95a20a626416155eab87a0bf   # the r372 build (UNCHANGED this rung)
LEG_MD5=$(md5sum "$REPO/tools/ar/r377_mx_ab.sh" | cut -d' ' -f1)
BUILD_MD5=$(md5sum "$REPO/tools/ar/r377_build_p74h.sh" | cut -d' ' -f1)

echo "== r377 P7.6(g) mxfp4 ship (the 2-file qsa delta + the build runner + the UNCHANGED r372 serve build + the A/B leg runner)"
# content-pin, never HEAD-pin (the r300 law: ships exactly the landed
# bytes whatever later rungs do to the tree tip)
for f in "$QSAF" "$OQSAF" tools/ar/r377_ship_p74h.sh tools/ar/r377_build_p74h.sh \
         tools/serve_arc_b70.sh tools/ar/r377_mx_ab.sh; do
  [ -f "$REPO/$f" ] || { echo "R377_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R377_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done
# the two overlay files must match the content pin EXACTLY (byte law)
for f in "$QSAF" "$OQSAF"; do
  git -C "$REPO" diff --quiet "$PINNED_SHA" -- "$f" \
    || { echo "R377_SHIP_REFUSED ($f differs from the content commit $PINNED_SHA)"; exit 1; }
done
# the 2-file overlay law, hard-gated: the vllm_gaudi delta from the p74g
# content commit to the pin names EXACTLY these two files
DELTA_N=$(git -C "$REPO" diff --name-only "$P74G_SHA" "$PINNED_SHA" -- vllm_gaudi/ | wc -l)
[ "$DELTA_N" = "2" ] \
  || { echo "R377_SHIP_REFUSED (the p74g->pin vllm_gaudi delta names $DELTA_N files, expected exactly 2)"; exit 1; }
git -C "$REPO" diff --name-only "$P74G_SHA" "$PINNED_SHA" -- vllm_gaudi/ | sort > /tmp/r377_delta.txt
printf '%s\n%s\n' "$QSAF" "$OQSAF" | sort > /tmp/r377_want.txt
diff /tmp/r377_delta.txt /tmp/r377_want.txt \
  || { echo "R377_SHIP_REFUSED (the delta set is not exactly qsa.py + ops/qsa.py)"; exit 1; }
echo "R377_DELTA_OK (p74g $P74G_SHA -> pin $PINNED_SHA: exactly 2 vllm_gaudi files, qsa.py + ops/qsa.py)"

# the pinned qsa.py must really carry the r377 wiring: the 3-entry tuple
# + all three menu entries + the mx_v4/mx_k4 flag pairs + the record +
# the spec + the store + the MX read (byte-form keys, the r363b law)
PIN_Q=$(git -C "$REPO" show "$PINNED_SHA:$QSAF")
MXTUP=$(printf '%s' "$PIN_Q" | grep -c '^QSA_MX_KV_DTYPES = ("mxfp8", "mxk8v4", "mxfp4")$' || true)
OLDTUP=$(printf '%s' "$PIN_Q" | grep -c '^QSA_MX_KV_DTYPES = ("mxfp8", "mxk8v4")$' || true)
MENUG=$(printf '%s' "$PIN_Q" | grep -c '^        "mxfp8",$' || true)
MENUK=$(printf '%s' "$PIN_Q" | grep -c '^        "mxk8v4",$' || true)
MENU4=$(printf '%s' "$PIN_Q" | grep -c '^        "mxfp4",$' || true)
IMPLV4=$(printf '%s' "$PIN_Q" | grep -c '^    mx_v4: bool = False$' || true)
IMPLK4=$(printf '%s' "$PIN_Q" | grep -c '^    mx_k4: bool = False$' || true)
SETV4=$(printf '%s' "$PIN_Q" | grep -c '^            self.mx_v4 = self.kv_cache_dtype == "mxk8v4"$' || true)
SETK4=$(printf '%s' "$PIN_Q" | grep -c '^            self.mx_k4 = self.kv_cache_dtype == "mxfp4"$' || true)
OFFV4=$(printf '%s' "$PIN_Q" | grep -c '^            self.mx_v4 = False$' || true)
OFFK4=$(printf '%s' "$PIN_Q" | grep -c '^            self.mx_k4 = False$' || true)
RMS1=$(printf '%s' "$PIN_Q" | grep -c '^                    "QSA main-KV cache: format=%s slot_bytes=%d "$' || true)
RMS2=$(printf '%s' "$PIN_Q" | grep -c '^                    "page_bytes=%d source=cache_dtype",$' || true)
MLIMP=$(printf '%s' "$PIN_Q" | grep -c '^            from vllm_gaudi.xpu.patches.mx_kv.mx_layout import slot_bytes$' || true)
MSIMP=$(printf '%s' "$PIN_Q" | grep -c '^            from vllm_gaudi.xpu.patches.mx_kv.triton_mx_store import mx_store$' || true)
SCB=$(printf '%s' "$PIN_Q" | grep -c '^                state_content_bytes=self.mx_slot_bytes,$' || true)
POOL=$(printf '%s' "$PIN_Q" | grep -c '^            pool = kv_cache.transpose(1, 2)$' || true)
KSN=$(printf '%s' "$PIN_Q" | grep -c '^                k_scale=None,$' || true)
MXT=$(printf '%s' "$PIN_Q" | grep -c '^                mx_m8=True,$' || true)
V4CALL=$(printf '%s' "$PIN_Q" | grep -c '^                mx_v4=self.mx_v4,$' || true)
K4CALL=$(printf '%s' "$PIN_Q" | grep -c '^                mx_k4=self.mx_k4,$' || true)
OWNERTUP=$(printf '%s' "$PIN_Q" | grep -c '^            \*QSA_MX_KV_DTYPES,$' || true)
[ "$MXTUP" = "1" ] && [ "$OLDTUP" = "0" ] && [ "$MENUG" = "1" ] && [ "$MENUK" = "1" ] \
  && [ "$MENU4" = "1" ] && [ "$IMPLV4" = "1" ] && [ "$IMPLK4" = "1" ] \
  && [ "$SETV4" = "1" ] && [ "$SETK4" = "1" ] && [ "$OFFV4" = "1" ] && [ "$OFFK4" = "1" ] \
  && [ "$RMS1" = "1" ] && [ "$RMS2" = "1" ] \
  && [ "$MLIMP" = "1" ] && [ "$MSIMP" = "1" ] && [ "$SCB" = "1" ] && [ "$POOL" = "1" ] \
  && [ "$KSN" = "1" ] && [ "$MXT" = "1" ] && [ "$V4CALL" = "1" ] && [ "$K4CALL" = "1" ] \
  && [ "$OWNERTUP" = "1" ] \
  || { echo "R377_SHIP_REFUSED (pinned qsa.py FORM wrong: tuple=$MXTUP old_tuple=$OLDTUP menu_g=$MENUG menu_k=$MENUK menu_4=$MENU4 impl_v4=$IMPLV4 impl_k4=$IMPLK4 set_v4=$SETV4 set_k4=$SETK4 off_v4=$OFFV4 off_k4=$OFFK4 record1=$RMS1 record2=$RMS2 mxlayout=$MLIMP mxstore=$MSIMP spec=$SCB pool=$POOL kscale=$KSN mxm8=$MXT v4call=$V4CALL k4call=$K4CALL ownertuple=$OWNERTUP -- not the r377 wiring bytes)"; exit 1; }
echo "R377_PIN_QSA_OK (pinned qsa.py carries the 3-entry tuple + all three menu entries + the mx_v4/mx_k4 flag pairs + the record + the spec + the store + the MX read)"

# the pinned ops/qsa.py must carry the MX_K4 K-side decode leg + the
# V-region parametrization + the impossible-pair refusal + the r376
# MX_V4 leg + the r376a join-width fix (byte-form keys, the r363b law)
PIN_O=$(git -C "$REPO" show "$PINNED_SHA:$OQSAF")
DEIMP=$(printf '%s' "$PIN_O" | grep -c '^from vllm_gaudi.xpu.patches.mx_kv.triton_mx_decode import _mx_dequant_e2m1$' || true)
OLDFMT=$(printf '%s' "$PIN_O" | grep -c '^        fmt = "mxk8v4" if mx_v4 else "mxfp8"$' || true)
KXT=$(printf '%s' "$PIN_O" | grep -c '^    MX_M8: tl.constexpr,$' || true)
KV4XT=$(printf '%s' "$PIN_O" | grep -c '^    MX_V4: tl.constexpr,$' || true)
KK4XT=$(printf '%s' "$PIN_O" | grep -c '^    MX_K4: tl.constexpr,$' || true)
KBR=$(printf '%s' "$PIN_O" | grep -c '^        if MX_M8:$' || true)
KK4BR=$(printf '%s' "$PIN_O" | grep -c '^            if MX_K4:$' || true)
KV4BR=$(printf '%s' "$PIN_O" | grep -c '^            if MX_V4:$' || true)
KLW=$(printf '%s' "$PIN_O" | grep -c '^        MX_M8=mx_m8,$' || true)
KV4LW=$(printf '%s' "$PIN_O" | grep -c '^        MX_V4=mx_v4,$' || true)
KK4LW=$(printf '%s' "$PIN_O" | grep -c '^        MX_K4=mx_k4,$' || true)
DSIG=$(printf '%s' "$PIN_O" | grep -c '^    mx_m8: bool = False,$' || true)
DV4SIG=$(printf '%s' "$PIN_O" | grep -c '^    mx_v4: bool = False,$' || true)
DK4SIG=$(printf '%s' "$PIN_O" | grep -c '^    mx_k4: bool = False,$' || true)
DIMP=$(printf '%s' "$PIN_O" | grep -c '^        from vllm_gaudi.xpu.patches.mx_kv.mx_layout import slot_bytes$' || true)
IMPOSS=$(printf '%s' "$PIN_O" | grep -c '^                    "pass mx_v4 together with mx_k4")$' || true)
FMTK4=$(printf '%s' "$PIN_O" | grep -c '^            fmt = "mxfp4"$' || true)
FMTELIF=$(printf '%s' "$PIN_O" | grep -c '^        elif mx_v4:$' || true)
FMTK8=$(printf '%s' "$PIN_O" | grep -c '^            fmt = "mxk8v4"$' || true)
FMTELSE=$(printf '%s' "$PIN_O" | grep -c '^            fmt = "mxfp8"$' || true)
VFREE=$(printf '%s' "$PIN_O" | grep -c '^                "QSA MX KV cache is scale-free: pass no k_scale/v_scale")$' || true)
VSB=$(printf '%s' "$PIN_O" | grep -c '^            raise ValueError("QSA MX pool slot bytes do not match head dim")$' || true)
KSLOTT=$(printf '%s' "$PIN_O" | grep -c '^                k_slot_t = ($' || true)
KHALF=$(printf '%s' "$PIN_O" | grep -c '^                k_half = tl.load($' || true)
KHALFLOAD=$(printf '%s' "$PIN_O" | grep -c '^                    k_slot_t + tl.arange(0, HEAD_DIM // 2)\[None, :\],$' || true)
KLO=$(printf '%s' "$PIN_O" | grep -c '^                k_lo = _mx_dequant_e2m1(k_half & 0xF)$' || true)
KHI=$(printf '%s' "$PIN_O" | grep -c '^                k_hi = _mx_dequant_e2m1(k_half >> 4)$' || true)
KSCT=$(printf '%s' "$PIN_O" | grep -c '^                k_sc_t = tl.load($' || true)
KTRANS=$(printf '%s' "$PIN_O" | grep -c '^                keys = tl.trans($' || true)
KJOIN=$(printf '%s' "$PIN_O" | grep -c '^                        tl.reshape(tl.join(k_lo, k_hi), (BLOCK_N, HEAD_DIM))$' || true)
VOFF=$(printf '%s' "$PIN_O" | grep -c '^            v_off = (HEAD_DIM // 2 if MX_K4 else HEAD_DIM) + HEAD_DIM // 32$' || true)
HALFLOAD=$(printf '%s' "$PIN_O" | grep -c '^                    + tl.arange(0, HEAD_DIM // 2)\[None, :\],$' || true)
VLO=$(printf '%s' "$PIN_O" | grep -c '^                v_lo = _mx_dequant_e2m1(v_half & 0xF)$' || true)
VHI=$(printf '%s' "$PIN_O" | grep -c '^                v_hi = _mx_dequant_e2m1(v_half >> 4)$' || true)
VJOIN=$(printf '%s' "$PIN_O" | grep -c '^                    tl.reshape(tl.join(v_lo, v_hi), (BLOCK_N, HEAD_DIM))$' || true)
[ "$DEIMP" = "1" ] && [ "$OLDFMT" = "0" ] && [ "$KXT" = "1" ] && [ "$KV4XT" = "1" ] \
  && [ "$KK4XT" = "1" ] && [ "$KBR" = "1" ] && [ "$KK4BR" = "1" ] && [ "$KV4BR" = "1" ] \
  && [ "$KLW" = "1" ] && [ "$KV4LW" = "1" ] && [ "$KK4LW" = "1" ] && [ "$DSIG" = "1" ] \
  && [ "$DV4SIG" = "1" ] && [ "$DK4SIG" = "1" ] && [ "$DIMP" = "1" ] && [ "$IMPOSS" = "1" ] \
  && [ "$FMTK4" = "1" ] && [ "$FMTELIF" = "1" ] && [ "$FMTK8" = "1" ] && [ "$FMTELSE" = "1" ] \
  && [ "$VFREE" = "1" ] && [ "$VSB" = "1" ] && [ "$KSLOTT" = "1" ] && [ "$KHALF" = "1" ] \
  && [ "$KHALFLOAD" = "1" ] && [ "$KLO" = "1" ] && [ "$KHI" = "1" ] && [ "$KSCT" = "1" ] \
  && [ "$KTRANS" = "1" ] && [ "$KJOIN" = "1" ] && [ "$VOFF" = "1" ] && [ "$HALFLOAD" = "1" ] \
  && [ "$VLO" = "1" ] && [ "$VHI" = "1" ] && [ "$VJOIN" = "1" ] \
  || { echo "R377_SHIP_REFUSED (pinned ops/qsa.py FORM wrong: e2m1_import=$DEIMP old_fmt=$OLDFMT mxm8_constexpr=$KXT mxv4_constexpr=$KV4XT mxk4_constexpr=$KK4XT mxm8_branch=$KBR k4_branch=$KK4BR mxv4_branch=$KV4BR mxm8_launch=$KLW mxv4_launch=$KV4LW mxk4_launch=$KK4LW mxm8_sig=$DSIG mxv4_sig=$DV4SIG mxk4_sig=$DK4SIG import=$DIMP impossible_pair=$IMPOSS fmt_k4=$FMTK4 fmt_elif=$FMTELIF fmt_k8=$FMTK8 fmt_else=$FMTELSE scalefree=$VFREE slotbytes=$VSB kslot_t=$KSLOTT k_half=$KHALF k_halfload=$KHALFLOAD k_lo=$KLO k_hi=$KHI k_sc=$KSCT k_trans=$KTRANS k_join=$KJOIN v_off=$VOFF halfload=$HALFLOAD v_lo=$VLO v_hi=$VHI v_join=$VJOIN -- not the r377 wiring bytes)"; exit 1; }
echo "R377_PIN_OPS_OK (pinned ops/qsa.py carries the MX_K4 K-side decode leg + the V-region parametrization + the impossible-pair refusal + the r376 MX_V4 leg + the r376a join-width load)"

# the committed serve_arc_b70.sh must still BE the r372 build (UNCHANGED
# -- the ARC_KVDTYPE pass-through is the vehicle; its md5 is the leg's
# SERVE_MD5 pin)
SV_MD5=$(md5sum "$REPO/tools/serve_arc_b70.sh" | cut -d' ' -f1)
[ "$SV_MD5" = "$SERVE_MD5" ] \
  || { echo "R377_SERVE_REFUSED (committed serve_arc_b70.sh md5 $SV_MD5 != the r372 build $SERVE_MD5 -- this rung ships NO serve-side edit; a drifted serve build must be reconciled before the leg)"; exit 1; }
echo "R377_SERVE_FORM_OK (serve_arc_b70.sh == the r372 build $SERVE_MD5 -- UNCHANGED; ARC_KVDTYPE passes mxfp4 through verbatim)"

TARBALL="$DST/p74h_delta_r377.tar"
LOCAL_TB=$(mktemp -d)/p74h_delta_r377.tar
# -o BEFORE the -- pathspec separator (the r357 archive-order law)
git -C "$REPO" archive --format=tar -o "$LOCAL_TB" "$PINNED_SHA" -- "$QSAF" "$OQSAF"
NFILES=$(git -C "$REPO" archive --format=tar "$PINNED_SHA" -- "$QSAF" "$OQSAF" | tar -tf - | grep -vc '/$')
[ "$NFILES" = "2" ] \
  || { echo "R377_SHIP_REFUSED (archive carries $NFILES files, expected 2)"; exit 1; }
TMD5=$(md5sum "$LOCAL_TB" | cut -d' ' -f1)

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST" < /dev/null
scp -q "$LOCAL_TB" "$RIG:$TARBALL"
echo "$TMD5  p74h_delta_r377.tar" > "$LOCAL_TB.md5"
scp -q "$LOCAL_TB.md5" "$RIG:$TARBALL.md5"
scp -q "$REPO/tools/ar/r377_build_p74h.sh" "$RIG:/root/build/r377_build_p74h.sh"
scp -q "$REPO/tools/serve_arc_b70.sh" "$RIG:/root/build/serve_arc_b70.sh"
scp -q "$REPO/tools/ar/r377_mx_ab.sh" "$RIG:/root/build/r377_mx_ab.sh"

R=$(ssh "$RIG" "md5sum $TARBALL | cut -d' ' -f1" < /dev/null)
[ "$R" = "$TMD5" ] \
  || { echo "R377_SHIP_MD5_MISMATCH p74h_delta_r377.tar rig=$R local=$TMD5"; exit 1; }
echo "R377_SHIP_MD5_OK p74h_delta_r377.tar $TMD5"
R=$(ssh "$RIG" "cat $TARBALL.md5" < /dev/null)
[ "$R" = "$TMD5  p74h_delta_r377.tar" ] \
  || { echo "R377_SHIP_MD5_MISMATCH sidecar rig='$R' local='$TMD5  p74h_delta_r377.tar'"; exit 1; }
for pair in "tools/ar/r377_build_p74h.sh /root/build/r377_build_p74h.sh" \
            "tools/serve_arc_b70.sh /root/build/serve_arc_b70.sh" \
            "tools/ar/r377_mx_ab.sh /root/build/r377_mx_ab.sh"; do
  set -- $pair
  L=$(md5sum "$REPO/$1" | cut -d' ' -f1)
  R=$(ssh "$RIG" "md5sum $2 | cut -d' ' -f1" < /dev/null)
  [ "$L" = "$R" ] \
    || { echo "R377_SHIP_MD5_MISMATCH $1 rig=$R local=$L"; exit 1; }
  echo "R377_SHIP_MD5_OK $1 $L"
done
echo "R377_SERVE_MD5 $SERVE_MD5 (the r372 serve build -- UNCHANGED this rung; the leg's SERVE_MD5 pin)"
echo "R377_LEG_MD5 $LEG_MD5 (the mxfp4 A/B leg runner)"
echo "R377_BUILD_MD5 $BUILD_MD5 (the rig-side build runner)"
echo "R377_SHIPPED $DST (2 files, tar md5 $TMD5)"
echo "R377_NEXT: build in a SEPARATE ssh call:"
echo "  ssh rig: nohup setsid bash /root/build/r377_build_p74h.sh \\"
echo "    > /root/build/p74h_r377_build.log 2>&1 &"
