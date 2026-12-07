#!/usr/bin/env bash
# r376_ship_p74g.sh -- ship the P7.6 mxk8v4 main-KV image delta to the rig
# (the staging step BEFORE tools/ar/r376_build_p74g.sh runs there).
#
# WHY THIS RUNG (the r373 survey's verdict + the r374 mechanism proof +
# the r375 mxfp8 wiring, now the SECOND format): the BYTE WIN candidate
# -- mxk8v4 packs K at e4m3 (byte-identical to the r375 mxfp8 K leg)
# and V at e2m1 nibbles, the 400 B slot = 0.78125x the fp8 champion's
# 512 B (mx_layout the parametric source of truth: offsets(256,
# "mxk8v4") = {k:0, ks:256, v:264, vs:392}), so the pool arithmetic
# promises ~735,512 = 574,619 x 512/400 tokens -- a 1.28x capacity
# GAIN, measured at the leg, never promised by the gate. Every
# mechanism r374-P8A-proven at the REAL QSA geometry (D=256, HK=1 kv
# head/GPU at TP2, HQ=8 GQA 8:1, PAGE=1088; the FULL mxk8v4
# store+decode cycle bit-exact at slot 400, v1 0.000801086 / v2
# 0.000869751): the dense lane's triton_mx_store infers the format
# from the slot width (V4=fmt in ("mxfp4", "mxk8v4")), the spec's
# state_content_bytes derives from mx_layout, and the only new wiring
# is the V-side decode leg -- the split-K kernel's MX_V4 constexpr
# branch unpacking the e2m1 nibbles with the dense lane's certified
# _mx_dequant_e2m1 f32 idiom (imported verbatim at module level, the
# never-restyle law) and the V group scales read in-slot at
# v_off + D//2 (the scale-free law: NO k_scale/v_scale anywhere).
#
# THE r376a FIX RIDES THE PIN (the join-width defect, caught at
# ANALYSIS before any GPU spend): the first cut of the MX_V4 branch
# (main 2c9334f7) loaded the nibble payload full-width -- each byte
# loaded twice -- so tl.join(v_lo, v_hi) produced 2x the elements and
# the reshape died at Triton compile on the first mxk8v4 decode. The
# dense lane's certified load-width form (triton_mx_decode.py:1022 --
# one byte per two elements) is the fix: the HALFLOAD form below is
# the r376a-correct line, pinned on the pinned bytes (the
# derive-never-transcribe law catching the defect while the FORM pins
# were being derived). The dispatcher's scale-free ValueError message
# was corrected the same pass (the stale "mxfp8" format name over the
# shared-posture error).
#
# THE SERVE VEHICLE IS UNCHANGED THIS RUNG (the r375 precedent):
# --kv-cache-dtype passes through ARC_KVDTYPE verbatim
# (serve_arc_b70.sh:876, the r370 knob) and the platform's P6.47
# leg-B patch already appends the MX strings to the wheel's CacheDType
# Literal at register time -- so the r372 serve build
# e344f6fa95a20a626416155eab87a0bf carries the cell with ZERO
# serve-side edits (the md5 is re-verified both sides anyway).
#
# WHAT SHIPS (md5-verified in SEPARATE ssh calls -- the ssh-ship-race
# law):
#   - the 2-file qsa delta tarball + .md5 sidecar, cut from the
#     COMMITTED bytes via git archive (vllm_gaudi/xpu/qwen4/qsa.py +
#     vllm_gaudi/xpu/qwen4/ops/qsa.py -- the ONLY vllm_gaudi bytes that
#     differ from the p74f content commit ad6ce2f1; the r375
#     close-out's banks/docs/tools ride the tree but never the image);
#   - tools/ar/r376_build_p74g.sh (the rig-side build runner);
#   - tools/serve_arc_b70.sh (UNCHANGED -- the r372 build; md5 == the
#     leg's SERVE_MD5 pin, re-verified from the committed bytes);
#   - tools/ar/r376_mx_ab.sh (the two-cell A/B leg runner: cell A
#     ARC_KVDTYPE=mxk8v4 the rung's cell, cell B ARC_KVDTYPE=fp8_e4m3
#     the champion identity -- both cells at the r372-validated
#     idx-fp8 champion posture so the ONE axis is the main-KV dtype).
#
# Provenance/laws: the overlay follows the r300 staged-delta pattern
# (a CONTENT pin, never a HEAD pin). WORKING CANDIDATE, not a
# certificate (law 11): the candidate may exist ungated; the
# certificate is the cut.
#
# Then build + launch in SEPARATE ssh calls:
#   ARC_RIG=root@<rig> tools/ar/r376_ship_p74g.sh
#   ssh rig: nohup setsid bash /root/build/r376_build_p74g.sh \
#     > /root/build/p74g_r376_build.log 2>&1 &
#   ssh rig: (after the build prints R376_DONE) the leg launch per the
#     r376_mx_ab.sh header.
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/p74stage_r376
PINNED_SHA=7c6bdf08aac14f544ae3f4d5441831132932d268
P74F_SHA=ad6ce2f1a6a452737664536a888613e0bf30ffec
QSAF=vllm_gaudi/xpu/qwen4/qsa.py
OQSAF=vllm_gaudi/xpu/qwen4/ops/qsa.py
SERVE_MD5=e344f6fa95a20a626416155eab87a0bf   # the r372 build (UNCHANGED this rung)
LEG_MD5=$(md5sum "$REPO/tools/ar/r376_mx_ab.sh" | cut -d' ' -f1)
BUILD_MD5=$(md5sum "$REPO/tools/ar/r376_build_p74g.sh" | cut -d' ' -f1)

echo "== r376 P7.6 mxk8v4 ship (the 2-file qsa delta + the build runner + the UNCHANGED r372 serve build + the A/B leg runner)"
# content-pin, never HEAD-pin (the r300 law: ships exactly the landed
# bytes whatever later rungs do to the tree tip)
for f in "$QSAF" "$OQSAF" tools/ar/r376_ship_p74g.sh tools/ar/r376_build_p74g.sh \
         tools/serve_arc_b70.sh tools/ar/r376_mx_ab.sh; do
  [ -f "$REPO/$f" ] || { echo "R376_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R376_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done
# the two overlay files must match the content pin EXACTLY (byte law)
for f in "$QSAF" "$OQSAF"; do
  git -C "$REPO" diff --quiet "$PINNED_SHA" -- "$f" \
    || { echo "R376_SHIP_REFUSED ($f differs from the content commit $PINNED_SHA)"; exit 1; }
done
# the 2-file overlay law, hard-gated: the vllm_gaudi delta from the p74f
# content commit to the pin names EXACTLY these two files
DELTA_N=$(git -C "$REPO" diff --name-only "$P74F_SHA" "$PINNED_SHA" -- vllm_gaudi/ | wc -l)
[ "$DELTA_N" = "2" ] \
  || { echo "R376_SHIP_REFUSED (the p74f->pin vllm_gaudi delta names $DELTA_N files, expected exactly 2)"; exit 1; }
git -C "$REPO" diff --name-only "$P74F_SHA" "$PINNED_SHA" -- vllm_gaudi/ | sort > /tmp/r376_delta.txt
printf '%s\n%s\n' "$QSAF" "$OQSAF" | sort > /tmp/r376_want.txt
diff /tmp/r376_delta.txt /tmp/r376_want.txt \
  || { echo "R376_SHIP_REFUSED (the delta set is not exactly qsa.py + ops/qsa.py)"; exit 1; }
echo "R376_DELTA_OK (p74f $P74F_SHA -> pin $PINNED_SHA: exactly 2 vllm_gaudi files, qsa.py + ops/qsa.py)"

# the pinned qsa.py must really carry the r376 wiring: the extended
# tuple + BOTH menu entries + the mx_v4 flag pair + the record + the
# spec + the store + the MX read (byte-form keys, the r363b law)
PIN_Q=$(git -C "$REPO" show "$PINNED_SHA:$QSAF")
MXTUP=$(printf '%s' "$PIN_Q" | grep -c '^QSA_MX_KV_DTYPES = ("mxfp8", "mxk8v4")$' || true)
MENUG=$(printf '%s' "$PIN_Q" | grep -c '^        "mxfp8",$' || true)
MENUK=$(printf '%s' "$PIN_Q" | grep -c '^        "mxk8v4",$' || true)
IMPLV4=$(printf '%s' "$PIN_Q" | grep -c '^    mx_v4: bool = False$' || true)
SETV4=$(printf '%s' "$PIN_Q" | grep -c '^            self.mx_v4 = self.kv_cache_dtype == "mxk8v4"$' || true)
OFFV4=$(printf '%s' "$PIN_Q" | grep -c '^            self.mx_v4 = False$' || true)
RMS1=$(printf '%s' "$PIN_Q" | grep -c '^                    "QSA main-KV cache: format=%s slot_bytes=%d "$' || true)
RMS2=$(printf '%s' "$PIN_Q" | grep -c '^                    "page_bytes=%d source=cache_dtype",$' || true)
MLIMP=$(printf '%s' "$PIN_Q" | grep -c '^            from vllm_gaudi.xpu.patches.mx_kv.mx_layout import slot_bytes$' || true)
MSIMP=$(printf '%s' "$PIN_Q" | grep -c '^            from vllm_gaudi.xpu.patches.mx_kv.triton_mx_store import mx_store$' || true)
SCB=$(printf '%s' "$PIN_Q" | grep -c '^                state_content_bytes=self.mx_slot_bytes,$' || true)
POOL=$(printf '%s' "$PIN_Q" | grep -c '^            pool = kv_cache.transpose(1, 2)$' || true)
KSN=$(printf '%s' "$PIN_Q" | grep -c '^                k_scale=None,$' || true)
MXT=$(printf '%s' "$PIN_Q" | grep -c '^                mx_m8=True,$' || true)
V4CALL=$(printf '%s' "$PIN_Q" | grep -c '^                mx_v4=self.mx_v4,$' || true)
OWNERTUP=$(printf '%s' "$PIN_Q" | grep -c '^            \*QSA_MX_KV_DTYPES,$' || true)
[ "$MXTUP" = "1" ] && [ "$MENUG" = "1" ] && [ "$MENUK" = "1" ] && [ "$IMPLV4" = "1" ] \
  && [ "$SETV4" = "1" ] && [ "$OFFV4" = "1" ] && [ "$RMS1" = "1" ] && [ "$RMS2" = "1" ] \
  && [ "$MLIMP" = "1" ] && [ "$MSIMP" = "1" ] && [ "$SCB" = "1" ] && [ "$POOL" = "1" ] \
  && [ "$KSN" = "1" ] && [ "$MXT" = "1" ] && [ "$V4CALL" = "1" ] && [ "$OWNERTUP" = "1" ] \
  || { echo "R376_SHIP_REFUSED (pinned qsa.py FORM wrong: tuple=$MXTUP menu_g=$MENUG menu_k=$MENUK impl_v4=$IMPLV4 set_v4=$SETV4 off_v4=$OFFV4 record1=$RMS1 record2=$RMS2 mxlayout=$MLIMP mxstore=$MSIMP spec=$SCB pool=$POOL kscale=$KSN mxm8=$MXT v4call=$V4CALL ownertuple=$OWNERTUP -- not the r376 wiring bytes)"; exit 1; }
echo "R376_PIN_QSA_OK (pinned qsa.py carries the extended tuple + both menu entries + the mx_v4 flag + the record + the spec + the store + the MX read)"

# the pinned ops/qsa.py must carry the MX_V4 decode leg + the r376a
# join-width fix + the dispatcher validation (byte-form keys, the
# r363b law)
PIN_O=$(git -C "$REPO" show "$PINNED_SHA:$OQSAF")
DEIMP=$(printf '%s' "$PIN_O" | grep -c '^from vllm_gaudi.xpu.patches.mx_kv.triton_mx_decode import _mx_dequant_e2m1$' || true)
KXT=$(printf '%s' "$PIN_O" | grep -c '^    MX_M8: tl.constexpr,$' || true)
KV4XT=$(printf '%s' "$PIN_O" | grep -c '^    MX_V4: tl.constexpr,$' || true)
KBR=$(printf '%s' "$PIN_O" | grep -c '^        if MX_M8:$' || true)
KV4BR=$(printf '%s' "$PIN_O" | grep -c '^            if MX_V4:$' || true)
KLW=$(printf '%s' "$PIN_O" | grep -c '^        MX_M8=mx_m8,$' || true)
KV4LW=$(printf '%s' "$PIN_O" | grep -c '^        MX_V4=mx_v4,$' || true)
DSIG=$(printf '%s' "$PIN_O" | grep -c '^    mx_m8: bool = False,$' || true)
DV4SIG=$(printf '%s' "$PIN_O" | grep -c '^    mx_v4: bool = False,$' || true)
DIMP=$(printf '%s' "$PIN_O" | grep -c '^        from vllm_gaudi.xpu.patches.mx_kv.mx_layout import slot_bytes$' || true)
FMTD=$(printf '%s' "$PIN_O" | grep -c '^        fmt = "mxk8v4" if mx_v4 else "mxfp8"$' || true)
VFREE=$(printf '%s' "$PIN_O" | grep -c '^                "QSA MX KV cache is scale-free: pass no k_scale/v_scale")$' || true)
VSB=$(printf '%s' "$PIN_O" | grep -c '^            raise ValueError("QSA MX pool slot bytes do not match head dim")$' || true)
HALFLOAD=$(printf '%s' "$PIN_O" | grep -c '^                    + tl.arange(0, HEAD_DIM // 2)\[None, :\],$' || true)
VLO=$(printf '%s' "$PIN_O" | grep -c '^                v_lo = _mx_dequant_e2m1(v_half & 0xF)$' || true)
VHI=$(printf '%s' "$PIN_O" | grep -c '^                v_hi = _mx_dequant_e2m1(v_half >> 4)$' || true)
JOIN=$(printf '%s' "$PIN_O" | grep -c '^                    tl.reshape(tl.join(v_lo, v_hi), (BLOCK_N, HEAD_DIM))$' || true)
[ "$DEIMP" = "1" ] && [ "$KXT" = "1" ] && [ "$KV4XT" = "1" ] && [ "$KBR" = "1" ] \
  && [ "$KV4BR" = "1" ] && [ "$KLW" = "1" ] && [ "$KV4LW" = "1" ] && [ "$DSIG" = "1" ] \
  && [ "$DV4SIG" = "1" ] && [ "$DIMP" = "1" ] && [ "$FMTD" = "1" ] && [ "$VFREE" = "1" ] \
  && [ "$VSB" = "1" ] && [ "$HALFLOAD" = "1" ] && [ "$VLO" = "1" ] && [ "$VHI" = "1" ] \
  && [ "$JOIN" = "1" ] \
  || { echo "R376_SHIP_REFUSED (pinned ops/qsa.py FORM wrong: e2m1_import=$DEIMP mxm8_constexpr=$KXT mxv4_constexpr=$KV4XT mxm8_branch=$KBR mxv4_branch=$KV4BR mxm8_launch=$KLW mxv4_launch=$KV4LW mxm8_sig=$DSIG mxv4_sig=$DV4SIG import=$DIMP fmt=$FMTD scalefree=$VFREE slotbytes=$VSB halfload=$HALFLOAD vlo=$VLO vhi=$VHI join=$JOIN -- not the r376a-fixed kernel bytes)"; exit 1; }
echo "R376_PIN_OPS_OK (pinned ops/qsa.py carries the MX_V4 decode leg + the r376a join-width load + the dispatcher validation)"

# the committed serve_arc_b70.sh must still BE the r372 build (UNCHANGED
# -- the ARC_KVDTYPE pass-through is the vehicle; its md5 is the leg's
# SERVE_MD5 pin)
SV_MD5=$(md5sum "$REPO/tools/serve_arc_b70.sh" | cut -d' ' -f1)
[ "$SV_MD5" = "$SERVE_MD5" ] \
  || { echo "R376_SERVE_REFUSED (committed serve_arc_b70.sh md5 $SV_MD5 != the r372 build $SERVE_MD5 -- this rung ships NO serve-side edit; a drifted serve build must be reconciled before the leg)"; exit 1; }
echo "R376_SERVE_FORM_OK (serve_arc_b70.sh == the r372 build $SERVE_MD5 -- UNCHANGED; ARC_KVDTYPE passes mxk8v4 through verbatim)"

TARBALL="$DST/p74g_delta_r376.tar"
LOCAL_TB=$(mktemp -d)/p74g_delta_r376.tar
# -o BEFORE the -- pathspec separator (the r357 archive-order law)
git -C "$REPO" archive --format=tar -o "$LOCAL_TB" "$PINNED_SHA" -- "$QSAF" "$OQSAF"
NFILES=$(git -C "$REPO" archive --format=tar "$PINNED_SHA" -- "$QSAF" "$OQSAF" | tar -tf - | grep -vc '/$')
[ "$NFILES" = "2" ] \
  || { echo "R376_SHIP_REFUSED (archive carries $NFILES files, expected 2)"; exit 1; }
TMD5=$(md5sum "$LOCAL_TB" | cut -d' ' -f1)

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST" < /dev/null
scp -q "$LOCAL_TB" "$RIG:$TARBALL"
echo "$TMD5  p74g_delta_r376.tar" > "$LOCAL_TB.md5"
scp -q "$LOCAL_TB.md5" "$RIG:$TARBALL.md5"
scp -q "$REPO/tools/ar/r376_build_p74g.sh" "$RIG:/root/build/r376_build_p74g.sh"
scp -q "$REPO/tools/serve_arc_b70.sh" "$RIG:/root/build/serve_arc_b70.sh"
scp -q "$REPO/tools/ar/r376_mx_ab.sh" "$RIG:/root/build/r376_mx_ab.sh"

R=$(ssh "$RIG" "md5sum $TARBALL | cut -d' ' -f1" < /dev/null)
[ "$R" = "$TMD5" ] \
  || { echo "R376_SHIP_MD5_MISMATCH p74g_delta_r376.tar rig=$R local=$TMD5"; exit 1; }
echo "R376_SHIP_MD5_OK p74g_delta_r376.tar $TMD5"
R=$(ssh "$RIG" "cat $TARBALL.md5" < /dev/null)
[ "$R" = "$TMD5  p74g_delta_r376.tar" ] \
  || { echo "R376_SHIP_MD5_MISMATCH sidecar rig='$R' local='$TMD5  p74g_delta_r376.tar'"; exit 1; }
for pair in "tools/ar/r376_build_p74g.sh /root/build/r376_build_p74g.sh" \
            "tools/serve_arc_b70.sh /root/build/serve_arc_b70.sh" \
            "tools/ar/r376_mx_ab.sh /root/build/r376_mx_ab.sh"; do
  set -- $pair
  L=$(md5sum "$REPO/$1" | cut -d' ' -f1)
  R=$(ssh "$RIG" "md5sum $2 | cut -d' ' -f1" < /dev/null)
  [ "$L" = "$R" ] \
    || { echo "R376_SHIP_MD5_MISMATCH $1 rig=$R local=$L"; exit 1; }
  echo "R376_SHIP_MD5_OK $1 $L"
done
echo "R376_SERVE_MD5 $SERVE_MD5 (the r372 serve build -- UNCHANGED this rung; the leg's SERVE_MD5 pin)"
echo "R376_LEG_MD5 $LEG_MD5 (the mxk8v4 A/B leg runner)"
echo "R376_BUILD_MD5 $BUILD_MD5 (the rig-side build runner)"
echo "R376_SHIPPED $DST (2 files, tar md5 $TMD5)"
echo "R376_NEXT: build in a SEPARATE ssh call:"
echo "  ssh rig: nohup setsid bash /root/build/r376_build_p74g.sh \\"
echo "    > /root/build/p74g_r376_build.log 2>&1 &"
