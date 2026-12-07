#!/usr/bin/env bash
# r377a_ship_p74i.sh -- ship the P7.6(g) r377a mxfp4 caller-flag fix
# delta to the rig (the staging step BEFORE
# tools/ar/r377a_build_p74i.sh runs there).
#
# WHY THIS RUNG-REPAIR EXISTS (the honest two-run record, the
# r372a/r375a class): the FIRST p74h leg (r377_mx_ab.sh, bank
# /root/build/p76_r377_mxkv/) crashed CELL A boot-loud at the ENGINE'S
# OWN WARMUP -- "ValueError: QSA mxfp4 KV cache packs BOTH sides as
# e2m1: pass mx_v4 together with mx_k4" on BOTH TP ranks -- the
# impossible-pair refusal WORKING AS DESIGNED: the caller derived
# mx_v4 = (dtype == "mxk8v4") = False for mxfp4 while the dispatcher's
# documented contract demands BOTH flags True for the format whose V
# side IS the MX_V4 nibble branch at the mxfp4 offsets. No FORM pin
# could see it (the r377 55-form pass pinned SHAPES; a shape pass is
# blind to cross-file flag SEMANTICS) -- the NEW law this rung records:
# the FLAG-CONTRACT derivation pass (caller tuple vs dispatcher
# acceptance map vs kernel geometry vs store want-map, proven per
# format BEFORE any GPU spend; GREEN on the fixed bytes at
# file-write time: mxfp8 (False,False) / mxk8v4 (True,False) /
# mxfp4 (True,True), the impossible pair UNREACHABLE from the caller).
# THE FIX is ONE LINE at the 62e9c60c content commit (PR #361):
#   self.mx_v4 = self.kv_cache_dtype in ("mxk8v4", "mxfp4")
# -- the default-identical law PRESERVED (mxfp8/mxk8v4 call bytes
# unchanged; the ONLY changed behavior is mxfp4's mx_v4, the flag the
# format genuinely uses).
#
# THE FIRST LEG'S MEASURED FACTS RIDE THE RECORD (never re-spent):
# cell A pool 1,004,544 tokens vs the champion 574,619 EXACTLY =
# +429,925 = +74.8% capacity (the 1.88x slot arithmetic partially eaten
# by a -77,092-token boot free-memory residual), the construction
# records x2 ranks EXACT at "format=mxfp4 slot_bytes=272
# page_bytes=17408 source=cache_dtype" (the phase-truth corollary held
# ON RUN 1), zero fp8 store lines with the census banked, and CELL B
# the champion identity PERFECT (pool 574,619 the FOURTH consecutive
# exact reproduction + 3x PROMPT_OK + zero main-KV records -- the
# overlay disturbs NOTHING mode-off). The GREEN re-leg measures its
# own pool.
#
# THE OVERLAY IS ONE FILE: qsa.py ONLY (ops/qsa.py is byte-unchanged
# p74h->pin -- the delta gate below hard-proves it; the inherited ops
# bytes are re-proved on the INSTALLED bytes by the build's in-image
# assert). The p74i candidate = p74h + this 1-file overlay.
#
# THE SERVE VEHICLE IS UNCHANGED AGAIN: the r372 build
# e344f6fa95a20a626416155eab87a0bf carries the cell with ZERO
# serve-side edits (ARC_KVDTYPE passes --kv-cache-dtype through
# verbatim; the md5 is re-verified both sides).
#
# WHAT SHIPS (md5-verified in SEPARATE ssh calls -- the ssh-ship-race
# law):
#   - the 1-file qsa delta tarball + .md5 sidecar, cut from the
#     COMMITTED bytes via git archive;
#   - tools/ar/r377a_build_p74i.sh (the rig-side build runner);
#   - tools/serve_arc_b70.sh (UNCHANGED -- the r372 build);
#   - tools/ar/r377a_mx_ab.sh (the two-cell A/B re-leg: cell A
#     ARC_KVDTYPE=mxfp4 the rung's cell on the FIXED image, cell B
#     ARC_KVDTYPE=fp8_e4m3 the champion identity -- both cells at the
#     r372-validated idx-fp8 champion posture so the ONE axis is the
#     main-KV dtype).
#
# Provenance/laws: the overlay follows the r300 staged-delta pattern
# (a CONTENT pin, never a HEAD pin). WORKING CANDIDATE, not a
# certificate (law 11). Then build + launch in SEPARATE ssh calls:
#   ARC_RIG=root@<rig> tools/ar/r377a_ship_p74i.sh
#   ssh rig: nohup setsid bash /root/build/r377a_build_p74i.sh \
#     > /root/build/p74i_r377a_build.log 2>&1 &
#   ssh rig: (after the build prints R377A_DONE) the leg launch per the
#     r377a_mx_ab.sh header.
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/p74stage_r377a
PINNED_SHA=62e9c60c0ce5166ebdab8fad7b583169481490fa
P74H_SHA=1a6b9123f428ca9f7647f10672bd92804caf4808
QSAF=vllm_gaudi/xpu/qwen4/qsa.py
OQSAF=vllm_gaudi/xpu/qwen4/ops/qsa.py
SERVE_MD5=e344f6fa95a20a626416155eab87a0bf   # the r372 build (UNCHANGED this rung)
LEG_MD5=$(md5sum "$REPO/tools/ar/r377a_mx_ab.sh" | cut -d' ' -f1)
BUILD_MD5=$(md5sum "$REPO/tools/ar/r377a_build_p74i.sh" | cut -d' ' -f1)

echo "== r377a P7.6(g) mxfp4 flag-fix ship (the 1-file qsa delta + the build runner + the UNCHANGED r372 serve build + the A/B re-leg runner)"
# content-pin, never HEAD-pin (the r300 law)
for f in "$QSAF" tools/ar/r377a_ship_p74i.sh tools/ar/r377a_build_p74i.sh \
         tools/serve_arc_b70.sh tools/ar/r377a_mx_ab.sh; do
  [ -f "$REPO/$f" ] || { echo "R377A_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R377A_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done
# the overlay file must match the content pin EXACTLY (byte law)
git -C "$REPO" diff --quiet "$PINNED_SHA" -- "$QSAF" \
  || { echo "R377A_SHIP_REFUSED ($QSAF differs from the content commit $PINNED_SHA)"; exit 1; }
# the 1-file overlay law, hard-gated: the vllm_gaudi delta from the p74h
# content commit to the pin names EXACTLY qsa.py (ops/qsa.py
# byte-unchanged -- the inherited-bytes half the build re-proves in-image)
DELTA_N=$(git -C "$REPO" diff --name-only "$P74H_SHA" "$PINNED_SHA" -- vllm_gaudi/ | wc -l)
[ "$DELTA_N" = "1" ] \
  || { echo "R377A_SHIP_REFUSED (the p74h->pin vllm_gaudi delta names $DELTA_N files, expected exactly 1)"; exit 1; }
DELTA_F=$(git -C "$REPO" diff --name-only "$P74H_SHA" "$PINNED_SHA" -- vllm_gaudi/)
[ "$DELTA_F" = "$QSAF" ] \
  || { echo "R377A_SHIP_REFUSED (the delta file is '$DELTA_F', expected exactly $QSAF)"; exit 1; }
echo "R377A_DELTA_OK (p74h $P74H_SHA -> pin $PINNED_SHA: exactly 1 vllm_gaudi file, qsa.py -- ops/qsa.py byte-unchanged)"

# the pinned qsa.py must really carry the r377a fix + the full r377
# wiring: the FLAG-CONTRACT fix is the ONE changed code line -- the
# in-tuple derivation -- and the p74h defect line must be GONE (byte-form
# keys, the r363b law)
PIN_Q=$(git -C "$REPO" show "$PINNED_SHA:$QSAF")
MXTUP=$(printf '%s' "$PIN_Q" | grep -c '^QSA_MX_KV_DTYPES = ("mxfp8", "mxk8v4", "mxfp4")$' || true)
OLDTUP=$(printf '%s' "$PIN_Q" | grep -c '^QSA_MX_KV_DTYPES = ("mxfp8", "mxk8v4")$' || true)
MENUG=$(printf '%s' "$PIN_Q" | grep -c '^        "mxfp8",$' || true)
MENUK=$(printf '%s' "$PIN_Q" | grep -c '^        "mxk8v4",$' || true)
MENU4=$(printf '%s' "$PIN_Q" | grep -c '^        "mxfp4",$' || true)
IMPLV4=$(printf '%s' "$PIN_Q" | grep -c '^    mx_v4: bool = False$' || true)
IMPLK4=$(printf '%s' "$PIN_Q" | grep -c '^    mx_k4: bool = False$' || true)
SETV4=$(printf '%s' "$PIN_Q" | grep -c '^            self.mx_v4 = self.kv_cache_dtype in ("mxk8v4", "mxfp4")$' || true)
OLDV4=$(printf '%s' "$PIN_Q" | grep -c '^            self.mx_v4 = self.kv_cache_dtype == "mxk8v4"$' || true)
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
  && [ "$SETV4" = "1" ] && [ "$OLDV4" = "0" ] && [ "$SETK4" = "1" ] \
  && [ "$OFFV4" = "1" ] && [ "$OFFK4" = "1" ] \
  && [ "$RMS1" = "1" ] && [ "$RMS2" = "1" ] \
  && [ "$MLIMP" = "1" ] && [ "$MSIMP" = "1" ] && [ "$SCB" = "1" ] && [ "$POOL" = "1" ] \
  && [ "$KSN" = "1" ] && [ "$MXT" = "1" ] && [ "$V4CALL" = "1" ] && [ "$K4CALL" = "1" ] \
  && [ "$OWNERTUP" = "1" ] \
  || { echo "R377A_SHIP_REFUSED (pinned qsa.py FORM wrong: tuple=$MXTUP old_tuple=$OLDTUP menu_g=$MENUG menu_k=$MENUK menu_4=$MENU4 impl_v4=$IMPLV4 impl_k4=$IMPLK4 set_v4_in_tuple=$SETV4 old_v4_narrow=$OLDV4 set_k4=$SETK4 off_v4=$OFFV4 off_k4=$OFFK4 record1=$RMS1 record2=$RMS2 mxlayout=$MLIMP mxstore=$MSIMP spec=$SCB pool=$POOL kscale=$KSN mxm8=$MXT v4call=$V4CALL k4call=$K4CALL ownertuple=$OWNERTUP -- not the r377a fix bytes)"; exit 1; }
echo "R377A_PIN_QSA_OK (pinned qsa.py carries the FLAG-CONTRACT fix -- the in-tuple mx_v4 derivation with the p74h narrow line GONE -- + the full r377 wiring: the 3-entry tuple, all three menu entries, the flag pairs, the record, the spec, the store, the MX read)"

# the serve build law, unchanged this rung
SV_MD5=$(md5sum "$REPO/tools/serve_arc_b70.sh" | cut -d' ' -f1)
[ "$SV_MD5" = "$SERVE_MD5" ] \
  || { echo "R377A_SERVE_REFUSED (committed serve_arc_b70.sh md5 $SV_MD5 != the r372 build $SERVE_MD5 -- this rung ships NO serve-side edit)"; exit 1; }
echo "R377A_SERVE_FORM_OK (serve_arc_b70.sh == the r372 build $SERVE_MD5 -- UNCHANGED)"

TARBALL="$DST/p74i_delta_r377a.tar"
LOCAL_TB=$(mktemp -d)/p74i_delta_r377a.tar
# -o BEFORE the -- pathspec separator (the r357 archive-order law)
git -C "$REPO" archive --format=tar -o "$LOCAL_TB" "$PINNED_SHA" -- "$QSAF"
NFILES=$(git -C "$REPO" archive --format=tar "$PINNED_SHA" -- "$QSAF" | tar -tf - | grep -vc '/$')
[ "$NFILES" = "1" ] \
  || { echo "R377A_SHIP_REFUSED (archive carries $NFILES files, expected 1)"; exit 1; }
TMD5=$(md5sum "$LOCAL_TB" | cut -d' ' -f1)

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST" < /dev/null
scp -q "$LOCAL_TB" "$RIG:$TARBALL"
echo "$TMD5  p74i_delta_r377a.tar" > "$LOCAL_TB.md5"
scp -q "$LOCAL_TB.md5" "$RIG:$TARBALL.md5"
scp -q "$REPO/tools/ar/r377a_build_p74i.sh" "$RIG:/root/build/r377a_build_p74i.sh"
scp -q "$REPO/tools/serve_arc_b70.sh" "$RIG:/root/build/serve_arc_b70.sh"
scp -q "$REPO/tools/ar/r377a_mx_ab.sh" "$RIG:/root/build/r377a_mx_ab.sh"

R=$(ssh "$RIG" "md5sum $TARBALL | cut -d' ' -f1" < /dev/null)
[ "$R" = "$TMD5" ] \
  || { echo "R377A_SHIP_MD5_MISMATCH p74i_delta_r377a.tar rig=$R local=$TMD5"; exit 1; }
echo "R377A_SHIP_MD5_OK p74i_delta_r377a.tar $TMD5"
R=$(ssh "$RIG" "cat $TARBALL.md5" < /dev/null)
[ "$R" = "$TMD5  p74i_delta_r377a.tar" ] \
  || { echo "R377A_SHIP_MD5_MISMATCH sidecar rig='$R' local='$TMD5  p74i_delta_r377a.tar'"; exit 1; }
for pair in "tools/ar/r377a_build_p74i.sh /root/build/r377a_build_p74i.sh" \
            "tools/serve_arc_b70.sh /root/build/serve_arc_b70.sh" \
            "tools/ar/r377a_mx_ab.sh /root/build/r377a_mx_ab.sh"; do
  set -- $pair
  L=$(md5sum "$REPO/$1" | cut -d' ' -f1)
  R=$(ssh "$RIG" "md5sum $2 | cut -d' ' -f1" < /dev/null)
  [ "$L" = "$R" ] \
    || { echo "R377A_SHIP_MD5_MISMATCH $1 rig=$R local=$L"; exit 1; }
  echo "R377A_SHIP_MD5_OK $1 $L"
done
echo "R377A_SERVE_MD5 $SERVE_MD5 (the r372 serve build -- UNCHANGED this rung; the leg's SERVE_MD5 pin)"
echo "R377A_LEG_MD5 $LEG_MD5 (the mxfp4 A/B re-leg runner)"
echo "R377A_BUILD_MD5 $BUILD_MD5 (the rig-side build runner)"
echo "R377A_SHIPPED $DST (1 file, tar md5 $TMD5)"
echo "R377A_NEXT: build in a SEPARATE ssh call:"
echo "  ssh rig: nohup setsid bash /root/build/r377a_build_p74i.sh \\"
echo "    > /root/build/p74i_r377a_build.log 2>&1 &"
