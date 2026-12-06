#!/usr/bin/env bash
# r375_ship_p74f.sh -- ship the P7.6 MX-KV image delta to the rig (the
# staging step BEFORE tools/ar/r375_build_p74f.sh runs there).
#
# WHY THIS RUNG (the r373 survey's verdict + the r374 mechanism proof,
# landed as WIRING): the main-KV MX lane ruled FEASIBLE at r373 (bank
# results/2026-12-06-p76c_r373_mxqsa-research/) and every mechanism
# r374-proven at the REAL QSA geometry (D=256, HK=1 kv head/GPU at TP2,
# HQ=8 GQA 8:1, PAGE=1088; bank results/2026-12-06-p76d-r374-mxqsa-
# form-green/): the dense lane's triton_mx_store BIT-EXACT vs the
# mx_quant reference pack at pool (4,1088,1,528) with the canary/guard
# holding, BOTH certified decoders <=1e-3 of the fp32 softmax
# reference, and the wheel's own FullAttentionSpec consuming
# state_content_bytes=528 VERBATIM into the page byte math (574,464 vs
# the fp8 champion's 557,056 B/page = 1.03125x -- the FIDELITY format,
# the byte win NOT the claim at this geometry). The r375 edit wires it
# end-to-end, ZERO new kernels: the mxfp8 menu entry at all three menu
# sites, the early MX read return (ONE uint8 pool view for K and V --
# which makes the IEXP_QSA_DENSE dense fast path unreachable under MX,
# the r373 5b landmine, the rung's FIRST correctness gate), the
# split-K kernel's MX_M8 inline-E8M0 decode branch (scale-free -- the
# E8M0 group scales travel in-slot, NO k_scale/v_scale anywhere), the
# store routing to triton_mx_store, the FullAttentionSpec(dtype=uint8,
# state_content_bytes=528) publication, and the construction-time
# record "QSA main-KV cache: format=%s slot_bytes=%d page_bytes=%d
# source=cache_dtype" (one logger.info per worker process -- the
# indexer_qsa.py:221 latch idiom; TP2 boots print it x2 ranks). The
# r373 D3 survey conflation is corrected by omission: the MQA paged
# kernel walks the COMPRESSED INDEXER cache, never the main-KV pool --
# the main-KV readers are exactly the split-K kernel + the dense fast
# path. Default dtypes stay BYTE-IDENTICAL; mxk8v4 (the champion
# candidate) and mxfp4 (max capacity) stay REFUSED until their own
# rungs.
#
# THE SERVE VEHICLE IS UNCHANGED THIS RUNG: --kv-cache-dtype passes
# through ARC_KVDTYPE verbatim (serve_arc_b70.sh:876, the r370 knob)
# and the platform's P6.47 leg-B patch already appends the MX strings
# to the wheel's CacheDType Literal at register time -- so the r372
# serve build e344f6fa95a20a626416155eab87a0bf carries the cell with
# ZERO serve-side edits (the md5 is re-verified both sides anyway; the
# file is re-shipped byte-identical so rig drift self-heals). No new
# env, no F6 census re-tell.
#
# WHAT SHIPS (md5-verified in SEPARATE ssh calls -- the ssh-ship-race
# law):
#   - the 2-file qsa delta tarball + .md5 sidecar, cut from the
#     COMMITTED bytes via git archive (vllm_gaudi/xpu/qwen4/qsa.py +
#     vllm_gaudi/xpu/qwen4/ops/qsa.py -- the ONLY vllm_gaudi bytes that
#     differ from the p74e content commit 31925253; the content commit's
#     pyproject.toml ruff re-facing is repo-local tooling, not engine
#     bytes, and does not ship);
#   - tools/ar/r375_build_p74f.sh (the rig-side build runner);
#   - tools/serve_arc_b70.sh (UNCHANGED -- the r372 build; md5 == the
#     leg's SERVE_MD5 pin, re-verified from the committed bytes);
#   - tools/ar/r375_mx_ab.sh (the two-cell A/B leg runner: cell A
#     ARC_KVDTYPE=mxfp8, cell B ARC_KVDTYPE=fp8_e4m3 the champion
#     identity -- both cells at the r372-validated idx-fp8 champion
#     posture so the ONE axis is the main-KV dtype).
#
# Provenance/laws: the overlay follows the r300 staged-delta pattern
# (a CONTENT pin, never a HEAD pin). WORKING CANDIDATE, not a
# certificate (law 11): the candidate may exist ungated; the
# certificate is the cut.
#
# Then build + launch in SEPARATE ssh calls:
#   ARC_RIG=root@<rig> tools/ar/r375_ship_p74f.sh
#   ssh rig: nohup setsid bash /root/build/r375_build_p74f.sh \
#     > /root/build/p74f_r375_build.log 2>&1 &
#   ssh rig: (after the build prints R375_DONE) the leg launch per the
#     r375_mx_ab.sh header.
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/p74stage_r375
PINNED_SHA=ad6ce2f1a6a452737664536a888613e0bf30ffec
P74E_SHA=319252535c2f6f4a91eff7007c81ae550ed03528
QSAF=vllm_gaudi/xpu/qwen4/qsa.py
OQSAF=vllm_gaudi/xpu/qwen4/ops/qsa.py
SERVE_MD5=e344f6fa95a20a626416155eab87a0bf   # the r372 build (UNCHANGED this rung)
LEG_MD5=$(md5sum "$REPO/tools/ar/r375_mx_ab.sh" | cut -d' ' -f1)
BUILD_MD5=$(md5sum "$REPO/tools/ar/r375_build_p74f.sh" | cut -d' ' -f1)

echo "== r375 P7.6 MX-KV ship (the 2-file qsa delta + the build runner + the UNCHANGED r372 serve build + the A/B leg runner)"
# content-pin, never HEAD-pin (the r300 law: ships exactly the landed
# bytes whatever later rungs do to the tree tip)
for f in "$QSAF" "$OQSAF" tools/ar/r375_ship_p74f.sh tools/ar/r375_build_p74f.sh \
         tools/serve_arc_b70.sh tools/ar/r375_mx_ab.sh; do
  [ -f "$REPO/$f" ] || { echo "R375_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R375_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done
# the two overlay files must match the content pin EXACTLY (byte law)
for f in "$QSAF" "$OQSAF"; do
  git -C "$REPO" diff --quiet "$PINNED_SHA" -- "$f" \
    || { echo "R375_SHIP_REFUSED ($f differs from the content commit $PINNED_SHA)"; exit 1; }
done
# the 2-file overlay law, hard-gated: the vllm_gaudi delta from the p74e
# content commit to the pin names EXACTLY these two files
DELTA_N=$(git -C "$REPO" diff --name-only "$P74E_SHA" "$PINNED_SHA" -- vllm_gaudi/ | wc -l)
[ "$DELTA_N" = "2" ] \
  || { echo "R375_SHIP_REFUSED (the p74e->pin vllm_gaudi delta names $DELTA_N files, expected exactly 2)"; exit 1; }
git -C "$REPO" diff --name-only "$P74E_SHA" "$PINNED_SHA" -- vllm_gaudi/ | sort > /tmp/r375_delta.txt
printf '%s\n%s\n' "$QSAF" "$OQSAF" | sort > /tmp/r375_want.txt
diff /tmp/r375_delta.txt /tmp/r375_want.txt \
  || { echo "R375_SHIP_REFUSED (the delta set is not exactly qsa.py + ops/qsa.py)"; exit 1; }
echo "R375_DELTA_OK (p74e $P74E_SHA -> pin $PINNED_SHA: exactly 2 vllm_gaudi files, qsa.py + ops/qsa.py)"

# the pinned qsa.py must really carry the r375 wiring: the menu entry +
# the module surface + the record + the spec + the store + the MX read
# (byte-form keys, the r363b law)
PIN_Q=$(git -C "$REPO" show "$PINNED_SHA:$QSAF")
MXTUP=$(printf '%s' "$PIN_Q" | grep -c '^QSA_MX_KV_DTYPES = ("mxfp8",)$' || true)
MENU=$(printf '%s' "$PIN_Q" | grep -c '^        "mxfp8",$' || true)
RMS1=$(printf '%s' "$PIN_Q" | grep -c '^                    "QSA main-KV cache: format=%s slot_bytes=%d "$' || true)
RMS2=$(printf '%s' "$PIN_Q" | grep -c '^                    "page_bytes=%d source=cache_dtype",$' || true)
MLIMP=$(printf '%s' "$PIN_Q" | grep -c '^            from vllm_gaudi.xpu.patches.mx_kv.mx_layout import slot_bytes$' || true)
MSIMP=$(printf '%s' "$PIN_Q" | grep -c '^            from vllm_gaudi.xpu.patches.mx_kv.triton_mx_store import mx_store$' || true)
SCB=$(printf '%s' "$PIN_Q" | grep -c '^                state_content_bytes=self.mx_slot_bytes,$' || true)
POOL=$(printf '%s' "$PIN_Q" | grep -c '^            pool = kv_cache.transpose(1, 2)$' || true)
KSN=$(printf '%s' "$PIN_Q" | grep -c '^                k_scale=None,$' || true)
MXT=$(printf '%s' "$PIN_Q" | grep -c '^                mx_m8=True,$' || true)
[ "$MXTUP" = "1" ] && [ "$MENU" = "1" ] && [ "$RMS1" = "1" ] && [ "$RMS2" = "1" ] \
  && [ "$MLIMP" = "1" ] && [ "$MSIMP" = "1" ] && [ "$SCB" = "1" ] && [ "$POOL" = "1" ] \
  && [ "$KSN" = "1" ] && [ "$MXT" = "1" ] \
  || { echo "R375_SHIP_REFUSED (pinned qsa.py FORM wrong: tuple=$MXTUP menu=$MENU record1=$RMS1 record2=$RMS2 mxlayout=$MLIMP mxstore=$MSIMP spec=$SCB pool=$POOL kscale=$KSN mxm8=$MXT -- not the r375 wiring bytes)"; exit 1; }
echo "R375_PIN_QSA_OK (pinned qsa.py carries the menu + the record + the spec + the store + the MX read)"

# the pinned ops/qsa.py must carry the kernel decode + the dispatcher
# validation (byte-form keys, the r363b law)
PIN_O=$(git -C "$REPO" show "$PINNED_SHA:$OQSAF")
KXT=$(printf '%s' "$PIN_O" | grep -c '^    MX_M8: tl.constexpr,$' || true)
KBR=$(printf '%s' "$PIN_O" | grep -c '^        if MX_M8:$' || true)
KLW=$(printf '%s' "$PIN_O" | grep -c '^        MX_M8=mx_m8,$' || true)
DSIG=$(printf '%s' "$PIN_O" | grep -c '^    mx_m8: bool = False,$' || true)
DIMP=$(printf '%s' "$PIN_O" | grep -c '^        from vllm_gaudi.xpu.patches.mx_kv.mx_layout import slot_bytes$' || true)
VFREE=$(printf '%s' "$PIN_O" | grep -c '^                "QSA mxfp8 KV cache is scale-free: pass no k_scale/v_scale")$' || true)
VSB=$(printf '%s' "$PIN_O" | grep -c '^            raise ValueError("QSA mxfp8 pool slot bytes do not match head dim")$' || true)
[ "$KXT" = "1" ] && [ "$KBR" = "1" ] && [ "$KLW" = "1" ] && [ "$DSIG" = "1" ] \
  && [ "$DIMP" = "1" ] && [ "$VFREE" = "1" ] && [ "$VSB" = "1" ] \
  || { echo "R375_SHIP_REFUSED (pinned ops/qsa.py FORM wrong: mxm8_constexpr=$KXT branch=$KBR launch=$KLW sig=$DSIG import=$DIMP scalefree=$VFREE slotbytes=$VSB -- not the r375 kernel bytes)"; exit 1; }
echo "R375_PIN_OPS_OK (pinned ops/qsa.py carries the MX_M8 decode branch + the dispatcher validation)"

# the committed serve_arc_b70.sh must still BE the r372 build (UNCHANGED
# -- the ARC_KVDTYPE pass-through is the vehicle; its md5 is the leg's
# SERVE_MD5 pin)
SV_MD5=$(md5sum "$REPO/tools/serve_arc_b70.sh" | cut -d' ' -f1)
[ "$SV_MD5" = "$SERVE_MD5" ] \
  || { echo "R375_SERVE_REFUSED (committed serve_arc_b70.sh md5 $SV_MD5 != the r372 build $SERVE_MD5 -- this rung ships NO serve-side edit; a drifted serve build must be reconciled before the leg)"; exit 1; }
echo "R375_SERVE_FORM_OK (serve_arc_b70.sh == the r372 build $SERVE_MD5 -- UNCHANGED; ARC_KVDTYPE passes mxfp8 through verbatim)"

TARBALL="$DST/p74f_delta_r375.tar"
LOCAL_TB=$(mktemp -d)/p74f_delta_r375.tar
# -o BEFORE the -- pathspec separator (the r357 archive-order law)
git -C "$REPO" archive --format=tar -o "$LOCAL_TB" "$PINNED_SHA" -- "$QSAF" "$OQSAF"
NFILES=$(git -C "$REPO" archive --format=tar "$PINNED_SHA" -- "$QSAF" "$OQSAF" | tar -tf - | grep -vc '/$')
[ "$NFILES" = "2" ] \
  || { echo "R375_SHIP_REFUSED (archive carries $NFILES files, expected 2)"; exit 1; }
TMD5=$(md5sum "$LOCAL_TB" | cut -d' ' -f1)

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST" < /dev/null
scp -q "$LOCAL_TB" "$RIG:$TARBALL"
echo "$TMD5  p74f_delta_r375.tar" > "$LOCAL_TB.md5"
scp -q "$LOCAL_TB.md5" "$RIG:$TARBALL.md5"
scp -q "$REPO/tools/ar/r375_build_p74f.sh" "$RIG:/root/build/r375_build_p74f.sh"
scp -q "$REPO/tools/serve_arc_b70.sh" "$RIG:/root/build/serve_arc_b70.sh"
scp -q "$REPO/tools/ar/r375_mx_ab.sh" "$RIG:/root/build/r375_mx_ab.sh"

R=$(ssh "$RIG" "md5sum $TARBALL | cut -d' ' -f1" < /dev/null)
[ "$R" = "$TMD5" ] \
  || { echo "R375_SHIP_MD5_MISMATCH p74f_delta_r375.tar rig=$R local=$TMD5"; exit 1; }
echo "R375_SHIP_MD5_OK p74f_delta_r375.tar $TMD5"
R=$(ssh "$RIG" "cat $TARBALL.md5" < /dev/null)
[ "$R" = "$TMD5  p74f_delta_r375.tar" ] \
  || { echo "R375_SHIP_MD5_MISMATCH sidecar rig='$R' local='$TMD5  p74f_delta_r375.tar'"; exit 1; }
for pair in "tools/ar/r375_build_p74f.sh /root/build/r375_build_p74f.sh" \
            "tools/serve_arc_b70.sh /root/build/serve_arc_b70.sh" \
            "tools/ar/r375_mx_ab.sh /root/build/r375_mx_ab.sh"; do
  set -- $pair
  L=$(md5sum "$REPO/$1" | cut -d' ' -f1)
  R=$(ssh "$RIG" "md5sum $2 | cut -d' ' -f1" < /dev/null)
  [ "$L" = "$R" ] \
    || { echo "R375_SHIP_MD5_MISMATCH $1 rig=$R local=$L"; exit 1; }
  echo "R375_SHIP_MD5_OK $1 $L"
done
echo "R375_SERVE_MD5 $SERVE_MD5 (the r372 serve build -- UNCHANGED this rung; the leg's SERVE_MD5 pin)"
echo "R375_LEG_MD5 $LEG_MD5 (the MX-KV A/B leg runner)"
echo "R375_BUILD_MD5 $BUILD_MD5 (the rig-side build runner)"
echo "R375_SHIPPED $DST (2 files, tar md5 $TMD5)"
echo "R375_NEXT: build in a SEPARATE ssh call:"
echo "  ssh rig: nohup setsid bash /root/build/r375_build_p74f.sh \\"
echo "    > /root/build/p74f_r375_build.log 2>&1 &"
