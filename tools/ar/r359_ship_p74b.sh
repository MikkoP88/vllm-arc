#!/usr/bin/env bash
# r359_ship_p74b.sh -- ship the P7.4b CANDIDATE-image delta to the rig
# (the staging step BEFORE tools/ar/r359_build_p74b.sh runs there).
#
# WHY A RE-CUT (r358c): the p74 candidate's first serve (r358 dense +
# r358b paged, both banked RED) proved the wiring and the PLE pager
# but died at the routed-experts weights load -- two defects, both
# fixed in PR #322 (3b51130d) and BOTH INSIDE THE IMAGE'S BYTES:
#   (1) vllm_gaudi/xpu/qwen4/model.py carried the radiance flash-next
#       W8A16-rename crutch (_normalize_w8a16_scale_suffix) -- the
#       recipe checkpoint ships plain fp8 block quant whose
#       .weight_scale_inv names are already the load-time param names;
#       the crutch is REMOVED (the official r354-extracted load_weights
#       applies no rename);
#   (2) the boot passed --quantization fp8 (the qwen38 lane default),
#       nullifying the parsed quantization_config -- fixed SERVE-SIDE
#       in tools/serve_arc_b70.sh (the r358c qwen4 checkpoint-native
#       QUANT posture), which this ship also re-stages.
# model.py is baked into the p74 image, so the fix requires re-cutting
# the candidate: p74b = cert32 + the 21-file delta of the 3b51130d
# content commit (the r358c landing).
#
# WHAT SHIPS (md5-verified in SEPARATE ssh calls -- the ssh-ship-race
# law):
#   - the 21-file vllm_gaudi delta tarball + .md5 sidecar, cut from
#     the COMMITTED bytes via git archive (a CONTENT pin, never a HEAD
#     pin -- the r357 self-deadlock lesson);
#   - tools/ar/r359_build_p74b.sh (the rig-side build runner);
#   - tools/serve_arc_b70.sh (the r358c build, the qwen4 quant posture
#     + the r358b PLE knob + the r358 skin-law symmetry);
#   - tools/ar/r358_first_serve_p74.sh (the re-leg runner, its R358C
#     block: p74b pins + the fixed R358_PLE_ENV gate + the new
#     R358_QUANT_OK gate).
#
# Provenance/laws: donor bytes per the fork-model law (r355 provenance
# headers); the overlay follows the r300 staged-delta pattern.  WORKING
# CANDIDATE, not a certificate (law 11): the candidate may exist
# ungated; the certificate is the cut.
#
# Then launch the build in a SEPARATE ssh call:
#   ARC_RIG=root@<rig> tools/ar/r359_ship_p74b.sh
#   ssh rig: nohup setsid bash /root/build/r359_build_p74b.sh \
#     > /root/build/p74b_r359_build.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/p74stage_r359
PINNED_SHA=3b51130dda2112bbba3ebec3d7d13c2a4f35fe77
SERVE_MD5=dad4707d2182d3b392075ddafcfa5047   # the r358c serve build
LEG_MD5=$(md5sum "$REPO/tools/ar/r358_first_serve_p74.sh" | cut -d' ' -f1)
FILES=(
  vllm_gaudi/models/__init__.py
  vllm_gaudi/xpu/patches/qwen4_moe_config.py
  vllm_gaudi/xpu/qwen4/__init__.py
  vllm_gaudi/xpu/qwen4/draft_quant.py
  vllm_gaudi/xpu/qwen4/expert_offload.py
  vllm_gaudi/xpu/qwen4/host_view_ext.cpp
  vllm_gaudi/xpu/qwen4/hyperconnection.py
  vllm_gaudi/xpu/qwen4/indexer_qsa.py
  vllm_gaudi/xpu/qwen4/low_latency_gemm.py
  vllm_gaudi/xpu/qwen4/model.py
  vllm_gaudi/xpu/qwen4/model_state.py
  vllm_gaudi/xpu/qwen4/mtp.py
  vllm_gaudi/xpu/qwen4/offload/__init__.py
  vllm_gaudi/xpu/qwen4/offload/int6_table.py
  vllm_gaudi/xpu/qwen4/offload/ple_nvme.py
  vllm_gaudi/xpu/qwen4/ops/__init__.py
  vllm_gaudi/xpu/qwen4/ops/hc.py
  vllm_gaudi/xpu/qwen4/ops/qsa.py
  vllm_gaudi/xpu/qwen4/ple_layer.py
  vllm_gaudi/xpu/qwen4/qsa.py
  vllm_gaudi/xpu/qwen4/telemetry.py
)

echo "== r359 P7.4b-candidate ship (the 21-file delta tarball + the build runner + the r358c serve/leg scripts)"
# content-pin, never HEAD-pin (the r300 law: ships exactly the landed
# bytes whatever later rungs do to the tree tip)
git -C "$REPO" diff --quiet "$PINNED_SHA" -- "${FILES[@]}" \
  || { echo "R359_SHIP_REFUSED (the 21 delta files differ from the r358c content commit $PINNED_SHA)"; exit 1; }
for f in "${FILES[@]}" tools/ar/r359_ship_p74b.sh tools/ar/r359_build_p74b.sh \
         tools/serve_arc_b70.sh tools/ar/r358_first_serve_p74.sh; do
  [ -f "$REPO/$f" ] || { echo "R359_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R359_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done

# the r358c delta must really be in the pin: model.py WITHOUT the crutch
CRUTCH=$(git -C "$REPO" show "$PINNED_SHA:vllm_gaudi/xpu/qwen4/model.py" \
  | grep -c "_normalize_w8a16_scale_suffix" || true)
[ "$CRUTCH" = "0" ] \
  || { echo "R359_SHIP_REFUSED (the pinned model.py still carries the W8A16-rename crutch -- wrong pin)"; exit 1; }
echo "R359_PIN_OK (pinned model.py is crutch-free, the r358c bytes)"

TARBALL="$DST/p74b_delta_r359.tar"
LOCAL_TB=$(mktemp -d)/p74b_delta_r359.tar
# -o BEFORE the -- pathspec separator (the r357 archive-order law:
# after --, git parses the output path as a PATHSPEC)
git -C "$REPO" archive --format=tar -o "$LOCAL_TB" "$PINNED_SHA" \
  -- vllm_gaudi/models/__init__.py \
     vllm_gaudi/xpu/patches/qwen4_moe_config.py \
     vllm_gaudi/xpu/qwen4
# the tarball must carry exactly the 21 files (count in the local tar)
NFILES=$(git -C "$REPO" archive --format=tar "$PINNED_SHA" \
  -- vllm_gaudi/models/__init__.py \
     vllm_gaudi/xpu/patches/qwen4_moe_config.py \
     vllm_gaudi/xpu/qwen4 \
  | tar -tf - | grep -vc '/$')
[ "$NFILES" = "21" ] \
  || { echo "R359_SHIP_REFUSED (archive carries $NFILES files, expected 21)"; exit 1; }
TMD5=$(md5sum "$LOCAL_TB" | cut -d' ' -f1)

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST" < /dev/null
scp -q "$LOCAL_TB" "$RIG:$TARBALL"
echo "$TMD5  p74b_delta_r359.tar" > "$LOCAL_TB.md5"
scp -q "$LOCAL_TB.md5" "$RIG:$TARBALL.md5"
scp -q "$REPO/tools/ar/r359_build_p74b.sh" "$RIG:/root/build/r359_build_p74b.sh"
scp -q "$REPO/tools/serve_arc_b70.sh" "$RIG:/root/build/serve_arc_b70.sh"
scp -q "$REPO/tools/ar/r358_first_serve_p74.sh" "$RIG:/root/build/r358_first_serve_p74.sh"

R=$(ssh "$RIG" "md5sum $TARBALL | cut -d' ' -f1" < /dev/null)
[ "$R" = "$TMD5" ] \
  || { echo "R359_SHIP_MD5_MISMATCH p74b_delta_r359.tar rig=$R local=$TMD5"; exit 1; }
echo "R359_SHIP_MD5_OK p74b_delta_r359.tar $TMD5"
R=$(ssh "$RIG" "cat $TARBALL.md5" < /dev/null)
[ "$R" = "$TMD5  p74b_delta_r359.tar" ] \
  || { echo "R359_SHIP_MD5_MISMATCH sidecar rig='$R' local='$TMD5  p74b_delta_r359.tar'"; exit 1; }
for pair in "tools/ar/r359_build_p74b.sh /root/build/r359_build_p74b.sh" \
            "tools/serve_arc_b70.sh /root/build/serve_arc_b70.sh" \
            "tools/ar/r358_first_serve_p74.sh /root/build/r358_first_serve_p74.sh"; do
  set -- $pair
  L=$(md5sum "$REPO/$1" | cut -d' ' -f1)
  R=$(ssh "$RIG" "md5sum $2 | cut -d' ' -f1" < /dev/null)
  [ "$L" = "$R" ] \
    || { echo "R359_SHIP_MD5_MISMATCH $1 rig=$R local=$L"; exit 1; }
  echo "R359_SHIP_MD5_OK $1 $L"
done
# the serve-script pin the leg gate will demand (byte-verified both sides)
[ "$(md5sum "$REPO/tools/serve_arc_b70.sh" | cut -d' ' -f1)" = "$SERVE_MD5" ] \
  || { echo "R359_SHIP_REFUSED (serve_arc_b70.sh is not the expected r358c build $SERVE_MD5)"; exit 1; }
echo "R359_SERVE_MD5_CONFIRMED $SERVE_MD5 (leg SERVE_MD5 pin)"
echo "R359_LEG_MD5 $LEG_MD5 (the r358c re-leg runner, for the close-out record)"

echo "R359_SHIPPED $DST (21 files, tar md5 $TMD5)"
echo "R359_NEXT: build in a SEPARATE ssh call:"
echo "  ssh rig: nohup setsid bash /root/build/r359_build_p74b.sh \\"
echo "    > /root/build/p74b_r359_build.log 2>&1 &"
