#!/usr/bin/env bash
# r357_ship_p74.sh -- ship the P7.4 CANDIDATE-image delta to the rig
# (the staging step BEFORE tools/ar/r357_build_p74.sh runs there).
#
# WHAT SHIPS: the 21-file vllm_gaudi delta of the 361c810c content
# commit (PR #316, the r356 P7.3 landing) -- exactly the vllm_gaudi
# bytes the cert32 image (built on 39302ee1) lacks:
#   - the P7.2 qwen4 port tree, 19 files under vllm_gaudi/xpu/qwen4/
#     (incl. offload/ and ops/; host_view_ext.cpp ships as SOURCE --
#     expert_offload's lazy runtime JIT, warning-fallback on build
#     failure, an expert-offload-leg boundary, never a first-serve
#     dependency);
#   - the P7.3 wiring: vllm_gaudi/models/__init__.py (the lazy XPU
#     registration block -- the three Qwen4Exp names + the
#     Qwen4MoeForConditionalGeneration alias) and the NEW
#     vllm_gaudi/xpu/patches/qwen4_moe_config.py (the config
#     adapter class).
#
# HOW: one tarball (the subdirectory structure + four __init__.py
# basenames make flat staging collide; the tar preserves the tree)
# cut from the COMMITTED bytes via git archive, plus a .md5 sidecar;
# every remote md5 verified in a SEPARATE ssh call (the ssh-ship-race
# law).  Refuses dirty bytes and any drift of the 21 delta files
# from the r356 content commit (a CONTENT pin, never a HEAD pin --
# ships exactly the landed state).
#
# Provenance/laws: donor bytes entered per the fork-model law (r355,
# provenance headers in-file); the overlay follows the r300 cert-build
# pattern (staged md5-verified delta files OVER the installed wheel
# bytes, __pycache__ purged in-image).  This is a WORKING CANDIDATE
# image, not a certificate -- law 11: a candidate may exist ungated;
# the certificate is the cut.
#
# Then launch the build in a SEPARATE ssh call:
#   ARC_RIG=root@<rig> tools/ar/r357_ship_p74.sh
#   ssh rig: nohup setsid bash /root/build/r357_build_p74.sh \
#     > /root/build/p74_r357_build.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/p74stage_r357
PINNED_SHA=361c810c17cb9ea5fc83e64432b94ff13ab135d1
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

echo "== r357 P7.4-candidate ship (the 21-file delta tarball + the build runner)"
# content-pin, never HEAD-pin (the r300 law: md5/content equality of the
# shipped files; a HEAD-sha equality would self-deadlock against every
# later rung's squash -- the tooling PR that lands this very script
# already moves HEAD past $PINNED_SHA while leaving these bytes intact)
git -C "$REPO" diff --quiet "$PINNED_SHA" -- "${FILES[@]}" \
  || { echo "R357_SHIP_REFUSED (the 21 delta files differ from the r356 content commit $PINNED_SHA)"; exit 1; }
for f in "${FILES[@]}" tools/ar/r357_ship_p74.sh tools/ar/r357_build_p74.sh; do
  [ -f "$REPO/$f" ] || { echo "R357_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R357_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done

TARBALL="$DST/p74_delta_r357.tar"
LOCAL_TB=$(mktemp -d)/p74_delta_r357.tar
# -o BEFORE the -- pathspec separator (a first-run LOUD fail taught this:
# after --, git parses the output path as a PATHSPEC -> "outside repository")
git -C "$REPO" archive --format=tar -o "$LOCAL_TB" "$PINNED_SHA" \
  -- vllm_gaudi/models/__init__.py \
     vllm_gaudi/xpu/patches/qwen4_moe_config.py \
     vllm_gaudi/xpu/qwen4
# the tarball must carry exactly the 21 files (the archive pathspec
# is repo-prefix; count them in the local tar before shipping)
NFILES=$(git -C "$REPO" archive --format=tar "$PINNED_SHA" \
  -- vllm_gaudi/models/__init__.py \
     vllm_gaudi/xpu/patches/qwen4_moe_config.py \
     vllm_gaudi/xpu/qwen4 \
  | tar -tf - | grep -vc '/$')
[ "$NFILES" = "21" ] \
  || { echo "R357_SHIP_REFUSED (archive carries $NFILES files, expected 21)"; exit 1; }
TMD5=$(md5sum "$LOCAL_TB" | cut -d' ' -f1)

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST" < /dev/null
scp -q "$LOCAL_TB" "$RIG:$TARBALL"
echo "$TMD5  p74_delta_r357.tar" > "$LOCAL_TB.md5"
scp -q "$LOCAL_TB.md5" "$RIG:$TARBALL.md5"
scp -q "$REPO/tools/ar/r357_build_p74.sh" "$RIG:/root/build/r357_build_p74.sh"

R=$(ssh "$RIG" "md5sum $TARBALL | cut -d' ' -f1" < /dev/null)
[ "$R" = "$TMD5" ] \
  || { echo "R357_SHIP_MD5_MISMATCH p74_delta_r357.tar rig=$R local=$TMD5"; exit 1; }
echo "R357_SHIP_MD5_OK p74_delta_r357.tar $TMD5"
R=$(ssh "$RIG" "cat $TARBALL.md5" < /dev/null)
[ "$R" = "$TMD5  p74_delta_r357.tar" ] \
  || { echo "R357_SHIP_MD5_MISMATCH sidecar rig='$R' local='$TMD5  p74_delta_r357.tar'"; exit 1; }
L=$(md5sum "$REPO/tools/ar/r357_build_p74.sh" | cut -d' ' -f1)
R=$(ssh "$RIG" "md5sum /root/build/r357_build_p74.sh | cut -d' ' -f1" < /dev/null)
[ "$L" = "$R" ] \
  || { echo "R357_SHIP_MD5_MISMATCH r357_build_p74.sh rig=$R local=$L"; exit 1; }
echo "R357_SHIP_MD5_OK r357_build_p74.sh $L"

echo "R357_SHIPPED $DST (21 files, tar md5 $TMD5)"
echo "R357_NEXT: build in a SEPARATE ssh call:"
echo "  ssh rig: nohup setsid bash /root/build/r357_build_p74.sh \\"
echo "    > /root/build/p74_r357_build.log 2>&1 &"
