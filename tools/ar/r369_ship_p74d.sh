#!/usr/bin/env bash
# r369_ship_p74d.sh -- ship the P7.5b LAYER-VOICE image delta to the rig
# (the staging step BEFORE tools/ar/r369_build_p74d.sh runs there).
#
# WHY A RE-CUT (the r368 finding's remedy): the P7.5 leg 1 (r368, banked
# results/2026-12-06-p75-r368-plefullcache-green) proved the whole-table
# host-cache posture RESOLVED at the serve layer (plecache=15g on the
# ARC_SERVE_P7 line) and the front-end process environ carrying all three
# exec-block exports -- but NO instrument recorded the tier the ENGINE
# actually built: the /proc/<pid>/environ channel proved unfaithful for
# py-setproctitle'd engine processes on this stack, ple_nvme.py had no
# construction-time log, and the demand-grown tier meant no RAM delta
# discriminates 15 GiB from the 8 GB donor default on a 3-prompt battery.
# The r369 content landing (PR #339, 0bb0040a) adds the consumer's own
# voice: ONE logger.info in PleNvmePager.__init__ naming the resolved
# cache tier ("PLE paged tier: <table> cache_pages=<N> cache_gb=<G>
# page_size=<S>") -- the whole-table 15 GiB posture prints
# cache_pages=3932160, the 8 GB donor default 2097152. INFO rides vllm's
# own logger object (from vllm.logger import logger -- the ple_layer.py:21
# precedent) because vllm-namespace INFO lands FORMATTED from worker
# processes (the banked model_runner.py:396 proof) while a __name__-scoped
# vllm_gaudi logger only surfaces lastResort WARNING-only (the
# expert_offload.py:687 "workers drop INFO" mechanism). ple_nvme.py is
# baked into the p74c image, so the layer voice reaches the engine
# through p74d = p74c + the 1-file ple_nvme.py overlay of the 0bb0040a
# content commit (git diff 0c1d9347..0bb0040a -- vllm_gaudi/ names
# EXACTLY ONE file -- the r367 re-cut pattern at 1/21 scale; a CONTENT
# pin, never a HEAD pin).
#
# WHAT SHIPS (md5-verified in SEPARATE ssh calls -- the ssh-ship-race
# law):
#   - the 1-file ple_nvme.py delta tarball + .md5 sidecar, cut from the
#     COMMITTED bytes via git archive;
#   - tools/ar/r369_build_p74d.sh (the rig-side build runner);
#   - tools/serve_arc_b70.sh (UNCHANGED, the r368 build 6d048b02 -- the
#     layer-voice leg boots the r368 champion posture verbatim:
#     ARC_PLE_CACHE_GB=15 + ARC_QSA_FUSED=1);
#   - tools/ar/r369_ple_layerlog_releg.sh (the re-leg runner -- the r368
#     pattern + the R369_LAYERLOG_OK gate on the RECORDED value).
#
# Provenance/laws: the overlay follows the r300 staged-delta pattern.
# WORKING CANDIDATE, not a certificate (law 11): the candidate may exist
# ungated; the certificate is the cut.
#
# Then build in a SEPARATE ssh call:
#   ARC_RIG=root@<rig> tools/ar/r369_ship_p74d.sh
#   ssh rig: nohup setsid bash /root/build/r369_build_p74d.sh \
#     > /root/build/p74d_r369_build.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/p74stage_r369
PINNED_SHA=0bb0040a300f658958c6759bf84365efbce36e87
P74C_SHA=0c1d9347b8958f3c8ac2458b44822da20c99e2dd
PLEF=vllm_gaudi/xpu/qwen4/offload/ple_nvme.py
SERVE_MD5=6d048b02cf17ea615e0c6a685b1447a0   # the r368 build (UNCHANGED -- the leg boots the r368 champion posture)
LEG_MD5=$(md5sum "$REPO/tools/ar/r369_ple_layerlog_releg.sh" | cut -d' ' -f1)
BUILD_MD5=$(md5sum "$REPO/tools/ar/r369_build_p74d.sh" | cut -d' ' -f1)

echo "== r369 P7.5b layer-voice ship (the 1-file ple_nvme.py delta + the build runner + the unchanged r368 serve + the re-leg runner)"
# content-pin, never HEAD-pin (the r300 law: ships exactly the landed
# bytes whatever later rungs do to the tree tip)
git -C "$REPO" diff --quiet "$PINNED_SHA" -- "$PLEF" \
  || { echo "R369_SHIP_REFUSED ($PLEF differs from the content commit $PINNED_SHA)"; exit 1; }
for f in "$PLEF" tools/ar/r369_ship_p74d.sh tools/ar/r369_build_p74d.sh \
         tools/serve_arc_b70.sh tools/ar/r369_ple_layerlog_releg.sh; do
  [ -f "$REPO/$f" ] || { echo "R369_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R369_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done
# the 1-file overlay law, hard-gated: the vllm_gaudi delta from the p74c
# content commit to the pin names EXACTLY this one file
DELTA_N=$(git -C "$REPO" diff --name-only "$P74C_SHA" "$PINNED_SHA" -- vllm_gaudi/ | wc -l)
[ "$DELTA_N" = "1" ] \
  || { echo "R369_SHIP_REFUSED (the p74c->pin vllm_gaudi delta names $DELTA_N files, expected exactly $PLEF)"; exit 1; }
git -C "$REPO" diff --name-only "$P74C_SHA" "$PINNED_SHA" -- vllm_gaudi/ \
  | grep -qx "$PLEF" \
  || { echo "R369_SHIP_REFUSED (the delta file is not $PLEF)"; exit 1; }
echo "R369_DELTA_OK (p74c $P74C_SHA -> pin $PINNED_SHA: exactly 1 vllm_gaudi file, $PLEF)"

# the pinned ple_nvme.py must really carry the r369 layer voice: the
# vllm-logger import + the 8-space logger.info call + the tierlog message
# + the LRU anchor + the header rewrite record (byte-form keys, the
# r363b law)
PIN_PLEF=$(git -C "$REPO" show "$PINNED_SHA:$PLEF")
LOGIMP=$(printf '%s' "$PIN_PLEF" | grep -c '^from vllm.logger import logger$' || true)
LOGCALL=$(printf '%s' "$PIN_PLEF" | grep -c '^        logger.info($' || true)
LOGMSG=$(printf '%s' "$PIN_PLEF" | grep -c '^            "PLE paged tier: %s cache_pages=%d cache_gb=%s page_size=%d",$' || true)
LRUANCHOR=$(printf '%s' "$PIN_PLEF" | grep -c '^        self._lru = PageLRU(config.cache_pages, on_evict=self._note_evict)$' || true)
HDR=$(printf '%s' "$PIN_PLEF" | grep -c '^# Rewrites: r369' || true)
[ "$LOGIMP" = "1" ] && [ "$LOGCALL" = "1" ] && [ "$LOGMSG" = "1" ] && [ "$LRUANCHOR" = "1" ] && [ "$HDR" = "1" ] \
  || { echo "R369_SHIP_REFUSED (pinned ple_nvme.py FORM wrong: import=$LOGIMP call=$LOGCALL msg=$LOGMSG lru=$LRUANCHOR hdr=$HDR -- not the r369 layer-voice bytes)"; exit 1; }
echo "R369_PIN_OK (pinned ple_nvme.py carries the r369 construction-time tier record)"

TARBALL="$DST/p74d_delta_r369.tar"
LOCAL_TB=$(mktemp -d)/p74d_delta_r369.tar
# -o BEFORE the -- pathspec separator (the r357 archive-order law)
git -C "$REPO" archive --format=tar -o "$LOCAL_TB" "$PINNED_SHA" -- "$PLEF"
NFILES=$(git -C "$REPO" archive --format=tar "$PINNED_SHA" -- "$PLEF" | tar -tf - | grep -vc '/$')
[ "$NFILES" = "1" ] \
  || { echo "R369_SHIP_REFUSED (archive carries $NFILES files, expected 1)"; exit 1; }
TMD5=$(md5sum "$LOCAL_TB" | cut -d' ' -f1)

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST" < /dev/null
scp -q "$LOCAL_TB" "$RIG:$TARBALL"
echo "$TMD5  p74d_delta_r369.tar" > "$LOCAL_TB.md5"
scp -q "$LOCAL_TB.md5" "$RIG:$TARBALL.md5"
scp -q "$REPO/tools/ar/r369_build_p74d.sh" "$RIG:/root/build/r369_build_p74d.sh"
scp -q "$REPO/tools/serve_arc_b70.sh" "$RIG:/root/build/serve_arc_b70.sh"
scp -q "$REPO/tools/ar/r369_ple_layerlog_releg.sh" "$RIG:/root/build/r369_ple_layerlog_releg.sh"

R=$(ssh "$RIG" "md5sum $TARBALL | cut -d' ' -f1" < /dev/null)
[ "$R" = "$TMD5" ] \
  || { echo "R369_SHIP_MD5_MISMATCH p74d_delta_r369.tar rig=$R local=$TMD5"; exit 1; }
echo "R369_SHIP_MD5_OK p74d_delta_r369.tar $TMD5"
R=$(ssh "$RIG" "cat $TARBALL.md5" < /dev/null)
[ "$R" = "$TMD5  p74d_delta_r369.tar" ] \
  || { echo "R369_SHIP_MD5_MISMATCH sidecar rig='$R' local='$TMD5  p74d_delta_r369.tar'"; exit 1; }
for pair in "tools/ar/r369_build_p74d.sh /root/build/r369_build_p74d.sh" \
            "tools/serve_arc_b70.sh /root/build/serve_arc_b70.sh" \
            "tools/ar/r369_ple_layerlog_releg.sh /root/build/r369_ple_layerlog_releg.sh"; do
  set -- $pair
  L=$(md5sum "$REPO/$1" | cut -d' ' -f1)
  R=$(ssh "$RIG" "md5sum $2 | cut -d' ' -f1" < /dev/null)
  [ "$L" = "$R" ] \
    || { echo "R369_SHIP_MD5_MISMATCH $1 rig=$R local=$L"; exit 1; }
  echo "R369_SHIP_MD5_OK $1 $L"
done
# the serve-script pin the leg gate will demand (byte-verified both sides)
[ "$(md5sum "$REPO/tools/serve_arc_b70.sh" | cut -d' ' -f1)" = "$SERVE_MD5" ] \
  || { echo "R369_SHIP_REFUSED (serve_arc_b70.sh is not the expected r368 build $SERVE_MD5)"; exit 1; }
echo "R369_SERVE_MD5_CONFIRMED $SERVE_MD5 (leg SERVE_MD5 pin, the unchanged r368 build)"
echo "R369_LEG_MD5 $LEG_MD5 (the layer-voice re-leg runner)"
echo "R369_BUILD_MD5 $BUILD_MD5 (the rig-side build runner)"

echo "R369_SHIPPED $DST (1 file, tar md5 $TMD5)"
echo "R369_NEXT: build in a SEPARATE ssh call:"
echo "  ssh rig: nohup setsid bash /root/build/r369_build_p74d.sh \\"
echo "    > /root/build/p74d_r369_build.log 2>&1 &"
