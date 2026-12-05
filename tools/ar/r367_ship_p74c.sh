#!/usr/bin/env bash
# r367_ship_p74c.sh -- ship the P7.4c FUSED-TOPK-candidate image delta to
# the rig (the staging step BEFORE tools/ar/r367_build_p74c.sh runs there).
#
# WHY A RE-CUT (r366/r366b): the p74b first serve ran GREEN on the
# torch-chain selection posture (r364, banked results/
# 2026-12-05-p74-r364-firstserve-green) with the fused topk DEFERRED to
# its own measured rung -- the r363 GPU oracle proved the runtime-rank
# fused kernel broken at the qwen4 indexer geometry (knockout census
# short, fill-region junk, nondeterministic selections at rows=1088 x
# block_topk=512). The r365 differential (variant E) named the fix and
# the r366 landing (be3fef7f) shipped it: the rank axis restructured
# into THREE DISJOINT out regions (defect 6b -- every out lane written
# exactly once, no store-order left to lose) + tl.debug_barrier() after
# the knockout store inside the block>=0 scalar guard (defect 6a -- the
# store is VISIBLE to the next rank's strip load; r365 E proved the
# barrier turns the census exact at every cell and scale). The r366
# oracle re-run (r366b, evidence /root/build/logs/r366_oracle_20261205_
# 225557) is GREEN: fail_count=0 tie_benign_rows=8 -- census EXACT at
# every cell, zero UNWRITTEN/GUARD, all five exhaustion cells green,
# DET_OK, FRESH_OK, compile <= 13.97 s, and the 3 residual mismatches
# proven the benign TIE-ORDER class (adjacent-rank swaps of bit-equal
# scores; the device topk's small-k sort network flips tied pairs the
# kernel's lowest-index-first scan orders the other way -- set-equal
# selection, element-wise bit-equal values, unobservable downstream;
# the qwen4 production geometry bt512/prefill1088 fully bit-exact).
# ops/qsa.py is baked into the p74b image, so the fixed kernel needs
# the re-cut: p74c = p74b + the 1-file qsa.py overlay of the 0c1d9347
# content commit (the r366 + r366b landings; the ONLY vllm_gaudi byte
# that differs from the p74b content commit 3b51130d -- git diff
# 3b51130d..0c1d9347 -- vllm_gaudi/ names exactly this one file).
#
# WHAT SHIPS (md5-verified in SEPARATE ssh calls -- the ssh-ship-race
# law):
#   - the 1-file qsa.py delta tarball + .md5 sidecar, cut from the
#     COMMITTED bytes via git archive (a CONTENT pin, never a HEAD
#     pin -- the r357 self-deadlock lesson);
#   - tools/ar/r367_build_p74c.sh (the rig-side build runner);
#   - tools/serve_arc_b70.sh (UNCHANGED, the r364 build e959ac5d --
#     its EXPLICIT ARC_QSA_FUSED=1 override is the re-leg vehicle:
#     "an EXPLICIT value always wins on every family");
#   - tools/ar/r367_fused_topk_releg.sh (the re-leg runner -- the r358
#     pattern with the topk axis INVERTED).
#
# Provenance/laws: the overlay follows the r300 staged-delta pattern.
# WORKING CANDIDATE, not a certificate (law 11): the candidate may
# exist ungated; the certificate is the cut.
#
# Then launch the build in a SEPARATE ssh call:
#   ARC_RIG=root@<rig> tools/ar/r367_ship_p74c.sh
#   ssh rig: nohup setsid bash /root/build/r367_build_p74c.sh \
#     > /root/build/p74c_r367_build.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/p74stage_r367
PINNED_SHA=0c1d9347b8958f3c8ac2458b44822da20c99e2dd
QSA=vllm_gaudi/xpu/qwen4/ops/qsa.py
SERVE_MD5=e959ac5db16c923b56d3093e46346ac1   # the r364 build (UNCHANGED -- its explicit override is the re-leg vehicle)
LEG_MD5=$(md5sum "$REPO/tools/ar/r367_fused_topk_releg.sh" | cut -d' ' -f1)
BUILD_MD5=$(md5sum "$REPO/tools/ar/r367_build_p74c.sh" | cut -d' ' -f1)

echo "== r367 P7.4c fused-topk-candidate ship (the 1-file qsa.py delta + the build runner + the unchanged r364 serve + the re-leg runner)"
# content-pin, never HEAD-pin (the r300 law: ships exactly the landed
# bytes whatever later rungs do to the tree tip)
git -C "$REPO" diff --quiet "$PINNED_SHA" -- "$QSA" \
  || { echo "R367_SHIP_REFUSED ($QSA differs from the content commit $PINNED_SHA)"; exit 1; }
for f in "$QSA" tools/ar/r367_ship_p74c.sh tools/ar/r367_build_p74c.sh \
         tools/serve_arc_b70.sh tools/ar/r367_fused_topk_releg.sh; do
  [ -f "$REPO/$f" ] || { echo "R367_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R367_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done

# the pinned qsa.py must really carry the r366 fix: the three-region
# out-store guard + the 12-space debug_barrier call present, the OLD
# unguarded adjacency absent (byte-form keys, the r363b law)
PIN_QSA=$(git -C "$REPO" show "$PINNED_SHA:$QSA")
GUARD=$(printf '%s' "$PIN_QSA" | grep -c '^        if (block >= 0) | (k < complete_blocks):$' || true)
BAR12=$(printf '%s' "$PIN_QSA" | grep -c '^            tl.debug_barrier()$' || true)
KOGUARD=$(printf '%s' "$PIN_QSA" | grep -c '^        if block >= 0:$' || true)
OLDADJ=$(printf '%s' "$PIN_QSA" | grep -A1 '^            block = -1$' | grep -c '^        out_cols = k \* COMPRESS_RATIO' || true)
[ "$GUARD" = "1" ] && [ "$BAR12" = "1" ] && [ "$KOGUARD" = "1" ] && [ "$OLDADJ" = "0" ] \
  || { echo "R367_SHIP_REFUSED (pinned qsa.py FORM wrong: guard=$GUARD barrier12=$BAR12 koguard=$KOGUARD oldadj=$OLDADJ -- not the r366 fix bytes)"; exit 1; }
echo "R367_PIN_OK (pinned qsa.py carries the r366 three-region + barrier fix)"

TARBALL="$DST/p74c_delta_r367.tar"
LOCAL_TB=$(mktemp -d)/p74c_delta_r367.tar
# -o BEFORE the -- pathspec separator (the r357 archive-order law)
git -C "$REPO" archive --format=tar -o "$LOCAL_TB" "$PINNED_SHA" -- "$QSA"
NFILES=$(git -C "$REPO" archive --format=tar "$PINNED_SHA" -- "$QSA" | tar -tf - | grep -vc '/$')
[ "$NFILES" = "1" ] \
  || { echo "R367_SHIP_REFUSED (archive carries $NFILES files, expected 1)"; exit 1; }
TMD5=$(md5sum "$LOCAL_TB" | cut -d' ' -f1)

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST" < /dev/null
scp -q "$LOCAL_TB" "$RIG:$TARBALL"
echo "$TMD5  p74c_delta_r367.tar" > "$LOCAL_TB.md5"
scp -q "$LOCAL_TB.md5" "$RIG:$TARBALL.md5"
scp -q "$REPO/tools/ar/r367_build_p74c.sh" "$RIG:/root/build/r367_build_p74c.sh"
scp -q "$REPO/tools/serve_arc_b70.sh" "$RIG:/root/build/serve_arc_b70.sh"
scp -q "$REPO/tools/ar/r367_fused_topk_releg.sh" "$RIG:/root/build/r367_fused_topk_releg.sh"

R=$(ssh "$RIG" "md5sum $TARBALL | cut -d' ' -f1" < /dev/null)
[ "$R" = "$TMD5" ] \
  || { echo "R367_SHIP_MD5_MISMATCH p74c_delta_r367.tar rig=$R local=$TMD5"; exit 1; }
echo "R367_SHIP_MD5_OK p74c_delta_r367.tar $TMD5"
R=$(ssh "$RIG" "cat $TARBALL.md5" < /dev/null)
[ "$R" = "$TMD5  p74c_delta_r367.tar" ] \
  || { echo "R367_SHIP_MD5_MISMATCH sidecar rig='$R' local='$TMD5  p74c_delta_r367.tar'"; exit 1; }
for pair in "tools/ar/r367_build_p74c.sh /root/build/r367_build_p74c.sh" \
            "tools/serve_arc_b70.sh /root/build/serve_arc_b70.sh" \
            "tools/ar/r367_fused_topk_releg.sh /root/build/r367_fused_topk_releg.sh"; do
  set -- $pair
  L=$(md5sum "$REPO/$1" | cut -d' ' -f1)
  R=$(ssh "$RIG" "md5sum $2 | cut -d' ' -f1" < /dev/null)
  [ "$L" = "$R" ] \
    || { echo "R367_SHIP_MD5_MISMATCH $1 rig=$R local=$L"; exit 1; }
  echo "R367_SHIP_MD5_OK $1 $L"
done
# the serve-script pin the leg gate will demand (byte-verified both sides)
[ "$(md5sum "$REPO/tools/serve_arc_b70.sh" | cut -d' ' -f1)" = "$SERVE_MD5" ] \
  || { echo "R367_SHIP_REFUSED (serve_arc_b70.sh is not the expected r364 build $SERVE_MD5)"; exit 1; }
echo "R367_SERVE_MD5_CONFIRMED $SERVE_MD5 (leg SERVE_MD5 pin, the unchanged r364 build)"
echo "R367_LEG_MD5 $LEG_MD5 (the fused-topk re-leg runner)"
echo "R367_BUILD_MD5 $BUILD_MD5 (the rig-side build runner)"

echo "R367_SHIPPED $DST (1 file, tar md5 $TMD5)"
echo "R367_NEXT: build in a SEPARATE ssh call:"
echo "  ssh rig: nohup setsid bash /root/build/r367_build_p74c.sh \\"
echo "    > /root/build/p74c_r367_build.log 2>&1 &"
