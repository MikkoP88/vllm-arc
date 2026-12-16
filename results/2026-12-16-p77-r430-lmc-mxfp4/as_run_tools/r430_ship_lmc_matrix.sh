#!/bin/bash
# r430_ship_lmc_matrix.sh -- ship the r430 QWEN4 PER-LANE LMC
# MATRIX leg tool set to the rig. NO image, NO engine bytes: the p74t
# image is BUILT and in place (r422, PR #409); this ship moves only
# the leg's own instruments -- every vehicle byte-identical to the
# r429 leg's own (NO new vehicle this leg; the runner alone is new):
# rig. NO image, NO engine bytes: the p74t image is BUILT and in place
# (r422, PR #409); this ship moves only the leg's own instruments:
#   - THE r429 probe overlay (tools/ar/r429_overlays/
#     r429_kvtag_probe_det.py: DERIVED by tools/ar/r429_kvtag_block.py
#     from the committed r427 vehicle -- its bytes BYTE-IDENTICAL + ONE
#     blank line + THE KVTAG REGISTRY BLOCK [the engine KV-dtype
#     identity tag's capture seats: kvkey / kvop / kvhit / the CAP
#     ladder / the seed wrap]; INERT unless VLLM_ARC_R429_LADDER=1 --
#     the arm crosses docker exec only through the serve build's own
#     passthrough line [tools/ar/r429_serve_delta.sh applied it BEFORE
#     this ship]) -- container-layer bind, the image bytes never touched
#   - THE r429-PATCHED ADAPTER (vllm_gaudi/xpu/patches/lmcint/
#     vllm_v1_adapter.py: the r421 kit adapter + the engine KV-dtype
#     identity tag funnel -- every LMCache key seat composes ONE
#     role-symmetric signature; the mamba tier one key space); bound
#     over the installed adapter by the serve script's
#     ARC_PD_LMCDIAG_AD knob -- the image bytes never touched, the
#     image's own installed adapter stays the r421 kit bytes
#   - THE KVTAG LADDER's offline CPU proof (r429_tagproof.py: the same
#     transient recipe, docker run --rm --network none, NO engine boot,
#     NO GPU; the adapter funnel extracted verbatim, the identity-
#     isolation A/B on a REAL LMCacheEngine, the lookup server, the CAP
#     ladder on marked stub seats, the line-form census, ARM T: THE
#     PREFIX COUPLING -- the proof mounts THIS LEG'S RUNNER, extracts
#     its kvtag census seat, prints its OWN registry lines through the
#     image's OWN system_utils._add_prefix and reads them back by that
#     census; it prints ITS OWN R429_TAGPROOF_OK marker, which the
#     runner greps by that name; a FAIL = REFUSAL, no live leg on an
#     unproven tag funnel)
#   - the r427 probe VEHICLE (tools/ar/r427_overlays/
#     r427_mxrt_probe_det.py: DERIVED by tools/ar/r427_mxrt_block.py from
#     the committed r424 vehicle -- its bytes BYTE-IDENTICAL + ONE blank
#     line + THE IDX/MAMBA ROUND-TRIP REGISTRY BLOCK; the r429 overlay's
#     DERIVATION SOURCE, shipped beside it: the mx proof mounts it for
#     the prefix law, the tag proof for the overlay's own derivation
#     law) -- a read-only mount for the proofs here, never the cell-C
#     bind (the r429 overlay is)
#   - the mx registry's offline CPU proof (r428_mxproof.py: the r428
#     derivation of the r427 proof + ARM T THE PREFIX COUPLING -- the
#     same transient recipe, docker run --rm --network none, NO engine
#     boot, NO GPU; the proof mounts THIS LEG'S RUNNER, extracts its
#     census seat, prints its OWN registry lines through the image's
#     OWN system_utils._add_prefix and reads them back by that census
#     [plain + colored + bare]; r429 runs it over the r427 VEHICLE +
#     the r429-PATCHED adapter -- the live bind's own bytes; it prints
#     ITS OWN R428_MXPROOF_OK marker, which the runner greps by that
#     name; a FAIL = REFUSAL, no live leg on a registry the census
#     cannot read)
#   - the r424 probe overlay (tools/ar/r424_overlays/r424_rt_probe_det.py
#     -- the r427 vehicle's DERIVATION SOURCE, shipped beside it: the mx
#     proof mounts both for the prefix law; the r420 + r424 proofs run
#     over the r429 overlay in the runner's own preflight)
#   - the r416 control overlay (the committed r416 bytes: the N2 twin --
#     the stride-blind readback stays INERT beside the wrap)
#   - the offline CPU proof (r420_probeproof_p74s.py: the r418 recipe,
#     42 checks; docker run --rm --network none, NO engine boot, NO GPU
#     -- IMAGE-AGNOSTIC for p74t: its installed-byte gate pins ONLY the
#     detector + transfer shadow pair, byte-identical on p74t; it prints
#     ITS OWN R420_PROBEPROOF_OK marker, which the runner greps by that
#     name; the runner's own preflight runs it BEFORE any live step; a
#     FAIL = REFUSAL, no live leg on a broken vehicle)
#   - the rt registry's offline CPU proof (r424_rtproof.py: the same
#     transient recipe -- docker run --rm --network none, NO engine boot,
#     NO GPU -- the registry on the image's own torch (CPU): the line
#     forms, the HIT arm, the deliberate-miss control, the mixed-lineage
#     + the zero-row + THE ARMED-WINDOW arms; it prints ITS OWN
#     R424_RTPROOF_OK marker, which the runner greps by that name; a
#     FAIL = REFUSAL, no live leg on an unreadable registry)
#   - the derived runner (r430_lmc_matrix_p74t.sh, the r429 derivation:
#     the r429 chain carried VERBATIM [the churn cell + the r421 slot-plan
#     gates + the FM census + the round-trip census + the warm trigger +
#     the chunk-plan gate + the battery v2 + THE MX CENSUS v2 + THE KVTAG
#     LADDER] + THE r430 DELIVERABLE [the lane axis: ONE KV-dtype lane
#     per invocation -- mxfp8 | mxk8v4 | mxfp4, the FIRST MX packed-row
#     ARC_LMC=1 boots on the qwen4 lane; the lane-form gates + THE
#     BOOT-INV ROW-WIDTH TRIAD + THE F2 SCALE-COVERAGE RECORD; the
#     stale-container law, FOUR offline proof preflights] -- ONE
#     verdict per lane)
# DERIVED, NEVER HAND-EDITED: this file too is the output of
# tools/ar/r430_make_runner.py (over the tracked r429 ship tool, md5
# 2d97822869ace914d5952bbe49e93b48) -- the runner md5 pin below is computed from the
# EMITTED runner bytes, never typed; the derivation diff ships at
# tools/ar/r430_overlays/DERIVATION-r430_ship_lmc_matrix.sh.diff
# The ship REFUSES unless: the eleven files are TRACKED-COMMITTED-CLEAN
# (a staged-but-uncommitted tool never ships), the local md5s equal the
# pinned constants, the p74t image is present, NO arc leg is live, W14
# radiance-test is healthy at identity qwen3.8-flashnext, and the rig's
# serve build is byte-verified in place (the r429 build: the r386
# build + the two r429 passthroughs -- tools/ar/r429_serve_delta.sh
# applies it BEFORE this ship; NEVER re-shipped). Rig address from the
# caller's environment (law 8).
#   (the serve build gate below verifies the r429 build IN PLACE --
#   applied at the r429 leg; run tools/ar/r429_serve_delta.sh ONLY
#   if that gate refuses)
#   ARC_RIG=<user>@<rig-host> tools/ar/r430_ship_lmc_matrix.sh
# Then the LAUNCH in a SEPARATE ssh call (the ssh-ship-race law; the
# ship and the launch are never one call) -- ONE command, stdin from
# /dev/null, the & binds to nohup setsid alone (never over a whole
# &&-list):
#   ssh <user>@<rig-host> 'nohup setsid bash /root/build/r430_lmc_matrix_p74t.sh mxfp8 > /root/build/p77_r430_lmc_mxfp8/leg.log 2>&1 < /dev/null &' < /dev/null
#   (the lane is the argv: mxfp8 | mxk8v4 | mxfp4, ONE lane per
#   launch -- never a second leg while one is live; the log dirs
#   for all three lanes are pre-made by this ship [the
#   launch-window law]; poll
#   /root/build/p77_r430_lmc_<lane>/leg.log for R430_LMC_VERDICT;
#   the EXIT-trap W14 CLEAN restore fires at the runner's close-out)
#   (a HARD STOP -- R430_W14_STOP: FAIL [W14 still running or host port
#   8000 still held after the stop] or R430_C_IDENTITY: FAIL [the port's
#   responder is not this leg's own live EngineCore] -- ends the leg
#   BEFORE the verdict line; the leg log's last line is the trap's
#   W14_RESTORE rc=; fix the chain, re-leg)
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/r424
DST427=/root/build/r427
DST428=/root/build/r428
DST429=/root/build/r429
LEGDIR=/root/build/p77_r430_lmc
IMG=vllm-arc:v0.30.0-b70-p74t
OVERLAY=tools/ar/r424_overlays/r424_rt_probe_det.py
R416=tools/ar/r416_overlays/r416_probe_det.py
PROOF=tools/ar/r420_probeproof_p74s.py
RUNNER=tools/ar/r430_lmc_matrix_p74t.sh
OVERLAY_MD5=7efb846eb1563d9e356d0db29e038f2d
R416_MD5=eb7a54157215e5c90bc9b72cd5237bbe
PROOF_MD5=c79136a8be650be7059fea1a45be73da
RTPROOF=tools/ar/r424_rtproof.py
RTPROOF_MD5=069a8539e39e6b353e17b43b3386c3db
MXOVERLAY=tools/ar/r427_overlays/r427_mxrt_probe_det.py
MXOVERLAY_MD5=52cef638be7e194a0e3baacf780c246f
MXPROOF=tools/ar/r428_mxproof.py
MXPROOF_MD5=32b40915eda205fce5852e53a59de784
TAGOVERLAY=tools/ar/r429_overlays/r429_kvtag_probe_det.py
TAGOVERLAY_MD5=ea6156c4711f17c478417c97af0a713e
TAGPROOF=tools/ar/r429_tagproof.py
TAGPROOF_MD5=5f51503170439cb8aea0a65d21ea63a9
ADAPTER=vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py
ADAPTER_MD5=a7b3bbf6ac5d6f5270550bdc09dd444e
RUNNER_MD5=3e9db35a66023a88e216f193f4e0b0b9
SERVE_MD5=24017a9544c43d3b0397e3003bfcdbd3   # the rig-side r429 build pin
SERVE_BAK_MD5=c02fa7a2ea0b999eb6c74b3316e53ecc  # the rig-side r386 backup

echo "== r430 lmc-matrix ship (the r429 chain's own vehicles byte-identical [the r429 overlay + the r429-patched adapter + the r427 vehicle + the r416 control + the FOUR offline proofs] + the r430 runner [the r429 derivation + THE LANE AXIS: the qwen4 MX packed lanes at ARC_LMC=1 -- ONE lane per launch, the fp8_e4m3 lane r429's own banked GREEN])"
# the eleven shipped/plumbed files TRACKED-COMMITTED-CLEAN: ls-files
# first (git diff --quiet is vacuous for an untracked path -- the
# existence-only gate class), then HEAD (a staged-but-uncommitted tool
# must refuse)
for f in "$OVERLAY" "$R416" "$PROOF" "$RTPROOF" "$MXOVERLAY" "$MXPROOF" "$TAGOVERLAY" "$TAGPROOF" "$ADAPTER" "$RUNNER" tools/ar/r430_ship_lmc_matrix.sh; do
  [ -f "$REPO/$f" ] || { echo "R430_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" ls-files --error-unmatch -- "$f" >/dev/null 2>&1 \
    || { echo "R430_SHIP_REFUSED ($f untracked -- commit first)"; exit 1; }
  git -C "$REPO" diff --quiet HEAD -- "$f" \
    || { echo "R430_SHIP_REFUSED ($f differs from HEAD -- commit first)"; exit 1; }
done
# the local md5s == the pinned constants (a HEAD that drifted from the
# pin -- e.g. a regenerated runner without the ship update -- refuses)
check_md5() {  # check_md5 <path> <want> <label>
  local got
  got=$(md5sum "$REPO/$1" | cut -d' ' -f1)
  [ "$got" = "$2" ] \
    || { echo "R430_SHIP_REFUSED ($3 md5 $got != $2)"; exit 1; }
  echo "R430_LOCAL_MD5_OK $3 $got"
}
check_md5 "$OVERLAY" "$OVERLAY_MD5" "the rt probe overlay"
check_md5 "$R416" "$R416_MD5" "the r416 control"
check_md5 "$PROOF" "$PROOF_MD5" "the offline proof"
check_md5 "$RTPROOF" "$RTPROOF_MD5" "the rt proof"
check_md5 "$MXOVERLAY" "$MXOVERLAY_MD5" "the r427 probe overlay"
check_md5 "$MXPROOF" "$MXPROOF_MD5" "the mx proof"
check_md5 "$TAGOVERLAY" "$TAGOVERLAY_MD5" "the r429 probe overlay"
check_md5 "$TAGPROOF" "$TAGPROOF_MD5" "the tag proof"
check_md5 "$ADAPTER" "$ADAPTER_MD5" "the patched adapter"
check_md5 "$RUNNER" "$RUNNER_MD5" "the derived runner"

# ---- the rig-state gates (each its own ssh call, < /dev/null) ----
# the p74t image present
N=$(ssh "$RIG" "docker images --format '{{.Repository}}:{{.Tag}}' | grep -c '^$IMG\$'" < /dev/null)
[ "$N" = "1" ] \
  || { echo "R430_SHIP_REFUSED (the $N $IMG images on the rig -- expected exactly 1; run the r422 build first)"; exit 1; }
echo "R430_IMAGE_OK $IMG"
# NO arc leg live (never launch a second leg while one is live)
N=$(ssh "$RIG" "docker ps --format '{{.Names}}' | grep -c '^arc-'" < /dev/null || true)
[ "$N" = "0" ] \
  || { echo "R430_SHIP_REFUSED ($N arc container(s) live -- never launch a second leg while one is live)"; exit 1; }
N=$(ssh "$RIG" "pgrep -fc '[r]430_lmc_matrix_p74t.sh'" < /dev/null || true)
[ "${N:-0}" = "0" ] \
  || { echo "R430_SHIP_REFUSED (an r430 runner process is live)"; exit 1; }
echo "R430_NO_LEG_LIVE"
# W14 radiance-test healthy at identity (W14 owns host port 8000: the
# health gate is the /v1/models identity, never /health)
W=$(ssh "$RIG" "docker exec radiance-test curl -s -m 10 http://127.0.0.1:8000/v1/models 2>/dev/null | grep -c qwen3.8-flashnext" < /dev/null || true)
[ "${W:-0}" -ge 1 ] \
  || { echo "R430_SHIP_REFUSED (W14 radiance-test not serving qwen3.8-flashnext -- restore per the CLEAN recipe BEFORE this ship)"; exit 1; }
echo "R430_W14_OK (identity qwen3.8-flashnext)"
# the serve build law, RIG-SIDE (the r388/r391 precedent + the r429
# delta: the r429 build is the rig's persisted file -- the r386 build +
# the two r429 passthroughs, applied by tools/ar/r429_serve_delta.sh
# BEFORE this ship; verified in place, NEVER re-shipped)
RSV=$(ssh "$RIG" "md5sum /root/build/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1" < /dev/null)
[ "$RSV" = "$SERVE_MD5" ] \
  || { echo "R430_SERVE_REFUSED (the rig's serve_arc_b70.sh md5 '$RSV' != the r429 build $SERVE_MD5 -- run tools/ar/r429_serve_delta.sh BEFORE this ship [the r386 build + the two r429 passthroughs]; never ship the repo's r372-lineage copy over it)"; exit 1; }
RBAK=$(ssh "$RIG" "md5sum /root/build/serve_arc_b70.sh.r386bak 2>/dev/null | cut -d' ' -f1" < /dev/null)
[ "$RBAK" = "$SERVE_BAK_MD5" ] \
  || { echo "R430_SERVE_BAK_REFUSED (the rig's .r386bak md5 '$RBAK' != $SERVE_BAK_MD5 -- the restore path must stay byte-exact)"; exit 1; }
echo "R430_SERVE_FORM_OK (the rig's serve_arc_b70.sh == the r429 build $SERVE_MD5 [the r386 build + the two default-identical r429 passthroughs -- the runner counts both FORMs] + the r386 backup restorable @ $SERVE_BAK_MD5 -- VERIFIED IN PLACE, never re-shipped)"

# ---- the ship (the log dir PRE-MADE -- the launch writes leg.log
# there; then scp, then the md5 verify in SEPARATE ssh calls) ----
ssh "$RIG" "mkdir -p $DST $DST427 $DST428 $DST429 ${LEGDIR}_mxfp8 ${LEGDIR}_mxk8v4 ${LEGDIR}_mxfp4" < /dev/null
scp -q "$REPO/$OVERLAY" "$RIG:$DST/r424_rt_probe_det.py"
scp -q "$REPO/$R416" "$RIG:$DST/r416_probe_det.py"
scp -q "$REPO/$PROOF" "$RIG:$DST/r420_probeproof_p74s.py"
scp -q "$REPO/$RTPROOF" "$RIG:$DST/r424_rtproof.py"
scp -q "$REPO/$MXOVERLAY" "$RIG:$DST427/r427_mxrt_probe_det.py"
scp -q "$REPO/$MXPROOF" "$RIG:$DST428/r428_mxproof.py"
scp -q "$REPO/$TAGOVERLAY" "$RIG:$DST429/r429_kvtag_probe_det.py"
scp -q "$REPO/$TAGPROOF" "$RIG:$DST429/r429_tagproof.py"
scp -q "$REPO/$ADAPTER" "$RIG:$DST429/vllm_v1_adapter.py"
scp -q "$REPO/$RUNNER" "$RIG:/root/build/r430_lmc_matrix_p74t.sh"
R=$(ssh "$RIG" "md5sum $DST/r424_rt_probe_det.py | cut -d' ' -f1" < /dev/null)
[ "$R" = "$OVERLAY_MD5" ] \
  || { echo "R430_SHIP_MD5_MISMATCH r424_rt_probe_det.py rig=$R local=$OVERLAY_MD5"; exit 1; }
R=$(ssh "$RIG" "md5sum $DST/r416_probe_det.py | cut -d' ' -f1" < /dev/null)
[ "$R" = "$R416_MD5" ] \
  || { echo "R430_SHIP_MD5_MISMATCH r416_probe_det.py rig=$R local=$R416_MD5"; exit 1; }
R=$(ssh "$RIG" "md5sum $DST/r420_probeproof_p74s.py | cut -d' ' -f1" < /dev/null)
[ "$R" = "$PROOF_MD5" ] \
  || { echo "R430_SHIP_MD5_MISMATCH r420_probeproof_p74s.py rig=$R local=$PROOF_MD5"; exit 1; }
R=$(ssh "$RIG" "md5sum $DST/r424_rtproof.py | cut -d' ' -f1" < /dev/null)
[ "$R" = "$RTPROOF_MD5" ] \
  || { echo "R430_SHIP_MD5_MISMATCH r424_rtproof.py rig=$R local=$RTPROOF_MD5"; exit 1; }
R=$(ssh "$RIG" "md5sum $DST427/r427_mxrt_probe_det.py | cut -d' ' -f1" < /dev/null)
[ "$R" = "$MXOVERLAY_MD5" ] \
  || { echo "R430_SHIP_MD5_MISMATCH r427_mxrt_probe_det.py rig=$R local=$MXOVERLAY_MD5"; exit 1; }
R=$(ssh "$RIG" "md5sum $DST428/r428_mxproof.py | cut -d' ' -f1" < /dev/null)
[ "$R" = "$MXPROOF_MD5" ] \
  || { echo "R430_SHIP_MD5_MISMATCH r428_mxproof.py rig=$R local=$MXPROOF_MD5"; exit 1; }
R=$(ssh "$RIG" "md5sum $DST429/r429_kvtag_probe_det.py | cut -d' ' -f1" < /dev/null)
[ "$R" = "$TAGOVERLAY_MD5" ] \
  || { echo "R430_SHIP_MD5_MISMATCH r429_kvtag_probe_det.py rig=$R local=$TAGOVERLAY_MD5"; exit 1; }
R=$(ssh "$RIG" "md5sum $DST429/r429_tagproof.py | cut -d' ' -f1" < /dev/null)
[ "$R" = "$TAGPROOF_MD5" ] \
  || { echo "R430_SHIP_MD5_MISMATCH r429_tagproof.py rig=$R local=$TAGPROOF_MD5"; exit 1; }
R=$(ssh "$RIG" "md5sum $DST429/vllm_v1_adapter.py | cut -d' ' -f1" < /dev/null)
[ "$R" = "$ADAPTER_MD5" ] \
  || { echo "R430_SHIP_MD5_MISMATCH vllm_v1_adapter.py rig=$R local=$ADAPTER_MD5"; exit 1; }
R=$(ssh "$RIG" "md5sum /root/build/r430_lmc_matrix_p74t.sh | cut -d' ' -f1" < /dev/null)
[ "$R" = "$RUNNER_MD5" ] \
  || { echo "R430_SHIP_MD5_MISMATCH r430_lmc_matrix_p74t.sh rig=$R local=$RUNNER_MD5"; exit 1; }
echo "R430_SHIP_MD5_OK (10 files: the r429 overlay $TAGOVERLAY_MD5 + the tag proof $TAGPROOF_MD5 + the patched adapter $ADAPTER_MD5 + the r427 overlay $MXOVERLAY_MD5 + the mx proof $MXPROOF_MD5 + the r424 overlay $OVERLAY_MD5 + the r416 control $R416_MD5 + the r420 proof $PROOF_MD5 + the rt proof $RTPROOF_MD5 + the runner $RUNNER_MD5)"
echo "R430_NEXT: the LAUNCH in a SEPARATE ssh call (the ssh-ship-race law) -- ONE command, stdin from /dev/null, the & binds to nohup setsid alone (never over a whole &&-list):"
echo "  ssh <user>@<rig-host> 'nohup setsid bash /root/build/r430_lmc_matrix_p74t.sh mxfp8 > ${LEGDIR}_mxfp8/leg.log 2>&1 < /dev/null &' < /dev/null"
echo "  (the log dir is pre-made above [the launch-window law]; the runner runs FOUR offline CPU proof preflights itself [the r420 vehicle proof + the rt registry proof + the r428 mx registry proof + the r429 tag proof, the last two incl. arm T: the prefix coupling -- the proofs mount THIS runner's census seats]: a REFUSAL line aborts before any engine boot; poll the launched lane's ${LEGDIR}_<lane>/leg.log [mxfp8 | mxk8v4 | mxfp4] for R430_LMC_VERDICT; the EXIT-trap W14 CLEAN restore fires at close-out)"
echo "R430_SHIP_DONE"

