#!/bin/bash
# r420_ship_cellc.sh -- ship the r420 LIVE cell-C re-leg tool set to
# the rig. NO image, NO engine bytes: the p74s image is BUILT and in
# place (r419, PR #406); this ship moves only the leg's own instruments:
#   - the r420 probe overlay (r420_probe_det.py: the committed r418
#     detector bytes + the appended SEAT-FIXED + REGISTERED-READBACK
#     capture block -- the readback through the REGISTERED page view
#     [reg=], the independent basic-indexing slices [slice=], the
#     pre-transfer frozen snapshot [frozen=], the non-vacuity term
#     [nz=1]; the r394i stride-blind from-ptr re-read conviction
#     closed) -- container-layer bind, the image bytes never touched
#   - the r416 control overlay (the committed r416 bytes, md5-identical
#     to the r394i/r417 bank as-run artifacts: the N2 twin -- the
#     stride-blind readback stays INERT beside the r420 wrap; its RED
#     over the fixed pool is the r418 oracle's own conviction proof)
#   - the offline CPU proof (r420_probeproof_p74s.py: the r418 recipe,
#     42 checks; docker run --rm --network none, NO engine boot, NO GPU
#     -- the runner's own preflight runs it against the shipped overlay
#     + control BEFORE any live step; a FAIL = REFUSAL, no live leg on
#     a broken vehicle)
#   - the derived runner (r420_lmc_cellc_p74s.sh, the r409b derivation
#     from the banked r394i as-run: the churn cell, the score-level
#     identity contract, the MTP acceptance discriminator [the banked
#     calibration: p1 native 238-of-426 vs p2 loaded 1-of-1138], the
#     EXTHR pattern fix, the UNREGISTERED-fallback ABSENCE gate, the
#     three-r418-hypotheses ledger)
# The ship REFUSES unless: the five files are TRACKED-COMMITTED-CLEAN
# (a staged-but-uncommitted tool never ships), the local md5s equal the
# pinned constants, the p74s image is present, NO arc leg is live, W14
# radiance-test is healthy at identity qwen3.8-flashnext, and the rig's
# serve build is byte-verified in place (the r386 build, NEVER
# re-shipped). Rig address from the caller's environment (law 8).
#   ARC_RIG=root@<rig> tools/ar/r420_ship_cellc.sh
# Then the LAUNCH in a SEPARATE ssh call (the ssh-ship-race law; the
# ship and the launch are never one call):
#   ssh rig: nohup setsid bash /root/build/r420_lmc_cellc_p74s.sh \
#     > /root/build/p77_r420_lmc_cellc/leg.log 2>&1 &
#   (poll /root/build/p77_r420_lmc_cellc/leg.log for R420_DONE /
#    R420_GATE_FAIL; the runner runs the offline proof preflight
#    itself -- the REFUSAL line aborts the leg before any engine boot)
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/r420
LEGDIR=/root/build/p77_r420_lmc_cellc
IMG=vllm-arc:v0.30.0-b70-p74s
OVERLAY=tools/ar/r420_overlays/r420_probe_det.py
R416=tools/ar/r416_overlays/r416_probe_det.py
PROOF=tools/ar/r420_probeproof_p74s.py
RUNNER=tools/ar/r420_lmc_cellc_p74s.sh
OVERLAY_MD5=e249f56e1db9ce48e5cafa6ac78c93c6
R416_MD5=eb7a54157215e5c90bc9b72cd5237bbe
PROOF_MD5=c79136a8be650be7059fea1a45be73da
RUNNER_MD5=78ed6fb4a845acd28bd44b1d9fad09f1
SERVE_MD5=c02fa7a2ea0b999eb6c74b3316e53ecc   # the rig-side r386 build pin
SERVE_BAK_MD5=3039353f870d7912c489d1ee00357833  # the rig-side r383 backup

echo "== r420 live cell-C ship (the probe overlay + the r416 control + the offline proof + the derived runner; the p74s image UNTOUCHED)"
# the five shipped/plumbed files TRACKED-COMMITTED-CLEAN: ls-files
# first (git diff --quiet is vacuous for an untracked path -- the
# existence-only gate class), then HEAD (a staged-but-uncommitted tool
# must refuse)
for f in "$OVERLAY" "$R416" "$PROOF" "$RUNNER" tools/ar/r420_ship_cellc.sh; do
  [ -f "$REPO/$f" ] || { echo "R420_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" ls-files --error-unmatch -- "$f" >/dev/null 2>&1 \
    || { echo "R420_SHIP_REFUSED ($f untracked -- commit first)"; exit 1; }
  git -C "$REPO" diff --quiet HEAD -- "$f" \
    || { echo "R420_SHIP_REFUSED ($f differs from HEAD -- commit first)"; exit 1; }
done
# the local md5s == the pinned constants (a HEAD that drifted from the
# pin -- e.g. a regenerated runner without the ship update -- refuses)
check_md5() {  # check_md5 <path> <want> <label>
  local got
  got=$(md5sum "$REPO/$1" | cut -d' ' -f1)
  [ "$got" = "$2" ] \
    || { echo "R420_SHIP_REFUSED ($3 md5 $got != $2)"; exit 1; }
  echo "R420_LOCAL_MD5_OK $3 $got"
}
check_md5 "$OVERLAY" "$OVERLAY_MD5" "the probe overlay"
check_md5 "$R416" "$R416_MD5" "the r416 control"
check_md5 "$PROOF" "$PROOF_MD5" "the offline proof"
check_md5 "$RUNNER" "$RUNNER_MD5" "the derived runner"

# ---- the rig-state gates (each its own ssh call, < /dev/null) ----
# the p74s image present
N=$(ssh "$RIG" "docker images --format '{{.Repository}}:{{.Tag}}' | grep -c '^$IMG\$'" < /dev/null)
[ "$N" = "1" ] \
  || { echo "R420_SHIP_REFUSED (the $N $IMG images on the rig -- expected exactly 1; run the r419 build first)"; exit 1; }
echo "R420_IMAGE_OK $IMG"
# NO arc leg live (never launch a second leg while one is live)
N=$(ssh "$RIG" "docker ps --format '{{.Names}}' | grep -c '^arc-'" < /dev/null || true)
[ "$N" = "0" ] \
  || { echo "R420_SHIP_REFUSED ($N arc container(s) live -- never launch a second leg while one is live)"; exit 1; }
N=$(ssh "$RIG" "pgrep -fc '[r]420_lmc_cellc_p74s.sh'" < /dev/null || true)
[ "${N:-0}" = "0" ] \
  || { echo "R420_SHIP_REFUSED (an r420 runner process is live)"; exit 1; }
echo "R420_NO_LEG_LIVE"
# W14 radiance-test healthy at identity (W14 owns host port 8000: the
# health gate is the /v1/models identity, never /health)
W=$(ssh "$RIG" "docker exec radiance-test curl -s -m 10 http://127.0.0.1:8000/v1/models 2>/dev/null | grep -c qwen3.8-flashnext" < /dev/null || true)
[ "${W:-0}" -ge 1 ] \
  || { echo "R420_SHIP_REFUSED (W14 radiance-test not serving qwen3.8-flashnext -- restore per the CLEAN recipe BEFORE this ship)"; exit 1; }
echo "R420_W14_OK (identity qwen3.8-flashnext)"
# the serve build law, RIG-SIDE (the r388/r391 precedent: the r386 build
# is the rig's persisted file -- verified in place, NEVER re-shipped)
RSV=$(ssh "$RIG" "md5sum /root/build/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1" < /dev/null)
[ "$RSV" = "$SERVE_MD5" ] \
  || { echo "R420_SERVE_REFUSED (the rig's serve_arc_b70.sh md5 '$RSV' != the r386 build $SERVE_MD5 -- restore per the r386 recipe BEFORE this ship; never ship the repo's r372-lineage copy over it)"; exit 1; }
RBAK=$(ssh "$RIG" "md5sum /root/build/serve_arc_b70.sh.r383bak 2>/dev/null | cut -d' ' -f1" < /dev/null)
[ "$RBAK" = "$SERVE_BAK_MD5" ] \
  || { echo "R420_SERVE_BAK_REFUSED (the rig's .r383bak md5 '$RBAK' != $SERVE_BAK_MD5 -- the restore path must stay byte-exact)"; exit 1; }
echo "R420_SERVE_FORM_OK (the rig's serve_arc_b70.sh == the r386 build $SERVE_MD5 + the r383 backup restorable @ $SERVE_BAK_MD5 -- VERIFIED IN PLACE, never re-shipped)"

# ---- the ship (the log dir PRE-MADE -- the launch writes leg.log
# there; then scp, then the md5 verify in SEPARATE ssh calls) ----
ssh "$RIG" "mkdir -p $DST $LEGDIR" < /dev/null
scp -q "$REPO/$OVERLAY" "$RIG:$DST/r420_probe_det.py"
scp -q "$REPO/$R416" "$RIG:$DST/r416_probe_det.py"
scp -q "$REPO/$PROOF" "$RIG:$DST/r420_probeproof_p74s.py"
scp -q "$REPO/$RUNNER" "$RIG:/root/build/r420_lmc_cellc_p74s.sh"
R=$(ssh "$RIG" "md5sum $DST/r420_probe_det.py | cut -d' ' -f1" < /dev/null)
[ "$R" = "$OVERLAY_MD5" ] \
  || { echo "R420_SHIP_MD5_MISMATCH r420_probe_det.py rig=$R local=$OVERLAY_MD5"; exit 1; }
R=$(ssh "$RIG" "md5sum $DST/r416_probe_det.py | cut -d' ' -f1" < /dev/null)
[ "$R" = "$R416_MD5" ] \
  || { echo "R420_SHIP_MD5_MISMATCH r416_probe_det.py rig=$R local=$R416_MD5"; exit 1; }
R=$(ssh "$RIG" "md5sum $DST/r420_probeproof_p74s.py | cut -d' ' -f1" < /dev/null)
[ "$R" = "$PROOF_MD5" ] \
  || { echo "R420_SHIP_MD5_MISMATCH r420_probeproof_p74s.py rig=$R local=$PROOF_MD5"; exit 1; }
R=$(ssh "$RIG" "md5sum /root/build/r420_lmc_cellc_p74s.sh | cut -d' ' -f1" < /dev/null)
[ "$R" = "$RUNNER_MD5" ] \
  || { echo "R420_SHIP_MD5_MISMATCH r420_lmc_cellc_p74s.sh rig=$R local=$RUNNER_MD5"; exit 1; }
echo "R420_SHIP_MD5_OK (4 files: the overlay $OVERLAY_MD5 + the r416 control $R416_MD5 + the proof $PROOF_MD5 + the runner $RUNNER_MD5)"
echo "R420_NEXT: the LAUNCH in a SEPARATE ssh call (the ssh-ship-race law):"
echo "  ssh rig: nohup setsid bash /root/build/r420_lmc_cellc_p74s.sh \\"
echo "    > $LEGDIR/leg.log 2>&1 &"
echo "  (the runner runs the offline CPU proof preflight itself: a REFUSAL line aborts before any engine boot; poll $LEGDIR/leg.log for the R420 verdict; the EXIT-trap W14 CLEAN restore fires at close-out)"
echo "R420_SHIP_DONE"
