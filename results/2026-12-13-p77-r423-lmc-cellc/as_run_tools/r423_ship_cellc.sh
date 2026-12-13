#!/bin/bash
# r423_ship_cellc.sh -- ship the r423 LIVE cell-C re-leg tool set to
# the rig. NO image, NO engine bytes: the p74t image is BUILT and in
# place (r422, PR #409); this ship moves only the leg's own instruments:
#   - the r420 probe overlay (r420_probe_det.py: BYTE-IDENTICAL to the
#     r420 leg's vehicle -- the committed r418 detector bytes + the
#     appended SEAT-FIXED + REGISTERED-READBACK capture block) --
#     container-layer bind, the image bytes never touched
#   - the r416 control overlay (the committed r416 bytes: the N2 twin --
#     the stride-blind readback stays INERT beside the wrap)
#   - the offline CPU proof (r420_probeproof_p74s.py: the r418 recipe,
#     42 checks; docker run --rm --network none, NO engine boot, NO GPU
#     -- IMAGE-AGNOSTIC for p74t: its installed-byte gate pins ONLY the
#     detector + transfer shadow pair, byte-identical on p74t; it prints
#     ITS OWN R420_PROBEPROOF_OK marker, which the runner greps by that
#     name; the runner's own preflight runs it BEFORE any live step; a
#     FAIL = REFUSAL, no live leg on a broken vehicle)
#   - the derived runner (r423_lmc_cellc_p74t.sh, the r409b derivation
#     from the banked r420 as-run: the churn cell VERBATIM + the r421
#     slot-plan gates [R421HOOK / R421WALK / R421QUIET + the zero
#     null-block label terms] + the FM overlay under the CORRECTED
#     census law + the score-level identity contract + the MTP
#     acceptance discriminator + the r423_hypotheses ledger)
# DERIVED, NEVER HAND-EDITED: this file too is the output of
# tools/ar/r423_make_runner.py (over the tracked r420 ship tool, md5
# 87dfe04227c612e9726f4f088bf8e4c2) -- the runner md5 pin below is
# computed from the EMITTED runner bytes, never typed; the derivation
# diff ships at tools/ar/r423_overlays/DERIVATION-r423_ship_cellc.sh.diff
# The ship REFUSES unless: the five files are TRACKED-COMMITTED-CLEAN
# (a staged-but-uncommitted tool never ships), the local md5s equal the
# pinned constants, the p74t image is present, NO arc leg is live, W14
# radiance-test is healthy at identity qwen3.8-flashnext, and the rig's
# serve build is byte-verified in place (the r386 build, NEVER
# re-shipped). Rig address from the caller's environment (law 8).
#   ARC_RIG=<user>@<rig-host> tools/ar/r423_ship_cellc.sh
# Then the LAUNCH in a SEPARATE ssh call (the ssh-ship-race law; the
# ship and the launch are never one call) -- ONE command, stdin from
# /dev/null, the & binds to nohup setsid alone (never over a whole
# &&-list):
#   ssh <user>@<rig-host> 'nohup setsid bash /root/build/r423_lmc_cellc_p74t.sh > /root/build/p77_r423_lmc_cellc/leg.log 2>&1 < /dev/null &' < /dev/null
#   (the log dir is pre-made by this ship [the launch-window law]; poll
#   /root/build/p77_r423_lmc_cellc/leg.log for R423_LMC_VERDICT; the
#   EXIT-trap W14 CLEAN restore fires at the runner's close-out)
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/r423
LEGDIR=/root/build/p77_r423_lmc_cellc
IMG=vllm-arc:v0.30.0-b70-p74t
OVERLAY=tools/ar/r420_overlays/r420_probe_det.py
R416=tools/ar/r416_overlays/r416_probe_det.py
PROOF=tools/ar/r420_probeproof_p74s.py
RUNNER=tools/ar/r423_lmc_cellc_p74t.sh
OVERLAY_MD5=e249f56e1db9ce48e5cafa6ac78c93c6
R416_MD5=eb7a54157215e5c90bc9b72cd5237bbe
PROOF_MD5=c79136a8be650be7059fea1a45be73da
RUNNER_MD5=5613384de7cdbcaa99f8ff55b9a045b2
SERVE_MD5=c02fa7a2ea0b999eb6c74b3316e53ecc   # the rig-side r386 build pin
SERVE_BAK_MD5=3039353f870d7912c489d1ee00357833  # the rig-side r383 backup

echo "== r423 live cell-C ship (the r420 vehicle BYTE-IDENTICAL: the probe overlay + the r416 control + the offline proof + the derived runner carrying the r421 gates; the p74t image UNTOUCHED)"
# the five shipped/plumbed files TRACKED-COMMITTED-CLEAN: ls-files
# first (git diff --quiet is vacuous for an untracked path -- the
# existence-only gate class), then HEAD (a staged-but-uncommitted tool
# must refuse)
for f in "$OVERLAY" "$R416" "$PROOF" "$RUNNER" tools/ar/r423_ship_cellc.sh; do
  [ -f "$REPO/$f" ] || { echo "R423_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" ls-files --error-unmatch -- "$f" >/dev/null 2>&1 \
    || { echo "R423_SHIP_REFUSED ($f untracked -- commit first)"; exit 1; }
  git -C "$REPO" diff --quiet HEAD -- "$f" \
    || { echo "R423_SHIP_REFUSED ($f differs from HEAD -- commit first)"; exit 1; }
done
# the local md5s == the pinned constants (a HEAD that drifted from the
# pin -- e.g. a regenerated runner without the ship update -- refuses)
check_md5() {  # check_md5 <path> <want> <label>
  local got
  got=$(md5sum "$REPO/$1" | cut -d' ' -f1)
  [ "$got" = "$2" ] \
    || { echo "R423_SHIP_REFUSED ($3 md5 $got != $2)"; exit 1; }
  echo "R423_LOCAL_MD5_OK $3 $got"
}
check_md5 "$OVERLAY" "$OVERLAY_MD5" "the probe overlay"
check_md5 "$R416" "$R416_MD5" "the r416 control"
check_md5 "$PROOF" "$PROOF_MD5" "the offline proof"
check_md5 "$RUNNER" "$RUNNER_MD5" "the derived runner"

# ---- the rig-state gates (each its own ssh call, < /dev/null) ----
# the p74t image present
N=$(ssh "$RIG" "docker images --format '{{.Repository}}:{{.Tag}}' | grep -c '^$IMG\$'" < /dev/null)
[ "$N" = "1" ] \
  || { echo "R423_SHIP_REFUSED (the $N $IMG images on the rig -- expected exactly 1; run the r422 build first)"; exit 1; }
echo "R423_IMAGE_OK $IMG"
# NO arc leg live (never launch a second leg while one is live)
N=$(ssh "$RIG" "docker ps --format '{{.Names}}' | grep -c '^arc-'" < /dev/null || true)
[ "$N" = "0" ] \
  || { echo "R423_SHIP_REFUSED ($N arc container(s) live -- never launch a second leg while one is live)"; exit 1; }
N=$(ssh "$RIG" "pgrep -fc '[r]423_lmc_cellc_p74t.sh'" < /dev/null || true)
[ "${N:-0}" = "0" ] \
  || { echo "R423_SHIP_REFUSED (an r423 runner process is live)"; exit 1; }
echo "R423_NO_LEG_LIVE"
# W14 radiance-test healthy at identity (W14 owns host port 8000: the
# health gate is the /v1/models identity, never /health)
W=$(ssh "$RIG" "docker exec radiance-test curl -s -m 10 http://127.0.0.1:8000/v1/models 2>/dev/null | grep -c qwen3.8-flashnext" < /dev/null || true)
[ "${W:-0}" -ge 1 ] \
  || { echo "R423_SHIP_REFUSED (W14 radiance-test not serving qwen3.8-flashnext -- restore per the CLEAN recipe BEFORE this ship)"; exit 1; }
echo "R423_W14_OK (identity qwen3.8-flashnext)"
# the serve build law, RIG-SIDE (the r388/r391 precedent: the r386 build
# is the rig's persisted file -- verified in place, NEVER re-shipped)
RSV=$(ssh "$RIG" "md5sum /root/build/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1" < /dev/null)
[ "$RSV" = "$SERVE_MD5" ] \
  || { echo "R423_SERVE_REFUSED (the rig's serve_arc_b70.sh md5 '$RSV' != the r386 build $SERVE_MD5 -- restore per the r386 recipe BEFORE this ship; never ship the repo's r372-lineage copy over it)"; exit 1; }
RBAK=$(ssh "$RIG" "md5sum /root/build/serve_arc_b70.sh.r383bak 2>/dev/null | cut -d' ' -f1" < /dev/null)
[ "$RBAK" = "$SERVE_BAK_MD5" ] \
  || { echo "R423_SERVE_BAK_REFUSED (the rig's .r383bak md5 '$RBAK' != $SERVE_BAK_MD5 -- the restore path must stay byte-exact)"; exit 1; }
echo "R423_SERVE_FORM_OK (the rig's serve_arc_b70.sh == the r386 build $SERVE_MD5 + the r383 backup restorable @ $SERVE_BAK_MD5 -- VERIFIED IN PLACE, never re-shipped)"

# ---- the ship (the log dir PRE-MADE -- the launch writes leg.log
# there; then scp, then the md5 verify in SEPARATE ssh calls) ----
ssh "$RIG" "mkdir -p $DST $LEGDIR" < /dev/null
scp -q "$REPO/$OVERLAY" "$RIG:$DST/r420_probe_det.py"
scp -q "$REPO/$R416" "$RIG:$DST/r416_probe_det.py"
scp -q "$REPO/$PROOF" "$RIG:$DST/r420_probeproof_p74s.py"
scp -q "$REPO/$RUNNER" "$RIG:/root/build/r423_lmc_cellc_p74t.sh"
R=$(ssh "$RIG" "md5sum $DST/r420_probe_det.py | cut -d' ' -f1" < /dev/null)
[ "$R" = "$OVERLAY_MD5" ] \
  || { echo "R423_SHIP_MD5_MISMATCH r420_probe_det.py rig=$R local=$OVERLAY_MD5"; exit 1; }
R=$(ssh "$RIG" "md5sum $DST/r416_probe_det.py | cut -d' ' -f1" < /dev/null)
[ "$R" = "$R416_MD5" ] \
  || { echo "R423_SHIP_MD5_MISMATCH r416_probe_det.py rig=$R local=$R416_MD5"; exit 1; }
R=$(ssh "$RIG" "md5sum $DST/r420_probeproof_p74s.py | cut -d' ' -f1" < /dev/null)
[ "$R" = "$PROOF_MD5" ] \
  || { echo "R423_SHIP_MD5_MISMATCH r420_probeproof_p74s.py rig=$R local=$PROOF_MD5"; exit 1; }
R=$(ssh "$RIG" "md5sum /root/build/r423_lmc_cellc_p74t.sh | cut -d' ' -f1" < /dev/null)
[ "$R" = "$RUNNER_MD5" ] \
  || { echo "R423_SHIP_MD5_MISMATCH r423_lmc_cellc_p74t.sh rig=$R local=$RUNNER_MD5"; exit 1; }
echo "R423_SHIP_MD5_OK (4 files: the overlay $OVERLAY_MD5 + the r416 control $R416_MD5 + the proof $PROOF_MD5 + the runner $RUNNER_MD5)"
echo "R423_NEXT: the LAUNCH in a SEPARATE ssh call (the ssh-ship-race law) -- ONE command, stdin from /dev/null, the & binds to nohup setsid alone (never over a whole &&-list):"
echo "  ssh <user>@<rig-host> 'nohup setsid bash /root/build/r423_lmc_cellc_p74t.sh > $LEGDIR/leg.log 2>&1 < /dev/null &' < /dev/null"
echo "  (the log dir is pre-made above [the launch-window law]; the runner runs the offline CPU proof preflight itself: a REFUSAL line aborts before any engine boot; poll $LEGDIR/leg.log for R423_LMC_VERDICT; the EXIT-trap W14 CLEAN restore fires at close-out)"
echo "R423_SHIP_DONE"

