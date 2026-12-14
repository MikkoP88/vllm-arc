#!/bin/bash
#!/bin/bash
# r426_ship_oracle.sh -- ship the r426 ORACLE-STABILITY leg tool set to
# the rig. NO image, NO engine bytes: the p74t image is BUILT and in
# place (r422, PR #409); this ship moves only the leg's own instruments:
#   - the r424 rt probe overlay (tools/ar/r424_overlays/
#     r424_rt_probe_det.py: DERIVED from the r420 vehicle -- the
#     committed r418 detector bytes + the appended SEAT-FIXED +
#     REGISTERED-READBACK capture block BYTE-IDENTICAL + ONE inserted
#     call at the fm print seat + the APPENDED content round-trip
#     registry; a PURE insertion, zero minus lines in its derivation
#     diff) -- container-layer bind, the image bytes never touched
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
#   - the derived runner (r426_oracle_stab_p74t.sh, the r425 derivation:
#     the r425 cell-C leg VERBATIM [the churn cell + the r421 slot-plan
#     gates + the FM census + the round-trip census and its three gates
#     under the fix-round reader laws] + THE WARM TRIGGER [the lagged
#     spans flush before a measured window] + THE CHUNK-PLAN GATE [the
#     adapter chunk-accounting answer: N Stored = the CHUNK SIZE] +
#     THE ROBUST-ANSWER BATTERY [the answer term a MAJORITY over
#     coherent completions, 10 native vs 11 loaded records] + CELL F the
#     qwen4 LMC-off native control -- the r425 cells D + E retired, both
#     GREEN in the r425 bank; ONE verdict)
# DERIVED, NEVER HAND-EDITED: this file too is the output of
# tools/ar/r426_make_runner.py (over the tracked r425 ship tool, md5
# 0ba04dca9813e57efd374672b010d419) -- the runner md5 pin below is computed from the
# EMITTED runner bytes, never typed; the derivation diff ships at
# tools/ar/r426_overlays/DERIVATION-r426_ship_oracle.sh.diff
# The ship REFUSES unless: the six files are TRACKED-COMMITTED-CLEAN
# (a staged-but-uncommitted tool never ships), the local md5s equal the
# pinned constants, the p74t image is present, NO arc leg is live, W14
# radiance-test is healthy at identity qwen3.8-flashnext, and the rig's
# serve build is byte-verified in place (the r386 build, NEVER
# re-shipped). Rig address from the caller's environment (law 8).
#   ARC_RIG=<user>@<rig-host> tools/ar/r426_ship_oracle.sh
# Then the LAUNCH in a SEPARATE ssh call (the ssh-ship-race law; the
# ship and the launch are never one call) -- ONE command, stdin from
# /dev/null, the & binds to nohup setsid alone (never over a whole
# &&-list):
#   ssh <user>@<rig-host> 'nohup setsid bash /root/build/r426_oracle_stab_p74t.sh > /root/build/p77_r426_oracle_stab/leg.log 2>&1 < /dev/null &' < /dev/null
#   (the log dir is pre-made by this ship [the launch-window law]; poll
#   /root/build/p77_r426_oracle_stab/leg.log for R426_ORACLE_VERDICT; the
#   EXIT-trap W14 CLEAN restore fires at the runner's close-out)
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/r424
LEGDIR=/root/build/p77_r426_oracle_stab
IMG=vllm-arc:v0.30.0-b70-p74t
OVERLAY=tools/ar/r424_overlays/r424_rt_probe_det.py
R416=tools/ar/r416_overlays/r416_probe_det.py
PROOF=tools/ar/r420_probeproof_p74s.py
RUNNER=tools/ar/r426_oracle_stab_p74t.sh
OVERLAY_MD5=7efb846eb1563d9e356d0db29e038f2d
R416_MD5=eb7a54157215e5c90bc9b72cd5237bbe
PROOF_MD5=c79136a8be650be7059fea1a45be73da
RTPROOF=tools/ar/r424_rtproof.py
RTPROOF_MD5=069a8539e39e6b353e17b43b3386c3db
RUNNER_MD5=431d86ccee221a4896b493d09ca16e3a
SERVE_MD5=c02fa7a2ea0b999eb6c74b3316e53ecc   # the rig-side r386 build pin
SERVE_BAK_MD5=3039353f870d7912c489d1ee00357833  # the rig-side r383 backup

echo "== r426 oracle-stability ship (the r424 vehicle VERBATIM [the r420 probe + the r424 round-trip registry + the r416 control + the two offline proofs] + the r425 cell-C leg carried + THE WARM TRIGGER + THE CHUNK-PLAN GATE + THE ROBUST-ANSWER BATTERY + CELL F the qwen4 LMC-off native control -- the r425 cells D + E retired, both GREEN in the r425 bank)"
# the six shipped/plumbed files TRACKED-COMMITTED-CLEAN: ls-files
# first (git diff --quiet is vacuous for an untracked path -- the
# existence-only gate class), then HEAD (a staged-but-uncommitted tool
# must refuse)
for f in "$OVERLAY" "$R416" "$PROOF" "$RTPROOF" "$RUNNER" tools/ar/r426_ship_oracle.sh; do
  [ -f "$REPO/$f" ] || { echo "R426_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" ls-files --error-unmatch -- "$f" >/dev/null 2>&1 \
    || { echo "R426_SHIP_REFUSED ($f untracked -- commit first)"; exit 1; }
  git -C "$REPO" diff --quiet HEAD -- "$f" \
    || { echo "R426_SHIP_REFUSED ($f differs from HEAD -- commit first)"; exit 1; }
done
# the local md5s == the pinned constants (a HEAD that drifted from the
# pin -- e.g. a regenerated runner without the ship update -- refuses)
check_md5() {  # check_md5 <path> <want> <label>
  local got
  got=$(md5sum "$REPO/$1" | cut -d' ' -f1)
  [ "$got" = "$2" ] \
    || { echo "R426_SHIP_REFUSED ($3 md5 $got != $2)"; exit 1; }
  echo "R426_LOCAL_MD5_OK $3 $got"
}
check_md5 "$OVERLAY" "$OVERLAY_MD5" "the rt probe overlay"
check_md5 "$R416" "$R416_MD5" "the r416 control"
check_md5 "$PROOF" "$PROOF_MD5" "the offline proof"
check_md5 "$RTPROOF" "$RTPROOF_MD5" "the rt proof"
check_md5 "$RUNNER" "$RUNNER_MD5" "the derived runner"

# ---- the rig-state gates (each its own ssh call, < /dev/null) ----
# the p74t image present
N=$(ssh "$RIG" "docker images --format '{{.Repository}}:{{.Tag}}' | grep -c '^$IMG\$'" < /dev/null)
[ "$N" = "1" ] \
  || { echo "R426_SHIP_REFUSED (the $N $IMG images on the rig -- expected exactly 1; run the r422 build first)"; exit 1; }
echo "R426_IMAGE_OK $IMG"
# NO arc leg live (never launch a second leg while one is live)
N=$(ssh "$RIG" "docker ps --format '{{.Names}}' | grep -c '^arc-'" < /dev/null || true)
[ "$N" = "0" ] \
  || { echo "R426_SHIP_REFUSED ($N arc container(s) live -- never launch a second leg while one is live)"; exit 1; }
N=$(ssh "$RIG" "pgrep -fc '[r]426_oracle_stab_p74t.sh'" < /dev/null || true)
[ "${N:-0}" = "0" ] \
  || { echo "R426_SHIP_REFUSED (an r426 runner process is live)"; exit 1; }
echo "R426_NO_LEG_LIVE"
# W14 radiance-test healthy at identity (W14 owns host port 8000: the
# health gate is the /v1/models identity, never /health)
W=$(ssh "$RIG" "docker exec radiance-test curl -s -m 10 http://127.0.0.1:8000/v1/models 2>/dev/null | grep -c qwen3.8-flashnext" < /dev/null || true)
[ "${W:-0}" -ge 1 ] \
  || { echo "R426_SHIP_REFUSED (W14 radiance-test not serving qwen3.8-flashnext -- restore per the CLEAN recipe BEFORE this ship)"; exit 1; }
echo "R426_W14_OK (identity qwen3.8-flashnext)"
# the serve build law, RIG-SIDE (the r388/r391 precedent: the r386 build
# is the rig's persisted file -- verified in place, NEVER re-shipped)
RSV=$(ssh "$RIG" "md5sum /root/build/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1" < /dev/null)
[ "$RSV" = "$SERVE_MD5" ] \
  || { echo "R426_SERVE_REFUSED (the rig's serve_arc_b70.sh md5 '$RSV' != the r386 build $SERVE_MD5 -- restore per the r386 recipe BEFORE this ship; never ship the repo's r372-lineage copy over it)"; exit 1; }
RBAK=$(ssh "$RIG" "md5sum /root/build/serve_arc_b70.sh.r383bak 2>/dev/null | cut -d' ' -f1" < /dev/null)
[ "$RBAK" = "$SERVE_BAK_MD5" ] \
  || { echo "R426_SERVE_BAK_REFUSED (the rig's .r383bak md5 '$RBAK' != $SERVE_BAK_MD5 -- the restore path must stay byte-exact)"; exit 1; }
echo "R426_SERVE_FORM_OK (the rig's serve_arc_b70.sh == the r386 build $SERVE_MD5 + the r383 backup restorable @ $SERVE_BAK_MD5 -- VERIFIED IN PLACE, never re-shipped)"

# ---- the ship (the log dir PRE-MADE -- the launch writes leg.log
# there; then scp, then the md5 verify in SEPARATE ssh calls) ----
ssh "$RIG" "mkdir -p $DST $LEGDIR" < /dev/null
scp -q "$REPO/$OVERLAY" "$RIG:$DST/r424_rt_probe_det.py"
scp -q "$REPO/$R416" "$RIG:$DST/r416_probe_det.py"
scp -q "$REPO/$PROOF" "$RIG:$DST/r420_probeproof_p74s.py"
scp -q "$REPO/$RTPROOF" "$RIG:$DST/r424_rtproof.py"
scp -q "$REPO/$RUNNER" "$RIG:/root/build/r426_oracle_stab_p74t.sh"
R=$(ssh "$RIG" "md5sum $DST/r424_rt_probe_det.py | cut -d' ' -f1" < /dev/null)
[ "$R" = "$OVERLAY_MD5" ] \
  || { echo "R426_SHIP_MD5_MISMATCH r424_rt_probe_det.py rig=$R local=$OVERLAY_MD5"; exit 1; }
R=$(ssh "$RIG" "md5sum $DST/r416_probe_det.py | cut -d' ' -f1" < /dev/null)
[ "$R" = "$R416_MD5" ] \
  || { echo "R426_SHIP_MD5_MISMATCH r416_probe_det.py rig=$R local=$R416_MD5"; exit 1; }
R=$(ssh "$RIG" "md5sum $DST/r420_probeproof_p74s.py | cut -d' ' -f1" < /dev/null)
[ "$R" = "$PROOF_MD5" ] \
  || { echo "R426_SHIP_MD5_MISMATCH r420_probeproof_p74s.py rig=$R local=$PROOF_MD5"; exit 1; }
R=$(ssh "$RIG" "md5sum $DST/r424_rtproof.py | cut -d' ' -f1" < /dev/null)
[ "$R" = "$RTPROOF_MD5" ] \
  || { echo "R426_SHIP_MD5_MISMATCH r424_rtproof.py rig=$R local=$RTPROOF_MD5"; exit 1; }
R=$(ssh "$RIG" "md5sum /root/build/r426_oracle_stab_p74t.sh | cut -d' ' -f1" < /dev/null)
[ "$R" = "$RUNNER_MD5" ] \
  || { echo "R426_SHIP_MD5_MISMATCH r426_oracle_stab_p74t.sh rig=$R local=$RUNNER_MD5"; exit 1; }
echo "R426_SHIP_MD5_OK (5 files: the overlay $OVERLAY_MD5 + the r416 control $R416_MD5 + the r420 proof $PROOF_MD5 + the rt proof $RTPROOF_MD5 + the runner $RUNNER_MD5)"
echo "R426_NEXT: the LAUNCH in a SEPARATE ssh call (the ssh-ship-race law) -- ONE command, stdin from /dev/null, the & binds to nohup setsid alone (never over a whole &&-list):"
echo "  ssh <user>@<rig-host> 'nohup setsid bash /root/build/r426_oracle_stab_p74t.sh > $LEGDIR/leg.log 2>&1 < /dev/null &' < /dev/null"
echo "  (the log dir is pre-made above [the launch-window law]; the runner runs BOTH offline CPU proof preflights itself [the r420 vehicle proof + the rt registry proof]: a REFUSAL line aborts before any engine boot; poll $LEGDIR/leg.log for R426_ORACLE_VERDICT; the EXIT-trap W14 CLEAN restore fires at close-out)"
echo "R426_SHIP_DONE"

