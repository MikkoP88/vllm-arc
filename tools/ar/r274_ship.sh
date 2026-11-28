#!/bin/bash
# r274_ship.sh -- ship the r274 mkg trace leg to the rig AFTER the r271
# cert30 battery completes (and after the r272 serve-script ship and
# the r273 voracle run -- the r274 leg needs its OWN GPU window; never
# two GPU legs at once).
#
# Ships the three leg files -- p274_mkg_disc.py, p274_overlay_build.py,
# r274_trace.sh -- to /root/build/r274/ with every remote md5 verified
# in a SEPARATE ssh call (the ssh-ship-race law: ship and verify in
# one call each, never a combined cat-chain).  Refuses dirty local
# bytes (ships exactly the committed files).  Refuses until the launch
# log carries R271_DONE AND the gate's W14_RESTORE rc=0 (the battery
# is not "done" until the incumbent is back).  Pre-mkdirs the launch
# log dir (the nohup redirect opens launch.log BEFORE the script's
# own mkdir runs -- the rig-window pre-mkdir law).
#
# The r274_trace.sh's own gates re-check R271_DONE + zero arc
# containers at launch time, so a shipped-but-early copy is inert.
# Launch (AFTER r273_voracle_run.sh completes):
#   ARC_RIG=root@<rig> tools/ar/r274_ship.sh
#   ssh rig: nohup setsid bash /root/build/r274/r274_trace.sh \
#     > /root/build/p647/r274_trace/logs/launch.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/r274
LOG=/root/build/p647/cert30_r271/logs/launch.log
LDIR=/root/build/p647/r274_trace/logs
FILES=(tools/ar/p273/p274_mkg_disc.py tools/ar/p273/p274_overlay_build.py tools/ar/r274_trace.sh)

echo "== r274 ship"
for f in "${FILES[@]}"; do
  [ -f "$REPO/$f" ] || { echo "R274_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R274_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done

echo "== refusing until the battery is fully closed out"
STATE=$(ssh "$RIG" "grep -E '^R271_DONE' $LOG 2>/dev/null | cut -c1-80 || true" < /dev/null)
[ -n "$STATE" ] || { echo "R274_SHIP_REFUSED (no R271_DONE in the launch log yet)"; exit 2; }
W14=$(ssh "$RIG" "grep -E '^W14_RESTORE rc=' $LOG 2>/dev/null | tail -1 || true" < /dev/null)
echo "$W14" | grep -q "rc=0" || { echo "R274_SHIP_REFUSED (no W14_RESTORE rc=0 -- battery close-out incomplete)"; exit 2; }

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST $LDIR" < /dev/null
for f in "${FILES[@]}"; do
  scp -q "$REPO/$f" "$RIG:$DST/$(basename "$f")"
done
for f in "${FILES[@]}"; do
  L=$(md5sum "$REPO/$f" | cut -d' ' -f1)
  R=$(ssh "$RIG" "md5sum $DST/$(basename "$f") | cut -d' ' -f1" < /dev/null)
  [ "$L" = "$R" ] || { echo "R274_SHIP_MD5_MISMATCH $f rig=$R local=$L"; exit 1; }
  echo "R274_SHIP_MD5_OK $(basename "$f") $L"
done

echo "R274_SHIPPED $DST (launch-log dir pre-made: $LDIR)"
echo "R274_NEXT: run r273_voracle_run.sh FIRST if not yet done, then launch:"
echo "  ssh rig: nohup setsid bash $DST/r274_trace.sh > $LDIR/launch.log 2>&1 &"
