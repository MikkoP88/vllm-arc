#!/bin/bash
# r277_ship.sh -- ship the r277 prefill-oracle leg to the rig AFTER the
# r276 leg completes (the runner's own order gate refuses to launch
# before R276_DONE once that log exists; shipping early is inert).
#
# Ships the five leg files -- p276_overlay_build.py (the p277 builder
# imports its r276 edit set -- byte-exact by construction),
# p277_overlay_build.py, p277_join.py, p274_mkg_disc.py (byte-exact
# reuse of the r274 cells), r277_trace.sh -- to /root/build/r277/ with
# every remote md5 verified in a SEPARATE ssh call (the ssh-ship-race
# law).  Refuses dirty local bytes (ships exactly the committed
# files).  Refuses until the r276 launch log carries R276_DONE AND the
# leg's W14_RESTORE rc=0 (the leg is not "done" until the incumbent
# is back).  Pre-mkdirs the launch-log dir (the rig-window pre-mkdir
# law).
#
# Launch (AFTER the r276 leg completes):
#   ARC_RIG=root@<rig> tools/ar/r277_ship.sh
#   ssh rig: nohup setsid bash /root/build/r277/r277_trace.sh \
#     > /root/build/p647/r277_prefill/logs/launch.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/r277
LOG=/root/build/p647/r276_decxchk/logs/launch.log
LDIR=/root/build/p647/r277_prefill/logs
FILES=(tools/ar/p276/p276_overlay_build.py tools/ar/p277/p277_overlay_build.py tools/ar/p277/p277_join.py tools/ar/p273/p274_mkg_disc.py tools/ar/r277_trace.sh)

echo "== r277 ship"
for f in "${FILES[@]}"; do
  [ -f "$REPO/$f" ] || { echo "R277_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R277_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done

echo "== refusing until the r276 leg is fully closed out"
if ssh "$RIG" "test -f $LOG" < /dev/null; then
  STATE=$(ssh "$RIG" "grep -E '^R276_DONE' $LOG 2>/dev/null | cut -c1-80 || true" < /dev/null)
  [ -n "$STATE" ] || { echo "R277_SHIP_REFUSED (r276 leg still live -- no R276_DONE)"; exit 2; }
  W14=$(ssh "$RIG" "grep -E '^W14_RESTORE rc=' $LOG 2>/dev/null | tail -1 || true" < /dev/null)
  echo "$W14" | grep -q "rc=0" || { echo "R277_SHIP_REFUSED (no W14_RESTORE rc=0 -- r276 close-out incomplete)"; exit 2; }
else
  echo "R277_SHIP_REFUSED (no r276 launch log at $LOG yet)"; exit 2
fi

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST $LDIR" < /dev/null
for f in "${FILES[@]}"; do
  scp -q "$REPO/$f" "$RIG:$DST/$(basename "$f")"
done
for f in "${FILES[@]}"; do
  L=$(md5sum "$REPO/$f" | cut -d' ' -f1)
  R=$(ssh "$RIG" "md5sum $DST/$(basename "$f") | cut -d' ' -f1" < /dev/null)
  [ "$L" = "$R" ] || { echo "R277_SHIP_MD5_MISMATCH $f rig=$R local=$L"; exit 1; }
  echo "R277_SHIP_MD5_OK $(basename "$f") $L"
done

echo "R277_SHIPPED $DST (launch-log dir pre-made: $LDIR)"
echo "R277_NEXT: launch in a SEPARATE ssh call:"
echo "  ssh rig: nohup setsid bash $DST/r277_trace.sh > $LDIR/launch.log 2>&1 &"
