#!/bin/bash
# r276_ship.sh -- ship the r276 decode-oracle leg to the rig AFTER the
# r275 capture completes (the runner's own order gate refuses to
# launch before R275_DONE once that log exists; shipping early is
# inert).
#
# Ships the four leg files -- p276_overlay_build.py, p276_join.py,
# p274_mkg_disc.py (byte-exact reuse of the r274 cells), r276_trace.sh
# -- to /root/build/r276/ with every remote md5 verified in a SEPARATE
# ssh call (the ssh-ship-race law).  Refuses dirty local bytes (ships
# exactly the committed files).  Refuses until the r275 launch log
# carries R275_DONE AND the leg's W14_RESTORE rc=0 (the capture is
# not "done" until the incumbent is back).  Pre-mkdirs the launch-log
# dir (the rig-window pre-mkdir law).
#
# Launch (AFTER the r275 capture completes):
#   ARC_RIG=root@<rig> tools/ar/r276_ship.sh
#   ssh rig: nohup setsid bash /root/build/r276/r276_trace.sh \
#     > /root/build/p647/r276_decxchk/logs/launch.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/r276
LOG=/root/build/p647/r275_e2m1v/logs/launch.log
LDIR=/root/build/p647/r276_decxchk/logs
FILES=(tools/ar/p276/p276_overlay_build.py tools/ar/p276/p276_join.py tools/ar/p273/p274_mkg_disc.py tools/ar/r276_trace.sh)

echo "== r276 ship"
for f in "${FILES[@]}"; do
  [ -f "$REPO/$f" ] || { echo "R276_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R276_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done

echo "== refusing until the r275 capture is fully closed out"
if ssh "$RIG" "test -f $LOG" < /dev/null; then
  STATE=$(ssh "$RIG" "grep -E '^R275_DONE' $LOG 2>/dev/null | cut -c1-80 || true" < /dev/null)
  [ -n "$STATE" ] || { echo "R276_SHIP_REFUSED (r275 capture still live -- no R275_DONE)"; exit 2; }
  W14=$(ssh "$RIG" "grep -E '^W14_RESTORE rc=' $LOG 2>/dev/null | tail -1 || true" < /dev/null)
  echo "$W14" | grep -q "rc=0" || { echo "R276_SHIP_REFUSED (no W14_RESTORE rc=0 -- r275 close-out incomplete)"; exit 2; }
else
  echo "R276_SHIP_REFUSED (no r275 launch log at $LOG yet)"; exit 2
fi

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST $LDIR" < /dev/null
for f in "${FILES[@]}"; do
  scp -q "$REPO/$f" "$RIG:$DST/$(basename "$f")"
done
for f in "${FILES[@]}"; do
  L=$(md5sum "$REPO/$f" | cut -d' ' -f1)
  R=$(ssh "$RIG" "md5sum $DST/$(basename "$f") | cut -d' ' -f1" < /dev/null)
  [ "$L" = "$R" ] || { echo "R276_SHIP_MD5_MISMATCH $f rig=$R local=$L"; exit 1; }
  echo "R276_SHIP_MD5_OK $(basename "$f") $L"
done

echo "R276_SHIPPED $DST (launch-log dir pre-made: $LDIR)"
echo "R276_NEXT: launch in a SEPARATE ssh call:"
echo "  ssh rig: nohup setsid bash $DST/r276_trace.sh > $LDIR/launch.log 2>&1 &"
