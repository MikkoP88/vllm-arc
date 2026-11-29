#!/usr/bin/env bash
# r278_ship.sh -- ship the r278 windowed-Triton fix leg to the rig
# AFTER the r277 leg completes (the runner's own order gate refuses to
# launch before R277_DONE once that log exists; shipping early is
# inert).
#
# Ships the five leg files -- p278_fix_build.py (the fix builder:
# anchored, count-asserted, compile-checked), p278_canary.py (the
# offline floor-oracle: the fp64 window-masked reference on all three
# kernels + the WINDOW=0 regression guard + the stride-0 expand law),
# p278_smoke.py (the in-image harness smoke: the canary's own byte
# chain on the real device, pre-canary, no kernel launches -- a smoke
# FAIL = harness bug, a canary FAIL = kernel bug), p274_mkg_disc.py
# (byte-exact reuse of the r274 cells -- the fix gate), r278_trace.sh
# -- to /root/build/r278/ with every remote md5
# verified in a SEPARATE ssh call (the ssh-ship-race law).  Refuses
# dirty local bytes (ships exactly the committed files).  Refuses
# until the r277 launch log carries R277_DONE AND the leg's
# W14_RESTORE rc=0 (the leg is not "done" until the incumbent is
# back).  Pre-mkdirs the launch-log dir (the rig-window pre-mkdir
# law).
#
# Launch (AFTER the r277 leg completes):
#   ARC_RIG=root@<rig> tools/ar/r278_ship.sh
#   ssh rig: nohup setsid bash /root/build/r278/r278_trace.sh \
#     > /root/build/p647/r278_fix/logs/launch.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/r278
LOG=/root/build/p647/r277_prefill/logs/launch.log
LDIR=/root/build/p647/r278_fix/logs
FILES=(tools/ar/p278/p278_fix_build.py tools/ar/p278/p278_canary.py tools/ar/p278/p278_smoke.py tools/ar/p273/p274_mkg_disc.py tools/ar/r278_trace.sh)

echo "== r278 ship"
for f in "${FILES[@]}"; do
  [ -f "$REPO/$f" ] || { echo "R278_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R278_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done

echo "== refusing until the r277 leg is fully closed out"
if ssh "$RIG" "test -f $LOG" < /dev/null; then
  STATE=$(ssh "$RIG" "grep -E '^R277_DONE' $LOG 2>/dev/null | cut -c1-80 || true" < /dev/null)
  [ -n "$STATE" ] || { echo "R278_SHIP_REFUSED (r277 leg still live -- no R277_DONE)"; exit 2; }
  W14=$(ssh "$RIG" "grep -E '^W14_RESTORE rc=' $LOG 2>/dev/null | tail -1 || true" < /dev/null)
  echo "$W14" | grep -q "rc=0" || { echo "R278_SHIP_REFUSED (no W14_RESTORE rc=0 -- r277 close-out incomplete)"; exit 2; }
else
  echo "R278_SHIP_REFUSED (no r277 launch log at $LOG yet)"; exit 2
fi

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST $LDIR" < /dev/null
for f in "${FILES[@]}"; do
  scp -q "$REPO/$f" "$RIG:$DST/$(basename "$f")"
done
for f in "${FILES[@]}"; do
  L=$(md5sum "$REPO/$f" | cut -d' ' -f1)
  R=$(ssh "$RIG" "md5sum $DST/$(basename "$f") | cut -d' ' -f1" < /dev/null)
  [ "$L" = "$R" ] || { echo "R278_SHIP_MD5_MISMATCH $f rig=$R local=$L"; exit 1; }
  echo "R278_SHIP_MD5_OK $(basename "$f") $L"
done

echo "R278_SHIPPED $DST (launch-log dir pre-made: $LDIR)"
echo "R278_NEXT: launch in a SEPARATE ssh call:"
echo "  ssh rig: nohup setsid bash $DST/r278_trace.sh > $LDIR/launch.log 2>&1 &"
