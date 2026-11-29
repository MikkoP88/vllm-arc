#!/usr/bin/env bash
# r281_ship.sh -- ship the r281 evidence-capture leg to the rig (the
# staging step BEFORE the launch; the r280 battery must have closed
# first -- the leg refuses a live arc container by itself):
#   tools/ar/p281_ramble_capture.py  -> /root/build/p281/p281_ramble_capture.py
#   tools/ar/r281_capture.sh          -> /root/build/p281/r281_capture.sh
# Every remote md5 verified in a SEPARATE ssh call (the ssh-ship-race
# law).  Refuses dirty local bytes (ships exactly the committed files).
#
# Then launch in a SEPARATE ssh call (pre-mkdir the log dir):
#   ARC_RIG=root@<rig> tools/ar/r281_ship.sh
#   ssh rig: mkdir -p /root/build/p647/r281_ramble/logs && \
#     nohup setsid bash /root/build/p281/r281_capture.sh \
#       > /root/build/p647/r281_ramble/logs/launch.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/p281

echo "== r281 ship (the ramble evidence-capture leg)"
for f in tools/ar/p281_ramble_capture.py tools/ar/r281_capture.sh; do
  [ -f "$REPO/$f" ] || { echo "R281_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R281_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done

ship_one() {  # $1 = repo path $2 = remote path
  local src=$1 dst=$2 L R_
  scp -q "$REPO/$src" "$RIG:$dst"
  L=$(md5sum "$REPO/$src" | cut -d' ' -f1)
  R_=$(ssh "$RIG" "md5sum $dst | cut -d' ' -f1" < /dev/null)
  [ "$L" = "$R_" ] || { echo "R281_SHIP_MD5_MISMATCH $src rig=$R_ local=$L"; exit 1; }
  echo "R281_SHIP_MD5_OK $(basename "$src") $L"
}

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST" < /dev/null
ship_one tools/ar/p281_ramble_capture.py "$DST/p281_ramble_capture.py"
ship_one tools/ar/r281_capture.sh "$DST/r281_capture.sh"

echo "R281_SHIPPED $DST"
echo "R281_NEXT: launch in a SEPARATE ssh call (AFTER the r280 battery closes):"
echo "  ssh rig: mkdir -p /root/build/p647/r281_ramble/logs && \\"
echo "    nohup setsid bash /root/build/p281/r281_capture.sh \\"
echo "      > /root/build/p647/r281_ramble/logs/launch.log 2>&1 &"
