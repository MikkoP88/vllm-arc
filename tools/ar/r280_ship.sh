#!/usr/bin/env bash
# r280_ship.sh -- ship the cert31 battery gate + the disc face to the
# rig (the staging step BEFORE the battery launch).  Two files:
#   tools/ar/r280_cert31_gate.sh   -> /root/build/p280/r280_cert31_gate.sh
#   tools/ar/p273/p274_mkg_disc.py  -> /root/build/p280/p274_mkg_disc.py
# The disc is byte-pinned to the r278 leg's own tool (md5
# 272d497887770215cf32e429c0651593 -- the same disc that validated the
# windowed-Triton fix on cert30, red=5 -> red=0): the battery re-runs it
# FIRST on every gemma MX lane (m8g/m4g/mkg) and gates red=0 per leg,
# which also closes the r278 VERDICT's open dtype-axis item (the
# m8g/m4g discs never ran; the engine-level reroute protects all
# lanes -- the battery SHOWS it).
#
# Every remote md5 verified in a SEPARATE ssh call (the ssh-ship-race
# law).  Refuses dirty local bytes (ships exactly the committed files)
# and refuses if the local disc ever drifts off the pinned md5.
#
# Then launch the battery in a SEPARATE ssh call (pre-mkdir the log dir
# BEFORE the setsid redirect -- the rig-window-launch-traps law):
#   ARC_RIG=root@<rig> tools/ar/r280_ship.sh
#   ssh rig: mkdir -p /root/build/p647/cert31_r280/logs && \
#     nohup setsid bash /root/build/p280/r280_cert31_gate.sh \
#       e6d87de957b6d6c0eb8d942123b7ac6da619a308 \
#       > /root/build/p647/cert31_r280/logs/launch.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/p280
DISC_MD5=272d497887770215cf32e429c0651593

echo "== r280 ship (cert31 battery gate + the disc face)"
for f in tools/ar/r280_cert31_gate.sh tools/ar/p273/p274_mkg_disc.py; do
  [ -f "$REPO/$f" ] || { echo "R280_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R280_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done
L_D=$(md5sum "$REPO/tools/ar/p273/p274_mkg_disc.py" | cut -d' ' -f1)
[ "$L_D" = "$DISC_MD5" ] \
  || { echo "R280_SHIP_REFUSED (local disc md5 $L_D != $DISC_MD5 -- the disc bytes moved)"; exit 1; }

ship_one() {  # $1 = repo path $2 = remote path $3 = md5 pin ("" = none)
  local src=$1 dst=$2 pin=$3 L R_
  scp -q "$REPO/$src" "$RIG:$dst"
  L=$(md5sum "$REPO/$src" | cut -d' ' -f1)
  R_=$(ssh "$RIG" "md5sum $dst | cut -d' ' -f1" < /dev/null)
  [ "$L" = "$R_" ] || { echo "R280_SHIP_MD5_MISMATCH $src rig=$R_ local=$L"; exit 1; }
  if [ -n "$pin" ]; then
    [ "$L" = "$pin" ] || { echo "R280_SHIP_REFUSED ($src md5 $L != pin $pin)"; exit 1; }
  fi
  echo "R280_SHIP_MD5_OK $(basename "$src") $L"
}

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST" < /dev/null
ship_one tools/ar/r280_cert31_gate.sh "$DST/r280_cert31_gate.sh" ""
ship_one tools/ar/p273/p274_mkg_disc.py "$DST/p274_mkg_disc.py" "$DISC_MD5"

echo "R280_SHIPPED $DST"
echo "R280_NEXT: launch the battery in a SEPARATE ssh call:"
echo "  ssh rig: mkdir -p /root/build/p647/cert31_r280/logs && \\"
echo "    nohup setsid bash /root/build/p280/r280_cert31_gate.sh \\"
echo "      e6d87de957b6d6c0eb8d942123b7ac6da619a308 \\"
echo "      > /root/build/p647/cert31_r280/logs/launch.log 2>&1 &"
