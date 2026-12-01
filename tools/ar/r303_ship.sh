#!/usr/bin/env bash
# r303_ship.sh -- ship the r303 T1-census leg to the rig (the staging
# step BEFORE the launch; the leg itself refuses a live arc container):
#   tools/ar/r303_t1census.py -> /root/build/p303/r303_t1census.py
#   tools/ar/r303_census.sh   -> /root/build/p303/r303_census.sh
# Every remote md5 verified in a SEPARATE ssh call (the ssh-ship-race
# law).  Refuses dirty local bytes (ships exactly the committed files).
#
# Then launch in a SEPARATE ssh call (pre-mkdir the log dir):
#   ARC_RIG=root@<rig> tools/ar/r303_ship.sh
#   ssh rig: mkdir -p /root/build/p649/r303_t1census/logs && \
#     nohup setsid bash /root/build/p303/r303_census.sh \
#       > /root/build/p649/r303_t1census/logs/launch.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/p303

echo "== r303 ship (the T1-census evidence-capture leg)"
for f in tools/ar/r303_t1census.py tools/ar/r303_census.sh; do
  [ -f "$REPO/$f" ] || { echo "R303_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R303_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done

ship_one() {  # $1 = repo path $2 = remote path
  local src=$1 dst=$2 L R_
  scp -q "$REPO/$src" "$RIG:$dst"
  L=$(md5sum "$REPO/$src" | cut -d' ' -f1)
  R_=$(ssh "$RIG" "md5sum $dst | cut -d' ' -f1" < /dev/null)
  [ "$L" = "$R_" ] || { echo "R303_SHIP_MD5_MISMATCH $src rig=$R_ local=$L"; exit 1; }
  echo "R303_SHIP_MD5_OK $(basename "$src") $L"
}

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST" < /dev/null
ship_one tools/ar/r303_t1census.py "$DST/r303_t1census.py"
ship_one tools/ar/r303_census.sh "$DST/r303_census.sh"

echo "R303_SHIPPED $DST"
echo "R303_NEXT: launch in a SEPARATE ssh call (W14 healthy, no arc leg live):"
echo "  ssh rig: mkdir -p /root/build/p649/r303_t1census/logs && \\"
echo "    nohup setsid bash /root/build/p303/r303_census.sh \\"
echo "      > /root/build/p649/r303_t1census/logs/launch.log 2>&1 &"
