#!/usr/bin/env bash
# r287_ship.sh -- ship the r287 reports-completion battery to the rig
# (the staging step BEFORE the launch; the battery itself refuses a live
# arc container, and the ship REFUSES while r286 is still in flight --
# the mid-flight-script-edit law: /root/build/p138_face.py is read by
# r286's next cell boot):
#   tools/ar/p138/p138_face.py     -> /root/build/p138_face.py
#     (the trim-to-fit budget addition, env-gated P138_BUDGET=1,
#      default OFF = byte-identical to the banked faces)
#   tools/ar/r287_battery.sh      -> /root/build/p287/r287_battery.sh
# (serve_arc_b70.sh already rig-current from r286, md5 e4e7fd4a; the
#  battery re-verifies it at launch.)
# Every remote md5 verified in a SEPARATE ssh call (the ssh-ship-race
# law). Refuses dirty tracked bytes (ships exactly the committed files)
# -- commit the battery + the face tool first.
#
# Then launch in a SEPARATE ssh call (pre-mkdir the log dir; ONLY after
# r286's R286_DONE line is banked):
#   ARC_RIG=root@<rig> tools/ar/r287_ship.sh
#   ssh rig: mkdir -p /root/build/p647/r287_complete/logs && \
#     nohup setsid bash /root/build/p287/r287_battery.sh \
#       > /root/build/p647/r287_complete/logs/launch.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/p287

echo "== r287 ship (the reports-completion battery: cert31, gold+warm, all rungs)"
for f in tools/ar/p138/p138_face.py tools/ar/r287_battery.sh; do
  [ -f "$REPO/$f" ] || { echo "R287_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R287_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done

# the mid-flight law: refuse the ship while any arc leg is running
if ssh "$RIG" "docker ps --format '{{.Names}}' | grep -q '^arc-'" < /dev/null; then
  echo "R287_SHIP_REFUSED (arc leg in flight -- wait for its R*_DONE line)"
  exit 2
fi

ship_one() {  # $1 = repo path $2 = remote path
  local src=$1 dst=$2 L R_
  scp -q "$REPO/$src" "$RIG:$dst"
  L=$(md5sum "$REPO/$src" | cut -d' ' -f1)
  R_=$(ssh "$RIG" "md5sum $dst | cut -d' ' -f1" < /dev/null)
  [ "$L" = "$R_" ] || { echo "R287_SHIP_MD5_MISMATCH $src rig=$R_ local=$L"; exit 1; }
  echo "R287_SHIP_MD5_OK $(basename "$src") $L"
}

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST" < /dev/null
ship_one tools/ar/p138/p138_face.py /root/build/p138_face.py
ship_one tools/ar/r287_battery.sh "$DST/r287_battery.sh"

echo "R287_SHIPPED $DST"
echo "R287_NEXT: launch in a SEPARATE ssh call (ONLY after r286's R286_DONE):"
echo "  ssh rig: mkdir -p /root/build/p647/r287_complete/logs && \\"
echo "    nohup setsid bash /root/build/p287/r287_battery.sh \\"
echo "      > /root/build/p647/r287_complete/logs/launch.log 2>&1 &"
