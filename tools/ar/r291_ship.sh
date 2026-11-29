#!/usr/bin/env bash
# r291_ship.sh -- ship the r291 phase-4 decisive acceptance probe to
# the rig (the staging step BEFORE the launch; SEPARATE ssh calls per
# the ssh-ship-race law):
#   tools/ar/r291_probe.py        -> /root/build/r291_probe.py
#   tools/ar/r291_probe_battery.sh -> /root/build/p291/
# (serve_arc_b70.sh is rig-current, md5 e4e7fd4a; the battery
#  re-verifies it at launch. The probe ships under its OWN name --
#  /root/build/p139_conc.py belongs to the r288/r290 conc harnesses
#  and is never touched while a leg is live, the mid-flight law.)
# Every remote md5 verified in its own ssh call. Refuses dirty tracked
# bytes and any live arc leg.
#
# Then launch in a SEPARATE ssh call (pre-mkdir the log dir):
#   ARC_RIG=root@<rig> tools/ar/r291_ship.sh
#   ssh rig: mkdir -p /root/build/p647/r291_accept/logs && \
#     nohup setsid bash /root/build/p291/r291_probe_battery.sh \
#       > /root/build/p647/r291_accept/logs/launch.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/p291

echo "== r291 ship (the phase-4 decisive acceptance probe: same-prompt counters)"
for f in tools/ar/r291_probe.py tools/ar/r291_probe_battery.sh; do
  [ -f "$REPO/$f" ] || { echo "R291_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R291_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done

# never launch a second leg while one is live
if ssh "$RIG" "docker ps --format '{{.Names}}' | grep -q '^arc-'" < /dev/null; then
  echo "R291_SHIP_REFUSED (arc leg in flight -- wait for its R*_DONE line)"
  exit 2
fi

ship_one() {  # $1 = repo path $2 = remote path
  local src=$1 dst=$2 L R_
  scp -q "$REPO/$src" "$RIG:$dst"
  L=$(md5sum "$REPO/$src" | cut -d' ' -f1)
  R_=$(ssh "$RIG" "md5sum $dst | cut -d' ' -f1" < /dev/null)
  [ "$L" = "$R_" ] || { echo "R291_SHIP_MD5_MISMATCH $src rig=$R_ local=$L"; exit 1; }
  echo "R291_SHIP_MD5_OK $(basename "$src") $L"
}

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST" < /dev/null
ship_one tools/ar/r291_probe.py /root/build/r291_probe.py
ship_one tools/ar/r291_probe_battery.sh "$DST/r291_probe_battery.sh"

echo "R291_SHIPPED $DST"
echo "R291_NEXT: launch in a SEPARATE ssh call:"
echo "  ssh rig: mkdir -p /root/build/p647/r291_accept/logs && \\"
echo "    nohup setsid bash /root/build/p291/r291_probe_battery.sh \\"
echo "      > /root/build/p647/r291_accept/logs/launch.log 2>&1 &"
