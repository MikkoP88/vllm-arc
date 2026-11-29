#!/usr/bin/env bash
# r288_ship.sh -- ship the r288 conc-completion battery (gemma half) to
# the rig (the staging step BEFORE the launch; SEPARATE ssh calls per
# the ssh-ship-race law -- ship and launch are NEVER one ssh call):
#   tools/ar/p139/p139_conc.py    -> /root/build/p139_conc.py
#   tools/ar/r288_conc_battery.sh -> /root/build/p288/
# (serve_arc_b70.sh is rig-current from r287, md5 e4e7fd4a; the battery
#  re-verifies it at launch.) Every remote md5 verified in its own ssh
# call. Refuses dirty tracked bytes (ships exactly the committed files)
# -- commit the battery + verify the probe is clean first.
#
# Refuses while any arc leg is in flight (never launch a second leg).
#
# Then launch in a SEPARATE ssh call (pre-mkdir the log dir):
#   ARC_RIG=root@<rig> tools/ar/r288_ship.sh
#   ssh rig: mkdir -p /root/build/p647/r288_conc/logs && \
#     nohup setsid bash /root/build/p288/r288_conc_battery.sh \
#       > /root/build/p647/r288_conc/logs/launch.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/p288

echo "== r288 ship (the conc-completion battery, gemma half: cert31 conc grids)"
for f in tools/ar/p139/p139_conc.py tools/ar/r288_conc_battery.sh; do
  [ -f "$REPO/$f" ] || { echo "R288_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R288_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done

# never launch a second leg while one is live
if ssh "$RIG" "docker ps --format '{{.Names}}' | grep -q '^arc-'" < /dev/null; then
  echo "R288_SHIP_REFUSED (arc leg in flight -- wait for its R*_DONE line)"
  exit 2
fi

ship_one() {  # $1 = repo path $2 = remote path
  local src=$1 dst=$2 L R_
  scp -q "$REPO/$src" "$RIG:$dst"
  L=$(md5sum "$REPO/$src" | cut -d' ' -f1)
  R_=$(ssh "$RIG" "md5sum $dst | cut -d' ' -f1" < /dev/null)
  [ "$L" = "$R_" ] || { echo "R288_SHIP_MD5_MISMATCH $src rig=$R_ local=$L"; exit 1; }
  echo "R288_SHIP_MD5_OK $(basename "$src") $L"
}

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST" < /dev/null
ship_one tools/ar/p139/p139_conc.py /root/build/p139_conc.py
ship_one tools/ar/r288_conc_battery.sh "$DST/r288_conc_battery.sh"

echo "R288_SHIPPED $DST"
echo "R288_NEXT: launch in a SEPARATE ssh call:"
echo "  ssh rig: mkdir -p /root/build/p647/r288_conc/logs && \\"
echo "    nohup setsid bash /root/build/p288/r288_conc_battery.sh \\"
echo "      > /root/build/p647/r288_conc/logs/launch.log 2>&1 &"
