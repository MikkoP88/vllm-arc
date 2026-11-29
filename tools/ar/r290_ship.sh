#!/usr/bin/env bash
# r290_ship.sh -- ship the r290 conc-completion battery (qwen half) to
# the rig (the staging step BEFORE the launch; SEPARATE ssh calls per
# the ssh-ship-race law -- ship and launch are NEVER one ssh call):
#   tools/ar/p139/p139_conc.py    -> /root/build/p139_conc.py
#   tools/ar/r290_conc_battery.sh -> /root/build/p290/
# (serve_arc_b70.sh is rig-current, md5 e4e7fd4a; the battery
#  re-verifies it at launch.) Every remote md5 verified in its own ssh
# call. Refuses dirty tracked bytes (ships exactly the committed files)
# -- commit the battery first.
#
# Refuses while any arc leg is in flight (never launch a second leg).
# Launch AFTER the r288 gemma half's R288_DONE + close-out, and after
# the r291 phase-4 probe if that leg runs first (the r289 verdict's
# sequencing: the 45-min probe closes phase 4 before the 12-h battery).
#
# Then launch in a SEPARATE ssh call (pre-mkdir the log dir):
#   ARC_RIG=root@<rig> tools/ar/r290_ship.sh
#   ssh rig: mkdir -p /root/build/p647/r290_conc/logs && \
#     nohup setsid bash /root/build/p290/r290_conc_battery.sh \
#       > /root/build/p647/r290_conc/logs/launch.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/p290

echo "== r290 ship (the conc-completion battery, qwen half: cert31 conc grids)"
for f in tools/ar/p139/p139_conc.py tools/ar/r290_conc_battery.sh; do
  [ -f "$REPO/$f" ] || { echo "R290_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R290_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done

# never launch a second leg while one is live
if ssh "$RIG" "docker ps --format '{{.Names}}' | grep -q '^arc-'" < /dev/null; then
  echo "R290_SHIP_REFUSED (arc leg in flight -- wait for its R*_DONE line)"
  exit 2
fi

ship_one() {  # $1 = repo path $2 = remote path
  local src=$1 dst=$2 L R_
  scp -q "$REPO/$src" "$RIG:$dst"
  L=$(md5sum "$REPO/$src" | cut -d' ' -f1)
  R_=$(ssh "$RIG" "md5sum $dst | cut -d' ' -f1" < /dev/null)
  [ "$L" = "$R_" ] || { echo "R290_SHIP_MD5_MISMATCH $src rig=$R_ local=$L"; exit 1; }
  echo "R290_SHIP_MD5_OK $(basename "$src") $L"
}

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST" < /dev/null
ship_one tools/ar/p139/p139_conc.py /root/build/p139_conc.py
ship_one tools/ar/r290_conc_battery.sh "$DST/r290_conc_battery.sh"

echo "R290_SHIPPED $DST"
echo "R290_NEXT: launch in a SEPARATE ssh call:"
echo "  ssh rig: mkdir -p /root/build/p647/r290_conc/logs && \\"
echo "    nohup setsid bash /root/build/p290/r290_conc_battery.sh \\"
echo "      > /root/build/p647/r290_conc/logs/launch.log 2>&1 &"
