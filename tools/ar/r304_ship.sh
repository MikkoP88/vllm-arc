#!/usr/bin/env bash
# r304_ship.sh -- ship the r304 amended-verdict replay to the rig (the
# staging step BEFORE the run; the replay itself refuses a live arc
# container and boots NOTHING -- the rig stays on W14):
#   tools/ar/r301_cert32_gate.sh      (the AMENDED gate -- the r304
#                                      t1-garble disposition rule lives
#                                      in its longreturn heredoc)
#     -> /root/build/p304/r301_cert32_gate.sh
#   tools/ar/r304_amended_verdict.sh  (the r283-form replay: extracts
#                                      the amended python from the gate
#                                      at runtime, replays on the r301
#                                      bank, prints the precondition)
#     -> /root/build/p304/r304_amended_verdict.sh
# Every remote md5 verified in a SEPARATE ssh call (the ssh-ship-race
# law).  Refuses dirty local bytes (ships exactly the committed files).
#
# Then launch in a SEPARATE ssh call (pre-mkdir the log dir):
#   ARC_RIG=root@<rig> tools/ar/r304_ship.sh
#   ssh rig: mkdir -p /root/build/p649/r304_amended/logs && \
#     nohup setsid bash /root/build/p304/r304_amended_verdict.sh \
#       > /root/build/p649/r304_amended/logs/launch.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/p304

echo "== r304 ship (the amended-verdict replay)"
for f in tools/ar/r301_cert32_gate.sh tools/ar/r304_amended_verdict.sh; do
  [ -f "$REPO/$f" ] || { echo "R304_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R304_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done

ship_one() {  # $1 = repo path $2 = remote path
  local src=$1 dst=$2 L R_
  scp -q "$REPO/$src" "$RIG:$dst"
  L=$(md5sum "$REPO/$src" | cut -d' ' -f1)
  R_=$(ssh "$RIG" "md5sum $dst | cut -d' ' -f1" < /dev/null)
  [ "$L" = "$R_" ] || { echo "R304_SHIP_MD5_MISMATCH $src rig=$R_ local=$L"; exit 1; }
  echo "R304_SHIP_MD5_OK $(basename "$src") $L"
}

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST" < /dev/null
ship_one tools/ar/r301_cert32_gate.sh "$DST/r301_cert32_gate.sh"
ship_one tools/ar/r304_amended_verdict.sh "$DST/r304_amended_verdict.sh"

echo "R304_SHIPPED $DST"
echo "R304_NEXT: launch in a SEPARATE ssh call (W14 healthy, no arc leg live):"
echo "  ssh rig: mkdir -p /root/build/p649/r304_amended/logs && \\"
echo "    nohup setsid bash /root/build/p304/r304_amended_verdict.sh \\"
echo "      > /root/build/p649/r304_amended/logs/launch.log 2>&1 &"
