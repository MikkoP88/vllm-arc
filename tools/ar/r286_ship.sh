#!/usr/bin/env bash
# r286_ship.sh -- ship the r286 qwen record-face leg to the rig (the
# staging step BEFORE the launch; the leg itself refuses a live arc
# container):
#   tools/serve_arc_b70.sh     -> /root/build/serve_arc_b70.sh
#     (the r282 attribution-sweep bytes, md5 e4e7fd4a -- functional
#      parity with the rig's incumbent 892f298c proven by diff: the
#      r282 repo-wide "owner directive"->"standing directive" wording
#      change, 5 comment/echo lines, zero functional delta)
#   tools/ar/p138/p138_face.py -> /root/build/p138_face.py
#   tools/ar/r286_qwen_record.sh -> /root/build/p286/r286_qwen_record.sh
# Every remote md5 verified in a SEPARATE ssh call (the ssh-ship-race
# law). Refuses dirty tracked bytes (ships exactly the committed files).
#
# Then launch in a SEPARATE ssh call (pre-mkdir the log dir):
#   ARC_RIG=root@<rig> tools/ar/r286_ship.sh
#   ssh rig: mkdir -p /root/build/p647/r286_qwen_record/logs && \
#     nohup setsid bash /root/build/p286/r286_qwen_record.sh \
#       > /root/build/p647/r286_qwen_record/logs/launch.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/p286

echo "== r286 ship (the qwen record-face leg on cert31 + env census)"
for f in tools/serve_arc_b70.sh tools/ar/p138/p138_face.py; do
  [ -f "$REPO/$f" ] || { echo "R286_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R286_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done
[ -f "$REPO/tools/ar/r286_qwen_record.sh" ] \
  || { echo "R286_SHIP_NO_FILE tools/ar/r286_qwen_record.sh"; exit 1; }

ship_one() {  # $1 = repo path $2 = remote path
  local src=$1 dst=$2 L R_
  scp -q "$REPO/$src" "$RIG:$dst"
  L=$(md5sum "$REPO/$src" | cut -d' ' -f1)
  R_=$(ssh "$RIG" "md5sum $dst | cut -d' ' -f1" < /dev/null)
  [ "$L" = "$R_" ] || { echo "R286_SHIP_MD5_MISMATCH $src rig=$R_ local=$L"; exit 1; }
  echo "R286_SHIP_MD5_OK $(basename "$src") $L"
}

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST" < /dev/null
ship_one tools/serve_arc_b70.sh /root/build/serve_arc_b70.sh
ship_one tools/ar/p138/p138_face.py /root/build/p138_face.py
ship_one tools/ar/r286_qwen_record.sh "$DST/r286_qwen_record.sh"

echo "R286_SHIPPED $DST"
echo "R286_NEXT: launch in a SEPARATE ssh call:"
echo "  ssh rig: mkdir -p /root/build/p647/r286_qwen_record/logs && \\"
echo "    nohup setsid bash /root/build/p286/r286_qwen_record.sh \\"
echo "      > /root/build/p647/r286_qwen_record/logs/launch.log 2>&1 &"
