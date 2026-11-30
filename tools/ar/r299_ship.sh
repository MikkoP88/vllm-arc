#!/usr/bin/env bash
# r299_ship.sh -- ship the r299 fp8-continuation-override fast-cycle leg to
# the rig. Ships FIVE files: the edited serve script (the two r299 opt-in
# hooks -- the ARC_FP8_CONT_FILE docker-cp file hook + the ARC_FP8_CONT env
# passthrough; deployed at /root/build/serve_arc_b70.sh where every runner
# invokes it), the override module (vllm_gaudi/xpu/patches/fp8_cont.py),
# the routing-edited platform.py (a PURE +18-line overlay on the image's
# own bytes -- the runner re-verifies the image base md5 before boot),
# the codeword corruption probe, and the r299 runner -- all with every
# remote md5 verified in a SEPARATE ssh call (the ssh-ship-race law).
# Refuses dirty local bytes (ships exactly the committed files) and any
# live arc container (never launch a second leg while one is live).
#
# Launch AFTER shipping (SEPARATE ssh call, pre-mkdir'd log dir):
#   ARC_RIG=root@<rig> tools/ar/r299_ship.sh
#   ssh rig: mkdir -p /root/build/p647/r299_fp8cont/logs && \
#     nohup setsid bash /root/build/r299/r299_fastcycle.sh \
#       > /root/build/p647/r299_fp8cont/logs/launch.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/r299
LDIR=/root/build/p647/r299_fp8cont/logs
# the serve script deploys at /root/build/ (every runner's $R/serve_arc_b70.sh)
FILES=(tools/serve_arc_b70.sh vllm_gaudi/xpu/patches/fp8_cont.py vllm_gaudi/xpu/platform.py tools/ar/r299_codeword.py tools/ar/r299_fastcycle.sh)

echo "== r299 ship"
for f in "${FILES[@]}"; do
  [ -f "$REPO/$f" ] || { echo "R299_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R299_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done
if ssh "$RIG" "docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'" < /dev/null; then
  echo "R299_SHIP_REFUSED (arc leg in flight on the rig)"; exit 2
fi
[ -f "$REPO/tools/ar/r299_ship.sh" ] && git -C "$REPO" diff --quiet -- tools/ar/r299_ship.sh \
  || { echo "R299_SHIP_REFUSED (r299_ship.sh dirty -- commit first)"; exit 1; }

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST $LDIR" < /dev/null
scp -q "$REPO/tools/serve_arc_b70.sh" "$RIG:/root/build/serve_arc_b70.sh"
for f in vllm_gaudi/xpu/patches/fp8_cont.py vllm_gaudi/xpu/platform.py tools/ar/r299_codeword.py tools/ar/r299_fastcycle.sh; do
  scp -q "$REPO/$f" "$RIG:$DST/$(basename "$f")"
done
L=$(md5sum "$REPO/tools/serve_arc_b70.sh" | cut -d' ' -f1)
Rv=$(ssh "$RIG" "md5sum /root/build/serve_arc_b70.sh | cut -d' ' -f1" < /dev/null)
[ "$L" = "$Rv" ] || { echo "R299_SHIP_MD5_MISMATCH serve_arc_b70.sh rig=$Rv local=$L"; exit 1; }
echo "R299_SHIP_MD5_OK serve_arc_b70.sh $L"
for f in "${FILES[@]:1}"; do
  L=$(md5sum "$REPO/$f" | cut -d' ' -f1)
  Rv=$(ssh "$RIG" "md5sum $DST/$(basename "$f") | cut -d' ' -f1" < /dev/null)
  [ "$L" = "$Rv" ] || { echo "R299_SHIP_MD5_MISMATCH $f rig=$Rv local=$L"; exit 1; }
  echo "R299_SHIP_MD5_OK $(basename "$f") $L"
done

echo "R299_SHIPPED $DST (serve script deployed at /root/build/; launch-log dir pre-made: $LDIR)"
echo "R299_NEXT: launch in a SEPARATE ssh call:"
echo "  ssh rig: nohup setsid bash $DST/r299_fastcycle.sh > $LDIR/launch.log 2>&1 &"
