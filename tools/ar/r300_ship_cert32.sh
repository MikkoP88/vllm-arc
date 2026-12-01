#!/usr/bin/env bash
# r300_ship_cert32.sh -- ship the cert32 candidate DELTA FILES to the
# rig (the staging step BEFORE tools/ar/r300_build_cert32.sh runs
# there).  Two files, the fp8-KV continuation override landed in-tree
# by the PR #260 content commit 39302ee1 (the r299 arc):
#   fp8_cont.py  44f81664be1a5b18ce396c67498ab0bc  (NEW module)
#   platform.py  c92d5dc2d8212f29342364b9b6120604  (cert31's + the
#                 ARC_FP8_CONT=1 routing hunks ONLY -- the e6d87de9
#                 diff is exactly the two r299 hunks)
# (byte-identical to the rig-validated overlay of the r299 launch-5
# leg -- its banked shipped.md5 records these two md5s as the bytes
# the GREEN boot ran; banked results/2026-12-01-p649-r299-fp8cont:
# gain -23.3% at 131072 two boots, b ratio 0.553/0.559, codeword
# both-paths OK, census act=1.)
#
# Every remote md5 verified in a SEPARATE ssh call (the ssh-ship-race
# law).  Refuses dirty local bytes (ships exactly the committed
# files).
#
# Then launch the build in a SEPARATE ssh call:
#   ARC_RIG=root@<rig> tools/ar/r300_ship_cert32.sh
#   ssh rig: nohup setsid bash /root/build/r300_build_cert32.sh \
#     39302ee15879b9b2a3c9ab860a22277f82cb751f \
#     > /root/build/p649/cert32_r300_build.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/cert32stage_r300
FILES=(vllm_gaudi/xpu/patches/fp8_cont.py \
       vllm_gaudi/xpu/platform.py)
FMD5=44f81664be1a5b18ce396c67498ab0bc
PMD5=c92d5dc2d8212f29342364b9b6120604

echo "== r300 cert32 ship (delta files + the build runner)"
for f in "${FILES[@]}" tools/ar/r300_build_cert32.sh; do
  [ -f "$REPO/$f" ] || { echo "R300_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R300_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done
L_F=$(md5sum "$REPO/${FILES[0]}" | cut -d' ' -f1)
L_P=$(md5sum "$REPO/${FILES[1]}" | cut -d' ' -f1)
[ "$L_F" = "$FMD5" ] || { echo "R300_SHIP_REFUSED (local fp8_cont md5 $L_F != $FMD5 -- the landed bytes moved)"; exit 1; }
[ "$L_P" = "$PMD5" ] || { echo "R300_SHIP_REFUSED (local platform md5 $L_P != $PMD5 -- the landed bytes moved)"; exit 1; }

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST" < /dev/null
for f in "${FILES[@]}"; do
  scp -q "$REPO/$f" "$RIG:$DST/$(basename "$f")"
done
scp -q "$REPO/tools/ar/r300_build_cert32.sh" "$RIG:/root/build/r300_build_cert32.sh"
for f in "${FILES[@]}"; do
  L=$(md5sum "$REPO/$f" | cut -d' ' -f1)
  R=$(ssh "$RIG" "md5sum $DST/$(basename "$f") | cut -d' ' -f1" < /dev/null)
  [ "$L" = "$R" ] || { echo "R300_SHIP_MD5_MISMATCH $f rig=$R local=$L"; exit 1; }
  echo "R300_SHIP_MD5_OK $(basename "$f") $L"
done
L=$(md5sum "$REPO/tools/ar/r300_build_cert32.sh" | cut -d' ' -f1)
R=$(ssh "$RIG" "md5sum /root/build/r300_build_cert32.sh | cut -d' ' -f1" < /dev/null)
[ "$L" = "$R" ] || { echo "R300_SHIP_MD5_MISMATCH r300_build_cert32.sh rig=$R local=$L"; exit 1; }
echo "R300_SHIP_MD5_OK r300_build_cert32.sh $L"

echo "R300_SHIPPED $DST"
echo "R300_NEXT: build in a SEPARATE ssh call:"
echo "  ssh rig: nohup setsid bash /root/build/r300_build_cert32.sh \\"
echo "    39302ee15879b9b2a3c9ab860a22277f82cb751f \\"
echo "    > /root/build/p649/cert32_r300_build.log 2>&1 &"
