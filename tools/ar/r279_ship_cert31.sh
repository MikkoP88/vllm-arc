#!/usr/bin/env bash
# r279_ship_cert31.sh -- ship the cert31 candidate DELTA FILES to the
# rig (the staging step BEFORE tools/ar/r279_build_cert31.sh runs
# there).  Two files, the r278 windowed-Triton fix landed in-tree by
# the PR #217 content commit e6d87de9:
#   triton_mx_decode.py  d02d703edff96f79a4671b0e639bb5c5
#   engine.py            59ceed4965d156f36bca5ab65d28cc90
# (byte-identical to the rig-validated overlay of the r278 leg, banked
# results/2026-11-29-p647-r278-fix: smoke n_fail=0 + canary 22 faces +
# the mkg disc red=5 -> red=0, 8/8 cells CLEAN.)
#
# Every remote md5 verified in a SEPARATE ssh call (the ssh-ship-race
# law).  Refuses dirty local bytes (ships exactly the committed
# files).
#
# Then launch the build in a SEPARATE ssh call:
#   ARC_RIG=root@<rig> tools/ar/r279_ship_cert31.sh
#   ssh rig: nohup setsid bash /root/build/r279_build_cert31.sh \
#     e6d87de957b6d6c0eb8d942123b7ac6da619a308 \
#     > /root/build/p647/cert31_r279_build.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/cert31stage_r279
FILES=(vllm_gaudi/xpu/patches/mx_kv/triton_mx_decode.py \
       vllm_gaudi/xpu/patches/mx_kv/engine.py)
TMD5=d02d703edff96f79a4671b0e639bb5c5
EMD5=59ceed4965d156f36bca5ab65d28cc90

echo "== r279 cert31 ship (delta files + the build runner)"
for f in "${FILES[@]}" tools/ar/r279_build_cert31.sh; do
  [ -f "$REPO/$f" ] || { echo "R279_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R279_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done
L_T=$(md5sum "$REPO/${FILES[0]}" | cut -d' ' -f1)
L_E=$(md5sum "$REPO/${FILES[1]}" | cut -d' ' -f1)
[ "$L_T" = "$TMD5" ] || { echo "R279_SHIP_REFUSED (local triton md5 $L_T != $TMD5 -- the landed bytes moved)"; exit 1; }
[ "$L_E" = "$EMD5" ] || { echo "R279_SHIP_REFUSED (local engine md5 $L_E != $EMD5 -- the landed bytes moved)"; exit 1; }

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST" < /dev/null
for f in "${FILES[@]}"; do
  scp -q "$REPO/$f" "$RIG:$DST/$(basename "$f")"
done
scp -q "$REPO/tools/ar/r279_build_cert31.sh" "$RIG:/root/build/r279_build_cert31.sh"
for f in "${FILES[@]}"; do
  L=$(md5sum "$REPO/$f" | cut -d' ' -f1)
  R=$(ssh "$RIG" "md5sum $DST/$(basename "$f") | cut -d' ' -f1" < /dev/null)
  [ "$L" = "$R" ] || { echo "R279_SHIP_MD5_MISMATCH $f rig=$R local=$L"; exit 1; }
  echo "R279_SHIP_MD5_OK $(basename "$f") $L"
done
L=$(md5sum "$REPO/tools/ar/r279_build_cert31.sh" | cut -d' ' -f1)
R=$(ssh "$RIG" "md5sum /root/build/r279_build_cert31.sh | cut -d' ' -f1" < /dev/null)
[ "$L" = "$R" ] || { echo "R279_SHIP_MD5_MISMATCH r279_build_cert31.sh rig=$R local=$L"; exit 1; }
echo "R279_SHIP_MD5_OK r279_build_cert31.sh $L"

echo "R279_SHIPPED $DST"
echo "R279_NEXT: build in a SEPARATE ssh call:"
echo "  ssh rig: nohup setsid bash /root/build/r279_build_cert31.sh \\"
echo "    e6d87de957b6d6c0eb8d942123b7ac6da619a308 \\"
echo "    > /root/build/p647/cert31_r279_build.log 2>&1 &"
