#!/usr/bin/env bash
# r368_ship_plefullcache.sh -- ship the P7.5 PLE whole-table-cache rung to
# the rig: the EDITED serve script (the ARC_PLE_CACHE_GB pass-through +
# the ARC_SERVE_P7 plecache= posture field -- the r368 build) and the
# re-leg runner tools/ar/r368_ple_fullcache_releg.sh. NO image ships and
# NO build runs: the cache knob is RUNTIME ENV over the already-built
# p74c image (vllm-arc:v0.30.0-b70-p74c, the r367 build on the 0c1d9347
# content commit) -- PleCacheConfig.from_env reads VLLM_PLE_CACHE_GB at
# layer construction (ple_layer.py:442 -> ple_nvme.py:51), so the
# posture changes by env alone.
#
# THE RUNG (plan P7.5, the PLE host-offload leg): the 20.5 GB qwen4
# n-gram table is served PAGED through PleNvmePager with a bounded host
# LRU tier -- donor default 8 GB (VLLM_PLE_CACHE_GB). The staged int6
# store is 15,360,344,064 B = exactly 3,750,084 whole 4 KiB pages
# (scales 1,280,028,672 B read DIRECT, outside the tier), so
# ARC_PLE_CACHE_GB=15 (16,106,127,360 B = 3,932,160 pages) covers the
# ENTIRE table with headroom: past first touch every PLE lookup is a
# host-RAM hit and the NVMe read path retires in steady state. The rig
# budget is trivial (377 GB total, ~280 GB available at the r367
# baseline -- the 15 GiB ceiling is ~5% of available).
#
# WHAT SHIPS (md5-verified, ship and launch in SEPARATE ssh calls --
# the ssh-ship-race law):
#   - tools/serve_arc_b70.sh (the r368 build 6d048b02... -- the
#     ARC_PLE_CACHE_GB set-gated pass-through + the plecache= posture
#     field; every other byte-class the r364/r367 posture unchanged);
#   - tools/ar/r368_ple_fullcache_releg.sh (the re-leg runner -- the
#     r367 pattern with the PLE-cache axis added: the serve-PROCESS
#     environ capture is the knob-reached-the-engine proof, the ARC_RPC
#     no-op class closed at process level).
#
# Then launch in a SEPARATE ssh call (see the runner header).
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
SERVE=tools/serve_arc_b70.sh
RUNNER=tools/ar/r368_ple_fullcache_releg.sh
SERVE_MD5=6d048b02cf17ea615e0c6a685b1447a0   # the r368 build (the plecache pass-through + posture field)
LEG_MD5=$(md5sum "$REPO/$RUNNER" | cut -d' ' -f1)

echo "== r368 P7.5 PLE whole-table-cache ship (the edited serve script + the re-leg runner)"
for f in "$SERVE" "$RUNNER"; do
  [ -f "$REPO/$f" ] || { echo "R368_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R368_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done

# the FORM preflight over the LOCAL serve bytes (byte-form keys, the
# r363b law): the r368 plecache resolution + pass-through + posture
# field each exactly once, and the exec-block pass-through line placed
# next to the r358b PLE_NVME export
S="$REPO/$SERVE"
RESN=$(grep -c '^  PLE_CACHE_EXPORT="export VLLM_PLE_CACHE_GB=\${ARC_PLE_CACHE_GB};"$' "$S" || true)
PLECN=$(grep -c '^  P7_PLEC="\${ARC_PLE_CACHE_GB}g"$' "$S" || true)
EXECN=$(grep -c '^\$PLE_CACHE_EXPORT$' "$S" || true)
ECHON=$(grep -c '^echo "ARC_SERVE_P7 textonly=\$ARC_TEXTONLY compile=\$P7_COMPILE topk=\$P7_TOPK plecache=\$P7_PLEC \$(date +%H:%M:%S)"$' "$S" || true)
NVMEADJ=$(grep -A1 '^\${ARC_PLE_NVME:+export VLLM_PLE_NVME_DIR=/pleoffload;}$' "$S" | grep -c '^\$PLE_CACHE_EXPORT$' || true)
[ "$RESN" = "1" ] && [ "$PLECN" = "1" ] && [ "$EXECN" = "1" ] && [ "$ECHON" = "1" ] && [ "$NVMEADJ" = "1" ] \
  || { echo "R368_SHIP_REFUSED (serve FORM wrong: res=$RESN plec=$PLECN exec=$EXECN echo=$ECHON nvme_adj=$NVMEADJ -- not the r368 build bytes)"; exit 1; }
[ "$(md5sum "$S" | cut -d' ' -f1)" = "$SERVE_MD5" ] \
  || { echo "R368_SHIP_REFUSED (serve_arc_b70.sh is not the expected r368 build $SERVE_MD5)"; exit 1; }
bash -n "$S" && bash -n "$REPO/$RUNNER" \
  || { echo "R368_SHIP_REFUSED (bash -n failed)"; exit 1; }
echo "R368_FORM_OK (the r368 plecache resolution + pass-through + posture field, md5 $SERVE_MD5)"

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p /root/build" < /dev/null
scp -q "$REPO/$SERVE" "$RIG:/root/build/serve_arc_b70.sh"
scp -q "$REPO/$RUNNER" "$RIG:/root/build/r368_ple_fullcache_releg.sh"

for pair in "$SERVE /root/build/serve_arc_b70.sh" "$RUNNER /root/build/r368_ple_fullcache_releg.sh"; do
  set -- $pair
  L=$(md5sum "$REPO/$1" | cut -d' ' -f1)
  R=$(ssh "$RIG" "md5sum $2 | cut -d' ' -f1" < /dev/null)
  [ "$L" = "$R" ] \
    || { echo "R368_SHIP_MD5_MISMATCH $1 rig=$R local=$L"; exit 1; }
  echo "R368_SHIP_MD5_OK $1 $L"
done
echo "R368_SERVE_MD5_CONFIRMED $SERVE_MD5 (leg SERVE_MD5 pin, the r368 build)"
echo "R368_LEG_MD5 $LEG_MD5 (the PLE whole-table-cache re-leg runner)"
echo "R368_SHIPPED"
echo "R368_NEXT: launch in a SEPARATE ssh call:"
echo "  ssh rig: nohup setsid bash /root/build/r368_ple_fullcache_releg.sh \\"
echo "    > /root/build/p75_r368_plefullcache/leg.log 2>&1 &"
