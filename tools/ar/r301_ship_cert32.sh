#!/usr/bin/env bash
# r301_ship_cert32.sh -- ship the cert32 battery gate to the rig (the
# staging step BEFORE the battery launch).  One file:
#   tools/ar/r301_cert32_gate.sh -> /root/build/r301/r301_cert32_gate.sh
# The gate is the r280 cert31 gate + the cert32 deltas (the 39302ee1
# content commit's census, the cert32 manifest lineage refuses, the
# serve-script pin move to the r299 build 56b913da, and THE FPC CELL:
# the qwen fp8 lane under ARC_FP8_CONT=1 at full battery depth -- both
# activation census lines, the r299 codeword corruption face, a
# 131072-TTFT bank face, the absolute qwen suite).  Every dependency
# the gate pre-refuses is verified RIG-SIDE here too (boot-loud at ship
# time, re-refused at launch): the cert32 image + manifest fork_sha,
# the serve script, the disc, the codeword probe, the probe files.
#
# Every remote md5 verified in a SEPARATE ssh call (the ssh-ship-race
# law).  Refuses dirty local bytes (ships exactly the committed file).
# Pre-mkdirs the bank log dir BEFORE the launch call's redirect (the
# rig-window-launch-traps law).
#
# Then launch the battery in a SEPARATE ssh call:
#   ARC_RIG=root@<rig> tools/ar/r301_ship_cert32.sh
#   ssh rig: nohup setsid bash /root/build/r301/r301_cert32_gate.sh \
#     39302ee15879b9b2a3c9ab860a22277f82cb751f \
#     > /root/build/p649/cert32_r301/logs/launch.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/r301
BANK=/root/build/p649/cert32_r301
GATE=tools/ar/r301_cert32_gate.sh
FORK_SHA=39302ee15879b9b2a3c9ab860a22277f82cb751f
SS_MD5=56b913da04b787ee4a3de87991bf0e6c
DISC_MD5=272d497887770215cf32e429c0651593
CW_MD5=ee5ba2eec6d9ca96daffcb92403eee8a

echo "== r301 ship (cert32 battery gate)"
[ -f "$REPO/$GATE" ] || { echo "R301_SHIP_NO_FILE $GATE"; exit 1; }
git -C "$REPO" diff --quiet -- "$GATE" \
  || { echo "R301_SHIP_REFUSED ($GATE dirty -- commit first)"; exit 1; }

echo "== shipping (md5 verified in a separate ssh call)"
ssh "$RIG" "mkdir -p $DST $BANK/logs" < /dev/null
scp -q "$REPO/$GATE" "$RIG:$DST/r301_cert32_gate.sh"
L=$(md5sum "$REPO/$GATE" | cut -d' ' -f1)
R_=$(ssh "$RIG" "md5sum $DST/r301_cert32_gate.sh | cut -d' ' -f1" < /dev/null)
[ "$L" = "$R_" ] || { echo "R301_SHIP_MD5_MISMATCH gate rig=$R_ local=$L"; exit 1; }
echo "R301_SHIP_MD5_OK r301_cert32_gate.sh $L"

echo "== rig-side dependency verification (everything the gate pre-refuses)"
ssh "$RIG" 'bash -s' <<'EOF'
set -u
R=/root/build
fail=0
chk() {  # $1 desc $2 want $3 got
  if [ "$2" = "$3" ]; then echo "R301_DEP_OK $1 $3"
  else echo "R301_DEP_FAIL $1 want=$2 got=$3"; fail=1; fi
}
m5() { md5sum "$1" 2>/dev/null | cut -d" " -f1; }
IMG=vllm-arc:v0.30.0-b70-cert32
SHA=39302ee15879b9b2a3c9ab860a22277f82cb751f
docker image inspect "$IMG" >/dev/null 2>&1 || { echo "R301_DEP_FAIL image $IMG missing"; fail=1; }
MF=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "cert32_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1' 2>/dev/null) || MF=""
chk manifest "cert32_fork_sha=$SHA" "$MF"
chk serve_script 56b913da04b787ee4a3de87991bf0e6c "$(m5 $R/serve_arc_b70.sh)"
chk disc 272d497887770215cf32e429c0651593 "$(m5 $R/p280/p274_mkg_disc.py)"
chk codeword ee5ba2eec6d9ca96daffcb92403eee8a "$(m5 $R/r299/r299_codeword.py)"
for f in $R/p139_conc.py $R/r113_battery.py $R/p618/p618_longprobe.py \
         $R/p647/arc_garbage_probe.py $R/p647/p647_longprobe.py; do
  if [ -f "$f" ]; then echo "R301_DEP_OK probe_file $f $(m5 $f)"
  else echo "R301_DEP_FAIL probe_file $f missing"; fail=1; fi
done
# W14 must be healthy before the battery takes the rig (the gate re-checks)
if curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1; then
  echo "R301_DEP_OK w14_health 200"
else echo "R301_DEP_FAIL w14_health (not 200 at ship time)"; fail=1; fi
[ "$fail" = 0 ] || exit 1
echo "R301_DEPS_OK"
EOF

echo "R301_SHIPPED $DST (bank log dir pre-mkdir'd: $BANK/logs)"
echo "R301_NEXT: launch the battery in a SEPARATE ssh call:"
echo "  ssh rig: nohup setsid bash /root/build/r301/r301_cert32_gate.sh \\"
echo "    39302ee15879b9b2a3c9ab860a22277f82cb751f \\"
echo "    > /root/build/p649/cert32_r301/logs/launch.log 2>&1 &"
