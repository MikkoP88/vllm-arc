#!/usr/bin/env bash
# r433_ship_validation.sh -- ship the r433 kv-fp8 x LMC validation leg to
# the rig (the staging step BEFORE the leg launch).  Three files, each
# byte-pinned by the runner's own preflight:
#   tools/ar/r433_kvfp8_lmc_validation.sh -> /root/build/r433/r433_kvfp8_lmc_validation.sh
#   tools/serve_arc_b70.sh                -> /root/build/serve_arc_b70.sh
#   tools/ar/p139/p139_conc.py            -> /root/build/p139_conc.py
# The serve build is the CURRENT committed bytes (e344f6fa -- the
# improvement-convergence law: the validation battery runs on the image
# with the CURRENT committed harness; the runner's posture boot-line
# gates re-verify the certified lane semantics on every boot), NOT the
# cert32-era 56b913da pin: the arc lanes' serve script moved past cert32
# through the r429/r430/r431 chains and the leg must ship exactly what it
# pins.  Every dependency the runner pre-refuses is verified RIG-SIDE
# here too (boot-loud at ship time, re-refused at launch): the cert32
# image + manifest fork_sha, the serve script, p139, the r113/r262
# probe files.
#
# Every remote md5 verified in a SEPARATE ssh call (the ssh-ship-race
# law).  Refuses dirty local bytes (ships exactly the committed file).
# Pre-mkdirs the leg dir BEFORE the launch call's redirect (the
# rig-window-launch-traps law: `> $D/leg.log` is set up by the shell
# BEFORE the runner's own mkdir runs).
#
# Then launch the leg in a SEPARATE ssh call (never killed mid-flight):
#   ARC_RIG=root@<rig> tools/ar/r433_ship_validation.sh
#   ssh rig: nohup setsid bash /root/build/r433/r433_kvfp8_lmc_validation.sh \
#     > /root/build/p77_r433_kvfp8_lmc/leg.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/r433
LEGDIR=/root/build/p77_r433_kvfp8_lmc
RUNNER=tools/ar/r433_kvfp8_lmc_validation.sh
SS=tools/serve_arc_b70.sh
P139=tools/ar/p139/p139_conc.py
FORK_SHA=39302ee15879b9b2a3c9ab860a22277f82cb751f
SS_MD5=e344f6fa95a20a626416155eab87a0bf
P139_MD5=da39fb155d4bf691911a5697e3094aa5

echo "== r433 ship (the qwen3.8 kv-fp8 x LMC validation leg)"
for f in "$RUNNER" "$SS" "$P139"; do
  [ -f "$REPO/$f" ] || { echo "R433_SHIP_NO_FILE $f"; exit 1; }
done
git -C "$REPO" diff --quiet -- "$RUNNER" "$SS" "$P139" \
  || { echo "R433_SHIP_REFUSED (dirty bytes -- commit first: the committed-clean law ships exactly the committed file)"; exit 1; }
L_RUN=$(md5sum "$REPO/$RUNNER" | cut -d' ' -f1)
L_SS=$(md5sum "$REPO/$SS" | cut -d' ' -f1)
L_P139=$(md5sum "$REPO/$P139" | cut -d' ' -f1)
# the local bytes must already match what the runner pins (fail-loud at
# ship time, never a pointless ship the runner's own preflight refuses)
[ "$L_SS" = "$SS_MD5" ] \
  || { echo "R433_SHIP_PIN_MISMATCH serve_script local=$L_SS pinned=$SS_MD5 (the committed serve build moved -- re-pin SS_MD5 in the runner AND here from the measured bytes)"; exit 1; }
[ "$L_P139" = "$P139_MD5" ] \
  || { echo "R433_SHIP_PIN_MISMATCH p139 local=$L_P139 pinned=$P139_MD5 (re-pin P139_MD5 in the runner AND here from the measured bytes)"; exit 1; }

echo "== shipping (md5 verified in a separate ssh call)"
ssh "$RIG" "mkdir -p $DST $LEGDIR" < /dev/null
scp -q "$REPO/$RUNNER" "$RIG:$DST/r433_kvfp8_lmc_validation.sh"
scp -q "$REPO/$SS" "$RIG:/root/build/serve_arc_b70.sh"
scp -q "$REPO/$P139" "$RIG:/root/build/p139_conc.py"
R_RUN=$(ssh "$RIG" "md5sum $DST/r433_kvfp8_lmc_validation.sh | cut -d' ' -f1" < /dev/null)
[ "$L_RUN" = "$R_RUN" ] || { echo "R433_SHIP_MD5_MISMATCH runner rig=$R_RUN local=$L_RUN"; exit 1; }
R_SS=$(ssh "$RIG" "md5sum /root/build/serve_arc_b70.sh | cut -d' ' -f1" < /dev/null)
[ "$L_SS" = "$R_SS" ] || { echo "R433_SHIP_MD5_MISMATCH serve_script rig=$R_SS local=$L_SS"; exit 1; }
R_P139=$(ssh "$RIG" "md5sum /root/build/p139_conc.py | cut -d' ' -f1" < /dev/null)
[ "$L_P139" = "$R_P139" ] || { echo "R433_SHIP_MD5_MISMATCH p139 rig=$R_P139 local=$L_P139"; exit 1; }
echo "R433_SHIP_MD5_OK runner=$L_RUN serve_script=$L_SS p139=$L_P139"

echo "== rig-side dependency verification (everything the runner pre-refuses)"
ssh "$RIG" 'bash -s' <<'EOF'
set -u
R=/root/build
fail=0
chk() {  # $1 desc $2 want $3 got
  if [ "$2" = "$3" ]; then echo "R433_DEP_OK $1 $3"
  else echo "R433_DEP_FAIL $1 want=$2 got=$3"; fail=1; fi
}
m5() { md5sum "$1" 2>/dev/null | cut -d" " -f1; }
IMG=vllm-arc:v0.30.0-b70-cert32
SHA=39302ee15879b9b2a3c9ab860a22277f82cb751f
docker image inspect "$IMG" >/dev/null 2>&1 || { echo "R433_DEP_FAIL image $IMG missing"; fail=1; }
MF=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "cert32_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1' 2>/dev/null) || MF=""
chk manifest "cert32_fork_sha=$SHA" "$MF"
chk serve_script e344f6fa95a20a626416155eab87a0bf "$(m5 $R/serve_arc_b70.sh)"
chk p139 da39fb155d4bf691911a5697e3094aa5 "$(m5 $R/p139_conc.py)"
for f in $R/r113_battery.py $R/r262_w14_restore.sh; do
  if [ -f "$f" ]; then echo "R433_DEP_OK probe_file $f $(m5 $f)"
  else echo "R433_DEP_FAIL probe_file $f missing"; fail=1; fi
done
# W14 must be healthy before the leg takes the rig (the leg re-gates the stop)
if curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1; then
  echo "R433_DEP_OK w14_health 200"
else echo "R433_DEP_FAIL w14_health (not 200 at ship time)"; fail=1; fi
[ "$fail" = 0 ] || exit 1
echo "R433_DEPS_OK"
EOF

echo "R433_SHIPPED $DST (leg dir pre-mkdir'd: $LEGDIR)"
echo "R433_NEXT: launch the leg in a SEPARATE ssh call (never killed mid-flight):"
echo "  ssh rig: nohup setsid bash /root/build/r433/r433_kvfp8_lmc_validation.sh \\"
echo "    > /root/build/p77_r433_kvfp8_lmc/leg.log 2>&1 &"
