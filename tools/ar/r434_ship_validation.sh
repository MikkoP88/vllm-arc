#!/usr/bin/env bash
# r434_ship_validation.sh -- ship the r434 gemma fp8-both x LMC
# validation leg to the rig (the staging step BEFORE the leg launch).
# SIX files, each byte-pinned by the runner's own preflight:
#   tools/ar/r434_gemma_fp8both_lmc_validation.sh -> /root/build/r434/r434_gemma_fp8both_lmc_validation.sh
#   tools/serve_arc_b70.sh                        -> /root/build/serve_arc_b70.sh
#   tools/ar/p139/p139_conc.py                    -> /root/build/p139_conc.py
#   tools/ar/r431_overlays/r431_gemma_probe_det.py -> /root/build/r434/r431_gemma_probe_det.py
#   vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py -> /root/build/r434/vllm_v1_adapter.py
#   vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py -> /root/build/r434/lmc_twohs_transfer.py
# The serve build is the CURRENT committed bytes (e824a9ee -- the
# improvement-convergence law), the build whose r434 round committed
# THE LMCINT DIAG CHANNEL (the ARC_PD_LMCDIAG_XFER bind + the lmcint
# arming passthroughs) so the vehicles arm from the COMMITTED build --
# never a rig-side delta.  The three kit vehicles are the
# r431-committed fix bytes (the caller-coherent registry + the
# wrap-seat reseat + the r418 shadow): cert32's installed kit is the
# r300-era set and the runner's KITPROOF proves the three-file bind
# imports ARMED on cert32's own venv before any GPU spend; the
# launch-6-proven overlay + the committed patched adapter + the
# committed r418 shadow make cert32's EFFECTIVE kit byte-equal the
# launch-6-proven set.
#
# Every remote md5 verified in a SEPARATE ssh call (the ssh-ship-race
# law).  Refuses untracked or dirty local bytes (ships exactly the
# committed file -- ls-files FIRST: git diff --quiet is vacuous for an
# untracked path).  Pre-mkdirs the leg dir BEFORE the launch call's
# redirect (the rig-window-launch-traps law).  Rig-side gates at ship
# time (the r431 form): no arc leg live, no runner process live, W14
# healthy -- the leg re-gates all three at launch.
#
# Then launch the leg in a SEPARATE ssh call (never killed mid-flight):
#   ARC_RIG=root@<rig> tools/ar/r434_ship_validation.sh
#   ssh rig: nohup setsid bash /root/build/r434/r434_gemma_fp8both_lmc_validation.sh \
#     > /root/build/p77_r434_gemma_fp8both_lmc/leg.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/r434
LEGDIR=/root/build/p77_r434_gemma_fp8both_lmc
RUNNER=tools/ar/r434_gemma_fp8both_lmc_validation.sh
SS=tools/serve_arc_b70.sh
P139=tools/ar/p139/p139_conc.py
DET=tools/ar/r431_overlays/r431_gemma_probe_det.py
AD=vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py
XFER=vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py
FORK_SHA=39302ee15879b9b2a3c9ab860a22277f82cb751f
SS_MD5=e824a9eeb3f47fa9d76baefbf0a0e72d
P139_MD5=da39fb155d4bf691911a5697e3094aa5
DET_MD5=9eeaa3d4f2cfdba4619c255fe0676625
AD_MD5=3f16604588d11a3286b13baedf225c1f
XFER_MD5=6c4dd9f4372b895a8bfa7811b3ab9619

echo "== r434 ship (the gemma fp8-both x LMC validation leg)"
# the six shipped files + this shipper itself: TRACKED-COMMITTED-CLEAN
for f in "$RUNNER" "$SS" "$P139" "$DET" "$AD" "$XFER" tools/ar/r434_ship_validation.sh; do
  [ -f "$REPO/$f" ] || { echo "R434_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" ls-files --error-unmatch -- "$f" >/dev/null 2>&1 \
    || { echo "R434_SHIP_REFUSED ($f untracked -- commit first)"; exit 1; }
  git -C "$REPO" diff --quiet HEAD -- "$f" \
    || { echo "R434_SHIP_REFUSED ($f differs from HEAD -- commit first)"; exit 1; }
done
# the local md5s == the pinned constants (a HEAD that drifted from the
# pin refuses -- fail-loud at ship time, never a pointless ship the
# runner's own preflight refuses)
check_md5() {  # check_md5 <path> <want> <label>
  local got
  got=$(md5sum "$REPO/$1" | cut -d' ' -f1)
  [ "$got" = "$2" ] \
    || { echo "R434_SHIP_REFUSED ($3 md5 $got != $2 -- re-pin from the measured bytes)"; exit 1; }
  echo "R434_LOCAL_MD5_OK $3 $got"
}
check_md5 "$SS" "$SS_MD5" serve_script
check_md5 "$P139" "$P139_MD5" p139
check_md5 "$DET" "$DET_MD5" r431_gemma_overlay
check_md5 "$AD" "$AD_MD5" patched_adapter
check_md5 "$XFER" "$XFER_MD5" r418_shadow
L_RUN=$(md5sum "$REPO/$RUNNER" | cut -d' ' -f1)

echo "== shipping (md5 verified in a separate ssh call)"
ssh "$RIG" "mkdir -p $DST $LEGDIR" < /dev/null
scp -q "$REPO/$RUNNER" "$RIG:$DST/r434_gemma_fp8both_lmc_validation.sh"
scp -q "$REPO/$SS" "$RIG:/root/build/serve_arc_b70.sh"
scp -q "$REPO/$P139" "$RIG:/root/build/p139_conc.py"
scp -q "$REPO/$DET" "$RIG:$DST/r431_gemma_probe_det.py"
scp -q "$REPO/$AD" "$RIG:$DST/vllm_v1_adapter.py"
scp -q "$REPO/$XFER" "$RIG:$DST/lmc_twohs_transfer.py"
R_RUN=$(ssh "$RIG" "md5sum $DST/r434_gemma_fp8both_lmc_validation.sh | cut -d' ' -f1" < /dev/null)
[ "$L_RUN" = "$R_RUN" ] || { echo "R434_SHIP_MD5_MISMATCH runner rig=$R_RUN local=$L_RUN"; exit 1; }
R_SS=$(ssh "$RIG" "md5sum /root/build/serve_arc_b70.sh | cut -d' ' -f1" < /dev/null)
[ "$SS_MD5" = "$R_SS" ] || { echo "R434_SHIP_MD5_MISMATCH serve_script rig=$R_SS local=$SS_MD5"; exit 1; }
R_P139=$(ssh "$RIG" "md5sum /root/build/p139_conc.py | cut -d' ' -f1" < /dev/null)
[ "$P139_MD5" = "$R_P139" ] || { echo "R434_SHIP_MD5_MISMATCH p139 rig=$R_P139 local=$P139_MD5"; exit 1; }
R_DET=$(ssh "$RIG" "md5sum $DST/r431_gemma_probe_det.py | cut -d' ' -f1" < /dev/null)
[ "$DET_MD5" = "$R_DET" ] || { echo "R434_SHIP_MD5_MISMATCH r431_gemma_overlay rig=$R_DET local=$DET_MD5"; exit 1; }
R_AD=$(ssh "$RIG" "md5sum $DST/vllm_v1_adapter.py | cut -d' ' -f1" < /dev/null)
[ "$AD_MD5" = "$R_AD" ] || { echo "R434_SHIP_MD5_MISMATCH patched_adapter rig=$R_AD local=$AD_MD5"; exit 1; }
R_XFER=$(ssh "$RIG" "md5sum $DST/lmc_twohs_transfer.py | cut -d' ' -f1" < /dev/null)
[ "$XFER_MD5" = "$R_XFER" ] || { echo "R434_SHIP_MD5_MISMATCH r418_shadow rig=$R_XFER local=$XFER_MD5"; exit 1; }
echo "R434_SHIP_MD5_OK runner=$L_RUN serve_script=$SS_MD5 p139=$P139_MD5 det=$DET_MD5 adapter=$AD_MD5 xfer=$XFER_MD5"

echo "== rig-side dependency verification (everything the runner pre-refuses)"
ssh "$RIG" 'bash -s' <<'EOF'
set -u
R=/root/build
fail=0
chk() {  # $1 desc $2 want $3 got
  if [ "$2" = "$3" ]; then echo "R434_DEP_OK $1 $3"
  else echo "R434_DEP_FAIL $1 want=$2 got=$3"; fail=1; fi
}
m5() { md5sum "$1" 2>/dev/null | cut -d" " -f1; }
IMG=vllm-arc:v0.30.0-b70-cert32
SHA=39302ee15879b9b2a3c9ab860a22277f82cb751f
docker image inspect "$IMG" >/dev/null 2>&1 || { echo "R434_DEP_FAIL image $IMG missing"; fail=1; }
MF=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "cert32_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1' 2>/dev/null) || MF=""
chk manifest "cert32_fork_sha=$SHA" "$MF"
chk serve_script e824a9eeb3f47fa9d76baefbf0a0e72d "$(m5 $R/serve_arc_b70.sh)"
chk p139 da39fb155d4bf691911a5697e3094aa5 "$(m5 $R/p139_conc.py)"
chk r431_gemma_overlay 9eeaa3d4f2cfdba4619c255fe0676625 "$(m5 $R/r434/r431_gemma_probe_det.py)"
chk patched_adapter 3f16604588d11a3286b13baedf225c1f "$(m5 $R/r434/vllm_v1_adapter.py)"
chk r418_shadow 6c4dd9f4372b895a8bfa7811b3ab9619 "$(m5 $R/r434/lmc_twohs_transfer.py)"
for f in $R/r113_battery.py $R/r262_w14_restore.sh $R/chat_template_gemma4.jinja; do
  if [ -f "$f" ]; then echo "R434_DEP_OK probe_file $f $(m5 $f)"
  else echo "R434_DEP_FAIL probe_file $f missing"; fail=1; fi
done
# no arc leg live, no runner process live (the leg re-gates its own BUSY
# check; the ship never lands beside a running leg)
if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
  echo "R434_DEP_FAIL arc_leg_live ($(docker ps --format '{{.Names}}' | grep '^arc-' | tr '\n' ' '))"; fail=1
else echo "R434_DEP_OK no_arc_leg_live"; fi
if pgrep -f 'r43[0-9]_.*validation.sh' >/dev/null 2>&1; then
  echo "R434_DEP_FAIL runner_process_live"; fail=1
else echo "R434_DEP_OK no_runner_process_live"; fi
# W14 must be healthy before the leg takes the rig (the leg re-gates the stop)
if curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1; then
  echo "R434_DEP_OK w14_health 200"
else echo "R434_DEP_FAIL w14_health (not 200 at ship time)"; fail=1; fi
[ "$fail" = 0 ] || exit 1
echo "R434_DEPS_OK"
EOF

echo "R434_SHIPPED $DST (leg dir pre-mkdir'd: $LEGDIR)"
echo "R434_NEXT: launch the leg in a SEPARATE ssh call (never killed mid-flight):"
echo "  ssh rig: nohup setsid bash /root/build/r434/r434_gemma_fp8both_lmc_validation.sh \\"
echo "    > /root/build/p77_r434_gemma_fp8both_lmc/leg.log 2>&1 &"
