#!/bin/bash
# r273_voracle_run.sh -- run LOCALLY (git-bash) AFTER the r271 cert30
# battery completes. Ships tools/ar/p273/p273_voracle.py to the rig
# and runs it INSIDE the cert30 image on the real GPUs (the in-image
# .so c20ca755 is the arm under test; the in-image triton_mx_decode is
# the r269-fixed bytes e33aa7b7 the mkg leg actually ran -- the same
# engine code, offline). Banks stdout + JSON to
# /root/build/p647/r273_voracle/ for the close-out pull.
#
# GPU CONTENTION LAW: the oracle launches Triton kernels + the native
# wheel on /dev/dri -- it REFUSES while any arc leg is live (docker ps
# arc-*) because contending the GPUs mid-battery perturbs the gate
# (never launch a second leg while one is live).
#
# Verdicts:
#   P273_VORACLE PASS -> the mkg defect is NOT a static k8v4
#     decode/store bug on either path (Triton + wheel windowless +
#     wheel windowed all match the pure-torch reference at the REAL
#     r268c geometries, and the PC proves the cells address-sensitive)
#     -> the next rung is the ENGINE-ROUTING trace (r274).
#   P273_VORACLE FAIL -> the diverging cells print with their arms
#     (triton/wheel/wheelW/pc/store) -> the path is named; compare the
#     kit-built .so (c901127c) before any swap talk (same-kit
#     rebuild+swap law).
# Rig address from the caller's environment (law 8: never in-tree):
#   ARC_RIG=<user>@<rig-host> tools/ar/r273_voracle_run.sh
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
V=$REPO/tools/ar/p273/p273_voracle.py
IMG=${IMG:-vllm-arc:v0.30.0-b70-cert30}
BANK=/root/build/p647/r273_voracle
LOG=/root/build/p647/cert30_r271/logs/launch.log

echo "== r273 voracle run"
[ -f "$V" ] || { echo "R273_NO_ORACLE $V"; exit 1; }
git -C "$REPO" diff --quiet -- tools/ar/p273/p273_voracle.py \
  || { echo "R273_RUN_REFUSED (oracle dirty -- commit first)"; exit 1; }
MD5=$(md5sum "$V" | cut -d" " -f1)
echo "R273_LOCAL_MD5 $MD5"

echo "== refusing while the battery or any arc leg is live (GPU law)"
STATE=$(ssh "$RIG" "grep -E '^R271_DONE' $LOG 2>/dev/null | cut -c1-80 || true" < /dev/null)
if [ -z "$STATE" ]; then
  echo "R273_RUN_REFUSED (no R271_DONE in the launch log yet)"
  exit 2
fi
BUSY=$(ssh "$RIG" "docker ps --format '{{.Names}}' 2>/dev/null | grep -c '^arc-' || true" < /dev/null)
[ "$BUSY" = "0" ] || { echo "R273_RUN_REFUSED ($BUSY arc container(s) live)"; exit 3; }

# W14 quiesce: the oracle launches Triton + the native wheel on
# /dev/dri, and the incumbent radiance-test is ALSO a live GPU
# consumer -- the GPU law covers it too.  Trap restores only if WE
# stopped it (a refusal before this point leaves W14 untouched).
STOPPED=0
w14_after() {
  if [ "$STOPPED" = "1" ]; then
    ssh "$RIG" "bash /root/build/r262_w14_restore.sh > $BANK/w14_restore_r273.log 2>&1; rc=\$?; grep -E '^W14_' $BANK/w14_restore_r273.log | tail -3; echo W14_RESTORE_R273 rc=\$rc \$(date -u +%Y-%m-%dT%H:%M:%SZ)" < /dev/null
  fi
}
trap w14_after EXIT
echo "== W14 quiesce (incumbent shares /dev/dri with the oracle)"
ssh "$RIG" "docker stop radiance-test >/dev/null 2>&1 || true" < /dev/null
STOPPED=1
QH=0
while [ $QH -lt 45 ]; do
  PORT=$(ssh "$RIG" "ss -tln 2>/dev/null | grep -c ':8000 ' || true" < /dev/null)
  [ "$PORT" = "0" ] && break
  sleep 2; QH=$((QH+1))
done
[ "$PORT" = "0" ] || echo "R273_WARN_PORT8000_STILL_HELD"

echo "== shipping the oracle (separate ssh calls, md5 verified)"
ssh "$RIG" "mkdir -p /root/build/p273 $BANK" < /dev/null
scp -q "$V" "$RIG:/root/build/p273/p273_voracle.py"
GOT=$(ssh "$RIG" "md5sum /root/build/p273/p273_voracle.py | cut -d' ' -f1" < /dev/null)
[ "$GOT" = "$MD5" ] || { echo "R273_SHIP_MD5_MISMATCH rig=$GOT local=$MD5"; exit 1; }
echo "R273_SHIP_MD5_OK $GOT"

echo "== running the oracle inside $IMG (GPU; ~minutes)"
# set -e would die on a nonzero oracle rc BEFORE printing the FAIL
# verdict -- the rc is captured, the verdict greps always run
RUN_RC=0
ssh "$RIG" "docker run --rm --device /dev/dri \
  -v /root/build/p273:/w -v $BANK:/bank $IMG \
  /opt/venv/bin/python /w/p273_voracle.py --out /bank/voracle_results.json \
  2>&1 | tee $BANK/voracle_run.log" < /dev/null || RUN_RC=$?
echo "R273_ORACLE_RC $RUN_RC (0 = all cells clean; nonzero = cells FAILED -- the log names them)"

echo "== rig-side sums (transfer oracle for the close-out pull)"
ssh "$RIG" "cd $BANK && sha256sum voracle_run.log voracle_results.json > SHA256SUMS.rig && cat SHA256SUMS.rig" < /dev/null

echo "== verdict"
if ssh "$RIG" "grep -q 'P273_VORACLE PASS' $BANK/voracle_run.log" < /dev/null; then
  echo "R273_VORACLE_OK -- the static k8v4 surfaces are CLEAN; next rung = the engine-routing trace (r274)"
else
  echo "R273_VORACLE_FAIL -- the diverging cells name the path; compare the kit .so (c901127c) next"
fi
