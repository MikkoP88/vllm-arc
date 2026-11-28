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
# (never launch a second leg while one is live).  It also quiesces the
# incumbent radiance-test (a live GPU consumer on the same /dev/dri)
# and restores it via the clean r262 recipe on the EXIT trap, guarded
# by a STOPPED flag.
#
# THE BOOT LAW (2026-11-28 first-run lesson, fixed this revision): the
# image ENTRYPOINT sources oneAPI setvars then execs `vllm serve "$@"`
# -- a bare `docker run ... IMG python args` appends the args to vllm
# serve (the oracle never ran) and the kit's setvars shadows the
# venv's pinned ur_loader (libsycl.so.9: undefined urDeviceWaitExp,
# LIBUR_LOADER_0.12 -- the import dies inside the ENTRYPOINT itself).
# The serve path never sources setvars: it boots --entrypoint /bin/bash
# and execs with LD_LIBRARY_PATH=/opt/venv/lib:.../torch/lib FIRST
# (serve_arc_b70.sh:476).  The runner mirrors exactly that env; the
# banked voracle_run.log opens with an R273_ORACLE_ENV capture line
# so any future leg can prove which loader ran.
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
# THE BOOT LAW (2026-11-28 first-run lesson): the image ENTRYPOINT
# sources oneAPI setvars then execs `vllm serve "$@"` -- a bare docker
# run APPENDS our argv to vllm serve (the oracle never ran; the banked
# log held a vllm-CLI traceback) AND the kit's setvars shadows the
# venv's pinned ur_loader (libsycl.so.9 undefined urDeviceWaitExp,
# LIBUR_LOADER_0.12).  The serve path NEVER sources setvars: it boots
# --entrypoint /bin/bash and execs with the venv chain first on
# LD_LIBRARY_PATH (serve_arc_b70.sh:476).  Mirror exactly that, and
# keep the run's env TELEMETRY in the banked log (the env line is a
# capture point: a future leg must be able to prove which loader ran).
RUN_RC=0
ssh "$RIG" "set -o pipefail; docker run --rm --privileged --ipc host --shm-size 16g \
  --device /dev/dri -v /root/build/p273:/w -v $BANK:/bank \
  --entrypoint /bin/bash $IMG -c 'export PYTHONHASHSEED=0; export ZE_AFFINITY_MASK=0,1; export LD_LIBRARY_PATH=/opt/venv/lib:/opt/venv/lib/python3.12/site-packages/torch/lib; echo R273_ORACLE_ENV ld=\$LD_LIBRARY_PATH ze=\$ZE_AFFINITY_MASK p=\$PYTHONHASHSEED; exec /opt/venv/bin/python /w/p273_voracle.py --out /bank/voracle_results.json' \
  2>&1 | tee $BANK/voracle_run.log" < /dev/null || RUN_RC=$?
echo "R273_ORACLE_RC $RUN_RC (0 = all cells clean; nonzero = cells FAILED -- the log names them)"

echo "== rig-side sums (transfer oracle for the close-out pull)"
# a missing voracle_results.json must NOT kill the runner before the
# verdict -- sha256sum exits nonzero on a missing arg but still sums
# the present files; the rc is banked as telemetry, the verdict always
# runs (the 2026-11-28 first run died HERE: set -e + the && chain
# killed the script mid-close-out, before the FAIL verdict printed)
SUMS_RC=0
ssh "$RIG" "cd $BANK && sha256sum voracle_run.log voracle_results.json > SHA256SUMS.rig 2>/dev/null; rc=\$?; echo R273_SUMS rc=\$rc; cat SHA256SUMS.rig 2>/dev/null; exit 0" < /dev/null || SUMS_RC=$?
echo "R273_SUMS_RC $SUMS_RC (a missing results JSON = the oracle never banked -- FAIL verdict below)"

echo "== verdict"
# existence-only green gate law: the PASS marker must count > 0 AND
# the results JSON must exist (a traceback-only log is a FAIL, never
# a vacuous OK)
V_PASS=$(ssh "$RIG" "grep -c '^P273_VORACLE PASS' $BANK/voracle_run.log 2>/dev/null || true" < /dev/null)
V_JSON=$(ssh "$RIG" "test -f $BANK/voracle_results.json && echo 1 || echo 0" < /dev/null)
if [ "$V_PASS" != "0" ] && [ "$V_JSON" = "1" ]; then
  echo "R273_VORACLE_OK -- the static k8v4 surfaces are CLEAN; next rung = the engine-routing trace (r274)"
else
  echo "R273_VORACLE_FAIL (pass_lines=$V_PASS json=$V_JSON) -- the diverging cells name the path; compare the kit .so (c901127c) next"
fi
