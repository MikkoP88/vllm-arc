#!/bin/bash
# r421 launch.sh -- the offline CPU proof's launcher (the p74s image).
#
# usage: bash launch.sh <proof file on the rig> <log name under logs/> <upto>
#
# The exit-code law: DOCKER_RC is the container's exit status == the
# proof's own sys.exit (bash -c ends in `exec python`, so the container
# code IS the tool's code: 0 on R421_SCHEDWALK_OK, 1 on
# R421_SCHEDWALK_FAIL). The leg's earlier inline launch logged RUN_RC
# through two quoting layers (ssh '...' > bash -c "...\\$?..."), where $?
# expanded in the OUTER shell -- the status of the preceding cd, 0 on
# every run incl. the FAIL controls: vacuous. A status is captured in a
# shipped script with single-level quoting, never inline.
#
# Offline discipline: CPU transient, --network none, NO engine boot, NO
# GPU; the image's entrypoint is overridden (the transient-mirror law) and
# the library path the entrypoint would export is set here.
set -u
cd /root/build/r421 || exit 97
PROOF="$1"
LOG="$2"
UPTO="$3"
[ -f "$PROOF" ] || { echo "no proof file $PROOF" >&2; exit 98; }
mkdir -p logs
BODY='SP=/opt/venv/lib/python3.12/site-packages
find $SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
export LD_LIBRARY_PATH=/opt/venv/lib:$SP/torch/lib
exec /opt/venv/bin/python /tmp/x.py --fixed-adapter /tmp/fa.py --fixed-adapter-md5 49f4d10b7920539151493044fbaab328 --fixed-hook /tmp/hk.py --fixed-hook-md5 83b4baa183958a4e44618fa0e3c0a062 --upto '"$UPTO"
timeout 540 docker run --rm --network none \
  -v "/root/build/r421/$PROOF":/tmp/x.py:ro \
  -v /root/build/r421/fixed_vllm_v1_adapter.py:/tmp/fa.py:ro \
  -v /root/build/r421/sched_kv_config_handoff.py:/tmp/hk.py:ro \
  --entrypoint /bin/bash vllm-arc:v0.30.0-b70-p74s -c "$BODY" > "logs/$LOG" 2>&1
echo "DOCKER_RC=$?" >> "logs/$LOG"
echo "LAUNCH_DONE proof=$PROOF log=$LOG upto=$UPTO $(tail -1 "logs/$LOG")"
