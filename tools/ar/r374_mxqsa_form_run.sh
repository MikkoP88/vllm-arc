#!/bin/bash
# r374_mxqsa_form_run.sh -- run the P7.6(d) MX-QSA mxfp8 mechanism probe
# on the rig, under the W14 discipline (the r365/r371 probe-leg pattern):
#   1. preflight (no arc leg live, probe present, image present)
#   2. docker stop radiance-test (it owns ALL device memory -- stopped,
#      never killed)
#   3. the probe in a throwaway GPU container from the UNCHANGED p74e
#      image (--rm, --privileged, entrypoint /bin/bash, `timeout 600` so
#      a Triton compile livelock cannot hold the window), exercising the
#      INSTALLED dense MX machinery (store/decode/layout/quant) at the
#      qwen4 QSA geometry + the wheel's spec arithmetic -- read-only,
#      no serve boot, no tree edit
#   4. ALWAYS restore W14 via the r262 CLEAN recipe (the EXIT trap)
# Exit: 0 = probe GREEN + W14 restored healthy; 1 = any failure.
# Evidence: /root/build/logs/r374_form_<stamp>/ (probe.out + input_md5 +
# w14_restore.log)
set -uo pipefail
R=/root/build
STAMP=$(date -u +%Y%m%d_%H%M%S)
EV=$R/logs/r374_form_$STAMP
mkdir -p "$EV"

IMG=vllm-arc:v0.30.0-b70-p74e
PROBE=$R/r374_mxqsa_form_probe.py

w14_restore() {
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
    echo "W14_RESTORE_SKIPPED (arc leg in flight -- its trap owns the restore)"
    return 0
  fi
  bash $R/r262_w14_restore.sh > "$EV/w14_restore.log" 2>&1
  local rc=$?
  grep -hE "^W14_(STALE_BATON_DIRS_REMOVED|SERVE_LAUNCHED|HEALTH_OK|GEN_OK|GEN_FAIL|RESTORE_FAIL|FINAL|ALREADY_HEALTHY)" \
    "$EV/w14_restore.log" || true
  echo "W14_RESTORE rc=$rc $(date -u +%Y-%m-%dT%H:%M:%SZ) log=$EV/w14_restore.log"
}
trap w14_restore EXIT

echo "R374_RUNNER_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) evidence=$EV"

if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
  echo "R374_RUNNER_REFUSED (arc leg in flight)"; exit 1
fi
for f in "$PROBE" $R/r262_w14_restore.sh; do
  [ -f "$f" ] || { echo "R374_RUNNER_REFUSED (missing $f)"; exit 1; }
done
docker image inspect "$IMG" >/dev/null 2>&1 \
  || { echo "R374_RUNNER_REFUSED (image $IMG absent)"; exit 1; }
md5sum "$PROBE" | tee "$EV/input_md5.txt"

# ---- W14 stop (owns all device memory; stopped, never killed) ----
docker stop radiance-test
echo "R374_W14_STOPPED $(date -u +%H:%M:%SZ)"

# ---- the probe (throwaway GPU container; rc captured before the trap;
# timeout 600: a Triton compile stall cannot hold the window -- GNU
# timeout exits 124 and the trap still restores) ----
docker run --rm --privileged --device /dev/dri -v /dev/dri:/dev/dri \
  --entrypoint /bin/bash \
  -v "$PROBE":/probe.py:ro \
  "$IMG" -c 'timeout 600 /opt/venv/bin/python3 /probe.py' \
  > "$EV/probe.out" 2>&1
RC=$?
grep -E "^R374_(P[0-9]|FORM_VERDICT|PROBE_BEGIN)" "$EV/probe.out" || true
echo "R374_FORM_PROBE_RC=$RC evidence=$EV/probe.out"
if [ "$RC" = "0" ]; then
  echo "R374_FORM_RUNNER_VERDICT GREEN (the MX mechanism proven at the QSA geometry on the installed p74e bytes)"
else
  echo "R374_FORM_RUNNER_VERDICT RED (probe rc=$RC -- the FAIL lines carry the cell outcomes)"
fi
exit "$RC"
