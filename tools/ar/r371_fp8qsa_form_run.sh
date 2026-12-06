#!/bin/bash
# r371_fp8qsa_form_run.sh -- run the P7.6(a) fp8-QSA-indexer FORM probe
# on the rig, under the W14 discipline (the r365 probe-leg pattern):
#   1. preflight (no arc leg live, probe present, image present)
#   2. docker stop radiance-test (it owns ALL device memory -- stopped,
#      never killed)
#   3. the probe in a throwaway GPU container from the UNCHANGED p74d
#      image (--rm, --privileged, entrypoint /bin/bash, `timeout 600` so
#      a Triton compile livelock cannot hold the window), running the
#      INSTALLED production qsa ops module against fp8 side-cache forms
#   4. ALWAYS restore W14 via the r262 CLEAN recipe (the EXIT trap)
# Exit: 0 = probe GREEN + W14 restored healthy; 1 = any failure.
# Evidence: /root/build/logs/r371_form_<stamp>/ (probe.out + input_md5 +
# w14_restore.log)
set -uo pipefail
R=/root/build
STAMP=$(date -u +%Y%m%d_%H%M%S)
EV=$R/logs/r371_form_$STAMP
mkdir -p "$EV"

IMG=vllm-arc:v0.30.0-b70-p74d
PROBE=$R/r371_fp8qsa_form_probe.py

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

echo "R371_RUNNER_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) evidence=$EV"

if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
  echo "R371_RUNNER_REFUSED (arc leg in flight)"; exit 1
fi
for f in "$PROBE" $R/r262_w14_restore.sh; do
  [ -f "$f" ] || { echo "R371_RUNNER_REFUSED (missing $f)"; exit 1; }
done
docker image inspect "$IMG" >/dev/null 2>&1 \
  || { echo "R371_RUNNER_REFUSED (image $IMG absent)"; exit 1; }
md5sum "$PROBE" | tee "$EV/input_md5.txt"

# ---- W14 stop (owns all device memory; stopped, never killed) ----
docker stop radiance-test
echo "R371_W14_STOPPED $(date -u +%H:%M:%SZ)"

# ---- the probe (throwaway GPU container; rc captured before the trap;
# timeout 600: a Triton compile stall cannot hold the window -- GNU
# timeout exits 124 and the trap still restores) ----
docker run --rm --privileged --device /dev/dri -v /dev/dri:/dev/dri \
  --entrypoint /bin/bash \
  -v "$PROBE":/probe.py:ro \
  "$IMG" -c 'timeout 600 /opt/venv/bin/python3 /probe.py' \
  > "$EV/probe.out" 2>&1
RC=$?
grep -E "^R371_(P[0-9]_|FORM_VERDICT|PROBE_BEGIN)" "$EV/probe.out" || true
echo "R371_FORM_PROBE_RC=$RC evidence=$EV/probe.out"
FORM_PICK=$(grep -E "^R371_FORM_VERDICT" "$EV/probe.out" | tail -1 \
  | sed -n 's/.*FORM_PICK=\([a-z-]*\).*/\1/p')
if [ "$RC" = "0" ]; then
  echo "R371_FORM_RUNNER_VERDICT GREEN (form proven on the installed p74d bytes; FORM_PICK=$FORM_PICK)"
else
  echo "R371_FORM_RUNNER_VERDICT RED (probe rc=$RC -- the FAIL lines carry the cell outcomes)"
fi
exit "$RC"
