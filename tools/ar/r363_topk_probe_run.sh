#!/bin/bash
# r363_topk_probe_run.sh -- run the r363 GPU oracle probe for the
# runtime-rank conversion of _qsa_topk_expand_kernel (the P7.4 defect-5
# fix) on the rig, under the W14 discipline:
#   1. preflight (no arc leg live, probe + fixed module + image present)
#   2. docker stop radiance-test (it owns ALL device memory -- the probe
#      needs the GPUs; stopped, never killed)
#   3. the probe in a throwaway GPU container from the p74b image
#      (--rm, --privileged, entrypoint /bin/bash -- the transient-probe
#      law: never the image's setvars entrypoint), loading the REAL
#      SHIPPED TREE BYTES of the fixed ops/qsa.py at /fixed_ops.py
#   4. ALWAYS restore W14 via the r262 CLEAN recipe (the EXIT trap --
#      r262 blocks until healthy; never stop a restore boot inside its
#      first ~3 min, the stale-baton law)
# Exit: 0 = probe GREEN + W14 restored healthy; 1 = any failure.
# Evidence: /root/build/logs/r363_probe_<stamp>/ (probe.out + w14_restore.log)
set -uo pipefail
R=/root/build
STAMP=$(date -u +%Y%m%d_%H%M%S)
EV=$R/logs/r363_probe_$STAMP
mkdir -p "$EV"

IMG=vllm-arc:v0.30.0-b70-p74b
FIXED=$R/qwen4_qsa_ops_fixed.py   # the shipped tree bytes of ops/qsa.py
PROBE=$R/r363_topk_dynamic_probe.py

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

echo "R363_RUNNER_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) evidence=$EV"

if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
  echo "R363_RUNNER_REFUSED (arc leg in flight)"; exit 1
fi
for f in "$FIXED" "$PROBE" $R/r262_w14_restore.sh; do
  [ -f "$f" ] || { echo "R363_RUNNER_REFUSED (missing $f)"; exit 1; }
done
docker image inspect "$IMG" >/dev/null 2>&1 \
  || { echo "R363_RUNNER_REFUSED (image $IMG absent)"; exit 1; }
md5sum "$FIXED" "$PROBE" | tee "$EV/input_md5.txt"

# ---- W14 stop (owns all device memory; stopped, never killed) ----
docker stop radiance-test
echo "R363_W14_STOPPED $(date -u +%H:%M:%SZ)"

# ---- the probe (throwaway GPU container; rc captured before the trap) ----
docker run --rm --privileged --device /dev/dri -v /dev/dri:/dev/dri \
  --entrypoint /bin/bash \
  -v "$FIXED":/fixed_ops.py:ro \
  -v "$PROBE":/probe.py:ro \
  "$IMG" -c '/opt/venv/bin/python3 /probe.py' \
  > "$EV/probe.out" 2>&1
RC=$?
grep -E "^R363_(FORM|ORACLE|DETERMINISM|COMPILE|CELL|FAIL|PROBE_VERDICT)" "$EV/probe.out" || true
echo "R363_PROBE_RC=$RC evidence=$EV/probe.out"
if [ "$RC" = "0" ]; then
  echo "R363_RUNNER_VERDICT GREEN (oracle bit-exact + compile seconds + deterministic)"
else
  echo "R363_RUNNER_VERDICT RED (probe rc=$RC)"
fi
exit "$RC"
