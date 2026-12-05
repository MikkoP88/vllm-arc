#!/bin/bash
# r365_topk_differential_run.sh -- run the r365 differential probe for
# the r363 runtime-rank kernel's scale defect (the fused-kernel rung of
# the P7.4 chain) on the rig, under the W14 discipline:
#   1. preflight (no arc leg live, probe + both modules + image present)
#   2. docker stop radiance-test (it owns ALL device memory -- stopped,
#      never killed)
#   3. the probe in a throwaway GPU container from the p74b image
#      (--rm, --privileged, entrypoint /bin/bash, `timeout 870` so a
#      variant-B livelock cannot hold the window), loading the shipped
#      r363 bytes + the extracted pre-r363 static-512 bytes
#   4. ALWAYS restore W14 via the r262 CLEAN recipe (the EXIT trap)
# Exit: 0 = probe GREEN + W14 restored healthy; 1 = any failure.
# Evidence: /root/build/logs/r365_probe_<stamp>/ (probe.out + md5s +
# w14_restore.log)
set -uo pipefail
R=/root/build
STAMP=$(date -u +%Y%m%d_%H%M%S)
EV=$R/logs/r365_probe_$STAMP
mkdir -p "$EV"

IMG=vllm-arc:v0.30.0-b70-p74b
FIXED=$R/qwen4_qsa_ops_fixed.py       # the shipped r363 tree bytes
STATIC=$R/qwen4_qsa_ops_static512.py  # pre-r363 bytes (git 530491a5~1)
PROBE=$R/r365_topk_scale_differential_probe.py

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

echo "R365_RUNNER_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) evidence=$EV"

if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
  echo "R365_RUNNER_REFUSED (arc leg in flight)"; exit 1
fi
for f in "$FIXED" "$STATIC" "$PROBE" $R/r262_w14_restore.sh; do
  [ -f "$f" ] || { echo "R365_RUNNER_REFUSED (missing $f)"; exit 1; }
done
docker image inspect "$IMG" >/dev/null 2>&1 \
  || { echo "R365_RUNNER_REFUSED (image $IMG absent)"; exit 1; }
md5sum "$FIXED" "$STATIC" "$PROBE" | tee "$EV/input_md5.txt"

# ---- W14 stop (owns all device memory; stopped, never killed) ----
docker stop radiance-test
echo "R365_W14_STOPPED $(date -u +%H:%M:%SZ)"

# ---- the probe (throwaway GPU container; rc captured before the trap;
# timeout 870: a variant-B (static-512) compile livelock cannot hold
# the window -- GNU timeout exits 124 and the trap still restores) ----
docker run --rm --privileged --device /dev/dri -v /dev/dri:/dev/dri \
  --entrypoint /bin/bash \
  -v "$FIXED":/fixed_ops.py:ro \
  -v "$STATIC":/static512_ops.py:ro \
  -v "$PROBE":/probe.py:ro \
  "$IMG" -c 'timeout 870 /opt/venv/bin/python3 /probe.py' \
  > "$EV/probe.out" 2>&1
RC=$?
grep -E "^R365_(ENV|LOAD|RUNNER_BEGIN|CELL_OK|KNOCKOUT_OK|MISMATCH|CTX|DET_DIFF|DETERMINISM_OK|COMPILE|FAIL|V_[A-Z]_VERDICT|B_SKIP|PROBE_VERDICT)" "$EV/probe.out" || true
echo "R365_PROBE_RC=$RC evidence=$EV/probe.out"
if [ "$RC" = "0" ]; then
  echo "R365_RUNNER_VERDICT GREEN (all variants characterized)"
else
  echo "R365_RUNNER_VERDICT RED (probe rc=$RC -- the FAIL lines carry the variant verdicts)"
fi
exit "$RC"
