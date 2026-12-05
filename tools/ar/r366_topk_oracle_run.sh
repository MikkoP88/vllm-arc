#!/bin/bash
# r366_topk_oracle_run.sh -- run the r366 fused-kernel fix oracle (the
# fused-kernel rung of the P7.4 chain) on the rig, under the W14
# discipline:
#   1. preflight (no arc leg live, the shipped r366 bytes + the probe +
#      the image present)
#   2. docker stop radiance-test (it owns ALL device memory -- stopped,
#      never killed)
#   3. the oracle in a throwaway GPU container from the p74b image
#      (--rm, --privileged, entrypoint /bin/bash, `timeout 870` so a
#      compile livelock cannot hold the window), loading the shipped
#      r366 tree bytes
#   4. ALWAYS restore W14 via the r262 CLEAN recipe (the EXIT trap)
# Exit: 0 = oracle GREEN + W14 restored healthy; 1 = any failure.
# Evidence: /root/build/logs/r366_oracle_<stamp>/ (probe.out + input
# md5s + w14_restore.log)
set -uo pipefail
R=/root/build
STAMP=$(date -u +%Y%m%d_%H%M%S)
EV=$R/logs/r366_oracle_$STAMP
mkdir -p "$EV"

IMG=vllm-arc:v0.30.0-b70-p74b
OPS=$R/qwen4_qsa_ops_r366.py          # the shipped r366 tree bytes
PROBE=$R/r366_topk_scale_oracle.py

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

echo "R366_RUNNER_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) evidence=$EV"

if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
  echo "R366_RUNNER_REFUSED (arc leg in flight)"; exit 1
fi
for f in "$OPS" "$PROBE" $R/r262_w14_restore.sh; do
  [ -f "$f" ] || { echo "R366_RUNNER_REFUSED (missing $f)"; exit 1; }
done
docker image inspect "$IMG" >/dev/null 2>&1 \
  || { echo "R366_RUNNER_REFUSED (image $IMG absent)"; exit 1; }
md5sum "$OPS" "$PROBE" | tee "$EV/input_md5.txt"

# ---- W14 stop (owns all device memory; stopped, never killed) ----
docker stop radiance-test
echo "R366_W14_STOPPED $(date -u +%H:%M:%SZ)"

# ---- the oracle (throwaway GPU container; rc captured before the trap;
# timeout 870: a compile livelock cannot hold the window -- GNU timeout
# exits 124 and the trap still restores) ----
docker run --rm --privileged --device /dev/dri -v /dev/dri:/dev/dri \
  --entrypoint /bin/bash \
  -v "$OPS":/r366_ops.py:ro \
  -v "$PROBE":/probe.py:ro \
  "$IMG" -c 'timeout 870 /opt/venv/bin/python3 /probe.py' \
  > "$EV/probe.out" 2>&1
RC=$?
grep -E "^R366_(ENV|LOAD|FORM_OK|FORM_FAIL|RUNNER_BEGIN|COMPILE|KNOCKOUT_OK|CELL_OK|DET_OK|DET_DIFF|FRESH_OK|TIE_CENSUS|TIE_BENIGN|MISMATCH|CTX|UNWRITTEN|GUARD|FAIL|ORACLE_VERDICT)" "$EV/probe.out" || true
echo "R366_PROBE_RC=$RC evidence=$EV/probe.out"
if [ "$RC" = "0" ]; then
  echo "R366_RUNNER_VERDICT GREEN (the r366 fix proven at prefill grid scale)"
else
  echo "R366_RUNNER_VERDICT RED (probe rc=$RC -- the R366_FAIL lines carry the capture)"
fi
exit "$RC"
