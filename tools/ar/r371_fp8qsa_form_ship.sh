#!/usr/bin/env bash
# r371_fp8qsa_form_ship.sh -- ship the P7.6(a) fp8-QSA FORM probe pair
# (the probe + the runner) to the rig.
#
# WHAT SHIPS (md5-verified in SEPARATE ssh calls -- the ssh-ship-race
# law): tools/ar/r371_fp8qsa_form_probe.py -> /root/build/ (the probe
# itself) and tools/ar/r371_fp8qsa_form_run.sh -> /root/build/ (the
# W14-disciplined probe runner). The p74d champion image is UNCHANGED
# and NOTHING else ships: this is a READ-ONLY form probe over the
# image's INSTALLED production qsa ops bytes -- no tree edit, no
# rebuild, no serve.
#
# THE RUNG (plan line 17082): the recipe's model-native
# `indexer_kv_dtype fp8` applied to the COMPRESSED cache only; Xe2 form
# = store E4M3 (plain, no scales), widen at read. The probe decides the
# store-cast FORM from recorded values BEFORE the tree edit: IMPLICIT
# (Triton's tl.store conversion -- zero kernel diff, the superior form
# if it holds), EXPLICIT (one dtype-generic line,
# values.to(cache_ptr.dtype.element_ty)), or python-cast fallback.
#
# Local FORM preflight (the r363b law -- byte-form keys, exact counts
# pinned against the shipped bytes; a drifted count = not the designed
# leg):
#   the probe:
#     R371_FORM_VERDICT          x1  (the composed verdict line)
#     R371_P2_IMPLICIT           x2  (marker + the exception echo)
#     R371_P3_EXPLICIT           x2  (marker + the exception echo)
#     R371_P5_READ                x2  (marker + the exception echo)
#     R371_P6_SELECT              x1
#     R371_P7_WHEELMENU           x2  (marker + the exception echo)
#     R371_P4_SATURATION          x2  (recorded + the exception echo)
#     cache_ptr.dtype.element_ty  x1  (THE one dtype-generic cast line)
#   the runner:
#     R371_FORM_RUNNER_VERDICT    x2  (GREEN + RED)
#     R371_W14_STOPPED            x1   (the one W14 stop)
#     R371_FORM_PROBE_RC          x1
#     vllm-arc:v0.30.0-b70-p74d   x1   (the UNCHANGED champion image)
#     r262_w14_restore.sh         x2   (preflight + the EXIT trap)
#     timeout 600                  x1   (the livelock guard)
#
# Rig address from the caller's environment (law 8: never in-tree).
# Launch in a SEPARATE ssh call AFTER this ship:
#   ssh rig: nohup setsid bash /root/build/r371_fp8qsa_form_run.sh \
#     > /root/build/logs/r371_form_launch.log 2>&1 &
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
PROBE=$REPO/tools/ar/r371_fp8qsa_form_probe.py
RUNNER=$REPO/tools/ar/r371_fp8qsa_form_run.sh
PROBE_MD5=$(md5sum "$PROBE" | cut -d' ' -f1)
RUNNER_MD5=$(md5sum "$RUNNER" | cut -d' ' -f1)

echo "R371_SHIP_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) probe_md5=$PROBE_MD5 runner_md5=$RUNNER_MD5"

# ---- the dirty-tree refusal: ship only committed-clean tracked bytes
# (new untracked tools are lawful; tracked-modified files are not) ----
if ! git -C "$REPO" diff --quiet HEAD; then
  echo "R371_SHIP_REFUSED (tracked-modified files in the tree -- bank or revert first; this ship must be byte-accountable)"
  exit 1
fi

# ---- local gates: bash -n + py_compile + the FORM pins ----
bash -n "$RUNNER" || { echo "R371_SHIP_REFUSED (bash -n failed on the runner)"; exit 1; }
python -m py_compile "$PROBE" || { echo "R371_SHIP_REFUSED (py_compile failed on the probe)"; exit 1; }
form_pin() {  # $1 = file $2 = string $3 = want count
  local got
  got=$(grep -c -F "$2" "$1" || true)
  got=${got:-0}
  if [ "$got" != "$3" ]; then
    echo "R371_SHIP_REFUSED (FORM pin '$2' count=$got want=$3 in $(basename "$1") -- not the designed leg)"
    exit 1
  fi
  echo "R371_FORM_PIN_OK '$2' x$got ($(basename "$1"))"
}
form_pin "$PROBE" "R371_FORM_VERDICT" 1
form_pin "$PROBE" "R371_P2_IMPLICIT" 2
form_pin "$PROBE" "R371_P3_EXPLICIT" 2
form_pin "$PROBE" "R371_P5_READ" 2
form_pin "$PROBE" "R371_P6_SELECT" 1
form_pin "$PROBE" "R371_P7_WHEELMENU" 2
form_pin "$PROBE" "R371_P4_SATURATION" 2
form_pin "$PROBE" "cache_ptr.dtype.element_ty" 1
form_pin "$RUNNER" "R371_FORM_RUNNER_VERDICT" 2
form_pin "$RUNNER" "R371_W14_STOPPED" 1
form_pin "$RUNNER" "R371_FORM_PROBE_RC" 1
form_pin "$RUNNER" "vllm-arc:v0.30.0-b70-p74d" 1
form_pin "$RUNNER" "r262_w14_restore.sh" 2
form_pin "$RUNNER" "timeout 600" 3
echo "R371_FORM_OK (14 pins at exact counts -- the r363b byte-form law)"

# ---- the ship (scp in its own call) ----
scp "$PROBE" "$RIG:/root/build/r371_fp8qsa_form_probe.py"
scp "$RUNNER" "$RIG:/root/build/r371_fp8qsa_form_run.sh"

# ---- the verify (separate ssh calls): both remote md5s must hold ----
REMOTE_PROBE_MD5=$(ssh "$RIG" 'md5sum /root/build/r371_fp8qsa_form_probe.py' | cut -d' ' -f1)
if [ "$REMOTE_PROBE_MD5" != "$PROBE_MD5" ]; then
  echo "R371_SHIP_VERIFY: FAIL (remote probe md5=$REMOTE_PROBE_MD5 local=$PROBE_MD5)"
  exit 1
fi
echo "R371_PROBE_SHIPPED (md5-verified $PROBE_MD5)"
REMOTE_RUNNER_MD5=$(ssh "$RIG" 'md5sum /root/build/r371_fp8qsa_form_run.sh' | cut -d' ' -f1)
if [ "$REMOTE_RUNNER_MD5" != "$RUNNER_MD5" ]; then
  echo "R371_SHIP_VERIFY: FAIL (remote runner md5=$REMOTE_RUNNER_MD5 local=$RUNNER_MD5)"
  exit 1
fi
echo "R371_RUNNER_SHIPPED (md5-verified $RUNNER_MD5)"
echo "R371_SHIP_OK $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "R371_NEXT: separate ssh call -- nohup setsid bash /root/build/r371_fp8qsa_form_run.sh > /root/build/logs/r371_form_launch.log 2>&1 & then poll R371_FORM_RUNNER_VERDICT"
