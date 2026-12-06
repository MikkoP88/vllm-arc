#!/usr/bin/env bash
# r374_mxqsa_form_ship.sh -- ship the P7.6(d) MX-QSA mxfp8 FORM probe pair
# (the probe + the runner) to the rig.
#
# WHAT SHIPS (md5-verified in SEPARATE ssh calls -- the ssh-ship-race
# law): tools/ar/r374_mxqsa_form_probe.py -> /root/build/ (the probe
# itself) and tools/ar/r374_mxqsa_form_run.sh -> /root/build/ (the
# W14-disciplined probe runner). The p74e champion image is UNCHANGED
# and NOTHING else ships: this is a READ-ONLY mechanism probe over the
# image's INSTALLED dense MX machinery (layout/quant/store/decode) +
# the wheel's spec arithmetic, exercised at the REAL qwen4 QSA
# geometry -- no tree edit, no rebuild, no serve boot.
#
# THE RUNG (the r373 VERDICT's NEXT): the mxfp8 mechanism proof -- the
# fidelity format, every D1-D7 mechanism exercised: P1 the D1 slot
# math, P2 the reference quant round-trip, P3 the D2 store (bit-exact
# vs the mx_quant reference + the 0xAA stale-buffer canary + the
# negative-slot guard), P4A/P4B the D3 decode (v1 bit-frozen + v2
# split-KV vs the exact fp32 softmax reference), P5 the D4 spec
# injection (wheel FullAttentionSpec state_content_bytes=528 vs the
# fp8 512), P6 the D5 installed gates (menu absent MX, impl/owner
# tuples, the IEXP_QSA_DENSE no-dtype-gate landmine, the sparse
# k_scale pass), P7 the D6 scale-free signatures (recorded), and
# P8A/P8B early mechanism records for mxk8v4/mxfp4 (the next rungs).
#
# Local FORM preflight (the r363b law -- byte-form keys, exact counts
# pinned against the shipped bytes; a drifted count = not the designed
# leg):
#   the probe:
#     R374_FORM_VERDICT          x1  (the composed verdict line)
#     R374_PROBE_BEGIN            x1
#     R374_P1_LAYOUT              x2  (marker + the exception echo)
#     R374_P2_QUANT               x2
#     R374_P3_STORE               x2
#     R374_P4A_DECODE_V1          x2
#     R374_P4B_DECODE_V2          x2
#     R374_P5_SPEC                x2
#     R374_P6_MENU                x2
#     R374_P7_SCALEFREE           x2
#     R374_{}_OK / R374_{}_FAIL   x1+x1 (the P8 ext template markers)
#     canary_0xAA_intact          x1  (P3's one-line canary proof)
#     PAGE = 1088                  x1  (the ENGINE attention block size,
#                                       interface.py:933 -- not the dense
#                                       lane's 64/128)
#     D = 256 / HK = 1 / HQ = 8   x1 each (the recorded QSA geometry:
#                                       1 kv head + 8 query heads per GPU
#                                       at TP2)
#     GROUP = 32 / NMAP = 2200    x1 each
#     state_content_bytes=528     x2  (the D4 spec injection)
#     from vllm_gaudi.xpu.patches.mx_kv  x4 (the machinery imports)
#   the runner:
#     R374_FORM_RUNNER_VERDICT    x2  (GREEN + RED)
#     R374_W14_STOPPED            x1   (the one W14 stop)
#     R374_FORM_PROBE_RC          x1
#     R374_RUNNER_BEGIN           x1
#     vllm-arc:v0.30.0-b70-p74e   x1   (the UNCHANGED champion image)
#     r262_w14_restore.sh         x2   (preflight + the EXIT trap)
#     timeout 600                  x3   (the livelock guard)
#
# Rig address from the caller's environment (law 8: never in-tree).
# Launch in a SEPARATE ssh call AFTER this ship:
#   ssh rig: nohup setsid bash /root/build/r374_mxqsa_form_run.sh \
#     > /root/build/logs/r374_form_launch.log 2>&1 &
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
PROBE=$REPO/tools/ar/r374_mxqsa_form_probe.py
RUNNER=$REPO/tools/ar/r374_mxqsa_form_run.sh
PROBE_MD5=$(md5sum "$PROBE" | cut -d' ' -f1)
RUNNER_MD5=$(md5sum "$RUNNER" | cut -d' ' -f1)

echo "R374_SHIP_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) probe_md5=$PROBE_MD5 runner_md5=$RUNNER_MD5"

# ---- the dirty-tree refusal: ship only committed-clean tracked bytes
# (new untracked tools are lawful; tracked-modified files are not) ----
if ! git -C "$REPO" diff --quiet HEAD; then
  echo "R374_SHIP_REFUSED (tracked-modified files in the tree -- bank or revert first; this ship must be byte-accountable)"
  exit 1
fi

# ---- local gates: bash -n + py_compile + the FORM pins ----
bash -n "$RUNNER" || { echo "R374_SHIP_REFUSED (bash -n failed on the runner)"; exit 1; }
python -m py_compile "$PROBE" || { echo "R374_SHIP_REFUSED (py_compile failed on the probe)"; exit 1; }
form_pin() {  # $1 = file $2 = string $3 = want count
  local got
  got=$(grep -c -F "$2" "$1" || true)
  got=${got:-0}
  if [ "$got" != "$3" ]; then
    echo "R374_SHIP_REFUSED (FORM pin '$2' count=$got want=$3 in $(basename "$1") -- not the designed leg)"
    exit 1
  fi
  echo "R374_FORM_PIN_OK '$2' x$got ($(basename "$1"))"
}
form_pin "$PROBE" "R374_FORM_VERDICT" 1
form_pin "$PROBE" "R374_PROBE_BEGIN" 1
form_pin "$PROBE" "R374_P1_LAYOUT" 2
form_pin "$PROBE" "R374_P2_QUANT" 2
form_pin "$PROBE" "R374_P3_STORE" 2
form_pin "$PROBE" "R374_P4A_DECODE_V1" 2
form_pin "$PROBE" "R374_P4B_DECODE_V2" 2
form_pin "$PROBE" "R374_P5_SPEC" 2
form_pin "$PROBE" "R374_P6_MENU" 2
form_pin "$PROBE" "R374_P7_SCALEFREE" 2
form_pin "$PROBE" "R374_{}_OK" 1
form_pin "$PROBE" "R374_{}_FAIL" 1
form_pin "$PROBE" "canary_0xAA_intact" 1
form_pin "$PROBE" "PAGE = 1088" 1
form_pin "$PROBE" "D = 256" 1
form_pin "$PROBE" "HK = 1" 1
form_pin "$PROBE" "HQ = 8" 1
form_pin "$PROBE" "GROUP = 32" 1
form_pin "$PROBE" "NMAP = 2200" 1
form_pin "$PROBE" "state_content_bytes=528" 2
form_pin "$PROBE" "from vllm_gaudi.xpu.patches.mx_kv" 4
form_pin "$RUNNER" "R374_FORM_RUNNER_VERDICT" 2
form_pin "$RUNNER" "R374_W14_STOPPED" 1
form_pin "$RUNNER" "R374_FORM_PROBE_RC" 1
form_pin "$RUNNER" "R374_RUNNER_BEGIN" 1
form_pin "$RUNNER" "vllm-arc:v0.30.0-b70-p74e" 1
form_pin "$RUNNER" "r262_w14_restore.sh" 2
form_pin "$RUNNER" "timeout 600" 3
echo "R374_FORM_OK (28 pins at exact counts -- the r363b byte-form law)"

# ---- the ship (scp in its own call) ----
scp "$PROBE" "$RIG:/root/build/r374_mxqsa_form_probe.py"
scp "$RUNNER" "$RIG:/root/build/r374_mxqsa_form_run.sh"

# ---- the verify (separate ssh calls): both remote md5s must hold ----
REMOTE_PROBE_MD5=$(ssh "$RIG" 'md5sum /root/build/r374_mxqsa_form_probe.py' | cut -d' ' -f1)
if [ "$REMOTE_PROBE_MD5" != "$PROBE_MD5" ]; then
  echo "R374_SHIP_VERIFY: FAIL (remote probe md5=$REMOTE_PROBE_MD5 local=$PROBE_MD5)"
  exit 1
fi
echo "R374_PROBE_SHIPPED (md5-verified $PROBE_MD5)"
REMOTE_RUNNER_MD5=$(ssh "$RIG" 'md5sum /root/build/r374_mxqsa_form_run.sh' | cut -d' ' -f1)
if [ "$REMOTE_RUNNER_MD5" != "$RUNNER_MD5" ]; then
  echo "R374_SHIP_VERIFY: FAIL (remote runner md5=$REMOTE_RUNNER_MD5 local=$RUNNER_MD5)"
  exit 1
fi
echo "R374_RUNNER_SHIPPED (md5-verified $RUNNER_MD5)"
echo "R374_SHIP_OK $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "R374_NEXT: separate ssh call -- nohup setsid bash /root/build/r374_mxqsa_form_run.sh > /root/build/logs/r374_form_launch.log 2>&1 & then poll R374_FORM_RUNNER_VERDICT"
