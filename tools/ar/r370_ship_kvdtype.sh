#!/usr/bin/env bash
# r370_ship_kvdtype.sh -- ship the P7.6 KV-DTYPE A/B runner to the rig.
#
# WHAT SHIPS (md5-verified in SEPARATE ssh calls -- the ssh-ship-race
# law): ONLY tools/ar/r370_kvdtype_ab.sh. The p74d champion image is
# UNCHANGED on the rig (the r369 build), and the serve script is the
# UNCHANGED r368 build (6d048b02cf17ea615e0c6a685b1447a0) -- the KV
# dtype is the serve arg ARC_KVDTYPE (the exec block's
# --kv-cache-dtype), already family-neutral in the script; the ship
# VERIFIES the rig's serve copy in place instead of re-shipping it.
#
# The P7.6 rung (plan line 17010): the fp8 KV posture that every qwen4
# bank since r367 resolves gets its OWN recorded-value gates (the
# EngineCore kv_cache_dtype echo, the cache.py fp8 store line, the
# mamba state dtype + align lines, the KV pool regression band), plus
# the bf16 comparison cell (ARC_KVDTYPE=auto) whose two outcomes are
# both measurements: FIT (the capacity ratio + the temp-0 A/B record)
# or REFUSED_CAPACITY (the fp8 necessity proven by the engine's own
# refusal). The lane's dtype decisions (the fp8-indexer port, the
# nvfp4 KV lane) close on this evidence in the bank's
# findings_p76.txt with recorded arithmetic + reopening conditions.
#
# Local FORM preflight (the r363b law -- byte-form keys, exact counts
# pinned against the runner bytes; a drifted count = the runner is not
# the designed leg):
#   R370_KVDTYPE_VERDICT      x2   (GREEN + RED verdict lines)
#   R370_KVD_ECHO_OK          x2   (fail-echo + pass-echo)
#   R370_KV_POOL_OK           x2   (fail-echo + pass-echo)
#   R370_CELLB_REFUSED_CAPACITY x1 (the measured-refusal echo)
#   R370_MAMBA_DTYPE_OK       x2   (fail-echo + pass-echo)
#   R370_W14_STOPPED          x1   (the one W14 stop -- two cells, one stop)
#   kvdtype=auto              x5   (BEGIN echo + the two boot gates + pass-echo + fail-echo)
#   kv_cache_dtype=fp8_e4m3   x6   (the champion greps across header + gates)
#   PROMPT_FULL               x3   (the battery comment + the python print + the compare grep)
#
# Rig address from the caller's environment (law 8: never in-tree).
# Launch in a SEPARATE ssh call AFTER this ship:
#   ssh rig: mkdir -p /root/build/p76_r370_kvdtype
#   ssh rig: nohup setsid bash /root/build/r370_kvdtype_ab.sh \
#     > /root/build/p76_r370_kvdtype/leg.log 2>&1 &
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
RUNNER=$REPO/tools/ar/r370_kvdtype_ab.sh
LEG_MD5=$(md5sum "$RUNNER" | cut -d' ' -f1)
SERVE_MD5=6d048b02cf17ea615e0c6a685b1447a0   # the UNCHANGED r368 build -- verified on the rig, never re-shipped

echo "R370_SHIP_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) runner_md5=$LEG_MD5 serve_md5(want on rig)=$SERVE_MD5"

# ---- the dirty-tree refusal: ship only committed-clean tracked bytes
# (new untracked tools are lawful; tracked-modified files are not) ----
if ! git -C "$REPO" diff --quiet HEAD; then
  echo "R370_SHIP_REFUSED (tracked-modified files in the tree -- bank or revert first; this ship must be byte-accountable)"
  exit 1
fi

# ---- local gates: bash -n + the FORM pins (exact counts) ----
bash -n "$RUNNER" || { echo "R370_SHIP_REFUSED (bash -n failed on the runner)"; exit 1; }
form_pin() {  # $1 = string $2 = want count
  local got
  got=$(grep -c -F "$1" "$RUNNER" || true)
  got=${got:-0}
  if [ "$got" != "$2" ]; then
    echo "R370_SHIP_REFUSED (FORM pin '$1' count=$got want=$2 -- the runner is not the designed leg)"
    exit 1
  fi
  echo "R370_FORM_PIN_OK '$1' x$got"
}
form_pin "R370_KVDTYPE_VERDICT" 2
form_pin "R370_KVD_ECHO_OK" 2
form_pin "R370_KV_POOL_OK" 2
form_pin "R370_CELLB_REFUSED_CAPACITY" 1
form_pin "R370_MAMBA_DTYPE_OK" 2
form_pin "R370_W14_STOPPED" 1
form_pin "kvdtype=auto" 5
form_pin "kv_cache_dtype=fp8_e4m3" 6
form_pin "PROMPT_FULL" 3
echo "R370_FORM_OK (9 pins at exact counts -- the r363b byte-form law)"

# ---- the ship (scp in its own call) ----
scp "$RUNNER" "$RIG:/root/build/r370_kvdtype_ab.sh"

# ---- the verify (separate ssh call): the runner md5 + the rig's
# serve script must BOTH hold (the ship's two-way md5) ----
REMOTE_MD5=$(ssh "$RIG" 'md5sum /root/build/r370_kvdtype_ab.sh' | cut -d' ' -f1)
if [ "$REMOTE_MD5" != "$LEG_MD5" ]; then
  echo "R370_SHIP_VERIFY: FAIL (remote runner md5=$REMOTE_MD5 local=$LEG_MD5)"
  exit 1
fi
echo "R370_RUNNER_SHIPPED (md5-verified $LEG_MD5)"
RIG_SERVE_MD5=$(ssh "$RIG" 'md5sum /root/build/serve_arc_b70.sh' | cut -d' ' -f1)
if [ "$RIG_SERVE_MD5" != "$SERVE_MD5" ]; then
  echo "R370_SHIP_VERIFY: FAIL (rig serve script md5=$RIG_SERVE_MD5 want=$SERVE_MD5 -- the UNCHANGED r368 build; do not ship a serve change under this leg)"
  exit 1
fi
echo "R370_SERVE_UNCHANGED_OK (the rig's serve_arc_b70.sh = $SERVE_MD5, the r368 build -- verified in place)"
echo "R370_SHIP_OK $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "R370_NEXT: separate ssh calls -- (1) mkdir -p /root/build/p76_r370_kvdtype  (2) nohup setsid bash /root/build/r370_kvdtype_ab.sh > /root/build/p76_r370_kvdtype/leg.log 2>&1 &"
