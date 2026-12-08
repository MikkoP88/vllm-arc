#!/bin/bash
# r385b_graph_survey_followup.sh -- the P7.7 spec+graph survey FOLLOW-UP
# (appends to the SAME r385 bank /root/build/p77_r385_graphsurvey/; the
# r382-class read-only research vehicle: NO GPU, NO serve, W14 untouched,
# docker-run cat only, zero python execution -- immune to the arc image's
# .pth torch auto-import, the r379 law).
#
# THE GAP (named at the r385 read): the first pass captured speculator.py
# + qsa_cache.py + the graph-flag files, but NOT
#   (a) cudagraph_utils.py -- SpeculatorCudaGraphManager: the class the
#       fork's speculator_full_capture.py coercion patch WRAPS (the
#       defect-a law: PIECEWISE-family draft capture boot-crashes on XPU
#       command graphs), and the machinery the W13B relaunch closure
#       composes with inside ONE fused FULL graph (use_breakable_cg,
#       capture(), run_fullgraph, what mode=NONE does -- the eager
#       fused-loop cell's no-op question);
#   (b) config/compilation.py -- the CUDAGraphMode enum + decode_mode():
#       the exact semantics behind the r26-banked bytes (mode_in=
#       FULL_DECODE_ONLY -> prefill manager captured [5..320] + decode
#       manager captured [1..64]x27 on the dense lane);
#   (c) the init_cudagraph_manager CALLER site -- who passes mode_in and
#       under what condition the speculator capture() is invoked (the
#       cell-C boot-order capture point).
# Every discovered value RECORDED, never pre-judged (the discovery-census
# law); the gates gate the instruments only.
set -uo pipefail

IMG=vllm-arc:v0.30.0-b70-p74i
BANK=/root/build/p77_r385_graphsurvey
SP=/opt/venv/lib/python3.12/site-packages

mkdir -p "$BANK"
echo "R385B_START $(date -u +%Y-%m-%dT%H:%M:%SZ)"

R() { docker run --rm --entrypoint /bin/bash "$IMG" -c "$1"; }

# --- (c) locate the caller of init_cudagraph_manager + speculator.capture --
R "grep -rn 'init_cudagraph_manager' $SP/vllm --include='*.py' 2>/dev/null" \
  > "$BANK/caller_grep.txt"
CGN=$(grep -c "" "$BANK/caller_grep.txt" || true)
echo "R385B_T0_CALLER_SITES $CGN"
sed 's/^/R385B_T0_CALLER_LINE /' "$BANK/caller_grep.txt" | head -10

# the caller FILE (every file that CALLS it -- speculator.py defines it):
# capture the first non-definition site whole.
CALLER_FILE=$(grep -v "def init_cudagraph_manager" "$BANK/caller_grep.txt" \
  | grep -v "autoregressive/speculator.py" | head -1 | cut -d: -f1)
echo "R385B_T0_CALLER_FILE $CALLER_FILE"
if [ -n "$CALLER_FILE" ]; then
  REL=${CALLER_FILE#"$SP"/}
  R "cat $CALLER_FILE" > "$BANK/caller_file.txt" 2>"$BANK/caller_file.err"
  CFN=$(grep -c "" "$BANK/caller_file.txt" || true)
  echo "R385B_T1_CALLER_CAPTURE lines=$CFN rel=$REL"
  grep -n "init_cudagraph_manager\|\.capture(\|Capturing model for speculator\|cudagraph_mode" \
    "$BANK/caller_file.txt" | sed 's/^/R385B_T0_CALLER_CTX /' | head -25
fi

# --- (a) the SpeculatorCudaGraphManager source ----------------------------
R "cat $SP/vllm/v1/worker/gpu/spec_decode/autoregressive/cudagraph_utils.py" \
  > "$BANK/cudagraph_utils.txt" 2>"$BANK/cudagraph_utils.err"
CUN=$(grep -c "" "$BANK/cudagraph_utils.txt" || true)
echo "R385B_T1_CUDAGRAPH_UTILS lines=$CUN"
grep -n "class \|def \|use_breakable_cg\|CUDAGraphMode\|NONE" \
  "$BANK/cudagraph_utils.txt" | sed 's/^/R385B_T1_CU_LINE /' | head -50

# --- (b) the CUDAGraphMode enum + decode_mode ------------------------------
R "cat $SP/vllm/config/compilation.py" \
  > "$BANK/config_compilation.txt" 2>"$BANK/config_compilation.err"
CCN=$(grep -c "" "$BANK/config_compilation.txt" || true)
echo "R385B_T1_CONFIG_COMPILATION lines=$CCN"
grep -n "class CUDAGraphMode\|def decode_mode\|FULL_DECODE_ONLY\|= \"" \
  "$BANK/config_compilation.txt" | sed 's/^/R385B_T1_CC_LINE /' | head -30

# --- the gates: the instruments only ---------------------------------------
[ "$CUN" -gt 100 ] || { echo "R385B_CUDAGRAPH_UTILS_MISSING (the capture is empty -- image layout changed)"; exit 1; }
grep -q "class SpeculatorCudaGraphManager" "$BANK/cudagraph_utils.txt" \
  || { echo "R385B_MANAGER_CLASS_MISSING (the fork's coercion patch target absent on this wheel)"; exit 1; }
echo "R385B_MANAGER_CLASS_OK (speculator_full_capture.py wraps exactly this class)"
grep -q "use_breakable_cg" "$BANK/cudagraph_utils.txt" \
  || { echo "R385B_BREAKABLE_SYMBOL_MISSING"; exit 1; }
echo "R385B_BREAKABLE_SYMBOL_OK"
[ "$CCN" -gt 100 ] || { echo "R385B_CONFIG_COMPILATION_MISSING"; exit 1; }
grep -q "def decode_mode" "$BANK/config_compilation.txt" \
  || { echo "R385B_DECODE_MODE_MISSING (the enum method the speculator :133 branch keys on)"; exit 1; }
echo "R385B_DECODE_MODE_OK"
[ "$CGN" -ge 1 ] || { echo "R385B_CALLER_UNLOCATED"; exit 1; }
echo "R385B_FOLLOWUP_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
