#!/bin/bash
# r385b3_cgsupport_probe.sh -- the P7.7 spec+graph survey FOLLOW-UP 3
# (appends to the SAME r385 bank; read-only: NO GPU, NO serve, W14
# untouched, docker-run grep/cat only, the r379 law).
#
# THE LAST LOAD-BEARING UNKNOWN (named at the run-2 read): model_runner.py
#   :705 cudagraph_mode = ...resolve_cudagraph_mode_and_sizes(
#        attn_cg_support.min_cg_support, attn_cg_support.min_cg_attn_backend, ...)
# -- the TARGET's resolved mode is GATED on the attention backends' declared
# cudagraph support, and the cell-C law (run-2 finding: needs_capture()==False
# -> the capture block returns 0 -> speculator.capture() never runs) makes
# that resolution the ALL-OR-NOTHING gate for the whole spec+graph posture.
# The r383 spec leg never exercised it (graphs off -> NONE by env). This
# probe records WHAT THE QSA BACKEND DECLARES on the pinned wheel:
#   (a) the attn_cg_support builder (how min_cg_support is derived),
#   (b) the declaration surface per attention backend class,
#   (c) the QWEN4_EXP_EXP_QSA_STATE backend's own value (the r383 banked
#       backend name -- the fallback warning named it).
# Every discovered value RECORDED, never pre-judged; gates gate instruments.
set -uo pipefail

IMG=vllm-arc:v0.30.0-b70-p74i
BANK=/root/build/p77_r385_graphsurvey
SP=/opt/venv/lib/python3.12/site-packages

mkdir -p "$BANK"
echo "R385B3_START $(date -u +%Y-%m-%dT%H:%M:%SZ)"

R() { docker run --rm --entrypoint /bin/bash "$IMG" -c "$1"; }

# (a) the attn_cg_support builder site in the banked caller file:
grep -n "attn_cg_support\|min_cg_support\|CUDAGraphSupport\|cg_support" \
  "$BANK/caller_file.txt" | sed 's/^/R385B3_T0_CALLER_CGSUP /' | head -20

# (b) the declaration surface: which classmethod/attr every backend uses
R "grep -rn 'def .*cudagraph\|cg_support\|CUDAGraphSupport' $SP/vllm/v1/worker/gpu/model_runner.py $SP/vllm/v1/attention/ --include='*.py' 2>/dev/null | head -40" \
  > "$BANK/cgsupport_grep.txt"
CGS=$(grep -c "" "$BANK/cgsupport_grep.txt" || true)
echo "R385B3_T0_CGSUPPORT_GREP $CGS"
sed 's/^/R385B3_T0_CGSUP_LINE /' "$BANK/cgsupport_grep.txt" | head -40

# the CUDAGraphSupport definition file (capture whole):
DEFFILE=$(grep -o "$SP[^:]*" "$BANK/cgsupport_grep.txt" | sort -u | head -20)
echo "R385B3_T0_DEF_FILES:"; echo "$DEFFILE" | sed 's/^/  /'

# (c) the QSA backend's declaration: find the backend that registered
# QWEN4_EXP_EXP_QSA_STATE (the r383 fallback-warning name) + its support.
R "grep -rln 'QWEN4_EXP_EXP_QSA_STATE' $SP/vllm --include='*.py' 2>/dev/null" \
  > "$BANK/qsa_state_sites.txt"
QSS=$(grep -c "" "$BANK/qsa_state_sites.txt" || true)
echo "R385B3_T0_QSA_STATE_SITES $QSS"
sed 's/^/R385B3_T0_QSA_STATE_FILE /' "$BANK/qsa_state_sites.txt"
i=0
while IFS= read -r f; do
  [ -n "$f" ] || continue
  i=$((i + 1))
  name=$(echo "$f" | sed "s|$SP/||; s|/|_|g; s|\.py$||" | cut -c1-55)
  R "grep -n 'QWEN4_EXP_EXP_QSA_STATE\|cudagraph\|cg_support\|class ' '$f'" \
    > "$BANK/qs_${name}.txt" 2>/dev/null
  n=$(grep -c "" "$BANK/qs_${name}.txt" || true)
  echo "R385B3_T1_QSA_FILE $i path=$f lines=$n bank=qs_${name}.txt"
done < "$BANK/qsa_state_sites.txt"

# --- the gates: the instruments only ---------------------------------------
[ "$CGS" -ge 1 ] || { echo "R385B3_CGSUPPORT_UNLOCATED (no declaration surface found)"; exit 1; }
[ "$QSS" -ge 1 ] || { echo "R385B3_QSA_STATE_UNLOCATED (the r383 backend name absent from the wheel)"; exit 1; }
echo "R385B3_SURVEY_INSTRUMENTS_OK"
echo "R385B3_FOLLOWUP3_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
