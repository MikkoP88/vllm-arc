#!/bin/bash
# r385b2_parent_capture.sh -- the P7.7 spec+graph survey follow-up RUN 2
# (the r382-class honest instrument-convergence record: run 1 RED on its
# own instrument -- the [ >100 lines ] threshold assumed for
# autoregressive/cudagraph_utils.py while the pinned wheel's file is a
# 71-line THIN SUBCLASS whose parent CudaGraphManager in
# vllm/v1/worker/gpu/cudagraph_utils.py holds the actual machinery;
# every run-1 capture SUCCEEDED and stays banked verbatim -- caller_grep,
# caller_file, cudagraph_utils, config_compilation -- this run captures
# the PARENT + re-runs the gates at honest thresholds; read-only: NO
# GPU, NO serve, W14 untouched, docker-run cat only, the r379 law).
set -uo pipefail

IMG=vllm-arc:v0.30.0-b70-p74i
BANK=/root/build/p77_r385_graphsurvey
SP=/opt/venv/lib/python3.12/site-packages

mkdir -p "$BANK"
echo "R385B2_START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
# the honest run-1 record, verbatim in the bank:
cat > "$BANK/followup_run1_red.txt" <<'EOF'
R385B_RUN1_RED (2026-12-08T11:27:56Z, GATE_FAIL=1):
  R385B_CUDAGRAPH_UTILS_MISSING -- the [ -gt 100 ] instrument threshold
  tripped on a SUCCESSFUL 71-line capture: the pinned wheel's
  autoregressive/cudagraph_utils.py is a THIN SUBCLASS
  (SpeculatorCudaGraphManager(CudaGraphManager) -- capture() builds fresh
  dummy inputs per warmup/capture pass via prepare_inputs_to_capture,
  then super().capture(); the parent class in
  vllm/v1/worker/gpu/cudagraph_utils.py holds the machinery:
  use_breakable_cg, run_fullgraph, captured_token_counts, the mode
  branches). Every run-1 capture banked verbatim:
    caller_grep.txt (6 sites: model_runner.py:742 the init_cudagraph_manager
      CALLER + :1045 speculator.capture() + the 4 other speculator
      definitions), caller_file.txt (model_runner.py 2345 lines),
    cudagraph_utils.txt (71 lines, the subclass),
    config_compilation.txt (1599 lines, CUDAGraphMode :53,
      FULL_DECODE_ONLY=(FULL,NONE) :62, decode_mode() :65).
  The gates after the threshold never ran (honest cascade). Run 2 = the
  corrected instrument + the parent capture.
EOF
echo "R385B2_RUN1_RED_RECORDED"

R() { docker run --rm --entrypoint /bin/bash "$IMG" -c "$1"; }

# --- the PARENT machinery: CudaGraphManager -------------------------------
R "cat $SP/vllm/v1/worker/gpu/cudagraph_utils.py" \
  > "$BANK/cudagraph_utils_parent.txt" 2>"$BANK/cudagraph_utils_parent.err"
PUN=$(grep -c "" "$BANK/cudagraph_utils_parent.txt" || true)
echo "R385B2_T1_PARENT lines=$PUN"
grep -n "class CudaGraphManager\|def capture\|def run_fullgraph\|def run_pw_graph\|use_breakable_cg\|def captured_token_counts\|CUDAGraphMode.NONE\|def __init__" \
  "$BANK/cudagraph_utils_parent.txt" | sed 's/^/R385B2_T1_PARENT_LINE /' | head -30

# the caller regions (boot-order capture points, from the banked caller_file):
sed -n '695,750p' "$BANK/caller_file.txt" > "$BANK/caller_region_init.txt"
sed -n '1000,1050p' "$BANK/caller_file.txt" > "$BANK/caller_region_capture.txt"
grep -c "" "$BANK/caller_region_init.txt" > /dev/null 2>&1
echo "R385B2_T1_CALLER_REGIONS_BANKED"

# the enum region (the mode tuple semantics):
sed -n '50,90p' "$BANK/config_compilation.txt" > "$BANK/cudagraph_mode_enum.txt"
echo "R385B2_T1_ENUM_REGION_BANKED"

# --- the gates: honest instruments -----------------------------------------
[ "$PUN" -gt 100 ] || { echo "R385B2_PARENT_MISSING (parent capture empty)"; exit 1; }
grep -q "class CudaGraphManager" "$BANK/cudagraph_utils_parent.txt" \
  || { echo "R385B2_PARENT_CLASS_MISSING"; exit 1; }
echo "R385B2_PARENT_CLASS_OK (the machinery home)"
grep -q "use_breakable_cg" "$BANK/cudagraph_utils_parent.txt" \
  || { echo "R385B2_BREAKABLE_MISSING"; exit 1; }
echo "R385B2_BREAKABLE_OK"
grep -q "def run_fullgraph" "$BANK/cudagraph_utils_parent.txt" \
  || { echo "R385B2_RUNFULLGRAPH_MISSING (the fused-loop replay entry)"; exit 1; }
echo "R385B2_RUNFULLGRAPH_OK"
# the run-1 captures re-verified (the honest cascade re-run):
CUN=$(grep -c "" "$BANK/cudagraph_utils.txt" || true)
[ "$CUN" -ge 70 ] || { echo "R385B2_RUN1_CAPTURE_LOST (cudagraph_utils.txt)"; exit 1; }
grep -q "class SpeculatorCudaGraphManager" "$BANK/cudagraph_utils.txt" \
  || { echo "R385B2_RUN1_SUBCLASS_LOST"; exit 1; }
echo "R385B2_RUN1_CAPTURES_OK (subclass $CUN lines, the coercion-patch target)"
CCN=$(grep -c "" "$BANK/config_compilation.txt" || true)
[ "$CCN" -gt 100 ] || { echo "R385B2_RUN1_CC_LOST"; exit 1; }
grep -q "def decode_mode" "$BANK/config_compilation.txt" \
  || { echo "R385B2_DECODE_MODE_MISSING"; exit 1; }
echo "R385B2_DECODE_MODE_OK"
grep -q "FULL_DECODE_ONLY = (FULL, NONE)" "$BANK/config_compilation.txt" \
  || { echo "R385B2_ENUM_TUPLE_MISSING (the r26 mode_in semantic)"; exit 1; }
echo "R385B2_ENUM_TUPLE_OK"
CFN=$(grep -c "" "$BANK/caller_file.txt" || true)
grep -q "self.speculator.init_cudagraph_manager(cudagraph_mode)" "$BANK/caller_file.txt" \
  || { echo "R385B2_CALLER_SITE_MISSING"; exit 1; }
echo "R385B2_CALLER_SITE_OK (model_runner.py:742, $CFN lines banked)"
echo "R385B2_FOLLOWUP2_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
