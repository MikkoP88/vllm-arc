#!/bin/bash
# r387b_followup_run.sh -- the P7.7b LMCache interop survey FOLLOW-UP (the
# r385 follow-up class: pure docker-run cat/grep reads, zero python
# execution, NO GPU, NO serve, W14 untouched; the run-1/run-2 record
# preserved verbatim -- this probe answers the questions the main survey
# OPENED, never re-derives what it already banked).
#
# THE OPENED QUESTIONS (every capture point named BEFORE this probe):
#   Q8  the mamba MambaSpec construction args for BOTH classes -- the GDN
#       layers and the PLE short_conv layer (amd/model.py :786-800 and
#       :1054-1090, the nvidia twin :816-830/:1085-1095) -- the PLE
#       page_size_bytes vs the GDN page_size_bytes: the kit's mamba
#       merge RAISES on differing geometry (vllm_v1_adapter.py :1350),
#       so the construction bytes decide whether the P7.7b boot can
#       ever reach the register walk.
#   Q9  the align-mode grouping: kv_cache_utils.py :762 (the
#       mamba_cache_mode != "align" branch) + the interface.py :933/:957
#       alignment sites (the r383-banked boot lines) -- whether 'align'
#       merges the GDN + PLE groups into ONE page geometry (the padding
#       message names ONE mamba page size).
#   Q10 the factory.py SOURCE (run 2's HMA capture took the .pyc -- an
#       instrument defect, the .txt is binary noise): the :55-56 gate +
#       the supports_hma_config body :131.
#   Q11 the lmcache 0.5.6 mamba surface: kv_layer_groups.py (the file
#       run 2 located but never captured) + the mamba_pool_ratio
#       consumption sites in the installed wheel.
#   Q12 the register-input census for the qwen4 group list: the
#       gpu_model_runner.py :7474 region (what dict reaches the
#       connector -- the dense-lane record was 17 attn tensors).
set -uo pipefail

IMG=vllm-arc:v0.30.0-b70-p74i
BANK=/root/build/p77_r387_lmcsurvey
SP=/opt/venv/lib/python3.12/site-packages

echo "R387B_START $(date -u +%Y-%m-%dT%H:%M:%SZ)"

R() { docker run --rm --entrypoint /bin/bash "$IMG" -c "$1"; }

# --- Q8: the MambaSpec construction args (both files, both regions) --------
R "sed -n '780,810p' $SP/vllm/models/qwen4_exp/amd/model.py" \
  > "$BANK/fu_amd_model_mamba_1.txt" 2>"$BANK/fu_amd_model_mamba_1.err"
M1=$(grep -c "" "$BANK/fu_amd_model_mamba_1.txt" || true)
echo "R387B_Q8_AMD_MAMBA_1_LINES $M1"
R "sed -n '1045,1105p' $SP/vllm/models/qwen4_exp/amd/model.py" \
  > "$BANK/fu_amd_model_mamba_2.txt" 2>"$BANK/fu_amd_model_mamba_2.err"
M2=$(grep -c "" "$BANK/fu_amd_model_mamba_2.txt" || true)
echo "R387B_Q8_AMD_MAMBA_2_LINES $M2"
R "sed -n '810,840p' $SP/vllm/models/qwen4_exp/nvidia/model.py" \
  > "$BANK/fu_nv_model_mamba_1.txt" 2>"$BANK/fu_nv_model_mamba_1.err"
M3=$(grep -c "" "$BANK/fu_nv_model_mamba_1.txt" || true)
echo "R387B_Q8_NV_MAMBA_1_LINES $M3"
# the construction lines, recorded verbosely
grep -n "MambaSpec(\|page_size_bytes\|block_size\|short_conv\|state_size\|tokens_per_state\|mamba_cache_mode" \
  "$BANK/fu_amd_model_mamba_1.txt" "$BANK/fu_amd_model_mamba_2.txt" 2>/dev/null \
  | sed 's/^/R387B_Q8_CONSTRUCT /' | head -40
# the full MambaSpec signature + the page_size_bytes property
R "sed -n '993,1060p' $SP/vllm/v1/kv_cache_interface.py" \
  > "$BANK/fu_mamba_spec_class.txt" 2>"$BANK/fu_mamba_spec_class.err"
MS=$(grep -c "" "$BANK/fu_mamba_spec_class.txt" || true)
echo "R387B_Q8_MAMBA_SPEC_CLASS_LINES $MS"
grep -n "def page_size_bytes\|tokens_per_state\|state_size\|num_heads\|head_dim\|dtype" \
  "$BANK/fu_mamba_spec_class.txt" 2>/dev/null | sed 's/^/R387B_Q8_SPEC_FIELD /' | head -20
echo "R387B_Q8_DONE"

# --- Q9: the align-mode grouping + the alignment sites ---------------------
R "sed -n '750,800p' $SP/vllm/v1/core/kv_cache_utils.py" \
  > "$BANK/fu_align_branch.txt" 2>"$BANK/fu_align_branch.err"
AB=$(grep -c "" "$BANK/fu_align_branch.txt" || true)
echo "R387B_Q9_ALIGN_BRANCH_LINES $AB"
grep -n "align\|MambaSpec\|page_size" "$BANK/fu_align_branch.txt" 2>/dev/null \
  | sed 's/^/R387B_Q9_ALIGN_LINE /' | head -25
R "sed -n '925,975p' $SP/vllm/v1/kv_cache_interface.py" \
  > "$BANK/fu_interface_align.txt" 2>"$BANK/fu_interface_align.err"
IA=$(grep -c "" "$BANK/fu_interface_align.txt" || true)
echo "R387B_Q9_INTERFACE_ALIGN_LINES $IA"
grep -n "mamba\|attention\|page\|padding\|block size\|align" "$BANK/fu_interface_align.txt" 2>/dev/null \
  | sed 's/^/R387B_Q9_INTERFACE_LINE /' | head -25
echo "R387B_Q9_DONE"

# --- Q10: the factory.py SOURCE (the .pyc-capture defect repaired) ---------
R "cat $SP/vllm/distributed/kv_transfer/kv_connector/factory.py" \
  > "$BANK/factory_source.txt" 2>"$BANK/factory_source.err"
FS=$(grep -c "" "$BANK/factory_source.txt" || true)
echo "R387B_Q10_FACTORY_LINES $FS"
grep -n "hma_enabled\|supports_hma_config\|ValueError\|disable_hybrid" "$BANK/factory_source.txt" 2>/dev/null \
  | sed 's/^/R387B_Q10_FACTORY_LINE /' | head -20
R "sed -n '125,175p' $SP/vllm/distributed/kv_transfer/kv_connector/factory.py" \
  > "$BANK/factory_hma_body.txt" 2>/dev/null
grep -n "def supports_hma_config\|return\|connector_name\|LMCache" "$BANK/factory_hma_body.txt" 2>/dev/null \
  | sed 's/^/R387B_Q10_HMA_BODY /' | head -20
echo "R387B_Q10_DONE"

# --- Q11: the lmcache 0.5.6 mamba surface -----------------------------------
R "cat $SP/lmcache/v1/kv_layer_groups.py" \
  > "$BANK/lmc_kv_layer_groups.txt" 2>"$BANK/lmc_kv_layer_groups.err"
KL=$(grep -c "" "$BANK/lmc_kv_layer_groups.txt" || true)
echo "R387B_Q11_KV_LAYER_GROUPS_LINES $KL"
grep -n "mamba\|Mamba\|pool_ratio" "$BANK/lmc_kv_layer_groups.txt" 2>/dev/null \
  | sed 's/^/R387B_Q11_KLG_LINE /' | head -25
R "grep -rn 'mamba_pool_ratio' $SP/lmcache/ 2>/dev/null | head -10" \
  > "$BANK/lmc_pool_ratio_sites.txt" 2>/dev/null
sed 's/^/R387B_Q11_POOL_RATIO_SITE /' "$BANK/lmc_pool_ratio_sites.txt"
echo "R387B_Q11_DONE"

# --- Q12: the register-input census (the :7474 region) ----------------------
R "sed -n '7450,7490p' $SP/vllm/v1/worker/gpu_model_runner.py" \
  > "$BANK/fu_register_region.txt" 2>"$BANK/fu_register_region.err"
RR=$(grep -c "" "$BANK/fu_register_region.txt" || true)
echo "R387B_Q12_REGISTER_REGION_LINES $RR"
grep -n "register_kv_caches\|kv_caches\|initialize_kv_caches" "$BANK/fu_register_region.txt" 2>/dev/null \
  | sed 's/^/R387B_Q12_REGISTER_LINE /' | head -15
# the kv_caches dict assembly upstream (what tensor names reach register)
R "grep -n 'kv_caches\[' $SP/vllm/v1/worker/gpu_model_runner.py 2>/dev/null | head -15" \
  > "$BANK/fu_kv_dict_sites.txt" 2>/dev/null
sed 's/^/R387B_Q12_KV_DICT_SITE /' "$BANK/fu_kv_dict_sites.txt"
echo "R387B_Q12_DONE"

# --- the gates: the instruments only ---------------------------------------
GATE_FAIL=0
for f in fu_amd_model_mamba_1 fu_amd_model_mamba_2 fu_nv_model_mamba_1 fu_mamba_spec_class; do
  n=$(grep -c "" "$BANK/$f.txt" 2>/dev/null || true)
  [ "$n" -ge 20 ] || { echo "R387B_GATE_FAIL ${f} (lines=$n)"; GATE_FAIL=$((GATE_FAIL+1)); }
done
ABN=$(grep -c "" "$BANK/fu_align_branch.txt" 2>/dev/null || true)
[ "$ABN" -ge 30 ] || { echo "R387B_GATE_FAIL ALIGN_BRANCH (lines=$ABN)"; GATE_FAIL=$((GATE_FAIL+1)); }
IAN=$(grep -c "" "$BANK/fu_interface_align.txt" 2>/dev/null || true)
[ "$IAN" -ge 30 ] || { echo "R387B_GATE_FAIL INTERFACE_ALIGN (lines=$IAN)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "$FS" -gt 100 ] || { echo "R387B_GATE_FAIL FACTORY_SOURCE (lines=$FS)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "supports_hma_config" "$BANK/factory_source.txt" 2>/dev/null \
  || { echo "R387B_GATE_FAIL FACTORY_HMA_SYMBOL"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "$KL" -gt 50 ] || { echo "R387B_GATE_FAIL KV_LAYER_GROUPS (lines=$KL)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "$RR" -ge 20 ] || { echo "R387B_GATE_FAIL REGISTER_REGION (lines=$RR)"; GATE_FAIL=$((GATE_FAIL+1)); }

if [ "$GATE_FAIL" -ne 0 ]; then
  echo "R387B_FOLLOWUP RED GATE_FAIL=$GATE_FAIL"
  exit 1
fi
echo "R387B_FOLLOWUP_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) LEG_RC=0"
