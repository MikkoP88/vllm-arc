#!/bin/bash
# r387_lmcache_survey_run.sh -- the P7.7b LMCache interop pre-leg survey
# (the r382/r385 read-only research class: NO GPU allocation, NO serve, NO
# engine boot, W14 untouched -- pure image-file reads via docker-run cat,
# immune to the arc image's .pth torch auto-import class, the r379 law).
#
# THE LANE (the r386 record's NEXT): P7.7b LMCache interop on the qwen4
# spec+graph posture. The dense lane certified the trio (qwen3.8-fp8 at
# TP2, ARC_GRAPH=1 ARC_SPEC=3 ARC_LMC=1 -- the p635 bank) through the
# fork kit: the hybrid FA-XPU interleaved pool -> the 5-D (NB,BS,1,TWO,
# kvdim) view -> NL_X_NB_BS_NH_TWO_HS (lmc_kvfmt_detector) + the
# torch-baseline transfer overlay (lmc_twohs_transfer) + the mamba
# raw-storage view with dtype-true boundary bytes (v136b) + the uniform-
# KV-row gate (P628, fail-loud at register_kv_caches). The gemma4 lane
# REFUSED structurally (two head SIZES -> mixed rows); the kit memory
# says uniform-HS hybrids (qwen3.8) pass. qwen4-35b-a3b is the SAME
# 3xGDN:1xQSA family as qwen3.8 -- but the P7 legs never booted it with
# ARC_LMC=1 (every P7 leg ran ARC_LMC=0), so nothing is proven for the
# qwen4 group census under LMC. This survey derives the design from the
# pinned wheel + the staged checkpoint BEFORE any GPU spend.
#
# THE SURVEY QUESTIONS (every capture point named BEFORE the leg; the
# end-to-end telemetry law):
#   Q1  the installed LMCache surface on p74i: the lmcache wheel version
#       + the installed kit bytes md5-verified against the fork tree
#       (the kit last changed at r253, pre-p74i -- byte-identity is the
#       expectation, never assumed).
#   Q2  the wheel's hybrid KV group assembly for the qwen4 target: the
#       group census code (kv_cache_utils), the spec classes per group,
#       the :2206 draft-group warning region (what the r383-banked
#       warning means for the group list the connector sees).
#   Q3  the QSA attention layers' KV spec class (Full vs Sliding, the
#       window size) + the idx cache's spec class (the r373-banked
#       MLAAttentionSpec fact re-proven at the publish site) -- the
#       kit's register walk classifies MambaSpec->mamba engine and
#       Full/Sliding->attn names, so the class census decides what the
#       store covers and whether the uniform-row gate can ever see a
#       second row width.
#   Q4  the factory HMA refusal: supports_hma_config (what the engine
#       checks at connector construction -- the wheel-proven anchor the
#       fork's lmc_mx_boot_gate mirrors).
#   Q5  the mamba engine surface in the lmcache wheel: the
#       mamba_pool_ratio semantics + the state page geometry the kit's
#       mamba branch consumes (the chunk-size forcing target).
#   Q6  the register input path: where the wheel's model_runner assembles
#       the kv_caches dict the connector's register_kv_caches receives
#       (the group tensor names -- the dense-lane record: 17 attn
#       tensors for qwen3.8's 17 QSA layers; the qwen4 census derives
#       the expected count here).
#   Q7  the staged checkpoint's own layer census: config.json
#       layer_types + num_hidden_layers (the r384 pin: 40) -- the attn
#       layer list derivation (the register-count expectation).
#
# All captures are docker-run cat / grep (zero python execution) + host
# file reads (the model dir config). Every discovered value RECORDED,
# never pre-judged (the discovery-census law); the gates gate the
# instruments (line counts + the pinned-wheel known truths), not the
# findings.
set -uo pipefail

IMG=vllm-arc:v0.30.0-b70-p74i
BANK=/root/build/p77_r387_lmcsurvey
SP=/opt/venv/lib/python3.12/site-packages
MDL=/models/qwen4-35b-a3b-fp8

mkdir -p "$BANK"
echo "R387_START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "R387_IMAGE $(docker inspect --format '{{.Id}}' "$IMG" 2>/dev/null | head -c 71)"

R() { docker run --rm --entrypoint /bin/bash "$IMG" -c "$1"; }

# --- S0: the installed LMCache surface (Q1) --------------------------------
R "/opt/venv/bin/pip show lmcache 2>/dev/null" > "$BANK/lmcache_show.txt" 2>"$BANK/lmcache_show.err"
LMVN=$(grep -m1 "^Version:" "$BANK/lmcache_show.txt" 2>/dev/null || true)
echo "R387_S0_LMCACHE_VERSION ${LMVN:-MISSING}"
# the installed kit bytes (the fork tree md5s, computed on the client):
#   lmcache_hma_connector.py    8348b5bbf3d1ea1d318594d2e7740ccf
#   lmcint/vllm_v1_adapter.py   7ca7cff4e1e04d4e0ea73573b1234664
#   lmcint/lmc_kvfmt_detector.py 6ecc121ed92f56355948f7d9644552b7
#   lmcint/lmc_twohs_transfer.py 51c89c6374d3e47d1fa37e1a73f63f7d
#   mamba_lmcache_glue.py      631473074ec3ac3a4e2ef5c3226f534e
#   mamba_hybrid_snap_glue.py  fcfd5db732ca318f8b24ff5a2f82e06c
#   lmc_mx_boot_gate.py        04408d2e12cbdd8587cac4633624b7bc
R "cd $SP/vllm_gaudi/xpu/patches && md5sum lmcache_hma_connector.py mamba_lmcache_glue.py mamba_hybrid_snap_glue.py lmc_mx_boot_gate.py lmcint/vllm_v1_adapter.py lmcint/lmc_kvfmt_detector.py lmcint/lmc_twohs_transfer.py lmcint/__init__.py lmcint/utils.py 2>&1" \
  > "$BANK/kit_md5.txt" 2>"$BANK/kit_md5.err"
sed 's/^/R387_S0_KIT_MD5 /' "$BANK/kit_md5.txt"
# the sitecustomize hook surface (how the kit binds into the wheel)
R "grep -rn 'lmcint\|lmcache_hma_connector\|exec_module' $SP/sitecustomize.py 2>/dev/null | head -20" \
  > "$BANK/sitecustomize_hooks.txt" 2>/dev/null
R "ls -1 $SP/lmcache/v1/ 2>/dev/null | head -20" > "$BANK/lmcache_v1_ls.txt" 2>/dev/null
sed 's/^/R387_S0_LMCACHE_V1_LS /' "$BANK/lmcache_v1_ls.txt"
echo "R387_S0_DONE"

# --- S1: the wheel's hybrid KV group assembly (Q2) -------------------------
# run-1 lesson: the 0.30 wheel holds kv_cache_utils at vllm/v1/core/ (the
# r383 logger name shows only the basename) -- LOCATE by the r383-banked
# warning bytes, never a hardcoded path (the r385 T0 pattern)
KVP=$(R "grep -rln 'no KV cache group could be identified as the draft' $SP/vllm/ --include=kv_cache_utils.py 2>/dev/null | head -1" || true)
echo "R387_S1_KV_CACHE_UTILS_PATH ${KVP:-MISSING}"
if [ -n "$KVP" ]; then
  R "cat $KVP" > "$BANK/kv_cache_utils.txt" 2>"$BANK/kv_cache_utils.err"
  KUN=$(grep -c "" "$BANK/kv_cache_utils.txt" || true)
  echo "R387_S1_KV_CACHE_UTILS_LINES $KUN path=$KVP"
fi
# the :2206 draft-group warning region (the r383-banked byte form)
R "grep -n 'no KV cache group could be identified as the draft' $KVP 2>/dev/null; grep -n 'is_draft\|draft_group\|draft model' $KVP 2>/dev/null | head -20" \
  > "$BANK/draft_group_sites.txt" 2>/dev/null
sed 's/^/R387_S1_DRAFT_SITE /' "$BANK/draft_group_sites.txt"
# the spec-class dispatch sites in the group assembly
R "grep -n 'FullAttentionSpec\|SlidingWindowSpec\|MambaSpec\|MLAAttentionSpec\|kv_cache_groups\|KVCacheGroup' $KVP 2>/dev/null | head -60" \
  > "$BANK/spec_dispatch_sites.txt" 2>/dev/null
sed 's/^/R387_S1_SPEC_SITE /' "$BANK/spec_dispatch_sites.txt" | head -40
echo "R387_S1_DONE"

# --- S2: the QSA attention spec publish sites (Q3) --------------------------
R "grep -rn 'SlidingWindowSpec\|FullAttentionSpec\|MLAAttentionSpec\|MambaSpec' $SP/vllm/models/qwen4_exp/ 2>/dev/null | head -30" \
  > "$BANK/qwen4_spec_sites.txt" 2>/dev/null
sed 's/^/R387_S2_QWEN4_SPEC /' "$BANK/qwen4_spec_sites.txt" | head -30
# the qsa_cache spec publish region (the r373 capture held :576-885; the
# spec/customize region sits elsewhere -- capture the FULL file this time)
R "cat $SP/vllm/models/qwen4_exp/common/qsa_cache.py" > "$BANK/qsa_cache_full.txt" 2>"$BANK/qsa_cache_full.err"
QCFN=$(grep -c "" "$BANK/qsa_cache_full.txt" || true)
echo "R387_S2_QSA_CACHE_FULL_LINES $QCFN"
R "grep -n 'def get_attention_spec\|def customize_spec\|MLAAttentionSpec\|SlidingWindow\|sliding_window\|window_size' $SP/vllm/models/qwen4_exp/common/qsa_cache.py 2>/dev/null | head -30" \
  > "$BANK/qsa_spec_sites.txt" 2>/dev/null
sed 's/^/R387_S2_QSA_SPEC /' "$BANK/qsa_spec_sites.txt"
# the qwen4_exp attention backend module (the spec source of truth)
R "ls -1 $SP/vllm/models/qwen4_exp/ 2>/dev/null" > "$BANK/qwen4_exp_ls.txt" 2>/dev/null
sed 's/^/R387_S2_QWEN4_LS /' "$BANK/qwen4_exp_ls.txt"
echo "R387_S2_DONE"

# --- S3: the factory HMA refusal (Q4) ---------------------------------------
R "grep -rn 'supports_hma_config\|hma_enabled' $SP/vllm/distributed/kv_transfer/kv_connector/ 2>/dev/null | head -20" \
  > "$BANK/hma_sites.txt" 2>/dev/null
sed 's/^/R387_S3_HMA_SITE /' "$BANK/hma_sites.txt"
FAC=$(R "grep -rln 'supports_hma_config' $SP/vllm/distributed/kv_transfer/ 2>/dev/null | head -1" || true)
echo "R387_S3_HMA_FILE ${FAC:-MISSING}"
if [ -n "${FAC:-}" ]; then
  R "cat $FAC" > "$BANK/hma_factory.txt" 2>"$BANK/hma_factory.err"
  HFN=$(grep -c "" "$BANK/hma_factory.txt" || true)
  echo "R387_S3_HMA_FACTORY_LINES $HFN path=$FAC"
fi
# the wheel's own lmcache_connector (the site the fork hook replaces)
R "cat $SP/vllm/distributed/kv_transfer/kv_connector/v1/lmcache_connector.py" \
  > "$BANK/lmcache_connector_wheel.txt" 2>"$BANK/lmcache_connector_wheel.err"
LCN=$(grep -c "" "$BANK/lmcache_connector_wheel.txt" || true)
echo "R387_S3_LMC_CONNECTOR_LINES $LCN"
echo "R387_S3_DONE"

# --- S4: the mamba engine surface in the lmcache wheel (Q5) ------------------
R "grep -rn 'mamba_pool_ratio\|mamba' $SP/lmcache/v1/config.py 2>/dev/null | head -20" \
  > "$BANK/lmc_mamba_config_sites.txt" 2>/dev/null
sed 's/^/R387_S4_LMC_MAMBA_CFG /' "$BANK/lmc_mamba_config_sites.txt"
R "grep -rln 'mamba' $SP/lmcache/v1/ 2>/dev/null | head -10" \
  > "$BANK/lmc_mamba_files.txt" 2>/dev/null
sed 's/^/R387_S4_LMC_MAMBA_FILE /' "$BANK/lmc_mamba_files.txt"
# the wheel's MambaSpec (the page geometry the kit consumes)
R "grep -n 'class MambaSpec' $SP/vllm/v1/kv_cache_interface.py 2>/dev/null" > "$BANK/mamba_spec_site.txt" 2>/dev/null
sed 's/^/R387_S4_MAMBA_SPEC /' "$BANK/mamba_spec_site.txt"
R "grep -n 'page_size_bytes\|block_size\|state_size' $SP/vllm/v1/kv_cache_interface.py 2>/dev/null | head -30" \
  > "$BANK/mamba_spec_fields.txt" 2>/dev/null
sed 's/^/R387_S4_MAMBA_SPEC_FIELD /' "$BANK/mamba_spec_fields.txt" | head -15
echo "R387_S4_DONE"

# --- S5: the register input path (Q6) ---------------------------------------
R "grep -rn 'register_kv_caches' $SP/vllm/v1/worker/gpu/model_runner.py $SP/vllm/v1/worker/gpu_model_runner.py 2>/dev/null | head -10" \
  > "$BANK/register_caller_sites.txt" 2>/dev/null
sed 's/^/R387_S5_REGISTER_CALLER /' "$BANK/register_caller_sites.txt"
MRP=$(R "ls -1 $SP/vllm/v1/worker/gpu/model_runner.py 2>/dev/null" | grep -c "model_runner" || true)
if [ "$MRP" = "1" ]; then
  R "grep -n 'create_kv_cache_views\|initialize_kv_caches\|kv_caches\[' $SP/vllm/v1/worker/gpu/model_runner.py 2>/dev/null | head -30" \
    > "$BANK/model_runner_kv_sites.txt" 2>/dev/null
  sed 's/^/R387_S5_MR_KV_SITE /' "$BANK/model_runner_kv_sites.txt" | head -20
fi
echo "R387_S5_DONE"

# --- S6: the staged checkpoint's layer census (Q7, host file read) ----------
if [ -f "$MDL/config.json" ]; then
  cat "$MDL/config.json" > "$BANK/model_config.json" 2>"$BANK/model_config.err"
  MCN=$(grep -c "" "$BANK/model_config.json" || true)
  echo "R387_S6_MODEL_CONFIG_LINES $MCN"
  grep -o '"num_hidden_layers": *[0-9]*' "$MDL/config.json" | head -2 | sed 's/^/R387_S6_NHL /'
  grep -o '"layer_types": *\[[^]]*\]' "$MDL/config.json" | head -1 | sed 's/^/R387_S6_LAYER_TYPES /' | cut -c1-400
  grep -o '"window_size": *[0-9]*' "$MDL/config.json" | head -2 | sed 's/^/R387_S6_WINDOW /'
  grep -o '"head_dim": *[0-9]*' "$MDL/config.json" | head -2 | sed 's/^/R387_S6_HEAD_DIM /'
  grep -o '"mamba_num_heads"\|"mamba_head_dim"\|"ssm_state_size"' "$MDL/config.json" | sort | uniq -c | sed 's/^/R387_S6_MAMBA_FIELDS /'
else
  echo "R387_S6_MODEL_CONFIG_MISSING"
fi
echo "R387_S6_DONE"

# --- the gates: the instruments only ---------------------------------------
GATE_FAIL=0
# Q1: the lmcache wheel present + the kit bytes recorded
LMN=$(grep -c "" "$BANK/lmcache_show.txt" 2>/dev/null || true)
[ "$LMN" -ge 3 ] || { echo "R387_GATE_FAIL LMCACHE_SHOW (lines=$LMN -- the lmcache wheel absent on p74i?)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "^Version:" "$BANK/lmcache_show.txt" 2>/dev/null \
  || { echo "R387_GATE_FAIL LMCACHE_VERSION"; GATE_FAIL=$((GATE_FAIL+1)); }
KMN=$(grep -c "  " "$BANK/kit_md5.txt" 2>/dev/null || true)
[ "$KMN" -ge 7 ] || { echo "R387_GATE_FAIL KIT_MD5 (rows=$KMN < 7 -- the installed kit incomplete)"; GATE_FAIL=$((GATE_FAIL+1)); }
# Q2: the kv_cache_utils capture + the r383-banked draft warning site
KUN2=$(grep -c "" "$BANK/kv_cache_utils.txt" 2>/dev/null || true)
[ "$KUN2" -gt 1000 ] || { echo "R387_GATE_FAIL KV_CACHE_UTILS (lines=$KUN2 -- the capture is not the full module)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "no KV cache group could be identified as the draft" "$BANK/kv_cache_utils.txt" 2>/dev/null \
  || { echo "R387_GATE_FAIL DRAFT_WARNING_SITE (the r383-banked :2206 warning not found on the pinned wheel)"; GATE_FAIL=$((GATE_FAIL+1)); }
# Q3: the qsa_cache full capture + the spec sites recorded
[ "$QCFN" -gt 800 ] || { echo "R387_GATE_FAIL QSA_CACHE_FULL (lines=$QCFN -- the r385 capture was 885)"; GATE_FAIL=$((GATE_FAIL+1)); }
QSS=$(grep -c "" "$BANK/qwen4_spec_sites.txt" 2>/dev/null || true)
[ "$QSS" -ge 1 ] || { echo "R387_GATE_FAIL QWEN4_SPEC_SITES (rows=$QSS)"; GATE_FAIL=$((GATE_FAIL+1)); }
# Q4: the HMA refusal site found + the wheel connector captured
[ -n "${FAC:-}" ] || { echo "R387_GATE_FAIL HMA_FACTORY (supports_hma_config not found)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "$LCN" -gt 100 ] || { echo "R387_GATE_FAIL LMC_CONNECTOR (lines=$LCN)"; GATE_FAIL=$((GATE_FAIL+1)); }
# Q5: the mamba surface in the lmcache wheel + the MambaSpec site
MMN=$(grep -c "" "$BANK/lmc_mamba_files.txt" 2>/dev/null || true)
[ "$MMN" -ge 1 ] || { echo "R387_GATE_FAIL LMC_MAMBA_FILES (the lmcache wheel holds no mamba surface)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "class MambaSpec" "$BANK/mamba_spec_site.txt" 2>/dev/null \
  || { echo "R387_GATE_FAIL MAMBA_SPEC_SITE"; GATE_FAIL=$((GATE_FAIL+1)); }
# Q7: the model config captured + the r384-pinned layer count
[ -f "$BANK/model_config.json" ] || { echo "R387_GATE_FAIL MODEL_CONFIG"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q '"num_hidden_layers": *40' "$BANK/model_config.json" 2>/dev/null \
  || { echo "R387_GATE_FAIL NHL_40 (the r384-pinned num_hidden_layers=40 not found in the staged config)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q '"layer_types"' "$BANK/model_config.json" 2>/dev/null \
  || { echo "R387_GATE_FAIL LAYER_TYPES (the config carries no layer_types array)"; GATE_FAIL=$((GATE_FAIL+1)); }

if [ "$GATE_FAIL" -ne 0 ]; then
  echo "R387_LMCSURVEY RED GATE_FAIL=$GATE_FAIL"
  exit 1
fi
echo "R387_LMCSURVEY_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) LEG_RC=0"
