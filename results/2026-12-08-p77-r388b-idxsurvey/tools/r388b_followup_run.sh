#!/bin/bash
# r388b_followup_run.sh -- the P7.7b idx-cache survey FOLLOW-UP (run 2)
# (the r385b/r387b class: pure docker-run cat/grep reads, zero python
# execution, NO GPU, NO serve, W14 untouched; run 1 preserved verbatim in
# run1_red/ -- this probe answers the questions run 1's instrument defects
# left open, never re-derives what run 1 already banked).
#
# RUN 1'S HONEST RECORD: GATE_FAIL=2, both instrument-location defects:
#   * RUNNER not located: 'def initialize_kv_caches' is not the 0.30 symbol;
#     the r387-proven runner path is vllm/v1/worker/gpu/model_runner.py,
#     located by content 'create_kv_cache_views'.
#   * q2_sched_external_sites empty: the scheduler symbol is
#     num_external_computed_tokens (allocate_slots's parameter name),
#     NOT num_external_tokens (the connector-protocol name).
# RUN 1'S SUBSTANCE (banked, held): the five prefix_cacheable def sites
# (:165/:422/:455/:896/:988) with CircularBufferSpec=False and
# KpoolTailSpec=False; UniformTypeKVCacheSpecs.prefix_cacheable delegating
# per-layer (:1196-1197); iter_layer_specs + is_full_attention_spec (the
# wheel's own docstring naming the bare-isinstance miss) + has_mamba_layers
# (:1278-1318/:1513); the scheduler's local-vs-external preemption law
# (scheduler.py :931-972 -- remote <= local => load NOTHING external, the
# same-process masking mechanism WHEEL-PROVEN); simple_kv_offload's
# external-hit reference (leading-N blocks per group, hash-block-aligned);
# cache_full_blocks native content retention; the QSA write path (compressed
# rows via slot mapping, ring via block_table, both written only in the
# forward); lmcache store-event logging with NO INFO retrieval event.
#
# THE FOLLOW-UP QUESTIONS (named BEFORE the read set; the telemetry law):
#   Q8  the base-class prefix_cacheable defaults (:160-175, :415-465) --
#       FullAttentionSpec/MLAAttentionSpec/MambaSpec inherit which default;
#       the compressed-rows-are-native-hash-participants proof needs the
#       True site.
#   Q9  needs_kv_cache_zeroing (:1534) -- the wheel's own pool-zeroing law:
#       its body + every consumption site. With MambaSpec (uses_slot_mapping
#       False) known, the zeroing decision for side caches decides the
#       pollution quality in fresh idx blocks.
#   Q10 the KV pool allocation bytes: the runner's cache init (gpu/
#       model_runner.py, create_kv_cache_views) + every torch.zeros/
#       torch.empty in kv_cache_interface.py (run 1's census line-filter
#       dropped them) -- zeros vs empty at the idx pool allocation.
#   Q11 the scheduler's num_external_computed_tokens flow (the corrected
#       symbol) -- the external-region block allocation + async load step.
#   Q12 the UPSTREAM lmcache adapter's register/store/load set (the lmcache
#       wheel's own integration/vllm/vllm_v1_adapter.py -- the fork kit's
#       upstream parent): does upstream store idx rows, and what does its
#       register walk classify -- the upstream-alignment record.
set -uo pipefail

IMG=vllm-arc:v0.30.0-b70-p74i
BANK=/root/build/p77_r388b_idxsurvey
SP=/opt/venv/lib/python3.12/site-packages
mkdir -p "$BANK"
echo "R388B2_START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "R388B2_IMAGE $(docker inspect --format '{{.Id}}' "$IMG" 2>/dev/null | head -c 71)"

R() { docker run --rm --entrypoint /bin/bash "$IMG" -c "$1"; }
GATE_FAIL=0

KIP=$SP/vllm/v1/kv_cache_interface.py
SCHED=$SP/vllm/v1/core/sched/scheduler.py

# --- run 1 preserved verbatim (the multi-run law) -------------------------
mkdir -p "$BANK/run1_red"
cp -a "$BANK"/*.txt "$BANK"/*.err "$BANK"/p77_r388b_idxsurvey.log "$BANK/run1_red/" 2>/dev/null
echo "R388B2_RUN1_PRESERVED $(find "$BANK/run1_red" -type f | wc -l)"

# --- Q8: the base-class prefix_cacheable defaults -------------------------
R "sed -n '155,180p' $KIP" > "$BANK/q8_base_prefix_body1.txt" 2>"$BANK/q8_base_prefix_body1.err"
R "sed -n '410,470p' $KIP" > "$BANK/q8_base_prefix_body2.txt" 2>"$BANK/q8_base_prefix_body2.err"
for F in q8_base_prefix_body1 q8_base_prefix_body2; do
  N=$(grep -c "" "$BANK/$F.txt" || true)
  echo "R388B2_Q8_CAPTURE $F lines=$N"
  if [ "${N:-0}" -lt 15 ]; then echo "R388B2_Q8_GATE_FAIL $F short ($N)"; GATE_FAIL=$((GATE_FAIL+1)); fi
done
echo "R388B2_Q8_DONE"

# --- Q9: needs_kv_cache_zeroing -- body + every consumption site ----------
R "grep -n -B4 -A30 'def needs_kv_cache_zeroing' $KIP" \
  > "$BANK/q9_zeroing_body.txt" 2>"$BANK/q9_zeroing_body.err"
R "grep -rn 'needs_kv_cache_zeroing' $SP/vllm/ --include='*.py' 2>/dev/null | head -20" \
  > "$BANK/q9_zeroing_sites.txt" 2>"$BANK/q9_zeroing_sites.err"
sed 's/^/R388B2_Q9_SITE /' "$BANK/q9_zeroing_sites.txt" | head -20
ZBN=$(grep -c "" "$BANK/q9_zeroing_body.txt" || true)
ZSN=$(grep -c "" "$BANK/q9_zeroing_sites.txt" || true)
echo "R388B2_Q9_ZEROING body=$ZBN sites=$ZSN"
if [ "${ZBN:-0}" -lt 10 ] || [ "${ZSN:-0}" -lt 2 ]; then
  echo "R388B2_Q9_GATE_FAIL zeroing short (body=$ZBN sites=$ZSN)"; GATE_FAIL=$((GATE_FAIL+1)); fi
echo "R388B2_Q9_DONE"

# --- Q10: the KV pool allocation bytes (runner + interface, unfiltered) ---
RUNNER=$(R "grep -rln 'create_kv_cache_views' $SP/vllm/v1/worker/ --include='*.py' 2>/dev/null | head -1" || true)
echo "R388B2_Q10_RUNNER_PATH ${RUNNER:-MISSING}"
if [ -n "$RUNNER" ]; then
  R "grep -n -B6 -A30 'create_kv_cache_views' $RUNNER | head -200" \
    > "$BANK/q10_runner_cache_views.txt" 2>"$BANK/q10_runner_cache_views.err"
  R "grep -n -B10 -A35 'torch.zeros\|torch.empty\|\.zero_()' $RUNNER | head -260" \
    > "$BANK/q10_runner_alloc_sites.txt" 2>"$BANK/q10_runner_alloc_sites.err"
else
  echo "R388B2_Q10_GATE_FAIL runner not located"; GATE_FAIL=$((GATE_FAIL+1))
fi
R "grep -n 'torch.zeros\|torch.empty\|\.zero_()' $KIP | head -30" \
  > "$BANK/q10_interface_alloc_sites.txt" 2>"$BANK/q10_interface_alloc_sites.err"
sed 's/^/R388B2_Q10_IFACE /' "$BANK/q10_interface_alloc_sites.txt" | head -30
IAN=$(grep -c "" "$BANK/q10_interface_alloc_sites.txt" || true)
echo "R388B2_Q10_IFACE_SITES $IAN"
echo "R388B2_Q10_DONE"

# --- Q11: the scheduler's external-computed flow (the corrected symbol) ---
R "grep -n -B8 -A40 'num_external_computed_tokens' $SCHED | head -400" \
  > "$BANK/q11_sched_external_flow.txt" 2>"$BANK/q11_sched_external_flow.err"
SEN=$(grep -c "" "$BANK/q11_sched_external_flow.txt" || true)
echo "R388B2_Q11_SCHED_FLOW lines=$SEN"
if [ "${SEN:-0}" -lt 20 ]; then echo "R388B2_Q11_GATE_FAIL sched flow short ($SEN)"; GATE_FAIL=$((GATE_FAIL+1)); fi
echo "R388B2_Q11_DONE"

# --- Q12: the UPSTREAM lmcache adapter's register/store/load set ----------
ULMA=$SP/lmcache/integration/vllm/vllm_v1_adapter.py
R "grep -n 'def register_kv_caches\|def start_load_kv\|def get_num_new_matched\|_attn_layer_names\|MambaSpec\|FullAttentionSpec\|SlidingWindowSpec\|CircularBufferSpec\|MLAAttentionSpec\|iter_layer_specs\|isinstance' $ULMA | head -60" \
  > "$BANK/q12_upstream_adapter_sites.txt" 2>"$BANK/q12_upstream_adapter_sites.err"
sed 's/^/R388B2_Q12_SITE /' "$BANK/q12_upstream_adapter_sites.txt" | head -50
UAN=$(grep -c "" "$BANK/q12_upstream_adapter_sites.txt" || true)
echo "R388B2_Q12_UPSTREAM_SITES $UAN"
if [ "${UAN:-0}" -lt 5 ]; then echo "R388B2_Q12_GATE_FAIL upstream adapter sites short ($UAN)"; GATE_FAIL=$((GATE_FAIL+1)); fi
R "grep -n -B10 -A45 'def register_kv_caches' $ULMA | head -260" \
  > "$BANK/q12_upstream_register_body.txt" 2>"$BANK/q12_upstream_register_body.err"
R "grep -n -B8 -A40 'def start_load_kv' $ULMA | head -240" \
  > "$BANK/q12_upstream_load_body.txt" 2>"$BANK/q12_upstream_load_body.err"
for F in q12_upstream_register_body q12_upstream_load_body; do
  N=$(grep -c "" "$BANK/$F.txt" || true)
  echo "R388B2_Q12_CAPTURE $F lines=$N"
  if [ "${N:-0}" -lt 10 ]; then echo "R388B2_Q12_GATE_FAIL $F short ($N)"; GATE_FAIL=$((GATE_FAIL+1)); fi
done
echo "R388B2_Q12_DONE"

# --- close-out ------------------------------------------------------------
echo "R388B2_FILES $(find "$BANK" -type f | wc -l)"
echo "R388B2_GATE_FAIL $GATE_FAIL"
if [ "$GATE_FAIL" -eq 0 ]; then
  echo "R388B_FOLLOWUP_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
else
  echo "R388B_FOLLOWUP_RED $(date -u +%Y-%m-%dT%H:%M:%SZ)"
fi
exit 0
