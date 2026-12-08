#!/bin/bash
# r388b_idx_survey_run.sh -- the P7.7b idx-cache root-issue survey (read-only)
#
# THE LANE (the r388 record's NEXT): the r388 honest RED named ONE open
# correctness question BEFORE the r389 repair + re-leg: the QSA idx cache.
# The kit's store/load set covers ONLY the main attn rows + the mamba pool;
# the idx side caches (the compressed search index + the raw ring) sit in
# the register dict unclassified. The r388b survey settles whether they must
# join the store/retrieve set (a third cache class) -- read-only, zero GPU,
# zero serve, W14 untouched, the r382/r385/r387 research class; docker-run
# cat/grep only, zero python execution (the r379 law).
#
# THE DENSE-LANE VACUITY (already proven from BANKED bytes, recorded here
# as the survey's derivation baseline -- no rig read needed):
#   * cert32 lmc lane (r301): retrieve_before=4 retrieve_after=4 and ALL 4
#     'etriev' lines are CONFIG-DUMP collisions ('retrieve_locations': None
#     inside the Creating-LMCacheEngine dumps) -- ZERO actual LMC
#     retrievals ever fired; store_lines=168 (the store path ran).
#   * r30 first LMCache leg: identical -- grep -ic etriev = 4, all four
#     config dumps; the "warm re-hit 7.4x, 5/5 byte-identical" rode the
#     NATIVE prefix cache (same process, blocks resident).
#   * The native prefix cache covers the idx rows: the 0.30 wheel hashes
#     every prefix_cacheable group (kv_cache_utils :768-772) and aligns
#     hits to tokens_per_state>1 specs (:782-789, the compressed rows ARE
#     hash participants). Same-process re-hits restore idx rows INTACT --
#     which is exactly why the LMC-load path was never exercised anywhere.
#   * The qwen4 idx geometry (banked model_config.json): compress_ratio=4,
#     indexer_head_dim=128, kv_heads=1, n_heads=4, budget=2048 -> the r388
#     five-width set decodes: 128=compressed rows (1 per 4 tokens), 140=ring
#     rows (128 + 12 bf16 rope tail, capacity=4*cdiv(4+3,4)=8 tokens/block),
#     512=main attn k+v rows (2 x head 256), 196608/573440=GDN/PLE states.
#
# THE SURVEY QUESTIONS (every capture point named BEFORE the read set; the
# end-to-end telemetry law; the owner's locate-and-fix directive):
#   Q1  the spec-class prefix_cacheable defaults (FullAttentionSpec,
#       MLAAttentionSpec, SlidingWindowSpec, MambaSpec, CircularBufferSpec,
#       KpoolTailSpec) -- which side groups are native hash participants.
#   Q2  the external-hit allocation semantics: where num_external_tokens
#       flows (scheduler + connector manager + cache manager) -- does an
#       external (LMC) hit bypass the native hash query and leave the
#       non-stored groups (idx) with plain free blocks for the hit region.
#   Q3  the free-path content semantics: freed full blocks retain content
#       for native hash reuse (the same-process masking mechanism) + the
#       allocate_slots external region handling.
#   Q4  the pool-init bytes: torch.zeros vs torch.empty at the KV pool
#       allocation sites -- deterministic zeros vs arbitrary garbage in
#       fresh idx blocks (the pollution quality).
#   Q5  the r389 contract bodies: iter_layer_specs + UniformTypeKVCacheSpecs
#       + from_specs + has_mamba_layers -- the exact wheel convention the
#       classification repair must follow.
#   Q6  the wheel's QSA model-side write path (amd/qsa.py): the register
#       prefix construction + the slot-write/compress call sites -- the
#       "written only during the attention forward" proof + the store-set
#       extension surface (exact layer names + geometries).
#   Q7  the lmcache wheel's ACTUAL retrieval/store log call forms -- the
#       r249 gate repair: the 'etriev' pattern collided with config dumps;
#       the re-leg gate must match the real event lines, not config keys.
#
# All captures docker-run cat/grep (zero python). Every discovered value
# RECORDED, never pre-judged; gates gate the INSTRUMENTS (located paths +
# capture line counts), not the findings.
set -uo pipefail

IMG=vllm-arc:v0.30.0-b70-p74i
BANK=/root/build/p77_r388b_idxsurvey
SP=/opt/venv/lib/python3.12/site-packages
mkdir -p "$BANK"
echo "R388B_START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "R388B_IMAGE $(docker inspect --format '{{.Id}}' "$IMG" 2>/dev/null | head -c 71)"

R() { docker run --rm --entrypoint /bin/bash "$IMG" -c "$1"; }
GATE_FAIL=0

# --- S0: locate every read target by CONTENT (the r385 T0 law) -----------
KIP=$(R "grep -rln 'def iter_layer_specs' $SP/vllm/ --include='*.py' 2>/dev/null | head -1" || true)
echo "R388B_S0_KV_CACHE_INTERFACE_PATH ${KIP:-MISSING}"
SCHED=$(R "grep -rln 'get_num_new_matched_tokens' $SP/vllm/v1/core/sched/ --include='*.py' 2>/dev/null | head -1" || true)
echo "R388B_S0_SCHEDULER_PATH ${SCHED:-MISSING}"
CONNMGR=$(R "grep -rln 'num_external_tokens' $SP/vllm/v1/ --include='*.py' 2>/dev/null | grep -v sched | head -1" || true)
echo "R388B_S0_CONNECTOR_MGR_PATH ${CONNMGR:-MISSING}"
RUNNER=$(R "grep -rln 'def initialize_kv_caches' $SP/vllm/v1/worker/ --include='*.py' 2>/dev/null | head -1" || true)
echo "R388B_S0_RUNNER_PATH ${RUNNER:-MISSING}"
QSA=$(R "grep -rln 'QSACompressedKeyCache' $SP/vllm/ --include='*.py' 2>/dev/null | head -1" || true)
echo "R388B_S0_QSA_MODEL_PATH ${QSA:-MISSING}"
KVMGR=$(R "grep -rln 'def allocate_slots' $SP/vllm/v1/ --include='*.py' 2>/dev/null | head -1" || true)
echo "R388B_S0_CACHE_MANAGER_PATH ${KVMGR:-MISSING}"
PFXC=$(R "grep -rln 'cache_full_blocks' $SP/vllm/v1/ --include='*.py' 2>/dev/null | head -1" || true)
echo "R388B_S0_PREFIX_CACHE_PATH ${PFXC:-MISSING}"
for V in KIP SCHED CONNMGR RUNNER QSA KVMGR PFXC; do
  eval "VAL=\${$V:-}"
  if [ -z "$VAL" ]; then echo "R388B_S0_GATE_FAIL $V not located"; GATE_FAIL=$((GATE_FAIL+1)); fi
done
echo "R388B_S0_DONE"

# --- S1 (Q1): the spec-class prefix_cacheable defaults --------------------
R "grep -n 'prefix_cacheable' ${KIP:-/dev/null} 2>/dev/null" \
  > "$BANK/q1_prefix_cacheable_sites.txt" 2>"$BANK/q1_prefix_cacheable_sites.err"
sed 's/^/R388B_S1_SITE /' "$BANK/q1_prefix_cacheable_sites.txt" | head -20
for C in FullAttentionSpec MLAAttentionSpec SlidingWindowSpec MambaSpec CircularBufferSpec KpoolTailSpec; do
  R "grep -n -A100 \"^class $C\" ${KIP:-/dev/null} 2>/dev/null | head -105" \
    > "$BANK/q1_class_$C.txt" 2>"$BANK/q1_class_$C.err"
  N=$(grep -c "" "$BANK/q1_class_$C.txt" || true)
  echo "R388B_S1_CLASS $C lines=$N"
  if [ "${N:-0}" -lt 10 ]; then echo "R388B_S1_GATE_FAIL class $C body short ($N)"; GATE_FAIL=$((GATE_FAIL+1)); fi
done
echo "R388B_S1_DONE"

# --- S2 (Q2/Q7): the external-hit flow -- scheduler + connector manager ---
R "grep -rn 'num_external_tokens' $SP/vllm/ --include='*.py' 2>/dev/null | head -40" \
  > "$BANK/q2_external_census.txt" 2>"$BANK/q2_external_census.err"
ENC=$(grep -c "" "$BANK/q2_external_census.txt" || true)
echo "R388B_S2_EXTERNAL_CENSUS $ENC"
R "grep -n -B6 -A35 'get_num_new_matched_tokens' ${SCHED:-/dev/null} 2>/dev/null | head -220" \
  > "$BANK/q2_sched_matched_sites.txt" 2>"$BANK/q2_sched_matched_sites.err"
R "grep -n -B8 -A40 'num_external_tokens' ${SCHED:-/dev/null} 2>/dev/null | head -350" \
  > "$BANK/q2_sched_external_sites.txt" 2>"$BANK/q2_sched_external_sites.err"
R "grep -n -B6 -A35 'get_num_new_matched_tokens' ${CONNMGR:-/dev/null} 2>/dev/null | head -220" \
  > "$BANK/q2_connmgr_matched_sites.txt" 2>"$BANK/q2_connmgr_matched_sites.err"
R "grep -n -B8 -A40 'num_external_tokens' ${CONNMGR:-/dev/null} 2>/dev/null | head -350" \
  > "$BANK/q2_connmgr_external_sites.txt" 2>"$BANK/q2_connmgr_external_sites.err"
for F in q2_sched_matched_sites q2_sched_external_sites q2_connmgr_matched_sites q2_connmgr_external_sites; do
  N=$(grep -c "" "$BANK/$F.txt" || true)
  echo "R388B_S2_CAPTURE $F lines=$N"
  if [ "${N:-0}" -lt 5 ]; then echo "R388B_S2_GATE_FAIL $F short ($N)"; GATE_FAIL=$((GATE_FAIL+1)); fi
done
echo "R388B_S2_DONE"

# --- S3 (Q3): allocate_slots external handling + free content semantics ---
R "grep -n -B6 -A45 'def allocate_slots' ${KVMGR:-/dev/null} 2>/dev/null | head -300" \
  > "$BANK/q3_allocate_slots.txt" 2>"$BANK/q3_allocate_slots.err"
R "grep -n -B6 -A35 'def free' ${KVMGR:-/dev/null} 2>/dev/null | head -250" \
  > "$BANK/q3_free_sites.txt" 2>"$BANK/q3_free_sites.err"
R "grep -n -B6 -A40 'cache_full_blocks\|def get_computed_blocks' ${PFXC:-/dev/null} 2>/dev/null | head -300" \
  > "$BANK/q3_prefix_cache_sites.txt" 2>"$BANK/q3_prefix_cache_sites.err"
R "grep -n -B4 -A25 'def allocate' ${KVMGR:-/dev/null} 2>/dev/null | grep -A25 -B4 'external' | head -150" \
  > "$BANK/q3_allocate_external.txt" 2>"$BANK/q3_allocate_external.err"
for F in q3_allocate_slots q3_free_sites q3_prefix_cache_sites; do
  N=$(grep -c "" "$BANK/$F.txt" || true)
  echo "R388B_S3_CAPTURE $F lines=$N"
  if [ "${N:-0}" -lt 5 ]; then echo "R388B_S3_GATE_FAIL $F short ($N)"; GATE_FAIL=$((GATE_FAIL+1)); fi
done
echo "R388B_S3_DONE"

# --- S4 (Q4): the pool-init bytes (zeros vs empty) -------------------------
R "grep -rn 'torch.zeros\|torch.empty' $SP/vllm/v1/ --include='*.py' 2>/dev/null | grep -i 'kv\|cache\|alloc\|pool' | head -40" \
  > "$BANK/q4_pool_init_census.txt" 2>"$BANK/q4_pool_init_census.err"
R "grep -n -B8 -A30 'torch.zeros\|torch.empty' ${RUNNER:-/dev/null} 2>/dev/null | head -260" \
  > "$BANK/q4_runner_init_sites.txt" 2>"$BANK/q4_runner_init_sites.err"
PIC=$(grep -c "" "$BANK/q4_pool_init_census.txt" || true)
echo "R388B_S4_POOL_INIT_CENSUS $PIC"
if [ "${PIC:-0}" -lt 3 ]; then echo "R388B_S4_GATE_FAIL pool-init census short ($PIC)"; GATE_FAIL=$((GATE_FAIL+1)); fi
echo "R388B_S4_DONE"

# --- S5 (Q5): the r389 contract bodies ------------------------------------
R "grep -n -B5 -A35 'def iter_layer_specs' ${KIP:-/dev/null} 2>/dev/null | head -80" \
  > "$BANK/q5_iter_layer_specs.txt" 2>"$BANK/q5_iter_layer_specs.err"
R "grep -n -A130 '^class UniformTypeKVCacheSpecs' ${KIP:-/dev/null} 2>/dev/null | head -135" \
  > "$BANK/q5_uniform_class.txt" 2>"$BANK/q5_uniform_class.err"
R "grep -n -B4 -A28 'def from_specs' ${KIP:-/dev/null} 2>/dev/null | head -120" \
  > "$BANK/q5_from_specs.txt" 2>"$BANK/q5_from_specs.err"
R "grep -n -B4 -A22 'def has_mamba_layers' ${KIP:-/dev/null} 2>/dev/null | head -60" \
  > "$BANK/q5_has_mamba.txt" 2>"$BANK/q5_has_mamba.err"
for F in q5_iter_layer_specs q5_uniform_class q5_from_specs q5_has_mamba; do
  N=$(grep -c "" "$BANK/$F.txt" || true)
  echo "R388B_S5_CAPTURE $F lines=$N"
  if [ "${N:-0}" -lt 8 ]; then echo "R388B_S5_GATE_FAIL $F short ($N)"; GATE_FAIL=$((GATE_FAIL+1)); fi
done
echo "R388B_S5_DONE"

# --- S6 (Q6): the wheel's QSA model-side write path ------------------------
R "grep -n 'prefix\|_update_and_compress\|store_cache_rows\|compress_groups\|raw_key_cache\|compressed_key_cache\|QSAKeyStateCache\|QSACompressedKeyCache\|compress_ratio' ${QSA:-/dev/null} 2>/dev/null | head -60" \
  > "$BANK/q6_qsa_model_sites.txt" 2>"$BANK/q6_qsa_model_sites.err"
sed 's/^/R388B_S6_SITE /' "$BANK/q6_qsa_model_sites.txt" | head -40
QSN=$(grep -c "" "$BANK/q6_qsa_model_sites.txt" || true)
echo "R388B_S6_QSA_SITES $QSN"
if [ "${QSN:-0}" -lt 8 ]; then echo "R388B_S6_GATE_FAIL qsa model sites short ($QSN)"; GATE_FAIL=$((GATE_FAIL+1)); fi
R "grep -n -B6 -A40 'QSAKeyStateCache(\|QSACompressedKeyCache(' ${QSA:-/dev/null} 2>/dev/null | head -220" \
  > "$BANK/q6_qsa_cache_construction.txt" 2>"$BANK/q6_qsa_cache_construction.err"
R "grep -n -B4 -A25 '_update_and_compress\|qsa_compress_groups' ${QSA:-/dev/null} 2>/dev/null | head -200" \
  > "$BANK/q6_qsa_write_path.txt" 2>"$BANK/q6_qsa_write_path.err"
for F in q6_qsa_cache_construction q6_qsa_write_path; do
  N=$(grep -c "" "$BANK/$F.txt" || true)
  echo "R388B_S6_CAPTURE $F lines=$N"
  if [ "${N:-0}" -lt 5 ]; then echo "R388B_S6_GATE_FAIL $F short ($N)"; GATE_FAIL=$((GATE_FAIL+1)); fi
done
echo "R388B_S6_DONE"

# --- S7 (Q7): the lmcache wheel's REAL retrieval/store event log forms -----
R "grep -rn 'logger.info\|logger.debug\|logger.warning' $SP/lmcache/ --include='*.py' 2>/dev/null | grep -i 'retri\|prefetch\|store\|lookup\|hit' | head -40" \
  > "$BANK/q7_lmcache_log_forms.txt" 2>"$BANK/q7_lmcache_log_forms.err"
sed 's/^/R388B_S7_LOGFORM /' "$BANK/q7_lmcache_log_forms.txt" | head -40
LFN=$(grep -c "" "$BANK/q7_lmcache_log_forms.txt" || true)
echo "R388B_S7_LOG_FORMS $LFN"
if [ "${LFN:-0}" -lt 3 ]; then echo "R388B_S7_GATE_FAIL log forms short ($LFN)"; GATE_FAIL=$((GATE_FAIL+1)); fi
# the lookup/trace forms the engine actually prints at retrieval time
R "grep -rn 'Retrieving\|Prefetching\|Storing\|Looking up' $SP/lmcache/ --include='*.py' 2>/dev/null | head -30" \
  > "$BANK/q7_lmcache_event_strings.txt" 2>"$BANK/q7_lmcache_event_strings.err"
EVN=$(grep -c "" "$BANK/q7_lmcache_event_strings.txt" || true)
echo "R388B_S7_EVENT_STRINGS $EVN"
echo "R388B_S7_DONE"

# --- close-out ------------------------------------------------------------
echo "R388B_FILES $(find "$BANK" -type f | wc -l)"
echo "R388B_GATE_FAIL $GATE_FAIL"
if [ "$GATE_FAIL" -eq 0 ]; then
  echo "R388B_IDXSURVEY_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
else
  echo "R388B_IDXSURVEY_RED $(date -u +%Y-%m-%dT%H:%M:%SZ)"
fi
exit 0
