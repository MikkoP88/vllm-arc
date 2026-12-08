#!/bin/bash
# r385_graph_survey_run.sh -- the P7.7 spec+graph pre-leg survey (the
# r382 read-only research class: NO GPU allocation, NO serve, NO engine
# boot, W14 untouched -- pure image-file reads via docker-run cat,
# immune to the arc image's .pth torch auto-import class, the r379 law).
#
# THE LANE (the r384 record's NEXT): the qwen4 spec lane under the XPU
# graph. The r383 baseline banked the spec leg at TRUE eager
# (CompilationMode.NONE + the xpu.py:303 graph-disabled warning) with
# the fused-multi-step FALLBACK warning (speculator.py:120: the QSA
# draft backend lacks supports_draft_decode_metadata_update). The
# in-tree vehicle exists: IEXP_W13B=1 (draft_quant.py) declares the
# support + implements the per-metadata relaunch closure so the
# speculator fuses the k-step draft loop into ONE FULL graph.
#
# THE SURVEY QUESTIONS (every capture point named BEFORE the leg; the
# end-to-end telemetry law):
#   Q1  the speculator's fused path: what does the wheel's
#       AutoRegressiveSpeculator do when the builder declares
#       supports_draft_decode_metadata_update -- the draft-capture
#       machinery ("Capturing model for speculator..."), the k-step
#       loop, and what the r383 fallback path did instead.
#   Q2  the XPU graph runner: what VLLM_XPU_ENABLE_XPU_GRAPH gates
#       (xpu.py:303), which runner class captures the TARGET decode
#       step, and its spec-decode branches (does spec-on change the
#       capture sizes / the captured surface?).
#   Q3  the W13B vehicle's symbol surface on the PINNED wheel: the
#       QSAMetadataBuilder / _build_qsa_metadata_kernel /
#       _metadata_launch_pdl symbols + the build() launch arguments
#       vs the fork's relaunch closure (argument-for-argument).
#   Q4  the graph-cache hash surface: the SpeculativeConfig.compute_hash
#       mtp+index_share factor (banked at r382) -- what consumes the
#       hash (cache_dir '' in the champion posture = no persistent
#       compile cache; the factor still keys in-memory artifact caches).
#
# All captures are docker-run cat (zero python execution). Every
# discovered value RECORDED, never pre-judged (the discovery-census
# law); the gates gate the instruments (line counts + the pinned-wheel
# known truths), not the findings.
set -uo pipefail

IMG=vllm-arc:v0.30.0-b70-p74i
BANK=/root/build/p77_r385_graphsurvey
SP=/opt/venv/lib/python3.12/site-packages

mkdir -p "$BANK"
echo "R385_START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "R385_IMAGE $(docker inspect --format '{{.Id}}' "$IMG" 2>/dev/null | head -c 71)"

R() { docker run --rm --entrypoint /bin/bash "$IMG" -c "$1"; }

# --- T0: locate (the wheel layout never assumed) ---------------------------
R "grep -rln 'VLLM_XPU_ENABLE_XPU_GRAPH' $SP/vllm 2>/dev/null" \
  > "$BANK/locate_graphflag.txt"
GFN=$(grep -c "" "$BANK/locate_graphflag.txt" || true)
echo "R385_T0_GRAPHFLAG_FILES $GFN"
R "grep -rln 'supports_draft_decode_metadata_update' $SP/vllm 2>/dev/null" \
  > "$BANK/locate_supportflag.txt"
SFN=$(grep -c "" "$BANK/locate_supportflag.txt" || true)
echo "R385_T0_SUPPORTFLAG_FILES $SFN"
R "grep -rn 'Capturing model for speculator' $SP/vllm 2>/dev/null | head -5" \
  > "$BANK/locate_draftcapture.txt"
R "ls -1 $SP/vllm/v1/worker/gpu/spec_decode/autoregressive/ 2>/dev/null; \
echo ---; ls -1 $SP/vllm/models/qwen4_exp/common/ 2>/dev/null" \
  > "$BANK/locate_dirs.txt"
sed 's/^/R385_T0_DIR /' "$BANK/locate_dirs.txt"
echo "R385_T0_DONE"

# --- T1: the source captures (each line-counted) ---------------------------
capture() {
  local name="$1" rel="$2"
  R "cat $SP/$rel" > "$BANK/$name.txt" 2>"$BANK/$name.err"
  local n
  n=$(grep -c "" "$BANK/$name.txt" || true)
  echo "R385_T1_CAPTURE $name lines=$n rel=$rel"
}

# Q1: the speculator (the fused-path + the :120 fallback site)
capture speculator vllm/v1/worker/gpu/spec_decode/autoregressive/speculator.py
# the spec_decode package surface (the speculator may be one of several)
R "ls -1 $SP/vllm/v1/worker/gpu/spec_decode/ 2>/dev/null" \
  > "$BANK/locate_specdecode_pkg.txt"
sed 's/^/R385_T1_SPECDECIDE_PKG /' "$BANK/locate_specdecode_pkg.txt"

# Q3: the QSA metadata machinery (the W13B symbol surface)
capture qsa_cache vllm/models/qwen4_exp/common/qsa_cache.py

# Q2: every graph-flag file (the runner + the platform gate site),
# captured under path-indexed names
i=0
while IFS= read -r f; do
  [ -n "$f" ] || continue
  i=$((i + 1))
  name=$(echo "$f" | sed "s|$SP/||; s|/|_|g; s|\.py$||" | cut -c1-60)
  R "cat $f" > "$BANK/gf_${name}.txt" 2>"$BANK/gf_${name}.err"
  n=$(grep -c "" "$BANK/gf_${name}.txt" || true)
  echo "R385_T1_GRAPHFLAG_FILE $i path=$f lines=$n bank=gf_${name}.txt"
done < "$BANK/locate_graphflag.txt"

# Q4: the support-flag files (the base builder declaration sites)
j=0
while IFS= read -r f; do
  [ -n "$f" ] || continue
  j=$((j + 1))
  name=$(echo "$f" | sed "s|$SP/||; s|/|_|g; s|\.py$||" | cut -c1-60)
  R "grep -n 'supports_draft_decode_metadata_update' '$f'" \
    > "$BANK/sf_${name}.txt" 2>/dev/null
  sed "s|^|R385_T1_SUPPORTFLAG $f: |" "$BANK/sf_${name}.txt" | head -6
done < "$BANK/locate_supportflag.txt"

# the key derivations, recorded as grep lines over the captures:
# (a) the speculator's fused-path gates + the fallback site
grep -n "supports_draft_decode_metadata_update\|Fused multi-step\|Capturing\|capture\|draft_sample\|index_share" \
  "$BANK/speculator.txt" | sed 's/^/R385_SPEC_LINE /' | head -60
# (b) the W13B symbols on the pinned wheel
grep -n "class QSAMetadataBuilder\|_build_qsa_metadata_kernel\|_metadata_launch_pdl\|def build\|kernel\[" \
  "$BANK/qsa_cache.txt" | sed 's/^/R385_QSA_LINE /' | head -40
# (c) the build() launch argument block (the W13B argument-match source)
grep -n "query_start_loc\|seq_lens\|slot_mapping\|block_table\|k_work_metadata\|token_to_req\|logical_positions\|visible_blocks\|num_reqs\|num_mapped\|num_tokens\|max_work\|storage_block_size\|compress_ratio\|TOKEN_BLOCK_SIZE\|REQUEST_SCAN_SIZE\|WORK_BLOCK_SIZE\|launch_pdl" \
  "$BANK/qsa_cache.txt" | sed 's/^/R385_QSA_ARG /' | head -80
echo "R385_T1_DONE"

# --- the gates: the instruments only --------------------------------------
SPN=$(grep -c "" "$BANK/speculator.txt" || true)
QSN=$(grep -c "" "$BANK/qsa_cache.txt" || true)
[ "$SPN" -gt 100 ] || { echo "R385_SPECULATOR_MISSING (speculator.py capture empty -- the image layout changed)"; exit 1; }
[ "$QSN" -gt 100 ] || { echo "R385_QSA_CACHE_MISSING (qsa_cache.py capture empty -- the image layout changed)"; exit 1; }
# the pinned-wheel known truths (the r383 banked records):
grep -q "Fused multi-step draft decode is not supported" "$BANK/speculator.txt" \
  || { echo "R385_FALLBACK_SITE_MISSING (the r383-banked warning's source line not found)"; exit 1; }
echo "R385_FALLBACK_SITE_OK (speculator.py:120 class, the r383 record)"
grep -q "supports_draft_decode_metadata_update" "$BANK/speculator.txt" \
  || { echo "R385_SUPPORTFLAG_READ_MISSING"; exit 1; }
echo "R385_SUPPORTFLAG_READ_OK (the speculator reads the builder flag)"
grep -q "class QSAMetadataBuilder" "$BANK/qsa_cache.txt" \
  || { echo "R385_W13B_SYMBOL_MISSING (QSAMetadataBuilder -- the W13B patch target absent on this wheel)"; exit 1; }
grep -q "_build_qsa_metadata_kernel" "$BANK/qsa_cache.txt" \
  || { echo "R385_W13B_KERNEL_MISSING (_build_qsa_metadata_kernel absent)"; exit 1; }
echo "R385_W13B_SYMBOLS_OK (the patch target + kernel present on the pinned wheel)"
[ "$GFN" -ge 1 ] || { echo "R385_GRAPHFLAG_UNLOCATED (no VLLM_XPU_ENABLE_XPU_GRAPH site in the wheel)"; exit 1; }
echo "R385_SURVEY_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
