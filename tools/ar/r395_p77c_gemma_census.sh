#!/usr/bin/env bash
# r395 - the P7.7c all-models LMC master survey, the GEMMA WHEEL CENSUS arm.
# Read-only research class (the r379 law): docker-run cat/grep over the p74j
# image + the staged gemma4-31b checkpoint. ZERO python execution, ZERO GPU,
# ZERO serve, W14 untouched (health-checked before and after).
#
# The owner all-models LMC directive (2026-12-08): gemma4-31b joins the
# LMC-green set. The external phase (upstream LMCache clone at
# C:\Projects\lmcache-upstream) located the upstream design: object-group
# separation per LayerGroupIdentity (kv_size, num_heads, head_size,
# block_size, dtype), gemma-4-31B-it as THE upstream HMA correctness model
# ("full layers have a larger head_dim, so vLLM gives the KV cache groups
# different block sizes"), the mixed-geometry LCM chunk law (the silent
# half-chunk halving bug), and the SWA-correctness churn-cell template
# (store -> reset local APC only -> retrieve -> score match + non-vacuous).
#
# This census answers the WHEEL-side questions the gemma fix design needs:
#   Q0  the staged gemma4-31b config (head dims per layer type, sliding
#       window, layer_types, num_key_value_heads)
#   Q1  the wheel's gemma4 model implementation (per-layer-type attention,
#       head_size / sliding_window handling)
#   Q2  the 0.30 spec classes + the page-size computation (how a
#       two-head-size hybrid's groups are built: FullAttentionSpec vs
#       SlidingWindowSpec, block_size per group)
#   Q3  the group assembly (kv_cache_utils: UniformTypeKVCacheSpecs
#       grouping for 50 sliding + 10 full; the block-size unification law
#       for two-head-size hybrids -- the recipe's "sliding 32 / full 16"
#       page-size equalization)
#   Q4  the hybrid-manager factory gate (hma_enabled / supports_hma_config:
#       does a pure-attention two-head-size hybrid engage the hybrid
#       manager on 0.30?)
#   Q5  the kit overlay in the image (the fork kit's p628 gate + walk
#       region, byte-pinned by md5)
#   Q6  the kit md5 census (7 kit files vs the fork tree, standing form)
#   Q7  the wheel's runner-side per-layer spec production sites (the
#       num_kv_heads / head_size per-layer sources)
set -u
OUT=/root/build/r395_census
IMG=vllm-arc:v0.30.0-b70-p74j
mkdir -p "$OUT"

echo "=== r395 P7.7c gemma wheel census start $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

# Q0: the staged checkpoint config
{
  echo "--- models root ---"
  ls /models 2>/dev/null || ls /root/models 2>/dev/null
  echo "--- gemma dir candidates ---"
  ls -d /models/*gemma* /root/models/*gemma* 2>/dev/null
  GDIR=$(ls -d /models/*gemma* 2>/dev/null | head -1)
  [ -z "$GDIR" ] && GDIR=$(ls -d /root/models/*gemma* 2>/dev/null | head -1)
  echo "--- GDIR=$GDIR ---"
  echo "--- config.json (head/window/layer fields) ---"
  cat "$GDIR/config.json" 2>/dev/null | tr ',' '\n' | grep -iE "head|sliding|layer|window|hidden|interleav" | head -40
} > "$OUT/q00_model_config.txt" 2>&1

# Q1: the wheel's gemma4 model implementation
docker run --rm "$IMG" bash -c '
G=$(find / -name "gemma4*.py" -path "*model_executor*" 2>/dev/null | head -6)
echo "--- gemma model files ---"; echo "$G"
for f in $G; do
  echo "===== $f ====="
  grep -n "head_size\|head_dim\|sliding\|layer_types\|class \|def get_\|_attn\|is_sliding\|rope" "$f" | head -50
done
' > "$OUT/q01_gemma_impl.txt" 2>&1

# Q2: the spec classes + page-size computation in the 0.30 wheel
docker run --rm "$IMG" bash -c '
I=$(find / -path "*vllm/v1/kv_cache_interface.py" 2>/dev/null | head -1)
echo "===== $I ====="
grep -n "class FullAttentionSpec\|class SlidingWindowSpec\|class AttentionSpec\|class MLAAttentionSpec\|class UniformTypeKVCacheSpecs\|def page_size_bytes\|block_size\|is_sliding\|sliding_window" "$I" | head -60
echo "--- FullAttentionSpec body ---"
awk "/^class FullAttentionSpec/,/^class [A-Z][a-zA-Z]*Spec/" "$I" | head -40
echo "--- SlidingWindowSpec body ---"
awk "/^class SlidingWindowSpec/,/^class [A-Z][a-zA-Z]*Spec/" "$I" | head -40
' > "$OUT/q02_spec_classes.txt" 2>&1

# Q3: the group assembly + block-size unification for two-head-size hybrids
docker run --rm "$IMG" bash -c '
K=$(find / -path "*vllm/v1/kv_cache_utils.py" 2>/dev/null | head -1)
echo "===== $K ====="
grep -n "UniformTypeKVCacheSpecs\|def generate\|kv_cache_spec\|_group\|hash\|class Hash\|block_size" "$K" | head -50
echo "--- attention block-size selection (interface/page-size law) ---"
I=$(find / -path "*vllm/v1/kv_cache_interface.py" 2>/dev/null | head -1)
grep -n "page_size\|attn_page\|mamba_page\|def get_kv_cache_config\|block_size" "$I" | head -60
P=$(find / -path "*vllm/platforms/interface.py" 2>/dev/null | head -1)
echo "===== $P (page-size law) ====="
grep -n "page_size\|block_size\|head_size" "$P" | head -40
' > "$OUT/q03_group_assembly.txt" 2>&1

# Q4: the hybrid-manager factory gate
docker run --rm "$IMG" bash -c '
F=$(find / -path "*lmcache*" -name "factory.py" 2>/dev/null | head -3); echo "--- factories ---"; echo "$F"
for f in $F; do
  echo "===== $f ====="
  cat "$f" 2>/dev/null | head -90
done
echo "--- supports_hma_config definition sites ---"
grep -rn "def supports_hma_config\|supports_hma_config" $(find / -path "*vllm/platforms*" -name "*.py" 2>/dev/null | head -40) 2>/dev/null | head -15
grep -rn "def supports_hma_config" $(find / -path "*vllm/v1*" -name "*.py" 2>/dev/null | head -200) 2>/dev/null | head -10
' > "$OUT/q04_factory_gate.txt" 2>&1

# Q5: the fork kit overlay in the image (p628 gate + walk region)
docker run --rm "$IMG" bash -c '
A=$(find / -path "*lmcint/vllm_v1_adapter.py" 2>/dev/null | head -2); echo "--- kit adapter sites ---"; echo "$A"
for f in $A; do
  echo "===== $f ====="
  echo "--- md5 ---"; md5sum "$f"
  echo "--- the p628 uniform-row gate region ---"
  sed -n "2240,2300p" "$f"
  echo "--- the walk region ---"
  sed -n "1570,1690p" "$f"
done
' > "$OUT/q05_kit_gate.txt" 2>&1

# Q6: the standing kit md5 census (7 kit files)
docker run --rm "$IMG" bash -c '
K=$(find / -path "*lmcint*" -name "*.py" 2>/dev/null | sort)
for f in $K; do md5sum "$f"; done
pip list 2>/dev/null | grep -iE "lmcache|vllm|torch" | head -8
' > "$OUT/q06_kit_md5.txt" 2>&1

# Q7: the runner-side per-layer spec production (per-layer num_kv_heads/head_size)
docker run --rm "$IMG" bash -c '
R=$(find / -path "*vllm/v1/worker/gpu_model_runner.py" 2>/dev/null | head -1)
echo "===== $R ====="
grep -n "def make_kv_cache\|kv_cache_specs\|FullAttentionSpec\|SlidingWindowSpec\|MambaSpec\|block_size\|sliding_window\|head_size\|num_kv_heads" "$R" | head -60
' > "$OUT/q07_runner_specs.txt" 2>&1

# close-out: md5 the census, W14 health re-check
{
  echo "--- census files ---"
  ls -la "$OUT"
  echo "--- md5s ---"
  md5sum "$OUT"/q*.txt
  echo "--- W14 health ---"
  docker exec radiance-test curl -s -m 8 http://127.0.0.1:8000/v1/models 2>/dev/null | head -c 200
  echo
  echo "R395_P77C_CENSUS_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$OUT/census_closeout.txt" 2>&1

cd /root/build && tar czf r395_census.tar.gz r395_census && md5sum r395_census.tar.gz
echo "=== r395 census complete ==="
