#!/usr/bin/env bash
# r395b - the P7.7c gemma wheel census RUN 2 (the entrypoint-override repair).
# Run 1 (r395_p77c_gemma_census.sh) banked honest RED: every docker-run arm died
# inside the image ENTRYPOINT (oneAPI setvars auto-init -> a vllm import ->
# the known libsycl urDeviceWaitExp symbol death). The transient-probe law
# named the fix: --entrypoint /bin/bash on every docker run. Q0 (the model
# config, run on the HOST, not in the container) was GREEN in run 1 and is
# re-captured here for a self-contained run-2 bank. Read-only research class
# (the r379 law): cat/grep only, ZERO python execution by the census, ZERO
# GPU, ZERO serve, W14 untouched.
set -u
OUT=/root/build/r395b_census
IMG=vllm-arc:v0.30.0-b70-p74j
mkdir -p "$OUT"

echo "=== r395b P7.7c gemma wheel census run 2 start $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

# Q0 (host): the staged checkpoint config
{
  ls /models 2>/dev/null
  echo "--- GDIR=/models/gemma4-31b ---"
  cat /models/gemma4-31b/config.json 2>/dev/null | tr ',' '\n' | grep -iE "head|sliding|layer_type|window|hidden|num_hidden" | head -60
} > "$OUT/q00_model_config.txt" 2>&1

# Q1: the wheel's gemma4 model implementation
docker run --rm --entrypoint /bin/bash "$IMG" -c '
G=$(find / -name "gemma4*.py" -path "*model_executor*" 2>/dev/null | head -6)
echo "--- gemma model files ---"; echo "$G"
for f in $G; do
  echo "===== $f ====="
  grep -n "head_size\|head_dim\|global_head\|sliding\|layer_types\|class \|def get_\|is_sliding" "$f" | head -40
done
' > "$OUT/q01_gemma_impl.txt" 2>&1

# Q2: the spec classes
docker run --rm --entrypoint /bin/bash "$IMG" -c '
I=$(find / -path "*vllm/v1/kv_cache_interface.py" 2>/dev/null | head -1)
echo "===== $I ====="
grep -n "class FullAttentionSpec\|class SlidingWindowSpec\|class AttentionSpec\|class MLAAttentionSpec\|class UniformTypeKVCacheSpecs\|def page_size_bytes" "$I" | head -20
echo "--- FullAttentionSpec body ---"
awk "/^class FullAttentionSpec/,/^class [A-Z][a-zA-Z]*Spec[^a-zA-Z]/" "$I" | head -45
echo "--- SlidingWindowSpec body ---"
awk "/^class SlidingWindowSpec/,/^class [A-Z][a-zA-Z]*Spec[^a-zA-Z]/" "$I" | head -45
' > "$OUT/q02_spec_classes.txt" 2>&1

# Q3: group assembly + the page-size unification law
docker run --rm --entrypoint /bin/bash "$IMG" -c '
K=$(find / -path "*vllm/v1/kv_cache_utils.py" 2>/dev/null | head -1)
echo "===== $K ====="
grep -n "UniformTypeKVCacheSpecs\|def generate_kv_cache\|_group\|same spec\|hash" "$K" | head -40
I=$(find / -path "*vllm/v1/kv_cache_interface.py" 2>/dev/null | head -1)
echo "--- interface page-size law ---"
grep -n "page_size\|block_size\|head_size\|num_kv_heads" "$I" | head -50
P=$(find / -path "*vllm/platforms/interface.py" 2>/dev/null | head -1)
echo "===== $P ====="
grep -n "page_size\|block_size\|head_size\|def get_" "$P" | head -30
' > "$OUT/q03_group_assembly.txt" 2>&1

# Q4: the hybrid-manager factory gate
docker run --rm --entrypoint /bin/bash "$IMG" -c '
F=$(find / -path "*lmcache*" -name "factory.py" 2>/dev/null | head -3); echo "--- factories ---"; echo "$F"
for f in $F; do echo "===== $f ====="; cat "$f" 2>/dev/null | head -90; done
echo "--- supports_hma_config sites ---"
grep -rn "supports_hma_config" $(find / -path "*vllm/platforms*" -name "*.py" 2>/dev/null | head -40) 2>/dev/null | head -10
grep -rn "supports_hma_config\|hybrid_kv_cache_manager" $(find / -path "*vllm/engine*" -name "*.py" 2>/dev/null | head -40) 2>/dev/null | head -10
' > "$OUT/q04_factory_gate.txt" 2>&1

# Q5: the fork kit overlay (p628 gate + walk region)
docker run --rm --entrypoint /bin/bash "$IMG" -c '
A=$(find / -path "*lmcint/vllm_v1_adapter.py" 2>/dev/null | head -2); echo "--- kit adapter sites ---"; echo "$A"
for f in $A; do
  echo "===== $f ====="
  md5sum "$f"
  echo "--- the p628 uniform-row gate region ---"
  sed -n "2240,2300p" "$f"
  echo "--- the walk region ---"
  sed -n "1570,1690p" "$f"
done
' > "$OUT/q05_kit_gate.txt" 2>&1

# Q6: the kit md5 census
docker run --rm --entrypoint /bin/bash "$IMG" -c '
K=$(find / -path "*lmcint*" -name "*.py" 2>/dev/null | sort)
for f in $K; do md5sum "$f"; done
' > "$OUT/q06_kit_md5.txt" 2>&1

# Q7: the runner-side per-layer spec production
docker run --rm --entrypoint /bin/bash "$IMG" -c '
R=$(find / -path "*vllm/v1/worker/gpu_model_runner.py" 2>/dev/null | head -1)
echo "===== $R ====="
grep -n "def make_kv_cache\|kv_cache_specs\[\|FullAttentionSpec\|SlidingWindowSpec\|MambaSpec\|block_size\|sliding_window\|get_head_size\|get_num_kv_heads" "$R" | head -50
' > "$OUT/q07_runner_specs.txt" 2>&1

{
  echo "--- census files ---"; ls -la "$OUT"
  echo "--- md5s ---"; md5sum "$OUT"/q*.txt
  echo "--- W14 health ---"
  docker exec radiance-test curl -s -m 8 http://127.0.0.1:8000/v1/models 2>/dev/null | head -c 200
  echo
  echo "R395B_P77C_CENSUS_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$OUT/census_closeout.txt" 2>&1

cd /root/build && tar czf r395b_census.tar.gz r395b_census && md5sum r395b_census.tar.gz
echo "=== r395b census run 2 complete ==="
