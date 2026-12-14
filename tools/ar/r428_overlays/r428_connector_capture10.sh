#!/bin/bash
# r428 -- THE MAMBA BLOCK-TABLE PRE-SOURCE CAPTURE, take 10: what block
# block_ids[S // block_size - 1] holds when the glue's carry fires on a
# decode page crossing that lands OFF the boundary (S in {14973..14975} for
# the 14,976 boundary: the glue labels the snapshot B=13824 / idx=11, a
# block the 3-chunk prefill 8064/4608/2259 never materialized -- its
# running blocks are 6/10/12 and the align-mode postprocess only writes a
# boundary block when the ACCEPTED count crosses it). Take 9 pinned the
# worker/scheduler count freshness (req_state.num_computed_tokens is the
# scheduler's post-rejection value every step) and the fused copy bodies.
# This take pins: (1) the MambaManager body (block allocation, cache_blocks,
# the internal-checkpoint and partial-tail seats -- does position 11 of the
# request's table hold a real block, a null block, or a cached one?), (2)
# MambaSpec / mamba_cache_mode, (3) the runner's _update_states cached-
# request count update and its preprocess/postprocess call sites with the
# mode gating. In-image transient: docker run --rm --network none over the
# image OWN bytes; NO engine boot, NO GPU, W14 untouched.
P=/root/build/r428_preflight
IMG=${1:-vllm-arc:v0.30.0-b70-p74t}
mkdir -p "$P"
docker run --rm --network none --entrypoint /bin/bash "$IMG" -c '
SP=/opt/venv/lib/python3.12/site-packages
md5f() { echo "FILE $1 md5=$(md5sum $SP/$1 | cut -d" " -f1) lines=$(wc -l < $SP/$1)"; }
rng() { echo "=== $1 [$2,$3]"; sed -n "$2,$3p" "$SP/$1" | cat -n | sed "s/^ *\([0-9]*\)/L\1+$(( $2 - 1 ))\t/"; }
rng vllm/v1/core/single_type_kv_cache_manager.py 1444 2130
md5f vllm/v1/kv_cache_interface.py
echo "=== kv_cache_interface: MambaSpec + the cache mode"
grep -n "class MambaSpec\|class MambaCacheMode\|mamba_cache_mode\|num_speculative_blocks\|def mamba_cache_mode\|ALIGN\|ALL =\|NONE =" $SP/vllm/v1/kv_cache_interface.py | cut -c1-200
rng vllm/v1/worker/gpu_model_runner.py 1376 1430
echo "=== gpu_model_runner: the mamba preprocess/postprocess call sites"
grep -n "preprocess_mamba\|postprocess_mamba\|mamba_cache_mode\|MambaCacheMode\|align_ctx\|postprocess_align" $SP/vllm/v1/worker/gpu_model_runner.py | cut -c1-200
echo "=== the config: which mamba cache mode does the qwen3.8 model get"
grep -rn "mamba_cache_mode\|MambaCacheMode" $SP/vllm/config/ $SP/vllm/model_executor/models/qwen3_next.py $SP/vllm/model_executor/layers/mamba/mamba_utils.py 2>/dev/null | cut -c1-200 | head -40
echo "=== the fork kit: the hybrid snap glue (the fused precopy host side)"
md5f vllm_gaudi/xpu/patches/mamba_hybrid_snap_glue.py
grep -n "def \|align\|null" $SP/vllm_gaudi/xpu/patches/mamba_hybrid_snap_glue.py | cut -c1-200 | head -80
' > "$P/connector10.txt" 2>&1 || true
echo "CONNECTOR10_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
wc -l "$P/connector10.txt"
md5sum "$P/connector10.txt"
