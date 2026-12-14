#!/bin/bash
# r428 -- THE MAMBA BLOCK-LAYOUT PRE-SOURCE CAPTURE, take 9: the facts the
# crossing-step boundary law turns on. The glue (mamba_lmcache_glue.py
# 306-353, pinned last take) fires a carry when the running block advances
# (curr_state_idx != prev_state_idx) and snapshots
# block_ids[S // block_size - 1] labeled B = (S // block_size) * block_size
# with S = req_state.num_computed_tokens at the step's preprocess. The
# design comment: "block j holds the state after (j+1)*block_size tokens
# once written". For the decode page crossing (prompt 14,931, page 1152,
# boundary 14,976) the first carry step has S in {14973..14976} (spec k=3
# -> 4 scheduled tokens): S=14976 reads block 12 (the finished running
# block); S in {14973,14974,14975} reads block 11 labeled B=13824 -- a
# block the 3-chunk prefill (8064/4608/2259 -> running blocks 6/10/12)
# NEVER wrote. This pins from the image OWN bytes: (1) mamba_utils.py whole
# (the copy/spec-block layout), (2) every num_computed_tokens write in the
# worker and the scheduler (is the worker's count per-step fresh?), (3) the
# mamba single-type manager (how block_ids grow), (4) the kit fused precopy
# (token_bias semantics). In-image transient: docker run --rm --network
# none over the image OWN bytes; NO engine boot, NO GPU, W14 untouched.
P=/root/build/r428_preflight
IMG=${1:-vllm-arc:v0.30.0-b70-p74t}
mkdir -p "$P"
docker run --rm --network none --entrypoint /bin/bash "$IMG" -c '
SP=/opt/venv/lib/python3.12/site-packages
md5f() { echo "FILE $1 md5=$(md5sum $SP/$1 | cut -d" " -f1) lines=$(wc -l < $SP/$1)"; }
whole() { md5f "$1"; echo "=== $1 (whole file)"; cat -n "$SP/$1"; }
whole vllm/v1/worker/mamba_utils.py
md5f vllm/v1/worker/gpu_model_runner.py
echo "=== gpu_model_runner: every num_computed_tokens write/seat"
grep -n "num_computed_tokens" $SP/vllm/v1/worker/gpu_model_runner.py | cut -c1-200
md5f vllm/v1/core/sched/scheduler.py
echo "=== scheduler: every num_computed_tokens seat"
grep -n "num_computed_tokens" $SP/vllm/v1/core/sched/scheduler.py | cut -c1-200
md5f vllm/v1/core/sched/spec_decode.py 2>/dev/null || echo "NO spec_decode.py"
echo "=== spec_decode (or its successor): num_computed_tokens seats"
grep -rn "num_computed_tokens" $SP/vllm/v1/core/sched/ | grep -v "scheduler.py" | cut -c1-220 | head -60
md5f vllm/v1/core/single_type_kv_cache_manager.py
echo "=== single_type_kv_cache_manager: the mamba manager"
grep -n "class \|block_size\|num_computed_tokens\|def " $SP/vllm/v1/core/single_type_kv_cache_manager.py | cut -c1-200
echo "=== the kit: fused precopy + token_bias semantics"
grep -rn "def run_fused_precopy\|token_bias\|num_accepted_tokens" $SP/vllm_gaudi/xpu/patches/*.py $SP/vllm_gaudi/xpu/patches/lmcint/*.py | cut -c1-220 | head -60
echo "=== the adapter: the stash + row-loop head (the sweep inputs)"
sed -n "4134,4215p" $SP/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py | cat -n | sed "s/^ *\([0-9]*\)/L\1+4133\t/"
' > "$P/connector9.txt" 2>&1 || true
echo "CONNECTOR9_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
wc -l "$P/connector9.txt"
md5sum "$P/connector9.txt"
