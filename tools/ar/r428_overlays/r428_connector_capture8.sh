#!/bin/bash
# r428 -- THE CONNECTOR-GATING PRE-SOURCE CAPTURE, take 8: the WORKER-SIDE
# context-manager BODIES. Take 7 found the seats (wait_for_save called at
# vllm/v1/worker/kv_connector_model_runner_mixin.py 62 + 95 and
# vllm/v1/worker/gpu/kv_connector.py 111; the scheduler attaches the
# adapter meta unconditionally at scheduler.py 1435-1437; the adapter
# returns an EMPTY LMCacheConnectorMetadata object when no row survives
# skip_save -- never None). THE QUESTION the crossing-step skew law turns
# on: is wait_for_save invoked on a step whose metadata carries ZERO rows
# (the mamba re-serve sweep would then bank a late boundary in-window --
# the r427 shape) or is the connector context manager skipped (the entry
# waits for the next step that carries a row -- the r426 shape)? This
# prints the bodies verbatim. In-image transient: docker run --rm
# --network none over the image OWN bytes; NO engine boot, NO GPU, W14
# untouched.
P=/root/build/r428_preflight
IMG=${1:-vllm-arc:v0.30.0-b70-p74t}
mkdir -p "$P"
docker run --rm --network none --entrypoint /bin/bash "$IMG" -c '
SP=/opt/venv/lib/python3.12/site-packages
md5f() { echo "FILE $1 md5=$(md5sum $SP/$1 | cut -d" " -f1) lines=$(wc -l < $SP/$1)"; }
whole() { md5f "$1"; echo "=== $1 (whole file)"; cat -n "$SP/$1"; }
rng() { echo "=== $1 [$2,$3]"; sed -n "$2,$3p" "$SP/$1" | cat -n | sed "s/^ *\([0-9]*\)/L\1+$(( $2 - 1 ))\t/"; }
whole vllm/v1/worker/kv_connector_model_runner_mixin.py
whole vllm/v1/worker/gpu/kv_connector.py
md5f vllm/v1/worker/gpu_model_runner.py
echo "=== gpu_model_runner: every connector seat"
grep -n "maybe_get_kv_connector\|kv_connector_metadata\|wait_for_save\|get_kv_transfer_group\|clear_connector_metadata" $SP/vllm/v1/worker/gpu_model_runner.py | cut -c1-220
rng vllm/v1/worker/gpu_model_runner.py 4205 4225
rng vllm/v1/worker/gpu_model_runner.py 4425 4475
rng vllm/v1/worker/gpu_model_runner.py 4760 4800
echo "=== the kit adapter: its connector classes"
grep -n "^class " $SP/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py | cut -c1-200
echo "=== the scheduler-side wrapper"
md5f vllm/v1/core/sched/scheduler.py
sed -n "1455,1462p" $SP/vllm/v1/core/sched/scheduler.py | cat -n
' > "$P/connector8.txt" 2>&1 || true
echo "CONNECTOR8_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
wc -l "$P/connector8.txt"
md5sum "$P/connector8.txt"
