#!/bin/bash
# r361_w14_recreate.sh -- recreate the W14 incumbent container after the
# 2026-12-05 rm (the wedge-recovery error: `docker rm -f radiance-test`
# destroyed the container that r262's restart-only restore assumes).
# r262 cannot recreate (its line 56 is restart||start); this script is the
# one-time recreation, byte-faithful to w14_boot.sh fullres -- the creation
# recipe PROVEN by the posture match: every incumbent serve snapshot
# (logs/w14_restore_*/serve_posture_before.log) prints
#   "expert offload: 299 slots/layer (17.45 GiB arena for 48 layers), 8 pinned"
# and fullres ARENA_GIB=17.5 -> 17.5*2^30/48/1305600 = 299 slots, PINNED=8.
# NOT card2 (arena8/pinned40 would print 8 GiB/40 pinned), NOT next_leg
# (arena8, no PINNED). All 19 overlay cp sources verified on the host
# 2026-12-05 (md5s banked by this run).
# Flow: preflight (no arc leg, no stuck r262 poller, no existing container,
# all cp sources) -> docker run (w14_boot.sh fullres env verbatim) ->
# the full overlay cp sequence (last-wins order preserved: ops/qsa.py ends
# at w14/ops_qsa.py bytes, patches.py at w13h bytes, qsa_ops.so at /root) ->
# py_compile gate -> heat sidecar + (48,512) assert -> GPU-free wait ->
# serve via the CLEAN recipe (w14_serve_only.sh, GMU 0.955 -- identical to
# w14_boot's fullres serve line) -> health poll -> one real generation ->
# posture proof (the slots/layer line must read 299/8 pinned).
# Exit: 0 healthy+generating, 1 fail, 3 refused (arc leg in flight),
# 4 refused (stuck r262 poller), 5 refused (container already present),
# 6 refused (missing cp source).
set -uo pipefail
R=/root/build
LOGDIR=$R/logs
STAMP=$(date -u +%Y%m%d_%H%M%S)
EV=$LOGDIR/w14_recreate_$STAMP
mkdir -p "$EV"

if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
  echo "W14_RECREATE_REFUSED (arc leg in flight -- its trap owns the restore)"
  exit 3
fi
if pgrep -f 'r262_w14_restore' >/dev/null 2>&1; then
  echo "W14_RECREATE_REFUSED (stuck r262 poller still running -- kill it by PID first)"
  exit 4
fi
if docker ps -a --format '{{.Names}}' 2>/dev/null | grep -q '^radiance-test$'; then
  echo "W14_ALREADY_PRESENT $(date -u +%Y-%m-%dT%H:%M:%SZ) (never rm in a script -- operator decides)"
  exit 5
fi

V=/opt/venv/lib/python3.12/site-packages/vllm_gaudi/models/qwen4_exp/xpu
X=/opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu
O=/opt/venv/lib/python3.12/site-packages/vllm_gaudi/ops
G=/opt/venv/lib/python3.12/site-packages/vllm_gaudi

# preflight: every w14_boot.sh cp source must exist
MISSING=0
for f in \
  $R/radiance_stage/chat_template_qwen38_high.jinja \
  $R/w13g/expert_offload.py $R/w13g/w12_lru.py \
  $R/w13/mtp.py $R/w13j/draft_quant.py \
  $R/w8b/ple_layer.py $R/w8b/model_state.py \
  $R/w10d/qsa.py $R/w8b/indexer_qsa.py $R/w8b/host_view_ext.cpp \
  $R/w13j/ops_qsa.py $R/w14/ops_qsa.py $R/qsa_ops.so \
  $R/w8b/patches.py $R/w8b/__init__.py \
  $R/w13h/patches.py $R/w13h/init__.py $R/w13h/ar_quant.py \
  $R/heat_profile_boot53f.bak; do
  [ -f "$f" ] || { echo "MISSING_SOURCE $f"; MISSING=1; }
done
[ "$MISSING" = 0 ] || { echo "W14_RECREATE_REFUSED (missing cp source)"; exit 6; }

# 1. create the container (w14_boot.sh fullres env verbatim: ARENA 17.5 /
#    PINNED 8 -- the posture the incumbent snapshots prove)
docker run -td --privileged --name radiance-test \
  --device /dev/dri -v /dev/dri:/dev/dri \
  --network host --ipc host \
  -e CCL_TOPO_FABRIC_VERTEX_CONNECTION_CHECK=0 \
  -e CCL_TOPO_P2P_ACCESS=1 \
  -e CCL_SYCL_ALLGATHERV_TMP_BUF=0 \
  -e CCL_ENABLE_SYCL_KERNELS=1 \
  -e CCL_ZE_IPC_EXCHANGE=pidfd \
  -e CCL_SYCL_ALLREDUCE_TMP_BUF=0 \
  -e CCL_SYCL_ALLGATHERV_SCALEOUT_THRESHOLD=1048576 \
  -e CCL_SYCL_ALLGATHERV_SMALL_THRESHOLD=131072 \
  -e ZE_AFFINITY_MASK=0,1 \
  -e TRANSFORMERS_OFFLINE=1 \
  -e HF_HUB_OFFLINE=1 \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
  -e PYTORCH_XPU_ALLOC_CONF=expandable_segments:True \
  -e VLLM_RPC_TIMEOUT=60000 \
  -e VLLM_GUIDED_DECODING_BACKEND=xgrammar \
  -e VLLM_XPU_ENABLE_XPU_GRAPH=1 \
  -e VLLM_QUANTIZE_Q40_LIB= \
  -e PIP_CONSTRAINT=/opt/radiance-v0.30.0.constraints.txt \
  -e VLLM_PLE_NVME_DIR=/pleoffload \
  -e IEXP_EXPERT_OFFLOAD=1 \
  -e IEXP_EXPERT_ARENA_GIB=17.5 \
  -e IEXP_EXPERT_PINNED=8 \
  -e IEXP_W8B=1 \
  -e IEXP_W8B_FP32=0 \
  -e IEXP_W8B_GRAPH=1 \
  -e IEXP_W8C_TRACE=0 \
  -e IEXP_W8B_PROMOTE=0 \
  -e IEXP_W8E2=0 -e IEXP_W12=1 -e IEXP_W12_KMAX=128 -e IEXP_W12_STREAM=1 -e IEXP_AR_QUANT=1 -e IEXP_W13_TIMER=1 -e IEXP_W13B=1 \
  -e IEXP_W8E2_SWAP=12 \
  -e IEXP_W8H_TIMELINE=1 \
  -e IEXP_W8K_VERIFY_MAXQ=4 \
  -e IEXP_W8K_VERIFY_MAXREQS=2 \
  -e IEXP_W8L=1 \
  -e IEXP_W8M=1 -e IEXP_EXPERT_HEAT=/root/heat/model-expertprofile.safetensors \
  -e IEXP_QSA_CFG=16,16,4,2 \
  -e IEXP_QSA_DENSE=1 \
  -e IEXP_QSA_ESIMD=1 \
  -e LD_LIBRARY_PATH=/opt/venv/lib:/opt/venv/lib/python3.12/site-packages/torch/lib \
  -e TRITON_CACHE_DIR=/root/.triton_cache \
  -v $R/triton_cache:/root/.triton_cache \
  -e TORCHINDUCTOR_CACHE_DIR=/root/.inductor_cache \
  -v $R/inductor_cache:/root/.inductor_cache \
  -e NEO_CACHE_DIR=/root/.neo_cache \
  -e NEO_CACHE_PERSISTENT=1 \
  -v $R/neo_cache:/root/.neo_cache \
  -v /models/flash-next-mxfp4-gptq-plefix:/models/target:ro \
  -v /pleoffload:/pleoffload:ro \
  -v /lru_store:/lru_store:ro \
  --entrypoint /bin/bash \
  vllm-gaudi-radiance:v0.30.0
echo "W14_CONTAINER_CREATED $(date -u +%Y-%m-%dT%H:%M:%SZ)"
docker inspect radiance-test --format '{{json .Config.Env}}' > "$EV/env.json" 2>&1 || true

# 2. the overlay (w14_boot.sh cp sequence verbatim, last-wins order kept)
docker cp $R/radiance_stage/chat_template_qwen38_high.jinja \
  radiance-test:/root/chat_template_qwen38_high.jinja
docker cp $R/w13g/expert_offload.py  radiance-test:$V/expert_offload.py
docker exec radiance-test mkdir -p $X
docker exec radiance-test touch $X/__init__.py
docker cp $R/w13g/w12_lru.py radiance-test:$X/w12_lru.py
docker cp $R/w13/mtp.py radiance-test:$V/mtp.py
docker cp $R/w13j/draft_quant.py radiance-test:$V/draft_quant.py
docker cp $R/w8b/ple_layer.py   radiance-test:$V/ple_layer.py
docker cp $R/w8b/model_state.py radiance-test:$V/model_state.py
docker cp $R/w10d/qsa.py      radiance-test:$V/qsa.py
docker cp $R/w8b/indexer_qsa.py radiance-test:$V/indexer_qsa.py
docker cp $R/w8b/host_view_ext.cpp radiance-test:$V/host_view_ext.cpp
docker cp $R/w8b/ops_qsa.py  radiance-test:$V/ops/qsa.py
# W13J: fused QSA topk+expand (bit-exact vs torch.topk chain, probe10)
docker cp $R/w13j/ops_qsa.py radiance-test:$V/ops/qsa.py
docker cp $R/w14/ops_qsa.py radiance-test:$V/ops/qsa.py
docker cp $R/qsa_ops.so radiance-test:/root/qsa_ops.so
docker cp $R/w8b/patches.py radiance-test:$G/patches.py
docker cp $R/w8b/__init__.py radiance-test:$G/__init__.py
docker cp $R/w13h/patches.py radiance-test:$G/patches.py
docker cp $R/w13h/init__.py radiance-test:$G/__init__.py
docker cp $R/w13h/ar_quant.py radiance-test:$O/ar_quant.py

# 3. compile gate + md5 record (w14_boot.sh gates verbatim)
docker exec radiance-test /opt/venv/bin/python -m py_compile \
  $V/expert_offload.py $X/w12_lru.py $V/ple_layer.py $V/mtp.py \
  $V/draft_quant.py $V/qsa.py $V/ops/qsa.py $O/ar_quant.py \
  $G/patches.py $G/__init__.py \
  || { echo "W14_RECREATE_FAIL PY_COMPILE"; exit 1; }
docker exec radiance-test md5sum \
  $V/expert_offload.py $X/w12_lru.py $O/ar_quant.py $G/patches.py \
  $G/__init__.py $V/ple_layer.py $V/mtp.py $V/draft_quant.py \
  $V/qsa.py $V/ops/qsa.py > "$EV/overlay_md5.txt" 2>&1 || true
echo "W14_OVERLAY_STAGED"

# 4. heat sidecar + its (48,512) assert (w14_boot.sh verbatim)
docker exec radiance-test mkdir -p /root/heat
docker cp $R/heat_profile_boot53f.bak radiance-test:/root/heat/model-expertprofile.safetensors
docker exec radiance-test /opt/venv/bin/python -c "from safetensors.numpy import load_file; a=load_file('/root/heat/model-expertprofile.safetensors'); assert a['expert_routing_counts'].shape==(48,512); print('SIDECAR_IN_POSTURE_OK', int(a['expert_routing_counts'].sum()))" \
  || { echo "W14_RECREATE_FAIL SIDECAR_STAGE"; exit 1; }

# 5. wait for both cards to release their memory (r262 law)
mem_used() {  # $1 = device index -> used MiB (integer), empty on error
  xpu-smi dump --device "$1" --metrics MEMORY --number 1 2>/dev/null \
    | tail -1 | awk -F',' '{printf "%d", $5}'
}
i=0
while [ $i -lt 18 ]; do
  U0=$(mem_used 0); U1=$(mem_used 1)
  [ -n "${U0:-}" ] && [ -n "${U1:-}" ] && [ "$U0" -lt 2000 ] && [ "$U1" -lt 2000 ] && break
  i=$((i + 1)); sleep 5
done
echo "W14_GPU_MEM_BEFORE_BOOT dev0=${U0:-?}MiB dev1=${U1:-?}MiB"

# 6. serve via the CLEAN recipe (w14_serve_only.sh = the incumbent serve)
nohup bash $R/w14_serve_only.sh > "$EV/w14_serve_only.out" 2>&1 &
echo "W14_SERVE_LAUNCHED $(date -u +%Y-%m-%dT%H:%M:%SZ) log=$EV/w14_serve_only.out"

# 7. health (a healthy boot takes ~5 min; allow 14)
health() { curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1; }
i=0
while [ $i -lt 84 ]; do
  health && break
  if docker exec radiance-test bash -c 'grep -q "Traceback" /root/serve_posture.log' 2>/dev/null; then
    echo "W14_RECREATE_FAIL TRACEBACK:"
    docker exec radiance-test bash -c 'grep -B2 -A8 "Traceback" /root/serve_posture.log | head -25' | tee "$EV/traceback.txt"
    exit 1
  fi
  i=$((i + 1)); sleep 10
done
if ! health; then
  echo "W14_RECREATE_FAIL $(date -u +%Y-%m-%dT%H:%M:%SZ) (no health after $((i * 10)) s)"
  docker exec radiance-test bash -c 'ls -la --time-style=full-iso -d /tmp/iexp_host_view_* 2>/dev/null; tail -6 /root/serve_posture.log | cut -c1-200' 2>&1 | tee "$EV/after_fail.txt"
  exit 1
fi
echo "W14_HEALTH_OK $(date -u +%Y-%m-%dT%H:%M:%SZ)"

# 8. one real generation (health alone is an existence-only signal)
sleep 5
GEN=$(docker exec radiance-test curl -s -m 180 http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-flashnext","prompt":"The capital of Finland is","max_tokens":8,"temperature":0}' 2>/dev/null)
echo "$GEN" | python3 -c '
import json, sys
try:
    d = json.load(sys.stdin)
    c = d["choices"][0]
    print("W14_GEN_OK text=%r finish=%s" % (c["text"][:60], c.get("finish_reason")))
except Exception as e:  # noqa: BLE001
    print("W14_GEN_FAIL %r" % (e,)); sys.exit(1)
' | tee "$EV/gen.txt"
RC=${PIPESTATUS[0]}

# 9. posture proof: the incumbent's own slots/layer line (299 / 17.45 GiB /
#    8 pinned per every serve snapshot) must be reproduced
POSTURE=$(docker exec radiance-test bash -c 'grep -m1 "slots/layer" /root/serve_posture.log' 2>/dev/null || true)
echo "W14_POSTURE $POSTURE" | tee "$EV/posture.txt"
if echo "$POSTURE" | grep -q "299 slots/layer" && echo "$POSTURE" | grep -q "8 pinned"; then
  echo "W14_POSTURE_MATCH_OK"
else
  echo "W14_POSTURE_MISMATCH (expected 299 slots/layer + 8 pinned)"
  RC=1
fi

docker exec radiance-test bash -c 'for d in /tmp/iexp_host_view_*; do [ -d "$d" ] || continue; echo "== $d"; ls -la --time-style=full-iso "$d"; done' \
  > "$EV/host_view_dirs_after.txt" 2>&1 || true
docker exec radiance-test bash -c 'ps -eo pid,comm | grep VLLM::' > "$EV/pids_after.txt" 2>&1 || true
echo "W14_RECREATE_FINAL rc=$RC evidence=$EV"
exit "$RC"
