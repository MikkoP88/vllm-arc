#!/bin/bash
# r417_upstream_base.sh -- the upstream-vLLM base-test comparison leg
# (OWNER DIRECTIVE 2026-12-11: "run base test using qwen3.8-27b model and
# compare values features against this fork vllm").
#
# Runs UPSTREAM vLLM (the official vllm/vllm-openai-xpu image -- upstream's
# own XPU platform, the r415 Lane 2) on the SAME rig, SAME model, SAME
# instruments as the fork's banked champion values (cert32):
#   - posture A = champion parity: TP2, GMU 0.8, maxlen 262144, MNBT 8192,
#     maxseqs 64, kv fp8_e4m3, checkpoint-native quant (NO --quantization
#     override: the r358c law -- an override can NULLIFY the parsed
#     compressed-tensors config).
#   - posture B (only if A dies, honest RED): auto KV, maxlen 32768.
# Instruments (both run INSIDE the container over 127.0.0.1:8000, the same
# bytes the fork's banks rode): arc_pybench.py cells k1k-c1/c4/c8,
# k8k-c1/c4, k32k-c1/c4 + bench_run7n.py (agg 4x256 x2 + solo x2).
# The fork's values come from the banked cert32 records (docs/reports +
# the banked matrix logs) -- same instruments, banked bytes.
#
# Laws carried: W14 restored at EXIT via the CLEAN recipe (guarded trap --
# the flag file means restore ONLY when this leg actually stopped W14);
# foreign containers never touched; radiance-test stopped ONLY for the
# GPU window (docker stop, the standard pre-leg step; r262 brings it
# back); the model mounted at /models/target:ro (the fork mount law,
# keeps both batteries byte-compatible); kill by PID then container NAME
# (arc-r417) only; logs host-side via the leg-dir bind; no addresses.
#
# Gates emitted (every absence check greps with || true -- pipefail law):
#   R417_SURVEY_OK          version + arch + quant-list evidence captured
#   R417_IMAGE_OK
#   R417_W14_DOWN           radiance-test stopped for the window
#   R417_BOOT_A_OK|DEAD     posture A verdict (+ reason tail on death)
#   R417_HEALTH_OK posture=A|B   /v1/models identity gate
#   R417_PROBE_OK|FAIL      one real greedy generation
#   R417_PYBENCH_DONE|PARTIAL   cells emitted
#   R417_RUN7N_DONE|PARTIAL     battery completed
#   R417_CONTAINER_DOWN     the upstream container stopped + removed
#   R417_DONE               leg complete (the EXIT trap then restores W14)

set -uo pipefail

D=/root/build/r417_upstream_base
R=/root/build
UP_IMAGE="vllm/vllm-openai-xpu:latest"
UP_NAME="arc-r417"
MODEL_SRC="/models/qwen3.8-27b-fp8"
SERVED="qwen3.8-27b-fp8"
mkdir -p "$D"

log() { echo "[r417] $(date -u +%H:%M:%SZ) $*" >> "$D/leg.log"; }

# ---- the guarded W14 restore (runs on EVERY exit path) -------------------
w14_restore() {
  if [ ! -f "$D/w14_stopped" ]; then
    return  # we never stopped it -- nothing to restore
  fi
  if [ -f "$R/r417_restore_in_flight" ]; then
    echo "W14_RESTORE_SKIPPED (already in flight)"
    return
  fi
  touch "$R/r417_restore_in_flight"
  bash "$R/r262_w14_restore.sh" > "$D/w14_restore.log" 2>&1
  rc=$?
  rm -f "$R/r417_restore_in_flight"
  echo "W14_RESTORE rc=$rc $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  grep -E "W14_HEALTH_OK|W14_GEN_OK|W14_FINAL" "$D/w14_restore.log" 2>/dev/null || true
}
trap w14_restore EXIT

# ---- stage 0: pre-flight gates ------------------------------------------
h=$(docker exec radiance-test curl -s -o /dev/null -w '%{http_code}' \
  127.0.0.1:8000/v1/models 2>/dev/null || true)
if [ "$h" != "200" ]; then
  echo "R417_PREFLIGHT_FAIL W14 health '$h' (radiance-test must be green first)"
  exit 1
fi
echo "R417_W14_HEALTH_200 pre-flight"

img_id=$(docker images --format '{{.ID}}' "$UP_IMAGE" | head -1)
if [ -z "$img_id" ]; then
  echo "R417_PREFLIGHT_FAIL upstream image absent (pull it first)"
  exit 1
fi
echo "R417_IMAGE id=${img_id:7:19}"

for f in arc_pybench.py bench_run7n.py; do
  if [ ! -f "$D/$f" ]; then
    echo "R417_PREFLIGHT_FAIL instrument $f missing from $D"
    exit 1
  fi
done
if [ ! -f "$MODEL_SRC/config.json" ]; then
  # the docker -v auto-create hazard: a missing source mounts as an EMPTY dir
  echo "R417_PREFLIGHT_FAIL model dir $MODEL_SRC missing config.json"
  exit 1
fi

# ---- stage 1: image survey (from the IMAGE BYTES) -----------------------
docker run --rm --entrypoint /bin/bash "$UP_IMAGE" -c 'python3 - <<PYEOF
import vllm
print("UPSTREAM_VLLM_VERSION", vllm.__version__)
import inspect
import vllm.model_executor.models.registry as reg
src = open(reg.__file__, encoding="utf-8").read()
for arch in ("Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM",
             "Qwen3_5MtpForCausalLM", "MTPModel"):
    print("ARCH_HIT", arch, src.count(arch))
import vllm.platforms.xpu as xpu
xsrc = inspect.getsource(xpu)
import re
m = re.search(r"supported_quantization[^]]*]", xsrc)
print("XPU_SUPPORTED_QUANT", m.group(0) if m else "not-found-inline")
PYEOF' > "$D/survey.log" 2>&1
if grep -q '^UPSTREAM_VLLM_VERSION' "$D/survey.log" 2>/dev/null; then
  cat "$D/survey.log"
  echo "R417_SURVEY_OK"
  echo "R417_IMAGE_OK"
else
  echo "R417_SURVEY_FAIL (survey.log banked)"
  cat "$D/survey.log" 2>/dev/null || true
  exit 1
fi

# ---- stage 2: the GPU window --------------------------------------------
docker stop -t 30 radiance-test > /dev/null 2>&1
touch "$D/w14_stopped"
echo "R417_W14_DOWN"
log "radiance-test stopped for the window (r262 restores at EXIT)"

docker rm -f "$UP_NAME" > /dev/null 2>&1 || true
docker run -d --name "$UP_NAME" \
  --privileged --network host --ipc host \
  --shm-size 16g \
  -v "$MODEL_SRC":/models/target:ro \
  -v "$D":/leg:rw \
  -e ZE_AFFINITY_MASK=0,1 \
  --entrypoint /bin/bash "$UP_IMAGE" -c 'sleep infinity' > /dev/null
log "upstream container up (id in docker ps)"

# identity check helper (python urllib -- no curl dependency)
ident() {
  docker exec "$UP_NAME" python3 -c 'import json,urllib.request
try:
    r = urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=10)
    d = r.read().decode()
    print("IDENT_HIT" if "qwen3.8-27b-fp8" in d else "IDENT_MISS")
except Exception:
    print("IDENT_DOWN")' 2>/dev/null
}
alive() {  # is the serve process still up inside the container?
  docker exec "$UP_NAME" bash -c 'p=$(cat '"$1"' 2>/dev/null); \
    [ -n "$p" ] && kill -0 "$p" 2>/dev/null && echo ALIVE || echo DEAD' \
    2>/dev/null
}

wait_health() {  # $1=pidfile  -> sets HEALTH=1 on identity hit
  HEALTH=0
  for i in $(seq 1 150); do
    sleep 10
    r=$(ident)
    if [ "$r" = "IDENT_HIT" ]; then HEALTH=1; return; fi
    if [ "$(alive "$1")" = "DEAD" ]; then return; fi
  done
}

# posture A: champion parity
docker exec "$UP_NAME" bash -c 'nohup python3 -m vllm.entrypoints.openai.api_server \
  --model /models/target --served-model-name qwen3.8-27b-fp8 \
  --tensor-parallel-size 2 --gpu-memory-utilization 0.8 \
  --max-model-len 262144 --max-num-batched-tokens 8192 --max-num-seqs 64 \
  --kv-cache-dtype fp8_e4m3 --port 8000 \
  > /leg/serveA.log 2>&1 & echo $! > /leg/a.pid' > /dev/null 2>&1
log "posture A launched (champion parity)"
wait_health /leg/a.pid
if [ "$HEALTH" = "1" ]; then
  echo "R417_HEALTH_OK posture=A"
  echo "R417_BOOT_A_OK"
else
  tail -50 "$D/serveA.log" > "$D/serveA_death_tail.log" 2>/dev/null || true
  echo "R417_BOOT_A_DEAD (serveA_death_tail.log banked)"
  log "posture A DEAD -- fallback posture B"
fi

if [ "$HEALTH" != "1" ]; then
  # posture B: honest fallback (auto KV, 32k len, defaults elsewhere)
  docker exec "$UP_NAME" bash -c 'nohup python3 -m vllm.entrypoints.openai.api_server \
    --model /models/target --served-model-name qwen3.8-27b-fp8 \
    --tensor-parallel-size 2 --max-model-len 32768 --port 8000 \
    > /leg/serveB.log 2>&1 & echo $! > /leg/b.pid' > /dev/null 2>&1
  log "posture B launched (defaults)"
  wait_health /leg/b.pid
  if [ "$HEALTH" = "1" ]; then
    echo "R417_HEALTH_OK posture=B"
    echo "R417_BOOT_B_OK"
  else
    tail -50 "$D/serveB.log" > "$D/serveB_death_tail.log" 2>/dev/null || true
    echo "R417_BOOT_B_DEAD (serveB_death_tail.log banked)"
    echo "R417_DONE upstream DEAD both postures"
    exit 2  # the EXIT trap still restores W14
  fi
fi

# the health'd posture's log (evidence source)
if grep -qs "Application startup complete" "$D/serveA.log"; then
  SERVELOG="serveA.log"; POSTURE="A"
else
  SERVELOG="serveB.log"; POSTURE="B"
fi
log "evidence log = $SERVELOG (posture $POSTURE)"

# boot evidence census (counts banked in leg.log)
for pat in "Using Flash Attention backend" "Using Triton backend" \
  "Using TurboQuant" "quantization=" "kv_cache_dtype" "GPU KV cache size" \
  "mamba" "chunk_gdn" "Mamba2" "torch.compile"; do
  n=$(grep -c "$pat" "$D/$SERVELOG" 2>/dev/null || true)
  log "BOOT_EVIDENCE pat='$pat' count=$n"
done
cp "$D/$SERVELOG" "$D/serve_health.log"

# ---- stage 3: quality probe (non-vacuous greedy generation) -------------
# (docker exec -i: the heredoc must reach stdin -- without -i python reads
#  EOF and the probe fails vacuously; the r224 law)
docker exec -i "$UP_NAME" python3 - <<'PYEOF' > "$D/probe.log" 2>&1
import json, urllib.request
body = {"model": "qwen3.8-27b-fp8",
        "messages": [{"role": "user", "content":
          "Describe the northern lights in two sentences."}],
        "max_tokens": 64, "temperature": 0.0}
req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=300))
txt = r["choices"][0]["message"]["content"]
print("PROBE_HTTP_OK")
print("PROBE_TEXT_LEN", len(txt))
print("PROBE_TOKENS", r["usage"]["completion_tokens"],
      "finish", r["choices"][0].get("finish_reason"))
print("PROBE_TEXT", repr(txt[:300]))
PYEOF
if grep -q '^PROBE_HTTP_OK' "$D/probe.log" 2>/dev/null; then
  echo "R417_PROBE_OK"
else
  echo "R417_PROBE_FAIL (probe.log banked)"
fi
cat "$D/probe.log" 2>/dev/null || true

# ---- stage 4: the batteries (the fork's banked instruments) -------------
docker cp "$D/arc_pybench.py" "$UP_NAME":/tmp/arc_pybench.py
docker cp "$D/bench_run7n.py" "$UP_NAME":/tmp/bench_run7n.py

# pybench cells: the champion-report rows (solo 1K/8K/32K + conc 4/8)
for cell in k1k-c1 k1k-c4 k1k-c8 k8k-c1 k8k-c4 k32k-c1 k32k-c4; do
  log "pybench cell $cell start"
  docker exec "$UP_NAME" bash -c "cd /tmp && python3 arc_pybench.py up $cell" \
    >> "$D/pybench.log" 2>&1 || log "pybench cell $cell raised (kept)"
done
n_cells=$(grep -c '^CELL ' "$D/pybench.log" 2>/dev/null || true)
if [ "$n_cells" -ge 7 ]; then
  echo "R417_PYBENCH_DONE cells=$n_cells"
else
  echo "R417_PYBENCH_PARTIAL cells=$n_cells (kept honest)"
fi
grep '^CELL ' "$D/pybench.log" 2>/dev/null || true

# run7n: the ship-posture speed matrix (agg 4x256 x2 + solo x2, temp 0)
docker exec "$UP_NAME" bash -c "cd /tmp && python3 bench_run7n.py" \
  >> "$D/run7n.log" 2>&1 || log "run7n raised (kept)"
if grep -q '^BENCH_RUN7N_DONE' "$D/run7n.log" 2>/dev/null; then
  echo "R417_RUN7N_DONE"
else
  echo "R417_RUN7N_PARTIAL (run7n.log banked)"
fi
grep -E '^agg|^solo200|^BENCH_RUN7N_DONE' "$D/run7n.log" 2>/dev/null || true

# ---- stage 5: teardown --------------------------------------------------
for p in a b; do
  pid=$(docker exec "$UP_NAME" cat /leg/$p.pid 2>/dev/null | tr -dc '0-9' || true)
  if [ -n "$pid" ]; then
    docker exec "$UP_NAME" kill -9 "$pid" 2>/dev/null || true
  fi
done
docker stop -t 20 "$UP_NAME" > /dev/null 2>&1 || true
docker rm -f "$UP_NAME" > /dev/null 2>&1 || true
echo "R417_CONTAINER_DOWN"
log "upstream container down"

echo "R417_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) posture=$POSTURE"
exit 0
