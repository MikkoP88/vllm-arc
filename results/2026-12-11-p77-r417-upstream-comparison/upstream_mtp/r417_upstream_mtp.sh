#!/bin/bash
# r417_upstream_mtp.sh -- the upstream-vLLM POSTURE LADDER of the r417
# comparison (OWNER DIRECTIVE 2026-12-11: "run base test using
# qwen3.8-27b model and compare values features against this fork vllm",
# widened the same day to the fork-vs-upstream strategic diagnostic).
#
# WHY THIS LADDER: the base cell (r417_upstream_base.sh) measured upstream
# with speculative_config=None and dtype auto (bfloat16) at 20.4 tok/s
# solo, while the fork champion rides the checkpoint's NATIVE MTP head at
# k3 (84.6 tok/s) and the fork MTP-off ablation (r417_fork_k0.sh) still
# holds 34.4 tok/s solo. Three upstream postures decompose that gap on
# the SAME posture A flags (fresh container per posture):
#
#   M3  --speculative-config {"method":"mtp","num_speculative_tokens":3}
#        upstream's OWN native-MTP path (the fork champion's mirror: the
#        fp8 checkpoint ships 22 mtp.* tensors, mtp_num_hidden_layers=1;
#        upstream v0.35.0 resolves method "mtp" for model_type qwen3_5 to
#        its Qwen3_5MTP draft). A posture that dies is an honest-RED row
#        (death tail banked), never retried.
#   M1  the same at num_speculative_tokens 1 (the depth curve; run when
#        M3 boots, or as the fallback when M3 dies).
#   UF  the base posture + --dtype float16 (no speculation) -- the dtype
#        confound cell: the fork's certified posture is float16, the
#        upstream base cell resolved bfloat16.
#
# Each posture runs in a FRESH container (docker rm -f between postures =
# the whole process tree + GPU memory released; no orphaned EngineCore /
# worker holder can poison the next posture). The exact serve command of
# every posture is banked as serveM<TAG>.sh (generated here, run inside
# the container).
#
# Instruments: the SAME bytes as the other r417 cells (arc_pybench.py
# cells, bench_run7n.py, r417_probe.py). Laws carried verbatim from the
# base runner: guarded EXIT-trap W14 restore, foreign containers never
# touched, radiance-test stopped ONLY for the GPU window, kill by pidfile
# then container NAME only, logs host-side via the leg-dir bind.
#
# Gates emitted:
#   R417M_PREFLIGHT / R417M_IMAGE / R417M_W14_DOWN
#   R417M_HEALTH_OK depth=K | R417M_BOOT_DEAD depth=K (the MTP ladder)
#   R417M_HEALTH_OK dtype_cell=float16 | R417M_BOOT_DEAD dtype_cell
#   R417M_PROBE_OK|FAIL tag=T / R417M_PYBENCH_DONE|PARTIAL tag=T
#   R417M_RUN7N_DONE|PARTIAL tag=T / R417M_SPECEVID tag=T
#   R417M_CONTAINER_DOWN / R417M_DONE / W14_RESTORE rc

set -uo pipefail

D=/root/build/r417_upstream_mtp
R=/root/build
UP_IMAGE="vllm/vllm-openai-xpu:latest"
MODEL_SRC="/models/qwen3.8-27b-fp8"
SERVED="qwen3.8-27b-fp8"
mkdir -p "$D"

log() { echo "[r417m] $(date -u +%H:%M:%SZ) $*" >> "$D/leg.log"; }

w14_restore() {
  if [ ! -f "$D/w14_stopped" ]; then
    return
  fi
  if [ -f "$R/r417m_restore_in_flight" ]; then
    echo "W14_RESTORE_SKIPPED (already in flight)"
    return
  fi
  touch "$R/r417m_restore_in_flight"
  bash "$R/r262_w14_restore.sh" > "$D/w14_restore.log" 2>&1
  rc=$?
  rm -f "$R/r417m_restore_in_flight"
  echo "W14_RESTORE rc=$rc $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  grep -E "W14_HEALTH_OK|W14_GEN_OK|W14_FINAL" "$D/w14_restore.log" 2>/dev/null || true
}
trap w14_restore EXIT

# ---- stage 0: pre-flight gates ------------------------------------------
h=$(docker exec radiance-test curl -s -o /dev/null -w '%{http_code}' \
  127.0.0.1:8000/v1/models 2>/dev/null || true)
if [ "$h" != "200" ]; then
  echo "R417M_PREFLIGHT_FAIL W14 health '$h' (the prior window's restore must land first)"
  exit 1
fi
echo "R417M_PREFLIGHT W14_HEALTH_200"

img_id=$(docker images --format '{{.ID}}' "$UP_IMAGE" | head -1)
if [ -z "$img_id" ]; then
  echo "R417M_PREFLIGHT_FAIL upstream image absent"
  exit 1
fi
echo "R417M_IMAGE id=${img_id:7:19}"

for f in arc_pybench.py bench_run7n.py r417_probe.py; do
  if [ ! -f "$D/$f" ]; then
    echo "R417M_PREFLIGHT_FAIL instrument $f missing from $D"
    exit 1
  fi
done
md5sum "$D/arc_pybench.py" "$D/bench_run7n.py" "$D/r417_probe.py" 2>/dev/null | tee -a "$D/leg.log"
if [ ! -f "$MODEL_SRC/config.json" ]; then
  echo "R417M_PREFLIGHT_FAIL model dir $MODEL_SRC missing config.json"
  exit 1
fi

# ---- helpers -------------------------------------------------------------
ident() {  # $1 = container name
  docker exec "$1" python3 -c 'import urllib.request
try:
    d = urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=10).read().decode()
    print("IDENT_HIT" if "qwen3.8-27b-fp8" in d else "IDENT_MISS")
except Exception:
    print("IDENT_DOWN")' 2>/dev/null
}
alive() {  # $1 = container, $2 = tag -> the serve pid still up?
  docker exec "$1" bash -c 'p=$(cat /leg/m'"$2"'.pid 2>/dev/null); \
    [ -n "$p" ] && kill -0 "$p" 2>/dev/null && echo ALIVE || echo DEAD' \
    2>/dev/null
}
wait_health() {  # $1 = container, $2 = tag -> HEALTH=1 on identity hit
  HEALTH=0
  for i in $(seq 1 120); do
    sleep 10
    if [ "$(ident "$1")" = "IDENT_HIT" ]; then HEALTH=1; return; fi
    if [ "$(alive "$1" "$2")" = "DEAD" ]; then return; fi
  done
}
container_up() {  # $1 = name
  docker rm -f "$1" > /dev/null 2>&1 || true
  docker run -d --name "$1" \
    --privileged --network host --ipc host \
    --shm-size 16g \
    -v "$MODEL_SRC":/models/target:ro \
    -v "$D":/leg:rw \
    -e ZE_AFFINITY_MASK=0,1 \
    --entrypoint /bin/bash "$UP_IMAGE" -c 'sleep infinity' > /dev/null
}

spec_flag() {  # $1 = depth -> the --speculative-config flag text
  echo "--speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":$1}'"
}

write_serve_script() {  # $1 = tag, $2 = spec flag text ("" = none), $3 = dtype flag ("" = auto)
  cat > "$D/serveM$1.sh" <<EOF
#!/bin/bash
# generated by r417_upstream_mtp.sh -- upstream v0.35.0 posture $1
exec python3 -m vllm.entrypoints.openai.api_server \\
  --model /models/target --served-model-name $SERVED \\
  --tensor-parallel-size 2 --gpu-memory-utilization 0.8 \\
  --max-model-len 262144 --max-num-batched-tokens 8192 --max-num-seqs 64 \\
  --kv-cache-dtype fp8_e4m3 --port 8000 $3 \\
  $2
EOF
}

launch_posture() {  # $1 = tag, $2 = spec flag, $3 = dtype flag -> HEALTH
  local tag=$1
  local name="arc-r417m$tag"
  write_serve_script "$tag" "$2" "$3"
  container_up "$name"
  docker exec "$name" bash -c \
    'nohup bash /leg/serveM'"$tag"'.sh > /leg/serveM'"$tag"'.log 2>&1 & echo $! > /leg/m'"$tag"'.pid' \
    > /dev/null 2>&1
  log "posture $tag launched in $name"
  wait_health "$name" "$tag"
}

battery() {  # $1 = tag
  local t=$1
  local name="arc-r417m$t"
  docker cp "$D/r417_probe.py" "$name":/tmp/r417_probe.py
  docker exec "$name" python3 /tmp/r417_probe.py > "$D/probeM$t.log" 2>&1
  if grep -q '^PROBE_HTTP_OK' "$D/probeM$t.log" 2>/dev/null; then
    echo "R417M_PROBE_OK tag=$t"
  else
    echo "R417M_PROBE_FAIL tag=$t (probeM$t.log banked)"
  fi
  grep -E '^RAW_p1_TEXT|^PROBE_TEXT' "$D/probeM$t.log" 2>/dev/null | cut -c1-200 || true

  docker cp "$D/arc_pybench.py" "$name":/tmp/arc_pybench.py
  for cell in k1k-c1 k1k-c4 k1k-c8 k1k-c16 k8k-c1 k8k-c4 k8k-c16 k32k-c1 k32k-c4; do
    log "tag $t pybench cell $cell start"
    docker exec "$name" bash -c "cd /tmp && python3 arc_pybench.py um$t $cell" \
      >> "$D/pybenchM$t.log" 2>&1 || log "tag $t cell $cell raised (kept)"
  done
  n_cells=$(grep -c '^CELL ' "$D/pybenchM$t.log" 2>/dev/null || true)
  if [ "$n_cells" -ge 7 ]; then
    echo "R417M_PYBENCH_DONE tag=$t cells=$n_cells"
  else
    echo "R417M_PYBENCH_PARTIAL tag=$t cells=$n_cells (kept honest)"
  fi
  grep '^CELL ' "$D/pybenchM$t.log" 2>/dev/null || true

  docker cp "$D/bench_run7n.py" "$name":/tmp/bench_run7n.py
  docker exec "$name" bash -c "cd /tmp && python3 bench_run7n.py" \
    >> "$D/run7nM$t.log" 2>&1 || log "tag $t run7n raised (kept)"
  if grep -q '^BENCH_RUN7N_DONE' "$D/run7nM$t.log" 2>/dev/null; then
    echo "R417M_RUN7N_DONE tag=$t"
  else
    echo "R417M_RUN7N_PARTIAL tag=$t (run7nM$t.log banked)"
  fi
  grep -E '^agg|^solo200' "$D/run7nM$t.log" 2>/dev/null || true

  # the speculation + posture evidence from the engine's own log
  n_acc=$(grep -c "accept" "$D/serveM$t.log" 2>/dev/null || true)
  echo "R417M_SPECEVID tag=$t accept_lines=$n_acc"
  grep -E "speculative_config=|Graph capturing finished|XPU KV cache size|init engine" \
    "$D/serveM$t.log" 2>/dev/null | cut -c1-260 | head -6 || true
  grep -c "Using.*GDN_ATTN\|GDN_ATTN" "$D/serveM$t.log" 2>/dev/null \
    | sed 's/^/R417M_GDNEVID tag='"$t"' lines=/' || true
}

kill_posture() {  # $1 = tag -- whole container = whole process tree
  local name="arc-r417m$1"
  pid=$(docker exec "$name" cat "/leg/m$1.pid" 2>/dev/null | tr -dc '0-9' || true)
  if [ -n "$pid" ]; then
    docker exec "$name" kill -9 "$pid" 2>/dev/null || true
  fi
  docker stop -t 10 "$name" > /dev/null 2>&1 || true
  docker rm -f "$name" > /dev/null 2>&1 || true
}

# ---- the GPU window -----------------------------------------------------
docker stop -t 30 radiance-test > /dev/null 2>&1
touch "$D/w14_stopped"
echo "R417M_W14_DOWN"
log "radiance-test stopped for the posture-ladder window (r262 restores at EXIT)"

# ---- the MTP ladder: k3 first, k1 as the fallback ------------------------
BOOT_K=""
for k in 3 1; do
  launch_posture "$k" "$(spec_flag "$k")" ""
  if [ "$HEALTH" = "1" ]; then
    echo "R417M_HEALTH_OK depth=$k"
    BOOT_K=$k
    break
  fi
  echo "R417M_BOOT_DEAD depth=$k (serveM$k.log banked)"
  tail -12 "$D/serveM$k.log" 2>/dev/null | cut -c1-240 || true
  log "depth $k DEAD"
  kill_posture "$k"
done

if [ -z "$BOOT_K" ]; then
  echo "R417M_MTP_DEAD k3 and k1 both refused (honest RED)"
else
  battery "$BOOT_K"
  kill_posture "$BOOT_K"
  log "depth $BOOT_K measured and torn down"
  if [ "$BOOT_K" = "3" ]; then
    # the depth curve: k1 alongside the champion-parity k3
    launch_posture 1 "$(spec_flag 1)" ""
    if [ "$HEALTH" = "1" ]; then
      echo "R417M_HEALTH_OK depth=1"
      battery 1
    else
      echo "R417M_BOOT_DEAD depth=1 (serveM1.log banked)"
      tail -12 "$D/serveM1.log" 2>/dev/null | cut -c1-240 || true
    fi
    kill_posture 1
    log "depth 1 window closed"
  fi
fi

# ---- the dtype confound cell: base posture + --dtype float16 -------------
launch_posture F "" "--dtype float16"
if [ "$HEALTH" = "1" ]; then
  echo "R417M_HEALTH_OK dtype_cell=float16"
  battery F
else
  echo "R417M_BOOT_DEAD dtype_cell=float16 (serveMF.log banked)"
  tail -12 "$D/serveMF.log" 2>/dev/null | cut -c1-240 || true
fi
kill_posture F
log "dtype cell window closed"

# ---- teardown ------------------------------------------------------------
for t in 3 1 F; do
  docker rm -f "arc-r417m$t" > /dev/null 2>&1 || true
done
echo "R417M_CONTAINER_DOWN"
log "upstream posture-ladder containers down"

echo "R417M_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) mtp_depth=${BOOT_K:-NONE} dtype_cell=F"
exit 0
