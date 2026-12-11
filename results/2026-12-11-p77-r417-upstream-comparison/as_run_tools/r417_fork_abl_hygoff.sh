#!/bin/bash
# r417_fork_abl_hygoff.sh -- the FORK ABLATION "hygoff" of the
# r417 diagnostic: the k0 runner (MTP off) with ONE fork delta switched
# off: the hygiene patches OFF (GDN fastpath, graph-exec double-buffer, first-request warmup).
# Certified champion image; every other knob byte-identical to the k0 cell
# through the UNIFORM HARNESS (the rig's standing serve_arc_b70.sh build --
# plan §1 harness law), measured by the SAME instrument bytes the upstream
# cell rode (arc_pybench.py + bench_run7n.py + r417_probe.py, md5-verified
# in the leg log).
#
# The improvement-convergence law's spirit: values compare same-day,
# same-rig-state, same-instruments. The upstream cell ran in its own
# window (its EXIT trap restored W14); this leg owns its own window the
# same way: pre-flight health gate, stop radiance-test, boot, batteries,
# teardown, guarded-trap r262 restore.
#
# LAUNCH LAW (the pre-launch review catch): the harness returns at
# LAUNCH (docker exec -d), NOT at health -- the identity gate is a timed
# wait (180 x 10 s) with serve-process liveness (pgrep bracket form: the
# pattern never matches its own bash -c cmdline), never an immediate
# snapshot (the existence-only green gate law, inverted: an immediate
# gate here would be a vacuous FAIL).
#
# Gates emitted:
#   R417A_HYGOFF_PREFLIGHT / R417A_HYGOFF_W14_DOWN / R417A_HYGOFF_HEALTH_OK after_s=N /
#   R417A_HYGOFF_SERVED_OK / R417A_HYGOFF_PROBE_OK|FAIL / R417A_HYGOFF_PYBENCH_DONE|PARTIAL /
#   R417A_HYGOFF_RUN7N_DONE|PARTIAL / R417A_HYGOFF_SERVELOG_OK /
#   R417A_HYGOFF_CONTAINER_DOWN / R417A_HYGOFF_DONE / W14_RESTORE rc

set -uo pipefail

D=/root/build/r417_fork_abl_hygoff
R=/root/build
ARC_NAME=${ARC_NAME:-arc-test}
PORT=8000
mkdir -p "$D"

log() { echo "[r417a-hygoff] $(date -u +%H:%M:%SZ) $*" >> "$D/leg.log"; }

w14_restore() {
  if [ ! -f "$D/w14_stopped" ]; then
    return
  fi
  if [ -f "$R/r417a_hygoff_restore_in_flight" ]; then
    echo "W14_RESTORE_SKIPPED (already in flight)"
    return
  fi
  touch "$R/r417a_hygoff_restore_in_flight"
  bash "$R/r262_w14_restore.sh" > "$D/w14_restore.log" 2>&1
  rc=$?
  rm -f "$R/r417a_hygoff_restore_in_flight"
  echo "W14_RESTORE rc=$rc $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  grep -E "W14_HEALTH_OK|W14_GEN_OK|W14_FINAL" "$D/w14_restore.log" 2>/dev/null || true
}
trap w14_restore EXIT

# ---- pre-flight ---------------------------------------------------------
h=$(docker exec radiance-test curl -s -o /dev/null -w '%{http_code}' \
  127.0.0.1:8000/v1/models 2>/dev/null || true)
if [ "$h" != "200" ]; then
  echo "R417A_HYGOFF_PREFLIGHT_FAIL W14 health '$h' (the prior window's restore must land first)"
  exit 1
fi
echo "R417A_HYGOFF_PREFLIGHT W14_HEALTH_200"

for f in arc_pybench.py bench_run7n.py r417_probe.py; do
  if [ ! -f "$D/$f" ]; then
    echo "R417A_HYGOFF_PREFLIGHT_FAIL $f missing (ship it to $D first)"
    exit 1
  fi
done
if [ ! -f "$D/serve_arc_b70_abl.sh" ]; then
  echo "R417A_HYGOFF_PREFLIGHT_FAIL serve_arc_b70.sh missing from $R"
  exit 1
fi
# the instruments MUST be the same bytes the upstream cell rode
md5sum "$D/arc_pybench.py" "$D/bench_run7n.py" "$D/r417_probe.py" 2>/dev/null | tee -a "$D/leg.log"
log "serve_arc_b70.sh md5=$(md5sum < "$D/serve_arc_b70_abl.sh" | cut -d' ' -f1)"

img=$(docker images --format '{{.ID}}' vllm-arc:v0.30.0-b70-cert32 | head -1)
if [ -z "$img" ]; then
  echo "R417A_HYGOFF_PREFLIGHT_FAIL cert32 image absent"
  exit 1
fi
echo "R417A_HYGOFF_IMAGE id=${img:7:19}"

# ---- the GPU window -----------------------------------------------------
docker stop -t 30 radiance-test > /dev/null 2>&1
touch "$D/w14_stopped"
echo "R417A_HYGOFF_W14_DOWN"
log "radiance-test stopped for the control window"

# the champion posture through the UNIFORM HARNESS (env knobs only -- the
# harness law: legs never edit serve_arc_b70.sh)
t0=$(date +%s)
ARC_IMAGE=vllm-arc:v0.30.0-b70-cert32 \
ARC_GRAPH=1 ARC_SPEC=0 ARC_ABL_ENV="VLLM_ARC_GDN_FASTPATH_DISABLE=1; export VLLM_ARC_GRAPH_EXEC_DB=0; export VLLM_ARC_WARMUP_DISABLE=1" ARC_LMC=1 ARC_KVDTYPE=fp8_e4m3 \
ARC_GMU=0.8 ARC_MAXLEN=262144 ARC_MNBT=8192 ARC_MAXSEQS=64 \
bash "$D/serve_arc_b70_abl.sh" > "$D/boot.txt" 2>&1
boot_rc=$?
log "serve_arc_b70.sh rc=$boot_rc"
if [ "$boot_rc" != "0" ]; then
  echo "R417A_HYGOFF_BOOT_FAIL rc=$boot_rc (boot.txt banked)"
  tail -30 "$D/boot.txt" 2>/dev/null || true
  exit 2
fi
grep -E "^ARC_SERVE_(LAUNCHED|KNOBS|SKIN)" "$D/boot.txt" 2>/dev/null || true

# ---- wait for the identity (the harness returns at LAUNCH) --------------
ident() {
  curl -s "127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -c "qwen3.8-27b-fp8" || true
}
alive() {
  docker exec "$ARC_NAME" bash -c \
    'pgrep -f "vllm [s]erve" >/dev/null 2>&1 && echo ALIVE || echo DEAD' \
    2>/dev/null
}
HEALTH=0
for i in $(seq 1 180); do
  sleep 10
  n=$(ident)
  if [ "${n:-0}" -ge 1 ]; then HEALTH=1; break; fi
  if [ "$(alive)" = "DEAD" ]; then
    log "serve process DEAD during the boot wait (iter $i)"
    break
  fi
done
T_HEALTH=$(( $(date +%s) - t0 ))
log "health wait done HEALTH=$HEALTH after ${T_HEALTH}s"
if [ "$HEALTH" != "1" ]; then
  docker cp "$ARC_NAME":/root/serve_full.log "$D/serve_death.log" 2>/dev/null || true
  tail -50 "$D/serve_death.log" > "$D/serve_death_tail.log" 2>/dev/null || true
  echo "R417A_HYGOFF_SERVE_FAIL no identity after ${T_HEALTH}s (serve_death.log banked)"
  tail -20 "$D/serve_death_tail.log" 2>/dev/null || true
  exit 3
fi
echo "R417A_HYGOFF_HEALTH_OK after_s=$T_HEALTH"
echo "R417A_HYGOFF_SERVED_OK"

# ---- the content probes (the SAME probe bytes) ---------------------------
docker cp "$D/r417_probe.py" "$ARC_NAME":/tmp/r417_probe.py
docker exec "$ARC_NAME" bash -c \
  "cd /tmp && /opt/venv/bin/python r417_probe.py" > "$D/probe.log" 2>&1
if grep -q '^PROBE_HTTP_OK' "$D/probe.log" 2>/dev/null; then
  echo "R417A_HYGOFF_PROBE_OK"
else
  echo "R417A_HYGOFF_PROBE_FAIL (probe.log banked)"
fi
cat "$D/probe.log" 2>/dev/null || true

# ---- the batteries (the SAME instrument bytes) --------------------------
docker cp "$D/arc_pybench.py" "$ARC_NAME":/tmp/arc_pybench.py
docker cp "$D/bench_run7n.py" "$ARC_NAME":/tmp/bench_run7n.py

for cell in k1k-c1 k1k-c4 k1k-c8 k8k-c1 k8k-c4 k32k-c1 k32k-c4; do
  log "pybench cell $cell start"
  docker exec "$ARC_NAME" bash -c \
    "cd /tmp && /opt/venv/bin/python arc_pybench.py fahygoff $cell" \
    >> "$D/pybench.log" 2>&1 || log "pybench cell $cell raised (kept)"
done
n_cells=$(grep -c '^CELL ' "$D/pybench.log" 2>/dev/null || true)
if [ "$n_cells" -ge 7 ]; then
  echo "R417A_HYGOFF_PYBENCH_DONE cells=$n_cells"
else
  echo "R417A_HYGOFF_PYBENCH_PARTIAL cells=$n_cells (kept honest)"
fi
grep '^CELL ' "$D/pybench.log" 2>/dev/null || true

docker exec "$ARC_NAME" bash -c "cd /tmp && /opt/venv/bin/python bench_run7n.py" \
  >> "$D/run7n.log" 2>&1 || log "run7n raised (kept)"
if grep -q '^BENCH_RUN7N_DONE' "$D/run7n.log" 2>/dev/null; then
  echo "R417A_HYGOFF_RUN7N_DONE"
else
  echo "R417A_HYGOFF_RUN7N_PARTIAL (run7n.log banked)"
fi
grep -E '^agg|^solo200|^BENCH_RUN7N_DONE' "$D/run7n.log" 2>/dev/null || true
echo "R417A_HYGOFF_BATTERIES_DONE"

# ---- the engine log (the fork-side boot + runtime evidence) --------------
if docker cp "$ARC_NAME":/root/serve_full.log "$D/serve_full.log" 2>/dev/null; then
  echo "R417A_HYGOFF_SERVELOG_OK lines=$(wc -l < "$D/serve_full.log")"
else
  echo "R417A_HYGOFF_SERVELOG_MISSING (cp failed)"
fi
for pat in "GPU KV cache size" "Graph capturing finished" "Using" \
  "kv_cache_dtype" "speculative" "accept" "LMCache" "torch.compile"; do
  n=$(grep -c "$pat" "$D/serve_full.log" 2>/dev/null || true)
  log "BOOT_EVIDENCE pat='$pat' count=$n"
done
grep -E "GPU KV cache size|Graph capturing finished|init engine|Using .*backend" \
  "$D/serve_full.log" 2>/dev/null | head -12 || true

# ---- teardown ------------------------------------------------------------
docker stop -t 20 "$ARC_NAME" > /dev/null 2>&1 || true
docker rm -f "$ARC_NAME" > /dev/null 2>&1 || true
echo "R417A_HYGOFF_CONTAINER_DOWN"
log "fork control container down"

echo "R417A_HYGOFF_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit 0
