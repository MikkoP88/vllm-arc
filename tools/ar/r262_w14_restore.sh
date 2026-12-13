#!/bin/bash
# r262_w14_restore.sh -- W14 restore with the stale-baton cleanup (P6.47 r262),
# + the engine-settle wait, the boot-stall fast-fail and the one retry (r425).
#
# ROOT CAUSE of the "W14 boot hang" (first banked after r261, then twice
# after this leg): the W14 image's expert-offload JIT
# (vllm_gaudi/models/qwen4_exp/xpu/expert_offload.py::_host_view_ext)
# builds host_view_ext through torch cpp_extension.load into a PER-PID
# build dir (/tmp/iexp_host_view_<pid>) under a torch FileBaton. A W14
# boot killed inside the ~27 s build window (a leg entry's docker stop
# while the previous restore boot is still warming up) leaves a 0-byte
# `lock` in that dir. Every later boot whose workers land on the SAME
# pids -- a fresh container PID namespace is deterministic (Worker_TP0
# 561, Worker_TP1 562) -- finds the baton held and waits forever in
# file_baton.py:wait: "JIT kernel warmup finished" is the last serve
# line, both GPUs idle, port 8000 refused. docker restart alone cannot
# clear it (same pids, same locks); it "worked" once only because
# diagnostic docker execs had bumped the pid counter.
#
# Remedy: with NO serve running, delete the per-pid dirs that hold no
# built .so (lock-only), then boot. This script does restart -> cleanup
# -> GPU-free wait -> serve -> health + one generation.
# Exit: 0 healthy + generating, 1 not, 3 refused (arc leg in flight).
#
# r425 ADDENDUM -- THE BCS-RESET CLASS (bank
# results/2026-12-13-p77-r425-lmc-cells): the r425 leg's trap restore
# launched the W14 serve 7 s after `docker rm -f` of the arc container
# (kill 14:58:27Z, launch 14:58:34Z; GPU memory already free at 43 MiB on
# both cards). The main model loaded; 86 s after the kill the xe driver
# reset the BLITTER engine on BOTH cards (dmesg "Engine reset:
# engine_class=bcs", device coredump "Reason: LR job cleanup"); both
# workers then waited forever in the MTP draft-model weight load
# (vocab_parallel_embedding.py:507 -- the copy into the XPU param) and the
# recipe only noticed when its 840 s budget expired (rc=1; W14 was down
# 78 min). A retry on devices quiet for 22 min booted in 4:20. The kernel
# names no cause process: the deferred cleanup of the SIGKILLed arc
# workers' queues is the LEADING reading, not a proven mechanism.
# Three guards, each validated by that bank:
#   3b. THE ENGINE-SETTLE WAIT. Memory-free is not quiescence: a SIGKILL
#       frees VRAM at once, the driver's cleanup lands later. No boot
#       before SETTLE seconds have passed since this script's own
#       (re)start of the container -- which is never earlier than any kill
#       that preceded it, so a deferral below SETTLE (observed 86 s) has
#       always landed before the boot. Unconditional on purpose: the
#       docker daemon keeps only its newest 256 events, so `docker events`
#       cannot serve as a kill clock.
#   5.  THE BOOT-STALL FAST-FAIL. A boot whose posture log went silent
#       for STALL seconds BEFORE its startup marker is hung, not slow:
#       tools/ar/r425_w14_bootgap_census.py over 89 banked healthy boots
#       puts the largest legitimate silence at 116 s (median 61 s; none
#       reached 120 s). STALL is 3.6x that. A boot that DID log the marker
#       is serving and idle-silent -- never a stall (the health budget
#       owns that case, and a healthy incumbent is never restarted).
#   5b. ONE RETRY. A stall restarts the container (killing the hung
#       workers), re-runs the cleanup + both waits (the restart is itself
#       a kill: the full settle) and boots once more. A plain health
#       timeout keeps the r262 behavior: fail once.
# Every restore also records its kernel window: the dmesg lines new
# during the run land in $EV/dmesg_new*.txt and the xe engine events are
# counted (W14_KERNEL_EVENTS n=..; 0 is clean).
# Test seams (production defaults; tools/ar/r425_w14_restore_selftest.sh
# is their only setter): ARC_W14_ROOT, ARC_W14_SETTLE, ARC_W14_STALL,
# ARC_W14_TICK, ARC_W14_TICKS.
set -uo pipefail
R=${ARC_W14_ROOT:-/root/build}
SETTLE=${ARC_W14_SETTLE:-240}
STALL=${ARC_W14_STALL:-420}
TICK=${ARC_W14_TICK:-10}
TICKS=${ARC_W14_TICKS:-84}
LOGDIR=$R/logs
STAMP=$(date -u +%Y%m%d_%H%M%S)
EV=$LOGDIR/w14_restore_$STAMP
mkdir -p "$EV"
SERVE_LOG=$EV/w14_serve_only.out
T_LAUNCH=0
STALLED=0

if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
  echo "W14_RESTORE_REFUSED (arc leg in flight -- its trap owns the restore)"
  exit 3
fi

mem_used() {  # $1 = device index -> used MiB (integer), empty on error
  xpu-smi dump --device "$1" --metrics MEMORY --number 1 2>/dev/null \
    | tail -1 | awk -F',' '{printf "%d", $5}'
}

health() { curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1; }

if health; then
  echo "W14_ALREADY_HEALTHY $(date -u +%Y-%m-%dT%H:%M:%SZ) (nothing to do)"
  exit 0
fi

# the kernel window this restore owns (dmesg is chronological: new = the tail)
DM0=$(dmesg 2>/dev/null | wc -l | tr -dc '0-9')

kernel_record() {  # the dmesg lines new during this restore + the xe engine-event count
  local n total
  : > "$EV/dmesg_new$SUF.txt"
  if dmesg > "$EV/dmesg_after$SUF.txt" 2>/dev/null; then
    total=$(wc -l < "$EV/dmesg_after$SUF.txt" | tr -dc '0-9')
    if [ -n "$total" ] && [ -n "$DM0" ] && [ "$total" -gt "$DM0" ]; then
      tail -n +"$((DM0 + 1))" "$EV/dmesg_after$SUF.txt" > "$EV/dmesg_new$SUF.txt"
    fi  # else no new line (dmesg_after*.txt keeps the whole buffer for the reader)
  fi
  n=$(grep -cE 'Engine reset|GT reset|device coredump|[Ww]edged' "$EV/dmesg_new$SUF.txt" || true)
  echo "W14_KERNEL_EVENTS n=${n:-0} (xe engine resets / coredumps / wedged lines new during this restore; 0 is clean)"
}

posture_age() {  # seconds since THIS boot's posture log was last written; empty until the log is fresh
  local m
  m=$(docker exec radiance-test stat -c %Y /root/serve_posture.log 2>/dev/null)
  [[ $m =~ ^[0-9]+$ ]] && [ "$m" -ge "$T_LAUNCH" ] && echo $(( $(date +%s) - m ))
  return 0
}

boot_done() {  # the boot logged its startup marker -- a serving engine is idle-silent too, and is NEVER a stall
  local n
  n=$(docker exec radiance-test grep -c 'Application startup complete' /root/serve_posture.log 2>/dev/null | tr -dc '0-9')
  [ -n "$n" ] && [ "$n" -gt 0 ]
}

# evidence of the state we are fixing (serve log + per-pid dirs + stacks)
docker cp radiance-test:/root/serve_posture.log "$EV/serve_posture_before.log" >/dev/null 2>&1 || true
docker exec radiance-test bash -c 'for d in /tmp/iexp_host_view_*; do [ -d "$d" ] || continue; echo "== $d"; ls -la --time-style=full-iso "$d"; done' \
  > "$EV/host_view_dirs_before.txt" 2>&1 || true
for p in $(pgrep -f 'VLLM::'); do echo "=== py-spy dump hostpid=$p"; timeout 40 py-spy dump --pid "$p" 2>&1 | head -45; done \
  > "$EV/pyspy_before.txt" 2>&1 || true

for ATTEMPT in 1 2; do
  SUF=""
  [ "$ATTEMPT" -gt 1 ] && SUF=_$ATTEMPT
  echo "W14_ATTEMPT $ATTEMPT $(date -u +%Y-%m-%dT%H:%M:%SZ)"

  # 1. quiesce: a restart kills every serve process and resets the pid namespace
  docker restart radiance-test >/dev/null 2>&1 || docker start radiance-test >/dev/null 2>&1
  T_KILL=$(date +%s)
  sleep 3

  # 2. the cleanup (no serve is running in a just-restarted container)
  docker exec radiance-test bash -c '
    n=0
    for d in /tmp/iexp_host_view_*; do
      [ -d "$d" ] || continue
      if [ ! -f "$d/iexp_host_view_ext.so" ]; then rm -rf "$d"; n=$((n + 1)); echo "removed $d"; fi
    done
    echo "W14_STALE_BATON_DIRS_REMOVED=$n"' 2>&1 | tee "$EV/cleanup$SUF.txt"

  # 3. wait for both cards to release their memory (up to 90 s)
  i=0
  while [ $i -lt 18 ]; do
    U0=$(mem_used 0); U1=$(mem_used 1)
    [ -n "$U0" ] && [ -n "$U1" ] && [ "$U0" -lt 2000 ] && [ "$U1" -lt 2000 ] && break
    i=$((i + 1)); sleep 5
  done
  echo "W14_GPU_MEM_BEFORE_BOOT dev0=${U0:-?}MiB dev1=${U1:-?}MiB"

  # 3b. THE ENGINE-SETTLE WAIT (the r425 bcs-reset class): memory-free is not
  # quiescence -- the xe driver's cleanup of SIGKILLed workers can reset the
  # blitter engines later (86 s observed), and a boot meeting that reset waits
  # forever in its next copy. No boot before SETTLE seconds since the restart.
  WAIT=$((T_KILL + SETTLE + 1 - $(date +%s)))
  [ "$WAIT" -gt 0 ] && sleep "$WAIT"
  while [ "$(date +%s)" -lt "$((T_KILL + SETTLE + 1))" ]; do sleep 1; done
  echo "W14_ENGINE_SETTLE $(date -u +%Y-%m-%dT%H:%M:%SZ) attempt=$ATTEMPT since_restart=$(( $(date +%s) - T_KILL ))s (no boot inside ${SETTLE}s of the restart -- the r425 bcs-reset class)"

  # 4. serve
  [ "$ATTEMPT" -gt 1 ] && SERVE_LOG=$EV/w14_serve_only$SUF.out
  T_LAUNCH=$(date +%s)
  nohup bash $R/w14_serve_only.sh > "$SERVE_LOG" 2>&1 &
  echo "W14_SERVE_LAUNCHED $(date -u +%Y-%m-%dT%H:%M:%SZ) log=$SERVE_LOG"

  # 5. health (a healthy boot takes ~5 min; allow 14) + the boot-stall fast-fail
  i=0
  while [ $i -lt $TICKS ]; do
    health && break
    AGE=$(posture_age)
    if [ -n "$AGE" ] && [ "$AGE" -gt "$STALL" ] && ! boot_done; then STALLED=1; break; fi
    i=$((i + 1)); sleep "$TICK"
  done
  if health; then break; fi
  if [ "$STALLED" -eq 1 ]; then
    echo "W14_BOOT_STALL $(date -u +%Y-%m-%dT%H:%M:%SZ) attempt=$ATTEMPT (the posture log silent ${AGE}s > ${STALL}s -- hung, not slow)"
  else
    echo "W14_RESTORE_FAIL $(date -u +%Y-%m-%dT%H:%M:%SZ) (no health after $((i * TICK)) s)"
  fi
  docker exec radiance-test bash -c 'ls -la --time-style=full-iso -d /tmp/iexp_host_view_* 2>/dev/null; tail -4 /root/serve_posture.log | cut -c1-200' 2>&1 | tee "$EV/after_fail$SUF.txt"
  for p in $(pgrep -f 'VLLM::'); do echo "=== py-spy dump hostpid=$p"; timeout 40 py-spy dump --pid "$p" 2>&1 | head -45; done \
    > "$EV/pyspy_after_fail$SUF.txt" 2>&1 || true
  kernel_record | tee "$EV/kernel$SUF.txt"
  if [ "$ATTEMPT" -eq 1 ]; then
    # 5b. the one retry -- only for the stall class (the restart is itself a
    # kill: the loop's next pass waits the full settle again)
    if [ "$STALLED" -eq 1 ]; then STALLED=0; continue; fi
    exit 1
  fi
  echo "W14_RESTORE_FAIL $(date -u +%Y-%m-%dT%H:%M:%SZ) attempt=2 stalled=$STALLED (the retry did not recover; read $EV)"
  exit 1
done
echo "W14_HEALTH_OK $(date -u +%Y-%m-%dT%H:%M:%SZ)"
kernel_record | tee "$EV/kernel$SUF.txt"

# 6. one real generation (health alone is an existence-only signal)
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
# the python element is index 1: the r262 form read index 0 (the echo) and so
# exited 0 over a failed generation -- convicted by the r425 selftest's arm K
RC=${PIPESTATUS[1]}
docker exec radiance-test bash -c 'for d in /tmp/iexp_host_view_*; do [ -d "$d" ] || continue; echo "== $d"; ls -la --time-style=full-iso "$d"; done' \
  > "$EV/host_view_dirs_after.txt" 2>&1 || true
docker exec radiance-test bash -c 'ps -eo pid,comm | grep VLLM::' > "$EV/pids_after.txt" 2>&1 || true
echo "W14_FINAL rc=$RC evidence=$EV"
exit "$RC"
