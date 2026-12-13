#!/bin/bash
# r425_w14_restore_selftest.sh -- the real-bash oracle for the CLEAN recipe
# (tools/ar/r262_w14_restore.sh) after the r425 update: the engine-settle
# wait, the boot-stall fast-fail and the one retry, exercised through PATH
# stubs (docker / xpu-smi / curl / dmesg / pgrep / python3) -- no rig, no
# GPU, no container. The stub serve IS the recipe's own launch target
# ($ARC_W14_ROOT/w14_serve_only.sh); the stub docker answers the recipe's
# exact calls (ps / restart / cp / exec stat / exec grep / exec curl /
# exec bash -c). Time is real and the knobs are the recipe's test seams.
# Prints R425_W14RESTORE_SELFTEST_OK arms=N, or R425_W14SELFTEST_FAIL (rc 1).
# Usage: bash tools/ar/r425_w14_restore_selftest.sh
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
TOOL=$HERE/r262_w14_restore.sh
BASE=$(mktemp -d "${TMPDIR:-/tmp}/r425w14.XXXXXX")
BIN=$BASE/bin
T=$BASE/state
mkdir -p "$BIN" "$T" "$BASE/build/logs"

ARMS=0
_fail() { echo "R425_W14SELFTEST_FAIL $* (state kept at $BASE)"; exit 1; }
must() {  # $1 = what; $2.. = a command whose rc 0 means the arm holds
  local what=$1; shift
  if "$@"; then ARMS=$((ARMS + 1)); else _fail "$what"; fi
}
eq() { [ "$1" = "$2" ]; }
ge() { [ "$1" -ge "$2" ]; }
count() { grep -cE "$1" "$2"; }
nlines() { wc -l < "$1" | tr -dc '0-9'; }
rest() { cat "$T/restarts" 2>/dev/null || echo 0; }
boots() { cat "$T/boots" 2>/dev/null || echo 0; }
consumer() {  # the leg-log marker set the generated runners grep out of the restore log
  grep -E '^W14_(STALE_BATON_DIRS_REMOVED|SERVE_LAUNCHED|HEALTH_OK|GEN_OK|GEN_FAIL|RESTORE_FAIL|FINAL|ALREADY_HEALTHY)' \
    "$BASE/out.txt" | awk '{ s = $1; if ($1 == "W14_FINAL") s = s " " $2; print s }' | tr '\n' '|'
}
stall_age() { grep -oE 'silent [0-9]+s' "$BASE/out.txt" | tr -dc '0-9'; }

# ---- the stubs (state in $W14T)
cat > "$BIN/docker" <<'STUB'
#!/bin/bash
# stub docker -- answers only the recipe's calls; state lives in $W14T
T=${W14T:?}
case "$1" in
  ps)
    [ -e "$T/arc_present" ] && echo arc-stub
    echo radiance-test ;;
  restart|start)
    n=$(cat "$T/restarts" 2>/dev/null || echo 0); echo $((n + 1)) > "$T/restarts"
    date +%s >> "$T/t_restart"
    [ -f "$T/serve_pid" ] && kill "$(cat "$T/serve_pid")" 2>/dev/null
    rm -f "$T/healthy" "$T/serve_pid" "$T/boot_done" ;;
  cp) : ;;
  exec)
    shift
    case "$1 $2" in
      "radiance-test stat") [ -f "$T/mtime" ] && cat "$T/mtime" ;;
      "radiance-test grep") if [ -e "$T/boot_done" ]; then echo 1; else echo 0; fi ;;
      "radiance-test curl")
        if [ -e "$T/genfail" ]; then echo "not json"
        else echo '{"choices":[{"text":"stub","finish_reason":"length"}]}'; fi ;;
      # only the cleanup script is answered: the evidence calls (ls / tail / ps) print nothing
      "radiance-test bash") case "$4" in *iexp_host_view_ext.so*) echo "W14_STALE_BATON_DIRS_REMOVED=0" ;; esac ;;
    esac ;;
esac
exit 0
STUB
cat > "$BIN/xpu-smi" <<'STUB'
#!/bin/bash
echo "DEVICE,NAME,METRIC,UNIT,VALUE"
echo "0,stub,used,MiB,43"
STUB
cat > "$BIN/curl" <<'STUB'
#!/bin/bash
[ -e "${W14T:?}/healthy" ]
STUB
cat > "$BIN/dmesg" <<'STUB'
#!/bin/bash
# chronological like the real one; mode "more" appends a reset + coredump pair
printf '%s\n' "[1.0] Linux version stub" "[2.0] boot line b" "[3.0] boot line c" \
  "[4.0] boot line d" "[5.0] boot line e"
[ "$(cat "${W14T:?}/dmesg_mode" 2>/dev/null)" = more ] || exit 0
printf '%s\n' "[6.0] xe 0000:b1:00.0: [drm] Tile0: GT0: Engine reset: engine_class=bcs, logical_mask: 0x1, guc_id=17" \
  "[7.0] an unrelated kernel line" \
  "[8.0] xe 0000:b1:00.0: [drm] Xe device coredump has been created"
STUB
printf '%s\n' '#!/bin/bash' 'exit 1' > "$BIN/pgrep"
cat > "$BIN/python3" <<'STUB'
#!/bin/bash
cat > /dev/null
if [ -e "${W14T:?}/genfail" ]; then echo 'W14_GEN_FAIL Exception(stub)'; exit 1; fi
echo 'W14_GEN_OK text="stub" finish=length'
STUB
cat > "$BASE/build/w14_serve_only.sh" <<'STUB'
#!/bin/bash
# stub W14 serve: ONE simulated boot per launch; the scenario is $W14T/scen
T=${W14T:?}
echo $$ > "$T/serve_pid"
n=$(cat "$T/boots" 2>/dev/null || echo 0); n=$((n + 1)); echo "$n" > "$T/boots"
date +%s >> "$T/t_serve"
tick() { date +%s > "$T/mtime"; }  # one posture-log write
case "$(cat "$T/scen"):$n" in
  happy:*)        tick; sleep 3; touch "$T/healthy"; sleep 3 ;;
  nolog:*)        sleep 8; tick; sleep 1; touch "$T/healthy"; sleep 3 ;;
  stale:*)        sleep 5; tick; sleep 1; touch "$T/healthy"; sleep 3 ;;
  stall-ok:1)     tick; sleep 90 ;;
  stall-ok:2)     tick; sleep 1; touch "$T/healthy"; sleep 3 ;;
  stall-twice:*)  tick; sleep 90 ;;
  serving:*)      tick; touch "$T/boot_done"; sleep 90 ;;
  budget:*)       while [ ! -e "$T/stop" ]; do tick; sleep 1; done ;;
  kernel:*)       echo more > "$T/dmesg_mode"; tick; sleep 2; touch "$T/healthy"; sleep 3 ;;
  *) echo "bad scenario" >&2; exit 9 ;;
esac
rm -f "$T/serve_pid"
STUB
chmod +x "$BIN"/* "$BASE/build/w14_serve_only.sh"
# the parse gate: bash -n over the exact bytes, through the absolute bash
"$BASH" -n "$TOOL" || _fail "the recipe does not parse"
"$BASH" -n "$BASE/build/w14_serve_only.sh" || _fail "the stub serve does not parse"
ARMS=$((ARMS + 1))

RC=99
EV=""
reset_state() {  # a clean world; scenario plants (arc_present / healthy / genfail / a stale mtime) come AFTER this
  rm -f "$T/scen" "$T/restarts" "$T/boots" "$T/mtime" "$T/healthy" "$T/t_restart" "$T/t_serve" \
        "$T/arc_present" "$T/genfail" "$T/boot_done" "$T/dmesg_mode" "$T/stop" "$T/serve_pid"
  rm -rf "$BASE"/build/logs/w14_restore_*
  sleep 1
}
run_tool() {  # $1 = scenario; SETTLE/STALL/TICK/TICKS are globals set by the caller
  echo "$1" > "$T/scen"
  PATH="$BIN:$PATH" W14T="$T" ARC_W14_ROOT="$BASE/build" \
    ARC_W14_SETTLE=$SETTLE ARC_W14_STALL=$STALL ARC_W14_TICK=$TICK ARC_W14_TICKS=$TICKS \
    "$BASH" --norc "$TOOL" > "$BASE/out.txt" 2>&1
  RC=$?
  touch "$T/stop"
  [ -f "$T/serve_pid" ] && kill "$(cat "$T/serve_pid")" 2>/dev/null
  EV=$(ls -d "$BASE"/build/logs/w14_restore_* 2>/dev/null | tail -1)
  return 0
}

# ---- A. the healthy path: the settle is real, ONE boot, the consumer's five markers
SETTLE=4 STALL=8 TICK=1 TICKS=60
reset_state
run_tool happy
must "A rc=0" eq "$RC" 0
must "A attempt 1 only" eq "$(count '^W14_ATTEMPT 1 ' "$BASE/out.txt"):$(count '^W14_ATTEMPT 2 ' "$BASE/out.txt")" "1:0"
must "A settle marker" grep -qE 'W14_ENGINE_SETTLE .*attempt=1 since_restart=[5-9]s' "$BASE/out.txt"
must "A the serve waited the settle since the restart" \
  ge "$(( $(sed -n 1p "$T/t_serve") - $(sed -n 1p "$T/t_restart") ))" "$SETTLE"
must "A one restart one boot" eq "$(rest):$(boots)" "1:1"
must "A the consumer marker set, in order" eq "$(consumer)" \
  'W14_STALE_BATON_DIRS_REMOVED=0|W14_SERVE_LAUNCHED|W14_HEALTH_OK|W14_GEN_OK|W14_FINAL rc=0|'
must "A kernel record clean" grep -qE 'W14_KERNEL_EVENTS n=0 ' "$BASE/out.txt"
must "A no new kernel line" eq "$(nlines "$EV/dmesg_new.txt")" 0
must "A no stall line" eq "$(count '^W14_BOOT_STALL' "$BASE/out.txt")" 0

# ---- B. no posture log for longer than STALL: not fresh is NOT a stall
SETTLE=3 STALL=5 TICK=1 TICKS=60
reset_state
run_tool nolog
must "B rc=0" eq "$RC" 0
must "B no stall while the log is not fresh" eq "$(count '^W14_BOOT_STALL' "$BASE/out.txt")" 0
must "B healthy on attempt 1" grep -qE '^W14_HEALTH_OK' "$BASE/out.txt"
must "B one restart" eq "$(rest)" 1

# ---- C. a STALE posture log from the previous boot (mtime 1000 s old) must not count
reset_state
touch -d "@$(( $(date +%s) - 1000 ))" "$T/mtime"
run_tool stale
must "C rc=0" eq "$RC" 0
must "C no stall from a stale log" eq "$(count '^W14_BOOT_STALL' "$BASE/out.txt")" 0
must "C healthy on attempt 1" eq "$(count '^W14_HEALTH_OK' "$BASE/out.txt")" 1

# ---- D. THE STALL THEN THE RECOVER: the fast-fail, the one retry, the full second settle
SETTLE=3 STALL=6 TICK=1 TICKS=90
reset_state
run_tool stall-ok
must "D rc=0" eq "$RC" 0
must "D exactly one stall, on attempt 1" eq "$(count '^W14_BOOT_STALL .*attempt=1 ' "$BASE/out.txt")" 1
must "D the retry ran" grep -qE '^W14_ATTEMPT 2 ' "$BASE/out.txt"
must "D the retry settled the full window too" \
  ge "$(( $(sed -n 2p "$T/t_serve") - $(sed -n 2p "$T/t_restart") ))" "$SETTLE"
must "D the stall fired just past STALL, not at the budget" ge "$((STALL + 4))" "$(stall_age)"
must "D the stall is past STALL" ge "$(stall_age)" "$((STALL + 1))"
must "D two restarts two boots" eq "$(rest):$(boots)" "2:2"
must "D the consumer set: stall is NOT in it, HEALTH + FINAL are" eq "$(consumer)" \
  'W14_STALE_BATON_DIRS_REMOVED=0|W14_SERVE_LAUNCHED|W14_STALE_BATON_DIRS_REMOVED=0|W14_SERVE_LAUNCHED|W14_HEALTH_OK|W14_GEN_OK|W14_FINAL rc=0|'
must "D attempt-1 fail evidence kept" eq "$(ls "$EV" | grep -cE '^(after_fail\.txt|pyspy_after_fail\.txt|kernel\.txt|cleanup\.txt)$')" 4
must "D the success record beside it" eq "$(ls "$EV" | grep -cE '^(kernel_2\.txt|cleanup_2\.txt|after_fail_2\.txt)$')" 2

# ---- E. THE DOUBLE STALL: the retry is ONE; the second stall is the honest fail
reset_state
run_tool stall-twice
must "E rc=1" eq "$RC" 1
must "E two stall lines" eq "$(count '^W14_BOOT_STALL' "$BASE/out.txt")" 2
must "E the final verdict names attempt 2" grep -qE '^W14_RESTORE_FAIL .*attempt=2 stalled=1' "$BASE/out.txt"
must "E no health" eq "$(count '^W14_HEALTH_OK' "$BASE/out.txt")" 0
must "E the consumer set carries RESTORE_FAIL + the two launches" eq "$(consumer)" \
  'W14_STALE_BATON_DIRS_REMOVED=0|W14_SERVE_LAUNCHED|W14_STALE_BATON_DIRS_REMOVED=0|W14_SERVE_LAUNCHED|W14_RESTORE_FAIL|'
must "E two restarts, never a third" eq "$(rest):$(boots)" "2:2"
must "E both attempts' evidence" eq "$(ls "$EV" | grep -cE '^(after_fail\.txt|after_fail_2\.txt|pyspy_after_fail_2\.txt|kernel_2\.txt)$')" 4

# ---- F. a SERVING engine is idle-silent too: the marker forbids the stall, the budget owns it
SETTLE=3 STALL=5 TICK=1 TICKS=12
reset_state
run_tool serving
must "F rc=1" eq "$RC" 1
must "F no stall for a boot that logged the marker" eq "$(count '^W14_BOOT_STALL' "$BASE/out.txt")" 0
must "F the budget verdict" grep -qE '^W14_RESTORE_FAIL .*no health after 12 s' "$BASE/out.txt"
must "F the healthy incumbent was never restarted for it" eq "$(rest):$(boots)" "1:1"

# ---- G. a boot that keeps logging but never gets healthy: the budget, no retry
TICKS=8
reset_state
run_tool budget
must "G rc=1" eq "$RC" 1
must "G no stall" eq "$(count '^W14_BOOT_STALL' "$BASE/out.txt")" 0
must "G the budget verdict" grep -qE '^W14_RESTORE_FAIL .*no health after 8 s' "$BASE/out.txt"
must "G one attempt only" eq "$(rest):$(count '^W14_ATTEMPT 2 ' "$BASE/out.txt")" "1:0"

# ---- H. refusal: an arc container in flight owns the restore
reset_state
touch "$T/arc_present"
SETTLE=1 STALL=5 TICK=1 TICKS=8
run_tool happy
must "H rc=3" eq "$RC" 3
must "H the refusal marker" eq "$(count '^W14_RESTORE_REFUSED' "$BASE/out.txt")" 1
must "H nothing restarted" eq "$(rest)" 0
must "H no serve launched" eq "$(count '^W14_SERVE_LAUNCHED' "$BASE/out.txt")" 0

# ---- I. already healthy: nothing to do
reset_state
touch "$T/healthy"
run_tool happy
must "I rc=0" eq "$RC" 0
must "I the marker" eq "$(count '^W14_ALREADY_HEALTHY' "$BASE/out.txt")" 1
must "I nothing restarted" eq "$(rest)" 0

# ---- J. the kernel record: the lines new during the restore, the xe events counted
SETTLE=2 STALL=8 TICK=1 TICKS=60
reset_state
run_tool kernel
must "J rc=0" eq "$RC" 0
must "J two xe events counted" grep -qE 'W14_KERNEL_EVENTS n=2 ' "$BASE/out.txt"
must "J exactly the three new lines" eq "$(nlines "$EV/dmesg_new.txt")" 3
must "J the whole buffer kept beside it" eq "$(nlines "$EV/dmesg_after.txt")" 8
must "J the new lines are the tail" grep -qE 'Engine reset: engine_class=bcs' "$EV/dmesg_new.txt"

# ---- K. a failed generation is a failed restore (the PIPESTATUS plumbing)
reset_state
touch "$T/genfail"
run_tool happy
must "K rc=1" eq "$RC" 1
must "K health ok, generation failed" eq "$(count '^W14_HEALTH_OK' "$BASE/out.txt"):$(count '^W14_GEN_FAIL' "$BASE/out.txt")" "1:1"
must "K FINAL carries the generation rc" grep -qE '^W14_FINAL rc=1 ' "$BASE/out.txt"

echo "R425_W14RESTORE_SELFTEST_OK arms=$ARMS"
rm -rf "$BASE"
exit 0
