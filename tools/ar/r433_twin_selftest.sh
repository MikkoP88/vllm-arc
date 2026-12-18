#!/usr/bin/bash
# r433_twin_selftest.sh -- THE r433 PRE-RIG WHOLE-RUNNER LOCAL BATTERY
# (the owner x3 directive: the WHOLE runner validated locally BEFORE any
# rig contact; the class = parse errors, unset vars, vacuous gates).
#
# Part 1, the static gates over the exact emitted bytes: the parse gate
# (/usr/bin/bash -n, an absolute bash), the CR-byte scan, the PYEOF
# heredoc py_compile.
#
# Part 2, THE STUB TWIN: the whole runner executed end-to-end over a
# census-faithful stub rig -- stub docker (every call form the runner
# makes), stub curl (health/models/metrics/completions, the aa face's
# -o/-w/-d@ forms, the retrieval-delta append), stub ss, stub dmesg,
# stub sleep (fast polls), a python3 shim, and a stub `bash` that
# dispatches ONLY the serve-script call onto the stub serve script
# (everything else passes through to /usr/bin/bash verbatim -- the
# runner's own bytes run EXACT). The stub serve script writes the
# ctrl-banked boot lines into a sandbox serve_full.log the stub
# docker's grep forms read for real -- every census, every gate arm,
# and the whole face chain run live over the runner's own logic.
#
# The arms (the existence-only-green-gate law -- every gate proven to
# FAIL on its defect class, never pass vacuously):
#   POS  the certified posture         -> GREEN GATE_FAIL=0, all faces
#   N1   the mxfp4 packed-row kvshape  -> the kvshape oracle reds
#   N2   a traceback in the serve log  -> the boot + G5 censuses red
#   N3   the aa pass-2 text drifts     -> G3_FAIL_TEXT_DRIFT
#   N4   no gate=on posture lines      -> the boot + POST censuses red
#   N5   an LMC NOTE on a non-MX boot  -> R433_LMC_NOTE reds
#   N6   host port 8000 still bound   -> the W14 stop HARD-STOPS (rc=1)
#   N7   the wrong responder identity  -> the identity gate HARD-STOPS
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
SB=$REPO/.scratch/r433twin
RUNNER=$REPO/tools/ar/r433_kvfp8_lmc_validation.sh
SHIPPER=$REPO/tools/ar/r433_ship_validation.sh
LEGDIR=$SB/root/build/p77_r433_kvfp8_lmc
PASS=0; FAIL=0
ok() { PASS=$((PASS+1)); echo "  PASS: $1"; }
no() { FAIL=$((FAIL+1)); echo "  FAIL: $1"; }
check() { if grep -q -- "$1" "$SB/out.txt"; then ok "$2"; else no "$2 (missing: $1)"; fi; }

echo "== r433 twin: static gates"
/usr/bin/bash -n "$RUNNER" && ok "bash -n runner" || no "bash -n runner"
/usr/bin/bash -n "$SHIPPER" && ok "bash -n shipper" || no "bash -n shipper"
CR=$(tr -cd '\r' < "$RUNNER" | wc -c); CR2=$(tr -cd '\r' < "$SHIPPER" | wc -c)
[ "$CR" = "0" ] && [ "$CR2" = "0" ] && ok "CR-free bytes" || no "CR bytes ($CR/$CR2)"

echo "== r433 twin: sandbox build"
rm -rf "$SB"
mkdir -p "$SB/bin" "$SB/state" "$SB/root/build/p77_r433_kvfp8_lmc"
export TWIN_SB="$SB"
cp "$REPO/tools/serve_arc_b70.sh" "$SB/root/build/serve_arc_b70.sh"
cp "$REPO/tools/ar/p139/p139_conc.py" "$SB/root/build/p139_conc.py"

# the PYEOF heredoc compile (the aaprompt face, extracted byte-exact)
mkdir -p "$SB/tmp"
awk "/<< 'PYEOF'/{f=1;next} /^PYEOF\$/{f=0} f" "$RUNNER" > "$SB/tmp/aaprompt_probe.py"
python -m py_compile "$SB/tmp/aaprompt_probe.py" && ok "PYEOF heredoc compiles" || no "PYEOF heredoc compile"

cat > "$SB/bin/bash" << 'EOF'
#!/usr/bin/bash
# the twin's dispatch bash -- shebang ABSOLUTE on purpose: an env/PATH
# shebang on a PATH-shadowing bash stub re-enters its own shebang chain
# at every exec (env -> PATH -> this stub -> emulate -> env -> ...) and
# spins forever with a growing argv (the r433 twin's first-run finding,
# proven live by the ps tree).  The real /usr/bin/bash binary terminates
# the chain.  The body: ONLY the serve-script call is redirected to the
# stub serve script; every other invocation passes through verbatim
# (the runner's bytes run EXACT) -- in BOTH the `bash SCRIPT` case and
# the shebang-interpreter case ($1 = the script to run), re-exec'ing $@
# under the real bash is the correct pass-through, because bash runs a
# script directly without re-emulating its shebang.
SB=${TWIN_SB:?}
if [ "${1:-}" = "$SB/root/build/serve_arc_b70.sh" ]; then
  exec /usr/bin/bash "$SB/stub_serve.sh"
fi
exec /usr/bin/bash "$@"
EOF

cat > "$SB/bin/docker" << 'EOF'
#!/usr/bin/bash
# the twin's stub docker -- census-faithful: every runner call form
# maps onto $SB/state, the greps exec FOR REAL over the sandbox log.
SB=${TWIN_SB:?}
STATE=$SB/state
CNAME=arc-r433
[ $# -ge 1 ] || exit 64
cmd=$1; shift
maplast() {  # last arg maps /root/X -> $STATE/X, the rest pass through
  local last="${@: -1}"
  local -a front=("${@:1:$(( $# - 1 ))}")
  case "$last" in /root/*) last="$STATE/${last#/root/}" ;; esac
  "${front[@]}" "$last"
}
case "$cmd" in
  ps) exit 0 ;;
  stop) echo "radiance-test"; exit 0 ;;
  rm) rm -f "$STATE/engine_alive"; exit 0 ;;
  inspect) [ -f "$STATE/engine_alive" ] && exit 0; exit 1 ;;
  image) exit 0 ;;
  run)
    case "$*" in *IMAGE_MANIFEST*)
      echo "cert32_fork_sha=39302ee15879b9b2a3c9ab860a22277f82cb751f" ;; esac
    exit 0 ;;
  cp)
    src=$1; dst=$2
    case "$src" in "$CNAME":*) src="$STATE/$(basename "${src#*:}")" ;; esac
    case "$dst" in "$CNAME":*) dst="$STATE/$(basename "${dst#*:}")" ;; esac
    cp "$src" "$dst"; exit $? ;;
  exec)
    [ "${1:-}" = "-d" ] && shift
    [ "${1:-}" = "$CNAME" ] && shift
    op=${1:-}
    case "$op" in
      /opt/venv/bin/python)
        shift
        LEN=$2; MAX=$3; NN=$4; TAG=$5
        printf '{"n_ok": %s, "len": %s, "maxout": %s, "tag": "%s"}\n' \
          "$NN" "$LEN" "$MAX" "$TAG" > "$STATE/p139_conc_$TAG.json" &
        exit 0 ;;
      pgrep) [ -f "$STATE/engine_alive" ] && exit 0; exit 1 ;;
      grep|tail) maplast "$@"; exit $? ;;
      test)
        shift
        p=$2
        case "$p" in /root/*) p="$STATE/${p#/root/}" ;; esac
        test -f "$p" ;;
      rm)
        shift
        p="${@: -1}"
        case "$p" in /root/*) p="$STATE/${p#/root/}" ;; esac
        rm -f "$p"; exit 0 ;;
      bash) rm -f "$STATE/engine_alive"; exit 0 ;;
    esac
    exit 0 ;;
esac
exit 0
EOF

cat > "$SB/bin/curl" << 'EOF'
#!/usr/bin/bash
# the twin's stub curl -- health/models/metrics/completions; the aa
# face appends the store (pass 1) / retrieve (pass 2) lines the
# censuses read, with the banked t1/t2 times.
SB=${TWIN_SB:?}
STATE=$SB/state
url=""; out=""; data=""; wfmt=""
while [ $# -gt 0 ]; do
  case $1 in
    -d) data=$2; shift 2 ;;
    -o) out=$2; shift 2 ;;
    -w) wfmt=$2; shift 2 ;;
    http://*) url=$1; shift ;;
    *) shift ;;
  esac
done
case "$url" in
  */health) [ -f "$STATE/healthy" ] && exit 0; exit 7 ;;
  */v1/models)
    if [ -f "$STATE/identity_wrong" ]; then
      echo '{"object":"list","data":[{"id":"gemma4-31b"}]}'
    else
      echo '{"object":"list","data":[{"id":"qwen3.8-27b-fp8"}]}'
    fi
    exit 0 ;;
  */metrics) echo "# the twin metrics blob"; exit 0 ;;
  */v1/completions)
    case "$data" in
      @*)
        n=$(cat "$STATE/aa_count" 2>/dev/null || echo 0)
        n=$((n + 1)); echo "$n" > "$STATE/aa_count"
        if [ "$n" -eq 1 ]; then
          t=6.213852
          printf 'Stored chunk=0 tokens=1600\nStored chunk=1 tokens=1600\n' >> "$STATE/serve_full.log"
        else
          t=1.882537
          printf 'retrieve chunk=0 tokens=1600 (restored)\nretrieve chunk=1 tokens=1600 (restored)\n' >> "$STATE/serve_full.log"
          if [ -f "$STATE/aa_drift" ]; then
            printf '{"choices": [{"text": "a drifted second-pass generation"}]}' > "$out"
            [ -n "$wfmt" ] && printf '%s' "$t"
            exit 0
          fi
        fi
        printf '{"choices": [{"text": "the stub generation text (deterministic, byte-equal both passes)"}]}' > "$out"
        [ -n "$wfmt" ] && printf '%s' "$t"
        exit 0 ;;
      *warmup*) echo '{"choices": [{"text": "ok"}]}'; exit 0 ;;
      *capital*) echo '{"choices": [{"text": "Paris", "logprobs": {"token_logprobs": [-0.05, -0.11]}}]}'; exit 0 ;;
      *) echo '{"choices": [{"text": "hydrogen, nitrogen and oxygen are gases at room temperature", "logprobs": {"token_logprobs": [-0.2, -0.3]}}]}'; exit 0 ;;
    esac ;;
esac
exit 0
EOF

cat > "$SB/bin/ss" << 'EOF'
#!/usr/bin/bash
SB=${TWIN_SB:?}
[ -f "$SB/state/port_bound" ] && echo 'LISTEN 0 0 0.0.0.0:8000 0.0.0.0:* users:(("stub",pid=1,fd=3))'
exit 0
EOF
printf '#!/usr/bin/bash\nexit 0\n' > "$SB/bin/dmesg"
printf '#!/usr/bin/bash\nexit 0\n' > "$SB/bin/sleep"
printf '#!/usr/bin/bash\nexec python "$@"\n' > "$SB/bin/python3"

cat > "$SB/stub_serve.sh" << 'EOF'
#!/usr/bin/bash
# the twin's stub serve script -- the ctrl-banked boot lines
SB=${TWIN_SB:?}
STATE=$SB/state
echo "ARC_SERVE_LAUNCHED image=vllm-arc:v0.30.0-b70-cert32 name=arc-r433 model=/models/qwen3.8-27b-fp8 served=qwen3.8-27b-fp8 quant=fp8 qcfg= graph=1 spec=3 gmu=0.8 maxlen=262144 mnbt=8192 seqs=64 fp8=1 xgc=0 tmpl=__qwen_default__ rp=<qwen3> tp=<qwen3_coder> port=8000"
echo "ARC_SERVE_KNOBS dtype=float16 kvdtype=fp8_e4m3 attn_fa2=1"
echo "ARC_SERVE_SKIN family=qwen tmpl=__qwen_default__ rp=<none> tp=<none>"
[ -f "$STATE/note_line" ] && echo "NOTE: ARC_LMC=1 forced on ARC_KVDTYPE=mxfp8 (twin-injected)"
{
  # census-faithful to the ctrl-banked markers: 'LMCacheConnector' grep
  # = 7 TOTAL -- the 3 gate=on lines carry connector=LMCacheConnectorV1
  # and match it too, so 4 plain adapter lines + 3 gate lines = 7.
  for i in 1 2 3 4; do
    echo "INFO lmc LMCacheConnector v1 adapter init line $i"
  done
  if [ ! -f "$STATE/no_gate_on" ]; then
    echo "ARC_LMC_MX_POSTURE gate=on connector=LMCacheConnectorV1 kv_dtype=fp8_e4m3 (worker 0)"
    echo "ARC_LMC_MX_POSTURE gate=on connector=LMCacheConnectorV1 kv_dtype=fp8_e4m3 (worker 1)"
    echo "ARC_LMC_MX_POSTURE gate=on connector=LMCacheConnectorV1 kv_dtype=fp8_e4m3 (EngineCore)"
  fi
  [ -f "$STATE/traceback" ] && echo "Traceback (most recent call last):"
  if [ -f "$STATE/kvshape_packed" ]; then
    echo "INFO adapter kv shape (17, 2, 1600, 1, 272), num_mtp_layers: 1"
  else
    echo "INFO adapter kv shape (17, 2, 832, 2, 256), num_mtp_layers: 1"
  fi
  echo "INFO pool GPU KV cache size: 398,363 tokens, Maximum concurrency for 262,144 tokens per request: 1.52x"
} >> "$STATE/serve_full.log"
touch "$STATE/healthy" "$STATE/engine_alive"
EOF

cat > "$SB/root/build/r262_w14_restore.sh" << 'EOF'
#!/usr/bin/bash
echo "W14_STALE_BATON_DIRS_REMOVED 0"
echo "W14_SERVE_LAUNCHED"
echo "W14_HEALTH_OK 200"
echo "W14_GEN_OK one real generation"
exit 0
EOF
cat > "$SB/root/build/r113_battery.py" << 'EOF'
import sys
print("r113 decode battery (twin stub)")
print("decode_cells=3 ok=3")
print("DECODE_BATTERY_DONE")
EOF
chmod +x "$SB/bin/"* "$SB/stub_serve.sh" "$SB/root/build/r262_w14_restore.sh"
ok "sandbox + stubs built"

run_leg() {  # runs the WHOLE runner over the exact emitted bytes;
  # archives per-arm (the arms wipe each other's leg dirs)
  local a=$1
  ( PATH="$SB/bin:$PATH" R="$SB/root/build" /usr/bin/bash "$RUNNER" \
      > "$SB/out_$a.txt" 2>&1 )
  echo $? > "$SB/rc.txt"
  cp "$SB/out_$a.txt" "$SB/out.txt"
}

echo "== r433 twin: POS (the certified posture -- expect GREEN GATE_FAIL=0)"
rm -rf "$SB/state" "$LEGDIR"; mkdir -p "$SB/state"
run_leg POS
ARM=POS
check "R433_PREFLIGHT_OK" "$ARM preflight"
check "R433_W14_STOPPED" "$ARM w14 stop gate"
check "R433_BOOT_OK" "$ARM boot"
check "R433_IDENTITY_OK" "$ARM identity gate"
check "lmcache_lines=7" "$ARM lmcache census"
check "gate_on_lines=3" "$ARM gate=on census (the ctrl-banked 3)"
check "tracebacks=0" "$ARM tracebacks census"
check "R433_KVSHAPE_OK" "$ARM kvshape oracle (17, 2, 832, 2, 256)"
check "R433_G2_CLEAN_FACE_OK n_ok=1" "$ARM G2 p139 clean face"
check "t1=6.213852 t2=1.882537 retrieve_before=0 retrieve_after=2" "$ARM G3 aa times"
check "R433_G3_REHIT_AA_OK retrieve_delta=2" "$ARM G3 re-hit A/A"
check "R433_G4_DEATH_SEQUENCE_CLEAN" "$ARM G4 death sequence"
check "R433_G5_CLEAN_TRANSFERS_OK" "$ARM G5 clean transfers"
check "KERNEL_HEALTH\[r433\]: OK" "$ARM kernel health"
check "R433_KVFP8_LMC_VERDICT GREEN GATE_FAIL=0" "$ARM GREEN verdict"
check "W14_FINAL rc=0 GEN_OK" "$ARM exit-trap W14 restore"
check "kvshape=17_2_832_2_256" "$ARM verdict kvshape form"
NP=$(grep -c "PROMPT_OK" "$SB/out.txt" 2>/dev/null || echo 0)
[ "$NP" = "3" ] && ok "$ARM text battery 3/3 PROMPT_OK" || no "$ARM text battery ($NP/3)"
[ "$(cat "$SB/rc.txt")" = "0" ] && ok "$ARM rc=0" || no "$ARM rc=$(cat "$SB/rc.txt")"
[ -f "$LEGDIR/aa_times.txt" ] && ok "$ARM bank aa_times.txt" || no "$ARM bank aa_times.txt"
[ -f "$LEGDIR/posture.txt" ] && ok "$ARM bank posture.txt" || no "$ARM bank posture.txt"
grep -q "kernel_fault_lines=0" "$LEGDIR/markers.txt" 2>/dev/null \
  && ok "$ARM bank markers kernel_fault_lines=0" || no "$ARM bank markers kernel fault line"
grep -q "store_lines=2" "$LEGDIR/posture.txt" 2>/dev/null \
  && ok "$ARM posture store_lines=2 (the aa pass-1 stores)" || no "$ARM posture store_lines"

echo "== r433 twin: N1 (the mxfp4 packed-row kvshape -- the oracle reds)"
rm -rf "$SB/state" "$LEGDIR"; mkdir -p "$SB/state"; touch "$SB/state/kvshape_packed"
run_leg N1
ARM=N1
check "R433_KVSHAPE: FAIL (the mxfp4 PACKED-ROW geometry" "$ARM kvshape red"
check "R433_KVFP8_LMC_VERDICT RED" "$ARM RED verdict"

echo "== r433 twin: N2 (a traceback in the serve log -- the censuses red)"
rm -rf "$SB/state" "$LEGDIR"; mkdir -p "$SB/state"; touch "$SB/state/traceback"
run_leg N2
ARM=N2
check "R433_BOOT_TRACEBACKS: FAIL" "$ARM boot census red"
check "R433_G5_FAIL tracebacks=" "$ARM G5 red"
check "R433_KVFP8_LMC_VERDICT RED" "$ARM RED verdict"

echo "== r433 twin: N3 (the aa pass-2 text drifts -- the restore oracle reds)"
rm -rf "$SB/state" "$LEGDIR"; mkdir -p "$SB/state"; touch "$SB/state/aa_drift"
run_leg N3
ARM=N3
check "R433_G3_FAIL_TEXT_DRIFT" "$ARM G3 text drift red"
check "R433_KVFP8_LMC_VERDICT RED" "$ARM RED verdict"

echo "== r433 twin: N4 (no gate=on lines -- the posture censuses red)"
rm -rf "$SB/state" "$LEGDIR"; mkdir -p "$SB/state"; touch "$SB/state/no_gate_on"
run_leg N4
ARM=N4
check "R433_POSTURE: FAIL (no ARC_LMC_MX_POSTURE gate=on kv_dtype=fp8_e4m3 line" "$ARM boot posture red"
check "R433_POST_GATE_ON: FAIL" "$ARM POST posture red"
check "R433_KVFP8_LMC_VERDICT RED" "$ARM RED verdict"

echo "== r433 twin: N5 (an LMC NOTE on a non-MX boot -- the posture confound reds)"
rm -rf "$SB/state" "$LEGDIR"; mkdir -p "$SB/state"; touch "$SB/state/note_line"
run_leg N5
ARM=N5
check "R433_LMC_NOTE: FAIL" "$ARM NOTE red"
check "R433_KVFP8_LMC_VERDICT RED" "$ARM RED verdict"

echo "== r433 twin: N6 (host port 8000 bound -- the W14 stop HARD-STOPS)"
rm -rf "$SB/state" "$LEGDIR"; mkdir -p "$SB/state"; touch "$SB/state/port_bound"
run_leg N6
ARM=N6
check "R433_W14_STOP: FAIL (host port 8000 still has a listener" "$ARM w14 stop red"
check "W14_FINAL rc=0 GEN_OK" "$ARM trap still restores W14"
if grep -q "R433_BOOT_OK" "$SB/out.txt"; then no "$ARM never booted (gate must stop the leg)"; else ok "$ARM never booted"; fi
[ "$(cat "$SB/rc.txt")" = "1" ] && ok "$ARM rc=1 (the hard stop)" || no "$ARM rc=$(cat "$SB/rc.txt")"

echo "== r433 twin: N7 (the wrong responder identity -- the identity gate HARD-STOPS)"
rm -rf "$SB/state" "$LEGDIR"; mkdir -p "$SB/state"; touch "$SB/state/identity_wrong"
run_leg N7
ARM=N7
check "R433_IDENTITY: FAIL" "$ARM identity red"
check "W14_FINAL rc=0 GEN_OK" "$ARM trap still restores W14"
if grep -q "R433_G3_REHIT" "$SB/out.txt"; then no "$ARM no faces ran past the stop"; else ok "$ARM no faces ran past the stop"; fi
[ "$(cat "$SB/rc.txt")" = "1" ] && ok "$ARM rc=1 (the hard stop)" || no "$ARM rc=$(cat "$SB/rc.txt")"

echo "R433_TWIN verdict: PASS=$PASS FAIL=$FAIL"
[ "$FAIL" = "0" ] && echo "R433_TWIN_OK" || { echo "R433_TWIN_FAIL"; exit 1; }
