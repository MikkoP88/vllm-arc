#!/usr/bin/bash
# r434_twin_selftest.sh -- THE r434 PRE-RIG WHOLE-RUNNER LOCAL BATTERY
# (the owner x3 directive: the WHOLE runner validated locally BEFORE any
# rig contact; the class = parse errors, unset vars, vacuous gates).
#
# Part 1, the static gates over the exact emitted bytes: the parse gate
# (/usr/bin/bash -n, an absolute bash), the CR-byte scan, the PYEOF
# heredoc py_compile.
#
# Part 2, THE STUB TWIN: the whole runner executed end-to-end over a
# census-faithful stub rig -- stub docker (every call form the runner
# makes: the exec flag forms -d/-e/-i, the KITPROOF docker-run, the sh -c
# sixeng extraction, the f2g-probe python - form, the p139 forms), stub
# curl (health/models/metrics/completions, the aa face's -o/-w/-d@
# forms, the store/retrieve + [kvop]/[kvhit]/[fm3]/[r431side] appends at
# the aa events -- the RE-SITE class: the transfer-family lines fire at
# the first transfers, never at health), stub ss, stub dmesg, stub
# sleep (fast polls), a python3 shim, and a stub `bash` that dispatches
# ONLY the serve-script call onto the stub serve script (everything else
# passes through to /usr/bin/bash verbatim -- the runner's own bytes run
# EXACT; the shebang ABSOLUTE on every stub: the MSYS env-shebang
# infinite-emulation loop law).
#
# The arms (the existence-only-green-gate law -- every gate proven to
# FAIL on its defect class, never pass vacuously):
#   POS  the certified gemma posture -> GREEN GATE_FAIL=0, all faces
#   N1   the sixeng announce holds no extra-engine lines -> the sixeng census DRIFTs
#   N2   a traceback in the serve log  -> the boot + G5 censuses red
#   N3   the aa pass-2 text drifts     -> G3_FAIL_TEXT_DRIFT
#   N4   no gate=on posture lines      -> the boot + POST censuses red
#   N5   the KITPROOF docker-run refuses -> the kit gate HARD-STOPS (rc=1, never booted)
#   N5b  the imports pass but the src-override finder marker is absent -> the FINDER
#        gate reds (the first r434 launch's real refusal class)
#   N6   host port 8000 still bound    -> the W14 stop HARD-STOPS (rc=1)
#   N7   the wrong responder identity  -> the identity gate HARD-STOPS
#   N8   the fix-channel absent (no reseat / no [r431side] / no [kvtag] / no walk
#        source / no kvop-kvhit-fm3) -> every fix-byte gate reds, leg completes RED
#   N9   an LMC NOTE on a non-MX boot  -> R434_LMC_NOTE reds
#   N10  the engine dies logging a traceback (never alive, never healthy)
#        -> the boot loop's dead-engine early exit (rc=1, boot=FAIL, no face)
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
SB=$REPO/.scratch/r434twin
RUNNER=$REPO/tools/ar/r434_gemma_fp8both_lmc_validation.sh
SHIPPER=$REPO/tools/ar/r434_ship_validation.sh
LEGDIR=$SB/root/build/p77_r434_gemma_fp8both_lmc
PASS=0; FAIL=0
ok() { PASS=$((PASS+1)); echo "  PASS: $1"; }
no() { FAIL=$((FAIL+1)); echo "  FAIL: $1"; }
check() { if grep -q -- "$1" "$SB/out.txt"; then ok "$2"; else no "$2 (missing: $1)"; fi; }

echo "== r434 twin: static gates"
/usr/bin/bash -n "$RUNNER" && ok "bash -n runner" || no "bash -n runner"
/usr/bin/bash -n "$SHIPPER" && ok "bash -n shipper" || no "bash -n shipper"
CR=$(tr -cd '\r' < "$RUNNER" | wc -c); CR2=$(tr -cd '\r' < "$SHIPPER" | wc -c)
[ "$CR" = "0" ] && [ "$CR2" = "0" ] && ok "CR-free bytes" || no "CR bytes ($CR/$CR2)"
# the shipper's pinned md5s == the repo bytes (the byte-derived pin law)
LSS=$(md5sum "$REPO/tools/serve_arc_b70.sh" | cut -d' ' -f1)
[ "$LSS" = "e824a9eeb3f47fa9d76baefbf0a0e72d" ] \
  && ok "shipper serve pin == repo bytes" || no "shipper serve pin drift ($LSS)"

echo "== r434 twin: sandbox build"
rm -rf "$SB"
mkdir -p "$SB/bin" "$SB/state" "$SB/root/build/r434" "$SB/root/build/p77_r434_gemma_fp8both_lmc" "$SB/tmp"
export TWIN_SB="$SB"
cp "$REPO/tools/serve_arc_b70.sh" "$SB/root/build/serve_arc_b70.sh"
cp "$REPO/tools/ar/p139/p139_conc.py" "$SB/root/build/p139_conc.py"
cp "$REPO/tools/ar/r431_overlays/r431_gemma_probe_det.py" "$SB/root/build/r434/r431_gemma_probe_det.py"
cp "$REPO/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py" "$SB/root/build/r434/vllm_v1_adapter.py"
cp "$REPO/vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py" "$SB/root/build/r434/lmc_twohs_transfer.py"
touch "$SB/root/build/chat_template_gemma4.jinja"

# the PYEOF heredoc compile (every python heredoc, extracted byte-exact)
python - "$RUNNER" > "$SB/tmp/pyeof.txt" <<'PYEOF'
import re, sys
raw = open(sys.argv[1], encoding="utf-8").read()
n = 0
for m in re.finditer(r"<<\s*['\"]?([A-Z_]+)['\"]?[^\n]*\n(.*?)\n\1['\"]?[^\n]*\n", raw, re.S):
    compile(m.group(2), "<heredoc:%s>" % m.group(1), "exec")
    n += 1
print("HEREDOCS_OK n=%d" % n)
PYEOF
grep -q "HEREDOKS_OK\|HEREDOCS_OK n=" "$SB/tmp/pyeof.txt" && ok "PYEOF heredocs compile ($(grep -o 'n=[0-9]*' "$SB/tmp/pyeof.txt"))" || { no "PYEOF heredoc compile"; cat "$SB/tmp/pyeof.txt"; }

cat > "$SB/bin/bash" << 'EOF'
#!/usr/bin/bash
# the twin's dispatch bash -- shebang ABSOLUTE on purpose: an env/PATH
# shebang on a PATH-shadowing bash stub re-enters its own shebang chain
# at every exec (env -> PATH -> this stub -> emulate -> env -> ...) and
# spins forever with a growing argv. The real /usr/bin/bash binary
# terminates the chain. The body: ONLY the serve-script call is
# redirected to the stub serve script; every other invocation passes
# through verbatim (the runner's bytes run EXACT) -- in BOTH the
# `bash SCRIPT` case and the shebang-interpreter case ($1 = the script
# to run), re-exec'ing $@ under the real bash is the correct
# pass-through, because bash runs a script directly without re-emulating
# its shebang.
SB=${TWIN_SB:?}
if [ "${1:-}" = "$SB/root/build/serve_arc_b70.sh" ]; then
  exec /usr/bin/bash "$SB/stub_serve.sh"
fi
exec /usr/bin/bash "$@"
EOF

cat > "$SB/bin/docker" << 'EOF'
#!/usr/bin/bash
# the twin's stub docker -- census-faithful: every runner call form maps
# onto $SB/state, the greps exec FOR REAL over the sandbox log.
SB=${TWIN_SB:?}
STATE=$SB/state
CNAME=arc-r434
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
    case "$*" in
      *KPYEOF*)
        if [ -f "$STATE/kitproof_fail" ]; then
          echo "KITPROOF FAIL ImportError('twin-injected: the bound set did not import on cert32')"
        elif [ -f "$STATE/kitproof_no_finder" ]; then
          # the imports pass but the src-override finder marker is ABSENT
          # (the serve-context import surface never installed) -- the FIRST
          # grep reds: the finder gate is not vacuous
          echo "KITPROOF det_import ok arm_r431=True arm_r429=True"
          echo "KITPROOF adapter_import ok impl=True"
          echo "KITPROOF xfer_import ok install=True"
        else
          echo "KITPROOF src_overrides_installed"
          echo "KITPROOF det_import ok arm_r431=True arm_r429=True"
          echo "KITPROOF adapter_import ok impl=True"
          echo "KITPROOF xfer_import ok install=True"
        fi
        exit 0 ;;
      *IMAGE_MANIFEST*)
        echo "cert32_fork_sha=39302ee15879b9b2a3c9ab860a22277f82cb751f" ;;
    esac
    exit 0 ;;
  cp)
    src=$1; dst=$2
    case "$src" in "$CNAME":*) src="$STATE/$(basename "${src#*:}")" ;; esac
    case "$dst" in "$CNAME":*) dst="$STATE/$(basename "${dst#*:}")" ;; esac
    cp "$src" "$dst"; exit $? ;;
  exec)
    # strip the leading flag forms the runner emits: -d, -i, -e VALUE
    while [ "${1:-}" = "-d" ] || [ "${1:-}" = "-i" ] || [ "${1:-}" = "-e" ]; do
      [ "${1:-}" = "-e" ] && shift
      shift
    done
    [ "${1:-}" = "$CNAME" ] && shift
    op=${1:-}
    case "$op" in
      /opt/venv/bin/python)
        shift
        if [ "${1:-}" = "-" ]; then
          # the f2g probe: python - "<hs set>" -> the image's own fp8 law
          shift
          echo "f2_base BYTES_FP8_KV=256 D_DEFAULT=128"
          echo "f2_nofp8 slot_bytes_fp8_branch=absent"
          for hs in $1; do
            echo "f2g hs=$hs slot_bytes=$((2 * hs))"
          done
          exit 0
        fi
        LEN=$2; MAX=$3; NN=$4; TAG=$5
        printf '{"n_ok": %s, "len": %s, "maxout": %s, "tag": "%s"}\n' \
          "$NN" "$LEN" "$MAX" "$TAG" > "$STATE/p139_conc_$TAG.json" &
        exit 0 ;;
      pgrep) [ -f "$STATE/engine_alive" ] && exit 0; exit 1 ;;
      grep|tail) maplast "$@"; exit $? ;;
      sh)
        shift  # -c
        sc="${@: -1}"
        sc="${sc//\/root\/serve_full.log/$STATE/serve_full.log}"
        /usr/bin/bash -c "$sc"
        exit $? ;;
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
# the twin's stub curl -- health/models/metrics/completions; the aa face
# appends the store (pass 1) / retrieve (pass 2) lines + the
# transfer-family lines ([kvop]/[kvhit]/[fm3]/[r431side] -- the RE-SITE
# class: they fire at the first transfers, never at health), with the
# banked t1/t2 times.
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
  # health waits BOUNDED for the stub serve to finish its census block
  # (real /usr/bin/sleep -- the runner's `sleep` is stubbed instant): the
  # real engine's health-200 implies the boot log is written; without the
  # wait the MSYS-spawned stub can lose the runner's collapsed poll loop
  */health)
    for _i in $(seq 1 120); do
      [ -f "$STATE/healthy" ] && exit 0
      /usr/bin/sleep 0.1
    done
    exit 7 ;;
  */v1/models)
    if [ -f "$STATE/identity_wrong" ]; then
      echo '{"object":"list","data":[{"id":"qwen3.8-27b-fp8"}]}'
    else
      echo '{"object":"list","data":[{"id":"gemma4-31b"}]}'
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
          if [ ! -f "$STATE/no_fixchannel" ]; then
            printf '[kvop] op=store chunk=0 engine=g0\n[kvop] op=store chunk=1 engine=g0\n' >> "$STATE/serve_full.log"
            printf '[r431side] coerced bs=64 hs=256 n=1\n[r431side] coerced bs=128 hs=512 n=1\n' >> "$STATE/serve_full.log"
          fi
        else
          t=1.882537
          printf 'retrieve chunk=0 tokens=1600 (restored)\nretrieve chunk=1 tokens=1600 (restored)\n' >> "$STATE/serve_full.log"
          if [ ! -f "$STATE/no_fixchannel" ]; then
            printf '[kvop] op=retrieve chunk=0 engine=g0\n[kvop] op=retrieve chunk=1 engine=g0\n' >> "$STATE/serve_full.log"
            printf '[kvhit] hits=1 lookup=1\n[fm3] load row=0 tokens=1600\n' >> "$STATE/serve_full.log"
          fi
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
# the twin's stub serve script -- the g0-banked gemma boot lines + the
# census-faithful engine log (the six-group announce, the kvtag boot
# family, the reseat lines, the walk-source line, the six kv-shape
# lines at num_mtp_layers: 0)
SB=${TWIN_SB:?}
STATE=$SB/state
# the engine is ALIVE from its first log line (the rig ordering): raised
# BEFORE the census block so the runner's boot loop never sees the N2
# traceback line without a live engine (that pair is the runner's legit
# dead-engine early exit -- it fired at poll 0 in a twin run and reded the
# arm's boot instead of its census; a stub-fidelity race, not a runner defect)
# -- EXCEPT under boot_trace_dead (the N10 arm: the engine dies logging a
# traceback -- never alive, never healthy)
[ -f "$STATE/boot_trace_dead" ] || touch "$STATE/engine_alive"
# tmpl= rides the inherited $R (the real serve form emits the ACTUAL
# ARC_TEMPLATE value -- serve_arc_b70.sh:914 -- and the runner passes
# ARC_TEMPLATE=$R/chat_template_gemma4.jinja; under the twin R is the
# sandbox root, on the rig /root/build: byte-identical there)
echo "ARC_SERVE_LAUNCHED image=vllm-arc:v0.30.0-b70-cert32 name=arc-r434 model=/models/gemma4-31b served=gemma4-31b quant=fp8 qcfg= graph=1 spec=0 gmu=0.8 maxlen=40960 mnbt=8192 seqs=64 fp8=0 xgc=0 tmpl=${R:-/root/build}/chat_template_gemma4.jinja rp=<none> tp=<none> port=8000"
echo "ARC_SERVE_KNOBS dtype=float16 kvdtype=fp8_e4m3 attn_fa2=1"
echo "ARC_SERVE_SKIN family=gemma tmpl=${R:-/root/build}/chat_template_gemma4.jinja rp=<none> tp=<none>"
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
  if [ -f "$STATE/traceback" ] || [ -f "$STATE/boot_trace_dead" ]; then
    echo "Traceback (most recent call last):"
  fi
  # THE SIX-GROUP ANNOUNCE (the launch-6-proven geometry: 5 sliding
  # 64x8xhs256 + 1 full 128x2xhs512, 10 layers each -- at fp8 the slots
  # are 512/1024, page 262144 both) for BOTH TP ranks
  for rk in 0 1; do
    echo "(Worker_TP$rk pid=1$rk) INFO lmc LMCache multi-group attention: 6 groups, primary g=0 bs=64 kvh=8 hs=256 dtype=float16 (10 layers), extras=[1, 2, 3, 4, 5]"
    if [ ! -f "$STATE/sixeng_drift" ]; then
      for g in 1 2 3 4; do
        echo "(Worker_TP$rk pid=1$rk) INFO lmc LMCache attn extra engine built: g=$g bs=64 kvh=8 hs=256 dtype=float16 (10 layers)"
      done
      echo "(Worker_TP$rk pid=1$rk) INFO lmc LMCache attn extra engine built: g=5 bs=128 kvh=2 hs=512 dtype=float16 (10 layers)"
    fi
  done
  # the kvtag boot family + the reseat lines + the walk-source line
  # (suppressed whole under no_fixchannel)
  if [ ! -f "$STATE/no_fixchannel" ]; then
    echo "[kvwrap] installed keys=4 ops=2 sm=1 conn=4/4 deferred=0 pid=100"
    echo "[kvseedwrap] deferred seed-absent pid=100"
    echo "[kvtag] role=scheduler sig=fa5e9c21 kv_dtype=fp8_e4m3"
    echo "[kvtag] role=worker sig=fa5e9c21 kv_dtype=fp8_e4m3 (TP0)"
    echo "[kvtag] role=worker sig=fa5e9c21 kv_dtype=fp8_e4m3 (TP1)"
    echo "[r431seat] reseat n=1 pid=100"
    echo "[r431seat] reseat n=1 pid=200"
    echo "[r431seat] reseat n=1 pid=201"
    echo "INFO lmc LMCache scheduler walk source=handoff (fa_g_idx=5 fa_g_idxs=[5] idx_layers=50)"
  fi
  # the six kv-shape lines (two geometries, three engines each, every
  # one num_mtp_layers: 0 -- MTP structurally absent on gemma)
  for g in 0 1 2 3 4 5; do
    if [ "$g" = "5" ]; then shp="(1, 2, 1024, 2, 512)"; else shp="(1, 2, 512, 2, 256)"; fi
    echo "INFO adapter use mla: False, kv shape: $shp, num_mtp_layers: 0 (engine g$g)"
  done
  echo "INFO pool GPU KV cache size: 398,363 tokens, Maximum concurrency for 40,960 tokens per request: 1.52x"
} >> "$STATE/serve_full.log"
# a dead engine (N10) never turns healthy; every other arm does once its
# census block is fully written
[ -f "$STATE/boot_trace_dead" ] || touch "$STATE/healthy" "$STATE/engine_alive"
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

echo "== r434 twin: POS (the certified gemma posture -- expect GREEN GATE_FAIL=0)"
rm -rf "$SB/state" "$LEGDIR"; mkdir -p "$SB/state"
run_leg POS
ARM=POS
check "R434_PREFLIGHT_OK" "$ARM preflight"
check "R434_KITPROOF_OK" "$ARM kitproof (the bound set imports ARMED on cert32)"
check "R434_W14_STOPPED" "$ARM w14 stop gate"
check "R434_BOOT_OK" "$ARM boot"
check "R434_IDENTITY_OK" "$ARM identity gate"
check "lmcache_lines=7" "$ARM lmcache census"
check "gate_on_lines=3" "$ARM gate=on census (the ctrl-banked 3)"
check "reseat_lines=3" "$ARM reseat census (3 processes)"
check "R434_RESEAT_OK reseat_lines=3" "$ARM reseat gate"
check "R434_TAG_BOOT_OK" "$ARM kvtag boot gate"
check "walk_source_lines=1" "$ARM walk-source census"
check "R434_SIXENG_OK" "$ARM sixeng census"
check "sixeng_census class=EXACT ranks=2 ok=2" "$ARM sixeng EXACT form"
check "R434_MXREC_OK" "$ARM mxrec absent-class"
check "R434_KVSHAPE_OK" "$ARM kvshape census (n=6, all num_mtp_layers: 0)"
check "R434_G2_CLEAN_FACE_OK n_ok=1" "$ARM G2 p139 clean face"
check "t1=6.213852 t2=1.882537 retrieve_before=0 retrieve_after=4" "$ARM G3 aa times"
check "R434_G3_REHIT_AA_OK retrieve_delta=4" "$ARM G3 re-hit A/A"
check "R434_G4_DEATH_SEQUENCE_CLEAN" "$ARM G4 death sequence"
check "R434_G5_CLEAN_TRANSFERS_OK" "$ARM G5 clean transfers"
check "R434_C_SIDE_OK" "$ARM C_SIDE (the caller-coherent re-publish)"
check "KERNEL_HEALTH\[r434\]: OK" "$ARM kernel health"
check "R434_GEMMA_FP8BOTH_LMC_VERDICT GREEN GATE_FAIL=0" "$ARM GREEN verdict"
# the verdict's census fields are BARE values (mkv) -- never the r433 doubled
# key form (lmcache=lmcache_lines=7); every census value asserted at once
check "lmcache=7 reseat=3 coerced=2 stores=2 retrieves=4 kvhit=1 fm3=1 refusals=0 gate_on_post=3" "$ARM bare-value verdict fields (the mkv de-doubling)"
check "W14_FINAL rc=0 GEN_OK" "$ARM exit-trap W14 restore"
NP=$(grep -c "PROMPT_OK" "$SB/out.txt" 2>/dev/null || echo 0)
[ "$NP" = "3" ] && ok "$ARM text battery 3/3 PROMPT_OK" || no "$ARM text battery ($NP/3)"
[ "$(cat "$SB/rc.txt")" = "0" ] && ok "$ARM rc=0" || no "$ARM rc=$(cat "$SB/rc.txt")"
for f in aa_times.txt posture.txt markers.txt sixeng.txt f2_record.txt kvtag_boot_lines.txt kvshape_lines.txt kitproof.txt leg_env.txt; do
  [ -f "$LEGDIR/$f" ] && ok "$ARM bank $f" || no "$ARM bank $f"
done
grep -q "store_lines=2" "$LEGDIR/posture.txt" 2>/dev/null \
  && ok "$ARM posture store_lines=2 (the aa pass-1 stores)" || no "$ARM posture store_lines"
grep -q "kvop_retrieve_lines=2" "$LEGDIR/posture.txt" 2>/dev/null \
  && ok "$ARM posture kvop_retrieve_lines=2" || no "$ARM posture kvop_retrieve"
grep -q "kvhit_lines=1" "$LEGDIR/posture.txt" 2>/dev/null \
  && ok "$ARM posture kvhit_lines=1" || no "$ARM posture kvhit"
grep -q "fm3_lines=1" "$LEGDIR/posture.txt" 2>/dev/null \
  && ok "$ARM posture fm3_lines=1" || no "$ARM posture fm3"
grep -q "coerced_lines=2" "$LEGDIR/posture.txt" 2>/dev/null \
  && ok "$ARM posture coerced_lines=2 (one per geometry)" || no "$ARM posture coerced"
grep -q "r431side_total=2" "$LEGDIR/posture.txt" 2>/dev/null \
  && ok "$ARM posture r431side_total=2 == coerced (no unclassed forms)" || no "$ARM posture r431side_total"
grep -q "refusal_lines_post=0" "$LEGDIR/posture.txt" 2>/dev/null \
  && ok "$ARM posture refusals 0 through the suite" || no "$ARM posture refusals post"
grep -q "kernel_fault_lines=0" "$LEGDIR/markers.txt" 2>/dev/null \
  && ok "$ARM bank markers kernel_fault_lines=0" || no "$ARM bank markers kernel fault line"

echo "== r434 twin: N1 (no extra-engine announce lines -- the sixeng census DRIFTs)"
rm -rf "$SB/state" "$LEGDIR"; mkdir -p "$SB/state"; touch "$SB/state/sixeng_drift"
run_leg N1
ARM=N1
check "R434_SIXENG: FAIL" "$ARM sixeng DRIFT red"
check "R434_GEMMA_FP8BOTH_LMC_VERDICT RED" "$ARM RED verdict"

echo "== r434 twin: N2 (a traceback in the serve log -- the censuses red)"
rm -rf "$SB/state" "$LEGDIR"; mkdir -p "$SB/state"; touch "$SB/state/traceback"
run_leg N2
ARM=N2
check "R434_BOOT_TRACEBACKS: FAIL" "$ARM boot census red"
check "R434_G5_FAIL tracebacks=" "$ARM G5 red"
check "R434_GEMMA_FP8BOTH_LMC_VERDICT RED" "$ARM RED verdict"

echo "== r434 twin: N3 (the aa pass-2 text drifts -- the restore oracle reds)"
rm -rf "$SB/state" "$LEGDIR"; mkdir -p "$SB/state"; touch "$SB/state/aa_drift"
run_leg N3
ARM=N3
check "R434_G3_FAIL_TEXT_DRIFT" "$ARM G3 text drift red"
check "R434_GEMMA_FP8BOTH_LMC_VERDICT RED" "$ARM RED verdict"

echo "== r434 twin: N4 (no gate=on lines -- the posture censuses red)"
rm -rf "$SB/state" "$LEGDIR"; mkdir -p "$SB/state"; touch "$SB/state/no_gate_on"
run_leg N4
ARM=N4
check "R434_POSTURE: FAIL (no ARC_LMC_MX_POSTURE gate=on kv_dtype=fp8_e4m3 line" "$ARM boot posture red"
check "R434_POST_GATE_ON: FAIL" "$ARM POST posture red"
check "R434_GEMMA_FP8BOTH_LMC_VERDICT RED" "$ARM RED verdict"

echo "== r434 twin: N5 (the KITPROOF docker-run refuses -- the kit gate HARD-STOPS)"
rm -rf "$SB/state" "$LEGDIR"; mkdir -p "$SB/state"; touch "$SB/state/kitproof_fail"
run_leg N5
ARM=N5
check "R434_KITPROOF: FAIL" "$ARM kitproof red"
check "W14_FINAL rc=0 GEN_OK" "$ARM trap still restores W14"
if grep -q "R434_BOOT_OK" "$SB/out.txt"; then no "$ARM never booted (gate must stop the leg)"; else ok "$ARM never booted"; fi
[ "$(cat "$SB/rc.txt")" = "1" ] && ok "$ARM rc=1 (the hard stop)" || no "$ARM rc=$(cat "$SB/rc.txt")"

echo "== r434 twin: N5b (the imports pass but the src-override finder marker is absent -- the FINDER gate reds: the first launch's REAL refusal class, the vendored __init__ hard-importing the lmcache-main name on 0.5.6)"
rm -rf "$SB/state" "$LEGDIR"; mkdir -p "$SB/state"; touch "$SB/state/kitproof_no_finder"
run_leg N5b
ARM=N5b
check "R434_KITPROOF: FAIL (the arc src-override finder did not install" "$ARM finder-gate red (the non-vacuity proof for the new gate)"
check "W14_FINAL rc=0 GEN_OK" "$ARM trap still restores W14"
if grep -q "R434_BOOT_OK" "$SB/out.txt"; then no "$ARM never booted (gate must stop the leg)"; else ok "$ARM never booted"; fi
[ "$(cat "$SB/rc.txt")" = "1" ] && ok "$ARM rc=1 (the hard stop)" || no "$ARM rc=$(cat "$SB/rc.txt")"

echo "== r434 twin: N6 (host port 8000 bound -- the W14 stop HARD-STOPS)"
rm -rf "$SB/state" "$LEGDIR"; mkdir -p "$SB/state"; touch "$SB/state/port_bound"
run_leg N6
ARM=N6
check "R434_W14_STOP: FAIL (host port 8000 still has a listener" "$ARM w14 stop red"
check "W14_FINAL rc=0 GEN_OK" "$ARM trap still restores W14"
if grep -q "R434_BOOT_OK" "$SB/out.txt"; then no "$ARM never booted (gate must stop the leg)"; else ok "$ARM never booted"; fi
[ "$(cat "$SB/rc.txt")" = "1" ] && ok "$ARM rc=1 (the hard stop)" || no "$ARM rc=$(cat "$SB/rc.txt")"

echo "== r434 twin: N7 (the wrong responder identity -- the identity gate HARD-STOPS)"
rm -rf "$SB/state" "$LEGDIR"; mkdir -p "$SB/state"; touch "$SB/state/identity_wrong"
run_leg N7
ARM=N7
check "R434_IDENTITY: FAIL" "$ARM identity red"
check "W14_FINAL rc=0 GEN_OK" "$ARM trap still restores W14"
if grep -q "R434_G3_REHIT" "$SB/out.txt"; then no "$ARM no faces ran past the stop"; else ok "$ARM no faces ran past the stop"; fi
[ "$(cat "$SB/rc.txt")" = "1" ] && ok "$ARM rc=1 (the hard stop)" || no "$ARM rc=$(cat "$SB/rc.txt")"

echo "== r434 twin: N8 (the fix-channel absent -- every fix-byte gate reds)"
rm -rf "$SB/state" "$LEGDIR"; mkdir -p "$SB/state"; touch "$SB/state/no_fixchannel"
run_leg N8
ARM=N8
check "R434_RESEAT: FAIL" "$ARM reseat red"
check "R434_TAG_BOOT: FAIL" "$ARM kvtag boot red"
check "R434_WALK_SOURCE: FAIL" "$ARM walk-source red"
check "R434_KVOP_RETRIEVE: FAIL" "$ARM kvop retrieve red"
check "R434_KVHIT: FAIL" "$ARM kvhit red"
check "R434_FM3: FAIL" "$ARM fm3 red"
check "R434_C_SIDE: FAIL" "$ARM C_SIDE red"
check "R434_GEMMA_FP8BOTH_LMC_VERDICT RED" "$ARM RED verdict (leg completes)"

echo "== r434 twin: N9 (an LMC NOTE on a non-MX boot -- the posture confound reds)"
rm -rf "$SB/state" "$LEGDIR"; mkdir -p "$SB/state"; touch "$SB/state/note_line"
run_leg N9
ARM=N9
check "R434_LMC_NOTE: FAIL" "$ARM NOTE red"
check "R434_GEMMA_FP8BOTH_LMC_VERDICT RED" "$ARM RED verdict"

echo "== r434 twin: N10 (the engine dies logging a traceback -- the boot loop's dead-engine early exit)"
rm -rf "$SB/state" "$LEGDIR"; mkdir -p "$SB/state"; touch "$SB/state/boot_trace_dead"
run_leg N10
ARM=N10
check "\[r434\] TRACEBACK poll=" "$ARM dead-engine early exit"
check "R434_BOOT: FAIL" "$ARM boot FAIL"
check "GATE_FAIL=1 boot=FAIL" "$ARM RED verdict (boot=FAIL, no face ran)"
check "W14_FINAL rc=0 GEN_OK" "$ARM exit-trap W14 restore still fires"
[ "$(cat "$SB/rc.txt")" = "1" ] && ok "$ARM rc=1" || no "$ARM rc=$(cat "$SB/rc.txt")"
[ "$(grep -c 'PROMPT_OK' "$SB/out.txt" 2>/dev/null || true)" = "0" ] \
  && ok "$ARM no text battery past the boot stop" || no "$ARM text battery ran past the boot stop"

echo "R434_TWIN verdict: PASS=$PASS FAIL=$FAIL"
[ "$FAIL" = "0" ] && echo "R434_TWIN_OK" || { echo "R434_TWIN_FAIL"; exit 1; }
