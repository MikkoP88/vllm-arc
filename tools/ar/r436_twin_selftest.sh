#!/usr/bin/env bash
# r436_twin_selftest.sh -- THE WHOLE-RUNNER LOCAL BATTERY for the DENSE
# qwen3.8 churn-cell load proof (the pre-rig directive, OWNER x3: the
# complete runner executed end-to-end over a census-faithful stub rig,
# GREEN TWICE before any rig contact; NO GPU, NO rig contact, W14
# untouched -- it does not exist here).
#
# PART 1 -- static gates: the runner + the shipper parse-clean + CR-free;
# the shipper's md5 pins == the committed repo bytes; the runner md5 ==
# the emitted bytes (a regen drift refuses); every heredoc tag digit-free
# and every heredoc body python-compilable; every leg-dir write target
# case-unique (the NTFS staging collapse -- the launch-3 lesson).
#
# PART 2 -- the stub twin: a sandbox ($SB) with stub bash/docker/curl/ss/
# pgrep/sleep/xpu-smi/dmesg/free/python3 + stub_serve.sh (the census
# block) + stub_r262.sh (the W14 restore).  The stub docker keys the
# KITPROOF runs (INERT vs ARMED by the -e arm env), the IMAGE_MANIFEST
# run and the md5sum kit census; docker exec maps the LAST /root/* arg to
# the stub state's serve_full.log (the r434 maplast law).  The stub serve
# writes the banked DENSE boot lines (boot.txt: the r433-banked forms --
# textonly=0 compile=default, quant=fp8 fp8=1, dtype=float16
# kvdtype=fp8_e4m3, family=qwen) + the DENSE ENGINE CENSUS (the 4-engine
# topology: vllm-instance + vllm-instance-mamba per worker, the hybrid
# attn-17/mamba-48 line, the kv_shape=(17, 2, 832, 2, 256) metadata x2,
# the XPU pool 398,363; the first-use r43kvfmt/r43xfer transfer markers
# are emitted by the stub curl LAZILY on the first generation -- never at
# boot, the launch-1 lesson) + the full
# instrument census block (the [r435wrap]/[r435pool]/[r435occ] families,
# the kvtag + r421 lines, the meter lines); the stub curl appends the
# load events (the DENSE no-indexer form: idx=0 extras=0, attn>0) / store
# lines / [r435match] lines per the leg's real sequencing (CHURN2 load
# 5760, MIX1 load 1920, MIX2 load 3840 -- the mask-depth arithmetic
# PASS2-MIX2=MIX1 holds exactly at the dense 832 tolerance).
#
# THE ARMS (every gate proven non-vacuous -- the existence-only-green-
# gate law; the arm's state file names the defect it injects):
#   POS            the full GREEN leg: GATE_FAIL=0 I_FAIL=0, every
#                  census at its expected numbers (the dense topology
#                  + the ZERO-RING expectation + the ARC quiesce), the
#                  hot-chain close kept (arc-r436 left serving, NO W14
#                  restore)
#   PARKED         a prior arc chain head (arc-r435) in docker ps -a ->
#                  the head removal fires, then GREEN
#   ARGS3MISS      a composed field dropped from the dense args echo ->
#                  R436_ARGS_SPEC red (2/3)
#   ARGXS          the index_share field LEAKED into the dense posture
#                  -> R436_ARGS_SPEC red (the qwen4 knob leak, 3/3 +
#                  index_share_fields=1)
#   NOTE           an ARC_LMC NOTE on the dense fp8 boot -> red
#   TRACE          a traceback in the serve log -> red
#   PARIS          the battery answers lowercase -> P1_PARIS red AND the
#                  hot-chain close fails -> W14 restored (no real
#                  generation, no keep)
#   SCORE          SALAD on the pass-2/mix-2 probes -> both score gates
#                  red
#   MIX1_A/B/D     the match-line classes: attn=0 (A), mam=0 (B -- the
#                  EXPECTED dense structural class), ret>0 with no
#                  loads (D) -> GATE red, MIX2 never runs
#   MIX1_C         local-covered class -> benign, MIX2 runs, GREEN
#   MIX1_L         the late load line (the log-race class) -> benign,
#                  GREEN
#   MIX1_U         no match line at all -> UNRESOLVED -> I_FAIL red AND
#                  GATE red
#   TOPO_DRIFT     the kv metadata absent -> the dense topology census
#                  R436_TOPOLOGY red (the drift from the r433 bank)
#   XFER_ABSENT    the first-use transfer markers never materialize ->
#                  R436_TOPOLOGY_TRANSFER red post-battery (the boot read
#                  is 0 by design in every leg -- the split census)
#   RING           a scratch/ring line MATERIALIZES -> R436_ZERORING
#                  red (the r404 section-H law violated live)
#   LOADEQ_IDX     a load event with idx!=0 -> the dense equality gate
#                  R436_A_LOADEQ red (the index-tier leak)
#   LOADEQ_ATTN0   no load event with attn>0 -> the equality gate red on
#                  the attn side AND the mix arithmetic red with it (its
#                  a > b > 0 non-vacuity term: all-zero spans are no
#                  decomposition) -> GATE_FAIL=2, the class census L-benign
#   EV_SILENT      occ at full fill, zero candidates -> I_FAIL red
#   EV_PHANTOM     a store event at 0.27 fill -> PHANTOM -> I_FAIL red
#   EV_REKEY       a cand line with got=0 -> REKEY-LATENT -> I_FAIL red
#   EV_TWOPID      two worker pools with DIFFERENT budgets -> the per-pid
#                  budget law (fill_max 0.900 REFUTED; the first cut's
#                  cross-pool minimum read 1.800 SILENT) -> GREEN
#   XT_ZERO        no external anywhere (meter + counters) -> the EXT
#                  gate red (the vacuity law)
#   XT_METRICS     the meter external all 0.0% but the /metrics
#                  counters non-zero -> GREEN via the OR side
#   KIT_FAIL       the KITPROOF INERT arm prints FAIL -> hard stop rc=1,
#                  never booted, the preflight-clean exit (no restore)
#   KIT_LEAK       an [r435 line in the INERT arm -> the ARM-law leak
#                  hard stop
#   KIT_WEAK       the ARMED arm lacks the terminal poll line -> hard
#                  stop
#   KIT_SEATS      the ARMED arm lacks the adapter match/alloc seats ->
#                  hard stop
#   KIT_NOCENSUS   the ARMED arm without a live census thread (THE
#                  LAUNCH-3 CLASS) -> hard stop, never booted
#   KIT_NOPOOLROW  the thread alive but no [r435pool] row over the
#                  stand-in backend -> hard stop, never booted
#   KIT_NOOCC      the pool row printed but no [r435occ] sample -> hard
#                  stop, never booted
#   PORT           a listener on host 8000 -> the W14 stop gate hard
#                  stop, never booted
#   IDENT          the wrong responder identity -> the identity hard stop
#   BOOTDEAD       the engine never alive -> boot FAIL + identity FAIL,
#                  rc=1, W14 restored
#   BUSY           a REAL live foreign pid (a spawned sleeper) -> rc=2
#                  (the one-runner law; EVERY leg lists BOTH caller
#                  classes -- the dead $( ) fork [ghost] + a LIVE
#                  SELF-NAMED pid -- so a case-arm regression reds
#                  every leg: the launch-2 class, unmaskable)
#   BUSY_GHOST     a DEAD candidate pid (the rig's launch-race class)
#                  -> the ghost SKIPPED, the leg proceeds to the port
#                  hard stop
#   STALE          a prior leg's file in the leg dir -> rc=2, the clean
#                  exit
#   IB_NOARMED     2 armed lines -> the census IFAIL
#   IB_NOADAPT     no adapter=2 line -> the census IFAIL + engine_pid=0
#   IB_TIMEOUT     a timeout=1 seated line -> malformed IFAIL
#   IB_PROBEFAIL   a PROBE-FAIL pool row -> the census IFAIL
#   IB_NOPOOL      no pool rows -> census IFAIL + the closure SILENT
#   IB_NOOCC       no occ samples -> census IFAIL + the closure SILENT
#   IB_NOINST      zero installed lines -> the poll spins to its bound,
#                  census IFAIL (the poll's bounded termination proven)
#   IB_NOKVTAG     the kvtag family suppressed -> R436_TAG_BOOT red
#   CHAINDEAD      the engine dies at the last /metrics read -> the leg
#                  still GREEN, the trap restores W14 (no HOT_CHAIN)
#
# THE TRAP-RESTORE OWNERSHIP LAW (the launch-2 fix, pinned both ways):
# every PRE-STOP refusal (BUSY/STALE/KIT_*) exits CLEAN -- R436_EXIT_
# CLEAN, no W14_FINAL, the rig stands as the shipper left it; every
# POST-STOP stop (PORT/IDENT/BOOTDEAD/PARIS/CHAINDEAD + the lane-red
# arms) fires the W14_FINAL restore -- the leg owns the restore only
# past its own docker stop.  THE DENSE POSTURE LAW: the stub's boot
# lines are the r433-BANKED dense forms; a qwen4-lane knob in the stub
# (index_share, a NOTE, textonly=1) is a DEFECT ARM, never the base --
# the r436 runner must refuse them.
#
# Run GREEN TWICE (the stability law): two consecutive full runs, byte-
# comparable verdict lines. Exit 0 only on a fully green battery.
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
RUNNER=$REPO/tools/ar/r436_dense_churn_load.sh
SHIPPER=$REPO/tools/ar/r436_ship_validation.sh
SS=$REPO/tools/serve_arc_b70.sh
DET=$REPO/tools/ar/r435_overlays/r435_evict_probe_det.py
AD=$REPO/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py
SB=$REPO/.scratch/r436twin
STATE=$SB/state
LEGDIR=$SB/root/build/p77_r436_dense_churn_load
PASS=0; FAIL=0
ok()  { if grep -q "$1" "$SB/out.txt" 2>/dev/null; then echo "  ok   $2"; PASS=$((PASS+1)); else echo "  FAIL $2 -- pattern: $1"; FAIL=$((FAIL+1)); fi; }
no()  { if grep -q "$1" "$SB/out.txt" 2>/dev/null; then echo "  FAIL $2 -- UNEXPECTED: $1"; FAIL=$((FAIL+1)); else echo "  ok   $2"; PASS=$((PASS+1)); fi; }
rc()  { if [ "$(cat "$SB/rc.txt" 2>/dev/null)" = "$1" ]; then echo "  ok   $2"; PASS=$((PASS+1)); else echo "  FAIL $2 (rc=$(cat "$SB/rc.txt" 2>/dev/null) want $1)"; FAIL=$((FAIL+1)); fi; }
fil() { if [ -f "$1" ]; then echo "  ok   $2"; PASS=$((PASS+1)); else echo "  FAIL $2 -- missing $1"; FAIL=$((FAIL+1)); fi; }

echo "== r436 twin: static gates"
"/usr/bin/bash" -n "$RUNNER" || { echo "TWIN_STATIC_FAIL runner bash -n"; exit 1; }
"/usr/bin/bash" -n "$SHIPPER" || { echo "TWIN_STATIC_FAIL shipper bash -n"; exit 1; }
echo "  ok   runner + shipper parse-clean (bash -n)"; PASS=$((PASS+1))
CRN=$(tr -cd '\r' < "$RUNNER" | wc -c); CRS=$(tr -cd '\r' < "$SHIPPER" | wc -c)
[ "$CRN" = "0" ] && [ "$CRS" = "0" ] && { echo "  ok   runner + shipper CR-free ($CRN/$CRS)"; PASS=$((PASS+1)); } \
  || { echo "  FAIL CR bytes runner=$CRN shipper=$CRS"; FAIL=$((FAIL+1)); }
# the shipper's pinned md5s == the committed repo bytes
for pair in "$SS 8c538bc534cf94d038a8f337dd16205c serve_script" \
            "$DET d66d4d7db4a8b3852cc96baab90d58be r435_evict_overlay" \
            "$AD 3f16604588d11a3286b13baedf225c1f patched_adapter"; do
  set -- $pair
  got=$(md5sum "$1" | cut -d' ' -f1)
  [ "$got" = "$2" ] && { echo "  ok   shipper pin $3 == repo bytes"; PASS=$((PASS+1)); } \
    || { echo "  FAIL shipper pin $3: $got != $2"; FAIL=$((FAIL+1)); }
done
# the runner == the emitted bytes (a regen drift refuses the twin)
GOTR=$(md5sum "$RUNNER" | cut -d' ' -f1)
[ "$GOTR" = "ffe8384ca5661253e0a87944620cbc6f" ] && { echo "  ok   runner md5 == the emitted bytes"; PASS=$((PASS+1)); } \
  || { echo "  FAIL runner md5 $GOTR != ffe8384ca5661253e0a87944620cbc6f (regen + re-emit)"; FAIL=$((FAIL+1)); }
# every heredoc tag digit-free + every heredoc body python-compilable
PYR=$(python - "$RUNNER" <<'TWEOF'
import re, sys
src = open(sys.argv[1], encoding="utf-8", newline="").read()
blocks = re.findall(r"<<'([A-Z_]+)'\n(.*?)\n\1\n", src, re.S)
assert len(blocks) == 7, [b[0] for b in blocks]
for tag, body in blocks:
    assert not any(c.isdigit() for c in tag), tag
    compile(body, tag, "exec")
print("PYCOMPILE_OK heredocs=%d tags=%s" % (len(blocks), ",".join(t for t, _ in blocks)))
TWEOF
) || PYR=""
echo "$PYR" | grep -q "PYCOMPILE_OK heredocs=7" \
  && { echo "  ok   $PYR"; PASS=$((PASS+1)); } \
  || { echo "  FAIL heredoc compile: $PYR"; FAIL=$((FAIL+1)); }
# THE CASE-COLLISION LAW (the launch-3 staging lesson): two leg-dir
# write targets differing ONLY by case (the phase mark's metrics_FINAL.txt
# x the close read's metrics_final.txt) collapse into ONE file on the
# NTFS staging tree -- the staged bank lost a /metrics snapshot.  Every
# literal write target + every phase expansion must be case-unique.
# Proven both ways before it entered: the launch-3 runner bytes fail it
# on exactly that pair.
CQR=$(python - "$RUNNER" <<'TWEOF'
import re, sys
src = open(sys.argv[1], encoding="utf-8", newline="").read()
names = set(re.findall(r'>>?\s*"\$D/([^"$]+)"', src))
for arg in re.findall(r"r436_phasemark (\w+)", src):
    names.add("metrics_%s.txt" % arg)
low, bad = {}, []
for n in sorted(names):
    if n.lower() in low and low[n.lower()] != n:
        bad.append((low[n.lower()], n))
    low[n.lower()] = n
assert not bad, "case-colliding leg-dir write targets: %r" % (bad,)
print("CASEUNIQ_OK targets=%d" % len(names))
TWEOF
) || CQR=""
echo "$CQR" | grep -q "CASEUNIQ_OK" \
  && { echo "  ok   $CQR (every leg-dir write target case-unique)"; PASS=$((PASS+1)); } \
  || { echo "  FAIL case-collision gate: $CQR"; FAIL=$((FAIL+1)); }

echo "== r436 twin: the sandbox stub rig ($SB)"
rm -rf "$SB"
mkdir -p "$SB/bin" "$STATE" "$SB/root/build/r436" "$SB/root/build/logs" "$SB/tmp" "$LEGDIR"
cp "$SS" "$SB/root/build/serve_arc_b70.sh"
cp "$DET" "$SB/root/build/r436/r435_evict_probe_det.py"
cp "$AD" "$SB/root/build/r436/vllm_v1_adapter.py"

# ---- the stub bash: ONLY the serve call routes to the stub serve ----
cat > "$SB/bin/bash" <<'STUB'
#!/usr/bin/bash
case "$*" in
  *serve_arc_b70.sh*) exec "${TWIN_SB:?}/bin/stub_serve.sh" "$@" ;;
  *) exec /usr/bin/bash "$@" ;;
esac
STUB

# ---- the stub docker: the run keys + the exec maplast + ps/inspect ----
cat > "$SB/bin/docker" <<'STUB'
#!/usr/bin/bash
SB=${TWIN_SB:?}; STATE=$SB/state; CNAME=arc-r436
cmd=$1; shift
maplast() {  # the LAST /root/* arg is the engine log -> the stub state
  local last="" a rest=()
  for a in "$@"; do case "$a" in /root/*) last=$a ;; esac; done
  if [ -n "$last" ]; then
    for a in "$@"; do [ "$a" = "$last" ] || rest+=("$a"); done
    set -- "${rest[@]}" "${last/#\/root\//$STATE/}"
  fi
  "$@"
}
case "$cmd" in
  image) exit 0 ;;
  inspect)
    if [ "${1:-}" = "$CNAME" ]; then
      [ -f "$STATE/engine_alive" ] || exit 1
    fi
    exit 0 ;;
  ps)
    [ -f "$STATE/w14_still_running" ] && echo "radiance-test"
    [ -f "$STATE/parked_head" ] && echo "arc-r435"
    exit 0 ;;
  stop) exit 0 ;;
  rm) rm -f "$STATE/engine_alive"; exit 0 ;;
  cp)
    src=$1; dst=$2
    src=${src#"$CNAME:"}
    [ "$src" = "/root/serve_full.log" ] && src=$STATE/serve_full.log
    cp "$src" "$dst"
    exit $? ;;
  exec)
    while [ $# -gt 0 ]; do
      [ "$1" = "$CNAME" ] && { shift; break; }
      shift
    done
    case "${1:-}" in
      pgrep) [ -f "$STATE/engine_alive" ] || exit 1; exit 0 ;;
      grep|tail) maplast "$@"; exit $? ;;
      *) exit 0 ;;
    esac ;;
  run)
    case "$*" in
      *r436_kitproof.py*)
        case "$*" in
          *"-e VLLM_ARC_R435_EVICT=1"*)
            if [ -f "$STATE/kitproof_fail" ]; then
              echo "KITPROOF FAIL twin-injected ImportError"; exit 1
            fi
            if [ -f "$STATE/kitproof_armed_weak" ]; then
              { echo "KITPROOF src_overrides_installed"
                echo "KITPROOF det_import ok arm_r435=True arm_r429=True rebind=1"
                echo "KITPROOF adapter_import ok impl=True xfer_install=True"
              }; exit 0
            fi
            if [ -f "$STATE/kitproof_armed_seats" ]; then
              { echo "KITPROOF src_overrides_installed"
                echo "KITPROOF det_import ok arm_r435=True arm_r429=True rebind=1"
                echo "[r435wrap] installed seats=6 adapter=2 deferred=1 pid=100"
              }; exit 0
            fi
            # the ARMED arm's faithful output: the three census-proof lines
            # are the overlay's own census thread over the KITPROOF stand-in
            # (the pool row + the occ sample, then the python-enumerated
            # census_thread line); a DEAD thread prints none of the three
            # (kit_nocensus), a live thread that found no backend prints no
            # row (kit_nopoolrow), a sampler that never ticked prints no occ
            # (kit_noocc) -- each defect state suppresses exactly its class
            if [ -f "$STATE/kit_nocensus" ] || [ -f "$STATE/kit_nopoolrow" ]; then NOPR=1; fi
            if [ -f "$STATE/kit_nocensus" ] || [ -f "$STATE/kit_noocc" ]; then NOOC=1; fi
            {
              echo "KITPROOF src_overrides_installed"
              echo "KITPROOF det_import ok arm_r435=True arm_r429=True rebind=1"
              echo "KITPROOF r429_lmcache_seats (1, 3, 3)"
              echo "KITPROOF match_form ok ret=5760 lookup_left=0"
              echo "KITPROOF evict_forms ok got=[]"
              echo "KITPROOF rekey layer_type=LayerCacheEngineKey eq=0 in_chunk_dict=0 hash_eq=0"
              [ -n "${NOPR:-}" ] || echo "[r435pool] eng=r435proof tier=attn be=LocalCPUBackend policy=LRUCachePolicy use_hot=1 cpu_gb=4 chunk_tok=256 layerwise=0 chunk_bytes=4096 budget=1024 alloc=SimpleNamespace size=1024 hot=0 pid=100"
              [ -n "${NOOC:-}" ] || echo "[r435occ] t=100 attn/LocalCPUBackend=0 pid=100"
              echo "[r435wrap] installed seats=6 adapter=2 deferred=1 pid=100"
              echo "KITPROOF adapter_identity same_module=0 v1_is_impl=0 impl_mro=LMCacheConnectorV1Impl,object"
              echo "KITPROOF seats cand=1 fevict=1 remove=1 sm_contains=1 eng_lookup=1 eng_store=1 adapter_match=1 adapter_alloc=1"
              [ -f "$STATE/kit_nocensus" ] || echo "KITPROOF census_thread alive=1 engine_core_in_sys_modules=1 proc=MainProcess"
            }
            exit 0 ;;
          *)
            if [ -f "$STATE/kitproof_fail" ]; then
              echo "KITPROOF FAIL twin-injected ImportError"; exit 1
            fi
            if [ -f "$STATE/kitproof_inert_leak" ]; then
              cat <<'KPE'
KITPROOF src_overrides_installed
KITPROOF det_import ok arm_r435=False arm_r429=False rebind=0
INERT arm_r435=False note_is_base=1
[r435pool] boot seats=6 adapter=2 waiting=1 pid=100
KPE
              exit 0
            fi
            cat <<'KPE'
KITPROOF src_overrides_installed
KITPROOF det_import ok arm_r435=False arm_r429=False rebind=0
KITPROOF adapter_import ok impl=True xfer_install=True
INERT arm_r435=False note_is_base=1
KPE
            exit 0 ;;
        esac ;;
      *IMAGE_MANIFEST*) echo "p74t_fork_sha=fad813dae7e9aa82b0123c46dc614f4a6b6a99f3"; exit 0 ;;
      *md5sum*)
        echo "6c4dd9f4372b895a8bfa7811b3ab9619  /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py"
        echo "d66d4d7db4a8b3852cc96baab90d58be  /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py"
        echo "3f16604588d11a3286b13baedf225c1f  /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py"
        exit 0 ;;
      *) exit 0 ;;
    esac ;;
  *) exit 0 ;;
esac
exit 0
STUB

# ---- the stub curl: the endpoints + the payload-keyed completions ----
cat > "$SB/bin/curl" <<'STUB'
#!/usr/bin/bash
SB=${TWIN_SB:?}; STATE=$SB/state
IX=0; AT1=1920; AT2=5760; AT3=3840
[ -f "$STATE/loadeq_idx" ] && IX=1920
[ -f "$STATE/loadeq_attn0" ] && { AT1=0; AT2=0; AT3=0; }
url=""; data=""
while [ $# -gt 0 ]; do
  case "$1" in
    -d|--data-binary) data=$2; shift 2 ;;
    -o|-w|-m|-H) shift 2 ;;
    -s|-f|-sf|-sfv|-sfL) shift ;;
    http://*) url=$1; shift ;;
    *) shift ;;
  esac
done
meter_append() {
  [ -f "$STATE/exthr_zero" ] && return 0
  if [ -f "$STATE/exthr_metrics" ]; then EXT=0.0; else EXT=1.5; fi
  echo "Avg prompt throughput: 1234.5 tok/s, Avg generation throughput: 56.7 tok/s, Running: 1 reqs, Prefix cache hit rate: 0.0%, External prefix cache hit rate: $EXT%" >> "$STATE/serve_full.log"
}
# the FIRST-USE transfer markers (the r436 launch-1 lesson): the installed
# r418 shadow prints [r43kvfmt]/[r43xfer] when the FIRST request's KV format
# is detected -- 8 s AFTER health-200 in the live leg, NEVER at boot -- so
# they are emitted here, lazily, on the first body-bearing call; the
# boot-time census reads 0 exactly as launch 1 did, the post-battery census
# (the complete log) reads them.  xfer_absent = the defect state.
if [ -n "$data" ] && [ ! -f "$STATE/xfer_lazy_done" ]; then
  if [ ! -f "$STATE/xfer_absent" ]; then
    echo "(Worker_TP1 pid=1144) [r43kvfmt] arc interleaved attn pool -> NL_X_NB_BS_NH_TWO_HS (NB=503 BS=832 TWO=2 HS=512 strided=False form=dim2)" >> "$STATE/serve_full.log"
    echo "(Worker_TP0 pid=1038) [r43kvfmt] arc interleaved attn pool -> NL_X_NB_BS_NH_TWO_HS (NB=503 BS=832 TWO=2 HS=512 strided=False form=dim2)" >> "$STATE/serve_full.log"
    echo "(Worker_TP1 pid=1144) [r43xfer] TWO_HS interleaved branch live: NB=503 BS=832 L=17 H=512 nslots=832 dir=D2H" >> "$STATE/serve_full.log"
    echo "(Worker_TP0 pid=1038) [r43xfer] TWO_HS interleaved branch live: NB=503 BS=832 L=17 H=512 nslots=832 dir=D2H" >> "$STATE/serve_full.log"
  fi
  touch "$STATE/xfer_lazy_done"
fi
case "$url" in
  */health)
    n=0
    while [ "$n" -lt 120 ]; do
      [ -f "$STATE/healthy" ] && exit 0
      sleep 0.1
      n=$((n+1))
    done
    exit 1 ;;
  */v1/models)
    if [ -f "$STATE/identity_wrong" ]; then
      echo '{"data":[{"id":"some-other-model"}]}'
    else
      echo '{"data":[{"id":"qwen3.8-27b-fp8"}]}'
    fi
    exit 0 ;;
  */metrics)
    if [ -f "$STATE/exthr_zero" ]; then MEQ=0.0; MEH=0.0; else MEQ=5.0; MEH=1.0; fi
    echo "vllm:external_prefix_cache_queries_total{model=\"qwen3.8-27b-fp8\"} $MEQ"
    echo "vllm:external_prefix_cache_hits_total{model=\"qwen3.8-27b-fp8\"} $MEH"
    [ -f "$STATE/chain_dead" ] && rm -f "$STATE/healthy" "$STATE/engine_alive"
    exit 0 ;;
  */v1/completions)
    case "$data" in
      @*mix1_probe.json*)
        if [ -f "$STATE/mix1_l" ]; then touch "$STATE/mix1_late_pending"; fi
        if [ ! -f "$STATE/mix1_u" ]; then
          AT=1920; MA=1920; RE=1920; LO=0
          [ -f "$STATE/mix1_a" ] && { AT=0; MA=0; RE=0; }
          [ -f "$STATE/mix1_b" ] && { AT=1920; MA=0; RE=0; }
          [ -f "$STATE/mix1_c" ] && { AT=1920; MA=1920; RE=0; LO=1600; }
          [ -f "$STATE/mix1_d" ] && { AT=1920; MA=1920; RE=1920; }
          [ -f "$STATE/mix1_l" ] && { AT=1920; MA=1920; RE=1920; }
          echo "[r435match] req=mix1-0 ntok=8192 local=$LO attn=$AT mam=$MA ret=$RE t=1.5 pid=100" >> "$STATE/serve_full.log"
          echo "[r435alloc] req=mix1-0 ext=$RE t=0.5 pid=100" >> "$STATE/serve_full.log"
        fi
        if [ ! -f "$STATE/mix1_a" ] && [ ! -f "$STATE/mix1_b" ] \
           && [ ! -f "$STATE/mix1_c" ] && [ ! -f "$STATE/mix1_d" ] \
           && [ ! -f "$STATE/mix1_l" ] && [ ! -f "$STATE/mix1_u" ]; then
          echo "LMCache load event: req=mix1-0 attn=$AT1 idx=$IX extras=0 pid=100" >> "$STATE/serve_full.log"
        fi
        meter_append
        echo '{"usage": {"prompt_tokens": 8192, "completion_tokens": 300}, "choices": [{"text": "The prefix count resolved to 700 tokens in the shallow layer.", "logprobs": {"token_logprobs": [-0.2, -0.3]}}]}'
        exit 0 ;;
      @*churn_probe.json*)
        n=$(cat "$STATE/churn_n" 2>/dev/null || echo 0); n=$((n+1)); echo "$n" > "$STATE/churn_n"
        TXT="The count after the full sequence is 1400 tokens long. The answer is 1400."
        CT=400
        if [ "$n" -ge 2 ] && [ -f "$STATE/score_broken" ]; then
          TXT="answer 1400 one two three four five six seven eight nine ten eleven twelve"
          CT=512
        fi
        case "$n" in
          1) echo "Stored 1400 out of total 8192 tokens (chunk 0)" >> "$STATE/serve_full.log"
             echo "Stored 1400 out of total 8192 tokens (chunk 1)" >> "$STATE/serve_full.log" ;;
          2) echo "LMCache load event: req=churn2-0 attn=$AT2 idx=$IX extras=0 pid=100" >> "$STATE/serve_full.log" ;;
          3) echo "LMCache load event: req=mix2-0 attn=$AT3 idx=$IX extras=0 pid=100" >> "$STATE/serve_full.log" ;;
        esac
        meter_append
        printf '{"usage": {"prompt_tokens": 8192, "completion_tokens": %d}, "choices": [{"text": "%s", "logprobs": {"token_logprobs": [-0.2, -0.3]}}]}' "$CT" "$TXT"
        exit 0 ;;
      @*churn_[0-9]*.json*|@*churn2_[0-9]*.json*)
        echo '{"usage": {"prompt_tokens": 100000}}'
        exit 0 ;;
      *'capital of France'*)
        if [ -f "$STATE/paris_lower" ]; then ANS="paris."; else ANS="Paris."; fi
        printf '{"choices": [{"text": "%s", "logprobs": {"token_logprobs": [-0.2, -0.3]}}]}' "$ANS"
        exit 0 ;;
      *Fibonacci*)
        echo '{"choices": [{"text": "def fib(n): a, b = 0, 1\n    for _ in range(n): a, b = b, a + b\n    return a", "logprobs": {"token_logprobs": [-0.2, -0.3]}}]}'
        exit 0 ;;
      *gases*)
        echo '{"choices": [{"text": "hydrogen, nitrogen and oxygen are gases at room temperature.", "logprobs": {"token_logprobs": [-0.2, -0.3]}}]}'
        exit 0 ;;
      *)
        echo '{"choices": [{"text": "ok", "logprobs": {"token_logprobs": [-0.2]}}]}'
        exit 0 ;;
    esac ;;
  *) exit 1 ;;
esac
STUB

# ---- the stub serve: the boot lines (stdout) + the census block ----
cat > "$SB/bin/stub_serve.sh" <<'STUB'
#!/usr/bin/bash
SB=${TWIN_SB:?}; STATE=$SB/state
if [ -f "$STATE/boot_trace_dead" ]; then
  echo "Traceback (most recent call last):" >> "$STATE/serve_full.log"
  echo "RuntimeError: twin-injected boot death" >> "$STATE/serve_full.log"
  exit 1
fi
touch "$STATE/engine_alive"
echo "ARC_SERVE_P7 textonly=0 compile=default topk=default plecache=default idxdtype=default"
echo "ARC_SERVE_LAUNCHED image=vllm-arc:v0.30.0-b70-p74t name=arc-r436 model=/models/qwen3.8-27b-fp8 served=qwen3.8-27b-fp8 quant=fp8 qcfg= graph=1 spec=3 gmu=0.8 maxlen=262144 mnbt=8192 seqs=64 fp8=1 xgc=0 tmpl=__qwen_default__ rp=<qwen3> tp=<qwen3_coder> port=8000"
echo "ARC_SERVE_KNOBS dtype=float16 kvdtype=fp8_e4m3 attn_fa2=1"
echo "ARC_SERVE_SKIN family=qwen tmpl=__qwen_default__ rp=<none> tp=<none>"
[ -f "$STATE/note_line" ] && echo "NOTE: ARC_LMC=1 forced on ARC_KVDTYPE=fp8_e4m3 (twin-injected posture drift)"
{
  if [ -f "$STATE/args3_missing" ]; then
    echo "INFO api_utils non-default args: {'speculative_config': {'method': 'mtp', 'num_speculative_tokens': 3}}"
  elif [ -f "$STATE/args_xs" ]; then
    echo "INFO api_utils non-default args: {'speculative_config': {'method': 'mtp', 'num_speculative_tokens': 3, 'draft_sample_method': 'probabilistic', 'index_share_for_mtp_iteration': True}}"
  else
    echo "INFO api_utils non-default args: {'speculative_config': {'method': 'mtp', 'num_speculative_tokens': 3, 'draft_sample_method': 'probabilistic'}}"
  fi
  echo "INFO EngineCore speculative_config=SpeculativeConfig(method='mtp', num_speculative_tokens=3, step_tag_method=None) num_spec_tokens=3"
  echo "arc r421: generate_scheduler_kv_cache_config wrapped"
  echo "arc r421: sched_kv_config_handoff OK"
  echo "LMCache scheduler walk source=handoff fa_g_idx=3 fa_g_idxs=[3] idx_layers=17"
  if [ ! -f "$STATE/no_kvtag" ]; then
    echo "[kvwrap] installed keys=4 ops=2 sm=1 conn=4/4 deferred=0 pid=100"
    echo "[kvseedwrap] installed keys=4 pid=100"
    echo "[kvtag] role=scheduler sig=fa5e9c21 kv_dtype=fp8_e4m3"
    echo "[kvtag] role=worker sig=fa5e9c21 kv_dtype=fp8_e4m3 (TP0)"
    echo "[kvtag] role=worker sig=fa5e9c21 kv_dtype=fp8_e4m3 (TP1)"
  fi
  [ -f "$STATE/traceback" ] && echo "Traceback (most recent call last):"
  echo "[r435wrap] boot seats=6 adapter=2 waiting=1 pid=100"
  echo "[r435wrap] boot seats=6 adapter=0 waiting=1 pid=200"
  echo "[r435wrap] boot seats=6 adapter=0 waiting=1 pid=201"
  if [ ! -f "$STATE/no_armed" ]; then
    echo "[r435] eviction+lookup instrument armed pid=100"
    echo "[r435] eviction+lookup instrument armed pid=200"
    echo "[r435] eviction+lookup instrument armed pid=201"
  else
    echo "[r435] eviction+lookup instrument armed pid=100"
    echo "[r435] eviction+lookup instrument armed pid=200"
  fi
  if [ ! -f "$STATE/no_installed" ]; then
    ADP=2
    [ -f "$STATE/no_adapter" ] && ADP=0
    if [ -f "$STATE/iboot_timeout" ]; then
      echo "(EngineCore pid=100) [r435wrap] installed seats=6 adapter=$ADP deferred=1 timeout=1 pid=100"
    else
      echo "(EngineCore pid=100) [r435wrap] installed seats=6 adapter=$ADP deferred=1 pid=100"
    fi
    echo "(Worker_TP0 pid=200) [r435wrap] installed seats=6 adapter=0 deferred=1 pid=200"
    echo "(Worker_TP1 pid=201) [r435wrap] installed seats=6 adapter=0 deferred=1 pid=201"
  fi
  [ -f "$STATE/probe_fail" ] && echo "[r435pool] PROBE-FAIL eng=g0 tier=Local pid=200"
  if [ -f "$STATE/evict_twopid" ]; then
    # TWO worker pools with DIFFERENT budgets (the per-pid budget law): the
    # large pool at 0.90 of ITS budget, the small one at 0.40 -- the first
    # cut's cross-pool minimum read the large pool's fill as 1.800 (SILENT)
    echo "[r435pool] eng=g0 tier=Local be=LocalCPUBackend policy=LRUCachePolicy use_hot=1 cpu_gb=15 chunk_tok=256 layerwise=0 chunk_bytes=1024 budget=100000 alloc=27000 size=27000 hot=90000 pid=200"
    echo "[r435pool] eng=g1 tier=Local be=LocalCPUBackend policy=LRUCachePolicy use_hot=1 cpu_gb=15 chunk_tok=256 layerwise=0 chunk_bytes=1024 budget=50000 alloc=27000 size=27000 hot=20000 pid=201"
    echo "[r435occ] t=1000 Local/LocalCPUBackend=90000 pid=200"
    echo "[r435occ] t=2000 Local/LocalCPUBackend=20000 pid=201"
  else
  if [ ! -f "$STATE/no_pool" ]; then
    echo "[r435pool] eng=g0 tier=Local be=LocalCPUBackend policy=LRUCachePolicy use_hot=1 cpu_gb=15 chunk_tok=256 layerwise=0 chunk_bytes=1024 budget=100000 alloc=27000 size=27000 hot=14000 pid=200"
    echo "[r435pool] eng=g1 tier=Local be=LocalCPUBackend policy=LRUCachePolicy use_hot=1 cpu_gb=15 chunk_tok=256 layerwise=0 chunk_bytes=1024 budget=100000 alloc=27000 size=27000 hot=14000 pid=201"
  fi
  if [ ! -f "$STATE/no_occ" ]; then
    OCC=27000
    [ -f "$STATE/evict_silent" ] && OCC=100000
    echo "[r435occ] t=1000 Local/LocalCPUBackend=$OCC pid=200"
    echo "[r435occ] t=2000 Local/LocalCPUBackend=$OCC pid=201"
    echo "[r435occ] t=3000 Local/LocalCPUBackend=$OCC pid=200"
    echo "[r435occ] t=4000 Local/LocalCPUBackend=$OCC pid=201"
  fi
  fi
  [ -f "$STATE/evict_rekey" ] && echo "[r435evict] cand i=0 eng=g0 n_cache=2 want=1 got=0 front=0,1 ev= t=1 pid=200"
  [ -f "$STATE/evict_phantom" ] && echo "[r435evict] store i=0 eng=g0 h=0 lid=0 t=1 pid=200"
  if [ ! -f "$STATE/exthr_zero" ]; then
    if [ -f "$STATE/exthr_metrics" ]; then EXT=0.0; else EXT=1.5; fi
    echo "Avg prompt throughput: 1234.5 tok/s, Avg generation throughput: 56.7 tok/s, Running: 1 reqs, Prefix cache hit rate: 0.0%, External prefix cache hit rate: $EXT%"
    echo "Avg prompt throughput: 1234.5 tok/s, Avg generation throughput: 56.7 tok/s, Running: 1 reqs, Prefix cache hit rate: 0.0%, External prefix cache hit rate: $EXT%"
  fi
  if [ -f "$STATE/ring_line" ]; then
    echo "CircularBufferSpec(is_scratch_spec=True, prefix_cacheable=False, participates_in_prefix_caching=False, device=cpu)"
  fi
  if [ -f "$STATE/topo_drift" ]; then
    echo "LMCache hybrid mode: attn layers=17 mamba layers=48 (fa_gidx=3 fa_gidxs=[3] mamba_gidxs=[0, 1, 2] page_bytes=851968 tpp=832)"
    echo "LMCache hybrid mode: attn layers=17 mamba layers=48 (fa_gidx=3 fa_gidxs=[3] mamba_gidxs=[0, 1, 2] page_bytes=851968 tpp=832)"
    echo "LMCache hybrid mode: attn layers=17 mamba layers=48 (fa_gidx=3 fa_gidxs=[3] mamba_gidxs=[0, 1, 2] page_bytes=851968 tpp=832)"
    echo "Hybrid model: forcing lmcache chunk_size 1024 -> 832 (mamba tokens_per_page)"
    echo "Hybrid model: forcing lmcache chunk_size 1024 -> 832 (mamba tokens_per_page)"
    echo "Hybrid model: forcing lmcache chunk_size 1024 -> 832 (mamba tokens_per_page)"
    echo "Creating LMCacheEngine instance vllm-instance (cache_engine.py:2175:lmcache.v1.cache_engine)"
    echo "Creating LMCacheEngine instance vllm-instance-mamba (cache_engine.py:2175:lmcache.v1.cache_engine)"
  else
    echo "LMCache hybrid mode: attn layers=17 mamba layers=48 (fa_gidx=3 fa_gidxs=[3] mamba_gidxs=[0, 1, 2] page_bytes=851968 tpp=832)"
    echo "LMCache hybrid mode: attn layers=17 mamba layers=48 (fa_gidx=3 fa_gidxs=[3] mamba_gidxs=[0, 1, 2] page_bytes=851968 tpp=832)"
    echo "LMCache hybrid mode: attn layers=17 mamba layers=48 (fa_gidx=3 fa_gidxs=[3] mamba_gidxs=[0, 1, 2] page_bytes=851968 tpp=832)"
    echo "Hybrid model: forcing lmcache chunk_size 1024 -> 832 (mamba tokens_per_page)"
    echo "Hybrid model: forcing lmcache chunk_size 1024 -> 832 (mamba tokens_per_page)"
    echo "Hybrid model: forcing lmcache chunk_size 1024 -> 832 (mamba tokens_per_page)"
    echo "Hybrid register_kv_caches: 17 attn tensors (engine expects 17 layers)"
    echo "LMCache initialized for role KVConnectorRole.WORKER with version 0.5.6-NA, vllm version 0.30.0, lmcache cache_engine metadata: LMCacheMetadata(model_name='/models/target', world_size=2, local_world_size=2, worker_id=1, local_worker_id=1, kv_dtype=torch.uint8, kv_shape=(17, 2, 832, 2, 256), use_mla=False, role='vllm', served_model_name='qwen3.8-27b-fp8', chunk_size=832, kv_layer_groups_manager=None, engine_id='arc-p40', kv_connector_extra_config={'use_native': True, 'lmcache.extra_config': {'mamba_pool_ratio': 2}})"
    echo "LMCache initialized for role KVConnectorRole.WORKER with version 0.5.6-NA, vllm version 0.30.0, lmcache cache_engine metadata: LMCacheMetadata(model_name='/models/target', world_size=2, local_world_size=2, worker_id=0, local_worker_id=0, kv_dtype=torch.uint8, kv_shape=(17, 2, 832, 2, 256), use_mla=False, role='vllm', served_model_name='qwen3.8-27b-fp8', chunk_size=832, kv_layer_groups_manager=None, engine_id='arc-p40', kv_connector_extra_config={'use_native': True, 'lmcache.extra_config': {'mamba_pool_ratio': 2}})"
    echo "Creating LMCacheEngine instance vllm-instance (cache_engine.py:2175:lmcache.v1.cache_engine)"
    echo "Creating LMCacheEngine instance vllm-instance (cache_engine.py:2175:lmcache.v1.cache_engine)"
    echo "Creating LMCacheEngine instance vllm-instance-mamba (cache_engine.py:2175:lmcache.v1.cache_engine)"
    echo "Creating LMCacheEngine instance vllm-instance-mamba (cache_engine.py:2175:lmcache.v1.cache_engine)"
  fi
  echo "XPU KV cache size: 398,363 tokens, Maximum concurrency for 262,144 tokens per request: 1.52x"
} >> "$STATE/serve_full.log"
touch "$STATE/healthy"
exit 0
STUB

# ---- the small stubs ----
cat > "$SB/bin/ss" <<'STUB'
#!/usr/bin/bash
[ -f "${TWIN_SB:?}/state/port_bound" ] && echo "LISTEN 0 0 0.0.0.0:8000 0.0.0.0:*"
exit 0
STUB
# the LIVE SELF-NAMED stand-in (launch 2's refused class): a spawned bash
# whose cmdline carries the runner basename and stays readable at loop
# time -- EVERY leg now exercises BOTH of the one-runner law's skip
# classes (the dead $( ) fork [ghost] + the live self-named pid); a
# case-arm regression (the quoted-glob alternation) reds EVERY leg with
# R436_BUSY -- the blind spot that let launch 2 reach the rig is closed.
# printf, never a heredoc: the static gate's heredoc census pins 7
printf '%s\n' '#!/usr/bin/bash' '/usr/bin/sleep 600' \
  > "$SB/r436_dense_churn_load.sh.fake"
cat > "$SB/bin/pgrep" <<'STUB'
#!/usr/bin/bash
# faithful to the real `pgrep -f 'r4[0-9][0-9]_[a-z0-9_]*\.sh'` on the
# rig: BOTH of the caller's own classes are ALWAYS listed -- the dead
# $( ) fork (cmdline EMPTY at loop time: the GHOST class, launch 1) and
# a LIVE SELF-NAMED pid (cmdline readable, carries the runner basename:
# the class launch 2 refused) -- plus the busy-state candidates
out="$PPID"
/usr/bin/nohup /usr/bin/bash "${TWIN_SB:?}/r436_dense_churn_load.sh.fake" >/dev/null 2>&1 &
out="$out $!"
if [ -f "${TWIN_SB:?}/state/busy" ]; then
  # a REAL live foreign runner: a sleeper whose cmdline (sleep ...) never
  # carries the SELF name -- the honest busy-refusal shape, never a ghost
  /usr/bin/nohup /usr/bin/sleep 600 >/dev/null 2>&1 &
  out="$out $!"
fi
[ -f "$TWIN_SB/state/busy_ghost" ] && out="$out 999999"
echo "$out"
exit 0
STUB
cat > "$SB/bin/sleep" <<'STUB'
#!/usr/bin/bash
SB=${TWIN_SB:?}
if [ -f "$SB/state/mix1_late_pending" ]; then
  echo "LMCache load event: req=mix1-0 attn=1920 idx=0 extras=0 pid=100" >> "$SB/state/serve_full.log"
  rm -f "$SB/state/mix1_late_pending"
fi
exit 0
STUB
cat > "$SB/bin/dmesg" <<'STUB'
#!/usr/bin/bash
exit 0
STUB
cat > "$SB/bin/free" <<'STUB'
#!/usr/bin/bash
echo "              total        used        free"
echo "Mem:             1000         200         800"
exit 0
STUB
cat > "$SB/bin/xpu-smi" <<'STUB'
#!/usr/bin/bash
# faithful to `xpu-smi dump --device N --metrics MEMORY --number 1`: a
# header line then one data row; the runner's awk -F',' reads field 5
# (used MiB) -- the stub reports 1 MiB (GPU-free, the quiesce's green
# shape on the first poll)
echo "device,timestamp,metric,freq,used_mib"
echo "0,2026-12-19,MEMORY,1200,1"
exit 0
STUB
cat > "$SB/bin/python3" <<'STUB'
#!/usr/bin/bash
exec python "$@"
STUB
cat > "$SB/bin/stub_r262.sh" <<'STUB'
#!/usr/bin/bash
echo "W14_STALE_BATON_DIRS_REMOVED 0 (twin stub)"
echo "W14_SERVE_LAUNCHED radiance-test twin"
echo "W14_GPU_MEM_BEFORE_BOOT ok (twin stub)"
echo "W14_ENGINE_SETTLE ok (twin stub)"
echo "W14_HEALTH_OK 200 (twin stub)"
echo "W14_GEN_OK 200 (twin stub)"
exit 0
STUB
cp "$SB/bin/stub_r262.sh" "$SB/root/build/r262_w14_restore.sh"
chmod +x "$SB/bin/"* "$SB/root/build/r262_w14_restore.sh"
export TWIN_SB=$SB
for f in bash docker curl stub_serve.sh ss pgrep sleep dmesg free python3 xpu-smi stub_r262.sh; do
  "/usr/bin/bash" -n "$SB/bin/$f" || { echo "TWIN_STATIC_FAIL stub $f bash -n"; exit 1; }
done
echo "  ok   the stub rig parses clean (bash -n x12)"; PASS=$((PASS+1))

# ---- the leg runner: full execution over the stub rig ----
run_leg() {  # $1 = arm name; the rest = the state files to inject
  local a=$1; shift
  rm -rf "$STATE" "$LEGDIR"
  mkdir -p "$STATE" "$LEGDIR"
  local s
  for s in "$@"; do touch "$STATE/$s"; done
  [ -f "$STATE/stale_legdir" ] && echo "prior leg residue" > "$LEGDIR/prior.txt"
  rm -f "$SB/out.txt" "$SB/rc.txt" "$SB/out_$a.txt"
  ( PATH="$SB/bin:$PATH" R="$SB/root/build" HOME="$SB" TMPDIR="$SB/tmp" \
    TWIN_SB="$SB" /usr/bin/bash "$RUNNER" ) > "$SB/out.txt" 2>&1
  echo "$?" > "$SB/rc.txt"
  cp "$SB/out.txt" "$SB/out_$a.txt" 2>/dev/null || true
}

# ============================== POS ==============================
echo "== ARM POS (the full GREEN leg, the hot-chain close kept)"
run_leg POS
no "R436_BUSY" "POS no self-refusal (BOTH caller classes skipped every leg: the dead $( ) fork ghost + the LIVE self-named pid)"
rc 0 "POS rc=0"
ok "R436_PREFLIGHT_OK (serve=8c538bc534cf94d038a8f337dd16205c overlay=d66d4d7db4a8b3852cc96baab90d58be adapter=3f16604588d11a3286b13baedf225c1f shadow=6c4dd9f4372b895a8bfa7811b3ab9619-in-image" "POS preflight pins"
ok "R436_KITPROOF_OK (both arms green" "POS kitproof both arms"
ok "THE CENSUS THREAD alive=1 + the r435proof pool row budget=1024 + its occ sample" "POS the census-thread proof (the launch-3 class, pinned at the kitproof layer)"
ok "R436_ARC_QUIESCE gpu_free=1 polls=0 settle=60" "POS the ARC quiesce (the GPU-free poll + the settle window, the posture-change law)"
ok "R436_W14_STOPPED" "POS W14 stop gate"
no "R436_CHAIN_HEAD_REMOVED" "POS no parked head"
ok "R436_BOOT_OK (health-200" "POS boot"
no "R436_P7LINE: FAIL" "POS P7 line"
no "R436_LAUNCH: FAIL" "POS launch line"
no "R436_SKIN: FAIL" "POS skin"
no "R436_QCFG_BOOT: FAIL" "POS qcfg"
no "R436_KNOBS: FAIL" "POS knobs"
no "R436_LMC_NOTE: FAIL" "POS no LMC NOTE on the non-MX boot"
ok "R436_IDENTITY_OK (the responder on host port 8000 is arc-r436's own live EngineCore at the identity qwen3.8-27b-fp8)" "POS identity"
ok "spec_args_echo_fields=3/3 index_share_fields=0" "POS the 3-field dense composed args echo (AND the index-share knob ABSENT -- the qwen4 recipe never boots this lane)"
ok "R436_ARGS_SPEC_OK (the api_utils non-default args echo carries the dense composed CLI JSON" "POS args gate"
ok "R436_ECHO_SPEC_OK (the EngineCore echo" "POS EngineCore spec echo"
ok "R436_IBOOT_CENSUS boot=3 armed=3 installed=3 seated=3 timeout=0 pids=100,200,201 adapters=1 pools=2 pool_bad=0 occ=4 note_fail=0 probe_fail=0" "POS iboot census numbers"
ok "R436_IBOOT_FIELD ib_armed=3 ib_installed=3 ib_seated=3 ib_timeout=0 ib_pools=2 ib_occ=4 ib_note_fail=0 ib_probe_fail=0 ib_adapter=1 ib_engine_pid=100" "POS iboot field"
ok "R436_IBOOT_ROLE pid=100 prefix_role=EngineCore:100" "POS the EngineCore role"
ok "R436_IBOOT_ROLE pid=200 prefix_role=Worker_TP0:200" "POS the worker role (the prefix-race-proof form)"
ok "R436_IBOOT_ENGINE_PID 100" "POS the engine pid line"
ok "R436_IBOOT_IFAIL 0" "POS iboot ifail 0"
ok "R436_IBOOT_OK (the instrument live in 3 seated processes" "POS iboot ok"
ok "r421_boot_census walk_handoff=1 wrap=1 hook_ok=1 hook_failed=0 hybrid_prefix=0" "POS r421 boot census"
ok "R436_TOPOLOGY_OK (the dense engine topology EXACTLY as the r433 bank" "POS the dense topology census"
ok "R436_ZERORING_OK (THE ZERO-RING EXPECTATION HELD LIVE" "POS the zero-ring expectation (the r404 section-H law)"
ok "dense_topology_live hybrid=3 force832=3 kvshape=2 chunk832=2 eng_total=4 eng_attn=2 eng_mamba=2 eng_idx=0 ring_lines=0 xfer=0 kvfmt=0" "POS the dense topology numbers (the BOOT read of the first-use transfer markers is 0 -- the launch-1 lesson: first-use lines, never boot lines)"
ok "dense_transfer_post xfer=2 kvfmt=2 boot_xfer=0 boot_kvfmt=0" "POS the POST-BATTERY transfer census (the complete log carries both families from both workers)"
ok "R436_TOPOLOGY_TRANSFER_OK (the D2H transfer branch live" "POS the transfer-marker gate green post-battery (the split census)"
ok "kvtag_boot_live wrap_installed=1 wrap_full=1 wrap_deferred_or_absent=0 wrap_probe_fail=0 seedwrap_installed=1 role_sched=1 role_worker=2 sig_none=0 compose_err=0 distinct_sigs=1" "POS kvtag boot census"
ok "R436_TAG_BOOT_OK (the overlay's \[kvwrap\] installed seat" "POS kvtag boot gate"
ok "pool_c=398363 tokens" "POS the pool read"
ok "churn_target=pool\*5/4=497953 tokens" "POS the churn re-home"
ok "R436_CHURN_BEGIN (target=497953 tokens vs pool=398363" "POS churn begin"
ok "R436_A_CHURNSTORE_OK (the STORE events fired x2" "POS stores"
ok "load_events_pre_pass2=0 " "POS the vacuity control"
ok "R436_A_LOADVACUITY_OK" "POS vacuity gate"
ok "load_events_after_pass2=1 " "POS the load count"
ok "R436_A_CHURNLOAD_OK (THE LOAD FIRED x1" "POS the load gate"
ok "R436_A_LOADEQ_OK (every fired load event carries idx=0 extras=0" "POS the dense load equality (the no-indexer form -- the zero-ring expectation at the load path)"
ok "R436_A_LOADEQ_OK" "POS the equality law"
ok "churn_identity: BYTE-IDENTICAL" "POS the byte-identity record"
ok "R436_A_CHURNSCORE_OK" "POS the churn score"
ok "R436_A_MIX1LOAD_OK (MIX1's external load fired x1" "POS the MIX1 load"
ok "R436_A_MIX2LOAD_OK (MIX2's tail load fired x1" "POS the MIX2 load"
ok "mix_arithmetic: pass2_attn=5760 mix2_attn=3840 mix1_attn=1920" "POS the mask-depth arithmetic"
ok "R436_A_MIXARITH_OK (the mask-depth law held" "POS the arithmetic gate"
ok "R436_A_MIXEXTRAS_OK" "POS the extras census"
ok "R436_A_MIXSCORE_OK" "POS the mix score"
no "R436_MIX1LOAD_OPEN" "POS no open class"
no "R436_TRACEBACK: FAIL" "POS no traceback"
ok "R436_MIX1_CLASS L:" "POS the post-hoc attribution class L"
ok "R436_MIX1_SEVERITY NONE" "POS the class severity"
ok "R436_EVICT_CENSUS pools=2 occ=4 budget=200:Local/LocalCPUBackend:100000,201:Local/LocalCPUBackend:100000 cand=0 cand_got=0 store=0 load=0 force=0 real=0 fill_max=0.270 fill_first_event=none pressure=0 probe_fail=0" "POS the eviction census"
ok "R436_EVICT_FIELD evict_pools=2 evict_occ=4 evict_cand=0 evict_cand_got=0 evict_store=0 evict_load=0 evict_force=0 evict_real=0 evict_fill_max_permille=270 evict_fill_first_permille=-1 evict_pressure=0 evict_probe_fail=0" "POS the eviction field"
ok "R436_EVICT_VERDICT REFUTED: the CPU-LRU class REFUTED LIVE: 4 fill samples over 2 budget rows" "POS REFUTED at the ~27% fill"
ok "R436_EVICT_IFAIL 0" "POS the eviction ifail 0"
ok "R436_EXT_CENSUS meter_lines=6 ext_nz=6 ext_max=1.5 dropped_class=6 meq=5.0 meh=1.0" "POS the exthr census"
ok "R436_EXT_FIELD ext_meter=6 ext_nz=6 ext_max_permille=1500 ext_dropped_class=6 ext_meq=5 ext_meh=1" "POS the exthr field"
ok "R436_EXTHR_ERRATUM" "POS the erratum record"
ok "dropped-by-their-gate=6" "POS the erratum's own count"
ok "R436_EXT_PHASE FINAL queries=5.0 hits=1.0" "POS the per-phase counters"
ok "R436_EXT_GATE_OK" "POS the external gate"
ok "R436_RAM_OK (zero oom/kill lines" "POS the RAM gate"
ok "KERNEL_HEALTH\[r436\]: OK fault_lines=0" "POS the kernel health"
ok "R436_INSTRUMENT_VERDICT GREEN I_FAIL=0 armed=3 installed=3 engine_pid=100 seated=3 pools=2 occ=4 match_lines=1 evict_cand=0 evict_real=0 fill_max=270 exthr_nz=6 exthr_max=1500 mix1_class=L" "POS the instrument verdict, every field"
ok "R436_DENSE_LOAD_VERDICT GREEN GATE_FAIL=0 I_FAIL=0 loads2=1 mix1_class=L evict_cand=0 evict_real=0 fill_max=270 exthr_nz=6 exthr_max=1500 meter=6 dropped_class=6 pool_c=398363 churn_target=497953" "POS the final GREEN verdict, every field"
ok "HOT_CHAIN_CLOSE OK" "POS the hot-chain close kept"
no "W14_FINAL" "POS NO W14 restore (the chain head left serving)"
for f in boot.txt markers.txt probe.out probe.sha256 phase_marks.txt churn_cum.txt \
         churn_pass1.out churn_pass2.out mix1_pass.out mix2_pass.out \
         r436_iboot_census.txt r436_match_lines.txt r436_evict_lines.txt \
         meter_lines.txt metrics_close.txt metrics_FINAL.txt image_kit_census.txt \
         kitproof_inert.txt kitproof_armed.txt kvtag_boot_lines.txt r421_boot_lines.txt dense_topology.txt dense_transfer_post.txt \
         load_event_lines.txt load_event_all.txt kv_pool_cellC.txt ram_before.txt \
         oom_scan.txt kernel_faults.txt serve_final.log r436_kitproof.py churn/churn_probe.json \
         churn/mix1_probe.json; do
  fil "$LEGDIR/$f" "POS bank file $f"
done

# ============================== THE DEFECT ARMS ==============================
echo "== ARM PARKED (the prior chain head removed)"
run_leg PARKED parked_head
ok "R436_CHAIN_HEAD_REMOVED (arc-r435" "PARKED the head removal fired"
ok "R436_DENSE_LOAD_VERDICT GREEN GATE_FAIL=0 I_FAIL=0" "PARKED still GREEN"
rc 0 "PARKED rc=0"

echo "== ARM ARGS3MISS (a composed field dropped from the dense echo)"
run_leg ARGS3MISS args3_missing
ok "spec_args_echo_fields=2/3" "ARGS3MISS the 2/3 count"
ok "R436_ARGS_SPEC: FAIL (2/3" "ARGS3MISS the args gate red"
ok "R436_DENSE_LOAD_VERDICT RED GATE_FAIL=1 I_FAIL=0" "ARGS3MISS RED"

echo "== ARM ARGXS (the index-share field LEAKED into the dense posture)"
run_leg ARGXS args_xs
ok "spec_args_echo_fields=3/3 index_share_fields=1" "ARGXS the leak census"
ok "R436_ARGS_SPEC: FAIL (3/3 dense composed-posture fields, index_share_fields=1" "ARGXS the args gate red (the qwen4 knob leak)"
ok "R436_DENSE_LOAD_VERDICT RED GATE_FAIL=1 I_FAIL=0" "ARGXS RED"

echo "== ARM TOPO_DRIFT (the kv metadata absent: the topology drifts from the r433 bank)"
run_leg TOPO_DRIFT topo_drift
ok "R436_TOPOLOGY: FAIL (hybrid=3 force832=3 kvshape=0" "TOPO_DRIFT the topology gate red"
ok "R436_DENSE_LOAD_VERDICT RED GATE_FAIL=1 I_FAIL=0" "TOPO_DRIFT RED"

echo "== ARM RING (a scratch/ring line MATERIALIZES on the dense lane)"
run_leg RING ring_line
ok "R436_ZERORING: FAIL (ring_lines=1 eng_idx=0" "RING the zero-ring gate red (the r404 section-H law violated live)"
ok "R436_DENSE_LOAD_VERDICT RED GATE_FAIL=1 I_FAIL=0" "RING RED"

echo "== ARM XFER_ABSENT (the first-use transfer markers never materialize: the D2H branch is not live)"
run_leg XFER_ABSENT xfer_absent
rc 0 "XFER_ABSENT rc=0 (a counting gate -- the leg continues)"
ok "R436_TOPOLOGY_TRANSFER: FAIL (xfer=0 kvfmt=0" "XFER_ABSENT the post-battery transfer gate red (the boot read is 0 by design in EVERY leg)"
ok "R436_TOPOLOGY_OK (the dense engine topology EXACTLY" "XFER_ABSENT the boot-time topology gate stays GREEN (the split census: first-use lines never redden the boot gate)"
ok "R436_DENSE_LOAD_VERDICT RED GATE_FAIL=1 I_FAIL=0" "XFER_ABSENT RED (the transfer gate alone)"

echo "== ARM LOADEQ_IDX (a load event with a non-zero idx: the index-tier leak)"
run_leg LOADEQ_IDX loadeq_idx
ok "R436_A_LOADEQ: FAIL (1 fired lines with idx!=0 or extras!=0, attn_pos_lines=1" "LOADEQ_IDX the dense equality gate red (the census numbers pinned)"
ok "R436_A_MIXARITH_OK" "LOADEQ_IDX the arithmetic stays GREEN (it reads attn 5760/3840/1920 -- idx-blind)"
ok "R436_DENSE_LOAD_VERDICT RED GATE_FAIL=1 I_FAIL=0" "LOADEQ_IDX RED (the equality gate alone)"

echo "== ARM LOADEQ_ATTN0 (no load event with attn>0: the vacuous load)"
run_leg LOADEQ_ATTN0 loadeq_attn0
ok "R436_A_LOADEQ: FAIL (0 fired lines with idx!=0 or extras!=0, attn_pos_lines=0" "LOADEQ_ATTN0 the equality gate red on the attn side (idx/extras hold at zero)"
ok "R436_A_MIXARITH: FAIL (pass2=0 mix2=0 mix1=0" "LOADEQ_ATTN0 the arithmetic reds WITH it -- the a > b > 0 non-vacuity term (runner line 1125): all-zero spans are no decomposition"
ok "R436_DENSE_LOAD_VERDICT RED GATE_FAIL=2 I_FAIL=0" "LOADEQ_ATTN0 RED over both (the class census stays L-benign: the attr reads the MATCH line's attn, never the load line's)"

echo "== ARM NOTE (the LMC NOTE on a non-MX boot)"
run_leg NOTE note_line
ok "R436_LMC_NOTE: FAIL" "NOTE red"
ok "R436_DENSE_LOAD_VERDICT RED GATE_FAIL=1 I_FAIL=0" "NOTE RED"

echo "== ARM TRACE (a traceback in the serve log)"
run_leg TRACE traceback
ok "R436_TRACEBACK: FAIL (1 in the serve log" "TRACE red"
ok "R436_DENSE_LOAD_VERDICT RED GATE_FAIL=1 I_FAIL=0" "TRACE RED (the lane red, the instrument green)"

echo "== ARM PARIS (the battery answers lowercase; the hot-chain close dies)"
run_leg PARIS paris_lower
ok "P1_PARIS: FAIL" "PARIS the battery red"
ok "R436_DENSE_LOAD_VERDICT RED GATE_FAIL=1 I_FAIL=0" "PARIS RED"
ok "W14_FINAL rc=0 GEN_OK" "PARIS the trap restored W14 (no real generation, no keep)"
no "HOT_CHAIN_CLOSE OK" "PARIS no hot-chain close"

echo "== ARM SCORE (SALAD on the loaded probes)"
run_leg SCORE score_broken
ok "R436_A_CHURNSCORE: FAIL" "SCORE the churn score red"
ok "R436_A_MIXSCORE: FAIL" "SCORE the mix score red"
ok "R436_DENSE_LOAD_VERDICT RED GATE_FAIL=2 I_FAIL=0" "SCORE RED over both score gates"

echo "== ARM MIX1_A (the adapter returned before the lookup)"
run_leg MIX1_A mix1_a
ok "R436_MIX1LOAD_OPEN" "MIX1_A the open path"
ok "R436_MIX1_CLASS A:" "MIX1_A class A"
ok "R436_MIX1_SEVERITY GATE" "MIX1_A severity GATE"
no "R436_MIX1_CONTINUE" "MIX1_A MIX2 never runs"
ok "R436_DENSE_LOAD_VERDICT RED GATE_FAIL=1 I_FAIL=0" "MIX1_A RED via GATE only"

echo "== ARM MIX1_B (mam=0: the lookup client never called)"
run_leg MIX1_B mix1_b
ok "R436_MIX1_CLASS B:" "MIX1_B class B"
ok "R436_DENSE_LOAD_VERDICT RED GATE_FAIL=1 I_FAIL=0" "MIX1_B RED via GATE only"

echo "== ARM MIX1_D (ret>0 but no loads: the phantom ret)"
run_leg MIX1_D mix1_d
ok "R436_MIX1_CLASS D:" "MIX1_D class D"
ok "R436_DENSE_LOAD_VERDICT RED GATE_FAIL=1 I_FAIL=0" "MIX1_D RED via GATE only"

echo "== ARM MIX1_C (the local prefix covered the span)"
run_leg MIX1_C mix1_c
ok "R436_MIX1_CLASS C:" "MIX1_C class C"
ok "R436_MIX1_CONTINUE (class C" "MIX1_C benign -- MIX2 runs"
ok "R436_A_MIX2LOAD_OK" "MIX1_C the MIX2 load"
ok "R436_A_MIXARITH_SKIPPED" "MIX1_C the arithmetic skipped (the honest open-class shape)"
ok "R436_DENSE_LOAD_VERDICT GREEN GATE_FAIL=0 I_FAIL=0" "MIX1_C GREEN (the class census, never a red)"

echo "== ARM MIX1_L (the load-line log race)"
run_leg MIX1_L mix1_l
ok "R436_MIX1LOAD_OPEN" "MIX1_L the open path"
ok "R436_MIX1_CLASS L:" "MIX1_L class L (the late line credited)"
ok "R436_MIX1_CONTINUE (class L" "MIX1_L benign"
ok "R436_DENSE_LOAD_VERDICT GREEN GATE_FAIL=0 I_FAIL=0" "MIX1_L GREEN"

echo "== ARM MIX1_U (no match line: the attribution blind)"
run_leg MIX1_U mix1_u
ok "R436_MIX1_CLASS UNRESOLVED" "MIX1_U class UNRESOLVED"
ok "R436_MIX1_SEVERITY IFAIL" "MIX1_U severity IFAIL"
ok "R436_DENSE_LOAD_VERDICT RED GATE_FAIL=1 I_FAIL=1" "MIX1_U RED via BOTH counters (the known double count, recorded)"

echo "== ARM EV_SILENT (full fill, zero candidates)"
run_leg EV_SILENT evict_silent
ok "R436_EVICT_CENSUS pools=2 occ=4 budget=200:Local/LocalCPUBackend:100000,201:Local/LocalCPUBackend:100000 cand=0" "EV_SILENT cand=0"
ok "fill_max=1.000" "EV_SILENT the fill at 1.0"
ok "R436_EVICT_VERDICT SILENT" "EV_SILENT the closure verdict"
ok "R436_DENSE_LOAD_VERDICT RED GATE_FAIL=0 I_FAIL=1" "EV_SILENT the instrument red, the lane green"

echo "== ARM EV_PHANTOM (a store event at the 0.27 fill)"
run_leg EV_PHANTOM evict_phantom
ok "R436_EVICT_VERDICT PHANTOM" "EV_PHANTOM the closure verdict"
ok "R436_DENSE_LOAD_VERDICT RED GATE_FAIL=0 I_FAIL=1" "EV_PHANTOM the instrument red"

echo "== ARM EV_REKEY (a candidate that freed nothing)"
run_leg EV_REKEY evict_rekey
ok "R436_EVICT_VERDICT REKEY-LATENT" "EV_REKEY the closure verdict (the split_layers latent)"
ok "R436_DENSE_LOAD_VERDICT RED GATE_FAIL=0 I_FAIL=1" "EV_REKEY the instrument red"

echo "== ARM EV_TWOPID (two worker pools with DIFFERENT budgets: the per-pid budget law)"
run_leg EV_TWOPID evict_twopid
ok "R436_EVICT_CENSUS pools=2 occ=2 budget=200:Local/LocalCPUBackend:100000,201:Local/LocalCPUBackend:50000 cand=0 cand_got=0 store=0 load=0 force=0 real=0 fill_max=0.900" "EV_TWOPID the per-pid fill (0.900 -- never the cross-pool 1.800)"
ok "R436_EVICT_VERDICT REFUTED" "EV_TWOPID REFUTED (the first cut's cross-pool minimum read this very shape SILENT)"
ok "R436_EVICT_IFAIL 0" "EV_TWOPID the ifail 0"
ok "R436_DENSE_LOAD_VERDICT GREEN GATE_FAIL=0 I_FAIL=0" "EV_TWOPID GREEN (a second pool is a fact, never a red)"

echo "== ARM XT_ZERO (no external anywhere)"
run_leg XT_ZERO exthr_zero
ok "R436_EXT_CENSUS meter_lines=0 ext_nz=0 ext_max=none dropped_class=0 meq=0.0 meh=0.0" "XT_ZERO the census"
ok "R436_EXT_GATE: FAIL (zero external hits by BOTH readings" "XT_ZERO the gate red (the vacuity law)"
ok "R436_DENSE_LOAD_VERDICT RED GATE_FAIL=1 I_FAIL=0" "XT_ZERO RED via GATE"

echo "== ARM XT_METRICS (the meter all 0.0% but the counters live)"
run_leg XT_METRICS exthr_metrics
ok "R436_EXT_CENSUS meter_lines=6 ext_nz=0 ext_max=0.0 dropped_class=0 meq=5.0 meh=1.0" "XT_METRICS the census"
ok "R436_EXT_GATE_OK" "XT_METRICS GREEN via the counters OR side"
ok "R436_DENSE_LOAD_VERDICT GREEN GATE_FAIL=0 I_FAIL=0" "XT_METRICS GREEN"

echo "== ARM KIT_FAIL (the INERT proof fails -> never booted)"
run_leg KIT_FAIL kitproof_fail
ok "R436_KITPROOF_INERT_FAIL" "KIT_FAIL the refusal"
no "R436_W14_STOPPED" "KIT_FAIL never reached the W14 stop"
no "R436_BOOT_OK" "KIT_FAIL never booted"
ok "R436_EXIT_CLEAN" "KIT_FAIL the preflight-clean exit (the KITPROOF refusal never touched W14)"
no "W14_FINAL rc=0 GEN_OK" "KIT_FAIL no needless W14 restore"
rc 1 "KIT_FAIL rc=1"

echo "== ARM KIT_LEAK (an armed line without the arm env)"
run_leg KIT_LEAK kitproof_inert_leak
ok "R436_KITPROOF_INERT_LEAK" "KIT_LEAK the ARM-law leak hard stop"
no "R436_BOOT_OK" "KIT_LEAK never booted"
ok "R436_EXIT_CLEAN" "KIT_LEAK the preflight-clean exit (W14 never touched)"
no "W14_FINAL rc=0 GEN_OK" "KIT_LEAK no needless W14 restore"
rc 1 "KIT_LEAK rc=1"

echo "== ARM KIT_WEAK (the armed arm without the terminal poll line)"
run_leg KIT_WEAK kitproof_armed_weak
ok "R436_KITPROOF_ARMED_WEAK" "KIT_WEAK the hard stop"
ok "R436_EXIT_CLEAN" "KIT_WEAK the preflight-clean exit (W14 never touched)"
no "W14_FINAL rc=0 GEN_OK" "KIT_WEAK no needless W14 restore"
rc 1 "KIT_WEAK rc=1"

echo "== ARM KIT_SEATS (the armed arm without the match/alloc seats)"
run_leg KIT_SEATS kitproof_armed_seats
ok "R436_KITPROOF_ARMED_SEATS" "KIT_SEATS the hard stop"
ok "R436_EXIT_CLEAN" "KIT_SEATS the preflight-clean exit (W14 never touched)"
no "W14_FINAL rc=0 GEN_OK" "KIT_SEATS no needless W14 restore"
rc 1 "KIT_SEATS rc=1"

echo "== ARM KIT_NOCENSUS (the census thread dead -- THE LAUNCH-3 CLASS: the pool/occ families silent for a whole live leg)"
run_leg KIT_NOCENSUS kit_nocensus
ok "R436_KITPROOF_ARMED_NOCENSUS" "KIT_NOCENSUS the hard stop (the thread not alive past the wait)"
no "R436_BOOT_OK" "KIT_NOCENSUS never booted (the GPU never touched behind a silent census)"
ok "R436_EXIT_CLEAN" "KIT_NOCENSUS the preflight-clean exit (W14 never touched)"
no "W14_FINAL rc=0 GEN_OK" "KIT_NOCENSUS no needless W14 restore"
rc 1 "KIT_NOCENSUS rc=1"

echo "== ARM KIT_NOPOOLROW (the thread alive, no policy-bearing backend found)"
run_leg KIT_NOPOOLROW kit_nopoolrow
ok "R436_KITPROOF_ARMED_NOPOOLROW" "KIT_NOPOOLROW the hard stop (no [r435pool] row over the stand-in backend)"
no "R436_BOOT_OK" "KIT_NOPOOLROW never booted"
ok "R436_EXIT_CLEAN" "KIT_NOPOOLROW the preflight-clean exit (W14 never touched)"
no "W14_FINAL rc=0 GEN_OK" "KIT_NOPOOLROW no needless W14 restore"
rc 1 "KIT_NOPOOLROW rc=1"

echo "== ARM KIT_NOOCC (the pool row printed, the fill sampler never ticked)"
run_leg KIT_NOOCC kit_noocc
ok "R436_KITPROOF_ARMED_NOOCC" "KIT_NOOCC the hard stop (no [r435occ] sample)"
no "R436_BOOT_OK" "KIT_NOOCC never booted"
ok "R436_EXIT_CLEAN" "KIT_NOOCC the preflight-clean exit (W14 never touched)"
no "W14_FINAL rc=0 GEN_OK" "KIT_NOOCC no needless W14 restore"
rc 1 "KIT_NOOCC rc=1"

echo "== ARM PORT (an unknown listener on host 8000)"
run_leg PORT port_bound
ok "R436_W14_STOP: FAIL (host port 8000 still has a listener" "PORT the W14 stop gate hard stop"
no "R436_BOOT_OK" "PORT never booted"
ok "W14_FINAL rc=0 GEN_OK" "PORT W14 restored"
rc 1 "PORT rc=1"

echo "== ARM IDENT (the wrong responder identity)"
run_leg IDENT identity_wrong
ok "R436_IDENTITY: FAIL (the responder on host port 8000 is NOT this leg's own live EngineCore" "IDENT the hard stop"
ok "boot.txt + arc-r436:/root/serve_full.log" "IDENT the FAIL message points at the LIVE container log (the dangling-pointer fix)"
ok "W14_FINAL rc=0 GEN_OK" "IDENT W14 restored"
rc 1 "IDENT rc=1"

echo "== ARM BOOTDEAD (the engine never alive)"
run_leg BOOTDEAD boot_trace_dead
ok "R436_BOOT: FAIL (the leg did not reach health" "BOOTDEAD boot FAIL"
ok "R436_IDENTITY: FAIL" "BOOTDEAD identity FAIL (the engine dead)"
ok "W14_FINAL rc=0 GEN_OK" "BOOTDEAD W14 restored"
rc 1 "BOOTDEAD rc=1"
no "HOT_CHAIN_CLOSE OK" "BOOTDEAD no hot chain"

echo "== ARM BUSY (the one-runner law)"
run_leg BUSY busy
ok "R436_BUSY (another runner is live" "BUSY the refusal"
ok "\[.*600" "BUSY a REAL live foreign pid (the sleeper), never a ghost"
no "churn_load.sh.fake" "BUSY lists no SELF-named candidate (live + readable + self-named -> SKIPPED, the launch-2 class)"
ok "R436_EXIT_CLEAN" "BUSY the preflight-clean exit (W14 never touched)"
no "W14_FINAL rc=0 GEN_OK" "BUSY no needless W14 restore"
rc 2 "BUSY rc=2"

echo "== ARM BUSY_GHOST (the launch-race regression: the rig's dead-candidate pid is never a live runner)"
run_leg BUSY_GHOST busy_ghost port_bound
no "R436_BUSY" "BUSY_GHOST no self-refusal (the ghost candidate skipped)"
ok "R436_W14_STOP: FAIL (host port 8000" "BUSY_GHOST the leg proceeded to the port hard stop"
ok "W14_FINAL rc=0 GEN_OK" "BUSY_GHOST the post-stop restore fires (the ownership law: past its own stop the leg owns the restore)"
rc 1 "BUSY_GHOST rc=1 (the port refusal, never the busy refusal)"

echo "== ARM STALE (the stale leg dir law)"
run_leg STALE stale_legdir
ok "R436_STALE_LEGDIR (the leg dir" "STALE the refusal"
ok "R436_EXIT_CLEAN" "STALE the preflight-clean exit (W14 never touched)"
no "W14_FINAL rc=0 GEN_OK" "STALE no needless W14 restore"
rc 2 "STALE rc=2"

echo "== ARM IB_NOARMED (2 armed lines)"
run_leg IB_NOARMED no_armed
ok "armed=2 (<3" "IB_NOARMED the census fail"
ok "R436_IBOOT_IFAIL 1" "IB_NOARMED the ifail"
ok "R436_INSTRUMENT_VERDICT RED I_FAIL=1" "IB_NOARMED the instrument red"
ok "R436_DENSE_LOAD_VERDICT RED GATE_FAIL=0 I_FAIL=1" "IB_NOARMED the two-verdict decomposition (lane green, instrument red)"

echo "== ARM IB_NOADAPT (no adapter=2 group)"
run_leg IB_NOADAPT no_adapter
ok "adapter_group_absent" "IB_NOADAPT the census fail"
ok "ib_engine_pid=0" "IB_NOADAPT no engine pid"
ok "R436_DENSE_LOAD_VERDICT RED GATE_FAIL=0 I_FAIL=1" "IB_NOADAPT RED"

echo "== ARM IB_TIMEOUT (a seated-but-malformed timeout line)"
run_leg IB_TIMEOUT iboot_timeout
ok "seated_but_malformed pid=100" "IB_TIMEOUT the malformed fail"
ok "R436_IBOOT_CENSUS boot=3 armed=3 installed=3 seated=3 timeout=1" "IB_TIMEOUT the timeout counted"
ok "R436_DENSE_LOAD_VERDICT RED GATE_FAIL=0 I_FAIL=1" "IB_TIMEOUT RED"

echo "== ARM IB_PROBEFAIL (a PROBE-FAIL pool row)"
run_leg IB_PROBEFAIL probe_fail
ok "note_fail=0 probe_fail=1" "IB_PROBEFAIL the census fail"
ok "R436_DENSE_LOAD_VERDICT RED GATE_FAIL=0 I_FAIL=1" "IB_PROBEFAIL RED"

echo "== ARM IB_NOPOOL (no pool rows)"
run_leg IB_NOPOOL no_pool
ok "no_pool_budget" "IB_NOPOOL the census fail"
ok "R436_EVICT_VERDICT SILENT" "IB_NOPOOL the closure SILENT (the fill unknown)"
ok "R436_DENSE_LOAD_VERDICT RED GATE_FAIL=0 I_FAIL=2" "IB_NOPOOL RED via BOTH censuses"

echo "== ARM IB_NOOCC (no occ samples)"
run_leg IB_NOOCC no_occ
ok "no_occ_samples" "IB_NOOCC the census fail"
ok "R436_DENSE_LOAD_VERDICT RED GATE_FAIL=0 I_FAIL=2" "IB_NOOCC RED via BOTH censuses"

echo "== ARM IB_NOINST (zero installed lines: the poll's bounded termination)"
run_leg IB_NOINST no_installed
ok "R436_IBOOT_CENSUS boot=3 armed=3 installed=0 seated=0 timeout=0 pids= adapters=0" "IB_NOINST the census numbers after the spin"
ok "R436_INSTRUMENT_VERDICT RED" "IB_NOINST the instrument red"
rc 0 "IB_NOINST the leg still completes (the banked timeout record, never a hard stop)"

echo "== ARM IB_NOKVTAG (the kvtag family suppressed)"
run_leg IB_NOKVTAG no_kvtag
ok "R436_TAG_BOOT: FAIL" "IB_NOKVTAG the kvtag gate red"
ok "R436_DENSE_LOAD_VERDICT RED GATE_FAIL=1 I_FAIL=0" "IB_NOKVTAG RED via GATE"

echo "== ARM CHAINDEAD (the engine dies at the last metrics read)"
run_leg CHAINDEAD chain_dead
ok "R436_DENSE_LOAD_VERDICT GREEN GATE_FAIL=0 I_FAIL=0" "CHAINDEAD the leg itself GREEN"
ok "W14_FINAL rc=0 GEN_OK" "CHAINDEAD the trap restored W14"
no "HOT_CHAIN_CLOSE OK" "CHAINDEAD no hot-chain close (the dead engine honestly refused)"
rc 0 "CHAINDEAD rc=0 (the green leg, the dead chain)"

echo "== r436 twin verdict"
echo "TWIN_PASS=$PASS TWIN_FAIL=$FAIL"
if [ "$FAIL" = "0" ]; then
  echo "R436_TWIN_VERDICT GREEN PASS=$PASS (whole-runner battery green; run TWICE for the stability law)"
else
  echo "R436_TWIN_VERDICT RED PASS=$PASS FAIL=$FAIL"
  exit 1
fi
