"""r426 -- the runner's NEW shell blocks, part 2 (CELL F: the qwen4 LMC-off
native control). r426_make_runner.py derives ``@@F_POST@@`` (the cell-C
launch chain with ARC_LMC=0 and NO probe overlay), ``@@F_TOKENS@@`` (the
posture read off the banked cell-C boot oracle) and ``@@F_SKIN@@`` (the skin
line's family + template) BEFORE the splice, then replaces the r425 cells D
+ E span with CELLF_BLOCK. Every long line rides the column-0 ``+``
continuation idiom: the derive-time J() join reconstructs the emitted
shell line byte-exactly (the emitted md5 is the oracle)."""

CELLF_FNS = r'''build_cellf_payloads() {  # $1 = the cell dir  $2 = the probe json -- the salted LMC-off payloads
  # cache_salt enters the NATIVE block hash alone (vllm/v1/core/kv_cache_utils.py:
  # the first block's hash) -> a prefix-cache MISS on every salted read; with
  # ARC_LMC=0 there is no external store to hit. F1 = greedy + logprobs 2 (the
  # token ids + the top-2 margin); FS1..FS6 = sampled at fixed seeds. NO
  # payload carries kv_transfer_params: with no KV connector a request that
  # carries it is an upstream error (vllm/v1/engine/core.py).
  python3 - "$1" "$2" <<'PYEOF'
import json
import sys

d = sys.argv[1]
with open(sys.argv[2], encoding="utf-8") as fh:
    base = json.load(fh)
prompt = base["prompt"]
cap = base["max_tokens"]


def write(name, salt, seed, lp):
    p = {"prompt": prompt, "max_tokens": cap}
    if seed is None:
        p["temperature"] = 0
        p["logprobs"] = lp
    else:
        p["temperature"] = 1.0
        p["top_k"] = 20
        p["top_p"] = 0.95
        p["seed"] = seed
        p["logprobs"] = 1
    p["cache_salt"] = salt
    with open(d + "/" + name + ".json", "w", newline="\n") as fh:
        json.dump(p, fh)


write("F1", "arcF1", None, 2)
for n in range(1, 7):
    write("FS%d" % n, "arcFS%d" % n, 42640 + n, 1)
print("cellf_payloads", d, "f0=probe-verbatim f0b=probe-verbatim f1=salt+greedy fs_sampled=6 cap", cap)
PYEOF
}

cellf_reads() {  # $1 = the probe json -- the nine LMC-off native reads + the oracle
  local tag s e J v rc
  mkdir -p "$D/cellF/win"
  build_cellf_payloads "$D/cellF" "$1" > "$D/cellF/payloads.txt" 2>&1 || true
  for tag in F0 F0b F1 FS1 FS2 FS3 FS4 FS5 FS6; do
    case "$tag" in
      F0|F0b) J="$1" ;;
      *) J="$D/cellF/$tag.json" ;;
    esac
    bat_pass "$tag" "$J" "$D/cellF/$tag.out" "$D/cellF"
  done
  {
    printf 'F0\tnat\tgreedy\t%s\n' "$D/cellF/F0_resp.json"
    printf 'F0b\tnat\tgreedy\t%s\n' "$D/cellF/F0b_resp.json"
    printf 'F1\tnat\tgreedy\t%s\n' "$D/cellF/F1_resp.json"
    for tag in FS1 FS2 FS3 FS4 FS5 FS6; do printf '%s\tnat\tsampled\t%s\n' "$tag" "$D/cellF/${tag}_resp.json"; done
  } > "$D/cellF/manifest.txt"
  # the reference: cell C's greedy natives (the battery's P1 + N1..N3 -- the
  # battery's records keep their names; P1 is its post-restore cellC_ name)
  {
    printf 'P1\tnat\tgreedy\t%s\n' "$D/cellC_churn_pass1_resp.json"
    for tag in N1 N2 N3; do printf '%s\tnat\tgreedy\t%s\n' "$tag" "$D/bat/${tag}_resp.json"; done
  } > "$D/cellF/ref_manifest.txt"
  CMAJ=$(vfield "$(grep -m1 '^battery_verdict ' "$D/bat/oracle.txt" 2>/dev/null || true)" maj_n)
  oracle_read F "$D/cellF/manifest.txt" "$D/cellF/ref_manifest.txt" "${CMAJ:-NA}" > "$D/cellF/oracle.txt" 2>&1
  rc=$?
  cat "$D/cellF/oracle.txt" | tee -a "$D/markers.txt"
  v=$(grep -m1 "^f_verdict " "$D/cellF/oracle.txt" 2>/dev/null || true)
  echo "R426_F_RECORD ${v:-f_verdict MISSING (read $D/cellF/oracle.txt)}" | tee -a "$D/markers.txt"
  if [ "$rc" = "0" ]; then
    echo "R426_F_NATIVE_OK (nine LMC-off native reads on the cell-C posture
+ with ARC_LMC=0: every record parsed, the greedy natives non-degenerate, no nan logprob)"
  else
    echo "R426_F_NATIVE: FAIL (rc=$rc -- read the oracle + f_verdict lines in $D/cellF/oracle.txt)"
    GATE_FAIL=$((GATE_FAIL+1))
  fi
  F_XD=$(vfield "$v" xboot)
  F_XFD=$(vfield "$v" xbfd)
  F_WD=$(vfield "$v" warm)
  F_WFD=$(vfield "$v" wfd)
  F_SD=$(vfield "$v" salt)
  F_SFD=$(vfield "$v" sfd)
  F_CD=$(vfield "$v" cellc_det)
  F_CFD=$(vfield "$v" cellc_fd)
  F_KN=$(vfield "$v" known)
  F_MAJ=$(vfield "$v" majority)
  echo "R426_F_XBOOT class=${F_XD:-NA} fd=${F_XFD:-NA} (RECORDED, never a gate: cell C's greedy natives
+ [P1 N1 N2 N3, LMCache on] vs cell F's [F0 F0b F1, ARC_LMC=0] token-for-token -- an early fd is the
+ BOOT's, not the load's)"
  echo "R426_F_DET warm=${F_WD:-NA}/${F_WFD:-NA} salt=${F_SD:-NA}/${F_SFD:-NA} cellc=${F_CD:-NA}/${F_CFD:-NA}
+ known=${F_KN:-NA} majority=${F_MAJ:-NA} (RECORDED, never a gate: warm = F0 vs F0b [the same request twice],
+ salt = F0 vs F1 [a cold recompute], cellc = cell C's greedy natives alone)"
  CELLF_V="hook_${R421F_HOOK:-NA}_wrap_${R421F_WRAP:-NA}_walktot_${R421F_WALK_TOT:-NA}_lmc_${F_LMC:-NA}
+_stored_${F_STORED:-NA}_load_${F_LOADEV:-NA}_mx_${F_MX:-NA}_live_${F_LIVE:-NA}_xboot_${F_XD:-NA}
+_xfd_${F_XFD:-NA}_cellc_${F_CD:-NA}_cfd_${F_CFD:-NA}"
}
'''

# The r425 cells D + E span (boot_has .. R425_CELLE_END) is REPLACED by this
# block: boot_has re-emitted (cell F reads the posture through it), the two
# r425 cells (the dense qwen3.8 walk line + the gemma LMC-off cell) retired
# -- both GREEN on this image in the r425 bank.
CELLF_BLOCK = r'''boot_has() {  # boot_has <boot file> "<key=value ...>" -- each on an ARC_SERVE_ line
  local f=$1 t
  for t in $2; do
    grep -Eq "^ARC_SERVE_.* ${t//./\.}( |$)" "$f" 2>/dev/null || return 1
  done
  return 0
}

# ==================== CELL F (r426: THE QWEN4 LMC-OFF NATIVE CONTROL) ====================
# THE ORACLE'S SECOND LEG: the same qwen4 lane at the SAME posture with
# ARC_LMC=0 (the serve script's default is ARC_LMC=1 -- passed EXPLICITLY;
# NO probe overlay). The battery's natives differ from these reads by ONE
# term -- the LMCache store's presence -- so a cross-boot token comparison
# (cell C's greedy natives vs cell F's) locates the loaded path's effect:
# a first divergence in the opening tokens is the BOOT's, not the load's.
# F0 = the cold probe VERBATIM (the LMC-off greedy read); F0b = the same
# request again (the warm native: its own prefix in the native prefix
# cache); F1 + FS1..FS6 salted (a cold recompute every time). A boot death
# records FAIL and the leg CONTINUES (every cell ends with docker rm -f).
free -g > "$D/ram_before_cellF.txt" 2>/dev/null || true
echo "R426_CELLF_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG model=$MODELM
+ posture=the-cell-C-posture-with-ARC_LMC=0 (NO probe overlay)"
sleep 20
F_LIVE=0
env ARC_IMAGE=$IMG ARC_NAME=$CNAME \
@@F_POST@@
    bash $R/serve_arc_b70.sh > "$D/bootF.txt" 2>&1
if boot_has "$D/bootF.txt" "@@F_TOKENS@@"; then
  echo "R426_F_POSTURE_OK (the cell-C posture with ARC_LMC=0, read off the ARC_SERVE_ lines: @@F_TOKENS@@)"
else
  echo "R426_F_POSTURE: FAIL (read the ARC_SERVE_LAUNCHED / ARC_SERVE_KNOBS lines in $D/bootF.txt -- the
+ posture is: @@F_TOKENS@@)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if grep -q "@@F_SKIN@@" "$D/bootF.txt"; then
  echo "R426_F_SKIN_OK (@@F_SKIN@@-- the qwen4 skin law on the LMC-off control)"
else
  echo "R426_F_SKIN: FAIL (@@F_SKIN@@-- REQUIRED on every qwen4 boot -- the skin law: a gemma template
+ under a qwen4 boot is a RED)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if grep -qF "@@F_P7@@" "$D/bootF.txt"; then
  echo "R426_F_P7_OK (@@F_P7@@)"
else
  echo "R426_F_P7: FAIL (read the ARC_SERVE_P7 line in $D/bootF.txt -- expected @@F_P7@@)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if boot_wait "cellF_lmc_off"; then
  F_LIVE=1
  echo "R426_F_BOOT_OK (the qwen4 lane reached health with ARC_LMC=0 on THIS image) $(date -u +%H:%M:%SZ)"
else
  docker cp $CNAME:/root/serve_full.log "$D/serveF_final.log" >/dev/null 2>&1 || true
  tail -30 "$D/bootF.txt" > "$D/bootF_tail.txt" 2>/dev/null || true
  echo "R426_F_BOOT: FAIL (the LMC-off qwen4 lane did not reach health -- read $D/bootF.txt +
+ $D/bootF_tail.txt) $(date -u +%H:%M:%SZ)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "$F_LIVE" = "1" ] && curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED"; then
  echo "R426_F_IDENTITY_OK ($SERVED)"
else
  echo "R426_F_IDENTITY: FAIL (the served identity is not $SERVED)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- the boot census (the patterns EXTRACTED from the r425 cell-E census;
# the hook terms as in every cell; the walk must be ABSENT under ARC_LMC=0) ----
F_LMC=$(gcount 'LMCacheConnector')
F_MX=$(gcount 'Using MX KV attention backend')
R421F_HOOK=$(gcount "wheel hook core <- patches.sched_kv_config_handoff OK")
R421F_WRAP=$(gcount "arc r421: generate_scheduler_kv_cache_config wrapped")
R421F_WALK_TOT=$(gcount "LMCache scheduler walk source=")
R421F_HM=$(gcount "LMCache hybrid mode")
R421F_RAISE=$(gcount "arc r421: LMCache scheduler-role walk classified")
R421F_HKFAIL=$(gcount "wheel hook .* FAILED")
R421F_ATTRFAIL=$(gcount "arc r421: sched_kv_config_handoff could not attach")
docker exec $CNAME grep -E "arc r421: |LMCache scheduler walk source|LMCache hybrid mode|LMCache compressed
+ idx layers|ArcXpuPlatform: .*wheel hook" /root/serve_full.log > "$D/r421_lines_F.txt" 2>/dev/null || true
echo "r421_census_F hook_ok=$R421F_HOOK wrap=$R421F_WRAP walk_total=$R421F_WALK_TOT hybrid_mode=$R421F_HM
+ raise=$R421F_RAISE hook_failed=$R421F_HKFAIL attach_failed=$R421F_ATTRFAIL lmc_lines=$F_LMC mx_lines=$F_MX
+ live=$F_LIVE (ARC_LMC=0: no connector, no walk -- the hook alone)" | tee -a "$D/markers.txt"
if [ "${R421F_HOOK:-0}" -ge 1 ] && [ "${R421F_WRAP:-0}" -ge 1 ]; then
  echo "R426_F_HOOK_OK (the r421 hook INSTALLED with ARC_LMC=0: hook=$R421F_HOOK wrap=$R421F_WRAP -- the
+ unconditional attach on the qwen4 lane without the connector, never assumed)"
else
  echo "R426_F_HOOK: FAIL (the hook did not install on the LMC-off qwen4 lane: hook=${R421F_HOOK:-NA}
+ wrap=${R421F_WRAP:-NA} hook_failed=${R421F_HKFAIL:-NA} attach_failed=${R421F_ATTRFAIL:-NA} live=$F_LIVE)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "$F_LIVE" = "1" ] && [ "${R421F_WALK_TOT:-1}" = "0" ] && [ "${R421F_RAISE:-1}" = "0" ] \
   && [ "${R421F_HKFAIL:-1}" = "0" ] && [ "${R421F_ATTRFAIL:-1}" = "0" ]; then
  echo "R426_F_QUIET_OK (ARC_LMC=0: NO scheduler walk line, no fail-loud raise, no wheel-hook FAILED line,
+ no hook attach failure -- the r425 cell-E absences on the qwen4 lane)"
else
  echo "R426_F_QUIET: FAIL (walk_total=${R421F_WALK_TOT:-NA} raise=${R421F_RAISE:-NA} hook_failed=${R421F_HKFAIL:-NA}
+ attach_failed=${R421F_ATTRFAIL:-NA} live=$F_LIVE -- a walk line under ARC_LMC=0 or a pre-fix class fired,
+ or the cell never reached health [an absence over a dead engine is vacuous]: read $D/r421_lines_F.txt)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- the nine LMC-off native reads (the cold probe VERBATIM first) ----
FP="$D/cellC_churn/churn_probe.json"
[ -f "$FP" ] || FP="$D/cellC_churn/churn/churn_probe.json"
if [ "$F_LIVE" != "1" ]; then
  echo "R426_F_NATIVE: FAIL (the cell never reached health -- no LMC-off native read; the absences above
+ are VACUOUS over a dead engine)"
  GATE_FAIL=$((GATE_FAIL+1))
elif [ ! -f "$FP" ]; then
  echo "R426_F_NATIVE: FAIL (the probe json is MISSING ($FP) -- no LMC-off native read)"
  GATE_FAIL=$((GATE_FAIL+1))
else
  cellf_reads "$FP"
fi
# ---- the LMC-off absence AFTER the reads (non-vacuous: the engine had its
# chance to store and to load) ----
F_STORED=$(gcount 'Stored .* out of total .* tokens')
F_LOADEV=$(gcount 'LMCache load event')
echo "cellF_lmcoff: connector_lines=$F_LMC stored_lines=$F_STORED load_events=$F_LOADEV mx_lines=$F_MX
+ after_reads=1 (every term must be ZERO under ARC_LMC=0)" | tee -a "$D/markers.txt"
if [ "$F_LIVE" = "1" ] && [ "${F_LMC:-1}" = "0" ] && [ "${F_STORED:-1}" = "0" ] && [ "${F_LOADEV:-1}" = "0" ]
+ && [ "${F_MX:-1}" = "0" ]; then
  echo "R426_F_LMCOFF_OK (the qwen4 LMC-OFF posture on THIS image: connector=$F_LMC stored=$F_STORED
+ load_events=$F_LOADEV mx=$F_MX after nine probe-class reads -- no external path exists)"
else
  echo "R426_F_LMCOFF: FAIL (connector=$F_LMC stored=${F_STORED:-NA} load_events=${F_LOADEV:-NA} mx=${F_MX:-NA}
+ live=$F_LIVE -- ARC_LMC=0 must mean NO connector and NO store/load line; read $D/serveF_final.log)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
docker cp $CNAME:/root/serve_full.log "$D/serveF_final.log" >/dev/null 2>&1 || true
F_TB=$(grep -c "Traceback (most recent call last)" "$D/serveF_final.log" 2>/dev/null || true)
F_TB=$(echo "${F_TB:-0}" | head -1)
if [ ! -s "$D/serveF_final.log" ]; then
  echo "R426_F_TRACEBACK: FAIL (the LMC-off serve log is MISSING or EMPTY -- an unreadable log is never quiet)"
  GATE_FAIL=$((GATE_FAIL+1))
elif [ "$F_TB" = "0" ]; then
  echo "R426_F_TRACEBACK_QUIET (no python traceback in the LMC-off serve log)"
else
  echo "R426_F_TRACEBACK: FAIL ($F_TB traceback lines in the LMC-off serve log)"; GATE_FAIL=$((GATE_FAIL+1))
fi
docker rm -f $CNAME >/dev/null 2>&1
free -g > "$D/ram_after_cellF.txt" 2>/dev/null || true
echo "R426_CELLF_END $(date -u +%Y-%m-%dT%H:%M:%SZ) ${CELLF_V:-NA}"
'''
