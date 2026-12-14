"""r427 -- the runner's NEW shell blocks (the degenerate-rate battery v2 +
the mx census). r427_make_runner.py fills every ``@@…@@`` token and splices
each block at its seat over the tracked r426 runner. Every long line rides
the column-0 ``+`` continuation idiom: the derive-time J() join
reconstructs the emitted shell line byte-exactly (the emitted md5 is the
oracle)."""

BAT_FNS = r'''build_battery_payloads() {  # $1 = the battery dir  $2 = the probe json -- the 40 battery payloads
  # THE DEGENERATE-RATE RESOLUTION BATTERY (r427): the r426 populations
  # (4 loaded + 3 native greedy, 6+6 sampled) were too small to separate a
  # real loaded-side degenerate monopoly from noise -- the r426 verdict's
  # own honest cross-read (2-of-11 vs 0-of-10). v2 grows the Fisher
  # population to 17+17 (10+10 greedy + 6+6 sampled) and adds the
  # ISOLATION arm: R*L = the SAME probe KV loaded four more times (fresh
  # salts, no tags -> the LMCache key is the token ids -> an external HIT
  # every time; the loaded CONTENT identical every repeat) vs R*N = the
  # same prompt native four more times (fresh salts + distinct tags -> a
  # full recompute every repeat). A deterministic loaded-content class
  # reproduces 4/4 loaded and 0/4 native (ISOLATION-CONVICTED); a
  # per-request coin fires natively at its own rate and the Fisher arm
  # arbitrates. Greedy = temperature 0 with logprobs 2; sampled =
  # temperature 1.0, top_k 20, top_p 0.95, fixed seeds, logprobs 1.
  python3 - "$1" "$2" <<'PYEOF'
import json
import sys

d = sys.argv[1]
with open(sys.argv[2], encoding="utf-8") as fh:
    base = json.load(fh)
prompt = base["prompt"]
cap = base["max_tokens"]


def write(name, salt, tag, seed):
    p = {"prompt": prompt, "max_tokens": cap}
    if seed is None:
        p["temperature"] = 0
        p["logprobs"] = 2
    else:
        p["temperature"] = 1.0
        p["top_k"] = 20
        p["top_p"] = 0.95
        p["seed"] = seed
        p["logprobs"] = 1
    if salt:
        p["cache_salt"] = salt
    if tag:
        p["kv_transfer_params"] = {"lmcache.tag.arc": tag}
    with open(d + "/" + name + ".json", "w", newline="\n") as fh:
        json.dump(p, fh)
    print("payload", name, "salt=" + str(salt), "tag=" + str(tag), "seed=" + str(seed))


for n in range(1, 11):
    write("L%d" % n, "arcL%d" % n, None, None)
for n in range(1, 11):
    write("N%d" % n, "arcN%d" % n, "n%d" % n, None)
for n in range(1, 7):
    write("LS%d" % n, "arcLS%d" % n, None, 42700 + n)
for n in range(1, 7):
    write("NS%d" % n, "arcNS%d" % n, "ns%d" % n, 42720 + n)
for n in range(1, 5):
    write("R%dL" % n, "arcR%dL" % n, None, None)
for n in range(1, 5):
    write("R%dN" % n, "arcR%dN" % n, "r%dn" % n, None)
print("battery_payloads", d, "l_greedy=10 n_greedy=10 l_sampled=6 n_sampled=6 iso_l=4 iso_n=4 cap", cap)
PYEOF
}

bat_pass() {  # bat_pass <tag> <json> <out> <marks dir> -- ONE pass inside its OWN window (+ the chaser)
  # The chaser inside the window flushes the pass's lagged tail spans there.
  local s e
  s=$(logmark)
  churn_probe_pass "$1" "$3" "$2"
  sleep 5
  curl -s -m 120 http://127.0.0.1:8000/v1/completions \
    -H 'Content-Type: application/json' --data-binary @"$D/bat_chaser.json" \
    -o /dev/null 2>/dev/null || true
  sleep 3
  e=$(logmark)
  echo "$1 $s $e" >> "$4/marks.txt"
  echo "bat_mark $1 s=$s e=$e"
}

bat_census() {  # every battery window + the P1/P2 windows, sliced from the captured log -> census.txt
  local tag s e
  docker cp $CNAME:/root/serve_full.log "$D/serveC_afterbat.log" >/dev/null 2>&1 || true
  mkdir -p "$D/bat/win"
  : > "$D/bat/census.txt"
  sed -n "$((MTP_S1 + 1)),${MTP_E1}p" "$D/serveC_afterbat.log" > "$D/bat/win/P1.log" 2>/dev/null || true
  sed -n "$((MTP_S2 + 1)),${MTP_E2}p" "$D/serveC_afterbat.log" > "$D/bat/win/P2.log" 2>/dev/null || true
  chunk_read "P1=free:$D/bat/win/P1.log" >> "$D/bat/census.txt" 2>&1 || true
  chunk_read "P2=free:$D/bat/win/P2.log" >> "$D/bat/census.txt" 2>&1 || true
  while read -r tag s e; do
    [ -n "${tag:-}" ] || continue
    sed -n "$((s + 1)),${e}p" "$D/serveC_afterbat.log" > "$D/bat/win/$tag.log" 2>/dev/null || true
    chunk_read "$tag=free:$D/bat/win/$tag.log" >> "$D/bat/census.txt" 2>&1 || true
  done < "$D/bat/marks.txt"
  cat "$D/bat/census.txt" | tee -a "$D/markers.txt"
}

vfield() {  # vfield "<verdict line>" <key> -- ONE key=value term ("" when absent)
  printf '%s\n' "$1" | sed -n "s/.* $2=\([^ ]*\)\( \|$\).*/\1/p" | head -1
}

oracle_read() {  # oracle_read X|C <args...> -- THE ORACLE READER v2 (heredoc; exit 0 = its own OK)
  python3 - "$@" <<'PYEOF'
@@ORACLE_PY@@
PYEOF
}

battery_cell() {  # THE DEGENERATE-RATE RESOLUTION BATTERY on the live cell-C engine: 40 passes
  # The answer term is the MAJORITY over coherent completions on each side,
  # never a single native read. The degenerate-rate contract (first match):
  # UNREADABLE / SIGNATURE-BROKEN / ISOLATION-CONVICTED (the R*L repeats
  # degenerate 4/4 loaded and the R*N repeats 0/4 native -- the deterministic
  # loaded-content class isolated) / BROKEN-DEGENERATE-RATE (the loaded-side
  # degenerate enrichment real at the one-sided hypergeometric p < 0.05 over
  # the 17+17 Fisher population) / ORACLE-UNSTABLE / HELD-KNOWN /
  # BROKEN-INFERIOR / HELD-NONINF -- only HELD-* is green. The token-level
  # determinism classes + the cross-boot repro terms are RECORDED, never gates.
  local tag v rc pn pl sb nd nfd ld lfd xd xfd il in idg fp l4r ls2r
  mkdir -p "$D/bat/win"
  build_battery_payloads "$D/bat" "$D/churn/churn_probe.json" > "$D/bat/payloads.txt" 2>&1 || true
  grep -q "^battery_payloads " "$D/bat/payloads.txt" 2>/dev/null \
    || echo "R427_BAT_PAYLOADS: WARN (the payload builder did not finish -- read $D/bat/payloads.txt)"
  for tag in L1 L2 L3 L4 L5 L6 L7 L8 L9 L10 N1 N2 N3 N4 N5 N6 N7 N8 N9 N10 \
             LS1 LS2 LS3 LS4 LS5 LS6 NS1 NS2 NS3 NS4 NS5 NS6 \
             R1L R2L R3L R4L R1N R2N R3N R4N; do
    bat_pass "$tag" "$D/bat/$tag.json" "$D/bat/$tag.out" "$D/bat"
  done
  # the manifest: tag <TAB> nat|ld <TAB> greedy|sampled|iso <TAB> the record
  {
    printf 'P1\tnat\tgreedy\t%s\n' "$D/churn_pass1_resp.json"
    printf 'P2\tld\tgreedy\t%s\n' "$D/churn_pass2_resp.json"
    for tag in L1 L2 L3 L4 L5 L6 L7 L8 L9 L10; do printf '%s\tld\tgreedy\t%s\n' "$tag" "$D/bat/${tag}_resp.json"; done
    for tag in N1 N2 N3 N4 N5 N6 N7 N8 N9 N10; do printf '%s\tnat\tgreedy\t%s\n' "$tag" "$D/bat/${tag}_resp.json"; done
    for tag in LS1 LS2 LS3 LS4 LS5 LS6; do printf '%s\tld\tsampled\t%s\n' "$tag" "$D/bat/${tag}_resp.json"; done
    for tag in NS1 NS2 NS3 NS4 NS5 NS6; do printf '%s\tnat\tsampled\t%s\n' "$tag" "$D/bat/${tag}_resp.json"; done
    for tag in R1L R2L R3L R4L; do printf '%s\tld\tiso\t%s\n' "$tag" "$D/bat/${tag}_resp.json"; done
    for tag in R1N R2N R3N R4N; do printf '%s\tnat\tiso\t%s\n' "$tag" "$D/bat/${tag}_resp.json"; done
  } > "$D/bat/manifest.txt"
  bat_census
  oracle_read C "$D/bat/census.txt" "$D/bat/manifest.txt" > "$D/bat/oracle.txt" 2>&1
  rc=$?
  cat "$D/bat/oracle.txt" | tee -a "$D/markers.txt"
  grep "^oracle " "$D/bat/oracle.txt" > "$D/bat/records.txt" 2>/dev/null || true
  v=$(grep -m1 "^battery_verdict " "$D/bat/oracle.txt" 2>/dev/null || true)
  BATV_CLS=$(printf '%s\n' "$v" | sed -n 's/^battery_verdict contract=\([^ ]*\) .*/\1/p' | head -1)
  BATV_CLS=${BATV_CLS:-UNREAD}
  RBV="rc=$rc ${v:-battery_verdict MISSING}"
  echo "R427_BAT_RECORD ${v:-battery_verdict MISSING (read $D/bat/oracle.txt)}" | tee -a "$D/markers.txt"
  pn=$(vfield "$v" parsed_n)
  pl=$(vfield "$v" parsed_l)
  sb=$(vfield "$v" sigbad)
  il=$(vfield "$v" iso_l)
  in=$(vfield "$v" iso_n)
  idg=$(vfield "$v" iso_l_deg)
  ing=$(vfield "$v" iso_n_deg)
  fp=$(vfield "$v" fisher_p)
  l4r=$(vfield "$v" r426_l4)
  ls2r=$(vfield "$v" r426_ls2)
  nd=$(vfield "$v" nat_det)
  nfd=$(vfield "$v" nat_fd)
  ld=$(vfield "$v" ld_det)
  lfd=$(vfield "$v" ld_fd)
  xd=$(vfield "$v" x_det)
  xfd=$(vfield "$v" x_fd)
  if [ "${pn:-0}" = "@@EXP_N@@" ] && [ "${pl:-0}" = "@@EXP_L@@" ]; then
    echo "R427_BAT_NONVACUOUS parsed_n=$pn parsed_l=$pl (every expected record read: 17+17 Fisher + 4+4 iso)"
  else
    echo "R427_BAT_NONVACUOUS: FAIL (parsed_n=${pn:-NA} of @@EXP_N@@ parsed_l=${pl:-NA} of @@EXP_L@@ -- read
+ $D/bat/oracle.txt)"
    GATE_FAIL=$((GATE_FAIL+1))
  fi
  if [ "${sb:-MISSING}" = "0" ]; then
    echo "R427_BAT_SIGNATURE OK (every pass ran in its own mode: natives loads=0 fm3=0, loaded loads>=1
+ fm3>=1 loadbad=0 -- the iso rows included: R*L are true loaded passes, R*N true natives)"
  else
    echo "R427_BAT_SIGNATURE: FAIL (sigbad=${sb:-NA} -- a pass did not run in its mode; read the battery_sig
+ lines in $D/bat/oracle.txt)"
    GATE_FAIL=$((GATE_FAIL+1))
  fi
  echo "R427_BAT_ISO loaded=${idg:-NA}/${il:-NA} degenerate native=${ing:-NA}/${in:-NA} degenerate
+ r426_l4=${l4r:-NA} r426_ls2=${ls2r:-NA} (RECORDED, never a gate alone: the isolation arm's own census
+ [degenerate of the population per side] + the cross-boot repro of the two r426 degenerate texts)"
  echo "R427_BAT_RATE deg_n=$(vfield "$v" deg_n) deg_l=$(vfield "$v" deg_l) fisher_p=${fp:-NA} (RECORDED:
+ the one-sided rate term over the 17+17 Fisher population; the contract reads it only inside the ladder)"
  echo "R427_BAT_NATIVE_DET class=${nd:-NA} fd=${nfd:-NA} (RECORDED, never a gate: the greedy+iso natives
+ P1 N1..N10 R1N..R4N token-for-token)"
  echo "R427_BAT_LOADED_DET class=${ld:-NA} fd=${lfd:-NA} cross=${xd:-NA} xfd=${xfd:-NA} (RECORDED, never a gate)"
  case "$BATV_CLS" in
    HELD-*)
      echo "R427_BAT_CONTRACT_OK ($BATV_CLS -- THE DEGENERATE-RATE CONTRACT HELD: no isolation conviction,
+ no real loaded-side rate enrichment, the loaded side not inferior; the answer term a majority)"
      ;;
    *)
      echo "R427_BAT_CONTRACT: FAIL ($BATV_CLS -- ISOLATION-CONVICTED = the L4 class reproduced 4/4 loaded
+ and 0/4 native [a deterministic loaded-content defect]; BROKEN-DEGENERATE-RATE = the loaded-side enrichment
+ real at p < 0.05; read the battery_fisher / battery_iso / r426_repro lines in $D/bat/oracle.txt)"
      GATE_FAIL=$((GATE_FAIL+1))
      ;;
  esac
}
'''

MX_FNS = r'''mx_census_all() {  # THE MX CENSUS: the idx/mamba round-trip gates over the banked windows
  # Runs AFTER battery_cell (the windows + the captured logs exist on the
  # host; the live container is never consulted). The registry lines are
  # already in the banked window logs; a FAIL here is a census/registry
  # read, never an engine state -- the engine's own defect classes are the
  # gates' text.
  python3 - "$D/bat/win" "$D/serveC_afterbat.log" <<'PYEOF'
@@MX_PY@@
PYEOF
}
'''

MX_PY = r'''import os
import sys

windir, servelog = sys.argv[1], sys.argv[2]
LOADED = {"P2"} | {"L%d" % n for n in range(1, 11)} | {"LS%d" % n for n in range(1, 7)} \
         | {"R%dL" % n for n in range(1, 5)}
NATIVE = {"P1"} | {"N%d" % n for n in range(1, 11)} | {"NS%d" % n for n in range(1, 7)} \
         | {"R%dN" % n for n in range(1, 5)}


def kv(ln):
    d = {}
    for w in ln.split():
        if "=" in w:
            k, v = w.split("=", 1)
            d[k] = v
    return d


def census(path):
    # the bare-CR law: the bytes split on \n as wc -l does; a missing
    # window is the count 0 it represents, named in its own line
    st = {"stores": 0, "loads": 0, "hit": 0, "miss": 0, "pos": 0, "posk": 0, "posm": 0,
          "posunk": 0, "zhit": 0, "p1n": 0, "zero_store": 0, "armed": 0, "a_idx": 0,
          "a_mam": 0, "rtfail": 0, "idx_stores": 0, "idx_loads": 0, "idx_hit": 0,
          "idx_zhit": 0, "mam_stores": 0, "mam_loads": 0, "mam_hit": 0,
          "mam_zhit": 0, "wrap": 0, "wfail": 0, "deferred": 0, "notinst": 0}
    try:
        data = open(path, "rb").read()
    except OSError:
        return st, "missing"
    for raw in data.split(b"\n"):
        ln = raw.decode("utf-8", "replace").strip()
        if ln.startswith("[mxwrap] "):
            # the boot lines: installed (the full 4-method seat set) counts a
            # wrap; SEAT-MISSING / PROBE-FAIL are failures; deferred and
            # NOT-INSTALLED are a process with no adapter to instrument (a
            # worker that never installs shows up as wrap < 2, never here)
            rest = ln[len("[mxwrap] "):]
            if rest.startswith("installed methods="):
                m = rest.split("methods=")[1].split()[0]
                st["wrap" if m == "4" else "wfail"] += 1
            elif rest.startswith("SEAT-MISSING") or rest.startswith("PROBE-FAIL"):
                st["wfail"] += 1
            elif rest.startswith("deferred"):
                st["deferred"] += 1
            elif rest.startswith("NOT-INSTALLED"):
                st["notinst"] += 1
        elif ln.startswith("[r427mx] store"):
            d = kv(ln)
            tier = d.get("tier")
            st["stores"] += 1
            ar = int(d.get("p1", "0"))
            st["armed"] += ar
            st["zero_store"] += int(d.get("zero", "0"))
            if tier in ("idx", "mam"):
                st[tier + "_stores"] += 1
                st["a_" + tier] += ar
        elif ln.startswith("[r427mx] load"):
            d = kv(ln)
            tier = d.get("tier")
            st["loads"] += 1
            hit = int(d.get("hit", "0"))
            zh = int(d.get("zhit", "0"))
            st["hit"] += hit
            st["miss"] += int(d.get("miss", "0"))
            st["pos"] += int(d.get("pos", "0"))
            st["zhit"] += zh
            st["p1n"] += int(d.get("p1n", "0"))
            # the position term reads NON-ZERO hits only (a zero hit carries
            # no position): posk = stored under THIS chunk start, posm = a
            # known start never stored for these bytes, posunk = the
            # connector passed no start (never a position miss)
            if hit and not zh:
                if d.get("start", "-1") == "-1":
                    st["posunk"] += 1
                elif int(d.get("pos", "0")):
                    st["posk"] += 1
                else:
                    st["posm"] += 1
            if tier in ("idx", "mam"):
                st[tier + "_loads"] += 1
                st[tier + "_hit"] += hit
                st[tier + "_zhit"] += zh
        elif "[r427mx] RT-FAIL" in ln:
            st["rtfail"] += 1
    return st, "ok"


tot = dict(lw=0, lwin0=0, lloads=0, lhit=0, lmiss=0, lposk=0, lposm=0, lposunk=0,
           lp1n=0, nloads=0, idx_hit=0, idx_zhit=0, mam_hit=0, mam_zhit=0, aidx=0,
           amam=0, p2l=0, p2p=0, missing=0)
p1w = {}
for tag in sorted(LOADED | NATIVE, key=lambda t: (t not in LOADED, t)):
    st, state = census(os.path.join(windir, tag + ".log"))
    if state == "missing":
        tot["missing"] += 1
    if tag in LOADED:
        tot["lw"] += 1
        tot["lwin0"] += int(st["loads"] == 0)
        tot["lloads"] += st["loads"]
        tot["lhit"] += st["hit"]
        tot["lmiss"] += st["miss"]
        tot["lposk"] += st["posk"]
        tot["lposm"] += st["posm"]
        tot["lposunk"] += st["posunk"]
        tot["lp1n"] += st["p1n"]
    else:
        tot["nloads"] += st["loads"]
    if tag == "P2":
        tot["p2l"] = st["loads"]
        tot["p2p"] = st["p1n"]
    if tag == "P1":
        p1w = st
    tot["aidx"] += st["a_idx"]
    tot["amam"] += st["a_mam"]
    tot["idx_hit"] += st["idx_hit"]
    tot["idx_zhit"] += st["idx_zhit"]
    tot["mam_hit"] += st["mam_hit"]
    tot["mam_zhit"] += st["mam_zhit"]
    print("mx_census {} {} stores={} loads={} hit={} miss={} pos={} posk={} posm={} posunk={} "
          "zhit={} p1n={} idx_stores={} idx_loads={} mam_stores={} mam_loads={} zero_store={} "
          "armed={} rtfail={}".format(
              tag, state, st["stores"], st["loads"], st["hit"], st["miss"], st["pos"],
              st["posk"], st["posm"], st["posunk"], st["zhit"], st["p1n"], st["idx_stores"],
              st["idx_loads"], st["mam_stores"], st["mam_loads"], st["zero_store"],
              st["armed"], st["rtfail"]))
boot = census(servelog)[0]
print("mx_boot wrap_installed={} wfail={} deferred={} notinst={} wholelog_stores={} wholelog_loads={} "
      "rtfail={} (the [mxwrap] seat lines per process + the whole-log registry totals)".format(
          boot["wrap"], boot["wfail"], boot["deferred"], boot["notinst"], boot["stores"],
          boot["loads"], boot["rtfail"]))
print("mx_gate lw={} lwin0={} lloads={} lhit={} lmiss={} lposk={} lposm={} lposunk={} lp1n={} "
      "nloads={} idx_hit={} idx_zhit={} mam_hit={} mam_zhit={} a_idx={} a_mam={} "
      "p1_stores={} p1_armed={} p1_idx={} p1_mam={} p2_loads={} p2_p1n={} wrap={} wfail={} "
      "rtfail={} missing={}".format(
          tot["lw"], tot["lwin0"], tot["lloads"], tot["lhit"], tot["lmiss"], tot["lposk"],
          tot["lposm"], tot["lposunk"], tot["lp1n"], tot["nloads"], tot["idx_hit"],
          tot["idx_zhit"], tot["mam_hit"], tot["mam_zhit"], tot["aidx"], tot["amam"],
          p1w.get("stores", 0), p1w.get("armed", 0), p1w.get("idx_stores", 0),
          p1w.get("mam_stores", 0), tot["p2l"], tot["p2p"], boot["wrap"], boot["wfail"],
          boot["rtfail"], tot["missing"]))
'''

MX_MAIN = r'''
# ==================== THE MX CENSUS (r427: the idx/mamba round-trip gates) ====================
# The r424 registry closed the external store's two ends at the armed
# TWO_HS attention tier only; THIS leg closes the other two tiers the
# r424 scope law named (the r409b consumer-side set) at their connector
# seams: idx = QSAIdxPageConnector.from_gpu/to_gpu (every transfer; the
# batched forms delegate per object), mam = MambaPageConnector.batched_
# from_gpu/batched_to_gpu (the frozen CPU boundary seeds / the parked
# holder bytes -- the one route each tier's objects ever take). THE
# OBJECT LAW (the in-image lmcache 0.5.6 source, banked at
# preflight_mx/lmcache_path_excerpts.txt): store() and retrieve() take
# their chunk ranges from the SAME token_database.process_tokens; every
# object a connector sees is ONE chunk; retrieve() hands back the STORED
# object itself (get_blocking returns hot_cache[key], no copy) with its
# chunk start passed positionally. So at every STORE the object's byte
# digest is registered under its chunk start and at every LOAD the
# returned object's digest is looked up: hit = the exact bytes THIS
# process handed the external store; pos = the hit was stored under THIS
# load's chunk start (the key-lineage term, NON-ZERO hits only -- a zero
# object carries no position); p1n = the hit's digest was carried by an
# ARMED store (the churn cell's pass-1 window, the same /root/rt_p1.on
# signal the attention registry rides). The gates are the terms that law
# makes derivable -- NEVER a pinned object count (one "Stored N out of
# total T" line sums every range one store() call allocated) and NEVER a
# global p1n equality (every loaded pass re-stores its whole-page chunks
# UNARMED and later passes legitimately load those: own bytes,
# identity-true). The armed-lineage gate is P2 alone -- the FIRST
# external load, which can only read pass 1's chunks. The registry is
# capture-only: an RT-FAIL line is recorded, never a raised engine.
mx_census_all > "$D/mx_census.txt" 2>&1 || true
cat "$D/mx_census.txt" | tee -a "$D/markers.txt"
MXG=$(grep -m1 "^mx_gate " "$D/mx_census.txt" 2>/dev/null || true)
MXLW=$(vfield "$MXG" lw)
MXL0=$(vfield "$MXG" lwin0)
MXLL=$(vfield "$MXG" lloads)
MXMISS=$(vfield "$MXG" lmiss)
MXPOSK=$(vfield "$MXG" lposk)
MXPOSM=$(vfield "$MXG" lposm)
MXPOSU=$(vfield "$MXG" lposunk)
MXP1N=$(vfield "$MXG" lp1n)
MXNL=$(vfield "$MXG" nloads)
MXAI=$(vfield "$MXG" a_idx)
MXAM=$(vfield "$MXG" a_mam)
MXP2L=$(vfield "$MXG" p2_loads)
MXP2P=$(vfield "$MXG" p2_p1n)
MXIHP=$(vfield "$MXG" idx_hit)
MXIZH=$(vfield "$MXG" idx_zhit)
MXMHP=$(vfield "$MXG" mam_hit)
MXMZH=$(vfield "$MXG" mam_zhit)
MXP1S=$(vfield "$MXG" p1_stores)
MXP1A=$(vfield "$MXG" p1_armed)
MXP1I=$(vfield "$MXG" p1_idx)
MXP1M=$(vfield "$MXG" p1_mam)
MXWRAP=$(vfield "$MXG" wrap)
MXWFAIL=$(vfield "$MXG" wfail)
MXRTF=$(vfield "$MXG" rtfail)
MXMIS=$(vfield "$MXG" missing)
if [ "${MXWRAP:-0}" -ge 2 ] && [ "${MXWFAIL:-1}" = "0" ] && [ "${MXRTF:-1}" = "0" ]; then
  echo "R427_C_MXWRAP_OK (wrap=${MXWRAP} wfail=0 rtfail=0 -- the mx registry installed on both TP workers)"
else
  echo "R427_C_MXWRAP: FAIL (wrap=${MXWRAP:-NA} wfail=${MXWFAIL:-NA} rtfail=${MXRTF:-NA} -- the wrap seat
+ died or a capture raised; read $D/mx_census.txt + $D/serveC_afterbat.log)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${MXAI:-0}" -ge 1 ] && [ "${MXAM:-0}" -ge 1 ]; then
  echo "R427_C_MXARM_OK (armed stores idx=${MXAI} mam=${MXAM} -- the pass-1 window's chunks registered per
+ tier [RECORDED, never pinned: the P1 window stores=${MXP1S:-NA} armed=${MXP1A:-NA} idx=${MXP1I:-NA}
+ mam=${MXP1M:-NA} -- one Stored-N line sums every range one store() call allocated, so the object
+ count is an observation of this leg, not a threshold])"
else
  echo "R427_C_MXARM: FAIL (armed idx=${MXAI:-NA} mam=${MXAM:-NA} P1 window stores=${MXP1S:-NA}
+ armed=${MXP1A:-NA} idx=${MXP1I:-NA} mam=${MXP1M:-NA} -- no ARMED store at a tier: the armed-lineage
+ term is vacuous there; read the mx_census P1 line in $D/mx_census.txt)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${MXL0:-1}" = "0" ] && [ "${MXLL:-0}" -ge 1 ] && [ "${MXMISS:-1}" = "0" ]; then
  echo "R427_C_MXLOAD_OK (loads=${MXLL} over ${MXLW} loaded windows [${MXL0} empty] miss=0 -- every idx/mamba
+ object the connector handed the engine was the exact bytes THIS process handed the external store: the
+ wrong-object class [foreign rows / rows the store never wrote] closed at both remaining tiers)"
else
  echo "R427_C_MXLOAD: FAIL (loads=${MXLL:-NA} windows=${MXLW:-NA} empty=${MXL0:-NA} miss=${MXMISS:-NA} --
+ miss>0 = rows HANDED BACK THIS PROCESS NEVER STORED [the wrong-object class at this tier]; empty>0 = a
+ loaded pass with no connector transfer; read the mx_census lines in $D/mx_census.txt)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${MXPOSM:-1}" = "0" ] && [ "${MXPOSK:-0}" -ge 1 ]; then
  echo "R427_C_MXPOS_OK (posk=${MXPOSK} posm=0 posunk=${MXPOSU:-NA} -- every NON-ZERO hit was stored under THIS
+ load's chunk start: the key lineage held [zero objects are position-vacuous; posunk = no start passed])"
else
  echo "R427_C_MXPOS: FAIL (posk=${MXPOSK:-NA} posm=${MXPOSM:-NA} posunk=${MXPOSU:-NA} -- posm>0 = a hit stored
+ under ANOTHER chunk start [the key-lineage class]; posk=0 = the position term UNREADABLE on this leg [no
+ load ever matched its start, or none carried one]; read the mx_census lines in $D/mx_census.txt)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${MXP2L:-0}" -ge 1 ] && [ "${MXP2P:-0}" = "${MXP2L:-0}" ]; then
  echo "R427_C_MXP1_OK (the FIRST external load: P2 loads=${MXP2L} armed=${MXP2P} -- every object the churn
+ cell's pass 2 received was carried by an ARMED pass-1 store [the loaded side of the content round trip
+ bound to the native side's own writes]; the later loaded passes RECORDED p1n=${MXP1N:-NA} [whole-page
+ re-stores are unarmed by construction, never a gate])"
else
  echo "R427_C_MXP1: FAIL (P2 loads=${MXP2L:-NA} armed=${MXP2P:-NA} -- the first external load returned bytes
+ whose store lay OUTSIDE the armed pass-1 window; read the mx_census P2 line in $D/mx_census.txt)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${MXNL:-1}" = "0" ]; then
  echo "R427_C_MXNAT_OK (zero mx loads over every native window -- the connector-level witness of the
+ native mode: no external object reached the engine on a native pass)"
else
  echo "R427_C_MXNAT: FAIL (native windows carried ${MXNL} mx loads -- a native pass loaded an external
+ object: read the mx_census lines in $D/mx_census.txt)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
if [ $(( ${MXIHP:-0} - ${MXIZH:-0} )) -ge 1 ] && [ $(( ${MXMHP:-0} - ${MXMZH:-0} )) -ge 1 ]; then
  echo "R427_C_MXVAC_OK (non-vacuous per tier: idx_hit-zhit=$(( ${MXIHP:-0} - ${MXIZH:-0} ))
+ mam_hit-zhit=$(( ${MXMHP:-0} - ${MXMZH:-0} )) -- at least one NON-ZERO identity per tier
+ [zeros stored, zeros returned is no proof])"
else
  echo "R427_C_MXVAC: FAIL (idx_hit=${MXIHP:-NA} idx_zhit=${MXIZH:-NA} mam_hit=${MXMHP:-NA} mam_zhit=${MXMZH:-NA}
+ -- the identity is VACUOUS: only all-zero objects matched; read $D/mx_census.txt)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${MXMIS:-0}" = "0" ]; then
  echo "R427_C_MXWINDOWS_OK (every expected window present)"
else
  echo "R427_C_MXWINDOWS: FAIL (${MXMIS} window files missing -- a census over absent windows is vacuous;
+ read $D/mx_census.txt)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
MXV="loaded_win_${MXLW:-NA}_empty_${MXL0:-NA}_loads_${MXLL:-NA}_miss_${MXMISS:-NA}_posk_${MXPOSK:-NA}
+_posm_${MXPOSM:-NA}_posunk_${MXPOSU:-NA}_p1n_${MXP1N:-NA}_nat_${MXNL:-NA}_armed_idx_${MXAI:-NA}_armed_mam_${MXAM:-NA}
+_p2_${MXP2L:-NA}_${MXP2P:-NA}_p1win_${MXP1S:-NA}_${MXP1A:-NA}_${MXP1I:-NA}_${MXP1M:-NA}_wrap_${MXWRAP:-NA}"
echo "R427_MX_END $(date -u +%Y-%m-%dT%H:%M:%SZ) $MXV"
'''
