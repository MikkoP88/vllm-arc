"""r426 -- the runner's NEW shell blocks, part 1 (warm trigger, chunk reader,
the robust-answer battery). r426_make_runner.py fills every ``@@…@@`` token
from the r425 bank and splices each block at its r425 seat. Every long line
rides the column-0 ``+`` continuation idiom: the derive-time J() join
reconstructs the emitted shell line byte-exactly (the emitted md5 is the
oracle)."""

WARM_FNS = r'''build_warm_payloads() {  # $1 = dir -- the warm-trigger payloads (a short cold prompt, a chaser)
  python3 - "$1" <<'PYEOF'
import json
import sys

d = sys.argv[1]
warm = {"prompt": "List the first five prime numbers, one per line.", "max_tokens": 96, "temperature": 0}
chaser = {"prompt": "Reply with the single word ok.", "max_tokens": 8, "temperature": 0}
for name, p in (("bat_warm.json", warm), ("bat_chaser.json", chaser)):
    with open(d + "/" + name, "w", newline="\n") as fh:
        json.dump(p, fh)
print("warm_payloads", d, "warm_max_tokens", warm["max_tokens"], "chaser_max_tokens", chaser["max_tokens"])
PYEOF
}

warm_trigger() {  # $1 = label -- flush the LAGGED store spans BEFORE a measured window opens
  # THE LAG MECHANISM (the r425 bank): a store span can sit PENDING in the
  # worker and flush only on the NEXT scheduler step (the next in-flight
  # request) through the off-thread lag path -- the r425 pass-1 window
  # opened at log line 726 and the first-request interlock's 10 lagged
  # lines landed at 742..791, INSIDE it (the chunk-plan class ILK+PLAN).
  # The trigger gives the engine that next step BEFORE the mark: a short
  # request (max_tokens 96 -- a sub-chunk prompt stores nothing), a settle,
  # a chaser (max_tokens 8), then a STILLNESS poll on the raw store-line
  # count (<= 12 polls x 5 s; three equal readings).
  local n0 n1 same polls
  curl -s -m 300 http://127.0.0.1:8000/v1/completions \
    -H 'Content-Type: application/json' --data-binary @"$D/bat_warm.json" \
    -o "$D/bat_warm_resp.json" 2>/dev/null || : > "$D/bat_warm_resp.json"
  sleep 5
  curl -s -m 120 http://127.0.0.1:8000/v1/completions \
    -H 'Content-Type: application/json' --data-binary @"$D/bat_chaser.json" \
    -o /dev/null 2>/dev/null || true
  sleep 3
  n1=$(gcount "Stored .* out of total .* tokens")
  same=0
  polls=0
  while [ "$same" -lt 3 ] && [ "$polls" -lt 12 ]; do
    sleep 5
    polls=$((polls + 1))
    n0=$n1
    n1=$(gcount "Stored .* out of total .* tokens")
    if [ "$n0" = "$n1" ]; then same=$((same + 1)); else same=0; fi
  done
  echo "warm_trigger $1 stores_now=$n1 polls=$polls $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$D/markers.txt"
}
'''

CHUNK_FNS = r'''chunk_read() {  # chunk_read <tag>=<kind>:<path>[:<rec>] | load:<path> -- ONE window census
  python3 - "$@" <<'PYEOF'
@@CHUNK_PY@@
PYEOF
}

chunk_gate() {  # chunk_gate <s1> <e1> <stores1> <rec> -- the pass-1 window vs the chunk plan
  # THE PASS-1 WINDOW GATE (the adapter chunk-accounting answer): the window
  # BEFORE the mark must be EMPTY or exactly the interlock census ILK (the
  # lagged spans the warm trigger flushed), the pass-1 window EXACTLY
  # plan(pt, ct) per worker (the warm trigger worked), and the three store
  # counts must sum to the gcount the r425 flow already read (s1eq). ILK+PLAN
  # = the r425 as-run class (the trigger did not flush; the accounting still
  # closes) -- a FAIL with its diagnosis, never a silent pass.
  local pw ww cls pre s1eq
  mkdir -p "$D/chunkwin"
  docker exec $CNAME sed -n "1,${1}p" /root/serve_full.log > "$D/chunkwin/pre.log" 2>/dev/null || true
  docker exec $CNAME sed -n "$(($1 + 1)),${2}p" /root/serve_full.log > "$D/chunkwin/win.log" 2>/dev/null || true
  chunk_read "PRE=pre:$D/chunkwin/pre.log" > "$D/chunkwin/pre.txt" 2>&1 || true
  chunk_read "P1WIN=plan:$D/chunkwin/win.log:$4" > "$D/chunkwin/win.txt" 2>&1 || true
  cat "$D/chunkwin/pre.txt" "$D/chunkwin/win.txt" | tee -a "$D/markers.txt"
  cls=$(sed -n 's/^chunk_class P1WIN \([A-Z+]*\) .*/\1/p' "$D/chunkwin/win.txt" 2>/dev/null | head -1)
  pre=$(sed -n 's/^chunk_class PRE \([A-Z+]*\) .*/\1/p' "$D/chunkwin/pre.txt" 2>/dev/null | head -1)
  pw=$(sed -n 's/^chunk_census PRE stored=\([0-9]*\) .*/\1/p' "$D/chunkwin/pre.txt" 2>/dev/null | head -1)
  ww=$(sed -n 's/^chunk_census P1WIN stored=\([0-9]*\) .*/\1/p' "$D/chunkwin/win.txt" 2>/dev/null | head -1)
  CP_PRE=${pre:-UNREAD}
  CP_CLS=${cls:-UNREAD}
  s1eq=NA
  if [ -n "$pw" ] && [ -n "$ww" ]; then
    if [ "$((pw + ww))" = "$3" ]; then s1eq=1; else s1eq=0; fi
  fi
  echo "chunk_gate pre=$CP_PRE win=$CP_CLS pre_stored=${pw:-NA} win_stored=${ww:-NA} stores1=$3 s1eq=$s1eq" | tee -a
+ "$D/markers.txt"
  if [ "$CP_CLS" = "EXACT" ] && [ "$s1eq" = "1" ] && { [ "$CP_PRE" = "EMPTY" ] || [ "$CP_PRE" = "EXACT" ]; }; then
    echo "R426_A_P1WINDOW_OK (pre=$CP_PRE win=EXACT s1eq=1: the pass-1 window holds EXACTLY the probe's chunk plan per
+ worker -- N Stored = the chunk SIZE, the 20 lines = idx {8064, 4608, 1152, 1152} + attn the same
+ + mamba {1152, 1152} x 2 workers)"
  else
    echo "R426_A_P1WINDOW: FAIL (pre=$CP_PRE win=$CP_CLS s1eq=$s1eq -- EXACT is the green class; ILK+PLAN = the
+ interlock's lagged spans landed inside the window [the warm trigger did not flush them]; read $D/chunkwin/win.txt)"
    GATE_FAIL=$((GATE_FAIL+1))
  fi
}

chunk_load_term() {  # the load term over the pass-2 load capture (load_event_lines.txt)
  chunk_read "load:$D/load_event_lines.txt" > "$D/chunk_load.txt" 2>&1 || true
  cat "$D/chunk_load.txt" | tee -a "$D/markers.txt"
  CL_CLS=$(sed -n 's/^chunk_load .*cls=\([A-Z]*\) .*/\1/p' "$D/chunk_load.txt" 2>/dev/null | head -1)
  if [ "${CL_CLS:-UNREAD}" = "EXACT" ]; then
    echo "R426_A_CHUNKLOAD_OK (every load event attn == idx == P*k with k in the banked k-set: 12672 = 11 pages x 1152
+ -- the deepest boundary at which the probe's chunk plan banks a mamba object, the joint lookup's answer)"
  else
    echo "R426_A_CHUNKLOAD: FAIL (cls=${CL_CLS:-UNREAD} -- read $D/chunk_load.txt)"
    GATE_FAIL=$((GATE_FAIL+1))
  fi
}
'''

BAT_FNS = r'''build_battery_payloads() {  # $1 = the battery dir  $2 = the probe json -- the 13 battery payloads
  # THE ROBUST-ANSWER BATTERY (r426): the same prompt as the probe, four
  # populations. L = LOADED (cache_salt only: the salt enters the native
  # block hash alone -> a native prefix-cache MISS; the LMCache key is built
  # from the token ids, untagged -> an external HIT). N = NATIVE (cache_salt
  # AND lmcache.tag.arc: the tag is part of the LMCache key -> the primary
  # lookup MISSES, the mamba joint lookup is guarded by a primary hit ->
  # full native recompute on every tier). Greedy = temperature 0 with
  # logprobs 2 (token ids + the top-2 margin); sampled = temperature 1.0,
  # top_k 20, top_p 0.95, fixed seeds, logprobs 1 (the nan canary).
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


for n in range(1, 5):
    write("L%d" % n, "arcL%d" % n, None, None)
for n in range(1, 4):
    write("N%d" % n, "arcN%d" % n, "n%d" % n, None)
for n in range(1, 7):
    write("LS%d" % n, "arcLS%d" % n, None, 42600 + n)
for n in range(1, 7):
    write("NS%d" % n, "arcNS%d" % n, "ns%d" % n, 42620 + n)
print("battery_payloads", d, "l_greedy=4 n_greedy=3 l_sampled=6 n_sampled=6 cap", cap)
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

oracle_read() {  # oracle_read X|C|F <args...> -- THE ORACLE READER (heredoc; exit 0 = its own OK)
  python3 - "$@" <<'PYEOF'
@@ORACLE_PY@@
PYEOF
}

battery_cell() {  # THE ROBUST-ANSWER BATTERY on the live cell-C engine: 13 passes + the P1/P2 windows
  # The answer term is the MAJORITY over coherent completions on each side,
  # never a single native read. Contract classes (first match): UNREADABLE /
  # SIGNATURE-BROKEN / BROKEN-DEGENERATE / ORACLE-UNSTABLE / HELD-KNOWN /
  # BROKEN-INFERIOR / HELD-NONINF -- only HELD-* is green. The token-level
  # determinism classes are RECORDED, never gates.
  local tag v rc pn pl sb nd nfd ld lfd xd xfd
  mkdir -p "$D/bat/win"
  build_battery_payloads "$D/bat" "$D/churn/churn_probe.json" > "$D/bat/payloads.txt" 2>&1 || true
  grep -q "^battery_payloads " "$D/bat/payloads.txt" 2>/dev/null \
    || echo "R426_BAT_PAYLOADS: WARN (the payload builder did not finish -- read $D/bat/payloads.txt)"
  for tag in L1 L2 L3 L4 N1 N2 N3 LS1 LS2 LS3 LS4 LS5 LS6 NS1 NS2 NS3 NS4 NS5 NS6; do
    bat_pass "$tag" "$D/bat/$tag.json" "$D/bat/$tag.out" "$D/bat"
  done
  # the manifest: tag <TAB> nat|ld <TAB> greedy|sampled <TAB> the record (the raw responses)
  {
    printf 'P1\tnat\tgreedy\t%s\n' "$D/churn_pass1_resp.json"
    printf 'P2\tld\tgreedy\t%s\n' "$D/churn_pass2_resp.json"
    for tag in L1 L2 L3 L4; do printf '%s\tld\tgreedy\t%s\n' "$tag" "$D/bat/${tag}_resp.json"; done
    for tag in N1 N2 N3; do printf '%s\tnat\tgreedy\t%s\n' "$tag" "$D/bat/${tag}_resp.json"; done
    for tag in LS1 LS2 LS3 LS4 LS5 LS6; do printf '%s\tld\tsampled\t%s\n' "$tag" "$D/bat/${tag}_resp.json"; done
    for tag in NS1 NS2 NS3 NS4 NS5 NS6; do printf '%s\tnat\tsampled\t%s\n' "$tag" "$D/bat/${tag}_resp.json"; done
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
  echo "R426_BAT_RECORD ${v:-battery_verdict MISSING (read $D/bat/oracle.txt)}" | tee -a "$D/markers.txt"
  pn=$(vfield "$v" parsed_n)
  pl=$(vfield "$v" parsed_l)
  sb=$(vfield "$v" sigbad)
  nd=$(vfield "$v" nat_det)
  nfd=$(vfield "$v" nat_fd)
  ld=$(vfield "$v" ld_det)
  lfd=$(vfield "$v" ld_fd)
  xd=$(vfield "$v" x_det)
  xfd=$(vfield "$v" x_fd)
  if [ "${pn:-0}" = "@@EXP_N@@" ] && [ "${pl:-0}" = "@@EXP_L@@" ]; then
    echo "R426_BAT_NONVACUOUS parsed_n=$pn parsed_l=$pl (every expected record read)"
  else
    echo "R426_BAT_NONVACUOUS: FAIL (parsed_n=${pn:-NA} of @@EXP_N@@ parsed_l=${pl:-NA} of @@EXP_L@@ -- read
+ $D/bat/oracle.txt)"
    GATE_FAIL=$((GATE_FAIL+1))
  fi
  if [ "${sb:-MISSING}" = "0" ]; then
    echo "R426_BAT_SIGNATURE OK (every pass ran in its own mode: natives loads=0 fm3=0, loaded loads>=1
+ fm3>=1 loadbad=0)"
  else
    echo "R426_BAT_SIGNATURE: FAIL (sigbad=${sb:-NA} -- a pass did not run in its mode; read the battery_sig
+ lines in $D/bat/oracle.txt)"
    GATE_FAIL=$((GATE_FAIL+1))
  fi
  echo "R426_BAT_NATIVE_DET class=${nd:-NA} fd=${nfd:-NA} (RECORDED, never a gate: the greedy natives
+ P1 N1 N2 N3 token-for-token)"
  echo "R426_BAT_LOADED_DET class=${ld:-NA} fd=${lfd:-NA} cross=${xd:-NA} xfd=${xfd:-NA} (RECORDED, never a gate)"
  case "$BATV_CLS" in
    HELD-*)
      echo "R426_BAT_CONTRACT_OK ($BATV_CLS -- THE ROBUST CONTRACT HELD: the loaded side is not inferior
+ to native; the answer term a majority)"
      ;;
    *)
      echo "R426_BAT_CONTRACT: FAIL ($BATV_CLS -- read the oracle + battery_sig lines in $D/bat/oracle.txt)"
      GATE_FAIL=$((GATE_FAIL+1))
      ;;
  esac
}
'''
