#!/bin/bash
# r430_fixround2_replay.sh -- THE OFFLINE CLOSURE REPLAY for the r430
# D19+D21 reader fix round: both fixes proven over the BANKED mxk8v4
# run-2 bytes that banked the honest red (the run-2 leg dir under
# results/2026-12-16-p77-r430-lmc-mxk8v4-releg) -- no rig, no engine,
# the corpus IS the bank.
#
# THE NEVER-RETYPE LAW (this tool's core law): every reader runs
# EXTRACTED from its own tool bytes, never retyped --
#   - the OLD reader (the r421 walk census with the fa_gidx=5-pinned
#     needles + the BARE bat_census sed lines) extracted from the BANKED
#     AS-RUN TOOL (as_run_tools/r430_lmc_matrix_p74t.sh, md5
#     f01368cf... asserted at entry) -- the bytes that banked the RED
#   - the NEW reader (the form-tolerant [1-9][0-9]* needles + the
#     walk_fa/hm_fa cross-check + the skip-if-unset bat_census guard)
#     extracted from the TRACKED EMITTED RUNNER
#     (tools/ar/r430_lmc_matrix_p74t.sh, md5 3e9db35a... asserted)
# The docker seat is STUBBED (the fixround1 offline pattern): the stub
# maps gcount's 'docker exec $C grep -c ... /root/serve_full.log' and the
# census capture's 'docker exec $C grep -E ... /root/serve_full.log'
# onto the BANKED MIRROR (serve_live_tail.log -- the host-side tail -F
# redirect the salvage round added; the mirror holds every byte the
# engine wrote before it died). The stubbed capture over the mirror is
# proven BYTE-IDENTICAL to the banked r421_lines.txt at the leg's own
# census seat -- the corpus identity law: the replay reads the SAME
# bytes the leg read.
#
# THE SIX PROOFS:
#   R430_REPLAY2_OLD_WALK   the OLD reader over the mirror reproduces
#                          the banked census line BYTE-EQUAL (the
#                          comparison is replayed-bytes vs banked-bytes,
#                          no retyped terms) -- walk=0 hybrid_ok=0 on a
#                          log whose own bytes hold the walk CORRECT at
#                          fa_gidx=6: the pinned needle false-red'd
#                          LANE GEOMETRY (D19)
#   R430_REPLAY2_LINES_IDENT the stubbed docker capture over the mirror
#                          == the banked r421_lines.txt, diff byte-empty
#                          -- the mirror IS the leg's own log read
#   R430_REPLAY2_NEW_WALK  the NEW reader over the SAME mirror bytes:
#                          walk=1 hybrid_ok=3 idx11=3 walk_fa=6
#                          hm_fa=6 (the cross-check EQUAL) + its own
#                          R430_C_R421WALK_OK -- the engine's walk proven
#                          CORRECT on the banked bytes; the honest red
#                          closed as a reader defect, the
#                          wrong-slot-plan hypothesis dead
#   R430_REPLAY2_OLD_BATC  the OLD bat_census lines under set -u with
#                          MTP_S1 set and MTP_E1 UNSET (the leg's exact
#                          state: S1 assigned at the window open, the
#                          engine died mid-probe so E1's assignment line
#                          was never reached) die with the exact
#                          'MTP_E1: unbound variable' -- the run-2 kill
#                          chain reproduced (banked leg.log line 155)
#   R430_REPLAY2_TRAP      the naive-guard vacuity trap demonstrated:
#                          sed -n "1,0p" prints LINE 1 (rc=0) -- the
#                          :-0 form at this seat banks serve-log line 1
#                          as a bogus window; why the fix is skip-if-unset
#   R430_REPLAY2_NEW_BATC  the NEW guard under the same kill conditions
#                          reaches rc=0 and banks truly EMPTY windows
#                          (0 bytes, no bogus line-1 capture); AND with
#                          the markers set it extracts the exact window
#                          lines -- the guard changes nothing on the
#                          live path
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
BANK="$ROOT/results/2026-12-16-p77-r430-lmc-mxk8v4-releg"
OLD_TOOL="$BANK/as_run_tools/r430_lmc_matrix_p74t.sh"
NEW_TOOL="$ROOT/tools/ar/r430_lmc_matrix_p74t.sh"
OUT="$ROOT/results/2026-12-16-p77-r430-fixround2/replay"
OLD_MD5="f01368cfee76beb3e1d38865c2843950"
NEW_MD5="3e9db35a66023a88e216f193f4e0b0b9"
MIRROR="$BANK/serve_live_tail.log"
FAILS=0
OKS=0
fail() { echo "R430_REPLAY2: FAIL ($*)"; FAILS=$((FAILS+1)); }

for f in "$OLD_TOOL" "$NEW_TOOL" "$MIRROR" "$BANK/r421_lines.txt" \
         "$BANK/leg.log"; do
  [ -f "$f" ] || { echo "MISSING corpus: $f" >&2; exit 3; }
done
gmd5=$(md5sum "$OLD_TOOL" | awk '{print $1}')
[ "$gmd5" = "$OLD_MD5" ] || { echo "CORPUS IDENTITY REFUSED: the banked as-run tool md5 $gmd5 != $OLD_MD5" >&2; exit 3; }
nmd5=$(md5sum "$NEW_TOOL" | awk '{print $1}')
[ "$nmd5" = "$NEW_MD5" ] || { echo "EMIT IDENTITY REFUSED: the tracked emitted runner md5 $nmd5 != $NEW_MD5" >&2; exit 3; }
grep -q 'MTP_E1: unbound variable' "$BANK/leg.log" \
  || { echo "CORPUS REFUSED: the banked kill line absent from leg.log" >&2; exit 3; }

mkdir -p "$OUT"
# the reader blocks tee -a their census lines (the live-runner
# semantics) -- every run dir reset at entry so each run is a fresh,
# comparable state and the two-run byte-identity law holds whole
rm -rf "$OUT/old_r421" "$OUT/new_r421" "$OUT/old_batc" "$OUT/new_batc"

# ---- the never-retype extractions (each anchor asserted exactly-one,
# each extraction parse-gated through bash -n before it runs) -----------
extract() {  # $1=tool $2=start-anchor(fixed, at line head) $3=end-bre $4=out
  # the anchors ride the ENVIRONMENT, never awk -v: -v processes escape
  # sequences, and the anchors' literal backslash classes would be
  # mangled; the end is a DYNAMIC regex, where \$ matches a literal
  # dollar
  EX_S="$2" EX_E="$3" awk \
    'index($0, ENVIRON["EX_S"])==1{f=1} f{print} f && $0 ~ ENVIRON["EX_E"]{exit}' "$1" > "$4"
}
extract1() {  # like extract(), but ends ONE LINE AFTER the anchor line
  # (for blocks whose last line is the closing 'fi' right after a FAIL
  # echo -- the anchor pins the FAIL line, the +1 carries the fi so the
  # extraction parses whole)
  EX_S="$2" EX_E="$3" awk \
    'index($0, ENVIRON["EX_S"])==1{f=1} f{print} f && $0 ~ ENVIRON["EX_E"]{if (getline nx > 0) print nx; exit}' "$1" > "$4"
}
nexpect() {  # $1=tool $2=fixed needle $3=want -> hard stop on a wrong census
  local n
  n=$(grep -cF "$2" "$1") || true
  [ "${n:-0}" = "$3" ] || { echo "EXTRACT REFUSED: '$2' x${n:-0} in $(basename "$1") (want $3)" >&2; exit 3; }
}
R421_START='R421_HOOK=$(gcount "wheel hook'
WALK_FAIL='R430_C_R421WALK: FAIL'
nexpect "$OLD_TOOL" 'gcount() {' 1
nexpect "$OLD_TOOL" "$R421_START" 1
nexpect "$OLD_TOOL" "$WALK_FAIL" 1
nexpect "$OLD_TOOL" '  sed -n "$((MTP_S1 + 1)),${MTP_E1}p"' 1
nexpect "$NEW_TOOL" 'gcount() {' 1
nexpect "$NEW_TOOL" "$R421_START" 1
nexpect "$NEW_TOOL" "$WALK_FAIL" 1
nexpect "$NEW_TOOL" '  # r430 fix round 2: the MTP' 1
nexpect "$NEW_TOOL" 'if [ -n "${MTP_S1:-}" ] && [ -n "${MTP_E1:-}" ]; then' 1
extract "$OLD_TOOL" 'gcount() {' '^}$' "$OUT/old_gcount.sh"
extract1 "$OLD_TOOL" "$R421_START" "$WALK_FAIL" "$OUT/old_r421.sh"
extract "$OLD_TOOL" '  sed -n "$((MTP_S1 + 1)),${MTP_E1}p"' \
  'bat/win/P2\.log" 2>/dev/null \|\| true$' "$OUT/old_batc.sh"
extract "$NEW_TOOL" 'gcount() {' '^}$' "$OUT/new_gcount.sh"
extract1 "$NEW_TOOL" "$R421_START" "$WALK_FAIL" "$OUT/new_r421.sh"
extract1 "$NEW_TOOL" '  # r430 fix round 2: the MTP' \
  ': > "\$D/bat/win/P2\.log" 2>/dev/null \|\| true$' "$OUT/new_batc.sh"
for s in old_gcount old_r421 old_batc new_gcount new_r421 new_batc; do
  [ -s "$OUT/$s.sh" ] || { echo "EXTRACT REFUSED: the $s extraction is empty (the anchor never matched at a line head)" >&2; exit 3; }
  bash -n "$OUT/$s.sh" || { echo "PARSE REFUSED: the $s extraction" >&2; exit 3; }
  [ "$(tail -c 1 "$OUT/$s.sh" | od -An -tu1 | tr -d ' ')" = "10" ] \
    || { echo "NEWLINE FUSION REFUSED: the $s extraction lacks its trailing newline" >&2; exit 3; }
done
# the guard extraction must carry BOTH its if/else arms whole (two
# closing fi lines) or it does not parse as the live block
[ "$(grep -c '^  fi$' "$OUT/new_batc.sh")" = "2" ] \
  || { echo "EXTRACT REFUSED: the new_batc guard is not both-arms whole" >&2; exit 3; }
[ "$(grep -c '^  sed -n' "$OUT/old_batc.sh")" = "2" ] \
  || { echo "EXTRACT REFUSED: the old_batc pair is not both lines whole" >&2; exit 3; }

# ---- the stubbed docker (the offline reader seat; see header) ---------
REPLAY_SERVE_LOG=""
docker() {
  [ "${1:-}" = exec ] || { echo "R430_REPLAY2_STUB_REFUSED docker ${1:-}" >&2; return 127; }
  local _cn="$2"
  shift 2
  if [ "$1" = sh ] && [ "$2" = -c ]; then
    shift 2
    local _cmd="$1"
    _cmd=${_cmd//\/root\/serve_full.log/$REPLAY_SERVE_LOG}
    sh -c "$_cmd"
  else
    set -- "${@//\/root\/serve_full.log/$REPLAY_SERVE_LOG}"
    "$@"
  fi
}

run_reader() {  # $1=gcount $2=reader $3=corpus $4=outdir -> reader_out.txt
  mkdir -p "$4"
  ( export D="$4" CNAME=replay-stub GATE_FAIL=0 REPLAY_SERVE_LOG="$3"
    source "$1"
    source "$2" ) > "$4/reader_out.txt" 2>&1
}

# ---- PROOF 1: the OLD walk reader over the banked mirror -------------
run_reader "$OUT/old_gcount.sh" "$OUT/old_r421.sh" "$MIRROR" "$OUT/old_r421"
OLD_BANK_CENSUS=$(grep -m1 '^r421_census ' "$BANK/leg.log" || true)
OLD_REPLAY_CENSUS=$(grep -m1 '^r421_census ' "$OUT/old_r421/markers.txt" || true)
[ -n "$OLD_BANK_CENSUS" ] || fail "the banked census line absent from leg.log"
[ -n "$OLD_REPLAY_CENSUS" ] || fail "the replayed OLD census line absent"
if [ "$OLD_BANK_CENSUS" = "$OLD_REPLAY_CENSUS" ] \
   && grep -q '^R430_C_R421WALK: FAIL (walk_total=1 handoff=0 ' "$OUT/old_r421/reader_out.txt" \
   && printf '%s' "$OLD_REPLAY_CENSUS" | grep -q ' walk=0 .* hybrid_ok=0 '; then
  echo "R430_REPLAY2_OLD_WALK_OK (the OLD reader over the banked mirror reproduces the banked census line BYTE-EQUAL [$OLD_REPLAY_CENSUS] + the saved FAIL's own terms walk_total=1 handoff=0 -- the fa_gidx=5-pinned needle read 0 on a log whose own bytes hold the walk CORRECT at fa_gidx=6: the needle pinned LANE GEOMETRY [D19])"
  OKS=$((OKS+1))
else
  fail "the OLD reader did not reproduce the banked census + saved red over the mirror"
fi

# ---- PROOF 2: the stubbed capture == the banked r421_lines.txt ---------
if diff -q "$BANK/r421_lines.txt" "$OUT/old_r421/r421_lines.txt" >/dev/null 2>&1; then
  NDER=$(wc -l < "$BANK/r421_lines.txt")
  echo "R430_REPLAY2_LINES_IDENT_OK (the stubbed docker capture over the mirror == the banked r421_lines.txt, diff byte-empty [$NDER lines] -- the mirror IS the leg's own log read; the corpus identity law holds: the replay proves over the same bytes the leg read)"
  OKS=$((OKS+1))
else
  fail "the stubbed capture drifted from the banked r421_lines.txt"
fi

# ---- PROOF 3: the NEW walk reader over the SAME mirror bytes -----------
run_reader "$OUT/new_gcount.sh" "$OUT/new_r421.sh" "$MIRROR" "$OUT/new_r421"
NEW_REPLAY_CENSUS=$(grep -m1 '^r421_census ' "$OUT/new_r421/markers.txt" || true)
if printf '%s' "$NEW_REPLAY_CENSUS" | grep -q ' walk=1 .* hybrid_ok=3 .* idx11=3 .* walk_fa=6 hm_fa=6 ' \
   && grep -q '^R430_C_R421WALK_OK ' "$OUT/new_r421/reader_out.txt"; then
  echo "R430_REPLAY2_NEW_WALK_OK (the NEW reader over the SAME mirror bytes: walk=1 hybrid_ok=3 idx11=3 walk_fa=6 hm_fa=6 [the cross-check EQUAL] + its own R430_C_R421WALK_OK -- the engine's walk proven CORRECT on the banked bytes; the honest red closed as a reader defect, the wrong-slot-plan hypothesis DEAD)"
  OKS=$((OKS+1))
else
  fail "the NEW reader did not read the walk green over the banked bytes"
fi

# ---- PROOF 4: the OLD bat_census under the leg's exact kill state ------
mkdir -p "$OUT/old_batc/bat/win"
printf 'L1\nL2\nL3\nL4\nL5\n' > "$OUT/old_batc/serveC_afterbat.log"
( set -u
  export D="$OUT/old_batc" MTP_S1=3
  unset MTP_E1 MTP_S2 MTP_E2
  source "$OUT/old_batc.sh" ) > "$OUT/old_batc_out.txt" 2>&1
rc=$?
BANKED_KILL=$(grep -m1 'MTP_E1: unbound variable' "$BANK/leg.log" || true)
if [ "$rc" != "0" ] && grep -q 'MTP_E1: unbound variable' "$OUT/old_batc_out.txt" \
   && [ -n "$BANKED_KILL" ]; then
  echo "R430_REPLAY2_OLD_BATC_OK (the OLD bare bat_census under set -u with MTP_S1 set and MTP_E1 UNSET -- the leg's exact state: S1 assigned at the window open, the engine died mid-probe so E1's assignment seat was never reached -- dies rc=$rc with the exact 'MTP_E1: unbound variable' [the banked kill, leg.log: $BANKED_KILL] -- the run-2 runner kill chain reproduced: the crash arm took the verdict line with it)"
  OKS=$((OKS+1))
else
  fail "the OLD bat_census did not reproduce the exact unbound-variable kill (rc=$rc)"
fi

# ---- PROOF 5: the :-0 vacuity trap (why skip-if-unset, not :-0) -------
TRAPLINE=$(printf 'L1\nL2\nL3\n' | sed -n "1,0p" || true)
if [ "$TRAPLINE" = "L1" ]; then
  echo "R430_REPLAY2_TRAP_OK (the vacuity trap demonstrated live: sed -n \"1,0p\" over a 3-line stub prints LINE 1 with rc=0 -- the naive \${MTP_E1:-0} guard at this seat would bank serve-log line 1 as a bogus P1 window on a crash arm; the honest fix is skip-if-unset [a truly EMPTY window file, never a false capture])"
  OKS=$((OKS+1))
else
  fail "the sed 1,0 backward-range trap did not demonstrate (got '$TRAPLINE')"
fi

# ---- PROOF 6: the NEW guard -- the crash arm reached, the live arm
# unchanged --------------------------------------------------------------
mkdir -p "$OUT/new_batc/bat/win"
printf 'L1\nL2\nL3\nL4\nL5\n' > "$OUT/new_batc/serveC_afterbat.log"
( set -u
  export D="$OUT/new_batc" MTP_S1=3
  unset MTP_E1 MTP_S2 MTP_E2
  source "$OUT/new_batc.sh" ) > "$OUT/new_batc_out.txt" 2>&1
rc=$?
if [ "$rc" = "0" ] && [ -f "$OUT/new_batc/bat/win/P1.log" ] && [ ! -s "$OUT/new_batc/bat/win/P1.log" ] \
   && [ -f "$OUT/new_batc/bat/win/P2.log" ] && [ ! -s "$OUT/new_batc/bat/win/P2.log" ]; then
  unset_arm=ok
else
  unset_arm=nope
fi
mkdir -p "$OUT/new_batc_set/bat/win"
printf 'L1\nL2\nL3\nL4\nL5\n' > "$OUT/new_batc_set/serveC_afterbat.log"
( export D="$OUT/new_batc_set" MTP_S1=2 MTP_E1=4 MTP_S2=1 MTP_E2=3
  source "$OUT/new_batc.sh" ) > "$OUT/new_batc_set_out.txt" 2>&1
rc2=$?
P1W=$(cat "$OUT/new_batc_set/bat/win/P1.log" 2>/dev/null | tr '\n' ' ')
P2W=$(cat "$OUT/new_batc_set/bat/win/P2.log" 2>/dev/null | tr '\n' ' ')
if [ "$unset_arm" = ok ] && [ "$rc2" = "0" ] \
   && [ "$P1W" = "L3 L4 " ] && [ "$P2W" = "L2 L3 " ]; then
  echo "R430_REPLAY2_NEW_BATC_OK (the NEW guard under the SAME kill conditions reaches rc=0 and banks truly EMPTY windows [P1.log/P2.log 0 bytes -- no bogus line-1 capture]; AND with the markers set it extracts the exact window lines [S1=2 E1=4 -> L3 L4; S2=1 E2=3 -> L2 L3] -- the guard changes nothing on the live path; a FAIL arm now reaches the verdict line)"
  OKS=$((OKS+1))
else
  fail "the NEW guard failed an arm (unset=$unset_arm rc2=$rc2 p1='$P1W' p2='$P2W')"
fi

# ---- the verdict ------------------------------------------------------
if [ "$FAILS" = "0" ]; then
  echo "R430_FIXROUND2_REPLAY GREEN proofs=$OKS/6 (the D19+D21 reader fixes proven over the banked mxk8v4 run-2 bytes: OLD_WALK reproduced the banked census byte-equal + the pinned-needle red, LINES_IDENT proved the mirror is the leg's own log, NEW_WALK read the walk CORRECT at fa_gidx=6 with the cross-check equal, OLD_BATC reproduced the exact MTP_E1 kill, TRAP demonstrated the :-0 vacuity, NEW_BATC banks empty windows + preserves the live arm) $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  exit 0
fi
echo "R430_FIXROUND2_REPLAY RED proofs=$OKS/6 fails=$FAILS $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit 1
