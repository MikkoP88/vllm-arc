#!/bin/bash
# r430_fixround_replay.sh -- THE OFFLINE CLOSURE REPLAY for the r430 D18+O1
# reader fix round: both fixes proven over the BANKED mxfp8 bytes that
# banked the honest red (results/2026-12-15-p77-r430-lmc-mxfp8) -- no rig,
# no engine, the corpus IS the bank.
#
# THE NEVER-RETYPE LAW (this tool's core law): every reader runs EXTRACTED
# from its own tool bytes, never retyped --
#   - the OLD reader (the boot-seat census + the stride[-2] x stride[-1]
#     product law) extracted from the BANKED AS-RUN TOOL
#     (as_run_tools/r430_lmc_matrix_p74t.sh, md5 5409d954c9e4c35a57aa3b883ab3a428
#     -- asserted at entry) -- the bytes that banked the RED re-run here
#   - the NEW reader (the post-first-store census + the strides[1] law +
#     the rank join) + the NEW kvtag census (the D18 cap3 per-object
#     judge) extracted from the TRACKED EMITTED RUNNER
#     (tools/ar/r430_lmc_matrix_p74t.sh)
# The docker seat is STUBBED (the quote-swallow law's own offline pattern):
# the stub maps 'docker exec $C sh -c "grep ... /root/serve_full.log"' and
# gcount's 'docker exec $C grep -c ... /root/serve_full.log' onto the
# banked corpus file -- the reader bytes themselves run verbatim. python3
# is the local python where the Store alias is inert (environment mapping
# only; the census bytes run unmodified).
#
# THE FOUR PROOFS:
#   R430_REPLAY_OLD_SEAT   the OLD reader over the BANKED BOOT WINDOW
#                          (bootC.txt: zero [fmreg] lines, the boot
#                          capture banked empty) reproduces the saved
#                          RED's own terms ok=0 of tot=0 -- the announce
#                          is a FIRST-STORE event, the boot seat on the
#                          MX lane reads an empty window
#   R430_REPLAY_OLD_LAW    the OLD reader over the BANKED PASS-1 WINDOW
#                          (chunkwin/pre.log: both ranks' announce, the
#                          banked L816-817) reads tot=2 but the product
#                          law 264 x 1 != 528 bads BOTH lines -- the
#                          reader defect's law half: even seated right,
#                          the OLD law reds a clean engine
#   R430_REPLAY_NEW_OK     the NEW reader over the SAME pass-1 bytes:
#                          strides[1]=528 == slot_bytes on both ranks,
#                          tp0=1 tp1=1, the gate prints its own
#                          R430_C_BOOTINV_OK -- the triad HELD, the
#                          honest red closed as a reader defect
#   R430_REPLAY_CAP3       the NEW kvtag census (the D18 judge) over the
#                          BANKED serve log + the 42 window logs
#                          reproduces EVERY banked kvtag_gate term (the
#                          two-reader proof over the same bytes) AND adds
#                          the per-object verdict: bad3=0 ranks=2
#                          capranks both TP ranks -- the banked corpus
#                          reads clean PER OBJECT, where the banked OLD
#                          census could only say judged=1 rt=1 (the
#                          max() roll-up the D18 law closes)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
BANK="$ROOT/results/2026-12-15-p77-r430-lmc-mxfp8"
OLD_TOOL="$BANK/as_run_tools/r430_lmc_matrix_p74t.sh"
NEW_TOOL="$ROOT/tools/ar/r430_lmc_matrix_p74t.sh"
OUT="$ROOT/results/2026-12-15-p77-r430-fixround/replay"
OLD_MD5="5409d954c9e4c35a57aa3b883ab3a428"
EXP_SLOT=528   # the mxfp8 lane constants (r375): the banked lane's own slot
FAILS=0
OKS=0
fail() { echo "R430_REPLAY: FAIL ($*)"; FAILS=$((FAILS+1)); }

for f in "$OLD_TOOL" "$NEW_TOOL" "$BANK/bootC.txt" "$BANK/chunkwin/pre.log" \
         "$BANK/serveC_afterbat.log" "$BANK/kvtag_census.txt"; do
  [ -f "$f" ] || { echo "MISSING corpus: $f" >&2; exit 3; }
done
gmd5=$(md5sum "$OLD_TOOL" | awk '{print $1}')
[ "$gmd5" = "$OLD_MD5" ] || { echo "CORPUS IDENTITY REFUSED: the banked as-run tool md5 $gmd5 != $OLD_MD5" >&2; exit 3; }
ls "$BANK/bat/win" >/dev/null 2>&1 || { echo "MISSING window dir: $BANK/bat/win" >&2; exit 3; }
[ "$(ls "$BANK/bat/win" | wc -l)" = "42" ] || fail "the banked window set is not the 42 logs"

mkdir -p "$OUT"
# the reader blocks tee -a their census lines (the live-runner semantics)
# -- the three run dirs reset at entry so every run is a fresh, comparable
# state and the two-run byte-identity law holds whole
rm -rf "$OUT/old_boot" "$OUT/old_pass1" "$OUT/new_pass1"

# ---- the never-retype extractions (each anchor asserted exactly-one,
# each extraction parse-gated through bash -n before it runs) -----------
extract() {  # $1=tool $2=start-anchor(fixed, at line head) $3=end-bre $4=out
  # the anchors ride the ENVIRONMENT, never awk -v: -v processes escape
  # sequences, and the anchors' literal backslash classes [\[fmreg\]]
  # would be mangled; the end is a DYNAMIC regex, where \$ matches a
  # literal dollar -- so the end anchors are written BARE (^}$ / ^fi$)
  EX_S="$2" EX_E="$3" awk \
    'index($0, ENVIRON["EX_S"])==1{f=1} f{print} f && $0 ~ ENVIRON["EX_E"]{exit}' "$1" > "$4"
}
nexpect() {  # $1=tool $2=fixed needle $3=want -> hard stop on a wrong census
  local n
  n=$(grep -cF "$2" "$1") || true
  [ "${n:-0}" = "$3" ] || { echo "EXTRACT REFUSED: '$2' x${n:-0} in $(basename "$1") (want $3)" >&2; exit 3; }
}
N_OLD_START='docker exec $CNAME sh -c "grep -oE'
N_NEW_START='  docker exec $CNAME sh -c "grep -E '\''\[fmreg\] reg_n='
nexpect "$OLD_TOOL" 'gcount() {' 1
nexpect "$OLD_TOOL" "$N_OLD_START" 1
nexpect "$NEW_TOOL" 'gcount() {' 1
nexpect "$NEW_TOOL" "$N_NEW_START" 1
nexpect "$NEW_TOOL" 'kvtag_census_all() {' 1
extract "$OLD_TOOL" 'gcount() {' '^}$' "$OUT/old_gcount.sh"
extract "$OLD_TOOL" "$N_OLD_START" '^fi$' "$OUT/old_reader.sh"
extract "$NEW_TOOL" 'gcount() {' '^}$' "$OUT/new_gcount.sh"
extract "$NEW_TOOL" "$N_NEW_START" '^  fi$' "$OUT/new_reader.sh"
extract "$NEW_TOOL" 'kvtag_census_all() {' '^}$' "$OUT/kvtag_census_all.sh"
for s in old_gcount old_reader new_gcount new_reader kvtag_census_all; do
  [ -s "$OUT/$s.sh" ] || { echo "EXTRACT REFUSED: the $s extraction is empty (the anchor never matched at a line head)" >&2; exit 3; }
  bash -n "$OUT/$s.sh" || { echo "PARSE REFUSED: the $s extraction" >&2; exit 3; }
  [ "$(tail -c 1 "$OUT/$s.sh" | od -An -tu1 | tr -d ' ')" = "10" ] \
    || { echo "NEWLINE FUSION REFUSED: the $s extraction lacks its trailing newline" >&2; exit 3; }
done
grep -q '^PYEOF$' "$OUT/kvtag_census_all.sh" \
  || { echo "EXTRACT REFUSED: the census heredoc did not ride whole" >&2; exit 3; }

# ---- the stubbed docker (the offline reader seat; see header) ---------
REPLAY_SERVE_LOG=""
docker() {
  [ "${1:-}" = exec ] || { echo "R430_REPLAY_STUB_REFUSED docker ${1:-}" >&2; return 127; }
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

# ---- PROOF 1: the OLD reader over the banked boot window (the seat) --
run_reader "$OUT/old_gcount.sh" "$OUT/old_reader.sh" "$BANK/bootC.txt" "$OUT/old_boot"
grep -q "R430_C_BOOTINV: FAIL (fmreg row-bytes ok=0 of tot=0 " "$OUT/old_boot/reader_out.txt" \
  && { echo "R430_REPLAY_OLD_SEAT_OK (the OLD reader over the banked boot window reproduces the saved RED's own terms: ok=0 of tot=0 -- the [fmreg] announce is a first-store event, the boot seat on the MX lane reads an empty window; the banked fmreg_shapes_boot.txt [$(wc -l < "$BANK/fmreg_shapes_boot.txt") lines] is the same empty capture)"; OKS=$((OKS+1)); } \
  || fail "the OLD reader over bootC.txt did not reproduce the saved ok=0-of-tot=0 RED"

# ---- PROOF 2: the OLD reader over the banked pass-1 window (the law) --
run_reader "$OUT/old_gcount.sh" "$OUT/old_reader.sh" "$BANK/chunkwin/pre.log" "$OUT/old_pass1"
grep -q "R430_C_BOOTINV: FAIL (fmreg row-bytes ok=0 of tot=2 bad=2 " "$OUT/old_pass1/reader_out.txt" \
  && { echo "R430_REPLAY_OLD_LAW_OK (the OLD reader over the banked pass-1 window reads tot=2 but the stride[-2] x stride[-1] product law 264 x 1 != 528 bads BOTH rank lines -- the reader defect's law half: even seated right, the OLD law reds a clean engine)"; OKS=$((OKS+1)); } \
  || fail "the OLD reader over the banked announce did not reproduce the product-law red"

# ---- PROOF 3: the NEW reader over the same pass-1 bytes ---------------
run_reader "$OUT/new_gcount.sh" "$OUT/new_reader.sh" "$BANK/chunkwin/pre.log" "$OUT/new_pass1"
grep -q "^R430_C_BOOTINV_OK (the row-width triad held at the post-first-store seat" "$OUT/new_pass1/reader_out.txt" \
  && grep -q "bootinv_census fmreg_row_ok=2 fmreg_tot=2 tp0=1 tp1=1 fmreg_bad=0 fmreg_fail=0 want_slot=$EXP_SLOT seat=post-first-store" "$OUT/new_pass1/markers.txt" \
  && { echo "R430_REPLAY_NEW_OK (the NEW reader over the SAME banked pass-1 bytes: strides[1]=528 == slot_bytes on both ranks [strides=(7096320, 528, 264, 1) L816-817], tp0=1 tp1=1, its own gate prints R430_C_BOOTINV_OK -- the triad HELD, the honest red closed as a reader defect)"; OKS=$((OKS+1)); } \
  || fail "the NEW reader over the banked announce did not read the triad green"

# ---- PROOF 4: the NEW kvtag census over the banked serve log + the 42
# windows (the D18 per-object judge) ------------------------------------
if ! python3 -c 'print(1)' >/dev/null 2>&1; then python3() { python "$@"; }; fi
STAGE=$(mktemp -d)
mkdir -p "$STAGE/bat"
cp -r "$BANK/bat/win" "$STAGE/bat/win"
cp "$BANK/serveC_afterbat.log" "$STAGE/serveC_afterbat.log"
( export D="$STAGE"
  source "$OUT/kvtag_census_all.sh"
  kvtag_census_all ) > "$OUT/cap3_new.txt" 2>&1
rc=$?
rm -rf "$STAGE"
[ "$rc" = "0" ] || fail "the extracted census refused (rc=$rc)"
OLDGL=$(grep -m1 '^kvtag_gate ' "$BANK/kvtag_census.txt" || true)
NEWGL=$(grep -m1 '^kvtag_gate ' "$OUT/cap3_new.txt" || true)
[ -n "$OLDGL" ] || fail "the banked kvtag_gate line absent"
[ -n "$NEWGL" ] || fail "the replayed kvtag_gate line absent"
TERM_MISS=0
for t in $OLDGL; do
  case "$t" in kvtag_gate) continue;; esac
  case "$NEWGL" in *" $t"*) ;; *) TERM_MISS=$((TERM_MISS+1)); echo "    term drift: $t";; esac
done
CAPRANKS=$(printf '%s\n' "$NEWGL" | grep -o 'capranks=[^ ]*' | head -1 || true)
case "$NEWGL" in
  *" bad3=0"*|*"bad3=0"*) B3=0;; *) B3=1;;
esac
[ "$B3" = "0" ] || fail "the D18 per-object judge red over the clean banked corpus (bad3 != 0)"
echo "$CAPRANKS" | grep -qE '^capranks=Worker_TP[0-9]+:[0-9]+,Worker_TP[0-9]+:[0-9]+$' \
  || fail "the rank join did not name both TP ranks: $CAPRANKS"
case "$NEWGL" in *" ranks=2"*) ;; *) fail "the rank-join census term ranks=2 absent";; esac
if [ "$TERM_MISS" = "0" ]; then
  echo "R430_REPLAY_CAP3_OK (the NEW kvtag census over the banked serve log + the 42 windows reproduces EVERY banked kvtag_gate term [the two-reader proof over the same bytes] AND adds the D18 per-object verdict: bad3=0 ranks=2 $CAPRANKS -- the banked corpus reads clean PER OBJECT, where the banked OLD census could only say judged=1 rt=1 [the max() roll-up])"
  OKS=$((OKS+1))
else
  fail "$TERM_MISS banked kvtag_gate terms drifted under the new census"
fi

# ---- the verdict ------------------------------------------------------
if [ "$FAILS" = "0" ]; then
  echo "R430_FIXROUND_REPLAY GREEN proofs=$OKS/4 (the D18+O1 reader fixes proven over the banked mxfp8 bytes: OLD_SEAT reproduced the saved red, OLD_LAW reproduced the product-law red, NEW_OK read the triad green, CAP3 reproduced every banked term + bad3=0 ranks=2) $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  exit 0
fi
echo "R430_FIXROUND_REPLAY RED proofs=$OKS/4 fails=$FAILS $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit 1
