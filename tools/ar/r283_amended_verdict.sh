#!/usr/bin/env bash
# r283_amended_verdict.sh -- the cert31 amended-verdict replay: re-runs
# the r280 battery's compare face + certificate precondition from the
# BANKED evidence under the r283 attractor-class amendment (PR #223's
# classification: the m4g/simple + mkg/simple REP-LOOP flags are the
# same conversational-echo attractor the native baseline itself runs
# on the same ride -- cycle-period delta, not corruption). Pure banked-
# evidence replay: NO boots, NO legs, NO container changes -- the rig
# stays on the W14 incumbent throughout (no EXIT-trap restore needed).
#
# The compare python is EXTRACTED FROM THE AMENDED GATE FILE at run
# time (sed the gemma_compare heredoc) so the rule lives in exactly
# one place -- this replay provably runs the same bytes a future
# battery will run. Oracle faces: every unchanged compare line must
# byte-match the banked gemma_compare.txt; the ONLY deltas are the two
# ATTRACTOR-CLASS disposition lines and the verdict.
#
# Refuses (fail-loud, no silent pass):
#   - the battery bank or its R280_GATE_END line missing
#   - the r281 census bank or its R281_DONE line missing
#   - the amended gate file not present / not extracting a clean python
#   - any live arc container (a battery may be riding -- never two legs)
#   - the oracle mismatch (any unchanged compare line differing from
#     the banked bytes -> the replay aborts: the amendment must not
#     change anything except the flagged items' disposition)
#   - the banked gate log's own leg verdicts not 10/11 GREEN
set -euo pipefail

BANK=/root/build/p647/cert31_r280
R281=/root/build/p647/r281_ramble
OUT=/root/build/p647/r283_amended
GATE=/root/build/p283/r280_cert31_gate.sh   # the AMENDED gate (this leg's
# ship -- the p280 original stays untouched as the as-run record)
IMG="vllm-arc:v0.30.0-b70-cert31"
FORK_SHA="e6d87de957b6d6c0eb8d942123b7ac6da619a308"

mkdir -p "$OUT"
LOG="$OUT/launch.log"
: > "$LOG"
exec >> "$LOG" 2>&1

echo "R283_AMENDED_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG bank=$BANK r281=$R281 out=$OUT"

# --- refuse stack ------------------------------------------------------
[ -f "$BANK/logs/launch.log" ] || { echo "R283_REFUSE no battery launch.log at $BANK"; exit 1; }
grep -q "R280_GATE_END .*fork_sha=$FORK_SHA" "$BANK/logs/launch.log" \
  || { echo "R283_REFUSE battery gate log missing the cert31 fork_sha line"; exit 1; }
[ -f "$R281/logs/launch.log" ] || { echo "R283_REFUSE no r281 launch.log at $R281"; exit 1; }
grep -q "R281_DONE rc=0" "$R281/logs/launch.log" \
  || { echo "R283_REFUSE r281 census bank not closed rc=0"; exit 1; }
[ -f "$GATE" ] || { echo "R283_REFUSE amended gate file not at $GATE"; exit 1; }
# no live arc containers (two-legs law)
N_ARC=$(docker ps --format '{{.Names}}' | grep -c '^arc-' || true)
[ "$N_ARC" = 0 ] || { echo "R283_REFUSE $N_ARC live arc container(s) -- never a second leg"; exit 1; }
# the banked battery verdict: 10/11 GREEN, compare the only RED
N_GREEN=$(grep -c "LEG_VERDICT\[[a-z0-9]*\]: GREEN" "$BANK/logs/launch.log" || true)
N_RED=$(grep -c "LEG_VERDICT\[[a-z0-9]*\]: RED" "$BANK/logs/launch.log" || true)
[ "$N_GREEN" = 10 ] && [ "$N_RED" = 1 ] \
  || { echo "R283_REFUSE banked battery is not the 10-GREEN/1-compare-RED picture (green=$N_GREEN red=$N_RED)"; exit 1; }
# the image present (the verdict names it; nothing boots from it here)
docker image inspect "$IMG" > /dev/null 2>&1 \
  || { echo "R283_REFUSE image $IMG not present"; exit 1; }

# --- extract the amended compare python from the gate ------------------
S=$(grep -n "python3 - \"\$P\" \"\$R281_BANK\" > \"\$P/gemma_compare.txt\" 2>&1 << 'PYEOF'" "$GATE" | head -1 | cut -d: -f1)
E=$(awk -v s="$((S + 1))" 'NR >= s && /^PYEOF$/ {print NR; exit}' "$GATE")
[ -n "$S" ] && [ -n "$E" ] && [ "$E" -gt "$S" ] \
  || { echo "R283_REFUSE could not locate the gemma_compare heredoc in the gate"; exit 1; }
sed -n "$((S + 1)),$((E - 1))p" "$GATE" > "$OUT/compare_amended.py"
python3 -c "import ast; ast.parse(open('$OUT/compare_amended.py').read())" \
  || { echo "R283_REFUSE extracted compare python does not parse"; exit 1; }

# --- replay the compare face on the banked evidence ---------------------
python3 "$OUT/compare_amended.py" "$BANK" "$R281" > "$OUT/gemma_compare_amended.txt" || true
cat "$OUT/gemma_compare_amended.txt"
grep -q "GEMMA_COMPARE: PASS" "$OUT/gemma_compare_amended.txt" \
  || { echo "R283_AMENDED_END rc=1 (compare still FAIL under the amended rule -- no disposition)"; exit 1; }

# --- oracle: every unchanged line byte-matches the banked compare -------
python3 - "$BANK/gemma_compare.txt" "$OUT/gemma_compare_amended.txt" << 'PYEOF'
import sys
old = [l.rstrip("\n") for l in open(sys.argv[1]) if l.strip()]
new = [l.rstrip("\n") for l in open(sys.argv[2]) if l.strip()]
unchanged_old = [l for l in old if not l.startswith("GEMMA_COMPARE:")
                 and "NEW flag modes" not in l]
unchanged_new = [l for l in new if not l.startswith("GEMMA_COMPARE:")
                and not l.startswith("[attractor]")]
if unchanged_old != unchanged_new:
    for a, b in zip(unchanged_old, unchanged_new):
        if a != b:
            print(f"R283_ORACLE_MISMATCH old={a!r} new={b!r}")
            break
    print(f"R283_ORACLE counts old={len(unchanged_old)} new={len(unchanged_new)}")
    sys.exit(1)
n_att = sum(1 for l in new if l.startswith("[attractor]"))
print(f"R283_ORACLE_OK unchanged_lines={len(unchanged_old)} attractor_lines={n_att}")
PYEOF

# --- recompute the leg states + the precondition ------------------------
state() {
  if grep -q "LEG_VERDICT\[$1\]: GREEN" "$BANK/logs/launch.log"; then
    echo GREEN
  elif [ "$1" = compare ] && grep -q "GEMMA_COMPARE: PASS" "$OUT/gemma_compare_amended.txt"; then
    echo GREEN   # the amended compare face: PASS on the same banked evidence
  else
    echo RED
  fi
}
PRE_OK=1
REQ=""; REST=""
for l in m8g m4g mkg lmc; do REQ="$REQ $l:$(state $l)"; done
for l in gref g0 compare ctrl m8q m4q mkq; do REST="$REST $l:$(state $l)"; done
for l in m8g m4g mkg lmc gref g0 compare ctrl m8q m4q mkq; do
  [ "$(state $l)" = GREEN ] || PRE_OK=0
done
echo "R264_CERT_PRECONDITION gemma_mx+lmcache=[$REQ ] rest=[$REST ] gate_fail=0 (amended: compare ATTRACTOR-CLASS dispositions informational, evidence results/2026-11-29-p647-r281-ramble PR #223) -> $([ "$PRE_OK" = 1 ] && echo CERT_CUT_ALLOWED || echo CERT_CUT_BLOCKED)"

# --- bank --------------------------------------------------------------
( cd "$OUT" && find . -type f \( -name "*.txt" -o -name "*.py" -o -name "*.log" \) ! -name "launch.log" -exec sha256sum {} \; > SHA256SUMS )
echo "R283_AMENDED_END rc=0 $(date -u +%Y-%m-%dT%H:%M:%SZ) bank=$OUT cert_cut=$([ "$PRE_OK" = 1 ] && echo ALLOWED || echo BLOCKED)"
[ "$PRE_OK" = 1 ] || exit 1
exit 0
