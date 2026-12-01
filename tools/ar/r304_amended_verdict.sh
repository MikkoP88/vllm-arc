#!/bin/bash
# r304_amended_verdict.sh -- the r283-form amended-verdict replay for the
# r301 cert32 battery's single RED check (run on the rig; NO boots -- a
# pure banked-evidence replay, the rig stays on W14):
#   RED (as-run, banked): fpc green=0 failed_checks=1 --
#     LONGRETURN: FAIL code: garble flags [['REP-LOOP']]
#   AMENDMENT (r304, in-gate, shipped with this tool): the t1-garble
#     disposition rule -- a t1-only REP-LOOP flag on the code class of
#     the qwen fp8-KV lane dispositions KNOWN-CLASS (sampling lottery)
#     when EVERY fail-loud condition holds; the required evidence
#     artifact is the r303 census bank.
# This tool NEVER re-derives the rule (the r283 law: it EXTRACTS the
# amended python from the gate file at runtime -- sed the heredoc -- so
# the rule lives in ONE place) and replays it on the r301 bank:
#   1. positive replay    -- the fpc leg dir copied out of the battery
#                            bank, R303_BANK=census -> LONGRETURN: PASS
#                            + the disposition line; oracle = every
#                            banked line byte-matches EXCEPT the FAIL
#                            line (the one the disposition replaces)
#   2. negative control   -- the same replay with the census bank
#                            pointed away -> must reproduce the banked
#                            RED summary BYTE-EXACT (missing evidence
#                            keeps the original RED)
#   3. legality           -- the banked fpc RED is EXACTLY one failed
#                            check (verdict line + single-clause FAIL
#                            line); anything else is not dispositionable
#   4. states + precondition -- the 12 leg states recomputed from the
#                            banked verdict lines with the fpc
#                            disposition -> the law-pinned
#                            R264_CERT_PRECONDITION line
#                            -> CERT_CUT_ALLOWED | CERT_CUT_BLOCKED
# Refuses (fail-loud, exit nonzero) unless: the battery bank + its
# R301_GATE_END (fork_sha pinned) + the r303 census bank + its R303_DONE
# line, the AMENDED gate (carrying the disposition marker), no live arc
# container, the 11-GREEN/1-fpc-RED banked picture, and the image all
# check. The battery bank itself is NEVER written (replays run on
# copies under $OUT).
set -uo pipefail
R=${R304_R:-/root/build}   # R304_R: local-rehearsal root override (rig runs default)
BANK=$R/p649/cert32_r301
CENSUS=$R/p649/r303_t1census
GATE=$R/p304/r301_cert32_gate.sh
IMG=${R304_IMG:-vllm-arc:v0.30.0-b70-cert32}
FORK_SHA=39302ee15879b9b2a3c9ab860a22277f82cb751f
OUT=$R/p649/r304_amended
PY=$R/p304/r304_extracted_longreturn.py
FAILS=0

# docker probes -- R304_NO_DOCKER=1 stubs them for local rehearsal only
# (ps -> no arc live; image -> present); the rig run never sets it.
docker_probe() {  # $1 = ps | image
  if [ "${R304_NO_DOCKER:-0}" = 1 ]; then
    case $1 in ps) return 1 ;; image) return 0 ;; esac
  fi
  case $1 in
    ps) docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-' ;;
    image) docker image inspect "$IMG" >/dev/null 2>&1 ;;
  esac
}

# one-shot on EVIDENCE, not on the dir: the launch form pre-mkdirs
# $OUT/logs for the nohup redirect, so the guard refuses only when the
# bank already carries replay artifacts (files other than the launch
# log). Re-derive, don't overwrite.
N=$(find "$OUT" -type f -not -name "launch*.log" 2>/dev/null | wc -l)
[ "$N" = 0 ] || { echo "R304_REFUSED: $OUT already carries evidence ($N files) -- one-shot bank, move it first"; echo "R304_END rc=1 cert_cut=BLOCKED"; exit 1; }

echo "R304_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) bank=$BANK census=$CENSUS gate=$GATE out=$OUT"

# ---- the refuse stack (fail-loud; the RED stands unless everything checks)
[ -f "$BANK/logs/launch.log" ] || { echo "R304_REFUSED: no battery launch.log at $BANK"; FAILS=$((FAILS+1)); }
grep -q "R301_GATE_END .* fork_sha=$FORK_SHA .* cert_cut=BLOCKED" "$BANK/logs/launch.log" 2>/dev/null \
  || { echo "R304_REFUSED: the banked battery end line (fork_sha=$FORK_SHA cert_cut=BLOCKED) is not there"; FAILS=$((FAILS+1)); }
# the census leg's DONE line carries rc=1 by design (the pin asserts
# failed on the cross-boot-divergent classes -- the finding, r303
# VERDICT); completeness is the stack's job, evidence QUALITY is gated
# by the replayed rule itself (base rate + trip-shape re-read from the
# census JSONs on every replay)
grep -q "R303_DONE rc=" "$CENSUS/logs/launch.log" 2>/dev/null \
  || { echo "R304_REFUSED: the r303 census bank has no R303_DONE line at $CENSUS"; FAILS=$((FAILS+1)); }
[ -f "$GATE" ] || { echo "R304_REFUSED: no amended gate at $GATE (ship it first)"; FAILS=$((FAILS+1)); }
grep -q "T1_GARBLE_DISPOSITION: KNOWN-CLASS" "$GATE" 2>/dev/null \
  || { echo "R304_REFUSED: $GATE carries no disposition rule (the ORIGINAL as-run gate -- ship the AMENDED copy)"; FAILS=$((FAILS+1)); }
if docker_probe ps; then
  echo "R304_REFUSED: an arc leg is live (this is a banked-evidence replay -- run it with the rig idle)"; FAILS=$((FAILS+1))
fi
docker_probe image || { echo "R304_REFUSED: no image $IMG"; FAILS=$((FAILS+1)); }
# the banked picture: 12 legs, exactly fpc green=0 failed_checks=1
NG=$(grep -cE " green=1 failed_checks=0$" "$BANK/_battery/leg_verdicts.txt" 2>/dev/null || true)
[ "${NG:-0}" = 11 ] || { echo "R304_REFUSED: banked green count ${NG:-0} != 11 (the picture changed -- re-derive, never override)"; FAILS=$((FAILS+1)); }
grep -qE " fpc green=0 failed_checks=1$" "$BANK/_battery/leg_verdicts.txt" 2>/dev/null \
  || { echo "R304_REFUSED: the banked fpc verdict is not the single-check RED form"; FAILS=$((FAILS+1)); }
# the banked RED line: exactly the single-clause t1 form
FL=$(grep -m1 "^LONGRETURN: FAIL" "$BANK/fpc/longreturn_summary.txt" 2>/dev/null || true)
[ "$FL" = "LONGRETURN: FAIL code: garble flags [['REP-LOOP']]" ] \
  || { echo "R304_REFUSED: the banked FAIL line is not the single t1 REP-LOOP form: [$FL]"; FAILS=$((FAILS+1)); }
# the census bank's evidence files (both postures' JSONs + the ctrl flagged draws)
for f in fpc/census_fpc.json ctrl/census_ctrl.json ctrl/t1s7003.raw ctrl/t1s7009.raw; do
  [ -f "$CENSUS/$f" ] || { echo "R304_REFUSED: census bank missing $CENSUS/$f"; FAILS=$((FAILS+1)); }
done
[ "$FAILS" = 0 ] || { echo "R304_END rc=1 cert_cut=BLOCKED (refuse stack -- the RED stands)"; exit 1; }
echo "R304_REFUSE_STACK_OK (battery + census + amended gate + picture + image)"

# ---- extract the amended python from the gate (the r283 law: ONE home)
L=$(grep -n 'python3 - "\$1" > longreturn_summary.txt' "$GATE" | head -1 | cut -d: -f1)
[ -n "$L" ] || { echo "R304_REFUSED: the longreturn heredoc anchor is not in $GATE"; echo "R304_END rc=1 cert_cut=BLOCKED"; exit 1; }
awk -v s="$L" 'NR>s && /^PYEOF$/{exit} NR>s' "$GATE" > "$PY"
${R304_PY:-python3} -c "import ast,sys; ast.parse(open(sys.argv[1]).read()); print('R304_AST_OK extracted_lines=%d' % len(open(sys.argv[1]).readlines()))" "$PY" \
  || { echo "R304_REFUSED: the extracted python does not parse"; echo "R304_END rc=1 cert_cut=BLOCKED"; exit 1; }

# the fpc faces the extracted python reads (copied out of the bank; the
# bank itself is never written)
mkdir -p "$OUT/fpc_replay" "$OUT/fpc_negative"
for d in fpc_replay fpc_negative; do
  cp "$BANK"/fpc/longprobe_c32fpc*.json "$OUT/$d/"
  cp "$BANK"/fpc/leg_env.txt "$BANK"/fpc/markers.txt "$BANK"/fpc/garbage.out \
     "$BANK"/fpc/probe.out "$BANK"/fpc/kernel_faults.txt "$OUT/$d/" 2>/dev/null
done

# ---- 1. the positive replay (census evidence present)
( cd "$OUT/fpc_replay" && R303_BANK="$CENSUS" "${R304_PY:-python3}" - c32fpc < "$PY" > longreturn_summary.txt 2>&1 ) || true
echo "--- positive replay (R303_BANK=$CENSUS):"
cat "$OUT/fpc_replay/longreturn_summary.txt"
POS=1
grep -q "T1_GARBLE_DISPOSITION: KNOWN-CLASS" "$OUT/fpc_replay/longreturn_summary.txt" || { echo "R304_POS_NO_DISPOSITION"; POS=0; }
grep -q "^LONGRETURN: PASS$" "$OUT/fpc_replay/longreturn_summary.txt" || { echo "R304_POS_NOT_PASS"; POS=0; }
grep -q "^T1_SEED: PASS$" "$OUT/fpc_replay/longreturn_summary.txt" || { echo "R304_POS_T1_SEED"; POS=0; }
# oracle: every banked line byte-matches except the FAIL line the
# disposition replaces -- and that line is GONE (never a silent pass)
ORA=1
while IFS= read -r line; do
  [ -z "$line" ] && continue
  if [ "$line" = "$FL" ]; then
    grep -qxF "$line" "$OUT/fpc_replay/longreturn_summary.txt" \
      && { echo "R304_ORACLE: the FAIL line still present (no disposition happened)"; ORA=0; }
  else
    grep -qxF "$line" "$OUT/fpc_replay/longreturn_summary.txt" \
      || { echo "R304_ORACLE_DRIFT: [$line]"; ORA=0; }
  fi
done < "$BANK/fpc/longreturn_summary.txt"
echo "R304_POSITIVE disposition=$POS oracle=$ORA"
[ "$POS" = 1 ] && [ "$ORA" = 1 ] || { echo "R304_END rc=1 cert_cut=BLOCKED (the amended replay does not disposition cleanly)"; exit 1; }

# ---- 2. the negative control (census evidence pointed away): the
# amended rule MUST reproduce every banked RED line byte-exact (plus
# its REFUSED diagnosis line -- fail-loud, never a silent pass)
( cd "$OUT/fpc_negative" && R303_BANK=/nonexistent.r304-negative-control "${R304_PY:-python3}" - c32fpc < "$PY" > longreturn_summary.txt 2>&1 ) || true
echo "--- negative control (census bank pointed away):"
grep -E "T1_GARBLE_DISPOSITION|^LONGRETURN" "$OUT/fpc_negative/longreturn_summary.txt" || true
NEGC=1
while IFS= read -r line; do
  [ -z "$line" ] && continue
  grep -qxF "$line" "$OUT/fpc_negative/longreturn_summary.txt" \
    || { echo "R304_NEGATIVE_DRIFT: [$line]"; NEGC=0; }
done < "$BANK/fpc/longreturn_summary.txt"
grep -q "T1_GARBLE_DISPOSITION: REFUSED" "$OUT/fpc_negative/longreturn_summary.txt" \
  || { echo "R304_NEGATIVE_NO_REFUSED_LINE (the refusal must be loud)"; NEGC=0; }
if [ "$NEGC" = 1 ]; then
  echo "R304_NEGATIVE_CONTROL: every banked RED line byte-matches + the REFUSED diagnosis (missing evidence keeps the original RED)"
else
  echo "R304_END rc=1 cert_cut=BLOCKED (negative-control drift)"; exit 1
fi

# ---- 3. disposition legality: the RED was EXACTLY the one t1-garble
# check (verdict failed_checks=1 proven by the refuse stack + the
# single-clause FAIL line proven there; the amended replay turns the
# longreturn face green with the T0 path untouched)

# ---- 4. states + the law-pinned precondition
FPC_DISP=1  # earned: refuse stack + positive + oracle + negative control
state_of() {  # banked state; fpc overridden by the EARNED disposition
  local leg=$1 line
  if [ "$leg" = fpc ] && [ "$FPC_DISP" = 1 ]; then echo GREEN; return; fi
  line=$(grep -E " $leg green=[01] failed_checks=[0-9]+$" "$BANK/_battery/leg_verdicts.txt" 2>/dev/null | tail -1)
  case $line in
    *" green=1 "*) echo GREEN ;;
    *" green=0 "*) echo RED ;;
    *) echo NOT-RUN ;;
  esac
}
PRE_OK=1; REQ=""; REST=""
for l in m8g m4g mkg lmc; do REQ="$REQ $l:$(state_of $l)"; done
for l in gref g0 compare ctrl m8q m4q mkq fpc; do REST="$REST $l:$(state_of $l)"; done
for l in m8g m4g mkg lmc gref g0 compare ctrl m8q m4q mkq fpc; do
  [ "$(state_of $l)" = GREEN ] || PRE_OK=0
done
echo "R304_AMENDMENT fpc_t1_garble=KNOWN-CLASS (r303 census $CENSUS; amended gate $GATE; PR #262 evidence)"
echo "R264_CERT_PRECONDITION gemma_mx+lmcache=[$REQ ] rest=[$REST ] gate_fail=0 -> $([ "$PRE_OK" = 1 ] && echo CERT_CUT_ALLOWED || echo CERT_CUT_BLOCKED)"

cd "$OUT"
find . -type f -exec sha256sum {} \; > SHA256SUMS 2>/dev/null || true
RC=0; [ "$PRE_OK" = 1 ] || RC=1
echo "R304_END rc=$RC cert_cut=$([ "$PRE_OK" = 1 ] && echo ALLOWED || echo BLOCKED) $(date -u +%Y-%m-%dT%H:%M:%SZ) bank=$OUT (evidence: positive + negative-control replays + the recomputed precondition)"
exit $RC
