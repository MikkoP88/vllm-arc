# r349 — the invocation cross-pin (the last one-call kill closed)

VERDICT: GREEN — probed, found real, closed, controls-proven,
gate-clean.

The always-loop question after r348: who watches the WATCHER's own
invocation? r348 proved a dropped law call is a silent green — for the
other three laws. But r348's own invocation is the one call r348 cannot
watch: its check_currency sha pin is only evaluated when r348 runs.
The discovery probe (run at the r348-landed tree, byte-restored
immediately after) commented the r348 wiring block out of
check_currency and ran the full gate: RC 0 — the keystone
silent-defeat scenario alive for exactly one invocation, r348's own.
A watcher invoked by the gate cannot catch its own invocation's
removal; structurally, the only possible watchers are the other
gate-invoked laws.

- Date: 2026-12-04
- Phase: P6.52 (docs/gates quality); operative phase F (the deep-truth
  sweep)
- Files changed: the three gate-invoked law tools (r342/r346/r347 each
  gain FROZEN_GATE + the verify check + the --freeze emission) + the
  r348 docstring extension + its re-freeze over the three moved pins +
  this bank + the follower records. Zero docs/reports bytes; the only
  history-corpus bytes that changed are the legitimate living-set
  re-tells of this increment's own close-out (proven by the r347
  --diff, below).

## The law

The cross-pin: every gate-invoked law now holds the gate's own bytes.
r342/r346/r347 each freeze sha256(tools/check_currency.sh) in
FROZEN_GATE, verified in their own gate paths (a drift fires
"cross-pin (r349): check_currency.sh bytes drifted", named per tool),
re-frozen through their own --freeze (the emission now carries the
block). The survivor enumeration makes the closure total: removing
ANY subset of the four invocations short of all four leaves at least
one live law, and every live law now pins check_currency (r348 via
FROZEN_TOOLS; r342/r346/r347 via FROZEN_GATE) — each removal case fires
on the changed gate bytes. The one silent state left is silencing ALL
FOUR calls (or deleting the gate): the absolute floor, the same tamper
model as r348's self-exclusion — a change that size is a git-visible
rewrite of the gate itself, disclosed as the boundary and proven live
(C5). The legitimate-move set is named in each tool's FROZEN_GATE
comment and in r348's docstring: at every new law wiring (a
check_currency edit) all three cross-pinned laws re-freeze, then r348.

## The census

[SEE census.txt: the discovery probe transcript — the tampered state,
the full-gate output at RC 0 with the r348 block commented out, the
byte-exact restore proof (sha256 == the HEAD copy), and the survivor
enumeration; plus the captured close-out --diff of the r347 living set.]

## The seven controls (controls.txt — live, machine-captured)

Seven controls = eight gate runs (C6 is the two-run
partial-refreeze discriminator). Every tamper verified ON DISK before
its gate run, FULL gate output captured per run, every restore
sha-verified byte-exact (try/finally), clean-state re-proof after the
battery, and every tampered file re-verified against its
battery-entry snapshot.

- C1 the discovery probe itself, now on the tree WITH the cross-pins:
  the r348 call commented out -> the FULL GATE FAILS with the three
  cross-pins co-firing on the same changed bytes and r348 absent,
  FIRED-OK.
- C2 the r348 call DELETED (bytes gone) -> the same triple co-fire,
  FIRED-OK.
- C3 a FROZEN_GATE pin itself tampered (bogus sha inside r342) ->
  exactly ONE cross-pin fires (the false-positive direction) while
  r348's tool-bytes drift co-fires on r342's own bytes and r346/r347
  stay clean, FIRED-OK.
- C4 the scoping silence: a DIFFERENT standing tool edited
  (validate_docs.py, pinned by r348 only) -> r348's sha arm fires,
  the three cross-pins stay SILENT — each law on its own bytes, no
  over-watch, FIRED-OK.
- C5 the disclosed floor: ALL FOUR invocations commented out -> the
  full gate GREEN with every law line absent. The one silent state,
  proven live; only git watches a full-gate silencing.
- C6 the partial-refreeze discriminator (2 runs): with the r348 call
  commented, ONLY r342 re-frozen at the tampered gate -> r342 goes
  clean while r346/r347 still fire (per-law independence); then the
  gate restored under the tampered-state pin -> r342's cross-pin
  fires AGAIN (the pin tracks LIVE bytes, not freeze-time state) with
  r348's drift co-firing. Both runs FIRED-OK.
- C7 r348's own bytes tampered with the wiring intact -> the full gate
  GREEN: the r348 self-exclusion boundary unchanged at the r349 tree.

R349_CONTROLS_OK: 8 runs / 0 miss / 0 restore-bad, ALL FIRST-RUN,
zero battery revisions.

## The close-out living-set re-splice (the r347 law exercised at
landing)

The records re-tells moved exactly the set the r347 law names: the
--diff named EXACTLY the Standing-state block + the three ledger table
blocks — one "pin changed: sha" each, zero added, zero gone, no other
pin moved. The r349 bullet itself adds NO pin: it is figure-free
(integer counts only, outside the DEC/INT_UNIT census net, the
r347/r348 landings' own case), proven mechanically by the captured
--diff. The re-splice proved byte-stable (the spliced dict == the
current --freeze emission, the fixed point) and the --diff is clean at
the re-spliced tree. [SEE census.txt tail: the captured transcript.]

## The chained re-freeze

The r347 living-set re-splice moved r347's bytes and the bankchain's
r342 re-freeze (247 -> 248 manifest pins — this bank's own SHA256SUMS
pin, +1 exactly, every other block byte-identical) moves r342's, so
the chain RE-FREEZES r348 itself: the FROZEN_TOOLS delta must be
exactly the two named pins (r342 + r347; r346 untouched at this
close-out), FROZEN_WIRING byte-identical, the --freeze fixed point
proven, --diff clean at the final tree, and the r342 verifier clean
at 248 SUMS files (the standing convention: this bank's manifest pin
is cut after the instruments capture — the verifier's clean run is
the bankchain's R349_BANKCHAIN_OK proof).

## Honest harness-defect and bank-scrub records

The first three in the Temp harnesses, never in the landed tools —
the three law tools and the r348 re-freeze all ran first-run:

1. The fixed-point script's missing --freeze argv: the first run
   captured each tool's GATE output as the "emission" and the block
   comparisons FAILED on the wrong stream — found by its own
   first-run LOUD fail, fixed, re-run green.
2. The CRLF normalization (the r346 encoding-pair class in a new
   form): r342 does not reconfigure stdout (r346/r347 do), so its
   piped --freeze emission carries CRLF where the repo file is LF —
   the second run's block parses all failed on line endings; fixed
   with a normalize-before-compare and re-run green.
3. The splice boundary defect: the re-freeze script's first cut
   computed the tail slice one byte short (+1 instead of +2), leaving
   the closing brace in the tail and doubling the delimiters
   (}} / ]]) — caught by the SyntaxError on the same run's --diff
   step, repaired byte-exact, the arithmetic fixed to the +2 form, and
   the re-run proven idempotent (the re-splice of an
   already-re-frozen file is a byte no-op).
4. The bank-time identity scrub: the first instruments.txt capture
   carried the Windows user path (an identity byte class) inside the
   fixed-point leg's echo line — caught by the bank-time leak_sweep
   (RC 1, the sweep firing exactly as the leak-sweep-before-add law
   demands), scrubbed byte-exactly at that one line (the line now
   self-discloses the scrub), the two re-frozen tools restored from
   their pre-chain Temp snapshots, and the FULL bankchain re-run
   first-run at the scrubbed bank (R349_BANKCHAIN_OK re-proven; the
   manifest pin re-pointed at the re-cut SUMS) — the sweep then RC 0
   pre-add and RC 0 post-add.

## No docs/reports corpus bytes; no law-10 oracle legs

No generator was touched (docs/reports untouched byte-for-byte), so
no oracle legs. The history-corpus bytes that changed are the
legitimate living-set re-tells of this close-out (the r349 bullet —
figure-free, the r347/r348 case — plus the standing state + the three
ledger rows), proven by the r347 --diff. check_currency itself is
NOT edited at r349 (no new invocation — the law lives in the three
existing tools), so the FROZEN_GATE shas carry the r348-landing gate
bytes and the r310 evidence-count law reads the bank only once the
bankchain has cut it.

## Records re-told

- CHANGELOG: the r349 bullet after the r348 bullet; the P6.52 heading
  span r308-r348 -> r308-r349; the Standing-state extension appended.
- docs/history/STATUS_HISTORY.md row 66 + MIGRATION_HISTORY.md row
  41 + TESTING_HISTORY.md row 52: r349 clauses + this bank path
  (paren-balance 0; the living-set re-freeze covers these rows).
- Both evidence-count claim sites re-told: 330 evidence dirs / 301
  VERDICTs of record (README.md + docs/TESTING-arc.md —
  check_currency derives them from the tree, 330/301 verified at the
  final gate).
- r347 re-spliced at the re-told tree; r348 re-frozen over the moved
  r342/r346/r347 pins and its legitimate-move docstring extended
  with the cross-pin class.

## Gates (at the final tree)

check_currency RC 0 (clean rel/v0.30.0-b70-cert32, carrying the
r342/r346/r347/r348 laws with the cross-pins live); validate_docs 0
errors / 0 advisories; leak_sweep clean at bank-time and post-add;
ruff clean on the three touched tools (already inside the per-file
E501 ignores) and on r348; bash -n clean on the gate; r293
R293_TRUTHCHECK_OK 16 reports; r318 12/12; r319 TOTAL_KINDS=3; r342
clean (247 SUMS files at the instruments capture, 248 after the
bankchain); r346 clean (41 docs / 264 blocks); r347 clean at the
re-spliced tree (6 docs / 84 blocks); r348 clean (4 wiring entries /
10 tool files, re-frozen over the moved pins) — instruments.txt holds
the captured runs (at the r349-landed tree, pre-records-re-tell: every
standing law reads a corpus this increment has not yet re-told, and
the chained re-freeze moves the r342/r347 pins inside r348 after that
capture; the final-tree proof is the full gate); the r342 verifier's
clean run at 248 SUMS files is the bankchain's R349_BANKCHAIN_OK
proof.
