# r350 — the results-corpus residue freeze (every tracked byte under
# results/ watched)

VERDICT: GREEN — censused, closed, controls-proven, gate-clean.

The always-loop question after r349: the watchers are watched and the
invocation set is cross-pinned — but every law of that edifice watches
CLAIMS (docs, ledgers, registries) and TOOLS. Who watches the BANKED
CORPUS ITSELF, the evidence layer every one of those laws derives
from? The r342 manifest layer proved every LISTED line and every
manifest's own bytes — nothing demanded the SUMS be the WHOLE bank, and
nothing at all watched the bytes no manifest ever listed. Before this
increment the answer, measured: 4371 tracked bytes under results/ rode
the evidence currency unverified.

- Date: 2026-12-04
- Phase: P6.52 (docs/gates quality); operative phase F (the deep-truth
  sweep)
- Files changed: tools/ar/r342_bank_digests.py (the residue-law
  extension of the bank-digest law itself: the two new frozen blocks +
  the census/gate/freeze arms; no other tool — the law lands inside a
  tool check_currency already invokes) + tools/check_currency.sh (the
  close-out r329 span-form repair, disclosed below: the law's two
  piped grep -q forms replaced with here-strings, taken through the
  full r349 cross-pin re-freeze chain) + this bank + the follower
  records. Zero docs/reports bytes; the only history-corpus bytes
  that changed are the legitimate living-set re-tells of this
  increment's own close-out (proven by the r347 --diff, below).

## The discovery (five census revisions — census.txt)

The census ran five revisions, each defect found by its own first-run
LOUD fail and each revision's derivation carried into the next:

1. v1 (the flag-0 enumeration): every flag-0 bank and its unlisted
   files — the first cut of the question, scoped to the manifests the
   completeness law does not cover. 88 convention-era flag-0 banks
   named.
2. v2 (the union coverage): covered iff SOME pinned SUMS lists the
   file — the first run was VACUOUS (12844 of 12844 uncovered, zero
   covered): the pin-dir keys were built with os.sep backslashes while
   the rel paths were forward slashes — the r348 OS-separator class in
   a new form; fixed with the replace and re-run green (12552 tracked /
   4698 uncovered: 7 redacted companions, 2600 pre-convention, 2091
   hole).
3. v3 (the three-mechanism coverage): covered = listed OR itself a
   pinned manifest — but the C-class prefix matching stole files under
   PINNED sub-banks of unpinned parents (the p635-telemetry lesson:
   C=1393 over-counted).
4. v4 (the B/C/D/E law form): the ancestry-ordered classification
   (pinned-ancestry takes precedence over C), giving the four-class
   taxonomy with the B-parity design decision for the C class — but
   its raw-name coverage matcher over-counted the residue by 81 files.
5. v5 (the law's own resolution semantics): the discovery scripts
   compare RAW SUMS names; the gate resolves every line through the
   anchor candidates (the early-cut bare-name forms — a SUMS line
   "*build_r199b.log" whose file lives at logs/build_r199b.log is
   listed and digest-verified every gate run). The law derives
   coverage through the tool's own census(), the only form whose
   coverage claim equals what law 1 actually verifies: uncovered
   4452 -> 4371, E 583 -> 502, residue pins 647 -> 566, VERDICTs of
   record 46 -> 40, companion manifests 32 -> 31. The 81 over-counted
   files sit in 8 banks (the r199b-loadpath / r212-era / r229 / r336
   early-cut forms). v2/v3/v4 re-captured byte-identical at the
   bank-time tree (the re-capture is in census.txt); the v1
   pre-splice capture had been SIGPIPE-truncated mid-line (the
   head-in-pipe law) and is superseded by the complete bank-time
   capture.

## The four classes (the taxonomy, census.txt v5)

- B (2600): under the 102 pre-convention VERDICT banks — set-pinned
  (PRE_CONVENTION), digest-less BY DESIGN, the disclosed class; r342's
  law 4 already equality-checks the set.
- C (1205, under 24 dirs): the unpinned pre-convention non-VERDICT
  working dirs — pinned below as a frozen DIR SET, B-parity:
  membership without digests (working scratch ranks below the VERDICT
  class it mirrors); a new dir, a vanished dir, or a VERDICT planted
  under one all fire.
- D (64): the results/-root REDACTION-*.md notes — the law-8 record
  series; before r350 NOTHING watched a single one of these bytes.
- E (502): the open class — uncovered bytes under pinned-manifest
  banks, including 40 VERDICTs of record and 31 companion manifests:
  the manifest layer proved every LISTED line and the manifest's own
  bytes, but nothing demanded the SUMS be the WHOLE bank for flag-0
  manifests, and these banks predate the born-complete discipline. A
  tampered verdict of record or a tampered companion rode silently.

## The law (inside r342 — no new wiring)

FROZEN_RESIDUE pins every D+E file by digest (566 per-file pins,
path|sha256, sorted, derived from the tree through the tool's own
--freeze — never spliced from any discovery scratch). The gate arms:
every uncovered non-exempt tracked byte must be a pinned residue file
(no-growth: a new bank must be born complete — the banking chain
already cuts flag-1 manifests — or the byte consciously re-frozen);
every pinned residue file must still exist and digest to its pin
(drift fires RESIDUE DRIFT named per file; vanish fires named).
FROZEN_NONVERDICT_PRE pins the 24-dir working set, equality-checked
both directions against the mechanical derivation (a top-level
results/ dir holding tracked files, no manifest at the top, dated
pre-convention, no VERDICT.md anywhere under it). Coverage is the
census-derived union: listed by ANY on-disk manifest resolution, or
itself a manifest file (its bytes belong to the manifest layer; an
unpinned manifest fires law 5 — no silent hole). The --freeze
emission of both blocks is fixed-point proven: all seven blocks
byte-identical on re-emission, FROZEN_GATE unchanged (no
check_currency edit — the cross-pins hold). The clean-line now
carries "566 residue files pinned / 24 working dirs". Banks are
immutable: every pin lives in the tool; no bank byte was edited to
make anything verify (the classified-exception classes stay
untouched).

## The nine controls (controls.txt — live, machine-captured)

Nine controls = nine gate runs, rev-2 ALL GREEN. Every tamper
verified ON DISK before its gate run, full gate output captured per
run, every restore sha-verified byte-exact (try/finally), clean-state
re-proof last, the battery baseline (git status) re-checked after
every control:

- C1 the residue VERDICT-of-record tamper (cert24-gate VERDICT.md) ->
  RESIDUE DRIFT naming the file, FIRED-OK.
- C2 the D-class REDACTION root-note tamper (REDACTION-2026-10-31.md)
  -> the same sha arm on the root-note class, FIRED-OK.
- C3 the residue companion deleted (p635-telemetry's
  cert23/SHA256SUMS.redacted) -> "pinned residue file vanished",
  FIRED-OK.
- C4 the new uncovered tracked byte (scratch file staged into the
  index, the realistic landing-time scenario) -> NEW UNCOVERED
  TRACKED BYTE naming it, FIRED-OK.
- C5 the new pre-convention working dir (staged scratch under a
  pre-convention-dated dir) -> set-grown AND no-growth co-firing on
  the same tamper, FIRED-OK.
- C6 the VERDICT planted under a frozen working dir -> the gone arm
  naming the dir PLUS the law-4 pre-convention co-fire (a root
  VERDICT.md makes the dir a pre-convention VERDICT bank in law 4's
  derivation too — two laws, one tamper, each on its own derivation),
  FIRED-OK.
- C7 the scoping silence: a LISTED covered file tampered (the r349
  bank's own VERDICT) -> the manifest layer fires NEW DIGEST MISMATCH
  while EVERY r350 arm stays silent — each law on its own bytes,
  FIRED-OK.
- C8 the disclosed membership boundary: a new tracked byte under a
  frozen working dir keeps the FULL gate GREEN — the B-parity design
  (membership without digests) proven live, FIRED-OK.
- C9 the clean-state re-proof: RC 0 with the residue line.

## Honest battery-revision records

Two rev-1 defects, both HARNESS-side, caught by the battery's own
laws before any false green; the tool fired correctly in every run
that ran (7/9 PASS at rev-1):

1. C4's tamper closure omitted its git-add line, so the scratch file
   was written but never staged — the tamper-verify law refused the
   control (TAMPER-VERIFY-BAD) and NO gate ran on an unlanded tamper;
   fixed, the control ran green at rev-2.
2. C6's expectation demanded exactly 1 fail where the planted-VERDICT
   tamper legitimately fires TWO laws (the r350 gone arm + law 4's
   pre-convention-set grown arm — the co-fire class, the r345-C8
   capture-expectation class in a new form); the tool fired both
   correctly at rev-1; the expectation was corrected to require both
   fires.

The seven controls that ran at rev-1 fired identically at rev-2; C4
ran at rev-2 only (rev-1 refused it before the gate); C6's tool
behavior was identical in both revisions (2 fails both times).

## The pre-bankchain conscious re-freeze (disclosed)

r348's FROZEN_TOOLS pins r342's and r347's bytes; both moved at this
close-out (r342 extended by this law; r347 re-spliced over the
records re-tell). The chain re-freezes r348 over every moved pin at
every bank landing — this close-out ran that re-freeze in THREE
stages, all conscious and all proven: the pre-bankchain stage
(absorbing the r342 extension + the r347 re-splice, so the
instruments capture below runs every leg green at its capture tree),
the span-fix cross-pin stage (absorbing the r329 gate repair's four
moved pins — r342/r346/r347 re-frozen over the new FROZEN_GATE, then
r348 over all four, delta == exactly the named set), and the
bankchain's own chained step (absorbing the r342 manifest-pin move).
The r348 --diff is clean after every stage and the bankchain proves
the FROZEN_TOOLS delta of its own window == exactly the r342 pin
(r346's named absence; r347's moves absorbed before the chain's
pre-snapshot).

## The close-out living-set re-splice (the r347 law exercised at
landing)

The records re-tells moved exactly the set the r347 law names: the
--diff names EXACTLY the Standing-state block + the three ledger
table blocks — one "pin changed: sha" each, zero added, zero gone
(the r350 bullet is figure-free: integer counts only, outside the
DEC/INT_UNIT census net, the r347/r348/r349 landings' own case).
[SEE census.txt tail: the captured transcript.]

## The bankchain

The bank is BORN COMPLETE (every file under it listed in its own
SHA256SUMS), so it adds NO residue pin: FROZEN_RESIDUE and
FROZEN_NONVERDICT_PRE are byte-identical through the chain — the
no-growth law's own discipline exercised live at its own landing.
FROZEN_SUMS grew exactly +1 at the first chain run (248 -> 249, this
bank's manifest pin, complete flag 1, the pin == sha(current
SHA256SUMS)); the bank's bytes then gained the close-out records (the
rev-3 controls transcript, the VERDICT gate-defect section, the
instruments re-capture at the post-span-fix tree), so the chain
RE-RAN over the final bytes: the manifest pin re-points (count
stable at 249, still complete flag 1, still == sha(current
SHA256SUMS)), every other r342 block byte-identical including
FROZEN_GATE (already re-frozen over the repaired gate before the
chain), the changed_files / SHA256SUMS two-pass fixed point
re-proven, the chained r348 re-freeze delta == exactly the r342 pin,
and the verifier clean at 249 SUMS files (the standing convention:
this bank's manifest pin is cut after the instruments capture — the
verifier's clean run is the R350_BANKCHAIN_OK proof).

## The close-out gate-defect record (the r329 pipefail/SIGPIPE span form)

The first full-gate run at the close-out returned RC 1 with exactly
one HIT: "CHANGELOG.md: phase P6.52 entry does not carry the ledger's
max increment r350" — while the section visibly carried r350. The
bisection: span_max and cl_head derived clean, the section bytes
hexdumped clean ASCII, and a byte-exact standalone repro of the
pipeline ran CLEAN — the discriminator was the gate's own
`set -o pipefail`. The mechanism, then proven deterministically:
`grep -qF` exits at the FIRST match (the section heading's own
"r350", the very first line of the extracted section), printf then
takes SIGPIPE on the ~68KB unread remainder, and pipefail surfaces
printf's 141 as the pipeline status — `if !` reads it as "no match".
The section crossed the 64KiB pipe buffer AT THIS INCREMENT
(span_bytes 68,860; ~63.6KiB at r349), which is why the law ran
clean from its r329 landing through r349 and false-fired for the
first time now: OLD_FORM_RC=141 vs NEW_FORM_RC=0 on the same bytes
(C10a).

The fix: both arms of the r329 span law (the CHANGELOG section check
and the two archive-row checks) now feed grep a here-string — a
fully-written temp file, no pipe, no SIGPIPE, grep's own status. The
archive arm fixed before it outgrows the buffer too (the STATUS
ledger row is already ~55KiB and grows every increment). No
invocation, wiring, or law set changed — FROZEN_WIRING byte-identical
through the whole chain.

Because the gate bytes moved, the r349 cross-pin convention ran live
at a non-wiring gate edit: r342/r346/r347 each re-frozen over the new
FROZEN_GATE (each edit exactly one line, each --freeze fixed point
byte-identical, each own gate clean — which proves every OTHER
embedded block matches the live derivation), then r348 re-frozen
over the four moved pins (delta == exactly r342 + r346 + r347 +
check_currency, FROZEN_WIRING byte-identical, --diff clean), then
the full gate RC 0 at the re-frozen tree.

Five controls (controls.txt rev-3, ALL GREEN, 0 restore-bad):
C10a the mechanism pair (141 vs 0, span_bytes 68,860 > 65,536); C10b
the pre-fix gate bytes (the Temp snapshot, sha == the landed pin
7d781888...) run at the FIXED tree -> RC 1 with EXACTLY the one span
HIT — the defect live-proven at the tree the fixed gate passes
clean; C11 the CHANGELOG-arm drift-catch (every r350 -> r351 in the
section, 7 replacements, verified on disk) -> the fixed form fires
the span HIT with exactly the predicted r347 standing-state co-fire
(block 5 DRIFT on its own bytes); C12 the archive-arm drift-catch
(the TESTING_HISTORY row, 3 replacements) -> the archive HIT with
exactly the predicted r347 table co-fire; C13 the clean-state
re-proof RC 0. Every tamper verified on disk before its gate run,
full gate output captured per run, every restore sha-verified
byte-exact (try/finally).

One honest harness-defect record: C10a's first-cut probe printed
"span_bytes=%s" — a printf format double-escape (`%%s`) in the
harness's own probe line, so the byte-count assertion MISSED while
both mechanism RCs captured correctly; caught by the battery's own
expectation, fixed in the probe, rev-3 re-run ALL GREEN (the
harness-side class, never in the landed tools).

## No docs/reports corpus bytes; no law-10 oracle legs

No generator was touched (docs/reports untouched byte-for-byte), so
no oracle legs. The history-corpus bytes that changed are the
legitimate living-set re-tells of this close-out, proven by the r347
--diff. The r350 law itself needed no new invocation (it lives
inside r342 — FROZEN_WIRING byte-identical through the whole
close-out), but the close-out DID repair the r329 span form inside
check_currency (disclosed above) — taken through the full r349
cross-pin re-freeze chain, so every FROZEN_GATE pin and the r348
pins carry the repaired bytes and the cross-pins hold at the final
tree.

## Records re-told

- CHANGELOG: the r350 bullet after the r349 bullet; the P6.52 heading
  span r308-r349 -> r308-r350; the Standing-state extension appended.
- docs/history/STATUS_HISTORY.md row 66 + MIGRATION_HISTORY.md row
  41 + TESTING_HISTORY.md row 52: r350 clauses + this bank path
  (paren-balance 0; the living-set re-freeze covers these rows).
- Both evidence-count claim sites re-told: 331 evidence dirs / 302
  VERDICTs of record (README.md + docs/TESTING-arc.md —
  check_currency derives them from the tree, verified at the final
  gate).

## Gates (at the final tree)

check_currency RC 0 (clean rel/v0.30.0-b70-cert32, carrying the
extended r342 law live and the repaired r329 span form — both arms
here-string fed, the close-out defect record above); validate_docs
0 errors / 0 advisories; leak_sweep clean at bank-time and post-add;
ruff clean on the extended r342 (already inside the per-file E501
ignores); r293 R293_TRUTHCHECK_OK 16 reports; r318 12/12; r319
TOTAL_KINDS=3; r346 clean (41 docs / 264 blocks); r347 clean at the
re-spliced tree (6 docs / 84 blocks); r348 clean re-frozen through
all three close-out stages (4 wiring entries / 10 tool files); the
r350 fixed point (all seven r342 blocks byte-identical on
re-emission) — instruments.txt holds the captured runs at the
post-span-fix, post-cross-pin tree, the r342 bank-digest verifier
NOT re-run there by design (the r345 convention: this bank's own
manifest pin is cut by the bankchain after the capture — the
verifier's clean run at 249 SUMS files with the residue line live is
the bankchain's R350_BANKCHAIN_OK proof; the chained re-freeze moves
the r342 pin inside r348 after the capture; the final-tree proof is
the full gate).
