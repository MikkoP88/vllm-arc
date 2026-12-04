# r351 — the pipefail/SIGPIPE class census corpus-wide

**Bank**: `results/2026-12-04-p652-r351-sigpipe-census/` (VERDICT +
census.txt + boundary_experiment.txt + controls.txt + instruments.txt
+ changed_files.txt + SHA256SUMS — born complete, the r350 no-growth
discipline)

**Phase**: P6.52 (the post-cert32 docs/gates close-out arc)

**Date**: 2026-12-04

## The always-loop question this increment answers

r350 fixed and censused the r329 span law's piped form IN THE GATE
only: the false HIT was proven, the here-string form landed at both
arms, and the close-out banked the defect. But the class the defect
belongs to — a piped EARLY-EXIT CONSUMER (grep -q / grep -m / head /
sed q) whose producer takes SIGPIPE 141 the moment the consumer
quits, surfaced by `set -o pipefail` and read as "no match" by
whatever consumes the pipeline's status — lives everywhere shell
bytes run under pipefail in this repo. The always-loop question after
r350: **who else carries the class?** The tracked shell universe is
670 `.sh` files (632 fork-owned, 38 upstream at base bd1a278); 586
carry pipefail headers; 1274 lines carry a piped early-exit consumer.
Before this increment NOTHING censused any of them — a latent 141 in
a rig gate false-fails a leg (or false-greens a battery) the day its
value crosses the pipe buffer. This increment is the mechanical
census of every one of those lines, the completed mechanism law, and
the honest disposition of every class.

## The census (five revisions — census.txt)

The instrument (`r351_scanner.py`, session-Temp, never landed — this
increment changes no tracked tool bytes) walked every tracked `.sh`
via `git ls-files`, split fork-owned vs upstream (the r346 boundary:
upstream bytes disclosed, never edited), joined backslash
continuations into logical lines (reported at the first physical
line), and classified every consumer line on the dimensions that
decide live-fire:

- **pipefail-effective shell** — the file's `set -` headers; a
  pipeline inside `bash -c '...'` / `docker run ... -c '...'` runs in
  the INNER default-options shell (outer pipefail does not cross the
  quote boundary) — single-quote parity at the consumer position,
  double-quoted spans stripped first.
- **consumed status** — `if/elif/while/until/!` prefixes, `|| exit`
  / `&& return` joins, or errexit (which consumes EVERY pipeline's
  status, value-capture assignments included).
- **producer size class** — BOUNDED (docker ps / ss / ls / md5sum /
  literal echo), STREAM (cat / tail / grep / find / docker logs /
  docker exec / python), or shell-VAR (echo/printf of a variable —
  the exact r350 form).

The five revisions, each defect found by its own first-run LOUD fail
or by the battery's own MISS (full history + every revision's class
table in census.txt):

1. **v1** — per-line, three classes (CONSUMED-STATUS 495 /
   VALUE-CAPTURE 129 / PIPEFAIL-ABSENT 37 / manual 613). First run
   died on dead scaffolding (a `re.search` missing its string
   argument) plus a docstring backslash SyntaxWarning.
2. **v2** — the producer-size + errexit dimensions: the six final
   classes born.
3. **v3** — the fork/upstream split + the single-file control mode;
   the universe header counted all 538 upstream files where the
   class universe is the 38 upstream `.sh`.
4. **v4** — the continuation-join + inner-shell single-quote parity
   (the v3 defect: the cert-build `VAR=$(docker run ... -c \` forms
   continued on the next physical line — a line-level scanner
   mis-classed them HAZARD-STREAM; the join promotes them to their
   true classes: inner shell → SAFE-NOPF, HAZARD-VAR 42 → 68,
   MANUAL 550 → 477). The row set froze here.
5. **v5** — prose only: the completed mechanism law in the header
   (found by the controls battery's C4 first-run MISS — below); every
   row byte-identical to v4 (md5 of the row region:
   `c25bd58cbbc0d4ea657c2ac88453ed55` both revisions; the full v4→v5
   diff is the 2→3-line header block, in census.txt).

**The final table (v5 = v4 rows):**

| class | fork | upstream | meaning |
|---|---|---|---|
| HAZARD-STREAM | 23 | 1 | pipefail + consumed + stream producer |
| HAZARD-VAR | 68 | 0 | pipefail + consumed + var producer (the r350 form) |
| FORM-BOUNDED | 467 | 0 | pipefail + consumed + bounded producer |
| SAFE-VALUE | 158 | 0 | no errexit + value-capture (discarded 141 cannot corrupt the value) |
| SAFE-NOPF | 69 | 7 | no pipefail in the effective shell (inner-shell isolation included) |
| MANUAL | 477 | 1 | line-level heuristics insufficient — dispositioned by class below |
| TOTAL | 1262 | 9 | |

## The completed mechanism (boundary_experiment.txt)

The r350 memory law stated the fire as "once the value exceeds the
64KiB pipe buffer". The controls battery's own first-run MISS forced
the completion: a synthetic single-line 70,006-byte value with the
needle at byte 0 returned **RC 0**, not 141 — and a 45-cell matrix
(sizes 40KB–400KB × needle at head/25%/50%/90%/tail) returned RC 0
at every cell. The missing dimension: **grep can only early-exit on
a COMPLETE LINE.** A single-line mega-value holds its match open
until EOF — grep reads everything, the producer finishes clean. The
consolidated boundary experiment (51 cells, every one proven as
predicted, deterministic):

- **shape A — single-line value, any size (40KB–400KB), needle
  anywhere: RC 0.** Immune at ANY size by line-completion.
- **shape B — multiline value, needle in the FIRST line, sizes
  68860/100000/200000/400000: RC 141.** Grep matches line 1 inside
  its first chunk and exits while the producer still holds >64KiB —
  the canonical r350 CHANGELOG form (needle in the heading, line 1
  of ~700, 68,860 bytes).
- **shape C — multiline value, needle in the FINAL line: RC 0.**
  Grep consumes everything before quitting — the tail-position DONE
  marker can never fire the class.

The completed law: the fire needs ALL FOUR — pipefail-effective
shell + consumed status + a match that COMPLETES A LINE before the
producer's final 64KiB. The memory law was refined the same day
(`grep-q-pipefail-sigpipe-false-hit`): the "how to apply" now warns
that the LIVE class is multiline values with an early-line needle, and
adds the repro lesson — when a synthetic repro won't fire the real
case, diff the VALUE SHAPE (line structure), not just the size.

## The dispositions (every class, honestly)

**HAZARD-STREAM (23 fork + 1 upstream).** Four in immutable results/
banks (p67_gate1.sh:52, p67_gate1d.sh:66, r98_quality.sh:282,
r108l_cert12_validate.sh:263): true form, but every producer is
match-volume-bounded (grep -o of a once-per-boot compilation_config
line; an md5sum of two files; a `grep -c` emitting one number) — and
banks are immutable, the r350 disclosed class. The cert-build/cert-
gate family (~14 sites: r263:250-253, r264_cert29_gate:240, r270:167,
r271_cert30_gate:264/268, r279:204, r280_cert31_gate:285/289,
r300_build_cert32:206, r301_cert32_gate:295/299) is the TRUE outer
form — `docker run ... -c 'cat IMAGE_MANIFEST' | grep -q
"^certNN_fork_sha=$FORK_SHA" || { echo; exit 1; }` under the
script's pipefail — the exact r350 shape, firing-SHAPED (multiline,
needle in an early line) but never firing-SIZED: IMAGE_MANIFEST is a
fork-controlled fixed-format file under 1KB that finishes writing
before grep reads. These are LIVE scripts (they run at every cert
cut) — the disposition is **disclosed bounded, with the watch
condition named**: if the manifest format ever grows past the pipe
buffer, the gates false-HIT; the manifest format is fork-owned and
stable across cert23–cert32, and this census is the record that
would explain the failure. r98_quality.sh:294 (dead tools/ar twin:
md5sum chain, bounded), r102_mxfp4_recon2.sh:9 (dead one-shot, false-
warn grade: `|| echo`), r175_build_cert25za.sh:23 (dead one-shot,
true form, bounded match volume — one `_V5_TUNE` block),
r256_pull.sh:52 + r267_pull.sh:78/80 (dead operational pulls,
`|| true`-guarded: the 141 is swallowed), r283_amended_verdict.sh:65
(dead one-shot; value-capture `grep -n ... | head -1 | cut` under -e,
match volume 1–2 lines), update-dockerfile-graph.sh:59 (`find | head
-1`, match volume one PNG). The one upstream row is the r346
boundary — disclosed, never edited.

**HAZARD-VAR (68 fork).** The r350 gate sites are FIXED (the only
live-fireable class instance ever found — landed at r350, proven by
C6 here: 2 here-string arms, 0 piped arms). The live pull/ship/trace
captures are immune by their own bytes (C5): every `$STATE` capture's
grep|cut pipe sits INSIDE the double-quoted remote command — the
remote shell runs default options with the `|| true` guard, and the
local `$( )` carries no pipe at all; `$BUILDOUT` is a single builder
report. The remainder are dead one-shots and banked scripts.

**FORM-BOUNDED (467).** docker ps / ss / ls / md5sum / literal-echo
producers: the 141 cannot occur at these sizes. Disclosed.

**SAFE-VALUE (158).** No errexit, value-capture: the assignment
takes the 141 as its own status and the script continues; the value
is the bytes the consumer emitted before anything SIGPIPEs —
uncorrupted. This is every one of the 9 remaining consumer rows in
tools/check_currency.sh (C6): `git tag -l | sort | tail -2 | head -1`,
the `tq_min`/`ar_min` `printf | head -1` band extracts, the
`cl_head` `grep -n | head -1 | cut` — all captures whose discarded
status cannot corrupt them.

**SAFE-NOPF (69 fork + 7 upstream).** No pipefail in the effective
shell — including every inner-shell pipeline (bash -c / docker run
-c), where the INNER shell's options govern.

**MANUAL (477 fork + 1 upstream).** The r348 one-shot-historical
class: the historical operational scripts (the results/ banks and
the superseded tools/ar legs) are git-watched provenance only —
out of scope BY DESIGN (the r348 disclosed boundary). The LIVE-tool
MANUAL rows were eyeballed: 57/58 in tools/ar are the dead p147_mxkv
family; the rest are bounded/dead as recorded above.

**The verdict: ZERO live-fireable sites.** No fix lands at this
increment — the only live-fireable instance of the class in the
corpus was the r350 gate itself, already fixed and control-proven.
The standing shell pair is clean (leak_sweep zero consumer rows;
check_currency's 9 rows all SAFE-VALUE). The true-form sites are
confined to immutable banks, dead one-shots, the bounded cert-gate
manifest family (watch condition named), and the upstream boundary.

**The standing-guard decision (no new wiring).** The census is a
one-shot class census; the corpus it measured is held where it
already was: the 10 standing tool bytes by r348's FROZEN_TOOLS
digests, the one-shot historical corpus by git (the r348 disclosed
boundary), and the class law itself by the refined memory law +
this bank. A standing re-census law would duplicate r348's watch at
the cost of a gate edit (the r349 cross-pin chain) and a re-census
at every push over 670 files — for zero new coverage. Future .sh
tools get the class law applied at write time; any new standing
gate wiring would re-open the question deliberately, through the
r348 growth-discipline arm.

## The controls (controls.txt — 12 green at rev 3, all local)

No gate tampering: this increment lands no tool bytes, so every
control proves the CENSUS INSTRUMENT and the CLASS MECHANISM, not a
gate law.

- **C1** scanner sensitivity: the exact r350 form (scratch file,
  never tracked) classifies HAZARD-VAR.
- **C2** producer-class discrimination: all four forms in one file
  classify FORM-BOUNDED / HAZARD-VAR / HAZARD-STREAM / SAFE-NOPF
  exactly.
- **C3** the continuation-join: the cert-build two-line form joins
  into ONE logical line classified inner (SAFE-NOPF) — the v3→v4
  defect class closed, proven on the exact byte form.
- **C4** the three-shape mechanism battery: multiline + needle in
  first line → 141; multiline + needle in last line → 0;
  single-line + needle at head → 0 (the r351 refinement) — every
  cell deterministic.
- **C5** the live pull/ship/trace captures: all four captures
  (r267/r264/r272 STATE, r274 BUILDOUT) proven immune by their own
  bytes — remote-guarded, filtered+cut, consumer-pipe-free locally.
- **C6** the standing-shell disposition: check_currency's 9 consumer
  rows all SAFE-VALUE (zero hazard rows), leak_sweep zero rows, and
  the r350 fix complete: 2 here-string arms, 0 piped arms.
- **C7** idempotence: the full-tree census re-run byte-identical.

## Honest defect records (all harness-side, never in landed bytes)

1. **The rev-1 C4 MISS that completed the law**: the first probe's
   synthetic single-line value returned RC 0 at every size — the
   battery refused to green a wrong mechanism. Two probe defects
   disclosed with it: the `$BIGneedle` variable-name trap (bash
   parsed `$BIGneedle`, unset → empty → the "tail" cell tested an
   empty string) and the missing line-completion dimension itself.
   The boundary experiment (45-cell matrix → consolidated 51-cell
   battery) is the record.
2. **The rev-1 C7 TypeError**: `rc1, _ = subprocess.run(...), 0`
   tuple confusion → subscripting a CompletedProcess. One line.
3. **The rev-1 C5 needle over-specification**: the property needle
   `|| true")` missed r272's `|| true" < /dev/null)` — the honest
   property is the guard's presence, re-asserted as `|| true`.
4. **The rev-1 C6 wrong assertion**: "zero consumer rows in the
   standing shells" was factually false — the gate carries 9
   SAFE-VALUE captures. Re-scoped to the true claim (zero HAZARD
   rows + the r350 arms).
5. **The first boundary matrix's broken multiline block**: a
   generated-bash syntax error (unbalanced paren) after the 45 good
   cells, plus pop/pop dead scaffolding in the generator — the block
   was superseded by the clean consolidated battery rather than
   patched.
6. **The census.txt assembler's index-aligned diff**: the first cut
   diffed v4 vs v5 line-by-index, so the one-line header growth
   cascaded ~600 false changed lines — the r347 cmd_diff insertion-
   cascade class re-committed at bank time and caught the same way
   (343KB → 117KB after the anchor-aligned prefix/suffix fix).

## The close-out living-set re-splice (the r347 law exercised)

This increment's records re-tells move exactly the set that
legitimately moves: the CHANGELOG standing-state pin, the three
ledger table pins, the heading-span pin (the heading carries the
r308–r351 figure tokens), the new r351 bullet block (figure-bearing —
it adds a pin), and — this increment only — no cert-table move (no
cert cut). The r347 `--diff` at the re-splice names exactly that set (exactly
the four living pins, each keeping kind+anchor with the sha moved —
proven live in the re-splice run); the re-freeze is byte-stable at
the fixed point.

## The bankchain (the r345 convention, unchanged)

No check_currency bytes move at this increment (no new law wiring),
so **the r349 cross-pin chain is NOT needed** — FROZEN_GATE in
r342/r346/r347 keeps pinning the unchanged gate sha
(`1914b99077cc6d504c7210d509c4a5aa94a2f07e2dc9cb9fc00a356b67935f0f`).
Two chain steps ran EARLY, before the instruments capture, so the
capture's own r347/r348 legs run green at an all-green tree: the r347
living-set re-splice above, then the r348 stage-1 re-freeze absorbing
the moved r347 pin (delta == exactly the one pin's old+new sha forms,
FROZEN_WIRING byte-identical). The chain that runs after:
instruments.txt lands FIRST (a covered file — the r345 convention:
the capture's bytes are inside the SUMS whose pin the fixed point
proves) → SUMS v1 over the six covered files → r342 pass 1 (this
bank's manifest pin, FROZEN_SUMS 249 → 250, +1 exactly) → r348
pass 1 (FROZEN_TOOLS absorbs ONLY the moved r342 pin — the r347 pin
already absorbed at stage 1) → changed_files v2 + SUMS v2 →
r342 pass 2 (pin re-points at the re-cut SUMS) → r348 pass 2 →
the fixed point byte-identical, FROZEN_WIRING byte-identical, the
verifier clean at 250 SUMS files, and the full gate RC 0 at the
final tree.

## Records re-told

- CHANGELOG: the r351 bullet; the P6.52 heading span r308–r350 →
  r308–r351 (+ "the SIGPIPE class census corpus-wide" in the
  title clause); the Standing-state paragraph extended with the
  class-census closure clause.
- The three history ledger rows (STATUS_HISTORY P6.52 phase row,
  MIGRATION_HISTORY P6.52 row, TESTING_HISTORY P6.52 arc row)
  extended with the r351 clause + bank path; the spans r308–r351.
- Both evidence-count claim sites re-told in the same PR:
  **332 evidence dirs / 303 VERDICTs of record** (README.md +
  docs/TESTING-arc.md; check_currency derives them from the tree,
  332/303 verified by the gate at the final tree).

## Gates (at the final tree)

- `tools/leak_sweep.sh` — clean at bank time (before the pull) and
  re-run after `git add -f` staging; the bank carries no host paths
  (the instruments header checks run at write time).
- `tools/check_currency.sh` — RC 0, clean rel/v0.30.0-b70-cert32,
  carrying the r342 manifest pin for this bank (the verifier clean
  at 250 SUMS files) and the r348 wiring/tool bytes intact.
- `tools/validate_docs.py` — 0 errors / 0 advisories across the
  fork docs.

With r351 the r350 class is closed at corpus scope: every tracked
shell byte that carries a piped early-exit consumer is classified,
the mechanism is measured to its boundary, and the one live-fireable
instance (the r350 gate) is the only one that ever fired.
