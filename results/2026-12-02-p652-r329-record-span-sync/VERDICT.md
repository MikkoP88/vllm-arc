# r329 — the record-span sync: the three follower records
re-synced to the canonical ledger + the span-drift direction gated

**Phase**: P6.52 · **Date**: 2026-12-02 · **Image**: cert32 (docs-only
increment — `rel/v0.30.0-b70-cert32`, fork_sha
`39302ee15879b9b2a3c9ab860a22277f82cb751f`)

## VERDICT: GREEN — the freeze-class defect found live and closed
with a derivable gate: the three follower records (the CHANGELOG
P6.52 entry, the TESTING_HISTORY row, the MIGRATION_HISTORY row)
had frozen at r308–r321 / r308–r318 while the canonical
STATUS_HISTORY ledger ran to r328 — seven consecutive increments
(r322–r328) extended only the canonical row.

## The find (this tick's hunt)

A corpus grep for the frozen spans found exactly three sites:
`CHANGELOG.md` heading "(r308–r321)" and both archive rows
"(r308–r318)" — while `docs/history/STATUS_HISTORY.md` covered
through r328. The r313/r318/r322 anchor family pins row/entry
EXISTENCE for the current phase; nothing pinned the SPAN, so the
followers drifted silently behind the canonical record. This is the
r306 freeze class operating INSIDE the history docs: the history
class is the record holder (the owner's current-state directive
assigns it exactly that role), and a record that stops at r318
while the phase runs to r328 is a false record.

## The fix

- **CHANGELOG P6.52 entry**: heading span extended to (r308–r329)
  with the arc narrative completed (the gates/instruments
  control-proven, the current-state sweep); eight increment bullets
  landed (r322/r323, r324, r325, r326/r327, r328, r329), each with
  its bank path; the Standing-state paragraph extended to name the
  control-bank and current-state-sweep coverage.
- **TESTING_HISTORY row**: span extended to (r308–r329), the GREEN
  cell extended with the r319–r329 outcomes, the bank list extended
  to all seventeen P6.52 banks.
- **MIGRATION_HISTORY row**: span extended to (r308–r329), bank list
  extended, the descriptor cell completed.
- **STATUS_HISTORY (canonical)**: the r329 clause appended with the
  five-control record; paren-balance verified 91/91 on the extended
  row.

## The gate (check_currency r329 block)

The span of record = the max rNNN among the canonical ledger row's
BANK PATHS — deliberately immune to prose rNNN mentions: the first
cut derived from all prose r-tokens and the CLEAN state false-fired
on the row's own control description ("a hypothetical r330
mention"), the r324a leading-cell lesson re-learned at write time
and fixed before any control ran. Every follower must carry that
increment: the CHANGELOG phase section (heading through the last
bullet), both archive rows. A ledger row with no bank-path rNNN
fails LOUD (the r314 vacuity family; the naming law gives every leg
an rNNN bank, so empty derivation is always a defect).

## Controls (`controls.txt`, machine-captured)

Five negative controls, every tamper verified-landed before its
gate run, every restore diff-verified:

- **C1 ledger-ahead** (the class being closed): a hypothetical
  future-increment bank path appended to the canonical row → all
  THREE follower checks fire ("max increment r330"), RC 1.
- **C2/C3/C4 follower tampers**: the CHANGELOG r329 tokens, the
  TESTING_HISTORY row tokens, the MIGRATION_HISTORY row tokens each
  renamed r329→r328 → each check fires ISOLATED, RC 1.
- **C5 vacuity**: the canonical row stripped of every bank path →
  the empty-derivation guard fires LOUD while the follower checks
  stay silent by design (the else-branch is skipped), RC 1.
- Clean-state re-proof at the final tree after the counts re-tell:
  RC 0.

The two r310 count-anchor HITs visible in every control run are the
evidence-count gate correctly catching the mid-increment state (the
bank dir exists before its VERDICT lands; the counts re-tell and the
VERDICT land in the same change) — both count claim sites re-told to
310/281 in this PR.

## Gates + instruments at the final tree

- `tools/check_currency.sh`: clean RC 0 (the new r329 block green;
  every prior anchor family green through all control tampers).
- `tools/validate_docs.py`: 0 errors / 0 advisories across 29 fork
  docs.
- `tools/leak_sweep.sh`: clean at bank time and re-run after
  staging.
- Instruments (`instruments_at_head.txt`): R293_TRUTHCHECK_OK 11
  reports / R318_FIXREVERIFY_OK 12/12 / census TOTAL_KINDS=3, hit
  kinds unchanged.
- Evidence totals at bank close: **310 evidence dirs / 281 VERDICTs
  of record**; both counted claim sites re-told in this same change
  (`README.md`, `docs/TESTING-arc.md`).

## Files

- Changed (7): `CHANGELOG.md`, `docs/history/STATUS_HISTORY.md`,
  `docs/history/TESTING_HISTORY.md`,
  `docs/history/MIGRATION_HISTORY.md`, `README.md` (counts),
  `docs/TESTING-arc.md` (counts), `tools/check_currency.sh` (the
  r329 block).
- Bank: `VERDICT.md`, `controls.txt`, `instruments_at_head.txt`,
  `changed_files.txt`, `SHA256SUMS`.
