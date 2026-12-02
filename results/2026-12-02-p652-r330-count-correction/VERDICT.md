# r330 — the count correction: the r329
record-of-record's bullet count corrected

**Phase**: P6.52 · **Date**: 2026-12-02 · **Image**: cert32 (docs-only
increment — `rel/v0.30.0-b70-cert32`, fork_sha
`39302ee15879b9b2a3c9ab860a22277f82cb751f`)

## VERDICT: GREEN — the false count found by the post-increment
self-audit and corrected at every fixable site; the unfixed sites
are the two immutable carriers, disclosed here as the
correction-of-record.

## The defect (the r317 false-count class, self-caught)

The r329 record says **"eight increment bullets landed (r322/r323,
r324, r325, r326/r327, r328, r329)"** — the direct count of that
named list is **six bullets**, covering the **eight increments**
r322–r329. The increment count was conflated with the bullet count.

The verify-counts law (config-parity) treats this exact class as a
defect: r317's pass-1 fixed the naming-map false counts of the same
severity; a reader counting bullets against the claim finds six
against "eight".

## Where the false form lives (and why it stays)

- **The r329 bank VERDICT** (`…-r329-record-span-sync/VERDICT.md`
  line 32): byte-frozen per the bank-immutability law — amending it
  would break the bank's SHA256SUMS audit trail, which is the
  record's integrity proof. The correction-of-record is THIS bank.
- **The landed r329 squash subjects** (both remotes' main history):
  git history is immutable per the fork law (no rebase/rewrite of
  landed mains). The subject carries the same conflation.

No living doc carries the false form — verified by grep at r330
time: `docs/history/STATUS_HISTORY.md`,
`docs/history/TESTING_HISTORY.md`,
`docs/history/MIGRATION_HISTORY.md`, and `CHANGELOG.md` each carry
zero occurrences of "eight increment bullets"; the CHANGELOG r329
bullet states no bullet count.

## The correction

- **The true counts, stated once and derivable**: the r329 edit
  added SIX increment bullets to the CHANGELOG P6.52 entry
  (r322/r323, r324, r325, r326/r327, r328, r329), covering the
  EIGHT increments r322–r329, each bullet with its bank path; the
  entry's bank list holds all eighteen P6.52 banks through r330.
- **The r330 bullet** landed in the CHANGELOG P6.52 entry with this
  bank's path; the ledger row, both archive rows, and the CHANGELOG
  heading spans all extended through r330.

## The r329 gate's first genuine exercise

This increment is the first post-landing ledger extension under the
r329 block: the canonical row's bank paths now extend through
r330, the gate derives span_max=r330, and it required all three
follower records (the CHANGELOG phase section, both archive rows)
to carry r330 — re-told in this same change, and the gate ran clean
on the final tree (the positive-direction proof the r329 controls
predicted).

## Gates + instruments at the final tree

- `tools/check_currency.sh`: clean RC 0 (the r329 block green at
  span r330; every prior anchor family green).
- `tools/validate_docs.py`: 0 errors / 0 advisories across 29 fork
  docs.
- `tools/leak_sweep.sh`: clean at bank time and re-run after
  staging.
- Instruments (`instruments_at_head.txt`): R293_TRUTHCHECK_OK 11
  reports / R318_FIXREVERIFY_OK 12/12 / census TOTAL_KINDS=3, hit
  kinds unchanged.
- No controls file this increment: a prose-record correction
  introduces no mechanism and touches no gated byte form — there is
  nothing to tamper (recorded honestly per the r327 class-note
  convention).
- Evidence totals at bank close: **311 evidence dirs / 282 VERDICTs
  of record**; both counted claim sites re-told in this same change
  (`README.md`, `docs/TESTING-arc.md`).

## Files

- Changed (7): `CHANGELOG.md` (heading span + the r330 bullet),
  `docs/history/STATUS_HISTORY.md` (the r330 clause + bank path),
  `docs/history/TESTING_HISTORY.md` (span + clause + bank path),
  `docs/history/MIGRATION_HISTORY.md` (span + bank path),
  `README.md` (counts), `docs/TESTING-arc.md` (counts) — plus this
  bank.
- Bank: `VERDICT.md`, `instruments_at_head.txt`,
  `changed_files.txt`, `SHA256SUMS`.
