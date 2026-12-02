# r326 — the gate-corpus control audit: every anchor family's
negative-control evidence banked

**Phase**: P6.52 · **Date**: 2026-12-02 · **Image**: cert32 (docs-only
increment — `rel/v0.30.0-b70-cert32`, fork_sha
`39302ee15879b9b2a3c9ab860a22277f82cb751f`)

## VERDICT: GREEN — the never-a-vacuous-green law applied to the
WHOLE anchor set: every dated check_currency block now has its
negative-control evidence in a results/ bank, not only in commit
prose.

## The audit

Method: enumerate every dated block in `tools/check_currency.sh`
(r310, r311, r312, r313, r314, r318, r322, r323, r324 a+b, r325) and
map each to its banked control evidence:

- **Banked**: r312 (its bank's `oracle_and_controls.txt` holds the
  badge/MX-research/superseded-boundary tampers + the cut-direction
  run); r322/r323/r324/r325 (each bank's `controls.txt`, the
  convention these increments established).
- **Unbanked**: r310, r311, r313, r314, r318 — five blocks whose
  write-time control claims ("proven at write time", "both-directions
  control-proven") live only in commit prose and the STATUS row
  narrative. The banks are the record; a control proof that exists
  only in a commit message is not re-checkable evidence. (Partial
  incidental coverage existed: the r322–r325 half-banked control runs
  captured the r310 count anchors firing, and the r322 claim-bump
  control fired the r313/r318 anchors in their drift direction — but
  no bank held the r311/r313/r318 freeze directions or the r314
  vacuity direction.)

## The fix: every unbanked direction re-proven live at HEAD

Six controls, each tamper verified-landed before its gate run and each
restore diff-verified after (the r324 B1 lesson); the gate's own RC
captured (the r324 rc-capture lesson):

1. **r313 freeze** — the ledger's `| P6.52 |` row leading cell
   tampered to `| P6.51 |` (the fold forms proven absent first) → the
   row anchor fires ISOLATED (the ledger-ahead block stays green: max
   row 6.51 < claim 6.52).
2. **r318 freeze, TESTING_HISTORY** — its `| P6.52 …` row leading
   cell tampered → the archive anchor fires isolated.
3. **r318 freeze, MIGRATION_HISTORY** — its `| P6.52 |` row tampered
   → the archive anchor fires isolated.
4. **r311 freeze** — the `| cert31 |` superseded-cert row leading
   cell tampered to `| cert31x |` (byte-safe against the cert30 row)
   → the anchor fires isolated.
5. **r310 drift** — the README count claim bumped one AHEAD of the
   tree → the README count anchor fires isolated (TESTING-arc's
   anchor stays green: its claim still matches). The stale-behind
   direction is banked incidentally in the r322–r325 half-banked
   control runs.
6. **r314 vacuity** — the README phase claim (the file's only `P0
   through P<N>.<NN>` form, verified) removed → the derivation comes
   up EMPTY and the gate FAILS LOUD ("phase claim not found") while
   every ph-dependent block stays silent by design — the exact
   silent-degradation defect the r314 hardening closed, now banked.

Plus the clean state: all anchors green, RC=0.

## Instruments at HEAD (`instruments_at_head.txt`)

All three corpus-truth instruments re-run fresh after the edits:
`R293_TRUTHCHECK_OK: 11 reports`, `R318_FIXREVERIFY_OK: 12/12`, census
`TOTAL_KINDS=3` with the hit KINDS unchanged.

## Gates

- `tools/leak_sweep.sh` (full pattern set): clean at bank time and
  re-run after staging.
- `tools/check_currency.sh`: clean (`rel/v0.30.0-b70-cert32`).
- `tools/validate_docs.py`: 0 errors / 0 advisories across 29 fork docs.
- Evidence totals at bank close: **307 evidence dirs / 278 VERDICTs of
  record**; both counted claim sites re-told in this same change
  (`README.md`, `docs/TESTING-arc.md`).

## Files

- Changed (3): `docs/history/STATUS_HISTORY.md` (P6.52 row extension
  for r326 + the paren-balance fix caught by the post-edit count),
  `README.md` + `docs/TESTING-arc.md` (evidence-count re-tell).
- Bank: `VERDICT.md`, `controls.txt`, `instruments_at_head.txt`,
  `changed_files.txt`, `SHA256SUMS`.
