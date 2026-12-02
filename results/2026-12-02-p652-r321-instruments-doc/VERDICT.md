# r321 — the corpus-truth instruments join the testing doc

**Phase**: P6.52 · **Date**: 2026-12-02 · **Image**: cert32 (docs-only
increment — `rel/v0.30.0-b70-cert32`, fork_sha
`39302ee15879b9b2a3c9ab860a22277f82cb751f`)

## VERDICT: GREEN — the discoverability gap is closed: TESTING-arc's
Evidence-layout section now names the three re-runnable corpus-truth
instruments, and all three are re-proven green at HEAD in the same
change.

## The gap

The three-pass completion (r317-r319) and the instruments committal
(r320) put the corpus's holding instruments in-tree — but no living
document named them. `tools/ar/r293_truthcheck.py` had ZERO mentions
outside the results/ banks since its P6.49 landing, and the r320 pair
likewise; a reader of the testing doc wanting to re-verify the
documented claim classes had no pointer (the banks are the record, but
the methodology doc is where a fresh reader looks — and where the
face harnesses `p138_face.py`/`p139_conc.py`/`p139_report.py` are
already named at :227/:257).

## The fix

`docs/TESTING-arc.md` Evidence layout gains one paragraph: the three
instruments with one-line purposes (`r293_truthcheck.py` re-derives
the `docs/reports/` headline values from the banked face JSONs under
the config-parity law; `r318_reverify.py` re-proves the r317 pass-1
doc fixes against their artifacts; `r319_form_census.py` runs the
mechanical form/best-practice census across the 29 fork docs), with
the "any fresh clone can re-verify the documented claim classes"
framing. Backticked paths, per the doc's own established convention
at :227 (its tool mentions are code spans, not links). No anchor
bytes touched (the evidence-count claim at :299 is upstream of the
insertion; the check_currency anchors re-verified green).

## Proof (`instruments_at_head.txt`)

All three instruments re-run fresh at HEAD in the same change:
`R293_TRUTHCHECK_OK: 11 reports`, `R318_FIXREVERIFY_OK: 12/12`, and
the census runs to `TOTAL_KINDS=3` with its hit KINDS unchanged from
the r319/r320 baselines (the 3 classified kinds: curl-in-fence bare
URLs, fence-interior double-spaces, the banked 'Paris our our'
corruption-quote bytes) — the r320 ledger row and this paragraph
shift convention-count totals (self-describing bytes, the known
class), never the hit kinds.

## Gates

- `tools/leak_sweep.sh` (full pattern set): clean at bank time and
  re-run after staging.
- `tools/check_currency.sh`: clean (`rel/v0.30.0-b70-cert32`).
- `tools/validate_docs.py`: 0 errors / 0 advisories across 29 fork docs.
- Evidence totals at bank close: **302 evidence dirs / 273 VERDICTs of
  record**; both counted claim sites re-told in this same change
  (`README.md`, `docs/TESTING-arc.md`).

## Files

- Changed (3): `README.md` + `docs/TESTING-arc.md` (evidence-count
  re-tell; the instruments paragraph), `docs/history/STATUS_HISTORY.md`
  (P6.52 row extension for r321).
- Bank: `VERDICT.md`, `instruments_at_head.txt`, `changed_files.txt`,
  `SHA256SUMS`.
