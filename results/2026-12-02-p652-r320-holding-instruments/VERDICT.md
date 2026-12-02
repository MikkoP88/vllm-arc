# r320 — the three-pass holding instruments land as repo tools

**Phase**: P6.52 · **Date**: 2026-12-02 · **Image**: cert32 (tools-only
increment — `rel/v0.30.0-b70-cert32`, fork_sha
`39302ee15879b9b2a3c9ab860a22277f82cb751f`)

## VERDICT: GREEN — the reproducibility gap in the three-pass holding
claim is closed: the two live holding instruments now live in the repo
(byte-proven against their banked outputs), lint-clean under the pinned
face, SPDX-carrying per the going-forward norm.

## The gap

The r319 completion VERDICT states the holding instruments "re-prove
the whole corpus at every future HEAD" — and names three: r293
(`tools/ar/r293_truthcheck.py`, in-tree), the 12/12 reverify, and the
form census. But the reverify and the census lived only in the
session's Windows Temp — they die with the session, so the claim's
"at every future HEAD" half was not executable from the repo. This
increment lands them:

- `tools/ar/r318_reverify.py` — the 12/12 r317 pass-1-fix re-prover
  (live tree-vs-artifact checks; one change vs the Temp original: ROOT
  is derived from `__file__` instead of a hardcoded absolute path, so
  the tool is portable; the `git show c70dfd41:...` byte-preservation
  leg pins a permanent main ancestor).
- `tools/ar/r319_form_census.py` — the pass-3 mechanical
  form/best-practice census (29-doc list mirrors validate_docs.py's
  effective corpus, noted in the docstring).

The r318 cross-doc matrix and matrixcells instruments are DELIBERATELY
NOT committed: they are derivation-of-record instruments (frozen
pre-repair doc-side expectations — the r319 VERDICT's own
classification: a fresh re-run only re-times the frozen side and is
never bankable as a live check). Committing them would invite misuse;
their outputs and classifications are banked in the r318 bank.

## The oracle (two-sided, banked here)

- **`reverify_match.txt`** — the committed reverify's fresh HEAD output
  vs the r319 bank's `threepass_holds.txt`: **zero-byte diff, RC 0**
  (`reverify_head.txt` = the fresh output itself). The landed bytes are
  the proven bytes.
- **`census_delta_attribution.txt`** — the committed census vs the r319
  bank's `form_census.txt`: a 3-line diff, every line fully attributed —
  the r319 PR's own close-out edits landed AFTER the census snapshot was
  taken (the STATUS_HISTORY P6.52 row extension names the old unit form
  while describing the fix: +4 ` -- ` row-separator bytes, +2 `tok/s`
  mentions, +2 ` t/s` quoted-form mentions). NOT a tool defect: the
  current tree's ` t/s` count is 3 = 1 banked-era PERFORMANCE_HISTORY
  archive row (byte-kept, append-only law) + 2 fix-describing quotes in
  the ledger row. `census_head.txt` = the fresh HEAD baseline the tool
  now owns going forward.
- **`ruff_after.txt`** — both tools clean under the pinned repo face
  (ruff 0.11.7, the r285b /tmp/ruff117 face): "All checks passed!".
  The lint fixes (builtin `open`, a context-manager read helper, one
  combined `if`) were proven output-identical before banking.

## Gates

- `tools/leak_sweep.sh` (full pattern set): clean at bank time and
  re-run after staging (the tools carry no addresses, credentials, or
  identities — ROOT is `__file__`-derived, never absolute).
- `tools/check_currency.sh`: clean (`rel/v0.30.0-b70-cert32`).
- `tools/validate_docs.py`: 0 errors / 0 advisories across 29 fork docs.
- Evidence totals at bank close: **301 evidence dirs / 272 VERDICTs of
  record**; both counted claim sites re-told in this same change
  (`README.md`, `docs/TESTING-arc.md`).

## Files

- New tools (2): `tools/ar/r318_reverify.py`, `tools/ar/r319_form_census.py`.
- Changed: `README.md` + `docs/TESTING-arc.md` (evidence-count re-tell),
  `docs/history/STATUS_HISTORY.md` (P6.52 row extended for r320).
- Bank: `VERDICT.md`, `reverify_head.txt`, `reverify_match.txt`,
  `census_head.txt`, `census_delta_attribution.txt`, `ruff_after.txt`,
  `changed_files.txt`, `SHA256SUMS`.
