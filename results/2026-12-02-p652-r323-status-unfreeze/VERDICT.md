# r323 — the current-state doc unfrozen + gated: the living member of
the r306 freeze class

**Phase**: P6.52 · **Date**: 2026-12-02 · **Image**: cert32 (docs-only
increment — `rel/v0.30.0-b70-cert32`, fork_sha
`39302ee15879b9b2a3c9ab860a22277f82cb751f`)

## VERDICT: GREEN — the r306 freeze class closes on its LIVING member:
STATUS-arc.md (the current-state doc a reader checks first) carries the
P6.50/P6.51 and P6.52 records, and check_currency now anchors it to
the README phase claim with both-directions negative controls proven
live at bank time.

## The finding (the freeze)

STATUS-arc.md froze at the cert32 cut: grep-verified ZERO
P6.50/P6.51/P6.52 mentions while its own header claims cert32
currency and its Project-status section presented P6.49 as the last
delivery. The Improvement-lane Decode paragraph still ended "reopening
requires a NEW channel" — and then two new channels were opened by the
improvement plan and closed by measurement (phase 4: the
MTP-acceptance × KV-K precision hybrid, EMPTY at r291; phase 5: W4A8,
ARITHMETICALLY CLOSED at r292), and the doc was never told.

Why the three-pass could not catch it: the r318 content-truth re-read
compared each doc's claims against its artifacts — every claim
STATUS-arc made was TRUE (cert32 IS the certified release; the
improvement-map claims were true at their era); the defect is missing
record, not false value. The class is coverage-freeze, detectable only
by cross-doc phase-coverage (ledger vs living doc), which is this
hunt's method.

Scope census across the living docs: STATUS-arc.md was the SINGLE
frozen member — README carries the phase claim (P0 through P6.52),
CHANGELOG the entries (r322), TESTING-arc the archive endpoint
(r317 finding 5); PERFORMANCE/CONFIGURATION/PATCHES/MIGRATION/
MX-RESEARCH/README-arc/release_notes/reports-README are topic docs
that promise no per-phase coverage (their currency claim is the
certified image, which they carry).

## The fix

1. **Project status** — appended the ledger-true record: P6.50/P6.51
   (phase 4 CLOSED EMPTY: r289 analysis + the r291 decisive probe — V
   byte-identical at every n1 face, K byte-identical at the cleanest
   face, mxfp4 KV dominant at every measured operating point; phase 5
   ARITHMETICALLY CLOSED on Xe2: r292 rate-free ceiling ≤ 0.78 %
   decode / exactly 0 prefill against a strictly-positive conversion
   tax, no kernel built) and P6.52 (the post-cert32 docs/truth arc:
   ungated-drift class at zero, the three-pass COMPLETE at 12 → 5 → 1,
   the corpus held by standing gates + re-runnable instruments) — with
   the arc-rest state: every phase dispositioned, no open lane.
2. **Improvement-lane status** — the W4A8 arithmetic closure joins the
   no-lever claim (reopen only on a native Xe2 W4A8 kernel class
   change, per the r252 domination verdict), and the decode tail
   records the one new channel tried since — the acceptance × KV-K
   hybrid — measured EMPTY by the r291 decisive probe.
3. **check_currency gains the r323 block**: a prose doc takes a prose
   anchor — the current phase derived from the README claim must be
   MENTIONED in the doc (`grep -qF "$ph"`). A current-state doc current
   through phase N names phase N; a doc frozen behind it does not.

## Proof (`controls.txt` — run live at bank time, exact outputs banked)

- **Control 1 (freeze direction)**: with the STATUS-arc edits removed
  (targeted stash of the one file), the new anchor fires ISOLATED —
  the only phase-anchor HIT, the other five green → RC=1; restored.
- **Control 2 (drift direction)**: README claim bumped P6.52 → P6.53
  → ALL SIX phase anchors fire together (STATUS header, STATUS row,
  both evidence-index archives, CHANGELOG, STATUS-arc) → RC=1;
  restored.
- **Clean state**: all anchors green → RC=0 (after the count re-tell +
  this VERDICT complete the derived totals — the count anchors fired
  on the half-banked state in passing, the gates proving themselves,
  same as r322).

## Instruments at HEAD (`instruments_at_head.txt`)

All three corpus-truth instruments re-run fresh after the edits:
`R293_TRUTHCHECK_OK: 11 reports`, `R318_FIXREVERIFY_OK: 12/12`, census
`TOTAL_KINDS=3` with the hit KINDS unchanged (curl-in-fence bare URLs,
fence-interior double-spaces, the banked 'Paris our our' quotes).
Convention totals shift by the self-describing bytes (the new STATUS
paragraphs add em-dash/arrow/cert32 mentions); no new mechanical hits.

## Gates

- `tools/leak_sweep.sh` (full pattern set): clean at bank time and
  re-run after staging.
- `tools/check_currency.sh`: clean (`rel/v0.30.0-b70-cert32`).
- `tools/validate_docs.py`: 0 errors / 0 advisories across 29 fork docs.
- Evidence totals at bank close: **304 evidence dirs / 275 VERDICTs of
  record**; both counted claim sites re-told in this same change
  (`README.md`, `docs/TESTING-arc.md`).

## Files

- Changed (5): `docs/STATUS-arc.md` (the two section extensions),
  `tools/check_currency.sh` (the r323 block), `README.md` +
  `docs/TESTING-arc.md` (evidence-count re-tell),
  `docs/history/STATUS_HISTORY.md` (P6.52 row extension for r323).
- Bank: `VERDICT.md`, `instruments_at_head.txt`, `controls.txt`,
  `changed_files.txt`, `SHA256SUMS`.
