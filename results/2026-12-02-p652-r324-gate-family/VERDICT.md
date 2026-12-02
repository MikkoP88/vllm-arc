# r324 — the phase-anchor family completes its last direction + the
duplicate-site byte-parity anchor

**Phase**: P6.52 · **Date**: 2026-12-02 · **Image**: cert32 (docs-only
increment — `rel/v0.30.0-b70-cert32`, fork_sha
`39302ee15879b9b2a3c9ab860a22277f82cb751f`)

## VERDICT: GREEN — two ungated drift directions closed: (a) the
ledger-AHEAD-of-claim inversion the r313 family could not see (every
member derives FROM the claim), and (b) the README quickstart serve
block, whose r316 byte-identity with the canonical CONFIGURATION
Step-2 script was proven once and held by nothing since.

## (a) The ledger-ahead direction

The r313 block catches a claim with no ledger row (claim ahead, row
missing) — that direction is proven. Nothing caught the inversion: a
ledger ROW for a phase BEYOND the README claim (row appended at a
close-out, claim never bumped). In that state the advertised span
"P0 through P6.52" is false while every r313-family anchor stays
green, because they all derive FROM the claim. The new block derives
the ledger's maximum ROW-LEADING phase and fails if it exceeds the
claim. Two extraction laws, both proven by prototype during the
design: (1) row PROSE may legitimately mention hypothetical future
phases — the r322/r323 control descriptions in the P6.52 row's own
cells say "bumped P6.53", and a naive whole-file token scan finds
them (the prototype did) — so only row-leading cells count; (2) fold
second members are included: the leading-cell capture class takes
`P[0-9][0-9./P]*` so a `P6.53/P6.54` fold reads as P6.54 (the first
prototype dropped the second member — caught by inspecting the
prototype's fold captures, `P6.16/`).

## (b) The quickstart byte-parity anchor

r316 restored the README quickstart serve block to byte-identity with
the canonical CONFIGURATION Step-2 script and banked a one-time
drift-proof diff. A one-time proof holds nothing: the
docs-class-sweep law — duplicate claim sites drift unwatched — and
the two blocks are exactly a duplicate claim site (the certified
serve line, stated twice). The new anchor re-extracts both 61-line
blocks on every run (README: the `serve_k3.sh` heredoc body;
CONFIGURATION: the `#!/bin/bash` fence body through
`> /root/serve_full.log 2>&1`; every delimiter verified unique) and
diffs them. The extraction is guarded against its own vacuity: a
renamed or deleted marker on either side makes an extraction empty
and FAILS — never a silent equal (the never-a-vacuous-green law
applied to the gate itself).

## Proof (`controls.txt` — run live at bank time, exact outputs banked)

- **Control A (ledger-ahead)**: a fake `| P6.53 |` row appended to
  STATUS_HISTORY → the new block fires ISOLATED (the only
  phase-anchor HIT; the other five stay green; the two count HITs are
  the half-banked sequencing state this bank dir creates) → RC=1;
  restored.
- **Control B1 (one-byte drift)**: `--port 8000` → `--port 8001` in
  the README block → the parity anchor fires → RC=1; restored.
- **Control B2 (extraction failure)**: the heredoc marker renamed →
  the anchor fires via the vacuity guard → RC=1; restored.
- **Clean state**: all anchors green → RC=0 (after the count re-tell
  and this VERDICT complete the derived totals).
- Control-scriptorium note: the first control run's `rc=$?`
  captured a downstream grep's exit status, not the gate's, and B1's
  first sed was malformed (unterminated `s`) — both re-run corrected
  with the gate's own rc captured before banking (the
  gate-script-cwd-and-clobber law: prove the gate, not the pipeline).

## Instruments at HEAD (`instruments_at_head.txt`)

All three corpus-truth instruments re-run fresh after the edits:
`R293_TRUTHCHECK_OK: 11 reports`, `R318_FIXREVERIFY_OK: 12/12`, census
`TOTAL_KINDS=3` with the hit KINDS unchanged. The P6.52 row's own
cells now mention P6.53 twice more (this increment's control
descriptions) — prose cells by design, invisible to the block-A
extraction, and the clean-state run proves it.

## Gates

- `tools/leak_sweep.sh` (full pattern set): clean at bank time and
  re-run after staging.
- `tools/check_currency.sh`: clean (`rel/v0.30.0-b70-cert32`).
- `tools/validate_docs.py`: 0 errors / 0 advisories across 29 fork docs.
- Evidence totals at bank close: **305 evidence dirs / 276 VERDICTs of
  record**; both counted claim sites re-told in this same change
  (`README.md`, `docs/TESTING-arc.md`).

## Files

- Changed (4): `tools/check_currency.sh` (the r324 blocks a + b),
  `README.md` + `docs/TESTING-arc.md` (evidence-count re-tell),
  `docs/history/STATUS_HISTORY.md` (P6.52 row extension for r324).
- Bank: `VERDICT.md`, `controls.txt`, `instruments_at_head.txt`,
  `changed_files.txt`, `SHA256SUMS`.
