# r339 — the Chat-capacity bank-ward trace

**Date**: 2026-12-03 · **Phase**: P6.52 docs/gates quality · **Leg**: r339
**Status**: COMPLETE — the last 9 "by design" cells of the README summary
tables trace bank-ward; summary-table coverage is 93/93.

## 1. The discovery — the r338 self-audit

The r338 scoping said the 9 Chat-capacity cells were untraced BY DESIGN:
"the uc_verdict recommendation … re-implementing the recommendation engine
is not a truth trace." Auditing that claim mechanically against the
instrument found the framing was WRONG: r293 **already held the full
`uc_verdict` mirror** (line ~1313) — the verdict engine itself, with the
TTFT/speed bars, the green-grid interpolation, and the note prose — used
EVERY PASS by `check_capacity` and the lane guidance-table check, and
control-proven in the earlier legs that landed them. The engine did not
need re-implementing; it was already running. What was missing was only
the last mile: routing its output into the summary-table row compare
(the generator's `_uc_short` short form). The r338 scoping is therefore
retired — recorded here honestly per the convention (the r338 bank is
immutable, same as the r337 errata recorded in it).

## 2. The census (84/93 → 93/93)

`census.txt` holds the mechanical census:

- **pre-r339**: `git show HEAD:tools/ar/r293_truthcheck.py` holds the
  row-builder placeholder `None,  # Chat capacity: by design` — the
  col-8 slot was skipped in the r338 compare loop.
- **post-r339**: all 9 shipped cells re-derive through the mirror —
  `OK qwen3.8-27b qwen3.8-27b-fp8-k3: shipped='~3 concurrent requests'
  derived='~3 concurrent requests'` … `OK gemma-4-31b
  gemma-4-31b-mxfp4: …` — `ALL MATCH: True`. First-run: no drift
  existed in the shipped bytes (the defect was coverage, as at r338).
- Coverage: **93/93** summary cells traced (the 9 by-design remainder
  from r338 now 0 untraced).

## 3. The instrument — `_uc_short_cell` (r293)

`tools/ar/r293_truthcheck.py` gains `_uc_short_cell(banks, cell,
annex_cell)`, mirroring the generator's `_uc_short` for
`USE_CASES[0]` (Interactive chat, 8K, TTFT < 10 s · speed >= 15 tok/s —
the README's Chat capacity (8K) column):

- the **green 8K conc grid** of the main cell (`conc_grid` +
  `cok`-filtered), else the annex cell's;
- through the **same `uc_verdict` mirror** the lane pages' guidance
  check runs every pass;
- the note's short form (`split(" (")[0]`), else `"{cap} req"`, else
  `"-"` when neither cell holds a green face.

The placeholder is replaced in the row builder; the ok() lines now read
"Chat capacity via the uc_verdict mirror"; the docstring records the
scoping retirement. The instrument still covers **13 reports**.

## 4. Negative controls (four live, machine-captured)

`controls.txt` — every tamper verified ON DISK before its tool run
(a failed tamper marks MISS and SKIPS the tool run — the tamper-verify
gate is new in this leg's script), every restore sha-verified
byte-identical (ALL_4_RESTORES_OK), FULL r293 output captured,
clean-state re-proof of r293 AND the gate RC 0, transcript ends
R339_CONTROLS_OK:

- **C1** — a qwen Chat-capacity cell tampered (qf3 '~3' → '~9'): r293
  fires naming row+col: `FAIL README qwen3.8-27b summary row
  qwen3.8-27b-fp8-k3: col 8 shows '~9 concurrent requests', artifacts
  say '~3 concurrent requests'`.
- **C2** — a gemma Chat-capacity cell tampered (gm4 '~2' → '~8'): r293
  fires on the annex-column row.
- **C3** — the DISCRIMINATING control, the C4b pattern: the tilde
  dropped ('~3' → '3 concurrent requests' is exactly what a cap-only
  derivation would print; the shipped form derives from the verdict
  note's short form). Only the note-form implementation distinguishes
  them. r293 fires — **the note-form derivation is proven, not
  assumed**.
- **C4** — the empty-grid form ('-' is what the no-green-faces branch
  prints; qf3 banks green 8K faces, so it must fire): r293 fires.

**Branch coverage, disclosed honestly**: two mirror branches are
faithful but unexercised by the current corpus — the `"{cap} req"`
no-note form and the annex-cell fallback (all 9 lanes ship note-forms
derived from their main cells' green 8K grids). They carry the
generator's exact semantics (`_uc_short`'s own two branches); the
C3/C4 controls pin the boundary around them.

**The controls script's own rev-1 defect, caught pre-run and recorded
honestly**: the first cut asserted the qf3 cell string appeared twice
(assuming qf0 shared the TTFT-adjacent form) — qf0's TTFT column is
23.4, so `| 25.6 | ~3 concurrent requests |` is UNIQUE to qf3 and the
assert would have failed. No tool run happened on the broken cut; the
script was rewritten with the corrected unique forms AND the
tamper-verify gate before any control ran.

## 5. Why no law-10 oracle legs and no new check_currency law

r339 touches ZERO corpus bytes: the changed file is ONE tool (the
instrument) + records + this bank; `docs/reports/` is byte-identical
to the r338 landing (the corpus-ownership law needs no regen oracle
when the generator is untouched). No new gate law is needed for the
same reason as r338's cells: law (g) already pins both summary headers
byte-exact, the law-(c) carrier walk already ties the @ c8 bar labels
to these tables' cells, and the Chat-capacity column carries no chart
labels — the bank-ward trace IS this increment's gate, and it runs
standing in r293.

## 6. Gates + instruments at the final tree

- `check_currency`: clean rel/v0.30.0-b70-cert32 (clean-state re-proof
  in the controls transcript; full gate trio re-run before the PR).
- `validate_docs`: 0 errors / 0 advisories across 29 fork docs.
- `leak_sweep`: clean at bank time and post-add.
- r293: **R293_TRUTHCHECK_OK 13 reports** (both summary tables trace
  every column incl. Chat capacity).
- r318: R318_FIXREVERIFY_OK 12/12.
- r319: census TOTAL_KINDS=3, hit kinds unchanged.
- ruff: the edited instrument clean under the repo face.

`instruments.txt` holds the captured runs.

## 7. Files changed

- `tools/ar/r293_truthcheck.py` — `_uc_short_cell()` + the placeholder
  replacement + wiring re-wording.
- Records: `README.md` + `docs/TESTING-arc.md` claim sites (320/291);
  `CHANGELOG.md` (bullet + heading span r308–r339); the P6.52 ledger
  row + both archive rows extended.
- This bank.

With r339 the r338 coverage claim completes: EVERY cell of both README
summary tables — measured, artifact, config, annex, AND recommendation
— traces bank-ward through r293. The index-page bank → table → chart
chain is closed with no by-design exceptions.
