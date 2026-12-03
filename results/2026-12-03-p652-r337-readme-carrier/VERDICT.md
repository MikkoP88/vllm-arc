# r337 — the README leaderboard carrier closure

**Date**: 2026-12-03 · **Phase**: P6.52 docs/gates quality · **Leg**: r337
**Status**: COMPLETE — the owner MAJOR DIRECTIVE's "line graphs without
table values" class is now closed on the LAST surface that carried it.

The owner MAJOR DIRECTIVE: "run realy deep analyze of all line graphs and
table values from vllm-arc/docs/reports contents ... multiple tables and
line graphs without table values and broken line graphs, fixing these
isssues are MAJOR DIRECTIVE!" r336 closed the class over the eleven data
pages (200 chart SVGs). r337 is the residual of the SAME class on the one
page the r336 census structurally never walked: `docs/reports/README.md`,
the index page.

## 1. The discovery — a structured gap hunt, not a re-audit

The r336 self-audit first re-checked the residual-9 findings of the data
pages and the two chart-bearing non-data pages: METHODOLOGY's band-table
and hline-tag presentation already conforms (the right-margin tags are
band NAMES — fast/acceptable/slow, font-size 9.5, non-numeric — carried
by the METHODOLOGY band table; no carrier gap, recorded as audited-true).
The hunt then went structural: which chart SVGs in the corpus are
referenced by NO page the r336 law-(c) walk covers? The orphan census
over `docs/reports/charts/` vs the walked pages found exactly the eight
`*_all_*` leaderboard charts — every one referenced ONLY by
`docs/reports/README.md`, the index page the r336 gate walk excluded
(the walk covered the eleven data pages; the README displays these eight
charts with no data page referencing them).

## 2. The pre-fix census (59 unc carried labels)

The r336 law-(c) semantics applied page-by-page to the README (the same
mechanical ink-box method, label regex over `<text ...>` markers, numeric
universe from the page's own `|`-lines — no vision claims per the
chart-text-overlap-audit law):

| chart | labels | unc carried |
|---|---|---|
| qwen3.8-27b_all_decode.svg | 30 | **16** |
| qwen3.8-27b_all_ttft.svg | 30 | **30** |
| gemma-4-31b_all_decode.svg | 10 | **3** |
| gemma-4-31b_all_ttft.svg | 10 | **10** |
| qwen3.8-27b_all_c8user.svg | 6 | 0 |
| qwen3.8-27b_all_c8agg.svg | 6 | 0 |
| gemma-4-31b_all_c8user.svg | 1 | 0 |
| gemma-4-31b_all_c8agg.svg | 1 | 0 |

**59 unc carried labels** — line graphs without table values, verbatim
the directive's class, on the index page. The four @ c8 bar charts were
ALREADY carried: their labels are the summary tables' own **Per-user @ c8,
8K** / **Agg @ c8, 8K** columns (rounded forms: 38 ↔ 37.9; 136 exact) —
no new table needed, only the explanatory sentence so the carrier is
stated on the page. Full census: `census_prefix.txt`.

## 3. The fix — generator-side, capture-only

The corpus is generator-owned (the r333 law), so the fix is in
`tools/ar/p139/p139_report.py` (`index_report`), two edits:

1. **The ladders capture** — inside the line-chart drawing loop, the
   same faces the chart draws are captured in the chart's own label
   formats: `ladders[fname] = (sorted ctxs, [(legend label, {ctx: cell
   str})])`, cells built with the chart's own `yfmt` spec, rung set the
   chart's own ctxs plus the annex 131072 rung when the annex conc-1
   face banks it. The chart's `pts` construction is byte-UNCHANGED —
   the edit only observes it.
2. **The emission** — each of the four line charts now ships with a
   companion ladder table ("The chart's own per-rung values (every
   labeled point on every line — the same solo faces):"), rows in the
   chart's legend order, one column per rung, `-` for a rung with no
   banked face; the four @ c8 bars keep the summary tables as their
   carrier, now stated in a sentence.

Every cell is the chart's own label format of the same face the chart's
marker draws — labels byte-match their carrier cells BY CONSTRUCTION.

## 4. The law-10 oracle (A/B/C, all three legs machine-captured)

`oracle.txt` (relative paths, no identity bytes):

- **Leg A** — HEAD-generator regen vs the HEAD docs/reports tree:
  **0 diffs** (213/213 files) — the pre-fix shipped state was
  generator-owned, zero hand drift.
- **Leg B** — r337-generator regen vs the landed tree: **0 diffs**
  (213/213) — the landed bytes ARE the generator's own output.
- **Leg C** — HEAD-gen regen vs r337-gen regen: **exactly 1 changed
  file, `docs/reports/README.md`**, and the diff shows precisely the
  four companion tables + the bars sentence, nothing else — no chart
  SVG changed, no data page changed.

## 5. The r293 truthcheck extension — the bank→table link closed

`tools/ar/r293_truthcheck.py` gains `check_readme_ladders()`: the four
README ladders re-derived cell-by-cell from the banked faces (the
completion bank's r138 solo faces with the generator's conc-1 fallback;
the 131072 rung from the annex boot's conc-1 face; '-' when no face
banks the rung — derivable, never hardcoded), rows and rungs both
checked. All four ladders trace first-run; the instrument now covers
**12 reports** (was 11). The chain is closed at BOTH links, same as the
r336 data-page tables: bank → table by r293, table → chart by the
check_currency carrier law.

## 6. The gate extension (check_currency r337 block)

Four additions, all in the r336/r337 family:

- **README existence guard** — `docs/reports/README.md` missing fails
  LOUD ("the leaderboard carrier walk is vacuous (r314 family)").
- **Law (f)** — the two ladder-table headers pinned byte-exact
  (`| Config | 1K | 8K | 32K | 64K | 128K |` and `| Config | 1K | 8K |
  32K | 128K |`): a future regen that drops or rewords a companion
  table fails loud.
- **Walk extension** — the README joins the law-(a) `+-` loop and the
  PYR336 python carrier walk (`r337_walk = pages + README`), so law (c)
  — every value label on every chart SVG referenced by the page traces
  to a numeric same-page table cell — now covers the index page's
  eight charts too.
- **Python isfile guard** — a walked page missing from the tree fails
  LOUD per-page (the r314 vacuity family), and the law-(a) loop's
  greps are `2>/dev/null`-guarded so a missing page cannot spray
  stderr noise into a control transcript.

## 7. Negative controls (four live, machine-captured, rev-2)

`controls.txt` — every tamper verified ON DISK before its gate run,
every restore sha-verified byte-identical after, FULL gate output
captured, clean-state re-proof RC 0, transcript ends R337_CONTROLS_OK:

- **C1** — a ladder cell broken from its chart label (qwen decode
  '93' → 999): **law (c) fires on the README**, isolated.
- **C2** — the qwen ladder header reworded ('64K' → '64 k'):
  **law (f) fires isolated**. The rev-1 incident, recorded honestly:
  my first tamper asserted the header occurs exactly once — it occurs
  TWICE (the decode and TTFT tables share it), so tampering one left
  the other live and the gate stayed clean (EXPECT_MISSED). Rev-2
  tampers BOTH instances; the gate fired correctly in both runs.
- **C3** — the README renamed away: **the existence guard + both
  law-(f) header pins + the python walk's page-missing branch ALL
  fire LOUD (4 HITs)**. This control also exposed the grep stderr
  noise (fixed in the gate with `2>/dev/null` — the gate's verdicts
  were already correct; the fix is transcript hygiene).
- **C4** — the bars' live carrier: a summary c8 cell broken from its
  bar label (Per-user @ c8 19.0 → 15.0, bar label '19'): **law (c)
  fires** — the summary column IS the carrier for the @ c8 bars. The
  carrier-collision pre-catch, recorded honestly: the first tamper
  candidate (37.9 → 37.0) would NOT have fired — the '38' bar label
  double-traces via 37.9 and 37.8 (two summary rows round to 38), so
  tampering one leaves the other live. The '19' label's carrier is
  the single 19.0 cell; verified before running, switched before any
  gate run.

## 8. Post-fix census

59 unc carried → **0** (94 labels walked: the four line charts 30+30+10+10
labels each carried by its companion table's same-format cells; the four
bar charts 6+6+1+1 each carried by the summary c8 columns). Full census:
`census_postfix.txt`.

## 9. Gates + instruments at the final tree

- `check_currency`: clean rel/v0.30.0-b70-cert32, incl. the r337 block
  first pass and the extended carrier walk.
- `validate_docs`: 0 errors / 0 advisories across 29 fork docs.
- `leak_sweep`: clean at bank time and post-add.
- r293: **R293_TRUTHCHECK_OK 12 reports** (the four README ladders
  trace cell-by-cell).
- r318: R318_FIXREVERIFY_OK 12/12.
- r319: census TOTAL_KINDS=3, hit kinds unchanged.
- ruff: both edited python tools clean under the repo face.

`instruments.txt` holds the captured runs.

## 10. Files changed (11 + this bank)

- `tools/ar/p139/p139_report.py` — the ladders capture + emission.
- `tools/check_currency.sh` — the r337 block + walk extension.
- `tools/ar/r293_truthcheck.py` — `check_readme_ladders()` + wiring.
- `docs/reports/README.md` — the four companion tables + bars sentence
  (generator output, oracle leg B).
- Records: `README.md` + `docs/TESTING-arc.md` claim sites (318/289);
  `CHANGELOG.md` (bullet + heading span r308–r337 + Standing-state
  extension); `docs/history/STATUS_HISTORY.md` (P6.52 ledger row);
  `docs/history/MIGRATION_HISTORY.md` + `docs/history/TESTING_HISTORY.md`
  (both archive rows extended).
- This bank.

With r337 the MAJOR DIRECTIVE's chart/table class is closed corpus-wide:
every chart on every walked page (the eleven data pages AND the index
page) carries its values in a same-page table, every table cell traces
bank-ward through r293, and all of it is gated.
