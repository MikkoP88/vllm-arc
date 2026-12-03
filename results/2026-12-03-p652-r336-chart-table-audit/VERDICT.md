# r336 — the reports chart + table deep audit

**Date:** 2026-12-03
**Phase:** P6.52 docs/gates-quality (r308–r336)
**Directive:** owner MAJOR DIRECTIVE (2026-12-03): *"run realy deep analyze
of all line graphs and table values from vllm-arc/docs/reports contents
look like there is multiple tables and line graphs without table values
and broken line graphs, fixing these isssues are MAJOR DIRECTIVE!"*

**VERDICT: DONE.** The full corpus — 200 chart SVGs, 1571 markers, 1571
value labels, every table on the 11 data pages — was audited
mechanically (ink-box/geometric ground truth, no vision claims per the
chart-text-overlap-audit law). The audit found **32 findings**; **21
were real defects in exactly the directive's two classes** — broken
line graphs (11 markers rendered below the x-axis) and line graphs
without table values (12 chart-label sets carried by no same-page
table) — plus one malformed-cell class found on the way (the `+-`
signed-cell bytes). All three defect classes were fixed
**generator-side** (the r333 law: the reports corpus is
generator-owned), proven by the law-10 oracle (the fix delta is
exactly the intended 20 files; both sides byte-identity), and re-proven
by the post-fix census (**32 → 9 findings; the 9 are the classified
by-design subtable rows**). Five derivable gate laws + a corpus pin now
hold the fixed bytes, proven by six live negative controls. The
standing truthcheck instrument was updated to mirror the fixed table
forms and now also traces the two NEW tables bank-ward, closing the
chain **bank → table → chart** at both links.

---

## 1. The audit method

The audit is a mechanical instrument (scratch, not shipped — the
permanent enforcement is the check_currency r336 block) over
`docs/reports/`:

**Pass A (per SVG, all 200 files in `docs/reports/charts/`):**

| Pass | Check |
|---|---|
| A0 | well-formed envelope |
| A1 | y-scale reconstruction from tick positions ↔ tick values |
| A2 | marker ↔ value-label bijection (points WITHOUT values = the directive's "line graphs without table values" chart face) |
| A3 | pixel ↔ label value agreement (a broken scale = wrong geometry) |
| A4 | bounds: markers/labels inside the plot box and canvas |
| A5 | x-rung alignment (markers on axis slots) |
| A6 | legend ↔ series parity |
| A7 | polyline ↔ marker coverage (a missing line = a broken line graph) |
| A8 | value-label ink-box overlaps (generator box model, 6.1·len+2 × 10) |

**Pass B (per data page):**

| Pass | Check |
|---|---|
| B1 | every chart value label appears in the page's tables — the carrier law (defect for primary-metric charts; derived-metric chart classes classified, not excused, from their shown tokens) |
| B2 | context tables carry the full canonical rung ladder (the METHODOLOGY table law) |

Display law (the census-display-trap law): every finding prints the
matched artifact + coordinates, never a head-truncated line.

**Instrument defects found and fixed during the discovery phase**
(the pre-fix census is only meaningful with these in — an instrument
that cannot see a defect class produces a false-clean census, the
ref-harness law): the value-label unpack order; the B1 group index;
the table separator char-set check (`set("".join(r))`); the triangle
centroid form (3-point apex/base + 0.5); the band marker radius 4.2;
the hline tag anchor; the bar-chart skip guard; the B1 rounding
tolerance; **sign-aware cell parsing** (the leading `+` of
`+1.6 s`-style signed cells did not parse — every signed cell read as
untraceable; `+-0.3` stays malformed by design); and **"queue" removed
from the derived-chart whitelist** — the queue charts now carry their
own same-section table, so the carrier is enforced, not excused.

## 2. The census (pre-fix, 32 findings)

200 SVGs / 1571 markers / 1571 value labels checked; bijection held
(1571 = 1571 — every marker labeled, every label on a marker).

| Class | Count | The directive's face |
|---|---|---|
| A4 below-axis markers | 11 (in 4 queue charts: gemma fp8/mxfp4/mxfp8, qwen fp8-k0) | "broken line graphs" |
| B1 label-without-table | 12 (9 queue charts + `gw_speed` 4/5 + `gw_ttft` 3/5 + `tq_ttft8` 1/18) | "line graphs without table values" |
| B2 rung-ladder skips | 9 (by-design subtables: highlight-condition tables, annex-boot tables, the fp8_cont override table) | classified, not defects |

Full census: `census_prefix.txt`.

## 3. The three defect classes — root cause and fix

### Class 1 — markers rendered BELOW the x-axis (11 markers, 4 charts)

The queue chart plots the derived added wait
`ttft_mean(n) − ttft_mean(1)`. At the 1K rung that delta is
**negative** (the barrier-burst family beats the solo barrier wait),
but the call passed `y_from_zero` — a zero-anchored axis — so the
renderer floored the scale at 0 and drew the 1K-rung markers at
y=437–470 while the axis line sat at y=436: **11 markers outside the
plot box**, under the x-axis, the directive's "broken line graphs"
verbatim.

**Fix (generator, `chart()` + the queue call site):**
1. `y_from_zero=False` on the queue chart — the axis spans the data.
2. The signed floor in `chart()`: the historic floor
   `min(ys) * 0.92` **rises above** a negative minimum (−1.0 → −0.92)
   and cuts those markers again — negative minima take `* 1.08`
   headroom below; positive minima keep `* 0.92` byte-exact, so the
   two existing always-positive `y_from_zero=False` chart classes
   (`eff_ctx`, `all_ttft`) stay byte-identical — proven by the oracle
   delta: no eff/ttft SVG among the 20 changed files.

All 9 queue charts re-rendered: the 0.0 axis line moved inside the
plot (y=413.7), every marker inside the box.

### Class 2 — the malformed signed cell (`+-0.3 s`)

The queue companion table signed its cells with a literal `+`
OUTSIDE the format spec — `f'+{delta:.1f} s'` — so every negative
delta rendered as **`+-0.3 s`** (and the cell did not parse as a
number: the chart label `-0.3` had no readable carrier, one of the
B1 members). **Fix:** the sign rides INSIDE the spec —
`f'{delta:+.1f} s'` — negative deltas render `-0.3 s`, positive
`+0.6 s`.

### Class 3 — line graphs without table values (12 chart-label sets)

Three sections drew charts whose labeled values existed in **no table
on the same page**:

1. **The queue companion table covered n2/n4/n8 while the chart draws
   n3** — every n3 label (plus the unparseable signed cells) was
   carried by nothing. Fix: the **n3 column** added (header
   `| Context | added wait @ n2 | @ n3 | @ n4 | @ n8 |`, one table
   per queue page, 9 pages).
2. **The gemma FP8-vs-W4A16 section** (`gemma-4-31b-kv-cache-dtype.md`):
   `gw_speed_ctx`/`gw_ttft_ctx` charts + interpretation prose and
   **no table at all** — the values lived only on the two lane pages
   (gf8: `gemma-4-31b-fp8.md`, gm4x: `gemma-4-31b-mxfp4.md`). Fix: the
   comparison's own table in the same section —
   `| Lane | Context (K) | TTFT solo (s) | Speed solo (tok/s) |` —
   whose cells byte-match the chart labels (gf8 rungs 1/8/32K:
   TTFT 0.7/3.7/20.5 s, speed 28.1/26.7/25.4 tok/s — the same faces
   the lane page carries at `gemma-4-31b-fp8.md:78/:284/:294/:304`;
   gm4x rungs 64/128K: TTFT 56.9/176.0 s, speed 32.5/28.4 tok/s —
   `gemma-4-31b-mxfp4.md:82/:325/:146`).
3. **The qwen TQ/MX overlay control series (`qf3`)**: the incumbent
   control line in every overlay chart (`tq_*`, `mx_*`) drew
   n1 speeds, n1 TTFT, n8 aggregate and n8 worst-user TTFT — values
   tabulated only on the incumbent's own lane page, and the
   worst-user TTFT at 32K (`124.4`) on **no page at all**. Fix: the
   qf3 control table in the same section —
   `| Context (K) | Solo speed n1 (tok/s) | TTFT solo n1 (s) | Agg @ c8 (tok/s) | Worst-user TTFT @ c8 (s) |` —
   n1 speeds 99/97/93/85/76, n1 TTFT 0.2/3.0/15.2/36.4/98.3, n8 agg
   376/136/35, worst-user TTFT 1.6/25.6/124.4 (a `-` cell is the
   pool's KV_CAP point, never unmeasured coverage).

**Post-fix census: 32 → 9 findings** (`census_postfix.txt`): zero
below-axis markers, zero carrier gaps — the 1571/1571 bijection holds
and the residual 9 are the classified by-design B2 subtable rows
(highlight-condition tables, annex-boot tables, the fp8_cont override
table), each printed with its shown token.

## 4. The law-10 oracle

The argv contract (proven at r333, re-used verbatim): run from repo
root, banks `results/`-prefixed — the generator's `bank_ref()` footer
echoes the as-passed path, so the argv form changes MD bytes.

| Leg | Comparison | Result |
|---|---|---|
| A | HEAD-generator regen vs the HEAD `docs/reports` tree | **0 diffs** — the pre-fix shipped state is generator-owned, zero hand drift |
| B | the r336 generator's regen vs the landed tree | **0 diffs** — the landed bytes are the generator's own output |
| C | old regen vs new regen | **exactly the 20 intended files** (9 queue SVGs + 11 data pages); the other 193 files byte-identical |

Transcript: `oracle.txt`.

## 5. The gate laws (check_currency r336 block)

All derivable — no byte-whitelist for labels (a fixed-form list
cannot enumerate future forms; a new chart class must ship its table):

- **(a)** no `+-` cell bytes anywhere in the reports pages;
- **(b)** no chart marker renders below the plot-box bottom axis line
  (any chart class with markers — circle/square/polygon geometry);
- **(c)** EVERY value label on EVERY chart SVG referenced by a data
  page traces to a numeric cell in a table on the same page
  (sign-aware, label-format tolerance, **no whitelist** — the
  METHODOLOGY table+chart convention is enforced);
- **(d)** every page with a queue chart carries the n2/n3/n4/n8
  companion-table header;
- **(e)** the two r336 tables exist (the comparison + control headers);
- **corpus pin:** 11 data pages, 200 chart SVGs — either count off =
  loud fail (the r314 vacuity family).

**The C6 control's own finding:** the r333 Engine-row law derives both
sides of its comparison from the same `ls` — with a page renamed away,
page-count and row-count drop together and the law stays silent. The
r336 hard pin (11 pages / 200 SVGs, absolute) is the load-bearing
vacuity guard for the reports corpus.

### Negative controls (all six live, machine-captured, full output)

`controls.txt` — every tamper verified on disk before its gate run,
every restore sha-identical after, clean-state re-proof RC 0, ending
`R336_CONTROLS_OK`:

| Control | Tamper | Expected fire | Seen |
|---|---|---|---|
| C1 | the 124.4 control cell → 999.9 | law (c) | 1 HIT, isolated |
| C2 | queue cell `-0.3 s` → `+-0.3 s` (the pre-r336 form) | law (a) + law (c) co-fire (the malformed cell is also a broken carrier) | 2 HITs, both |
| C3 | 1K circle cy 434.3 → 457.9 (below the y=436 axis) | law (b) | 1 HIT, isolated |
| C4 | queue header `@ n3` → `@ n9` | law (d) | 1 HIT, isolated |
| C5 | qf3 control header `Worst-user` → `Worst` | law (e) | 1 HIT, isolated |
| C6 | a data page renamed away | the corpus pin, LOUD | 1 HIT (the r336 pin; the self-consistent r333 law silent, see above) |

## 6. The truthcheck instrument update (drift recorded honestly)

Post-regen the standing `r293_truthcheck` **FAILED 9 checks** — the
instrument held a mirror of the pre-r336 queue-table emission (the
`+{:.1f}` sign-outside-spec form and the 3-column derivation). The
instrument mirrors the generator it verifies, so it was updated in
the same increment: the queue derivation now derives n2/n3/n4/n8 with
`{:+.1f}` — green across all 11 reports.

While there, the two NEW tables were added to the instrument's trace
set — the r293 charter is "every traced value re-derives from the
banked artifacts", and the new tables are bank-derived values: the
**weights-comparison table traces (5 rows)** from the gf8/gm4x conc
batteries and the **qf3 control table traces (5 rows)** from the qf3
conc grid. The chain is now closed at both links: bank → table
(r293), table → chart (gate law c). One wrong-table grab on the way
(an earlier gemma table shares the `| Lane | Context (K) |` prefix)
— the parse keys are the full pinned headers, same bytes the gate
pins.

## 7. Gates + instruments at the final tree

- `leak_sweep` clean (bank-time, pre-add; re-run post-add before push)
- `check_currency` clean `rel/v0.30.0-b70-cert32` incl. the r336 block
  first pass
- `validate_docs` 0 errors / 0 advisories across 29 fork docs
- `R293_TRUTHCHECK_OK` 11 reports (incl. the two new table traces)
- `R318_FIXREVERIFY_OK` 12/12
- census `TOTAL_KINDS=3`, hit kinds unchanged
- ruff clean on all touched python tools

Transcript: `instruments_at_head.txt`.

## 8. Files changed (23)

- `tools/ar/p139/p139_report.py` — the five r336 edits (signed floor +
  `y_from_zero=False`; in-spec signed cell + n3 column; the
  comparison table; the control table)
- `tools/check_currency.sh` — the r336 gate block
- `tools/ar/r293_truthcheck.py` — the queue mirror fix + the two new
  table traces
- `docs/reports/` — 20 regenerated files (9 queue SVGs + 11 data
  pages; 413 lines added / 399 removed; README + METHODOLOGY and the
  other 191 files byte-identical)

Full census: `changed_files.txt`.

## 9. Records re-told in the same PR

Evidence totals (derived by check_currency, verified at the tree):
**317 evidence dirs / 288 VERDICTs of record** — both claim sites
re-told. CHANGELOG heading span r308–r336 + the r336 bullet; the
Standing-state extension; the STATUS_HISTORY P6.52 ledger row (r336
clause + bank path, paren-balance re-verified); both archive rows
(MIGRATION_HISTORY, TESTING_HISTORY) extended with the r336 bank path
+ clause.

With r336 the chart/table dimension of the deep-truth sweep is
CLOSED: every chart marker is inside its plot, every chart label
traces to a same-page table cell, every new table re-derives from the
banked conc batteries, and all of it is gated.
