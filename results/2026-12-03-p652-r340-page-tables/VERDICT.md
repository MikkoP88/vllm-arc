# r340 — the data-page table census + the measured-class bank-ward trace

**Date**: 2026-12-03 · **Phase**: P6.52 docs/gates quality · **Leg**: r340
**Status**: COMPLETE — every measured table on the 11 data pages traces
bank-ward; the table census is 226/250 with the residue exactly the
config/constants class (the r341 scope).

## 1. The discovery — the r339 self-audit, at the table level

The r338/r339 landing claims said the bank → table → chart chain "holds
at every link on every walked page". Auditing that claim at the TABLE
level rather than the page level — a mechanical census of every markdown
table on the 11 data pages against the instrument's actual parse keys —
found **78 tables with ZERO bank-ward trace** (PRE 172/78 of 250). The
r293 coverage was page-keyed: a page counted as walked once any of its
tables traced, so whole table families rode along untraced:

- the **44 per-preset concurrency grids** — the qwen kv page's 20 TQ
  tables (4 presets × 5 rungs) + 15 MX tables (3 dtypes × 5 rungs), and
  the gemma kv page's 9 MX tables (3 dtypes × 3 rungs) — the very grids
  the r336/r337 chart-carrying tables were built from;
- the **9 System-throughput Condition tables** (one per lane page) plus
  their tokens/hour prose;
- the **1 gemma 64K closure table** (4 rows, not-ok branches included).

The r338/r339 pattern again: **coverage, not corruption** — all 54
measured tables traced FIRST-RUN once the mirrors landed. And the
blind-spot observation (the r337 C4 carrier-collision class, this time
live at the gate): a drifted Condition Peak cell (179 → 182 tok/s)
passes every standing gate CLEAN — the agg-ctx chart's "179" label
double-traces through the conc-sweep table's own 179 cell, so law (c)
cannot see the Condition drift. Only the bank-ward trace catches it.
The C2 gate capture documents this live — the r340 thesis in one line.

## 2. The census (172/78 → 226/24)

`census.txt` holds the mechanical census — every markdown table on the
11 data pages (250 total), classified against the instrument's actual
parse keys, the match rule verified against every parse site:

- **PRE (the r339-era key set)**: 172 traced / 78 untraced.
- **POST (r340)**: 226 traced / 24 untraced — the 54-table delta exactly
  the measured class (44 grids + 9 Condition + 1 closure).
- The **24-residue classified mechanically** (the r341 scope): 18
  Speed/TTFT user-experience legends (9 pages × 2), 2 dtype Category
  menus, 2 capacity-cliff tables (pool sizes + per-rung session caps),
  2 config-delta tables (copyable env deltas) — the config/constants
  class, derived from banked config and standing derivations rather
  than conc faces.

Census self-audits, recorded honestly:

- the rev-1 key list **dropped** `| Context | Pool capacity (sessions)
  |` — a standing r293 key — putting the 9 KV-pool capacity tables
  in the residue (163/87 → 217/33); corrected before any number was
  quoted anywhere. Rev-2 (the banked census): 172/78 → 226/24.
- the earlier discovery walk printed **171/79**, but the bank census
  PRE is **172/78**: the walk's key list missed the qch full-header
  key, whose Context (K) overlay table is a false positive in the walk
  (it IS traced — by the standing qf3-control qch check).
- scoping arithmetic corrections to the discovery prose: the measured
  class is **54 tables** (44 + 9 + 1), not "44"; the config/constants
  remainder is **24** (18 + 2 + 2 + 2), not "29".

## 3. The instrument — `check_kvdt_conc` + `check_kvdt_64k` + `check_sys_tp` (r293)

`tools/ar/r293_truthcheck.py` gains three table families and two
primitives:

- **`check_kvdt_conc`** — the 44 per-preset grids, mirroring the
  generator's `_mx_conc_lines` row-for-row: `conc_grid` (the t0.0
  rungs of the lane's owner bank), the `cok` face filter,
  `base = ng[1]` for the scaling-efficiency denominator, the 8-column
  row (`ttft_str` mean/max, per-user mean/min at `{:.1f}`, aggregate
  `{:.0f}`, efficiency `%.0f%%`, ITL p90 `{:.1f}`), failed rows as
  dashes, the refusal branch (a non-TQ MX pair with banked faces but
  zero served → the page's refusal-summary table, the count from the
  new all-temperatures `conc_face_count`), and byte-exact heading
  anchors (`### \`{preset}\` — {model} — {ctx}K context` for TQ,
  `### \`{dtype}\` — {model} — {ctx}K context` for MX). First-diff
  failures name lab + ctx + row.
- **`check_kvdt_64k`** — the gemma 64K closure (4 pinned rows),
  mirroring the generator's branch order exactly: a served row from
  the n1 face + `conc_t1_solos` + `itl_median`; `cv == 131072` with no
  served face → `"refused"`; banked faces but zero served →
  `"decode-refused"` + the vacuous note with the all-temps count;
  zero banked faces at a lower cv → the plain dash row; the Outcome
  column from the full bank list.
- **`check_sys_tp`** — the 9 Condition tables + tokens/hour prose: the
  rows from the banked conc faces, and the prose derived from the
  **RAW peak aggregate** (the `_fmt_hourly` mirror:
  179.397… × 3600 → `645.83 K tokens/hour`), never from the rounded
  table cell.
- **primitives**: `itl_p90` (p90 = max over the p50-present error-free
  requests — the generator's `itl_agg` semantics) and
  `conc_face_count` (counts ALL temperatures — the generator's
  same-named helper).
- **bank-scope soundness**: the generator scopes the kv pages' banks
  to `banks[1:]` (`owner_banks`); r293's `conc_grid` walks the full
  footer bank list. Verified mechanically: the footer's banks[0]
  (r287-complete) holds ZERO conc faces for every TQ/MX cell on both
  pages, so the full-footer owner ≡ the generator's scoped `cell_owner`.
- **unexercised-but-faithful branches, disclosed**: the
  refusal-summary branch (no all-dead MX pair ships post-r278; the
  pinned refusal-note shorts carry the generator's exact forms), the
  plain-dash 64K branch (no lower-cv zero-face row ships), and the
  "nan" ITL forms (every shipped face holds a p50-present request).
  All carry the generator's exact semantics.

First-run: all 54 tables trace (`ok … preset conc tables trace (35
tables…)`, `… (9 tables…)`, `64K closure table traces (4 rows)`, and
the 18 sys-tp + prose ok lines across the 9 lane pages). The
instrument still covers **13 reports**.

## 4. Negative controls (seven live, machine-captured)

`controls.txt` — the rev-3 transcript; every tamper verified ON DISK
before its tool run (a failed tamper marks MISS and SKIPS the run — no
vacuous firing), FULL r293 output captured per control, every restore
sha-verified byte-identical, clean-state re-proof of r293 AND
check_currency RC 0, ends R340_CONTROLS_OK:

- **C1** — a TQ measured cell (turboquant_k8v4 1K n1 TTFT mean
  0.21 → 0.29): fires naming lab + ctx + row.
- **C2** — a Condition Peak cell (179 → 182 tok/s): fires. **The gate
  capture**: check_currency on the C2-tampered tree is CLEAN (rc=0) —
  the double-carrier blind spot, observed live (§1).
- **C2b** — DISCRIMINATING (the C4b pattern): the prose 645.83 →
  644.40 K is exactly the WRONG rounded-cell derivation
  (179 × 3600 = 644,400); only the raw-agg implementation
  distinguishes them. Fires quoting the raw-derived prose — **the
  raw-agg derivation is proven, not assumed**.
- **C3** — DISCRIMINATING (column mapping): the n3 per-user mean cell
  → the row's own per_user_min (54.6) — exactly what a min-into-mean
  mirror would print. Fires.
- **C4** — DISCRIMINATING (face count): the vacuous note 0/2 → 0/1 —
  exactly the t0.0-only count. Fires; the all-temps `conc_face_count`
  proven.
- **C5** — DISCRIMINATING (the 128K branch): `refused` → `-` on the
  gkv_m8x131 row — exactly what a missing `cv == 131072` branch would
  print (zero banked faces at 131072). Fires.
- **C6** — structural: a per-preset heading renamed → the
  heading-absent fail (the parse must not fall through to a later
  table silently).

**rev-1/rev-2 incidents, recorded honestly**: (a) C6's signature was
wrong pre-run (the fail message quotes the OLD heading; `8K ctx` is not
a substring of `8K context`) — caught before any run and fixed. (b)
rev-1's C2b "FAILED": r293 DID fire, but the expected signature quoted
the tampered page bytes while the fail message quotes the DERIVED
prose — a capture defect, not an instrument defect; fixed and re-run.
(c) rev-1's C2 expectation said the gate would "co-fire" — wrong: the
gate is clean on the tamper (the double-carrier); re-framed as the
documented blind-spot finding. (d) rev-2's C5 still MISS: the perl
tamper never landed — `\Q..\E` does NOT shield `@` interpolation in
the pattern source (a bare `@128K` in the cell text is silently
swallowed as an empty array: no match, no error), proven by
step-tests T1–T4 plus byte dumps of both strings; **the tamper path
was replaced with a binary python helper** (bytes in / bytes out,
ASCII-path argv) → rev-3 all 7 HIT.

## 5. Why no law-10 oracle legs and no new check_currency law

r340 touches ZERO corpus bytes: the changed files are ONE tool (the
instrument) + records + this bank; `docs/reports/` is byte-identical
to the r339 landing (the corpus-ownership law needs no regen oracle
when the generator is untouched — and every control tamper was
sha-restored byte-identical). No new gate law: law (c) already ties
every chart label to a same-page table cell, and the C2 gate capture
proves law (c) is structurally BLIND to a drifted table cell whenever
another same-page cell carries the same value — a second carrier law
would add nothing. The bank-ward trace IS this increment's gate,
running standing in r293.

## 6. Gates + instruments at the final tree

- `check_currency`: clean rel/v0.30.0-b70-cert32 (clean-state re-proof
  in the controls transcript; full gate trio re-run before the PR).
- `validate_docs`: 0 errors / 0 advisories across 29 fork docs.
- `leak_sweep`: clean at bank time and post-add.
- r293: **R293_TRUTHCHECK_OK 13 reports**.
- r318: R318_FIXREVERIFY_OK 12/12.
- r319: census TOTAL_KINDS=3, hit kinds unchanged.
- ruff: the edited instrument clean under the repo face.

`instruments.txt` holds the captured runs.

## 7. Files changed

- `tools/ar/r293_truthcheck.py` — `itl_p90` + `conc_face_count` +
  `check_sys_tp` + `check_kvdt_conc` + `check_kvdt_64k` + wiring.
- Records: `README.md` + `docs/TESTING-arc.md` claim sites (321/292);
  `CHANGELOG.md` (bullet + heading span r308–r340); the P6.52 ledger
  row + both archive rows extended.
- This bank.

With r340 the bank → table → chart chain holds for every MEASURED
table on every walked page — data pages and index page alike: ladders,
summaries, per-preset grids, Condition tables, and the closure all
re-derive bank-ward through r293. The remaining 24 tables are exactly
the config/constants class, scoped for r341.
