# r338 — the README summary-table bank-ward trace

**Date**: 2026-12-03 · **Phase**: P6.52 docs/gates quality · **Leg**: r338
**Status**: COMPLETE — the bank → table link closed for the last
untraced table class in the reports corpus.

## 1. The discovery — the r337 self-audit

The r337 landing claim says "every table cell traces bank-ward through
r293". Auditing that claim mechanically against the index page found
it OVERREACHED: r293's README coverage (r337) is the four ladder
tables only — the TWO SUMMARY TABLES (the per-config leaderboards,
10 cols × 6 qwen rows + 11 cols × 3 gemma rows) had ZERO bank-ward
trace. Every measured cell there — peak decode, per-user @ c8, agg @
c8, tokens/hr, TTFT max, the outcome and annex cells — was carried
chart-ward (law c, the bars draw the c8 columns) but nothing re-derived
it bank-ward. A drifted summary cell would have passed every standing
gate and instrument. This increment closes that gap and records the
r337 overreach honestly.

**r337 errata, recorded here (its bank is immutable)**: the r337
VERDICT §10 heading says "Files changed (11 + this bank)" — the list
it heads names 10 tracked files + the bank; the heading overcounts by
one. Cosmetic; the bank's changed-files census (changed_files.txt)
is correct.

## 2. The census (0 → 84 of 93 cells)

`census.txt` — the two summary tables hold 93 cells (60 + 33).
pre-r338: 0 traced (`git show HEAD:tools/ar/r293_truthcheck.py` holds
no summary check). post-r338: **84 traced** — 27 pinned-config
(Report link / Precision / MTP), 45 measured/derived-from-measured
(Peak decode, Per-user @ c8, Agg @ c8, Tokens/hr, TTFT max), 9
artifact (Outcome, read from the banked outcome.txt records), 3 annex
(the gm4 measured+pool form, the gf8/gm8 outcome forms).
**9 untraced BY DESIGN**: Chat capacity — the uc_verdict
recommendation (interpolated concurrency prose derived from the
threshold tables), whose own carrier is each lane page's capacity
tables; re-implementing the recommendation engine is not a truth
trace. The scoping is stated in the instrument's ok() lines.

## 3. The instrument — check_readme_summary (r293)

`tools/ar/r293_truthcheck.py` gains `check_readme_summary()` +
helpers, mirroring the generator's own derivations exactly:

- **Peak decode** — max over the lane's CONFIGS rungs of the same
  solo-face precedence `solo_face` uses (completion-bank r138 face
  first, else the first footer conc bank's valid n1 face), formatted
  `"{:.1f} tok/s @ {}K"` with the argmax rung.
- **Per-user / Agg / Tokens/hr / TTFT max @ c8** — the first footer
  bank's `c8192 n8` conc face (the generator's `load_conc`
  argv-order precedence): `"{:.1f}"` / `"{:.0f}"` / the `_hr_col`
  mirror on the RAW `agg_tps_wall` / the `ttft_fmt` mirror.
- **Outcome** — the generator's `outcome()`: first footer bank
  holding the cell's outcome.txt.
- **128K annex** — the annex conc-1 face at 131072 →
  `"{:.1f} tok/s solo · cap {}"` (cap = the standing `kv_pool`
  derivation floored by 131072 + the pinned OVERHEAD 664; all banks
  agree on the gm4x pool 288,972 → cap 2), else the outcome record.
- Config facts (link/quant/MTP) are compared against the pinned lane
  list — the generator's CONFIGS strings.
- The parse key is the FULL header line, byte-exact (`grep`-style
  whole-line equality): the qwen header is a strict prefix of the
  gemma header, so prefix matching would mis-grab (the r336
  full-header parse-key law).

Both tables trace first-run — **no drift existed in the shipped
bytes**; the defect was coverage, not corruption. The instrument now
covers **13 reports**.

## 4. The gate law (g)

`tools/check_currency.sh` r338 block: the two summary header rows
pinned byte-exact (the qwen form and the gemma form). The summary
tables ARE the @ c8 bars' carrier (the bars sentence names their
columns); law (c) checks cells, not headers, so a dropped/reworded
summary header would strand the bars' provenance prose silently.
**The law's own collision defect, caught pre-run and recorded
honestly**: my first cut grepped the qwen form as a substring — the
gemma header line CONTAINS the qwen form as a prefix, so a
qwen-only-header loss would have stayed green (exactly the r337 C2
rev-1 class). Fixed with whole-line matching (`grep -x -F`), and the
C2 control below is precisely that collision scenario.

## 5. Negative controls (seven live, machine-captured)

`controls.txt` — every tamper verified ON DISK before its tool run,
every restore sha-verified byte-identical, FULL output captured,
clean-state re-proof of BOTH tools RC 0, transcript ends
R338_CONTROLS_OK:

- **C1** — a measured cell broken from its banked face (qf3
  Per-user 37.9 → 37.0): r293 fires naming row+col, exits FAIL.
- **C2** — the QWEN header reworded while the gemma header (which
  contains the qwen form as a substring) stays live: **law (g) fires
  on the gate** (the `-x` collision fix proven on the exact trap
  scenario); r293 co-fires on its byte-exact header parse (recorded).
- **C3** — the gemma header reworded: law (g) fires on the gemma
  form.
- **C4** — the derived Tokens/hr cell broken (490K → 480K): r293
  fires.
- **C4b** — the DISCRIMINATING control: 490K → **489K**, the exact
  value a WRONG rounded-cell derivation would print (136 × 3600 =
  489.6K → int 489); only the raw `agg_tps_wall` (136.30 → 490K)
  distinguishes them. r293 fires — the raw-value derivation is
  proven, not assumed.
- **C5** — the gm4 annex cell broken (28.4 → 29.9 tok/s solo): r293
  fires on the annex column.
- **C6** — an Outcome cell broken from its banked record (FACES_OK →
  FACES_FAIL): r293 fires on the artifact column.

## 6. Why no law-10 oracle legs

r338 touches ZERO corpus bytes: the changed files are two tools (the
instrument, the gate) + records + this bank. `docs/reports/` is
byte-identical to the r337 landing (verified by `git status` — no
docs/reports modification in this increment). The corpus-ownership
law needs no regen oracle when the generator is untouched.

## 7. Gates + instruments at the final tree

- `check_currency`: clean rel/v0.30.0-b70-cert32, incl. the r338 law
  first pass.
- `validate_docs`: 0 errors / 0 advisories across 29 fork docs.
- `leak_sweep`: clean at bank time and post-add.
- r293: **R293_TRUTHCHECK_OK 13 reports** (summary tables trace).
- r318: R318_FIXREVERIFY_OK 12/12.
- r319: census TOTAL_KINDS=3, hit kinds unchanged.
- ruff: the edited instrument clean under the repo face.

`instruments.txt` holds the captured runs.

## 8. Files changed

- `tools/ar/r293_truthcheck.py` — `check_readme_summary()` + helpers
  + wiring.
- `tools/check_currency.sh` — the r338 law-(g) block.
- Records: `README.md` + `docs/TESTING-arc.md` claim sites (319/290);
  `CHANGELOG.md` (bullet + heading span r308–r338); the P6.52 ledger
  row + both archive rows extended.
- This bank.

With r338 the r337 landing claim is now TRUE as stated: every
measured, artifact, and config cell on every walked page's tables —
data pages AND index page, ladders AND summaries — traces bank-ward
through r293, with the one by-design exception (the recommendation
column) stated in the instrument's own output.
