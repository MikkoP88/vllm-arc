# r341 — the config/constants class + the METHODOLOGY page: the table census closes

**Date**: 2026-12-03 · **Phase**: P6.52 docs/gates quality · **Leg**: r341
**Status**: COMPLETE — every table on every walked page (260/260 across
the 13 files of docs/reports) now traces bank-ward or pins to
independent config bytes; the table-coverage dimension of the deep-truth
sweep closes with ZERO residue and ZERO by-design exceptions.

## 1. The discovery — the r340 residue + one page nobody walked

The r340 landing scoped its 24-table data-page residue (the
config/constants class) for r341. Executing that scope started with a
walk of EVERY page the corpus holds — and found that docs/reports
contains exactly 13 markdown files, of which the r340 census walked
the 11 data pages: **METHODOLOGY.md**, a walked page linked from the
README's Cross-cutting section, held **4 tables with ZERO r293
coverage** (the identity table, the metric definitions, and the two
Experience-header band legends). The r340 census never saw it because
its scope was the data pages only; the instrument's 13-report walk
named METHODOLOGY nowhere. The r338 pattern one level up: a page
counts as covered once any of its content traces, and a page nobody
enumerates rides along forever.

The scope extension for r341: the config/constants residue (24 data
pages tables) + the METHODOLOGY page (4) = **28 tables**, on top of
the r340-landed 232.

## 2. The census (232/28 → 260/0)

`census.txt` holds the mechanical census — every markdown table on
every walked page (13 pages, 260 tables), classified against r293's
page-scoped coverage in two modes:

- **PRE (the r340-landed instrument)**: 232 traced / 28 untraced —
  the 24 data-page config/constants tables plus METHODOLOGY's 4.
- **POST (r341)**: **260/0 — no residue.** The bank → table → chart
  chain holds for every table on every walked page.

Census self-audits, recorded honestly:

- **METHODOLOGY at PRE is classified by PAGE SCOPE, not by key
  collision**: the instrument already held an `| Field | Value |` key
  (the gemma annex posture tables), so a naive key-in-header rule
  would have called the identity table "traced" at PRE — false. The
  census keys are scoped per page class (data / README /
  METHODOLOGY), and METHODOLOGY's PRE key list is empty because the
  page's zero-coverage status is a property of which checks ran, not
  of which header bytes exist anywhere in the instrument.
- The census's own rev-1 catch: the first cut's README ladder key
  (`| Config | 1K | 8K | 32K | 64K | 128K |`) matched only the qwen
  pair — the gemma ladders ship WITHOUT the 64K rung (gemma never
  measured 64K on the main boots), so rev-1 printed the two gemma
  ladders as a false residue. Caught by reading the residue against
  the r337 record (all four ladders trace via check_readme_ladders,
  control-proven at landing); the key was fixed to the common prefix
  (`| Config | 1K | 8K | 32K |`) BEFORE any number was banked.

## 3. The instrument — three check families in r293 (13 → 16 reports)

`tools/ar/r293_truthcheck.py` gains three families and the walk grows
from 13 to 16 checked reports:

- **`check_kvdt_cliffs`** — the two capacity-cliff tables re-derived
  BANK-WARD (the one derivable class): the pool column from the
  banked chain via `pool_of_src` (the generator `pool_of` mirror,
  already control-proven for the ladder pool column — completion-bank
  precedence, owner bank, posture line, serve.log echo), the five
  cap columns as whole-pool arithmetic `pool // (ctx + 664)` (the
  600-token request budget + 64-token scheduler slack), the source
  label from the same chain the ladder uses, the all-dash refusal
  row with the generator's `gkv_auto16` BOOT_FAIL source override,
  and the `CLIFF_POOL_FACTS` terminal fallback mirroring the
  generator's last resort. 10 qwen rows + 8 gemma rows, first-diff
  failures naming the row.
- **`check_config_pins`** — the pinned class (the r338
  pinned-lane-list convention: independent bytes, not re-derivation,
  because constants and config prose have no upstream artifact to
  re-derive from): the **18 UX band legends** (9 lane pages × 2)
  pinned at the generator's `SPEED_BANDS`/`TTFT_BANDS` constants; the
  **2 dtype Category menus** and **2 config-delta tables** pinned at
  the shipped CURRENT-era bytes — with every cell name the prose
  cites existence-checked against the banks (`_banked_cells` + the
  `tq_*` wildcard; all 25 candidate cells verified banked before the
  first run).
- **`check_methodology`** — the page joins the walk: the identity
  table and the metric definitions pinned byte-exact, with every
  `results/` bank the Banks row cites existence-checked and the two
  named harness files verified present; the two Experience-header
  legends pinned at the same band constants.

First-run: all 28 tables trace — **coverage, not corruption**, the
fourth consecutive leg of the pattern (r338, r339, r340, r341: no
drift ever existed in the shipped bytes; the defects were coverage).

The instrument's own rev-1 incident, caught by its own first run: the
new block defined `POOL_FACTS` — **a name r293 already held** (the
r138-solo era-fixed pools at :109, feeding `trace_kvdt_row`), and the
redefinition made the ladder check format a tuple into `"{:,}"`,
crashing the run loudly on the qwen kv page. A loud crash before any
green is the failure mode you want; renamed `CLIFF_POOL_FACTS`, and
the second run was fully green. Recorded here rather than silently
absorbed.

## 4. Negative controls (seven live, machine-captured)

`controls.txt` — the rev-2 transcript; every tamper verified ON DISK
before its tool run, FULL r293 output captured per control, every
restore sha-verified byte-identical, clean-state re-proof of r293
(16 reports) AND check_currency RC 0, ends R341_CONTROLS_OK:

- **C1** — DISCRIMINATING (the overhead constant): the qf3 @1K cap
  235 → 389 is exactly the no-overhead derivation (398,363 // 1024);
  only the `+ 664` implementation distinguishes them. Fires naming
  row 0. **The session-footprint arithmetic is proven, not assumed.**
- **C2** — the pool cell (398,363 → 397,363): the banked-chain
  derivation broken. Fires.
- **C3** — a UX-band legend row at ONE of the 18 sites. Fires naming
  the page + table + row.
- **C4** — a Category-menu fact cell (maxlen 40960 → 40961). Fires on
  the pinned bytes.
- **C5** — DISCRIMINATING (the row-confusion trap): the kvauto131
  delta row's max_model_len 131072 → 262144 is exactly the kvauto
  row's value — what a cell-mis-keyed mirror would print. Fires.
- **C6** — METHODOLOGY identity, the NEW-coverage proof: the Engine
  row's certified image cert32 → cert31 (the stale-image class).
  r293's identity pin fires — and the **gate capture** records that
  check_currency is CLEAN on the tampered tree (rc=0): the currency
  laws pin the main-doc `Certified release: **tag**` anchors, not the
  METHODOLOGY Engine-row image tag. Before r341 a stale image tag on
  this page passed every standing gate; now it is pinned.
- **C7** — structural: the cliff header renamed → the table-missing
  fail (the parse must not fall through to a later table silently).

**rev-1 recorded honestly**: C7's second signature quoted the
`_pinned_table` missing-branch form while `check_kvdt_cliffs`'s own
missing branch prints the simpler message — the instrument FIRED
correctly on rev-1 (the fail line is in the rev-1 stdout) and only
the capture expectation was wrong (the r340 C2b class: a capture
defect, not an instrument defect). Signature fixed, full battery
re-run: rev-2 all 7 HIT / 0 MISS / 0 RESTORE_BAD.

**Unexercised-but-faithful branches, disclosed**: the
`CLIFF_POOL_FACTS` fallback (every shipped cliff row's pool comes
from the banked chain — the all-dash row's source from the
`gkv_auto16` override; the fallback carries the generator's exact
semantics); the `_pinned_table` missing-branch (C7 exercises
`check_kvdt_cliffs`' own branch; the pinned-table branch is the same
construction); the bank/cell existence checks' failure mode (a bank
rename or cell deletion — unexercisable by a control because banks
are immutable by law; the checks stand as the only tripwire).

## 5. Why no law-10 oracle legs and no new check_currency law

r341 touches ZERO corpus bytes: the changed files are ONE tool (the
instrument) + records + this bank; `docs/reports/` is byte-identical
to the r340 landing (every control tamper was sha-restored
byte-identical) — the corpus-ownership law needs no regen oracle when
the generator is untouched. No new gate law: the cliffs re-derive
bank-ward in r293 (running standing), the pinned class is r293's own
trace (a carrier law would add nothing — these cells carry no chart
labels), and the C6 capture shows the one currency-sensitive cell
outside the gate's anchors is now pinned in r293 rather than
duplicated as a second gate law.

## 6. Gates + instruments at the final tree

- `check_currency`: clean rel/v0.30.0-b70-cert32 (clean-state
  re-proof in the controls transcript; full gate trio re-run before
  the PR).
- `validate_docs`: 0 errors / 0 advisories across 29 fork docs.
- `leak_sweep`: clean at bank time and post-add (full pattern set,
  rc read from file — never through a pipe).
- r293: **R293_TRUTHCHECK_OK 16 reports**.
- r318: R318_FIXREVERIFY_OK 12/12.
- r319: census TOTAL_KINDS=3, hit kinds unchanged.
- ruff: the edited instrument clean under the repo face.

`instruments.txt` holds the captured runs.

## 7. Files changed

- `tools/ar/r293_truthcheck.py` — `check_kvdt_cliffs` +
  `check_config_pins` + `check_methodology` + the
  `CLIFF_POOL_FACTS`/band/menu/delta constants + wiring.
- Records: `README.md` + `docs/TESTING-arc.md` claim sites (322/293);
  `CHANGELOG.md` (bullet + heading span r308–r341); the P6.52 ledger
  row + both archive rows extended.
- This bank.

With r341 the table-coverage dimension of the owner MAJOR DIRECTIVE's
deep-truth sweep is CLOSED CORPUS-WIDE: 260 of 260 tables on all 13
walked pages trace — measured cells re-derive from the banked faces,
capacity cliffs from the banked pools, config/constants pin to
independent bytes with their named cells and banks existence-checked
— and every chart label carries in a same-page table (r336/r337).
There is no untraced table class left in the reports corpus.
