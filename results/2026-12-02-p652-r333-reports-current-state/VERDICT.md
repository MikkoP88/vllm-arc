# r333 — the reports-corpus current-state sweep (P6.52)

**Date:** 2026-12-02
**Increment:** r333 (extends the r328 owner current-state directive, via
r331/r332, to the last uncovered main-doc surface)
**Scope:** the eleven generated data pages under `docs/reports/`
(`*.md` minus `README.md` / `METHODOLOGY.md`) plus their generator
(`tools/ar/p139/p139_report.py`) and the currency gate
(`tools/check_currency.sh`)

## VERDICT

**GREEN.** The eleven generated data pages — the last main-document surface
still presenting cert31 as the image of record — now state the current
certified release (`vllm-arc:v0.30.0-b70-cert32`) as the engine of record at
every identity site, with capture provenance preserved per the config-parity
law. The fix is generator-side (the corpus is generator-owned; hand edits
would be regen-clobber), proven behavior-preserving by the law-10 flag-off
oracle (213/213 files, `diff -r` exit 0), and held by five machine-proven
gate laws in `check_currency` (five negative controls, every expected law
fired, every restore byte-identical). All instruments green at the final
tree.

## The defect

The r331 and r332 sweeps covered the twelve MAIN docs — `docs/reports/`
README and METHODOLOGY among them — but the eleven DATA pages were never in
any census, and they still led with cert31 as the image of record: Engine
identity rows ("image v0.30.0-b70-cert31 — the certified release"),
heading/paren provenance stamps ("(r290, cert31)"), bold headline and
fix-attribution stamps ("**The cert31 headline:**", "**Cert31 fixes it**:"),
era labels ("cert31-era", "Era note"), and prose leading with the
capture-era image. The full-token-net census over the shipped pages found
496 hits; the era class alone held 29 members.

## The census (full token net, match-token display)

Per the census-display law (matched token + ±45 chars of true context,
never a head-truncated line) and the net-level lesson of r332 (a curated
token net repeats the display trap one level up — sweep the FULL token
space in one pass): every `certNN` (NN 1–31, cert32 excluded), `buildNN`
(build34 excluded), and the era-words `era / versus / vs / older / previous
/ prior / legacy / superseded / incumbent / pre-cert / post-cert`, across
all eleven pages. Full census banked as `census.txt`.

| Metric | Before (shipped pages) | After (r333 pages) |
| --- | --- | --- |
| Total hits | 496 | 347 |
| era | 29 | 0 |
| certNN (origin) | 144 | 24 (all classified below) |
| versus / vs | 285 | 282 |
| incumbent / legacy / superseded | 60 | 41 |
| older / previous / prior / pre-cert / post-cert / buildNN | 0 | 0 |

## The fix — generator-side, under P139_CURRENT=1

The data pages are p139 generator output: a hand edit is a regen-clobber
waiting for the next regeneration, so the r333 fix lives in
`tools/ar/p139/p139_report.py` behind a new `P139_CURRENT` env flag (~30
emission sites), so the shipped pages are REPRODUCIBLE bytes:

- Engine identity rows now state `image v0.30.0-b70-cert32 — the certified
  release; every default-posture face unchanged on it (capture provenance
  below)`; the qwen/gemma KV pages carry the corresponding current-release
  clause with the default-silent-only-engine-delta fact.
- Heading/paren provenance stamps drop the origin cert ("(r290)" not
  "(r290, cert31)"); the fixed-in/attribution stamps speak the technical
  fact ("**Fixed in the current release**:", "**The headline:**") — the
  lossless law verified against CHANGELOG before each drop: the cert10
  "AR overlay" comment became "the quantized-AR layer" (the cert10
  quantized-AR entries hold the origin), "native-certified since cert27"
  became "native-certified" (the cert27 entry holds "all three MX lanes
  native").
- The "Era note" blockquotes became "Provenance note" blockquotes that
  point at the holding bank without the era frame; "-era" suffixes are
  gone; the r287/r288/r290 re-measurement phrases drop "on cert31".
- The config-block invocation comments keep the banked capture image as
  the head (the r293 truthcheck form pin — see below) and append the
  current-release reproduce clause: "# image vllm-arc:v0.30.0-b70-cert31 ;
  2026-11-30 ; TP2 on 2x Arc Pro B70 ; reproduce on
  vllm-arc:v0.30.0-b70-cert32 (byte-identical default posture)"
  with `ARC_IMAGE` and the copyable `--entrypoint` invocation pointing at
  the current release.
- README/METHODOLOGY: the CURRENT branches ADOPT the r328-landed forms
  byte-exactly (the shipped-tree discovery — those two pages carried r328
  hand-edits the flag-off regen lacked). Result: all THIRTEEN reports files
  (the 11 data pages plus README and METHODOLOGY) are now byte-identical to
  the `P139_CURRENT=1` regeneration — the corpus is fully generator-owned
  again, zero hand-edit drift (proven in `oracle.txt`).

## The oracle (law 10: refactors of shipped generators are proven
behavior-preserving)

Old generator (git HEAD, pre-r333) vs new (r333), identical 8-bank argv,
`P139_R287=1 P139_CERT32=1` and `P139_CURRENT` unset on both sides:
**213 files vs 213 files, `diff -r` exit 0, zero diff lines** — the
flag-off emission is byte-identical to the pre-r333 generator. Banked as
`oracle.txt` (fresh run at the final generator state, after every edit).

## The r293 form-pin resolution

The first CURRENT comment form ("# capture image …") broke the r293
truthcheck's pinned `# image (\S+) ;` regex — the check compares the
invocation comment against the BANKED capture image per the config-parity
law. Resolution: the capture-provenance head is preserved byte-exactly and
the current-release clause is appended, never substituted. The instrument
proves the resolution: `R293_TRUTHCHECK_OK: 11 reports` at the final tree.

## The gate — five laws in check_currency (r333 block)

Derivable-first where the slot is structured (a byte list cannot enumerate
a future cert25 form), byte bans for the eliminated classes, scoped to the
eleven data pages:

| Law | Form | Class |
| --- | --- | --- |
| (a) | every "Engine" identity row states `v0.30.0-b70-cert32`; the row/page derivation (11/11) is re-derived each run and an empty or short derivation fails LOUD | derivable (r314 vacuity family) |
| (b) | no `^##` heading carries an origin-cert token | derivable |
| (c) | no bold segment carries an origin-cert token | derivable |
| (d) | no `(rN, certNN)` provenance paren names an origin cert | derivable |
| (e) | zero `-era ` suffix tokens, zero `Era note` labels | byte ban, zero tolerance |

The legitimate residue classes pass by construction: the capture-provenance
invocation comments (law-free slots), the superseded-cert28 bank pointers,
the in-page history sentences, the addendum provenance line — none of these
sit in an Engine row, heading, bold segment, or provenance paren.

## The controls (machine-captured, `controls.txt`)

Five negative controls, each: pre-tamper anchor verified (count 1) → tamper
landed → tamper verified on disk → gate run → RC + HIT lines captured →
restore → restore verified byte-identical (sha256). Expected law fired in
every control; clean-state re-proof RC 0 at the final tree.

| Control | Tamper | Laws fired | RC |
| --- | --- | --- | --- |
| C1 | Engine row `cert32` → `cert31` | (a) isolated | 1 |
| C2 | heading `(r290)` → `(r290, cert31)` | (b) + (d) | 1 |
| C3 | `**The headline:**` → `**The cert31 headline:**` | (c) isolated | 1 |
| C4 | `the r240b bank` → `the r240b-era bank` | (e) isolated | 1 |
| C5 | one Engine row deleted | vacuity branch LOUD ("10 vs 11", r314 family) | 1 |

**Rev-1 incident, recorded honestly:** the first control-script revision
had its C5 tamper-verify polarity inverted (row ABSENCE proves the deletion
landed; the script treated absence as the abort condition) and its abort
branch skipped the restore — leaving one data page tampered for ~2 minutes
mid-control. The gate itself caught it (the clean-state re-proof correctly
returned RC 1 STALE), the page was restored byte-identical from the
regeneration source (sha256-verified), and the revision-2 script verifies
polarity correctly and restores on every path. The banked `controls.txt` is
the revision-2 run: `R333_CONTROLS_OK`.

## The residue classification (every residual hit classified from its
SHOWN token)

347 hits remain, zero era-framing members:

- **certNN — 24** = 12 capture-provenance invocation comments (the banked
  capture image per the config-parity law, each with the reproduce-on-cert32
  clause appended) + 9 "superseded cert28 conc banks" pointers, each naming
  its `results/` bank path + 2 in-page history sentences (the gemma KV
  page's r240b/r240c refusal-record history) + 1 addendum provenance line
  ("capture provenance cert31, the numbers stand. cert32 adds an opt-in
  continuation override").
- **vs — 260 / versus — 22** = chart captions ("throughput vs context
  length") and lane-comparison headings ("FP8 versus native MX KV") —
  measurement vocabulary, not era framing.
- **incumbent — 19** = the fp8 incumbent-LANE term ("fp8_e4m3 remains the
  incumbent") — the dtype-menu comparison term, retained by the r331/r332
  classification.
- **legacy — 4** = the legacy probe-rows data label (the two-rung probe
  reads).
- **superseded — 18** = the bank-pointer class above plus the r290
  re-measurement supersession statements ("superseding the r241 grids").
- **era / older / previous / prior / pre-cert / post-cert / buildNN** =
  0 hits.

## Instruments and gates at the final tree

- `R293_TRUTHCHECK_OK: 11 reports` — every traced value re-derives from the
  banked artifacts.
- `R318_FIXREVERIFY_OK: 12/12` pass-1 fixes re-verified against their
  artifacts.
- r319 form census: `TOTAL_KINDS=3` — hit kinds unchanged.
- `validate_docs`: 0 errors / 0 advisories across 29 fork docs.
- `check_currency`: clean, `rel/v0.30.0-b70-cert32`.

## Changed files (13)

The eleven data pages (`docs/reports/gemma-4-31b-*.md` ×4,
`docs/reports/qwen3.8-27b-*.md` ×7), the generator
(`tools/ar/p139/p139_report.py`), and the gate
(`tools/check_currency.sh`). Full census in `changed_files.txt`.

## Evidence paths

- The full match-token census: `census.txt` (this bank).
- The oracle proof: `oracle.txt` (this bank).
- The controls transcript: `controls.txt` (this bank).
- Instruments: `instruments_at_head.txt` (this bank).
- The banks the reports re-derive from:
  `results/2026-11-29-p649-r287-complete/`,
  `results/2026-11-24-p647-r240-reports/`,
  `results/2026-11-30-p649-r288-conc-gemma/`,
  `results/2026-11-30-p649-r290-conc-qwen/`,
  `results/2026-11-25-p647-r241-mxkv-lmcfree/`,
  `results/2026-11-24-p647-r240b-conc/`,
  `results/2026-11-24-p647-r240c-gemma128k/`.
