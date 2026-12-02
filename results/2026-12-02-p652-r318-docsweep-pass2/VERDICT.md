# r318 — pass 2 of the owner's three-pass total-document re-sweep: the content-truth re-read

**Phase**: P6.52 · **Date**: 2026-12-02 · **Image**: cert32 (docs-only increment —
`rel/v0.30.0-b70-cert32`, fork_sha `39302ee15879b9b2a3c9ab860a22277f82cb751f`)

## VERDICT: GREEN — every pass-1 fix re-verified against its artifact, the
number-drift class repaired at every site, five new content defects found by
the re-read and fixed, the band-prose class fixed generator-side under the
full law-10 oracle, and the r306 archive-freeze class closed at its last two
members (both now gated).

Pass 2 of the three-pass directive ("EVERY DOCUMENTS AND DOCUMENTS CONTENTS
HAS TO BE RESWEEPED AT LEAST THREE TIMES") is the content-truth re-read: every
fork doc re-read in full with every claim checked against its own artifact —
not the mechanical instruments of pass 1 (r317) but the reading itself.

## Re-read coverage (this pass)

Every fork doc was re-read in full against its own artifacts this increment:
`README.md`, `docs/STATUS-arc.md`, `docs/PERFORMANCE-arc.md`,
`docs/CONFIGURATION-arc.md`, `docs/TESTING-arc.md`, `docs/MIGRATION-arc.md`,
`docs/PATCHES-arc.md`, `docs/MX-RESEARCH-arc.md`, `docs/envs.md`,
`docs/release_notes.md`, `docs/reports/METHODOLOGY.md`,
`docs/reports/README.md`, the three history archives, and the 11-report
`docs/reports/` corpus via the r293 truth instrument (132 traced values
re-derived, 0 FAIL) plus the 12/12 pass-1-fix re-verification
(`matrix_instruments/reverify.txt`).

## A. The number-drift class, repaired at every site

`PERFORMANCE-arc.md`'s close-out matrix + its provenance block + the gemma
annex still carried r240-era (p637) values while the canonical
`docs/reports/` corpus regenerates from the cert31 completion banks
(r287/r288/r290). Repaired:

- The 9 close-out matrix rows re-derived from the canonical reports (the
  derivation of record + the post-repair live check are banked:
  `matrix_instruments/closeout_matrixcells.txt` — the frozen pre-repair
  snapshot shows all 9 rows differing; the live check shows
  **9 of 9 shipped rows now agree with the derived bytes**).
- The record itself re-told at every living-doc headline site: qwen
  mxfp4-W4A16 + MTP k3 = **103.4 tok/s @ 8K** (was 103.3, the r240-era
  read) — `README.md:89`, `docs/STATUS-arc.md:113`,
  `docs/PATCHES-arc.md:129-130`, `docs/MX-RESEARCH-arc.md:37`,
  `docs/CONFIGURATION-arc.md:13`. The CHANGELOG 103.3 sites are era-dated
  per-release history (byte-kept, per the era-phrase law).
- The matrix provenance block re-pointed at the current-generation banks
  (cert31 completion battery) with the earlier generations named as such.
- The gemma annex paragraph added (the completion battery's annex boots).
- The kv-dtype prose re-derived (93.0 (8K) / 91.4 (32K) vs fp8 94.4 / 91.1 —
  statistically identical; auto (fp16 KV) 95.6 / 92.3).
- `docs/reports/README.md`: the title now carries the cert32 identity and
  the provenance paragraph (default-posture ladders unchanged on cert32;
  the cert32-defining lane is the annex fp8-cont section) — **landed
  generator-side** under the new `P139_CERT32` gate (the regen-clobber
  law: a baseline regen proved the file is generator-owned, so hand edits
  to it are regen bytes; see B).

## B. The report band-prose mislabel class — fixed generator-side under the full law-10 oracle

The per-report `*Interpretation:*` lines quoted the conc-grid n1 face as
"solo" (e.g. 98.3 where the Solo table reads 105.7) and carried a degenerate
gemma n1-rung self-comparison ("a single user streams 24.2 tok/s while 1
request share down to 24.2 tok/s (100% of solo)" — also a grammar defect).
Fixed in `tools/ar/p139/p139_report.py` under the `P139_R287` gate with
three-branch templates (n1-only rung → measured-single-request-faces wording;
R287 completion-battery → band-top/share wording; historical flag-off path
byte-preserved). 18 defective prose lines across the 9 config reports.

The three-sided law-10 oracle (the r315 form), all banked under
`law10_oracle/`:

| Side | Generator | Flags | Proof |
|---|---|---|---|
| A | old (r315-era HEAD) | off | `sideA_files.txt` (213 files) |
| B | new (this increment) | off | `sideA_vs_sideB.diff` — **0 bytes** (behavior preservation) |
| C | new | on | `flagoff_vs_flagon_gating_isolation.diff` — regen_base (old-gen, flag-on) vs side C = exactly the 40 intended delta lines (18 prose pairs + the README title pair + the provenance paragraph), nothing else |
| shipped | — | — | `postcopy_identity.diff` — `diff -r` side C vs `docs/reports/` = **0 bytes, RC 0** (every shipped byte regenerates) |

`sideC_vs_shipped_intended_delta.txt` preserves the pre-repair diff (the 18
intended prose lines) run when the shipped tree still carried the defective
prose. The regen-ownership finding is recorded in the generator's own gate
names: the baseline regen (old generator, flag-on) diffed against the
then-shipped tree isolated the two hand-edited README blocks as the only
non-generator bytes — so the fix landed in the generator, and the shipped
tree now regenerates byte-identically.

Post-repair instruments: r293 truthcheck **GREEN** (11 reports, 132 traced
values, 0 FAIL — `r293_truthcheck.txt`); ruff on the generator green under
the repo face.

## C. The r306 archive-freeze class — closed at its last two members

`docs/history/TESTING_HISTORY.md` (the per-phase validation record) and
`docs/history/MIGRATION_HISTORY.md` (the phase evidence table) had frozen
at the P6.37 era through NINE later phases while the living docs claim them
as complete archives — the exact r306 freeze class the r313 block was cut
from, left half-closed because its other two members were never anchored.

- Both archives appended through P6.52 (rows mirroring the STATUS ledger's
  own P6.38–P6.52 coverage, every cite resolvable).
- `tools/check_currency.sh` gains the r318 block: the same README
  phase-claim derivation as r313/r314, requiring a row for the claimed
  phase in BOTH archives (every row form the conventions produce:
  dedicated cell, cell-with-descriptor, both fold directions).
  Both-directions negative controls proven at write time: tampering each
  archive's phase row → HIT + RC 1; bumping the README claim to P6.53 →
  all three archives fire together; restored → clean RC 0.
- The living `docs/TESTING-arc.md` archive-coverage claim re-pointed
  (P0 through P6.38 → P6.52 — the claim had gone stale the moment the
  appends landed).

## D. Five new content defects found by the re-read — all fixed

1. **`docs/CONFIGURATION-arc.md:96` miscounted its own Step-2 block** —
   "these 23 exported vars" under a block that exports 24 (the file's own
   reference section says "24 serve-time exports" and lists 14
   runtime/system lines). Fixed to the truthful form: 24 exports = 13
   runtime/system + the graph-posture var + 10 LMCache (23 chain vars; the
   other 2 of the 25-var chain are the `-e` pair in Step 1; the
   RPC-watchdog line sets the vLLM stock default).
2-4. **The TQ TTFT-edge band `−10…−16 %` was false at all THREE of its
   duplicate-claim sites** — the derivation from each doc's own table
   (k8v4 15.29/33.03 vs 17.25/39.77 = −11.4/−17.0; 4bit −7.8/−14.5;
   k3v4 −10.3/−15.1; 3bit −7.1/−10.1) gives **−7…−17 %**. Fixed at
   `docs/CONFIGURATION-arc.md:601-606`, `README.md:146-151`, and
   `docs/PERFORMANCE-arc.md:763-770`, each now carrying the per-preset
   derivation (the duplicate-claim-site drift class: three copies of one
   claim, one canonical derivation, all three re-told). The performance-doc
   parenthetical's own banked numbers (1623 t/s U64k, 17.34/40.24,
   17.25/39.77) verified against its `:938` row and kept.
5. **`docs/TESTING-arc.md:306` claimed the archive table covers "P0
   through P6.38"** — stale after the C appends; fixed to P6.52.

## E. Cross-doc consistency matrix — 92 ok / 25 FAIL, every FAIL classified

`matrix_instruments/crossdoc_matrix.txt` (the wrap-aware cross-doc
instrument) checks 117 claim-class cells across the 11 living docs. The 25
FAILs were each re-examined against the docs; **zero are content defects**:

| Class | FAILs | Classification (verified this pass) |
|---|---|---|
| C1 cert identity | 2 | `TESTING-arc.md` is deliberately tag-agnostic (no cert-numbered current-pointer; its cites are era-contextual); every current-pointer doc is green |
| C2 buildNN provenance | 4 | the README dep-row carries the r245a lineage marker (a provenance form the regex does not credit); the PATCHES lineage sentence IS the required form; the PATCHES currency pin names cert32 in the same sentence; release_notes per-release sections are era-accurate by construction |
| C3 evidence counts | 1 | sequence artifact: the instrument ran mid-bank (the r318 bank dir existed, the claim re-tell had not yet landed); the re-tell lands in this same PR and `check_currency` re-derives at gate time |
| C4 ARC_FP8_CONT coverage | 1 | `TESTING-arc.md` delegates the control surface to envs.md by its own header; the knob is documented in all five knob-owning docs (green) |
| C5 LMC×MX posture | 2 | `MX-RESEARCH-arc.md` maps MX levers and dispositions; the connector-posture claims live in the five serving docs that all carry them (green) |
| C6 knob defaults | 2 | both pairs agree in substance (envs `0 → interlock ACTIVE` ≡ conf `unset (interlock ACTIVE)`; EVSYNC `1` ≡ `unset (=1)`); the regex scraped prose cells |
| C7 model-name forms | 14 | every "non-canonical form" is a real filename/parser/template token (`qwen3_coder`, `qwen38_high.jinja`, `gemma4.jinja`, report/chart filenames, lane labels) |

## F. Pass-1 fix re-verification

`matrix_instruments/reverify.txt`: **12/12** pass-1 (r317) fixes re-proven
against their artifacts from the shipped tree — the lmc_mx_boot_gate census
entry + module/registration/knob artifacts, the envs.md/CONFIGURATION knob
rows, the 17-live-vars / 52-operator-readable counts, the fp8_cont section
promotion, the heading-era fix, the two repaired cites, and the census-claim
self-consistency.

## Gates

- `tools/leak_sweep.sh` (full pattern set): bank-time pass clean — the
  bank's own oracle diffs carried absolute local paths (identity class,
  the r315 precedent) and were scrubbed to symbolic side labels before
  this VERDICT was finalized; re-run after staging.
- `tools/check_currency.sh`: clean — including the two new r318 archive
  anchors (both-directions control-proven) and the re-derived evidence
  counts.
- `tools/validate_docs.py`: 0 errors / 0 advisories across the fork docs.
- Evidence totals at bank close: **299 evidence dirs / 270 VERDICTs of
  record**; both counted claim sites re-told in this same change
  (`README.md`, `docs/TESTING-arc.md`).

## Files

- Changed (22 tracked): `README.md`, `docs/CONFIGURATION-arc.md`,
  `docs/MX-RESEARCH-arc.md`, `docs/PATCHES-arc.md`,
  `docs/PERFORMANCE-arc.md`, `docs/STATUS-arc.md`, `docs/TESTING-arc.md`,
  `docs/history/MIGRATION_HISTORY.md`, `docs/history/STATUS_HISTORY.md`,
  `docs/history/TESTING_HISTORY.md`, `docs/reports/README.md`,
  the 9 config reports, `tools/ar/p139/p139_report.py`,
  `tools/check_currency.sh`.
- Bank: `VERDICT.md`, `r293_truthcheck.txt`,
  `law10_oracle/` (sides A/B/C listings ×213, the 0-byte law-10 diff, the
  flag-gating isolation diff, the post-copy identity diff, the pre-repair
  intended delta, the three regen logs),
  `matrix_instruments/` (reverify, crossdoc matrix, closeout matrixcells
  derivation + live check), `changed_files.txt`, `SHA256SUMS`.

Pass 3 (form/best-practice review + the standing gates + the final per-doc
three-pass completion ledger) lands as the next increment of the standing
directive.
