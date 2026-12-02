# r334 — the nine-doc full-net carrier sweep (P6.52)

**Date:** 2026-12-02
**Increment:** r334 (extends the r331/r332/r333 current-state hunt to the
last unswept main-doc surface: the nine main docs the r331 CURATED cert net
left partially unswept)
**Scope:** the nine main docs outside PATCHES (r332) and the reports corpus
(r333) — `README.md`, `docs/CONFIGURATION-arc.md`,
`docs/PERFORMANCE-arc.md`, `docs/TESTING-arc.md`, `docs/STATUS-arc.md`,
`docs/MIGRATION-arc.md`, `docs/MX-RESEARCH-arc.md`, `docs/envs.md`,
`docs/README.md` — plus the currency gate (`tools/check_currency.sh`)

## VERDICT

**GREEN.** The full-token-net census over the nine main docs the r331
curated net left partially unswept found exactly one defect-class member —
the CONFIGURATION deferral paren naming its inertness proof by origin certs
("cert4 gate: … byte-class-identical to cert3") with no evidence carrier on
its lines — fixed with the technical fact + the gate bank path (lossless:
the bank VERDICT and the CHANGELOG cert4 entry hold the origin), and the
whole class is now gated: every origin-cert token in the nine docs must sit
on a line carrying a legitimate evidence carrier (or inside the
anchor-extracted superseded-boundary paragraph), with the doc set's
existence checked loud. Four negative controls prove the law, the exemption
anchor, and the vacuity guard each fire; every restore byte-identical.

## Why this hunt (the r332 lesson, generalized)

The r331 sweep censused the twelve main docs with a CURATED cert net —
cert5/cert6/cert2x/cert3x plus the era words. The r332 PATCHES sweep proved
the lesson: a curated token net repeats the display-truncation trap one
level up — cert3–cert19 had never been swept, and fourteen survivors were
found behind the curated net. r333 extended the full net to the reports
corpus. The nine docs above were the last surface where origin-cert tokens
outside {cert5, cert6, cert20–cert31} had never been censused. This banked
census closes the corpus: every main doc has now been swept by the full
token net (r331 twelve + r332 PATCHES + r333 reports + r334 nine).

## The census (full token net, match-token display)

Every `certNN` (NN 1–31, cert32 excluded), `buildNN` (build34 excluded),
and the era words `era / versus / vs / older / previous / prior / legacy /
superseded / incumbent / pre-cert / post-cert`, every hit displayed with
its matched token ±45 chars (the census-display law). Pre-fix: 146 hits;
post-fix: 145 (banked as `census.txt`; the pre-fix delta noted in
`census_prefix_note.txt`).

| Kind | Post-fix count | Classification (from the shown tokens) |
| --- | --- | --- |
| certNN | 26 | 17 results/ bank-path tokens (literal cites + the `…-pNNN` shorthand cites) + 6 CHANGELOG-pointer tokens + 1 `*_certNN.sh` tool-name token + 2 superseded-boundary tokens (the do-not-serve warning) |
| vs / versus | 84 | measurement-comparison vocabulary ("throughput vs context length", lane-vs-lane tables) — not era framing |
| incumbent | 17 | the fp8 incumbent-LANE comparison term (retained by the r331/r333 classifications) |
| prior | 8 | history-pointers (README/STATUS/MIGRATION describing what the history class holds), the temporal English "prior launch" (envs), the pre-change code refs (CONFIGURATION), the seed-corpus note (PERFORMANCE) |
| older | 3 | data-provenance notes (the campaign-day KV figure, the older prompt corpus, in-family vs older banks) |
| legacy | 2 | code-path/alias names (the clamped legacy scalar path, the `ARC_RPC` legacy-alias fallback) |
| superseded | 4 | the gated boundary bytes + the superseded-gate/grid pointers |
| post-cert | 1 | the current arc's own name ("the post-cert32 docs/truth arc") |
| era / previous / pre-cert / buildNN | 0 | zero hits |

## The defect (one member, the r331 fix-attribution class)

`docs/CONFIGURATION-arc.md` (the long-context deferral posture):

> the deferral hunk is inert without the envs (cert4 gate:
> default-posture boot + run7n + WARN/ERROR audit byte-class-identical to
> cert3)

A current fact (the hunk is inert in the current image) framed by its
origin certs, with no evidence carrier on the lines — the same class r331
fixed in the MX-RESEARCH/MIGRATION stamps. Fixed with the
r328/r331-established forms — the technical fact + the equivalence form +
the gate bank:

> the deferral hunk is inert without the envs (the inertness gate proved
> it: default-posture boot + run7n + WARN/ERROR audit, byte-for-byte the
> pre-hunk posture, `DEFER_ENV_ABSENT=0`; evidence
> `results/2026-10-31-p65-cert4/`)

**Lossless:** the dropped origin facts are held verbatim in the bank
(`results/2026-10-31-p65-cert4/VERDICT.md` line 12: "byte-identical to
cert3"; the audit-class table lines 23–26) and the CHANGELOG cert4 entry
(evidence pointer to the same bank) — verified before the edit.

## The gate — the r334 carrier law (check_currency)

Derivable, immune to future cert forms (a new cert33-era origin stamp has
the same shape and fires the same law):

- **Doc-set existence:** each of the nine members must exist; a missing
  member fails LOUD (the r314 vacuity family).
- **The carrier law:** every origin-cert token in the nine docs must sit
  on a line carrying a legitimate evidence carrier — a `results/` bank
  path (literal or the established `…-pNNN` shorthand cite), a `CHANGELOG`
  pointer, or a `*_certNN.sh` tool name — or inside the
  superseded-boundary paragraph.
- **The boundary exemption is anchor-derived, never hardcoded:** the
  paragraph is extracted by its `Superseded images:` anchor; if the anchor
  is reworded the exemption dies and the boundary's own cert6/cert7 tokens
  fire — anchor loss fails LOUD (the r324 extraction-guard pattern).

## The controls (machine-captured, `controls.txt`)

Four negative controls; each tamper verified on disk before its gate run,
every restore sha-verified byte-identical, clean-state re-proof RC 0:

| Control | Tamper | Law fired | RC |
| --- | --- | --- | --- |
| C1 | the pre-r334 paren reintroduced (cert4/cert3, no carrier) | carrier law, both lines | 1 |
| C2 | a legitimate bank cite's carrier stripped (`results/` → `evidence/`) | carrier law, isolated | 1 |
| C3 | the boundary anchor reworded (`Superseded images:` → `Retired images:`) | exemption dies; the boundary's own tokens fire | 1 |
| C4 | a doc-set member renamed out of the tree | member-missing LOUD (r314 family) | 1 |

## Instruments and gates at the final tree

- `R293_TRUTHCHECK_OK: 11 reports` — every traced value re-derives from the
  banked artifacts.
- `R318_FIXREVERIFY_OK: 12/12` — the r317 fixes re-verified against their
  artifacts.
- r319 form census: `TOTAL_KINDS=3` — hit kinds unchanged.
- `validate_docs`: 0 errors / 0 advisories across 29 fork docs.
- `check_currency`: clean, `rel/v0.30.0-b70-cert32` (the r334 law green
  first pass).

## Changed files (2)

`docs/CONFIGURATION-arc.md` (the one defect fix) and
`tools/check_currency.sh` (the r334 block). Full census in
`changed_files.txt`.

## Evidence paths

- The post-fix census: `census.txt` (this bank).
- The controls transcript: `controls.txt` (this bank).
- The pre-fix delta note: `census_prefix_note.txt` (this bank).
- The fixed site's gate bank of record:
  `results/2026-10-31-p65-cert4/` (the inertness gate VERDICT).
- The origin-fact holders: `results/2026-10-31-p65-cert4/VERDICT.md`
  (byte-identical-to-cert3 + the audit-class table), the CHANGELOG cert4
  entry.
