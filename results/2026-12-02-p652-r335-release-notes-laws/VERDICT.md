# r335 — the release-notes index laws (P6.52)

**Date:** 2026-12-02
**Increment:** r335 (the fork-doc sweep-coverage census — the standing
full-token-net pattern applied at the META level: not "which tokens were
missed" but "which DOCS were missed")
**Scope:** `docs/release_notes.md` (the per-release index — never in any
census doc set, carrying no gate anchor at all) + the currency gate
(`tools/check_currency.sh`)

## VERDICT

**GREEN.** The sweep-coverage census over the full 29-doc fork corpus
found exactly one LIVING doc never covered by any sweep or gate:
`docs/release_notes.md` (the other never-swept docs are the history class
— `CHANGELOG.md` + the five `docs/history/*` docs — where per-cert era
content lives by design as the owner's designated home). The audit of
that doc found its own superseded-marker convention applied to only 4 of
its 22 superseded entries — the marker-adding had stopped at the cert26
boundary, so 18 older entries presented with no superseded marker and a
reader could not tell superseded from current except by position. All 18
backfilled with the doc's own marker form (each naming its immediate
successor + the successor's ship date), and the doc is now held by three
derivable gate laws keyed to the tag-derived latest release — a future
cert cut that forgets the doc fails loud. Six negative controls prove
every law fires with section-level specificity; every restore
byte-identical.

## The meta-hunt: the sweep-coverage census

The r331–r334 arc closed the era-framing TOKEN dimension over four doc
sets. r335 asked the complementary question: was every fork DOC in at
least one sweep's doc set? The census (banked as `coverage.txt`):
29 fork docs enumerated, each mapped to its covering sweep —
17 main docs under the r331/r332/r334 laws, 11 reports data pages under
the r333 laws, and exactly SIX never in any census doc set:
`CHANGELOG.md` + the five `docs/history/*` docs (the history class —
era content by design) and, before this increment,
`docs/release_notes.md`. The release-notes index is a LIVING doc (it
sits in `docs/` beside the main docs, its header names the current
certified release) yet carried zero `check_currency` anchors — the
generic `Certified release:` block does not match its header phrasing
("The current certified release is **`…`**"), so a future cert cut that
forgot the doc would leave it stale silently.

## The defect (internal-consistency of the doc's own convention)

`docs/release_notes.md` is a per-release index, newest first: 23
release headings (mirroring the CHANGELOG release set exactly — the
folded certs cert29/cert30, cert24/cert25, cert12–cert16 are folded in
both, verified). Its own convention marks each superseded entry at the
section head — but the markers existed on only FOUR entries (cert31,
cert28, cert27, cert26): the marker-adding had followed each new release
from the cert26/27 boundary forward and never backfilled the 18 older
entries (cert25zc back to cert3/cert2/cert). An entry read in isolation
presented as an unqualified release record.

## The fix — 18 backfilled markers

Each backfilled entry now opens with the doc's own standalone marker
form, naming its immediate successor (the next entry above in the
newest-first index — the same semantics as the four existing markers)
and the successor's ship date:

`Superseded by cert26 (2026-11-22).` (cert25zc) … through …
`Superseded by cert4 (2026-10-31).` (cert3/cert2/cert)

Full chain: cert25zc←cert26, cert25zb←cert25zc, cert23←cert25zb,
cert22←cert23, cert21←cert22, cert20←cert21, cert19←cert20,
cert18←cert19, cert17←cert18, cert11←cert17, cert10←cert11,
cert9←cert10, cert8←cert9, cert7←cert8, cert6←cert7, cert5←cert6,
cert4←cert5, cert3/2/1←cert4. Post-fix state: 23 headings, 22 markers
(one per superseded section), the current-release section carries
"Current certified release" and zero markers.

## The gate — three derivable laws (check_currency r335 block)

All keyed to the tag-derived `$latest` (the same derivation every other
currency anchor rides), so a future cert33 cut repoints the whole gate in
one place and any forgotten doc byte fails loud:

- **(a)** the currency header names the latest tag (the pinned byte form
  `release is **\`<latest>\`**` — the unwrapped tail of the header
  sentence; the full phrase wraps across lines and cannot be a
  single-line grep);
- **(b)** the first (newest) release heading names the latest tag; its
  section carries the Current marker; and it carries NO Superseded
  marker (current + superseded = self-contradiction);
- **(c)** every other release section carries a Superseded marker,
  section-scoped (heading to next heading). A missing file or zero
  release headings fails LOUD (the r314 vacuity family).

## The controls (machine-captured, `controls.txt`)

Six negative controls; each tamper verified on disk before its gate run,
every restore sha-verified byte-identical, clean-state re-proof RC 0:

| Control | Tamper | Law fired (with section named) | RC |
| --- | --- | --- | --- |
| C1 | a backfilled marker removed (cert6) | (c): "superseded section lacks its Superseded marker: ## rel/…cert6…" | 1 |
| C2 | the currency header names cert31 | (a) isolated | 1 |
| C3 | the Current marker removed from the cert32 section | (b): "current section lacks the Current marker" | 1 |
| C4 | a Superseded marker injected into the cert32 section | (b): "current section carries a Superseded marker" | 1 |
| C5 | the newest heading renamed off the latest tag | (b): "the newest release heading is not the current release" | 1 |
| C6 | the file renamed away | missing-file vacuity LOUD (r314 family) | 1 |

**Rev-1 capture incident, recorded honestly:** the first control-script
revision checked the expected law fragments against HIT-headed lines
only — but the section-law detail lines are indented continuations, so
all six GATE firings were correct (RC 1 each) while three expectations
reported NOT-FIRED. Diagnosis: capture bug, not gate bug — the gate
output itself named every violating section. Rev-2 captures the full
gate output for the expectation checks; the banked `controls.txt` is the
rev-2 run ending `R335_CONTROLS_OK`.

## Instruments and gates at the final tree

- `R293_TRUTHCHECK_OK: 11 reports` — every traced value re-derives from
  the banked artifacts.
- `R318_FIXREVERIFY_OK: 12/12` — the r317 fixes re-verified against
  their artifacts.
- r319 form census: `TOTAL_KINDS=3` — hit kinds unchanged.
- `validate_docs`: 0 errors / 0 advisories across 29 fork docs.
- `check_currency`: clean, `rel/v0.30.0-b70-cert32` (the r335 laws
  green first pass after the anchor byte-form correction — the wrapped
  header phrase required the unwrapped tail form, corrected before any
  control ran and disclosed here).

## Changed files (2)

`docs/release_notes.md` (the 18 marker backfills) and
`tools/check_currency.sh` (the r335 block). Full census in
`changed_files.txt`.

## Evidence paths

- The sweep-coverage census: `coverage.txt` (this bank).
- The controls transcript: `controls.txt` (this bank).
- The instruments: `instruments_at_head.txt` (this bank).
- The doc's own prior markers (the convention's existing four):
  `docs/release_notes.md` cert31/cert28/cert27/cert26 sections.
- The release set of record: the CHANGELOG `## rel/` headings
  (mirrored exactly by the index — verified).
