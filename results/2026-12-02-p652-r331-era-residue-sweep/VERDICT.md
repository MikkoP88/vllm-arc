# r331 — the era-residue sweep: eight era-framing
sites that survived the r328 sweep behind its census
truncation, fixed + the residue-class claim gated

**Phase**: P6.52 · **Date**: 2026-12-02 · **Image**: cert32 (docs-only
increment — `rel/v0.30.0-b70-cert32`, fork_sha
`39302ee15879b9b2a3c9ab860a22277f82cb751f`)

## VERDICT: GREEN — the owner's current-state directive re-proven on
its own record: the r328 sweep's completeness claim was false at
eight sites, all eight fixed with the r328-established forms, and the
residue-class claim is now held by a live gate instead of prose.

## The find (the post-increment audit, one tick after r330)

A grep for the r328 equivalence-phrase's OLD form found
`README.md:42` still carrying "unset = cert31 behavior byte-for-byte"
— the exact phrase the r328 VERDICT claims "restated at every site".
A match-token re-census (every hit displayed WITH its matching
token and context, not the line start) exposed the full defect:

**The root cause is the r328 census display.** Its hit lines were
truncated at ~120 chars; the matching token sat behind the
truncation while a visible "cert32's" prefix led the classification
pass to record the hits as current-cert mentions. Eight era-framing
tokens survived the sweep, misclassified in its own census:

1. `README.md:42` — "unset = cert31 behavior byte-for-byte"
2. `README.md:43` — "shipped cert29 as the packed-row interop fix"
3. `docs/CONFIGURATION-arc.md:13` — "= cert31 behavior byte-for-byte"
4. `docs/CONFIGURATION-arc.md:15` — "build34 for cert29–cert32"
5. `docs/MIGRATION-arc.md:20` — "cert32 content = cert31 + the
   two-file delta" (the lineage chain)
6. `docs/MIGRATION-arc.md:20` — "= cert31 behavior byte-for-byte" +
   "the cert30 page-64 walk fix + the cert31 reroute" + "inline
   Dockerfile on the cert31 base"
7. `docs/MIGRATION-arc.md:23` — "unset = cert31 behavior byte-for-byte"
8. `docs/MX-RESEARCH-arc.md:40/41` — "on cert28 at the r240 record
   lane" + "the code cert29 freezes"

The r328 VERDICT's claims "66 era-framing sites reworded" and "the
equivalence-phrase reword at every site" were therefore
over-claimed: the sites the sweep touched were really reworded, but
the census display defect let eight survive while the record said
none did. This bank is the correction-of-record for that claim.

## The fix (all eight, the r328-established current-state forms)

- The equivalence phrase → "the pristine wheel routing,
  byte-for-byte the pre-override posture" (4 sites).
- The ship stamp → "shipped as the packed-row interop fix"
  (provenance in the CHANGELOG, per the r328 PATCHES pattern).
- The wheel span → "current `+arc7mx` build34" (the lineage pointer
  carries the span).
- The lineage chain → "the release's only content delta is the
  two-file `vllm_gaudi` delta" (the r328 MIGRATION-note form).
- The fix attributions → "the both-pool page-64 walk fix + the
  windowed-Triton reroute" (the r328 CONFIGURATION form).
- The bake base drop — "inline Dockerfile" — lossless: the
  CHANGELOG cert32 entry records the base ("cert31 + …") as build
  provenance, verified before the edit.
- MX-RESEARCH → "at the r240 q43 record lane" (the doc's own §5
  form) + "the code the current release freezes" (the §5 fixed form).

## The residue, now honestly classified (`sweep_census.txt`)

The match-token re-census leaves exactly 20 hits, every one a
legitimate residue-class member: bank paths (config-parity law),
tool file names, the gated superseded-boundary section, the
superseded-evidence pointer with its explicit marker
(generator-owned, config-parity law), and the "post-cert32"
current-arc mention.

## The gate (check_currency r331 block): the claim held by prose is
now held by a check

The r328 VERDICT asserted "the twelve main docs carry era tokens
ONLY in the three legitimate residue classes" — an ungated claim
(the exact class r310–r325 closed for other claims), and the r328
census display defect proves how such a claim fails silently. The
r331 block bans the byte forms of every era-framing phrase this
corpus has fixed, each entry citing its fixed site: "behavior
byte-for-byte", "= cert31 +", "on cert28 ", "cert29 freezes",
"shipped cert2", "cert30 page-64", "cert31 reroute", "for cert29" —
zero tolerance across the twelve main docs. The residue classes
contain no banned form (verified at write time; bank paths and tool
names never match — the forms carry leading/trailing anchors).

## Controls (`controls.txt`, machine-captured)

Three reintroduction controls, every tamper verified-landed before
its gate run, every restore diff-verified: C1 the equivalence
phrase reintroduced in README → fires isolated; C2 "on cert28 " in
MX-RESEARCH → fires isolated; C3 "shipped cert2" in MIGRATION →
fires isolated. Clean RC 0 at the final tree. The r310 count-anchor
HITs visible in the control runs are the mid-increment state
(bank dir before VERDICT + counts), re-told in this same PR.

## Gates + instruments at the final tree

- `tools/check_currency.sh`: clean RC 0 (the r331 ban block green;
  every prior anchor family green through all control tampers).
- `tools/validate_docs.py`: 0 errors / 0 advisories across 29 fork
  docs.
- `tools/leak_sweep.sh`: clean at bank time and re-run after staging.
- Instruments (`instruments_at_head.txt`): R293_TRUTHCHECK_OK 11
  reports / R318_FIXREVERIFY_OK 12/12 / census TOTAL_KINDS=3, hit
  kinds unchanged.
- Evidence totals at bank close: **312 evidence dirs / 283 VERDICTs
  of record**; both counted claim sites re-told in this same change
  (`README.md`, `docs/TESTING-arc.md`).

## Files

- Changed (11): the four docs with era sites (`README.md`,
  `docs/CONFIGURATION-arc.md`, `docs/MIGRATION-arc.md`,
  `docs/MX-RESEARCH-arc.md`), `tools/check_currency.sh` (the r331
  block), the record re-tells (`CHANGELOG.md`,
  `docs/history/STATUS_HISTORY.md`,
  `docs/history/TESTING_HISTORY.md`,
  `docs/history/MIGRATION_HISTORY.md`), and the counts pair
  (`README.md`, `docs/TESTING-arc.md`).
- Bank: `VERDICT.md`, `controls.txt`, `sweep_census.txt`,
  `instruments_at_head.txt`, `changed_files.txt`, `SHA256SUMS`.
