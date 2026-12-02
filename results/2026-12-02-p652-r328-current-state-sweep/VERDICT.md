# r328 — the current-state sweep: every main doc presents the
cert32 state as THE information; era/versus framing lives in the
history class

**Phase**: P6.52 · **Date**: 2026-12-02 · **Image**: cert32 (docs-only
increment — `rel/v0.30.0-b70-cert32`, fork_sha
`39302ee15879b9b2a3c9ab860a22277f82cb751f`)

## VERDICT: GREEN — the owner's current-state directive executed
across all twelve non-history docs: 66 era-framing sites reworded
current-state-first, with every legitimate provenance cite (bank
paths, gated anchors, file names) intact and every instrument
amendment carrying its banked fire-proof.

## The directive (owner, 2026-12-02)

Main docs show the current latest information — data, values,
tables, configurations — from "cert32 is the certified release";
older images, era framing, and current-vs-era comparisons move to
the history class (CHANGELOG, STATUS_HISTORY, TESTING_HISTORY,
MIGRATION_HISTORY, release notes). PATCHES named explicitly by the
owner in the follow-up ("Same thing is for patches informations").

## The classification (three residue classes keep their tokens)

- **Evidence cites** — bank paths (`results/…-cert24-gate/`,
  `…-cert28-battery/`, `…-cert31-battery-r280/`, …), the r311-gated
  `| cert31 |` superseded row, and tool file names
  (`r240_reports_cert28.sh`): config-parity law, cannot relabel.
- **History pointers** — the superseded-images boundary section in
  CONFIGURATION-arc (the gated `superseded by cert32 and must never`
  bytes untouched) and the CHANGELOG pointers that now carry the
  per-release records the main docs shed.
- **Current-cert mentions** — cert32 itself, named as the certified
  release exactly as the directive demands.

Everything else — intro-cert stamps ("Cert: cert5-era"), lineage
chains ("cert32 = cert31 + …"), battery-era framing ("cert28-era
arithmetic", "pre-cert29", "post-cert29"), the default-posture
equivalence phrasing ("cert31 behavior byte-for-byte"), the
PATCHES per-cert chronicle, and the STALE README headline
("P6.49 certified" while the arc rests at P6.52) — reworded
current-state-first.

## The headline fix

`README.md` line 13 read "Project status: P6.49 certified" — stale
by three closed phases. Now: "P6.52 — every phase dispositioned,
the arc at rest; the certified release is `rel/v0.30.0-b70-cert32`,
whose fp8-KV prefill headroom is closed by an opt-in override."

## The PATCHES redesign (owner-named)

Per-file "Cert:" stamps now state the current certified release:
`- **Cert**: **cert32** — in the current certified release (in every
image since introduction).` The intro-cert records remain derivable
from the CHANGELOG's per-release entries (verified present: cert5,
cert6, cert20, cert27, cert31, cert32, …). The per-cert validation
chronicle ("cert24 gate → cert25zb → … → cert31") — pure era
record — moved to its provenance holder (the CHANGELOG, which
contains it) via an explicit pointer. The wheel lineage now names
build34 as the wheel of record baked in the current release.

## The equivalence-phrase reword (four sites)

"unset = cert31 behavior byte-for-byte" (README quickstart comment +
release-model cell, CONFIGURATION annex, STATUS, PATCHES knob line,
envs row, MIGRATION note) became "unset = the pristine wheel routing,
byte-for-byte the pre-override posture" — the same certified fact
(default-silent), stated without the older era as reference. The
certificate-validity logic is unchanged: the claim that cert32's
default posture is byte-identical to the prior certified posture is
retained as "the pre-override posture".

## The instrument amendment (r318_reverify F2/F3) — amended WITH
fire-proofs, never weakened

The sweep reworded two byte forms the r317-era instrument pinned:

- **F2** — the MX lane heading span "(cert24 → cert31)" → the
  current-release form "(the certified lane in the current
  release)".
- **F3** — the fp8_cont entry body pin: the git-show comparison
  against the pre-fix parent commit `c70dfd41` replaced by an
  embedded verbatim body literal (the r328-era body), which is
  STRONGER (no commit dependency; any future drift inside the
  section fires).

Both original r317 proofs stay banked in the r317/r318 runs. Both
amended checks were proven to FIRE live at HEAD
(`controls.txt`): the F2 heading tamper → `FAIL F2` RC 1; the F3
body-byte tamper (`=128` → `=129`) → `FAIL F3` RC 1; every tamper
verified-landed before its run and every restore diff-verified
after; clean state `R318_FIXREVERIFY_OK: 12/12` RC 0. The unused
`subprocess` import removed with the git-show block; ruff clean.

## The remaining-record census (`sweep_census.txt`)

Post-sweep, the twelve main docs carry era tokens ONLY in the three
legitimate residue classes above (bank paths, the gated
superseded-boundary bytes, file names) plus the superseded-images
boundary section that exists to name them. The 11 report files keep
their measurement-provenance bank cites (the r293 corpus,
byte-traced; config-parity law).

## Gates

- `tools/leak_sweep.sh` (full pattern set): clean at bank time and
  re-run after staging.
- `tools/check_currency.sh`: clean (`rel/v0.30.0-b70-cert32`) — every
  dated anchor family green through the sweep, first run.
- `tools/validate_docs.py`: 0 errors / 0 advisories across 29 fork
  docs, first run.
- Instruments at HEAD (`instruments_at_head.txt`):
  `R293_TRUTHCHECK_OK: 11 reports`, `R318_FIXREVERIFY_OK: 12/12`,
  census `TOTAL_KINDS=3` with the hit KINDS unchanged.
- Evidence totals at bank close: **309 evidence dirs / 280 VERDICTs of
  record**; both counted claim sites re-told in this same change
  (`README.md`, `docs/TESTING-arc.md`).

## Files

- Changed (13): the twelve docs above (`README.md`,
  `docs/CONFIGURATION-arc.md`, `docs/MIGRATION-arc.md`,
  `docs/MX-RESEARCH-arc.md`, `docs/PATCHES-arc.md`,
  `docs/PERFORMANCE-arc.md`, `docs/STATUS-arc.md`,
  `docs/TESTING-arc.md`, `docs/envs.md`, `docs/reports/METHODOLOGY.md`,
  `docs/reports/README.md` + the counts/ledger pair) and
  `tools/ar/r318_reverify.py` (the F2/F3 amendment).
- Bank: `VERDICT.md`, `controls.txt`, `sweep_census.txt`,
  `instruments_at_head.txt`, `changed_files.txt`, `SHA256SUMS`.
