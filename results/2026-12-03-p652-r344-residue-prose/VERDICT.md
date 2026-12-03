# r344 — the residue closure: the 69-line prose residue dispositioned, the skeleton pin corpus-wide

**Date**: 2026-12-03 · **Phase**: P6.52 docs/gates quality · **Leg**: r344
**Status**: COMPLETE — every line of the r343 census's 69-line residue
now holds a mechanical disposition: 41 full-line prose pins + 4 new
bank-ward sentence derivations inside the walked corpus (the two
interpretation sentences + the prefill-quadratic fit constants), 1
line held by a standing pre-r344 check, 10 structural lines with no
measured claim, 7 root-README lines held by the currency/registry
laws, and 6 boundary duplicate-site lines — all six on the ROOT-README
main-doc prose, each with its canonical carrier named — scoped as the
r345 candidate (the r325 registry extension). The structural-skeleton
pin now covers **all 13 walked pages** (the 4 kv/index/METHODOLOGY
pages join the 9 lane pages).

## 1. The scope — the r343 census's residue, closed line by line

The r343 landing closed the lane pages' face-derived prose (27/27
re-derived, 27 static pins, 9 skeleton pins) and classified the
remaining 69 censused lines mechanically. r344 closes them:

| Class | Lines | r344 disposition |
|---|---|---|
| PINNED:PROSE (config/identity, blockquotes, kv/index paragraphs, provenance) | 41 | `PROSE_PINS` + `check_prose_pins` |
| DERIVED:BANK (the qwen KV page's derived sentences) | 4 | `check_kvdt_prose` parts 1–3 |
| HELD:STANDING (the fpc re-read sentence tail) | 1 | the standing fp8-cont check (pre-r344) |
| STRUCTURAL (badges, nav, identity, code lead-ins — no measured claim) | 10 | validate_docs structure/link laws |
| HELD (root-README registry/currency sites) | 7 | the r325 registry + the currency anchors |
| BOUNDARY:DUPLICATE-SITE (root-README main-doc prose) | 6 | carrier named per line — the r345 candidate |

**45 newly covered inside the phase-F corpus** — zero untraced residue
remains anywhere in `docs/reports/` (the 13 walked pages) after r344:
every censused prose line is re-derived bank-ward, pinned, held by a
standing check, or structural.

## 2. The three instrument additions (r293, all standing)

- **`PAGE_SKELETON` extended to all 13 walked pages.** The r343 block
  pinned the 9 lane pages (inside `check_report`, run FIRST); r344
  adds the 4 remaining walked pages — the two KV-dtype pages (79/40
  heading+caption lines), the reports index README (21), METHODOLOGY
  (11) — pinned via the same `check_page_skeleton` from `main()`. The
  silent-SKIP class is closed corpus-wide: every section-regex check
  in the instrument now sits behind a digest-pinned heading/caption
  skeleton on its page.
- **`check_kvdt_prose`** — three derived sentences on the qwen
  KV-dtype page, re-derived with the generator's own derivations
  (studied read-only; no code shared, per the mirror law):
  1. the TurboQuant cost-of-capacity sentence — the worst relative
     per-user solo delta over the contexts shared with the fp8
     control (**93 %** worst, bank-ward from the conc grids, riding
     the r340 bank-scope soundness proof);
  2. the MX-vs-fp8 band sentence — the solo-speed ratio band
     (**0.42–0.89×**) + the KV-pool multiple band (**0.97–1.81×**),
     min/max over every green MX n1 face and every MX pool;
  3. the annex's **prefill-quadratic fit constants** — the displayed
     b pair traces to the r299 bank's fit table (`base (r290 qf3)` →
     2.9184e-9, `launch-5` → 1.6140e-9) and the MX-class comparison
     band (**1.47–1.53e-9**) re-derives from the r296 bank's three
     qwen MX-KV fits (kvm4/kvm8/kvmk, min–max over the banked
     coefficients). The sentence's first two physical lines were
     residue rows 83/84; the standing internal-ratio check held only
     ratio-from-pair — the **constants themselves were unverified
     before r344** (the C7 control proves it live).
- **`PROSE_PINS` (71 entries) + `check_prose_pins`** — the pinned
  class (the r341 convention): every residue line that is
  config/identity text or hand-annotated narrative, held to the
  shipped bytes as FULL physical-line pins — the 9 lane pages'
  model-identity + test-parameter + harness-bullet lines (39 pins,
  covering the census's 27 CONFIG + 3 BLOCKQUOTE members and the
  3 gemma model-identity lines the decimal census never saw), the
  gemma prompt-budget blockquotes (3), the qwen KV page's kvauto /
  P6.47-lane / posture-law paragraphs (3), the gemma KV page's four
  narrative paragraphs + the Banks provenance bullet (5), and the
  reports index's cert32-release / TTFT-legend / solo-faces lines
  (3). Prefix-anchored at freeze time (exactly one hit per page,
  asserted), chunk-wrapped adjacent literals reassembling the exact
  bytes (the 120-char ruff face).

First-run: **everything green** — the sixth consecutive
coverage-not-corruption leg (r338, r339, r340, r341, r343, r344): no
drift ever existed in the shipped bytes; the defects were coverage.

## 3. Negative controls (nine live, machine-captured)

`controls.txt` — every tamper verified ON DISK before its tool run
(the r343 rev-2 tamper-verify gate), FULL r293 output captured per
control, every restore sha-verified byte-identical, clean-state
re-proof after the battery (16 reports, RC 0) AND check_currency RC 0,
ends **R344_CONTROLS_OK** (9 fired / 0 miss / 0 restore-bad):

- **C1a/C1b — the PRE/POST pair on a reports-index caption byte**
  (the `![Qwen: solo decode speed…` line): the HEAD instrument
  (r343-landed) runs GREEN on the tampered page — the kv/index/
  METHODOLOGY pages' captions were watched by NOTHING before r344 —
  while the tree instrument fires `FAIL README: structural skeleton
  drifted` with the digest arm (21 lines, digest c2bd1f22… vs pinned
  aa1713d4…). The pair also proves the `main()`-loop wiring live (not
  just `check_report`'s internal call).
- **C2** — a pinned test-parameters byte (qf0, "600 → 601 output
  tokens"): `check_prose_pins` fires naming the slug + pin head.
- **C3** — a gemma prompt-budget blockquote byte (~1.026x →
  ~1.027x): fires.
- **C4** — a gemma KV-page paragraph byte (maxlen 40960 → 40961):
  fires.
- **C5** — the TQ cost-of-capacity sentence (93 % → 95 %): the
  bank-ward derivation fires, quoting the bank-derived sentence.
- **C6** — the MX-vs-fp8 band (0.42 → 0.44): fires.
- **C7 — DISCRIMINATING**: the b-pair swap (2.9184e-9 → 2.9190e-9,
  1.6140e-9 → 1.6143e-9). The swapped pair's ratio (0.5537) still
  formats to "0.55", so the STANDING internal b-refit-ratio check
  stays GREEN on the tampered page (its ok line prints in the same
  run) — only the NEW bank-ward constants trace fires. The
  discrimination is live proof that the pair itself was unverified
  before r344: internal consistency cannot see a swapped pair.
- **C8** — a reports-index prose pin (the TTFT legend "< 0.5 s
  instant" → "< 0.6 s"): fires.

Defects recorded honestly:

- **The instrument's own first-run defect**: part 3's r296 section
  parse compared the raw header line ("qwen kvm4 ===") against the
  bare section name and found 0 of 3 fits — the check fired LOUD
  (`found 0 of 3`) on its very first run, before any green was
  claimed; the header parse now strips the trailing "===". No
  vacuous pass was possible (the arm fails on ≠3).
- **The battery's rev-1 environment defect**: the clean-state
  check_currency tail spawned bare `bash`, which resolves to WSL's
  System32 bash on this host — `python: command not found` inside
  it, and the battery printed R344_CONTROLS_FAIL on a tail that is
  not a gate verdict (the shell run was clean RC 0 before and after).
  Fixed by invoking the MSYS bash explicitly
  (`C:\Program Files\Git\usr\bin\bash.exe`); the full battery re-run
  rev-3 with the full per-control output dump added: all nine
  controls re-fired identically, R344_CONTROLS_OK.
- **The banking-sequence incident**: the first r342 re-freeze was
  cut against the bank's SHA256SUMS before the VERDICT's leg-count
  correction (seventh → sixth — the r343 bank counts five
  consecutive legs, r344 is the sixth) landed, so its manifest pin
  went stale the moment the VERDICT bytes changed. The re-cut ran in
  full and in order: the changed-files census + SHA256SUMS re-cut,
  the r342 tool restored to the landed state, the freeze re-emitted,
  the growth re-proven byte-identical-blocks + exactly +1 — the
  registry holds the re-cut pin (243 manifests, the verifier
  clean).
- **The self-listing staleness**: the changed-files census listed
  the bank's own `changed_files.txt` at its pre-write size — a
  self-referential listing can never capture its own final bytes
  in one pass; fixed with the two-pass fixed-point write (the size
  digits converge) and verified against the on-disk bytes.

## 4. The census (69/69, zero residue)

`census.txt` — the definitive listing: class table, summary, and all
69 lines with disposition + holder. The map is mechanical: built from
the banked r343 census rows, asserted exactly coextensive with them
(any wrong line number would have fired the missing/unmapped guard
before a number was quoted).

The honest boundary, stated per line: the root README (the repo's
main-doc prose) is outside phase F's `docs/reports/` corpus — the
owner directive's sweep target. Its 22 censused residue lines
classify: 10 structural (badges, nav, identity — no measured claim),
7 HELD (the release badge URL form is a live currency anchor; the
Certified-release anchor; the r325 registry members "TTFT −23.3 % at
131072" and the eight TQ TTFT-edge members; the evidence-count claim
site check_currency derives and verifies), and **6
BOUNDARY:DUPLICATE-SITE** lines — hand-written prose whose figures
are multi-site copies with named canonical carriers
(17.25/39.77 s → CONFIGURATION:330/:605 + PERFORMANCE; the FP8-AR
posture figures → CONFIGURATION:272/:899; the MNBT/defer figures →
the CONFIGURATION postures) — none registered in the r325
duplicate-site parity registry. **The r345 candidate**: extend the
registry so those unregistered multi-site figures drift-guard
together with their carriers (the docs-class-sweep law: duplicate
claim sites drift unwatched).

## 5. Why no law-10 oracle legs and no new check_currency law

The generator is untouched — zero corpus bytes (the changed files are
ONE tool + records + this bank; docs/reports is byte-identical to the
r343 landing, every control restore sha-verified) — so there are no
oracle legs when the generator is unchanged. No new check_currency
law: the pins and the three derivations are r293-internal, running
standing on every pass — a gate-side duplicate would pin the same
bytes twice with no byte-form that needs gate-layer anchoring. (The
r345 candidate IS a new law class — the registry extension for
main-doc duplicate sites outside r293's walk — scoped, not rushed:
landing it inside r344 would have buried a gate change in an
increment whose subject is the walked corpus.)

## 6. Gates + instruments at the final tree

- `python tools/ar/r293_truthcheck.py` → **R293_TRUTHCHECK_OK: 16
  reports** (13 skeleton pins + 3 derived sentences + 71 prose pins +
  every prior check, first-run green).
- `python tools/ar/r318_reverify.py` → **R318_FIXREVERIFY_OK: 12/12**.
- `python tools/ar/r319_form_census.py` → **TOTAL_KINDS=3**, hit
  kinds unchanged.
- `ruff check tools/ar/r293_truthcheck.py` → clean (the pin block
  chunk-wrapped under the 120-char face; r293 carries no E501
  exemption).
- check_currency + validate_docs + leak_sweep at PR time per the
  standing gates (see the PR).

## 7. Files changed

- `tools/ar/r293_truthcheck.py` (+687 lines: `PAGE_SKELETON` +4
  entries, the `main()` skeleton loop, `check_kvdt_prose` (3 parts),
  `PROSE_PINS` (71 entries) + `check_prose_pins`, the two `main()`
  wirings).
- This bank: VERDICT.md, census.txt, controls.txt, instruments.txt,
  changed_files.txt, SHA256SUMS.

ZERO corpus bytes: docs/reports is byte-identical to the r343 landing
(verified by the control restores and by git status — the only
tracked modification is the instrument).

## 8. Records re-told in the same PR

Both evidence-count claim sites (README.md + docs/TESTING-arc.md: 325
evidence dirs / 296 VERDICTs of record — check_currency derives them
from the tree and verifies at PR time), the CHANGELOG r344 bullet +
P6.52 heading span r308–r344 + Standing-state extension, the
STATUS_HISTORY P6.52 ledger row, and both archive rows
(MIGRATION_HISTORY.md + TESTING_HISTORY.md, spans r308–r344).
