# r343 — the lane-prose closure + the structural-skeleton pin: prose leaves the table shadow

**Date**: 2026-12-03 · **Phase**: P6.52 docs/gates quality · **Leg**: r343
**Status**: COMPLETE — every face-derived prose sentence on the 9 lane
pages re-derives bank-ward (27/27), the static generator prose is
pinned (27/27), and the heading/caption skeleton is digest-pinned per
page (the silent-SKIP blind spot, found by live probe, now gated);
prose coverage on the walked corpus goes 29 → 334 of 403 censused
lines, with the remaining 69 classified mechanically as the r344
candidate scope.

## 1. The discovery — numeric claims outside every table

The r342 landing closed the digest tier: docs/reports values trace
bank-ward through r293, and the banks verify digest-for-digest. The
r343 self-audit asked what that chain does NOT see — and the answer
is: **any sentence that is not a table cell**. The r293 walk is
table-anchored (a regex per table, per section, per chart); a drifted
prose sentence — the interpretation lines a reader actually reads —
would pass every standing gate and every instrument green.

The census, mechanical: every non-table, non-fence,
decimal-carrying prose line on the 13 walked pages
(docs/reports/*.md) plus the root README — **403 lines**, classified
by form. The genuinely untraced MEASURED class is exactly **27
sentences** (3 per lane page × 9 pages): the solo speed span
("Solo speed spans **74.4–93.8 tok/s** …"), the band interpretation
("…the band tops at 76.1 tok/s for a single request while 3 requests
share down to 28.3 tok/s (37% of the band top)…"), and the TTFT
interpretation ("…68% of the loaded wait is queue+prefill
stagger…"). Another 27 are static generator bytes (the pool note +
the two Notes bullets per page). 29 lines were already traced by
standing checks. 251 are headings/captions. 69 are the residue
scoped below.

## 2. The blind spot, proven live — the silent SKIP

Sizing the coverage is not the same as proving it. The live probe:
edit `### Inter-token latency` to `### Inter token latency` on
qwen3.8-27b-fp8-k3 and run the r342-landed instrument — it prints
`SKIP qwen3.8-27b-fp8-k3: no ITL section` and exits **GREEN**. One
byte-class edit quietly zeroes every section-regex check on the
page: coverage that evaporates without a single failure line. This
is not a hypothetical — it fired on the first try, and the same
class applies to every `re.search(r"### …", text)` in the
instrument (dozens of sites).

The fix is the structural-skeleton pin: `PAGE_SKELETON` — for each
of the 9 lane pages, the strip()ed heading + image-caption lines
(both `![…]` and `<i>…</i>` forms), fences excluded, document order —
**620 lines total** (64/67/64/67/64/67/75/75/77 per page),
digest-pinned as (count, sha256). A drifted heading, a reworded
caption, a dropped chart line, an added section — any of them breaks
the digest before the section checks can silently skip. The pin is
re-frozen consciously on a legitimate regen (the generator's own
next run re-digests; the comment block in the instrument records
this).

## 3. The instrument — three additions to r293 (13 → 16 report scope unchanged; the lane prose joins)

`tools/ar/r293_truthcheck.py` gains, all inside the standing walk:

- **`check_lane_prose`** — the 27 measured sentences re-derived
  BANK-WARD with the generator's own derivations (p139_report.py
  studied read-only; no code shared, per the mirror law):
  - **solo-span**: lo/hi decode_tps (max_tokens / (total_s −
    ttft_s)) over the good solo faces + the n8 floor clause (the
    min per_user_mean_tps n8 face across the conc grid);
  - **band-interp**: the `_ctx_edge` n1/nmax edges with
    `_solo_fill_edge` decode_tps fills at lastc and n8k, with
    **both R287 branch variants** — the degenerate `n_at_last == 1`
    form ("the conc grid at this rung measured single-request faces
    only") and the loaded form ("band tops at … share down to … % of
    the band top") plus the 8K spread bit;
  - **TTFT-interp**: w1/wx from the ttft_mean_s/ttft_max_s edges,
    "{:.0f}% of the loaded wait is queue+prefill stagger" =
    100·(wx−w1)/wx, with the generator's `ttft_fmt` (2-dec under
    10 s, else 1-dec) and its own degenerate branch.
- **`STATIC_PROSE_PINS`** — the pinned class (the r341 convention:
  constants and static prose have no upstream artifact to
  re-derive from, so the shipped generator bytes are pinned): the
  pool note ("TurboQuant dtypes multiply the pool up to 3.68x…") +
  the two Notes bullets (the r240b cold-face acceptance note, the
  prefill client-vs-device note) × 9 pages = 27 sentences.
- **`check_page_skeleton` + `PAGE_SKELETON`** — the digest pin above,
  wired to run FIRST in `check_report`, before every section-regex
  check, so a drifted heading cannot quietly zero them (the
  ordering is control-proven, C1b).

First-run: all 27 measured sentences trace — **coverage, not
corruption**, the fifth consecutive leg of the pattern (r338, r339,
r340, r341, r343: no drift ever existed in the shipped bytes).

**Both branches of every form ship on real pages** — no unexercised
branch among the three derivations: the degenerate band/TTFT forms
live on gemma-4-31b-fp8 and gemma-4-31b-mxfp8 (their 64K rung
measured single-request faces only); the loaded forms on the other
seven lanes. The unexercised-but-faithful set, disclosed: the
`_solo_fill_edge` solo-fill fallback paths (no shipped lane page
needs the fill — every band edge's ctx is covered by its conc grid),
and the empty-`npin` branch (unreachable while the pins hold).

## 4. Negative controls (eight live, machine-captured)

`controls.txt` — every tamper verified ON DISK before its tool run
(the tamper-verify gate), FULL r293 output captured per control,
every restore sha-verified byte-identical, clean-state re-proof
after the battery (16 reports, RC 0), ends **R343_CONTROLS_OK**
(8 fired / 0 miss / 8 restores):

- **C1a — the PRE half of the discriminating pair**: the SAME
  heading tamper run against the **HEAD instrument** (git show
  HEAD:tools/ar/r293_truthcheck.py, the r342-landed bytes): the
  silent SKIP prints and the run exits **RC 0 — GREEN**. The blind
  spot, live, on the exact pre-r343 code.
- **C1b — the POST half**: the tree instrument on the same tamper
  fires `FAIL qwen3.8-27b-fp8-k3: structural skeleton drifted`, and
  the ORDER-PROOF shows the FAIL @5964 preceding the silent SKIP
  @6878 — the gate runs before the section checks, so the SKIP can
  no longer mask.
- **C2** — a caption edit (gemma-4-31b-mxfp4 decode-chart caption):
  fires. Captions are skeleton lines, not section anchors — before
  r343 nothing watched them at all.
- **C3** — a heading line DELETED (qf0): the count arm fires (63
  lines vs pinned 64) — the digest is not the only discriminator.
- **C4** — a measured solo-span cell (74.4 → 74.9, qf3): fires; the
  skeleton stays pinned on the same run (the prose checks are
  isolated from the structural pin).
- **C5** — the band-interpretation % (37% → 39%): fires.
- **C6** — the TTFT stagger % (68% → 61%): fires.
- **C7** — a static pin byte (3.68x → 3.69x, gemma fp8): fires with
  the skeleton still pinned (isolation, the mirror of C4).

The battery script's own rev-1 defect, recorded honestly: the
deletion control tripped the "new bytes already present" guard —
`b"" in pristine` is vacuously True — so the tamper-verify gate
marked MISS and correctly SKIPPED the tool run (no vacuous firing;
the file was never touched). Guard fixed (`if new and …`); the full
battery re-run rev-2, all eight controls live.

## 5. The census (PRE 29 → POST 334 of 403; the 69-line residue scoped)

`census.txt` — the mechanical census: class table, PRE/POST, and the
per-line listing (all 403 with final class + page + line number).

| Class | Lines | POST |
|---|---|---|
| NEW (the 27 measured sentences) | 27 | re-derived bank-ward |
| CONST (static generator prose) | 27 | pinned |
| TRACED (itl-span 9, queue 7, temp 3, tokens-hour 9, annex-interp 1) | 29 | standing checks |
| SKELETON (heading 70 + caption 181 — the decimal-carrying subset of the 620 pinned lines) | 251 | digest-pinned |
| RESIDUE: NARRATIVE | 38 | r344 candidate |
| RESIDUE: CONFIG/IDENTITY prose | 27 | r344 candidate |
| RESIDUE: BLOCKQUOTE (gemma prompt-budget notes) | 3 | r344 candidate |
| RESIDUE: PROVENANCE (kv-page Banks bullet) | 1 | r344 candidate |

**The r344 scope, stated per the r340→r341 convention**: the 69
residue lines are (a) the 38 NARRATIVE lines — the kv pages' and the
READMEs' hand-annotated banked-fact prose (pool sizes, GiB figures,
dtype ratios, fit coefficients, headline deltas), each number real
and bank-derived but each SENTENCE hand-written, so closing them
means per-sentence bank-ward derivations or provenance-pinned
annotations; (b) the 27 CONFIG/IDENTITY lines — the r341
config/constants class in prose form (Test parameters strings, model
identity lines, harness-methodology bullets: static generator config
text with per-page variants, pin-able but 27 distinct strings);
(c) the 3 gemma prompt-budget blockquotes; (d) the kv-page Banks
bullet (its named banks are already existence-checked by the
METHODOLOGY/lane checks; the sentence itself is hand-annotated).

Census self-audits, recorded honestly: the rev-1 scratch classifier
missed the annex-interpretation rule — the gemma-4-31b-mxfp4 annex
sentence fell to UNCLASSIFIED:lane; the standing `check_annex_section`
(r293:1323) already re-derives it bank-ward, so this was a
classifier gap, not a coverage gap; the rule was added and the line
classes TRACED. The rev-1 scratch writer also printed the fallback
classes as `?` in the raw dump (the fallback lived in the count
pass); the bank census applies the full rule set per line and
asserts zero ERROR rows.

## 6. Why no law-10 oracle legs and no new check_currency law

The generator is untouched — zero corpus bytes (the changed files
are ONE tool + records + this bank; docs/reports is byte-identical
to the r342 landing, every control restore sha-verified) — so there
are no oracle legs to run when the generator is unchanged. And no
new check_currency law: the prose trace and the skeleton pin are
r293-internal, running standing on every pass; a gate-side
duplicate would pin the same bytes a second time with no byte-form
that needs gate-layer anchoring (the currency laws pin the main-doc
anchors; the lane-page prose has no chart-label carrier outside the
pages r293 already walks).

## 7. Gates + instruments at the final tree

- `python tools/ar/r293_truthcheck.py` → **R293_TRUTHCHECK_OK: 16
  reports** (the 9 skeleton pins + 27 prose traces + 27 static pins
  + every prior check, first-run green).
- `python tools/ar/r318_reverify.py` → **R318_FIXREVERIFY_OK: 12/12**.
- `python tools/ar/r319_form_census.py` → **TOTAL_KINDS=3**, hit
  kinds unchanged.
- `ruff check tools/ar/r293_truthcheck.py` → clean.
- check_currency + validate_docs + leak_sweep at PR time per the
  standing gates (see the PR).

## 8. Files changed

- `tools/ar/r293_truthcheck.py` (+282 lines: the generator-mirror
  helpers `_reqlab`/`_pick_n1`/`_pick_nmax`/`_ctx_edge`/
  `_solo_fill_edge`, `STATIC_PROSE_PINS`, `check_lane_prose`,
  `PAGE_SKELETON`, `check_page_skeleton`, and the two call-site
  wirings inside `check_report`).
- This bank: VERDICT.md, census.txt, controls.txt, instruments.txt,
  changed_files.txt, SHA256SUMS.

ZERO corpus bytes: docs/reports is byte-identical to the r342
landing (verified by the control restores and by git status — the
only tracked modification is the instrument).

## 9. Records re-told in the same PR

Both evidence-count claim sites (README.md + docs/TESTING-arc.md:
324 evidence dirs / 295 VERDICTs of record — check_currency derives
them from the tree and verifies at PR time), the CHANGELOG r343
bullet + P6.52 heading span r308–r343 + Standing-state extension,
the STATUS_HISTORY P6.52 ledger row, and both archive rows
(MIGRATION_HISTORY.md + TESTING_HISTORY.md, spans r308–r343).
