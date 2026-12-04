# r345 — the r325 duplicate-site registry extension (the six root-README multi-site figures)

VERDICT: GREEN — registered, controls-proven, gate-clean. The r344 residue
census's last named boundary class (BOUNDARY:DUPLICATE-SITE, 6 lines) is
closed: every multi-site figure that ships in the root README now carries a
per-file line-count pin in the check_currency duplicate-site registry, so no
single-site silent drift is possible on any of the six figures — not
cross-file (a site deleted from a secondary carrier), and not intra-file
(a site drifting while a same-page sibling still carries the value, the
carrier-collision blind spot).

- Date: 2026-12-04
- Phase: P6.52 (docs/gates quality); operative phase F (the deep-truth sweep)
- Files changed: tools/check_currency.sh (the registry block — ONE tool) +
  this bank + the follower records (CHANGELOG / STATUS_HISTORY /
  MIGRATION_HISTORY / TESTING_HISTORY / the two evidence-count claim sites).
  docs/reports is byte-identical to the r344 landing; every control restore is
  sha-verified.

## Scope: the six boundary figures

From `results/2026-12-03-p652-r344-residue-prose/census.txt` rows 339–367,
the 6 root-README duplicate-site lines the r344 census dispositioned as
"held by the currency/registry laws" while the duplicate-site relation itself
was UNREGISTERED (the r325 registry covers only its own era's TQ figures):

- F1  the pool-moves/kvauto concept — README:133 "tracks boot-day free
  memory; TTFT/t1.0-agg columns are the dtype"
- F2  the fp8-default TTFT pair — README:147 "true-default fp8 TTFT is
  17.25/39.77 s"
- F3  the FP8-AR posture figures — README:294 "U8k −13 %, U64k −8.2 %,
  U32k −3.8 %, C32k −4.6 %" (+ the README:108 band "every face −3.8…−13 %")
- F4  the MNBT figures — README:302 "+8–13 %, KV +6.8 %, decode-neutral"
- F5  the defer figure — README:307 "U64k TTFT 51.16 s, bystander p95/max
  1580/1599 ms"
- F6  the defer regression — README:309 "(32k-class prompts regress +4.2 s)"

## The full-token census (the curated-net gap law, live again)

The registry is built from a MECHANICAL census, not from the r344 narrative's
carrier list. Every probe token ran across all 124 tracked markdown docs
(`git ls-files *.md`, results/ banks and vllm_gaudi/ sources excluded) —
census.txt below holds the complete site lists. The walk-era narrative census
MISSED real sites and named a phantom:

- MISSED: `docs/release_notes.md:296–298` — the cert-image release notes
  carry the FP8-AR posture figures ("U8k −13 %, U64k −8.2 % TTFT").
- MISSED: `external_patches/oneccl/README.md:47` — the patch README's
  bottleneck row "U8k −13.0 % / U64k −8.2 % / U32k −3.8 % / C32k −4.6 %",
  a file no docs walk ever covered.
- MISSED: `docs/PERFORMANCE-arc.md:879/:882` — the stall-levers guidance
  prose ("capacity +6.8 %", "+6.8 % capacity, +8–13 % TTFT") beside the A/B
  table at :505–:513 whose shipped forms are −13.0 %/−8.2 %/−3.8 %/−4.6 %.
- MISSED: `docs/CONFIGURATION-arc.md:610` (a second "boot-day free" site
  beside the :69 posture sentence) and `:806` (the long-context profile row
  carrying BOTH the 51.16 figure and the +4.2 s regression — a
  wrapped-table continuation line, 571 chars).
- MISSED: `docs/envs.md:113` — the LMC_DEFER_MIN_TOKENS row ("regresses
  that face +4.2 s (r48k)").
- PHANTOM: the r344 census narrative named STATUS-arc as a 51.16 carrier —
  the full-token census shows STATUS-arc holds NO "51.16" anywhere. The
  registry is built from the mechanical census, so the phantom never
  entered a pin.

## The registry design: per-file LINE-COUNT pins, not presence

The r325 precedent (check_currency's TQ registry) pins PRESENCE per file.
r345 pins LINE COUNTS per file: `docs/CONFIGURATION-arc.md` carries the
defer regression "+4.2 s" at THREE sites (:388/:806/:908), the MNBT band
"+8–13 %" at three (:274/:805/:822) and "+6.8 %" at three — a presence-only
row stays green while one of the three sites silently drifts (the
carrier-collision blind spot — another same-page cell still holds the value;
the r340 C2 class). The census counts are the pins; a legitimate re-telling
that adds or moves a site re-freezes the counts consciously (the r342
freeze convention).

Fourteen byte-stable forms, 41 file-level pins (the registry block at
`tools/check_currency.sh:319-332`):

- `17.25` — README:1 (:147), CONFIGURATION:2 (:330/:605),
  PERFORMANCE:3 (:713/:868/:940)
- `39.77` — the same six sites as the pair
- `−13 %` — README:2 (:108-band + :294), CONFIGURATION:2 (:272/:899),
  release_notes:1 (:298)
- `−8.2 %` — README:1, CONFIGURATION:2, release_notes:1, oneccl:1,
  PERFORMANCE:1 (:512)
- `−3.8 %` — README:1 (:294 — the band does NOT contain this substring:
  the band form is "−3.8…−13 %"), CONFIGURATION:2, oneccl:1,
  PERFORMANCE:1 (:511)
- `−4.6 %` — README:1, CONFIGURATION:1, oneccl:1, PERFORMANCE:1 (:513)
- `−13.0 %` — oneccl:1 (:47), PERFORMANCE:1 (:510) — a DIFFERENT shipped
  byte form at those two sites
- `−3.8…−13 %` — README:1 (:108)
- `+8–13 %` — README:1 (:302), CONFIGURATION:3 (:274/:805/:822),
  PERFORMANCE:1 (:882)
- `+6.8 %` — README:1 (:302), CONFIGURATION:3 (:274/:805/:822),
  PERFORMANCE:2 (:879/:882)
- `51.16` — README:1 (:307), CONFIGURATION:2 (:330/:806),
  PERFORMANCE:1 (:886)
- `1580/1599` — README:1 (:307), CONFIGURATION:2 (:275/:806)
- `+4.2 s` — README:1 (:309), CONFIGURATION:3 (:388/:806/:908), envs:1 (:113)
- `boot-day free` — README:1 (:133), CONFIGURATION:2 (:69/:610)

The FP8-AR faces ship in DIFFERENT byte forms per site — "−13 %" at
README:294, CONFIGURATION:272/:899 and release_notes:298, but "−13.0 %" at
oneccl:47 and PERFORMANCE:510 — so each FORM is pinned at its own censused
files rather than normalizing (config-parity: no shorthand; the byte form is
the pin). Every count was preflighted with the gate's own `grep -cF`
semantics BEFORE the block was written (the gate-census preflight law).

## The band derivation arm

The README:108 band "every face −3.8…−13 %" must still DERIVE from the four
face members (13 / 8.2 / 3.8 / 4.6 — sorted min/max, the r325 TQ derivation
precedent): a member re-telling that forgets the band — the exact r318 defect
class — fails even when every member row still carries its byte. The
extraction anchors on the stable prose around the band ("every face … )")
and FAILS LOUD on an empty or malformed extraction (never a silent equal).
C4 proves the double fire live: a band-only drift fires BOTH the presence
row AND the derivation arm.

## The boundary (the no-duplicate law)

- `docs/reports/qwen3.8-27b-fp8-kv-cache-dtype.md:26` carries "boot-day free
  memory" as the concept's third site — held by r293's PROSE_PINS (the
  full-line pin) and NOT re-pinned in the registry: the relation is held
  across all three files by r293 + this registry together, with no double
  watch.
- `docs/reports/qwen3.8-27b-mxfp8-k0.md:226` carries "+4.2 s" in the
  added-first-token-wait table — a DIFFERENT measured figure with a
  coincident value, bank-ward traced by r293's decomposition check
  (r293_truthcheck.py:2060–2075, anchor `| Context | added wait @ n2 |`) and
  never a registry site. C8 proves no over-watch live.
- `CHANGELOG.md:578/:2699` mention the figures — history records, not claim
  sites (the r325 convention); `docs/history/*` era notes likewise.

## The nine controls (controls.txt — live, machine-captured, rev-2)

Every tamper verified ON DISK before its gate run (the r343 tamper-verify
gate), FULL gate output captured per control, every restore sha-verified
byte-identical, clean-state re-proof after the battery (check_currency RC 0 +
r293 OK 16 reports).

- C1  cross-file single-site drift: README "+6.8 %" → "+6.9 %" — the count
  row fires (1 → 0). FIRED.
- C2  DISCRIMINATING intra-file drift: CONFIGURATION:908 "+4.2 s" →
  "+4.3 s" (one of CONFIGURATION's THREE sites) — the count arm fires
  3 → 2 where a presence-only row stays green (CONFIGURATION still carries
  two). FIRED — the carrier-collision blind spot caught live; the
  count-pin design proven, not assumed.
- C3  the member at the site the r344 narrative census MISSED:
  release_notes:298 "−8.2 %" → "−8.1 %". FIRED.
- C4  the band: README:108 "−3.8…−13 %" → "−3.9…−13 %" — BOTH the band
  presence row AND the derivation arm fire. FIRED.
- C5  the defer figure at the CONFIGURATION posture table: :330 "51.16" →
  "51.17". FIRED.
- C6  the pool concept: CONFIGURATION:69 "boot-day free" → "boot-day
  available". FIRED.
- C7  the fp8-default TTFT pair's U64k member: README:147 "39.77" →
  "39.78". FIRED.
- C8  the NO-OVER-WATCH discriminator: mxfp8-k0:226 "+4.2 s" (the
  coincident DIFFERENT measured figure) — the r345 REGISTRY stays silent
  while the r336 chart-label carrier law fires correctly on its own bytes
  (the cell carries the queue_ctx SVG's "4.2" label) and r293 fires on its
  own decomposition trace. REGISTRY-SILENT-OK — the coincident value is
  held by its OWN laws, not the registry.
- C9  the external-patches site no walk ever covered: oneccl:47 "−13.0 %"
  → "−13.1 %". FIRED.

hits=9 miss=0 restore_bad=0 → R345_CONTROLS_OK

## Honest defect records

1. The band-extraction first-run defect (instrument): the first-cut pattern
   `grep -oE '[0-9.]+…[0-9.]+'` demanded digits adjacent to the ellipsis,
   but the shipped band is "3.8…−13" — a U+2212 rides between the ellipsis
   and the max — so the pattern could NEVER match. The arm fired LOUD on
   the gate's very first run with the block (empty extraction → HIT,
   before any green was claimed; no vacuous pass was possible because the
   empty extraction fails, never silently equals — the fail-loud design
   did its job). Diagnosed by hexdump (e2 88 92 33 2e 38 e2 80 a6 e2 88 92
   31 33 = −3.8…−13); fixed with segment-then-tokens extraction anchored
   on "every face" + a count==2 guard.
2. The rev-1 battery bookkeeping defect (battery): tamper() returned the
   sha of the file AFTER writing the tampered bytes, so restore() compared
   pristine files against tampered shas — all 9 controls marked
   RESTORE_BAD while the tree was actually pristine (verified: git status
   showed only the check_currency.sh modification). Fixed by capturing the
   pristine sha BEFORE the write.
3. The rev-1 C8 capture-expectation defect (battery): C8 expected
   full-gate-clean (RC 0), but the gate correctly fired on the r336
   chart-label carrier law — the tampered cell carries the queue_ctx SVG's
   "4.2" label. A capture defect, not an instrument defect (the r340 C2b
   class): the r345 registry itself stayed silent, which is exactly what C8
   proves. Fixed: the discriminator is registry silence ("r345 registry
   form" absent from the gate output); non-r345 HITs are recorded as
   unrelated standing laws firing correctly on their own bytes, and the
   r293 co-fire is logged to prove the coincident value is held by its own
   trace.

## No corpus bytes; no law-10 oracle legs

The changed files are ONE tool + this bank + the follower records.
docs/reports is byte-identical to the r344 landing. No law-10 oracle legs:
the generator (r293) is untouched, and the registry block is a NEW gate law —
the r345 candidate IS the law class the r344 VERDICT scoped explicitly
("landing it inside r344 would bury a gate change in an increment whose
subject is the walked corpus"); a gate-side duplicate of r293's reports
watch would pin the same bytes twice for no coverage gain.

## Records re-told

- CHANGELOG: the r345 bullet after the r344 bullet; the P6.52 heading span
  r308–r344 → r308–r345; the Standing-state extension appended.
- `docs/history/STATUS_HISTORY.md` line 66: the P6.52 ledger row extended
  with the r345 clause + this bank path (paren-balance 0 / min 0).
- `docs/history/MIGRATION_HISTORY.md` row 41 + `docs/history/TESTING_HISTORY.md`
  row 52: spans r308–r345, clauses, bank paths.
- Both evidence-count claim sites re-told: 326 evidence dirs / 297 VERDICTs
  of record (README.md:346 + docs/TESTING-arc.md:299 — check_currency
  derives them from the tree; 326/297 verified).
- The r342 registry re-frozen at 244 manifest pins (this bank's own
  SHA256SUMS manifest pin; the growth path exercised consciously, every
  other block byte-identical).

## Gates (at the final tree)

check_currency RC 0 (clean rel/v0.30.0-b70-cert32); validate_docs 0 errors /
0 advisories across 29 fork docs; leak_sweep clean at bank-time and
post-add; bash -n clean on the edited tool (the one tool changed is the
shell gate — no python face touched, so no ruff leg this increment);
r293 R293_TRUTHCHECK_OK 16 reports; r318 FIXREVERIFY_OK 12/12; r319
census TOTAL_KINDS=3; the r342 verifier clean at 244 SUMS files.
instruments.txt holds the captured runs.
