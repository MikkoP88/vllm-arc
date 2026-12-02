# r322 — the changelog unfrozen + gated: the last r306 freeze-class member

**Phase**: P6.52 · **Date**: 2026-12-02 · **Image**: cert32 (docs-only
increment — `rel/v0.30.0-b70-cert32`, fork_sha
`39302ee15879b9b2a3c9ab860a22277f82cb751f`)

## VERDICT: GREEN — the last ungated member of the r306 freeze class is
closed: CHANGELOG.md carries entries for P6.50/P6.51 and P6.52, and
check_currency now anchors the changelog to the README phase claim with
both-directions negative controls proven at write time.

## The finding (the freeze)

CHANGELOG.md froze at the cert32 cut: its only `## P6.` entry was
P6.49 and P6.50/P6.51/P6.52 had ZERO mentions (grep-verified) — while
the doc's own header promises "Every certified release and closed
phase, newest first" and README:54 claims "per-cert and per-phase
entries". The ledger had moved on: the P6.50/P6.51 fold row (phase 4
CLOSED EMPTY via r289/r291; phase 5 ARITHMETICALLY CLOSED via r292) is
dated 2026-11-30, and P6.52 is fourteen increments deep (r308–r321).
The cert32 entry covers only the r296→r304 improvement arc, and the
only W4A8 mentions are the earlier P-I r252 lane — the closed phases
were genuinely unrecorded, not folded. Same class as the r313
(phase-ledger) and r318 (evidence-index archives) members: a promised
record frozen behind the ledger with nothing firing.

## The fix

1. **The two missing entries landed, newest-first** per the doc's own
   heading conventions (H2, ` — ` em-dash, trailing date):
   - `## P6.52` — the post-cert32 close-out arc entry: the r308/b
     truthfix, the r309–r314 ungated-drift closure, the r315 KV
     ladders, the r316 tutorial-deps sweep, the r317/r318/r319
     three-pass COMPLETE (per-pass totals 12 → 5 → 1), the r320/r321
     holding instruments + testing-doc paragraph, with every bank
     cited per the STATUS ledger row.
   - `## P6.50/P6.51` — the fold entry, facts byte-true to the ledger
     fold row: phase 4 CLOSED EMPTY (r289 analysis + r291 decisive
     acceptance probe: V byte-identical at every n1 face, K
     byte-identical at the cleanest face, mxfp4 KV dominant at every
     measured operating point), phase 5 ARITHMETICALLY CLOSED on Xe2
     (r292: the W4A8 custom-kernel ceiling rate-free at ≤ 0.78 %
     decode / exactly 0 prefill against a strictly-positive conversion
     tax), no engine bytes — cert32 was triggered by the P6.49 arc
     instead; the three 2026-11-30 banks cited.
2. **check_currency gains the r322 block** (same design family as
   r313/r318): derives the phase from the README claim and requires an
   entry heading matching `^## .*P<N>.<NN>([^0-9]|$)` — covering every
   heading form the changelog conventions produce (dedicated phase
   entry `## P6.NN —`, fold `## P6.NN/P6.MM —`, and the
   cert/leg-embedded forms `## rel/... — P6.NN:` / `## rNNN — P6.NN:`)
   — byte-safe against phase-number prefix collisions (`P6.5` never
   matches `P6.52`: the next byte is a digit).

## Proof (`controls.txt` — run live at bank time, exact outputs banked)

- **Control 1 (freeze direction, the historical defect)**: with the
  entries removed (targeted stash of CHANGELOG.md only — the ledger
  and both archives keep their P6.52 rows), the gate fires EXACTLY ONE
  phase-anchor HIT (the new CHANGELOG block) with the other four phase
  anchors green → RC=1; restored.
- **Control 2 (drift direction)**: README claim bumped P6.52 → P6.53
  → ALL FIVE phase anchors fire together (STATUS header, STATUS row,
  both evidence-index archives, CHANGELOG) → RC=1; restored.
- **Clean state**: all anchors green → RC=0.
- The controls also caught the sequencing effect live and correctly:
  the half-banked state (bank dir created, counts not yet re-told)
  fired the two r310 evidence-count anchors until the re-tell landed —
  the count gate proving itself in passing.

## Instruments at HEAD (`instruments_at_head.txt`)

All three corpus-truth instruments re-run fresh after the edits:
`R293_TRUTHCHECK_OK: 11 reports`, `R318_FIXREVERIFY_OK: 12/12`, census
`TOTAL_KINDS=3` with the hit KINDS unchanged from the r321 baseline
(curl-in-fence bare URLs, fence-interior double-spaces, the banked
'Paris our our' corruption-quote bytes — the two CHANGELOG hits are
the pre-existing quotes, line-shifted by the insertion). The
convention-count totals shift (self-describing bytes: the new entries
+ the STATUS row extension add em-dash/tok/s/cert32 mentions); no new
mechanical hits.

## Gates

- `tools/leak_sweep.sh` (full pattern set): clean at bank time and
  re-run after staging.
- `tools/check_currency.sh`: clean (`rel/v0.30.0-b70-cert32`).
- `tools/validate_docs.py`: 0 errors / 0 advisories across 29 fork docs.
- Evidence totals at bank close: **303 evidence dirs / 274 VERDICTs of
  record**; both counted claim sites re-told in this same change
  (`README.md`, `docs/TESTING-arc.md`).

## Files

- Changed (5): `CHANGELOG.md` (the two entries), `tools/check_currency.sh`
  (the r322 block), `README.md` + `docs/TESTING-arc.md` (evidence-count
  re-tell), `docs/history/STATUS_HISTORY.md` (P6.52 row extension for
  r322).
- Bank: `VERDICT.md`, `instruments_at_head.txt`, `controls.txt`,
  `changed_files.txt`, `SHA256SUMS`.
