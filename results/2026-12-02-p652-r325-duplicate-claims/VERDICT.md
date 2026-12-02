# r325 — the duplicate-claim-site parity registry

**Phase**: P6.52 · **Date**: 2026-12-02 · **Image**: cert32 (docs-only
increment — `rel/v0.30.0-b70-cert32`, fork_sha
`39302ee15879b9b2a3c9ab860a22277f82cb751f`)

## VERDICT: GREEN — the r318 defect class is now gated: the canonical
byte form of every multi-site claim is pinned at every site where it
is stated, and the TQ band is held to its derivation members.

## The class

The r318 pass proved the duplicate-claim-site drift class live: the TQ
TTFT-edge band was FALSE at all three of its sites at once
(CONFIGURATION + README + PERFORMANCE) — one canonical derivation,
three copies, all three stale together. The class law
(docs-class-sweep: duplicate claim sites drift unwatched) says the
FIXED copies are held together by nothing: a future edit that changes
one copy without the others would drift silently — no structural gate
sees numeric claims.

## The fix

`tools/check_currency.sh` gains the r325 block, two mechanisms:

1. **The registry** — canonical byte forms pinned at every site:
   - `−7…−17 %` — the TQ TTFT-edge band (README, CONFIGURATION,
     PERFORMANCE);
   - `103.4 tok/s @ 8K` — the decode record (README, CONFIGURATION,
     PERFORMANCE, STATUS-arc);
   - `TTFT −23.3 % at 131072` — the fp8-cont headline gain (README,
     CONFIGURATION, STATUS-arc, PATCHES).
   A site that no longer carries its claim's canonical form fails.
2. **The TQ members + derivation guard** — the eight derivation
   members (`−11.4 −17.0 −7.8 −14.5 −10.3 −15.1 −7.1 −10.1`) are
   checked per-number at every site: each site wraps the tuple across
   DIFFERENT line breaks (verified: no two sites break at the same
   member), so byte-parity on the full tuple is wrap-fragile. And the
   band must still DERIVE from the members — floor(min) and floor(max)
   of the eight numbers must equal the band's edges — so a future
   re-derivation that updates the members but forgets the band (the
   exact r318 defect) fires.

## Proof (`controls.txt` — run live at bank time, every tamper
verified-landed before its gate run)

- **Control 1 (record single-site drift)**: README `103.4` → `103.5`
  → the registry fires for README → RC=1; restored.
- **Control 2 (TQ member single-site drift)**: CONFIGURATION
  `−17.0` → `−17.1` → the member check fires for CONFIGURATION →
  RC=1; restored.
- **Control 3 (TQ band single-site drift)**: PERFORMANCE
  `−7…−17` → `−7…−18` → the registry fires for PERFORMANCE → RC=1;
  restored.
- **Control 4 (gate-internal derivation guard)**: the gate's
  registered members max `17.0` → `18.0` with the band left behind →
  the derivation guard fires (floor(max)=18 vs band 17) → RC=1;
  restored — the r314/r324 vacuity-hardening family applied to the
  registry itself.
- **Clean state**: all anchors green → RC=0 (after the count re-tell
  and this VERDICT complete the derived totals).
- Every prior anchor family stayed green through all four tamper runs
  (each control fired exactly its own anchor).

## Instruments at HEAD (`instruments_at_head.txt`)

All three corpus-truth instruments re-run fresh after the edits:
`R293_TRUTHCHECK_OK: 11 reports`, `R318_FIXREVERIFY_OK: 12/12`, census
`TOTAL_KINDS=3` with the hit KINDS unchanged.

## Gates

- `tools/leak_sweep.sh` (full pattern set): clean at bank time and
  re-run after staging.
- `tools/check_currency.sh`: clean (`rel/v0.30.0-b70-cert32`).
- `tools/validate_docs.py`: 0 errors / 0 advisories across 29 fork docs.
- Evidence totals at bank close: **306 evidence dirs / 277 VERDICTs of
  record**; both counted claim sites re-told in this same change
  (`README.md`, `docs/TESTING-arc.md`).

## Files

- Changed (4): `tools/check_currency.sh` (the r325 block), `README.md`
  + `docs/TESTING-arc.md` (evidence-count re-tell),
  `docs/history/STATUS_HISTORY.md` (P6.52 row extension for r325).
- Bank: `VERDICT.md`, `controls.txt`, `instruments_at_head.txt`,
  `changed_files.txt`, `SHA256SUMS`.
