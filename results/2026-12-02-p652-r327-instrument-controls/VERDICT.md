# r327 — the instrument control bank: r293 / r318_reverify /
r319_form_census proven to FIRE

**Phase**: P6.52 · **Date**: 2026-12-02 · **Image**: cert32 (docs-only
increment — `rel/v0.30.0-b70-cert32`, fork_sha
`39302ee15879b9b2a3c9ab860a22277f82cb751f`)

## VERDICT: GREEN — the r326 method extended to the gate-adjacent
instruments: every corpus-truth instrument now has banked negative-
control evidence that it fires on a defective tree, not only green
outputs from healthy ones.

## The gap

The three instruments' GREEN outputs are banked every tick — but until
now no bank proved any of them FIRES. A vacuous instrument (one whose
checks silently match everything) would produce exactly the same green
lines. The never-a-vacuous-green law demands the negative direction.

## The controls (`controls.txt` — run live at HEAD, every tamper
verified-landed before its instrument run, every restore diff-verified
after)

- **I1 — r293_truthcheck**: the qwen kv-dtype report's fp8_e4m3 1K row
  ITL p50 tampered 39.7 → 39.8 (a cell r293 traces row-by-row through
  `check_kvdt_report`) → r293 FAILS with row-and-cell specificity:
  `FAIL ... fp8_e4m3 1024: itl shows '39.8', artifacts say '39.7'`,
  `R293_TRUTHCHECK_FAIL: 1 failure(s)`, RC=1; restored (diff-verified)
  → `R293_TRUTHCHECK_OK: 11 reports`, RC=0.
- **I2 — r318_reverify**: the envs.md `VLLM_ARC_LMC_MX_GATE` knob row
  (the r317 finding-4 fix site) deleted → reverify FAILS on F4
  (`FAIL F4 envs.md row cites the real read site
  patches/lmc_mx_boot_gate.py:128`), `R318_FIXREVERIFY_FAIL`, RC=1;
  restored → `R318_FIXREVERIFY_OK: 12/12`, RC=0.
- **I3 — r319_form_census**: a trailing-whitespace line injected into
  docs/STATUS-arc.md → the census reports the hit as a NEW kind with
  the tampered doc and line named (`trailing-ws 1 hits
  docs/STATUS-arc.md 215`), TOTAL_KINDS 3 → 4; restored → TOTAL_KINDS=3.
  Class note, recorded honestly: the census is an instrument, not a
  gate — it exits 0 by design in both states; its fire is
  output-discrimination (a new kind + a named site), which is exactly
  what its consumers (the per-tick VERDICT narrative) gate on.

## The standing picture after r326 + r327

Every dated check_currency anchor family AND every corpus-truth
instrument now carries banked both-direction evidence: the green half
from every tick's instruments_at_head, the fire half from the r322–
r325 control banks (gate blocks) and this bank (instruments).

## Gates

- `tools/leak_sweep.sh` (full pattern set): clean at bank time and
  re-run after staging.
- `tools/check_currency.sh`: clean (`rel/v0.30.0-b70-cert32`).
- `tools/validate_docs.py`: 0 errors / 0 advisories across 29 fork docs.
- Evidence totals at bank close: **308 evidence dirs / 279 VERDICTs of
  record**; both counted claim sites re-told in this same change
  (`README.md`, `docs/TESTING-arc.md`).

## Files

- Changed (3): `README.md` + `docs/TESTING-arc.md` (evidence-count
  re-tell), `docs/history/STATUS_HISTORY.md` (P6.52 row extension for
  r327).
- Bank: `VERDICT.md`, `controls.txt`, `changed_files.txt`,
  `SHA256SUMS`.
