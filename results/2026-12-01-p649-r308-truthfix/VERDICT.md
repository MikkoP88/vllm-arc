# VERDICT — r308: the r293 truth-instrument regression fix + the cert32 generator port

| | |
|---|---|
| **Increment** | P6.49 phase-F follow-on (r308) — the post-cert32 truth-instrument regression found, root-caused, fixed, and closed |
| **Date** | 2026-12-01 |
| **Result** | **GREEN** — `R293_TRUTHCHECK_OK` on the shipped docs/reports tree (83 FAILs → 0) and on the R287-only regen; three byte-diff oracles prove the generator port; ruff clean |

## The finding

The cert32 docs sweep (r305) hand-edited the qwen kv-cache-dtype
report (the Engine-row provenance clause + the fp8-KV
continuation-override section). Post-sweep, the phase-F truth
instrument (`tools/ar/r293_truthcheck.py`) FAILED 83 checks on the
shipped docs/reports tree — while an oracle regen from the
pre-port generator, byte-identical to shipped except exactly those
two edits, passed GREEN (`r293_stagea.txt` vs `r293_prefail.txt`:
224 lines vs 141; every ok line identical except the footer-bank
count). The 83: **60 completion-ladder cells + 23 main-dtype-table
rows** (6 fp8_e4m3, 6 mxfp4, 5 mxfp8, 6 mxk8v4), all in the qwen
report.

## Root cause

`parse_banks_footer`'s docstring promised "the report's last
Banks: line", but the implementation regex-scanned the WHOLE report
text for backticked `results/` paths in order of appearance. The
r305 override section cites `results/2026-12-01-p649-r299-fp8cont/`
mid-report — BEFORE the footer — so that citation became
banks[0]:

- the completion ladder derives from banks[:1] per cell → the r299
  bank holds no kvm4/kvm8/kvmk faces → every ladder value
  re-derived as "-" against the correct r287-completion values
  (60 FAILs);
- the main table's qf3 rows re-derived from the r299 bank's
  default-lane face ("artifacts say '3.00'" — the r290-baseline
  TTFT@8192 re-run inside the r299 leg) instead of the r287
  completion bank's gold face ('4.33') (23 FAILs);
- the footer-bank count printed (6) — the two mid-report citations
  counted as footer banks.

A truth-instrument defect (code below its own documented contract)
triggered by a lawful docs edit — and the docs edit itself was
regen-clobber-risk bytes (the generated-report drift law: hand
edits to generator-owned files are lost at the next regen).

## The fixes

1. **r293 footer-scope fix** — `parse_banks_footer` now reads the
   report's last `Banks:` line (the derivation-bank contract: a
   report's derivation banks are its footer's, in footer order);
   the whole-text scan survives only for the nine footerless
   per-config reports. Mid-report evidence citations name evidence,
   not derivation sources.
2. **The new fp8-cont section check** — the cert32 override section
   gets its own dedicated re-derivation (SKIP when absent — the
   gemma companion and the pre-cert32 era carry none): the 4-rung
   TTFT table from the section's own cited banks (default column =
   the banked r290 qf3 n1 baselines, override column = the r299
   launch5 leg-of-record faces, delta = the raw-value ratio
   pre-rounding — displayed-rounded values would give −2.7 % at
   8192, the banked −2.9 % proves the pre-rounding form), the fpc
   re-read sentence from the r301 battery's fpc face (75.36 s),
   and the b-refit ratio's internal consistency (0.55 re-derived
   from the displayed b pair).
3. **The generator port (the drift-law fix)** —
   `tools/ar/p139/p139_report.py` gains `P139_CERT32=1` (with
   `P139_R287=1`): `kv_report()` emits the Engine-row provenance
   clause + the override section verbatim (the r305 bytes), so the
   next regen owns the bytes instead of clobbering them.

## Verification

| Check | Result |
|---|---|
| r293 on the shipped docs/reports tree | `R293_TRUTHCHECK_OK` — 11 reports (83 → 0 FAILs) |
| r293 on the R287-only regen (no override section) | `R293_TRUTHCHECK_OK` — both kv reports SKIP the section |
| Oracle A: `P139_R287=1 P139_CERT32=1` regen vs the shipped tree | byte-identical, 174/174 files |
| Oracle B: `P139_R287=1` regen vs the pre-port stage-A output | byte-identical |
| Oracle C: flag-off old-generator vs the ported generator | byte-identical (law-10 behavior preservation) |
| ruff (0.17.5, repo pyproject face) on both tools | All checks passed |

The stage-A isolation (the shipped generator, 8-bank argv,
`P139_R287=1`): 173/174 files byte-identical to shipped; the qwen
kv report's only diffs = the two r305 edits — proving the 83 FAILs
were caused by the hand-edit's citation placement, not by any bank
drift. Evidence: `r293_prefail.txt` / `r293_stagea.txt` /
`r293_postfix.txt` / `oracle_proofs.txt` + `SHA256SUMS` in this
bank. No docs/reports bytes changed in this increment — the
shipped tree was already correct; the instrument and the generator
now agree with it.
