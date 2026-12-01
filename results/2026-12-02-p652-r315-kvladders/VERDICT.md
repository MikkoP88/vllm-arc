# VERDICT — r315: the docs/reports KV-ladder completion (P6.52)

**Date:** 2026-12-02
**Phase:** P6.52 (the reports-completion law, owner mid-turn directive 2026-11-29 + 2026-12-01)
**Scope:** `docs/reports/qwen3.8-27b-fp8-kv-cache-dtype.md`, `docs/reports/gemma-4-31b-kv-cache-dtype.md`, the six `kvdt*`/`kvdtg*` charts, and the generator `tools/ar/p139/p139_report.py` (all changes gated under `P139_R287` — law 10).

## The defect (owner directive: "missing multiple values from tables and graphs"; "validate every performance analyzed test are captured every context length step 1K, 8K, 32K, 64K and 128K")

The banks hold full 5-rung certified ladders — r287-complete (qf3 + kvm4/kvm8/kvmk + gkv_m4/gkv_mk at every rung 1K–128K gold + warm; gkv_m8 1K–64K, the 128K maxlen refusal), r290-conc-qwen (qwen MX + TurboQuant conc grids + qf3, the n-ladder per rung), r288-conc-gemma (gemma MX grids) — but the two kv-dtype comparison reports rendered only a hardcoded 2-rung snapshot:

- `_kv_solo_rows` call sites hardcoded `(8192, 32768)` (qwen + gemma main tables): **14 → 26** and **12 → 21** data rows.
- The TQ preset table loop hardcoded the same pair: **8 → 20** rows (4 presets × 5 rungs).
- The TQ per-preset conc tables: 2 rungs each → the full r290 rung set each.
- The qwen capacity table lacked the @64K/@128K columns the gemma companion carries.
- The `kvdt_ttft`/`kvdt_decode`/`kvdt_agg8` and `kvdtg_*` charts were titled "(solo, 8K/32K)" with a 2-slot series axis.

Every 1K/64K/128K row, every 64K/128K bar, and the qwen table's upper-rung capacity columns were **measured, banked, current-certified data missing from the docs** — the exact class the reports-completion law closes.

## The twelve claim-audit defects (owner MAJOR DIRECTIVE: no false information, no missing information)

Found and fixed in the same increment (`changed_files.txt` + `claim_audit.txt` carry the evidence):

1. **qwen "flat 0.79–0.81× / 1.26–1.81×" MX interpretation — FALSIFIED by the banked r290 ladder.** The solo ratio decays with context (0.81–0.89× at 1K → 0.42–0.66× at 64K; dequant cost grows with the cached prefix) and mxfp8's pool sits at ~parity (0.97×) with fp8 on this boot. The sentence is now **derived from the rendered banks** (drift-proof per the generated-report drift law): "0.42–0.89× … 0.97–1.81×".
2. **gemma `auto` "servable at 16384" — FALSE against the banks.** Both `gkv_auto` cells are banked **BOOT_FAIL** (p637b README + r240b VERDICT: 8.23 GiB needed at 40960, 6.9 GiB at 16384, vs 5.63 GiB available; the engine's own check caps it at 13312 ctx). The table note, Menu row, category cell, capacity source cell (was EMPTY), and config-delta row now render the banked truth.
3. **gemma static r240b-era headline "the native MX-KV menu does not serve gemma on this image"** — contradicted by the R287 block two paragraphs below it in the same shipped file. Headline, Menu, category table, and chart interpretations now carry the cert31 truth (the r278 windowed-Triton reroute, PR #217); the qwen companion-report row likewise.
4. **TQ prose credited "the r240b gate"** while the shipped values trace to r290 (3bit 8K: 3.00/60.6 = r290's 2.997/60.59, not r240b's 3.05/61.03). Header + prose now credit r290 and describe the banked rung/n-ladder sets.
5. **"exactly half the fp8 pool"** (qwen auto prose) — true only for the P6.37-era pair (397,470/2); the current qf3 boot shows 398,363. Now era-honest: the halving is structural, the absolutes are per-boot.
6. The qwen "Faces" field row and MX-overlay intro described the r240b/r241 era — now the r287/r290 cert31 description.

## Per-lane ladder law (METHODOLOGY.md:30) — the rendered rung sets are what the batteries measured

- qwen: qf3 1K/8K/32K/64K/128K; kvm4/kvm8/kvmk 5 rungs each (@c8 from the r290 grids where n8 fits; 128K @c8 dashes = KV_CAP); legacy auto/fp8/fp8_e5m2 keep their 2-rung historical reads; kve5m2 rows are banked boot refusals (dashes).
- gemma: gf8 1K/8K/32K (its completion-bank set; 64K lives in the r240c annex `gf8x64`); auto 2 honest-refusal rows; gkv_m4/gkv_mk 5 rungs; **gkv_m8 4 rungs — the 128K maxlen refusal class renders as absence, noted** (never a gap); gkv_e5m2 refusal probe.
- A `-` rung is a banked refusal or KV_CAP point — never unmeasured coverage.

## Oracles and gates

- **Law-10 behavior preservation:** old generator (HEAD 7454ec0a) vs new, flag-off regen from the identical 8-entry argv — **213/213 files verified equal before trusting the diff** (r308b vacuity law), `diff -r` exit 0, zero output (`law10_oracle.txt`). All 20 generator edits are gated under `P139_R287`; the historical path is byte-preserved.
- **r293 content-truth:** `R293_TRUTHCHECK_OK: 11 reports` — 132 ok / **0 FAIL**, every traced value re-derives from the banked artifacts (`r293_truthcheck.txt`); the generic row parsers scaled automatically (26/21/20-row traces).
- **validate_docs:** 0 errors, 0 advisories across 29 fork docs.
- Charts: the six SVGs regenerate at the 5-slot rung axis with honest gap bars; all five rung labels render.

## Files

`law10_oracle.txt`, `r293_truthcheck.txt`, `changed_files.txt` (census + the twelve-claim audit), `claim_audit.txt` (the derivation + bank greps), `SHA256SUMS`.

## Verdict

**FIXED — CLOSED.** Every banked current-certified rung renders in the tables and graphs; the twelve false/stale claims are corrected (two of them derived, the rest banked-truth forms); flag-off behavior is byte-preserved; the corpus re-derives green under r293 and validate_docs.

Banks: `results/2026-11-29-p649-r287-complete/`, `results/2026-11-30-p649-r290-conc-qwen/`, `results/2026-11-30-p649-r288-conc-gemma/`, `results/2026-11-25-p647-r241-mxkv-lmcfree/`, `results/2026-11-24-p647-r240b-conc/`, `results/2026-11-24-p647-r240c-gemma128k/`, `results/2026-11-24-p647-r240-reports/`, `results/2026-11-11-p637b-conc/` (read-only provenance for the auto16 refusals).
