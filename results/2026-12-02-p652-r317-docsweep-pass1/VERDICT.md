# VERDICT — r317: pass 1 of the three-pass total-document re-sweep (P6.52)

**Date:** 2026-12-02
**Phase:** P6.52 (the owner's standing docs-superiority MAJOR DIRECTIVE + the
2026-12-02 addendum: "EVERY DOCUMENTS AND DOCUMENTS CONTENTS HAS TO BE
RESWEEPED AT LEAST THREE TIMES SO ALL ARE SUPERIOR")
**Scope:** the full fork-doc corpus (the 29 validate_docs faces) — pass 1 =
the MECHANICAL TRUTH pass: two-sided censuses (registry ↔ doc tables, tree ↔
doc inventories), evidence-pointer existence, path resolvability, era-phrase
sweep, count-claim verification, and artifact byte-parity. Changed: README
(counts re-tell only), CHANGELOG.md, docs/CONFIGURATION-arc.md,
docs/PATCHES-arc.md, docs/envs.md, docs/TESTING-arc.md (counts re-tell only),
docs/history/STATUS_HISTORY.md (ledger extension),
docs/history/TESTING_HISTORY.md (cite repair). No engine bytes.

## The three-pass structure (the directive's vehicle)

- **Pass 1 (this increment)** — mechanical truth: every doc swept by the
  census/pointer/count/parity instruments; defects fixed; this bank.
- **Pass 2 (next increment)** — content-truth re-read: every doc read in
  full a second time; every pass-1 fix re-verified against its artifact;
  every numeric claim spot-checked vs the banks (r293 re-run for
  docs/reports); cross-doc consistency matrix.
- **Pass 3 (the increment after)** — form + best-practice + the final
  ledger: presentation-form review per GitHub best practice, the standing
  gates re-run, and the per-doc three-pass completion ledger.
- Per-doc pass coverage is recorded in `pass1_ledger.txt`; passes 2 and 3
  append their columns as they land.

## The twelve pass-1 defects (all found mechanically, all fixed)

1. **PATCHES-arc.md census hole** — `vllm_gaudi/xpu/patches/lmc_mx_boot_gate.py`
   (the P-D/P-H4 LMC × MX connector boot gate, an exec-hook at
   `platform.py:136`, certified at cert29) had NO entry in the "complete
   patch inventory, one entry per patch module" — the doc described the
   gate's behavior in the posture notes but never named the module. Entry
   added (purpose / provenance / knob `VLLM_ARC_LMC_MX_GATE` / evidence
   r246+r246b+r253 / cert29).
2. **PATCHES-arc.md era-stale heading** — "The MX KV lane … (cert24 →
   cert28)" while the section's own content runs through cert31 and the
   image-in-currency line says cert32. Fixed to cert31 (the section's
   certified end state; cert32's fp8 lane is NOT an MX lane).
3. **PATCHES-arc.md structure defect** — the cert32-defining
   `fp8_cont.py` entry (the release's headline feature) was nested as the
   last subsection INSIDE the MX KV lane section (which cert24→cert31
   describes), violating the doc's own layer taxonomy (fp8_cont is a
   Layer-1-class backend override, not an MX-lane member). Promoted to its
   own top-level section immediately before Layer 2, byte-preserved.
4. **envs.md knob-census hole** — `VLLM_ARC_LMC_MX_GATE` (registry
   `envs.py:38`, read site `patches/lmc_mx_boot_gate.py:128`, default-ON)
   had NO row in the "complete control surface" — the one fork-lane
   registry knob missing from the doc. Row added to the default-ON table
   beside its cited precedent `VLLM_ARC_LMC_HMA`.
5. **envs.md false count** — the naming map claimed "**18 live vars**"
   for the `VLLM_ARC_*` namespace; mechanically, 18 are annotated but one
   (`VLLM_ARC_LMC_TORCH_KV`) is the DEAD knob the same doc's own dead-note
   excludes → **17 live**. The forced partition (10+3+2+3=18) had counted
   the dead knob among "the three lane-gate knobs". Fixed to 17 with the
   two real lane-gate knobs named (`VLLM_ARC_LMC_MX_GATE`,
   `VLLM_ARC_GRAPH_EXEC_DB`).
6. **envs.md stale-era count** — the naming map claimed "24 host-side
   script vars (the base 11 plus the lane knobs …)", the r45g-era census
   that predates the MX lane; the strict-regex expansion-read census of
   `tools/serve_arc_b70.sh` counted 52 distinct `ARC_*` reads, of which
   `ARC_FAMILY` is script-derived → **51 operator-readable** (17
   defaulted-overridable args + 34 set-gated pass-throughs) — the first fix;
   finding 12's loose-regex re-census then caught the 53rd read the strict
   form missed (`ARC_RPC`, the legacy-alias fallback) and the claim in
   `docs/envs.md` is **52 operator-readable** (17 + 34 + 1). The counting
   rule is stated in the claim (re-verifiable) with the growth named (the
   `ARC_MXKV_*` dev/probe family, the fp8-cont pair, the P-D dump-gate set).
7. **CONFIGURATION-arc.md knob-census hole** — the recommended-settings
   table documents the boot gate's behavior (:952-954
   `ARC_LMC_MX_REFUSED`) but had no `VLLM_ARC_LMC_MX_GATE` row. Row added
   beside the `VLLM_ARC_LMC_HMA` precedent.
8. **PATCHES-arc.md dangling evidence cites ×2** — `tq_spec_fix.py` and
   `tq_mq_aos.py` entries cited `results/2026-11-04-p619-tq-fix/`, which
   does not exist (the real bank: `results/2026-11-04-p619-tqverify/`, the
   cert8 bank of record). Both fixed; corpus-wide cite census re-run: 0
   missing across all 29 docs.
9. **TESTING_HISTORY.md never-resolving composite cite** — the P4 evidence
   cell `results/2026-10-30-p4-r42/r43/r44/` is a shorthand form that
   resolves to nothing; the three real banks exist
   (`…-p4-r42-certified-image/`, `…-p4-r43-k5-adoption/`,
   `…-p4-r44-matrix-certified/`). Repaired with the three real paths —
   **classification: birth-defect pointer repair in an append-only archive**
   (the cite never resolved at any era; zero era content touched — the
   config-parity law bans shorthand cite forms; this is NOT an era edit).
10. **Bare `patches/<m>.py` path forms with no established convention** —
   `docs/CONFIGURATION-arc.md:699` (`patches/tq_mq_aos.py`) and
   `CHANGELOG.md:100` (`patches/fp8_cont.py`) + `:2062`
   (`patches/step_trace.py`) resolve from repo root into the root
   `patches/` overlay tree where no such files live (the collision hazard
   `envs.md:65-67` documents). All three now carry the full
   `vllm_gaudi/xpu/patches/…` paths. **Kept byte-stable (the r316
   classification):** `docs/envs.md` and `docs/PATCHES-arc.md` retain the
   bare forms — the only two docs where the locator convention is
   established in-text (`envs.md:65` defines the mapping; PATCHES-arc:26
   names the full dir). CHANGELOG's two forms were reclassified as
   birth defects (no convention established there; both entries are
   fork-era, not upstream).
11. **envs.md table-header contradiction** — the opt-in table header
   ("Default-OFF / opt-in (inactive unless set)") held two default-ON
   members (`VLLM_ARC_LMC_ASYNC_STORE` =1, `VLLM_ARC_LMC_EVSYNC` =1 — the
   p620 store pair). Header re-titled truthfully ("Opt-in, mode, and
   profile knobs — the certified serve line exports none of these…"),
   which covers all members; row content untouched (already carried the
   true defaults).
12. **The pass caught its own fix** (found during the bank-evidence
   regeneration — the strongest validation of the multi-pass directive):
   finding 6's first count said "51 operator-readable", but the
   loose-regex census used for the bank evidence caught a 53rd read the
   strict form missed — `ARC_RPC`, the documented legacy-alias fallback at
   `serve_arc_b70.sh:494`
   (`${ARC_RPC_TIMEOUT:-${ARC_RPC:-300}}`; the short name is the
   r127-r266 runner/gate spelling, r264 banked the no-op). It IS an
   operator-readable read. Corrected to **52 operator-readable** (17 + 34
   + 1), with the alias and its line cited in the claim itself
   (`census_findings.txt` 3/4 records both the correction and the
   post-fix claim checks).

## Verified current, no change (pass-1 clean findings)

- **Layer-1 census**: the 11 `_XPU_PATCH_MODULES` entries match
  `vllm_gaudi/xpu/patches/` exactly, same order (`census_findings.txt`).
- **Two-sided registry census**: the 18 annotated `VLLM_ARC_*` vars are
  exactly the 18 consumed in fork code — no unregistered consumer, no
  dead annotation besides the documented `VLLM_ARC_LMC_TORCH_KV`.
- **`.so` pin claims** in the PATCHES-arc intro byte-true against
  `external_patches/wheels.pins.md5:77-86`; build34 live-pin md5
  `95451e40…` confirmed; build28 appears only as wheel-lineage provenance.
- **Era-phrase sweep** (wrap-aware leads: "until the certNN", "blocks the
  cut", "certNN ships the", …): 0 hits in every living doc.
- **25-var chain arithmetic**: 13 runtime/system + 10 LMCache + 2
  boot-layer = 25 ✓.
- **assets/ byte-parity** (`asset_parity.txt`): both chat templates
  md5-identical local ↔ rig (qwen `eb69f1c4…` = the mounted
  `v127_stage` copy; gemma `5cbeda9b…` = both rig copies).
- **`ARC_RPC` legacy alias**: already resolved in-script
  (`serve_arc_b70.sh:494` `${ARC_RPC_TIMEOUT:-${ARC_RPC:-300}}` with the
  r264 no-op banked) — not a defect.
- **The three non-ledger history archives** (PERFORMANCE_HISTORY,
  CONFIGURATION_HISTORY, MIGRATION_HISTORY): cite + path censuses clean.
- **validate_docs**: 0 errors / 0 advisories across the 29 fork docs at
  bank time.

## Verdict

**PASS 1 COMPLETE — 11 defects found and fixed, corpus clean on every
pass-1 instrument.** Passes 2 (content-truth re-read + r293 + cross-doc
consistency) and 3 (form/best-practice + gates + the final three-pass
ledger) land as the next increments of the standing directive.
