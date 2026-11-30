# R295 — Phase F: the final deep truth-sweep of docs/reports/

| Field | Value |
|---|---|
| Date | 2026-11-30 |
| Leg | P6.49 phase F (the owner's 2026-11-29 arc, item F — runs LAST, after all phases) |
| Scope | ALL of docs/reports/: 11 markdown reports + 201 charts (200 after the F6 orphan removal) |
| Instruments | `tools/ar/r293_truthcheck.py` (128 checks, footer-driven, zero generator code shared) + the manual sweep of the r293m SKIP-noted surfaces: charts (ink-box model per the audit law), METHODOLOGY/README prose, the exec block's wrapper-source text |
| Surface swept | shipped tree at `6336f4cd` (the r294 regen close) |
| Rig time | zero (the sweep is artifact-side; r290 holds the rig) |
| Outcome | **6 findings confirmed and FIXED** (F1–F6); the instrument re-run 128/128 GREEN on the fixed tree; SCRATCH_EQ; zero chart byte-drift except the one proven orphan |

## VERDICT: FINDINGS_FIXED_AND_LANDED

The instrument half of the sweep was already closed at r293/r294 (128 checks, every
traced value re-derives from the banked artifacts, zero edits needed on the r294
regen tree). This leg swept the remaining manual surfaces and found six defects —
all real, all fixed in the generator (so the fix lands in every regen, not just
this tree), all re-verified by the instrument + the law-10 oracle after landing.

## The findings

### F1 — stale r240b-era 64K prose contradicting its own tables and charts (all 9 config reports)

- **The claim**: three prose paragraphs still asserted 64K conc-rung absence:
  the queue-decomposition interpretation ("(64K: only the solo face measured it
  on qwen; unmeasured entirely on the gemma boots... no stagger exists there"),
  the prefill-speed interpretation ("...the sweep skipped 64K"), and the
  scaling-efficiency interpretation (the same "only the solo face measured it on
  qwen; unmeasured entirely on the gemma boots" parenthetical).
- **The evidence**: every report carrying that prose ALSO carries the r290/r288
  64K loaded measurements directly beneath it — the queue table renders
  "+19.7 s @ n2 / +56.1 s @ n4" at 64K (qwen fp8 lanes), the queue chart labels
  the 64K series 19.7/38.3/56.1, and the gemma reports carry their own measured
  64K conc sections (r288). The prose was r240b-era static text; the tables and
  charts were regenerated — the prose drifted stale while its own evidence
  moved on. (Verified on the pre-fix tree at `b6b5ceaa`: the 64K loaded values
  were already present below the stale prose — the contradiction predates the
  r294 regen.)
- **The fix**: generator — drop the false parentheticals from all three
  interpretation templates. The empty-slot presentation law itself stands
  (unmeasured rungs still render honest dashes/slots); the examples were simply
  false for every lane in the current tree.

### F2 — README "Reading the numbers" attribution drift

- **The claim**: "Concurrency: r240b barrier-starts..." and "Solo faces (r240)...
  r240b adds a t1.0 solo face".
- **The evidence**: the conc grids are the conc-completion battery — qwen half
  r290 (13/13 cells, PR #253), gemma half r288 (PR #237); the solo gold-cold +
  warm-twin ladder is r287 (PR #231); the t1.0 solo faces are the batteries'
  (verified: all 13 r290 cells carry a t1.0 face at every rung; qf0 1K t1.0
  33.4 tok/s traces exactly to `p139_conc_qf0_c1024_n1_t1.0.json` in the r290
  bank).
- **The fix**: generator — the two bullets now cite the true owners
  (r290 qwen / r288 gemma, cert31; r287 completion bank).

### F3 — METHODOLOGY vestigial example "(64K on the qwen sweep)"

- **The claim**: the presentation-conventions paragraph used "64K on the qwen
  sweep" as its example of a conc-skipped rung completed from solo faces.
- **The evidence**: no lane in the current tree skips a conc rung — the
  qwen sweep measured 64K at n1/n2/n3/n4 (r290) and the gemma boots measured
  their 64K grids (r288). The example named a fact that no longer exists.
- **The fix**: generator — drop the example. The completion-from-solo rule
  remains as a presentation law (it governs genuinely skipped slots wherever
  they arise, e.g. KV_CAP-clamped n8).

### F4 — METHODOLOGY LMCache posture imprecision

- **The claim**: "production traffic with prefix caching (LMCache — enabled in
  the certified posture)".
- **The evidence**: the MX KV lanes certify LMC-free — `ARC_LMC=0`, every r290
  kvm posture.txt banks `lmc_lines=0` (the mxkv-lmc-posture-confound law; the
  r241 re-measurement). "Enabled in the certified posture" was true only of
  the weights lanes.
- **The fix**: generator — "enabled in the certified posture on the weights
  lanes; the MX KV lanes certify LMC-free".

### F5 — the 12 Validated-invocation blocks' wrapper-source text drifted from the actual `tools/serve_arc_b70.sh`

- **The claim**: the blocks cited `[serve_arc_b70.sh:199-210]` (boot layer) and
  `[serve_arc_b70.sh:327-375]` (engine layer), showed a `--label arc_skin=`
  -less boot line, `./neo_cache`-style cache mounts, and — on the qwen cells —
  no chat-template mount or `--chat-template` flag.
- **The evidence**: read against the live script at `6336f4cd`: the true boot
  layer is lines **310–328** and the true engine layer **472–547** (the source
  gained the spec-depth guard, the skin-law template resolution, and the MXKV
  wheel blocks since the cites were written); the boot layer carries an
  unconditional `--label arc_skin=$ARC_TEMPLATE` and `/root/build/` cache
  mounts (`neo_cache`, `triton_cache`, `inductor_cache`); and **every banked
  qwen boot carried the chat template** — grep-verified 1 hit in all 13 r290
  serve logs and all 9 r287 qwen serve logs (`--chat-template
  /root/chat_template_qwen38_high.jinja`, the reasoning-parser-compat template
  resolved from `__qwen_default__`). The doc's qwen engine layer omitted a flag
  every real boot used — a config-parity defect on the copyable-invocation
  surface.
- **The fix**: generator — the cites corrected to [310-328]/[472-547]; the
  `--label arc_skin=` line rendered (gemma cells show the PR #191 in-tree
  asset path, qwen cells the `__qwen_default__` resolution); the template
  mounts rendered per-skin (both models) and the engine layer gained the qwen
  `--chat-template /root/chat_template_qwen38_high.jinja` flag beside its
  reasoning-parser flags (gemma keeps its own template flag); cache mounts
  render the true `/root/build/` paths. The r293m invocation-parity checks
  (env set-compare, exec-flags) re-verify all 12 blocks GREEN on the new
  content.

### F6 — `docs/reports/charts/gw_agg8_ctx.svg`: a stale orphan

- **The claim**: the chart shipped as if it were current data.
- **The evidence**: it is r241-era output (landed with the r241 chart pass):
  no markdown file references it (`grep -r gw_agg8_ctx` → 0 hits in md), and
  the current generator cannot produce it — the agg-ctx chart needs green n8
  faces for both gf8 and gm4x, and gf8's 8K grid honestly ends at n6 (KV_CAP
  capacity wall, banked). Its bytes froze the superseded r241 shapes.
- **The fix**: `git rm` (removed from the tree; the law-10 oracle proves the
  regen output set equals the landed tree exactly — SCRATCH_EQ — so no live
  chart was lost). Chart count 201 → 200.

## Surfaces swept CLEAN (no findings)

- **The instrument surface (128 checks)**: footer banks, success rows,
  per-user speed tables, TTFT headlines, context sweeps, conc sweeps,
  temperature tables, KV pool rows, capacity sections, executive summaries +
  guidance tables, technical-analysis prose tables (queue decomposition +
  prefill speed, derived arithmetic re-derived), ITL spans, invocation-parity
  (env token sets vs banked `leg_env.txt`, image fields, exec flags vs
  `posture.txt`, template-path mapping), KV-dtype footers + main tables +
  completion ladders, the TQ preset table. GREEN on the shipped tree, the
  r293 regen dry-run tree, the mock-r290 tree, and the fixed tree.
- **Charts (200 after F6)**: ink-box audit — zero same-class text collisions
  across every SVG (per-class box model: width = len x 0.6 x size,
  anchor-aware); every context axis carries its canonical rung ladder up to
  its highest measured rung; honest axis stops verified (e.g. `tq_agg8`
  stops at 64K where the n8 faces end); the four charts new with the r294
  regen (`mxg_agg_{1k,8k,32k}.svg`, `kvdtg_agg8.svg`) trace exactly to r288
  face JSONs (mxg_agg_1k c8 bars 128/124/120 = 127.98/123.69/119.57).
- **README index + METHODOLOGY banks/engine/date rows**: era-correct at
  `6336f4cd` (both conc-completion banks named with their PRs; superseded
  banks kept as the historical record).
- **README gemma fp8/mxfp8 "-" cells at c8/8K**: correct — the gemma fp8/mxfp8
  conc grids end at n6 (KV_CAP), the honest empty cell, not a gap.
- **The gemma annex era notes**: correctly flipped to r288 ownership by the
  r294 regen.

## The fix + oracle record (law 10)

- Generator: `tools/ar/p139/p139_report.py`, 8 edits (F1 x3 templates, F2, F3,
  F4, F5 x2 — boot layer + engine layer, all citation+content). py_compile
  clean; ruff 0.11.7 (pinned face) clean.
- Oracle: scratch regen to `.r295_scratch/` — `diff -r` vs the pre-fix tree
  showed EXACTLY the 11 intended md files (103 insertions / 79 deletions) plus
  the orphan (`Only in docs/reports: charts/gw_agg8_ctx.svg`) and nothing else
  — zero unintended byte drift in any chart or untouched report.
- Landing: in-place regen + `git rm` of the orphan; then `diff -rq
  .r295_scratch docs/reports` = **zero lines (SCRATCH_EQ)** — the landed tree
  is byte-identical to the oracle-approved scratch regen.
- Post-landing verification: `r293_truthcheck` **128/128 GREEN** on the fixed
  tree — the invocation-parity pass holds with the NEW block content.
- Full oracle record: `oracle_record.txt`; ink-box census: `inkbox_audit.txt`
  (200 charts, bad=0).

## NEXT

Phase F is CLOSED. The owner arc is complete: (A) r286 closed, (B) the
reports-completion law closed (r287 + r288 + r290 + the ONE regen + CHANGELOG),
(C) phase 4 closed (r291), (D) phase 5 closed (r292), (E) cert32 NOT triggered
(cert31 stays platform of record), (F) this sweep. Standing improvement loop
continues per the always-loop directive.
