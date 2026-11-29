# r285 — the code-surface best-practice alignment audit (P6.49)

**Date:** 2026-11-29 · **Scope:** the owner's second mid-turn directive —
"validate all patches, codes, namings, params, env and etc. are in line
the best practice and upstream" · **Governing constraint:** validated
kernel bytes are NEVER restyled for style (the directive's own clause);
edits land only where evidence-safe.

Audit faces: (1) the env/naming map vs actual read-sites, (2) SPDX
headers, (3) the repo ruff face (pyproject rule set, PINNED version —
pre-commit `rev: v0.11.7`, verified: 0.17.5 and 0.11.7 agree on all
findings), (4) AGENTS.md convention deviations, (5) the tooling-naming
layer law.

## Face 1 — the env map vs read-sites (census artifact:
`env-census-1.md` + classification appended)

- **No dead documented knob exists.** All 14 documented knobs without
  an engine-code read-site are serve-script interface knobs with live
  read-sites in `tools/serve_arc_b70.sh` (the `${VAR:-...}` expand-form
  evades naive `\$VAR` greps — bare-name verified per knob,
  `serve_arc_b70.sh:165/376/474/549` et al.).
- **2 genuine gaps found and FIXED** (the audit's tracked change):
  `ARC_MXKV_AB`/`_AB_N`/`_AB_MINSL` (the r224a in-vivo A/B capture
  instrument, `patches/mx_kv/engine.py:172-191`) and
  `ARC_DENSE_FA_ESIMD_SO` (the research-kit ESIMD loader path,
  `esimd_fa/__init__.py:30`) were absent from `docs/envs.md`'s
  instrument-class paragraph — rows added in the same change.
- **1 census false positive dispositioned:** `ARC_LMC_MX_INTEROP` is a
  module attribute (`vllm_v1_adapter.py:87`), read via `getattr` by
  `lmc_mx_boot_gate.py:75` — the P-H4 posture marker, correctly
  described in PATCHES-arc.md.

## Face 2 — SPDX headers (AGENTS.md: "New Python files should include
`# SPDX-License-Identifier: Apache-2.0` as the first comment line")

- **`vllm_gaudi/xpu/` engine surface: 34/38 carry SPDX** — every recent
  file does; the norm holds for new files.
- **4 legacy files lack it, disposition DEFER-WITH-REASON:**
  `esimd_fa/setup_fa_dense.py` (research kit), `lmcint/
  lmc_kvfmt_detector.py`, `lmcint/lmc_twohs_transfer.py` (byte-identical
  to its banked cert7 parity record — an edit breaks the bank's
  tree-correspondence), `patches/mx_kv/native_decode.py` (md5-pinned in
  the `r263_build_cert29.sh`/`r263_ship.sh` rebuild asserts — an edit
  breaks cert29 tag-rebuild provenance). The retrofit rides the next
  content window where those files change substantively; AGENTS.md's
  law words it for NEW files, and the fork's precedent is provenance
  over cosmetics.
- **`tools/`: 214/231 lack SPDX** — the banked-evidence harnesses. Same
  disposition: the going-forward norm is enforced (new tooling carries
  SPDX; it is part of the law-10 landing checklist from here), no
  mass retrofit of evidence-frozen bytes.

## Face 3 — the repo ruff face (pinned 0.11.7)

- **`vllm_gaudi/xpu/` + `envs.py`: 4 findings, all in validated or
  certified-boot bytes** — `graph_exec_doublebuffer.py` E713
  (cert23-validated engine patch), `ar_trace.py` SIM115/SIM105 and
  `step_trace.py` SIM115 (the trace instruments run on every certified
  boot via the ARC_TRACE_FLIP interlock). Restyle forbidden by the
  directive; recorded. The rest of the xpu tree is clean under the
  full E/F/UP/B/SIM/G rule set — including all r278-touched MX files.
- **`tools/`: 381 findings**, histogram-concentrated in the mid-Nov
  research-harness era (`p138_report.py` 103, `r126_kbench.py` 25,
  `esimd/probe_fa_dense_v2.py` 24, `r127*` ≈ 50, `p135/p136` ≈ 40).
  Honest gap: law 10 (2026-11-11, "new python tooling ships lint-clean
  under the repo ruff face") postdates some of these and was not
  enforced on the p135–p138 window that immediately followed it.
  Disposition: **batched cleanup is lawful only under the oracle-diff
  law for shipped generators** (p138/p139 report regen to a fresh dir +
  `diff -r` proof before landing; memory: ref-harness bug audit),
  evidence-frozen probes stay as banked. Not a restyle sweep.
- **1 potential correctness finding investigated:** F821 `buf` in
  `r128a2_ceilings.py:63` — analyzed FALSE POSITIVE (`buf` is assigned
  at :62 in the same loop body before the lambda at :63 runs; ruff
  scoping quirk on loop-body-bound names in lambdas). The probe's
  outputs are banked; no defect.
- **2 trivia findings:** `# noqa: SLJ001` invalid-rule-code warnings in
  `p175_k2stage.py:92-93` (typo'd noqa code, inert) — recorded.

## Face 4 — AGENTS.md convention deviations (all deliberate, documented)

1. **Env reads at call sites vs centralized `envs.py`:** upstream
   centralizes HPU envs in `vllm_gaudi/envs.py`; the fork's ARC_* envs
   are read at their module sites. Deliberate: fork law keeps in-place
   patch modules self-contained, the registry-exempt instrument class
   is documented in envs.md, and upstream's envs.py itself carries the
   fork's arc-lane markers. No conflict — different namespaces (VLLM_*
   vs ARC_*).
2. **Feature flags in `extension/features.py`:** upstream's registry
   pattern is not used for ARC_* gates — the 25-var env chain is the
   certified interface; a features.py registry would add an
   upstream-file edit (fork law: upstream tracked files never edited).
3. **`Signed-off-by` DCO:** upstream enforces it via pre-commit; the
   fork's commits are marker-free by law 3 (identity preconfigured
   repo-local, no trailers). Deviation owned by the fork's git law.

## Face 5 — naming/structure layer laws (validate_docs/check_currency
enforced)

Kebab-case docs, `results/YYYY-MM-DD-<phase>-<slug>/` banks with
VERDICT + SHA256SUMS, `r<p>_<purpose>.sh`/`p<NN>_<purpose>.py` tool
layers — all standing and machine-gated (`tools/validate_docs.py`,
`tools/check_currency.sh`); the audit found no violations.

## Verdict

The code surface is **IN LINE with upstream best practice where the
fork is not deliberately deviating by law**, with three corrections
landed: the two envs.md instrument-class rows (face 1) and the recorded
going-forward norms (SPDX on new files; lint-clean law-10 gate applied
at landing time from here). All validated-byte findings are dispositioned
defer-with-reason, never silently restyled. The audit bank carries the
census artifact + this ledger; the tracked change is `docs/envs.md`
only.

**Next rung candidates (improvement loop):** (a) the p138/p139
generator lint cleanup under the oracle-diff law (behavior-preserving,
regen + `diff -r` proof); (b) the SPDX retrofit riding the next content
window's substantive edits to the four legacy engine files; (c) a
per-boot env-read census on the RIG side (the serve log's posture echo
vs the banked leg_env) — deferred until the next arc leg window.
