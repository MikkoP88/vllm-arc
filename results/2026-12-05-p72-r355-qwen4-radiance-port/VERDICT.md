# r355 — P7.2: the radiance qwen4_exp shared-machinery port (VERDICT)

**VERDICT: GREEN.** The P7.2 phase is complete: the radiance donor's
`vllm_gaudi/models/qwen4_exp/` shared-machinery tree (the
shared-components lane already lawful under law 1's radiance clause,
extended by the 1a owner amendment to the qwen4_exp family) is ported
into the fork's designed home `vllm_gaudi/xpu/qwen4/` as files with
provenance headers — the fork-model law held exactly: the donor tree
was read-only throughout, every component entered as a file with its
donor repo-relative path + source sha256 recorded, no donor remote, no
merge, no cherry-pick.

## The port

**18 donor files → 18 ported files + 1 new package init = 19 files.**
The flattened layout: the donor's `qwen4_exp/xpu/*` leaves become
`xpu/qwen4/*`, and `qwen4_exp/offload/*` becomes `xpu/qwen4/offload/*`
(the P7.0 plan named `vllm_gaudi/xpu/qwen4/` as the fork's designed
home — our `vllm_gaudi/xpu/__init__.py` docstring: "the generalized
successor of the radiance fork's model-scoped `models/qwen4_exp/xpu/`
homes").

**11,004 donor LF lines → 11,076 ported lines** (+72 = 18 x 4
provenance-header lines exactly — every other donor byte is carried
verbatim). Per-file record in `port_manifest.txt`: raw sha256, the
LF-normalized sha256 (the byte-diff base), the ported sha256, CRLF
status, line counts, and the named rewrites. The full per-file unified
diff (against the pre-rewrite LF base, so the rewrites are visible) in
`port_diff.txt`.

**The mechanical transform, every step asserted**: read source bytes →
raw sha256 → LF-normalize (2 of 18 donor files carry CRLF —
`expert_offload.py`, `ops/qsa.py` — disclosed per-file, never a blanket
claim) → the named rewrites (each `count == 1` asserted) → the 4-line
provenance header (donor repo-relative path + this bank; never a
local/Windows path — the leak law) → written `newline="\n"`.

**5 rewrites across 5 files, each named in the manifest**:
- 4 self-path rewrites — `vllm_gaudi.models.qwen4_exp.*` →
  `vllm_gaudi.xpu.qwen4.*` (`draft_quant.py`, `ple_layer.py`, `qsa.py`,
  `telemetry.py`) — the flattened port path;
- 1 doc-pointer rewrite — `docs/RADIANCE_PORT.md` → this port bank
  (`offload/__init__.py`, reflowed 1 → 2 lines for the 120-col face;
  the one E501 that was mine, not the donor's, fixed at write time).

The two donor package inits are ABSORBED (recorded with raw sha256s,
docstrings adapted) into the new 16-line `vllm_gaudi/xpu/qwen4/__init__.py`.

**The inert arms, disclosed verbatim in the manifest** (decided by
measurement at P7.7/P7.8, never assumed):
- `expert_offload.py` `st.cfg.w12` → `vllm_gaudi.xpu.w12_lru` — the
  tcclaviger-derived component, EXCLUDED by law 1/1a: arming raises
  ImportError by design;
- `draft_quant.py` `IEXP_W13` → `vllm_gaudi.mxfp4_w4a16` — radiance's
  path; ours lives at `vllm_gaudi/xpu/patches/mxfp4_w4a16.py`.

Both are lazy in-function imports behind opt-in config flags — the
census proves it (below).

## The import census (the same-core vehicle fact, measured)

`census_local.txt` (static proofs in our tree) + `census_rig.txt` (the
live proof on the W14 install = the pinned core ced6857, the same core
our certified images install — r354 proved the vehicle fact
`VLLM_STABLE_COMMIT` byte-identical in both trees):

- **STRICT surface**: 51 `vllm.*` modules / 116 imported symbols —
  every fresh (unguarded) import. Proven on the rig:
  `P72_CORE_SURFACE_VERIFIED modules=51 symbols=116` — every module
  imports, every symbol exists. Any miss would have been a FAIL.
- **Try-wrapped `vllm.*` arms**: 9 modules — all 9 import clean on the
  rig too (informational; the donor guards them by design).
- **Guarded `vllm_gaudi.*` arms**: 2 (`vllm_gaudi.v1.spec_decode.hpu_eagle`,
  `vllm_gaudi.v1.worker.hpu_model_runner` — upstream plugin modules) —
  proven LAZY in our tree (in-function imports; a module-level import
  would drag HPU deps into the XPU path at import time) + present as
  files in our tree; on the rig they ImportError on
  `habana_frameworks` exactly as the donor's guards expect (the arms
  are host-specific by design, never import-time).
- **Intra-port paths**: 4 modules — statically resolved in the port
  tree (module files exist; every imported symbol a top-level binding
  or a submodule — `ops` reaches `qsa` as a submodule).
- **Inert arms**: 2 — proven LAZY (in-function) + ABSENT in OUR tree
  (import raises ImportError when the arm fires, by design). Never
  asserted absent on the rig: radiance's install carries its own
  `vllm_gaudi.mxfp4_w4a16` path — the honest boundary documented in
  the rig script's own docstring.
- **Zero module-level `vllm_gaudi` imports anywhere in the port** —
  the port is import-clean for the XPU host by construction, proven by
  the ast containment walk.

## Locally verified at landing

- `py_compile` clean on all 19 files;
- ruff clean under the new pyproject exclusion
  (`vllm_gaudi/xpu/qwen4/**` — donor bytes verbatim, the lmcint class;
  a future fork-owned EDIT of a ported file re-faces that file under
  ruff: drop it here, fix the donor idioms inside — the exclusion
  covers verbatim-donor bytes only);
- the 24 remaining donor-path strings in the ported files are
  provenance comments only (grep-checked: no live donor-path import
  survived — the 4 rewritten self-paths + the doc pointer).

## Honest harness-defect records (all caught before bank bytes froze)

1. **The v1 regex extractor undercounted** — the line-anchored regex
   was blind to in-function lazy imports and mangled multi-line
   parenthesized imports (37 modules / 52 symbols, missing known
   imports like `fused_moe.utils`; it even mis-derived
   `gpu.model_states` as `gpu.states`). Caught by comparing the census
   against the known import heads; the rewrite is ast-based (every
   Import/ImportFrom node, module level AND in-function, multi-line
   natively).
2. **The v2 rewrite reproduced the very defect class it was fixing** —
   the emitted-script template carried literal `{}` placeholders inside
   a body handed to `.format()` → IndexError. Fixed by sentinel
   replacement (no `.format` on the template at all).
3. **The inert-arm boundary was wrong in v2's design** — rig-asserting
   the inert arms ABSENT would false-FAIL on radiance's own install
   (its `mxfp4_w4a16` legitimately exists there). The inert proofs
   moved to the local static layer where the claim actually lives
   (OUR tree), and the rig script documents the boundary.
4. **A cosmetic census wording defect** — the `ops` module's `qsa`
   symbol resolved as a SUBMODULE but the summary line still said "all
   top-level bindings"; fixed to "top-level bindings or submodules"
   before the bank froze.

## Disposition

The P7.3 port surface named at r354 is now fully in the tree: the
shared-machinery layer is ported with byte-exact provenance, and the
wiring deltas (the registry alias, the config adapter, the lazy
3-name registration extended to the qwen4_moe names) remain. **Next
rung: P7.3 — the qwen4_moe wiring** (registry alias + config adapter
+ lazy registration), then P7.4 build + first serve under the W14
restore discipline.

Evidence in this bank: `port_manifest.txt` (per-file sha256 chain +
rewrites + inert-arms disclosure), `port_diff.txt` (full unified
diffs, pre-rewrite base), `census_local.txt` (the static proofs),
`census_rig.txt` (the live same-core proof,
`P72_CORE_SURFACE_VERIFIED modules=51 symbols=116`), this VERDICT.
