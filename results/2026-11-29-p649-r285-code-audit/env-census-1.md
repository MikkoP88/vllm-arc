# r285 code-surface audit -- census artifact 1 (2026-11-29)

Extraction: grep -rho '"ARC_[A-Z0-9_]*"' over vllm_gaudi/xpu/ + vllm_gaudi/envs.py environ read-sites vs grep -rho '`ARC_...`' docs/envs.md.

## documented in envs.md, NO engine-code read-site (serve-script-level candidates)
ARC_
ARC_FP8
ARC_KVDTYPE
ARC_MAXLEN
ARC_MODEL
ARC_QUANT
ARC_QUANTCFG
ARC_RPARSER
ARC_RPC_TIMEOUT
ARC_SERVED
ARC_SPEC_METHOD
ARC_TEMPLATE
ARC_TPARSER
ARC_XG_COMPACT

## engine-code read-sites NOT documented in envs.md
ARC_DENSE_FA_ESIMD_SO
ARC_LMC_MX_INTEROP
ARC_MXKV_AB
ARC_MXKV_AB_MINSL
ARC_MXKV_AB_N
ARC_MXKV_DUMP_FILTER
ARC_MXKV_DUMP_ORD
ARC_MXKV_V5_BN
ARC_MXKV_V5_DOT
ARC_MXKV_V5_SPLITS
ARC_MXKV_V5_WARPS

## Classification (r285, same day)

**Documented, no engine read-site (14)** — ALL are serve-script interface
knobs with live read-sites in `tools/serve_arc_b70.sh` (verified by
bare-name grep; the `${VAR:-...}` expand-form evades the naive `\$VAR`
pattern): ARC_FP8, ARC_KVDTYPE (:165), ARC_MAXLEN, ARC_MODEL, ARC_QUANT,
ARC_QUANTCFG (:376-377), ARC_RPARSER, ARC_SERVED, ARC_SPEC_METHOD,
ARC_TEMPLATE (9 sites), ARC_TPARSER, ARC_RPC_TIMEOUT (:474 — with the
ARC_RPC legacy alias), VLLM_ARC_XG_COMPACT (:352). No dead documented
knobs. (ARC_AR_TRACE: 0 sites in the serve script — it is an engine-side
trace instrument read in vllm_gaudi/xpu; correctly engine-documented.)

**Engine read-sites, not in envs.md (11)** — disposition:
- ARC_MXKV_DUMP_FILTER/_ORD, ARC_MXKV_V5_{SPLITS,WARPS,BN,DOT} —
  ALREADY documented in the instrument-class paragraph (the census
  extraction pattern missed the brace-set notation); no gap.
- ARC_LMC_MX_INTEROP — CENSUS FALSE POSITIVE: not an env read; a
  module attribute of the lmcint adapter
  (vllm_v1_adapter.py:87 `ARC_LMC_MX_INTEROP = "packed-row/r249"`)
  read by patches/lmc_mx_boot_gate.py:75 via getattr — the P-H4
  posture marker, correctly described in PATCHES-arc.md.
- ARC_MXKV_AB/_AB_N/_AB_MINSL — GENUINE GAP, FIXED in this audit: the
  r224a in-vivo A/B capture instrument (patches/mx_kv/engine.py:172-191,
  default off, budget-bounded) was absent from envs.md's instrument
  class; row added in the same change.
- ARC_DENSE_FA_ESIMD_SO — GENUINE GAP, FIXED in this audit: the
  research-kit ESIMD dense-FA .so loader path
  (esimd_fa/__init__.py:30, default /root/fa_dense_ops.so, inert
  without the serve patch's env gate); row added in the same change.

Net: the env map is complete after two instrument-class rows; no dead
documented knob exists; one census false positive explained.
