# r417 VERDICT — the same-rig fork-vs-upstream-vLLM comparison (dense lane), the strategic analysis, and the ruling it drove

**Date:** 2026-12-11 (all four measured cells same-day, same rig, dual Arc
Pro B70 TP2) — **R417_DONE**

**Scope:** the fork-vs-upstream valuation directive — a comprehensive,
multi-perspective comparison of the current fork stack against upstream
`vllm-project/vllm` at its then-current release (v0.35.0), on the dense
target model qwen3.8-27b-fp8, feeding the long-term base decision. NO engine
byte changes, NO image cut, NO cert action; the W14 incumbent untouched
throughout (health-200 before and after every arc leg, the EXIT-trap restore
run on each).

## The measured result (token-true, `bench_run7n`, completion tokens from
`usage`, mean of 2; maxlen 262144, GMU 0.8, MNBT 8192, maxseqs 64,
fp8_e4m3 KV)

| Cell | Stack | Speculation | Solo decode tok/s | Aggregate 4x256 tok/s |
|---|---|---|---|---|
| U0 | upstream v0.35.0, bf16 | none | 20.44 | 78.15 |
| UF | upstream v0.35.0, float16 | none | 20.62 (1.01x) | 78.75 (1.01x) |
| F0 | fork cert32, float16 | off | **34.36 (1.68x)** | **125.30 (1.60x)** |
| F3 | fork cert32, float16 | MTP k3 | **84.56 (4.14x)** | **280.23 (3.59x)** |

- The UF row EXCLUDES the dtype as a confound (the gap is the engine, not
  bf16-vs-float16).
- Decode step 29.5 ms (fork) vs 48.9 ms (upstream). Prefill 8K 1,939.7 vs
  1,410.3 tok/s (1.37x); 32K 1,867.0 vs 1,325.3 (1.41x).
- Wall-derived e2e + TTFT grids: `compare_U0_F3_F0_UF.md` (the pybench
  chunk-rate law: pybench rates under speculation are per-STEP; only wall
  clock and run7n usage tokens are token-true — the first table mixed these
  and was corrected before any claim was made).
- KV pools from the serve logs: upstream no-draft 6.02 GiB / 372,759
  tokens; fork k0 7.73 GiB / 495,794; fork champion 6.8 GiB / 398,363.
  Upstream + MTP draft: 3.2 GiB → **boot refused** at k3 AND k1
  ("4.72 GiB KV cache is needed" for 262,144) — upstream's own MTP cannot
  serve the fork's certified configuration on this hardware.
- Correctness: the raw greedy probe is byte-identical across U0/UF/F3/F0.
- Where upstream wins, honestly: boot ≈195 s vs ≈630 s (336 s of it the
  fork's attention-tune warmup, re-paid every boot); TTFT under concurrent
  long prefill with the fork's MTP on (8K x 4: 1,595 ms upstream vs 2,744
  ms F3 — but F0 at 1,570 ms beats both).

## The strategic analysis

`STRATEGIC-ANALYSIS.md` (this bank, 557 lines) — the full multi-perspective
write-up: the fork's structure (a plugin over a stock v0.30.0 core; the six
binding mechanisms), upstream's cadence and XPU trajectory (58 narrow-filter
XPU commits since v0.30.0, 25 intel.com-authored; the per-tag toolchain
table), the measured head-to-head, the port map (classes A–E), four options
with pros and cons (A stay / B big-bang / C staged / D parent-tag advance),
the scorecard, the phased plan, and the five rulings owed. Evidence levels
(E)/(S)/(W)/(I) marked throughout; the honest limits and the corrections
sections included (§11, §12).

## The ruling this bank drove (recorded in the untracked plan)

The valuation question is ANSWERED by the ruling of 2026-12-11: continue P7
start-to-end on the current 0.30 base, and insert the **P8 phase set — the
vllm-gaudi v0.33.0 base upgrade** (the parent-tag mechanism; three minors
recovered: five behind → two) BEFORE the next certified image; P7.8b/P7.9/
P7.10 then run on the upgraded base. The P8 phase set is written at the end
of `VLLM-ARC-MASTER-PLAN.md` (P8.0 delta census → P8.1 plugin re-anchor →
P8.2 rebuilt wheels → P8.3 image + dense battery → P8.4 qwen4 lane → P8.5
gemma + LMCache lanes → P8.6 the all-models battery as the A/B vs the P7.8
baseline). This bank is the P8.3 regression-bar source (the fork's measured
lead must not be surrendered by the upgrade).

## Built-not-run instruments (deferred, not discarded)

- The fork ablation ladder (w8a16off / eager / fa2off / hygoff, +
  `r417_abl_dryrun.py` proving the harness) — built, dry-run-proven, never
  launched: the per-lever attribution of the 1.68x is P8.0/P8.3 work (the
  ranked port list gates the upgrade).
- The second upstream MTP ladder (`r417_upstream_mtp2.sh`, relaxed flags) —
  built, never run.
- `r417_image_survey.py` — the transient image census instrument.
- The r416 FM2/FM3 probe overlay (seat-fixed; `r416_make_overlays.py` +
  the generated detector overlay, census-gated, ruff-clean) — the NEXT
  P7.7b step's instrument (the r394i cell-C re-leg).

## Honest limits

- Upstream main and v0.36.0 not measured (U0/UF are v0.35.0; main carries
  the W8A16-on-Xe2 route, the XPU MTP fix, and the XPU_ATTN backend).
- Qwen4-35B-A3B and gemma-4 not measured on either stack in this leg.
- Per-lever attribution of the fork's 1.68x: unmeasured (the ablation
  ladder unrun).
- Mean of 2 runs per cell; single day; the kernel binary-layout dice law
  (±6%) applies to any future cross-build re-measurement.
- Effort/duration figures in the analysis are inferences (I), not
  estimates from a ported line.

## Hygiene

- W14 radiance-test health-200 (gated on /v1/models identity) before and
  after every arc leg; the EXIT-trap CLEAN restore ran on each; the rig was
  never left on an arc image; the foreign containers (radiance-test,
  vxk-arc3-builder, litellm-proxy) untouched; no rig container was killed
  by name (a wedged transient was diagnosed, the ladder retired).
- Addresses: the seven banked serve logs carried both host-address forms
  (21 main-LAN + 14 docker-bridge byte occurrences) — the byte-exact
  binary redaction pass ran at assembly time, zero residue, per
  `results/REDACTION-2026-12-11-p77-r417.md`.
- No engine bytes changed; no image cut; cert32 remains the certified
  release throughout.

## Bank manifest

STRATEGIC-ANALYSIS.md, VERDICT.md, compare_U0_F3_F0_UF.md,
lineage_census.txt, as_run_tools/ (the r417 analysis tool set: compare,
probe, image survey, the ablation generators + dry-run proof, the
built-not-run harnesses, lineage_census.py, the r416 overlay generator +
generated overlay + derivation diff), upstream_base/ (U0 cell), upstream_mtp/
(UF cell + the refused k1/k3 boots), fork_control/ (F3 cell), fork_k0/ (F0
cell), SHA256SUMS.
