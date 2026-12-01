# STATUS history — prior certs and the phase ledger

Archived from `docs/STATUS-arc.md` in the P6.38d docs restructure
(2026-11-11). This file is an **append-only archive**: it records
superseded cert identities and closed phases, and never carries
current state — the living doc ([`../STATUS-arc.md`](../STATUS-arc.md))
holds current-cert state only. Per-cert changelog entries:
[`../../CHANGELOG.md`](../../CHANGELOG.md).

## Prior certs — one line each

| Cert | Phase | Content (one line) | Evidence |
|---|---|---|---|
| cert31 | P6.47 | r278 windowed-Triton MX-KV fix: both windowed engine sites reroute to `mx_decode`; both gemma MX-KV decode defects closed; **all three MX lanes certified on both models** (the cert29 page-128 wheel + the cert30 both-pool page-64 fix folded in its ladder, never tagged) | `results/2026-11-29-p647-cert31-battery-r280/` |
| cert28 | P6.47 | seqused-tightened split clamp certified; the MX walk line closed | `results/2026-11-24-p647-cert28-battery/` |
| cert27 | P6.47 | r225 wheel fixes certified: all three MX lanes native, mxk8v4 un-refused | `results/2026-11-23-p647-cert27-battery/` |
| cert26 | P6.47 | Phase-8: the arc7 MX-native decode line certified | `results/2026-11-22-p647-cert26-battery/` |
| cert25zc | P6.47 | Phase-7 MX decode closing rung | `results/2026-11-19-p647-cert25zc-battery/` |
| cert25zb | P6.47 | MX KV-cache dtype lane: K2 packed-fp16 dequant + K3 e2m1 fast-unpack default-on (the interim chain — cert24 store-strides fix, cert25z v5 decoder, cert25za v6 decoder — documented in the cert25zb CHANGELOG entry, never tagged) | `results/2026-11-13-p647-cert25zb-certification/` |
| cert23 | P6.35 | graph-exec double-buffer (E2E-neutral hygiene) | `results/2026-11-10-p635-telemetry/` |
| cert22 | P6.33 | skinny-M kernel family (arc6 wheel), correct but falsified e2e under graph replay — **banked OFF**, serve ≡ cert21 | `results/2026-11-08-p633-skinny-m/` |
| cert21 | P6.31 | online-mxfp8 **W8A16 route** (arc5 wheel): qwen 1.37–1.55× / gemma 1.57–1.85× over stock W8A8; checkpoint-fp8 keeps the perf crown | `results/2026-11-08-p631-mxfp8-w8a16/` |
| cert20 | P6.30 | online-mxfp4 **W4A16 route** (arc4 wheel): superior to online mxfp8 on every axis 1.47–1.75×; W4A4 penalty root-caused (act-quant + oneDNN JIT-gate) | `results/2026-11-08-p630-mxfp4-perf/` |
| cert19 | P6.29 | sliding-window hd256 **FA2 route**: 18–25× class microbench; gemma faces 4.9/17.2/110.9/0.9 s, decode 28.4/195 tok/s | `results/2026-11-07-p629/` |
| cert18 | P6.28 | full-attention hd512 **FA2 route**: 34× class; gemma faces 2.2–16.3× faster, qwen discriminator untouched | `results/2026-11-06-p628-gemma4/phaseC/cert18_l1/` |
| cert17 | P6.28 | gemma-4 validation chain (cert12 launcher table + cert16 warm-gate v4 + cert17 KVGATE); G2 freeze closed in three layers | `results/2026-11-06-p628-gemma4/` |
| cert11 | P6.26 | `quark`/`supports_mx` platform patch — both MXFP4 checkpoints certified; fp8 default unchanged | `results/2026-11-06-p626-mxfp4/` |
| cert10 | P6.24 | oneCCL **fp8-wire allreduce overlay** (default OFF): 1.65× at the dominant AR; every p65 TTFT face beats cert9 opt-in | `results/2026-11-05-p624-fp8-ar/` |
| cert9 | P6.20 | prefill host-path: L3 off-thread LMCache store (default ON) + L6 dispatch-late + `step_trace`; prefill proven device-bound | `results/2026-11-04-p620-prefill-opt/` |
| cert8 | P6.19 | **TurboQuant spec-verify FIX** (`tq_spec_fix.py`): all four presets serve clean; capacity 1.98×–3.68× | `results/2026-11-04-p619-tqverify/` |
| cert7 | P6.18 | TQ corruption reproduction + interim dtype refusal (superseded by cert8 next day) | `results/2026-11-03-p618-cert7/` |
| cert6 | P6.14 | TQ-aware store fix + all four presets validated (the P6.17 record faces were measured on this image) | `results/2026-11-02-p614-*/` |
| cert5 | P6.13 | sliced final-span store, default OFF (`LMC_STORE_SLICE_TOKENS`) | `results/2026-11-01-p65-cert5/` |
| cert4–cert | P6.5– | earlier image milestones (cert4 posture image; cert3 tag-built process; cert2/cert pre-date later fixes) | CHANGELOG per-cert entries |

## Phase ledger P0–P6.52

| Phase | Closed | One-line outcome | Evidence |
|---|---|---|---|
| P0–P5 | 2026-10-27…30 | ground truth → first serve; engine hardening (P2); cache lane (P3); certification battery + certified image + 12-cell matrix (P4); audits + 8 h soak + real-world campaign, k3 recommended (P5) | per-phase `results/` dirs |
| P6.1–P6.15 | 2026-10-30…11-03 | measurement/analysis phases: external hit-rate, lmcache gates, p65 stall capture (cert4), prefill anatomy, dtype/stall probes + collapse mechanism, draft-sampling research | per-phase `results/` dirs |
| P6.16/P6.17 | 2026-11-03 | **probabilistic drafting = the certified default** (the correct sampler at temperature); every record face re-measured on that lane | `results/2026-11-03-p617a-probcert/` |
| P6.18 | 2026-11-03 | TQ corruption reproduced + split (Class A/B); interim dtype refusal = cert7 | `results/2026-11-03-p618-cert7/` |
| P6.19 | 2026-11-04 | **TQ definitive fix** — three stacked spec-verify defects; all-dtype gate zero garble = cert8 | `results/2026-11-04-p619-tqverify/` |
| P6.20 | 2026-11-04 | prefill host-path (L3 off-thread store + L6); prefill proven device-bound = cert9 | `results/2026-11-04-p620-prefill-opt/` |
| P6.21/P6.22 | 2026-11-05 | device-compute residue attacked head-to-head — ar_quant, FA ladder, ESIMD v2, one-shot AR: **every lane closed NEGATIVE** | `results/2026-11-05-p621*/`, `…-p622-ar-lane/` |
| P6.23 | 2026-11-05 | docs-currency audit — 12 findings fixed | `results/` audit notes |
| P6.24 (+b) | 2026-11-05/06 | **oneCCL fp8-wire overlay** (default OFF, 1.65× dominant AR) = cert10; post-release patch audit dispositioned | `results/2026-11-05-p624-fp8-ar/` |
| P6.25 | 2026-11-06 | overlap-door audit: cross-stream AR∥GEMM closed MEASURED (slower than serial at every k) — the in-scope ledger is CLOSED | `results/2026-11-06-p625-overlap-door/` |
| P6.26 | 2026-11-06 | MXFP4 checkpoints certified (`quark` platform patch) = cert11; fp8 default unchanged | `results/2026-11-06-p626-mxfp4/` |
| P6.27 | 2026-11-06 | MXFP8 AutoRound checkpoint validated zero-change on cert11 (no cert needed) | `results/2026-11-06-p627-mxfp8/` |
| P6.28 | 2026-11-06/07 | gemma-4 campaign: G2 freeze closed 3 layers (cert12/16/17); hd512 FA2 route 34× (cert18) | `results/2026-11-06-p628-gemma4/` |
| P6.29 | 2026-11-07 | sliding-window FA2 route 18–25× class (cert19); spec parity dispositioned closed for gemma | `results/2026-11-07-p629/` |
| P6.30 | 2026-11-07/08 | online-mxfp4 **W4A16 route** — superior online lane (cert20); W4A4 penalty root-caused | `results/2026-11-08-p630-mxfp4-perf/` |
| P6.31 | 2026-11-08 | online-mxfp8 **W8A16 route** 1.37–1.85× (cert21); W4A8 joint dtype banked closed-negative | `results/2026-11-08-p631-mxfp8-w8a16/` |
| P6.32 | 2026-11-08 | Xe2 FP8-nativeity verdict: no native FP8 dot on Xe2; kernel-feasibility map | analysis notes |
| P6.33 | 2026-11-08/09 | skinny-M kernels built + falsified under graph replay — **banked OFF** = cert22 (serve ≡ cert21) | `results/2026-11-08-p633-skinny-m/` |
| P6.34 | 2026-11-09 | joint-matrix ladder research: serialization + SLM-staging laws; never certifies — closed research-only | `results/2026-11-09-p634-jm-ladder/` |
| P6.35 (+V) | 2026-11-10 | **graph-exec double-buffer = cert23** (E2E-neutral hygiene); posture findings: mx4+k5 128.3 tok/s project best | `results/2026-11-10-p635-telemetry/` |
| P6.36 | 2026-11-10 | final decomposition: prefill = device drain, skew zero, B discriminators negative — **no remaining lawful lever ≥ 10 %**; cert23 stands | `results/2026-11-10-p636-legA/` |
| P6.37 | 2026-11-10 | close-out: per-config reports, 64 GB-RAM host defaults, `ARC_KVDTYPE` knob + dtype report, patch inventory | `results/2026-11-10-p637-reports/` |
| P6.38–P6.46 | 2026-11-11 | docs restructure (current-state-only living docs + the two-tier history architecture) + concurrency reports + the gemma 128K annex + the chart-presentation law ladder (P6.40–P6.45: context-length x-axis, linear axes, canonical rung ladder, no-chord padding, connect-lines, the table-row law — oracle-proven regens, no new banks) + **the performance-testing context ladder** (P6.46: the standing {1K, 8K, 32K, 64K, 128K} rung rule in TESTING-arc; 64K added to both conc gates) | `results/2026-11-11-p637b-conc/`, `results/2026-11-11-r140-gemma128k/`, `docs/TESTING-arc.md` |
| P6.47 | 2026-11-11…11-29 | the MX KV decode arc: admission + store/decode primitives, packed dequant (K2/K3), the arc7mx native bridge, page-128 gemma geometry, the LMC×MX interop + posture-aware boot gate, the acceptance K-precision law (e2m1 K −10 % acc, e2m1 V free); both gemma MX-KV decode defects closed; **all three MX lanes native-certified on both models** = cert25zb → cert31 | per-leg `results/…-p647-*/` (certification of record: the r280 battery) |
| P6.49 | 2026-11-29…12-01 | the reports-completion law CLOSED (r286 qwen record legs + r287 18-cell completion ladder + r288/r290 conc grids; `docs/reports/` regenerated from the banks) + the phase-F deep truth-sweep (six generator defects found and fixed; every headline number re-derived) + the improvement arc: the fp8-KV prefill headroom pinned (r296 burst fits → r298 kernel A/B) and closed by the **opt-in fp8-KV continuation override** (r299: TTFT −23.3 % at 131072, b 2.9184e-9 → 1.6140e-9) = **cert32** (the r301 twelve-leg battery; the single sampled-text T1 flag dispositioned KNOWN-CLASS by the r303 census + the r304 fail-loud amended replay) | the P6.49 banks `results/2026-11-29…12-01-p649-*/` + `results/2026-12-01-p649-cert32-battery-r301/` |
| P6.50/P6.51 | 2026-11-30 | phase 4 CLOSED EMPTY (r291 decisive acceptance probe: V byte-identical at every n1 face, K byte-identical at the cleanest face, the hybrid lever measures empty, mxfp4 KV dominant at every measured operating point) + phase 5 ARITHMETICALLY CLOSED on Xe2 (r292: the W4A8 custom-kernel ceiling pinned rate-free at ≤0.78 % decode / exactly 0 prefill against a strictly-positive conversion tax) — no engine bytes; cert32 was triggered by the P6.49 improvement arc instead | `results/2026-11-30-p650-r289-accept-analysis/`, `results/2026-11-30-p650-r291-accept-probe/`, `results/2026-11-30-p650-r292-w4a8-analysis/` |
| P6.52 | 2026-12-01…12-02 | the post-cert32 close-out arc + the owner's deep docs phase: the r293 truth-instrument regression fixed + the cert32 override section ported generator-side (r308/b: three byte-diff oracles, the vacuous-Oracle-C disclosure), the TESTING-arc 64K prescription un-drift (r309), the ungated-drift class closed to ZERO members by gating the evidence counts (r310) + the superseded-cert archive row (r311), and the deep README/docs sweep (r312: 8 stale current-claims fixed, the doc map completed, the docs/reports corpus proven real/valid/complete by three instruments — r293 + the 213/213 regen oracle + cites existence — with 3 more current-pointers gated), the phase-ledger member of the freeze class gated (r313) and the derivation hardened against its own vacuity states (r314, both directions control-proven), and the docs/reports KV-ladder completion (r315: the qwen/gemma kv-dtype tables + the TurboQuant tables + the capacity columns + the six charts extended from the hardcoded 2-rung snapshot to every banked certified rung — 14→26, 12→21, 8→20 rows — under the per-lane ladder law; twelve false/stale prose claims fixed, two of them now DERIVED from the rendered banks: the MX speed band 0.42–0.89× and pool band 0.97–1.81×, the falsified "flat 0.79–0.81×"; the "servable at 16384" auto claim corrected to the banked BOOT_FAIL truth; law-10 oracle 213/213 byte-clean, r293 132 ok / 0 FAIL), and the build-tutorial/dependency-validity sweep (r316: the README's cert28-era build28 wheel identity corrected to the certified build34 page-128 wheel at both claim sites, the quickstart serve block restored to byte-identity with the canonical CONFIGURATION Step-2 block (drift-proof diff banked), the cert32 fp8-cont patch added to the fork-presentation table, and the cert32-delta path forms made resolvable — `vllm_gaudi/xpu/patches/fp8_cont.py` + `vllm_gaudi/xpu/platform.py` at all 8 user-facing claim sites while envs.md/PATCHES-arc keep their defined in-doc locator convention) | `results/2026-12-01-p649-r308-truthfix/`, `results/2026-12-01-p652-r312-docsweep/`, `results/2026-12-02-p652-r315-kvladders/`, `results/2026-12-02-p652-r316-tutorial-deps/` |
