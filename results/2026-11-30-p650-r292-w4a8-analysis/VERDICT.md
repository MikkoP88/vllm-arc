# VERDICT — r292 the phase-5 analysis leg (W4A8 activation lane) — the lane is arithmetically closed on Xe2; PHASE 5 CLOSES at the analysis rung

**Leg**: the phase-5 arc's analysis-first step (the r289 pattern:
bank-mined + rate-free arithmetic, zero rig time; r290 holds the rig).
The phase-5 question: can a CUSTOM Xe2 W4A8 GEMM kernel (the vxk
methodology — const-fill floors, same-wheel forced sweeps) beat the
incumbent W4A16 weight-decomposition route? The banked evidence
already measures the STOCK op lane end-to-end; this leg pins the
ceiling for ANY kernel formulation, custom or stock.

## The evidence chain (all banked, cited)

1. **r123 kbench** (`results/2026-11-08-p631-mxfp8-w8a16/`): the
   arc5 `_xpu_C.fp4_gemm_w4a8` joint (e4m3 act × f4 weight) op REFUSED
   at oneDNN primitive-create on every shape ("Only support int4 and
   fp8 gemm") — the first closed-negative. The same kbench measured
   the conversion-dot class: W8A16 at ~1.03× the pure-bf16 GEMM time —
   **the conversion dot gains no rate over bf16 DPAS**.
2. **The xe2-xmx-fp8-nativeity verdict**: no native FP8/MX dot on
   BMG-G31 — the dot is counter-operand conversion; Intel's own
   `greedy_w4a8` quant-GEMM kernels are xe_3-only (the vendor class
   the reopen trigger names does not exist on this silicon).
3. **r252 e2e A/B** (`results/2026-11-26-p647-pi-r252-w4a8-ab/`): the
   WORKING `fp4_gemm_w4a8` op (cert28 wheel) measured DOMINATED at
   every face — −34–44% per-user TPS, +76–80% solo ITL vs W4A16, with
   acceptance parity (no compensating gain, and informationally there
   cannot be one: e4m3 activations are a range subset of bf16 on the
   W4A16 route). The mechanism: every decode step pays the
   abs.amax → divide → clamp → cast pass per linear layer, and the
   (e4m3 × f4) joint dot runs slower than the decomposition route.

## The rate-free ceiling arithmetic (this leg's new pin, `surface.txt`)

Shapes are the target's real config (hidden 5120, 24×256 heads, 4 KV
heads, intermediate 17408, 64 layers; MTP head 1152/4304). The bound
holds in EITHER regime, for ANY kernel formulation, because an
A-halving saves bytes, never FLOPs:

* **Decode (M=4 verify class, the binding regime for the target)**:
  the GEMMs are weight-bandwidth-bound (the empirical premise the
  whole weights-quant lane rests on, banked since cert20 — W4A16 gains
  scale with the W byte ratio). The maximum benefit of halving A
  traffic is `A_saved/W = 2M/N` of the GEMM's W-bound time:
  **≤ 0.78%** (worst GEMM — the narrow k/v_proj at N=1024),
  **0.23% per-layer aggregate** (W 170.4 MB vs A 393 KB per layer),
  0.05–0.16% on the dominant gate/up/down GEMMs (44.6 MB weights).
  At M=8: ≤ 1.56% worst, 0.46% aggregate. The MTP draft head: same
  law at smaller N, ≤ 0.69%.
* **Prefill (M=32768)**: arithmetic intensity 2734–3840 FLOP/byte vs
  machine balance ~10 FLOP/byte → **compute-bound by ~273×** — the
  benefit is exactly **0** (the same DPAS instruction count either
  way; A bytes are not the binding resource).
* **Either way**: no native fp8/mx dot on Xe2 means the inner product
  is a bf16 DPAS after conversion in EVERY A8 design — W traffic and
  DPAS count are identical to the incumbent, so the only deltas are
  the bounded A-byte saving (sub-1% where it exists at all) and the
  strictly-positive per-token quant + convert tax (measured +76–80%
  ITL e2e; bounded below by the per-linear amax/scale/cast pass).

**No kernel can beat its own arithmetic ceiling.** A const-fill or
same-wheel forced-sweep build would spend a full vxk cycle measuring
a quantity the arithmetic already pins at sub-1%-minus-a-positive-tax
— the const-fill-ablation-floor law's "floors are lower bounds" logic
inverted and applied to the ceiling: this ceiling is a BOUND, and it
is below zero net. The kernel/leg rungs of the phase-5 arc do not
run.

## Verdict: PHASE 5 CLOSES — CLOSED-DOMINATED-ARITHMETIC

The W4A8 activation lane is closed on Xe2 at every rung of the
analysis/kernel/leg arc: the stock op (r123 refusal, then r252 e2e
domination), the custom-kernel ceiling (this leg), and the rate
physics (the xe2 nativeity verdict + the ~1.03× conversion-dot
parity). The reopen trigger stands UNCHANGED and is a hardware event:
a native xe2 W4A8 dot rate — i.e. xe_3-class XMX or a future stepping
(the vendor's own kernels are the marker: xe_3-only). The incumbent
W4A16 weight-decomposition route remains the quant frontier on this
silicon generation (MX-RESEARCH's standing disposition, now
triple-confirmed).

## Consequence for the arc: CERT32 IS NOT TRIGGERED

Phase 4 closed without engine/wheel bytes (r291: the hybrid lever not
justified — mxfp4 KV dominant as shipped); phase 5 closes without
engine/wheel bytes (this leg). Phase E's precondition — "cert32 only
if phases 4/5 land engine/wheel bytes" — is therefore NOT met: **no
cert32 from the phase 4/5 arc.** The current certified image
(rel/v0.30.0-b70-cert31) remains the platform of record. The arc's
remaining rungs: the r290 conc close-out + the one docs regen (the
reports-completion law's final step), then phase F (the deep
truth-sweep, runs LAST).

## Bank integrity

Zero rig time; zero host-address carriers (the script reads no rig
artifacts — shapes from the banked models.json/config echo). Bank:
`r292_arith.py` (lint-clean under the pinned ruff face v0.11.7) +
`surface.txt` + this VERDICT + SHA256SUMS. Leg numbering: r292
(bank-mined/analysis legs take r-numbers, the r289 precedent; r290
holds the rig as this leg banks).
