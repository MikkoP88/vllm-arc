# R296 — the burst-queue + prefill-cost analysis (the improvement loop's next-bottleneck leg)

| Field | Value |
|---|---|
| Date | 2026-11-30 |
| Leg | The always-loop improvement directive, post-arc (P6.49 closed at r295) |
| Question | What is the TTFT-under-burst bottleneck, and where is the headroom? |
| Method | Zero-rig: `tools/ar/r296_burst_analysis.py` over the cert31 banks (r287 solo, r290 qwen conc, r288 gemma conc) — independent of the p139 generator |
| Evidence | `burst_analysis.txt` (403 lines: 15 lane families x 3 laws) |
| Rig time | zero |

## VERDICT: the burst queue is exactly serial prefill; the prefill cost splits linear+quadratic; the MX-KV lanes prove ~2x headroom on the fp8-KV lanes' prefill attention quadratic

### Law 1 — the serial-queue law (burst TTFT)

At every rung >= 8K, on every lane family, the measured burst TTFT matches the
FIFO one-at-a-time prefill prediction `ttft_max(n) = n * P(ctx)` within
**0.90-1.11** (and `ttft_mean(n) = P*(n+1)/2` within 0.96-1.21; the small
mean excess is decode interference — started users' decode competing with
the remaining prefill chunks, worst at 8K where MTP decode is fast, ~2-6% at
>= 32K). **There is no scheduler pathology and no overlap credit: burst
TTFT-under-N is N x prefill(ctx), the work itself.**

The one structural exception is the **batching regime**: at ctx=1K, n*ctx
(n8: 8192) fits inside the posture MNBT (8192 on every cell, banked
posture.txt), the engine co-schedules the prefills into shared steps, and the
ratios drop to 0.20-0.44 — batched prefill amortizes the quadratic term
(8 x 1K^2 attention work vs a single 8K's 8K^2) plus better GEMM batching.
This is already optimal behavior; no lever there.

### Law 2 — the prefill scaling law (P(ctx) decomposition)

Fit over the conc n1 faces (the clean post-warmup P at every rung, same
boot per cell — the r287 solo 1K faces carry boot-first-gen warmup, 8-16 s
vs the conc cells' 0.2-0.7 s, and would bias the fit; the conc fits land at
rms 0.03-0.51 s over 4-5 rungs):

| Lane family (qwen) | linear a (s/tok) | quadratic b (s/tok^2) | quad share @128K | P(128K) |
|---|---|---|---|---|
| fp8-KV weights lanes (qf3/qf0/q83/q80) | 3.53-4.09e-4 | 2.69-2.92e-9 | 47-51% | 94-106 s |
| MX-KV lanes (kvm4/kvm8/kvmk) | 3.54-3.65e-4 | 1.47-1.53e-9 | 35-36% | 72-74 s |

- **The linear terms are IDENTICAL across the KV families** — same
  weights-GEMM + GDN-scan + chunk-overhead path, as expected (KV format
  does not touch prefill's linear work). MTP spec=0/3 lanes also share a
  (spec is decode-side) — a clean internal consistency check.
- **The quadratic terms differ 1.9-2.0x**: the MX-KV lanes' prefill
  attention costs HALF the fp8-KV lanes' per token^2. At 128K that is
  72-74 s vs 94-106 s (-24 to -30%); at 64K, 29.7 vs 36.5 s (-19%); at
  32K, 13.2 vs 15.2 s (-13%). At 8K the quadratic is only ~6% — no win.
- **The mechanism is the kernel path, not byte width**: kvm8 (mxfp8 KV —
  the SAME per-element byte width as fp8 KV) halves the quadratic exactly
  like kvm4 (e2m1). The discriminant is the dispatch: our MX lanes route
  prefill attention through the in-tree MX path; the fp8-KV weights lanes
  run the standard prefill path. Our path is ~2x faster on the quadratic
  term than the path the fp8-KV lanes take.
- Gemma confirms the direction with smaller magnitude (and weaker fits —
  the gemma fp8/mxfp weights lanes carry only 3 rungs in their conc grids,
  so those fits are exact-interpolation, direction-only): gf8/gm8 b ~
  7.8-9.0e-9 vs gkv_m4/mk 6.4e-9 (5-rung fit) and gkv_m8 5.2e-9 —
  -20 to -35% on the quadratic. Gemma's MX lanes pay the heavy
  windowed-Triton decode penalty (148.7 s P(128K) but 3.4-4.8 tok/s decode)
  yet still WIN prefill.

### Law 3 — decode-under-load (the ramp artifact)

per_user_mean_tps collapses toward 10-40% of solo at high n — this is the
ramp-interleaved ITL artifact (the serial prefill storm interleaves with
started users' decode), the same Law 1 seen from the decode side, not a
decode deficit. The post-ramp steady state is the ITL-span surface the
reports already carry. No independent lever.

## The lever (next improvement target, the fast-cycle plan)

**The fp8-KV weights lanes' PREFILL attention quadratic.** The MX-KV lanes
prove the headroom is real, measured, and in-tree: our MX prefill path runs
the same linear term at ~2x better on the quadratic. The fp8-KV lanes are
the perf-default lanes (decode 74.4 vs 40.6 tok/s at 128K — the MX lanes
pay the windowed-Triton correctness tax) and they own the worst burst-TTFT
cells in the reports (25.6 s @ c8/8K; 149.7 s @ c4/64K).

If the fp8-KV lanes' **prefill alone** can route through the fast path —
the prefill/decode dispatch is split (the r278 windowed reroute touched
decode only, proving the seam) — the fp8-KV lanes would keep their decode
speed and gain the MX lanes' prefill speed:

| Rung (qf3, conc-fit P) | today | with the MX-path quadratic | delta |
|---|---|---|---|
| 32K | 15.1 s | ~13.4 s | -11% |
| 64K | 36.5 s | ~29.7 s | -19% |
| 128K | 98.3 s | ~72 s | -27% |

Under burst the win multiplies by N (Law 1): c4@64K 149.7 s -> ~119 s.

**Honest bound**: 8K-and-below burst (the 25.6 s @ c8/8K cell) is
linear-GEMM-dominated (quad 6%) — no attention-path win there; the linear
term is the Xe2 weights-GEMM floor (no native fp8 dot; W4A8 closed
negative at r292). The attention lever pays only at >= 32K.

**Next concrete steps** (fast-cycle law, zero-rig first):

1. **Source read (zero rig)**: the attention dispatch chain — which
   prefill kernel each KV family takes (`vllm_gaudi/xpu/` backend
   selection by kv_cache_dtype), where the MX prefill path lives (Triton
   mx prefill vs the wheel), and whether the fast path can consume
   per-tensor-scaled fp8-KV layouts (the kv-store separate-strides law:
   per-tensor scales vs per-block is the layout seam).
2. **Offline probe (zero rig)**: the candidate kernel vs fp8-KV layout
   inputs — correctness first (NaN-poison canary law), then the forced
   sweep (single-sample law).
3. **<= 30 min rig cycle** only after 1-2 prove the seam.

## Bank

- `burst_analysis.txt` — the full 15-lane x 3-law output
- `VERDICT.md` — this verdict
- Tool: `tools/ar/r296_burst_analysis.py` (committed; lint-clean under the
  pinned ruff face)
