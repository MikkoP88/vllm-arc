# R297 — the prefill-path source read (r296 NEXT step 1): the dispatch map, the LMC confound closed, and the mechanism narrowed to the dequant-kernel rate

| Field | Value |
|---|---|
| Date | 2026-11-30 |
| Leg | The improvement loop, r296's banked NEXT plan step 1 (zero-rig source read) |
| Question | Which prefill kernel does each KV family take; is the r296 2x quadratic kernel-path or a posture confound; where exactly does the difference live |
| Method | Zero rig: source read of the full dispatch chain (serve script -> backend selection -> prefill/continuation kernels) + `tools/ar/r297_path_read.py` over the cert31 banks (evidence derived at render time) |
| Evidence | `path_read.txt` (117 lines: posture matrix, fits, gemma LMC-free raw walls, warm/cold twins, logger formula) |
| Rig time | zero |

## VERDICT: the r296 headroom finding SURVIVES its confound audit — the fp8-KV-vs-MX prefill quadratic gap is the KERNEL PATH, proven LMC-free on gemma raw walls; the two continuation paths byte-mirror, per-element ALU is a wash, so the 2x is a measured-throughput gap between the two Triton dequant kernels, to be settled by the r298 offline probe

## 1. The dispatch map (source read, complete)

- `fp8_e4m3` KV (the q-lane default, `serve_arc_b70.sh:165` `KVD_EFF=${ARC_KVDTYPE:-fp8_e4m3}`) resolves to the wheel's **TurboQuant `turboquant_k8v4` preset** (wheelref `turboquant/config.py:21`): **K = fp8 (1 B/elem, no rotation, no MSE) + V = 4-bit uniform (0.5 B/elem) with per-row fp16 scale+zero, `norm_correction=False`**, slot ~196 B/token/layer — NOT fp8 V. It runs the PARENT `TurboQuantAttentionBackend`.
- `mxfp4` / `mxfp8` / `mxk8v4` KV (`ARC_KVDTYPE` + `ARC_MXKV_NATIVE=1`) resolve through our in-tree alias hook (`vllm_gaudi/xpu/patches/mx_kv_mode.py`) to `MxAttentionBackend`, which **subclasses** the wheel TQ backend ("DESIGN: subclass, don't fork") with in-tree Triton store/dequant/decode kernels and E8M0 group scales.
- **The prefill structure byte-mirrors across the two paths** (MX `engine.py:839-874/1250`, wheelref `turboquant_attn.py:723-741/907-1077`):
  - first-chunk fast path: `max_query_len == max_seq_len` -> raw `_flash_attn_varlen`, format-free (the cache is not read) — identical;
  - `_CONTINUATION_DECODE_THRESHOLD = 128` both; at MNBT=8192 every continuation chunk is q_len=8192 > 128 -> bulk dequant+flash on both;
  - continuation: shared workspace fp16 buffers (`get_simultaneous`, block-padded `alloc_len`) -> AoS dequant (`_tq_full_dequant_kv` vs `mx_dequant_cache`) -> `.to(qdtype)` cast-copy into `k_full/v_full` -> concat live chunk -> `_flash_attn_varlen` with reused cu_seqlens — the same sequence, the same buffer shapes, the same flash kernel and arguments (MX adds only the sliding-window pair for gemma; qwen falls through to `super()` byte-identical).
  - FlyDSL/SoA is AMD gfx950-only -> `_soa_store=False` on XPU for both; both run the AoS dequant.
- **Per-element ALU is a wash** (kernel bodies, `triton_turboquant_decode.py:321-428` vs `mx_dequant.py:36-137`): TQ k8v4 = K bitcast-e4nv (3 ops) + V nibble shift/mask + FMA (6-8 ops) + 4 scalar byte-loads per V row; MX = nibble/e2m1 or e4m3 unpack + `exp2` E8M0 group scales + broadcast-mul (4-10 ops) — MX does MORE work per K element than TQ's fp8 bitcast. There is **no source-visible 2x**.

## 2. The LMC confound — present in qwen, CLOSED by three controls

The posture matrix (path_read A) shows the r296 qwen comparison is **perfectly confounded**: all six fp8-KV lanes ran `ARC_LMC=1`, all three MX-KV lanes `ARC_LMC=0` (the r240b law). Three controls close it:

1. **Gemma is LMC-free by law** (two-head-size hybrid vs single-HS `KV_2LTD`; the cert17 gate refuses at boot) — and the same gap is present there in RAW wall times, no fit, no LMC on either side (path_read C): best-of-family delta grows with rung — 0.02 s (3%) @1K, 0.38 (10%) @8K, 2.87 (14%) @32K, 10.12 (18%) @64K, 28.23 (16%) @128K (gm4x 176.03 vs gkv_m4 147.80). Quadratic-shaped, LMC-free: the kernel-path effect is real.
2. **The warm twins measure LMC's on-lane benefit as exactly ZERO** (path_read D): every warm face on every qwen lane shows `external_hits=0`, `prompt_tokens_cached=0`, `prefix_cache_hits=0`, and warm TTFT == cold TTFT (qf3 128K: 98.53 vs 98.29 s). LMC delivers no speedup on these faces; its wall cost is pure overhead.
3. **The overhead is bounded** (r296 store telemetry, ~17 us/token ~= 2.2 s at 128K) — <=10% of the 25.7 s qf3-vs-kvm4 128K gap.

Also re-controlled this leg: byte width (kvm8's mxfp8 KV reads MORE bytes per token than TQ k8v4 — 264 vs 196 B slot — yet halves the quadratic like kvm4's 136 B), weights lane (q43/q40/q83/q80 carry the same b as qf3/qf0), spec (qf0/q40/q80 spec=0 match their spec=3 twins).

## 3. The mechanism, narrowed

The only lane-correlated O(ctx^2) work is the **continuation dequant+cast+copy pass**: every chunk dequants the whole cached prefix, and the sum over chunks is `ctx^2/(2*MNBT)` token-rows — at 128K/62 layers/Hk=8/D=128 that is ~125 G element-dequants, i.e. seconds-to-tens-of-seconds at plausible Triton element rates: the right magnitude class for the 25.7 s gap, and quadratic-shaped (matches the fit delta Db = 1.38e-9). But the per-pass byte volumes are lane-symmetric and kvm8 refutes bandwidth — so the candidate is a **per-element RATE gap between the two Triton kernel implementations** (register pressure / occupancy / the TQ kernel's per-element integer div-mod nibble indexing + 4 scalar row-loads vs MX's vectorized group-code loads) — invisible to source reading, decidable only by measurement.

## 4. The logger-formula law (new, this leg)

The wheel's `Avg prompt throughput` stat line is **prompt_len/10.1 s** — flat at every rung (3203 @32K, 6474 @64K, 13012 @128K; `prompt_len/pt` = 10.23/10.12/10.07 s), a request-granularity formula independent of real prefill progress (path_read E). It carries **zero marginal-cost information**: never cite it as decay-curve or overlap evidence.

## 5. NEXT (r298, per the r296 fast-cycle plan step 2)

**The offline kernel probe** — rig python venv (NO serve boot, no W14 risk, no image): synthetic paged caches in both layouts (TQ k8v4 196 B slot, MX mxfp4/mxfp8), both dequant kernels over the real continuation shapes (alloc_len up to 122880, Hk=8, D=128, block table walks), forced sweep, NaN-poison canary (outputs poisoned before every launch), same-wheel A/B. Decision rule: if `_tq_full_dequant_kv` runs at ~half `mx_dequant_cache`'s element rate, the mechanism is closed and the **lever** is an in-tree TQ-layout dequant kernel (our own `vllm_gaudi/xpu/` code, vectorized group loads, no per-element div-mod) called from an overridden `_continuation_prefill` on the fp8-KV lane — the subclass seam the r278 decode-only reroute already proved; decode untouched. If the kernels measure EQUAL, the gap moves to the cast/copy/flash call shape and the probe repeats on those stages. Engine wiring + a <=30-min conc n1 5-rung cell only after the probe names the stage.

## Bank

- `path_read.txt` — the five evidence sections (117 lines)
- `VERDICT.md` — this verdict
- Tool: `tools/ar/r297_path_read.py` (committed; lint-clean under the pinned ruff face; fit math imported from `r296_burst_analysis`, single source of truth)
