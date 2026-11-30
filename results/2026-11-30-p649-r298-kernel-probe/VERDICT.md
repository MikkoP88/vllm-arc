# R298 — the offline kernel A/B probe (r297's banked NEXT step): the fp8-vs-MX continuation gap measured kernel-by-kernel, the r297 dispatch claim corrected, and the mechanism CLOSED

| Field | Value |
|---|---|
| Date | 2026-11-30 |
| Leg | The improvement loop, r297's banked NEXT step (offline kernel A/B probe on the rig) |
| Question | Is the fp8-KV-vs-MX-KV continuation gap r297 narrowed to a Triton dequant-kernel rate difference, or does it live somewhere else; what are the real per-kernel rates at the engine's true geometry |
| Method | `tools/ar/r298_kernel_probe.py` in a transient cert31 container (`vllm-arc:v0.30.0-b70-cert31`, `--entrypoint /opt/venv/bin/python`), engine-exact call forms for every lane, rungs = the continuation ladder the engine walks (cached 8192 -> 131072, MNBT 8192), 5-rep medians, GPU-window law (W14 stopped before, CLEAN r262 restore after) |
| Evidence | `r298_probe.json` (env, per-lane medians, correctness cells, A/B table), `r298_probe.log` (the full green run), `r298_attempt1_entrypoint.log` (launch-1 failure evidence: the cert31 ENTRYPOINT setvars chain breaks transient torch imports) |
| Rig time | one ~10-min GPU window inside the standard arc-leg discipline (W14 stopped, CLEAN-restored after) |

## VERDICT: the mechanism is CLOSED — fp8 over the whole MX continuation pipeline is 1.90-1.93x at every rung, paged-fp16 == dense-fp16 within 2.3% (paging is FREE), and the MX pre-stages (dequant + cast/concat) are 1.1% of lane cost — so the ENTIRE r296 2x quadratic is the IN-KERNEL fp8 DTYPE PATH of the paged-fp8 flash walk (conversion-bound: the fp8 kernel reads HALF the bytes yet takes 2x the time, 0.4-0.8 GB/s effective vs 1.5-3.0 GB/s for fp16, matching the Xe2 no-native-FP8-dot law); r297's dequant-rate hypothesis is REFUTED by measurement, and r297's dispatch-map claim is CORRECTED by evidence: fp8_e4m3 KV runs the STANDARD FlashAttention backend on a paged fp8 pool, NOT TurboQuant — `_tq_full_dequant_kv` is dead code on both lanes

## 1. The dispatch correction (r297 section 1, corrected by evidence)

r297's banked dispatch map claimed `fp8_e4m3` KV resolves to the wheel's TurboQuant `turboquant_k8v4` preset on the parent TQ backend. That is WRONG — five independent evidence axes:

1. **The wheel selector source** (`platforms/xpu.py get_attn_backend_cls`): only `kv_cache_dtype.startswith("turboquant_")` routes to TURBOQUANT; plain `fp8_e4m3` routes to the standard FlashAttention backend.
2. **The q-lane boot log** (qf3 `serve.log:169`): `[xpu.py:199] Using Flash Attention backend.` — the capital-A form an earlier case-sensitive grep missed.
3. **The k_scale warning** (`serve.log:210`): "This only matters for FP8 Attention backends (flash-attn or flashinfer)" — emitted only on the flash path.
4. **Zero turboquant lines** anywhere in the qf3 boot.
5. **Pool arithmetic**: the fp8-KV lane's token pool (398,363) exceeds the mxfp8-KV lane's (386,484) by 3.07% — exactly inverted bytes-per-token 512/528 (0.9697): plain fp8 carries 512 B per side per token per GPU (Hk 2 x D 256 x 1 B) with NO group scales, mxfp8 carries the same 512 B values plus 16 B of E8M0 group scales (2 x 8 groups x 1 B) = 528 B. The qf3 slot is plain fp8, byte-exact — NOT the TQ k8v4 preset (K fp8 + V 4-bit + per-row fp16 scale/zero), which would sit far off this ratio.

Consequences, both directions:

- The q-lane's continuation runs **paged-fp8 flash directly on the pool** — there is NO pre-dequant pass on the q-lane at all. r297's two-Triton-kernel ALU comparison (`triton_turboquant_decode.py` vs `mx_dequant.py`) is therefore irrelevant to the q-lane-vs-MX question: the q-lane's fp8-to-fp16 conversion happens INSIDE the flash kernel, per element, per chunk.
- `_tq_full_dequant_kv` is **dead code on both lanes**: the q-lane never runs TQ, and the MX lanes override the dequant with their in-tree `mx_dequant_cache`.
- r297's per-pass magnitude estimate ("~125 G element-dequants at 128K, Hk=8, D=128") also used the wrong geometry — the model config (`/models/target/config.json` `text_config` descent, probe-asserted) gives **D=256, kv_heads=4 -> Hk=2/GPU at TP2, q_heads=24 -> Hq=12/GPU, 16 full-attention layers of 64** (interval 4). The probe asserts `head_dim == 256` and the TP2 head splits at boot (probe log line 2).

The r297 bank is immutable; this section is the correction of record. The r296 empirical fits are untouched — they were always lane-level wall measurements, and they SURVIVE (r296 remains the headline result; only the mechanism attribution moves).

## 2. The probe design (engine-exact call forms, byte-faithful)

Three flash lanes plus the MX pre-stages, every call replicating the wheel/engine form call-for-call (`tools/ar/r298_kernel_probe.py`, docstring cites every line):

- `fa_paged_fp8` — the q-lane's REAL path: paged fp8 pool `[blocks, Hk, 832, 512]`, the engine's exact view chain (`pool.transpose(1,2).split(head_size, dim=-1)` + `.view(fp8_dtype)`), the wheel's **unconditional** descale (`_k_scale.expand((1, HK))`), `xpu_ops.flash_attn_varlen_func(..., block_table, fa_version=2, k_descale, v_descale, ...)`.
- `fa_paged_fp16` — the paging-cost control: identical pool geometry and block-table scatter, fp16 — isolates paging from dtype.
- `fa_dense_fp16` — the MX lane's flash form: dense varlen fp16 `[seq_len, Hk, D]`, `cu_seqlens_k`, `fa_version=2` (wheel `turboquant_attn.py:372-407`; our `engine.py:1553-1636`).
- `mx_dequant_cache` on real mxfp4/mxfp8/mxk8v4 caches (the in-tree Triton kernel, slot bytes 272/528/400 at D=256) + the engine's cast/concat stage (`engine.py:1584-1593` trim/transpose/slice-assign).

Correctness is adjudicated inside the run: value cells `|fp8-dense| = 0.00000` and `|p16-dense| = 0.00000` at both cell rungs (the three call forms are causally identical on the same inputs — the A/B rates therefore measure the engine's true paths), SDPA concurrence `0.00195` at the 8192 rung (cached_len=0 there), NaN-poison canaries on every lane every rung, and `mx_*` ref cells `dmax=0.00000` against a K-layout reference decode.

Two contract/law discoveries made the run green (now probe-docstring + memory laws):

- **Descale must be a broadcast view over single-scalar storage** — `vllm_xpu_kernels/flash_attn_interface.py:157 _normalize_descale_tensor` asserts it; `torch.ones(1, HK)` (2-element storage) dies; `torch.ones(()).expand(1, HK)` is the engine's exact form.
- **Decode-safe cache fill**: random cache bytes > 134 decode nonfinite in fp16 (e4m3 NaN encodings 0x7F/0xFF; E8M0 scales 2^(c-127) * 448 >= 65504) — a CORRECT kernel decodes that garbage into NaN and trips the canary; remap `cache[cache > 134] = 0x3C`. Kernel and reference decode the same bytes, so ref cells stay exact.

## 3. THE RESULT — the continuation A/B (ms medians, `r298_probe.json`)

| rung | fp8 | p16 | d16 | deq4 | cc | MX_TOTAL | fp8/MX |
|---|---|---|---|---|---|---|---|
| 8192 | 10.76 | 5.61 | 5.56 | n/a | n/a | n/a | n/a |
| 16384 | 32.28 | 16.71 | 16.51 | 0.17 | 0.20 | 16.88 | 1.91x |
| 32768 | 76.10 | 39.18 | 38.97 | 0.30 | 0.33 | 39.59 | 1.92x |
| 65536 | 164.01 | 85.67 | 84.01 | 0.49 | 0.58 | 85.08 | 1.93x |
| 131072 | 335.41 | 178.88 | 174.92 | 0.83 | 1.08 | 176.84 | 1.90x |

(At 8192 cached_len=0, so the MX lane has no dequant/concat — MX_TOTAL n/a; deq4 shown for the k8v4 format, cc = cast+concat.)

Readings, each closing one hypothesis:

- **fp8/dense-fp16 = 1.87-1.95x and fp8/paged-fp16 = 1.88-1.94x at EVERY rung** — the gap is the fp8 dtype path, full stop.
- **Paged-fp16/dense-fp16 = 1.005-1.023** — paging (block-table gather at the engine's block sizes) is FREE. The gap is not the paged walk.
- **MX pre-stages are 1.1% of lane cost at 131072** (dequant 0.83-0.95 ms across the three formats, 382-403 GB/s, 0.0066-0.0075 ns/elem; cast+concat 1.08 ms, 496.8 GB/s; total ~2 ms of a 176.84 ms lane). r297's dequant-rate hypothesis is dead: the MX dequant is a ~400 GB/s kernel, and the q-lane does not run ANY pre-dequant.
- **The fp8 flash kernel reads HALF the bytes of the fp16 pool yet takes ~2x the time** (effective bandwidth 0.4-0.8 GB/s vs 1.5-3.0 GB/s, `r298_probe.log` per-lane lines) — conversion-bound, not bandwidth-bound: exactly the Xe2 XMX FP8-nativeity law (no native FP8 dot on Xe2; counter-operand conversion only, so every fp8 K/V element pays an in-kernel convert before the MMA).
- Magnitude cross-check: the fp8-over-fp16 flash delta summed over the engine's chunk ladder (cached 8192->131072 per chunk at MNBT=8192) x 16 full-attention layers lands in the same class as the r296 fitted quadratic gap (Db ~ 1.38e-9 s/token^2) — the probe and the lane-level fits tell one story.

## 4. The lever (the improvement loop's next rung, now evidence-backed)

An **in-tree fp8-KV continuation override**: dequant the paged fp8 prefix into the existing fp16 workspace and run the dense-varlen flash — the exact structure the MX backend already proves (`engine.py:1553-1636`), at the subclass seam r278 established. Decode is untouched (the r296 gap is the PREFILL quadratic). This probe bounds the added pre-stages at ~1.1% of lane cost while the flash stage halves: projected ~1.9x off the fp8-KV lanes' continuation quadratic — the r296 headroom (q-lane b 2.69-2.92e-9 -> MX-class ~1.5e-9). The fp16 workspace pair the override needs is the same shape the MX engine already allocates (`get_simultaneous`, block-padded `alloc_len`). Fast-cycle next: land the override, re-measure the b coefficient (<= 30 min); full battery only at convergence.

## 5. Environment laws (new this leg, all banked as evidence)

- **The cert31 ENTRYPOINT trap**: the image ENTRYPOINT is `bash -c "source /opt/intel/oneapi/setvars.sh --force && source ccl vars && exec vllm serve \"$@\""` — sourcing setvars BREAKS torch import in transient containers (`libsycl.so.9: undefined symbol: urDeviceWaitExp, version LIBUR_LOADER_0.12`). The proven transient-probe form is `--entrypoint /opt/venv/bin/python` (the venv's bundled sycl stack needs no oneAPI env). Evidence: `r298_attempt1_entrypoint.log` (launch-1 death), the green run for the fix.
- **W14 owns ALL device memory while serving**: the merged dual-tile device (`Intel(R) Graphics [0xe223]`, 31.89 GiB total) shows 0.00 GiB free under W14 — any GPU probe runs in the standard arc-leg window (stop W14, CLEAN `r262_w14_restore.sh` after). This probe did exactly that; restore evidence in the leg transcript.
- Device note: `ZE_AFFINITY_MASK=0,1` presents the dual B70 as ONE merged device for these kernels; the probe's geometry constants (Hk=2, Hq=12) are per-GPU post-TP2.

Bank SHA256SUMS covers all three evidence files; the probe source ships in-tree as `tools/ar/r298_kernel_probe.py` (ruff-clean under the repo face) with the two provenance helpers `tools/ar/r298_wheel_read.sh` / `r298_wheel_read2.sh`.
