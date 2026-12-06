# vllm-arc environment reference (generated)

Generated from `vllm_gaudi/envs.py` arc-lane markers + the certified
serve line (spec depth 3 — a serve-time CLI choice). The qwen fp8 chain
is identical on the current certified image `vllm-arc:v0.30.0-b70-cert32`
(25 vars incl. `LMCACHE_TRACK_USAGE=false`): every release since the
chain's certification added ZERO certified serve-line vars — each new
lane rides an engine env or script arg (`ARC_*`) proven env-free and
face-identical at its own gate (per-cert details:
[`../CHANGELOG.md`](../CHANGELOG.md)). Every entry cites its
provenance. Audit of record:
`results/2026-10-30-p5-r45-env-log-audit/`.

## Certified serve-line env chain (25 vars: 13 runtime/system + 10 LMCache + 2 boot-layer)

Runtime/system:

| var | value | provenance |
|---|---|---|
| `PYTHONHASHSEED` | `0` | every leg since r22a; NONE_HASH init determinism (r30 law) |
| `ZE_AFFINITY_MASK` | `0,1` | p02 dual-B70 law; champion boot `boot_iexp_v1237.sh` |
| `LD_LIBRARY_PATH` | `/opt/venv/lib` + torch lib | Dockerfile runtime; P1 boot interface |
| `CCL_ENABLE_SYCL_KERNELS` | `1` | donor-validated oneCCL runtime set |
| `CCL_ZE_IPC_EXCHANGE` | `pidfd` | donor-validated set + r18/r30 pidfd IPC finding (`--privileged` pair) |
| `CCL_TOPO_P2P_ACCESS` | `1` | donor-validated set (champion boot script) |
| `CCL_TOPO_FABRIC_VERTEX_CONNECTION_CHECK` | `0` | donor-validated set |
| `CCL_SYCL_ALLGATHERV_SMALL_THRESHOLD` | `131072` | donor-validated set |
| `CCL_SYCL_ALLGATHERV_SCALEOUT_THRESHOLD` | `1048576` | donor-validated set |
| `CCL_SYCL_ALLGATHERV_TMP_BUF` | `0` | donor-validated set |
| `CCL_SYCL_ALLREDUCE_TMP_BUF` | `0` | donor-validated set |
| `VLLM_XPU_ENABLE_XPU_GRAPH` | `1` | standing rig rule |
| `ARC_TRACE_FLIP` | `1` | p12b flip-payload interlock (r11/r12 tracer); gates every leg r18+ |

LMCache certified set (donor-validated verbatim — keep as a set):

| var | value |
|---|---|
| `LMCACHE_USE_EXPERIMENTAL_API` | `True` |
| `LMCACHE_MAX_LOCAL_CPU_SIZE` | `16` |
| `LMCACHE_LOCAL_CPU` | `True` |
| `LMCACHE_EVICT_POLICY` | `lr_u` |
| `LMCACHE_CHUNK_SIZE` | `1024` |
| `LMCACHE_SAVE_DECODE_CACHE` | `True` |
| `LMCACHE_MIN_RETRIEVE_TOKENS` | `1024` |
| `LMCACHE_LOG_LEVEL` | `INFO` |
| `LMCACHE_DISABLE_PINNED_MEMORY` | `1` (p40d law: pinned USM >16–32 GiB/process segfaults) |
| `LMCACHE_TRACK_USAGE` | `false` (LMCache usage telemetry is default-ON — `usage_telemetry/identity.py:25`; this rig serves offline. Pairs with the e04 wheel patch that gates the per-request usage-context creation, the source of the dual-engine "different metadata" ERROR ×2/boot) |

Container flags (docker run, P1 boot interface):

| var | value | why |
|---|---|---|
| `VLLM_ALLOW_LONG_MAX_MODEL_LEN` | `1` | `--max-model-len 262144` exceeds derived config max |
| `VLLM_WORKER_MULTIPROC_METHOD` | `spawn` | TP2 worker process law (P1) |

## vllm-arc knobs — complete control surface (deep-audit truth table)

Every env consumed by fork code, with its **true code default** and class.
The certified serve line exports **none** of these — all ride code defaults
(verified against the canonical serve script). The `envs.py` registry documents this
surface (r45g law: registry documents, consumers read `os.environ` directly
at the cited line — defaults must mirror each other).

Module cites are shorthand, shared with the `envs.py` registry:
`patches/<m>.py` = `vllm_gaudi/xpu/patches/<m>.py` (the root `patches/`
tree holds the pNN patch-item docs, not the modules), `platform.py` =
`vllm_gaudi/xpu/platform.py`, `hpu_model_runner.py` =
`vllm_gaudi/v1/worker/hpu_model_runner.py`.

**Default-ON patches** (active in the certified posture without any env;
kill-switch to disable):

| knob | default | consumer (site) | patch | disable-by |
|---|---|---|---|---|
| `VLLM_ARC_WARMUP_DISABLE` | `0` → interlock ACTIVE | `patches/first_request_warmup.py:79` | p12b | `=1` |
| `VLLM_ARC_GDN_FASTPATH_DISABLE` | `""` → fastpath ACTIVE | `patches/gdn_metadata_fastpath.py:275` | p10/r23 | any non-`0` |
| `VLLM_ARC_LOOKUP_MEMO` | `1` → memo ACTIVE (async only) | `patches/lmcache_hma_connector.py:260` | p42 | `=0` |
| `VLLM_ARC_LMC_HMA` | `1` → HMA mixin ACTIVE | `patches/lmcache_hma_connector.py:170` | p41b | `=0` (boot then dies at factory gate — A/B only) |
| `VLLM_ARC_LMC_MX_GATE` | `1` → LMC × MX boot gate ACTIVE (refuses LMCache-named connectors over the MX `--kv-cache-dtype` strings at construction unless the r249 interop marker is live — `gate=interop-live`) | `patches/lmc_mx_boot_gate.py:128` | p647 P-D/P-H4 | `=0` (bypasses the refusal — A/B evidence only) |
| `VLLM_ARC_LMC_MAMBA_SNAP` | `1` → boundary snap ACTIVE | `patches/mamba_hybrid_snap_glue.py:94` | p41c | `=0` (breaks integrity) |
| `VLLM_MAMBA_FP16_SEED_REPAIR` | `1` → repair ACTIVE | `patches/mamba_lmcache_glue.py:69` | p41 | `=0` |
| `VLLM_ARC_R35_TAIL_SPLIT` | `1` → tail-split v4 ACTIVE | `patches/sched_tail_split.py:59` | p43/r35 | `=0` |
| `VLLM_ARC_FP8_W8A16_DISABLE` | `0` → W8A16 reroute ACTIVE | `patches/fp8_block_w8a16.py:65` | p44 | `=1` (stock W8A8) |
| `ARC_MXFP4_MODE` | `w4a16` → certified route (bf16 acts → `fp4_gemm_w4a16`, zero per-call act quant) | `patches/mxfp4_w4a16.py:65` | p630 | `=w4a8` probe lane (per-token e4m3 acts; closed negative); `=w4a4` stock control |
| `ARC_MXFP8_MODE` | `w8a16` → new route (bf16 acts → `fp8_gemm_w8a16_mxfp8`, group-32 e8m0 weight scales, zero runtime act quant) | `patches/mxfp8_w8a16.py:57` | p631 | `=w8a8` stock control |
| `ARC_SKINNY_M` | unset/`off` → stock routes at all Ms (**certified default**: e2e falsified the reroute — under XPU-graph replay stock oneDNN runs 420–680 GB/s device-side and the recorded skinny kernels regressed gemma solo −38/−42%; results/2026-11-08-p633-skinny-m/) | `patches/skinny_m.py:167` | p633 | `=on` opt-in (per-lane caps w16 M=1, m816/g16 M≤2; eager-regime wins only — graph replay loses 1.6–2.6×; serve needs the rig `serve_arc_b70.sh` ARC_SKINNY_M pass-through) |
| `VLLM_ARC_TQ_SPEC_FIX` | `1` → spec-verify fix ACTIVE on every `turboquant_*` dtype (fp8 never imports the hooked module — control-proven) | `patches/tq_spec_fix.py:99` | p619 | `=0` (pre-fix TQ spec-verify — corrupt under graphs, diagnosis only) |
| `VLLM_ARC_GRAPH_EXEC_DB` | `1` → graph-exec double-buffer ACTIVE: every XPU graph captured ×2 into the manager's shared pool, replays alternate execs — torch 2.13 same-exec `XPUGraph.replay()` blocks until that exec's prior launch retires (p135i microbench: 13.96 ms same-graph in-flight vs 8–12 µs alternating; leg J: replay max 24 → 0.37 ms, engine serial 40.8 → 12.7 ms/step). **E2E-honest note (gate A/B): end-to-end step wall is NEUTRAL at every measured posture (fp8-k3 94.5 vs 94.3 tok/s) — the clean engine's step was never replay-limited (the block overlaps the device-floor work; leg-F's 81.6 "baseline" was probe tax ~3.8 ms/step). Ships as a costless driver-level hygiene fix (+29 s boot, 0 extra memory, byte-identical semantics); XPU-only — CUDA launches are already async. results/2026-11-10-p635-telemetry/) | `patches/graph_exec_doublebuffer.py:76` | p635 | `=0` stock single-exec replays (gate-proven: boots with 0 db markers = kill-switch proven) |

Dead since r47b (kept OUT of the live tables — no-unevidenced law):
`VLLM_ARC_LMC_TORCH_KV` — its consumer module
`patches/lmc_xpu_pinned_env.py` was DELETED when p40c/p40d were
absorbed into the lmcache wheel patch
(`external_patches/lmcache/patches/e01-xpu-platform-ops.patch`: the
5-op torch-baseline transfer re-pin is UNCONDITIONAL in
`XpuDeviceOps.ensure_native`; the live gate is
`LMCACHE_DISABLE_PINNED_MEMORY`, part of the certified 25-var chain).
Setting the var is a no-op on the certified image. (The stale registry
row in `vllm_gaudi/envs.py:196-198` is engine-layer and stays
untouched — engine files change only on engine-touching items; cleanup
belongs to the next one.)

**Opt-in, mode, and profile knobs** (the certified serve line exports
none of these — mode knobs sit at their certified default; the opt-in
rows are inactive unless set):

| knob | default | semantics | consumer |
|---|---|---|---|
| `VLLM_ARC_TQ_VERIFY_MODE` | `"split"` = the certified dispatch (q_len single-row stock decode calls, graph-safe — all-dtype gate-proven) | `=mq` single-pass MQ kernel on the wheel's AoS layout (`patches/tq_mq_aos.py`; MQVAL5 4/4 presets exact vs the engine's own pair; gate annex: agg8 284.81 = 1.21× split's 235.97, solo unchanged, dev family 289.23 — **experimental**: multi/simple identity faces wider than split); `=synth` the pre-fix multi-row synthetic-decode dispatch (t4f-proven replay-broken — differential diagnosis only) | `patches/tq_spec_fix.py:100` |
| `VLLM_ARC_TQ_MQ_SPLITS` | `32` | KV split count for the MQ kernel (`mq` mode only) | `patches/tq_mq_aos.py` |
| `VLLM_ARC_LOOKUP_ELIDE` | `0` = OFF | **INT token count, not a bool** — skips both ZMQ lookups only when engine prefix held AND residual ≤ N tokens; r31 disposition: opt-in only (p40d/p41c made real joint loads exist; elide would forfeit them) | `patches/lmcache_hma_connector.py:235` |
| `LMC_DEFER_CHUNK_STORE` | `"0"` = OFF | chunk-set store deferral — under `--long-prefill-token-threshold`, intermediate prefill-chunk rows carry `can_save=False` and leave `num_saved_tokens` un-advanced; the final chunk stores the whole span in ONE event. Opt-in long-context profile only (with `LMC_DEFER_MIN_TOKENS=40960`); default posture byte-identical to the pre-profile baseline | lmcint `vllm_v1_adapter.py` `from_request_tracker` (p65/r48l) |
| `LMC_DEFER_MIN_TOKENS` | `"0"` = defer every chunked prefill | length gate: defer only prompts with `prompt_len >= N`. Certified value **40960** — per-chunk events are free at 32k (LMC ≡ no-LMC) while the ungated one-shot store regresses that face +4.2 s (r48k); the win only exists at 64k (+24.6 s attribution @12 bys) | lmcint `vllm_v1_adapter.py` `from_request_tracker` (p65/r48l) |
| `LMC_STORE_SLICE_TOKENS` | `"0"` = OFF (certified default) | **experimental** — slices the deferred one-shot final-span store into ~19 bounded windows (3328 tok runtime each), one per step, same chunk-row store call shape. `=4096` opt-in on top of the defer profile: U64k TTFT −1.2 s, `63232`-class → 0; NOT adopted into the certified profile (pre-registered max-gap bar mis-set — rung3 VERDICT §2) | lmcint `vllm_v1_adapter.py` `_lmc_flush_pending` (p73) |
| `VLLM_ARC_XG_COMPACT` | `false` | compact-JSON structured-output posture | `tools/serve_arc_b70.sh` (p06) |
| `VLLM_ARC_GMU_RELAX` | `0.0` | GMU conditional-relax fraction (0.8 = sanctioned B70 posture, set via serve env) | `platform.py` (p05) |
| `VLLM_ARC_LMC_ASYNC_STORE` | `1` = ON (**certified default**, p620) | L3 off-thread store: the per-step lagged-flush dispatcher hands (pending, engine stream) to the `arc-lmc-store` daemon — device ops stay on the engine stream (in-order law), only the HOST wait (sync + D2H gathers + store insert) moves off the engine thread. A/B/A/B: U32k TTFT −0.74 s mean, U64k −1.64 s, U8k −0.08 s (both interleave pairs), zero error delta; full gate batteries green incl. LONG-RETURN (zero-KV proof under async store). `=0` = the inline posture (kill switch) | lmcint `vllm_v1_adapter.py` `_lmc_flush_pending`/`_lmc_store_machinery` (p620 L3; L6 dispatch-late = same flush handed at wfs end) |
| `VLLM_ARC_LMC_EVSYNC` | `1` | L1 flush-scoped event sync inside the store body (vs `torch.xpu.synchronize()`); neutral ALONE — on the in-order XPU stream the event sits behind the just-submitted chunk forward; kept as the cheap default inside the L3 worker body | lmcint `vllm_v1_adapter.py` `_lmc_flush_body` (p620 L1) |

**P6.47 MX KV-cache lane** (`patches/mx_kv/` overlay; activates only when
`--kv-cache-dtype` / host `ARC_KVDTYPE` selects `{mxfp4,mxfp8,mxk8v4}` —
the native `fp8_e4m3` path is untouched):

| knob | default | semantics | consumer |
|---|---|---|---|
| `ARC_MXKV_NATIVE` | unset = Triton MX lanes (fallback, all three formats) | `=1` + `ARC_KVDTYPE={mxfp8,mxfp4,mxk8v4}` = the **certified native-decode posture** (both models): the overlay `native_verify` bridge routes decode through the arc7mx wheel's MX-native paged Xe2 kernel — all three MX lanes native (the earlier REP-LOOP refusal root-caused to four kernel defects and fixed, r224–r226; the seqused-tightened split clamp rides the wheel lineage, page-128 admission since build34), and since the r278 fix the WINDOWED engine sites reroute to the Triton base with `sliding_window=` (the native windowed kernel birthed nan from all-finite inputs). Certified-record numbers (r234, the same qwen-path wheel lineage): mxfp4 ITL 43.4/45.2/48.5/52.2/58.1 ms at 2/4/8/16/32K (the full five-face record; the clamp buys the 2K rung, long-ctx parity exact), tps 65.2 @32K, 1.37× fp8 ITL @32K; native mxfp8 44.4/46.5 then 50.0/55.3/64.3; native mxk8v4 44.1/46.0 then 49.4/53.9/61.9 (first shallow rows; same-ctx gaps +8.2/+10.7/+10.0 pct vs the r235 fp8-ctrl rows 40.1/40.0 at 2/4K). Evidence: `results/2026-11-24-p647-cert28-battery/` + `results/2026-11-24-p647-r234-cert28-itl/` + `results/2026-11-24-p647-r235-ctrl-shallow/` + `results/2026-11-29-p647-cert31-battery-r280/` (both-models battery) | `patches/mx_kv/engine.py:158` |
| `ARC_MXKV_NSPLIT` | `0` = C++ auto-split | RETIRED as posture (r219b: auto lands the validated optimum 128 by itself — chain 341→130→128, caps AT the optimum so it cannot overshoot); stays as a probe instrument for forced-depth sweeps (`ns64`/`ns256` brackets, r220d) | `patches/mx_kv/native_decode.py:108` |
| `ARC_MXKV_K2` / `ARC_MXKV_K3` | `1` / `1` = packed-fp16 dequant + e2m1 fast-unpack lanes ON (bit-identical outputs) | `=0` reverts to the stock dequant path (kill switches) | `patches/mx_kv/triton_mx_decode.py` |
| `ARC_MXKV_V5_TFLOOR` | `2` (validated optimum) | v5 verify-decoder TILE_FLOOR launcher default | `patches/mx_kv/triton_mx_decode.py` |
| `ARC_MXKV_V5_G_MIN` | `8` (validated optimum) | G-adaptive mxfp4 verify-decoder dispatch threshold | `patches/mx_kv/triton_mx_decode.py` |
| `ARC_MXKV_DECODER` / `ARC_MXKV_UNPACK` | `v2` / `""` | decoder-generation select (`v1`, `v2`, `v3`) and unpack override (`join` or `shift`) — research reachability, not posture | `patches/mx_kv/triton_mx_decode.py:197/202` |

**P6.49 fp8-KV continuation override** (`patches/fp8_cont.py` overlay;
activates only when `ARC_KVDTYPE={fp8,fp8_e4m3}` selects the fp8-KV
lane AND the opt-in is set — the MX lanes and the default fp8 posture
are untouched):

| knob | default | semantics | consumer |
|---|---|---|---|
| `ARC_FP8_CONT` | unset = the pristine wheel routing, byte-for-byte the pre-override posture (**default-silent opt-in**) | `=1` + `ARC_KVDTYPE={fp8,fp8_e4m3}` = the **fp8-KV continuation override** (ships cert32): the platform routes the fp8-KV lane to `Fp8ContAttentionBackend` — a subclass of the wheel FlashAttention backend whose impl, on the r298-proven continuation shape ONLY (single-sequence chunked prefill, plain causal, window-free, q_len ≥ 128, no padding/cascade/mm-prefix/rswa), dequant-gathers the cached paged-fp8 prefix into a fp16 workspace via the engine's own view chain (rank-safe out-of-kernel `_descale`), concatenates the raw live chunk, and runs the dense-varlen flash in the r298 byte-exact form (`fa_version=2`); the first chunk skips the pool read; decode and every non-continuation call inherit the wheel untouched. Kills the r296 2×: the fp8-KV prefill quadratic b 2.9184e-9 → 1.6140/1.6321e-9 (ratio 0.553/0.559 vs the MX class 1.47–1.53e-9, linear term preserved), TTFT −23.3/−23.6 % at 131072 (r299, two independent boots; the cut-image fpc leg re-reads 75.36 s; the codeword corruption face proves BOTH override data paths — cached-prefix dequant-gather + final-chunk live rows). Evidence: `results/2026-11-30-p649-r296-burst-analysis/` + `results/2026-11-30-p649-r298-kernel-probe/` + `results/2026-12-01-p649-r299-fp8cont/` + `results/2026-12-01-p649-cert32-battery-r301/` (the cut-image battery, fpc leg) + `results/2026-12-01-p649-r304-amended-replay/` | `platform.py:662` |

Instrument class (silent-off diagnostics, never in the certified line,
same registry-exempt class as `ARC_SNAP_PROBE`): `ARC_MXKV_TRACE`,
`ARC_MXKV_DUMP`/`_FILTER`/`_ORD` (KV value-dump probes),
`ARC_MXKV_NATIVE_MINLEN` (per-lane native threshold override — the
shipped defaults live in the wheel), `ARC_MXKV_V5_{SPLITS,WARPS,BN,DOT}`,
`ARC_MXKV_V7` (dormant research kernel), `ARC_MXKV_V4_VERIFY`,
`ARC_MXKV_VERIFY_DECODER`, `ARC_MXKV_AB`/`_AB_N`/`_AB_MINSL` (the
r224a in-vivo Triton-vs-native A/B capture instrument, default off;
`_N` bounds the dumped budget at 3, `_MINSL` the min seq_len —
`patches/mx_kv/engine.py:172-191`), `ARC_DENSE_FA_ESIMD_SO` (the
research-kit ESIMD dense-FA `.so` loader path, default
`/root/fa_dense_ops.so` — inert unless the serve patch's env gate is
on, `esimd_fa/__init__.py:30`).

**oneCCL overlay envs (consumed by the patched `libccl`, NOT by
engine code — registered by `arc-fp8-allreduce.patch`, deliberately
outside every namespace above; full knob rows with measured semantics in
CONFIGURATION-arc.md's knob table, posture guide in its
"Best-performance postures" section):**

| var | default | semantics |
|---|---|---|
| `CCL_SYCL_ALLREDUCE_FP8` | `0` = OFF (**the certified default** — proven env-absent at the gate, FP8_ENV_SET=0) | `=1` opts the TP2 fp16 large ring into the e4m3-wire allreduce (1.65× at the dominant 76,677,120 B AR; every TTFT face beats its OFF-phase control — A/B/A/B; decode/spec neutral, task-level quality parity; sub-`_MIN_COUNT` allreduces take the stock path — the `simple`-class byte-identity proof) |
| `CCL_SYCL_ALLREDUCE_FP8_MIN_COUNT` | `2097152` elements/rank | only messages ≥ this count use the fp8 wire (measured crossover — fp8 is slower below ~2M elements: 0.353 vs 0.327 ms at 2.6 MB); leave at default |
| `CCL_SYCL_ALLREDUCE_FP8_STATS` | `0` = silent-off | `=1` per-stage kernel telemetry to stderr — diagnostic only, declared perturbation (drains the pipeline between stages; numbers attribute cost, they do not race) |

Host-script pass-through: `ARC_FP8=1` on `tools/serve_arc_b70.sh` appends
the opt-in env to the exec block (default emits no line — the served
process env is byte-identical to the pre-knob script).

**Tuning ints** (default-ON logging/caps, donor v136 lineage names):

| knob | default | meaning |
|---|---|---|
| `LMC_BOUNDARY_KEEP` | `8` | per-req mamba boundary-registry cap |
| `LMC_BOUNDARY_CAP` | `48` | global boundary FIFO cap |
| `LMC_BOUND_STATS` | `1` | boundary stats logging |
| `LMC_BOUND_MD5` | `1` | boundary md5 logging |

**Auto-detected (not operator-set):**

| knob | set by | consumed by |
|---|---|---|
| `VLLM_COMPACT_GDN` | `hpu_model_runner.py` auto-detect (:1410) | `platform.py:501/539`, `hpu_worker.py` (GDN layout law) |

**Diagnostics (silent-off, never in the certified line):** `ARC_SNAP_PROBE`
(r31/r34/r35 leg telemetry, ~12 sites, comment-marked "silent off"),
`ARC_STEP_TRACE` (p620 per-step host timeline — engine/worker step JSONL
decomposition: schedule/prep_inputs/execute_model/sample_tokens/wfs/
wfs_flush/wfs_body/wfs_total/get_finished; `ARC_STEP_TRACE_FILE` override;
banked r80–r83 legs; same registry-exempt class as `ARC_SNAP_PROBE`),
`ARC_AR_TRACE` (p622 per-call collective census — wraps
`torch.distributed.{all_reduce, all_gather_into_tensor,
reduce_scatter_tensor, barrier, all_gather}` in every platform-hooked
process, JSONL {ts, rank, op, caller, numel, dtype, bytes, shape,
enqueue dt_ms}; `ARC_AR_TRACE_FILE` override; the TP2-AR lane's
message-size instrument; same registry-exempt class).
**Donor-internal (byte-pinned lmcint kit, not ours):** `LMCACHE_CONFIG_FILE`,
`LMCACHE_FORCE_SKIP_SAVE`, `LMC_STORE_LAG`.

Dropped at r45d (no-unevidenced law — declared, never consumed; audit r45
findings F1–F3; re-add only with a consumer leg): `VLLM_ARC_ASYNC` (p50
closed at P2 — core 0.30 auto-enables async scheduling),
`VLLM_ARC_YIELD_TOKENS` (p51 never built), `VLLM_ARC_COMPACT_GDN` (dead
twin of the live `VLLM_COMPACT_GDN` above).

## Naming map (r45g naming audit; completed r45h/r45i full sweep)

In-line with best practice: `VLLM_ARC_*` engine-env namespace (**17 live
vars** — the audit's 10 + the TQ trio + the store pair + the two
lane-gate knobs `VLLM_ARC_LMC_MX_GATE` and `VLLM_ARC_GRAPH_EXEC_DB`;
grep-verified against code consumers and mirrored in
the `vllm_gaudi/envs.py` registry — + 3 dropped + 1 dead, below), the
`CCL_SYCL_ALLREDUCE_FP8`/
`_MIN_COUNT`/`_STATS` trio (oneCCL overlay — oneCCL-runtime envs,
deliberately OUTSIDE the `VLLM_ARC_` namespace: they configure the comm
library, not the engine; registered by `arc-fp8-allreduce.patch`, all
default-off, documented in `CONFIGURATION-arc.md`'s knob table),
`NN-category/pNN-slug` patch dirs,
`feat/arc-pNN-<slug>` branches, `vllm-arc:v0.30.0-b70[-pNN]` image tags,
`ARC_*` **host-side script vars** (**57 operator-readable** — the
mechanical expansion-read census of `tools/serve_arc_b70.sh`: 20
defaulted-overridable script args + 36 set-gated pass-throughs (default
emits no line) + the `ARC_RPC` legacy-alias fallback at `:805`
(`${ARC_RPC_TIMEOUT:-${ARC_RPC:-300}}`; the short name is the
r127–r266 runner/gate spelling — r264 banked the no-op), a
different layer from engine envs; the chain's original 24 grew with the lanes —
the named posture knobs
`ARC_MODEL`/`ARC_SERVED`/`ARC_QUANT`/`ARC_QUANTCFG`/`ARC_TEMPLATE`/
`ARC_RPARSER`/`ARC_TPARSER`/`ARC_RPC_TIMEOUT`/`ARC_MXFP4_MODE`/
`ARC_MXFP8_MODE`/`ARC_MAXLEN`/`ARC_SKINNY_M`/`ARC_KVDTYPE`, then the
P7 qwen4-lane quintet `ARC_TEXTONLY` (the recipe's own text-only mode),
`ARC_PLE_NVME` (the paged PLE store gate, r358b),
`ARC_QSA_FUSED` (the selection posture, r364: unset = the torch-chain
`IEXP_QSA_FUSED_TOPK=0` export on a qwen4-family boot, qwen38/gemma
emit no line; explicit always wins; rendered on the `ARC_SERVE_P7`
`topk=` field),
`ARC_PLE_CACHE_GB` (the PLE host-cache budget, r368: the pager's host
LRU tier in GiB — donor default 8; 15 covers the whole 3,750,084-page
int6 table so every past-first-touch lookup is a host-RAM hit; unset
emits no line; rendered on the `ARC_SERVE_P7` `plecache=` field), and
`ARC_INDEXER_KV_DTYPE` (the compressed QSA indexer cache's element
dtype, r372: the upstream recipe's `--attention-config.indexer_kv_dtype
fp8` semantic — the pinned base wheel carries no `--attention-config`
arg surface, so this family-neutral pass-through exports
`VLLM_QSA_INDEXER_KV_DTYPE`; auto/bfloat16 = the byte-identical bf16
default, fp8/fp8_e4m3 = float8_e4m3fn storage — the raw key ring stays
BF16 always (the r371 form probe: zero kernel edits); unset emits no
line; rendered on the `ARC_SERVE_P7` `idxdtype=` field) — the
script-internal `ARC_QUANT_WAS_SET`/
`ARC_DTYPE_WAS_SET` state flags are not operator-readable and sit
outside the census with `ARC_FAMILY`; then the
`ARC_MXKV_*` dev/probe pass-through family, the fp8-cont pair
(`ARC_FP8_CONT`/`ARC_FP8_CONT_FILE`), and the P-D dump-gate set
(`ARC_PD_*`); the 11th of the base set is `ARC_FP8`, the
overlay pass-through: `1` appends the oneCCL opt-in env above,
default emits no line; the 10th is `ARC_SPEC_METHOD`, the
draft-sampling posture knob: unset = `probabilistic` = the
certified default (appends the upstream
spec-config key `draft_sample_method`), `greedy` = the opt-out
lane — flip validated
`results/2026-11-03-p617a-probcert/`), kebab-case docs, and the
evidence-dir
convention `results/YYYY-MM-DD-<phase/item>-r<leg>-<slug>/` (internal
only, never upstreamed). **`pNN` is TWO sequences** — patch dirs/branches
carry item numbers (p01..p61), image tags carry BUILD-sequence
numbers (p44, p45b, p46, …); they coincide at p44/p45 and diverge after
(image p46 exists with no item p46; item p60 branch has no image p60).
Sanctioned deviations (kept for evidence-chain continuity; rename is
an upstream-PR-lane item — "format chosen to upstream
without rewriting"):

| name | deviation | why kept |
|---|---|---|
| `ARC_TRACE_FLIP` | engine env, no `VLLM_ARC_` prefix | p12b interlock name; certified line + every evidence leg since r18 uses it |
| `ARC_SNAP_PROBE` | engine diagnostic env, `ARC_` host-layer prefix | r31/r34/r35 leg telemetry (~12 read sites: `sched_tail_split.py:93`, `mamba_lmcache_glue.py`, `mamba_hybrid_snap_glue.py`, lmcint adapter); silent-off default, deliberately NOT in the envs.py registry (envs.py:156 header law: diagnostics documented here only); rename candidate `VLLM_ARC_SNAP_PROBE` at the upstream lane |
| `VLLM_MAMBA_FP16_SEED_REPAIR` | `VLLM_` without `ARC` | upstream-style name — an asset for the upstream PR lane |
| `LMC_BOUND*` (4) | donor v136 lineage names; intra-family abbreviation split (`LMC_BOUNDARY_KEEP`/`_CAP` vs `LMC_BOUND_STATS`/`_MD5`) | ported verbatim for provenance (p41 dual-donor convergence evidence) — the BOUND/BOUNDARY split is the donor's own; unify only at the upstream lane |
| `VLLM_ARC_XG_COMPACT` | donor-lineage name (C/D `V1227_XGCOMPACT` port) worn in the engine namespace, but consumed HOST-side only (`serve_arc_b70.sh:23`) | p06 provenance + certified-line spelling; upstream-lane candidate: fold into the host layer (`ARC_XG_COMPACT`) or spell out (`VLLM_ARC_XGRAMMAR_COMPACT`) |
| `VLLM_ARC_R35_TAIL_SPLIT` | embeds leg number `r35` | named for the leg that banked tail-split **v4** (ab81fc11) after r34 A/B-falsified v3 (c4468339); `R35` ties the knob to its falsification evidence — same evidence-chain class as `ARC_TRACE_FLIP`; internal marker attrs `_arc_r35_tail_split`/`_arc_r35_probe` (`sched_tail_split.py:65/94`) share the stem (internal-only, never upstreamed); rename candidate `VLLM_ARC_TAIL_SPLIT` at the upstream lane |
| `VLLM_ARC_LOOKUP_ELIDE` | name reads bool, value is int tokens | documented above; rename candidate `..._ELIDE_TOKENS` at the upstream lane |
| module prefix `lmc_` vs `lmcache_` | our own patch modules use both (`lmcache_hma_connector.py` vs the `patches/lmcint/` kit's `lmc_twohs_transfer.py`, `lmc_kvfmt_detector.py`) | historical per-patch coinage; `patches/lmcint/` dir is the donor kit name (kept for provenance); unify candidate `lmcache_*` at the upstream lane |

Regenerate: this file is a snapshot; on any envs.py or serve-line change,
update alongside the leg's VERDICT (the audit leg re-runs the full sweeps).
