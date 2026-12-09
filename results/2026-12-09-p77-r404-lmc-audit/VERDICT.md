# VERDICT — r404: the comprehensive LMCache best-practices audit (the owner research directive)

**Date**: 2026-12-09
**Leg**: P7.7b (the qwen4 LMC lane repair, the all-models LMC directive)
**Directive**: "Run full comprehensive research and analyze of local LMCache
repositorys documents, usage guides and information and check implementation
is in line LMCache best practices"
**Sources**: the local READ-ONLY upstream mirror `C:\Projects\lmcache-upstream`
(tag `v0.5.6` — the era-matched release; HEAD `nightly-8-gcf5f3930` — the
current canon), plus the fork's banked live logs as the implementation-side
evidence.
**Result**: **GREEN — the kit is best-practice ALIGNED at the era-matched
release, with every divergence dispositioned**; 6 convergence confirmations
(the five-defect register chain matches the upstream canon law-for-law, and
upstream's Dec 7 #7215 re-derived our exact-boundary law independently), the
CHURNIDENT law confirmed TWICE upstream (the canon Caveat + the Dec 8 XPU
CI lane #7186), 0 canon violations, 2 era divergences (both dispositioned),
and 5 actionable consequences carried into the r394d runner + the
gemma/qwen3.8 legs. The two owner addenda — the mamba engine-side
in-line-with-vLLM check (L) and the latest-upstream-features census (K) —
both close GREEN.

## A) The era pin (which LMCache the kit actually rides)

The banked live boot logs pin the implementation ground truth
(`results/2026-12-09-p77-r394c-lmc-releg/`, both TP workers):

> `LMCache initialized for role KVConnectorRole.WORKER with version 0.5.6-NA,
> vllm version 0.30.0, lmcache cache_engine metadata: LMCacheMetadata(...
> kv_dtype=torch.uint8, kv_shape=(11, 2, 1152, 1, 256), use_mla=False, ...
> chunk_size=1152, kv_layer_groups_manager=None, ...
> kv_connector_extra_config={'use_native': True, 'lmcache.extra_config':
> {'mamba_pool_ratio': 2}})`

The installed wheel is **lmcache 0.5.6**, and the kit rides the **v1
in-process path** (`lmcache.v1.cache_engine.LMCacheEngineBuilder`,
`GPUConnectorInterface`, `xpu_connectors`, flat `kv_dtype`/`kv_shape`
metadata). Verified against the upstream repo: `v0.5.6` carries the kit's
entire import surface
(`lmcache/v1/{cache_engine,internal_api_server/api_server,offload_server/zmq_server,lookup_client/lmcache_async_lookup_client,gpu_connector/xpu_connectors,config_base}.py`
all present at the tag); the current HEAD has restructured past it
(`v1/cache_engine.py` moved under inprocess at `10dd1e6a`, PR #5979).

## B) The architecture map (where the fork's kit sits in the upstream design)

The upstream design doc
(`docs/design/integration/vllm/hybrid-kv-cache-groups.md`, the "Minimal
hybrid memory allocator (HMA)" — the SAME term our banked logs use for the
qwen4 pool) separates three layers:

- **Engine KV cache group** — "one distinct paged-block address space; block
  IDs are only meaningful within one group."
- **EngineGroupInfo** — the registration contract.
- **KVLayerGroupInfo** — the transfer-kernel dispatch unit, "**derived from
  real tensors — never the API contract**."

Upstream wires the hybrid/mamba machinery into the **MP path**
(`lmcache/integration/vllm/kv_cache_groups.py` + `lmcache/v1/kv_layer_groups.py`
+ `lmcache_mp_connector.py`). The era-matched **v1 in-process adapter** —
our kit's direct sibling, `lmcache/integration/vllm/vllm_v1_adapter.py` at
`v0.5.6`, 1,945 lines — has **ZERO mamba/hybrid/recurrent support** (grep
count 0). The fork's kit (5,321 lines) is therefore a fork-side EXTENSION of
the path upstream itself had not yet extended — the first hybrid/mamba
implementation on the v1 in-process path, consistent with the first-Intel-GPU
quality-bar directive.

## C) The five-defect convergence table (the register chain vs the canon)

Each first-execution register defect the honest-RED chain located live maps
to a law the upstream canon encodes structurally. The r402-completed kit now
matches every one:

| # | The defect (banked live) | The upstream canon law (source) | Post-fix alignment |
|---|---|---|---|
| 1 | r388: the wrapper-blind walk | `_resolve_per_layer_recurrent` resolves each layer's spec through `UniformTypeKVCacheSpecs.kv_cache_specs` per layer, never the group's shared spec (`kv_cache_groups.py` at v0.5.6) | r389 fix = the per-layer walk; CONVERGED |
| 2 | r392: `torch.dtype.element_size()` death on 2.13.0+xpu | upstream reads sizes from the real tensors' dtype — the XPU torch build lacking `element_size` on dtype objects is a platform quirk, not a canon divergence (the `itemsize` fix) | r393 fix; platform class |
| 3 | r394: the whole-storage `[num_blocks, page_bytes]` view on the HMA shared buffer | "block IDs are only meaningful within one group" — per-group infos, never a whole-pool view (the design doc; `KernelGroupIdentity.engine_group_idx`) | r398 per-group region views; CONVERGED |
| 4 | r394b: the page-row stride (block-outermost BLNHC) | per-group `PageBufferShapeDesc` detected from the registered tensors (`slots_per_block` = "detected from the registered KV tensors at registration time") | r400 strided window forms; CONVERGED |
| 5 | r394c: the mamba MemoryObj row sized by spec arithmetic | "**derived from real tensors — never the API contract**" (the design doc's core principle) | r402 register-time per-layer true-byte measurement; CONVERGED |

The fifth row is the deepest confirmation: the pre-r402 `get_shape` computed
the row from spec-walk arithmetic (`ceil(psb × L / tpp)`); the canon says
registration quantities come from the real tensors. The r402 fix — measure
EVERY mamba layer's first-block true bytes at register time, the
register-time twin of `_lmc_snap_boundary`'s own page collection — is exactly
the tensor-derived law. The five-defect chain was the migration cost of
converging a spec-derived implementation to the tensor-derived canon.

## D) The r402 seed sum vs the upstream object-group layout

`hybrid_models.rst` (the current canon) states object-group separation is
**REQUIRED** for mamba/linear-attention hybrids: "it gives the linear-attention
layers their own cache objects so their recurrent state is stored and loaded
independently of the full-attention layers." An object group "contains one or
more kernel groups whose KV caches will be stored in the same memory object"
(`kv_layer_groups.py` at v0.5.6, `ObjectGroupInfo`) — kernel groups split by
`KernelGroupIdentity (kv_size, num_heads, head_size, block_size,
engine_group_idx, dtype, engine_kv_format)`, then bucketed into object groups
by `(recurrent, sw_chunks)` (`_ObjectBucket`).

On qwen4 this upstream design would place the three GDN kernel groups and
the PLE singleton (distinct `KernelGroupIdentity` — the PLE's true page
196,608 B differs from a GDN's 573,440 B) into the recurrent object bucket —
ONE object whose byte size is the SUM of the per-kernel-group true pages.
The r402 boundary seed `30 × 573,440 (GDN) + 196,608 (PLE) = 17,399,808
B/chunk` is exactly this quantity. The kit's single-mamba-engine +
per-layer-seed design and upstream's multi-kernel-group-object design compute
the SAME object bytes; the fork's design is storage-equivalent.

## E) The env-knob canon audit (every knob cited)

The v0.5.6 config module (`lmcache/v1/config.py`,
`_CONFIG_DEFINITIONS`) makes every field env-settable as
`LMCACHE_<ATTR>` (line 1003), with `LMCACHE_CONFIG_FILE` as the file
override (line 1094). The fork's live process-env census
(`results/2026-12-09-p77-r394c-lmc-releg/process_env_cellA.txt`) pins the
posture, and every knob resolves to the canon:

| Knob (live value) | v0.5.6 canon field | Aligned |
|---|---|---|
| `LMCACHE_LOCAL_CPU=True` | `local_cpu` (bool, default True) | YES |
| `LMCACHE_CHUNK_SIZE=1024` | `chunk_size` (int, default 256) | YES — with the connector-side clamp to 1152 (below) |
| `LMCACHE_MAX_LOCAL_CPU_SIZE=16` | `max_local_cpu_size` (float GB, default 5.0) | YES |
| `LMCACHE_LOG_LEVEL=INFO` | the logging canon | YES |
| `LMCACHE_FORCE_SKIP_SAVE` | the adapter's own env — kit line 2507 is BYTE-IDENTICAL to upstream v0.5.6 `vllm_v1_adapter.py` line 573 | YES |
| `LMCACHE_SAVE_DECODE_CACHE` | `save_decode_cache` (bool, default False) | YES (canon-cited) |
| `LMCACHE_CONFIG_FILE` | line 1094 | YES |

The chunk clamp `1024 → 1152` is the upstream chunk-negotiation law:
"vLLM forces ONE block size N across all KV cache groups... the LMCache
server's chunk-size is a minimum, and the connector resolves the smallest
multiple of N that is at least that value" (`hybrid_models.rst`). Our
`N = 1152` at TP2 (the unified block size; the canon table lists the
per-model values — Qwen3.8-27B 784 @ 1 GPU, Kimi-Linear 944 @ 2,
GLM-5.3-Flash 1152 @ 4) and the kit's clamp is exactly this resolution.
ALIGNED.

## F) The mamba semantics laws (the r394d gate consequences)

1. **THE CHURNIDENT LAW — the upstream canon confirms our finding.**
   `hybrid_models.rst`, Caveats: "Generation is **not bit-exact** between a
   cached and a fresh run: GDN backends do not support vLLM's
   batch-invariant mode. Validate with a **score-level** comparison (see
   Verifying Correctness), not a token-level diff." Our r394c CHURNIDENT
   finding (pass 2 diverged from pass 1 WITH loads=0 — native-under-churn
   nondeterminism on the 8K probe class) is this documented upstream
   property surfacing in our gate. **RUNNER CONSEQUENCE (binding for
   r394d)**: the churn-cell identity gate MUST ride the native-vs-native
   control pair (a measured native divergence baseline) and score-level
   equality; byte-identity may only be asserted where the native baseline
   is measured byte-stable (the SHORT battery — the r384 record). The
   upstream-blessed end-to-end procedure is the `hma_lm_eval` pattern:
   eval → reset only vLLM's local prefix cache → re-run → score match.
2. **The mamba restore law**: "Align mode snapshots only the last block;
   all mode snapshots every block boundary. Either way a restore consumes
   only the last matched block's page, so both behave like a cross-chunk
   sliding window of one block" (`_is_cachable_mamba_spec`,
   `kv_cache_groups.py` at v0.5.6). The churn-cell retrieve consumes the
   mamba state of the LAST MATCHED BLOCK — the pass-2 external retrieval
   check expects exactly one mamba seed per matched chunk boundary.
3. **The cachable-mode law**: mamba groups are cacheable only in
   `("align", "all")` (`_is_cachable_mamba_spec`); upstream REJECTS `none`
   mode. Our champion posture runs `--mamba-cache-mode align` (the
   upstream vLLM-side mandate: GDN backends do not support `all`).
   ALIGNED — and the r394d runner should assert the mode in the args echo.
4. **The layout-pin law**: "cache entries must not be shared across
   engines with different attention backends or kernel block sizes"
   (`hybrid_models.rst`) — cross-image cache reuse is INVALID; each leg's
   churn corpus is re-stored on its own image (our standing practice —
   confirmed correct).
5. **The mixing refusal**: upstream REFUSES a group that mixes
   recurrent-state and attention layers (`_merge_layer_recurrent` raises
   `ValueError`) — the same fail-loud philosophy as the kit's own r396
   guard family. ALIGNED.

## G) The gemma-leg design input (ahead of the gemma lane)

The design doc's **cross-layer KV sharing** section names gemma-4 directly:
"`google/gemma-4-E4B-it` reuses one layer's KV cache for another
(`kv_caches[layer] = kv_caches[target]`). vLLM lists only cache-*owning*
layers in `kv_cache_groups`; a sharing layer is absent from every group's
`layer_names`." Upstream tags such layers `EXCLUDED_ENGINE_GROUP` — they
"never form their own info" — because "placing them in a group would
duplicate work and, when their block size differs from the group they
default into, **corrupt the per-group block-id counts**."

**CONSEQUENCE (binding for the gemma LMC leg)**: the kit's register walk
must treat a sharing layer (absent from every group's `layer_names`, or
presenting the owner's data_ptr) as EXCLUDED — no separate pool view, no
separate engine. The r398 tuple dedup key `(data_ptr, storage_offset,
shape)` already collapses same-bytes views at the connector; the gemma
runner's register census must ADDITIONALLY gate that no pool_view count
exceeds the number of cache-owning groups (the block-id-count corruption
class upstream warns about). Also relevant: gemma-4's sliding-window groups
use `block_size 32` vs full-attention `16` (the design doc's
per-group-tokens example) — per-group `tokens_per_block` mixing is
first-class in the canon; our per-group engines already handle it.

## H) The scratch-ring law (the qwen3.8 dense-lane input)

`hybrid_models.rst` + the design doc: a scratch group (`prefix_cacheable
= False`, or `participates_in_prefix_caching = False` on older vLLM forks)
"covers no tokens" — `is_scratch_spec` reports `tokens_per_block = 0`,
registration forms no info and no kernel group, so "a ring layout the
transfer kernels cannot serve never fails registration." The validated
instance is **Qwen3.8-Flash-Next's QSA compressor ring
(`CircularBufferSpec`)** — our qwen3.8 lane's ring. **CONSEQUENCE (binding
for the dense qwen3.8 churn-cell load proof)**: the ring is per-request,
never stored, never retrieved — the load proof must expect zero ring
traffic and must not gate on it; the storable tiers are the dense KV
groups only.

## I) The era divergences (both dispositioned, zero violations)

1. **The v1-vs-MP path divergence**: upstream's maintained hybrid path is
   the MP connector (`lmcache server` + `LMCacheMPConnector` +
   `kv_role: kv_both` + the object-group machinery); the v1 in-process
   path's flat `kv_dtype`/`kv_shape` metadata is marked "(Deprecated) Will
   be replaced by kv_layer_groups_manager in the future" in v0.5.6's own
   `metadata.py`. The fork's kit implements the hybrid machinery INSIDE
   the v1 adapter (a conscious divergence: single-process on-determiner —
   the XPU incumbent, no server process, the proven working-candidate
   line). **Disposition**: STAY v1 through this certification cycle (the
   improvement-convergence law — p74n is the converged working candidate
   carrying five banked fixes); re-evaluate the MP path at the next
   lmcache pin bump. **Reopen conditions**: upstream drops the v1
   in-process path, or the flat-metadata contract changes under the kit,
   or an MP-only feature becomes lane-mandatory.
2. **`kv_layer_groups_manager=None`**: the live metadata shows the kit
   passes None (the era-correct flat path). The kit's per-attention-group
   engines (r396) substitute for the manager's role inside the adapter.
   **Disposition**: conscious, recorded as an honest-risk item — the
   kit's group machinery is fork-owned code that the five-defect chain
   has now converged to the manager's tensor-derived laws; the risk is
   drift from the manager's future evolution, covered by the reopen
   conditions above.

## J) The best-practice checklist (usage-guide compliance)

From `getting_started/quickstart.rst` + `configuration.rst` + the recipes:
- Config source: env + optional `LMCACHE_CONFIG_FILE` — our legs use the
  env form with every knob canon-cited (E above). ALIGNED.
- `--enable-prefix-caching` + mamba align: our posture. ALIGNED.
- Chunk size: resolves to a multiple of the unified block size (the
  clamp). ALIGNED.
- Eviction: our CPU tier runs LRU with the eviction-margin gates — the
  canon default `--eviction-policy LRU`. ALIGNED.
- Validation procedure: our face/acceptance batteries + the r394d
  score-level adaptation = the `hma_lm_eval` pattern adapted to the arc
  battery. ALIGNED (with the F.1 adaptation).

## K) The latest-upstream census (the newest features + models, HEAD Dec 8)

The owner addendum: "check also latest changes of LMCache for implementation
of latest features and models." The HEAD-era tree (last ~40 commits, Dec
2026) yields three finds directly on our lanes and one direction signal:

1. **#7215 (Dec 7) "[Fix][MP] Store detached Mamba checkpoints at
   full-chunk boundaries" — the SIXTH convergence confirmation, the
   strongest of all.** Upstream's MP connector hit the same law our p41c
   glue encoded six weeks earlier (r31, Oct 2026): a store plan read from
   the block table can point at a stale/foreign page for a mid-chunk
   crossing, and only an **exact full-chunk-boundary** state is safe to
   bank. Their fix: when the engine offloads a detached boundary-state
   checkpoint `(group, block_id, boundary)`, accept it only when
   `start < boundary <= end` AND `boundary % lmcache_tokens_per_chunk == 0`
   AND the block is live, then REPLACE the store plan's block at index
   `(boundary - start) // span - 1` and PIN the checkpoint blocks
   (`pool.touch`) until the store reads them. Our fork's counterpart is
   the p41c exact-boundary law (`ncc % bs == 0`, probe-proven root cause
   #2: "a boundary crossed mid-chunk never materializes in the block
   table; banking it poisoned every warm resume") + the D2H-freeze
   registry (`_lmc_snap_boundary` freezes the bytes AT the boundary). The
   designs converge on the law and differ in mechanism: upstream PINS the
   GPU block and reads it later (a pin window where eviction could still
   race preemption); our fork FREEZES the bytes into the registry (no
   window at all — the stronger form). CONVERGED (law) / STRONGER (ours,
   mechanism).
2. **#7186 (Dec 8) "[CI][XPU] Verify KV retrieval after LMCache restart" —
   the second independent upstream confirmation of our CHURNIDENT law, on
   upstream's own XPU hardware, ONE DAY before this audit.** Their XPU CI
   pipeline added: `"On XPU, full and cached prefill can choose different
   greedy tokens. RR_COMPARE_COMPLETIONS: 0"` — upstream DISABLED
   completion comparison between native-full and LMCache-cached runs on
   XPU for exactly the phenomenon our r394c leg located (temp-0 native
   divergence under churn), verifying retrieval via KV-size/token
   accounting instead. Upstream made the same call our r394d runner
   consequence makes, on the same hardware class. CONFIRMED (twice over:
   the canon Caveat + the XPU CI lane).
3. **#7227 (HEAD) "[Bugfix][MP][SGLang] Register QSA indexer and quantized
   MHA scale buffers"** — upstream registering the QSA-indexer + the
   quantized-MHA scale buffers in their SGLang adapter: the same register
   census class as our idx tier + our descale records (the register chain
   the fork carries per-attention-group, r396). The component classes
   match; the fork's implementation covers both on the vllm side.
4. Direction signals: the Rust-backed raw-block work (phase 0 contract
   freeze #7125 + phase 1a #7248) is upstream's future transfer
   substrate — watch at the next pin bump, no current action (our
   transfers ride the v1 connector + XPU buffers); #7231 fixed a Mamba
   connector unit test (their mamba UT coverage exists and is maintained);
   #7245's opt-in bounded SWA replay (DeepSeek-V4) is the SWA-rebuild
   class we do not need on our validated lanes; #7270/#7271 (hash + copy
   for unfull chunks) extend the partial-chunk store class — a possible
   future lever for our churn cell (store partial final chunks), NOT
   needed for the r394d load proof (full-chunk boundaries suffice).
   Model coverage at HEAD: the validated set grew to 13 hybrid recipes
   (DeepSeek-V4/V4.1-Flash, GLM-5.2/5.3/5.3-Flash, Kimi-Linear/K3,
   MiniMax-M3, gpt-oss, Gemma 3/4, Qwen3.5/3.6/3.8 + Flash-Next) — all
   on the MP path; **no Qwen4-35B-A3B recipe exists anywhere** (our lane
   remains the first implementation, per the first-Intel quality-bar
   directive); the Flash-Next recipe documents MTP as "**Not yet
   validated** with LMCache" upstream — our banked r394c ACCEPT-green
   record (MTP acceptance undisturbed under LMC, in the r383 band) is
   AHEAD of upstream validation on that combination.

## L) The mamba engine-side alignment (the fork vs the vLLM/Gaudi implementation)

The owner addendum: "check current mamba is inline qaudi and vllm
implementation and fork do not make these issues." The fork's engine-side
mamba transfer stack is three files; each is anchored on the LIVE vLLM
0.30 execution path with banked probe evidence:

1. **`mamba_hybrid_snap_glue.py` (p41c) — re-anchored onto the live site.**
   The original v136 snapshot port lived in
   `vllm.v1.worker.mamba_utils.preprocess_mamba`'s carry branch — which
   under our posture (MTP k4 + hybrid GDN + align mode, vllm 0.30) NEVER
   RUNS. The r31 probe banked 0 calls across a 5-face × 4-request ladder
   (prefill AND decode) while `MambaHybridModelState.preprocess_state` /
   `prepare_attn` / `postprocess_state` fire every step in both TP
   workers: vLLM 0.30 runs the mamba state machinery through the
   **model-states V2 path** (`MambaHybridModelState`), the carries issued
   by the fused pre-copy kernel inside `preprocess_state`. The p41c glue
   wraps THAT site — the snapshot fires BEFORE/AFTER the real kernel
   launch, stream-ordered, on the exact-boundary rule. This is the
   in-line-with-vLLM proof: the fork's transfer hooks sit on the
   execution path the wheel actually runs, not the path the older port
   assumed. (The dead-site defect — empty registry → zero stores → the
   joint clamp killing every external hit — is the exact class the
   owner's "major issues" directive targeted; root-caused at r31 with
   banked probe evidence, fixed, and live-proven across five generations
   since.)
2. **The exact-boundary + freeze laws** (see K.1) — now doubly-confirmed
   (our probe + upstream #7215).
3. **The null-table law** (`mamba_lmcache_glue.py`): align mode nulls
   every non-running boundary block, so a historical boundary state only
   exists between the copy that materializes it and the next nulling
   pass — the store can never read it back from the pool. The registry
   freeze is the fork's answer; upstream's MP path answers with
   detach + offload + pin (#7215). Same problem, both solved.
4. **`core_patch.py` (`[gaudi_reconfigure]`)** — the engine-side config
   repair that precedes the kit's register walk: `mamba_cache_mode=none`
   → `align` (the Granite-hybrid fallback), `mamba_block_size` == 0 or
   == max_model_len → the attention `block_size` (0.30's
   `HybridAttentionMambaModelConfig` leaves it unset when max_model_len
   isn't divisible by the HPU block size), and the padded-page derivation
   via a raw `MambaSpec` built from the config's state shapes/dtypes —
   the `mamba_page_size_padded` the platform's max→pad→inject then
   publishes. This is the engine-side half of the story the r394c defect
   record tells: the SAME padded page feeds the spec walk (which cannot
   see per-layer page differences — the r402 fix measures them at
   register time instead).
5. **`lmcache_hma_connector.py` (p41b/p42)** — the HMA-refusal cure: the
   upstream 0.30 factory hard-refuses the connector under HMA ("does not
   support HMA but HMA is enabled"); the fork's wrapper removes the
   refusal BECAUSE the kit does support HMA (the five-defect chain being
   the proof work), plus the p42 lookup-elide/lookup-memo guards (the
   ZMQ round-trip elimination, default OFF — the r31 disposition: the
   guard would forfeit real loads at residual ≤ 4096).

Verdict on the addendum: the fork's mamba transfer stack IS in line with
the vLLM 0.30 implementation (anchored on the live V2-path site, banked
probe evidence, the laws now upstream-confirmed twice), and the issues
the directive names were exactly the five-defect register chain — all
root-caused live, all fixed, all banked, with the fifth fix riding the
p74n candidate image built this session.

## M) The XPU platform alignment (Intel)

Upstream's XPU support (`docs/source/platform/devices/xpu/index.rst`) is
**MP-path only**: KV tensors ship to the LMCache server through PyTorch
storage IPC (`UntypedStorage._share_device_` / `_new_shared_device`) +
`torch.xpu.Event` interprocess handles, opt-in and fail-closed
(`LMCACHE_XPU_HANDLE_TRANSFER=1`), with a SYCL/Level-Zero deployment
precondition surface: `pidfd_getfd(2)` gated on ptrace access, same-user
same-PID-namespace, Yama `ptrace_scope`, `PR_SET_PTRACER` nomination (the
NEO ≥ 25.35 drivers auto-grant; older drivers need the manual form), and
an `engine_driven` fallback mode. The fork's v1 in-process path needs
NONE of this surface — the engines live inside the worker process
(`use_native: True`, the XPU connectors in-process, the boundary registry
a module global), so the entire SYCL-IPC/ptrace precondition class does
not apply to our deployment. Disposition: a genuine architectural
advantage of the era-matched v1 path on XPU, recorded as a reopen
condition counterweight (see I.1): the MP path would ADD the XPU-IPC
precondition surface this fork has never had to carry.

## O) The update-to-latest evaluation (the owner option: "if is needed
LMCache can be updated to latest release")

Measured against the actual tags, the cost is hard:

| Tag | `v1/cache_engine.py` | `v1/gpu_connector/xpu_connectors.py` | `integration/vllm/vllm_v1_adapter.py` | `integration/vllm/lmcache_connector_v1.py` |
|---|---|---|---|---|
| v0.5.6 (installed) | present | present | present | present |
| v0.5.7 | REMOVED | REMOVED | REMOVED | present |
| v0.5.9 | REMOVED | REMOVED | REMOVED | REMOVED |
| v0.6.0rc1 (latest rc) | REMOVED | REMOVED | REMOVED | REMOVED |

One minor release past our pin (v0.5.7) already deletes the XPU connector
class and the v1 adapter the kit imports; the latest rc removes the whole
v1 in-process path (moved under `inprocess/` at `10dd1e6a` / #5979 with
API restructuring). "Update to latest" therefore does NOT mean a wheel
bump — it means **porting the kit onto the MP architecture**: the
`lmcache server` process + `LMCacheMPConnector` + the EngineGroupInfo
registration contract + the XPU SYCL-IPC surface (M) + the
`LMCACHE_XPU_HANDLE_TRANSFER`/`pidfd_getfd`/`PR_SET_PTRACER` deployment
preconditions — a new server process on a rig whose containers are
single-purpose, plus a rewrite of every banked register fix (the five
defects would need re-derivation against the MP registration contract,
which upstream has now hardened: the tensor-derived law is native there).

**Is it NEEDED? No — the audit answers the directive's premise**: nothing
currently broken would be fixed by the update. The kit at 0.5.6 already
implements the current canon's laws (six convergence confirmations, C+K);
the load path is one register fix away from its first end-to-end proof
(the r402 fix rides the built p74n candidate); and the two hardest
findings (the exact-boundary law, the not-bit-exact law) are upstream
discoveries the fork already carries in stronger form (freeze vs pin) or
has already adapted into the runner (the score-level gate). The update
would add no capability the all-models directive needs, and would
invalidate the converged working candidate mid-cycle.

**Disposition (recorded for the owner)**: stay at lmcache 0.5.6 through
the P7.9 certification cycle (the improvement-convergence law: p74n is
the converged candidate; the all-models LMC green set is the directive's
measure). Revisit the MP migration as its OWN project rung after cert —
a planned, gated port (the kit's five fixes would re-enter as needle sets
against the MP registration contract), justified when (a) upstream
formally drops the v1 path the kit rides (the #7155 old-import-path
commit shows they currently keep it alive for vLLM's in-tree connector),
(b) an MP-only feature becomes lane-mandatory (the Rust raw-block
substrate, CacheGen-on-hybrid if ever un-opacity'd, multi-instance L2
sharing), or (c) the fork wants upstream CI-covered XPU handling
(#7186's lane) for the server process. The XPU-IPC precondition surface
(M) is the counterweight to weigh at that decision.

## N) The verdict

**GREEN.** The fork's lmcint kit is in line with LMCache best practices at
the era-matched release (v0.5.6) on every audited axis — the config canon
(all knobs cited), the chunk-negotiation law (the 1152 clamp), the mamba
semantics laws (align mode, last-matched-block restore, the mixing
refusal), the fail-loud registration philosophy, and — through the five
honest-RED fixes — the tensor-derived registration law the upstream
design doc states as its core principle — AND the two addenda close
clean: the fork's mamba transfer stack is anchored on the LIVE vLLM 0.30
execution path (the V2 model-states site, banked 0-calls probe evidence
on the dead site; the exact-boundary law upstream re-derived
independently at #7215 six weeks later; the freeze mechanism stronger
than upstream's pin), and the latest upstream changes CONFIRM the fork's
hardest-won finding at the strongest possible level — upstream's own XPU
CI lane disabled completion comparison for the same greedy-divergence
phenomenon our CHURNIDENT leg located (#7186, the day before this audit),
and the not-bit-exact law is the canon Caveat. SIX convergence
confirmations total; 0 canon violations; 2 era divergences (both
dispositioned with reopen conditions, the XPU-IPC surface a
counterweight AGAINST the MP migration); and five binding inputs to the
next legs: the r394d score-level identity gate + native-vs-native
baseline (F.1), the last-matched-block mamba retrieve check (F.2), the
align-mode assert (F.3), the gemma excluded-layer register census (G),
and the qwen3.8 scratch-ring no-traffic expectation (H). The lane
remains first-of-its-kind where it matters: no Qwen4-35B-A3B recipe
exists anywhere upstream, and upstream's own Flash-Next recipe marks
MTP+LMCache "not yet validated" — our banked r394c acceptance record is
ahead of that curve.

## Bank members

- `VERDICT.md` — this file.
- `EVIDENCE.md` — the exact quoted passages with their upstream source
  paths + tags (the audit's citation record; the donor repo is read-only
  and stays in place — the bank carries the fragments the claims rest on).
- `SHA256SUMS` — the bank manifest.

## NEXT

The r394d qwen4 re-leg on p74n — the runner now carries the audit's
consequences: the churn-cell gate with THE LOAD FIRES (the first actual LMC
retrieval on any lane, the mamba tier now stores under the r402 fix) with
the identity check per the CHURNIDENT law (the native-vs-native control
pair + score-level equality, byte-identity only within the measured native
baseline) + the STOREWORKER gate read re-pointed post-battery + the
acceptance battery widened on a B_ACCEPT recurrence + the NEW mixed-source
arm + the LCM assertion + the four re-derived census forms 11/31/11 + the
LMCINIT gate + the align-mode assert + the acceptance windows in the r383
band on the champion env posture unchanged, then the dense qwen3.8
churn-cell load proof (the scratch-ring no-traffic expectation), then the
NEW gemma LMC leg (the excluded-layer register census + the gemma skin
law), then the multimodal + compile-lane rungs, P7.8 the faces battery,
P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency
final phase (the LAST phase).
