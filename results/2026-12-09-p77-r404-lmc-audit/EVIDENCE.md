# EVIDENCE — r404: the audit's citation record

The donor repo `C:\Projects\lmcache-upstream` is READ-ONLY (fork-model law
2) and stays in place; this file carries the exact quoted fragments the
VERDICT's claims rest on, each with its source path and tree tag. Tag pins:
`v0.5.6` = the era-matched release (the wheel installed on the rig);
`nightly-8-gcf5f3930` = the local HEAD (the current canon).

## 1) The era pin — the live boot line (our bank)

Source: `results/2026-12-09-p77-r394c-lmc-releg/` (the banked cell-A serve
log, both TP workers; grep `LMCache initialized for role KVConnectorRole.WORKER`):

```
LMCache initialized for role KVConnectorRole.WORKER with version 0.5.6-NA,
vllm version 0.30.0, lmcache cache_engine metadata: LMCacheMetadata(model_name='/models/target',
world_size=2, local_world_size=2, worker_id=1, local_worker_id=1,
kv_dtype=torch.uint8, kv_shape=(11, 2, 1152, 1, 256), use_mla=False,
role='vllm', served_model_name='qwen4-35b-a3b-fp8', chunk_size=1152,
kv_layer_groups_manager=None, engine_id='arc-p40',
kv_connector_extra_config={'use_native': True, 'lmcache.extra_config':
{'mamba_pool_ratio': 2}})
```

Import-surface pin at `v0.5.6` (all present at the tag):
`lmcache/v1/cache_engine.py`, `lmcache/v1/internal_api_server/api_server.py`,
`lmcache/v1/offload_server/zmq_server.py`,
`lmcache/v1/lookup_client/lmcache_async_lookup_client.py`,
`lmcache/v1/gpu_connector/xpu_connectors.py`, `lmcache/v1/config_base.py`.
The HEAD-era restructure: commit `10dd1e6a` "Move InProcess-only
cache_engine, rpc_utils ZMQ helpers, protocol RemoteMetadata under
inprocess (#5979)".

## 2) The current canon — `docs/source/mp/hybrid_models.rst` (HEAD)

Object-group separation (REQUIRED for mamba hybrids):

> "At KV-cache registration LMCache can bucket a hybrid model's layers into
> **object groups** — the unit it stores and retrieves as one object. By
> default, each distinct cross-chunk attention window becomes its own object
> group: full-attention layers form one group, and each sliding-window size
> (mamba / GDN included) forms another."
>
> "For a **Mamba / linear-attention hybrid it is required** (see below): it
> gives the linear-attention layers their own cache objects so their
> recurrent state is stored and loaded independently of the full-attention
> layers."

The not-bit-exact caveat (the CHURNIDENT law):

> "Generation is **not bit-exact** between a cached and a fresh run: GDN
> backends do not support vLLM's batch-invariant mode. Validate with a
> **score-level** comparison (see Verifying Correctness), not a token-level
> diff."
>
> "The cached pages are **byte-opaque**, so content-aware features (CacheGen
> compression, CacheBlend) do not apply, and cache entries must not be shared
> across engines with different attention backends or kernel block sizes."

The chunk-negotiation law:

> "For a Mamba / GDN hybrid, vLLM forces **one** block size ``N`` across all
> KV cache groups, chosen large enough that an attention page is at least as
> big as a Mamba state page. [...] the LMCache server's ``--chunk-size`` is
> a minimum, and the connector resolves the smallest multiple of ``N`` that
> is at least that value (``N = 784`` resolves the default minimum of 256 to
> 784, while ``N = 544`` resolves it to 544)."

The unified-block-size table (rows quoted):
`Qwen/Qwen3.6-27B` 784 @1; `Qwen/Qwen3.8-27B` 784 @1;
`Qwen/Qwen3.5-0.8B` 544 @1; `Kimi-Linear-48B-A3B` 944 @2; `Kimi-K3` 768
@8; `GLM-5.3-Flash` 1152 @4.

The vLLM-side command law:

> "vLLM ``--mamba-cache-mode align --enable-prefix-caching`` — ``align`` is
> mandatory (GDN backends do not support the ``all`` mode)"

The mamba state reinterpretation:

> "their linear-attention layers keep a recurrent **state cache** (a
> convolution + SSM state). LMCache reinterprets that state as an opaque
> page at registration time, so prefix caching and KV reuse work end to end
> without any model-specific transfer code."

The compressed-idx class:

> "DeepSeek-V4-style **compressed / indexer caches are supported** — specs
> that declare slot compression (``compress_ratio > 1`` / ``tq_slot_size >
> 0``) are served by the compression path in ``lmcache.v1.common.kv_layer_groups``
> and are *not* rejected."

The validation procedure (the `hma_lm_eval` pattern):

> "Run an evaluation (e.g. ``lm_eval`` on ``gsm8k``) against vLLM + LMCache.
> [...] Reset *only* vLLM's local prefix cache [...] Re-run the same
> evaluation. vLLM now misses in its local cache, so the prefix KV is
> **retrieved** from LMCache. The score should match the first run."

The rejection law:

> "At registration the connector rejects only the group specs the transfer
> path cannot serve correctly [...] **Mamba groups in** ``none`` **mode**"

## 3) The era-matched integration — `lmcache/integration/vllm/kv_cache_groups.py` (v0.5.6)

The cachable-mamba + restore law:

> "Return whether the spec is a snapshotting Mamba/linear-attention spec.
> Align mode snapshots only the last block; all mode snapshots every block
> boundary. Either way a restore consumes only the last matched block's
> page, so both behave like a cross-chunk sliding window of one block."
> (`_is_cachable_mamba_spec`; checked "by class name ... so this module
> stays importable without vLLM"; cachable iff `MambaSpec` in `__mro__` and
> `mamba_cache_mode` in `("align", "all")`.)

The wrapper-aware per-layer walk (the r389 law):

> "per_layer_specs = getattr(spec, 'kv_cache_specs', None)
> for name in group.layer_names:
>     layer_spec = per_layer_specs[name] if per_layer_specs else spec"
> (`_resolve_per_layer_recurrent` — "Resolve whether each registered KV
> tensor holds recurrent state pages"; iterates vLLM groups, resolves each
> layer's spec through the `UniformTypeKVCacheSpecs` wrapper.)

The mixing refusal (the fail-loud canon):

> "ValueError: If the group mixes recurrent-state and attention layers (vLLM
> groups layers by KV cache spec, so a mix indicates inconsistent
> metadata)." (`_merge_layer_recurrent`)

The tokens law:

> "Attention blocks span ``block_size * dcp_size`` tokens under DCP [...];
> recurrent state is replicated, not sharded, and stays at ``block_size``.
> Scratch specs (see :func:`is_scratch_spec`) cover no tokens and yield
> ``0``." (`get_tokens_per_block`)

## 4) The group machinery — `lmcache/v1/kv_layer_groups.py` (v0.5.6)

The transfer identity:

> "The tuple that uniquely identifies a set of kernel-equivalent layers; one
> distinct identity becomes one LMCache KV group: ``(kv_size, num_heads,
> head_size, block_size, engine_group_idx, dtype, engine_kv_format)``.
> ``engine_group_idx`` is the engine group id (one paged-block address
> space): block IDs are only meaningful within one group, so layers from
> different groups must not share an LMCache group even if shape and dtype
> match. ``engine_kv_format`` keeps layouts that share an engine group from
> merging -- load-bearing when one ``engine_group_idx`` mixes layouts (a
> rank-5 K/V group alongside a rank-3 key-only indexer cache): this field is
> what splits them into separate kernel groups, each transferred with its
> own layout." (`KernelGroupIdentity`)

The sentinel:

> "Sentinel ``per_layer_engine_group_idx`` value: a KV tensor tagged with it
> is excluded from every LMCache group (used for cross-layer KV-sharing
> layers; see ``create_engine_group_infos_from_vllm``)." (`EXCLUDED_ENGINE_GROUP = -1`)

The recurrent-state flag:

> "Whether this group's pages hold recurrent state snapshots (Mamba/GDN)
> rather than per-token attention KV." (`KernelGroupInfo.recurrent_state`)

The object-group contract:

> "An object group contains one or more kernel groups whose KV caches will
> be stored in the same memory object. This will be useful for dealing with
> sliding window or mamba KV caches that needs a different prefix matching
> logic from the full attention KV caches." (`ObjectGroupInfo`)

The object bucket key (the PLE-vs-GDN bucketing):

> "Regular groups (``extra_tag == 0``) bucket by ``(recurrent, sw_chunks)``"
> (`_ObjectBucket`)

## 5) The design doc — `docs/design/integration/vllm/hybrid-kv-cache-groups.md` (HEAD)

The three-layer separation and the tensor-derived law:

> "**Engine KV cache group** — a group defined by the serving engine [...]
> Each is one distinct paged-block address space; block IDs are only
> meaningful within one group."
>
> "**`KVLayerGroupInfo`** (runtime, server-only): layer indices,
> `PageBufferShapeDesc`, dtype, `tokens_per_block` / `slots_per_block`,
> `slots_per_chunk`, `engine_group_idx`. Derived from real tensors — never
> the API contract."

The per-group quantities law:

> "There is no single 'engine block size'. Each group has two per-group
> quantities [...] `tokens_per_block` — logical tokens [...] `slots_per_block`
> — physical slots in one paged chunk, detected from the registered tensors
> at registration time (the batch-size dimension, `shape_desc.bs`)."
>
> "The scheduler-side connector does all accounting (hit counts,
> store/retrieve ranges) in *tokens* — the only unit shared by every group."
>
> "The LMCache chunk size must be a multiple of every group's
> `tokens_per_block` (validated at connector init and registration)."

The per-layout detection (the idx class):

> "Detection is per *layout*, not per engine group: a single engine group
> can contain layers whose registered KV tensors have different shapes — for
> example a 5-D key+value cache (`[NB, 2, BS, NH, HS]`, `kv_size=2`)
> alongside a 3-D key-only cache (`[NB, BS, HS]`, `kv_size=1`) in one
> `UniformTypeKVCacheSpecs` group — so each distinct layout within a group
> is detected and reported separately."

Cross-layer KV sharing (the gemma-4 law):

> "Some models (e.g. `google/gemma-4-E4B-it`) reuse one layer's KV cache
> for another (`kv_caches[layer] = kv_caches[target]`). vLLM lists only
> cache-*owning* layers in `kv_cache_groups`; a sharing layer is absent
> from every group's `layer_names`. Such a layer's KV physically lives in
> its target owner's blocks, so storing/retrieving the owner already covers
> it. Registration therefore tags unlisted layers with
> `EXCLUDED_ENGINE_GROUP` [...] (Placing them in a group would duplicate
> work and, when their block size differs from the group they default into,
> corrupt the per-group block-id counts.)"

The scratch-ring law (the qwen3.8 QSA ring):

> "A scratch group is an engine group whose spec vLLM marks
> `prefix_cacheable = False` [...] Every sparse-attention layer keeps one
> ring tensor, vLLM puts them in one engine group, and the group holds one
> block per request for the request's lifetime [...] The instances LMCache
> has validated are per-request rings. [...] Qwen3.8-Flash-Next's QSA
> compressor ring (`CircularBufferSpec`)."
>
> "LMCache treats a scratch group as covering no tokens. [...] registration
> skips format discovery for the group's layers and forms no info or kernel
> group for them, so a ring layout the transfer kernels cannot serve never
> fails registration."

The per-model block-size example:

> "Hybrid models mix values freely (`google/gemma-4-E4B-it`: sliding-window
> groups 32, full-attention groups 16; DeepSeek-V4-Flash: 256/64/8/4)."

## 6) The config canon — `lmcache/v1/config.py` (v0.5.6)

The env law:

> `env_name = f"LMCACHE_{attr_name.upper()}"` (the
> `update_config_with_env`-class helper, line 1003) and
> `config_file_env_var="LMCACHE_CONFIG_FILE"` (line 1094).

The fields our knobs map to (`_CONFIG_DEFINITIONS`):

```
"chunk_size": {"type": int, "default": 256, "env_converter": int},
"local_cpu": {"type": bool, "default": True, "env_converter": _to_bool},
"max_local_cpu_size": {"type": float, "default": 5.0, "env_converter": float},
"save_decode_cache": {"type": bool, "default": False, "env_converter": _to_bool},
```

## 7) The v1 sibling and the adapter env — `lmcache/integration/vllm/vllm_v1_adapter.py` (v0.5.6)

- Length: 1,945 lines. Mentions of mamba/Mamba/recurrent/kv_layer_groups/
  hybrid: ZERO (grep count 0) — the era-matched v1 in-process adapter has no
  hybrid support; upstream's hybrid machinery is on the MP path
  (`lmcache_mp_connector.py`: 26 mamba/recurrent mentions).
- The FORCE_SKIP_SAVE env, byte-identical across the kit and upstream:
  - upstream line 573: `self.force_skip_save = bool(os.environ.get("LMCACHE_FORCE_SKIP_SAVE", False))`
  - kit line 2507: `self.force_skip_save = bool(os.environ.get("LMCACHE_FORCE_SKIP_SAVE", False))`

## 8) The deprecated flat metadata — `lmcache/v1/metadata.py` (v0.5.6)

> `kv_dtype: torch.dtype` — "(Deprecated) Will be replaced by
> kv_layer_groups_manager in the future"
> `kv_shape: tuple[int, int, int, int, int]` — "(Deprecated) Will be
> replaced by kv_layer_groups_manager in the future"

## 9) The fork-side process-env census (our bank)

Source: `results/2026-12-09-p77-r394c-lmc-releg/process_env_cellA.txt` (the
r394c cell-A 4-process environ census): `LMCACHE_LOCAL_CPU=True`,
`LMCACHE_CHUNK_SIZE=1024`, `LMCACHE_LOG_LEVEL=INFO`,
`LMCACHE_MAX_LOCAL_CPU_SIZE=16` — the live posture the E-section table
audits. Cell B: zero `LMCACHE_*` lines (the A/B axis is LMC only).

## 10) The latest-upstream census — commits at HEAD (K-section sources)

`e60c890123dc7b6f81d1a021c9fdd309d204b5e4` (Dec 7, 2026)
"[Fix][MP] Store detached Mamba checkpoints at full-chunk boundaries (#7215)",
`lmcache/integration/vllm/lmcache_mp_connector.py` (+123/-50):

> "# A request preempted after a boundary-state store may store nothing
> after it resumes. Its boundary-state blocks stay pinned until it is
> reported in finished_sending, so it still delays."
>
> "if (group not in self._boundary_state_groups
>        or not r_meta.op.start < boundary <= r_meta.op.end
>        or boundary % lmcache_tokens_per_chunk
>        or not block_id):
>     continue
> span = self._group_tokens_per_block[group]
> index = (boundary - r_meta.op.start) // span - 1
> if r_meta.op.block_ids[group][index] != block_id:
>     r_meta.op.block_ids[group][index] = block_id
>     used_blocks.append(block_id)"
>
> "def _pin_boundary_state_blocks(self, request_id, block_ids):
>     if block_ids and (pool := self._gpu_block_pool) is not None:
>         pool.touch([pool.blocks[block_id] for block_id in block_ids])"

`d92a1b410fbb84aa6323b52853e8db22c47e0c57` (Dec 8, 2026)
"[CI][XPU] Verify KV retrieval after LMCache restart (#7186)",
`.buildkite/k3_tests/xpu/multiprocess/pipeline.yml`:

> "# On XPU, full and cached prefill can choose different greedy tokens.
> RR_COMPARE_COMPLETIONS: \"0\""

`cf5f3930` (HEAD) "[Bugfix][MP][SGLang] Register QSA indexer and quantized
MHA scale buffers in SGLangUnifiedKVAdapter (#7227)" — the register-census
class of the QSA idx tier + the quantized-MHA scale buffers (the fork's
descale-records class).

`5fe79f86` (Dec 7, 2026) "[Client] Ship the old import paths vLLM's
in-tree connector needs (#7155)" — the v1/old-path survival commitment
(relevant to I.1's reopen conditions).

Direction signals: `e5410350` (Rust raw-block phase 0 contract freeze) +
`f7cc6f92` (phase 1a); `bb3d7b6e` (vLLM in CUDA unit tests + the Mamba
connector UT fix); `59654782` (opt-in bounded SWA replay, DeepSeek-V4);
`5795cd4e` + `bec40ea9` (unfull-chunk hash + direct copy).

## 11) The mamba engine-side alignment — the fork's own files (L-section sources)

`vllm_gaudi/xpu/patches/mamba_hybrid_snap_glue.py` (p41c, the r31
re-anchor), header quotes:

> "p41c PROBLEM (r31, 2026-10-28): p41's v136 snap lives in the carry
> branch of vllm.v1.worker.mamba_utils.preprocess_mamba — and under our
> product posture (MTP k4 + hybrid GDN + mamba_cache_mode=align, vllm
> 0.30) that function NEVER RUNS. r31 probe evidence
> (results/2026-10-28-p3-r31): 0 ppm calls across a 5-face x 4-request
> ladder (prefill AND decode), while [r31probe mh.preprocess_state#N] /
> prepare_attn / postprocess_state fire every step in both TP workers.
> 0.30 runs the mamba state machinery through the model-states V2 path
> (MambaHybridModelState): the carries are issued by the fused pre-copy
> kernel launched inside preprocess_state (mamba_hybrid.py:212), so there
> is no host carry branch anywhere in mamba_utils."
>
> "for each row at an EXACT chunk-end boundary (ncc % bs == 0 — r31 root
> cause #2: a boundary crossed mid-chunk never materializes in the block
> table; the pre-copy carries bt[src] -> bt[dst] directly, skipping the
> crossed column, and the postprocess migration only fires on
> chunk-end-aligned boundaries, so bt[ncc//bs - 1] is a stale/foreign
> page for mid-chunk crossings — banking it poisoned every warm resume;
> probe-proven 2026-10-29: ncc 7168 -> 8192 with no 8064 step, snap B=8064
> stored a page no write ever touched), D2H-freeze B = ncc into the
> registry"

`vllm_gaudi/xpu/patches/mamba_lmcache_glue.py` (p41), the null-table law:

> "Align mode nulls every non-running boundary block, so a historical
> boundary state only exists between the copy that materializes it and
> the next nulling pass -- the adapter's store can never read it back from
> the pool (the null-table law). Snapshot the boundary bytes (one page per
> mamba layer, every group) when a carry proves they are final;
> wait_for_save consumes the registry to bank REAL boundary states into
> the mamba LMCache engine."

`vllm_gaudi/v1/engine/core_patch.py` (`[gaudi_reconfigure]`), the
engine-side repair block (lines 163-216):

> "Granite hybrid switch path can arrive with mamba_cache_mode=none and
> no padded Mamba page size, which later makes KV page-size unification
> [fail] ... mamba_mode ... 'none' -> cache_config.mamba_cache_mode =
> 'align' ... mamba_bs is None or mamba_bs == 0 or (... mamba_bs ==
> max_model_len) -> cache_config.mamba_block_size =
> cache_config.block_size ... cache_config.mamba_page_size_padded =
> raw_mamba_page [a MambaSpec built from
> get_mamba_state_shape_from_config/get_mamba_state_dtype_from_config]"

`vllm_gaudi/xpu/patches/lmcache_hma_connector.py` (p41b/p42), the HMA
refusal cure + the lookup guards:

> "DEFECT 1 — HMA refusal. With the hybrid model under HMA (the certified
> posture ...), the upstream-0.30 factory
> (vllm/distributed/kv_transfer/kv_connector/factory.py:53-59) hard-refuses
> the connector at initialize_from_config ('does not support HMA but HMA
> is [enabled]')"
>
> "DEFAULT FLIPPED 4096→0 (r31 disposition, 2026-10-28): ... with p40d
> (torch-baseline KV transfer → real attn stores) + p41c (live-site
> boundary snaps → real joint loads) the same residual<=4096 faces now
> claim real bytes (the 8192 gate face: APC 7168, joint 8064 — residual
> 1024 would elide and FORFEIT the load), so the guard only remains as an
> explicit opt-in"

## 12) The XPU platform doc (M-section source)

`docs/source/platform/devices/xpu/index.rst` (HEAD):

> "LMCache supports vLLM on Intel XPU devices. The multiprocess XPU path
> ships KV tensors to the LMCache server through PyTorch storage IPC
> (UntypedStorage._share_device_ / _new_shared_device) together with
> torch.xpu.Event interprocess handles. The handle path is opt-in and
> fail-closed; set this variable in both the vLLM worker and the LMCache
> server environments: export LMCACHE_XPU_HANDLE_TRANSFER=1"
>
> "SYCL IPC on Level Zero imports the worker's allocation with
> pidfd_getfd(2), which the kernel gates on ptrace access. Both processes
> must therefore run as the same user on one Linux host (5.6 or newer) in
> the same PID namespace. Under the default Yama ptrace_scope=1 the worker
> must nominate the server as its permitted tracer ... Level Zero drivers
> from NEO 25.35 do this themselves: ... the driver calls
> prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY)"

## 13) The recipe canon — the three recipes read in full (K/J-section sources)

`docs/source/recipes/qwen3_5.rst`: the Qwen3.5/3.6/3.8 series validated
(Qwen3.8-27B @ N=784, 1 GPU); `--mamba-cache-mode align` required ("GDN
does not support the all mode"); object-group separation required; the
`max_num_seqs exceeds available Mamba cache blocks` guidance; CacheBlend
NOT supported (byte-opaque); the CI gate is `hma_lm_eval_qwen3_5` gsm8k
store-vs-retrieve (score-level); text-only validation for the VL
checkpoints.

`docs/source/recipes/qwen3_8_flash_next.rst`: architecture
`Qwen4ExpForConditionalGeneration` (one full-attention layer every four);
N=400 @ 8 GPUs; "QSA scratch state is not cached. The per-request QSA
compressor ring (CircularBufferSpec) is marked non-prefix-cacheable by
vLLM and is skipped by LMCache end to end, so it is recomputed rather
than restored. It shows up as a 0 entry in the connector's logged
group_tokens_per_block, which is expected."; "MTP (speculative decoding)
support ... Not yet validated with LMCache."; "Generation is not
guaranteed bit-exact between a cached and a fresh run ... treat
score-level equivalence as the contract."

`docs/source/recipes/gemma4.rst`: validated 31B/12B/E4B @ TP2/TP1; the
MTP assistant-checkpoint support (draft-layer KV stored/retrieved
together, "no extra LMCache flags are required") with the
`--attention-backend TRITON_ATTN` requirement under MTP; the gsm8k
store-vs-retrieve validation (exact score match under
VLLM_BATCH_INVARIANT=1, acceptance unchanged 0.911 vs 0.910; cold-vs-warm
TTFT 3.7x on 31B); the heterogeneous-block-size caveat (sliding 256-dim
heads block 32, full 512-dim heads block 16); and the cross-layer
sharing caveat: "google/gemma-4-E4B-it reuses some layers' KV caches
across layers. LMCache stores the cache-owning layers only; the sharing
layers' KV lives in the same blocks and is restored automatically."
