# R389+R390 VERDICT — GREEN (the P7.7b kit repair: both r388b-located defects fixed)

**Class**: the code-repair increment — the two located defects from the
r388b root-issue survey (`results/2026-12-08-p77-r388b-idxsurvey/`)
implemented in the fork kit
`vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py` (**+619 / -2** vs
HEAD `60fa0592`; the full diff is banked as
`r389_r390_kit_repair.diff`, 729 diff lines). NO GPU, NO serve, NO rig
contact (W14 untouched throughout — no ssh this increment; a local
code-repair leg). Every design input is a banked byte: the r388b survey
bank (the wheel's `iter_layer_specs()` convention :1278-1287, the
`MLAAttentionSpec` subclass fact :646, the register names, the upstream
adapter census) + the r387 survey bank (`qsa_cache_full.txt` — the
`QSACompressedKeyCache` -> `MLAAttentionSpec(tokens_per_state=
compress_ratio)` publication, the `[blocks, 1, states, width]` bind law,
the `CircularBufferSpec` ring). The owner's locate-and-fix directive
discharges BOTH located defects: **r389** the wrapper-blind group
classification walk, **r390** the attn+mamba-only store/retrieve set.

## THE R389 REPAIR — the wrapper-blind walk healed (per-layer classification)

The 0.30 hybrid-manager assembly wraps each group's spec in
`UniformTypeKVCacheSpecs` (a frozen dataclass holding the per-layer
`kv_cache_specs` dict), so the kit's raw `isinstance(spec, ...)`
chain matched NOTHING on qwen4 (the r388 death: `attn_names=[]`,
`_mamba_group_idx=None`, the dense-form metadata fallback, the p628
uniform-row gate walking every raw tensor -> the five-width raise
`[128, 140, 512, 196608, 573440]`).

The repaired walk (`__init__`, :1614-1743):

- **The `UniformTypeKVCacheSpecs` branch comes FIRST** (:1618) and
  iterates `spec.kv_cache_specs.items()` — the wheel's own
  `iter_layer_specs()` convention ("so callers do not have to
  special-case the wrapper", the banked :1278-1287 bytes).
- **Per-layer classification, three classes + skip**:
  - `MambaSpec` (:1631) -> the existing mamba bookkeeping (the
    differing-geometry `ValueError`, GDN + PLE publishing the identical
    padded geometry via the r387-banked max->pad->inject chain);
  - **`MLAAttentionSpec` with `tokens_per_state > 1` (:1653) -> THE
    IDX THIRD CLASS** — classified **BEFORE** the Full/Sliding branch
    because `MLAAttentionSpec` **SUBCLASSES `FullAttentionSpec`**
    (banked :646): on the wrong order the 128-wide idx rows join
    `_attn_layer_names` and the p628 uniform-row gate refires on the
    width mismatch — the exact r388 failure mode *via the corrected
    walk*. Cross-layer geometry uniformity enforced at classification
    (`(block_size, head_size, tokens_per_state, dtype)` captured once,
    a diverging layer raises);
  - `FullAttentionSpec` / `SlidingWindowSpec` (:1683) -> attn names +
    the turboquant capture (the p614 spec-geometry law);
  - **Anything else — `CircularBufferSpec` (the raw-key ring) and
    other state buckets — SKIPPED** (:1699): never a store participant
    (`prefix_cacheable` False — the r388b ring-safe-by-construction
    answer).
- **Group bookkeeping per group** via `group_fa`/`group_mamba` flags
  (fa_group_ids/mamba_group_ids :1702-1705) — a group contributes to
  the manager sets by its OWN layers' classes, not by a wrapper-level
  guess.
- **The plain-spec chains kept VERBATIM below** (:1706 `elif
  isinstance(spec, MambaSpec)`, :1723 `elif isinstance(spec,
  (FullAttentionSpec, SlidingWindowSpec))`) — the dense lane's
  certified ARC_LMC path byte-preserved (the dense lane's groups carry
  PLAIN spec objects — proven by the cert32 lmc boot records: hybrid
  mode 17/48, `kv_shape (17,2,1600,1,272)`).

## THE R390 REPAIR — the compressed idx cache joins the store/retrieve set (the third cache class)

The r388b ANSWER implemented end-to-end: no tolerance mechanism exists,
externally hit tokens are never re-processed so idx states cannot be
re-derived, and the unloaded external region holds unzeroed freed-block
residue (the scheduler exempts the async-load range from pool zeroing)
— residue can win topk slots over valid rows: silent quality
corruption, never a NaN, invisible to every fp8/mx NaN gate.

1. **`QSAIdxPageConnector`** (:1108) — the block-granular connector:
   one engine chunk == one attention block (the align law, asserted at
   construction with `chunk_size == block_size`, `block_size %
   compress_ratio == 0`, `payload % chunk_size == 0`); block ids
   derived from the attention slot mapping the adapter already hands
   the paths (`slots // block_size`, :1203) — the index-share law (the
   QSA pages are packed beside the main KV pages within each block, so
   ONE block-id space, no per-chunk page table — unlike the mamba
   groups); a `unique_consecutive` straddle check (:1205) fails loud if
   the alignment law ever breaks (every later gather/scatter would
   address wrong rows). `get_shape` = the mamba-connector MemoryObj form
   `[1, 1, num_tokens, bytes_per_token]` uint8, one chunk = every idx
   layer's whole-block rows, layer-major then block-major. The
   registered-tensor shape law enforced at
   `initialize_kvcaches_ptr` (:1180-1193): `[blocks, 1, states,
   width]` with `element_size * width == row_bytes` — the QSA bind form,
   fail at boot, never at store time.
2. **`_init_qsa_idx_engine`** (:1386) — the mamba-pattern dedicated
   engine: name `f"{ENGINE_NAME}-qsa_idx"`, CPU-only
   (`local_disk=None`, `max_local_disk_size=0`), SYNC flavor
   (`enable_async_loading=False` — the load path is the fork's
   no-forward handshake); the CPU pool sized down from the attn
   engine's pool by `attn_chunk_bytes // idx_chunk_bytes` **FLOORED**
   (:1429 — the divisor <= the true byte ratio keeps the idx horizon >=
   the attn horizon, so joint hits stay bounded by the attn engine,
   the lookup authority), overridable via the `qsa_idx_pool_ratio`
   extra-config knob (the `mamba_pool_ratio` precedent); the pool
   scale-down census line (:1432); `kv_shape = (1, 1, chunk_size,
   payload // chunk_size, 1)` uint8; the builder wires it in the worker
   branch after the mamba build (:1914, the attn engine's own
   `kv_shape x kv_dtype.element_size()` supplies `attn_chunk_bytes` —
   a dtype without `element_size` raises, never a silent 0).
3. **The register** (:2409-2506, inside the hybrid block after the
   mamba pool view): the missing-idx raise, the attn-view requirement,
   the **structural law** (measured states axis == `block_size //
   tokens_per_state` and width == the spec's `head_size` — a mismatch
   means the view is NOT the pool-block form the QSA slot law
   addresses, e.g. a kernel-block subdivision; raise at boot), the
   **dtype-true row-bytes override** (the v136b mamba law: under the
   fp8-idx posture the spec's bf16 row bytes lie — the measured
   element size re-points `row_bytes`, `bytes_per_token` and
   `metadata.kv_shape` BEFORE `post_init`, with its own census line),
   the **index-share law** (idx pool blocks == attn pool view blocks,
   :2486 — one block-id space or every derived id addresses the wrong
   block), then `post_init(kvcaches=idx_tensors)` +
   `initialize_kvcaches_ptr`. The **register-tail vacuity guard**
   (:2525): an idx engine built but its tensors never wired raises at
   boot — the exact silent-no-op class r388b located (every store/load
   site would no-op while the logs looked alive).
4. **The store set — BOTH paths**:
   - **The lag path (the certified chain)**: `_lag` gates on
     `kv_role == "kv_both"` (the DEFAULT role) + `LMC_STORE_LAG != 0`
     (default 1) — so the one-step-lag pending-capture + flush replay
     IS the chain every qwen4 boot takes. The idx rows join in
     **lockstep**: the `"i"` tuple captured alongside the `"a"` tuple
     (:3464-3483, same token range, same mask, same slot mapping), and
     the flush replays **mamba -> idx -> attn** (:3725-3751) with the
     **failure-propagation consistency laws**: a mamba failure
     (already, pre-existing) drops the request from everything; an idx
     failure adds the request to `idx_failed` and the attn replay skips
     it (:3774 `rid in failed or rid in idx_failed`) — **no attn row is
     ever banked without its idx row** (the attn-hit-implies-idx-hit
     invariant; the alternative failure mode is a request-time load
     death when the missing idx row surfaces at retrieve).
   - **The immediate path** (non-lag, guarded regardless): the idx
     store **BEFORE** the attn store (:3496-3504) — a store failure
     stays at store time with the miss clean (nothing banked, later
     lookups recompute) instead of a request-time death; no
     `transfer_spec` (the idx engine is not a disagg participant).
5. **The retrieve set** (:2679-2717): the idx retrieve rides the same
   `tokens[:lmcache_cached_tokens]` / `token_mask` / `slot_mapping`
   under `_lmc_lock_guard()`; the **equality check** (idx retrieved ==
   attn retrieved tokens, :2697) raises the lockstep-invariant
   RuntimeError at request time if the store-side consistency ever
   broke. No idx lookup pair: the attn engine is the lookup authority
   (the pool-ratio floor makes an attn hit imply an idx hit — the
   lookup pin set stays on the attn engine).
6. **THE LOAD-EVENT INSTRUMENT** (:2705-2717) — the non-vacuity proof:
   `logger.info("LMCache load event: req=%s attn=%d idx=%d tokens")`
   fires ONLY when rows actually landed. lmcache 0.5.6 logs STORE
   events but has NO INFO-level retrieval event, and the r388b
   dense-lane vacuity proof showed the r249-class `'etriev'` gate
   pattern-collides with the `Creating-LMCacheEngine` config dumps —
   **ZERO actual LMC retrievals have ever fired on ANY lane and the
   old gate form could not see it**. This line is the re-leg's
   churn-cell instrument.

## THE LAG-PATH LAW — the self-caught design error (honestly recorded)

The first draft of the r390 store-side change raised a guard on the
`_lag` path as "out of scope" — but `_lag` gates on
`kv_role == "kv_both"`, which is the DEFAULT role, so the lag path IS
the certified chain and the guard would have killed **every qwen4
boot**. Caught in pre-ship review (the diff read), never shipped; the
shipped design is the lockstep `"i"`-tuple capture + the ordered flush
replay above. Recorded per the honest-defect convention.

## THE PRESERVATION PROOF — the dense lane byte-identical

- Plain groups take the old chains VERBATIM below the wrapper branch —
  the dense lane's groups carry plain spec objects (the cert32 lmc
  boot record: hybrid 17/48, `kv_shape (17,2,1600,1,272)`).
- `_idx_layer_names == []` on dense -> no idx engine is ever built, and
  **every** new site (the engine build :1914, the register :2416, the
  vacuity guard :2525 — explicitly no-ops when the engine is None, the
  lag capture :3464, the immediate store :3496, the flush replay :3732,
  the retrieve :2686) gates on the engine/tensors existing.
- The only dense-visible deltas: two import names inside the
  `has_mamba_layers` block (never entered on dense) + the additive
  load-event INFO line, which fires only on real loads — the very
  instrument the dense lane itself lacked.

## GATES (the instrument record, `instruments.txt`)

- `py_compile` — OK.
- `ruff` finding set vs the HEAD baseline (the pre-edit file, `git
  show HEAD:`): 10 baseline findings -> 12, the delta = **exactly 2 new
  F821s** at :1214/:1231 — the `"MemoryObj"` quoted-annotation forward
  refs in `QSAIdxPageConnector.from_gpu`/`to_gpu`, **pattern-identical
  to the mamba connector's own established idiom** (:1012/:1027,
  pre-existing; ruff cannot see the string-annotation convention).
  Zero other class deltas (E501 1/1, F841 1/1, SIM102 1/1, SIM108 2/2,
  UP031 2/2). The one genuinely new UP031 found in the first pass (the
  register-tail guard's percent format) was FIXED to the kit's f-string
  idiom before this bank.
- **The structure probe** (banked as the as-run output in
  `instruments.txt`, the probe itself as
  `r389_r390_structure_probe.py`): the connector's method census (8
  methods), the walk isinstance sequence in LINE order
  `['UniformTypeKVCacheSpecs', 'MambaSpec', 'MLAAttentionSpec',
  'FullAttentionSpec', 'SlidingWindowSpec', 'MambaSpec',
  'FullAttentionSpec', 'SlidingWindowSpec']` — the wrapper branch first,
  the MLA-compressed class before every Full/Sliding classification
  (the subclass trap), the plain chains after; all nine r390
  instruments + guards on disk count=1 (the load-event line, the
  vacuity guard, the retrieve equality raise, the dedicated engine
  name, the register census, the walk census, the `"i"`-tuple capture,
  the flush consistency law, the pool-scale census); the plain-chain
  byte forms preserved. PROBE_GREEN.
- The full 729-line diff read end-to-end before banking.

## THE RE-LEG DESIGN (named BEFORE the run — the telemetry law)

The repair ships in a **NEW image build** (the improvement-convergence
law — the UNCHANGED-p74i pin is r388's record; the kit fix rides the
build). The capture points:

1. **The walk census line**: `LMCache compressed idx layers: N (third
   cache class; block=1152 head=128 tokens_per_state=4 dtype=...)` —
   expected 10 idx layers, block 1152 (the padded page), width 128,
   compress_ratio 4, states_per_block 288.
2. **The hybrid-mode line**: attn=10 mamba=30 (the r387 census) — NOT
   the r388 dense fallback (attn_names=[]).
3. **The register census**: `QSA idx register: 10 tensors (blocks=N,
   states_per_block=288, width=128, row_bytes=256)` (row_bytes 128
   under the fp8-idx posture via the dtype-true override) + the p628
   uniform-row gate PASSING (512/256 attn rows only).
4. **The store events**: lmcache's own STORE lines + the flush replay
   order (mamba -> idx -> attn) in the banked runner log.
5. **THE CHURN-CELL GATE** (the r388b design, the non-vacuous
   LMC-only load proof): pass 1 a long prompt (store events fire);
   CHURN: fill the pool until the probe's blocks evict from the native
   GPU prefix cache (the LMC CPU store, 16 GiB LRU, survives); pass 2 —
   local hit 0, external full, **THE LOAD FIRES**: capture the
   load-event line (the FIRST actual LMC retrieval on any lane), the
   eviction proof (the native-hit counters), the LMC-served
   byte-identity vs the native-path record, the acceptance windows in
   the r383 band (the r384 determinism law).
6. **The repaired gate forms**: the KVTC dict-form grep fixed to the
   args echo's OBJECT form (`KVTransferConfig(kv_connector=...`), the
   KVTIB test-line closing-`]` defect — the r388-recorded instrument
   repairs.
7. **Hygiene + the environ census**: zero oom/kernel-fault lines, the
   champion env posture UNCHANGED (the r370-established fp8 main-KV +
   the r372-established fp8 idx + the PLE 15 GiB tier + mamba align +
   the r386 graph posture), `ARC_LMC=1` + the 10-var LMCACHE_* chain.

A cross-restart variant stays OUT of scope (the local_cpu-only store
dies with the process — a future lane).

## NEXT

The NEW image build carrying the repaired kit -> the re-leg with the
churn-cell gate + the repaired KVTC/KVTIB forms -> the multimodal +
compile-lane rungs -> P7.8 the faces battery -> P7.9 cert (the WIDENED
all-models precondition) -> P7.10 the docs-currency final phase (the
LAST phase).
