# R388B VERDICT — GREEN (the P7.7b idx-cache root-issue survey, the r389 pre-derivation)

**Class**: the read-only research leg answering the r388 VERDICT's open
question — whether the QSA idx cache must join the kit's store/retrieve set
before the r389 repair + re-leg. NO GPU, NO serve, NO engine boot, W14
untouched (the r382/r385/r387 class); every capture is a docker-run cat/grep
over the pinned p74i wheel (`sha256:d0d649933f5c...`), ZERO python
execution (the r379 law). The honest two-run record: **run 1 RED
GATE_FAIL=2** — both INSTRUMENT-location defects, preserved verbatim in
`run1_red/` (55 files): `def initialize_kv_caches` is not the 0.30 runner
symbol (the r387-proven path is `vllm/v1/worker/gpu/`, located by
`create_kv_cache_views`), and the scheduler symbol is
`num_external_computed_tokens` (allocate_slots's parameter), not
`num_external_tokens` (the connector-protocol name) — run 1's SUBSTANCE
was all banked and HELD; **run 2 GREEN R388B_GATE_FAIL=0** (the r385b/r387b
follow-up class). Both as-run tools banked byte-exact
(`r388b_idx_survey_run.sh` md5 `dcfe7385efef7c5bd7c4ba7f2e612cf4`,
`r388b_followup_run.sh` md5 `944e772a08f69df211d98c94ff241a26`); the two
tarballs md5-verified both sides in SEPARATE ssh calls (run 1
`c55f2e2e8c06bbc1ab117c82b401d82c`, run 2
`cb69bace6e8105bf1ec9775dbb0d5977`).

## THE ANSWER: the compressed cache MUST join the store/retrieve set

No tolerance mechanism exists. Every link of the chain is a banked wheel
byte or a banked dense-lane byte:

1. **The two idx caches** (banked `qsa_cache_full.txt`, the r387 bank +
   run-1 Q6): the ring (`QSAKeyStateCache` -> `CircularBufferSpec`,
   capacity = compress_ratio * cdiv(compress_ratio + num_spec_tokens,
   compress_ratio) = **8 tokens/block on qwen4**, storage width 140 = key
   128 + 12 bf16 MRoPE tail) and the compressed search index
   (`QSACompressedKeyCache` -> `MLAAttentionSpec` with
   `tokens_per_state = compress_ratio = 4`, width **128**). Register
   names: `{indexer_prefix}.raw_key_cache` / `{indexer_prefix}.
   compressed_key_cache` (run-1 Q6, `index_qk_proj`-prefixed). The r388
   five-width set decodes fully: 128 = compressed rows, 140 = ring rows,
   512 = main attn k+v (2 x head 256), 196608/573440 = GDN/PLE states.
2. **The search reads the COMPRESSED cache over the FULL history** (the
   r388 chain, re-proven): `visible_blocks = min((pos+1)//4,
   seq_len//4)` spans the hit region; the score kernel masks by page-table
   validity only, `score += max(dot, 0)`.
3. **The kit's store set excludes idx by construction** — and so does
   UPSTREAM: run-1 Q12 + the run-2 register body prove the upstream
   lmcache adapter (`lmcache/integration/vllm/vllm_v1_adapter.py:1047-1099,
   :1462-1536`) carries the IDENTICAL walk (bare `isinstance(spec,
   MambaSpec)` / `(FullAttentionSpec, SlidingWindowSpec)` ->
   `_attn_layer_names`; the store = attn rows + the mamba pool view). The
   wrapper-blind classification AND the idx-absent store set are both
   UPSTREAM-INHERITED; the fork kit is upstream-faithful. The wheel itself
   documents the bug class: `is_full_attention_spec()` (kv_cache_interface
   :1290-1304) — "a bare isinstance check misses groups that carry the
   wrapper" — and ships the fix pattern (`iter_layer_specs` :1278-1287,
   `get_kv_cache_spec_kind` :1307+).
4. **The native prefix cache covers the compressed rows**
   (run-2 Q8): `KVCacheSpec.prefix_cacheable` defaults **True**; only
   `CircularBufferSpec` (:896), `KpoolTailSpec` (:988), and the HiSparse
   specs override False. `UniformTypeKVCacheSpecs.prefix_cacheable`
   delegates per-layer (:1196-1197). The wheel's alignment law
   (kv_cache_utils :768-789, re-banked r387) collects
   `tokens_per_state > 1` alignments from prefix_cacheable specs — the
   compressed rows ARE native hash participants; `cache_full_blocks`
   retains content in `cached_block_hash_to_block` (run-1 Q3) — a
   same-process native hit hands the SAME block ids back: attn +
   compressed + mamba restored intact.
5. **THE DENSE-LANE VACUITY (measured from banked bytes — the survey's
   second deliverable)**: the r249-class retrieval-count gates were
   defeated TWICE-OVER. First, the pattern collision: every banked
   "retrieval" line is a CONFIG-DUMP substring — cert32 lmc (r301):
   `retrieve_before=4 retrieve_after=4`, all four lines are
   `'retrieve_locations': None` / `'min_retrieve_tokens': 1024` inside the
   Creating-LMCacheEngine config dumps; r30: `grep -ic etriev` = 4, all
   four config dumps — **ZERO actual LMC retrievals ever fired on the
   dense lane** (store_lines=168: the store path ran and is real). The
   aa1/aa2 re-hit byte-identity (identical md5s) and r30's 5/5 hold
   exactly as recorded — but they prove the NATIVE path's correctness, not
   the LMC load path's. Second, the wheel makes that inevitable:
   **the scheduler's preemption law** (run-1 Q2, scheduler.py :931-972) —
   the local native hit is computed first, then the connector's
   `get_num_new_matched_tokens(request, block_aligned_local)`; when the
   remote hit does NOT exceed the local one the scheduler keeps the local
   tail and sets `num_external_computed_tokens = 0`, `load_kv_async =
   False` — "loads nothing external". Same-process re-hits with blocks
   resident can NEVER fire an LMC load. r30's own summary recorded the
   missing cell honestly ("churn: oldest seed evicted -> N/A — no
   eviction pressure"). **The dense lane's certified lmc lane stands as
   recorded — boot, register, store, native-path correctness — but the
   LMC LOAD path is untested on EVERY lane, and the idx-absence question
   was never put to the test anywhere.**
6. **When a load DOES fire** (external > local: cross-restart or
   post-eviction): the external region's GPU blocks are freshly
   allocated for EVERY group (run-1 Q2/Q3: allocate_slots's
   `num_external_computed_tokens` parameter; the simple_kv_offload
   reference `gpu_ext_start = num_computed_tokens // g_block_size`,
   leading-N per group; `num_external_tokens % hash_block_size == 0`
   asserted). The kit fills attn + mamba only. The compressed idx rows
   for the region hold **ARBITRARY FREED-BLOCK RESIDUE, UNZEROED**: the
   wheel's zeroing law (run-2 Q9: `needs_kv_cache_zeroing =
   has_mamba_layers or has_mixed_precision_kv_cache` — True on qwen4 and
   the dense lane; `_zero_kv_blocks_kernel` in worker/utils.py, "across
   all segments") would zero newly-allocated blocks — but the scheduler
   EXEMPTS the async-load range (:1229-1238: "Skip zeroing of the blocks
   the async load will [fill]"), positionally across all groups. The
   load fills attn+mamba; nobody fills or zeroes the idx groups' blocks
   for the range. Residue rows carry arbitrary scores; `max(dot, 0)`
   clips at zero but real residue produces real positive scores — they
   can WIN topk slots over valid rows. The QSA attention then gathers
   VALID main-KV rows at WRONGLY-SELECTED positions: **silent quality
   corruption — never NaN, never a crash, exactly the insidious class**
   (the fp8/mx lanes' NaN gates cannot catch it; only the LMC-served
   byte-identity gate can).
7. **The ring is safe by construction — and NOT stored**: prefix_cacheable
   False (never a native participant); the alignment law (:782-803 +
   the external manager's hash-block assert) forces every native AND
   external hit boundary onto compress_ratio boundaries — the boundary
   group starts fresh, its ring rows are written by the re-hit's own
   forwards, and ring content from the hit region is never read. (Reopen
   condition: any spec change that breaks the boundary-alignment law.)

## THE DERIVED FIX (the r389/r390 design, fork-owned kit code)

1. **The classification repair (r389)**: the per-layer `(name, spec)`
   walk — the wheel-shipped pattern, not a hand-rolled unwrap:
   `UniformTypeKVCacheSpecs` groups iterate `kv_cache_specs.items()`
   (`iter_layer_specs`-equivalent); plain-spec groups keep the current
   behavior (the dense lane's certified ARC_LMC=0 path byte-preserved —
   the kit is inert with the knob off). Classify per layer:
   `FullAttentionSpec`/`SlidingWindowSpec` -> attn (the 10 uniform 512-
   width rows); `MambaSpec` -> mamba; **`MLAAttentionSpec` (the
   compressed rows, tokens_per_state=4) -> a THIRD class** — it must NOT
   join `_attn_layer_names` or the uniform-row p628 gate fires again on
   the 128-width rows (the exact r388 failure mode, now via the correct
   walk); `CircularBufferSpec` (the ring) -> classified and RECORDED,
   excluded from the store (the alignment-law derivation above).
2. **The store/retrieve-set extension (r390)**: the compressed caches as
   the third cache class — per-layer named tensors
   (`{prefix}.compressed_key_cache`, [NB, 1, states_per_block, 128]
   bound views), chunk->row mapping = tokens/4 (1600-token chunk = 400
   rows, clean integer mapping, block-granular 4 rows per 16-token
   block). The nearest vehicle is the kit's mamba-style per-block state
   machinery (fixed per-block byte geometry); the exact wiring derives
   at the implementation leg against the lmcache engine's real API.
3. **The load-event instrument (with the r389/r390 edits)**: lmcache
   0.5.6 logs STORE events ("Storing KV cache for %d out of %d tokens",
   adapter :1952/:2278) but has **no INFO-level retrieval event**
   (run-1 Q7: the only "Retrieving" strings are the internal-API server
   and debug-level prefetch lines). The kit gets its own fail-loud
   load-event INFO line (the store log's symmetric counterpart,
   upstream-aligned) — the re-leg's non-vacuity depends on it.

## THE RE-LEG GATE DESIGN (the non-vacuous LMC-only gate — the owner's
end-to-end telemetry directive applied)

The churn cell — same image, same posture, no new config: (1) probe pass 1
(long prompt) — the store events fire; (2) CHURN: fill the pool with other
prompts until the probe's blocks are evicted from the native GPU prefix
cache (the LMC CPU store, 16 GiB LRU, survives); (3) probe pass 2 — local
hit 0, external hit full — **the load FIRES**; capture points: the store
events (pass 1), the kit's load-event line (the new instrument), the
eviction proof (the native-hit counters / prefill-compute delta), the
LMC-served byte-identity vs the native-path record, the acceptance windows
in the r383 band (the r384 determinism law), hygiene + the environ census.
The r388-recorded gate repairs land with it: the KVTC object-form grep
(`KVTransferConfig(kv_connector='LMCacheConnectorV1'`), the KVTIB closing
`]`. A cross-restart variant stays OUT of scope (local_cpu-only store dies
with the process; a disk backend would change the posture — recorded as a
future lane, not this one).

## The defect locator (the owner's locate-and-fix directive)

1. The wrapper-blind classification walk — fork kit
   `lmcint/vllm_v1_adapter.py:1343-1364`; UPSTREAM-INHERITED; FIX = the
   r389 per-layer walk.
2. The idx-absent store/retrieve set — the same file's
   `register_kv_caches`/`start_load_kv`; UPSTREAM-INHERITED; FIX = the
   r390 third cache class + the load-event log.
3. The r249-class retrieval-count gate — `tools/ar/r249_lmc_mx_interop_e2e.sh:328`
   (`gcount 'etriev'`): the pattern collides with the LMCacheEngine
   config dumps — the delta is vacuous (4/4 lines config, both sides). The
   re-leg gates replace it with the kit's load-event line + the store-line
   form; the dense-lane r249 tool itself is a shipped generator — the
   repair lands at its next lawful edit point (law 10: oracle-diff proof
   for shipped-generator refactors), recorded here as the standing defect
   note.
4. The r388-recorded gate-form defects (KVTC/KVTIB) — repaired at the
   re-leg per the r388 VERDICT.

## Hygiene

Pure read-only bank — no serve logs, no engine lines: the host-address
classes cannot arise, no redaction pass owed (leak_sweep clean at bank
time). W14 untouched throughout (no GPU work, no containers touched; the
docker-run reads are ephemeral `--rm`). The bank born-CLEAN.

NEXT: the r389 classification repair + the r390 store-set extension (the
fork kit, both legs against the banked wheel bytes), then the re-leg on a
new image build (the improvement-convergence law; the UNCHANGED-p74i pin
is r388's record) with the churn-cell gate design above, then the
multimodal + compile-lane rungs, then P7.8 the faces battery.
