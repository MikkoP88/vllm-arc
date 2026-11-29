# r274 — mkg RED reproducers under full per-call store/decx trace: stores are ADDRESS-CORRECT; the raw-slot theory is RETRACTED; the corruption surface moves to runtime-only lanes

**Leg**: P6.47 r274. Image `vllm-arc:v0.30.0-b70-cert30`, mkg posture
(kvenn gemma-4-31b, kv_cache_dtype=mxk8v4, k8v4 g3 skin per the r272 skin
law, ARC_GRAPH=0 eager, CLI block_size=64, prefix caching ON, spec OFF).
Overlay built from the image's own mx_kv module (triton_mx_decode md5
`e33aa7b7…` = the r269-fixed bytes); `_TRACE=True` per
`tools/ar/p273/p274_overlay_build.py`. Launcher `tools/ar/r274_trace.sh`
(container `arc-r274`). Launched 19:40:26Z, `R274_DONE rc=0` 19:47:40Z,
W14 restored rc=0 19:52:13Z.

**Artifacts**: `out/trace_disc.txt` (137,040 MXKVTRACE lines; 44,040 decx /
45,600 store), `out/disc.json` + `out/disc.out` (the 8-cell ledger),
`out/serve.log`, `out/p274d_join.txt` (the decisive join output),
`logs/launch.log`, `logs/boot.out`, `logs/w14_restore_r274.log`.
Instruments: `tools/ar/p273/p274_trace_join.py` (pre-registered
detectors), `p274b_layer_agree.py`, `p274c_slot_join.py`,
`p274d_step_join.py` (join extensions, relocated here with their
falsification caveats in the docstrings).

---

## 1. The disc ledger: RED reproduced under trace (red=5, t0_clean)

| cell | prompt | result |
| --- | --- | --- |
| T0_france_control | france, fresh pool | CLEAN 200 (Paris), wall 31.48 s (warmup interlock inside its window) |
| T1_fib_red_face | fib | RED 400 nan |
| T2_gases_red_face | gases | RED 400 nan |
| T3_france_replay | france replay, dirty pool | RED 400 nan |
| T4a_fib | fib (burst) | CLEAN 200, len 166 |
| T4a_france | france (burst) | RED 400 nan |
| T5a_health_hit1 | health, first hit | RED 400 nan (the 'HEALTH our our our' coherent-garbage class) |
| T5b_health_hit2 | health, re-hit | CLEAN 200 (HEALTH CHECK OK) |

All RED = `Out of range float values are not JSON compliant: nan`. The
r271 phenomenology reproduces exactly: first-hit-dirty RED vs clean
re-hit, prompt-replay state-conditional (T0 clean / T3 RED on the same
bytes), burst mixing both faces in one window.

**Prompt-length ground truth (corrected assignment; prior notes inverted
fib/gases)**: warmup-small 3 (first-decode sl 4, warmup-skipped);
health 34 (T5a, T5b); gases 37 (T2); france 40 (T0, T3, T4a_france);
fib 41 (T1, T4a_fib). First-decode histogram
`{35: 240, 38: 120, 41: 360, 42: 240}` = 8/8 requests x 120 ids. Every
disc request is a page-0 request.

## 2. Pre-registered detectors: CLEAN

`p274_trace_join.py` over disc.json x trace_disc.txt:
0 OUT_OF_RANGE_BT, 0 ROUTE_CACHE_MISMATCH, 0 ROUTE_MISMATCH, 0
FMT_FLIP; 2,520 SEQ_ANOMALY all in the benign request-lifecycle class.
Every decx bt row in legal range, every pool id route-stable
(win=1024 slide / glob page-128 split never crossed), fmt never flips.

## 3. THE HEADLINE: every store is address-correct — the store-side corruption hypothesis is dead

`p274d_step_join.py` (v2) joins every store line forward to its own
step's decx (pairing law below) and classifies each stored token
against its pool's own group row:

```
expected = row[p // page] * page + p % page
```

**50,760/50,760 decode entries OWN_CORRECT. 7,680/7,680 prefill
entries OWN_CORRECT.** Every other class exactly zero
(OWN_ROW_IDX_SWAP / OWN_ROW_SCALE_MIX / FOREIGN_BLOCK /
OWN_ROW_OFF_ANOM / PAGE_TAIL); UNPAIRED_TAIL 0, MULTI_CHUNK 0,
DEFER counters 0, SMAX_VIOL 0. Coverage includes ALL FIVE RED CELLS —
T1, T2, T3, T4a_france and T5a stored every token through the correct
block, correct scale, correct offset of their own group's row,
including page-boundary crossings (T4 fib 709*64+63 -> 609*64+0;
france's position-64 crossing into its real second block 614). The
120 mixed-step invisible entries (smap last-8 truncation) are counted
out explicitly. Total classified: 58,440 of 58,560 disc-phase entries.

### 3.1 RETRACTION — the raw-slot theory

The prior window's reading ("store slot 39079 skips the % 64 — raw
position as slot") is **falsified and retracted**. It compared a store
slot against a DIFFERENT kv-cache group's block-table row. Gemma's
hybrid KV has six groups with per-group tables (block ids step -1
across groups by allocation order); under the storing pool's OWN row,
39079 = row[1]*64 + 39 at p=103 — correct-form. The same correction
applies to the xcheck3 `md_smap=[45120…]` reading (= 705*64+0 under
its own group's row). The "six-view anomaly" at 19:46:53 (six
+128-strided bt0 views) is the six per-GROUP tables of the warmup
max-batch request — benign, not a divergent fan.

### 3.2 The pairing law, and the harness corrections it forced

Forward pairing (store -> NEXT decx of the same pool id) is the law:
backward pairing produced 35,060 off-by-one anomalies and zero
correct. v1 of the join carried three artifact classes, each
falsified by raw-line checks and fixed in v2:

1. **Multi-request steps misrouted**: the T4 joint decode steps
   (`slots=2`, one slot per request) fell into the prefill branch and
   were classified against request-0's row. Raw checks showed every
   pair is both requests' own-row positions (fib crossing into block
   609; france into 614).
2. **Closed-window spill**: the :24 burst lines landed in T3's window.
   v2 windows are half-open ENGINE phases (the warmup interlock runs
   inside T0's HTTP window; T0's first decx is 19:46:53).
3. **Up-jump run-break hole**: run detection fired only on sl
   down-jumps. v2 breaks on any non-continuation and handles the
   co-pending law: at a new request's first decx the pending pair is
   always [pure-prefill store, first-decode store] — both classifiable
   (probe-verified on all 8 requests).

Ledger balance: warmup phases excluded by design (1,040 pre-cut store
lines, 480 max-batch decx ingested-then-cleared, interlock chunk lines
at 19:46:50-52); every disc-phase entry is either classified or
counted in an anomaly counter, and all anomaly counters are zero.

## 4. Per-group block-table geometry (new facts this leg)

- SIX kv-cache groups: 5 slide page-64 pools `(2956, 64, 8, 400)` + 1
  glob page-128 pool `(2956, 128, 2, 800)`; per-group block tables,
  ids stepping -1 across groups; ~10 pools per group per worker; 120
  pool ids per rank.
- decx `bt0` is the first 4 ENTRIES of row 0 (`_bt[0, :4]`), not 4
  rows. Entries beyond the live block count are STALE row-buffer junk
  (T4 france carried row[1]=622 junk until the position-64 crossing
  made it 614; `P274D_ROW1_CHANGES` in `out/p274d_join.txt` banks every
  stale->real transition). Never read a row entry past the live block
  count as allocation state.
- **p274b's LAYER-SHARED premise is falsified**: vLLM V1 hybrid block
  tables are per-group, not layer-shared. Its 114 LAYER_DISAGREE and
  300 SL_RUN_ANOM counts are benign per-group geometry artifacts. The
  falsification caveat is in its docstring; kept as evidence.
- **T5a vs T5b used DIFFERENT block assignments for the identical
  prompt** (no prefix-cache hit): e.g. group 609's row went (609, 612)
  on the RED hit vs (609, 609) on the clean re-hit. The RED/CLEAN
  discriminator is the BLOCK SET, not the prompt.

## 5. Formal correction note to r273e (per the r273f plan journal)

r273f's kernel-read correction stands and is hereby carried into the
banked record: the wheel's walk is MASKED and production-SAFE —
`k_blocks = ceil_div(seq_len, tile)` bounds the walk at the seq_len
boundary, the fmin NaN-sentinel masks the straddle tile, softmax runs
over masked scores, and masked rows contribute exactly zero when tail
bytes are production-finite (the pool is zero-initialized; stale
content is quantizer-emitted sane-band codes; no path writes 0xFF/0x7F
into a pool row). m8g==g0 simple byte-identity is exact masking, not
benign dilution. The PAGE_GRANULAR classification (12/12 pairs,
`P273_WHEEL_SUMMARY class_counts={'PAGE_GRANULAR': 12}`) is a
read-sensitivity telemetry fact, not an e2e corruption mechanism.

**This leg's addition**: r273f's narrowed hypothesis ("the remaining
surface is addressing — a bt row pointing at the wrong blocks, a
stride/geometry mismatch, or a seq_lens-vs-bt inconsistency") is now
also CLOSED in its wrong-bt form: every decx of every cell read its
own request's row (zero out-of-range, zero cross-group, zero route
flip), and every store landed at exactly that row's address. With the
store path, the static decode math (r273: triton=0.0000, wheelT/
wheelTW=0.0000, store_vs_raw 0.112/0.035 slide + 0.112/0.029 glob),
the masking and walk bound (r273f), and the addressing metadata (this
leg) ALL clean, the mkg corruption must live on a surface none of the
static proofs can see.

## 6. The one banked RUNTIME divergence: xcheck3 (open thread)

All 120 xcheck3 firings are the warmup max-batch request's q=6
continuation of the 8192-token chunk (`q=6 sl=8198 cl=8192 hk=8`),
19:46:39-53. Byte-exact exemplar (TP0, first firing):

```
split_vs_ref=0.001704 bulk_vs_ref=0.757812 allheads_worst=1.399872
allheads_h=15 allheads_med=0.613556 splitref_worst=0.001936
bulkref_worst=1.399861 bulkref_med=0.613575 sdparef_worst=0.884714
sdparef_med=0.058120 flash_vs_sdpa=1.369210 chunk_cache_vs_raw=0.027832
prefix_heads=h0K0.000V0.000;…;h7K0.000V0.000 chunk_pair=0->0:0.014;…
chunk_maxabs=0.938 prefix_dequant_vs_ref=0.000000
```

Arm definitions (read from source, `tools/ar/p269_fix/overlay/
engine.py` — the cert30 image's engine lineage):

- **split** = the shipping continuation route as traced (per-row
  wheel, slot-derived causal limits per the LIMIT LAW). vs the
  pure-torch byte-law eager oracle: worst 0.0039, median 0.001-0.002 —
  the shipping wheel path is CORRECT at this geometry.
- **bulk** = `_continuation_prefill`: dequant-whole-prefix + XPU flash
  varlen over assembled K/V — the PRODUCTION route for continuation
  rows with q_len > `_CONTINUATION_DECODE_THRESHOLD` (= 128). Deviates
  from the oracle at the MEDIAN head by 0.486-1.13, worst up to 14.42
  (TP0 third firing: `bulkref_worst=14.424358`, `allheads_h=14`).
- **sdpa** over the same assembled tensors: worst 0.88-1.40, median
  0.058-0.39.
- **All input sub-checks clean**: prefix dequant byte-exact on all 8
  kv heads (`prefix_dequant_vs_ref=0.000000`), chunk store diagonal
  (`chunk_pair` 0->0 … 5->5 at 0.014-0.038), cache-vs-raw at the ~0.03
  MX quant noise floor.

**What this proves**: a runtime path in this engine produces O(1)
MEDIAN-head-wrong output (worst 14x) on inputs proven byte-clean —
while every static sub-check (store, dequant, pairing, addressing)
reads clean. This is the existence proof for the bug class the mkg
REDs must belong to. The trace20-era named suspect stands: the XPU
flash varlen causal handling for `cu_q != cu_k`.

**What it does NOT explain**: the disc REDs. Zero `path` lines fired
outside the 120 warmup firings — no disc cell routed through the
continuation router (their prefills are single-chunk, cached_len=0;
their decodes run in `_decode_attention`). The bulk/flash route is a
LATENT lane for any chunked workload past 128-row continuations —
broken today, but not the disc mechanism.

## 7. The narrowed open surface (evidence-ordered)

With stores, bt rows, static decode math, masking, walk bound and
addressing metadata all proven clean, and the phenomenology
state/block-conditional (T3 RED vs T0 CLEAN same prompt; T5a RED vs
T5b CLEAN same prompt, different blocks), the remaining surfaces:

1. **Runtime content through the store chain** — address-correct
   stores carrying wrong BYTES at gemma geometry (projection ->
   quantize -> pool write under live concurrency; the two-head-size
   split Hk8 slide / Hk2 glob). The static store_vs_raw pairs proved
   the quantize/store math on synthetic caches, not this chain.
2. **The shared-workspace law** — "one set of dequant buffers across
   layers, pre-sized for capture" (`_continuation_prefill` docstring):
   a cross-layer/cross-group workspace race would be state-conditional,
   block-reuse-conditional, and invisible to every static oracle — the
   exact phenomenology class.
3. **The runtime windowed-twin read path** — `mx_decode_native` with
   `sliding_window` (the mkg production surface) under live traffic at
   gemma geometry.

The instrument class that caught the bulk divergence — a per-call
output-vs-byte-law-oracle xcheck — is the template for the decode-path
runtime oracle on the RED cells' own steps (r276 candidate).

**Sequencing**: r275 (disposition capture, staged per PR #201 order
gate R274_DONE) proceeds next; the mkg content chase continues
afterward per the governing task (fixes -> full battery -> cert cut
ONLY on `R264_CERT_PRECONDITION -> CERT_CUT_ALLOWED`, Law 11).

## 8. Rig posture

W14 restored (EXIT-trap, `logs/w14_restore_r274.log` rc=0 19:52:13Z);
radiance-test health-200 (qwen3.8-flashnext); foreign containers
untouched; no arc image left live; leak_sweep rc=0 at bank time.
