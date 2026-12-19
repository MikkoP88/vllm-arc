# VERDICT — r435: the CPU-pool eviction+lookup instrument + the EXTHR window-accounting erratum (launch 4: RED GATE_FAIL=1, the GREEN instrument over the lane's known-open MIX1 class)

**`R435_EVICT_EXTHR_VERDICT RED GATE_FAIL=1 I_FAIL=0 loads2=2
mix1_class=B evict_cand=0 evict_real=0 fill_max=253 exthr_nz=56
exthr_max=2900 meter=116 dropped_class=56 pool_c=316888
churn_target=396110` — 2026-12-19T02:34:22Z**
(the launch-4 run; the instrument verdict is `R435_INSTRUMENT_VERDICT
GREEN I_FAIL=0 armed=3 installed=3 engine_pid=1068 seated=3 pools=2
occ=1061 match_lines=62` — the pre-declared honest shape: the one
GATE_FAIL is the MIX1 class-B severity gate, the structural mamba
capture-rule miss traced below; the CHURNSCORE gate was GREEN this
run, and every instrument class launch 3 failed is now green with
real data)

## What this leg proves

One boot of the working-candidate image (`vllm-arc:v0.30.0-b70-p74t` @
fork_sha `fad813dae…`) at the **r429 cell-C qwen4 MTP posture VERBATIM**
(`ARC_SPEC=3` + the recipe's restored `ARC_SPEC_INDEX_SHARE=1` +
`ARC_GRAPH=1` + `ARC_LMC=1`, kv `fp8_e4m3`, idx `fp8`, the instrument
armed through `VLLM_ARC_R435_EVICT=1` + the ladder through
`VLLM_ARC_R429_LADDER=1`) runs the full r429 battery — the text probes,
the churn cell (27 fresh prompts over the 396,110-token LRU eviction
margin), pass 2 (the byte-identity + score gates), the mix cells —
under the **eviction+lookup instrument**: eight seats over the live
classes (`LRUCachePolicy.get_evict_candidates` / `update_on_force_evict`,
`LocalCPUBackend.remove`, `StorageManager.contains`, the engine
lookup/store over the r429 wrap, the adapter match/alloc), the per-process
pool census + 3-s fill sampler, and the mamba boundary walk — with the
runner's closure classifying the eviction record (NO-DATA → REFUTED →
SILENT → REKEY-LATENT → PHANTOM → REAL) and the EXTHR gate reading the
EXTERNAL prefix-cache field + the `/metrics` external counters (the
r394h/r394i `-v 0.0%` gate artifact corrected — this leg's erratum).

This is the instrument leg, not a lane-validation leg: the lane's own
gates (the MIX arithmetic gates) stay as r429 defined them, and the
instrument verdict is decomposed from the lane verdict
(`R435_EVICT_EXTHR_VERDICT` carries both `GATE_FAIL=` and `I_FAIL=`).

## The four launches (all banked; the honest record)

1. **launch1-refused/ — the launch-race ghost refusal** (2026-12-18
   22:54:05Z, pid 3247885): the launched leg refused ITSELF — the
   one-runner law's candidate scan raced its own `$( )` fork chain: the
   fork inherits the parent's cmdline (it matches the `r4NN` pattern),
   the subshell is dead by the time the loop reads `/proc/<pid>/cmdline`
   (empty read), the empty read was treated as a foreign runner →
   `R435_BUSY rc=2`. Clean refusal: W14 never touched, the leg dir holds
   only leg.log. Root cause fixed in d6024e6e's predecessor (commit
   b9de5bbf): the empty-cmdline candidate is a DEAD/TRANSIENT pid —
   skipped alongside the self-match.
2. **launch2-refused/ — the quoting refusal** (23:30:47Z, pid 3260828):
   the ghost fix's `case "$cl" in ""|"*$SELF"*)` was SILENTLY DEAD in
   its second arm — in the alternation the leading glob lands INSIDE the
   quotes (a literal asterisk), so the LIVE SELF-NAMED pid refused
   itself. Proven live on both bashes (the rig's 5.2.21 printed
   CASE_NOSKIP for the alternation, CASE2_SKIP_OK for the plain form).
   Fixed in d6024e6e: two separate tests — `[ -z "$cl" ]` + `case "$cl"
   in *"$SELF"*)`. The same commit armed the EXIT trap from the start
   (the trap-position defect: launch 2's refusal exited before the trap
   was armed, printing nothing about the W14 disposition — root cause:
   the rig-state check's `pgrep -af r262` matched the checker's OWN ssh
   command string).
3. **launch3-red/ — the full battery, the instrument SILENT, RED
   GATE_FAIL=1 I_FAIL=2** (2026-12-19 00:28:42Z, pid 3280545 →
   01:03:06Z): every lane face ran green (the churn cell, pass 2, the
   score gates, the EXTHR gate GREEN) but the eviction closure read
   `NO-DATA` — ZERO `[r435pool]`/`[r435occ]`/`[r435evict]` lines for the
   whole leg (`R435_IBOOT_CENSUS pools=0 occ=0` → IFAIL 2) while the
   store/look/match/alloc seats ran from all three processes (914
   store + 120 look + 62 match + 63 alloc lines). **Root cause (law 13,
   read from the live bytes)**: the overlay block started the pool
   census + fill sampler under the r429 block's own identification,
   `"vllm.v1.engine.core" not in sys.modules` — and on the live rig
   that test is FALSE in EVERY process: the platform's r421 exec-hook
   table (`vllm_gaudi/xpu/platform.py:141`) imports
   `vllm.v1.engine.core` before the block body runs. The census thread
   never started anywhere. **The fix (this round, commit 4293b7a5)**: no
   condition — the census + sampler start in EVERY armed process, each
   row carrying its own `pid=`; a process with no policy-bearing
   backend records `NOT-CENSUSED` after its wait (the EngineCore:
   honest fact, never a failure). The IFAIL classes of launch 3 are the
   regression pins of launch 4: the KITPROOF census-thread proof (a
   stand-in backend; the runner hard-stops if the thread is not alive)
   + the per-pool budget law in the closure (budget keyed
   `(pid, tier, backend)`, each occ sample divided by its own process's
   budget — proven both ways: two pools 100000/50000, OLD cross-row
   minimum `fill_max=1.800 SILENT`, NEW per-pid `0.900 REFUTED`).
   The one GATE_FAIL (the MIX1 class-B severity gate) is launch 3's
   headline finding — the mechanism is traced to code below. The
   launch-3 leg dir is banked complete (269 files, rig↔local md5
   verified; the close-time `/metrics` read is banked as
   `metrics_close.txt` — see the case-collision note).
4. **launch4-red/ — the fix leg, the instrument GREEN over the lane's
   known-open class** (02:00:36Z → 02:34:22Z, pid 3321579, launched
   01:59:52Z): every launch-3 instrument red is closed with live
   data — `R435_IBOOT_CENSUS pools=2 pool_bad=0 occ=290 … IFAIL 0`
   (was `pools=0 occ=0 IFAIL 2`), `R435_EVICT_VERDICT REFUTED` with
   the fill curve (was `NO-DATA`), `R435_EVICT_IFAIL 0` (was 1), and
   the final `I_FAIL=0`. The single `GATE_FAIL=1` is the MIX1
   class-B severity gate (`R435_MIX1_SEVERITY GATE`, leg.log line
   73) — the structural mamba capture-rule miss, byte-reproduced
   from launch 3 (`attn=5760 mam=0 ret=0`, the same first-5 boundary
   hashes probed and missed at `t=…644898`). The KITPROOF's
   census-thread proof ran green at the preflight over the committed
   overlay (`THE CENSUS THREAD alive=1 + the r435proof pool row
   budget=1024 + its occ sample`), and the leg closed hot:
   `HOT_CHAIN_CLOSE OK 02:34:23Z` — arc-r435 left serving, W14 down,
   no restore log (the owner's hot-chain ruling).

## The live role topology (launch 3 + 4 evidence)

THREE processes hold the instrument: `Worker_TP0` + `Worker_TP1`
(one LMCache engine set each) and the `EngineCore` (the adapter
match/alloc seats). Per worker the engines are THREE —
`eng=vllm-instance tier=attn`, `eng=qsa_idx tier=idx`, `eng=mamba
tier=mam` — and the policy-bearing CPU pool is ONE: the vllm-instance
tier's `LocalCPUBackend` (`policy=LRUCachePolicy use_hot=1 cpu_gb=16.0
chunk_tok=1152 layerwise=0 chunk_bytes=6488064 budget=2647
alloc=MixedMemoryAllocator size=17179869184`). Stores and lookups run
from BOTH workers (launch 4: 916 store + 120 look + 36 mwalk lines,
62 match + 63 alloc from the EngineCore); the eviction candidates are
asked only when a policy-bearing pool fills past its margin. The
EngineCore holds no engine: `[r435pool] NOT-CENSUSED timeout
pid=718` — the honest per-process fact, exactly as the fix promised
(the runner's census counts the two policy-bearing rows only).

**The boot-window sampler gap (launch 4, banked as an instrument
fact, never gated)**: TP1 sampled continuously from the pool row
(598 samples); TP0 printed ONE sample at 02:03:39Z then a 327.2-s gap
to 02:09:07Z, resuming at the 3-s cadence for the rest of the leg
(490 samples; 1,088 occ lines at log end, 1,061 counted at verdict
time) — the in-process Python sampler is GIL-bound, and the driver
rank's boot work (weight load → compile → graph capture) holds it.
The gap is entirely inside the boot window, before the first phase
mark (`TEXT_END`); every measured phase reads both workers' samples.

## The eviction closure (launch 4 — the lane's answer, with data)

```
R435_EVICT_CENSUS pools=2 occ=1061
  budget=1068:attn/LocalCPUBackend:2647,962:attn/LocalCPUBackend:2647
  cand=0 cand_got=0 store=0 load=0 force=0 real=0 fill_max=0.253
  fill_first_event=none pressure=0 probe_fail=0
R435_EVICT_FILL TEXT_END    fill=0.003 samples=291
R435_EVICT_FILL PASS1_END   fill=0.008 samples=319
R435_EVICT_FILL CHURN_END   fill=0.125 samples=683
R435_EVICT_FILL PASS2_END   fill=0.130 samples=701
R435_EVICT_FILL MIXCHURN_END fill=0.248 samples=1049
R435_EVICT_FILL MIX1_END    fill=0.253 samples=1057
R435_EVICT_FILL FINAL       fill=0.253 samples=1061
R435_EVICT_VERDICT REFUTED: the CPU-LRU class REFUTED LIVE: 1061
  fill samples over 2 budget rows [...], max fill 0.253 (< 0.98 --
  the pool NEVER filled) and ZERO eviction candidates ever asked --
  the r394i '0 loads for MIX1' was never CPU pressure
R435_EVICT_IFAIL 0
```

The r394i-era open question ("0 loads for MIX1" — was the CPU LRU
evicting the shared-prefix chunks before MIX1's lookup?) is answered
with data: **NO** — the 16-GiB pool (budget 2647 chunks ≈ 3.05M
tokens) never filled past 25.3% under this lane's full corpus (the
churn + mix cells at their eviction-margin targets press the GPU pool,
not the CPU pool), no candidate was ever asked, nothing was evicted.
The per-pid budget law is live in the census line (two budget rows,
one per worker — the closure divides each process's samples by its own
pool's budget). The EXTHR erratum reproduced byte-stably from launch
3 (`meter_lines=116 ext_nz=56 ext_max=2.9 dropped_class=56`,
`meq=849501 meh=12672`).

## The MIX1 class-B mechanism (traced to code — the launch-3 finding)

`R435_MIX1_ATTR req=cmpl-b361ea56… ntok=6176 local=0 attn=5760 mam=0
ret=0 … class=B` — the attention hit was clamped to a ZERO joint depth
by the mamba boundary walk. The mechanism, from the instrument lines +
the fork's own code (`vllm_gaudi/xpu/patches/mamba_lmcache_glue.py`,
`_arc_p41_preprocess_mamba`):

- A mamba boundary state is snapshotted ONLY when a carry fires at a
  chunked-prefill STEP end — `_lmc_b = (req_state.num_computed_tokens
  // block_size) * block_size`, the deepest full boundary, one per
  step (the per-req `LMC_BOUNDARY_KEEP`=8 / global
  `LMC_BOUNDARY_CAP`=48 registry, consumed by the adapter's
  `wait_for_save`).
- So the 14931-token probe prefill stored exactly **2 mamba states per
  worker** (mamba stores are ALWAYS `nkeys=1`; per worker over the leg:
  113 mamba store lines/113 distinct hashes, vs 172 attn + 172 idx
  store lines/170 distinct chunk keys each) — at the **7th and 11th of
  the 12 probed boundaries** (1152-token chunk multiples: the 8064-
  and 12672-token positions), exactly the two the pass-2 walk found
  (`loc=LocalCPUBackend`, its `pin=1` re-probe of the 11th →
  `mam=12672`).
- MIX1 shares a 5760-token prefix with the probe — its walk probes the
  SAME first 5 boundary hashes, and **no state exists at or below
  5760 tokens** (all None at pass 2 as well: not eviction, absence) →
  `mam=0` → `ret=min(attn,mam)=0`.
- **Launch 4 reproduced the class byte-stably** (`R435_MIX1_ATTR
  req=cmpl-b7490d59… ntok=6176 local=0 attn=5760 mam=0 ret=0 …
  class=B`, the same first-5 hashes probed and missed at
  `t=…644898`) — and the launch-4 eviction closure now PROVES the miss
  is not CPU pressure (the REFUTED verdict above): the r394i "0 loads
  for MIX1" attribution class is closed as a **structural capture
  absence**, the only remaining mechanism on the lane.
- **The improvement direction (a plan finding, never this leg's
  work)**: a denser mamba capture (a snapshot at every chunk boundary,
  or a first-step end at or below the shared prefix) would let shorter
  shared prefixes hit the mamba tier. The capture rule is a
  correctness-driven design (the boundary state is final only once the
  running block advances past it — the null-table law), so the
  denser capture needs a device-side snapshot, not a scheduler tweak.

## The EXTHR erratum (proven live)

`R435_EXT_CENSUS meter_lines=116 ext_nz=56 ext_max=2.9 dropped_class=56
meq=849501.0 meh=12672.0` — the r394h/r394i claim that cell A's
external prefix-cache rate read "all 0.0%" was a **gate artifact**:
their gate grepped `External prefix cache hit rate` then dropped every
line matching `rate: 0.0%` — the NATIVE field on the SAME line — so
every meter line whose native rate read 0.0% was dropped EVEN WHEN its
external field was non-zero (56 of 116 lines, external max 2.9%).
The corrected gate reads the external field + the `/metrics`
`vllm:external_prefix_cache_(queries|hits)_total` counters
(`R435_EXT_GATE GREEN`: PASS2_END hits 0→12672; MIX1 queries +6176,
hits unchanged). The CachingMetrics deque is a 1000-REQUEST window,
time-INDEPENDENT — fewer requests read cumulative.

## Findings banked, never gated

- **The r429 seed-waiter latent condition** (base line 1784 of the
  detector): the same `"vllm.v1.engine.core" not in sys.modules`
  identification that killed launch 3's census — in the r429 base
  block's own seed-waiter. The base bytes are frozen (P0c 0-removals
  law); the r429 ladder's seats have never depended on it (the
  seedwrap lines appear in every banked leg).
- **The rekey latent** (the r434-round KITPROOF finding, carried):
  a split-layers key never equals/hashes-equal/is found in a
  chunk-keyed hot cache — a FULL non-layerwise CPU pool could never
  free under pressure. Unreachable at this lane's measured fill
  (max 0.253, launch 4's census).
- **The index-share restoration** (commit da7937c1): the recipe's
  `index_share_for_mtp_iteration:true` knob was absent from the
  committed serve build — every banked cell C ran it live (the rig's
  r383 delta lineage), r433's committed-build move made r435 the first
  qwen4 MTP leg that would have silently dropped it. The knob is
  restored + boot-proven (the 4-field args echo, this leg again).
- **The NTFS case-collision** (found staging launch 3): the runner
  wrote the phase mark's `metrics_FINAL.txt` AND a close read
  `metrics_final.txt`; ext4 holds both, NTFS collapses them into ONE
  file and the staged bank lost a `/metrics` snapshot (caught by the
  rig↔local tree md5). The close read is `metrics_close.txt` from
  launch 4 on; the twin's static gate proves every leg-dir write
  target case-unique (proven both ways: the launch-3 bytes fail it on
  exactly that pair). The banked launch-3 close read keeps the
  mapping documented here.
- **The stdout GIL-bound sampler** (above): an in-process sampler
  samples only when the interpreter schedules it.

## As-run bytes (the committed harness, resolved by md5)

runner `tools/ar/r435_evict_exthr_instrument.sh` =
`61c99f8ae7ab252bfa74ab215c4fe6f9` (105,856 bytes; commit 4293b7a5);
shipper `tools/ar/r435_ship_validation.sh` = `1c1a07cafd56a884bc07d88de29eca70`;
twin `tools/ar/r435_twin_selftest.sh` = `2bef1d1f75e8fb86e448cfbee24c43f6`
(248/248 twice — runs 9 + 10, byte-identical outputs; run 8 green at
247 over the census-fix bytes); overlay `r435_evict_probe_det.py` =
`d66d4d7db4a8b3852cc96baab90d58be` (117,684 bytes; maker
`9476ccfa…`; derivation diff `87f23710…`, 1 hunk, 0 removals, patch
round-trip byte-exact); KITPROOF `d351c9d3…` (KPEOF 205 lines); serve
build `8c538bc5…`; patched adapter `3f166045…`; in-image r418 shadow
`6c4dd9f4…`; image `vllm-arc:v0.30.0-b70-p74t` @
`p74t_fork_sha=fad813dae7e9aa82b0123c46dc614f4a6b6a99f3`.

## The bank

- `launch1-refused/`, `launch2-refused/` (the leg.log of each: the
  refusal line + the disposition line); `launch3-red/` (the complete
  269-file leg record — `launch3-rig-md5.txt` /
  `launch3-local-md5.txt` are the transfer integrity lists; the
  bank's only md5 delta vs the rig is `serve_final.log`, the
  documented redaction); `launch4-red/` (the complete 269-file fix
  leg — `launch4-rig-md5.txt` / `launch4-local-md5.txt`, tarball
  `0cfe24542dca88f013d6409e215dbaba` verified both sides, every
  file md5-identical after the normalization; no case-colliding
  names this time — `metrics_close.txt` distinct from
  `metrics_FINAL.txt`).
- Born redacted BEFORE the first commit (law 8): see
  `results/REDACTION-2026-12-19-p77-r435-evict-exthr.md` (each
  serve.log: 15 rig-form bytes masked length-neutral + 14
  pool-form bytes masked `+7` each; the byte-delta proof +98 per
  file; the CR census preserved).
- SHA256SUMS regenerated LAST, covering every bank file including
  this VERDICT.

## NEXT

The r435 queue item is COMPLETE: the eviction+lookup instrument is
green with real data, the r394i "0 loads for MIX1" open class is
closed (structural capture absence, REFUTED as CPU pressure), the
EXTHR erratum is banked live, and the launch ledger (two clean
refusals, one instrument-silent red, one fix leg) is honest end to
end. The rig stands parked on the arc-r435 chain head (serving,
qwen4-35b-a3b-fp8 identity, W14 down — the next leg's preflight owns
it). The bankchain freeze + the evidence totals + the ledger
regeneration follow this bank. The post-matrix queue (law 12, the
frozen-snapshot compare onward) is next; the MX × LMC lanes stay
DEFERRED to P8.0–P8.6. p74t remains a WORKING CANDIDATE, UNGATED —
law 11 stands.
