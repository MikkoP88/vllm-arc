# VERDICT — r421: THE WRONG-SLOT-PLAN DEFECT CONVICTED ON THE REAL SCHEDULER — THE REPLAY REPRODUCES THE LIVE LEG'S SLOT PLAN BLOCK FOR BLOCK, AND THE HANDOFF FIX MOVES EVERY EVENT TO THE REAL FA-GROUP ROWS

**Leg**: `r421_schedproof_p74s.py` (md5 `7ee93d9dcd172ac3b0a7214a5aaa6b7d`,
2004 lines), run of record `run_a14.log` 2026-12-12T17:48:26Z ->
17:48:39Z. `R421_SCHEDWALK_OK` — **checks=64 fails=0, DOCKER_RC=0**
(the exit status captured by the shipped launcher, `as_run_tools/launch.sh`,
md5 `afaf5810015ec5aa9f5fe8d8eb23cdb0`; its own stdout records are in
`launcher/`). A transient `docker run --rm
--network none` container on the image `vllm-arc:v0.30.0-b70-p74s` (the
r419 build): the image's own Python, vLLM 0.30.0 wheel, lmcache 0.5.6 kit
and torch (CPU device only) — **NO engine boot, NO GPU, NO model, no
network**.

Bytes under test (bind-mounted, pinned by the proof's own CP0b/CP0c):

| File | md5 | Role |
|---|---|---|
| `vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py` | `49f4d10b7920539151493044fbaab328` | the FIXED adapter (+91 / -4 vs the installed `1c4ae5e9…`) |
| `vllm_gaudi/xpu/patches/sched_kv_config_handoff.py` | `83b4baa183958a4e44618fa0e3c0a062` | the NEW wheel hook (98 lines) |
| `tools/ar/r421_derive_oracle.py` | `00059b0c110f05dbe87052f60761db16` | the oracle derivation (305 lines) |

**VERDICT: GREEN.** The r420 p2-SALAD + 0-of-1536 MTP acceptance is
convicted to a scheduler-side wrong slot plan, and the conviction is
closed at the strongest available level short of a live engine: the
offline replay of the REAL v0.30.0 `AsyncScheduler` over the banked r420
request stream reproduces the live leg's ABSOLUTE attention block
labels — all 368 events per rank, every family, TP0 equal to TP1, block
for block — and the fix (a worker-config handoff hook + the adapter's
scheduler-role walk reading it) moves every one of those 368 events onto
the request's real full-attention-group rows while leaving every
mamba-side plan and every lookup-client call sequence byte-identical.

**Scope (honest): a CPU scheduler replay.** The scheduler and everything
it owns are the image's own code; the two faked seats are the worker
output and the lookup client. The live proof — the fix on an engine
boot, the score-level identity contract pass-2 vs pass-1, the MTP
acceptance discriminator — is owed by r422.

---

## 1. Where the r420 verdict left the hunt

The chain, each link from tagged, tracked, or banked sources:

1. r418 convicted the ptrs-form stride loss and fixed the transfer
   seam; r420 re-legged cell C on the fixed kit and found the seam
   byte-true (STORE 714/714, LOAD 22/22, zero unregistered fallbacks)
   with the collapse persisting: pass-1 native 110-of-195 accepted
   (rate 0.5641) vs pass-2 loaded 0-of-1536 (DEGENERATE), and a coherent
   pass-1 answer against pass-2 SALAD. The r420 ledger closed H3
   (seam corruption) as REFUTED and named a new non-corruption class.
2. The adapter's slot formula (kit `vllm_v1_adapter.py`,
   `ReqMeta.from_request_tracker`) is
   `slot = tracker.allocated_block_ids[attn_group_idx][w] * bs + off` —
   the attention store/load of chunk `w` addresses whatever block the
   request's table at `attn_group_idx` holds at position `w`.
3. `attn_group_idx` is `self._fa_group_idx`, set only when the
   scheduler-role walk classifies a full-attention group. Upstream
   v0.30.0's `generate_scheduler_kv_cache_config`
   (`vllm/v1/core/kv_cache_utils.py:2347-2370`) deep-copies the worker
   `KVCacheConfig` and FLATTENS every `UniformTypeKVCacheSpecs` wrapper
   group to its FIRST per-layer spec (`next(iter(...))`).
4. On qwen4 that wrapper holds the 22 per-layer attention specs with the
   11 compressed idx `MLAAttentionSpec` members first in its dict, so
   the EngineCore-side config carries group 5 as a bare idx spec. The
   installed adapter's walk therefore classified all 22 layer names as
   idx, found no full-attention group (`fa_group_ids=[]`), and left
   `_fa_group_idx` at its initializer 0 — a MAMBA group's tracker table —
   with `_attn_block_size` at `None`.

The upstream flatten itself is removed by `43c1db8c` (#61452, first
released v0.35.0). r421 is the fork's scoped fix on the v0.30.0 base.

---

## 2. The replay law — what is real and what is faked

**Real (the image's own code, unmodified):** the wheel `AsyncScheduler`
with its own `KVCacheManager` built from the REAL
`generate_scheduler_kv_cache_config([worker_cfg])`; real `Request`
objects built as `EngineCore.add_request` builds them; the stock XPU
connector factory path; the installed lmcint adapter at the scheduler
role; the fork's `sched_tail_split` wheel hook; the async load handshake
(the 0-token no-forward step stages the load, the promotion lands through
the scheduler's own `_update_from_kv_xfer_finished`); `check_stop`
(the pass-1 request stops at EOS after 172 output tokens, pass-2 at
LENGTH_CAPPED 512 — no hand decode-step counts); the engine's own step
order (`schedule -> execute -> appendleft -> pop-oldest ->
update_from_output`, batch-queue depth 2).

**Faked (two seats only):** the worker — a scripted
`ModelRunnerOutput` carrying the verified-token chain, DEGENERATE
acceptance 0-of-k with the banked pass-2 shape, plus a seeded p=0.5641
re-run proving the census is invariant to the acceptance model (CP3m,
`steps_d=866 steps_s=519`) — and the `LookupClientFactory` seam (the
scripted 12672-token external hit for pass-2 only).

**The config stub** carries exactly the fields the wheel reads at the
banked posture (the `serveC_final.log` args dump); any field the wheel
reads that the stub lacks raises `AttributeError` naming the field — a
run-time census of the read surface that fired three times before it
went quiet (section 7).

**The stream** is the banked leg's own: warmup-small (~128 tokens, 0
events), warmup-max-batch 8195 (7 events), pass-1 14931 tokens (13
events), 27 churn requests at the banked prompt counts (12 events each),
pass-2 over the SAME prompt (11 loads + 12 re-stores + 1 decode event).
368 events per rank.

**The label** of an event is the r416 probe's own span formula — min-max
of the chunk's slot slice `// 1152` — computed here from the scheduler's
own `kv_connector_metadata.slot_mapping`. Per event two views of the
request's tables are captured at event time: the WALK view (the
connector's own `RequestTracker.allocated_block_ids[g]`, the exact list
the slot formula indexes; append-only) and the LIVE view (the manager's
`get_block_ids`, the engine's truth for which blocks the request holds).

---

## 3. The derived oracle (D1-D8)

The r397 law: a needle set is DERIVED against the actual bytes, never
asserted from a reading. `r421_derive_oracle.py` takes the r420 bank's
own `fm_capture_lines.txt` (741 lines, md5
`b5e0b07c177c69751b89d52c18d61db7`) as its input and derives, per worker
rank:

| Gate | What it holds | Run of record |
|---|---|---|
| D1 | exactly the two worker ranks, 368 events each | PASS |
| D2 | every span reads the 301-block pool | PASS |
| D3 | the census segmentation holds in serve order on both ranks (warmup 7, pass1 13, churn 27 x 12, load 11, restore 12, decode2 1) | PASS |
| D4 | the two ranks' (kind, lo, hi) sequences are identical | PASS `first_diff=None` |
| D5 | every one of the 27 churn requests carries the churn signature | PASS `distinct_request_signatures=1` |
| D6 | the absolute oracle is STRICTLY STRONGER than the signature oracle | PASS `1` signature vs `27` distinct absolute lists |
| D7 | the EMITTED `BANKED_ABS` literal evaluates back to the derived lists | PASS `labels=368 lines=33` |
| D8 | the replay tool's embedded `BANKED_ABS` equals the derived lists and its `ABS_MD5` line equals the derived md5 | PASS `file=r421_schedproof_p74s.py labels=368 pin=826a3337…` |

Outputs the proof embeds (`oracle_derivation.txt`, `oracle.json`,
`banked_abs_block.txt`):

- `BANKED_SIG` — the six canonical signatures (span (0, 0) reads `0`,
  the null block; every other distinct span an equality-class letter in
  first-appearance order; the churn one per request):
  `warmup 00000ab`, `pass1 000000abcdbcd`, `churn 000000abcdbc`,
  `load 0000000000a`, `restore 0000000000a0`, `decode2 a`.
- `BANKED_NULLS = 194`, `BANKED_TOTAL = 368`.
- `BANKED_ABS` — the ABSOLUTE oracle: every label's own block ids per
  family, in serve order (368 labels). A python literal the derive tool
  emits and the proof embeds verbatim — never a hand copy — pinned by
  `ABS_MD5 = 826a3337e44b31256618e1509f50b15b` over the canonical text
  form.
- `CANONICAL_MD5 = 2eb045b0c8091ecc711d83c853115ab3` — the `canonical()`
  body, byte-identical in both tools (the proof recomputes it over its
  own text at every run, CP3l).

**Provenance is gated on both sides.** The proof's CP3k2 recomputes
`ABS_MD5` over its own embedded constant at every run; the derive tool's
`--check <replay tool>` (D8) is the offline twin. A hand-edit on either
side fails loud.

**D6 is why the absolute oracle matters.** The 27 churn requests share
ONE signature and carry 27 DISTINCT absolute plans — the ids ride the
pool's free order. A signature-only oracle is blind to any single-block
drift inside a request. The positive controls prove it (section 5).

---

## 4. The conviction (CP0-CP3)

**CP0 — the installed bytes.** Six files pinned to the r420 image
(`6 files pinned`): adapter `1c4ae5e9…`, detector `56383217…`, transfer
shadow `6c4dd9f4…`, HMA connector `8348b5bb…`, `sched_tail_split`
`05161b4d…`, and `platform.py` `c92d5dc2…` — which must NOT carry the
r421 hook entry: the proof installs the hook itself in CP4, so the image
stays the convicted baseline. The fixed adapter and hook match their
passed md5s (CP0b/CP0c).

**CP1 — the worker-form walk.** A hand-built qwen4 worker
`KVCacheConfig` (6 groups, NB=301: 3 GDN MambaSpec groups, 1
tp-replicated PLE MambaSpec, 1 CircularBufferSpec ring, 1 wrapper over
22 per-layer specs with idx first — `page(wrapper)=6893568`, the banked
true stride) walked by the INSTALLED adapter at the scheduler role
reproduces the banked WORKER lines byte-exact: `idx=11`, `attn=11`,
`fa_gidx=5 fa_gidxs=[5]`, `page_bytes=589824 tpp=1152`, the chunk forcing
`1024 -> 1152`.

**CP2 — the defect, at its type.** The REAL
`generate_scheduler_kv_cache_config([worker_cfg])` flattens group 5 to a
bare `MLAAttentionSpec` (CP2a `type=MLAAttentionSpec`), and the walk of
the flattened config reproduces the banked EngineCore DEFECT lines
byte-exact: `LMCache compressed idx layers: 22`, `attn layers=0`,
`fa_gidx=0 fa_gidxs=[]` — with `_fa_group_idx == 0` and
`_attn_block_size None` on the live object (CP2e `fa_gidx=0
attn_bs=None`).

**CP3 — the real-scheduler replay on the defect walk.** The decisive
gates, verbatim from the run of record:

```
[r421proof] PASS CP3h THE CONVICTION (two-sided): zero attention events touch any request's real fa-group blocks -- in the walk's own group-5 copy OR the manager's live fa table -- every span lands on the mamba group-0 table or the null block | events=368 fa_touches=[]
[r421proof] PASS CP3i every span block IS a mamba group-0-table row of the manager's LIVE table (the request still holds it) or the null block (the two-sided form) | off_table=[]
[r421proof] PASS CP3j the tracker-row identity: every event's span equals the connector's OWN RequestTracker group-0 row at the event's chunk index (label(w) == tracker_g0[w] -- the walk's table read row-wise) | bad=[]
[r421proof] PASS CP3k the per-family canonical signatures == the DERIVED BANKED_SIG (churn scoped PER REQUEST -- the equality classes within each request) | bad={}
[r421proof] PASS CP3g the null-block event census == BANKED_NULLS (194) | nulls=194 events=368
```

Of 368 attention events, 174 landed on the request's GDN-mamba group-0
rows and 194 on the null block 0 — and NOT ONE on a block the request
holds in its real attention group (CP3h, read against both views). The
admissions law holds (CP3c: every non-pass-2 admission misses, pass-2
admits exactly once at `(12672, async=True)` through the real
handshake), zero local hits, zero allocate refusals, zero preemptions
(CP3d/CP3e).

The banked ABSOLUTE labels of the defect, per family:

| Family | n | null-block events | Non-null labels |
|---|---|---|---|
| warmup | 7 | 5 | `18-18`, `17-17` |
| pass1 | 13 | 6 | `29-29`, `2-2`, `28-28`, `5-5`, `2-2`, `28-28`, `5-5` |
| churn | 324 | 162 | 108 distinct blocks, 7..294 |
| load | 11 | 10 | `196-196` |
| restore | 12 | 11 | `196-196` |
| decode2 | 1 | 0 | `172-172` |

**What the labels imply (a derivation from gated facts).** The stores
and the loads were not even mutually consistent: pass-1 chunk 6 was
stored FROM block 29 and pass-2 chunk 6 was loaded INTO block 0; chunks
0-5 of every store targeted the SAME rows (null block 0, offsets
0..1151), each store overwriting the last. By the pass-2 load those rows
held the final churn request's bytes. The pass-2 attention KV was
therefore assembled from rows no pass-1 store had ever addressed
correctly — independent of how faithfully the seam moved them.

---

## 5. THE ABSOLUTE IDENTITY (CP3k3) and its controls

```
[r421proof] PASS CP3k2 the BANKED_ABS constant in THIS file is the derive tool's (md5 over the canonical text form == ABS_MD5 -- the constant is the derive tool's emitted literal; a hand-edit on either side fails loud) | md5=826a3337e44b31256618e1509f50b15b
[r421proof] PASS CP3k3 THE ABSOLUTE IDENTITY: the replay's per-family labels equal the DERIVED banked ABSOLUTE labels -- every block id on the 301-block pool, 368 events per rank in serve order, NOT only the equality classes: the offline replay IS the live leg's slot plan, block for block | bad={}
```

The offline replay on the real scheduler reproduces the live rig bank's
absolute block labels: all 368 events, every family, deterministic
across runs (the a8, a9, a10 and a14 records print byte-identical
`CP3-abs` lines; a11 through a14 gate the same constant). The replay was
promoted from an ungated stretch record to this gate only after those
three consecutive agreements.

**The controls (each a deliberate defect, each caught):**

| Control | Defect injected | Result |
|---|---|---|
| A (`controls/derive_control_A_d7.log`) | the emitter drops the boundary space between two wrapped label chunks | `[D7] FAIL labels=349 lines=33 max_line=105`, rc 1 — two labels fused into one (`0-0` + `0-0` -> `0-00-0`) |
| B (`attempts/ctl_b.log`) | ONE label drifted (`29-29` -> `39-39`) in the proof's embedded literal, `ABS_MD5` re-pinned to match | `checks=39 fails=1`: CP3k PASS (signature-blind), CP3k2 PASS (re-pinned), **CP3k3 FAIL** `bad={'pass1': 'n=13/13 first_diff=6'}` |
| C (`attempts/ctl_c.log`) | the same bytes as B, launched through the shipped launcher | the same `39/1`, **`DOCKER_RC=1`** — the launcher's exit-code capture proven on a real FAIL |
| D8 (`controls/d8_perturbed_copy.log`) | the control-B proof file (`attempts/x_ctl.py`) | `[D8] FAIL file=x_ctl.py labels=368 pin=5bfdcbffe26481839ed56fda1d32136f`, rc 1 — the same count, so only the content comparison sees it |
| D8 (`controls/d8_nonproof_file.log`) | a non-proof file (`r421_dbg4.py`) | `[D8] FAIL file=r421_dbg4.py labels=None pin=None`, rc 1 |
| D8 (`controls/d8_usage.log`) | `--check` with no path | the usage line, rc 2 |

The three D8 control captures end with a `CAPTURE_RC=` line — the
capture's own annotation, not tool output.

Control B is the point of D6: a single drifted block passes every
signature gate and only the absolute oracle sees it.

---

## 6. The fix (CP4) — proven on the same stream

**The hook** (`sched_kv_config_handoff.py`, exec-hook target
`vllm.v1.engine.core`, wired by one `_WHEEL_HOOKS` entry in
`platform.py`). It wraps `generate_scheduler_kv_cache_config`, lets the
upstream flatten stand (the scheduler's own consumers rely on the
bare-spec form), and attaches the ORIGINAL unflattened worker config to
the returned scheduler config as `arc_worker_kv_cache_config` — the very
object the wheel deep-copies from, so the handoff is the scheduler
config's own source, not a parallel view. Idempotent (marker attribute);
fail-loud on wheel drift (`AttributeError`); the guarded `setattr` raises
`RuntimeError` if `KVCacheConfig` ever stops being a plain dataclass.

**The adapter.** The scheduler-role walk reads the handoff when present
and walks THAT; the worker role's config is never flattened, so the
handoff is scheduler-only by construction. A fail-loud regression gate
raises at boot — never at the first store — if idx layers were
classified with no full-attention group and no wrapper left in the
walked config (the exact pre-r421 state). One INFO line names the walk
source.

**The gates, verbatim:**

```
[r421proof] PASS CP4f the fixed walk reads source=handoff (fa_gidx=5, idx_layers=11) | LMCache scheduler walk source=handoff (fa_gidx=5 fa_gidxs=[5] idx_layers=11)
[r421proof] PASS CP4k the fixed adapter FAILS LOUD on the unhooked flatten (the r421 ValueError)
[r421proof] PASS CP4l the fixed engine's own connector: the wheel's factory resolves the registered wrapper, the engine is the FIXED impl module, and the live object carries the handoff walk (fa_gidx=5 attn_bs=1152 11 names; the ctor window also carries the wrapper's briefly-built installed impl's defect walk -- the inherited super().__init__ -- expected, presence-gated only) | cls=ArcR421FixedLMCache mod=vllm_gaudi.xpu.patches.lmcint.vllm_v1_adapter_r421fixed fa_gidx=5 attn_bs=1152 names=11
[r421proof] PASS CP4n the fixed replay: the SAME full event census per family and the SAME total 368 (the fix changes ONLY the addressing) | bad=[] total=368
[r421proof] PASS CP4o the fix-invariance byte-identities: the mamba-side plans and the normalized lookup-client call sequences are byte-identical pre/post fix (the fix never touches them) | mam_d=184 mam_f=184 seq_d=96 seq_f=96
[r421proof] PASS CP4p THE FIX: every fixed-side attention span is one of the request's REAL fa-group blocks (the walk's own group-5 copy OR the manager's live fa table; never the null block 0 -- the 194 defect-side null events address real blocks here) | fixed_events=368 off_fa=[]
[r421proof] PASS CP4q ... and never a mamba group-0-table row (either view; the two-sided form: the defect's wrong-table read is fully inverted) | on_mamba=[]
[r421proof] PASS CP4r the fa tracker-row identity: every fixed event's span equals the connector's OWN RequestTracker group-5 row at the event's chunk index (label(w) == tracker_g5[w], the fixed slot plan's own law) | bad=[]
[r421proof] PASS CP4s the cross-replay identity: at every aligned event the fixed label equals the DEFECT replay's own fa-table row at the same (rid, chunk) -- the manager's allocations were identical; only the walk's table read moved | bad=[]
[r421proof] PASS CP4t the absolute-oracle discriminator: NO fixed-side family reproduces the banked DEFECT labels (the banked absolute plan identifies the defect walk and nothing else -- the fix moved every family's plan) | same_families=[]
```

CP4s is the cleanest statement of the defect: across the two replays the
manager allocated the SAME blocks — at every aligned event the fixed
label equals the group-5 row the defect replay's request already held.
The fix changes only WHICH TABLE the slot formula reads.

The fixed-side absolute labels: warmup `1, 19, 20, 21, 22, 23, 24`;
pass-1 `16, 30, 31, 32, 33, 34, 35, 36, 41, 42, 43, 44, 49`; the 11
loads `165, 202, 187, 142, 170, 203, 186, 151, 171, 204, 181`; the 12
re-stores those 11 plus `221`; the decode event `220`; churn 324 events
over 258 distinct blocks (1..300). **Zero null-block events.**

---

## 7. Laws convicted on the way

Each by its own failed run, banked in `attempts/`.

1. **The wheel cannot be faked where semantics live in code.** The
   pre-rewrite Driver design died three times (a1-a3), the last on the
   wheel's own `No manager registered for KVCacheSpec
   UniformTypeKVCacheSpecs` — and drove the rewrite onto the REAL
   scheduler.
2. **A fail-loud stub is a census.** The `_Node` stub raised
   `AttributeError` on each field the wheel reads: `data_parallel_size_local`
   (a4), `scheduler_cls` (a5), `is_multimodal_model` (a6). Three rounds
   to a complete read surface.
3. **The lookup-miss class law.** a7 failed 102 of 154 checks, 93 of
   them the replay step cap ("a connector that never drained must fail
   loud, not spin"). The dbg4 bisect isolated it in four cells —
   `--patch` (the fake `LookupClientFactory`) x `--cp12` (the CP1/CP2
   sibling connectors): both unpatched cells finish in 3 steps with the
   admission `(id, 0, False)`; both patched cells spin with `(id, None,
   False)` in `skipped`; the sibling connectors are exonerated. A fake
   lookup miss must be **0**, the real client's form — never `None`
   (dbg5 finishes on the fix).
4. **The CachedRequestData law.** dbg3: `KeyError: 'dbg-r'` at the
   decode row — the scheduler's `CachedRequestData.all_token_ids`
   carries NEW requests only; a fake worker must carry each running
   request's token chain from its new-request row.
5. **The tracker-vs-manager table law.** a8 failed CP3j against the
   manager's LIVE table. The connector's tracker copy is append-only and
   never sees the mamba manager's later block-drops, so the two views
   drift positionally (CP3j2 records `rows=92 drifting=59`, the six
   printed sample rows carrying their drift on group 0 alone). A
   positional identity reads the WALK view; a membership gate reads
   both; the drift itself is recorded, never gated.
6. **The text-slice anchor law.** a7 and a8 failed CP3l: the
   `canonical()` pin is an md5 over a text slice, so it is only stable
   between fixed anchors (`def canonical(` through `def parse(`). The
   same law binds the derive tool — its later helpers live after
   `segment()`, outside the slice.
7. **The emitted-literal boundary-space law.** Adjacent string-literal
   concatenation needs every non-final chunk to END ON A SPACE; a wrap
   that drops it fuses two labels (control A, D7).
8. **The nested-quote rc vacuity.** The inline launcher logged
   `RUN_RC=0` on a deliberate FAIL. Through
   `ssh '...' > bash -c "…\\$?…"` the `$?` expands in the OUTER shell —
   the status of the preceding `cd`. Four banked logs carry that line
   (a9, a10, a11 — OK — and ctl_b — a FAIL): all read `RUN_RC=0`, and it
   measured nothing. The verdict lines (`checks=N fails=M`,
   `R421_SCHEDWALK_OK/FAIL`) were the real gates throughout. Every later
   run captures `DOCKER_RC` in the shipped launcher with single-level
   quoting, proven by control C.

---

## 8. Corrections of the record

1. **The adapter's own comment** at the plain-idx arm read "Not
   exercised by our lanes (qwen4's idx rides a wrapper group)". It was
   wrong: qwen4's SCHEDULER-side config is the flattened copy, and the
   pre-r421 EngineCore walk took exactly that arm for all 22 layer
   names. Corrected in place (`arc r421 RECORD CORRECTION`).
2. **The hook's docstring** first called itself "the scoped backport".
   It is not a backport of `43c1db8c` — that commit REMOVES the flatten;
   this hook keeps it and attaches the original. Rewritten ("NOT a
   backport of that commit") before the final bytes were run (a13,
   a14).
3. **r420's "new non-corruption class" now has a location**: upstream
   of the consumer, in the scheduler-side slot plan. The r409b consumer
   candidate set is not thereby closed — it re-opens or closes on the
   r422 live leg over a correct plan.
4. **`RUN_RC` on a9/a10/a11/ctl_b** is re-read as vacuous (section 7,
   item 8). No conclusion in this bank ever rested on it.
5. **Debug-driver provenance.** `as_run_tools/r421_dbg1.py` (md5
   `b1b529ee…`, titled "debug 2" in its own docstring) is the driver
   that produced `dbg3.log` — its traceback's `rep.step()` sits at line
   43, the saved file's own line. `dbg1.log` and `dbg2.log` came from
   EARLIER revisions of the driver that were not saved (`dbg1.log`'s
   `_build_engine` call sits at line 23 of its as-run file; `dbg2.log`
   names its request `dbg-1` and carries its own print format).

---

## 9. Analysis-level inferences — UNPROVEN (hypotheses for r422)

1. **The live leg's slot plan equals the replay's.** Strongly supported
   — 368 absolute labels x 2 ranks reproduced, deterministic — but the
   replay has two faked seats. The live gate is class-level: under the
   fix no attention event may carry the null-block label, and every
   label must lie in its request's real fa-group blocks.
2. **The p2-SALAD content mechanism** (section 4): pass-2's attention KV
   read back from rows the pass-1 stores misaddressed. Derived from
   labels, not from captured content bytes.
3. **The MTP acceptance collapse is a consequence** of (2) — the draft
   and verify read the same wrong rows. Unproven; the r422 acceptance
   discriminator decides.
4. **The zero entries in the group-0 tracker row** (the 194 null events
   satisfy `tracker_g0[w] == 0`) were not traced to the mamba manager's
   allocation law. Not needed for the conviction: the replay reproduces
   the bank's null census exactly.
5. **The idx tier and the mamba-seed tier.** By construction the idx
   layer names join the same attention groups as in the worker walk
   (11 / 11); the mamba-side plans are proven byte-identical pre/post
   fix (CP4o). Their live fidelity is r422's.

---

## 10. Known properties and limits of the fix

- **The hook attaches on EVERY model** — `_WHEEL_HOOKS` is
  unconditional, so the dense qwen3.8 and gemma lanes carry the
  attribute too. On a config with no wrapper groups the handoff IS the
  walked config, so the walk is unchanged by construction — and r422
  gates it rather than assume it (section 13).
- The handoff holds a reference, not a copy: `kv_cache_configs[0]`, an
  object the EngineCore already owns for the process lifetime.
- The adapter's fail-loud gate fires only for the SCHEDULER role, only
  when idx layers were classified with no full-attention group and no
  wrapper left in the walked config.
- The proof's `CP4l` ctor window also shows the installed impl's defect
  walk once — the fixed wrapper's inherited `super().__init__` builds
  the installed impl briefly. Presence-gated only; it is a property of
  the proof's private wrapper, not of the shipped path (the shipped
  path is the fixed adapter installed in the image, walked once).
- **The committed tools are the source of record.** `BANKED_ABS` was
  first spliced into the proof by a one-time session scaffold that is
  deliberately not banked (it embedded session paths and took an
  untracked draft as input). The tracked derive tool re-emits the
  identical literal (D7) and verifies the committed file (D8); the
  proof is hand-maintained from here.

---

## 11. The honest attempt record

All times UTC, 2026-12-12. Every log is in `attempts/`, md5-listed in
`SHA256SUMS`, each with its own `CP0b`/`CP0c` adapter and hook pins.

| Run | Outcome |
|---|---|
| dbg1 16:43 | RED: `ValueError: Connector LMCacheConnectorV1 does not support HMA` — the wheel hooks must install before connector resolution (as-run driver unsaved, section 8) |
| dbg2 16:44 | the isolated admission works (as-run driver unsaved) |
| dbg3 16:45 | RED: `KeyError: 'dbg-r'` — the CachedRequestData law |
| a1 12:14 | RED: `TypeError: _head_size() missing 1 required positional argument` (pre-rewrite Driver design) |
| a2 12:15 | RED: `AssertionError: No manager registered for KVCacheSpec UniformTypeKVCacheSpecs` — drove the rewrite onto the REAL wheel Scheduler |
| a3 12:15 | RED: `IndexError` (pre-rewrite Driver design, superseded) |
| a4 16:36 | RED: the stub node carries no `data_parallel_size_local` |
| a5 16:37 | RED: the stub node carries no `scheduler_cls` |
| a6 16:39 | RED: the stub node carries no `is_multimodal_model` |
| a7 16:40 | RED 154/102: the replay step cap x93 (the fake lookup miss read `None`) + every downstream census |
| dbg4 x4 16:56 | the bisect: unpatched cells finish, patched cells spin |
| dbg5 17:00 | the fixed fake lookup finishes in 3 steps |
| a8 17:00 | RED 61/2: CP3j (the LIVE view is the wrong reference) + CP3l (the text-slice anchor) |
| a9 17:11 | GREEN 61/0 — the absolute labels printed, ungated |
| a10 17:17 | GREEN 61/0 on the hook's prior comment bytes (`2254626d…`) |
| a11 17:30 | GREEN 64/0 — CP3k2, CP3k3 and CP4t promoted to gates |
| ctl_b 17:34 | FAIL BY DESIGN 39/1 (CP3k3); `RUN_RC=0` vacuous |
| ctl_c 17:36 | FAIL BY DESIGN 39/1; `DOCKER_RC=1` — the launcher's capture proven |
| a12 17:38 | GREEN 64/0, `DOCKER_RC=0` through the launcher (hook `2254626d…`) |
| a13 17:40 | GREEN 64/0, `DOCKER_RC=0` on the hook's final bytes (`83b4baa1…`), proof `8c714c62…` |
| **a14 17:48** | **GREEN 64/0, `DOCKER_RC=0` — THE RUN OF RECORD** on the committed proof bytes (`7ee93d9d…`) |

a13 -> a14 differ only in the proof's wording: three comments that
referred to the retired session scaffold were rewritten and the
committed bytes re-run, so the run of record is on the bytes in the
tree. Of the 80 gate and record lines the two logs print, 79 are
byte-identical; the one that is not is CP3k2's own text (a13's still
named the retired scaffold). The `CP3-abs` lines of a8, a9, a10 and a14
are byte-identical (md5 `0ff41ed5…`).

The derive tool's own local attempts (no rig round trip): an emitter
syntax defect (a doubled closing quote — refused by the pre-ship
literal evaluation) and the boundary-space fusion (caught by reading the
emitted bytes, then gated as D7); D7's first form compared a
dict-of-strings against a dict-of-lists and failed at `labels=2012` — a
gate defect, fixed by carrying the labels as strings end to end.

---

## 12. Hygiene

No engine boot, no GPU (the transient's torch reports an XPU device
count of zero), no arc image serving, no image built. The W14 incumbent
answered HTTP 200 on `/v1/models` with the `qwen3.8-flashnext` identity
before, between and after the runs, with real generations each time;
`radiance-test`, `vxk-arc3-builder` and `litellm-proxy` untouched; no
restore was owed. Every run was a `--rm` transient and left nothing
behind.

The 28 rig-sourced captured files (24 run and debug logs, 4 launcher
records) are born-clean: zero address bytes of either class, no
identity strings, LF-pure, md5-verified on both sides — no redaction
owed.

---

## 13. Implications for r422

1. **An image carrying the fix** (the r419 pattern: derived needles,
   in-image assert, strict-mode generator gates). The kit set grows to
   the fixed adapter `49f4d10b…` + the hook `83b4baa1…`, plus the
   `platform.py` carrying the `_WHEEL_HOOKS` entry.
2. **The live cell-C re-leg gates.** PRESENCE: `arc r421:
   generate_scheduler_kv_cache_config wrapped` (EngineCore, once) and
   `LMCache scheduler walk source=handoff (fa_gidx=5 fa_gidxs=[5]
   idx_layers=11)`. ABSENCE: the r421 fail-loud `ValueError` text, any
   traceback, the r418 `UNREGISTERED pool ptr` fallback. The FM overlay
   read through the REGISTERED view under the corrected census law (the
   clean-count greps must not embed `nz=1`); no null-block attention
   label. The score-level identity contract pass-2 vs pass-1; the MTP
   acceptance discriminator; the EXTHR pattern
   (`grep -v "External prefix cache hit rate: 0.0%"`).
3. **The dense-lane walk-line gate.** Because the hook attaches on every
   model, the qwen3.8 scheduler-side walk source changes to `handoff` by
   construction: compare the scheduler and worker walk lines, boot, and
   run a dense churn-cell load proof on the same image.
4. **Any exit-status gate in the r422 runner is captured by a shipped
   launcher** (the law of section 7, item 8), never inline.

---

## Appendix — the as-run check lines

`attempts/run_a14.log` (216 lines). Head and tail, verbatim:

```
[r421proof] PASS CP0a the image's installed bytes are the r420 pins | 6 files pinned
[r421proof] PASS CP0b the bind-mounted FIXED adapter bytes match the passed md5 | md5=49f4d10b7920539151493044fbaab328
[r421proof] PASS CP0c the bind-mounted FIXED hook bytes match the passed md5 | md5=83b4baa183958a4e44618fa0e3c0a062
[r421proof] PASS CP0e the hand-built worker config: 6 groups, NB=301, the wrapper over 22 per-layer specs, idx first | page(wrapper)=6893568 (banked true stride 6893568)
[r421proof] PASS CP2a the real flatten: group 5 becomes a bare MLAAttentionSpec (the wrapper's FIRST dict member) | type=MLAAttentionSpec
[r421proof] PASS CP2e the live defect object: _fa_group_idx==0 (the MAMBA group-0 tracker table) and _attn_block_size None | fa_gidx=0 attn_bs=None
[r421proof] PASS CPX-d the constructed scheduler: block sizes 1152/1152, the mamba split ON, eagle+block-drop ON, lookahead 1 | block=1152 hash=1152 split=True eagle=True drop=True lookahead=1 spec=3 defer_block_free=True
[r421proof] PASS CP3l the canonical() body in THIS file is byte-identical to the derive tool's (md5 over the body == CANONICAL_MD5) | md5=2eb045b0c8091ecc711d83c853115ab3
[r421proof] PASS CP3m the SEEDED re-run (p=0.5641 -- the live p1 acceptance): the SAME full census per family and every request finished (the acceptance-model invariance) and the SAME per-family banked signatures | census=[] sigs={} unfinished=[] steps_d=866 steps_s=519
[r421proof] PASS CP4t the absolute-oracle discriminator: NO fixed-side family reproduces the banked DEFECT labels (the banked absolute plan identifies the defect walk and nothing else -- the fix moved every family's plan) | same_families=[]
[r421proof] checks=64 fails=0
R421_SCHEDWALK_OK
DOCKER_RC=0
```
