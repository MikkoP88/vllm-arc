# VERDICT — r418: THE TENTH DEFECT CONVICTED IN BYTES — THE PTRS-FORM STRIDE LOSS

**Leg**: `r418_ptrsproof.py` (md5 `5fa6b38a373668edfc572e2ce1bee61b`), final
run 2026-12-11T22:42:47Z -> 22:43:21Z (local date 2026-12-12).
`R418_PTRSPROOF_OK` — **checks=43 fails=0, RUN_RC=0**. A transient
`docker run --rm --network none` container on the image
`vllm-arc:v0.30.0-b70-p74r` (the r413 build): the image's own Python and
torch (2.13.0+xpu, CPU device only) — **NO engine boot, NO GPU, NO model,
no network**. Kit under test = the working-tree fix (F0): detector
`lmc_kvfmt_detector.py` md5 `563832177444610436af5d15639ed46c`, shadow
`lmc_twohs_transfer.py` md5 `6c4dd9f4372b895a8bfa7811b3ab9619`.

**VERDICT: GREEN.** The tenth defect is convicted byte for byte on the
image's installed pre-fix kit, and the fix is proven on the real seam
through the real stock register path, with the dense class
behavior-preserving, a loud fallback, and a fail-loud guard.

**Scope (honest): a CPU backing.** The stride lines are device-independent
address arithmetic; strided advanced indexing on a LIVE XPU pool is owed
by the next leg (r419: the image carrying this kit + the live cell-C
re-leg).

---

## 1. Where the p2-SALAD hunt closed

The chain, each link from tagged, tracked, or banked sources:

1. r394h and r394i banked the symptom: the pass-2 answer is salad while
   every presence gate reads green, the loads fire
   (`LMCache load event: ... attn=12672 idx=12672`), and the FM2/FM3 seam
   probe comes back byte-true (FM3 22/22, FM2 708/714).
2. The stock XPU connector (lmcache v0.5.6, `xpu_connectors.py:130`,
   `VLLMPagedMemXPUConnectorV2._initialize_pointers`) keeps only the
   ADDRESSES of the certified kit views:
   `kv_cache_pointers.numpy()[:] = [t.data_ptr() for t in kv_caches]`,
   copied into an on-device uint64 tensor that the connector returns and
   hands to `multi_layer_kv_transfer` (to_gpu: 9 positional args incl.
   `skip_prefix_n_tokens`; from_gpu: 8 positional args — never a stride).
   **The live form is always ptrs** (the r394i bank: `form=ptrs` 22/22).
3. The shadow's ptrs branch rebuilt each layer through `_tensor_from_ptr`,
   whose e01 form (`e01-xpu-platform-ops.patch`) is the C-contiguous
   stride product: page pitch `BS*TWO*HS` = 589,824 bytes.
4. The qwen4 attention pool is BLNHC: per-layer bases 589,824 bytes apart
   inside a super-page of pitch 6,893,568 bytes (the r410/r409b bank:
   `(301, 1152, 1, 2, 256)` strides `(6893568, 512, 512, 256, 1)`).

Therefore, with `l` the layer, `p` the true block, `t` the token:

```
transfer address'(l, p, t) = (l + p) * 589,824 + t * 512
engine   address (l, p, t) = l * 589,824 + p * 6,893,568 + t * 512
```

These are equal only at `p == 0`. Every other page of every store and
every load addressed foreign rows — self-consistently through that same
view, invisible to the engine, and invisible to every probe that re-read
through the same view.

5. Why every prior proof missed it: r414 proved the strided pool in the
   LIST form and the ptr branch on a DENSE pool — never the product the
   engine runs (strided pool, ptr form). The r416 FM probe re-reads
   through the SAME from-ptr view the transfer used, so it compares the
   wrong bytes with themselves and reads green.

---

## 2. The census — what is actually installed (checks 0a–0h)

| Check | Finding |
|---|---|
| (0a) | The image's installed kit is the PRE-FIX r412 pair: detector `ed68d3793e481417bd5cfd8977b88169`, shadow `51c89c6374d3e47d1fa37e1a73f63f7d` |
| (0b) | The installed shadow's ptrs branch is the bare `_TENSOR_FROM_PTR` call (live globals `_ORIG=multi_layer_kv_transfer`, `_TENSOR_FROM_PTR=_tensor_from_ptr`) |
| (0c) | The installed `XpuDeviceOps.tensor_from_ptr` carries the e01 form (source md5 `4c796e3410706563b9ffb2def0785162`): strides = the C-contiguous product of the shape |
| (0d) | The stock register keeps only the addresses (the uint64 pointer fill) |
| (0e) | Stock to_gpu AND from_gpu hand the POINTER TENSOR to the op — 9 and 8 positional args, never a stride |
| (0f) | The e01 from-ptr view carries pitch 589,824; the true page view carries 6,893,568 — same base address, same shape |
| (0g) | The offline resolver stand-in is ON the live `_tensor_from_ptr` route (the e01 method itself executes) |
| (0h) | The STOCK CPU device's `tensor_from_ptr` yields the same contiguous strides — the conviction rides on no stand-in |

The address table (layer 0, token 0; byte offset from the pool base):

| Block | from-ptr view | true page view | |
|---|---|---|---|
| 0 | 0 | 0 | SAME |
| 1 | 589,824 | 6,893,568 | DIFFERENT |
| 2 | 1,179,648 | 13,787,136 | DIFFERENT |
| 150 | 88,473,600 | 1,034,035,200 | DIFFERENT |
| 300 | 176,947,200 | 2,068,070,400 | DIFFERENT |

The pitch ratio is 11.6875 (6,893,568 / 589,824), so the from-ptr addressing
compresses the whole 301-block pool into **super-pages 0–26** (27 of 301):
every misaddressed byte of every store and every load landed in the first
27 super-pages of the backing, or in a super-page's non-KV rows. True block
0 is the only self-addressed block of the pool.

---

## 3. The conviction in bytes (CP0–CP3)

Geometry: the exact r409b/r394g banked values (NB=301, BS=1152, HS=256,
11 layers, 2,074,558,464-byte backing, the 11 per-layer views aliasing ONE
buffer). Slot plan: the r414 plan verbatim (64 slots, 5 of them in block 0,
across blocks 0, 1, 2, 3, 150, 300 and pseudo-random others).

- **CP0** ground truth: the backing md5 `d5081a9dc49ea0ee86108a77f5b9682b`
  (identical to the r414 CP0) plus the per-element pattern algebra gate.
- **(2a)/(2b)** the REAL stock register path — the register-time permute
  recovery, discover, and the uint64 pointer fill (`xpu_connectors.py:130`;
  every step preserves `data_ptr`) — rediscovers TWO_HS at NB=301 BS=1152
  and hands the op a uint64 POINTER TENSOR — not the list.
- **CP1** control: the LIST-form D2H is byte-true, bundle md5
  `5eefa90ce45ce0402912ce021fafbb27` (identical to the r414 CP1). The
  r414 result reproduces exactly — and proves nothing about the live form.
- **CP2 — the store conviction.** ptrs-form D2H over 704 rows (64 slots x
  11 layers): `true=55`, `self_addressed=55`, `coincidental=0`. Classes:
  55 self (all page-0 rows), 1 same-super-page foreign KV row, 613
  foreign-super-page KV reads, 35 non-KV-row reads. Bundle md5
  `184ed3ab75ee15ddf9148bacbb75c952`, **equal to the from-ptr law's
  prediction byte for byte** (CP2a). Worked example: the bytes stored for
  (layer 0, block 150, token 0) are super-page 12, layer 9, token row 864.
- **CP3 — the load conviction.** ptrs-form H2D into a fresh residue
  backing: page-0 rows restored 55/55; **block >= 1 rows restored 0, all
  649 still hold the receiving residue**; 549 foreign rows written
  (27 non-KV, 134 in plan-block pages, 388 in other pages). The WHOLE
  2,074,558,464-byte backing equals the law's prediction byte for byte
  (CP3a), and the misaddressed writes clobbered other layers' rows, other
  super-pages, and the non-KV rows (CP3c) — the cross-request class.

---

## 4. Why the probes read green — the blind spot reproduced (CP4)

The r416 FM probe body (`_fm_raw`/`_fm_verify`) is embedded verbatim and
run over the convicted bytes:

- **CP4a** the FM2 twin reads `[fm2] layers=11/11 views=11/11 n=64
  form=ptrs fails=[]` — GREEN over the wrong bundle: it re-reads through
  the transfer's own wrong view.
- **CP4b** the multi-block FM3 twin reads **1/11** — a second consequence
  found on attempt 1 and root-caused: the misaddressed writes **collide
  across layers** (layer L's block-b row and layer L''s block-b' row share
  one address whenever `L + b == L' + b'` at equal token offsets; the later
  layer wins). The live chunk hides this: one block per chunk means no
  in-chunk collision.
- **CP4c** the LIVE-SHAPE twin — one block per chunk (block 150), n=1152:
  **0 of the engine's 12,672 rows restored** (11 layers x 1152 tokens); the
  bytes landed in super-pages 12–13, segments (12,9), (12,10), (12,11 =
  the non-KV rows), (13,0) … (13,9) — and the FM3 twin reads
  `[fm3] layers=11/11 views=11/11 n=1152 form=ptrs fails=[]` — **11/11
  GREEN over a load that restored NOTHING.** This is the r394i bank's exact
  line shape (22/22, `attn=12672` = 11 x 1152), reproduced over a pool
  where no engine row was written.

**The r394i "22/22 byte-true" was the blind spot, not the verdict.**

---

## 5. The dense lanes were always immune (CP5)

On a per-layer-CONTIGUOUS pool (the dense qwen3.8 lane and the TQ/MX packed
lanes) the true page pitch equals the e01 pitch, so the from-ptr view IS
the true view: the ptrs form is byte-true there (CP5, the r414 (6) result
reproduced). By construction (analysis, not run here): the idx tier
(`QSAIdxPageConnector`: `index_select`/`index_copy_` on the TRUE tensors)
and the mamba seed tier (CPU-parked bytes) never pass through the ptr form.

---

## 6. The fix — proven (F0–F3, CP6–CP11)

The fix, in `kit_fix.diff`:

- **The detector** (`lmc_kvfmt_detector.py`) is the one seat that still
  sees the certified tensors. At every successful discover it publishes
  the certified page views `(NB, BS, 2, HS)` keyed by `int(data_ptr())`
  into a per-process registry living on `lmcache.lmcache_native` — the ONE
  object both kit files already import (the p41b exec_module pattern: two
  namespaces, neither importing the other; create-if-missing on both sides
  makes the landing order irrelevant). The reshape is proven a VIEW
  (data_ptr + storage identity, else ValueError — the r396 silent-copy law).
- **The shadow** (`lmc_twohs_transfer.py`): the ptrs branch looks the
  pointer up (`_arc_page_view`), shape-guards it (ValueError "arc r418 …
  refusing the transfer"), and falls back LOUDLY — one
  `[r43xfer] UNREGISTERED pool ptr -- C-contiguous fallback …` line — to
  `_TENSOR_FROM_PTR` for unregistered pointers.

Proof on the real seam:

| Check | Result |
|---|---|
| F1 | The fixed detector is installed over the real detector module (the wheel hook's own seat) |
| F2 | Detector and shadow share ONE registry on `lmcache_native`, empty until the first fixed discover |
| F3 | The fixed shadow is wired to the live seam (`_ORIG=lmcache.v1.platform.torch_ops.mem_kernels.multi_layer_kv_transfer`) |
| CP6a | The fixed detector rediscovers TWO_HS AND publishes the 11 certified views keyed by data pointer |
| CP6b | Every published view carries the TRUE pitch (6,893,568) and aliases the pool storage — no third buffer |
| CP6c | The FIXED ptrs-form D2H is byte-true (every row the engine's law) and md5-identical to the list form — ZERO from-ptr reconstructions |
| CP6d/e | The canonical register form publishes the same keys with the same true strides; the transfer is identical after re-register |
| CP7a | The FIXED ptrs-form H2D restores EVERY row (all 11 layers, all 64 slots, every block) |
| CP7b | The WHOLE backing equals residue + exactly the true-law writes — ghost rows, other super-pages, and the non-KV rows untouched: no cross-request bleed |
| CP7c | The r416 FM3 twin reads RED (`[fm3-fixed] layers=0/11`) over the FIXED pool — its own readback view is the stride-blind one |
| CP8 | Dense class BEHAVIOR-PRESERVING: byte-identical to the installed shadow's bundle (md5 `5eefa90ce45ce0402912ce021fafbb27`) |
| CP9 | An UNREGISTERED pointer falls back LOUDLY and stays byte-true on a per-layer-contiguous pool |
| CP10 | A registered view that disagrees with the connector's geometry (301 vs 302) raises ValueError — fail-loud, never a silent wrong transfer |
| CP11 | A non-TWO_HS format passes through to the stock baseline unchanged (11 positional args) |

**Cross-bank identities.** CP0 = the r414 CP0 md5; the list-form bundle =
the r414 CP1 md5; the dense-class bundle is the same value in CP5 and
CP8. The pre-fix ptrs bundle (`184ed3ab…`) is the new line.

---

## 7. Corrections of the record

- **r414** ("the tenth-defect hunt closed at the seam", 17/17): the
  round-trip proof held only in the LIST form on the strided pool and in
  the ptr form on the dense class. Its implicit premise — that the
  connector hands the list of kit views — is false. The tenth defect is at
  the pointer -> view reconstruction, upstream of everything r414 measured.
- **r410** (the detector note "the shadow transfer's advanced indexing is
  stride-true for any pitch"): true only of the view the shadow INDEXES.
  Corrected in the kit comment in this increment (that comment edit alone
  moved the detector md5 `f1e247e2…` -> `56383217…`; the proof was re-run
  on the final bytes — see section 10).
- **r394i** ("FM3 22/22 ALL BYTE-TRUE LIVE — the load-side misplacement
  class ABSENT at the seam"): wrong. FM3 green was the blind spot. And
  "the leading class = the concurrent-writer race" for the FM2 708/714 is
  demoted to one of two candidates (section 8).
- **r394h** ("the content class isolated to the LIVE POST-TRANSFER
  CONSUMER — the r409b candidate set"): superseded. The content class is
  located at the transfer's own addressing. The consumer candidates are
  NOT thereby excluded — they stay open until the fixed-kit live leg.

---

## 8. Analysis-level inferences — UNPROVEN (hypotheses for r419)

None of the following was measured. Each is consistent with the convicted
mechanism and each has a discriminating gate on the fixed-kit live leg.

1. **The r394i FM2 sporadic EQ failures (6 of 714).** The store read
   foreign rows for every block >= 1 — rows of other requests that the
   engine may be writing concurrently; a write landing between the
   transfer's read and the probe's re-read shows as an EQ failure. A
   contiguous run of failing layers is consistent with one write sweep.
   The 708 clean lines are rows that happened to be stable across the two
   reads. The r394i "concurrent-writer race" class stays as the alternative
   reading of the same bytes; the frozen-snapshot compare separates them.
2. **Pass-1 coherence.** The native GPU prefix path does not pass through
   the transfer; a request served from native blocks is unaffected. The
   misaddressed writes still land in super-pages 0–26, so a request whose
   blocks live there could be corrupted at any pass — not observed, not
   excluded.
3. **Zero draft acceptance in the load window** (the r394i churn metrics:
   per-position acceptance 0.000, mean acceptance length 1.00). Consistent
   with a draft context that was never restored; the draft KV's exact
   relationship to this pool was not traced here.

**Objects stored by the OLD code are garbage.** Every external object the
pre-fix kit wrote holds misaddressed bytes. No migration is owed: the
lane's store is the container-local CPU tier (`LMCACHE_LOCAL_CPU=True`),
empty at every boot, and each live leg boots a fresh pool. This is
recorded so no stale object is ever read as evidence.

---

## 9. Known properties and limits of the fix

- **Process-lifetime entries holding a strong reference to the pool
  storage.** Same lifetime as the engine's pool. An engine that re-creates
  its KV pool in-process would keep the retired pool's storage resident
  until exit; no lane of this fork does so (every serve boots fresh).
- **Pointer identity cannot tell a recycled address from its predecessor.**
  A transfer can only ever receive a pointer the connector itself filled,
  and the fill runs immediately before discover republishes — so a
  re-registered pool overwrites its entry. The residual case is a pool
  re-created at a recycled address with a DIFFERENT layout that never
  reaches arc discover: unreachable on every lane of this fork, and the
  shape guard (CP10) catches every geometry change.
- **A reshape that copies is unreachable on every admitted class** (CP6a,
  CP6d). Were it to fire on a new geometry, the detector's ValueError is
  swallowed by its own guard and stock discovery then refuses the 5-D
  TWO_HS class — a loud register-time failure, never a silent transfer.
- **The `.item()` per layer on the on-device pointer tensor** (one D2H
  sync per layer per transfer) is unchanged from the pre-fix shadow. It is
  a perf candidate, NOT a finding: no measurement supports a change, and
  law 6 forbids an unevidenced one.
- **Live XPU.** `index_put_` and gather on a strided view over a USM
  device pool, under the connector's store stream, is proven only on CPU
  here.

---

## 10. The honest attempt record

| Run | Outcome |
|---|---|
| 1 (22:22Z) | RED, RUN_RC=1: two tool-defect FAILs + a crash. CP4b expected the multi-block FM3 twin to read 11/11 — it read 1/11 (the cross-layer collision was a finding, not a bug in the seam; the check was rewritten to assert it and CP4c was added). F3 pinned `__module__.endswith("torch_ops")` — the stock baseline's module is `…torch_ops.mem_kernels` (relaxed). CP8b crashed: `torch.full((2, NL, n, HS), dtype=…)` was missing its fill value (fixed) |
| 2 (22:26Z) | GREEN 43/43 on detector md5 `f1e247e2f5984a89d2581891945a54e1` |
| 3 (22:36Z) | GREEN 43/43 on detector md5 `563832177444610436af5d15639ed46c` — the r410 comment correction (section 7) landed after run 2, the pin was updated, the kit re-shipped, the proof re-run |
| final (22:42Z) | GREEN 43/43 on the final tool bytes — the `stock_register` docstring claimed "line for line" for an order the stock code runs fill-before-discover; the docstring was corrected (behavior untouched), the tool re-shipped, the proof re-run. Runs 2, 3, and final differ ONLY in timestamps and (run 2 -> 3) the F0 md5 line |

All four outputs are banked (`attempt1_*`, `attempt2_*`, `attempt3_*`,
final). The expectations were pre-validated against a pure-arithmetic twin
before the first rig round trip; the rig reproduced the predicted counts
exactly (CP2 55/1/613/35; CP3 55 restored, 649 residue, 549 victims =
27/134/388).

---

## 11. Hygiene

No engine boot, no GPU, no arc image running on the devices. The transient
container exited and was removed (`--rm`; nothing left behind). The W14
incumbent answered HTTP 200 on `/v1/models` with the `qwen3.8-flashnext`
identity before and after every run; `radiance-test`,
`vxk-arc3-builder`, and `litellm-proxy` untouched; no restore was owed. The
eight captured files (the proof output and the launch log of each of the
four runs) are born-clean: zero address bytes of either class, LF-pure
(CR = 0), md5-verified on both sides — no redaction owed.

---

## 12. Implications for r419

1. **An image carrying this kit** — new pins detector
   `563832177444610436af5d15639ed46c`, shadow
   `6c4dd9f4372b895a8bfa7811b3ab9619`. The `ed68d379…` pins at the six
   tracked historical sites (r412/r413/r416/r394i tools) record the images
   and legs they built and stay as banked history.
2. **The FM overlay must be regenerated** with the new detector pin AND a
   readback through the REGISTERED view: CP7c proves the r416-class twin
   reads RED over a correct pool.
3. **The live cell-C re-leg gates**: the churn cell (pass-1 store ->
   CHURN to native eviction -> pass-2 local hit 0, external full, THE LOAD
   FIRES); the score-level identity contract (pass-2 vs pass-1); the MTP
   acceptance discriminator; the EXTHR pattern fix
   (`grep -v "External prefix cache hit rate: 0.0%"`); the presence gates
   (`[r43kvfmt]`, `[r43xfer]`) plus the NEW absence gate — the
   `UNREGISTERED pool ptr` fallback line must NOT appear.

That leg decides the three hypotheses of section 8 and re-opens (or
closes) the r409b consumer candidate set on a byte-true transfer.

---

## Appendix — the as-run check lines

See `r418_proof.out` (209 lines). Head and tail, verbatim:

```
[r418proof] PASS (0a) the image's installed kit is the PRE-FIX r412 pair (md5 {'lmc_kvfmt_detector.py': 'ed68d3793e481417bd5cfd8977b88169', 'lmc_twohs_transfer.py': '51c89c6374d3e47d1fa37e1a73f63f7d'})
[r418proof] CP2 ptrs-form D2H: rows=704 true=55 self_addressed=55 coincidental=0 classes={'self': 55, 'same super-page, foreign KV row': 1, 'foreign super-page (KV)': 613, 'non-KV rows': 35} bundle md5=184ed3ab75ee15ddf9148bacbb75c952
[r418proof] CP3 ptrs-form H2D: page-0 rows restored=55/55; block>=1 rows restored=0 still-residue=649 of 649; foreign rows written=549 (non-KV 27, plan-block pages 134, other pages 388)
[r418proof] CP4c live-shape load (block 150, n=1152): engine rows restored=0 of 12672; the bytes landed in super-page/segment [(12, 9), (12, 10), (12, 11), (13, 0), (13, 1), (13, 2), (13, 3), (13, 4), (13, 5), (13, 6), (13, 7), (13, 8), (13, 9)]
[r418proof] PASS F0 the shipped kit bytes are the working-tree fix (md5 {'lmc_kvfmt_detector.py': '563832177444610436af5d15639ed46c', 'lmc_twohs_transfer.py': '6c4dd9f4372b895a8bfa7811b3ab9619'})
[r418proof] PASS CP7a the FIXED ptrs-form H2D restores EVERY row (all 11 layers, all 64 slots, every block)
[r418proof] checks=43 fails=0 []
R418_PTRSPROOF_OK
RUN_RC=0
```
