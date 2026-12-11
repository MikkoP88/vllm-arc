# R394H VERDICT — THE NINTH DEFECT FIXED LIVE; THE LOAD FIRED x2; THE CONTENT CLASS ISOLATED TO THE LIVE POST-TRANSFER CONSUMER (honest RED, GATE_FAIL=6)

- **Leg**: `tools/ar/r394h_lmc_releg_p74r.sh` (md5 `b2f81a63dbf7cf6bbc54ad2a62381229`,
  derived by `tools/ar/r394h_make_runner.py` from the banked r394g runner per the
  r409b derivation law; the overlay by `tools/ar/r394h_make_overlays.py` from the
  COMMITTED p74r kit detector md5 `ed68d3793e481417bd5cfd8977b88169`).
- **Image**: `vllm-arc:v0.30.0-b70-p74r` (the r413 build = p74q + the 1-FILE lmcint
  kit overlay of content commit `166e69b8`, carrying the r412 ninth-defect fix:
  the BOTH-positions `_nh1`/`_nh2` detector guard + the metadata-only dim1rec
  canonicalization). Champion posture unchanged: the r370-established fp8 main-KV
  + the r372-established fp8 idx + the PLE 15 GiB tier + mamba align.
- **Launched**: 2026-12-11, verdict `R394H_LMC_VERDICT RED GATE_FAIL=6
  CELL_A=lmc_tokens_316888_loads_2_MIX_m1_NA_m2_NA CELL_B=lmcoff_tokens_323205
  KVFMT=2 STRIDED=2 FORM=2 XFER=2 SEEDDROP=0 EXTHR=0 CELLC=0/0-0/0
  2026-12-11T10:53:40Z` — 104 OK gate lines.

## THE GREEN SET — the r412 fix delivers exactly what the r394g honest RED demanded

- **THE NINTH DEFECT FIXED LIVE.** The register window ran CLEAN on both workers:
  ZERO Tracebacks (r394g banked 348 tracebacks cell A / 182 cell C dying at
  `detection.py:68` unsupported kv_caches structure); `Registering KV caches` x2;
  the announce `[r43kvfmt] arc interleaved attn pool -> NL_X_NB_BS_NH_TWO_HS
  (NB=301 BS=1152 TWO=2 HS=256 strided=True form=dim1rec)` fired x2 (TP0+TP1) —
  the register-time recovery's re-sorted dim-1 form ADMITTED through the `_nh1`
  flag and canonicalized back metadata-only. Presence gates green: KVFMT=2
  STRIDED=2 FORM=2 XFER=2 (both ranks on every discriminator).
- **THE LOAD FIRED x2 — the first live retrieval on the qwen4 lane.** CHURNSTORE
  x32 stores on pass 1; the pass-2 loads fired (LOADEQ/LOADVACUITY green) and the
  WORKERS SURVIVED (the r394e death class closed on its own evidence; the r394g
  crash chain never fired). SEEDDROP=0 — the `_lmc_seed_write` drop branch (the
  one soft path the r414 map found) stayed QUIET.
- **CELL B — the LMC-off control FULLY GREEN end-to-end** (the 2026-12-10
  compare-test law): BYTE-IDENTICAL generations across LMC-on/LMC-off x3 prompts;
  kv_tokens A=316888 LMC vs B=323205 LMC-off, ab_pool_delta -6,317 = the r388
  record EXACTLY (tenth consecutive generation); acceptance cellA pos1=0.7890 /
  cellB 0.7880 both in band. **The base is proven corruption-free.**
- **CELL C booted green with the probe overlay mounted** (image bytes untouched;
  ARC_PD_LMCDIAG_DET container-layer bind) and `[fmwrap] installed shadow=True`
  fired x3 (TP0/TP1/EngineCore) — the probe landed OVER the r43 shadow at the
  seam, post-wheel-hook. Cell C's churn ran to cum=402566, its loads fired x2,
  and its engine window ticked **`External prefix cache hit rate: 2.9%` x7 lines**
  — the external-hit-rate accounting DOES engage under the r43 route (banked,
  `serveC_final.log:1356+`).
- **Hygiene**: the EXIT-trap W14 restore GREEN (W14_HEALTH_OK 10:58:07Z + W14_GEN_OK
  + W14_FINAL rc=0 + W14_RESTORE rc=0 10:58:14Z, radiance-test health-200 on
  /v1/models identity); zero oom/kill lines; zero kernel faults; foreign containers
  untouched; the arc container removed by the leg's own recipe. Bank born-redacted
  (ONE class: the main-LAN form 32 hits across 4 serve members -> `<rig-addr>`,
  full-bank residue 0; `results/REDACTION-2026-12-11-p77-r394h.md`).

## THE FAIL SET — the honest six

1. **A_CHURNSCORE (cell A)** — `p1 nonascii=5 distinct=1 trans=0 class=coherent |
   p2 nonascii=156 distinct=6 trans=29 class=SALAD answer=4 | p2_ct=512 |
   contract=BROKEN`. Pass 1 coherent; pass 2 a full multilingual salad to the 512
   cap. The ninth defect's CONTENT residue: the route now works, the base is clean
   (cell B), so the salad is the **live post-transfer consumer class** (the
   load-side assembly/blend/seed application — the r409b candidate set).
2. **A_CHURNSCORE label, cell C position** — `p1 coherent answer=1399 | p2 SALAD
   answer=9 | p2_ct=512 | contract=BROKEN`: the same class on the probe cell.
   NOTE (carried convention defect, honest record): `churn_cell()`'s gate echoes
   carry hard-coded `A_*` labels while the function serves BOTH cells (the r394g
   runner's own convention, carried verbatim by the derivation); the per-cell
   attribution is the call position + the corpus dirs (`churn/` vs `cellC_churn/`).
   The count is exact — one FAIL increment per cell.
3. **A_EXTHR (cell A)** — every `External prefix cache hit rate` line in cell A's
   window reads 0.0% (123 lines). HONEST REFINEMENT over the pre-bank hypothesis:
   the "route never ticks the CS-path logger" reading is REFUTED by cell C's 2.9%
   x7 on the same image/kit/route — the accounting DOES tick. Cell A's all-zero
   window is a per-cell window/accounting artifact (the 10s-window denominator
   class), a capture point for the NEXT leg; the FAIL stands as gated for cell A.
4. **A_MIX1LOAD (cell A)** — MIX1 loads NA: zero loads through the mix-churn arm
   (the CPU-LRU eviction/refresh class, open — distinct from the salad class).
5. **C_FM2 / 6. C_FM3 (cell C)** — zero fm2/fm3 captures despite `[r43xfer]` x2,
   loads_c=2, and churn_cum_c=402566 in the cell C serve log. **ROOT-CAUSED THIS
   SESSION — a PROBE-SEAT defect, NOT a seam verdict**: the stock caller
   (`lmcache/v1/gpu_connector/xpu_connectors.py` to_gpu/from_gpu) invokes
   `device_ops.multi_layer_kv_transfer(...)` — the `DeviceOps` INSTANCE attribute,
   which the fork's own e01 wheel patch binds at `ensure_native` time
   (`setattr(self, _op, getattr(torch_ops, _op))` over the r43-wrapped module
   function object, `external_patches/lmcache/patches/e01-xpu-platform-ops.patch:56`).
   The FM probe wraps the `torch_ops` MODULE attribute — the live call never
   passes through it. The r414 offline proof's "zero-capture = no transfer ran"
   law does NOT transfer to the live path (the offline proof called through the
   module attr). [r43xfer] x2 + loads_c=2 PROVE the shadow transfers ran; the
   probe simply had no seat. Fix: wrap the DeviceOps instance attribute
   post-`ensure_native` (or the `bind_native` walk) — next leg's cell C.

## WHAT THE LEG ESTABLISHES

The four-legged contract of the 2026-12-10 owner directive now reads: the OFFLINE
seam byte-true (r414, 17/17), the ROUTE engaged (KVFMT/STRIDED/FORM/XFER x2), the
LOAD FIRED x2 with survival + seed-drop quiet, the BASE clean (cell B byte-identical,
pool delta exact) — and the remaining defect ISOLATED: the pass-2 SALAD is born in
the live post-transfer consumer, downstream of a byte-true seam and a clean base.
The ONE instrument that could have split consumer-vs-live-seam live (the FM2/FM3
byte-fidelity probe) sat one bind-site short — its seat fix is the next increment's
first act, then the p2-SALAD hunt on real live captures.

## NEXT

1. The FM-probe seat fix (wrap the `DeviceOps` instance attribute — the
   `ensure_native`/`bind_native` post-hook, NOT the module attr) -> cell C re-run
   for the LIVE store/load byte-fidelity verdict.
2. The p2-SALAD hunt with live captures: the r409b consumer candidate set
   (load-side assembly/blend/seed application) — cell B clean + seam byte-true
   offline narrow it further.
3. The EXTHR window-accounting capture point (why cell A's window stayed 0.0%
   while cell C's ticked 2.9%).
4. MIX1LOAD: the CPU-LRU/refresh class on the mix arm.
5. Then the standing chain: per-lane LMC matrix (fp8/mxfp8/mxfp4/mxk8v4) -> the
   dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg -> P7.8/P7.8b/P7.9
   (the WIDENED all-models precondition) -> P7.10 (the LAST phase).
