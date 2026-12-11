# R394G VERDICT — THE NINTH DEFECT LOCATED LIVE (honest RED, GATE_FAIL=11)

- **Leg**: `r394g_lmc_releg_p74q` — the qwen4 LMC re-leg + the FM2/FM3
  seam probe on the p74q CONVERGED image (`vllm-arc:v0.30.0-b70-p74q`,
  fork sha 5b724a4f, built by r411, carrying the r410 eighth-defect fix).
- **Launched**: 2026-12-10T23:18:41Z · **Verdict**:
  `R394G_LMC_VERDICT RED GATE_FAIL=11 ... 2026-12-11T00:33:50Z` (leg.log:358).
- **Champion posture** throughout: the r370 fp8 main-KV + the r372 fp8 idx +
  PLE 15 GiB + mamba align + the r386 FULL_DECODE_ONLY graphs + W13B armed.
- **Hygiene**: the EXIT-trap W14 restore GREEN (W14_HEALTH_OK 00:38:17Z +
  W14_GEN_OK + W14_FINAL rc=0 00:38:23Z); radiance-test / vxk-arc3-builder /
  litellm-proxy untouched; zero oom/kill lines (R394G_RAM_OK); zero kernel
  faults (R394G_KHEALTH_OK); the bank born-redacted in TWO classes (the
  main-LAN form x46 in 4 serve logs -> `<rig-addr>`; the container-bridge
  form x35 in 3 serve logs -> `<rig-addr2>`; full-bank residue
  0 for both); the tarball md5-verified BOTH sides in SEPARATE ssh calls
  (832dd9b7834ace9a7f3159f75fcd9d8c).

## THE PRIMARY DELIVERABLE — the ninth defect, root-caused live

The leg's capture points decomposed the zero-load class completely. The
chain (every frame banked verbatim in `serveA_final.log:741-762` + the
follow-on at `:817`; 348 tracebacks cell A / 182 cell C):

1. The kit's register walk (`vllm_v1_adapter.py`) hands the byte-true
   r410 5-D views `(301, 1152, 1, 2, 256)` to
   `gpu_connector.initialize_kvcaches_ptr` — the adapter's own
   register-time assert window is QUIET (R394G_A_R43VIEW_QUIET: the
   view construction held; the defect is NOT in the kit view).
2. **The stock REGISTER-time recovery** —
   `lmcache/v1/gpu_connector/gpu_connectors.py:137-145`:
   `self.kvcaches = attempt_permute_to_contiguous_view(self.kvcaches)` —
   **re-sorts the strided kit views BEFORE discover() ever sees them**.
   The size-1 head axis of the unflatten+permute view carries the
   torch-2.13 natural stride bs*row = 589,824 (the quirk the r410 proof
   documented), which EXCEEDS the token stride 512, so the descending
   stride sort moves NH dim-2 -> dim-1: the recovered form
   `(301, 1, 1152, 2, 256)` strides `(6893568, 589824, 512, 256, 1)`,
   accepted as dim-0-padded (data_ptr preserved — metadata-only).
   THIS SITE was the census member the r410 seam survey missed: the
   r410 guard was calibrated on the UNRECOVERED view form because the
   r409b probe captured the register hand-off, not the connector's own
   transform.
3. At the first store, `from_gpu` (`xpu_connectors.py:240`) passes
   `self.kvcaches` (the recovered set) to `_initialize_pointers` ->
   `normalize_kv_and_discover_format` (`utils.py:212`) ->
   `detect_format` (`detection.py:47`) — whose own recovery pass is
   idempotent — then the kit's `_arc_discover` runs. The r410 guard's
   token-stride pin `int(_s[1]) == 2 * _hs` reads 589,824 != 512:
   **the recovered form falls past the kit guard to stock discovery**,
   which returns None for the strided dim-1 form ->
   `ValueError: unsupported kv_caches structure for EngineType.VLLM`
   (`detection.py:68`).
4. The store call dies INSIDE the kit's lagged-store wrapper
   (`vllm_v1_adapter.py:4906` — "Lagged attn store failed ... later
   lookups recompute"), so the workers SURVIVED and the mamba + idx
   engines kept storing (20 "Stored" lines per churn pass). Every
   LATER store hits `_initialize_pointers`' early return (the device
   pointer was cached BEFORE the failed discovery) and dies on
   `AttributeError: 'VLLMPagedMemXPUConnectorV2' object has no
   attribute 'engine_kv_format'` — the two-traceback pattern.
5. **Net: ZERO attn-tier external stores ever fired -> zero loads ->
   zero [r43kvfmt]/[r43xfer] announces** — the KVFMT/XFER/CHURNLOAD/
   MIX1LOAD/FM2/FM3 FAILs are ALL this one root cause.

**Why the dense lane never hit this**: its CONTIGUOUS views carry the
d1/d2 stride TIE (both 2*HS) so the recovery's sort is the identity —
the recovered form equals the handed form and the r410 guard passes
(the 295 historical dense banks carrying [r43kvfmt] prove the chain
fires when the form survives).

**The definitive upstream narrowing** (cell C): `[fmwrap] installed
shadow=True` fired x3 (TP0/TP1/EngineCore — `fm_capture_lines.txt`)
while `[fm2]`/`[fm3]` stayed ZERO: the probe wrap landed exactly at the
seam and NO transfer ever ran — the crash is UPSTREAM of the transfer,
at discovery. The r410 shadow-install disposition is now presence-wise
closed: the wheel-hook chain installs the shadow and the probe wrap on
this image class; the transfer op simply never fires.

## The honest FAIL decomposition (all 11, `leg.log`)

| # | Gate | The class |
|---|------|-----------|
| 1 | R394G_A_CHURNLOAD | the ninth defect: zero stores -> zero loads |
| 2 | R394G_A_KVFMT_PRESENT | kvfmt=0 strided=0 — the guard never accepted the recovered form |
| 3 | R394G_A_XFER_PRESENT | zero [r43xfer] — no transfer ever ran |
| 4 | R394G_A_MIX1LOAD | same root cause: nothing stored -> nothing to load (m1/m2 arithmetic NA, the mask-depth law) |
| 5 | R394G_B_ACCEPT | pos1=0.7470 vs the 0.75 band — 0.003 below, the native noise class (r394f precedent; cell A in band 0.7590) |
| 6 | R394G_A_CHURNLOAD (cell C re-fire) | same root cause under the probe |
| 7 | R394G_A_CHURNSCORE (cell C re-fire) | contract=BROKEN on the 512-CAP term: p2 coherent repetition loop, both answers 1400 — the NATIVE degenerate run-to-cap class, NOT salad (the contract's third leg caught exactly what it was built to catch; cell A's identical churn ran 502 = in band) |
| 8 | R394G_C_FM2 | zero store transfers (upstream crash) |
| 9 | R394G_C_FM3 | zero load transfers (upstream crash) |
| 10 | R394G_A_TRACEBACK | 348 — the crash chain itself, banked evidence |
| 11 | R394G_C_TRACEBACK | 182 — the same under the probe |

## The green set (99 OK gates)

- **Cell B — the LMC-off control, FULLY GREEN end-to-end** (the
  2026-12-10 compare-test law: the base proven corruption-free — any
  corruption isolates to the LMC path): boot + the full LMC-absence
  proof set + pool 323,205 the r386 record EXACTLY (the NINTH
  consecutive generation) + `ab_pool_delta` -6,317 EXACTLY the r388
  record + BYTE-IDENTICAL generations across LMC-on/LMC-off + warm-rehit
  BYTE-IDENTICAL. The only cell-B FAIL is the acceptance 0.003-band miss
  (honest, noise class).
- **Cell A mechanical set**: BOOT_OK 23:31:05Z + the census set 11/31/11
  x2 + the battery + the r398/r400 fail-loud sets QUIET + CHURNSTORE x20
  + R402CENSUS x2 + STOREWORKER x2 + SEEDGUARD_QUIET x2 (the r407 fix
  green a FIFTH consecutive leg) + LOADEQ/LOADVACUITY + A_ACCEPT 0.7590
  in band + **CHURNSCORE contract=HELD** (markers.txt:39 — p1/p2 both
  coherent, both answers 1400, CT2C=502 — VACUOUS green: no load ever
  served pass 2, native recompute; the score-level identity contract
  remains UNTESTED against a real load until the fix lands).
- **Cell C green**: BOOT_OK with the overlay mounted (the image bytes
  untouched) + IDENTITY + FMWRAP_OK x3 + SEEDGUARD_QUIET under the
  probe.
- **The preflight set**: MANIFEST_OK (the p74q quintet) + the third kit
  gate (the r410 detector md5 pinned on the image bytes) +
  OVERLAY_OK + SERVESCRIPT_OK + PLESTORE_OK + NLAYERS/MTPCFG/FACOUNT.

## The fix (authored in the working tree as the r412 increment)

Extend the kit detector guard (`lmc_kvfmt_detector.py`) to accept BOTH
singleton-NH positions — `_nh2` keeps the r410 triple EXACTLY (NH at
dim 2, token stride s1==2*HS); `_nh1` adds the stock-recovered form (NH
at dim 1, token stride s2==2*HS, shape[1]==1) — and canonicalize the
dim-1 form back with a METADATA-ONLY `permute(0, 2, 1, 3, 4)` (data_ptr
preserved; the r396 silent-copy law forbids reshape on the strided
class), so `get_num_blocks`/`get_block_size` (which dispatch through
the format spec on the RETURNED canonical structure, utils.py:333/:344)
read 301/1152 instead of a wrong block size. The downstream transfer is
pointer-form-blind (the shadow + the FM probe impose the layer shape
over RAW POINTERS), so the fix is CONTAINED TO THE DETECTOR FILE. The
announce gains a `form=dim2|dim1rec` tail (the re-leg presence gate).

Construction proof (`tools/ar/r412_strideproof.py`, the r410 precedent
upgraded): replays the exact banked geometry through the REAL stock
`attempt_permute_to_contiguous_view` + the REAL `detect_format` on the
p74q image's own environment — the r410 installed bytes raise the
ValueError (the crash replay), the r412 bytes return TWO_HS + the
canonical set; byte-equivalence across the recovery+permute; the
store-time periodicity; the dense/Tq regressions.

## NEXT

The r412 fix increment (the proof banked + the kit commit) -> the p74r
CONVERGED image build (the needle set derived per the r397 law + the
local embedded-assert dry-run) -> the r394h re-leg on it (the churn
cell + THE LOAD with the score-level identity contract + the
[strided=True form=...] + [r43xfer] presence gates + the FM2/FM3 seam
fidelity) -> the per-lane LMC matrix per the all-MX-and-FP8 directive
(fp8/mxfp8/mxfp4/mxk8v4) -> the dense qwen3.8 churn-cell load proof ->
the NEW gemma LMC leg -> the multimodal + compile-lane rungs -> P7.8
the faces battery -> P7.8b the professionalization sweep -> P7.9 cert
(the WIDENED all-models precondition) -> P7.10 the docs-currency final
phase (the LAST phase).
