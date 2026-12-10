# VERDICT — r394d: the qwen4 churn-cell re-leg on p74n ran to an HONEST
# RED at the SIXTH first-execution defect (the load-path fp8 pool write)

**Date**: 2026-12-09 (verdict RED `GATE_FAIL=4` 22:47:28Z)
**Leg**: P7.7b (the qwen4 LMC lane repair, the all-models LMC directive)
**Result**: **HONEST RED — the deepest qwen4 LMC cell ever run, the
first leg to reach the LOAD path, and the sixth defect located live and
root-caused to the exact line** — the honest-RED-locate-fix-iterate
chain. THE FIFTH FIX IS LIVE-PROVEN (the mamba tier stored for the
first time: 32 store events, zero refusals) and cell B the LMC-off
control ran GREEN end-to-end. The death is the load path's FIRST
RUNTIME EXECUTION: torch-XPU ships no `index_copy_xpu` kernel for
`Float8_e4m3fn`, and the kit's `to_gpu` wrote the fp8-typed idx pool
through the dtype-typed `index_copy_` — both TP workers died, the
engine went fatal, every post-churn request 500'd.

## THE SIXTH DEFECT (located live, root-caused to the exact line)

The first AUTHORIZED external lookup of any lane (the mamba CPU tier
populated for the first time → the joint prefix lookup authorized a
retrieval for the first time) ran the load path's first runtime
execution, and both TP workers died at 22:31:34Z:

```
NotImplementedError: "index_copy_xpu" not implemented for 'Float8_e4m3fn'
  File ".../vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py", line 1457, in to_gpu
    _tt.index_copy_(0, ids, rows)
```

The chain (every frame in the banked traceback): the kit's
`start_load_kv` :3516 → the idx engine `retrieve` →
`cache_engine.py:939 batched_to_gpu` → the kit's `to_gpu` :1465 →
:1457. The main-attn tier (uint8-typed, `kv_dtype=torch.uint8` in the
boot metadata) and the mamba pool writes (uint8-viewed at :1208) ride
the byte path torch-XPU supports; **the idx tier is float8_e4m3fn-typed
under the r372 champion idx posture, and its load-side pool write hit
the missing kernel**. The store side gathers OUT of the pool
(`index_select` — reads work on any dtype); only the load-side write
dies. This defect could not surface before r394d because no lane had
ever reached the load path — the register chain (five defects) and the
empty-tier era stood in front of it.

**The fix class (r405, authored next)**: route the copy through the
uint8 byte view — fp8 itemsize == 1 (the r393 itemsize law), so the
byte view is shape-identical and the copy moves the same bytes; the
uint8 `index_copy_` is the proven-working class (the main-attn pool
writes). The bfloat16 idx posture (the unset lane) keeps working through
the same byte view (itemsize 2, shapes match in bytes).

## CELL A'S GREEN DELIVERABLES (the deepest ever, all live-proven)

- `R394D_A_BOOT_OK` health-200 22:19:55Z + `R394D_A_IDENTITY_OK` — the
  first boot on the r402-carried p74n.
- **THE FIFTH FIX LIVE ×2 TP RANKS**: `R394D_A_R402CENSUS_OK` — the
  register-time per-layer measurement fired ("arc r402 seed sizing: 31
  mamba layers, per-chunk true page sum 17399808 B", obj row 15,432 →
  15,104 B/token) + `R394D_A_SEEDMIS_QUIET` — ZERO seed-size
  mismatches, **the 232-refusal era closed** + `lockstep_skip_lines=0`
  banked (no skips — the stores succeeded).
- **THE MAMBA TIER STORED FOR THE FIRST TIME**:
  `R394D_A_CHURNSTORE_OK` ×32 store events (the probe's prefix chunks
  through the lag-path capture + the mamba → idx → attn flush replay).
- `R394D_A_POOL_OK` 316,888 tokens — the six-generation LMC-on record
  (r388/r392/r394/r394b/r394c/r394d identical); churn target
  self-calibrated 396,110.
- The full census set + the r400 pool-view window + the fail-loud sets
  all QUIET (the r398/r396/p628/geometry/vacuity/retrieve-mismatch
  gates every green) + `R394D_A_ALIGNMODE_OK` (the new audit-law
  assert: `'mamba_cache_mode': 'align'` in the args echo).
- The battery + warm-rehit byte-identical; `R394D_A_ACCEPT_OK` IN the
  r383 band (lines=10 accepted=29 rates_n=3 mean=2.61 pos1=0.778) —
  the widened acceptance traffic (24 prompts, the B_ACCEPT lesson)
  held the sample at 10 windows on both cells.
- **THE WIDENED PROBE WORKED EXACTLY AS DESIGNED**: the pass-1 native
  record COMPLETED (completion_tokens 172, the KNOWN ANSWER 1400
  present — the r394c record was cut mid-reasoning at max_tokens 64
  before the answer; the 512 cap fixed the instrument).
- `R394D_A_LOADVACUITY_OK` — the two-sided vacuity control held: zero
  load events through the whole native phase (battery + warm-rehit +
  the entire 402,566-token churn).
- `R394D_A_STOREWORKER_OK` ×2 — the read re-pointed POST-CHURN per the
  r394c timing lesson: the gate went green first-try this leg.
- `R394D_A_LOADEQ_OK` — every fired load event carries idx == attn
  (the lockstep invariant; the single load event that fired before the
  death carried the equality).

## THE FOUR FAILs — every one the sixth-defect death cascade

1. `R394D_A_CHURNLOAD` — loads=0 after pass 2 (the engine died AT the
   first authorized load: the load event for the idx tier fired its
   INFO line — one line, idx==attn equality recorded — then the write
   raised; pass 2's request 500'd with an empty response).
2. `R394D_A_CHURNSCORE` — the LMC record is the empty response body
   (native carries 1400; lmc empty) — the cascade, not a new class.
3. `R394D_A_MIX1` — the mix arm's probes hit the dead engine
   (PARSE_FAIL on the 500 body; MIX m1/m2 NA).
4. `R394D_A_TRACEBACK` — 6 tracebacks in cell A's serve log (the
   NotImplementedError x2 workers x the fatal + the async output
   handler) — every one the sixth defect, zero unexpected classes.

The engine-death class is new relative to r394c (which recomputed
natively); r394d DIED — proof the load path was actually entered for
the first time (the instrument's one load-event line + the traceback's
`start_load_kv` frames are the entry record).

## CELL B (the LMC-off control) — GREEN end-to-end

`R394D_B_BOOT_OK` 22:45:11Z + identity + pool 323,205 (the r386 record
EXACTLY) + `R394D_B_ACCEPT_OK` (mean 2.61 pos1 0.778, identical to
cell A — the A/B axis is LMC ONLY) + the full LMC-absence proof set +
`R394D_B_ALIGNMODE_OK` (the control carries the same align mode) +
`R394D_B_W13B_OK` + the graph-cell records + zero kernel faults + oom
0. The image + the champion posture + the spec+graph lane PROVEN; cell
A's death is LMC-load-specific.

## Hygiene

The EXIT-trap W14 restore GREEN (radiance-test Up, health-200 verified
post-leg; the rig left on the incumbent, no arc container running, no
foreign container touched). The bank born-redacted: 17 occurrences in
THREE classes (the oneCCL DP-group banner `mq_connect_ip` ×3 + the
APIServer access-log client class at the main-LAN form ×7 + the SAME
access-log class at the docker-network host form ×7 — the second
source address CAUGHT BY THE STAGED leak_sweep RE-RUN after `git add
-f`, the exact r394c lesson repeated: the assembler's single-form
residue sweep missed it, the sweep is the arbiter), byte-exact
binary-mode, full-bank residue 0 for BOTH address forms,
[`results/REDACTION-2026-12-09-p77-r394d.md`](../REDACTION-2026-12-09-p77-r394d.md).
The as-run runner banked byte-identical (md5 `09fdb8df`, first-ever
tracked this PR). The leg tarball md5-verified rig-side before the
pull; the runner md5-verified rig-side in SEPARATE ssh calls (the
ssh-ship-race law). The banked `*.log` members `git add -f`'d.

## The sixth-defect register chain (now six, each one site deeper)

r388 (the wrapper-blind walk, fixed r389) → r392 (the dtype
element_size death, fixed r393 itemsize) → r394 (the whole-storage
pool view, fixed r398) → r394b (the page-row stride, fixed r400) →
r394c (the mamba obj row sizing, fixed r402 — **PASSED LIVE this
leg**) → r394d (the load-path fp8 pool write, fixed r405 next).

## Bank members (55)

The full leg capture: leg.log (the as-run gate record), both cells'
boot/serve logs + the census windows + the churn corpus (churn/ +
churn2/, 110 probes each) + the pass outs + the load-event records +
the acceptance traffic + the pool + process-env + RAM + throughput
censuses + the as-run runner + this VERDICT + SHA256SUMS.

## NEXT

The r405 fix (the uint8-view pool write at the kit's `to_gpu` :1457 —
the same class as the store side's byte path), gated locally (py_compile
+ ruff baseline + the full diff read end-to-end + the structure probe),
then the p74o CONVERGED image build (the improvement-convergence law: a
re-leg on p74n dies at this same write), then the r394e re-leg with THE
LOAD FIRES as the target — every gate this leg carried stays, the
churn-cell arithmetic proven, the score-level contract proven (the
native record carries 1400), and the widening directive banked: the
LMC-green set spans ALL MX and FP8 lanes (fp8/mxfp8/mxfp4/mxk8v4 — the
fix must be dtype-general so the MX lanes inherit it), then the dense
qwen3.8 churn-cell load proof (the zero-ring expectation), then the NEW
gemma LMC leg, then P7.8/P7.9/P7.10.
