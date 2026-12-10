# VERDICT — r394e: the SIXTH qwen4 LMC re-leg — **HONEST RED** — THE LOAD FIRED (the first actual LMC retrieval on any lane) and the SEVENTH first-execution defect located live, one site past the r405 fix

**Leg**: `tools/ar/r394e_lmc_releg_p74o.sh` (md5 `929a8cafeadf0ab31ba03730e49fb42c`,
2151 lines, the count-asserted derivation from the r394d runner — every gate
byte-identical, only the image identity + the pins + the story header moved)
**Image**: `vllm-arc:v0.30.0-b70-p74o` (the r406 build @ fork_sha
`6281109abd73a764179be7429bb4136c20d39298`, p74n parent `9e0cbbe1`,
p74m grandparent `9f644424`, p74l great-grandparent `50c4f075`;
installed kit adapter md5 `ecddffc99a178f4b9c4484169279e90a`, 5,335 lines)
**Run window**: 2026-12-10 13:24:04Z → 14:05:40Z (verdict), W14 restored
14:10:14Z rc=0
**Gates**: 104 `R394E` lines — 88 `_OK` + 12 `_QUIET`/`_GONE` + **3 honest
FAILs** (every one the death cascade of the seventh defect) + the verdict

```
R394E_LMC_VERDICT RED GATE_FAIL=3 CELL_A=lmc_tokens_316888_loads_2_MIX_m1_NA_m2_NA CELL_B=lmcoff_tokens_323205 2026-12-10T14:05:40Z
```

## THE HEADLINE — THE LOAD FIRED

**R394E_A_CHURNLOAD_OK (THE LOAD FIRED x2)** — the churn cell's non-vacuity
gate: `LMCache load event: req=cmpl-9412e05cc6225634-0-8b261bf3 attn=12672
idx=12672 extras=0 tokens` x2 TP ranks at 13:49:47Z — **the first actual LMC
retrieval any lane has ever recorded**. The full path ran end-to-end for the
first time: register → store (32 mamba-tier events, the 232-refusal era
closed) → the joint prefix lookup authorizing a retrieval for the first
time → the retrieve → the r405 byte-view idx-pool write (**the r394d death
class CLOSED — the banked `NotImplementedError: "index_copy_xpu" not
implemented for 'Float8_e4m3fn'` did not fire; the write landed**) → the
load events on both ranks, with **R394E_A_LOADEQ_OK: idx == attn on every
fired load** (the lockstep store/retrieve invariant held) and
**R394E_A_LOADVACUITY_OK** proving the instrument fires only when the
external path actually serves (zero loads through the whole native phase:
battery + warm-rehit + the 402,566-token churn).

## THE SEVENTH DEFECT — located live, root-caused to the exact line

One second after the load events fired, both TP workers died:

```
RuntimeError: Mamba seed size 17399808 != expected 17776640
for req cmpl-9412e05cc6225634-0-8b261bf3   (x2 TP ranks, 13:49:47Z)
```

The arithmetic is the r394c class, one site deeper, on the **retrieve**
path: the store side seeds by the r402 register-measured per-layer TRUE
page sum (30 GDN × 573,440 + the PLE singleton 196,608 = **17,399,808**
B/chunk — proven live this leg by `R394E_A_R402CENSUS_OK` +
`R394E_A_SEEDMIS_QUIET`, obj row 15,432 → 15,104 B/token); the
load-side expected-size derivation at the kit's retrieve block
(`vllm_v1_adapter.py:3614`) still used the **LEGACY uniform product**
`_mamba_page_size_bytes × len(_mamba_layer_names)` = 573,440 × 31 =
**17,776,640** — the PLE page delta 376,832 B made every loaded seed look
undersized and the r31 fork-delta guard (undersized = hard error, the
fail-loud design doing exactly its work) killed both workers. A defect that
could not surface before r394e because the five register defects and the
r405 load-path write stood in front of it.

**The fix — r407 (banked alongside this leg in
`results/2026-12-10-p77-r407-seed-expect/`)**: ONE site — the load side now
reads the SAME register-time sum the store side parked on the connector
(`seed_page_bytes_sum`, the r402 attribute), with the legacy product kept as
the exact fallback (the r402 exception path; byte-identical on uniform
pools where the sum EQUALS the product — every dense-GDN lane). Probe-proven
GREEN ×19 gates: the banked raise reproduced on-command, the fixed
expectation derived, every fallback shape falls to legacy, the uniform lane
byte-identical, and the seed-write consumer (`_lmc_seed_write`'s per-layer
`pg.numel()` slicing — the twin of `_lmc_snap_boundary`'s own collection)
consumes exactly 17,399,808 on the qwen4 page vector — **no eighth site
behind this one** (probed, not assumed).

## Cell A's GREEN deliverables (the deepest register-chain proof ever)

- `R394E_A_BOOT_OK` health-200 13:38:01Z (~14 min, the fastest boot of the
  chain) — the champion posture verbatim: fp8 KV + fp8 idx (the r372
  resolver) + the PLE 15 GiB tier + mamba align (asserted:
  `R394E_A_ALIGNMODE_OK`) + MTP k=3 index-share + the r386 graph posture
  (FULL_DECODE_ONLY x4, W13B armed x2)
- The full register census set x2 TP ranks: `R394E_A_CENSUS_OK` (11 attn
  tensors) + `R394E_A_MAMBA_CENSUS_OK` (11/31) + `R394E_A_IDXWALK_OK` (the
  third-class walk) + `R394E_A_IDXREG_OK` (11 idx tensors) +
  `R394E_A_IDXPOOL_OK` (the idx engine pool) — the 11/31/11 census
  re-derived and measured live
- `R394E_A_R402CENSUS_OK` + `R394E_A_SEEDMIS_QUIET` — the fifth fix
  LIVE-PASSED for the second consecutive leg (register measured every
  mamba layer's true bytes; zero seed-size mismatches)
- The r398/r400 fail-loud sets QUIET + `R394E_A_POOLVIEW_OK` (the strided
  pool-view window, the r394b death site) +
  `R394E_A_OLDSTRIDE_GONE` + `R394E_A_DENSEFALLBACK_GONE`
- `R394E_A_P628_OK` + `R394E_A_LCM_QUIET` + every geometry guard QUIET
  (12 `_QUIET`/`_GONE` gates)
- The battery + warm-rehit BYTE-IDENTICAL (the native cache-hit path
  unchanged); `R394E_A_ACCEPT_OK` IN the r383 band (lines=10 mean 2.56
  pos1 0.7670, avg 51.9%) — the draft acceptance undisturbed by the whole
  register/store/load chain
- `R394E_A_CHURNSTORE_OK` x32 store events — the mamba tier stored through
  the lag-path capture + the mamba → idx → attn flush replay
- `R394E_A_STOREWORKER_OK` x2 (the read POST-churn per the r394c timing
  lesson — green first-try)
- The churn arithmetic: cum=402,566 tokens vs pool 316,888 (target
  396,110 = pool×5/4 — the eviction margin MET)

## The three FAILs — every one the death cascade

1. `R394E_A_CHURNSCORE: FAIL` — the pass-2 record came back EMPTY
   (`lmc_ct=''`, the 500 body of the just-died engine; native_1400='1'
   lmc_1400='0'): the engine died AT the load-side guard before any
   completion could stream. The KNOWN ANSWER 1400 IS present in the
   pass-1 native record (the r394d 512-cap fix held) — the score-level
   contract had its native side; the loaded side never got to run.
2. `R394E_A_MIX1: FAIL` — the strict-prefix probe returned nothing (the
   dead engine; the whole MIX churn phase saw `prompt_tokens=0` on every
   probe — the engine was already dead at the guard, so the mixed arm is
   honestly NA: m1/m2 NA in the verdict line).
3. `R394E_A_TRACEBACK: FAIL` — 6 tracebacks in the cell-A serve log (2 per
   TP rank: the guard raise + the worker-death frames — zero unexpected
   classes; the honest count, the same gate r394d honestly failed).

## Cell B — the LMC-off control, GREEN end-to-end

`R394E_B_BOOT_OK` 14:03:23Z + pool 323,205 (the r386 record EXACTLY, the
invariant now SEVEN generations) + `R394E_B_ACCEPT_OK` (mean 2.48 pos1
0.7590, in band) + the LMC-absence proof set (`R394E_B_LMC_ABSENT_OK` x2 +
`R394E_B_ENV_OK` — 4 processes censused, ZERO `LMCACHE_*` lines) +
`R394E_B_W13B_OK` + `R394E_B_SPECCAP_OK` + zero kernel faults, oom 0.
The A/B axis is LMC ONLY: the image + the champion posture PROVEN — cell
A's death is LMC-load-specific.

## The A/B record

- The 3-prompt battery BYTE-IDENTICAL across LMC-on and LMC-off (the
  strongest neutrality signal; deterministic per the r384 law)
- `ab_pool_delta = -6,317` tokens EXACTLY the r388 record — the LMC
  memory cost invariant, stable across FOUR image generations
  (r388/r394/r394b→p74m, r394c→p74m, r394d→p74n, r394e→p74o)
- Acceptance pair both in band (A 2.56/0.7670 vs B 2.48/0.7590)

## Hygiene

- W14 (radiance-test) was stopped by the leg (the leg owns host port
  8000); the EXIT-trap restore GREEN rc=0 14:10:14Z, W14 health-200
  verified post-leg, identity `qwen3.8-flashnext`; the rig left on the
  incumbent, no arc container running, no foreign container touched
- The bank born-redacted: 45 occurrences in TWO classes (the main-LAN
  form x24 → `<rig-addr>` + the docker-network host form x21 →
  `<rig-addr2>`), byte-exact binary-mode pass, full-bank residue 0 for
  BOTH forms — `results/REDACTION-2026-12-10-p77-r394e.md` (describe-only)
- The leg tarball + the runner md5-verified rig-side in SEPARATE ssh
  calls (the ssh-ship-race law); ship and launch in separate calls

## The register→load chain, now SEVEN

r388 (wrapper-blind walk, fixed r389) → r392 (dtype element_size, fixed
r393 itemsize) → r394 (whole-storage pool view, fixed r398) → r394b
(page-row stride, fixed r400) → r394c (mamba obj row sizing, fixed r402)
→ r394d (the load-path fp8 pool write, fixed r405 byte-view — **PASSED
LIVE this leg: the load events fired**) → **r394e (the load-side seed
expectation, fixed r407)** — each defect one site deeper; the load path is
now exercised end-to-end through the load events, and the next leg's
target is the completed pass-2 generation from the loaded state (the
score-level contract) + the mixed-source arm.

## NEXT

The p74p CONVERGED image build carrying the r407 kit (the
improvement-convergence law: a re-leg on p74o dies at this guard — the
banked traceback the proof), then the r394f re-leg where THE LOAD FIRES
and the pass-2 record CARRIES 1400 (the score-level identity contract) +
the mixed-source arm + every r394e gate, then the per-lane LMC matrix (the
MX menu: fp8/mxfp8/mxfp4/mxk8v4 — the r405+r407 fixes are dtype-general
so every lane inherits them), then the dense qwen3.8 churn-cell load proof
(the zero-ring expectation), then the NEW gemma LMC leg (the
excluded-layer register census + the gemma skin law), then the multimodal
+ compile-lane rungs, P7.8 the faces battery, P7.9 cert (the WIDENED
all-models precondition), P7.10 the docs-currency final phase (the LAST
phase).

(r394e) (2026-12-10)
