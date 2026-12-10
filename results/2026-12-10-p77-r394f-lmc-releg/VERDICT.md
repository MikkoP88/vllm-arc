# r394f — the SEVENTH qwen4 LMC re-leg on p74p: THE SEVENTH DEFECT CLOSED LIVE; THE EIGHTH LOCATED (the retrieved-content class); honest RED GATE_FAIL=3

- **Leg**: `tools/ar/r394f_lmc_releg_p74p.sh` (md5 1fd9162a7176d5ed30c6a3472287971f, derived from the r394e as-run runner by count-asserted transformation, 41 proven reps + the new seed-guard gate; bash -n clean; the end-to-end intentional diff read in full)
- **Image**: `vllm-arc:v0.30.0-b70-p74p` (fork_sha c95a9744, built_by r408, parent p74o 6281109a) — the manifest quintet + the r407 kit (7454b639) + the serve vehicle c02fa7a2 all verified in place at boot
- **Run**: 2026-12-10T15:42:40Z → verdict 16:33:51Z; W14 EXIT-trap restore GREEN (health-200 + one real generation, 16:38:18Z); the rig left on the incumbent radiance-test

## THE HEADLINE GREEN: the seventh defect closed live

The r394e death site — the load-side seed guard that killed both workers one
second after the first load event any lane ever fired — **PASSED LIVE**:

- `R394F_A_CHURNLOAD_OK` — THE LOAD FIRED x2 TP ranks (req
  cmpl-b9b2939ee9b1c502-0-97096bb0, 16:08:23Z): **attn=12672 idx=12672
  extras=0 = 11 chunks x 1152 tokens, a FULL-CHUNK-BOUNDARY span** (the
  boundary law held on the load), and **the workers SURVIVED the load** —
  the pass-2 request ran to its full 512-token completion cap, not the
  r394e empty-500-body death
- `R394F_A_SEEDGUARD_QUIET` — ZERO `Mamba seed size` raises post-churn
  (the r394e death signature ABSENT: the load-side expected-seed derivation
  reads the connector-parked r402 register sum — the r407 fix live-proven)
- `R394F_A_LOADEQ_OK` — every fired load event carries idx == attn
- `R394F_A_STOREWORKER_OK` x2 (read post-churn), `R394F_A_CHURNSTORE_OK`
  x32, `R394F_A_R402CENSUS_OK` x2 (17,399,808 B/chunk — the fifth-fix
  arithmetic, passed live the THIRD consecutive leg),
  `R394F_A_SEEDMIS_QUIET`, `R394F_A_LOADVACUITY_OK` (zero load events
  through the whole native phase — the instrument honest)

Every earlier fix re-proven live: the 11/31/11 censuses, the idx register
+ idx pool (the third cache class), `POOLVIEW` per-group strided regions,
`LEGACYBRANCH` gone, `ALIGNMODE` (mamba_cache_mode=align), the champion
posture verbatim (fp8_e4m3 main-KV + fp8 idx + PLE 15 GiB + FULL_DECODE_ONLY
graphs x4 + W13B armed x2), the battery + warm-rehit BYTE-IDENTICAL, pool
316,888 (the LMC-on record), boot 15:56:48Z.

**Cell B GREEN end-to-end** (the LMC-off control): boot 16:31:33Z, the
full LMC-absence proof set, pool 323,205 — **the r386 record EXACTLY, now
EIGHT consecutive generations**, acceptance in band (mean 3.00 pos1
0.8750), `ab_pool_delta -6,317` EXACTLY the r388 record (four image
generations stable).

**The register→load chain: SEVEN defects, ALL SEVEN fixed and now
live-proven end-to-end** — register → store → lookup → retrieve → pool
write → seed expectation → **survived serving**. The mechanical era is
CLOSED.

## THE EIGHTH DEFECT LOCATED LIVE: the retrieved-content class

`R394F_A_CHURNSCORE: FAIL` — the score-level identity gate caught it
exactly as designed: the pass-2 (LMC-loaded) record ran the full 512
tokens as **TOTAL MULTILINGUAL SALAD from token 1** (2,457 bytes of
mixed-language token garbage) while the pass-1 native record is clean
reasoning carrying the KNOWN ANSWER 1400 (native completion 225 tokens).

**The class**: the load instrumentation is ALL GREEN (the counts, the
sizes, the equalities, the span) but the retrieved-row **CONTENT is
corrupt**. This is NOT the upstream-canon greedy-divergence phenomenon
(the r404 audit: "generation is not bit-exact between a cached and a
fresh run" — which stays COHERENT); this is garbage attention/state from
the first generated token.

**The decisive corroborating record — MIX1**: after the 396,110-token
mix-churn, MIX1 (the probe's first 600 generator words as strict prefix)
fired **0 loads** (the CPU-LRU class — the mix-churn evicted the probe's
CPU chunks) → fully native recompute → **COHERENT** (the manifest
continuation `india-600-8522 india-601-9822 …` echoed cleanly). The
engine post-churn is healthy; **the salad is load-path-specific**, not
churn damage.

**The candidate set** (the store bytes have NEVER been verified against
the pool bytes — the battery/warm-rehit/native phases never load, which
is why a content defect was invisible until the first load-served
generation):

1. **Store-side gather scramble** — the kit's attention-tier `from_gpu`
   gathers fp8 main-KV rows in the wrong layout order (the KV-store
   separate-strides law: k/v arrive with independent layouts) → the
   stored object is garbage, the load faithfully writes garbage
2. **Load-side scatter misplacement** — the retrieved object is right
   but lands in wrong pool slots (the era-matched lmcache v0.5.6
   connector's write path on the `_arc_attn_pool_view` view)
3. **Seed content wrong** — the mamba boundary state retrieved is from
   the wrong chunk/layer order (the store-side collection vs the
   load-side slice order)

**NEXT — the r409 store-verify/load-verify probe pair** (host-side reads
+ torch on the p74p image, no new image needed): (1) after a store
event, read back the stored CPU object bytes and diff against the GPU
pool rows the store gathered (the from_gpu equivalence oracle); (2) after
a load, read back the loaded GPU pool rows and diff against the stored
object; (3) the seed diff. Whichever diff fires NAMES the defect site.

## The other two FAILs (honest records)

- `R394F_A_ACCEPT: FAIL` — pos1 0.7470 vs the 0.75 band (0.003 below),
  measured on the PRE-CHURN native path (zero load events through it —
  LOADVACUITY green proves the phase native); cell B measured 0.8750
  green. Within the historical acceptance noise envelope (the
  single-sample law) but FAIL by the letter — banked honest, no gate
  fudge.
- `R394F_A_MIX1LOAD: FAIL` — 0 loads for MIX1: the mix-churn's
  396,110-token target evicted the probe's CPU chunks (the CPU-LRU
  class; the mamba CPU tier is small by design) OR the local GPU layer
  swallowed the prefix. An instrument-design class: the mix-churn
  target must account for the CPU tier capacity, or the arm re-stores
  before MIX1. The arm short-circuited to m1/m2 NA per design.

## Verdict

**RED GATE_FAIL=3** (`ACCEPT`, `CHURNSCORE`, `MIX1LOAD`) — 100 OK/QUIET
gates. The register→load chain's mechanical era closed live; the serving
content era opens with its first defect located. The honest-RED-locate-
fix-iterate chain continues: r409 probes the content class, the fix
lands, the r394g re-leg proves it.
