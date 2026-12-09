# r394c — the qwen4 LMC churn-cell re-leg on p74m (the FIFTH first-execution defect, HONEST RED — the first fully-booted qwen4 LMC cell ever)

VERDICT (the leg's own gate log):

    R394C_LMC_VERDICT RED GATE_FAIL=6
    CELL_A=lmc_tokens_316888_loads_0_MIX_m1_NA_m2_NA
    CELL_B=lmcoff_tokens_323205 2026-12-09T07:02:53Z

The honest-RED-locate-fix-iterate chain, the fourth consecutive leg: the
re-leg PROVED the improvement-convergence law live again — the p74m
image (r400 kit) passed the register chain the r394b leg died at, cell A
booted to health-200 (THE FIRST FULLY-BOOTED qwen4 LMC CELL, any image,
any leg), the stores fired, the acceptance gate went GREEN under LMC —
and the run located the FIFTH first-execution defect class exactly where
the fail-loud design put the instrument: the mamba MemoryObj allocation
sized every chunk object from `layer[0] page x 31` while the pool's 31
layers are NOT uniform (30 GDN pages + the PLE singleton's short-conv
page), so every mamba store was refused by the kit's own consistency
guard — 232 guarded refusals, ZERO corruptions, the attn+idx tiers stored
cleanly throughout. The located defect is FIXED in the same PR: the r402
per-layer seed-sizing law (bank
`results/2026-12-09-p77-r402-seed-sizing/`).

## THE REGISTER CHAIN (each defect one site further, all four now live-proven PAST)

r388 (the wrapper-blind walk, fixed r389) -> r392 (the torch.dtype
element_size death, fixed r393 itemsize) -> r394 (the whole-storage pool
view on the HMA shared buffer, fixed r398) -> r394b (the page-row stride
at the r398 guard, fixed r400 — THIS LEG PASSED IT LIVE) -> r394c (the
mamba obj row sizing, fixed r402).

## Cell A (LMC-on, the champion posture): BOOTED GREEN — the firsts

- **R394C_A_BOOT_OK health-200 06:29Z, ~14 min into the launch** — the
  first qwen4 LMC-on cell ever to reach health. Identity OK, the 4-process
  environ census GREEN (IEXP_W13B + XPU_GRAPH + the idx env + the full
  LMCACHE_* chain present in the serve process environ — ARC_LMC=1
  reached the engine).
- **R394C_A_POOLVIEW_OK x2 TP ranks** — the r400 block-outermost
  strided-window path LIVE-PROVEN at the exact site the r394b leg died
  at (~3 min into boot): `Mamba pool (arc r398 per-group regions):
  storage 2074963968 bytes, 4 groups, psb_padded 589824 (v136b page
  573440), pages/group [301, 301, 301, 301], regions [(301, 10, 589824)
  x3 + (301, 1, 589824)]` — the byte-true geometry from the r400 layout
  probe reproduced live; the 4 walked regions dedup to 2 pool_views at
  the connector (3 byte-identical GDN views + the PLE singleton);
  LEGACYBRANCH_GONE (the exact branch never taken on this pool);
  R398_QUIET + R400_QUIET + OLDSTRIDE_GONE (zero stride raises, the
  r394b death text absent).
- **The full census set live x2**: register_census 11 attn tensors,
  hybrid mode attn layers=11 mamba layers=31 (the four interleave groups
  at the PADDED page), compressed idx layers 11 classified before the
  Full/Sliding branch, QSA idx register 11 tensors — the 11/31/11 set,
  and for the FIRST time the idx register site ran (r394b died one site
  before it).
- **kv_tokens_cellA=316888** — the LMC-on pool EXACTLY the
  r388/r392/r394/r394b record, FIVE generations now.
- **R394C_A_LMCINSTALL_OK** (the LMCINIT binding form x3, the stale
  install-print class closed), LMCINIT x2, eagle_detect x2, the v136b
  override line, the r396 fail-loud set QUIET, the r388 dense-fallback
  banner GONE, quantlines 0, idx fp8 records x2, the 15 GiB PLE tier x2,
  spec+graph posture FULL x4, args 4/4.
- **R394C_A_TEXTBATTERY_OK + R394C_A_WARMREHIT_OK** — the 3-prompt
  battery served, and the warm re-send BYTE-IDENTICAL to the cold
  generation (the native cache-hit path changes NOTHING).
- **R394C_A_ACCEPT_OK — IN the r383 band**: lines=3 mean_len=2.52
  rates_n=3 accepted=132 drafted=261 avg_pct=50.6 pos1=0.8390 (band mean
  2.45-2.67, pos1 0.818-0.884). THE ACCEPTANCE GATE GREEN UNDER LMC —
  the MTP draft acceptance UNDISTURBED by the connector through the whole
  boot + register + third-cache-class path.
- **R394C_A_CHURNSTORE_OK x8** — the churn probe's prefix chunks STORED
  (the "Stored N out of total N tokens" lines) and
  R394C_A_LOADVACUITY_OK — ZERO load events through the whole native
  phase (the instrument is not vacuous).

## THE FIFTH DEFECT — the mamba obj row sizing (every mamba store refused, guarded, zero corruption)

232 tracebacks / 232 "Mamba engine store failed" lines / 232 mismatches
(serveA_final.log, every mamba store attempt of the leg, both cells' warm-ups
and every churn request; the churn probe's own 8064-token store lines in
churn_store_lines.txt are the attn+idx tiers):

    RuntimeError: Mamba store seed size mismatch: 17399808 vs obj 17777664
    shape=(1, 1, 1152, 15432) ... span=(0,1152) tpp=1152 psb=573440 L=31

The arithmetic (the r402 root cause, closed to the byte): the boundary
seed is the per-layer page sum of the LIVE pool — 30 GDN pages x
573,440 B + the PLE singleton's short-conv page 196,608 B = 17,399,808 B
per chunk — while `MambaPageConnector.get_shape` sized the object row as
`ceil(psb x L / tpp) = ceil(573,440 x 31 / 1152) = 15,432 B/token` =
17,777,664 B. The delta 377,856 B = the PLE undercount 31 x 573,440 -
(30 x 573,440 + 196,608) = 376,832 B + the 1,024 B ceil slack. The
uniform-page assumption is wrong on this pool BY CONSTRUCTION (the GDN
and PLE specs publish the identical PADDED spec page 589,824 — the
platform's max->pad->inject — so the spec walk cannot see the PLE's
true page; the v136b override then re-points psb to the GDN true page
and multiplies it by ALL 31 layers).

The kit's own consistency guard refused EVERY such store (dst - src =
377,856 > the (end - start) tolerance) and the consistency handler
skipped the matching attn store ("skipping its attn store to keep the
two engines consistent") — the lockstep law held, ZERO pool corruption,
serving continued at full correctness on the native path (the A/B
battery stayed byte-identical). The fail-loud design did exactly its
work: this class would have been SILENT cross-page corruption under the
C v136 floor form.

Consequence chain, all recorded from the live leg: the mamba CPU tier
stayed EMPTY -> the scheduler's joint prefix lookup could never
authorize a retrieval -> **the load never fired**
(R394C_A_CHURNLOAD FAIL, load_events_after_pass2=0 against cum=402,566 >
pool 316,888 — the eviction margin was MET, the external path never
served) -> the mixed arm vacuous (R394C_A_MIX1LOAD FAIL, MIX m1/m2 NA).

## The CHURNIDENT finding — native-under-churn nondeterminism (a NEW class, honestly recorded)

R394C_A_CHURNIDENT FAIL: pass 2's completion diverged from pass 1's —
BUT the gate's "loaded rows corrupted the output" parenthetical is
DISCHARGED this leg: loads=0, so pass 2 was a NATIVE recompute of the
same temp-0 8K probe (the probe payload is byte-identical, the CHURN1/
CHURN2 tags are runner-side file labels the gate strips before
comparing). The divergence is a genuine NEW finding: native temp-0
generation on the 8K probe class is NOT deterministic under churn —
pass 1 answered with step-by-step reasoning, pass 2 with the direct
"1400" answer. The r384 determinism law held for the SHORT battery
(byte-identical across cells AND the warm re-hit); the 8K churn-cell
workload falsifies byte-determinism for the identity gate's purpose.
RUNNER CONSEQUENCE (recorded for the r394d generation): the identity
comparison needs a native-vs-native control pair — an identity gate can
only claim "the loaded rows corrupted the output" against a measured
native divergence baseline, not against byte-equality-to-pass-1.

## The six FAILs — every one root-caused

1. R394C_A_STOREWORKER — GATE-TIMING ARTIFACT, substance-GREEN: the
   gate greps the banner immediately after boot_wait, but the worker
   starts LAZILY on the first store need; the banner fired at 06:29:06
   x2 ranks (serveA_final.log :716/:717) AFTER the gate read. The gate
   form is correct; the r394d runner re-points the read after the
   battery (or the verdict re-counts the final log — never a fudge).
2. R394C_A_TRACEBACK (232) — the fifth defect's refusals, the class
   above; every traceback is the guarded mismatch, zero unexpected
   classes.
3. R394C_A_CHURNLOAD — the predicted consequence of the empty mamba
   tier (the eviction margin WAS met: cum 402,566 vs pool 316,888).
4. R394C_A_CHURNIDENT — the native-under-churn nondeterminism class
   (the finding above).
5. R394C_A_MIX1LOAD — same empty-tier consequence on the mixed arm.
6. R394C_B_ACCEPT — cell B (LMC-off control) acceptance mean 2.27 /
   pos1 0.8000 against the floor 2.30/0.75 (band mean 2.45-2.67): a
   MARGINAL below-band reading on the CONTROL cell — drafted=45 over 3
   rate lines vs cell A's drafted=261 (a 6x drafting-count difference on
   the acceptance probes with BYTE-IDENTICAL final battery outputs
   across the cells). The three-line acceptance battery is a small
   sample; the r394d runner should widen the battery if this recurs. Not
   an LMC defect (LMC is OFF on this cell; no register lines, no
   connector, zero LMCACHE_* env).

## Cell B (LMC-off control): the invariant holds

Pool 323,205 tokens EXACTLY — the r386/r388/r392/r394/r394b LMC-off
invariant, FIVE generations. Knob-off identity at BOTH the log and the
process-env level (B_LMC_ABSENT_OK x2, B_ENV_OK 4 processes / ZERO
LMCACHE_* lines); the r386 spec+graph posture reproduced verbatim
(B_P7LINE compile=graph, B_LAUNCH graph=1 spec=3, w13b x2, fused
zero-fallback, speculator x2, FULL x4, args 4/4, quant-off, MX-off,
mamba 1152); B_TEXTBATTERY + B_WARMREHIT green; zero kernel faults; oom
0.

## The A/B record (ab_compare.txt)

- The 3-prompt battery BYTE-IDENTICAL across LMC-on and LMC-off — the
  strongest neutrality signal; LMC changes NOTHING on the served path
  (deterministic per the r384 law).
- kv_tokens A(LMC)=316,888 vs B(off)=323,205 — ab_pool_delta -6,317
  tokens EXACTLY the r388 record (the LMC memory cost, stable across
  three image generations now).

## Hygiene

W14 was stopped by the leg (the leg owns host port 8000); the EXIT-trap
restore ran at leg end GREEN: W14_SERVE_LAUNCHED 07:03:00Z,
W14_HEALTH_OK 07:07:20Z, W14_GEN_OK a real generation, W14_FINAL rc=0,
W14_RESTORE rc=0 07:07:27Z (w14_restore.log banked); stale-baton dirs
removed=0; the rig left on the incumbent radiance-test, no arc
container running, no foreign container touched. The serve logs are
born-redacted (31 rig-host-address occurrences, three classes: the oneCCL
DP-group banner x3 + the APIServer HTTP access-log client class x28 —
the churn/mix phases' own curl probes recorded the rig host at BOTH its
source addresses: the main LAN form x14 -> `<rig-addr>` + the
docker-network host form x14 -> `<rig-addr2>`, the second form caught by
the staged leak_sweep re-run and redacted in the same byte-exact
binary-mode pass; full-bank residue 0 for BOTH address forms,
results/REDACTION-2026-12-09-p77-r394c.md). The as-run
runner (tools/ar/r394c_lmc_releg_p74m.sh, md5 16d9f02e, verified
rig-side in SEPARATE ssh calls) is banked byte-exact
(r394c_runner_as-run.sh) and first-ever tracked this PR.

## Bank members

The pulled leg home: leg.log (the full gate log, 73 R394C gates GREEN) +
serve.log / serveA_final.log / serveB.log (the as-run serve logs, born-
redacted) + bootA/bootB + the capture windows (lmc_window_cellA,
mamba_poolview_window, capture_window_cellA, draftload_window_cellA,
idx_records_cellA, ctr_stats x2, kv_pool x2, process_env x2, spec_metrics
x2) + the churn corpus (churn/ 110 + churn2/ 110 probe jsons) + churn_cum
+ churn_hitrate + churn_store_lines + churn_pass1/churn_pass2 outs +
mix1_pass.out + mix_churn_cum + probe/probe_cellA/probe_cellB/probe_warm
outs + ab_compare.txt + markers.txt (the 39-census marker set) +
kernel_faults (0 B) + oom_scan (0 B) + ram_before/between/after/after_
bootA + throughput x2 + w14_restore.log + VERDICT.md + SHA256SUMS.

## NEXT

The r402 fix (this PR) -> the p74n CONVERGED image build (the needle
set derived from the r402 structure probe, the r397/r399/r401 law) ->
the r394d re-leg on p74n: the churn-cell gate with THE LOAD FIRES (the
first actual LMC retrieval on any lane — the mamba tier now stores) +
the native-vs-native identity control (the CHURNIDENT lesson) + the
STOREWORKER gate re-pointed post-battery (the timing lesson) + the
mixed-source arm + the LCM assertion + the acceptance windows in the
r383 band on the champion env posture unchanged, then the dense qwen3.8
churn-cell load proof, then the NEW gemma LMC leg (first-ever ARC_LMC=1
boot under the fixed kit + the gemma skin law), then the multimodal +
compile-lane rungs, P7.8 the faces battery, P7.9 cert (the WIDENED
all-models precondition), P7.10 the docs-currency final phase.
