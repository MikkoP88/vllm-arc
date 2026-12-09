# r394b — the qwen4 LMC churn-cell re-leg on p74l (the FOURTH register defect, HONEST RED)

VERDICT (the leg's own gate log, line 267):

    R394B_LMC_VERDICT RED GATE_FAIL=11
    CELL_A=lmc_tokens_316888_loads_NA_MIX_m1_NA_m2_NA
    CELL_B=lmcoff_tokens_323205 2026-12-09T02:13:00Z

The honest-RED-locate-fix-iterate chain: the re-leg PROVED the
improvement-convergence law live — a re-leg on p74k dies at the kit's
mamba whole-pool view (r394), a re-leg on p74l dies ONE register site
deeper at the r398 page-stride guard. The located defect is FIXED in
the same PR: the r400 block-outermost stride law
(bank `results/2026-12-09-p77-r400-block-outermost-stride/`).

## Cell A (LMC-on, the champion posture): the death, one site deeper

Both TP workers died at 01:25:19Z ~3 min into cell A's boot on the
p74l CONVERGED kit at the r398 stride guard (serveA_final.log :496/
:522/:560, x3 occurrences):

    AssertionError: arc r398: mamba layer page stride 6893568 B is
    neither L*psb (10*589824) nor psb -- the dense (B,L) page-grid law
    broke on group head language_model.model.layers.0.linear_attn

THE REGISTER CHAIN, each defect dying exactly ONE register site
further: r388 (the wrapper-blind walk, fixed r389) -> r392 (the dtype
element_size death, fixed r393) -> r394 (the whole-storage pool view,
fixed r398) -> r394b (the page-row stride, fixed r400). This boot went
DEEPER than any prior qwen4 LMC boot.

### Cell A's GREEN deliverables (live-proven x2 TP ranks, past the r394 site)

- The 11/31/11 census set REPRODUCED (capture_window_cellA.txt):
  register_census_11_lines=2 (11 attn tensors), mamba_census_lines=2
  (attn layers=11 mamba layers=31 — the four mamba interleave groups
  at the PADDED page walked into ONE merged engine), 
  idx_walk_census_lines=2 (11 compressed idx layers, the MLA third
  class classified BEFORE the Full/Sliding branch).
- kv_tokens_cellA=316888 — the LMC-on GPU pool EXACTLY the
  r388/r392/r394 record; the pool assembled and printed BEFORE the
  connector register.
- R394B_A_LMCINSTALL_OK — the LMCINSTALL gate RE-POINTED to the
  LMCINIT binding form (the runner change) GREEN x2: the stale
  llm-scaler-era r30/r31 install print FAIL class of r392/r394 is
  CLOSED; the kit-binding proof lives in the LMCINIT/REGISTER/census
  banners and the gate now reads the true binding form.
- R394B_A_LMCINIT_OK x2 (engine init, role/version/metadata banner);
  eagle_detect_lines=2 (the draft detection under LMC); w13b_banner x2;
  graph posture FULL_DECODE_ONLY x2; quantlines 0; idx fp8 records x2
  (the r372 idx posture); mamba_dtype_page_override 1 (the v136b
  raw-storage view record); the r396 fail-loud set QUIET (zero
  raises); the r388 dense-fallback banner GONE.
- idx_register_census_lines=0 — THE DEATH-ORDER RECORD, not a
  defect: the idx register site sits AFTER the mamba pool view in the
  register chain and the boot died one site before it (the r394
  verdict's identical death-order law, now one site further).

### The 11 FAILs — every one the cell-A boot-death cascade

A_BOOT, A_IDENTITY, A_IDXREG (the death-order record above),
A_STOREWORKER, A_SPECCAP, A_BARS, TEXT_BATTERY (no PROMPT_OK — the
engine never served), A_WARMREQ, A_ACCEPT (all-absent, never
measured), CHURN1 (pass 1 returned nothing — the churn cell never
ran: loads NA, MIX m1 NA m2 NA), A_TRACEBACK (3). No FAIL names the
control cell, the hygiene, or the posture — the death is LMC-register
specific.

## Cell B (LMC-off control): GREEN end-to-end

The A/B axis is LMC ONLY (identical image, posture, and prompts):
- R394B_B_BOOT_OK health-200 02:11:51Z + B_IDENTITY_OK.
- Pool 323,205 tokens EXACTLY — the r386/r388/r392/r394 LMC-off
  invariant across FOUR image generations; B_POOL_OK.
- The knob-off identity: ZERO Registering lines, no connector, no
  hybrid-mode, no idx census, no load events, no store worker; the
  process-level env census 4 processes / ZERO LMCACHE_* lines
  (B_LMC_ABSENT_OK x2, B_ENV_OK).
- The r386 spec+graph posture reproduced verbatim: B_P7LINE
  (compile=graph), B_LAUNCH (graph=1 spec=3), w13b x2, fused path
  zero-fallback, speculator capture x2, FULL posture x4, args 4/4,
  quant-off zero lines, MX-off zero records, mamba geometry 1152.
- R394B_B_PARSE lines=2 mean_len=2.56 rates_n=3 accepted=112
  drafted=216 avg_pct=51.9 pos1=0.8470 — R394B_B_ACCEPT_OK, the
  control-cell acceptance IN the band.
- ab_pool_delta=-6317 tokens — EXACTLY the r388 record; the A/B
  delta IS the LMC memory cost.
- RAM oom_lines=0; KHEALTH kernel_fault_lines=0 — zero kernel faults;
  the image + the champion posture + the spec+graph lane PROVEN,
  cell A's death LMC-specific.

## Hygiene

W14 was stopped by the leg at 01:22:20Z (the leg owns host port 8000);
the EXIT-trap restore ran at leg end GREEN: W14_SERVE_LAUNCHED
02:13:07Z, W14_HEALTH_OK 02:17:27Z, W14_GEN_OK a real generation,
W14_FINAL rc=0, W14_RESTORE rc=0 02:17:34Z (w14_restore.log banked);
stale-baton dirs removed=0; the rig left on the incumbent
radiance-test, no arc container running, no foreign container touched.
The as-run runner (tools/ar/r394b_lmc_releg_p74l.sh, the p74l re-pin
of the r394 form: the LMCINSTALL re-point + the four re-derived census
forms 11/31/11 + the churn-cell gate + the mixed-source arm + the
LCM assertion + the acceptance windows in the r383 band) is banked
byte-exact and first-ever tracked this PR.

## Bank members

The pulled leg home: leg.log (the full gate log) + serveA_final.log /
serveB.log (the as-run serve logs) + bootA/bootB + the capture windows
(lmc_window_cellA, capture_window_cellA, draftload_window_cellA,
idx_records_cellA, ctr_stats x2, kv_pool x2, process_env x2) + the
honest-empty cell-A capture files (spec_metrics_cellA 0 B,
throughput_cellA 0 B — the dead-engine record, never fabricated) + the
churn corpus + churn_pass1.out + probe/probe_cellA/probe_cellB/
probe_warm outputs + ram_before/between/after + ab_compare.txt +
markers.txt (the 39-census marker set) + kernel_faults + oom_scan +
w14_restore.log + VERDICT.md + SHA256SUMS.

## NEXT

The r400 fix (this PR) -> the p74m CONVERGED image build -> the
r394c re-leg on p74m: the churn-cell gate (pass 1 store -> CHURN
until native-GPU-prefix eviction -> pass 2 local hit 0, external
full, THE LOAD FIRES + byte-identity) + the mixed-source arm (local
hit at depth X + a deeper external tail, MTP-enabled retrieve the
sharpest probe, completion_tokens == max_tokens the salad
discriminator) + the LCM assertion + the acceptance windows in the
r383 band on the champion env posture unchanged (the r370 fp8
main-KV + the r372 fp8 idx + the PLE 15 GiB tier + mamba align + the
r386 graph posture), then the dense qwen3.8 churn-cell load proof,
then the NEW gemma LMC leg (first-ever ARC_LMC=1 boot under the fixed
kit + the gemma skin law), then the multimodal + compile-lane rungs,
P7.8 the faces battery, P7.9 cert (the WIDENED all-models
precondition), P7.10 the docs-currency final phase.
