# Changelog — vllm-arc

Every certified release and closed phase, newest first. The living docs
(README, `docs/*`) carry **current state only**; superseded doc content
is archived per-doc under `docs/history/` (main-currency law —
`tools/check_currency.sh`). Facts in each entry are
the durable summary of the banked evidence; full narratives live in the
cited `results/` legs and the close-out PRs. Tags are annotated and point
at the certified `main` commit; `IMAGE_MANIFEST` inside each image carries
the fork SHA it was built from.

## P7.7 r429 — THE ENGINE KV-DTYPE IDENTITY TAG LADDER ON p74t: **THE RE-LEG GREEN, GATE_FAIL=0 — EVERY KEY THROUGH EVERY SEAT CARRIED THE TAG (keys=6782 tagged=6782 untagged=0 lost=0 — THE WHOLE-LOG FUNNEL CONVICTION, THE F1-CLASS SEAT-DROP CLOSED), THE CAP LADDER LIVE (cap 32/58/966/546, judged=1, rt=1 — THE BYTE ROUND TRIP EXACT: THE STORED DIGEST == THE RETRIEVED BYTES) — AND RUN1's ONE RED, THE ENGINE-CORE's STRUCTURALLY-DOOMED SEED WAITER, IDENTIFIED BY ROLE AT BOOT ON THE IMAGE'S OWN BYTES, FIXED, RETIRED WITHOUT TOUCHING A HEALTHY SEAT** (R429_KVTAG_VERDICT GREEN 2026-12-15T06:04:56Z; run1 R429_KVTAG_VERDICT RED GATE_FAIL=1 2026-12-15T04:39:52Z; bank `results/2026-12-15-p77-r429-kvtag-ladder/`, 349 SUMS members + the run1 defect set `run1-red/`; tools commits `c3feb288` the serve-delta vehicle + `3879b63d` the gates selftest + `79566fb2` the preflight bank + `a44ed4b3` the seed-wrap fix + `3a832786` the re-emitted chain + `1c4d0315` the bank) — the leg the r428 NEXT defined, on the qwen4 lane `qwen4-35b-a3b-fp8` at the cell-A posture ARC_SPEC=3 kv=fp8_e4m3 idx=fp8 on `vllm-arc:v0.30.0-b70-p74t`, LMCache ON — the qwen4 lane's FIRST full LMC leg — **the champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx; no env change, no engine bytes changed — the serve build carries only the two engine-side arm passthroughs VLLM_ARC_R429_LADDER / VLLM_ARC_LMC_KVTAG, the r386 build c02fa7a2 -> the r429 build 24017a95 applied in place by the serve-delta vehicle with the .r386bak verified, never re-applied)**. **THE PRE-FLIGHT:** all four offline proofs GREEN in-image on the first corrected run (the preflight bank `results/2026-12-15-p77-r429-preflight/`: R429_PREFLIGHT_PF=0 — PROBEPROOF 42/0 + R424_RTPROOF 33/0 + R428_MXPROOF 52/0 + R429_TAGPROOF 53/0 at its full in-image form, T6 the bare twin + T7 THE BLIND CONTROL reproduced on the image's own registry bytes; one transient-tool defect found before it could cost a live leg — the subshell wrappers isolating a block's refusal also isolated its top-level computations, E3's RSMD never crossing into E5's seat; hoisted into the prelude, a composition law recorded). **THE TWO-RUN RECORD:** run1 (W14_STOPPED 03:38:20Z, the RED verdict 04:39:52Z, the trap restore HEALTH_OK 04:48:16Z — the outage 4196 s = 69 min 56 s) failed exactly ONE gate, R429_TAG_WRAP with seed_fail=1, every other kvtag term already green (keys 6792/6792 lost=0, pfx=16999 stray=0, the caps judged=1 rt=1) — THE SMOKING GUN the EngineCore's own `[kvseedwrap] NOT-INSTALLED timeout seed-absent pid=719` 600 s after its deferred boot line while BOTH workers had installed `seats=2 deferred=0`; ROOT CAUSE the seed seats are worker-side by construction (the p41 glue + vllm.v1.worker.mamba_utils import in the TP workers' init ONLY) so the overlay's 600-s waiter was structurally doomed in the EngineCore — a census term indistinguishable from a genuinely broken worker; THE DISCRIMINATOR PROBED ON THE IMAGE'S OWN BYTES (docker run --network none over the p74t image with its oneAPI env form: gpu_worker's import graph + after-mamba both False for vllm.v1.engine.core — the EngineCore's own running module is in sys.modules there before lmcache's chain fires, the worker graph never imports it); THE FIX identifies the EngineCore by role at boot — arm the waiter only where the seed can still appear, the EngineCore's deferred line becomes its healthy TERMINAL form, a genuinely broken worker still times out LOUD; THE PIN CASCADE (the overlay re-emitted by its generator d829388f -> ea6156c4 with src bytes 49512 unchanged and the block 999 richer, the derive gate's commit-first demand honored, the runner 217e9b1c -> 698f5d40 and the ship eee8d14f -> 9734b046 with ONLY the pin lines moved, the delta wrapper b2142b2a unchanged, the gates selftest GREEN twice byte-identical R429_GATES_SELFTEST_OK A8 B35 C32 D13 E19 F27 G28 H2); the re-leg (R429_LMC_BEGIN 05:04:05Z, W14_STOPPED 05:05:25Z, HEALTH_OK 06:13:20Z — the outage 4075 s = 67 min 55 s, KERNEL_EVENTS n=0, W14_FINAL rc=0) — 55 R429_ gate lines routed OK over 79 GATE_FAIL increment sites, ZERO FAIL arms: THE EIGHT GATES — FORM pfx=16967 nopfx=1 stray=0 (every tagged registry line read, the prefix law over the r429 block's own forms kvkey/kvop/kvhit/cap1-4/kvwrap/kvseedwrap + the patched adapter's [kvtag]/[kvtag-true]); WRAP wrap=3 conn4/4=3 seed=2 seats=2 seed_fail=0 (the overlay booted ARMED, the fix live — the EngineCore printed its terminal deferred line and NO waiter fired); ADAPTER adapter=3 worker=2 sched=1 sig_none=0 compose_err=0 nsigs=1 (the funnel live in BOTH roles, the scheduler's lookup keys and the worker's store keys one string by construction); TRUE true=2 engines=3 rows_bad=0 dt_bad=0 (the metadata row == the pool row on every engine, the lane's dtype claim held); KEYS 6782/6782 untagged=0 lost=0 keyfail=0 keycap=0 (the lookup-server thread + the mamba tier included — the pre-r429 counterfactual class, a key-making path OUTSIDE the funnel, NOT LIVE); OPS ops=1278 store=970 lookup=182 retrieve=126 kn=3391 ret=13824 (the kn==kt+ku conservation held on every line, a lookup AND a retrieve answered — no blind seat); HITS hits=140 hit_sum=504 hit_zero=98 (the scheduler's promised depth answered, the tag rode the hit path); CAPS cap1=32 cap2=58 cap3=966 cap4=546 capfail=0 judged=1 rt=1 (every capture seat fired — the armed pass-1 stores' gather + digest, the gets' readback judged against the armed registry, the loads' pool readback + the mamba seed writes); the cell-C census carried green (fm2 714/714 clean zero null-blocks concurrent 0, fm3 22/22, the r421 slot-plan fix holding, MTP class=RECOVERED rep=class=CLEAN, rt_census 25344-of-25344 hit=25344 miss=0 lineage=IDENTITY, chunk EXACT cload EXACT, the mx census pfx_4018 stray_0 posk 462 posm 42 posunk 0 p1n 504 nat 0, the battery HELD-NONINF both sides coherent, idv_HELD — run1's idv_OPEN the churn answer-split pair covariate, recorded never gated, the re-leg's coherent pair retiring it; SEEDDROP_C=0 SEEDGUARD_C=0). **THE TRUNCATION RECORD — a launch-window law:** the re-leg launch's `> leg.log` redirect TRUNCATED run1's 534-line leg.log BEFORE the runner's own R429_STALE_LEGDIR gate could refuse the dirty dir — the stale gate protects the prior leg's ARTIFACTS (the census, the boot lines, the markers, the restore log all survived; the runner exits before any write) but the log is the redirect's hostage; the RED verdict line + the TAG_WRAP FAIL + the seven gate-OK forms are preserved from the session transcript (the as-run-counts law), quoted byte-exact in the VERDICT; THE LAW: a re-leg moves the prior dir aside BEFORE the redirect opens. **TWO CLOSE-OUT DEFECTS found + fixed pre-commit:** the staging census MISSED `leg/bat/win/L2.log` (7 pool-form access lines — a found-set re-check, not a full-dir census; the pre-add sweep is structurally blind to gitignored `*.log`) and the post-add staged re-sweep caught them (14 hits = tracked 7 + staged 7) — redacted CR-verified, then a fresh FULL-DIR census over every banked file read ZERO rfc1918 bytes anywhere: THE LAW a close-out address census is a full-dir grep, never a found-set; born redaction NINE banked files two address classes (the main-LAN rig form 109 across 8 + the request-source docker-pool form 112 across 8) byte-exact perl BEFORE the bank's first commit (`results/REDACTION-2026-12-15-p77-r429.md`), + THE COMPRESSED-TRANSPORT CLASS (the pull's tgz + the one-off in-image probe file removed BOTH SIDES after the extracted trees were proven complete); NO oom, NO kernel faults, the foreign containers untouched, the arc container killed at close-out, the rig left on the W14 incumbent with the r429 serve build + .r386bak in place for r430; p74t remains a WORKING CANDIDATE, UNGATED — law 11, the WIDENED all-models precondition stands; the LMCache matrix: qwen3.8-27b fp8+fp8KV certified GREEN, qwen4-35b fp8 GREEN (this leg), the qwen4 MX lanes + the gemma4-31b lane still to leg; NEXT r430 — the qwen4 per-lane LMC matrix (fp8 / mxfp8 / mxfp4 / mxk8v4)

## P7.7 r428 — THE GENERATOR FIX ROUND + THE MX CENSUS v2 RE-LEG ON p74t: **ALL GREEN ON THE FIRST ATTEMPT, GATE_FAIL=0 — THE PREFIX LAW READS EVERY TAGGED LINE (pfx=4022 nopfx=0 stray=0 — THE NINTH GATE MXFORM; the r427 escape was 2392-of-2392 column-0 blind) — MXPOS IDX-SCOPED (posk_idx=462 posm_idx=0 — THE IDX-TIER KEY-LINEAGE LAW HELD WHOLE-LOG; the mam seat's start geometry RECORDED never gated) — THE CROSSING-STEP CLASS NAMED (cross=LAND — THE P1WINDOW EXACT, the r427 drift resolved as the reader-model gap it was) — AND THE BATTERY HELD-NONINF (BOTH SIDES COHERENT 1400, atcap 0, deg 2/17 vs 2/17, iso 1/4 vs 1/4, fisher_p 1.0)** (R428_GENFIX_VERDICT GREEN 2026-12-14T14:15:03Z; bank `results/2026-12-14-p77-r428-genfix-mxrt/`, 366 SUMS members + the bank-time two-reader recount RECOUNT_OK terms=377 fails=0 in FOUR modules; tools commit `b3e5925d`) — the leg the r427 NEXT defined, on the qwen4 lane `qwen4-35b-a3b-fp8` at the cell-A posture ARC_SPEC=3 kv=fp8_e4m3 idx=fp8 on `vllm-arc:v0.30.0-b70-p74t` — **the champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx; no env change, no engine bytes changed)**. **THE FIRST-ATTEMPT SINGLE-PASS RECORD — the second consecutive:** the ship GREEN on its first call (7 files, md5-verified both sides), the launch its own separate ssh call, R428_LMC_BEGIN 13:14:27Z on the first poll, one boot, the three offline proofs green on the leg's first preflight run (R420_PROBEPROOF_OK 42/0 + R424_RTPROOF_OK 33/0 + R428_MXPROOF_OK 52/0 — ARM T THE PREFIX COUPLING the new arm: the proof prints its own registry lines through the IMAGE'S OWN `_add_prefix` on a real file [plain / colored / bare] and reads them back through the extracted census, the r427 column-0 rule running beside as the blind control [0 of N]); 44 gate lines routed OK, ZERO FAIL arms, 70 GATE_FAIL increment sites — every one of the r427's seven FAILs resolved LIVE on this bank. **THE MX CENSUS v2 — THE PREFIX LAW, AND THE REAL-BANK PROOF:** the shipped census strips the `(<process> pid=<pid>) ` prefix ONCE per line (ANSI first) and accounts EVERY tagged line as pfx / nopfx / stray — THE ACCOUNTING LAW `pfx + nopfx + stray == 4022` tagged lines over every file read (each window + the whole serve log: a window's lines are read twice by construction), nopfx=0 (the bare offline-proof form), stray=0 — the silent-shortfall class CLOSED, gated by the ninth gate R428_C_MXFORM; the per-process prefix census EngineCore:2, Worker_TP0:2010, Worker_TP1:2010 over every file read, bnames the serve log's own (:1199); THE BLIND CONTROL reproduced beside it — the r427 column-0 rule reads 0 of the same 2394 registry lines; THE REAL-BANK PROOF — the same v2 census body over the r427 bank's OWN windows + serve log reads its whole registry (1888 stores / 504 loads, stray=0, lposki=462 lposmm=42, mam_s0=134, p2 24/24, the nine-gate conditions all holding over the control census) where that bank's own as-run reader banked lloads=0 lwin0=21; the whole-log laws clean — the tier split idx 1752 + mam 138 == 1890 stores, 462 + 42 == 504 loads, si/li monotone per tier and worker, the miss −1/0 forms, a hit naming its FIRST store, pos=1 under the first start. **THE IDX-TIER KEY-LINEAGE LAW HELD WHOLE-LOG:** all 462 idx loads stored under their OWN chunk start (posk_idx=462, posm_idx=0, posunk_idx=0 — MXPOS re-scoped to the idx tier, the r427 unreadable term answered); the mam seat's start geometry RECORDED never gated (R428_C_MXPOSMAM): mam stores start=0 138 start>0 0 whole-log while every mam load carries the true chunk start — pos=0 STRUCTURAL at that seat (the adapter's hashes-branch CUMULATIVE DUMMY span: `store(None, hashes=, offsets=, slot_mapping=dummy_slots)` and lmcache 0.5.6 `ChunkedTokenDatabase.process_tokens` yields start_idx=0 per (hash, offset) pair), never a wrong-object defect — the mamba key-lineage term r429's registry. **THE CROSSING-STEP CLASS — the P1WINDOW GREEN:** the reader's reference is plan + the decode-page crossing when the walk LANDS it exactly (cross=LAND this bank, SKIP the r426 bank — both EXACT, both legitimate; SPLIT / OTHER = DRIFT): `pre=EXACT win=EXACT cross=LAND pre_stored=10 win_stored=22 stores1=32 s1eq=1` — stored == 2 x (plan 10 + mam_dec 1) == 22, mam3=2 == 2 x mam_dec(14931, 432), extra/missing all 0; the chunk-load boundary EXACT (loads=2 ks=11, every load event attn == idx == 12672 = 11 x 1152) — the r427 seventh FAIL resolved as the reader-model gap it was. **THE BATTERY v2 — R428_BAT_CONTRACT: HELD-NONINF** (`battery_verdict contract=HELD-NONINF why=the_loaded_side_is_not_inferior_to_native_(majority_1400_vs_1400) parsed_n=21 parsed_l=21 fisher_n=17 fisher_l=17 iso_n=4 iso_l=4 deg_n=2 deg_l=2 iso_n_deg=1 iso_l_deg=1 fisher_p=1.0 iso_p=1.0 r426_l4=differ r426_ls2=differ nat_det=NONDET nat_fd=1 ld_det=NONDET ld_fd=1 x_det=NONDET x_fd=1 known_n=18 known_l=15 maj_n=1400 maj_l=1400 cap_n=9 cap_l=8 sigbad=0`): the r427 HELD-KNOWN verdict ascends its own ladder — no isolation conviction (iso 1/4 vs 1/4, p=1.0), no rate enrichment (2/17 vs 2/17, p=1.0), the loaded side NOT inferior (both coherent majorities the known answer 1400, both atcap=0 — the probe-cap class retired live, PROBE_CAP 1024 both passes finish stop), 21+21 parsed non-vacuous, zero signature violations, the two r426 degenerate texts (L4, LS2) not reproduced across boots (differ/differ), the greedy divergence recorded on every side (nat/ld/x all NONDET fd=1 — the r426 finding, held); the three battery texts the live record retired banked beside the old forms (ISOLATION-CONVICTED and its REVERSE — the r427 bank's iso_l_deg=0/4 vs iso_n_deg=2/4, degeneracy not a loaded-side monopoly; HELD-KNOWN — the known_n=18 >= known_l=15 term broke it). **THE CELL-C CENSUS CARRIED GREEN (the r427 record re-held):** fm2 714/714 clean non-vacuous ZERO null-blocks concurrent_writer=0, fm3 22/22, FMREG x2 at the TRUE strides (6893568, 512, 256, 1), UNREGISTERED quiet, the r421 slot-plan fix holding (hook_4 wrap_4, the walk exactly once on the EngineCore, hybrid_ok=3, idx11=3), the INSTANCE seat x3 (module=0 pending=0), MTP class=RECOVERED with rep_guard class=CLEAN (the coherent-guard discriminator live on clean outputs), `rt_census store=714_of_714_fm2 load=22_of_22_fm3 rows=25344 hit=25344 miss=0 zero_hit=0` — rt_lineage IDENTITY (the r425 zero-count law holding in the shipped reader), chunk_load loads=2 ks=11 cls=EXACT (the retrieval fired x2 with the workers surviving — the r394e death site), the churn clock byte-equal the prior banks (pool 316,888 / target 396,110 / cumulative 402,566), the conservation law 970 − 474 == 496 == the 40 marks windows, T==N over 474 + 970 Stored lines, KVF/FORM/XFER 2/2/2, SEEDDROP 0, SEEDGUARD 0, EXTHR the engine cumulative only, the hypotheses-ledger echo FIXED (the single lineage=IDENTITY term — the r427 cosmetic doubled form asserted both ways at bank time). **THE BANK-TIME TWO-READER RECOUNT (RECOUNT_OK terms=377 fails=0), FOUR modules** (the driver + cells + battery + chunk + mx — a first-attempt single-pass leg, no attempt-1 module): every census term re-derived from the bank's own bytes with the AS-RUN runner's own patterns, the provenance 3-way pins (the rig close-out record == the bank as_run_tools copy == the tracked tree, EIGHT files, plus the ship tool's own RUNNER_MD5=0ec9f8d8 pin), every embedded reader re-executed VERBATIM byte-identically (mtp_class, rep_guard, contract_class, rt_lineage, the oracle v2, chunk_read — pre / P1WIN / load / the 42 free windows, the 84-line bat/census.txt reproduced whole — and mx_census_all), the verdict line re-composed from the runner's own GREEN template over the census terms BYTE-EQUAL; the recount's own oracle caught its TWO twin-law drafting defects PRE-GREEN (the loaded-window shape law — the r427 module pinned the 13824+1152 pair as a constant, this bank honestly varies, LS6 holds the whole pages only: the law restated to its true form [idx == attn per worker, both workers symmetric, sizes in {13824, 1152}, loads == 2], verified over all 21; the mx_boot key-map inversion, fixed in place); recount.txt banked (406 lines), two consecutive runs byte-identical, ruff 0.17.5 All-checks-passed over the five recount modules. **THE W14 CLOSE-OUT — CLEAN ON THE FIRST ATTEMPT:** R428_W14_STOPPED 13:15:27Z (verified: no radiance-test process, host port 8000 unbound) for the leg's port; the trap restore at the verdict: W14_ATTEMPT 1 14:15:03Z, W14_ENGINE_SETTLE 241 s (the r425 bcs-reset guard held with a second to spare), KERNEL_EVENTS n=0, W14_HEALTH_OK 14:23:16Z on identity qwen3.8-flashnext + one real generation, W14_FINAL rc=0, W14_RESTORE rc=0 14:23:23Z; THE OUTAGE 4076 s = 67 min 56 s, all one clean attempt. HYGIENE: NO oom, NO kernel faults; the foreign containers untouched; the arc container killed at close-out; the rig left on the W14 incumbent; born redaction NINE banked files two address classes (the main-LAN rig form 291 byte occurrences across 8 files + the request-source docker-pool form 287 across 9) byte-exact perl BEFORE the bank's first commit under the sweep's full rfc1918 pattern (results/REDACTION-2026-12-14-p77-r428.md), the re-sweep zero matches; THE COMPRESSED-TRANSPORT CLASS (held): the pull's two tgz transport archives carried the raw bytes inside compressed members, invisible to both the sweep and a plain grep — removed BOTH SIDES after the extracted trees were proven complete (326/326 + 11/11). THE r427 LANDING STAGE LOG (a commit cannot carry the record of its own merge): PR #415 -> squash `dafc9cfe` MERGED 2026-12-14T09:21:54Z, subject-only ZERO trailers (verified), pushed to BOTH remotes, branch deleted everywhere, the gated landing's own gates GREEN 3/3. p74t remains a WORKING CANDIDATE, UNGATED (law 11, the WIDENED all-models precondition stands). NEXT: r429 — the dtype-identity tag + the ladder (the mamba key-lineage registry, the MXPOSMAM record's own named successor term; the ARC_SNAP_PROBE mkl diagnostic) -> r430 the qwen4 per-lane LMC matrix (fp8 / mxfp8 / mxfp4 / mxk8v4) -> r431 the NEW gemma LMC leg -> r432 the qwen3.8 MX-lane ladder re-proof -> the frozen-snapshot compare -> the EXTHR window-accounting capture point + the MIX1 CPU-LRU class -> the dense qwen3.8 churn-cell load proof -> the multimodal + compile-lane rungs -> P7.8 the faces battery (the pre-upgrade baseline) -> P8.0-P8.6 the v0.33.0 base upgrade -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE) -> P7.10 the docs-currency final phase (the LAST phase) (r428) (2026-12-14)

## P7.7 r427 — THE DEGENERATE-RATE RESOLUTION BATTERY v2 + THE MX CENSUS ON p74t: **THE BATTERY CONTRACT GREEN (HELD-KNOWN — deg 2/17 native vs 2/17 loaded, fisher_p 1.0; THE ISOLATION ARM REVERSED THE SUSPICION — 0/4 loaded vs 2/4 native degenerate, the two r426 degenerate texts NOT reproduced across boots; BOTH MAJORITIES 1400) — THE P1WINDOW DRIFT DECOMPOSED (THE DECODE-BOUNDARY MAMBA PAGE: A READER-MODEL GAP, THE ENGINE CLEAN) — THE SIX MX FAILs = THE CENSUS LINE-FORM DEFECT (THE TRUE CENSUS RE-DERIVED AT BANK TIME: 1888 STORES / 504 LOADS, MISS 0, P1N 504/504 — AND THE MAM SEAT'S START GEOMETRY, A NEW FINDING) — AN HONEST RED, GATE_FAIL=7** (R427_DEGRATE_VERDICT RED 2026-12-14T07:42:00Z; bank `results/2026-12-14-p77-r427-degrate-mxrt/`, 622 SUMS members + the bank-time two-reader recount RECOUNT_OK terms=386 fails=0 in five modules; tools commits `7b5724ca` + `cbe18e32`) — the leg the r426 NEXT defined, on the qwen4 lane `qwen4-35b-a3b-fp8` at the cell-A posture ARC_SPEC=3 kv=fp8_e4m3 idx=fp8 on `vllm-arc:v0.30.0-b70-p74t` (the installed kit re-proven in-image, the r426 cell-C leg carried verbatim) — **the champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx; no env change, no engine bytes changed)**. **THE TWO-ATTEMPT RECORD:** attempt 1 (R427_LMC_BEGIN 05:55:19Z) the LAUNCH-CHAIN QUOTE RED — twelve preflights green, R427_C_BOOT_OK 05:57:09Z, then R427_C_IDENTITY: FAIL (the port's responder not this leg's own live EngineCore): the serve script ran on a mangled chain, the `'SP=` seat an ODD 7-quote form (the current runner carries 6 — the selftest's own quote law convicts the attempt-1 bytes alone, 1 violation vs 0, re-executed at bank time over the banked as-run runner 4a95b2c0), twenty substantive arms FAILed vacuously (every capture the 0-byte record), the runner Terminated mid-battery after the 06:06:10Z warm trigger read stores_now=0, NO verdict line, and NO W14 outage (the leg never stopped the incumbent — W14_ALREADY_HEALTHY 06:15:03Z, W14_RESTORE rc=0 the last line); the fix `cbe18e32` — the launch-chain hardening (the quote fix, the verified W14 stop, the identity hard stop, the selftest arm G that convicts the attempt-1 bytes by construction); the re-leg (R427_LMC_BEGIN 06:39:51Z) the ship GREEN on its first call (R427_SHIP_MD5_OK, 7 files), the launch its own separate ssh call, R427_W14_STOPPED 06:40:48Z verified, the three offline proofs green (R427_PROBEPROOF_OK + R424_RTPROOF_OK 33/0 + R427_MXPROOF_OK 45/0), R427_C_BOOT_OK 06:54:33Z, R427_C_IDENTITY_OK on qwen4-35b-a3b-fp8 — one boot, the verdict. **THE BATTERY v2 GREEN — R427_BAT_CONTRACT: HELD-KNOWN** (`battery_verdict contract=HELD-KNOWN why=the_loaded_majority_states_the_known_answer parsed_n=21 parsed_l=21 fisher_n=17 fisher_l=17 iso_n=4 iso_l=4 deg_n=2 deg_l=2 iso_n_deg=2 iso_l_deg=0 fisher_p=1.0 iso_p=1.0 r426_l4=differ r426_ls2=differ nat_det=NONDET nat_fd=0 ld_det=NONDET ld_fd=1 x_det=NONDET x_fd=0 known_n=11 known_l=17 maj_n=1400 maj_l=1400 cap_n=13 cap_l=7 sigbad=0`): **the rate term** deg_n=2 (N4, N8) against deg_l=2 (L2, L6) over the 17+17 Fisher population, fisher_p=1.0 — the r426 0-of-14 vs 2-of-14 asymmetry did NOT survive a population built to see it: degenerates are not a loaded-side monopoly, the native side carries them at the same rate; **THE ISOLATION ARM REVERSED THE SUSPICION** — the four r426 degenerate-text repeats (R*L loaded, R*N native), the arm built to convict a deterministic loaded-content class, read iso_l_deg=0/4 LOADED against iso_n_deg=2/4 NATIVE (R2N, R3N), the two r426 degenerate texts NOT reproducing on this boot (r426_l4=differ, r426_ls2=differ; this leg's L4 / LS2 completions 602 / 801 tokens) — the degenerate class a per-sample greedy phenomenon, never a property of the loaded bytes; **the answer term a majority, never a single read**: maj_n=1400 maj_l=1400, known_l=17 > known_n=11 (the loaded side stated the known answer MORE often), cap_n=13 cap_l=7; the covariates recorded never gated (nat_det / ld_det / x_det all NONDET — the greedy natives diverge at the first token among themselves, the r426 cell-F finding re-held); sigbad=0 (every pass in its own mode, the isolation rows included), R427_BAT_NONVACUOUS 21+21. **THE P1WINDOW DRIFT — the seventh FAIL, a READER-MODEL GAP** (`chunk_class P1WIN DRIFT pt=14931 ct=469 stored=22 exp=10 extra=ma:1152`, `chunk_gate pre=EXACT win=DRIFT pre_stored=10 win_stored=22 stores1=32 s1eq=1`): the pass-1 window holds 22 Stored lines — eleven per worker (idx {8064, 4608, 1152, 1152} + attn the same + mam {1152 x 3}) where the plan model emits ten; the eleventh line is THE DECODE PAGE CROSSING — 14931 + 469 = 15400 crosses the page boundary at 14976 = 13 x 1152, so the mamba tier banks one more page during decode (mam_dec = 1 per worker, stored == 2 x (exp + mam_dec) == 22); pre=EXACT (the warm trigger DID flush), s1eq=1 (the STORES1 accounting closes at the live at-gate count 10 + 22 == 32 == churn_pass1_store_lines), **THE BATTERY CONSERVATION LAW** (serveC_final.log the pre-battery snapshot at 474 Stored lines == the warm trigger's stores_now=474; serveC_afterbat.log the full log at 970; 970 − 474 == 496 == the sum of the 40 battery marks windows' stores — ZERO battery stores outside the windows), T==N on every Stored line of both logs (474 + 970, zero mismatches), the 42-window twin (21 native plan-shape windows with the completion page embedded, 21 loaded retrieval-shape windows `idx{13824:1,1152:1}|attn{13824:1,1152:1}` with loads==2), the mam tier the OFF-THREAD LAG PATH (the full plan + mam_dec law on the P1 flush container; ten tight windows hold timing stragglers, recorded) — the engine's store plan is exactly the plan plus the decode-boundary page; the READER is the term lacking the mam_dec model (the r428 generator adds the decode term). **THE SIX MX FAILs — THE CENSUS LINE-FORM DEFECT, AND THE TRUE CENSUS:** R427_C_MXWRAP / MXARM / MXLOAD / MXP1 / MXVAC / MXPOS all routed on a shipped mx_gate line of zeros (`R427_MX_END ... loaded_win_21_empty_21_loads_0_miss_0_posk_0_posm_0_posunk_0_p1n_0_nat_0_armed_idx_0_armed_mam_0_p2_0_0_p1win_0_0_0_0_wrap_0`) because `mx_census_all` tests `ln.startswith("[r427mx] store")` while the live registry lines carry the vLLM logger prefix (`(Worker_TP0 pid=963) [r427mx] store tier=idx si=7 start=0 ...`) — the shipped census read ZERO from logs holding 2392 registry lines; THE ESCAPE ANALYSIS: the mx proof's own line-form arm passed (R427_MX_CHECK PASS G) because the offline harness prints BARE lines — the live logger-prefixed form was never exercised; THE BANK-TIME PROOF: the verbatim reader reproduces mx_census.txt byte-identically (the zero-read is the reader's own output), THE ONE-LINE PREFIX FIX derived from the shipped body (the needle located by count == 1) executes on the same argv and inputs and reads the TRUE census — stores=1116 inside the windows, loads=504, whole-log 1888 stores / 504 loads, wrap_installed=3 deferred=3 wfail=0 notinst=0 rtfail=0 — the prefix-tolerant regex twin (its field names read off the as-run overlay's own print statements) re-derives the TRUE census field by field over all 42 windows and re-sums the TRUE mx_gate on every key, the WHOLE-LOG LAWS (the si/li counters per tier per worker, monotone in event order across the whole log: idx si 0–876 and mam si 0–66 on each worker, 1754 + 134 == 1888 stores, 504 loads = 462 idx + 42 mam; a miss carries the −1/0 forms; a hit's src_start the start of its first store line; a load under the first store's start reads pos=1) holding on every line; **THE TRUE CENSUS** `loaded_win_21_empty_0_loads_504_miss_0_posk_462_posm_42_posunk_0_p1n_504_nat_0_armed_idx_26_armed_mam_6_p2_24_24` — every one of the 504 loads a HIT (miss=0: the wrong-object class EMPTY at both connector seats), every one carried by an ARMED pass-1 store (p1n=504), the 21 native windows load-free, the P2 window 24/24 (22 idx + 2 mam); on the TRUE census seven of the eight gates hold — MXPOS alone FAILs on posm=42; **THE MAM SEAT'S START GEOMETRY (a new finding):** the posm population is exactly the mam tier — all 134 mam stores in the whole log carry start=0 (the MambaPageConnector store seat passes no chunk start) while every mam load carries the true chunk start 11520, each citing its digest's first store (nstarts=1) — pos=0 by construction, the position term STRUCTURALLY unreadable at that seat, never a wrong-object defect (hit=1 on all 42); the idx tier fully green — 462 idx loads, every one pos=1 under its own chunk start: the key-lineage law HOLDS at the idx tier; the r428 restatement (the mam store seat passes or derives the true starts, or the gate scopes posm to the idx tier with the mam term the recorded covariate). **THE CELL-C CENSUS CARRIED GREEN (the r426 record re-held):** fm2 714/714 clean non-vacuous ZERO null-blocks concurrent_writer=0, fm3 22/22, FMREG x2 at the TRUE strides, UNREGISTERED quiet, the r421 slot-plan fix holding (hook_4 wrap_4 walk_1 walk_enginecore_1, six absences quiet), the INSTANCE seat x3, MTP class=RECOVERED p1 278-of-570 rate 0.4877 vs p2 666-of-1080 rate 0.6167 ratio 1.2644 on CLEAN outputs (rep_guard class=CLEAN), `rt_census store=714_of_714_fm2 load=22_of_22_fm3 rows=25344 hit=25344 miss=0 zero_hit=0`, rt_lineage IDENTITY (window 7-20 both workers, p1=25344 nonp1=0), chunk_load loads=2 ks=11 loadbad=0 cls=EXACT (the retrieval fired x2, the workers surviving the r394e death site), the churn clock byte-equal the r420–r426 banks (pool 316,888 / target 396,110 / cumulative 402,566, 32 pass-1 store lines), KVF/FORM/XFER 2/2/2, SEEDDROP 0, EXTHR the engine cumulative only. **THE BANK-TIME TWO-READER RECOUNT (RECOUNT_OK terms=386 fails=0), five modules** (the driver + cells + battery + chunk + mx + attempt1): Reader A real grep -c through PATTERN FILES, Reader B independent re-derivation, the embedded readers extracted from the AS-RUN runner bytes and EXECUTED VERBATIM (the v2 oracle reader, the chunk reader, the mx census, the quote law), the verdict line composed from the runner's own RED template over the census terms BYTE-EQUAL to the banked line, the as-run identity EIGHT files pinned THREE ways (the rig close-out record == the bank as_run copy == the tracked tree; the ship tool's own RUNNER_MD5 pin); the recount's own drafting defects caught by its own oracle PRE-GREEN — the per-window si/li law (the counters are whole-log; the windows a subset), the P2 all-pos law (the mam geometry), the compound threshold forms, the echo spellings (the runner's FAIL forms spell their terms differently from the census keys), the MXV variable-map prefix, the caret-anchor-without-re.M trap (twice), the chained-comparison `in ... == (...)` trap, the set-iteration term order (caught by a two-run byte compare); the lint round (UP030 x6) with the re-run proof, two consecutive runs byte-identical. **THE W14 CLOSE-OUT — THE r425 HARDENING VALIDATED LIVE:** the incumbent stopped 06:40:48Z for the leg's port; the EXIT-trap restore's W14_ATTEMPT 1 at 07:42:00Z (ENGINE_SETTLE 241 s >= 240, the bcs-reset guard held), SERVE_LAUNCHED 07:46:01Z, **W14_BOOT_STALL 07:54:47Z — the posture log silent 422 s > 420 s, hung, not slow: THE FIRST LIVE FIRING of the boot-stall fast-fail**, KERNEL_EVENTS n=0 (a hang without a kernel event), W14_ATTEMPT 2 (the ONE RETRY), ENGINE_SETTLE 241 s, HEALTH_OK 08:03:43Z on identity qwen3.8-flashnext + one real generation, W14_FINAL rc=0 + W14_RESTORE rc=0 08:03:49Z; THE OUTAGE 4975 s = 82 min 55 s (the restore's own span 1303 s, attempt 1 consuming 767 s before the fast-fail) — the longest of the P7 lane, recorded honestly. HYGIENE: NO oom, NO kernel faults; the foreign containers untouched; the arc container killed at close-out; the rig left on the W14 incumbent; born redaction TEN banked files two address classes (the main-LAN rig form 305 byte occurrences across 8 files + the request-source docker-pool form 297 across 7 — the heaviest member the trap restore's own posture capture serve_posture_before.log 232/227) byte-exact perl BEFORE the bank's first commit under the sweep's full rfc1918 pattern (results/REDACTION-2026-12-14-p77-r427.md), the re-sweep zero matches; THE COMPRESSED-TRANSPORT CLASS (new): the two transport archives of the pull carried the same raw bytes inside compressed members, invisible to both the sweep and a plain grep — removed after the extracted trees were proven complete against them (326 + 18 members, the clean members byte-identical by md5). THE r426 LANDING STAGE LOG (a commit cannot carry the record of its own merge): PR #414 -> squash 65ad3912 MERGED 2026-12-14T03:35:03Z, subject-only ZERO trailers (verified from the live record), pushed to BOTH remotes, branch deleted everywhere, the gated landing's own gates GREEN 3/3. p74t remains a WORKING CANDIDATE, UNGATED (law 11, the WIDENED all-models precondition stands). NEXT: r428 — the generator fix round + re-leg (the mx census prefix fix paired with a proof arm that prints through the logger-prefixed form; the MXPOS restatement — the mam store seat's starts, or the idx-scoped posm; the chunk decode-boundary term; the retired stale texts) -> r429 the dtype-identity tag + the ladder -> r430 the qwen4 per-lane LMC matrix (fp8 / mxfp8 / mxfp4 / mxk8v4) -> r431 the NEW gemma LMC leg -> r432 the qwen3.8 MX-lane ladder re-proof -> the frozen-snapshot compare -> the EXTHR window-accounting capture point + the MIX1 CPU-LRU class -> the dense qwen3.8 churn-cell load proof -> the multimodal + compile-lane rungs -> P7.8 the faces battery (the pre-upgrade baseline) -> P8.0-P8.6 the v0.33.0 base upgrade -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE) -> P7.10 the docs-currency final phase (the LAST phase) (r427) (2026-12-14)

## P7.7 r426 — THE ORACLE-STABILITY ROUND: **THE ORACLE CONVICTED NONDETERMINISTIC AT THE SOURCE (CELL F, THE LMC-OFF CONTROL — THE SAME GREEDY REQUEST ANSWERED 1001 THEN 1400 ON THE SAME BOOT, F0's COMPLETION BYTE-IDENTICAL TO CELL C's P1, TOKENS AND TEXT), THE ROBUST MAJORITY 1400 ON EVERY POPULATION, THE CHUNK-PLAN ANSWER (N STORED = THE CHUNK SIZE, T==N, THE PASS-1 WINDOW EXACT, THE LOAD BOUNDARY 11 PAGES) — AND ONE HONEST FAIL: THE LOADED SIDE CARRIED TWO DEGENERATE COMPLETIONS WHERE THE NATIVE SIDE CARRIED NONE** (R426_ORACLE_VERDICT RED GATE_FAIL=1 2026-12-14T01:08:27Z; bank `results/2026-12-14-p77-r426-oracle-stab/`, 299 SUMS members + the bank-time two-reader recount RECOUNT_OK terms=347 fails=0; tools commit `490fa733`) — the leg the r425 NEXT defined: the native-oracle control legs + the robust-answer battery (the answer term a MAJORITY over coherent completions, never a single native read) + the adapter chunk-accounting question (11 slabs per tier for a 14,931-token prompt) + the trap-grep additions from the r425 W14 post-mortem (ENGINE_SETTLE | BOOT_STALL | KERNEL_EVENTS | ATTEMPT), on the qwen4 lane `qwen4-35b-a3b-fp8` at the cell-A posture ARC_SPEC=3 kv=fp8_e4m3 idx=fp8 on `vllm-arc:v0.30.0-b70-p74t` (the installed kit re-proven in-image: R426_MANIFEST_OK — the fixed adapter 49f4d10b + the r421 wheel hook 83b4baa1 + the platform 6dc9ad4b + the r418 detector 56383217 + the r418 transfer shadow 6c4dd9f4 + the HMA connector 8348b5bb) — **the champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx; no env change, no engine bytes changed)**. **THE FIRST-CALL SHIP/LAUNCH RECORD:** the ship GREEN on its first call (R426_SHIP_MD5_OK — five files, every pin verified on both sides: the overlay 7efb846e + the r416 control eb7a5415 + the r420 proof c79136a8 + the rt proof 069a8539 + the runner 431d86cc), the launch its own separate ssh call (the ssh-ship-race law), R426_LMC_BEGIN 00:02:24Z on the first poll — **THE FIRST SINGLE-PASS LEG OF THE P7 LANE SINCE r423** (no attempt-1/attempt-2 record, both boots first-attempt; both offline proofs green on the leg's first preflight run R420_PROBEPROOF_OK 42/0 + R424_RTPROOF_OK 33/0). **THE ORACLE INSTABILITY, PROVEN AT THE SOURCE — CELL F, THE LMC-OFF CONTROL** (`ARC_LMC=0`, NO probe overlay): **warm=NONDET/22** — the same greedy request, the same boot, LMCache OFF: F0 answered **1001** (ct 383, finish stop), F0b (the request re-sent) answered **1400** (ct 387, finish stop), the completions diverging at token 22 — the instability survives the removal of every LMCache byte: it is the engine's own nondeterminism; **F0's completion is BYTE-IDENTICAL to cell C's P1** (ids_md5 136a65fbc913 AND text_md5 2fa1e600775a36a4f1050d2926bb516a, both banks equal — the r425/r426 P1 1001 read is not an LMCache artifact and not noise: the engine's 1001 sample path is BIT-REPRODUCIBLE across boots and lanes); salt=NONDET/1 (F0 vs the cold recompute F1=1400), xboot=NONDET/1, cellc_greedy=NONDET/1 (cell C's own greedy natives P1 N1 N2 N3 diverge among themselves at the first token); **THE ROBUST ANSWER STABLE AT 1400 ON EVERY POPULATION**: the natives maj=1400 voters=10 (known 9; P1's 1001 the single minority, L2 the loaded-greedy twin of the same minority read), the loaded maj=1400 voters=8, cell F majority=1400 voters=8, cellc_maj=1400 — the r425 fix PROVEN, the single-read answer term (the r423/r424/r425 A_CHURNSCORE instability) retired; `cellF_lmcoff: connector_lines=0 stored_lines=0 load_events=0 mx_lines=0` — every term ZERO under ARC_LMC=0, the control honest (R426_F_LMCOFF_OK + R426_F_BOOT / R426_F_POSTURE / R426_F_SKIN / R426_F_HOOK / R426_F_QUIET / R426_F_NATIVE green). **THE CHUNK-PLAN ANSWER — N STORED = THE CHUNK SIZE:** **THE T==N LAW proven through a GNU grep BRE BACK-REFERENCE** (`Stored \([0-9][0-9]*\) out of total \1 tokens`): the back-reference count == the plain Stored count == the python pairwise count over all three serve logs — 472 (serveC_final) / 708 (serveC_afterbat) / 0 (serveF — the LMC-off control carries no store lines at all); **THE PASS-1 WINDOW EXACT** (`chunk_gate pre=EXACT win=EXACT pre_stored=10 win_stored=20 stores1=30 s1eq=1`): the reader's own chunk plan, P=1152 B=8192 k-set [11] — twelve whole prompt pages (13,824) + a partial page (1,107 tokens, 45 free), the first prefill batch B//P = 7 pages = **8064**, the prefix cut stands the last whole page alone = **4608 + 1152**, one decode-driven chunk (free=45 <= ct=383) = **1152**, the size sum **14976 = (14931//1152 + 1) x 1152** per worker x2 = the 20 lines, and the 10 pre-churn warm stores + the 20 window stores == the banked churn_pass1_store_lines=30 (R426_A_P1WINDOW_OK); the loaded windows read `idx{13824:1,1152:1}` — the whole pages + ONE page (the prefix served from the store), the natives the cold shape {8064, 4608, 1152, 1152}; **THE LOAD BOUNDARY** — `chunk_load loads=2 ks=11 loadbad=0 cls=EXACT allowed=[11]`: every fired load event attn == idx == **12672 = 11 pages x 1152** (R426_A_CHUNKLOAD_OK — the deepest boundary at which the probe's chunk plan banks a mamba object, the joint lookup's answer), R426_A_LOADEQ_OK, R426_A_CHURNLOAD_OK (the retrieval fired x2, the workers surviving the r394e death site), R426_A_LOADVACUITY_OK (ZERO loads through the native phase); **THE WARM-TRIGGER ACCOUNTING CLOSED**: the afterbat file's 708 Stored lines = 472 before the first battery mark + 236 == the sum of the 19 battery windows' stored counts (the P1/P2 windows sit before the first mark, inside the warm count), per-worker parity 354/354, ZERO lagged spans escaped the flush. **THE ONE HONEST FAIL — `R426_BAT_CONTRACT: FAIL` (BROKEN-DEGENERATE, deg_n=0 / deg_l=2):** the robust contract (the KNOWN answer 1400 must hold on BOTH sides as the MAJORITY over coherent completions, and the DEGENERATE count must not be a loaded-side monopoly) honestly stayed RED — **L4** (greedy-loaded, finish length, cls=repetition dom=0.01 zr=0.0647) and **LS2** (sampled-loaded, finish length, cls=repetition dom=0.2008 zr=0.0205, a digit-salad tail), every other loaded record coherent, the natives ZERO degenerates in their whole 10-record greedy population; the honest cross-read recorded not gated (the covariates R426_BAT_NATIVE_DET / R426_BAT_LOADED_DET RECORDED: nat_det / ld_det / x_det all NONDET fd=1): degenerates are NOT a loaded-side monopoly across the whole leg — cell F's **FS3** (a SAMPLED NATIVE) went degenerate (999…9, dom=0.238), and FS1's capped coherent tail read 140 stated 140 — the loaded-vs-native degenerate RATES (2-of-11 vs 0-of-10 greedy) are a small-population comparison, the resolution battery (larger populations, the r427 round) the fix, the gate honestly RED until the loaded-greedy L4 class is isolated or shown to fire natively at the same rate. **THE CELL-C CENSUS CARRIED GREEN (the r425 record re-held):** fm2 714/714 clean non-vacuous ZERO null-blocks concurrent_writer=0, fm3 22/22, FMREG x2 at the TRUE strides, UNREGISTERED quiet, the r421 slot-plan fix holding (hook_4 wrap_4 walk_1 walk_enginecore_1), the INSTANCE seat x3, MTP class=RECOVERED p1 240-of-426 rate 0.5634 vs p2 239-of-456 rate 0.5241 ratio 0.9303 on CLEAN outputs (rep_guard class=CLEAN 0.0152/0.5050 0.0158/0.5239 — the coherent-guard discriminator live, the acceptance honestly NOT inflated), `rt_census store=714_of_714_fm2 load=22_of_22_fm3 rows=25344 hit=25344 miss=0 zero_hit=0 lineage=IDENTITY`, the churn clock byte-equal the prior banks (pool 316,888 / target 396,110 / cumulative 402,566, 30 stores, ZERO native-phase loads, the retrieval fired x2 with the workers surviving), KVF/FORM/XFER 2/2/2, SEEDDROP 0, EXTHR the engine cumulative only; the r426_hypotheses ledger: slot_plan=FIXED, round_trip=IDENTITY (SCOPE the armed TWO_HS attention tier only — the hunt moves to the idx/mamba tiers + the consumer side, the r409b set), identity_contract=OPEN (the honest BROKEN-DEGENERATE cross-read). **THE BANK-TIME TWO-READER RECOUNT (RECOUNT_OK terms=347 fails=0), four modules** (the driver + cells 154 + battery 114 + chunk 79): Reader A real grep -c through PATTERN FILES, Reader B independent re-derivation (incl. the page-arithmetic twin for the chunk plan), the embedded readers (chunk_read, the oracle reader, rep_guard, mtp_class, the churn classifier) extracted from the AS-RUN runner bytes and EXECUTED VERBATIM, each reproducing its banked line byte-identically; the as-run identity SIX files pinned THREE ways (the rig close-out record == the bank as_run copy == the tracked tree; the ship tool's own RUNNER_MD5 pin == the as-run runner); **THE NEW READER LAWS** this leg's own drafting defects forced, each caught by the recount's own oracle PRE-GREEN: **THE DRIVE-COLON LAW** (chunk_read parses argv by splitting on "=" then ":" — an absolute Windows path's `C:` splits it: verbatim re-execution runs over BANK-RELATIVE paths with cwd at the bank root), **THE BARE-CR LINE LAW** (the serve logs carry 221 bare-CR progress bytes — a universal-newline reader counts +216 phantom lines; every line-number twin reads the BYTES as wc -l does), **THE CLASS-PREFIX CAPTURE LAW** (the runner's `grep -o "class=[A-Z]*$"` captures WITH the class= prefix — the verdict reads `_mtp=class=RECOVERED` — while `RTLG_CLS=${RTLG#lineage=}` is STRIPPED: a verdict-term re-composer reads which form the runner used, never assumes one), **THE LINE-HEAD WORD-BOUNDARY LAW** (`rt_lineage` is also the head of `rt_lineage_lo` / `_hi` — the line fetch takes the head followed by a NON-WORD char); the verdict-line composition over all 41 census terms == the banked line byte-identical; the two text forms asserted both ways (the raw repr body vs the decoded text: len 988/1076, metrics 0.0152/0.5050 vs 0.0095/0.5172, both CLEAN); the lint round (UP031 x3 + E501 x3) fixed with OUTPUT BYTES IDENTICAL, the re-run cmp proof. **THE W14 CLOSE-OUT — the r425-hardened restore CLEAN ON ITS FIRST ATTEMPT:** stopped 00:03:16Z for the leg's own port; the trap fired at close-out — W14_ATTEMPT 1 01:08:28Z, GPU_MEM_BEFORE_BOOT 43 MiB both cards, **W14_ENGINE_SETTLE 01:12:29Z since_restart=241s** (the r425 bcs-reset guard: no boot inside 240 s of the restart — memory-free is not quiescence — held with a second to spare), W14_KERNEL_EVENTS n=0, W14_SERVE_LAUNCHED 01:12:29Z, W14_HEALTH_OK 01:17:12Z on identity qwen3.8-flashnext + one real generation, W14_FINAL rc=0, W14_RESTORE rc=0 01:17:18Z; **THE OUTAGE 4436 s = 73 min 56 s** (the shortest of the lane since r423; the evidence dir `closeout/w14_restore_20261214_010827` byte-identical to the rig's own); NO oom, NO kernel faults; the foreign containers untouched; the arc container killed at close-out; the rig left on the W14 incumbent. **HYGIENE:** born redaction NINE banked files, two address classes, byte-exact perl BEFORE the bank's first commit under the sweep's full rfc1918 pattern (`<rig-addr>` 432 byte occurrences across 8 files — the engine's DP-group leader banner line — + `<rig-addr2>` 434 across 8 — the APIServer access-log request-source form; the heaviest member the trap restore's own posture capture, 365/364; `results/REDACTION-2026-12-14-p77-r426.md`), the re-sweep zero matches; the SSH-client class did not occur. **THE r425 LANDING STAGE LOG** (a commit cannot carry the record of its own merge): PR #413 -> squash `2160702a` MERGED 2026-12-13T18:26:40Z, subject-only ZERO trailers (verified), pushed to BOTH remotes, branch deleted everywhere, the gated landing's own gates GREEN 3/3 (landed through `tools/ar/r422_land_gated.py`). p74t remains a WORKING CANDIDATE, UNGATED (law 11, the WIDENED all-models precondition stands). **NEXT: r427 — the degenerate-rate resolution battery** (larger populations on both sides: the loaded-greedy L4 repetition class isolated or shown to fire natively at the same rate; the FS3 sampled-native class in the population) + the r409b consumer-side hunt (the idx / mamba tiers' content mapping, the lookup key lineage, the attention-side row selection — the round-trip IDENTITY holds at the armed TWO_HS attention tier only) — then the frozen-snapshot compare, the EXTHR window-accounting capture point + the MIX1 CPU-LRU class, the per-lane LMC matrix (fp8 / mxfp8 / mxfp4 / mxk8v4), the dense qwen3.8 churn-cell load proof, the NEW gemma LMC leg, the multimodal + compile-lane rungs, P7.8 the faces battery (the pre-upgrade baseline), P8.0-P8.6 the v0.33.0 base upgrade, P7.8b the professionalization sweep, P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE), P7.10 the docs-currency final phase (the LAST phase) (r426) (2026-12-14)

## P7.7 r425 — THE THREE-CELL VEHICLE ON p74t: **THE TRACKED-GENERATOR FIX ROUND PROVEN LIVE (rt_lineage IDENTITY 25344 OF 25344 OVER 22 LOADS — THE ZERO-COUNT LAW IN THE SHIPPED READER, THE r424 FAIL 1 CLOSED AT THE SOURCE AND ITS OWN BANK RE-READ), THE LAUNCH-CHAIN FIX PROVEN LIVE (CELLS D + E GREEN: THE UNCONDITIONAL HOOK ATTACHES ON EVERY MODEL), THE PROBE-CAP HEADROOM (NEITHER PASS CAPPED, THE ANSWER TERMS READ COMPLETED TAILS) — AND ONE HONEST FAIL: THE ANSWER-SPLIT p1=1001 vs p2=1400, BOTH COHERENT, THE ORACLE ITSELF CONVICTED UNSTABLE** (R425_LMC_VERDICT RED GATE_FAIL=1 2026-12-13T14:58:27Z; bank `results/2026-12-13-p77-r425-lmc-cells/`, 598 SUMS members + the bank-time two-reader recount RECOUNT_OK terms=189 fails=0; tools commits `dda52052` + `970d96f3`) — the leg the r424 NEXT defined: the fix round (the zero-count-bound reader law IN the shipped lineage reader, the ledger UNREADABLE arm, the stated-answer classifier term, PROBE_CAP 512 -> 1024) + the TWO NEW WALK-LINE CELLS (cell D the dense `qwen3.8-27b-fp8` at the r417 control posture, cell E `gemma4-31b` at the certified LMC-off r301 GEMMA_NAT posture) alongside the r424 cell-C re-run, THE LEG RAN LIVE TWICE: attempt 1 RED GATE_FAIL=21 = ONE launch-chain defect (a blank line inside the env-prefix backslash continuation made env-with-no-command PRINT the environment — the serve script ran BARE at script defaults: the BASE image, the arc-test name, the wrong model on BOTH cells, cell E never saw gemma, graph=0, the runner polling containers that never existed; the orphaned-env dump printed SSH_CONNECTION/SSH_CLIENT — a third redaction class), THE LAUNCH-CHAIN FIX committed `dda52052` (no trailing newline on the @@D_POST@@/@@E_POST@@ substitutions — the chain reaches bash as ONE logical command; the re-derived needles pinned runner 1890fdaab535ebe58355d03bc313b044 + ship 0ba04dca9813e57efd374672b010d419; THE LAUNCH-CHAIN LAW in selftest arm G 18: the extracted D + E chains EXECUTED in real bash against a stub serve script, the arm catching its own harness leak before green), the re-leg proving it LIVE (both cells on `vllm-arc:v0.30.0-b70-p74t` under `arc-p74t` with their true models, graph=1, spec=3 D / spec=0 E) — the qwen4 lane `qwen4-35b-a3b-fp8` at the cell-A posture ARC_SPEC=3 kv=fp8_e4m3 idx=fp8 (the installed kit re-proven in-image: the fixed adapter 49f4d10b + the r421 wheel hook 83b4baa1 + the platform 6dc9ad4b + the r418 detector 56383217 + the r418 transfer shadow 6c4dd9f4 + the HMA connector 8348b5bb) — **the champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx; no env change, no engine bytes changed)**. **THE FIX-ROUND READERS, PROVEN LIVE:** `R425_C_RTLINE_OK` — IDENTITY at the armed tier BYTE-IDENTICAL: `rt_lineage window=1068:0-20,962:0-20 sig=1 loads=22 hits=25344 p1=25344 nonp1=0 smin=7 smax=17 early=0 late=0 wbad=0 ex=[] seq_bad=0 unread=0 nofile=0 sumbad=0 tbl_extra=0 zdef=2 lineage=IDENTITY` — the zero-count law shipped IN the reader (the armed window's EMPTY lo bound reads as the count 0 it represents, `zdef=2` the two legitimate-0 lo bounds, `wnobound` reserved for an unreadable bound file) — THE r424 FAIL 1 CLOSED AT THE SOURCE; the r424 CROSS-READ: the fixed reader over the r424 bank's own five rt files reads `IDENTITY window=1074:0-20,962:0-20` with every content term equal to the r424 banked line's own while the banked line itself keeps its as-run UNREADABLE record (wbad=2 unread=22) — BOTH readings banked side by side; `R425_C_MTPACC_OK` class=RECOVERED ON CLEAN OUTPUTS: p1 native 347-of-642 rate 0.5405 (window 171) vs p2 loaded 226-of-492 rate 0.4593 (window 129), ratio 0.8499, with the coherent-guard discriminator LIVE (rep_guard class=CLEAN p1_dom=0.0133 p1_zr=0.4883 p2_dom=0.0170 p2_zr=0.5457 — the r424 UNPROVEN flag settled: a RECOVERED ratio OVER coherent non-repetitive outputs); the PROBE-CAP HEADROOM: both passes at their own finish stop (native 558 / lmc 390), NEITHER at the 1024 cap — the r424 FAIL 2 class closed at the source; the STORES1 temporal->content law recorded (the 30-store marker is a TEMPORAL echo; the honest re-derivation is the pass-1 SpecDecoding timestamp span 14:22:07 -> 14:23:27, exactly 30 Stored lines: 18x1152 + 4x4608 + 4x6912 + 4x8064; whole-log 472). **CELL C GREEN EVERYWHERE EXCEPT THE ONE CONTRACT:** fm2=714 clean non-vacuous ZERO null-blocks concurrent_writer=0, fm3=22/22, FMREG x2 at the TRUE strides (6893568, 512, 256, 1), UNREGISTERED quiet, the r421 slot-plan fix holding (hook_4 wrap_4 walk_1 exactly once on the EngineCore), the INSTANCE seat x3, KVF/FORM/XFER 2/2/2, SEEDDROP 0, the churn clock byte-equal the r420/r423/r424 banks (pool 316,888, target 396,110, cumulative 402,566), 30 store events, ZERO native-phase loads, the retrieval fired x2 with the workers surviving (the r394e death site a THIRD time), 2 load events both attn=12672 idx=12672, coverage 0.8487, EXTHR recorded as the engine cumulative rate only (never cost evidence). **THE SINGLE FAIL — `R425_A_CHURNSCORE: FAIL` cause=answer-split — THE ORACLE, NOT THE LANE:** p1 (native, ct 558, finish stop) answer=1001 stated=1001 vs p2 (loaded, ct 390, finish stop) answer=1400 stated=1400, both coherent (rep 0.013/0.488, 0.017/0.546, class CLEAN) — the contract honestly stays RED (answer identity is the term), but the recount needles CONVICT THE NATIVE PASS: the p1 text carries hotel-1000-1565 x3 and mike-1399-3347 x0 (it stopped reading at manifest entry 1000, stated 1001) while the p2 text carries mike-1399-3347 x2 and states 1400 — CORRECT, the known answer — THE LOADED PATH READ MORE OF THE MANIFEST THAN NATIVE ON IDENTICAL PROMPT+SEED; the dense CHURND witness (cell D, ct 163, finish stop) makes the SAME initial 0..1000 read, VERIFIES via mike-1399-3347 and SELF-CORRECTS to 1400 (ends `= 1400.`) — the misread an ORACLE-MODE artifact, not a lane defect; **THE ORACLE-TERM INSTABILITY RECORD** (the recount cross-leg table): native answered 1401 (r423) / 1399-at-the-512-cap (r424) / 1001 (both r425 attempts), loaded answered the 2200..0 uniform repetition (r423) / 18-at-cap (r424) / 9583-on-repetition (attempt 1) / 1400 CORRECT (re-leg) — across four legs the two passes never agreed and every disagreement has a different class: THE ORACLE ITSELF IS THE UNSTABLE TERM; the table also RECORDED the r423 class delta the r425 rep arm catches (banked coherent vs REPETITION re-derived, rep 0.988, on the prior bank's own bytes). **CELLS D + E GREEN (the r422 unconditional-hook forward gate, the r421 KNOWN LIMIT closed properly):** cell D hook_ok=4 wrap=4 walk=1 walk_enginecore=1 hybrid_ok=3 idx_any=0 (the dense lane's own idx term honestly 0), 20 store lines, ZERO load events, live, the battery 3 PROMPT_OK + 3 PROMPT_FULL LP_NAN 0; cell E hook_ok=4 wrap=4 walk_total=0 (the hook ATTACHES, the walk line HONESTLY ABSENT — the gemma architecture produces no handoff walk), lmc_0 mx_0 skin_1, live, 3 PROMPT_OK; the probe-manifest pair: the banked churn_probe.json sha256 a3f4c317... == the builder EXTRACTED VERBATIM and executed == the pin, 112 corpus members, the four sentinels (juliet-0-429 / quebec-999-9666 / hotel-1000-1565 / mike-1399-3347). **THE BANK-TIME TWO-READER RECOUNT (RECOUNT_OK terms=189 fails=0):** every census term re-derived through BOTH readers (grep -c over PATTERN FILE bytes + the python occurrence reader), the field sums through the extracted awk + an independent regex reader, the embedded readers (rt_lineage, mtp_class, rep_guard, the churn classifier with its rc=1 exit protocol) executed VERBATIM byte-identical each with an independent twin — the LINEAGE PAIR the centerpiece; the recount's own reader defects caught by its own oracle PRE-GREEN (the awk -v form, THE CENSUS-NOTE LAW: a trailing prose note restating a key would clobber the real term, THE TAG-IS-THE-PREFIX law: the reader embeds its tag argv as its own line prefix, the five-segment class line, the cap word-boundary, the dmesg bracket-timestamp form, the r423 answer equality — the apparent length drift was terminal wrapping); the as-run gate-selftest md5 divergence RECORDED never failed (as-run 038af5fc... == pin; tracked ba0bf035... == the post-leg B-pin re-derivation, tools commit `970d96f3` carries it; the selftest GREEN post-pin: R425_GATES_OK A 49 + B 16 + C 28 + D 19 + E 71 + F 13 + G 18). **HYGIENE:** the W14 outage banked honestly — the longest of the P7 lane, 4724 s = 78 min 44 s (stopped 14:08:12Z; the trap restore launched the W14 serve 7 s after the arc kill, memory free 43 MiB both cards, 86 s later the xe driver reset the BLITTER engine on BOTH cards — dmesg banked: b1:00.0 guc_id=17 at 698617.669512 + da:00.0 guc_id=22 at 698618.638523, both engine_class=bcs with coredumps — both workers then waited forever in the MTP draft-model weight load, py-spy banked: weight_loader x2 + load_eagle_model x2 + vocab_parallel_embedding.py:507 x2, the 840 s budget expiring W14_RESTORE_FAIL 15:12:35Z; the manual retry CLEAN 15:22:36Z -> W14_HEALTH_OK 15:26:56Z on identity qwen3.8-flashnext + one real generation + W14_FINAL rc=0; the recipe re-run W14_ALREADY_HEALTHY 15:49:10Z SMOKE_RC=0), **THE r262 HARDENING from the post-mortem (tools commit `970d96f3`)**: three guards each validated by the bank (the ENGINE-SETTLE wait 240 s — memory-free is not quiescence; the BOOT-STALL fast-fail 420 s — the new `r425_w14_bootgap_census.py` over 89 banked healthy boots puts the largest legitimate intra-boot silence at 116 s median 61 s, STALL is 3.6x that, ALL five bands 0 of 89; ONE RETRY), every restore records its kernel window (dmesg_new + W14_KERNEL_EVENTS), the seams' only setter `r425_w14_restore_selftest.sh` (R425_W14RESTORE_SELFTEST_OK arms=57); born redaction the heaviest bank of the lane: EIGHT files three classes (268 -> `<rig-addr>`, 280 -> `<rig-addr2>`, 4 -> `<client-addr>` — attempt 1's orphaned-env dump printed SSH_CONNECTION/SSH_CLIENT) byte-exact perl BEFORE the first commit (`results/REDACTION-2026-12-13-p77-r425.md`), the re-sweep zero matches, loopback 175 retained; NO oom, NO kernel faults; the arc container killed at close-out (events banked), the rig left on the W14 incumbent; p74t remains a WORKING CANDIDATE, UNGATED (law 11, the WIDENED all-models precondition stands). **NEXT: r426 — THE ORACLE-STABILITY ROUND** (the native-oracle control legs + the robust-answer battery: multi-seed, the answer term from a majority over coherent completions, never a single native read) + the adapter chunk-accounting question (11 slabs per tier for a 14,931-token prompt) + the trap-grep additions (ENGINE_SETTLE | BOOT_STALL | KERNEL_EVENTS | ATTEMPT) — then the frozen-snapshot compare, the EXTHR window-accounting capture point + the MIX1 CPU-LRU class, the per-lane LMC matrix (fp8 / mxfp8 / mxfp4 / mxk8v4), the dense qwen3.8 churn-cell load proof, the NEW gemma LMC leg, the multimodal + compile-lane rungs, P7.8 the faces battery (the pre-upgrade baseline), P8.0-P8.6 the v0.33.0 base upgrade, P7.8b the professionalization sweep, P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE), P7.10 the docs-currency final phase (the LAST phase) (r425) (2026-12-13)

## P7.7 r424 — THE CONTENT ROUND-TRIP IDENTITY GATE LIVE ON p74t: **THE STORE PROVEN IDENTITY — EVERY LOADED ROW A ROW THIS WORKER STORED, 25344 OF 25344, ZERO MISSES, NON-VACUOUS — AND THE r423 REPETITION COLLAPSE GONE, THE MTP RECOVERED ON A CLEAN NON-REPETITIVE OUTPUT — TWO HONEST FAILS: THE LINEAGE READER'S ZERO-COUNT-BOUND CLASS (A READER DEFECT — EVERY SUBSTANTIVE TERM GREEN, THE CORRECTED LAW APPLIED IN THE BANKED RECOUNT READS THE SAME BYTES lineage=IDENTITY) AND THE CONTRACT CAP (BOTH PASSES AT THE 512 CAP, THE ANSWER TERM A CAPPED-TAIL ARTIFACT, THE ANSWER-IDENTITY ITSELF HELD IN BOTH RECORDS) — AN HONEST RED, GATE_FAIL=2** (R424_LMC_VERDICT RED 2026-12-13T07:35:04Z; bank `results/2026-12-13-p77-r424-lmc-cellc/`, 160 SUMS members + the bank-time two-reader recount RECOUNT_OK terms=87 fails=0; tools commit `fdba0ef0`) — the leg the r423 NEXT defined, FIRST-ATTEMPT END-TO-END, the second consecutive (the ship GREEN on its first call, the first `LAUNCH_RC=0`, both offline proofs green on the leg's first preflight run — `R420_PROBEPROOF_OK checks=42 fails=0` + `R424_RTPROOF_OK checks=33 fails=0`, one boot, the verdict), the qwen4 lane `qwen4-35b-a3b-fp8` at the cell-A posture ARC_SPEC=3 kv=fp8_e4m3 idx=fp8 on `vllm-arc:v0.30.0-b70-p74t` (the r422 build @ fad813da; the installed kit re-proven in-image at preflight — the fixed adapter 49f4d10b + the r421 wheel hook 83b4baa1 + the platform 6dc9ad4b + the r418 detector 56383217 + the r418 transfer shadow 6c4dd9f4 + the HMA connector 8348b5bb, R424_MANIFEST_OK), the r424 round-trip registry overlay at the INSTANCE seat over the r43 shadow (R424_OVERLAY_OK, fmwrap instance=3; the image bytes untouched, ZERO serve delta, the rig's r386 serve script verified in place @ c02fa7a2, never re-shipped) — **the champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx; this leg changed no env and no engine bytes)**. **THE ONE UNPROVEN LINK, CLOSED AT THE STORE**: the r420/r423 seam gates proved each SEAM's bytes against its own sides — never the object identity ACROSS the external store; the r424 registry closes exactly that, at the attention tier — `R424_C_RTCOUNT_OK` (the registry saw EVERY transfer: store=714_of_714_fm2, load=22_of_22_fm3, lines=736, zero skip/rtfail/empty/uncounted — the identity verdict NON-VACUOUS by construction) + **`R424_C_RTMISS_OK` — THE CONTENT ROUND TRIP IS IDENTITY**: hit=25344 of rows=25344 over 22 load events, ZERO misses, ZERO offset misses, ZERO all-zero hits of zero all-zero rows stored — 25344 NON-ZERO row identities, THE EXTERNAL STORE HANDED BACK WHAT IT WAS GIVEN, per process. **FAIL 1 — `R424_C_RTLINE`, lineage=UNREADABLE — THE ZERO-COUNT-BOUND READER DEFECT** (a READER defect, never an engine defect): the per-request lineage is THE ARMED WINDOW, and its lo bound is taken BEFORE pass 1 — a LEGITIMATE zero (`rt_drain_lo stores=0 polls=4 drain=idle`) — but the bound file is built with `sort | uniq -c`, and **uniq -c prints NOTHING for a count of zero**: the empty `rt_line_lo.txt` left `win[0]=None`, firing `unread+=1` per load (x22) and the `wnobound` class per worker (x2). NOT ONE substantive term failed — p1=25344 nonp1=0 (every hit carried by an ARMED pass-1 store), smin=7 smax=17, early=0 late=0, seq_bad=0, sig=1 — the identity evidence complete in the as-run line. **THE CORRECTED LAW** (the r420 corrected-census precedent: recorded, fixed forward in the NEXT tracked generator, NO re-leg): an absent bound ROW is the count 0 it represents, `wnobound` reserved for an unreadable bound file, the armed-set equality the cross-check (a lost NON-empty bound file mis-sets a bound and the armed indices fail `range(lo, hi)`); the banked recount's reader B applies exactly this one law over the same bytes: **lineage=IDENTITY, window=1074:0-20,962:0-20, wbad=0, unread=0** — every content term identical across both readers. **FAIL 2 — `R424_A_CHURNSCORE`, contract=BROKEN — THE CAP, NOT THE CONTENT**: BOTH passes ran to the 512 cap (`churn_completion_tokens: native=512 lmc=512`), and the classifier's `answer=` term is the LAST digit-run of each record — p1's tail ends at "0 to 1399" (answer=1399), p2's tail ends mid-JSON at item 18 (answer=18) — while BOTH records STATE the known answer (`churn_known_answer_1400: native=1 lmc=1`, the r409b greedy-divergence level: the load-faithful proof is answer-IDENTITY, never the literal). **THE CLASS CHANGED FROM r423's CORRUPTION**: the r423 p2 was `"2" + "0" x 511` — a uniform repetition collapse; this leg's p2 is a correct, coherent, NON-repetitive answer (rep 0.031/0.364, the guard CLEAN) that ran long into a redundant JSON re-listing — the residual delta a generation-behavior artifact, not evidence of load corruption on this leg's evidence; the contract gate honestly stays RED (a capped completion is not a clean identity proof), the cap-term fired honestly, and the answer-term is recorded as a classifier blind spot over capped tails (the stated-answer term lands in the next generator). **THE MTP RECOVERED, ON A CLEAN OUTPUT** — `R424_C_MTPACC_OK class=RECOVERED` BEHIND `rep_guard class=CLEAN` (p1_dom=0.0145 p1_zr=0.5054, p2_dom=0.0306 p2_zr=0.3642 — both records non-repetitive under the calibrated bands): p1 native 317-of-597 rate 0.5310 (the banked ~0.5x shape), p2 loaded 338-of-525 rate 0.6438, ratio 1.2125 — NOT inflated; the r423 class (rate 0.9822 read on a uniform-repetition output — a draft trivially predicts a repeated token) did not reproduce, and the coherent-output guard's FIRST LIVE APPLICATION makes the r423 RECOVERED verdict honest retroactively; the r420 0-of-1536 collapse did not reproduce (ONE leg). **EVERY OTHER GATE CLASS GREEN**: the r421 fix carried live again (hook_ok=4 wrap=4; the walk source=handoff fa_gidx=5 idx_layers=11 — the REAL full-attention table — exactly once in the EngineCore, the hybrid + idx siblings x3/x3; all six pre-fix absences quiet); the seam under the corrected census again (fm2 714/714 clean ALL non-vacuous, concurrent_writer=0, ZERO null-blocks; fm3 22/22 clean AND non-vacuous; FMREG x2 at the TRUE strides (6893568, 512, 256, 1), ratio 11.6875; UNREGISTERED quiet; the seat at the INSTANCE attribute x3, probe_fail=0); the churn cell green end-to-end (pool 316,888 + cumulative 402,566 tokens byte-equal the r420/r423 banks again — same corpus, same seeds, deterministic; 30 store events, ZERO native-phase loads, the retrieval fired x2 with the workers surviving — the r394e death site passed a third time — every load idx==attn); the presence gates (kvfmt x2 + strided=True x2, form=dim1rec x2, xfer x2, seeddrop/seedguard quiet, EXTHR 2.9% non-zero). **THE RECORD CORRECTIONS (the leg's own honest ledger)**: the hypotheses-ledger RTV arm routed to FOREIGN-LINEAGE whose text asserts "nonp1 > 0" — wrong for the UNREADABLE class (nonp1=0; the true cause the wnobound zero-count reader class; a ROUTING defect, the rt_lineage line the record of authority — the next generator routes UNREADABLE to its own arm); the classifier answer term (above); the churn probe's cap headroom (the probe class now overruns 512 on BOTH paths — the harness raises the cap so the contract's legs measure content, not the truncation point). **THE r423 LANDING STAGE LOG (carried here — a commit cannot carry the record of its own merge)**: the r423 branch landed through `tools/ar/r422_land_gated.py` — the stages push-branch -> pr -> merge -> verify -> sync-main -> delete-branch each through the standing gate trio (R422_LAND_GATES_OK 3/3), PR **#411** MERGED 2026-12-13T03:16:39Z -> the squash commit `69549343` (ONE non-empty line, ZERO trailers, empty body — the landed gate's refusal class held, the eighth clean subject-only landing), both remotes pushed (origin + github main both at `69549343`, verified), the branch deleted on both remotes and locally. **THE BANK-TIME TWO-READER RECOUNT (RECOUNT_OK terms=87 fails=0)**: every census term re-derived from the bank bytes through BOTH readers (real `grep -c` with the pattern bytes through a PATTERN FILE, extracted from the AS-RUN runner copy whose md5 is pinned against md5s.txt AND the tracked tree; the python occurrence reader with re.M), the rt census through the extracted awk's exact index()/split() semantics plus an independent regex reader, and — new this leg — **the four embedded readers extracted and executed VERBATIM over the banked inputs, each reproducing its banked markers line BYTE-IDENTICALLY** (the rt_lineage reader, the mtp_class discriminator, the rep_guard, the churn classifier — the classifier's own exit protocol pinned: rc=1 IS its contract=BROKEN verdict, never a crash), each paired with an independent arithmetic twin; **THE LINEAGE PAIR** is the centerpiece — reader A byte-identical to the banked UNREADABLE line, reader B the one-law correction reading IDENTITY over the same bytes, the content terms asserted identical across both; the recount's own first drafts caught by its own oracle — six reader defects (the compound census comparison, the tr-echo anchor absorbing the uniq -c payload spaces, the mtp extraction starting at the runner's first embedded python instead of the function head, the PYOUT exit protocol misread as a death, the cum $-anchor against the dt= tail, the MSYS md5 `*path` star form). **HYGIENE**: NO oom lines, NO kernel faults; W14 stopped 07:09:48Z for the leg's own port and restored CLEAN at close-out (the EXIT trap: W14_STALE_BATON_DIRS_REMOVED=0, W14_HEALTH_OK 07:39:31Z on identity qwen3.8-flashnext, one real generation, W14_FINAL rc=0, W14_RESTORE rc=0 07:39:38Z); the foreign containers untouched; the rig never left on an arc image; p74t remains a WORKING CANDIDATE, UNGATED (law 11 — the WIDENED all-models precondition stands); ONE born-dirty file (serveC_final.log, two address classes: the main-LAN rig form x15 -> `<rig-addr>` + the request-source docker-pool form x7 -> `<rig-addr2>`) byte-exact perl redaction BEFORE the first commit under the sweep's full rfc1918 pattern (results/REDACTION-2026-12-13-p77-r424.md), every other member born clean (loopback x41 retained, outside the sweep's materiality pattern); the bankchain re-frozen to the green fixed point (r342 322 SUMS files / 13510 lines verified, 322 manifests pinned / 234 complete, 596 residue files / 24 working dirs); all standing gates green (validate_docs 0 errors / 0 advisories across the fork docs, check_currency clean rel/v0.30.0-b70-cert32, ruff + py_compile under the pinned 0.17.5, the CR-byte scan LF-only across the authored set, leak_sweep tracked + untracked + staged clean AFTER the adds, the per-row history-table census uniform). **NEXT**: r425 — the tracked-generator fix round carrying the leg's four record corrections (the zero-count-bound reader law, the ledger UNREADABLE arm, the stated-answer classifier term, the churn probe's cap headroom) + the dense qwen3.8 and gemma walk-line gates on p74t (the unconditional-hook forward gate, the r421 KNOWN LIMIT closed properly) — then the frozen-snapshot compare, the EXTHR window-accounting capture point + the MIX1 CPU-LRU class (armed: the r423-banked mix1_probe.json), the per-lane LMC matrix (fp8 / mxfp8 / mxfp4 / mxk8v4), the dense qwen3.8 churn-cell load proof, the NEW gemma LMC leg, the multimodal + compile-lane rungs, P7.8 the faces battery (the pre-upgrade baseline), P8.0-P8.6 the v0.33.0 base upgrade, P7.8b the professionalization sweep, P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE), P7.10 the docs-currency final phase (the LAST phase) (r424) (2026-12-13)

## P7.7 r423 — THE LIVE CELL-C RE-LEG ON p74t WITH THE r421 FIX'S GATES: **THE WRONG-SLOT-PLAN DEFECT FIXED LIVE — THE SEAM ALL-CLEAN, ZERO NULL-BLOCK LABELS — AND THE IDENTITY CONTRACT STILL BROKEN IN A NEW CLASS — AN HONEST RED, GATE_FAIL=1** (R423_LMC_VERDICT RED 2026-12-13T02:31:46Z; bank `results/2026-12-13-p77-r423-lmc-cellc/`, 150 SUMS members + the bank-time two-reader recount RECOUNT_OK terms=42 fails=0) — the leg the r422 close-out's own NEXT defined, FIRST-ATTEMPT END-TO-END (the ship GREEN on its first call, the launch the first `LAUNCH_RC=0`, the preflight `R420_PROBEPROOF_OK checks=42 fails=0` on the leg's first run, one boot, the verdict — the first first-attempt leg since r413), the qwen4 lane `qwen4-35b-a3b-fp8` at the cell-A posture ARC_SPEC=3 kv=fp8_e4m3 idx=fp8 on `vllm-arc:v0.30.0-b70-p74t` (the r422 build @ fad813da; the installed kit re-proven in-image at preflight — the fixed adapter 49f4d10b + the r421 wheel hook 83b4baa1 + the platform 6dc9ad4b + the r418 detector 56383217 + the r418 transfer shadow 6c4dd9f4 + the HMA connector 8348b5bb, R423_MANIFEST_OK), the r420 probe overlay on the container-layer bind (ZERO serve delta; the rig's r386 serve script verified in place @ c02fa7a2, never re-shipped) — **the champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx; this leg changed no env and no engine bytes)**. **THE FIX PROVEN AT THE LIVE SEAM**: the boot census `walk_handoff=1 wrap=4 hook_ok=4 hook_failed=0 hybrid_prefix=0` (the scheduler walk printed exactly ONCE in its handoff form the moment the boot went healthy) and the gated census `hook_ok=4 wrap=4 walk=1 walk_total=1 walk_enginecore=1 source_fallback=0 hybrid_ok=3 hybrid_prefix=0 idx11=3 idx22=0 raise=0 hook_failed=0 attach_failed=0` — `R423_C_R421HOOK_OK` + `R423_C_R421WALK_OK` (the scheduler-role walk read the worker-config handoff: `walk source=handoff (fa_gidx=5 fa_gidxs=[5] idx_layers=11)` — the REAL full-attention group, the selector the slot formula reads — exactly once, on the `(EngineCore pid=719)` line) + `R423_C_R421QUIET_OK` (all six pre-fix absences); the LABEL half of the defect GONE under the corrected census law's first live application: `fm_census fm2=714 seam=714 clean=714 concurrent_writer=0 nz=714 nullblk=0 fm3=22 clean3=22 nz3=22 nullblk3=0` — ZERO null-block labels across 714 store + 22 load transfers where the r420 bank carried 368/714 + 20/22, EVERY transfer non-vacuous (nz=1 x714/x22) where the r420 corrected-census read nz=346/2, and the r420 N3B concurrent-writer class did NOT fire — `R423_C_FM2_OK` + `R423_C_FM3_OK` (the live XPU proof of strided advanced indexing, all 22 loads clean AND non-vacuous) + `R423_C_FMREG_OK` (the registry announce x2 at the TRUE strides (6893568, 512, 256, 1), fromptr pitch 589,824, ratio 11.6875) + `R423_C_UNREGISTERED_QUIET`; the churn cell green end-to-end (pool 316,888 + cumulative 402,566 tokens both byte-equal the r420 bank — same corpus, same seeds, deterministic; 30 store events through the repaired walk, ZERO native-phase loads, the retrieval fired x2 with the workers surviving — the r394e death site passed again, every load idx==attn; the seat at the INSTANCE attribute x3). **THE MTP COLLAPSE GONE** — `R423_C_MTPACC_OK class=RECOVERED`: p1 native 276-of-504 rate 0.5476, p2 loaded **386-of-393 rate 0.9822** — the r420 0-of-1536 DEGENERATE collapse did not reproduce, consistent with the wrong-slot-plan cause, ONE leg; THE HONEST CROSS-READ recorded UNPROVEN: a 0.98 loaded rate ABOVE native is exactly what a repetition collapse produces (the draft trivially predicts the repeated token) and this leg's p2 output IS one — the r424 discriminator adds the coherent-output guard. **THE FAIL — the score-level identity contract** (`R423_A_CHURNSCORE: FAIL`, `contract=BROKEN`, the single gate fail): p1 native COHERENT (the full reasoning chain, `answer=1401` — the known answer, completion 443 tokens) vs p2 loaded **`"2" + "0" x 511`** — a degenerate uniform repetition, the 512-cap fired (`p2_ct=512`), classified coherent by the byte-classifier (all-ASCII, the classifier's repetition blind spot recorded) but degenerate by any content standard. **THE RED'S TIGHTENED BOUND**: with the slot plan FIXED, the addressing EXACT, the seam byte-true on three readbacks and the seat at the live route, the corruption sits PAST the entire transfer-and-addressing stack the probe instruments — either the ONE unproven link (the object-identity round trip: retrieved content == stored content per request lineage — the probe proves each seam against its own sides, never stored==retrieved across the external store) or a consumer-side KV-consumption mechanism beyond the slot plan (the r409b set re-opened on real evidence; the all-zeros answer is consistent with attention reading UNIFORM content — a wrong-object load the leading hypothesis). **THE TOOLING**: the tracked self-test `R423_GATES_OK: A 139 + B 12 + C 18 + D 6 + E 55 + F 11` gated the set BEFORE the rig, its real-bank arm running the extracted gate slices over the REAL r420 bank corpus and asserting the corrected census convicts it numerically (nullblk=368/20, nz=346/2) — and its own oracle corrected THREE author want-cells before any rig byte moved (the derived-never-asserted law applied to the author too); the bank-time two-reader recount re-derived every census term from the bank bytes through BOTH readers — real `grep -c` over the pattern bytes through a PATTERN FILE (the recount's own first two drafts caught by its own oracle: a python `re.compile` of a grep BRE is a different language — it drifted the literal-paren patterns and crashed on the unbalanced one; and a subprocess argv element loses the backslashes of short patterns to the MSYS argv mangling — `\[fm2\]` arrived as the char class `[fm2]` counting 2108 lines while every space-bearing pattern survived) and the python occurrence reader with re.M — RECOUNT_OK terms=42 fails=0, both corpora agreeing with the live census, zero post-census drift. **THE r422 LANDING STAGE LOG (carried here — a commit cannot carry the record of its own merge)**: the r422 branch landed through `tools/ar/r422_land_gated.py` — the stages push-branch → pr → merge → verify → sync-main → delete-branch each through the standing gate trio (R422_LAND_GATES_OK 3/3), PR **#409** MERGED 2026-12-13T00:08:23Z → the squash commit `1afca72a`, subject-only, zero trailers, empty body (the landed gate's refusal class held — the seventh clean subject-only landing), both remotes pushed (origin + github), the branch deleted. **HYGIENE**: NO oom lines, NO kernel faults; W14 stopped 02:07:13Z for the leg's own port and restored CLEAN at close-out (the EXIT trap: W14_HEALTH_OK 02:36:13Z on identity qwen3.8-flashnext, one real generation, W14_FINAL rc=0); the foreign containers untouched; the rig never left on an arc image; p74t remains a WORKING CANDIDATE, UNGATED (law 11 — the WIDENED all-models precondition stands); ONE born-dirty file (serveC_final.log, two address classes: the main-LAN rig form x8 -> `<rig-addr>` + the request-source docker-pool form x7 -> `<rig-addr2>`) byte-exact perl redaction BEFORE the first commit under the sweep's full rfc1918 pattern (results/REDACTION-2026-12-13-p77-r423.md), every other member born clean. **NEXT**: r424 — the content round-trip identity gate (stored-object == retrieved-object hash per request lineage — the one unproven link) + the coherent-guard MTP discriminator + the dense qwen3.8 + gemma walk-line gate on p74t (the hook attaches on EVERY model — never assumed) — then the frozen-snapshot compare, the EXTHR window-accounting capture point + the MIX1 CPU-LRU class (the leg banked `cellC_churn/mix1_probe.json` — armed), the per-lane LMC matrix (fp8/mxfp8/mxfp4/mxk8v4), the dense qwen3.8 churn-cell load proof, the NEW gemma LMC leg, the multimodal + compile-lane rungs, P7.8 the faces battery, P8.0-P8.6 the v0.33.0 base upgrade, P7.8b the professionalization sweep, P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE), P7.10 the docs-currency final phase (the LAST phase) (r423) (2026-12-13)


Phase labels P0–P6.38 refer to the plan's execution phases; every phase's
raw evidence is banked under `results/YYYY-MM-DD-<phase>-*/`.

## P7.7 r422 — THE p74t R421-FIX CANDIDATE IMAGE BUILT GREEN ON THE SECOND SHIP: **EVERY TEXT GATE WAS GREEN AND TWO OF THREE TOOLS DID NOT PARSE — CAUGHT BEFORE THE FIRST ssh** — the validation image carrying the r421 wrong-slot-plan fix on the p74s base (the improvement-convergence law: the live cell-C re-leg must run on the kit that fixes the slot-plan defect the r421 leg convicted after the r420 leg's live collapse), bank `results/2026-12-12-p77-r422-p74t-build/` (58 SUMS members: VERDICT + as_run_tools 11 — the six as-run tools byte-identical to the tree + the dead first-cut trio, its generator and the self-test that passed them as exact git blobs — + closeout_tools 1 (the gated landing tool, byte-identical to the tree) + the derivation records 17 + the dev records 8 + the gate outputs 6 + 14 top-level records — the attempt-vs-final diffs, the marker census, the four as-run logs, the probe's extracted assert, the build context, the rig states; **R422_DONE 2026-12-12T22:40:34Z**, `p74t_fork_sha=fad813dae7e9aa82b0123c46dc614f4a6b6a99f3`, `p74t_built_by=r422`; **WORKING CANDIDATE, not a certificate** — law 11, the WIDENED all-models precondition stands). **THE IMAGE**: `vllm-arc:v0.30.0-b70-p74t` = p74s + the **3-FILE** overlay of the **fad813da** content commit (the r421 fix, PR #408): the adapter `vllm_v1_adapter.py` (md5 `1c4ae5e9` -> `49f4d10b`, 5431 -> 5514 lines), the NEW wheel hook `sched_kv_config_handoff.py` (md5 `83b4baa1`, 98 lines) and the platform `platform.py` (md5 `c92d5dc2` -> `6dc9ad4b`, +1 `_WHEEL_HOOKS` entry — 11 entries, the r421 entry LAST); the detector (`56383217`) and the shadow (`6c4dd9f4`) BYTE-IDENTICAL to the p74s bytes — proven by the derivation, never assumed — so the INHERITED set is **8 files**; manifest parent p74s 0646e706 + grandparent p74r 166e69b8 + great-grandparent p74q 5b724a4f + great-great-grandparent p74p c95a9744 (the build tool's manifest LINES); image id `sha256:654c3551...`, created 2026-12-12T22:39:27Z, 185 layers (p74s 182). **THE TWO-SHIP RECORD — every text gate green, two of three tools dead at the bash parse** (times UTC): ship attempt 1 (the `d32e3b39` trio, 22:04:23Z -> 22:05:03Z) printed `R422_DELTA_OK` + `R422_PIN_KIT_OK` and died at `line 730: syntax error near unexpected token 'poll'` BEFORE its first ssh — the rig verified untouched after it (no stage dir, no runner, no log, p74s still the newest image); the conviction by `bash -n` over the trio: ship rc=2 at line 730, build rc=2 at line 85, probe rc=0 — three defect classes in five lines: **four dropped slice heads** (`slice_once` returns its middle WITHOUT the start marker and four carry sites forgot the re-emission — a per-site discipline, not a structure; the fifth site carried the law's own comment and obeyed it), two of them **FATAL by remainder** (a dropped COMMENT header leaves its ` (...` continuation unquoted — bash swallows everything to the first unquoted `)` as ONE command and executes none of it), the build's MASKED third defect (a bare-word line that would have died under `set -e` at line 60 had the parse death at 85 not hidden it), and **the one-backslash-short tail** (a lone backslash before the closing quote — an escaped quote; parity flips through the rest of the file); **no parse gate existed** — the name census is blind to quote parity; the fix (`5ab272a8`, +328/-52: probe `30b20239`, assert `a354e09c` and slice `74cf3e5b` UNCHANGED; ship `f03830c6` -> `d9812fee`, build `1ccae4f9` -> `14f99350`; EXACTLY five changed lines between the dead trio and the trio that built the image, nothing else moved); an OPERATOR invocation error between the ships (22:34:31Z: the fixed ship invoked with the bare host as `ARC_RIG` where its own line 70 documents the user-at-host login form — ssh tried the local username and the rig refused it, rc=255 at the tool's first ssh, nothing changed on the rig; NOT a tool defect, its log banked redacted); ship attempt 2 (22:35:40Z -> 22:36:26Z) GREEN -> the pre-build probe GREEN -> the build GREEN. **THE STRUCTURAL CLOSURE — from a per-site discipline to a construction** (the generator's `main()` steps 5f / 5g, each refusing BEFORE the first tool is written): `slice_with_head` — a carry re-emits its own first line BY CONSTRUCTION; `_head_gate` — THE READER LAW (a raw `slice_once` only at the frozen `SLICE_READERS`), THE CENSUS OF THE CENSUS (the `SLICE_HEADS` call-site markers are EXACTLY the file's own `slice_with_head` start markers, read off its own AST) and THE COUNT (every head stands in its tool exactly once); `_parse_gate` — `bash -n` over stdin for the exact bytes about to be written, through an ABSOLUTE bash path (the bare-bash law: on Windows CreateProcess reaches the System32 WSL shim before the PATH). **THE GATE SELF-TEST** (`tools/ar/r422_gate_selftest.py`, **`R422_GATES_OK`: A 6 + B 7 + C 13 + F 7 + G 3 + H 12 + the 56-snippet real-bash oracle; D 66 runners silent / 3 arithmetic, 69 parse-swept clean; E wired over the 9 gates**): the NEW H section refuses every convicted form by a mutation that must APPLY — the short tail, each dropped header by BOTH gates, a doubled head, a head-table row without its carry, a carry reverted to a raw slice — and H7-H11 run on the REAL bytes: the attempt-1 trio at its md5s, the real ship refusing at 730 and the real build at 85, with the two INDEPENDENCE arms (the tail repaired ALONE still dies at end of file; the header repaired ALONE still dies at 730); THE LOADER DEFECT the re-run itself caught — the mutated-generator arm loaded its copy through a path loader whose bytecode cache is keyed by (mtime to the second, size), so the G2 module got G1's BYTECODE and the arm passed VACUOUS; fixed by `compile()` + `exec()` over the mutated text. **THE LAW-9 SLIP, RECORDED (law 9)**: the first form of the fix commit (`0b18b711`) tracked three bank files ahead of any manifest and its feature-branch push was CHAINED after `check_currency` in one command — the gate printed STALE and the push went out ungated (the private origin feature branch only; nothing reached main or github); corrected before anything else moved (the bytes returned to untracked, the bank held outside the tree under an md5 manifest for the tool commit, `check_currency` exit 0 proven ON ITS OWN, the lease push replacing the stale-form commit on that branch — NO ref on either side reaches `0b18b711` any more; reflogs only); two structural causes — the bank bytes entered the index before their manifest, and `check_currency`'s evidence-count claims count directories ON DISK, so a bank dir merely EXISTING makes the README / TESTING claims STALE; **THE LAW-9 GUARD, DELIVERED — `tools/ar/r422_land_gated.py`, THE GATED LANDING** (the plan's r422 commitment): the landing recipe as a tracked tool — every stage (`push-branch`, `pr`, `merge`, `verify`, `sync-main`, `delete-branch`) runs the standing gate trio THROUGH THE TOOL and refuses on any non-zero rc OR a success marker absent from the gate's own output BEFORE a remote is contacted, the trio re-run between the two remotes (never remembered); NO SHELL anywhere — git and gh reached through argv lists, the two shell gates through an ABSOLUTE bash path (the bare-bash law) — so no quoting layer sits between the message file and the merge; the squash form with the explicit `--body ""` and `--match-head-commit`, behind the three-way subject sha256 proof (the message file == the branch commit's subject == what a native program receives as argv) and in front of THE LANDED GATE (ONE non-empty line, ZERO trailers, the subject sha256, the tree, the attribution markers, the commit identity continuity with the parent landing); a tree with uncommitted bytes is REFUSED, never auto-stashed; `--selftest` = `R422_LAND_SELFTEST_OK` 41 arms in throwaway sandboxes (two bare remotes + a fake gh: the happy path including the 504 class, and every refusal arm — a failing gate stops the stage before any remote is contacted, a lane moved past the PR head, the seventh trap, a changed committer identity, the message law; the record identity-free and LF-only by construction, banked at `gates/gates_land_selftest.txt` with the tool byte-identical at `closeout_tools/`); the REAL wiring proven on this mid-flight tree before any remote (`R422_LAND_GATES_REFUSED GATE_FAIL check_currency rc=1` — exactly the state in which this leg's hand-built push went out); its first real use is this lane's own landing (a commit cannot carry the record of its own merge — the r423 write-up carries the stage log). **A RECORD CORRECTION — the r421 landing (the plan's second r422 commitment, carried here)**: `fad813da` (PR #408) is NOT the subject-only form — 5 non-empty lines: the subject (byte-identical), GitHub's server-default squash body (the two-commit list and a rule) and the auto-appended `Co-authored-by` trailer for the unlinked author email (ZERO harness markers; the tree exact); the cause: the merge command rebuilt from a compacted summary that had dropped the explicit `--body ""` (the six `--body ""` landings `02c2bddf` / `ab33ff3d` / `5a5026b3` / `0646e706` / `fdc42cab` / `52e7f74a` are subject-only; never an identity effect); dispositioned accept-and-record (main is PR-protected; the auto-appended-trailer class already sits on main: `166e69b8` r412 PR #398 and `c95a9744` r394e+r407 PR #390, 2 non-empty lines each); the tool's landed gate refuses this class mechanically (the selftest's seventh-trap arm) **THE NEEDLE SET — DERIVED NOT ASSERTED (the r397 law)**: `tools/ar/r422_derive_needles.py` re-derived the r419 312-pin set against FOUR generations (p74q 5b724a4f, p74r 166e69b8, p74s 0646e706, NEW fad813da): **410 pins = 383 positive + 27 stale GONE** — adapter 237 (201 carried byte-exact + 0 count-moved + 19 NEW r421 + 17 coverage-remainder), hook 37 (26 curated + 11 surface-remainder — every one of the hook's 38 code lines under a form), platform 24 (the 11-entry `_WHEEL_HOOKS` AST census incl. the r421 entry + 13 installer-route forms), detector 47, shadow 38; GONE = adapter 17 (the 16 r419-era + the retired p74s FLATTENED-config walk loop — the r420 wrong-slot-plan defect itself) + detector 9 + shadow 1; **THE TWO-READER LAW** (new: the ship's `grep -cF` counts MATCHING LINES, the in-image assert's `str.count` counts OCCURRENCES — every pin carries both numbers, 0 divergences in this set); the diff-accounting identity against `git numstat` (+87/-4; all 36 added code lines pinned, the 45 comment lines reported unpinned — the md5 byte law owns prose); 8 cross-file wiring laws (the adapter, the hook and the platform); the stale-image refusal mechanical and two-sided (p74q 120 missing + 7 wrong-count + 5 stale; p74r 102 + 7 + 4; p74s 67 + 7 + 1; p74t 0 / 0 / 0). **THE RIG PHASE — the 32-marker assert fired exactly once each, THREE times** (the PRE-BUILD PROBE on the p74s base + the read-only overlay in a `--network none` transient; INSIDE the docker build's RUN step, 62.1 s; and AGAIN on the built image's own installed bytes): BYTES / INHERITED 8 / KIT_FORM 410 / AST / the ten ordering chains (nine carried + **the NEW `P74T_R421_ORDER_OK`**, the hook's own chain) / PYCOMPILE / ITEMSIZE / REGISTRATION / ADAPTER / IMPORT / DETECTOR / PUBLISH / SHADOW / HANDSHAKE / IDXDTYPE / **the seven handoff slice gates** (`P74T_HANDOFF_REG_OK` .. `_DENSE_OK` — the r421 handoff proof's own 47-check region embedded VERBATIM, slice md5 `74cf3e5b`; `R422_HANDOFFPROOF_OK markers=7 checks=47 fails=0`) / IMAGE_ASSERTS last — the census derived from the banked logs, `CENSUS_OK` x3; the front gates as-run: `R422_STAGE_OK` -> `R422_BASE_ERA_OK` (the base holds the CONVICTED bytes: the adapter WITH the retired walk loop, the platform with NO r421 entry, the hook file ABSENT) -> `R422_PROBE_GATE_OK` (the marker bound to BOTH md5s) -> the staged-context 410-check preflight (die-only — its pass evidence the build's continuation + `P74T_KIT_FORM_OK` in-image) -> `R422_P74T_BUILT 2026-12-12T22:39:28Z` -> `R422_INSTALLED_KIT_OK` -> `R422_INSTALLED_ASSERT_OK` -> `R422_IMAGE_OK` -> `R422_DONE 2026-12-12T22:40:34Z`. **Hygiene**: NO container stopped or started (CPU-only `--network none` transients, `p74t containers still present: 0`), NO engine boot, NO GPU; W14 health-200 on identity + a real generation BEFORE (22:34:12Z) and AFTER (22:43:38Z), the foreign containers untouched in both censuses — honest scope: NO between-step census was taken (queued as a recipe improvement); one redaction owed (`results/REDACTION-2026-12-12-p77-r422.md`: one user-at-host literal in the wrong-form-invocation log), every other member scanned by byte; the local dry-run + the deriver / generator re-run oracle 12 / 12 + 4 / 4 outputs byte-identical (`gates/gates_oracle.txt`); the rig never served an arc image — no restore owed; it holds p74t UNGATED (law 11 allows a candidate, the certificate is the cut). The champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx — no env change; this leg booted no engine). Honest scope: this leg proved the KIT'S BYTES on the image, never the engine-side effect — the live walk line is the r423 leg's; two prose imprecisions ride the image's manifest FILE ("the NEW hook 99 lines" — `wc -l` is 98; "the 410 pins ... + the 27 stale forms" — 410 = 383 + 27), recorded and NOT patched to keep the tracked tools the tools that cut the image (the generator-law backlog). NEXT: the LIVE cell-C re-leg on THIS image (r423) — the PRESENCE gates (`arc r421: generate_scheduler_kv_cache_config wrapped` + `LMCache scheduler walk source=handoff (fa_gidx=5 fa_gidxs=[5] idx_layers=11)` in the EngineCore process only) + the ABSENCE gates (the r421 fail-loud ValueError, the r418 unregistered-fallback line, any `wheel hook ... FAILED` line) + the FM overlay through the REGISTERED view + no null-block attention label + the score-level identity contract + the MTP acceptance discriminator + the EXTHR pattern -> the frozen-snapshot compare -> the EXTHR window-accounting capture point + the MIX1 CPU-LRU class -> the per-lane LMC matrix (fp8 / mxfp8 / mxfp4 / mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg -> the multimodal + compile-lane rungs -> P7.8 the faces battery (the pre-upgrade baseline) -> P8.0-P8.6 the v0.33.0 base upgrade -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE) -> P7.10 the docs-currency final phase (the LAST phase) (r422) (2026-12-13)

## P7.7 r421 — THE WRONG-SLOT-PLAN DEFECT CONVICTED ON THE REAL SCHEDULER: **THE REPLAY REPRODUCES THE LIVE LEG'S SLOT PLAN BLOCK FOR BLOCK — AND THE HANDOFF FIX MOVES EVERY EVENT TO THE REAL FA-GROUP ROWS** (`R421_SCHEDWALK_OK`, checks=64 fails=0, `DOCKER_RC=0`), bank `results/2026-12-12-p77-r421-sched-slotplan/` (45 SUMS members: VERDICT + fix.diff + the oracle-derivation trio + as_run_tools 7 files, the four tracked tools byte-identical to the tree + controls 4 + launcher records 4 + the 25-file attempt corpus — the proof `7ee93d9d`, the derive tool `00059b0c`, the hook `83b4baa1`, the fixed adapter `49f4d10b`; the tools commit `d3c625c5` on `feat/arc-p77-r421-sched-slotplan`). **THE LEG THE r420 NEXT DEFINED — THE p2-SALAD HUNT TAKEN TO THE SCHEDULER SIDE**: an offline CPU replay on the image `vllm-arc:v0.30.0-b70-p74s` (a transient `docker run --rm --network none`: the image's own vLLM 0.30.0 wheel, lmcache 0.5.6 kit and torch on CPU — NO engine boot, NO GPU, NO model, no network; two faked seats only, the worker output and the lookup client; honest scope: a CPU scheduler replay — the live proof is owed by r422). **THE CONVICTION**: upstream v0.30.0's `generate_scheduler_kv_cache_config` (`vllm/v1/core/kv_cache_utils.py:2347-2370`) deep-copies the worker `KVCacheConfig` and FLATTENS every `UniformTypeKVCacheSpecs` wrapper group to its FIRST per-layer spec — on qwen4 the group-5 wrapper over the 22 per-layer attention specs (the 11 compressed idx `MLAAttentionSpec` members first) becomes a bare idx spec, so the installed lmcint adapter's SCHEDULER-role walk takes the plain-idx arm (`LMCache compressed idx layers: 22`, attn layers=0, `fa_gidx=0 fa_gidxs=[]` — reproduced byte-exact from the banked EngineCore lines, while the WORKER-role walk over the unflattened config reproduces the banked worker lines `fa_gidx=5 fa_gidxs=[5]`): `_fa_group_idx` left at its initializer 0 — a MAMBA (GDN) group-0 tracker table — with `_attn_block_size` None. The slot formula `slot = tracker.allocated_block_ids[attn_group_idx][w] * bs + off` therefore reads the WRONG TABLE: of the leg's 368 attention events per rank, 174 landed on the request's GDN-mamba group-0 rows and 194 on the null block 0 — NOT ONE on a block the request holds in its real full-attention group (CP3h, two-sided against the connector's own tracker copy AND the manager's live table; CP3i `off_table=[]`, CP3j the row-wise tracker identity `bad=[]`); the stores and the loads were not even mutually consistent (pass-1 chunk 6 stored FROM block 29 and pass-2 chunk 6 loaded INTO block 0; chunks 0-5 of every store addressed the same null-block rows, each overwriting the last — a label-level derivation; the content-level reading UNPROVEN until the live leg). **THE ABSOLUTE IDENTITY (CP3k3)**: the REAL wheel `AsyncScheduler` with its own `KVCacheManager` built from the REAL flatten, replayed over the banked r420 request stream, reproduces the live rig bank's ABSOLUTE block labels — 368 events per rank, every family, TP0 equal to TP1, block for block, deterministic across four runs (the a8/a9/a10/a14 `CP3-abs` records byte-identical): the offline replay IS the live leg's slot plan. **THE DERIVED ORACLE (D1-D8, the r397 law — derived, never asserted)**: `tools/ar/r421_derive_oracle.py` derives every pin from the r420 bank's own `fm_capture_lines.txt` (741 lines) — the six canonical signatures, the null census 194 of 368, and the ABSOLUTE oracle `BANKED_ABS` (368 labels, pinned by `ABS_MD5 826a3337…`, provenance gated on BOTH sides: the proof recomputes its embedded constant at every run, the derive tool's `--check` is the offline twin); D6 is why the absolute level matters — the 27 churn requests share ONE signature and carry 27 DISTINCT absolute plans, and the control-B proof (ONE label drifted `29-29` -> `39-39`, the md5 re-pinned to match) passes every signature gate and fails ONLY CP3k3. **THE FIX (CP4) — PROVEN ON THE SAME STREAM**: a NEW wheel hook `vllm_gaudi/xpu/patches/sched_kv_config_handoff.py` wraps `generate_scheduler_kv_cache_config` on `vllm.v1.engine.core`, lets the upstream flatten stand (the scheduler's own consumers rely on the bare-spec form) and attaches the ORIGINAL unflattened worker config to the returned scheduler config as `arc_worker_kv_cache_config` (NOT a backport of upstream `43c1db8c` — that commit REMOVES the flatten; first released v0.35.0); one `_WHEEL_HOOKS` entry in `platform.py`; the adapter's scheduler-role walk reads the handoff and FAILS LOUD AT BOOT on the unhooked flatten (the exact pre-r421 state), one INFO line naming the walk source — `LMCache scheduler walk source=handoff (fa_gidx=5 fa_gidxs=[5] idx_layers=11)`: all 368 events moved onto the request's REAL fa-group blocks (`fixed_events=368 off_fa=[]`, `on_mamba=[]`, the group-5 row identity and the cross-replay identity both `bad=[]`), ZERO null-block events, the mamba-side plans and the lookup-client call sequences byte-identical pre/post fix (`mam 184/184, seq 96/96`), and CP4s the cleanest statement of the defect — across the two replays the manager allocated the SAME blocks; the fix changes only WHICH TABLE the slot formula reads. **EIGHT LAWS CONVICTED ON THE WAY, EACH BY ITS OWN BANKED FAILED RUN**: the wheel cannot be faked where semantics live in code (a1-a3 -> the rewrite onto the REAL scheduler); a fail-loud stub is a census (three `AttributeError` rounds to the complete read surface); THE LOOKUP-MISS CLASS LAW (a fake lookup miss must be `0`, the real client's form — never `None`: 93 step-cap FAILs in a7's 154/102, isolated by the dbg4 two-by-two bisect, dbg5 finishing on the fix); the CachedRequestData law (`all_token_ids` carries NEW requests only); the tracker-vs-manager table law (the connector's append-only tracker copy never sees the mamba manager's later block-drops — `rows=92 drifting=59` RECORDED, never gated; a positional identity reads the WALK view, a membership gate reads both); the text-slice anchor law; the emitted-literal boundary-space law (control A: two labels fused into `0-00-0`); THE NESTED-QUOTE RC VACUITY (an exit status logged inline through two quoting layers is the status of the preceding `cd` — `RUN_RC=0` was vacuous on exactly the 4 banked logs that carry it, three OK runs and the deliberate-FAIL control; the verdict lines were the real gates throughout; every later run captures `DOCKER_RC` in the SHIPPED launcher, proven by control C's `DOCKER_RC=1`). **THE HONEST ATTEMPT RECORD**: 24 logs, every one banked with its md5 (the debug drivers, the a1-a7 attempts, the dbg4 bisect quartet, a8 RED 61/2, the a9-a11 ladder to the gated 64, the two deliberate-FAIL controls, a12/a13 through the launcher, a14 at 17:48Z THE RUN OF RECORD on the committed proof bytes — 79 of its 80 gate and record lines byte-identical to a13's, the one difference CP3k2's own text); FIVE CORRECTIONS OF THE RECORD (the adapter's own "Not exercised by our lanes" comment — wrong, corrected in place; the hook's "scoped backport" wording withdrawn; r420's "new non-corruption class" now LOCATED upstream of the consumer, in the scheduler-side slot plan — the r409b consumer set re-opens or closes on the r422 live leg over a correct plan; `RUN_RC` re-read as vacuous; the debug-driver provenance — two as-run drivers were never saved). **Known limit, gated forward**: the hook attaches on EVERY model (`_WHEEL_HOOKS` is unconditional), so r422 gates the dense qwen3.8 and gemma walk lines rather than assume them. **Hygiene**: NO engine boot, NO GPU, no image built, nothing left behind (every run a `--rm` transient); W14 health-200 on identity qwen3.8-flashnext before, between and after, with real generations; the foreign containers untouched; the 28 rig-sourced captured files born-clean (no redaction owed); the champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx — the leg touched no engine bytes and no env). NEXT: r422 — the image carrying the fix (the r419 pattern: derived needles, in-image assert, strict-mode generator gates) + the live cell-C re-leg with the fix's gates (PRESENCE `arc r421: generate_scheduler_kv_cache_config wrapped` and `LMCache scheduler walk source=handoff (fa_gidx=5 fa_gidxs=[5] idx_layers=11)`; ABSENCE the r421 fail-loud `ValueError` and the r418 unregistered-fallback line; the FM overlay read through the REGISTERED view under the corrected census law; no null-block attention label; the score-level identity contract pass-2 vs pass-1; the MTP acceptance discriminator; the EXTHR pattern) + the dense-lane walk-line gate -> the per-lane LMC matrix (fp8 / mxfp8 / mxfp4 / mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg -> the multimodal + compile-lane rungs -> P7.8 the faces battery (the pre-upgrade baseline) -> P8.0-P8.6 the v0.33.0 base upgrade -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE) -> P7.10 the docs-currency final phase (the LAST phase) (r421) (2026-12-12)

## P7.7 r420 — THE LIVE CELL-C REGISTERED-READBACK RE-LEG ON p74s: **THE SEAM PROVEN BYTE-TRUE LIVE — THE r394i BLIND SPOT CLOSED — AND THE COLLAPSE PERSISTING ON THE CLEAN SEAM** (an honest RED, `R420_LMC_VERDICT RED GATE_FAIL=4 2026-12-12T07:17:41Z`), bank `results/2026-12-12-p77-r420-lmc-cellc/` (144 SUMS members: VERDICT + the full leg corpus + the attempt-1 quartet + as_run_tools 4 files byte-identical to the tracked set — the overlay `e249f56e`, the r416 control `eb7a5415`, the proof `c79136a8`, the runner `78ed6fb4`; the tools commit `6f990c05` on `feat/arc-p77-r420-cellc-releg`). **THE LEG THE r419 NEXT DEFINED, RUN TO ITS LIVE VERDICT ON THE QWEN4 LANE** — `qwen4-35b-a3b-fp8` under the cell-A posture (ARC_SPEC=3, ARC_SPEC_INDEX_SHARE=1, IEXP_W13B=1, ARC_GRAPH=1, ARC_LMC=1), the r420 overlay mounted container-layer over the installed kit path (the image bytes untouched; the p74s manifest re-proven in-image: adapter `1c4ae5e9` + the r418 detector `56383217` + the r418 transfer shadow `6c4dd9f4` + the HMA connector `8348b5bb`; ZERO serve delta — the rig's r386 build verified in place at `c02fa7a2`, never re-shipped). **THE SEAM VERDICT — the r418 fix proven LIVE on three readbacks that cannot agree with a misaddressed transfer**: the STORE seam 714/714 bundles byte-true against the FROZEN pre-transfer snapshot (the race-immune ground truth the r394i leg lacked — its sporadic-EQ mystery, 708/714 with contiguous-run EQ failures, CLOSED as the probe's own raced re-reads, never a store scramble); the LOAD seam 22/22 lines fully clean (`layers=11/11 views=11/11 reg=11/11 slice=11/11 fails=[]` — 20 block-0 loads + 2 block-196 loads, n=1152 each, no from-ptr reconstruction on any line); the registry announce x2 carrying the TRUE strides (6893568, 512, 256, 1) against the from-ptr pitch 589,824 (ratio 11.6875); ZERO unregistered fallbacks, zero readback gaps (H2 CONFIRMED — every live pool pointer registered); the seat at the INSTANCE attribute x3 (TP0+TP1+EngineCore, module=0 pending=0 probe_fail=0, fm_captures=741 = 714 fm2 + 22 fm3 + 3 seat + 2 registry announces); the r43 presence set all green (kvfmt x2, strided x2, form=dim1rec x2, xfer x2); the EXTHR gate NON-VACUOUS (the external hit rate ticked 2.9% through the r394i-corrected pattern — a real non-zero line gated green live). **THE TWO NON-CLEAN LINES = the offline N3b CONCURRENT-WRITER CLASS CAUGHT LIVE**: one per TP rank, the same block 28, `reg=11/11 frozen=11/11` but `layers=3/11 slice=3/11` (8 layers broken on both compares, the fails list truncated at 4 by the emission's own `fails[:4]`, L0/L1 clean before the first entry — a write sweep touching consecutive layers) — the frozen compare matches the gathered bundle on 11/11, so the bundle was byte-faithful at gather time and the probe's own post-hoc re-reads raced the churn engine's concurrent KV writes (a 402,566-token churn against a 316,888-token pool); expected and benign — the frozen snapshot is the verdict that cannot be raced. **THE GATE DECOMPOSITION — GATE_FAIL=4 = TWO FALSE REDS + TWO TRUE REDS**: the FALSE pair is the derived runner's CENSUS nz-CONFLATION (the clean-count greps demand `nz=1` in every clean line, but nz is a POPULATION-level non-vacuity term — a block-0-only transfer is legitimately byte-clean at nz=0, block 0 being the one block both the true and the C-contiguous view address alike): the true counts from the capture bytes are FM2 712/714 fully clean (344 clean nz=1 lines across blocks 2-294 + 368 clean nz=0 block-0 lines; the census counted only 344) and FM3 22/22 (2 nz=1 + 20 nz=0; the census counted only 2) — a RUNNER TOOL DEFECT recorded with its corrected census law for every future FM-gated runner (a line is clean iff its reg/slice/frozen compares and fails= list are clean; the population is green iff ALL lines are clean AND at least one nz=1 line exists), landing in the NEXT tracked generator per the r394i EXTHR precedent (the defective pattern recorded, the correct pattern recorded, NO re-leg — the intent proven by the banked bytes). **THE TRUE REDS**: (1) `R420_C_MTPACC` — the MTP acceptance collapse PERSISTED on the fixed kit (p1 native 110-of-195, rate 0.5641, win 109 — the r394i-calibrated native shape; p2 loaded **0-of-1536**, rate 0.0000, win 101; class=DEGENERATE): with the seam now proven byte-true this is the pre-written decision table's NEW-class branch — **the load path breaks the draft by a NON-CORRUPTION mechanism**, and H3 (the misaddressed-load corruption hypothesis) is REFUTED; (2) `R420_A_CHURNSCORE` — the score-level identity contract BROKEN over the byte-true seam (p1 native coherent, answer=1400, the full manifest count; p2 loaded class=SALAD — nonascii=171, distinct=5, trans=24, answer=3 — with the 512-cap leg fired: lmc=512 vs native=172): **the r409b consumer set re-opens on real evidence**. **THE HYPOTHESES LEDGER CLOSED FROM THE BYTES**: H1 CONFIRMED-CLEAN (the store-side sporadic-EQ class was the blind view's own misread; the emitted `H1_frozen_snapshot=FIRED` wording was driven by the nz-conflated census, and the ledger's own shorthand "an EQ divergence = a real store-side scramble" is incomplete without the frozen cross-read — the offline N3b definition, EQ+SLICE broken with FROZEN clean, is the operative one and both raced lines carry `frozen=11/11`); H2 CONFIRMED; H3 REFUTED — the NEW non-corruption candidates all beyond the FM probe's attn-pool coverage: the idx tier (both load events restore `attn=12672 idx=12672` per rank — the idx restoration rides the same load UNCOVERED), the mamba seed tier, the retrieval's coverage/window accounting (22 chunk-loads x 1152 tokens against the prompt's actual prefix span), the semantic slot mapping, the draft's own interaction with the restored state. **THE HONEST TWO-ATTEMPT RECORD**: attempt 1 (2026-12-12T06:35Z) REFUSED at the runner's own offline-proof preflight — the vehicle gate held exactly as designed (NO engine boot, NO GPU, W14_ALREADY_HEALTHY + W14_RESTORE rc=0, the rig never on an arc image; `checks=42 fails=2`, BOTH proof-CHECK defects, the shipped overlay/shadow bytes never convicted): T6c's reshape-copy control built a CONTIGUOUS tensor (torch.full reshapes to a VIEW, so the overlay's data_ptr guard rightly stayed silent) — rebuilt as a transposed VIEW `(NB, BS, 2, HS).transpose(1, 2)` whose reshape COPIES and trips the guard to FM2_COPY; N4b's blind-load zero ignored the r414 plan fill's own (74, 542) slot — the FIXED T5 path already held 11 true rows of block 74 before the blind load — re-measured against the PRE-LOAD count with the pre_b non-vacuity; the proof md5 793a9efb -> c79136a8, the runner re-derived 853123ab -> 78ed6fb4 through the tracked generator (the r409b law, never a hand edit), the ship tool's 43/43 header corrected to the truthful 42 checks, the gate self-test re-run green (R420_GATES_OK: A 10 + B 14 + C 3 + D 4 + E 36 + F 1), the unpushed tools commit amended marker-free; attempt 2 GREEN preflight 42/42 (`R420_PROBEPROOF_OK`) and the live leg to its verdict — the churn cell green end-to-end (pool 316,888 -> target 396,110 -> cum 402,566, 32 store events, the vacuity control load_events_pre_pass2=0, the retrieval fired x2 with the workers surviving, idx==attn on every load event). **Hygiene**: W14 health-200 on identity qwen3.8-flashnext before, between attempts, and at close-out (W14_FINAL rc=0 + one real generation); the foreign containers untouched; zero oom/kill lines, zero kernel faults; the born-dirty serveC_final.log redacted byte-exact at BOTH classes (8 main-LAN -> `<rig-addr>` + 7 request-source -> `<rig-addr2>`, the class firing in a third byte form this leg — a docker address-pool 10.x form, caught by the STAGED leak_sweep re-run, the born-pass lesson recorded in `results/REDACTION-2026-12-12-p77-r420.md`: scan with the sweep's full rfc1918 pattern, never the pinned literals of the prior leg); the champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx — the leg touched no engine bytes, no env change; the probe rides the container-layer bind). NEXT: the p2-SALAD + DEGENERATE-collapse NON-CORRUPTION hunt on THIS bank's evidence (the r409b consumer candidate set re-opened on real evidence; the idx-tier and mamba-seed-tier fidelity uncovered by the FM probe; the EXTHR window-accounting capture point + the MIX1 CPU-LRU class) -> the per-lane LMC matrix (fp8 / mxfp8 / mxfp4 / mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg -> the multimodal + compile-lane rungs -> P7.8 the faces battery (the pre-upgrade baseline) -> P8.0-P8.6 the v0.33.0 base upgrade -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE) -> P7.10 the docs-currency final phase (the LAST phase) (r420) (2026-12-12)

## P7.7 r419 — THE p74s R418-KIT IMAGE BUILT GREEN ON THE THIRD ATTEMPT: **TWO TOOL DEFECTS CAUGHT BY THE LEG'S OWN GATES — NO IMAGE LAYER CUT BY EITHER** — the validation image carrying the r418 tenth-defect-fix kit, bank `results/2026-12-12-p77-r419-p74s-build/` (37 SUMS members: VERDICT + every attempt's as-run logs and exact git blobs + the derivation records + the local dry-run output + the gate self-test outputs; **R419_DONE 2026-12-12T03:31:57Z**, `p74s_fork_sha=0646e7066dceae57a1454660de5d1b714f6371eb`, `p74s_built_by=r419`; **WORKING CANDIDATE, not a certificate** — law 11, the WIDENED all-models precondition stands). **THE IMAGE**: `vllm-arc:v0.30.0-b70-p74s` = p74r + the **2-FILE** lmcint kit overlay (the p74q form) of the **0646e706** content commit (the r418 tenth-defect fix): the detector `lmc_kvfmt_detector.py` (md5 `ed68d379` -> `56383217`, 155 -> 220 lines) + the r43 transfer shadow `lmc_twohs_transfer.py` (md5 `51c89c63` -> `6c4dd9f4`, 130 -> 191 lines); the adapter (md5 `1c4ae5e9`) BYTE-IDENTICAL to the p74r bytes — proven by the derivation, never assumed — and back in the INHERITED set (7 files); manifest parent p74r 166e69b8 + grandparent p74q 5b724a4f + great-grandparent p74p c95a9744 (the build tool's manifest LINES — the image carries only the inherited upstream labels); image id `sha256:4c00bae9...`, created 2026-12-12T03:31:34Z. **WHY THIS IMAGE (the improvement-convergence law)**: the live cell-C re-leg must run on the kit that fixes the ptrs-form stride loss the r394g/r394i legs convicted and r418 proved byte for byte — a re-leg on p74r would store the wrong bundle against a probe that cannot see it. **THE NEEDLE SET — DERIVED NOT ASSERTED (the r397 law), every figure mechanically computed by `tools/ar/r419_derive_needles.py`** against THREE generations (OLD 166e69b8 the installed p74r kit, PRIOR 5b724a4f, NEW 0646e706): **312 pins = 286 positive + 26 stale** — 201 adapter pins carried at identical counts + 16 adapter GONE forms; the detector 47 = **31 carried + 16 NEW r418** (r413's 31 split exactly: 30 stay carried [12 r410 + 18 r412], ONE — the r412 honest-correction note head — RETIRED by the r418 rewrap into a GONE form, ONE carried-class form newly pinned — the `lmcache_native` import, the registry's shared object); the shadow 38 = **19 carried r43 + 19 NEW r418**; **26 GONE** = 16 adapter + 9 detector (7 carried + **2 NEW p74r-era**) + **1 shadow — the convicted stride-blind from-ptr reconstruction itself** (`paged = _TENSOR_FROM_PTR(ptr, ...)`, the tenth defect); **the derivation OVERRULED THE HAND TWICE** — two forms hand-authored as NEW r418 pins (the detector's `lmcache_native` import, the shadow's install global decl) proven present in the OLD bytes and RECLASSIFIED carried; the stale-image refusal arithmetic mechanical: **the p74r bytes fail 35 positive missing + 3 stale still present; the p74q bytes fail 53 + 4**. **THE TRACKED GENERATOR AND ITS THREE GENERATION-TIME GATES**: `tools/ar/r419_make_tool_pair.py` assembles the ship/build/probe TRIO from mechanically EXTRACTED verbatim blocks plus emitted blocks and refuses to write a tool (`R419_MAKE_FAIL`) when — **5c the extraction gate**: the probe's own awk program is LIFTED from its emitted bytes and RUN on the emitted build tool, its md5 must equal the pin (an authoring-time fence pattern would have extracted NOTHING — the fence line closes with a quote — and only a REAL gawk run caught it); **5d the transient-mirror gate**: a probe transient may ride only the docker-run forms the build tool carries — written after attempt 1, strengthened by the gate self-test's first run to answer per arm in its own words and to enforce the entrypoint law PER TRANSIENT (every `docker run` statement, followed across its backslash continuations); **5e the shell-name gate**: each emitted tool opens with the strict mode, reads no name it never assigns, refuses arithmetic it cannot census, and must flag exactly its own canonical dropped line (a census that flags nothing is refused as VACUOUS) — written after attempt 2; the census needed three corrections, each caught by its own proof (an UNQUOTED heredoc expands its body; a PREFIX assignment binds only the command it precedes; a `${NAME<op>...}` word is an expansion context whose message words are not shell words). **THE HONEST AUTHORING-TIME RECORD (pre-commit; none of it reached the rig)**: the first probe draft claimed "the byte-identical in-image assert" while running a CUT assert (sections 1-5, 14 markers) — corrected to the FULL assert, 24 markers, the file mounted and run whole; a desk-check of the assert's publish proof against the kit's real semantics convicted three things before any rig contact (the registry is created ON DEMAND, never at import or `_install`; a bare `lmcint.<name>` module key is never registered — the wheel hook installs under `vllm_gaudi.xpu.patches.lmcint.<name>`, proven through the installed functions' own `__globals__`; the handshake indexed a tensor with a tuple subscript — `exp2[11, :, (2, 5, 9)]` — which writes ONE scalar per layer, replaced by an explicit index tensor) and one suspected "defect" (the publish call) was WITHDRAWN — a false conviction from a stand-in that returned more than the real API does. **THE THREE-ATTEMPT RECORD — the first-attempt streak ENDS at r419**: r413 recorded the SEVENTH consecutive first-attempt rig build (r399, r401, r403, r406, r408, r411, r413); r419 took three attempts — both failures TOOL defects, both caught by the rig BEFORE any image layer was cut (no `docker build` started in either), both now carrying a generation-time gate so neither can recur, the as-run bytes of every attempt banked (`as_run_tools/attempts/`, each an exact git blob, md5-verified): attempt 1 (commit `fe5b23f2`) ship GREEN -> the probe died `R419_PROBE_FAILED rc=127` after four green gates — its transient named `--entrypoint /opt/venv/bin/bash`, a path the image never has (`exec: "/opt/venv/bin/bash": stat /opt/venv/bin/bash: no such file or directory`); THE PROBE DID ITS JOB — the same token in the build tool would have failed INSIDE `docker build`, after layers; attempt 2 (commit `fdae65d7`) the probe GREEN 24/24 on the base -> the build passed four gates (STAGE, BASE_ERA, PROBE_GATE — the front gate's FIRST real execution, BOTH md5s compared and matched — CONTEXT, the 312 forms proven on the extracted bytes) and died at its banner: `/root/build/r419_build_p74s.sh: line 1858: BUILT: unbound variable`; the root cause a helper convention drift — the r413 `slice_once` returned its middle WITH the start marker, the r419 re-implementation WITHOUT it, and four sites carried from r413 still read the inclusive convention, each silently dropping its first line: two cosmetic, two functional (the build's `BUILT=` stamp — the fatal read — and the ship's `set -euo pipefail`); attempt 3 (commit `f24901cc`) re-ship GREEN under the strict mode (the ship's FIRST strict-mode as-run) -> the re-probe GREEN (its log BYTE-IDENTICAL to attempt 2's, md5 `02d1151e`; its in-image assert log different in timestamps ONLY — 78 lines each, 4 hunks, 76 changed lines, none non-timestamp) with the ok-marker re-written bound to the NEW runner (the stale-marker law proven as-run: the attempt-2 marker bound `53adb371`, a different runner) -> the build GREEN. The local dry-run had passed before any rig contact and did NOT cover this class: it proves the assert's BYTES, never the tools' own shell — the class the two new gates now hold. **A RECORD CORRECTION**: the body of commit `f24901cc` says the ship 'ran three times without errexit, nounset and pipefail'; the session transcript's tool results show exactly THREE ship invocations in the whole leg and only TWO of them before that commit (attempt 1 and attempt 2 — the byte-identical `36985b04` ship tool, each gate carrying its own `exit 1` arm, each verifying its md5s); the third ship was the first UNDER the strict mode. The committed body overcounts by one; the bank and this entry carry the true count. No history was rewritten for it (the law-9 squash lands an empty body). **The assert text NEVER changed across the three attempts**: attempt 1's own extracted assert (banked, `p74probe_r419_attempt1_assert_full.py`) carries the SAME md5 as the final extraction pin (`277c3239`) — only the tools around it did. **THE LOCAL EMBEDDED-ASSERT DRY-RUN (before ANY rig contact; DRYRUN_RC=0, 14 `P74S_*_OK` markers)**: the build tool's in-image assert extracted VERBATIM, run against a materialized `git archive 0646e706` tree, cut before the torch import (the ITEMSIZE probe and the route proofs need the rig image's torch) — BYTES + INHERITED (7 md5s) + KIT_FORM (312 forms) + AST + the nine ordering chains + PYCOMPILE green locally. **THE IN-IMAGE ASSERT — 24 markers, all fired exactly once, TWICE** (inside the docker build's RUN step, 18.9 s, and AGAIN in the post-build re-run on the image's own installed bytes — the as-run census): BYTES (2 files installed byte-identical) / INHERITED (7 files) / KIT_FORM (312 forms) / AST / the nine ordering chains (R398, R400, R402, R405, R407, R410, R412 + the two NEW r418 chains — R418_DET_ORDER, R418_SHADOW_ORDER) / PYCOMPILE the whole kit / ITEMSIZE the r393 law re-proven on this image / REGISTRATION 4 lazy paths / ADAPTER qwen4_moe / IMPORT the ENGINE path / DETECTOR + **the three NEW r418 route proofs** — **PUBLISH** (the registry on `lmcache_native` created ON DEMAND and shared by both kit halves, which run in SEPARATE kit namespaces), **SHADOW** (the from-ptr reconstruction GONE from the installed bytes), **HANDSHAKE** (the real stock register path -> the installed detector publishing -> the installed shadow's ptrs branch: byte-true D2H with ZERO from-ptr reconstructions, the geometry mismatch refusing loudly, the registered H2D == residue + exactly the true-law writes, the unregistered fallback LOUD once) — + IDXDTYPE the r372 resolver + IMAGE_ASSERTS; the kit read DIRECTLY from the image at close-out: detector `56383217` (220 lines), shadow `6c4dd9f4` (191 lines), adapter `1c4ae5e9`. **The rig-side sequence all gates green on the final attempt, the as-run logs banked** (md5-verified; the final build log `e6e6534b`, 243 lines): ship (`tools/ar/r419_ship_p74s.sh` — R419_DELTA_OK exactly 2 `vllm_gaudi` files, the 7 inherited kit files gated byte-unchanged + R419_PIN_KIT_OK the 312+26 set on the pinned bytes + R419_SERVE_FORM_OK the rig's serve vehicle, the r386 build `c02fa7a2`, VERIFIED IN PLACE never re-shipped + the tarball `p74s_delta_r419.tar` md5 `45c6ace3` cut from the COMMITTED bytes via `git archive`, the r300 content-pin law + the ok-marker DELETED — a re-generated assert can never ride an earlier probe's pass) -> probe (`tools/ar/r419_probe_p74s.sh` — R419_BASE_ERA_OK the base is p74r, built by r413 -> R419_PROBE_TARBALL_OK -> R419_PROBE_CTX_OK the 2 overlay files at the committed md5s -> R419_PROBE_ASSERT_OK the embedded assert extracts byte-identical -> the FULL assert inside a CPU-only `--network none` transient on the BASE image, the overlay bound read-only -> R419_PROBE_ASSERT_RUN_OK 24 markers, the exact name set, each once -> the marker written with BOTH md5s -> R419_PROBE_OK) -> build (`tools/ar/r419_build_p74s.sh` — R419_STAGE_OK -> R419_BASE_ERA_OK NEW: the base's installed detector + shadow pinned at the PRE-r418 md5s with the convicted forms PRESENT, the exact starting state the tenth-defect conviction names -> R419_PROBE_GATE_OK the marker == this tarball's md5 + this runner's OWN md5 -> R419_CONTEXT_OK 2 files extracted at the overlay md5s, the base adapter extracted and pinned BEFORE any needle reads it, the full needle preflight on the EXTRACTED bytes -> docker build, 4 steps, with the in-image assert -> R419_P74S_BUILT 2026-12-12T03:31:35Z -> the manifest lineage gate + the 3-file name-keyed set verify -> R419_INSTALLED_KIT_OK -> the POST-BUILD assert re-run -> R419_INSTALLED_ASSERT_OK -> R419_IMAGE_OK -> R419_DONE). **THE GATE SELF-TEST (the branch's fourth commit, `2ed392c2`)**: `tools/ar/r419_gate_selftest.py` puts the three gates under a tracked test — **`R419_GATES_OK`: A 6 + B 7 + C 13 + the 56-snippet real-bash oracle** (32 legal snippets survive with the census silent, 18 flagged die 'unbound variable', 4 arithmetic forms refused while alive, the 2-snippet floor — flow order + positional parameters — held as a tripwire) **+ D** the census over the 65 shipped ship/build/probe runners (62 silent, 3 arithmetic refusals) **+ E** each gate called exactly once in `main()` before the first tool write; its refusal arms read the AS-RUN bytes — the bank's md5-verified attempt copies — so the rc=127 probe, the BUILT-death build and the strict-less ship are each refused in the words of their own rig failure. **What its first run found**: two real weaknesses in the mirror gate — it refused an entrypoint-less probe with a message that blamed the BUILD, and it was SET-level, so a probe with ONE entrypoint-less `docker run` among clean siblings PASSED (that transient would have ridden the image's own entrypoint); both fixed, the fix proven behavior-preserving by the byte-identical regeneration (ship `f25806d4` / build `c2030691` / probe `b68c8541` — the bytes that built the image). **Hygiene**: NO container stopped or started (CPU-only `docker run --rm --network none` transients, each exited; NO engine boot, NO GPU; W14 health-200 on identity `qwen3.8-flashnext` before the leg, between attempts, after it AND at close-out; radiance-test / vxk-arc3-builder / litellm-proxy untouched in the same censuses; the rig never served an arc image — no restore owed; it holds the p74s image UNGATED: law 11 allows a candidate, the certificate is the cut), NO redaction owed (every bank member scanned by byte for both address classes, for identity strings and for CR bytes — zero hits; the three LOCALLY generated text outputs LF-normalized from Windows text-mode stdout — they are not rig-sourced). **The champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx — no env change; this leg booted no engine). Honest scope**: the engine-side proof that the fix holds LIVE — the strided advanced indexing on the XPU device, the score-level identity contract, the verdict on the three r418 hypotheses — is ALL the r420 re-leg on THIS image. NEXT: r420 — the live cell-C re-leg on p74s: the regenerated FM overlay (the new detector pin; the FM readback through the REGISTERED view — the r416 FM3 twin reads RED over a fixed pool because its own readback view is the stride-blind one) + the derived runner (from the banked r394i as-run, the r409b derivation law): the churn cell, the score-level identity contract, the MTP acceptance discriminator, the EXTHR pattern fix, the UNREGISTERED-fallback ABSENCE gate — the live XPU proof of strided advanced indexing and the verdict on the three r418 hypotheses -> the frozen-snapshot compare -> the EXTHR window-accounting capture point + the MIX1 CPU-LRU class -> the per-lane LMC matrix (fp8/mxfp8/mxfp4/mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg -> the multimodal + compile-lane rungs -> P7.8 the faces battery (the pre-upgrade baseline) -> P8 the v0.33.0 base upgrade (P8.0-P8.6) -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE) -> P7.10 the docs-currency final phase (the LAST phase) (r419) (2026-12-12)

## P7.7 r418 — THE TENTH DEFECT CONVICTED IN BYTES — THE PTRS-FORM STRIDE LOSS: **THE FIX WRITTEN AND PROVEN ON THE REAL SEAM (43/43, R418_PTRSPROOF_OK)** — the p2-SALAD hunt's root cause found, convicted byte for byte on the installed kit, and fixed (an offline CPU proof on the p74r image's own environment: a transient `docker run --rm --network none`, NO engine boot, NO GPU): **THE CHAIN** — the stock XPU connector (lmcache v0.5.6 `xpu_connectors.py:130`) keeps only the ADDRESSES of the certified kit views and hands a uint64 POINTER TENSOR to `multi_layer_kv_transfer` (9/8 positional args, never a stride — the live form is ALWAYS ptrs, the r394i bank `form=ptrs` 22/22), so the shadow's ptrs branch rebuilt every layer through `_tensor_from_ptr`, whose e01 form is the C-contiguous stride product (page pitch 589,824) over a BLNHC pool whose page pitch is 6,893,568 — `address'(l, p, t) = (l + p) * 589,824 + t * 512`, the engine's own address ONLY at block 0; **THE CONVICTION (CP0–CP3, the exact r394g geometry, the r414 slot plan verbatim)** — the list-form control byte-true with the r414 md5s reproduced (ground truth `d5081a9d...`, bundle `5eefa90c...`); the ptrs-form store reads 704 rows of which 55 are the engine's own (all block-0 rows): 613 foreign-super-page KV rows, 1 same-super-page foreign row, 35 non-KV rows — the WHOLE bundle equal to the law's prediction byte for byte (md5 `184ed3ab...`); the ptrs-form load restores block 0 alone (55/55) and NOT ONE block >= 1 row (0 of 649), clobbering 549 foreign rows (27 non-KV, 134 in plan-block pages, 388 elsewhere) — the WHOLE 2,074,558,464-byte backing equal to the law's prediction; the pitch ratio 11.6875 folds the whole 301-block pool into super-pages 0–26; **THE BLIND SPOT REPRODUCED (CP4)** — the r416 FM2/FM3 probe body re-reads through the SAME from-ptr view the transfer used: FM2 green over the wrong bundle, and the LIVE-SHAPE twin (one block per chunk, n=1152) restores 0 of the engine's 12,672 rows while FM3 reads 11/11 GREEN — the r394i bank's 22/22 line shape over a load that restored NOTHING; a second consequence found and root-caused on attempt 1: the misaddressed writes COLLIDE ACROSS LAYERS (L + b == L' + b' at equal token offsets; the later layer wins — the multi-block FM3 twin reads 1/11); **THE DENSE LANES ALWAYS IMMUNE (CP5)** — on a per-layer-contiguous pool the e01 pitch IS the true pitch (the dense qwen3.8 + TQ/MX packed lanes), the idx tier and the mamba seed tier never pass the ptr form; **THE FIX (CP6–CP11)** — the detector (the one seat that still sees the certified tensors) publishes the certified page views `(NB, BS, 2, HS)` keyed by data pointer into a per-process registry on `lmcache_native`; the shadow's ptrs branch consumes them shape-guarded (ValueError on a geometry disagreement — fail-loud) with a LOUD C-contiguous fallback for unregistered pointers — proven: the fixed ptrs D2H byte-true and md5-identical to the list form with ZERO from-ptr reconstructions (both register forms, dim1rec and dim2), the fixed H2D restoring EVERY row with the whole backing = residue + exactly the true-law writes (the non-KV rows and other super-pages untouched — no cross-request bleed), the dense class BEHAVIOR-PRESERVING (byte-identical to the installed shadow's bundle), the unregistered fallback loud + byte-true, a non-TWO_HS format passing through unchanged — and the r416 FM3 twin reading RED (0/11) over the FIXED pool (its own readback view is the stride-blind one: the probe must move to the registered view); **THE RECORD CORRECTED** — r414's "tenth-defect hunt closed at the seam" held a false premise (the connector hands the LIST — it never does on the live path); r410's "stride-true for any pitch" holds only of the view the shadow indexes (the kit comment corrected in place); r394i's "FM3 22/22 byte-true — the load-side misplacement class ABSENT" was the blind spot itself, and its "concurrent-writer race" leading class is demoted to one of two candidates; r394h's "content class isolated to the consumer" is superseded by a location upstream of the consumer — the r409b consumer candidates stay OPEN until the fixed-kit live leg; three analysis-level inferences recorded UNPROVEN with their discriminating gates (the FM2 sporadic EQ as foreign ACTIVE rows; pass-1 coherence via the native prefix path; the zero draft acceptance); **the honest attempt record** — attempt 1 RED (two tool-defect FAILs + a `torch.full` typo crash, all root-caused and fixed: the CP4b expectation, an over-strict F3 needle, the missing fill value), attempts 2 and 3 GREEN on intermediate bytes (the r410 comment correction moved the detector md5; the proof re-run; a `stock_register` docstring corrected, behavior untouched, the proof re-run), the final run GREEN on the final bytes — all four outputs banked, runs 2/3/final differing ONLY in timestamps and the F0 md5 line; known properties recorded (process-lifetime entries; pointer identity and the recycled-address residual; the per-layer `.item()` D2H sync as an unmeasured perf candidate — no unevidenced change); objects stored by the OLD code are garbage (the lane's CPU store is container-local and empty at every boot — no migration owed); hygiene — no engine boot, no GPU, the transient removed, W14 health-200 before and after (identity `qwen3.8-flashnext`), the foreign containers untouched, the rig never left on an arc image; the eight captured files born-clean (zero address bytes of either class, LF-pure, md5-verified both sides — no redaction owed); bank `results/2026-12-12-p77-r418-ptrs-stride-loss/` (13 SUMS members: VERDICT + the four run outputs + kit_fix.diff + as_run_tools 3 files byte-identical to the tracked kit and tool); the champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx — no engine boot, no env change; the kit fix is UNSHIPPED until the r419 image); NEXT: r419 — the image carrying the fixed kit + the regenerated FM overlay (the new detector pin, the readback through the REGISTERED view) + the live cell-C re-leg (the churn cell, the score-level identity contract, the MTP acceptance discriminator, the EXTHR pattern fix, the UNREGISTERED-fallback ABSENCE gate) -> the frozen-snapshot compare -> the EXTHR window-accounting capture point + the MIX1 CPU-LRU class -> the per-lane LMC matrix (fp8/mxfp8/mxfp4/mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg -> the multimodal + compile-lane rungs -> P7.8 the faces battery (the pre-upgrade baseline) -> P8 the v0.33.0 base upgrade (P8.0-P8.6) -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE) -> P7.10 the docs-currency final phase (the LAST phase) (r418) (2026-12-12)

## P7.7 r394i — THE CELL-C FM2/FM3 LIVE SEAM PROOF: **THE r394h PROBE-SEAT CONVICTION CLOSED LIVE — THE CAPTURES FIRE AT THE INSTANCE SEAT AND THE LOAD-SIDE SEAM IS PROVEN BYTE-TRUE 22/22** (honest RED, GATE_FAIL=3, all three FAILs root-caused; the seat-fixed re-leg on the SAME p74r image bytes as r394h, zero image change, the r416 SEAT-FIXED overlay mounted container-layer via ARC_PD_LMCDIAG_DET, the image untouched): **THE SEAT GATE GREEN** — `[fmwrap] installed seat=instance shadow=True` x3 (TP0+TP1+EngineCore), module=0 pending=0 probe_fail=0: the wrap installed at the DeviceOps INSTANCE attribute (the e01 re-pin's own bind point, the route the stock connector walks) — the r394h probe wrapped the torch_ops MODULE attribute the live call never reads, zero captures while [r43xfer] x2 proved the transfers ran; **the captures FIRED: fm_captures=739** (fm2=714 + fm3=22 + 3 seat announces) vs the r394h leg's ZERO; **THE LEG'S DELIVERABLE: FM3 22/22 ALL BYTE-TRUE LIVE** — `[fm3] H2D layers=11/11 views=11/11 n=1152 form=ptrs fails=[]` on every line, the load-side misplacement class ABSENT at the seam, the live twin of the r414 offline round-trip proof (17/17), the loads themselves x2 events with idx==attn (12672) on every event, the workers surviving; **THE HONEST FM2 FINDING: 708/714** — six store-side compare lines with sporadic contiguous-run EQ failures (3x `L6 L7 L8 L9`, 2x `L1 L2 L3 L4`, 1x `L6`; views=11/11 clean every line, both ranks, 708 sporadic not deterministic): the leading class = **the concurrent-writer race on the probe's ground-truth read** (the churn engine writes KV into the live pool while the probe re-reads the source rows for the compare — a write sweep touching consecutive attn tensors shows as a contiguous EQ run; the r414 offline proof had NO concurrent writer), with the honest caveat recorded: the frozen-snapshot compare (the next overlay iteration: freeze the source rows BEFORE the copy, compare against the frozen bytes) is required to fully exonerate the stored bytes — and it plugs into the p2-SALAD hunt as the NEW store-side candidate input alongside the r409b consumer set; **THE EXTHR METER CONVICTED**: the gate FAIL ("every line reads 0.0%") is the r394h-carried pattern's SUBSTRING COLLISION — the vLLM logger carries BOTH hit-rate fields on one line (`Prefix cache hit rate: 0.0%, External prefix cache hit rate: 2.9%`), the `grep -v "rate: 0.0%"` kills every line via the NATIVE field — latent at r394h (cell A's window was genuinely all-zero external), exposed here by cell C's real non-zero lines; the FAIL stands as gated (honest record), the intent PROVEN by the banked bytes (7 non-zero `External prefix cache hit rate: 2.9%` lines in serveC_final.log), the correct pattern (`grep -v "External prefix cache hit rate: 0.0%"`) recorded for every future derived runner, NO re-leg — the answer is in the bank; **the score gate = the KNOWN-OPEN p2-SALAD consumer class re-firing** (p1 coherent answer=1001 vs p2 class=SALAD nonascii=192 distinct=5 trans=32 p2_ct=479 vs r394h's 512 — the same class, the expected honest shape, the probe adds capture never behavior); the presence gates ALL GREEN re-homed to the probe cell's own log ([r43kvfmt] x2 + strided=True x2 + form=dim1rec x2 + [r43xfer] x2), seed-drop quiet, seed-guard quiet, zero tracebacks, RAM + kernel health green, the churn arithmetic green (pool 316,888 -> target 396,110 -> cum 402,566, 30 store events, vacuity control 0); **the first-attempt record honest**: attempt 1 booted green and died at the cell-A global preserve (`CHURN_CUM: unbound variable` — the r394i derivation's excision census was right for the [ -f ]-guarded artifact copies, wrong for the bare global preserves under set -u); the fix landed in the DERIVATION TOOL per the r409b law (the PRESERVE needle: the four bare reads become :-guarded), the runner re-derived (md5 `463821d8...`), attempt-1 evidence banked (`attempt1_*`); the W14 EXIT-trap restore clean on BOTH attempts (rc=0, health-200 + one real generation, foreign containers untouched, the rig never left on an arc image); bank `results/2026-12-11-p77-r394i-lmc-cellc/` (140 SUMS members: VERDICT + the full leg corpus + the attempt-1 trio + the cellC churn corpus + the born-redacted serve log [8 main-LAN + 7 container-bridge byte occurrences, binary bytes.replace, zero residue, results/REDACTION-2026-12-11-p77-r394i.md] + as_run_tools 4 files md5-identical to the tracked set); the runner is a DERIVED artifact (the r409b law: the tracked generator r394i_make_runner.py from the banked r394h as-run, the derivation diff banked); the champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx — the leg touched no engine bytes, no env change, the probe rides the container-layer bind); NEXT per the r417-amended standing chain: the p2-SALAD hunt on THESE captures (the r409b consumer candidate set + the NEW store-side candidate + the frozen-snapshot compare + the EXTHR pattern fix) -> the EXTHR window-accounting capture point + the MIX1 CPU-LRU class -> the per-lane LMC matrix (fp8/mxfp8/mxfp4/mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg -> the multimodal + compile-lane rungs -> P7.8 the faces battery (the pre-upgrade baseline) -> P8 the v0.33.0 base upgrade (P8.0-P8.6) -> P7.8b -> P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE) -> P7.10 the docs-currency final phase (the LAST phase) (r394i) (2026-12-11)

## P7.7 r417 — THE FORK-VS-UPSTREAM-VLLM MEASURED COMPARISON: **THE FORK LEADS 1.68x NO-SPEC / 4.14x MTP ON ITS OWN HARDWARE — AND THE RULING IT DROVE: THE P8 v0.33.0 BASE-UPGRADE PHASE SET** (the owner stop-all directive 2026-12-11 — "run comprehensive diagnostic and analyze is for future development best solution move to use https://github.com/vllm-project/vllm base and implement current fork improvements patches to that project" — ANSWERED by measurement plus the ruling; four cells, same rig, same day, dual Arc Pro B70 TP2, the dense target qwen3.8-27b-fp8, `bench_run7n` token-true from usage, mean of 2): U0 upstream v0.35.0 bf16 no-spec 20.44 solo / 78.15 aggregate 4x256 tok/s; UF upstream float16 20.62 / 78.75 (the dtype confound EXCLUDED — the gap is the engine, not bf16-vs-fp16); F0 the fork cert32 spec-off **34.36 / 125.30 (1.68x / 1.60x)**; F3 the fork champion MTP k3 **84.56 / 280.23 (4.14x / 3.59x)** — decode step 29.5 ms vs 48.9 ms; prefill 8K 1,939.7 vs 1,410.3 tok/s (1.37x) and 32K 1,867.0 vs 1,325.3 (1.41x); KV pools from the serve logs: upstream no-draft 6.02 GiB / 372,759 tokens, fork k0 7.73 GiB / 495,794, fork champion 6.8 GiB / 398,363 — and **UPSTREAM'S OWN MTP BOOT REFUSED at k3 AND k1** on the fork's certified configuration ("4.72 GiB KV cache is needed" vs the 3.2 GiB the draft leaves — upstream MTP cannot serve this model+hardware configuration at all); correctness: the raw greedy probe BYTE-IDENTICAL across all four cells; where upstream wins, recorded honestly: boot ≈195 s vs ≈630 s (336 s of it the fork's attention-tune warmup, re-paid every boot) and TTFT under concurrent long prefill with MTP on (8K x 4: upstream 1,595 ms vs F3 2,744 ms — but F0 at 1,570 ms beats both); the pybench chunk-rate law caught and corrected BEFORE any claim was made (pybench rates under speculation are per-STEP; only wall clock and run7n usage tokens are token-true). THE STRATEGIC ANALYSIS (banked `STRATEGIC-ANALYSIS.md`, 557 lines, evidence levels E/S/W/I marked throughout): the fork's structure (a plugin over a stock v0.30.0 core — the six binding mechanisms), upstream's cadence and XPU trajectory (58 narrow-filter XPU commits since v0.30.0, 25 intel.com, broad-filter 17/25/18/24/56/42 per minor — accelerating; vllm-gaudi itself is the SAME out-of-tree plugin architecture, HPU-only, released on two of the last six upstream minors), the measured head-to-head, the port map (classes A–E), four options with pros/cons (A stay / B big-bang / C staged / D the parent-tag advance), the scorecard, the phased plan, the five rulings owed, the honest limits (§11) and the corrections ledger (§12 — five defects found and fixed in the analysis itself, incl. the withdrawn scaled_mm row and the Option D cons correction). THE RULING (owner, 2026-12-11): continue P7 start-to-end on the CURRENT 0.30 base, and insert the **P8 PHASE SET — THE vllm-gaudi v0.33.0 BASE UPGRADE** (the parent-tag mechanism — law 2's own "sync only from upstream release TAGS"; tag v0.33.0 pins upstream vLLM v0.33.0, torch 2.14.0, triton 3.8.0+xpu, vllm_xpu_kernels 0.1.15.4; three minors recovered: five behind → two) BEFORE the next certified image; P7.8b/P7.9/P7.10 then run on the UPGRADED base (P7.8 doubles as the pre-upgrade baseline; P8.6 the all-models battery is the A/B vs it); the replan written at the end of `VLLM-ARC-MASTER-PLAN.md` (P8.0 the delta census → P8.1 the plugin re-anchor → P8.2 the rebuilt wheels → P8.3 image + dense battery at ≥ cert32 bars −5% → P8.4 the qwen4 lane → P8.5 gemma + LMCache lanes → P8.6 the all-models battery); the 15-minute status cron re-wired. BUILT-NOT-RUN INSTRUMENTS (deferred, not discarded): the fork ablation ladder (w8a16off / eager / fa2off / hygoff — the per-lever attribution of the 1.68x, a P8.0/P8.3 input), the second upstream MTP ladder, the image survey instrument; the r416 FM-probe seat-fixed overlay regenerated ruff-clean (the generator B010 fix, overlay md5 eb7a5415) ready for the r394i cell-C re-leg. Hygiene: W14 health-200 (on /v1/models identity) before and after every arc leg with the EXIT-trap CLEAN restore on each, the foreign containers (radiance-test, vxk-arc3-builder, litellm-proxy) untouched, the rig never left on an arc image; the seven banked serve logs born-redacted BOTH address classes (21 main-LAN + 14 docker-bridge byte occurrences, binary bytes.replace, zero residue, per `results/REDACTION-2026-12-11-p77-r417.md`); NO engine bytes changed, no image cut, cert32 remains the certified release. Bank `results/2026-12-11-p77-r417-upstream-comparison/` (64 SUMS members: VERDICT + STRATEGIC-ANALYSIS + the four cell dirs + the compare + the lineage census + as_run_tools 19 files byte-identical to the tracked set). The champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx — the comparison measured the certified posture as-is, no env change). **NEXT** (the amended chain): the r416 overlay ship + the r394i cell-C re-leg (the LIVE store/load byte-fidelity verdict) -> the p2-SALAD hunt (the r409b consumer candidate set) + the EXTHR window-accounting capture point + the MIX1 CPU-LRU class -> the per-lane LMC matrix (fp8/mxfp8/mxfp4/mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg -> the multimodal + compile-lane rungs -> P7.8 the faces battery (the pre-upgrade baseline) -> **P8 the v0.33.0 base upgrade (P8.0–P8.6)** -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE) -> P7.10 the docs-currency final phase (the LAST phase) (r417) (2026-12-11)

## P7.7 r415 — THE LMCACHE UPSTREAM DEEP-RESEARCH VERDICT: **NO RELEASE SUPPORTS THIS FORK'S LANE — STAY ON 0.5.6+arc1** (the owner directive 2026-12-10: "check do any LMCache release support XPU with stock lmcache gpu_connector so issues can be fixed change fork LMCache release. If newer LMCache release support fully Intel XPU and solve issues upgrade this project use that release" — the conditional resolves FALSE on every axis; the full upstream repository cloned locally to `C:\Projects\lmcache-upstream` with full worktrees at v0.5.6 / v0.5.9 / v0.6.0rc1, every claim read from the tagged release bytes; bank `results/2026-12-11-p77-r415-lmc-upstream-research/`) — THE THREE LOAD-BEARING REASONS: (1) THE KERNEL AXIS — the fork's per-token interleave geometry `(NB, BS, 1, 2, HS)` has NO execution path in ANY release: the SYCL XPU kernels (`csrc/sycl/mem_kernels_sycl.cpp`) implement exactly four formats (`NL_TWO_BS_NH_HS`, `NL_X_NB_BS_HS`, `NL_X_NB_TWO_BS_NH_HS`, `NL_X_TWO_NB_BS_NH_HS`) with the TWO_HS per-token family CUDA-only at `csrc/cuda/mem_kernels.cu` — zero SYCL hits at v0.5.6, v0.5.9, AND v0.6.0rc1; the torch fallback (`lmcache/v1/platform/torch_ops/mem_kernels.py`) branches on exactly three classes (MLA / BLOCK-interleave `(NB, 2, BS, HS)` via `has_interleaved_kv_blocks` / the generic half-plane `(2, page_bs, hidden)`) — NO per-token `(NB, BS, 2, HS)` branch anywhere; the stock VLLM detector admits 5-D lists only via `shape[0] == 2` or `shape[1] == 2` — the fork's recovered form matches NEITHER gate → discover returns None → the detection.py:68 ValueError (the exact r394g banked crash class — the lmcint kit detector remains REQUIRED at every release). (2) THE ARCHITECTURE AXIS — the fork rides the IN-PROCESS v1 integration; upstream ISOLATED it at v0.5.7 (commit 032e23da, moved to `lmcache/inprocess/`) and DELETED it at v0.5.8 — v0.5.9/v0.6.0rc1 are MULTIPROCESS-ONLY: the fork's lane is upstream's REMOVED lane. (3) THE VERSION AXIS — upstream wheels pin vLLM v0.32.0 from v0.5.7 (commit e58ea5cb, 2026-11-03), two minors past the fork's hard vllm_gaudi v0.30.0 pin; the only adapter-compatible candidate (v0.5.7) buys nothing on the kernel axis and costs a version-boundary port. WHAT UPSTREAM XPU SUPPORT ACTUALLY IS: the official `-xpu` wheel line (v0.5.5rc1-xpu → v0.6.0rc1-xpu) is the **multiprocess architecture over UPSTREAM vLLM's own XPU platform** (CI `.buildkite/k3_tests/xpu/`, `VLLM_TARGET_DEVICE=xpu`, Qwen/Qwen3-8B on B50/B60 clusters; the build recipe `.github/scripts/build_xpu_wheel.sh` = the same oneAPI/BUILD_WITH_SYCL/auditwheel recipe this fork uses) — Lane 2, not this fork's Lane 3 (vllm_gaudi v0.30.0 + the fork's xpu bridge + the in-process adapter + the per-token interleave); Lane 1 (vLLM-Gaudi HPU) has ZERO LMCache support at every tag. THE LANE MAP (the owner's framing question answered in the bank): LMCache supports upstream-vLLM-on-XPU (MP-only, v0.32-aligned) and CUDA; it supports NEITHER Intel's HPU distribution NOR the in-process lane this fork rides — the fork's e01–e04 patch line + the lmcint kit + the r43 shadow are the bridge across that gap, EQUALLY REQUIRED at every newer release (the fork-position map in the VERDICT tables all six components). THE OPEN ISSUES ARE NOT UPSTREAM-FIXABLE: the r394h decomposition isolates the remaining p2-SALAD content class to THIS FORK'S live post-transfer consumer (the load-side assembly/blend/seed application, the r409b candidate set) — no LMCache release contains code that runs inside the fork's consumer; upgrading solves nothing and re-ports everything (all cost, no issue solved). THE CS-SPEC DISPOSITION: the v0.5.9+ `NL_X_NB_BS_NH_CS` (trailing-axis channel-split, upstream's NHD blocks-first layout) is upstream aligning ITS two stock layouts, not adopting the fork's per-token form — the stock deprecation notice the r412 proof recorded is a spec-class refactor; NO action on the fork's side (the r414 #4160 finding stands). RE-OPEN CONDITIONS RECORDED (all three simultaneously): a future release ships a SYCL/TWO_HS per-token kernel class AND restores an in-process integration lane compatible with a v0.30-class engine AND the wheel alignment returns to ≤0.30 or the fork rebases past the 0.32 boundary — watch the tag stream at each cert cycle (the census commands in the VERDICT run in minutes against a fresh clone). The champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx — the research touched no env, no engine bytes, only the local clone reads). **NEXT** (unchanged by this verdict): the FM-probe seat fix (wrap the DeviceOps instance attribute post-ensure_native/bind_native — the e01 bind site) -> cell C re-run for the LIVE store/load byte-fidelity verdict -> the p2-SALAD hunt on real live captures (the r409b consumer candidate set — confirmed in-scope by this research: OUR engine's consumer) + the EXTHR window-accounting capture point + the MIX1 CPU-LRU class -> the per-lane LMC matrix (fp8/mxfp8/mxfp4/mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg -> P7.8/P7.8b/P7.9 (the WIDENED all-models precondition) -> P7.10 the docs-currency final phase (the LAST phase) (r415) (2026-12-11)

## P7.7 r394h — THE NINTH DEFECT FIXED LIVE; THE LOAD FIRED x2; THE CONTENT CLASS ISOLATED TO THE LIVE POST-TRANSFER CONSUMER (honest RED, GATE_FAIL=6): the qwen4 churn-cell re-leg on the p74r CONVERGED image — the r413 build carrying the r412 fix (the BOTH-positions `_nh1`/`_nh2` detector guard + the metadata-only dim1rec canonicalization) — ran the r394g crash chain's exact window and the register came up CLEAN: ZERO Tracebacks (r394g banked 348 cell A / 182 cell C dying at detection.py:68), the announce `[r43kvfmt] ... NB=301 BS=1152 TWO=2 HS=256 strided=True form=dim1rec` fired x2 (TP0+TP1 — the register-time recovery's re-sorted dim-1 form admitted through `_nh1` and canonicalized back), every presence discriminator green (KVFMT=2 STRIDED=2 FORM=2 XFER=2), CHURNSTORE x32 stores on pass 1, and **THE LOAD FIRED x2 — the first live retrieval on the qwen4 lane — with the WORKERS SURVIVING** (the r394e death class closed live; the r394g two-traceback chain never fired); SEEDDROP=0 (the `_lmc_seed_write` drop branch — the one soft path the r414 map found — QUIET); cell B the LMC-off control FULLY GREEN end-to-end per the 2026-12-10 compare-test law (BYTE-IDENTICAL generations across LMC-on/off x3 prompts; kv_tokens A=316888 vs B=323205, ab_pool_delta -6,317 = the r388 record EXACTLY, the tenth consecutive generation; acceptance cellA pos1=0.7890 / cellB 0.7880 both in band — the base proven corruption-free); cell C booted green with the FM-probe overlay mounted (image bytes untouched, ARC_PD_LMCDIAG_DET container-layer bind), `[fmwrap] installed shadow=True` x3 (TP0/TP1/EngineCore), its loads fired x2 with `External prefix cache hit rate: 2.9%` x7 lines — the external-hit accounting DOES tick under the r43 route (banked serveC_final.log:1356+); W14 EXIT-trap restore GREEN (health-200 on /v1/models identity 10:58:07Z, restore rc=0 10:58:14Z); bank `results/2026-12-11-p77-r394h-lmc-releg/` (427 SUMS members + as_run_tools 4 files md5-identical to the tracked pair, born-redacted ONE class — the main-LAN form 32 hits across 4 serve members -> `<rig-addr>`, full-bank residue 0, `results/REDACTION-2026-12-11-p77-r394h.md`; the champion posture unchanged throughout — the r370-established fp8 main-KV + the r372-established fp8 idx). **THE HONEST SIX**: A_CHURNSCORE (cell A) + the same gate on cell C — `p1 coherent | p2 class=SALAD p2_ct=512 contract=BROKEN` both cells — the ninth defect's CONTENT residue now ISOLATED: the route works, the base is clean (cell B), the seam is byte-true offline (r414 17/17), so the pass-2 multilingual salad is the **live post-transfer consumer class** (the load-side assembly/blend/seed application — the r409b candidate set); A_EXTHR (cell A all-0.0% window, 123 lines — HONEST REFINEMENT: cell C's 2.9% on the same image/kit/route REFUTES the route-wide logger-divergence hypothesis, the A-window all-zero is a 10s-window accounting artifact, a capture point for the next leg; the FAIL stands as gated); A_MIX1LOAD (MIX1 loads NA — the CPU-LRU eviction/refresh class, open, distinct from the salad class); C_FM2/C_FM3 — **ROOT-CAUSED THIS INCREMENT AS A PROBE-SEAT DEFECT, NOT A SEAM VERDICT**: the stock caller invokes `device_ops.multi_layer_kv_transfer` — the DeviceOps INSTANCE attribute bound by our own e01 wheel patch at ensure_native time (`setattr(self, _op, getattr(torch_ops, _op))`, e01-xpu-platform-ops.patch:56) — while the FM probe wraps the torch_ops MODULE attribute the live call never passes through; [r43xfer] x2 + loads_c=2 PROVE the shadow transfers ran; the r414 offline "zero-capture = no transfer" law does NOT transfer to the live path (the offline proof called through the module attr); NOTE the carried convention defect recorded honestly: `churn_cell()`'s gate echoes carry hard-coded `A_*` labels while the function serves both cells (the r394g runner's own convention, carried verbatim by the r409b-style derivation) — per-cell attribution is the call position + corpus dirs (`churn/` vs `cellC_churn/`), the FAIL count exact. **NEXT**: the FM-probe seat fix (wrap the DeviceOps instance attribute post-ensure_native/bind_native) -> cell C re-run for the LIVE store/load byte-fidelity verdict -> the p2-SALAD hunt on real live captures (the r409b consumer candidate set) + the EXTHR window-accounting capture point + the MIX1 CPU-LRU class -> the per-lane LMC matrix (fp8/mxfp8/mxfp4/mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg -> P7.8/P7.8b/P7.9 (the WIDENED all-models precondition) -> P7.10 the docs-currency final phase (the LAST phase) (r394h) (2026-12-11)

## P7.7 r414 — THE ROUND-TRIP TRANSFER PROOF GREEN (17/17 PASS): THE TENTH-DEFECT HUNT CLOSED AT THE SEAM — the REAL kit transfer op proven byte-true end-to-end store -> storage -> load on the exact banked r394g geometry, with a VALUE capture point at every phase boundary (the owner's deep-research directive 2026-12-10/11: research the wheel, the kernels, and every dependency, because corruption can live at every phase of the pipeline — and LOCATE the corrupting phase, never merely detect it; the offline prerequisite BEFORE the r394h re-leg), bank `results/2026-12-11-p77-r414-xferproof/` (3 SUMS members: VERDICT + the as-run proof output + the as-run tool `r414_xferproof.py` md5 `5da303c7`, ruff-clean under the repo face, py_compile OK, LF-pure; as-run output md5 `04a41bba` 42 lines verified BOTH sides in SEPARATE ssh calls) — run as a CPU-torch proof in a transient `docker run --rm --network none` container on the p74r CONVERGED image's own environment (`vllm-arc:v0.30.0-b70-p74r`, fork sha 166e69b8, built by r413; torch 2.13.0+xpu, no GPU, no engine boot, NO container stopped or started; the champion posture unchanged throughout — the r370-established fp8 main-KV + the r372-established fp8 idx; this proof touches no env, no engine bytes, only reads the installed seam). **THE VERDICT — NO TENTH DEFECT AT THE TRANSFER SEAM**: the r43 shadow (`_arc_multi_layer_kv_transfer`, the ONLY TWO_HS-capable transfer route on this stack — the native xpu_ops rejects the format and the torch baseline's else-branch folds page P onto page P//2, the convicted N2/N4 salad class) is byte-true: the write-side ground truth (a 2,074,558,464-byte deterministic pattern backing, md5 `d5081a9d`, the CP0 algebra gate) -> the D2H store-out gather (bundle md5 `5eefa90c`, per-slot/per-layer exact, K = the row's first half / V = the second — the wheel's own flash_attn key-first law) -> the storage clone (md5-identical) -> the H2D scatter into a FRESH backing carrying different residue bytes (true rows exact) -> the ghost regions untouched outside the addressed ranges (no cross-request bleed) -> the full ROUND TRIP — the transfer half of the r394h score-level identity contract, proven on BOTH register forms (the canonical r412 view AND the stock-recovered dim1rec form — the store-time recovery periodicity). **THE LIVE CENSUS (recorded values, the telemetry law)**: the shadow's own namespace `_TWO_HS=11 _H2D=0 _ORIG=multi_layer_kv_transfer` (the stock baseline) `_TENSOR_FROM_PTR=_tensor_from_ptr` with signature `(ptr: int, shape: tuple[int, ...], dtype: torch.dtype, device=None)` — exactly the 4-positional call the ptr branch makes; the `[r43xfer]` announce fired LIVE on the first transfer call: `NB=301 BS=1152 L=11 H=256 nslots=64 dir=D2H` — the caller's `page_buffer_size` TOKEN-UNIT law confirmed ON the seam itself (num_blocks = page_buffer_size // block_size = 301, matching the 295 dense-lane banks whose announce printed NB=493 BS=1600); the `EngineKVFormat` member census (all 15 NL_* forms — including `NL_X_NB_BS_NH_CS`, the v0.5.6 deprecation target class, and this lane's `NL_X_NB_BS_NH_TWO_HS`, upstream's forward packed direction per #4160). **THE 17 CHECKS** (every frame in the banked output): (1) the route — the installed symbol through the standing wheel hook, qualname `_arc_multi_layer_kv_transfer` (the r409b shadow=False class refuses HERE); CP0a/CP0b — the 11 per-layer views alias ONE backing at bases L*589,824 with the engine-derived singleton axis at the torch-2.13 NATURAL stride bs*row (the construction reproduces the banked strides, never the minimal ones) + the per-element pattern algebra gate; (2a)/(2b) — the stock recovery re-run returns the dim1rec form (data_ptr preserved) and the shadow's :113 `paged.reshape((NB, BS, 2, HS))` is a VIEW (data_ptr identity + strides) on BOTH register forms — a silent reshape copy would read/write a THIRD buffer, self-consistent, never the engine's bytes (the r409b conviction shape); CP1-CP5 — the phase chain with a capture point at every boundary (a defect is LOCALIZED to the phase between two capture points: D2H gather math, in-flight mutation, scatter math/axis order, ghost over-write, the round-trip law); (4a)/(4b) — `skip_prefix_n_tokens` masks the head slot entries and ONLY them; slot -1 rows never move (the padding-slot law, proven behaviorally — the negative-slot fold class); (5) — a non-TWO_HS format passes through to the stock baseline unchanged (the dense lanes' immunity; the module-global `_ORIG` read at call time, swapped and restored through the live namespace); (6) — the ptr branch byte-true on a CONTIGUOUS per-layer pool (the dense-lane class) while this lane's interleaved pool rides the list branch (a contiguous ptr-view would fold the block pitch — both branches of the seam dispositioned); (7) — the FM value-capturing wrapper lands OVER the installed shadow (the r394g fmwrap pattern — the r394h FM2/FM3 probe's seat) and its captures agree with CP1, so a zero-capture on the leg means NO TRANSFER RAN, never a broken probe; (8) — the round trip holds through the dim1rec form (the store-time recovery periodicity — the adapter's flush passes the kit views into every store). **THE HONEST FIRST-RUN FAILURE** (RUN_RC=1, the r412 precedent, narrated in the VERDICT): ONE module-resolution defect in the proof tool itself — the kit file is NOT package-importable in the installed tree (the p41b exec_module pattern: `import vllm_gaudi.xpu.patches.lmcint.lmc_twohs_transfer` raises ImportError even as the wheel-hook install line announces `torch_ops <- patches.lmcint.lmc_twohs_transfer OK`); the route check itself PASSED on that run; the fix is the cleaner law — the installed function's `__globals__` IS the live namespace the hook exec'd, so reading `_TWO_HS`/`_H2D` and swapping `_ORIG` through it operates on the LIVE seam directly (a fresh file-loaded copy would carry a dead `_ORIG=None` and prove nothing); one edit, re-ship md5-gated, re-run green. **THE RESEARCH SYNTHESIS (the directive's fourth leg — banked in the tool docstring + the VERDICT, upstream issues #4247/#4984/#4160/#2206 fetched in full)**: the upstream silent-corruption classes in the same hybrid + fp8-KV + MTP family each mapped to this fork's divergence — #4247 (silent shared-prefix salad: the silent failed-retrieve ACK #4600, the ndim==5 layout-gate bug #4253, the hybrid max(per_group_hits) class, the MP save_unfull_chunk gap) vs our fail-loud load chain (every shortfall RAISES) + the kit detector (r410/r412-proven on both register forms) + the joint-lookup clamp to the deepest BANKED boundary; #4984 (MTP step-merging skips the last cacheable align-mode boundary -> a scratch page banked as state) vs our CPU-seed store (a never-materialized boundary NEVER BANKS -> clean recompute — the class unreachable BY CONSTRUCTION); #4160 (the packed TWO_HS layout is upstream's forward direction; the CS deprecation a spec-class refactor, not a format removal — aligned, no action); #2206/#2207 (partial-chunk overlap; the MP path never consumed the mitigation). **The ONE soft path the whole census found lives in the GLUE (phase F, CONSUME)**: `_lmc_seed_write`'s drop branch (`mamba_lmcache_glue.py:190`) warns-and-returns on a `want_idx != prev_state_idx` mismatch — the request already booked B computed would resume from an unwritten carry page; the r394h leg gates that warning line ABSENT in every load-served cell, plus the map's other new discriminators (external hit rate non-zero — the false-pass law; greedy temperature=0; the completion==max_tokens discriminator — the #4247 lesson that the degenerate-repetition corruption form emits no alien characters). **Hygiene** — W14 health-200 before AND after the leg (gated on /v1/models); radiance-test / vxk-arc3-builder / litellm-proxy untouched; the rig never on an arc image this increment; the banked output born-CLEAN (in-container paths only, zero rig addresses, zero credentials, LF-pure) — no redaction owed. **NEXT** per the 2026-12-10 owner directive: the r394h re-leg on THIS image (the champion posture unchanged) — the churn cell (pass 1 store -> CHURN until native-GPU-prefix eviction -> pass 2 local hit 0, external full, THE LOAD FIRES) + the score-level identity contract (pass-2 vs pass-1's OWN content class, the known-answer check as secondary evidence) + the `[r43kvfmt] strided=True form=dim1rec` + `[r43xfer]` presence gates + the FM2/FM3 store/load byte-fidelity probe at the (7)-proven wrap seat + the LMC-off control cell (the 2026-12-10 compare-test law) + the new capture points (the glue drop-branch warning gated ABSENT; the external-hit-rate gate; the completion-cap discriminator) -> the per-lane LMC matrix per the all-MX-and-FP8 directive (fp8/mxfp8/mxfp4/mxk8v4 — the r405+r407 fixes dtype-general so every lane inherits them) -> the dense qwen3.8 churn-cell load proof (the zero-ring expectation) -> the NEW gemma LMC leg (the excluded-layer register census + the gemma skin law) -> the multimodal + compile-lane rungs -> P7.8 the faces battery -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition) -> P7.10 the docs-currency final phase (the LAST phase) (r414) (2026-12-11)

## P7.7 r413 — THE p74r CONVERGED IMAGE BUILD GREEN ON THE FIRST ATTEMPT (the SEVENTH consecutive: r399, r401, r403, r406, r408, r411, r413) — the validation image carrying the r412 ninth-defect-fix kit, bank `results/2026-12-11-p77-r413-p74r-build/` (10 SUMS members: VERDICT + the as-run build log + the derivation records [the derive report + both emitted blocks + the local dry-run output] + the as-run tool set [the derive script + the tracked generator + the ship/build pair]; **R413_DONE 2026-12-11T04:51:11Z**, `p74r_fork_sha=166e69b8f10557c14e3796fff67d6f8352dff0e8`, `p74r_built_by=r413`; **WORKING CANDIDATE, not a certificate** — law 11, the WIDENED all-models precondition stands). **THE IMAGE**: `vllm-arc:v0.30.0-b70-p74r` = p74q + the **1-FILE** lmcint kit overlay (the detector) of the **166e69b8** content commit (PR #398, the r412 ninth-defect fix — the ONLY vllm_gaudi bytes that differ from the p74q content commit 5b724a4f), manifest parent p74q 5b724a4f + grandparent p74p c95a9744 + great-grandparent p74o 6281109a; **the overlay returns to the 1-FILE form** (the p74j-through-p74p convention; p74q was the 2-file exception): the detector 113 -> 155 lines / md5 `ed68d379`, the adapter (md5 `1c4ae5e9`, 5,431 lines) BYTE-IDENTICAL to the p74q bytes — proven by the derivation, never assumed — and now an INHERITED file (the inherited set widens 7 -> **8**; the build extracts the base image's installed adapter via docker run --rm cat and pins it at the r410-kit md5 BEFORE any needle reads it, and the in-image 8-md5 assert re-proves the whole set after the build). **WHY THIS IMAGE (the improvement-convergence law)**: a re-leg on p74q would reproduce the convicted ValueError crash chain the r394g leg banked live (the r410 guard rejecting the stock-recovered form) — the r412 fix (construction-proven 25/25 on the exact r394g geometry) ships HERE, and the r394h re-leg runs on THIS image. **THE NEEDLE SET — DERIVED NOT ASSERTED (the r397 law), every figure mechanically computed by `tools/ar/r413_derive_needles.py`** (report + emitted blocks banked): **232 positive forms at expected counts** [201 adapter carried at IDENTICAL counts (the file byte-identical p74q -> pin, proven — including the r411 fall-through count law `needA 3 "        return t"`) + 31 detector: **12 carried r410 + 19 NEW r412 forms**, each proven new==expected / old==0 vs BOTH prior generations (the vacuous-needle refusal)] + **23 stale forms GONE** [16 carried adapter: 3 p74j-era + 3 p74k-era + 4 p74l-era + 3 p74m-era + 2 p74n-era + 1 p74o-era; 7 detector: 4 p74p-era carried + **3 NEW p74q-era** — the r410 pair-row triple `int(_s[4]) == 1 and int(_s[3]) == _hs and int(_s[1]) == 2 * _hs` (now replaced by the _nh2/_nh1 disjunction), the convicted no-canonicalize header line, the silent-copy-law tail — every stale form PROVEN PRESENT in the era it discriminates]; the stale-image refusal arithmetic mechanical: **a p74q-bytes tarball fails 19 missing + 3 stale-present; the p74p bytes fail worse (detector 31+4, adapter 32+0)**. **THE TRACKED GENERATOR (the r409b precedent, transcription-free)**: `tools/ar/r413_make_tool_pair.py` assembles the pair from mechanically EXTRACTED verbatim blocks (the r411 ship needle region + the r411 in-image assert heredoc) plus the emitted r413 blocks — every extraction asserts its exact boundary, every replacement asserts the needle matches exactly once, the census gate must equal the derivation's counts {needA: 201, needD: 31, GONEA: 16, GONED: 7}, and the tool-pair consistency gate re-parses BOTH generated tools' needle lines and refuses on any byte difference (**255 needle lines byte-identical across the pair**). **THE HONEST FIRST-RUN FAILURES (all caught at generation time, fixed in place, narrated in the bank)**: TWO SyntaxErrors in the generator itself (an unterminated literal at the assert-heredoc boundary + the same class in the RSV serve-pin emission line) + the FORMS_DE splice marker matched 2 times — a GENUINE ambiguity the count==1 refusal caught (`FORMS_DE = [` is a substring of `GONE_FORMS_DE = [`; re-anchored to the preceding newline) — and the ruff --fix pass (21 mechanical % -> .format conversions) proven behavior-preserving by the byte-identical regeneration oracle diff. **THE LOCAL EMBEDDED-ASSERT DRY-RUN (before ANY rig contact; the output banked, DRYRUN_RC=0, 12 P74R_*_OK markers)**: the build tool's in-image assert extracted VERBATIM, only the two path constants re-pointed at a materialized `git archive 166e69b8` tree, cut before the torch import — sections 1-5 green locally (BYTES / INHERITED 8 md5s / KIT_FORM 255 / AST / the SEVEN order chains incl. the NEW R412_ORDER / PYCOMPILE) — the reason the rig build passed on the FIRST attempt. **THE IN-IMAGE ASSERT — NINETEEN markers, all fired exactly once** (the as-run census): the carried set (BYTES 1 file installed byte-identical / INHERITED **8 files** / KIT_FORM 255 forms / AST the connector census + the walk isinstance LINE order / the six carried ORDER chains R398+R400+R402+R405+R407+R410 / PYCOMPILE the whole kit tree / ITEMSIZE the r393 law re-proven on this image / REGISTRATION 4 lazy paths / ADAPTER qwen4_moe / IMPORT the ENGINE path src-override finder first / IDXDTYPE the r372 resolver) + the TWO r413 extensions: **P74R_R412_ORDER_OK** (the detector ordering chains: the header lane-class line before the function; the r410 comment -> the stride read -> the r412 ninth-defect comment -> the _nh2 flag -> the _nh1 flag -> the disjunction gate -> the metadata-only canonicalization -> the bs resolve -> the announce, the strided= tail before the form= tail, the form= LAST) + the EXTENDED **P74R_DETECTOR_OK** DETECTOR ROUTE PROOF (the r410+r412 override installs through the ENGINE-path wheel hook: `VLLM_Detector.discover.__qualname__ == "_arc_discover"`; the `_nh1` flag + the metadata-only permute + the `form=` tail LIVE in the installed override source; BOTH GONE forms asserted — the p74p-era `t.is_contiguous()` gate AND the r410-era dim-1-only pair-row triple, the ninth-defect crash class). **The rig-side sequence all gates green, the as-run log banked**: ship (`tools/ar/r413_ship_p74r.sh` — R413_DELTA_OK exactly 1 vllm_gaudi file, the 8 inherited kit files gated byte-unchanged + R413_PIN_KIT_OK the 232+23 set on the pinned bytes + R413_SERVE_FORM_OK the rig's serve_arc_b70.sh == the r386 build c02fa7a2 VERIFIED IN PLACE never re-shipped + the tarball `p74r_delta_r413.tar` md5 `5f39edff` cut from the COMMITTED bytes via git archive, the r300 content-pin law, md5-verified rig-side in SEPARATE ssh calls, the ssh-ship-race law) → build (`tools/ar/r413_build_p74r.sh`, rig-side runner md5 `77089ae0` — R413_STAGE_OK -> the base refuses green [p74q on 5b724a4f, built by r411] -> R413_CONTEXT_OK 1 file extracted at the overlay md5 + the base adapter extracted + pinned at 1c4ae5e9 BEFORE any needle reads it, the full needle preflight on the EXTRACTED bytes -> docker build -> R413_P74R_BUILT 2026-12-11T04:51:08Z -> manifest verify + installed-kit md5 verify x2 -> R413_IMAGE_OK -> R413_DONE). **Hygiene**: NO container stopped or started (docker build only; W14 health-200 before AND after the leg; radiance-test / vxk-arc3-builder / litellm-proxy untouched, verified in the same pre- and post-flight censuses; the rig never on an arc image — no boot, no GPU this increment), the as-run build log born-CLEAN (zero rig-address hits both forms, zero CR bytes, LF-pure, 153 lines — NO redaction owed) and md5-verified BOTH sides in SEPARATE ssh calls (`29ab5738`), the derivation records born-clean, the as-run tool set banked byte-exact (the 4 tools md5-identical to the working tree; the derive + generator re-runs prove the regeneration byte-stable). **THE LAW-8 CATCH AT BANK TIME (fixed in place before the commit — the r394c/r394d/r394f lesson class repeating)**: the leak_sweep STAGED re-run caught the username literal in the two tracked tools' hard-coded temp-path constants (`r413_derive_needles.py` / `r413_make_tool_pair.py`, the `D =` line) + the banked dry-run output's two driver-path lines (the tarfile DeprecationWarning prefix + the dry-run-script print) — born-fixes: the constants re-derived env-based via `tempfile.gettempdir()` (resolving to the SAME materialization dir; the emitted blocks + the regenerated pair proven BYTE-IDENTICAL, the oracle: ship `4fca5e9b` / build `77089ae0` unchanged), the driver's `extractall` gaining the exact-behavior `filter="tar"` (kills the warning path line) + basename-only prints, the dry-run output REGENERATED (the same 12 `P74R_*_OK` markers, DRYRUN_RC=0, zero identity strings, CR-clean), the `as_run_tools/` copies re-synced to the fixed working tree, the sweep re-run clean rc=0. **The champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx — no env change; the fix touches only the detector guard). Honest scope**: the engine-side live confirmation (the lane's discovery returning the canonical form, the [r43kvfmt] strided=True form=dim1rec announce, the [r43xfer] presence, the store/load byte fidelity at the shadow seam, the score-level identity contract surviving the native greedy-divergence class) is ALL the r394h re-leg on THIS image — and per the 2026-12-10 owner directive the re-leg is PRECEDED by the offline round-trip transfer proof on this image's own environment (the REAL kit transfer ops: store bytes out -> load bytes back -> compare against ground truth on the exact r394g geometry — the class where a tenth defect would hide, killed offline) + the FM2/FM3 seam census naming the exact op the byte-fidelity probe wraps (the r43 shadow post-fix, NOT multi_layer_kv_transfer — the r409b lesson) + the failure-mode -> capture-point map (the standing telemetry law) + external research on upstream lmcache strided-pool handling and the TWO_HS -> CS deprecation direction. NEXT: the r414 offline round-trip transfer proof on the p74r image -> the r394h re-leg (the churn cell [pass 1 store -> CHURN until native-GPU-prefix eviction -> pass 2 local hit 0, external full, THE LOAD FIRES] + the score-level identity contract [pass-2 vs pass-1's OWN content class, the known-answer secondary] + the [r43kvfmt] strided=True form=dim1rec + [r43xfer] presence gates + the FM2/FM3 store/load byte-fidelity probe + the LMC-off control cell per the 2026-12-10 compare-test law) -> the per-lane LMC matrix per the all-MX-and-FP8 directive (fp8/mxfp8/mxfp4/mxk8v4 — the r405+r407 fixes dtype-general so every lane inherits them) -> the dense qwen3.8 churn-cell load proof (the zero-ring expectation) -> the NEW gemma LMC leg (the excluded-layer register census + the gemma skin law) -> the multimodal + compile-lane rungs -> P7.8 the faces battery -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition) -> P7.10 the docs-currency final phase (the LAST phase) (r413) (2026-12-11)

## P7.7 r412 — THE NINTH-DEFECT FIX CONSTRUCTION-PROVEN GREEN (25/25 PASS on the p74q image's own environment; the r394g-located register-time stock-recovery re-sort fixed in the detector guard; the proof banked 2026-12-11) — THE FIX (the ONLY modified tracked bytes the one kit file + the new tracked proof tool): the detector guard accepts BOTH singleton-NH positions — _nh2 keeps the r410 triple EXACTLY (byte-identical acceptance for every class it passed) and _nh1 adds the stock-recovered form (the token stride at dim 2 with the NH singleton at dim 1) — canonicalizing the dim-1 form back with a METADATA-ONLY permute(0, 2, 1, 3, 4) (data_ptr preserved; the r396 silent-copy law forbids reshape on the strided class) so the stock get_num_blocks/get_block_size read 301/1152 through the format spec on the RETURNED canonical structure (utils.py:333/:344 — the counterfactual on the un-canonicalized recovered form reads block_size 1, the exact misaddressing the canonicalization prevents); the downstream transfer pointer-form-blind (the shadow + the FM probe impose the layer shape over RAW POINTERS), the fix CONTAINED TO THE DETECTOR FILE (113 -> 155 lines, md5 ed68d379, the 89-line diff banked end-to-end-read); the announce gains a form=dim2 / form=dim1rec tail (the r394h re-leg's presence-gate strings); THE PROOF (tools/ar/r412_strideproof.py, the r410 precedent upgraded, run in a transient docker run --rm CPU container on the p74q CONVERGED image, torch 2.13.0+xpu, no GPU, no engine boot): (1) the REAL stock recovery replay — attempt_permute_to_contiguous_view imported from the installed lmcache, never reimplemented — reproduces the ninth defect's geometry from the live bytes (the kit's r410 5-D views re-sorted NH dim-2 -> dim-1 to (301, 1, 1152, 2, 256) strides (6893568, 589824, 512, 256, 1), metadata-only, data_ptr preserved, the dim-0-padded accept); (2) THE CRASH REPLAY — the image's OWN installed r410 bytes (md5 bc109e47, gated by the tool) reject the recovered form (the convicted arithmetic 589,824 != 512) and the REAL detect_format on the recovered set raises the live ValueError('unsupported kv_caches structure for EngineType.VLLM') (detection.py:68) — the exact r394g banked crash chain reproduced at construction level; (3) THE FIX'S ACCEPTANCE — the r412 bytes (md5-gated) return EngineKVFormat.NL_X_NB_BS_NH_TWO_HS + the canonical (301, 1152, 1, 2, 256) set, data_ptr preserved, semantic strides pinned (s2 free per the torch-2.13 size-1 quirk law), the announce carrying strided=True + form=dim1rec; (4) the size derivation 301/1152 with the block_size=1 counterfactual printed; (5) full byte equivalence — 176M-element vectorized identity + 64-slot exact rows, the canonical squeeze reshape a view; (6) the store-time periodicity — the recovery idempotent ON the recovered form (the already-descending stride order makes the sort the identity) and the fixed discover accepts the re-recovered form every time; (7) the dense/TQ regressions — the contiguous dim-2 class accepted BYTE-UNCHANGED (form=dim2) and the contiguous dim-1 class canonicalized view-preserved (form=dim1rec, strided=False); (8) the census of the sites the r410 seam survey missed (gpu_connectors.py:137/:145 + detection.py:47/:68 + contiguity.py:43/:110); tally 0 FAIL / 25 PASS of 25, RUN_RC=0; THE HONEST FIRST-RUN FAILURE (the proof's own gates caught it, the module-resolution census): EngineType lives in lmcache/utils.py:685 (detection.py:13 imports it exactly this way), NOT in lmcache_native — the first crash AttributeError 'module lmcache.lmcache_native has no attribute EngineType' — and the kit's _install hooks the module carrying the VLLM_Detector CLASS (detectors/vllm.py:49, vars(mod.VLLM_Detector)), the exact target the live wheel hook patches (the r411 DETECTOR_OK assert), NOT detection.py (the first run's honest FAIL line) — both resolved from the installed bytes, the save/restore of the stock discover added around the old-kit crash replay so the new kit installs over the TRUE original, the phase-6 idempotence tightened to re-run the recovery ON the recovered form, all six edits landed before the re-ship, the re-run green; A STOCK DEPRECATION OBSERVATION recorded honestly (no action this increment): the proof surfaced the lmcache v0.5.6 notice 'NL_X_NB_BS_NH_TWO_HS_Spec.__init__ is deprecated: superseded by NL_X_NB_BS_NH_CS' (utils.py:764) — the format functions (the dense lane has run it since r43), upstream's own forward direction; the champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx — no env change; the fix touches only the detector guard); hygiene — NO container stopped or started (docker run --rm transient CPU containers only, all exited; W14 health-200 pre-flight + radiance-test / vxk-arc3-builder / litellm-proxy untouched), the rig never on an arc image this increment (no boot, no GPU), NO redaction owed (the banked output carries only in-container paths and the torch version, zero rig addresses), the tool pair md5-verified at every ship in SEPARATE ssh calls (the ssh-ship-race law); bank results/2026-12-11-p77-r412-strideproof/ (4 SUMS members: VERDICT + the 89-line kit diff + the proof tool + the as-run output md5 8a05319b verified BOTH sides); NEXT the p74r CONVERGED image build carrying the fix (the needle set derived per the r397 law + the local embedded-assert dry-run) -> the r394h re-leg on it (the churn cell + THE LOAD with the score-level identity contract + the [strided=True form=...] + [r43xfer] presence gates + the FM2/FM3 seam fidelity + the LMC-off control cell) -> the per-lane LMC matrix per the all-MX-and-FP8 directive (fp8/mxfp8/mxfp4/mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg -> the multimodal + compile-lane rungs -> P7.8 the faces battery -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition) -> P7.10 the docs-currency final phase (the LAST phase) (r412) (2026-12-11)

## P7.7 r394g — THE NINTH DEFECT LOCATED LIVE (the honest-RED ninth-defect-location leg: the qwen4 churn-cell re-leg + the FM2/FM3 seam probe on the p74q CONVERGED image, the r411 build; R394G_LMC_VERDICT RED GATE_FAIL=11 2026-12-11T00:33:50Z) — THE ROOT CAUSE: the register-time stock recovery re-sorts the kit's strided views PAST the detector's stride guard. gpu_connectors.py:137-145 initialize_kvcaches_ptr runs attempt_permute_to_contiguous_view on the kv_caches list BEFORE discover() ever sees them; the size-1 head axis of the r410 unflatten+permute view carries the torch-2.13 natural stride bs*row = 589,824 (the quirk the r410 proof documented), which EXCEEDS the token stride 512, so the descending stride sort moves the singleton NH dim-2 -> dim-1: discover receives (301, 1, 1152, 2, 256) strides (6893568, 589824, 512, 256, 1) — the dim-0-padded accept, data_ptr preserved — and the r410 guard's token-stride pin int(_s[1]) == 2*_hs reads 589,824 != 512: the recovered form falls PAST the kit guard to stock discovery, which returns None for the strided dim-1 form -> ValueError: unsupported kv_caches structure for EngineType.VLLM (detection.py:68). The first attn store dies INSIDE the kit's lagged-store wrapper (vllm_v1_adapter.py:4906 — the workers SURVIVED, the mamba + idx engines kept storing, 20 Stored lines per churn pass) and every LATER store hits _initialize_pointers' early return (the device pointer cached BEFORE the failed discovery) and dies on AttributeError: 'VLLMPagedMemXPUConnectorV2' object has no attribute 'engine_kv_format' — the two-traceback pattern, 348 tracebacks cell A / 182 cell C. Net: ZERO attn-tier external stores -> zero loads -> zero [r43kvfmt]/[r43xfer] announces — ALL SIX LMC-path FAILs (CHURNLOAD x2 cells, KVFMT, XFER, MIX1LOAD, FM2, FM3) are ONE root cause; the site was the census member the r410 seam survey missed (the guard was calibrated on the UNRECOVERED view form because the r409b probe captured the register hand-off, not the connector's own transform; the adapter's flush also passes self._attn_kvcaches into every store, so the store-time recovery re-runs on the kit views — the periodicity the r412 proof replays). THE DEFINITIVE UPSTREAM NARROWING (cell C): [fmwrap] installed shadow=True fired x3 (TP0/TP1/EngineCore) with ZERO [fm2]/[fm3] transfers — the probe wrap landed exactly at the seam and no transfer ever ran: the crash is UPSTREAM of the transfer, at discovery; the r410 shadow-install disposition is now presence-wise closed (the wheel-hook chain installs the shadow AND the probe wrap on this image class; the transfer op simply never fires). WHY THE DENSE LANE NEVER HIT THIS: its CONTIGUOUS views carry the d1/d2 stride TIE (both 2*HS) so the recovery's sort is the identity — the 295 historical dense banks carrying [r43kvfmt] prove the chain fires when the form survives. THE HONEST FAIL DECOMPOSITION (all 11, leg.log): the six LMC-path FAILs the one root cause + the two TRACEBACK FAILs the crash chain itself (banked evidence: serveA_final.log:741-762 + :817) + R394G_B_ACCEPT pos1=0.7470 vs the 0.75 band (0.003 below — the native noise class, the r394f precedent; cell A in band 0.7590) + cell C CHURNSCORE contract=BROKEN on the 512-CAP term (p2 a coherent repetition loop, both answers 1400 — the NATIVE degenerate run-to-cap class, NOT salad; the contract's third leg caught exactly what it was built to catch; cell A's identical churn ran 502 = in band; cell A's contract=HELD is VACUOUS green — no load ever served pass 2, the score-level identity contract remains UNTESTED against a real load until the fix lands). THE GREEN SET (99 OK): cell B the LMC-off control FULLY GREEN end-to-end (the 2026-12-10 compare-test law: the base proven corruption-free, any corruption isolates to the LMC path — boot + the full LMC-absence proof set + pool 323,205 the r386 record EXACTLY, the NINTH consecutive generation + ab_pool_delta -6,317 EXACTLY the r388 record + BYTE-IDENTICAL generations across LMC-on/LMC-off + warm-rehit BYTE-IDENTICAL) + cell A's mechanical set (BOOT_OK 23:31:05Z on the champion posture verbatim — the r370-established fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba align + the r386 FULL_DECODE_ONLY graphs x4 + W13B armed x2; the census set 11/31/11 x2; the r398/r400 fail-loud sets QUIET; CHURNSTORE x20; R402CENSUS x2; STOREWORKER x2; SEEDGUARD_QUIET x2 — the r407 fix green a FIFTH consecutive leg; LOADEQ/LOADVACUITY; A_ACCEPT 0.7590 in band) + cell C green (BOOT_OK with the overlay mounted, the image bytes untouched + IDENTITY + FMWRAP_OK x3) + the preflight set (MANIFEST_OK the p74q quintet + the third kit gate the r410 detector md5 pinned on the image bytes + OVERLAY_OK + SERVESCRIPT_OK + PLESTORE_OK + NLAYERS/MTPCFG/FACOUNT). THE FIX AUTHORED (the r412 increment, banked next): extend the detector guard to accept BOTH singleton-NH positions — _nh2 keeps the r410 triple EXACTLY (NH at dim 2, token stride s1==2*HS), _nh1 adds the stock-recovered form (NH at dim 1, token stride s2==2*HS with shape[1]==1) — and canonicalize the dim-1 form back with a METADATA-ONLY permute(0, 2, 1, 3, 4) (data_ptr preserved; the r396 silent-copy law forbids reshape on the strided class) so get_num_blocks/get_block_size (dispatching through the format spec on the RETURNED canonical structure, utils.py:333/:344) read 301/1152; the downstream transfer is pointer-form-blind (the shadow + the FM probe impose the layer shape over RAW POINTERS), so the fix is CONTAINED TO THE DETECTOR FILE; the announce gains a form=dim2 / form=dim1rec tail (the re-leg presence gate); the construction-proof tool tools/ar/r412_strideproof.py (the r410 precedent upgraded: the REAL attempt_permute_to_contiguous_view + the REAL detect_format on the p74q image's own environment — the r410 installed bytes raising the ValueError crash replay, the r412 bytes returning TWO_HS + the canonical set, byte-equivalence across the recovery+permute, the store-time periodicity, the dense/TQ regressions). Hygiene: the EXIT-trap W14 restore GREEN (W14_HEALTH_OK + W14_GEN_OK + W14_FINAL rc=0 00:38:23Z, the rig left on the incumbent radiance-test, no arc container running, no foreign container touched), zero oom/kill lines, zero kernel faults, the bank born-redacted in TWO classes (the main-LAN form x46 in 4 serve logs -> <rig-addr>; the container-bridge form x35 in 3 serve logs -> <rig-addr2>; full-bank residue 0 both, the describe-only REDACTION note at the results/ root), the tarball md5-verified BOTH sides in SEPARATE ssh calls (832dd9b7834ace9a7f3159f75fcd9d8c). Bank results/2026-12-11-p77-r394g-lmc-releg/ (429 SUMS members: the full leg capture — leg.log with the gate tally + verdict + all three cells' boot/serve logs born-redacted + the churn corpora + both churn pass records + the load-event lines + the fm_capture_lines + the acceptance corpus + ab_compare + as_run_tools/ the as-run tool set, 6 members md5-identical to the working tree). NEXT: the r412 fix increment (the proof banked + the kit commit) -> the p74r CONVERGED image build (the needle set derived per the r397 law + the local embedded-assert dry-run) -> the r394h re-leg on it (the churn cell + THE LOAD with the score-level identity contract + the [strided= form=] + [r43xfer] presence gates + the FM2/FM3 seam fidelity) -> the per-lane LMC matrix per the all-MX-and-FP8 directive (fp8/mxfp8/mxfp4/mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg (the excluded-layer register census + the gemma skin law) -> the multimodal + compile-lane rungs -> P7.8 the faces battery -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition) -> P7.10 the docs-currency final phase (the LAST phase)

## P7.7 r411 — THE p74q CONVERGED IMAGE BUILD GREEN ON THE FIRST ATTEMPT (the sixth consecutive one-attempt build: r399, r401, r403, r406, r408, r411) — the validation image carrying the r410 eighth-defect-fix kit, bank `results/2026-12-10-p77-r411-p74q-build/` (5 SUMS members: VERDICT + the as-run build log + the derivation records + the as-run tool pair; **R411_DONE 2026-12-10T19:53:09Z**, `p74q_fork_sha=5b724a4fdef693300955621df4530ac93311d148`, `p74q_built_by=r411`; **WORKING CANDIDATE, not a certificate** — law 11, the WIDENED all-models precondition stands). **THE IMAGE**: `vllm-arc:v0.30.0-b70-p74q` = p74p + the **2-FILE** lmcint kit overlay of the **5b724a4fdef693300955621df4530ac93311d148** content commit (PR #395, the r410 fix — the ONLY vllm_gaudi bytes that differ from the p74p content commit c95a9744; the FIRST 2-file overlay of the p74-era chain: the adapter 5,359 → 5,431 lines / md5 `1c4ae5e9`, the detector 85 → 113 lines / md5 `bc109e47`), manifest parent p74p c95a9744 + grandparent p74o 6281109a + great-grandparent p74n 9e0cbbe1. **WHY THIS IMAGE (the improvement-convergence law)**: the r409b probe PROVED the p74p bytes fall through 22/22 (`[r409view] 22 ENTRY / 0 R43 / 22 FALLTHROUGH`), so a re-leg on p74p would reproduce the convicted route exactly — the r410 fix (construction-proven 17/17 on the EXACT banked geometry) ships HERE, and the r394g re-leg runs on THIS image. **THE NEEDLE SET — DERIVED NOT ASSERTED (the r397 law), every figure mechanically computed by the derivation script** (its full output banked): **216 positive forms at expected counts** [169 carried adapter forms at IDENTICAL counts, proven against the ACTUAL 5b724a4f bytes (carried=169 changed=0 vanished=0) + 31 new r410 adapter forms + **1 fall-through count law** (`        return t` old=4 / new=3 — a COUNT form, not a GONE form: the 4th site was the convicted fall-through) + 15 new r410 detector forms, each proven new=1/old=0 vs the p74p bytes] + **20 stale forms GONE** [16 carried adapter — 3 p74j-era + 3 p74k-era + 4 p74l-era + 3 p74m-era + 2 p74n-era + 1 p74o-era — + 4 NEW p74p-era detector, every stale form PROVEN PRESENT in the era it discriminates]; the stale-image refusal arithmetic computed not asserted: **the p74p bytes fail 46 missing + 1 count-drift + 4 stale-present**. **THE DERIVE DEFECT CAUGHT AT GENERATION TIME**: the 4th p74p-era GONED form was authored without the f-string's closing double-quote — a VACUOUS needle (old=0 new=0, discriminating nothing) — caught by the derive script's mechanical stale-present census (expected 4, computed 3) and fixed to the byte-true tail `TWO=2 HS={int(t.shape[4])})",` BEFORE any ship: the needle law working as designed, hand-authored needles are proven never trusted. **THE TOOL-PAIR CONSISTENCY**: the rendered build tool's bash needle blocks are the RAW ship-tool lines (216 need + 20 GONE byte-identical across both tools, verified by the derive script) and the in-image assert's python FORMS tuples mirror the same parsed set. **THE LOCAL EMBEDDED-ASSERT DRY-RAN**: the build tool's in-image assert extracted VERBATIM from the heredoc, only the two path constants re-pointed at a materialized git archive 5b724a4f tree, cut before the torch import — sections 1-5 green locally BEFORE any rig contact (BYTES / INHERITED / KIT_FORM / AST + the R398/R400/R402/R405/R407/R410 order chains / PYCOMPILE) — THE reason the rig build passed on the FIRST attempt. **THE IN-IMAGE ASSERT — EIGHTEEN markers, all fired exactly once** (the as-run census): the carried set (BYTES 2 files installed byte-identical / INHERITED **7 files** — the detector left the inherited set into the overlay / KIT_FORM 236 forms / AST the connector census + the walk isinstance LINE order / the five carried ORDER chains R398+R400+R402+R405+R407 / PYCOMPILE the whole kit tree / ITEMSIZE the r393 law re-proven on this image / REGISTRATION 4 lazy paths / ADAPTER qwen4_moe / IMPORT the ENGINE path src-override finder first / IDXDTYPE the r372 resolver) + the TWO NEW: **P74Q_R410_ORDER_OK** (the per-file ordering chains: the adapter's r43 branch before the FA2 branch, comment → row-even guard → view → data_ptr proof, the in-branch refusal before the fail-loud tail refusal before the next method; the detector's comment → stride read → triple gate → bs resolve → announce, the strided= tail LAST in the branch) + **P74Q_DETECTOR_OK** the DETECTOR ROUTE PROOF (the eighth-defect fix's detector half installs through the ENGINE-path wheel hook: `_install_wheel_hooks()` + the detectors.vllm import → `VLLM_Detector.discover.__qualname__ == "_arc_discover"`, the `strided={not t.is_contiguous()}` announce live in its source, the p74p-era `t.is_contiguous() and int(t.shape[0])` gate GONE — the exact registration route the fix rides, probe-proven CPU-only pre-build on the p74p image; a kit detector that compiles but never installs — the r409b `shadow=False` class — refuses THERE). **The rig-side sequence all gates green, the as-run log banked**: ship (`tools/ar/r411_ship_p74q.sh` — R411_DELTA_OK exactly 2 vllm_gaudi files, the 7 inherited kit files byte-unchanged hard-gated + R411_PIN_KIT_OK the 216+20 set on the pinned bytes + R411_SERVE_FORM_OK the rig's serve_arc_b70.sh == the r386 build c02fa7a2 VERIFIED IN PLACE never re-shipped + the tarball `p74q_delta_r411.tar` md5 `a28f6d44` cut from the COMMITTED bytes via git archive, the r300 content-pin law, md5-verified rig-side in SEPARATE ssh calls, the ssh-ship-race law; one ship-time refusal honestly recorded and fixed in place before the ship ran — the delta-file order gate expected the alphabetical order backwards, the sorted diff lists the detector first) → build (`tools/ar/r411_build_p74q.sh`, the rig-side runner md5 `4514ea1e` verified before launch — R411_STAGE_OK → the base refusal green [p74p on c95a9744, built by r408] → R411_CONTEXT_OK 2 files extracted at the overlay md5s, the full needle preflight on the EXTRACTED bytes → docker build with all EIGHTEEN in-image assert markers on the image's OWN installed bytes → R411_P74Q_BUILT 2026-12-10T19:53:06Z → manifest verify + installed-kit md5 verify ×2 → R411_IMAGE_OK → R411_DONE 2026-12-10T19:53:09Z). **Hygiene**: NO container stopped or started (docker build only; W14 health-200 before AND after the leg; radiance-test/vxk-arc3-builder/litellm-proxy untouched; the rig never on an arc image — no boot this increment), the as-run build log born-CLEAN (zero rig-address hits, zero CR bytes, LF-pure, 153 lines — NO redaction owed), the build log md5-verified BOTH sides in SEPARATE ssh calls (`f52227e3`), the derivation records born-clean (0 identity hits — no scrub pass owed), the as-run tool pair banked byte-exact (ship md5 `05c21239`, build md5 `4514ea1e` — identical to the working-tree AND rig-side copies; the derive re-run proves the regeneration byte-stable). **The champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx — no env change; the fix touches only the transfer view machinery). Honest scope**: the engine-side live confirmation (the lane's discovery returning the r410 strided class `[r43kvfmt] strided=True`, the r43 shadow announcing itself `[r43xfer]` presence, the store/load byte fidelity at the shadow seam, the score-level identity contract surviving the native greedy-divergence class) is ALL the r394g re-leg on THIS image. NEXT: the r394g qwen4 re-leg on THIS image (the churn cell [pass 1 store → CHURN until native-GPU-prefix eviction → pass 2 local hit 0, external full, THE LOAD FIRES] + the score-level identity contract [pass-2 compared against pass-1's OWN content class with the known-answer check as secondary evidence, per the r409b greedy-divergence finding] + the `[r43kvfmt] strided=True` + `[r43xfer]` presence gates + the FM2/FM3 store/load byte-fidelity probe at the shadow seam [the wrap installed AFTER the wheel hook] + the LMC-off control cell per the 2026-12-10 compare-test law), then the per-lane LMC matrix (the MX menu: fp8/mxfp8/mxfp4/mxk8v4 — the r405+r407 fixes dtype-general so every lane inherits them), then the dense qwen3.8 churn-cell load proof (the zero-ring expectation), then the NEW gemma LMC leg (the excluded-layer register census + the gemma skin law), then the multimodal + compile-lane rungs, P7.8 the faces battery, P7.8b the professionalization sweep, P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase).

## P7.7 r410 — THE EIGHTH DEFECT FIX WRITTEN + CONSTRUCTION-PROVEN GREEN (the r409b pre-declared fix shape landed: the FA2 pool-class byte-true 5-D view taught to `_arc_attn_pool_view` + the fail-loud refusal for unknown classes + the detector pair-row guard extension; the K/V byte order confirmed from the wheel's own source; the FM2/FM3 seam named from the installed v0.5.6 tree), bank `results/2026-12-10-p77-r410-fa2-view-fix/` (4 SUMS members: VERDICT + the full kit diff + the proof tool + the as-run proof output; **R410_VERDICT GREEN, 17/17 proof checks PASS**, `PROOF_RC=0`, as-run on the p74p image's own environment in a transient `docker run --rm` container — CPU torch 2.13.0+xpu, NO local torch; **NO new image this increment** — the fix ships in the p74q build per the improvement-convergence law: the r409b probe PROVED the p74p bytes fall through 22/22, a re-leg on p74p would reproduce the convicted route; NO engine boot, NO GPU touch — a construction proof of a device-independent view). **THE FIX (three parts, the ONLY modified tracked bytes the two kit files + the new tracked proof tool; the adapter 5,359 → 5,431 lines / md5 `1c4ae5e9`, the detector 85 → 113 lines / md5 `bc109e47`, the full 202-line diff read end-to-end before banking per the r389/r390 law)**: (1) **the r410 producing branch in `_arc_attn_pool_view`** for the FlashAttention wrapper pool class — raw `(NB, 1, BS, 2*HS)` any dtype (the class property is the SHAPE, from the wheel's own contract), row ≥ 256 and even; the byte-true view `t.unflatten(3, (2, HS)).permute(0, 2, 1, 3, 4)` -> `(NB, BS, 1, TWO=2, HS)`, element `(P, N, 0, two, hs)` addressing byte `P*stride0 + N*row + two*HS + hs` — exactly the kernel's own `[K(HS) | V(HS)]` slot row — with two register-time proofs per the r396 law (view form): **data_ptr identity** (a silent unflatten/permute copy can never pass it) and **the stride triple** (`s4==1`, `s3==HS`, `s1==2*HS`); (2) **the fail-loud refusal replacing the convicted silent `return t`** (the r409b conviction: the silent fall-through fed unviewed pools to stock discovery and the store/load stayed self-consistent over bytes the engine never reads — every mechanical instrument green, the load-served record salad) — every caller passes an ATTN pool (the connector's `kv_caches` holds attn layers only, `:2641`; idx and mamba pools register through their own engines), so an unrecognized class now refuses at REGISTER with the full geometry in the message, never corrupts at request time — the same fail-loud pattern that made the dense lane byte-true at r43; the gemma lane boots ARC_LMC=0 (the register never runs), and when its LMC leg begins an unknown pool class will refuse loudly instead of silently mis-storing; (3) **the detector guard extension in `lmc_kvfmt_detector.py`**: the old `t.is_contiguous()` gate replaced by the pair-row stride triple — a contiguous tensor of this shape satisfies all three (the dense r43 and TQ lanes pass UNCHANGED, regression-proven), and the BLNHC strided class is admitted with the page pitch (stride0) free — the r43 shadow transfer's advanced indexing is stride-true for any pitch; the canonicalizing reshape never runs on a strided tensor (every kit view carries the singleton head axis at dim 2 with `shape[1]==bs`), so the r396 silent-copy law cannot fire there; the `[r43kvfmt]` announce now carries `strided=` (the re-leg's presence gate for the NEW class). **THE K/V BYTE ORDER — CONFIRMED FROM SOURCE, the decisive live fact resolved WITHOUT a live leg**: the wheel's own `vllm/v1/attention/backends/flash_attn.py` (the installed p74p bytes verified live, `[r410wheel]` lines): `:1184-1185` the pool contract `[num_blocks, num_kv_heads, block_size, 2 * head_size]` — the EXACT r409b banked raw class `(301, 1, 1152, 512)`, axis-1 = num_kv_heads (== 1 at TP2, the degenerate-stride case the wheel itself calls out); `:1233` the attention READ side `kv_cache.transpose(1, 2).split(self.head_size, dim=-1)` -> **key FIRST (bytes 0:256), value SECOND (256:512)**; `:1454` the WRITE side `reshape_and_cache_flash(key, value, key_cache, value_cache, ...)` — definitive both directions, so `unflatten(3, (2, HS))` with the (K, V) axis order is byte-true. **THE PROOF (`tools/ar/r410_strideproof.py`, tracked, md5 `5d183637a63bb7e7a5bea857e2118f60`, as-run output banked md5 `cef98fff`, 17/17 PASS)**: on the EXACT r409b banked geometry (NB=301, BS=1152, row=512, HS=256, page_pitch=6,893,568, layer_span=589,824, a 2,074,558,464-byte uint8 backing via pattern-repeat) — the 11 per-layer views alias ONE backing at bases `L*589,824` and tile each page's 6,488,064-byte layer span disjointly (the BLNHC law restated); the raw-pool class replay; view-ness (data_ptr + untyped-storage identity — no silent copy); the view shape + the semantic strides; the detector triple acceptance + the OLD `is_contiguous` rejection replay (the r409b `[r409disc]` conviction, arithmetic) + the canonicalization no-op + the dense-lane regression; the shadow squeeze reshape stays a view on the strided pool; advanced-index gather reads the true bytes for every sampled slot (64 x 512, exact); scatter changes EXACTLY the addressed ranges (full ghost diff over 2.07 GB) and writes the exact payload; the D2H->H2D round-trip byte-identical; the K/V order demo full-range (two=0 -> the row's first half = the kernel's key_cache side); the seam census; the installed wheel's split law (≥ 2 split sites + the pool docstring). **The honest torch-2.13 quirk found during the proof**: unflatten+permute reports the SIZE-1 dim-2 stride as the natural `bs*row` (589,824), not the raw axis-1 stride (512) — semantically irrelevant for a size-1 axis (ptr identity + the full-range byte proofs are the addressing truth); THE KIT CODE IS UNAFFECTED (the register-time assert and the guard pin only s1/s3/s4 + ptr identity, never s2) — diagnosed live with a small rig-side `as_strided` experiment, the proof script pins the semantic axes and documents the quirk. **THE FM2/FM3 SEAM CENSUS (the r409b open item closed)**: 15 `[r410census]` lines from the installed lmcache 0.5.6 tree (path-walked, never imported) — **`mem_meta_to_uint64` DOES NOT EXIST in v0.5.6** (the r409 candidate name corrected): the real CS-path machinery is the format-spec class `lmcache/v1/gpu_connector/kv_format/specs/nl_x_nb_bs_nh_cs.py` + `extract_kv` (`detection.py:25`) + `gpu_connector/utils.py` x2 — WHY the r409b wrap over `multi_layer_kv_transfer` saw ZERO calls on the CS path: **the CS lane never goes through that op**; post-fix the CS path never runs on this lane at all (discovery returns TWO_HS and the r43 shadow owns the transfer). **THE SHADOW-INSTALL DISPOSITION** (the r409b `shadow=False` read): the kit installs are the STANDING `_WHEEL_HOOKS` table (`vllm_gaudi/xpu/platform.py:124-125`), the meta-path finder firing each hook at its target's FIRST import — the dense lane's 295 banks carrying `[r43xfer]` prove the chain fires on this image class; the r409b `shadow=False` was the probe overlay's OWN early-import artifact (the probe imported torch_ops to wrap it BEFORE the finder existed, consuming the first-import); the r394g re-leg asserts BOTH `[r43kvfmt] ... strided=True` AND `[r43xfer]` presence — the presence-wise close of this question. The champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx — no env change; this fix touches only the transfer view machinery); **what this increment does NOT yet prove (honest scope)**: the engine-side live confirmation — the lane's discovery returning TWO_HS, the shadow announcing `[r43xfer]`, the store/load byte fidelity at the shadow seam, and the score-level identity contract surviving the native greedy-divergence class — ALL of that is the **r394g re-leg on the p74q image**; gates at file-write time: the two kit files py_compile OK, ruff ZERO-NEW vs the kit HEAD baseline (12 findings before, 12 after — same codes same order, only line numbers shifted +72 from the insert), CR-byte scan 0 on the authored set, the proof tool lint-clean under the repo ruff face; hygiene — NO container stopped or started (docker build never ran; `docker run --rm` transient CPU containers only, all exited), radiance-test (W14)/vxk-arc3-builder/litellm-proxy untouched, the rig never on an arc image this increment, NO redaction owed (the banked output carries only in-container paths and the torch version, zero rig addresses — the leak_sweep over the bank is the arbiter at gate time); NEXT the p74q CONVERGED image build carrying the r410 kit — needle set derived per the r397 law + the local embedded-assert dry-run — then the r394g re-leg: the churn cell + THE LOAD with the score-level identity contract (pass-2 compared against pass-1's own content class with the known-answer check as secondary evidence, per the r409b greedy-divergence finding) + the `[r43kvfmt] strided=True` + `[r43xfer]` presence gates + the FM2/FM3 store/load byte-fidelity probe at the shadow seam (the wrap installed AFTER the wheel hook) + the LMC-off control cell (the 2026-12-10 compare-test law), then the per-lane LMC matrix (the MX menu: fp8/mxfp8/mxfp4/mxk8v4 — the r405+r407 fixes dtype-general so every lane inherits them), then the dense qwen3.8 churn-cell load proof (the zero-ring expectation), then the NEW gemma LMC leg (the excluded-layer register census + the gemma skin law), then the multimodal + compile-lane rungs, P7.8 the faces battery, P7.8b the professionalization sweep, P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase) (r410) (2026-12-10)

## P7.7 r409b — THE EIGHTH DEFECT'S TRANSFER ROUTE CONFIRMED LIVE (the probe leg: the 22/22 fall-through captured, the stock CS format captured, the pool geometry read — the fix's exact input banked), bank `results/2026-12-10-p77-r409b-lmc-probe/` (311 SUMS members + the as-run tool set; the live probe on the p74p CONVERGED image via the container-layer overlay — two kit files derived from the committed p74p bytes and bind-mounted over the installed paths through the serve script's `ARC_PD_LMCDIAG_AD`/`ARC_PD_LMCDIAG_DET` file knobs, the pre-declared docker-cp plan refined at implementation under the same discipline: the image bytes NEVER touched, `docker inspect` verified the mounts live at the derivation md5s; every probe block try/except-wrapped, the wrapped transfer a pure pass-through — the capture adds no behavior), HONEST RED `GATE_FAIL=6` — the pre-declared expected shape (the probe's capture gates green where the seam was right, the probe's own placement/seam FAILs honestly recorded, the carried r394f score gates red on the live defect): **THE PRIME FINDING — FM1 confirmed presence-wise, with the geometry the banked-bytes analysis could not prove** — `[r409view]` 22 ENTRY / 0 R43 / 22 FALLTHROUGH (11 attn tensors × 2 TP workers, every hand-off): the raw pool at the register hand-off is `dim=4 shape=(301, 1, 1152, 512) strides=(6893568, 512, 512, 1) dtype=torch.uint8 contig=False` — a class BOTH producing branches of `_arc_attn_pool_view` reject (the r43 branch guard wants `dim()==4 and shape[1]==2`; here **shape[1] is 1**), so the raw pool was returned unviewed at the convicted fall-through `return t` on EVERY hand-off — 100% fall-through, both workers, zero exceptions; `[r409hook] shadow=False` on both workers (the op under the wrap was the stock `multi_layer_kv_transfer` — the r43 shadow never installed over it, exactly the convicted route); `[r409disc]` (4 lines) — the kit override's guard rejected the raw pool immediately (`GUARD-IN dim=4`, the guard requires a contiguous dim-5 view) and the **STOCK discovery returned `EngineKVFormat.NL_X_NB_BS_NH_CS`** with per-layer views reshaped `(301, 1152, 1, 512)` (strides unchanged, still non-contiguous) — the exact wrong-format mapping the r409 analysis predicted: a self-consistent store/load addressing over a non-contiguous pool the stock ops cannot byte-address in the engine's true layout; **THE GEOMETRY READ (the fix's input)**: page stride 6,893,568 = 11 × 1152 × 544 — every per-layer pool tensor is a strided view into ONE shared 11-layer backing allocation (page P of layer L at `base_L + P × 6,893,568`; slot row 544 bytes with 512 visible — the 32-byte tail the allocator's padding); the visible 512-byte row is the candidate K/V pair row (2 × 256): the byte-true 5-D form the fix must teach `_arc_attn_pool_view` is the `(NB, BS, 1, TWO=2, HS=256)` reshape of the row dim — the exact class the detector guard already accepts (`shape[3]==2, shape[4]>=128`) once the view is built, the K/V byte order to be confirmed against the kernel-side read at fix time; **THE EIGHTH DEFECT REPRODUCED AND ISOLATED**: the pass-2 (LMC-loaded) record = total multilingual salad from token 1 (512 tokens, the r394f class verbatim; loads ×2 at 18:17:12Z, attn=12672 idx=12672, every load instrument green, ZERO seed-guard raises — the r407 fix green a FOURTH consecutive leg); the pass-1 (native) record COHERENT but a different answer this leg — clean English reasoning ending `Answer: **1001**` (383 tokens) where the r394f pass-1 on the same 14,931-token probe carried the known answer 1400 — the greedy-divergence class on the native path, coherent not salad, the class upstream's own XPU CI tolerates (completion comparison disabled for exactly this benign class): the identity contract's native reference diverged this leg, so the r394g re-leg's score-level identity contract must compare the pass-2 record against the pass-1 record's own content class with the known-answer check as secondary evidence — never a gate fudge; CELL B (the FM5 base-corruption control, LMC-off, no overlay) GREEN end-to-end — pool 323,205 = the r386 record EXACTLY (the invariant NINE consecutive generations), acceptance in band (mean 2.61, pos1 0.7780), the full LMC-absence proof set, zero kernel faults — the base engine corruption-free, **the salad isolates to the LMC load path** (the standing 2026-12-10 compare-test law's exact answer); the invariants: the battery BYTE-IDENTICAL across cells (LMC + overlay change nothing on the native path), the warm-rehit BYTE-IDENTICAL, `ab_pool_delta -6,317` EXACTLY the r388 record (five image generations stable); **THE HONEST FAIL DECOMPOSITION (all six)**: `R409B_A_DISCOVER` a probe placement defect (the gate read at identity time; the connector's discovery fires later, at the first store — the live discovery-to-store ordering is itself a banked fact; the CAPTURE SUCCEEDED, 4 `[r409disc]` lines banked) + `R409B_A_XFERSTORE`/`R409B_A_XFERLOAD` a probe seam defect (0 `[r409xfer]` lines: `multi_layer_kv_transfer` is NEVER called on this lane — the stock CS-format store/load path routes through a DIFFERENT op, the wrap targeted the op the r43 shadow overrides and the stock CS path bypasses it; the FM2/FM3 fidelity oracle needs the real seam — the v0.5.6 `mem_meta_to_uint64`/`extract_kv` class the candidate, named at fix time) + the three carried classes (`A_ACCEPT` pos1 0.7330 vs the 0.75 band — the r394f class repeat, cell B green in band, LMC-cell-specific; `A_CHURNSCORE` the live eighth defect + the native greedy class; `A_MIX1LOAD` the CPU-LRU instrument class — the mix-churn's pressure evicted the probe's CPU chunks); the FM4 seed record: 226 `[r409seed] STORE` marks (B=1152, n=17,399,808 — the r402 per-layer true page sum, a fourth consecutive leg) + 2 LOAD marks (B=12672, n=17,399,808, rank-local md5s — TP0/TP1 differ, correct; the load seed is the assembled full-span state, matching no single stored chunk as expected — the boundary-keyed pairing the fix increment's offline work), banked in `r409_seed_lines.txt`; the champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx — the r394f-landed posture this probe decomposes, no env change); hygiene — the EXIT-trap W14 restore GREEN (`W14_FINAL rc=0` 2026-12-10T18:47:20Z, health-200 + one real generation, the rig left on the incumbent radiance-test, no arc container running, no foreign container touched), zero oom/kill lines, `R409B_KHEALTH_OK` + `R409B_RAM_OK`, the bank born-redacted in TWO classes (main-LAN ×17 → `<rig-addr>` + the container-bridge form ×14 → `<rig-addr2>`, full-bank residue 0 both, `results/REDACTION-2026-12-10-p77-r409b.md` describe-only), the as-run tool set banked byte-exact in `as_run_tools/` (the runner `tools/ar/r409b_lmc_probe_p74p.sh` md5 `36ae76b4bfa6c69ca926094b8050ec6f`, the count-asserted derivation from the r394f as-run runner via the tracked generator `tools/ar/r409b_make_runner.py`; the two overlay generators + both overlays + the three derivation diffs), the banked `*.log` members `git add -f`'d, the STAGED leak_sweep re-run clean; NEXT the fix per the pre-declared shape — teach `_arc_attn_pool_view` the FA2 pool class's byte-true 5-D view (the `(NB, BS, 1, TWO=2, HS=256)` row reshape over the shared-interleave strided pool + the K/V byte order confirmed against the kernel-side read) + extend the detector guard + a fail-loud refusal for unknown classes (the pattern that made the dense lane byte-true at r43) with the FM2/FM3 seam landed with it (the real CS-path transfer op identified from the v0.5.6 source), then the r394g re-leg (the unmodified kit, the score gates restored, the identity contract re-derived to survive the native greedy-divergence class), then the per-lane LMC matrix (the MX menu: fp8/mxfp8/mxfp4/mxk8v4 — the r405+r407 fixes dtype-general so every lane inherits them), then the dense qwen3.8 churn-cell load proof (the zero-ring expectation), then the NEW gemma LMC leg (the excluded-layer register census + the gemma skin law), then the multimodal + compile-lane rungs, P7.8 the faces battery, P7.8b the professionalization sweep, P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase) (r409b) (2026-12-10)

## P7.7 r409 — THE EIGHTH DEFECT'S PRIME SITE LOCATED FROM BANKED EVIDENCE (the analysis leg following the r394f honest-RED record: the fork's byte-true attn-tier KV transfer path — the r43 machinery — has NEVER ENGAGED on any qwen4 LMC leg), bank `results/2026-12-10-p77-r409-xferpath-analysis/` (4 SUMS members; an ANALYSIS increment — NO rig contact, NO new image: the evidence is the nine qwen4 leg banks + the kit/lmcache sources at the committed p74p bytes, main HEAD 568f8a5f, installed-kit md5 `7454b639`): **THE FINDING** — both unconditional announce prints of the byte-true path are ABSENT from all NINE qwen4 leg banks (r388, r388b, r392, r394, r394b, r394c, r394d, r394e, r394f) while the raw-print channel is PROVEN LIVE in the same logs (the `[<name>@lmcint] src-override OK` lines are captured in every one of them — the marker absence is real, not a capture gap): `[r43kvfmt]` (the kit's detector override, `lmc_kvfmt_detector.py::_arc_discover`, printing when it maps the pool views to `NL_X_NB_BS_NH_TWO_HS`) and `[r43xfer]` (the kit's transfer shadow, `lmc_twohs_transfer.py::_arc_multi_layer_kv_transfer`, printing on the first TWO_HS-branch transfer) — versus **295 banks elsewhere carrying the markers** (the dense qwen3.8-27b lane, latest 2026-12-04, where the announces read `NB=493 BS=1600 TWO=2 HS=272` / `L=17 H=272 nslots=1600 dir=D2H` — the machinery proven functional on this image class and this kit); **THE DISPATCH CHAIN** (code reads, every site byte-verified): the kit's adapter builds the attn engine's connector as `VLLMPagedMemXPUConnectorV2` (`vllm_v1_adapter.py:999`), whose `_initialize_pointers` runs `normalize_kv_and_discover_format` → the kit-OVERRIDDEN `VLLM_Detector.discover` — but the override's guard requires a CONTIGUOUS dim-5 tensor with `shape[3] == 2` and `shape[4] >= 128` (the 5-D view `(NB, BS, 1, TWO=2, HS)` that `_arc_attn_pool_view` produces for the INTERLEAVED pool class — raw pool dim-4 `(NB, 2, BS, kvdim)`, the class proven byte-true on the dense lane), and `_arc_attn_pool_view` has exactly two producing branches — the TQ branch (flag-gated, OFF on this lane) and the r43 branch (`dim() == 4 and shape[1] == 2`, `vllm_v1_adapter.py:2722`) — **both of which fall through SILENTLY for any other pool class: the raw pool is returned unviewed at `vllm_v1_adapter.py:2743` (`return t`) and handed to STOCK discovery**, whose format then rides the stock transfer (`_ORIG`) — a layout-mismatched transfer that is **SELF-CONSISTENT** (store and load make the same wrong addressing moves, so the bytes round-trip) but **kernel-incompatible** (the attention kernel reads the pool in the engine's true layout — the loaded rows carry wrong bytes); **WHY THIS MATCHES THE r394f SIGNATURE EXACTLY**: the salad record came with every mechanical instrument GREEN (counts, sizes, equalities, the span) — a layout-wrong transfer produces exactly that (the byte VOLUMES and slot addresses "correct" for the wrong route, the round-trip self-consistent, the kernel-read content garbage), and it is the exact failure class the r43 header itself documents from the r43 era ("the generic else-branch … folds every page P onto page P//2 — storing/loading garbage while remaining self-consistent"); **THE r394f CANDIDATE SET CONVERGES**: the store-side gather scramble and the load-side scatter misplacement are the SAME defect when the transfer route itself is layout-wrong (both directions move bytes through the same mismatched addressing), and the seed-content-order candidate stays second-order; **WHY THE qwen4 LANE DIFFERS**: it runs a different attention stack — FlashAttention version 2 (`flash_attn.py:1116`) + the QSA metadata builder + the W13b MTP fused draft decode — not the hybrid FA-XPU class the r43 view was written against; the registered `kv_shape=(11, 2, 1152, 1, 256)` derives from the model config, and the raw POOL tensor's dim/strides are the live-only fact the probe captures first (two possible fall-through forms: the raw pool dim-5 `(NB, 2, BS, NH, HS)` — the override's `shape[3]==2` sees NH=1 and rejects — favored, since the r396 non-contiguous refusal never raised on any leg; or a dim-4 non-interleaved K-plane/V-plane class the `shape[1]==2` test rejects); **WHY IT WAS INVISIBLE UNTIL r394f**: the native phases never read the stored bytes (LOADVACUITY green through every pre-load phase — battery, warm-rehit, the whole churn), the seven register→load mechanical defects stood in front of it, and no leg ever verified store bytes against pool bytes (the r394f lesson verbatim); **THE r409b PROBE DESIGN** (the live leg, capture points recorded BEFORE the run, one per failure mode, per the 2026-12-10 owner directive): FM1 the wrong-transfer-route class (the expected one) — `R409_VIEWCLASS` (register-time raw-pool dump per layer: dim/shape/strides/dtype/data_ptr/is_contiguous + which `_arc_attn_pool_view` branch produced the handed view) + `R409_HOOK` (the exec-wrap hooks installed — disposing the "hooks never installed" alternative, already strongly disfavored: the same wheel-hook mechanism carries the MX dtype map on this image, green since cert11) + `R409_DISCOVER` (the stock discovery's actual return: engine_kv_format + block_size/head_size/block_stride_elems — the exact wrong-format mapping) + `R409_XFERROUTE` (per-transfer route logging, pass-through vs TWO_HS vs `_ORIG`, byte counts, both directions); FM2 `R409_STOREEQ` (the stored-object byte census at store time: zero-row fraction + per-layer hashes + the pool-row re-read at the same slots); FM3 `R409_LOADEQ` (after each load, the written pool rows re-read and diffed against the object bytes); FM4 `R409_SEEDEQ` (per-layer slice hashes at store vs at the load-side write); FM5 the base-corruption-free control arm (the 2026-12-10 standing compare-test law: every compare test runs ALSO without LMCache — the native base proven corruption-free, so any corruption isolates to the LMC path); the vehicle the probe kit overlay (container-layer `docker cp` before boot — the p74p image NEVER modified; the image gates still run against the IMAGE bytes); **THE FIX SHAPE** (if FM1 fires, the expected outcome): teach `_arc_attn_pool_view` to produce the byte-true 5-D view for the FA2 pool class the qwen4 lane actually allocates (and/or extend the override's guard to that shape) with a fail-loud refusal for unknown classes — exactly the pattern that made the dense lane byte-true at r43 — then the r394g re-leg with the score-level identity contract (the pass-2 record must CARRY the KNOWN ANSWER 1400); the champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx — the r394f-landed posture this analysis decomposes, no env change); **what this analysis does NOT yet prove**: the raw pool's actual dim/strides and the stock discovery's format choice are live-only facts — the probe's first gates capture them; the analysis proves the byte-true path was NOT taken (the announces are unconditional prints at the only entry to that path) but not yet WHICH wrong path ran; NEXT the r409b probe leg (the overlay + the runner, derived from the r394f as-run runner) on the p74p image, then the fix + the r394g re-leg, then the per-lane LMC matrix (the MX menu: fp8/mxfp8/mxfp4/mxk8v4 — the r405+r407 fixes dtype-general so every lane inherits them), then the dense qwen3.8 churn-cell load proof (the zero-ring expectation), then the NEW gemma LMC leg (the excluded-layer register census + the gemma skin law), then the multimodal + compile-lane rungs, P7.8 the faces battery, P7.8b the professionalization sweep, P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase) (r409) (2026-12-10)

## P7.7 r394f — THE SEVENTH DEFECT CLOSED LIVE (the register→load chain's mechanical era OVER: the load fired ×2 and the workers SURVIVED it — the r394e death site passed, the r407 fix live-proven) and THE EIGHTH DEFECT LOCATED LIVE one step further (the retrieved-CONTENT class: the load instrumentation all green, the served record total salad) — the qwen4 churn-cell re-leg on the p74p CONVERGED image (the r408 build) banked HONEST RED (GATE_FAIL=3), bank `results/2026-12-10-p77-r394f-lmc-releg/` (298 SUMS members; the as-run runner `tools/ar/r394f_lmc_releg_p74p.sh` md5 `1fd9162a7176d5ed30c6a3472287971f` — the count-asserted derivation from the r394e as-run runner, 41 proven reps + the NEW seed-guard gate, every other gate byte-identical, bash -n clean, the end-to-end intentional diff read in full): **THE HEADLINE GREEN** — `R394F_A_CHURNLOAD_OK` (THE LOAD FIRED ×2 TP ranks 16:08:23Z: attn=12672 idx=12672 extras=0 = 11 chunks × 1152 tokens, a FULL-CHUNK-BOUNDARY span — the boundary law held on the load) **and the workers SURVIVED the load** (the pass-2 request ran to its full 512-token completion cap — not the r394e empty-500-body death) + `R394F_A_SEEDGUARD_QUIET` (ZERO `Mamba seed size` raises post-churn, the r394e death signature ABSENT — the load-side expected-seed derivation reads the connector-parked r402 register sum: **the r407 fix live-proven**) + `R394F_A_LOADEQ_OK` (idx == attn on every fired load) + `R394F_A_STOREWORKER_OK` ×2 + `R394F_A_CHURNSTORE_OK` ×32 + `R394F_A_R402CENSUS_OK` ×2 (17,399,808 B/chunk — the fifth-fix arithmetic passed live a THIRD consecutive leg) + `R394F_A_SEEDMIS_QUIET` + `R394F_A_LOADVACUITY_OK` — every earlier fix re-proven live (the 11/31/11 censuses, the idx register + pool, the per-group STRIDED regions, the legacy branch GONE, `ALIGNMODE` mamba_cache_mode=align, the champion posture verbatim — the r370-established fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + the r386 FULL_DECODE_ONLY graphs ×4 + W13B armed ×2 — the battery + warm-rehit BYTE-IDENTICAL, pool 316,888 the LMC-on record, boot 15:56:48Z) — **the register→load chain: SEVEN defects, ALL SEVEN fixed and live-proven end-to-end (register → store → lookup → retrieve → pool write → seed expectation → SURVIVED SERVING); the mechanical era CLOSED**; **THE EIGHTH DEFECT — the retrieved-content class**: `R394F_A_CHURNSCORE: FAIL` (the score-level identity gate caught it exactly as designed: the pass-2 LMC-loaded record ran the full 512 tokens as **TOTAL MULTILINGUAL SALAD from token 1** — 2,457 bytes of mixed-language token garbage — while the pass-1 native record is clean reasoning carrying the KNOWN ANSWER 1400 in 225 completion tokens) — the class: the load instrumentation is ALL GREEN (the counts, the sizes, the equalities, the span) but the retrieved-row CONTENT is corrupt; **NOT the upstream-canon greedy-divergence phenomenon** (the r404 audit law: cached-vs-fresh generation is not bit-exact but stays COHERENT — upstream's own XPU CI disabled completion comparison for that benign class); garbage from the first generated token = wrong attention/state bytes; **the decisive corroboration — MIX1**: after the 396,110-token mix-churn, MIX1 fired ZERO loads (the CPU-LRU class) → fully native recompute → **COHERENT** (the manifest continuation `india-600-8522 india-601-9822 …` echoed cleanly) — the engine post-churn is healthy, **the salad is load-path-specific, not churn damage**; **the candidate set** (the store bytes have NEVER been verified against the pool bytes — the battery/warm-rehit/native phases never load, which is why a content defect was invisible until the first load-served generation): (1) the store-side gather scramble (the kit's attention-tier `from_gpu` gathers fp8 main-KV rows in the wrong layout order — the KV-store separate-strides law: k/v arrive with independent layouts), (2) the load-side scatter misplacement (the era-matched lmcache v0.5.6 connector's write path on the `_arc_attn_pool_view` view), (3) the seed content wrong (the wrong chunk/layer order between the store-side collection and the load-side slice); **THE OTHER TWO FAILs honest**: `R394F_A_ACCEPT: FAIL` (pos1 0.7470 vs the 0.75 band, 0.003 below — measured on the PRE-CHURN native path, zero load events through it; cell B 0.8750 green; within the historical noise envelope but FAIL by the letter, banked honest) + `R394F_A_MIX1LOAD: FAIL` (0 loads for MIX1 — the mix-churn's 396,110-token target evicted the probe's CPU chunks, the CPU-LRU class: the mamba CPU tier is small by design — an instrument-design class, the arm short-circuited to m1/m2 NA per design); **CELL B the LMC-off control GREEN end-to-end** (boot 16:31:33Z + the full LMC-absence proof set + pool 323,205 the r386 record EXACTLY — the invariant now EIGHT consecutive generations + acceptance in band mean 3.00 pos1 0.8750 + `ab_pool_delta -6,317` EXACTLY the r388 record, four image generations stable); hygiene — the EXIT-trap W14 restore GREEN (health-200 + one real generation 16:38:18Z, the rig left on the incumbent, no arc container running, no foreign container touched), the bank born-redacted in TWO classes (the main-LAN form ×24 → `<rig-addr>` + the container-bridge source form ×28 → `<rig-addr2>` — the second CAUGHT BY THE STAGED leak_sweep re-run after `git add -f`, **the r394c/r394d lesson repeating exactly: the assembler's pre-pull enumeration (main-LAN + 172.x scans) missed this image's `10.100.8.x` bridge subnet — the sweep is the arbiter, the enumeration is not**; byte-exact binary-mode, full-bank residue 0 for BOTH forms, `results/REDACTION-2026-12-10-p77-r394f.md` describe-only), the leg tarball md5-verified both sides in SEPARATE ssh calls (the ssh-ship-race law), the banked `*.log` members `git add -f`'d; **NEXT the r409 store-verify/load-verify probe pair** (host-side reads + torch on the p74p image, no new image needed): (1) after a store event, read back the stored CPU object bytes and diff against the GPU pool rows the store gathered (the from_gpu equivalence oracle — a store-side scramble fires HERE), (2) after a load, read back the loaded GPU pool rows and diff against the stored object (a load-side misplacement fires HERE), (3) the seed diff (the store-side collection vs the load-side slice order) — whichever diff fires NAMES the defect site + THE BASE-CORRUPTION-FREE CONTROL ARM (the 2026-12-10 standing compare-test law: every compare test runs ALSO without LMCache — the native base proven corruption-free, so any corruption isolates to the load path — and every leg carries end-to-end comprehensive telemetry capture points, one per failure mode, recorded before the run), then the fix + the r394g re-leg, then the per-lane LMC matrix (the MX menu: fp8/mxfp8/mxfp4/mxk8v4 — the r405+r407 fixes dtype-general), then the dense qwen3.8 churn-cell load proof (the zero-ring expectation), then the NEW gemma LMC leg (the excluded-layer register census + the gemma skin law), then the multimodal + compile-lane rungs, P7.8 the faces battery, P7.8b the professionalization sweep, P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase) (r394f) (2026-12-10)

## P7.7 r408 — the p74p CONVERGED image build GREEN ON THE FIRST ATTEMPT (the fifth consecutive: r399, r401, r403, r406, r408) — the validation image carrying the r407 load-side seed-expectation kit (the improvement-convergence law: the r394e leg PROVED a re-leg on p74o dies at the load-side seed guard one second after the first load event any lane ever fired, the banked traceback the proof) built + banked: `vllm-arc:v0.30.0-b70-p74p` = p74o + the 1-file lmcint kit overlay of the c95a9744 content commit (PR #390, the r407 fix, the ONLY vllm_gaudi bytes that differ from the p74o content commit 6281109a; installed kit md5 7454b639, 5,359 lines); manifest `p74p_fork_sha=c95a9744` + `p74p_built_by=r408` + parent p74o 6281109a + grandparent p74n 9e0cbbe1 + great-grandparent p74m 9f644424 (`R408_DONE 2026-12-10T15:14:11Z`) — WORKING CANDIDATE, not a certificate (law 11, the WIDENED all-models precondition stands); the needle set DERIVED NOT ASSERTED against the actual c95a9744 bytes (the r397 law): 169 positive forms — 152 carried from the r406 set at IDENTICAL counts (carried=152 changed=0 vanished=0) + 17 new r407 forms, each proven new=1/old=0 against the p74o bytes at generation time — + 16 stale forms GONE (3 p74j-era + 3 p74k-era + 4 p74l-era + 3 p74m-era + 2 p74n-era + 1 p74o-era: the one-line legacy load-side product `self._mamba_page_size_bytes * len(self._mamba_layer_names)`, the exact r394e seed-guard death form), the stale-image refusal arithmetic derived (p74o bytes fail 17 missing + 1 stale-present; p74n bytes fail 26 missing + 3 stale-present), the tool-pair consistency gate GREEN (the 169 need + 16 GONE lines byte-identical across the ship + build tools, shlex-parsed), and the local embedded-assert dry-run ran the build tool's in-image assert VERBATIM (extracted from the heredoc, only the two path constants re-pointed at a materialized git archive c95a9744 tree, cut before the torch import) sections 1-5 against the REAL committed bytes BEFORE any rig contact — BYTES + INHERITED (the 8 kit md5s) + KIT_FORM 185 forms + AST + the R398/R400/R402/R405 order chains + the NEW R407_ORDER chain + PYCOMPILE all green locally — THE REASON the rig build passed on the FIRST attempt; the generator honesty pass: every era pointer repaired to this rung's actual eras (the p74o content commit in the overlay comment, the six-era GONE census, the r408 ship-step label, the manifest `p74p_built_by=r408`), all caught in the end-to-end diff read (the r389/r390 law) before any ship; the rig-side sequence all gates green, the as-run log banked: ship (`R408_DELTA_OK` exactly 1 vllm_gaudi file, the 8 inherited kit files byte-unchanged hard-gated + `R408_PIN_KIT_OK` the CONVERGED set, 169 forms at expected counts, the 16 stale forms GONE + `R408_SERVE_FORM_OK` the rig's serve vehicle VERIFIED IN PLACE, the r386 build c02fa7a2, never re-shipped + the tarball `p74p_delta_r408.tar` md5 e9803729 cut from the COMMITTED bytes via git archive, the r300 content-pin law, md5-verified rig-side in SEPARATE ssh calls, the ssh-ship-race law) → build (R408_STAGE_OK → base refuses green, p74o on 6281109a, built by r406 → R408_CONTEXT_OK 1 file extracted = the r407 kit md5, the 169+16 preflight on the EXTRACTED bytes → docker build with all SIXTEEN in-image assert markers on the image's OWN installed bytes — P74P_BYTES/INHERITED/KIT_FORM/AST/R398_ORDER/R400_ORDER/R402_ORDER/R405_ORDER/**R407_ORDER** (NEW: the assignment head before the seventh-defect comment before the nested getattr before the sum read; the fixed expectation lands BEFORE the guard pair that consumes it — the sizing term cannot silently move)/PYCOMPILE/ITEMSIZE the r393 law re-proven on this image/REGISTRATION/ADAPTER/IMPORT the ENGINE path src-override finder first/IDXDTYPE the r372 resolver/IMAGE_ASSERTS → R408_P74P_BUILT 2026-12-10T15:14:09Z → manifest tail + fork_sha + installed-kit md5 verified → R408_IMAGE_OK → R408_DONE); hygiene — NO container stopped or started (docker build only; W14 health 200 before AND after the leg), the build log born-CLEAN (zero rig-address hits, both address forms enumerated at scan time, zero CR bytes, LF-pure — NO redaction pass owed) and md5-verified BOTH sides in SEPARATE ssh calls (110a2938, 141 lines), the six grep fail-hits in the log all benign (4 = the manifest narrative echo "fail-loud guard" prose + 2 = the known import-smoke warnings, Triton disabled in-image, same as every prior build), the banked derivation records identity-scrubbed to `<local-tmp>` + LF-normalized at file-write time (19 CRLF pairs from the Windows stdout redirect → 0), the banked `*.log` member `git add -f`'d, the as-run tool pair banked byte-exact (ship 4304b66e, build 31bfcaf7 — md5-identical to the working-tree AND rig-side copies); bank `results/2026-12-10-p77-r408-p74p-build/` (5 SUMS members: VERDICT + the as-run build log + the derivation records [the needle derivation + the tool-pair consistency gate + the embedded-assert dry-run + the kit byte figures] + the as-run tool pair); the bankchain fixed point GREEN (r342 +1 the bank manifest pin at 302 SUMS files + r346 the born STATUS-arc record block + r347 the three moved history table tails re-frozen FROZEN_HISTORY stable 106 blocks + r348 the re-spliced tool shas via sha-line Edits, FROZEN_WIRING untouched member count stable 4) with all standing gates green (r293 truthcheck 16 reports + r318 reverify 12/12, ruff All-checks-passed + py_compile the spliced tools, bash -n the tool pair, the CR-byte scan NONE across the staged set, leak_sweep tracked+untracked+staged clean, check_currency clean rel/v0.30.0-b70-cert32, validate_docs 0/0 across 29 fork docs, the awk per-row history-table census uniform); all docs re-told (CHANGELOG the P7.7 r408 section with the truthful r370 champion-posture mention per the span law + STATUS-arc the record + the new NEXT + the README/TESTING evidence totals 384/355 + the three history rows + the untracked plan amendment); NEXT the r394f qwen4 re-leg on THIS image — the churn-cell gate (pass 1 store → CHURN until native-GPU-prefix eviction → pass 2 local hit 0, external full, THE LOAD FIRES; the seed guard now reads the parked register sum) + the score-level identity contract (the pass-2 record CARRIES the KNOWN ANSWER 1400; the r394e pass-1 native record already carries it) + the STOREWORKER gate read post-churn + the mixed-source arm + the LCM assertion + the four re-derived census forms 11/31/11 + the LMCINIT gate + the align-mode assert on the champion env posture unchanged (the r370-established fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba align + the r386 graph posture), then the per-lane LMC matrix (the MX menu: fp8/mxfp8/mxfp4/mxk8v4 — the r405+r407 fixes dtype-general so every lane inherits them), then the dense qwen3.8 churn-cell load proof (the zero-ring expectation), then the NEW gemma LMC leg (the excluded-layer register census + the gemma skin law), then the multimodal + compile-lane rungs, P7.8 the faces battery, P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase) (r408) (2026-12-10)

## P7.7 r394e+r407 — **THE LOAD FIRED** (the first actual LMC retrieval on any lane — the r394d death class CLOSED) and the SEVENTH first-execution defect located live one site past the r405 fix — the qwen4 churn-cell re-leg on the p74o CONVERGED image banked HONEST RED (GATE_FAIL=3, every one the death cascade) and THE R407 FIX WRITTEN + PROBE-PROVEN GREEN ×19 (the consumer-end no-eighth-site proof included), banks `results/2026-12-10-p77-r394e-lmc-releg/` (298 SUMS members; the as-run runner `r394e_lmc_releg_p74o.sh` md5 `929a8cafeadf0ab31ba03730e49fb42c` tracked — the count-asserted derivation from the r394d runner, every gate byte-identical, only the image identity + the pins + the story header moved) + `results/2026-12-10-p77-r407-seed-expect/` (4 SUMS members: VERDICT + the full one-site diff + the probe + its as-run output): **THE HEADLINE** — `R394E_A_CHURNLOAD_OK` (THE LOAD FIRED ×2 TP ranks at 13:49:47Z: "LMCache load event: req=cmpl-... attn=12672 idx=12672 extras=0 tokens") — the churn cell's non-vacuity gate GREEN: the full path ran end-to-end for the FIRST time on any lane (register → store ×32 [the 232-refusal era closed] → the joint prefix lookup authorizing a retrieval for the first time → the retrieve → the r405 byte-view idx-pool write — **the banked r394d `NotImplementedError: "index_copy_xpu" not implemented for 'Float8_e4m3fn'` did NOT fire; the write landed** → the load events on both ranks with `R394E_A_LOADEQ_OK` idx == attn on every fired load + `R394E_A_LOADVACUITY_OK` zero loads through the whole native phase — the instrument honest), **THE SEVENTH DEFECT** one second later: both TP workers died at the kit's `vllm_v1_adapter.py:3614` with `RuntimeError: Mamba seed size 17399808 != expected 17776640` — the r394c sizing class one site deeper, on the RETRIEVE path: the store side seeds by the r402 register-measured per-layer TRUE sum (30 GDN × 573,440 + the PLE 196,608 = 17,399,808 B/chunk, proven live this leg by `R394E_A_R402CENSUS_OK` ×2 + `R394E_A_SEEDMIS_QUIET` — the fifth fix LIVE-PASSED a second consecutive leg), but the load-side expected-seed derivation still used the LEGACY uniform product `psb × L` = 573,440 × 31 = 17,776,640 — the PLE page delta 376,832 B made every loaded seed look undersized and the r31 fork-delta guard (undersized = hard error, the fail-loud design doing exactly its work) killed both workers — a defect that could not surface before the five register fixes and the r405 write stood in front of it; **THE THREE FAILs every one the death cascade**: CHURNSCORE (the pass-2 record is the EMPTY 500 body of the just-died engine — the KNOWN ANSWER 1400 IS present in the pass-1 native record, the r394d 512-cap fix held; the loaded side never got to run), MIX1 (the probes hit the dead engine, m1/m2 honestly NA), TRACEBACK (6, zero unexpected classes); **CELL A'S GREEN DELIVERABLES**: `R394E_A_BOOT_OK` health-200 13:38:01Z (~14 min, the fastest boot of the chain) on the champion posture verbatim (the r370-established fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba align asserted by `R394E_A_ALIGNMODE_OK` + MTP k=3 index-share + the r386 FULL_DECODE_ONLY graph posture ×4 + W13B armed ×2), the full census set ×2 (11/31/11 re-derived), the r398/r400 fail-loud sets QUIET + `R394E_A_POOLVIEW_OK` (the r394b death site) + `R394E_A_OLDSTRIDE_GONE` + `R394E_A_DENSEFALLBACK_GONE` + 12 `_QUIET`/`_GONE` gates, the battery + warm-rehit BYTE-IDENTICAL, `R394E_A_ACCEPT_OK` IN the r383 band (lines=10 mean 2.56 pos1 0.7670 avg 51.9%), `R394E_A_CHURNSTORE_OK` ×32 + `R394E_A_STOREWORKER_OK` ×2 (read POST-churn per the r394c timing lesson, green first-try), the churn arithmetic cum=402,566 vs pool 316,888 (target 396,110 = pool×5/4, the eviction margin MET); **CELL B the LMC-off control GREEN end-to-end** (`R394E_B_BOOT_OK` 14:03:23Z + pool 323,205 the r386 record EXACTLY — the invariant now SEVEN generations + `R394E_B_ACCEPT_OK` mean 2.48 pos1 0.7590 in band + the LMC-absence proof set + `R394E_B_ENV_OK` 4 processes ZERO `LMCACHE_*` lines + zero kernel faults, oom 0 — cell A's death LMC-load-specific); **THE A/B RECORD**: the 3-prompt battery BYTE-IDENTICAL across LMC-on and LMC-off + `ab_pool_delta = -6,317` EXACTLY the r388 record — the LMC memory-cost invariant stable across FOUR image generations; **THE R407 FIX** (+25/−1, ONE site + one comment block, the kit 5,335 → 5,359 lines / 257,713 B, md5 `7454b6392fc3825c4317a7a6e44d6d2b`, the full diff read end-to-end before banking — the r389/r390 law): the load-side expected seed size now reads the SAME register-time sum the store side parked on the connector (`seed_page_bytes_sum`, the r402 attribute) with the legacy product kept as the exact fallback — the r402 exception-path law (the measurement never ran → the exact legacy semantics) + byte-identity on every uniform pool (the sum EQUALS the product there — every dense-GDN lane, the r402 byte-preservation law); the r31 guard pair untouched (undersized still raises, oversized still takes the ceil-pad slice) — only the SIZING TERM moved; **THE PROBE R407_PROBE_GREEN ×19** (pure host arithmetic against the REAL committed kit bytes — there is no kernel in this class; the load events firing in the banked log are the proof): SITE ×6 (the r407 comment exactly once + the defensive nested getattr + the legacy product surviving exactly once as the fallback + the bare legacy assignment GONE + the guard pair intact) + AS_BANKED (the banked raise reproduced on-command: 17,399,808 < 17,776,640, the delta exactly the PLE page delta) + FIXED_EXPECT (the parked sum → the guard passes, ==, no slice) + FALLBACK ×3 (no-connector/None/0 → every shape the exact legacy product) + UNIFORM (858,112 × 48: the sum == the product == 41,189,376 — a no-op on every dense lane) + **CONSUMER (the no-eighth-site proof, probed not assumed: `_lmc_seed_write`'s per-layer `pg.numel()` slicing — the twin of `_lmc_snap_boundary`'s own collection — consumes exactly 17,399,808 on the qwen4 page vector; no short slice, no over-read)** + GUARD_SEMANTICS ×2; gates ALL GREEN locally (py_compile OK, ruff the finding set byte-identical to the banked HEAD baseline 12/12 ZERO-NEW, CR-byte 0); hygiene — the EXIT-trap W14 restore GREEN rc=0 14:10:14Z (health-200 + identity verified post-leg, the rig left on the incumbent, no arc container running, no foreign container touched), the bank born-redacted 45 occurrences in TWO classes (the main-LAN form ×24 → `<rig-addr>` + the docker-network host form ×21 → `<rig-addr2>` — both forms enumerated BEFORE the pull this time; byte-exact binary-mode, full-bank residue 0 for BOTH forms, `results/REDACTION-2026-12-10-p77-r394e.md` describe-only), the leg tarball + the runner md5-verified rig-side in SEPARATE ssh calls (the ssh-ship-race law), the banked `*.log` members `git add -f`'d; **THE REGISTER→LOAD CHAIN, now SEVEN**: r388 (walk, r389) → r392 (element_size, r393) → r394 (pool view, r398) → r394b (stride, r400) → r394c (obj row, r402 — passed live twice) → r394d (the fp8 pool write, r405 — **passed live this leg: the load events fired**) → **r394e (the load-side seed expectation, r407)** — each defect one site deeper; **NEXT** the p74p CONVERGED image build carrying the r407 kit (the improvement-convergence law: a re-leg on p74o dies at this guard — the banked traceback the proof), then the r394f re-leg where THE LOAD FIRES and the pass-2 record CARRIES 1400 (the score-level identity contract) + the mixed-source arm + every r394e gate, then the per-lane LMC matrix per the widened directive (the MX menu: fp8/mxfp8/mxfp4/mxk8v4 — the r405+r407 fixes dtype-general so every lane inherits them), then the dense qwen3.8 churn-cell load proof (the zero-ring expectation), then the NEW gemma LMC leg (the excluded-layer census + the gemma skin law), then the multimodal + compile-lane rungs, P7.8 the faces battery, P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase) (r394e/r407) (2026-12-10)

## P7.7 r406 — the p74o CONVERGED image build GREEN ON THE FIRST ATTEMPT (the fourth consecutive: r399, r401, r403, r406) — the validation image carrying the r405 load-path byte-view kit (the improvement-convergence law: the r394d leg PROVED a re-leg on p74n dies at the idx-tier pool write — the banked `index_copy_xpu` traceback is the proof), bank `results/2026-12-10-p77-r406-p74o-build/` (5 SUMS members: VERDICT + the as-run build log + the derivation records [the four as-run local proof blocks, identity-scrubbed at file-write time] + the as-run tool pair first-ever tracked): `vllm-arc:v0.30.0-b70-p74o` = p74n + the 1-file lmcint kit overlay of the `6281109a` content commit (PR #388 — the r405 fix, the ONLY `vllm_gaudi` bytes that differ from the p74n content commit `9e0cbbe1`; installed kit md5 `ecddffc9`, 5,335 lines); manifest `p74o_fork_sha=6281109a` + `p74o_built_by=r406` + parent p74n `9e0cbbe1` + grandparent p74m `9f644424` + great-grandparent p74l `50c4f075` (R406_DONE 2026-12-10T08:04:14Z) — WORKING CANDIDATE, not a certificate (law 11, the WIDENED all-models precondition stands); THE NEEDLE SET DERIVED NOT ASSERTED against the actual `6281109a` bytes (the r397 law): 152 positive forms (143 carried from the r403 set at IDENTICAL counts — the r406 derivation proved carried=143 changed=0 vanished=0 — + 9 new r405 forms) + 15 stale forms GONE (3 p74j-era + 3 p74k-era + 4 p74l-era + 3 p74m-era + **2 p74n-era — the exact r394d death lines: the dtype-viewed rows chain tail + the dtype-typed pool write**), the stale-image refusal arithmetic derived (p74n bytes fail 9 missing + 2 stale-present; p74m bytes fail 34 missing + 5 stale-present), the tool-pair consistency gate GREEN (the 152+15 needle lines byte-identical across the ship + build tools), and the local embedded-assert dry-run ran the build tool's in-image assert VERBATIM (extracted from the heredoc, only the two path constants re-pointed at a materialized `git archive 6281109a` tree) — sections 1-5 against the REAL committed bytes BEFORE any rig contact: BYTES + INHERITED (the 8 kit md5s) + KIT_FORM (167 forms, 15 stale GONE) + AST + R398_ORDER + R400_ORDER + R402_ORDER + **the NEW R405_ORDER** + PYCOMPILE all green locally — THE REASON the rig build passed on the FIRST attempt; THE RIG-SIDE SEQUENCE all gates green, as-run log banked: ship (`R406_DELTA_OK` exactly 1 `vllm_gaudi` file, the 8 inherited kit files byte-unchanged hard-gated + `R406_PIN_KIT_OK` the CONVERGED set, 152 forms at expected counts, the 15 stale forms GONE + `R406_SERVE_FORM_OK` the rig's serve vehicle VERIFIED IN PLACE, the r386 build `c02fa7a2`, never re-shipped + the tarball `p74o_delta_r406.tar` md5 `72526196dd82277fa89f8b6947cbc2a0` cut from the COMMITTED bytes via `git archive`, md5-verified rig-side in SEPARATE ssh calls — the ssh-ship-race law) → build (`R406_STAGE_OK` → base refuses green, p74n on `9e0cbbe1`, built by r403 → `R406_CONTEXT_OK` 1 file extracted = the r405 kit md5, the 152+15 preflight on the EXTRACTED bytes → docker build with all FIFTEEN in-image assert markers on the image's OWN installed bytes: P74O_BYTES/INHERITED/KIT_FORM/AST/R398_ORDER/R400_ORDER/R402_ORDER/**R405_ORDER** [the sixth-defect comment before the byte rows deriv before the byte-view write]/PYCOMPILE/ITEMSIZE the r393 law re-proven on this image/REGISTRATION/ADAPTER/IMPORT the ENGINE path src-override finder first/IDXDTYPE the r372 resolver/IMAGE_ASSERTS → `R406_P74O_BUILT` 2026-12-10T08:04:11Z → manifest tail + fork_sha + installed-kit md5 verified → `R406_IMAGE_OK` → `R406_DONE`); hygiene: NO container stopped or started (docker build only; W14 health 200 before AND after the leg), the build log born-CLEAN (zero rig-address/credential/username hits — NO redaction pass owed, residue stable 585) and LF-pure (md5 `01e2b48f` verified BOTH sides in SEPARATE ssh calls), the banked `*.log` member `git add -f`'d; the bankchain fixed point GREEN (r342 +1 the bank manifest pin at 299 SUMS files [10896 lines verified, 299 manifests / 211 complete, 585 residue files / 24 working dirs] + the r346/r347/r348 re-freezes after this docs pass) with all standing gates green; **NEXT** the r394e qwen4 re-leg on THIS image — the churn-cell gate with **THE LOAD FIRES** (the first actual LMC retrieval on any lane; the load path's write now byte-view-routed for every dtype) + the score-level identity contract (the native record carries the KNOWN ANSWER 1400; the byte comparison banked per the twice-confirmed not-bit-exact law) + the STOREWORKER gate read post-churn + the mixed-source arm + the LCM assertion + the four re-derived census forms 11/31/11 + the LMCINIT gate + the align-mode assert on the champion env posture unchanged (the r370-established fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba align + the r386 graph posture), then the per-lane LMC matrix (the MX menu: the fix dtype-general so every lane inherits it), then the dense qwen3.8 churn-cell load proof (the zero-ring expectation), then the NEW gemma LMC leg (the excluded-layer census + the gemma skin law), then the multimodal + compile-lane rungs, P7.8 the faces battery, P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase) (r406) (2026-12-10)

## P7.7 r394d+r405 — the qwen4 churn-cell re-leg on the p74n CONVERGED image ran to an HONEST RED at the SIXTH first-execution defect (the load-path fp8 pool write — the terminal class, the LOAD path's first runtime execution on any lane) and THE R405 FIX WRITTEN + PROBE-PROVEN XPU-LIVE — **THE FIFTH FIX PASSED LIVE (the mamba tier stored for the first time: 32 store events, zero refusals, the 232-refusal era closed) and the widened probe + the score-level contract both worked exactly as designed**, banks `results/2026-12-09-p77-r394d-lmc-releg/` (299 SUMS members; the as-run runner md5 `09fdb8df` first-ever tracked) + `results/2026-12-09-p77-r405-byte-view/` (4 SUMS members: VERDICT + the full one-site diff + the probe + its as-run output): **THE SIXTH DEFECT** — the first AUTHORIZED external lookup of any lane (the mamba CPU tier populated for the first time under the r402 fix → the joint prefix lookup authorized a retrieval for the first time) ran the load path's first runtime execution, and both TP workers died 22:31:34Z at the kit's `vllm_v1_adapter.py:1457` with `NotImplementedError: "index_copy_xpu" not implemented for 'Float8_e4m3fn'` — the fp8-typed idx pool under the r372 champion idx posture; the main-attn tier is uint8-typed (kv_dtype=torch.uint8) and the mamba tier rides the seed path, which is why ONLY the idx tier died; the store side gathers OUT of the pool (index_select reads work on any dtype), only the load-side write hit the missing torch-XPU kernel — a defect that could not surface before r394d because the register chain (five defects) and the empty-tier era stood in front of it; **CELL A'S GREEN DELIVERABLES, the deepest ever**: `R394D_A_BOOT_OK` health-200 22:19:55Z + identity, **THE FIFTH FIX LIVE ×2 TP RANKS** (`R394D_A_R402CENSUS_OK` — the register-time per-layer measurement fired: "arc r402 seed sizing: 31 mamba layers, per-chunk true page sum 17399808 B", obj row 15,432 → 15,104 B/token + `R394D_A_SEEDMIS_QUIET` — ZERO seed-size mismatches + lockstep_skip 0 banked), **THE MAMBA TIER STORED FOR THE FIRST TIME** (`R394D_A_CHURNSTORE_OK` ×32 store events through the lag-path capture + the mamba→idx→attn flush replay), `R394D_A_POOL_OK` 316,888 the six-generation record, the full census set + the r400 pool-view window + every fail-loud set QUIET + **`R394D_A_ALIGNMODE_OK`** (the new audit-law assert: `'mamba_cache_mode': 'align'` in the args echo), the battery + warm-rehit byte-identical, **`R394D_A_ACCEPT_OK` IN the r383 band** (lines=10 accepted=29 mean 2.61 pos1 0.778 — the 24-prompt acceptance widener held), **THE WIDENED PROBE WORKED EXACTLY AS DESIGNED** (the pass-1 native record COMPLETED: 172 tokens, the KNOWN ANSWER 1400 present — the r394c record was cut mid-reasoning at max_tokens 64 before the answer; the 512 cap fixed the instrument), `R394D_A_LOADVACUITY_OK` (zero load events through the whole native phase — battery + warm-rehit + the entire 402,566-token churn), `R394D_A_STOREWORKER_OK` ×2 (the read re-pointed POST-CHURN per the r394c timing lesson: green first-try), `R394D_A_LOADEQ_OK` (every fired load event carries idx == attn — the lockstep invariant; the ONE load event that fired before the death carried the equality); **THE FOUR FAILs every one the sixth-defect death cascade**: CHURNLOAD (loads=0 — the engine died AT the first authorized load), CHURNSCORE (the LMC record is the empty 500 body), MIX1 (the probes hit the dead engine, m1/m2 NA), TRACEBACK (6 — every one the NotImplementedError class, zero unexpected); **THE ENGINE-DEATH CLASS IS NEW RELATIVE TO r394c** (which recomputed natively): r394d DIED — proof the load path was actually entered for the first time (the one load-event INFO line + the traceback's start_load_kv frames are the entry record); **CELL B the LMC-off control GREEN end-to-end** (`R394D_B_BOOT_OK` 22:45:11Z + pool 323,205 the r386 record EXACTLY + `R394D_B_ACCEPT_OK` mean 2.61 pos1 0.778 identical to cell A — the A/B axis is LMC ONLY + `R394D_B_ALIGNMODE_OK` + the full LMC-absence proof set + W13B + the graph-cell records + zero kernel faults, oom 0 — the image + the champion posture PROVEN, cell A's death LMC-load-specific); **THE R405 FIX** (one site, +19/−5, the kit 5,321 → 5,335 lines / md5 `ecddffc9`): the idx-tier `to_gpu` pool write now routes through the **uint8 BYTE VIEW** for every dtype — `row_bytes == width_elems × itemsize`, so the pool's byte view is shape-identical to the byte rows and the copy moves the same bytes; fp8 (itemsize 1, the r393 itemsize law) and bfloat16 (itemsize 2, the unset-lane idx posture) and every MX lane inherit the same route — **dtype-general by construction (the all-MX-and-fp8 directive: the LMC-green set spans ALL quant lanes, and this was exactly a dtype-lane defect)**; **THE PROBE R405_PROBE_ALL_GREEN as-run on the p74n image XPU-live** (the probe law — never assume a kernel): FP8_DTYPE_COPY_RAISES_AS_BANKED (the banked death reproduced on-command, the smallest possible reproduction) + UINT8_INDEX_COPY_XPU_OK (the kernel exists on torch 2.13.0+xpu, correct bytes, untouched rows zero) + FP8_VIEW_ROUTE_OK + BF16_VIEW_ROUTE_OK (the unset lane inherits the route) + KIT_SHAPE_PATH_OK (the EXACT kit data path row-for-row) + ITEMSIZE_LAW; **gates ALL GREEN locally** — py_compile OK, CR-byte 0, ruff the finding set byte-identical to the banked r402 HEAD baseline (1 E501, 5 F821, 1 F841, 1 SIM102, 2 SIM108, 2 UP031 — 12/12 ZERO-NEW), the full diff read end-to-end (the r389/r390 law: one functional site + one comment block, nothing else); hygiene — the EXIT-trap W14 restore GREEN (radiance-test Up, health-200 verified post-leg, the rig left on the incumbent, no arc container running, no foreign container touched), the bank born-redacted (17 occurrences in THREE classes: the oneCCL DP-group banner `mq_connect_ip` ×3 + the APIServer access-log client class at BOTH source addresses — the main-LAN form ×7 + the docker-network host form ×7, the second CAUGHT BY THE STAGED leak_sweep re-run after `git add -f` (the exact r394c lesson repeated: the assembler's single-form residue sweep missed it, the sweep is the arbiter); byte-exact binary-mode, full-bank residue 0 for BOTH forms, `results/REDACTION-2026-12-09-p77-r394d.md`), the as-run runner banked byte-identical + md5-verified rig-side in SEPARATE ssh calls (the ssh-ship-race law), the banked `*.log` members `git add -f`'d; **THE REGISTER→LOAD CHAIN, now six, the terminal class located**: r388 (walk, fixed r389) → r392 (dtype element_size, fixed r393) → r394 (pool view, fixed r398) → r394b (stride, fixed r400) → r394c (obj row sizing, fixed r402 — PASSED LIVE) → **r394d (the load-path fp8 pool write, fixed r405)** — each defect one site deeper, the load path now end-to-end exercised (register → store → lookup → retrieve → the pool write); **NEXT** the p74o CONVERGED image build carrying the r405 kit (the improvement-convergence law: a re-leg on p74n dies at this same write — the banked traceback is the proof), then the r394e re-leg with **THE LOAD FIRES** as the target (every r394d gate stays; the churn-cell arithmetic proven; the score-level contract proven — the native record carries 1400), then the per-lane LMC matrix per the widened directive (the MX menu: fp8/mxfp8/mxfp4/mxk8v4 — the fix is dtype-general so every lane inherits it), then the dense qwen3.8 load proof (the zero-ring expectation), then the NEW gemma LMC leg (the excluded-layer census + the gemma skin law), then P7.8 the faces battery, P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase) (r394d/r405) (2026-12-09)

## P7.7 r404 — the comprehensive LMCache best-practices audit GREEN (the owner research directive, run against the local READ-ONLY `lmcache-upstream` mirror: the era-matched `v0.5.6` tag + the current HEAD `nightly-8-gcf5f3930` canon + every usage guide/recipe/platform doc + the latest commit history) — the kit is best-practice ALIGNED at the era-matched release on every audited axis with SIX convergence confirmations, the CHURNIDENT law confirmed TWICE upstream, 0 canon violations, both era divergences dispositioned with reopen conditions, and FIVE binding consequences for the next legs, bank `results/2026-12-09-p77-r404-lmc-audit/` (VERDICT + EVIDENCE, 13 citation sections; the donor repo READ-ONLY per the fork-model law, the bank carries every quoted fragment with its path+tag pin): **THE ERA PIN** — the banked live boot logs prove the rig runs lmcache 0.5.6-NA on the v1 in-process path (`LMCacheEngineBuilder`, `xpu_connectors`, flat `kv_dtype`/`kv_shape`, `kv_layer_groups_manager=None`) and the v0.5.6 tag carries the kit's ENTIRE import surface while HEAD restructured past it (the `inprocess/` move, #5979); **THE ARCHITECTURE MAP** — upstream wires ALL hybrid/mamba machinery into the MP path (`kv_cache_groups.py` + `kv_layer_groups.py` + the MP connector); the era-matched v1 sibling (`vllm_v1_adapter.py` at v0.5.6, 1,945 lines) has ZERO mamba/hybrid support — the fork's 5,321-line kit is a fork-side EXTENSION of the path upstream had not yet extended (the first hybrid/mamba implementation on the v1 in-process path, consistent with the first-Intel-GPU quality-bar directive); **THE FIVE-DEFECT CONVERGENCE TABLE** — every first-execution register defect maps to a law the upstream canon encodes structurally: the wrapper-blind walk ↔ `_resolve_per_layer_recurrent`'s per-layer `kv_cache_specs` walk; the whole-storage pool view ↔ "block IDs are only meaningful within one group"; the page-row stride ↔ per-group `slots_per_block` "detected from the registered tensors"; the mamba obj row sizing ↔ the design doc's core principle "Derived from real tensors — never the API contract" — the five-defect chain was the migration cost of converging a spec-derived implementation to the tensor-derived canon, now law-for-law aligned; **THE r402 SEED-SUM CONVERGENCE** — upstream's object-group machinery (object groups = one stored memory object; kernel groups split by `KernelGroupIdentity`, bucketed by `(recurrent, sw_chunks)`) computes on qwen4 EXACTLY the r402 seed: 30 GDN × 573,440 + PLE 196,608 = 17,399,808 B/chunk — the fork's per-layer-seed design is STORAGE-EQUIVALENT to upstream's multi-kernel-group-object design; **SIXTH CONVERGENCE, THE STRONGEST — upstream #7215 (Dec 7) "[Fix][MP] Store detached Mamba checkpoints at full-chunk boundaries"**: upstream independently re-derived the fork's p41c exact-boundary law (`boundary % chunk == 0`, the mid-chunk stale-page refusal) six weeks after the fork's r31 probe — their fix PINS the checkpoint blocks (`pool.touch`, a pin window where eviction can race preemption); the fork's D2H-FREEZE registry has NO window at all — same law, the fork's mechanism the stronger form; **THE CHURNIDENT LAW CONFIRMED TWICE UPSTREAM** — (1) the canon Caveat: "Generation is not bit-exact between a cached and a fresh run: GDN backends do not support vLLM's batch-invariant mode. Validate with a score-level comparison, not a token-level diff"; (2) **upstream's own XPU CI lane #7186 (Dec 8, the day before this audit): "On XPU, full and cached prefill can choose different greedy tokens. RR_COMPARE_COMPLETIONS: 0"** — upstream disabled completion comparison on the SAME hardware class for exactly the phenomenon the r394c leg located, validating KV retrieval by accounting instead — the same call the r394d runner consequence makes; **THE ENV-KNOB CANON** — every live knob resolves (`LMCACHE_LOCAL_CPU`/`CHUNK_SIZE`/`MAX_LOCAL_CPU_SIZE`/`LOG_LEVEL` → the v0.5.6 `_CONFIG_DEFINITIONS` fields; `FORCE_SKIP_SAVE` byte-identical to the upstream adapter line; the 1024→1152 chunk clamp IS the upstream chunk-negotiation law: "the connector resolves the smallest multiple of N that is at least that value"); **THE MAMBA ENGINE-SIDE ALIGNMENT** (the addendum) — the fork's transfer stack is anchored on the LIVE vLLM 0.30 execution path: the r31 probe banked 0 calls on the dead `preprocess_mamba` carry branch vs every-step firing on the V2-path `MambaHybridModelState.preprocess_state` the p41c glue wraps (the null-table law, the exact-boundary freeze, the `core_patch` align-mode repair, the p41b HMA-refusal cure); **THE LATEST-UPSTREAM CENSUS** (the addendum) — #7227 (register the QSA indexer + quantized MHA scale buffers, the fork's idx-tier + descale-records class), #7155 (the old import paths kept alive for vLLM's in-tree connector), the Rust raw-block phases 0-1a (the future transfer substrate, watch at the next pin bump), 13 validated hybrid recipes at HEAD (NO Qwen4-35B-A3B recipe anywhere — the fork's lane remains the first implementation; upstream's Flash-Next recipe marks MTP+LMCache "not yet validated" — the fork's banked r394c ACCEPT-green record is AHEAD of upstream validation on that combination); **THE GEMMA-LEG INPUT** — the gemma4 recipe validates 31B (TP2) incl. MTP assistant checkpoints; cross-layer KV sharing is an E4B trait but the register-walk law is binding: sharing layers are EXCLUDED (no separate pool view; upstream: "placing them in a group would ... corrupt the per-group block-id counts") + heterogeneous block sizes (sliding 32 / full 16) are first-class; **THE QWEN3.8 SCRATCH-RING LAW** — the QSA compressor ring (`CircularBufferSpec`) "is marked non-prefix-cacheable by vLLM and is skipped by LMCache end to end ... shows up as a 0 entry in group_tokens_per_block, which is expected" — the dense-lane load proof must expect ZERO ring traffic; **THE XPU PLATFORM MAP** — upstream's XPU support is MP-path only (SYCL storage-IPC + `torch.xpu.Event` + `pidfd_getfd`/`PR_SET_PTRACER` preconditions, opt-in fail-closed) — the fork's v1 in-process path needs NONE of that surface (a recorded counterweight against the MP migration); **THE UPDATE-TO-LATEST EVALUATION** (the owner option) — measured against the tags: v0.5.7 already REMOVES `xpu_connectors` + the v1 adapter, v0.5.9/v0.6.0rc1 remove the whole v1 in-process path — "update to latest" = a full kit port onto the MP architecture (new server process + EngineGroupInfo contract + the XPU-IPC surface + re-deriving all five banked fixes against the MP registration), and the audit answers the directive's premise: NOTHING currently broken would be fixed by the update (the kit at 0.5.6 already implements the current canon's laws; the load path is one register fix away on the built p74n candidate) — disposition recorded: STAY at 0.5.6 through the P7.9 certification cycle, revisit the MP migration as its OWN post-cert rung under the three reopen conditions; **THE FIVE BINDING CONSEQUENCES** for the next legs: (1) the r394d identity gate rides the native-vs-native control pair + score-level equality (byte-identity only where the native baseline is measured byte-stable — the SHORT battery), the upstream-blessed `hma_lm_eval` pattern; (2) the mamba retrieve expects the LAST-MATCHED-BLOCK page per chunk boundary ("a restore consumes only the last matched block's page"); (3) the runner asserts `--mamba-cache-mode align` in the args echo (GDN does not support `all`; upstream rejects `none`); (4) the gemma register census gates NO pool_view count above the cache-owning groups (the block-id corruption class) + the excluded-layer law; (5) the dense qwen3.8 load proof expects ZERO ring traffic (the `0` in `group_tokens_per_block` is the expected marker); gates: the r342 fixed point at 296 SUMS files / residue stable 584, the bank born-LF + identity-scrubbed (zero donor-tree content copied beyond quoted fragments, every fragment path+tag-pinned); NEXT the r394d qwen4 re-leg on p74n — the churn-cell gate with THE LOAD FIRES (the first actual LMC retrieval on any lane, the mamba tier now stores under the r402 fix) + the audit's consequences wired (the native-vs-native identity control pair [the CHURNIDENT lesson, now twice-upstream-confirmed] + the STOREWORKER gate read re-pointed post-battery + the acceptance battery widened on a B_ACCEPT recurrence + the NEW mixed-source arm + the LCM assertion + the four re-derived census forms 11/31/11 + the LMCINIT gate + the align-mode assert) + the acceptance windows in the r383 band on the champion env posture unchanged (the r370-established fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba align + the r386 graph posture), then the dense qwen3.8 churn-cell load proof (the scratch-ring no-traffic expectation), then the NEW gemma LMC leg (the excluded-layer register census + the gemma skin law), then the multimodal + compile-lane rungs, P7.8 the faces battery, P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase) (r404) (2026-12-09)

## P7.7 r403 — the p74n CONVERGED image build GREEN ON THE FIRST ATTEMPT — the validation image carrying the r402 per-layer seed-sizing kit (the improvement-convergence law: the r394c leg PROVED a re-leg on p74m dies at the mamba store guard, 232 refusals banked) + the byte-truth figure corrections banked — the third consecutive one-attempt build (r399, r401, r403), banks `results/2026-12-09-p77-r403-p74n-build/` (5 SUMS members: VERDICT + the as-run build log + the derivation records [five as-run local proof blocks: A the needle derivation, B the tool-pair consistency gate, C the embedded-assert dry-run with the lone-comma catch, D the byte-truth figure re-derivation, E the correction-site census] + the as-run tool pair, first-ever tracked): `vllm-arc:v0.30.0-b70-p74n` = p74m + the 1-file lmcint kit overlay of the `9e0cbbe1` content commit (PR #385, the ONLY `vllm_gaudi` bytes that differ from the p74m content commit `9f644424`; installed kit md5 `0365d6e4`, 5,321 lines / 255,284 B; manifest `p74n_fork_sha=9e0cbbe1` + `p74n_built_by=r403` + parent p74m `9f644424` + grandparent p74l `50c4f075` + great-grandparent p74k `3d367f82`, R403_DONE 2026-12-09T12:04:28Z) — WORKING CANDIDATE, not a certificate (law 11, the WIDENED all-models precondition stands); THE NEEDLE SET DERIVED NOT ASSERTED against the actual `9e0cbbe1` bytes — 143 positive forms (118 carried from the r401 set at IDENTICAL counts + 25 new r402 bash forms: 23 single-line probe forms + 2 bash-literal tails standing in for the probe's python-newline exception-wipe pair, the bash-literal newline law) + 13 stale forms GONE (3 p74j-era + 3 p74k-era + 4 p74l-era + 3 p74m-era; the 4th p74m-era GONE needle, the old multi-line row head, SUBSUMED by the `-layer_page_bytes` operand form) = 156 needles, the stale-image refusal arithmetic derived (p74m bytes fail 25 missing + 3 stale-present; p74l bytes fail 40 missing + 7 stale-present), the tool-pair consistency gate GREEN (the 143+13 needle lines byte-identical across the ship + build tools; the GONE() function bodies differ BY DESIGN — the needle DATA never diverges), and the embedded-assert LOCAL DRY-RUN sections 1-5 against the REAL committed bytes BEFORE any rig contact (BYTES + INHERITED the 8 kit md5s + KIT_FORM 156 forms + AST + R398_ORDER + R400_ORDER + the NEW R402_ORDER + PYCOMPILE; the local overlay.md5 regenerated in the rig's two-space text-mode form) — **the dry-run CAUGHT a lone-comma SyntaxError in the FORMS/GONE insert joins — a defect `bash -n` cannot see, the exact class the law exists for — fixed in the generator and re-proven before any ship: THE REASON the rig build passed on the FIRST attempt** (an AST-parse proves syntax, never semantics — the r397/r399/r401 law); THE BUILD: `R403_STAGE_OK` → base refuses green (p74m on `9f644424`, built by r401) → `R403_CONTEXT_OK` (1 file extracted = the r402 kit md5; the 143+13 preflight on the EXTRACTED bytes) → docker build with all FOURTEEN in-image assert markers on the image's OWN installed bytes (P74N_BYTES/INHERITED/KIT_FORM 156 forms 13 GONE/AST the connector's 8 methods + the module-level engine builders + the walk isinstance LINE order wrapper-FIRST/R398_ORDER/R400_ORDER/the NEW R402_ORDER [the get_shape law comment before the sum read; the canary before the r31 tolerance guard; the register comment before the measurement before the row derivs before the connector field set before the row block before the census log; the census before the r400 regions code]/PYCOMPILE/ITEMSIZE the r393 law re-proven on this image/REGISTRATION/ADAPTER/IMPORT the ENGINE path src-override finder first/IDXDTYPE the r372 resolver/IMAGE_ASSERTS) → `R403_P74N_BUILT` 2026-12-09T12:04:26Z → manifest tail + fork_sha + installed-kit md5 verified → `R403_IMAGE_OK` → `R403_DONE`; **THE BYTE-TRUTH FIGURE CORRECTIONS banked with this PR** — the landed r394c/r402 records claimed +116/−24 and 5,230 → 5,322 lines, header-inclusive diff counts recorded before a final logger-rewrap edit and never re-derived; re-derived at r403 against the committed `9e0cbbe1` bytes (numstat + wc + md5): **+115/−24, 5,230 → 5,321 lines / 255,284 B**; the prior banks are immutable, the corrections land forward in the five tracked docs (the two canonical narrative sites — this file + STATUS-arc — carry the full correction clause; the three history tables carry the corrected figures), the post-edit sweeps green (zero residual `+116/−24`/`5,322` sites outside `results/`, validate_docs 0/0 across 29 fork docs, the awk per-row cell census uniform — MIGRATION/TESTING 3, STATUS 4); hygiene — NO container stopped or started (docker build only; W14 health 200 before AND after the leg), the build log born-CLEAN (zero rig-address/credential/username hits, NO redaction pass owed — residue stable 584, no new REDACTION note), the build log md5 `452e7184` verified BOTH sides in SEPARATE ssh calls, the tarball `p74n_delta_r403.tar` md5 `46034124` cut from the COMMITTED bytes via `git archive` (the r300 content-pin law), the ship tool's `R403_SERVE_FORM_OK` (the rig's serve vehicle VERIFIED IN PLACE, the r386 build `c02fa7a2`, never re-shipped) + the build runner md5-verified rig-side in SEPARATE ssh calls (the ssh-ship-race law); **the bankchain fixed point** — r342 +1 the bank manifest pin at 295 SUMS files (10586 lines verified, 295 manifests pinned / 207 complete) / residue stable 584 / 24 working dirs, r346/r347/r348 re-frozen after this docs pass; all docs re-told (this section + the STATUS-arc record + the new NEXT + the README/TESTING evidence totals + the three history rows + the untracked plan amendment); **NEXT** the r394d qwen4 re-leg on THIS image — the churn-cell gate with **THE LOAD FIRES** (pass 1 store → CHURN until native-GPU-prefix eviction → pass 2 local hit 0, external full — the first actual LMC retrieval on any lane, the mamba tier now stores under the r402 fix) + the native-vs-native identity control pair (the CHURNIDENT lesson: an identity gate can only claim corruption against a measured native divergence baseline) + the STOREWORKER gate read re-pointed post-battery (the lazy-worker timing lesson) + the acceptance battery widened on a B_ACCEPT recurrence (the small-sample lesson) + the NEW mixed-source arm (local hit at depth X + a deeper external tail, MTP-enabled retrieve the sharpest probe, completion_tokens == max_tokens the salad discriminator) + the LCM assertion + the four re-derived census forms 11/31/11 + the LMCINIT gate + the acceptance windows in the r383 band (the r384 determinism law) on the champion env posture unchanged (the r370-established fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba align + the r386 graph posture), then the dense qwen3.8 churn-cell load proof, then the NEW gemma LMC leg (first-ever ARC_LMC=1 boot under the fixed kit + the gemma skin law), then the multimodal + compile-lane rungs, P7.8 the faces battery, P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase) (r403) (2026-12-09)

## P7.7 r394c+r402 — the P7.7b qwen4 CHURN-CELL RE-LEG on the p74m CONVERGED image ran to an HONEST RED at the FIFTH first-execution register defect (the mamba MemoryObj row sizing) and THE R402 FIX WRITTEN (the per-layer seed-sizing law) — **THE FIRST FULLY-BOOTED qwen4 LMC CELL EVER** (health-200 06:29Z, any image, any leg), the improvement-convergence law proven LIVE a third time (the p74m r400 kit PASSED the register chain the r394b leg died at — the strided pool-view LIVE-PROVEN ×2 TP ranks at the exact r394b death site ~3 min into boot — and the run located the next defect exactly where the fail-loud design put the instrument), the leg banked RED `GATE_FAIL=6` with every FAIL root-caused including a NEW native-under-churn nondeterminism class, and the defect root-caused EMPIRICALLY (the sizing arithmetic closed to the byte) with the fix authored + fully gated, banks `results/2026-12-09-p77-r394c-lmc-releg/` (273 SUMS members; the as-run runner `tools/ar/r394c_lmc_releg_p74m.sh` md5 `16d9f02e` banked byte-exact, first-ever tracked) + `results/2026-12-09-p77-r402-seed-sizing/` (5 SUMS members: VERDICT + the full 202-line `kit_r402.diff` + the structure probe + its as-run output + the sizing-arithmetic record): **THE REGISTER CHAIN, now FIVE** — r388 (the wrapper-blind walk, fixed r389) → r392 (the torch.dtype `element_size` death, fixed r393) → r394 (the whole-storage pool view on the HMA shared buffer, fixed r398) → r394b (the page-row stride, fixed r400 — **PASSED LIVE this leg**) → r394c (the mamba obj row sizing, fixed r402), each defect dying exactly ONE register site further; **CELL A'S GREEN DELIVERABLES, the firsts** — `R394C_A_BOOT_OK` health-200 at 06:29Z ~14 min into the launch (THE FIRST qwen4 LMC-on cell ever to reach health; identity OK; the 4-process environ census GREEN with the full `LMCACHE_*` chain present — ARC_LMC=1 reached the engine), `R394C_A_POOLVIEW_OK` ×2 (the r400 block-outermost strided-window path LIVE-PROVEN: `Mamba pool (arc r398 per-group regions): storage 2074963968 bytes, 4 groups, psb_padded 589824 (v136b page 573440), pages/group [301, 301, 301, 301], regions [(301,10,589824)×3 + (301,1,589824)]` — the byte-true geometry from the r400 layout probe reproduced live; the 4 walked regions dedup to 2 pool_views at the connector (3 byte-identical GDN views + the PLE singleton); LEGACYBRANCH_GONE; R398_QUIET + R400_QUIET + zero stride raises), the full census set live ×2 (`register_census` 11 attn tensors, hybrid mode attn=11 mamba=31, compressed idx layers 11, `QSA idx register: 11 tensors` — **the idx register site ran for the FIRST TIME** (r394b died one site before it)), `kv_tokens_cellA=316888` the LMC-on pool EXACTLY the r388/r392/r394/r394b record (FIVE generations), `R394C_A_LMCINSTALL_OK` (the LMCINIT binding form ×3 — the stale llm-scaler-era install-print FAIL class of r392/r394/r394b CLOSED), the v136b override line, the r396 fail-loud set QUIET, the r388 dense-fallback banner GONE, idx fp8 records ×2, the 15 GiB PLE tier ×2, spec+graph posture FULL ×4, `R394C_A_TEXTBATTERY_OK` + `R394C_A_WARMREHIT_OK` (the warm re-send BYTE-IDENTICAL to the cold generation), **`R394C_A_ACCEPT_OK` — IN the r383 band**: lines=3 mean_len=2.52 rates_n=3 accepted=132 drafted=261 avg_pct=50.6 pos1=0.8390 (band mean 2.45–2.67, pos1 0.818–0.884) — THE ACCEPTANCE GATE GREEN UNDER LMC, the MTP draft acceptance UNDISTURBED by the connector through the whole boot+register+third-cache-class path, `R394C_A_CHURNSTORE_OK` ×8 (the churn probe's prefix chunks STORED on the attn+idx tiers) + `R394C_A_LOADVACUITY_OK` (zero load events through the whole native phase — the instrument is not vacuous); **THE FIFTH DEFECT** — 232 tracebacks / 232 `Mamba engine store failed` / 232 mismatches (every mamba store attempt of the leg): `RuntimeError: Mamba store seed size mismatch: 17399808 vs obj 17777664 shape=(1,1,1152,15432) ... span=(0,1152) tpp=1152 psb=573440 L=31` — `MambaPageConnector.get_shape` sized the chunk object's row as `ceil(psb × L / tpp) = ceil(573,440 × 31 / 1152) = 15,432 B/token` (17,777,664 B) while the boundary seed is the per-LAYER true page sum `30 × 573,440 (GDN) + 196,608 (PLE) = 17,399,808 B/chunk` (15,104 B/token); the delta 377,856 = the PLE undercount 376,832 + the 1,024 B ceil slack — a delta the guard's `(end - start)` tolerance could never absorb; the uniform-page assumption is wrong on this pool BY CONSTRUCTION (GDN + PLE publish the IDENTICAL PADDED spec page 589,824 via the platform's max→pad→inject — the spec walk cannot see the PLE's true page — and the v136b override re-points psb to the GDN true page then multiplies it by ALL 31 layers); the kit's own consistency guard refused EVERY such store and the lockstep handler skipped the matching attn store ("skipping its attn store to keep the two engines consistent") — the lockstep law HELD, ZERO pool corruption, serving continued at full correctness on the native path (the A/B battery stayed byte-identical; the fail-loud design did exactly its work — this class would have been SILENT cross-page corruption under the C v136 floor form); the consequence chain, all recorded live: the mamba CPU tier EMPTY → the scheduler's joint prefix lookup could never authorize a retrieval → **the load never fired** (`R394C_A_CHURNLOAD` FAIL, load_events_after_pass2=0 against cum 402,566 > pool 316,888 — the eviction margin WAS MET, the external path never served) → the mixed arm vacuous (MIX m1/m2 NA); **THE CHURNIDENT FINDING — a NEW class, honestly recorded**: pass 2's completion diverged from pass 1's WITH loads=0 → pass 2 was a NATIVE temp-0 recompute of the same 8K probe (the payload byte-identical, the CHURN1/CHURN2 tags runner-side file labels the gate strips) → native temp-0 generation on the 8K probe class is NOT deterministic under churn (pass 1 answered with step-by-step reasoning, pass 2 with the direct `1400`); the r384 determinism law held for the SHORT battery only (byte-identical across cells AND the warm re-hit); the gate's "loaded rows corrupted the output" parenthetical DISCHARGED; RUNNER CONSEQUENCE: the identity comparison needs a native-vs-native control pair — an identity gate can only claim corruption against a measured native divergence baseline, never against byte-equality-to-pass-1; **the six FAILs, every one root-caused**: `R394C_A_STOREWORKER` a GATE-TIMING artifact (the worker starts LAZILY on the first store need; the banner fired 06:29:06 ×2 ranks AFTER the gate's post-boot_wait read — the gate form is correct, the r394d runner re-points the read post-battery), `R394C_A_TRACEBACK` (232 — the fifth defect's guarded refusals, zero unexpected classes), CHURNLOAD + `R394C_A_MIX1LOAD` (the empty-tier consequences), CHURNIDENT (the new class), and `R394C_B_ACCEPT` (cell B acceptance mean 2.27 / pos1 0.8000 against the floor 2.30/0.75 — a MARGINAL below-band reading on the CONTROL cell: drafted=45 over 3 rate lines vs cell A's 261, a 6x drafting-count difference with BYTE-IDENTICAL final outputs; a small-sample battery, the r394d runner widens it if this recurs; NOT an LMC defect — LMC is OFF on that cell); **CELL B the LMC-off control GREEN end-to-end** — pool 323,205 tokens EXACTLY the r386/r388/r392/r394/r394b invariant (FIVE generations), the knob-off identity at BOTH the log and process-env level (`B_LMC_ABSENT_OK` ×2, `B_ENV_OK` 4 processes / zero LMCACHE_* lines), the r386 spec+graph posture reproduced verbatim, B_TEXTBATTERY + B_WARMREHIT green, zero kernel faults, oom 0 — the image + the champion posture + the spec+graph lane PROVEN, cell A's defect LMC-specific; **the A/B record** (ab_compare.txt): the 3-prompt battery BYTE-IDENTICAL across LMC-on and LMC-off (the strongest neutrality signal), `ab_pool_delta=-6317` EXACTLY the r388 record (the A/B delta IS the LMC memory cost, stable across three image generations); **THE R402 FIX** (+115/−24, four sites, the kit adapter `vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py` 5,230 → 5,321 lines / 255,284 B — figures re-derived at r403 against the committed 9e0cbbe1 bytes; the original record's +116/5,322 were header-inclusive — the ONLY modified tracked file, the full 202-line diff read end-to-end before banking — the r389/r390 law): (1) the register-time measurement (the v136b site extended) — measure EVERY mamba layer's first-block true bytes, the register-time twin of `_lmc_snap_boundary`'s own page collection, so the object and the seed share sizing terms BY CONSTRUCTION, summed into `_seed_sum` with the per-layer census logged (`distinct pages [196608, 573440]` on qwen4); the exception path wipes the sum and falls to the exact legacy semantics; (2) `MambaPageConnector.get_shape` — the row is `ceil(seed_page_bytes_sum / tpp)` when the register walk measured it, the byte-identical legacy `ceil(psb × L / tpp)` until then; (3) the `metadata.kv_shape` re-point — fires when `_sum_bpt != _legacy_bpt` (qwen4: 15,432 → 15,104) OR the v136b dtype drift alone, every consumer re-pointed BEFORE any store/retrieve allocates; (4) the full-chunk drift canary in `batched_from_gpu` — a full-chunk seed whose size ≠ the register-time sum refuses loudly (a future layout drift can never ride the r31 tolerance guard's pad allowance into silent truncation); the scheduler-side mamba lookup `kv_shape` mirror UNCHANGED (the honest-risks note: the worker-metadata divergence from the scheduler mirror is the same class as the live-proven-green v136b dtype drift — never a hash participant at store time); **the dense-preservation proof on banked live numbers** (the r392 lesson): the r383 fp8 lane's row 24,906 BYTE-IDENTICAL both forms (sum == psb × L when the pool is uniform); the r31 CEIL law preserved (858112 × 48 = 896 × 45970 + 256 — floor drops the deepest layer's last 256 B, ceil row 897 keeps them); the sizing arithmetic closed: qwen4 seed 17,399,808 == the live seed, full-chunk obj numel == seed (dst==src, NO tolerance slack), per-chunk over-allocation 377,856 → 0; **gates ALL GREEN locally** — py_compile OK; CR-byte scan 0; ruff the HEAD baseline finding set byte-identical 12/12 ZERO-NEW (1 E501, 5 F821, 1 F841, 1 SIM102, 2 SIM108, 2 UP031 — same codes, same order, every shift a pure insertion offset); the r402 structure probe **R402_STRUCTURE_ALL_GREEN** (23 new r402 positive forms + 12 preserved backbone forms (v136b/r31/r400/r398/sched-mirror/guard) + 4 GONE p74m-era stale forms (the layer[0]-only measurement, the old row operand, the old zero-init, the old multi-line row head — the stale-kit discrimination) + 10 ordering chains — the p74n build's needle-set derivation input per the r397 derived-not-asserted law; the needle-correction lessons recorded: the store-guard text exists in BOTH the raise and the new comment so its pin count is 2, and the kv_shape `_sum_bpt,` line needed the logger rewrap to stay unique — byte-true needles against real bytes); hygiene — the EXIT-trap W14 restore GREEN rc=0 07:07:27Z (`W14_HEALTH_OK` + `W14_GEN_OK` a real generation; W14 was stopped by the leg — the leg owns host port 8000 — and restored; the rig left on the incumbent radiance-test, no arc container running, no foreign container touched), the bank born-redacted (31 occurrences, THREE classes: the oneCCL DP-group banner `mq_connect_ip` ×3 + the NEW APIServer HTTP access-log client class ×28 — the churn/mix phases' own curl probes recorded the rig host at BOTH its source addresses: the main LAN form ×14 → `<rig-addr>` + the docker-network host form ×14 → `<rig-addr2>`, the second form caught by the staged leak_sweep re-run and redacted in the same byte-exact binary-mode pass; full-bank residue 0 for BOTH address forms, `results/REDACTION-2026-12-09-p77-r394c.md`), the banked `*.log` members `git add -f`'d (the results-log convention), the leg tarball + as-run runner md5-verified rig-side in SEPARATE ssh calls (the ssh-ship-race law); **the bankchain fixed point** — r342 +2 the bank manifest pins at 294 SUMS files (10581 lines verified, 294 manifests pinned / 206 complete) + the residue pin at 584 residue files / 24 working dirs (the +1 the new REDACTION note), r346/r347/r348 re-frozen after this docs pass; all docs re-told (this section + the STATUS-arc record + the new NEXT + the README/TESTING evidence totals 376/347 + the three history rows + the untracked plan amendment); **NEXT** the p74n CONVERGED image build carrying the r402 kit (the improvement-convergence law: a re-leg on p74m dies at the mamba store guard — 232 refusals banked) with the needle set derived from the structure probe + the stale-kit discrimination proven against BOTH prior generations + the local embedded-assert dry-run against the real committed bytes (the r397/r399/r401 law: an AST-parse proves SYNTAX, never semantics), then the r394d re-leg on p74n — the churn-cell gate with **THE LOAD FIRES** (the first actual LMC retrieval on any lane — the mamba tier now stores) + the native-vs-native identity control (the CHURNIDENT lesson) + the STOREWORKER gate re-pointed post-battery (the timing lesson) + the acceptance battery widened if the B-cell marginal recurs (the B_ACCEPT lesson) + the mixed-source arm + the LCM assertion + the acceptance windows in the r383 band on the champion env posture unchanged (the r370-established fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba align + the r386 graph posture), then the dense qwen3.8 churn-cell load proof, then the NEW gemma LMC leg (first-ever ARC_LMC=1 boot under the fixed kit + the gemma skin law), then the multimodal + compile-lane rungs, P7.8 the faces battery, P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase) (r394c/r402) (2026-12-09)

## P7.7 r401 — the P7.7b p74m CONVERGED IMAGE BUILD GREEN ON THE FIRST ATTEMPT — the validation image carrying the r400 block-outermost stride-law kit (the improvement-convergence law: the r394b leg PROVED a re-leg on p74l dies at the r398 page-stride guard): `vllm-arc:v0.30.0-b70-p74m` = p74l + the 1-file lmcint kit overlay of the `9f644424` content commit (PR #383 — the r400 fix, the ONLY `vllm_gaudi` bytes that differ from the p74l content commit `50c4f075`; the delta gate hard-proved it: exactly 1 `vllm_gaudi` file, the 8 inherited kit files byte-unchanged), installed kit md5 `ee107df6fba88ec104a9370f94ea395c` (5230 lines), manifest `p74m_fork_sha=9f644424` / `p74m_built_by=r401` / parent p74l `50c4f075` / grandparent p74k `3d367f82` / great-grandparent p74j `12c3fd7c`, `R401_DONE 2026-12-09T03:02:58Z`, bank `results/2026-12-09-p77-r401-p74m-build/` (5 SUMS members: VERDICT + the born-clean as-run build log + the derivation records + the as-run tool pair, both r401 tools first-ever tracked this PR): **THE NEEDLE SET DERIVED, NOT ASSERTED (the r397 law)** — 118 positive forms (102 carried from the r399 set at identical counts + 1 r398 backbone anchor added from the r400 structure probe + 15 new r400 forms) + 10 stale forms GONE (3 p74j-era + 3 p74k-era + 4 p74l-era), with the stale-kit discrimination PROVEN against BOTH prior generations pre-ship (p74l fails 15 missing + 4 stale; p74k fails 62 missing + 3 stale — a p74j OR p74k OR p74l tarball fails the ship gate at `R401_PIN_KIT_OK` and the build at the staged preflight / the in-image census — the stale-image refusal), and the needle corrections recorded (the structure probe's wrong-prefix GONE form `the dense (B,L) page-grid law broke` matched NOTHING in ANY generation — the byte-true vanished r399 positive is `dense (B,L) page-grid law broke on group `; and a python real-newline needle `+ len(g_layers) * _g_psb` cannot transfer to a bash double-quoted need line — the no-newline form discriminates); **the tool-pair consistency gate GREEN** (the needle block byte-identical across the ship preflight + the build preflight + the in-image FORMS/GONE_FORMS + the generated blocks — 118 + 10 in each, same order, same forms, same counts); **the embedded-assert LOCAL DRY-RUN GREEN before shipping** (the r397 lesson applied — an AST-parse proves SYNTAX, never semantics: the build tool's in-image assert extracted VERBATIM from the heredoc, ONLY the two pathlib path constants re-pointed at a materialized `git archive 9f644424 -- vllm_gaudi/xpu/patches/` tree, sections 1-5 run against the REAL committed bytes — BYTES + INHERITED the 8 kit md5s + KIT_FORM 128 forms + AST + R398_ORDER + the NEW R400_ORDER + PYCOMPILE all green, which also proves the `text.count` occurrence-semantics of every expected count — THE REASON the rig build passed on the FIRST attempt, the r399 one-attempt record repeated; the dry-run also caught the MSYS md5sum binary-mode format live — the local overlay.md5 regenerated in the rig's two-space text-mode form before the run); **THE SHIP all green** (`ARC_RIG=root@<rig> tools/ar/r401_ship_p74m.sh`): `R401_DELTA_OK` + `R401_PIN_KIT_OK` + `R401_SERVE_FORM_OK` (the rig's serve vehicle VERIFIED IN PLACE, the r386 build `c02fa7a2`, never re-shipped), tarball `p74m_delta_r401.tar` md5 `ea7370de541edcb221f076362cb9e12c` cut from the COMMITTED bytes via git archive (content pin, never HEAD — the r300 law), the build runner `6bb0d6b4053f26f8ed4e87dddf21e474` md5-verified rig-side in SEPARATE ssh calls (the ssh-ship-race law); **THE GREEN BUILD — all THIRTEEN in-image assert markers on the image's OWN installed bytes**: `P74M_BYTES_OK` + `P74M_INHERITED_OK` (the 8 inherited kit md5s, the r387-proven set) + `P74M_KIT_FORM_OK` (128 forms at expected counts, the 10 stale GONE — an image carrying the pre-r393/r396/r398/r400 bytes cannot pass this build) + `P74M_AST_OK` (the connector's 8 methods, the module-level engine builders, the `_arc_attn_pool_view` METHOD on the impl class, the walk isinstance LINE order in BOTH arms — wrapper FIRST, MLA-compressed before every Full/Sliding, the subclass trap) + `P74M_R398_ORDER_OK` (the carried r398 ordering chains) + **`P74M_R400_ORDER_OK` (NEW — the r400 ordering chains at text-offset level on the installed bytes: the exact gate BEFORE the r400 law head; the two-pool-classes comment before the pool-pitch derivation before the span assert before the strided append; the strided branch BEFORE the else stride law; the else region bound BEFORE the `.view` append; the loop closes BEFORE the census log)** + `P74M_PYCOMPILE_OK` + `P74M_ITEMSIZE_OK` (the r393 law re-proven ON THIS IMAGE: `torch.uint8.itemsize == 1`, not callable) + `P74M_REGISTRATION_OK` (the 4 qwen4 lazy paths) + `P74M_ADAPTER_OK` (qwen4_moe in `_CONFIG_REGISTRY`) + `P74M_IMPORT_OK` (the ENGINE path, src-override finder first — the resolution-order law) + `P74M_IDXDTYPE_OK` (the r372 resolver) + `P74M_IMAGE_ASSERTS_OK`; hygiene — NO container stopped or started (docker build only; W14 health 200 before and after the leg), the build log born-CLEAN (md5 verified BOTH sides), the banked derivation_records.txt identity-scrubbed (`<local-tmp>`, the leak-sweep identity class) + born-LF, the banked `*.log` member `git add -f`'d (the results-log convention); **WORKING CANDIDATE, not a certificate** (law 11 — the cert cut stays gated on the WIDENED all-models precondition); **NEXT** the r394c qwen4 re-leg on THIS image (a separate leg): the runner with the p74m pins + the LMCINIT binding gate + the four re-derived census forms (11/31/11) + the `${STORES1:-NA}` guard + THE CHURN-CELL GATE (pass 1 store → CHURN until native-GPU-prefix eviction → pass 2 local hit 0, external full, THE LOAD FIRES + byte-identity — the first actual LMC retrieval on any lane) + the NEW mixed-source arm (local hit at depth X + a deeper external tail, MTP-enabled retrieve the sharpest probe, completion_tokens == max_tokens the salad discriminator) + the LCM assertion + the acceptance windows in the r383 band (the r384 determinism law) on the champion env posture unchanged (the r370-established fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba align + the r386 graph posture), then the dense qwen3.8 churn-cell load proof, then the NEW gemma LMC leg (first-ever ARC_LMC=1 boot under the fixed kit + the gemma skin law), then the multimodal + compile-lane rungs, P7.8 the faces battery, P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase) (r401) (2026-12-09)

## P7.7 r394b+r400 — the P7.7b qwen4 CHURN-CELL RE-LEG on the p74l CONVERGED image ran to an HONEST RED at the FOURTH first-execution register defect (the page-row stride on the BLOCK-OUTERMOST shared pool) and THE R400 FIX WRITTEN (the block-outermost stride law) — the improvement-convergence law proven LIVE a second time (a re-leg on p74k dies at the whole-pool view, a re-leg on p74l dies ONE register site deeper at the r398 page-stride guard), the leg banked RED `GATE_FAIL=11` with cell B the LMC-off control GREEN end-to-end, the defect root-caused EMPIRICALLY (a CPU layout probe running the wheel's OWN grouping+assembly on the reconstructed qwen4 spec topology reproduces the live geometry to the byte) and the fix authored + fully gated, banks `results/2026-12-09-p77-r394b-lmc-releg/` (150 SUMS members; the as-run runner `tools/ar/r394b_lmc_releg_p74l.sh` banked byte-exact, first-ever tracked) + `results/2026-12-09-p77-r400-block-outermost-stride/` (10 SUMS members: VERDICT + the full 143-line `kit_r400.diff` + the layout probe + the dry-run probe + the structure probe, each with its as-run output + the gate records): **THE DEFECT** — both TP workers died at 01:25:19Z ~3 min into cell A's boot on the p74l kit at the r398 stride guard, `AssertionError: arc r398: mamba layer page stride 6893568 B is neither L*psb (10*589824) nor psb` on group head `language_model.model.layers.0.linear_attn` (x3 in the log: TP0 twice + the EngineCore RuntimeError), and the guard's fire is the fail-loud design doing its work — refusing at boot instead of corrupting at first store; the register chain now reads r388 (the wrapper-blind walk, fixed r389) → r392 (the dtype `element_size` death, fixed r393) → r394 (the whole-storage pool view, fixed r398) → r394b (the page-row stride, fixed r400), each defect dying exactly ONE register site further; **CELL A'S GREEN DELIVERABLES (live-proven ×2 TP ranks, past the r394 site)** — the 11/31/11 census set REPRODUCED (`register_census_11_lines=2`, `mamba_census_lines=2` attn layers=11 mamba layers=31 with the four mamba interleave groups at the PADDED page, `idx_walk_census_lines=2` the 11 compressed idx layers classified BEFORE the Full/Sliding branch), `kv_tokens_cellA=316888` the LMC-on GPU pool EXACTLY the r388/r392/r394 record (assembled + printed BEFORE the connector register), `R394B_A_LMCINSTALL_OK` — the gate RE-POINTED to the LMCINIT binding form GREEN ×2 (the stale llm-scaler-era r30/r31 install print FAIL class of r392/r394 CLOSED; the kit-binding proof lives in the LMCINIT/REGISTER/census banners), `R394B_A_LMCINIT_OK` ×2, `eagle_detect` ×2 under LMC, the v136b override line, the r396 fail-loud set QUIET, the r388 dense-fallback banner GONE; `idx_register_census_lines=0` is DEATH-ORDER not a defect (the idx register site sits AFTER the mamba pool view; the boot died one site before it); **CELL B the LMC-off control GREEN end-to-end** — `XPU KV cache size: 323,205 tokens` EXACTLY the r386/r388/r392/r394 record (the LMC-off pool invariant across FOUR image generations), the knob-off identity (zero Registering/connector/hybrid-mode/idx-census/load-event/store-worker lines at BOTH the log and the process-env level — the A/B axis is LMC ONLY), the r386 spec+graph posture reproduced verbatim (compile=graph, graph=1 spec=3, w13b ×2, fused path zero-fallback, speculator capture ×2, FULL posture ×4, args 4/4, quant-off, MX-off, mamba geometry 1152), acceptance IN the r383 band (`R394B_B_PARSE lines=2 mean_len=2.56 rates_n=3 accepted=112 drafted=216 avg_pct=51.9 pos1=0.8470`, `R394B_B_ACCEPT_OK`), `ab_pool_delta=-6317` EXACTLY the r388 record (the A/B delta IS the LMC memory cost), RAM oom_lines=0, kernel faults 0 — the image + the champion posture + the spec+graph lane PROVEN, cell A's death LMC-specific; the verdict `R394B_LMC_VERDICT RED GATE_FAIL=11 CELL_A=lmc_tokens_316888_loads_NA_MIX_m1_NA_m2_NA CELL_B=lmcoff_tokens_323205 2026-12-09T02:13:00Z` (all 11 FAILs the cell-A death cascade: BOOT, IDENTITY, IDXREG, STOREWORKER, SPECCAP, BARS, TEXT_BATTERY, WARMREQ, ACCEPT, CHURN1, TRACEBACK); **THE ROOT CAUSE, PROVEN EMPIRICALLY** — the r400 layout probe (`r400_layout_probe.py`, run CPU-only in the p74l image, as-run output banked) reconstructs the qwen4 TP2-rank spec topology (11 `FullAttentionSpec` block_size=1152 pages 589,824 + 11 `MLAAttentionSpec` QSA-idx pages 36,864 + 30 GDN `MambaSpec` padded pages 589,824 + 1 PLE singleton, tp_replicated) and runs the WHEEL'S OWN `get_kv_cache_groups` + `get_kv_cache_config_from_groups` on the 2,074,963,968-byte budget: `GROUPS: 5` (g0 the 22-layer attn+idx UniformType wrapper page_b 6,893,568; g1/g2/g3 ten GDN layers each; g4 the PLE singleton), `bytes_per_block=6893568 num_blocks=301 tensors=6 buffer=2074963968` — the live allocation TO THE BYTE — and EVERY group's tensor at offset 0 with `bstride=6893568`, its layers psb-pitch inner, `TOTAL_PAIRWISE_OVERLAPS=64`; **THE BLOCK-OUTERMOST STRIDE LAW**: the live layout is BLNHC (the banked cell-A serve log :276 `Using BLNHC KV cache layout.`), and on block-outermost layouts the wheel's assembly sets `interleaved_block_stride = bytes_per_block` = the WIDEST group's per-block sum (11 attn pages × 589,824 + 11 idx pages × 36,864 = 6,893,568) with the groups aliasing from byte 0 of each block pitch (the wheel's own assembly comment), runtime safety being EXCLUSIVE BLOCK-ID OWNERSHIP across groups (one shared free list; `KVCacheConfig.num_blocks_of` returns the shared 301 for every device tensor; `needs_kv_cache_zeroing`'s own docstring names the cross-group block-reuse hazard — the aliasing is by-design); the r398 guard encoded only the layer-outer/dense grid forms `{L×psb, psb}` and the `_g_psb` cross-check PASSED live (the layers are psb-pitch inner within each block) — the guard caught the missing stride form exactly where designed; **THE R400 FIX** (+50 net lines, the kit adapter `vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py`, 5,180 → 5,230 lines / 247,071 → 250,027 B, the ONLY modified tracked file, the full 143-line diff read end-to-end before banking) — THREE accepted page-row stride forms: the POOL PITCH (`_pool_bpb = storage.nbytes() // _npages` on exact division; when `_stride0_b == _pool_bpb` the byte-true per-group view is a STRIDED window `torch.as_strided(_raw_u8, (_npages, len(g_layers), _g_psb), (_stride0_b, _g_psb, 1), _off0_b)` with a span bounds assert), L×psb (dense B-major, byte-unchanged), psb (layer-outer, byte-unchanged) — anything else refuses loudly, every new assert text named r400; the exact/legacy whole-storage branch gates FIRST and is untouched; **the seed-path law re-proven** (both live mamba store/load paths ride the v136 boundary SEEDS and never touch pool pages; the views serve only the ptr/device role; the seedless single-view `to_gpu`/`from_gpu` refuse stays armed); **THE DEDUP CONSEQUENCE, CORRECT BY CONSTRUCTION** — the three GDN groups produce byte-identical strided views (same ptr, offset 0, shape (301,10,589824)); the r398 tuple dedup key `(data_ptr, storage_offset, shape)` collapses them to ONE, which is CORRECT (they address the same bytes — true aliases under exclusive block-id ownership), while the PLE group (301,1,589824) stays distinct → 2 pool_views → the seedless refuse (`len != 1`) stays armed; **THE SEMANTIC DRY-RUN** (the r397 lesson applied — prove SEMANTICS, not syntax): `r400_dryrun_probe.py` run CPU-only in the image allocates the REAL 2,074,963,968-byte pool and runs the fix's exact code path — `ALIAS_OK` (6 (b,l) probes incl. (300,9), write-through-buffer/read-through-view both directions), `IDX_ISOLATION_OK` (the fa idx pages [6,488,064, 6,893,568) invisible to every view page), `NONCONTIG_OK` (expected; the seedless paths refuse), `DEDUP_OK` (4 groups → 2 views), `PLE_OK`, `DENSE_FORM_OK` — `R400_DRYRUN_ALL_GREEN`; **gates all GREEN locally** — py_compile OK; CR-byte scan 0; ruff the HEAD (r398-content) baseline finding set byte-identical 12/12 ZERO-NEW (same codes/order, every post-region finding a pure +50 insertion offset); the structure probe 38/38 (30 presence/multiplicity pins — the new r400 forms + the preserved dense forms + the r398 backbone carried unchanged + the four p74l-era GONE forms that discriminate a stale kit — + 8 ordering chains), which is the p74m build needle-set derivation input (the r397 derived-not-asserted law); hygiene — the EXIT-trap W14 restore GREEN rc=0 (`W14_HEALTH_OK` + `W14_GEN_OK` a real generation; the rig left on the incumbent, no arc container running, no foreign container touched), the bank born-redacted (3 `<rig-addr>` occurrences in the oneCCL DP-group banner lines, byte-exact binary-mode, residue zero, `results/REDACTION-2026-12-09-p77-r394b.md`), the banked `*.log` members `git add -f`'d (the results-log convention), the r400 bank born-CLEAN (no serve logs, no redaction owed); **NEXT** the p74m CONVERGED image build carrying the r400 kit (the improvement-convergence law: a re-leg on p74l dies at this same stride defect) with the needle set RE-DERIVED against the new bytes (the structure probe's 30+8 + the inherited r393/r396/r398 forms at re-derived counts — the four p74l-era stride texts GONE), then the r394c re-leg on p74m — the churn-cell gate (pass 1 store → CHURN until native-GPU-prefix eviction → pass 2 local hit 0, external full, THE LOAD FIRES + byte-identity — the first actual LMC retrieval on any lane) + the mixed-source arm (local hit at depth X + a deeper external tail, MTP-enabled retrieve the sharpest probe, completion_tokens == max_tokens the salad discriminator) + the LCM assertion + the four re-derived census forms (11/31/11) + the acceptance windows in the r383 band (the r384 determinism law) on the champion env posture unchanged (the r370-established fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba align + the r386 graph posture), then the dense qwen3.8 churn-cell load proof, then the NEW gemma LMC leg (first-ever ARC_LMC=1 boot under the fixed kit + the gemma skin law), then the multimodal + compile-lane rungs, P7.8 the faces battery, P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase) (r394b/r400) (2026-12-09)

## P7.7 r399 — the P7.7b p74l CONVERGED IMAGE BUILD GREEN ON THE FIRST ATTEMPT — the validation image carrying the r398 mamba pool-view fix (the improvement-convergence law: the r394 leg PROVED a re-leg on p74k dies at the kit's mamba whole-pool view — the HMA shared-buffer law): `vllm-arc:v0.30.0-b70-p74l` = p74k + the 1-file lmcint kit overlay of the `50c4f075` content commit (PR #381 — the r398 per-group page-region pool views, the ONLY vllm_gaudi bytes that differ from the p74k content commit `3d367f82`; the delta gate hard-proved it: exactly 1 vllm_gaudi file, the 8 inherited kit files byte-unchanged), installed kit md5 `c3d6c9973fbee61ae74b9e89e611ba81` (5180 lines, +200/−15 vs the p74k kit `df6127f9`, 4995 lines), manifest `p74l_fork_sha=50c4f075` / `p74l_built_by=r399` / parent p74k `3d367f82` / grandparent p74j `12c3fd7c` / great-grandparent p74i `62e9c60c`, `R399_DONE 2026-12-09T00:48:45Z`, bank `results/2026-12-09-p77-r399-p74l-build/` (5 SUMS members: VERDICT + the born-clean as-run build log + the derivation records + the as-run tool pair, both r399 tools first-ever tracked this PR): **THE NEEDLE SET DERIVED, NOT ASSERTED** — 103 positive forms + 6 stale forms GONE (the 55 r397 forms carried forward at identical counts, r398 additive on the r396 base; + 48 r398 anchors: the exact-branch gate `num_blocks * page_bytes == storage.nbytes()` AND `page_bytes == _psb_padded`, the padded-capture fields, the region-view block anchors, the tuple dedup key, the seedless guards; + 3 NEW p74k-era stale forms: the UNCONDITIONAL legacy view assignment `pool_view = raw.view(torch.uint8).view(num_blocks, page_bytes)` [r398 keeps the same view byte-form but GATED inside the exact branch], the bare `seen.setdefault(t.untyped_storage().data_ptr(), t)` dedup, the `[pool_view]` single-view wiring); **the derivation PROVEN against BOTH generations pre-ship** (the census as-run in the bank: every r398 form absent from the p74k-era bytes, every stale form PRESENT there — the unconditional view OLD=1, the bare dedup OLD=1, `[pool_view]` OLD=3 — the set discriminates the generations by construction, so a p74j OR p74k tarball fails the ship gate at `R399_PIN_KIT_OK` and the build at the staged-preflight/in-image KIT_FORM — the stale-image refusal); **the tool-pair consistency gate GREEN** (the needle set byte-identical in all THREE places — the ship preflight, the build preflight, the in-image FORMS/GONE_FORMS; shlex + ast parsed, 103 + 6 in each, same order, same counts); **the embedded-assert LOCAL DRY-RUN GREEN before shipping** (the r397 lesson applied — an AST-parse proves syntax, never semantics: the extracted assert's sections 1–4b ran locally against the REAL p74l kit bytes via a materialized `git archive 50c4f075 -- vllm_gaudi/xpu/patches/` tree — BYTES + INHERITED + KIT_FORM + AST + the new R398_ORDER all green, which also proves the `text.count` occurrence-semantics agreement of every expected count AND the 8 inherited kit md5s at the p74l commit — THE REASON this build passed on the FIRST attempt where the r397 build needed two); **THE SHIP all green** (`ARC_RIG=root@<rig> tools/ar/r399_ship_p74l.sh`): `R399_DELTA_OK` + `R399_PIN_KIT_OK` + `R399_SERVE_FORM_OK` (the rig's serve vehicle VERIFIED IN PLACE, the r386 build `c02fa7a2`, never re-shipped — ARC_LMC is the base script's own knob), tarball `p74l_delta_r399.tar` md5 `65e66f1a73d3523011bc36f0dbf1ec63` cut from the COMMITTED bytes via git archive (content pin, never HEAD — the r300 law), the build runner `45f3d29c` md5-verified rig-side in SEPARATE ssh calls (the ssh-ship-race law); **THE GREEN BUILD — all TWELVE in-image assert markers on the image's OWN installed bytes**: `P74L_BYTES_OK` (1 file byte-identical) + `P74L_INHERITED_OK` (the 8 inherited kit md5s, the r387-proven set) + `P74L_KIT_FORM_OK` (the 109 forms at expected counts — 103 positive + 6 GONE: an image carrying the pre-r393/r396/r398 bytes cannot pass this build) + `P74L_AST_OK` (the connector's 8 methods, the module-level engine builders, the `_arc_attn_pool_view` METHOD on the impl class, the walk isinstance LINE order in BOTH arms — wrapper FIRST, MLA-compressed before every Full/Sliding, the subclass trap) + **`P74L_R398_ORDER_OK` (NEW — the r398 ordering chains at text-offset level on the installed bytes: the padded capture BEFORE the exact gate BEFORE the region loop BEFORE the census log BEFORE the wiring; the store guard before the load guard; the tuple key before the dedup collapse; the field decls before the walk capture before the register read — a reorder that keeps every form but breaks the chain refuses the build)** + `P74L_PYCOMPILE_OK` + `P74L_ITEMSIZE_OK` (the r393 law re-proven ON THIS IMAGE: `torch.uint8.itemsize == 1`, not callable; fp8_e4m3fn=1, bfloat16=2) + `P74L_REGISTRATION_OK` (the 4 qwen4 lazy paths) + `P74L_ADAPTER_OK` (qwen4_moe in _CONFIG_REGISTRY) + `P74L_IMPORT_OK` (the r398 kit imports through the ENGINE path — src-override finder first, the resolution-order law) + `P74L_IDXDTYPE_OK` (the r372 resolver: unset → bfloat16/auto, fp8 → float8_e4m3fn) + `P74L_IMAGE_ASSERTS_OK`; hygiene — NO container stopped or started (docker build only; W14 health 200 before and after the leg), the build log born-CLEAN (zero rig-address/credential/username hits, no redaction pass owed), the banked derivation_records.txt carried one local scratch-path username occurrence from the dry-run output (the leak_sweep identity class) replaced with `<local-tmp>` at file-write time with the in-file redaction note (the r398 bank precedent), the build-log tarball md5 `b17d8ffc` verified BOTH sides in SEPARATE ssh calls, the banked `*.log` member `git add -f`'d, local gates pre-ship (bash -n both tools, the CR-byte scan NONE, the census, the dry-run, the consistency gate); **WORKING CANDIDATE, not a certificate** (law 11 — the cert cut stays gated on the WIDENED all-models precondition); **NEXT** the r394b qwen4 re-leg on THIS image (a separate leg): the runner with the p74l pins + the LMCINSTALL gate re-pointed to the LMCINIT binding form (`LMCache initialized for role` — the r394 leg re-located the stale llm-scaler-era install print) + the four re-derived census forms (11/31/11) + the `${STORES1:-NA}` guard + THE CHURN-CELL GATE (pass 1 store → CHURN until native-GPU-prefix eviction → pass 2 local hit 0, external full, THE LOAD FIRES + byte-identity — the first actual LMC retrieval on any lane) + the NEW mixed-source arm (local hit at depth X + a deeper external tail, MTP-enabled retrieve the sharpest probe, completion_tokens == max_tokens the salad discriminator) + the LCM assertion + the acceptance windows in the r383 band (the r384 determinism law) on the champion env posture unchanged (the r370-established fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba align + the r386 graph posture), then the dense qwen3.8 churn-cell load proof, then the NEW gemma LMC leg (first-ever ARC_LMC=1 boot under the fixed kit + the gemma skin law), then the multimodal + compile-lane rungs, P7.8 the faces battery, P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase) (r399) (2026-12-09)

## P7.7 r394+r398 — the P7.7b qwen4 CHURN-CELL RE-LEG ran to an HONEST RED at the THIRD first-execution register defect (the mamba whole-pool view on the HMA shared buffer) and THE R398 FIX WRITTEN (the per-group page-region pool views) — the leg banked RED `GATE_FAIL=12` with cell B the LMC-off control GREEN end-to-end, the fix authored + fully gated, the re-leg target the next CONVERGED image: the r394 leg ran the r392 A/B re-leg's successor on the p74k CONVERGED kit (the r397 build: r393 itemsize + r396 per-attention-group, installed kit md5 `df6127f9fc6c9fea6673ed98b0cdbf9c`), bank `results/2026-12-09-p77-r394-lmc-releg/` (150 SUMS members; the as-run runner `tools/ar/r394_lmc_releg_p74k.sh` banked byte-exact, first-ever tracked) + `results/2026-12-09-p77-r398-mamba-pool-view/` (5 SUMS members): **THE DEFECT** — both TP workers died at 23:23:09Z ~3 min into cell A's boot at the kit's mamba pool view with `RuntimeError: shape '[3517, 589981]' is invalid for input of size 2074963968`, and the live numbers name it completely: the shared hybrid buffer 2,074,963,968 B ≈ the whole "Available KV cache memory: 1.94 GiB" budget (**on qwen4's HMA wheel ALL pool classes — attn + mamba + idx + draft — share ONE raw buffer; a mamba layer's `untyped_storage()` spans the ENTIRE buffer**), `num_blocks=3517` PRIME (`floor(storage/589824)` — can never divide the shared buffer), `page_bytes=589,981` the floor artifact `storage//3517` NOT the padded page 589,824, and 3517 × 589,981 off by 791: **the legacy whole-storage `[num_blocks, page_bytes]` view cannot exist on this pool by construction**; the register chain now reads r388 (the wrapper-blind walk, fixed r389) → r392 (the dtype `element_size` death, fixed r393) → r394 (the whole-storage pool view, fixed r398) — each defect died exactly ONE register site further, the honest-RED-locate-fix-iterate chain doing its work, and the boot reached DEEPER than any prior qwen4 LMC boot (the workers' death ran past boot_wait's window end — its Traceback/ENGINE_DEAD break conditions require the SEEN state; the honest RED recorded either way, the gate cascade ran to completion on the log's own bytes, no re-run spent); **CELL A'S GREEN DELIVERABLES (live-proven ×2 TP ranks, the real cargo)** — the r392 census corrections REPRODUCED LIVE: `LMCache hybrid mode: attn layers=11 mamba layers=31 (fa_gidx=5 fa_gidxs=[5] mamba_gidxs=[0, 1, 2, 3] page_bytes=589824 tpp=1152)` (the FOUR mamba interleave groups + the single attn group, at the PADDED page), `Hybrid register_kv_caches: 11 attn tensors`, `LMCache compressed idx layers: 11`, the chunk clamp 1024 → 1152, the mamba CPU pool scale 16 → 8 GB, the QSA idx pool scale 16 → 1 GB (both dedicated engines built), the v136b override line (`spec page_size_bytes 589824 -> true 573440`), the whole r396 fail-loud set QUIET (zero raises: GEOMETRY / IDXGEOM / P628 both forms / LCM / R43VIEW / XMISS / XVAC / VACGUARD / RETMIS), the r388 dense-fallback banner GONE, `eagle_detect` ×2 under LMC, the engine banner `kv_shape=(11, 2, 1152, 1, 256)` (the index-share law visible in the shape) — the IDXREG census absence is DEATH-ORDER not a defect (the `QSA idx register: 11 tensors` site sits AFTER the mamba pool view in the register chain; the boot died one site before it), and the LMCINSTALL gate FAIL re-located as a STALE FORM (the `[lmcache_connector] _install OK` banner is the llm-scaler-era r30/r31 install print; the current serve path binds the kit via the src-override finder before that legacy print ever fires — the r392 leg recorded the IDENTICAL FAIL with boots reaching the census set; the kit-binding proof lives in the LMCINIT/REGISTER/census banners; the r394b runner re-points this gate); **CELL B the LMC-off control GREEN end-to-end** — `XPU KV cache size: 323,205 tokens` EXACTLY the r386/r388/r392 record (the LMC-off pool invariant across three image generations), the knob-off identity (zero `Registering KV caches` / hybrid-mode / idx-census / load-event / connector-banner / store-worker lines — the A/B axis is LMC ONLY), the 3-prompt battery BYTE-COUNT-IDENTICAL to the r392 cell-B record (Paris 262 / Fibonacci 225 / noble-gases 287, LP_NAN 0 — the r384 determinism law across BOTH the p74j→p74k image delta AND the r392→r394 run delta), acceptance IN the r383 band (lines=3 accepted=15 mean 2.50 pos1 0.8000 avg 50.0%), zero kernel faults — the image + the champion posture + the spec+graph lane PROVEN, cell A's death LMC-specific; the verdict `R394_LMC_VERDICT RED GATE_FAIL=12 CELL_A=lmc_tokens_316888_loads_NA_MIX_m1_NA_m2_NA CELL_B=lmcoff_tokens_323205 2026-12-09T00:10:51Z` (every FAIL the cell-A death cascade; cell A's LMC-on pool 316,888 tokens EXACTLY the r388/r392 record); **THE R398 FIX (+200/−15, the kit adapter, the ONLY modified tracked file)** — the legacy whole-storage view survives GATED: taken ONLY when `num_blocks * page_bytes == storage.nbytes()` AND `page_bytes == _psb_padded` (every proven dense-GDN lane keeps byte-identical behavior — the gate proven on banked dense live numbers, 6035 × 917504 = 5537136640 exact, the dense page_bytes IS the padded spec page; on any pool where the legacy view would have RAISED the new path runs instead — no regression class exists); otherwise **per-GROUP dense page-REGION views derived from the tensors THEMSELVES, never from config counts** — the group head tensor's `storage_offset × element_size` → region start, the second layer's offset delta → `_g_psb` cross-checked against the walk's padded-page capture (a layout drift REFUSES at boot, never corrupts at first store), `stride(0) ∈ {L×psb, psb}` (both page-grid orders), the region pages×layers×psb bounds-checked, the view `[pages×layers, psb_padded]` uint8, one view per group; **the seed-path law** (why region views are safe): BOTH live mamba store/load paths ride the v136 boundary SEEDS (`batched_from_gpu` with `lmc_seed_bytes`, `batched_to_gpu` with the `lmc_seed` holder) and never touch the pool pages — the per-group views serve the ptr/device role only, and the seedless single-view `to_gpu`/`from_gpu` now REFUSE LOUDLY on multi-view pools (fail-loud beats silent cross-page corruption); **the connector dedup trap** — `initialize_kvcaches_ptr` deduped by bare storage `data_ptr()`, which would collapse the FOUR distinct per-group region views of the one shared buffer down to the first, silently losing three pools; the dedup key is now the tuple `(data_ptr, storage_offset, shape)`; new walk captures `_mamba_group_layers` + `_mamba_page_size_padded` (the SPEC's padded page at classification time — the register-time derivation needs it after the v136b override re-points `_mamba_page_size_bytes` to the TRUE content page); **gates all GREEN locally** — py_compile OK; ruff the HEAD baseline finding set byte-identical 12/12 ZERO-NEW (same codes/columns/order, every line shift a pure insertion offset); the structure probe 44/44 (43 form/multiplicity pins + 4 ordering chains + 1 guard-order law); the full 305-line diff read end-to-end before banking (the r389/r390 law); the dense-lane preservation check on the banked live evidence (the r392 lesson: prove the gate on recorded numbers, not a derivation); hygiene — the EXIT-trap W14 restore GREEN rc=0 00:15:24Z (`W14_HEALTH_OK` + `W14_GEN_OK` a real generation; the rig left on the incumbent, no arc container running), the tarball + the as-run runner md5-verified in SEPARATE ssh calls (the ssh-ship-race law; runner md5 `f3a43910eab83768cde0c6fa74efcc72`), the bank born-redacted (3 `<rig-addr>` occurrences in the oneCCL DP-group banner lines, byte-exact binary-mode, residue zero, `results/REDACTION-2026-12-09-p77-r394.md`), the banked `*.log` members `git add -f`'d (the results-log convention); **NEXT** the p74l CONVERGED image build carrying the r398 kit (the r397 build-tool pattern + the r398 needles + the stale-form discrimination: the unconditional whole-storage view GONE, the bare `data_ptr()` dedup GONE — the improvement-convergence law: a re-leg on p74k dies at this same view), then the r394b re-leg — the runner with the p74l pins + the LMCINSTALL gate re-pointed to the LMCINIT binding form + the four re-derived census forms (11/31/11) + the `${STORES1:-NA}` guard + THE CHURN-CELL GATE (pass 1 store → CHURN until native-GPU-prefix eviction → pass 2 local hit 0, external full, THE LOAD FIRES — the first actual LMC retrieval on any lane) + the mixed-source arm (local hit at depth X + a deeper external tail, MTP-enabled retrieve the sharpest probe, completion_tokens == max_tokens the salad discriminator) + the LCM assertion + the acceptance windows in the r383 band (the r384 determinism law) on the champion env posture unchanged (the r370-established fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba align + the r386 graph posture), then the dense qwen3.8 churn-cell load proof, then the NEW gemma LMC leg (first-ever ARC_LMC=1 boot under the fixed kit + the gemma skin law), then the multimodal + compile-lane rungs, P7.8 the faces battery, P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase) (r394/r398) (2026-12-09)

## P7.7 r397 — the P7.7c p74k CONVERGED IMAGE BUILD GREEN — the validation image carrying ALL the landed LMC fixes (the improvement-convergence law: never re-leg on an older-cert image): `vllm-arc:v0.30.0-b70-p74k` = p74j + the 1-file lmcint kit overlay of the 3d367f82 content commit (PR #379 — the r393 itemsize fix + the r396 per-attention-group fix, the ONLY vllm_gaudi bytes that differ from the p74j content commit 12c3fd7c), installed kit md5 `df6127f9fc6c9fea6673ed98b0cdbf9c` (4995 lines, +724/−64 vs the p74j kit), manifest `p74k_fork_sha=3d367f82` / `p74k_built_by=r397` / parent p74j `12c3fd7c` / grandparent p74i `62e9c60c` / great-grandparent p74g `7c6bdf08`; a re-leg on p74j would die at the same register defect the r392 leg already located (p74j carries r389+r390 ONLY), bank `results/2026-12-09-p77-r397-p74k-build/`: **THE SHIP** (the ship tool as-run, twice) — the 1-file delta law proven on the committed bytes (the vllm_gaudi delta p74j→3d367f82 names EXACTLY the kit adapter, the 8 inherited kit files gated byte-unchanged), **the 58-form needle set** (the r363b law, byte-form keys with expected multiplicity — never bare tokens): the r389 walk anchors + the r390 third-cache-class anchors (inherited), the r393 itemsize anchors, the 38 r396 per-attention-group anchors (engines/register/store/flush/load/instrument/guards), each at its expected count, and **the stale-kit discrimination** — the 3 p74j-era forms PROVEN GONE (the one-line load-event instrument, now split + extended to `extras=`; the dtype `element_size()` calls — the r392 death class and its r393 latent twin) while the 2 TENSOR `element_size()` calls stay BY DESIGN (tensors carry the method; the defect was the dtype-object call); the needle-set derivation PROVEN against BOTH kit generations pre-ship (every needle's count verified on the current bytes AND on the p74j bytes — the set discriminates the generations by construction, not by assertion, 58/58); the serve-build law (the rig's serve vehicle VERIFIED IN PLACE, the r386 build `c02fa7a2`, never re-shipped — ARC_LMC is the base script's own knob); tarball md5 + sidecar + the build runner md5-verified in SEPARATE ssh calls (the ssh-ship-race law); **THE HONEST TWO-RUN BUILD** — attempt 1 RED at the in-image assert's OWN namespace defect (`assert "_arc_attn_pool_view" in funcs` checked the MODULE namespace; the symbol is a METHOD of `LMCacheConnectorV1Impl` at kit :2540) with the first THREE sections already GREEN (BYTES/INHERITED/KIT_FORM — the overlay byte-identity + the 58 forms + the stale forms GONE, all proven on the INSTALLED bytes, so the kit was never in question; the defect was in the generated gate), located→fixed→proven BEFORE the relaunch (the AST census re-pointed at the impl class body, the import-smoke `hasattr` re-pointed at the class, then the extracted assert's sections 1-5 DRY-RUN locally against the real kit bytes — GREEN; the lesson: an AST-parse of an embedded assert proves SYNTAX, never NAMESPACE), the captured excerpt banked at `attempt1_red/` (the full attempt-1 log clobbered by the standard relaunch redirect — the r391 launch form, the multi-attempt story told in the VERDICT, the FINAL log banked); attempt 2 GREEN end-to-end (the corrected build runner md5 `72c8021a`, re-shipped md5-verified); **THE GREEN BUILD** — all TEN in-image assert markers on the image's OWN installed bytes: `P74K_BYTES_OK` (1 file byte-identical), `P74K_INHERITED_OK` (the 8 inherited kit files — the overlay is 1 file), `P74K_KIT_FORM_OK` (the 58 converged forms + the 3 stale forms GONE — the stale-image refusal: an image carrying the pre-r393/r396 bytes cannot pass this build), `P74K_AST_OK` (the connector's 8 methods, the module-level engine builders, the `_arc_attn_pool_view` METHOD on the impl class, the walk isinstance LINE order in BOTH arms — wrapper FIRST, MLA-compressed before every Full/Sliding, the subclass trap), `P74K_PYCOMPILE_OK`, `P74K_ITEMSIZE_OK` (the r393 law re-proven ON THIS IMAGE: `torch.uint8.itemsize == 1`, not callable; fp8_e4m3fn=1, bfloat16=2), `P74K_REGISTRATION_OK` (the 4 qwen4 lazy paths), `P74K_ADAPTER_OK` (qwen4_moe in _CONFIG_REGISTRY), `P74K_IMPORT_OK` (the converged kit imports through the ENGINE path — src-override finder first, the resolution-order law), `P74K_IDXDTYPE_OK` (the r372 resolver) — then `R397_P74K_BUILT` + `R397_IMAGE_OK` + `R397_DONE 2026-12-08T22:37:22Z`; **WORKING CANDIDATE, not a certificate** (law 11 — the cert cut stays gated on the WIDENED all-models precondition); hygiene — the build log born-CLEAN (zero hits for the rig address or credentials, no redaction pass owed; no container stopped or started, W14 health 200 before and after the leg), the as-run tool pair banked byte-exact, the tool-pair consistency gate GREEN (the needle set IDENTICAL in all three places — ship bash, build preflight, in-image FORMS, 55 positive + 3 GONE; bash -n both tools; the embedded assert AST-parses; the sections-1-5 local dry-run GREEN); **NEXT** the r394 qwen4 re-leg on THIS image — the runner to write (the r392 runner form with the p74k pins) + the four re-derived census forms (11/31/11 — the MTP draft layer's own QSA indexer is the 11th compressed cache) + the `${STORES1:-NA}` guard + THE CHURN-CELL GATE (pass 1 store → CHURN until native-GPU-prefix eviction → pass 2 local hit 0, external full, THE LOAD FIRES — the first actual LMC retrieval on any lane) + the NEW mixed-source arm (local hit at depth X + a deeper external tail, MTP-enabled retrieve the sharpest probe, completion_tokens == max_tokens the salad discriminator) + the LCM assertion + the acceptance windows in the r383 band (the r384 determinism law) on the champion env posture unchanged (the r370-established fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba align + the r386 graph posture), then the dense qwen3.8 churn-cell load proof, then the NEW gemma LMC leg (first-ever ARC_LMC=1 boot under the fixed kit + the gemma skin law), then the multimodal + compile-lane rungs, P7.8 the faces battery, P7.9 cert (the WIDENED all-models precondition — the gemma LMC lane joins the set once green), P7.10 the docs-currency final phase (the LAST phase) (r397) (2026-12-09)

## P7.7 r396 — the P7.7c GEMMA TWO-HEAD-SIZE FIX WRITTEN: the arc p628 whole-pool two-head-size boot refusal RETIRED per the owner all-models LMC directive — ONE LMCache ENGINE PER ATTENTION GROUP in the fork kit (the NO-GPU code-repair increment, the r389/r390/r393 class: NO rig contact, W14 untouched, runtime proof owed at the legs; ONE file, `vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py`, +724/-64 vs main `a93d6567`, the full 1099-line diff read end-to-end before banking, bank `results/2026-12-09-p77-r396-gemma-twohead-fix/`): **THE DESIGN CORRECTION honest-recorded** — the r395-derived design said ONE engine per IDENTITY, the implementation proved from the banked wheel evidence that engines must be PER ATTENTION GROUP: gemma-4's equal-page-size assembly (after `_align_heterogeneous_kv_block_size` bumps per-group block sizes until page sizes equalize, `_get_packed_kv_cache_groups` returns None when `len(page_sizes) <= 1`) yields SIX plain-spec attention groups (5× sliding hd256 + 1× full hd512, 10 layers each) each with its OWN block table — identity is uniform WITHIN a group but REPEATS ACROSS groups (the five sliding groups share one geometry yet never share block ids), so a per-identity engine could not address its groups' independent tables with one slot mapping; the FIRST attention group is the PRIMARY (the zmq lookup authority, the bare `ENGINE_NAME`), every later group gets `{ENGINE_NAME}-attn{g}` (the mamba/qsa_idx multi-engine precedents) with no lookup pair; **THE LATENT QWEN4 MAPPING DEFECT found + fixed structurally** — pre-r396 `ReqMeta.from_request_tracker` computed the primary attn slot mapping with `block_size` = cache_config.block_size (64) while the attn group's blocks are 1152-token pages post-`_align_hybrid_block_size` (the kit already forces chunk 1024 → 1152 to match) — misaligned by construction, never runtime-exercised (both qwen4 LMC boots died at register-time defects BEFORE the first store); the new `attn_block_size` factory param governs the mapping with the primary group's OWN spec block (None = the walk-less dense lane byte-identical); **THE INVENTORY** — the walk entry widened to `has_mamba_layers OR len(kv_cache_groups) > 1` (gemma has NO mamba layers — the old gate never fired, the connector fell back to the dense chains, the r108w wedge), per-group census in both arms (wrapper + plain-spec) with the r389 subclass-trap guard extended to the plain arm (`MLAAttentionSpec` SUBCLASSES `FullAttentionSpec` — the compressed idx class classified first there too), the chunk LCM law fail-loud at boot (chunk % every group's block == 0 — the upstream 440-vs-880 KiB/token gemma halving class cannot fire; the mamba forcing runs first so the check sees the final chunk; multi-group lanes get layerwise/blending disabled with an INFO census log), scheduler metadata mirroring the PRIMARY engine's kv_shape, the extras engine loop (deepcopy config with `enable_async_loading=False` + `local_disk=None` — the qsa_idx/mamba sync flavor; pool scaling only when the ratio is explicit — gemma's equal page sizes mean equal per-chunk cost, unscaled pools keep horizons synchronized, divergence surfaces as the load-time mask equality), the p628 gate repurposed PER GROUP (within a group the width is uniform by construction; the gate catches a cross-group mixup before a store misaddresses the pool; the walk-less lane keeps the historical whole-pool text verbatim), the pure-attention multi-group register branch (gemma never produces a wrapper group), extras registration with a missing-tensor boot raise + the generalized VACUITY guard (the r388b silent-no-op class), **the r43 VIEW GUARD** (the p614 layout-drift law extended: reshape of a non-contiguous permute silently COPIES — a padded `page_size_padded` pool of the heterogeneous-align class or any layout drift refuses loudly at register, never corrupts silently at request time; every proven lane permutes contiguous, behavior there identical), the store paths (lag "ax" tuples in lockstep with element 7 = the extra index — the "a"/"i" rows carry None there, the mamba replay reads pmap for kind "m" only; the flush replays mamba → idx → EXTRAS → primary LAST, any extra failure drops the primary store — attn-hit-implies-extra-hit per group, extra rows without the primary harmless dead bytes since the scheduler looks up the primary only; the immediate path stores extras before the primary with the same consistency law), the load path (per-extra retrieve with each group's OWN slot mapping under the store-lock guard + a mask-equality raise per extra + the non-vacuity instrument extended to `extras=` in the load-event line), all four `from_request_tracker` call sites wired; **THE DENSE LANE BYTE-PRESERVED** (the walk never runs: `_attn_groups` [], `_attn_block_size` None, every new consumer gated on the new bookkeeping being truthy — the certified ARC_LMC=0 path unchanged); gates all green — py_compile OK, ruff the HEAD baseline finding set identical (12/12, ZERO new; one UP031 percent-format found at the first run fixed in-file), the structure probe 71/71 (66 presence/multiplicity + 5 ordering laws, banked as-run); hygiene born-CLEAN (a pure local-code bank — no serve logs, no host-address classes arise, no redaction pass owed, recursively complete SUMS); **NEXT** the p74k CONVERGED image build (r393 + r396, the improvement-convergence law; the r391 ship tool refuses a dirty kit — this landing IS the fix's landing), then the r394 qwen4 re-leg (the churn-cell gate: pass 1 store → CHURN until native-GPU-prefix eviction → pass 2 local hit 0, external full, THE LOAD FIRES — the first actual LMC retrieval on any lane) + the NEW mixed-source arm (local prefix + deeper external tail, MTP-enabled retrieve the sharpest probe, completion_tokens == max_tokens the salad discriminator) + the four re-derived census forms (11/31/11) + the STORES1 guard + the acceptance windows in the r383 band (the r384 determinism law) on the champion env posture unchanged (the r370-established fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba align + the r386 graph posture), then the dense qwen3.8 churn-cell load proof, then the NEW gemma LMC leg (first-ever ARC_LMC=1 boot + the churn-cell gate under the gemma skin law), then the multimodal + compile-lane rungs, P7.8 the faces battery, P7.9 cert (the WIDENED all-models precondition — the gemma LMC lane joins the set once green), P7.10 the docs-currency final phase (the LAST phase) (r396) (2026-12-09)

## P7.7 r395 — the P7.7c ALL-MODELS LMC MASTER SURVEY GREEN: the owner major directive (2026-12-08: "All certificated models can and has to support LMCache! FIND ALL POSSIBLE ROOT ISSUES!") answered with the CONSOLIDATED ISSUE LEDGER + the upstream LMCache repo CLONED and inspected end-to-end (the user-directed clone at `C:\Projects\lmcache-upstream` — full refs, blob-filtered, READ-ONLY per the fork-model law, never a donor remote, extraction with provenance only; HEAD `cf5f3930` = the QSA-indexer-registration commit) + **the gemma4-31b two-head-size root issue located THREE LAYERS DEEP and the r396 fix design derived fork-native** (the read-only research class — NO GPU, NO serve, W14 untouched, docker-run cat/grep only, zero python execution, the r379 law; bank `results/2026-12-08-p77-r395-lmc-master-survey/`): **THE CONSOLIDATED LEDGER** — four root issues FIXED + PROVEN, each now EXTERNALLY VALIDATED by the upstream source: the r388 wrapper-blind walk (upstream's own 0.5.6 adapter carries the identical bare-isinstance walk — the kit was upstream-faithful; the wheel ships the unwrap-first fix pattern), the r388b/r390 compressed idx store-set (upstream serves the same compressed class AND upstream HEAD `cf5f3930` now REGISTERS QSA indexer buffers, #7227 — the fork's third-cache-class fix is the same fix upstream just made), the r392/r393 dtype itemsize (upstream `8452df01` carries the engine KV dtype in request tags — the same dtype-awareness class), the r43 interleaved-pool transfer order; four OWED with derived paths: (a) the load-path vacuity — the churn-cell gate, with upstream's own recorded false-pass trap as the lesson ("a run without external hits proves nothing" — the #4247 downgrade no-op), the external template upstream's `hma-lm-eval.sh` procedure; (b) **the MIXED local+external corruption class** (NEW r394 capture point, from upstream #4247's ext>0 saga): GDN hybrids corrupt when a nonzero LOCAL APC prefix is extended by a deeper EXTERNAL tail (upstream's deterministic matrix: 0 local/46k external stable; 36,864 local + 9,216 external corrupted) — MTP multi-step retrieve is the sharpest probe (upstream #4984: no-MTP retrieves bit-identical, MTP corrupts deterministically) and the qwen4 lane IS MTP-enabled — the fork's lag-path ordered-replay + the idx≠attn equality check is the structural defense the re-leg must prove; (c) **the mixed-geometry chunk-shrink bug** (a NEW ledger item): upstream's own gemma test records the failure form — a model with 32-token sliding blocks and a 64-token global block "stored 440.00 KiB/token where the model's own geometry says 880.00, and the retrieved KV decoded to garbage", SILENT because every chunk divides cleanly — the fix is the LCM chunk law + fail-loud divisibility asserts at boot; (d) **the gemma two-head-size refusal** — THE HEADLINE. **THE GEMMA ROOT, THREE LAYERS** (the wheel census run 2 GREEN, run 1 honest RED — the image ENTRYPOINT trap re-confirmed: oneAPI setvars auto-init → `libsycl.so.9` undefined symbol; `--entrypoint /bin/bash` required on every docker-run arm, the transient-probe law): (1) the kit's SINGLE-geometry assumption is upstream-inherited (the 0.5.6 V1 adapter derives ONE global num_kv_heads/head_size from model_config) while gemma4-31b publishes PER-LAYER specs — `head_dim 256` + `global_head_dim 512`, layer_types 50 sliding_attention + 10 global (config.json; `gemma4.py:591` "Gemma4 uses different head dimensions for sliding vs full attention") — and the 0.30 wheel ALREADY solves the pool side natively: `_align_heterogeneous_kv_block_size` (`interface.py:654` — bumps per-group block sizes until page sizes equalize, records `page_size_padded`) + the runner's per-group `block_sizes` lists (`gpu_model_runner.py:7279-7290`) — so the kv pool geometry is NOT the blocker; the KIT's one-engine-one-shape assumption is; (2) the p628 uniform-row gate's scope is one group too wide — WITHIN a group the row width IS uniform by construction (the gate's real purpose: catch a cross-group mixup before a store misaddresses the pool); (3) the r108w wedge beneath: a wrong-geometry store misaddresses the pool → the stock-lmcache python fallback's blocking cross-device copy under `_lmc_store_lock` → both EngineCore MainThreads block → the 300s watchdog — a WEDGE, not an error, which is why the gate exists and STAYS, repurposed INTRA-group. **THE r396 FIX DESIGN** (fork kit, NO-GPU increment): per-identity attention groups — the upstream object-group blueprint (`KernelGroupIdentity` = kv_size/num_heads/head_size/block_size/dtype; `group_layers_by_identity`; object buckets keyed on (recurrent, sw_size_chunks) so recurrent pages never share an object with attention KV; `_validate_block_chunk_size_config` chunk divisibility) ported fork-native into the in-process kit: the r389 walk extended to bucket attention layers by a fork-form identity (num_kv_heads, head_size, block_size, dtype) per layer spec → ONE LMCache engine per identity (`{ENGINE_NAME}-attn{g}` — the kit already builds multiple engines: the mamba merge + the r390 qsa_idx precedents) with its own kv_shape/register/store/retrieve sets → the failure-propagation laws generalized per group → the chunk LCM law fail-loud at boot (chunk % every group's tokens_per_block == 0 — the 440-vs-880 halving class cannot fire) → the p628 gate repurposed per-group → sliding-window rows stored as-is with correctness proven at the leg (upstream's XPU CI precedent: `hma_swa_correctness` on gemma-3-270m-it, CHUNK 64 < window 512) → **the dense lane = exactly ONE identity → the certified ARC_LMC=0 path byte-preserved**. **UPSTREAM EXTERNAL VALIDATION that the gemma target is solved there**: gemma-4-31B-it is upstream's own validated HMA correctness model ("full layers have a larger head_dim, so vLLM gives the KV cache groups different block sizes" — the heterogeneous-block-size case the object-group model was built for), validated with MTP via separate assistant checkpoints; the upstream validated-models table includes the Qwen3.8-Flash-Next class (the rig incumbent's own family); the XPU CI runs 1- and 2-XPU pods on the same lanes. **CONTEXT ITEMS**: upstream #4247's corruption saga is the MP architecture, NOT ours — but its lessons transfer (the restart requirement: a same-process run never exercises the external path; `completion_tokens == max_tokens` is the cleanest salad discriminator); and the fork kit is now SOLELY fork-owned — upstream v0.5.6 is the LAST in-process tag (isolated to `lmcache/inprocess/` by `032e23da` 2026-10-21, deleted by `5b9db86f` #6254 2026-11-06) — no upstream in-process fix will ever arrive; the upstream templates live in the MP path and are ported fork-native. Hygiene: a pure read-only bank — born-CLEAN, no serve logs, no host-address classes arise, no redaction pass owed; the census run 2 GREEN (the tarball md5 verified both sides in SEPARATE ssh calls), run 1's ENTRYPOINT death preserved verbatim in `run1_red/`; the two as-run census tools banked byte-exact (`r395` md5 `5f53830c`, `r395b` md5 `84a0fbc1`); the six upstream provenance files re-exported canonical-LF from the clone's git objects (`git show cf5f3930:<path>` — pinned-commit bytes, provenance `external/upstream/upstream_head_commit.txt`). **NEXT**: r396 the gemma two-head-size fix (the derived design, NO-GPU kit increment), then the p74k CONVERGED image build (r393 + r396, the improvement-convergence law), then the r394 qwen4 re-leg — the churn-cell gate (pass 1 store → CHURN until native-GPU-prefix eviction → pass 2 local hit 0, external full, THE LOAD FIRES) + the NEW mixed-source arm (local hit at depth X + deeper external tail, MTP-enabled retrieve the sharpest probe) + the LCM assertion + the four re-derived census forms (11/31/11) + the STORES1 guard + the acceptance windows in the r383 band (the r384 determinism law) on the champion env posture unchanged (the r370-established fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba align + the r386 graph posture), then the dense qwen3.8 churn-cell load proof, then the NEW gemma LMC leg (first-ever ARC_LMC=1 boot + the churn-cell gate under the gemma skin law), then the multimodal + compile-lane rungs, P7.8 (the faces battery), P7.9 cert (the WIDENED all-models precondition — the gemma LMC lane joins the set once green), P7.10 the docs-currency final phase (the LAST phase) (r395) (2026-12-08)

## P7.7 r391+r392+r393 — the P7.7b RE-LEG: the repaired kit's FIRST RUNTIME EXECUTION — the r389 walk repair LIVE-PROVEN on the first real boot, the r390 pool-sizing defect LOCATED at its first execution (the honest RED), and the r393 itemsize fix WRITTEN + probe-proven (the p74j image built r391 = p74i 62e9c60c + the 1-file repaired-kit overlay of 12c3fd7c, installed kit md5 f080d912, the serve build c02fa7a2, manifest + kit md5 preflight-verified; build GREEN on attempt 4 after THREE honest build-assert failures each located + fixed + the fix PROVEN before the next attempt: the exact-line vs substring gate distinction — a wrong-indent form passes preflight and fails the image, the 28-space dtype-override line, the 22-form exact-line scratch checker 0 bad; the AST census recording `ast.Tuple` isinstance second-args — replaced with the banked probe's proven form; the bare-kit import violating the resolution-order law — the ENGINE-ORDER form (`_install_src_overrides()` first, then import through the engine path) proven on p74i via probe first; all ten P74J markers GREEN, `R391_DONE 2026-12-08T20:05:56Z`): **THE R389 WALK REPAIR LIVE-PROVEN** (serve.log :369-:371/:386-:388, x2 TP ranks — the lines that NEVER fired in r388): the idx census `LMCache compressed idx layers: 11 (third cache class; block=1152 head=128 tokens_per_state=4 dtype=torch.float8_e4m3fn)` (the r372-established fp8 idx posture recorded in the census), the chunk clamp `Hybrid model: forcing lmcache chunk_size 1024 -> 1152 (mamba tokens_per_page)`, the hybrid mode `LMCache hybrid mode: attn layers=11 mamba layers=31 (fa_gidx=5 ...)` — the r388 dense-fallback form `kv_shape=(41, 2, 1024, 1, 256)` GONE (banked pass-by-absence count 0), the p628 uniform-row raise never fired — plus **THE MERGED MAMBA ENGINE BUILT** (:409/:412, `Mamba engine CPU pool scaled 16 GB -> 8 GB (ratio=2, page_bytes=589824, tokens_per_page=1152 layers=31)` — the r387 max→pad→inject chain held at runtime, GDN + PLE at the IDENTICAL padded page in ONE engine, zero differing-geometry raises; the boot advanced EXACTLY one site further than r388). **THE CENSUS CORRECTION recorded honestly** (the r387-derived expectations were wrong, the derivation's assumption broken): idx layers=11 (not 10 — the MTP draft layer's own QSA indexer is the 11th compressed cache), attn 11 / mamba 31 (not 10/30 — the draft attn + the PLE short_conv mamba; 30 GDN + 1 PLE); two of the 18 FAILs are exactly this class (substance GREEN, form stale — the lines FIRED with 11/31 against the 10/30 pins); the r394 runner re-derives all four census gates from these recorded bytes. **THE LOCATED DEFECT** (cell A, both TP workers ~3 min in, `vllm_v1_adapter.py:1925`): `ValueError: arc r390: cannot size the idx pool: the main engine kv_dtype torch.uint8 carries no element_size` — **torch.dtype objects carry NO `element_size` on this wheel's torch (2.13.0+xpu)**; the r390 guard tripped on `metadata.kv_dtype == torch.uint8` — the fp8-KV storage dtype under the r370-established champion fp8 main-KV posture — the FIRST lane that ever reached the site (the dense lane never enters the idx branch; the r390 code's first runtime execution is what killed it). **CELL B THE LMC-OFF CONTROL GREEN END-TO-END** (18 `R392_B_*_OK`, zero B FAILs): the p74j image + the champion posture + the spec+graph lane all proven — **pool 323,205 tokens EXACTLY the r386/r388 record**, the 3-prompt battery byte-count-identical (Paris 262 / Fibonacci 225 / noble-gases 287, LP_NAN 0 — the r384 determinism law across the image delta), acceptance IN the r383 band (mean 2.59, pos1 0.864, avg 53.1%), W13b banner x2, zero :120 fallback, zero Quantized lines, all LMC-absence proofs zero (KVTIB/REGNB/HYBIB/IDXWALKB/IDXREGB/LOADEVB/STOREWB) — cell A's death is LMC-specific. **THE RUNNER TAIL DEATH honest-recorded**: `line 1348: STORES1: unbound variable` — the A/B record block's unguarded `$STORES1` under `set -u` when cell A dies before the churn cell; the script died after every gate evaluated and the A/B lines printed, before the verdict line — the verdict re-derived from the banked markers (RED GATE_FAIL=18, all 18 the cell A death cascade; the r386 BARGS precedent, no re-run spent), the lost-tail hygiene gates re-derived from banked bytes; the EXIT trap W14 restore GREEN rc=0 (HEALTH_OK 20:32:03Z + GEN_OK); the r394 repair `${STORES1:-NA}`. **THE R393 FIX (+12/−4, one file, the kit adapter)**: the dtype `itemsize` INT attribute (probe-proven on the p74j image BEFORE the fix shipped: uint8=1, bfloat16=2, float16=2, float32=4, fp8_e4m3fn=1, fp8_e5m2=1 — NOT callable), the fail-loud guard KEPT re-pointed to `hasattr(itemsize)`, the latent twin `:1941` (`_idt.element_size()`) fixed in the same edit; the two other `element_size()` sites are TENSOR calls (:1186/:2437), untouched; **WHY THE DEFECT SURVIVED the whole r389/r390 gate set**: the kit repair was a NO-GPU increment — py_compile, ruff, the AST censuses, the form checks, the structure probe all pass code assuming a modern-torch API; the first EXECUTION on the real wheel is what kills it. Law recorded (memory `torch-dtype-itemsize-not-element-size`): any NEW kit code computing bytes from a dtype object uses `.itemsize`; probe new torch-API assumptions on the image BEFORE riding them into a build+boot cycle. Local gates: py_compile OK; ruff = the 12c3fd7c baseline finding set byte-identical (zero new); the banked structure probe re-run GREEN. Hygiene: the bank born-redacted (3 `mq_connect_ip` rig literals → `<rig-addr>`, byte-exact binary-mode, counts 3/3, residue zero, `results/REDACTION-2026-12-08-p77-r392.md`), the tarball md5 verified both sides in SEPARATE ssh calls, the three as-run tools banked byte-exact (r391_build aab6bf69 / r391_ship 06566d92 / the r392 runner 3986995f). **NEXT**: the p74k image build carrying the fixed kit (the improvement-convergence law; kit md5 886a2f89), then the r394 re-leg — the r392 runner with the pins updated + the four re-derived census forms (11/31/11) + the STORES1 guard — the churn-cell gate (pass 1 store → CHURN until native-GPU-prefix eviction → pass 2 local hit 0, external full, **THE LOAD FIRES** — the first actual LMC retrieval on any lane) + the acceptance windows in the r383 band (the r384 determinism law) on the champion env posture unchanged (the r370-established fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba align + the r386 graph posture); then the multimodal + compile-lane rungs, P7.8 (the faces battery), P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase) (r391/r392/r393) (2026-12-08)

## P7.7 r389+r390 — the P7.7b KIT REPAIR WRITTEN: **both r388b-located defects FIXED in the fork kit** — the wrapper-blind classification walk healed (the per-layer `iter_layer_specs()`-convention walk with the compressed `MLAAttentionSpec` as a THIRD class classified BEFORE `FullAttentionSpec`, the subclass trap) and **the compressed QSA idx cache joins the store/retrieve set as the third cache class** (the code-repair increment: NO GPU, NO serve, W14 untouched, no rig contact — every design input a banked byte from the r388b/r387 survey banks; the fork kit `vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py` **+619/−2**, the full 729-line diff banked, `results/2026-12-08-p77-r389-r390-kitrepair/`): **THE R389 REPAIR** — the `UniformTypeKVCacheSpecs` branch comes FIRST and iterates `kv_cache_specs.items()` (the wheel's own convention, "so callers do not have to special-case the wrapper") with per-layer classification: `MambaSpec` → the existing geometry-merge bookkeeping (GDN+PLE identical padded geometry via the r387-banked max→pad→inject chain), **`MLAAttentionSpec` with `tokens_per_state>1` → the idx THIRD class, classified BEFORE the Full/Sliding branch** (`MLAAttentionSpec` SUBCLASSES `FullAttentionSpec` — on the wrong order the 128-wide idx rows join `_attn_layer_names` and the p628 uniform-row gate refires, the exact r388 failure mode via the corrected walk), Full/Sliding → attn + the turboquant capture, anything else (the `CircularBufferSpec` ring — prefix_cacheable False, never a store participant) → skip; cross-layer idx-geometry uniformity enforced at classification; group bookkeeping per group via per-layer flags; **the plain-spec chains kept VERBATIM below the wrapper branch — the dense lane's certified ARC_LMC=0 path byte-preserved** (its groups carry plain spec objects, proven by the cert32 lmc boot records). **THE R390 REPAIR** — `QSAIdxPageConnector` the block-granular connector (one engine chunk == one attention block, the align law asserted at construction; block ids derived from the attn slot mapping `slots//block_size` — the index-share law, ONE block-id space, the QSA pages packed beside the main KV pages; a `unique_consecutive` straddle check fail-loud; the registered-tensor shape law `[blocks, 1, states, width]` enforced at boot — the QSA bind form); `_init_qsa_idx_engine` the mamba-pattern dedicated engine (`{ENGINE_NAME}-qsa_idx`, CPU-only, sync flavor, the CPU pool sized down by the FLOORED attn/idx chunk-byte ratio so the idx horizon ≥ the attn horizon — the attn engine the lookup authority; the `qsa_idx_pool_ratio` override knob); the register three laws (the structural states/width match, the dtype-true row-bytes override — the v136b law, under the fp8-idx posture the spec's bf16 row bytes lie, re-pointed before `post_init`; the index-share block-count law) **+ the register-tail VACUITY guard** (engine built but tensors unwired = boot raise — the exact silent-no-op class r388b located); **the store set on BOTH paths** — the lag path (the certified chain: `kv_role == "kv_both"` the DEFAULT role + `LMC_STORE_LAG` default 1) captures the `"i"` tuple in lockstep with `"a"` and the flush replays **mamba → idx → attn** with the failure-propagation consistency laws (an idx failure drops the request's attn store — no attn row ever banked without its idx row, the attn-hit-implies-idx-hit invariant); the immediate path stores idx FIRST (a failure stays at store time — a clean miss, later lookups recompute — never a request-time load death); the retrieve set rides the same tokens/mask/slots under the lock guard with the equality check (idx ≠ attn retrieved → RuntimeError); **THE LOAD-EVENT INSTRUMENT** `LMCache load event: req=%s attn=%d idx=%d tokens` — fires only when rows actually landed, the non-vacuity proof (lmcache 0.5.6 logs STORE events but has NO INFO-level retrieval event; the r388b dense-lane vacuity showed the `'etriev'` pattern-collision gate cannot see a never-fired load — this line is the re-leg churn-cell gate's instrument). **THE LAG-PATH LAW — the self-caught design error honestly recorded**: the first draft raised a guard on the `_lag` path as "out of scope", but `_lag` gates on `kv_role == "kv_both"` — the DEFAULT role — so the lag path IS the certified chain and the guard would have killed **every qwen4 boot**; caught in the pre-ship diff review, rewired to the lockstep capture + ordered-replay design. **THE PRESERVATION PROOF**: plain groups take the old chains verbatim; `_idx_layer_names == []` on dense → no idx engine ever built, and every new site (engine build, register, lag capture, immediate store, flush replay, retrieve) gates on the engine existing; the only dense-visible deltas = two import names inside the never-entered `has_mamba_layers` block + the additive load-event line (the instrument the dense lane itself lacked). Gates: py_compile OK; ruff = the HEAD baseline finding set + exactly 2 new F821s (the `"MemoryObj"` quoted-annotation forward refs in the new connector, pattern-identical to the mamba connector's own idiom at :1012/:1027); the structure probe GREEN (the connector's 8 methods, the walk isinstance line-order Uniform→Mamba→MLA→Full/Sliding→the plain chains, all nine r390 instruments+guards on disk count=1). **NEXT**: the NEW image build carrying the repaired kit (the improvement-convergence law — the UNCHANGED-p74i pin is r388's record), then the re-leg with the churn-cell gate (pass 1 store → CHURN until native-GPU-prefix eviction → pass 2 local hit 0, external full, **THE LOAD FIRES** — the load-event line = the FIRST actual LMC retrieval on any lane) + the repaired KVTC/KVTIB gate forms + the acceptance windows in the r383 band (the r384 determinism law) — the champion env posture unchanged (the r370-established fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba align + the r386 graph posture) (r389/r390) (2026-12-08)

## P7.7 r388b — the P7.7b idx-cache root-issue survey GREEN — **THE ANSWER: the compressed idx cache MUST join the store/retrieve set** (no tolerance mechanism exists), the r389/r390 fix fully derived from banked wheel bytes + the dense-lane banks, and **THE DENSE-LANE VACUITY DISCOVERED: ZERO actual LMC retrievals have EVER fired on ANY lane** — every recorded "retrieval" line is a config-dump substring collision, and the wheel's own scheduler preemption law makes same-process re-hits structurally unable to fire a load (the read-only research class: NO GPU, NO serve, W14 untouched, docker-run cat/grep over the pinned p74i wheel, zero python execution, the r379 law; the honest two-run record — run 1 RED GATE_FAIL=2, both INSTRUMENT-location defects preserved verbatim in `run1_red/`: `initialize_kv_caches` is not the 0.30 runner symbol (the r387-proven path located by `create_kv_cache_views`), the scheduler symbol is `num_external_computed_tokens` not the connector-protocol `num_external_tokens`; run 2 GREEN GATE_FAIL=0, run 1's substance all banked and HELD): **THE MECHANISM CHAIN every link a banked byte** — (1) the two idx caches (the r387-banked classes re-pinned): the ring `QSAKeyStateCache`→`CircularBufferSpec` (capacity = compress_ratio·cdiv(compress_ratio+num_spec_tokens, compress_ratio) = **8 tokens/block on qwen4**, storage width 140 = key 128 + 12 bf16 MRoPE tail) and the compressed search index `QSACompressedKeyCache`→`MLAAttentionSpec` (`tokens_per_state = compress_ratio = 4`, width 128) — the r388 five-width set decodes FULLY: 128 compressed / 140 ring / 512 main attn k+v (2×head 256) / 196608+573440 GDN+PLE states; (2) `KVCacheSpec.prefix_cacheable` defaults **True** (base class `:165`) — the compressed rows ARE native prefix-hash participants; only `CircularBufferSpec` (`:896`), `KpoolTailSpec` (`:988`), HiSparse override False, and `UniformTypeKVCacheSpecs.prefix_cacheable` delegates per-layer (`:1196-1197`) — a native hit hands the SAME block ids back: attn + compressed + mamba restored intact (`cache_full_blocks` retains content in `cached_block_hash_to_block`); (3) **UPSTREAM-INHERITANCE PROVEN**: the upstream lmcache adapter (`lmcache/integration/vllm/vllm_v1_adapter.py:1047-1099, :1462-1536`) carries the IDENTICAL wrapper-blind walk (bare `isinstance` → `_attn_layer_names`) AND the identical attn+mamba-only store set — the fork kit is upstream-faithful on both defects; the wheel itself documents the bug class and ships the fix pattern (`is_full_attention_spec()` `:1290-1304` — "a bare isinstance check misses groups that carry the wrapper"; `iter_layer_specs` `:1278-1287`); (4) **THE DENSE-LANE VACUITY (the survey's second deliverable, measured from the banks)**: the r249-class `gcount 'etriev'` retrieval gates were defeated TWICE-OVER — the pattern collision (cert32 lmc `retrieve_before=4 retrieve_after=4`, all 4 lines `'retrieve_locations': None` inside the Creating-LMCacheEngine config dumps; r30 identical, 4/4 config) AND the wheel's preemption law (scheduler `:931-972`: the local native hit computed FIRST, `get_num_new_matched_tokens(request, block_aligned_local)`; remote ≤ local → `num_external_computed_tokens = 0`, "loads nothing external") — same-process re-hits with blocks resident can NEVER fire an LMC load; r30's own summary recorded the missing cell honestly ("churn → N/A — no eviction pressure"); the store path is real (store_lines=168) and the aa1==aa2 byte-identity holds as recorded — but it proves the NATIVE path, not the LMC load path; **the LMC LOAD path is untested on EVERY lane and the idx question was never put to the test anywhere**; (5) **WHEN A LOAD FIRES** (external > local: cross-restart/post-eviction): the external region's GPU blocks are freshly allocated for EVERY group (allocate_slots's `num_external_computed_tokens`; the simple_kv_offload reference `gpu_ext_start = num_computed_tokens // g_block_size`, leading-N per group, `num_external_tokens % hash_block_size == 0` asserted), the kit fills attn+mamba only, and the scheduler EXEMPTS the async-load range from the pool zeroing (`:1229-1238` "Skip zeroing of the blocks the async load will [fill]" — positional, across all groups) — the external region's idx rows hold **ARBITRARY FREED-BLOCK RESIDUE, UNZEROED**: real residue scores real positive values (`score += max(dot, 0)` clips at zero but residue is not zero), residue can WIN topk slots, the QSA attention gathers VALID main-KV rows at WRONGLY-SELECTED positions → **silent quality corruption — never NaN, never a crash**, the exact insidious class the NaN gates cannot catch; (6) **the ring is safe by construction**: prefix_cacheable False (never a native participant), and the alignment law (`tokens_per_state` alignments enforced, hash-block-aligned external suffixes) forces every hit boundary onto compress_ratio boundaries — the boundary group starts fresh, its ring rows written by the re-hit's own forwards; reopen only on a spec change breaking the alignment law. **THE DERIVED FIX**: r389 the per-layer `(name, spec)` walk (the wheel-shipped `iter_layer_specs()` pattern; plain-spec groups byte-preserved — the dense lane's certified ARC_LMC=0 path untouched; **`MLAAttentionSpec` (compressed, tokens_per_state=4) classified as a THIRD class** — it must NOT join `_attn_layer_names` or the p628 uniform-row gate fires again on the 128-width rows) + r390 the store/retrieve-set extension (the compressed caches as the third cache class, per-layer named tensors `{prefix}.compressed_key_cache`, chunk→row = tokens/4 — 1600-token chunk = 400 rows, clean integer mapping) + the kit's own fail-loud INFO load-event line (lmcache 0.5.6 logs STORE events but has NO INFO-level retrieval event — the re-leg's non-vacuity instrument) + the four located defects honest-recorded (the r389 walk, the r390 store set — both upstream-inherited; the `tools/ar/r249_lmc_mx_interop_e2e.sh:328` pattern-collision gate — the re-leg gates replace it with the load-event form, the shipped-generator repair at its next lawful edit point; the r388-recorded KVTC/KVTIB gate forms). **THE RE-LEG CHURN-CELL GATE DESIGN (the non-vacuous LMC-only gate — the end-to-end telemetry law)**: pass 1 long prompt (store events fire), CHURN: fill the pool until the probe's blocks evict from the native GPU prefix cache (the LMC CPU store, 16 GiB LRU, survives), pass 2 — local hit 0, external full, **the load FIRES**: capture the store events, the kit's load-event line, the eviction proof (native-hit counters), the LMC-served byte-identity vs the native-path record, the acceptance windows in the r383 band (the r384 determinism law), hygiene + environ census — on the champion env posture (the r370-established fp8 main-KV + the r372-established fp8 idx) unchanged, a cross-restart variant OUT of scope (local_cpu-only store dies with the process — recorded as a future lane). Hygiene: a pure read-only bank — born-CLEAN, no host-address classes arise, no redaction pass owed; both as-run tools banked byte-exact (md5 `dcfe7385`/`944e772a`), the two tarballs md5-verified both sides in SEPARATE ssh calls (r388b) (2026-12-08)

- **the bank** — `results/2026-12-08-p77-r388b-idxsurvey/` (81 SUMS
  members: run 2's Q8-Q12 captures — the base-class prefix_cacheable
  defaults, the zeroing law `needs_kv_cache_zeroing = has_mamba_layers
  or has_mixed_precision_kv_cache` + its 10 consumption sites, the
  runner `create_kv_cache_views` + `_zero_kv_blocks_kernel`, the
  400-line scheduler external flow with the async-load zeroing
  exemption, the upstream adapter census + register/load bodies —
  plus `run1_red/` 55 files verbatim (Q1-Q7: the six spec-class
  bodies, the external census, the simple_kv_offload reference,
  allocate_slots/free/cache_full_blocks, the pool-init census,
  iter_layer_specs/UniformTypeKVCacheSpecs/from_specs/has_mamba, the
  QSA model-side sites + write path, the lmcache log forms) + the two
  as-run tools + VERDICT + instruments + SHA256SUMS all-OK).
- **NEXT** — the r389 classification repair + the r390 store-set
  extension (the fork kit, both against the banked wheel bytes), then
  the re-leg on a NEW image build (the improvement-convergence law)
  with the churn-cell gate, then the multimodal + compile-lane rungs,
  then P7.8 (the faces battery), P7.9 cert (the WIDENED all-models
  precondition), P7.10 the docs-currency final phase (the LAST
  phase).

## P7.7 r388 — the P7.7b LMCache serve leg run 1 **HONEST RED (GATE_FAIL 16 true + 1 false)** — THE FIRST-EVER qwen4 LMCache boot attempted, the LMC-on cell A died at the fork kit's own p628 fail-loud gate ~3 min in, and the leg's real deliverable is **THE DISCOVERY: the kit's group-classification walk is wrapper-blind** — the vLLM 0.30 group assembly wraps each KV-cache group's spec in `UniformTypeKVCacheSpecs` (a frozen dataclass holding the per-layer `kv_cache_specs` dict, built at `kv_cache_utils.py:1233/:1243`), the wheel's own iteration goes through `iter_layer_specs()` (`kv_cache_interface.py:1278`, "so callers do not have to special-case the wrapper" — `has_mamba_layers` :1513 uses it, True on qwen4), but the fork kit's hybrid walk (`lmcint/vllm_v1_adapter.py:1343-1364`) does RAW `isinstance(group.kv_cache_spec, MambaSpec)` on the WRAPPER — matched NOTHING on qwen4 (`attn_names=[]`, `mamba_names=[]`, `_mamba_group_idx=None`) → NO hybrid-mode line, NO chunk forcing, NO merged mamba engine, the metadata fell back to the DENSE form (`kv_shape=(41, 2, 1024, 1, 256)` = 40 target + 1 MTP draft all as uniform hd256; `kv_layer_groups_manager=None`), and the p628 census's own fallback (`_gate_names = _attn_layer_names if ... else list(kv_caches)`, :1855-1859) walked EVERY raw tensor → the five-width set **[128, 140, 512, 196608, 573440]** (196608=96×2048, 573440=280×2048 the mamba-state axes) → the uniform-row raise at :1869, both TP workers dead at 17:05:33Z. The dense lane (qwen3.8-27b) never hit this — its groups carry PLAIN spec objects; the wrapper is the 0.30 hybrid-manager form the qwen4 lane exercises first. The honest record held (no gate fudged): cell A composed every posture line first — the champion env (the r370-established fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba align) + the r383 spec flags + IEXP_W13B=1 + the r386 graph posture + ARC_LMC=1, the connector BUILT and INITIALIZED (the `LMCache initialized for role` banner x2, `engine_id='arc-p40'`, `kv_buffer_device='xpu', kv_buffer_size=1e9`, the `mamba_pool_ratio 2` consumed from the extra_config), the pool line **316,888 tokens printed BEFORE the walk death** → **THE LMC MEMORY COST MEASURED: −6,317 tokens vs the LMC-off control** (cell B 323,205 — the r386 record EXACTLY; the A/B axis LMC-only held). Cell B GREEN end-to-end: acceptance [mean 2.56, accepted 112/216, avg_pct 51.9, pos1 0.8470] — the r384 determinism record reproduced on a THIRD separate boot; banner x2, fallback 0, speculator capture x2, FULL posture, 4/4 spec args, 4-pid environ census with ZERO LMCACHE_* lines + the kit inert under ARC_LMC=0 (zero register/hybrid/connector lines) — the control proves the leg's environment. The r387-survey corrections recorded honestly: **HELD** the max→pad→inject chain (zero differing-page-geometry raises, GEOMETRY_OK — the load-bearing answer was right), **BROKE** the derived register census (10 attn tensors + merged mamba) — NOT a wrong census, an unreachable one: the classification walk feeding it is wrapper-blind; the survey verified the SPEC CLASSES but never the GROUP-SPEC WRAPPER the 0.30 assembly puts them in; and the p628 gate behaved exactly as designed (fail-loud at boot, never at request time) — its message text describes the gemma4 case it was written for, the qwen4 firing is the FALLBACK census over unclassified tensors (the 10 main attn rows ARE uniform). The instrument defects, all honest-record + re-leg repairs: (1) the KVTC gate grepped the dict form while the args echo carries the OBJECT form `KVTransferConfig(kv_connector='LMCacheConnectorV1', ...)` — the flag DID reach the CLI (the connector built); (2) the cell-A environ census ran after the engine died (pids=2 dying, an artifact — cell B's 4-pid census the reference); (3) **R388_B_LMC_ABSENT was a FALSE FAIL** — the KVTIB test line (`tools/r388_lmc_ab.sh:894`) missing its closing `]` before the continuation, `[` errored exit 2 → the `||` branch fired; substance GREEN on the banked bytes (0 LMCacheConnectorV1 lines = the knob-off proof held); true gate count 16, verdict class unchanged. **THE DERIVED FIX (r389, fork-owned kit code)**: walk the per-layer `(name, spec)` pairs — `iter_layer_specs()`-equivalent (a `UniformTypeKVCacheSpecs` group iterates `kv_cache_specs.items()`; plain-spec groups keep the current behavior, the dense lane's certified path byte-preserved), classify per layer, the group bookkeeping per group as today. **THE OPEN QUESTION named before the re-leg (r388b, the telemetry law)**: the QSA idx cache is a COMPRESSED STATE cache (`compress_ratio = tokens_per_state`, states written only during the attention forward) — externally-hit tokens are never re-processed, so idx states cannot be re-derived: if the store covers only main attn + mamba, a warm re-hit may retrieve main-KV+mamba while the idx blocks hold garbage → corrupted outputs; the r388b survey (read-only, the r382/r385/r387 class) settles whether idx must join the store/retrieve set BEFORE the re-leg (the warm-rehit byte-identity gate the empirical catch). Hygiene: zero oom/kernel-fault lines, the EXIT-trap r262 W14 CLEAN restore rc=0 (HEALTH_OK + GEN_OK, the qwen3.8-flashnext identity), the bank born-redacted (the two `mq_connect_ip` rig literals → `<rig-addr>`, byte-exact binary-mode, 2/2, residue zero — `results/REDACTION-2026-12-08-p77-r388.md`), the tarball md5 verified both sides in SEPARATE ssh calls, the as-run runner banked byte-exact (md5 40a94f9f...; ZERO serve delta — ARC_LMC=1 is the base script's own knob, the r386 build c02fa7a2 UNCHANGED) (r388) (2026-12-08)

- **the bank** — `results/2026-12-08-p77-r388-lmc-red/` (41 SUMS
  members: both cells' boot/serve/pool/spec-metrics/environ/probe/
  throughput captures, the LMC window + register window, the
  draft-load window + idx records, the A/B record (ab_pool_delta
  −6,317), markers, the four wheel-source derivation reads
  (`wheel_iter_layer_specs.txt` 31 lines, `wheel_has_mamba_property`,
  `wheel_uniform_type_class`, `wheel_uniform_type_sites` — the
  wrapper-blind chain's every link banked), the hygiene scans, the
  w14_restore log, the as-run `tools/r388_lmc_ab.sh` byte-exact,
  VERDICT + instruments + SHA256SUMS all-OK over the born-redacted
  bytes).
- **NEXT** — the r388b idx-cache survey (read-only: the wheel's QSA
  attention forward + the scheduler's external-hit block allocation
  across cache groups), then the r389 classification repair + the
  idx decision, then the re-leg on the repaired kit (a new image
  build carries the kit fix — the improvement-convergence law; the
  UNCHANGED-p74i pin is r388's record); then the multimodal +
  compile-lane rungs, then P7.8 (the faces battery), P7.9 cert (the
  WIDENED all-models precondition), P7.10 the docs-currency final
  phase (the LAST phase).

## P7.7 r387 — the P7.7b LMCache interop pre-leg survey GREEN — THE FIRST-EVER qwen4 LMCache BOOT'S DESIGN DERIVED from recorded values without a GPU leg (the r382/r385 read-only research class: NO GPU, NO serve, W14 untouched; docker-run cat/grep over the pinned p74i wheel + the staged checkpoint, zero python execution, the r379 law; the honest three-leg record — run 1 RED GATE_FAIL=2 on the hardcoded kv_cache_utils path, the 0.30 wheel holds the module at `vllm/v1/core/` — the repair locate-by-content the r385 T0 pattern, `run1_red/` preserved verbatim; run 2 GREEN R387_LMCSURVEY_DONE 2026-12-08T16:33:26Z; the r387b follow-up GREEN R387B_FOLLOWUP_DONE 16:35:00Z with its own two instrument defects recorded — the run-2 `.pyc` capture, the Q9 wrong-module read (an unexpected gain: the `SlidingWindowMLASpec`/`KpoolTailSpec` class census) — plus the three closing captures that finished the chain: the platform padding region + the abstract spec-construction injection + the wheel-wide `mamba_page_size_padded` census): THE INSTALLED SURFACE (lmcache `0.5.6+arc1`; ALL SEVEN kit md5s byte-identical between the p74i image and the fork tree — the kit unchanged since r253, PROVEN on the image the serve leg boots); THE SPEC CLASSES (the qwen4 QSA attention publishes **FullAttentionSpec** `amd/qsa.py:319` — covered by the kit's attn-name walk; the QSA idx cache publishes **MLAAttentionSpec** `qsa_cache.py:867` — INVISIBLE to the kit's Mamba/Full/Sliding classification, never in the uniform-row census nor the mamba merge; ONE attn row width for the whole model, the r383-banked warmup `head=256 nqh=8 nkvh=1 page=1152` — the gemma4 two-head-SIZE structural refusal does not apply); THE FACTORY HMA GATE (`factory.py:55-56` `hma_enabled = not disable_hybrid_kv_cache_manager` + `supports_hma_config` — the qwen4 lane boots HMA-enabled, the fork `lmcache_hma_connector` the dense-lane-certified support); THE REGISTER INPUT (`gpu_model_runner.py:7474`, the dense record form "17 attn tensors (engine expects 17 layers)"); THE LAYER CENSUS (num_hidden_layers 40, head_dim 256, layer_types = 10 full_attention + 30 linear_attention + 1 draft full riding index-share per the r383 `:2206` warning); and **THE LOAD-BEARING ANSWER — the max->pad->inject chain** (the open question this survey existed to answer: whether the TWO mamba spec classes — GDN `MambaSpec(shapes=get_gdn_mamba_state_shape..., block_size=-1)` + the PLE short_conv `MambaSpec(shapes=get_ple_mamba_state_shape..., block_size=-1, tp_replicated=True)`, whose `page_size_bytes` "may exceed the GDN spec" — reach the kit's walk with DIFFERING geometry and trip its "Mamba groups with differing page geometry are not supported" raise): `interface.py` :868-875 takes ONE max `mamba_page_size` over BOTH spec classes (the explicit comment "Qwen4Exp has multiple Mamba state layouts with different sizes"), align mode sets `mamba_block_size = block_size`, the padding sets `mamba_page_size_padded = attn_page_size` (the r383-banked "Padding mamba page size by 2.86%" line fires ONCE for the whole mamba side), and **`abstract.py` :69-70 — EVERY mamba layer's own `get_kv_cache_spec` injects the padded scalar into its MambaSpec** (`page_size_bytes` returns `page_size_padded` when set, asserting it covers the native max) — GDN and PLE both publish page_size_bytes = the padded 1152 and the same block_size: **IDENTICAL geometry at the kit's walk; the merge raise CANNOT fire on qwen4.** The two-layout problem is solved natively by the wheel, and the kit's merge was built for exactly this shape ("split the recurrent layers across several groups with identical specs — merge them into one logical mamba engine"); corroborating sites: the XPU platform's own re-pad (`xpu.py:420-435`) + the shared_page normalization (`interface.py:742-764`). THE DERIVED SERVE-LEG DESIGN (zero fork edits): cell A the champion env posture (the r370-established fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba align) + the r383 spec flags + IEXP_W13B=1 + the r386 graph posture + **ARC_LMC=1** (the serve script's model-agnostic LMC block: the certified 10-var LMCACHE_* chain + the kv-transfer-config JSON with mamba_pool_ratio 2), cell B the r386 cell-A posture VERBATIM (LMC-off) — the A/B isolation; the expected register census: 10 attn tensors + 30 mamba tensors -> ONE merged mamba engine + 0 idx-cache tensors visible + 0 draft tensors; EIGHT capture points named BEFORE the leg (the kit register lines, the mamba merge construction + chunk-size forcing, the P628 uniform-row gate absent, the pool delta vs the r386 323,205, the acceptance windows in the r383 band both cells — the r384 determinism law, the W13b banner + capture census holding under LMC, the LMC warm re-hit byte-identity — the N2/N4-class law, the hygiene + process-environ census ARC_LMC=1) (r387) (2026-12-08)

- **the bank** — `results/2026-12-08-p77-r387-lmcsurvey/` (87 SUMS
  members: the 54-file survey bank (the wheel + checkpoint captures
  incl. the closing padding/abstract/padded-sites trio), `run1_red/`
  26 files preserved verbatim + `logs/` (leg.log + run1_red_leg.log +
  followup.log), the two as-run tools byte-exact (`0a3aec10` the
  repaired survey + `b60a6919` the follow-up), VERDICT + instruments +
  SHA256SUMS all-OK over the born-CLEAN bytes — a pure read-only
  bank, no serve logs, no redaction pass owed; the tarball md5
  `ee1b49e3...` verified both sides in SEPARATE ssh calls).
- **NEXT** — the P7.7b LMCache serve leg: cell A the derived posture
  with ARC_LMC=1 on the UNCHANGED p74i image (the FIRST-EVER qwen4
  LMCache boot), cell B the r386 posture verbatim, the eight capture
  points; then the multimodal + compile-lane rungs, then P7.8 (the
  faces battery), P7.9 cert (the WIDENED all-models precondition),
  P7.10 the docs-currency final phase (the LAST phase).

## P7.7 r386 — THE FIRST INTEL-GPU SPECULATOR CAPTURE GREEN: the spec+graph SERVE leg landed the r385-derived posture end-to-end — the W13b fused draft loop replaying inside ONE captured FULL graph, with BYTE-IDENTICAL generations vs the eager fallback (the strongest correctness signal, deterministic per the r384 law) and **ab_pool_delta = 0** (the graph pools + the 107-size captures + the speculator graphs cost ZERO KV-cache tokens — the r384 0.63 GiB unattributed residue now attributed to the graph-pool headroom). The honest two-run record: run 1 refused at PREFLIGHT with zero GPU spend (the qsa_cache UNIFORM_BATCH pin grepped a literal `[` under BRE — a character class, the r383 form-law; the pin re-derived from the r385 bank's own recorded bytes and re-verified at count 1), run 2 the full two-cell leg whose as-run verdict line reads RED GATE_FAIL=1 on exactly ONE instrument gate — the cell-B args counter initialized and tested `ARGSB` but incremented a third name, so it could only read 0 (cell A's identical gate passed 4/4 live); the gate's SUBSTANCE re-derived GREEN on the banked bytes (the `serveB.log:23` api_utils args line carries all four spec-field forms, 4/4), the repaired instrument (`BARGS_N`) proven executably both directions and banked alongside the as-run bytes; every other gate GREEN on both cells. THE SEVEN CAPTURE POINTS, every value from recorded bytes: (1) the posture line `cudagraph_mode=FULL_DECODE_ONLY` with the full r26 107-size ladder x4 (APIServer + both workers + EngineCore) — THE RESOLUTION-SURVIVED PROOF, the composite min UNIFORM_BATCH did not downgrade it; (2) the `W13b fused draft decode armed` banner x2 TP ranks, install-failures 0, relaunch-refusals 0; (3) the capture census from THIS run's bytes — `Capturing model for speculator...` x2 ranks (THE CELL-C LAW SATISFIED), the speculator PREFILL manager 54 sizes + DECODE manager 27 sizes, both x2 under `graph_exec_doublebuffer` (the P6.35 D1 shared-pool machinery composing with the speculator), the target FULL bars, the gdn fastpath exercised under capture (n=768 p50=0.51ms); (4) the `:120` fallback warning ABSENT on cell A (the fused-path gate — the unsupported set EMPTIED under the W13b patch) while cell B reproduces the r383 fallback x1 — the A/B isolation perfect (A banner=2/fallback=0, B banner=0/fallback=1); (5) the acceptance windows IN the r383 band both cells (A mean 2.70/2.32 pos1 0.864/0.821; B 2.69/2.42, 0.861/0.833 — the band gate GREEN, the r384 determinism law making the fused path's in-band acceptance the W13b closure's correctness proof); (6) the fixed-residue split: cell A pool = cell B pool = **323,205** tokens exactly (the r383 spec record IDENTICAL under the full graph posture); (7) the timed face BANKED never gated (battery-window throughputs A 11.8/6.4 vs B 9.8/8.4 tok/s, probe-scale — the acceptance→wall-clock axis stays P7.8's deliverable). The champion axes all held under graphs: the r370-established fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + the spec geometry 1152/2.86% + ZERO Quantized lines + `CompilationMode.NONE` (the r24/p32 compile law intact — mode stays none, capture-replay changes no kernels) + the process-environ census (IEXP_W13B=1 + VLLM_XPU_ENABLE_XPU_GRAPH=1 across the serve processes, and ZERO IEXP_W13B lines on cell B — the r386 serve delta's default-identity at the process level: the ONE opt-in passthrough line, serve build c02fa7a2 = the r383 build + 1364 bytes, the r383 bytes restorable at `.r383bak`). Hygiene: zero oom/kernel-faults/tracebacks, the EXIT-trap W14 restore rc=0 (HEALTH_OK + GEN_OK, the qwen3.8-flashnext identity), the bank born-redacted (the two `mq_connect_ip` rig literals + the seven uvicorn access-log client lines → `<rig-addr>`/`<client-addr>` tokens, byte-exact binary-mode, residue zero) (r386) (2026-12-08)

- **the bank** — `results/2026-12-08-p77-r386-specgraph/` (41 files:
  the as-run `leg.log` with the RED verdict line verbatim, the
  run-1 preflight refusal, both cells' serve logs born-redacted,
  the capture window + draftload window + idx records + process
  environs + spec metrics + throughput + probe outputs + markers,
  the ab_compare record, VERDICT + instruments + SHA256SUMS over
  the redacted bytes); the four as-run tools banked byte-exact
  (the AS-RUN runner md5 967c0069 + the repaired instrument
  1756823f + the serve delta 21eed98d + the redaction pass
  36bf2b6f).
- **NEXT** — P7.7b: the LMCache interop lane on the spec+graph
  posture, then the multimodal + compile-lane rungs, then P7.8
  (the faces battery — the first cert-class wall-clock numbers on
  THIS posture), then P7.9 cert (the WIDENED all-models
  precondition), then P7.10 the docs-currency final phase.

## P7.7 r385 — the spec+graph lane pre-leg survey GREEN, THE SERVE-LEG DESIGN DERIVED from recorded values (the r382 survey class: a pure read-only research leg — NO GPU, NO serve, W14 untouched; docker-run cat/grep over the pinned p74i wheel, zero python execution, the r379 law): the four-run honest instrument record (run A the main survey GREEN; follow-up run 1 RED on its OWN instrument — a `[ -gt 100 ]` threshold tripped on a SUCCESSFUL 71-line capture, the wheel's autoregressive/cudagraph_utils.py is a THIN SUBCLASS whose parent holds the machinery, every capture banked verbatim + the corrected run 2 GREEN capturing the parent + the cg-support probe GREEN), the fused-path law (speculator.py :101-126: standard MTP requires EVERY builder's `supports_draft_decode_metadata_update` else the r383-banked :120 fallback; the fused loop :605-645 builds metadata ONCE then per-step `update_draft_decode_metadata` INSIDE one captured FULL graph — the wheel's own reference pattern banked at triton_attn.py:102), THE CELL-C LAW (model_runner.py :1001/:1009: the target's `needs_capture()` False → the capture block returns early → `speculator.capture()` NEVER RUNS — target graphs off = speculator graphs nonexistent; the posture is all-or-nothing through `VLLM_XPU_ENABLE_XPU_GRAPH`), THE LOAD-BEARING cg-support answer (the qwen4 composite min = UNIFORM_BATCH — QSAMetadataBuilder :602 declares it, the enum's own spec-decode class; TritonAttn declares ALWAYS + the update flag; `resolve_cudagraph_mode_and_sizes` does NOT downgrade FULL_DECODE_ONLY — the r383 leg never exercised this, the spec+graph cell resolves it first), and the XPU-graph experimental warning (:309) a WARNING ONLY never a gate — the TP2 proof is the dense lane's banked r26 record (pos1 0.9122 under FULL graphs); the derived design: ZERO fork edits (the in-tree IEXP_W13B vehicle patches QSAMetadataBuilder — the arm independent of the r384-closed W13 draft-quant), the r383-class serve-script delta (an env-gated `--compilation-config` with `mode:none` + `cudagraph_mode:FULL_DECODE_ONLY` + the r26 107-size ladder — the r24/p32 compile law NOT reopened: capture-replay changes no kernels), the cell posture = the champion env (the r370-established fp8 main-KV + the r372-established fp8 idx) + the r383 spec flags + IEXP_W13B=1 + the graph flag, and SEVEN capture points named BEFORE the leg (the posture line, the W13b banner x2, the speculator capture bars + sizes census, the fallback warning ABSENT as the gate, the acceptance windows in the r383 band — a drop = the wrong-logits family = RED, the r384-named fixed-residue split re-attributed against the NEW graph-pool consumer, the r384-named timed face) (r385) (2026-12-08)

- **the bank** — `results/2026-12-08-p77-r385-graphsurvey/` (58 files:
  the whole speculator.py 1006 lines, the parent cudagraph_utils.py
  1026 lines, qsa_cache.py, config/compilation.py 1599 lines,
  model_runner.py 2345 lines, the flag/support census, the caller
  regions, the enum region, the four-run honest record + the four
  as-run tools banked byte-exact); all captures with EMPTY .err
  sides; born-CLEAN (no serve logs — the host-address classes cannot
  arise); the tarball md5s verified both sides in separate ssh calls.
- **the enum + resolver semantics** — `CUDAGraphMode.
  FULL_DECODE_ONLY = (FULL, NONE)`: decode FULL, prefill NONE (the
  target prefill stays eager — the r364-lawful posture); the
  speculator's decode manager downgrades `decode_mode()==FULL →
  FULL_DECODE_ONLY` (PIECEWISE never reaches draft decodes; the
  fork's speculator_full_capture.py coercion composes BEFORE it —
  the defect-a law). `use_breakable_cg` False on this posture (no
  piecewise phase). The shared graph pool = the fork's
  graph_exec_doublebuffer composition point.
- **NEXT** — the r386 spec+graph SERVE leg: the derived posture on
  the UNCHANGED p74i image, the r383-class serve-script delta
  (backup + md5 + bash -n + the default-identical proof), the boot
  + the seven capture points, then P7.7b LMCache interop.

## P7.7 r384 — the P7.7 deep analysis GREEN: THE W13 DRAFT-QUANT DECISION CLOSED on the measured arithmetic — the dense-arm recovers at most **2.38%** of the spec pool cost (the TP2-split reading; 4.76% at the replicated bound — the close holds at BOTH) against the **~10%-class e2m1-K acceptance risk** (the k-precision law): the qwen4 draft is EXPERT-DOMINATED (the dense class is 11.7% of the 0.849 GiB draft weights; the routed experts are checkpoint-native block-fp8 at inter 512 — the dense-lane W13 arm's ~55 MiB/rank value was qwen3.8's all-dense GDN draft geometry, which does not transfer), THE ACCEPTANCE DETERMINISM RECORD (both r383 runs identical at every position: 72 spec steps, 61/34/17 accepted at pos 1/2/3, 112/216 — the probabilistic draft sampler degenerates under the temp-0 battery → single-run A/Bs suffice for the spec lane), the acceptance decomposition (marginals 0.847/0.472/0.236, conditionals 0.847/0.557/0.500, mean acceptance length **2.5556** per-run aggregate, pos1 0.847 vs the dense-lane r22a 0.882 the same band, the delivered arithmetic 112 accepted + 72 bonus + 8 non-spec = 192 = 3×64 EXACT, **k=3 CONFIRMED** at +0.236 tokens/step marginal), and the memory decomposition closing exactly (the −251,414 spec cost = the FIXED 1.05 GiB/GPU = 200k tokens + the per-token +901 B = 52k; per-token 6545 B spec-on vs 5643 B champion at the r370-established fp8 main-KV posture), with the experts-arm DEFERRED (block-fp8→mxfp4 would free 11.5% of the spec cost — the P7.8 faces' capacity evidence decides; the vehicle in-tree via the mtp.py draft-quant plumbing, the repack path NOT: the online lane structurally refused on checkpoint-quantized layers, the r378 composition law) and the two capture points named BEFORE the next leg (the fixed-residue split, the timed face); a PURE analysis leg (no GPU, no serve, W14 untouched) over the r383 banked bytes + a header-authoritative safetensors census of the staged FP8 checkpoint under the host python3 (r384) (2026-12-08)

- **the census record** — 1565 mtp tensors re-proven (the r382 count),
  the byte classes measured from the safetensors `data_offsets`
  (header-authoritative, no numel arithmetic): dense-bf16 101.70 MiB
  (29 tensors: the fc pair, the QSA self_attn incl. the indexer, the
  HC matrices, the shared expert, the router, the norms) +
  routed-expert weights 805,306,368 B block-fp8 (768 = 256×3, gate/up
  [512, 2048] + down [2048, 512], the [128,128] scales [4,16]/[16,4])
  + scales 0.19 MiB; draft total 0.849 GiB. The shared surface
  re-proven from the same headers: ZERO mtp.embed_tokens /
  mtp.lm_head tensors — the main model's [248320, 2048] BF16 pair
  (1,017,118,720 B each) is the draft's surface at load (a copied pair
  would overshoot the measured fixed cost). The r379 record's fused
  gate_up [256, 1024, 2048] is the SAME inter-512 weights in the
  2×512-stacked view — the records agree.
- **the honest three-attempt census** — the shared-surface check
  refused twice on the embed-name form (the exact-name check, then the
  `model.`-prefix guess; the actual wrapper path is
  `model.language_model.embed_tokens.weight`, found by a direct header
  probe, fixed to the suffix match) — the refusal path proven working,
  no partial banks; the output md5 verified both sides in separate ssh
  calls; the analysis asserted every window identity (mean =
  1+accepted/steps, Avg% = accepted/drafted, per-position = rate×steps,
  the cross-run identity, the memory split closing to the measured
  delta) — FAILS=0.
- **the record** — bank `results/2026-12-08-p77-r384-accept-analysis/`
  (the 28-line analysis record + the census + the two window captures
  + the two as-run tools); the W13 reopen conditions recorded (a
  deeper draft `mtp_num_hidden_layers > 1`, or a ~10× per-token
  KV-cost drop); NEXT the spec+graph lane (the draft-cache-hash
  factor + the r24 compile law), then P7.7b LMCache.

## P7.7 r383 — THE FIRST INTEL-GPU qwen4 MTP BOOT GREEN at run 2 (the honest two-run record, run 1 RED preserved verbatim in `run1_red/`): the draft booted through the fork's own `Qwen4ExpMTP` end-to-end on the champion env posture (the r370-established fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + `--mamba-cache-mode=align`), THE FIRST INTEL DRAFT ACCEPTANCE MEASURED (the generating windows mean acceptance length 2.45–2.67 at k=3, first-position rate 0.818–0.884, both runs agreeing; the 3-prompt battery 3x PROMPT_OK coherent through the draft+verify path), the pool A/B = 323,205 spec-posture tokens (MEASURED IDENTICALLY in both runs) vs the champion identity 574,619 EXACTLY (the EIGHTH consecutive) — the measured spec memory cost −251,414 tokens (−43.7%), the capacity-vs-acceptance trade the P7.7 tuning axis; the serve build = the r372 bytes + ONE default-identical delta (the `ARC_SPEC_INDEX_SHARE` knob, md5 3039353f, +882 bytes, the `${:-}` set -u-safe form, the r372 bytes restorable from `serve_arc_b70.sh.r372bak`), zero fork edits, zero staging (r383) (2026-12-08)

- **the run-1 RED honest record, and the laws it born** — run 1
  proved the spec core live (health-200, the composed CLI JSON in the
  args echo 4/4 fields, the battery coherent, acceptance recorded) and
  went RED on two defect classes both fixed in run 2's bytes: (1) the
  delta's `set -u` bug — the knob condition was a bare
  `$ARC_SPEC_INDEX_SHARE` reference, the serve script runs `set -u`
  and never defaults the var, so every knob-UNSET boot died `unbound
  variable` and cell B never launched; THE LAW: a proof harness must
  replicate the TARGET SCRIPT'S OWN shell posture (the delta's
  posture-less proofs passed while the live script was fatal); the v2
  knob is the `${:-}` form + the SETU proof + the runner preflight
  byte-checks the FORM. (2) the instrument's wheel-form gates — the
  fork-draft boot surface is `Resolved architecture: Qwen4ExpMTP`
  (model.py:692) + `Overriding draft model max model len from 1048576
  to 262144` (speculative.py:1651), NOT the wheel's dense-lane
  `Loading drafter model...`/proposer-share lines (all four recorded
  0, banked expected-absent); the spec geometry is attention block
  1152 + the 2.86% padding (vs the champion's 1088/1.49% at spec-off)
  — every gate re-derived from run 1's recorded bytes. A third
  instrument fix en route: the knob-form preflight `grep -c` carried
  `[` in a BRE — a character class, not a literal — the
  refused-at-preflight launch (no GPU touched) proved the refusal
  path and the `grep -F` fix.
- **the boot record** — the recipe command lawful as-is:
  `ARC_SPEC=3 ARC_SPEC_INDEX_SHARE=1` composes
  `{"method":"mtp","num_speculative_tokens":3,"draft_sample_method":"probabilistic","index_share_for_mtp_iteration":true}`
  (the P6.17-certified draft sampling + the recipe field); the knob's
  boot proof is the api_utils non-default-args echo (the
  SpeculativeConfig repr is hardcoded to 3 fields at :1952-1966);
  the EngineCore echo `speculative_config=SpeculativeConfig(method='mtp',
  ..., num_spec_tokens=3)`; the draft-KV-group warning
  (kv_cache_utils.py:2206) + the fused-multi-step fallback
  (speculator.py:120, the QWEN4_EXP_EXP_QSA_STATE backend) recorded as
  the graph lane's own axis.
- **the acceptance record** — the wheel's periodic `SpecDecoding
  metrics:` line (v1/spec_decode/metrics.py:120) on every window,
  every line banked (`spec_metrics_cellA.txt`, both runs): generating
  windows mean 2.45 (32/66, rates 0.818/0.455/0.182) and 2.67 (72/129,
  0.884/0.488/0.302) in run 2, 2.62 twice in run 1 — first-position
  0.818–0.884, Avg Draft acceptance 48.5–55.8% (the warmup 0-window
  and the idle-tail window banked but excluded from the headline); a
  small-sample first measurement, the A/B axis every later spec rung
  tunes — the W13 draft-quant decision's arbiter (the dense-lane
  reference class: r22a pos1 0.882; the r24 compile law).
- **the champion identity + the delta's default-identity proof** —
  cell B (ARC_SPEC=0, knob UNSET): `speculative_config=None`, ZERO
  drafter lines, ZERO SpecDecoding lines, pool 574,619 EXACTLY (the
  EIGHTH consecutive: r372/r375/r376/r377-run1/r377a/r380/r381/r383),
  the full champion axis set (fp8 main-KV + fp8 idx x2 + the tier +
  quantoff + bf16 + the qwen4 skin) — the delta disturbs NOTHING when
  the knob is absent. The temp-0 A/B diverged on 2 of 3 prompts
  (expected from probabilistic draft sampling; the P7.8 faces measure
  quality), byte-identical on the middle prompt.
- **hygiene** — zero oom/kill + zero kernel faults at/after the leg
  mark + zero tracebacks both cells both runs; the EXIT-trap r262 W14
  CLEAN restore rc=0 after BOTH runs (HEALTH_OK + GEN_OK, the
  qwen3.8-flashnext identity); the bank born-redacted (three
  `mq_connect_ip` literals — the `multiproc_executor.py:153` class —
  byte-exact binary-mode replace per
  `results/REDACTION-2026-12-08-p77-r383.md`, SHA256SUMS over the
  REDACTED bytes); banked
  `results/2026-12-08-p77-r383-mtpk3-green/` (69 members + VERDICT:
  the 33-file run-2 record + `run1_red/` the 33-file run-1 RED
  bundle verbatim + the three r383 tools banked with the leg, the
  r380 convention).

## P7.7 r382 — the MTP k=3 PRE-LEG SURVEY GREEN at run 4 (the honest four-run instrument convergence, every run preserved verbatim): ALL FOUR design questions answered from recorded values BEFORE any serve spend, a pure read-only leg (NO GPU, NO serve, W14 untouched) on the UNCHANGED p74i image + the staged FP8 checkpoint — the recipe's `index_share_for_mtp_iteration` field PRESENT in the pinned wheel (speculative.py:430 + the live pydantic census True + the exact recipe command shape CONSTRUCTS at tp=2 with `R382_SPEC_BUILT_OK`), the draft architecture resolves to `['Qwen4ExpMTP']` = EXACTLY this fork's own registered class (the chain proven live: checkpoint `qwen4_moe` → the fork's config adapter → `qwen4_exp` (`R382_TARGET_MODEL_TYPE` recorded) → the wheel's mtp branch :832-850 → `qwen4_exp_mtp` + `architectures ["Qwen4ExpMTP"]` with n_predict from mtp_num_hidden_layers=1, share_mtp_indices, hc_mult from hc_count), the draft weights ALL PRESENT in the checkpoint (1565 mtp tensors = the 1-layer draft, the family arithmetic closing exactly 1541 mlp + 9 self_attn + 4+4 HC + 7 mtp-level; the experts checkpoint BLOCK-FP8 — 768 = 256 experts x 3 projections of F32 [4,16]/[16,4] [128,128] scales — the non-expert draft modules BF16 via exactly the 20 mtp modules_to_not_convert entries of the 809; no shared_head tensors, lm_head BF16 [248320, 2048] + tie False — the draft head loads from the main lm_head), the wheel's own mtp-resolution source banked (the 1966-line speculative.py capture, the 28-entry MTPModelTypes list with `qwen4_exp_mtp` at :50, the :635-639 draft-cache-hash factor meaning the graph/compile cache keys on index_share) (r382) (2026-12-08)

- **the four-run convergence, honestly recorded** — run 1
  (`run1_instrument_miss/`, LEG_RC=1): the composite-config placement (the
  mtp block lives under `text_config`, NOT top level — `R382_CFG_TOP_MTP
  {}` vs the recorded TC block) + the `mtp.layers.<idx>` naming miss; run 2
  (`run2_adapter_half/`): the config-adapter HALF alone died at the
  architecture check — `['Qwen4MoeForConditionalGeneration']` not
  supported — the probe needs the FULL plugin chain a serve process
  runs; run 3 (`run3_register_model/`): `register_model()` applied,
  ModelConfig constructs, the ParallelConfig `tp_size` →
  `tensor_parallel_size` field-rename miss (the vllm-0.30 rename class,
  verified from the wheel's own parallel.py:124); run 4 GREEN with zero
  FAIL lines (`R382_SURVEY_DONE 2026-12-08T05:08:34Z`, LEG_RC=0). Every
  iteration's artifacts preserved verbatim in the bank (the r377a/r380
  honest-run convention); every discovered value RECORDED never pre-judged
  (the discovery-census law: a research rung gates its instruments, not
  its findings).
- **the P7.7 serve-leg design DERIVED from the recorded values** — the
  recipe command is lawful as-is (`--speculative-config
  '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'`,
  zero fork edits: the wheel builds it live); the draft loads through the
  fork's in-tree `Qwen4ExpMTP` (vllm_gaudi/xpu/qwen4/mtp.py, registered by
  `register_model()`) with NO staging leg — every draft tensor is in
  the FP8 checkpoint, experts block-fp8, non-experts bf16; the champion
  env posture composes unchanged (the r370-established fp8 main-KV + the
  r372-established fp8 idx + the PLE tier + `mamba_cache_mode: 'align'`
  — the donor mtp.py constraint, already the champion value) and the
  draft-cache-hash factor means the XPU-graph law needs its own leg after
  the eager face; the W13 draft-quant axis stays a MEASURED decision
  (acceptance the arbiter, the k-precision law — the dense lane's
  e2m1-K caveat does not transfer).
- **hygiene** — the bank born-CLEAN (zero host addresses across all
  files: no serve logs, the mq_connect_ip class cannot arise, no
  redaction pass owed); W14 untouched (health-200 with the
  qwen3.8-flashnext identity before the leg and at close-out); the
  tarball md5 verified both sides in SEPARATE ssh calls; the two as-run
  tools banked byte-identical (the r380 convention); banked
  `results/2026-12-08-p77-r382-mtpsurvey/` (the 34-file bank + the
  4-run record + SHA256SUMS).

## P7.6b D3 — the online mxfp8 leg GREEN (a single run under the r380-proven posture law): the tail-NAME mechanism CONFIRMED from the recorded boot line ("from moe: mxfp8" — kMxfp8Dynamic HAS the QUANT_KEY_NAMES name, unlike r380's str()-fallback kMxfp4Static render), pool 541,065 = the finding-7c NOT-a-byte-win record MEASURED (-33,554 = -5.8% vs the champion — the lane's value format fidelity + the parity claim), cell B 574,619 EXACTLY the SEVENTH consecutive, THE ONLINE-QUANT PARITY MENU COMPLETE (fp8 live / mxfp4 r380 / mxfp8 r381 / mxk8v4 KV-only closed-by-finding / nvfp4 CLOSED) (r381) (2026-12-08)

- **a SINGLE-RUN leg under the proven law** — the posture
  `ARC_QUANT=online` + `ARC_QUANTCFG='{"moe":"mxfp8"}` on the UNCHANGED
  p74i image + the UNCHANGED r372 serve build + the BF16 PLE store
  REUSED from the r380 staging (byte-exact sizes preflight-verified,
  no staging step; the per-model pairing law). The r380 run-1 RED
  refuted the config-only posture so this leg never needed its own run
  2; the r380 banks preserved verbatim.
- **the tail derivation CONFIRMED** — the boot lines x2 TP ranks
  `Quantized 40 layers of types: mlp.experts: 40 (from moe: mxfp8)`,
  derived BEFORE the leg from the banked r378 survey: `QuantSpec.__str__`
  (s4:86-100) does a first-match `QUANT_KEY_NAMES` reverse lookup with
  a `str()` fallback and `kMxfp8Dynamic` HAS the name ("mxfp8", s4:40) —
  so the tail renders the NAME where r380's `kMxfp4Static` (no name)
  rendered the `str()` constructor form. `quantlines_cellA:
  exact=2 moe_form=2 total=2`, zero linear-sourced records — the 40
  RoutedExperts ONLINE-QUANTIZED, attention/GDN/PLE/shared/
  hyper-connections ALL structurally unquantized (`linear=None`, no
  ignore list), N=40 the preflight-derived `num_hidden_layers`.
- **the machinery census banked** — `Using 'XPU' MxFp8 MoE backend.`
  (the native XPU recipe path the r378 research predicted) + the fork's
  mxfp8 w8a16 reroute banner x4 (the MODULE-INSTALL record: the hook
  registers `XPUMxFp8LinearKernel.apply_weights` in every importing
  process; INERT on this lane — zero linear layers quantize, no weight
  ever reaches the reroute, `ARC_MXFP8_MODE` UNSET).
- **cell A** — health-200, pool **541,065 tokens** (floor 500,000):
  the finding-7c record MEASURED, **-33,554 = -5.8% vs the champion**
  (the experts keep ~8-bit values but gain per-32-group E8M0 scales vs
  the checkpoint's [128,128] block scales, the non-expert tree grows
  fp8->bf16 2x — AT/NEAR the champion's 574,619-class pool exactly as
  the research said); the battery 3x PROMPT_OK (Paris 348 / Fibonacci
  225 / noble gases 291, LP_N 64/64/64, LP_NAN 0) through the
  online-quantized experts end-to-end; every champion axis held (fp8
  main-KV echo + store line, ZERO MX records, mamba float16/1088, the
  15 GiB tier, idx records x2 + the process env, topk fused, TRUE
  eager, the qwen4 skin).
- **cell B** — **pool 574,619 EXACTLY, the SEVENTH consecutive exact
  reproduction** (r372/r375/r376/r377-run1/r377a/r380/r381) at the SAME
  champion KV posture (the r370-established fp8 main-KV + the
  r372-established fp8 idx); `qcfg=` EMPTY + ZERO Quantized lines (the
  overlay inert when the quant flag is absent — the default-identical
  law again); 3x PROMPT_OK (284/225/291, LP_N 58/64/64, LP_NAN 0).
- **THE A/B RECORD never the gate (the r369 law)** — `ab_pool_delta=
  -33554` tokens; the parity menu's byte summary at the same champion
  KV posture: checkpoint-fp8 574,619 / online mxfp4 1,939,865
  (+237.6%, r380) / online mxfp8 541,065 (-5.8%, this leg); the
  temp-0 generations DIVERGED on 2 of 3 prompts and were
  BYTE-IDENTICAL on the third (noble gases) — the mxfp8 experts
  reproduced the champion's generation exactly once, the P7.8 faces
  measure the quality properly.
- **hygiene** — zero oom/kernel-fault/traceback lines both cells; the
  EXIT-trap r262 W14 CLEAN restore rc=0 (SERVE_LAUNCHED 00:54:08 ->
  HEALTH_OK 00:58:29 -> GEN_OK); born-redacted (the two serve-log
  `mq_connect_ip` literals,
  `results/REDACTION-2026-12-08-p76b-r381.md`, residue-pinned in the
  same increment). Bank:
  `results/2026-12-08-p76b-r381-onlineq-green/` (33-file bank +
  SHA256SUMS over the redacted bytes).
- **NEXT** — P7.7 MTP k=3.

## P7.6b D2 — the online mxfp4 leg GREEN (run 2, the honest two-run record): the moe-only online posture PROVEN from the wheel bytes BEFORE any GPU spend (ARC_QUANT=online + the scoped config — the config-only form's SILENT no-op refuted on run 1: the resolved args RIDE a --quantization method name, they cannot CREATE one), the "Quantized 40 layers" boot line the engine's own census (40 = num_hidden_layers, source=moe, zero linear-sourced records — attention/GDN/PLE/shared/hyper-connections ALL structurally unquantized, the MI350X default shape with NO ignore list), pool 1,939,865 tokens vs the champion cell B 574,619 EXACTLY (the SIXTH consecutive) = the MEASURED +1,365,246 = +237.6% KV capacity at the same champion KV posture, 3x coherent temp-0 generations through the mxfp4 experts end-to-end (r380) (2026-12-07)

- **run 1 RED GATE_FAIL=8 (2026-12-07T20:32:26Z, preserved verbatim
  under `run1_red/`)** — the refuted posture: `ARC_QUANT` unset +
  `ARC_QUANTCFG='{"moe":"mxfp4"}'` (config-only). Cell A loaded the
  BF16 base FULLY UNQUANTIZED (72.7 GB / TP2 ->
  `Available KV cache memory: -5.41 GiB` -> EngineCore died at
  `_initialize_kv_caches`) with ZERO `Quantized` boot lines — the
  leg's own primary gate fired honestly. Every OTHER champion axis
  held pre-death (dtype bfloat16, the fp8 main-KV echo + store line,
  zero MX records, mamba float16/1088, the 15 GiB tier, the idx
  records x2) — the failure isolated to EXACTLY the quant-config
  construction; the 8 FAILs (BOOT/IDENTITY/QUANTLINE/IDXD_ENV/POOL/
  TEXT_BATTERY/TOPK_FUSED/TRACEBACK) all consequences of the single
  posture defect. Cell B on the same leg: the champion identity
  PERFECT (pool 574,619 the FIFTH consecutive at the time, `qcfg=`
  EMPTY, 3x PROMPT_OK, zero Quantized lines — the overlay inert when
  the flag is absent, proven on the defect leg itself).
- **the mechanism (from the wheel bytes — the online-quant caller
  contract BORN)** — `engine/arg_utils.py:832` resolved the pair
  CORRECTLY for the config-only form (`{linear: None, moe:
  kMxfp4Static}` — the resolution was never the defect); the drop is
  `config/vllm.py:828` `_get_quantization_config`:
  `if model_config.quantization is not None:` GATES the whole
  `get_quant_config` call — with NO method name the call never
  happens, `quant_config` resolves None, every layer takes the
  Unquantized methods and `log_online_quantization` returns at the
  isinstance check: no raise, no boot line, the SILENT no-op (the
  `-5.41 GiB` KV death the only symptom). THE LAW: the resolved args
  RIDE a `--quantization` METHOD NAME; a config-only form on a
  quant-metadata-absent base is silently inert. The mxfp4-NAME forms
  cannot deliver the moe-only posture either (the merge law's `or`
  pulls linear back to `kMxfp4Static`; bare `mxfp4` resolves the FULL
  shorthand at load — attention-inclusive both ways).
- **run 2 GREEN GATE_FAIL=0 (2026-12-07T21:05:23Z) — the corrected
  posture, every link proven BEFORE the spend (the flag-contract
  law)** — `ARC_QUANT=online` + `ARC_QUANTCFG='{"moe":"mxfp4"}`:
  "online" is in `ONLINE_QUANT_SHORTHAND_NAMES` but NOT a
  `_ONLINE_SHORTHANDS` key -> `base=None` -> the scoped args survive
  with `linear=None`; `get_quantization_config("online")` ->
  `OnlineQuantizationConfig` and the `weight_utils.py:375-378`
  raw-online branch constructs it directly (no checkpoint metadata
  read); "online" a `QuantizationMethods` member + an
  `XPUPlatform.supported_quantization` member. The recorded evidence:
  the boot lines x2 TP ranks `Quantized 40 layers of types:
  mlp.experts: 40 (from moe: QuantKey(u8,scale(u8,static,
  GroupShape(row=1, col=32)),symmetric))` (the `%d` the
  preflight-derived `text_config.num_hidden_layers`, the tail the
  predicted `str(kMxfp4Static)` render — banked, never pattern-gated),
  cell A health-200 with every champion axis held, the battery 3x
  PROMPT_OK (Paris 353 / Fibonacci 210 / noble-gases 211 tokens,
  LP_N 64/64/64, LP_NAN 0), zero oom/kernel-fault/traceback lines,
  the EXIT-trap W14 restore rc=0.
- **the A/B record (the r369 cross-image law — the RECORD, never the
  gate)** — `ab_pool_delta=1365246` tokens: cell A 1,939,865
  (bf16-base + online-mxfp4 experts) vs cell B 574,619 (the
  FP8-checkpoint champion, the SIXTH consecutive exact reproduction
  r372/r375/r376/r377-run1/r377a/r380a) = **+237.6% KV capacity** at
  the SAME champion KV posture (the r370-established fp8 main-KV + the
  r372-established fp8 idx) — the weights
  footprint MEASURED: the experts fp8->mxfp4 shrink dominates the
  non-expert tree's fp8->bf16 growth. The temp-0 generations DIVERGED
  on all 3 prompts with BOTH cells coherent (the expected
  weights-format divergence; the P7.8 faces measure quality).
- **the PLE-store pairing sub-leg GREEN (rides `run1_red/`)** —
  `/pleoffload_q4a3b-bf16` staged from the BF16 base's OWN native
  table (`r380_stage_ple_bf16.py`, the r358b class + three deltas:
  BF16 census, the `weight_scale`-ABSENT source gate, the no-scale
  load): worst cos `+0.99996` (vs the fp8-source original's
  `+0.99973` — one quantization hop less), sizes byte-exact the
  champion store's (int6 15,360,344,064 B + scales 1,280,028,672 B),
  store sha256s recorded; the leg preflight re-pinned BOTH stores.
  The per-model store pairing is the law — cell A serves the
  BF16-native table values, never the champion's fp8-derived ones.
- **bank + gates** — `results/2026-12-07-p76b-r380-onlineq-green/`
  (the 72-file SHA256SUMS born-redacted: the four serve-log
  `mq_connect_ip` literals byte-exact-replaced,
  `results/REDACTION-2026-12-07-p76b-r380.md` residue-pinned; the
  run-1 bundle preserved verbatim under `run1_red/`); the three tools
  (`r380_online_mxfp4_ab.sh` as-run md5 `d41867da...`,
  `r380_stage_ple_bf16.py`, `r380_stage_ple_run.sh`) banked with the
  bundle; the bankchain fixed point + the full gate trio green
  (leak_sweep — which caught the redaction note's own first draft
  quoting the literal BEFORE any `git add`, the gate working as
  designed — check_currency, validate_docs). NEXT: D3 (r381) the
  online mxfp8 leg — the same vehicle, `ARC_QUANT=online` +
  `ARC_QUANTCFG='{"moe":"mxfp8"}'` -> `kMxfp8Dynamic` ->
  `Mxfp8OnlineMoEMethod`; mxk8v4 online stays CLOSED-BY-FINDING
  (the KV-only role); then P7.7 MTP k=3.

## P7.6b D1 — the BF16 BASE STAGED and byte-verified on the rig: the source determination CLOSED (the HF BF16 artifact EXISTS — Qwen/Qwen4-35B-A3B main, commit e45bb952, NO dequant conversion needed), the lane-(b) deferred-shorthand trigger CONFIRMED at the artifact level (quantization_config ABSENT, zero quant-named keys), the routed experts BF16 [256,1024,2048] with ZERO scale tensors, 54/54 sizes + 35/35 LFS sha256 verified, du EXACTLY the manifest total 113,675,731,801 (r379) (2026-12-07)

- **the source determination (from the artifact bytes)** — the BF16
  base ships natively as `Qwen/Qwen4-35B-A3B` main (33 shards,
  `metadata.total_size` 113,646,523,896 = the r378 research's ~72.7 GB
  weights + 41 GB host-table arithmetic); the FP8 twin
  `Qwen/Qwen4-35B-A3B-FP8` (the staged 57 GB checkpoint's source) is
  the structural twin — same 56-entry layout, same 33-shard naming,
  shard sizes the exact ~2.000x half; the `[128,128]` block scales of
  the FP8 checkpoint were never the only path and the base needs no
  dequant conversion.
- **the trigger CONFIRMED where it counts** — the artifact's
  config.json carries `quantization_config` ABSENT (json-level walk:
  zero quant-named keys anywhere; grep-level: zero hits) — with
  checkpoint quant metadata absent the wheel's
  `_DEFERRED_ONLINE_SHORTHANDS` (mxfp4/mxfp8) resolve ONLINE over the
  whole model, exactly the r378 corollary; the census proves it from
  the STAGED bytes (the exact bytes D2 will boot), not the API
  listing.
- **the experts the way the base holds them** — shard 11 header
  census: `{'BF16': 18}` dtypes, 0 scale tensors, the gate_up sample
  `model.language_model.layers.0.mlp.experts.gate_up_proj` BF16
  `[256, 1024, 2048]` — the layer class the composition law keeps
  checkpoint-quantized on the FP8 artifact is natively unquantized
  here (lane (b) reaches it).
- **the staging (recorded values only)** — `/models/qwen4-35b-a3b-bf16`,
  54 files (33 shards + tokenizer/processor/config set +
  `tokenizer-compat/`), manifest cut from the HF API tree with 35
  LFS sha256 pins; `R379_DOWNLOAD_DONE nfail=0` (54/54 `R379_DL_OK`,
  resumable wget with explicit `-O`, ~50 MB/s, ~32 min wall);
  `R379_SIZE_OK_COUNT 54/54` + `R379_SHA_OK_COUNT 35/35` +
  `R379_DU_BYTES 113675731801` (the manifest total EXACTLY); 162 GB
  disk residual on the 2.9 T volume; W14 untouched (a pure
  /models + /root/build leg, no GPU, no containers).
- **the honest miss** — the in-image census probe died on the arc
  image's site-packages `.pth` auto-import of torch (the
  sycl-loader `urDeviceWaitExp` ImportError, the known
  entrypoint-env class — a stdlib-only probe never needs the image's
  torch); the census re-ran clean under the HOST python3 3.12.3 via
  `r379_census_run.sh`, both logs banked; the download+verify half
  was already complete and untouched by the re-run.
- bank `results/2026-12-07-p76b-r379-bf16-staging/` (stage.log +
  census.log + the manifest + the two scripts + the census probe +
  the staged listing, 8-file SHA256SUMS, VERDICT from recorded
  values only); NEXT D2 (r380) — the online mxfp4 leg on the staged
  base: `ARC_QUANT=mxfp4` + the ignore list (`*linear_attn*`,
  `*ple*`, the P7.7 draft names), the `Quantized %d layers` boot-line
  gate (base_loader.py:122) + the battery, A/B vs the FP8-checkpoint
  champion (the r370-established fp8 main-KV posture, its
  r372-champion cell) per the r369 cross-image law; then D3 (r381)
  online mxfp8; mxk8v4 online closed-by-finding (r378), nvfp4 CLOSED
  unconditionally.

## P7.6b — the ONLINE-QUANT parity research: the lane reshaped by the wheel's own composition law — the plan's FP8-checkpoint expert-scoped lane (a) STRUCTURALLY REFUTED, the BF16-base lane (b) proven the ONLY parity vehicle, the online machinery proven COMPLETE and XPU-native (the W4A16/W8A16 fork reroutes compose unchanged), and mxk8v4 online proven NONEXISTENT wheel-wide (the KV-only role, matching qwen3.8 EXACTLY) — no engine bytes, no tool bytes; the staging leg D1 the next rung (r378) (2026-12-07)

- **the question and the vehicle** — what online weight-quant menu
  does the pinned wheel actually admit for qwen4 (the owner's
  quant-parity directive: fp8/mxfp8/mxfp4/mxk8v4 on BOTH online
  quant and KV-cache quant; the KV half COMPLETE at r377a)?
  Answered by verification, never adoption: three read-only
  import+inspect surveys inside `vllm-arc:v0.30.0-b70-p74i` (no
  serve boot, no GPU touch, rig home `/root/build/p76b_r378/`,
  probes r378a/b/c), the fork tree's own patches + serve surface,
  and the r353 banked checkpoint census.
- **THE COMPOSITION LAW (the decisive capture)** —
  `resolve_quant_method` (base_config.py:285-325, wheel bytes
  verbatim) is the SINGLE composition site (every LinearBase +
  every RoutedExperts resolve through it, routed_experts.py:197):
  online quantization applies ONLY to layers the checkpoint
  scheme leaves UNQUANTIZED; a checkpoint-quantized layer with an
  online target RAISES ValueError; embeddings + ParallelLMHead
  are online-UNREACHABLE outright; and Fp8Config itself never
  consults the online args (0 hits — composition is solely this
  function).
- **lane (a) REFUTED, the plan amended** — the FP8 checkpoint's
  routed experts are checkpoint-serialized block-FP8 [128,128], so
  `--quantization-config '{"moe":"mxfp4"}'` on them hits the
  ValueError at the first experts prefix — the refusal the
  wheel WORKING AS DESIGNED (the caller-contract class, the
  r377 flag-contract law's cousin). Online composition on the
  FP8 checkpoint reaches ONLY its unquantized 809-entry residue
  (GDN/HC/gates/shared) — NOT the parity menu (qwen3.8's online
  lanes quantize the whole dense model and IGNORE the GDN). The
  r370-era planning premise "lane (a) covers the parity claim"
  is dead; the deferred-shorthand corollary agrees
  (`_DEFERRED_ONLINE_SHORTHANDS = {mxfp4, mxfp8}` — the online
  config resolves ONLY when checkpoint quant metadata is ABSENT:
  present on the FP8 checkpoint, absent on a BF16 base).
- **lane (b) is the parity vehicle, under the directive** — the
  plan wrote the BF16-base lane "staged only on an owner go" when
  lane (a) was presumed to cover parity; the quant-parity
  directive mandates the online half and this research proves
  lane (b) its only lawful vehicle, so the staging (~72.7 GB
  weights + the 41 GB host-table variant) proceeds as the next
  rung's first step, the checkpoint source determined AT staging
  (an HF BF16 artifact vs a dequant conversion — the [128,128]
  block scales are in the checkpoint; the leg records which).
- **the machinery is COMPLETE and XPU-native — a staging +
  wiring + leg-design rung, not a kernel rung** — the online
  methods dispatch by QuantKey (kMxfp4Dynamic/kMxfp8Dynamic/the
  fp8 trio); the linear methods call `init_mxfp4/mxfp8/fp8_
  linear_kernel` — the SAME factory whose kernel classes the
  fork's mxfp4_w4a16/mxfp8_w8a16 reroute patches intercept, so
  the proven fork routes COMPOSE unchanged; the MoE vehicles are
  wheel-native (`XPUExpertsMxFp4` W4A16
  `[(kMxfp4Static,None),(kMxfp4Static,kMxfp4Dynamic)]`, the
  Xe2-gated `XpuFusedMoe` with the native mxfp4/mxfp8/fp8block
  recipes, the oracles `is_xpu() -> [XPU]`,
  `OnlineMoEMethodBase`'s meta-device QeRL layerwise load), and
  `Mxfp4OnlineMoEMethod._setup_kernel` uses the SAME
  oracle+kernel machinery the fork's expert_offload.py has
  ALREADY proven on the B70. The boot line the legs gate on:
  **"Quantized %d layers of types: %s"** (base_loader.py:122).
- **the menu's four entries, dispositioned** — fp8 online = the
  live checkpoint-fp8 posture itself (the qwen plain-fp8 online
  dead-end stands; nothing to build); mxfp4/mxfp8 online = lane
  (b) on the BF16 base, the fork reroutes composing;
  **mxk8v4 online = NONEXISTENT wheel-wide** (the empty census, 0
  hits; KV-only across the whole recorded corpus) — exactly
  matching qwen3.8, whose mxk8v4 is also a KV-cache-dtype lane
  only: the online half of the parity menu for mxk8v4 is
  satisfied BY THE KV-ONLY ROLE, this finding IS that entry's
  deliverable; nvfp4 CLOSED unconditionally (the directive).
- **the qwen4 ignore-list surface derived** (the qwen3.8
  precedent maps exactly): `*linear_attn*` (GDN stays bf16 — the
  parity match is EXACT), `*ple*` (the PLE table family), the
  draft names at P7.7; lm_head/embed law-unreachable (no ignore
  entry needed); the attention-projections question (the MI350X
  default keeps them bf16) is the leg's recorded A/B, never
  assumed. The serve vehicle needs ZERO edits (ARC_QUANT /
  ARC_QUANTCFG lawful pass-through since r358c).
- **the honest misses** — S5A/S5B/S5C (the r112-era linear-kernel
  paths, FileNotFoundError x3) banked in `survey/_probe_errors.txt`
  with the corrected T4/T4B captures; the U2 region-regex miss
  (the full ModelConfig resolution lives in model_arch_config —
  the hits file records the lines; the law needed no more); the
  u5 empty hit-files (themselves the recorded fact); the s5
  platform pattern-miss (the whole file banked instead).
- **bank + NEXT** — `results/2026-12-07-p76b-r378-onlineq-research/`
  (VERDICT + findings_onlineq + the 50-file survey/); NEXT D1
  (r379): the BF16-base staging leg (the source determination +
  the rig staging + the recorded census — quantization_config
  ABSENT, the deferred-shorthand trigger), then D2 the online
  mxfp4 leg (r380: the BF16 base + ARC_QUANT=mxfp4 + the ignore
  list, the "Quantized %d layers" boot-line gate + the battery +
  the A/B vs the FP8-checkpoint champion — the r369 cross-image
  law), then D3 the online mxfp8 leg (r381); mxk8v4 online
  closed-by-finding; nvfp4 closed by directive — the convergence
  law holds, the full battery only at convergence, then P7.7
  MTP k=3.

## P7.6(g) — the MX-QSA mxfp4 packed main-KV mode LIVE END-TO-END, THE MAX-CAPACITY BYTE WIN MEASURED, and THE FLAG-CONTRACT LAW BORN: the parity menu's KV half COMPLETE (the honest TWO-RUN record — run 1 RED on a caller flag-contract defect no FORM pass could see, the one-line fix, run 2 GREEN on the re-leg), the p74i candidate boots and generates on real weights with the capacity GAIN +429,925 tokens = +74.8% MEASURED (cell A 1,004,544 tokens vs cell B the champion identity 574,619 EXACTLY, the FIFTH consecutive reproduction) (2026-12-07)

- **the question and the vehicle** — the max-capacity rung: mxfp4 packs
  BOTH sides as e2m1 nibbles (K 4-bit + V 4-bit + per-32-group E8M0
  scales), the 272 B slot = 0.53125x the fp8 champion's 512 B — the
  format that buys the largest KV pool the menu can offer (mx_layout
  the parametric source: offsets(256, "mxfp4") = {k:0, ks:128, v:136,
  vs:264}). The content commit `1a6b9123` (PR #358/#359): the
  tuple extends to ("mxfp8", "mxk8v4", "mxfp4"), the third menu
  entry, the `mx_k4` impl flag, **the K leg** — the `MX_K4` constexpr
  branch loading the K nibble payload ONE byte per two elements in the
  (BLOCK_N, HEAD_DIM // 2) orientation (REQUIRED: tl.join's new axis
  is LAST, so the element-exact reshape needs the K axis ADJACENT — a
  join on this kernel's transposed K tile would merge the join axis
  with the non-adjacent token axis and SCRAMBLE, the r376a
  element-exactness law in a subtler form, caught at the FORM
  derivation pass BEFORE any GPU spend), the `_mx_dequant_e2m1` reuse +
  `tl.trans` for the scores dot, the `v_off` parametrization moving
  the whole V region up by D/2 (offsets behavior-identical for every
  landed format), the impossible-pair ValueError (a k4-without-v4 call
  decodes e4m3 tiles at mxfp4 offsets — silent garbage never an
  option), the store + spec riding FREE (`triton_mx_store`'s want-map
  covers all three formats; the spec derives from `mx_layout`). The
  r377 tools trio at `703b12d7` (PR #360): the 55-FORM pin set on the
  pinned bytes; the serve build UNCHANGED (`e344f6fa`, the r372
  build — ZERO serve-side edits across all three MX rungs).
- **run 1 — RED, the FLAG-CONTRACT defect (the rung's NEW LAW)** —
  cell A crashed boot-loud at the ENGINE'S OWN WARMUP on both TP
  ranks: "ValueError: QSA mxfp4 KV cache packs BOTH sides as e2m1:
  pass mx_v4 together with mx_k4" (ops/qsa.py:1454) — the
  impossible-pair refusal WORKING AS DESIGNED, catching a CALLER
  defect: `self.mx_v4 = (dtype == "mxk8v4")` derived False for mxfp4
  while the dispatcher's documented contract demands BOTH flags True
  for the format whose V side IS the MX_V4 nibble branch. The 55-form
  pass could not see it — **a FORM/shape pass is blind to cross-file
  flag SEMANTICS**; all six gate failures were consequences of the
  crash. LAW (born here, now standing): the FLAG-CONTRACT derivation
  pass — caller tuple vs dispatcher acceptance map vs kernel geometry
  (mx_layout) vs store want-map, proven per format BEFORE any GPU
  spend. Run 1's construction-time facts held and ride the record
  never re-spent: the records x2 ranks EXACT (slot 272, page_bytes
  17408 — the phase-truth corollary held ON RUN 1), pool 1,004,544
  tokens, the fp8-store census EMPTY, idx-fp8 green — and cell B the
  champion identity PERFECT on the very image carrying the defect
  (574,619, the FOURTH consecutive; the overlay disturbs NOTHING
  mode-off).
- **the fix — r377a (content `62e9c60c`, PR #361)** — ONE line:
  `self.mx_v4 = self.kv_cache_dtype in ("mxk8v4", "mxfp4")` — mxfp4
  now derives the (True, True) tuple the contract demands; the
  default-identical law PRESERVED (mxfp8 (False, False) and mxk8v4
  (True, False) call bytes UNCHANGED). GREEN on the fixed bytes at
  file-write time: the impossible pair UNREACHABLE from the caller,
  the kernel geometry == mx_layout for all three formats, the store
  want-map K4={mxfp4}/V4={mxfp4,mxk8v4} matching the tuples, the dead
  narrow-derivation form GONE. The re-leg trio at `6ab53de1`
  (PR #362) — the installed-bytes preflights PIN the in-tuple
  derivation and REFUSE the p74h narrow line: **a stale image
  refuses BEFORE any boot** (the r376a stale-image precedent, proved
  live as R377A_FLAGCONTRACT_OK).
- **the leg (GREEN on run 2, 38 R377A gate markers, GATE_FAIL=0)** —
  bank `results/2026-12-07-p76g-r377-mxfp4-green/` (the honest
  two-run record: the GREEN re-leg at the top level + the RED run-1
  bundle preserved verbatim under `run1_red_p74h/`): cell A
  (ARC_KVDTYPE=mxfp4) health-200 — the warmup crash did not repeat;
  the construction records x2 ranks EXACT ("format=mxfp4
  slot_bytes=272 page_bytes=17408 source=cache_dtype", no
  foreign-format record); the store census EMPTY (the wheel prints no
  MX store line — the third MX format in a row); the config echo;
  **THE POOL: 1,004,544 tokens — EXACTLY run 1's value** (the boot
  free-memory residual deterministic on this rig); the champion axes
  riding undisturbed (idx-fp8 x2 + the environ census + the envs.py
  warning, mamba float16 + the 1088 align, the 15 GiB PLE tier, TRUE
  eager, the fused topk over the packed pool); the 3-prompt battery
  coherent, LP_N=64 per prompt, LP_NAN=0 — the MX_K4 e2m1 K nibble
  decode (the certified join orientation + tl.trans) + the MX_V4 V
  nibble branch at the mxfp4 offsets + the triton_mx_store K4+V4
  pack + the uint8 pool addressing proven end-to-end on real
  weights; zero impossible-pair lines.
- **cell B (ARC_KVDTYPE=fp8_e4m3) — the champion identity, FIFTH
  consecutive reproduction** — the fp8_e4m3 main-KV posture the r370
  KV-dtype rung validated, held through the r372 idx-fp8 layer: pool
  574,619 tokens EXACTLY (r372, r375, r376, r377 run 1, r377a), the
  fp8 store line + the config echo + ZERO main-KV records (the
  mode-off identity — the flags derive False at construction, every
  fp8 byte unchanged), 4 processes censused with the idx env, 3x
  PROMPT_OK. The 1-file fix overlay disturbs NOTHING when the mode
  is off.
- **the A/B record (never a gate — the r369 cross-image law)** —
  **THE MEASURED POOL DELTA: +429,925 tokens = +74.8% KV capacity**
  (1,004,544 mxfp4 vs 574,619 fp8_e4m3), the largest byte win of the
  menu (the pure slot arithmetic +507,017 = 1.88x; the -77,092-token
  boot free-memory residual the recorded gap, identical on both
  runs). The temp-0 generations diverged on all 3 prompts with BOTH
  cells coherent and correct: the expected surface of 4-bit K +
  4-bit V + per-32-group E8M0 scales vs the champion's 8-bit values +
  per-layer fp8 scales. **The 4-bit-K quality question is THIS lane's
  own measurement at the P7.8 faces** (the dense lane's recorded
  e2m1-K caveat does not transfer — the r369 cross-image law).
- **hygiene** — the EXIT-trap W14 CLEAN restore rc=0 (HEALTH_OK
  14:18:04Z + GEN_OK, identity `qwen3.8-flashnext` on /v1/models);
  zero oom/kernel faults; all four ship md5s verified both sides in
  SEPARATE ssh calls + the bank tarball pull md5-verified; the bank
  born-redacted (the four mq_connect_ip literals via the byte-exact
  binary-mode pass, `results/REDACTION-2026-12-07-p76g.md`,
  residue-pinned in the same increment). NEXT: P7.6b online-quant
  parity (the full fp8/mxfp8/mxfp4/mxk8v4 menu on online
  quantization; nvfp4 CLOSED), then P7.7 MTP k=3 — the KV half of
  the parity menu is COMPLETE (mxfp8 / mxk8v4 / mxfp4 / fp8, all
  landed and e2e-proven).

## P7.6(f) — the MX-QSA mxk8v4 packed main-KV mode LIVE END-TO-END, THE BYTE WIN MEASURED: the r374 P8A cycle landed as the SECOND format on the r375 packed mode (the 2-file qsa overlay at 7c6bdf08/PR #352 + the r376a join-width fix at PR #353/#354, the tools trio at PR #355, selection riding `--kv-cache-dtype mxk8v4` through the UNCHANGED r372 serve build), the p74g candidate boots and generates on real weights over the packed pool with the capacity GAIN +144,196 tokens = +25.1% MEASURED (cell A 718,815 tokens vs cell B the champion identity 574,619 EXACTLY, the third consecutive reproduction), and the clean-on-run-1 record — the r375a phase-truth corollary held EXACTLY with no re-proof owed (r376) (2026-12-07)

- **the question and the vehicle** — the r375 close-out's NEXT: the
  BYTE WIN candidate. mxk8v4 packs K at e4m3 (the K decode byte-
  identical to the mxfp8 path — 8-bit K precision HELD, the
  quality-doctrine mix) and V at e2m1 nibbles (the 4-bit cost paid
  only on V), the 400 B slot = 0.78125x the fp8 champion's 512 B
  (mx_layout the parametric source: offsets(256, "mxk8v4") =
  {k:0, ks:256, v:264, vs:392}). The content commit `7c6bdf08`
  (PR #352, the nine-site wiring: the tuple extends to
  ("mxfp8", "mxk8v4"), the menu entry at all three sites, the
  `mx_v4` impl flag deriving False for mxfp8 — the
  default-identical law, the `MX_V4` kernel constexpr, the V-side
  e2m1 decode via the dense lane's certified `_mx_dequant_e2m1`
  imported verbatim at module level, the dispatcher's parametrized
  `fmt` validation with `slot_bytes(head_dim, fmt)` from the
  PARAMETRIC source, the store + spec riding FREE — `triton_mx_store`
  infers the format from the slot width) + **the r376a join-width
  fix** (PR #353/#354): the first cut's full-width nibble load (each
  byte loaded twice) would have died at Triton COMPILE on the FIRST
  mxk8v4 decode — caught at ANALYSIS while deriving the trio's FORM
  pins against the dense lane's certified load-width form
  (triton_mx_decode.py:1022, ONE byte per two elements), BEFORE any
  GPU spend, plus the stale dispatcher message corrected ("QSA MX KV
  cache is scale-free" — the shared-posture error). LAW: the
  FORM-pin derivation pass is itself a correctness audit of the
  landed bytes (the derive-never-transcribe law). The tools trio at
  PR #355 (commit `223b74b3`): 33 FORM pins on the pinned bytes
  including the HALFLOAD join-width line; the serve build UNCHANGED
  (`e344f6fa`, the r372 build — ARC_KVDTYPE passes --kv-cache-dtype
  through verbatim, ZERO serve-side edits across both MX rungs).
- **the leg (GREEN on run 1, 37 gate markers, zero FAIL)** — bank
  `results/2026-12-07-p76f-r376-mxk8v4-green/`: cell A
  (ARC_KVDTYPE=mxk8v4) carries the construction record
  "QSA main-KV cache: format=mxk8v4 slot_bytes=400
  page_bytes=25600 source=cache_dtype" from BOTH TP2 ranks with ZERO
  foreign-format records — **the r375a phase-truth corollary held
  EXACTLY** (64 x 1 x 400 at the record's pre-alignment phase,
  predicted at analysis, rendered by the engine, no re-proof owed);
  the store census EMPTY (the same recorded fact as mxfp8 — the wheel
  prints no MX store line); **THE POOL: 718,815 tokens vs the
  champion's 574,619 = the MEASURED delta +144,196 = +25.1%
  capacity gain** (the pure slot arithmetic +160,893 = +28%; the
  -16,697-token residual is boot exact-bytes variance — both cells
  render the same rounded "Available KV cache memory: 3.02 GiB", a
  -6.7 MB exact difference inside the +-10 MB rounding window;
  RECORDED, never gated) — **the first QSA main-KV format that
  BEATS the fp8 champion rather than trading against it** (mxfp8 was
  1.03125x page bytes, the fidelity format); the 3-prompt battery
  coherent with LP_N=64 per prompt and LP_NAN=0 — the MX_V4 e2m1
  unpack + the lo/hi join interleave + the triton_mx_store V4 pack +
  the uint8 pool addressing proven end-to-end on real weights.
- **cell B (ARC_KVDTYPE=fp8_e4m3) — the champion identity, THIRD
  consecutive reproduction** — the fp8_e4m3 main-KV posture the r370
  KV-dtype rung validated, held through the r372 idx-fp8 layer:
  pool 574,619 tokens EXACTLY (r372, r375, r376), the fp8 store
  line + the config echo + ZERO main-KV records (the mode-off
  identity — the `mx_v4` flag derives False at construction, every
  fp8 byte unchanged), 4 processes censused with the idx env
  present, 3x PROMPT_OK. The 2-file qsa overlay disturbs NOTHING
  when the mode is off.
- **the A/B record (never a gate — the r369 cross-image law)** — the
  temp-0 generations diverged on all 3 prompts with BOTH cells
  coherent and correct: the expected surface of 4-bit V +
  per-32-group E8M0 V scales vs the champion's 8-bit V + per-layer
  fp8 scales. The per-lane QUALITY measurement (the 4-bit-V effect
  ALONE — K is 8-bit held here, so the r374 dense-lane e2m1-K
  verdict does not transfer) belongs to the P7.8 faces.
- **hygiene** — the EXIT-trap W14 CLEAN restore rc=0 (HEALTH_OK
  05:17:51Z + GEN_OK); zero oom/kill; zero kernel faults; all four
  ship md5s verified both sides in SEPARATE ssh calls; the bank
  born-redacted (the two mq_connect_ip literals via the byte-exact
  binary-mode pass, `results/REDACTION-2026-12-07-p76f.md`,
  residue-pinned in the same increment). NEXT: mxfp4 the max-capacity
  rung (the 272 B slot = 0.53125x, the 4-bit **K** leg — the K-side
  e2m1 unpack, the record rendering page_bytes=17408 per the
  phase-truth law; the 4-bit-K quality question measured per-lane on
  the P7.8 faces), then P7.6b online-quant parity, then P7.7 MTP k=3.

## P7.6(e) — the MX-QSA mxfp8 packed main-KV mode LIVE END-TO-END: the r373 survey + the r374 mechanism proof landed as pure WIRING (the 2-file qsa overlay at ad6ce2f1/PR #349, selection riding `--kv-cache-dtype mxfp8` through the UNCHANGED r372 serve build), the p74f candidate boots and generates on real weights over the packed pool (cell A 558,891 tokens; cell B the champion identity 574,619 EXACTLY; the delta -15,728 MEASURED), and the honest two-run record repeating the r372a law — run 1 RED on ONE gate-pattern defect, THE PHASE-TRUTH LAW (the construction record renders the pre-alignment page_bytes=33792), re-proof GREEN over the same banked logs (r375) (2026-12-07)

- **the question and the vehicle** — the r374 close-out's NEXT: the
  mxfp8 wiring, the fidelity format. The content commit `ad6ce2f1`
  (PR #349) is the 2-file `qsa.py` + `ops/qsa.py` delta over the p74e
  content (the menu entry at all three sites, the mode branching
  INSIDE the existing QSA backend, defaults byte-identical, mxk8v4/
  mxfp4 still refused until their own rungs); the tools trio lands at
  PR #350 (`8e7e1307`: ship + build + the two-cell leg); the p74f
  candidate = p74e + the overlay, every in-image assert green
  (`R375_DONE 2026-12-06T23:45:59Z`); the two-cell leg on
  `vllm-arc:v0.30.0-b70-p74f` holds BOTH cells at the r372 idx-fp8
  champion posture so the ONE axis is the main-KV dtype, banked
  `results/2026-12-07-p76e-r375-mxqsa-wiring-green/`.
- **cell A (ARC_KVDTYPE=mxfp8) — the mode is LIVE e2e** — the
  construction record from BOTH TP2 ranks in the exact form `QSA
  main-KV cache: format=mxfp8 slot_bytes=528 page_bytes=33792
  source=cache_dtype`, total==exact (no foreign-format record); the
  selection rode the dense MX lane's own CLI surface verbatim — the
  `kvdtype=mxfp8` KNOBS render + the `kv_cache_dtype=mxfp8` engine
  echo on the UNCHANGED r372 serve build (`e344f6fa`: ARC_KVDTYPE
  passes `--kv-cache-dtype` through, ZERO serve-side edits); the
  store census is EMPTY as a RECORDED fact (the wheel prints no mxfp8
  store line; the standard fp8 resolve path is skipped by the MX
  branch — the tools trio's residual design question closed from
  banked bytes, never guessed); the pool 558,891 tokens (measured
  ratio 0.97264 over the pure 512/528 = 0.96970, expected ~557,206,
  the ~0.9 MB boot free-memory variance the residual — the FIDELITY
  format: 1.03125x page bytes, the byte win NOT the claim at this
  geometry); the champion posture riding undisturbed (idx-fp8 x2
  ranks, the 15 GiB PLE tier, mamba float16 + the 1088 align lines,
  CompilationMode.NONE, the qwen4 native skin, the fused
  `_qsa_topk_expand` live over the packed pool); and the e2e face —
  the 3-prompt temp-0 battery coherent on all three prompts with
  clean logprobs: the MX_M8 inline-E8M0 decode + the triton_mx_store
  + the ONE uint8 pool view K/V addressing work on real weights, the
  IEXP_QSA_DENSE dense fast path unreachable under MX by
  construction, and the r373 5b landmine class (packed bytes read as
  values) would have surfaced as garbage or nan logprobs — it did not.
- **cell B (ARC_KVDTYPE=fp8_e4m3) — the champion identity** — the
  r372 cell-A posture (the fp8_e4m3 main-KV dtype the r370 KV-dtype
  rung validated, held through the r372 idx-fp8 layer) reproduced
  on the overlay image: pool 574,619 tokens EXACTLY, the fp8 store
  line + the config echo, ZERO main-KV
  records (the MX record is MX-branch-only — the mode-off identity
  half), idx-fp8 x2 ranks, the environ census pids_seen=4 with the idx
  env present, 3x PROMPT_OK — the 2-file overlay disturbs NOTHING
  when the mode is off.
- **THE PHASE-TRUTH LAW (the run-1 RED's one root cause, this rung's
  own law)** — the exact-form record gate transcribed `page_bytes=
  574464` (the r374 bank's POST-alignment page, 1088 x 528) while
  the engine record truthfully renders the CONSTRUCTION-TIME
  `page_bytes=33792` = 64 x 1 x 528: `cache_config.block_size` still
  holds the config default 64 at backend `__init__`, BEFORE
  kv_cache_utils' attention-block alignment (the "Setting attention
  block size to 1088" lines print later in the boot). Both numbers
  are true pages at their own boot phases — the gate must key the
  record's phase, never a number derived at a different boot phase
  (the r372a resolved-dtype class). Corollary recorded for the next
  rungs: the mxk8v4 construction record will render 64 x 1 x 400 =
  25,600 and mxfp4 64 x 1 x 272 = 17,408 — derive gate expectations
  from the RECORD's phase, not the bank's page arithmetic.
- **the honest two-run record** — run 1 RED `GATE_FAIL=1` on exactly
  that one gate while every ENGINE gate was green over both cells;
  the run-1 verdict line preserved VERBATIM in leg.log, never
  hidden; the r375a fix in the committed runner and re-proven over
  the SAME BANKED boot logs (exact_lines=2, total_lines=2, GREEN) —
  the boots were never re-run, both runs kept.
- **the A/B records (never gates — the r369 cross-image law)** — the
  pool delta MEASURED at -15,728 tokens (pure slot arithmetic
  -17,413, boot variance the residual); the temp-0 generations
  DIVERGED on all 3 prompts in the expected scale-granularity
  neighborhood (per-32-group E8M0 scales vs the champion's
  per-layer fp8 scales — the same semantic answers with different
  surface forms) — the per-lane quality measurement belongs to the
  P7.8 faces (the dense-lane verdict does not transfer).
- **the r373 D3 conflation — corrected by omission, held at e2e** —
  the MQA paged kernel walks the COMPRESSED INDEXER cache
  (indexer_qsa.py:361-373), never the main-KV pool; the idx-fp8
  records (x2 ranks, both cells) prove the indexer side ran its own
  dtype posture independent of the MX mode; the main-KV readers are
  exactly the split-K kernel + the dense fast path.
- **hygiene** — all four ship md5s verified both sides in SEPARATE
  ssh calls (tar + build + leg + serve); the EXIT-trap W14 CLEAN
  restore rc=0 (`HEALTH_OK 2026-12-07T00:11:26Z` + `GEN_OK`); zero
  oom/kill lines, zero kernel-fault lines; the bank born-clean
  except the two `mq_connect_ip` literals -> RIG_ADDR via the
  byte-exact binary-mode pass (`results/REDACTION-2026-12-07-p76e.md`,
  residue-pinned in this same increment).
- **the close-out's own repair** — the r374-era CHANGELOG seam: the
  P7.6(d) insertion had REPLACED the P7.6(c) head line without
  restoring it, leaving the research section's bullets headless under
  the P7.6(d) section (validate_docs' blank-run repair at r374 fixed
  the blank seam but not the lost head); this close-out restores the
  exact r373 head byte-form — pin-neutral by construction (headings
  are block boundaries, so both adjacent r347 blocks digest
  unchanged), recorded here per the honest-defect convention.
- **what this decides for the next rungs** — mxk8v4 the champion
  candidate (0.78125x slot bytes, the quality-doctrine mix; mechanism
  bit-exact at r374 P8A, needs the 4-bit V decode leg + the
  `QSA_MX_KV_DTYPES` extension; the construction record will render
  page_bytes=25600), then mxfp4 (max capacity 0.53125x,
  page_bytes=17408; the 4-bit-K quality question measured per-lane on
  the P7.8 faces), then P7.6b online-quant parity, then P7.7 MTP
  k=3.

## P7.6(d) — the MX-QSA mxfp8 mechanism proof GREEN at the REAL geometry: the r373 D1–D7 delta set exercised mechanism-by-mechanism on the p74e image's INSTALLED bytes (the dense lane's certified layout/quant/store/v1+v2-decode live at D=256, 1 kv head/GPU, GQA 8:1, PAGE=1088 — the ENGINE's attention block size, not the dense lane's 64/128), the r375 edit decided as WIRING not kernel work, and BOTH next-rung formats (mxk8v4 the champion candidate, mxfp4 max capacity) already cycling bit-exact (r374) (2026-12-06)

- **the question and the vehicle** — the r373 close-out's NEXT: the
  mxfp8 mechanism proof, the fidelity format (simplest numerics, no
  4-bit V decode), every mechanism exercised BEFORE any tree edit.
  The r371 FORM-probe pattern over `vllm-arc:v0.30.0-b70-p74e`'s
  INSTALLED bytes: a read-only 12-cell GPU probe (throwaway container,
  no serve boot, no tree edit, no rebuild, the W14-discipline runner
  with the EXIT-trap r262 restore, rig home `/root/build/logs/
  r374_form_*/`), banked `results/2026-12-06-p76d-r374-mxqsa-form-green/`.
- **the store is proven at the geometry (D2)** — the certified
  `triton_mx_store` writes 2200 mapped rows over 1088-token pages
  BIT-IDENTICALLY to the mx_quant reference pack at (4,1088,1,528),
  with the 0xAA stale-buffer canary intact past the mapped rows and
  the negative-slot guard holding (the P6.47 spec-corruption fix live
  at the new geometry) — the fork store needs NO new kernel.
- **the decode is proven at the geometry (D3)** — BOTH certified
  decoders score within 1e-3 of the exact fp32 softmax reference at
  GQA 8:1 over block-table-walked rows: v1 (bit-frozen) maxdelta
  0.00077 at BLOCK_N=128 page=self(1088), v2 (split-KV serve default)
  0.00081 at BLOCK_N=32 splits<=32.
- **the spec injection is proven on our wheel (D4)** — the wheel's own
  `FullAttentionSpec` consumes `state_content_bytes=528` VERBATIM into
  the page byte math: 574,464 B/page vs the fp8 champion's 557,056,
  ratio 1.03125 — the r373 survey's five-customize_spec-precedent
  mechanism live on the pinned install.
- **the installed gates are exactly the r373 record (D5)** — the menu
  `['auto','bfloat16','fp8','fp8_e4m3']` (MX absent, the gate this rung
  extends), the impl/owner tuples x2, and the IEXP_QSA_DENSE landmine
  CONFIRMED on installed bytes: the dense fast path has NO cache-dtype
  term (under MX uint8 slots it would read packed bytes as values) —
  the r375 rung's FIRST correctness gate. The scale-free structure is
  RECORDED (D6): mx_store/mx_decode signatures carry NO k_scale/
  v_scale (the E8M0 scales travel in-slot; only sm_scale is lawful)
  while the installed sparse call passes `k_scale=layer._k_scale` —
  the structural contrast that forces the QSA-family fork path.
- **both next-rung formats already cycle green (recorded)** — the FULL
  mxk8v4 store+decode cycle at slot=400 and mxfp4 at slot=272 are
  bit-exact with v1/v2 deltas <= 1e-3: the champion candidate's
  mechanism (0.78125x bytes) and the 4-bit-V decode both work at the
  geometry; the mxfp4 K-quality question stays for the P7.8 faces
  (the probe/e2e sign-inversion law).
- **the honest two-run record** — run 1 RED on four cells with ONE
  root cause plus one arithmetic slip, both PROBE-HARNESS defects over
  green mechanism cells: (a) `import vllm_gaudi.xpu.qwen4.qsa`
  standalone reverses the qsa.py:92 -> model.py:89 -> qsa cycle and
  dies on the partially initialized module (production always enters
  via model first — the probe now imports model then binds qsa from
  sys.modules; P6/P7 were the cascade); (b) P1's expected mxfp4
  offsets carried vs=256 — the r373 research bank's OWN display slip
  (findings_mxqsa.txt :34); the parametric truth is vs=264 = d +
  n_groups, the slot TOTAL 272 B and every ratio were always right,
  P8B's bit-exact 272-slot cycle proves the installed machinery
  self-consistent, and the committed r373 bank is immutable — the
  correction is recorded in the r374 bank, never by editing the old.
  Fixed in the probe only, re-shipped, re-run GREEN in one cycle; both
  probe bytes and both outputs banked.
- **what this decides for r375** — the tree-edit rung is WIRING: the
  QSA-family env-gated MX mode (the `VLLM_QSA_INDEXER_KV_DTYPE`
  precedent, default byte-identical when unset, never a new registry
  member): the menu entry, the IEXP_QSA_DENSE dense-path gate, the
  spec publishing state_content_bytes when the mode is on, the
  store/decode routed to mx_store/mx_decode WITHOUT the layer scales,
  a set-gated ARC_* serve vehicle + the F6 census re-tell; the arc leg
  gates on the construction-time MX record x2 ranks + the pool delta
  (mxfp8 1.03125x — the FIDELITY format, the byte win is NOT the
  claim) + the 3-prompt battery + the W14 restore.

## P7.6(c) — the MX-QSA research rung: the main-KV MX lane's every surface answered from RECORDED sources (the read-only wheel survey on the r372 image + the fork line map + the banked config — no engine bytes, no tool bytes; the quant-parity menu's remaining KV half scoped as a bounded delta set D1–D7, the lane ruled FEASIBLE) (r373) (2026-12-06)

- **the question and the vehicle** — can the qwen4 hybrid's MAIN KV
  cache (the QSA layers' paged K/V, the pool the r370/r372 legs
  measured) carry the dense lane's certified MX formats
  (mxfp8/mxk8v4/mxfp4, the owner's quant-parity directive)? Answered
  by verification, never adoption: a read-only import+inspect
  survey inside `vllm-arc:v0.30.0-b70-p74e` (no serve boot, no GPU
  touch, rig home `/root/build/p76c_r373/`), the fork tree's own
  read/store/menu lines, and the r353 banked released config.
- **the spec surface is wheel-native** — `AttentionSpec.state_
  content_bytes` is the wheel's own packed-slot mechanism ("C in
  bytes when packed; None means dense K/V content"), consumed
  verbatim by the page byte math; FIVE native backends already
  publish packed bytes via `customize_spec` (rocm x2, triton_attn
  inline fp32 scales, flashinfer NVFP4 packed-fp4+fp8-scales — the
  closest structural MX precedent — and turboquant, the form the
  fork's dense MX lane mirrors), and every group-merge path carries
  the field through unchanged: the hybrid's full-attention group
  leader publishes it into allocation.
- **the store must be fork Triton** — the inherited store is the
  C++ `torch.ops._C_cache_ops.reshape_and_cache_flash`
  (dtype-strided K/V + per-layer fp8 scales); it cannot write
  MX-packed bytes — the dense lane's `triton_mx_store` is the
  pattern to re-derive at the QSA geometry, and MX needs NO
  per-layer scales (the E8M0 group scales travel inline, the NVFP4
  design class — the slot is self-describing).
- **the geometry and the slot math, recorded** — head_dim 256,
  num_key_value_heads 2 (1 kv head/GPU at TP2) from the banked
  config; the dense lane's own parametric `mx_layout` derives
  mxfp8 528 B / mxk8v4 400 B / mxfp4 272 B per (token, head) at
  D=256 (vs the fp8 champion's 512 B): **mxfp8 is NOT a byte win
  at this geometry** (1.03x; fidelity only), **mxk8v4 0.78x**
  (the expected champion — the quality-doctrine mix), **mxfp4
  0.53x** (max capacity, the 4-bit-K quality question re-opened
  per-lane on the P7.8 faces — the dense-lane verdict does not
  transfer).
- **the routing fact and the landmine** — the hybrid PINS its own
  backend (`Qwen4ExpQSAFlashAttentionBackend`), so the MX mode
  lives in the QSA backend family itself, env-gated with the
  default byte-identical when unset (the r372 knob precedent),
  never a new registry member; and the `IEXP_QSA_DENSE` prefill
  fast path (qsa.py:250-277) calls flash_attn_varlen on the RAW
  cache with no cache-dtype gate — under MX uint8 slots it would
  read packed bytes as values: the rung's first correctness gate.
- **the honest misses** — the survey's first pass took three wrong
  module paths (`vllm.models.qwen3_next`, `vllm.v1.attention.ops`,
  `vllm.v1.kv_cache_manager`; the wheel's real homes are
  `vllm.model_executor.models.qwen3_next`, `_custom_ops.py`,
  `v1/core/kv_cache_manager.py`); all three failures banked
  verbatim with their corrected follow-ups — the keep-the-miss
  convention.
- **bank + NEXT** — `results/2026-12-06-p76c-r373-mxqsa-research/`
  (VERDICT + findings_mxqsa + the 14-file survey/ + the 10-leg
  instruments at the post-r372 tree); NEXT r374: the mechanism
  proof on mxfp8 (the fidelity format — every mechanism exercised
  at the simplest numerics), then mxk8v4 (the champion candidate),
  then mxfp4 (the K-quality measured per-lane) — the convergence
  law holds, the full battery only at convergence.

## P7.6(b) — the fp8-QSA-indexer rung GREEN END-TO-END on recorded values: the r371 FORM decision lands as the construction-site + plumbing edit (PR #344 at 31925253 — the env-derived compressed-cache dtype `VLLM_QSA_INDEXER_KV_DTYPE`, the upstream recipe's `--attention-config.indexer_kv_dtype fp8` semantic carried on our family-neutral knob because the pinned wheel has no `--attention-config` surface, the raw key ring BF16 ALWAYS, the layer-voice construction record x2 worker ranks at indexer_qsa.py:222, the `ARC_INDEXER_KV_DTYPE` serve vehicle + the idxdtype= posture field, the F6 census re-tell 56 -> 57, the r348 conscious re-freeze), the p74e 1-file re-cut proven by the in-image asserts (PR #345 at f27f6c39), and the A/B leg proving the posture AT THE ENGINE: the fp8 record `compressed=float8_e4m3fn source=fp8` from BOTH worker processes with ZERO default fallbacks, the default-identity cell byte-stable (543,162 tokens = the r370 baseline EXACTLY, the auto record x2, the 4-process environ census carrying NO idx line), and the knob's contribution MEASURED: idx_pool_delta=+31,457 tokens (+5.79% main-KV capacity, the compressed side cache halved) — with the honest two-run record: the first leg verdict RED on the leg's OWN gate-pattern defect (the pattern expected the menu string `fp8_e4m3` while the record truthfully renders the resolved torch dtype `float8_e4m3fn`; the engine was green all along — the record sat in the banked serve.log x2 ranks), the r372a pattern fix landed, and the corrected re-proof over the SAME banked boot logs (r372) (2026-12-06)

- **the content landing (PR #344 at
  `319252535c2f6f4a91eff7007c81ae550ed03528`)** — the 1-file
  `vllm_gaudi/xpu/qwen4/indexer_qsa.py` delta over the p74d content
  commit: `resolve_indexer_kv_dtype()` (the wheel-menu strings
  auto/bfloat16 = the byte-identical bf16 donor default,
  fp8/fp8_e4m3 = float8_e4m3fn storage, a loud ValueError on any
  unknown value — never a silent fallback), the construction site
  `compressed_kv_dtype, compressed_kv_source =
  resolve_indexer_kv_dtype()` (the raw ring `dtype=torch.bfloat16`
  STAYS — the raw-ring law), and the construction-time record (one
  `logger.info` per worker process over `from vllm.logger import
  logger` — the r369 ple_nvme.py precedent: vllm's own logger object
  so worker records land FORMATTED, the module-global
  `_indexer_kv_dtype_recorded` gate making it once per process; TP2
  boots print it x2). The serve vehicle
  (`tools/serve_arc_b70.sh`, md5 `e344f6fa95a20a626416155eab87a0bf`):
  the set-gated `ARC_INDEXER_KV_DTYPE` knob (the
  ARC_PLE_CACHE_GB pass-through precedent — unset exports NO line,
  the default stands byte-identical), the exec-block ride, the
  `idxdtype=` field on the ARC_SERVE_P7 posture line, and the F6
  operator-readable census re-told 56 -> 57 with the ARC_RPC alias
  read moving :782 -> :805 (r318 re-pinned 12/12; the r348 FROZEN_TOOLS
  conscious re-freeze proving the r318 member sha move exactly).
- **the p74e re-cut (PR #345 at `f27f6c39…`)** — the
  ship/build/A-B trio pinning the content commit as the 1-file
  overlay: the md5-verified staging (the 1-file vllm_gaudi delta law
  0bb0040a -> 31925253 hard-gated, the 8 FORM pins on the pinned
  overlay bytes, the 6 FORM pins on the CHANGED serve build), the
  rig-side build (the in-image assert re-proving the
  resolver/record FORM on the INSTALLED bytes + the resolve
  arithmetic on synthetic environ values + py_compile over the
  18-file qwen4 tree + the inherited registration/adapter chain —
  P74E_BYTES/IDXDTYPE_FORM/RESOLVER/PYCOMPILE/REGISTRATION/ADAPTER
  all OK), and the two-cell leg runner.
- **the A/B leg, cell A (ARC_INDEXER_KV_DTYPE=fp8)** — every engine
  gate green on the RECORDED lines: the posture line
  `idxdtype=fp8`, the construction record
  `QSA indexer cache: raw_key=bfloat16 compressed=float8_e4m3fn
  source=fp8` from BOTH `Worker_TP0 pid=739` and `Worker_TP1
  pid=740` (indexer_qsa.py:222, 13:54:12 — the layer's own voice, the
  engine-side proof), ZERO `source=auto` lines, the serve process
  environ carrying `VLLM_QSA_INDEXER_KV_DTYPE=fp8` + the envs.py
  unknown-env warning (the wheel's env checker sees the
  family-neutral env), the pool **574,619 tokens** (>= the 500,000
  band; the r370 baseline 543,162), the full posture set riding
  (skin native, checkpoint-native quant/dtype, TRUE eager, the fp8
  main-KV echo + store line, mamba fp16 + the 1088/1.49% align, the
  15 GiB tier record x2, the fused topk x1 over fp8 storage), and
  the r149 3-prompt temp-0 battery 3x PROMPT_OK with LP_NAN 0.
- **cell B (unset, the default-identity cell)** — the byte-identity
  half proven at the engine: the record x2
  `compressed=bfloat16 source=auto`, ZERO fp8 records in the real
  byte form, the 4-process environ census (pids_seen=4, never a
  vacuous green) carrying NO idx line, the pool **543,162 tokens =
  the r370 baseline EXACTLY** (byte-stable pool arithmetic — the
  edit disturbs nothing when unset), 3x PROMPT_OK.
- **the measurement** — `idx_pool_delta=31457 tokens` (A 574,619 vs
  B 543,162): **+5.79% main-KV capacity** from halving the
  compressed side cache's element bytes — the knob's contribution
  now a recorded number. The cross-cell temp-0 diff DIVERGED
  per-prompt (expected — different storage numerics; both sides
  coherent), the RECORD never a gate (the r369 cross-image law).
- **the honest two-run record (the r371 law)** — run 1's verdict
  line `RED GATE_FAIL=1` is banked VERBATIM: the cell-A record gate
  patterned the MENU STRING (`compressed=fp8_e4m3`) while the
  engine record renders the RESOLVED torch dtype
  (`compressed=float8_e4m3fn` — `str(dtype)` minus the `torch.`
  prefix), so the pattern matched nothing and both counters read 0
  while the banked serve.log held the green record x2 ranks all
  along; the same latent defect sat in cell B's fp8 zero-check (a
  vacuous 0 — the carrier-collision blind spot). The r372a fix
  lands both patterns at the resolved-dtype byte form in the
  committed leg script, and the corrected arithmetic re-ran over
  the SAME banked boot logs (2 fp8 + 0 auto in cell A; 0 fp8 + 2
  auto in cell B) — the boots never re-run, the recorded values the
  proof, both runs kept, never hidden.
- **the tools + bank** — `tools/ar/r372_ship_p74e.sh` +
  `tools/ar/r372_build_p74e.sh` + `tools/ar/r372_idxdtype_ab.sh`
  (the PR #345 trio, plus the r372a gate-pattern fix to the leg
  runner in this close-out). Bank:
  `results/2026-12-06-p76-r372-idxdtype-green/` (30 files,
  born-redacted: 2 `mq_connect_ip` literals -> `RIG_ADDR` via
  `perl -pi`, `results/REDACTION-2026-12-06-p76b.md`).

## P7.6(a) — the fp8-QSA-indexer FORM probe GREEN on recorded values: the shipped production kernels already carry the lane bit-exact — the store kernel's Triton implicit conversion (bf16 rows into an fp8 cache, bit-identical to the torch reference) and the MQA scorer over fp8 storage (logits bit-identical to the widened-bf16 reference, the full select chain 64/64) — so the r372 tree edit is construction-site + plumbing only, ZERO kernel edits; the wheel's own QSAStateBackend menu carries the fp8 permission on OUR pin; and the cert-cut precondition WIDENED by owner directive to ALL certified models (r371) (2026-12-06)

- **the form leg (r371, READ-ONLY over the p74d image's INSTALLED
  bytes — no tree edit, no rebuild, no serve; the fast-cycle law:
  probe first, edit second, one arc leg)** — the 8-cell probe
  (`tools/ar/r371_fp8qsa_form_probe.py`) answers the rung's one
  question from recorded values: **FORM_PICK=implicit**. P2: the
  shipped `_store_qsa_rows_kernel` writes bf16 rows into an fp8
  cache **bit-identically to the torch reference cast** (Triton's
  implicit `tl.store` conversion — the zero-diff store form; the
  explicit one-line fallback is NOT bit-identical on this build,
  banked FAIL, never the lane form). P5: the shipped
  `_qsa_mqa_paged_kernel` over the fp8 compressed cache is
  **bit-identical to the widened-bf16 reference** (logits AND
  visible-block counts; recorded maxdelta 0.00000000 — the kernel
  widens loads to f32 before the dots, and every e4m3 value is
  exact in bf16). P6: the full production select chain (the fused
  topk included) agrees **64/64 rows, set_agreement 1.0000**. P4:
  saturation consistent (byte 126 = the e4m3 ceiling 448, no
  inf/nan leakage). P1: the reference quantizer within the e4m3
  half-ulp bound on the normal range (max_rel 0.058824 < 0.07; the
  1.25% below-floor fraction is the subnormal flush by design).
  P7: **our pinned wheel's**
  `QSAStateBackend.supported_kv_cache_dtypes` carries
  `fp8`/`fp8_e4m3` — the upstream comment's own "optional e4m3
  compressed indexer cache" permission, verified on the p74d
  install, never a donor's. P0: the installed indexer carries
  exactly the **two** `dtype=torch.bfloat16` hardcodes (the raw
  ring :137 — which STAYS bf16, the raw-ring law — and the
  compressed cache :146, the r372 edit site).
- **the honest two-run record** — run 1 (probe md5 `377764cd…`)
  composed a vacuous RED from three PROBE-HARNESS defects while
  the kernel cells were green all along: P1's unclamped rel bound
  (the e4m3 subnormal flush reads as rel 1.0 on CORRECT
  quantization), P3's byte-flattened bf16 compare, P6's row-mask
  indexing (an IndexError that zeroed the PROVEN read_ok in the
  shared try). The audit-then-fix cycle (P1 normal-range bound,
  P3 element-granularity, P6 per-row, P5 nan-guard) re-shipped
  (probe md5 `a6758c63…`) and re-ran GREEN in one cycle — both
  probe bytes + both outputs banked, both ships FORM-pin REFUSALS
  recorded (the docstring literal duplication + the runner's
  guard-count pin, the r363b byte-form law holding), both legs
  under the EXIT-trap W14 restore (rc=0, HEALTH_OK + GEN_OK).
- **the cert-cut precondition WIDENED (owner directive
  2026-12-06, recorded in law 11 + the plan + memory mid-leg)** —
  "validate ALL certificated models like qwen3.8 and gemma": a cut
  now gates EVERY certified model's lanes, each EXPLICITLY
  enumerated in the gate log, never a subset — the qwen3.8-27b
  battery + the gemma lanes (m8g/m4g/mkg + base gates) + lmc +
  every lane any prior certificate validated; the qwen4 legs join
  the set the moment their certificate lands (P7.9). The next cert
  gate script (the r301 pattern, cut fresh per certificate)
  implements the widened enumeration.
- **what r372 now is (the edit leg, next — the fp8-indexer half of
  the P7.6 KV-dtype lane the r370 close-out recorded, applied to the
  compressed side cache only)** —
  `vllm_gaudi/xpu/qwen4/indexer_qsa.py`: the compressed-cache
  construction dtype env-derived (`auto`/bf16 default,
  `fp8_e4m3` opt-in via the family-neutral serve knob, the
  ARC_PLE_CACHE_GB pass-through precedent), the raw ring BF16
  ALWAYS, plus the layer-voice construction record (the r369
  ple_nvme.py precedent — every future boot proves its own
  side-cache dtype in the engine's own voice, x2 worker ranks);
  `tools/serve_arc_b70.sh` gains the set-gated knob + the posture
  field + the F6 census re-tell; the arc leg gates the recorded
  dtype line + the small pool delta (the compressed cache is ~2%
  of per-token KV — recorded, never promised) + the battery.
- **the tools** — `tools/ar/r371_fp8qsa_form_probe.py` (the
  8-cell form probe) + `tools/ar/r371_fp8qsa_form_run.sh` (the
  W14-disciplined runner) + `tools/ar/r371_fp8qsa_form_ship.sh`
  (the 14-pin FORM-pinned md5 ship pair). Bank:
  `results/2026-12-06-p76a-r371-fp8qsa-form-green/` (13 files,
  born-clean — the pull-time literal sweep found ZERO host
  addresses, no redaction note owed).

## P7.6 — the KV-dtype rung GREEN: the fp8 KV posture gated by its OWN recorded-value gates (the EngineCore echo, the cache.py store line, the mamba state + align lines, the 543,162-token pool — the r369 baseline byte-stable), the bf16 comparison cell FIT at 292,022 tokens (the capacity ratio 1.86x MEASURED, both temp-0 streams banked), and the lane's dtype decisions recorded under the three owner directives of the day — nvfp4 CLOSED unconditionally (the fork + the Intel GPUs cannot support it; the Xe3 re-open clause recorded), the quant-PARITY menu now the lane's mandate (fp8/mxfp8/mxfp4/mxk8v4 on BOTH online quant and KV-cache quant), and the AMD MI350X expert-scoped pattern planned as the P7.6b vehicle (r370) (2026-12-06)

- **the A/B leg (r370, no rebuild — the p74d champion + the unchanged
  r368 serve build; the KV dtype is the serve arg `ARC_KVDTYPE`)** —
  cell A (the champion, ARC_KVDTYPE unset = fp8_e4m3) proves the axis
  on engine-recorded values: the `ARC_SERVE_KNOBS kvdtype=fp8_e4m3`
  echo, the EngineCore `kv_cache_dtype=fp8_e4m3` config echo
  (`serve.log:83`), the cache.py quantize-at-write store line
  (`serve.log:43`), the GDN-side state axis (`mamba_ssm_cache_dtype
  float16` + the 1088 block-size align lines), and the pool
  arithmetic — **543,162 tokens, 2.07x** concurrency at the 262,144
  window (`serve.log:235`), the r369 baseline reproduced EXACTLY.
  Cell B (`ARC_KVDTYPE=auto`, the ONE dtype axis changed) FITS:
  **292,022 tokens, 1.11x** (`serveB.log:234`) with the
  discriminator's clean side proven (`kv_cache_dtype=auto` echo +
  ZERO fp8 store lines) and the 3-prompt battery GREEN — the capacity
  ratio **543,162/292,022 = 1.86x MEASURED** on the two
  engine-recorded pool lines (per-token arithmetic: main-KV 5,120 vs
  10,240 B/token/rank; the indexer side-caches stay BF16 in both
  cells). The temp-0 streams DIVERGE on all 3 prompts with the same
  semantic answers (`kvdtype_compare.txt` banked verbatim — the
  quantization-noise class; identity cross-dtype is not a claim, the
  r369 law). Every r368/r369 posture gate rides along unchanged
  (skin, quant/dtype checkpoint-native, TRUE eager, fused topk x1,
  the 15 GiB tier record x2/zero defaults, RAM + kernel health, the
  CLEAN W14 restore GREEN).
- **the owner directives recorded (all mid-leg, all in memory + the
  plan + `findings_p76.txt`)** — (1) **nvfp4 CLOSED**: the fork and
  the Intel GPUs cannot support it — no measurement owed; the Xe3
  clause keeps the close arch-gated (an Xe3-class device with the
  missing kernel class re-opens the decision for the owner). (2) **The
  quant-parity menu**: qwen4 must support fp8, mxfp8, mxfp4, and
  mxk8v4 — like the fork's qwen3.8-27b implementations — on BOTH
  online quantization and KV-cache quantization; the vehicle recon is
  banked (the in-trunk `mx_kv/` machinery + the mxfp4_w4a16/mxfp8_w8a16
  patches + the platform CacheDType extension at `platform.py:143`,
  all qwen3.8-certified; the qwen4 work = the QSA backend menu + the
  sparse-kernel MX decode-at-read). (3) **The first-Intel-GPU quality
  bar**: the lane is showcase work — superior, best-practice,
  upstream-example-aligned (the AMD expert-scoped pattern named),
  leaning vLLM-Gaudi + Xe2 AND Xe3.
- **the AMD MI350X pattern planned (P7.6b, plan-amended)** — routed
  experts as MXFP4 on both checkpoint paths: the FP8-checkpoint lane
  re-quantizes the block-FP8 routed experts at load via
  `--quantization-config '{"moe":"mxfp4"}'` (the wheel recon proves
  the config surface EXISTS in the pinned wheel — the `linear`/`moe`
  keys, the mxfp4/mxfp8 online shorthands, the `inc_mxfp4_*` scheme
  pair, the `fused_moe.oracle.mxfp4` entry the radiance donor
  wraps); the staged checkpoint's own scheme is banked (fp8
  [128,128] routed experts + attention; the 809-entry not-convert set
  = GDN + hyper-connection + gates + shared experts + lm_head in
  BF16); the BF16-checkpoint lane is OPTIONAL (72.7 GB staging, owner
  go); the draft-quant axis rides P7.7 (`draft_lm_head_quantization`
  is absent from our wheel — the ALREADY-PORTED W13 draft-mxfp4 arm
  is the in-vehicle equivalent).
- **the tools** — `tools/ar/r370_kvdtype_ab.sh` (the two-cell runner:
  the rung's own KV gates on recorded values, the bf16 cell's two
  honest outcomes pre-declared as measurements, the pool band, the
  PROMPT_FULL comparison records) + `tools/ar/r370_ship_kvdtype.sh`
  (the 9-pin FORM-pinned ship; the serve script verified UNCHANGED on
  the rig, never re-shipped). Bank:
  `results/2026-12-06-p76-r370-kvdtype-green/` (26 files, the
  born-redacted pair of serve logs, the A/B diff + the pool pair).

## P7.5b — the PLE layer-voice rung GREEN: the whole-table posture proven at the ENGINE by the RECORDED value — the construction-time tier record in `PleNvmePager.__init__` (the r368 instrument finding's remedy), the p74d 1-file overlay re-cut, and the re-leg gated on the layer's own boot lines: 2x `cache_pages=3932160`, 0x the 8 GB donor default (r369) (2026-12-06)

- **the content (PR #339, the `0bb0040a` commit)** — the consumer's
  own voice: one `logger.info` in `PleNvmePager.__init__` naming the
  resolved tier — `PLE paged tier: <table> cache_pages=<N>
  cache_gb=<G> page_size=<S>` — with the mechanism root-caused, not
  assumed: vllm-namespace INFO lands FORMATTED from worker processes
  (the banked `model_runner.py:396` proof class), while a
  `__name__`-scoped `vllm_gaudi.*` logger only surfaces through the
  logging lastResort handler, which is WARNING-only (the
  `expert_offload.py:687` "workers drop INFO" mechanism — the same
  class that made the W8j staging-hook line a bare warning). So the
  module imports vllm's own configured logger object
  (`from vllm.logger import logger`, the `ple_layer.py:21` precedent
  in the same qwen4 tree) and the record rides INFO. The gate
  discriminates the tier by its recorded bytes: the whole-table 15 GiB
  posture prints `cache_pages=3932160`; the 8 GB donor default prints
  `2097152`. The file's 3 pre-existing ruff findings stay verbatim
  (donor bytes, the port law; zero new findings from the edit).
- **the re-cut trio (PR #340, `de7216e1`)** —
  `tools/ar/r369_ship_p74d.sh` + `r369_build_p74d.sh` +
  `r369_ple_layerlog_releg.sh`: p74d = p74c + the 1-file
  `offload/ple_nvme.py` overlay at the `0bb0040a` content commit
  (`git diff 0c1d9347..0bb0040a -- vllm_gaudi/` names EXACTLY ONE
  file, +25/−1 — the r367 re-cut pattern at 1/21 scale; a CONTENT pin,
  never a HEAD pin, the r300 law). The ship hard-gates the 1-file
  delta law + the five byte-form keys over the pinned bytes (the r363b
  law); the build's in-image assert proves against the image's OWN
  INSTALLED bytes — P74D_BYTES_OK, P74D_LAYERLOG_FORM_OK (the five
  forms live), P74D_TIERLOG_RESOLVE_OK (the tier arithmetic CPU-only
  via `PleCacheConfig.from_env` on synthetic env dicts: 15 →
  cache_bytes 16106127360 → 3932160 pages, default → 2097152, the
  rendered line byte-identical), P74D_PYCOMPILE_OK (the 18-file
  qwen4 tree), the inherited registration/adapter re-proves, and
  P74D_PLENVME_IMPORT_OK (the installed module imports — the new
  module-level `vllm.logger` import loads in-image). Docker build
  ONLY (W14 undisturbed); manifest gains the p74d parent-pin chain.
- **the leg (`R369_PLELAYERLOG_VERDICT GREEN GATE_FAIL=0`,
  2026-12-06T04:40:51Z)** — the r368 champion posture VERBATIM over
  p74d (the serve script UNCHANGED, `6d048b02` — the leg adds nothing
  to the posture) with the rung's own gate on the RECORDED value (the
  end-to-end telemetry law — the verdict from printed bytes, never an
  inferred environ): **2x** `PLE paged tier: ple_ngram.int6
  cache_pages=3932160 cache_gb=15.0 page_size=4096` at
  serve.log:181/:182 — one PLE n-gram module construction per worker
  rank (Worker_TP0/740 + Worker_TP1/741), both formatted
  vllm-namespace INFO exactly as root-caused — and **0x**
  `cache_pages=2097152`: the whole-table 15 GiB tier PROVEN at the
  engine, and every future PLE boot proves its own tier with a boot
  line the same way the skin/quant/compile/dtype/topk posture lines
  already do. The full r368 posture rode along green
  (`textonly=1 compile=none topk=fused plecache=15g`, health-200
  04:39:47Z after an 11-minute boot, identity qwen4-35b-a3b-fp8, the
  fused kernel re-proven live at serve.log:373, 3x PROMPT_OK LP_NAN 0,
  zero oom/kill, zero kernel faults, the RAM budget re-banked
  377/280 → 358 GB, the W14 incumbent restored by the trap rc=0);
  the front-end environ capture KEEPS its gate, demoted to
  corroborating — the primary engine-side proof is the layer's own
  voice.
- **the cross-image generation record (honest, not gated)** —
  Fibonacci BYTE-IDENTICAL across the p74c→p74d image change (198 ch
  both banks — the strongest corroboration the log-only overlay
  changed no generation math); Paris diverges at the token-52 EOS
  decision (r368: EOS at 52/262 ch; r369: the full 64-token budget,
  309 ch) and noble-gases mid-continuation (~char 158, 300 vs 298 ch),
  both sharing their r368 prefix, on-topic, correct. Cross-IMAGE
  temp-0 identity is not a gate and not claimed: the r367↔r368
  byte-identity proof was same-image cross-boot and holds; a different
  image's construction differences sit in the argmax tie-sensitivity
  class (the r366b tie-order law). Banked
  `results/2026-12-06-p75b-r369-plelayerlog-green/` (born-redacted
  per `results/REDACTION-2026-12-06-p75b.md`).

## P7.5 leg 1 — the PLE whole-table-cache serve knob GREEN: ARC_PLE_CACHE_GB + the plecache= posture field, the posture resolved, the front-end process proof, three generations through the champion eager posture, the RAM budget banked — and the honest instrument finding: the engine-side tier size UNRECORDED (the /proc environ channel is unfaithful for titled engine processes), the layer-voice r369 leg next (r368) (2026-12-06)

- **the serve build (r368, PR #337)** — `ARC_PLE_CACHE_GB` joins the
  serve script as a set-gated pass-through over the UNCHANGED p74c
  image (the knob is runtime env: `PleCacheConfig.from_env` reads
  `VLLM_PLE_CACHE_GB` at layer construction — no image ships, no
  build runs). Unset emits no env line — the 8 GB donor default
  byte-identical; family-neutral like `ARC_PLE_NVME` (only the qwen4
  paged PLE path reads it). The staged int6 store is
  15,360,344,064 B = exactly 3,750,084 whole 4 KiB pages (the scales
  file 1,280,028,672 B reads DIRECT, outside the tier), so 15
  (16,106,127,360 B = 3,932,160 pages) covers the ENTIRE table with
  182,076 pages of headroom. The posture renders on a new trailing
  `ARC_SERVE_P7` field — `plecache=default|<N>g` — greppable
  pre-launch without disturbing the launch/knobs/skin line byte
  layouts. The F6 census re-tells landed pre-emptively in the same
  increment (the r364 drift pattern, no standing-instrument window):
  the operator-readable census 55 → **56** (59 raw − 3 script-state
  discards; `ARC_PLE_CACHE_GB` joins as a set-gated pass-through),
  the `ARC_RPC` alias read moved `:742` → `:782` with the
  serve-script growth — both re-told in `r318_reverify.py` (12/12 at
  the 56 census) and `docs/envs.md` (the P7 quartet:
  `ARC_TEXTONLY`/`ARC_COMPILE`-era trio + the new member).
- **the leg (`R368_PLEFULLCACHE_VERDICT GREEN GATE_FAIL=0`,
  2026-12-06T03:26:45Z)** — the r367 champion posture + the one
  addition `ARC_PLE_CACHE_GB=15`: the posture RESOLVED (boot.txt
  `ARC_SERVE_P7 textonly=1 compile=none topk=fused plecache=15g`),
  the PLE store sizes exact, health-200 after an 11-minute boot,
  identity qwen4-35b-a3b-fp8, 3x PROMPT_OK through the fused
  selection (Paris 262 tok byte-identical to the r367 generation —
  temp-0 cross-boot reproducibility; Fibonacci 198; noble-gases 300;
  LP_NAN 0), the fused kernel re-proven live (the jit_monitor line at
  serve.log:371), both envs.py warnings gated
  (`VLLM_PLE_NVME_DIR` + `VLLM_PLE_CACHE_GB`), zero oom/kill and
  zero kernel-fault dmesg lines, and the RAM budget banked (377 GB
  total / 280 GB available before → 358 GB available after boot; the
  15 GiB ceiling ~5 % of available, the tier demand-grown, never
  pre-allocated). The W14 incumbent restored by the EXIT trap (rc=0,
  HEALTH_OK 03:31:14Z + GEN_OK). The runner banks the serve-PROCESS
  /proc environ capture — the knob-reached-the-process instrument.
- **the instrument finding (the honest gap)** — the process capture
  proves the FRONT-END: pid 13 carries all three exec-block exports
  (`VLLM_PLE_CACHE_GB=15` + `IEXP_QSA_FUSED_TOPK=1` +
  `VLLM_PLE_NVME_DIR=/pleoffload`), but the EngineCore's (pid 496)
  listing shows only `VLLM_PLE_NVME_DIR`. That listing contradicts
  both the fork semantics of this stack (no forced-spawn warning —
  the default fork method held; a fork's env area is a byte-copy of
  the parent's) and the banked r364 behavior (the same exec-block
  export form `IEXP_QSA_FUSED_TOPK=0` GOVERNED the worker's selection
  — the torch chain ran — so exports demonstrably reach the
  workers). The cross-check on the live W14 incumbent (same vllm
  v0.30 pin era) shows the `/proc/<pid>/environ` channel violating
  faithful-record semantics in BOTH directions for py-setproctitle'd
  engine processes (a child listing a var its parent's area lacks; a
  worker listing a var that only ever existed as an in-parent
  `putenv`). The channel is not a faithful record on this stack —
  and `ple_nvme.py` has no construction-time log, so NO instrument
  of this leg recorded the tier the layer actually resolved (the
  demand-grown tier + a 3-prompt battery = no RAM delta
  discriminates 15 GiB from the 8 GB default). The bank proves the
  posture resolved + the front-end environ + the PLE construction
  live in both workers + a green boot/battery/restore — the 15 GiB
  whole-table claim at the ENGINE stays unproven and un-refuted; the
  ARC_RPC no-op class is closed at the front-end process level only.
- **r369 next** — the consumer's own voice: a construction-time INFO
  in the PLE layer naming the resolved tier (`cache_pages`), shipped
  via the r367 1-file overlay re-cut pattern, gated on the recorded
  value (3,932,160 = 15 GiB of 4 KiB pages; the 8 GB default would
  print 2,097,152). Every future boot then proves its own tier with
  a boot line, the same way the skin/quant/compile/dtype/topk
  posture lines already do. Banked
  `results/2026-12-06-p75-r368-plefullcache-green/` (born-redacted
  per `results/REDACTION-2026-12-06-p75.md`).

## P7.4b — the fused-topk kernel rung GREEN: the r365 differential names both defects, the r366 fix restructures the rank axis + adds the knockout barrier, the r366b oracle proves the fixed kernel bit-exact at prefill grid scale (the 3 residual mismatches = the benign tie-order class), and the r367 re-leg takes the FIXED kernel live in the engine — three real generations through the fused path, the perf backbone restored (r365–r367) (2026-12-06)

- **r365** — the fused-kernel scale-differential probe
  (`tools/ar/r365_topk_scale_differential_probe.py` +
  `r365_topk_differential_run.sh`) convicted the r363-cized runtime-rank
  kernel precisely: variant A (the shipped kernel) ran the -inf knockout
  census SHORT at every rows≥64-class cell (probabilistic,
  grid-pressure-scaled: rows512 15 short, rows1088 150,
  bt512/bt128/bt32 138/52/29), variant E (the `tl.debug_barrier()`
  after each knockout store) turned the census EXACT at every cell and
  scale — defect 6a is a store-visibility loss, not an algorithm
  error — and variant B (the pre-r363 static-512 baseline) failed the
  SAME cells, proving the knockout-in-scratch design itself unsafe at
  scale (defect 6b needs the restructure, not a rollback; both
  defects OLDER than the r363 dynamic-rank conversion). The run also
  exposed the r365 det-leg probe artifact (two DIFFERENT seeds
  compared — three kernel binaries printed byte-identical tuples),
  corrected by the r366 oracle's same-input design.
- **r366** — the fix + the oracle + the honest gate repair. The fix
  (`vllm_gaudi/xpu/qwen4/ops/qsa.py`): the rank axis restructured
  into three DISJOINT out regions — selected ranks write real block
  values, EXHAUSTED ranks keep the -1 marker store (the reference's
  own `ranks < cb AND ranks < vis` invalid class: final chain bytes at
  lanes strictly below ec, never touched by tail or fill — skipping
  them would leave unwritten lanes, the D-variant sentinel defect),
  only the k ≥ cb lanes skip (covered exactly by the tail + the fill)
  — every out lane written exactly once, no out-store ordering left to
  lose (defect 6b); `tl.debug_barrier()` after the knockout store
  inside the block≥0 scalar guard, uniform per program, legal
  placement (defect 6a). The oracle
  (`tools/ar/r366_topk_scale_oracle.py` + `r366_topk_oracle_run.sh`,
  the FORM gate on indentation-anchored call forms) ran run 1: BOTH
  r365 convictions CLOSED — census exact at every cell and scale
  (prefill1088 430977/430977, rows1088 440504/440504, bt512
  463407/463407), zero unwritten, zero guard violations, the
  fill-region junk gone, same-input determinism byte-identical,
  fresh-input green, compile ≤ 13.97 s (the r362 minutes class stays
  closed), 22/25 cell-checks bit-exact with 3 residuals all one
  signature: adjacent-rank block swaps. The same increment repaired
  the r364 close-out's uncovered `results/REDACTION-2026-12-05-p74.md`
  byte (caught by check_currency) per the r350 residue convention —
  pinned into `FROZEN_RESIDUE`, the chained r348 re-freezes, the
  mini-bank `results/2026-12-06-r366-residue-freeze/` born complete,
  and the honest record written into its VERDICT (the note was created
  at pull time, untracked when the r342 verify leg ran, staged after
  the last verify — the bankchain one-shot guard then refused the
  re-run).
- **r366b** — the tie triage. The premise proven on the rig
  (`r366_tie_premise.py`, a CPU-only throwaway container, captured in
  the bank): the swapped pairs carry BIT-EQUAL scores — bt128 row 172
  cols 3645/6466 both 3.940089225769043, bt16 row 1002 cols 1535/4389
  both 3.999725818634033 — and the in-window tie-pair census (bt512
  64, prefill1088 83, bt128 15, bt16 4, bt32 5) showed the law: the
  device torch.topk orders in-window ties lowest-index-first at k=512
  (the qwen4 production geometry FULLY bit-exact) but its small-k sort
  network flips tied pairs — an implementation-structural order,
  unmatchable by the kernel's deterministic lowest-index-first scan
  and semantically benign (set-equal selection, element-wise
  bit-equal values, unobservable downstream). The oracle gained the
  TIE TRIAGE (a mismatch is benign ONLY when every differing lane's
  kernel/ref blocks carry bit-equal pristine scores — proven per-row
  from the recorded pristine bytes, never assumed; anything else
  stays a hard failure) + the TIE_CENSUS capture + the tie_benign_rows
  verdict field; the qsa.py docstring records the law. Oracle run 2:
  `R366_ORACLE_VERDICT GREEN fail_count=0 tie_benign_rows=8` (24x
  CELL_OK, census exact everywhere, DET_OK x2, FRESH_OK, compile max
  13.88 s).
- **r367** — the p74c re-cut + the fused-topk re-leg GREEN
  (`R367_FUSEDTOPK_VERDICT GREEN GATE_FAIL=0`, banked
  `results/2026-12-06-p74-r367-fusedtopk-green/`). ops/qsa.py is
  baked into p74b and `git diff 3b51130d..0c1d9347 -- vllm_gaudi/`
  names exactly ONE file, so the candidate re-cut is a 1-file overlay:
  `vllm-arc:v0.30.0-b70-p74c` = p74b + the qsa.py overlay of the
  `0c1d9347` content commit (the r367 ship/build pair — content-pin,
  FORM preflights over the pinned/staged/installed bytes, the
  in-image assert proving the fix FORM live in the installed kernel +
  the inherited registration/adapter chain, the manifest parent pin).
  The re-leg is the r364 leg with the ONE selection knob inverted:
  `ARC_QSA_FUSED=1` explicit (the UNCHANGED r364 serve build's
  override), `topk=fused` on the ARC_SERVE_P7 line, and the
  fused-kernel name count ≥ 1 (the path TAKEN — the r364 gate
  inverted) — GREEN on every posture gate (skin/quant/compile/dtype/
  PLE/boot/identity/text/khealth/W14-restore) with THREE coherent
  PROMPT_OK generations THROUGH the fused path (262/198/291 tok, zero
  NaN logprobs, Paris answered), the engine's own jit_monitor line
  proving `_qsa_topk_expand_kernel` compiled ONCE at the first real
  generation and absorbed by the request (the r362 minutes-long class
  stays closed), zero kernel faults, the W14 incumbent restored
  healthy by the trap. The perf backbone the torch chain replaced is
  restored; the qwen38 certified posture is byte-identical (the fused
  kernel remains the engine default there). NEXT: P7.5 — the PLE
  host-offload leg.

## P7.4 — the build + first serve GREEN: Qwen4-35B-A3B generates on dual Arc Pro B70 TP2 after the five-RED defect chain, first-serve correctness on the torch selection chain with the fused-topk kernel deferred to its own measured rung (r364) (2026-12-05)

- **r364** — the P7.4 first serve is GREEN
  (`R358_FIRSTSERVE_VERDICT GREEN GATE_FAIL=0`, banked
  `results/2026-12-05-p74-r364-firstserve-green/`): the p74b image
  (the r359 content pin, UNCHANGED) boots the released
  `qwen4-35b-a3b-fp8` checkpoint to health-200 in an 11-minute TRUE
  eager boot — identity on /v1/models, engine
  `dtype=torch.bfloat16` (checkpoint-native), `CompilationMode.NONE`,
  the paged PLE over the int6 NVMe store — and answers three real
  generations through the torch.topk selection chain (the
  capital-France, Fibonacci, and noble-gases probes, PROMPT_OK on
  all three, coherent text, zero NaN logprobs, zero kernel faults,
  zero `_qsa_topk_expand` lines), with the W14 incumbent restored
  healthy by the EXIT trap. The leg closes a five-RED re-leg chain,
  one root cause per RED, every bank immutable at its rig home
  (dense PLE death → the paged store; the `--quantization fp8`
  override that nullified the parsed scheme + the W8A16-rename
  crutch → the crutch-free p74b re-cut; the dynamo
  ConstraintViolationError → the qwen4 eager `mode:none` posture;
  the hyperconnection Half != BFloat16 → UNSET `ARC_DTYPE`
  checkpoint-native; the first-generation sample_tokens RPC timeout
  → the r363 runtime-rank compile fix). The r363 GPU oracle (run 3,
  the r363c instrumented build) proved the compile side live (the
  minutes-long 512-rank unroll now a 14-second first call) while
  characterizing the kernel's scale defect bit-exactly: rows 1088 ×
  block_topk 512 fails on three independent capture points (the
  knockout census short by 119, late-rank fill junk, run-to-run
  nondeterminism — the probe17 signature; every rows≤9 cell
  bit-exact), so **first-serve correctness rides the known-correct
  torch chain** (the r360 deferral pattern) and the fused kernel is
  its own rung (r365: the differential probe shipped + md5-verified —
  A characterization / D static-strip / E barrier / F
  selection-split / B the pre-r363 static-512 branch decider). The
  serve posture gains the FIFTH skin-law application — SELECTION: a
  qwen4-family boot with `ARC_QSA_FUSED` UNSET exports
  `IEXP_QSA_FUSED_TOPK=0` (the torch chain) inside the exec block;
  qwen38/gemma boots emit no export line (the engine default 1, the
  qwen38 certified perf backbone, byte-identical); an explicit
  `ARC_QSA_FUSED` always wins on every family; the resolved posture
  renders as the trailing `topk=` field on the `ARC_SERVE_P7` line,
  and the runner gates it two-sided (the `topk=chain` boot line +
  a zero fused-kernel-name count in serve.log, with PROMPT_OK the
  end-to-end arbiter — the docker-exec IEXP census probes the
  CONTAINER env, never the serve process).

## P7.3 — the qwen4_moe wiring: the registry alias + the config adapter + the lazy registration land, proven live on the shared core (r356) (2026-12-05)

- **r356** — the P7.3 wiring landed: the two r354-named deltas enter
  the tree as fork-owned bytes — **the lazy XPU registration block**
  in `vllm_gaudi/models/__init__.py` `register_model()` (ungated
  like radiance's donor pattern: `Qwen4ExpForCausalLM` /
  `Qwen4ExpForConditionalGeneration` / `Qwen4ExpMTP` →
  `vllm_gaudi.xpu.qwen4.{model,mtp}` + **the registry alias
  `Qwen4MoeForConditionalGeneration`** → the fork's XPU class — the
  image's `registry.py:646-648` alias resolving to OUR port; reached
  through the plugin chain `vllm.general_plugins`
  `03.hpu_custom_models` → `register_models` → `register_model`, so
  it applies in every process including vLLM's model-inspection
  subprocess — the pixtral precedent documented in the same file) +
  **the config adapter**
  `vllm_gaudi/xpu/patches/qwen4_moe_config.py` (the image
  `config.py:444-455` elif "Temporary adapter until Transformers
  supports qwen4_moe configs" landing as
  `Qwen4MoeConfig(Qwen4ExpConfig)` registered under `"qwen4_moe"` in
  the core's own `_CONFIG_REGISTRY` — the core's registry-hit flow
  `_CONFIG_REGISTRY[model_type] → _register_config_class →
  AutoConfig.from_pretrained` constructs it; its `from_dict` applies
  the byte-exact rewrite — nested `text`/`vision` model_types →
  `qwen4_exp_{section}`, top-level `model_type` → `qwen4_exp` — and
  delegates to the core's own `Qwen4ExpConfig.from_dict`, the exact
  composition P71_CONFIG_PARSE_VERIFIED proved; idempotent
  early-return; the image's `kwargs.setdefault("name_or_path", …)`
  line has no class-form counterpart — `AutoConfig.from_pretrained`
  supplies it on this path); the rig leg proved BOTH live on the W14
  install (the shared pinned core ced6857): the harness ran OUR REAL
  `register_model()` + adapter bytes (embedded byte-exact,
  md5-asserted) under the XPU-host condition (`_HPU_AVAILABLE`
  False) with the RELEASED `config.json` (md5 e60c338b…,
  byte-identical to the rig-staged checkpoint; no `/models` mount in
  the container, so embedded and re-proved disk-untouched after the
  parse) — **`R356_P73_WIRING_VERIFIED`, all 32 checks green**: the
  pre-state re-proofs live (the alias ABSENT in the registry — the
  r354 census finding re-proven; `qwen4_moe` ABSENT in
  `_CONFIG_REGISTRY`; radiance's install has no `vllm_gaudi.xpu`, the
  injection boundary real — synthetic `sys.modules` parents stand in
  for the one thing the container cannot have, OUR package
  installing at P7.4), the four registrations land in
  `ModelRegistry.models` with our EXACT lazy path strings (asserted
  from the `_LazyRegisteredModel` string fields), `apply()` runs
  from our own function, the end-to-end parse constructs
  **`Qwen4ExpConfig`** with **architectures preserved** (the
  dispatch key the adapter never touches — the QAT-NVFP4 gate's key
  survives), text_config 40 layers / 256 experts / 8 active /
  `ple_layer_ids [2]` / `indexer_budget 2048` /
  `full_attention_interval 4` / `vocab_size 248320`, vision_config
  `Qwen4ExpVisionConfig`, the mtp block at text level, the public
  `get_config` entry constructing the same class, resolve-machinery
  both arms (importlib receives OUR path — `ModuleNotFoundError`
  naming `vllm_gaudi.xpu.qwen4`, the deepest missing parent, the
  designed P7.4 boundary; the machinery completes for an importable
  `module:class` path), `register_model()` and `apply()`
  re-invocation idempotent; **the disclosed class-form delta**
  (measured, not assumed): the image's elif form rewrote the
  parser-level `config_dict` in place, our class form rewrites
  inside the AutoConfig construction path, so the parser's returned
  dict still names the disk model_types — **dead state**
  (`get_config` returns only the config object and discards that
  dict; nothing downstream consumes it) and image-identical
  everywhere observable (the constructed config carries
  `model_type qwen4_exp` + the nested rewrites + `cfg.to_dict()`
  rewritten); no parser monkeypatch for a dead value (law 6); the
  local static proof 23/23 (ast over both files: exactly the 4
  (name, lazy path) pairs byte-exact, the `apply()` call + the
  patches import present and OUTSIDE `_register_hpu_overrides`,
  zero module-level vllm imports in the adapter, the rewrite byte
  forms, architectures untouched in every function span, the
  promised classes exist in the port tree, py_compile clean); five
  honest harness-defect records (all caught by their own LOUD fails:
  the static check's architectures probe slicing docstring bytes
  instead of function spans — the ref-harness bug-audit law; the
  `get_config` unpack assuming a pair where the core returns the
  config alone; `get_config_parser("auto")` where `auto` is resolved
  by `get_config` itself — the direct form is `"hf"`; the mtp probe
  at cfg level where the block lives at text level; the negative-arm
  needle over-specifying the full module path where python names the
  deepest missing parent); the rig leg read-only for the incumbent
  (process-local state only, W14 health-200 re-verified after);
  banked `results/2026-12-05-p73-r356-qwen4-moe-wiring/` (VERDICT +
  wiring_rig + static_wiring_check); the evidence-count claim sites
  re-told in the same PR (337 evidence dirs / 308 VERDICTs of record).

## P7.2 — the radiance shared-machinery port: the qwen4_exp tree lands in vllm_gaudi/xpu/qwen4/ with byte-exact provenance; the core surface proven live on the rig (r355) (2026-12-05)

- **r355** — the P7.2 port landed: **18 donor files →
  `vllm_gaudi/xpu/qwen4/`** (flattened: the donor's
  `qwen4_exp/xpu/*` + `qwen4_exp/offload/*` → `xpu/qwen4/*` +
  `xpu/qwen4/offload/*`, the fork's designed home) **+ 1 new package
  init = 19 files; 11,004 donor LF lines → 11,076 ported** (+72 =
  18 x 4 provenance-header lines exactly, every other byte
  verbatim); the fork-model law held exactly (donor read-only
  throughout, no donor remote, every file carries its donor
  repo-relative path + source sha256, the manifest records raw /
  LF-normalized / ported sha256 per file with the 2 CRLF files
  disclosed per-file — never a blanket claim); **5 named rewrites,
  each count==1-asserted**: the four self-path rewrites
  (`vllm_gaudi.models.qwen4_exp.*` → `vllm_gaudi.xpu.qwen4.*`) +
  the radiance doc-pointer → the port bank; the two donor package
  inits absorbed into the new init (raw sha256s recorded); **the two
  inert arms named and disclosed** (the tcclaviger-derived
  `vllm_gaudi.xpu.w12_lru` — excluded by law 1/1a, arming raises
  ImportError by design; radiance's `vllm_gaudi.mxfp4_w4a16` path —
  ours lives at `vllm_gaudi/xpu/patches/mxfp4_w4a16.py`; both are
  lazy in-function imports behind opt-in flags, decided by
  measurement at P7.7/P7.8, never assumed); **the import census
  proved the same-core vehicle fact by measurement** — ast over
  every Import/ImportFrom node (module level AND in-function lazy):
  51 strict `vllm.*` modules / 116 symbols censused, **proven live
  on the W14 install (the pinned core ced6857):
  `P72_CORE_SURFACE_VERIFIED modules=51 symbols=116`, zero
  misses**; the 9 try-wrapped arms + the 2 upstream hpu guarded arms
  attempted informationally (the hpu arms ImportError on
  habana_frameworks exactly as the donor's lazy guards design — and
  the ast containment walk proves **zero module-level `vllm_gaudi`
  imports anywhere in the port**); the intra-port paths statically
  resolved in the port tree (module files + top-level bindings /
  submodules); the inert arms proven LAZY + locally ABSENT (never
  rig-asserted: radiance's own install carries its mxfp4 path — the
  honest boundary documented in the rig script's docstring). Four
  honest harness-defect records (all caught before bank bytes
  froze: the v1 line-anchored regex undercounting 37/52 vs the true
  51/116 — blind to in-function lazy imports and multi-line paren
  imports; the v2 emitted-script template reproducing the very
  `.format` brace collision it was fixing; the v2 inert-arm design
  rig-asserting absence where radiance's own path legitimately
  exists — the proofs moved to the local layer where the claim
  lives; a cosmetic "top-level bindings" wording over a submodule
  resolution, fixed at the bank). py_compile clean on all 19 files;
  ruff clean under the new pyproject exclusion (donor bytes
  verbatim, the lmcint class — a future fork-owned edit re-faces
  that file under ruff: drop the exclusion, fix the donor idioms
  inside). Banked
  `results/2026-12-05-p72-r355-qwen4-radiance-port/` (VERDICT + the
  port manifest + the full per-file unified diffs against the
  pre-rewrite base + the local static census + the live rig
  census); the evidence-count claim sites re-told in the same PR
  (336 evidence dirs / 307 VERDICTs of record).

## P7.1 — the qwen4 reference extraction: the naming mechanism resolved, the checkpoint staged + verified, the config parse proven (r354) (2026-12-05)

- **r354** — every P7.1 question closed by measurement on the rig
  (read-only; the qwen4 image's server never ran — pull-and-extract
  only): the image (`vllm/vllm-openai:qwen4`, digest
  `sha256:63a160daa7b2…`) extracted (121 files, 0 of 116 qwen4
  members missing) revealing **there is NO qwen4_moe implementation
  anywhere, including the image** — it serves Qwen4-35B-A3B through
  the **qwen4_exp family** via two upstream mechanisms extracted
  byte-exact: the registry alias (`registry.py:646-648`,
  `"Qwen4MoeForConditionalGeneration"` →
  `("vllm.models.qwen4_exp", "Qwen4ExpForConditionalGeneration")`)
  and the config-loader adapter (`config.py:444-455`, the
  `model_type=="qwen4_moe"` branch — "Temporary adapter until
  Transformers supports qwen4_moe configs" — rewriting model_type →
  `qwen4_exp` plus the nested text/vision sub-configs); OUR core
  (ced6857, the W14 install) already carries the full
  `vllm/models/qwen4_exp` package (amd/, common/, nvidia/, the three
  registry names, its own configs module) missing only those two
  wiring deltas; the released FP8 checkpoint staged at
  `/models/qwen4-35b-a3b-fp8` (57G, 55 files — never tracked; the
  authoritative HF sha256 manifest banked) and **verified 35/35
  LFS sha256 + 20/20 non-LFS size, zero mismatches**; and the
  delta-4 config question CLOSED EARLY — the released config.json
  piped through the adapter's exact rewrite parses COMPLETELY in the
  core's own `Qwen4ExpConfig` (all fields present: 40 layers,
  256/8 experts, `ple_layer_ids [2]`, `indexer_budget` 2048, the
  mtp block, the nested configs) — **no transformers bump** (the
  image's 5.24.1 is not needed; the vendor dispatch raises
  NotImplementedError on XPU, the exact radiance-override surface).
  The P7.3 port delta list is now exact: the registry alias + the
  config adapter (importing from the core's own configs module) +
  the radiance XPU tree (P7.2). Seven honest harness-defect records
  (all caught by their own LOUD fails: the two-pass tar -T
  extraction form; the wget -P basename trap; the ~380 KB/s
  single-stream rate fixed by 8 parallel workers; the
  double-prefix completeness check; the lfs.oid field name; the
  plugin-banner path pollution; the md5sum format diff). Banked
  `results/2026-12-05-p71-r354-qwen4-reference-extraction/`
  (VERDICT + the findings + the config-parse close + the
  verification evidence + the preflight + the extraction census +
  the instruments + the 816K extraction-cited reference tarball);
  the evidence-count claim sites re-told in the same PR (335
  evidence dirs / 306 VERDICTs of record).

## P7.0 — the qwen4-35b-a3b lane opens: the deep analysis + research (the verified recipe/config/donor ground truth, the same-vllm-commit vehicle decision, the B70 feasibility budget) (r353) (2026-12-04)

- **r353** — the owner's second-target-model directive (Qwen/
  Qwen4-35B-A3B per https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B)
  verified against primary sources before any adoption: the recipe
  page captured (the `vllm/vllm-openai:qwen4` image ONLY — no tagged
  vllm release carries qwen4_moe; nvfp4 KV + fp8 QSA-indexer cache
  flags; MTP k=3 with `index_share_for_mtp_iteration`; 39.7 GB FP8
  weights + 20.5 GB n-gram table host-RAM-offloaded by default; the
  text-only mode; the GB10 fp8-KV fallback precedent for hardware
  without NVFP4 support; no Intel GPU on the official hardware list),
  the model's own `config.json` captured byte-exact and
  parse-verified (Qwen4MoeForConditionalGeneration, model_type
  qwen4_moe, 256 experts / 8 active, the PLE n-gram table at layer 2,
  the native ViT tower, the 3x GDN : 1x QSA micro-block family the
  fork already serves on qwen3.8-27b-fp8, 1,048,576-token context),
  and the donor inventory regenerated (radiance's
  `qwen4_exp/xpu` the only Intel/XPU qwen4-family tree; NO qwen4_moe
  in ANY local donor — the only implementation anywhere is inside
  the public qwen4 docker image); THE VEHICLE FACT: our fork and
  radiance pin the SAME vllm core commit (`VLLM_STABLE_COMMIT`
  `ced6857afa0e…` byte-identical in both trees), so the core our
  certified images install already carries the qwen3_5 / qwen3_next
  / qwen3_vl trees radiance's qwen4_exp composes from — NO vllm
  bump, no base move, no torch/oneCCL change for the lane; the port
  = the image's qwen4_moe core-side files (extraction-cited, P7.1)
  + the radiance XPU override layer (the lawful shared-components
  lane) + the lazy 3-name registration pattern extended to the
  qwen4_moe names; the B70 feasibility budget holds at FP8 TP2
  (weights ~19.9 GB/rank, fp8 KV ~5.1 KB/token/rank — not the
  binding constraint — GDN state ~30 MB/seq/rank, the 20.5 GB PLE
  to host RAM per the recipe's own default posture), with perf named
  a P7.8 measurement, never a promise; the P7 phase set landed in
  the plan (P7.1 the reference extraction on the rig → P7.2 the
  shared-machinery port → P7.3 the qwen4_moe wiring → P7.4 build +
  first serve → P7.5 the PLE host-offload → P7.6 the KV/indexer
  dtype leg → P7.7 MTP k=3 → P7.8 the validation battery → P7.9
  certification); law 1 amended (CLAUDE.local 1a: the qwen4_moe
  MoE/PLE/expert-offload machinery lawful FOR THIS LANE; the
  dense-lane prohibitions standing unchanged for qwen3.8-27b-fp8);
  the skin-law symmetry governs every qwen4 boot (its own
  env/templates/parsers); banked
  `results/2026-12-04-p70-r353-qwen4moe-analysis/` (VERDICT + the
  recipe page + the model config + the donor inventory + instruments
  + changed-files + SHA256SUMS); the evidence-count claim sites
  re-told in the same PR (334 evidence dirs / 305 VERDICTs of
  record); certification unchanged — the gemma MX + LMCache
  cert-cut precondition governs the lane's certificate.

## P6.52 — the post-cert32 close-out arc + the owner's deep docs phase: the ungated-drift class closed to zero, the KV ladders completed, the three-pass total-document re-sweep COMPLETE, the gates and instruments control-proven, the current-state sweep + the sweep-coverage closure, the reports chart/table deep audit + the index-page carrier closure + the summary bank-ward trace + the Chat-capacity mirror + the data-page measured-table trace + the config/constants closure + the bank-digest layer + the lane-prose closure with the structural-skeleton pin + the residue closure with the skeleton pin corpus-wide + the duplicate-site registry extension + the guide-corpus value-block freeze + the history-corpus value-block freeze + the tool-bytes freeze with the gate-wiring law + the invocation cross-pin + the results-corpus residue freeze + the SIGPIPE class census + the MANUAL-class triage (r308–r352) (2026-12-01…12-04)

The docs/truth arc that followed the cert32 cut — no engine or image
bytes; every increment is a docs, gate, or tooling landing with its
own PR, bank, and VERDICT:

- **r308/b** — the r293 truth-instrument regression fixed + the cert32
  override section ported generator-side (three byte-diff oracles, the
  vacuous-Oracle-C disclosure).
  `results/2026-12-01-p649-r308-truthfix/`
- **r309–r314** — the ungated-drift class closed to ZERO members: the
  TESTING-arc 64K prescription un-drifted (r309); the evidence counts
  gated (r310) and the superseded-cert archive row gated (r311); the
  deep README/docs sweep (r312: 8 stale current-claims fixed, the doc
  map completed, the docs/reports corpus proven real/valid/complete by
  three instruments); the phase-ledger member gated (r313) and the
  derivation hardened against its own vacuity states (r314, both
  directions control-proven). `results/2026-12-01-p652-r312-docsweep/`
- **r315** — the docs/reports KV-ladder completion: the qwen/gemma
  kv-dtype tables + the TurboQuant tables + the capacity columns + the
  six charts extended from the hardcoded 2-rung snapshot to every
  banked certified rung (14→26 / 12→21 / 8→20 rows) under the per-lane
  ladder law; twelve false/stale prose claims fixed, the MX speed band
  0.42–0.89× and pool band 0.97–1.81× now DERIVED from the rendered
  banks; law-10 oracle 213/213 byte-clean, r293 132 ok / 0 FAIL.
  `results/2026-12-02-p652-r315-kvladders/`
- **r316** — the build-tutorial/dependency-validity sweep: the
  README's cert28-era build28 wheel identity corrected to the
  certified build34 page-128 wheel at both claim sites; the quickstart
  serve block restored to byte-identity with the canonical
  CONFIGURATION Step-2 block; the cert32-delta path forms made
  resolvable at all 8 user-facing claim sites.
  `results/2026-12-02-p652-r316-tutorial-deps/`
- **r317/r318/r319 — the owner's three-pass total-document re-sweep
  COMPLETE** (every document and document content re-swept at least
  three times): pass 1 mechanical truth (r317: twelve defects — the
  lmc_mx_boot_gate census hole, the missing knob rows, the naming-map
  false counts, the fp8_cont section promotion, the repaired cites,
  the bare-path forms); pass 2 content-truth re-read (r318: five
  defects — the Step-2 export count, the TQ TTFT-edge band
  −10…−16 % → −7…−17 % at all three duplicate-claim sites, the
  archive-coverage endpoint; the report band-prose class fixed
  generator-side under the three-sided law-10 oracle; the r306
  archive-freeze class closed at TESTING_HISTORY + MIGRATION_HISTORY
  and gated); pass 3 form/best-practice (r319: the t/s → tok/s unit
  drift at 12 sites; the final 29-doc × 3-pass completion ledger;
  per-pass defect totals 12 → 5 → 1).
  `results/2026-12-02-p652-r317-docsweep-pass1/`,
  `results/2026-12-02-p652-r318-docsweep-pass2/`,
  `results/2026-12-02-p652-r319-docsweep-pass3/`
- **r320/r321** — the three-pass holding instruments land as repo
  tools (`tools/ar/r318_reverify.py` + `tools/ar/r319_form_census.py`,
  byte-proven against their banked outputs, lint-clean under the
  pinned ruff 0.11.7 face) and join the testing doc's Evidence-layout
  section; all three corpus-truth instruments re-proven green at
  HEAD. `results/2026-12-02-p652-r320-holding-instruments/`,
  `results/2026-12-02-p652-r321-instruments-doc/`
- **r322/r323** — the r306 freeze class closed at its last three
  members: the changelog (the P6.50/P6.51 fold entry + the P6.52
  close-out-arc entry landed newest-first, the r322 heading-pattern
  block) and the STATUS-arc current-state doc (extended with the
  ledger-true phase record, the r323 phase-mention block), both
  with both-directions negative controls proven live.
  `results/2026-12-02-p652-r322-changelog-unfreeze/`,
  `results/2026-12-02-p652-r323-status-unfreeze/`
- **r324** — the phase-anchor family completes its last direction
  (the ledger-ahead inversion: a ledger row beyond the README claim)
  and the README quickstart serve block is held to byte-parity with
  the canonical CONFIGURATION Step-2 script on every run,
  extraction-guarded against vacuous equality.
  `results/2026-12-02-p652-r324-gate-family/`
- **r325** — the duplicate-claim-site parity registry: the canonical
  byte form of each multi-site claim (the TQ band, the 103.4
  record, the fp8-cont TTFT gain) pinned at every site where it is
  stated, with the band-derived-from-members guard closing the
  r318 defect class.
  `results/2026-12-02-p652-r325-duplicate-claims/`
- **r326/r327** — the never-a-vacuous-green law applied to the whole
  corpus: every dated check_currency block's negative direction
  re-proven live and banked (r326), and all three corpus-truth
  instruments (r293, the r318 reverify, the r319 census) proven to
  FIRE, not just to pass (r327).
  `results/2026-12-02-p652-r326-gate-corpus-controls/`,
  `results/2026-12-02-p652-r327-instrument-controls/`
- **r328** — the owner's current-state directive: every main doc
  presents cert32 as THE information (66 era-framing sites reworded
  across the twelve non-history docs, PATCHES included), era and
  versus framing moved to the history class; the two r318_reverify
  byte forms the directive reworded amended with banked fire-proofs.
  `results/2026-12-02-p652-r328-current-state-sweep/`
- **r329** — the record-span sync: the three follower records (this
  entry, the two evidence-index archive rows) re-synced to the
  canonical STATUS_HISTORY ledger through r328 after freezing at
  r318/r321 across seven increments, and the span-drift direction
  gated — the r329 block derives the current phase's max increment
  from the canonical ledger row and requires every follower record
  to carry it.
  `results/2026-12-02-p652-r329-record-span-sync/`
- **r330** — the count correction: the r329 record-of-record's
  CHANGELOG bullet count corrected — the r329 bank VERDICT
  (byte-frozen per the immutability law) and the landed r329 squash
  subjects (immutable git history) say "eight increment bullets
  landed"; the direct count is **six bullets covering the eight
  increments r322–r329** (the increment count conflated with the
  bullet count — the r317 false-count class, self-caught by the
  post-increment audit). The living records carry no false form;
  the correction-of-record is the r330 bank.
  `results/2026-12-02-p652-r330-count-correction/`
- **r331** — the era-residue sweep: eight era-framing sites that
  survived the r328 sweep behind its census display truncation
  (hit lines truncated at ~120 chars; the matching token hid behind
  a visible cert32 prefix and the classification mis-recorded the
  hits as current-cert mentions) — the equivalence phrase at four
  sites, the ship stamp, the wheel span, the content lineage chain,
  the fix-attribution stamps, the bake base, the MX-RESEARCH
  wheel-era and freeze attributions — all fixed with the
  r328-established current-state forms, and the residue-class claim
  gated: the r331 block bans the byte form of every era-framing
  phrase the corpus has fixed, zero tolerance across the twelve
  main docs, with reintroduction controls firing isolated.
  `results/2026-12-02-p652-r331-era-residue-sweep/`
- **r332** — the PATCHES era-residue sweep: the r328 restatement's
  Layer-2/3/4 survivors — six origin-cert stamps (cert8 ×2, cert12+,
  cert16+, cert18, cert19), five heading origin-cert parens, and three
  prose origin-cert mentions (the tq / Layer-3 / oneCCL entries) —
  found by the full-token-net census (the r331 net covered
  cert5/cert6/cert2x/cert3x only; cert3–cert19 were never swept — a
  curated token net repeats the display-truncation trap one level
  up), all fixed with the r328-established forms (lossless: the
  CHANGELOG holds every dropped fact, verified before each drop), and
  gated by three DERIVABLE laws — every Cert stamp states the current
  release or is the probe/tooling dash (empty derivation fails loud),
  no heading carries an origin-cert paren, and every other certNN
  token sits on a results/ bank path, CHANGELOG pointer, or tool
  name — immune to future forms no byte-ban list can enumerate, with
  three reintroduction controls proving each law fires.
  `results/2026-12-02-p652-r332-patches-era-residue/`
- **r333** — the reports-corpus current-state sweep: the eleven
  generated data pages (docs/reports minus README/METHODOLOGY — the
  last main-doc surface still leading with cert31 as the image of
  record, never in any census) restated generator-side under
  P139_CURRENT=1 (the corpus is generator-owned; hand edits are
  regen bytes) — Engine identity rows state the current certified
  release, origin-cert heading/bold/paren stamps and era labels
  eliminated (lossless: the CHANGELOG holds every dropped fact,
  verified before each drop), capture provenance preserved per the
  config-parity law with the reproduce-on-cert32 clause appended
  (the r293 form pin kept byte-exact); the law-10 flag-off oracle
  213/213 byte-identical, all thirteen reports files
  regen-reproducible (the generator adopts the r328-landed
  README/METHODOLOGY forms); five check_currency laws hold the
  bytes — the Engine-row current-release derivation (empty or short
  fails loud, the r314 family), no heading/bold/paren origin-cert,
  zero era labels — with five negative controls, every law proven
  firing, every restore byte-identical.
  `results/2026-12-02-p652-r333-reports-current-state/`
- **r334** — the nine-doc full-net carrier sweep: the last unswept
  main-doc surface (the nine docs outside PATCHES and the reports
  corpus) censused with the FULL cert token net — the r331 sweep had
  covered them with a curated net (cert5/cert6/cert2x/cert3x), the
  exact curated-net gap the r332 PATCHES sweep proved; exactly one
  defect-class member found (the CONFIGURATION deferral paren naming
  its inertness proof by origin certs with no evidence carrier — the
  r331 fix-attribution class), fixed with the technical fact + the
  gate bank (lossless: the bank VERDICT and the cert4 CHANGELOG entry
  hold the origin), and the class gated: every origin-cert token in
  the nine docs must sit on a line carrying an evidence carrier
  (results/ bank path, CHANGELOG pointer, or tool name) or inside the
  anchor-derived superseded-boundary paragraph — anchor loss fails
  loud, doc-set members' existence checked — with four negative
  controls, every law proven firing, every restore byte-identical.
  With r334 the corpus closure is complete: every main doc has now
  been swept by the full token net (r331 twelve + r332 PATCHES +
  r333 reports + r334 nine).
  `results/2026-12-02-p652-r334-nine-doc-full-net/`

- **r335** — the release-notes index laws: the sweep-coverage census
  — the complementary question after four token sweeps, was every
  fork DOC in some sweep's doc set? — enumerated the 29-doc corpus
  and found exactly one LIVING doc never covered by any sweep or
  gate: `docs/release_notes.md` (the other never-swept docs are the
  history class, era content by design); the audit found the doc's
  own superseded-marker convention applied to only 4 of its 22
  superseded entries (the marker-adding stopped at the cert26
  boundary) — 18 markers backfilled with the doc's own form (each
  naming its immediate successor + ship date), and the doc gated by
  three derivable laws keyed to the tag-derived latest release
  (currency header, newest-heading + Current-marker discipline,
  per-section Superseded markers, missing file/headings LOUD), with
  six negative controls every one firing with section-level
  specificity, every restore byte-identical; with r335 the
  coverage dimension is closed: every living doc swept + gated.
  `results/2026-12-02-p652-r335-release-notes-laws/`

- **r336** — the reports chart/table deep audit (owner MAJOR
  DIRECTIVE: "really deep analyze of all line graphs and table values
  … multiple tables and line graphs without table values and broken
  line graphs"): the full corpus audited mechanically — 200 SVGs,
  1571 markers, 1571 value labels, every table on the 11 data pages —
  and the 32-finding census held 21 real defects in exactly the
  directive's classes: 11 markers rendered BELOW the x-axis in 4 queue
  charts (the derived added-wait goes negative at the 1K rung and the
  zero-anchored axis cut them out of the plot — "broken line graphs"),
  12 chart-label sets carried by no same-page table (9 queue charts
  whose companion table lacked the n3 column, the gemma
  FP8-vs-W4A16 section with charts + prose and no table, the qwen
  overlay qf3 control series tabulated only on the incumbent's page —
  with the 124.4 s worst-user TTFT on no page at all — "line graphs
  without table values"), plus the `+-` malformed signed cell
  (`+-0.3 s` — a literal `+` outside the format spec prefixing the
  minus). All three fixed generator-side under the law-10 oracle (the
  fix delta = exactly the intended 20 files, 9 queue SVGs + 11 data
  pages; both regen sides byte-identity; the positive-minimum
  `y_from_zero=False` chart classes untouched), post-fix census 32 → 9
  (the 9 the classified by-design subtables), and held by five
  derivable check_currency laws + the 11-page/200-SVG corpus pin —
  the label-carrier law with NO whitelist: a new chart class must ship
  its table; the C6 control found the r333 Engine-row law
  self-consistent against corpus shrinkage, so the hard pin is the
  load-bearing vacuity guard; six negative controls all firing, every
  restore sha-identical, clean re-proof RC 0. The r293 truthcheck
  initially FAILED 9 checks post-regen (its queue mirror held the
  pre-r336 cell form) — fixed to mirror the generator, and the two
  NEW tables added to its trace set (weights-comparison 5 rows, qf3
  control 5 rows): the chain bank → table → chart closed at both
  links. `results/2026-12-03-p652-r336-chart-table-audit/`
- **r337** — the README leaderboard carrier closure (the MAJOR
  DIRECTIVE's "line graphs without table values" class on the one
  page the r336 walk structurally never walked): the gap hunt went
  structural — which chart SVGs are referenced by NO walked page? —
  and the orphan census over `docs/reports/charts/` found exactly
  the eight `*_all_*` leaderboard charts, every one referenced ONLY
  by `docs/reports/README.md` (the index page the r336 law-(c) walk
  excluded); the pre-fix census under the same mechanical ink-box
  method held **59 unc carried labels** (qwen all_decode 16/30,
  all_ttft 30/30, gemma all_decode 3/10, all_ttft 10/10; the four
  @ c8 bar charts already carried by the summary tables' own c8
  columns — rounded forms: 38 ↔ 37.9, 136 exact). Fixed
  generator-side (the r333 law) with two capture-only edits in
  `index_report`: the ladders capture (the same faces the chart
  draws, in the chart's own yfmt, the rung set the chart's own ctxs
  + the annex 131072 rung when the annex conc-1 face banks it) and
  the emission (each of the four line charts ships its companion
  ladder table; the bars keep the summary columns as their carrier,
  now stated in a sentence) — every cell byte-matches its chart
  label BY CONSTRUCTION. The law-10 oracle: leg A HEAD-generator
  regen vs the HEAD tree = **0 diffs** (213/213 files — the pre-fix
  state was generator-owned, zero hand drift), leg B the
  r337-generator regen vs the landed tree = **0 diffs** (the landed
  bytes are the generator's own output), leg C the delta = exactly
  `README.md` (the four companion tables + the bars sentence; no
  chart SVG, no data page). Post-fix census 59 → **0** (94 labels
  walked). The gate extended with the README existence guard, law
  (f) pinning the two ladder-table headers byte-exact, the README
  joined to the law-(a)/(c) carrier walk, and the per-page isfile
  guard (r314 family). Four negative controls all firing: C1 a
  ladder cell broken from its chart label → law (c); C2 the ladder
  header reworded → law (f) — the rev-1 incident recorded honestly:
  the first tamper hit one of the TWO tables sharing the header and
  the gate correctly stayed clean (EXPECT_MISSED), rev-2 tampers
  both; C3 the README renamed away → the guard + both header pins +
  the python walk all LOUD (4 HITs); C4 the bars' live carrier (the
  summary c8 cell broken from its bar label) → law (c) — the
  carrier-collision pre-catch recorded honestly: the '38' label
  double-traces via 37.9 and 37.8, so the '19' label with its single
  19.0 carrier was chosen, verified before any gate run; every
  restore sha-identical, clean-state re-proof RC 0, R337_CONTROLS_OK.
  The r293 truthcheck extended with `check_readme_ladders()` — the
  four ladders re-derived cell-by-cell from the banked faces
  (completion-bank r138 solo + the conc-1 fallback, the annex rung
  from the annex boot's conc-1 face, '-' when no face banks the
  rung), all tracing first-run, the instrument now **12 reports**,
  the bank → table → chart chain closed at both links on the index
  page too. `results/2026-12-03-p652-r337-readme-carrier/`
- **r338** — the README summary-table bank-ward trace (the r337
  self-audit): the landing claim "every table cell traces bank-ward
  through r293" was audited mechanically and found OVERREACHED — the
  two per-config summary tables (the leaderboards whose c8 columns
  carry the @ c8 bars) held ZERO bank-ward trace (r293's README
  coverage was the four r337 ladders only); the census counted 93
  cells (60 qwen + 33 gemma) at 0 traced pre-r338. Fixed with the
  ladders' sibling `check_readme_summary()`: peak decode (max over
  the lane's rungs under the solo_face precedence), Per-user/Agg/
  Tokens-hr/TTFT-max @ c8 (the first footer bank's c8 n8 face; the
  Tokens/hr cell derived from the RAW agg_tps_wall, not the rounded
  Agg cell), Outcome (the banked outcome.txt records), and the 128K
  annex column (the annex conc-1 face + the standing kv_pool cap,
  all banks agreeing on the gm4x pool 288,972 → cap 2); Chat
  capacity stays untraced BY DESIGN (the uc_verdict recommendation —
  interpolated prose whose own carrier is each lane page's capacity
  tables), stated in the instrument's own ok() lines. Both tables
  trace first-run (no drift in the shipped bytes; the defect was
  coverage, not corruption) and the instrument covers 13 reports.
  The check_currency r338 law (g) pins the two summary header rows
  byte-exact — with the law's own collision defect caught pre-run
  and recorded honestly: a plain substring grep would stay green on
  a qwen-only header loss because the gemma header line CONTAINS the
  qwen form as a prefix (the r337 C2 class); `grep -x -F` whole-line
  matching fixes it and the C2 control runs exactly that trap
  scenario. Seven negative controls all firing (C1 the measured
  cell, C2 the -x collision trap + the r293 byte-exact-header
  co-fire, C3 the gemma form, C4 the derived cell, **C4b the
  DISCRIMINATING control — 490K → 489K, the exact value a WRONG
  rounded-cell derivation would print; only the raw agg distinguishes
  them — proving the raw-value derivation, not assuming it**, C5
  the annex cell, C6 the outcome record), every restore
  sha-identical, clean-state re-proof of BOTH tools RC 0,
  R338_CONTROLS_OK. Zero corpus bytes touched (two tools + records
  only — no oracle legs needed; docs/reports byte-identical to the
  r337 landing). The r337 errata recorded honestly here (its bank
  immutable): the r337 VERDICT §10 heading "Files changed (11 + this
  bank)" overcounts by one (the list it heads names 10 tracked files
  + the bank). `results/2026-12-03-p652-r338-summary-bankward/`
- **r339** — the Chat-capacity bank-ward trace, the by-design
  remainder retired: the r338 scoping was audited and found WRONG
  in its framing — r293 already held the full uc_verdict mirror
  (control-proven in the earlier legs, running every pass for the
  lane pages' capacity/guidance checks), so the recommendation
  column needed only the last mile: `_uc_short_cell` mirrors the
  generator's `_uc_short` for USE_CASES[0] (the green 8K conc
  grid of the main cell, else the annex cell; the note's short
  form split at ' (', else '{cap} req', else '-'), all 9 shipped
  cells re-derive FIRST-RUN (ALL MATCH — no drift; the defect was
  coverage, not corruption), summary-table coverage 84/93 →
  93/93, the retirement recorded honestly in the r339 VERDICT
  (the r338 bank immutable, the r337-errata convention). Four
  controls machine-captured: C1 a qwen cell ('~3' → '~9') fires
  naming row+col, C2 the gemma annex-row cell ('~2' → '~8') fires,
  **C3 the DISCRIMINATING tilde-drop — '3 concurrent requests' is
  exactly the cap-only form; only the note-form derivation
  distinguishes them, proving the derivation, not assuming it**,
  C4 the empty-grid '-' form fires (qf3 banks green 8K faces);
  the tamper-verify gate is new in this leg (a failed tamper
  marks MISS and SKIPS the tool run — no vacuous firing), every
  restore sha-identical (ALL_4_RESTORES_OK), clean-state re-proof
  of r293 AND the gate RC 0, R339_CONTROLS_OK; the two
  unexercised mirror branches (the '{cap} req' no-note form, the
  annex fallback) disclosed honestly in the VERDICT, as was the
  controls script's own rev-1 pre-run catch (the qf3 cell string
  asserted twice is actually UNIQUE — qf0's TTFT column is 23.4).
  Zero corpus bytes (one tool + records; law (g) already pins
  both summary headers; no oracle legs when the generator is
  untouched). `results/2026-12-03-p652-r339-capacity-mirror/`
- **r340** — the data-page table census + the measured-class
  bank-ward trace: the r339 landing claim ("the bank → table → chart
  chain holds at every link on every walked page") audited at the
  TABLE level and found overreached — the r293 coverage was
  page-keyed, and a mechanical census of every markdown table on the
  11 data pages (250 total) against the instrument's actual parse
  keys found 78 with ZERO bank-ward trace (PRE 172/78): the 44
  per-preset concurrency grids (20 TQ + 15 MX on the qwen kv page,
  9 MX on the gemma kv page — the very grids the r336/r337 carrying
  tables were built from), the 9 System-throughput Condition tables
  + their tokens/hour prose, and the gemma 64K closure. Closed with
  three instrument families — `check_kvdt_conc` (the `_mx_conc_lines`
  mirror: the cok face filter, the base ng[1] scaling denominator,
  the 8-column row incl. the ITL p90, the refusal branch with the
  all-temps `conc_face_count`, byte-exact heading anchors),
  `check_kvdt_64k` (the closure's branch order: 'refused' at 131072,
  'decode-refused' + the vacuous count, the plain dash row), and
  `check_sys_tp` (the Condition rows + the tokens/hour prose derived
  from the RAW peak aggregate, never the rounded cell) — plus the
  two primitives `itl_p90` / `conc_face_count` and the bank-scope
  soundness proof (the footer's banks[0] holds zero conc faces for
  every preset cell, so the full-footer owner ≡ the generator's
  scoped `cell_owner`). All 54 tables trace FIRST-RUN (no drift —
  coverage, not corruption), census POST 226/24, the 24-residue
  classified mechanically as exactly the config/constants class
  (18 legends + 2 Category menus + 2 capacity cliffs + 2 config
  deltas — the r341 scope). Seven controls machine-captured: C1 a
  TQ measured cell fires naming lab+ctx+row; C2 a Condition Peak
  cell (179 → 182 tok/s) fires WHILE the standing gate stays CLEAN
  on the tampered tree — the agg-ctx chart's '179' label
  double-traces through the sweep table's own 179 cell, the r337 C4
  carrier-collision class observed live at the gate (the capture
  banked — law (c) is structurally blind to a drifted cell whenever
  another same-page cell carries the same value); **C2b the
  DISCRIMINATING raw-vs-rounded prose tamper (645.83 → 644.40 K =
  exactly 179×3600 — only the raw-agg derivation distinguishes
  them; fires quoting the raw-derived prose, proving the
  derivation, not assuming it)**; C3 the min-into-mean
  column-mapping trap value fires; C4 the t0.0-only face-count trap
  value fires (the all-temps count proven); C5 the
  missing-128K-branch trap value fires; C6 a renamed heading fires
  the heading-absent branch. Every tamper verified on disk before
  its run, every restore sha-identical, clean-state re-proof of
  r293 AND the gate RC 0, R340_CONTROLS_OK; the rev-1/rev-2
  incidents recorded honestly (the C6 signature pre-run catch, the
  C2b capture-sig mis-frame — a capture defect, not an instrument
  defect — the C2 co-fire expectation corrected to the documented
  blind-spot finding, and the perl `\Q..\E` @-interpolation trap: a
  bare '@128K' is silently swallowed as an empty array, no match,
  no error, replaced with the binary python tamper helper for
  rev-3); the unexercised refusal/dash/nan branches disclosed in
  the VERDICT; the census's own rev-1 catch recorded (the dropped
  KV-pool key putting 9 traced tables in the residue, corrected
  before any number was quoted). Zero corpus bytes (one tool +
  records; the bank-ward trace IS the gate, running standing in
  r293). `results/2026-12-03-p652-r340-page-tables/`
- **r341** — the config/constants closure + the METHODOLOGY page:
  the r340 residue traced and the table census closed at 260/260.
  The 24-table data-page residue (18 UX band legends, 2 dtype
  Category menus, 2 capacity cliffs, 2 config-delta tables) plus a
  discovery — METHODOLOGY.md, the one walked page (linked from the
  README's Cross-cutting section) holding 4 tables with ZERO r293
  coverage (the r340 census walked the 11 data pages only;
  docs/reports holds exactly 13 files) — 28 tables, all tracing
  FIRST-RUN (coverage, not corruption, the fourth consecutive leg):
  the capacity cliffs re-derived BANK-WARD in `check_kvdt_cliffs`
  (pool via the control-proven `pool_of_src` chain, caps
  `pool // (ctx + 664)`, the `gkv_auto16` BOOT_FAIL source override,
  the `CLIFF_POOL_FACTS` fallback mirroring the generator's last
  resort), the legends/menus/deltas pinned in `check_config_pins`
  at the generator's band constants + the shipped CURRENT-era bytes
  with every named cell existence-checked against the banks (all 25
  verified banked), and METHODOLOGY joining the walk in
  `check_methodology` (identity + metrics pinned, every cited
  results/ bank + the two harness files existence-checked); the
  walk grows 13 → 16 reports. Census 232/28 → 260/0 with the keys
  PAGE-SCOPED (the honest PRE for METHODOLOGY — the annex
  `| Field | Value |` key proves nothing about the identity table;
  and the census's own rev-1 catch: the README ladder key matched
  only the qwen pair, the gemma ladders shipping without the 64K
  rung, fixed to the common prefix before any number was banked).
  Seven negative controls live + machine-captured (C1 the
  DISCRIMINATING +664-overhead proof — 389 = the no-overhead trap
  value 398,363 // 1024; C2 the pool cell; C3 a legend site; C4 a
  menu fact; C5 the DISCRIMINATING row-confusion trap — 262144 =
  the kvauto row's value; C6 the METHODOLOGY stale-image tamper with
  the gate capture proving NEW coverage — check_currency CLEAN on
  the cert32→cert31 tree, the currency laws pin the main-doc
  anchors, not the Engine-row image tag; C7 the table-missing
  branch), every tamper verified on disk, every restore
  sha-identical, clean-state re-proof of r293 (16 reports) AND the
  gate RC 0, the banked transcript ending R341_CONTROLS_OK; the
  rev-1 capture defect recorded (C7's second signature quoted the
  `_pinned_table` missing-branch form — the instrument fired
  correctly, the expectation was wrong, fixed and re-run) and the
  instrument's own first-run crash recorded (the new block's
  `POOL_FACTS` redefined a name r293 already held for the r138-solo
  era-fixed pools — a loud crash before any green, renamed
  `CLIFF_POOL_FACTS`). Zero corpus bytes (one tool + records;
  docs/reports byte-identical to the r340 landing).
  `results/2026-12-03-p652-r341-config-constants/`
- **r342** — the bank-digest layer: the deep-truth sweep extended to the
  banks themselves. The SHA256SUMS layer held ZERO standing coverage (a
  grep across every gate and instrument returns nothing), and the
  discovery census found 224 SUMS files / 8,044 verified lines beside
  **156 digest mismatches**, **22 unresolvable lines**, and **118 of the
  293 VERDICT banks with no SUMS at all** (102 lawful pre-convention +
  16 post-convention gaps). Every mismatch classified by git-history
  walk (every line hashed against every historical blob): 143
  BORN-REDACTED (133 tracked + 10 untracked — the lawful host-address
  redaction pass, proven per line by zero drift since first commit +
  the in-file REDACTED markers), 5 EDITED-POST-SUMS (all collateral of
  ONE documented language-sweep commit), 3 SUPERSEDED-BY-RERUN,
  2 PRE-FINAL-VERDICT-CUT, 3 SELF-LISTING-PRE-APPEND; every
  unresolvable line classified (5 rig-homed absolutes per the 100 MB
  law, 6 never-shipped dumps, 5 excerpt-only full logs, 1 stale
  cut-time temp, 5 parent-dir cross-refs the instrument's anchor set
  resolves and verifies). The tree restored — 16 standard-form SUMS cut
  for the post-convention gap banks (668 lines, all verifying
  first-run) + 96 already-listed evidence files force-added (10
  born-redacted missed adds + 86 listed-and-verifying), zero banked
  bytes modified, disclosed as the sanctioned restoration class. The
  standing instrument `tools/ar/r342_bank_digests.py` enforces five
  rules: every listed line resolves under the first-existing-anchor-
  wins set and digests true OR carries a frozen pin held to the
  CURRENT bytes (further drift = STALE pin); every unresolved line
  pinned classified; every post-convention VERDICT bank carries a
  SUMS; the pre-convention set is exactly the pinned 102, both
  directions; and the manifest layer — every SUMS file's own bytes
  pinned (a dropped, added, or edited LISTED line is drift even when
  every survivor verifies), no unpinned manifest exists, and complete
  manifests must still cover their banks (completeness derived
  mechanically, never hand-asserted). The bootstrap re-freeze
  exercised the registry's growth path live (240 → 241 pins). Wired
  into `check_currency` as the r342 law (~15 s over the corpus).
  Eleven negative controls green rev-2 — the C1 pin-staleness and C8
  anchor-resolution discriminators, C5 manifest-line-drop isolated
  from completeness, C6 the completeness rule proven against a real
  unlisted file (the rev-1 scaffolding's own in-tree backup fired it,
  the incident recorded honestly), C7 the unpinned-manifest
  bootstrap — every tamper verified on disk before its run, every
  restore sha-identical, clean-state re-proof RC 0,
  R342_CONTROLS_OK; the tool's five first-run defects and both rev-1
  capture defects recorded honestly in the VERDICT.
  `results/2026-12-03-p652-r342-bank-digests/`
- **r343** — the lane-prose closure + the structural-skeleton pin:
  the deep-truth sweep extended beyond tables. The 403-line prose
  census (every non-table, non-fence, decimal-carrying line on the
  13 walked pages + the root README) isolated the genuinely
  untraced measured class to exactly 27 sentences (3 per lane page:
  the solo speed span, the band interpretation, the TTFT
  interpretation) — all 27 re-derived bank-ward in r293's new
  `check_lane_prose` with the generator's own derivations (the
  `_ctx_edge`/`_solo_fill_edge` band edges, both R287 branch
  variants — the degenerate single-request forms ship on the two
  gemma fp8/mxfp8 lanes, the loaded forms on the other seven —
  first-run green: coverage, not corruption, the fifth consecutive
  leg) and the 27 static generator sentences pinned
  (`STATIC_PROSE_PINS`: the pool note + the two Notes bullets per
  page). And the live-proven silent-SKIP blind spot gated: a
  one-byte heading edit made the r342-landed instrument print
  "SKIP … no ITL section" and stay GREEN — every section-regex
  check quietly zeroed — so the 9 lane pages' heading/caption
  skeletons (620 lines, both image-caption forms, fences excluded)
  are digest-pinned per page (count + sha256, `PAGE_SKELETON`) and
  wired to run BEFORE the section checks. Prose coverage goes
  29 → 334 of 403 with the 69-line residue classified mechanically
  as the r344 candidate (38 hand-annotated banked-fact narrative
  lines on the kv pages + READMEs, 27 config/identity prose lines,
  3 gemma prompt-budget blockquotes, 1 provenance bullet). Eight
  negative controls live (C1 the discriminating pair: the SAME
  heading tamper GREEN + silent-SKIP on the HEAD instrument, then
  FIRED with the order-proof skeleton-FAIL-before-SKIP on the tree
  instrument; C2 a caption edit; C3 the count arm 63-vs-64 on a
  deleted heading; C4 a solo-span measured cell with the skeleton
  still pinned; C5 the band %; C6 the TTFT %; C7 a static-pin byte
  with the skeleton still pinned), every tamper verified on disk
  before its run, every restore sha-identical, clean-state
  re-proof RC 0, R343_CONTROLS_OK, the battery script's rev-1
  vacuous-guard defect (an empty replacement byte string is
  "present" in any file) recorded honestly — the tamper-verify
  gate skipped the run, no vacuous firing. Banked
  `results/2026-12-03-p652-r343-lane-prose/`, zero corpus bytes,
  both evidence-count claim sites re-told (324 dirs / 295
  VERDICTs).

- **r344** — the residue closure + the skeleton pin corpus-wide: the
  r343 census's 69 residue lines all dispositioned — zero untraced
  prose left anywhere in `docs/reports/`. The 41 pin-able lines (the
  27 config/identity census members + 3 gemma model-identity lines
  the decimal census never saw + 3 blockquotes + the kv pages'
  hand-annotated paragraphs + the Banks provenance bullet + the
  index's cert32/TTFT/solo-faces lines) held as FULL physical-line
  pins (`PROSE_PINS`, 71 entries, prefix-anchored one-hit-per-page at
  freeze, chunk-wrapped under the 120 ruff face) in the new
  `check_prose_pins`; the qwen KV page's three derived sentences join
  the bank-ward walk in `check_kvdt_prose` — the TurboQuant
  cost-of-capacity sentence (worst relative solo delta, 93 %), the
  MX-vs-fp8 bands (0.42–0.89× speed / 0.97–1.81× pool), and the
  annex's prefill-quadratic fit constants (the b pair tracing to the
  r299 bank's fit table; the 1.47–1.53e-9 MX-class band re-derived
  from the r296 bank's three qwen MX-KV fits) — all first-run green:
  coverage, not corruption, the sixth consecutive leg
  (r338/r339/r340/r341/r343/r344) — and the standing internal-ratio
  check had held only ratio-from-pair, so the b constants themselves
  were UNVERIFIED before r344, proven live by the C7 discrimination
  (a swapped pair keeping the ratio consistent stays GREEN on the
  standing check and fires only the new bank trace). The
  structural-skeleton pin extends to ALL 13 walked pages (the two
  KV-dtype pages 79/40 lines, the reports index 21, METHODOLOGY 11 —
  pinned from main()), closing the silent-SKIP class corpus-wide;
  the C1 pair proves the extension live (a caption byte on the index
  page: HEAD GREEN — those four pages' captions watched by nothing —
  tree FIRED with the digest arm). The boundary drawn honestly per
  line: 1 residue line already held (the fpc re-read tail), 10
  structural, 7 root-README lines held by the currency/registry laws
  (the release-badge URL anchor, the Certified-release anchor, the
  r325 registry members, the evidence-count site), and 6 root-README
  duplicate-site lines — main-doc prose outside phase F's
  docs/reports corpus, each with its canonical carrier named
  (17.25/39.77 → CONFIGURATION:330; the FP8-AR/MNBT/defer figures →
  the CONFIGURATION postures) — scoped as the r345 candidate (the
  r325 registry extension). Nine negative controls live (C1a/C1b the
  PRE/POST caption pair; C2/C3/C4/C8 pin breaks across the pin
  classes; C5/C6 the derived sentences; C7 the discriminating
  pair-swap), every tamper verified on disk before its run, every
  restore sha-identical, clean-state re-proof RC 0 + check_currency
  RC 0, R344_CONTROLS_OK, the instrument's first-run defect (the
  r296 section-header parse firing found-0-of-3 LOUD before any
  green), the battery's rev-1 environment defect (bare `bash`
  resolving to WSL — the MSYS bash invoked explicitly in rev-3), the
  banking-sequence incident (a first re-freeze cut against
  pre-correction VERDICT bytes — the re-cut chain run in full), and
  the changed-files self-listing staleness (the two-pass fixed-point
  write) all recorded honestly. Banked
  `results/2026-12-03-p652-r344-residue-prose/`, zero corpus bytes,
  both evidence-count claim sites re-told (325 dirs / 296 VERDICTs),
  the r342 registry consciously re-frozen (243 manifest pins; the
  growth path proven: MISMATCH/MISSING/PRE byte-identical,
  FROZEN_SUMS +1 exactly).

- **r345** — the r325 duplicate-site registry extension: the last named
  boundary class from the r344 residue census (the 6 root-README
  duplicate-site lines) closed in the gate — every multi-site figure
  that ships in the root README now carries a per-file LINE-COUNT pin
  (14 byte-stable forms, 41 file-level pins), so neither cross-file
  site deletion nor intra-file single-site drift can pass — the
  carrier-collision blind spot caught by design: CONFIGURATION ships
  the defer regression at three sites and the MNBT band at three, so a
  presence-only row stays green while one silently drifts; the census
  counts are the pins. The registry is built from a MECHANICAL
  full-token census across all 124 tracked markdown docs, not the
  narrative carrier list — which MISSED real sites (the release-notes
  posture line, the oneccl patch README — a file no walk ever
  covered, PERFORMANCE:879/882, CONFIGURATION:610/806, envs.md:113)
  and named a phantom (STATUS-arc holds no 51.16 anywhere). The
  FP8-AR faces ship in two byte forms ("−13 %" at five sites,
  "−13.0 %" at the patch README + the PERFORMANCE A/B table) — each
  form pinned at its own censused files, and the README:108 band must
  still DERIVE from the four face members (min/max, the r325 TQ
  precedent; C4 proves the double fire). The no-duplicate boundary
  held honestly: the kv guide's third "boot-day free" site stays with
  r293's PROSE_PINS, the reports-corpus "+4.2 s" (mxfp8-k0) is a
  DIFFERENT measured figure with a coincident value held by its own
  r293 trace, and CHANGELOG mentions are history records. Nine
  negative controls live (C2 the DISCRIMINATING intra-file drift: one
  of CONFIGURATION's three sites drifts, the count arm fires 3→2
  where presence stays green; C8 the no-over-watch discriminator: the
  registry stays silent on the coincident reports value while the
  r336 chart law and r293 fire on their own bytes), every tamper
  verified on disk, every restore sha-identical, clean-state re-proof
  RC 0, R345_CONTROLS_OK. Three honest defect records: the
  band-extraction first-run LOUD fire (the could-never-match
  ellipsis-adjacency regex vs the shipped "−3.8…−13" form), the rev-1
  battery pristine-sha bookkeeping defect (9 false RESTORE_BAD, tree
  actually pristine), and the rev-1 C8 capture-expectation defect
  (full-gate-clean expected, the r336 chart law correctly co-fires —
  registry silence is the discriminator). Banked
  `results/2026-12-04-p652-r345-registry-ext/`, zero docs/reports
  bytes, both evidence-count claim sites re-told (326 dirs / 297
  VERDICTs), the r342 registry consciously re-frozen (244 manifest
  pins; the growth path proven: MISMATCH/MISSING/PRE byte-identical,
  FROZEN_SUMS +1 exactly).

- **r346** — the guide-corpus value-block freeze: the one docs surface
  never coverage-censused — the 41 fork-owned markdown docs OUTSIDE the
  r293-walked corpus (eight arc-guides + envs + release_notes, seven
  external_patches READMEs, 24 patches/ per-patch docs, tools/pcie) —
  censused mechanically (every figure token on every non-fenced line:
  2017 occurrences, ZERO unanchored — REGISTRY 53 / DUP 1213 / LAW 185
  / BANKED 566; every guide figure traces to a walked page, a law byte,
  or a banked artifact), and the open class diagnosed honestly: TRUTH
  was never open on this corpus — DRIFT was (no law pinned a single
  guide-doc value site, the r318 defect class: any digit in any of the
  50 figure-bearing tables or 214 figure-bearing prose blocks could rot
  silently). The closure is a FREEZE, not a derivation — the guide docs
  are hand-told, there is no generator to invert (unlike docs/reports),
  so the proportionate standard is the r343 count+sha pattern applied to
  whole VALUE BLOCKS: tools/ar/r346_guide_digests.py pins every
  figure-bearing block (kind, 48-char anchor, sha256, line count), the
  per-file block COUNT as the outer pin (the r345 lesson: counts are
  the pins) and the pinned FILE SET with empty lists for the 8
  zero-block docs (a first figure anywhere fires) — wired into
  check_currency as the r346 law; the fixed point proven (--freeze
  regenerated at the landed tree byte-identical to the spliced block).
  The boundary drawn honestly: headings are never blocks (guide
  headings carry only version/tag identity — the currency-law domain);
  bare-integer-only prose lines are the r343 config/identity class; and
  blocks carrying r325/r345 registry forms are frozen whole — the
  registries are FORM-level relation watches, this is the BLOCK-level
  freeze, both fire on the same tamper each on its own bytes (C7/C8
  prove the co-fire live). Nine negative controls machine-captured (C1
  dtype-matrix cell drift, C2 posture-prose drift, C3 whole-table
  delete, C4 first figure in a zero-block doc, C5 rewritten header, C6
  the scoping discriminator — a non-figure prose edit stays GREEN, C7
  the registry co-fire on the multi-site "+4.2 s" where the two
  survivors are the r345 count arm's live 3→2, C8 the 571-char
  single-line row co-fire, C9 the long-tail patch-README evidence
  figure), every tamper verified on disk before its gate run, every
  restore sha-identical, clean-state re-proof RC 0, R346_CONTROLS_OK.
  Seven honest defect records: the walker's first-cut infinite loop
  (heading treated as a run start, killed at the 120 s timeout), the
  stdout encoding pair (cp1252 crash on U+2264 + the CRLF fixed-point
  false-FAIL, both fixed by reconfigure utf-8/newline="\n"), the
  census's three revisions (VERDICT-only bank check 93 UNHELD →
  all-bank-text 1 UNHELD → comma-form + DUP-priority 0; the "853,220"
  false-unanchored diagnosed by grep to its comma-form bank byte), the
  battery rev-1 in-memory abort (newline-count assert on a 10-line
  slice), the rev-2 stranded-tamper incident (capture bug after the
  write, restore moved into finally — no future capture bug can strand
  tampered bytes), the rev-3 tamper-verify defect (the on-disk
  predicate demanded global absence of the old byte at the three-site
  "+4.2 s" form; corrected to write-landed + new-byte-present), and the
  instruments first-run LOUD fail (RC 126 — bare-name legs resolved
  through MSYS PATH to non-executables, fixed to the r345
  Windows-python form). Banked
  `results/2026-12-04-p652-r346-guide-blocks/`, zero docs/reports and
  zero guide-corpus bytes (the freeze exists to pin them UNTOUCHED), both
  evidence-count claim sites re-told (327 dirs / 298 VERDICTs), the r342
  registry consciously re-frozen (245 manifest pins; the growth path
  proven: MISMATCH/MISSING/PRE byte-identical, FROZEN_SUMS +1 exactly).

- **r347** — the history-corpus value-block freeze, the living set +
  the --diff discriminator: the ONE fork-owned tracked-markdown class
  still never value-censused after r346 — CHANGELOG.md +
  docs/history/*.md, carved out of the r346 census as "history records
  (the r325 convention)" — and that convention honestly re-examined: it
  holds only the CLAIMS direction (a history mention is not a
  duplicate-site claim); it never held DRIFT, and the standing laws on
  these files are presence/consistency watches only (phase-ledger rows,
  superseded-cert row, entry headings, ledger-vs-claim — the
  r311/r313/r322/r323/r324 family) pinning not a single VALUE site.
  Discovery-censused mechanically (every figure token on every
  non-fenced line: 6 files, 1056 occurrences, ZERO unanchored — DUP
  649 / BANKED 292 / LAW 115 / REGISTRY 0 — the census machinery
  transferred clean from the corrected r346 rev-3 script, zero
  revisions). But this corpus is LIVING BY DESIGN — the newest
  CHANGELOG bullet, the Standing-state paragraph, and the P6.52 rows of
  the three history ledgers are legitimately re-told at every
  close-out — so a plain freeze would fire on its own convention: the
  law names the LIVING SET in its module docstring and ships `--diff`,
  which must show the pin delta at every conscious re-freeze is EXACTLY
  the living set (CHANGELOG: +1 bullet block when the new bullet itself
  carries a figure — a figure-free bullet adds no pin — + the
  standing-state pin; the three ledger table pins; the cert-table pin
  only on a cert cut) — anything else is a drift to disposition before
  the push. The law
  itself: tools/ar/r347_history_digests.py pins all 84 figure-bearing
  blocks (62 CHANGELOG prose bullets, PERFORMANCE_HISTORY's 15 incl.
  its 3 tables, CONFIGURATION_HISTORY's 3, the three ledgers as single
  contiguous table blocks) with the r343 count+sha pattern (kind,
  48-char anchor, sha256, line count; the walker INLINED — a law
  tool's bytes govern its own law, no cross-tool coupling), per-file
  block COUNT and the pinned FILE SET as the outer arms (a new
  docs/history/*.md carrying a figure fires), wired into
  check_currency as the r347 law; the --freeze fixed point proven
  byte-identical. Nine negative controls machine-captured (C1/C2/C5
  the sha arm on three different files, C3 the whole-table delete,
  C4 the rewritten block first line, C6 the scoping silence — a
  non-figure header-prose edit keeps the full gate GREEN, C7 the
  co-fire — the STATUS cert-table cell tamper fires BOTH the r311
  superseded-cert row law AND the r347 table sha, each on its own
  bytes, C8 the --diff living-set discriminator — a one-byte
  standing-state edit makes the gate FAIL while --diff names EXACTLY
  the one changed living pin, C9 the unpinned-doc arm — a new
  history doc carrying a figure fires), every tamper verified on disk
  before its gate run, every restore sha-identical, clean-state
  re-proof RC 0, R347_CONTROLS_OK. Three honest defect records (the
  cmd_diff insertion-cascade defect found at DESIGN time, before any
  living-set green was claimed — the first-cut --diff was index-aligned
  so this increment's own bullet insertion mid-list would have cascaded
  all ~57 later CHANGELOG pins as changed/gone instead of naming the
  one added block + the one re-told pin; fixed to the anchor-aligned
  prefix/suffix form before the close-out and re-proven in a
  four-scenario battery — the C8 byte-form preserved, the
  pure-insertion no-cascade proof, the composite close-out shape, the
  --freeze fixed point + the standalone gate, R347_DIFF_REPROOF_OK; the
  reproof script's own two first-run matcher defects — the S1
  expected-string hyphen where the shipped anchor carries the em-dash,
  and the S4 two-byte embedded-slice tail artifact, both reproof-harness
  bugs not tool bugs, fixed and re-run clean; and the
  gate-during-battery operational note — a manual full-gate run while
  the control battery was live read the battery's own C2 tamper window
  and reported a false DRIFT on a CONFIGURATION_HISTORY block, not a
  tool defect: no gate runs while a battery is live). The close-out
  re-freeze exercised the living-set path at landing: this increment's
  own records re-tells moved exactly the set that legitimately moves
  (--diff captured: the standing-state pin + the three ledger pins;
  the r347 bullet itself is FIGURE-FREE — its numbers are integer
  counts, outside the DEC/INT_UNIT census net, the corpus-wide
  bare-integer identity convention — so it enters the corpus watched
  by the outer arms but adds no pin), the re-splice proven at the
  fixed point, the full gate clean at the re-frozen tree. Banked
  `results/2026-12-04-p652-r347-history-blocks/`, zero docs/reports
  bytes, both evidence-count claim sites re-told (328 dirs / 299
  VERDICTs), the r342 registry consciously re-frozen (246 manifest
  pins; the growth path proven: MISMATCH/MISSING/PRE byte-identical,
  FROZEN_SUMS +1 exactly).

- **r348** — the tool-bytes freeze + the gate-wiring law: the
  always-loop question after r347 — who watches the law tools
  themselves? — answered by a three-class census: (1) the GATE WIRING —
  check_currency invoked exactly three law tools (r342/r346/r347)
  with no standing watch on the invocation set, so a dropped or
  commented-out `if !` block was a SILENT GREEN: dropping one call
  defeats that entire law forever (the keystone silent-defeat
  scenario of the whole r308-r347 edifice); (2) the STANDING TOOL
  BYTES — the gate trio (check_currency.sh itself, validate_docs.py,
  leak_sweep.sh + leak_sweep.allow), the three gate-invoked digest
  laws, and the three standing instruments (r293/r318/r319) carried no
  digest watch: a weakened check lands through every gate (the r318
  ungated-drift class on the most load-bearing bytes in the system);
  (3) the 107 one-shot historical scripts — never invoked by anything
  standing, git-watched provenance only, out of scope by design. The
  law: tools/ar/r348_gate_wiring.py — the sha256 freeze over the 10
  standing files (the detection arm: any byte change in any
  law-carrier fires, named per file) + the mechanical wiring parse of
  check_currency's invocation set with argv pins (the diagnostic arm:
  a dropped law call is NAMED, not just sha-fired; a sneaked argv
  fires missing + unpinned naming the argv), the legitimate-move set
  named in the module docstring (r342's sha at every bank landing —
  the chained re-freeze; r347's at every records re-tell;
  check_currency's at every new law wiring; the wiring list grows one
  entry per law landing; r348's OWN bytes self-excluded — a file
  cannot embed its own sha, the watch on them is git itself, the one
  surface whose tamper model requires a commit), wired into
  check_currency as the r348 law (the wiring list grew one entry at
  this landing — the law's own call, frozen in the same increment);
  10 negative controls = 11 runs live and machine-captured (C1 a
  gate-invoked law tool's bytes drift; C2 a standing instrument's
  bytes drift — r293, a file the gate never invokes, only r348
  catches it; C3 a wiring block DELETED — the dropped-law
  silent-green kill, the wiring arm NAMES the tool while the
  check_currency sha co-fires; C4 a wiring block commented out; C5
  the allowlist bytes drift; C6 the one-shot scoping silence — the
  full gate GREEN, r348 absent; C7 an argv sneaked onto a law
  invocation — missing + unpinned naming the argv while the r347 law
  itself still runs green; C8 r342's bytes drift with --diff naming
  exactly the one legitimate move; C9 r348's own bytes tampered —
  the self-exclusion boundary, the full gate GREEN, r348 absent;
  C10 the growth-discipline pair — an unpinned standing entry fires,
  a stale pin fires), every tamper verified on disk before its gate
  run, every restore sha-identical, clean-state re-proof RC 0,
  R348_CONTROLS_OK (11 runs / 0 miss / 0 restore-bad); the honest
  defect records (the battery's rev-1 verdict predicate hard-coded
  10 hits where the design is 10 controls = 11 runs, the C10 a/b
  pair — every control fired, the FAIL line was the mis-counted
  constant, the r345 rev-1 bookkeeping class found by its own
  first-run LOUD fail, fixed to the derived count and the battery
  re-run clean; the controls harness's first draft carried dead
  scaffolding, rewritten to do_simple/do_block before any gate ran,
  with report() taking the computed ok and the rc checks entering
  both verdict paths); the bankchain with the NEW CHAINED STEP (after
  the r342 re-freeze the chain re-freezes r348 itself, because r342's
  and r347's shas — pinned inside FROZEN_TOOLS — just moved:
  246 -> 247 manifest pins, +1 exactly, the only added r342 line the
  manifest pin; the r348 --diff at the final tree names exactly the
  two legitimate moves and nothing else; the verifier clean at 247);
  banked results/2026-12-04-p652-r348-gate-wiring/ (VERDICT + the
  three-class census + the controls transcript + instruments + the
  fixed-point changed-files census + SHA256SUMS), the P6.52 ledger
  row extended and all follower records re-told at r348 — with r348
  the laws digest the lawgivers: no byte of the standing enforcement
  edifice can weaken silently.
- **r349** — the invocation cross-pin: the always-loop question after
  r348 — who watches the WATCHER's own invocation? — probed live and
  the hole found REAL: with the r348 wiring block commented out of
  check_currency the full gate stayed GREEN — r348 pins
  check_currency's sha, but that pin is only evaluated when r348 runs,
  so removing the one call silences the whole tool-bytes law: the
  keystone silent-defeat scenario alive for exactly one invocation,
  its own (a watcher invoked by the gate cannot catch its own
  invocation's removal; the only possible watchers are the other
  gate-invoked laws). The fix: every OTHER gate-invoked law now holds
  the gate's bytes — r342/r346/r347 each gained FROZEN_GATE (the sha
  of tools/check_currency.sh, verified in their own gate paths,
  re-frozen through their own --freeze), so removing ANY subset of the
  four invocations short of all four leaves a survivor that fires on
  the changed gate bytes (the survivor enumeration); the one silent
  state left is silencing ALL FOUR calls — the absolute floor, the
  same tamper model as r348's self-exclusion, only git watches
  (disclosed, proven live by C5). r348 re-frozen over the moved
  r342/r346/r347 shas (--diff names exactly the three, proven at the
  pre-splice state; fixed point byte-identical; --diff clean) and its
  legitimate-move docstring extended with the cross-pin class (at
  every new law wiring all three cross-pinned laws re-freeze, then
  r348). 7 controls = 8 gate runs live and machine-captured, ALL
  FIRST-RUN (C1 the r348 call commented out — the discovery probe
  itself, now a full-gate FAIL with the three cross-pins co-firing and
  r348 absent; C2 the call deleted; C3 a FROZEN_GATE pin itself
  tampered — exactly ONE cross-pin fires, the false-positive direction,
  with r348's tool-bytes drift co-firing on its own bytes; C4 the
  scoping silence — a different standing tool edited, the cross-pins
  silent; C5 the disclosed floor — all four calls commented, the gate
  GREEN with every law line absent; C6 the partial-refreeze
  discriminator — with only r342 re-frozen at the tampered gate, r342
  goes clean while r346/r347 still fire, and the restored gate under
  the tampered-state pin fires r342 AGAIN: the pin tracks LIVE bytes,
  not freeze-time state; C7 the r348 self-exclusion re-proven at the
  r349 tree), every tamper verified on disk before its gate run, every
  restore sha-identical (try/finally), clean-state re-proof RC 0,
  R349_CONTROLS_OK (8 runs / 0 miss / 0 restore-bad, zero battery
  revisions). The honest harness-defect records (all in the Temp
  harnesses, never in the landed tools — the three tools and the r348
  re-freeze all ran first-run: the fixed-point script's missing
  --freeze argv, found by its own first-run LOUD fail; the CRLF
  normalization — r342's piped emission carries CRLF where the repo is
  LF, the r346 encoding-pair class in a new form; the splice boundary
  defect — the re-freeze script's first cut left the closing brace in
  the tail slice and doubled the delimiters, caught by the SyntaxError
  LOUD on the same run, repaired byte-exact, the arithmetic fixed and
  re-proven idempotent; plus the bank-time identity scrub — the first
  instruments.txt capture carried the Windows user path, caught by the
  bank-time leak_sweep at RC 1, scrubbed byte-exactly at the one line,
  the re-frozen tools restored from their pre-chain snapshots and the
  full bankchain re-run first-run at the scrubbed bank). Zero
  docs/reports bytes, no law-10 oracle legs
  (no generator touched), both evidence-count claim sites re-told in
  the same PR, banked results/2026-12-04-p652-r349-crosspin/ (VERDICT
  + the discovery probe census + the controls transcript + instruments
  + changed-files + SHA256SUMS), the P6.52 ledger row extended and
  all follower records re-told at r349 — with r349 the last one-call
  kill is dead: no single edit can silence any law of the standing
  edifice.
- **r350** — the results-corpus residue freeze: the always-loop
  question after r349 — the watchers are watched and the invocation
  set is cross-pinned, but every law of that edifice watches CLAIMS
  (docs, ledgers, registries) and TOOLS: who watches the BANKED CORPUS
  ITSELF, the evidence layer every one of those laws derives from? —
  censused through five revisions, each defect found by its own
  first-run LOUD fail (the v2 union coverage first run VACUOUS —
  pin-dir keys built with os.sep backslashes against forward-slash
  rel paths, the r348 OS-separator class in a new form; the v3
  C-class prefix matching stealing files under pinned sub-banks of
  unpinned parents, the p635-telemetry lesson; the v4 raw-name
  coverage matcher over-counting the residue by 81 files across 8
  banks — the early-cut bare-name manifest forms the gate resolves
  through anchor candidates every run — so the law derives coverage
  through the tool's own census(), the only form whose coverage claim
  equals what law 1 actually verifies: uncovered 4452 -> 4371, residue
  pins 647 -> 566). The measured answer: 4371 tracked bytes under
  results/ rode the evidence currency unverified, four classes — B
  2600 under the 102 pre-convention VERDICT banks (set-pinned,
  digest-less BY DESIGN, the disclosed class), C 1205 under 24
  unpinned pre-convention non-VERDICT working dirs, D 64 the
  results/-root REDACTION notes, E 502 the open class: uncovered
  bytes under pinned-manifest banks including 40 VERDICTs of record
  and 31 companion manifests — the manifest layer proved every LISTED
  line and the manifest's own bytes, but nothing demanded the SUMS be
  the WHOLE bank, and a tampered verdict of record rode silently. The
  closure lands INSIDE r342 (no new gate wiring — check_currency's
  bytes do not move, the cross-pins hold): FROZEN_RESIDUE pins every
  D+E file by digest (566 per-file pins, derived from the tree through
  the tool's own --freeze, never spliced from a discovery scratch),
  FROZEN_NONVERDICT_PRE pins the 24-dir working set B-parity
  (membership without digests, equality-checked both directions
  against the mechanical derivation), and the no-growth arm demands
  every uncovered non-exempt tracked byte be a pinned residue file — a
  new bank must be born complete (the banking chain already cuts
  flag-1 manifests) or the byte consciously re-frozen. 9 controls = 9
  gate runs, rev-2 ALL GREEN (C1 the residue VERDICT-of-record tamper
  -> RESIDUE DRIFT named per file; C2 the REDACTION root-note tamper;
  C3 the residue companion deleted -> vanished; C4 the new uncovered
  tracked byte index-staged, the realistic landing-time scenario; C5
  the new pre-convention working dir -> set-grown AND no-growth
  co-firing on the same tamper; C6 the VERDICT planted under a frozen
  working dir -> the gone arm PLUS the law-4 pre-convention co-fire,
  two laws one tamper each on its own derivation; C7 the scoping
  silence — a LISTED covered file tampered fires the manifest layer
  while EVERY r350 arm stays silent; C8 the disclosed membership
  boundary — a new tracked byte under a frozen working dir keeps the
  full gate GREEN, the B-parity design live; C9 the clean-state
  re-proof), every tamper verified on disk before its gate run, every
  restore sha-identical (try/finally), the battery baseline re-checked
  after every control. Two honest rev-1 harness defects disclosed
  (C4's tamper closure omitted its git-add — the tamper-verify law
  refused the control before any gate ran, no false green possible;
  C6's expectation demanded 1 fail where the co-fire legitimately
  fires 2 — the tool fired both correctly, the r345-C8
  capture-expectation class). The fixed point proven over all seven
  r342 blocks (FROZEN_GATE byte-identical — no gate edit); the
  two-stage r348 re-freeze at this close-out disclosed in the VERDICT
  (the pre-bankchain stage absorbing the r342 extension + the r347
  re-splice so the instruments capture runs green at its tree; the
  bankchain's chained step absorbing the r342 manifest-pin move); the
  bank BORN COMPLETE so it adds NO residue pin — the no-growth law's
  own discipline exercised live at its own landing. Zero docs/reports
  bytes, no law-10 oracle legs (no generator touched), both
  evidence-count claim sites re-told in the same PR, banked
  results/2026-12-04-p652-r350-residue-freeze/ (VERDICT + the
  five-revision census + both battery revisions + instruments +
  changed-files + SHA256SUMS), the P6.52 ledger row extended and all
  follower records re-told at r350 — with r350 every tracked byte
  under results/ is watched: the evidence layer itself, the thing
  every other law derives from, held digest-for-digest or named
  inside its disclosed boundary.

- **r351** — the pipefail/SIGPIPE class census corpus-wide: the
  always-loop question after r350 (the SIGPIPE law was fixed and
  censused IN THE GATE ONLY — who else in the tracked shell universe
  carries the class?) answered by measurement: the universe 670
  tracked .sh (632 fork-owned, 38 upstream at base bd1a278 — the r346
  boundary), 586 with pipefail headers, 1274 lines carrying a piped
  early-exit consumer (grep -q / grep -m / head / sed q), every one
  classified through five census revisions (each defect its own
  first-run LOUD fail: the v1 dead scaffolding; the v2 producer-size
  + errexit dimensions that split the 495 raw consumed-status rows
  into hazard vs bounded; the v3 fork/upstream split with the
  universe-header display bug; the v4 continuation-join + inner-shell
  single-quote parity — the cert-build two-line forms a line-level
  scanner mis-classed HAZARD-STREAM, the join promoting HAZARD-VAR
  42 → 68 and MANUAL 550 → 477, the row set frozen; v5 prose-only,
  the completed law in the header, rows byte-identical at
  c25bd58cbbc0d4ea657c2ac88453ed55) into the six-class taxonomy
  (HAZARD-STREAM 23+1 upstream / HAZARD-VAR 68 / FORM-BOUNDED 467 /
  SAFE-VALUE 158 / SAFE-NOPF 69+7 / MANUAL 477+1), with the mechanism
  COMPLETED BY THE BATTERY'S OWN FIRST-RUN MISS: the synthetic
  single-line value could not fire at ANY size (a 45-cell matrix, all
  RC=0) because grep can only early-exit on a COMPLETE LINE —
  single-line mega-values and tail-position DONE markers immune at
  any size, the fire needing a MULTILINE value with the needle in an
  early line (the canonical r350 form: needle in the heading, line 1
  of ~700), every one of the 51 consolidated experiment cells
  deterministic (141 / 0 / 0 as predicted per shape); and the
  disposition ZERO LIVE-FIREABLE SITES: the r350 gate fix the only
  live instance ever (proven complete by C6: 2 here-string arms,
  0 piped arms), every live pull/ship/trace capture remote-guarded
  (the grep|cut pipes inside the double-quoted remote command, remote
  shell default options + the || true guard, the local $( ) carrying
  no pipe at all — C5), the cert-build/gate IMAGE_MANIFEST family
  TRUE outer form but firing-shaped never firing-sized — bounded by
  its own fixed <1KB producer with the watch condition named (if the
  manifest format ever grows past the pipe buffer the gates
  false-HIT), the true-form remainder confined to immutable banks,
  dead one-shots, and the upstream boundary — no fix lands, no new
  wiring (the one-shot corpus stays the r348 disclosed class; the
  standing bytes stay r348-digest-watched; a standing re-census law
  would duplicate that watch at the cost of a gate edit and a
  670-file walk per push), 12 controls green at rev 3 (C1-C7: the
  r350-form sensitivity, the four-form producer discrimination, the
  continuation-join, the three-shape mechanism battery, the
  live-capture immunity, the standing-shell disposition + the r350
  arms, idempotence), six honest harness-defect records disclosed
  (the $BIGneedle variable-name trap, the C7 tuple TypeError, the C5
  needle over-specification, the wrong C6 zero-consumers assertion,
  the broken first-matrix multiline block, the census assembler's
  index-aligned diff — the r347 insertion-cascade class re-committed
  at bank time and caught the same way, 343KB → 117KB), zero
  docs/reports corpus bytes, no law-10 oracle legs (no generator
  touched), both evidence-count claim sites re-told in the same PR,
  banked results/2026-12-04-p652-r351-sigpipe-census/ (VERDICT + the
  five-revision census with the completed-law header + the 51-cell
  boundary experiment + the rev-3 controls + instruments +
  changed-files + SHA256SUMS), the P6.52 ledger row extended and all
  follower records re-told at r351 — with r351 the r350 class is
  closed at corpus scope: every tracked shell byte that carries a
  piped early-exit consumer is classified, the mechanism measured to
  its boundary, and the one live-fireable instance already fixed.

- **r352** — the MANUAL-class triage: the r351 census's residue class
  closed by measurement: the always-loop question after r351 (the r351
  VERDICT dispositioned the MANUAL rows with an eyeball — who checks the
  eyeball?) answered by re-running the frozen r351 scanner UNTOUCHED
  over the full universe and dispositioning EVERY one of the 478 MANUAL
  rows by mechanical rule, the honest erratum first (the r351
  disposition's conclusion right, its population phrasing wrong: the
  live-path MANUAL rows are 446 across 225 files, not "57/58 in
  tools/ar" — the r338→r337 precedent: conclusion right, population
  corrected, the proof now per-row), the disposition order BANKED (32,
  results/ — the r350 immutable class) → UPSTREAM-BOUND (1, the r346
  boundary) → DEAD-ONESHOT (421, the r348 disclosed boundary) → the
  live-file bound rules (GUARDED 1 / BANNER 12 / SOCKET-TABLE and
  DOCKER-PS and CURL-RESPONSE — the rules live, zero live rows in those
  classes, the scanner itself pre-classifying ss -tln / docker ps forms
  FORM-BOUNDED / SINGLE-LINE-VAR 7 — the grep -c counters and the curl
  /v1/models capture, shape-A immune at any size / MATCH-BOUNDED-GREP 4
  — the boot-marker pulls and the 'torch ==' pin probe, the match volume
  the marker's own emission count) → LIVE-UNBOUNDED ZERO, proven not
  assumed; the LIVE set conservative by design (22 files, every member
  named by a current recipe — the mechanical invoker chains for the
  component build inners, the standing gates, the W14 restore recipe,
  the owner-directive batteries, the current cert32 build/gate pair),
  the converse risk measured (the dead-side audit: 53 rows across 37
  files would classify unbounded if their files were live — every file
  provably historical, the p147_mxkv family, the cert10-era recon legs,
  the closed research lanes, the superseded gates — the boundary
  enumerated file-by-file, deadside_audit.txt); the rev-1 honest record
  (the triage instrument's own first-run assertion fired 4
  LIVE-UNBOUNDED rows — the terminal class not vacuous — two rule
  defects caught by that first-run LOUD fail: the naive split('|')
  truncating the producer at a pipe INSIDE a grep pattern, and the
  word-space-word multiword requirement missing 'torch =='; both
  replayed mechanically at C7); 7 controls ALL FIRST-RUN GREEN (no
  battery revisions): the terminal-class sensitivity, the 9-row
  rule-discrimination battery with both negative discriminators, the
  scope precedence, the LIVE_SET boundary, the r351-bank reconciliation
  (478 == 477+1), idempotence, and the rev-1 replay; NO tool bytes, NO
  gate wiring (the r351 standing-guard decision governs — the standing
  bytes stay r348-digest-watched, a standing re-census would duplicate
  that watch), zero docs/reports corpus bytes, no law-10 oracle legs (no
  generator touched), both evidence-count claim sites re-told in the
  same PR (333 evidence dirs / 304 VERDICTs of record), banked
  results/2026-12-04-p652-r352-manual-triage/ (VERDICT + the per-row
  census + the dead-side audit + the controls transcript + instruments +
  changed-files + SHA256SUMS), the P6.52 ledger row extended and all
  follower records re-told at r352 — with r352 the r350 class is closed
  at full mechanical depth: every consumer row in the tracked shell
  universe classified, and the residue class dispositioned per row
  rather than trusted.

Standing state: the arc rests — the improvement map is
measured-exhausted (no remaining lawful lever ≥ 10 %); the corpus is
held by the standing gates (check_currency's live anchors,
validate_docs, r293, the committed instruments), every gate anchor
and instrument carries banked both-direction control evidence
(r326/r327), and every main doc presents the current certified
release as THE information (r328) — the reports corpus included
(r333), the full-token-net sweep closure complete (r334), the
sweep-coverage dimension closed with the release-notes index gated
(r335), and every chart marker inside its plot with every chart
label tracing to a same-page table cell (r336), the index page's
leaderboard charts included (r337), and every summary/ladder
table cell on the walked pages re-deriving bank-ward through
the truth instrument (r338), the Chat-capacity recommendation
cells included via the verdict mirror (r339 — 93/93, no
by-design exceptions), every measured table on the data
pages included via the per-preset/Condition/closure mirrors
(r340), and the config/constants class included via the cliff
bank-ward derivations + the pinned config bytes with METHODOLOGY
joining the walk (r341 — 260/260 tables on every walked page,
zero residue, the table-coverage dimension CLOSED), and the banks
themselves verifying digest-for-digest through the standing r342
instrument (every listed line digesting true or carrying a frozen,
drift-guarded classified exception; every manifest byte-pinned with
mechanical completeness enforcement; every post-convention bank
covered), and the prose outside the tables held too — every
face-derived lane sentence re-derived bank-ward with the static
generator prose pinned and the heading/caption skeletons
digest-pinned so no section check can silently skip (r343 — 334 of
403 censused prose lines covered, the 69-line hand-annotated
residue scoped for r344), and the residue itself closed — every one
of those 69 lines dispositioned (41 full-line prose pins, the qwen
KV page's derived sentences re-derived bank-ward including the
prefill-quadratic fit constants tracing to the r296/r299 banks, 1
pre-held, 10 structural, 7 currency/registry-held, 6 root-README
duplicate-site boundary lines carrier-named as the r345 candidate)
with the structural-skeleton pin extended to all 13 walked pages so
no section check anywhere can silently skip (r344 — zero untraced
prose in docs/reports, the prose dimension closed corpus-wide). And
the duplicate-site boundary itself closed in the gate: the six
root-README multi-site figures registered with per-file line-count
pins — the registry rebuilt from a mechanical full-token census (the
narrative list had missed real sites and named a phantom carrier),
every shipped byte form pinned at its own sites, the FP8-AR band
held to its member derivation, and the no-duplicate boundary held
(the reports corpus's coincident values stay with their own r293
traces; the registry never watches the reports corpus) — r345, the
last named boundary class from the r344 census. And the last unswept
docs surface — the 41 fork-owned guides, patch READMEs and
external-patch READMEs outside the walked corpus — censused (2017
figure occurrences, zero unanchored) and frozen block-by-block: every
figure-bearing block pinned anchor+sha+count, the per-file counts and
the file set as the outer arms, so no guide value site can rot
silently either (r346; the freeze pins the corpus untouched — the
form-level registries still watch their own bytes on the same lines).
And the history corpus — CHANGELOG and the five archived ledgers, the
one class the r346 census had carved out as history records — censused
(1056 figure occurrences, zero unanchored) and frozen the same way,
with its LIVING sites named: the per-increment re-tells of the newest
bullet, the standing state, and the ledger rows re-freeze consciously
through --diff, which must show exactly the named living set (r347;
everything else in the corpus is pinned UNTOUCHED). And the watchers
themselves watched — the gate's own invocation set and the bytes of
the 10 standing law tools frozen and drift-guarded (r348: a dropped
or commented-out law wiring is NAMED, any byte drift of a gate, a
digest law, or an instrument fires, the legitimate moves per bank
landing / records re-tell / new-law wiring named in the law's
docstring and proven by --diff at every re-freeze, and r348's own
bytes the one deliberate exception — self-excluded, because a file
cannot embed its own sha; the watch on them is git itself, the one
surface whose tamper model requires a commit). And the one-call kill
closed with it — the invocation cross-pin: the r349 discovery probe
found the full gate GREEN with the r348 wiring block commented out (a
watcher invoked by the gate cannot catch its own invocation's
removal), so every other gate-invoked law now also holds the gate's
own bytes (r342/r346/r347 each freeze check_currency's sha in
FROZEN_GATE), and removing any subset of the four invocations short of
all four leaves a survivor that fires on the changed gate bytes (r349;
the all-four floor stays git-watched, the disclosed boundary). And the banked corpus itself held — the results-corpus
residue freeze: the one surface no law watched was the evidence layer
every other law derives from; its uncovered tracked bytes censused at
4371 across four classes (the pre-convention VERDICT-bank bytes
already set-pinned; the pre-convention working dirs; the REDACTION
root notes; the open residue under pinned-manifest banks, 40 VERDICTs
of record included) and closed inside r342 — every digest-bearing
residue file pinned (566), the working dirs a frozen membership set
B-parity, and no new uncovered byte can land (a bank must be born
complete or the byte consciously re-frozen) — r350, the evidence
layer watched on its own bytes. And the class itself swept corpus-wide — the r350 SIGPIPE law had been fixed in the gate alone; the early-exit-consumer class censused across every tracked .sh (670 files, 586 pipefail headers, 1274 consumer lines, the six-class taxonomy through five revisions) with the mechanism completed by the battery's own first-run MISS (grep early-exits only on a COMPLETE line: single-line mega-values and tail-position DONE markers immune at any size — the fire needs a multiline value with the needle in an early line) and zero live-fireable sites: the standing pair clean (leak_sweep zero consumer rows; every check_currency capture SAFE-VALUE, the two r350 arms the here-string form), the live pull/ship captures remote-guarded, the cert-gate manifest family bounded by its own fixed producer with the watch condition named (r351, the class measured to its boundary on every tracked byte). And the census's own residue closed by measurement — the MANUAL class the r351 disposition had left to an eyeball re-derived per row with the frozen scanner imported untouched: 478 rows dispositioned by rule (32 banked, 1 upstream, 421 dead one-shot with the would-be-unbounded converse enumerated — 53 rows in 37 provably-historical files — and 24 live rows, every one carrying its own measured bound: a guard join, a tool banner, a single-line value, or a marker pattern), LIVE-UNBOUNDED zero, the r351 eyeball's conclusion standing with its population phrasing corrected (r352, the eyeball closed by measurement).

## P6.50/P6.51 — phases 4 and 5 of the improvement plan closed: the MTP-acceptance × KV-K hybrid lever measures empty; the W4A8 custom-kernel ceiling rate-free (r289–r292) (2026-11-30)

- **Phase 4 (the MTP-acceptance × KV-K precision hybrid lane) CLOSED
  EMPTY** — the analysis leg (r289) framed the pool-vs-acceptance
  tradeoff and the decisive acceptance probe (r291) measured it: V
  byte-identical at every n1 face, K byte-identical at the cleanest
  face — the hybrid lever (K at fp8 + V at e2m1) measures EMPTY, and
  mxfp4 KV is dominant at every measured operating point. No engine
  bytes.
- **Phase 5 (the W4A8 activation lane) ARITHMETICALLY CLOSED on Xe2**
  — r292 pinned the W4A8 custom-kernel ceiling rate-free at ≤ 0.78 %
  decode / exactly 0 prefill against a strictly-positive conversion
  tax.
- No engine or image bytes from either phase — cert32 was triggered by
  the P6.49 improvement arc (the fp8-KV continuation override)
  instead.

`results/2026-11-30-p650-r289-accept-analysis/`,
`results/2026-11-30-p650-r291-accept-probe/`,
`results/2026-11-30-p650-r292-w4a8-analysis/`

## P6.49 — the reports-completion law CLOSED: the full docs/reports surface re-measured on cert31 and regenerated from the banks (2026-11-30)

The owner's law (2026-11-29): every `docs/reports/` test up to date on
the LATEST certified image, captured at every context step
1K/8K/32K/64K/128K, honest refusal rows where a rung genuinely cannot
serve. Closed by four battery legs plus one regen, and sealed by the
phase-F truth-sweep:

- **r286 the qwen record-face leg** (PR #228) — 10/10 cold faces on
  cert31, the master-pid census truth (the EngineCore-scrub
  disposition confirmed on every boot); the record faces the
  completion bank then re-measured with warm twins.
- **r287 the completion battery, solo** (PR #231) — 18/18 cells,
  162/162 faces: gold cold + warm twin at every banked rung, 18/18
  per-boot MASTER env censuses, zero refusals, zero deaths. The gemma
  MX-KV lanes SERVE on cert31 — the r278 windowed-Triton reroute
  (PR #217) proven in production: gkv_m4 (e2m1) 10/10 over the full
  1K-128K ladder, gkv_mk 10/10, gkv_m8 8/8 at 1K-64K under maxlen
  65536 — lanes that banked 100% first-decode refusals in r240b/r240c.
  The honest price measured, not hidden: the windowed-Triton
  correctness path costs ~4-6x decode versus the fp8-KV weights lane
  at the same rungs. qf3 record: decode 93.8/74.4 tok/s at 1K/128K,
  TTFT gold 105.73 s → warm 2.64 s (135,616 hit tokens). Phase-4
  acceptance data banked: kvm4 (e2m1 K) 3.53 at 32K vs kvm8/kvmk
  3.87-3.90 (~9% e2m1-K acceptance cost, V-precision free). Bank
  `results/2026-11-29-p649-r287-complete/`; docs/reports regenerated
  from the cert31 banks the same day (53 files).
- **r288 the conc-completion battery, GEMMA HALF** (PR #237) — banked
  GREEN: the gemma conc cells re-measured cert31-current at every
  rung, cold faces by protocol. Bank
  `results/2026-11-30-p649-r288-conc-gemma/` (108 conc faces) — the
  era-31 evidence for the gemma conc columns.
- **r290 the conc-completion battery, QWEN HALF** (PR #253) — 13/13
  cells, 355/383 groups (the 28 non-OK ALL honest KV_CAP clamps — the
  engine's own pool-vs-need arithmetic banked as grid ends), census
  13/13, 983 request faces with n_fail=0 on every one, zero boot
  failures. The MX KV lanes' first cert31 conc grids at the certified
  LMC-free posture (`lmc_lines=0` banked in every kvm posture.txt);
  pools byte-stable vs cert28; kvm4's long-rung faces gain on cert31
  (128K n1 34.6 → 40.2 tok/s, +16%). Bank
  `results/2026-11-30-p649-r290-conc-qwen/`.
- **The ONE regen (2026-11-30)** — both conc banks in a single
  `P139_R287=1 p139_report.py` run over the full 8-bank argv; the
  generator's era surgery (PR #236) resolves every cell to its cert31
  owner by argv order, so every era note, footer Banks line, and
  posture label flips from "pending re-measurement" to measured
  cert31 values — no manual edits, the bank dir name IS the
  provenance. The KV-dtype footers name the value-owning banks (the
  r293b provenance fix). The r293 truth-check — the phase-F
  instrument, 128 checks — passes GREEN on the regenerated tree with
  zero edits: every traced value re-derives from the banked artifacts.
- **r295 the phase-F deep truth-sweep** (PR #255) — the final sweep of
  the whole `docs/reports/` surface beyond the instrument: all charts
  ink-box-audited (200 SVGs, zero same-class text collisions, canonical
  rung ladders on every context axis), the METHODOLOGY/README prose,
  and the 12 invocation blocks' wrapper-source text against the live
  serve script. Six real defects found and FIXED in the generator:
  the three stale r240b-era 64K prose claims contradicting their own
  tables and charts (F1), the README attribution drift r240b/r240 →
  r290/r288/r287 (F2), the vestigial METHODOLOGY 64K example (F3),
  the LMCache posture imprecision — the MX KV lanes certify LMC-free
  (F4), the invocation blocks' wrapper-source drift + the missing
  qwen `--chat-template` flag every real boot carried (F5, grep-proven
  on all 22 banked qwen serve logs), and the orphan `gw_agg8_ctx.svg`
  (F6, removed — a chart the current generator cannot produce). The
  fix landed under the law-10 oracle (scratch-regen byte-diff =
  exactly the 11 intended files; SCRATCH_EQ after the in-place regen)
  and the instrument re-verified 128/128 GREEN on the fixed tree.
  Bank `results/2026-11-30-p649-r295-truthsweep/`.

The completion-law consequence: no `docs/reports/` value rides a
superseded-image bank anywhere — the qwen and gemma conc columns are
cert31 bytes (r288/r290), the solo/warm columns are cert31 gold
(r287), and the superseded cert28 banks are named in every footer as
the historical record they now are.

## rel/v0.30.0-b70-cert32 — P6.49: the fp8-KV continuation override; the fp8-KV lane's prefill quadratic halved, opt-in (2026-12-01)

The certificate cut of the r296→r304 improvement arc. cert32 = the
cert31 content + the fp8-KV continuation override:

- **The image** `vllm-arc:v0.30.0-b70-cert32` (manifest
  `cert32_fork_sha=39302ee15879b9b2a3c9ab860a22277f82cb751f` = PR
  #260, the r299 in-tree landing; built by
  `tools/ar/r300_build_cert32.sh`, `cert32_built_by=r300`): cert31 +
  the TWO-file `vllm_gaudi` delta — `vllm_gaudi/xpu/patches/fp8_cont.py` (NEW:
  `Fp8ContAttentionBackend`/`Fp8ContAttentionImpl` subclassing the
  wheel FlashAttention backend; on the r298-proven continuation shape
  only — single-seq chunked prefill, plain causal, window-free,
  q_len ≥ 128, no padding/cascade/mm-prefix/rswa — dequant-gathers the
  cached paged-fp8 prefix into fp16 via the engine's own view chain,
  rank-safe out-of-kernel `_descale`, concatenates the raw live chunk,
  dense-varlen flash `fa_version=2`; the first chunk skips the pool
  read; decode + non-continuation calls inherit the wheel) +
  `platform.py` (routes fp8/fp8_e4m3 to it ONLY under `ARC_FP8_CONT=1`;
  default = pristine wheel routing = cert31 behavior byte-for-byte).
  Wheel + `.so` pins inherited from cert29/30/31 and re-asserted
  in-image.
- **The mechanism evidence**: the r296 burst analysis measured the
  fp8-KV prefill quadratic at 2× the MX class; the r297 source read
  closed the confounds (LMCache posture zero-benefit, dispatch map
  byte-mirrored, the TQ-dequant hypothesis refuted); the r298
  engine-exact A/B pinned ALL of the 2× on the in-kernel fp8 dtype path
  of the paged-fp8 flash walk (1.90–1.93× at every rung, paging free,
  the MX pre-stages at 1.1 % of lane cost — conversion-bound per the
  Xe2 no-native-FP8-dot law).
- **The certification**: the r301 twelve-leg battery (the r280 eleven
  + the fpc validation cell) on the cut image — the eleven inherited
  legs GREEN (disc red=0 on 24/24 cells, LP_NAN=0, LONGRETURN/T1_SEED
  absolute PASS on every qwen leg, GEMMA_COMPARE PASS under the r283
  rule, garbage 15/15, kernel health 0), the fpc leg green on both
  activation census lines + the codeword corruption face (both
  override data paths) + the 131072 TTFT face (75.36 s cold on the cut
  image). The battery's single RED — a temperature-1 sampled-text
  REP-LOOP on the fpc code class — was classified KNOWN-CLASS by the
  r303 census (base rate NOT elevated: fpc 0/12 vs default-lane ctrl
  2/12; coherent-enumeration trip-mode on the deliberately repetitive
  code prompt; the cert6-era DEFAULT-lane precedent; the r280/r301
  gates gate `t1_garble` byte-identically — a gate-consistency
  first-hit) and dispositioned by the r304 amended-verdict replay (the
  r283 form: fail-loud conditions, the census bank the required
  evidence artifact, the negative control byte-reproduces the RED) —
  `R264_CERT_PRECONDITION gemma_mx+lmcache=[ m8g:GREEN m4g:GREEN
  mkg:GREEN lmc:GREEN ] rest=[ all GREEN, fpc dispositioned ] … ->
  CERT_CUT_ALLOWED`.
- **The record**: `ARC_KVDTYPE=fp8_e4m3` + `ARC_FP8_CONT=1` (opt-in):
  TTFT 2.92 / 13.89 / 30.56 / 75.42 s at 8K/32K/64K/128K n1 cold vs
  the fp8-lane baselines 3.00 / 15.22 / 36.43 / 98.29 (−2.9 /
  −8.7 / −16.1 / −23.3 %, r299 two independent boots), prefill
  quadratic b 2.9184e-9 → 1.6140e-9 (ratio 0.553 vs the MX class
  1.47–1.53e-9; the linear term preserved), decode +
  non-continuation calls byte-identical to the wheel.
- **The close-out commits add zero engine bytes** — this tag's docs +
  banks only (the marker-free law).
- **Docs currency**: every current-facing doc repoints to cert32 in
  the same PR (README/STATUS/CHANGELOG/release_notes/PERFORMANCE;
  the new `ARC_FP8_CONT` knob documented in envs.md +
  CONFIGURATION-arc.md).
- Evidence: `results/2026-11-30-p649-r296-burst-analysis/`,
  `results/2026-11-30-p649-r297-prefill-path-read/`,
  `results/2026-11-30-p649-r298-kernel-probe/`,
  `results/2026-12-01-p649-r299-fp8cont/`,
  `results/2026-12-01-p649-cert32-battery-r301/`,
  `results/2026-12-01-p649-r303-t1census/`,
  `results/2026-12-01-p649-r304-amended-replay/`.

## rel/v0.30.0-b70-cert31 — P6.47: both gemma MX-KV defects closed; the native MX KV lane certified on both models (2026-11-29)

The certificate cut of the gemma close-out ladder. cert31 = the cert28
content + the image ladder that closed gemma's MX-KV lane:

- **The image** `vllm-arc:v0.30.0-b70-cert31` (manifest
  `cert31_fork_sha=e6d87de957b6d6c0eb8d942123b7ac6da619a308` = PR #217,
  the r278 in-tree landing; built by `tools/ar/r279_build_cert31.sh`):
  the arc7mx **build34 page-128 wheel** (r245a, md5
  `95451e404b463d9d6efa4bd4a4939b26`, `.so` pins
  `c20ca755…`/`046e915e…`/`190e261e…` asserted in-image) + the P-H2
  LMCache×MX packed-row interop fix with the P-D posture-aware boot
  gate + the r269 both-pool page-64 walk fix (cert30 content) + the
  **r278 windowed-Triton fix** (`mx_kv/triton_mx_decode.py` d02d703e:
  the Triton decode kernels carry the flash window law `WINDOW`;
  `mx_kv/engine.py` 59ceed49: both windowed engine sites reroute to
  `mx_decode` with `sliding_window=` — the native windowed kernel
  birthed nan from all-finite inputs, r277).
- **The certification**: the r280 eleven-leg battery (PR #222) — disc
  red=0 on 24/24 cells, LP_NAN=0, T1_SEED PASS, garbage 15/15, kernel
  health 0, all four Law-11 named lanes GREEN — plus the r281 census +
  r283 amended comparative verdict (PRs #223/#224)
  `R264_CERT_PRECONDITION … gate_fail=0 -> CERT_CUT_ALLOWED`. The
  narrative entry for the battery/classification/amendment is the
  next entry below; the rule the amendment added lives in
  `tools/ar/r280_cert31_gate.sh` (`gemma_compare()`).
- **Interim candidates, never tagged** (the interim-cert law): the
  cert29 (r254/r263 rebuild, fork_sha 16effb49 → 4dd3a1b9) and cert30
  (r271 build, fork_sha 906e8326) images were candidates that carried
  the ladder's content stages; their gates are the r264/r271 banks.
  This release documents them; they were never certified releases.
- **The close-out commits add zero engine bytes** — this tag's docs
  currency sweep (PR: the r284 deep modernization) + banks only. Both
  SHAs documented here: the image was built and gated from
  e6d87de9; the tag points at the close-out merge.
- **Docs currency**: every current-facing doc repoints to cert31 in
  the same change (README badge + certified-release bullets,
  STATUS/CONFIGURATION/MIGRATION/PERFORMANCE/PATCHES/envs anchors,
  `release_notes.md` cert31 entry, the reports' gemma-KV closure
  banners). The wheels.pins.md5 file gains the build28/build34 pins
  (the full lineage: build25 cert27 → build28 cert28 → build34
  cert29–cert31).
- Evidence:
  [`results/2026-11-29-p647-cert31-battery-r280/`](results/2026-11-29-p647-cert31-battery-r280/)
  (the battery),
  [`results/2026-11-29-p647-r281-ramble/`](results/2026-11-29-p647-r281-ramble/)
  (the census),
  [`results/2026-11-29-p647-r283-amended/`](results/2026-11-29-p647-r283-amended/)
  (the amended verdict).

## r280–r283 — the cert31 battery, the ramble classification, and the amended verdict: ATTRACTOR, NOT CORRUPTION → CERT_CUT_ALLOWED (2026-11-29)

The full eleven-leg battery on the candidate
`vllm-arc:v0.30.0-b70-cert31` (fork_sha e6d87de9, the r278
windowed-Triton in-tree landing) closed **10/11 GREEN with every
corruption-objective face green on all four Law-11 named lanes**
(m8g/m4g/mkg/lmc) — the disc faces entered the battery as a stage and
came out **red=0 on 24/24 cells, t0_clean=True** on every gemma MX
lane: both MX-KV defects are dead at battery scale on the cut image.
The single RED was the compare face: m4g/simple + mkg/simple flagged
REP-LOOP where the native g0 control was clean under the classifier's
short-cycle rule.

**r281** (PR #223) closed the disposition gap: the batteries bank no
raw generations, so the evidence leg replayed the exact longprobe simple
ride twice per lane, hash-pinned to the battery bytes (CAPTURE_SHA_OK
×4, deterministic ×4, g0 == m8g byte-identical), and banked the raw
rambles + the classifier's own window census. The classification call:
**ATTRACTOR, NOT CORRUPTION** — all four lanes, the g0 native control
included, run the same conversational-echo attractor on this ride
(the model answers the prompt correctly, then hallucinates
`<start_of_turn>user` re-asking it, 12–13 echo turn-pairs to
finish=length); the m4g/mkg delta is the cycle period/grid-stability,
not the disease; the reasoning channel is empty on all four lanes
(not think-spam); the rambles are hash-deterministic across both
rides and both images — a state corruption drifts, an attractor
reproduces exactly.

**r283** lands the consequence: the battery gate's `gemma_compare()`
gains the **attractor-class amendment** — a NEW REP-LOOP mode on a
degenerate finish=length ride is dispositioned informational, not a
failed check, when the lane's corruption-objective faces are green in
the same bank, the r281 census bank carries the pinned deterministic
content-channel captures for the lane AND the g0 baseline, and the
baseline itself flags REP-LOOP on its own classes. Any missing
condition leaves the flag a failed check (fail-loud by negative
control: missing census bank → the original RED; doctored think-spam
shape → per-lane fallback to FAIL). The amended verdict replayed on
the rig's authoritative banks (pure banked-evidence recomputation —
the compare python extracted from the amended gate so the rule lives
in one place; oracle: 12 unchanged compare lines byte-match the
banked `gemma_compare.txt`) prints

```
R264_CERT_PRECONDITION gemma_mx+lmcache=[ m8g:GREEN m4g:GREEN
  mkg:GREEN lmc:GREEN ] rest=[ gref:GREEN g0:GREEN compare:GREEN
  ctrl:GREEN m8q:GREEN m4q:GREEN mkq:GREEN ] gate_fail=0 -> CERT_CUT_ALLOWED
```

— the certificate precondition is satisfied on the candidate; the
cert31 close-out (tag + release + the docs currency sweep) follows.
The r280 battery bank, the r281 census bank, and the r283 amended
verdict bank carry the full evidence chain:
[`results/2026-11-29-p647-cert31-battery-r280/`](results/2026-11-29-p647-cert31-battery-r280/),
[`results/2026-11-29-p647-r281-ramble/`](results/2026-11-29-p647-r281-ramble/),
[`results/2026-11-29-p647-r283-amended/`](results/2026-11-29-p647-r283-amended/).

## r282-docs — gemma-skin reproduce-block correction + the repo-wide attribution-note removal (2026-11-29)

Deep-sweep pass enforcing the gemma skin directive across every tracked
surface ("mixing qwen chat template and parser to gemma model is
violence; if a matching gemma parser or chat template cannot be found
these env and params have to be fully removed from gemma testing") plus
the attribution-note removal (all "Owner" notes gone from tracked
files):

- **Gemma report reproduce-blocks corrected** — the six "Validated
  invocation" blocks in
  [`docs/reports/gemma-4-31b-mxfp4.md`](docs/reports/gemma-4-31b-mxfp4.md),
  [`-mxfp8`](docs/reports/gemma-4-31b-mxfp8.md), and
  [`-fp8`](docs/reports/gemma-4-31b-fp8.md): the qwen-skin-era
  expansion (`chat_template_qwen38_high.jinja` mount +
  `--chat-template` flag, MX blocks also carrying the broken
  literal-`\n` continuation) is replaced by the lawful g3 skin — the
  gemma4 template mount + `--chat-template
  /root/chat_template_gemma4.jinja` + EMPTY parsers — and the wrapper
  line pins it explicitly
  (`ARC_TEMPLATE=<repo>/assets/chat_template_gemma4.jinja
  ARC_RPARSER= ARC_TPARSER=`) with `ARC_RPC_TIMEOUT=1200` (the name
  the wrapper reads; the old ARC_RPC spelling never armed the
  watchdog). Every block carries the skin-law note: the r264-era run
  rode the qwen skin — superseded, its content verdicts are void,
  re-validated under the g3 skin on cert31 (r280).
- **Report generators emit the lawful skin** —
  `tools/ar/p138/p138_report.py` and `tools/ar/p139/p139_report.py`:
  the gemma emission branches and the GM/GM64/GM128 posture constants
  updated to the same g3-skin form, so any future regeneration is
  lawful by construction.
- **p72 esimd serve variant guarded**
  (`tools/esimd/serve_arc_b70_p72.sh`): family resolution added — a
  gemma boot now resolves the skin fully removed (no template mount,
  no `--chat-template`, no parser flags) instead of the hardcoded qwen
  template + qwen3/qwen3_coder parsers; qwen boots stay byte-identical.
- **Attribution notes removed repo-wide** — the standing residue law
  extended from current-facing docs to the whole tree, results/ banks
  included: 123 files swept, every "Owner directive" / "(owner ...)" /
  "the owner's ..." private-process attribution reworded to neutral
  project language (dates preserved); technical senses untouched
  (cell/block ownership, the ownership registry, port-owner checks,
  LICENSE/copyright, upstream files). The gemma skin law's enforcement
  core (`tools/serve_arc_b70.sh` FATAL messages) keeps every assertion
  phrase — `tools/ar/r272_skin_selftest.sh` passes 8/8 on the swept
  bytes. Bank integrity: the two edited-and-listed banks' SHA256SUMS
  entries regenerated and verified; the pass is documented in
  [`results/REDACTION-2026-11-29-owner-notes.md`](results/REDACTION-2026-11-29-owner-notes.md).
- **README scope clarifier** — the optional `reasoning_effort` template
  bullet is marked qwen-boot-only (a gemma boot never takes it).

## r272 — the gemma skin law enforced at the serve script: family resolution, boot-loud FATALs, and the fully-removed default (2026-11-28)

The skin directive (2026-11-28) — "mixing qwen chat template and
parser to gemma is violence; if a matching gemma skin cannot be found it is
fully removed, never substituted" — closed as an enforcement defect, not a
convention gap: the deep sweep proved every pre-r266 gemma gate (r125 through
r264, all `skin_knobs=0`) rode the FULL qwen skin not by any leg env but by
`tools/serve_arc_b70.sh`'s unset-default inheritance — `ARC_TEMPLATE`
defaulting to `__qwen_default__` mounted the qwen template and the
`qwen3`/`qwen3_coder` parser flags rode every boot (banked r264 m8g boot
line: `model=/models/gemma4-31b ... tmpl=__qwen_default__ rp=<qwen3>
tp=<qwen3_coder>`).

The fix lands at the one enforcement point every leg already calls, four
regions: (1) family resolution — `ARC_FAMILY` from `ARC_SERVED`/`ARC_MODEL`,
and on gemma an UNSET `ARC_TEMPLATE` resolves to empty = fully removed, the
`${ARC_TEMPLATE+set}` test placed BEFORE the `__qwen_default__` default so
unset means removed while an explicit `__qwen_default__` still FATALs; (2) the
template case block FATALs boot-loud on gemma for every qwen mixing face
(a `*qwen*` value, the `__qwen_default__` token, any `*qwen*` basename) while
empty passes as checkpoint-native; (3) the parser block FATALs on any
`*qwen*` parser value on gemma and leaves the flags empty unless an explicit
non-qwen parser is set (qwen boots keep the certified defaults
byte-identical); (4) a new `ARC_SERVE_SKIN` evidence line banks the RESOLVED
posture (`<native>`/`<none>` for the removed classes) — the raw
`ARC_SERVE_LAUNCHED` render still shows the `<qwen3>` unset literals.
`p266_skin_audit.py` grows the resolved-removed class (the SKIN line
overrides the raw LAUNCHED render; official `_g4` legs still require the
official template + gemma4 parsers; a bare empty tmpl with no SKIN line is
unproven = FAIL), and the gemma g3 skin lands as a repo asset
(`assets/chat_template_gemma4.jinja`, md5 `5cbeda9b`, byte-identical to the
rig copy every lawful leg has been mounting). Executable proof:
`tools/ar/r272_skin_selftest.sh` sed-extracts the shipped fragments
(serve-script drift fails it) — 8/8 postures pass, from qwen byte-parity to
all four explicit qwen faces dying boot-loud; the audit re-run proves the
banked r269 g3 leg PASSes, a synthetic removed leg PASSes over its own
`<qwen3>` LAUNCHED render, and the r264 bank audits 10/10 gemma legs FAIL
with zero false passes. The rig's live serve script takes these bytes only
when no gate pins it (midflight-script-edit law). Evidence: PR #190
(`aea6d6cc`); the r264/r269 banks cited in-tool.

## r269 — the MX-KV decode page fix VALIDATED and landed: 323/324 RED -> 0/329 GREEN on the production graph posture (2026-11-28)

The fix — all three decode entry points (`mx_decode`, `mx_decode_rows`,
`mx_decode_rows_dot`) take `block_size: int | None = None` and resolve it to
the cache's OWN page (`cache.shape[1]`) at body start; explicit-page callers
unchanged — flips the full p266 matrix on the same posture from 323/324 RED
(the r268b same-boot baseline) to 0/329 RED under `ARC_GRAPH=1`, the
production graph posture: chat 108/108, raw 216/216, gate 5/5, `http_err=0`
in EVERY cell, finite logprobs everywhere (lp1 -0.68..-4.31), kernel health
OK (`fault_lines=0`), 56 MXKV native calls with zero faults. The gate battery
that reproduced the 'Paris our our' corruption byte-exactly now runs 5/5
coherent ('Paris', fibonacci correct, the gases list, health OK). The
intervention CONFIRMS the r268c root cause by experiment: changing exactly
the walk's page resolution, with the engine bytes md5-identical to the
image's, flips the entire matrix.

Residual (not corruption): the g4 reploop 26/72 + g4think 22/72 cells are
the known base-checkpoint template degeneration (the r266 b3 class), while
the lawful g3 cells are reploop=0 across the board (65/72 answer-ok; the
misses are nextturn/echo at finish=length). The fix LANDS IN-TREE as the
validated bytes: `vllm_gaudi/xpu/patches/mx_kv/triton_mx_decode.py`
(md5 `e33aa7b7` = the rig overlay, 3 hunks, ruff-clean); the engine's five
call sites (354/823/995/1239/1528) all omit `block_size` -> per-pool
resolution. Evidence: `results/2026-11-28-p647-r269-fixgate/` (15 files,
13/13 transfer-oracle byte-match, address audit clean); PR #188
(`906e8326` — the cert30 image content commit).

## r268c — the root cause NAMED: gemma's two KV pools page differently and the default-64 walk reads past the glob table's valid prefix (2026-11-28)

Gemma's two KV pools page DIFFERENTLY — slide `(2240,64,8,528)` page 64,
glob `(2240,128,2,1056)` page 128 (bt strides 640 vs 320 = 40960 bytes per
page) — while the engine's five `mx_decode` call sites omit `block_size`,
so the Triton decode walks the 128-paged glob table at `BLOCK_SIZE=64`
pitch: tokens 0-63 read correct rows, tokens 64+ read `row[offs_n//64]`
PAST the valid row prefix (never-written -> the 400-nan logprobs;
stale-written -> 'our'); slot alignment in the 128-space is the
runtime-state dependence r268b measured; qwen is immune by uniform-pool
construction. The traced boot (disc 7/8 RED with the T0 total-14 control
CLEAN; 145,680 trace lines = 48,480 store + 46,920 decode events, joined
per-layer by module id) proves it three independent ways — the two pool
shapes/strides, the bt strides at 40960/page, and the five audited
default-64 call sites — and the join recomputed at the TRUE page 128 shows
stores/rows CONSISTENT: the defect is the WALK's page, not the table's
contents.

CORRECTIONS banked with the leg: the r266 note "both pools page 64 /
D-B exonerated" was WRONG (the serve args' `block_size 64` is the engine
config, not the glob tensor's page), and the r267 canary pagewidth face had
reproduced this exact defect but was demoted on that false premise — the
canary was right. Evidence: `results/2026-11-28-p647-r268c-trace/` (15
files; the 29.8 MB serve.log gzipped after the raw-byte oracle;
`trace_disc.txt` derivable via grep, not banked); PRs #186/#187
(`ed6e19bb`/`d584c909`).

## r268b — the same-boot discriminator: the corruption is runtime-state-dependent and every single-axis law is eliminated (2026-11-28)

The request-bisection ladder (14/33 RED, `FIRST_RED=A_len_reps12` — plain
sequential raws clean at ptok 6-102 with the RED at 122 being the only
third-page-growth request; a 2-way burst both red; an 8-way only the
first-admitted pair red; chats red; no env poisoning; deterministic) plus
the FULL p266 probe on the SAME boot — 323/324 RED (chat 107/108, raw
216/216 at every format x every cell INCLUDING t0 temp=0 and NON-crossing
g4 short prompts 20+96=116<128, and a gate battery reproducing the
'Paris our our' byte-class) — eliminate every single-axis law (sampling,
length-crossing, concurrency, endpoint). The RED class is every TEMPLATED
request plus two narrow plain-raw conditions, and one card chat ran 67
clean tokens among 53 identical RED siblings: the outcome is
RUNTIME-STATE-DEPENDENT — wrong-ADDRESS reads whose content varies with
pool state (never-written -> nan-400 / stale -> 'our' / valid -> clean,
per the r267 census). This is the leg that aimed r268c at the walk's
addressing rather than the table's contents. Evidence:
`results/2026-11-28-p647-r268b-bisect/` and the same-boot probe inside
`results/2026-11-28-p647-r266-gemma-analysis/` /
`-r266b-gemma-batch2/` (the r266/r267 analysis-matrix banks); PR #185
(`5361dbae`).

## r264 — the cert29 gate: the stride fix held, ten of eleven legs green, mkg RED on longreturn — cert cut blocked (2026-11-27)

The r262 stride fix is proven at the gate: every MX lane engaged the bridge
guard (`STRIDE_FIX_ENGAGED materialized_lines_post=20`), zero DEVICE_LOST
lines, kernel health OK on all thirteen legs — the r255 mid-suite deaths are
gone. Ten of eleven legs green: the qwen lanes (m8q/m4q/mkq at 1.47x/2.75x/
1.93x pool), the fp8 baselines (g0 fully clean, ctrl green), the gref refusal
face, m8g/m4g green, and lmc green (G1-G5, A/A re-hit 6.047->1.894 s, zero
transfer errors). The RED is mkg (gemma + mxk8v4 KV) on the LONGRETURN
absolute check: cross-cycle hash drift with REP-LOOP flags on all four
classes, T1_SEED PASS within a seed, no kernel event, and the comparative
verdict vs the fp8 control PASS — an absolute-content failure, not a new
mode. `R264_CERT_PRECONDITION ... mkg:RED ... -> CERT_CUT_BLOCKED`: per the
cert-cut precondition (2026-11-27) the certificate stays held until
the gemma MX lanes and lmc are all green on a candidate.

The gate also banked the posture defect that governs the next rung: every
gemma leg ran under the qwen chat skin (`tmpl=__qwen_default__ rp=<qwen3>
tp=<qwen3_coder>` — the serve script's model-agnostic defaults; the P6.28
gemma template never landed in main), and the gemma legs' `ARC_RPC=1200` is
a name no-op (the serve script reads `ARC_RPC_TIMEOUT`, so the watchdog
stayed at 300 s). Per the standing directive (2026-11-28) gemma must never be
tested under qwen env values — only gemma's own chat template and parsers
are a valid posture — so every gemma content verdict in this gate (the mkg
RED and the m8g/m4g greens alike) is invalid-by-posture, and the Law-11
battery must re-skin its gemma legs before its precondition line can
certify. The r266 analysis matrix measures each KV dtype under the P6.28
gemma skin with no parsers, plus the weight-MX/KV-fp8 lanes of the cert28
reports, to attribute the mkg RED under a lawful posture before any fix is
chosen. Evidence:
`results/2026-11-27-p647-cert29-gate-r264/` (bank of 238 files, transfer
oracle clean, address audit clean — `results/REDACTION-2026-11-27-p647-cert29-gate-r264.md`).

## r263 — the cert29 image rebuilt from the landed stride fix; the gate hardened so the certificate precondition is a verdict line (2026-11-27)

The image carries files, so the r262 fix had to be baked.
`tools/ar/r263_ship.sh` stages the six `vllm_gaudi` files straight from
the git blobs of content commit `4dd3a1b9710f1c638f7f0b5ac1885525cf57c3bc`
(never the working tree; each pinned by md5) and
`tools/ar/r263_build_cert29.sh` builds `vllm-arc:v0.30.0-b70-cert29` on
the rig from cert28 + the build34 wheel + those files, refusing to start
without the wheel, probe and e2e evidence lines and asserting 27 source
strings and every byte pin INSIDE the image. The rebuilt image is id
`77e08563f7c7` with `cert29_fork_sha=4dd3a1b9...` and
`cert29_rebuilt=r263`; the crash image stays available as
`vllm-arc:v0.30.0-b70-cert29-rc1`. The whole delta between the two is
the bridge guard plus its call-site comment. This is a candidate, not a
certificate: the section-10 battery on these bytes is the next entry's
subject.

One defect in the rung, recorded in its bank: the first build run
produced a correct image and then printed a false
`R263_MANIFEST_FORK_SHA_MISMATCH` — its final check compared the LAST
line of the append-only image manifest, which the rebuild itself had
just made the `cert29_rebuilt=` entry. The check now greps the key by
name; the build was re-run for a coherent log.

The re-certification battery (`tools/ar/r264_cert29_gate.sh`, the r255
gate plus the rebuild deltas) was audited against the banked r255
evidence BEFORE its launch, and the audit found three ways the verdict
would have been wrong on exactly the lanes in question:

- **a vacuous fail** — the "stride fix engaged" marker was read from a
  snapshot taken right after boot, but the fix's log line only fires at
  the first multi-row continuation: every gemma MX leg would have gone
  red with a working fix;
- **a vacuous pass** — the device-lost count came from the same
  boot-time snapshot, where it is always zero;
- **a blind spot** — a crashed ride prints
  `[multi] ERROR <HTTPError 500 ...>` and still counts as a class line,
  and on the gemma legs (whose quality classes are bank-only) nothing
  gated it.

The gate now re-counts the suite-time markers after the suite, gates
ride completion and zero probe errors on every leg, checks the kernel
log for engine resets and devcoredumps per leg and per battery, counts
failed checks, prints a `LEG_VERDICT[<leg>]: GREEN | RED` line per leg,
and ends with the certificate precondition as a line of its own:
`R264_CERT_PRECONDITION ... -> CERT_CUT_ALLOWED` only when the gemma MX
lanes (m8g / m4g / mkg), the LMCache lane (lmc) and the rest of the
battery are all green. `tools/ar/r264_gate_selftest.sh` proves the
verdict logic on banked evidence (the crashed r255 gemma leg must trip;
healthy legs must pass).

Next: the r264 battery result. No certificate is cut from this image
until that precondition line reads `CERT_CUT_ALLOWED`.

## r262 — the e2e A/B: the expand-view block-table stride defect IS the gemma DEVICE_LOST and the bridge guard IS the fix (a_probe=0 c_suite=0 b_ctrl=2); the fix lands in the bridge (2026-11-27)

The e2e A/B on `vllm-arc:v0.30.0-b70-cert29` through the wrapper's
`ARC_MXKV_OVERLAY` hook — the image's own bytes patched into three
overlays (sha256-proven inside the container), same posture
(gemma-4-31b, mxfp8 KV, `ARC_MXKV_NATIVE=1`, eager, spec off, LMCache
off), same probe, one fresh boot per phase.
**`R262_SUMMARY a_probe=0 c_suite=0 b_ctrl=2`** (0 = clean, 2 =
crash):

- fix ON — the bridge materializes a non-contiguous `bt_rows` before
  the native call: **30/30 generations clean across two boots.** The
  multi rehit — the crash step of r255 through r260 — completed on all
  13 of its attempts (four on the probe boot, nine on the five-face
  suite boot `essay code multi simple multi`), and the kernel log
  holds not one message from container start to the end of each boot.
- fix OFF — a marker-only overlay: the cold completes and the rehit
  dies at its first step (HTTP 500, ccs engine resets on both cards, 2
  devcoredumps) — the crash of every earlier rung.

The only delta between the clean suite boot and the crashing control
boot is the `.contiguous()` block, so mounting an overlay, the python
guard and the probe itself do not defuse the crash — the stride
normalization does. **The fix is landed** in
`vllm_gaudi/xpu/patches/mx_kv/native_decode.py` (a metadata check and
a device copy, only when the block table is non-contiguous; the decode
path never enters it and a one-row view is contiguous by definition)
with a contract comment at the synth call site in `engine.py`. The A/B
validated the overlay on the crash image; the landed tree bytes are
validated on the rebuilt image.

The probe dump (what the wheel dereferenced; 100 calls = 50 windowed
layers x 2 ranks — gemma-4-31b has 50 sliding-window layers in five
KV-cache groups, not "five windowed layers" as r261 first wrote): the
request's real row for row 0, the table's all-zero rows for rows
1..63 (block 0: windowed attention silently off on those rows), and
for rows 64..117 device memory PAST the [64, 640] table — which
torch's storage-bounds check refused to read, so those bytes remain
unobserved (the same 118-row ride survived on a fresh boot in r257:
whether it is fatal depends on the bytes it lands in). Two earlier
statements are corrected: the r261 expectation that rehit outputs
change with the fix is RETRACTED — fifteen comparable ride classes are
byte-identical across the fix, because the temp-0 continuation
collapses to the same attractor for three different prompts, so a
sha-stability gate cannot see windowed attention being off; only the
crash exposed the defect — and the `xpu_graph_lines=0` marker in the
r259/r260 banks is vacuous (the helper never ran its regex; their
eager posture is proven by their serve logs).

Operational: the W14 restore hang is ROOT-CAUSED — the W14 image
JIT-builds its host-view extension into a per-PID `/tmp` directory,
and a boot killed inside its ~27 s build window leaves a lock behind
that every later boot waits on forever. The r261 remedy ("restart +
relaunch") worked only because diagnostic `docker exec`s had bumped
the pid counter; the real remedy (delete the lock-only directories,
then serve) is scripted in `tools/ar/r262_w14_restore.sh` and verified
(health + one generation).

Next: rebuild the image from `main` → re-leg m8g / m4g / mkg (the fix
is proven in eager posture only) → re-gate (the r255-class gate) →
the cert29 cut.

## r261 — the real-walk replay is ALL CLEAN (60/60): the materialized tables are not the surface; the static audit finds the expand-view stride defect; the r260 V3 description corrected (2026-11-27)

The corrected real-walk replay on `vllm-arc:v0.30.0-b70-cert29`: the
crash step's six native calls at the engine's exact geometry, the
dump rows placed as the engine places them (36 zero-pads at columns
0..35, the 18 real ids at the walked columns 36..53), five tables
(m8g / r257 / the r260 V3 + V4 rows / the consecutive-fresh control)
× four pool fills × three seeds. **`R261_DONE hangs=0 devlosts=0
cells=60`** — every call OK, no devcoredumps. The offline oracle is
now exact in table placement, geometry and call order and still
cannot reproduce: the crash input is not the kernel walking these
tables over any pool content. The content hypothesis is closed in
the direct form, and the `ARC_MXKV_NATIVE=0` ablation proposed as the
next rung is impossible (sliding-window layers require the native
lane at init).

**The static audit found a stride contract violation** (code-proven
here, e2e-proven in r262). The windowed synth path — continuation
prefill with 9..128 query rows — hands the native wheel
`bt_row.expand(q_len, -1)`, a stride-0 VIEW of one persistent
block-table row. The Triton lanes multiply the row index by
`stride(0)` and are right; the wheel takes `data_ptr()` + `size(1)`
and addresses row r at `r * bt_width`, a contiguous pitch. The
kernel therefore reads the request's real row for row 0, the
zero-initialized table rows 1..63 for the next rows (block 0), and —
past the table's 64 rows — device memory OUTSIDE the table, as block
ids. That fits every banked data point: colds are single full
forwards (never the synth path); the essay/code rehits are 56/57-row
rides that stay inside the table; the multi rehit is a 118-row ride
and is the crash site in every rung; materialized tables never
contain those bytes and are always clean. The target qwen model
rides the Triton lane and is unaffected. Side finding: on
continuation rows the gemma windowed layers have been attending over
the null block (fifty layers in five groups, corrected in r262 — this
entry first said five). The prediction that banked rehit outputs
would change with the fix was wrong: they are byte-identical across
it (r262).

**Correction to r260**: the V3 description ("five prior multi
generations; a class-2 cold that was itself a clean prefix rehit
with the crash geometry") was a misread of the bank — V3 ran ONE
multi cold (a single full 3446-token forward) and crashed at the
FIRST multi rehit; the free-list-provenance inference drawn from it
is retracted. All four variants crashed at the first multi rehit;
the headline verdict stands. Correction addenda are in the r258b and
r260 banks.

Operational: the W14 restore after this leg booted to "JIT kernel
warmup finished" and hung on `shm_broadcast` (no health for 105
minutes); a `docker restart radiance-test` + relaunch restored
health (evidence banked in the r261 bank). r262 root-caused the hang
(a stale JIT build lock, see above): the restart remedy was a
coincidence of pid numbering, not a remedy.

Next (as launched from this rung): r262 — the e2e A/B on the same
image through the wrapper's `ARC_MXKV_OVERLAY` hook: a probe overlay
dumping the rows the wheel dereferences, the fix overlay (the bridge
materializes a non-contiguous block table) across `essay code multi
simple multi`, and a marker-only control that must still crash. Fix
proven → land it → re-leg m8g/m4g/mkg → re-gate → the cert29 cut.

## r260 — the face bisect: ALL FOUR variants crash at the multi rehit; V4 is the minimal repro; the r258b content exoneration is retracted (2026-11-27)

The suite-face bisect on `vllm-arc:v0.30.0-b70-cert29`: four
fresh-boot EAGER phases, each one prior face's full class
(cold/rehit/rehit2 temp-0/1536 + t1a/t1b temp-1-seed/768,
byte-identical prompts) then the multi class.
**`v1_essay=2 v2_code=2 v3_multi=2 v4_simple=2` — every variant
crashed at the multi rehit** (`computed=3328, scheduled=118`, ccs
resets both GPUs, 8 devcoredumps banked), and the multi COLD ran
clean in every variant. The minimal prior-state prefix is ANY prior
traffic — five 57-token chat generations (V4) suffice, ~12 min end
to end: the crash is not a function of the debris class, length, or
content. (The V3 description first published here — five prior
multi generations, then a clean prefix-rehit cold with the crash
geometry — was a misread of the bank and is corrected in r261: V3
ran ONE multi cold and crashed at the first rehit.)
**The r258b "content classes exonerated" claim is RETRACTED**: the
harness's `make_table(tail=True)` placed the 18 windowed ids at
columns 622..639 while the kernel's window walk reads columns
36..53 — every r258b cell read block 0 eighteen times; the real
crash ids never entered the walk (the code disagreed with its own
docstring). The content hypothesis is OPEN again and is now the
leading candidate, consistent with the never-zeroed fresh windowed
blocks (`new_block_ids_to_zero=null` in every crash dump). Next:
r261 (launched) — the corrected REAL-WALK replay: the dump rows
verbatim at the walked columns, four banked crash tables (m8g/r257/
V3/V4) + the consecutive-fresh control × four pool fills × 3 seeds
(60 cells); a HANG/DEVLOST hands the hunt an offline repro, 60
clean retires the offline oracle (the lane-ablation follow-up
proposed here is impossible — sliding-window layers require the
native lane at init). Outcome: r261 ran all 60 cells clean and r262
proved the crash is the expand-view stride defect, not content.

## r259 — the eager suite replay CRASHED: the graph mechanics are exonerated; the surface is engine-level state (2026-11-27)

The decisive discriminator on `vllm-arc:v0.30.0-b70-cert29`: the r257
suite replay with exactly one env delta — `ARC_GRAPH=0` (eager engine,
proven by the serve log's `graph posture cudagraph_mode=NONE` lines;
the banked `xpu_graph_lines=0` marker is vacuous — the helper never ran
its regex, see r262 — and the identical native calls ran
python-side). **The suite reproduced the DEVICE_LOST without
graphs** at the multi face's re-sample, ~23 min in (essay and code
completed clean before it): `DEVICE_LOST=3`, both GPUs' ccs engine
resets at 04:21:27, 2 devcoredumps banked. The mode question is
CLOSED — engine + suite state is the necessary pair; graphs are NOT a
component (r257 minimal: graph + pristine = clean; r258b: no-engine +
crash content = clean; r257 replay: graph + suite = crash; r259:
eager + suite = crash). The crash dump is richer than r257's: the
SchedulerStats line proves the crash request is a prefix REHIT
(`PrefixCacheStats(queries=3446, hits=3328)`) — only the 118-token
tail rides the fresh blocks; the five windowed tables share their
first ~15 ids with the r257 crash tables (the LIFO free list
deterministically reissues the cold sample's own window blocks — why
clean rehits are correct) and differ only in the last 2-3 fresh ids
(fragmented free-list debris); the full-attn row matches r257's first
26 ids (prefix-retained, allocator-stable across boots). The windowed
pools still never zero fresh blocks (`new_block_ids_to_zero=null` —
the anomaly vs the full-attn pool's zeroing; a leading fix candidate).
Next: r260 (launched) — the suite-face bisect (essay→multi /
code→multi / multi→multi / simple→multi fresh-boot variants) finds
the minimal prior-state prefix; the crashing variant becomes the
cheap repro for the fix legs.

## r258 — the static audit closed + the content classes exonerated in the direct eager form: the crash needs the graph-replay or engine-state context (2026-11-27)

The r258a static audit read the entire 118-tail native path
(launcher → kernel → mainloop → reduce) and cleared every address /
plan / reduce derivation for allocator-issued ids: the per-row walk
`[k_block0, k_blocks)` covers only the real-id region of the block
table, the staging/barrier structure is uniform per WG, and the
reduce mirrors the kernel's clamp — the r243 past-the-end class is
excluded on this path. r258b then replayed the crash step's six
per-pool native calls DIRECTLY (no engine) on the cert29 wheel,
crossing the byte-exact banked crash tables (m8g + r257 literals +
consecutive-fresh ctl) with the never-zeroed fresh-block bytes (zero /
recycled / random / nanband) × 3 seeds — in the engine's exact form
(Hk 8/2 per TP2, bt widths 640/320, `max_seqlen_k=40960`, both classes
NATIVE: 256/64-via-_16 masked + 512/128-via-_16 windowless per the
banked `window=-1` telemetry). **CLEAN: 36/36 cells, 216/216 calls
OK, zero hangs/devlosts/resets** — fragmented id order and garbage
pool bytes are exonerated in the direct eager form (run-1 of the leg
was vacuous: a fmt-slot harness bug, banked as evidence). The
triangulation now: graph-replay + suite state → crash (r257); graph +
pristine state → clean (r257 minimal); eager + crash content → clean
(r258b). The banked capture telemetry confirms `rows=118` is a captured
bucket — the crash step rode an XPU-graph replay. Next: r259 = the
suite replay with `ARC_GRAPH=0` (crash → engine-level state; clean →
the graph replay is implicated → r260 offline graph-capture synthetic).

## r257 — the faithful replay: REPRODUCED with the dumps captured, the state delta isolated (suite-fragmented block walk, not the bytes) (2026-11-27)

The decisive leg on `vllm-arc:v0.30.0-b70-cert29`: the ACTUAL
`p647_longprobe.py` full suite (the identical binary probe that
crashed r255 — the enable_thinking OFF branch in every request)
reproduced the multi-face DEVICE_LOST with the exact r255 geometry
(3446/3328/118), while the byte-exact minimal pair (UNCUT multi +
the kwarg, fresh + A/A resend, pristine state) ran CLEAN —
`R257_SUMMARY replay=2 faithful=0 fullstate=3`. **The prompt bytes
are exonerated; the suite-state allocator layout is the trigger.**
First-ever devcoredumps banked (both GPUs, 19 s after the ccs
resets): `Reason: LR job cleanup` — the GuC lost-job class, i.e. a
HUNG compute batch, matching the 13-18 s reset-before-surface timing.
The crashed request's SchedulerOutput dump exposes the 6-group hybrid
block table: 5 windowed page-64 rows (36 zero-pads + 18 fragmented
real ids, `new_block_ids_to_zero=null` — never zeroed) + 1
full-attention page-128 row (27 scattered); the prefix cache covers
ONLY the full-attn group (`num_common_prefix_blocks=[0,0,0,0,0,27]`).
The crash ordinal DRIFTED vs r255 (t0 rehit there, a temp1 re-request
here) — the trigger is the block-address walk each re-request lands
on, not a fixed sample sequence; address-dependence strengthened. The
faithful phase also confirmed the branch delta live: engine count
3446 OFF-branch vs 3493 ON-branch (+47 constant). Next: r258 decodes
the dumps, banks the clean twin's table, and walks the windowed
page-64 twin's address path (`mx_get_num_splits`/plan-len surface)
toward the fix, re-leg, and the cert29 cut.

## r256 — the DEVICE_LOST minimal repro: no crash under the ON-branch template, the repro gap exposed (the r255 request rode the enable_thinking OFF branch) (2026-11-27)

The r255 open-defect repro leg on `vllm-arc:v0.30.0-b70-cert29`
(gemma m8 crash posture, one boot per phase, a 2 s-cadence devcoredump
watcher so the retention window cannot eat the dumps again). Two probe
defects fixed en route (banked in `run1_probe_defects/`): the serve
script remaps ARC_MODEL to the fixed in-container mount `/models/target`
(the host dir name never appears), and the model dir ships NO chat
template — a local AutoTokenizer can never see the engine's prompt
stream. The fix: the count oracle is the server's own `POST /tokenize`
(messages payload = the chat-completion preprocessing verbatim),
runtime-calibrated `CALIB tokenize=93 engine_prompt_tokens=93 MATCH`.
Run2 results — **all clean, zero DEVICE_LOST**: phase A (the exact
r255 length, 3,446 tok, fresh + A/A resend), the tail bisect 24/48/
63/64/65/96/118 (prefix held at 3,328 tok, every rung a real
prefix-hit prefill pair, engine counts recorded), and the English
content control at 3,446 tok. But the run EXPOSED the repro gap: the
engine serves gemma with the QWEN template
(`chat_template_qwen38_high.jinja` — GEMMA_NAT sets no ARC_TEMPLATE),
the r255 probe sent every face with `chat_template_kwargs
{"enable_thinking": False}` (the OFF branch), and this leg's requests
carried no kwarg (the ON branch, a constant 47-token template delta —
uncut multi = 3,493 ON vs 3,446 OFF). Phase A matched the r255 LENGTH
by truncating under the wrong branch: same length, different bytes —
the tail-prefill window never saw r255's content. The negative narrows
the trigger to (a) the OFF-branch prompt bytes and/or (b) the
suite-state allocator layout (the r255 multi rehit ran after the
essay+code faces seeded the block table). The banked dmesg ring also
hard-copies the r255 crash resets (ccs both GPUs 23:34:17/23:53:22/
00:14:13 + bcs follow-ups) plus pre-gate resets on Nov 26 (04:51,
13:19) as context. Next rung r257: the faithful replay — uncut text +
the kwarg, then the actual `p647_longprobe.py` full suite on the same
boot. Bank: `results/2026-11-27-p647-r256-devicelost-repro/`.

## r255/r255a — the cert29 section-10 gate: qwen side clean, P-C2 refusal green, gemma MX e2e DEVICE_LOST open (2026-11-27)

The 10-leg battery on `vllm-arc:v0.30.0-b70-cert29` (fork_sha
`16effb49`). **Qwen side CERTIFIED CLEAN**: the fp8 baseline (LMC-on
posture), the full MX-KV trio (mxfp8/mxfp4/mxk8v4 + native + LMC
auto-off; pools 386,484/721,994/504,832 tok = 1.47x/2.75x/1.93x),
and the P-H interop lane all green on the first pass — G1-G5 including
the A/A re-hit (6.047→1.894 s, <50% wall) and the c32768 death
sequence (no wedge, no watchdog). **P-C2 refusal green** on the r255a
single-leg rerun: gemma + mxfp8 KV with no native dies boot-loud with
`requires the native decode lane` (`refusal_lines=2`); the first-pass
gref FAIL was a harness defect (the death-detect loop read "EngineCore
not spawned yet" as death at i=0, killed the 4-second-old boot before
the refusal could fire — fixed in r255a: sleep-first, cp-per-poll,
break-on-refusal-line, SEEN latch). **Open defect blocking the cert29
tag**: all three gemma MX legs (m8g/m4g/mkg, every MX dtype) died
mid-suite with a byte-identical deterministic signature —
`UR_RESULT_ERROR_DEVICE_LOST` during the longprobe `multi` face's A/A
prefix-hit resend (`prompt_token_ids_len=3446`, 3,328 page-cached +
a 118-token tail-prefill chunk, the only >64-tok tail; dmesg shows a
compute-engine reset on both GPUs 13-18 s before the python surface).
The same probe ran clean on qwen (no window), g0 (gemma native-KV
control) ran the full suite clean, and the r245 e2e validated the
posture on 45 fresh faces — a prefix-hit >64-tok tail prefill on the
window twin / page-128 lane is the implicated path. The gemma legs'
post-crash artifacts (rehits refused, `CHURN done: []`, erraudit 65/4)
are the death record, not serving evidence (the
existence-only-green-gate law). Evidence:
`results/2026-11-26-p647-cert29-gate/` (VERDICT: SPLIT). Next: r256
minimal repro (devcoredump captured immediately, tail bisection
24/48/63/64/65/96/118/128) → root cause → fix → re-leg → then the
cert29 docs/tag/release sequence.

## r254 — cert29 image built: cert28 + the build34 page-128 wheel + the 16effb49 six-file delta (2026-11-26)

The cert29 cut (r232 recipe). `vllm-arc:v0.30.0-b70-cert29` =
`FROM cert28` + the r245a build34 wheel (md5 `95451e40...` byte-pinned
+ `.r245a.md5` sidecar; page-128 admission at the gemma full-attention
geometry, r231d split-clamp lineage; .so pins `libattn c20ca755...`,
`_vllm_fa2_C 046e915e...`, `libmqa_logits 190e261e...` unrelinked —
all asserted in-image) + the six-file `vllm_gaudi` delta of the
16effb49 content commit: P-C2 window plumbing (engine/native_decode),
P-D factory hook + `VLLM_ARC_LMC_MX_GATE` knob (platform/envs), P-H2
packed-row interop fix + P-H4 marker (lmcint adapter), P-H4
posture-aware gate flip. All refuses passed (base cert28 fork_sha,
wheel bytes + sidecar, six evidence greps: r245a oracle 40 faces /
r245 grid `R245_DONE failed=[]` / r246 11/11 / r249 INTEROP_PASS /
r253 15/15, six staged-file md5s); the Dockerfile RUN block asserts 22
checks live inside the image (`CERT29_WHEEL_PLUS_DELTA_LIVE asserts OK`)
— the adapter read via `read_text`, never imported bare (the r253
probe law). Manifest: `cert29_fork_sha=16effb497cd36cb25df7c19cb6f1938d2d45cdc5`,
`cert29_built=2026-11-26T21:53:34Z`,
`R254_CERT29_BUILT 2026-11-26T21:56:16Z`. Bank:
`results/2026-11-26-p647-cert29-build/` (VERDICT PASS, full launch log
md5-verified both sides, stage provenance, shipped builder). The
section-10 gate `tools/ar/r255_cert29_gate.sh` is launched on the
image: ctrl/m8q/m4q/mkq + the knob-free `lmc` interop leg
(`gate=interop-live` required) + the `gref` P-C2 boot-loud refusal
face + the gemma native+window legs (the r245-validated posture) +
g0 + gemma_compare; results bank at close-out.

## P-H4 r253 — the LMC x MX gate is posture-aware: interop live admits the lane, absent keeps the refusal (2026-11-26)

P-H4, the fix-phase capstone riding the cert29 content commit. The
P-D boot gate was blanket: LMCache over any MX KV dtype refused at
connector construction, regardless of adapter capability. With the
P-H2 packed-row interop fixed and validated (r249: re-hit A/A
byte-equal at 6.18 -> 1.89 s wall, the exact r240b kill sequence
clean, zero transfer errors), the blanket refusal blocked the lawful
lane it was protecting. The gate is now posture-aware via a capability
marker on the fork-owned adapter (`ARC_LMC_MX_INTEROP =
"packed-row/r249"`, `lmcint/vllm_v1_adapter.py`): **present ->
allow with a `gate=interop-live` posture line; absent -> still
`ARC_LMC_MX_REFUSED`** (pre-r249 installs stay protected), knob
`VLLM_ARC_LMC_MX_GATE=0` bypasses for A/B evidence only. Probe
15/15 (rev 2): interop-live pass-through x3 dtypes, absent-adapter
refusal x3 + the legacy `kv_cache_dtype` surface, real-registry
resolve, non-LMC scope, the lawful checkpoint_fp8 lane, bypass,
stock behavior, idempotence. The run-1 lesson is a banked probe law:
the lmcint kit path must never be imported bare — the p41b exec-wrap
installs the lmcint src-override finder at registry RESOLUTION, and
the vendored `lmcache_integration/__init__` dies on lmcache 0.5.5
(`CudaIPCWrapper` is main-only) without it; the gate is safe by
construction (its wrap resolves the connector class before the
posture branch). The Phase-6 auto-off review rides the same commit:
serve-script `ARC_LMC=0` default on MX lanes now rests on the r176
perf posture alone (the r168 correctness reason is REPEALED at
P-H2/r249), explicit `ARC_LMC=1` is legal, WARN -> NOTE.
`results/2026-11-26-p647-ph4-r253-gate-flip/`.

## P-I r252 — W4A8 measured dominated at every face; the improve phase completes (2026-11-26)

P-I cycle 3 of 3 — the corrected lever map's last pre-cert29 open
candidate, measured e2e for the first time. Same-boot A/B on cert28
at the r240 q43 record lane (online mxfp4 of the base qwen3.8-27b,
spec3, graphs, KV fp8_e4m3): the `mxfp4-W4A8` probe lane (`_xpu_C.
fp4_gemm_w4a8`, per-token e4m3 activations — op-presence gated on
the "probe ACTIVE" serve line in both APIServer and Worker) vs the
certified W4A16 incumbent. **Dominated at every face**: −34–44 %
per-user decode TPS, +76–80 % solo ITL, +37–88 % TTFT at
{8K n1, 8K n8, 32K n1}; erraudit clean on both boots; acceptance
canary parity (solo 8K byte-identical 131/186 — no compensating
gain, and informationally none possible). Mechanism: the p630-class
per-call activation-quant tax applies at ANY granularity (per-token
row-amax softens the reduction, not the tax) and the (e4m3×f4)
conversion dot loses to the W4A16 weight-decomposition route —
the r247 "per-token avoids the tax class" framing was the third
lever slip. Reopen only on a native xe2 W4A8 kernel class change.
With this, all three P-I cycles are dispositioned (r250 k4v8
closed-dominated, r251 group-64 closed-deferred, r252 W4A8
closed-dominated) — **no open improvement candidate remains
pre-cert29; the next rung is the cert29 cut**.
`results/2026-11-26-p647-pi-r252-w4a8-ab/`.

## P-I r251 — group-64 E8M0 band measured: zero cost on the gating operand; lane closed-deferred (2026-11-26)

P-I cycle 2 of 3. The offline band oracle (cert28 container, the
certified wheel's own `mx_quant` at torch 2.13.0+xpu, CPU-only,
W14 untouched) measured group-64 vs the OCP group-32 round-trip
error on three populations per operand format: **e4m3 — the
acceptance-gating K operand of the champion mxk8v4 lane — costs
literally zero** (rmse ratio 1.000 at every population including
the adversarial 4x-adjacent-block case; float RN error is
scale-free and e4m3's small-element floor never binds). e2m1 (V)
takes +3–18 % rmse worst-case via its 0.5-of-scale grid floor —
landing on the operand r238 measured acceptance-free; no new
max-error class anywhere. Mechanism banked, 12 cells at D=128/256.
The disposition closes DEFERRED, not on quality: the weights side
is vendor-locked (PWAL `[k/32, n]` e8m0, the OCP MX 32-block, the
fp4_gemm weight-decomposition route — the r247 "everywhere"
framing was the second lever slip), capacity is +2.0 % on the
champion lane with **no pool-binding target face** (the KV_CAP
class was gemma D=512; target-only law), and the wiring surface is
exactly the P-H2-validated interop code cert29 must freeze. Reopen
trigger banked: any qwen pool-binding face — the band is the
enabling evidence, acceptance probe the mandated next rung then.
Bank: `results/2026-11-26-p647-pi-r251-group64-band/` (oracle +
JSON + VERDICT).

## P-I r250 — k4v8 dispositioned closed-dominated; the lever map corrected (2026-11-26)

The P-I improve phase opens with cycle 1 of 3. The k4v8 KV lane
(e2m1 K + e4m3 V — the mirror of certified mxk8v4, the P-E lever
map's ranked candidate #1) is **closed-dominated by banked evidence,
zero rig time**: slot bytes are symmetric in the K/V width mix, so
k4v8 is byte-identical to mxk8v4 at every head size (200/400/800 B
at D=128/256/512) — the r247 lever map's "K-half capacity" framing
was the arithmetic slip. The lane would pay the twice-convicted
e2m1 K (r238: −10 % acc/step at deep positions, the acceptance
factorial's only above-noise claim; cert24 gate run1: the gate's
one REAL quality-limit failure, essay REP-LOOP under churn) to
upgrade the operand two batteries measured quality-free (e2m1 V:
r238 sub-noise; r245 full-grid certification 37/37 + 8 KV_CAP). No
face — capacity, acceptance, corruption, throughput — where it can
beat the certified lane; a rig cycle would only confirm arithmetic.
Lever map §4/§5 corrected: **group-64 E8M0** is the open candidate
#1 (offline oracle first, acceptance probe mandatory — coarser
scales on the same K operand), **mxfp4-W4A8** #2. Bank:
`results/2026-11-26-p647-pi-r250-k4v8-disposition/` (VERDICT +
slot arithmetic).

## r248-r249 — P-H1/P-H2: the LMC x MX interop — triaged, fixed, validated (2026-11-26)

The fix phase (standing directive: all LMCache-MX issues solved). **P-H1
(r248)** located the root issue with instrumented telemetry on the real
serve path: the MX attn pool registers as a packed uint8 LBNHC tensor
(12325, 2, 64, 272), the pool-view side hands lmcache the byte-true
packed view (493, 1600, 1, 2, 272 — 544 B/token), but the metadata side
classified the same lane as standard geometry (17, 2, 1600, 2, 256 —
512 B/token): a cumulative 32 B/token misaddress on every transfer.
Load-dependent (fires on re-hit) — re-explaining the r168 essay garble
and the r240b sustained-sweep wedge/device-lost as one mechanism. Bank:
`results/2026-11-26-p647-ph1-r248-lmc-mx-triage/`.

**P-H2 (r249/r249b)** fixed both classification sites in the fork-owned
lmcint adapter: the MX dtypes take the packed-row branch (`kv_shape=
(17, 2, 1600, 1, 272)`, mirroring the p614 TurboQuant template, slot
width from `mx_layout.slot_bytes`) and `hidden_dim_size` takes the
packed row half (the run-1 residual: the KV_2LTD tmp buffer at the old
512 made every lagged store throw 272-vs-512 RuntimeErrors the
catch-all swallowed as "cached chunk absent"). Validated **INTEROP_PASS
on five gates**: the packed-metadata line; the clean face; the re-hit
A/A (byte-equal 148-byte texts at 6.18->1.89 s wall, plus the
metric-window proof — pass 2's window shows 0.0 prompt-tokens/s, the
prefill genuinely skipped over retrieved chunks); the exact r240b kill
sequence (c32768 n1 -> same-tag re-hit -> n2 -> n4, n_ok 1/1/2/4, zero
wedge/device-lost); and zero transfer errors (run 1: 72 stored + 96
dropped; run 2: 168 stored = 72+96 exactly). Store-size classes
attribute the engines: attn 0.0138 GB/chunk at the corrected geometry,
mamba 0.0379 unchanged. Bank:
`results/2026-11-26-p647-ph2-r249-lmc-mx-interop/` (run1/ = the
96-error iteration evidence). `tools/serve_arc_b70.sh` at byte-parity
with the rig artifact (the env-optional lmcint mounts + the
`VLLM_ARC_LMC_MX_GATE` pass-through). The Phase-6 auto-off and the P-D
gate stay ON until cert29 ships the fixed adapter (P-H4 flip).

## r247 — P-E MX deep-research: the pinned-stack MX lever map (2026-11-26)

The P-E deliverable, `docs/MX-RESEARCH-arc.md`: every model-weights-side
and KV-side MX lever mapped against (a) its **existence proof in the
pinned stack** (the r247 census — CPU-safe, W14 untouched), (b) its
**Xe2 hardware mapping** (BMG-G31: no native FP8/MX dot, counter-operand
conversion only), (c) lawful scope, (d) disposition, (e) verified
evidence pointer. Bank: `results/2026-11-26-p647-r247-mx-surface/`.

Census facts: torch `2.13.0+xpu` ships every MX dtype (incl.
`float8_e8m0fnu`, packed `float4_e2m1fn_x2`) and a public
`scaled_mm` recipe API with 4 XPU dispatch entries — but **zero
aten-level MX format ops** and **no torchao**; the de-facto MX compute
lanes are the fork's own C-ext ops and the mx_kv wheel kernels.

Ranked open candidates (post-cert29, none block the cut): **k4v8 KV**
(K-side capacity at the measured r238 acceptance cost — e2m1 K ~-10 %,
e2m1 V free), **group-64 E8M0**, **mxfp4-W4A8** (the op ships; the old
refusal was our dispatch default, not hardware). Closed with reasons:
torchao (absent), W8A16 (measured dud), W4A4 (per-call quant tax),
torch `scaled_mm` as vehicle (beaten by the dedicated ops at our
shapes), int4-KV (reference), torch/oneCCL upgrades (negative verdict).

## r246 — P-D LMC x MX boot gate: the r240b posture confound made structural (2026-11-26)

The engine itself now refuses the posture every r240b death shared:
an LMCache-named connector over an MX KV dtype. `patches/lmc_mx_boot_
gate.py` exec-hooks `KVConnectorFactory.create_connector` (beside the
stock factory's own HMA refusal — same method, same shape) and raises
`ARC_LMC_MX_REFUSED` at connector construction; `VLLM_ARC_LMC_MX_
GATE=0` is the A/B-evidence-only bypass knob (envs.py). Scope is
evidence-bounded: non-LMC connectors over MX pass through, and LMCache
over non-MX dtypes stays the lawful certified lane.

Validated on both layers (bank:
`results/2026-11-26-p647-pd-lmc-mx-boot-gate/`):

- **Offline probe (r246 run 4): 11/11** over the real factory wiring —
  hook fired, refusal over mxfp4/mxfp8/mxk8v4, the real registry
  resolves `LMCacheConnectorV1` (detection basis), non-LMC scope
  pass-through, lawful non-MX pass-through, knob bypass posture,
  stock None-config ValueError intact, idempotence.
- **e2e (r246b run 3): both cells green** — the exact r240b confound
  posture (ARC_LMC=1 over mxfp4) dies at construction with 5x
  `ARC_LMC_MX_REFUSED` in the serve log; the lawful posture
  (ARC_LMC=0) boots HEALTH_OK with the gate hook installed (4 install
  lines), zero LMCache lines, and serves a real face (CONC_OK n_ok=1).

Two defects found and fixed on the way, both banked in the runners'
headers — **the validation legs earned their keep twice**:

1. **Runner poll defect (r246b run 1)**: the refusal marker poll broke
   at iteration 1 on the not-yet-created container and pkilled a
   healthy 14-second boot — the connector constructs minutes into
   init, after model load. Fixed: wait for the container, then a slow
   poll (marker / health / EngineCore liveness); health=200 over the
   confound posture is the genuine-leak discriminator.
2. **The 0.30 cache_dtype rename (r246b run 2)**: the gate read the
   pre-rename attr `cache_config.kv_cache_dtype` — vllm 0.30 renamed
   the field to `cache_dtype` (config/cache.py:111, no legacy alias;
   the CLI kwarg and the AttentionSelectorConfig tuple kept the old
   name) — so the live engine surfaced `kv_dtype=None` and the gate
   passed the confound posture through to health. The offline probe
   masked it: its stub invented the pre-rename attr (the ref-harness
   law — only the e2e leg over the real config object catches
   attr-name drift). Fixed: the gate reads both surfaces (legacy
   first, then the 0.30 field); the probe models the real surface and
   pins the chain (B_legacy, 11 faces).

The gate rides cert29 from the build6 lineage. Posture law unchanged:
LMC off on every MX-KV lane — now enforced by the engine, not just the
harness.

## r242–r245 — P-C hd512 MX-native decode + sliding-window phase: gemma hybrid MX-KV served e2e at D=512/page-128 (2026-11-26)

The gemma-4-31b first-decode refusal named in the cert29 gate is
closed end-to-end. Four increments, PRs #147/#148/#149 + the r245 e2e
close-out:

- **r242 (P-C1)**: the hd512 kernel-instantiation gap. Build1's 16/16
  D=512 faces failed — the **V-slice law**: at D=512 q8 the output
  head size exceeds the single-slice V stage (`kDecodeMaxShapeOutV`
  256), every blk_v=1 workgroup re-staged slice 0's payload/scales
  (cos 0.49). Fix: `v_slice_bytes` staged once per slice at all three
  dense-frame sites; splits' plan tile units unified to the 16-row
  kernel tile (the r242d floor). 24/24 faces green on build5.
- **r243 (P-C2 kernel half)**: the MX-native paged-decode
  sliding-window surface (masked twin). Build4's splits face died
  `UR_RESULT_ERROR_DEVICE_LOST` — the **windowed work-list clamp**:
  split plans were built from FULL seq lens while the kernel walks
  the window-bounded list; r243a clamps the plan to the window's own
  bound. All faces green at both pages (16/64), W=64..2048.
- **r244 (P-C2 engine half)**: the stock TQ-lane prefill window. The
  vendor varlen op already threads `window_size` — the fork's engine
  never passed it. Proven on the vendor surface (windowed W=1024
  prefill **3.1x faster** at ctx 8192: 1.266 vs 3.898 ms); the
  engine override now passes it (50 sliding layers shed 75% of their
  prefill walk), boot-loud refusals guard the unsupported classes.
- **r245a (P-C1 addendum)**: the **page-128 admission**. The gemma
  hybrid KV manager banks the D=512 full_attention group a PAGE-128
  pool (sliding D=256 rides page 64) — the r245 grid on build5 died
  at the FIRST REAL REQUEST with `block_size 128 not yet compiled`
  while /health stayed green. The mainloop's page indirection is
  runtime-generic (tiles_per_page / page_local_idx computed from
  params.page_size at all three sites), so page 128 is admission
  only: TORCH_CHECK widening + a dispatch branch on the certified
  `_512/_16` frame. Offline oracle 40/40 (exact d 9.7e-4 / bitwise
  0/8192 / splits over 512 page transitions / boundary edge lens /
  same-wheel regression guards). The gate evolution banked the
  **F32 near-cancellation discriminator**: the 1-ulp law excludes
  elements where an honest fp32 pipeline itself exceeds 1 ulp (order
  noise at cancellation sums; zero free parameters; cannot mask
  corruption) — runs 1-2 failed on exactly that element class, run 3
  passed with n_f32_excluded=1, the census count.
- **r245 e2e (phase close-out)**: 3 cells (mxfp4/mxfp8/mxk8v4) × 15
  faces on the hardened runner. **45 scheduled = 37 CONC_OK (all
  n_ok>0) + 8 honest KV_CAP rows, 0 dead/timeout**; zero tracebacks
  and zero LMCache lines in every serve log; the death-signature call
  (`bt_width=320 window=-1`) executed clean in all three cells. The
  r245 failrun (37 n_ok=0 faces behind green gate lines) banked the
  **existence-only-green-gate law** that hardened the runner (n_ok>0
  per face; non-200 warmup banks WARMUP_DEAD). mxfp4-KV leads gemma
  tps at every depth (21.2 tps/user at 1K n1; 105K-token pool).
- **Wheel authority chain**: build4 → build5 `ead038b1` (r243a) →
  **build6** `95451e40` (r245a = build5 + page-128) — the cert29
  image builds on build6.

Evidence: `results/2026-11-26-p647-r242-hd512/`, `-r243-window/`,
`-r244-tq-window/`, `-r245-page128/` (oracle + failrun) and
`-r245-page128/e2e/` (the grid).

## r241 — r240b packed-KV finding re-classified posture-confounded and re-measured LMC-free: Finding 2 fully retracted (2026-11-25)

- **Root cause (banked evidence)**: the r240b qwen MX-KV cells ran
  `ARC_LMC=1` — inherited from the `$QF8` base env
  (`tools/ar/r240b_conc_cert28.sh`) — against the certified LMC-free
  MX posture and each boot's own WARN. LMCache actively stored in both
  death windows (kvm4 274 / kvmk 306 store lines; the surviving
  e4m3-V kvm8 logged 1206); every clean MX reference (r233 qwen MX
  cells, r234, r237 — zero LMCache lines) ran LMC-free. The deaths fit
  the r168-banked e2m1-V × LMCache interaction class, escalated to
  engine death under MT=600 sustained load.
- **Re-classification**: r240b Finding 2 ("qwen packed-KV
  sustained-decode stability boundary") is retracted as an
  *intrinsic-engine* claim — the evidence was posture-confounded. The
  banked artifacts stand; the ≥16K/low-concurrency packed-KV
  restriction is provisional pending the re-run. The certified law is
  unchanged (and was always the posture the deaths violated): LMC off
  on every MX-KV lane.
- **r241 re-measured clean — Finding 2 retracted in full**: the three
  MX grids (kvm4/kvm8/kvmk — exact r240b face lists, MT=600, cert28)
  re-ran under `ARC_LMC=0` with a semantic gate (per-face n_ok/n_fail,
  CONC_ENGINE_DEAD discrimination — the existence-only-gate law
  applied) and a posture refuse (zero LMCache lines or the leg
  aborts). Result: 68 real faces, zero dead or partial, zero
  tracebacks, zero LMCache lines in every serve log. Every r240b
  death face survived LMC-free — mxfp4-KV 32K × n4/n8 and 64K × n8,
  mxk8v4 32K × n4/n8 — with full n_ok at every face. The
  ≥16K/low-concurrency packed-KV restriction is RETRACTED: the
  lanes are capacity-limited only (mxfp4-KV serves 128K at n1–n4,
  pool 721,994 tokens; e4m3-V 386,484; mxk8v4 504,832). Evidence:
  `results/2026-11-25-p647-r241-mxkv-lmcfree/` (VERDICT +
  SHA256SUMS).
- **Corrections landed**: PERFORMANCE/STATUS/CONFIGURATION passages
  reworded to the re-classification; r240b VERDICT correction
  addendum; generator notes + regenerated reports.

## r240 — deep-sweep close-out: the concurrency sweep + gemma 128K annex re-audited; two new engine boundaries banked (2026-11-25)

- **Campaign legs r240b/r240c pulled, VERDICTed, and re-audited**
  (recompute law — the gate lines alone were insufficient): r240b 22
  cells, 436 faces, **373 real**; r240c 8 cells, 78 faces, **30
  real**. The legs' `group()` gate printed `CONC_OK` on face-JSON
  existence and never checked `n_ok` — **85 banked faces across 6
  cells are connection-refused artifacts behind green gate lines**.
  VERDICTs written into both banks with the full census; the
  generator's every numeric cell gates on `n_ok>0` and all-vacuous
  lanes render as banked refusal classes, never as gaps.
- **Finding 1 — gemma native MX-KV cannot decode on this image
  (hd512 gap)**: all six `gkv_m*` cells boot and bank their pools,
  then the first decode request fatals — gemma's 10 full-attention
  layers are head_size 512, outside the arc7 `mx_paged_decode`
  instantiations (D=128/256 only, sealed in
  `mx_paged_decode_xe2.cpp:198-203`; never surfaced before because
  certified gemma legs ran fp8_e4m3 KV). On gemma `fp8_e4m3` is the
  only servable KV dtype; the native MX-KV lane is qwen-scoped. An
  hd512 instantiation is recorded as a reopened improvement channel.
- **Finding 2 — qwen packed-KV sustained-decode stability boundary**:
  mxfp4-KV and mxk8v4-KV both died mid-sweep at 32K × n4 sustained
  decode (worker silent-hang → the 300 s watchdog `TimeoutError`;
  `UR_RESULT_ERROR_DEVICE_LOST`) — mxfp8-KV alone survived the full
  5-ctx × {1,2,4,8} grid (22/22). No contradiction of r237 (those
  cells were MT=128 short-decode; r240b is MT=600 sustained — a new
  cell class). Deployment law: packed 4-bit-V KV at ≥32K context only
  at low concurrency, or the mxfp8 lane.
- **The annex's serving record — gemma 128K is a W4A16 exclusive**:
  `gm4x` (MXFP4 W4A16 weights + fp8_e4m3 KV at maxlen 131072,
  26/26 faces) boots a 288,972-token pool where every 8-bit lane
  refuses and serves the full rung ladder: 40.1 / 37.3 / 35.0 / 32.3
  / **28.3 tok/s** n1 decode at 1K→128K (TTFT 175.6 s at 128K;
  1K n8 aggregate 227 tok/s; KV_CAP boundaries banked).
- **Real sweep results**: 3×2 qwen quant × spec matrix (MTP-k3
  multiplier 2.8–2.9× on every weights lane; the W4A16-over-fp8 delta
  −2.6 % @1K then monotone widening +5.7 % @8K → +8.9 % @128K);
  pool ladders (TQ 398,363 → 959,909 = +141 %; native mxfp4-KV
  721,994 = 1.81× ctrl; gemma W4A16 128,033 = 2.28× fp8);
  KV-dtype menu n1 8K: fp8 97.2 vs MX 78.8/76.9/78.0 (0.79–0.81×),
  TQ k3v4 frontier 70.2 at 2.10× pool; gemma gf8 conc ladder
  (1K agg 27→178); 64K closure gf8x64 24.1 / gm8x64 23.7; five
  by-design refusals banked (gkv_auto, gkv_auto16, gkv_e5m2, gm8x,
  gkv_m8x131).
- **Docs**: every report under `docs/reports/` regenerated on cert28
  from the three campaign banks (generator honesty-corrected:
  refusal-summary tables, re-audited outcome cells, refusal-class
  legends); PERFORMANCE (stability boundary + model scope + the
  W4A16 128K-exclusive passage), STATUS (campaign landed; the two
  boundaries), CONFIGURATION (the knob paragraph carries the
  qwen-only scope + the sustained-decode law).
- **Evidence**: `results/2026-11-24-p647-r240-reports/` (VERDICT),
  `results/2026-11-24-p647-r240b-conc/` (VERDICT + 22 cells),
  `results/2026-11-24-p647-r240c-gemma128k/` (VERDICT + 8 cells),
  `results/REDACTION-2026-11-24-r240a.md`; legs
  `tools/ar/r240_reports_cert28.sh`, `tools/ar/r240b_conc_cert28.sh`,
  `tools/ar/r240c_gemma128k_cert28.sh`, pull `tools/ar/r240_pull.sh`,
  fill `tools/ar/r240_fill_verdicts.py`, reports
  `tools/ar/p139/p139_report.py`.

## r240-docs6 — gemma agg8 revalidation: harness-numerator artifact corrected (2026-11-25)

- **Revalidation request**: the gemma L1 agg8 row ("48.5 / 59.2 /
  45.1 → 361–474 tok/s aggregate") sounded too high — confirmed and
  corrected. The r239b gemma battery harness scored each stream as
  requested-2048-budget / stream-wall with no `ignore_eos` and no
  finish check; on this face streams stop early (finish=stop at
  ~460–760 tokens; engine `Running:` drops 8→7→6→5 inside every
  banked rep), inflating the client means ×2.3–3.1.
- **Honest cert28 values, recomputed from the banked raw artifacts**
  (engine 10-s telemetry integrated over the client rep windows —
  `reval_agg8.py` banked in the r239 bank; client algebra and engine
  integration agree to the token): **24.6–26.4 tok/s per stream
  steady under 8-way (solo 29.0 — the expected batch tax), 196–211
  tok/s aggregate at full 8-way, 148–168 tok/s per-rep wall
  aggregate** (13,204 / 11,875 / 11,631 tokens over 78.4 / 77.4 /
  78.4 s spans). Same-lane 8×256-protocol battery (all streams
  complete): 195.9–196.6 aggregate — **parity held; the 1.85–2.4×
  improvement claim is retracted**.
- **Scope audit — every other aggregate in the docs is clean**:
  the qwen agg8 numbers (r233/r236 batteries, `agg8 0.84× ctrl`,
  307.8 ctrl) use `r113_battery.py` (numerator = actual
  `usage.completion_tokens`); the r240a/b/c conc probes use
  `p139_conc.py` (`ignore_eos: true`, `agg_tps_wall = conc·mt/wall`);
  gemma solo 29.0 validates against engine-side rates directly.
- Corrections landed: PERFORMANCE-arc gemma L1 row + accounting note
  + lane-parity passage (gemma agg8 is 1.55–1.70× qwen's no-spec
  aggregate and 0.64–0.69× qwen's MTP-k3 aggregate — the 2.8–3.7×
  claim is gone), STATUS-arc campaign bullet, this file's r239 entry
  (retraction marker), and the r239 bank VERDICT correction addendum
  (raw artifacts + SHA256SUMS untouched).
- Gates at file-write time: validate_docs 0 errors / 0 advisories
  (27 fork docs), leak_sweep clean, check_currency clean at cert28.

## r240-docs5 — deep-sweep pass 5: current-value presentation + attribution-note removal (2026-11-25)

- **Improvement-vs-history framing removed from every current-facing
  doc** — documents present the current certified image's measured
  values, not how much better they are than past measurements. Every
  "re-discriminated / re-verified / beats its historical anchor /
  reproduces its banked anchors" clause is restated as the current
  record; the deltas live only in the history homes (this file's
  per-leg entries, `docs/history/`, superseded release-note sections):
  - PERFORMANCE-arc: the "Current certified image" preamble presents
    the build28 wheel as engine content and the r234 faces as the
    record (drops "cert27 + … carry through unchanged", the
    0.999–1.000×-banked-anchor and worst-ratio-1.001 clauses); the
    identity row's carried-record provenance becomes record provenance
    (measured natively on this image); the MXFP4 checkpoint-lane block
    drops "every face beats its historical anchor by 1.5–3.5×" (the
    p50-vs-ctrl-rows fact stays); the AutoRound and gemma-L1 lead-ins
    become plain "cert28 (r239/r239b)"; the gemma 131072 refusal drops
    "now".
  - README: the release bullet reads "measured on the shipping image
    itself"; the champion-faces preamble drops "E2E-neutral vs the
    measurement eras"; the Repository-model tag row and the build
    comment present build28 as the image content (no cert27-derivation
    phrasing).
  - STATUS-arc / MIGRATION-arc / CONFIGURATION-arc / release_notes
    (current section): the cert-release image identity rows present
    build28 directly (drops "cert27 content + the r231d …" in all five
    sites); MIGRATION's r234 line and CONFIGURATION's KV-dtype row drop
    their vs-banked-anchor clauses; release_notes' cert28 section drops
    "2K −7.6% vs cert27" and "worst anchored ratio 1.001".
  - envs.md / CONFIGURATION-arc: the CCL fp8-wire rows state "beats
    its OFF-phase control (A/B/A/B)" instead of "beats the banked
    baseline"; the CONFIGURATION recipe row drops the pre-cert10
    absence caveat; the drafting table cell drops "beats its greedy
    bank" (the vs-the-greedy-lane framing stays — the greedy lane is a
    same-image env opt-out, a contemporaneous A/B).
- **Attribution-note language removed from tracked files** (the standing
  residue law): the two doc mentions of the person-directed decode
  goal/lane and six CHANGELOG mentions of the person-directive and
  question-resolved phrasings are gone — the docs read as project records.
  Grep-verified zero person-attribution matches across current-facing docs.
- **Legitimate survivors (audit-verified)**: contemporaneous
  same-image lane comparisons (TurboQuant vs fp8, W4A16 vs mxfp8,
  interleave ON vs OFF, greedy vs probabilistic posture, GEMM-variant
  rankings), component-provenance stamps (per-patch "Cert: certNN",
  the r231d clamp leg name in the wheel identity), bank names with
  era tokens, and the designated history homes.
- Gates at file-write time: validate_docs 0 errors / 0 advisories
  (27 fork docs), leak_sweep clean, check_currency clean at cert28.

## r240-docs — MTP k3 unification + README feature-table completion (2026-11-25)

- **MTP depth presentation unified on k3** — the certified, overall-best
  depth — across every current-facing doc. The README
  performance table's two k5 rows are gone (the TTFT row now carries the
  banked k3 value: **3.76 s @ 8K** fresh-context, best-TTFT opt-in
  `CCL_SYCL_ALLREDUCE_FP8=1` 3.27 s); the spec-decoding row reads
  "k3: the certified, overall-best depth … deeper drafts measured and
  dropped". The STATUS-arc recommended decode posture block — the main
  violation, it still **recommended `ARC_SPEC=5`** with cert23-era k5
  numbers (115.2/123.9/128.3 tok/s) — is rewritten to the certified
  lanes (fp8+k3 93.8 tok/s @ 1K default; **mxfp4-W4A16+k3 103.3 tok/s
  @ 8K** best online-quant, `ARC_SPEC=3`). PERFORMANCE-arc identity row
  + close-out paragraph, PATCHES-arc champion-lane parenthetical (now
  the certified k3 read), CONFIGURATION serve-line lineage (stale
  `r43_serve_k5.sh` mention), MIGRATION golden-ref parenthetical, and
  the envs double-buffer E2E-note pair all follow. Deeper-draft values
  survive only in decision records (this CHANGELOG's history,
  `docs/release_notes.md`).
- **README "What this fork adds" completed to the full implemented
  feature set** (10 → 14 rows, grouped by subsystem): the MX-native KV
  cache lane (`mx_kv/` + `ARC_KVDTYPE`/`ARC_MXKV_NATIVE`), the
  graph-exec double-buffer, graph-safe output, speculator full-capture
  and first-request warmup graph patches, online MXFP4-W4A16 +
  MXFP8-W8A16 quantization routes, the attention image-overlay routing
  (launcher table / warmup gate / FA2 full + sliding-window dispatch)
  + GDN metadata fastpath, the TurboQuant MQ verify kernel (own row),
  the lmcint kit, and the wheel-pins/wheel-guard distribution row —
  every row cites its module paths. A dedicated **change-log bullet**
  links CHANGELOG.md from the README top block.
- **Currency sweep**: grep-verified every current-facing doc cites
  cert28 as the image to run (zero older-tag run recommendations);
  quick start / build / configuration sections read against the cert28
  serve line and image identity. No history rewritten — `docs/history/`
  and per-cert entries untouched.
- Gates at file-write time: validate_docs 0 errors / 0 advisories
  (27 fork docs; one table column-count fix — escaped pipes in the
  MX-native row), leak_sweep clean, check_currency clean at cert28.

## r240-docs2 — README best-practice alignment + deep staleness sweep (2026-11-25)

- **README restructured to GitHub README/DMS best practice**
  (deep-analyze best practices, align the fork): badge row
  under the title (release / license / Python / vLLM core), a Contents
  TOC, and a new **Dependencies** section — the full certified stack as
  a table (hardware, host runtime, Python 3.12, vLLM `0.30.0+xpu`,
  torch `2.13.0+xpu`, triton `3.7.2+xpu`, `vllm_xpu_kernels
  0.1.14.1+arc7mx` build28, LMCache `0.5.6+arc1`, oneCCL `2022.0.0`),
  grounded in `external_patches/wheels.pins.md5`, the Dockerfile stage
  docs, and MIGRATION-arc. Title/tagline/fork-line block untouched.
- **Release bullet cluster cleaned and simplified**:
  the four dense sub-bullets (engine content kernel delta, battery
  detail, re-discrimination record, evidence) collapsed to four scannable
  bullets — the release content detail lives in this CHANGELOG's cert28
  entry + MIGRATION-arc + PERFORMANCE-arc (verified present before
  removal; nothing lost, README links to all three). The project-status
  and improvement-lane bullets tightened to their claims + links.
- **Deep staleness sweep, second pass** — one real defect the k5-literal
  grep missed: the CONFIGURATION-arc identity row still recommended the
  weights-quant decode posture with **`ARC_SPEC=5`** spelled out (123.9
  tok/s, +52 % vs k3) — rewritten to the certified k3 recommendation
  (`ARC_SPEC=3`, **103.3 tok/s @ 8K**, best online-quant lane). Grep
  classes run: depth-5 spellings (`SPEC=5`/`depth 5`/`k=5`) now zero
  outside decision records; superseded numbers (81.6/115.2/123.9/128.3)
  survive only as probe-tax/decision-record context; TODO/TBD markers
  zero; currency claims all cert28.
- **Known-pending class, documented not hand-patched**: `docs/reports/*`
  + `METHODOLOGY.md` carry cert23 engine stamps — they are generator
  output (the r139-era regen) and the held generator already stamps
  cert28; the r240 close-out regen on the cert28 banks is the lawful
  fix (hand-editing would falsify config-parity: the banks' engine was
  cert23). `docs/README.md` is upstream's tracked index — untouched by
  fork law.
- Gates at file-write time: validate_docs 0 errors / 0 advisories
  (27 fork docs), leak_sweep clean, check_currency clean at cert28.

## r240-docs4 — deep-sweep pass 4: era-comparison removal from current-facing docs (2026-11-25)

- Current-facing docs present only the latest
  certified image's information; no comparisons against older-era
  images or values. Pass 4 removed/rewrote every era-comparison
  framing while keeping the measurements and evidence pointers:
  - PERFORMANCE-arc: the MX-decode paragraph drops the "vs cert27 /
    cert25zb-era / cert11c-era anchor" deltas (the record stands on
    its own; cross-era deltas were recorded bookkeeping, not lever
    claims); the AutoRound and gemma-L1 blocks drop parenthetical
    era columns ("era 26.67…", "cert19-era record (r111)" → "prior
    record"); the close-out matrix now names its banks generically
    (cert23-era close-out bank → the p637 bank) and points at the
    cert28 regeneration; the warm-face note drops "Earlier-era".
  - STATUS-arc: "era anchors / era aggregate" → "prior anchors /
    prior aggregate"; the per-config-reports bullet now states the
    cert28 regeneration directly (was "cert23-era battery — being
    re-run").
  - CONFIGURATION-arc: the quark image-floor row and the manifest row
    drop cert-numeric lineage framing ("cert11+ image", "base
    fork_sha from cert9 + cert10 rows" → "current certified image" /
    "current stamp: cert28_fork_sha"); the dropped-depth row states
    the sampling-collapse decision without era framing; the
    corruption-record note reworded.
  - envs.md: MX-knob provenance clauses rewritten ("since cert27 /
    cert26 refusal" → "the earlier REP-LOOP refusal root-caused and
    fixed"; "cert25zb-era kill switches" → "kill switches";
    "cert25zc closing rung" → "validated optimum").
  - MIGRATION-arc: the boot-time note drops the cert26/cert23/cert22
    chain ("the cert23-lineage ×2 graph captures add ~29 s over the
    cert22 base's 285–295 s" → "the ×2 graph captures add ~29 s").
  - README: champion-faces preamble ("the cert23 engine is
    E2E-neutral" → "re-discriminated on the cert28 engine") and the
    health-wait comment (cert23 double-buffer → the graph-exec
    double-buffer).
  - Legitimate survivors (audit-verified, not era comparisons):
    PATCHES-arc per-patch "Cert: certNN" stamps (component
    provenance — which release shipped a module), bank names that
    contain era tokens (the p627/p637 evidence paths), the gemma
    VM-era config-set name, and `docs/history/` + CHANGELOG
    (the designated history homes).
- Gates at file-write time: validate_docs 0 errors / 0 advisories
  (27 fork docs), leak_sweep clean, check_currency clean at cert28.

## r240-docs3 — deep-sweep pass 3: config-parity completion + evidence counts + Contributing (2026-11-25)

- **Config-parity completion (the deep pass's real catch)**: all three
  certified serve paste-blocks (README Quick start, CONFIGURATION Step
  2, CONFIGURATION's runtime/system reference) were missing
  **`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=300`** — the serve script's
  `ARC_RPC_TIMEOUT` passthrough (script line 388, p628; r108y evidence:
  a face died at 300.5 s) — while their "23 of 25 / (13 runtime/system)"
  count claims were composition-wrong (they showed the graph-posture
  var, which rides `$GRAPH_ENV` gated by `ARC_GRAPH=1`, and omitted the
  watchdog). All three blocks now byte-match the script's resolved
  default-lane env: **24 serve-time exports** (13 runtime/system + the
  graph-posture var + the LMCache 10) + 2 boot-time; count claims
  rewritten to the verified composition. The watchdog line's comment
  states it equals the vLLM stock default and only the gemma-4 lanes
  override (1200 s) — resolved on record. Rig script
  parity re-verified: local vs rig md5 `72b1b4b0…` byte-identical.
- **Evidence counts refreshed to the verified tree** (counted, not
  carried): **233 evidence dirs / 203 VERDICTs** — README Repository
  model (232/202) and TESTING-arc Evidence layout (128/102, three eras
  stale) both corrected. Counts re-verified at write time against
  `find results/ -maxdepth 1 -type d` / `-name VERDICT.md`.
- **Contributing section added** (README best-practice completion):
  branch/commit/PR flow pointer to the Repository model, AGENTS.md as
  the conventions home, and the evidence + push-gate requirement; TOC
  entry added.
- Gates at file-write time: validate_docs 0 errors / 0 advisories
  (27 fork docs), leak_sweep clean, check_currency clean at cert28.

## r240-prep — docs: professional sweep — identity-row currency fix + gate anchor (2026-11-24)

- Editorial sweep of the fork-owned docs ahead of the r240 report
  battery close-out (the r240 campaign's local half). **One hard
  currency defect found and fixed**: the PERFORMANCE-arc
  "Rig, image, and posture identity" table's **Engine image** row
  still presented cert25zc — it had drifted across three certs
  (cert25zc→cert28) while both of the file's check_currency anchors
  stayed green (the same anywhere-in-file class the P6.38 row-anchor
  fix described for MIGRATION S1). The row now carries the cert28
  identity + re-discrimination provenance, and
  `tools/check_currency.sh` anchors the row itself
  (`| Engine image | **current**: …cert28`) — the drift class is
  closed at the gate.
- README professional restructure: the certified-release bullet
  (1,000+ chars, single run-on) became four scannable sub-bullets
  (engine content / certified native posture / the re-discriminated
  record / evidence); every fact and citation retained, the full
  `.so` md5 pin inventory consolidated to the CHANGELOG cert28 entry
  (byte-exact in CHANGELOG + MIGRATION + CONFIGURATION — no
  information loss). Evidence counts refreshed to **232 dirs / 202
  VERDICTs** (r239 bank).
- Gates at file-write time: validate_docs 0 errors / 0 advisories
  (27 fork docs), leak_sweep clean, check_currency clean at cert28.

## r239 — P6.47: record-lane re-discrimination on cert28 — every face beats its era anchor; docs hard-currency sweep (2026-11-24)

- The deep-sweep campaign's first leg (2026-11-24:
  re-run all analyses, validations and performance tests on the
  latest certified image): the era-stale record faces re-measured on
  cert28. VERDICT:
  `results/2026-11-24-p647-r239-record-lanes/` (r239 + r239b merged
  bank, 38 files).
- **Checkpoint-lane TTFTs 1.5–3.5× faster than their cert11c-era
  anchors** (the era banks pre-date the prefill-lane closure): qurk
  17.06 / 1.10 / 4.05 / 38.31 s vs 32.28 / 3.84 / 7.73 / 70.61;
  aur 16.95 / 1.19 / 3.73 / 38.49 vs 26.67 / 1.52 / 6.36 / 59.52
  (the era every-face TTFT ordering vs the mxfp4 lanes inverted);
  rhmxfp4 17.51 / 1.09 / 4.04 / 39.01 vs 29.01 / 1.68 / 7.37 /
  62.46. Acceptance 1.0 / 0.9804 / 1.0; erraudit 0/0; G1 3/3.
- **Gemma L1 record parity-or-better** at `ARC_MAXLEN=118784`:
  face8k 4.2, face32k 16.8, face120k 108.4, face32k_2 0.9 s, solo
  29.0 tok/s ×3 (era 4.9 / 17.2 / 110.9 / 0.9 / 28.4–28.5). The
  r239b agg8 gate FAIL was re-derived as a units artifact — but the
  "same-units 361–474 aggregate / 1.85–2.4× the era record" that
  this derivation produced is itself RETRACTED (correction
  2026-11-25, see the r240-docs6 entry: requested-budget-numerator
  artifact over early-stopped streams; honest cert28 agg8 = 24.6–26.4
  tok/s per stream, 196–211 tok/s aggregate at full 8-way — parity
  with the same-lane 195.9–196.6 8×256-protocol aggregate).
- Two boot-fail law-lessons banked: gemma maxlen 131072 no longer
  boots on cert28 (KV 5.83 > 5.64 GiB, est. max 120704 → 118784,
  face class preserved); a boot-fail branch that returns without
  `docker rm -f` cascades the container-name conflict into the next
  cell (r239b adds the rm to every branch).
- **Docs hard-currency sweep in the same PR**: STATUS-arc +
  PATCHES-arc rewritten to cert28 (the MX KV lane family, image
  manifest + .so pins — the deep-sweep audit found both docs five
  certs stale); two new `tools/check_currency.sh` anchors close the
  drift class. In flight: the r240 report-battery re-run
  (r240a → r240b → r240c → `docs/reports/` regeneration).

## r238 — P6.47: cert28 per-lane n8 acceptance mined; K-precision law, channels all closed (2026-11-24)

- No cert cut, no rig time (analysis-only, r236 precedent): the
  acceptance channel from the r237 idle disposition closed by
  mining the banked `metrics_before.txt` snapshots (16K-cell deltas,
  ~300 drafts per lane). VERDICT:
  `results/2026-11-24-p647-r238-n8-accept-mining/`.
- **First per-lane n8/16K acceptance rows on cert28** — all lanes
  healthy (pos0 ≥ 0.81, no knee; S1 stays cured under this traffic
  shape too): ctrl 2.306 acc/step, m4q 2.170, mkq 2.399, m8q 2.430.
- **Acceptance K-precision law (the factorial)**: e2m1 **K** costs
  ~0.23 acc/step (−10%, ~5 SE, concentrated at pos2); e2m1 **V** is
  acceptance-free (~0.03, sub-noise). Mechanism: the MTP draft is
  lane-invariant — only the target verify rides the KV lane, and
  deepest-position verification is where e2m1-K numerics diverge.
  Throughput consistency: acceptance does not dominate tps (m8q best
  acceptance, worst n1 ITL); the m4q aggregate position carries a
  ~6% acceptance tax on top of its ITL gap at n8 — the mkq split
  (e4m3 K + e2m1 V) avoids it while keeping half the KV savings.
- All three idle-disposition evidence channels now closed
  (engine-shape / workload-shape / counters); the MX hunt's idle
  stands.

## r237 — P6.47: cert28 n8 steady-state long-ctx faces; every face class re-discriminated (2026-11-24)

- The last un-re-measured face class on cert28: n8 steady-state
  long-context (16K/32K, MT=128, the r185-ladder cell shape), one
  boot per lane, 4 boots ~41 min, zero errors. VERDICT:
  `results/2026-11-24-p647-r237-n8ss-cert28/`.
- **Anchor comparison (shape-valid: era anchors recompute exactly
  from the r185 banked JSONs with the identical formula)**: every
  lane below its cert25zb-era anchor — ctrl 1671→1273.9 (−23.8%),
  m4q 1703→1440.4 (−15.4%), m8q 1743→1506.1 (−13.6%), mkq
  1823.7→1399.7 (−23.3%). Cross-era deltas recorded, not claimed as
  lever effects: cert26–28 changes are MX-kernel-scoped and the ctrl
  move has no release-notes attribution (ramp-weighted metric family,
  stack drift unbounded within-boot).
- **Within-leg ratios (the clean statements)**: ss @32K m4q 1.131×,
  m8q 1.182×, mkq 1.099× ctrl; @16K (first cert28 rows) MX lanes
  0.755–0.938× ctrl. Metric honesty banked: at MT=128 `itl_ms_p50`
  degenerates to the spec-burst cadence (identical across slots) and
  `ss` is ramp-weighted (TTFTs stagger 10→115 s, totals collapse) —
  recorded faces, not decode claims.
- **Disposition**: with this leg every face class is
  re-discriminated on cert28 (n1 shallow r234/r235, agg8 r236, n8-ss
  r237); no lever priced above noise — the MX hunt idles pending NEW
  evidence (plan §12).

## r236 — P6.47: cert28 agg8 re-discrimination by bank mining; clamp-neutral as designed (2026-11-24)

- No cert cut, no rig time (analysis-only leg, r231c precedent):
  the agg8 rows already existed in the r233 battery bank
  (`r113_battery.py decode` ran in every leg) — mined and compared
  to the cert27 values re-verified in r230. VERDICT:
  `results/2026-11-24-p647-r236-agg8-mining/`.
- **agg8 (conc8 ctok 2048, 3-rep mean)**: ctrl 307.8 (+1.4% vs
  cert27), m4q 258.4 (−1.3%), m8q 252.0 (+0.9%), mkq 249.2 (−0.6%)
  — every lane inside the cross-boot noise band; ratios m4q/m8q/
  mkq = 0.84/0.82/0.81 × ctrl. solo (ctok 256): ctrl 60.6, m4q
  51.2, m8q 47.7, mkq 46.7.
- **Mechanism**: the r231d clamp lives on the legacy scalar split
  path; conc8 decode rides the G-adaptive/v5 decoder lane — the
  −7.6% n1 @2K win is lane-scoped by construction and does not
  transfer to aggregate faces (and none was claimed). The
  aggregate record stands; no aggregate-face lever remains priced
  above noise on the clamp wheel.
- Docs: README record row + PERFORMANCE-arc agg8 line now cite the
  cert28-mined values.

## r235 — P6.47: the fp8-ctrl shallow record rows; exact same-context MX gaps (2026-11-24)

- No cert cut (measurement only — the record's control side
  completed; r230 precedent, zero engine bytes).
- The r230/r234 ctrl cells ran long faces only, so every MX-vs-fp8
  shallow comparison was cross-context. r235
  (`tools/ar/r235_ctrl_shallow.sh`, r234-verbatim harness, refuses =
  image + manifest + `.so` md5s; ONE ctrl boot on cert28): **ctrl
  40.1/40.0/40.4 ms at 2/4/8K** — the fp8 ctrl is FLAT through the
  shallow range (tps 92.4 @2K; c8192 same-boot sanity 1.000×;
  chunks 52–53, 0 errors). `R235_GATE: PASS`.
- **Exact same-context shallow gaps** (r234 MX rows vs r235 ctrl):
  mxfp4 **+8.2% @2K** (43.4 vs 40.1) and +13.0% @4K; mxfp8 +10.7%
  @2K; mxk8v4 +10.0% @2K — the residual shallow tax after the
  seqused-tightened clamp (the cross-context "within 8% of fp8 8K"
  phrasing retired). Docs updated to the same-context ratios
  (README cert paragraph + record row, PERFORMANCE-arc record
  block, envs.md `ARC_MXKV_NATIVE` row).
- Bank: `results/2026-11-24-p647-r235-ctrl-shallow/` (10-file bank;
  law-8 rig-side redaction before pull, strict post-pass 0; W14
  restored by the leg trap, HEALTH 200 05:43:54).

## rel/v0.30.0-b70-cert28 — P6.47: seqused-tightened split clamp certified; the MX walk line closed (2026-11-24)

- cert28 = cert27 + **the r231d clamp wheel** (arc7mx build28,
  `vllm_xpu_kernels-0.1.14.1+arc7mx` md5 `e6d8d337e43b907504537061414128f8`
  BAKED; three installed-`.so` md5 pins asserted in-image —
  `libattn_kernels_xe_2` `61d2f5a365f05084b3dd72c4ae1da3e0`,
  `_vllm_fa2_C.abi3.so` `6e6c48508d40cb4c5007f27f79df97cf`,
  `libmqa_logits` `190e261edc79b3b497d8d8e801e65757`; the latter two
  identical to cert27's — the patch is header-only in the split-lane
  TUs). Manifest `cert28_fork_sha=43f84cf977f9444900ff21387715ca5865db4c1a`
  = PR #123 (the r231d evidence merge the image was built and gated
  from; the cert28 close-out commits add zero engine bytes — docs +
  banks only). Build: `tools/ar/r232_build_cert28.sh` (refuses on
  base-identity drift; single-RUN install + in-image python asserts +
  manifest append; overlay inherited byte-identical from cert27).
- **The change** (provenance `tools/ar/r231d_apply.py`):
  `seq_num_kv_splits = min(num_kv_splits, max(1, windowed_k_blocks/4))`
  on the legacy scalar path, mirrored in `mx_paged_decode_kernel.hpp` +
  `mx_reduce_split.hpp` — deep splits at short contexts serialize
  chain tiles the attention window cannot fill. Line history: r231a
  decomposed the MX ITL gap (flat-cost signature — a format-independent
  constant = heuristic/reduce overhead, not walk cost); r231b q-prestage
  refuted (correct, no perf); r231c fixed-term decomposition closed the
  e2e per-call model and priced the split term; r231d offline gates
  green with 2K decode −43/−39/−51% record-neutral; r231de e2e face
  leg **−7.6% ITL at 2K with record parity exact** (long faces).
- **r233 §10 battery PASS** (`tools/ar/r233_cert28_gate.sh`, derived
  from r228 by the refusing transform `tools/ar/r233_transform.py`;
  stage 2 of the gated chain `tools/ar/r232_cert28_launch.sh`,
  `R232C_LAUNCH_START 23:39:39 → R232C_LAUNCH_DONE 05:10:16`): 8 legs,
  one boot each — m8q/m4q/mkq LONGRETURN + T1_SEED **absolute PASS at
  native_lines=108**, SUITE13 15/15, ctrl default-off (mx_backend=0)
  + LMC-on 4 lines intact, gemma legs bank-only (REP-LOOP = the
  confirmed native-KV baseline), **GEMMA_COMPARE PASS** (no new modes
  vs g0, topwin 0). `P647_CERT28_GATE_COMPLETE -- PASS 04:32:12`.
- **r234 record re-discrimination PASS**
  (`tools/ar/r234_cert28_itl.sh`, one boot per cell, the certified
  posture): every anchored face within **+0.1%** (worst ratio 1.001;
  ctrl 40.4/41.1/42.5 = 0.999–1.000×). **Native mxfp4 five-face record
  43.4/45.2/48.5/52.2/58.1 ms at 2/4/8/16/32K** (2K was 47.0 on
  cert27 — the clamp win now certified; tps 88.6→65.2). **First
  shallow rows for mxfp8 (44.4/46.5) and mxk8v4 (44.1/46.0)** — the
  clamp's shallow benefit is lane-uniform; MX 2K ITL within 8% of the
  fp8 ctrl's 8K ITL. Long-ctx parity exact (the no-op tail at
  capacity-priced walks, as designed). Native telemetry splits=auto,
  true count 108/cell (`grep -c`; the in-log `lines=156` is the
  tqdm universal-newlines artifact — r230 note). All 18 faces
  CONC_OK, chunks 51–57, 0 errors. `R234_GATE: PASS`.
- **Disposition: the MX walk line closes at cert28** — all three MX
  KV dtypes native, correctness-gated and at their measured record
  shallow-through-long context. The ladder's capture-point ledger is
  fully dispositioned: the S1 acceptance knee cured (r185/r186,
  KNEE=none; cert28 battery metrics re-confirm — 1.78–1.81
  accepted/draft on the MX lanes, pos0 ≈ 0.80), aux/plan-build at
  noise (T1), continuation-dequant refuted (p182). The always-loop
  directive continues on new evidence.
- Evidence: `results/2026-11-24-p647-cert28-battery/` (193-file bank
  + chain launch.log) + `results/2026-11-24-p647-r234-cert28-itl/`
  (53-file bank) + the r231a–r231de line banks. Law-8: 376 address
  occurrences redacted rig-side before pull (perl, byte-exact);
  `SHA256SUMS` regenerated post-pass.

## r230 — P6.47: cert27 perf re-discrimination; the record re-measured on the shipping image (2026-11-23)

- No cert cut (engine bytes unchanged — a measurement + docs campaign;
  the closing phase L1–L2 of the plan's closing-phases directive).
- The long-ctx ITL faces re-run on `vllm-arc:v0.30.0-b70-cert27`
  (r219b harness posture: ARC_GRAPH=1 spec k3 fp8 weights, one boot
  per cell, n1 MT=192; `tools/ar/r230_cert27_itl.sh`, refuses =
  image + manifest `cert27_fork_sha` + installed-`.so` md5):
  **ctrl 40.4/41.1/42.6 ms @8/16/32K = 0.999–1.001× its banked
  anchors** (fp8 bank untouched by the r225 fixes — the strongest
  control); **native mxfp4 49.4/52.1/58.1 (+1.8–2.2% vs the cert26
  measurement = the fix3 fp32 split-partials cost**, within the +5%
  one-sided band); **first native long-ctx rows for mxfp8
  (50.9/55.3/64.4) and mxk8v4 (50.0/53.9/61.9)**. Quality: chunks
  ≤ 57 (80 law floor), 0 errors/tracebacks, native telemetry 108
  lines/cell, splits=auto. R230_GATE: PASS.
- agg8 half (banked prior in the r228 battery, re-verified from the
  banks): ctrl 303.5 (cert26 303.2 — parity), m8q 249.7 (249.9 —
  parity), m4q 261.9 (254.6, +2.9%), mkq native 250.6 vs its cert26
  Triton lane 232.2 (+7.9%) — native is the fastest mxk8v4 posture at
  both short and long context.
- Telemetry-count note: the in-log report's `lines=156` is a python
  universal-newlines artifact (tqdm `\r` fragments split into extra
  "lines"); `grep -c` on the same bytes = 108.
- Docs brought to cert27-measured values (closing phase L3):
  `PERFORMANCE-arc.md` record block, `envs.md` `ARC_MXKV_NATIVE` row
  (was still cert26 posture: mkq "REFUSED / Triton only"),
  `CONFIGURATION-arc.md` image row, `release_notes.md` cert27 section,
  README headline + evidence-dir counts (drifted 130/104 → verified
  220/189).
- Bank: `results/2026-11-23-p647-r230-itl-redisc/` (43 artifacts;
  rig-side dual-class perl redaction BEFORE pull, post-pull
  rfc1918 scan zero).

## rel/v0.30.0-b70-cert27 — P6.47: r225 wheel fixes certified; all three MX lanes native, mxk8v4 un-refused (2026-11-23)

- cert27 = cert26 + **the r225-fixed `arc7mx` wheel** (build25,
  `vllm_xpu_kernels-0.1.14.1+arc7mx`, md5
  `aeca45daa740e9973a1c51bfc5ea2bc4`, byte-pinned; installed
  `libmqa_logits_kernels_xe_2.so` md5 `190e261edc79b3b497d8d8e801e65757`,
  asserted in-image) BAKED over the cert26 wheel, plus the fork overlay
  with the `ARC_MXKV_AB` diagnostic instrument (default-off,
  self-guarding under capture). Build: `tools/ar/r227_build_cert27.sh`
  (inline Dockerfile on the cert26 base; manifest
  `cert27_fork_sha=d39ab5a26bf737d006d47a3f3125a404dca6e928`).
- **Kernel fixes over the cert26 wheel** (fork-owned tree, provenance
  `tools/ar/r225_fix*_apply.py`): fix1 e2m1 subnormal mantissa (implicit
  bit + OCP `m*0.5` decode), fix2 `sycl::exp2` in the split-KV combine
  rescale (evicting `native::exp2`'s ~1e-3 relative error), fix3 fp32
  split partials (`ElementOAccum` float — the reduce combine is the
  single bf16 quantization point), fix5 the S==1 sentinel-LSE predicate
  aligned to the O-normalize arm.
- **Certified posture change: `mxk8v4` native UN-REFUSED.** The cert26
  mkq refusal (REP-LOOP all classes) root-caused to the four defects
  above (r224 in-vivo A/B + offline factor bisection; r225 offline
  12/12; r226a e2e re-entry 8/8 fresh COVERED payloads, engine raw lane
  gap p50 3.05e-1 → 5.5e-2, nan 0/120). r228 battery on cert27:
  m8q/m4q/mkq LONGRETURN + T1_SEED PASS, longprobes CLEAN on full +
  3 rehits, native_lines=108 each, tracebacks 0; gemma legs = the
  documented native-KV baseline verbatim (GEMMA_COMPARE PASS, no new
  modes / no amplification); g0 deterministic on rehits.
  `P647_CERT27_GATE_COMPLETE -- PASS`.
- **r229 format-replay value legs**: mxfp8 8/8 + mxfp4 8/8 at the
  full-population-calibrated q-cast-matched criterion; the r229s/r229s2
  sweeps (86 COVERED cells per format) measured **format-invariant
  residual distributions** (native-vs-walk max 1.216e-1 vs 1.208e-1) —
  the r225 coverage-note claim (one ReduceSplitK path serves all three
  formats) is measured, not argued. Band law banked: bands calibrated
  on a lexical-prefix sample of a heavy-tailed distribution are not
  calibrated (the old 2.5e-2/5e-2/16 bands failed ~2/3 of the full
  population on BOTH formats; recalibrated 2.0e-1 / 4.0e-1 / 64.0,
  corruption signatures still gated tight).
- **Cross-image law**: native-lane outputs drift cert26 → cert27 (the
  fixes change native numerics by design); the certified gate is
  per-boot self-consistency (3-cycle single-hash + T1_SEED + CLEAN
  rehits), not cross-image hash stability. The perf record carries the
  banked cert26-measured numbers (numerics-only wheel delta; the
  `fp8_e4m3` bank is untouched).
- Wrapper/infra deltas: `serve_arc_b70.sh` gains the `ARC_MXKV_AB*`
  passthrough trio (r229a run1 abort fingerprint: native armed,
  instrument not) and the tracked copy resynced to the live rig script
  (it had drifted pre-r212f).
- Evidence: `results/2026-11-23-p647-cert27-battery/` (196 files,
  serve.logs redacted rig-side 176 → 0),
  `results/2026-11-23-p647-r229-format-replay/`, and the r224–r226
  leg banks cited therein.

## rel/v0.30.0-b70-cert26 — P6.47 Phase-8: arc7 MX-native decode line certified (2026-11-22)

- cert26 = cert25zc content + **the Phase-8 arc7 MX-native decode
  line**: the `arc7mx` wheel (`vllm_xpu_kernels-0.1.14.1+arc7mx`, md5
  `62f234c8d0aa89c4aec3e8d2c6fa22ad`, byte-pinned) BAKED into the image
  — MX-native paged-decode Xe2 kernel
  (`vllm_xpu_kernels.mx_attn_interface.mx_paged_decode`), the r219 C++
  auto-split heuristic at the validated optimum (chain 341 bw → 130
  reduce → 128 policy; `ARC_MXKV_NSPLIT` RETIRED as a posture
  requirement, kept as probe instrument), ELSE-branch policy cap
  64→128 + block16 alignment, the r220a3 corrected WG-canonical
  coordinate frames, and the value-correct env-gated `P64NATIVE`
  instrument (default OFF) — plus the fork `mx_kv` overlay
  `native_verify` bridge (`ARC_MXKV_NATIVE` gate default-off;
  `_NATIVE_MINLEN` per-lane thresholds mxfp8 16384 / mxfp4
  12288:8192 / mxk8v4 8192; r212f capacity-priced walk; capture-time
  bucket telemetry).
- Built by r222 (`tools/ar/r222_build_cert26.sh` — staged-tree
  content refuses + wheel md5 refuse + evidence refuses; inline
  Dockerfile on the cert25zc base) with build-time asserts;
  `IMAGE_MANIFEST` `cert26_fork_sha=cac6393159bdf1f6356e744159163fd679726221`.
- **Certified native posture: `ARC_KVDTYPE=mxfp8|mxfp4` +
  `ARC_MXKV_NATIVE=1`** (NSPLIT + P64NATIVE unset). Split-depth surface
  8..256 fully measured (r216–r219), optimum 128 A/A-confirmed 4×,
  then r219b proved C++ auto lands it by itself (within 0.08%).
  Long-ctx faces (r219b): mxfp4 ITL 48.5/51.2/56.8 ms at 8/16/32K
  (−19.2% vs auto-40, flattening the long-ctx droop; tps 65.4 @32K;
  1.34× fp8 walk-parallelism). r223 battery smoke face: agg8 medians
  m8q 254.0 (0.84× ctrl, was 0.78×), m4q 256.1 (0.84×, was 0.75×).
- **Native mxk8v4 REFUSED at the battery's absolute long-return gate**
  (first mkq cell: REP-LOOP garble all classes, deterministic; T1_SEED
  PASS) while the uniform-dtype native lanes are clean — attributed to
  the mixed-fmt lane (e4m3 K + e2m1 V; per-tensor K/V layout
  divergence the r220c offline gate's contiguous synthetic pool
  structurally could not see). **mkq serves the cert25zc Triton
  lanes**; the failed cell banked verbatim as
  `results/2026-11-22-p647-cert26-battery/mkq_native_refused/`;
  **r224** = the reopen path (engine-stride-faithful value gate +
  native-vs-triton mkq A/B).
- **The 16→64 KV-tile lever CLOSED by the e2e arbiter** (r220):
  offline −46..−50% @1K inverted e2e +0.86/+5.63/+13.40% ITL monotone
  in ctx, not rescued at any split depth (r220d); r221a/r221b/r221d
  eliminated shape/row-count/cache-state/knob families as
  offline-transferable mechanisms (residual: TP2 dual-GPU lockstep /
  engine step-graph structure). Posture stays `_16` + auto-128.
  r221d decomposed the +14–20% @1K engine-shape cost: BTWIDTH is the
  sole carrier (flat +99 µs = auto-split over-pricing reduce overhead
  at short ctx; pool/pad no-ops) — priced as the r222
  skip-empty-splits candidate (~1.6 ms/step at 1K-class ctx).
- **r223 full §10 battery: CERTIFIED**
  (`results/2026-11-22-p647-cert26-battery/` — 218 files +
  SHA256SUMS-verified + law-8 redaction pass [366 serve-log hits,
  perl byte-exact, `REDACTION-2026-11-22-p647-cert26-battery.md`]).
  Qwen absolute gates 4/4 clean (ctrl/m8q/m4q/mkq — LONGRETURN +
  T1_SEED + garbage + erraudit); gemma comparative PASS (GEMMA_COMPARE:
  no new modes / no amplification). Verdict of record under the
  amended gate (mkq triton cell rerun post-refusal;
  `P647_CERT26_GATE_COMPLETE -- PASS`).

## rel/v0.30.0-b70-cert25zc — P6.47: Phase-7 MX decode closing rung (2026-11-19)

- cert25zc = cert25zb content + **the Phase-7 closing rung of the MX
  decode ladder**: TILE_FLOOR launcher default 4→2 (`ARC_MXKV_V5_TFLOOR`;
  kernel constexpr stays 4 — certified-signature freeze), G-adaptive mxfp4
  verify-decoder dispatch (`ARC_MXKV_V5_G_MIN=8` — small-G legs keep the
  split path, big-G flip to the verify decoder), v7 research kernel DORMANT
  (`ARC_MXKV_V7=0`). MX lanes now serve **LMCache-free** (Phase-6 auto-off
  posture; r176 A/B neutral-to-positive), ctrl keeps the certified LMC-on.
- Built by r196 (`tools/ar/r196_build_cert25zc.sh` — inline Dockerfile on
  the cert25zb base) with build-time asserts; `IMAGE_MANIFEST`
  `cert25zc_fork_sha=dd74715079dc6c23fd4ad2feb1a700294515d423`.
- **Closing-rung gains** (r195 tfe2 / r188 B1, held e2e at r196b/r197):
  m8q n1 32K ITL 106→95 ms (−10.4%); m4q n8 32K steady-state agg −14%;
  headline mxfp4 n8 32K agg decode p50 **1547→583 ms (−62%)**
  (`results/2026-11-19-p647-zc-fastcycle/`).
- **r197 full §10 battery: CERTIFIED**
  (`results/2026-11-19-p647-cert25zc-battery/`, 192 files banked +
  SHA256SUMS-verified + law-8 redaction pass). Qwen absolute gates 4/4
  (ctrl/m8q/m4q/mkq — LONGRETURN + T1_SEED + garbage + erraudit clean);
  gemma comparative PASS (REP-LOOP native baseline class, no new modes).
  Verdict of record re-derived from banked markers under the amended gate
  7fe72efc (m8q asserts the Phase-6 LMC auto-off posture) per the
  recompute-from-banked-artifacts law — `verdict_recompute.sh` banked.
- Decode smoke (256-tok solo / 2048-tok agg8, tps medians): ctrl 59.9/304.1;
  m8q 54.2/236.7 (0.78×); m4q 57.2/229.0 (0.75×); mkq 55.9/226.6 (0.74×).
  The remaining ~0.74–0.78× agg8 gap is the Triton split-dot structural
  deficit — the **arc7 MX-native kernel (Phase 8)** is the open line.
- Evidence: `results/2026-11-19-p647-v7a-attempt1/`,
  `results/2026-11-19-p647-v7a-attempt2-tfloor/`,
  `results/2026-11-19-p647-v7a-attempt3-bnsweep/`,
  `results/2026-11-19-p647-tf2-e2e/`, `results/2026-11-18-p647-b1-v5flip/`,
  `results/2026-11-14-p647-s1-acceptknee/`,
  `results/2026-11-18-p647-t1-attribution/`,
  `results/2026-11-19-p647-zc-fastcycle/`,
  `results/2026-11-19-p647-cert25zc-battery/`.

## rel/v0.30.0-b70-cert25zb — P6.47: MX KV-cache dtype lane, K2/K3 packed dequant (2026-11-13)

- `--kv-cache-dtype {mxfp4,mxfp8,mxk8v4}` on qwen3.8-27b-fp8 (dual B70, TP2):
  Triton MX store/decode primitives in `vllm_gaudi/xpu/patches/mx_kv/` +
  engine dispatch. Interim certified chain on this lane (never tagged, per
  the close-out release law): cert24 (store separate-strides fix — spec/eager
  text-corruption root cause), cert25z (v5 split-dot decoder default), cert25za
  (v6 GQA-batched split decoder; m8 32K/n1 ITL 173.3 → 95.8 ms).
- cert25zb content: **K2 packed-fp16 dequant + K3 e2m1 fast-unpack default-on**
  (`ARC_MXKV_K2=0` / `ARC_MXKV_K3=0` revert). K2: e4m3→fp16 exact + e8m0 pow2
  scale in fp16 — single rounding point unchanged, bit-identical d=0.0; m8
  kernel 5.94 → 4.87 ms @32K. K3: nibble→e4m3 byte via ~10 int ops riding K2's
  convert; m4 8.64 → 7.62, mkv4 8.62 → 7.62.
- **Kernel ladder CLOSED on all three formats** (r182/r183): m8 walk = 66 %
  dot+load floor + irreducible 1.62 ms f8→f16 hardware convert (Xe2 has no
  native fp8 dot; persistent-cache variant rejected — would surrender the
  capacity product); LUT rung and join/shift rung measured dead/wash.
- **r184 full §10 battery: CERTIFIED** (`results/2026-11-13-p647-cert25zb-
  certification/`). Qwen absolute gates 4/4 (ctrl/m8q/m4q/mkq). Headline:
  mxfp4 holds ctrl solo decode parity (60.5–62.9 vs 60.1–61.8 tps) at
  **1.81× KV capacity** (721,994 vs 398,363 tokens); mxk8v4 1.27×; mxfp8
  capacity parity. Gemma comparative PASS (REP-LOOP native baseline class,
  no new modes). g0 native bank byte-identical to cert25z — the bake touches
  nothing on the native path. The battery's single counted gate item (m4g
  erraudit ERROR=4) re-adjudicated to 0 real errors: external-client 404s
  against the gemma-served leg (banked evidence + redaction note).
- Evidence: `results/2026-11-11-p647-mxkv-research/`, `results/2026-11-11-
  p647-r147-mxkv-lega/`, `results/2026-11-12-p647-cert24-gate/`,
  `results/2026-11-12-p647-decode-perf-research/`, `results/2026-11-12-
  p647-mxkv-vstride-fix/`, `results/2026-11-13-p647-cert25zb-certification/`.

## rel/v0.30.0-b70-cert23 — P6.34/P6.35: graph-exec double-buffer (2026-11-10)

- cert22 engine + one patch module, `vllm_gaudi/xpu/patches/graph_exec_doublebuffer.py`:
  every XPU graph captured ×2 into the manager's shared pool, replays
  alternate execs — removes the torch-2.13 same-exec `XPUGraph.replay()`
  host block (p135i microbench: 13.96 ms same-graph vs 8–12 µs
  alternating). Replay max 24 → 0.37 ms; engine serial work 40.8 →
  12.7 ms/step; **E2E-neutral at every measured posture** (fp8-k3 94.5 vs
  94.3 tok/s on/off; mx4k5 121.0 vs 123.9) — a costless driver-level
  hygiene fix: +29 s boot, zero extra memory. Knob
  `VLLM_ARC_GRAPH_EXEC_DB` (default 1; `=0` kill-switch proven).
- The P6.35 decode gains are **posture** (serve-line choices on the same
  engine): spec k5 +41 % (115.2 tok/s); mxfp4-W4A16 + k5 = 123.9 tok/s
  (+52 %) with TTFT 3.98 s < the 4.55 s baseline — the recommended decode
  posture. mxfp8-W8A16 is a decode dud.
- P6.35-V full validation matrix (r136/r136b, 11 cells, both models, all
  online quants × spec depths, 0 tracebacks): qwen mx4-W4A16 k5 re-read
  **128.3 tok/s = +36 % vs the clean fp8-k3 base 94.5 (project best)**;
  gemma mx4-W4A16 **37.1 tok/s (+43 % vs mxfp8)**; gemma online fp8
  boots + serves (26.6, new capability); mxfp8 deprecated for decode;
  best TTFT fp8-k5 3.48 s. Rate accounting corrected (spec SSE streams
  multi-token chunks — numerator = max_tokens).
- Evidence: `results/2026-11-10-p635-telemetry/` (legs A–K + sweep +
  `cert23/` gate + `vmatrix/`).

## rel/v0.30.0-b70-cert22 — P6.33: skinny-M kernel family, banked OFF (2026-11-09)

- cert21 engine + the arc6 `vllm_xpu_kernels 0.1.14.1+arc6` wheel
  (three GEMV-regime M≤8 weight-only GEMM ops —
  `_xpu_C.skinny_fp8_gemm_w8a16` / `skinny_fp8_gemm_w8a16_mxfp8` /
  `skinny_fp4_gemm_w4a16`: TN weight streaming, register dequant, fp32
  accumulate, deterministic fixed-order split-K; plus W4A8 dispatch arms
  and the v0.1.17 Option-B backports #611/#645/#650/#600; sha256
  `484e06c1…`, ~352 MB — rig-only per the 100 MB artifact law) +
  `vllm_gaudi/xpu/patches/skinny_m.py` route behind `ARC_SKINNY_M`.
- Kernels correct (r126 GATE-1/2/3) and winning the eager kbench regime,
  but the r127 five-leg e2e battery **falsified the reroute**: under
  FULL_DECODE_ONLY XPU-graph replay stock oneDNN runs 420–680 GB/s
  device-side (r127f 50-call amortized probe; the motivating ~197 GB/s
  was an eager-launch host-rate artifact; the size-1 decode graph pads
  M→2), so gemma solo regressed −38 %/−42 % while every over-cap path sat
  on ref. r127c `ARC_SKINNY_M=off` reproduced the r124b ref exactly.
- **Route ships default OFF** (unset/off = stock routes = the certified
  default); serve behavior byte-identical to cert21 (r127g2: gemma
  27.7/192.9 exact, zero route markers). TC (joint-matrix) redesign is
  the open future lane behind the r127f gate.
- Content fork SHA `e2457389`; evidence `results/2026-11-08-p633-skinny-m/`.

## rel/v0.30.0-b70-cert21 — P6.31: online-MXFP8 W8A16 route (2026-11-08)

- cert20 engine + the arc5 `vllm_xpu_kernels 0.1.14.1+arc5` wheel
  (`_xpu_C.fp8_gemm_w8a16_mxfp8`: bf16 activations × f8 weights,
  group-32 e8m0 weight scales, zero per-call act quant; carries the
  oneDNN-refused `fp4_gemm_w4a8` probe op; sha256 `219268cf…`) +
  `vllm_gaudi/xpu/patches/mxfp8_w8a16.py` reroute behind `ARC_MXFP8_MODE`
  (unset/`w8a16` = route, default; `w8a8` = stock control).
- Same-image A/B (r124/r124b): **qwen 1.37–1.55× over stock W8A8 on
  every face** (U8k 3.61 s / U32k 17.07 s, 53.8–55.6 solo / 265.9 agg8
  tok/s, spec pos1 0.9804); **gemma 1.57–1.85×** (3.87 / 20.94 s,
  27.7 / 192.4) at `ARC_MAXLEN=40960` (the 8-bit-weights capacity law:
  ~29 GiB TP2 weights leave 5.31 GiB KV).
- Adjudication (pre-registered): checkpoint-fp8 stays the perf default;
  mxfp4-w4a16 stays the superior online lane; W4A8 (e4m3×f4) banked
  closed-negative (oneDNN refuses the joint dtype at primitive-create).
- r125 three-lane gate green (fp8 discriminator + w8a16 + w4a16 carry).
  Content fork SHA `c8fdf32a`; evidence
  `results/2026-11-08-p631-mxfp8-w8a16/`.

## rel/v0.30.0-b70-cert20 — P6.30: online-MXFP4 W4A16 route (2026-11-08)

- cert19 engine + the arc4 `vllm_xpu_kernels 0.1.14.1+arc4` wheel
  (`_xpu_C.fp4_gemm_w4a16`: bf16 activations × f4 weights, group-32
  e8m0 weight scales → oneDNN `jit:gemm` DPAS via weight decomposition;
  sha256 `c675f1a3…`) + `vllm_gaudi/xpu/patches/mxfp4_w4a16.py` reroute
  behind `ARC_MXFP4_MODE`.
- Root-caused the stock W4A4 penalty (r113→r120d): per-call activation
  quant ≈ GEMM cost at decode Ms, and the (f4,f4) joint dtype can never
  pass oneDNN gemmstone's JIT gate → `matmul:ref`, structurally. W4A16
  drops both (verbose-proven `jit:gemm`, numerics rel 1.66e-3).
- Same-image A/B (r120c, qwen): **U8k 3.66 s / U32k 17.12 s, 62.5–65.2
  solo / 301–311 agg8 tok/s — superior to online mxfp8 on every axis
  1.47–1.75×**, 1.74–1.87× TTFT over the W4A4 control, spec pos1 1.0000;
  gemma (r120g) 1.90–2.21× over W4A4. The v3.13 online-fp8 question
  closed mechanistically (group-scale handling inside `jit:gemm`); plain
  qwen fp8-online is an upstream interface gap (r120h traceback banked).
- Engineering laws banked: `_xpu_C` needs explicit submodule import
  (package import does not dlopen); ≤24 icpx jobs when a W14 window is
  live; pip validates wheel filenames; gemma legs need `ARC_LMC=0` +
  `ARC_RPC_TIMEOUT=1200` + dir `/models/gemma4-31b` (no dash).
- r121 gate green. Content fork SHA `a918bee9`; evidence
  `results/2026-11-08-p630-mxfp4-perf/`.

## rel/v0.30.0-b70-cert19 — P6.29: sliding-window FA2 route (2026-11-07)

- cert18 engine + `external_patches/vllm/patch_arc_xpu_fa2_slide_route.py`
  (`tools/cert19.Dockerfile`): sliding-window head-256 calls (gemma-4's
  50/60 local layers) dispatch to the `vllm_xpu_kernels` ESVD FA2 kernel
  windowed in the same triton unified-attention wrapper. `ARC_ATTN_FA2=0`
  disables both routes (this and cert18's).
- Microbench (r109a/r109a3): triton 0.147–0.158 s/call, k-INDEPENDENT vs
  FA2 windowed 0.006–0.009 s = **18–25× prefill, 11–15× decode**. The
  r109a4–a6 "ref misses" were a per-chunk-softmax bug in the TEST refs
  (both kernels correct).
- Image validation (r111): gemma faces 4.9 / 17.2 (qwen-parity, 1.016×
  of the 16.93 record) / 110.9 / 0.9 s; decode 28.4 solo / 195 agg8
  tok/s (+45 % / 2.64× over cert18); both markers live per rank; qwen
  discriminator in-band (3.83/17.58 s). Spec parity for gemma-4
  dispositioned closed: no MTP head in the checkpoint; ngram
  structurally refused by the upstream v1 spec path on pure-attention
  hybrids (r110/r111 banked) — decode posture stays `ARC_SPEC=0`.
- Content fork SHA `904a3de8`; evidence `results/2026-11-07-p629/`.

## rel/v0.30.0-b70-cert18 — P6.28: FA2 hd512 route (2026-11-07)

- cert17 engine + `external_patches/vllm/patch_arc_xpu_fa2_route.py` v3
  (`tools/cert18.Dockerfile`): full-attention head-512 calls (gemma-4's
  10 global layers) dispatch to the ESVD FA2 kernel in the triton
  unified-attention wrapper. `ARC_ATTN_FA2=0` escape hatch.
- r108ac/r108ad: 0.3197 s vs 10.81 s per k32k fp8-KV call = **34×**
  (k98k ~30×, decode 1.5 ms/call); the fp16-KV control refuted the
  earlier L2-bandwidth-wall reading — the triton kernel is slow per
  K-tile iteration; the engine shipped the fast kernel all along.
- Image validation (r108ae): gemma faces 2.2–16.3× faster (face32k
  283.4→41.5 s, face120k 2950.3→181.5 s), decode +6 %, qwen
  discriminator marker-0 in-band (3.77/17.49 s) — incumbent lane
  untouched. The v2 boot crash (warm-gate full-storage descale form) was
  root-caused and fixed in v3.
- Content fork SHA `3136adfe`; evidence
  `results/2026-11-06-p628-gemma4/phaseC/cert18_l1/`.

## rel/v0.30.0-b70-cert17 — P6.28: gemma-4 validation chain (2026-11-07)

- The cert11 engine + three build-kit fixes that made gemma-4-31B
  servable: cert12 `a964e047` (B70 prefill launch-config table in the
  triton unified-attention launcher + engine warmup gate), cert16
  `5d895fef` (warm-gate v4 — the triton cache-key int-softcap fix that
  closed the G2 long-prefill freeze layer 1), cert17 `e5e725b4` (lmcint
  kit hardening — KV-format detector BS floor 16 + the fail-loud
  `[ARC-P628-LMC-KVGATE]` two-head-size boot gate).
- G2 freeze closed in three layers (warm-gate cache key; ~31 s probe
  compile accepted; LMCache store wedge → KVGATE + `ARC_LMC=0` posture).
  Layer-2b: the face120k 300 s cliff was the stock execute-model RPC
  watchdog — `ARC_RPC_TIMEOUT=1200` joins the certified gemma posture.
- Both gemma lanes validated end-to-end (faces + decode + quality
  probes, erraudit 0/0); prefill root cause diagnosed at r108aa/r108ab
  (hd512 wall reading, later refined by r108ac — see cert18).
- Evidence: `results/2026-11-06-p628-gemma4/`.

## rel/v0.30.0-b70-cert11 — P6.26: MXFP4/quark lane (2026-11-06)

- cert10 engine + a two-override `ArcXpuPlatform` patch (`quark` in
  `supported_quantization` + `supports_mx() → True`, commit `7ea0f27b`) —
  the ONLY byte changes vs cert10 are `vllm_gaudi/xpu/platform.py` +pyc
  (r105b walk 294→294); the fp8 default posture is byte-identical,
  proven face-for-face same-day (r105t/r105t2, thermal hypothesis
  refuted with xpu-smi telemetry).
- Both pre-quantized MXFP4 checkpoints validated end-to-end under the
  full posture with the native `XPUMxFp4LinearKernel`; spec gates above
  the fp8 incumbent (0.9853/0.9951 vs 0.9258); decode penalty 1.21× /
  1.29× under the 2× trigger — mxfp4 = certified weight-constrained
  lane, fp8 stays the performance default.
- Tag `c987c2cd`; evidence `results/2026-11-06-p626-mxfp4/`.

## rel/v0.30.0-b70-cert10 — P6.24: oneCCL fp8-wire allreduce overlay (2026-11-05)

- cert9 engine (exhaustive `vllm_gaudi/` md5 walk: diff 0) + a two-file
  oneCCL 2022.0.0 same-version rebuild overlay with the e4m3-wire
  large-ring allreduce patch (u32-packed peer stores per the sector law,
  branchless converters, min-count threshold 2M elems). **Default OFF**;
  `CCL_SYCL_ALLREDUCE_FP8=1` opts in.
- r96 rebuild fidelity PASS (ABI/perf-identical); r97 gate **1.65×** at
  the dominant 76,677,120 B AR (7.801→4.731 ms); r98 task-level quality
  parity; r99 release gate — the opt-in beats cert9 on every p65 TTFT
  face (U8k −13 %, U64k −8.2 %, U32k −3.8 %, C32k −4.6 %); r100 closed
  every remaining AR door with wire-rate measurement (v4 = 82 % of the
  wire floor, final).
- Base fork SHA `aa2ee17d` (carried from cert9); evidence
  `results/2026-11-05-p624-fp8-ar/`.

## rel/v0.30.0-b70-cert9 — P6.20: prefill host-path (2026-11-04)

- cert8 engine + `vllm_gaudi/xpu/patches/step_trace.py` diagnostics (silent-off),
  **L3 off-thread LMCache store (default ON**, `arc-lmc-store` worker —
  device ops stay on the engine stream) and L6 dispatch-late. TTFT
  −0.74 s U32k / −1.64 s U64k / −0.08 s U8k; spec/identity faces
  byte-exact cert8. The r83 window trace closed the lane: U64k/U32k are
  device-compute-bound (~89 % of TTFT device-side; host path clean).
- Fork SHA `aa2ee17d`; evidence `results/2026-11-04-p620-prefill-opt/`.

## rel/v0.30.0-b70-cert8 — P6.19: TurboQuant spec-verify FIX (2026-11-04)

- The P6.18 TQ refusal lifted: the corruption reported under
  `turboquant_k8v4` was three stacked spec-verify defects — RC1 captured
  verify graphs baking the raw-KV flash fast-path, RC2 a replay-broken
  multi-row synthetic-decode dispatch (fix: **split-row dispatch**),
  RC3 the MQ-kernel draft targeting the wheel's never-used SoA ops tree
  (fix: `tq_mq_aos.py` re-port to the engine's AoS layout). Fix ships
  wheel-side as `vllm_gaudi/xpu/patches/tq_spec_fix.py`, default ON.
- All-dtype long-return gate: **zero garble on all four TQ presets AND
  the fp8 control** (the hooked module never imports on fp8). fp8 faces
  byte-family cert7 (KV pool 400,739; t0 300.65 / 84.53–84.57; spec
  pos1 0.9258). TQ lanes servable again with capacity multipliers
  1.98×–3.68× (k8v4 spec tps 54.4 solo / 236 agg8; MQ experimental mode
  284.8 agg8, +21 %).
- Fork SHA `e47739b0`; evidence `results/2026-11-04-p619-tqverify/`.

## rel/v0.30.0-b70-cert7 — P6.18: TurboQuant interim refusal (2026-11-03)

- The corruption report (k8v4 corrupt returns) reproduced and split into
  Class B (deterministic REP-LOOP attractors, all presets) and Class A
  (t0 warm-resume trajectory flips); p618c roundtest proved the SoA
  store→decode pair numerically exact on XPU, pinning the then-diagnosis
  to a 4-bit-class precision ceiling → interim fix = config-time refusal
  of every `turboquant_*` dtype. **Superseded next day by cert8** — the
  diagnosis was wrong, the refusal is lifted, and the dtype serves
  clean. Long-return gate + determinism-semantics law + reproducibility
  audit banked here.
- Fork SHA `5bf4192d`; evidence `results/2026-11-03-p618b-repro/`,
  `…-p618c-roundtest/`, `…-p618-cert7/`.

## rel/v0.30.0-b70-cert6 — P6.14: TurboQuant presets (2026-11-02)

- The TQ-aware store fix (`_arc_attn_pool_view` TQ branch first,
  kernel-block→page merge, uint8 KV_2LTD init) + all four presets
  validated per-preset: KV capacity 526k/757k/853k/975k tokens
  (2.01/2.89/3.25/3.72×), U32k/U64k TTFT −30…−35 % vs fp8, spec ≥
  target, integrity green. (The TQ spec-verify defects surfaced later —
  see cert7/cert8.)
- Fork SHA `986e97d6`; evidence `results/2026-11-02-p614-*/`.

## rel/v0.30.0-b70-cert5 — P6.13: sliced final-span store, default OFF (2026-11-01)

- `LMC_STORE_SLICE_TOKENS` (default OFF): the sliced final-span store —
  safety/regression faces GREEN, mechanism landed exactly
  (63232-class = 0; 38 = 2×19 windows; U64k TTFT −1.5…−3.5 s); the
  pre-registered ≤600 ms max-gap bar was mis-set and recorded as such —
  merged default-OFF, enabling profile experimental/uncertified.
- Fork SHA `3e268627`; evidence `results/2026-11-01-p65-cert5/`.

## rel/v0.30.0-b70-cert4 — P6.5: certified posture image (2026-11-10-31 era; 2026-10-31)

- The p65 stall-capture campaign + the candidate battery on the shipped
  image; the long-context serve profile (`--long-prefill-token-threshold
  2048` + LMC deferral pair) and the stall-lever menu that still
  document CONFIGURATION's optional postures.
- Evidence: `results/2026-10-31-p65-cert4/`, `…-p65-r48a-stall-capture/`.

## rel/v0.30.0-b70-cert3 / cert2 / cert — image-process milestones (2026-10-31 and earlier)

- cert3: the tag-built image process (manifest A/B + image-native 28/28)
  — `results/2026-10-31-p6-r47e-cert3/`.
- cert2: 0.5.5-era lmcache line — valid, older.
- cert: predates the r46u glue-alias fix — never build from it.

## Serve-layer and analysis phases (no cert — engine bytes unchanged)

- **P6.46 performance-testing context ladder (2026-11-11)**:
  a bank audit (r138/r139/r140) proved every scheduled rung was swept
  to its KV wall — 128K walls hit exactly on all 11 long-context
  cells (n2–n7 by quant), gemma main hit its shallow 8K/32K walls —
  but 64K was in NO concurrency or annex matrix: the gates hardcoded
  CTXS {1K, 8K, 32K, 128K} while the rung was feasible on all 11
  boots (walls n4–n14 from pools 288,972–959,909). The r138 SOLO
  gate did carry the full ladder — the six qwen 64K solo faces
  are the only cert23-era 64K data (older r29/r46-era 64K probes are
  pre-cert image/harness: 54.8 s vs 38–42 s TTFT — archived under the
  comparability law, never merged). The gm8x refusal banks the mxfp8
  long-context boundary (5.83 GiB KV needed > 5.3 available;
  engine-estimated max length 103,296 — 128K genuinely needs MXFP4
  weights). LANDED RULE: `docs/TESTING-arc.md` gains the standing
  **performance-testing context ladder** section — canonical rung
  ladder {1K, 8K, 32K, 64K, 128K} on every boot where `max_model_len`
  and the booted pool permit, wall sweep `n_max = pool // (ctx + 664)`
  at conc {1,2,3,4,8,wall} + the t0.0/t1.0 pair, KV_CAP banking, the
  solo/conc rung-set equality, the same-image/same-harness merge law,
  and the banked feasibility table; both gates now carry 65536
  (`tools/ar/r139_conc.sh`, `tools/ar/r140_gemma128k.sh`; gemma main
  stays 3-rung — maxlen 40960; long gemma boots go through r140). A
  64K fill leg is ~60 faces across the 11 reachable cells on the
  updated gates, and `p139_report.py` picks the faces up with no
  generator change (P6.45 ladder rows + P6.44 connect lines already
  render the empty slots). No rig work run — the rule fires when
  a leg is needed. Docs + gate scripts only; no engine bytes changed —
  cert23 stands.
- **P6.45 canonical rung rows in every context table (2026-11-11)**: extends
  the ladder law from the chart axes (P6.43/P6.44) to the TABLES: every
  context-row table now renders the full canonical rung ladder up to its
  highest measured context — an unmeasured rung (64K on every boot here)
  shows a `-` row instead of the table jumping 32K→128K. A single helper
  `_ctx_axis` (extracted from the queue table's proven `qxd` expansion,
  which the queue and efficiency builders now share) drives the row sets:
  `allctx` (per-user speed, TTFT, KV pool), the prefill table + series,
  and the solo detail sweep; the per-context concurrency-sweep section
  keeps its heading at an unscheduled rung with an explicit not-measured
  note (a table whose rows are concurrency levels cannot carry dash
  rows). The KV-pool capacity column still computes at 64K from the
  banked pool arithmetic (the table is the whole-pool bound; the
  measured-green column reads `-`), so the gemma mxfp4 64K row shows the
  real 1-session bound. The embedded METHODOLOGY copy in the generator
  is synced to the hand-edited tree file (the regen copy had gone stale
  at P6.44) and both now state the table-row law; future regens emit the
  current text byte-identically. Oracle diff vs P6.44 output: all 175
  charts byte-identical (no chart bytes touched), 7 report mds changed —
  the six qwen configs gain only the 64K concurrency-sweep stub (their
  tables already carried 64K solo values from the r138 bank), gemma
  mxfp4 gains the five dash rows (speed, TTFT, KV pool, prefill, solo
  detail) + stub; gemma fp8/mxfp8 (max measured 32K) and the TQ
  per-preset blocks correctly gain nothing — the axis law stops at the
  highest measured rung. Same law, no fabrication: a table cell and a
  chart marker alike exist only where something was measured or
  derivable. Generator + docs only; no engine bytes changed — cert23
  stands.
- **P6.44 measured points connect across empty rung slots (2026-11-11)**:
  completes the P6.43 ladder law with the line rule a full-chart read
  demands: every line now CONNECTS its measured points, drawn straight
  across a labeled empty rung slot (64K) — standard uneven-x line
  plotting, no marker ever at the unmeasured rung. P6.43's rung
  padding (`(rung, None)` injection) had every line BREAK at the empty
  slot, leaving measured 128K points isolated after 32K (visible on
  the gemma queue decomposition: the n2 stagger point 89.0 s sat
  detached). The padding is removed; the axis keeps the honest 5-rung
  ladder. The break survives only where a face RAN and failed
  (banked `n_fail > 0`) or a per-n KV_CAP wall ends a line —
  `_conc_ctx_series`, `_ctx_edge`, and the queue/eff/prefill/tq-solo
  builders now distinguish rung-never-scheduled (no point, line
  connects) from ran-but-failed (None, honest break); `_solo_fill_n1`/
  `_solo_fill_edge` additionally ADD the solo-measured rungs (qwen 64K
  single-request point) instead of only filling failed slots. Band
  shading follows the same rule: one polygon over the both-measured
  domain, each edge following its own measured points (qwen top edge
  keeps its 64K point, the loaded bottom edge bridges 32K→128K
  straight). METHODOLOGY states the connect law. Oracle diff vs
  P6.43 output: 113 charts byte-identical, 62 changed — every chart
  whose series cross the 64K slot (gemma mxfp4 15, gemma-family 2,
  qwen 44, tq 1); the max-32K charts are untouched. Point-attachment
  audit: 1296 markers, 1276 on their line, 20 isolated by data (single-
  point series — gemma n8@1K and n5@8K on fp8/mxfp8, mxfp4-k0 n5@128K —
  one measurement, nothing to connect); ink checkers still 0
  overlapping pairs across 1603 value labels and 313 band tags. A full
  64K-presence deep audit
  against the three banks confirms the reports render 64K exactly as
  measured: the six qwen configs carry complete solo 64K faces in the
  r138 bank (TTFT 38–42 s; decode derived by the harness loader, 75–94
  tok/s; ITL; prefill ~1.7K tok/s) and every solo-family chart, table
  row, solo-completed n1 line, single-request band edge, and
  all-configs qwen series shows them; no concurrency face exists at
  64K anywhere (qwen sweep skipped it; gemma never planned it; the
  r140 annex is 1K/8K/32K/128K; the tq preset cells have no solo
  bank), so loaded lines bridge and the queue/eff/aggregate rows read
  "-" — the two remaining isolated 128K markers (mxfp4-k0 speed/ttft)
  are the genuinely single-point n5@128K series. Generator only; no
  engine bytes changed — cert23 stands.

- **P6.43 canonical rung ladder + no-chord padding + gemma 128K completion
  (2026-11-11)**: every context axis now keeps the canonical rung ladder
  (1K, 8K, 32K, 64K, 128K) up to its highest measured x, centralized in the
  two plotters. (1) **Labeled empty 64K slot on gemma**: the gemma boots
  never measured 64K, so the 17 gemma charts that reach 128K previously
  jumped 32K→128K with no 64K position; they now render the full 5-rung
  ladder with an empty, still-labeled 64K slot. (2) **Rung padding
  enforces no-chord centrally**: `chart()`/`band_chart()` inject an
  explicit `(rung, None)` pair for every rung a series did not measure,
  so the existing run-splitting breaks the line at the empty slot — this
  also fixed a latent defect where 4 of 5 `tq_speed_ctx` series had been
  chording 32K→128K across the unmeasured 64K rung since P6.42 (invisible
  to the tick-only audit). (3) **Gemma 128K completion**: the solo detail
  table gains its 131072 row (annex-boot faces, t1.0 decode 26.9 tok/s;
  `r140` faces carry `None` fields, cells are now None-safe), and the
  annex boot's t1.0@128K face joins the temperature comparison (both bars
  at 128K: 28 vs 27 tok/s) with the exec-success counts updated. Queue
  and efficiency tables carry the 64K "-" row with a generalized empty-slot
  note; the annex intro's stale "not merged into the charts above" is now
  the merge provenance sentence. METHODOLOGY gains the canonical-ladder
  law. (4) **Band-tag de-collision**: the picture-capture validation pass
  exposed that all 26 TTFT charts drew the right-margin class-threshold
  tags (instant/responsive/noticeable/slow) at 1.9–6.3 px baseline gaps —
  the four bands compress under a 0–300 s axis. The new `_hline_tags`
  helper (shared by all three plotters) spreads the stack order-
  preservingly (11.5 px pitch, centred, clamped inside the plot) only
  when a collision exists; uncompressed sets keep the line-hugging
  position, so the other 149 charts are byte-identical. Oracle diff vs
  P6.42 output: 136 charts byte-identical, 39 changed (19 ladder-set +
  26 band-tag-set, 6 in both) — qwen/fp8/mxfp4 outputs outside those
  sets untouched. All 175 charts rasterized at 2x (Edge headless) and
  validated: vision checks on the ladder/chord/band-tag/bar fixes, plus
  exact-box checkers — 0 overlapping pairs across 1603 value labels,
  0 across 313 band tags, 0 tag-vs-tick.
  Generator only; no engine bytes changed — cert23 stands.

- **P6.42 no-jump full-ladder axes + gemma 128K annex merge (2026-11-11)**:
  closes the last x-axis defects found by a full 175-chart tick audit.
  (1) **Break, never chord**: a `None` inside a series (or at a band edge)
  now splits the polyline into contiguous measured runs — a line can no
  longer bridge an unmeasured context with a straight segment that
  implies data there. (2) **Empty slots instead of axis jumps**: derived
  metrics that are unmeasurable at a context (queue wait, efficiency at
  the solo-only 64K rung) render that rung as a labeled empty slot on
  the full ladder (`xdomain`), instead of dropping it and making the
  axis jump 32K→128K; rows absent from a table show "-". (3) **Gemma
  128K annex merge**: `gemma-4-31b-mxfp4.md` main tables and charts no
  longer stop at 32K — the 128K annex boot's faces merge into the main
  report's data layer (cross-boot equivalence already delta-table-proven
  in the annex section: same image, same quantization posture), so the
  exec summary, per-user speed/TTFT/aggregate charts, solo decode/TTFT/
  ITL charts, queue table, KV-pool table (128K row uses the annex boot's
  pool, footnoted), use-case bars, and the cross-model all-chart now all
  run 1K→128K, with a provenance sentence under the exec summary. The
  tq per-user speed line is completed to the full five-rung ladder the
  same way. Oracle diff vs P6.41 output: 115 charts byte-identical,
  60 changed, all in the intended families; 1,602 value labels,
  0 overlaps. No engine bytes changed; cert23 stands.
- **P6.41 linear x-axis + full measured prefill coverage (2026-11-11)**:
  every context-length line chart re-spaced from log2 to a **linear
  equal-slot axis** — one evenly spaced slot per measured context (no
  log compression, no value-proportional bunching), all middle labels
  kept, and the axis stops at the highest context actually measured.
  The qwen concurrency sweep skipped 64K (sweep = 1K/8K/32K/128K) while
  the solo faces measured it: the "1 request" line, its band edge, and
  the prefill table/chart are now completed from each configuration's
  solo faces (the same single-request measurement on the same certified
  image — cross-boot drift bounded near zero by the same-contexts delta
  tables), so the prefill chart spans the full measured 1K-128K with
  64K restored; loaded lines keep honest gaps and band shading is now
  drawn per contiguous measured run (never bridges an unmeasured
  context). 12 reports / 175 charts (unchanged counts); 1,581 value
  labels, 0 overlaps. No engine bytes changed; cert23 stands.
- **P6.40 presentation overhaul — context-length x-axis + range bands
  (2026-11-11)**: every line chart re-anchored so the x-axis measures
  **context length** and concurrency becomes the plotted series (the
  prior x = concurrency charts retired); per-user speed and TTFT gain
  millstone-style **Range band charts** (the measured envelope: solo
  edge vs heaviest tested load) with dashed quality-threshold guide
  lines on the use-case bars; every chart now ships a data-precise
  *Interpretation* paragraph and sits directly under its table in the
  same section. Near-duplicate reports eliminated:
  `gemma-4-31b-mxfp4-128k.md` merged into `gemma-4-31b-mxfp4.md` as a
  full 128K annex (same-contexts delta table proves both boots agree)
  and `gemma-4-31b-mxfp8-128k.md` into `gemma-4-31b-mxfp8.md` as the
  refused-131K control — 12 reports / 175 charts (was 14 / 108).
  Generator refactor (`p139_report.py`: label-placement extraction,
  `band_chart`, per-concurrency series builders) proven
  behavior-preserving by oracle diff — 41 untouched charts
  byte-identical; 1,545 point labels, 0 overlaps across all 175.
  No engine bytes changed; cert23 stands. Reanalysis of the banked
  P6.37/P6.39/P6.39c data, no new banks.
- **P6.39 concurrency reports + gemma 128K annex (2026-11-11)**: every
  per-config report gains the measured concurrency 1–8 series and the
  paired temperature 0.0/1.0 faces; all line-chart points carry value
  labels (staggered collision-free placement — 1,360 labels, 0 overlaps
  across 108 charts); the gemma MXFP4 128K annex (max_model_len 131072,
  KV pool 288,972 tokens: solo 28.4 tok/s @ 128K, TTFT 175.9 s,
  capacity 2 concurrent requests) with the mxfp8 131K boot refusal
  banking the 8-bit boundary; the TurboQuant KV presets and the gemma
  fp8 auto-KV wall (~13.3K ctx) measured. Engineered boundary find: the
  API server enforces **prompt_len + max_tokens ≤ max_model_len**
  (probe-banked verbatim) — gemma's sentencepiece round-trip inflates
  1.026x, so the harness now sizes server-side prompt budgets
  (ctx − max_tokens − 64). Docs tooling hardened: `validate_docs.py`
  (0 errors across 29 fork docs) and a two-pass `leak_sweep.sh`. No
  engine bytes changed; cert23 stands. Banks
  `results/2026-11-11-p637b-conc/` + `results/2026-11-11-r140-gemma128k/`.
- **P6.38 docs restructure (2026-11-11)**: current-state-only living docs
  + the two-tier history architecture — `CHANGELOG.md` as the pure
  changelog (the consolidated-history section removed), per-doc archives
  `docs/history/{STATUS,TESTING,MIGRATION,PERFORMANCE,CONFIGURATION}_HISTORY.md`
  (every outgoing table/narrative banked verbatim), and
  `docs/release_notes.md` as the upstream-style release index. Era
  labels (rNN leg IDs in prose, cert-era tags, phase prefixes) stripped
  from README + all living docs; two latent staleness bugs fixed
  (CONFIGURATION Step-1 docker image cert19→cert23; draft-sampling
  ARC_IMAGE example cert19→cert23) plus the envs.md currency bugs
  (`LMCACHE_MAX_LOCAL_CPU_SIZE` 100→16, host-var count 23→24 with
  `ARC_KVDTYPE`). No engine bytes changed; cert23 stands.
- **P6.37 close-out (2026-11-10/11)**: the per-config performance reports
  (`docs/reports/`), 64 GB-RAM host defaults (`--shm-size 16g`,
  `LMCACHE_MAX_LOCAL_CPU_SIZE=16`), the `ARC_KVDTYPE` knob + measured
  dtype boundaries, `docs/PATCHES-arc.md`. Bank
  `results/2026-11-10-p637-reports/`.
- **P6.36 prefill-window decomposition (2026-11-10)**: the prefill
  window is device drain (80 % of U32k = engine-core waits on chunk
  device completion); rank skew ZERO; every B discriminator negative;
  decode D2 ceiling +8–10 % → **no remaining lawful lever ≥ 10 %**,
  cert23 stands. `results/2026-11-10-p636-legA/`.
- **P6.34 joint-matrix skinny-kernel research (2026-11-09)**: the
  fragment-op serialization law + SLM-staging law banked; ladder
  numerics never certify — lane closed research-only.
  `results/2026-11-09-p634-jm-ladder/`.
- **P6.32 Xe2 FP8-nativeity verdict (2026-11-08)**: no native FP8 dot on
  Xe2 (counter-operand conversion only; B70 = BMG-G31, 256 XMX); the
  kernel-feasibility map + Option-B backport policy.
- **P6.27 MXFP8 AutoRound validation (2026-11-06)**: the intel-ai MXFP8
  checkpoint validated zero-change on cert11 (native
  `XPUMxFp8LinearKernel`, quantized MTP drafter, spec 0.9626/0.9174) —
  a config-driven model route, no cert. `results/2026-11-06-p627-mxfp8/`.
- **P6.25 overlap-door audit (2026-11-06)**: cross-stream AR∥GEMM
  co-tenancy closed MEASURED (overlap slower than serial at every k on
  both wires; the device time-slices AR and GEMM) — every prefill door
  now measured-closed. `results/2026-11-06-p625-overlap-door/`.
- **P6.23/P6.24b/P6.24d/P6.24e doc + patch audits (2026-11-05/06)**:
  docs-currency audit, P6.24 patch audit, STATUS-ledger move,
  best-performance-postures consolidation.
- **P6.21/P6.22 device-compute lanes (2026-11-05)**: ar_quant donor
  (−4…−9 %, unadopted), FA headroom ladder (stock at 25 % of peak but
  every patch route falsified), ESIMD dense-FA v2 (0.33× stock, ceiling
  ~0.83× — under bar), TP2 one-shot allreduce (stock ring 2.06× faster
  than the one-shot ceiling) — all closed NEGATIVE.
  `results/2026-11-05-p621*/`, `…-p622-ar-lane/`.
- **P6.15 dtype/stall probes + collapse mechanism (2026-11-02/03)**:
  bystander-stall taxonomy + MNBT Pareto; the t1.0-xhigh
  sampled-collapse mechanism pinned; 12-face master matrix.
- **P6.17 prob-lane certification (2026-11-03)**: the certified line is
  `ARC_SPEC_METHOD=probabilistic` (serve-script default); every record
  face re-measured on that lane; the P6.16 opt-in hook became the
  default. `results/2026-11-03-p617a-probcert/` (+p616 lineage).
- **P6.16 draft-sampling posture (2026-11-03)**: the probabilistic
  serve hook measured (t1.0 agg +29 % fp8 … +91 % 3bit) — merged
  serve-layer. `results/2026-11-03-p616*/`.
- **P6.1–P6.13 (2026-10-30 … 2026-11-01)**: external-hit-rate,
  0.5.6+arc1 lmcache gates, p65 stall capture + cert4, p66 prefill
  anatomy (device-bound, MNBT-16384 not adopted), p67 compile REVAL
  rejected, p70 cert4-native comprehensive re-measurement + 4 h soak,
  p71 P2P transport proven clean, p73 END-stall analysis + the sliced
  store. Evidence per `results/` phase dirs.
- **P0–P5 (2026-10-27 … 2026-10-30)**: venv ground truth, platform +
  first serve, spec/graph defect fixes, cache lane (connector, hybrid
  state, elide/memo, tail-split), certification battery + certified
  image + 12-cell matrix, env/doc/lint audits + 8 h soak + the r46t
  real-world campaign (k3 recommended). Evidence per `results/` phase
  dirs.
