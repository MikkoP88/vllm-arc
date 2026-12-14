# r426 — THE ORACLE-STABILITY ROUND: THE ORACLE CONVICTED NONDETERMINISTIC AT THE SOURCE (CELL F, THE LMC-OFF CONTROL — THE SAME GREEDY REQUEST ANSWERED 1001 THEN 1400 ON THE SAME BOOT, F0's COMPLETION BYTE-IDENTICAL TO CELL C's P1, TOKENS AND TEXT), THE ROBUST MAJORITY 1400 ON EVERY POPULATION, THE CHUNK-PLAN ANSWER (N STORED = THE CHUNK SIZE, T==N OVER 708, THE PASS-1 WINDOW EXACT, THE LOAD BOUNDARY 11 PAGES) — AND ONE HONEST FAIL: THE LOADED SIDE CARRIED TWO DEGENERATE COMPLETIONS WHERE THE NATIVE SIDE CARRIED NONE — AN HONEST RED, GATE_FAIL=1 (R426_ORACLE_VERDICT RED 2026-12-14T01:08:27Z)

The leg the r425 NEXT defined: the native-oracle control legs + the
robust-answer battery — the answer term a MAJORITY over coherent
completions, never a single native read — plus the adapter
chunk-accounting question (11 slabs per tier for a 14,931-token prompt)
and the trap-grep additions from the r425 W14 post-mortem
(ENGINE_SETTLE | BOOT_STALL | KERNEL_EVENTS | ATTEMPT). The lane's
model `qwen4-35b-a3b-fp8` at the cell-A posture (ARC_SPEC=3, kv=fp8_e4m3,
idx=fp8, ARC_LMC=1), the champion KV posture unchanged throughout (the
r370-established fp8 main-KV + the r372-established fp8 idx; no env
change, no engine bytes changed). Image `vllm-arc:v0.30.0-b70-p74t`
(the r422 working candidate @ p74t_fork_sha fad813da; the installed kit
re-proven in-image at preflight — R426_MANIFEST_OK — the fixed adapter
49f4d10b + the r421 wheel hook 83b4baa1 + the platform 6dc9ad4b + the
r418 detector 56383217 + the r418 transfer shadow 6c4dd9f4 + the HMA
connector 8348b5bb), the probe overlay riding the container-layer bind,
ZERO serve delta, the r386 serve script verified in place @ c02fa7a2.

THE FIRST-CALL SHIP/LAUNCH RECORD: the ship GREEN on its first call
(R426_SHIP_MD5_OK — five files, every pin verified on both sides: the
overlay 7efb846e + the r416 control eb7a5415 + the r420 proof c79136a8 +
the rt proof 069a8539 + the runner 431d86cc, the restored pin), the
launch its own separate ssh call (the ssh-ship-race law: ship and
launch never one command), LAUNCH_CALL_DONE with empty stderr, and
R426_LMC_BEGIN 00:02:24Z on the first poll — THE FIRST SINGLE-PASS LEG
OF THE P7 LANE SINCE r423: no attempt-1/attempt-2 record, both boots
(cell C, cell F) first-attempt, the battery ran to its verdict in one
pass. Both offline proofs green on the leg's first preflight run
(R420_PROBEPROOF_OK checks=42 fails=0 + R424_RTPROOF_OK checks=33
fails=0).

## THE ONE HONEST FAIL — R426_BAT_CONTRACT: BROKEN-DEGENERATE (deg_n=0 / deg_l=2)

The robust contract: the KNOWN answer (1400 — the manifest indices run
0..1399) must hold on BOTH sides, the answer term the MAJORITY over
coherent completions, and the DEGENERATE count must not be a loaded-side
monopoly. The gate honestly stayed RED:

- `battery_verdict contract=BROKEN-DEGENERATE why=deg_n=0_deg_l=2
  parsed_n=10 parsed_l=11 nat_det=NONDET nat_fd=1 ld_det=NONDET
  ld_fd=1 x_det=NONDET x_fd=1 known_n=9 known_l=8 maj_n=1400
  maj_l=1400 deg_n=0 deg_l=2 cap_n=3 cap_l=6 sigbad=0`.

- THE TWO LOADED DEGENERATES: **L4** (greedy-loaded, finish=length
  ct=1024, cls=repetition dom=0.01 zr=0.0647 — the repetition class by
  the zr leg) and **LS2** (sampled-loaded, finish=length ct=1024,
  cls=repetition dom=0.2008 zr=0.0205 — a digit-salad tail). Every
  other loaded record coherent; the natives carried ZERO degenerates in
  their whole 10-record greedy population.

- THE HONEST CROSS-READ, recorded not gated: degenerates are NOT a
  loaded-side monopoly across the whole leg — cell F's **FS3** (a
  SAMPLED NATIVE) went degenerate (999…9, dom=0.238 zr=0.042), and
  FS1's capped coherent tail read answer=140 stated=140. The
  loaded-vs-native degenerate RATES (2-of-11 vs 0-of-10 greedy, +1
  sampled native in 9) are a small-population comparison — the
  resolution battery (larger populations, the r427 round) is the fix,
  and the contract gate stays RED until the loaded-greedy L4 class is
  either isolated (an LMCache-loaded artifact) or shown to fire on the
  native side at the same rate (an engine sampling class).

- THE RECORDED COVARIATES (never gates): nat_det / ld_det / x_det all
  NONDET fd=1 — the greedy natives P1 N1 N2 N3 diverge token-for-token
  from the FIRST token among themselves; the loaded records likewise;
  cross likewise. R426_BAT_NATIVE_DET / R426_BAT_LOADED_DET RECORDED.

## THE ORACLE INSTABILITY, PROVEN AT THE SOURCE — CELL F, THE LMC-OFF CONTROL

The r425 verdict convicted the ORACLE — "THE ORACLE ITSELF IS THE
UNSTABLE TERM" — on the evidence of a single native read. This leg
built the control the conviction demanded: **cell F**, the same model +
posture with `ARC_LMC=0` and NO probe overlay — LMCache entirely OFF,
the plain engine, the same 14,931-token manifest prompt, the same
greedy request sent TWICE on the same boot (F0, F0b) plus a cold
recompute (F1) and six sampled natives (FS1–FS6):

- **warm=NONDET/22** — the same greedy request, the same boot, LMCache
  OFF: F0 answered **1001** (ct=383, finish=stop), F0b answered
  **1400** (ct=387, finish=stop), the two completions diverging at token
  22. The instability survives the removal of every LMCache byte: it is
  the engine's own nondeterminism.

- **F0's completion is BYTE-IDENTICAL to cell C's P1** —
  ids_md5=136a65fbc913 AND text_md5=2fa1e600775a36a4f1050d2926bb516a,
  both banks equal. The r425/r426 P1 1001 read is not an LMCache
  artifact and not noise: the engine's 1001 sample path is
  BIT-REPRODUCIBLE across boots, lanes, and the LMC-off control.

- **salt=NONDET/1** (F0 vs the cold recompute F1=1400, diverging at the
  first token), **xboot=NONDET/1** (cell C's greedy natives vs cell F's,
  an early fd that is the BOOT's, not the load's), and
  **cellc_greedy=NONDET/1** (cell C's own greedy natives P1 N1 N2 N3
  diverge among themselves at token 1).

- **THE ROBUST ANSWER STABLE AT 1400 ON EVERY POPULATION**: the natives
  maj=1400 voters=10 (9 known-answer records; P1's 1001 the single
  minority, and L2 the loaded-greedy twin of that same minority read);
  the loaded maj=1400 voters=8; cell F majority=1400 voters=8;
  cellc_maj=1400. The r425 fix is PROVEN: a majority term over coherent
  completions answers 1400 on every side, and the single-read answer
  term (the r423/r424/r425 A_CHURNSCORE instability) is retired.

- `f_verdict parsed=9 expected=9 degenerate=1 greedy_degenerate=0
  capped=2 nan=0 known=6 majority=1400 voters=8 cellc_maj=1400
  warm=NONDET wfd=22 salt=NONDET sfd=1 xboot=NONDET xbfd=1
  cellc_det=NONDET cellc_fd=1` — R426_F_RECORD; and
  `cellF_lmcoff: connector_lines=0 stored_lines=0 load_events=0
  mx_lines=0 after_reads=1` — every term ZERO under ARC_LMC=0, the
  control honest (R426_F_LMCOFF_OK, R426_F_BOOT / R426_F_POSTURE /
  R426_F_SKIN / R426_F_HOOK / R426_F_QUIET / R426_F_NATIVE all green).

## THE CHUNK-PLAN ANSWER — N STORED = THE CHUNK SIZE

The adapter chunk-accounting question (the r425 NEXT): 11 slabs per
tier for a 14,931-token prompt. THE ANSWER: the Stored line's N is the
CHUNK SIZE the chunk plan assigns, and T==N on every line — the
"total" is the chunk's own total, never the request's:

- **THE T==N LAW, PROVEN THROUGH A GNU grep BRE BACK-REFERENCE**
  (`Stored \([0-9][0-9]*\) out of total \1 tokens`): the
  back-reference count == the plain Stored count == the python pairwise
  count over all three serve logs — 472 (serveC_final) / 708
  (serveC_afterbat) / 0 (serveF, the LMC-off control carrying no store
  lines at all). Every Stored line on this leg has T==N.

- **THE PASS-1 WINDOW EXACT** — `chunk_census P1WIN stored=20 loads=0 …
  w0=idx{8064:1,4608:1,1152:2}|attn{8064:1,4608:1,1152:2}|mam{1152:2}`:
  the reader's own chunk plan, page size P=1152, batch budget B=8192,
  the k-set [11] — twelve whole prompt pages (13,824) + a partial page
  (1,107 tokens, 45 free slots); the first prefill batch B//P = 7 pages
  = **8064**; the prefix cut stands the last whole page alone =
  **4608 + 1152**; one decode-driven chunk (free=45 <= ct=383) =
  **1152**; the size sum 8064+4608+1152+1152 = **14976 =
  (14931//1152 + 1) x 1152**, per worker, x2 workers = the 20 lines.
  `chunk_gate pre=EXACT win=EXACT pre_stored=10 win_stored=20
  stores1=30 s1eq=1` — the 10 pre-churn warm stores + the 20 window
  stores == the banked `churn_pass1_store_lines=30` (R426_A_P1WINDOW_OK).

- **THE LOADED WINDOWS** read `idx{13824:1,1152:1}` — the whole pages +
  ONE page (the prefix served from the store), the natives the cold
  shape `{8064, 4608, 1152, 1152}`; the Σ-14976 law holds per window.

- **THE LOAD BOUNDARY** — `chunk_load loads=2 ks=11 loadbad=0 cls=EXACT
  allowed=[11]`: every fired load event carries attn == idx ==
  12672 = **11 pages x 1152** (R426_A_CHUNKLOAD_OK), the deepest
  boundary at which the probe's chunk plan banks a mamba object — the
  joint lookup's own answer. R426_A_LOADEQ_OK (idx == attn on every
  load event), R426_A_CHURNLOAD_OK (the retrieval fired x2, the workers
  surviving the r394e death site), R426_A_LOADVACUITY_OK (ZERO loads
  through the native phase).

- **THE WARM-TRIGGER ACCOUNTING CLOSED** — `warm_trigger before the
  battery stores_now=472`: the afterbat file's 708 Stored lines = 472
  before the first battery mark + 236 == the sum of the 19 battery
  windows' stored counts (the P1/P2 windows sit before the first mark,
  inside the warm count); per-worker parity 354/354; ZERO lagged spans
  escaped the flush into a measured window.

## THE CELL-C CENSUS CARRIED GREEN (the r425 record re-held)

fm2 714/714 clean non-vacuous, ZERO null-block labels,
concurrent_writer=0; fm3 22/22 clean and non-vacuous; FMREG x2 at the
TRUE strides (6,893,568 / 512 / 256 / 1), UNREGISTERED quiet (shadow
fallbacks=0, readback gaps=0); the r421 slot-plan fix holding
(hook_4 wrap_4 walk_1 walk_enginecore_1 — the scheduler-role walk
through the handoff exactly once on the EngineCore; hybrid_ok=3,
idx11=3); the INSTANCE seat x3 (module=0, pending=0); **MTP
class=RECOVERED** — p1 native 240-of-426 rate 0.5634 vs p2 loaded
239-of-456 rate 0.5241, ratio 0.9303, on CLEAN outputs (rep_guard
class=CLEAN p1_dom=0.0152 p1_zr=0.5050 p2_dom=0.0158 p2_zr=0.5239 —
the coherent-guard discriminator live, the acceptance honestly
NOT inflated); **rt_census store=714_of_714_fm2 load=22_of_22_fm3
rows=25344 hit=25344 miss=0 zero_hit=0 lineage=IDENTITY** — every
loaded row a row this worker stored, non-vacuous at every level, every
hit carried by an ARMED pass-1 store event; the churn clock byte-equal
the prior banks (pool 316,888, target 396,110, cumulative 402,566, 30
store events); KVF/FORM/XFER 2/2/2, SEEDDROP 0; EXTHR recorded as the
engine cumulative only (4 nonzero lifetime lines, all 2.9% — never cost
evidence). The STORES1 temporal->content law re-held. The
r426_hypotheses ledger: slot_plan=FIXED, round_trip=IDENTITY (SCOPE the
armed TWO_HS attention tier only — the hunt moves to the idx/mamba
tiers + the consumer side, the r409b set), mtp_acceptance=
RECOVERED-CLEAN, identity_contract=OPEN (the honest BROKEN-DEGENERATE
cross-read).

## THE BANK-TIME TWO-READER RECOUNT — RECOUNT_OK terms=347 fails=0

Four modules (the small-files law): the driver + `r426_recount_cells`
(154 terms) + `r426_recount_battery` (114) + `r426_recount_chunk`
(79). Reader A = REAL grep -c with the pattern bytes through a PATTERN
FILE; Reader B = independent python re-derivation (the page-arithmetic
twin for the chunk plan); the embedded readers (chunk_read, the oracle
reader, rep_guard, mtp_class, the churn classifier) extracted from the
AS-RUN runner bytes and EXECUTED VERBATIM — each reproducing its banked
line byte-identically; the as-run identity SIX files pinned THREE ways
(the rig close-out record == the bank as_run copy == the tracked tree;
the ship tool's own RUNNER_MD5 pin == the as-run runner). THE NEW
READER LAWS this leg's own drafting defects forced, each caught by the
recount's own oracle PRE-GREEN and encoded:

- **THE DRIVE-COLON LAW** — chunk_read parses argv by splitting on "="
  then ":": an absolute Windows path's `C:` splits it. Verbatim
  re-execution runs over BANK-RELATIVE paths with cwd at the bank root.

- **THE BARE-CR LINE LAW** — the serve logs carry 221 bare-CR progress
  bytes: a universal-newline reader counts +216 phantom lines; every
  line-number twin reads the BYTES (LF == the line as wc -l reads it).

- **THE CLASS-PREFIX CAPTURE LAW** — the runner's
  `grep -o "class=[A-Z]*$"` captures WITH the `class=` prefix (the
  verdict reads `_mtp=class=RECOVERED`), while `RTLG_CLS=${RTLG#lineage=}`
  is STRIPPED: a verdict-term re-composer must read which form the
  runner used, never assume one.

- **THE LINE-HEAD WORD-BOUNDARY LAW** — `rt_lineage` is also the head
  of `rt_lineage_lo` / `_hi`: a prefix search returns the first, and
  the $-anchored term then misses; the line fetch takes the head
  followed by a NON-WORD char.

- THE VERDICT-LINE COMPOSITION over all 41 census terms (the RED
  template with the timestamp substituted) == the banked verdict line,
  byte-identical, its own first-diff diagnostic carrying the census-key
  reading (`zero_hit`, never `zhit`). The two text forms asserted both
  ways (the raw repr body vs the decoded text: len 988/1076, metrics
  0.0152/0.5050 vs 0.0095/0.5172, both CLEAN). The single-composition
  needle law and the heredoc backslash law (never backslashes in a
  heredoc-authored script — the Write tool only) held throughout. The
  lint round (UP031 x3 + E501 x3) fixed with OUTPUT BYTES IDENTICAL —
  the re-run `cmp` proof against the pre-fix recount.txt.

## THE W14 CLOSE-OUT — THE r425-HARDENED RESTORE, CLEAN ON ITS FIRST ATTEMPT

Stopped 00:03:16Z for the leg's own port. The trap fired at close-out:
W14_ATTEMPT 1 01:08:28Z, GPU_MEM_BEFORE_BOOT 43 MiB both cards,
**W14_ENGINE_SETTLE 01:12:29Z since_restart=241s** — the r425 guard
(no boot inside 240 s of the restart; memory-free is not quiescence —
the bcs-reset class) held with one second to spare, W14_KERNEL_EVENTS
n=0 (no xe resets / coredumps / wedged lines new during this restore),
W14_SERVE_LAUNCHED 01:12:29Z, W14_HEALTH_OK 01:17:12Z on identity
qwen3.8-flashnext, one real generation (W14_GEN_OK), W14_FINAL rc=0,
W14_RESTORE rc=0 01:17:18Z. THE OUTAGE 4,436 s = 73 min 56 s — the
shortest of the lane since r423; the hardened recipe worked exactly
as designed: one attempt, the settle observed, the kernel window
banked clean (evidence dir `closeout/w14_restore_20261214_010827`,
byte-identical to the rig's own). NO oom, NO kernel faults; the foreign
containers untouched; the arc container killed at close-out; the rig
left on the W14 incumbent.

## HYGIENE

Born redaction NINE banked files, two address classes, byte-exact perl
BEFORE the bank's first commit under the sweep's full rfc1918 pattern:
`<rig-addr>` 432 byte occurrences across 8 files (the engine's
DP-group leader banner `mq_connect_ip` line) + `<rig-addr2>` 434
across 8 (the APIServer access-log request-source form), the heaviest
member the trap restore's own posture capture
(`closeout/w14_restore_20261214_010827/serve_posture_before.log`, 365 /
364); the SSH-client class did not occur this leg. The note:
`results/REDACTION-2026-12-14-p77-r426.md`. The re-sweep zero matches.

## THE r425 LANDING STAGE LOG (a commit cannot carry the record of its own merge)

PR #413 -> squash 2160702a MERGED 2026-12-13T18:26:40Z, subject-only
ZERO trailers (verified), pushed to BOTH remotes, branch deleted
everywhere, the gated landing's own gates GREEN 3/3 — landed through
`tools/ar/r422_land_gated.py` (the six-stage gated landing, law 9 made
mechanical).

## POSTURE + THE STANDING PRECONDITION

The champion posture unchanged throughout (the r370-established fp8
main-KV + the r372-established fp8 idx). p74t remains a WORKING
CANDIDATE, UNGATED — law 11, the WIDENED all-models precondition
stands: no cert cut until every certified model's lanes are ALL GREEN
on the candidate image, enumerated by name.

## NEXT — r427

THE DEGENERATE-RATE RESOLUTION BATTERY (larger populations on both
sides — the loaded-greedy L4 repetition class isolated or shown to fire
natively at the same rate; the FS3 sampled-native class in the
population) + the r409b consumer-side hunt (the idx / mamba tiers'
content mapping, the lookup key lineage, the attention-side row
selection — the round-trip IDENTITY holds at the armed TWO_HS attention
tier only) -> the frozen-snapshot compare -> the EXTHR
window-accounting capture point + the MIX1 CPU-LRU class -> the
per-lane LMC matrix (fp8 / mxfp8 / mxfp4 / mxk8v4) -> the dense
qwen3.8 churn-cell load proof -> the NEW gemma LMC leg -> the
multimodal + compile-lane rungs -> P7.8 the faces battery (the
pre-upgrade baseline) -> P8.0-P8.6 the v0.33.0 base upgrade -> P7.8b
the professionalization sweep -> P7.9 cert (the WIDENED all-models
precondition, ON THE UPGRADED BASE) -> P7.10 the docs-currency final
phase (the LAST phase).
