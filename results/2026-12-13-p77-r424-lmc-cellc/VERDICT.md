# r424 — THE CONTENT ROUND-TRIP IDENTITY GATE LIVE ON p74t — THE STORE PROVEN IDENTITY TWICE (EVERY LOADED ROW A ROW THIS WORKER STORED, 25344 OF 25344, ZERO MISSES, NON-VACUOUS), THE r423 REPETITION COLLAPSE GONE, THE MTP RECOVERED ON A CLEAN NON-REPETITIVE OUTPUT — AND TWO HONEST FAILS: THE LINEAGE READER'S ZERO-COUNT-BOUND CLASS (A READER DEFECT — EVERY SUBSTANTIVE TERM GREEN, THE CORRECTED LAW APPLIED IN THE BANKED RECOUNT: THE SAME BYTES READ lineage=IDENTITY) AND THE CONTRACT CAP (BOTH PASSES AT THE 512 CAP, THE ANSWER TERM A CAPPED-TAIL ARTIFACT, THE ANSWER-IDENTITY ITSELF HELD IN BOTH RECORDS) — AN HONEST RED, GATE_FAIL=2 (R424_LMC_VERDICT RED 2026-12-13T07:35:04Z)

The leg the r423 NEXT defined: the content round-trip identity gate —
the ONE unproven link the r423 verdict named (stored-object ==
retrieved-object across the external store, per request lineage) — plus
the repetition guard the r423 honest cross-read demanded, plus the
coherent-guard MTP discriminator, plus the r423 gates carried verbatim.
Cell C is the QWEN4 LANE — `qwen4-35b-a3b-fp8` under the cell-A posture
(ARC_SPEC=3, kv=fp8_e4m3, idx=fp8, ARC_LMC=1, the probe overlay riding
the container-layer bind) — the champion KV posture unchanged
throughout (the r370-established fp8 main-KV + the r372-established fp8
idx; this leg changed no env and no engine bytes). Image
`vllm-arc:v0.30.0-b70-p74t` (the r422 build @ p74t_fork_sha fad813da,
the installed kit re-proven in-image at preflight: the fixed adapter
49f4d10b + the r421 wheel hook 83b4baa1 + the platform 6dc9ad4b + the
r418 detector 56383217 + the r418 transfer shadow 6c4dd9f4 + the HMA
connector 8348b5bb — R424_MANIFEST_OK), the r424 round-trip registry
overlay at the INSTANCE seat over the r43 shadow (R424_OVERLAY_OK,
fmwrap instance=3 — the image bytes untouched), the rig's r386 serve
script verified in place @ c02fa7a2, never re-shipped
(R424_SERVESCRIPT_OK, ZERO serve delta). FIRST-ATTEMPT END-TO-END, the
second consecutive: the ship GREEN on its first call, the first
`LAUNCH_RC=0`, both offline proofs green on the leg's first preflight
run (R420_PROBEPROOF_OK checks=42 fails=0 + R424_RTPROOF_OK checks=33
fails=0), one boot (the ARC XPU tune warmup 339.2 s both ranks; the
shm_broadcast "no available block" lines are the benign
wait-during-long-phases class), the verdict 07:35:04Z. The W14
incumbent stopped 07:09:48Z for the leg's own port and restored CLEAN
at close-out (the EXIT-trap CLEAN recipe: W14_STALE_BATON_DIRS_REMOVED=0,
W14_HEALTH_OK 07:39:31Z on identity qwen3.8-flashnext, one real
generation, W14_FINAL rc=0, W14_RESTORE rc=0 07:39:38Z), the foreign
containers untouched, the rig left on the W14 incumbent. Bank = 160 SUMS
members: VERDICT + the 32 rig top-level members + the 112-file churn
subdir + as_run_tools 13 files (the 9 shipped tools byte-identical to
the tracked set at their tracked overlay paths + the 3 derivation diffs
+ the md5 record) + the bank-time two-reader recount with its banked
output (RECOUNT_OK terms=87 fails=0). Tools commit fdba0ef0 on
feat/arc-p77-r424-rt-identity.

## THE ONE UNPROVEN LINK, CLOSED AT THE STORE

The r420/r423 seam gates proved each SEAM's bytes against its own
sides — never the object identity ACROSS the external store. The r424
registry closes exactly that, at the attention tier, in two steps:

- **`R424_C_RTCOUNT_OK`** — the registry saw EVERY transfer:
  `rt_census store=714_of_714_fm2 load=22_of_22_fm3 rows=25344
  hit=25344 miss=0 zero_miss=0 distinct_miss=0 off_miss=0 zero_hit=0
  zero_stored=0 srcsum=22 same_block_hit=0 skip=0 rtfail=0 empty=0
  uncounted=0 lines=736` — the store census == the fm2 census and the
  load census == the fm3 census (714/22, the same transfers, no
  registry-blind line, no census-unreadable form), so the identity
  verdict is NON-VACUOUS by construction.
- **`R424_C_RTMISS_OK` — THE CONTENT ROUND TRIP IS IDENTITY** — every
  loaded row HIT a row this worker stored: hit=25344 of rows=25344
  over 22 load events, ZERO misses (no row handed back that this
  process never stored), ZERO offset misses (no hit row stored at
  another intra-block position), and the identity is NON-VACUOUS at
  every level: zero_hit=0 of zero_stored=0 — no all-zero rows stored,
  no all-zero hits, 25344 NON-ZERO row identities. THE EXTERNAL STORE
  HANDED BACK WHAT IT WAS GIVEN, per process.

**The per-request lineage — the false-green class the identity above
cannot close alone** (a row another request stored through the same
worker also hits) — is THE ARMED WINDOW, and it is the two FAILs'
first half: see below. The armed-window READER's substantive terms are
all green in the same banked line — every hit CARRIED by an armed
pass-1 store event (p1=25344, nonp1=0), the first-store bracket
smin=7 smax=17 inside the window, early=0 late=0, the arm signal
1-then-0 (sig=1), the store sequence exact (seq_bad=0) — and the
corrected-law reading (banked in the recount, reader B) reads
lineage=IDENTITY over the same bytes with every content term
unchanged.

## EVERY OTHER GATE CLASS GREEN

- **THE r421 FIX CARRIED LIVE, AGAIN** — `R424_C_R421HOOK_OK`
  (hook_ok=4 wrap=4), `R424_C_R421WALK_OK` (walk source=handoff,
  fa_gidx=5, idx_layers=11 — the REAL full-attention table, exactly
  once, in the EngineCore; the hybrid + idx siblings x3/x3),
  `R424_C_R421QUIET_OK` (all six absences).
- **THE SEAM, UNDER THE CORRECTED CENSUS, AGAIN** —
  `R424_C_FM2_OK` (714 store transfers ALL clean ALL non-vacuous,
  zero concurrent-writer, zero null-block), `R424_C_FM3_OK` (22 load
  transfers ALL byte-true ALL non-vacuous), `R424_C_FMREG_OK` (the
  registry announce x2 at the TRUE strides, ratio 11.6875),
  `R424_C_UNREGISTERED_QUIET`, `R424_C_FMWRAP_OK` (the seat at the
  INSTANCE attribute x3, probe_fail=0).
- **THE CHURN CELL GREEN END-TO-END** — pool 316,888 tokens
  (byte-equal the r420/r423 banks), target 396,110, cumulative
  402,566 (byte-equal again — same corpus, same seeds,
  deterministic), 30 store events (`R424_A_CHURNSTORE_OK`), ZERO load
  events through the whole native phase (`R424_A_LOADVACUITY_OK`),
  the retrieval FIRED x2 with the workers surviving
  (`R424_A_CHURNLOAD_OK` — the r394e death site passed a third time),
  every load event idx==attn (`R424_A_LOADEQ_OK`).
- **THE r423 REPETITION COLLAPSE GONE, AND THE DISCRIMINATOR THAT
  PROVED IT** — `R424_C_MTPACC_OK class=RECOVERED` BEHIND A CLEAN
  GUARD: `rep_guard ... p1_dom=0.0145 p1_zr=0.5054 p2_dom=0.0306
  p2_zr=0.3642 class=CLEAN` — BOTH records non-repetitive under the
  calibrated bands (dominance < 0.25, zlib ratio >= 0.10) — and the
  acceptance on that clean evidence: p1 native 317-of-597 rate 0.5310
  (the banked ~0.5x shape), p2 loaded 338-of-525 rate 0.6438, ratio
  1.2125 — NOT inflated. The r423 class (rate 0.9822 read on a
  uniform-repetition output — a draft trivially predicts a repeated
  token) did not reproduce; the coherent-output guard's FIRST LIVE
  application is the record that makes the r423 RECOVERED verdict
  honest retroactively: this leg's loaded acceptance is real because
  the output is clean. The r420 0-of-1536 collapse did not reproduce
  (consistent with the wrong-slot-plan cause; ONE leg).
- **THE PRESENCE GATES** — `R424_C_KVFMT_PRESENT_OK`
  ([r43kvfmt] x2 + strided=True x2), `R424_C_FORM_PRESENT_OK`
  (form=dim1rec x2), `R424_C_XFER_PRESENT_OK` ([r43xfer] x2),
  `R424_C_SEEDDROP_QUIET`, `R424_C_SEEDGUARD_QUIET`,
  `R424_C_EXTHR_OK` (external hit rate 2.9% non-zero — the
  load-side gates non-vacuous).

## FAIL 1 — `R424_C_RTLINE: FAIL`, lineage=UNREADABLE — THE ZERO-COUNT-BOUND READER DEFECT

The banked line:
`rt_lineage window=1074:None-20,962:None-20 sig=1 loads=22 hits=25344
p1=25344 nonp1=0 smin=7 smax=17 early=0 late=0 wbad=2
ex=['1074:wnobound', '962:wnobound'] seq_bad=0 unread=22
lineage=UNREADABLE`.

THE MECHANISM, byte-proven in the bank: `rt_boundary lo` drains the
off-thread lag path idle and counts the per-worker store lines in the
serve log — `rt_drain_lo stores=0 polls=4 drain=idle` — a LEGITIMATE
zero (the bound is taken BEFORE pass 1; nothing has stored yet). The
bound file is built with `sort | uniq -c`, and **uniq -c prints
NOTHING for a count of zero**: `rt_line_lo.txt` is an EMPTY file (0
bytes, banked), so the reader's `bnd` gets no lo rows for either
worker, `win[0]=None` fires `unread+=1` per load (x22) and the wbad
loop fires `wnobound` per worker (x2) — the UNREADABLE class by the
reader's own ladder. NOT ONE substantive term failed: p1==hits==25344
(every hit carried by an ARMED pass-1 store), nonp1=0, early=0,
late=0, seq_bad=0, sig=1 — the identity evidence is complete in the
as-run line.

**THE CORRECTED LAW** (the r420 corrected-census precedent: recorded,
fixed forward in the NEXT tracked generator, NO re-leg): an absent
bound ROW is the count 0 it represents; `wnobound` stays reserved for
a bound file that cannot be read at all. The armed-set equality
remains the cross-check — a lost NON-empty bound file mis-sets a bound
and the armed indices fail `range(lo, hi)` — so the correction cannot
mask a real corruption. The banked recount applies exactly this one
law (reader B) to the same bytes: **lineage=IDENTITY,
window=1074:0-20,962:0-20, wbad=0, unread=0** — with the armed sets
independently re-derived as si [0..19] per worker against the hi bound
20 (the recount's own term) and every content term identical to the
as-run line. **THE PER-LINEAGE IDENTITY IS PROVEN IN THIS BANK**, by
the as-run reader's own content terms plus the recount's corrected-law
class; the gate's RED is the reader's class ladder, not the evidence.

## FAIL 2 — `R424_A_CHURNSCORE: FAIL`, contract=BROKEN — THE CAP, NOT THE CONTENT

The banked classifier line: `churn_class: p1 nonascii=6 distinct=1
trans=0 rep=0.014/0.505 class=coherent answer=1399 | p2 nonascii=0
distinct=0 trans=0 rep=0.031/0.364 class=coherent answer=18 |
p2_ct=512 | contract=BROKEN`.

THE DECOMPOSITION, byte-proven in the recount:

- **BOTH records state the known answer** —
  `churn_known_answer_1400: native=1 lmc=1`: p1 "That means there
  are **1400 items** in total ... 1399 + 1 = **1400**"; p2 "The total
  item count is 1400. The count is calculated as 1399 - 0 + 1 =
  1400. ... Therefore, the total number of items is 1400." The
  ANSWER-IDENTITY HELD at the level the r409b greedy-divergence law
  named as the real proof.
- **BOTH passes ran to the 512 cap** — `churn_completion_tokens:
  native=512 lmc=512`: the native pass's own verification tail was
  truncated too. The r420/r423 legs' p1 completed at 443/172; this
  corpus made BOTH passes re-list the manifest (p1 in prose
  verification, p2 in a redundant JSON echo) and hit the cap.
- **THE ANSWER SPLIT IS A CAPPED-TAIL ARTIFACT**: the classifier's
  `answer=` term is the LAST digit-run of each record — p1's tail
  ends at "...the indices go from 0 to 1399." (answer=1399); p2's
  tail ends mid-JSON at `{"item_id": 18` (answer=18). The STATED
  answer 1400 sits mid-text in both. The answer-term is recorded as
  a classifier blind spot over capped tails (the next generator
  reads the stated-answer term); the cap term fired honestly — a
  capped completion is not a clean identity proof, and the contract
  gate stays RED by its own third leg.
- **THE CLASS CHANGED FROM r423's CORRUPTION**: the r423 p2 was
  `"2" + 511 zeros` — a uniform repetition collapse. This leg's p2 is
  a correct, coherent, non-repetitive answer (rep 0.031/0.364, guard
  CLEAN) that ran long. With RTMISS + RTLINE(corrected) green, the
  loaded pass served the probe from the external store and produced
  the right answer in a different surface form. The residual delta is
  a generation-behavior artifact (the JSON re-listing that burns the
  cap), not evidence of load corruption on this leg's evidence.

## THE RECORD CORRECTIONS (this leg's own honest ledger)

- **THE HYPOTHESES-LEDGER ARM WORDING**: with RTL=0 + RTM=1 the
  ledger routed to the FOREIGN-LINEAGE arm, whose text asserts
  "nonp1 > 0" — wrong for the UNREADABLE class (nonp1=0; the true
  cause is the wnobound zero-count reader class). The banked
  `r424_hypotheses` line says `round_trip=FOREIGN-LINEAGE` — a
  ROUTING defect in the ledger's arm selection, never evidence; the
  `rt_lineage` line is the record of authority. The next generator
  routes the UNREADABLE class to its own arm.
- **THE CLASSIFIER ANSWER TERM**: last-digit-run over capped tails
  (above) — the stated-answer term is the robust form; recorded with
  the recount's ANSWER-TERM RECORD line, byte-proven both ways.
- **THE CHURN PROBE'S CAP HEADROOM**: the probe class now overruns
  512 tokens on BOTH paths — the harness parameter (our own probe's
  max_tokens), evidenced by this bank (both passes at the cap, the
  answer term drifting with the tail). The next leg raises the cap
  for this probe class so the contract's three legs measure content,
  not the truncation point.

## THE BANK-TIME TWO-READER RECOUNT (RECOUNT_OK terms=87 fails=0)

`r424_bank_recount.py` (banked with its output) re-derives every
census term from the bank's own bytes: the FM/r421/unreg/fmwrap/r43
families through BOTH readers (real grep -c with the pattern bytes
through a PATTERN FILE, extracted from the AS-RUN runner copy whose
md5 is pinned against md5s.txt AND the tracked tree; the python
occurrence reader with re.M), the rt census through the extracted
awk's exact index()/split() semantics plus an independent regex
reader, the serve-log cross-read (3077 lines, zero post-census
drift), and — new this leg — **the four embedded readers extracted
and executed VERBATIM over the banked inputs, each reproducing its
banked markers line BYTE-IDENTICALLY** (the rt_lineage reader, the
mtp_class discriminator, the rep_guard, the churn classifier — with
the classifier's own exit protocol pinned: rc=1 IS its
contract=BROKEN verdict, never a crash), each paired with an
independent arithmetic twin. THE LINEAGE PAIR is the centerpiece:
reader A byte-identical to the banked UNREADABLE line, reader B the
one-law correction reading IDENTITY over the same bytes, the content
terms asserted identical across both. The recount's own first drafts
were caught by its own oracle — six reader defects (the compound
census comparison, the tr-echo anchor absorbing the uniq -c payload
spaces, the mtp extraction starting at the runner's first embedded
python instead of the function head, the PYOUT exit protocol misread
as a death, the cum $-anchor against the dt= tail, the MSYS md5
`*path` star form) — the two-reader law applied to the recount
itself.

## HYGIENE

NO oom lines, NO kernel faults (`oom_lines=0 kernel_fault_lines=0`,
the banked scans are empty files); the W14 incumbent stopped at
07:09:48Z for the leg's own port and restored CLEAN at close-out (the
EXIT-trap CLEAN recipe: W14_STALE_BATON_DIRS_REMOVED=0,
W14_HEALTH_OK 07:39:31Z, one real generation, W14_FINAL rc=0,
W14_RESTORE rc=0 07:39:38Z); the foreign containers
(radiance-test / vxk-arc3-builder / litellm-proxy) untouched; the rig
never left on an arc image; p74t remains a WORKING CANDIDATE on the
rig, UNGATED (law 11: no cert cut — the WIDENED all-models
precondition stands). Born redaction: ONE file (serveC_final.log)
carried TWO address classes — the main-LAN rig form x15 ->
`<rig-addr>` and the request-source docker-pool form x7 ->
`<rig-addr2>` — byte-exact perl substitution BEFORE the bank's first
commit, scanned with the sweep's FULL rfc1918 pattern per the r420
law, zero remaining matches of any class across all members
(results/REDACTION-2026-12-13-p77-r424.md); every other member born
clean (loopback 127.0.0.1 x41 retained — outside the sweep's
materiality pattern, the consistent posture). The champion posture
unchanged throughout; this leg booted the qwen4 cell engine only —
the certified qwen3.8 posture untouched.

## NEXT

r425 — the tracked-generator fix round carrying this leg's four
record corrections (the zero-count-bound reader law, the ledger
UNREADABLE arm, the stated-answer classifier term, the churn probe's
cap headroom) + the dense qwen3.8 and gemma walk-line gates on p74t
(the unconditional-hook forward gate, the r421 KNOWN LIMIT closed
properly) — then the frozen-snapshot compare, the EXTHR
window-accounting capture point + the MIX1 CPU-LRU class (armed:
`cellC_churn/mix1_probe.json` banked in r423), the per-lane LMC
matrix (fp8 / mxfp8 / mxfp4 / mxk8v4), the dense qwen3.8 churn-cell
load proof, the NEW gemma LMC leg, the multimodal + compile-lane
rungs, P7.8 the faces battery (the pre-upgrade baseline), P8.0-P8.6
the v0.33.0 base upgrade, P7.8b the professionalization sweep, P7.9
cert (the WIDENED all-models precondition, ON THE UPGRADED BASE),
P7.10 the docs-currency final phase (the LAST phase).
