# VERDICT — the mxfp4 lane (3/3 of the qwen4 per-lane LMC matrix): the mechanical chain's strongest GREEN of the matrix, one honest gate red

**Lane `mxfp4_272_17408` — HONEST RED, `GATE_FAIL=1` — 2026-12-16T01:39:14Z →
02:49:20Z (70 min), the W14 restore green on the second attempt at
03:11:00Z. The single red: `R430_C_MTPACC: FAIL (REP-INFLATED)` — the
r423-class covariate, acceptance read on a REPETITIVE output is never
recovery evidence. Everything mechanical is GREEN — the strongest chain
of the four lanes.**

The third lane of the r430 per-lane LMC matrix (fp8_e4m3 = r429's banked
GREEN; mxfp8 = the re-leg GREEN; mxk8v4 = the engine RED, runs 1+2, the
device-hang disposition open). mxfp4 is SYMMETRIC like mxfp8 (272 B slot =
K 136 | V 136) — the asymmetric-row class that kills mxk8v4's LMC path
does not reach it.

## THE MECHANICAL CHAIN — FULLY GREEN, the strongest of the matrix

- **FM2 — the STORE seam byte-true**: x1170 store transfers, every one on
  the full route + readback form, **1170 fully clean** (layers/views/reg/
  slice/frozen all 11/11, empty fails), 0 concurrent-writer class, every
  transfer NON-VACUOUS (nz=1 x1170), ZERO null-block labels — the stored
  object rows == the pool rows on every TRUE readback. (mxfp8's green leg
  carried 690; this leg's deeper churn probe nearly doubles it.)
- **FM3 — the LOAD fidelity**: x22 load transfers, ALL byte-true per layer
  (the registered view + the independent slices 11/11), every one
  non-vacuous, zero null-block labels — the written pool rows == the
  source bytes on every TRUE readback.
- **THE CONTENT ROUND TRIP IS IDENTITY**: every loaded row HIT a row this
  worker stored — **25344 of 25344** over 22 load events, zero misses,
  zero offset misses, zero all-zero hits of zero all-zero rows stored.
- **THE LINEAGE IS IDENTITY**: every hit CARRIED by an ARMED pass-1 store
  event (p1 == hits; the armed store indices == the store-line window at
  both bounds) — no loaded row came from a store outside the probe's own
  pass 1.
- **THE KVTAG LADDER fully green**: 8240/8240 keys tagged, 0 untagged, 0
  lost, ops 1634 conserved (store 1288 + lookup 220 + retrieve 126), hits
  178, hitsum 504, the CAP ladder 30/56/966/546, judged=1, and **rt=1 —
  THE BYTE ROUND TRIP PROVEN**, the corruption the whole ladder exists to
  catch ABSENT.
- **BOOT-INV triad at 272 B** ([fmreg] announces x2, both TP ranks exactly
  once, zero announce failures — metadata row == pool-view row ==
  mx_layout.slot_bytes); MXREC the QSA packed-row construction record x2
  (format=mxfp4 slot_bytes=272 page_bytes=17408); F2REC the running
  image's own mx_layout deriving 272.
- **The r421 walk** source=handoff, fa_gidx=7 (the lane's own geometry —
  the index is page-size-ordered, never pinned; cross-checked EQUAL to the
  hybrid sibling's), idx_layers=11, exactly once in the EngineCore.
- The four offline proof preflights GREEN (PROBEPROOF 42/0 + RTPROOF
  33/0 + MXPROOF 52/0 + TAGPROOF 53/0); the chunk windows EXACT (pass-1
  30/30, pre 10, cross=SKIP the legitimate r426 class); KHEALTH
  kernel_fault_lines=0; **zero tracebacks anywhere** (leg + all serve
  mirrors).

## THE SINGLE RED — MTPACC REP-INFLATED, and what it sits on

The gate's own text: *"acceptance read on a REPETITIVE output: a draft
trivially predicts a repeated token, so the rate is never a recovery"*
(rep_guard len_p1=2443 len_p2=3144 p1_dom=0.0352 p1_zr=0.1379
p2_dom=0.0146 p2_zr=0.0830 class=REPETITION; the pass ratio itself
class=RECOVERED, 1.0105). The cross-read the gate names: the round-trip
IDENTITY moves the hunt past the store.

The churn pair this sits on — the RECORDED covariate (never a gate leg):

- p1 (native KV): class=coherent, answer=1400, stated=1400.
- p2 (LMC-armed): class=REPETITION, answer=1399, stated=1400 — the pair
  contract line reads BROKEN.

**The localization is the lane's own documented quality class, not an LMC
defect**: `mx_layout.py`'s quality-doctrine note records the P6.47 gate
run1 finding — *"mxfp4's 4-bit K degrades long-return under churn, essay
REP-LOOP post-transition, code/multi hash drift"* — exactly this corpus's
shape (a long manifest-count return under churn). The same-wheel mxfp8
comparison is the A/B: mxfp8's LMC-armed p2 was coherent-exact (1400/1400,
contract HELD, cause=-) where mxfp4's p2 drifted — the divergence is
LOCALIZED to the lane's 4-bit-K read quality at the loaded positions, the
class the lane's own research phase banked before the store machinery ever
ran. The mechanical chain's exoneration is complete (identity + lineage +
the kvtag byte round trip): the bytes stored and retrieved are IDENTICAL;
what diverged is what the model generates while reading through them.

**THE ROBUST CONTRACT HELD** (`R430_BAT_CONTRACT_OK` — HELD-KNOWN): over
the full battery population the loaded side's answers are
1399/1399/1400/1400/1400 — the answer term a MAJORITY (1400, three of
five; two arms finish=stop at grade 2), no isolation conviction, no real
loaded-side rate enrichment, the loaded side not inferior. The battery
population is the arbiter the single-pair covariate cannot be.

## THE W14 CLOSE-OUT

Attempt 1 (02:49:21Z): the r425 stall fast-fail — `W14_BOOT_STALL 03:02:18Z
(posture log silent 426s > 420s -- hung, not slow)` — the designed
one-retry class. Attempt 2 green: settle 241 s (the bcs-reset guard), serve
launched 03:06:30Z, `W14_HEALTH_OK 03:10:53Z` (identity qwen3.8-flashnext
+ one real generation `W14_GEN_OK text=" Helsinki, which is also the
country's" finish=length`), `W14_KERNEL_EVENTS n=0`, `W14_FINAL rc=0`.
**The outage 01:40:33Z → 03:10:53Z = 5420 s = 90 min 20 s** (the leg's own
battery is the long phase). The rig left on the W14 incumbent.

## THE BANK + HYGIENE

The as-run tools banked with exact provenance: the runner
`r430_lmc_matrix_p74t.sh` md5 `3e9db35a...` — the fixround2 emit,
cross-checked LIVE against the rig's launched copy (exact match, the
salvage + fixround chain proven over the mxk8v4 banks); the ship
`r430_ship_lmc_matrix.sh` md5 `29fc4390...` from the tracked emit (the
rig's ship copy deleted at its close-out). **Born redaction BEFORE the
first commit**: 166 main-LAN rig-form bytes + 161 request-source pool-form
bytes across exactly ELEVEN files
(`bat/win/{L4,L5,LS4,LS5,N5,R2L}.log`, `chunkwin/pre.log`,
`closeout/.../serve_posture_before.log`, `serveC_afterbat.log`,
`serveC_final.log`, `serve_live_tail.log`) — byte-exact perl; the
post-pass sweep reads ZERO real addresses (the masked forms
`<rig-addr>` / `10.100.8.<client>` only), zero other private classes;
the 51 CR bytes of the as-captured W14 posture form preserved untouched;
`results/REDACTION-2026-12-16-p77-r430-mxfp4.md` the scope + method +
closeout-convention note. The transport tgz deleted BOTH SIDES after the
extracted trees proven complete (53-entry legdir + the 18-file closeout
tree + the two as-run tools).

## THE MATRIX AFTER THIS LANE

| Lane | Verdict | The record |
|---|---|---|
| fp8_e4m3 | GREEN (r429) | banked, never re-run |
| mxfp8 | GREEN (the re-leg) | rep=CLEAN, p2 coherent-exact |
| mxk8v4 | engine RED ×2 | the device-hang disposition OPEN (the pageable-H2D candidate; the A/B design banked) |
| mxfp4 | honest RED, GATE_FAIL=1 | the mechanical chain the matrix's strongest (1170 stores, IDENTITY 25344/25344, kvtag rt=1); the single red the MTPACC REPETITION covariate over the lane's documented 4-bit-K quality class |

## THE DISPOSITION (law 6)

- **The mxfp4 lane's LMC machinery is PROVEN**: store/load byte-true,
  round-trip IDENTITY, lineage IDENTITY, the kvtag ladder's byte round
  trip GREEN. The lane upgrades from perf-posture to
  PROVEN-GREEN-WITH-LMC on the mechanical chain.
- **The MTP-recovery claim is UNCERTIFIABLE on this corpus** (rep-inflated
  acceptance over the lane's documented 4-bit-K long-return degradation)
  — an honest gate red, no defect, no fix named. The quality class is the
  KV dtype's own record (P6.47), and the fp8-KV posture remains the
  certified default for quality-sensitive serving (the r370-established
  champion posture — unchanged by this leg).
- **No engine change**: zero tracebacks, zero kernel events, KHEALTH
  clean — nothing to disposition on the engine side.

## NEXT

r431 the NEW gemma LMC leg (the r396 per-group assembly's first live test —
the CAP ladder overlay, the heterogeneous-align fold the first watched
seat), then the mxk8v4 engine-side A/B round (the store-path pageable H2D
candidate: the inline-store A/B, the pinned-memory A/B, the pre-allocated
slot-mapping buffer — the named-kernel law). fp8_e4m3 = r429's banked
GREEN never re-run. p74t remains a WORKING CANDIDATE, UNGATED — law 11,
the WIDENED all-models precondition stands.
