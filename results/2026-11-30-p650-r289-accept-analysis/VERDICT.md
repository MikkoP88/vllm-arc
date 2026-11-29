# VERDICT — P6.50 r289: the phase-4 analysis leg (MTP acceptance x KV-K precision) — bank-mined, zero rig time

**Leg**: the owner arc's phase (C), analysis-first as directed ("pool-vs-
acceptance tradeoff, then implementation"). Bank-mined from the r287
completion bank (50 face JSONs: 5 lanes x 5 rungs x cold+warm) + the
r238 counter-mined acceptance bank — zero rig time (the r236/r238
precedent; r288 holds the rig). Extraction: `r289_mine.py` (banked
here), output `surface.txt`. Launched while r288 (the gemma conc
battery) runs.

## 1. The extraction law

`acceptance (tok/step) = max_tokens / n_stream_chunks` — every SSE
chunk carries one engine step's emitted tokens (MTP k3). Validated
against the r287 VERDICT's own banked readings: the steady 3.87-3.90
values reproduce exactly; kvm4's called-out 3.53 at 32K reproduces.
Decode = 600/(total-ttft); steps/s = chunks/(total-ttft); n_max =
pool/(ctx+664) (the r288 group() clamp). Pools from the banked
serve.log engine echoes (one per boot; the r287 posture.txt carries no
pool line — the P139_R287 supplement precedent).

## 2. THE HEADLINE FINDING — single-face acceptance is CONTENT-DETERMINED; the r287 phase-4 paragraph's 32K reading is not attributable

The warm twins give every face a same-prompt repeat. Acceptance at
temperature 0 is a property of the face's own (prompt, lane) pair:

* **q43 @1K: 2.80 cold / 2.82 warm** — a -28% outlier that REPEATS
  byte-stable on the identical prompt. Content drives huge, stable
  acceptance differences across faces (per-tag crc32 seeds = every
  face's prompt differs).
* **kvm4 @32K: 3.53 cold -> 3.82 warm** — the dip does NOT repeat on
  its own prompt: a transient of that cold face, not a lane property
  (its decode likewise: 60.5 cold -> 65.5 warm).
* **kvmk @32K: 3.47 cold / 3.47 warm** — a dip that DOES repeat, on
  kvmk's own DIFFERENT prompt (and kvmk @1K 3.57 repeats too).
* **kvm8: flat 3.73-3.87 everywhere, cold = warm on every rung.**

Read together: the "32K acceptance dip" follows the FACE (its prompt +
transient), not the KV bytes — kvm4 and kvmk both carry e2m1 V and
their 32K faces behave oppositely under repeat, while kvm8's steady
prompt never dips. With ONE prompt per lane per rung there is no
causal handle on KV-precision from this battery. The cross-face
content spread (2.80-3.92) dwarfs the KV-precision effect size
(~6%, below).

**Two corrections to the r287 VERDICT's phase-4 paragraph** (banked
bytes stand; this bank is the correction of record per the bank law):

1. "the e2m1-K acceptance cost shows at 32K (~9%, matching the
   acceptance-K-precision law)" — NOT attributable on this evidence:
   kvmk (e4m3 K) dips identically at 32K, and kvm4's own dip does not
   survive its same-prompt repeat. The 32K value is face variance,
   not a K-precision measurement.
2. "V-precision stays free for acceptance at every rung (kvmk ~=
   kvm8)" — false at 32K/1K on the bank's own bytes (3.47 vs 3.87;
   3.57 vs 3.75). The V-free claim's honest scope is the counter-mined
   evidence (r238, below); the e2e single faces neither confirm nor
   refine it.

## 3. Reconciliation with the acceptance-K-precision law (the law STANDS)

The law's causal base is r238 (`results/2026-11-24-p647-r238-n8-
accept-mining/`): counter-mined acceptance (accepted_tokens/drafts)
over n8/16K/MT=128 saturated traffic, ~300 drafts per lane, same
traffic pattern per lane:

| lane | K / V | acc/step | /ctrl | pos0 | pos1 | pos2 |
|---|---|---|---|---|---|---|
| ctrl | fp8 / fp8 | 2.306 | 1.000 | 0.810 | 0.765 | 0.732 |
| m4q | e2m1 / e2m1 | 2.170 | 0.941 | 0.833 | 0.701 | 0.636 |
| mkq | e4m3 / e2m1 | 2.399 | 1.040 | 0.841 | 0.791 | 0.767 |
| m8q | e4m3 / e4m3 | 2.430 | 1.053 | 0.899 | 0.846 | 0.685 |

K-cost: m4q -5.9% vs ctrl (-11% vs m8q). V-free: mkq vs m8q differ in
V only: -1.2%. That evidence stands and is the only causal source.
The r287 e2e adds: at STEADY rungs (8K/64K/128K) all three MX lanes
sit in the same 3.87-3.92 band — the e2e acceptance cost of e2m1 KV
at k3 is inside noise at steady rungs, consistent with the law.

## 4. The pool-vs-acceptance surface (the owner's tradeoff question)

Per-user decode and capacity, warm-stable values (surface.txt carries
both passes):

| lane | pool (tok) | decode @1K/8K/32K/64K/128K (tok/s) | n_max @32K/64K/128K |
|---|---|---|---|
| qf3 (fp8 KV, LMC on) | 398,363 | 93.8 / 93.0 / 91.4 / 85.4 / 74.4 | 11 / 6 / 3 |
| kvm4 (e2m1 K+V) | 721,994 | 89.5 / 80.3 / 65.5w / 54.9 / 40.6 | 21 / 10 / 5 |
| kvmk (e4m3 K + e2m1 V) | 504,832 | 82.6 / 78.1 / 55.8 / 48.3 / 35.0 | 15 / 7 / 3 |
| kvm8 (e4m3 K+V) | 386,484 | 86.3 / 76.9 / 59.7 / 45.7 / 31.7 | 11 / 5 / 2 |

**Within the MX menu, kvm4 dominates every measured operating point**:
per-user decode leads kvm8 at every steady rung (+8-28%; the 32K warm
65.5 vs 59.7) AND the pool is +87% vs kvm8 (n_max 21 vs 11 at 32K) —
the e2m1 byte savings buy more steps/s than the counter-measured
acceptance cost (~6%) takes, at every rung banked. The hybrid
mxk8v4 — the owner's "K at fp8 + V at e2m1 = the lever" — is
**dominated at every measured point**: its acceptance edge (+9.9% vs
m4q per r238) is smaller than its decode cost vs kvm4 (-3% at 1K to
-14% at 64K) and it sits -30% below kvm4's pool. No banked operating
point favors it. (kvmk vs kvm8 is mixed — it loses at 1K/32K and
wins at 8K/64K/128K — but both are below kvm4 everywhere.)

**Across the whole dtype menu**: the qf3-vs-kvm4 choice is the
decode-vs-capacity fork the KV report already presents (qf3 wins
per-user decode at every rung; kvm4 wins pool x1.8 and the LMCache-free
MX posture) — a deployment-shape decision, unchanged by this analysis.
The hybrid buys no point on either side of that fork.

## 5. The verdict for the implementation leg

The phase-4 implementation AS SPECIFIED (promote the hybrid
mxk8v4 as the lever) is **not justified by the banked surface** — the
lever lifts nothing measurable at any banked operating point. The
honest continuation, in order:

1. **ONE decisive fast-cycle probe (needs the rig; after r288)**:
   counter-based acceptance A/B on the SAME prompt across the three KV
   lanes at 32K (the hinted rung), n1 + n8, k3 — the r238 method
   (metrics counters, ~300 drafts/lane) applied at the rung where the
   e2e faces hinted a dip. This settles whether any context-dependent
   V/K effect exists at 32K that the 16K/n8 mining missed. <=30
   min/cycle per the owner's fast-cycle budget.
2. If the probe reads clean (expected): **phase 4 closes** — mxfp4 KV
   (e2m1 K+V) is the dominant MX KV lane for the target at every
   measured operating point; the hybrid is dominated; the arc proceeds
   to phase 5 (W4A8 activation).
3. If the probe shows a real V-cost at 32K: the hybrid gains a real
   case at that rung and the implementation leg proceeds as specified.
4. Named open question (not blocking): k4/k5 acceptance — the r38
   banked +6.7% k5 decode lever; all acceptance evidence to date is
   k3. The target ships MTP k4-class drafting; a same-prompt k3-vs-k4
   counter A/B rides the probe boot if cheap.

## 6. Bank integrity

4 files: VERDICT.md, r289_mine.py, surface.txt, SHA256SUMS. No rig
artifacts (bank-mined; the source banks are r287 (immutable, 292
files + SHA256SUMS) and r238 (immutable)). No host addresses (local
analysis). leak_sweep clean at bank time (all three passes).

## 7. Leg numbering note

r289 = this analysis leg (chronological; bank-mining legs take
r-numbers per the r238 precedent). The qwen conc battery (the r288
gemma half's sibling, PR #232's prose called it "the next battery
(r289)") is **r290** — PR #232's header text predates this leg taking
the number; the r290 header carries this note.
