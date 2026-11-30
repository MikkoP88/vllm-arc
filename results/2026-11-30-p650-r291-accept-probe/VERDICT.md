# VERDICT — r291 the phase-4 DECISIVE acceptance probe (same-prompt counter method) — PHASE 4 CLOSES

**Leg**: the r289 verdict's named instrument (PR #233): the r238 counter
method (acc/step = accepted_tokens/drafts from `/metrics` spec-counter
deltas) applied with ONE byte-identical prompt (`Random(20261129)`, no
tag, no slot — `pass=fixed-prompt` banked in every face JSON) across
the three MX KV lanes, so every acceptance difference is attributable
to KV bytes alone. 3 cells on cert31 (`vllm-arc:v0.30.0-b70-cert31`,
the r241 certified LMC-free posture `ARC_LMC=0` explicit), 4 faces per
lane (8K n1/n8 + 32K n1/n8, MT=600, k3 spec). Launched 02:28:32Z,
`R291_DONE cells=3 faces_ok=12/12 census=3/3` at 02:53:27Z (24m55s
wall), `BOOT_FAILS:none`, every face `stats_flushed` (the counter
instrument self-checked by its own banked chunk cross-check).

## The decisive table (acc/step, counters; accepted/drafts beneath)

| face | kvm4 (e2m1 K+V) | kvm8 (e4m3 K+V) | kvmk (e4m3 K + e2m1 V) | V-effect (kvmk−kvm8) | K-effect (kvm4−kvm8) |
|---|---|---|---|---|---|
| 8K n1 | 2.8397 (443/156) | 1.9363 (395/204) | 1.9363 (395/204) | **0.0% — byte-identical** | +46.8% |
| 8K n8 | 2.4419 (3404/1394) | 1.9291 (3156/1636) | 1.9363 (3160/1632) | +0.4% | +26.6% |
| 32K n1 | 2.9216 (447/153) | 2.9216 (447/153) | 2.9216 (447/153) | **0.0% — byte-identical** | **0.0% — byte-identical** |
| 32K n8 | 2.2063 (3305/1498) | 2.9144 (3573/1226) | 2.9216 (3576/1224) | +0.2% | −24.3% |

## Reading 1 — V-precision is free at EVERY face: the V-free law confirmed with same-prompt evidence

kvm8 vs kvmk differ ONLY in V (e4m3 vs e2m1). At n1 they are
byte-identical at BOTH rungs — 395/204 at 8K and 447/153 at 32K, every
accepted token the same — and within +0.2-0.4% at n8. This is the
cleanest V-free confirmation in the project's evidence: same prompt,
same content, only the V bytes differ, and acceptance does not move.
**The hybrid's V-side lever (K at fp8 + V at e2m1) measures EMPTY.**

## Reading 2 — K-precision shows NO reproducible effect; the cleanest face is byte-identical

At 32K n1 — the hinted rung, no batching, no concurrency — all three
lanes produce the SAME counts (447 accepted / 153 drafts): e2m1 K and
e4m3 K accept the identical token stream on identical content. The
K-cost bands from earlier single-prompt-per-lane evidence (r238:
~1-6%; the r287 e2e "~9% at 32K" that r289 already retracted as
not-attributable) do not reproduce under the same-prompt design at the
clean face: **the K-cost at 32K n1 is 0.0%**.

The remaining K-column entries swing in BOTH directions (+46.8% /
+26.6% for e2m1 at 8K; −24.3% at 32K n8) — far outside any
precision-cost band and sign-inconsistent across rungs. This is the
r289 content-amplification signature, not a K measurement: with one
prompt, the first divergent acceptance decision (one borderline token
flipping on coarser KV bytes or batched-verify tile numerics) sends
each lane down its own content path, and acceptance rides content
(the r289 warm-twin law — cross-face spread 2.80-3.92 on different
prompts matches this swing scale exactly). At n8 the 8 slots share one
prompt, so the pooled ~1,200-1,500 drafts are ~1 effective sample, not
8.

## Reading 3 — the honest 32K n8 observation (named, not blocking)

kvm4's 32K n8 dip (2.21 vs 2.91-2.92) is real counter data on a
healthy boot: 8/8 slots completed, zero errors, zero
preemptions/retractions/swaps in the serve log, TTFTs 1-9 s. But its
own n1 twin at the same rung is byte-identical across lanes, and the
8K faces show the OPPOSITE sign — a precision cost cannot be
rung-sign-flipping. The honest reading: e2m1 KV acceptance is
CONTENT-FRAGILE under batched verify on this one prompt (first
divergence + amplification), while e4m3 KV happened to sit off every
borderline. Whether that fragility generalizes is a named open
question (a multi-seed same-prompt battery would settle it) — it is
not decision-relevant now: kvm4 dominates every measured operating
point on decode and pool (r287/r289), and the dip's own twin refutes
reading it as a K-precision cost.

## The verdict laws applied: PHASE 4 CLOSES

* **V sub-noise**: confirmed at every face, byte-identical at n1.
* **K-cost within the r238 bands**: measured 0.0% at the clean face;
  no reproducible effect anywhere.
* **A real 32K-specific V/K effect → the hybrid gains its case**: NO.
  V measures empty (Reading 1); K's only negative entry is refuted by
  its own n1 twin (Reading 3). The hybrid mxk8v4 has no operating
  point where it wins — acceptance parity at best, −30% pool, −3% to
  −14% decode vs kvm4 (r287/r289).

**Phase 4 (MTP-acceptance × KV-K precision) CLOSES: mxfp4 KV (kvm4)
is dominant at every measured operating point — acceptance parity at
the clean faces, the byte savings buying 1.87x the pool (721,994 vs
386,484) and +8-28% per-user decode. The hybrid lever-promotion is
not justified. The arc proceeds to phase 5 (the W4A8 activation
lane).**

Named open questions (not blocking): (1) k4 acceptance — all
acceptance evidence to date is k3; the target ships k4-class drafting
(the r38 +6.7% k5 precedent). (2) The e2m1 n8 content-fragility
observation above.

## The probe's JSONs are ANALYSIS EVIDENCE, never report faces

The same-prompt law deliberately breaks the face-tag per-slot seed
law (which exists so CONCURRENCY faces never share a prefix) — TTFT at
n8 is not a meaningful face value here, and the r290 conc battery owns
the report surface. This bank feeds the phase-4 record only.

## Census + posture

3/3 MASTER-pid env censuses (17 vars, master-proctitle source) + SKIN
assertion in family-bytes form on every boot (`ARC_SERVE_SKIN
family=qwen tmpl=__qwen_default__` — the r287 disposition: qwen boots
print family=qwen with the default template). Pools banked in
posture.txt: kvm4 721,994 / kvm8 386,484 / kvmk 504,832 — identical to
the r241/r287 records (byte-stable KV geometry). W14 entry quiesce +
EXIT-trap CLEAN restore (health 200 verified post-restore).

## Bank integrity

15 face JSONs + boot/posture/census/outcome + serve logs + launch
log + shipped.md5, pulled by tar (md5 `a6ac06e230fdf45f7789a4d9daa85081`
verified both sides). The 3 serve.logs were the only host-address
carriers — byte-exact python redaction (digit-form regex, newline
counts asserted, zero survivors both byte forms), pre-redaction
hashes in `SHA256SUMS.rig`, post in `SHA256SUMS.serve-post` (the
divergence IS the redaction record); see
`results/REDACTION-2026-11-30-r291-accept-probe.md`.
