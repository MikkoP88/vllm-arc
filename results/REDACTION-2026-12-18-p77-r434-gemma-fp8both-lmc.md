# REDACTION — results/2026-12-18-p77-r434-gemma-fp8both-lmc (law 8)

The r434 gemma fp8-both × LMC leg bank (launches 1–3) was born
redacted BEFORE the first commit (the bankchain freeze order: the
redaction extension precedes SUMS, so the manifest pins the masked
bytes only).

## The census method (the r433 lesson applied)

Every file in the bank swept for EVERY address class separately —
never inferring one class's cleanliness from another's. The sweep
(2026-12-18, pre-mask; the literal forms live only in this note's
downstream scrubbed classes, never inline):

| File                       | rig-form bytes | pool-form bytes | other 10.x/192.168.x |
|----------------------------|----------------|-----------------|----------------------|
| launch1-refused/leg.log    | 0              | 0               | none                 |
| launch2-red/serve.log      | 22             | 21              | none                 |
| launch2-red/leg.log        | 0              | 0               | none                 |
| launch3-green/serve.log    | 22             | 21              | none                 |
| launch3-green/leg.log      | 0              | 0               | none                 |
| all other 49 files         | 0              | 0               | none                 |

The pool-form sources are real client-pool `GET /v1/models` probes
that reached the arc server during the two full-battery launch
windows — the r423–r433 class; the rig-form sources are the runner's
own curls + the engine's APIServer access-log self-references (the
rig itself, never a client).

## The pass (perl byte-exact — MSYS sed injects CRLF)

- the rig-form bytes → `<rig-addr>` (10→10 chars, length-neutral)
- the pool-form bytes → `10.100.8.<client>` (10→17 chars, +7 each)

## The byte-delta + integrity proof

| File                    | pre     | post    | delta | expected |
|-------------------------|---------|---------|-------|----------|
| launch2-red/serve.log   | 6242228 | 6242375 | +147  | 21×(+7)+22×0 = +147 ✓ |
| launch3-green/serve.log | 6242602 | 6242749 | +147  | 21×(+7)+22×0 = +147 ✓ |

Post-mask verify: zero bare addresses of either class remain in the
whole bank; masked counts 22 + 21 per serve.log; the native CR census
PRESERVED at 67 per file (the tqdm cursor — a redaction that perturbs
line endings is a corrupt redaction). The masked literals in this note
follow the swept-bytes law: `<rig-addr>` / `10.100.8.<client>` forms
only, never the bare literals.
