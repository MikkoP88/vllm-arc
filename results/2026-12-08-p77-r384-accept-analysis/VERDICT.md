# VERDICT — results/2026-12-08-p77-r384-accept-analysis/ — the P7.7 deep analysis GREEN

Leg: r384 (plan P7.7, the always-loop deep-analysis directive) — the
acceptance-window decomposition over the r383 BANKED bytes + the exact
draft-weights census from the staged checkpoint's own safetensors
headers. A pure analysis leg: NO GPU, NO serve, NO containers touched,
W14 untouched (the r379/r382 survey class). The analysis RC=0 FAILS=0
(`R384_ANALYSIS_VERDICT GREEN`); the census RC=0 under the HOST
python3 on the rig (the r379 law — the arc image's .pth torch
auto-import kills in-image probes), the tool md5 c58ec986 shipped +
re-verified, the output md5 7ae27d0a verified BOTH sides in SEPARATE
ssh calls (the ship-race law).

## THE DETERMINISM RECORD — the analysis's own finding

Both r383 runs — separate boots, different serve-build bytes (the v1/v2
delta), the same p74i image — produced IDENTICAL acceptance at every
position: **72 spec steps each, 61/34/17 accepted at pos 1/2/3, 112
accepted of 216 drafted**. The window SPLITS differ (the 10-second
metric boundaries cut the same sequence at different points); the
per-position totals do not. Mechanism: the probabilistic draft sampler
degenerates to deterministic under the temp-0 battery (probability mass
collapses to argmax). CONSEQUENCE (the standing instrument law): the
acceptance instrument on the temp-0 battery is DETERMINISTIC —
single-run A/Bs suffice for the spec lane (the r381 posture-law
precedent class; no noise bands needed).

## THE ACCEPTANCE DECOMPOSITION (per run, both identical)

| Window | Steps | Accepted/drafted | Per-position |
|---|---|---|---|
| run2 warmup | 1 | 0/3 | 0, 0, 0 |
| run2 generating | 22 | 32/66 | 18, 10, 4 |
| run2 generating | 43 | 72/129 | 38, 21, 13 |
| run2 tail | 7 | 8/21 | 5, 3, 0 |
| run1 generating | 8 | 13/24 | 7, 5, 1 |
| run1 generating | 42 | 68/126 | 35, 20, 13 |
| run1 tail | 22 | 31/66 | 19, 9, 3 |

- Marginal per-position rates **0.8472 / 0.4722 / 0.2361**; conditionals
  0.847 / 0.557 / 0.500.
- Mean acceptance length **2.5556** per-run aggregate (1 + 112/72; the
  generating-window band 2.45–2.67 as banked at r383).
- pos1 **0.847** vs the dense-lane r22a 0.882 — the same band, −3.5
  points.
- The delivered arithmetic closes: 112 accepted + 72 bonus = 184
  spec-delivered + 8 non-spec = **192 = 3×64 EXACT**.
- **k=3 CONFIRMED**: pos3's marginal +0.236 tokens/step at zero
  marginal draft cost (one MTP pass computes all k positions) — the
  recipe's choice validated by the record.
- The accounting identities verified per window: mean = 1 +
  accepted/steps (2-decimal log lines close), Avg% = accepted/drafted,
  per-position = rate×steps (the rates are MARGINAL per-step rates).

## THE MEMORY DECOMPOSITION (the r383 recorded pool figures)

Per-token **6545 B** (spec-on: 1.97 GiB / 323,205) vs **5643 B**
(spec-off: 3.02 GiB / 574,619; the ±16 B GiB-rounding band recorded).
The −251,414 spec cost = the **FIXED 1.05 GiB/GPU** (200k tokens at
the champion per-token) + the **per-token +901 B growth** (52k on the
remaining pool) — closes to the measured delta exactly.

## THE DRAFT-WEIGHTS CENSUS (header-authoritative bytes, the rig half)

1565 mtp tensors (the r382 count re-proven) = **dense-bf16 101.70 MiB**
(29 tensors: the fc pair, the QSA self_attn incl. the indexer, the HC
matrices, the shared expert, the router, the norms) + **routed-expert
weights 805,306,368 B block-fp8** (768 = 256×3; intermediate 512:
gate/up [512, 2048] + down [2048, 512], the [128,128] scales [4,16] /
[16,4]) + scales 0.19 MiB. Draft total **0.849 GiB**. The r379 record's
fused gate_up [256, 1024, 2048] is the SAME weights in the 2×512-stacked
view — the records agree (the BF16 artifact stores fused tensors; the
FP8 twin per-projection, block-FP8 needing separate scale planes).

**The shared surface re-proven from the headers**: ZERO
mtp.embed_tokens / mtp.lm_head tensors; the main model's
[248320, 2048] BF16 embed + lm_head pair (1,017,118,720 B each) is the
draft's surface at load — a copied pair (0.95 GiB/GPU at TP2) would
overshoot the measured fixed cost (the memory arithmetic corroborates
the r382 census).

## THE W13 DECISION — CLOSED

The dense-class arm (the dense-lane W13 pattern: pack the draft's dense
projections to mxfp4) recovers at most **2.38% of the measured spec
pool cost** (the TP2-split reading; 4.76% at the replicated bound —
the close holds at BOTH readings; the draft config inherits
parallel_config, mtp.py:163 replaces model_config only) against the
**~10%-class e2m1-K acceptance risk** (the k-precision law). The trade
is dominated: a 2.56×-multiplier lane does not trade a tenth of itself
for a fortieth of its memory cost. The structural reason: the qwen4
draft is EXPERT-DOMINATED — the dense class is 11.7% of the draft
weights; the dense-lane arm's ~55 MiB/rank value was qwen3.8's
all-dense GDN draft geometry, which does not transfer. REOPEN
conditions recorded: a deeper draft (mtp_num_hidden_layers > 1) or a
~10× per-token KV-cost drop. NO GPU leg spent on the arm — the plan's
"decided by measurement with acceptance the arbiter" closes on the
measured memory arithmetic before the acceptance leg could pay for
itself.

## THE EXPERTS-ARM — the deferred candidate

The only memory-meaningful draft-side arm is the routed-expert class:
block-fp8 → mxfp4 frees 0.18 GiB/GPU → **28,839 pool tokens = 11.5% of
the spec cost**. DEFERRED to the capacity evidence: the P7.8 faces
measure whether the 323,205-token pool binds on real faces; if it
binds, the arm is the candidate rung with acceptance the arbiter. The
vehicle EXISTS in-tree (the fork's mtp.py draft-quant plumbing:
get_draft_quant_config + configure_quant_config(draft_config,
Qwen4ExpMTP) + the ignored/exclude/quantized-layer remappers — the
wheel's own models.utils surface, the r355-proven import chain); the
block-fp8 → mxfp4 repack path does NOT (the online lane is structurally
refused on checkpoint-quantized layers, the r378 composition law) — a
new packer leg only if the capacity evidence demands it.

## THE OPEN CAPTURE POINTS (named BEFORE the next leg — the telemetry law)

1. **The fixed-residue split**: the 1.05 GiB/GPU fixed spec cost vs
   draft weights 0.425 GiB/GPU (TP2-split) — the 0.63 GiB residue
   (speculator state + draft-KV init class) is unattributed; the exact
   split is a capture point for the spec+graph leg.
2. **The timed face**: the acceptance→wall-clock mapping is UNMEASURED
   (the window throughput lines are idle-gap-averaged, not a face) —
   the timed spec-vs-champion face is the P7.7 tuning axis and the
   P7.8 battery member.

## Hygiene

The bank born-CLEAN (a pure analysis bank: no serve logs, no engine
lines — the mq_connect_ip and access-log classes cannot arise;
leak_sweep clean at bank time). W14 untouched throughout (the census
ran on the HOST filesystem path /models via the host python3; no
container was stopped or started); health-200 re-verified at close-out.

## NEXT

The spec+graph lane (the draft-cache-hash factor speculative.py:635-639
+ the r24 compile law: compile kills acceptance — the draft-KV-group
warning + the fused-multi-step fallback records banked at r383 are the
graph lane's own axes), then **P7.7b LMCache interop**, the P7.8 faces
(the capacity + timed evidence this record names), P7.9 cert (the
WIDENED precondition), P7.10 the docs-currency final phase.
