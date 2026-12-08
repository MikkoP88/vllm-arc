# VERDICT — results/2026-12-08-p77-r383-mtpk3-green/ — P7.7 MTP k=3 SERVE GREEN

Leg: r383 (plan P7.7, the qwen4 speculative lane) — the MTP k=3 serve
A/B, run 2 GREEN at `R383_MTPK3_VERDICT GREEN GATE_FAIL=0
... 2026-12-08T10:14:32Z`, preceded by run 1 RED (GATE_FAIL=21,
preserved verbatim in `run1_red/` — the honest two-run record, the
r380 precedent). Image: UNCHANGED `vllm-arc:v0.30.0-b70-p74i` (fork_sha
62e9c60c, the r377a build; the manifest quartet + the lane's installed
FORM pins re-proven at preflight). Serve build: the r372 bytes + the
ONE default-identical delta — the `ARC_SPEC_INDEX_SHARE` knob
(r383_serve_delta.py, md5 3039353f870d7912c489d1ee00357833 = +882
bytes, the `${:-}` set -u-safe form; the r372 bytes restorable
byte-exact from `serve_arc_b70.sh.r372bak` @ e344f6fa). GPU: dual Arc
Pro B70, TP2. Zero fork edits, zero staging — the draft is IN the FP8
checkpoint (the r382 census: 1565 mtp tensors).

## THE RUNG LANDED — the first Intel-GPU qwen4 MTP boot

The recipe command ran lawful as-is on the champion env posture
(the r370-established fp8 main-KV + the r372-established fp8 idx + the
PLE 15 GiB tier + `--mamba-cache-mode=align`, the donor mtp.py
constraint, unconditional in the serve script):

```
ARC_SPEC=3 ARC_SPEC_INDEX_SHARE=1 ->
--speculative-config '{"method":"mtp","num_speculative_tokens":3,
"draft_sample_method":"probabilistic","index_share_for_mtp_iteration":true}'
```

The draft resolved through THIS FORK's own registered class — the
chain proven boot-live in the recorded bytes:
`Resolved architecture: Qwen4MoeForConditionalGeneration` (the target)
then `Resolved architecture: Qwen4ExpMTP` (the draft,
vllm_gaudi/xpu/qwen4/mtp.py), plus
`Overriding draft model max model len from 1048576 to 262144`
(speculative.py:1651). The knob's boot proof is the api_utils
non-default-args echo carrying the composed CLI JSON 4/4 fields
(`'index_share_for_mtp_iteration': True` — the SpeculativeConfig repr
is hardcoded to 3 fields at :1952-1966, so THIS echo is the only place
the recipe field is visible); the EngineCore echo carries
`speculative_config=SpeculativeConfig(method='mtp', ...,
num_spec_tokens=3)`.

## THE FIRST INTEL DRAFT ACCEPTANCE (the rung's own measurement)

The wheel's periodic `SpecDecoding metrics:` line (v1/spec_decode/
metrics.py:120) fired on every window — the draft VERIFIES, the wiring
is live end-to-end. The full record is banked at
`spec_metrics_cellA.txt` (every line verbatim; both runs):

| Window | Mean acc. len | Accepted/Drafted | Per-position rates | Avg % |
|---|---|---|---|---|
| run2 warmup | 1.00 | 0/3 | 0.000 0.000 0.000 | 0.0% |
| run2 generating | 2.45 | 32/66 | 0.818 0.455 0.182 | 48.5% |
| run2 generating | 2.67 | 72/129 | 0.884 0.488 0.302 | 55.8% |
| run2 tail (idle) | 2.14 | 8/21 | 0.714 0.429 0.000 | 38.1% |
| run1 generating | 2.62 | 13/24 | 0.875 0.625 0.125 | 54.2% |
| run1 generating | 2.62 | 68/126 | 0.833 0.476 0.310 | 54.0% |
| run1 tail | 2.41 | 31/66 | 0.864 0.409 0.136 | 47.0% |

THE GENERATING-WINDOW MEASUREMENT (both runs agree): mean acceptance
length ~2.45–2.67 at k=3, first-position acceptance 0.818–0.884,
second ~0.44–0.63, third ~0.13–0.31, Avg Draft acceptance ~48–56%.
The 3-prompt battery is a small sample; these numbers are the A/B
axis the later spec rungs tune (never a threshold gate this leg), and
the dense-lane qwen3.8 comparison (r22a pos1 0.882 at its own
first measurement; the r24 compile law: compile kills acceptance) is
the reference class for the W13 draft-quant decision — acceptance is
the arbiter.

## THE A/B RECORD (never a gate, the r369 cross-image law)

- Pool: cell A (champion + MTP k=3 + index_share) **323,205 tokens**
  — MEASURED IDENTICALLY IN BOTH RUNS (323,205 twice; Available KV
  cache memory 1.97 GiB) — vs cell B (champion identity) **574,619
  tokens EXACTLY** — the EIGHTH consecutive exact reproduction
  (r372/r375/r376/r377-run1/r377a/r380/r381/r383-run2).
- **ab_pool_delta = −251,414 tokens (−43.7%)** — the MEASURED spec
  memory cost: the draft weights (bf16 non-experts + block-fp8
  experts, the 1565-tensor census, incl. its own vocab-wide lm_head)
  + the speculator state + the draft's full-attention KV layer share.
  The capacity-vs-acceptance trade is the P7.7 tuning axis.
- The temp-0 generations DIVERGED on 2 of 3 prompts and were
  byte-identical on the middle prompt (Fibonacci) — EXPECTED from the
  probabilistic draft sampling (`ab_compare.txt` holds the diff); the
  P7.8 faces measure quality properly.
- The spec-posture geometry: attention block size **1152** (vs the
  champion's 1088 — the draft's full-attention layer reshapes the page
  math) + `Padding mamba page size by 2.86%` (vs 1.49% at spec-off).

## THE CHAMPION AXES HELD ON BOTH CELLS

fp8 main-KV (`kv_cache_dtype=fp8_e4m3` + the store line, ZERO
main-KV records), fp8 idx (2 construction records
`raw_key=bfloat16 compressed=float8_e4m3fn source=fp8`, both cells;
the environ census + the envs.py warning), the 15 GiB PLE tier
(cache_pages=3932160, zero 8 GB defaults), ZERO Quantized lines (the
checkpoint-native fp8; the draft's block-fp8 experts arrive IN the
checkpoint), CompilationMode.NONE (TRUE eager — the graph/compile
lane is a LATER leg: the draft-cache-hash factor at speculative.py
:635-639 keys the compile cache on index_share), dtype=torch.bfloat16,
the `_qsa_topk_expand` fused selection live under the spec path,
CompilationMode.NONE, qwen4 skin (tmpl native, no foreign parsers).
Cell B additionally: `speculative_config=None`, ZERO drafter lines,
ZERO SpecDecoding lines — THE DELTA'S DEFAULT-IDENTITY PROVEN at the
champion identity cell (knob unset = the r372 posture byte-identical).

## RUN 1 RED — the honest record (`run1_red/`, preserved verbatim)

Run 1 proved the spec core live (health-200, the 4/4 args echo, the
battery 3x PROMPT_OK coherent, acceptance recorded) and went RED on
two defect classes, BOTH FIXED in run 2's bytes and recorded in the
tool headers:

1. **The delta's `set -u` bug**: the knob condition was a bare
   `$ARC_SPEC_INDEX_SHARE` reference; the serve script runs `set -u`
   and never defaults the var — every knob-UNSET boot died at line 788
   `unbound variable`, so cell B never launched (run 1's 21 FAILs are
   dominated by the 17 cell-B gates that never had a boot to read).
   THE LAW born: a proof harness must replicate the TARGET SCRIPT'S
   OWN shell posture — the delta's proofs had sourced the region
   posture-less, so every proof passed while the live script was
   fatal. The v2 knob is the `${ARC_SPEC_INDEX_SHARE:-}` form; the
   v2 delta + selftest run `set -u` with the knob absent (the SETU
   proof), and the runner preflight byte-checks the FORM (`grep -F`).
2. **The instrument's wrong expected-forms** (my gate design, derived
   from the wheel's dense-lane path instead of the fork's recorded
   bytes): the draft-load surface is NOT `Loading drafter model...`
   (the wheel's gpu_model_runner path) but the fork's own
   `Resolved architecture: Qwen4ExpMTP` + the draft max-len override;
   the proposer `Detected MTP model. Sharing ...` lines are NOT in the
   fork-draft path (all four wheel-form lines recorded 0, banked as
   expected-absent); the spec geometry is block 1152 not 1088; the
   400k pool floor was unevidenced (measured 323,205). Every gate
   re-derived from run 1's recorded bytes — run 2 GREEN is the
   corrected instrument, not a re-rolled dice.
   A third instrument bug fixed en route: the knob-form preflight grep
   carried `[` in a BRE — a character class, not a literal; the
   refused-at-preflight launch (no GPU touched, W14 never stopped)
   proved the refusal path and the `grep -F` fix in the same hour.

## Hygiene

Zero oom/kill lines; zero kernel faults at/after the leg mark; zero
tracebacks in both serve logs; the EXIT-trap r262 W14 CLEAN restore
rc=0 after BOTH runs (HEALTH_OK + GEN_OK, the qwen3.8-flashnext
identity); the bank BORN-REDACTED (three `mq_connect_ip` literals —
run2 serve.log:94 + serveB.log:85 + run1 serve.log:94, the identical
`multiproc_executor.py:153` DP-group-leader class — byte-exact
binary-mode replace to the `<rig-addr>` token per
`results/REDACTION-2026-12-08-p77-r383.md`; SHA256SUMS cut over the
REDACTED bytes). Bank: 69 members (33 run-2 + 33 run1_red + the
three r383 tools banked with the leg, the r380 convention).

## NEXT

The deep analysis (the always-loop directive): measure the acceptance
windows against the dense-lane record, decide the W13 draft-quant axis
(acceptance the arbiter — a draft-side arm only if the numbers demand
it), then the spec+graph lane (the r24 compile law + the
draft-cache-hash factor), then **P7.7b LMCache interop**, then the
P7.8 faces, P7.9 cert (the WIDENED precondition), P7.10 the
docs-currency final phase.
