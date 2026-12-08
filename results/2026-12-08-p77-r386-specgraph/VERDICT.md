# VERDICT — r386: the P7.7 SPEC+GRAPH SERVE leg

Date: 2026-12-08 (run 2 executed 15:28:36–15:56:55Z; run 1 refused at
15:26:34Z with zero GPU spend; the close-out banked the same day).
Rig image: `vllm-arc:v0.30.0-b70-p74i` (UNCHANGED — the r377a build,
fork sha 62e9c60c, the p74h parent 1a6b9123, the p74g grandparent
7c6bdf08, the manifest quartet + the installed FORM pins re-proven at
preflight: the r383 trio + THE W13B ARM SET).
Serve build: `c02fa7a2ea0b999eb6c74b3316e53ecc` = the r383 build
`3039353f...` + the default-identical IEXP_W13B passthrough
(r386_serve_delta.py, +1364 bytes; the r383 bytes restorable at
`serve_arc_b70.sh.r383bak` @ 3039353f...; the delta's own proofs —
the `set -euo pipefail` posture + the knob-absent byte-identity + the
container-sim env identity + the knob-on export form — all GREEN at
apply time).

## The run record (the honest two-run instrument record)

- **Run 1** (15:26:34Z): refused at PREFLIGHT with zero GPU spend —
  `run1_red_leg.log` preserved verbatim. The preflight's
  QSAMetadataBuilder pin grepped a BRE pattern whose literal `[` in
  the `ClassVar[...]` annotation is a character CLASS under BRE —
  the count read 0 against a present line (the r383 form-law: a form
  check needs `grep -F`). The pin re-derived from the r385 bank's own
  recorded bytes (`qsa_cache.txt:602`) and re-verified locally at
  count 1 before the re-ship. The refusal class itself is the
  preflight working: a wrong instrument form must refuse BEFORE any
  boot, never mid-leg.
- **Run 2** (15:28:36Z): the full two-cell leg. The AS-RUN verdict
  line, verbatim from `leg.log`:
  `R386_SPECGRAPH_VERDICT RED GATE_FAIL=1 CELL_A=spec_graph_tokens_323205 CELL_B=r383_spec_tokens_323205 2026-12-08T15:56:55Z`
  The ONE failing gate: `R386_B_ARGS_SPEC: FAIL (0/4)` — an INSTRUMENT
  defect, not a serve defect: the as-run runner's cell-B args counter
  initialized `ARGSB=0` and tested `[ "$ARGSB" = "4" ]` but its
  increment line wrote a THIRD name (`ARGB`), so the counter could
  only ever read 0 (cell A's identical gate used `ARGS4` and passed
  4/4 live). Per the prove-gates-on-banked-logs law the gate's
  SUBSTANCE was re-derived from the banked bytes at close-out: the
  `serveB.log:23` api_utils.py:286 `non-default args` line carries
  ALL FOUR field forms (verified with `grep -oE` per field:
  `method': 'mtp`, `num_speculative_tokens': 3`,
  `draft_sample_method': 'probabilistic`,
  `index_share_for_mtp_iteration': True` — 4/4). The repaired
  instrument (`BARGS_N`, one name at init/increment/test) is banked
  as `r386_specgraph_ab_fixed.sh` and was proven executably in BOTH
  directions before shipping (fields present → `R386_B_ARGS_SPEC_OK
  (4/4)`, empty log → `FAIL (0/4)`). No re-run was spent: both cells
  booted, served, and recorded every capture point — re-running a
  30-minute two-boot leg to re-exercise one counter fixed by a
  one-line repair would re-derive bytes already banked.
- **Every other gate GREEN on both cells** (the full gate set in
  `leg.log` + `markers.txt`).

## THE SUBSTANCE VERDICT: GREEN — the FIRST INTEL-GPU SPECULATOR
## CAPTURE + THE FUSED DRAFT LOOP IN ONE FULL GRAPH

The r385 survey's derived posture (champion env + ARC_SPEC=3 +
ARC_SPEC_INDEX_SHARE=1 + IEXP_W13B=1 + ARC_GRAPH=1, ZERO fork edits)
booted, served, captured, and generated — with the W13b closure's
correctness proven three independent ways.

### The seven capture points (named BEFORE the leg; every value
### from recorded bytes)

1. **The posture line — THE RESOLUTION-SURVIVED PROOF**: `graph
   posture cudagraph_mode=FULL_DECODE_ONLY capture_sizes=(1, 2, ...,
   320)` `(VLLM_XPU_ENABLE_XPU_GRAPH=True)` — the platform.py:626
   form, **x4** (APIServer :75, Worker_TP1 :228, Worker_TP0 :236,
   EngineCore :392), the full r26 107-size ladder byte-exact. The
   composite min (UNIFORM_BATCH per the r385 b3 probe) did NOT
   downgrade FULL_DECODE_ONLY — the recorded expectation, measured
   live. Cell B reproduced the r383 graph-off forms (`cudagraph_mode=
   NONE`, `capture_sizes=None ... False`).
2. **The W13b armed banner x2 TP ranks**: `W13b fused draft decode
   armed` on both workers (the `_install_fused_draft()` patch at the
   Qwen4ExpMTP.load_weights seam) — install-failure lines 0,
   relaunch-closure refusal lines 0 (the honest runtime guard never
   fired). Cell B: ZERO banners, ZERO `IEXP_W13B` lines in the
   process environ (the delta's default-identity at the process
   level).
3. **The capture census (derived from THIS run's bytes)**: `Capturing
   model for speculator...` (speculator.py:151) x2 TP ranks — THE
   CELL-C LAW SATISFIED (the target captured, so the speculator
   captured; the first-ever speculator graphs on an Intel GPU). The
   speculator PREFILL manager captured **54 sizes** (`Capturing
   prefill CUDA graphs (FULL): 54/54`, 3.2 s) and the DECODE manager
   **27 sizes** (`Capturing decode CUDA graphs (FULL): 27/27` +
   the `[arc-db]` double-buffer pass 27/27), both `x2` under
   `graph_exec_doublebuffer` (54 graphs x2 + 27 graphs x2, shared
   pool) — the fork's P6.35 D1 machinery composing with the
   speculator. The gdn metadata fastpath exercised under capture:
   `gdn fast build: n=768 p50=0.51ms p90=0.69ms max=1.64ms
   fallbacks=12 {'zero-spec': 9, 'mixed': 3}` x2 ranks. The target
   capture bars (`Capturing CUDA graphs (FULL)`) present. All
   capture-window bytes banked in `capture_window_cellA.txt`.
4. **THE FUSED-PATH GATE**: `Fused multi-step draft decode is not
   supported` lines on cell A = **0** — the :120 fallback's ABSENCE,
   the proof the unsupported set EMPTIED under the W13b patch: the
   fused loop ran the k draft steps inside ONE captured FULL decode
   graph. Cell B: the fallback line PRESENT x1 (the r383 posture
   byte-exact) — the A/B isolation perfect (A: banner=2, fallback=0;
   B: banner=0, fallback=1).
5. **The acceptance windows IN the r383 band** (the r384 determinism
   law makes the fused path's in-band acceptance the W13b closure's
   correctness proof):
   - cell A: `Mean acceptance length: 2.70 / 2.32`, pos1
     `0.864 / 0.821`, `Avg Draft acceptance 56.8% / 44.0%`
   - cell B: `2.69 / 2.42`, pos1 `0.861 / 0.833`, `56.5% / 47.2%`
   - the r383 run-2 band: mean 2.45–2.67, pos1 0.818–0.884 — both
     cells in class; the per-window splits differ only by the
     10-second metric boundaries (the r384 window-slice artifact).
   The band gate (mean >= 2.30, pos1 >= 0.75) GREEN both cells.
6. **THE FIXED-RESIDUE SPLIT — ab_pool_delta = 0**: cell A pool
   **323,205** tokens, cell B pool **323,205** tokens — IDENTICAL,
   and identical to the r383 spec-off-graph record. THE GRAPH POOLS
   + THE 107-SIZE CAPTURE SETS + THE SPECULATOR GRAPHS COST **ZERO
   KV-CACHE TOKENS** — they fit entirely in the non-KV memory the
   r384 analysis left unattributed (its 0.63 GiB/GPU residue: now
   attributed to the graph-pool headroom the champion posture
   carries). The KV budget is untouched by the graph lane.
7. **The timed face BANKED (never a gate this leg — the P7.8 battery
   member)**: the battery-window generation throughputs A
   `11.8 / 6.4` tok/s vs B `9.8 / 8.4` tok/s (probe-scale windows
   with the ramp-interleave artifact; single-request, never
   evidence-class — `throughput_cellA/B.txt`). The
   acceptance→wall-clock axis stays UNMEASURED until P7.8, as the
   r384 VERDICT recorded.

### THE STRONGEST CORRECTNESS SIGNAL: BYTE-IDENTICAL generations

`ab_compare.txt`: the 3-prompt temp-0 battery generated
**BYTE-IDENTICAL text on all 3 prompts** across cell A (the W13b
fused captured path) and cell B (the r383 fallback path) — the
fused draft loop replaying inside ONE FULL graph reproduced the
eager per-step-rebuild outputs exactly, deterministic per the r384
law. Paris 262 tokens / Fibonacci 225 / noble-gases 287, LP_NAN 0,
3x PROMPT_OK on both cells.

### The champion axes (all held under the graph posture)

fp8 main-KV (`kv_cache_dtype=fp8_e4m3` + the store line) + the fp8
idx (`QSA indexer cache: raw_key=bfloat16 compressed=float8_e4m3fn
source=fp8` x2, auto-forms 0) + the PLE 15 GiB tier (cache_pages
x2, the byte-exact store re-proven) + the spec geometry (attention
block 1152 + mamba padding 2.86% x2 — the r383 spec posture)
+ ZERO Quantized lines + `CompilationMode.NONE` (the r24/p32
compile law intact: mode stays none under graphs; capture-replay
changes no kernels) + the process environ census (IEXP_W13B=1 +
VLLM_XPU_ENABLE_XPU_GRAPH=1 + the idx env across the 4 serve
processes). `R386_A_FUSED_KERNEL_LINES=1` (the fused topk expand
record). The draft resolution pair + max-len clamp banked in
`draftload_window_cellA.txt`.

### Hygiene

Zero oom/kill lines, zero kernel-fault dmesg entries at/after the
leg mark, zero tracebacks in either serve log. The EXIT-trap W14
CLEAN restore rc=0 (HEALTH_OK 16:01:22Z + GEN_OK, the
qwen3.8-flashnext identity). The bank born-redacted (the two
`mq_connect_ip` rig literals + the SEVEN uvicorn access-log client
lines → `<rig-addr>`/`<client-addr>` tokens, byte-exact binary-mode
replace, counts verified 2/7, residue zero — see
`../REDACTION-2026-12-08-p77-r386.md`); SHA256SUMS cut over the
REDACTED bytes (the rig originals at `/root/build/p77_r386_specgraph/`
keep the literals — the rig is not a publish surface).

## The gate census

As-run logged `_OK` markers: 50 unique R386 gate markers GREEN
(50 logged occurrences — incl. the preflight quintet, the W14 stop,
both cells' posture/arm/fused/spec/capture/env/pool/battery/
acceptance gates) — the one RED (`R386_B_ARGS_SPEC`) re-derived
4/4 GREEN on the banked bytes above. `GATE_FAIL=1` in the as-run
verdict line is that single instrument gate, preserved verbatim per
the honest-record law.

## Bank

38 files + this VERDICT + SHA256SUMS + instruments.txt (the SUMS
re-cut at close-out over all members). The four as-run tools banked:
`r386_specgraph_ab.sh` (the AS-RUN bytes, md5 967c0069... — the
BRE-pin run-2 form, with the run-1 refusal in `run1_red_leg.log`),
`r386_specgraph_ab_fixed.sh` (the repaired instrument, 1756823f...),
`r386_serve_delta.py` (the serve-script delta, 21eed98d...),
`r386_redact_bank.py` (the born-redaction pass, 36bf2b6f...).

## NEXT

P7.7b: the LMCache interop lane on the spec+graph posture (the
lmc lane joins the certified-model set at the P7.9 gate), then the
multimodal + compile-lane rungs, then P7.8 (the faces battery —
capacity + timed evidence on THIS graph posture, the first
cert-class wall-clock numbers), then P7.9 cert (the WIDENED
all-models precondition), then P7.10 the docs-currency final phase.
