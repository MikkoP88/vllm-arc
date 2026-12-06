# VERDICT — P7.6(a) r371: the fp8-QSA-indexer FORM probe (GREEN)

- **Rung**: plan P7.6 phase-set item (a) — the recipe's model-native
  `indexer_kv_dtype fp8` applied to the COMPRESSED cache only; the raw key
  ring stays BF16 always; Xe2 form = store E4M3 (plain, no scales), widen
  at read. This leg is the READ-ONLY form probe over the p74d image's
  INSTALLED production bytes — no tree edit, no rebuild, no serve; it
  decides the r372 store-cast FORM from recorded values BEFORE the edit
  (the fast-cycle directive: probe first, edit second, one arc leg).
- **Verdict line (run 2, GREEN)**: `R371_FORM_VERDICT IMPLICIT_OK=1
  EXPLICIT_OK=0 READ_OK=1 TORCHCAST_OK=1 SELECT_AGREE=1.0000
  LOGITS_MAXDELTA=0.00000000 WHEEL_FP8_MENU=1 FORM_PICK=implicit
  VERDICT=GREEN` at 2026-12-06T09:38Z (evidence
  /root/build/logs/r371_form_20261206_093801/probe.out, probe md5
  a6758c630a898a4c741992c0329e6c59; runner r371_fp8qsa_form_run.sh md5
  a669b331fb03adb940a8f9d492985295 — the EXIT-trap W14 restore rc=0,
  HEALTH_OK 09:43:14Z + GEN_OK).
- **THE DECISION — FORM_PICK=implicit, ZERO KERNEL EDITS**: the shipped
  production `_store_qsa_rows_kernel` writes bf16 rows into an fp8 cache
  bit-identically to the torch reference cast (P2, Triton's implicit
  tl.store conversion — the zero-diff store form), and the shipped
  production `_qsa_mqa_paged_kernel` scores the fp8 compressed cache
  BIT-IDENTICALLY to the widened-bf16 reference (P5: logits bit-identical,
  visible bit-identical, recorded maxdelta 0.00000000 — the kernel's
  loads widen to f32 before the dots, so fp8 storage is transparent to
  the scorer). The full production select chain (fused topk included)
  agrees 64/64 rows, set_agreement 1.0000 (P6). **The r372 edit is
  therefore construction-site + plumbing only** — no ops/qsa.py change.

## The cells (every one a recorded value — the telemetry law)

| Cell | Question | Recorded answer |
|---|---|---|
| P0 | which exact bytes probed + the edit targets | ops sha fcfcf4fb2b00db52, indexer sha f85bf745cd50afd2, `dtype=torch.bfloat16` hardcodes x2 (exactly the r372 target sites), torch 2.13.0+xpu, triton 3.7.2, B70 [0xe223] |
| P1 | the reference quantizer's precision bound | max_rel_normal 0.058824 (bound 0.07 = e4m3 half-ulp 2^-4 + bf16 noise), below_floor 0.0125 (subnormal-floor flush — BY DESIGN), exact_frac 0.0621 |
| P2 | store IMPLICIT (zero kernel diff) | bit_match_vs_torch_ref=True — GREEN, the winning form |
| P3 | store EXPLICIT (the one dtype-generic line fallback) | fp8_bit=False fp8_sentinel=True bf16_bit=False bf16_sentinel=True — FAIL, banked honest: the explicit form is NOT bit-identical on this build; irrelevant to the lane (implicit won) but recorded, never hidden |
| P4 | saturation (informative) | torch=[126,126,126,126] implicit=[126,126,126,126] — byte 126 = e4m3 ceiling 448, consistent, no inf/nan leakage |
| P5 | read EXACT over fp8 | logits_bit_identical=True visible_bit_identical=True maxdelta_recorded=0.00000000 |
| P6 | the full select chain | agree_rows=64/64 set_agreement=1.0000 (identical q, fp8-vs-widened-bf16) |
| P7 | the wheel menu on OUR pin | supported_kv_cache_dtypes=['auto','bfloat16','fp8','fp8_e4m3'] — the upstream permission (the wheel's own comment: "fp8 entries allow the optional e4m3 compressed indexer cache"), verified on the p74d install, not a donor's |

## The honest two-run record (the harness-defect discipline)

Run 1 (probe md5 377764cd91ee297c7080e013674f54a7, evidence
r371_form_20261206_093218) printed the KERNEL cells green (P2 bit-exact,
P5 bit-identical) but three PROBE-HARNESS defects made the composed
verdict vacuously RED: (a) P1's relative-error bound ignored the e4m3
subnormal floor (values below 2^-6 flush toward 0 → rel error 1.0 on
CORRECT quantization); (b) P3's bf16 cell compared a byte-flattened
cache against fp8-shaped rows; (c) P6 indexed `out8[mask]` with a row-mask
against a 2-D tensor (IndexError) — the shared try then zeroed the
already-proven read_ok. All three fixed in the probe (P1 normal-range
bound + below-floor record; P3 element-granularity compare; P6 per-row
indexing; P5 nan-guarded maxdelta), re-shipped (a6758c63…), re-run GREEN
in one cycle. Both probe bytes and both outputs are banked — the first
run is the record of the harness audit, the second the form verdict. No
kernel or tree byte changed between runs (the image is unchanged p74d;
only the probe harness cells were corrected).

## The ship discipline record

Two ship attempts REFUSED by the FORM pins (the r363b byte-form law
working as designed): the first (probe md5 45081804…) caught the cast
literal duplicated in the P3 docstring ('cache_ptr.dtype.element_ty'
count 2 want 1 — the docstring reworded so the executing line is the
only literal); the second (probe 377764cd…) caught the runner's
'timeout 600' guard named in three sites (pin corrected to the real
count x3). The third ship GREEN (probe 377764cd… verified on rig), the
post-fix re-ship GREEN (probe a6758c63… verified) — four-way md5s in
input_md5_run{1,2}.txt. Ship and launch always in SEPARATE ssh calls
(the race law); the EXIT-trap W14 restore fired on BOTH legs (rc=0,
HEALTH_OK + one real generation GEN_OK, w14_restore_run{1,2}.log).

## What this decides for r372 (the tree-edit leg, next)

1. `vllm_gaudi/xpu/qwen4/indexer_qsa.py` — the `QSACompressedKeyCache`
   construction dtype becomes env-derived (`auto`/bf16 default;
   `fp8_e4m3` opt-in via the family-neutral serve knob), the raw
   `QSAKeyStateCache` ring stays BF16 ALWAYS, plus the layer-voice
   construction record (the r369 ple_nvme.py precedent: every future
   boot proves its own side-cache dtype in the engine's own voice).
   The two hardcodes at :137 and :146 are the proven target sites (P0).
2. `tools/serve_arc_b70.sh` — a set-gated pass-through knob (the
   ARC_PLE_CACHE_GB precedent, family-neutral like the whole P7 set)
   + the posture field; the F6 census re-tell.
3. The r372 arc leg — recorded-value gates: the construction-time dtype
   record x2 worker ranks, the pool arithmetic delta (the compressed
   cache is ~2% of per-token KV — the capacity gain is small and
   RECORDED, never promised), the skin/quant/topk/ple posture riding
   along, the 3-prompt battery, the W14 restore.

## Tools landing in this increment

- `tools/ar/r371_fp8qsa_form_probe.py` (the 8-cell probe)
- `tools/ar/r371_fp8qsa_form_run.sh` (the W14-disciplined runner)
- `tools/ar/r371_fp8qsa_form_ship.sh` (the md5 ship pair + 14 FORM pins)

## Bank contents

probe_run1.out / probe_run2.out (both full probe outputs), input_md5
pair, launch log pair, w14 restore log pair, findings_p76a.txt,
instruments.txt (the 11-leg post-stage-1 capture, the r345 convention),
changed_files.txt, SHA256SUMS. Rig homes: /root/build/logs/
r371_form_20261206_093218/ (run 1) and /root/build/logs/
r371_form_20261206_093801/ (run 2) + /root/build/r371_fp8qsa_form_probe.py
(a6758c63…) + r371_fp8qsa_form_run.sh (a669b331…). No host literals in
the banked bytes (the pull-time sweep is clean — born-clean, no
redaction note owed).
