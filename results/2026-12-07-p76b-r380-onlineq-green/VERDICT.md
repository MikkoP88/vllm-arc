# VERDICT — P7.6b D2 (r380) the online mxfp4 leg — GREEN (run 2), the honest two-run record

- Rung: plan P7.6b delta D2 — the online-quant parity menu's mxfp4 entry
  (the quant-parity directive, owner 2026-12-06): the BF16 BASE +
  ONLINE-QUANTIZED routed experts (mxfp4) vs the FP8-CHECKPOINT champion,
  the same champion KV posture on both cells.
- Vehicle: image `vllm-arc:v0.30.0-b70-p74i` (UNCHANGED both runs — the
  defect was the POSTURE, never the image) + the UNCHANGED r372 serve
  build (`serve_arc_b70.sh` md5 `e344f6fa95a20a626416155eab87a0bf`) +
  the three r380 tools (this bank; the leg runner as-run md5
  `d41867dac7ef95414ffcdaf3d5e5deb2`).
- Run 1 RED `2026-12-07T20:32:26Z` — the bundle preserved VERBATIM under
  `run1_red/` (including the GREEN PLE-staging sub-leg evidence that
  rides the same dir). Run 2 GREEN `2026-12-07T21:05:23Z` at the top
  level. The r377a honest-two-run-record class: run 1's recorded facts
  ride the record and are never re-spent.

## Run 1 — RED GATE_FAIL=8 (the refuted posture, the silent no-op)

The posture: `ARC_QUANT` UNSET (`--quantization` omitted — the
qwen4-family default) + `ARC_QUANTCFG='{"moe":"mxfp4"}'`
(`--quantization-config` only). The recorded outcome:

- Cell A loaded the BF16 base **FULLY UNQUANTIZED**: 72.7 GB / TP2 ->
  `(Worker_TP0) Available KV cache memory: -5.41 GiB` -> EngineCore
  died at `_initialize_kv_caches` (boot_wait broke at poll 13,
  TRACEBACK).
- ZERO `Quantized` boot lines — the leg's own primary gate fired
  honestly: `R380_QUANTLINE exact='0' moe_form='0' total='0'`.
- Every OTHER champion axis held pre-death: `dtype=torch.bfloat16`,
  `kv_cache_dtype=fp8_e4m3` echo + the fp8 store line, ZERO main-KV
  records, mamba `float16` + block size 1088, the 15 GiB PLE tier, idx
  records x2 — the failure isolated to EXACTLY the quant-config
  construction, nothing else.
- Cell B (same leg): the champion identity PERFECT — pool 574,619 (the
  FIFTH consecutive at the time), `qcfg=` EMPTY on the launch echo,
  3x PROMPT_OK, ZERO Quantized lines — the env overlay disturbs
  NOTHING when the quant flag is absent, proven on the very leg that
  carried the cell-A defect.
- The 8 FAIL gates (the run-1 leg.log, recorded): `R380_BOOT`,
  `R380_IDENTITY`, `R380_QUANTLINE`, `R380_IDXD_ENV`, `R380_POOL`,
  `TEXT_BATTERY` (cell A's, never served), `R380_TOPK_FUSED`,
  `R380_TRACEBACK` — all consequences of the single posture defect.

## The mechanism (proven from the wheel bytes — the flag-contract law)

- `engine/arg_utils.py:832` resolves the pair at EngineArgs build:
  `resolve_quantization_config` returned the CORRECT args
  `{linear: None, moe: kMxfp4Static}` for the config-only form (the
  s4 merge law, base=None -> args return directly). **The resolution
  was never the defect.**
- `config/vllm.py:828` `_get_quantization_config`:
  `if model_config.quantization is not None:` GATES the whole
  `get_quant_config(model_config, load_config)` call — with NO method
  name the call NEVER HAPPENS and `quant_config` resolves `None`
  (the `weight_utils.py:249` "Model quantization method is not
  specified" raise is real but UNREACHABLE in this form — the call
  itself is name-gated upstream).
- With `quant_config=None`: every layer takes
  `UnquantizedLinearMethod` / `UnquantizedFusedMoEMethod`
  (online/base.py:389-393), and `log_online_quantization` returns at
  the isinstance check (base_loader.py:118) — no raise, no boot line,
  the SILENT no-op. The `-5.41 GiB` KV death is the only symptom.
- **THE LAW BORN HERE (the online-quant caller contract): the resolved
  args RIDE a `--quantization` METHOD NAME; they cannot CREATE one.**
  A config-only form on a quant-metadata-absent base is silently
  inert — every online leg must carry the method name.

## Run 2 — GREEN GATE_FAIL=0 (the corrected posture, proven before spend)

The posture: `ARC_QUANT=online` + `ARC_QUANTCFG='{"moe":"mxfp4"}'`.
The chain, every link recorded from the wheel bytes BEFORE any GPU
spend (the r377a flag-contract-law discipline):

1. `"online"` IS in `ONLINE_QUANT_SHORTHAND_NAMES` (config/
   quantization.py:223-226) but is NOT a `_ONLINE_SHORTHANDS` KEY ->
   `base=None` -> the args return DIRECTLY with `linear=None` (the
   scoped form SURVIVES; the mxfp4-NAME forms cannot deliver moe-only:
   the `:273` `or` merge pulls linear back to `kMxfp4Static`, and
   bare `ARC_QUANT=mxfp4` resolves the FULL shorthand at load —
   attention-inclusive either way).
2. `get_quantization_config("online")` -> `OnlineQuantizationConfig`
   (quantization/__init__.py:179); `weight_utils.py:375-378` the
   raw-online branch constructs `OnlineQuantizationConfig(args=...)`
   directly — no checkpoint metadata read (the base has none).
3. `"online"` is a lawful method name: a `QuantizationMethods` member
   (:39) + an `XPUPlatform.supported_quantization` member
   (platforms/xpu.py:126; the fork inherits the list +quark).
4. The `%d` semantics: `resolve_quant_method_cls` returns non-None
   ONLY for the 40 RoutedExperts (one registration per decoder layer,
   source=moe); every LinearBase with `linear=None` falls to
   Unquantized with NO registration.

The run-2 recorded evidence (all 42 markers GREEN, GATE_FAIL=0):

- `R380_QA_BOOT_OK` — launch echo `quant=online qcfg={"moe":"mxfp4"}`.
- **THE QUANT BOOT LINES** (the leg's primary gate), x2 TP ranks:
  `Quantized 40 layers of types: mlp.experts: 40 (from moe:
  QuantKey(u8,scale(u8,static,GroupShape(row=1, col=32)),symmetric))`
  — 40 == the preflight-derived `text_config.num_hidden_layers`
  (`R380_NLAYERS_OK`), source=`moe`, ZERO linear-sourced records
  (`quantlines_cellA: exact=2 moe_form=2 total=2`), the summary
  tail the predicted `str(kMxfp4Static)` render (the QUANT_KEY_NAMES
  reverse-lookup miss, banked never pattern-gated).
- Cell A health-200 at `20:51:55Z`; every champion axis held (dtype
  bfloat16, the fp8 main-KV echo + store line, ZERO MX records, mamba
  float16/1088, the 15 GiB tier, idx records x2 + the process env,
  topk fused x1, TRUE eager, the qwen4 skin).
- **Cell A pool: 1,939,865 tokens** (floor >= 500,000) — the weights
  arithmetic MEASURED: the experts fp8->mxfp4 shrink dominates the
  non-expert tree's fp8->bf16 growth.
- Cell A battery: 3x PROMPT_OK (Paris 353 / Fibonacci 210 / noble
  gases 211 tokens), LP_N 64/64/64, LP_NAN 0/0/0 — real generations
  through the ONLINE-QUANTIZED experts end-to-end.
- Cell B: **pool 574,619 EXACTLY — the SIXTH consecutive exact
  reproduction** (r372 / r375 / r376 / r377-run1 / r377a / r380a);
  `qcfg=` EMPTY; 3x PROMPT_OK (284/210/291, LP_N 58/64/64, LP_NAN 0);
  ZERO Quantized lines (`R380_CELLB_QUANTOFF_OK` — the overlay inert
  mode-off, proven again).
- The A/B record (NEVER the gate — the r369 cross-image law):
  `ab_pool_delta=1365246 tokens` (cell A 1,939,865 vs cell B 574,619
  = **+237.6% KV capacity** at the SAME champion KV posture); the
  temp-0 generations DIVERGED on all 3 prompts with BOTH cells
  coherent (`ab_compare.txt` banked) — the expected weights-format
  divergence (mxfp4 experts vs fp8 experts), the P7.8 faces measure
  quality properly.
- Hygiene: zero oom/kill lines, zero kernel-fault dmesg, zero
  tracebacks in BOTH cells' serve logs; the EXIT-trap r262 W14 CLEAN
  restore `rc=0 2026-12-07T21:09:57Z` (HEALTH_OK + GEN_OK, identity
  qwen3.8-flashnext on /v1/models).

## The PLE-store pairing sub-leg (GREEN, rides run1_red/ verbatim)

`/pleoffload_q4a3b-bf16` staged from the BF16 base's OWN native table
(`r380_stage_ple_bf16.py`, the r358b class + three deltas): census 128
shards x [1250028, 128] BF16 + `weight_scale` ABSENT (the
source-difference proof), shard-0 TEST cos `+0.99998`, full-stage
worst cos `+0.99996` (shard 3) — one quantization hop better than the
fp8-source original's `+0.99973`; sizes byte-exact the champion
store's (int6 15,360,344,064 B + scales 1,280,028,672 B); store
sha256s `15d6659b11ece66d2f6cd379e31cd180c4bd8297636bc174cb998bff913fb4e6`
and `c8b1c2d1bfba1070f85238b240e3d306efffe863e45c2a78e1b5e5a3bd6d73a5`;
`R380_PLE_STAGE_ALL_DONE 2026-12-07T20:16:56Z`. The leg preflight
re-pinned BOTH stores (`R380_PLESTORE_A_OK`/`B_OK`). The per-model
store pairing is the law: cell A serves the BF16-native table values,
never the champion's fp8-derived ones.

## Disposition

D2 LANDED — the online-quant parity menu's mxfp4 entry is live and
e2e-proven on real weights: the "Quantized 40 layers" boot line, the
3.37x-pool weights footprint, real generations through the mxfp4
experts, the champion identity undisturbed. THE POSTURE LAW for the
remaining online lanes: `ARC_QUANT=online` + the scoped
`ARC_QUANTCFG` spec (D3 r381 mxfp8 is the same vehicle with
`{"moe":"mxfp8"}` -> `kMxfp8Dynamic`). mxk8v4 online stays
CLOSED-BY-FINDING (r378: the KV-only role, matching qwen3.8 exactly);
nvfp4 CLOSED unconditionally. NEXT: D3 (r381), then P7.7 MTP k=3.

Born-redacted: the four serve-log `mq_connect_ip` literals
(`results/REDACTION-2026-12-07-p76b-r380.md`, residue-pinned in the
same increment).
