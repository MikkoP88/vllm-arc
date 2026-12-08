# VERDICT — P7.6b D3 (r381) the online mxfp8 leg — GREEN, the ONLINE-QUANT MENU COMPLETE

- Rung: plan P7.6b delta D3 (the r378 research) — the online-quant parity
  menu's mxfp8 entry (the quant-parity directive, owner 2026-12-06): the
  BF16 BASE + ONLINE-QUANTIZED routed experts (mxfp8) vs the
  FP8-CHECKPOINT champion, the same champion KV posture on both cells.
- Vehicle: image `vllm-arc:v0.30.0-b70-p74i` (UNCHANGED — the r377a
  build) + the UNCHANGED r372 serve build (`serve_arc_b70.sh` md5
  `e344f6fa95a20a626416155eab87a0bf`) + the one r381 tool (this bank;
  the leg runner as-run md5 `3f40579a7e535ced7276e8344abaf047`, 888
  lines).
- A SINGLE-RUN leg under the r380-proven posture law (the honest
  two-run record's product, main bf93f35f): the r380 run-1 RED refuted
  the config-only posture and run-2 GREEN proved the caller contract
  (`ARC_QUANT=online` + the scoped `ARC_QUANTCFG`); this leg ran the
  same vehicle + posture with `{"moe":"mxfp8"}` and never needed its own
  run 2. The r380 banks (run 1 RED at `/root/build/p76b_r380_onlineq/`,
  run 2 GREEN at `/root/build/p76b_r380a_onlineq/`) are preserved
  verbatim on the rig.
- VERDICT `GREEN GATE_FAIL=0` at `2026-12-08T00:54:02Z` (50 `_OK`
  markers, zero gate FAILs, zero tracebacks in both cells' serve logs).

## The posture chain (the r380 law applied, every link held live)

`ARC_QUANT=online` + `ARC_QUANTCFG='{"moe":"mxfp8"}'` — the launch
echo recorded it verbatim: `quant=online qcfg={"moe":"mxfp8"}`
(`R381_QA_BOOT_OK`), and the engine config echo carried
`quantization=online, quantization_config=QuantizationConfigArgs(
linear=None, moe=QuantSpec(weight=QuantKey(dtype=torch.float8_e4m3fn,
scale=ScaleDesc(dtype=torch.uint8, static=False,
group_shape=GroupShape(row=1, col=32)), scale2=None, symmetric=True),
activation=None), ignore=[], targets=None)` — the resolved QuantKey of
`kMxfp8Dynamic`, delivered scoped (`linear=None`), from the
`moe`-shorthand name (`QUANT_KEY_NAMES["mxfp8"] = kMxfp8Dynamic`).

## THE QUANT BOOT LINES — the tail derivation CONFIRMED from the recorded bytes

x2 TP ranks, the leg's primary gate (`R381_QUANTLINE_OK`,
`exact=2 moe_form=2 total=2`, derived N=40 from the staged config's
`text_config.num_hidden_layers`, `R381_NLAYERS_OK`):

```
Quantized 40 layers of types: mlp.experts: 40 (from moe: mxfp8)
```

The summary tail rendered the QUANT_KEY_NAMES **name** `mxfp8` —
exactly the D3 tail derivation (closed from the banked r378 survey
BEFORE the leg): `QuantSpec.__str__` (s4:86-100) does a first-match
`QUANT_KEY_NAMES` reverse lookup with a `str()` fallback, and
`kMxfp8Dynamic` HAS the name (`s4:40 "mxfp8": kMxfp8Dynamic`) —
UNLIKE the r380 `kMxfp4Static`, which has NO name and whose
`str(kMxfp4Static)` constructor-form fallback is what landed at r380.
The mechanism difference was derived from the wheel bytes at
runner-write time and the recorded boot line confirms it: zero
linear-sourced records, zero foreign-format records — the engine's
own census that the 40 RoutedExperts quantized ONLINE and NOTHING
else did (attention, GDN, PLE, shared experts, hyper-connections all
structurally unquantized, `linear=None`, no ignore list — the
MI350X-default scoped shape).

## The MoE machinery records (banked census, the r378 prediction landed)

- `Using 'XPU' MxFp8 MoE backend.` (mxfp8.py:137, x1 in the census) —
  the native XPU MoE recipe path resolving for the online mxfp8
  experts, the r378 finding 6b/6c machinery on the B70.
- The fork's mxfp8 w8a16 reroute banner x4 (APIServer + TP0 + TP1 +
  EngineCore): `ArcXpuPlatform: mxfp8 w8a16 reroute ACTIVE — ...`
  (`mxfp8_w8a16.py:120`) — the MODULE-INSTALL record (the
  monkey-patch hook registering `XPUMxFp8LinearKernel.apply_weights`),
  printed once per importing process on ANY boot of this image. The
  reroute is INERT on this lane, proven by the boot census itself:
  zero linear layers quantized (`linear=None`), so no weight ever
  reaches `apply_weights`; `ARC_MXFP8_MODE` stayed UNSET. The banner
  is the hook's install line, not a use record — the honest
  distinction, banked in `moe_census_cellA.txt`.

## Cell A — the rung's cell (all gates GREEN)

- Health-200 at `00:40:44Z` (`R381_BOOT_OK`), identity
  `qwen4-35b-a3b-bf16` (`R381_IDENTITY_OK`), TRUE eager
  (`CompilationMode.NONE`), dtype bfloat16.
- Every champion axis held: the fp8 main-KV echo + the standard-path
  fp8 store line, ZERO `QSA main-KV cache:` records (the MX branch
  OFF — this leg's axis is the WEIGHTS, never the KV), mamba float16 +
  the 1088 align lines, the 15 GiB PLE tier (`cache_pages=3932160`),
  idx records x2 `compressed=float8_e4m3fn source=fp8` + the process
  environ (`VLLM_QSA_INDEXER_KV_DTYPE=fp8`) + the envs.py warning,
  topk fused x1 (the jit_monitor record banked: the
  `_qsa_topk_expand_kernel` Triton JIT at `00:40:57` on the first
  battery request — the warmup-coverage caveat, banked in
  `fused_kernel_lines.txt`), the qwen4 skin.
- **Cell A pool: 541,065 tokens** (floor >= 500,000) — THE
  FINDING-7c RECORD MEASURED: AT/NEAR the champion's 574,619 with the
  measured delta **-33,554 tokens (-5.8%)**. The r378 research
  predicted mxfp8 online is NOT a byte win vs checkpoint-fp8 — the
  experts keep ~8-bit values but gain per-32-group E8M0 scales (vs the
  checkpoint's [128,128] block scales) while the non-expert tree grows
  fp8->bf16 2x — and the boot measured exactly that direction. The
  lane's value is FORMAT FIDELITY + the parity claim, measured
  honestly (the r369 law: the A/B is the RECORD, never the gate).
- Cell A battery: 3x PROMPT_OK (Paris 348 / Fibonacci 225 / noble
  gases 291 tokens), LP_N 64/64/64, LP_NAN 0/0/0 — real generations
  through the ONLINE-QUANTIZED mxfp8 experts end-to-end.

## Cell B — the champion identity (SEVENTH consecutive)

- **Pool 574,619 EXACTLY — the SEVENTH consecutive exact reproduction**
  (r372 / r375 / r376 / r377-run1 / r377a / r380 / r381), at the SAME
  champion KV posture (the r370-established fp8 main-KV + the
  r372-established fp8 idx).
- `qcfg=` EMPTY on the launch echo (`R381_CELLB_QCFG_OK`) + ZERO
  Quantized lines (`R381_CELLB_QUANTOFF_OK`) — the env-only overlay
  disturbs NOTHING when the quant flag is absent, the default-identical
  law proven again on the mode-off cell.
- 3x PROMPT_OK (Paris 284 / Fibonacci 225 / noble gases 291 tokens,
  LP_N 58/64/64, LP_NAN 0); every champion axis held (fp8 store line,
  ZERO MX records, idx x2, mamba/1088, the 15 GiB tier, the process
  environ x4 pids censused).

## THE A/B RECORD (never the gate — the r369 cross-image law)

- `ab_pool_delta=-33554 tokens` (cell A 541,065 vs cell B 574,619) —
  the MEASURED weights-footprint record: the online-mxfp8 experts cost
  ~5.8% pool vs the checkpoint-fp8 champion at the SAME champion KV
  posture. The parity menu's byte summary: fp8 checkpoint 574,619 /
  online mxfp4 1,939,865 (+237.6%, r380) / online mxfp8 541,065
  (-5.8%, this leg).
- The temp-0 generations DIVERGED on 2 of 3 prompts (Paris,
  Fibonacci) and were **BYTE-IDENTICAL on the third (noble gases)** —
  the mxfp8 experts reproduced the champion's generation exactly on
  one of three prompts (`ab_compare.txt` banked with the diff). Both
  cells coherent on all 3; the deeper mxfp8-vs-fp8 quality question is
  the P7.8 faces' measurement.

## The PLE store (REUSED, the per-model pairing law)

`/pleoffload_q4a3b-bf16` — staged at r380 from the BF16 base's OWN
native table (worst cos +0.99996, sizes int6 15,360,344,064 B +
scales 1,280,028,672 B) — REUSED, not re-staged: the preflight
re-verified the byte-exact sizes (`R381_PLESTORE_A_OK`/`B_OK`) with
no staging step in this leg. The cell A serve reads its OWN native
table values; the tier record `cache_pages=3932160` rides identically
(the same-size store renders the same tier arithmetic).

## Hygiene

Zero oom/kill lines (`R381_RAM_OK`), zero kernel-fault dmesg
(`R381_KHEALTH_OK`, label `onlineq_mxfp8_ab`), zero tracebacks in
both cells' serve logs. The EXIT-trap r262 W14 CLEAN restore `rc=0
2026-12-08T00:58:35Z` (SERVE_LAUNCHED 00:54:08 -> HEALTH_OK
00:58:29 -> GEN_OK `finish=length`, identity qwen3.8-flashnext).
Banked-evidence note: the docker-cp'd `serve.log` snapshot was taken
between health and the battery, so the 00:40:57 inference-time jit
line postdates the snapshot (the wiring-evidence fused grep prints 0
on the copy) — the line itself is banked in
`fused_kernel_lines.txt` from the live container, and the live gate
`R381_TOPK_FUSED_OK` counted it; every construction-time record the
verdict cites predates the snapshot and is in the copy.

## Disposition

D3 LANDED — **the ONLINE-QUANT PARITY MENU COMPLETE** (the
quant-parity directive satisfied on the online side): fp8 = the live
checkpoint-fp8 posture (the bare "fp8" is NOT an online shorthand —
the live posture IS the fp8 answer, r378), mxfp4 = r380
(+237.6% pool), mxfp8 = this leg (format fidelity at a measured -5.8%
byte cost, the tail-name mechanism confirmed), mxk8v4 =
CLOSED-BY-FINDING (the KV-only role, matching qwen3.8 exactly), nvfp4
= CLOSED unconditionally. The KV-cache quant half completed r370-r377a
(fp8/mxfp8/mxk8v4/mxfp4 all e2e-proven). NEXT: P7.7 MTP k=3.

Born-redacted: the two serve-log `mq_connect_ip` literals
(`results/REDACTION-2026-12-08-p76b-r381.md`, residue-pinned in the
same increment).
