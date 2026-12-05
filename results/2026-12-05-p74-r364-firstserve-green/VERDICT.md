# P7.4 FIRST-SERVE GREEN — Qwen4-35B-A3B on dual Arc Pro B70, TP2

**2026-12-05, leg r364, image `vllm-arc:v0.30.0-b70-p74b` (UNCHANGED
since the r359 re-cut), serve script `e959ac5db16c923b56d3093e46346ac1`.**

```
R358_FIRSTSERVE_VERDICT GREEN GATE_FAIL=0 2026-12-05T17:58:13Z
```

The first real generations on the qwen4 lane, end to end: health-200 at
17:57:03Z (an 11-minute boot — no fused-kernel compile at startup),
identity `qwen4-35b-a3b-fp8` on /v1/models, engine
`dtype=torch.bfloat16` (checkpoint-native), `CompilationMode.NONE`
(TRUE eager), paged PLE over the int6 NVMe store, and THREE REAL
GENERATIONS through the torch.topk selection chain:

- **PROMPT_OK (338 tok)** — "Paris is the capital city of France. It
  serves as the country's primary political, economic, and cultural
  center, located in the north-centra…" (the temp-0 capital probe)
- **PROMPT_OK (198 tok)** — "The Fibonacci sequence is defined such
  that the first two numbers are 0 and 1, and every subsequent number
  is the sum of the two preceding ones…"
- **PROMPT_OK (291 tok)** — "Three elements that exist as gases at
  room temperature are helium (He), neon (Ne), and argon (Ar). These
  are all noble gases…"

Zero logprob NaNs, zero kernel-fault dmesg lines, zero tracebacks,
`R364_FUSED_KERNEL_LINES=0` (the fused path never taken — the r364
posture live), and the W14 incumbent restored healthy by the trap
(rc=0, one real generation, 18:02:47Z).

## The resolved posture (all five skin-law applications live)

| Posture   | Resolution on a qwen4-family boot                     | Proof                        |
|-----------|------------------------------------------------------|------------------------------|
| template  | UNSET → checkpoint-native (r358)                    | ARC_SERVE_SKIN family=qwen4  |
| parsers   | UNSET → both omitted (r358)                          | rp=<none> tp=<none>          |
| quant     | UNSET → checkpoint-native fp8 blocks (r358c)        | quant=<config-driven> + engine quantization=fp8 |
| compile   | ARC_GRAPH=0 → mode:none TRUE eager (r360)            | compile=none + CompilationMode.NONE |
| dtype     | UNSET → checkpoint-native bf16 (r362)               | dtype=<config-driven> + engine dtype=torch.bfloat16 |
| selection | UNSET → IEXP_QSA_FUSED_TOPK=0 torch chain (r364)      | topk=chain + zero _qsa_topk_expand lines |

## The defect chain (five RED banks + the r363 oracle record, one root cause per re-leg)

| Bank            | RED                                            | Root cause → fix |
|-----------------|------------------------------------------------|------------------|
| r358 dense      | dense PLE death (no ngram weight_scale)        | the 20.5 GB table cannot be dense → r358b the paged NVMe store |
| r358b paged     | paged boot, experts built without block scales | `--quantization fp8` CLI override NULLIFIED the parsed scheme + the W8A16-rename crutch → r358c removed both, r359 the crutch-free p74b re-cut |
| r359 compile    | dynamo ConstraintViolationError at aot_compile | bare ARC_GRAPH=0 passed NO --compilation-config → r360 the qwen4 eager `mode:none` posture |
| r360 dtype      | hyperconnection.py:144 Half != BFloat16        | the qwen38 float16 default leaked into the qwen4 boot → r362 UNSET `ARC_DTYPE` = checkpoint-native |
| r362 timeout    | first /v1/completions: sample_tokens RPC timeout, EngineDeadError | the fused kernel's 512-rank static_range unroll = minutes-long lazy compile at request time → r363 the runtime-rank bound (compile PROVEN: max first call 14.16 s, later cells sub-second) |
| r363 oracle (probe record) | bit-exact RED at rows 1088 x block_topk 512 (census short, fill junk, nondeterminism) | the probe17 signature at scale → r364 first-serve on the known-correct torch chain; the fused kernel is its own rung (r365: A characterization / D static-strip / E barrier / F selection-split / B the pre-r363 static-512 branch decider) |

## Bank contents

- `serve.log` (redacted), `boot.txt`, `leg.log` — the full boot + gates
- `probe.out` — the three PROMPT_OK generations + the Paris answer
- `wiring_evidence.txt`, `probe.sha256`, `ram_before/after.txt`,
  `markers.txt`, `kernel_faults.txt` (0), `iexp_env_count.txt` (0 —
  container env; the serve-process r364 export is proven by the
  topk=chain line + the fused count + PROMPT_OK), `w14_restore.log`
- `red_banks/` — the five RED legs pulled from their rig homes
  (immutable evidence, now redacted here):
  - `r358_dense_red/` — rig home `/root/build/p74_r358_firstserve_dense_red`,
    dir sha256-prefix `530bd41d3e2fd656` (11 files, 112K)
  - `r358b_paged/` — rig home `/root/build/p74_r358_firstserve`,
    dir sha256-prefix `0498f7fbad4117bd` (12 files, 108K)
  - `r359_compile/` — rig home `/root/build/p74_r359_firstserve_p74b`,
    dir sha256-prefix `85f185e2605d0ea1` (12 files, 152K)
  - `r360_dtype/` — rig home `/root/build/p74_r360_firstserve`,
    dir sha256-prefix `789e614ed0cbe533` (12 files, 144K)
  - `r362_timeout/` — rig home `/root/build/p74_r362_firstserve`,
    dir sha256-prefix `5d81a43e870570c6` (12 files, 140K)
  - (the rig homes keep the ORIGINAL unredacted bytes — the digests
    above were taken pre-redaction and identify the rig-side originals)
- The r363 GPU-oracle probe evidence stays at its rig home
  `/root/build/logs/r363_probe_20261205_173023` (run 3, the RED that
  characterized the kernel defect and drove the r364 posture).

## Next rungs

1. **r365** — the fused-kernel scale-differential probe (staged on the
   rig, md5s verified): A/D/E/F/B variants, then the kernel fix + the
   p74c re-cut + the fused-path re-leg (`ARC_QSA_FUSED=1`).
2. **P7.5** — the PLE host-offload leg.
3. **P7.6** — the KV-dtype sweep (nvfp4 KV + fp8 indexer), then the
   online-quant parity (mxfp4/W4A16), MTP k=3, LMCache interop, the
   compile lane, multimodal — then the full battery and the cert under
   the unchanged precondition (gemma MX + LMCache lanes green).
