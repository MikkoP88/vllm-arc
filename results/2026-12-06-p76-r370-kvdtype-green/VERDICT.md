# VERDICT — r370 the P7.6 KV-dtype A/B leg (GREEN)

- **Leg**: `r370_kvdtype_ab.sh` (runner md5 `edef93b23f3e565c9d608fc8d634bfb2`,
  shipped by `tools/ar/r370_ship_kvdtype.sh` — md5-verified ship, the serve
  script verified UNCHANGED on the rig at `6d048b02cf17ea615e0c6a685b1447a0`).
- **Image**: `vllm-arc:v0.30.0-b70-p74d` — the r369 champion, UNCHANGED
  (manifest: `p74d_fork_sha=0bb0040a`, `p74d_built_by=r369`, parent pin
  `p74c_fork_sha=0c1d9347`; the installed-bytes FORM preflights passed: the
  r366 three-region kernel guard x1, the r369 layer-voice `logger.info` x1).
  No rebuild, no serve-script change: the KV dtype is the serve arg
  `ARC_KVDTYPE`, family-neutral in the script since r367.
- **Model**: `/models/qwen4-35b-a3b-fp8` served as `qwen4-35b-a3b-fp8`
  (TP2, text-only, TRUE eager, checkpoint-native quant/dtype, the r367
  fused-topk champion + the r368 whole-table PLE tier — every posture
  rides along unchanged).
- **Leg window**: 2026-12-06T08:18:06Z → 08:42:35Z (verdict); W14 restored
  GREEN at 08:47:08Z (`W14_RESTORE rc=0`; HEALTH_OK 08:47:02 + one real
  generation GEN_OK — the CLEAN recipe, `r262_w14_restore.sh`).

```
R370_KVDTYPE_VERDICT GREEN GATE_FAIL=0 CELL_A=fp8_tokens_543162 CELL_B=FIT_bf16_tokens_292022 2026-12-06T08:42:35Z
W14_RESTORE rc=0
```

## What this rung proves (plan P7.6, the KV/indexer dtype leg)

The fp8 KV posture has been the LIVE champion since r367 — every banked
qwen4 serve resolves `kv_cache_dtype=fp8_e4m3` — but no leg gate ever
owned the axis. This leg converts it into a positively-gated,
recorded-value proof (the end-to-end telemetry law: every gate below
reads an engine-recorded line) and closes the lane's dtype decision by
direct A/B measurement on the same image and posture.

### Cell A — the fp8 champion (ARC_KVDTYPE unset = fp8_e4m3)

All posture gates green (skin family=qwen4 native, quant/dtype
checkpoint-native `<config-driven>`, compile=none TRUE eager,
CompilationMode.NONE, dtype=torch.bfloat16, topk=fused x1,
plecache=15g, the 15 GiB tier record `cache_pages=3932160` x2 with zero
8 GB defaults). THE RUNG'S OWN KV GATES, all from the RECORDED lines:

- `R370_KVD_BOOT_OK` — `bootA.txt`: the `ARC_SERVE_KNOBS` line renders
  `kvdtype=fp8_e4m3` (the serve layer resolved the champion dtype).
- `R370_KVD_ECHO_OK` — `serve.log:83`: the EngineCore config echo
  `kv_cache_dtype=fp8_e4m3` (x1).
- `R370_KVD_STORE_OK` — `serve.log:43`: the cache.py line "Using fp8_e4m3
  data type to store kv cache" (x1 — the quantize-at-write path fired).
- `R370_MAMBA_DTYPE_OK` — `serve.log:23`: `mamba_ssm_cache_dtype:
  'float16'` + the GDN-side align lines (`Setting attention block size to
  1088` x2, mamba page padding 1.49%) — the hybrid state axis recorded.
- `R370_KV_POOL_OK` — `serve.log:235`: **XPU KV cache 543,162 tokens,
  2.07x** concurrency at 262,144 (the pool band: >= 500,000; the r369
  baseline 543,162 reproduced EXACTLY — byte-stable pool arithmetic).
  `Available KV cache memory: 3.02 GiB` (serve.log:234).
- `R370_TEXT_OK` — the r149 3-prompt temp-0 battery, logprobs=1 on every
  request: 3x PROMPT_OK, LP_NAN=0, LP_N>=1 all three, Paris present.

### Cell B — the bf16 comparison (ARC_KVDTYPE=auto), the measurement

The same image, the same posture, the ONE dtype axis changed
(`kvdtype=auto` on the KNOBS line — `R370_CELLB_KVD_BOOT_OK`). Outcome:
**FIT** — the bf16 pool holds max_model_len 262,144 at the standard
0.8 utilization:

- `serveB.log:234`: **XPU KV cache 292,022 tokens, 1.11x** concurrency
  (the recorded value).
- `R370_CELLB_KVD_OK` — the discriminator's clean side:
  `kv_cache_dtype=auto` echo (x1) AND zero "Using fp8_e4m3 ... store kv
  cache" lines — cell B genuinely ran BF16 KV.
- `R370_CELLB_TEXT_OK` — 3x PROMPT_OK, LP_NAN=0, Paris present: the bf16
  path generates.

**The capacity ratio MEASURED: 543,162 (fp8) / 292,022 (bf16) = 1.86x**
(serve.log:235 vs serveB.log:234, the two engine-recorded pool lines —
not derived arithmetic). Per-token byte arithmetic agrees in direction:
main-KV fp8 = 10 QSA layers x 2 x 1 head/rank x 256 x 1 B = 5,120
B/token/rank vs 10,240 at bf16 (the QSA indexer side-caches stay BF16
in BOTH cells — 320 B/token — so the pure dtype share ratios 2.00x and
the fixed shares pull the observed to 1.86x; the bank holds the
observed pair as the record).

### The A/B temp-0 divergence record (honest, never a gate)

`kvdtype_compare.txt`: the 3-prompt temp-0 generations DIVERGED on all
three prompts between the cells — same semantic answers (Paris → Paris;
noble gases helium/neon/argon in both; a Fibonacci definition in both),
different token streams (fp8: "0, 1, 1, 2, ..." vs bf16: "1, 1, 2, 3,
..."; the bf16 Paris answer appends "\n\nFinal answer: Paris."). This
is the quantization-noise class the r369 cross-IMAGE law already
named: cross-dtype temp-0 identity is NOT a claim and NOT gated; the
semantic correctness gates (PROMPT_OK x3, LP integrity, Paris) hold on
BOTH cells. The diff is banked verbatim.

## The lane's dtype decisions (the P7.6 record; see findings_p76.txt)

1. **fp8 KV — VALIDATED as the champion posture** (cell A's own gates +
   the cell B comparison: 1.86x capacity at equal posture). The plan's
   P7.0 line "KV is NOT the binding constraint at fp8" holds at the
   262,144 window (2.07x concurrency).
2. **nvfp4 KV — CLOSED (owner directive 2026-12-06)**: the fork and the
   Intel GPUs cannot support nvfp4 — no measurement owed, no reopen on
   Xe2 (the QAT-native recipe posture would cut main-KV ~1.78x, but
   KV is not binding at the 262,144 window; the 1M-window posture is
   not the lane's target). The Xe3 clause (the same directive's
   quality-bar): an Xe3-class device with the missing kernel class
   re-opens the decision FOR THE OWNER — the close is recorded with
   its hardware condition, never silently hard-coded dead.
3. **The parity ladder the directive adds** (all in plan P7.6/P7.6b now):
   the fp8 QSA indexer (compressed-cache-only, the upstream reference
   form), the MX KV lanes (mxfp4/mxk8v4/mxfp8 — the in-trunk mx_kv
   machinery + the QSA backend menu), and P7.6b online-quant parity
   (the AMD MI350X expert-scoped pattern: `{"moe":"mxfp4"}` over the
   staged FP8 checkpoint + the W13 draft arm at P7.7).

## Gates (GATE_FAIL is a count; LEG_VERDICT GREEN = zero)

| Gate | Result |
| --- | --- |
| **R370_KVD_BOOT_OK** (kvdtype=fp8_e4m3 on the KNOBS line) | OK |
| **R370_KVD_ECHO_OK** (EngineCore kv_cache_dtype=fp8_e4m3 x1) | OK |
| **R370_KVD_STORE_OK** (cache.py fp8 store line x1) | OK |
| **R370_MAMBA_DTYPE_OK** (mamba_ssm float16 + align lines x2) | OK |
| **R370_KV_POOL_OK** (543,162 >= 500,000 band; 2.07x) | OK |
| **R370_CELLB_KVD_OK** (kv_cache_dtype=auto x1 + ZERO fp8 store lines) | OK |
| **R370_CELLB_TEXT_OK** (3x PROMPT_OK on the bf16 cell) | OK |
| R370_MANIFEST_OK (p74d @ 0bb0040a, r369 build, parent pin) | OK |
| R370_SERVESCRIPT_OK (6d048b02, the unchanged r368 build) | OK |
| R370_PLE_STORE_OK (int6 15,360,344,064 B + scales 1,280,028,672 B) | OK |
| R370_LAYERLOG_OK (tier cache_pages=3932160 x2, zero 2097152) | OK |
| R370_TOPK_FUSED_OK (topk=fused + _qsa_topk_expand x1) | OK |
| R370_PLECBOOT_OK (plecache=15g on the P7 line) | OK |
| R370_SKIN_OK (family=qwen4 native, textonly=1) | OK |
| R370_QUANT_OK (quant=<config-driven>, flag omitted) | OK |
| R370_COMPILE_OK (compile=none + CompilationMode.NONE) | OK |
| R370_DTYPE_OK (dtype=<config-driven> + dtype=torch.bfloat16) | OK |
| R370_BOOT_OK / IDENTITY_OK (cell A health-200 + served name) | OK |
| R370_TEXT_OK (3x PROMPT_OK + LP_NAN 0 + LP_N>=1 + Paris) | OK |
| R370_CELLB_KVD_BOOT/BOOT/IDENTITY (the comparison cell's posture) | OK |
| R370_RAM_OK (zero oom/kill dmesg lines at/after the mark) | OK |
| R370_KHEALTH_OK (zero kernel-fault dmesg lines at/after the mark) | OK |
| R370_W14_RESTORE (rc=0, HEALTH_OK + GEN_OK via the CLEAN recipe) | OK |

## Bank contents (26 files pulled, born-redacted)

`bootA.txt`/`bootB.txt` (the two posture echoes), `serve.log`/
`serveB.log` (the full engine logs for BOTH cells), `probe_cellA.out`/
`probe_cellB.out` (+ `probe.out` cell-B copy, all with PROMPT_FULL
records), `kvdtype_compare.txt` (the A/B diff), `kv_pool_cellA.txt`/
`kv_pool_cellB.txt` (the pool arithmetic pair), `fused_kernel_lines.txt`,
`ple_tierlog_lines.txt`, `wiring_evidence.txt`, `markers.txt`,
`ram_before/after_bootA/between_cells/after.txt`, `ctr_stats_*`
(captured post-removal — the container-stats captures after each cell's
`docker rm -f` are empty by ordering; the RAM trio + the docker stats at
restore time are the budget record), `oom_scan.txt`, `kernel_faults.txt`,
`w14_restore.log`, `leg.log`.

## Tools cite

`tools/ar/r370_kvdtype_ab.sh` + `tools/ar/r370_ship_kvdtype.sh` (this
increment's committed bytes).

## NEXT

The P7.6 follow-on rungs per the owner directives (plan P7.6/P7.6b):
the fp8 QSA indexer lane, the MX KV lanes, then P7.6b the online-quant
parity leg (the AMD MI350X expert-scoped pattern) — then P7.7 MTP k=3.
