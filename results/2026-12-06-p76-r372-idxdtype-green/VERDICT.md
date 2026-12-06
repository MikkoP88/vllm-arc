# VERDICT — r372 the P7.6 IDX-DTYPE A/B leg (GREEN, corrected re-proof)

- **Leg**: `r372_idxdtype_ab.sh` — the two-cell A/B runner. The RUN's
  bytes were the PR #345 form (md5 `729da1adbb7b0c8c69560a724489b5fe`,
  shipped md5-verified by `tools/ar/r372_ship_p74e.sh`); the committed
  bytes after this close-out carry the **r372a probe-harness fix** (the
  gate-pattern byte-form defect below — the engine, the image, and every
  recorded value are IDENTICAL between the two forms).
- **Image**: `vllm-arc:v0.30.0-b70-p74e` — the r372 build (manifest:
  `p74e_fork_sha=319252535c2f6f4a91eff7007c81ae550ed03528`, built_by=r372,
  parent pin `p74d_fork_sha=0bb0040a`; the build's in-image assert re-proved
  the resolver/record FORM on the INSTALLED bytes: P74E_BYTES_OK 1 file
  byte-identical, the 8 FORM keys, the resolve arithmetic on synthetic
  environ values — unset→bfloat16/auto, fp8/fp8_e4m3→float8_e4m3fn,
  garbage→ValueError never a silent fallback — py_compile over the 18-file
  qwen4 tree, the registration/adapter chain).
- **Serve build**: `tools/serve_arc_b70.sh` r372 (md5
  `e344f6fa95a20a626416155eab87a0bf` — the set-gated ARC_INDEXER_KV_DTYPE
  knob + the exec-block ride + the `idxdtype=` posture field; verified on
  the rig by the leg's SERVESCRIPT gate).
- **Model**: `/models/qwen4-35b-a3b-fp8` served as `qwen4-35b-a3b-fp8`
  (TP2, text-only, TRUE eager, checkpoint-native quant/dtype, the r370
  fp8-KV champion + the r367 fused-topk + the r369 15 GiB whole-table PLE
  tier — every posture rides along unchanged).
- **Leg window**: 2026-12-06T13:52:38Z → 14:17:26Z (verdict); W14
  restored GREEN at 14:21:53Z (`W14_FINAL rc=0`: HEALTH_OK + one real
  generation GEN_OK — the CLEAN recipe, `r262_w14_restore.sh`, stale-baton
  dirs removed 0, GPU-free 43MiB both devices).

```
R372_IDXDTYPE_VERDICT RED GATE_FAIL=1 CELL_A=fp8idx_tokens_574619 CELL_B=bf16idx_tokens_543162 2026-12-06T14:17:26Z
W14_FINAL rc=0 evidence=/root/build/logs/w14_restore_20261206_141726
```

The verdict line is banked VERBATIM — the honest first-run record. The
one GATE_FAIL is the leg's own gate-pattern defect (the two-run law,
below); every ENGINE gate was green in that same run, and the corrected
re-proof over the SAME banked boot logs (below) turns the tally green
without re-running anything.

## The two-run record (the r371 law: probe-harness defects fixed and re-proven, never hidden)

Run 1's single RED: `R372_IDXD_RECORD: FAIL (fp8 records='0' default
records='0')`. The gate pattern expected the MENU STRING
(`compressed=fp8_e4m3`) while the engine record truthfully renders the
RESOLVED torch dtype — `str(dtype)` minus the `torch.` prefix =
`compressed=float8_e4m3fn` — so the pattern matched nothing and both
counters read 0. **The engine and the image were correct**: the banked
`serve.log` held the fp8 record x2 worker ranks from the very boot the
gate was reading (`serve.log:185/186`, 13:54:12). The same latent defect
sat in cell B's fp8 zero-check (its pattern could never match the real
byte form, so its 0 was vacuous in run 1 — the carrier-collision blind
spot). Both patterns are fixed in the committed leg script (the r372a
edit) and the corrected arithmetic was re-run over the SAME BANKED logs
— the boots were not re-run; the recorded values are the proof:

```
== corrected cell-A record gate (the resolved-dtype byte form): 2
== cell-A auto/default records (must be 0):                    0
== corrected cell-B fp8 zero-check (the real byte form):       0
== cell-B default records (must be 2):                         2
== cell-A total "QSA indexer cache:" lines:                    2   (no other form)
```

Corrected tally: **GREEN, GATE_FAIL=0** — 2 fp8 constructions, zero
default fallbacks in cell A; 2 default constructions, zero fp8 records
in cell B.

## What this rung proves (plan P7.6, the fp8-QSA-indexer lane)

The recipe's model-native `indexer_kv_dtype fp8` semantic
(`--attention-config.indexer_kv_dtype fp8`, captured verbatim from
recipes.vllm.ai/Qwen/Qwen4-35B-A3B) — carried on our pinned wheel as the
family-neutral env knob, since the wheel has no `--attention-config`
surface — now lands END-TO-END on real weights over real pages: the
fp8 compressed cache boots, serves, and selects, proven at the ENGINE by
the layer's own voice, with the default-identity cell proving the knob
unset changes nothing. The r371 form probe (FORM_PICK=implicit, zero
kernel edits — the shipped `_store_qsa_rows_kernel`/`_qsa_mqa_paged_kernel`
carry fp8 storage bit-exact) plus this leg close the lane's fp8 rung.

### Cell A — the fp8 indexer posture (ARC_INDEXER_KV_DTYPE=fp8)

THE RUNG'S OWN GATES, all from the RECORDED engine lines:

- `R372_IDXD_BOOT_OK` — `bootA.txt`: the `ARC_SERVE_P7` posture line
  renders `idxdtype=fp8` (the serve layer resolved the knob; the exec
  block rode `$IDX_DTYPE_EXPORT`).
- **The construction record x2 worker ranks** (the corrected gate): the
  layer-voice line `QSA indexer cache: raw_key=bfloat16
  compressed=float8_e4m3fn source=fp8` from BOTH `Worker_TP0 pid=739` and
  `Worker_TP1 pid=740` at `[indexer_qsa.py:222]`, 13:54:12 — the r369
  ple_nvme.py precedent (vllm's own logger object, INFO formatted from
  worker processes), ZERO `source=auto` lines, and exactly 2 total
  `QSA indexer cache:` lines (no construction resolved anything else).
  Full lines banked in `idx_records_cellA.txt`.
- `R372_IDXD_ENV_OK` — the serve PROCESS environ carries
  `VLLM_QSA_INDEXER_KV_DTYPE=fp8` (process_idx_env.txt: pid 13
  comm=vllm, alongside VLLM_PLE_CACHE_GB=15 + IEXP_QSA_FUSED_TOPK=1 —
  the front-end half; the record above is the engine-side half).
- `R372_IDXD_ENVWARN_OK` — serve.log:25: the envs.py
  `Unknown vLLM environment variable detected:
  VLLM_QSA_INDEXER_KV_DTYPE` warning x1 (the wheel's env checker sees
  the family-neutral env — expected, never a gate on the engine side).
- `R372_KV_POOL_OK` — `serve.log:238`: **XPU KV cache 574,619 tokens**
  (x2 ranks, 13:55:00) >= the 500,000 regression band; the fp8 compressed
  cache frees device bytes back to the main KV pool.
- The cell A text battery (the r149 3-prompt temp-0, logprobs=1): 3x
  PROMPT_OK, LP_NAN 0 + LP_N>=1 every prompt, Paris present — the
  fail-loud r301 form (silent on pass), `probe_cellA.out` banked with
  its PROMPT_FULL records.

The full posture set rides green: SKIN (family=qwen4 native),
QUANT/DTYPE checkpoint-native (flags omitted; engine
`dtype=torch.bfloat16`), COMPILE=none TRUE eager, KVD_ECHO
`kv_cache_dtype=fp8_e4m3` x1 + the cache.py fp8 store line x1 (the r370
champion main-KV posture), MAMBA fp16 + the 1088/1.49% align lines x2,
LAYERLOG the 15 GiB tier `cache_pages=3932160` x2 with zero 8 GB
defaults, TOPK fused `_qsa_topk_expand` x1 — the fixed fused kernel
stays live over the fp8 indexer storage.

### Cell B — the default-identity cell (ARC_INDEXER_KV_DTYPE unset)

The same image, the same posture, the ONE axis changed:

- `R372_CELLB_IDXD_BOOT_OK` — `idxdtype=default` on the P7 line (the
  unset knob resolved to the donor default).
- `R372_CELLB_RECORD_OK` — the record x2: `compressed=bfloat16
  source=auto` (`serveB.log:184/185`, 14:06:36) — the byte-identical
  donor default, proven at the engine; the corrected real-form
  zero-check: 0 `compressed=float8_e4m3fn` lines in serveB.log.
- `R372_CELLB_ENVLEAK_OK` — the process environ census over 4
  serve/EngineCore processes (pids_seen=4, never vacuous): ZERO
  `VLLM_QSA_INDEXER_KV_DTYPE` lines — the unset knob exports NO line
  (the ARC_PLE_CACHE_GB set-gated precedent holds).
- `R372_CELLB_POOL_OK` — **543,162 tokens** — EXACTLY the r370 baseline
  reproduced byte-stable: the default path's pool arithmetic is
  undisturbed by the edit.
- `R372_CELLB_TEXT_OK` — 3x PROMPT_OK on the default cell.

### The A/B measurement (the rung's deliverable)

- **The pool delta, MEASURED**: `idx_pool_delta=31457 tokens` (A=574,619
  fp8-indexer vs B=543,162 bf16-indexer) — **+5.79% main-KV capacity**
  from halving the compressed side-cache's element bytes. The knob's
  contribution is now a recorded number, not a promise.
- **The cross-cell temp-0 diff** (`idxdtype_compare.txt`): DIVERGED
  per-prompt — expected (different storage numerics); both sides
  coherent substantive answers. The RECORD, never a gate (the r369
  cross-image law).

## Gates (GATE_FAIL is a count; the corrected tally GREEN = zero)

| Gate | Result |
| --- | --- |
| R372_MANIFEST_OK (p74e @ 31925253, r372 build, p74d parent) | OK |
| R372_SERVESCRIPT_OK (e344f6fa, the CHANGED r372 serve build) | OK |
| R372_PLE_STORE_OK (int6 15,360,344,064 B + scales 1,280,028,672 B) | OK |
| R372_IDXD_BOOT_OK / SKIN / QUANT / DTYPE (cell A posture) | OK |
| R372_BOOT_OK / IDENTITY_OK (cell A health-200 14:04:06Z) | OK |
| R372_COMPILE_OK / DTYPE_OK (TRUE eager + torch.bfloat16) | OK |
| R372_KVD_ECHO_OK / KVD_STORE_OK (the r370 fp8 main-KV champion rides) | OK |
| R372_MAMBA_DTYPE_OK (float16 + 1088/1.49% align x2) | OK |
| R372_LAYERLOG_OK (15 GiB tier x2, zero 8 GB defaults) | OK |
| **R372_IDXD_RECORD_OK (fp8 record x2, zero auto — corrected re-proof)** | **OK** (run 1: the pattern defect, FAIL) |
| R372_IDXD_ENV_OK (VLLM_QSA_INDEXER_KV_DTYPE=fp8 in the process environ) | OK |
| R372_IDXD_ENVWARN_OK (envs.py warning x1) | OK |
| R372_KV_POOL_OK (cell A: 574,619 >= 500,000) | OK |
| R372_TOPK_FUSED_OK (_qsa_topk_expand x1 over fp8 storage) | OK |
| Cell A text battery (3x PROMPT_OK + LP_NAN 0 + Paris; fail-loud form) | OK |
| R372_CELLB_IDXD_BOOT/BOOT/IDENTITY (default cell 14:16:20Z) | OK |
| **R372_CELLB_RECORD_OK (auto record x2 + the corrected fp8 zero-check)** | **OK** |
| R372_CELLB_ENVLEAK_OK (4 processes, zero idx-env lines) | OK |
| R372_CELLB_POOL_OK (543,162 = the r370 baseline byte-stable) | OK |
| R372_CELLB_TEXT_OK (3x PROMPT_OK on the default cell) | OK |
| R372_RAM_OK / R372_KHEALTH_OK (zero oom/kill, zero kernel faults) | OK |
| R372_W14 restore (rc=0, HEALTH_OK + GEN_OK, the CLEAN recipe) | OK |

## Bank contents (30 files pulled, born-redacted)

`bootA.txt`/`bootB.txt` (the two posture echoes),
`serve.log`/`serveB.log` (the full engine logs for BOTH cells),
`idx_records_cellA.txt`/`idx_records_cellB.txt` (THE rung's record
captures), `process_idx_env.txt`/`process_idx_envB.txt` (the environ
halves), `probe_cellA.out`/`probe_cellB.out` (+ `probe.out` the cell-B
copy, all with PROMPT_FULL records + sha256 sidecars),
`idxdtype_compare.txt` (the A/B diff record),
`kv_pool_cellA.txt`/`kv_pool_cellB.txt` (the pool arithmetic pair),
`fused_kernel_lines.txt`, `ple_tierlog_lines.txt`,
`wiring_evidence.txt`, `markers.txt`, `ram_before/after_bootA/
between_cells/after.txt`, `ctr_stats_cellA.txt` (empty by ordering, the
r370 convention), `oom_scan.txt`, `kernel_faults.txt`,
`w14_restore.log`, `leg.log`.

## Tools cite

`tools/ar/r372_ship_p74e.sh` + `tools/ar/r372_build_p74e.sh` +
`tools/ar/r372_idxdtype_ab.sh` — the PR #345 trio at f27f6c39, plus the
r372a gate-pattern fix to the leg runner landed in THIS close-out (the
committed bytes carry the corrected resolved-dtype byte forms).

## NEXT

The P7.6 parity ladder continues per the owner directives (plan
P7.6/P7.6b): the MX KV lanes (mxfp4/mxk8v4/mxfp8 — the QSA backend menu +
the in-trunk mx_kv machinery), then P7.6b online-quant parity (the AMD
MI350X `{"moe":"mxfp4"}` expert-scoped pattern) — then P7.7 MTP k=3.
