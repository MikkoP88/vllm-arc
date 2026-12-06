# P7.5 PLE WHOLE-TABLE-CACHE — the knob landed, the posture resolved, the front-end proven; the engine-side tier size stays UNRECORDED (the instrument finding)

**2026-12-06, leg r368, image `vllm-arc:v0.30.0-b70-p74c` (UNCHANGED — the
cache knob is runtime env; no image ships, no build runs), serve script
`6d048b02cf17ea615e0c6a685b1447a0` (the r368 build — the
`ARC_PLE_CACHE_GB` set-gated pass-through + the `ARC_SERVE_P7
plecache=` posture field), runner `r368_ple_fullcache_releg.sh` (md5
`a49a74a8cbca580566f18d205f59fe69`).**

```
R368_PLEFULLCACHE_VERDICT GREEN GATE_FAIL=0 2026-12-06T03:26:45Z
W14_RESTORE rc=0 2026-12-06T03:31:20Z (HEALTH_OK 03:31:14Z + GEN_OK)
```

The rung's serve vehicle is proven: the 20.5 GB qwen4 n-gram table's
paged posture resolves with the whole-table host-cache budget —
`ARC_PLE_CACHE_GB=15` took at the serve layer (boot.txt:
`ARC_SERVE_P7 textonly=1 compile=none topk=fused plecache=15g`),
the front-end serve process carried `VLLM_PLE_CACHE_GB=15` in its
environ, the PLE machinery constructed live in BOTH workers (the W8j
staging hook lines + the `ple_nvme.py:225` scales-read warnings in
Worker_TP0/739 and Worker_TP1/740), the engine booted healthy on the
unchanged p74c image, THREE REAL GENERATIONS came back coherent
through the r367 champion posture, and the RAM budget is banked:
377 GB total / 280 GB available before the leg, 358 GB available
after boot — the demand-grown tier's 15 GiB ceiling is ~5 % of
available, zero oom/kill dmesg lines at/after the leg mark.

- **PROMPT_OK (262 tok)** — "Paris is the capital and most populous
  city of France. It serves as the country's primary political,
  economic, and cultural center, housing major national ins…" (LP_N
  52, LP_NAN 0 — byte-identical to the r367 leg's Paris generation,
  temp-0 cross-boot reproducibility with the fused kernel live both
  times)
- **PROMPT_OK (198 tok)** — "The Fibonacci sequence is defined such
  that the first two numbers are 0 and 1…" (LP_N 64, LP_NAN 0)
- **PROMPT_OK (300 tok)** — "Three elements that exist as gases at
  room temperature are helium (He), neon (Ne), and argon (Ar)…"
  (LP_N 64, LP_NAN 0)

## The leg's full gate set (the r367 champion posture + the PLE-cache axis)

| Gate | Result | Proof |
|------|--------|-------|
| R368_MANIFEST_OK | GREEN | p74c_fork_sha=0c1d9347 + built_by=r367 + parent p74b_fork_sha=3b51130d + the installed-kernel FORM check (three-region guard, indentation-anchored) |
| R368_SERVESCRIPT_OK | GREEN | 6d048b02… the r368 build, md5-pinned |
| R368_PLE_STORE_OK | GREEN | /pleoffload_q4a3b: int6 15,360,344,064 B (= 3,750,084 whole 4 KiB pages) + scales 1,280,028,672 B (reads direct, outside the tier), exact |
| R368_SKIN_OK | GREEN | family=qwen4 tmpl=<native> rp=<none> tp=<none> + textonly=1 |
| R368_QUANT_OK | GREEN | quant=<config-driven> (flag omitted, checkpoint-native) |
| R368_COMPILE_OK | GREEN | compile=none (boot) + CompilationMode.NONE (engine) — TRUE eager |
| R368_DTYPE_OK | GREEN | dtype=<config-driven> (boot) + dtype=torch.bfloat16 (engine) |
| R368_TOPK_FUSED_OK | GREEN | topk=fused (boot) + 1 `_qsa_topk_expand` jit_monitor line at serve.log:371 (the r367 champion rides along) + 3x PROMPT_OK through it |
| **R368_PLECACHE_BOOT_OK** | **GREEN** | **the posture RESOLVED: `ARC_SERVE_P7 textonly=1 compile=none topk=fused plecache=15g` on the pre-launch line** |
| R368_BOOT_OK | GREEN | health-200 at 03:25:38Z (an 11-minute boot), EngineCore alive |
| R368_IDENTITY_OK | GREEN | qwen4-35b-a3b-fp8 on /v1/models |
| R368_PLECACHE_ENV_OK | GREEN (front-end class) | the process capture: pid 13 comm=vllm carries `VLLM_PLE_CACHE_GB=15` + `IEXP_QSA_FUSED_TOPK=1` + `VLLM_PLE_NVME_DIR=/pleoffload` (see the finding below for why this proves the FRONT-END, not the engine) |
| R368_PLE_ENV_OK / R368_PLE_CACHE_ENVWARN_OK | GREEN | both envs.py warnings x1 in serve.log (`VLLM_PLE_NVME_DIR` :26 + `VLLM_PLE_CACHE_GB` :24 — the serve process tree imported vllm.envs with both vars exported) |
| R368_TEXT_OK | GREEN | 3x PROMPT_OK, LP_NAN 0, LP_N>=1 per prompt, no traceback |
| R368_RAM_OK | GREEN | oom/kill dmesg scan 0 at/after the leg mark; free before/after-boot/after-battery + docker stats at boot and post-battery BANKED (the budget record) |
| R368_KHEALTH_OK | GREEN | zero kernel-fault dmesg lines |
| R368_W14_RESTORE_OK | GREEN | trap restore rc=0 (HEALTH_OK 03:31:14Z + GEN_OK " Helsinki, which is also the country's…") |

## THE INSTRUMENT FINDING — the engine-side tier size is UNRECORDED

The leg's one honest gap, found at close-out analysis. The knob's
consumer is `PleCacheConfig.from_env()`
(`vllm_gaudi/xpu/qwen4/offload/ple_nvme.py:51`), read at PLE-layer
construction **inside the workers** — and no instrument of this leg
records the tier the layer actually resolved:

- The process capture
  (`process_ple_env.txt`) shows the FRONT-END (pid 13, untitled)
  carrying all three exec-block exports — but the EngineCore (pid 496,
  py-setproctitle'd) listing shows only `VLLM_PLE_NVME_DIR`. That
  listing contradicts the spawn semantics of this stack (no
  forced-spawn warning in serve.log, so the default FORK method held —
  a fork's env area is a byte-copy of the parent's, which carries all
  three), and it also contradicts the banked r364 behavior (the same
  exec-block export form, `IEXP_QSA_FUSED_TOPK=0`, GOVERNED the
  worker's selection — the torch chain ran, count 0 — so exec-block
  exports demonstrably reach the workers on this stack).
- The cross-check on the live W14 incumbent (same vllm v0.30 pin era,
  its own launcher) shows the same channel violating faithful-record
  semantics in BOTH directions: its EngineCore lists a var its
  front-end's area lacks, and its workers list a var that existed only
  as an in-parent `putenv` — a child's /proc area can contain MORE
  than its parent's under neither fork nor inherit. The `/proc/<pid>/
  environ` channel for py-setproctitle'd engine processes is not a
  faithful record on this stack.
- `ple_nvme.py` has no construction-time log, and the tier is
  demand-grown — a 3-prompt battery touches few pages, so no RAM
  delta discriminates 15 GiB from the 8 GB donor default.

So this bank proves the posture RESOLVED + the front-end environ +
the PLE construction live in both workers + a green eager
boot/battery/restore — but the 15 GiB whole-table claim at the ENGINE
is unproven, and equally un-refuted. The ARC_RPC no-op class is closed
at the FRONT-END process level only. The r369 leg closes the question
the only reliable way — the consumer's own voice: a construction-time
INFO in the PLE layer naming the resolved tier (cache_pages), shipped
via the r367 1-file overlay re-cut pattern, and gated on the recorded
value (`cache_pages=3,932,160` = 15 GiB of 4 KiB pages; the 8 GB
default would print `2,097,152`). Every future boot then proves its
own tier with a boot line, the same way skin/quant/compile/dtype/
topk posture lines already do.

## Bank contents

- `serve.log` (redacted — one rig-literal address at the
  multiproc_executor mq_connect_ip line :84, see
  `../REDACTION-2026-12-06-p75.md`), `boot.txt`, `leg.log` — the full
  boot + all gates
- `process_ple_env.txt` — the /proc environ capture (the finding's
  primary artifact: pid 13 vs pid 496)
- `probe.out` + `probe.sha256` — the three PROMPT_OK generations
- `fused_kernel_lines.txt` — the jit_monitor line (the r367 fused
  posture re-proven live), `wiring_evidence.txt`, `ple_env.txt`,
  `iexp_env_count.txt` (0 — container level), `markers.txt`,
  `oom_scan.txt` (0), `kernel_faults.txt` (0)
- `ram_before.txt` / `ram_after_boot.txt` / `ram_after.txt` +
  `ctr_stats_boot.txt` / `ctr_stats_after.txt` — the budget record
- `w14_restore.log` — the EXIT-trap restore (rc=0, HEALTH_OK +
  GEN_OK)

The rung's tools live in the repo at `1a9d427a`:
`tools/serve_arc_b70.sh` (the r368 build), `tools/ar/
r368_ship_plefullcache.sh`, `tools/ar/r368_ple_fullcache_releg.sh`,
plus the two F6 census re-tells (`tools/ar/r318_reverify.py` +
`docs/envs.md`, the 56 operator-readable count). The pre-redaction
original of serve.log stays at its rig home
`/root/build/p75_r368_plefullcache/`.

NEXT: r369 — the PLE layer-voice tier log + the re-leg that gates on
it (the engine-side proof of the whole-table posture); then P7.6 (the
qwen4 KV-dtype lane).
