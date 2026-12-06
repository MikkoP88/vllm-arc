# P7.5b PLE LAYER-VOICE — the whole-table posture proven at the ENGINE by the recorded value (the r368 instrument finding's remedy closes)

**2026-12-06, leg r369, image `vllm-arc:v0.30.0-b70-p74d` (the r369
build on the `0bb0040a` content commit = p74c + the 1-file
`offload/ple_nvme.py` overlay, PR #339; built `04:27:21Z`, docker build
only, W14 undisturbed), serve script `6d048b02cf17ea615e0c6a685b1447a0`
(UNCHANGED, the r368 build — the leg adds nothing to the posture), runner
`r369_ple_layerlog_releg.sh` (md5 `0095d95b32cf11a5660116be0d3d0bc1`).**

```
R369_PLELAYERLOG_VERDICT GREEN GATE_FAIL=0 2026-12-06T04:40:51Z
W14_RESTORE rc=0 2026-12-06T04:45:26Z (HEALTH_OK 04:45:19Z + GEN_OK)
```

The rung closes the r368 bank's one honest gap the only reliable way —
the consumer's own voice. `PleNvmePager.__init__` now prints its
resolved cache tier at construction, and the gate reads the RECORDED
VALUE from serve.log (the end-to-end telemetry law — never an inferred
environ):

```
serve.log:181 (Worker_TP0 pid=740) INFO 12-06 04:29:52 [ple_nvme.py:138] PLE paged tier: ple_ngram.int6 cache_pages=3932160 cache_gb=15.0 page_size=4096
serve.log:182 (Worker_TP1 pid=741) INFO 12-06 04:29:52 [ple_nvme.py:138] PLE paged tier: ple_ngram.int6 cache_pages=3932160 cache_gb=15.0 page_size=4096
```

**2 constructions resolved the whole-table 15 GiB tier
(`cache_pages=3932160` — one PLE n-gram module per worker rank), ZERO
resolved the 8 GB donor default (`cache_pages=2097152` count 0, the
discriminator).** The 15 GiB whole-table claim at the engine —
unproven AND un-refuted in the r368 bank — is now proven from the
layer's own voice, formatted vllm-namespace INFO from BOTH worker
processes exactly as root-caused (the banked `model_runner.py:396`
proof class; a `__name__`-scoped logger would have surfaced nothing at
INFO level — the lastResort WARNING-only mechanism, the
`expert_offload.py:687` law).

The champion posture rode along unchanged and green: `ARC_SERVE_P7
textonly=1 compile=none topk=fused plecache=15g` (boot.txt, resolved
04:28:37Z), health-200 at 04:39:47Z (an 11-minute boot), three real
generations through the fused selection (the `_qsa_topk_expand_kernel`
jit_monitor line at serve.log:373), zero oom/kill, zero kernel faults,
the RAM budget banked (377 GB total / 280 GB available before the leg,
358 GB after boot — the same shape as r368), and the W14 incumbent
restored healthy by the EXIT trap (HEALTH_OK 04:45:19Z + one real
generation " Helsinki, which is also the country's").

- **PROMPT_OK (309 ch / LP_N 64)** — "Paris is the capital and most
  populous city of France. It serves as the country's primary
  political, economic, and cultural center, housing major national
  ins…" (LP_NAN 0)
- **PROMPT_OK (198 ch / LP_N 64)** — "The Fibonacci sequence is defined
  such that the first two numbers are 0 and 1…" (LP_NAN 0)
- **PROMPT_OK (298 ch / LP_N 64)** — "Three elements that exist as
  gases at room temperature are helium (He), neon (Ne), and argon
  (Ar)…" (LP_NAN 0)

## The cross-image generation observation (recorded honestly, not gated)

The battery texts differ from the r368 bank in two of three tails:
Fibonacci is **byte-identical across the p74c→p74d image change**
(198 ch / LP_N 64 both banks — the strongest corroboration that the
log-only overlay does not change generation math), while Paris
diverges at the token-52 EOS decision (r368: EOS at 52 tokens, 262 ch,
LP_N 52; r369: the full 64-token budget, 309 ch) and noble-gases
diverges mid-continuation (~char 158: "characterized by their" vs
"characterized by havin", 300 vs 298 ch). Both divergent texts share
their r368 prefix and stay on-topic and correct. Cross-IMAGE temp-0
identity is not a gate and not claimed anywhere: the r367↔r368
byte-identity claim was same-image cross-boot (two boots of p74c),
which holds; a different image's construction differences (the
module-level import order, the content-addressed JIT cache state) sit
in the argmax tie-sensitivity class — the same class the r366b oracle
documented for the device topk's sort network. The overlay touched
only the log line; every other file in the image is byte-identical
(the build's P74D_BYTES_OK), and the gate that matters for behavior —
the fused-selection path — re-proved live with the identical kernel
forms.

## The leg's full gate set (the r368 champion posture + the layer-voice axis)

| Gate | Result | Proof |
|------|--------|-------|
| R369_MANIFEST_OK | GREEN | p74d_fork_sha=0bb0040a + built_by=r369 + parent p74c_fork_sha=0c1d9347 + the installed-kernel FORM check (qsa.py three-region guard) + the installed-layerlog FORM check (the `logger.info` call form in the installed ple_nvme.py) |
| R369_SERVESCRIPT_OK | GREEN | 6d048b02… the UNCHANGED r368 build, md5-pinned |
| R369_PLE_STORE_OK | GREEN | /pleoffload_q4a3b: int6 15,360,344,064 B (= 3,750,084 whole 4 KiB pages) + scales 1,280,028,672 B, exact |
| R369_SKIN_OK | GREEN | family=qwen4 tmpl=<native> rp=<none> tp=<none> + textonly=1 |
| R369_QUANT_OK | GREEN | quant=<config-driven> (flag omitted, checkpoint-native) |
| R369_COMPILE_OK | GREEN | compile=none (boot) + CompilationMode.NONE (engine) — TRUE eager |
| R369_DTYPE_OK | GREEN | dtype=<config-driven> (boot) + dtype=torch.bfloat16 (engine) |
| R369_TOPK_FUSED_OK | GREEN | topk=fused (boot) + 1 `_qsa_topk_expand` jit_monitor line at serve.log:373 + 3x PROMPT_OK through it |
| R369_PLECACHE_BOOT_OK | GREEN | plecache=15g on the pre-launch ARC_SERVE_P7 line (the posture resolved) |
| R369_BOOT_OK | GREEN | health-200 at 04:39:47Z, EngineCore alive |
| R369_IDENTITY_OK | GREEN | qwen4-35b-a3b-fp8 on /v1/models |
| **R369_LAYERLOG_OK** | **GREEN** | **THE RUNG'S OWN GATE, on the recorded value: 2x `PLE paged tier: ple_ngram.int6 cache_pages=3932160 cache_gb=15.0 page_size=4096` (serve.log:181/182, one per worker) + 0x `cache_pages=2097152` — the whole-table tier at the engine, from the layer's own voice** |
| R369_PLECACHE_ENV_OK | GREEN (corroborating) | the front-end process environ carries VLLM_PLE_CACHE_GB=15 + VLLM_PLE_NVME_DIR=/pleoffload + IEXP_QSA_FUSED_TOPK=1; demoted to corroborating since r369 — the primary engine-side proof is the recorded tierlog |
| R369_PLE_ENV_OK / R369_PLE_CACHE_ENVWARN_OK | GREEN | both envs.py warnings x1 in serve.log |
| R369_TEXT_OK | GREEN | 3x PROMPT_OK, LP_NAN 0, LP_N>=1 per prompt, P1 Paris, no traceback |
| R369_RAM_OK | GREEN | oom/kill dmesg scan 0 at/after the leg mark; free before/after-boot/after + docker stats at boot and post-battery BANKED |
| R369_KHEALTH_OK | GREEN | zero kernel-fault dmesg lines |
| R369_W14_RESTORE_OK | GREEN | trap restore rc=0 (HEALTH_OK 04:45:19Z + GEN_OK) |

## The build record (p74d, in-image asserts all green)

`p74d_build.log`: the base-image manifest refusal held (p74c parent
pin), the staged-tarball md5 gate passed, the FORM preflight over the
extracted bytes passed BEFORE the build spent anything, and the
in-image assert proved against the image's OWN INSTALLED bytes —
P74D_BYTES_OK (1 file installed byte-identical), P74D_LAYERLOG_FORM_OK
(the five byte-form keys: the vllm-logger import, the 8-space
`logger.info(` call, the 12-space tierlog message, the PageLRU anchor,
the header rewrite record — each exactly x1),
**P74D_TIERLOG_RESOLVE_OK** (the tier arithmetic proven CPU-only
against the installed code: `from_env` on synthetic dicts — 15 →
`cache_bytes=16106127360` → `cache_pages=3932160`, the default →
`2097152`, and the rendered line byte-identical to
`PLE paged tier: ple_ngram.int6 cache_pages=3932160 cache_gb=15.0
page_size=4096`), P74D_PYCOMPILE_OK (the overlay + the whole 18-file
qwen4 tree), P74D_REGISTRATION_OK + P74D_ADAPTER_OK (the inherited
chain re-proves), and P74D_PLENVME_IMPORT_OK (the installed
`offload.ple_nvme` module imports — PleNvmePager + PleCacheConfig +
the vllm logger live; the new module-level import loads in-image).

## Bank contents

- `serve.log` (redacted — one rig-literal address at the
  multiproc_executor mq_connect_ip line :84, see
  `../REDACTION-2026-12-06-p75b.md`), `boot.txt`, `leg.log` — the full
  boot + all gates
- `ple_tierlog_lines.txt` — THE RUNG'S PRIMARY ARTIFACT: the recorded
  tier lines, both workers, with serve.log line numbers (:181/:182)
- `p74d_build.log` — the in-image assert record
- `process_ple_env.txt` — the front-end environ capture (corroborating)
- `probe.out` + `probe.sha256` — the three PROMPT_OK generations
- `fused_kernel_lines.txt` (the jit_monitor line), `wiring_evidence.txt`
  (includes the tierlog grep), `ple_env.txt`, `iexp_env_count.txt` (0 —
  container level), `markers.txt` (`tierlog_15g_lines=2
  tierlog_8g_lines=0`, `oom_lines=0`, `kernel_fault_lines=0`),
  `oom_scan.txt` (0), `kernel_faults.txt` (0)
- `ram_before.txt` / `ram_after_boot.txt` / `ram_after.txt` +
  `ctr_stats_boot.txt` / `ctr_stats_after.txt` — the budget record
- `w14_restore.log` — the EXIT-trap restore (rc=0, HEALTH_OK + GEN_OK)

The rung's tools live in the repo at `de7216e1`:
`tools/ar/r369_ship_p74d.sh`, `tools/ar/r369_build_p74d.sh`,
`tools/ar/r369_ple_layerlog_releg.sh`; the overlay content landed at
`0bb0040a` (PR #339). The pre-redaction original of serve.log stays at
its rig home `/root/build/p75_r369_plelayerlog/`.

NEXT: P7.6 — the qwen4 KV-dtype lane; then P7.6b online-quant, P7.7
MTP k=3, P7.7b LMCache interop, multimodal, the compile lane, P7.8 the
full battery (the steady-state NVMe-read retirement measurement lives
there), P7.9 the cert under the unchanged gemma-MX + LMCache-green
precondition.
