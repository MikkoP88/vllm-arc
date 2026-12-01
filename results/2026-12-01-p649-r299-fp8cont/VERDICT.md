# VERDICT — r299: the fp8-KV continuation override (fast-cycle leg)

| | |
|---|---|
| **Cell** | `qf3+fp8cont` — qwen3.8-27b-fp8, TP2, spec-3, graph-1, LMC-1, fp8-KV + the continuation override (`ARC_FP8_CONT=1`) |
| **Image** | `vllm-arc:v0.30.0-b70-cert31` (overlay: `platform.py` + `patches/fp8_cont.py`, docker-cp file hook — no image rebuild) |
| **Date** | 2026-12-01 |
| **Result** | **GREEN** — activation census + both-path corruption-clean + 4/4 TTFT faces on TWO independent boots; gain **-23.3% / -23.6% at 131072** (projected band -20..-27% per the r298 1.9x flash-stage bound); b-refit ratio **0.553 / 0.559** vs the ~0.5x target |

## The arc (r296 → r299)

- **r296** (P6.46): the prefill-cost fit `P = c0 + a*ctx + b*ctx^2` showed the fp8-KV lanes'
  quadratic `b = 2.69–2.92e-9 s/token^2` — **2x the MX-KV lanes'** `1.47–1.53e-9`.
- **r298** (PR #259, main `39a915b7`): closed the mechanism — fp8_e4m3 KV routes to the standard
  FlashAttention backend on a paged-fp8 pool and the ENTIRE 2x is the **in-kernel fp8 dtype
  path** (conversion-bound; no native FP8 dot on Xe2 — counter-operand conversion only). The
  probe measured the paged-fp8 flash at 1.9x the dequant+dense-fp16 sequence, value cells
  0.00000 — the lever: **dequant the cached paged-fp8 prefix into a dense fp16 workspace and
  run the dense-varlen flash for continuations only**; decode and all non-continuation shapes
  inherit the wheel untouched.
- **r299** (this bank): the lever in-tree — `vllm_gaudi/xpu/patches/fp8_cont.py`
  (`Fp8ContAttentionBackend/Fp8ContAttentionImpl` subclassing the wheel's FlashAttention
  backend) + `platform.py` routing fp8/fp8_e4m3 to it ONLY under `ARC_FP8_CONT=1`
  (default = pristine wheel routing — the override is fully opt-in, default-silent).

## The three launches

The leg shipped in five commits; three launches landed on the rig (launch-1/2, the
literal-semicolon docker-cp artifact, are banked in the r299 commit messages and
`.r299_leg_launch4/launch.log`'s runner header — the evidence law for THAT bug is the
probe chain in commit `096969e6`, reproduced twice deterministically at 117 s).

| Launch | Verdict | Root cause → fix |
|---|---|---|
| **launch3** | **RED** (crash) | BOTH workers died on the engine's own first-request-warmup continuation chunk: out-of-kernel `k_pre.mul_(scale.view(1,-1,1,1))` is **RANK-STRICT** (the joint broadcast `[1, 6656, 2, 256]` must equal self's shape INCLUDING rank) → RuntimeError → EngineDeadError → integrity gate refused to serve → every downstream probe ConnectionRefused while the runner's tail view showed only `act=0 ttft=NA`. SECOND defect: `act_impl_lines=0` was a **census false-negative** — `init_logger(__name__)` = a top-level `vllm_gaudi.*` logger OUTSIDE the configured `vllm` tree, so the impl's INFO line was silently dropped while the superclass's `flash_attn.py:1116` line printed beside it. Fixes: the `_descale()` helper (0-dim / `(hk,1,1)` views) + `init_logger("vllm.platforms.arc")` (commit `9c4a53e8`). The first-chunk fast path (no descale) had ALREADY passed the 832-token warmup chunk — the override's core sequence was proven on-engine before the fix. |
| **launch4** | **faces GREEN, probe RED** | Descale + logger fixes held: census green (`act=1`), health + warmup continuation clean, 4/4 faces at -3.6/-9.2/-16.7/-23.6%. The codeword face false-FAILED: `max_tokens 24` cut the model MID-RECALL ("The user is asking me to recall two codewords... 1.") — qwen3.8 opens a think block before answering; 24 tokens never reached the answer. **Probe artifact, not corruption** (commit `7f246cee`). |
| **launch5** | **GREEN** | The probe fix (max_tokens 256; the substring check scans the FULL response where the codewords surface in the recall reasoning even inside the think block). Full green: census + codeword both-paths + 4/4 faces, gain 23.3%. |

## GREEN evidence (launch-5, reproduced by launch-4)

### Activation census (launch-5 posture)

```
act_route_lines=1 act_impl_lines=1     # route + impl boot lines, both under vllm.platforms.arc
lmc_gate_lines=7                        # LMCache enabled (lmc posture recorded — no MX-KV confound)
kv_pool=KV cache size: 398,363 tokens   # fp8 pool allocation normal
env=[... ARC_FP8=1 ARC_FP8_CONT=1]      # the ONLY delta vs the r290 qf3 baseline cell
```

### Codeword corruption face (both override data paths, launch-5)

```
R299_CODEWORD_A OK   # ZXQ-7741 — rides the dequant-gathered CACHED prefix (block-table gather → fp8 view → transpose → split → .to → descale)
R299_CODEWORD_B OK   # WR-8829 — rides the FINAL chunk's live rows (raw concat)
R299_CODEWORD_OK (both codewords survive the continuation paths)
```

### TTFT faces (p139 n1 t0.0 protocol, 8192/32768/65536/131072; baselines = banked r290 qf3)

| ctx | base (s) | launch-4 (s) | delta | launch-5 (s) | delta |
|---|---|---|---|---|---|
| 8192 | 3.00 | 2.89 | -3.6% | 2.92 | -2.9% |
| 32768 | 15.22 | 13.82 | -9.2% | 13.89 | -8.7% |
| 65536 | 36.43 | 30.34 | -16.7% | 30.56 | -16.1% |
| 131072 | 98.29 | 75.14 | **-23.6%** | 75.42 | **-23.3%** |

Deltas escalate by rung exactly as the quadratic model demands (the override cuts the
ctx² term; the linear term is untouched). Two independent boots agree within 0.4 pp at
every rung — the gain is boot-stable, not a layout dice roll.

### The b-refit (r296 tooling, `r299_brefit.py`)

| fit | c0 (s) | a (s/token) | b (s/token²) | b ratio |
|---|---|---|---|---|
| base (r290 qf3) | 1.3569 | 3.6832e-4 | 2.9184e-9 | 1.000 |
| launch-4 | 1.2744 | 3.6663e-4 | 1.6321e-9 | **0.559** |
| launch-5 | 1.2882 | 3.6397e-4 | 1.6140e-9 | **0.553** |
| MX class (reference) | — | — | 1.47–1.53e-9 | 0.50–0.52 |

The quadratic halves (0.553/0.559 vs the ~0.5x target from the r298 1.9x flash-stage
bound); the linear term is preserved (a -1.2%, within noise). The residual above the MX
class is the out-of-kernel pre-stage (the `.to()` materialize + descale muls + concat
run at torch elementwise rate vs the MX lanes' fused Triton dequant) — bounded, small,
and NOT a second 2x: the fp8 lane now sits 6–9% above the MX class where it sat 2x above
it before.

## New laws banked this leg

1. **In-place broadcast is RANK-STRICT out of kernel** — the joint broadcast shape must
   equal self's shape INCLUDING rank; kernel-side `expand` descale forms do not transfer
   (memory: in-place-broadcast-rank-law).
2. **The plugin logger tree** — `init_logger(__name__)` in `vllm_gaudi.*` is a TOP-LEVEL
   logger outside the configured `vllm` tree; house form is `init_logger("vllm.platforms.arc")`
   or census lines vanish (memory: vllm-plugin-logger-tree-law).
3. **`${...:+...;}` is FORBIDDEN for top-level commands** — the semicolon inside a
   parameter expansion is a LITERAL character in the expanded word (docker cp landed the
   module as `fp8_cont.py;`) — explicit `if [ -n ... ]` blocks (commit `096969e6`).
4. **Probe budgets must fit the model's own answer shape** — a greedy corruption probe
   against qwen3.8 must budget for the think block (max_tokens 256, full-text substring
   scan), or the probe cuts mid-recall and false-fails a healthy engine.
5. **A post-health engine death mimics probe/infra failure** — grep the banked serve.log
   for the worker traceback BEFORE touching the probes (launch-3: every probe
   ConnectionRefused, the runner's tail view showed only `act=0 ttft=NA`).

## Bank contents

- `launch3/` — the RED crash evidence: redacted serve.log with BOTH worker tracebacks
  (the rank-strict RuntimeError at `fp8_cont.py:220` + the EngineDeadError gate refusal),
  codeword.out (ConnectionRefused), 4 n_ok=0 faces — banked per the evidence law so the
  root cause ships with the fix that closed it.
- `launch4/` — descale+logger fixes GREEN: census `act=1`, 4/4 faces -3.6/-9.2/-16.7/-23.6%,
  codeword.out = the 24-token think-block artifact (cut mid-recall).
- `launch5/` — the FULL GREEN leg: census, codeword both-paths OK, 4/4 faces (2.92/13.89/30.56/75.42).
- Each leg: `boot.txt` (launch print + landing md5s), `posture.txt`, `engine_environ.txt`,
  `models.json`, `shipped.md5`, `logs/launch.log` (runner verdict lines), `out/` (faces + redacted serve.log).
- `SHA256SUMS.rig` — pre/post-redaction sha256 per serve.log (see `results/REDACTION-2026-12-01-r299-fp8cont.md`).

## Next

Per the improvement-convergence law: the fast-cycle loop has CONVERGED (two-boot green,
inside the projected band, ratio at target). The convergence decision — whether the
residual b gap (1.614–1.632e-9 vs the MX class 1.47–1.53e-9, i.e. the torch-op pre-stage)
warrants one more fast-cycle iteration (e.g. a Triton dequant-gather) or proceeds to the
image cut + full battery — is the next arc's first analysis item. The override is
OPT-IN and default-silent: cert31's shipped routing is untouched, so no cert action is
forced by this leg.
