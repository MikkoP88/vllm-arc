# P7.4 FUSED-TOPK GREEN — the r366-fixed kernel live in the engine

**2026-12-06, leg r367, image `vllm-arc:v0.30.0-b70-p74c` (the r367
1-file re-cut of p74b on the `0c1d9347` content commit), serve script
`e959ac5db16c923b56d3093e46346ac1` (UNCHANGED — its explicit
`ARC_QSA_FUSED=1` override is the vehicle).**

```
R367_FUSEDTOPK_VERDICT GREEN GATE_FAIL=0 2026-12-05T23:26:12Z
R366_ORACLE_VERDICT GREEN fail_count=0 tie_benign_rows=8   (run 2, the r366b oracle)
```

The perf backbone of the qwen4 lane is restored: the fused top-K
kernel — the one whose minutes-long request-time lazy compile killed
the first generation at r362 and whose runtime-rank form was oracle-RED
at the qwen4 indexer geometry at r363 — is now the LIVE selection path,
its two defects fixed by r366, proven bit-exact by the r366b oracle at
prefill grid scale, and confirmed end-to-end by this leg with THREE
REAL GENERATIONS through it:

- **PROMPT_OK (262 tok)** — "Paris is the capital and most populous
  city of France. It serves as the country's primary political,
  economic, and cultural center, housing major national ins…" (the
  temp-0 capital probe, LP_N 52, LP_NAN 0)
- **PROMPT_OK (198 tok)** — "The Fibonacci sequence is defined such
  that the first two numbers are 0 and 1, and every subsequent number
  is the sum of the two preceding ones…"
- **PROMPT_OK (291 tok)** — "Three elements that exist as gases at
  room temperature are helium (He), neon (Ne), and argon (Ar). These
  are all noble gases…"

The fused path is positively proven TAKEN, not just not-refused:
`R367_FUSED_KERNEL_LINES=1` — the engine's own jit_monitor line at
`serve.log:370`: "Triton kernel JIT compilation during inference:
`_qsa_topk_expand_kernel`" at 23:25:22, ONE compile at the first real
generation, absorbed inside the 180 s battery request (the r362
minutes-long class stays closed: the r363 runtime-rank conversion +
the r367 first-call budget measured at 13.88 s for the 8192-column
specialization in oracle run 2). Zero logprob NaNs, zero kernel-fault
dmesg lines, zero tracebacks, and the W14 incumbent restored healthy
by the trap (rc=0, HEALTH_OK 23:30:40Z, one real generation, HTTP 200).

## The leg's full gate set (every posture gate from the r364 GREEN leg, the selection axis inverted)

| Gate | Result | Proof |
|------|--------|-------|
| R367_MANIFEST_OK | GREEN | p74c_fork_sha=0c1d9347 + built_by=r367 + parent p74b_fork_sha=3b51130d + the installed-kernel FORM check (three-region guard, indentation-anchored) |
| R367_SERVESCRIPT_OK | GREEN | e959ac5d… the r364 build UNCHANGED |
| R367_PLE_STORE_OK | GREEN | int6 15,360,344,064 B + scales 1,280,028,672 B, exact |
| R367_SKIN_OK | GREEN | family=qwen4 tmpl=<native> rp=<none> tp=<none> + textonly=1 |
| R367_QUANT_OK | GREEN | quant=<config-driven> (flag omitted, checkpoint-native fp8 blocks) |
| R367_COMPILE_OK | GREEN | compile=none (boot) + CompilationMode.NONE (engine) |
| R367_DTYPE_OK | GREEN | dtype=<config-driven> (boot) + dtype=torch.bfloat16 (engine) |
| **R367_TOPK_FUSED_OK** | **GREEN** | **topk=fused (boot) + 1 _qsa_topk_expand line (the path TAKEN) + 3x PROMPT_OK (through it)** |
| R367_PLE_MOUNT/ENV | GREEN | the /pleoffload mount + the serve-process envs.py VLLM_PLE_NVME_DIR warning x1 |
| R367_BOOT_OK | GREEN | health-200 at 23:25:11Z (an 11-minute boot), EngineCore alive |
| R367_IDENTITY_OK | GREEN | qwen4-35b-a3b-fp8 on /v1/models |
| R367_TEXT_OK | GREEN | 3x PROMPT_OK, LP_NAN 0, LP_N>=1 per prompt, no traceback |
| R367_KHEALTH_OK | GREEN | zero kernel-fault dmesg lines at/after the leg mark |
| R367_W14_RESTORE_OK | GREEN | trap restore rc=0 (HEALTH_OK + GEN_OK) |

## The rung (four instruments, one thread: r365 named the fix, r366 shipped it, the oracle proved it, r367 ran it)

| Instrument | Verdict | The decisive evidence |
|------------|---------|----------------------|
| r365 differential (A/D/E/F/B, banked `r365_probe/`) | A + E named the defects; B proved them OLDER than r363 | E: the knockout barrier turns the -inf census EXACT at every cell and scale (443612/443612 …) while the barrierless A runs short at every rows>=64-class cell — defect 6a is a store-visibility loss, not an algorithm error; B: the pre-r363 static-512 baseline fails the same cells — the knockout-in-scratch design itself was unsafe at scale (defect 6b needs the three-region restructure, not a rollback) |
| r366 oracle run 1 (`r366_oracle_run1/`) | 22/25 bit-exact, census exact EVERYWHERE, DET_OK, compile <= 13.97 s | Both r365 convictions closed by the shipped fix; 3 residual failures all one signature: adjacent-rank block swaps |
| r366 tie premise (`r366_tie_premise/`) | The swaps are bit-equal-score TIES | bt128 row 172 cols 3645/6466 both 3.940089225769043, bt16 row 1002 cols 1535/4389 both 3.999725818634033; in-window pair census bt128 15 / bt16 4 / bt32 5 / bt512 64 / prefill1088 83 (torch.rand draws ~2 collision pairs per 8192-column row, 24-bit mantissa) |
| r366b oracle run 2 (`r366_oracle_run2/`) | **GREEN fail_count=0 tie_benign_rows=8** | The TIE TRIAGE: every differing lane's kernel/ref blocks proven bit-equal pristine per-row (bt128 6 rows + bt16 1 row + its det re-run 1 row — set-equal, value-sequence-equal, order-of-tied-pair only); 24x CELL_OK; census exact at every cell (prefill1088 430977/430977, rows1088 440504/440504, bt512 463407/463407, bt16 17255/17255, fresh 431314 + 432740); DET_OK x2; FRESH_OK; compile max 13.88 s (edge0), prefill1088 0.32 s |

## The tie-order law (the rung's analysis finding, recorded in the qsa.py docstring)

The device torch.topk orders in-window ties lowest-index-first at
k=512 (64+83 in-window pairs at bt512/prefill1088 with ZERO
divergences — the qwen4 production geometry is FULLY bit-exact) but
its small-k sort network (k=128/16) sometimes flips tied pairs
higher-index-first — an implementation-structural order
(position-dependent through the sort network, not an index rule),
unmatchable by the kernel's deterministic lowest-index-first strict-'>'
scan, and semantically benign downstream: the selection is set-equal,
the value sequence element-wise bit-equal, only the tied pair's order
differs — unobservable where the consumer gathers the selected block
set. The chain's own tie order is implementation-defined and moves
with torch builds; the qwen38 certified lane has run this fused
kernel in production since W13 with exactly this behavior.

## The defect pair the fix closed (r365-convicted, r366-fixed, this bank's proof)

- **defect 6a (store visibility)** — the knockout store was not
  reliably observed by the next rank's strip load: the compiler
  pipelines the store against the next iteration's load, and the -inf
  census ran short at every rows>=64-class cell (r365 A: rows512 15
  short, rows1088 150, bt512/bt128/bt32 138/52/29 — probabilistic,
  grid-pressure-scaled) → double selections. The fix:
  `tl.debug_barrier()` after the knockout store inside the block>=0
  scalar guard (uniform per program — legal placement).
- **defect 6b (store ordering)** — the invalid-rank "-1 block
  marker" stores relied on the -1 fill overwriting the k>=cb lanes
  and lost the store-order race at scale (the -4/-3/-2 junk surviving
  the fill region, the 3-of-4 lane pattern). The fix: the rank axis
  in three DISJOINT out regions — selected [0, min(vis,cb)) write
  real block values; EXHAUSTED ranks (best==-inf while k < cb — the
  reference's own `ranks < cb AND ranks < vis` invalid class, final
  chain bytes at lanes strictly below ec, never touched by tail or
  fill) keep the marker store; only the k >= cb lanes skip, covered
  exactly by the tail [ec, ec+tc) + the fill [fill_after, WIDTH) —
  every out lane written exactly once, no out-store ordering left to
  lose at all.

## Bank contents

- `serve.log` (redacted — one rig-literal address at the
  multiproc_executor line, see `../REDACTION-2026-12-06-p74.md`),
  `boot.txt`, `leg.log` — the full boot + all gates
- `probe.out` + `probe.sha256` — the three PROMPT_OK generations
  through the fused path + the Paris answer
- `fused_kernel_lines.txt` — the jit_monitor line, the path-taken
  proof (the r364 chain leg banked ZERO; this leg banks ONE)
- `wiring_evidence.txt`, `ram_before/after.txt`, `markers.txt`,
  `kernel_faults.txt` (0), `iexp_env_count.txt` (0 — container env;
  the fused posture is proven by the topk=fused line + the fused
  count + PROMPT_OK), `ple_env.txt`, `w14_restore.log` (rc=0)
- `p74c_build/p74c_r367_build.log` — the 1-file re-cut: P74C_BYTES_OK,
  P74C_KERNEL_FORM_OK (the live in-image kernel-form assert), 
  P74C_PYCOMPILE_OK, P74C_REGISTRATION_OK, P74C_ADAPTER_OK,
  P74C_QSA_IMPORT_OK
- `r365_probe/` — the differential probe.out + input md5s + the
  trap-restore log (the five-variant verdicts: A/D/E/F/B)
- `r366_oracle_run1/` + `r366_oracle_run2/` — both oracle probe.outs
  + input md5s (run 2's inputs = the landed tree bytes 0489f16f +
  5f5c279f)
- `r366_tie_premise/` — the premise probe script (md5 a367c9f6) +
  its captured output (the bit-equal pair proofs + the in-window
  censuses)

The analysis-chain instruments live in the repo:
`tools/ar/r365_topk_scale_differential_probe.py`,
`tools/ar/r365_topk_differential_run.sh`,
`tools/ar/r366_topk_scale_oracle.py` (the r366b tie-triage build),
`tools/ar/r366_topk_oracle_run.sh`, and this rung's
`tools/ar/r367_ship_p74c.sh` / `r367_build_p74c.sh` /
`r367_fused_topk_releg.sh`. The r363 oracle run 3 record stays at its
rig home `/root/build/logs/r363_probe_20261205_173023` (the r364
banking convention; the pre-redaction originals of this bank's serve
log stay at `/root/build/p74_r367_fusedtopk/`).

NEXT: P7.5 — the PLE host-offload leg; then the feature-parity lanes
(P7.6 KV-dtype, P7.6b online-quant, P7.7 MTP k=3, P7.7b LMCache,
multimodal, the compile lane, P7.8 the full battery) and P7.9 the
cert under the unchanged gemma-MX + LMCache-green precondition.
