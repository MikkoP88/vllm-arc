# VERDICT — P7.6(e) r375: the MX-QSA mxfp8 packed main-KV e2e wiring (GREEN)

- **Rung**: plan P7.6 phase-set item (e) — the r373 survey's FEASIBLE
  verdict + the r374 mechanism proof landed as WIRING (content commit
  `ad6ce2f1`, PR #349), now the e2e arbiter: the mxfp8 packed main-KV
  mode boots, serves, and generates on real weights over real pages on
  the p74f candidate image (`vllm-arc:v0.30.0-b70-p74f` = p74e + the
  2-file qsa overlay). The probe/e2e sign-inversion law: the r374 form
  probe proved store bit-exact + both decoders <=1e-3 of the fp32
  softmax reference on synthetic cells at the REAL QSA geometry
  (D=256, HK=1 kv head/GPU at TP2, HQ=8 GQA 8:1, PAGE=1088); THIS leg
  is the boot-and-face. Tools trio at PR #350 (commit `8e7e1307`).
- **Verdict line (run 1, RED on ONE gate — preserved VERBATIM in
  leg.log, never hidden)**: `R375_MXKV_VERDICT RED GATE_FAIL=1
  CELL_A=mxfp8_tokens_558891 CELL_B=fp8_tokens_574619
  2026-12-07T00:06:59Z` — the r372a two-run law repeating exactly: the
  ONLY RED was this close-out's own gate-pattern defect; every ENGINE
  gate was GREEN over both cells.
- **The run-1 gate defect (r375a, the phase-truth law)**: the
  exact-form record gate transcribed `page_bytes=574464` (the r374
  bank's POST-alignment page, 1088 x 528) while the engine record
  truthfully renders the CONSTRUCTION-TIME `page_bytes=33792` = 64 x 1
  x 528 — `cache_config.block_size` still holds the config default 64
  at backend `__init__`, BEFORE the "Setting attention block size to
  1088" alignment prints later in the boot. Both numbers are true
  pages at their own boot phases; the gate now keys the
  construction-time one. The engine, the image, and the recorded
  values were correct throughout; the gate arithmetic was the only
  defect (the r372a resolved-dtype class exactly). Fixed in the
  committed runner (`tools/ar/r375_mx_ab.sh`, the r375a header note)
  and re-proven over the SAME BANKED boot logs — the boots were never
  re-run.
- **Verdict (run 2, the re-proof — GREEN)**:
  `VERDICT_REPROOF_RUN2 GREEN GATE_FAIL=0` — exact_lines=2,
  total_lines=2 (`gate_reproof_run2.txt`); the run-1 recorded lines
  are the proof for every other gate (leg.log banked verbatim).

## THE RESULT — the mxfp8 packed main-KV mode is LIVE end-to-end

**Cell A (`ARC_KVDTYPE=mxfp8`, the rung's axis — both cells hold the
r372 idx-fp8 champion posture so the ONE axis is the main-KV dtype):**

- The construction record **x2 TP2 ranks**, the exact form
  `QSA main-KV cache: format=mxfp8 slot_bytes=528 page_bytes=33792
  source=cache_dtype` (qsa.py:520, the indexer_qsa.py:221 latch
  idiom), ZERO records of any other format (total==exact).
- The selection rode the dense MX lane's own CLI surface verbatim:
  `ARC_SERVE_KNOBS kvdtype=mxfp8` + `kv_cache_dtype=mxfp8` in the
  engine config — the UNCHANGED r372 serve build
  (`SERVE_MD5 e344f6fa95a20a626416155eab87a0bf`) carried the whole
  cell with ZERO serve-side edits.
- The store census is **EMPTY** (`store_lines_cellA.txt`, zero bytes):
  the wheel prints NOTHING for an mxfp8 store — a RECORDED fact, never
  guessed (the recorded-value discipline paid off), and the
  fp8-specific resolve line is absent exactly as the wiring predicts
  (the MX branch skips the standard resolve path).
- The pool arithmetic held: **558,891 tokens** vs the fp8 champion's
  574,619 — the measured ratio 0.97264 over the pure slot arithmetic
  512/528 = 0.96970 (expected ~557,206; the ~0.9 MB boot free-memory
  variance is the residual), the FIDELITY format: 1.03125x page bytes,
  the byte win NOT the claim at this geometry.
- The champion posture rode undisturbed: idx-fp8 record x2 ranks
  (compressed=float8_e4m3fn source=fp8), the process environ census,
  the envs.py warning, the 15 GiB PLE tier, mamba float16 + the
  1088 align lines, `CompilationMode.NONE`, config-driven
  quant/dtype, the qwen4 native skin, the fused `_qsa_topk_expand`
  live over the packed pool.
- **The e2e face — the correctness arbiter**: the 3-prompt temp-0
  battery generated coherently on all 3 prompts (Paris correct, the
  Fibonacci function correct, the noble gases correct) with clean
  logprobs — the MX_M8 inline-E8M0 decode + the triton_mx_store + the
  uint8 pool addressing work end-to-end on real weights. The
  IEXP_QSA_DENSE dense fast path is unreachable under MX by
  construction (the early return precedes the dense branch), and the
  r373 5b landmine class (packed bytes read as values) would have
  surfaced as garbage or nan logprobs here — it did not.

**Cell B (`ARC_KVDTYPE=fp8_e4m3`, the champion identity):** the r372
cell-A champion posture reproduced on the overlay image — pool
**574,619 tokens EXACTLY** the r372 value, the fp8 store line + the
config echo + ZERO main-KV records (the MX record is MX-branch-only —
the mode-off identity half), idx-fp8 x2 ranks, the environ census
pids_seen=4 with the idx env present, both batteries 3x PROMPT_OK.
The 2-file qsa overlay disturbs NOTHING when the mode is off.

**The A/B records (never gates — the r369 cross-image law):** the
pool delta MEASURED at **-15,728 tokens** (cell A minus cell B; pure
slot arithmetic -17,413, boot variance the residual); the temp-0
generations DIVERGED on all 3 prompts in the expected
scale-granularity neighborhood (per-32-group E8M0 scales vs the
champion's per-layer fp8 scales — the same semantic answers with
different surface forms, e.g. the Fibonacci seed rendered as 1,1 vs
0,1) — the quality record the P7.8 faces measure properly per-lane.

## Rig + hygiene

- The p74f build: every in-image assert GREEN (the 2-file byte law,
  the 17 live wiring forms on installed bytes, the mx_layout
  arithmetic at D=256 for all three formats — mxfp8 528 / mxk8v4 400 /
  mxfp4 272 + offsets + the loud ValueError, py_compile over the
  18-file qwen4 tree, the registration/adapter chain + the r372
  resolver), `R375_DONE 2026-12-06T23:45:59Z` (`p74f_r375_build.log`).
- The ship: all four md5s verified both sides in SEPARATE ssh calls
  (tar `83d470182480b17340b381a1dbb5fe9c`, build `21c418645e51b8c41e8c1752d1013adf`,
  leg `8e1f92579f72b0152d4b46fcf6a62e26`, serve `e344f6fa95a20a626416155eab87a0bf`).
- The EXIT-trap W14 CLEAN restore: `W14_FINAL rc=0`,
  `HEALTH_OK 2026-12-07T00:11:26Z` + `GEN_OK` — the bank born-clean
  except the two `mq_connect_ip` literals -> RIG_ADDR via the
  byte-exact binary-mode pass (`results/REDACTION-2026-12-07-p76e.md`,
  residue-pinned in this same increment).
- RAM: zero oom/kill lines; kernel health: zero fault lines.

## NEXT (per the parity ladder)

mxk8v4 — the champion candidate (0.78x slot bytes, the
quality-doctrine mix; mechanism bit-exact at r374 P8A, needs the 4-bit
V decode leg + the `QSA_MX_KV_DTYPES` extension), then mxfp4 (max
capacity, 0.53x; the 4-bit-K quality question measured per-lane on
the P7.8 faces — the dense-lane verdict does not transfer), then
P7.6b online-quant parity, then P7.7 MTP k=3.
