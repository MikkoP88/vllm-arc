# P7.6(g) r377/r377a — the mxfp4 packed main-KV mode, the honest TWO-RUN record (GREEN on the re-leg)

Bank: `results/2026-12-07-p76g-r377-mxfp4-green/`
Date: 2026-12-07 (run 1 RED ~10:0xZ, run 2 GREEN 13:53:57Z–14:13:38Z)
Model: Qwen/Qwen4-35B-A3B (fp8 checkpoint), dual Arc Pro B70, TP2
Images: run 1 `vllm-arc:v0.30.0-b70-p74h` (content `1a6b9123`, PR #358/#359),
run 2 `vllm-arc:v0.30.0-b70-p74i` (content `62e9c60c`, PR #361; the p74i
candidate = p74h + the 1-file `qsa.py` overlay of the flag-contract fix;
tools trio PR #362, main `6ab53de1`)
Serve vehicle: the UNCHANGED r372 build (serve_arc_b70.sh md5
`e344f6fa95a20a626416155eab87a0bf` — `ARC_KVDTYPE` passes
`--kv-cache-dtype` through verbatim, zero serve-side edits)
Rig homes: run 1 `/root/build/p76_r377_mxkv/` (PRESERVED), run 2
`/root/build/p76_r377a_mxkv/`

## VERDICT: GREEN — GATE_FAIL=0 on the re-leg (run 2), after run 1 RED on the caller flag-contract defect (fixed by the one-line r377a repair)

The max-capacity rung completing the parity menu's KV-cache half:
**mxfp4 packs BOTH sides as e2m1 nibbles at the 272 B slot** (K 4-bit +
V 4-bit + per-32-group E8M0 scales, the 0.53125x champion slot
arithmetic), selected via the same CLI surface (`--kv-cache-dtype
mxfp4`), every mechanism r374-P8A-proven at the REAL QSA geometry and
landed as pure WIRING (zero new kernels).

## RUN 1 — RED (p74h, bank `run1_red_p74h/`, GATE_FAIL=6, never re-spent)

Cell A (ARC_KVDTYPE=mxfp4) **crashed boot-loud at the ENGINE'S OWN
WARMUP** on both TP ranks — `ValueError: QSA mxfp4 KV cache packs BOTH
sides as e2m1: pass mx_v4 together with mx_k4` (ops/qsa.py:1454) — the
impossible-pair refusal **WORKING AS DESIGNED**: the caller derived
`mx_v4 = (dtype == "mxk8v4") = False` for mxfp4 while the dispatcher's
documented contract demands BOTH flags True for the format whose V
side IS the MX_V4 nibble branch at the mxfp4 offsets. The r377 55-form
pass could not see it — **a FORM/shape pass is blind to cross-file flag
SEMANTICS**. All six gate failures (BOOT, IDENTITY, IDXD_ENV,
TEXT_BATTERY x2, TRACEBACK) were consequences of the crash.

Run 1's MEASURED facts that still held (all construction-time, before
the warmup crash — they ride the record, never re-spent):

- the construction records x2 TP2 ranks EXACT at
  `format=mxfp4 slot_bytes=272 page_bytes=17408 source=cache_dtype`
  (the phase-truth corollary held ON RUN 1 — page_bytes = the
  PRE-alignment 64 x 1 x 272);
- the pool line `XPU KV cache size: 1,004,544 tokens` (+74.8% over the
  champion; the nominal 1,081,636 eaten by a -77,092-token boot
  free-memory residual);
- zero fp8 store lines with the census banked empty;
- the idx-fp8 champion record x2 + the envs.py warning green;
- **cell B the champion identity PERFECT**: pool 574,619 EXACTLY (the
  FOURTH consecutive), 3x PROMPT_OK, zero main-KV records, the fp8
  store line present — the overlay disturbs NOTHING mode-off.

## THE FIX — r377a (content `62e9c60c`, PR #361)

One line: `self.mx_v4 = self.kv_cache_dtype in ("mxk8v4", "mxfp4")` —
mxfp4 now derives the (True, True) tuple the dispatcher's documented
contract demands. The default-identical law PRESERVED: mxfp8 (False,
False) and mxk8v4 (True, False) call bytes UNCHANGED — the only
changed behavior is mxfp4's `mx_v4`, the flag the format genuinely
uses.

**The NEW LAW this rung records: the FLAG-CONTRACT derivation pass** —
caller tuple vs dispatcher acceptance map vs kernel geometry (vs
mx_layout) vs store want-map, proven per format BEFORE any GPU spend.
GREEN on the fixed bytes at file-write time: mxfp8 (False,False) /
mxk8v4 (True,False) / mxfp4 (True,True), the impossible pair
UNREACHABLE from the caller, the kernel geometry == mx_layout for all
three formats (mxfp4 272 B k0/ks128/v136/vs264 from the PARAMETRIC
kernel lines), the store want-map K4={mxfp4}/V4={mxfp4,mxk8v4}
matching the tuples, the dead narrow-derivation form proven GONE.

## RUN 2 — GREEN (p74i, this bank's top level, GATE_FAIL=0)

38 `R377A_*_OK` gate markers, zero FAIL lines (the single "FAIL"
string in leg.log is the `GATE_FAIL=0` token in the GREEN verdict line
itself). The installed-bytes preflights pinned the FLAG-CONTRACT pair
on the image's OWN bytes — the in-tuple derivation PRESENT + the p74h
narrow line GONE (a stale image refuses BEFORE any boot, the r376a
stale-image precedent).

**Cell A (ARC_KVDTYPE=mxfp4) — the rung's first GREEN cell, the FIXED
decode path end-to-end on real weights:**

- health-200 at 14:00:01Z — **the warmup crash did not repeat**;
- the construction records x2 TP2 ranks EXACT
  (`exact_lines=2 total_lines=2` — no foreign-format record),
  `page_bytes=17408` (the phase-truth law, both runs identical);
- the store discriminator: zero fp8 store lines, the census banked
  EMPTY (the wheel prints no mxfp4 store line — the recorded fact, the
  third MX format in a row);
- `kv_cache_dtype=mxfp4` config echo;
- the pool **1,004,544 tokens** — EXACTLY run 1's value (the boot
  free-memory residual is deterministic on this rig; the -77,092-token
  residual vs the nominal 1,081,636 = 574,619 x 512/272);
- the champion axes riding undisturbed: idx-fp8 x2 ranks + the process
  environ + the envs.py warning, mamba float16 + the 1088 align lines,
  the 15 GiB PLE tier x2, TRUE eager, the fused topk live over the
  packed pool;
- the e2e face: **3x PROMPT_OK coherent** (Paris / the iterative
  Fibonacci / the noble gases), LP_N=64 per prompt, LP_NAN=0 — the
  MX_K4 e2m1 K nibble decode (the certified join orientation + the
  tl.trans) + the MX_V4 V nibble branch at the mxfp4 offsets + the
  triton_mx_store K4+V4 pack + the uint8 pool addressing proven
  end-to-end; zero impossible-pair lines in serve.log (the crash
  signature GONE).

**Cell B (ARC_KVDTYPE=fp8_e4m3) — the champion identity on the fix
image:**

- pool **574,619 tokens EXACTLY** — the FIFTH consecutive exact
  reproduction (r372, r375, r376, r377 run 1, r377a);
- the fp8 store line + the config echo + ZERO main-KV records (the
  mode-off identity half — the 1-file fix overlay disturbs nothing);
- the champion axes: idx-fp8 x2 + the environ census pids_seen=4 with
  the idx env, mamba dtype + block size + the 15 GiB tier, 3x
  PROMPT_OK (the battery MUST generate — it did).

## THE A/B RECORD (identity never a gate — the r369 cross-image law)

- **The MEASURED pool delta: +429,925 tokens = +74.8% KV capacity**
  (1,004,544 mxfp4 vs 574,619 fp8_e4m3) — THE MAX-CAPACITY BYTE WIN,
  the largest pool the parity menu can buy (the nominal slot
  arithmetic +507,017 = 1.88x; the -77,092-token boot free-memory
  residual the recorded gap, identical on both runs);
- the temp-0 generations DIVERGED on all 3 prompts with BOTH cells
  coherent and correct (mx_compare.txt) — the expected surface of 4-bit
  K + 4-bit V + per-32-group E8M0 scales vs the champion's 8-bit
  values + per-layer fp8 scales; **the 4-bit-K quality question is
  THIS lane's own measurement at the P7.8 faces** (the dense lane's
  recorded e2m1-K caveat does not transfer — the r369 cross-image law).

## HYGIENE

- ship md5s x4 verified both sides in SEPARATE ssh calls (the tarball
  `8e393ba9b95ece1dc0feb988e1599475`, the build runner
  `9b2ef0a3553d15b73ca9cab928c020f2`, the serve build `e344f6fa…`, the
  leg runner `10ce000d9c4db8b34a8592901b57ed95`); the bank tarball
  pull md5-verified both sides (`49e5a72ca424d532bb2af55fb442a19d`);
- oom_lines=0, kernel_fault_lines=0 (RAM_OK/KHEALTH at the leg mark);
- the EXIT-trap W14 CLEAN restore rc=0 (W14_HEALTH_OK 14:18:04Z,
  GEN_OK, identity `qwen3.8-flashnext` on /v1/models);
- the bank is born-redacted (the four serve-log `mq_connect_ip`
  literals -> `<rig-addr>` via the byte-exact binary-mode replace —
  `results/REDACTION-2026-12-07-p76g.md`, residue-pinned in this same
  increment); SHA256SUMS cut over the REDACTED bytes.

## NEXT

The parity menu's KV half is COMPLETE (mxfp8 / mxk8v4 / mxfp4 / fp8 —
all landed and e2e-proven). Then P7.6b online-quant parity (the full
fp8/mxfp8/mxfp4/mxk8v4 menu on online quantization; nvfp4 CLOSED), then
P7.7 MTP k=3. The docs re-tells land in this close-out (CHANGELOG
P7.6(g) + STATUS-arc + the FLAG-CONTRACT law + the three history rows
+ both evidence-total claim sites + the freeze chain).
