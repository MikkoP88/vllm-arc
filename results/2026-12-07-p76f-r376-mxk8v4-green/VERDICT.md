# VERDICT — P7.6(f) r376: the MX-QSA mxk8v4 packed main-KV e2e wiring (GREEN)

- **Rung**: plan P7.6 phase-set item (f), mxk8v4 — the r373 survey's
  BYTE WIN candidate + the r374 P8A mechanism proof (the FULL
  store+decode cycle bit-exact at slot 400, v1 0.000801086 / v2
  0.000869751) landed as WIRING (content commit `7c6bdf08` = the
  r376 nine-site wiring + the r376a join-width fix, PR #352/#353/#354),
  now the e2e arbiter: the mxk8v4 packed main-KV mode boots, serves,
  and generates on real weights over real pages on the p74g candidate
  image (`vllm-arc:v0.30.0-b70-p74g` = p74f + the 2-file qsa overlay).
  Tools trio at PR #355 (commit `223b74b3`).
- **Verdict line (run 1 — CLEAN ON THE FIRST RUN, no re-proof owed)**:
  `R376_MXKV_VERDICT GREEN GATE_FAIL=0
  CELL_A=mxk8v4_tokens_718815 CELL_B=fp8_tokens_574619
  _pool_delta_144196 2026-12-07T05:13:24Z` — 37 R376_*_OK gate
  markers, zero FAIL lines. The r375a phase-truth corollary (derive
  gate expectations from the RECORD's phase) was applied at analysis
  and the engine rendered EXACTLY the predicted construction-time
  page — the two-run class did not repeat.

## THE RESULT — the BYTE WIN is real: +25.1% KV capacity measured

**Cell A (`ARC_KVDTYPE=mxk8v4`, the rung's axis — both cells hold the
r372 idx-fp8 champion posture so the ONE axis is the main-KV dtype):**

- The construction record **x2 TP2 ranks**, the exact form
  `QSA main-KV cache: format=mxk8v4 slot_bytes=400 page_bytes=25600
  source=cache_dtype` — the phase-truth corollary held EXACTLY
  (64 x 1 x 400 at backend `__init__`, pre-alignment), ZERO records
  of any other format (total==exact).
- The selection rode the same one-knob CLI surface verbatim:
  `ARC_SERVE_KNOBS kvdtype=mxk8v4` + `kv_cache_dtype=mxk8v4` in the
  engine config — the UNCHANGED r372 serve build
  (`SERVE_MD5 e344f6fa95a20a626416155eab87a0bf`), ZERO serve-side
  edits.
- The store census is **EMPTY** (`store_lines_cellA.txt`, zero bytes)
  — the same recorded fact as mxfp8 at r375: the wheel prints NOTHING
  for an MX store; zero fp8 store lines (the discriminator held).
- **THE POOL: 718,815 tokens** vs the champion's 574,619 — **the
  MEASURED delta +144,196 = +25.1% capacity gain** (pure slot
  arithmetic +160,893 = +28%; the -16,697-token residual is boot
  exact-bytes variance — both cells render the same rounded
  "Available KV cache memory: 3.02 GiB", a -6.7 MB exact difference
  fully inside the +-10 MB rounding window; RECORDED, never gated).
  THE HEADLINE: the 400 B slot (K e4m3 held, V e2m1 nibbles) buys a
  MEASURED 1.25x pool — the first QSA main-KV format that BEATS the
  fp8 champion rather than trading against it.
- The e2e face: 3x PROMPT_OK with **LP_N=64 per prompt, LP_NAN=0**,
  P1 Paris — the MX_V4 e2m1 nibble unpack + the lo/hi join interleave
  + the triton_mx_store V4 pack + the uint8 pool addressing proven
  end-to-end on real weights (the r373 5b landmine class did not
  surface).
- The champion axes all rode: idx-fp8 record x2 + the process
  environ + the envs.py warning, mamba float16 + the 1088 align
  lines, the 15 GiB tier + zero 8 GB defaults, topk fused live over
  the packed pool, qwen4 native skin, TRUE eager.

**Cell B (`ARC_KVDTYPE=fp8_e4m3`, the champion identity):**

- Pool **574,619 tokens EXACTLY** — the third consecutive reproduction
  (r372, r375, r376); the fp8 store line + the config echo + ZERO
  main-KV records (the mode-off identity half); 4 processes censused
  with the idx env present; 3x PROMPT_OK. The 2-file qsa overlay (the
  `mx_v4` flag deriving False at construction) disturbed NOTHING.

**The A/B record (never a gate — the r369 cross-image law):** the
temp-0 generations diverged on all 3 prompts with BOTH cells coherent
and correct (mx_compare.txt) — the expected surface of 4-bit V +
per-32-group E8M0 V scales vs the champion's 8-bit V + per-layer fp8
scales. The per-lane QUALITY measurement (the 4-bit-V effect alone —
K is 8-bit held in this format, so the r374 dense-lane e2m1-K verdict
does not transfer) belongs to the P7.8 faces.

**The r376a record (the rung's own lesson):** the first cut's
full-width nibble load (each byte loaded twice) would have died at
Triton compile on the FIRST mxk8v4 decode — caught at ANALYSIS while
deriving the trio's FORM pins against the dense lane's certified
load-width form (triton_mx_decode.py:1022), BEFORE any GPU spend,
fixed in the pinned content, and the leg's installed-bytes preflights
now pin the HALFLOAD form so a stale image refuses pre-boot. LAW: the
FORM-pin derivation pass is itself a correctness audit of the landed
bytes — derive every pinned form against its certified precedent.

**Hygiene:** all four ship md5s verified both sides in SEPARATE ssh
calls; the EXIT-trap W14 CLEAN restore rc=0 (HEALTH_OK
2026-12-07T05:17:51Z + GEN_OK); zero oom/kill; zero kernel faults;
the bank born-redacted (the two `mq_connect_ip` literals ->
`<rig-addr>` via the byte-exact binary-mode pass —
`results/REDACTION-2026-12-07-p76f.md`, residue-pinned in the same
increment).

**NEXT**: mxfp4 (the max-capacity rung: the 272 B slot = 0.53125x,
the 4-bit **K** leg — the K-side e2m1 unpack, the record rendering
page_bytes=17408 per the phase-truth law; the 4-bit-K quality
question measured per-lane on the P7.8 faces — the r374 dense-lane
verdict says e2m1 K costs ~10% MTP acceptance there, THIS lane
measures its own), then P7.6b online-quant parity, then P7.7 MTP k=3.
