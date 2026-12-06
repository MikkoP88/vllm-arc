# VERDICT — P7.6(d) r374: the MX-QSA mxfp8 mechanism proof (GREEN)

- **Rung**: plan P7.6 phase-set item (d) — the r373 research close-out's
  NEXT: the mxfp8 mechanism proof, the fidelity format (simplest
  numerics, no 4-bit V decode), every D1-D7 mechanism exercised at the
  REAL qwen4 QSA geometry BEFORE any tree edit. This leg is the
  READ-ONLY FORM probe (the r371 pattern) over the p74e image's
  INSTALLED bytes — no tree edit, no rebuild, no serve boot; it proves
  the dense lane's certified MX machinery (layout / reference quant /
  store / v1+v2 decode) live at D=256, HK=1/GPU, HQ=8 (GQA 8:1),
  PAGE=1088 (the engine's attention block size), plus the wheel's own
  spec arithmetic and the installed QSA gate surfaces (the fast-cycle
  directive: probe first, edit second, one arc leg).
- **Verdict line (run 2, GREEN)**: `R374_FORM_VERDICT LAYOUT_OK=1
  QUANT_OK=1 STORE_OK=1 CANARY_OK=1 GUARD_OK=1 DECODE_V1_OK=1
  DECODE_V2_OK=1 SPEC_OK=1 MENU_OK=1 SCALEFREE_RECORDED=1
  EXT_MXKV4_RECORDED=1 EXT_MXFP4_RECORDED=1
  MECHANISM=triton-mx-store-decode-spec-at-qsa-geometry VERDICT=GREEN`
  at 2026-12-06T18:58Z (evidence /root/build/logs/
  r374_form_20261206_185602/probe.out, probe md5
  b33c220bda59680ac43cea8d7c583006; runner r374_mxqsa_form_run.sh md5
  7e604c8cf79097cb7f935af7e285f965 — the EXIT-trap W14 restore rc=0,
  HEALTH_OK 19:02:10Z + GEN_OK).
- **THE RESULT — the mechanism is PROVEN at the geometry, the r375 edit
  is WIRING, not kernel work**: the installed `triton_mx_store` writes
  2200 mapped rows over 1088-token pages BIT-IDENTICALLY to the
  mx_quant reference pack at (4,1088,1,528), with the 0xAA stale-buffer
  canary intact past the mapped rows and the negative-slot guard holding
  (P3); BOTH certified decoders (v1 bit-frozen, v2 split-KV serve
  default) score within 1e-3 of the exact fp32 softmax reference at GQA
  8:1 over block-table-walked rows (P4A/P4B); the wheel's own
  `FullAttentionSpec` consumes `state_content_bytes=528` VERBATIM into
  the page byte math — 574,464 vs the fp8 champion's 557,056 B/page,
  ratio 1.03125 (P5); and the installed QSA gates are exactly the r373
  survey's record — menu without MX, the IEXP_QSA_DENSE dense path with
  NO cache-dtype term (the landmine CONFIRMED on installed bytes), the
  sparse call passing layer scales (P6). The scale-free structure is
  RECORDED (P7): mx_store/mx_decode signatures carry NO k_scale/v_scale
  — the E8M0 group scales travel in-slot, the slot is self-describing.
  AND both next-rung formats already cycle green (P8A/P8B): the FULL
  mxk8v4 store+decode at slot 400 and mxfp4 at slot 272 are bit-exact
  with v1/v2 deltas <= 1e-3 — the mxk8v4 champion candidate's mechanism
  and the mxfp4 4-bit-V decode both work at the geometry.

## The cells (every one a recorded value — the telemetry law)

| Cell | Question | Recorded answer |
|---|---|---|
| P0 | which exact bytes probed + the env | sha256s mx_layout=2ccb7f50fe6f4579 mx_quant=b432edf869094061 store=a26c69342aed71fa decode=ac82f0e5122420b8 qsa=7a413a3b0e60156f; torch 2.13.0+xpu, triton 3.7.2, B70 [0xe223], D=256 HK=1 HQ=8 PAGE=1088 NG=8 |
| P1 | D1 the slot math at the geometry | slots {mxfp8 528, mxk8v4 400, mxfp4 272}, offsets k/ks/v/vs exactly the parametric table (mxfp4 vs=264 — the corrected figure, see the two-run record), ratios vs fp8 512: 1.03125 / 0.78125 / 0.53125 |
| P2 | the reference quantizer at D=256 | max_rel_normal 0.058824 (bound 0.07), below_floor 0.9999 (the subnormal flush recorded separately, the r371 lesson), l2rel 0.027046, zero-row code 0, saturation code 130 / byte 126 at 3584.0, tiny codes 99..100, census 113..127 |
| P3 | D2 the store at PAGE=1088, HK=1 | bit_match_vs_mx_quant_ref=True, canary_0xAA_intact=True, sentinel_guard_ok=True, mapped_rows=2200, pool=(4,1088,1,528) |
| P4A | D3 decode v1 | maxdelta_vs_ref=0.000770569 (bound 1e-3) BLOCK_N=128 warps=4 page=self(1088) gqa=8:1 |
| P4B | D3 decode v2 (serve default) | maxdelta_vs_ref=0.000808716 (bound 1e-3) BLOCK_N=32 warps=4 stages=2 splits<=32 seq_lens=[2100,1500,700,24] |
| P5 | D4 the spec injection on our wheel | state_content_bytes_consumed_verbatim=528, page_bytes mx=574464 vs fp8_champion=557056, ratio 1.03125 |
| P6 | D5 the installed gates | supported_kv_cache_dtypes=['auto','bfloat16','fp8','fp8_e4m3'] (MX absent — the menu this rung extends), impl_owner_tuples=2, IEXP_QSA_DENSE_dtype_gate=False (the landmine, installed bytes), sparse_k_scale_passes=1 |
| P7 | D6 scale-free structure (record) | mx_store_params=['keys','values','cache','tok_block','tok_pos'], mx_decode_params=['q','cache','block_tables','seq_lens','sm_scale','block_size','block_n','decoder','num_warps','num_stages','sliding_window'] — no k_scale/v_scale; qsa_sparse_call_passes_layer_scales=1 |
| P8A | early mxk8v4 record (record, not gate) | FULL cycle at slot=400: bit_match=True, v1_delta=0.000801086, v2_delta=0.000869751 |
| P8B | early mxfp4 record (record, not gate) | FULL cycle at slot=272: bit_match=True, v1_delta=0.000585556, v2_delta=0.000591278 |

## The honest two-run record (the harness-defect discipline)

Run 1 (probe md5 7321d0045726da1aeaabfaaf811c5453, evidence
r374_form_20261206_184828) printed the MECHANISM cells green (P2/P3/P4A/
P4B/P5/P8A/P8B — the store bit-exact, both decoders, the spec, both
extension formats) but RED on four cells with ONE root cause plus one
arithmetic slip: (a) `import vllm_gaudi.xpu.qwen4.qsa` standalone
reverses the qsa.py:92 -> model.py:89 -> qsa cycle and dies on the
partially initialized module — production ALWAYS enters via model
first, so the probe now imports vllm_gaudi.xpu.qwen4.model then binds
qsa from sys.modules; P6/P7 were the cascade (P7's NameError was P6's
import failure, P6's was P0's); (b) P1's expected mxfp4 offsets dict
carried vs=256 — the r373 research bank's OWN display slip
(findings_mxqsa.txt line 34; the parametric truth is vs=264 = d +
n_groups; the slot TOTAL 272 B and every ratio were always right, and
P8B's bit-exact 272-slot cycle proves the installed machinery
self-consistent). The committed r373 bank is immutable — the correction
is recorded in THIS bank's findings, never by editing the old one.
Both fixed in the probe only (no tree or image byte changed), re-shipped
(md5 b33c220bda59680ac43cea8d7c583006), re-run GREEN in one cycle.
Both probe bytes and both outputs are banked — run 1 is the record of
the harness audit AND of the bank-figure correction, run 2 the
mechanism verdict.

## The ship discipline record

Two ships GREEN (the md5 pair in input_md5_run{1,2}.txt): run 1's probe
7321d0045726da1aeaabfaaf811c5453 + the post-fix re-ship
b33c220bda59680ac43cea8d7c583006; the runner
7e604c8cf79097cb7f935af7e285f965 unchanged across both. The 28 FORM
pins held at exact counts on both ships (the r363b byte-form law: every
cell marker x2 OK+FAIL, the geometry constants x1 each, the spec
injection x2, the P8 template markers, the runner's W14/verdict pins).
Ship and launch always in SEPARATE ssh calls (the race law); the
EXIT-trap W14 restore fired on BOTH legs (rc=0 both: HEALTH_OK
18:54:33Z + 19:02:10Z, one real generation GEN_OK both,
w14_restore_run{1,2}.log).

## What this decides for r375 (the tree-edit rung, next)

1. `vllm_gaudi/xpu/qwen4/qsa.py` — the MX mode env-gated in the QSA
   family (the VLLM_QSA_INDEXER_KV_DTYPE precedent): the menu entry, the
   IEXP_QSA_DENSE dense-path gate (the P6 landmine: the fast path's
   missing cache-dtype term is the FIRST correctness gate), the spec
   publishing state_content_bytes=528 when the mode is on, and the
   store/decode calls routed to mx_store/mx_decode WITHOUT the layer
   scales (P7's scale-free structure).
2. The serve vehicle — a set-gated ARC_* pass-through (the
   ARC_PLE_CACHE_GB / ARC_INDEXER_KV_DTYPE precedents), default
   byte-identical when unset, + the F6 census re-tell.
3. The r375 arc leg — recorded-value gates: the construction-time MX
   record in the engine's voice x2 ranks, the pool arithmetic delta vs
   the fp8 champion (mxfp8 = 1.03125x bytes — the FIDELITY format; the
   byte win is NOT the claim at this geometry), the 3-prompt battery,
   the W14 restore. Then mxk8v4 (the champion candidate, mechanism
   already green at P8A), then mxfp4 (max capacity, the K-quality
   question measured per-lane on the P7.8 faces — the probe/e2e
   sign-inversion law).

## Tools landing in this increment

- `tools/ar/r374_mxqsa_form_probe.py` (the 12-cell probe: P0-P8B)
- `tools/ar/r374_mxqsa_form_run.sh` (the W14-disciplined runner)
- `tools/ar/r374_mxqsa_form_ship.sh` (the md5 ship pair + 28 FORM pins)

Byte accountability: the run-2 rig bytes are probe md5
b33c220bda59680ac43cea8d7c583006 (input_md5_run2.txt); the LANDED probe
is md5 32ea405baaaae8b8124bc4c66a28a79f — the delta is ONE comment-only
lint tag (`# noqa: F401` on the side-effect `import
vllm_gaudi.xpu.qwen4.model`, the vllm_gaudi/models/__init__.py idiom)
added at close-out when the instruments' ruff leg flagged the import
the run-1 circular-import fix introduced (the pre-ship ruff pass ran
before that fix; the close-out capture caught it — the instruments
working as designed). No executing byte differs: the tag is inert, no
FORM pin touches the line, and the bank's md5 pair records the exact
bytes that ran on the rig. The runner + ship landed byte-identical to
the shipped pair (7e604c8c… / ffe28764…). One more close-out repair,
the r373 precedent: validate_docs caught a 3-blank-run seam at the
CHANGELOG P7.6(d) insertion (the first capture's r319 census leg had
recorded the same hit as an advisory) — the two surplus blank lines
removed, NO pinned r347 block moved (blank runs sit outside the
figure-bearing blocks), and the WHOLE 11-leg capture re-run green at
the final tree (the banked instruments.txt is that final-tree capture;
the intermediate pre-fix capture never shipped in the bank).

## Bank contents

probe_run1.out / probe_run2.out (both full probe outputs), input_md5
pair, launch log pair, w14 restore log pair, findings_p76d.txt,
instruments.txt (the standing capture legs, run from the repo root),
changed_files.txt, SHA256SUMS. Rig homes: /root/build/logs/
r374_form_20261206_184828/ (run 1) and /root/build/logs/
r374_form_20261206_185602/ (run 2) + /root/build/r374_mxqsa_form_probe.py
(b33c220b…) + r374_mxqsa_form_run.sh (7e604c8c…). No host literals in
the banked bytes (the pull-time sweep is clean — born-clean, no
redaction note owed).
