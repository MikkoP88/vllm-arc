# r373 — the MX-QSA lane research: the main-KV MX formats on qwen4 (P7.6c)

**Increment:** P7.6c r373 (the P7 LANE, the MX KV rungs' research)
**Date:** 2026-12-06
**Landing:** research only — the survey bank + the findings + the
rung delta list (no engine bytes, no tool bytes, no gate wiring)
**Owner directive:** the quant-parity menu (2026-12-06): qwen4 must
support fp8, mxfp8, mxfp4, and mxk8v4 on BOTH online quantization
AND KV-cache quantization. The fp8 KV champion is VALIDATED (r370),
the fp8 indexer side cache is LANDED (r371/r372) — the MX KV lanes
are the remaining KV-cache half of the menu. nvfp4 stays CLOSED
unconditionally (the Xe2 hardware line + the GB10 precedent; the
fp8 posture is the permanent fallback).

## The question

Can the qwen4 hybrid's MAIN KV cache (the QSA layers' paged K/V —
the pool the r370/r372 legs measured) carry the fork's dense-lane
MX formats (mxfp8/mxk8v4/mxfp4), and what is the exact delta set?
Answered from RECORDED sources only: the wheel's own spec/store/
layout surfaces captured read-only on the r372 image
(vllm-arc:v0.30.0-b70-p74e, pure import+inspect — no serve boot,
no GPU touch), the fork tree's read/store/menu lines, and the
banked released config — the config-parity standard: every claim
traced to bytes, never shorthand-copied.

## The recorded answers

1. **The spec surface is wheel-native** (`survey/sec1_spec.txt`,
   `sec2_consumers.txt`): `AttentionSpec.state_content_bytes` is
   the wheel's own packed-slot mechanism — "C in bytes when packed;
   None means dense K/V content" — consumed verbatim by the page
   byte math. FIVE native backends already publish packed bytes via
   `customize_spec` (rocm ×2, triton_attn inline scales, flashinfer
   NVFP4 packed-fp4+fp8-scales — the closest structural precedent —
   and turboquant, the form the fork's dense MX lane mirrors), and
   every group-merge path carries the field through unchanged: the
   hybrid's full-attention group leader publishes it into
   allocation. The MX QSA spec injection is the wheel's own
   mechanism, not a fork invention.
2. **The store must be fork Triton** (`sec3c_op_home.txt`,
   `sec3d_fa_store.txt`): the inherited store is the C++
   `torch.ops._C_cache_ops.reshape_and_cache_flash` — dtype-strided
   K/V writes with per-layer fp8 scales; it cannot write MX-packed
   bytes. The dense lane's `triton_mx_store` is the pattern to
   re-derive at the QSA geometry. MX needs NO per-layer scales: the
   E8M0 group scales travel inline with the data (the NVFP4 design
   class) — the MX slot is self-describing.
3. **The layout axis is opaque** (`sec6d_layout.txt`): the wheel's
   `KVCacheLayout` enum (RFC #42082) permutes logical
   [L, B, H, N, C]; the C axis is content bytes and indifferent to
   the permutation — MX slot bytes ride it cleanly, `num_head_slots`
   stays 1 (K+V packed per head, the TQ form).
4. **The geometry, from the banked config** (r353
   `config_json.txt`): head_dim 256, num_key_value_heads 2 — 1 kv
   head per GPU at TP2. The slot math at D=256 derived from the
   dense lane's own parametric `mx_layout` (recorded 264/200/136 B
   at D=128 → **mxfp8 528 B, mxk8v4 400 B, mxfp4 272 B** at D=256,
   offsets recorded in `findings_mxqsa.txt` §3): vs the fp8
   champion's 512 B — **mxfp8 is NOT a byte win at this geometry**
   (1.03x; its value is fidelity), **mxk8v4 0.78x** (the expected
   champion — the quality-doctrine mix, 8-bit K), **mxfp4 0.53x**
   (max capacity, the 4-bit-K quality question re-opened per-lane).
   Capacity arithmetic vs the fp8 pool: 1.28x / 1.88x / 0.97x —
   arithmetic only, never a pool promise; the pool line is the
   engine's own and gets MEASURED per cell (the r372 law).
5. **The routing fact** (fork tree): the hybrid model PINS its own
   backend (`Qwen4ExpQSAFlashAttentionBackend` via the layer's
   `get_attn_backend`) — the platform's MX routing serves
   wheel-native attention only. The MX mode lives in the QSA
   backend family itself, env-gated with the default
   byte-identical when unset (the r372 `VLLM_QSA_INDEXER_KV_DTYPE`
   precedent), NOT a new registry member.
6. **The landmine** (`qsa.py:250-277`): the `IEXP_QSA_DENSE`
   prefill fast path calls `flash_attn_varlen_func` on the raw
   cache with NO cache-dtype gate — under MX (uint8 slots) it
   would read packed bytes as values. The MX mode must gate this
   path OFF; recorded as the rung's first correctness gate.

## The honest misses

The survey's first pass took three wrong module paths
(`vllm.models.qwen3_next`, `vllm.v1.attention.ops`,
`vllm.v1.kv_cache_manager` — the wheel moves these:
`vllm.model_executor.models.qwen3_next`, `_custom_ops.py`,
`v1/core/kv_cache_manager.py`): all three failures are banked
verbatim (`sec3_store.txt`, `sec4_store_callers.txt`,
`sec6_manager.txt`) with their corrections in the follow-up
captures — the same keep-the-miss convention as the r371 two-run
record.

## Bank contents

- `findings_mxqsa.txt` — the local half: the geometry, the D=256
  slot math, the fork line map (read :202-224, store, menus :115/
  :165/:320, the landmine :250-277), the wheel facts, the delta
  list D1–D7, the quality plan.
- `survey/` (14 files) — the wheel half, read-only on the p74e
  image: the spec classes, every `state_content_bytes` consumer,
  the store op home + the flash_attn store site, the qwen3_next +
  qwen4_exp qsa_cache store surfaces, the TQ customize_spec
  precedent, the KVCacheLayout enum, the manager/coordinator
  module census.
- Rig home: `/root/build/p76c_r373/` (the survey scripts +
  outputs; read-only container runs).

## NEXT

The first MX leg (r374): the mechanism proof on **mxfp8** — the
fidelity format (simplest numerics, no 4-bit V decode, every
mechanism exercised: the D1 config, the D2 store, the D3 decode,
the D4 spec injection, the D5 gates, the D6 vehicle + record), then
**mxk8v4** (the champion candidate — the 4-bit V decode rides the
same machinery), then **mxfp4** (max capacity, K-quality measured
per-lane on the P7.8 faces). Then P7.6b online-quant parity. The
convergence law holds: the full battery only at convergence.
