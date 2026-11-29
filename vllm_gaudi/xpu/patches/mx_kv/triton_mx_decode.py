# SPDX-License-Identifier: Apache-2.0
"""triton_mx_decode.py — MXFP4/MXFP8/MXK8V4 paged attention decode kernel (P6.47,
vllm_gaudi/xpu/patches/mx_kv/).

PURPOSE: single-query-token flash decode from the paged uint8 MX KV
cache — the MX analogue of the wheel's triton_turboquant_decode.py on
the same AoS slot geometry (mx_layout.py). Per (batch, q-head)
program: walk the block table in BLOCK_N token tiles, load packed
slots, dequantize K inline (E8M0 group scales + e4m3/e2m1 elements),
score q.k, run the online-softmax accumulator, dequantize V the same
way, and write the attention row out.

DEQUANT PATHS (bit-law: element math mirrors mx_quant._decode_e2m1
and the fp8 hardware cast):
  mxfp8: bytes bitcast e4nv->f32, x scale where scale =
         exp2(code - 127) broadcast 1-per-32-lanes.
  mxfp4: byte -> (lo, hi) nibbles (even element low); idx = nib & 7,
         e = (nib & 6) >> 1, m = nib & 1,
         mag = (e == 0) ? m * 0.5 : 2^(e-1) * (1 + 0.5 * m);
         sign = nib >= 8; lanes interleaved via tl.join + reshape.
  The interleave matches the store pack (even element low nibble) and
  the mx_quant reference byte layout.

EFFICIENCY (always-loop directive): scale metadata is 1 B per 32
elements per row (TQ pays 4 B fp16 scale+zero per row) and e2m1
decode is pure shift/compare arithmetic — no tables, no extra
gathers; masked lanes contribute exp(-inf) = 0 so no special casing.

V2 SPLIT-KV DECODER (decode-perf research 2026-11-12,
results/2026-11-12-p647-decode-perf-research/): v1's grid (bsz, Hq)
walks seq_len/BLOCK_N tiles serially on one program per q-head —
measured 6.5-7.2 GB/s effective at 32K ctx (mxfp8), an order of
magnitude under DRAM: latency-bound, not bandwidth-bound. The wheel's
own TQ decode (the incumbent fp8 baseline path) is split-KV scheduled
all along. V2 ports that structure onto the MX geometry:
  stage 1 `_mx_decode_split` grid (B, Hq, 32): each program walks ONE
  contiguous split with v1's per-row math verbatim (fused fp32
  reductions, no tl.dot — no precision-mode questions) and stores the
  partial row [:D]=acc/l, [D]=lse into a cached mid buffer; the
  per-batch EFFECTIVE split count s_eff = clamp(ceil(tiles/8), 1, 32)
  is derived IN-KERNEL from the device-resident seq_len — short
  sequences collapse to few splits without any host read, and surplus
  programs park an explicit empty marker (lse=-inf; the wheel's
  early-return leaves stale mid bytes — ours cannot leak stale state).
  stage 2 `_mx_decode_combine`: standard log-sum-exp weighted reduce
  over splits, all-empty guard preserving v1's zero-seq semantics.
The e2m1 unpack has two flavors on the shared dequant helper: "join"
(v1's join/reshape interleave — bit-frozen) and "shift"
(duplicated-load + dynamic nibble shift, pure vector ALU, no
cross-lane op) — the A/B leg measures before anything defaults.
Decoder selection: ARC_MXKV_DECODER=v1|v2|v3 (default v2 since the A9
true-shape rebake — BLOCK_N=32 per-q-head split wins every serve cell at
D=256/HK=4/Hq=24; v3, the GQA-batched split, keeps the solo-short-ctx
niche and stays the A/B face; v1 stays the bit-frozen escape hatch every
pre-A4 banked verdict rode); ARC_MXKV_UNPACK=join|shift overrides the
baked per-format flavor (v2/v3 only).

V3 GQA-BATCHED SPLIT (leg A6 evidence): num_stages pipelining is a
no-op on the v2 tile loop (s1/s2/s3 within noise on every combo) —
the walk is bound by the data-dependent pointer chase (block-table
load -> slot address), which the compiler cannot prefetch across.
`_mx_decode_split_gqa` grid (B, Hk, 32): one program serves all
N_REP q-heads of a kv-head, dequanting K/V once per tile (the chase
amortizes N_REP-fold instead of re-walking the same slice per q-head)
with N_REP unrolled rows of (q, m, l, acc) state under
tl.static_range — no tl.dot, no 3D broadcast materialization, v1's
per-row math verbatim. A5/A6 tune-table winners (the (BLOCK_N,
num_warps, num_stages) factorial, results/.../legA5 + legA6):
e4m3-payload mxfp8 takes (128, 4); the sub-byte formats spill at
BLOCK_N=128 (a 17-20 ms cliff vs 2.4-6.0 ms winners) and take (64,
8) — the table is baked into `_MX_TUNE` and applied per format
unless the caller overrides.

V4 VERIFY-ROW-SHARED SPLIT (A11 lever 2, 2026-11-12): the A10 e2e
attribution showed the MX deficit is per-byte ALU work — v2 re-walks
and re-dequants the same KV tiles up to 24x per step (N_REP q-heads x
R_TILE MTP verify rows). `_mx_decode_split_rows` grid (G, Hq, 32):
one program walks the request ONCE and serves all R_TILE=4 verify
rows (K/V load + dequant shared 4x, per-row limits differ only in the
final tile, state HALF of v3's spilled N_REP=6 unroll; m_safe NaN
guard preserves v2's exact empty-marker semantics). Wired behind
ARC_MXKV_V4_VERIFY=1 in the engine's MTP verify path — default off
until the p159 probe + A12 ladder earn the flip.

V5 XMX DOT DECODE (A11 lever 3, 2026-11-12): A6's "no tl.dot" non-goal
rested on the pointer-chase diagnosis; the A9 true-shape rebake and A10
attribution refuted that premise (v3's GQA unroll spills; the deficit
is scalar-ALU dequant+FMA, not the walk). `_mx_decode_split_dot`
grid (G, Hk, 32): the v4 row-group walk with the score path in
tl.dot — (M_PAD, D) @ (D, BLOCK_N) fp16 operands, f32 accumulate —
the ctrl fp8 lane's counter-operand economy (dequant -> fp16 feeds
the XMX MMA pipe). M packs R_TILE x N_REP = 24 lanes (padded to 32;
MMA >= 16, tl.arange power-of-2). m/l/acc are (M_PAD,) / (M_PAD, D)
vectors — no tuple unroll. Behind ARC_MXKV_V5_DOT=1, probe p160;
numerics = fp16-operand class (the ctrl lane's own), gate d <= 2e-3.

V7 FA-SHAPED WALK (Phase 7 attempt 1, 2026-11-19): the T1 attribution
(r191) put the converged v5/v2 kernels 20-35x over ctrl FA at G1@32K
and r182's ablation floor showed the residual is the serial
bt->slot->gather latency chain — which num_stages cannot pipeline
(data-dependent addresses; A6/r177). `_mx_decode_split_dot2` is the v5
kernel with the walk restructured by hand into RAW-TILE DOUBLE
BUFFERING: each loop iteration loads the NEXT tile's block ids at the
loop top and its RAW packed bytes right after the current tile's
scores dot (covered by the softmax + p.V dot), dequantizing at consume
time — steady-state tile latency max(load, dot) instead of the sum.
Raw tiles are 4-8 KB/side (vs 16-32 KB dequantized) so the double
buffer rides registers below the spill ladder. Join flavor only (the
r183-certified unpack; SHIFT is accepted for signature parity and
ignored — the two flavors are semantically identical). Numerics: the
v5 class verbatim, gate d <= 2e-3. Behind ARC_MXKV_V7=1 (call-time
read in mx_decode_rows_dot — capture law); ships only if the T1-cell
A/B (G1/G8 x 8K/32K x 3 formats, threshold <= 1.0 ms at G1@32K) earns
it; 3 structural attempts max (plan Phase 7 containment).

GRAPH SAFETY: seq lens and block tables are read from device buffers
inside the kernel (the TQ decode pattern) — no host reads, no
data-dependent host control flow; XPU-graph safe. The mid buffer is
allocated once per shape on the eager warmup and reused (allocation
can never land inside a capture).

V6 DEEP-SPLIT LINE (P6.47 A14, 2026-11-13 kernel-fix
mandate): the r162/A13 attribution closed the m8 32K gap as
kernel-explained — 16 x v5 8.79 ms = 140.7 ms ~= the 130 ms conc-1
e2e delta — and the v5 shape is parallelism-starved, not
bandwidth-bound: G=1/ctx=32K launches only G x Hk x 32 = 128 CTAs
(each serially walking 32 BLOCK_N=32 tiles through the bt -> slot ->
gather chain num_stages cannot pipeline across) to read 33.5 MB of KV
at ~3.8 GB/s effective — ~1% of the device's HBM. v6 keeps the v5
kernel body and (a) raises the v5 split cap 32 -> 256 with an
adaptive s_eff targeting >= 4 serial tiles per CTA (1024 tiles ->
1024 CTAs at 32K), (b) moves the dot path to its own BLOCK_N=64 tune
(double-N MMA, half the tile count), (c) chunk-loops the shared
combine over 32-split chunks so deep splits never blow SLM (one
chunk = the certified 32-split math verbatim). v2/v3/v4 lanes are
untouched: their _MX_TUNE table, 32-split cap, and combine behavior
are byte-identical (single-chunk path). Env knobs (call-time reads,
static during serving — capture law): ARC_MXKV_V5_SPLITS (default
256; 32 reproduces the A13 grid), ARC_MXKV_V5_BN, ARC_MXKV_V5_WARPS
(sweep faces). Probe: p173_v6sweep.py.

K2 PACKED-F16 DEQUANT LINE (P6.47, 2026-11-13): the r177 stage-split
probe closed the residual v6 walk as a scalar-ALU throughput wall —
stage 1 owns 98-99% at 32K, t_s1 is FLAT across splits 32..256 (not
occupancy, not latency), and num_stages 3/4 is a no-op (pipelining
refuted on the dot lane as it was on the scalar walk, A6). The wall
is the per-element f32 dequant chain (bitcast -> f8->f32 convert ->
f32 scale mul -> f16 convert for the dot operands). K2 moves the
e4m3-payload dequant into the packed-fp16 domain: e4m3 -> fp16 is
EXACT, the e8m0 group scale is a power of two (exact in fp16 once
clamped to the normal range), so the product's single rounding point
is unchanged — the m8 / mxk8v4-K numerics are bit-identical to the
f32 path while the multiply runs packed (half the scalar ops).
Default ON since cert25zb (r178 k2cycleA17 bank: m8 5.941 -> 4.871 ms
at 32K, 1.22x; bit-identical d=0.0); ARC_MXKV_K2=0 reverts to the f32
path (call-time read, static during serving — capture law). v5 dot
lane only; sub-byte payloads keep the f32 path until the K3 e2m1
fast-unpack line replaces the unpack itself. Probe: p176_k2ab.py.

K3 E2M1 FAST-UNPACK LINE (P6.47, 2026-11-13): after K2 the e2m1
lanes' residual tax is the f32 decode chain (~18 f32-class ops per
element including an SFU exp2 — m4 8.68 / mkv4 8.28 vs m8's 4.87 ms
at 32K). K3 maps each nibble to its e4m3 BYTE with ~10 integer ops
(the map is exact — every e2m1 value is representable in e4m3;
base(n') = (n'<<2) + 0x30 holds for e > 0, exceptions 0x00/0x30 at
n' = 0/1) and rides the same hardware cvt -> packed-fp16 multiply.
Same single-rounding law as K2 (x_f16 exact, pow2 scale exact ->
product rounds to fp16 once) — bit-identical to the f32 path. Default
ON since cert25zb (r179 k3cycleA18 bank: m4 8.640 -> 7.618, 1.14x;
mkv4 8.624 -> 7.623, 1.13x at 32K); ARC_MXKV_K3=0 reverts. v5 dot
lane, independent knob so A/Bs attribute cleanly; join/shift
nibble-extraction flavors unchanged. Probe: p177_k3ab.py.

Provenance: from-scratch in-house lane (P6.47, 2026-11-11);
kernel structure follows the wheel's sub-byte KV decode template
(triton_turboquant_decode.py — survey
results/2026-11-11-p647-mxkv-research/wheelref/).
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from .mx_layout import slot_bytes

# Decoder selection (A9 true-shape rebake, 2026-11-12): v2 (per-q-head
# split-KV) with the BLOCK_N=32 table is the serve default — at the real
# qwen geometry (D=256, HK=4, Hq=24) v2 beats the v3 GQA walk at every
# B>1 cell and all long-ctx cells; v3 keeps the solo-short-ctx niche
# (B=1 @1K, ~2x) — reachable via ARC_MXKV_DECODER=v3, as are the v1
# bit-frozen escape hatch and v3's A/B face. Read once at import — the
# engine's env law.
_DECODER = os.environ.get("ARC_MXKV_DECODER", "v2")
# e2m1 unpack-flavor OVERRIDE for the split decoders ("join" = v1's
# interleave, bit-frozen; "shift" = duplicated-load + dynamic nibble
# shift). None (no env) -> per-format _MX_TUNE flavor; the A/B harness
# flips this module attr per variant (call-time read propagates).
_ENV_UNPACK = os.environ.get("ARC_MXKV_UNPACK", "")
_SHIFT = (_ENV_UNPACK == "shift") if _ENV_UNPACK else None


@triton.jit
def _mx_dequant_e2m1(nib):
    # nib uint8 -> f32 value on the e2m1 grid (mx_quant._decode_e2m1 mirror).
    e = (nib & 0x6).to(tl.float32) / 2.0
    m = (nib & 0x1).to(tl.float32)
    mag = tl.where(e == 0.0, m * 0.5, tl.exp2(e - 1.0) * (1.0 + 0.5 * m))
    sgn = 1.0 - 2.0 * (nib >= 8).to(tl.float32)
    return mag * sgn


@triton.jit
def _f16_scale(s):
    # K2 lane: e8m0 scales are powers of two — exact in fp16 within the
    # normal range. Clamp first so an out-of-range group code degrades
    # gracefully instead of inf/0 in the packed multiply (normalizing
    # quantizer keeps real scales near 1.0; the clamp is 2 ops per 32
    # elements — noise).
    sc = tl.minimum(tl.maximum(s, 1.0 / 16384.0), 32768.0)
    return sc.to(tl.float16)


@triton.jit
def _e2m1_byte(nib):
    # K3 lane: e2m1 nibble -> e4m3 byte, the exact map (every e2m1 value
    # is representable in e4m3). Replaces the f32 where/exp2 decode chain
    # (~18 f32-class ops/elem incl. an SFU exp2) with ~10 integer ops so
    # sub-byte payloads ride the hardware cvt -> packed-fp16 multiply the
    # e4m3 lane uses. base(n') = (n'<<2) + 0x30 holds for n' >= 2 (e > 0);
    # the e == 0 exceptions are 0x00 (n'=0, value 0) and 0x30 (n'=1, 0.5).
    n = nib & 7
    base = (n << 2) + 48
    cor = tl.where(n < 2, tl.where(n == 0, 48, 4), 0)
    return (((nib & 8) << 4) | (base - cor)).to(tl.uint8)


@triton.jit
def _mx_dequant_block(
    cache_ptr,
    slot,
    payload_off,  # 0 for K, v_off for V
    mask,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
    N_GROUPS: tl.constexpr,
    SUB4: tl.constexpr,  # payload is e2m1 nibbles (else e4m3 bytes)
    SHIFT: tl.constexpr = 0,  # 1 = shift-unpack (v2 A/B flavor; v1 stays join)
    F16OUT: tl.constexpr = 0,  # 1 = e4m3 payloads return packed-fp16 (K2)
    E2M1FAST: tl.constexpr = 0,  # 1 = e2m1 payloads via e4m3-byte map (K3)
):
    # slot: [BLOCK_N] int64 slot byte bases; mask: [BLOCK_N] valid lanes.
    # Returns f32 [BLOCK_N, D] dequantized K-or-V rows (fp16 when F16OUT
    # and the payload is e4m3 — the K2 packed lane; fp16 when E2M1FAST
    # and the payload is e2m1 — the K3 lane; see module header).
    g = tl.arange(0, N_GROUPS)
    gmask = mask[:, None]
    if SUB4:
        codes = tl.load(cache_ptr + slot[:, None] + payload_off + D // 2 + g[None, :], mask=gmask, other=0)
        scale = tl.exp2(codes.to(tl.float32) - 127.0)
        if E2M1FAST:
            # K3 lane: nibble -> e4m3 byte (exact) -> fp16, pow2 scale
            # exact in fp16 — same single-rounding law as K2. Nibble
            # extraction (join/shift flavor) unchanged, byte domain.
            sc16 = tl.reshape(
                tl.broadcast_to(_f16_scale(scale)[:, :, None],
                                (BLOCK_N, N_GROUPS, 32)),
                (BLOCK_N, D),
            )
            if SHIFT:
                dd = tl.arange(0, D)
                raw = tl.load(
                    cache_ptr + slot[:, None] + payload_off + (dd // 2)[None, :],
                    mask=gmask,
                    other=0,
                ).to(tl.int32)
                nib = (raw >> ((dd % 2) * 4)[None, :]) & 0xF
                b = _e2m1_byte(nib)
                return b.to(tl.float8e4nv, bitcast=True).to(tl.float16) * sc16
            else:
                raw = tl.load(
                    cache_ptr + slot[:, None] + payload_off + tl.arange(0, D // 2)[None, :],
                    mask=gmask,
                    other=0,
                )
                lo = _e2m1_byte(raw & 0xF)
                hi = _e2m1_byte(raw >> 4)
                b8 = tl.reshape(tl.join(lo, hi), (BLOCK_N, D))
                return b8.to(tl.float8e4nv, bitcast=True).to(tl.float16) * sc16
        else:
            if SHIFT:
                # duplicated-load interleave: element d's byte is d//2, its
                # nibble shift is (d%2)*4 — pure vector ALU, no join/reshape
                # cross-lane op (semantics identical to the join path).
                dd = tl.arange(0, D)
                raw = tl.load(
                    cache_ptr + slot[:, None] + payload_off + (dd // 2)[None, :],
                    mask=gmask,
                    other=0,
                ).to(tl.int32)
                nib = (raw >> ((dd % 2) * 4)[None, :]) & 0xF
                elems = _mx_dequant_e2m1(nib)
            else:
                raw = tl.load(
                    cache_ptr + slot[:, None] + payload_off + tl.arange(0, D // 2)[None, :],
                    mask=gmask,
                    other=0,
                )
                lo = _mx_dequant_e2m1(raw & 0xF)
                hi = _mx_dequant_e2m1(raw >> 4)
                elems = tl.reshape(tl.join(lo, hi), (BLOCK_N, D))
            sc = tl.reshape(tl.broadcast_to(scale[:, :, None], (BLOCK_N, N_GROUPS, 32)), (BLOCK_N, D))
            return elems * sc
    else:
        codes = tl.load(cache_ptr + slot[:, None] + payload_off + D + g[None, :], mask=gmask, other=0)
        scale = tl.exp2(codes.to(tl.float32) - 127.0)
        raw = tl.load(
            cache_ptr + slot[:, None] + payload_off + tl.arange(0, D)[None, :],
            mask=gmask,
            other=0,
        )
        if F16OUT:
            # K2 packed lane: e4m3->fp16 exact, pow2 scale exact in fp16
            # — single rounding point unchanged (bit-identical to the
            # f32 path), the multiply runs packed-fp16. (Explicit else:
            # a constexpr-if return does not dead-stop the tracer —
            # trailing returns would merge types.)
            sc16 = tl.reshape(
                tl.broadcast_to(_f16_scale(scale)[:, :, None],
                                (BLOCK_N, N_GROUPS, 32)),
                (BLOCK_N, D),
            )
            return raw.to(tl.float8e4nv, bitcast=True).to(tl.float16) * sc16
        else:
            kf = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            sc = tl.reshape(tl.broadcast_to(scale[:, :, None], (BLOCK_N, N_GROUPS, 32)), (BLOCK_N, D))
            return kf * sc


@triton.jit
def _mx_decode(
    q_ptr,
    cache_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    out_ptr,
    sm_scale,
    stride_q_b,
    stride_q_h,
    stride_o_b,
    stride_o_h,
    stride_bt_b,
    stride_c_b,
    stride_c_t,
    stride_c_h,
    D: tl.constexpr,
    N_GROUPS: tl.constexpr,
    K4: tl.constexpr,
    V4: tl.constexpr,
    N_REP: tl.constexpr,  # GQA: Hq // Hk
    BLOCK_SIZE: tl.constexpr,  # cache block (tokens per block)
    BLOCK_N: tl.constexpr,  # decode tile
    WINDOW: tl.constexpr,  # r278: sliding window width; 0 = off
):
    b = tl.program_id(0)
    hq = tl.program_id(1)
    hk = hq // N_REP

    offs_d = tl.arange(0, D)
    q = tl.load(q_ptr + b * stride_q_b + hq * stride_q_h + offs_d)

    seq_len = tl.load(seq_lens_ptr + b)
    # K block size decides V's offset (mx_layout law; mxk8v4 = e4m3 K +
    # e2m1 V, the turboquant_k8v4 quality doctrine).
    v_off = (D // 2 if K4 else D) + N_GROUPS

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros((D,), dtype=tl.float32)

    # r278: windowed decode rides Triton (the native windowed kernel
    # births nan from all-finite inputs; results/2026-11-29-p647-
    # r277-prefill). _start = the row's first live key (flash's
    # window_size=(W-1,0) law); W >= seq_len keeps _start 0 = the
    # certified v1 bytes. Tiles start at _start itself -- the block
    # load indexes offs_n, alignment is not required.
    if WINDOW > 0:
        _start = tl.maximum(seq_len - WINDOW, 0)
    else:
        _start = 0
    for start_n in range(_start, seq_len, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        nmask = offs_n < seq_len
        blk = tl.load(
            block_tables_ptr + b * stride_bt_b + offs_n // BLOCK_SIZE,
            mask=nmask,
            other=0,
        )
        slot = (
            blk.to(tl.int64) * stride_c_b
            + (offs_n % BLOCK_SIZE).to(tl.int64) * stride_c_t
            + hk.to(tl.int64) * stride_c_h
        )
        k = _mx_dequant_block(cache_ptr, slot, 0, nmask, BLOCK_N, D, N_GROUPS, K4)
        scores = tl.sum(q[None, :] * k, axis=1) * sm_scale
        scores = tl.where(nmask, scores, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(scores, 0))
        p = tl.exp(scores - m_new)
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 0)
        v = _mx_dequant_block(cache_ptr, slot, v_off, nmask, BLOCK_N, D, N_GROUPS, V4)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    # zero-length sequences (never scheduled by the engine, but the
    # offline harness probes them): 0/0 -> defined zeros, no NaN.
    out = tl.where(l_i == 0.0, tl.zeros((D,), dtype=tl.float32), acc / l_i)
    tl.store(out_ptr + b * stride_o_b + hq * stride_o_h + offs_d, out)


@triton.jit
def _mx_decode_split(
    q_ptr,
    cache_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    mid_ptr,  # [B, Hq, NUM_SPLITS, D+1] f32: rows [:D]=acc/l, [D]=lse
    sm_scale,
    stride_q_b,
    stride_q_h,
    stride_mid_b,
    stride_mid_h,
    stride_mid_s,
    stride_bt_b,
    stride_c_b,
    stride_c_t,
    stride_c_h,
    D: tl.constexpr,
    N_GROUPS: tl.constexpr,
    K4: tl.constexpr,
    V4: tl.constexpr,
    N_REP: tl.constexpr,  # GQA: Hq // Hk
    BLOCK_SIZE: tl.constexpr,  # cache block (tokens per block)
    BLOCK_N: tl.constexpr,  # decode tile
    NUM_SPLITS: tl.constexpr,  # grid z; effective count adapts per batch
    SHIFT: tl.constexpr,  # e2m1 unpack flavor (v2 A/B)
    WINDOW: tl.constexpr,  # r278: sliding window width; 0 = off
):
    # Stage 1 of the split-KV decode (the wheel's proven scheduling on
    # MX geometry): one program per (batch, q-head, split), v1's per-row
    # math verbatim inside the split range. Programs beyond the batch's
    # effective split count park the empty marker — mid ALWAYS gets a
    # written row, so stale bytes can never reach the combine.
    b = tl.program_id(0)
    hq = tl.program_id(1)
    sid = tl.program_id(2)
    hk = hq // N_REP

    seq_len = tl.load(seq_lens_ptr + b)
    # Per-batch effective splits from the DEVICE seq_len (no host read):
    # aim for >= 2 tiles of serial work per split (splitLen >= BLOCK_N is
    # not required — masked lanes handle the tail), bounded by the grid.
    # 1K ctx -> 4 splits, 8K+ -> 32: occupancy where v1 starves.
    n_tiles = (seq_len + BLOCK_N - 1) // BLOCK_N
    s_eff = tl.minimum(NUM_SPLITS, tl.maximum(1, (n_tiles + 1) // 2))
    split_len = (seq_len + s_eff - 1) // s_eff
    split_start = split_len * sid
    split_end = tl.minimum(split_start + split_len, seq_len)
    if WINDOW > 0:
        # r278 window floor: keys [seq_len-W, seq_len) attend (flash's
        # window_size=(W-1,0) law). Clamping each split's start parks
        # below-floor splits empty via the guard below and starts the
        # straddling split AT the floor -- ranges stay disjoint and
        # cover [floor, seq_len). W >= seq_len -> clamp no-op = the
        # certified v2/v3 bytes.
        split_start = tl.maximum(split_start, seq_len - WINDOW)

    offs_d = tl.arange(0, D)
    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros((D,), dtype=tl.float32)

    if split_start < split_end:
        q = tl.load(q_ptr + b * stride_q_b + hq * stride_q_h + offs_d)
        # K block size decides V's offset (mx_layout law; mxk8v4 = e4m3 K +
        # e2m1 V, the turboquant_k8v4 quality doctrine).
        v_off = (D // 2 if K4 else D) + N_GROUPS
        for start_n in range(split_start, split_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            nmask = offs_n < split_end
            blk = tl.load(
                block_tables_ptr + b * stride_bt_b + offs_n // BLOCK_SIZE,
                mask=nmask,
                other=0,
            )
            slot = (
                blk.to(tl.int64) * stride_c_b
                + (offs_n % BLOCK_SIZE).to(tl.int64) * stride_c_t
                + hk.to(tl.int64) * stride_c_h
            )
            k = _mx_dequant_block(cache_ptr, slot, 0, nmask, BLOCK_N, D, N_GROUPS, K4, SHIFT)
            scores = tl.sum(q[None, :] * k, axis=1) * sm_scale
            scores = tl.where(nmask, scores, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(scores, 0))
            p = tl.exp(scores - m_new)
            alpha = tl.exp(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, 0)
            v = _mx_dequant_block(cache_ptr, slot, v_off, nmask, BLOCK_N, D, N_GROUPS, V4, SHIFT)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new

    base = b * stride_mid_b + hq * stride_mid_h + sid * stride_mid_s
    safe_l = tl.where(l_i > 0.0, l_i, 1.0)
    tl.store(mid_ptr + base + offs_d, acc / safe_l)
    lse = tl.where(l_i > 0.0, m_i + tl.log(safe_l), -float("inf"))
    tl.store(mid_ptr + base + D, lse)


@triton.jit
def _mx_decode_split_gqa(
    q_ptr,
    cache_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    mid_ptr,  # [B, Hq, NUM_SPLITS, D+1] f32: rows [:D]=acc/l, [D]=lse
    sm_scale,
    stride_q_b,
    stride_q_h,
    stride_mid_b,
    stride_mid_h,
    stride_mid_s,
    stride_bt_b,
    stride_c_b,
    stride_c_t,
    stride_c_h,
    D: tl.constexpr,
    N_GROUPS: tl.constexpr,
    K4: tl.constexpr,
    V4: tl.constexpr,
    N_REP: tl.constexpr,  # GQA: Hq // Hk
    BLOCK_SIZE: tl.constexpr,  # cache block (tokens per block)
    BLOCK_N: tl.constexpr,  # decode tile
    NUM_SPLITS: tl.constexpr,  # grid z; effective count adapts per batch
    SHIFT: tl.constexpr,  # e2m1 unpack flavor (v2/v3 A/B)
    WINDOW: tl.constexpr,  # r278: sliding window width; 0 = off
):
    # v3 stage 1: same split math as v2, but one program per (batch,
    # kv-head, split) serving all N_REP q-heads of that kv-head. A6
    # proved the tile walk is bound by the data-dependent pointer chase
    # (bt -> slot: num_stages pipelining is a no-op across it), and v2
    # pays that chase N_REP times per tile through N_REP co-resident
    # programs re-walking the same slice. v3 dequants K/V once per tile
    # and keeps N_REP unrolled rows of (q, m, l, acc) state — trace-time
    # tuple-carried unrolling under tl.static_range, ~3 KB of extra
    # registers vs the spill cliff A5 mapped at BLOCK_N=128 sub-byte
    # payloads. mid layout and the combine stage are identical to v2.
    b = tl.program_id(0)
    hk = tl.program_id(1)
    sid = tl.program_id(2)

    seq_len = tl.load(seq_lens_ptr + b)
    n_tiles = (seq_len + BLOCK_N - 1) // BLOCK_N
    # v3 occupancy floor: ONE tile per split (not v2's >=2). The GQA
    # batch already cuts the grid 4x (Hk not Hq), so the >=2-tile floor
    # starves short ctx — A8: v3 @1K ran 0.531 ms vs v2join's 0.210
    # (64 vs 256 programs); 1-tile splits restore the program count and
    # with it the short-ctx win, at unchanged >=8K behavior (both cap
    # at NUM_SPLITS once n_tiles >= 32). Empty splits park lse=-inf.
    s_eff = tl.minimum(NUM_SPLITS, tl.maximum(1, n_tiles))
    split_len = (seq_len + s_eff - 1) // s_eff
    split_start = split_len * sid
    split_end = tl.minimum(split_start + split_len, seq_len)
    if WINDOW > 0:
        # r278 window floor: keys [seq_len-W, seq_len) attend (flash's
        # window_size=(W-1,0) law). Clamping each split's start parks
        # below-floor splits empty via the guard below and starts the
        # straddling split AT the floor -- ranges stay disjoint and
        # cover [floor, seq_len). W >= seq_len -> clamp no-op = the
        # certified v2/v3 bytes.
        split_start = tl.maximum(split_start, seq_len - WINDOW)

    offs_d = tl.arange(0, D)
    # Per-r unrolled state as TUPLES (the tracer coerces loop-captured
    # lists to tuples — append is illegal under static_range); tuple
    # concat + constexpr-index reads are the supported aggregate form.
    qs = ()
    mis = ()
    lis = ()
    accs = ()
    for r in tl.static_range(N_REP):
        qs = qs + (
            tl.load(
                q_ptr
                + b * stride_q_b
                + (hk * N_REP + r) * stride_q_h
                + offs_d
            ),
        )
        mis = mis + (-float("inf"),)
        lis = lis + (0.0,)
        accs = accs + (tl.zeros((D,), dtype=tl.float32),)

    if split_start < split_end:
        v_off = (D // 2 if K4 else D) + N_GROUPS
        for start_n in range(split_start, split_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            nmask = offs_n < split_end
            blk = tl.load(
                block_tables_ptr + b * stride_bt_b + offs_n // BLOCK_SIZE,
                mask=nmask,
                other=0,
            )
            slot = (
                blk.to(tl.int64) * stride_c_b
                + (offs_n % BLOCK_SIZE).to(tl.int64) * stride_c_t
                + hk.to(tl.int64) * stride_c_h
            )
            k = _mx_dequant_block(
                cache_ptr, slot, 0, nmask, BLOCK_N, D, N_GROUPS, K4, SHIFT
            )
            v = _mx_dequant_block(
                cache_ptr, slot, v_off, nmask, BLOCK_N, D, N_GROUPS, V4, SHIFT
            )
            for r in tl.static_range(N_REP):
                scores = tl.sum(qs[r][None, :] * k, axis=1) * sm_scale
                scores = tl.where(nmask, scores, -float("inf"))
                m_new = tl.maximum(mis[r], tl.max(scores, 0))
                p = tl.exp(scores - m_new)
                alpha = tl.exp(mis[r] - m_new)
                lis = lis[:r] + (lis[r] * alpha + tl.sum(p, 0),) + lis[r + 1 :]
                accs = (
                    accs[:r]
                    + (accs[r] * alpha + tl.sum(p[:, None] * v, axis=0),)
                    + accs[r + 1 :]
                )
                mis = mis[:r] + (m_new,) + mis[r + 1 :]

    for r in tl.static_range(N_REP):
        hq = hk * N_REP + r
        base = b * stride_mid_b + hq * stride_mid_h + sid * stride_mid_s
        safe_l = tl.where(lis[r] > 0.0, lis[r], 1.0)
        tl.store(mid_ptr + base + offs_d, accs[r] / safe_l)
        lse = tl.where(lis[r] > 0.0, mis[r] + tl.log(safe_l), -float("inf"))
        tl.store(mid_ptr + base + D, lse)


@triton.jit
def _mx_decode_split_rows(
    q_ptr,
    cache_ptr,
    block_tables_ptr,
    limits_ptr,  # [R] per-row causal limits (rows grouped: g*R_TILE..+R_TILE-1)
    mid_ptr,  # [R, Hq, NUM_SPLITS, D+1] f32 — same layout v2/v3 write
    sm_scale,
    stride_q_b,
    stride_q_h,
    stride_mid_b,
    stride_mid_h,
    stride_mid_s,
    stride_bt_b,
    stride_c_b,
    stride_c_t,
    stride_c_h,
    D: tl.constexpr,
    N_GROUPS: tl.constexpr,
    K4: tl.constexpr,
    V4: tl.constexpr,
    R_TILE: tl.constexpr,  # verify rows per group (MTP k4 -> 4)
    N_REP: tl.constexpr,  # GQA: Hq // Hk (kv-head = hq // N_REP)
    BLOCK_SIZE: tl.constexpr,  # cache block (tokens per block)
    BLOCK_N: tl.constexpr,  # decode tile
    NUM_SPLITS: tl.constexpr,  # grid z; effective count adapts per group
    SHIFT: tl.constexpr,  # e2m1 unpack flavor (v2/v3 A/B)
):
    # v4 stage 1 (A11 lever 2): one program per (row-GROUP, q-head,
    # split) serving all R_TILE verify rows of one request against ONE
    # walk. The 4 rows share the request's block-table row and their
    # causal limits differ only near the walk end (MTP verify: ctx-3..
    # ctx), so the walk, the gather, and the K/V dequant — the ALU the
    # A10 attribution showed binding at oversubscription — amortize
    # R_TILE-fold while the per-row score/acc FMA work is unchanged.
    # State is HALF of v3's spilled N_REP=6 unroll (4 rows, D=256 accs)
    # — the A9 verdict on GQA sharing does not apply to this axis.
    # Per-row limits: a row with no tile in this split keeps the exact
    # v2 empty-marker semantics (lse=-inf, acc=0) via the m_safe guard
    # (all-masked tiles would otherwise make scores-m_new = -inf-(-inf)
    # = NaN). Rows with work run the identical v2 lane math, so v4 vs
    # per-row v2 differs only by split regrouping (the A11 S-sweep
    # measured that class at 2-3e-8).
    g = tl.program_id(0)
    hq = tl.program_id(1)
    sid = tl.program_id(2)
    hk = hq // N_REP  # GQA: the kv-head this q-head reads

    # per-row limits + the group walk end (max over rows)
    lims = ()
    walk_end = 0
    for r in tl.static_range(R_TILE):
        lim = tl.load(limits_ptr + g * R_TILE + r)
        lims = lims + (lim,)
        walk_end = tl.maximum(walk_end, lim)

    n_tiles = (walk_end + BLOCK_N - 1) // BLOCK_N
    s_eff = tl.minimum(NUM_SPLITS, tl.maximum(1, (n_tiles + 1) // 2))
    split_len = (walk_end + s_eff - 1) // s_eff
    split_start = split_len * sid
    split_end = tl.minimum(split_start + split_len, walk_end)

    offs_d = tl.arange(0, D)
    qs = ()
    mis = ()
    lis = ()
    accs = ()
    for r in tl.static_range(R_TILE):
        qs = qs + (
            tl.load(
                q_ptr
                + (g * R_TILE + r) * stride_q_b
                + hq * stride_q_h
                + offs_d
            ),
        )
        mis = mis + (-float("inf"),)
        lis = lis + (0.0,)
        accs = accs + (tl.zeros((D,), dtype=tl.float32),)

    if split_start < split_end:
        v_off = (D // 2 if K4 else D) + N_GROUPS
        for start_n in range(split_start, split_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            nmask = offs_n < split_end
            blk = tl.load(
                block_tables_ptr + g * stride_bt_b + offs_n // BLOCK_SIZE,
                mask=nmask,
                other=0,
            )
            slot = (
                blk.to(tl.int64) * stride_c_b
                + (offs_n % BLOCK_SIZE).to(tl.int64) * stride_c_t
                + hk.to(tl.int64) * stride_c_h
            )
            k = _mx_dequant_block(
                cache_ptr, slot, 0, nmask, BLOCK_N, D, N_GROUPS, K4, SHIFT
            )
            v = _mx_dequant_block(
                cache_ptr, slot, v_off, nmask, BLOCK_N, D, N_GROUPS, V4, SHIFT
            )
            for r in tl.static_range(R_TILE):
                # the row's effective end inside this walk (v2's split_end
                # for a per-row call with seq_len=limit)
                end_r = tl.minimum(lims[r], split_end)
                rmask = offs_n < end_r
                scores = tl.sum(qs[r][None, :] * k, axis=1) * sm_scale
                scores = tl.where(rmask, scores, -float("inf"))
                m_new = tl.maximum(mis[r], tl.max(scores, 0))
                m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
                p = tl.exp(scores - m_safe)
                alpha = tl.exp(mis[r] - m_safe)
                lis = lis[:r] + (lis[r] * alpha + tl.sum(p, 0),) + lis[r + 1 :]
                accs = (
                    accs[:r]
                    + (accs[r] * alpha + tl.sum(p[:, None] * v, axis=0),)
                    + accs[r + 1 :]
                )
                mis = mis[:r] + (m_new,) + mis[r + 1 :]

    for r in tl.static_range(R_TILE):
        base = (g * R_TILE + r) * stride_mid_b + hq * stride_mid_h + sid * stride_mid_s
        safe_l = tl.where(lis[r] > 0.0, lis[r], 1.0)
        tl.store(mid_ptr + base + offs_d, accs[r] / safe_l)
        lse = tl.where(lis[r] > 0.0, mis[r] + tl.log(safe_l), -float("inf"))
        tl.store(mid_ptr + base + D, lse)


@triton.jit
def _mx_decode_split_dot(
    q_ptr,
    cache_ptr,
    block_tables_ptr,
    limits_ptr,  # [R] per-row causal limits (rows grouped: g*R_TILE..+R_TILE-1)
    mid_ptr,  # [R, Hq, NUM_SPLITS, D+1] f32 — same layout v2/v3/v4 write
    sm_scale,
    stride_q_b,
    stride_q_h,
    stride_mid_b,
    stride_mid_h,
    stride_mid_s,
    stride_bt_b,
    stride_c_b,
    stride_c_t,
    stride_c_h,
    D: tl.constexpr,
    N_GROUPS: tl.constexpr,
    K4: tl.constexpr,
    V4: tl.constexpr,
    R_TILE: tl.constexpr,  # verify rows per group (MTP k4 -> 4)
    N_REP: tl.constexpr,  # GQA: Hq // Hk
    M_LANES: tl.constexpr,  # R_TILE * N_REP real score lanes (24)
    M_PAD: tl.constexpr,  # next_pow2(M_LANES) — tl.arange/power-of-2 law
    BLOCK_SIZE: tl.constexpr,  # cache block (tokens per block)
    BLOCK_N: tl.constexpr,  # decode tile
    NUM_SPLITS: tl.constexpr,  # grid z; effective count adapts per group
    SHIFT: tl.constexpr,  # e2m1 unpack flavor
    TILE_FLOOR: tl.constexpr = 4,  # v6 deep-split floor: >= this many
    # serial tiles per CTA. 4 = the certified A14 rule (bit-frozen
    # default); env-swept via ARC_MXKV_V5_TFLOOR (r193) — the K2/K3
    # packed lanes cut the per-tile ALU cost, re-opening the split-depth
    # balance: floor 1-2 trades combine cost against REMOVING serial
    # chain tiles (the r192 toolchain verdict: no in-language prefetch).
    K2: tl.constexpr = 0,  # 1 = packed-fp16 dequant on e4m3 payloads
    K3: tl.constexpr = 0,  # 1 = e2m1 payloads via e4m3-byte map (packed)
):
    # v5 stage 1 (A11 lever 3, the XMX reopening): the score path as MMA.
    # ONE program per (row-GROUP, KV-HEAD, split) walks the request once
    # (the v4 economy) AND runs the hot multiply-reduce through tl.dot —
    # (M_PAD, D) @ (D, BLOCK_N) fp16 operands, f32 accumulate — the same
    # counter-operand economy the ctrl fp8 lane's fused FA kernel uses
    # (fp8->fp16 convert feeding the XMX pipe; A10 showed the MX deficit
    # is scalar-ALU dequant+FMA, and A6's pointer-chase no-op was a
    # BLOCK_N/warps artifact at the wrong shape). M dimension packs the
    # 4 verify rows x N_REP q-heads of one kv-head = MMA-shaped by
    # construction (24 real lanes, padded to 32; pad lanes load zeros,
    # mask to -inf, store nothing). m/l/acc are (M_PAD,) / (M_PAD, D)
    # vectors — no tuple unroll, no spill ladder. Numerics: fp16 operand
    # products with f32 accumulation = the ctrl lane's own class (its
    # e2e quality is the bar); group-scale magnitudes are the original
    # tensor values (normalizing quantizer), so fp16 cast cannot
    # overflow on real KV. Gate d <= 2e-3 vs per-row v2.
    g = tl.program_id(0)
    hk = tl.program_id(1)
    sid = tl.program_id(2)

    offs_m = tl.arange(0, M_PAD)
    lane_ok = offs_m < M_LANES
    row_b = offs_m // N_REP  # verify row of each score lane
    rep = offs_m % N_REP  # q-head within the kv-head
    # per-lane causal limit (a (M_PAD,) gather over the group's rows)
    ends = tl.load(limits_ptr + g * R_TILE + row_b, mask=lane_ok, other=0)
    walk_end = tl.max(ends, 0)

    n_tiles = (walk_end + BLOCK_N - 1) // BLOCK_N
    # v6 deep-split rule: target >= TILE_FLOOR serial tiles per CTA (the
    # A14 law — the old (n_tiles+1)//2 cap of 32 starved the grid at long
    # ctx: 1024 tiles on 128 CTAs, each tile a serial bt->slot->gather
    # latency chain). Grid z still bounds s_eff; splits beyond the
    # walk keep the exact v2 empty-marker semantics via the guard
    # below, so the only numeric difference vs the old rule is the
    # split regrouping (A11 S-sweep class: 2-3e-8). TILE_FLOOR defaults
    # to the certified 4; r193 sweeps 1-2 post-K2/K3 (deep splits
    # REMOVE serial chain tiles instead of pipelining them — the r192
    # toolchain verdict closed the in-language prefetch lane).
    s_eff = tl.minimum(NUM_SPLITS, tl.maximum(1, n_tiles // TILE_FLOOR))
    split_len = (walk_end + s_eff - 1) // s_eff
    split_start = split_len * sid
    split_end = tl.minimum(split_start + split_len, walk_end)

    offs_d = tl.arange(0, D)
    # q tile (M_PAD, D) fp16: lane m reads row g*R_TILE+row_b[m] at head
    # hk*N_REP+rep[m]; pad lanes read zeros.
    q16 = tl.load(
        q_ptr
        + (g * R_TILE + row_b)[:, None] * stride_q_b
        + (hk * N_REP + rep)[:, None] * stride_q_h
        + offs_d[None, :],
        mask=lane_ok[:, None],
        other=0.0,
    ).to(tl.float16)

    m = tl.full((M_PAD,), -float("inf"), dtype=tl.float32)
    lrow = tl.zeros((M_PAD,), dtype=tl.float32)
    acc = tl.zeros((M_PAD, D), dtype=tl.float32)

    if split_start < split_end:
        v_off = (D // 2 if K4 else D) + N_GROUPS
        for start_n in range(split_start, split_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            nmask = offs_n < split_end
            blk = tl.load(
                block_tables_ptr + g * stride_bt_b + offs_n // BLOCK_SIZE,
                mask=nmask,
                other=0,
            )
            slot = (
                blk.to(tl.int64) * stride_c_b
                + (offs_n % BLOCK_SIZE).to(tl.int64) * stride_c_t
                + hk.to(tl.int64) * stride_c_h
            )
            k = _mx_dequant_block(
                cache_ptr, slot, 0, nmask, BLOCK_N, D, N_GROUPS, K4, SHIFT,
                F16OUT=K2 and not K4, E2M1FAST=K3 and K4,
            )
            v = _mx_dequant_block(
                cache_ptr, slot, v_off, nmask, BLOCK_N, D, N_GROUPS, V4, SHIFT,
                F16OUT=K2 and not V4, E2M1FAST=K3 and V4,
            )
            if (K2 and not K4) or (K3 and K4):
                # K2/K3 packed lanes: k is already fp16 — no convert, the
                # packed multiply already happened at dequant
                scores = tl.dot(q16, tl.trans(k)) * sm_scale
            else:
                scores = tl.dot(q16, tl.trans(k).to(tl.float16)) * sm_scale
            # per-lane causal + tile + pad-lane mask, v2's -inf semantics
            rmask = (offs_n[None, :] < tl.minimum(ends[:, None], split_end)) & (
                lane_ok[:, None] & nmask[None, :]
            )
            scores = tl.where(rmask, scores, -float("inf"))
            m_new = tl.maximum(m, tl.max(scores, 1))
            m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
            p = tl.exp(scores - m_safe[:, None])
            alpha = tl.exp(m - m_safe)
            lrow = lrow * alpha + tl.sum(p, 1)
            if (K2 and not V4) or (K3 and V4):
                acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
            else:
                acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v.to(tl.float16))
            m = m_new

    safe_l = tl.where(lrow > 0.0, lrow, 1.0)
    out = acc / safe_l[:, None]
    lse = tl.where(lrow > 0.0, m + tl.log(safe_l), -float("inf"))
    base = (
        (g * R_TILE + row_b) * stride_mid_b
        + (hk * N_REP + rep) * stride_mid_h
        + sid * stride_mid_s
    )
    tl.store(mid_ptr + base[:, None] + offs_d[None, :], out, mask=lane_ok[:, None])
    tl.store(mid_ptr + base + D, lse, mask=lane_ok)


@triton.jit
def _mx_decode_split_dot2(
    q_ptr,
    cache_ptr,
    block_tables_ptr,
    limits_ptr,  # [R] per-row causal limits (rows grouped: g*R_TILE..+R_TILE-1)
    mid_ptr,  # [R, Hq, NUM_SPLITS, D+1] f32 — same layout v2/v3/v4/v5 write
    sm_scale,
    stride_q_b,
    stride_q_h,
    stride_mid_b,
    stride_mid_h,
    stride_mid_s,
    stride_bt_b,
    stride_c_b,
    stride_c_t,
    stride_c_h,
    D: tl.constexpr,
    N_GROUPS: tl.constexpr,
    K4: tl.constexpr,
    V4: tl.constexpr,
    R_TILE: tl.constexpr,
    N_REP: tl.constexpr,
    M_LANES: tl.constexpr,
    M_PAD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    SHIFT: tl.constexpr,  # accepted for v5 signature parity; IGNORED —
    # v7 implements the join flavor only (the r183-certified unpack;
    # join and shift are semantically identical, so ignoring is sound)
    TILE_FLOOR: tl.constexpr = 4,  # v5 parity (the r193 sweep knob)
    K2: tl.constexpr = 0,  # 1 = packed-fp16 dequant on e4m3 payloads
    K3: tl.constexpr = 0,  # 1 = e2m1 payloads via e4m3-byte map (packed)
):
    # v7 (Phase 7 attempt 1, 2026-11-19): the v5 split-dot with the FA
    # walk discipline — RAW-TILE DOUBLE BUFFERING. The T1 attribution
    # verdict (r191): the converged v5/v2 kernels sit 20-35x over ctrl
    # FA at G1@32K and r182's ablation floor (dot+load+addr+reductions)
    # is the bt->slot->gather latency chain; Triton's num_stages
    # pipeliner cannot prefetch through it because the gather addresses
    # are DATA-DEPENDENT (slot = f(loaded bt); r177's stages no-op).
    # v7 breaks the chain by hand: each iteration prefetches the NEXT
    # tile's block ids at the loop top (max cover) and its RAW packed
    # bytes right after the current tile's scores dot (covered by the
    # softmax + p.V dot), while dequantizing at consume time. Raw tiles
    # are 4-8 KB per side (vs 16-32 KB dequantized) so the double
    # buffer rides registers without the spill ladder. Steady-state
    # tile latency: max(load, dot) instead of the sum. Everything else
    # is v5 verbatim — mid/combine two-launch, the v6 >=4-tile split
    # rule, m/l law, K2/K3 packed lanes, join-flavor nibble interleave.
    # Numerics: the v5 class, gate d <= 2e-3. Behind ARC_MXKV_V7=1
    # (call-time read in mx_decode_rows_dot — capture law).
    g = tl.program_id(0)
    hk = tl.program_id(1)
    sid = tl.program_id(2)

    offs_m = tl.arange(0, M_PAD)
    lane_ok = offs_m < M_LANES
    row_b = offs_m // N_REP
    rep = offs_m % N_REP
    ends = tl.load(limits_ptr + g * R_TILE + row_b, mask=lane_ok, other=0)
    walk_end = tl.max(ends, 0)

    n_tiles = (walk_end + BLOCK_N - 1) // BLOCK_N
    s_eff = tl.minimum(NUM_SPLITS, tl.maximum(1, n_tiles // TILE_FLOOR))
    split_len = (walk_end + s_eff - 1) // s_eff
    split_start = split_len * sid
    split_end = tl.minimum(split_start + split_len, walk_end)

    offs_d = tl.arange(0, D)
    q16 = tl.load(
        q_ptr
        + (g * R_TILE + row_b)[:, None] * stride_q_b
        + (hk * N_REP + rep)[:, None] * stride_q_h
        + offs_d[None, :],
        mask=lane_ok[:, None],
        other=0.0,
    ).to(tl.float16)

    m = tl.full((M_PAD,), -float("inf"), dtype=tl.float32)
    lrow = tl.zeros((M_PAD,), dtype=tl.float32)
    acc = tl.zeros((M_PAD, D), dtype=tl.float32)

    if split_start < split_end:
        v_off = (D // 2 if K4 else D) + N_GROUPS
        offs_g = tl.arange(0, N_GROUPS)
        # raw spans: payload width per side (e2m1 nibbles are D//2 bytes)
        offs_pk = tl.arange(0, D // 2) if K4 else tl.arange(0, D)
        offs_pv = tl.arange(0, D // 2) if V4 else tl.arange(0, D)
        k_sc_off = (D // 2 if K4 else D) + 0  # scale bytes follow K payload
        v_sc_off = v_off + (D // 2 if V4 else D)

        # ---- prologue: tile 0 raw fetch
        offs_nc = split_start + tl.arange(0, BLOCK_N)
        nmask_c = offs_nc < split_end
        bt_c = tl.load(
            block_tables_ptr + g * stride_bt_b + offs_nc // BLOCK_SIZE,
            mask=nmask_c,
            other=0,
        )
        slot_c = (
            bt_c.to(tl.int64) * stride_c_b
            + (offs_nc % BLOCK_SIZE).to(tl.int64) * stride_c_t
            + hk.to(tl.int64) * stride_c_h
        )
        gmask_c = nmask_c[:, None]
        codesk_c = tl.load(
            cache_ptr + slot_c[:, None] + k_sc_off + offs_g[None, :],
            mask=gmask_c, other=0,
        )
        rawk_c = tl.load(
            cache_ptr + slot_c[:, None] + 0 + offs_pk[None, :],
            mask=gmask_c, other=0,
        )
        codesv_c = tl.load(
            cache_ptr + slot_c[:, None] + v_sc_off + offs_g[None, :],
            mask=gmask_c, other=0,
        )
        rawv_c = tl.load(
            cache_ptr + slot_c[:, None] + v_off + offs_pv[None, :],
            mask=gmask_c, other=0,
        )

        n_walk = (split_end - split_start + BLOCK_N - 1) // BLOCK_N
        for t in range(0, n_walk):
            # ---- prefetch: NEXT tile's block ids at the loop top
            # (independent gather, one full tile of cover)
            offs_nn = split_start + (t + 1) * BLOCK_N + tl.arange(0, BLOCK_N)
            nmask_n = offs_nn < split_end
            bt_n = tl.load(
                block_tables_ptr + g * stride_bt_b + offs_nn // BLOCK_SIZE,
                mask=nmask_n,
                other=0,
            )

            # ---- consume current: K dequant-at-use + scores dot
            if K4:
                if K3:
                    sc16k = tl.reshape(
                        tl.broadcast_to(
                            _f16_scale(tl.exp2(codesk_c.to(tl.float32) - 127.0))[:, :, None],
                            (BLOCK_N, N_GROUPS, 32),
                        ),
                        (BLOCK_N, D),
                    )
                    lok = _e2m1_byte(rawk_c & 0xF)
                    hik = _e2m1_byte(rawk_c >> 4)
                    b8k = tl.reshape(tl.join(lok, hik), (BLOCK_N, D))
                    k16 = b8k.to(tl.float8e4nv, bitcast=True).to(tl.float16) * sc16k
                else:
                    sc_k = tl.reshape(
                        tl.broadcast_to(
                            tl.exp2(codesk_c.to(tl.float32) - 127.0)[:, :, None],
                            (BLOCK_N, N_GROUPS, 32),
                        ),
                        (BLOCK_N, D),
                    )
                    lok = _mx_dequant_e2m1(rawk_c & 0xF)
                    hik = _mx_dequant_e2m1(rawk_c >> 4)
                    k16 = tl.reshape(tl.join(lok, hik), (BLOCK_N, D)) * sc_k
            else:
                if K2:
                    sc16k = tl.reshape(
                        tl.broadcast_to(
                            _f16_scale(tl.exp2(codesk_c.to(tl.float32) - 127.0))[:, :, None],
                            (BLOCK_N, N_GROUPS, 32),
                        ),
                        (BLOCK_N, D),
                    )
                    k16 = rawk_c.to(tl.float8e4nv, bitcast=True).to(tl.float16) * sc16k
                else:
                    sc_k = tl.reshape(
                        tl.broadcast_to(
                            tl.exp2(codesk_c.to(tl.float32) - 127.0)[:, :, None],
                            (BLOCK_N, N_GROUPS, 32),
                        ),
                        (BLOCK_N, D),
                    )
                    k16 = rawk_c.to(tl.float8e4nv, bitcast=True).to(tl.float32) * sc_k
            scores = tl.dot(q16, tl.trans(k16).to(tl.float16)) * sm_scale

            # ---- issue: next tile's raw bytes right after the scores
            # dot (covered by softmax + p.V + the next iteration's head)
            slot_n = (
                bt_n.to(tl.int64) * stride_c_b
                + (offs_nn % BLOCK_SIZE).to(tl.int64) * stride_c_t
                + hk.to(tl.int64) * stride_c_h
            )
            gmask_n = nmask_n[:, None]
            codesk_n = tl.load(
                cache_ptr + slot_n[:, None] + k_sc_off + offs_g[None, :],
                mask=gmask_n, other=0,
            )
            rawk_n = tl.load(
                cache_ptr + slot_n[:, None] + 0 + offs_pk[None, :],
                mask=gmask_n, other=0,
            )

            # ---- consume current: mask + online softmax (v5 law)
            rmask = (offs_nc[None, :] < tl.minimum(ends[:, None], split_end)) & (
                lane_ok[:, None] & nmask_c[None, :]
            )
            scores = tl.where(rmask, scores, -float("inf"))
            m_new = tl.maximum(m, tl.max(scores, 1))
            m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
            p = tl.exp(scores - m_safe[:, None])
            alpha = tl.exp(m - m_safe)
            lrow = lrow * alpha + tl.sum(p, 1)

            # ---- consume current: V dequant-at-use + p.V dot
            if V4:
                if K3:
                    sc16v = tl.reshape(
                        tl.broadcast_to(
                            _f16_scale(tl.exp2(codesv_c.to(tl.float32) - 127.0))[:, :, None],
                            (BLOCK_N, N_GROUPS, 32),
                        ),
                        (BLOCK_N, D),
                    )
                    lov = _e2m1_byte(rawv_c & 0xF)
                    hiv = _e2m1_byte(rawv_c >> 4)
                    b8v = tl.reshape(tl.join(lov, hiv), (BLOCK_N, D))
                    v16 = b8v.to(tl.float8e4nv, bitcast=True).to(tl.float16) * sc16v
                else:
                    sc_v = tl.reshape(
                        tl.broadcast_to(
                            tl.exp2(codesv_c.to(tl.float32) - 127.0)[:, :, None],
                            (BLOCK_N, N_GROUPS, 32),
                        ),
                        (BLOCK_N, D),
                    )
                    lov = _mx_dequant_e2m1(rawv_c & 0xF)
                    hiv = _mx_dequant_e2m1(rawv_c >> 4)
                    v16 = tl.reshape(tl.join(lov, hiv), (BLOCK_N, D)) * sc_v
            else:
                if K2:
                    sc16v = tl.reshape(
                        tl.broadcast_to(
                            _f16_scale(tl.exp2(codesv_c.to(tl.float32) - 127.0))[:, :, None],
                            (BLOCK_N, N_GROUPS, 32),
                        ),
                        (BLOCK_N, D),
                    )
                    v16 = rawv_c.to(tl.float8e4nv, bitcast=True).to(tl.float16) * sc16v
                else:
                    sc_v = tl.reshape(
                        tl.broadcast_to(
                            tl.exp2(codesv_c.to(tl.float32) - 127.0)[:, :, None],
                            (BLOCK_N, N_GROUPS, 32),
                        ),
                        (BLOCK_N, D),
                    )
                    v16 = rawv_c.to(tl.float8e4nv, bitcast=True).to(tl.float32) * sc_v
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v16.to(tl.float16))
            m = m_new

            # ---- issue: next tile's V raw bytes under the p.V dot's tail
            codesv_n = tl.load(
                cache_ptr + slot_n[:, None] + v_sc_off + offs_g[None, :],
                mask=gmask_n, other=0,
            )
            rawv_n = tl.load(
                cache_ptr + slot_n[:, None] + v_off + offs_pv[None, :],
                mask=gmask_n, other=0,
            )

            # ---- rotate the double buffer
            offs_nc = offs_nn
            nmask_c = nmask_n
            codesk_c = codesk_n
            rawk_c = rawk_n
            codesv_c = codesv_n
            rawv_c = rawv_n

    safe_l = tl.where(lrow > 0.0, lrow, 1.0)
    out = acc / safe_l[:, None]
    lse = tl.where(lrow > 0.0, m + tl.log(safe_l), -float("inf"))
    base = (
        (g * R_TILE + row_b) * stride_mid_b
        + (hk * N_REP + rep) * stride_mid_h
        + sid * stride_mid_s
    )
    tl.store(mid_ptr + base[:, None] + offs_d[None, :], out, mask=lane_ok[:, None])
    tl.store(mid_ptr + base + D, lse, mask=lane_ok)


@triton.jit
def _mx_decode_combine(
    mid_ptr,
    out_ptr,
    stride_mid_b,
    stride_mid_h,
    stride_mid_s,
    stride_o_b,
    stride_o_h,
    D: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,  # split-chunk tile (32 — SLM law, NOT pow2(NUM_SPLITS))
):
    # Stage 2: log-sum-exp weighted combine of the split partials.
    # out = sum_s w_s * (acc_s/l_s) / sum_s w_s with w_s = exp(lse_s -
    # max_s lse_s) — the standard flash-decoding split reduction; empty
    # splits carry lse=-inf -> w=0; an all-empty sequence (l_sum=0)
    # reduces to defined zeros (v1 zero-seq semantics).
    #
    # v6 chunked form (A14 deep-split law): NUM_SPLITS now runs to 256
    # on the v5 lane, and a (NUM_SPLITS, D) tile blows SLM past 32
    # splits — so the reduction runs as a running (m, l, acc) over
    # 32-split chunks. One chunk (the 32-split lanes v2/v3/v4) is the
    # certified single-pass math verbatim: init m=-inf/l=0/acc=0 makes
    # the first-chunk update collapse to the direct form.
    b = tl.program_id(0)
    hq = tl.program_id(1)
    offs_d = tl.arange(0, D)
    base = b * stride_mid_b + hq * stride_mid_h
    m_run = -float("inf")
    l_run = 0.0
    acc_run = tl.zeros((D,), dtype=tl.float32)
    for s0 in range(0, NUM_SPLITS, BLOCK_S):
        offs_s = s0 + tl.arange(0, BLOCK_S)
        smask = offs_s < NUM_SPLITS
        m = tl.load(
            mid_ptr + base + offs_s * stride_mid_s + D,
            mask=smask,
            other=-float("inf"),
        )
        m_new = tl.maximum(m_run, tl.max(m, 0))
        # exp(-inf - (-inf)) = nan: clamp the anchor when every split
        # so far is empty.
        safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        w = tl.exp(m - safe)
        w_run = tl.exp(m_run - safe)
        accs = tl.load(
            mid_ptr + base + offs_s[:, None] * stride_mid_s + offs_d[None, :],
            mask=smask[:, None],
            other=0.0,
        )
        acc_run = acc_run * w_run + tl.sum(w[:, None] * accs, axis=0)
        l_run = l_run * w_run + tl.sum(w, 0)
        m_run = m_new
    out = acc_run / tl.where(l_run > 0.0, l_run, 1.0)
    tl.store(out_ptr + b * stride_o_b + hq * stride_o_h + offs_d, out)


_MX_SPLIT_MAX = 32  # wheel parity (max_num_kv_splits)
_mid_cache: dict = {}

# Per-format (BLOCK_N, num_warps, num_stages, shift_flavor) — A9
# true-shape rebake (D=256, HK=4, Hq=24 — the REAL qwen3.8-27b-fp8
# geometry; results/2026-11-12-p647-decode-perf-research/legA9): the
# cert25x table was factorial winners at HK=8/Hq=32/D=128 where v3's
# shared walk + BLOCK_N=64 won; at the true shape BLOCK_N=32 wins every
# serve cell (B=8@2048: 1.41/1.17/1.52 ms; B=1@4K/32K) and v2's
# per-q-head grid beats the v3 GQA walk at B>1 (v3 B=8 2.2-6.1 ms —
# the N_REP=6 unroll spills at BLOCK_N=64/D=256). v3 keeps ONE niche
# (B=1 @1K: 0.33 vs v2's 0.74 ms) — reachable via ARC_MXKV_DECODER=v3.
# Flavor law unchanged (mxk8v4 shift, mxfp4 join, mxfp8 flat). Warps:
# mxfp8 4 (e4m3 K, lighter V leg), mxfp4 8 (double e2m1).
_MX_TUNE = {
    "mxfp8": (32, 4, 2, False),
    "mxfp4": (32, 8, 2, False),
    "mxk8v4": (32, 8, 2, True),
}

# v6 deep-split tune for the v5 dot lane ONLY (A14): the split cap is
# a call-time env read (static during serving — capture law) so the
# offline sweep can walk it without re-imports: ARC_MXKV_V5_SPLITS=32
# + BN=32 reproduces the A13 v5 grid for A/B. Flavor follows _MX_TUNE's
# per-format law.
#
# A14 sweep verdict (r173, cert25z, winner table banked outA14):
# BLOCK_N=64 is REFUTED at every cell — mxfp8 G8 0.64-0.69x, mxfp4
# 0.68-0.74x, mxk8v4 0.79-0.85x (the double-N tile's extra register
# pressure re-climbs the A9 spill slope even without the tuple unroll;
# only mxfp8 G1@8K partially recovers at 1.48-1.54x, still behind
# BN=32's 1.76x). BN=32 + the adaptive split cap is the winner:
# mxfp8 G1 1.76x@8K / 1.66x@32K (2.09 / 5.25 ms), G8 1.02-1.05x;
# mxfp4/mxk8v4 splits-neutral (their binder is the per-CTA e2m1
# unpack ALU wall, not grid starvation — K2 research lane). Tune table
# mirrors _MX_TUNE's BN=32 warps law.
_V5_SPLIT_DEFAULT = 256
_V5_TUNE = {
    "mxfp8": (32, 4, 2, False),
    "mxfp4": (32, 8, 2, False),
    "mxk8v4": (32, 8, 2, True),
}


def _v5_splits() -> int:
    s = int(os.environ.get("ARC_MXKV_V5_SPLITS", "") or _V5_SPLIT_DEFAULT)
    return max(1, min(1024, s))


def _split_launch(
    stage1,
    grid_heads,
    q: torch.Tensor,
    cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: float,
    block_size: int,
    block_n: int,
    shift: bool,
    window: int,
    num_warps: int,
    num_stages: int,
) -> torch.Tensor:
    """Shared split-KV launcher (stage 1 + stage 2). The mid buffer is
    cached per (B, Hq, splits, D, device) — allocated once per shape on
    the eager warmup and reused (graph law: no allocation inside a
    capture). Stage 1 runs at (B, grid_heads, _MX_SPLIT_MAX) — Hq for
    v2, Hk for the GQA-batched v3 — and the combine always at (B, Hq);
    the mid layout is identical for both."""
    bsz, hq, d = q.shape
    hk = cache.shape[2]
    sb = cache.shape[-1]
    want = {
        f: slot_bytes(d, f) for f in ("mxfp8", "mxfp4", "mxk8v4")
    }
    fmt = next(f for f, w in want.items() if w == sb)
    out = torch.empty_like(q)
    key = (bsz, hq, _MX_SPLIT_MAX, d, str(q.device))
    mid = _mid_cache.get(key)
    if mid is None:
        mid = torch.empty(
            bsz, hq, _MX_SPLIT_MAX, d + 1, dtype=torch.float32, device=q.device
        )
        _mid_cache[key] = mid
    stage1[(bsz, grid_heads, _MX_SPLIT_MAX)](
        q,
        cache,
        block_tables,
        seq_lens,
        mid,
        sm_scale,
        q.stride(0),
        q.stride(1),
        mid.stride(0),
        mid.stride(1),
        mid.stride(2),
        block_tables.stride(0),
        cache.stride(0),
        cache.stride(1),
        cache.stride(2),
        D=d,
        N_GROUPS=d // 32,
        K4=fmt == "mxfp4",
        V4=fmt in ("mxfp4", "mxk8v4"),
        N_REP=hq // hk,
        BLOCK_SIZE=block_size,
        BLOCK_N=block_n,
        NUM_SPLITS=_MX_SPLIT_MAX,
        SHIFT=shift,
        WINDOW=window,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    _mx_decode_combine[(bsz, hq)](
        mid,
        out,
        mid.stride(0),
        mid.stride(1),
        mid.stride(2),
        out.stride(0),
        out.stride(1),
        D=d,
        NUM_SPLITS=_MX_SPLIT_MAX,
        BLOCK_S=triton.next_power_of_2(_MX_SPLIT_MAX),
        num_warps=1,
    )
    return out


def _mx_decode_v2(
    q: torch.Tensor,
    cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: float,
    block_size: int,
    block_n: int,
    shift: bool,
    window: int = 0,
    num_warps: int = 4,
    num_stages: int = 2,
) -> torch.Tensor:
    """Split-KV decode (per-q-head stage 1). Tuning surface and A4-A6
    evidence: see the module header and _MX_TUNE."""
    hq = q.shape[1]
    return _split_launch(
        _mx_decode_split, hq, q, cache, block_tables, seq_lens, sm_scale,
        block_size, block_n, shift, window, num_warps, num_stages,
    )


def mx_decode_rows(
    q: torch.Tensor,
    cache: torch.Tensor,
    block_tables: torch.Tensor,
    limits: torch.Tensor,
    sm_scale: float,
    block_size: int | None = None,  # r269: None = the cache's own page
    block_n: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
    r_tile: int = 4,
) -> torch.Tensor:
    """v4 verify-row-shared decode (A11 lever 2). q [R, Hq, D];
    block_tables [G, max_blocks] ONE row per group of r_tile rows
    (rows g*r_tile..+r_tile share request g's blocks); limits [R] the
    per-row causal limits (LIMIT-LAW values). Returns [R, Hq, D].

    ONE walk + ONE K/V dequant per tile serve all r_tile rows — the
    ALU the A10 attribution showed binding at oversubscription
    amortizes r_tile-fold; per-row state is HALF of v3's spilled GQA
    unroll. Format, tune, and flavor resolve exactly like mx_decode's
    v2/v3 lanes (per-format _MX_TUNE winners); mid layout and the
    combine stage are v2's, so the split regrouping vs per-row v2 is
    the only numeric difference (A11 S-sweep class: 2-3e-8).
    """
    r, hq, d = q.shape
    if r % r_tile != 0:
        raise ValueError(f"rows ({r}) not a multiple of r_tile ({r_tile})")
    g = r // r_tile
    if block_size is None:
        # r269 D-B fix: the cache's OWN page. The old default 64 walked
        # page-128 pools HALF-page at seq_len>64 (block bt[j//64], pos
        # j%64 -- wrong rows / off-table walks on the gemma global pool;
        # qwen's p64 pools were immune). Explicit-page callers unchanged.
        block_size = cache.shape[1]
    hk = cache.shape[2]
    sb = cache.shape[-1]
    want = {f: slot_bytes(d, f) for f in ("mxfp8", "mxfp4", "mxk8v4")}
    fmt = next(f for f, w in want.items() if w == sb)
    bn_t, nw_t, ns_t, sh_t = _MX_TUNE[fmt]
    block_n = bn_t if block_n is None else block_n
    num_warps = nw_t if num_warps is None else num_warps
    num_stages = ns_t if num_stages is None else num_stages
    shift = sh_t if _SHIFT is None else _SHIFT
    out = torch.empty_like(q)
    key = (r, hq, _MX_SPLIT_MAX, d, str(q.device))
    mid = _mid_cache.get(key)
    if mid is None:
        mid = torch.empty(
            r, hq, _MX_SPLIT_MAX, d + 1, dtype=torch.float32, device=q.device
        )
        _mid_cache[key] = mid
    _mx_decode_split_rows[(g, hq, _MX_SPLIT_MAX)](
        q,
        cache,
        block_tables,
        limits,
        mid,
        sm_scale,
        q.stride(0),
        q.stride(1),
        mid.stride(0),
        mid.stride(1),
        mid.stride(2),
        block_tables.stride(0),
        cache.stride(0),
        cache.stride(1),
        cache.stride(2),
        D=d,
        N_GROUPS=d // 32,
        K4=fmt == "mxfp4",
        V4=fmt in ("mxfp4", "mxk8v4"),
        R_TILE=r_tile,
        N_REP=hq // hk,
        BLOCK_SIZE=block_size,
        BLOCK_N=block_n,
        NUM_SPLITS=_MX_SPLIT_MAX,
        SHIFT=shift,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    _mx_decode_combine[(r, hq)](
        mid,
        out,
        mid.stride(0),
        mid.stride(1),
        mid.stride(2),
        out.stride(0),
        out.stride(1),
        D=d,
        NUM_SPLITS=_MX_SPLIT_MAX,
        BLOCK_S=triton.next_power_of_2(_MX_SPLIT_MAX),
        num_warps=1,
    )
    return out


def mx_decode_rows_dot(
    q: torch.Tensor,
    cache: torch.Tensor,
    block_tables: torch.Tensor,
    limits: torch.Tensor,
    sm_scale: float,
    block_size: int | None = None,  # r269: None = the cache's own page
    block_n: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
    r_tile: int = 4,
) -> torch.Tensor:
    """v5 XMX verify-row decode (A11 lever 3): the v4 row-group walk with
    the score path in tl.dot — (M_PAD, D) @ (D, BLOCK_N) fp16 operands,
    f32 accumulate; M packs the r_tile verify rows x N_REP q-heads of one
    kv-head (24 real lanes, padded to 32 for the tl.arange power-of-2
    law; MMA wants >= 16). q [R, Hq, D]; block_tables [G, max_blocks]
    one row per group; limits [R] per-row causal limits. Returns
    [R, Hq, D]. Numerics: fp16 operand products with f32 accumulation —
    the ctrl fp8 lane's own class (gate d <= 2e-3 vs per-row v2)."""
    if block_size is None:
        # r269 D-B fix: the cache's OWN page. The old default 64 walked
        # page-128 pools HALF-page at seq_len>64 (block bt[j//64], pos
        # j%64 -- wrong rows / off-table walks on the gemma global pool;
        # qwen's p64 pools were immune). Explicit-page callers unchanged.
        block_size = cache.shape[1]
    r, hq, d = q.shape
    if r % r_tile != 0:
        raise ValueError(f"rows ({r}) not a multiple of r_tile ({r_tile})")
    g = r // r_tile
    hk = cache.shape[2]
    if hq % hk != 0:
        raise ValueError(f"Hq ({hq}) not a multiple of Hk ({hk})")
    n_rep = hq // hk
    sb = cache.shape[-1]
    want = {f: slot_bytes(d, f) for f in ("mxfp8", "mxfp4", "mxk8v4")}
    fmt = next(f for f, w in want.items() if w == sb)
    # v6 line: the dot lane runs its OWN tune (BLOCK_N=64 MMA) and its
    # OWN split cap (256, adaptive >= 4-tile rule in-kernel). Env
    # overrides are call-time reads — static during serving (capture
    # law) — so the sweep harness walks the space without re-imports.
    bn_t, nw_t, ns_t, sh_t = _V5_TUNE[fmt]
    bn_env = os.environ.get("ARC_MXKV_V5_BN")
    nw_env = os.environ.get("ARC_MXKV_V5_WARPS")
    block_n = int(bn_env) if bn_env else (bn_t if block_n is None else block_n)
    num_warps = int(nw_env) if nw_env else (nw_t if num_warps is None else num_warps)
    num_stages = ns_t if num_stages is None else num_stages
    shift = sh_t if _SHIFT is None else _SHIFT
    splits = _v5_splits()
    # r193 deep-split re-sweep: the v6 >=4-tile floor was tuned pre-K2/K3
    # (per-tile scalar-ALU dominated); the packed lanes cut the per-tile
    # cost, so floor 1-2 re-opens — deep splits REMOVE serial
    # bt->slot->gather chain tiles instead of pipelining them (the r192
    # toolchain verdict: no in-language prefetch on the XPU lane).
    # DEFAULT 2 since r195 (2026-11-19): the e2e confirmation banked
    # m8q n1 -10.4% at 32K / -5 at 16K, mkq -4%, m4q null (v2 lane),
    # no regressions, ACCEPT_KNEE_PASS x3. The kernel constexpr stays 4
    # (certified-signature freeze); this launcher default is the flip
    # site. Call-time read — static during serving (capture law).
    tfl = int(os.environ.get("ARC_MXKV_V5_TFLOOR", "2") or 2)
    # K2 packed-fp16 dequant lane (r177 scalar-ALU wall; module header).
    # Default ON since cert25zb; "0" reverts to the f32 path. Call-time
    # read — static during serving (capture law).
    k2 = os.environ.get("ARC_MXKV_K2", "1") != "0"
    # K3 e2m1 fast-unpack lane — independent knob so the A/B attributes.
    # Default ON since cert25zb; "0" reverts to the f32 unpack.
    k3 = os.environ.get("ARC_MXKV_K3", "1") != "0"
    out = torch.empty_like(q)
    key = (r, hq, splits, d, str(q.device))
    mid = _mid_cache.get(key)
    if mid is None:
        mid = torch.empty(
            r, hq, splits, d + 1, dtype=torch.float32, device=q.device
        )
        _mid_cache[key] = mid
    m_lanes = r_tile * n_rep
    # v7 (Phase 7 attempt 1): the FA-shaped walk — raw-tile double
    # buffering, dequant-at-consume (kernel docstring + module header).
    # Opt-in via ARC_MXKV_V7=1, call-time read — static during serving
    # (capture law); the certified v5 stays the default until the
    # T1-cell A/B earns the flip. SHIFT passes through for signature
    # parity (v7 ignores it; join is the implemented flavor).
    kernel = (
        _mx_decode_split_dot2
        if os.environ.get("ARC_MXKV_V7", "0") == "1"
        else _mx_decode_split_dot
    )
    kernel[(g, hk, splits)](
        q,
        cache,
        block_tables,
        limits,
        mid,
        sm_scale,
        q.stride(0),
        q.stride(1),
        mid.stride(0),
        mid.stride(1),
        mid.stride(2),
        block_tables.stride(0),
        cache.stride(0),
        cache.stride(1),
        cache.stride(2),
        D=d,
        N_GROUPS=d // 32,
        K4=fmt == "mxfp4",
        V4=fmt in ("mxfp4", "mxk8v4"),
        R_TILE=r_tile,
        N_REP=n_rep,
        M_LANES=m_lanes,
        M_PAD=triton.next_power_of_2(m_lanes),
        BLOCK_SIZE=block_size,
        BLOCK_N=block_n,
        NUM_SPLITS=splits,
        SHIFT=shift,
        TILE_FLOOR=tfl,
        K2=k2,
        K3=k3,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    _mx_decode_combine[(r, hq)](
        mid,
        out,
        mid.stride(0),
        mid.stride(1),
        mid.stride(2),
        out.stride(0),
        out.stride(1),
        D=d,
        NUM_SPLITS=splits,
        BLOCK_S=32,
        num_warps=1,
    )
    return out


def _mx_decode_v3(
    q: torch.Tensor,
    cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: float,
    block_size: int,
    block_n: int,
    shift: bool,
    window: int = 0,
    num_warps: int = 4,
    num_stages: int = 2,
) -> torch.Tensor:
    """GQA-batched split-KV decode (per-kv-head stage 1 serving all
    N_REP q-heads): the pointer chase amortizes N_REP-fold. A7 is its
    A/B leg; see the module header for the A6 pointer-chase evidence."""
    hk = cache.shape[2]
    return _split_launch(
        _mx_decode_split_gqa, hk, q, cache, block_tables, seq_lens, sm_scale,
        block_size, block_n, shift, window, num_warps, num_stages,
    )


def mx_decode(
    q: torch.Tensor,
    cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: float,
    block_size: int | None = None,  # r269: None = the cache's own page
    block_n: int | None = None,
    decoder: str | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
    sliding_window: int | None = None,  # r278: windowed decode floor
) -> torch.Tensor:
    """Host wrapper. q [B, Hq, D] fp32 device; cache uint8 paged
    [num_blocks, block_size, Hk, slot_bytes(fmt)] (format inferred from
    slot width, mx_layout law); block_tables int32 [B, max_blocks];
    seq_lens int32 [B]. Returns [B, Hq, D] fp32.

    decoder: None -> ARC_MXKV_DECODER -> "v2" (the A9 true-shape serve
    winner: per-q-head split stage 1); "v3" = the GQA-batched split
    (solo-short-ctx niche); "v1" = the bit-frozen certified path (see
    the module header). block_n/num_warps/num_stages default to the
    per-format _MX_TUNE winners for v2/v3 (None) and to v1's frozen
    (128, 4); explicit values override — the A/B harness's tuning face.
    Unpack flavor: ARC_MXKV_UNPACK/_SHIFT override the table's
    per-format flavor.
    """
    if block_size is None:
        # r269 D-B fix: the cache's OWN page. The old default 64 walked
        # page-128 pools HALF-page at seq_len>64 (block bt[j//64], pos
        # j%64 -- wrong rows / off-table walks on the gemma global pool;
        # qwen's p64 pools were immune). Explicit-page callers unchanged.
        block_size = cache.shape[1]
    dec = decoder or _DECODER
    if dec != "v1":
        sb = cache.shape[-1]
        d = q.shape[-1]
        want = {
            f: slot_bytes(d, f) for f in ("mxfp8", "mxfp4", "mxk8v4")
        }
        fmt = next(f for f, w in want.items() if w == sb)
        bn_t, nw_t, ns_t, sh_t = _MX_TUNE[fmt]
        block_n = bn_t if block_n is None else block_n
        num_warps = nw_t if num_warps is None else num_warps
        num_stages = ns_t if num_stages is None else num_stages
        # flavor: env/harness override (_SHIFT set) > per-format table
        shift = sh_t if _SHIFT is None else _SHIFT
        launch = _mx_decode_v2 if dec == "v2" else _mx_decode_v3
        return launch(
            q, cache, block_tables, seq_lens, sm_scale, block_size, block_n,
            shift, int(sliding_window or 0), num_warps, num_stages,
        )
    # v1 is bit-frozen: fixed launch config (BLOCK_N=block_n — default
    # 128 — and its hardcoded num_warps=4); tuning params are v2/v3's.
    block_n = 128 if block_n is None else block_n
    bsz, hq, d = q.shape
    hk = cache.shape[2]
    sb = cache.shape[-1]
    want = {
        f: slot_bytes(d, f) for f in ("mxfp8", "mxfp4", "mxk8v4")
    }
    fmt = next(f for f, w in want.items() if w == sb)
    out = torch.empty_like(q)
    _mx_decode[(bsz, hq)](
        q,
        cache,
        block_tables,
        seq_lens,
        out,
        sm_scale,
        q.stride(0),
        q.stride(1),
        out.stride(0),
        out.stride(1),
        block_tables.stride(0),
        cache.stride(0),
        cache.stride(1),
        cache.stride(2),
        D=d,
        N_GROUPS=d // 32,
        K4=fmt == "mxfp4",
        V4=fmt in ("mxfp4", "mxk8v4"),
        N_REP=hq // hk,
        BLOCK_SIZE=block_size,
        BLOCK_N=block_n,
        WINDOW=int(sliding_window or 0),
        num_warps=4,
    )
    return out
