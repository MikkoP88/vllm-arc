#!/usr/bin/env python3
# r374_mxqsa_form_probe.py -- the P7.6(d) MX-QSA mxfp8 mechanism probe.
#
# THE RUNG (plan P7.6, the MX KV lanes; r373 research bank
# results/2026-12-06-p76c-r373-mxqsa-research/ ruled the lane FEASIBLE on
# the delta list D1-D7): the first MX leg proves the MECHANISM at the
# simplest numerics BEFORE any tree edit -- the dense lane's certified MX
# machinery (mx_layout + mx_quant + triton_mx_store + triton_mx_decode)
# exercised at the qwen4 QSA geometry on the p74e image's INSTALLED bytes,
# read-only, no serve boot. The r371 FORM-probe pattern: probe first,
# edit second (the fast-cycle directive).
#
# THE GEOMETRY (every value recorded, never assumed):
#   head_dim 256, num_key_value_heads 2 -> 1 kv head per GPU at TP2,
#   16 query heads -> 8 per GPU (GQA 8:1); the engine's attention block
#   size on THIS hybrid is 1088 tokens (interface.py:933, ">= mamba page
#   size" -- the banked r370/r372 boots, results/2026-12-06-p76-*).
#   mxfp8 slot at D=256: 528 B vs the fp8 champion's 512 B (r373 §3).
#
# THE CELLS (one capture point per question, verdicts from recorded
# values only -- the end-to-end telemetry law; each cell an independent
# try block so a later defect can never zero a PROVEN earlier flag --
# the r371 run-1 lesson):
#   P0  ENV + provenance: versions, device, the installed module sha256s
#       (the exact bytes probed), the geometry echo.
#   P1  LAYOUT (D1): mx_layout's own parametric math at D=256 -- the
#       slot widths and byte offsets for all three formats, live.
#   P2  QUANT (D1 numerics): the mx_quant reference round-trip at D=256
#       -- normal-range max-rel bound (e4m3 half-ulp 2^-4 + bf16 noise),
#       below-floor fraction recorded separately (the r371 run-1 law),
#       zero / saturation / tiny rows, the E8M0 code census.
#   P3  STORE (D2 + the negative-slot guard law): the INSTALLED
#       triton_mx_store at [4, 1088, 1, 528] -- 2200 mapped rows vs the
#       mx_quant reference pack (bit-identical), unmapped bytes still
#       0xAA (the stale-buffer canary), one tok_block=-1 guard row with
#       a full-block-span sentinel before the pool (the P6.47
#       spec-corruption root cause, re-proved at this geometry).
#   P4A DECODE-V1 (D3 math): the bit-frozen v1 kernel over the stored
#       MX cache vs the decode_kv + exact-softmax fp32 reference.
#   P4B DECODE-V2 (D3 math): the serve-default v2 split kernel, same
#       reference -- the GQA 8:1 mapping exercised at the qwen4 ratio.
#   P5  SPEC (D4): the WHEEL's own AttentionSpec consuming
#       state_content_bytes=528 verbatim -- FullAttentionSpec at
#       block_size=1088, the page arithmetic vs the fp8 champion.
#   P6  MENU (D5): the installed QSA backend's supported_kv_cache_dtypes
#       (no MX -- the gate the rung extends), the impl/owner dtype
#       tuples, and the IEXP_QSA_DENSE landmine slice (no cache-dtype
#       term in the dense fast-path condition -- confirmed on the
#       installed bytes, qsa.py:250-277 class).
#   P7  SCALE-FREE (D6 record): mx_store/mx_decode carry NO scale
#       parameters (the MX slot is self-describing, E8M0 in-slot) while
#       the installed QSA sparse call passes per-layer k_scale/v_scale
#       -- the structural record for the D6 vehicle.
#   P8A EXT-MXK8V4 (record, NOT the rung gate): the same store+decode
#       cycle at slot 400 -- the champion candidate's mechanism, early.
#   P8B EXT-MXFP4 (record, NOT the rung gate): the same at slot 272 --
#       the max-capacity format's mechanism, early.
#
# VERDICT: rc 0 iff P1 + P2 + P3 (store, canary, guard) + P4A + P4B +
# P5 + P6 all hold; the P8 extension cells are RECORDED for the next
# rungs (a RED extension cell is a finding, never hidden, but the rung
# question is mxfp8 -- the r373 ladder).
import hashlib
import inspect
import sys
import traceback

import torch

from vllm_gaudi.xpu.patches.mx_kv.mx_layout import offsets, slot_bytes
from vllm_gaudi.xpu.patches.mx_kv.mx_quant import (
    decode_kv,
    encode_mxfp4,
    encode_mxfp8,
    encode_mxk8v4,
)
from vllm_gaudi.xpu.patches.mx_kv.triton_mx_decode import mx_decode
from vllm_gaudi.xpu.patches.mx_kv.triton_mx_store import mx_store

D = 256              # qwen4 QSA head_dim (banked config, r353)
HK = 1               # kv heads per GPU at TP2 (num_key_value_heads 2 // 2)
HQ = 8               # query heads per GPU at TP2 (16 // 2) -- GQA 8:1
PAGE = 1088          # the engine's attention block size on THIS hybrid
                     # (interface.py:933, the banked r370/r372 boots)
GROUP = 32           # OCP MX group width
NG = D // GROUP      # 8 E8M0 scale bytes per row per side
NB = 4               # probe pool blocks
NMAP = 2200          # mapped rows: blocks 0-1 full, block 2 rows 0-23
FMT_M8, FMT_K8V4, FMT_F4 = "mxfp8", "mxk8v4", "mxfp4"
SB = {FMT_M8: 528, FMT_K8V4: 400, FMT_F4: 272}
SM = D**-0.5
FLAGS = {
    "P1_LAYOUT": 0, "P2_QUANT": 0, "P3_STORE": 0, "P3_CANARY": 0,
    "P3_GUARD": 0, "P4A_DECODE_V1": 0, "P4B_DECODE_V2": 0, "P5_SPEC": 0,
    "P6_MENU": 0, "P7_SCALEFREE": 0, "P8A_EXT_MXKV4": 0, "P8B_EXT_MXFP4": 0,
}
DEV = "xpu"

print("R374_PROBE_BEGIN", flush=True)
torch.manual_seed(20261206)
assert torch.xpu.is_available(), "no XPU device in this container"


def sha_mod(mod):
    with open(mod.__file__, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


def make_rows(n):
    """bf16 [n, D] rows with per-group scale diversity (realistic K/V
    spread: E8M0 codes across a wide range, the normalizing quantizer's
    own domain)."""
    b = torch.randn(n, NG, GROUP, device=DEV, dtype=torch.float32)
    s = torch.exp2(torch.randint(-6, 7, (n, NG, 1), device=DEV).float())
    return (b * s).reshape(n, D).to(torch.bfloat16)


# ---- P0 ENV + provenance ----
try:
    import triton

    import vllm_gaudi.xpu.patches.mx_kv.mx_layout as mxl
    import vllm_gaudi.xpu.patches.mx_kv.mx_quant as mxq
    import vllm_gaudi.xpu.patches.mx_kv.triton_mx_decode as mxd
    import vllm_gaudi.xpu.patches.mx_kv.triton_mx_store as mxs
    import vllm_gaudi.xpu.qwen4.model  # noqa: F401  # PRODUCTION import order: model
    # fully initializes qsa.py first (model.py's `from .qsa import ...`);
    # a standalone qsa import reverses the qsa->model->qsa cycle and dies
    import vllm_gaudi.xpu.qwen4.qsa as qsa_mod

    print(
        "R374_P0_ENV_OK torch={} triton={} dev={} D={} HK={} HQ={} "
        "PAGE={} NG={} shas[mx_layout={} mx_quant={} store={} decode={} "
        "qsa={}]".format(
            torch.__version__, triton.__version__,
            torch.xpu.get_device_name(0), D, HK, HQ, PAGE, NG,
            sha_mod(mxl), sha_mod(mxq), sha_mod(mxs), sha_mod(mxd),
            sha_mod(qsa_mod),
        ),
        flush=True,
    )
except Exception:
    traceback.print_exc()
    print("R374_P0_ENV_FAIL", flush=True)

# ---- P1 LAYOUT (D1): the dense lane's own math at the QSA geometry ----
try:
    got = {f: slot_bytes(D, f) for f in (FMT_M8, FMT_K8V4, FMT_F4)}
    off = {f: offsets(D, f) for f in (FMT_M8, FMT_K8V4, FMT_F4)}
    assert got == SB, f"slot widths drifted: {got}"
    assert off[FMT_M8] == {"k": 0, "ks": 256, "v": 264, "vs": 520}, off[FMT_M8]
    assert off[FMT_K8V4] == {"k": 0, "ks": 256, "v": 264, "vs": 392}, off[FMT_K8V4]
    assert off[FMT_F4] == {"k": 0, "ks": 128, "v": 136, "vs": 264}, off[FMT_F4]
    print(
        "R374_P1_LAYOUT_OK slots={} offsets={} fp8_champion=512 "
        "ratios_vs_fp8 mxfp8={:.5f} mxk8v4={:.5f} mxfp4={:.5f}".format(
            got, off, SB[FMT_M8] / 512, SB[FMT_K8V4] / 512, SB[FMT_F4] / 512
        ),
        flush=True,
    )
    FLAGS["P1_LAYOUT"] = 1
except Exception:
    traceback.print_exc()
    print("R374_P1_LAYOUT_FAIL", flush=True)

# ---- P2 QUANT (D1 numerics): the reference round-trip at D=256 ----
try:
    x = make_rows(64)
    kq, kcode = encode_mxfp8(x)
    kb = torch.cat([kq, kcode], dim=-1)
    vq, vcode = encode_mxfp8(x)
    vb = torch.cat([vq, vcode], dim=-1)
    dec = decode_kv(kb, vb, FMT_M8, D)[0]
    xf = x.float()
    scale = torch.exp2(kcode.float() - 127.0)
    q = xf.reshape(64, NG, GROUP) / scale[:, :, None]
    normal = (q.abs() >= 2**-6).reshape(64, D)
    below_floor = 1.0 - (q.abs() < 2**-6).float().mean().item()
    denom = xf.abs().clamp_min(1e-30)
    rel = (dec - xf).abs() / denom
    max_rel = rel[normal].max().item()
    l2rel = ((dec - xf).norm() / xf.norm()).item()
    assert max_rel <= 0.07, f"normal-range bound blown: {max_rel}"
    # zero row: amax 0 -> code 0, payload 0, decode 0
    zq, zcode = encode_mxfp8(torch.zeros(1, D, device=DEV, dtype=torch.bfloat16))
    zrow = decode_kv(
        torch.cat([zq, zcode], dim=-1),
        torch.cat([zq, zcode], dim=-1),
        FMT_M8, D,
    )[0]
    zero_ok = bool(zcode.eq(0).all()) and bool(zrow.eq(0).all())
    # saturation row: amax exactly 448 * 2^3 -> code 130, byte 126 (448)
    xs = torch.randn(1, D, device=DEV, dtype=torch.float32) * 0.1
    xs[0, 5] = 448.0 * 8
    sq, scode = encode_mxfp8(xs.to(torch.bfloat16))
    srow = decode_kv(
        torch.cat([sq, scode], dim=-1),
        torch.cat([sq, scode], dim=-1),
        FMT_M8, D,
    )[0]
    sat_ok = int(scode[0, 0]) == 130 and int(sq[0, 5]) == 126
    sat_val = srow[0, 5].item()
    # tiny row: small amax still lands sane codes (no 0/254 clamp)
    tq, tcode = encode_mxfp8((torch.randn(8, D, device=DEV) * 2**-20).to(torch.bfloat16))
    tmin, tmax = int(tcode.min()), int(tcode.max())
    assert zero_ok and sat_ok, f"zero={zero_ok} sat={sat_ok}"
    assert 0 < tmin <= tmax < 255, f"tiny-row codes clamped: {tmin}..{tmax}"
    cmin, cmax = int(kcode.min()), int(kcode.max())
    print(
        "R374_P2_QUANT_OK max_rel_normal={:.6f} (bound 0.07) "
        "below_floor={:.4f} l2rel={:.6f} zero_row_ok={} sat_code=130 "
        "sat_byte=126 sat_val={} tiny_codes={}..{} code_census={}..{}".format(
            max_rel, below_floor, l2rel, zero_ok, sat_val, tmin, tmax,
            cmin, cmax,
        ),
        flush=True,
    )
    FLAGS["P2_QUANT"] = 1
except Exception:
    traceback.print_exc()
    print("R374_P2_QUANT_FAIL", flush=True)

# ---- the shared probe pool (P3 stores; P4/P8 read) ----
keys = torch.empty(NMAP + 1, HK, D, device=DEV, dtype=torch.bfloat16)
values = torch.empty(NMAP + 1, HK, D, device=DEV, dtype=torch.bfloat16)
keys[:NMAP, 0] = make_rows(NMAP)
values[:NMAP, 0] = make_rows(NMAP)
keys[NMAP, 0] = 7.77   # the guard row's payload -- nonzero on purpose
values[NMAP, 0] = 7.77
tok_block = torch.empty(NMAP + 1, dtype=torch.int32, device=DEV)
tok_pos = torch.empty(NMAP + 1, dtype=torch.int32, device=DEV)
idx = torch.arange(NMAP, device=DEV)
tok_block[:NMAP] = (idx // PAGE).to(torch.int32)
tok_pos[:NMAP] = (idx % PAGE).to(torch.int32)
tok_block[NMAP] = -1          # the negative-slot guard row
tok_pos[NMAP] = PAGE - 1      # lands -528 B before the pool if the guard broke
seq_lens = torch.tensor([2100, 1500, 700, 24], device=DEV, dtype=torch.int32)
bt = torch.tensor(
    [[1, 0, 2, 3], [0, 1, 2, 3], [0, 2, 1, 3], [2, 0, 1, 3]],
    device=DEV, dtype=torch.int32,
)
qprobe = torch.randn(4, HQ, D, device=DEV, dtype=torch.float32) * 0.5


def pack_ref(fmt, rows_k, rows_v):
    """The mx_quant reference slot rows [NMAP, slot_bytes] uint8."""
    if fmt == FMT_M8:
        kq, kc = encode_mxfp8(rows_k)
        vq, vc = encode_mxfp8(rows_v)
        return torch.cat([kq, kc, vq, vc], dim=-1)
    if fmt == FMT_K8V4:
        kq, kc, vq, vc = encode_mxk8v4(rows_k, rows_v)
        return torch.cat([kq, kc, vq, vc], dim=-1)
    kq, kc = encode_mxfp4(rows_k)
    vq, vc = encode_mxfp4(rows_v)
    return torch.cat([kq, kc, vq, vc], dim=-1)


def ref_attention(cache, fmt):
    """decode_kv + exact fp32 softmax attention -- the byte-layout ground
    truth the kernels must reproduce (full attention over [0, seq_len),
    the v1/v2 semantics; the walked rows are all STORED rows)."""
    v_off = (D + NG) if fmt in (FMT_M8, FMT_K8V4) else (D // 2 + NG)
    k_all, v_all = decode_kv(
        cache[:, :, 0, :v_off], cache[:, :, 0, v_off:], fmt, D
    )
    ref = torch.empty(4, HQ, D, device=DEV, dtype=torch.float32)
    for b in range(4):
        sl = int(seq_lens[b])
        j = torch.arange(sl, device=DEV)
        blks = bt[b][(j // PAGE).long()]
        kk = k_all[blks, (j % PAGE).long()]
        vv = v_all[blks, (j % PAGE).long()]
        s = (kk @ qprobe[b].T) * SM
        p = torch.softmax(s, dim=0)
        ref[b] = p.T @ vv
    return ref


# ---- P3 STORE (D2 + the guard law + the stale-buffer canary) ----
try:
    # one full block span BEFORE the pool: the guard row's OOB reach at
    # any pos is [-stride_c_b, -1]; a broken guard corrupts this sentinel
    # (one-way canary -- allocation adjacency observed live by the P6.47
    # root cause, never guaranteed; sentinel changed = definitive FAIL)
    sentinel = torch.full((PAGE * SB[FMT_M8],), 0x5A, dtype=torch.uint8, device=DEV)
    cache = torch.full(
        (NB, PAGE, HK, SB[FMT_M8]), 0xAA, dtype=torch.uint8, device=DEV
    )
    fmt_seen = mx_store(keys, values, cache, tok_block, tok_pos)
    assert fmt_seen == FMT_M8, f"store inferred {fmt_seen}"
    ref_cache = torch.full_like(cache, 0xAA)
    rows = pack_ref(FMT_M8, keys[:NMAP, 0], values[:NMAP, 0])
    ref_cache[idx // PAGE, idx % PAGE, 0, :] = rows
    n_mismatch = int((cache != ref_cache).sum())
    bit_ok = n_mismatch == 0
    canary_ok = bool(cache[3].eq(0xAA).all()) and bool(
        cache[2, NMAP - 2 * PAGE:].eq(0xAA).all()
    )
    guard_ok = bool(sentinel.eq(0x5A).all())
    assert bit_ok, f"{n_mismatch} slot bytes differ from the reference pack"
    assert canary_ok, "store wrote unmapped bytes (canary 0xAA broken)"
    assert guard_ok, "the -1 row corrupted the pre-pool sentinel (guard broke)"
    print(
        "R374_P3_STORE_OK bit_match_vs_mx_quant_ref=True canary_0xAA_intact"
        f"=True sentinel_guard_ok=True mapped_rows={NMAP} "
        f"pool=({NB},{PAGE},{HK},{SB[FMT_M8]})",
        flush=True,
    )
    FLAGS["P3_STORE"] = 1
    FLAGS["P3_CANARY"] = 1
    FLAGS["P3_GUARD"] = 1
except Exception:
    traceback.print_exc()
    print("R374_P3_STORE_FAIL", flush=True)

# ---- P4A DECODE-V1 (D3 math): the bit-frozen kernel at the geometry ----
try:
    out1 = mx_decode(qprobe, cache, bt, seq_lens, SM, decoder="v1")
    ref = ref_attention(cache, FMT_M8)
    d1 = (out1 - ref).abs().max().item()
    assert d1 <= 1e-3, f"v1 decode delta {d1}"
    print(
        "R374_P4A_DECODE_V1_OK maxdelta_vs_ref={:.9f} (bound 1e-3) "
        "BLOCK_N=128 warps=4 page=self({}) gqa={}:{}".format(
            d1, cache.shape[1], HQ, HK
        ),
        flush=True,
    )
    FLAGS["P4A_DECODE_V1"] = 1
except Exception:
    traceback.print_exc()
    print("R374_P4A_DECODE_V1_FAIL", flush=True)

# ---- P4B DECODE-V2 (D3 math): the serve-default split kernel ----
try:
    out2 = mx_decode(qprobe, cache, bt, seq_lens, SM, decoder="v2")
    ref = ref_attention(cache, FMT_M8)
    d2 = (out2 - ref).abs().max().item()
    assert d2 <= 1e-3, f"v2 decode delta {d2}"
    print(
        "R374_P4B_DECODE_V2_OK maxdelta_vs_ref={:.9f} (bound 1e-3) "
        "BLOCK_N=32 warps=4 stages=2 splits<=32 seq_lens={}".format(
            d2, [int(s) for s in seq_lens]
        ),
        flush=True,
    )
    FLAGS["P4B_DECODE_V2"] = 1
except Exception:
    traceback.print_exc()
    print("R374_P4B_DECODE_V2_FAIL", flush=True)

# ---- P5 SPEC (D4): the wheel's own arithmetic on the packed slot ----
try:
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    spec_mx = FullAttentionSpec(
        block_size=PAGE, num_kv_heads=HK, head_size=D, head_size_v=D,
        dtype=torch.uint8, state_content_bytes=528,
    )
    spec_fp8 = FullAttentionSpec(
        block_size=PAGE, num_kv_heads=HK, head_size=D, head_size_v=D,
        dtype=torch.float8_e4m3fn,
    )
    assert spec_mx.state_content_size_bytes == 528, (
        spec_mx.state_content_size_bytes
    )
    assert spec_mx.num_states == PAGE and spec_mx.num_heads == HK
    assert spec_mx.unpadded_page_size_bytes == PAGE * 528, (
        spec_mx.unpadded_page_size_bytes
    )
    assert spec_fp8.state_content_size_bytes == 512, (
        spec_fp8.state_content_size_bytes
    )
    assert spec_fp8.unpadded_page_size_bytes == PAGE * 512
    pages = {f: PAGE * SB[f] for f in (FMT_M8, FMT_K8V4, FMT_F4)}
    print(
        "R374_P5_SPEC_OK state_content_bytes_consumed_verbatim=528 "
        "page_bytes mx={} k8v4={} f4={} vs fp8_champion={} "
        "ratio_vs_fp8={:.5f}".format(
            pages[FMT_M8], pages[FMT_K8V4], pages[FMT_F4], PAGE * 512,
            528 / 512,
        ),
        flush=True,
    )
    FLAGS["P5_SPEC"] = 1
except Exception:
    traceback.print_exc()
    print("R374_P5_SPEC_FAIL", flush=True)

# ---- P6 MENU (D5): the installed gates the rung extends ----
try:
    from vllm_gaudi.xpu.qwen4.qsa import Qwen4ExpQSAFlashAttentionBackend

    menu = list(Qwen4ExpQSAFlashAttentionBackend.supported_kv_cache_dtypes)
    with open(qsa_mod.__file__, encoding="utf-8") as fh:
        src = fh.read()
    n_tuples = src.count('("auto", "bfloat16", "fp8", "fp8_e4m3")')
    i0 = src.index('os.environ.get("IEXP_QSA_DENSE"')
    dense_cond = src[i0 : src.index("):", i0)]
    dense_has_dtype_gate = "kv_cache_dtype" in dense_cond
    n_sparse_scales = src.count("k_scale=layer._k_scale")
    assert menu == ["auto", "bfloat16", "fp8", "fp8_e4m3"], menu
    assert n_tuples == 2, f"impl/owner dtype tuples: {n_tuples}"
    assert not dense_has_dtype_gate, "a cache-dtype gate appeared in the dense path"
    print(
        "R374_P6_MENU_OK supported_kv_cache_dtypes={} (MX absent -- the "
        "gate this rung extends) impl_owner_tuples={} "
        "IEXP_QSA_DENSE_dtype_gate=False (the landmine, installed bytes) "
        "sparse_k_scale_passes={}".format(menu, n_tuples, n_sparse_scales),
        flush=True,
    )
    FLAGS["P6_MENU"] = 1
except Exception:
    traceback.print_exc()
    print("R374_P6_MENU_FAIL", flush=True)

# ---- P7 SCALE-FREE (D6 record): the structural no-scales fact ----
try:
    ps = list(inspect.signature(mx_store).parameters)
    pd = list(inspect.signature(mx_decode).parameters)
    # sm_scale (the softmax multiplier) is lawful; the per-LAYER k_scale/
    # v_scale descale tensors of the fp8 path are the thing MX does not
    # take -- the E8M0 group scales travel inside the slot bytes.
    assert not any("k_scale" in p or "v_scale" in p for p in ps + pd), (ps, pd)
    with open(qsa_mod.__file__, encoding="utf-8") as fh:
        src = fh.read()
    n_descale = src.count("k_scale=layer._k_scale")
    print(
        "R374_P7_SCALEFREE_OK mx_store_params={} mx_decode_params={} "
        "(no scale parameters -- the E8M0 scales travel in-slot, the MX "
        "slot is self-describing) qsa_sparse_call_passes_layer_scales={}".format(
            ps, pd, n_descale
        ),
        flush=True,
    )
    FLAGS["P7_SCALEFREE"] = 1
except Exception:
    traceback.print_exc()
    print("R374_P7_SCALEFREE_FAIL", flush=True)

# ---- P8A / P8B EXT (record, NOT the rung gate): the other two formats ----
for tag, fmt in (("P8A_EXT_MXKV4", FMT_K8V4), ("P8B_EXT_MXFP4", FMT_F4)):
    try:
        c8 = torch.full(
            (NB, PAGE, HK, SB[fmt]), 0xAA, dtype=torch.uint8, device=DEV
        )
        seen = mx_store(keys[:NMAP], values[:NMAP], c8, tok_block[:NMAP], tok_pos[:NMAP])
        assert seen == fmt, seen
        r8 = torch.full_like(c8, 0xAA)
        r8[idx // PAGE, idx % PAGE, 0, :] = pack_ref(
            fmt, keys[:NMAP, 0], values[:NMAP, 0]
        )
        n_mm = int((c8 != r8).sum())
        o1 = mx_decode(qprobe, c8, bt, seq_lens, SM, decoder="v1")
        o2 = mx_decode(qprobe, c8, bt, seq_lens, SM, decoder="v2")
        rr = ref_attention(c8, fmt)
        e1 = (o1 - rr).abs().max().item()
        e2 = (o2 - rr).abs().max().item()
        ok = n_mm == 0 and e1 <= 1e-3 and e2 <= 1e-3
        assert ok, f"ext cell {fmt}: bit_mismatch={n_mm} v1={e1} v2={e2}"
        print(
            "R374_{}_OK bit_match=True v1_delta={:.9f} "
            "v2_delta={:.9f} slot={}".format(tag, e1, e2, SB[fmt]),
            flush=True,
        )
        FLAGS[tag] = 1
    except Exception:
        traceback.print_exc()
        print("R374_{}_FAIL".format(tag), flush=True)

gate_keys = [
    "P1_LAYOUT", "P2_QUANT", "P3_STORE", "P3_CANARY", "P3_GUARD",
    "P4A_DECODE_V1", "P4B_DECODE_V2", "P5_SPEC", "P6_MENU",
]
green = all(FLAGS[k] for k in gate_keys)
print(
    "R374_FORM_VERDICT LAYOUT_OK={} QUANT_OK={} STORE_OK={} CANARY_OK={} "
    "GUARD_OK={} DECODE_V1_OK={} DECODE_V2_OK={} SPEC_OK={} MENU_OK={} "
    "SCALEFREE_RECORDED={} EXT_MXKV4_RECORDED={} EXT_MXFP4_RECORDED={} "
    "MECHANISM=triton-mx-store-decode-spec-at-qsa-geometry "
    "VERDICT={}".format(
        FLAGS["P1_LAYOUT"], FLAGS["P2_QUANT"], FLAGS["P3_STORE"],
        FLAGS["P3_CANARY"], FLAGS["P3_GUARD"], FLAGS["P4A_DECODE_V1"],
        FLAGS["P4B_DECODE_V2"], FLAGS["P5_SPEC"], FLAGS["P6_MENU"],
        FLAGS["P7_SCALEFREE"], FLAGS["P8A_EXT_MXKV4"],
        FLAGS["P8B_EXT_MXFP4"],
        "GREEN" if green else "RED",
    ),
    flush=True,
)
sys.exit(0 if green else 1)
