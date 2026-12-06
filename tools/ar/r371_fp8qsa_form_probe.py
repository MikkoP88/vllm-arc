#!/usr/bin/env python3
# r371_fp8qsa_form_probe.py -- the P7.6(a) fp8-QSA-indexer FORM probe.
#
# THE RUNG (plan line 17082, the P7.6 phase-set item (a)): the recipe's
# model-native `indexer_kv_dtype fp8` applied to the COMPRESSED cache
# only -- upstream: plain E4M3, no scales, RMSNormed pre-quantization;
# the raw key cache stays BF16 always. Xe2 form = store E4M3, widen at
# read (the main-KV fp8 pattern minus scales). NO donor carries the
# fp8 compressed-cache construction (radiance + iexperimental both
# hardcode both side caches BF16); the upstream wheel's QSAStateBackend
# menu already sanctions the class ("fp8 entries allow the optional
# e4m3 compressed indexer cache") -- this probe proves the KERNEL FORM
# on the p74d image's exact installed bytes before the tree edit.
#
# THE CELLS (one capture point per question, verdicts from recorded
# values only -- the end-to-end telemetry law):
#   P0  ENV + provenance: torch/triton/xpu versions, the installed
#       ops/qsa.py + indexer_qsa.py sha256s (the exact bytes probed),
#       the installed indexer's two dtype hardcodes counted.
#   P1  TORCH-CAST (the reference quantizer): bf16 -> e4m3 -> bf16 on
#       XPU -- max relative error vs the E4M3 half-ulp bound 2^-4.
#   P2  STORE-IMPLICIT: the INSTALLED production qsa_store_cache_rows
#       storing bf16 rows into an fp8 cache (Triton implicit conversion
#       on tl.store) -- bit-compare vs the torch reference cast +
#       untouched-lane sentinel proof.
#   P3  STORE-EXPLICIT: the fallback form -- the production kernel
#       shape with ONE dtype-generic added line (values.to of the cache
#       pointer's element type; works for bf16 AND fp8 AND the MX
#       dtypes later) -- bit-compare on fp8 AND on bf16 (the
#       default-path preservation proof).
#   P4  SATURATION (informative, no gate): torch vs implicit vs
#       explicit on an out-of-range value (1000.0) -- the three bytes
#       recorded; a divergence here names a clamp requirement.
#   P5  READ-EXACT: the production qsa_mqa_paged logits over the fp8
#       cache vs a bf16 cache holding the WIDENED fp8 values -- bit-
#       identical expected (every e4m3 value is exact in bf16, and the
#       kernel widens both to f32 before the dots).
#   P6  SELECT: the production qsa_select_paged_tokens over fp8 vs the
#       widened-bf16 reference with IDENTICAL q -- the selected-set
#       agreement + the logits max|delta| recorded.
#   P7  WHEEL-MENU: the pinned wheel's QSAStateBackend.supported_
#       kv_cache_dtypes -- the fp8 entries recorded (the upstream
#       permission for this lane, verified on OUR pin, not a donor's).
#
# VERDICT: rc 0 iff P5 READ_OK and (P2 or P3) and P7 WHEEL_FP8_MENU;
# the FORM_PICK names the tree-edit form (implicit = zero kernel diff;
# explicit = the one dtype-generic line; neither = python-side cast).
import hashlib
import importlib.util
import sys
import traceback

import torch

PAGES, PSIZE, HEAD = 64, 16, 128
CR = 4  # the engine's indexer compress_ratio
OPS_PATH = ("/opt/venv/lib/python3.12/site-packages"
            "/vllm_gaudi/xpu/qwen4/ops/qsa.py")
IDX_PATH = ("/opt/venv/lib/python3.12/site-packages"
            "/vllm_gaudi/xpu/qwen4/indexer_qsa.py")
FP8 = torch.float8_e4m3fn


def sha256_file(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


print("R371_PROBE_BEGIN", flush=True)

# ---- P0 ENV + provenance ----
try:
    import triton
    import triton.language as tl
    dev = "xpu"
    assert torch.xpu.is_available(), "no XPU device in this container"
    ops_sha = sha256_file(OPS_PATH)
    idx_sha = sha256_file(IDX_PATH)
    with open(IDX_PATH, encoding="utf-8") as fh:
        n_hard = fh.read().count("dtype=torch.bfloat16")
    print("R371_P0_ENV_OK torch={} triton={} dev={} ops_sha={} idx_sha={} "
          "idx_dtype_hardcodes={}".format(
              torch.__version__, triton.__version__,
              torch.xpu.get_device_name(0), ops_sha[:16], idx_sha[:16],
              n_hard), flush=True)
    assert n_hard == 2, "the installed indexer must carry exactly the two " \
        "dtype hardcodes (the r372 edit's target sites)"
except Exception:
    traceback.print_exc()
    print("R371_P0_ENV_FAIL", flush=True)
    sys.exit(1)

spec = importlib.util.spec_from_file_location("qsa_ops_installed", OPS_PATH)
qsa = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(qsa)
    print("R371_P0_LOAD_OK (the installed production ops module)", flush=True)
except Exception:
    traceback.print_exc()
    print("R371_P0_LOAD_FAIL", flush=True)
    sys.exit(1)

# ---- P1 TORCH-CAST (the reference quantizer, on XPU) ----
try:
    x = torch.randn(4096, HEAD, device=dev, dtype=torch.bfloat16)
    x8 = x.to(FP8)
    xb = x8.to(torch.bfloat16)
    d = (xb.float() - x.float()).abs()
    # e4m3's normal floor is 2^-6; below the SUBNORMAL floor (2^-9)
    # values round to 0 and relative error is 1.0 BY DESIGN -- bound the
    # relative error over the normal range only, and record the
    # below-floor fraction separately (first-leg lesson: an unclamped
    # rel bound fails on correct quantization).
    normal = x.float().abs() >= 2 ** -6
    rel = (d[normal] / x.float()[normal].abs()).max().item()
    below_floor = (~normal).float().mean().item()
    exact = (xb == x).float().mean().item()
    ok = rel < 0.0700  # E4M3 half-ulp 2^-4 plus bf16 noise
    print("R371_P1_TORCHCAST_{} max_rel_normal={:.6f} below_floor={:.4f} "
          "exact_frac={:.4f} (bound 0.07)".format(
              "OK" if ok else "FAIL", rel, below_floor, exact),
          flush=True)
    p1 = 1 if ok else 0
except Exception:
    traceback.print_exc()
    print("R371_P1_TORCHCAST_FAIL", flush=True)
    p1 = 0

# ---- P2 STORE-IMPLICIT (the installed production kernel) ----
implicit_ok = 0
sat_implicit = None
try:
    cache8 = torch.empty((PAGES, PSIZE, 1, HEAD), dtype=FP8, device=dev)
    cache8.view(torch.uint8).fill_(0xEE)
    rows_bf = torch.randn(PAGES * PSIZE, 1, HEAD, device=dev,
                          dtype=torch.bfloat16)
    slots = torch.arange(PAGES * PSIZE, device=dev, dtype=torch.int64)
    qsa.qsa_store_cache_rows(cache8, slots, rows_bf)
    torch.xpu.synchronize()
    ref8 = rows_bf.to(FP8)[:, 0, :].contiguous()
    got8 = cache8.view(torch.uint8).reshape(-1, HEAD)
    bit_match = bool(torch.equal(got8, ref8.view(torch.uint8)))
    # untouched-lane sentinel: every stored lane is in the first
    # PAGES*PSIZE*HEAD bytes (slot i -> flat i*HEAD); there are none
    # beyond, so instead prove no lane outside the slot map was touched
    # by construction: slots cover every lane -- sentinel check is the
    # P3 bf16 cell's job (a partial-slot map there).
    print("R371_P2_IMPLICIT_{} bit_match_vs_torch_ref={}".format(
        "OK" if bit_match else "FAIL", bit_match), flush=True)
    implicit_ok = 1 if bit_match else 0
except Exception:
    traceback.print_exc()
    print("R371_P2_IMPLICIT_FAIL (exception -- the implicit form does "
          "not compile/run on this Triton build)", flush=True)
    implicit_ok = 0

# ---- P3 STORE-EXPLICIT (the one dtype-generic line) ----
explicit_ok = 0
try:
    @triton.jit
    def _store_rows_dtype_generic(
        cache_ptr, slots_ptr, rows_ptr,
        stride_cache_block, stride_cache_token, stride_cache_dim,
        stride_rows_row, stride_rows_dim,
        num_rows, num_blocks,
        PAGE_SIZE: tl.constexpr, WIDTH: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        dims = tl.arange(0, BLOCK_D)
        slot = tl.load(slots_ptr + row)
        valid = (row < num_rows) & (slot >= 0) & (
            slot < num_blocks * PAGE_SIZE)
        block = tl.maximum(slot, 0) // PAGE_SIZE
        token = tl.maximum(slot, 0) % PAGE_SIZE
        values = tl.load(
            rows_ptr + row * stride_rows_row + dims * stride_rows_dim,
            mask=valid & (dims < WIDTH), other=0,
        )
        values = values.to(cache_ptr.dtype.element_ty)
        tl.store(
            cache_ptr + block * stride_cache_block
            + token * stride_cache_token + dims * stride_cache_dim,
            values, mask=valid & (dims < WIDTH),
        )

    def store_dtype_generic(cache, slot_mapping, rows):
        _store_rows_dtype_generic[(rows.shape[0],)](
            cache, slot_mapping, rows,
            cache.stride(0), cache.stride(1), cache.stride(3),
            rows.stride(0), rows.stride(1),
            rows.shape[0], cache.shape[0],
            PAGE_SIZE=cache.shape[1], WIDTH=cache.shape[3],
            BLOCK_D=triton.next_power_of_2(cache.shape[3]),
            num_warps=4,
        )

    # fp8 cell: bit-match vs the torch reference (1 byte/elem -- the
    # flat element view IS the byte view)
    cache8b = torch.empty((PAGES, PSIZE, 1, HEAD), dtype=FP8, device=dev)
    cache8b.view(torch.uint8).fill_(0xEE)
    n_partial = 377  # a partial-slot map exercises the mask + sentinel
    slots_p = torch.arange(n_partial, device=dev, dtype=torch.int64)
    store_dtype_generic(cache8b, slots_p, rows_bf[:n_partial])
    torch.xpu.synchronize()
    ref_p = rows_bf[:n_partial].to(FP8)[:, 0, :].contiguous()
    flat8 = cache8b.view(torch.uint8).reshape(-1, HEAD)
    bit8 = bool(torch.equal(flat8[:n_partial], ref_p.view(torch.uint8)))
    sent8 = bool((flat8[n_partial:] == 0xEE).all().item())
    # bf16 cell: the default-path preservation -- compare at ELEMENT
    # granularity (2 bytes/elem; a byte-flattened compare mismatches
    # the fp8-shaped rows -- the first-leg lesson)
    cache_bf = torch.empty((PAGES, PSIZE, 1, HEAD), dtype=torch.bfloat16,
                           device=dev)
    cache_bf.view(torch.uint8).fill_(0xEE)
    store_dtype_generic(cache_bf, slots_p, rows_bf[:n_partial])
    torch.xpu.synchronize()
    got_bf = cache_bf.reshape(PAGES * PSIZE, HEAD)
    bit_bf = bool(torch.equal(got_bf[:n_partial], rows_bf[:n_partial, 0]))
    sent_bf = bool(
        (cache_bf.view(torch.uint8).reshape(-1)[n_partial * 2 * HEAD:] ==
         0xEE).all().item())
    ok = bit8 and sent8 and bit_bf and sent_bf
    print("R371_P3_EXPLICIT_{} fp8_bit={} fp8_sentinel={} bf16_bit={} "
          "bf16_sentinel={}".format(
              "OK" if ok else "FAIL", bit8, sent8, bit_bf, sent_bf),
          flush=True)
    explicit_ok = 1 if ok else 0
except Exception:
    traceback.print_exc()
    print("R371_P3_EXPLICIT_FAIL (exception)", flush=True)
    explicit_ok = 0

# ---- P4 SATURATION (informative: the three bytes at 1000.0) ----
try:
    big = torch.full((1, 1, HEAD), 1000.0, dtype=torch.bfloat16, device=dev)
    t_bytes = big.to(FP8).view(torch.uint8)[0, 0, :4].tolist()
    one_slot = torch.zeros(1, dtype=torch.int64, device=dev)
    sat_implicit = "skipped"
    if implicit_ok:
        c_i = torch.empty((1, 1, 1, HEAD), dtype=FP8, device=dev)
        qsa.qsa_store_cache_rows(c_i, one_slot, big)
        torch.xpu.synchronize()
        sat_implicit = c_i.view(torch.uint8)[0, 0, 0, :4].tolist()
    sat_explicit = "skipped"
    if explicit_ok:
        c_e = torch.empty((1, 1, 1, HEAD), dtype=FP8, device=dev)
        store_dtype_generic(c_e, one_slot, big)
        torch.xpu.synchronize()
        sat_explicit = c_e.view(torch.uint8)[0, 0, 0, :4].tolist()
    print("R371_P4_SATURATION_RECORDED torch={} implicit={} explicit={}"
          .format(t_bytes, sat_implicit, sat_explicit), flush=True)
except Exception:
    traceback.print_exc()
    print("R371_P4_SATURATION_FAIL (informative)", flush=True)

# ---- P5 READ-EXACT + P6 SELECT (the production read path) ----
read_ok = 0
select_agree = -1.0
logits_maxdelta = -1.0
try:
    if not (implicit_ok or explicit_ok):
        raise RuntimeError("no store form proven -- cannot fill the "
                           "fp8 read cell")
    # fill a full 1024-slot fp8 cache through the winning form
    cache8 = torch.empty((PAGES, PSIZE, 1, HEAD), dtype=FP8, device=dev)
    if implicit_ok:
        qsa.qsa_store_cache_rows(cache8, slots, rows_bf)
    else:
        store_dtype_generic(cache8, slots, rows_bf)
    torch.xpu.synchronize()
    # the widened reference: every e4m3 value is exact in bf16
    cache_ref = cache8.to(torch.bfloat16)
    # 4 requests, 16 pages each, decode-like tails
    page_table = torch.arange(PAGES, dtype=torch.int32, device=dev)
    page_table = page_table.reshape(4, PAGES // 4)
    seq_lens = torch.tensor([1024, 900, 700, 512], dtype=torch.int32,
                            device=dev)
    nrows = 64
    req = torch.arange(nrows, device=dev, dtype=torch.int32) % 4
    pos = (seq_lens.index_select(0, req).to(torch.int64) - 1
           - torch.arange(nrows, device=dev, dtype=torch.int64) % 8)
    q = torch.randn(nrows, 4, HEAD, device=dev, dtype=torch.bfloat16)
    lg8, vis8 = qsa.qsa_mqa_paged(
        q, cache8, page_table, req, pos, seq_lens, CR)
    lgb, visb = qsa.qsa_mqa_paged(
        q, cache_ref, page_table, req, pos, seq_lens, CR)
    torch.xpu.synchronize()
    bit_logits = bool(torch.equal(lg8, lgb))
    bit_vis = bool(torch.equal(vis8, visb))
    # nan-guarded: masked columns are -inf in both, -inf - -inf = nan --
    # the bit-identity is the real gate; the delta record is the finite
    # evidence (first-leg lesson)
    logits_maxdelta = torch.nan_to_num(
        (lg8 - lgb).abs(), nan=0.0, posinf=0.0).max().item()
    read_ok = 1 if (bit_logits and bit_vis) else 0
    print("R371_P5_READ_{} logits_bit_identical={} visible_bit_identical={} "
          "maxdelta_recorded={:.8f}".format(
              "OK" if read_ok else "FAIL", bit_logits, bit_vis,
              logits_maxdelta), flush=True)

    # P6: the full select chain (the fused-topk production posture)
    out8 = torch.empty((nrows, 64 + CR - 1), dtype=torch.int32, device=dev)
    outb = torch.empty_like(out8)
    qsa.qsa_select_paged_tokens(
        q, cache8, page_table, req, pos, seq_lens, 64, CR, out8)
    qsa.qsa_select_paged_tokens(
        q, cache_ref, page_table, req, pos, seq_lens, 64, CR, outb)
    torch.xpu.synchronize()
    agree_rows = 0
    for r in range(nrows):
        a = out8[r][out8[r] >= 0]
        b = outb[r][outb[r] >= 0]
        if torch.equal(a, b):
            agree_rows += 1
    select_agree = agree_rows / nrows
    print("R371_P6_SELECT_{} agree_rows={}/{} set_agreement={:.4f} "
          "(the fp8-vs-widened-bf16 selected sets; identical q)".format(
              "OK" if select_agree == 1.0 else "RECORD", agree_rows, nrows,
              select_agree), flush=True)
except Exception:
    traceback.print_exc()
    print("R371_P5_READ_FAIL (exception)", flush=True)
    read_ok = 0

# ---- P7 WHEEL-MENU (OUR pin, not a donor's) ----
wheel_fp8 = 0
try:
    from vllm.models.qwen4_exp.common.qsa_cache import QSAStateBackend
    menu = list(QSAStateBackend.supported_kv_cache_dtypes)
    wheel_fp8 = 1 if ("fp8_e4m3" in menu or "fp8" in menu) else 0
    print("R371_P7_WHEELMENU_{} supported_kv_cache_dtypes={} "
          "fp8_e4m3_present={}".format(
              "OK" if wheel_fp8 else "FAIL", menu, wheel_fp8), flush=True)
except Exception:
    traceback.print_exc()
    print("R371_P7_WHEELMENU_FAIL (exception)", flush=True)
    wheel_fp8 = 0

if implicit_ok:
    form_pick = "implicit"
elif explicit_ok:
    form_pick = "explicit"
else:
    form_pick = "python-cast"
verdict_ok = 1 if (read_ok and (implicit_ok or explicit_ok)
                   and wheel_fp8 and p1) else 0
print("R371_FORM_VERDICT IMPLICIT_OK={} EXPLICIT_OK={} READ_OK={} "
      "TORCHCAST_OK={} SELECT_AGREE={:.4f} LOGITS_MAXDELTA={:.8f} "
      "WHEEL_FP8_MENU={} FORM_PICK={} VERDICT={}".format(
          implicit_ok, explicit_ok, read_ok, p1, select_agree,
          logits_maxdelta, wheel_fp8, form_pick,
          "GREEN" if verdict_ok else "RED"), flush=True)
sys.exit(0 if verdict_ok else 1)
