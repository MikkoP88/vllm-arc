# PORT r355 (P7.2, 2026-12-05): verbatim from the radiance donor
# vllm_gaudi/models/qwen4_exp/xpu/ops/qsa.py (CRLF->LF normalized; donor read-only
# per the fork-model law; source sha256 in results/2026-12-05-p72-r355-qwen4-radiance-port/port_manifest.txt).
# Rewrites (fork additions, everything else donor-verbatim):
#   r366 (P7.3) the fused-topk three-region out store + the knockout
#     barrier (the r365 differential fix, proven by the r366 oracle).
#   r375 (P7.6(e)) the packed-mxfp8 main-KV mode: the MX_M8 constexpr
#     decode branch in the split-K kernel + the dispatcher/launcher
#     MX plumbing (the "Rewrites: none" line r375 left here was stale
#     from its own edit — repaired at r376, never recorded a lie twice).
#   r376 (P7.6(f)) the mxk8v4 V-side 4-bit decode leg: the MX_V4
#     constexpr branch (the dense lane's certified e2m1 unpack idiom,
#     the r374 P8A mechanism proof) + the mx_v4 dispatcher param.
#     (The (d)/(e) letters this header and the impl's comments carried
#     for these two rungs were written before r374's mechanism-proof
#     close-out claimed (d) — off-by-one vs the settled CHANGELOG/bank
#     record; normalized at the r377 landing, prose only.)
#   r377 (P7.6(g)) the mxfp4 K-side 4-bit decode leg: the MX_K4
#     constexpr branch (the dense kernel's certified K4 form — the
#     nibble load + lo/hi join + reshape in the (BLOCK_N, HEAD_DIM)
#     orientation, then tl.trans for the scores dot, the dense
#     kernel's own trans idiom; a join on this kernel's transposed
#     (HEAD_DIM, BLOCK_N) K tile would SCRAMBLE — tl.join's new axis
#     is LAST and only reshapes element-exact against the ADJACENT
#     axis, the r376a element-exactness law in a subtler form,
#     caught at the r377 FORM-derivation pass before any GPU spend)
#     + the V-region offset parametrization v_off = (D//2 if K4
#     else D) + D/32 (the dense kernel's own v_off line,
#     behavior-identical for every landed format) + the mx_k4
#     dispatcher param.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels for the Qwen4Exp weight-free QSA path."""

from __future__ import annotations

import math
import os

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton

# r376 (P7.6(f)): the dense lane's certified e2m1 unpack helper,
# reused verbatim (the never-restyle law — the bit-law decode is
# mx_quant._decode_e2m1's mirror, proven in the certified MX lanes and
# in the r374 P8A mxk8v4/mxfp4 cycles at this exact geometry).  Module
# level so the JIT resolves it from this kernel's globals at compile
# time; r377's MX_K4 K branch rides the same helper.
from vllm_gaudi.xpu.patches.mx_kv.triton_mx_decode import _mx_dequant_e2m1

_LOGITS_WORKSPACE_BYTES = 128 * 1024 * 1024
_TOPK_WORKSPACE_BYTES = 1024 * 1024

# W14: lazy handle to the native ESIMD QSA sparse-attention extension
# (qsa_ops.so built by /src/esimd on the rig; DPC++ 2026.2 recipe).  Loaded
# on first gated call so ungated boots never touch the file.
_ESIMD_QSA_OPS = None
_ESIMD_PROBED = False


def _qsa_esimd_sparse_attn(
    q, k_cache, v_cache, logical_indices, block_table, token_to_req,
    out, k_scale, v_scale,
):
    global _ESIMD_QSA_OPS
    if _ESIMD_QSA_OPS is None:
        import importlib.util
        _path = os.environ.get("IEXP_QSA_ESIMD_SO", "/root/qsa_ops.so")
        # the extension's pybind init is PyInit_qsa_ops; the module name
        # must match the file's own, not an alias.
        _name = os.path.splitext(os.path.basename(_path))[0]
        _spec = importlib.util.spec_from_file_location(_name, _path)
        _mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        _ESIMD_QSA_OPS = _mod
    _ESIMD_QSA_OPS.qsa_sparse_attn(
        q, k_cache, v_cache, logical_indices, block_table, token_to_req,
        out, k_scale, v_scale)


@triton.jit
def _qsa_topk_expand_kernel(
    logits_ptr,
    visible_blocks_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    token_to_req_ptr,
    out_ptr,
    stride_logits_row,
    stride_out_row,
    num_requests,
    num_tiles,
    block_topk,
    TILE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    CR_PAD: tl.constexpr,
    WIDTH_PAD: tl.constexpr,
) -> None:
    """Per-row top-K block select + token expansion in ONE launch.

    Replaces the ``torch.topk`` chain (masked_fill + topk + copy_ + a
    separate expand kernel -- 5-8 launches whose fixed latency dominated the
    c1 select pipeline at ~0.36 ms/layer; W13I probe law).  Selection order
    is score-descending with lowest-index tie-break, matching torch.topk,
    so outputs are drop-in.

    The candidate row is scanned in TILE-wide strips with scalar
    best-tracking instead of one COLUMNS-wide reduction: the serve-side
    first call materializes COLUMNS=8192 (capacity-sized logits during
    capture), and 16 unrolled argmax trees over 8192 lanes livelock the
    Triton compiler (w13j boot1/boot3: 285% CPU spin, cache frozen at
    .ttir -- 2.7 MB source; W13K law).  Strip scanning compiles in seconds
    and skips tiles beyond ``visible`` at runtime (decode visible ~19 =
    one live strip).

    The strip count is a RUNTIME arg (``num_tiles``), not a constexpr:
    serve hits this kernel with several logits widths (8192 c1, 8320
    c8/c16 -- each pow2-padded to a distinct COLUMNS specialization).
    Loading a fresh cubin specialization inside an active XPU-graph
    capture region deadlocks the driver (w13j boot4/6/7: both TP ranks
    block at ~idle CPU right after launch, layers 0-2 armed fine because
    prewarm had loaded their 8192 module; W13L law).  One runtime-width
    kernel is loaded once at prewarm and capture only ever records
    launches.  NOTE: do NOT add do_not_specialize for num_tiles/strides --
    this Triton build then miscompiles the dynamic strip loop (knockout
    stores unobserved, run-to-run nondeterministic selections; probe17)
    -- and the default specialization keeps 16/32 tiles (8192/8320
    columns, both %16) in ONE specialization class anyway.

    The rank loop is RUNTIME-bounded (``block_topk`` arg, r363) for the
    same reason as ``num_tiles``: a ``tl.static_range`` unroll pays one
    argmax tree PER RANK at compile time.  The qwen38 lane's 16-rank
    unroll was fine, but the qwen4 lane's indexer (budget 2048 /
    compress 4 -> block_topk 512) made make_ttgir a MULTI-MINUTE
    compile (the r362 first-serve leg, 2026-12-05: the boot absorbed
    the first specialization, then the FIRST REAL REQUEST lazily
    compiled a second one and the minutes-long compile blew the 60s
    sample_tokens RPC timeout -> EngineDeadError -> HTTP 500 at the
    first /v1/completions; the jit_monitor flagged only this kernel --
    the three sibling QSA kernels compile in 1-2 s and merely spiked).
    A runtime bound compiles ONE argmax body in seconds (the num_tiles
    strip precedent, the W13K law applied at the rank dimension; the
    probe17 do_not_specialize hazard is NOT taken -- default int
    specialization retained, so block_topk 512 stays one %16 class and
    1/16 buckets only split as serve itself varies num_requests).

    DEFECT 6 (r365/r366, 2026-12-05): the r363 oracle proved bit-exact
    only at the rows<=9-class cells; the r365 differential probe
    (/root/build/logs/r365_probe_20261205_220416) found TWO scale
    defects, both OLDER than the dynamic-rank conversion (the pre-r363
    static-512 baseline failed the same cells -- 540 bad rows at
    prefill1088 and a census 2410 short, plus its 251 s first compile
    re-proving the r362 class): (a) the knockout store was NOT
    reliably observed by the next rank's strip load -- the compiler
    pipelines the store against the next iteration's load and the -inf
    census ran short at every rows>=64-class cell (rows64 1 short,
    rows512 15, rows1088 150, bt512/bt128/bt32 at rows1088 138/52/29;
    rows256 passed -- probabilistic, grid-pressure-scaled) -> double
    selections and wrong out indices at real rows; (b) the invalid-
    rank "-1 block marker" stores (block*CR + off = -4/-3/-2/-1)
    relied on the -1 fill overwriting them, and at scale the fill lost
    the store-order race -> -4/-3/-2 junk survived in the fill region
    (the 3-of-4 lane pattern, the r363 run-3 junk signature).  THE
    FIX (r366, disjoint out regions + the E-variant barrier): the rank
    axis splits into three DISJOINT out regions so no out-store
    ordering remains at all -- selected ranks [0, min(vis, cb)) write
    real block values; EXHAUSTED ranks (best == -inf while k < cb --
    the reference's own ``ranks < cb AND ranks < vis`` invalid class,
    final chain bytes at lanes strictly below ec, never touched by
    tail or fill) keep the marker store, so skipping is safe only for
    the k >= complete_blocks lanes (skipping the exhausted ones would
    leave unwritten out lanes -- the D-variant sentinel defect); and
    the tail overlay [ec, ec+tc) plus the -1 fill [fill_after, WIDTH)
    cover exactly those skipped lanes, so every out lane is written
    exactly once; and tl.debug_barrier() after the
    knockout store makes the -inf observable to the next rank's load
    (r365 variant E: the barrier turned the census EXACT at every
    cell and scale -- 443612/443612, 423965/423965, 242937/242937,
    437630/437630 -- while the barrierless shipped kernel ran census-
    short; the block guard is a scalar branch, uniform per program,
    so the barrier placement is legal and E proved it live).  The r365
    "DETERMINISM" failures were a PROBE artifact (its det leg compared
    two DIFFERENT seeds' outputs -- three different kernel binaries
    printed byte-identical diff tuples at cells whose individual runs
    were bit-exact), not kernel behavior; the r366 oracle re-proves
    real same-input determinism.  Re-proven bit-exact vs the
    torch.topk reference by tools/ar/r366 (the W13I drop-in law, now
    at prefill grid scale: rows 64/256/512/1088, bt 512/128/32/16,
    edge cells, same-input re-runs).

    TIE ORDER (r366b finding, 2026-12-06): the oracle's residual
    divergence class is BIT-EQUAL scores.  torch.rand draws ~2
    collision pairs per 8192-column row (24-bit mantissa), and when a
    tied pair lands inside the top-K window the device torch.topk's
    small-k sort network can order it HIGHER-index-first (measured:
    bt128 row 172 cols 3645/6466 both 3.940089225769043, bt16 row 1002
    cols 1535/4389 both 3.999725818634033) while this kernel's scan is
    always lowest-index-first (the strict '>' law).  The selection is
    set-equal either way and the value sequence element-wise
    bit-equal -- only the tied pair's order differs, unobservable
    downstream (the consumer gathers the selected block set; the
    chain's own tie order is implementation-defined and moves with
    torch builds).  At the qwen4 indexer geometry (block_topk 512) the
    device topk orders every tie lowest-index-first too -- 64+83
    in-window tie pairs at bt512/prefill1088 with ZERO divergences --
    so the production drop-in is fully bit-exact there; the r366b
    oracle re-proves the small-k cells under the tie triage (every
    differing lane's kernel/ref blocks must carry bit-equal pristine
    scores, else a hard failure).
    """
    row = tl.program_id(0)
    visible = tl.load(visible_blocks_ptr + row)
    query_position = tl.load(query_positions_ptr + row)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=(request >= 0) & (request < num_requests),
        other=0,
    )
    complete_blocks = tl.minimum(
        tl.minimum(
            (query_position + 1) // COMPRESS_RATIO,
            sequence_length // COMPRESS_RATIO,
        ),
        block_topk,
    )
    expanded_count = complete_blocks * COMPRESS_RATIO
    tail_start = ((query_position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_count = (query_position + 1) - tail_start

    off = tl.arange(0, CR_PAD)
    tcols = tl.arange(0, TILE)
    # r363: RUNTIME rank bound (the num_tiles strip precedent at the
    # rank dimension) -- see the docstring above (defect 6: the
    # knockout needs the debug_barrier below to be observed by the
    # next pass's load -- the r365 differential proved the barrierless
    # form census-short at prefill grid scale in BOTH the dynamic form
    # and the pre-r363 static-512 baseline).
    for k in range(0, block_topk):
        best = float("-inf")
        idx = -1
        for t in range(0, num_tiles):
            base = t * TILE
            if base < visible:
                strip = tl.load(
                    logits_ptr + row * stride_logits_row + base + tcols,
                    mask=base + tcols < visible,
                    other=float("-inf"),
                )
                tm = tl.max(strip, axis=0)
                ti = tl.argmax(strip, axis=0) + base
                # strict '>' keeps the lowest-index tie-break of the
                # left-to-right strip scan
                take = tm > best
                idx = tl.where(take, ti, idx)
                best = tl.where(take, tm, best)
        # r366 defect 6b: the old form wrote the "-1 block marker"
        # (block*CR+off = -4/-3/-2/-1) at EVERY rank and relied on the
        # -1 fill to overwrite the k >= complete_blocks lanes -- at
        # prefill grid scale the fill lost the store-order race and the
        # -4/-3/-2 junk survived in the fill region.  The fix keeps the
        # out store for every rank below complete_blocks (selected
        # blocks AND exhausted candidates -- the reference's own
        # `ranks < cb AND ranks < vis` invalid class, whose marker
        # lanes sit strictly below ec and are FINAL, never touched by
        # tail or fill) and skips only the k >= complete_blocks lanes,
        # which the tail [ec, ec+tc) + fill [fill_after, WIDTH) then
        # cover exactly -- every out lane written exactly once, no
        # overlapping out stores, no ordering left to lose.
        block = idx
        if (best == float("-inf")) | (k >= complete_blocks):
            block = -1
        if (block >= 0) | (k < complete_blocks):
            out_cols = k * COMPRESS_RATIO + off
            val = block * COMPRESS_RATIO + off
            tl.store(
                out_ptr + row * stride_out_row + out_cols,
                val,
                mask=out_cols < OUTPUT_WIDTH,
            )
        if block >= 0:
            # knock the selected column out for the next rank; logits is
            # the per-layer select scratch and is fully rewritten by
            # the scorer before every call, so the store is safe
            tl.store(logits_ptr + row * stride_logits_row + idx,
                     float("-inf"))
            # r366 defect 6a: the knockout must be VISIBLE to the next
            # rank's strip load -- without the barrier the compiler
            # pipelines the store against the next iteration's load and
            # the knockout is lost (r365 variant E vs A: the barrier made
            # the -inf census EXACT at every cell and scale while the
            # barrierless form ran short at every rows>=64-class cell).
            # The block guard is a scalar branch, uniform per program,
            # so this barrier placement is legal (E proved it live).
            tl.debug_barrier()

    # tail: the final partial compression group after the expanded blocks
    tail_cols = expanded_count + off
    tl.store(
        out_ptr + row * stride_out_row + tail_cols,
        tail_start + off,
        mask=(tail_cols >= expanded_count)
        & (tail_cols < expanded_count + tail_count)
        & (tail_cols < OUTPUT_WIDTH),
    )
    # every remaining column gets the original's -1 fill (the consumer
    # treats negative logical tokens as invalid)
    out_all = tl.arange(0, WIDTH_PAD)
    fill_after = expanded_count + tail_count
    tl.store(
        out_ptr + row * stride_out_row + out_all,
        tl.full((WIDTH_PAD,), -1, dtype=tl.int32),
        mask=(out_all >= fill_after) & (out_all < OUTPUT_WIDTH),
    )


def _qsa_topk_expand_xpu(
    logits: torch.Tensor,
    visible_blocks: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_to_req: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor,
) -> None:
    """Fused top-K + expand for XPU (IEXP_QSA_FUSED_TOPK=1)."""
    block_topk = token_topk // compress_ratio
    output_width = token_topk + compress_ratio - 1
    columns = logits.shape[1]
    if os.environ.get("IEXP_QSA_FUSED_DEBUG"):  # W13K hang localization
        import sys as _sys
        print(f"TOPKDBG pre rows={logits.shape[0]} cols={columns} "
              f"vis={int(visible_blocks.min())}..{int(visible_blocks.max())} "
              f"stride={logits.stride(0)} contig={logits.is_contiguous()}",
              file=_sys.stderr, flush=True)
    padded_columns = triton.next_power_of_2(max(columns, 1))
    tile = min(512, padded_columns)
    _qsa_topk_expand_kernel[(logits.shape[0],)](
        logits,
        visible_blocks,
        query_positions,
        sequence_lengths,
        token_to_req,
        out,
        logits.stride(0),
        out.stride(0),
        sequence_lengths.shape[0],
        padded_columns // tile,
        block_topk,
        TILE=tile,
        COMPRESS_RATIO=compress_ratio,
        OUTPUT_WIDTH=output_width,
        CR_PAD=triton.next_power_of_2(compress_ratio),
        WIDTH_PAD=triton.next_power_of_2(max(output_width, 1)),
        num_warps=4,
    )
    if os.environ.get("IEXP_QSA_FUSED_DEBUG"):
        import sys as _sys
        torch.xpu.synchronize()
        print("TOPKDBG post", file=_sys.stderr, flush=True)


@triton.jit
def _qsa_mqa_paged_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    token_to_req_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_table_req,
    stride_table_page,
    stride_logits_row,
    num_rows,
    num_columns,
    num_pages,
    num_requests,
    score_divisor,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    dims = tl.arange(0, BLOCK_D)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_position = tl.load(query_positions_ptr + row)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=(request >= 0) & (request < num_requests),
        other=0,
    )
    visible = tl.minimum(
        (query_position + 1) // COMPRESS_RATIO,
        sequence_length // COMPRESS_RATIO,
    )
    if tl.program_id(1) == 0:
        tl.store(visible_blocks_ptr + row, visible)
    logical_page = columns // PAGE_SIZE
    page_offset = columns % PAGE_SIZE
    valid = (
        (row < num_rows)
        & (columns < num_columns)
        & (columns < visible)
        & (request >= 0)
        & (request < num_requests)
        & (logical_page < PAGE_TABLE_WIDTH)
    )
    safe_logical_page = tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1)
    physical_page = tl.load(
        page_table_ptr
        + safe_request * stride_table_req
        + safe_logical_page * stride_table_page,
        mask=valid,
        other=-1,
    )
    valid &= (physical_page >= 0) & (physical_page < num_pages)
    # physical_page * block stride can overflow int32 for large caches.
    safe_physical_page = tl.maximum(physical_page, 0).to(tl.int64)
    score = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for head in tl.static_range(0, NUM_HEADS):
        query = tl.load(
            q_ptr + row * stride_q_row + head * stride_q_head + dims * stride_q_dim,
            mask=dims < HEAD_DIM,
            other=0.0,
        ).to(tl.float32)
        keys = tl.load(
            k_cache_ptr
            + safe_physical_page[:, None] * stride_cache_block
            + page_offset[:, None] * stride_cache_token
            + dims[None, :] * stride_cache_dim,
            mask=valid[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        dot = tl.sum(keys * query[None, :], axis=1)
        score += tl.maximum(dot, 0.0)

    score /= score_divisor
    tl.store(
        logits_ptr + row * stride_logits_row + columns,
        tl.where(valid, score, -float("inf")),
        mask=(row < num_rows) & (columns < num_columns),
    )


@triton.jit
def _expand_qsa_indices_kernel(
    block_indices_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    token_to_req_ptr,
    output_ptr,
    stride_blocks_row,
    stride_blocks_column,
    stride_output_row,
    stride_output_column,
    rows,
    num_requests,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    TOKEN_TOPK: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    columns = tl.program_id(1) * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)
    query_position = tl.load(query_positions_ptr + row)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=(request >= 0) & (request < num_requests),
        other=0,
    )
    complete_blocks = tl.minimum(
        tl.minimum(
            (query_position + 1) // COMPRESS_RATIO,
            sequence_length // COMPRESS_RATIO,
        ),
        BLOCK_TOPK,
    )
    expanded_count = complete_blocks * COMPRESS_RATIO
    tail_start = ((query_position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_count = (query_position + 1) - tail_start

    is_expanded = columns < expanded_count
    block_rank = columns // COMPRESS_RATIO
    offset = columns % COMPRESS_RATIO
    safe_rank = tl.minimum(block_rank, BLOCK_TOPK - 1)
    block = tl.load(
        block_indices_ptr + row * stride_blocks_row + safe_rank * stride_blocks_column,
        mask=(row < rows) & is_expanded,
        other=-1,
    )
    expanded = block * COMPRESS_RATIO + offset
    tail_offset = columns - expanded_count
    is_tail = (
        (columns >= expanded_count)
        & (tail_offset < tail_count)
        & (tail_offset < COMPRESS_RATIO - 1)
    )
    token = tl.where(is_expanded, expanded, tail_start + tail_offset)
    valid = (
        (row < rows)
        & (columns < OUTPUT_WIDTH)
        & (is_expanded | is_tail)
        & (token >= 0)
        & (token < sequence_length)
    )
    tl.store(
        output_ptr + row * stride_output_row + columns * stride_output_column,
        tl.where(valid, token, -1),
        mask=(row < rows) & (columns < OUTPUT_WIDTH),
    )


@triton.jit
def _qsa_sparse_paged_gqa_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    k_scale_ptr,
    v_scale_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    SLICE_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    FP8_CACHE: tl.constexpr,
    MX_M8: tl.constexpr,
    MX_V4: tl.constexpr,
    MX_K4: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1) % NUM_KV_HEADS
    slice_id = tl.program_id(1) // NUM_KV_HEADS
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    # FP8 main-KV cache (E4M3 codes, one descale per layer): widen each tile
    # to bf16 with the layer's calibrated scale so every dot below stays bf16,
    # mirroring the write-side quantize of reshape_and_cache_flash.
    if FP8_CACHE:
        k_descale = tl.load(k_scale_ptr)
        v_descale = tl.load(v_scale_ptr)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE + slice_id * SLICE_HEADS
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < SLICE_HEADS,
        other=0.0,
    )

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) * 1.4426950408889634

    # Dynamic bounds avoid padded main-loop iterations for uneven splits.
    split_tile_start = split_id * NUM_TILES // NUM_SPLITS
    split_tile_end = (split_id + 1) * NUM_TILES // NUM_SPLITS
    for tile in range(split_tile_start, split_tile_end):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=columns < TOPK,
            other=-1,
        )
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (
            (request >= 0)
            & (request < num_requests)
            & (logical_token >= 0)
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        physical_page = tl.load(
            block_table_ptr
            + safe_request * stride_table_req
            + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        # physical_page * block stride can overflow int32 for large caches.
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        if MX_M8:
            # r375 (P7.6(d)): the mxfp8 packed main-KV slot — one uint8 row
            # per (token, kv-head) laid out [K e4m3 x D][Ks x D/32][V e4m3 x
            # D][Vs x D/32] (mx_layout the single source of truth).  K and V
            # ride ONE pool: the launcher passes the same cache view for
            # both pointers and the V base offsets are derived here.  The
            # E8M0 group scales travel in-slot (32-element groups, the
            # r374-proven decode: bitcast e4m3 -> f32 widen -> x
            # exp2(code - 127) -> bf16), so there is no descale read at
            # all — the scale-free law (r374 P7); the dots below stay
            # bf16 exactly like the FP8_CACHE path (the 1e-3-band
            # reference, r374 probe_run2.out P4A/P4B).
            k_slot = (
                k_cache_ptr
                + safe_page[None, :] * stride_k_block
                + page_offset[None, :] * stride_k_token
                + kv_head * stride_k_head
            )
            if MX_K4:
                # r377 (P7.6(g)): the mxfp4 K side — e2m1 nibbles at
                # HALF the K payload bytes, scales at D//2 (mx_layout:
                # k=0, ks=D//2).  The nibble load runs in the
                # (BLOCK_N, HEAD_DIM // 2) orientation — this kernel's
                # own v_slot idiom, and REQUIRED: tl.join's new axis is
                # LAST, so the reshape to (BLOCK_N, HEAD_DIM) is
                # element-exact only with the K axis ADJACENT to it
                # (the dense kernel's certified K4 join flavor).  A
                # join on the transposed (HEAD_DIM, BLOCK_N) tile this
                # branch replaces would merge the join axis with the
                # non-adjacent token axis and SCRAMBLE — the r376a
                # element-exactness law in a subtler form, caught at
                # the r377 FORM-derivation pass before any GPU spend.
                # tl.trans for the scores dot is the dense kernel's
                # own idiom (its K dequant runs in this same
                # orientation and transposes at every dot).  Even
                # element = lo nibble, matching the store pack
                # (triton_mx_store's byte -> (lo, hi) law).
                k_slot_t = (
                    k_cache_ptr
                    + safe_page[:, None] * stride_k_block
                    + page_offset[:, None] * stride_k_token
                    + kv_head * stride_k_head
                )
                k_half = tl.load(
                    k_slot_t + tl.arange(0, HEAD_DIM // 2)[None, :],
                    mask=valid[:, None],
                    other=0,
                )
                k_lo = _mx_dequant_e2m1(k_half & 0xF)
                k_hi = _mx_dequant_e2m1(k_half >> 4)
                k_sc_t = tl.load(
                    k_slot_t
                    + HEAD_DIM // 2
                    + dim_offsets[None, :] // 32,
                    mask=valid[:, None],
                    other=0,
                )
                keys = tl.trans(
                    (
                        tl.reshape(tl.join(k_lo, k_hi), (BLOCK_N, HEAD_DIM))
                        * tl.exp2(k_sc_t.to(tl.float32) - 127.0)
                    ).to(tl.bfloat16)
                )
            else:
                k_raw = tl.load(
                    k_slot + dim_offsets[:, None],
                    mask=valid[None, :],
                    other=0,
                )
                k_sc = tl.load(
                    k_slot + HEAD_DIM + dim_offsets[:, None] // 32,
                    mask=valid[None, :],
                    other=0,
                )
                keys = (
                    k_raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
                    * tl.exp2(k_sc.to(tl.float32) - 127.0)
                ).to(tl.bfloat16)
            v_slot = (
                v_cache_ptr
                + safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + kv_head * stride_v_head
            )
            # r377 (P7.6(g)): the V region start derives from the K
            # payload width — v_off = (D//2 if K4 else D) + D/32, the
            # dense kernel's own v_off line (mx_layout: V follows
            # [K payload][Ks], so a 4-bit K moves the whole V region
            # up by D//2).  Behavior-identical for every landed format:
            # K4=False keeps the r375/r376 offsets byte-for-byte.
            v_off = (HEAD_DIM // 2 if MX_K4 else HEAD_DIM) + HEAD_DIM // 32
            # r376 (P7.6(f)): the V-side format branch.  mxfp8 reads V
            # as e4m3 bytes-per-element, the 4-bit formats (mxk8v4,
            # mxfp4) read e2m1 nibbles at HALF the bytes with the V
            # group scales right after the payload (mx_layout the
            # byte-geometry source of truth).  The e2m1 unpack is the
            # dense lane's certified f32 flavor (_mx_dequant_e2m1, the
            # mx_quant._decode_e2m1 bit-law mirror) with the
            # even-element-low join interleave matching the store pack —
            # the r374 P8A store+decode cycles bit-exact at this exact
            # geometry; the K3 integer fast-map stays a later perf lever
            # (never restyle at wiring time, the r278 law).
            if MX_V4:
                # r376a (the join-width fix, caught at analysis before any
                # GPU spend): the nibble payload loads ONE byte per two
                # elements — (BLOCK_N, HEAD_DIM // 2), the dense lane's
                # certified v1 "join" flavor (triton_mx_decode's V4 branch)
                # — so the lo/hi join is (BLOCK_N, HEAD_DIM // 2, 2) and
                # the reshape below is element-exact.  A full-width
                # duplicated load would join two (BLOCK_N, HEAD_DIM)
                # tiles into 2x the elements and die at Triton compile on
                # the first 4-bit decode.  Even element = lo nibble,
                # matching the store pack (triton_mx_store's byte ->
                # (lo, hi) law).
                v_half = tl.load(
                    v_slot
                    + v_off
                    + tl.arange(0, HEAD_DIM // 2)[None, :],
                    mask=valid[:, None],
                    other=0,
                )
                v_lo = _mx_dequant_e2m1(v_half & 0xF)
                v_hi = _mx_dequant_e2m1(v_half >> 4)
                v_sc = tl.load(
                    v_slot
                    + v_off
                    + HEAD_DIM // 2
                    + dim_offsets[None, :] // 32,
                    mask=valid[:, None],
                    other=0,
                )
                values = (
                    tl.reshape(tl.join(v_lo, v_hi), (BLOCK_N, HEAD_DIM))
                    * tl.exp2(v_sc.to(tl.float32) - 127.0)
                ).to(tl.bfloat16)
            else:
                v_raw = tl.load(
                    v_slot + v_off + dim_offsets[None, :],
                    mask=valid[:, None],
                    other=0,
                )
                v_sc = tl.load(
                    v_slot
                    + v_off
                    + HEAD_DIM
                    + dim_offsets[None, :] // 32,
                    mask=valid[:, None],
                    other=0,
                )
                values = (
                    v_raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
                    * tl.exp2(v_sc.to(tl.float32) - 127.0)
                ).to(tl.bfloat16)
        else:
            keys = tl.load(
                k_cache_ptr
                + safe_page[None, :] * stride_k_block
                + page_offset[None, :] * stride_k_token
                + kv_head * stride_k_head
                + dim_offsets[:, None],
                mask=valid[None, :],
                other=0.0,
            )
            values = tl.load(
                v_cache_ptr
                + safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + kv_head * stride_v_head
                + dim_offsets[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            if FP8_CACHE:
                keys = (keys.to(tl.float32) * k_descale).to(tl.bfloat16)
                values = (values.to(tl.float32) * v_descale).to(tl.bfloat16)
        scores = tl.dot(query, keys)
        # Scaling scores avoids re-quantizing a scaled query to BF16.
        scores *= softmax_scale_log2
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        accumulator = tl.dot(
            probabilities.to(values.dtype),
            values,
            acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    normalized_output = tl.where(
        has_values[:, None],
        accumulator / tl.maximum(normalizer[:, None], 1.0e-20),
        0.0,
    )
    output_mask = head_offsets[:, None] < SLICE_HEADS
    if NUM_SPLITS == 1:
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        tl.store(
            partial_output_ptr
            + (
                (split_id * num_rows + row) * NUM_QUERY_HEADS
                + first_head
                + head_offsets[:, None]
            )
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr
            + (split_id * num_rows + row) * NUM_QUERY_HEADS
            + first_head
            + head_offsets,
            partial_lse,
            mask=head_offsets < SLICE_HEADS,
        )


@triton.jit
def _qsa_merge_splitk_kernel(
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    stride_output_row,
    stride_output_head,
    num_rows,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    head = tl.program_id(1)
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS
    lse = tl.load(
        partial_lse_ptr + (split_offsets * num_rows + row) * NUM_QUERY_HEADS + head,
        mask=split_mask,
        other=-float("inf"),
    )
    lse_max = tl.max(lse, axis=0)
    has_values = lse_max > -float("inf")
    shifted = tl.where(split_mask & has_values, lse - lse_max, -float("inf"))
    weights = tl.math.exp2(shifted)
    denominator = tl.sum(weights, axis=0)
    partial_output = tl.load(
        partial_output_ptr
        + ((split_offsets[:, None] * num_rows + row) * NUM_QUERY_HEADS + head)
        * HEAD_DIM
        + dim_offsets[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    merged = tl.sum(partial_output * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    tl.store(
        output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,
        merged,
    )


@triton.jit
def _store_qsa_rows_kernel(
    cache_ptr,
    slots_ptr,
    rows_ptr,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_rows_row,
    stride_rows_dim,
    num_rows,
    num_blocks,
    PAGE_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    slot = tl.load(slots_ptr + row)
    valid = (row < num_rows) & (slot >= 0) & (slot < num_blocks * PAGE_SIZE)
    block = tl.maximum(slot, 0) // PAGE_SIZE
    token = tl.maximum(slot, 0) % PAGE_SIZE
    values = tl.load(
        rows_ptr + row * stride_rows_row + dims * stride_rows_dim,
        mask=valid & (dims < WIDTH),
        other=0,
    )
    tl.store(
        cache_ptr
        + block * stride_cache_block
        + token * stride_cache_token
        + dims * stride_cache_dim,
        values,
        mask=valid & (dims < WIDTH),
    )


@triton.jit
def _compress_qsa_groups_kernel(
    raw_keys_ptr,  # this step's raw key rows, straight from activations
    raw_positions_ptr,  # this step's per-token positions
    compressor_state_cache_ptr,  # per-request ring of previous raw keys
    rope_cache_ptr,  # packed RoPE position tail of the ring
    compressor_state_table_ptr,
    token_to_req_ptr,
    query_start_loc_ptr,
    logical_positions_ptr,
    compressed_slots_ptr,
    pooled_ptr,
    first_positions_ptr,
    stride_raw_row,
    stride_raw_dim,
    stride_raw_positions_row,
    stride_raw_positions_dim,
    stride_compressor_state_block,
    stride_compressor_state_token,
    stride_compressor_state_dim,
    stride_rope_block,
    stride_rope_token,
    stride_rope_dim,
    stride_compressor_state_table_req,
    stride_pooled_row,
    stride_pooled_dim,
    stride_positions_row,
    stride_positions_dim,
    num_rows,
    num_compressor_state_blocks,
    num_requests,
    COMPRESSOR_STATE_SIZE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    LOAD_ROPE_POSITIONS: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    request = tl.load(token_to_req_ptr + row)
    end_position = tl.load(logical_positions_ptr + row)
    compressed_slot = tl.load(compressed_slots_ptr + row)
    valid_request = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_row_start = tl.load(
        query_start_loc_ptr + safe_request, mask=valid_request, other=0
    )
    query_row_end = tl.load(
        query_start_loc_ptr + safe_request + 1, mask=valid_request, other=0
    )
    chunk_start_position = end_position - (row - query_row_start)
    compressor_state_block = tl.load(
        compressor_state_table_ptr + safe_request * stride_compressor_state_table_req,
        mask=valid_request,
        other=-1,
    )
    valid_compressor_state_block = (compressor_state_block >= 0) & (
        compressor_state_block < num_compressor_state_blocks
    )
    valid_row = (
        (row < num_rows)
        & valid_request
        & (row >= query_row_start)
        & (row < query_row_end)
        & (end_position >= COMPRESS_RATIO - 1)
        & (compressed_slot >= 0)
    )
    accumulator = tl.zeros((BLOCK_D,), dtype=tl.float32)

    # A group can span the compressor-state ring (older members) and this
    # step's raw rows (members at positions >= chunk_start_position).
    for group_offset in tl.range(0, COMPRESS_RATIO):
        position = end_position - (COMPRESS_RATIO - 1 - group_offset)
        use_raw = position >= chunk_start_position
        raw_row = query_row_start + position - chunk_start_position
        raw_values = tl.load(
            raw_keys_ptr + raw_row * stride_raw_row + dims * stride_raw_dim,
            mask=valid_row
            & use_raw
            & (raw_row >= query_row_start)
            & (raw_row < query_row_end)
            & (raw_row < num_rows)
            & (dims < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        compressor_state_values = tl.load(
            compressor_state_cache_ptr
            + tl.maximum(compressor_state_block, 0).to(tl.int64)
            * stride_compressor_state_block
            + (position % COMPRESSOR_STATE_SIZE) * stride_compressor_state_token
            + dims * stride_compressor_state_dim,
            mask=valid_row
            & ~use_raw
            & valid_compressor_state_block
            & (dims < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        accumulator += tl.where(use_raw, raw_values, compressor_state_values)

    tl.store(
        pooled_ptr + row * stride_pooled_row + dims * stride_pooled_dim,
        accumulator / COMPRESS_RATIO,
        mask=(row < num_rows) & (dims < HEAD_DIM),
    )

    position_dims = tl.arange(0, 4)
    first_position = end_position - COMPRESS_RATIO + 1
    if LOAD_ROPE_POSITIONS:
        first_from_raw = first_position >= chunk_start_position
        raw_first_row = query_row_start + first_position - chunk_start_position
        raw_position_values = tl.load(
            raw_positions_ptr
            + raw_first_row * stride_raw_positions_row
            + position_dims * stride_raw_positions_dim,
            mask=valid_row
            & first_from_raw
            & (raw_first_row >= query_row_start)
            & (raw_first_row < query_row_end)
            & (raw_first_row < num_rows)
            & (position_dims < 3),
            other=0,
        )
        compressor_state_position_values = tl.load(
            rope_cache_ptr
            + tl.maximum(compressor_state_block, 0).to(tl.int64) * stride_rope_block
            + (first_position % COMPRESSOR_STATE_SIZE) * stride_rope_token
            + position_dims * stride_rope_dim,
            mask=valid_row
            & ~first_from_raw
            & valid_compressor_state_block
            & (position_dims < 3),
            other=0,
        )
        position_values = tl.where(
            first_from_raw,
            raw_position_values,
            compressor_state_position_values,
        )
    else:
        position_values = tl.where(valid_row, first_position, 0)
    tl.store(
        first_positions_ptr
        + row * stride_positions_row
        + position_dims * stride_positions_dim,
        position_values,
        mask=(row < num_rows) & (position_dims < 3),
    )


def _validate_mqa(q: torch.Tensor) -> None:
    if q.ndim != 3 or q.shape[1] <= 0 or q.shape[2] <= 0:
        raise ValueError("QSA query must be [rows, heads, head_dim]")


def qsa_mqa_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    num_columns: int | None = None,
    score_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute QSA scores directly from a paged compressed-key cache."""

    _validate_mqa(q)
    if not (q.is_cuda or q.is_xpu) or not HAS_TRITON:
        raise RuntimeError("paged QSA scoring requires a GPU and Triton")
    if k_cache.ndim != 4 or k_cache.shape[2] != 1:
        raise ValueError("QSA cache must be [pages, page_size, 1, head_dim]")
    if k_cache.shape[3] != q.shape[2]:
        raise ValueError("QSA query and cache dimensions must match")
    if page_table.ndim != 2:
        raise ValueError("QSA page table must be two-dimensional")
    if q.shape[0] and (not all(k_cache.shape[:2]) or not all(page_table.shape)):
        raise ValueError("QSA paged scoring cache and page table must be nonempty")
    if token_to_req.shape != (q.shape[0],):
        raise ValueError("QSA request mapping must match query rows")
    if query_positions.shape != (q.shape[0],):
        raise ValueError("QSA query positions must match query rows")
    if sequence_lengths.shape != (page_table.shape[0],):
        raise ValueError("QSA sequence lengths must match page-table requests")
    if compress_ratio <= 0:
        raise ValueError("QSA compression ratio must be positive")
    score_divisor = math.sqrt(q.shape[2]) if score_scale is None else score_scale
    if score_divisor <= 0:
        raise ValueError("QSA score scale must be positive")

    capacity = page_table.shape[1] * k_cache.shape[1]
    columns = capacity if num_columns is None else num_columns
    if columns < 0:
        raise ValueError("QSA score width must be non-negative")
    logits = torch.empty((q.shape[0], columns), dtype=torch.float32, device=q.device)
    visible_blocks = torch.empty(q.shape[0], dtype=torch.int32, device=q.device)
    if not q.shape[0] or not columns:
        return logits, visible_blocks
    block_n = 32
    _qsa_mqa_paged_kernel[(q.shape[0], triton.cdiv(columns, block_n))](
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        visible_blocks,
        logits,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(3),
        page_table.stride(0),
        page_table.stride(1),
        logits.stride(0),
        q.shape[0],
        columns,
        k_cache.shape[0],
        page_table.shape[0],
        float(score_divisor),
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=page_table.shape[1],
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        BLOCK_N=block_n,
        BLOCK_D=triton.next_power_of_2(q.shape[2]),
        COMPRESS_RATIO=compress_ratio,
        num_warps=4,
    )
    return logits, visible_blocks


def expand_qsa_block_indices_cuda(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_to_req: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Expand compressed blocks and compact the causal tail of the open group."""

    if not (block_indices.is_cuda or block_indices.is_xpu) or not HAS_TRITON:
        raise RuntimeError("QSA index expansion requires a GPU and Triton")
    if token_topk % compress_ratio:
        raise ValueError("QSA token top-k must be divisible by compression ratio")
    block_topk = token_topk // compress_ratio
    output_width = token_topk + compress_ratio - 1
    if block_indices.shape != (query_positions.numel(), block_topk):
        raise ValueError("QSA compressed top-k has an invalid shape")
    if token_to_req.shape != query_positions.shape:
        raise ValueError("QSA request mapping must match query positions")
    if sequence_lengths.ndim != 1 or not sequence_lengths.shape[0]:
        raise ValueError("QSA request sequence lengths must be nonempty")
    if out is None:
        out = torch.empty(
            (block_indices.shape[0], output_width),
            dtype=torch.int32,
            device=block_indices.device,
        )
    elif out.shape != (block_indices.shape[0], output_width):
        raise ValueError("QSA expansion output has an invalid shape")
    if not block_indices.shape[0]:
        return out
    column_block = 256
    _expand_qsa_indices_kernel[
        (block_indices.shape[0], triton.cdiv(output_width, column_block))
    ](
        block_indices,
        query_positions,
        sequence_lengths,
        token_to_req,
        out,
        block_indices.stride(0),
        block_indices.stride(1),
        out.stride(0),
        out.stride(1),
        block_indices.shape[0],
        sequence_lengths.shape[0],
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        TOKEN_TOPK=token_topk,
        OUTPUT_WIDTH=output_width,
        COLUMN_BLOCK=column_block,
        num_warps=4,
    )
    return out


def qsa_top_k_per_row_xpu(
    logits: torch.Tensor,
    visible_blocks: torch.Tensor,
    blocks: torch.Tensor,
    block_topk: int,
) -> None:
    """Top-K QSA block selection for XPU: ``torch.topk`` over per-row
    -inf-masked candidate scores. Replaces the CUDA/ROCm ``_C`` top-K custom
    ops, which have no XPU builds."""

    columns = logits.shape[1]
    col_idx = torch.arange(columns, device=logits.device).view(1, -1)
    valid = col_idx < visible_blocks.view(-1, 1)
    scores = logits.masked_fill(~valid, float("-inf"))
    blocks.copy_(torch.topk(scores, block_topk, dim=1).indices)


def qsa_select_paged_tokens(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Score, select, and expand QSA indices without host synchronization."""

    rows = q.shape[0]
    output_width = token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=q.device)
    if out.shape != (rows, output_width):
        raise ValueError("QSA selection output has an invalid shape")
    if not rows:
        return out

    columns = page_table.shape[1] * k_cache.shape[1]
    block_topk = token_topk // compress_ratio
    rows_per_chunk = max(1, _LOGITS_WORKSPACE_BYTES // max(columns * 4, 1))
    chunk_rows = min(rows, rows_per_chunk)
    blocks_buffer = torch.empty(
        (chunk_rows, block_topk), dtype=torch.int32, device=q.device
    )
    topk_workspace = torch.empty(
        (_TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=q.device
    )
    for row_start in range(0, rows, rows_per_chunk):
        row_end = min(row_start + rows_per_chunk, rows)
        row_slice = slice(row_start, row_end)
        logits, visible_blocks = qsa_mqa_paged(
            q[row_slice],
            k_cache,
            page_table,
            token_to_req[row_slice],
            query_positions[row_slice],
            sequence_lengths,
            compress_ratio,
        )
        blocks = blocks_buffer[: row_end - row_start]
        use_cooperative_topk = (
            current_platform.is_cuda()
            and blocks.shape[0] <= 32
            and logits.stride(0) % 4 == 0
            and current_platform.has_device_capability(90)
            and not current_platform.is_device_capability_family(120)
        )
        if use_cooperative_topk:
            torch.ops._C.cooperative_topk(
                logits,
                visible_blocks,
                blocks,
                topk_workspace,
                block_topk,
                columns,
            )
        elif current_platform.is_cuda():
            torch.ops._C.persistent_topk(
                logits,
                visible_blocks,
                blocks,
                topk_workspace,
                block_topk,
                columns,
            )
        else:
            if os.environ.get("IEXP_QSA_FUSED_TOPK", "1") == "1":
                # W13I: one fused launch replaces the torch.topk chain
                # (masked_fill+topk+copy_) plus the separate expand kernel
                # -- ~0.3 ms/layer of fixed launch latency at c1 shapes.
                _qsa_topk_expand_xpu(
                    logits,
                    visible_blocks,
                    query_positions[row_slice],
                    sequence_lengths,
                    token_to_req[row_slice],
                    token_topk,
                    compress_ratio,
                    out[row_slice],
                )
                continue
            qsa_top_k_per_row_xpu(
                logits,
                visible_blocks,
                blocks,
                block_topk,
            )
        expand_qsa_block_indices_cuda(
            blocks,
            query_positions[row_slice],
            sequence_lengths,
            token_to_req[row_slice],
            compress_ratio,
            token_topk,
            out[row_slice],
        )
    return out


def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    mx_m8: bool = False,
    mx_v4: bool = False,
    mx_k4: bool = False,
) -> torch.Tensor:
    """Run sparse GQA directly over paged K/V caches.

    The caches are BF16, or E4M3 codes with one descale per layer when the
    main KV cache runs ``--kv-cache-dtype fp8_e4m3`` (the kernel widens each
    tile to bf16 before the dots; ``k_scale``/``v_scale`` are the layer's
    float32 scalar buffers). The query and output are always bf16-precision —
    an fp16 model dtype casts on the way in.

    ``mx_m8=True`` is the r375 mxfp8 packed posture (P7.6(d)): ONE uint8
    pool view is passed for BOTH ``k_cache`` and ``v_cache`` — each slot row
    carries K + V e4m3 bytes plus inline E8M0 group scales (mx_layout the
    byte-geometry source of truth), the kernel decodes every tile in place,
    and ``k_scale``/``v_scale`` must be None (the scale-free law).

    ``mx_v4=True`` (with ``mx_m8``) selects the r376 mxk8v4 format within
    the same packed posture: K stays e4m3, V drops to e2m1 nibbles — the
    slot shrinks to mx_layout.slot_bytes(D, "mxk8v4") and the kernel's V
    decode takes the nibble-unpack branch (the r374 P8A cycle).  Default
    False keeps every mxfp8 call byte-identical.

    ``mx_k4=True`` (with ``mx_m8`` and ``mx_v4``) selects the r377 mxfp4
    format: K drops to e2m1 nibbles too — the slot shrinks further to
    mx_layout.slot_bytes(D, "mxfp4"), the kernel's K decode takes the
    nibble-unpack branch in the (BLOCK_N, HEAD_DIM) orientation and
    transposes the dequantized tile for the scores dot (the dense
    kernel's own idiom), and the V region start moves up by D//2
    (mx_layout: V follows the K payload + its scales).  mxfp4's V side
    IS the MX_V4 nibble branch — a ``mx_k4`` call without ``mx_v4``
    would read e4m3 tiles at mxfp4 offsets and is refused.  Default
    False keeps every mxfp8/mxk8v4 call byte-identical.
    """

    if not (q.is_cuda or q.is_xpu) or not HAS_TRITON:
        raise RuntimeError("paged QSA sparse attention requires a GPU and Triton")
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if logical_indices.ndim != 2 or logical_indices.shape[0] != q.shape[0]:
        raise ValueError("QSA indices must have one row per query")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if not all(k_cache.shape[:3]) or not all(block_table.shape):
        raise ValueError("QSA sparse attention cache and block table must be nonempty")
    if logical_indices.shape[1] <= 0:
        raise ValueError("QSA sparse attention requires a positive selection width")
    head_dim = q.shape[2]
    assert head_dim >= 16 and (head_dim & (head_dim - 1)) == 0
    assert q.dtype == torch.bfloat16
    assert k_cache.dtype == v_cache.dtype
    fp8_cache = k_cache.dtype == torch.float8_e4m3fn
    if mx_m8:
        # r375 (P7.6(e)) / r376 (P7.6(f)) / r377 (P7.6(g)): the packed
        # MX pool — ONE uint8 view for BOTH k_cache and v_cache, each
        # (token, kv-head) slot row laid out per mx_layout, so the last
        # pool axis is mx_layout.slot_bytes(D, fmt) rather than the head
        # dim — fmt the selected packed format (mxfp8 default; mxk8v4
        # when mx_v4; mxfp4 when mx_k4).  uint8 is a legal QSA cache
        # dtype ONLY in this mode, and the E8M0 group scales travel
        # in-slot: k_scale/v_scale must be None (the scale-free law,
        # the r374 P7 record).  slot_bytes derived from the parametric
        # source, never a transcribed constant (the r374 P1 display-slip
        # law).
        from vllm_gaudi.xpu.patches.mx_kv.mx_layout import slot_bytes

        if mx_k4:
            # mxfp4 packs BOTH sides as e2m1 — the V leg is the SAME
            # MX_V4 branch at the mxfp4 offsets.  A k4-without-v4 call
            # would decode e4m3 tiles at mxfp4 offsets (silent garbage),
            # so the impossible flag pair is refused up front.
            if not mx_v4:
                raise ValueError(
                    "QSA mxfp4 KV cache packs BOTH sides as e2m1: "
                    "pass mx_v4 together with mx_k4")
            fmt = "mxfp4"
        elif mx_v4:
            fmt = "mxk8v4"
        else:
            fmt = "mxfp8"
        assert k_cache.dtype == torch.uint8
        if k_scale is not None or v_scale is not None:
            raise ValueError(
                "QSA MX KV cache is scale-free: pass no k_scale/v_scale")
        if k_cache.shape[3] != slot_bytes(head_dim, fmt):
            raise ValueError("QSA MX pool slot bytes do not match head dim")
        if q.shape[1] % k_cache.shape[2]:
            raise ValueError(
                "QSA sparse attention requires valid grouped-query heads")
    else:
        if q.shape[2] != k_cache.shape[3] or q.shape[1] % k_cache.shape[2]:
            raise ValueError(
                "QSA sparse attention requires valid grouped-query heads")
        assert fp8_cache or k_cache.dtype == torch.bfloat16
        if fp8_cache:
            if k_scale is None or v_scale is None:
                raise ValueError(
                    "QSA fp8 KV cache requires k_scale and v_scale")
            assert (
                k_scale.device == k_cache.device
                and v_scale.device == k_cache.device
            )
    assert logical_indices.dtype == block_table.dtype == torch.int32
    assert token_to_req.dtype == torch.int32
    assert q.device == k_cache.device == v_cache.device
    assert q.device == logical_indices.device == block_table.device
    assert q.device == token_to_req.device
    assert q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
    assert logical_indices.stride(1) == block_table.stride(1) == 1
    assert token_to_req.stride(0) == 1
    if out is None:
        out = torch.empty_like(q)
    if out.shape != q.shape:
        raise ValueError("QSA sparse output must match its query")
    # An fp16 model dtype keeps its own output buffer; the kernel's fp32
    # partials store implicit-cast into it.
    assert out.dtype in (q.dtype, torch.float16) and out.device == q.device
    assert out.stride(2) == 1
    if not q.shape[0]:
        return out

    global _ESIMD_PROBED
    if not _ESIMD_PROBED:
        _ESIMD_PROBED = True
        print(f"[W14] esimd gate: env={os.environ.get('IEXP_QSA_ESIMD')} "
              f"fp8={fp8_cache} kvh={k_cache.shape[2]} hd={head_dim} "
              f"width={logical_indices.shape[1]} "
              f"q=({tuple(q.shape)}s{q.stride()}) "
              f"out=({tuple(out.shape)}s{out.stride()},{out.dtype}) "
              f"bt_s={block_table.stride(0)}", flush=True)
    # W14: native ESIMD sparse attention (Xe2 XMX dpas + lsc gather,
    # single-pass online softmax, one launch, graph-capturable).  Measured
    # 70-91us vs ~310us for the Triton splitk at the c1/c8 shapes (B70,
    # bench_qsa_sparse.py) with fp16-class accuracy (fro 2e-3, cos 1-2e-6).
    # fp8 MQA-256 shapes only; anything else falls through to the splitk.
    if (
        os.environ.get("IEXP_QSA_ESIMD", "0") == "1"
        and fp8_cache
        and k_cache.shape[2] == 1
        and head_dim == 256
        and logical_indices.shape[1] <= 8192
        and out.dtype == torch.bfloat16
        and q.stride(1) == head_dim
        and q.stride(0) == q.shape[1] * head_dim
        and out.stride(1) == head_dim
        and out.stride(0) == q.shape[1] * head_dim
        and k_cache.stride(3) == v_cache.stride(3) == 1
        and block_table.stride(0) == block_table.shape[1]
    ):
        _qsa_esimd_sparse_attn(
            q, k_cache, v_cache, logical_indices, block_table, token_to_req,
            out, k_scale, v_scale)
        return out

    group_size = q.shape[1] // k_cache.shape[2]
    block_m = triton.next_power_of_2(group_size)
    base_programs = q.shape[0] * k_cache.shape[2]
    small_profile_limit = 8 if block_m <= 8 else 4

    # Original table was tuned on GB300 for the Qwen-Air TP1/TP2/TP4
    # attention shapes; the else-branch below is the Arc B70 retune
    # (see the comment there).  IEXP_QSA_CFG="block_n,splits,warps[,stages]"
    # overrides the table for offline sweeps (read per call so one process
    # can sweep configs); unset = the B70 table.
    _cfg_override = os.environ.get("IEXP_QSA_CFG")
    if _cfg_override is not None:
        _p = _cfg_override.split(",")
        block_n, target_splits, partial_warps = (
            int(_p[0]), int(_p[1]), int(_p[2]))
        partial_stages = int(_p[3]) if len(_p) > 3 else 2
    else:
        # Retuned on Arc B70 (2026-10-24, qsa_probe_sweep.log +
        # w8d_run23.log + qsa_prefill_sweep.log): the GB300 table's wide
        # BLOCK_N=64 tiles are latency-bound on the indices->page-table->KV
        # gather chain under IGC in EVERY bucket; narrow 16-wide tiles with
        # deep splits win decode (N=64 17.74 -> 2.74 ms, 6.5x; N<=8 with 4
        # pipeline stages 1.36x) and prefill alike (N=1024 254.6 -> 29.2
        # ms, 8.7x).  Only the <32 bucket keeps its GB300 entry (measured
        # equal or better); BLOCK_N>=128 exceeds the 128 KiB CTA
        # shared-memory limit on B70.
        if base_programs <= small_profile_limit:
            block_n, target_splits, partial_warps, partial_stages = (
                16, 64, 4, 4)
        elif base_programs < 32:
            block_n, target_splits, partial_warps = 16, 32, 4
            partial_stages = 2
        elif base_programs <= 256:
            block_n, target_splits, partial_warps, partial_stages = (
                16, 64, 4, 2)
        elif base_programs <= 512:
            # N=512 measured 123.8 -> 16.8 ms with the narrow tile
            # (w8d grid, /root/build/w8d_run23.log): the GB300 (64,4,2)
            # has the same latency-bound gather pathology at this size.
            block_n, target_splits, partial_warps, partial_stages = (
                16, 64, 4, 2)
        else:
            # Prefill (N>512) measured 8.5-8.7x faster with the narrow
            # tile (w8d prefill sweep, /root/build/qsa_prefill_sweep.log):
            # N=1024 254.6 -> 29.2 ms, N=8192 1980 -> 234 ms.  The GB300
            # splits=1 single-pass wide tile is the same latency-bound
            # gather pathology as the decode buckets.
            block_n, target_splits, partial_warps, partial_stages = (
                16, 32, 4, 2)

    num_tiles = triton.cdiv(logical_indices.shape[1], block_n)
    # Avoid empty splits when the selection width is smaller than the profile.
    max_useful_splits = 1 << (num_tiles.bit_length() - 1)
    num_splits = min(max_useful_splits, target_splits)

    # Split=1 writes output directly and compiles out all workspace accesses.
    if num_splits == 1:
        partial_output = out
        partial_lse = out
    else:
        # FP32 partials preserve accuracy when merging independently normalized
        # splits.
        partial_output = torch.empty(
            (num_splits, *q.shape), dtype=torch.float32, device=q.device
        )
        partial_lse = torch.empty(
            (num_splits, q.shape[0], q.shape[1]),
            dtype=torch.float32,
            device=q.device,
        )

    # W9 head-slice (w9b/w9c probes, /root/build/w9b_qsa_amp.log): the
    # splitk kernel is instruction-bound per head-group program — all
    # GROUP_SIZE query heads share one BLOCK_M CTA whose fp32 accumulator
    # and online-softmax rescale saturate near group=12 (h4 runs ~1.9x
    # faster, h12->h24 flat), while selection locality and split depth are
    # both irrelevant.  Splitting the group across extra programs buys
    # parallelism; the duplicated K/V gathers ride free space (cost is
    # data-independent).  IEXP_QSA_HSLICE must divide the group size
    # evenly; the default 1 keeps every launch bit-identical.
    head_split = int(os.environ.get("IEXP_QSA_HSLICE", "1") or "1")
    if head_split > 1 and (group_size % head_split or head_split > group_size):
        head_split = 1
    slice_heads = group_size // head_split
    block_m = triton.next_power_of_2(slice_heads)

    partial_grid = (q.shape[0], k_cache.shape[2] * head_split, num_splits)
    # Unused scale pointers still need a valid tensor argument for the launch;
    # the FP8_CACHE branch that reads them is compiled out when False.
    _qsa_sparse_paged_gqa_splitk_kernel[partial_grid](
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        k_scale if fp8_cache else q,
        v_scale if fp8_cache else q,
        partial_output,
        partial_lse,
        out,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        logical_indices.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        q.shape[0],
        k_cache.shape[0],
        block_table.shape[0],
        TOPK=logical_indices.shape[1],
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        NUM_KV_HEADS=k_cache.shape[2],
        SLICE_HEADS=slice_heads,
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        NUM_TILES=num_tiles,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        FP8_CACHE=fp8_cache,
        MX_M8=mx_m8,
        MX_V4=mx_v4,
        MX_K4=mx_k4,
        num_warps=partial_warps,
        num_stages=partial_stages,
    )
    if num_splits == 1:
        return out

    _qsa_merge_splitk_kernel[(q.shape[0], q.shape[1])](
        partial_output,
        partial_lse,
        out,
        out.stride(0),
        out.stride(1),
        q.shape[0],
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        num_warps=2,
        num_stages=1,
    )
    return out


def qsa_store_cache_rows(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    """Store fixed-width rows in a QSA cache without boolean indexing."""

    if not (cache.is_cuda or cache.is_xpu) or not HAS_TRITON:
        raise RuntimeError("QSA cache stores require a GPU and Triton")
    if cache.ndim != 4 or cache.shape[2] != 1:
        raise ValueError("QSA cache must be [pages, page_size, 1, width]")
    if not all(cache.shape):
        raise ValueError("QSA cache dimensions must be nonzero")
    if rows.ndim == 3:
        if rows.shape[1] != 1:
            raise ValueError("QSA cache rows must have one head")
        rows = rows[:, 0]
    if rows.shape != (slot_mapping.numel(), cache.shape[3]):
        raise ValueError("QSA cache rows and slots have incompatible shapes")
    if not rows.shape[0]:
        return
    _store_qsa_rows_kernel[(rows.shape[0],)](
        cache,
        slot_mapping,
        rows,
        cache.stride(0),
        cache.stride(1),
        cache.stride(3),
        rows.stride(0),
        rows.stride(1),
        rows.shape[0],
        cache.shape[0],
        PAGE_SIZE=cache.shape[1],
        WIDTH=cache.shape[3],
        BLOCK_D=triton.next_power_of_2(cache.shape[3]),
        num_warps=4,
    )


def qsa_compress_groups_with_ratio(
    raw_keys: torch.Tensor,  # this step's raw key rows [rows, 1, head_size]
    raw_positions: torch.Tensor,  # this step's positions [rows, 1, 3] int64
    compressor_state_cache: torch.Tensor,
    compressor_state_block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    compress_ratio: int,
    rope_cache: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool completed groups from the compressor-state ring and raw token rows."""

    if not (raw_keys.is_cuda or raw_keys.is_xpu) or not HAS_TRITON:
        raise RuntimeError("QSA compression requires a GPU and Triton")
    rows = token_to_req.numel()
    if compress_ratio <= 0:
        raise ValueError("QSA compression ratio must be positive")
    if raw_keys.ndim != 3 or raw_keys.shape[:2] != (rows, 1):
        raise ValueError("QSA raw keys must be [rows, 1, head_size]")
    if raw_positions.shape != (rows, 1, 3) or raw_positions.dtype != torch.int64:
        raise ValueError("QSA raw positions must be [rows, 1, 3] int64")
    if logical_positions.shape != (rows,) or compressed_slots.shape != (rows,):
        raise ValueError("QSA compression metadata must match token rows")
    if compressor_state_cache.ndim != 4 or compressor_state_cache.shape[2] != 1:
        raise ValueError("QSA compressor-state cache has an invalid shape")
    if (
        # The ring is wider than one group so speculative rows cannot alias
        # onto the committed keys of the group still being collected.
        compressor_state_cache.shape[1] < compress_ratio
        or compressor_state_cache.shape[3] != raw_keys.shape[2]
        or compressor_state_cache.dtype != raw_keys.dtype
    ):
        raise ValueError(
            "QSA compressor-state cache does not match the compression layout"
        )
    if (
        compressor_state_block_table.ndim != 2
        or compressor_state_block_table.shape[1] < 1
    ):
        raise ValueError(
            "QSA compressor-state block table must contain one block per request"
        )
    if query_start_loc.ndim != 1 or query_start_loc.shape[0] < 2:
        raise ValueError("QSA query starts must contain a terminal offset")
    num_requests = query_start_loc.shape[0] - 1
    if compressor_state_block_table.shape[0] < num_requests:
        raise ValueError("QSA compressor-state block table has too few request rows")
    if rope_cache is not None and (
        rope_cache.ndim != 4
        or rope_cache.shape[:3] != compressor_state_cache.shape[:3]
        or rope_cache.shape[3] != 3
        or rope_cache.dtype != torch.int64
    ):
        raise ValueError("QSA packed position view has an invalid shape or dtype")
    if rows and (
        not all(compressor_state_cache.shape)
        or not all(compressor_state_block_table.shape)
    ):
        raise ValueError("QSA compressor-state cache and block table must be nonempty")
    pooled = torch.empty(
        (rows, 1, raw_keys.shape[2]),
        dtype=raw_keys.dtype,
        device=raw_keys.device,
    )
    first_positions = torch.empty((rows, 3), dtype=torch.int64, device=raw_keys.device)
    if not rows:
        return pooled, first_positions
    if rope_cache is None:
        rope_cache = compressor_state_cache
        load_rope_positions = False
    else:
        load_rope_positions = True
    _compress_qsa_groups_kernel[(rows,)](
        raw_keys,
        raw_positions,
        compressor_state_cache,
        rope_cache,
        compressor_state_block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        pooled,
        first_positions,
        raw_keys.stride(0),
        raw_keys.stride(2),
        raw_positions.stride(0),
        raw_positions.stride(2),
        compressor_state_cache.stride(0),
        compressor_state_cache.stride(1),
        compressor_state_cache.stride(3),
        rope_cache.stride(0),
        rope_cache.stride(1),
        rope_cache.stride(3),
        compressor_state_block_table.stride(0),
        pooled.stride(0),
        pooled.stride(2),
        first_positions.stride(0),
        first_positions.stride(1),
        rows,
        compressor_state_cache.shape[0],
        num_requests,
        COMPRESSOR_STATE_SIZE=compressor_state_cache.shape[1],
        COMPRESS_RATIO=compress_ratio,
        HEAD_DIM=raw_keys.shape[2],
        LOAD_ROPE_POSITIONS=load_rope_positions,
        BLOCK_D=triton.next_power_of_2(raw_keys.shape[2]),
        num_warps=4,
    )
    return pooled, first_positions


__all__ = [
    "expand_qsa_block_indices_cuda",
    "qsa_compress_groups_with_ratio",
    "qsa_mqa_paged",
    "qsa_select_paged_tokens",
    "qsa_sparse_paged_attention",
    "qsa_store_cache_rows",
]
