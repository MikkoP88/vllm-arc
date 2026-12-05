#!/usr/bin/env python3
"""r365_topk_scale_differential_probe.py — the differential diagnosis of
the r363 runtime-rank kernel's scale defect (the fused-kernel rung of the
P7.4 chain; run 3 of the r363 oracle is the RED record,
/root/build/logs/r363_probe_20261205_173023).

THE CHARACTERIZED DEFECT (r363c run 3, all capture points banked):
the shipped runtime-rank kernel is bit-exact at every rows<=9 cell
(including block_topk=16 AND block_topk=512) but prefill1088
(rows=1088, block_topk=512) fails on THREE independent points:
  - knockout census SHORT (post-call -inf 424757 vs 424876 expected --
    reference-independent),
  - late-rank -1-block junk (-4/-3/-2) surviving where the fill store
    must have covered (row 0: cb=0, fill_after=1, junk at col 2008+),
  - same-input re-runs differing run-to-run (kernel-vs-kernel).
That is exactly the probe17 signature ("knockout stores unobserved,
run-to-run nondeterministic selections") -- previously observed when
do_not_specialize was added to the strip loop's args; r363 added a
DYNAMIC rank loop nested around the (already dynamic) strip loop.

THE VARIANTS (one per hypothesis, per the end-to-end telemetry
directive -- one capture point per failure mode, before the run):
  A  the shipped r363 bytes (/fixed_ops.py) -- characterization:
     micro-cells (deep1: ONE program forced to all-512 ranks; deep2:
     two; edge0: the cb=0 row-0 signature isolated), a rows-sweep
     (64/256/512/1088 at bt=512 -- rows enters only the GRID, so one
     specialization serves the whole sweep), and a block_topk-sweep
     (512/128/32 at rows=1088);
  D  static-STRIP: the t loop unrolled (NUM_TILES constexpr) around
     the dynamic rank loop -- removes the NESTED-dynamic pattern;
     16 strip bodies compile in seconds (the shipped static-k x
     dynamic-t qwen38 form is the production-proven analogue);
  E  barrier: the shipped kernel + tl.debug_barrier() after each
     knockout store (uniform scalar branch -- legal placement): tests
     the store->load visibility/scheduling hypothesis directly;
  F  selection-split: the rank loop + knockouts ONLY in the kernel
     (tail + fill done in torch after) -- removes the post-loop store
     reorder surface; if the knockouts are still lost, the loop itself
     is the defect, not the store interleave;
  B  the PRE-r363 static-512 kernel (/static512_ops.py, extracted from
     git 530491a5~1 -- the exact bytes the r362 boot compiled in ~3
     min): the branch decider -- if static-512 is bit-exact at
     rows=1088, the defect is NEW to the dynamic-k conversion and the
     fix must keep a static rank structure; if it fails too, the
     knockout-in-scratch design itself is unsafe at scale and the rung
     redesigns the selection (SLM staging / two-kernel / torch).

Run (throwaway GPU container, W14 STOPPED -- the runner restores):
  docker run --rm --privileged --device /dev/dri -v /dev/dri:/dev/dri \
    --entrypoint /bin/bash \
    -v /root/build/qwen4_qsa_ops_fixed.py:/fixed_ops.py:ro \
    -v /root/build/qwen4_qsa_ops_static512.py:/static512_ops.py:ro \
    -v /root/build/r365_topk_scale_differential_probe.py:/probe.py:ro \
    vllm-arc:v0.30.0-b70-p74b -c \
    'timeout 870 /opt/venv/bin/python3 /probe.py'
"""
import importlib.util
import time

import torch

from vllm.triton_utils import tl, triton

DEV = torch.device("xpu")
INT32 = torch.int32
SENT = -31337   # unwritten-lane sentinel in out
GUARD = -31338  # the guard row that must survive after the out slice
FAIL = 0
LOG = []


def fail(msg: str) -> None:
    global FAIL
    FAIL += 1
    print("R365_FAIL", msg, flush=True)


def vfail(variant: str, msg: str) -> None:
    global FAIL
    FAIL += 1
    print(f"R365_FAIL [{variant}] {msg}", flush=True)


def load_module(tag: str, path: str):
    spec = importlib.util.spec_from_file_location(tag, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    print(f"R365_LOAD {tag} <- {path}")
    return mod


def row_ctx(visible_blocks, query_positions, sequence_lengths,
            token_to_req, token_topk, compress_ratio, block_topk):
    """The per-row selection context (mirrors the kernel's derivation)."""
    nreq = sequence_lengths.shape[0]
    vis = visible_blocks.to(torch.int64)
    qp = query_positions.to(torch.int64)
    req = token_to_req.to(torch.int64)
    safe_req = req.clamp(0, max(nreq - 1, 0))
    sl_row = torch.where((req >= 0) & (req < nreq),
                         sequence_lengths.to(torch.int64)[safe_req],
                         torch.zeros_like(qp))
    cb = torch.minimum(
        torch.minimum((qp + 1) // compress_ratio,
                      sl_row // compress_ratio),
        torch.tensor(block_topk, device=vis.device),
    )
    cb = cb.clamp(min=0)
    ec = cb * compress_ratio
    ts = ((qp + 1) // compress_ratio) * compress_ratio
    tc = (qp + 1) - ts
    return vis, qp, req, sl_row, cb, ec, ts, tc


def reference(logits, visible_blocks, query_positions, sequence_lengths,
              token_to_req, token_topk, compress_ratio):
    """The pure-torch oracle over the PRISTINE buffer (the kernel poisons
    its input scratch in place -- the r363c lesson)."""
    rows = logits.shape[0]
    block_topk = token_topk // compress_ratio
    output_width = token_topk + compress_ratio - 1
    vis, qp, req, sl_row, cb, ec, ts, tc = row_ctx(
        visible_blocks, query_positions, sequence_lengths, token_to_req,
        token_topk, compress_ratio, block_topk)
    masked = logits.clone()
    colidx = torch.arange(logits.shape[1], device=logits.device).unsqueeze(0)
    masked[colidx >= vis.unsqueeze(1)] = float("-inf")
    kk = min(block_topk, logits.shape[1])
    blocks_k = torch.topk(masked, kk, dim=1).indices.to(torch.int64)
    ranks = torch.arange(block_topk, device=logits.device).unsqueeze(0)
    valid = (ranks < cb.unsqueeze(1)) & (ranks < vis.unsqueeze(1))
    blocks_k = torch.where(valid, blocks_k, torch.full_like(blocks_k, -1))
    off = torch.arange(compress_ratio, device=logits.device)
    rankvals = (blocks_k.unsqueeze(-1) * compress_ratio + off).reshape(
        rows, block_topk * compress_ratio)
    out = torch.full((rows, output_width), -1, dtype=INT32,
                     device=logits.device)
    out[:, :block_topk * compress_ratio] = rankvals.to(INT32)
    ocol = torch.arange(output_width, device=logits.device).unsqueeze(0)
    ecB = ec.unsqueeze(1)
    is_tail = (ocol >= ecB) & (ocol < ecB + tc.unsqueeze(1))
    tail_val = (ts.unsqueeze(1) + (ocol - ecB)).to(torch.int32)
    out = torch.where(is_tail, tail_val, out)
    out = torch.where(ocol >= ecB + tc.unsqueeze(1),
                      torch.full_like(out, -1), out)
    return out


def diff_cols(ko, ro, limit=12):
    dif = (ko != ro).nonzero().flatten()
    cols = dif[:limit].tolist()
    return [(int(c), int(ko[c]), int(ro[c])) for c in cols], int(dif.numel())


def cell_run(variant, launcher, name, rows, columns, nreq, ttopk, cr,
             g, timings, idx_dtype=torch.int32, forced=None):
    """One cell: build, run, and prove -- bit-exact vs the pristine
    reference, knockout census, sentinel coverage, guard row."""
    logits = (torch.rand(rows, columns, generator=g) * 8 - 4).to(
        torch.float32).to(DEV)
    vis = torch.randint(0, columns + 1, (rows,), generator=g,
                        dtype=idx_dtype).to(DEV)
    qpos = torch.randint(0, 4096 * cr, (rows,), generator=g,
                         dtype=idx_dtype).to(DEV)
    sl = torch.randint(0, 8192, (nreq,), generator=g,
                       dtype=idx_dtype).to(DEV)
    t2r = torch.randint(0, nreq, (rows,), generator=g,
                        dtype=idx_dtype).to(DEV)
    if rows >= 3 and forced is None:
        vis[0] = 0
        vis[1] = 1
        vis[2] = columns
        qpos[0] = 0
        t2r[-1] = -1
        t2r[-2] = nreq + 5
    if forced is not None:
        vis[:], qpos[:], sl[:] = forced

    pristine = logits.clone()
    width = ttopk + cr - 1
    out_big = torch.full((rows + 1, width), GUARD, dtype=INT32, device=DEV)
    out = out_big[:rows]
    out.fill_(SENT)

    t0 = time.time()
    try:
        launcher(logits, vis, qpos, sl, t2r, ttopk, cr, out)
        torch.xpu.synchronize()
    except Exception as exc:  # one variant's compile error must not
        # kill the window -- banked as the variant's own evidence
        vfail(variant, f"LAUNCH {name}: {type(exc).__name__}: {exc}")
        return False, None
    dt = time.time() - t0
    timings.append((name, dt))

    cvis, cqp, creq, csl, ccb, cec, cts, ctc = row_ctx(
        vis, qpos, sl, t2r, ttopk, cr, ttopk // cr)
    expected = int(torch.minimum(ccb, cvis).clamp(min=0).sum().item())
    poison = int((logits == float("-inf")).sum().item())
    if poison != expected:
        vfail(variant, f"KNOCKOUT {name}: -inf count {poison} != {expected}")
    else:
        print(f"R365_KNOCKOUT_OK [{variant}] {name} {poison}/{expected}")
    if not bool(out_big[rows].eq(GUARD).all().item()):
        bad = (out_big[rows] != GUARD).nonzero()[0].item()
        vfail(variant, f"GUARD {name}: wrote past OUTPUT_WIDTH at {bad}")
    unwritten = int((out == SENT).sum().item())
    if unwritten:
        first = (out == SENT).nonzero()[0].tolist()
        vfail(variant, f"UNWRITTEN {name}: {unwritten} sentinel lanes at "
                       f"row={first[0]} col={first[1]}")
    ref = reference(pristine, vis, qpos, sl, t2r, ttopk, cr)
    ok = torch.equal(out, ref)
    if not ok:
        badrows = (out != ref).any(dim=1).nonzero()
        bad = int(badrows[0].item())
        triples, ndiff = diff_cols(out[bad], ref[bad])
        print(f"R365_MISMATCH [{variant}] {name} bad_rows={badrows.shape[0]} "
              f"diff_cols={ndiff} first={triples}")
        print(f"R365_CTX [{variant}] {name} row={bad} vis={int(cvis[bad])} "
              f"qp={int(cqp[bad])} cb={int(ccb[bad])} ec={int(cec[bad])} "
              f"tc={int(ctc[bad])}")
        vfail(variant, f"ORACLE {name}: not bit-exact vs pristine reference")
    else:
        print(f"R365_CELL_OK [{variant}] {name} rows={rows} nreq={nreq} "
              f"ttopk={ttopk} seconds={dt:.2f}")
    return ok, out.clone()


def variant_cells(variant, launcher, seeds=(20261205, 7)):
    """The failing-geometry set + determinism for one variant launcher."""
    try:
        return _variant_cells_inner(variant, launcher, seeds)
    except Exception as exc:  # crash isolation between variants
        vfail(variant, f"VARIANT CRASH: {type(exc).__name__}: {exc}")
        return FAIL


def _variant_cells_inner(variant, launcher, seeds):
    results = {}
    cells = [
        ("edge0", 1, 8192, 1, 2048, 4, (0, 0, 8192)),
        ("deep1", 1, 8192, 1, 2048, 4, (8192, 16383, 8192)),
        ("mid5", 5, 4096, 3, 2048, 4, None),
        ("prefill1088_r1", 1088, 8192, 1, 2048, 4, None),
        ("prefill1088", 1088, 8192, 64, 2048, 4, None),
    ]
    for seed in seeds:
        g = torch.Generator(device="cpu").manual_seed(seed)
        for name, rows, columns, nreq, ttopk, cr, forced in cells:
            timings: list = []
            ok, out = cell_run(variant, launcher, name, rows, columns,
                               nreq, ttopk, cr, g, timings, forced=forced)
            if out is None:
                continue  # launch failure already banked as R365_FAIL
            for cname, dt in timings:
                if dt >= 60:
                    vfail(variant, f"COMPILE {cname}: first call {dt:.1f}s "
                                   f">= 60s budget")
                else:
                    print(f"R365_COMPILE [{variant}] {cname} "
                          f"first_call_seconds={dt:.2f}")
            results.setdefault(name, []).append(out)
    det_ok = True
    for name, outs in results.items():
        if len(outs) >= 2 and not torch.equal(outs[0], outs[1]):
            badrows = (outs[0] != outs[1]).any(dim=1).nonzero()
            bad = int(badrows[0].item())
            triples, ndiff = diff_cols(outs[0][bad], outs[1][bad])
            print(f"R365_DET_DIFF [{variant}] {name} bad_row={bad} "
                  f"diff_cols={ndiff} {triples}")
            vfail(variant, f"DETERMINISM {name}: same-input re-run differs")
            det_ok = False
    if det_ok:
        print(f"R365_DETERMINISM_OK [{variant}]")
    return FAIL


# ---- variant D: static-STRIP (NUM_TILES constexpr) around the dynamic
# rank loop -- removes the nested-dynamic pattern (the shipped qwen38
# form static-k x dynamic-t is the production-proven analogue) ----
@triton.jit
def _vD_topk_expand_kernel(
    logits_ptr, visible_blocks_ptr, query_positions_ptr,
    sequence_lengths_ptr, token_to_req_ptr, out_ptr,
    stride_logits_row, stride_out_row, num_requests,
    block_topk,
    TILE: tl.constexpr, NUM_TILES: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr, OUTPUT_WIDTH: tl.constexpr,
    CR_PAD: tl.constexpr,
):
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
        tl.minimum((query_position + 1) // COMPRESS_RATIO,
                   sequence_length // COMPRESS_RATIO),
        block_topk,
    )
    off = tl.arange(0, CR_PAD)
    tcols = tl.arange(0, TILE)
    for k in range(0, block_topk):
        best = float("-inf")
        idx = -1
        for t in tl.static_range(0, NUM_TILES):
            base = t * TILE
            if base < visible:
                strip = tl.load(
                    logits_ptr + row * stride_logits_row + base + tcols,
                    mask=base + tcols < visible,
                    other=float("-inf"),
                )
                tm = tl.max(strip, axis=0)
                ti = tl.argmax(strip, axis=0) + base
                take = tm > best
                idx = tl.where(take, ti, idx)
                best = tl.where(take, tm, best)
        block = idx
        if (best == float("-inf")) | (k >= complete_blocks):
            block = -1
        out_cols = k * COMPRESS_RATIO + off
        val = block * COMPRESS_RATIO + off
        tl.store(out_ptr + row * stride_out_row + out_cols, val,
                 mask=out_cols < OUTPUT_WIDTH)
        if block >= 0:
            tl.store(logits_ptr + row * stride_logits_row + idx,
                     float("-inf"))


def vD_expand(logits, visible_blocks, query_positions, sequence_lengths,
              token_to_req, token_topk, compress_ratio, out):
    block_topk = token_topk // compress_ratio
    output_width = token_topk + compress_ratio - 1
    columns = logits.shape[1]
    padded_columns = triton.next_power_of_2(max(columns, 1))
    tile = min(512, padded_columns)
    _vD_topk_expand_kernel[(logits.shape[0],)](
        logits, visible_blocks, query_positions, sequence_lengths,
        token_to_req, out,
        logits.stride(0), out.stride(0),
        sequence_lengths.shape[0],
        block_topk,
        TILE=tile,
        NUM_TILES=padded_columns // tile,
        COMPRESS_RATIO=compress_ratio,
        OUTPUT_WIDTH=output_width,
        CR_PAD=triton.next_power_of_2(compress_ratio),
        num_warps=4,
    )


# ---- variant E: the shipped kernel + a debug_barrier after each
# knockout store (uniform scalar branch -- legal barrier placement);
# tests the store->load visibility hypothesis directly ----
@triton.jit
def _vE_topk_expand_kernel(
    logits_ptr, visible_blocks_ptr, query_positions_ptr,
    sequence_lengths_ptr, token_to_req_ptr, out_ptr,
    stride_logits_row, stride_out_row, num_requests,
    num_tiles, block_topk,
    TILE: tl.constexpr, COMPRESS_RATIO: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr, CR_PAD: tl.constexpr,
    WIDTH_PAD: tl.constexpr,
):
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
        tl.minimum((query_position + 1) // COMPRESS_RATIO,
                   sequence_length // COMPRESS_RATIO),
        block_topk,
    )
    expanded_count = complete_blocks * COMPRESS_RATIO
    tail_start = ((query_position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_count = (query_position + 1) - tail_start
    off = tl.arange(0, CR_PAD)
    tcols = tl.arange(0, TILE)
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
                take = tm > best
                idx = tl.where(take, ti, idx)
                best = tl.where(take, tm, best)
        block = idx
        if (best == float("-inf")) | (k >= complete_blocks):
            block = -1
        out_cols = k * COMPRESS_RATIO + off
        val = block * COMPRESS_RATIO + off
        tl.store(out_ptr + row * stride_out_row + out_cols, val,
                 mask=out_cols < OUTPUT_WIDTH)
        if block >= 0:
            tl.store(logits_ptr + row * stride_logits_row + idx,
                     float("-inf"))
            tl.debug_barrier()
    tail_cols = expanded_count + off
    tl.store(out_ptr + row * stride_out_row + tail_cols, tail_start + off,
             mask=(tail_cols >= expanded_count)
             & (tail_cols < expanded_count + tail_count)
             & (tail_cols < OUTPUT_WIDTH))
    out_all = tl.arange(0, WIDTH_PAD)
    fill_after = expanded_count + tail_count
    tl.store(out_ptr + row * stride_out_row + out_all,
             tl.full((WIDTH_PAD,), -1, dtype=tl.int32),
             mask=(out_all >= fill_after) & (out_all < OUTPUT_WIDTH))


def vE_expand(logits, visible_blocks, query_positions, sequence_lengths,
              token_to_req, token_topk, compress_ratio, out):
    block_topk = token_topk // compress_ratio
    output_width = token_topk + compress_ratio - 1
    columns = logits.shape[1]
    padded_columns = triton.next_power_of_2(max(columns, 1))
    tile = min(512, padded_columns)
    _vE_topk_expand_kernel[(logits.shape[0],)](
        logits, visible_blocks, query_positions, sequence_lengths,
        token_to_req, out,
        logits.stride(0), out.stride(0),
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


# ---- variant F: selection-split -- the rank loop + knockouts ONLY in
# the kernel (tail + fill in torch after): removes the post-loop store
# reorder face; knockouts still live in the loop, so a surviving census
# defect proves the loop itself, not the store interleave ----
@triton.jit
def _vF_topk_select_kernel(
    logits_ptr, visible_blocks_ptr, query_positions_ptr,
    sequence_lengths_ptr, token_to_req_ptr, out_ptr,
    stride_logits_row, stride_out_row, num_requests,
    num_tiles, block_topk,
    TILE: tl.constexpr, COMPRESS_RATIO: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr, CR_PAD: tl.constexpr,
):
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
        tl.minimum((query_position + 1) // COMPRESS_RATIO,
                   sequence_length // COMPRESS_RATIO),
        block_topk,
    )
    off = tl.arange(0, CR_PAD)
    tcols = tl.arange(0, TILE)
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
                take = tm > best
                idx = tl.where(take, ti, idx)
                best = tl.where(take, tm, best)
        block = idx
        if (best == float("-inf")) | (k >= complete_blocks):
            block = -1
        out_cols = k * COMPRESS_RATIO + off
        val = block * COMPRESS_RATIO + off
        tl.store(out_ptr + row * stride_out_row + out_cols, val,
                 mask=out_cols < OUTPUT_WIDTH)
        if block >= 0:
            tl.store(logits_ptr + row * stride_logits_row + idx,
                     float("-inf"))
    # r365-F: NO tail / NO fill here -- the host applies them after


def vF_expand(logits, visible_blocks, query_positions, sequence_lengths,
              token_to_req, token_topk, compress_ratio, out):
    block_topk = token_topk // compress_ratio
    output_width = token_topk + compress_ratio - 1
    columns = logits.shape[1]
    padded_columns = triton.next_power_of_2(max(columns, 1))
    tile = min(512, padded_columns)
    _vF_topk_select_kernel[(logits.shape[0],)](
        logits, visible_blocks, query_positions, sequence_lengths,
        token_to_req, out,
        logits.stride(0), out.stride(0),
        sequence_lengths.shape[0],
        padded_columns // tile,
        block_topk,
        TILE=tile,
        COMPRESS_RATIO=compress_ratio,
        OUTPUT_WIDTH=output_width,
        CR_PAD=triton.next_power_of_2(compress_ratio),
        num_warps=4,
    )
    # host-side tail overlay + fill (the reference's exact semantics,
    # applied in the reference's exact order: ranks -> tail -> fill)
    vis, qp, req, sl_row, cb, ec, ts, tc = row_ctx(
        visible_blocks, query_positions, sequence_lengths, token_to_req,
        token_topk, compress_ratio, block_topk)
    ocol = torch.arange(output_width, device=out.device).unsqueeze(0)
    ecB = ec.unsqueeze(1)
    is_tail = (ocol >= ecB) & (ocol < ecB + tc.unsqueeze(1))
    tail_val = (ts.unsqueeze(1) + (ocol - ecB)).to(torch.int32)
    filled = torch.where(is_tail, tail_val, out)
    fillmask = ocol >= (ec + tc).unsqueeze(1)
    filled = torch.where(fillmask, torch.full_like(filled, -1), filled)
    out.copy_(filled)


def main() -> int:
    print(f"R365_ENV torch={torch.__version__} "
          f"device={torch.xpu.get_device_name(0)}")
    a_ops = load_module("fixed_qsa_ops", "/fixed_ops.py")
    b_ops = load_module("static512_ops", "/static512_ops.py")

    print("R365_RUNNER_BEGIN variant-A (shipped r363 bytes)")
    # --- A: the micro-cells + sweeps (characterization) ---
    a_fail0 = FAIL
    try:
        g = torch.Generator(device="cpu").manual_seed(20261205)
        for name, rows, nreq, ttopk, forced in [
            ("edge0", 1, 1, 2048, (0, 0, 8192)),
            ("deep1", 1, 1, 2048, (8192, 16383, 8192)),
            ("deep2", 2, 2, 2048, (8192, 16383, 8192)),
        ]:
            cell_run("A", a_ops._qsa_topk_expand_xpu, name, rows, 8192,
                     nreq, ttopk, 4, g, [], forced=forced)
        # rows-sweep at bt=512 (rows enters only the grid -> one cubin)
        for rows in (64, 256, 512, 1088):
            g2 = torch.Generator(device="cpu").manual_seed(424242 + rows)
            cell_run("A", a_ops._qsa_topk_expand_xpu, f"rows{rows}", rows,
                     8192, 64, 2048, 4, g2, [])
        # block_topk-sweep at rows=1088 (bt = ttopk//4)
        for bt in (512, 128, 32):
            g3 = torch.Generator(device="cpu").manual_seed(31337 + bt)
            cell_run("A", a_ops._qsa_topk_expand_xpu, f"bt{bt}", 1088,
                     8192, 64, bt * 4, 4, g3, [])
    except Exception as exc:  # crash isolation between variants
        vfail("A", f"VARIANT CRASH: {type(exc).__name__}: {exc}")
    print(f"R365_V_A_VERDICT {'PASS' if a_fail0 == FAIL else 'FAIL'} "
          f"(micro+sweeps)")

    # --- D / E / F: the failing-geometry set + determinism ---
    for tag, launcher in (("D", vD_expand), ("E", vE_expand),
                           ("F", vF_expand)):
        before = FAIL
        print(f"R365_RUNNER_BEGIN variant-{tag}")
        variant_cells(tag, launcher)
        print(f"R365_V_{tag}_VERDICT "
              f"{'PASS' if before == FAIL else 'FAIL'}")

    # --- B: the pre-r363 static-512 kernel (LAST -- the ~3-min
    # compiles are the budget risk; timeboxed by the container) ---
    before = FAIL
    print("R365_RUNNER_BEGIN variant-B (pre-r363 static-512 bytes)")
    try:
        gb = torch.Generator(device="cpu").manual_seed(20261205)
        t0 = time.time()
        for name, rows, nreq in (("edge0", 1, 1), ("deep1", 1, 1),
                                 ("prefill1088_r1", 1088, 1)):
            forced = (0, 0, 8192) if name == "edge0" else (
                (8192, 16383, 8192) if name == "deep1" else None)
            timings: list = []
            cell_run("B", b_ops._qsa_topk_expand_xpu, name, rows, 8192,
                     nreq, 2048, 4, gb, timings, forced=forced)
            for cname, dt in timings:
                if dt >= 300:
                    vfail("B", f"COMPILE {cname}: {dt:.1f}s >= 300s budget "
                               f"(the r362 class -- minutes-long)")
                else:
                    print(f"R365_COMPILE [B] {cname} "
                          f"first_call_seconds={dt:.2f}")
        if time.time() - t0 < 480:
            cell_run("B", b_ops._qsa_topk_expand_xpu, "prefill1088", 1088,
                     8192, 64, 2048, 4, gb, [])
        else:
            print("R365_B_SKIP_N64 (timebox -- the nreq=1 class already "
                  "answered the branch)")
    except Exception as exc:  # crash isolation between variants
        vfail("B", f"VARIANT CRASH: {type(exc).__name__}: {exc}")
    print(f"R365_V_B_VERDICT {'PASS' if before == FAIL else 'FAIL'}")

    print(f"R365_PROBE_VERDICT {'GREEN' if FAIL == 0 else 'RED'} "
          f"fail_count={FAIL}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
