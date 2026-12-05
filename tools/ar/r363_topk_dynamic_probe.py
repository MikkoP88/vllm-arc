#!/usr/bin/env python3
"""r363_topk_dynamic_probe.py — the GPU oracle for the r363 runtime-rank
conversion of _qsa_topk_expand_kernel (defect 5 of the P7.4 first-serve
chain, diagnosed from the r362 leg bank at
/root/build/p74_r362_firstserve).

THE DEFECT: the r362 re-leg BOOTED (health-200, dtype=torch.bfloat16,
identity OK, every posture gate green) and then died at the FIRST REAL
GENERATION: the qwen4 indexer geometry (indexer_budget=2048,
indexer_compress_ratio=4 -> block_topk=512) turned the kernel's
static_range rank unroll into 512 argmax trees, and Triton make_ttgir
needed MULTIPLE MINUTES per specialization. The boot absorbed the first
one (no step timeout during startup); the first real request lazily
compiled a second specialization (~3 min) and blew the 60 s
sample_tokens RPC timeout -> EngineDeadError -> HTTP 500 on
/v1/completions (the jit_monitor flagged ONLY this kernel; the three
sibling QSA kernels compiled in 1-2 s and merely spiked).

THE FIX under test: the rank loop is now runtime-bounded (block_topk as
a runtime kernel arg) — the exact pattern of the already-dynamic,
proven-correct num_tiles strip loop (the W13K law applied at the rank
dimension). The first RED-free run of the r363b probe FORM/COMPILE gates
confirmed the fix's compile side: FORM_OK + every first call < 15 s
(the unroll needed minutes; evidence
/root/build/logs/r363_probe_20261205_171635).

r363c (the second run's lesson, same evidence dir, fail_count=29): the
probe's own REFERENCE was computed from the POST-CALL logits — but the
kernel documents (and the engine contract requires) that ``logits is the
per-layer select scratch and is fully rewritten by the scorer before
every call``: the knockout writes -inf INTO the input tensor in place.
The reference therefore ran topk over the POISONED buffer (every kernel
winner already -inf), and the generic-row mismatches carried exactly
that signature: kernel rank-0 = the TRUE pristine argmax, ref rank-0 =
the argmax of the buffer AFTER the rank-0 knockout = the second best.
The certain fix: the reference reads a PRISTINE CLONE taken BEFORE the
kernel call.  Two signals of that RED run were NOT poisoned-ref-
explainable and are now INSTRUMENTED, not assumed away:
prefill1088/prefill1088_r1 flagged row 0 mismatching with IDENTICAL
first-16 prints (a forced cb=0 row whose tail+fill semantics admit no
divergence), and the DETERMINISM gate (kernel-vs-kernel, no reference
involved) failed on prefill1088 alone.  This build adds:
  - SENTINEL-initialized out (-31337): a surviving sentinel is a lane
    the kernel never wrote (dropped-store proof), and it kills the
    allocator-reuse false-equal where a re-run's torch.empty inherits
    the previous run's output bytes;
  - a GUARD row after the out slice (-31338 must survive): catches
    column stores past OUTPUT_WIDTH;
  - a KNOCKOUT CENSUS: the -inf count in the post-call logits must
    equal sum over rows of min(complete_blocks, visible) — the store
    side of the probe17 hazard, measured independently of the
    reference;
  - DIFF-DETAIL prints: per mismatch, the differing columns with both
    values (rank = col // compress_ratio: a rank-0 disagreement is an
    argmax defect, later-rank disagreement is knockout ordering);
  - a fresh-input A/B on the prefill1088 geometry: the kernel must read
    live inputs (two input sets -> two outputs), never a stale result.

Run (throwaway GPU container from the p74b image, W14 STOPPED — it owns
all device memory; the runner restores it via the r262 CLEAN recipe):
  docker run --rm --privileged --device /dev/dri -v /dev/dri:/dev/dri \
    --entrypoint /bin/bash \
    -v /root/build/qwen4_qsa_ops_fixed.py:/fixed_ops.py:ro \
    -v /root/build/r363_topk_dynamic_probe.py:/probe.py:ro \
    vllm-arc:v0.30.0-b70-p74b -c '/opt/venv/bin/python3 /probe.py'
"""
import importlib.util
import inspect
import time

import torch

# ---- load the REAL shipped tree bytes (never a copy: no drift) ----
_spec = importlib.util.spec_from_file_location("fixed_qsa_ops", "/fixed_ops.py")
ops = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ops)

DEV = torch.device("xpu")
INT32 = torch.int32
SENT = -31337   # unwritten-lane sentinel in out
GUARD = -31338  # the guard row that must survive after the out slice
FAIL = 0


def fail(msg: str) -> None:
    global FAIL
    FAIL += 1
    print("R363_FAIL", msg, flush=True)


def row_ctx(visible_blocks, query_positions, sequence_lengths,
            token_to_req, token_topk, compress_ratio, block_topk):
    """The per-row selection context shared by the reference and the
    knockout census (mirrors the kernel's own derivation exactly)."""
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


# ---- the pure-torch reference (the replaced chain's semantics, exact
# store order: rank writes -> tail overlay -> the -1 fill) ----
def reference(logits, visible_blocks, query_positions, sequence_lengths,
              token_to_req, token_topk, compress_ratio):
    rows = logits.shape[0]
    block_topk = token_topk // compress_ratio
    output_width = token_topk + compress_ratio - 1
    vis, qp, req, sl_row, cb, ec, ts, tc = row_ctx(
        visible_blocks, query_positions, sequence_lengths, token_to_req,
        token_topk, compress_ratio, block_topk)

    # rank selection: topk over the visible-masked row (entries at
    # index >= visible read as -inf, exactly the kernel's masked load)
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
        rows, block_topk * compress_ratio)  # cols [0, token_topk)
    out = torch.full((rows, output_width), -1, dtype=INT32,
                     device=logits.device)
    out[:, :block_topk * compress_ratio] = rankvals.to(INT32)
    # tail overlay at [ec, ec + tc) (value = ts + (c - ec)), on the full
    # column axis -- the store ORDER matters: ranks, then tail, then fill
    ocol = torch.arange(output_width, device=logits.device).unsqueeze(0)
    ecB = ec.unsqueeze(1)
    is_tail = (ocol >= ecB) & (ocol < ecB + tc.unsqueeze(1))
    tail_val = (ts.unsqueeze(1) + (ocol - ecB)).to(torch.int32)
    out = torch.where(is_tail, tail_val, out)
    # the -1 fill for every column >= ec + tc (overwrites rank junk)
    out = torch.where(ocol >= ecB + tc.unsqueeze(1),
                      torch.full_like(out, -1), out)
    return out


def diff_cols(ko, ro, limit=12):
    """The first differing columns with both values, plus the total."""
    dif = (ko != ro).nonzero().flatten()
    cols = dif[:limit].tolist()
    triples = [(int(c), int(ko[c]), int(ro[c])) for c in cols]
    return triples, int(dif.numel())


def cell_run(name, rows, columns, nreq, ttopk, cr, g, seed, timings,
             idx_dtype=torch.int32):
    """Build one cell, run the kernel, and prove it: bit-exact vs the
    pristine-clone reference, full store coverage (no sentinel), no
    writes past OUTPUT_WIDTH (guard row), knockout census exact."""
    logits = (torch.rand(rows, columns, generator=g) * 8 - 4).to(
        torch.float32).to(DEV)
    # visible blocks per row: random + the edges (0, 1, all-visible)
    vis = torch.randint(0, columns + 1, (rows,), generator=g,
                        dtype=idx_dtype).to(DEV)
    if rows >= 3:
        vis[0] = 0
        vis[1] = 1
        vis[2] = columns
    qpos = torch.randint(0, 4096 * cr, (rows,), generator=g,
                         dtype=idx_dtype).to(DEV)
    if rows >= 2:
        qpos[0] = 0
    sl = torch.randint(0, 8192, (nreq,), generator=g,
                       dtype=idx_dtype).to(DEV)
    sl[0] = 0
    t2r = torch.randint(0, nreq, (rows,), generator=g,
                        dtype=idx_dtype).to(DEV)
    if rows >= 2:
        t2r[-1] = -1          # the padding-row path (masked load -> 0)
        t2r[-2] = nreq + 5    # the out-of-range clamp path

    pristine = logits.clone()   # BEFORE the call: the kernel poisons
    width = ttopk + cr - 1
    out_big = torch.full((rows + 1, width), GUARD, dtype=INT32, device=DEV)
    out = out_big[:rows]
    out.fill_(SENT)

    t0 = time.time()
    ops._qsa_topk_expand_xpu(logits, vis, qpos, sl, t2r, ttopk, cr, out)
    torch.xpu.synchronize()
    dt = time.time() - t0
    timings.append((name, nreq, dt))

    # knockout census: the kernel knocks out exactly one column per
    # VALID rank (block >= 0 <=> k < complete_blocks AND a real argmax
    # survived, i.e. k < visible) -> the -inf count must equal
    # sum(min(cb, visible)) -- the probe17 store-side hazard measured
    # independently of the reference
    cvis, cqp, creq, csl, ccb, cec, cts, ctc = row_ctx(
        vis, qpos, sl, t2r, ttopk, cr, ttopk // cr)
    expected = int(torch.minimum(ccb, cvis).clamp(min=0).sum().item())
    poison = int((logits == float("-inf")).sum().item())
    if poison == expected:
        print(f"R363_KNOCKOUT_OK {name} knocked={poison}/{expected}")
    else:
        fail(f"KNOCKOUT: {name} post-call -inf count {poison} != expected "
             f"{expected} -- knockout stores dropped or duplicated")

    # guard row: nothing may have been written past OUTPUT_WIDTH
    if not bool(out_big[rows].eq(GUARD).all().item()):
        bad = (out_big[rows] != GUARD).nonzero()[0].item()
        fail(f"GUARD: {name} wrote past OUTPUT_WIDTH at guard col {bad} "
             f"(value {int(out_big[rows][bad])})")

    # unwritten lanes: the sentinel must be fully overwritten
    unwritten = int((out == SENT).sum().item())
    if unwritten:
        first = (out == SENT).nonzero()[0].tolist()
        fail(f"UNWRITTEN: {name} left {unwritten} sentinel lanes "
             f"(first at row={first[0]} col={first[1]}) -- dropped stores")

    ref = reference(pristine, vis, qpos, sl, t2r, ttopk, cr)
    if not torch.equal(out, ref):
        badrows = (out != ref).any(dim=1).nonzero()
        bad = int(badrows[0].item())
        triples, ndiff = diff_cols(out[bad], ref[bad])
        print(f"R363_CELL {name} MISMATCH row={bad} seed={seed} "
              f"bad_rows={badrows.shape[0]} diff_cols={ndiff} first={triples}")
        print(f"R363_CTX {name} row={bad} vis={int(cvis[bad])} "
              f"qp={int(cqp[bad])} req={int(creq[bad])} "
              f"sl={int(csl[bad])} cb={int(ccb[bad])} ec={int(cec[bad])} "
              f"tc={int(ctc[bad])} (rank=col//{cr}: rank0 disagree = "
              f"argmax defect, later ranks = knockout ordering)")
        print("  kernel:", out[bad][:16].tolist())
        print("  ref   :", ref[bad][:16].tolist())
        fail(f"cell {name} seed {seed} not bit-exact vs pristine reference")
    else:
        print(f"R363_CELL {name} OK rows={rows} cols={columns} nreq={nreq} "
              f"ttopk={ttopk} cr={cr} seconds={dt:.2f} unwritten={unwritten}")
    return out.clone()


def run_grid(seed: int, timings: list) -> dict:
    """One pass over the cell grid; returns {cellname: out}."""
    results = {}
    # cell grid: (rows, columns, nreq, token_topk, compress_ratio)
    # — the qwen4 serve geometry (budget 2048 / compress 4 -> 512 ranks),
    #   the r362 request-time lazy keys (nreq=1), the boot shapes
    #   (rows=1088, nreq=64), a non-pow2 columns path, a qwen38-shape
    #   cross-lane guard (block_topk 16), and an int64 smoke cell.
    cells = [
        ("decode1",        1, 8192, 1,  2048, 4),
        ("decode1_nreq64", 1, 8192, 64, 2048, 4),
        ("prefill1088",    1088, 8192, 64, 2048, 4),
        ("prefill1088_r1", 1088, 8192, 1, 2048, 4),
        ("mid5",           5, 4096, 3, 2048, 4),
        ("nonpow2",        7, 8320, 2, 2048, 4),
        ("qwen38shape",    9, 8192, 4, 2048, 128),
        ("narrow",         3, 512, 2,   128, 4),
    ]
    g = torch.Generator(device="cpu").manual_seed(seed)
    for name, rows, columns, nreq, ttopk, cr in cells:
        results[name] = cell_run(name, rows, columns, nreq, ttopk, cr,
                                 g, seed, timings)
    # int64 smoke cell (a different pointer specialization class)
    name, rows, columns, nreq, ttopk, cr = "int64", 4, 8192, 2, 2048, 4
    results[name] = cell_run(name, rows, columns, nreq, ttopk, cr,
                             g, seed, timings, idx_dtype=torch.int64)
    return results


def ab_cell() -> None:
    """Fresh-input A/B on the anomalous prefill geometry: the kernel
    must read live inputs (each set bit-exact vs its own pristine
    reference), and two different input sets must produce different
    outputs (never a stale/cached result)."""
    outs = []
    for tag, seed in (("A", 12345), ("B", 54321)):
        g = torch.Generator(device="cpu").manual_seed(seed)
        outs.append(cell_run(f"ab_{tag}", 1088, 8192, 64, 2048, 4,
                             g, seed, []))
    if torch.equal(outs[0], outs[1]):
        fail("AB: two DIFFERENT input sets produced identical outputs "
             "-- the kernel is not reading live inputs")
    else:
        print("R363_AB_OK (fresh inputs read live; outputs differ as "
              "they must)")


def main() -> int:
    print("R363 probe start: fixed module loaded from", _spec.origin)
    # 1. FORM gate: the loaded (shipped) bytes must carry the dynamic
    #    rank loop and no static_range CALL (the r363 form).  Keyed on
    #    the actual call forms, NOT the bare token: the kernel's own
    #    docstring legitimately cites ``tl.static_range`` when telling
    #    the W13K law (the r363b lesson -- a bare-token gate self-fires
    #    on the law text).
    src = inspect.getsource(ops._qsa_topk_expand_kernel.fn)
    if ("tl.static_range(0, BLOCK_TOPK)" not in src
            and "for k in range(0, block_topk)" in src):
        print("R363_FORM_OK (runtime rank loop, no static_range call)")
    else:
        fail("FORM: the loaded kernel is not the r363 dynamic-rank form "
             "-- wrong file mounted?")
        print("R363_PROBE_VERDICT RED (form)")
        return 1

    # 2. BIT-EXACT oracle vs the PRISTINE-CLONE reference (r363c: the
    #    kernel poisons its input scratch in place by contract -- a
    #    post-call reference would topk the poisoned buffer), 4. COMPILE
    #    COST, over the grid
    timings: list = []
    first = run_grid(seed=20261205, timings=timings)
    for name, nreq, dt in timings:
        if dt >= 60:
            fail(f"COMPILE: first call for {name} (nreq={nreq}) took "
                 f"{dt:.1f}s >= 60s -- the RPC-step budget")
        else:
            print(f"R363_COMPILE {name} nreq={nreq} first_call_seconds={dt:.2f}")
    if not timings or max(t[2] for t in timings) < 60:
        print(f"R363_COMPILE_OK max_first_call="
              f"{max(t[2] for t in timings):.2f}s (<60s budget)")

    # 3. DETERMINISM: re-runs on the SAME inputs (same seed) must
    #    reproduce the first pass byte-identically (the probe17
    #    miscompile class = run-to-run nondeterministic selections;
    #    sentinel init kills the allocator-reuse false-equal); extra
    #    seeds are additional BIT-EXACT oracle passes
    for seed in (20261205, 7, 99):
        again = run_grid(seed=seed, timings=[])
        if seed == 20261205:
            for name, prev in first.items():
                if not torch.equal(prev, again[name]):
                    badrows = (prev != again[name]).any(dim=1).nonzero()
                    bad = int(badrows[0].item())
                    triples, ndiff = diff_cols(prev[bad], again[name][bad])
                    print(f"R363_DET_DIFF {name} bad_row={bad} "
                          f"bad_rows={badrows.shape[0]} diff_cols={ndiff} "
                          f"run1_vs_run2={triples}")
                    fail(f"DETERMINISM: cell {name} differs on re-run "
                         f"(same inputs) -- nondeterministic selections")
    if FAIL == 0:
        print("R363_DETERMINISM_OK (same-input re-run byte-identical)")

    # 5. the fresh-input A/B canary on the anomalous geometry
    ab_cell()

    # multi-seed bit-exactness is asserted INSIDE cell_run per pass
    if FAIL == 0:
        print("R363_ORACLE_OK (all cells bit-exact vs the pristine-clone "
              "torch.topk reference, 3 seeds + A/B)")
        print("R363_PROBE_VERDICT GREEN")
        return 0
    print(f"R363_PROBE_VERDICT RED fail_count={FAIL}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
