#!/usr/bin/env python3
"""r363_topk_dynamic_probe.py — the GPU oracle for the r363 runtime-rank
conversion of _qsa_topk_expand_kernel (defect 5 of the P7.4 first-serve
chain, diagnosed from the r362 leg bank at
/root/build/p74_r362_firstserve).

THE DEFECT: the r362 re-leg BOOTED (health-200, dtype=torch.bfloat16,
identity OK, every posture gate green) and then died at the FIRST REAL
GENERATION: the qwen4 indexer geometry (indexer_budget=2048,
indexer_compress_ratio=4 -> block_topk=512) turned the kernel's
tl.static_range(0, BLOCK_TOPK) unroll into 512 argmax trees, and Triton
make_ttgir needed MULTIPLE MINUTES per specialization. The boot absorbed
the first one (no step timeout during startup); the first real request
lazily compiled a second specialization (~3 min) and blew the 60 s
sample_tokens RPC timeout -> EngineDeadError -> HTTP 500 on
/v1/completions (the jit_monitor flagged ONLY this kernel; the three
sibling QSA kernels compiled in 1-2 s and merely spiked).

THE FIX under test: the rank loop is now runtime-bounded (block_topk as
a runtime kernel arg, `for k in range(0, block_topk)`) — the exact
pattern of the already-dynamic, proven-correct num_tiles strip loop (the
W13K law applied at the rank dimension). Expected: one argmax body,
seconds-fast compiles for EVERY specialization, so any lazy request-time
compile is a tolerable one-off spike like its siblings.

THE ORACLE (the W13I drop-in law, re-proven on the qwen4 shapes): this
probe loads the REAL SHIPPED TREE BYTES (the fixed ops/qsa.py, mounted
at /fixed_ops.py — never a copy, no drift) and asserts, per cell:
  1. FORM          the kernel source carries the dynamic rank loop and
                   no static_range CALL (keyed on the call forms -- the
                   docstring legitimately cites the token when telling
                   the W13K law, the r363b lesson);
  2. BIT-EXACT     the fused kernel output == a pure-torch topk
                   reference (masked_fill -> torch.topk -> expand/tail/
                   fill with the kernel's exact store order: ranks,
                   then tail overlay, then the -1 fill);
  3. DETERMINISM   the whole grid re-run must reproduce byte-identical
                   outputs (the probe17 miscompile class manifested as
                   run-to-run nondeterministic selections);
  4. COMPILE COST  every FIRST call per specialization (nreq=1 is the
                   key the r362 request lazily compiled) must finish in
                   < 60 s — the RPC-step budget the minutes-long unroll
                   blew.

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
FAIL = 0


def fail(msg: str) -> None:
    global FAIL
    FAIL += 1
    print("R363_FAIL", msg, flush=True)


# ---- the pure-torch reference (the replaced chain's semantics, exact
# store order: rank writes -> tail overlay -> the -1 fill) ----
def reference(logits, visible_blocks, query_positions, sequence_lengths,
              token_to_req, token_topk, compress_ratio):
    rows = logits.shape[0]
    block_topk = token_topk // compress_ratio
    output_width = token_topk + compress_ratio - 1
    nreq = sequence_lengths.shape[0]

    vis = visible_blocks.to(torch.int64)
    qp = query_positions.to(torch.int64)
    req = token_to_req.to(torch.int64)
    safe_req = req.clamp(0, max(nreq - 1, 0))
    sl = torch.where((req >= 0) & (req < nreq),
                     sequence_lengths.to(torch.int64)[safe_req],
                     torch.zeros_like(qp))
    cb = torch.minimum(torch.minimum((qp + 1) // compress_ratio,
                                     sl // compress_ratio),
                       torch.tensor(block_topk, device=logits.device))
    cb = cb.clamp(min=0)
    ec = cb * compress_ratio
    ts = ((qp + 1) // compress_ratio) * compress_ratio
    tc = (qp + 1) - ts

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
    out = torch.full((rows, output_width), -1, dtype=INT32, device=logits.device)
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
        ("mid5",           5, 4096, 3,  2048, 4),
        ("nonpow2",        7, 8320, 2,  2048, 4),
        ("qwen38shape",    9, 8192, 4,  2048, 128),
        ("narrow",         3, 512, 2,   128, 4),
    ]
    g = torch.Generator(device="cpu").manual_seed(seed)
    for name, rows, columns, nreq, ttopk, cr in cells:
        logits = (torch.rand(rows, columns, generator=g) * 8 - 4).to(
            torch.float32).to(DEV)
        # visible blocks per row: random + the edges (0, 1, all-visible)
        vis = torch.randint(0, columns + 1, (rows,), generator=g,
                            dtype=torch.int32).to(DEV)
        if rows >= 3:
            vis[0] = 0
            vis[1] = 1
            vis[2] = columns
        qpos = torch.randint(0, 4096 * cr, (rows,), generator=g,
                             dtype=torch.int32).to(DEV)
        if rows >= 2:
            qpos[0] = 0
        sl = torch.randint(0, 8192, (nreq,), generator=g,
                           dtype=torch.int32).to(DEV)
        sl[0] = 0
        t2r = torch.randint(0, nreq, (rows,), generator=g,
                            dtype=torch.int32).to(DEV)
        if rows >= 2:
            t2r[-1] = -1          # the padding-row path (masked load -> 0)
            t2r[-2] = nreq + 5   # the out-of-range clamp path
        out = torch.empty((rows, ttopk + cr - 1), dtype=INT32, device=DEV)
        t0 = time.time()
        ops._qsa_topk_expand_xpu(logits, vis, qpos, sl, t2r, ttopk, cr, out)
        torch.xpu.synchronize()
        dt = time.time() - t0
        timings.append((name, nreq, dt))
        ref = reference(logits, vis, qpos, sl, t2r, ttopk, cr)
        if not torch.equal(out, ref):
            bad = (out != ref).any(dim=1).nonzero()[0].item()
            print(f"R363_CELL {name} MISMATCH row={bad} seed={seed}")
            print("  kernel:", out[bad][:16].tolist())
            print("  ref   :", ref[bad][:16].tolist())
            fail(f"cell {name} seed {seed} not bit-exact vs reference")
        else:
            print(f"R363_CELL {name} OK rows={rows} cols={columns} "
                  f"nreq={nreq} ttopk={ttopk} cr={cr} seconds={dt:.2f}")
        results[name] = out.clone()
    # int64 smoke cell (a different pointer specialization class)
    name, rows, columns, nreq, ttopk, cr = "int64", 4, 8192, 2, 2048, 4
    logits = (torch.rand(rows, columns, generator=g) * 8 - 4).to(
        torch.float32).to(DEV)
    vis = torch.randint(1, columns + 1, (rows,), generator=g,
                        dtype=torch.int64).to(DEV)
    qpos = torch.randint(0, 4096 * cr, (rows,), generator=g,
                         dtype=torch.int64).to(DEV)
    sl = torch.randint(0, 8192, (nreq,), generator=g,
                       dtype=torch.int64).to(DEV)
    t2r = torch.randint(0, nreq, (rows,), generator=g,
                        dtype=torch.int64).to(DEV)
    out = torch.empty((rows, ttopk + cr - 1), dtype=INT32, device=DEV)
    t0 = time.time()
    ops._qsa_topk_expand_xpu(logits, vis, qpos, sl, t2r, ttopk, cr, out)
    torch.xpu.synchronize()
    timings.append((name, nreq, time.time() - t0))
    ref = reference(logits, vis, qpos, sl, t2r, ttopk, cr)
    if torch.equal(out, ref):
        print(f"R363_CELL {name} OK seconds={timings[-1][2]:.2f}")
    else:
        fail(f"cell {name} not bit-exact vs reference")
    results[name] = out.clone()
    return results


def main() -> int:
    print("R362B probe start: fixed module loaded from", _spec.origin)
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

    # 2. BIT-EXACT oracle + 4. COMPILE COST, over the grid, multi-seed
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
    #    miscompile class = run-to-run nondeterministic selections);
    #    extra seeds are additional BIT-EXACT oracle passes
    for seed in (20261205, 7, 99):
        again = run_grid(seed=seed, timings=[])
        if seed == 20261205:
            for name, prev in first.items():
                if not torch.equal(prev, again[name]):
                    fail(f"DETERMINISM: cell {name} differs on re-run "
                         f"(same inputs) -- nondeterministic selections")
    if FAIL == 0:
        print("R363_DETERMINISM_OK (same-input re-run byte-identical)")

    # multi-seed bit-exactness is asserted INSIDE run_grid per pass
    if FAIL == 0:
        print("R363_ORACLE_OK (all cells bit-exact vs torch.topk reference, 3 seeds)")
        print("R363_PROBE_VERDICT GREEN")
        return 0
    print(f"R363_PROBE_VERDICT RED fail_count={FAIL}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
