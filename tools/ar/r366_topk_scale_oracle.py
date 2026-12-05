# r366_topk_scale_oracle.py -- the r366 fused-kernel fix oracle (the
# fused-kernel rung of the P7.4 chain).  The r365 differential probe
# (/root/build/logs/r365_probe_20261205_220416) convicted the shipped
# kernel on TWO scale defects, both OLDER than the r363 dynamic-rank
# conversion (the pre-r363 static-512 baseline failed the same cells):
#   (a) the knockout store was not reliably observed by the next rank's
#       strip load (census short at every rows>=64-class cell; variant E
#       -- a debug_barrier after the knockout store -- made the census
#       EXACT at every cell and scale);
#   (b) the invalid-rank "-1 block marker" stores relied on the -1 fill
#       overwriting them and lost the store-order race at scale (the
#       -4/-3/-2 junk in the fill region).
# The r366 tree fix restructures the rank axis into three DISJOINT out
# regions (selected / exhausted-marker / skipped-and-covered-by-tail+fill)
# and adds the E-variant barrier.  This oracle loads the SHIPPED r366
# tree bytes and re-proves the W13I drop-in law at prefill grid scale.
#
# Capture points (one per failure mode, all before the verdict -- the
# end-to-end telemetry directive):
#   FORM   -- the r366 signature byte-forms in the loaded source (the
#             three-region out-store guard + the barrier; the OLD
#             unguarded marker-store form absent).  Indentation-anchored
#             call forms, never bare tokens (the r363b law -- the
#             docstring legitimately names both).
#   ENV    -- torch + device identity.
#   LAUNCH -- per-cell try/except: a compile error banks as its own
#             R366_FAIL and the window survives.
#   CENSUS -- post-call -inf count == sum(min(cb, vis)) over rows,
#             reference-independent (defect 6a regression).
#   GUARD  -- a -31338 row after the out slice must survive (column
#             stores past OUTPUT_WIDTH).
#   SENTINEL -- out prefilled -31337; a surviving sentinel is a lane the
#             kernel never wrote (the D-variant class AND any wrong
#             exhaustion-skip -- defect 6b).
#   ORACLE -- bit-exact vs the pristine-clone torch.topk reference
#             (the kernel poisons its input scratch in place -- the
#             r363c pristine-clone law), with the r366b TIE TRIAGE on
#             mismatch: a differing lane whose kernel/ref blocks carry
#             BIT-EQUAL pristine scores is a benign tie-order
#             divergence (the device topk's small-k sort network
#             sometimes orders tied pairs higher-index-first; the
#             kernel's scan is always lowest-index-first; the selection
#             is set-equal either way) -- anything else is a hard
#             failure.  R366_TIE_CENSUS prints each cell's in-window
#             tie-pair count for the record.
#   DET    -- SAME-INPUT re-runs byte-identical: the re-run launches on
#             a fresh clone of the PRISTINE buffer (the kernel's own
#             in-place knockout would otherwise feed the re-run a
#             poisoned input).  The r365 probe's det leg compared two
#             DIFFERENT seeds' outputs and "flagged" three different
#             kernel binaries with byte-identical diff tuples -- a
#             probe artifact, never kernel behavior; this leg is the
#             corrected form.
#   FRESH  -- two different input sets produce different outputs (the
#             kernel reads live inputs, never a stale/cached result).
#   COMPILE-- first call per cell < 60 s (the r362 minutes-long class
#             must stay closed).
# Cell grid: micro/edge (edge0, deep1, deep2, qwen38shape, mid5,
# nonpow2, int64), prefill1088_r1, prefill1088, the rows-sweep
# 64/256/512/1088 (bt512), the bt-sweep 512/128/32/16 at rows=1088
# (bt16 = the qwen38 certified lane at prefill rows -- the exposure gap
# the r365 sweep left open), forced EXHAUSTION cells (vis tiny, cb large
# -- the marker-keeping path below the fill line), and same-input det
# re-runs on the big cells.
#
# Usage (the rig runner mounts the shipped bytes at /r366_ops.py and
# this file at /probe.py):
#   docker run --rm --privileged --device /dev/dri -v /dev/dri:/dev/dri \
#     --entrypoint /bin/bash \
#     -v /root/build/qwen4_qsa_ops_r366.py:/r366_ops.py:ro \
#     -v <this file>:/probe.py:ro \
#     vllm-arc:v0.30.0-b70-p74b -c 'timeout 870 /opt/venv/bin/python3 /probe.py'

import importlib.util
import time

import torch

DEV = "xpu"
INT32 = torch.int32
SENT = -31337   # unwritten-lane sentinel
GUARD = -31338  # the row after the out slice
FAIL = 0
TIE_ROWS = 0    # rows classified benign tie-order divergence (r366b)


def fail(msg):
    global FAIL
    FAIL += 1
    print(f"R366_FAIL {msg}")


def load_module(tag, path):
    spec = importlib.util.spec_from_file_location(tag, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    print(f"R366_LOAD {tag} <- {path}")
    return mod


def form_gate(path):
    """The r366 signature byte-forms in the shipped source (indentation-
    anchored call forms -- the r363b law; the docstring legitimately
    names the barrier, so bare tokens are never the key)."""
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    ok = True
    # the three-region out-store guard (8-space if, 12-space body)
    if "        if (block >= 0) | (k < complete_blocks):" not in src:
        fail("FORM: the r366 out-store guard "
             "'(block >= 0) | (k < complete_blocks)' absent")
        ok = False
    else:
        print("R366_FORM_OK out-store guard present")
    # the knockout-visibility barrier (12-space call form only)
    nbar = src.count("            tl.debug_barrier()")
    if nbar < 1:
        fail("FORM: the 12-space 'tl.debug_barrier()' call form absent")
        ok = False
    else:
        print(f"R366_FORM_OK barrier call x{nbar}")
    # the OLD unguarded marker-store form must be GONE (HEAD r363 bytes:
    # 'block = -1' then out_cols at the loop level with no guard between)
    if ("            block = -1\n        out_cols = k * COMPRESS_RATIO"
            in src):
        fail("FORM: the OLD unguarded out-store form still present")
        ok = False
    else:
        print("R366_FORM_OK old unguarded out-store form absent")
    return ok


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
    its input scratch in place -- the r363c lesson).  valid = ranks < cb
    AND ranks < vis: the EXHAUSTED ranks (k < cb but k >= vis) are the
    reference's own invalid class -- their -1 block markers are FINAL
    bytes below the tail/fill line, which is why the r366 kernel keeps
    (never skips) the exhausted-rank marker store."""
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


def build_inputs(rows, columns, nreq, ttopk, cr, g,
                 idx_dtype=torch.int32, forced=None):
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
    return logits, vis, qpos, sl, t2r


def check_pass(name, out, out_big, logits, pristine, vis, qpos, sl, t2r,
               ttopk, cr):
    """The post-call capture set: census, guard, sentinel, oracle."""
    cvis, cqp, creq, csl, ccb, cec, cts, ctc = row_ctx(
        vis, qpos, sl, t2r, ttopk, cr, ttopk // cr)
    expected = int(torch.minimum(ccb, cvis).clamp(min=0).sum().item())
    poison = int((logits == float("-inf")).sum().item())
    if poison != expected:
        fail(f"KNOCKOUT {name}: -inf count {poison} != {expected} "
             f"(defect 6a regression)")
    else:
        print(f"R366_KNOCKOUT_OK {name} {poison}/{expected}")
    # the in-window tie census (context for the triage below): adjacent
    # bit-equal pairs in the top-bt windows of the masked pristine rows
    # (order-independent -- equal values sit adjacent under any order)
    masked = pristine.clone()
    colidx = torch.arange(pristine.shape[1],
                          device=pristine.device).unsqueeze(0)
    masked[colidx >= cvis.unsqueeze(1)] = float("-inf")
    kk = min(ttopk // cr, pristine.shape[1])
    tvals = torch.topk(masked, kk, dim=1).values
    npairs = int((tvals[:, :-1] == tvals[:, 1:]).sum().item())
    print(f"R366_TIE_CENSUS {name} in_window_pairs={npairs}")
    if not bool(out_big[-1].eq(GUARD).all().item()):
        bad = (out_big[-1] != GUARD).nonzero()[0].item()
        fail(f"GUARD {name}: wrote past OUTPUT_WIDTH at {bad}")
    unwritten = int((out == SENT).sum().item())
    if unwritten:
        first = (out == SENT).nonzero()[0].tolist()
        fail(f"UNWRITTEN {name}: {unwritten} sentinel lanes at "
             f"row={first[0]} col={first[1]} (an exhaustion-lane skip "
             f"would land exactly here -- defect 6b)")
    ref = reference(pristine, vis, qpos, sl, t2r, ttopk, cr)
    ok = torch.equal(out, ref)
    if not ok:
        # TIE TRIAGE (r366b): torch.rand draws ~2 bit-equal collision
        # pairs per 8192-column row (24-bit mantissa), and when a tied
        # pair lands inside the top-K window the device torch.topk's
        # small-k sort network can order it HIGHER-index-first (measured
        # r366 run 1: bt128 row 172 cols 3645/6466 both
        # 3.940089225769043, bt16 row 1002 cols 1535/4389 both
        # 3.999725818634033) while the kernel's deterministic scan is
        # always lowest-index-first -- and at k=512 the device topk
        # orders every tie lowest-index-first too (64+83 in-window
        # pairs at bt512/prefill1088, zero divergences), so the
        # production qwen4 geometry is fully bit-exact.  A mismatch is
        # a BENIGN tie-order divergence iff every differing lane's
        # kernel block and the ref's block AT THE SAME LANE carry
        # BIT-EQUAL pristine scores (set-equal selection, element-wise
        # bit-equal value sequence -- only the tied pair's order
        # differs, unobservable downstream where the consumer gathers
        # the selected block set); anything else is a hard failure.
        pr = pristine
        badrows = (out != ref).any(dim=1).nonzero().flatten().tolist()
        tie_rows, hard_rows = [], []
        for r in badrows:
            difcols = (out[r] != ref[r]).nonzero().flatten().tolist()
            all_tie = True
            for c in difcols:
                kv = int(out[r, c])
                rv = int(ref[r, c])
                bk, br = kv // cr, rv // cr
                if (kv < 0 or rv < 0 or bk >= pr.shape[1]
                        or br >= pr.shape[1]
                        or not bool(pr[r, bk] == pr[r, br])):
                    all_tie = False
                    break
            (tie_rows if all_tie else hard_rows).append(r)
        if hard_rows:
            bad = hard_rows[0]
            triples, ndiff = diff_cols(out[bad], ref[bad])
            print(f"R366_MISMATCH {name} bad_rows={len(badrows)} "
                  f"hard_rows={len(hard_rows)} diff_cols={ndiff} "
                  f"first={triples}")
            print(f"R366_CTX {name} row={bad} vis={int(cvis[bad])} "
                  f"qp={int(cqp[bad])} cb={int(ccb[bad])} "
                  f"ec={int(cec[bad])} tc={int(ctc[bad])}")
            fail(f"ORACLE {name}: {len(hard_rows)} rows fail the tie "
                 f"triage -- a real selection defect, not a tie-order "
                 f"divergence")
        else:
            global TIE_ROWS
            TIE_ROWS += len(tie_rows)
            print(f"R366_TIE_BENIGN {name} tie_rows={len(tie_rows)} "
                  f"(every differing lane's kernel/ref blocks carry "
                  f"bit-equal pristine scores -- set-equal, "
                  f"value-sequence-equal, order-of-tied-pair only)")
    else:
        print(f"R366_CELL_OK {name}")
    return ok


def cell_run(launcher, name, rows, columns, nreq, ttopk, cr, g,
             idx_dtype=torch.int32, forced=None, det=False):
    """One cell: build, run, and prove -- bit-exact vs the pristine
    reference, knockout census, sentinel coverage, guard row; the
    same-input determinism leg re-runs on a fresh pristine clone."""
    logits, vis, qpos, sl, t2r = build_inputs(
        rows, columns, nreq, ttopk, cr, g, idx_dtype, forced)
    pristine = logits.clone()
    width = ttopk + cr - 1
    out_big = torch.full((rows + 1, width), GUARD, dtype=INT32, device=DEV)
    out = out_big[:rows]
    out.fill_(SENT)

    t0 = time.time()
    try:
        launcher(logits, vis, qpos, sl, t2r, ttopk, cr, out)
        torch.xpu.synchronize()
    except Exception as exc:  # a compile error banks as its own evidence
        fail(f"LAUNCH {name}: {type(exc).__name__}: {exc}")
        return None
    dt = time.time() - t0
    if dt >= 60:
        fail(f"COMPILE {name}: first call {dt:.1f}s >= 60s budget "
             f"(the r362 class)")
    else:
        print(f"R366_COMPILE {name} first_call_seconds={dt:.2f}")
    check_pass(name, out, out_big, logits, pristine, vis, qpos, sl, t2r,
               ttopk, cr)
    if det:
        # SAME-INPUT re-run: a fresh clone of the PRISTINE buffer (the
        # kernel poisons logits in place -- re-running on the post-call
        # buffer would feed it its own knockouts, and the r365 det leg
        # compared two different seeds, which is the artifact this leg
        # corrects)
        logits2 = pristine.clone()
        out_big2 = torch.full((rows + 1, width), GUARD, dtype=INT32,
                              device=DEV)
        out2 = out_big2[:rows]
        out2.fill_(SENT)
        try:
            launcher(logits2, vis, qpos, sl, t2r, ttopk, cr, out2)
            torch.xpu.synchronize()
        except Exception as exc:
            fail(f"LAUNCH {name} (det re-run): {type(exc).__name__}: {exc}")
            return None
        if torch.equal(out, out2):
            print(f"R366_DET_OK {name} (same-input re-run byte-identical)")
        else:
            badrows = (out != out2).any(dim=1).nonzero()
            bad = int(badrows[0].item())
            triples, ndiff = diff_cols(out[bad], out2[bad])
            print(f"R366_DET_DIFF {name} bad_row={bad} diff_cols={ndiff} "
                  f"{triples}")
            fail(f"DETERMINISM {name}: same-input re-run differs")
        check_pass(f"{name} (det re-run)", out2, out_big2, logits2,
                   pristine, vis, qpos, sl, t2r, ttopk, cr)
    return out.clone()


def main() -> int:
    print(f"R366_ENV torch={torch.__version__} "
          f"device={torch.xpu.get_device_name(0)}")
    form_gate("/r366_ops.py")
    ops = load_module("r366_qsa_ops", "/r366_ops.py")
    launcher = ops._qsa_topk_expand_xpu

    # ---- micro/edge cells (the r363-proven set -- regression guard) ----
    g = torch.Generator(device="cpu").manual_seed(20261205)
    for name, rows, columns, nreq, ttopk, forced in [
        ("edge0", 1, 8192, 1, 2048, (0, 0, 8192)),
        ("deep1", 1, 8192, 1, 2048, (8192, 16383, 8192)),
        ("deep2", 2, 8192, 2, 2048, (8192, 16383, 8192)),
        ("qwen38shape", 4, 8192, 3, 64, None),
        ("mid5", 5, 4096, 3, 2048, None),
        ("nonpow2", 6, 5000, 4, 2048, None),
        ("int64", 6, 8192, 4, 2048, None),
    ]:
        cell_run(launcher, name, rows, columns, nreq, ttopk, 4, g,
                 forced=forced)
    cell_run(launcher, "int64_dtype", 6, 8192, 4, 2048, 4, g,
             idx_dtype=torch.int64)

    # ---- forced EXHAUSTION cells (the r366 marker-keeping path: vis
    # tiny, cb large -> ranks [vis, cb) exhausted, their marker bytes
    # final below the tail/fill line; a skip error lands as UNWRITTEN,
    # a wrong value as ORACLE) ----
    for name, rows, columns, nreq, ttopk, forced in [
        ("exh_all", 4, 8192, 1, 2048, (0, 16383, 8192)),
        ("exh_5", 4, 8192, 1, 2048, (5, 16383, 8192)),
        ("exh_517", 4, 8192, 1, 2048, (517, 16383, 8192)),
        ("exh_narrow", 4, 4096, 1, 2048, (3, 1023, 2048)),
        ("exh_bt16", 4, 8192, 1, 64, (3, 63, 8192)),
    ]:
        cell_run(launcher, name, rows, columns, nreq, ttopk, 4, g,
                 forced=forced)

    # ---- prefill grid scale (the r365 conviction geometry) ----
    cell_run(launcher, "prefill1088_r1", 1088, 8192, 1, 2048, 4, g)
    cell_run(launcher, "prefill1088", 1088, 8192, 64, 2048, 4, g, det=True)

    # rows-sweep at bt=512 (rows enters only the grid -> one cubin class;
    # the corruption was grid-pressure-scaled in r365)
    for rows in (64, 256, 512, 1088):
        g2 = torch.Generator(device="cpu").manual_seed(424242 + rows)
        cell_run(launcher, f"rows{rows}", rows, 8192, 64, 2048, 4, g2)

    # block_topk-sweep at rows=1088 -- bt16 closes the qwen38-lane
    # exposure gap the r365 sweep (512/128/32) left open
    for bt in (512, 128, 32, 16):
        g3 = torch.Generator(device="cpu").manual_seed(31337 + bt)
        cell_run(launcher, f"bt{bt}", 1088, 8192, 64, bt * 4, 4, g3,
                 det=(bt == 16))

    # ---- FRESH: two different input sets produce different outputs
    # (the kernel reads live inputs, never a stale/cached result) ----
    ga = torch.Generator(device="cpu").manual_seed(20261205)
    gb = torch.Generator(device="cpu").manual_seed(7)
    outs = []
    for tag, gg in (("seed20261205", ga), ("seed7", gb)):
        o = cell_run(launcher, f"fresh_{tag}", 1088, 8192, 64, 2048, 4, gg)
        if o is not None:
            outs.append(o)
    if len(outs) == 2:
        if torch.equal(outs[0], outs[1]):
            fail("FRESH: two different input sets produced identical "
                 "outputs (stale/cached result)")
        else:
            print("R366_FRESH_OK (different inputs -> different outputs)")

    print(f"R366_ORACLE_VERDICT {'GREEN' if FAIL == 0 else 'RED'} "
          f"fail_count={FAIL} tie_benign_rows={TIE_ROWS}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
