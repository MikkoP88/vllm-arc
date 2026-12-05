# r366_tie_premise.py -- confirm the tie premise behind the r366 oracle's
# 3 residual ORACLE failures (bt128 6 rows, bt16 1 row): reproduce the
# probe's exact CPU-side input draws and check whether the swapped
# columns carry BIT-EQUAL float32 scores (a tie) -- and census the
# in-window tie pairs across the whole cell grid to learn the law
# (which cells surface ties at all, and what that implies for the
# device topk's per-k tie order).
import torch

def draw(rows, columns, nreq, ttopk, cr, seed, idx_dtype=torch.int32):
    g = torch.Generator(device="cpu").manual_seed(seed)
    logits = (torch.rand(rows, columns, generator=g) * 8 - 4).to(torch.float32)
    vis = torch.randint(0, columns + 1, (rows,), generator=g, dtype=idx_dtype)
    qpos = torch.randint(0, 4096 * cr, (rows,), generator=g, dtype=idx_dtype)
    sl = torch.randint(0, 8192, (nreq,), generator=g, dtype=idx_dtype)
    t2r = torch.randint(0, nreq, (rows,), generator=g, dtype=idx_dtype)
    if rows >= 3:
        vis[0] = 0
        vis[1] = 1
        vis[2] = columns
        qpos[0] = 0
        t2r[-1] = -1
        t2r[-2] = nreq + 5
    return logits, vis, qpos, sl, t2r

def tie_census(rows, columns, nreq, ttopk, cr, seed, pairs_to_check):
    logits, vis, qpos, sl, t2r = draw(rows, columns, nreq, ttopk, cr, seed)
    bt = ttopk // cr
    inwin = 0
    for r in range(rows):
        v = int(vis[r])
        if v < 2:
            continue
        row = logits[r, :v]
        vals, idxs = torch.topk(row, min(bt, v))
        # collision pairs inside the top-bt window (bit-equal values)
        eq = vals[:-1] == vals[1:]
        if eq.any():
            inwin += int(eq.sum())
    checks = []
    for r, a, b in pairs_to_check:
        checks.append((r, a, b, bool(logits[r, a] == logits[r, b]),
                       float(logits[r, a]), int(vis[r])))
    return inwin, checks

# bt128 (seed 31337+128, ttopk=512): the 6 bad rows' swapped pairs --
# the diff triples print out-VALUES (block*CR+off), so the selected
# COLUMN index is value//4: kernel 14580 -> block 3645, ref 25864 -> 6466
print("== bt128 (seed 31465) ==")
inwin, checks = tie_census(1088, 8192, 64, 512, 4, 31337 + 128,
                           [(172, 3645, 6466)])
print(f"in-window adjacent bit-equal pairs across the cell: {inwin}")
for c in checks:
    print(f"  row={c[0]} cols=({c[1]},{c[2]}) bit_equal={c[3]} "
          f"val={c[4]!r} vis={c[5]}")

print("== bt16 (seed 31353, ttopk=64) ==")
inwin, checks = tie_census(1088, 8192, 64, 64, 4, 31337 + 16,
                           [(1002, 1535, 4389)])
print(f"in-window adjacent bit-equal pairs across the cell: {inwin}")
for c in checks:
    print(f"  row={c[0]} cols=({c[1]},{c[2]}) bit_equal={c[3]} "
          f"val={c[4]!r} vis={c[5]}")

print("== bt512 (seed 31849, ttopk=2048) -- the PASSING cell's tie census ==")
inwin, checks = tie_census(1088, 8192, 64, 2048, 4, 31337 + 512, [])
print(f"in-window adjacent bit-equal pairs across the cell: {inwin}")

print("== bt32 (seed 31369, ttopk=128) -- the PASSING cell's tie census ==")
inwin, checks = tie_census(1088, 8192, 64, 128, 4, 31337 + 32, [])
print(f"in-window adjacent bit-equal pairs across the cell: {inwin}")

print("== prefill1088 (seed 20261205, ttopk=2048, nreq=64) -- PASSING ==")
inwin, checks = tie_census(1088, 8192, 64, 2048, 4, 20261205, [])
print(f"in-window adjacent bit-equal pairs across the cell: {inwin}")
