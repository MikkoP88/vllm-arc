# r405_probe.py — prove the index_copy_ dtype surface on the p74n image's
# torch (XPU-live, the probe law: never assume a kernel exists). The
# r394d sixth defect: "index_copy_xpu" not implemented for
# 'Float8_e4m3fn' at the kit to_gpu pool write. The r405 fix form routes
# the copy through the uint8 byte view (itemsize 1, the r393 law) — this
# probe proves (1) the death form raises as banked, (2) uint8
# index_copy_xpu EXISTS and writes correct bytes, (3) the fp8-view route
# moves the same bytes through the view, (4) the bf16 idx posture (the
# unset lane) inherits the same route, (5) the exact kit-shaped 4-D
# forms. Runs transient on the XPU (tiny tensors, KB-class).
import torch

dev = "xpu"
ok_all = True


def check(name, cond):
    global ok_all
    print(("OK  " if cond else "BAD ") + name, flush=True)
    if not cond:
        ok_all = False


# 1) THE DEATH FORM (the banked sixth defect, for the record)
pool8 = torch.zeros(8, 1, 4, 128, dtype=torch.float8_e4m3fn, device=dev)
rows8 = torch.full((3, 1, 4, 128), 17, dtype=torch.float8_e4m3fn, device=dev)
try:
    pool8.index_copy_(
        0, torch.tensor([0, 2, 4], device=dev), rows8
    )
    check("FP8_DTYPE_COPY_UNEXPECTEDLY_OK(the banked death did NOT raise)", False)
except NotImplementedError as e:
    check("FP8_DTYPE_COPY_RAISES_AS_BANKED", "index_copy_xpu" in str(e))

# 2) uint8 index_copy_ (the fix route's kernel)
tu8 = torch.zeros(8, 1, 4, 128, dtype=torch.uint8, device=dev)
ru8 = torch.full((3, 1, 4, 128), 17, dtype=torch.uint8, device=dev)
tu8.index_copy_(0, torch.tensor([0, 2, 4], device=dev), ru8)
torch.xpu.synchronize()
check(
    "UINT8_INDEX_COPY_XPU_OK",
    torch.equal(tu8[0], ru8[0])
    and torch.equal(tu8[2], ru8[1])
    and torch.equal(tu8[4], ru8[2])
    and torch.equal(tu8[1], torch.zeros_like(tu8[1])),
)

# 3) THE r405 FORM: the fp8 pool written through the uint8 byte view
pool8b = torch.zeros(8, 1, 4, 128, dtype=torch.float8_e4m3fn, device=dev)
rows8b = torch.full((3, 1, 4, 128), 17, dtype=torch.float8_e4m3fn, device=dev)
pool8b.view(torch.uint8).index_copy_(
    0, torch.tensor([0, 2, 4], device=dev), rows8b.view(torch.uint8)
)
torch.xpu.synchronize()
check(
    "FP8_VIEW_ROUTE_OK",
    torch.equal(pool8b.view(torch.uint8)[0], rows8b.view(torch.uint8)[0])
    and torch.equal(pool8b.view(torch.uint8)[2], rows8b.view(torch.uint8)[1])
    and torch.equal(
        pool8b.view(torch.uint8)[1], torch.zeros(1, 4, 128, dtype=torch.uint8, device=dev)
    ),
)

# 4) THE bf16 idx POSTURE (the unset lane) through the same route
poolb = torch.zeros(8, 1, 4, 128, dtype=torch.bfloat16, device=dev)
rowsb = (
    torch.arange(3 * 1 * 4 * 128, dtype=torch.float32)
    .to(torch.bfloat16)
    .reshape(3, 1, 4, 128)
    .to(dev)
)
poolb.view(torch.uint8).index_copy_(
    0, torch.tensor([1, 3, 5], device=dev), rowsb.view(torch.uint8)
)
torch.xpu.synchronize()
check(
    "BF16_VIEW_ROUTE_OK",
    torch.equal(poolb[1], rowsb[0])
    and torch.equal(poolb[3], rowsb[1])
    and torch.equal(poolb[5], rowsb[2]),
)

# 5) THE EXACT KIT SHAPE PATH (the to_gpu byte flow: uint8 src reshaped,
# dtype-viewed rows, byte-view write) — the full r405 data path
src_u8 = (
    torch.arange(3 * 4 * 128, dtype=torch.int32)
    .to(torch.uint8)
    .reshape(3 * 4, 128)
    .to(dev)
)
tt = torch.zeros(8, 1, 4, 128, dtype=torch.float8_e4m3fn, device=dev)
rows = (
    src_u8.reshape(3 * 4, 128)
    .view(tt.dtype)
    .reshape(3, 1, 4, 128)
)
ids = torch.tensor([2, 5, 7], device=dev)
tt.view(torch.uint8).index_copy_(0, ids, rows.view(torch.uint8))
torch.xpu.synchronize()
check(
    "KIT_SHAPE_PATH_OK",
    torch.equal(tt.view(torch.uint8)[2].reshape(-1), src_u8[0:4].reshape(-1))
    and torch.equal(tt.view(torch.uint8)[5].reshape(-1), src_u8[4:8].reshape(-1))
    and torch.equal(tt.view(torch.uint8)[7].reshape(-1), src_u8[8:12].reshape(-1)),
)

# 6) the itemsize law re-proven on this torch
check(
    "ITEMSIZE_LAW",
    torch.float8_e4m3fn.itemsize == 1
    and torch.uint8.itemsize == 1
    and torch.bfloat16.itemsize == 2,
)

print("R405_PROBE_" + ("ALL_GREEN" if ok_all else "RED"), flush=True)
