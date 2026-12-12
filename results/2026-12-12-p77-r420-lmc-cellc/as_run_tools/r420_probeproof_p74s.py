#!/usr/bin/env python3
"""r420 - the REGISTERED-READBACK probe (the r420 overlay) proven on CPU on
the p74s image's OWN environment against the INSTALLED fixed kit, BEFORE
the live cell-C leg spends a boot on it.

The r418 leg convicted the r416 readback: it re-read the pool through the
SAME from-ptr view the transfer used, so FM2/FM3 came back byte-true over
bundles of foreign rows (CP4: the live-shape twin restored 0 of 12,672
rows and read 11/11 green). The r420 overlay replaces that readback with
(1) the REGISTERED page view (never a from-ptr fallback), (2) an
INDEPENDENT mechanism -- basic-indexing slices of contiguous token runs
(no advanced-indexing kernel), and (3) a D2H frozen snapshot captured
BEFORE the transfer. This run proves the probe itself: GREEN over true
bytes, RED over exactly the bytes r394i banked as clean.

The flow is the real one end to end: the stock register path -> the
SHIPPED overlay's own discover publishes the registry -> the SHIPPED
overlay's wrap sits at the live torch_ops seat -> the INSTALLED fixed
shadow performs every transfer -> the overlay's capture lines, asserted
here as exact text, are the gate inputs of the live runner.

Capture points (a FAIL names the boundary it fired at):
  P0    the installed bytes (the p74s kit pair) + the overlay bytes (md5,
        the detector prefix == the installed detector, no CR)
  P1    the route (the wheel hook installs the FIXED shadow + detector)
  P2    the SHIPPED overlay execs and installs at the live seat
  P3    the REAL stock register path publishes the 11 certified views
  T1-T3 D2H: the live shape at block 150 (nz=1) and block 0 (nz=0), the
        r414 64-slot plan with padding + a skip prefix
  T6    the list form (never live) + the RESHAPE-COPY refusal
  N3    a pool write around the transfer: the frozen compare is the
        race-immune store verdict; the post-reads are the racy ones
  N1    UNREGISTERED: layers=0/11 views=0/11 -- never green, never a raise
  N2    the BLIND bundle: the committed r416 twin reads 11/11 GREEN, the
        r420 verify reads RED
  P4-T5 H2D: the receiving pool (whole-backing equality, live shape +
        the 64-slot plan)
  N4    the BLIND load: the r416 twin reads 11/11 GREEN over a load that
        restored nothing; the r420 verify reads RED
  N5    an empty valid set prints [fmskip]
  N6    the wrap preserves the fail-loud shape refusal

Scope (honest): a CPU backing in a transient container -- no engine boot,
no GPU. The from-ptr twin is the installed e01 method run on the CPU
backing (its stride lines are shape arithmetic). Strided advanced
indexing on a live XPU pool is proven by the live leg this run precedes.
The pattern law and the geometry are tools/ar/r418_ptrsproof.py verbatim.
"""

# Standard
import argparse
import contextlib
import gc
import hashlib
import importlib
import inspect
import io
import os
import re
import sys

# Third Party
import torch

# First Party
import lmcache.lmcache_native as lmcache_native
from lmcache.lmcache_native import EngineKVFormat, TransferDirection

sys.dont_write_bytecode = True

FAILS = []
CHECKS = 0
PREFIX = "[r420proof]"
REG_ATTR = "_arc_pool_page_views"

# the p74s image's kit (the r418 fix -- the r419 build overlaid exactly these)
KIT_MD5 = {
    "lmc_kvfmt_detector.py": "563832177444610436af5d15639ed46c",
    "lmc_twohs_transfer.py": "6c4dd9f4372b895a8bfa7811b3ab9619",
}
R416_MD5 = "eb7a54157215e5c90bc9b72cd5237bbe"  # the committed r416 overlay

# the r409b/r394g banked geometry: 11 per-layer views alias ONE
# 2,074,558,464-byte backing at bases L*589,824 (BLNHC: layers packed
# within each block super-page of pitch 6,893,568)
NB = 301
BS = 1152
ROW = 512
HS = 256
NL = 11
PAGE_PITCH = 6893568
LAYER_SPAN = 589824  # == BS * ROW (== the e01 C-contiguous page pitch)
BACKING_BYTES = 2074558464
PAGE_BUFFER_TOKENS = NB * BS  # the caller's token-unit convention
TWO_HS = int(EngineKVFormat.NL_X_NB_BS_NH_TWO_HS)
H2D = int(TransferDirection.H2D)
D2H = int(TransferDirection.D2H)
BLK_LIVE = 150  # one block per live chunk (the r394i bank: blk=12-12of301)
BLK_BLIND = 74  # the blind-load block (lands in super-pages 6-7)

# the exact capture lines (the live runner greps these shapes)
FM2_150 = ("[fm2] D2H layers=11/11 views=11/11 n=1152 form=ptrs "
           "readback=reg=11/11 slice=11/11 frozen=11/11 nz=1 "
           "blk=150-150of301 fails=[]")
FM2_ZERO = ("[fm2] D2H layers=11/11 views=11/11 n=1152 form=ptrs "
            "readback=reg=11/11 slice=11/11 frozen=11/11 nz=0 "
            "blk=0-0of301 fails=[]")
FM2_PLAN = ("[fm2] D2H layers=11/11 views=11/11 n=61 form=ptrs "
            "readback=reg=11/11 slice=11/11 frozen=11/11 nz=1 "
            "blk=0-300of301 fails=[]")
FM2_LIST = ("[fm2] D2H layers=11/11 views=11/11 n=1152 form=list "
            "readback=reg=0/11 slice=11/11 frozen=11/11 nz=1 "
            "blk=150-150of301 fails=[]")
FM2_COPY = ("[fm2] D2H layers=0/1 views=0/1 n=1152 form=list "
            "readback=reg=0/1 slice=0/1 frozen=0/1 nz=1 "
            "blk=150-150of301 fails=['L0 RESHAPE-COPY']")
FMREG = ("[fmreg] reg_n=11 shape=(301, 1152, 2, 256) "
         "strides=(6893568, 512, 256, 1) fromptr_strides=(589824, 512, 256, 1) "
         "pitch0_ratio=11.6875")
FM3_150 = ("[fm3] H2D layers=11/11 views=11/11 n=1152 form=ptrs "
           "readback=reg=11/11 slice=11/11 frozen=0/0 nz=1 "
           "blk=150-150of301 fails=[]")
FM3_PLAN = ("[fm3] H2D layers=11/11 views=11/11 n=61 form=ptrs "
            "readback=reg=11/11 slice=11/11 frozen=0/0 nz=1 "
            "blk=0-300of301 fails=[]")
UNREG4 = ("fails=['L0 UNREG-READBACK', 'L1 UNREG-READBACK', "
          "'L2 UNREG-READBACK', 'L3 UNREG-READBACK']")
UNREG_LINE = ("[r43xfer] UNREGISTERED pool ptr -- C-contiguous fallback (the "
              "pool never reached arc discover; byte-true only on a "
              "per-layer-contiguous pool)")


def check(name, ok):
    global CHECKS
    CHECKS += 1
    tag = "PASS" if ok else "FAIL"
    print(f"{PREFIX} {tag} {name}", flush=True)
    if not ok:
        FAILS.append(name)


def show(out):
    """Echo a captured stdout block, indented (the bank carries the lines)."""
    for ln in out.splitlines():
        if ln.strip():
            print(f"    {ln}", flush=True)


def picks(out, mark):
    return [ln for ln in out.splitlines() if ln.startswith(f"[{mark}]")]


def stray(out):
    """Capture lines that must never appear on a clean transfer."""
    return [ln for ln in out.splitlines()
            if ln.startswith(("[fmcap]", "[fmskip]", "[fmroute]", "[fmwrap]"))]


def md5_bytes(raw):
    return hashlib.md5(raw).hexdigest()


def md5_file(path):
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def tw_row():
    two = torch.arange(2, dtype=torch.int64).view(2, 1)
    hs = torch.arange(HS, dtype=torch.int64).view(1, HS)
    return two * 131 + hs


TWP = tw_row()


def want_row(lay, blk, tok):
    """The engine's byte law for one token row (2, HS) as plane-major ROW
    bytes: byte(lay, b, n, two, hs) = ((lay*251 + b*7 + n*3) ^ (two*131
    + hs)) & 0xFF."""
    base = (lay * 251 + blk * 7 + tok * 3) & 0xFF
    return ((base ^ TWP) & 0xFF).reshape(ROW).to(torch.uint8)


def want_block(lay, blk):
    """Every token row of one block: (BS, ROW)."""
    base = (lay * 251 + blk * 7 + torch.arange(BS, dtype=torch.int64) * 3) & 0xFF
    byt = ((base.view(BS, 1, 1) ^ TWP.view(1, 2, HS)) & 0xFF)
    return byt.reshape(BS, ROW).to(torch.uint8)


def build_backing(add):
    """The shared pool backing, WHOLLY pre-filled with the pattern law
    (add=0 the ground truth; add=0x5A the receiving engine's residue), so
    any stray write anywhere in the 2 GB is detectable."""
    flat = torch.empty(BACKING_BYTES, dtype=torch.uint8)
    flat.fill_(add)
    tok = torch.arange(BS, dtype=torch.int64)
    for b in range(NB):
        page = flat[b * PAGE_PITCH:(b + 1) * PAGE_PITCH]
        for lay in range(NL):
            seg = page[lay * LAYER_SPAN:(lay + 1) * LAYER_SPAN]
            base = (lay * 251 + b * 7 + tok * 3) & 0xFF
            byt = ((base.view(BS, 1, 1) ^ TWP.view(1, 2, HS)) + add) & 0xFF
            seg.copy_(byt.reshape(BS * ROW).to(torch.uint8))
    return flat


def layer_views(flat):
    """The 11 per-layer kit views over ONE backing (the r410 producing
    branch): raw (NB, 1, BS, ROW) -> (NB, BS, 1, TWO, HS)."""
    out = []
    for lay in range(NL):
        raw = flat[lay * LAYER_SPAN:].as_strided(
            (NB, 1, BS, ROW), (PAGE_PITCH, LAYER_SPAN, ROW, 1))
        out.append(raw.unflatten(3, (2, HS)).permute(0, 2, 1, 3, 4))
    return out


def true_off(lay, blk, tok):
    """The engine's own address: base L*LAYER_SPAN + P*PAGE_PITCH + N*ROW."""
    return lay * LAYER_SPAN + blk * PAGE_PITCH + tok * ROW


def xfer_offset(lay, blk, tok):
    """The stride-blind from-ptr law: the C-contiguous (l + p) read."""
    return (lay + blk) * LAYER_SPAN + tok * ROW


def decode_victim(lay, blk, tok):
    """A from-ptr offset in the ENGINE's coordinates (super-page, segment,
    token row); segment NL (11) is the super-page's non-KV rows."""
    q, r = divmod(xfer_offset(lay, blk, tok), PAGE_PITCH)
    seg, trow = divmod(r // ROW, BS)
    return q, seg, trow


def make_plan():
    """The r414 slot plan verbatim: unique absolute slots, blocks/offsets
    spread (6 blocks x 5 offsets + fill to 64)."""
    seen = []
    for b in (0, 1, 2, 3, 150, 300):
        for o in (0, 1, 511, 640, 1151):
            if b * BS + o not in seen:
                seen.append(b * BS + o)
    i = 0
    while len(seen) < 64:
        cand = ((i * 37) % NB) * BS + ((i * 271) % BS)
        if cand not in seen:
            seen.append(cand)
        i += 1
    return seen


def bundle_true_block(bundle, blk):
    """Bundle rows equal to the engine's law, all layers summed."""
    total = 0
    for lay in range(NL):
        w = want_block(lay, blk)
        total += int(((bundle[0, lay] == w[:, :HS]).all(dim=1)
                      & (bundle[1, lay] == w[:, HS:]).all(dim=1)).sum())
    return total


def rows_true_block(flat, lay, blk):
    """Token rows of one block (one layer) still equal to the engine's law."""
    off = true_off(lay, blk, 0)
    return int((flat[off:off + BS * ROW].view(BS, ROW)
                == want_block(lay, blk)).all(dim=1).sum())


def rows_true(flat, plan):
    n = 0
    for lay in range(NL):
        for blk, tok in plan:
            off = true_off(lay, blk, tok)
            n += int(torch.equal(flat[off:off + ROW], want_row(lay, blk, tok)))
    return n


def write_true(pred, plan):
    """Replay the true-law writes (the fixed load) into a prediction."""
    for lay in range(NL):
        for blk, tok in plan:
            off = true_off(lay, blk, tok)
            pred[off:off + ROW] = want_row(lay, blk, tok)


def write_blind(pred, plan):
    """Replay the from-ptr-law writes in the shadow's own order
    (layer-major: the later layer wins a cross-layer collision)."""
    for lay in range(NL):
        for blk, tok in plan:
            off = xfer_offset(lay, blk, tok)
            pred[off:off + ROW] = want_row(lay, blk, tok)


def predict_d2h(flat, plan):
    """The bundle the stride-blind law predicts."""
    pred = torch.empty((2, NL, len(plan), HS), dtype=torch.uint8)
    for i, (blk, tok) in enumerate(plan):
        for lay in range(NL):
            off = xfer_offset(lay, blk, tok)
            pred[0, lay, i] = flat[off:off + HS]
            pred[1, lay, i] = flat[off + HS:off + ROW]
    return pred


def stock_register(vlist):
    """The connector's register path, same calls: the permute recovery
    (gpu_connectors.py:145), discover, the uint64 pointer fill
    (xpu_connectors.py:130)."""
    from lmcache.utils import EngineType
    from lmcache.v1.gpu_connector import gpu_connectors as gc_mod
    from lmcache.v1.gpu_connector.utils import (get_block_size, get_num_blocks,
                                                normalize_kv_and_discover_format)
    rec = gc_mod.attempt_permute_to_contiguous_view(list(vlist))
    fmt, canon = normalize_kv_and_discover_format(rec, EngineType.VLLM)
    ptrs = torch.empty(NL, dtype=torch.uint64, device="cpu")
    ptrs.numpy()[:] = [t.data_ptr() for t in rec]
    page_buffer = get_num_blocks(canon, fmt) * get_block_size(canon, fmt)
    return rec, fmt, canon, ptrs, page_buffer


def wrap_call(fn, *a, **kw):
    """One call through the probe wrap with stdout captured; a raise is
    recorded (never a hidden skip) and the run continues."""
    buf = io.StringIO()
    err = None
    ok = False
    with contextlib.redirect_stdout(buf):
        try:
            fn(*a, **kw)
            ok = True
        except Exception as exc:  # noqa: BLE001
            err = repr(exc)
    return ok, err, buf.getvalue()


def render(r):
    """A direct _fm_verify tuple in the overlay's own line form."""
    (eq_ok, view_ok, nl, n, form, reg_ok, slice_ok, frz_ok, nz, span,
     fails) = r
    return (f"[fm2] D2H layers={eq_ok}/{nl} views={view_ok}/{nl} n={n} "
            f"form={form} readback=reg={reg_ok}/{nl} slice={slice_ok}/{nl} "
            f"frozen={frz_ok}/{nl} nz={nz} blk={span} fails={fails}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overlay", required=True,
                    help="the r420 overlay (ro mount)")
    ap.add_argument("--overlay-md5", required=True)
    ap.add_argument("--r416", required=True,
                    help="the committed r416 overlay (ro mount)")
    ap.add_argument("--r416-md5", required=True)
    args = ap.parse_args()

    plan = make_plan()
    plain = [(s // BS, s % BS) for s in plan]
    live_plan = [(BLK_LIVE, t) for t in range(BS)]
    print(f"{PREFIX} torch {torch.__version__} geometry NB={NB} BS={BS} HS={HS} "
          f"L={NL} pitch={PAGE_PITCH} layer_span={LAYER_SPAN} slots={len(plan)}",
          flush=True)

    # ---- P0: the installed bytes + the overlay bytes ----
    import vllm_gaudi
    kit_root = os.path.join(os.path.dirname(vllm_gaudi.__file__), "xpu",
                            "patches", "lmcint")
    got = {name: md5_file(os.path.join(kit_root, name)) for name in KIT_MD5}
    check(f"P0a the image's installed kit is the r418 FIX pair (md5 {got})",
          got == KIT_MD5)
    with open(os.path.join(kit_root, "lmc_kvfmt_detector.py"), "rb") as fh:
        det_bytes = fh.read()
    with open(args.overlay, "rb") as fh:
        ov_bytes = fh.read()
    check("P0b the shipped overlay is the generated bytes (md5 == the pin; "
          "no CR byte)",
          md5_bytes(ov_bytes) == args.overlay_md5 and b"\r" not in ov_bytes)
    check("P0c the overlay's detector prefix is the INSTALLED detector byte "
          "for byte (one blank line, then the capture block)",
          ov_bytes.startswith(det_bytes)
          and ov_bytes[len(det_bytes):len(det_bytes) + 1] == b"\n"
          and ov_bytes[len(det_bytes) + 1:].startswith(b"# ----"))
    check("P0d the shipped r416 overlay is the committed bytes",
          md5_file(args.r416) == R416_MD5 == args.r416_md5)

    # ---- P1: the route (the installed symbol through the wheel hook) ----
    from vllm_gaudi.xpu.platform import _install_wheel_hooks
    _install_wheel_hooks()
    to = importlib.import_module("lmcache.v1.platform.torch_ops")
    det_mod = importlib.import_module(
        "lmcache.v1.gpu_connector.kv_format.detectors.vllm")
    shadow = getattr(to, "multi_layer_kv_transfer", None)
    check("P1a the wheel hook installs the shadow",
          getattr(shadow, "__qualname__", "?") == "_arc_multi_layer_kv_transfer")
    src = inspect.getsource(shadow) if shadow is not None else ""
    check("P1b the installed shadow is the FIXED r43 (the registered page "
          "view; the bare per-layer from-ptr reconstruction gone)",
          "_arc_page_view(ptr, layer_shape" in src
          and "paged = _TENSOR_FROM_PTR(ptr, layer_shape" not in src)
    disc = det_mod.VLLM_Detector.discover
    check("P1c the wheel hook installs the r418 detector override (the "
          "publish seat)",
          getattr(disc, "__qualname__", "?") == "_arc_discover"
          and "_arc_publish_pool_views(kv_caches, bs)"
          in inspect.getsource(disc))
    sg = shadow.__globals__

    # the from-ptr route: _tensor_from_ptr resolves the device ops at CALL
    # time, so the package attribute redirects it. The stand-in forwards
    # every op to the stock CPU device ops except tensor_from_ptr, which
    # runs the installed e01 XPU method on the CPU backing (stride lines
    # are shape arithmetic; the only device touch is the storage
    # construction, fed device=cpu here) -- the r418 stand-in verbatim,
    # and the from-ptr call counter this proof rides.
    from lmcache.v1.platform.devices.xpu.device_ops import XpuDeviceOps
    e01_calls = []

    class _CpuOpsWithE01Ptr:

        def __init__(self, real):
            self._real = real

        def tensor_from_ptr(self, ptr, shape, dtype, device):
            e01_calls.append(1)
            return XpuDeviceOps.tensor_from_ptr(self, ptr, shape, dtype, device)

        def __getattr__(self, name):
            return getattr(self._real, name)

    import lmcache.v1.platform as lplat
    real_resolve = lplat.resolve_device_ops

    def arc_resolve(device_type):
        ops = real_resolve(device_type)
        if str(device_type) == "cpu":
            return _CpuOpsWithE01Ptr(ops)
        return ops

    lplat.resolve_device_ops = arc_resolve

    # ---- P2: the SHIPPED overlay, exec'd standalone ----
    ns = {"__name__": "r420_probe_det"}
    seat_out = io.StringIO()
    with contextlib.redirect_stdout(seat_out):
        exec(compile(ov_bytes.decode("utf-8"), args.overlay, "exec"), ns)
    seat_txt = seat_out.getvalue().strip()
    check("P2a the SHIPPED overlay execs and installs its wrap at the live "
          "torch_ops seat over the FIXED shadow",
          re.fullmatch(r"\[fmwrap\] installed seat=(module|instance) "
                       r"shadow=True over=_arc_multi_layer_kv_transfer",
                       seat_txt) is not None)
    ns["_install"](det_mod)
    check("P2b the overlay's own detector is installed over the real "
          "detector module (the live leg's publish seat)",
          det_mod.VLLM_Detector.discover is ns["_arc_discover"])
    if "seat=module" in seat_txt:
        seat_fn = to.multi_layer_kv_transfer
    else:
        import lmcache
        seat_fn = lmcache.device_ops.multi_layer_kv_transfer
    check("P2c the wrapped seat attribute IS the overlay's wrap; _FM_UNDER "
          "is the installed shadow; _FM_TFP the installed from-ptr",
          seat_fn is ns["_fm_wrap"] and ns["_FM_UNDER"] is shadow
          and ns["_FM_TFP"] is to._tensor_from_ptr)

    # ---- P3: the REAL stock register path publishes ----
    flat = build_backing(0)
    views = layer_views(flat)
    rec, fmt, canon, ptrs, page_buffer = stock_register(views)
    check("P3a the REAL stock register path through the overlay's own "
          "discover rediscovers TWO_HS at NB=301 BS=1152 (page_buffer the "
          "token-unit law)",
          int(fmt) == TWO_HS and page_buffer == PAGE_BUFFER_TOKENS
          and tuple(rec[0].shape) == (NB, 1, BS, 2, HS)
          and [int(x) for x in ptrs] == [v.data_ptr() for v in views])
    del rec, canon
    reg = getattr(lmcache_native, REG_ATTR, None)
    sid = flat.untyped_storage().data_ptr()
    ok_reg = isinstance(reg, dict) and sorted(reg) == sorted(
        v.data_ptr() for v in views)
    for v in views:
        page = reg[v.data_ptr()] if ok_reg else None
        ok_reg = (ok_reg and page is not None
                  and tuple(page.shape) == (NB, BS, 2, HS)
                  and tuple(page.stride()) == (PAGE_PITCH, ROW, HS, 1)
                  and page.untyped_storage().data_ptr() == sid)
    check("P3b the 11 certified page views are published keyed by data "
          "pointer with the TRUE pitch 6,893,568, aliasing the pool storage",
          ok_reg)
    p_fp = to._tensor_from_ptr(int(ptrs[0].item()), (NB, BS, 2, HS),
                               torch.uint8, "cpu")
    check("P3c the from-ptr twin (the installed e01 method) carries the "
          "C-contiguous pitch 589,824 against the registered 6,893,568 -- "
          "same base address (the r418 law, on this route)",
          tuple(p_fp.stride()) == (LAYER_SPAN, ROW, HS, 1)
          and p_fp.data_ptr() == views[0].data_ptr()
          and len(e01_calls) == 1)
    del p_fp

    # ---- T1: D2H at the live shape, block 150 ----
    slots_live = torch.tensor([BLK_LIVE * BS + t for t in range(BS)],
                              dtype=torch.long)
    bundle = torch.full((2, NL, BS, HS), 0xEE, dtype=torch.uint8)
    e0 = len(e01_calls)
    ok, err, out = wrap_call(seat_fn, bundle, ptrs, slots_live, "cpu",
                             PAGE_BUFFER_TOKENS, D2H, TWO_HS,
                             block_size=BS, head_size=HS)
    show(out)
    check("T1a the D2H line at the live shape is exact -- reg 11/11, slice "
          "11/11, frozen 11/11, nz=1, no stray capture line",
          ok and err is None and picks(out, "fm2") == [FM2_150]
          and not stray(out))
    check("T1b the [fmreg] announce carries the registered strides against "
          "the from-ptr pitch (printed once)", picks(out, "fmreg") == [FMREG])
    check("T1c the shadow's presence announce fired",
          picks(out, "r43xfer") == [f"[r43xfer] TWO_HS interleaved branch live: "
                                   f"NB={NB} BS={BS} L={NL} H={HS} nslots={BS} "
                                   "dir=D2H"])
    check("T1d the stored bundle is byte-true (every row the engine's law)",
          bundle_true_block(bundle, BLK_LIVE) == NL * BS)
    bundle_raw = torch.full((2, NL, BS, HS), 0xEE, dtype=torch.uint8)
    shadow(bundle_raw, ptrs, slots_live, "cpu", PAGE_BUFFER_TOKENS, D2H,
           TWO_HS, block_size=BS, head_size=HS)
    check("T1e the wrap is pass-through (bundle identical to the raw "
          "shadow's) and the transfer reconstructed NO from-ptr view (the "
          "announce twin alone)",
          torch.equal(bundle, bundle_raw) and len(e01_calls) - e0 == 1)
    del bundle_raw
    bundle_live = bundle  # the block-150 reference for the later controls

    # ---- T2: D2H at block 0 -- the one block both views address alike ----
    slots_zero = torch.arange(BS, dtype=torch.long)
    bundle = torch.full((2, NL, BS, HS), 0xEE, dtype=torch.uint8)
    e0 = len(e01_calls)
    ok, err, out = wrap_call(seat_fn, bundle, ptrs, slots_zero, "cpu",
                             PAGE_BUFFER_TOKENS, D2H, TWO_HS,
                             block_size=BS, head_size=HS)
    show(out)
    check("T2 a clean D2H line at block 0 reads nz=0 (NOT a stride proof "
          "-- the non-vacuity flag) with the bundle byte-true and zero "
          "from-ptr reconstructions",
          ok and err is None and picks(out, "fm2") == [FM2_ZERO]
          and not stray(out) and not picks(out, "fmreg")
          and bundle_true_block(bundle, 0) == NL * BS
          and len(e01_calls) - e0 == 0)

    # ---- T3: D2H, the r414 64-slot plan with padding + a skip prefix ----
    slots_in = torch.tensor(plan[:3] + [-1] + plan[3:] + [-1, -1],
                            dtype=torch.long)
    valid_plain = plain[3:]
    n_val = len(valid_plain)
    bundle = torch.full((2, NL, 67, HS), 0xEE, dtype=torch.uint8)
    e0 = len(e01_calls)
    ok, err, out = wrap_call(seat_fn, bundle, ptrs, slots_in, "cpu",
                             PAGE_BUFFER_TOKENS, D2H, TWO_HS,
                             block_size=BS, head_size=HS,
                             skip_prefix_n_tokens=3)
    show(out)
    ok_rows = all(
        torch.equal(bundle[0, lay, 4 + i], want_row(lay, blk, tok)[:HS])
        and torch.equal(bundle[1, lay, 4 + i], want_row(lay, blk, tok)[HS:])
        for i, (blk, tok) in enumerate(valid_plain) for lay in range(NL))
    untouched = all(bool((bundle[:, lay, p] == 0xEE).all())
                    for lay in range(NL) for p in (0, 1, 2, 3, 65, 66))
    runs = ns["_fm_runs"]([s for s in plan[3:]], BS)
    print(f"{PREFIX} (T3) the {n_val} valid slots form {len(runs)} slice "
          f"runs (multi-run slice mechanism exercised)", flush=True)
    check("T3 the fragmented D2H (61 valid of 67, skip prefix 3, -1 "
          "padding) reads exact -- rows byte-true, padded/skipped rows "
          "untouched, zero from-ptr reconstructions",
          ok and err is None and picks(out, "fm2") == [FM2_PLAN]
          and not stray(out) and not picks(out, "fmreg")
          and ok_rows and untouched and len(runs) < n_val
          and len(e01_calls) - e0 == 0)

    # ---- T6: the list form (never live on the stock XPU connector) ----
    pages4 = [reg[v.data_ptr()] for v in views]
    bundle_l = torch.full((2, NL, BS, HS), 0xEE, dtype=torch.uint8)
    ok, err, out = wrap_call(seat_fn, bundle_l, pages4, slots_live, "cpu",
                             PAGE_BUFFER_TOKENS, D2H, TWO_HS,
                             block_size=BS, head_size=HS)
    show(out)
    check("T6a the 4-D list form (the registered page views) reads clean "
          "(form=list, reg 0/11 by definition) and byte-equals the "
          "ptrs-form bundle",
          ok and err is None and picks(out, "fm2") == [FM2_LIST]
          and torch.equal(bundle_l, bundle_live))
    bundle_5 = torch.full((2, NL, BS, HS), 0xEE, dtype=torch.uint8)
    ok, err, out = wrap_call(seat_fn, bundle_5, views, slots_live, "cpu",
                             PAGE_BUFFER_TOKENS, D2H, TWO_HS,
                             block_size=BS, head_size=HS)
    show(out)
    check("T6b the 5-D canonical list form (the register views; the "
          "size-1 squeeze is a view) reads clean and byte-equals the "
          "ptrs-form bundle",
          ok and err is None and picks(out, "fm2") == [FM2_LIST]
          and torch.equal(bundle_5, bundle_live))
    del bundle_l, bundle_5
    # a list element whose reshape COPIES: a TRANSPOSED VIEW -- a
    # contiguous tensor reshapes to a view and a size-1 squeeze is
    # always a view, so the control must reorder size>1 dims through a
    # non-contiguous layout (attempt 1's honest FAIL: torch.full alone
    # never copies, and the guard rightly stayed silent): the r396
    # silent-copy third-buffer class
    t5 = torch.full((NB, BS, 2, HS), 0xA5, dtype=torch.uint8).transpose(1, 2)
    one = torch.full((2, 1, BS, HS), 0xEE, dtype=torch.uint8)
    ok, err, out = wrap_call(seat_fn, one, [t5], slots_live, "cpu",
                             PAGE_BUFFER_TOKENS, D2H, TWO_HS,
                             block_size=BS, head_size=HS)
    show(out)
    check("T6c a list view whose reshape COPIES is refused per layer "
          "(RESHAPE-COPY: never green over a third buffer)",
          ok and err is None and picks(out, "fm2") == [FM2_COPY])
    del t5, one

    # ---- N3: pool writes around the transfer -- the race-immune verdict ----
    bundle_a = torch.full((2, NL, BS, HS), 0xEE, dtype=torch.uint8)
    off_a = true_off(3, BLK_LIVE, 500) + 17
    flat[off_a] = flat[off_a] ^ 0xFF  # BEFORE the transfer: in every readback
    frozen_a = ns["_fm_freeze"](bundle_a, ptrs, slots_live, "cpu",
                               PAGE_BUFFER_TOKENS, BS, 0)
    ok, err, out = wrap_call(seat_fn, bundle_a, ptrs, slots_live, "cpu",
                             PAGE_BUFFER_TOKENS, D2H, TWO_HS,
                             block_size=BS, head_size=HS)
    show(out)
    scramble = int(want_row(3, BLK_LIVE, 500)[17]) ^ 0xFF
    check("N3a a pool write BEFORE the transfer is EXPECTED in all three "
          "readbacks (the line stays clean; the bundle carries the byte; "
          "exactly one element differs from the pre-scramble bundle)",
          ok and err is None and picks(out, "fm2") == [FM2_150]
          and int(bundle_a[0, 3, 500, 17]) == scramble
          and int((bundle_a != bundle_live).sum()) == 1)
    off_b = true_off(5, BLK_LIVE, 900) + 300
    flat[off_b] = flat[off_b] ^ 0xFF  # AFTER the transfer: the churn class
    r_post = ns["_fm_verify"](bundle_a, ptrs, slots_live, "cpu",
                             PAGE_BUFFER_TOKENS, BS, 0, frozen=frozen_a)
    print(f"{PREFIX} (N3b) {render(r_post)}", flush=True)
    check("N3b a pool write AFTER the transfer breaks BOTH post-reads "
          "(EQ + SLICE on that layer; reg counts the registry lookup, not "
          "the bytes) and NOT the frozen compare -- the r394i sporadic "
          "class, and the reason the live FM2 gate counts frozen=11/11 as "
          "the store verdict",
          r_post == (10, NL, NL, BS, "ptrs", NL, 10, NL, 1,
                     "150-150of301", ["L5 EQ", "L5 SLICE"]))

    # ---- N1: UNREGISTERED -- the stride-blind fallback ----
    reg.clear()
    sg["_UNREGISTERED_WARNED"] = False
    bundle_blind = torch.full((2, NL, BS, HS), 0xEE, dtype=torch.uint8)
    e0 = len(e01_calls)
    ok, err, out = wrap_call(seat_fn, bundle_blind, ptrs, slots_live, "cpu",
                             PAGE_BUFFER_TOKENS, D2H, TWO_HS,
                             block_size=BS, head_size=HS)
    show(out)
    got_line = picks(out, "fm2")
    check("N1a an UNREGISTERED pointer reads layers=0/11 views=0/11 "
          "frozen=0/11 -- never green, never a raise",
          ok and err is None and len(got_line) == 1
          and got_line[0].startswith(
              "[fm2] D2H layers=0/11 views=0/11 n=1152 form=ptrs "
              "readback=reg=0/11 slice=0/11 frozen=0/11 nz=1 "
              "blk=150-150of301 ")
          and got_line[0].endswith(UNREG4))
    check("N1b the shadow announced the C-contiguous fallback LOUDLY",
          picks(out, "r43xfer") == [UNREG_LINE])
    check("N1c the blind store moved NO true row at block 150 (0 of "
          f"{NL * BS:,}), equals the from-ptr law's prediction, and "
          "reconstructed one from-ptr view per layer",
          bundle_true_block(bundle_blind, BLK_LIVE) == 0
          and torch.equal(bundle_blind, predict_d2h(flat, live_plan))
          and len(e01_calls) - e0 == NL)

    # ---- N2: the blind bundle under the two probes ----
    rec, fmt, canon, ptrs, page_buffer = stock_register(views)
    del rec, canon
    check("N2a the re-register republishes the 11 certified views",
          int(fmt) == TWO_HS and page_buffer == PAGE_BUFFER_TOKENS
          and len(reg) == NL)
    with open(args.r416, "rb") as fh:
        r416_bytes = fh.read()
    ns416 = {"__name__": "r416_probe_det"}
    out416 = io.StringIO()
    with contextlib.redirect_stdout(out416):
        exec(compile(r416_bytes.decode("utf-8"), args.r416, "exec"), ns416)
    ns416["_FM_TFP"] = to._tensor_from_ptr
    check("N2b the committed r416 overlay execs INERT beside the installed "
          "r420 wrap (its installer sees the same _arc_fm_wrap_mark and "
          "returns already -- no print, no rebind; the double-exec class "
          "the r416 seat proof exercises, harmless here by the mark law)",
          out416.getvalue().strip() == ""
          and to.multi_layer_kv_transfer is ns["_fm_wrap"])
    r416 = ns416["_fm_verify"](bundle_blind, ptrs, slots_live, "cpu",
                               PAGE_BUFFER_TOKENS, BS, 0)
    r420v = ns["_fm_verify"](bundle_blind, ptrs, slots_live, "cpu",
                             PAGE_BUFFER_TOKENS, BS, 0)
    print(f"{PREFIX} (N2) the r416 twin over the blind bundle: eq={r416[0]}/"
          f"{r416[2]} views={r416[1]}/{r416[2]} fails={r416[5]}", flush=True)
    print(f"{PREFIX} (N2) the r420 verify over the blind bundle: "
          f"{render(r420v)}", flush=True)
    check("N2c the committed r416 twin reads 11/11 GREEN over the blind "
          "bundle -- the r394i FM2 line shape, reproduced over bytes where "
          "no row is the engine's",
          r416 == (NL, NL, NL, BS, "ptrs", []))
    check("N2d the r420 verify reads the SAME bundle RED (EQ + SLICE on "
          "every layer) -- the probe the live leg rides",
          r420v == (0, NL, NL, BS, "ptrs", NL, 0, 0, 1, "150-150of301",
                    ["L0 EQ", "L0 SLICE", "L1 EQ", "L1 SLICE"]))

    # ---- the receiving pool (the source pool is released first) ----
    reg.clear()
    del (flat, views, bundle, bundle_live, bundle_a, bundle_blind, frozen_a,
         ptrs, pages4, slots_live, slots_zero)
    gc.collect()
    flat_r = build_backing(0x5A)
    views_r = layer_views(flat_r)
    rec_r, fmt_r, canon_r, ptrs_r, pb_r = stock_register(views_r)
    del rec_r, canon_r
    check("P4 the receiving pool registers through the same path "
          "(11 keys, the TRUE pitch)",
          int(fmt_r) == TWO_HS and pb_r == PAGE_BUFFER_TOKENS
          and len(reg) == NL
          and all(tuple(reg[v.data_ptr()].stride()) == (PAGE_PITCH, ROW, HS, 1)
                  for v in views_r))
    pred = build_backing(0x5A)  # the prediction: residue + the true writes

    # ---- T4: H2D at the live shape ----
    slots_live = torch.tensor([BLK_LIVE * BS + t for t in range(BS)],
                              dtype=torch.long)
    src_live = torch.empty((2, NL, BS, HS), dtype=torch.uint8)
    for lay in range(NL):
        w = want_block(lay, BLK_LIVE)
        src_live[0, lay] = w[:, :HS]
        src_live[1, lay] = w[:, HS:]
    e0 = len(e01_calls)
    ok, err, out = wrap_call(seat_fn, src_live, ptrs_r, slots_live, "cpu",
                             PAGE_BUFFER_TOKENS, H2D, TWO_HS,
                             block_size=BS, head_size=HS)
    show(out)
    write_true(pred, live_plan)
    check("T4a the H2D line at the live shape is exact -- reg 11/11, slice "
          "11/11, frozen=0/0, nz=1 -- with zero from-ptr reconstructions",
          ok and err is None and picks(out, "fm3") == [FM3_150]
          and not stray(out) and not picks(out, "fmreg")
          and len(e01_calls) - e0 == 0)
    check("T4b the load restored EVERY row and the WHOLE 2,074,558,464-"
          "byte backing equals residue + exactly the true-law writes (the "
          "non-KV rows and other super-pages untouched)",
          sum(rows_true_block(flat_r, lay, BLK_LIVE) for lay in range(NL))
          == NL * BS and torch.equal(flat_r, pred))

    # ---- T5: H2D, the 64-slot plan with padding + a skip prefix ----
    src_p = torch.full((2, NL, 67, HS), 0xEE, dtype=torch.uint8)
    for i, (blk, tok) in enumerate(valid_plain):
        for lay in range(NL):
            src_p[0, lay, 4 + i] = want_row(lay, blk, tok)[:HS]
            src_p[1, lay, 4 + i] = want_row(lay, blk, tok)[HS:]
    ok, err, out = wrap_call(seat_fn, src_p, ptrs_r, slots_in, "cpu",
                             PAGE_BUFFER_TOKENS, H2D, TWO_HS,
                             block_size=BS, head_size=HS,
                             skip_prefix_n_tokens=3)
    show(out)
    write_true(pred, valid_plain)
    check("T5 the fragmented H2D reads exact (n=61, blk=0-300of301), every "
          "valid row restored, and the whole backing equals the law",
          ok and err is None and picks(out, "fm3") == [FM3_PLAN]
          and not stray(out) and rows_true(flat_r, valid_plain) == NL * n_val
          and torch.equal(flat_r, pred))
    del src_p

    # ---- N4: the BLIND load ----
    slots_b = torch.tensor([BLK_BLIND * BS + t for t in range(BS)],
                           dtype=torch.long)
    src_b = torch.empty((2, NL, BS, HS), dtype=torch.uint8)
    for lay in range(NL):
        w = want_block(lay, BLK_BLIND)
        src_b[0, lay] = w[:, :HS]
        src_b[1, lay] = w[:, HS:]
    # N4b's zero is measured against the PRE-LOAD state: the r414 fill
    # walks (i*37) % NB blocks and i=2 lands block 74 -- the fill slot
    # (74, 542) sits in T5's plan, so the FIXED path already holds NL
    # true rows of block 74 before the blind load runs (attempt 1's
    # honest FAIL: the check counted them as restored).
    pre_b = sum(rows_true_block(flat_r, lay, BLK_BLIND)
                for lay in range(NL))
    reg.clear()
    ok, err, out = wrap_call(seat_fn, src_b, ptrs_r, slots_b, "cpu",
                             PAGE_BUFFER_TOKENS, H2D, TWO_HS,
                             block_size=BS, head_size=HS)
    show(out)
    got_line = picks(out, "fm3")
    check("N4a the blind load reads layers=0/11 views=0/11 (RED) and the "
          "once-only fallback line does NOT repeat",
          ok and err is None and len(got_line) == 1
          and got_line[0].startswith(
              "[fm3] H2D layers=0/11 views=0/11 n=1152 form=ptrs "
              "readback=reg=0/11 slice=0/11 frozen=0/0 nz=1 "
              "blk=74-74of301 ")
          and got_line[0].endswith(UNREG4)
          and not picks(out, "r43xfer"))
    check(f"N4b the blind load restored NONE of block 74's {NL * BS:,} "
          f"rows beyond the {pre_b} the T5 plan's fill slot already "
          "held true (pre_b < the full block: never vacuous)",
          pre_b < NL * BS
          and sum(rows_true_block(flat_r, lay, BLK_BLIND)
                  for lay in range(NL)) == pre_b)
    q, seg, trow = decode_victim(0, BLK_BLIND, 0)
    print(f"{PREFIX} (N4) the load of (layer 0, block {BLK_BLIND}, token 0) "
          f"landed at super-page {q}, segment {seg}, token row {trow}",
          flush=True)
    r416b = ns416["_fm_verify"](src_b, ptrs_r, slots_b, "cpu",
                                PAGE_BUFFER_TOKENS, BS, 0)
    check("N4c the committed r416 twin reads 11/11 GREEN over that pool -- "
          "the r394i FM3 22/22 shape, reproduced over a load that restored "
          "NOTHING",
          r416b == (NL, NL, NL, BS, "ptrs", []))
    rec_r, fmt_r, canon_r, ptrs_r, pb_r = stock_register(views_r)
    del rec_r, canon_r
    r420b = ns["_fm_verify"](src_b, ptrs_r, slots_b, "cpu",
                             PAGE_BUFFER_TOKENS, BS, 0)
    write_blind(pred, [(BLK_BLIND, t) for t in range(BS)])
    check("N4d the r420 verify reads the SAME load RED, and the whole "
          "backing equals the from-ptr law's prediction (the true rows of "
          "blocks 0-3/150/300 untouched)",
          len(reg) == NL
          and r420b == (0, NL, NL, BS, "ptrs", NL, 0, 0, 1, "74-74of301",
                        ["L0 EQ", "L0 SLICE", "L1 EQ", "L1 SLICE"])
          and torch.equal(flat_r, pred))

    # ---- N5: the empty valid set ----
    bundle_e = torch.full((2, NL, BS, HS), 0xEE, dtype=torch.uint8)
    ok, err, out = wrap_call(seat_fn, bundle_e, ptrs_r,
                             torch.full((BS,), -1, dtype=torch.long), "cpu",
                             PAGE_BUFFER_TOKENS, D2H, TWO_HS,
                             block_size=BS, head_size=HS)
    show(out)
    check("N5 an empty valid set prints [fmskip] alone (no compare line) "
          "and touches nothing",
          ok and err is None
          and picks(out, "fmskip") == ["[fmskip] D2H empty valid set"]
          and not picks(out, "fm2") and not picks(out, "fm3")
          and bool((bundle_e == 0xEE).all()))

    # ---- N6: the fail-loud shape refusal survives the wrap ----
    ok, err, out = wrap_call(seat_fn, bundle_e, ptrs_r, slots_live, "cpu",
                             PAGE_BUFFER_TOKENS + BS, D2H, TWO_HS,
                             block_size=BS, head_size=HS)
    show(out)
    check("N6 a geometry disagreement still raises through the wrap "
          "(ValueError, arc r418) -- the probe adds capture, never behavior",
          not ok and err is not None and "arc r418" in err)

    print(f"{PREFIX} checks={CHECKS} fails={len(FAILS)} {FAILS}", flush=True)
    if FAILS:
        print("R420_PROBEPROOF_FAIL", flush=True)
        return 1
    print(f"R420_PROBEPROOF_OK checks={CHECKS} fails=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
