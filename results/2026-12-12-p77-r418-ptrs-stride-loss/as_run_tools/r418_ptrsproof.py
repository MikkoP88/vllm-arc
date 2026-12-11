#!/usr/bin/env python3
"""r418 - the ptrs-form stride-loss proof: the TENTH DEFECT.

The p2-SALAD hunt (r394h/r394i: pass-2 garbage with ZERO draft
acceptance while every presence gate read green and FM2/FM3 came back
byte-true) closed on a code conviction. This run turns it into banked
bytes. The chain, every link from tagged/tracked/banked sources:

  1. the stock XPU connector (lmcache v0.5.6 xpu_connectors.py:130) keeps
     only the ADDRESSES of the certified kit views --
     kv_cache_pointers.numpy()[:] = [t.data_ptr() for t in kv_caches] --
     and hands that uint64 pointer tensor to multi_layer_kv_transfer
     (9 positional args, no stride). The live form is always ptrs (the
     r394i bank: form=ptrs 22/22).
  2. the shadow's ptrs branch rebuilt each layer with _tensor_from_ptr,
     whose e01 form (e01-xpu-platform-ops.patch) is the C-contiguous
     stride product: page pitch BS*TWO*HS = 589,824.
  3. the qwen4 attention pool is BLNHC: per-layer bases 589,824 apart
     inside a super-page of pitch 6,893,568 (the r410/r409b bank).
  => transfer address'(l, p, t) = base + (l + p)*589,824 + t*512 -- the
     engine's address(l, p, t) only at p == 0. Every other page of every
     store and every load addresses foreign rows, SELF-CONSISTENTLY.
  4. why every prior proof missed it: r414 proved the strided pool in the
     LIST form and the ptr branch on a DENSE pool -- never the product
     the engine runs. The r416 FM probe re-reads through the SAME
     from-ptr view the transfer used -> green over the wrong rows.

The fix under test (the working-tree kit files, shipped to /work/kit):
the detector publishes the certified page views keyed by data pointer at
register time; the shadow's ptrs branch consumes them (shape-guarded,
with a loud C-contiguous fallback for unregistered pointers).

Capture points (a FAIL names the boundary it fired at):
  (0)   the installed bytes census -- the e01 stride law, the connector's
        pointer fill, the pre-fix kit, the address table
  (1)   the route (the wheel hook installs the shadow)
  CP0   the pool ground truth + the address algebra
  (2)   the REAL stock register path (permute recovery -> discover ->
        pointer fill) on the exact banked geometry
  CP1   list-form D2H control (byte-true -- the r414 result reproduced)
  CP2   ptrs-form D2H: the store CONVICTION (the whole bundle equals the
        from-ptr law's prediction)
  CP3   ptrs-form H2D: the load CONVICTION (the whole 2 GB backing
        equals the law's prediction; page 0 alone restored)
  CP4   the FM twins over the wrong bytes: FM2 green; the multi-block
        FM3 reads 1/11 (the misaddressed writes collide across layers);
        the LIVE-SHAPE twin (one block per chunk, n = 1152) restores
        nothing and reads 11/11 green -- the r394i blind spot
  CP5   dense-pool ptrs control (byte-true -- why the dense lanes were
        always immune)
  THE FIX --
  CP6   fixed ptrs D2H byte-true on both register forms, md5 == list
  CP7   fixed ptrs H2D byte-true, whole backing, non-KV rows untouched
        (+ the FM twin reads RED over the fixed pool: the probe's own
        view is the stride-blind one)
  CP8   dense class behavior-preserving (md5 == the installed shadow's)
  CP9   unregistered pointer: loud fallback, byte-true on a dense pool
  CP10 registered shape mismatch: ValueError (fail-loud)
  CP11 non-TWO_HS pass-through unchanged

Scope (honest): a CPU backing in a transient container -- no engine
boot, no GPU. The stride lines are device-independent arithmetic; strided
advanced indexing on a live XPU pool is proven by the next live leg.
"""

# Standard
import contextlib
import hashlib
import importlib
import importlib.util
import inspect
import io
import os
import sys

# Third Party
import torch

# First Party
from lmcache.lmcache_native import EngineKVFormat, TransferDirection

FAILS = []
CHECKS = 0

KIT_DIR = "/work/kit"
# the working-tree fix under test (shipped bytes must be exactly these)
KIT_MD5 = {
    "lmc_kvfmt_detector.py": "563832177444610436af5d15639ed46c",
    "lmc_twohs_transfer.py": "6c4dd9f4372b895a8bfa7811b3ab9619",
}
# the image's kit (the r412 bytes the p74r image was built with)
PRE_FIX_MD5 = {
    "lmc_kvfmt_detector.py": "ed68d3793e481417bd5cfd8977b88169",
    "lmc_twohs_transfer.py": "51c89c6374d3e47d1fa37e1a73f63f7d",
}

# the exact r409b/r394g banked geometry (never re-derived here): raw
# pool dim-4 (301, 1, 1152, 512) uint8, 11 per-layer views aliasing ONE
# 2,074,558,464-byte backing at bases L*589,824 (the BLNHC law: layers
# packed within each block super-page of pitch 6,893,568).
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


def check(name, ok):
    global CHECKS
    CHECKS += 1
    tag = "PASS" if ok else "FAIL"
    print(f"[r418proof] {tag} {name}", flush=True)
    if not ok:
        FAILS.append(name)


def call_xfer(fn, *a, **kw):
    """One REAL seam call; a raise records as a named FAIL with the repr
    (never a hidden skip) and the run continues."""
    try:
        fn(*a, **kw)
        return True, None
    except Exception as exc:  # noqa: BLE001
        return False, repr(exc)


def md5_bytes(raw):
    return hashlib.md5(raw).hexdigest()


def md5_file(path):
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def load_file(name, path):
    """The p41b exec_module pattern the wheel hook itself uses: a
    standalone file-loaded module (never package-importable)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tw_row():
    """The two-axis (2, HS) pattern -- ONE law shared by the ground-truth
    fill and every verification (the CP0b algebra gate)."""
    two = torch.arange(2, dtype=torch.int64).view(2, 1)
    hs = torch.arange(HS, dtype=torch.int64).view(1, HS)
    return two * 131 + hs


def pat_row(lay, blk, tok, add):
    """The per-token row (2, HS) as plane-major ROW bytes: add=0 the CP0
    ground truth; add=0x5A the receiving engine's residue."""
    base = (lay * 251 + blk * 7 + tok * 3) & 0xFF
    return ((base ^ tw_row()) + add) & 0xFF


def build_backing(add):
    """The shared pool backing, filled with the per-element pattern law:
    byte(lay, b, n, two, hs) = ((lay*251 + b*7 + n*3) ^ (two*131 + hs)
    + add) & 0xFF. (r418: the WHOLE backing is pre-filled with the
    residue byte first, so the non-KV rows -- and any stray write
    anywhere in the 2 GB -- are detectable; r414 left them
    uninitialized.)"""
    flat = torch.empty(BACKING_BYTES, dtype=torch.uint8)
    flat.fill_(add)
    tok = torch.arange(BS, dtype=torch.int64)
    twp = tw_row()
    for b in range(NB):
        page = flat[b * PAGE_PITCH:(b + 1) * PAGE_PITCH]
        for lay in range(NL):
            seg = page[lay * LAYER_SPAN:(lay + 1) * LAYER_SPAN]
            base = (lay * 251 + b * 7 + tok * 3) & 0xFF
            byt = ((base.view(BS, 1, 1) ^ twp.view(1, 2, HS)) + add) & 0xFF
            seg.copy_(byt.reshape(BS * ROW).to(torch.uint8))
    return flat


def layer_views(flat):
    """The 11 per-layer kit views over ONE backing -- the r410 producing
    branch: raw (NB, 1, BS, ROW) with the singleton axis at the torch
    natural stride bs*row, then unflatten(3, (2, HS)).permute(0, 2, 1,
    3, 4) -> the CANONICAL register form (NB, BS, 1, TWO, HS)."""
    out = []
    for lay in range(NL):
        raw = flat[lay * LAYER_SPAN:].as_strided(
            (NB, 1, BS, ROW), (PAGE_PITCH, LAYER_SPAN, ROW, 1)
        )
        out.append(raw.unflatten(3, (2, HS)).permute(0, 2, 1, 3, 4))
    return out


def true_row(flat, lay, blk, tok):
    """The engine's own byte law for the addressed row (the wheel's
    flash_attn slot row: base L*LAYER_SPAN + P*PAGE_PITCH + N*ROW)."""
    off = lay * LAYER_SPAN + blk * PAGE_PITCH + tok * ROW
    return flat[off:off + ROW].clone()


def want_row(lay, blk, tok):
    return pat_row(lay, blk, tok, 0).reshape(ROW).to(torch.uint8)


def residue_row(lay, blk, tok):
    return pat_row(lay, blk, tok, 0x5A).reshape(ROW).to(torch.uint8)


def xfer_offset(lay, blk, tok):
    """The installed ptrs-form law: the C-contiguous from-ptr view over
    each layer base -- page pitch LAYER_SPAN instead of PAGE_PITCH."""
    return (lay + blk) * LAYER_SPAN + tok * ROW


def decode_victim(lay, blk, tok):
    """Decode a from-ptr offset into the ENGINE's coordinates (super-page,
    segment, token row); segment NL (11) is the super-page's non-KV
    rows -- 13,464 rows per super-page, 11 x 1152 of KV."""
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


def predict_d2h(flat, plain):
    """The bundle the from-ptr law predicts: every stored row is the
    C-contiguous (l + p) read of the source pool."""
    pred = torch.empty((2, NL, len(plain), HS), dtype=torch.uint8)
    for i, (blk, tok) in enumerate(plain):
        for lay in range(NL):
            off = xfer_offset(lay, blk, tok)
            row = flat[off:off + ROW]
            pred[0, lay, i] = row[:HS]
            pred[1, lay, i] = row[HS:]
    return pred


def predict_load(plain, fixed):
    """The receiving backing after a load: residue + the writes one law
    or the other addresses, replayed in the shadow's own order
    (layer-major)."""
    pred = build_backing(0x5A)
    for lay in range(NL):
        for blk, tok in plain:
            off = (lay * LAYER_SPAN + blk * PAGE_PITCH + tok * ROW
                   if fixed else xfer_offset(lay, blk, tok))
            pred[off:off + ROW] = want_row(lay, blk, tok)
    return pred


# ---- the r416 FM probe's readback, VERBATIM (its ptrs branch) ----
_FM_TFP = None


def _fm_raw(t):
    """Flatten -> cpu -> contiguous -> raw bytes (any dtype; fp8 is 1 byte,
    bf16 reinterprets to 2x uint8 -- byte-true for equality either way)."""
    f = t.detach().reshape(-1).to("cpu").contiguous()
    return f.view(torch.uint8).numpy().tobytes()


def _fm_verify(key_value, key_value_ptrs, slot_mapping, paged_memory_device,
               page_buffer_size, block_size, skip_prefix_n_tokens):
    """Re-read the pool rows the transfer just moved and byte-compare them
    against the key_value rows, per layer, mirroring the shadow's own
    geometry line-for-line (the r416 FM probe body)."""
    kv_device = key_value.device
    slots_kv = slot_mapping.to(dtype=torch.long).to(kv_device)
    valid_mask_kv = slots_kv >= 0
    if skip_prefix_n_tokens > 0:
        valid_mask_kv[:skip_prefix_n_tokens] = False
    if not bool(valid_mask_kv.any()):
        return None
    valid_slots = slots_kv[valid_mask_kv].to(paged_memory_device)
    num_layers = int(key_value.size(1))
    hidden_size = int(key_value.size(3))
    num_blocks = page_buffer_size // block_size
    layer_shape = (num_blocks, block_size, 2, hidden_size)
    block_indices = valid_slots // block_size
    block_offsets = valid_slots % block_size
    eq_ok = 0
    view_ok = 0
    form = "list" if isinstance(key_value_ptrs, list) else "ptrs"
    fails = []
    for layer_id in range(num_layers):
        try:
            if isinstance(key_value_ptrs, list):
                paged = key_value_ptrs[layer_id]
                if tuple(paged.shape) != layer_shape:
                    base_ptr = int(paged.data_ptr())
                    paged = paged.reshape(layer_shape)
                    if int(paged.data_ptr()) != base_ptr:
                        fails.append(f"L{layer_id} RESHAPE-COPY")
                        continue
            else:
                ptr = int(key_value_ptrs[layer_id].item())
                paged = _FM_TFP(ptr, layer_shape, key_value.dtype,
                                paged_memory_device)
            view_ok += 1
            got = paged[block_indices, block_offsets, :, :].to(
                kv_device, non_blocking=False).transpose(0, 1)
            dest = key_value[:, layer_id, valid_mask_kv, :]
            if hashlib.md5(_fm_raw(got)).digest() == hashlib.md5(_fm_raw(dest)).digest():
                eq_ok += 1
            else:
                fails.append(f"L{layer_id} EQ")
        except Exception as e:  # noqa: BLE001
            fails.append(f"L{layer_id} {e!r}")
    return eq_ok, view_ok, num_layers, int(valid_slots.numel()), form, fails[:4]


def fm_line(tag, r):
    return (f"[{tag}] layers={r[0]}/{r[2]} views={r[1]}/{r[2]} n={r[3]} "
            f"form={r[4]} fails={r[5]}")


def main():
    global _FM_TFP
    plan = make_plan()
    plain = [(s // BS, s % BS) for s in plan]
    n = len(plan)
    n_rows = NL * n
    zeros = sum(1 for blk, _ in plain if blk == 0)  # page-0 slots
    print(f"[r418proof] torch {torch.__version__} geometry NB={NB} BS={BS} "
          f"HS={HS} L={NL} pitch={PAGE_PITCH} layer_span={LAYER_SPAN} "
          f"slots={n} page0_slots={zeros}", flush=True)

    # ---- (1) THE ROUTE: the installed symbol through the wheel hook ----
    from vllm_gaudi.xpu.platform import _install_wheel_hooks
    _install_wheel_hooks()
    to = importlib.import_module("lmcache.v1.platform.torch_ops")
    installed = getattr(to, "multi_layer_kv_transfer", None)
    qual = getattr(installed, "__qualname__", "?")
    check("(1) the shadow installs through the wheel hook "
          f"(qualname={qual})", qual == "_arc_multi_layer_kv_transfer")
    g = installed.__globals__ if installed is not None else {}

    # ---- (0) THE INSTALLED BYTES ----
    import vllm_gaudi
    from lmcache.v1.gpu_connector import xpu_connectors as xc
    from lmcache.v1.platform.devices.xpu.device_ops import XpuDeviceOps
    kit_root = os.path.join(os.path.dirname(vllm_gaudi.__file__), "xpu",
                            "patches", "lmcint")
    got_md5 = {name: md5_file(os.path.join(kit_root, name)) for name in PRE_FIX_MD5}
    check("(0a) the image's installed kit is the PRE-FIX r412 pair "
          f"(md5 {got_md5})", got_md5 == PRE_FIX_MD5)
    inst_src = inspect.getsource(installed) if installed is not None else ""
    check("(0b) the installed shadow's ptrs branch is the bare "
          "_TENSOR_FROM_PTR call (the stride-blind reconstruction)",
          "paged = _TENSOR_FROM_PTR(ptr, layer_shape, key_value.dtype, "
          "paged_memory_device)" in inst_src and "_arc_page_view" not in inst_src)
    print(f"[r418proof] (0b) installed shadow source "
          f"md5={md5_bytes(inst_src.encode())} live-globals "
          f"_ORIG={getattr(g.get('_ORIG'), '__qualname__', None)} "
          f"_TENSOR_FROM_PTR="
          f"{getattr(g.get('_TENSOR_FROM_PTR'), '__qualname__', None)}",
          flush=True)

    e01 = getattr(XpuDeviceOps, "tensor_from_ptr", None)
    check("(0c) the installed XpuDeviceOps carries the e01 tensor_from_ptr",
          e01 is not None)
    e01_src = inspect.getsource(e01) if e01 is not None else ""
    print(f"[r418proof] (0c) e01 XpuDeviceOps.tensor_from_ptr source "
          f"md5={md5_bytes(e01_src.encode())}", flush=True)
    for line in e01_src.splitlines():
        print(f"    {line}", flush=True)

    conn = xc.VLLMPagedMemXPUConnectorV2
    ip_src = inspect.getsource(conn._initialize_pointers)
    to_src = inspect.getsource(conn.to_gpu)
    from_src = inspect.getsource(conn.from_gpu)
    fill = "kv_cache_pointers.numpy()[:] = [t.data_ptr() for t in kv_caches]"
    check("(0d) the stock XPU register keeps only the ADDRESSES (the "
          "uint64 pointer fill at xpu_connectors.py:130)",
          fill in ip_src and "torch.uint64" in ip_src)
    check("(0e) stock to_gpu AND from_gpu hand the POINTER TENSOR to the "
          "op -- the connector's on-device uint64 copy, 9 positional "
          "args, never a stride (offline twin: the same uint64 on cpu)",
          "kv_cache_pointers," in to_src and "kv_cache_pointers," in from_src
          and "kv_cache_pointers_on_gpu" in ip_src
          and "block_stride_elems" not in to_src
          and "block_stride_elems" not in from_src)
    print("    ---- stock xpu_connectors.py _initialize_pointers ----", flush=True)
    for line in ip_src.splitlines():
        print(f"    {line}", flush=True)
    for tag, src in (("to_gpu", to_src), ("from_gpu", from_src)):
        lines = src.splitlines()
        hits = [k for k, line in enumerate(lines) if "multi_layer_kv_transfer(" in line]
        for k in hits:
            print(f"    ---- stock xpu_connectors.py {tag} call site ----",
                  flush=True)
            for line in lines[max(0, k - 2):k + 13]:
                print(f"    {line}", flush=True)

    # ---- the offline resolver stand-in (a capture point, not a claim) ----
    # _tensor_from_ptr resolves the device ops at CALL time
    # (from lmcache.v1.platform import resolve_device_ops), so the
    # package attribute redirects it. The stand-in forwards EVERY op to
    # the stock CPU device ops except tensor_from_ptr, which runs the
    # installed e01 XPU method on the CPU backing: its stride lines are
    # pure shape arithmetic (device-independent); the only device touch
    # is the storage construction, fed device=cpu here.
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
    _FM_TFP = to._tensor_from_ptr

    # ---- CP0: the pool ground truth ----
    flat = build_backing(0)
    views = layer_views(flat)
    storage_id = flat.untyped_storage().data_ptr()
    ok0 = (views[0].data_ptr() == flat.data_ptr()
           and all(views[lay].data_ptr() == flat.data_ptr() + lay * LAYER_SPAN
                   for lay in range(NL))
           and all(views[lay].untyped_storage().data_ptr() == storage_id
                   for lay in range(NL))
           and tuple(views[0].shape) == (NB, BS, 1, 2, HS)
           and tuple(views[0].stride()) == (PAGE_PITCH, ROW, LAYER_SPAN, HS, 1))
    check("CP0a the 11 per-layer views alias ONE backing at bases "
          "L*LAYER_SPAN (the r410 banked form; page pitch 6,893,568)",
          ok0)
    samples = [(lay, b, t) for lay in (0, 5, 10) for b in (0, 150, 300)
               for t in (0, 1, 511, 1151)]
    ok_alg = all(torch.equal(true_row(flat, lay, b, t), want_row(lay, b, t))
                 for (lay, b, t) in samples)
    check("CP0b the sampled rows read the per-element pattern law (the "
          "algebra gate every later comparison rides)", ok_alg)
    print(f"[r418proof] CP0 ground-truth backing md5={md5_bytes(flat.numpy())} "
          f"samples={len(samples)}", flush=True)

    # ---- (2) THE REAL STOCK REGISTER PATH ----
    from lmcache.utils import EngineType
    from lmcache.v1.gpu_connector import gpu_connectors as gc_mod
    from lmcache.v1.gpu_connector.utils import (get_block_size, get_num_blocks,
                                                normalize_kv_and_discover_format)

    def stock_register(vlist):
        """The connector's register path, same calls: the permute
        recovery (gpu_connectors.py:145), discover, and the uint64
        pointer fill (xpu_connectors.py:130-141). The stock order is
        recovery -> fill -> discover; the replay fills after discover --
        the two commute, every step preserves data_ptr."""
        rec = gc_mod.attempt_permute_to_contiguous_view(list(vlist))
        fmt, canon = normalize_kv_and_discover_format(rec, EngineType.VLLM)
        ptrs = torch.empty(NL, dtype=torch.uint64, device="cpu")
        ptrs.numpy()[:] = [t.data_ptr() for t in rec]
        page_buffer = get_num_blocks(canon, fmt) * get_block_size(canon, fmt)
        return rec, fmt, canon, ptrs, page_buffer

    rec, fmt, canon, ptrs, page_buffer = stock_register(views)
    check("(2a) the REAL stock register path rediscovers TWO_HS at "
          "NB=301 BS=1152 (page_buffer_size the token-unit law)",
          int(fmt) == TWO_HS and page_buffer == PAGE_BUFFER_TOKENS
          and tuple(rec[0].shape) == (NB, 1, BS, 2, HS)
          and rec[0].data_ptr() == views[0].data_ptr())
    check("(2b) the register hands the op a uint64 POINTER TENSOR -- not "
          "the list (the live form: r394i form=ptrs 22/22)",
          not isinstance(ptrs, list) and ptrs.dtype == torch.uint64
          and [int(x) for x in ptrs] == [v.data_ptr() for v in views])

    # the two stride laws, side by side, over the SAME base address
    p_fp = to._tensor_from_ptr(int(ptrs[0].item()), (NB, BS, 2, HS),
                               torch.uint8, "cpu")
    p_true = canon[0].reshape(NB, BS, 2, HS)
    check("(0f) the e01 from-ptr view carries the C-contiguous pitch "
          f"{LAYER_SPAN} while the true page view carries {PAGE_PITCH} "
          "(same base address, same shape)",
          tuple(p_fp.stride()) == (LAYER_SPAN, ROW, HS, 1)
          and tuple(p_true.stride()) == (PAGE_PITCH, ROW, HS, 1)
          and p_fp.data_ptr() == p_true.data_ptr()
          and tuple(p_fp.shape) == tuple(p_true.shape))
    check("(0g) the offline stand-in is ON the live _tensor_from_ptr "
          "route (the e01 method executed)", len(e01_calls) > 0)
    cpu_fp = real_resolve("cpu").tensor_from_ptr(
        int(ptrs[0].item()), (NB, BS, 2, HS), torch.uint8, torch.device("cpu"))
    check("(0h) the STOCK CPU device's tensor_from_ptr yields the SAME "
          "contiguous strides (the conviction rides on no stand-in)",
          tuple(cpu_fp.stride()) == (LAYER_SPAN, ROW, HS, 1))
    print("[r418proof] (0f) the address table (layer 0, token 0) -- "
          "byte offset from the pool base:", flush=True)
    for blk in (0, 1, 2, 150, 300):
        a = p_fp[blk, 0].data_ptr() - flat.data_ptr()
        b = p_true[blk, 0].data_ptr() - flat.data_ptr()
        print(f"    block {blk:>3}: from-ptr view {a:>12,} | true page "
              f"view {b:>12,} | {'SAME' if a == b else 'DIFFERENT'}",
              flush=True)

    slots = torch.tensor(plan, dtype=torch.long)

    # ---- CP1: the LIST-form D2H control (the r414 lane) ----
    bundle_l = torch.zeros((2, NL, n, HS), dtype=torch.uint8)
    ok, err = call_xfer(installed, bundle_l, list(rec), slots, "cpu",
                        PAGE_BUFFER_TOKENS, D2H, TWO_HS,
                        block_size=BS, head_size=HS)
    if err:
        print(f"[r418proof]   CP1 seam raised: {err}", flush=True)
    ok_list = bool(ok) and all(
        torch.equal(bundle_l[0, lay, i], want_row(lay, blk, tok)[:HS])
        and torch.equal(bundle_l[1, lay, i], want_row(lay, blk, tok)[HS:])
        for i, (blk, tok) in enumerate(plain) for lay in range(NL))
    check("CP1 the LIST-form D2H is byte-true (the r414 result "
          "reproduced on the connector's own recovered views)", ok_list)
    md5_list = md5_bytes(bundle_l.numpy())
    print(f"[r418proof] CP1 list-form bundle md5={md5_list}", flush=True)

    # ---- CP2: the PTRS-form D2H -- the store CONVICTION ----
    bundle_p = torch.full((2, NL, n, HS), 0xEE, dtype=torch.uint8)
    ok, err = call_xfer(installed, bundle_p, ptrs, slots, "cpu",
                        PAGE_BUFFER_TOKENS, D2H, TWO_HS,
                        block_size=BS, head_size=HS)
    if err:
        print(f"[r418proof]   CP2 seam raised: {err}", flush=True)
    pred_p = predict_d2h(flat, plain)
    true_ok = self_rows = coinc = 0
    cls = {"self": 0, "same super-page, foreign KV row": 0,
           "foreign super-page (KV)": 0, "non-KV rows": 0}
    shown = 0
    for i, (blk, tok) in enumerate(plain):
        for lay in range(NL):
            got = torch.cat((bundle_p[0, lay, i], bundle_p[1, lay, i]))
            q, seg, trow = decode_victim(lay, blk, tok)
            is_self = q == blk and seg == lay and trow == tok
            eq_true = int(torch.equal(got, want_row(lay, blk, tok)))
            true_ok += eq_true
            self_rows += int(is_self)
            coinc += eq_true * int(not is_self)
            if is_self:
                cls["self"] += 1
            elif seg == NL:
                cls["non-KV rows"] += 1
            elif q == blk:
                cls["same super-page, foreign KV row"] += 1
            else:
                cls["foreign super-page (KV)"] += 1
            if shown < 4 and blk == 150 and tok == 0:
                shown += 1
                print(f"[r418proof]   (layer {lay}, block {blk}, token {tok}) "
                      f"-> the stored bytes are super-page {q}, layer {seg}, "
                      f"token row {trow}", flush=True)
    print(f"[r418proof] CP2 ptrs-form D2H: rows={n_rows} true={true_ok} "
          f"self_addressed={self_rows} coincidental={coinc} classes={cls} "
          f"bundle md5={md5_bytes(bundle_p.numpy())}", flush=True)
    check("CP2a the ptrs-form D2H bundle equals the from-ptr law's "
          "prediction BYTE FOR BYTE (every stored row = the "
          "C-contiguous (l + p) read)", ok and torch.equal(bundle_p, pred_p))
    check("CP2b the engine's true rows come back ONLY where the law "
          "self-addresses (page 0) -- every block >= 1 row is foreign",
          true_ok == self_rows + coinc and self_rows == NL * zeros
          and true_ok < n_rows)

    # ---- CP3: the PTRS-form H2D -- the load CONVICTION ----
    flat2 = build_backing(0x5A)
    rec2, fmt2, canon2, ptrs2, pb2 = stock_register(layer_views(flat2))
    check("(2c) the receiving pool rediscovers identically",
          int(fmt2) == TWO_HS and pb2 == PAGE_BUFFER_TOKENS
          and [int(x) for x in ptrs2] == [v.data_ptr() for v in layer_views(flat2)])
    ok, err = call_xfer(installed, bundle_l, ptrs2, slots, "cpu",
                        PAGE_BUFFER_TOKENS, H2D, TWO_HS,
                        block_size=BS, head_size=HS)
    if err:
        print(f"[r418proof]   CP3 seam raised: {err}", flush=True)
    pred2 = predict_load(plain, fixed=False)
    restored0 = restored_other = residue_other = 0
    victims = set()
    for blk, tok in plain:
        for lay in range(NL):
            row = true_row(flat2, lay, blk, tok)
            if torch.equal(row, want_row(lay, blk, tok)):
                if blk == 0:
                    restored0 += 1
                else:
                    restored_other += 1
            elif blk != 0 and torch.equal(row, residue_row(lay, blk, tok)):
                residue_other += 1
            q, seg, trow = decode_victim(lay, blk, tok)
            if not (q == blk and seg == lay and trow == tok):
                victims.add((q, seg, trow))
    plan_blocks = {blk for blk, _ in plain}
    nonkv = sum(1 for v in victims if v[1] == NL)
    in_plan = sum(1 for v in victims if v[1] != NL and v[0] in plan_blocks)
    outside = sum(1 for v in victims if v[1] != NL and v[0] not in plan_blocks)
    print(f"[r418proof] CP3 ptrs-form H2D: page-0 rows restored={restored0}/"
          f"{NL * zeros}; block>=1 rows restored={restored_other} "
          f"still-residue={residue_other} of {n_rows - NL * zeros}; "
          f"foreign rows written={len(victims)} "
          f"(non-KV {nonkv}, plan-block pages {in_plan}, other pages "
          f"{outside})", flush=True)
    print(f"[r418proof]   e.g. the load of (layer 10, block 1, token 0) "
          f"landed at super-page/segment/row {decode_victim(10, 1, 0)} -- "
          "the super-page's non-KV rows", flush=True)
    check("CP3a the ptrs-form load transforms the WHOLE "
          f"{BACKING_BYTES:,}-byte backing exactly as the from-ptr law "
          "predicts (byte for byte)", ok and torch.equal(flat2, pred2))
    check("CP3b the engine's own rows are restored ONLY at page 0; every "
          "block >= 1 row still holds its receiving residue",
          restored0 == NL * zeros and restored_other == 0
          and residue_other == n_rows - NL * zeros)
    check("CP3c the misaddressed writes clobbered FOREIGN rows -- other "
          "layers, other super-pages, and the non-KV rows (the "
          "cross-request class)",
          len(victims) > 0 and outside > 0 and nonkv > 0)

    # ---- CP4: the FM twins (the r416 readback) over the wrong bytes ----
    r2 = _fm_verify(bundle_p, ptrs, slots, "cpu", PAGE_BUFFER_TOKENS, BS, 0)
    print(fm_line("fm2", r2), flush=True)
    check("CP4a the FM2 twin reads GREEN over the CP2 bundle -- the probe "
          "re-reads through the transfer's own wrong view",
          r2[0] == NL and r2[5] == [] and true_ok < n_rows)
    r3 = _fm_verify(bundle_l, ptrs2, slots, "cpu", PAGE_BUFFER_TOKENS, BS, 0)
    print(fm_line("fm3", r3), flush=True)
    check("CP4b the multi-block FM3 twin reads 1/11 -- the TOP layer "
          "alone: the misaddressed writes also COLLIDE ACROSS LAYERS "
          "(layer L's block b row and layer L's block b' row share one "
          "address whenever L + b == L' + b' at equal token offsets; the "
          "later layer wins) -- a second consequence the live chunk "
          "hides", r3[0] == 1 and restored_other == 0)

    # ---- CP4c: the LIVE-SHAPE twin -- one block per chunk (n = 1152) ----
    blk_live = 150
    slots_live = torch.tensor([blk_live * BS + t for t in range(BS)],
                              dtype=torch.long)
    bundle_live = torch.empty((2, NL, BS, HS), dtype=torch.uint8)
    for lay in range(NL):
        w = torch.stack([want_row(lay, blk_live, t) for t in range(BS)])
        bundle_live[0, lay] = w[:, :HS]
        bundle_live[1, lay] = w[:, HS:]
    ok, err = call_xfer(installed, bundle_live, ptrs2, slots_live, "cpu",
                        PAGE_BUFFER_TOKENS, H2D, TWO_HS,
                        block_size=BS, head_size=HS)
    if err:
        print(f"[r418proof]   CP4c seam raised: {err}", flush=True)
    restored_live = sum(
        int(torch.equal(true_row(flat2, lay, blk_live, t),
                        want_row(lay, blk_live, t)))
        for lay in range(NL) for t in range(BS))
    hit = sorted({(q, seg) for lay in range(NL) for t in range(BS)
                  for q, seg, _ in [decode_victim(lay, blk_live, t)]})
    print(f"[r418proof] CP4c live-shape load (block {blk_live}, n={BS}): "
          f"engine rows restored={restored_live} of {NL * BS}; the bytes "
          f"landed in super-page/segment {hit}", flush=True)
    r4 = _fm_verify(bundle_live, ptrs2, slots_live, "cpu", PAGE_BUFFER_TOKENS,
                    BS, 0)
    print(fm_line("fm3", r4), flush=True)
    check("CP4c-1 the live-shape load restores NONE of the engine's "
          f"{NL * BS:,} rows (11 layers x 1152 tokens of block "
          f"{blk_live}) -- the bytes land in another request's "
          "super-page (the cross-request KV corruption)",
          ok and restored_live == 0
          and all(h != (blk_live, lay) for h in hit for lay in range(NL)))
    check("CP4c-2 the FM3 twin reads 11/11 GREEN over that pool -- the "
          "r394i bank's 22/22 shape, reproduced over a load that "
          "restored NOTHING (the blind spot, closed)",
          r4[0] == NL and r4[5] == [])
    del flat2, pred2, rec2, canon2, ptrs2

    # ---- CP5: the dense-pool ptrs control (the dense lanes) ----
    twp = tw_row()
    dense_pools = []
    for lay in range(NL):
        p = torch.empty((NB, BS, 2, HS), dtype=torch.uint8)
        for b in range(NB):
            base = (lay * 251 + b * 7
                    + torch.arange(BS, dtype=torch.int64) * 3) & 0xFF
            byt = (base.view(BS, 1, 1) ^ twp.view(1, 2, HS)) & 0xFF
            p[b].copy_(byt.to(torch.uint8))
        dense_pools.append(p)
    ptrs_d = torch.empty(NL, dtype=torch.uint64, device="cpu")
    ptrs_d.numpy()[:] = [p.data_ptr() for p in dense_pools]
    bundle_dp = torch.zeros((2, NL, n, HS), dtype=torch.uint8)
    ok, err = call_xfer(installed, bundle_dp, ptrs_d, slots, "cpu",
                        PAGE_BUFFER_TOKENS, D2H, TWO_HS,
                        block_size=BS, head_size=HS)
    if err:
        print(f"[r418proof]   CP5 seam raised: {err}", flush=True)
    ok_dp = bool(ok) and all(
        torch.equal(bundle_dp[0, lay, i], dense_pools[lay][blk, tok, 0])
        and torch.equal(bundle_dp[1, lay, i], dense_pools[lay][blk, tok, 1])
        for i, (blk, tok) in enumerate(plain) for lay in range(NL))
    check("CP5 the ptrs form is byte-true on the per-layer-CONTIGUOUS "
          "pool (the dense qwen3.8/TQ/MX lanes: page pitch == the e01 "
          "pitch) -- r414 (6), reproduced", ok_dp)
    md5_dp = md5_bytes(bundle_dp.numpy())

    # ================= THE FIX: the working-tree kit files =================
    got_kit = {name: md5_file(os.path.join(KIT_DIR, name)) for name in KIT_MD5}
    check("F0 the shipped kit bytes are the working-tree fix "
          f"(md5 {got_kit})", got_kit == KIT_MD5)
    fx_det = load_file("r418_fx_det", os.path.join(KIT_DIR, "lmc_kvfmt_detector.py"))
    fx_xfer = load_file("r418_fx_xfer", os.path.join(KIT_DIR, "lmc_twohs_transfer.py"))
    det_mod = importlib.import_module(
        "lmcache.v1.gpu_connector.kv_format.detectors.vllm")
    fx_det._install(det_mod)
    check("F1 the fixed detector is installed over the real detector "
          "module (the wheel hook's own seat)",
          det_mod.VLLM_Detector.discover is fx_det._arc_discover)
    reg = fx_det._arc_pool_registry()
    check("F2 the detector and the shadow share ONE registry on "
          "lmcache_native, empty until the first fixed discover",
          fx_xfer._arc_pool_registry() is reg and isinstance(reg, dict)
          and len(reg) == 0)
    tfp_calls = []
    real_tfp = to._tensor_from_ptr

    def counting_tfp(*a, **kw):
        tfp_calls.append(1)
        return real_tfp(*a, **kw)

    fx_xfer._TENSOR_FROM_PTR = counting_tfp
    fx_xfer._ORIG = g.get("_ORIG")
    check("F3 the fixed shadow is wired to the live seam (the stock "
          "torch baseline under it)",
          callable(fx_xfer._ORIG)
          and "torch_ops" in getattr(fx_xfer._ORIG, "__module__", ""))
    print(f"[r418proof] (F3) _ORIG={getattr(fx_xfer._ORIG, '__module__', '?')}"
          f".{getattr(fx_xfer._ORIG, '__qualname__', '?')}", flush=True)
    fx = fx_xfer._arc_multi_layer_kv_transfer

    # ---- CP6: the FIXED ptrs-form D2H ----
    rec_f, fmt_f, canon_f, ptrs_f, pb_f = stock_register(views)
    check("CP6a the fixed detector rediscovers TWO_HS at NB=301 BS=1152 "
          "AND publishes the 11 certified views keyed by data pointer",
          int(fmt_f) == TWO_HS and pb_f == PAGE_BUFFER_TOKENS
          and canon_f[0].data_ptr() == views[0].data_ptr()
          and sorted(reg) == sorted(v.data_ptr() for v in views))
    ok_pv = True
    for v in views:
        page = reg[v.data_ptr()]
        ok_pv = (ok_pv and tuple(page.shape) == (NB, BS, 2, HS)
                 and tuple(page.stride()) == (PAGE_PITCH, ROW, HS, 1)
                 and page.untyped_storage().data_ptr()
                 == flat.untyped_storage().data_ptr())
    check("CP6b every published page view carries the TRUE pitch "
          "(6,893,568) and aliases the pool storage (no third buffer)",
          ok_pv)
    bundle_f = torch.full((2, NL, n, HS), 0xEE, dtype=torch.uint8)
    ok, err = call_xfer(fx, bundle_f, ptrs_f, slots, "cpu",
                        PAGE_BUFFER_TOKENS, D2H, TWO_HS,
                        block_size=BS, head_size=HS)
    if err:
        print(f"[r418proof]   CP6 seam raised: {err}", flush=True)
    check("CP6c the FIXED ptrs-form D2H is byte-true (every row the "
          "engine's law) and md5-identical to the list form -- zero "
          "from-ptr reconstructions",
          ok and torch.equal(bundle_f, bundle_l) and len(tfp_calls) == 0)
    det_mod.VLLM_Detector().discover(list(views), None)  # the canonical form
    check("CP6d the canonical register form publishes the same keys with "
          "the same true strides",
          sorted(reg) == sorted(v.data_ptr() for v in views)
          and all(tuple(reg[v.data_ptr()].stride()) == (PAGE_PITCH, ROW, HS, 1)
                  for v in views))
    bundle_fc = torch.full((2, NL, n, HS), 0xEE, dtype=torch.uint8)
    ok, err = call_xfer(fx, bundle_fc, ptrs_f, slots, "cpu",
                        PAGE_BUFFER_TOKENS, D2H, TWO_HS,
                        block_size=BS, head_size=HS)
    check("CP6e the fixed ptrs-form D2H transfers identically after the "
          "canonical re-register", ok and torch.equal(bundle_fc, bundle_l))

    # ---- CP7: the FIXED ptrs-form H2D ----
    flat3 = build_backing(0x5A)
    rec3, fmt3, canon3, ptrs3, pb3 = stock_register(layer_views(flat3))
    check("(2d) the fixed-path receiving pool rediscovers and registers "
          "(22 keys after the second pool)",
          int(fmt3) == TWO_HS and pb3 == PAGE_BUFFER_TOKENS
          and all(reg[int(p)].data_ptr() == int(p) for p in ptrs3)
          and len(reg) == 2 * NL)
    ok, err = call_xfer(fx, bundle_l, ptrs3, slots, "cpu",
                        PAGE_BUFFER_TOKENS, H2D, TWO_HS,
                        block_size=BS, head_size=HS)
    if err:
        print(f"[r418proof]   CP7 seam raised: {err}", flush=True)
    ok_restore = bool(ok) and all(
        torch.equal(true_row(flat3, lay, blk, tok), want_row(lay, blk, tok))
        for blk, tok in plain for lay in range(NL))
    check("CP7a the FIXED ptrs-form H2D restores EVERY row (all 11 "
          f"layers, all {n} slots, every block)", ok_restore)
    pred_true = predict_load(plain, fixed=True)
    check("CP7b the WHOLE backing equals residue + exactly the true-law "
          "writes (ghost rows, other super-pages, and the non-KV rows "
          "untouched -- no cross-request bleed)",
          ok and torch.equal(flat3, pred_true))
    r7 = _fm_verify(bundle_l, ptrs3, slots, "cpu", PAGE_BUFFER_TOKENS, BS, 0)
    print(fm_line("fm3-fixed", r7), flush=True)
    check("CP7c the r416 FM3 twin reads RED over the FIXED pool (its own "
          "readback view is the stride-blind one) -- the probe must move "
          "to the registered view in the next overlay", r7[0] < NL)
    del flat3, pred_true, rec3, canon3

    # ---- CP8: the dense class is behavior-preserving ----
    dense_views = [p.unsqueeze(2) for p in dense_pools]
    rec_dd, fmt_dd, canon_dd, ptrs_dd, pb_dd = stock_register(dense_views)
    check("CP8a the dense class registers through the fixed detector "
          "with the contiguous page view (stride == the e01 law there)",
          int(fmt_dd) == TWO_HS and pb_dd == PAGE_BUFFER_TOKENS
          and all(reg[int(p)].data_ptr() == d.data_ptr()
                  for p, d in zip(ptrs_dd, dense_views))
          and tuple(reg[dense_pools[0].data_ptr()].stride())
          == (LAYER_SPAN, ROW, HS, 1))
    bundle_fd = torch.full((2, NL, n, HS), 0xEE, dtype=torch.uint8)
    ok, err = call_xfer(fx, bundle_fd, ptrs_dd, slots, "cpu",
                        PAGE_BUFFER_TOKENS, D2H, TWO_HS,
                        block_size=BS, head_size=HS)
    if err:
        print(f"[r418proof]   CP8 seam raised: {err}", flush=True)
    check("CP8b dense class BEHAVIOR-PRESERVING: the fixed ptrs-form D2H "
          "is byte-identical to the installed shadow's CP5 bundle "
          f"(md5 {md5_dp})", ok and torch.equal(bundle_fd, bundle_dp)
          and len(tfp_calls) == 0)
    del dense_pools, dense_views, bundle_dp, bundle_fd

    # ---- CP9: the unregistered fallback ----
    small = torch.empty((NB, BS, 2, HS), dtype=torch.uint8)
    for b in range(NB):
        base = (b * 7 + torch.arange(BS, dtype=torch.int64) * 3) & 0xFF
        byt = (base.view(BS, 1, 1) ^ twp.view(1, 2, HS)) & 0xFF
        small[b].copy_(byt.to(torch.uint8))
    sptr = torch.empty(1, dtype=torch.uint64, device="cpu")
    sptr.numpy()[:] = [small.data_ptr()]
    bundle_s = torch.full((2, 1, n, HS), 0xEE, dtype=torch.uint8)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ok, err = call_xfer(fx, bundle_s, sptr, slots, "cpu",
                            PAGE_BUFFER_TOKENS, D2H, TWO_HS,
                            block_size=BS, head_size=HS)
    if err:
        print(f"[r418proof]   CP9 seam raised: {err}", flush=True)
    ok_s = bool(ok) and all(
        torch.equal(bundle_s[0, 0, i], small[blk, tok, 0])
        and torch.equal(bundle_s[1, 0, i], small[blk, tok, 1])
        for i, (blk, tok) in enumerate(plain))
    check("CP9 an UNREGISTERED pointer falls back LOUDLY to the "
          "C-contiguous reconstruction and stays byte-true on a "
          "per-layer-contiguous pool",
          ok_s and "[r43xfer] UNREGISTERED" in buf.getvalue()
          and len(tfp_calls) == 1 and fx_xfer._UNREGISTERED_WARNED)
    for line in buf.getvalue().splitlines():
        print(f"    {line}", flush=True)

    # ---- CP10: the fail-loud geometry guard ----
    raised = None
    try:
        fx(bundle_s, ptrs_f, slots, "cpu", PAGE_BUFFER_TOKENS + BS, D2H,
           TWO_HS, block_size=BS, head_size=HS)
    except ValueError as exc:
        raised = str(exc)
    print(f"[r418proof]   CP10 raised: {raised}", flush=True)
    check("CP10 a registered view that disagrees with the connector's "
          "geometry REFUSES the transfer (ValueError, arc r418) -- "
          "fail-loud, never a silent wrong transfer",
          raised is not None and "arc r418" in raised)

    # ---- CP11: the pass-through contract ----
    fmt_other = None
    for member in dir(EngineKVFormat):
        if member.startswith("NL_") and int(getattr(EngineKVFormat, member)) != TWO_HS:
            fmt_other = int(getattr(EngineKVFormat, member))
            break
    recorded = {}
    saved = fx_xfer._ORIG

    def fake_orig(*a):
        recorded["fmt"] = int(a[6])
        return "STOCK-RAN"

    fx_xfer._ORIG = fake_orig
    ret = None
    try:
        ret = fx(bundle_s, ptrs_f, slots, "cpu", PAGE_BUFFER_TOKENS, D2H,
                 fmt_other, block_size=BS, head_size=HS)
    finally:
        fx_xfer._ORIG = saved
    check("CP11 a non-TWO_HS format passes through to the stock baseline "
          "unchanged (11 positional args)", ret == "STOCK-RAN"
          and recorded.get("fmt") == fmt_other)

    print(f"[r418proof] checks={CHECKS} fails={len(FAILS)} {FAILS}",
          flush=True)
    if FAILS:
        print("R418_PTRSPROOF_FAIL", flush=True)
        return 1
    print("R418_PTRSPROOF_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
