#!/usr/bin/env python3
"""r420 - the cell-C REGISTERED-READBACK probe overlay generator.

THE CONVICTION THIS PROBE EXISTS FOR (r418 CP4/CP7): the r416 FM2/FM3
probe re-read the pool through the SAME view the transfer used. On the
live path that view was ``_tensor_from_ptr`` -- the C-contiguous
reconstruction, page pitch BS*TWO*HS (589,824) over a BLNHC pool whose
page pitch is 6,893,568 -- so a store that gathered foreign rows and the
readback that re-read them AGREED: FM2 708/714 and FM3 22/22 byte-true
over a bundle of which 649 of 704 rows were not the engine's (r394i's
"the load-side misplacement class ABSENT" was the blind spot; r418 CP4c:
11/11 green over a load that restored NOTHING).

WHY A SAME-VIEW READBACK CAN NEVER SEE IT: the r43 shadow's D2H fills
``key_value`` FROM the pool (an OUTPUT buffer) and its H2D scatters
``key_value`` INTO the pool. Any readback through the transfer's own
view compares the transfer with itself.

THE r420 BLOCK (capture only -- the shadow runs UNMODIFIED, the wrap is
a pass-through):

1. the readback walks the REGISTERED page view (the r418 detector's
   publish on ``lmcache_native._arc_pool_page_views``) and NEVER a
   from-ptr fallback: an unregistered pointer is a per-layer
   UNREG-READBACK fail, never green;
2. a second readback by an INDEPENDENT mechanism: contiguous token runs
   inside a page are basic-indexing slices (``page[b, t0:t0 + n]``) --
   no advanced-indexing kernel -- so a gather/scatter that honored the
   wrong strides disagrees with it even when the same-view re-read
   agrees;
3. D2H freezes those slice rows BEFORE the transfer (the frozen-snapshot
   compare: the stored bytes vs the pool as it was before the copy);
4. the line carries ``readback=reg= slice= frozen= nz= blk=`` -- nz is
   "max block >= 1": block 0 is the ONE block both views address alike,
   so a clean line at nz=0 is NOT a stride proof.

DERIVATION (never a re-type): the overlay = the COMMITTED detector
bytes (md5-gated at the r418 kit pin -- the p74s image bytes; the knob
is a read-only file bind OVER the installed detector path, so the
overlay must BE the full detector) + the r416 capture block taken from
the committed r416 overlay (md5-gated; its own detector prefix must
md5 to the r412 kit pin -- the split proof) with count-asserted needle
edits and NOTHING else. The seat machinery (instance-dict discriminator,
the def-time idempotence mark, the pending wrap) is byte-unchanged.

Law 6: no behavior change rides this file. The r418 section-12 gate
list is what the r420 runner reads off these lines.
"""

import difflib
import hashlib
import os
import py_compile
import shutil
import sys
import tempfile
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KIT = os.path.join("vllm_gaudi", "xpu", "patches", "lmcint")
OUTDIR = os.path.join("tools", "ar", "r420_overlays")

DETECTOR_SRC = os.path.join(KIT, "lmc_kvfmt_detector.py")
R416_OVERLAY = os.path.join("tools", "ar", "r416_overlays", "r416_probe_det.py")
OVERLAY_OUT = os.path.join(OUTDIR, "r420_probe_det.py")
DIFF_OUT = os.path.join(OUTDIR, "DERIVATION-r420_probe_det.py.diff")

# the r418 kit detector -- the p74s image bytes: 220 lines, the r412
# BOTH-positions guard + the dim1rec canonicalization + the page-view
# registry publish (the tenth-defect fix)
DETECTOR_MD5 = "563832177444610436af5d15639ed46c"
# the r412 kit detector: what the r416 overlay's prefix must be
R412_DETECTOR_MD5 = "ed68d3793e481417bd5cfd8977b88169"
R416_OVERLAY_MD5 = "eb7a54157215e5c90bc9b72cd5237bbe"

# the detector's exact last line (verified once: ends with a single LF,
# the anchor occurs exactly once) -- the append point
TAIL_ANCHOR = "    mod.VLLM_Detector.discover = _arc_discover\n"

R416_BANNER = (
    "# ---------------------------------------------------------------------------\n"
    "# --- arc r416 (2026-12-11): the FM2/FM3 probe SEAT FIX. The r394h leg    ---\n"
)

H2D_ANCHOR = "_FM_H2D = int(lmcache_native.TransferDirection.H2D)\n"
VERIFY_START = "def _fm_verify("
VERIFY_END = "\n\ndef _fm_wrap("
WRAP_START = "def _fm_wrap("
WRAP_END = "\n\n# the wrapper mark: set on _fm_wrap AT DEF TIME"

REG_DEFS = '''\
_FM_H2D = int(lmcache_native.TransferDirection.H2D)
_FM_REG_ATTR = "_arc_pool_page_views"
_FM_REG_SAID = False
'''

R420_TEXT = (
    "arc r420 (2026-12-12): the REGISTERED-READBACK probe. The r418 leg "
    "convicted the r416 readback: it re-read the pool through the SAME "
    "view the transfer used -- a from-ptr reconstruction whose pitch is "
    "the C-contiguous product -- so a misaddressed transfer and its "
    "readback agreed (FM2/FM3 byte-true over a bundle of foreign rows). "
    "Four changes, capture only: (1) the readback walks the REGISTERED "
    "page view (lmcache_native._arc_pool_page_views, the r418 detector's "
    "publish) and NEVER a from-ptr fallback -- an unregistered pointer "
    "is a per-layer UNREG-READBACK fail, never green; (2) a second "
    "readback by an INDEPENDENT mechanism: contiguous token runs inside "
    "a page are basic-indexing slices (page[b, t0:t0 + n]), no "
    "advanced-indexing kernel, so a gather/scatter that honored the "
    "wrong strides disagrees with it even when the same-view re-read "
    "agrees; (3) D2H freezes those slice rows BEFORE the transfer (the "
    "frozen-snapshot compare); (4) the line carries readback=reg= slice= "
    "frozen= and nz= (max block >= 1: block 0 is the one block both "
    "views address alike -- a clean line at nz=0 is NOT a stride "
    "proof). The r416 seat machinery below is byte-unchanged."
)


def box(text):
    """The house comment box (the r416 width: 77 columns -- '# --- ' +
    67 of text + ' ---')."""
    lines = textwrap.wrap(text, width=67, break_long_words=False,
                          break_on_hyphens=False)
    body = "".join(f"# --- {line:<67} ---\n" for line in lines)
    bar = "# " + "-" * 75 + "\n"
    return bar + body + bar


NEW_VERIFY = '''def _fm_runs(slots, bs):
    """Maximal runs of valid slots contiguous in slot index within ONE
    page: each is a basic-indexing slice page[b, t0:t0 + n] of the
    registered page view -- no advanced-indexing kernel."""
    runs = []
    start = 0
    for i in range(1, len(slots) + 1):
        if (i == len(slots) or slots[i] != slots[i - 1] + 1
                or slots[i] // bs != slots[i - 1] // bs):
            runs.append((slots[start] // bs, slots[start] % bs, i - start))
            start = i
    return runs


def _fm_page_view(ptr, layer_shape):
    """The REGISTERED stride-true page view (the r418 detector's publish,
    keyed by data pointer), or None. NEVER a from-ptr fallback: that
    C-contiguous reconstruction is the blind spot this probe exists to
    close (r418 CP4/CP7 -- the r416 readback agreed with a transfer that
    addressed foreign rows because both walked the same wrong view)."""
    reg = getattr(lmcache_native, _FM_REG_ATTR, None)
    page = reg.get(ptr) if reg is not None else None
    if page is None or tuple(page.shape) != tuple(layer_shape):
        return None
    return page


def _fm_layer_views(key_value, key_value_ptrs, layer_shape):
    """Per layer: the page view the readback walks, or a failure code.
    The list form -- never live on the stock XPU connector (the r394i
    bank: form=ptrs on every line) -- keeps the r416 reshape view-ness
    refusal; the ptrs form walks the registry ONLY (one host read of the
    pointer tensor, never a per-layer item sync)."""
    num_layers = int(key_value.size(1))
    views = []
    if isinstance(key_value_ptrs, list):
        for layer_id in range(num_layers):
            paged = key_value_ptrs[layer_id]
            if tuple(paged.shape) != layer_shape:
                base_ptr = int(paged.data_ptr())
                paged = paged.reshape(layer_shape)
                if int(paged.data_ptr()) != base_ptr:
                    views.append("RESHAPE-COPY")
                    continue
            views.append(paged)
        return views, "list"
    ptrs = [int(p) for p in key_value_ptrs.to("cpu").reshape(-1).tolist()]
    for layer_id in range(num_layers):
        page = _fm_page_view(ptrs[layer_id], layer_shape)
        views.append(page if page is not None else "UNREG-READBACK")
    return views, "ptrs"


def _fm_slice_rows(page, runs):
    """The SAME pool rows by the INDEPENDENT mechanism: basic-indexing
    slices of each contiguous token run, concatenated in slot order
    (n, TWO, HS). A gather/scatter that honored the wrong strides
    disagrees with this even when the same-view re-read agrees."""
    return torch.cat([page[b, t0:t0 + ln, :, :] for b, t0, ln in runs],
                     dim=0)


def _fm_reg_announce(layer_shape, dtype, device):
    """Once per process: the registered geometry against the from-ptr
    pitch (the r418 law: page pitch 6,893,568 vs the C-contiguous 589,824
    on the banked qwen4 pool)."""
    global _FM_REG_SAID
    if _FM_REG_SAID:
        return
    _FM_REG_SAID = True
    try:
        reg = getattr(lmcache_native, _FM_REG_ATTR, None) or {}
        page = next(iter(reg.values()))
        tfp = None
        if _FM_TFP is not None:
            try:
                tfp = _FM_TFP(int(page.data_ptr()), tuple(layer_shape),
                              dtype, device)
            except Exception as e:  # noqa: BLE001
                print(f"[fmreg] FROMPTR-FAIL {e!r}", flush=True)
        pitch = layer_shape[1] * 2 * layer_shape[3]
        print(
            f"[fmreg] reg_n={len(reg)} shape={tuple(page.shape)} "
            f"strides={tuple(page.stride())} "
            f"fromptr_strides={None if tfp is None else tuple(tfp.stride())} "
            f"pitch0_ratio={page.stride(0) / pitch:.4f}",
            flush=True,
        )
    except Exception as e:  # noqa: BLE001
        print(f"[fmreg] ANNOUNCE-FAIL {e!r}", flush=True)


def _fm_freeze(key_value, key_value_ptrs, slot_mapping, paged_memory_device,
               page_buffer_size, block_size, skip_prefix_n_tokens):
    """BEFORE a store transfer (D2H): the pool rows the transfer is about
    to gather, read through the registered page views by the independent
    slice mechanism and held as raw bytes per layer -- the frozen
    snapshot the stored bundle is compared against after the copy (the
    ground truth cannot be raced: it is captured before anything
    moves)."""
    kv_device = key_value.device
    slots_kv = slot_mapping.to(dtype=torch.long).to(kv_device)
    valid_mask_kv = slots_kv >= 0
    if skip_prefix_n_tokens > 0:
        valid_mask_kv[:skip_prefix_n_tokens] = False
    if not bool(valid_mask_kv.any()):
        return None
    layer_shape = (page_buffer_size // block_size, int(block_size), 2,
                   int(key_value.size(3)))
    runs = _fm_runs(slots_kv[valid_mask_kv].to("cpu").tolist(),
                    int(block_size))
    views, _ = _fm_layer_views(key_value, key_value_ptrs, layer_shape)
    frozen = []
    for paged in views:
        if not torch.is_tensor(paged):
            frozen.append(None)
            continue
        frozen.append(_fm_raw(
            _fm_slice_rows(paged, runs).to(kv_device, non_blocking=False)))
    return frozen


def _fm_verify(key_value, key_value_ptrs, slot_mapping, paged_memory_device,
               page_buffer_size, block_size, skip_prefix_n_tokens,
               frozen=None):
    """After the transfer: per layer, three byte-compares against the
    bundle rows key_value[:, l, valid, :] (D2H: the rows the shadow
    gathered FROM the pool; H2D: the rows it scattered INTO the pool):
      reg    -- the pool rows re-read through the REGISTERED page view by
                the shadow's own advanced indexing (self-consistency);
      slice  -- the same rows by the independent basic-indexing slices;
      frozen -- (D2H only) the slice rows captured BEFORE the transfer.
    A layer counts in a compare only when its bytes are equal; the line
    carries each count plus nz (max block >= 1: block 0 is the ONE block
    both the true and the C-contiguous view address alike, so a clean
    line at nz=0 is NOT a stride proof)."""
    kv_device = key_value.device
    slots_kv = slot_mapping.to(dtype=torch.long).to(kv_device)
    valid_mask_kv = slots_kv >= 0
    if skip_prefix_n_tokens > 0:
        valid_mask_kv[:skip_prefix_n_tokens] = False
    if not bool(valid_mask_kv.any()):
        return None
    slots_cpu = slots_kv[valid_mask_kv].to("cpu").tolist()
    valid_slots = slots_kv[valid_mask_kv].to(paged_memory_device)
    block_size = int(block_size)
    num_layers = int(key_value.size(1))
    hidden_size = int(key_value.size(3))
    num_blocks = page_buffer_size // block_size
    layer_shape = (num_blocks, block_size, 2, hidden_size)
    block_indices = valid_slots // block_size
    block_offsets = valid_slots % block_size
    runs = _fm_runs(slots_cpu, block_size)
    views, form = _fm_layer_views(key_value, key_value_ptrs, layer_shape)
    eq_ok = 0
    view_ok = 0
    reg_ok = 0
    slice_ok = 0
    frz_ok = 0
    fails = []
    for layer_id in range(num_layers):
        try:
            paged = views[layer_id]
            if not torch.is_tensor(paged):
                fails.append(f"L{layer_id} {paged}")
                continue
            view_ok += 1
            if form == "ptrs":
                reg_ok += 1
                _fm_reg_announce(layer_shape, key_value.dtype,
                                 paged_memory_device)
            want = hashlib.md5(_fm_raw(
                key_value[:, layer_id, valid_mask_kv, :].transpose(0, 1))
            ).digest()
            got = paged[block_indices, block_offsets, :, :].to(
                kv_device, non_blocking=False)
            if hashlib.md5(_fm_raw(got)).digest() == want:
                eq_ok += 1
            else:
                fails.append(f"L{layer_id} EQ")
            slc = _fm_slice_rows(paged, runs).to(kv_device,
                                                 non_blocking=False)
            if hashlib.md5(_fm_raw(slc)).digest() == want:
                slice_ok += 1
            else:
                fails.append(f"L{layer_id} SLICE")
            if frozen is not None:
                fz = frozen[layer_id]
                if fz is not None and hashlib.md5(fz).digest() == want:
                    frz_ok += 1
                else:
                    fails.append(f"L{layer_id} FROZEN")
        except Exception as e:  # noqa: BLE001
            fails.append(f"L{layer_id} {e!r}")
    lo = min(slots_cpu) // block_size
    hi = max(slots_cpu) // block_size
    return (eq_ok, view_ok, num_layers, len(slots_cpu), form, reg_ok,
            slice_ok, frz_ok, int(hi >= 1), f"{lo}-{hi}of{num_blocks}",
            fails[:4])'''

NEW_WRAP = '''def _fm_wrap(key_value, key_value_ptrs, slot_mapping, paged_memory_device,
             page_buffer_size, direction, engine_kv_format, block_size=0,
             head_size=0, skip_prefix_n_tokens=0, block_stride_elems=0):
    """The pass-through wrap over the r43 shadow (same signature). The
    probe ADDs capture, never behavior: the only pre-transfer work is the
    D2H frozen snapshot (reads)."""
    try:
        fmt = int(engine_kv_format)
    except Exception:  # noqa: BLE001
        fmt = -1
    armed = fmt == _FM_TWO_HS and int(block_size) > 0
    frozen = None
    if armed and int(direction) != _FM_H2D:
        try:
            frozen = _fm_freeze(key_value, key_value_ptrs, slot_mapping,
                                paged_memory_device, int(page_buffer_size),
                                int(block_size), int(skip_prefix_n_tokens))
        except Exception as e:  # noqa: BLE001
            print(f"[fmcap] FREEZE-FAIL {e!r}", flush=True)
    ret = _FM_UNDER(key_value, key_value_ptrs, slot_mapping,
                    paged_memory_device, page_buffer_size, direction,
                    engine_kv_format, block_size, head_size,
                    skip_prefix_n_tokens, block_stride_elems)
    try:
        if armed:
            h2d = int(direction) == _FM_H2D
            mark = "fm3" if h2d else "fm2"
            dtag = "H2D" if h2d else "D2H"
            r = _fm_verify(key_value, key_value_ptrs, slot_mapping,
                           paged_memory_device, int(page_buffer_size),
                           int(block_size), int(skip_prefix_n_tokens),
                           frozen=None if h2d else frozen)
            if r is None:
                print(f"[fmskip] {dtag} empty valid set", flush=True)
            else:
                (eq_ok, view_ok, nl, n, form, reg_ok, slice_ok, frz_ok,
                 nz, span, fails) = r
                print(
                    f"[{mark}] {dtag} layers={eq_ok}/{nl} "
                    f"views={view_ok}/{nl} n={n} form={form} "
                    f"readback=reg={reg_ok}/{nl} slice={slice_ok}/{nl} "
                    f"frozen={frz_ok}/{0 if h2d else nl} "
                    f"nz={nz} blk={span} fails={fails}",
                    flush=True,
                )
        else:
            print(f"[fmroute] passthrough fmt={fmt}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[fmcap] CAPTURE-FAIL {e!r}", flush=True)
    return ret'''

# the seat-form census (the r416 generator's own needle law, carried
# byte-unchanged) + the r420 readback forms -- every marker at an exact
# count (the vacuous-needle refusal: a hand-edited block is proven)
SEAT_FORMS = {
    "[fmwrap] installed seat=instance shadow={shadow} over={over}": 1,
    "[fmwrap] installed seat=module shadow={shadow} over={over}": 1,
    "_fm_wrap._arc_fm_wrap_mark = True": 1,
    'fn = inst.__dict__.get("multi_layer_kv_transfer")': 1,
    "inst.multi_layer_kv_transfer = _fm_wrap": 1,
    "[fmwrap] pending (twohs _install wrapped, shadow not yet ": 1,
}
R420_FORMS = {
    "arc r420 (2026-12-12): the REGISTERED-READBACK probe": 1,
    "--- arc r416 (2026-12-11): the FM2/FM3 probe SEAT FIX.": 1,
    '\n_FM_REG_ATTR = "_arc_pool_page_views"\n': 1,
    "def _fm_runs(": 1,
    "def _fm_page_view(": 1,
    "def _fm_layer_views(": 1,
    "def _fm_slice_rows(": 1,
    "def _fm_reg_announce(": 1,
    "def _fm_freeze(": 1,
    "readback=reg={reg_ok}/{nl}": 1,
    "slice={slice_ok}/{nl}": 1,
    "frozen={frz_ok}/{0 if h2d else nl}": 1,
    "nz={nz} blk={span} fails={fails}": 1,
    "[fmreg] reg_n={len(reg)}": 1,
    "UNREG-READBACK": 2,  # the banner + the ptrs-branch failure code
    "[fmcap] FREEZE-FAIL": 1,
    "NEVER a from-ptr fallback": 2,  # the banner + the _fm_page_view doc
    # the committed detector's own registry publish CALL (the r418 kit
    # pin; the def line carries the same tail -- the indent picks the call)
    "\n" + " " * 24 + "_arc_publish_pool_views(kv_caches, bs)\n": 1,
    "\n_REG_ATTR = \"_arc_pool_page_views\"\n": 1,
}
# the r416 readback forms that must be GONE (the convicted same-view
# re-read: a from-ptr reconstruction in the probe's ptrs branch)
GONE_FORMS = (
    "paged = _FM_TFP(ptr, layer_shape, key_value.dtype,",
    "ptr = int(key_value_ptrs[layer_id].item())",
    "eq_ok, view_ok, nl, n, form, fails = r",
    "n={n} form={form} fails={fails}",
    "ret = _FM_UNDER(key_value, key_value_ptrs, slot_mapping,\n"
    "                    paged_memory_device, page_buffer_size, direction,\n"
    "                    engine_kv_format, block_size, head_size,\n"
    "                    skip_prefix_n_tokens, block_stride_elems)\n"
    "    try:\n        try:\n            fmt = int(engine_kv_format)",
)


class DeriveFail(Exception):
    pass


def md5_bytes(raw):
    return hashlib.md5(raw).hexdigest()


def read_bytes(rel):
    with open(os.path.join(ROOT, rel), "rb") as f:
        return f.read()


def replace_once(text, needle, repl):
    n = text.count(needle)
    if n != 1:
        raise DeriveFail(f"needle count={n} (need exactly 1): {needle[:70]!r}")
    return text.replace(needle, repl)


def replace_range(text, start, end, repl):
    """Replace [start, end) -- each anchor exactly once, end after start."""
    if text.count(start) != 1:
        raise DeriveFail(f"range start count={text.count(start)}: {start!r}")
    if text.count(end) != 1:
        raise DeriveFail(f"range end count={text.count(end)}: {end!r}")
    i = text.index(start)
    j = text.index(end)
    if j <= i:
        raise DeriveFail(f"range end before start: {start!r}")
    return text[:i] + repl + text[j:]


def census(text, forms, label):
    for needle, want in forms.items():
        got = text.count(needle)
        if got != want:
            raise DeriveFail(f"{label} census form count={got} != {want}: "
                             f"{needle[:70]!r}")


def main():
    # ---- source A: the committed r418 kit detector ----
    raw = read_bytes(DETECTOR_SRC)
    det_md5 = md5_bytes(raw)
    if det_md5 != DETECTOR_MD5:
        raise DeriveFail(f"committed detector md5={det_md5} != {DETECTOR_MD5} "
                         "(the r418 kit pin -- the working tree drifted)")
    det = raw.decode("utf-8")
    if det.count(TAIL_ANCHOR) != 1 or not det.endswith(TAIL_ANCHOR):
        raise DeriveFail("the detector tail anchor is not exactly-1 at the "
                         "file tail (the committed detector drifted)")
    if "\r" in det:
        raise DeriveFail("a CR byte in the committed detector")

    # ---- source B: the committed r416 overlay, split at its banner ----
    rraw = read_bytes(R416_OVERLAY)
    if md5_bytes(rraw) != R416_OVERLAY_MD5:
        raise DeriveFail(f"r416 overlay md5={md5_bytes(rraw)} != "
                         f"{R416_OVERLAY_MD5} (the committed overlay drifted)")
    r416 = rraw.decode("utf-8")
    if r416.count(R416_BANNER) != 1:
        raise DeriveFail("the r416 banner count != 1")
    prefix, block = r416.split(R416_BANNER)
    # the split proof: the r416 overlay's detector prefix IS the r412 kit
    # detector (+ the blank line before the banner)
    if not prefix.endswith("\n\n") or md5_bytes(prefix[:-1].encode("utf-8")) \
            != R412_DETECTOR_MD5:
        raise DeriveFail("the r416 overlay prefix is not the r412 kit "
                         "detector + one blank line")
    block = R416_BANNER + block
    census(block, SEAT_FORMS, "r416 block (pre-edit)")

    # ---- the count-asserted needle edits ----
    block = box(R420_TEXT) + "\n" + block
    block = replace_once(block, H2D_ANCHOR, REG_DEFS)
    block = replace_range(block, VERIFY_START, VERIFY_END, NEW_VERIFY)
    block = replace_range(block, WRAP_START, WRAP_END, NEW_WRAP)

    overlay = det + "\n" + block
    if not overlay.startswith(det):
        raise DeriveFail("the overlay does not start with the detector bytes")
    census(overlay, SEAT_FORMS, "overlay seat")
    census(overlay, R420_FORMS, "overlay r420")
    for gone in GONE_FORMS:
        if overlay.count(gone) != 0:
            raise DeriveFail(f"a convicted r416 readback form survived: "
                             f"{gone[:70]!r}")
    if "\\n" in overlay:
        raise DeriveFail("a literal backslash-n leaked into the overlay")
    if "\r" in overlay:
        raise DeriveFail("a CR byte in the overlay")

    out_dir = os.path.join(ROOT, OUTDIR)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(ROOT, OVERLAY_OUT)
    with open(out_path, "w", newline="\n") as f:
        f.write(overlay)
    with open(out_path, "rb") as f:
        if f.read() != overlay.encode("utf-8"):
            raise DeriveFail("the written overlay does not read back equal")

    # the syntax gate: py_compile compiles WITHOUT exec, to a temp cfile
    # (never a __pycache__ beside a tracked or banked file)
    tmpd = tempfile.mkdtemp(prefix="r420_pyc_")
    try:
        py_compile.compile(out_path, cfile=os.path.join(tmpd, "o.pyc"),
                           doraise=True)
    except py_compile.PyCompileError as e:
        raise DeriveFail(f"the overlay does not compile:\n{e}") from e
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)

    # the derivation diff: r416 overlay -> r420 overlay (every line the
    # leg rides that r394i did not)
    diff = difflib.unified_diff(
        r416.splitlines(keepends=True), overlay.splitlines(keepends=True),
        fromfile="r416_overlays/r416_probe_det.py",
        tofile="r420_overlays/r420_probe_det.py",
    )
    diff_text = "".join(diff)
    with open(os.path.join(ROOT, DIFF_OUT), "w", newline="\n") as f:
        f.write(diff_text)

    print(f"R420_OVERLAY_OK detector={det_md5} r416={md5_bytes(rraw)} "
          f"overlay={md5_bytes(overlay.encode('utf-8'))} "
          f"lines={overlay.count(chr(10))} "
          f"det_lines={det.count(chr(10))} "
          f"census={len(SEAT_FORMS) + len(R420_FORMS)} forms "
          f"gone={len(GONE_FORMS)} diff_lines={diff_text.count(chr(10))}")
    print(f"  the overlay: {OVERLAY_OUT}")
    print(f"  the derivation diff: {DIFF_OUT}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except DeriveFail as e:
        print(f"R420_DERIVE_FAIL {e}")
        sys.exit(1)
