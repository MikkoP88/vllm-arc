#!/usr/bin/env python3
"""r416 - the cell-C FM2/FM3 probe overlay generator, SEAT-FIXED.

The r394h leg convicted C_FM2/C_FM3 as a PROBE-SEAT DEFECT, not a seam
verdict: the stock caller invokes ``device_ops.multi_layer_kv_transfer``
-- the DeviceOps INSTANCE attribute -- which our own e01 wheel patch
binds at ensure_native (``setattr(self, _op, getattr(torch_ops, _op))``,
e01-xpu-platform-ops.patch:56). The r394h probe wrapped the torch_ops
MODULE attribute the live call never reads: ``[fmwrap] installed
shadow=True`` x3 with ZERO ``[fm2]``/``[fm3]`` captures while
``[r43xfer]`` x2 + loads x2 proved the shadow transfers ran. The r414
offline zero-capture law ("no capture = no transfer") does NOT transfer
to the live path (the offline proof called through the module attr).

THE SEAT LAW (this overlay):

- INSTANCE seat (the observed-live window): after the e01 re-pin the
  instance ``__dict__`` holds the r43 shadow FUNCTION OBJECT; wrap the
  INSTANCE attribute. The discriminator is the INSTANCE DICT -- a bare
  ``getattr`` would also find the CLASS delegate (base DeviceOps reads
  ``torch_ops.multi_layer_kv_transfer`` at CALL time) and binding a
  wrapper over it onto the instance nests the funnel into itself -- the
  recursion class, refused at construction level in the r416 seat proof.
- MODULE seat (the class-delegate window): when ensure_native
  early-returns (the lmcache.xpu_ops ImportError branch -- no re-pin),
  the delegate reads the module attribute per call, so the module
  attribute IS the live route there.
- pending wrap (the shadow not landed yet): unchanged from r394h -- the
  wrap lands the instant the twohs _install lands the shadow.

The idempotence mark moves from the UNDERLYING (the r394h form, a
latent double-exec re-wrap window -- never live, the overlay execs once
-- and a cross-probe poison class) to the WRAPPER itself, set at def
time: the already-check is exactly "is the bound function a wrapper".

The capture machinery (_fm_raw / _fm_verify / _fm_wrap) is VERBATIM
r394h -- proven offline by the r414 proof check (7) (the captures agree
with CP1). This tool derives the overlay from the COMMITTED p74r kit
bytes: the detector byte-identical (md5-asserted at the r412 kit pin)
PLUS the appended seat-fixed capture block and NOTHING else. Every
capture is try/except-wrapped and the wrapped transfer is a pass-through
(the probe ADDs capture, never behavior; the shadow runs UNMODIFIED).
The r394h generator stays banked as the historical record; the r394i
re-leg rides THIS overlay.
"""

import difflib
import hashlib
import os
import py_compile
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KIT = os.path.join("vllm_gaudi", "xpu", "patches", "lmcint")
OUTDIR = os.path.join("tools", "ar", "r416_overlays")

DETECTOR_SRC = os.path.join(KIT, "lmc_kvfmt_detector.py")
OVERLAY_OUT = os.path.join(OUTDIR, "r416_probe_det.py")
DIFF_OUT = os.path.join(OUTDIR, "DERIVATION-r416_probe_det.py.diff")

# the r412 kit detector (the p74r image bytes -- the r413 INHERITED/DETECTOR
# pins): 155 lines, the BOTH-positions guard (_nh2 the r410 triple + _nh1
# the stock-recovered form) + the metadata-only dim1rec canonicalization +
# the strided=/form= announce
DETECTOR_MD5 = "ed68d3793e481417bd5cfd8977b88169"

# the file's exact last line (verified once: ends with a single LF, the
# anchor occurs exactly once) -- the append point
TAIL_ANCHOR = "    mod.VLLM_Detector.discover = _arc_discover\n"

FM_BLOCK = '''\

# ---------------------------------------------------------------------------
# --- arc r416 (2026-12-11): the FM2/FM3 probe SEAT FIX. The r394h leg    ---
# --- convicted C_FM2/C_FM3 as a probe-seat defect: the stock caller      ---
# --- invokes device_ops.multi_layer_kv_transfer -- the DeviceOps         ---
# --- INSTANCE attribute -- which our own e01 wheel patch binds at       ---
# --- ensure_native (setattr(self, _op, getattr(torch_ops, _op));         ---
# --- e01-xpu-platform-ops.patch:56). The r394h probe wrapped the         ---
# --- torch_ops MODULE attribute the live call never reads. This block    ---
# --- installs on the INSTANCE attribute, with the class-delegate        ---
# --- window (ensure_native early-return) still served by the module     ---
# --- wrap -- the base DeviceOps delegate reads torch_ops.<op> at CALL    ---
# --- time there. The seat is picked by the INSTANCE-DICT discriminator;  ---
# --- a bare getattr would also find the CLASS delegate and a wrapper    ---
# --- bound over it nests the funnel into itself (the recursion class,   ---
# --- refused in the r416 seat proof). Capture machinery verbatim r394h. ---
# ---------------------------------------------------------------------------

import hashlib  # noqa: E402
import importlib  # noqa: E402
import sys  # noqa: E402

# torch + lmcache_native: the detector's own module-level bindings (this
# overlay is ONE file -- the exec'd namespace already holds them)

_FM_UNDER = None
_FM_TFP = None
_FM_TWO_HS = int(lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_TWO_HS)
_FM_H2D = int(lmcache_native.TransferDirection.H2D)


def _fm_raw(t):
    """Flatten -> cpu -> contiguous -> raw bytes (any dtype; fp8 is 1 byte,
    bf16 reinterprets to 2x uint8 -- byte-true for equality either way)."""
    f = t.detach().reshape(-1).to("cpu").contiguous()
    return f.view(torch.uint8).numpy().tobytes()


def _fm_verify(key_value, key_value_ptrs, slot_mapping, paged_memory_device,
               page_buffer_size, block_size, skip_prefix_n_tokens):
    """Re-read the pool rows the transfer just moved and byte-compare them
    against the key_value rows, per layer, mirroring the shadow's own
    geometry line-for-line. Byte-true both directions: D2H wrote
    key_value FROM the pool ([fm2] -- stored-object bytes vs their source
    rows); H2D wrote the pool FROM key_value ([fm3] -- the written rows vs
    the source bytes). The view-ness law: a reshape that silently copied
    (data_ptr drift) breaks the pool alias and the layer refuses in the
    marker -- the r396 silent-copy class cannot pass green."""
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
            if hashlib.md5(_fm_raw(got)).digest() == \\
                    hashlib.md5(_fm_raw(dest)).digest():
                eq_ok += 1
            else:
                fails.append(f"L{layer_id} EQ")
        except Exception as e:  # noqa: BLE001
            fails.append(f"L{layer_id} {e!r}")
    return eq_ok, view_ok, num_layers, int(valid_slots.numel()), form, fails[:4]


def _fm_wrap(key_value, key_value_ptrs, slot_mapping, paged_memory_device,
             page_buffer_size, direction, engine_kv_format, block_size=0,
             head_size=0, skip_prefix_n_tokens=0, block_stride_elems=0):
    """The pass-through wrap over the r43 shadow (same signature)."""
    ret = _FM_UNDER(key_value, key_value_ptrs, slot_mapping,
                    paged_memory_device, page_buffer_size, direction,
                    engine_kv_format, block_size, head_size,
                    skip_prefix_n_tokens, block_stride_elems)
    try:
        try:
            fmt = int(engine_kv_format)
        except Exception:  # noqa: BLE001
            fmt = -1
        if fmt == _FM_TWO_HS and int(block_size) > 0:
            h2d = int(direction) == _FM_H2D
            mark = "fm3" if h2d else "fm2"
            dtag = "H2D" if h2d else "D2H"
            r = _fm_verify(key_value, key_value_ptrs, slot_mapping,
                           paged_memory_device, int(page_buffer_size),
                           int(block_size), int(skip_prefix_n_tokens))
            if r is None:
                print(f"[fmskip] {dtag} empty valid set", flush=True)
            else:
                eq_ok, view_ok, nl, n, form, fails = r
                print(
                    f"[{mark}] {dtag} layers={eq_ok}/{nl} "
                    f"views={view_ok}/{nl} n={n} form={form} fails={fails}",
                    flush=True,
                )
        else:
            print(f"[fmroute] passthrough fmt={fmt}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[fmcap] CAPTURE-FAIL {e!r}", flush=True)
    return ret


# the wrapper mark: set on _fm_wrap AT DEF TIME, never on the underlying
# fn -- the idempotence check is exactly "is the bound function a
# wrapper". (The r394h block set its flag on the UNDERLYING: a latent
# double-exec re-wrap window -- never live, the overlay execs once -- and
# a cross-probe poison class; the r416 mark is a distinct attribute and
# the r416 seat proof exercises the double exec.)
_fm_wrap._arc_fm_wrap_mark = True


def _fm_torch_ops():
    """The live torch_ops module -- the sys.modules hit when already
    imported (every re-pin window), a fresh import otherwise (the
    finder-fired wheel hook lands the shadow mid-import)."""
    to = sys.modules.get("lmcache.v1.platform.torch_ops")
    if to is None:
        to = importlib.import_module("lmcache.v1.platform.torch_ops")
    return to


def _fm_wrap_instance_attr(inst):
    """THE LIVE SEAT (the r394h C_FM2/C_FM3 lesson): the e01 re-pin binds
    the r43 shadow FUNCTION OBJECT onto the DeviceOps INSTANCE attribute
    (ensure_native: setattr(self, _op, getattr(torch_ops, _op))) and the
    stock connector calls it there -- wrap it THERE. The discriminator is
    the INSTANCE DICT: a re-pinned op lives in inst.__dict__; a bare
    getattr would also find the CLASS delegate (base DeviceOps reads
    torch_ops.<op> at CALL time) and a wrapper bound over it onto the
    instance nests the funnel into itself -- the recursion class."""
    global _FM_UNDER, _FM_TFP
    fn = inst.__dict__.get("multi_layer_kv_transfer")
    if fn is None:
        return "delegate"  # the class delegate -- NOT this seat
    if getattr(fn, "_arc_fm_wrap_mark", False):
        return "already"  # a prior exec's wrapper -- never re-wrap
    to = _fm_torch_ops()
    tfp = getattr(to, "_tensor_from_ptr", None)
    if tfp is None:
        print("[fmwrap] NO-ATTR _tensor_from_ptr", flush=True)
        return "no-tfp"
    _FM_UNDER = fn
    _FM_TFP = tfp
    over = getattr(fn, "__qualname__", "?")
    shadow = over == "_arc_multi_layer_kv_transfer"
    inst.multi_layer_kv_transfer = _fm_wrap
    print(f"[fmwrap] installed seat=instance shadow={shadow} over={over}",
          flush=True)
    return "wrapped"


def _fm_wrap_module_attr(mod):
    """The CLASS-DELEGATE seat: when ensure_native early-returns (the
    lmcache.xpu_ops ImportError branch -- no e01 re-pin), the base
    DeviceOps delegate reads torch_ops.multi_layer_kv_transfer at CALL
    time, so the module attribute IS the live route there. Also the
    pending-window landing seat (the wrapped twohs _install calls this
    the moment the shadow lands)."""
    global _FM_UNDER, _FM_TFP
    fn = getattr(mod, "multi_layer_kv_transfer", None)
    if fn is None:
        print("[fmwrap] NO-ATTR multi_layer_kv_transfer", flush=True)
        return "no-attr"
    if getattr(fn, "_arc_fm_wrap_mark", False):
        return "already"
    tfp = getattr(mod, "_tensor_from_ptr", None)
    if tfp is None:
        print("[fmwrap] NO-ATTR _tensor_from_ptr", flush=True)
        return "no-tfp"
    _FM_UNDER = fn
    _FM_TFP = tfp
    over = getattr(fn, "__qualname__", "?")
    shadow = over == "_arc_multi_layer_kv_transfer"
    mod.multi_layer_kv_transfer = _fm_wrap
    print(f"[fmwrap] installed seat=module shadow={shadow} over={over}",
          flush=True)
    return "wrapped"


def _fm_install_probe():
    """Seat-aware install: the INSTANCE seat when the e01 re-pin has bound
    the op (the observed-live window), the MODULE seat in the
    class-delegate window, the pending wrap when the shadow has not
    landed yet. Exactly one seat ever wraps; the seats are exclusive by
    construction (the instance-dict discriminator) so the single
    _FM_UNDER global can never hold two live underlyings."""
    try:
        import lmcache
        inst = getattr(lmcache, "device_ops", None)
        if inst is not None:
            r = _fm_wrap_instance_attr(inst)
            if r in ("wrapped", "already"):
                return
            # "delegate"/"no-tfp": fall through to the module seat
        to = sys.modules.get("lmcache.v1.platform.torch_ops")
        if to is not None:
            _fm_wrap_module_attr(to)
            return
        tw = importlib.import_module(
            "vllm_gaudi.xpu.patches.lmcint.lmc_twohs_transfer")
        if getattr(tw, "_arc_fm_install_wrapped", False):
            return
        tw._arc_fm_install_wrapped = True
        _orig_install = tw._install

        def _fm_install(mod):
            _orig_install(mod)
            try:
                _fm_wrap_module_attr(mod)
            except Exception as e:  # noqa: BLE001
                print(f"[fmwrap] INSTALL-FAIL {e!r}", flush=True)

        tw._install = _fm_install
        print("[fmwrap] pending (twohs _install wrapped, shadow not yet "
              "landed)", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[fmwrap] PROBE-FAIL {e!r}", flush=True)


_fm_install_probe()
'''

# the seat-form census (the generator's own needle law -- every marker
# this overlay must carry, at exact counts; the r394i runner's presence
# gates derive from this census)
FORMS = {
    "[fmwrap] installed seat=instance shadow={shadow} over={over}": 1,
    "[fmwrap] installed seat=module shadow={shadow} over={over}": 1,
    "_fm_wrap._arc_fm_wrap_mark = True": 1,
    'fn = inst.__dict__.get("multi_layer_kv_transfer")': 1,
    "inst.multi_layer_kv_transfer = _fm_wrap": 1,
    "[fmwrap] pending (twohs _install wrapped, shadow not yet ": 1,
}


def main():
    src_path = os.path.join(ROOT, DETECTOR_SRC)
    with open(src_path, "rb") as f:
        raw = f.read()
    src_md5 = hashlib.md5(raw).hexdigest()
    if src_md5 != DETECTOR_MD5:
        print(f"DERIVATION_FAIL: committed detector md5={src_md5} != "
              f"{DETECTOR_MD5} (the r412 kit pin -- the working tree "
              "drifted; re-survey before generating)")
        return 1
    text = raw.decode("utf-8")
    n_anchor = text.count(TAIL_ANCHOR)
    ends = text.endswith(TAIL_ANCHOR)
    if n_anchor != 1 or not ends:
        print(f"DERIVATION_FAIL: the tail anchor count={n_anchor} "
              f"endswith={ends} (need exactly-1 at the file tail -- the "
              "committed detector drifted)")
        return 1
    overlay = text + FM_BLOCK
    # the seat-form census: every marker at its exact count (the vacuous-
    # needle refusal -- a hand-authored block is proven, never trusted)
    for needle, want in FORMS.items():
        got = overlay.count(needle)
        if got != want:
            print(f"DERIVATION_FAIL: census form {needle!r} count={got} "
                  f"!= {want}")
            return 1
    if "\\n" in overlay:
        print("DERIVATION_FAIL: a literal backslash-n leaked into the "
              "overlay (the heredoc escape law)")
        return 1
    os.makedirs(os.path.join(ROOT, OUTDIR), exist_ok=True)
    out_path = os.path.join(ROOT, OVERLAY_OUT)
    with open(out_path, "w", newline="\n") as f:
        f.write(overlay)
    # the syntax gate: py_compile compiles WITHOUT exec (the lmcache/torch
    # references are safe to compile anywhere)
    tmpd = tempfile.mkdtemp(prefix="r416_pyc_")
    try:
        py_compile.compile(out_path, cfile=os.path.join(tmpd, "o.pyc"),
                           doraise=True)
    except py_compile.PyCompileError as e:
        print(f"DERIVATION_FAIL: the overlay does not compile:\n{e}")
        return 1
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)
    # the derivation diff (the proof: the detector bytes + the appended
    # block and NOTHING else)
    diff = difflib.unified_diff(
        text.splitlines(keepends=True), overlay.splitlines(keepends=True),
        fromfile="committed/lmc_kvfmt_detector.py", tofile="r416_probe_det.py",
    )
    with open(os.path.join(ROOT, DIFF_OUT), "w", newline="\n") as f:
        f.writelines(diff)
    ov_md5 = hashlib.md5(overlay.encode("utf-8")).hexdigest()
    print(f"R416_OVERLAY_OK detector={src_md5} overlay={ov_md5} "
          f"lines={text.count(chr(10))}+{FM_BLOCK.count(chr(10))} "
          f"census={len(FORMS)} forms")
    print(f"  the overlay: {OVERLAY_OUT}")
    print(f"  the derivation diff: {DIFF_OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
