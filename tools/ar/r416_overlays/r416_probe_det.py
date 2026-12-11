# arc r43 (2026-10-29): lmcache kv-format detector override.
#
# This engine's hybrid FA-XPU attention pool is a single stacked tensor
# (num_blocks, 2=K/V, block_size, kv_heads*head_size) whose PHYSICAL memory
# order is (num_blocks, block_size tokens, K/V, kvdim) -- per-token K/V
# interleaving (strides (2*bs*kvd, kvd, 2*kvd, 1)).
#
# Upstream lmcache's VLLM detector cannot express that layout: the raw
# rank-4 pool lands on the fused-CS branch whose kernel slot model counts
# K/V as separate slot units, folding every page P onto page P//2 (the
# N2/N4-class warm re-hit integrity break root-caused this leg), and no
# 5-D discover() branch places TWO on axis 3.
#
# The byte-true fix (adapter hands a zero-copy 5-D view (NB, BS, 1, TWO,
# kvdim), same storage/data_ptr as the pool -- contiguous on the dense
# r43/TQ lanes, BLNHC-strided on the r410 FlashAttention-wrapper lane):
# map it to NL_X_NB_BS_NH_TWO_HS with NH=1, HS=kvdim. That format's kernel
# addressing -- slot s -> block s//BS, within token nh*TWO*HS + two*HS +
# hs -- is exactly the pool's physical stride math, one slot per token,
# both K and V moved per slot. The singleton NH axis may sit on dim 1 or
# dim 2 depending on the contiguity recovery's stride sort: the REGISTER-
# time stock recovery (initialize_kvcaches_ptr) re-sorts the strided kit
# views BEFORE discover() ever sees them (the ninth defect, located live
# at r394g), so the guard admits BOTH positions -- NH at dim 2 (the view
# as handed) via the dim-1 token-stride triple, NH at dim 1 (the
# stock-recovered form) via the dim-2 triple -- and canonicalizes the
# dim-1 form back with a metadata-only permute (data_ptr preserved; the
# r396 silent-copy law forbids reshape on the strided class). The
# residual reshape canonicalization only ever sees contiguous forms.
#
# Source-override kit file (p41b exec_module pattern); the installed
# lmcache tree is never edited.

# Third Party
import torch

# First Party
import lmcache.lmcache_native as lmcache_native

_ORIG_DISCOVER = None
_ORIG_IS_STATIC = False


def _arc_discover(self, kv_caches, layout_hints):
    try:
        if (isinstance(kv_caches, list) and kv_caches and isinstance(kv_caches[0], torch.Tensor)):
            t = kv_caches[0]
            if (t.dim() == 5 and int(t.shape[0]) >= 16 and int(t.shape[3]) == 2
                    and int(t.shape[4]) >= 128):
                # arc r410: the OLD t.is_contiguous() gate here rejected
                # the qwen4 FlashAttention wrapper's BLNHC strided views
                # (the r409b banked geometry: (301, 1152, 1, 2, 256)
                # strides (6893568, 512, 512, 256, 1) -- the page stride
                # is the wrapper group's full 11-layer pitch, never the
                # contiguous 589,824) and dropped the lane back onto stock
                # NL_X_NB_BS_NH_CS discovery: the self-consistent
                # layout-wrong transfer the r394f/r409b salad class
                # convicted live. Admit instead the pair-row class the
                # adapter's r410 view certifies: bytes within a head
                # contiguous (stride4 == 1), the TWO axis steps exactly
                # one head (stride3 == HS), token rows abut inside a page
                # (stride1 == 2*HS). A contiguous tensor of this shape
                # satisfies all three, so the dense r43 and TQ views pass
                # unchanged; the page pitch (stride0) stays free -- the
                # shadow transfer's advanced indexing is stride-true for
                # any pitch. (r412 correction: this note originally
                # claimed the strided class always arrives with NH at
                # dim 2 -- the register-time recovery proved otherwise,
                # the ninth defect. Post-r412 the residual reshape only
                # ever sees contiguous forms: the recovered strided
                # dim-1 class is permuted back above, and the dim-2
                # classes satisfy shape[1] == bs, so the r396
                # silent-copy law cannot fire here.)
                _s = t.stride()
                _hs = int(t.shape[4])
                # arc r412 (the ninth defect, located live at r394g): the
                # REGISTER-time stock recovery (initialize_kvcaches_ptr ->
                # attempt_permute_to_contiguous_view, gpu_connectors.py:145)
                # re-sorts the strided kit views BEFORE discover() ever sees
                # them. The size-1 head axis of the unflatten+permute view
                # carries the torch-2.13 natural stride bs*row (589,824 on
                # the banked qwen4 geometry -- the quirk the r410 proof
                # documented), which EXCEEDS the token stride (512), so the
                # descending stride sort moves NH dim-2 -> dim-1: discover
                # receives (301, 1, 1152, 2, 256) strides (6893568, 589824,
                # 512, 256, 1). The r410 triple pinned the token stride at
                # dim 1 only; the recovered form fell past it to stock
                # discovery and died at detection.py:68 (ValueError -> the
                # first attn store dropped -> zero external stores -> zero
                # loads while every mechanical gate read green). Admit BOTH
                # singleton-NH positions: _nh2 keeps the r410 triple
                # EXACTLY (byte-identical acceptance for every class it
                # passed); _nh1 adds the recovered form -- the token stride
                # at dim 2 with the NH singleton at dim 1. Canonicalize the
                # dim-1 form back with a METADATA-ONLY permute (data_ptr
                # preserved; the r396 silent-copy law forbids reshape on
                # the strided class -- the recovered form is dim-0-padded
                # strided, so the residual reshape below must never see
                # it). A contiguous dim-1 form satisfies BOTH flags; _nh2
                # wins by order, so that class keeps its r410 reshape path.
                _nh2 = int(_s[1]) == 2 * _hs
                _nh1 = int(_s[2]) == 2 * _hs and int(t.shape[1]) == 1
                if int(_s[4]) == 1 and int(_s[3]) == _hs and (_nh2 or _nh1):
                    _form = "dim2"
                    if _nh1 and not _nh2:
                        kv_caches = [x.permute(0, 2, 1, 3, 4) for x in kv_caches]
                        t = kv_caches[0]
                        _form = "dim1rec"
                    # BS floor is the vLLU block-size minimum (16), not the
                    # r43 model's page size: the original >= 256 bound was
                    # overfit and rejected every small-block engine
                    # (gemma-4 boots block_size 64), which dropped uniform
                    # hybrids into stock discovery and the mem_kernels
                    # fallback wedge (r108w: results/2026-11-06-p628-gemma4/
                    # phaseC/cert16_boot/).
                    if int(t.shape[2]) == 1 and int(t.shape[1]) >= 16:
                        bs = int(t.shape[1])
                    elif int(t.shape[1]) == 1 and int(t.shape[2]) >= 16:
                        bs = int(t.shape[2])
                    else:
                        bs = 0
                    if bs:
                        kv_caches = [
                            x.reshape(x.shape[0], bs, 1, 2, x.shape[4])
                            if int(x.shape[2]) != 1 or int(x.shape[1]) != bs else x for x in kv_caches
                        ]
                        print(
                            "[r43kvfmt] arc interleaved attn pool -> "
                            "NL_X_NB_BS_NH_TWO_HS "
                            f"(NB={int(t.shape[0])} BS={bs} TWO=2 "
                            f"HS={int(t.shape[4])} "
                            f"strided={not t.is_contiguous()} "
                            f"form={_form})",
                            flush=True,
                        )
                        return (
                            lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_TWO_HS,
                            kv_caches,
                        )
    except Exception:  # noqa: BLE001
        pass
    if _ORIG_IS_STATIC:
        return _ORIG_DISCOVER(kv_caches, layout_hints)
    return _ORIG_DISCOVER(self, kv_caches, layout_hints)


def _install(mod):
    global _ORIG_DISCOVER, _ORIG_IS_STATIC
    raw = vars(mod.VLLM_Detector)["discover"]
    if isinstance(raw, staticmethod):
        _ORIG_IS_STATIC = True
        _ORIG_DISCOVER = raw.__func__
    else:
        _ORIG_DISCOVER = raw
    mod.VLLM_Detector.discover = _arc_discover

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
            if hashlib.md5(_fm_raw(got)).digest() == \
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
