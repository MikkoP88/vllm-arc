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

# arc r418 (2026-12-12): the tenth defect -- the PTRS-FORM STRIDE LOSS.
# discover() certifies the TRUE per-layer views here, but the stock XPU
# connector keeps only their raw addresses:
# VLLMPagedMemXPUConnectorV2._initialize_pointers fills a uint64 pointer
# tensor (kv_cache_pointers.numpy()[:] = [t.data_ptr() for t in
# kv_caches], xpu_connectors.py:130) and hands THAT to
# multi_layer_kv_transfer -- the live form is always ptrs (the r394i
# bank: form=ptrs 22/22), never the list every offline proof since r43
# exercised. A pointer carries no stride, so the shadow's ptrs branch
# rebuilt each layer through _tensor_from_ptr, whose e01 form is the
# C-contiguous stride product: page pitch 589,824 over a BLNHC pool
# whose pitch is 6,893,568. Every page but page 0 of every store and
# every load then addressed foreign rows -- self-consistent through
# that same view (FM2/FM3 byte-true), invisible to the engine: the
# served pass-2 salad with ZERO draft acceptance. discover() is the one
# seat that still sees the certified tensors: publish them, keyed by
# the only identity the pointer preserves.
_REG_ATTR = "_arc_pool_page_views"


def _arc_pool_registry():
    """The per-process registry the detector and the transfer shadow
    share. It lives on lmcache_native -- the ONE object both kit files
    already import (the p41b exec_module pattern: two separate
    namespaces, neither importing the other); create-if-missing on
    either side makes the landing order irrelevant."""
    reg = getattr(lmcache_native, _REG_ATTR, None)
    if reg is None:
        reg = {}
        setattr(lmcache_native, _REG_ATTR, reg)
    return reg


def _arc_publish_pool_views(kv_caches, bs):
    """Key every certified layer view by its data pointer, as the 4-D
    page view the transfer indexes: (NB, BS, TWO, HS). The reshape must
    be a VIEW (data_ptr + storage identity -- the r396 silent-copy law);
    a copy here would publish a third buffer and every transfer through
    it would miss the pool. Entries live for the process, like the
    connector's own kv_cache_pointers_on_gpu cache; a pool re-registered
    at the same address overwrites its entry."""
    reg = _arc_pool_registry()
    for x in kv_caches:
        page = x.reshape(int(x.shape[0]), bs, 2, int(x.shape[4]))
        if (
            page.data_ptr() != x.data_ptr()
            or page.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
        ):
            raise ValueError(
                "arc r418: the page-view reshape COPIED (data_ptr "
                f"{page.data_ptr()} != {x.data_ptr()}) -- refusing to "
                "publish a third buffer to the transfer registry"
            )
        reg[int(x.data_ptr())] = page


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
                # any pitch. (r418 correction: that holds ONLY for the
                # view the shadow indexes -- the stock XPU connector
                # hands the transfer raw POINTERS, never these views, and
                # the from-ptr reconstruction assumed the contiguous
                # pitch; the registry below carries the true view across
                # the pointer. r412 correction: this note originally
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
                        # arc r418: publish the certified views -- the
                        # stride-true page view the shadow's ptrs branch
                        # consumes instead of the stride-blind from-ptr
                        # reconstruction (the tenth defect).
                        _arc_publish_pool_views(kv_caches, bs)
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
# --- arc r420 (2026-12-12): the REGISTERED-READBACK probe. The r418 leg  ---
# --- convicted the r416 readback: it re-read the pool through the SAME   ---
# --- view the transfer used -- a from-ptr reconstruction whose pitch is  ---
# --- the C-contiguous product -- so a misaddressed transfer and its      ---
# --- readback agreed (FM2/FM3 byte-true over a bundle of foreign rows).  ---
# --- Four changes, capture only: (1) the readback walks the REGISTERED   ---
# --- page view (lmcache_native._arc_pool_page_views, the r418 detector's ---
# --- publish) and NEVER a from-ptr fallback -- an unregistered pointer   ---
# --- is a per-layer UNREG-READBACK fail, never green; (2) a second       ---
# --- readback by an INDEPENDENT mechanism: contiguous token runs inside  ---
# --- a page are basic-indexing slices (page[b, t0:t0 + n]), no           ---
# --- advanced-indexing kernel, so a gather/scatter that honored the      ---
# --- wrong strides disagrees with it even when the same-view re-read     ---
# --- agrees; (3) D2H freezes those slice rows BEFORE the transfer (the   ---
# --- frozen-snapshot compare); (4) the line carries readback=reg= slice= ---
# --- frozen= and nz= (max block >= 1: block 0 is the one block both      ---
# --- views address alike -- a clean line at nz=0 is NOT a stride proof). ---
# --- The r416 seat machinery below is byte-unchanged.                    ---
# ---------------------------------------------------------------------------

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
_FM_REG_ATTR = "_arc_pool_page_views"
_FM_REG_SAID = False


def _fm_raw(t):
    """Flatten -> cpu -> contiguous -> raw bytes (any dtype; fp8 is 1 byte,
    bf16 reinterprets to 2x uint8 -- byte-true for equality either way)."""
    f = t.detach().reshape(-1).to("cpu").contiguous()
    return f.view(torch.uint8).numpy().tobytes()


def _fm_runs(slots, bs):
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
            fails[:4])

def _fm_wrap(key_value, key_value_ptrs, slot_mapping, paged_memory_device,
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
                _rt_capture(key_value, slot_mapping, h2d, frozen,
                            int(block_size), int(skip_prefix_n_tokens))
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

# ---- THE r424 CONTENT ROUND-TRIP REGISTRY (appended by the r424
# generator; the detector bytes + the r420 capture block above are the
# r420 vehicle, byte-identical) ----
# Every r420 readback proves a SEAM against its OWN sides: the stored
# bundle against the frozen pool rows, the written pool rows against the
# source bundle. This block closes the two ends of the EXTERNAL STORE by
# CONTENT: at every store it hashes each token row of the frozen
# pre-transfer snapshot (what the store was GIVEN); at every load it
# hashes each row the transfer handed back (what the store RETURNED).
# A HIT = a row this process handed the store; a MISS = a row it never
# stored (zero_miss = all-zero missed rows: unwritten memory); off_miss =
# NON-ZERO hit rows stored at ANOTHER intra-block offset (a token always
# sits at position % block_size, so a faithful restore is offset-true).
# The all-zero rows are counted on BOTH sides (store zero= / load zhit=):
# a zero row carries no position and its identity is vacuous -- the
# identity gate's non-vacuity term is hits - zhit >= 1. THE LINEAGE: a
# hit is the PROBE's own row only if one of the probe's OWN pass-1 store
# events CARRIED it. The runner ARMS this registry around pass 1 (the
# file _RT_P1_FLAG: created before pass 1, removed after): every store
# that sees it prints p1=1 and joins its rows to _RT_P1, and every load
# line counts the hits an armed store carried (p1n). First-store indices
# (src0 / smin..smax) are a RECORD, never the lineage: a
# request-independent row keeps its older first store while the probe's
# own store carried it (a row ANOTHER request stored through this SAME
# worker also hits, at the same intra-block offset). SCOPE: the armed
# TWO_HS attention-tier rows ONLY -- the idx + mamba tiers ride other
# routes; a green registry NARROWS the hunt, never clears them. One
# registry per TP worker (pid= + dev= tags on every line). Capture only:
# the worst case is an RT-FAIL line.
import itertools  # noqa: E402
import os  # noqa: E402

_RT_SI = itertools.count()  # the store-event index (per worker)
_RT_LI = itertools.count()  # the load-event index (per worker)
_RT_ROWS = {}  # row-content md5 -> (first store index, block, offset)
_RT_P1 = set()  # row-content md5s an ARMED store handed over (the probe's window)
_RT_P1_FLAG = "/root/rt_p1.on"  # the runner's arm signal (created before pass 1, removed after)
_RT_PID = os.getpid()


def _rt_slots(slot_mapping, kv_device, skip):
    """The fm mask: the valid slots (>= 0) minus the skip prefix -> the
    cpu slot list + the device mask (the fm verify's own construction)."""
    slots_kv = slot_mapping.to(dtype=torch.long).to(kv_device)
    valid = slots_kv >= 0
    if int(skip) > 0:
        valid[:int(skip)] = False
    return slots_kv[valid].to("cpu").tolist(), valid


def _rt_row_digest(parts):
    """md5 over ONE token row: its per-layer K/V byte slices, layer order."""
    return hashlib.md5(b"".join(parts)).digest()


def _rt_row_bytes(raws, n):
    """Per-layer bytes per row (len // rows), refusing a ragged layer."""
    rbs = [len(raw) // n for raw in raws]
    for raw, rb in zip(raws, rbs, strict=True):
        if rb * n != len(raw):
            raise ValueError(f"row size mismatch n={n} "
                             f"lens={[len(r) for r in raws]}")
    return rbs


def _rt_desc(item):
    return -item[1]


def _rt_row_parts(raws, rbs, j):
    return [raw[j * rb:(j + 1) * rb]
            for raw, rb in zip(raws, rbs, strict=True)]


def _rt_is_zero(parts):
    return all(not part.strip(b"\x00") for part in parts)


def _rt_index_rows(frozen, slots_cpu, block_size, si, armed=False):
    """The STORE pure core: index every frozen row -> (the row count,
    the all-zero row count: a zero row is a row the store was GIVEN
    empty -- unwritten pool memory, the arm state). The FIRST store of a
    content keeps its lineage (a re-store never overwrites: src0 always
    names the first time the row was handed over). An ARMED store (the
    runner's pass-1 window open) adds EVERY row it carries to _RT_P1 --
    the set the load side counts (p1n): a hit is the probe's own row
    iff an armed store carried it."""
    n = len(slots_cpu)
    if n == 0:
        return 0, 0, armed
    rbs = _rt_row_bytes(frozen, n)
    bs = int(block_size)
    zero = 0
    for j in range(n):
        parts = _rt_row_parts(frozen, rbs, j)
        if _rt_is_zero(parts):
            zero += 1
        dg = _rt_row_digest(parts)
        if dg not in _RT_ROWS:
            _RT_ROWS[dg] = (si, slots_cpu[j] // bs, slots_cpu[j] % bs)
        if armed:
            _RT_P1.add(dg)
    return n, zero, armed


def _rt_lookup_rows(raws, n, slots_cpu, block_size):
    """The LOAD pure core -> (hits, misses, zero_miss, distinct_miss,
    off_miss, srcn, sbhit, src0, srctop, zhit, smin, smax, p1n). An
    all-zero row carries no position information (zeros stored anywhere
    hit zeros loaded anywhere), so it never counts as an offset miss:
    every all-zero HIT is counted in zhit instead -- the identity's
    VACUITY term (the non-vacuity law is hits - zhit >= 1: at least one
    NON-ZERO row identified). smin/smax = the smallest/largest first-
    store index among the hit rows (-1 when nothing hits): a RECORD
    term. p1n = the hits an ARMED store carried -- THE LINEAGE (the
    runner's gate holds p1n == hits)."""
    rbs = _rt_row_bytes(raws, n)
    hits = zero = off = sbhit = zhit = p1n = 0
    smin = smax = -1
    missed = set()
    hist = {}
    src0 = (-1, -1)
    for j in range(n):
        parts = _rt_row_parts(raws, rbs, j)
        dg = _rt_row_digest(parts)
        got = _RT_ROWS.get(dg)
        if got is None:
            missed.add(dg)
            if _rt_is_zero(parts):
                zero += 1
            continue
        hits += 1
        if dg in _RT_P1:
            p1n += 1
        zrow = _rt_is_zero(parts)
        if zrow:
            zhit += 1
        hist[got[:2]] = hist.get(got[:2], 0) + 1
        if src0 == (-1, -1):
            src0 = got
        if smin < 0 or got[0] < smin:
            smin = got[0]
        if got[0] > smax:
            smax = got[0]
        if slots_cpu is not None:
            if got[1] == slots_cpu[j] // int(block_size):
                sbhit += 1
            if not zrow and got[2] != slots_cpu[j] % int(block_size):
                off += 1
    top = sorted(hist.items(), key=_rt_desc)[:3]
    srctop = "+".join(f"{k[0]}.{k[1]}x{v}" for k, v in top)
    return (hits, n - hits, zero, len(missed), off, len(hist), sbhit, src0,
            srctop, zhit, smin, smax, p1n)


def _rt_capture(key_value, slot_mapping, h2d, frozen, block_size,
                skip_prefix_n_tokens):
    """The rt seat: called INSIDE the fm print arm, after the fm readback
    (the transfer is complete; on H2D the slab holds the loaded rows).
    Adds capture only; its own exception is its own line class."""
    try:
        kv_device = key_value.device
        slots_cpu, valid = _rt_slots(slot_mapping, kv_device,
                                     skip_prefix_n_tokens)
        n = len(slots_cpu)
        if n == 0:
            print("[r424rt] skip empty", flush=True)
            return
        bs = int(block_size)
        lo = min(slots_cpu) // bs
        hi = max(slots_cpu) // bs
        if h2d:
            raws = [_fm_raw(key_value[:, lid, valid, :].transpose(0, 1))
                    for lid in range(int(key_value.size(1)))]
            (hits, misses, zero, muniq, off, srcn, sbhit, src0, src,
             zhit, smin, smax, p1n) = _rt_lookup_rows(raws, n, slots_cpu, bs)
            li = next(_RT_LI)
            print(f"[r424rt] load li={li} rows={n} hit={hits} "
                  f"miss={misses} mzero={zero} muniq={muniq} "
                  f"off_miss={off} zhit={zhit} p1n={p1n} srcn={srcn} "
                  f"sbhit={sbhit} smin={smin} smax={smax} "
                  f"blk={lo}-{hi} src0={src0[0]} srcblk={src0[1]} "
                  f"src={src} dev={kv_device} pid={_RT_PID}", flush=True)
        else:
            if not frozen or any(not fz for fz in frozen):
                print("[r424rt] store skip (no frozen snapshot: the "
                      "freeze returned None or a non-tensor view)",
                      flush=True)
                return
            si = next(_RT_SI)
            armed = os.path.exists(_RT_P1_FLAG)
            rows, zero, armed = _rt_index_rows(frozen, slots_cpu, bs, si,
                                               armed)
            print(f"[r424rt] store si={si} rows={rows} "
                  f"blk={lo}-{hi} zero={zero} p1={int(armed)} "
                  f"dev={kv_device} pid={_RT_PID}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[r424rt] RT-FAIL {e!r}", flush=True)

# ---- THE r427 IDX/MAMBA ROUND-TRIP REGISTRY (appended by the r427
# generator; every byte above is the r424 vehicle, byte-identical). ----
# The r424 registry closed the external store's two ends at the armed
# TWO_HS attention tier only -- its own scope law names the idx + mamba
# tiers as other routes. This block closes THOSE tiers at their
# connector seams, the one route each tier's objects ever take:
#   idx  QSAIdxPageConnector.from_gpu (store: idx pool -> CPU MemoryObj)
#        QSAIdxPageConnector.to_gpu   (load: CPU MemoryObj -> idx pool;
#        the batched forms delegate per object, so the per-object seats
#        see every transfer)
#   mam  MambaPageConnector.batched_from_gpu (store: the frozen CPU
#        boundary seeds fill the CPU MemoryObj -- lmc_seed_bytes)
#        MambaPageConnector.batched_to_gpu   (load: the returned obj's
#        bytes are parked into the lmc_seed holder)
# The identity law per tier: at every STORE the object's byte digest is
# registered under the chunk start it was stored for; at every LOAD the
# returned object's digest is looked up. hit = the exact bytes THIS
# process handed the external store; pos = the hit's stored start ==
# this load's start (the key-lineage term: the object THIS boundary
# asked for, never another chunk's); zero = the all-zero object (an
# unwritten object carries no position -- its identity is vacuous, so a
# zero hit never counts a pos miss and never proves non-vacuity); p1n =
# the hits an ARMED store carried (the runner's pass-1 window, the same
# /root/rt_p1.on signal the attention registry rides). Capture only:
# the worst case is a [r427mx] RT-FAIL line, never a raised engine.
# The boot lines ([mxwrap] *) ride stderr: this body runs on the import
# chain, inside capture windows that fullmatch the vehicle's own stdout;
# the serve log carries both streams (> serve_full.log 2>&1).
import threading  # noqa: E402
import time  # noqa: E402

# THE LIVE-MODULE LAW: the adapter's classes at transfer time live under
# the VENDORED name (the r41b HMA connector hook swaps the kit file in
# as vllm...lmcache_integration.vllm_v1_adapter); a kit-path import of
# the same file is a SECOND module object whose classes never transfer.
_MX_ADAPTER = ("vllm.distributed.kv_transfer.kv_connector.v1."
               "lmcache_integration.vllm_v1_adapter")
_MX_TIERS = (("idx", "QSAIdxPageConnector", ("from_gpu", "to_gpu")),
             ("mam", "MambaPageConnector", ("batched_from_gpu", "batched_to_gpu")))
_MX_TI = {}
_MX_LI = {}
_MX_ROWS = {}
_MX_P1 = {}
_MX_PID = os.getpid()
_MX_FLAG = "/root/rt_p1.on"


def _mx_raw(t):
    f = t.detach().reshape(-1).to("cpu").contiguous()
    return f.view(torch.uint8).numpy().tobytes()


def _mx_armed():
    try:
        return os.path.exists(_MX_FLAG)
    except OSError:
        return False


def _mx_store(tier, raw, st):
    # the lineage record: a digest carries its FIRST store (the src terms)
    # AND the SET of chunk starts it was stored under -- the same content
    # legitimately re-stores under several starts (every loaded pass
    # re-stores the probe chunks), so identity is "stored under THIS start"
    reg = _MX_ROWS.setdefault(tier, {})
    ar = _mx_armed()
    si = next(_MX_TI.setdefault(tier, itertools.count()))
    dg = hashlib.md5(raw).digest()
    got = reg.get(dg)
    if got is None:
        reg[dg] = [si, int(st), {int(st)}]
    else:
        got[2].add(int(st))
    if ar:
        _MX_P1.setdefault(tier, set()).add(dg)
    print(f"[r427mx] store tier={tier} si={si} start={int(st)} bytes={len(raw)} "
          f"zero={int(not raw.strip(chr(0).encode()))} p1={int(ar)} pid={_MX_PID}", flush=True)


def _mx_load(tier, raw, st):
    reg = _MX_ROWS.get(tier) or {}
    p1 = _MX_P1.get(tier) or set()
    li = next(_MX_LI.setdefault(tier, itertools.count()))
    dg = hashlib.md5(raw).digest()
    z = int(not raw.strip(chr(0).encode()))
    got = reg.get(dg)
    hit = 1 if got is not None else 0
    zh = 1 if (hit and z) else 0
    # a zero hit is position-vacuous (the zero-row law); a non-zero hit must
    # have been stored under THIS load's chunk start (the key-lineage term)
    po = 1 if (hit and (z or int(st) in got[2])) else 0
    pn = 1 if (hit and dg in p1) else 0
    print(f"[r427mx] load tier={tier} li={li} start={int(st)} bytes={len(raw)} "
          f"hit={hit} miss={1 - hit} zero={z} zhit={zh} pos={po} p1n={pn} "
          f"src_si={got[0] if got else -1} src_start={got[1] if got else -1} "
          f"nstarts={len(got[2]) if got else 0} pid={_MX_PID}", flush=True)


def _mx_wrap_one(fn, tier, name, batched):
    # the factory law: every wrapper binds its OWN fn/name/tier -- a def
    # inside the install loop would capture the loop variables by
    # reference and all wraps would see the LAST method
    def wrapped(self, *a, **kw):
        ret = fn(self, *a, **kw)  # the real work; its raises propagate
        try:
            # positional OR keyword forms: a start is read from argv first,
            # then from the keyword; an absent start is -1 (never a pos hit)
            if batched:
                objs = list(a[0] if a else kw.get("memory_objs") or [])
                starts = a[1] if len(a) > 1 else kw.get("starts")
                starts = list(starts) if starts is not None else [-1] * len(objs)
            else:
                objs = [a[0] if a else kw.get("memory_obj")]
                starts = [a[1] if len(a) > 1 else kw.get("start", -1)]
            for obj, st in zip(objs, starts):
                raw = _mx_raw(obj.tensor)
                if name.endswith("from_gpu"):
                    _mx_store(tier, raw, st)
                else:
                    _mx_load(tier, raw, st)
        except Exception as e:  # noqa: BLE001
            print(f"[r427mx] RT-FAIL tier={tier} m={name} {e!r} pid={_MX_PID}",
                  flush=True)
        return ret

    wrapped._arc_mx_mark = True
    wrapped.__name__ = name
    return wrapped


def _mx_install(cls, tier, methods):
    n = 0
    for name in methods:
        fn = cls.__dict__.get(name)
        if fn is None:
            continue
        if getattr(fn, "_arc_mx_mark", False):
            n += 1  # already wrapped (a re-entry counts, never double-wraps)
            continue
        setattr(cls, name, _mx_wrap_one(fn, tier, name, name.startswith("batched_")))
        n += 1
    return n


def _mx_try_install():
    # NEVER imports the adapter: this body runs inside lmcache's own
    # import chain (the detector wheel hook), when the adapter is absent
    # or mid-exec. None = not ready yet.
    mod = sys.modules.get(_MX_ADAPTER)
    if mod is None:
        return None
    if getattr(getattr(mod, "__spec__", None), "_initializing", False):
        return None
    n = 0
    seats = []
    for tier, cname, methods in _MX_TIERS:
        c = getattr(mod, cname, None)
        if c is None:
            seats.append(cname + ":absent")
            continue
        k = _mx_install(c, tier, methods)
        seats.append(cname + ":" + str(k))
        n += k
    return n, seats


def _mx_bootline(s):
    # THE STREAM LAW: the boot lines ride stderr -- this module body runs on
    # lmcache's import chain, inside capture windows that fullmatch the
    # vehicle's OWN stdout (the r420 proof's P2a arm over the same file);
    # the serve log carries both streams (the r386 script: > serve_full.log
    # 2>&1). The registry lines print at transfer time, on stdout like
    # every other registry.
    print(s, file=sys.stderr, flush=True)


def _mx_announce(n, seats, deferred):
    if n == 4:
        _mx_bootline(f"[mxwrap] installed methods={n} seats={','.join(seats)} "
                     f"deferred={deferred} pid={_MX_PID}")
    else:
        _mx_bootline(f"[mxwrap] SEAT-MISSING methods={n} seats={','.join(seats)} "
                     f"deferred={deferred} pid={_MX_PID}")


def _mx_defer():
    deadline = time.monotonic() + 300.0
    while time.monotonic() < deadline:
        time.sleep(0.05)
        try:
            r = _mx_try_install()
        except Exception as e:  # noqa: BLE001
            _mx_bootline(f"[mxwrap] PROBE-FAIL {e!r} pid={_MX_PID}")
            return
        if r is not None:
            _mx_announce(r[0], r[1], 1)
            return
    _mx_bootline(f"[mxwrap] NOT-INSTALLED timeout adapter-absent pid={_MX_PID}")


def _mx_boot():
    try:
        r = _mx_try_install()
        if r is not None:
            _mx_announce(r[0], r[1], 0)
            return
        mod = sys.modules.get(_MX_ADAPTER)
        state = "absent" if mod is None else "initializing"
        _mx_bootline(f"[mxwrap] deferred adapter={state} pid={_MX_PID}")
        threading.Thread(target=_mx_defer, name="r427mx", daemon=True).start()
    except Exception as e:  # noqa: BLE001
        _mx_bootline(f"[mxwrap] PROBE-FAIL {e!r} pid={_MX_PID}")


_mx_boot()
