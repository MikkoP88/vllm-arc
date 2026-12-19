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

# ---- THE r429 KEY-IDENTITY REGISTRY + THE VALUE CAPTURE LADDER
# (appended by the r429 generator; every byte above is the r427 vehicle,
# byte-identical). ----
# The r429 adapter patch composes ONE role-symmetric engine KV-dtype
# identity signature (lmcache.tag.kv_dtype) into every LMCache key seat.
# This block closes that claim by capture and walks the VALUE path it
# guards, end to end (the plan's CAP-1..CAP-4 ladder):
#   [kvkey]  THE KEY SEAT -- every CacheEngineKey this process makes
#            (TokenDatabase._make_key_by_hash, defined ONCE on the ABC;
#            both token databases call it): cfg= the request-configs
#            presence, tag= the tag in the KEY, lost= the cfg carried it
#            and the key did not, sig8= the tag value's md5 prefix (the
#            full signature once per new value -- the key-space line the
#            boot [kvtag] line declares), dt= the key's dtype term,
#            h= the chunk hash. The counters never stop (kn/kt/ku/kl
#            ride every [kvop] line) after the per-key lines cap.
#   [kvop]   THE ENGINE OPS -- store / retrieve / lookup on
#            LMCacheEngine: keys= the keys this op made, tag= of them
#            tagged, ret= (lookup) the hit depth; [kvhit] the lookup
#            authority's batched_contains (n / hit / tag).
#   [cap1]   POOL-VIEW, the store SOURCE (armed window only): idx -- the
#            pool blocks re-gathered AFTER the real from_gpu vs the
#            object it filled (eq=<layers equal>/<layers>); mam -- the
#            frozen boundary seed vs the object prefix (eq=, pad=,
#            pages=).
#   [cap2]   MEMORYOBJ, the STORE COPY (armed only): the object's md5
#            BEFORE the real put (batched_put ref-counts every object
#            down); c1= the CAP-1 link -- mx:1 = the exact object the r427
#            registry saw at the connector seat (idx/mam, whole-object
#            digest); rt:h/n = the r424 row-registry hits (attention).
#   [cap3]   STORAGE, the READ-BACK (always): at batched_get, the object
#            the backend returned -- judged= the key had an armed put,
#            rt= its digest equals that put's (THE STORE->LOAD TERM).
#   [cap4]   RESTORE, the LOAD PLACEMENT (always): idx -- the pool blocks
#            read back AFTER the real to_gpu vs the object; mam -- the
#            holder the connector parked (hold=) and the TRUE placement,
#            the p41 glue's _lmc_seed_write pool pages read back vs the
#            seed (eqp=), eq3= the seed is a cap3 load, eqh= a parked
#            holder. (Attention's CAP-1/CAP-4 are the r420 fm seam:
#            [fm2] frozen pool rows vs the stored bundle, [fm3] the
#            written pool rows vs the loaded bundle.)
# Every line names its object by digest (dg=): cap1 <-> cap2 <-> cap3
# <-> cap4 either carry the same bytes or the chain breaks at a NAMED
# seat. Capture only: the worst case is a *-FAIL line, never a raised
# engine. The boot lines ([kvwrap] / [kvseedwrap]) ride stderr (the r427
# stream law); the registry lines print on stdout like every other.
_KV_PID = os.getpid()
_KV_TAG = "kv_dtype"  # the engine identity tag name (lmcache.tag.kv_dtype)
_KV_PFX = "lmcache.tag."
_KV_FLAG = _RT_P1_FLAG  # the runner's arm signal (every registry rides it)
_KV_KEYMAX = 60000  # per-key lines per process; the counters never stop
_KV_LOCK = threading.Lock()
_KV_CTX = threading.local()  # the op context the key seat counts into
_KV_KN = [0]  # keys made (per process)
_KV_KT = [0]  # ... carrying the tag
_KV_KU = [0]  # ... untagged
_KV_KL = [0]  # ... tag-lost (the cfg carried it, the key did not)
_KV_SIGS = {}  # tag value -> the first key index that carried it
_KV_PUT = {}  # id(storage_manager) -> {key string: the armed put's md5}
_KV_PUTN = [0]  # armed objects hashed at the put seat
_KV_GETN = [0]  # objects hashed at the get seat
_KV_DG3 = {}  # tier -> the load-side object digests (cap3)
_KV_HDG = set()  # the mamba holder digests the connector parked
_KV_LM = ("lmcache.v1.token_database", "lmcache.v1.cache_engine",
          "lmcache.v1.storage_backend.storage_manager")
_KV_SEED_MOD = "vllm_gaudi.xpu.patches.mamba_lmcache_glue"
_KV_SEED_MU = "vllm.v1.worker.mamba_utils"
# THE ARM LAW: this block is INERT (no installs, no boot lines, no poll
# threads -- a truly zero-delta exec) unless the env names it. The three
# pinned preflight proofs (r420 / r424 / r428) exec THE OVERLAY THE LEG
# SERVES and assert EXACT stdout/stderr slices on their own registry
# lines; they were authored against the r427 vehicle, not this block, so
# this block must never install beside them. The live leg sets the env in
# the serve launch env; the r429 tag proof sets it for its own exec arms.
_KV_ARM = os.environ.get("VLLM_ARC_R429_LADDER") == "1"


def _kv_sig(cfg):
    """The engine identity tag value in a request-configs mapping, or None."""
    try:
        v = cfg.get(_KV_PFX + _KV_TAG)
    except AttributeError:
        return None
    return None if v is None else str(v)


def _kv_ktags(key):
    """The key's own tag table ({name: value}) -- read from the KEY."""
    out = {}
    try:
        for name, val in (getattr(key, "tags", None) or ()):
            out[str(name)] = str(val)
    except Exception:  # noqa: BLE001
        pass
    return out


def _kv_note_key(key, cfg):
    """The key seat's record. THE LOST TERM: the request configs carried the
    tag and the made key does not -- the seat dropped it (the F1 defect's
    last hiding place). The full signature prints once per NEW tag value
    per process: the census pins it byte-equal to the boot [kvtag] sig."""
    with _KV_LOCK:
        i = _KV_KN[0]
        _KV_KN[0] += 1
        incfg = _kv_sig(cfg)
        sig = _kv_ktags(key).get(_KV_TAG)
        hastag = int(sig is not None)
        if hastag:
            _KV_KT[0] += 1
        else:
            _KV_KU[0] += 1
        lost = int(incfg is not None and not hastag)
        _KV_KL[0] += lost
        ctx = getattr(_KV_CTX, "op", None)
        if ctx is not None:
            ctx[0] += 1
            ctx[1] += hastag
        if i >= _KV_KEYMAX:
            if i == _KV_KEYMAX:
                print(f"[kvkey] CAP n={i} pid={_KV_PID}", flush=True)
            return
        fresh = hastag and sig not in _KV_SIGS
        if fresh:
            _KV_SIGS[sig] = i
        tail = f" sig={sig}" if fresh else ""
        print(f"[kvkey] n={i} cfg={int(bool(cfg))} tag={hastag} lost={lost} "
              f"sig8={'-' if sig is None else hashlib.md5(sig.encode()).hexdigest()[:8]} "
              f"dt={getattr(key, 'dtype', None)} "
              f"h={getattr(key, 'chunk_hash', None)} pid={_KV_PID}{tail}",
              flush=True)


def _kv_wrap_mk(fn):
    # over TokenDatabase._make_key_by_hash (the ABC) and any subclass
    # override: the real key is made first, then recorded
    def wrapped(self, chunk_hash, request_configs=None, *a, **kw):
        key = fn(self, chunk_hash, request_configs, *a, **kw)
        try:
            _kv_note_key(key, request_configs)
        except Exception as e:  # noqa: BLE001
            print(f"[kvkey] KEY-FAIL {e!r} pid={_KV_PID}", flush=True)
        return key

    wrapped._arc_kv_mark = True
    wrapped.__name__ = "_make_key_by_hash"
    return wrapped


def _kv_install_mk(cls):
    # the ABC first, then every subclass that carries its OWN override (a
    # subclass without one resolves the ABC's wrapper through the MRO)
    n = 0
    fn = cls.__dict__.get("_make_key_by_hash")
    if fn is not None:
        if not getattr(fn, "_arc_kv_mark", False):
            cls._make_key_by_hash = _kv_wrap_mk(fn)
        n += 1
    for sub in cls.__subclasses__():
        n += _kv_install_mk(sub)
    return n


def _kv_tier(conn):
    cname = type(conn).__name__ if conn is not None else "-"
    if cname == "MambaPageConnector":
        return "mam"
    if cname == "QSAIdxPageConnector":
        return "idx"
    return "attn"


def _kv_instances():
    try:
        b = sys.modules["lmcache.v1.cache_engine"].LMCacheEngineBuilder
        return list(getattr(b, "_instances", {}).items())
    except Exception:  # noqa: BLE001
        return []


def _kv_short(name):
    return name.split("vllm-instance-")[-1]


def _kv_lab_eng(engine):
    for name, inst in _kv_instances():
        if inst is engine:
            return _kv_short(name), _kv_tier(
                getattr(engine, "gpu_connector", None))
    return "?", _kv_tier(getattr(engine, "gpu_connector", None))


def _kv_lab_sm(sm):
    for name, inst in _kv_instances():
        if getattr(inst, "storage_manager", None) is sm:
            return _kv_short(name), _kv_tier(
                getattr(inst, "gpu_connector", None))
    return "?", "-"


def _kv_wrap_op(fn, op):
    # LMCacheEngine.store / retrieve / lookup: the thread-local op context
    # counts the keys this op makes (the key seat runs on the same thread,
    # synchronously inside the op -- the lookup server thread included)
    def wrapped(self, *a, **kw):
        ctx = [0, 0]
        _KV_CTX.op = ctx
        try:
            ret = fn(self, *a, **kw)
        finally:
            _KV_CTX.op = None
        try:
            if op == "lookup":
                cfg = a[6] if len(a) > 6 else kw.get("request_configs")
                lid = a[4] if len(a) > 4 else kw.get("lookup_id")
                walk = ("m" if str(lid).startswith("m-") else "a") if lid else "-"
                rt = f" ret={ret}" if isinstance(ret, int) else ""
            else:
                cfg = kw.get("request_configs")
                walk = "-"
                rt = ""
            lab, tier = _kv_lab_eng(self)
            with _KV_LOCK:
                kn, kt, ku, kl = _KV_KN[0], _KV_KT[0], _KV_KU[0], _KV_KL[0]
            print(f"[kvop] op={op} eng={lab} tier={tier} cfg={int(bool(cfg))} "
                  f"keys={ctx[0]} tag={ctx[1]} walk={walk} kn={kn} kt={kt} "
                  f"ku={ku} kl={kl}{rt} pid={_KV_PID}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[kvop] OP-FAIL op={op} {e!r} pid={_KV_PID}", flush=True)
        return ret

    wrapped._arc_kv_mark = True
    wrapped.__name__ = op
    return wrapped


def _kv_attn_rows(t):
    """The attention object's rows in the r424 registry's own form (per-layer
    K/V byte slices, layer order) -> (hits, n, p1n, zhits), or None when the
    layout is not the KV_2LTD [2, L, T, HS] form."""
    if t.dim() != 4 or int(t.shape[0]) != 2:
        return None
    n = int(t.shape[2])
    if n <= 0:
        return None
    raws = [_fm_raw(t[:, lid, :, :].transpose(0, 1))
            for lid in range(int(t.shape[1]))]
    rbs = _rt_row_bytes(raws, n)
    hits = p1n = zhits = 0
    for j in range(n):
        parts = _rt_row_parts(raws, rbs, j)
        dg = _rt_row_digest(parts)
        if dg in _RT_ROWS:
            hits += 1
            p1n += int(dg in _RT_P1)
            zhits += int(_rt_is_zero(parts))
    return hits, n, p1n, zhits


def _kv_c1(tier, t, raw):
    """The CAP-1 link term for a [cap2]/[cap3] line: were these exact bytes
    registered at the store-side pool readback? idx/mam: the whole object
    (the r427 registry, by md5 digest); attention: each token row (the r424
    registry)."""
    if tier in ("idx", "mam"):
        reg = _MX_ROWS.get(tier) or {}
        return f"c1=mx:{int(hashlib.md5(raw).digest() in reg)}"
    if tier == "attn":
        r = _kv_attn_rows(t)
        if r is None:
            return "c1=rt:layout"
        return f"c1=rt:{r[0]}/{r[1]}:p{r[2]}:z{r[3]}"
    return "c1=-"


def _kv_wrap_put(fn):
    # CAP-2 over StorageManager.batched_put (armed puts only): the digest
    # is taken BEFORE the real put
    def wrapped(self, keys, memory_objs, *a, **kw):
        try:
            if os.path.exists(_KV_FLAG):
                lab, tier = _kv_lab_sm(self)
                reg = _KV_PUT.setdefault(id(self), {})
                for k, o in zip(keys, memory_objs):
                    raw, t = _fm_raw(o.tensor), o.tensor
                    dg = hashlib.md5(raw).hexdigest()
                    reg[k.to_string()] = dg
                    with _KV_LOCK:
                        _KV_PUTN[0] += 1
                        pi = _KV_PUTN[0]
                    print(f"[cap2] eng={lab} i={pi} h={k.chunk_hash} dg={dg} "
                          f"bytes={len(raw)} tag={int(_KV_TAG in _kv_ktags(k))} "
                          f"{_kv_c1(tier, t, raw)} arm=1 pid={_KV_PID}",
                          flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[cap2] CAP-FAIL {e!r} pid={_KV_PID}", flush=True)
        return fn(self, keys, memory_objs, *a, **kw)

    wrapped._arc_kv_mark = True
    wrapped.__name__ = "batched_put"
    return wrapped


def _kv_wrap_get(fn):
    # CAP-3 over StorageManager.batched_get (always): the object the
    # backend returned, judged against the key's ARMED put
    def wrapped(self, keys=None, location=None, *a, **kw):
        objs = fn(self, keys, location, *a, **kw)
        try:
            lab, tier = _kv_lab_sm(self)
            reg = _KV_PUT.get(id(self)) or {}
            d3 = _KV_DG3.setdefault(tier, set())
            miss = 0
            for k, o in zip(keys, objs):
                if o is None:
                    miss += 1
                    continue
                raw, t = _fm_raw(o.tensor), o.tensor
                dg = hashlib.md5(raw).hexdigest()
                d3.add(dg)
                pdg = reg.get(k.to_string())
                judged = int(pdg is not None)
                rt = int(dg == pdg) if judged else -1
                with _KV_LOCK:
                    _KV_GETN[0] += 1
                    gi = _KV_GETN[0]
                print(f"[cap3] eng={lab} i={gi} h={k.chunk_hash} dg={dg} "
                      f"bytes={len(raw)} tag={int(_KV_TAG in _kv_ktags(k))} "
                      f"judged={judged} rt={rt} {_kv_c1(tier, t, raw)} "
                      f"pid={_KV_PID}", flush=True)
            if miss:
                print(f"[cap3] eng={lab} miss={miss} pid={_KV_PID}",
                      flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[cap3] CAP-FAIL {e!r} pid={_KV_PID}", flush=True)
        return objs

    wrapped._arc_kv_mark = True
    wrapped.__name__ = "batched_get"
    return wrapped


def _kv_wrap_contains(fn):
    # the lookup authority: the prefix hit depth the scheduler is promised
    def wrapped(self, keys, *a, **kw):
        ret = fn(self, keys, *a, **kw)
        try:
            hit = ret[0] if isinstance(ret, tuple) else -1
            tagged = sum(1 for k in keys if _KV_TAG in _kv_ktags(k))
            lab, tier = _kv_lab_sm(self)
            pin = a[1] if len(a) > 1 else kw.get("pin", False)
            print(f"[kvhit] eng={lab} n={len(keys)} hit={hit} tag={tagged} "
                  f"pin={int(bool(pin))} pid={_KV_PID}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[kvhit] CAP-FAIL {e!r} pid={_KV_PID}", flush=True)
        return ret

    wrapped._arc_kv_mark = True
    wrapped.__name__ = "batched_contains"
    return wrapped


def _kv_wrap_idx(fn, load):
    # CAP-1 (store: the pool blocks re-gathered AFTER the real from_gpu,
    # compared with the object it filled) / CAP-4 (load: the pool blocks
    # read back AFTER the real to_gpu, compared with the object it wrote)
    def wrapped(self, memory_obj, start, end, **kw):
        ret = fn(self, memory_obj, start, end, **kw)
        mark = "cap4" if load else "cap1"
        try:
            armed = int(os.path.exists(_KV_FLAG))
            if load or armed:
                ids = self._block_ids(kw["slot_mapping"], start, end)
                n = len(ids)
                spb, rb, nl = (self.states_per_block, self.row_bytes,
                               self.num_layers)
                obj = memory_obj.tensor.view(torch.uint8).reshape(
                    nl, n, spb, rb)
                eq = 0
                for li, t in enumerate(self.kvcaches):
                    _tt = t[0] if isinstance(t, (list, tuple)) else t
                    got = _tt.index_select(0, ids).view(torch.uint8).reshape(
                        n, spb, rb)
                    eq += int(_fm_raw(got) == _fm_raw(obj[li]))
                print(f"[{mark}] tier=idx start={int(start)} "
                      f"blocks={ids.tolist()} "
                      f"dg={hashlib.md5(_fm_raw(obj)).hexdigest()} "
                      f"eq={eq}/{nl} arm={armed} pid={_KV_PID}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[{mark}] CAP-FAIL tier=idx {e!r} pid={_KV_PID}",
                  flush=True)
        return ret

    wrapped._arc_kv_mark = True
    wrapped.__name__ = "to_gpu" if load else "from_gpu"
    return wrapped


def _kv_wrap_mam_store(fn):
    # CAP-1 over MambaPageConnector.batched_from_gpu: the frozen boundary
    # seed the connector was handed vs the object it filled (the CEIL pad
    # law: the object may carry a zero tail the seed does not)
    def wrapped(self, memory_objs, starts, ends, **kw):
        pre = None
        try:
            seeds = kw.get("lmc_seed_bytes")
            if seeds is not None and os.path.exists(_KV_FLAG):
                pre = [_fm_raw(seeds[i]) for i in range(len(seeds))]
        except Exception:  # noqa: BLE001
            pre = None
        ret = fn(self, memory_objs, starts, ends, **kw)
        try:
            if pre is not None:
                objs, sts = list(memory_objs), list(starts)
                for i, sraw in enumerate(pre):
                    if i >= len(objs) or i >= len(sts):
                        break
                    oraw = _fm_raw(objs[i].tensor)
                    pages = (getattr(self, "_lmc_chunk_pages", None)
                             or {}).get(int(sts[i]))
                    print(f"[cap1] tier=mam i={i} start={int(sts[i])} "
                          f"dg={hashlib.md5(sraw).hexdigest()} "
                          f"odg={hashlib.md5(oraw).hexdigest()} "
                          f"eq={int(oraw[:len(sraw)] == sraw)} "
                          f"pad={len(oraw) - len(sraw)} "
                          f"pages={len(pages) if pages else -1} arm=1 "
                          f"pid={_KV_PID}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[cap1] CAP-FAIL tier=mam {e!r} pid={_KV_PID}",
                  flush=True)
        return ret

    wrapped._arc_kv_mark = True
    wrapped.__name__ = "batched_from_gpu"
    return wrapped


def _kv_wrap_mam_load(fn):
    # CAP-4 over MambaPageConnector.batched_to_gpu: the holder the
    # connector parked vs the deepest loaded object (the seed's origin)
    def wrapped(self, memory_objs, starts=None, ends=None, **kw):
        holder = kw.get("lmc_seed")
        ret = fn(self, memory_objs, starts, ends, **kw)
        try:
            if holder is not None and holder.get("bytes") is not None:
                objs = list(memory_objs)
                hdg = hashlib.md5(_fm_raw(holder["bytes"])).hexdigest()
                odg = (hashlib.md5(_fm_raw(objs[-1].tensor)).hexdigest()
                       if objs else "-")
                with _KV_LOCK:
                    _KV_HDG.add(hdg)
                print(f"[cap4] tier=mam hold tokens={holder.get('tokens')} "
                      f"nobj={len(objs)} dg={hdg} odg={odg} "
                      f"hold={int(hdg == odg)} pid={_KV_PID}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[cap4] CAP-FAIL tier=mam-hold {e!r} pid={_KV_PID}",
                  flush=True)
        return ret

    wrapped._arc_kv_mark = True
    wrapped.__name__ = "batched_to_gpu"
    return wrapped


def _kv_wrap_seedwrite(fn):
    # CAP-4, the mamba TRUE placement: the p41 glue's _lmc_seed_write
    # (the pool pages the resume carries FROM). The readback walks the
    # pages the way the writer does -- only when the writer wrote.
    def wrapped(req_id, seed_tokens, prev_state_idx, block_size, req_state,
                kv_cache_config, mamba_group_ids, forward_context,
                seed_bytes, *a, **kw):
        pre = None
        try:
            pre = _fm_raw(seed_bytes)
        except Exception:  # noqa: BLE001
            pre = None
        ret = fn(req_id, seed_tokens, prev_state_idx, block_size, req_state,
                 kv_cache_config, mamba_group_ids, forward_context,
                 seed_bytes, *a, **kw)
        try:
            dg = hashlib.md5(pre).hexdigest() if pre is not None else "-"
            eq = tot = -1
            off = 0
            if (pre is not None and prev_state_idx is not None
                    and prev_state_idx >= 0
                    and seed_tokens // block_size - 1 == prev_state_idx):
                eq = tot = 0
                for gid in mamba_group_ids:
                    bid = req_state.block_ids[gid][prev_state_idx]
                    for layer_name in kv_cache_config.kv_cache_groups[
                            gid].layer_names:
                        for st in forward_context[layer_name].kv_cache:
                            pg = st[bid].reshape(-1).view(torch.uint8).reshape(
                                -1)
                            eq += int(_fm_raw(pg) == pre[off:off + pg.numel()])
                            off += pg.numel()
                            tot += 1
            print(f"[cap4] tier=mam write req={req_id} B={seed_tokens} "
                  f"idx={prev_state_idx} "
                  f"bytes={len(pre) if pre is not None else -1} dg={dg} "
                  f"eqp={eq}/{tot} eq3={int(dg in (_KV_DG3.get('mam') or set()))} "
                  f"eqh={int(dg in _KV_HDG)} pid={_KV_PID}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[cap4] CAP-FAIL tier=mam-write {e!r} pid={_KV_PID}",
                  flush=True)
        return ret

    wrapped._arc_kv_mark = True
    wrapped.__name__ = "_lmc_seed_write"
    return wrapped


def _kv_install_lmcache():
    """None = not ready (a module absent or mid-import). Installs the key
    seat, the three engine ops and the three storage-manager seats."""
    mods = []
    for name in _KV_LM:
        mod = sys.modules.get(name)
        if mod is None or getattr(
                getattr(mod, "__spec__", None), "_initializing", False):
            return None
        mods.append(mod)
    nk = _kv_install_mk(mods[0].TokenDatabase)
    eng = mods[1].LMCacheEngine
    no = 0
    for op in ("store", "retrieve", "lookup"):
        fn = eng.__dict__.get(op)
        if fn is None:
            continue
        if not getattr(fn, "_arc_kv_mark", False):
            setattr(eng, op, _kv_wrap_op(fn, op))
        no += 1
    sm = mods[2].StorageManager
    ns = 0
    for name, wf in (("batched_put", _kv_wrap_put),
                     ("batched_get", _kv_wrap_get),
                     ("batched_contains", _kv_wrap_contains)):
        fn = sm.__dict__.get(name)
        if fn is None:
            continue
        if not getattr(fn, "_arc_kv_mark", False):
            setattr(sm, name, wf(fn))
        ns += 1
    return nk, no, ns


def _kv_install_conn():
    """None = not ready. The outer wrap lands ONLY on a method that already
    carries the r427 mark (the r427 wrap is installed first, sees every
    transfer first); NEVER over a bare method."""
    mod = sys.modules.get(_MX_ADAPTER)
    if mod is None or getattr(
            getattr(mod, "__spec__", None), "_initializing", False):
        return None
    n = 0
    for cname, name, wf in (
            ("QSAIdxPageConnector", "from_gpu",
             lambda f: _kv_wrap_idx(f, False)),
            ("QSAIdxPageConnector", "to_gpu",
             lambda f: _kv_wrap_idx(f, True)),
            ("MambaPageConnector", "batched_from_gpu", _kv_wrap_mam_store),
            ("MambaPageConnector", "batched_to_gpu", _kv_wrap_mam_load)):
        c = getattr(mod, cname, None)
        fn = c.__dict__.get(name) if c is not None else None
        # the top of the stack must be the r427 wrap (first install) or this
        # block's own (a re-poll / a re-exec) -- never a bare method
        if fn is None or not (getattr(fn, "_arc_mx_mark", False)
                              or getattr(fn, "_arc_kv_mark", False)):
            return None
        if not getattr(fn, "_arc_kv_mark", False):
            setattr(c, name, wf(fn))
        n += 1
    return n, 4


def _kv_seedget(m):
    """Three-arg getattr is NOT exception-safe over a hostile sys.modules:
    a lazy module's __getattr__ may raise anything (AttributeError is only
    the polite case), and torch.ops hands out a PHANTOM _OpNamespace for
    ANY name (never a raise -- the "torch.ops" seat, caught live
    in-image); the phantom raises one level deeper, on its OWN attribute
    probe.  A SEAT IS A REAL FUNCTION (it carries __code__); a candidate
    that is not, or cannot answer its own mark probe, is not a seat.  One
    hostile module costs its OWN seat, never the whole install -- the
    LIVE leg walks the EngineCore's full population."""
    try:
        v = getattr(m, "_lmc_seed_write", None)
        if v is not None:
            if not hasattr(v, "__code__"):
                return None
            getattr(v, "_arc_kv_mark", False)
        return v
    except Exception:  # noqa: BLE001
        return None


def _kv_install_seed():
    """None = not ready. The seed-write seat: the glue module's global and
    every module attribute holding the SAME function object (mamba_utils --
    the arc_p41_patch alias), all swapped to ONE wrapper."""
    gm = sys.modules.get(_KV_SEED_MOD)
    fn0 = _kv_seedget(gm)
    if fn0 is None:
        mu = sys.modules.get(_KV_SEED_MU)
        fn0 = _kv_seedget(mu)
        if fn0 is None:
            for m in list(sys.modules.values()):
                got = _kv_seedget(m)
                if got is not None:
                    fn0 = got
                    break
        if fn0 is None:
            return None
    w = fn0 if getattr(fn0, "_arc_kv_mark", False) else _kv_wrap_seedwrite(fn0)
    seats = []
    seen = set()
    for m in list(sys.modules.values()):
        cur = _kv_seedget(m)
        if cur is None or id(m) in seen:
            continue
        seen.add(id(m))
        try:
            nm = getattr(m, "__name__", "?")
        except Exception:  # noqa: BLE001
            nm = "?"
        if not getattr(cur, "_arc_kv_mark", False):
            try:
                m._lmc_seed_write = w
            except Exception:  # noqa: BLE001
                continue
        seats.append(nm)
    return len(seats), ",".join(sorted(seats))


def _kv_poll_a():
    deadline = time.monotonic() + 420.0
    a = b = None
    while time.monotonic() < deadline:
        try:
            if a is None:
                a = _kv_install_lmcache()
            b = _kv_install_conn()
        except Exception as e:  # noqa: BLE001
            _mx_bootline(f"[kvwrap] PROBE-FAIL {e!r} pid={_KV_PID}")
            return
        if a is not None and b is not None:
            _mx_bootline(f"[kvwrap] installed keys={a[0]} ops={a[1]} "
                         f"sm={a[2]} conn={b[0]}/{b[1]} deferred=1 "
                         f"pid={_KV_PID}")
            return
        time.sleep(0.05)
    lm = "ready" if a is not None else "absent"
    _mx_bootline(f"[kvwrap] NOT-INSTALLED timeout lmcache={lm} "
                 f"conn={0 if b is None else b[0]}/4 pid={_KV_PID}")


def _kv_poll_seed():
    deadline = time.monotonic() + 600.0
    while time.monotonic() < deadline:
        try:
            s = _kv_install_seed()
        except Exception as e:  # noqa: BLE001
            _mx_bootline(f"[kvseedwrap] PROBE-FAIL {e!r} pid={_KV_PID}")
            return
        if s is not None:
            _mx_bootline(f"[kvseedwrap] installed seats={s[0]} at={s[1]} "
                         f"deferred=1 pid={_KV_PID}")
            return
        time.sleep(0.2)
    _mx_bootline(f"[kvseedwrap] NOT-INSTALLED timeout seed-absent "
                 f"pid={_KV_PID}")


def _kv_boot():
    # NEVER imports anything: the detector wheel hook fires inside
    # lmcache's own import chain. Install at once only when every seat is
    # already complete; otherwise defer to the daemon polls. Unarmed: the
    # block is INERT (the arm law -- the pinned preflight proofs).
    if not _KV_ARM:
        return
    try:
        a = _kv_install_lmcache()
        b = _kv_install_conn()
        if a is not None and b is not None:
            _mx_bootline(f"[kvwrap] installed keys={a[0]} ops={a[1]} "
                         f"sm={a[2]} conn={b[0]}/{b[1]} deferred=0 "
                         f"pid={_KV_PID}")
        else:
            lm = "ready" if a is not None else "absent"
            _mx_bootline(f"[kvwrap] deferred lmcache={lm} "
                         f"conn={0 if b is None else b[0]}/4 pid={_KV_PID}")
            threading.Thread(target=_kv_poll_a, name="r429kv",
                             daemon=True).start()
    except Exception as e:  # noqa: BLE001
        _mx_bootline(f"[kvwrap] PROBE-FAIL {e!r} pid={_KV_PID}")
    try:
        s = _kv_install_seed()
        if s is not None:
            _mx_bootline(f"[kvseedwrap] installed seats={s[0]} at={s[1]} "
                         f"deferred=0 pid={_KV_PID}")
        else:
            _mx_bootline(f"[kvseedwrap] deferred seed-absent pid={_KV_PID}")
            # the seed seats are worker-side by construction (the p41 glue
            # + mamba_utils import in the TP workers' init only); the
            # EngineCore never imports them, so a 600-s waiter there is
            # structurally doomed and its NOT-INSTALLED timeout reads as a
            # seed_fail the census cannot tell from a real one (the live
            # leg's single RED). The EngineCore is identified at boot by
            # its own running module -- vllm.v1.engine.core is in
            # sys.modules there before lmcache's chain fires, and the
            # worker graph never imports it (probed on the image's own
            # bytes: gpu_worker's graph + after-mamba both False); the
            # deferred line above is the EngineCore's healthy TERMINAL
            # form. Arm the waiter only where the seed can still appear;
            # a genuinely broken worker still times out LOUD (seed_fail).
            if "vllm.v1.engine.core" not in sys.modules:
                threading.Thread(target=_kv_poll_seed, name="r429kvs",
                                 daemon=True).start()
    except Exception as e:  # noqa: BLE001
        _mx_bootline(f"[kvseedwrap] PROBE-FAIL {e!r} pid={_KV_PID}")


_kv_boot()

# ============ arc r431 (2026-12-16): THE GEMMA SIX-GROUP EXTENSION ============
# Appended per the P0c law (base bytes + ONE blank line + this block).
# THE ARM LAW (the r429 block's own, verbatim): INERT -- no rebinds, no
# boot lines -- unless the env names it, so the pinned preflight proofs
# (r420 / r424 / r428, exact-slice assertions authored against the
# r427/r429 vehicle) stay green over the extended overlay byte-unchanged.
# The live leg sets the env in the serve launch env.
_R431_ARM = os.environ.get("VLLM_ARC_R431_GEMMA") == "1"
if _R431_ARM:
    import numpy as np  # noqa: E402  (the base overlay never imports it;
    # .numpy() is a tensor method there -- the arm-gated import keeps the
    # unarmed exec byte-identical, the P0c inert law)
    _R431_FREEZE_UNDER = _fm_freeze
    _R431_WRAP_UNDER = _fm_wrap
    _R431_PUBLISH_UNDER = _arc_publish_pool_views
    _R431_LASTN = -1
    _R431_TFP_SAID = False
    _R431_SIDE = {}
    _R431_SIDE_SAID = {}

    def _r431_fm_reg_announce(layer_shape, dtype, device):
        """Per-POOL, GROWTH-GUARDED (the launch-3 conviction, re-told
        at the launch-4 publish-seat root-cause): the registry
        publishes ONCE PER RANK, at the connector's own
        VLLM_Detector.discover seat (the r429 vehicle's publish rides
        discover), and the r396 assembly builds the five extra engines
        with EXPLICIT layouts -- their init never re-enters discover,
        so their pools never publish (the launch-4 live proof: the
        registry held the primary group's 10 pages for the WHOLE
        launch-3 leg while all six pools flowed 8224 rw=4224 + 16
        rw=2112 good freezes). The registry is a PRIMARY-VIEW
        instrument: reg_n is the primary group's OWN layer count,
        never the layer sum. The guard stays GROWTH -- announce only
        when the registry grew since the last announce -- the correct
        form IF the registry ever grows (one burst per registration,
        the last burst carrying the full registry); on this face it
        fires exactly once per rank, and the census's primary-view
        law reads exactly that one burst. Every line keeps the
        original [fmreg] terms (shape= strides= pitch0_ratio=) so
        every form-tolerant reader of the old form passes; the g=i/n
        term rides ahead. The from-ptr probe rides the FIRST burst's
        g=1 line (the original first-pool law, its own once-guard)."""
        global _R431_LASTN, _R431_TFP_SAID
        try:
            reg = getattr(lmcache_native, _FM_REG_ATTR, None) or {}
            total = len(reg)
            if total == _R431_LASTN:
                return
            _R431_LASTN = total
            pools = [(int(k), v) for k, v in reg.items()]
            for gi, (ptr, page) in enumerate(pools):
                shp = tuple(page.shape)
                pitch = shp[1] * 2 * shp[3]
                extra = ""
                if gi == 0 and not _R431_TFP_SAID:
                    _R431_TFP_SAID = True
                    tfp = None
                    if _FM_TFP is not None:
                        try:
                            tfp = _FM_TFP(int(page.data_ptr()),
                                          tuple(layer_shape), dtype,
                                          device)
                        except Exception as e:  # noqa: BLE001
                            print(f"[fmreg] FROMPTR-FAIL {e!r}",
                                  flush=True)
                    extra = ("" if tfp is None else
                             f" fromptr_strides={tuple(tfp.stride())}")
                print(f"[fmreg] g={gi + 1}/{total} reg_n={total} "
                      f"ptr={ptr} shape={shp} "
                      f"strides={tuple(page.stride())}{extra} "
                      f"pitch0_ratio={page.stride(0) / pitch:.4f}",
                      flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[fmreg] R431-ANNOUNCE-FAIL {e!r}", flush=True)

    def _r431_fm_freeze(key_value, key_value_ptrs, slot_mapping,
                        paged_memory_device, page_buffer_size,
                        block_size, skip_prefix_n_tokens):
        """CAP-1: the per-store-event POOL-VIEW record (the plan's
        localization design for the gemma fold). The heterogeneous-
        align pads per-group block sizes until page bytes equalize; a
        pad-row leak into a store passes every equality gate (both
        sides carry the same pad rows) -- the ZERO-ROW CENSUS is the
        discriminator (pad rows are zero-filled). One [fmcap1] line
        per store event (the r429 block owns the [cap1] tag: the
        idx/mamba tiers -- this attention-side record is a DISTINCT
        tag), read AFTER the original freeze returns over its own
        CPU-side bytes -- capture only, never a raised engine."""
        frozen = _R431_FREEZE_UNDER(key_value, key_value_ptrs,
                                    slot_mapping, paged_memory_device,
                                    page_buffer_size, block_size,
                                    skip_prefix_n_tokens)
        try:
            if frozen:
                rw = 2 * int(key_value.size(3))
                good = [b for b in frozen if b]
                if good and rw > 0 and len(good[0]) % rw == 0:
                    n = len(good[0]) // rw
                    zr = 0
                    for b in good:
                        arr = np.frombuffer(b, dtype=np.uint8)
                        arr = arr[: (arr.shape[0] // rw) * rw]
                        zr += int((arr.reshape(-1, rw) == 0)
                                  .all(axis=1).sum())
                    h = hashlib.sha256(b"".join(good)).hexdigest()[:12]
                    print(f"[fmcap1] nl={len(frozen)} rw={rw} n={n} "
                          f"sha={h} zero_rows={zr}", flush=True)
                else:
                    # THE CLASS-NAMING RECORD (the launch-3 conviction:
                    # the bare odd_rows label could not name WHICH
                    # defect class a skip was -- the instrument defect
                    # fixed here). Three classes, each its own form:
                    # empty=1 (the freeze returned no non-empty block --
                    # a no-op store event for this pool, no rows, no
                    # pad risk); bytes=+mod= (a TRUE odd-rows gather --
                    # non-tiling bytes at the pool's own row width, the
                    # defect candidate to read); rw_nonpos (a degenerate
                    # width, never expected)
                    if not good:
                        print(f"[fmcap1] SKIP nl={len(frozen)} "
                              f"rw={rw} empty=1", flush=True)
                    elif rw <= 0:
                        print(f"[fmcap1] SKIP nl={len(frozen)} "
                              f"rw={rw} rw_nonpos", flush=True)
                    else:
                        print(f"[fmcap1] SKIP nl={len(frozen)} "
                              f"rw={rw} bytes={len(good[0])} "
                              f"mod={len(good[0]) % rw} odd_rows",
                              flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[fmcap1] CAP-FAIL {e!r}", flush=True)
        return frozen

    def _r431_publish_views(kv_caches, bs):
        """THE SIDE TABLE (the launch-4 load-path root cause: THE
        SHARED-POOL REGISTRY COLLISION). The gemma face's pool arena
        is TEN buffers SHARED by all six attention groups (60 layers
        over 10 buffers -- the budget is exact: 5.64 GiB == 10 x
        605,282,304 B) and the page equality is IDENTITY, never
        padding: both geometries view the SAME physical pages
        (64x8x528 == 128x2x1056 == 270,336 B/page, NB=2239 both).
        The r418 registry keys a page by data_ptr ALONE --
        last-writer-wins over ten shared keys with TWO competing
        geometries: g5's first-store publish won its own 16 rw=2112
        stores, then g4's discover overwrote all ten keys back to
        the primary shape, and every later g5 transfer found a
        foreign-shaped page at its own ptr and REFUSED -- the 124
        refusals, the consistency-law drops, ZERO complete KV, and
        the whole zero-load family downstream (CHURNLOAD / CHUNKLOAD
        / EXTHR / TAG_OPS / TAG_CAPS / RTMISS / FM3 all red on ONE
        defect). This wrapper saves EVERY connector's published
        pages keyed by the connector's OWN (block_size, hidden_size)
        -- both geometries coexist -- reading back the very pages
        the base publish JUST validated into the registry (never a
        retype of the reshape: the registry is the byte source, the
        side table holds the same objects)."""
        _R431_PUBLISH_UNDER(kv_caches, bs)
        reg = _arc_pool_registry()
        pages = [reg[int(x.data_ptr())] for x in kv_caches]
        _R431_SIDE[(int(bs), int(pages[0].shape[3]))] = pages

    def _r431_coerce(key_value, block_size):
        """THE CALLER-COHERENT RE-PUBLISH, at the transfer wrap seat.
        The side key mirrors the shadow transfer's own derivation
        (lmc_twohs_transfer.py: hidden_size = key_value.size(3), the
        COMMON path -- both directions), so the registry lookup that
        follows in the same call finds the CALLING engine's own view
        at its own ptr regardless of publish order. The side MISS
        stays SILENT -- the baked fail-loud shape refusal remains
        the fallback for a geometry that never published (an
        unknown caller still refuses loudly, never a silent wrong
        transfer). Writes only on true mismatch (the single-geometry
        lanes never churn); the overwrite never GROWS the registry,
        so the growth-guarded [fmreg] announce and the primary-view
        census laws hold byte-exact. One [r431side] line per
        geometry: the fix's own live proof, the coercion that
        actually fired."""
        key = (int(block_size), int(key_value.size(3)))
        pages = _R431_SIDE.get(key)
        if pages is None:
            return
        reg = _arc_pool_registry()
        want = tuple(pages[0].shape)
        n = 0
        for p in pages:
            k = int(p.data_ptr())
            cur = reg.get(k)
            if cur is None or tuple(cur.shape) != want:
                reg[k] = p
                n += 1
        if n and key not in _R431_SIDE_SAID:
            _R431_SIDE_SAID[key] = True
            print(f"[r431side] coerced bs={key[0]} hs={key[1]} n={n}",
                  flush=True)

    def _r431_fm_wrap(key_value, key_value_ptrs, slot_mapping,
                      paged_memory_device, page_buffer_size, direction,
                      engine_kv_format, block_size=0, head_size=0,
                      skip_prefix_n_tokens=0, block_stride_elems=0):
        """THE WRAP-SCOPE COHERENCE SEAT (the launch-4 fix's vehicle):
        the re-publish fires INSIDE the wrapped call, before the D2H
        freeze and before the shadow's own registry lookup --
        overwrite and lookup share one call stack with no yield
        point between them, so the registry is caller-coherent for
        the whole call by construction (the freeze reads the
        caller's views, the lookup returns the caller's page, the
        verify re-reads the caller's bytes, and the load path --
        the seat that never fired at launch 4 -- is covered by the
        same wrap on H2D). The armed check mirrors the base wrap's
        own. Passes EVERY argument through untouched beyond the
        coherence itself."""
        try:
            fmt = int(engine_kv_format)
        except Exception:  # noqa: BLE001
            fmt = -1
        if fmt == _FM_TWO_HS and int(block_size) > 0:
            _r431_coerce(key_value, int(block_size))
        return _R431_WRAP_UNDER(key_value, key_value_ptrs, slot_mapping,
                                paged_memory_device, page_buffer_size,
                                direction, engine_kv_format, block_size,
                                head_size, skip_prefix_n_tokens,
                                block_stride_elems)

    def _r431_reseat():
        """THE WRAP-SEAT RE-BIND (the launch-5 conviction). The base
        overlay's own probe install is an EXEC-TIME seat: its
        _fm_install_probe (mid-file, BEFORE this tail block execs)
        binds the BASE _fm_wrap OBJECT onto the DeviceOps INSTANCE
        dict -- the live call seat, the [fmwrap] installed
        seat=instance line's own binding -- so the module-global
        rebind above never reaches the connector's call. The launch-5
        live proof: the publish + freeze + announce rebinds all
        worked (each rides a call-time global read inside a base
        function -- the [fmreg] growth guard, the [fmcap1] class
        naming), the side table populated at discover, yet [r431side]
        never fired and the refusals continued -- the seat still held
        the base wrap. Re-bind every live seat to THIS wrap BY
        IDENTITY (never the _arc_fm_wrap_mark: the base wrap carries
        it too, and the base's own mark-checked 'already' return is
        exactly the trap); never touch _FM_UNDER (the base wrap's
        captured underlying IS the shadow -- the chain composes:
        connector -> _r431_fm_wrap [coerce] -> base _fm_wrap -> the
        shadow). The deferred seats self-heal without this pass: the
        pending _install hook and a late ensure_native both read the
        torch_ops attr / the module global AT THEIR OWN FIRE TIME,
        after this tail exec'd. One [r431seat] line per process per
        re-bound seat; a silent zero is the healthy deferred/delegate
        form; a RESEAT-FAIL line is an unclassed [r431side] form the
        census gate reds on."""
        n = 0
        try:
            import lmcache  # noqa: E402  (the base file imports it
            # only inside functions; the arm-gated call keeps the
            # unarmed exec byte-identical, the P0c inert law)
            inst = getattr(lmcache, "device_ops", None)
            if inst is not None:
                fn = inst.__dict__.get("multi_layer_kv_transfer")
                if (fn is not None and fn is not _fm_wrap
                        and getattr(fn, "_arc_fm_wrap_mark", False)):
                    inst.multi_layer_kv_transfer = _fm_wrap
                    n += 1
        except Exception as e:  # noqa: BLE001
            print(f"[r431side] RESEAT-FAIL inst {e!r}", flush=True)
        try:
            to = sys.modules.get("lmcache.v1.platform.torch_ops")
            if to is not None:
                fn = getattr(to, "multi_layer_kv_transfer", None)
                if (fn is not None and fn is not _fm_wrap
                        and getattr(fn, "_arc_fm_wrap_mark", False)):
                    to.multi_layer_kv_transfer = _fm_wrap
                    n += 1
        except Exception as e:  # noqa: BLE001
            print(f"[r431side] RESEAT-FAIL mod {e!r}", flush=True)
        if n:
            print(f"[r431seat] reseat n={n} pid={_KV_PID}", flush=True)

    _fm_freeze = _r431_fm_freeze
    _fm_reg_announce = _r431_fm_reg_announce
    _arc_publish_pool_views = _r431_publish_views
    _fm_wrap = _r431_fm_wrap
    _r431_fm_wrap._arc_fm_wrap_mark = True
    _r431_reseat()
    _mx_bootline(f"[r431g] six-group extension armed pid={_KV_PID}")

# ============ arc r435 (2026-12-18): THE CPU-LRU EVICTION + LOOKUP DECISION =
# Appended per the P0c law (base bytes + ONE blank line + this block).
# THE ARM LAW (the r429/r431 blocks' own, verbatim): INERT -- no rebinds,
# no boot lines, no threads -- unless VLLM_ARC_R435_EVICT=1 names it, so
# the pinned preflight proofs (r420 / r424 / r428) stay green over the
# extended overlay byte-unchanged. The seats are read from the leg
# image's own bytes (lmcache 0.5.6-NA): see tools/ar/r435_overlay_block.py.
_R435_ARM = os.environ.get("VLLM_ARC_R435_EVICT") == "1"
if _R435_ARM:
    import contextlib  # noqa: E402

    _R435_LOCK = threading.Lock()
    _R435_N = [0, 0, 0, 0]  # cand / store-path bundles / load-path keys / forced
    _R435_CAP = 60000  # the per-process [r435evict] line cap (the CAP form)
    _R435_LAB = {}  # id(cache_policy) -> eng/tier/backend (the census fills it)
    _R435_BE = {}  # id(cache_policy) -> (tag, backend) (the sampler reads it)
    _R435_X = threading.local()  # the per-thread key collector
    _R435_MISS = object()
    _R435_FRONT = 3
    _R435_HSMAX = 16
    _R435_STABLE = 50  # poll ticks (100 ms) with an unchanged census = terminal
    _R435_ADAPTER_GRACE = 120.0  # s: a NON-EMPTY census without the adapter
    # group waits this long for the connector module before it is read as
    # absent in THIS process (a role process imports the connector module
    # BEFORE it builds its engines, so the grace is defensive: it turns a
    # would-be silent adapter=0 in a role process -- the match/alloc seats
    # never landing -- into a line the runner's census names)

    def _r435_t():
        return int(time.time() * 1000)

    def _r435_lab(pol):
        return _R435_LAB.get(id(pol), "?")

    def _r435_h(key):
        # the r429 [kvkey] line's own raw form (h=<chunk_hash>): decimal
        # for the int hashes the token database makes -- byte-consistent
        # with the key lines the analysis matches against
        return str(getattr(key, "chunk_hash", "-"))

    def _r435_note_key(key, cfg):
        # the r429 key seat's module-global name, rebound under the arm:
        # every key the walks make lands in the thread's collector when
        # one is open (before the key line's cap, so the collection never
        # stops); the r429 record is delegated UNCHANGED
        c = getattr(_R435_X, "keys", None)
        if c is not None:
            with contextlib.suppress(Exception):
                c.append(_r435_h(key))
        return _R435_BASE_NOTE(key, cfg)

    _R435_BASE_NOTE = _kv_note_key
    _kv_note_key = _r435_note_key

    def _r435_wrap_cand(fn):
        # the eviction funnel of BOTH allocation paths (allocate: want=1;
        # batched_allocate: want=min(64, len(hot_cache))): the LRU front
        # (the next victims) + the returned candidates. The caller holds
        # the backend's cpu_lock on this thread -- the reads are safe.
        def wrapped(self, cache_dict, num_candidates=1, *a, **kw):
            ret = fn(self, cache_dict, num_candidates=num_candidates)
            try:
                with _R435_LOCK:
                    i = _R435_N[0]
                    _R435_N[0] += 1
                if i < _R435_CAP:
                    front = []
                    for k in cache_dict:
                        front.append(_r435_h(k))
                        if len(front) >= _R435_FRONT:
                            break
                    ev = [_r435_h(k) for k in (ret or ())]
                    print(f"[r435evict] cand i={i} eng={_r435_lab(self)} "
                          f"n_cache={len(cache_dict)} want={num_candidates} "
                          f"got={len(ev)} front={','.join(front)} "
                          f"ev={','.join(ev)} t={_r435_t()} pid={_KV_PID}",
                          flush=True)
                elif i == _R435_CAP:
                    print(f"[r435evict] CAP n={i} pid={_KV_PID}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[r435evict] NOTE-FAIL cand {e!r} pid={_KV_PID}",
                      flush=True)
            return ret

        wrapped._arc_r435_mark = True
        wrapped.__name__ = "get_evict_candidates"
        return wrapped

    def _r435_wrap_fevict(fn):
        # the STORE path's eviction (batched_allocate: update_on_force_evict
        # per layer key + hot_cache.pop + batched_free -- no kv-op, a
        # logger.debug line only): one line per evicted bundle
        def wrapped(self, key, *a, **kw):
            ret = fn(self, key, *a, **kw)
            try:
                with _R435_LOCK:
                    i = _R435_N[1]
                    _R435_N[1] += 1
                lid = getattr(key, "layer_id", "-")
                if i < _R435_CAP and (lid == 0 or lid == "-"):
                    print(f"[r435evict] store i={i} eng={_r435_lab(self)} "
                          f"h={_r435_h(key)} lid={lid} t={_r435_t()} "
                          f"pid={_KV_PID}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[r435evict] NOTE-FAIL store {e!r} pid={_KV_PID}",
                      flush=True)
            return ret

        wrapped._arc_r435_mark = True
        wrapped.__name__ = "update_on_force_evict"
        return wrapped

    def _r435_wrap_remove(fn):
        # LocalCPUBackend.remove: force=False is the LOAD path's internal
        # eviction (allocate() -> batched_remove(force=False)); force=True
        # is an external removal (clear / admin). Both recorded.
        def wrapped(self, key, force=True, *a, **kw):
            ret = fn(self, key, force, *a, **kw)
            try:
                with _R435_LOCK:
                    if force:
                        i = _R435_N[3]
                        _R435_N[3] += 1
                        kind = "force"
                    else:
                        i = _R435_N[2]
                        _R435_N[2] += 1
                        kind = "load"
                if i < _R435_CAP:
                    pol = getattr(self, "cache_policy", None)
                    print(f"[r435evict] {kind} i={i} eng={_r435_lab(pol)} "
                          f"h={_r435_h(key)} "
                          f"lid={getattr(key, 'layer_id', '-')} ret={ret} "
                          f"t={_r435_t()} pid={_KV_PID}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[r435evict] NOTE-FAIL remove {e!r} pid={_KV_PID}",
                      flush=True)
            return ret

        wrapped._arc_r435_mark = True
        wrapped.__name__ = "remove"
        return wrapped

    def _r435_wrap_contains(fn):
        # StorageManager.contains: the mamba boundary walk's per-boundary
        # probe (cache_engine.lookup's "m-*" arm calls it directly -- never
        # batched_contains, so the r429 [kvhit] seat never sees the walk)
        def wrapped(self, key, *a, **kw):
            ret = fn(self, key, *a, **kw)
            try:
                lab, tier = _kv_lab_sm(self)
                pin = a[1] if len(a) > 1 else kw.get("pin", False)
                print(f"[r435mwalk] eng={lab} tier={tier} "
                      f"h={_r435_h(key)} pin={int(bool(pin))} loc={ret} "
                      f"t={_r435_t()} pid={_KV_PID}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[r435mwalk] NOTE-FAIL {e!r} pid={_KV_PID}", flush=True)
            return ret

        wrapped._arc_r435_mark = True
        wrapped.__name__ = "contains"
        return wrapped

    def _r435_wrap_engop(fn, op):
        # LMCacheEngine.lookup / store, the SECOND layer over the r429 wrap
        # (the r429 [kvop] line prints first, this one after): the keys the
        # op made, collected through the r429 key seat on this thread
        def wrapped(self, *a, **kw):
            keys = []
            _R435_X.keys = keys
            try:
                ret = fn(self, *a, **kw)
            finally:
                _R435_X.keys = None
            try:
                lab, tier = _kv_lab_eng(self)
                hs = ",".join(keys[:_R435_HSMAX])
                if op == "lookup":
                    lid = a[4] if len(a) > 4 else kw.get("lookup_id")
                    pin = a[5] if len(a) > 5 else kw.get("pin", False)
                    print(f"[r435look] eng={lab} tier={tier} lid={lid} "
                          f"pin={int(bool(pin))} nkeys={len(keys)} ret={ret} "
                          f"hs={hs} t={_r435_t()} pid={_KV_PID}", flush=True)
                else:
                    print(f"[r435store] eng={lab} tier={tier} "
                          f"nkeys={len(keys)} hs={hs} t={_r435_t()} "
                          f"pid={_KV_PID}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[r435{op}] NOTE-FAIL {e!r} pid={_KV_PID}", flush=True)
            return ret

        wrapped._arc_r435_mark = True
        wrapped.__name__ = op
        return wrapped

    def _r435_wrap_match(fn):
        # the committed adapter's get_num_new_matched_tokens(request,
        # num_computed_tokens): the two client answers recorded in-flight
        # (instance-attribute wraps, restored in the finally), the
        # scheduler's local prefix hit, and the return (the tokens to load)
        def wrapped(self, request, num_computed_tokens, *a, **kw):
            rec = {}
            saved = []
            try:
                for attr, name in (("lookup_client", "attn"),
                                   ("_mamba_lookup_client", "mam")):
                    obj = getattr(self, attr, None)
                    f0 = None if obj is None else getattr(obj, "lookup", None)
                    if f0 is None:
                        continue
                    own = (obj.__dict__.get("lookup", _R435_MISS)
                           if hasattr(obj, "__dict__") else _R435_MISS)
                    saved.append((obj, own))

                    def rec_wrap(f0=f0, name=name):
                        def w(*aa, **kk):
                            r = f0(*aa, **kk)
                            rec[name] = r
                            return r
                        return w
                    obj.lookup = rec_wrap()
            except Exception as e:  # noqa: BLE001
                rec["setup_fail"] = repr(e)  # printed on the line, never lost
            try:
                ret = fn(self, request, num_computed_tokens, *a, **kw)
            finally:
                for obj, own in saved:
                    try:
                        if own is _R435_MISS:
                            del obj.__dict__["lookup"]
                        else:
                            obj.lookup = own
                    except Exception:  # noqa: BLE001
                        pass
            try:
                print(f"[r435match] req={getattr(request, 'request_id', '?')} "
                      f"ntok={getattr(request, 'num_tokens', '?')} "
                      f"local={num_computed_tokens} "
                      f"attn={rec.get('attn', '-')} "
                      f"mam={rec.get('mam', '-')} ret={ret}"
                      f"{' setup_fail=' + rec['setup_fail'] if 'setup_fail' in rec else ''} "
                      f"t={_r435_t()} pid={_KV_PID}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[r435match] NOTE-FAIL {e!r} pid={_KV_PID}", flush=True)
            return ret

        wrapped._arc_r435_mark = True
        wrapped.__name__ = "get_num_new_matched_tokens"
        return wrapped

    def _r435_wrap_alloc(fn):
        # update_state_after_alloc(request, num_external_tokens): what the
        # scheduler allocated for the request -- the EXTHR hit record
        def wrapped(self, request, num_external_tokens, *a, **kw):
            ret = fn(self, request, num_external_tokens, *a, **kw)
            try:
                print(f"[r435alloc] req={getattr(request, 'request_id', '?')} "
                      f"ext={num_external_tokens} t={_r435_t()} "
                      f"pid={_KV_PID}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[r435alloc] NOTE-FAIL {e!r} pid={_KV_PID}", flush=True)
            return ret

        wrapped._arc_r435_mark = True
        wrapped.__name__ = "update_state_after_alloc"
        return wrapped

    def _r435_field(ns, expr):
        # one census cell: a fixed literal expression over the namespace
        # (never input); a failed read prints its own class, never "-"
        try:
            return str(eval(expr, ns))  # noqa: S307
        except Exception as e:  # noqa: BLE001
            return f"-({type(e).__name__})"

    def _r435_rows():
        rows = []
        for name, inst in _kv_instances():
            sm = getattr(inst, "storage_manager", None)
            backs = getattr(sm, "storage_backends", None) or {}
            for bname, be in backs.items():
                pol = getattr(be, "cache_policy", None)
                if pol is None:
                    continue
                lab = _kv_short(name)
                tier = _kv_tier(getattr(inst, "gpu_connector", None))
                _R435_LAB[id(pol)] = f"{lab}/{tier}/{bname}"
                _R435_BE[id(pol)] = (f"{tier}/{bname}", be)
                rows.append((lab, tier, bname, pol, be, inst))
        return rows

    def _r435_census():
        # the pool census: waits for a policy-bearing backend in THIS
        # process (any process may hold an engine -- never a role guess)
        deadline = time.monotonic() + 600.0
        while time.monotonic() < deadline:
            try:
                rows = _r435_rows()
            except Exception as e:  # noqa: BLE001
                _mx_bootline(f"[r435pool] PROBE-FAIL {e!r} pid={_KV_PID}")
                return
            if rows:
                for lab, tier, bname, pol, be, inst in rows:
                    ns = {"be": be, "inst": inst, "pol": pol}
                    print(f"[r435pool] eng={lab} tier={tier} be={bname} "
                          f"policy={_r435_field(ns, 'type(pol).__name__')} "
                          f"use_hot={_r435_field(ns, 'int(be.use_hot)')} "
                          f"cpu_gb={_r435_field(ns, 'be.config.max_local_cpu_size')} "
                          f"chunk_tok={_r435_field(ns, 'be.config.chunk_size')} "
                          f"layerwise={_r435_field(ns, 'int(be.layerwise)')} "
                          f"chunk_bytes={_r435_field(ns, 'be.get_full_chunk_size_bytes()')} "
                          f"budget={_r435_field(ns, 'be.calculate_chunk_budget()')} "
                          f"alloc={_r435_field(ns, 'type(be.memory_allocator).__name__')} "
                          f"size={_r435_field(ns, 'be.memory_allocator.size')} "
                          f"hot={_r435_field(ns, 'len(be.hot_cache)')} "
                          f"pid={_KV_PID}", flush=True)
                break
            time.sleep(0.5)
        else:
            _mx_bootline(f"[r435pool] NOT-CENSUSED timeout pid={_KV_PID}")
            return
        # the sampler: the fill curve, one line per process per tick
        end = time.monotonic() + 3600.0
        while time.monotonic() < end:
            time.sleep(3.0)
            try:
                cells = []
                for _pol_id, (tag, be) in sorted(_R435_BE.items()):
                    try:
                        cells.append(f"{tag}={len(be.hot_cache)}")
                    except Exception:  # noqa: BLE001
                        cells.append(f"{tag}=-")
                print(f"[r435occ] t={_r435_t()} {' '.join(cells)} "
                      f"pid={_KV_PID}", flush=True)
            except Exception as e:  # noqa: BLE001
                _mx_bootline(f"[r435occ] NOTE-FAIL {e!r} pid={_KV_PID}")

    _R435_SEATS = (
        # (group, module, class, attribute, wrapper factory)
        ("policy", "lmcache.v1.storage_backend.cache_policy.lru",
         "LRUCachePolicy", "get_evict_candidates", _r435_wrap_cand),
        ("policy", "lmcache.v1.storage_backend.cache_policy.lru",
         "LRUCachePolicy", "update_on_force_evict", _r435_wrap_fevict),
        ("backend", "lmcache.v1.storage_backend.local_cpu_backend",
         "LocalCPUBackend", "remove", _r435_wrap_remove),
        ("sm", "lmcache.v1.storage_backend.storage_manager",
         "StorageManager", "contains", _r435_wrap_contains),
        ("eng", "lmcache.v1.cache_engine", "LMCacheEngine", "lookup",
         _r435_wrap_engop),
        ("eng", "lmcache.v1.cache_engine", "LMCacheEngine", "store",
         _r435_wrap_engop),
    )

    def _r435_install():
        """(census, waiting): the per-group count of the seats installed in
        THIS process (a module absent here is skipped -- never a refusal);
        waiting = an engine seat is held for the r429 wrap (the layer
        below), which has not landed yet."""
        n = {}
        waiting = False
        for grp, mname, cname, attr, wf in _R435_SEATS:
            mod = sys.modules.get(mname)
            if mod is None or getattr(
                    getattr(mod, "__spec__", None), "_initializing", False):
                continue
            cls = getattr(mod, cname, None)
            if cls is None:
                continue
            f = cls.__dict__.get(attr)
            if f is None:
                continue
            if not getattr(f, "_arc_r435_mark", False):
                if grp == "eng" and not getattr(f, "_arc_kv_mark", False):
                    waiting = True
                    continue
                setattr(cls, attr, wf(f, attr) if grp == "eng" else wf(f))
            n[grp] = n.get(grp, 0) + 1
        amod = sys.modules.get(_MX_ADAPTER)
        if amod is not None and not getattr(
                getattr(amod, "__spec__", None), "_initializing", False):
            seen = set()
            for cname in ("LMCacheConnectorV1Impl", "LMCacheConnectorV1"):
                cls = getattr(amod, cname, None)
                if cls is None or id(cls) in seen:
                    continue
                seen.add(id(cls))
                for attr, wf in (
                        ("get_num_new_matched_tokens", _r435_wrap_match),
                        ("update_state_after_alloc", _r435_wrap_alloc)):
                    f = cls.__dict__.get(attr)
                    if f is None:
                        continue
                    if not getattr(f, "_arc_r435_mark", False):
                        setattr(cls, attr, wf(f))
                    n["adapter"] = n.get("adapter", 0) + 1
        return n, waiting

    def _r435_seats(n):
        return (f"seats={sum(v for k, v in n.items() if k != 'adapter')} "
                f"adapter={n.get('adapter', 0)}")

    def _r435_poll():
        # the deferred install (the normal path -- the r429 bank shows every
        # role installing deferred): waits for the late imports and for the
        # r429 wrap; terminal when the census is non-empty and UNCHANGED
        # for 5 s with nothing waiting
        deadline = time.monotonic() + 1800.0
        last = None
        stable = 0
        adapter_wait_from = None
        while time.monotonic() < deadline:
            try:
                n, waiting = _r435_install()
            except Exception as e:  # noqa: BLE001
                _mx_bootline(f"[r435wrap] PROBE-FAIL {e!r} pid={_KV_PID}")
                return
            # the adapter grace: a census that holds storage seats but not
            # the adapter group keeps the poll open for the grace period
            # (the terminal below needs the adapter present OR the grace
            # spent) -- an EMPTY census never terminates here
            if n and "adapter" not in n:
                if adapter_wait_from is None:
                    adapter_wait_from = time.monotonic()
            else:
                adapter_wait_from = None
            adapter_late = (
                adapter_wait_from is not None
                and time.monotonic() - adapter_wait_from >= _R435_ADAPTER_GRACE)
            if n == last and not waiting:
                stable += 1
            else:
                stable = 0
                last = n
            if stable >= _R435_STABLE and n and ("adapter" in n or adapter_late):
                _mx_bootline(f"[r435wrap] installed {_r435_seats(n)} "
                             f"deferred=1 pid={_KV_PID}")
                return
            time.sleep(0.1)
        _mx_bootline(f"[r435wrap] installed seats=- adapter=- deferred=1 "
                     f"timeout=1 pid={_KV_PID}")

    def _r435_boot():
        try:
            n, waiting = _r435_install()
        except Exception as e:  # noqa: BLE001
            n = {}
            waiting = False
            _mx_bootline(f"[r435wrap] PROBE-FAIL {e!r} pid={_KV_PID}")
        _mx_bootline(f"[r435wrap] boot {_r435_seats(n)} "
                     f"waiting={int(waiting)} pid={_KV_PID}")
        threading.Thread(target=_r435_poll, name="r435w",
                         daemon=True).start()
        # the census + sampler in EVERY armed process, each row carrying
        # its own pid= -- NEVER a role guess (the launch-3 lesson): this
        # ran under the r429 block's own identification, `"vllm.v1.engine.
        # core" not in sys.modules` ("the worker graph never imports
        # it"), and on the live rig that test was FALSE in every process
        # -- the platform's r421 exec-hook table imports vllm.v1.engine.
        # core before this body runs -- so the thread NEVER started and
        # the pool/occ families were silent for the whole leg while the
        # store/look families ran from BOTH workers (one engine + CPU
        # backend each) and the adapter match/alloc seats ran from the
        # EngineCore. A process without a policy-bearing backend records
        # NOT-CENSUSED after its wait: an honest per-process fact, never
        # a failure.
        threading.Thread(target=_r435_census, name="r435c",
                         daemon=True).start()

    _r435_boot()
    _mx_bootline(f"[r435] eviction+lookup instrument armed pid={_KV_PID}")
