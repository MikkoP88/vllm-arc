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
# The byte-true fix (adapter hands a contiguous zero-copy 5-D view
# (NB, BS, 1, TWO, kvdim), same storage/data_ptr as the pool): map it to
# NL_X_NB_BS_NH_TWO_HS with NH=1, HS=kvdim. That format's kernel
# addressing -- slot s -> block s//BS, within token nh*TWO*HS + two*HS +
# hs -- is exactly the pool's physical stride math, one slot per token,
# both K and V moved per slot. The singleton NH axis may sit on dim 1 or
# dim 2 depending on the contiguity recovery's stride sort, so the guard
# accepts either and canonicalizes via reshape (contiguous => view).
#
# Source-override kit file (p41b exec_module pattern); the installed
# lmcache tree is never edited.

# Third Party
import torch

# First Party
import lmcache.lmcache_native as lmcache_native

_ORIG_DISCOVER = None
_ORIG_IS_STATIC = False

def _r409_discmark(t, n):
    """arc r409b probe: R409_DISCOVER -- the guard's incoming pool facts."""
    try:
        print(
            f"[r409disc] GUARD-IN dim={t.dim()} "
            f"shape={tuple(int(x) for x in t.shape)} "
            f"strides={tuple(int(x) for x in t.stride())} "
            f"dtype={t.dtype} contig={bool(t.is_contiguous())} "
            f"ptr={hex(t.data_ptr())} n={n}",
            flush=True,
        )
    except Exception as e:  # noqa: BLE001
        print(f"[r409disc] GUARD-IN CAPTURE-FAIL {e!r}", flush=True)


def _arc_discover(self, kv_caches, layout_hints):
    try:
        if (isinstance(kv_caches, list) and kv_caches and isinstance(kv_caches[0], torch.Tensor)):
            t = kv_caches[0]
            _r409_discmark(t, len(kv_caches))  # r409b probe overlay
            if (t.dim() == 5 and t.is_contiguous() and int(t.shape[0]) >= 16 and int(t.shape[3]) == 2
                    and int(t.shape[4]) >= 128):
                # BS floor is the vLLU block-size minimum (16), not the
                # r43 model's page size: the original >= 256 bound was
                # overfit and rejected every small-block engine (gemma-4
                # boots block_size 64), which dropped uniform hybrids into
                # stock discovery and the mem_kernels fallback wedge
                # (r108w: results/2026-11-06-p628-gemma4/phaseC/
                # cert16_boot/).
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
                        f"(NB={int(t.shape[0])} BS={bs} TWO=2 HS={int(t.shape[4])})",
                        flush=True,
                    )
                    return (
                        lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_TWO_HS,
                        kv_caches,
                    )
    except Exception:  # noqa: BLE001
        pass
    if _ORIG_IS_STATIC:
        r409_ret = _ORIG_DISCOVER(kv_caches, layout_hints)
    else:
        r409_ret = _ORIG_DISCOVER(self, kv_caches, layout_hints)
    try:
        r409_shapes = []
        for r409_t in r409_ret[1]:
            if hasattr(r409_t, "shape"):
                r409_shapes.append(
                    (
                        tuple(int(x) for x in r409_t.shape),
                        tuple(int(x) for x in r409_t.stride()),
                        bool(r409_t.is_contiguous()),
                    )
                )
        print(
            f"[r409disc] STOCK fmt={r409_ret[0]} n={len(r409_shapes)} "
            f"first={r409_shapes[:2]}",
            flush=True,
        )
    except Exception as r409_e:  # noqa: BLE001
        print(f"[r409disc] STOCK CAPTURE-FAIL {r409_e!r}", flush=True)
    return r409_ret


def _install(mod):
    global _ORIG_DISCOVER, _ORIG_IS_STATIC
    raw = vars(mod.VLLM_Detector)["discover"]
    if isinstance(raw, staticmethod):
        _ORIG_IS_STATIC = True
        _ORIG_DISCOVER = raw.__func__
    else:
        _ORIG_DISCOVER = raw
    mod.VLLM_Detector.discover = _arc_discover
