#!/usr/bin/env python3
"""r431 -- THE GEMMA SIX-GROUP EXTENSION overlay block + its maker.

Appended to the tracked r429 kvtag overlay per the P0c prefix law (base
bytes + ONE blank line + this block). The emit chain re-derives the
overlay through THIS maker at emit time and md5-gates it against the pin
(the gs27._maker law: the emitted bytes are RE-DERIVED, never read from
a stale file; the maker's own OK line carries src=/new= md5s, two
readers, one pin). The block itself is documented at length in the
module docstring of tools/ar/r431_shell_blocks.py (the leg's constants
module); the never-retype law holds the authoring: the block was
authored once there and MOVED byte-exact into this file (the move
script read the literal and wrote it verbatim -- no human retype, no
escape drift).

THE ARM LAW (the r429 block's own, verbatim): the block is INERT -- no
rebinds, no boot lines -- unless VLLM_ARC_R431_GEMMA=1 names it, so the
pinned preflight proofs (r420 / r424 / r428, exact-slice assertions
authored against the r427/r429 vehicle) stay green over the extended
overlay byte-unchanged, and the unarmed exec is a truly zero-delta exec.
"""

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE_REL = "tools/ar/r429_overlays/r429_kvtag_probe_det.py"
OUT_REL = "tools/ar/r431_overlays/r431_gemma_probe_det.py"
BASE_MD5 = "ea6156c4711f17c478417c97af0a713e"  # the r429 overlay (the r430 chain pin)

R431_GEMMA_BLOCK = '''\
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
'''

def main() -> int:
    base_path = ROOT / BASE_REL
    base = base_path.read_bytes()
    src_md5 = hashlib.md5(base).hexdigest()
    if src_md5 != BASE_MD5:
        print(f"R431_OVERLAY_BLOCK_FAIL base drift: {src_md5} != pin {BASE_MD5}")
        return 1
    if b"\r" in base:
        print("R431_OVERLAY_BLOCK_FAIL CR bytes in the base")
        return 1
    block = R431_GEMMA_BLOCK.encode("utf-8")
    if b"\r" in block:
        print("R431_OVERLAY_BLOCK_FAIL CR bytes in the block")
        return 1
    new = base + b"\n" + block          # the P0c law: ONE blank line + the block
    out_path = ROOT / OUT_REL
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(new)
    new_md5 = hashlib.md5(new).hexdigest()
    print(f"R431_OVERLAY_BLOCK_OK src={src_md5} new={new_md5} rel={OUT_REL} "
          f"src_bytes={len(base)} new_bytes={len(new)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
