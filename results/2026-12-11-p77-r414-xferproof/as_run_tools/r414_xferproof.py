#!/usr/bin/env python3
"""r414 - the end-to-end round-trip transfer proof (the tenth-defect hunt).

The owner directive (2026-12-11, the deep-research law widened): research
and analyze the wheel, the kernels, and every dependency because
corruption can live at every phase of the end-to-end pipeline -- and use
comprehensive VALUE capture points on that pipeline to LOCATE the point
where values corrupt, not merely detect that they did. The r412
increment closed the ninth defect (the register-time recovery re-sort
moving the singleton NH axis past the detector's stride guard) and the
p74r image carries the fix; the r394h re-leg runs live on it. This
proof is the offline half the directive requires BEFORE that leg: the
REAL kit transfer op exercised store -> storage -> load -> compare on
the exact banked r394g geometry, with a value capture point at EVERY
phase boundary so any corruption is localized to the phase between two
capture points.

The seam (named from source, lmc_twohs_transfer.py): the r43 shadow
_arc_multi_layer_kv_transfer installed over torch_ops.multi_layer_
kv_transfer by the standing wheel-hook table -- the ONLY TWO_HS-capable
transfer route on this stack (the native xpu_ops rejects the format;
the torch baseline's generic else-branch folds every page P onto page
P//2, the convicted N2/N4 warm re-hit salad class). Post-r412 the lane's
discovery returns TWO_HS so this shadow IS the transfer the engine
rides; a defect here is exactly the load-served-content class (every
mechanical instrument green, the served record salad). The caller's
page_buffer_size is in TOKEN units (NB * BS) -- proven by the 295
dense-lane banks whose live [r43xfer] announce printed NB=493 BS=1600
(the shadow derives num_blocks = page_buffer_size // block_size and the
dense count came out TRUE live).

The phase/capture-point map this proof instruments (the standing
telemetry law -- one capture point per failure mode, verdicts from
recorded values only):

  CP0  WRITE-side ground truth: the pool bytes the engine kernels wrote
       (a deterministic per-element pattern); md5 over the whole backing
       + exact sampled rows + the algebra gate.
  CP1  STORE-OUT (D2H): the CPU bundle after the shadow's gather --
       md5 + per-slot row identity vs the pool's true rows, K = the
       row's first half / V = the second (the wheel's own flash_attn
       law: read side key FIRST, write side reshape_and_cache_flash key
       first). Localizes: wrong gather math (the dim1rec addressing
       class).
  CP2  STORAGE: the object as the server would hold it (the CP1 bundle
       cloned); md5 == CP1. Localizes: in-flight mutation.
  CP3  LOAD-IN (H2D): the receiving pool's addressed rows after the
       shadow's scatter from CP2 into a FRESH backing carrying
       DIFFERENT residue bytes; exact rows vs CP1/CP0. Localizes:
       wrong scatter math / axis order.
  CP4  GHOST: the unaddressed regions of the receiving backing must
       still hold the residue pattern -- the scatter changed EXACTLY
       the addressed ranges (over-write = cross-request corruption).
  CP5  ROUND TRIP: CP3 rows byte-identical CP0 rows -- the end-to-end
       law the r394h leg's score-level identity contract depends on.

Plus the seam-local laws a defect would hide behind, all mechanically:
  (1) THE ROUTE: the shadow installs through the standing wheel hook
      (_install_wheel_hooks + torch_ops first import) -- the installed
      symbol IS _arc_multi_layer_kv_transfer (a kit that compiles but
      never installs is the r409b shadow=False class).
  (2) THE :113 RESHAPE VIEW-NESS on BOTH register forms: the shadow's
      paged.reshape((NB, BS, 2, HS)) must be a VIEW (data_ptr identity)
      on the canonical r412 form AND the stock-recovered dim1rec form
      (a silent reshape copy would read/write a THIRD buffer:
      self-consistent, never the engine's bytes -- the r409b
      conviction shape). The engine-derived singleton axis carries the
      torch-2.13 natural stride bs*row (589,824), which is exactly what
      lets the recovery's descending sort move it -- the construction
      reproduces the banked strides, never the minimal ones.
  (3) THE K/V AXIS ORDER: two=0 -> the row's first half (the law folded
      into CP1's per-plane comparison).
  (4) THE MASK CONTRACTS: skip_prefix_n_tokens masks the head slot
      entries; slot -1 rows never move (the padding-slot law -- the
      source masks slots_kv >= 0; the check proves it behaviorally).
  (5) THE PASS-THROUGH CONTRACT: a non-TWO_HS format hands the call
      to the stock baseline unchanged (the dense lanes' immunity; the
      module-global _ORIG is read at call time, so the swap is live).
  (6) THE PTR BRANCH on its valid class: the raw-pointer form
      (_tensor_from_ptr over int64 pointers) is byte-true on a
      CONTIGUOUS per-layer pool (the dense-lane class); this lane's
      interleaved pool cannot ride it (a contiguous ptr-view would
      fold the block pitch) -- the connector hands the LIST of kit
      views, which CP1 just proved byte-true.
  (7) THE FM WRAP SEAT: a value-capturing wrapper lands OVER the
      installed shadow (the r394g fmwrap pattern, the seam the r394h
      leg's FM2/FM3 probe rides) and its captures agree with CP1.
  (8) THE RECOVERY PERIODICITY: the register-time recovery re-run over
      the canonical views returns the dim1rec form again -- the
      store-time re-entry -- and the round trip holds through that
      form too.

Upstream research synthesis driving the map (LMCache issues, the same
hybrid + fp8-KV + MTP class as this lane): #4247 (silent shared-prefix
salad: the silent failed-retrieve ACK + the layout-gate class; every
mechanical instrument green), #4984 (MTP multi-step retrieve
corruption: align-mode boundary slots skipped by step-merging -> a
scratch page banked as state), #4160 (the packed TWO_HS layout is
upstream's forward direction; the CS deprecation is a spec-class
refactor, not a format removal), #2206/#2207 (partial-chunk overlap;
the MP path never consumed the mitigation). This fork's architecture
diverges from upstream exactly at the defect sites: the store banks
CPU boundary seeds frozen at materialization (a never-materialized
boundary never banks -> clean recompute, the #4984 class unreachable
by construction) and every load shortfall raises (the #4600
silent-ACK class closed fail-loud). The one soft path the census
found lives in the glue (mamba_lmcache_glue.py _lmc_seed_write drop
branch) -- the r394h leg gates its warning line ABSENT.

CPU-torch proof of a device-independent construction, run in a
transient docker run --rm container on the p74r image (the r410/r412
precedent: NO local torch, NO GPU, NO engine boot). Every section
records a raise as a NAMED FAIL (never a hidden skip) and the run
continues -- the blast radius across sections is itself evidence.
Prints one PASS/FAIL line per named check and a final tally; exits
non-zero on any FAIL.
"""

import hashlib
import importlib
import inspect
import sys

import torch

FAILS = []
CHECKS = 0

# the exact r409b/r394g banked geometry (never re-derived here):
# raw pool dim-4 (301, 1, 1152, 512) uint8, 11 per-layer views aliasing
# ONE 2,074,558,464-byte backing at bases L*589,824 (the BLNHC law:
# layers packed within each block page of pitch 6,893,568).
NB = 301
BS = 1152
ROW = 512
HS = 256
NL = 11
PAGE_PITCH = 6893568
LAYER_SPAN = 589824  # == BS * ROW (the natural stride of the singleton axis)
BACKING_BYTES = 2074558464
PAGE_BUFFER_TOKENS = NB * BS  # the caller's token-unit convention


def check(name, ok):
    global CHECKS
    CHECKS += 1
    tag = "PASS" if ok else "FAIL"
    print(f"[r414proof] {tag} {name}", flush=True)
    if not ok:
        FAILS.append(name)


def tw_row():
    """The two-axis (2, HS) pattern -- ONE law shared by the ground-truth
    fill and every verification (the CP0b algebra gate)."""
    two = torch.arange(2, dtype=torch.int64).view(2, 1)
    hs = torch.arange(HS, dtype=torch.int64).view(1, HS)
    return two * 131 + hs


def pat_row(lay, blk, tok, add):
    """The per-token row (2, HS) as plane-major ROW bytes: add=0 the CP0
    ground truth; add=0x5A the receiving engine's residue (the bytes the
    scatter must not touch outside its rows)."""
    base = (lay * 251 + blk * 7 + tok * 3) & 0xFF
    return ((base ^ tw_row()) + add) & 0xFF


def build_backing(add):
    """The shared pool backing, filled with the per-element pattern law:
    byte(lay, b, n, two, hs) = ((lay*251 + b*7 + n*3) ^ (two*131 + hs)
    + add) & 0xFF."""
    flat = torch.empty(BACKING_BYTES, dtype=torch.uint8)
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
    branch: raw (NB, 1, BS, ROW) with the singleton axis at the torch-2.13
    NATURAL stride bs*row (the quirk the banked live form carries; the
    minimal 512 would NOT reproduce the recovery's sort), then
    t.unflatten(3, (2, HS)).permute(0, 2, 1, 3, 4) -> (NB, BS, 1, TWO,
    HS) -- the CANONICAL register form."""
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


def main():
    print(f"[r414proof] torch {torch.__version__} geometry NB={NB} "
          f"BS={BS} HS={HS} L={NL} pitch={PAGE_PITCH}", flush=True)

    # ---- (1) THE ROUTE: the installed symbol through the wheel hook ----
    from vllm_gaudi.xpu.platform import _install_wheel_hooks
    _install_wheel_hooks()
    to = importlib.import_module("lmcache.v1.platform.torch_ops")
    installed = getattr(to, "multi_layer_kv_transfer", None)
    qual = getattr(installed, "__qualname__", "?")
    check("(1) the shadow installs through the wheel hook "
          f"(qualname={qual})", qual == "_arc_multi_layer_kv_transfer")

    # the LIVE shadow's own namespace: the kit file is NOT a package-
    # importable module in the installed tree (the p41b exec_module
    # pattern -- the first run proved the ImportError honestly), but
    # the installed function's __globals__ IS the namespace the wheel
    # hook exec'd -- the exact module state the engine rides. Reading
    # the route constants and swapping _ORIG through it operates on
    # the live seam directly (a fresh file-loaded copy would carry a
    # dead _ORIG=None and prove nothing).
    g = installed.__globals__ if installed is not None else {}
    two_hs = None
    h2d = None
    d2h = None
    try:
        from lmcache.lmcache_native import EngineKVFormat
        from lmcache.lmcache_native import TransferDirection
        d2h = int(TransferDirection.D2H)
        two_hs = int(g.get("_TWO_HS",
                           int(EngineKVFormat.NL_X_NB_BS_NH_TWO_HS)))
        h2d = int(g.get("_H2D", int(TransferDirection.H2D)))
        members = [m for m in dir(EngineKVFormat) if m.startswith("NL_")]
        print(f"[r414proof] census: live-globals _TWO_HS="
              f"{g.get('_TWO_HS')} _H2D={g.get('_H2D')} _ORIG="
              f"{getattr(g.get('_ORIG'), '__qualname__', None)} "
              f"_TENSOR_FROM_PTR="
              f"{getattr(g.get('_TENSOR_FROM_PTR'), '__qualname__', None)} "
              f"torch_ops._tensor_from_ptr "
              f"sig={inspect.signature(to._tensor_from_ptr)} "
              f"formats={members}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[r414proof] census FAILED: {e!r}", flush=True)
        two_hs = int(g["_TWO_HS"])  # the live globals stand alone
        h2d = int(g["_H2D"])
        d2h = h2d + 1  # the enum's H2D/D2H adjacency fallback

    def call_xfer(fn, *a, **kw):
        """One REAL seam call; a raise records as a named FAIL with the
        repr (never a hidden skip) and the run continues."""
        try:
            fn(*a, **kw)
            return True, None
        except Exception as exc:  # noqa: BLE001
            return False, repr(exc)

    # ---- CP0: the write-side ground truth ----
    flat = build_backing(0)
    views = layer_views(flat)
    storage_id = flat.untyped_storage().data_ptr()
    ok0 = (views[0].data_ptr() == flat.data_ptr()
           and all(views[lay].data_ptr() == flat.data_ptr() + lay * LAYER_SPAN
                   for lay in range(NL))
           and all(views[lay].untyped_storage().data_ptr() == storage_id
                   for lay in range(NL))
           and tuple(views[0].shape) == (NB, BS, 1, 2, HS)
           and tuple(views[0].stride()) == (PAGE_PITCH, ROW, LAYER_SPAN,
                                             HS, 1))
    check("CP0a the 11 per-layer views alias ONE backing at bases "
          "L*LAYER_SPAN with the natural singleton stride (the r410 "
          "producing-branch form)", ok0)
    cp0_md5 = hashlib.md5(
        flat.contiguous().view(-1).numpy()).hexdigest()
    samples = [(lay, b, t) for lay in (0, 5, 10) for b in (0, 150, 300)
               for t in (0, 1, 511, 1151)]
    cp0_rows = {(lay, b, t): true_row(flat, lay, b, t) for (lay, b, t) in samples}
    print(f"[r414proof] CP0 ground-truth backing md5={cp0_md5} "
          f"samples={len(cp0_rows)}", flush=True)
    ok_alg = True
    for (lay, b, t) in samples:
        want = pat_row(lay, b, t, 0).reshape(ROW).to(torch.uint8)
        ok_alg = ok_alg and torch.equal(cp0_rows[(lay, b, t)], want)
    check("CP0b the sampled rows read the per-element pattern law (the "
          "algebra gate every later comparison rides)", ok_alg)

    def want_row(lay, blk, tok):
        r = cp0_rows.get((lay, blk, tok))
        return r if r is not None else true_row(flat, lay, blk, tok)

    # ---- the slot plan: unique absolute slots, blocks/offsets spread ----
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
    slots = torch.tensor(seen, dtype=torch.long)
    n_slots = int(slots.numel())
    slot_set = set(seen)

    # ---- (2) the :113 reshape view-ness on BOTH register forms ----
    from lmcache.v1.gpu_connector import gpu_connectors as gc_mod
    rec = gc_mod.attempt_permute_to_contiguous_view(list(views))
    ok_rec = (rec is not None
              and tuple(rec[0].shape) == (NB, 1, BS, 2, HS)
              and tuple(rec[0].stride()) == (PAGE_PITCH, LAYER_SPAN, ROW,
                                             HS, 1)
              and rec[0].data_ptr() == views[0].data_ptr())
    check("(2a) the recovery re-run returns the dim1rec form (the "
          "store-time periodicity; data_ptr preserved)", ok_rec)
    for tag, vset in (("canonical", views), ("dim1rec", rec)):
        ok_v = False
        if vset is not None:
            ok_v = True
            for v in vset:
                paged = v.reshape((NB, BS, 2, HS))
                ok_v = (ok_v and paged.data_ptr() == v.data_ptr()
                        and tuple(paged.stride()) == (PAGE_PITCH, ROW,
                                                      HS, 1))
        check(f"(2b) the :113 singleton-squeeze reshape is a VIEW on "
              f"the {tag} form (data_ptr + strides; a silent copy would "
              f"move a third buffer)", ok_v)

    # ---- CP1: STORE-OUT (D2H) through the REAL installed shadow ----
    bundle = torch.zeros((2, NL, n_slots, HS), dtype=torch.uint8)
    ok_call, err = call_xfer(installed, bundle, views, slots, "cpu",
                             PAGE_BUFFER_TOKENS, d2h, two_hs,
                             block_size=BS, head_size=HS)
    if err:
        print(f"[r414proof]   CP1 seam raised: {err}", flush=True)
    ok_rows = bool(ok_call)
    if ok_call:
        for i, s in enumerate(slots.tolist()):
            blk, tok = s // BS, s % BS
            for lay in range(NL):
                w = want_row(lay, blk, tok)
                ok_rows = (ok_rows and torch.equal(bundle[0, lay, i], w[:HS])
                           and torch.equal(bundle[1, lay, i], w[HS:]))
    check("CP1 the D2H gather is byte-exact per slot/layer (K = the "
          "row's first half, V = the second -- the (3) K/V axis order "
          "law)", ok_rows)
    cp1_md5 = hashlib.md5(
        bundle.contiguous().view(-1).numpy()).hexdigest()
    print(f"[r414proof] CP1 store-out bundle md5={cp1_md5}", flush=True)

    # ---- CP2: STORAGE (the clone the server would hold) ----
    storage = bundle.clone()
    check("CP2 the storage clone is md5-identical to CP1",
          hashlib.md5(
              storage.contiguous().view(-1).numpy()).hexdigest()
          == cp1_md5)

    # ---- CP3/CP4/CP5: LOAD-IN into a FRESH residue backing ----
    flat2 = build_backing(0x5A)
    ok_call, err = call_xfer(installed, storage, layer_views(flat2),
                             slots, "cpu", PAGE_BUFFER_TOKENS, h2d,
                             two_hs, block_size=BS, head_size=HS)
    if err:
        print(f"[r414proof]   CP3 seam raised: {err}", flush=True)
    ok_load = bool(ok_call)
    if ok_call:
        for i, s in enumerate(slots.tolist()):
            blk, tok = s // BS, s % BS
            for lay in range(NL):
                ok_load = ok_load and torch.equal(
                    true_row(flat2, lay, blk, tok), want_row(lay, blk, tok))
    check("CP3 the H2D scatter lands the storage bytes at the true rows "
          "(every layer, every sampled slot)", ok_load)
    ok_ghost = False
    ghosts = [g for g in ((1, 50, 700), (4, 100, 3), (9, 200, 900),
                          (2, 299, 1151), (7, 250, 1))
              if g[1] * BS + g[2] not in slot_set]
    if ok_call and len(ghosts) >= 4:
        ok_ghost = True
        for (lay, b, t) in ghosts:
            ok_ghost = ok_ghost and torch.equal(
                true_row(flat2, lay, b, t),
                pat_row(lay, b, t, 0x5A).reshape(ROW).to(torch.uint8))
    check("CP4 the scatter changed EXACTLY the addressed ranges (ghost "
          "rows keep the residue pattern -- no cross-request bleed)",
          ok_ghost)
    check("CP5 the ROUND TRIP holds: load-in rows byte-identical the "
          "write-side ground truth (the r394h identity contract's "
          "transfer half)", ok_load)

    del flat2

    # ---- (4) the mask contracts ----
    bundle_m = torch.full((2, NL, n_slots, HS), 0xEE, dtype=torch.uint8)
    ok_call, err = call_xfer(installed, bundle_m, views, slots, "cpu",
                            PAGE_BUFFER_TOKENS, d2h, two_hs,
                            block_size=BS, head_size=HS,
                            skip_prefix_n_tokens=16)
    if err:
        print(f"[r414proof]   (4a) seam raised: {err}", flush=True)
    ok_skip = ok_call and bool((bundle_m[:, :, :16, :] == 0xEE).all())
    if ok_call:
        for i in range(16, n_slots):
            blk, tok = seen[i] // BS, seen[i] % BS
            w = want_row(0, blk, tok)
            ok_skip = ok_skip and torch.equal(bundle_m[0, 0, i], w[:HS])
    check("(4a) skip_prefix_n_tokens masks the head slot entries and "
          "ONLY them", ok_skip)

    slots_neg = slots.clone()
    slots_neg[7] = -1
    slots_neg[31] = -1
    bundle_n = torch.full((2, NL, n_slots, HS), 0xEE, dtype=torch.uint8)
    ok_call, err = call_xfer(installed, bundle_n, views, slots_neg, "cpu",
                            PAGE_BUFFER_TOKENS, d2h, two_hs,
                            block_size=BS, head_size=HS)
    if err:
        print(f"[r414proof]   (4b) seam raised: {err}", flush=True)
    ok_neg = ok_call and bool((bundle_n[:, :, 7, :] == 0xEE).all()) \
        and bool((bundle_n[:, :, 31, :] == 0xEE).all())
    if ok_call:
        for i in (0, 40):
            blk, tok = seen[i] // BS, seen[i] % BS
            ok_neg = ok_neg and torch.equal(
                bundle_n[0, 0, i], want_row(0, blk, tok)[:HS])
    check("(4b) slot -1 rows never move (the padding-slot law)", ok_neg)

    # ---- (5) the pass-through contract ----
    fmt_other = None
    try:
        from lmcache.lmcache_native import EngineKVFormat
        for m in dir(EngineKVFormat):
            if m.startswith("NL_") and m != "NL_X_NB_BS_NH_TWO_HS":
                fmt_other = int(getattr(EngineKVFormat, m))
                break
    except Exception as e:  # noqa: BLE001
        print(f"[r414proof]   (5) enum census failed: {e!r}", flush=True)
    ok_pt = False
    if fmt_other is not None:
        recorded = {}

        def fake_orig(*a):
            recorded["fmt"] = int(a[6])
            return "STOCK-RAN"

        saved = g.get("_ORIG")
        ok_pt = False
        if callable(saved):
            g["_ORIG"] = fake_orig
            try:
                ret = installed(bundle, views, slots, "cpu",
                                PAGE_BUFFER_TOKENS, d2h, fmt_other,
                                block_size=BS, head_size=HS)
                ok_pt = (ret == "STOCK-RAN"
                         and recorded.get("fmt") == fmt_other)
            except Exception as exc:  # noqa: BLE001
                print(f"[r414proof]   (5) seam raised: {exc!r}",
                      flush=True)
            finally:
                g["_ORIG"] = saved
    check("(5) a non-TWO_HS format passes through to the stock baseline "
          "unchanged (the dense lanes' immunity)", ok_pt)

    # ---- (6) the ptr branch on its valid (contiguous) class ----
    dense_pools = []
    twp = tw_row()
    for lay in range(NL):
        p = torch.empty((NB, BS, 2, HS), dtype=torch.uint8)
        for b in range(NB):
            base = (lay * 251 + b * 7
                    + torch.arange(BS, dtype=torch.int64) * 3) & 0xFF
            byt = (base.view(BS, 1, 1) ^ twp.view(1, 2, HS)) & 0xFF
            p[b].copy_(byt.to(torch.uint8))
        dense_pools.append(p)
    ptrs = torch.tensor([p.data_ptr() for p in dense_pools],
                        dtype=torch.int64)
    bundle_p = torch.zeros((2, NL, n_slots, HS), dtype=torch.uint8)
    ok_call, err = call_xfer(installed, bundle_p, ptrs, slots, "cpu",
                             PAGE_BUFFER_TOKENS, d2h, two_hs,
                             block_size=BS, head_size=HS)
    if err:
        print(f"[r414proof]   (6) seam raised: {err}", flush=True)
    ok_ptr = bool(ok_call)
    if ok_call:
        for i, s in enumerate(slots.tolist()):
            blk, tok = s // BS, s % BS
            for lay in range(NL):
                ok_ptr = (ok_ptr
                          and torch.equal(bundle_p[0, lay, i],
                                          dense_pools[lay][blk, tok, 0])
                          and torch.equal(bundle_p[1, lay, i],
                                          dense_pools[lay][blk, tok, 1]))
    check("(6) the ptr branch (_tensor_from_ptr) is byte-true on the "
          "contiguous per-layer class (the dense lanes); this lane's "
          "interleaved pool rides the list branch (CP1)", ok_ptr)
    del dense_pools, ptrs

    # ---- (7) the FM wrap seat: value capture OVER the shadow ----
    fm_caps = []

    def fm_wrap(*a, **kw):
        pre = hashlib.md5(
            a[0].contiguous().view(-1).numpy()).hexdigest()
        ret = installed(*a, **kw)
        fm_caps.append((pre, hashlib.md5(
            a[0].contiguous().view(-1).numpy()).hexdigest(), int(a[6])))
        return ret

    to.multi_layer_kv_transfer = fm_wrap
    bundle_fm = torch.zeros((2, NL, n_slots, HS), dtype=torch.uint8)
    ok_call, err = call_xfer(to.multi_layer_kv_transfer,
                             bundle_fm, views, slots, "cpu",
                             PAGE_BUFFER_TOKENS, d2h, two_hs,
                             block_size=BS, head_size=HS)
    to.multi_layer_kv_transfer = installed
    if err:
        print(f"[r414proof]   (7) seam raised: {err}", flush=True)
    check("(7) the FM value-capturing wrapper lands OVER the installed "
          "shadow and its captures agree with CP1 (the r394h FM2/FM3 "
          "seam)",
          ok_call and len(fm_caps) == 1 and fm_caps[0][2] == two_hs
          and fm_caps[0][1] == cp1_md5 and torch.equal(bundle_fm, bundle))

    # ---- (8) the recovery-periodicity round trip: dim1rec views too ----
    flat3 = build_backing(0x5A)
    rec3 = gc_mod.attempt_permute_to_contiguous_view(
        list(layer_views(flat3)))
    ok_call, err = call_xfer(installed, storage, rec3, slots, "cpu",
                             PAGE_BUFFER_TOKENS, h2d, two_hs,
                             block_size=BS, head_size=HS)
    if err:
        print(f"[r414proof]   (8) seam raised: {err}", flush=True)
    ok_r8 = bool(ok_call) and rec3 is not None
    if ok_call and rec3 is not None:
        for i, s in enumerate(slots.tolist()):
            blk, tok = s // BS, s % BS
            for lay in range(NL):
                ok_r8 = ok_r8 and torch.equal(
                    true_row(flat3, lay, blk, tok), want_row(lay, blk, tok))
    check("(8) the round trip holds through the dim1rec form (the "
          "store-time recovery periodicity -- the form the transfer can "
          "receive at store time)", ok_r8)

    print(f"[r414proof] tally: {CHECKS - len(FAILS)}/{CHECKS} PASS",
          flush=True)
    if FAILS:
        print(f"[r414proof] FAILS: {FAILS}", flush=True)
        return 1
    print("R414_XFERPROOF_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
