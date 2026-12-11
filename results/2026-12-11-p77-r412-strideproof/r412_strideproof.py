#!/usr/bin/env python3
"""r412 - the ninth-defect fix's stride-geometry proof (the recovery replay).

The ninth defect (located live at r394g on the p74q image, honest RED): the
REGISTER-time stock recovery -- lmcache/v1/gpu_connector/gpu_connectors.py
:137-145 initialize_kvcaches_ptr -> attempt_permute_to_contiguous_view --
re-sorts the kit's strided 5-D attn views BEFORE discover() ever sees them.
The size-1 head axis of the r410 unflatten+permute view carries the
torch-2.13 natural stride bs*row (589,824 on the banked qwen4 geometry,
the quirk the r410 proof documented), which EXCEEDS the token stride
(512), so the descending stride sort moves NH dim-2 -> dim-1: discover
receives (301, 1, 1152, 2, 256) strides (6893568, 589824, 512, 256, 1).
The r410 detector guard pinned the token stride at dim 1 only; the
recovered form fell past it to stock discovery, which returned None, and
detect_format raised ValueError (detection.py:68) -- the first attn store
died (caught by the kit's lagged-store wrapper), every later store died on
the AttributeError of the half-initialized connector, ZERO attn external
stores fired, ZERO loads ever fired: R394G_A_CHURNLOAD/KVFMT_PRESENT/
XFER_PRESENT all FAIL while every mechanical instrument read green.

The r412 fix (this proof's subject): the guard admits BOTH singleton-NH
positions -- _nh2 keeps the r410 triple exactly, _nh1 adds the recovered
form (token stride at dim 2, NH singleton at dim 1) -- and canonicalizes
the dim-1 form back with a METADATA-ONLY permute(0, 2, 1, 3, 4) (data_ptr
preserved; the r396 silent-copy law forbids reshape on the strided
class), so the size derivation and every pointer-form-blind downstream
consumer see the proven (NB, BS, 1, TWO, HS) form.

Proves, on the exact r409b banked geometry (raw pool dim=4 shape=(301,
1, 1152, 512) strides=(6893568, 512, 512, 1) dtype=uint8, 11 layers over
ONE shared backing at bases L*589,824 -- the construction the r410 proof
banked):

  (1) THE STOCK RECOVERY REPLAY: the REAL attempt_permute_to_contiguous_
      view (imported from the installed lmcache, never reimplemented)
      transforms the kit views exactly as derived -- NH dim-2 -> dim-1,
      data_ptr preserved, dim-0-padded accept;
  (2) THE OLD-DETECTOR CRASH REPLAY: with the image's OWN installed r410
      detector bytes (_install'd over the real detection module), the REAL
      detect_format on the recovered set raises the ValueError -- the
      ninth defect reproduced at construction level;
  (3) THE NEW-DETECTOR ACCEPTANCE: with the r412 bytes (mounted, md5-
      gated), the REAL detect_format returns NL_X_NB_BS_NH_TWO_HS plus
      the canonical set -- data_ptr preserved, semantic strides pinned,
      the [r43kvfmt] announce carrying strided=True + form=dim1rec;
  (4) THE SIZE DERIVATION: the stock get_num_blocks/get_block_size on the
      canonical set read 301/1152; the counterfactual on the un-canonical
      recovered form would read block size 1 (the misaddressing the
      canonicalization prevents) -- printed arithmetic;
  (5) BYTE EQUIVALENCE: the canonical set and the pre-recovery kit views
      address the SAME bytes (full vectorized identity + 64-slot exact
      rows) -- the permute is a pure index-order change;
  (6) THE STORE-TIME PERIODICITY: recovery(canonical) == the recovered
      form again -- the store-time initialize_kvcaches_ptr re-run is the
      same periodic cycle and the fixed discover accepts it every time;
  (7) THE DENSE/TQ REGRESSION: the contiguous dim-2 class (the dense r43
      lane) and the contiguous dim-1 class both keep their r410 paths --
      accepted, data_ptr preserved, bytes unchanged;
  (8) THE CENSUS: the register-time recovery site (gpu_connectors.py) +
      the detect_format raise site + the stock discovery fall-through --
      the census member the r410 seam survey missed.

CPU-torch proof of a device-independent construction, run in a transient
docker run --rm container on the p74q image (the r410 precedent: NO local
torch, NO GPU, NO engine boot). The engine-side confirmation is the
re-leg on the p74r image: [r43kvfmt] strided=True + [r43xfer] + the load
firing + the score-level identity contract.

Prints one PASS/FAIL line per named check and a final tally; exits
non-zero on any FAIL.
"""

import contextlib
import hashlib
import importlib
import importlib.util
import inspect
import io
import math
import os
import random
import sys

import torch

FAILS = []
CHECKS = 0

OLD_KIT_MD5 = "bc109e4751473fc6eae9f2d360fd54dc"
NEW_KIT_MD5 = "ed68d3793e481417bd5cfd8977b88169"


def check(name, ok):
    global CHECKS
    CHECKS += 1
    tag = "PASS" if ok else "FAIL"
    print(f"[r412proof] {tag} {name}", flush=True)
    if not ok:
        FAILS.append(name)


def find_pkg_dir(name):
    for root in sys.path:
        if not root or not os.path.isdir(root):
            continue
        cand = os.path.join(root, name)
        if os.path.isdir(cand):
            return cand
    for known in ("/opt/venv/lib/python3.12/site-packages",):
        cand = os.path.join(known, name)
        if os.path.isdir(cand):
            return cand
    return None


def md5_file(path):
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def load_kit_detector(path, modname):
    """exec a kit detector file into a FRESH module namespace (the p41b
    exec_module pattern the wheel hook itself uses)."""
    spec = importlib.util.spec_from_file_location(modname, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


def call_discover_raw(det_mod, kv_caches):
    """Invoke the kit's _arc_discover directly with a stub self, capturing
    stdout. Returns (result_or_exception, stdout). On the 5-D branch this
    needs no _install; on fall-through it calls the module's _ORIG_DISCOVER
    (None when never installed -> TypeError, itself a rejection proof)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            res = det_mod._arc_discover(None, list(kv_caches), None)
        except Exception as exc:  # noqa: BLE001
            res = exc
    return res, buf.getvalue()


def build_detect_format_kwargs(det_core, engine_type, kv_caches):
    """Resolve the real detect_format signature adaptively (the installed
    tree's exact parameter names, never guessed in blind)."""
    kwargs = {}
    for pname, param in inspect.signature(det_core.detect_format).parameters.items():
        if "kv" in pname:
            kwargs[pname] = list(kv_caches)
        elif "engine" in pname:
            kwargs[pname] = engine_type
        elif param.default is inspect.Parameter.empty:
            kwargs[pname] = None
    print(f"[r412proof] detect_format resolved kwargs: "
          f"{sorted(kwargs.keys())}", flush=True)
    return kwargs


def main():
    nb, bs_n, row, hs = 301, 1152, 512, 256
    page_pitch = 6893568
    layer_span = bs_n * row  # 589,824: consecutive per-layer base offsets
    n_layers = 11
    backing_bytes = (nb - 1) * page_pitch + n_layers * layer_span
    pat = torch.arange(251, dtype=torch.uint8)
    backing = pat.repeat(math.ceil(backing_bytes / 251))[:backing_bytes]

    print(f"[r412proof] torch {torch.__version__} geometry NB={nb} "
          f"BS={bs_n} row={row} HS={hs} page_pitch={page_pitch} "
          f"layer_span={layer_span} backing={backing_bytes} B", flush=True)

    # the r410 banked construction: 11 per-layer raw pools over ONE backing
    layer_views = []
    for lay in range(n_layers):
        layer_views.append(backing[lay * layer_span:].as_strided(
            (nb, 1, bs_n, row), (page_pitch, row, row, 1)))
    check("11 per-layer raw pools at bases L*589824, banked strides",
          all(tuple(tv.shape) == (nb, 1, bs_n, row)
              and tuple(tv.stride()) == (page_pitch, row, row, 1)
              and int(tv.data_ptr() - backing.data_ptr())
              == lay * layer_span
              for lay, tv in enumerate(layer_views)))

    # the kit views, built exactly as the adapter's r410 branch builds them
    kit_views = [tv.unflatten(3, (2, hs)).permute(0, 2, 1, 3, 4)
                for tv in layer_views]
    kv0 = kit_views[0]
    check("kit views: 5-D (NB, BS, 1, TWO, HS), view-ness preserved",
          tuple(kv0.shape) == (nb, bs_n, 1, 2, hs)
          and kv0.data_ptr() == layer_views[0].data_ptr()
          and all(kv.data_ptr() == tv.data_ptr()
                  for kv, tv in zip(kit_views, layer_views)))
    print(f"[r412proof] kit view strides as handed: {kv0.stride()} "
          f"(the size-1 dim-2 carries the torch-2.13 natural bs*row -- "
          f"the r410-documented quirk)", flush=True)

    # --- the installed trees + the stock functions under proof ---
    lmc_dir = find_pkg_dir("lmcache")
    vg_dir = find_pkg_dir("vllm_gaudi")
    print(f"[r412proof] lmcache tree: {lmc_dir}", flush=True)
    print(f"[r412proof] vllm_gaudi tree: {vg_dir}", flush=True)
    check("installed lmcache + vllm_gaudi trees located",
          bool(lmc_dir) and bool(vg_dir))

    det_core = importlib.import_module(
        "lmcache.v1.gpu_connector.kv_format.detection")
    contig = importlib.import_module(
        "lmcache.v1.gpu_connector.kv_format.contiguity")
    det_mod = importlib.import_module(
        "lmcache.v1.gpu_connector.kv_format.detectors.vllm")
    import lmcache.lmcache_native as lmcache_native
    import lmcache.utils as lmc_utils
    check("stock detection + contiguity + the VLLM_Detector class module "
          "imported (the REAL recovery + the REAL install target, never "
          "reimplemented)",
          hasattr(det_core, "detect_format")
          and hasattr(contig, "attempt_permute_to_contiguous_view")
          and hasattr(det_mod, "VLLM_Detector")
          and hasattr(lmc_utils, "EngineType"))

    # --- (1) THE STOCK REGISTER-TIME RECOVERY REPLAY ---
    rec = contig.attempt_permute_to_contiguous_view(list(kit_views))
    check("the stock recovery is list-stable (11 in, 11 out)",
          isinstance(rec, list) and len(rec) == n_layers)
    r0 = rec[0]
    check("THE NINTH-DEFECT REPLAY: the recovery re-sorts NH dim-2 -> dim-1 "
          "(301, 1, 1152, 2, 256) strides (6893568, 589824, 512, 256, 1)",
          tuple(r0.shape) == (nb, 1, bs_n, 2, hs)
          and tuple(r0.stride()) == (page_pitch, layer_span, row, hs, 1))
    check("the recovery is metadata-only on this class (data_ptr preserved, "
          "dim-0-padded accept, never .contiguous())",
          r0.data_ptr() == kit_views[0].data_ptr()
          and not r0.is_contiguous())
    print(f"[r412proof] recovered form as handed to discover: "
          f"shape={tuple(r0.shape)} strides={tuple(r0.stride())}",
          flush=True)

    # --- the kit file sources: OLD = the image's own installed bytes,
    # NEW = the mounted r412 bytes. Refuse to run against drifted bytes.
    old_kit_path = os.path.join(
        vg_dir, "xpu", "patches", "lmcint", "lmc_kvfmt_detector.py")
    new_kit_path = os.environ.get(
        "R412_NEW_KIT", "/r412kit/lmc_kvfmt_detector.py")
    ok_md5_old = md5_file(old_kit_path) == OLD_KIT_MD5
    ok_md5_new = md5_file(new_kit_path) == NEW_KIT_MD5
    check(f"kit bytes pinned: OLD(image r410)={OLD_KIT_MD5} "
          f"NEW(r412)={NEW_KIT_MD5}", ok_md5_old and ok_md5_new)

    # EngineType lives in lmcache.utils (utils.py:685), NOT in
    # lmcache_native (the first run's honest AttributeError resolved
    # this from the installed bytes; detection.py imports it exactly
    # this way: from lmcache.utils import EngineType).
    engine_type = getattr(lmc_utils.EngineType, "VLLM", None)

    # --- (2) THE OLD-DETECTOR CRASH REPLAY (the ninth defect) ---
    # the kit's _install hooks the module carrying the VLLM_Detector
    # CLASS (detectors/vllm.py:49 -- vars(mod.VLLM_Detector)), the
    # exact target the live wheel hook patches (the r411 DETECTOR_OK
    # assert). Save the stock discover so the NEW kit installs over
    # the TRUE original, never over the old kit's shadow.
    orig_discover = vars(det_mod.VLLM_Detector)["discover"]
    old_kit = load_kit_detector(old_kit_path, "r412_old_kit_det")
    old_kit._install(det_mod)
    res_old, out_old = call_discover_raw(old_kit, rec)
    old_rejected = isinstance(res_old, Exception) or res_old is None
    check("the r410 detector's 5-D branch REJECTS the recovered form "
          "(the convicted s1==2*HS arithmetic: 589824 != 512)",
          old_rejected and "r43kvfmt" not in out_old)
    df_kwargs = build_detect_format_kwargs(det_core, engine_type, rec)
    raised = None
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            det_core.detect_format(**df_kwargs)
        except Exception as exc:  # noqa: BLE001
            raised = exc
    check("THE CRASH REPLAY: the REAL detect_format on the recovered set "
          "with the r410 bytes raises the live ValueError",
          raised is not None
          and "unsupported kv_caches structure" in str(raised))
    print(f"[r412proof] old-detector detect_format raised: {raised!r}",
          flush=True)

    # --- (3) THE NEW-DETECTOR ACCEPTANCE ---
    det_mod.VLLM_Detector.discover = orig_discover
    new_kit = load_kit_detector(new_kit_path, "r412_new_kit_det")
    new_kit._install(det_mod)
    fmt_out = None
    out_new = io.StringIO()
    with contextlib.redirect_stdout(out_new):
        try:
            fmt_out = det_core.detect_format(**df_kwargs)
        except Exception as exc:  # noqa: BLE001
            fmt_out = exc
    announce = out_new.getvalue()
    check("THE FIX: the REAL detect_format with the r412 bytes returns "
          "(no raise)", not isinstance(fmt_out, Exception))
    if isinstance(fmt_out, Exception):
        print(f"[r412proof] NEW detect_format raised: {fmt_out!r}", flush=True)
        print(f"[r412proof] tally: {len(FAILS)} FAIL / "
              f"{CHECKS - len(FAILS)} PASS of {CHECKS}", flush=True)
        return 1
    # find the returned canonical set + format adaptively
    flat = fmt_out if isinstance(fmt_out, (tuple, list)) else (fmt_out,)
    canon = None
    fmt_val = None
    for member in flat:
        if isinstance(member, (list, tuple)) and member and all(
                isinstance(x, torch.Tensor) for x in member):
            canon = list(member)
        elif member is not None and not isinstance(member, torch.Tensor):
            try:
                if int(member) == int(
                        lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_TWO_HS):
                    fmt_val = member
            except (TypeError, ValueError):
                pass
    check("the returned format is NL_X_NB_BS_NH_TWO_HS", fmt_val is not None)
    c0 = canon[0] if canon else None
    check("the returned canonical set is (NB, BS, 1, TWO, HS) at dim-2 "
          "NH -- data_ptr preserved (metadata-only permute)",
          c0 is not None and tuple(c0.shape) == (nb, bs_n, 1, 2, hs)
          and c0.data_ptr() == r0.data_ptr())
    cs = c0.stride() if c0 is not None else ()
    check("canonical semantic strides pinned (s0/s1/s3/s4; s2 free per the "
          "torch-2.13 size-1 quirk law)",
          c0 is not None and int(cs[0]) == page_pitch
          and int(cs[1]) == row and int(cs[3]) == hs and int(cs[4]) == 1)
    check("the [r43kvfmt] announce carries strided=True + form=dim1rec "
          "(the re-leg presence-gate strings)",
          "[r43kvfmt]" in announce and "strided=True" in announce
          and "form=dim1rec" in announce)
    print(f"[r412proof] announce: {announce.strip()}", flush=True)

    # --- (4) THE SIZE DERIVATION ---
    # the stock helpers dispatch through the format spec on the STRUCTURE:
    # get_num_blocks(kv_caches, engine_kv_format) -- utils.py:333/:344.
    # This is exactly why the canonicalization matters: the TWO_HS spec
    # reads the block axis at dim 1 of the returned canonical set.
    utils_mod = importlib.import_module("lmcache.v1.gpu_connector.utils")
    gnb = getattr(utils_mod, "get_num_blocks", None)
    gbs = getattr(utils_mod, "get_block_size", None)
    ok_sizes = False
    if gnb is not None and gbs is not None and canon is not None \
            and fmt_val is not None:
        try:
            n_blocks = gnb(list(canon), fmt_val)
            blk = gbs(list(canon), fmt_val)
            ok_sizes = int(n_blocks) == nb and int(blk) == bs_n
            print(f"[r412proof] canonical sizes: num_blocks={int(n_blocks)} "
                  f"block_size={int(blk)}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[r412proof] size derivation ADAPT-FAIL: {exc!r}",
                  flush=True)
    else:
        print("[r412proof] size derivation ADAPT-FAIL (helpers/canon/format "
              "missing)", flush=True)
    check("stock get_num_blocks/get_block_size on the canonical set read "
          "301/1152", ok_sizes)
    if gbs is not None and fmt_val is not None:
        try:
            blk_bad = gbs(list(rec), fmt_val)
            print(f"[r412proof] counterfactual: the UN-canonicalized "
                  f"recovered form reads block_size={int(blk_bad)} (the "
                  f"true block size is {bs_n} -- the misaddressing the "
                  f"permute canonicalization prevents)", flush=True)
            check("the counterfactual misderivation recorded (the un-canonical "
                  "form reads a WRONG block size)", int(blk_bad) != bs_n)
        except Exception as exc:  # noqa: BLE001
            print(f"[r412proof] counterfactual (raised, honest): {exc!r}",
                  flush=True)
            check("the counterfactual misderivation recorded (the spec "
                  "refuses the un-canonical form)", True)
    else:
        check("the counterfactual misderivation recorded", False)

    # --- (5) BYTE EQUIVALENCE: canonical vs pre-recovery kit views ---
    paged_canon = c0.reshape(nb, bs_n, 2, hs) if c0 is not None else None
    paged_kit = kv0.reshape(nb, bs_n, 2, hs)
    check("the canonical squeeze reshape is a view (the shadow's own "
          "geometry)", paged_canon is not None
          and paged_canon.data_ptr() == c0.data_ptr())
    if paged_canon is not None:
        check("full-vectorized byte identity: canonical addresses the SAME "
              "bytes as the pre-recovery kit view (176M elements, all-equal)",
              bool(torch.equal(paged_canon, paged_kit)))
        rng = random.Random(412)
        slots = torch.tensor(rng.sample(range(nb * bs_n), 64),
                             dtype=torch.long)
        bi = slots // bs_n
        bo = slots % bs_n
        g_canon = paged_canon[bi, bo, :, :]
        g_kit = paged_kit[bi, bo, :, :]
        check("64-slot exact-row byte identity across the recovery + the "
              "permute canonicalization (64 x 512 bytes)",
              bool(torch.equal(g_canon, g_kit)))

    # --- (6) THE STORE-TIME PERIODICITY ---
    rec2 = contig.attempt_permute_to_contiguous_view(list(kit_views))
    rec3 = contig.attempt_permute_to_contiguous_view(list(rec))
    check("the recovery is idempotent ON THE RECOVERED FORM (detect_format's "
          "own internal re-recovery is the identity -- the store-time re-run "
          "sees the same form every time)",
          tuple(rec3[0].shape) == tuple(r0.shape)
          and tuple(rec3[0].stride()) == tuple(r0.stride())
          and rec3[0].data_ptr() == r0.data_ptr()
          and tuple(rec2[0].shape) == tuple(r0.shape)
          and tuple(rec2[0].stride()) == tuple(r0.stride())
          and rec2[0].data_ptr() == r0.data_ptr())
    res_new_rec, out_new_rec = call_discover_raw(new_kit, rec2)
    check("the fixed discover accepts the re-recovered form again (the "
          "periodic store-time cycle never re-crashes)",
          not isinstance(res_new_rec, Exception)
          and "form=dim1rec" in out_new_rec)

    # --- (7) THE DENSE/TQ REGRESSION ---
    dense5 = torch.arange(64 * 1152 * 1 * 2 * 256, dtype=torch.uint8).reshape(
        64, 1152, 1, 2, 256)
    res_dense, out_dense = call_discover_raw(new_kit, [dense5])
    ok_dense = (not isinstance(res_dense, Exception)
                and "form=dim2" in out_dense
                and torch.equal(res_dense[1][0], dense5)
                and res_dense[1][0].data_ptr() == dense5.data_ptr())
    check("dense r43 class regression: contiguous dim-2 form accepted "
          "BYTE-UNCHANGED, no permute (form=dim2)", ok_dense)
    dense5b = torch.arange(64 * 1 * 1152 * 2 * 256, dtype=torch.uint8).reshape(
        64, 1, 1152, 2, 256)
    res_denseb, out_denseb = call_discover_raw(new_kit, [dense5b])
    ok_denseb = (not isinstance(res_denseb, Exception)
                 and res_denseb[1][0].data_ptr() == dense5b.data_ptr()
                 and torch.equal(res_denseb[1][0].reshape(
                     64, 1152, 1, 2, 256),
                     dense5b.permute(0, 2, 1, 3, 4)))
    check("contiguous dim-1 class regression: the r412 _nh1 path accepts "
          "+ canonicalizes (view-preserved)", ok_denseb)
    print(f"[r412proof] dense dim-1 announce: {out_denseb.strip()}",
          flush=True)

    # --- (8) THE CENSUS: the sites the r410 seam survey missed ---
    census = []
    for rel, needles in (
        ("v1/gpu_connector/gpu_connectors.py",
         ("def initialize_kvcaches_ptr",
          "attempt_permute_to_contiguous_view")),
        ("v1/gpu_connector/kv_format/detection.py",
         ("def detect_format", "unsupported kv_caches structure")),
        ("v1/gpu_connector/kv_format/contiguity.py",
         ("def attempt_permute_to_contiguous_view",
          "def _validate_dim0_padded_layout")),
    ):
        p = os.path.join(lmc_dir, rel)
        if not os.path.isfile(p):
            continue
        with open(p, encoding="utf-8", errors="replace") as fh:
            for ln, line in enumerate(fh, 1):
                for nd in needles:
                    if nd in line:
                        census.append(f"[r412census] lmcache/{rel}:{ln}: "
                                      f"{line.strip()[:100]}")
    for line in census:
        print(line, flush=True)
    check("census recorded (the register-time recovery site + the raise "
          "site + the recovery's own law)",
          any("initialize_kvcaches_ptr" in x for x in census)
          and any("unsupported kv_caches structure" in x for x in census)
          and len(census) >= 5)

    print(f"[r412proof] tally: {len(FAILS)} FAIL / "
          f"{CHECKS - len(FAILS)} PASS of {CHECKS}", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
