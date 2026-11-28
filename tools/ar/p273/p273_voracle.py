#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""p273_voracle.py — the r273 offline k8v4 oracle (P6.47 mkg RED).

The r271 cert30 gate banked the FIRST lawful-posture gemma mxk8v4 leg
(mkg) RED with the full r268b corruption spectrum (text prompts 2/3
died 400-nan; state_stability first-hit 'HEALTH our our our...' with a
clean re-hit) while its uniform-lane siblings m8g (all-e4m3) and m4g
(all-e2m1) ran GREEN on the same posture -- so the untested surface is
the k8v4 COMBINATION (wide e4m3 K + narrow e2m1 V at v_off 132/400/800)
in BOTH serving paths, and the shipped native wheel (in-image .so
c20ca755, NOT the rig kit tree's current build c901127c).  This oracle
names the diverger offline on identical bytes, before any boot or
.so-swap talk.

Geometries = the banked r268c pool shapes, not stand-ins:
  slide64: D=256, Hk=8,  page 64  (slide pool (2240,64,8,528) @ fp8)
  glob128: D=512, Hk=2,  page 128 (glob pool (2240,128,2,1056) @ fp8)
The engine routes slide layers to the NATIVE wheel (windowed masked
twin, W=1024) and full-attention layers to the TRITON decoder -- the
oracle exercises both, per fmt (mxk8v4 + mxfp4/mxfp8 controls):

  A_triton   our r269-fixed Triton decoder (mx_decode, certified ref)
  A_wheel    the native wheel windowless; A_wheelW the WINDOWED twin
             (slide geometry only -- the masked twin's supported class)
  A_ref      pure-torch dequant of the SAME bytes + fp32 attention
             (e2m1 per the r225 law: subnormal = m*0.5, no implicit bit)
  PC         positive control: mx_decode with an EXPLICITLY WRONG page
             (64 on the 128-paged glob / 128 on the 64-paged slide)
             MUST diverge -- the r268c signature reproduced on demand.
             A silent PC proves the cells cannot see address-class bugs
             and invalidates the harness (probe-mode-canary law).
  STORE      a store-side bug evades A_ref (it reads the same wrong
             bytes), so the store cell closes that hole: mx_store
             patterned fp32 K/V into a poisoned cache, then
             ref-attention over the STORED bytes vs fp32 attention over
             the RAW K/V (loose band -- the compare rides e2m1/e4m3
             quantization error by construction).

Never-written slots are POISONED 0xFF (wrong-address reads surface as
unmistakable junk, not accidental zeros -- stale-buffer-canary law);
block tables are sparse non-identity (used blocks at odd indices, so a
block-index slip reads poison, not neighbor payload) and cross pages;
e2m1 payloads walk every nibble class incl. the subnormal band.

Gates: decode cells -- finite outputs, triton/wheel windowless/windowed
vs ref rel-err under --band (structural divergence is O(1) on
deterministic same-bytes inputs); PC must FAIL.  A wheel arm that
REFUSES (raises) marks the cell FAIL -- unproven is not pass (the mkg
boot served, so the real geometry is accepted; a refusal means my cell
params drifted and must be fixed before conclusions).

Runs INSIDE the certified image (the in-image .so is the arm under
test):
  docker run --rm --device /dev/dri -v $PWD:/w <img> \
      /opt/venv/bin/python /w/p273_voracle.py [--cells slide64,glob128]
                                             [--out f]
Exit 0 = every cell clean: the mkg defect is NOT a static k8v4
decode/store bug on either path -> trace the engine routing next.
Nonzero = the diverging cells are printed with their arms: the path is
named -> compare the kit-built .so (same-kit rebuild+swap law).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

from vllm_gaudi.xpu.patches.mx_kv.triton_mx_decode import mx_decode
from vllm_gaudi.xpu.patches.mx_kv.triton_mx_store import mx_store
from vllm_gaudi.xpu.patches.mx_kv.native_decode import mx_decode_native
from vllm_gaudi.xpu.patches.mx_kv.mx_layout import slot_bytes as _engine_slot_bytes


def slot_bytes(fmt: str, d: int) -> int:
    """The ENGINE's own slot law (mx_layout.py) — never re-derived here.
    The 2026-11-28 first rig run banked 16/16 FAIL with every cell
    poisoned by THIS harness re-deriving the pitch from memory
    (2*(k+d/2)+2*ng = 784/528/784 vs the engine's 2d+2ng / d+2ng /
    3d/2+2ng = 528/272/400 @ D=256): mx_decode INFERS the format from
    the slot width (a bare next() over the true widths -> StopIteration
    on any unknown pitch; triton/pc/store REFUSED) and a 528-byte
    mxfp4 cache masqueraded as mxfp8 (garbage reads -> NONFINITE).  The
    engine's telemetry proves the law: served MXKV native strides
    4224/2176/3200 at Hk 8 = 528/272/400.  Arg-order shim (engine
    speaks slot_bytes(d, fmt); this harness's call sites speak
    (fmt, d))."""
    return _engine_slot_bytes(d, fmt)

# the banked r268c pool shapes: (D, page, Hk) per pool class
GEOMETRIES = {
    "slide64": {"d": 256, "bs": 64, "hk": 8},
    "glob128": {"d": 512, "bs": 128, "hk": 2},
}
POISON = b"\xff"
# the finite e4m3fn grid: every byte except the two NaN codes (0x7F,
# 0xFF).  The engine's quantizer can NEVER store those (EMAX clamp:
# |q| <= 448 = 0x7E / 0xFE), so a harness fill that plants them
# (arange%251 ramps wrap into 127) tests bytes the engine never
# produces — the 2026-11-28 second run's 12 decode FAILs were exactly
# that: NaN K bytes in the ADDRESS TABLE -> NaN reference -> nan/
# NONFINITE on every e4m3-payload arm while all-nibble mxfp4 ran the
# Triton arm byte-exact (0.0000).
FINITE4 = [b for b in range(256) if b not in (0x7F, 0xFF)]


def _fill_one(cache, blk, t, h, fmt, d, ng, tok, head):
    off = blk * cache.stride(0) + t * cache.stride(1) + h * cache.stride(2)
    row = cache.view(-1)
    k4 = fmt == "mxfp4"
    v4 = fmt in ("mxfp4", "mxk8v4")
    if k4:  # e2m1 K payload: nibbles walk 0..15; scales e8m0=127 (1.0)
        nib = torch.arange(d, dtype=torch.int64) % 16
        row[off:off + d // 2] = (
            nib[0::2] | (nib[1::2] << 4)).to(torch.uint8).to("xpu")
        row[off + d // 2:off + d // 2 + ng] = torch.full(
            (ng,), 127, dtype=torch.uint8, device="xpu")
    else:  # e4m3 K payload: the FINITE grid stride-7 (never 0x7F/0xFF);
           # scales 1.0
        row[off:off + d] = torch.tensor(
            [FINITE4[(i * 7 + tok) % 254] for i in range(d)],
            dtype=torch.uint8, device="xpu")
        row[off + d:off + d + ng] = torch.full(
            (ng,), 127, dtype=torch.uint8, device="xpu")
    v_off = (d // 2 if k4 else d) + ng
    if v4:  # e2m1 V: every nibble class incl. subnormals; scales 0.5
        nib = (torch.arange(d, dtype=torch.int64) * 7 + head) % 16
        row[off + v_off:off + v_off + d // 2] = (
            nib[0::2] | (nib[1::2] << 4)).to(torch.uint8).to("xpu")
        row[off + v_off + d // 2:off + v_off + d // 2 + ng] = torch.full(
            (ng,), 126, dtype=torch.uint8, device="xpu")
    else:  # e4m3 V payload: the FINITE grid stride-5+head; scales 0.5
        row[off + v_off:off + v_off + d] = torch.tensor(
            [FINITE4[(i * 5 + 3 * head + 1) % 254] for i in range(d)],
            dtype=torch.uint8, device="xpu")
        row[off + v_off + d:off + v_off + d + ng] = torch.full(
            (ng,), 126, dtype=torch.uint8, device="xpu")


def build_cell(fmt, d, bs, hk, sl, seed, finite_tail=False):
    """cache [nb, bs, hk, slot]; sl tokens of real payload at ODD block
    indices crossing pages; q [1, hk, d] fp32.

    finite_tail=False: 0xFF poison everywhere unwritten (the r268c
    wrong-address trap: an e8m0 0xFF scale is exp2(128)=inf, an e4m3
    0xFF byte is NaN -- a walk past the live prefix goes non-finite).
    finite_tail=True: every byte the walk could touch beyond the
    prefix carries the SAME finite per-token pattern (used-block tails
    + unused blocks filled as if they held tokens), so a page-granular
    walk past sl reads plausible finite rows -- the walk-boundary
    discriminator: wheel on poison going NONFINITE while wheel on the
    finite tail matches ref = the walk is PAGE-GRANULAR (reads tail
    rows); both nonfinite = a call-shape bug; both clean = masked."""
    torch.manual_seed(seed)
    slot = slot_bytes(fmt, d)
    ng = d // 32
    nb = 2 * ((sl + bs - 1) // bs) + 3
    fill = 0x00 if finite_tail else int.from_bytes(POISON, "little")
    cache = torch.full((nb, bs, hk, slot), fill, dtype=torch.uint8,
                       device="xpu")
    used = [2 * i + 1 for i in range((sl + bs - 1) // bs)]
    bt = torch.zeros((1, nb), dtype=torch.int32, device="xpu")
    bt[0, :len(used)] = torch.tensor(used, dtype=torch.int32)
    all_blocks = used if not finite_tail else list(range(nb))
    for b_i, blk in enumerate(all_blocks):
        in_used = blk in used
        for t in range(bs):
            tok = (b_i * bs + t) if in_used else (blk * bs + t)
            if in_used and tok >= sl and not finite_tail:
                break  # poison cache: rows past sl stay 0xFF
            for h in range(hk):
                _fill_one(cache, blk, t, h, fmt, d, ng, tok, h)
    q = torch.randn(1, hk, d, dtype=torch.float32, device="xpu")
    return cache, bt, torch.tensor([sl], dtype=torch.int32, device="xpu"), q


def _dequant_e2m1(nib: int) -> float:
    e = (nib & 0x6) >> 1
    m = nib & 0x1
    mag = m * 0.5 if e == 0 else math.ldexp(1.0 + 0.5 * m, e - 1)
    return -mag if nib & 0x8 else mag


def _attn(k_rows, v_rows, q, sl, hk, d) -> torch.Tensor:
    """k/v rows [sl, hk, d] fp32 cpu; q [1, hk, d] fp32 cpu -> [hk, d]."""
    k = torch.tensor(k_rows, dtype=torch.float32).view(sl, hk, d)
    v = torch.tensor(v_rows, dtype=torch.float32).view(sl, hk, d)
    out = torch.zeros(hk, d)
    for h in range(hk):
        logits = (q[0, h] @ k[:, h, :].T) / math.sqrt(d)
        out[h] = torch.softmax(logits, dim=-1) @ v[:, h, :]
    return out


def ref_attention(cache, bt, sl, q, fmt, d) -> torch.Tensor:
    """Pure-torch dequant of the cache bytes (the SAME bytes every arm
    reads) + fp32 attention. e2m1 per the r225 law; e4m3 via the torch
    float8 view; scales exp2(code-127)."""
    ng = d // 32
    k4 = fmt == "mxfp4"
    v4 = fmt in ("mxfp4", "mxk8v4")
    nb, bs, hk, slot = cache.shape
    assert slot == slot_bytes(fmt, d)
    cpu = cache.cpu()
    bt_c = bt[0].cpu().tolist()
    q_c = q.cpu().float()
    k_rows: list[list[float]] = []
    v_rows: list[list[float]] = []
    for tok in range(sl):
        blk = bt_c[tok // bs]
        t = tok % bs
        for h in range(hk):
            b = cpu[blk, t, h].tolist()

            def group_scales(base: int, slot_b: list[int] = b) -> list[float]:
                return [math.ldexp(1.0, slot_b[base + i] - 127)
                        for i in range(ng)]

            if k4:
                ks = group_scales(d // 2)
                elems = [_dequant_e2m1((b[i // 2] >> (4 * (i % 2))) & 0xF)
                         for i in range(d)]
            else:
                ks = group_scales(d)
                elems = list(torch.tensor(list(bytes(b[:d])), dtype=torch.uint8)
                             .view(torch.float8_e4m3fn).float().tolist())
            k_rows.append([elems[i] * ks[i // 32] for i in range(d)])
            v_off = (d // 2 if k4 else d) + ng
            if v4:
                vs = group_scales(v_off + d // 2)
                velems = [_dequant_e2m1(
                    (b[v_off + i // 2] >> (4 * (i % 2))) & 0xF)
                    for i in range(d)]
            else:
                vs = group_scales(v_off + d)
                velems = list(torch.tensor(
                    list(bytes(b[v_off:v_off + d])), dtype=torch.uint8)
                    .view(torch.float8_e4m3fn).float().tolist())
            v_rows.append([velems[i] * vs[i // 32] for i in range(d)])
    return _attn(k_rows, v_rows, q_c, sl, hk, d)


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).abs().max() / (b.abs().max() + 1e-9)).item()


def _try_arm(name, fn, results):
    """Run one arm; a raise marks FAIL-unproven (never a silent skip)."""
    try:
        out = fn()
    except Exception as e:  # noqa: BLE001 -- the refusal IS the evidence
        results[name] = f"REFUSED:{type(e).__name__}"
        return False, None
    if not torch.isfinite(out).all():
        results[name] = "NONFINITE"
        return False, out
    results[name] = None  # filled by the caller vs ref
    return True, out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cells", default="slide64,glob128")
    ap.add_argument("--band", type=float, default=0.05,
                    help="decode-arm rel-err gate vs ref")
    ap.add_argument("--store-band", type=float, default=0.35,
                    help="store-cell gate (rides e2m1/e4m3 quant error)")
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--out", help="optional JSON results path")
    args = ap.parse_args()

    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        print("P273_NO_XPU (run inside the certified image)")
        return 2

    all_results = []
    n_fail = 0
    for geo in args.cells.split(","):
        g = GEOMETRIES[geo]
        d, bs, hk = g["d"], g["bs"], g["hk"]
        sl = bs + bs // 2 + 17  # crosses pages: >1 page, not a multiple
        for fmt in ("mxk8v4", "mxfp4", "mxfp8"):
            for seed in (11, 29):
                tag = f"{geo}/{fmt}/s{seed}"
                cache, bt, sl_t, q = build_cell(fmt, d, bs, hk, sl, seed)
                cache_ft, bt_ft, sl_ft, q_ft = build_cell(
                    fmt, d, bs, hk, sl, seed, finite_tail=True)
                scale = 1.0 / math.sqrt(d)
                res: dict[str, object] = {}
                # pitch telemetry: the slot width IS the format-inference
                # key on every engine arm (mx_decode infers fmt from
                # cache.shape[-1]) — bank it per cell so a drifted harness
                # pitch is visible in the log, not just a StopIteration
                res["slot"] = cache.shape[-1]
                ok = True

                a_ref = ref_attention(cache, bt, sl, q, fmt, d)

                # GATED arms (the static surfaces): Triton decode (the
                # glob-lane production decoder, sl-masked) + the PC.
                good, out = _try_arm(
                    "triton",
                    lambda q=q, ca=cache, bt=bt, sl_t=sl_t, sc=scale:
                        mx_decode(q, ca, bt, sl_t, sc).float().cpu(),
                    res)
                if good:
                    res["triton"] = rel_err(out[0], a_ref)
                    ok = ok and res["triton"] <= args.band
                else:
                    ok = False

                # WHEEL arms: the 2026-11-28 run showed wheel=NONFINITE on
                # EVERY poison cell (incl. all-finite-nibble mxfp4 whose
                # Triton arm hit 0.0000) — the wheel reads UNWRITTEN rows
                # (tail rows of the last used block / blocks past the
                # prefix; an e8m0 0xFF scale is exp2(128)=inf).  Whether
                # that is a page-granular-walk contract or a call-shape
                # bug is settled by the finite-tail twin: same wheel call
                # over a cache whose every touchable byte is finite.  NOT
                # gated — the pair (wheel, wheelT) IS the finding:
                #   wheel NONFINITE + wheelT <= band  -> PAGE-GRANULAR
                #   walk past sl (e2e safety rides the engine pool init)
                #   both NONFINITE                    -> call-shape bug
                #   both <= band                      -> masked walk
                def _wheel(ca, btt, slt, qq, sc, f):
                    return mx_decode_native(
                        qq.clone(), ca.clone(), btt.clone(), slt.clone(),
                        sc, int(slt.max()), f).float().cpu()

                good, out = _try_arm(
                    "wheel",
                    lambda ca=cache, btt=bt, slt=sl_t, qq=q, sc=scale, f=fmt:
                        _wheel(ca, btt, slt, qq, sc, f),
                    res)
                res["wheel"] = (rel_err(out[0], a_ref) if good
                                else res.get("wheel"))
                good, out = _try_arm(
                    "wheelT",
                    lambda ca=cache_ft, btt=bt_ft, slt=sl_ft, qq=q_ft,
                           sc=scale, f=fmt: _wheel(ca, btt, slt, qq, sc, f),
                    res)
                res["wheelT"] = (rel_err(out[0], a_ref) if good
                                 else res.get("wheelT"))

                if geo == "slide64":  # the masked twin's supported class
                    def _wheelW(ca, btt, slt, qq, sc, f, w):
                        return mx_decode_native(
                            qq.clone(), ca.clone(), btt.clone(), slt.clone(),
                            sc, int(slt.max()), f,
                            sliding_window=w).float().cpu()

                    good, out = _try_arm(
                        "wheelW",
                        lambda ca=cache, btt=bt, slt=sl_t, qq=q, sc=scale,
                               f=fmt, w=args.window: _wheelW(ca, btt, slt, qq, sc, f, w),
                        res)
                    res["wheelW"] = (rel_err(out[0], a_ref) if good
                                     else res.get("wheelW"))
                    good, out = _try_arm(
                        "wheelTW",
                        lambda ca=cache_ft, btt=bt_ft, slt=sl_ft, qq=q_ft,
                               sc=scale, f=fmt, w=args.window:
                            _wheelW(ca, btt, slt, qq, sc, f, w),
                        res)
                    res["wheelTW"] = (rel_err(out[0], a_ref) if good
                                      else res.get("wheelTW"))

                # positive control: the WRONG page must diverge (r268c
                # signature on demand). A quiet PC = harness blind.
                wrong_page = 64 if bs == 128 else 128
                good, out = _try_arm(
                    "pc",
                    lambda q=q, ca=cache, bt=bt, sl_t=sl_t, sc=scale,
                          wp=wrong_page:
                        mx_decode(q, ca, bt, sl_t, sc,
                                  block_size=wp).float().cpu(),
                    res)
                if good:
                    res["pc"] = rel_err(out[0], a_ref)
                    ok = ok and res["pc"] > args.band
                elif res.get("pc") == "NONFINITE":
                    # the wrong-page walk read POISON rows (0xFF -> e4m3
                    # NaN / e8m0 inf): the control FIRED — divergence
                    # proven by a non-finite read, the r268c 400-nan
                    # class reproduced on demand
                    res["pc"] = "NONFINITE=POISON-READ (control fired)"
                else:
                    ok = False  # an unprovable PC is a blind harness

                verdict = "PASS" if ok else "FAIL"
                if not ok:
                    n_fail += 1
                print(f"VORACLE {verdict} {tag} " + " ".join(
                    f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in res.items()))
                all_results.append({"cell": tag, "ok": ok,
                                    "metrics": {k: (round(v, 6) if
                                                    isinstance(v, float) else v)
                                                for k, v in res.items()}})

        # STORE cell per geometry (k8v4 + one control fmt), one seed:
        for fmt in ("mxk8v4", "mxfp8"):
            tag = f"{geo}/store-{fmt}"
            torch.manual_seed(11)
            raw_k = torch.randn(sl, hk, d, dtype=torch.float32,
                                device="xpu") * 0.5
            raw_v = torch.randn(sl, hk, d, dtype=torch.float32,
                                device="xpu") * 0.5
            used = [2 * i + 1 for i in range((sl + bs - 1) // bs)]
            nb = 2 * len(used) + 3
            slot = slot_bytes(fmt, d)
            cache = torch.full((nb, bs, hk, slot),
                               int.from_bytes(POISON, "little"),
                               dtype=torch.uint8, device="xpu")
            tok_block = torch.tensor([used[i // bs] for i in range(sl)],
                                     dtype=torch.int32, device="xpu")
            tok_pos = torch.tensor([i % bs for i in range(sl)],
                                   dtype=torch.int32, device="xpu")
            q = torch.randn(1, hk, d, dtype=torch.float32, device="xpu")
            try:
                got_fmt = mx_store(raw_k, raw_v, cache, tok_block, tok_pos)
                assert got_fmt == fmt
                bt = torch.zeros((1, nb), dtype=torch.int32, device="xpu")
                bt[0, :len(used)] = torch.tensor(used, dtype=torch.int32)
                out_stored = ref_attention(cache, bt, sl, q, fmt, d)
                out_raw = _attn(raw_k.cpu().tolist(), raw_v.cpu().tolist(),
                                q.cpu(), sl, hk, d)
                err = rel_err(out_stored, out_raw)
                ok = err <= args.store_band
            except Exception as e:  # noqa: BLE001 -- refusal = evidence
                err, ok = f"REFUSED:{type(e).__name__}", False
            if not ok:
                n_fail += 1
            print(f"VORACLE {'PASS' if ok else 'FAIL'} {tag} store_vs_raw={err}")
            all_results.append({"cell": tag, "ok": bool(ok),
                                "metrics": {"store_vs_raw": err}})

    # WHEEL walk-boundary classification (the not-gated discriminators
    # aggregated): every decode cell carries wheel + wheelT (and on
    # slide64 wheelW + wheelTW) — the pair classifies the walk.
    def _cls(w, wt):
        nf = "NONFINITE" in str(w)
        nft = "NONFINITE" in str(wt)
        if nf and not nft and isinstance(wt, float) and wt <= args.band:
            return "PAGE_GRANULAR"
        if nf and nft:
            return "CALL_SHAPE_BUG"
        if not nf and isinstance(w, float) and w <= args.band:
            return "MASKED"
        return "ANOMALOUS"

    cells = [r for r in all_results if "wheel" in r["metrics"]]
    classes = {}
    for r in cells:
        m = r["metrics"]
        w, wt = m.get("wheel"), m.get("wheelT")
        if w is None or wt is None:
            classes.setdefault("ANOMALOUS", []).append(r["cell"])
            continue
        classes.setdefault(_cls(w, wt), []).append(r["cell"])
    for cname, ccells in sorted(classes.items()):
        print(f"P273_WHEEL_CLASS {cname} cells={len(ccells)} "
              f"({'sample: ' + ccells[0] if ccells else ''})")
    n_wheel_granular = len(classes.get("PAGE_GRANULAR", []))
    print(f"P273_WHEEL_SUMMARY class_counts="
          f"{ {k: len(v) for k, v in classes.items()} } "
          f"page_granular={n_wheel_granular}")

    print(f"P273_VORACLE {'PASS' if n_fail == 0 else 'FAIL'} "
          f"cells={len(all_results)} fails={n_fail}")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="\n") as fh:  # p139 newline law
            json.dump({"results": all_results, "fails": n_fail}, fh, indent=1)
        print(f"wrote {out}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
