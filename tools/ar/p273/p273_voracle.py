#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""p273_voracle.py — the r273 offline k8v4 oracle (P6.47 mkg RED).

The r271 cert30 gate banked the FIRST lawful-posture gemma mxk8v4 leg
(mkg) RED with the full r268b corruption spectrum (text prompts 2/3
died 400-nan; state_stability first-hit 'HEALTH our our our...' with a
clean re-hit) while its uniform-lane siblings m8g (all-e4m3) and m4g
(all-e2m1) ran GREEN on the same posture -- so the untested surface is
the k8v4 COMBINATION (wide e4m3 K reg-copy + narrow e2m1 V dtile-walk,
v_off=132) and the shipped native wheel (in-image .so c20ca755, which
is NOT the rig kit tree's current build c901127c).  This oracle names
the diverger offline on identical bytes, before any boot or .so-swap
talk:

  synthetic mxk8v4 caches at BOTH gemma pool geometries (slide page 64
  D=128 / glob page 128 D=256; Hk parametrizable from the mkg serve
  log's MXKV-native-call lines), patterned bytes with every e2m1 nibble
  class covered (incl. the r225 subnormal band), block tables crossing
  pages, never-written slots POISONED 0xFF (a wrong-address read
  surfaces as unmistakable junk/inf, not accidental zeros -- the
  stale-buffer canary law), and a THREE-way compare on identical inputs:

    A_triton  our in-tree fixed Triton decoder (mx_decode, the r269
              bytes -- the certified reference)
    A_wheel   the native wheel (mx_decode_native, fmt=mxk8v4),
              windowless AND windowed (the masked twin -- gemma's real
              windowed route)
    A_ref     a pure-torch dequant of the SAME bytes + fp32 attention
              (the independent reference; e2m1 per the r225 law:
              subnormal = m*0.5, no implicit bit)

  CONTROL cells (the probe-mode-canary law -- the harness must prove
  itself on engine-proven lanes before its k8v4 verdicts mean
  anything): the same cells re-built as mxfp4 (engine-green on m4g) and
  mxfp8 (engine-green on m8g) layouts; a control FAIL invalidates the
  harness, not the wheel.

Gates per cell: outputs finite; wheel-vs-triton and wheel-vs-ref
rel-err under the band (deterministic same-bytes inputs -- structural
divergence is O(1), unmistakable); prints one VORACLE line per cell and
P273_VORACLE_PASS/FAIL.  Runs INSIDE the certified image (the in-image
.so is the arm under test):

  docker run --rm --device /dev/dri -v $PWD:/w <img> \
      /opt/venv/bin/python /w/p273_voracle.py [--cells ...] [--out f]

Exit 0 = every cell clean (the mkg defect is NOT the wheel's k8v4
decode -- go trace the engine routing); nonzero = the diverging cells
are printed with their arms (the wheel is named; compare against the
kit-built .so next).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

# ------------------------------------------------------------------ #
# in-tree arms (the certified reference bytes)                        #
# ------------------------------------------------------------------ #
from vllm_gaudi.xpu.patches.mx_kv.triton_mx_decode import mx_decode
from vllm_gaudi.xpu.patches.mx_kv.native_decode import mx_decode_native

FMT_SLOT = {"mxfp8": 264, "mxfp4": 136, "mxk8v4": 200}  # slot_bytes(D=128)
FMT_SLOT_D256 = {"mxfp8": 528, "mxfp4": 280, "mxk8v4": 400}  # slot_bytes(D=256)
N_GROUPS = 4  # D=128; 8 at D=256
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]  # +sign at nibble bit 3


def slot_bytes(fmt: str, d: int) -> int:
    k = d // 2 if fmt == "mxfp4" else d
    return 2 * (k + d // 2) + 2 * (d // 32)


def build_cell(fmt: str, d: int, block_size: int, hk: int, sl: int,
               nb: int, seed: int, poison: bytes = b"\xff"):
    """One synthetic cell. cache [nb, block_size, hk, slot]; q [1, hk, d].
    sl tokens of REAL payload across ceil(sl/block_size) blocks; every
    other block slot is poison. bt row lists the used blocks; causal
    limit = sl."""
    torch.manual_seed(seed)
    slot = slot_bytes(fmt, d)
    ng = d // 32
    cache = torch.full((nb, block_size, hk, slot), int.from_bytes(poison, "little"),
                      dtype=torch.uint8, device="xpu")
    nblocks_used = (sl + block_size - 1) // block_size
    assert nblocks_used <= nb, "cell needs more blocks than allocated"
    bt = torch.zeros((1, nb), dtype=torch.int32, device="xpu")
    # a sparse, non-identity block assignment: used blocks land at odd
    # indices so a block-index slip reads POISON, not neighbor payload
    used = [2 * i + 1 for i in range(nblocks_used)]
    assert used[-1] < nb
    bt[0, :nblocks_used] = torch.tensor(used, dtype=torch.int32)
    for b_i, blk in enumerate(used):
        for t in range(block_size):
            tok = b_i * block_size + t
            if tok >= sl:
                break
            for h in range(hk):
                _fill_one(cache, blk, t, h, fmt, d, ng, tok, h, seed)
    q = torch.randn(1, hk, d, dtype=torch.bfloat16, device="xpu")
    return cache, bt, torch.tensor([sl], dtype=torch.int32, device="xpu"), q


def _fill_one(cache, blk, t, h, fmt, d, ng, tok, head, seed):
    off = (blk * cache.stride(0) + t * cache.stride(1)
           + h * cache.stride(2))
    row = cache.view(-1)
    k4 = fmt == "mxfp4"
    v4 = fmt in ("mxfp4", "mxk8v4")
    # K payload: e2m1 nibbles walk 0..15; e4m3 bytes walk a mild ramp
    if k4:
        nib = torch.arange(d, dtype=torch.int64) % 16
        payload = (nib[0::2] | (nib[1::2] << 4)).to(torch.uint8)
        row[off:off + d // 2] = payload.to("xpu")
        row[off + d // 2:off + d // 2 + ng] = torch.full(
            (ng,), 127, dtype=torch.uint8, device="xpu")  # scale 1.0
    else:
        payload = (torch.arange(d, dtype=torch.int64) * 2 % 251).to(torch.uint8)
        row[off:off + d] = payload.to("xpu")
        row[off + d:off + d + ng] = torch.full(
            (ng,), 127, dtype=torch.uint8, device="xpu")
    v_off = (d // 2 if k4 else d) + ng
    if v4:
        # every nibble class incl. subnormals (1,3,5,7 have ee==0)
        nib = (torch.arange(d, dtype=torch.int64) * 7 + head) % 16
        payload = (nib[0::2] | (nib[1::2] << 4)).to(torch.uint8)
        row[off + v_off:off + v_off + d // 2] = payload.to("xpu")
        row[off + v_off + d // 2:off + v_off + d // 2 + ng] = torch.full(
            (ng,), 126, dtype=torch.uint8, device="xpu")  # scale 0.5
    else:
        payload = (torch.arange(d, dtype=torch.int64) * 3 % 251).to(torch.uint8)
        row[off + v_off:off + v_off + d] = payload.to("xpu")
        row[off + v_off + d:off + v_off + d + ng] = torch.full(
            (ng,), 126, dtype=torch.uint8, device="xpu")


def ref_attention(cache, bt, sl, q, fmt: str, d: int) -> torch.Tensor:
    """Pure-torch dequant of the same bytes + fp32 attention. e2m1 per
    the r225 law (subnormal = m*0.5 -- NO implicit bit); e4m3 via the
    torch float8 view; scales exp2(code-127)."""
    ng = d // 32
    k4 = fmt == "mxfp4"
    v4 = fmt in ("mxfp4", "mxk8v4")
    nb, block_size, hk, slot = cache.shape
    cpu = cache.cpu()
    bt_c = bt[0].cpu().tolist()
    k_rows, v_rows = [], []
    for tok in range(sl):
        blk = bt_c[tok // block_size]
        t = tok % block_size
        for h in range(hk):
            b = cpu[blk, t, h].tolist()
            def dequant_e2m1(nib: int) -> float:
                e = (nib & 0x6) >> 1
                m = nib & 0x1
                mag = m * 0.5 if e == 0 else math.ldexp(1.0 + 0.5 * m, e - 1)
                return -mag if nib & 0x8 else mag
            def group_scales(base: int, slot_bytes_: list[int] = b) -> list[float]:
                return [math.ldexp(1.0, slot_bytes_[base + i] - 127)
                        for i in range(ng)]
            if k4:
                ks = group_scales(d // 2)
                elems = [dequant_e2m1((b[i // 2] >> (4 * (i % 2))) & 0xF)
                         for i in range(d)]
            else:
                ks = group_scales(d)
                raw = bytes(b[:d])
                elems = list(torch.tensor(list(raw), dtype=torch.uint8)
                             .view(torch.float8_e4m3fn).float().tolist())
            k_rows.append([elems[i] * ks[i // 32] for i in range(d)])
            v_off = (d // 2 if k4 else d) + ng
            if v4:
                vs = [math.ldexp(1.0, b[v_off + d // 2 + i] - 127)
                      for i in range(ng)]
                velems = [dequant_e2m1((b[v_off + i // 2] >> (4 * (i % 2))) & 0xF)
                          for i in range(d)]
            else:
                vs = [math.ldexp(1.0, b[v_off + d + i] - 127) for i in range(ng)]
                vraw = bytes(b[v_off:v_off + d])
                velems = list(torch.tensor(list(vraw), dtype=torch.uint8)
                              .view(torch.float8_e4m3fn).float().tolist())
            v_rows.append([velems[i] * vs[i // 32] for i in range(d)])
    k = torch.tensor(k_rows, dtype=torch.float32).view(sl, hk, d)
    v = torch.tensor(v_rows, dtype=torch.float32).view(sl, hk, d)
    qc = q.cpu().float()  # [1, hk, d]
    out = torch.zeros(hk, d)
    for h in range(hk):
        kh = k[:, h, :]  # [sl, d]
        vh = v[:, h, :]
        logits = (qc[0, h] @ kh.T) / math.sqrt(d)
        p = torch.softmax(logits, dim=-1)
        out[h] = p @ vh
    return out


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    num = (a - b).abs().max().item()
    den = b.abs().max().item() + 1e-9
    return num / den


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cells", default="slide64,glob128",
                    help="comma list: slide64 glob128 (per-fmt controls auto-run)")
    ap.add_argument("--band", type=float, default=0.05,
                    help="rel-err gate (structural divergence is O(1))")
    ap.add_argument("--hk", type=int, default=2)
    ap.add_argument("--window", type=int, default=1024,
                    help="windowed twin arm W (gemma slide W)")
    ap.add_argument("--out", help="optional JSON results path")
    args = ap.parse_args()

    have_xpu = torch.xpu.is_available() if hasattr(torch, "xpu") else False
    if not have_xpu:
        print("P273_NO_XPU (run inside the certified image)")
        return 2

    geometries = {
        # fmt -> (D, block_size) pairs per pool; slide D=128 page 64,
        # glob D=256 page 128 (engine two-pool geometry; Hk from the
        # mkg serve log's MXKV-native-call lines, default 2)
        "slide64": (128, 64),
        "glob128": (256, 128),
    }
    results = []
    n_fail = 0
    for geo in args.cells.split(","):
        d, bs = geometries[geo]
        for fmt in ("mxk8v4", "mxfp4", "mxfp8"):
            # sl crosses pages: 1.5 pages on slide, 1.25 on glob
            sl = bs + bs // 2 + 17
            nb = 4 * ((sl + bs - 1) // bs) + 2
            for seed in (11, 29):
                tag = f"{geo}/{fmt}/s{seed}"
                cache, bt, sl_t, q = build_cell(fmt, d, bs, args.hk, sl, nb, seed)
                # NaN-poison the arms' own buffers is not possible (the
                # kernels allocate outputs); finite-check does that job.
                a_tr = mx_decode(q, cache, bt, sl_t, 1.0 / math.sqrt(d))
                out_tr = a_tr.float().cpu()
                cache2 = cache.clone()
                bt2, sl2 = bt.clone(), sl_t.clone()
                q2 = q.clone()
                a_wh = mx_decode_native(q2, cache2, bt2, sl2, 1.0 / math.sqrt(d),
                                        int(sl_t.max()), fmt)
                out_wh = a_wh.float().cpu()
                a_ww = mx_decode_native(q.clone(), cache.clone(), bt.clone(),
                                        sl_t.clone(), 1.0 / math.sqrt(d),
                                        int(sl_t.max()), fmt,
                                        sliding_window=args.window)
                out_ww = a_ww.float().cpu()
                a_ref = ref_attention(cache, bt, int(sl), q, fmt, d)
                cells = {}
                ok = True
                for name, out in (("triton", out_tr), ("wheel", out_wh),
                                  ("wheelW", out_ww)):
                    if not torch.isfinite(out).all():
                        cells[name] = "NONFINITE"
                        ok = False
                    else:
                        cells[name] = rel_err(out[0] if out.dim() == 3 else out,
                                              a_ref)
                        if cells[name] > args.band:
                            ok = False
                cells["triton_vs_wheel"] = rel_err(
                    out_tr[0] if out_tr.dim() == 3 else out_tr,
                    out_wh[0] if out_wh.dim() == 3 else out_wh)
                if cells["triton_vs_wheel"] > args.band:
                    ok = False
                verdict = "PASS" if ok else "FAIL"
                if not ok:
                    n_fail += 1
                print(f"VORACLE {verdict} {tag} " +
                      " ".join(f"{k}={v:.4f}" if isinstance(v, float) else
                               f"{k}={v}" for k, v in cells.items()))
                results.append({"cell": tag, "ok": ok,
                                "metrics": {k: (v if isinstance(v, str) else
                                                round(v, 6))
                                            for k, v in cells.items()}})
    print(f"P273_VORACLE {'PASS' if n_fail == 0 else 'FAIL'} "
          f"cells={len(results)} fails={n_fail}")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="\n") as fh:  # p139 newline law
            json.dump({"results": results, "fails": n_fail}, fh, indent=1)
        print(f"wrote {out}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
