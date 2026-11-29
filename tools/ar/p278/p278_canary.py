#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""p278_canary.py -- P6.47 r278: offline floor-oracle for the windowed-
Triton reroute, inside the cert30 image against the r278 OVERLAY bytes
(ARGV[1] = the overlay dir; the runner mounts it and banks md5
provenance). No serve, no W14 -- runs BEFORE the quiesce; a FAIL aborts
the leg with the rig untouched.

WHAT IT PROVES: the r278 window floor is exactly flash's window law
(keys [seq_len-W, seq_len) attend -- window_size=(W-1,0), the preout
oracle's mask) on ALL THREE kernels the engine's windowed branch can
reach (v2 split, v3 gqa, v1 solo), and the WINDOW=0 path is the
certified bytes' semantics. The native lane is NOT tested here -- it
is the lane being replaced (its nan birth is the r277 bank's finding).

Reference law: fp64 attention over decode_kv-dequantized pool bytes
(mx_quant.decode_kv is the byte-layout ground truth; the kernel
NUMERICS -- score/softmax/PV -- are under test, the layout is
certified since r267/r273). Gates: the r198 face law -- finite
everywhere, d <= 2e-3 AND cos >= 0.99999 vs the fp64 reference; the
identity face (W >= seq_len vs WINDOW=0) asserts exact-or-1e-7.

FACES (both cells: slide D=256 p64 Hk=8 mxk8v4 -- the r277 bank's
windowed geometry; glob D=512 p128 Hk=2 mxk8v4 -- the page-128 floor
interplay):
  base    no window, sl=2048 -- the reference-law sanity + the
          WINDOW=0-is-certified regression guard
  wide    W=1024 < sl=2048 -- THE floor face (keys 1024..2047)
  ident   W=8192 >= sl=2048 vs base's output -- floor-inactive
  mixed   per-row floors: sls [1, 512, 1024, 1500], W=1024
  edge    sls [1024, 1025, 1], W=1024 -- the W boundary, W+1, singleton
  v3lane  decoder=v3 on wide + mixed (the gqa kernel)
  v1lane  decoder=v1 on wide (the solo kernel)
  expand  stride-0 shared block-table view (the synth-path reroute's
          r262 stride law) == the materialized result
"""
from __future__ import annotations

import hashlib
import importlib
import json
import sys
import types

import torch

D_TOL = 2e-3
COS_TOL = 0.99999
IDENT_TOL = 1e-7
SCALE = None  # per-cell 1/sqrt(d)

CELLS = [
    {"name": "slide", "d": 256, "page": 64, "hk": 8, "hq": 16,
     "fmt": "mxk8v4", "w": 1024},
    {"name": "glob", "d": 512, "page": 128, "hk": 2, "hq": 16,
     "fmt": "mxk8v4", "w": 1024},
]


def load_overlay(ovdir: str):
    pkg = types.ModuleType("mx_kv")
    pkg.__path__ = [str(ovdir)]
    sys.modules["mx_kv"] = pkg
    tmd = importlib.import_module("mx_kv.triton_mx_decode")
    mq = importlib.import_module("mx_kv.mx_quant")
    tri_p = tmd.__file__
    with open(tri_p, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    return tmd, mq, md5


def build_pool(mq, cell, sls, dev, seed=1234):
    """Random K/V -> MX-quantized paged pool + per-row block tables.

    Returns (cache uint8 [num_blocks, page, Hk, slot_w], bt int32
    [B, nb], K/V float32 [B, T, Hk, D] -- the dequantized reference).
    Row b owns a disjoint block-id slice -- no cross-row collisions.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    d, page, hk = cell["d"], cell["page"], cell["hk"]
    n_groups = d // 32
    t_max = max(sls)
    b = len(sls)
    nb = (t_max + page - 1) // page
    num_blocks = b * nb + 8
    kf = torch.randn(b, t_max, hk, d, generator=g).to(dev) * 0.5
    vf = torch.randn(b, t_max, hk, d, generator=g).to(dev) * 0.5
    kf = kf.cpu()
    vf = vf.cpu()
    kq, kcode = mq.encode_mxfp8(kf)
    vbytes, vcode = mq.encode_mxfp4(vf)
    slot = torch.cat(
        [kq.to(torch.uint8), kcode.to(torch.uint8),
         vbytes.to(torch.uint8), vcode.to(torch.uint8)],
        dim=-1,
    )  # [B, T, Hk, slot_w] -- mx_layout: [K payload | K codes | V | Vc]
    cache = torch.zeros(
        num_blocks, page, hk, slot.shape[-1], dtype=torch.uint8
    )
    bt = torch.zeros(b, nb, dtype=torch.int32)
    for r in range(b):
        bt[r] = torch.arange(r * nb, (r + 1) * nb, dtype=torch.int32)
    bt_dev = bt.to(dev)
    for r in range(b):
        # CPU-uniform scatter (r267's .long() indexing law): mixing a
        # CPU cache with xpu index tensors raised at the first rig run
        # -- the pool bytes move to the device ONCE, at the return.
        t_idx = torch.arange(t_max)
        blk = bt[r][t_idx // page].long()
        pos = (t_idx % page).long()
        cache[blk, pos] = slot[r]
    # dequantized reference over the FULL pool rows (before windowing);
    # RAW BYTES + contiguous, the r267 ground-truth law -- decode_kv
    # does the fp8/e2m1 views itself, a .float() here hands it float32
    # payload and the internal view crashes.
    kb = slot[..., : d + n_groups].contiguous()
    vb = slot[..., d + n_groups:].contiguous()
    kref, vref = mq.decode_kv(kb, vb, cell["fmt"], d)
    return cache.to(dev), bt_dev, kref.to(dev), vref.to(dev)


def ref_attn(kref, vref, q, sls, w, scale):
    """fp64 windowed decode reference. out[b,h] = softmax(q.k*scale over
    keys in [max(0,sl-W), sl)) . v"""
    bsz, hq, d = q.shape
    hk = kref.shape[2]
    n_rep = hq // hk
    out = torch.zeros_like(q)
    hk_idx = torch.arange(hq, device=q.device) // n_rep
    for r, sl in enumerate(sls):
        floor = max(0, sl - w) if w else 0
        k = kref[r, floor:sl].double()  # [T, Hk, D]
        v = vref[r, floor:sl].double()
        kq_ = k[:, hk_idx]  # [T, Hq, D]
        vv_ = v[:, hk_idx]
        s = torch.einsum("hd,thd->ht", q[r].double(), kq_) * scale
        p = torch.softmax(s, dim=-1)
        out[r] = torch.einsum("ht,thd->hd", p, vv_).float()
    return out


def check(name, out, ref):
    d = float((out.float() - ref.float()).abs().max())
    a = out.float().flatten()
    bb = ref.float().flatten()
    cos = float(
        torch.dot(a, bb)
        / (a.norm() * bb.norm() + 1e-30)
    )
    finite = bool(torch.isfinite(out.float()).all())
    ok = finite and d <= D_TOL and cos >= COS_TOL
    print(f"[p278] {name}: {'ok' if ok else 'FAIL'} d={d:.3e} cos={cos:.8f} "
          f"finite={finite}")
    return ok, d, cos


def ident_check(name, out, ref):
    d = float((out.float() - ref.float()).abs().max())
    ok = d <= IDENT_TOL
    print(f"[p278] {name}: {'ok' if ok else 'FAIL'} d={d:.3e} (identity)")
    return ok, d, 1.0


def main(ovdir: str, outdir: str) -> int:
    tmd, mq, tri_md5 = load_overlay(ovdir)
    dev = torch.device("xpu")
    print(f"[p278] overlay triton_md5={tri_md5} device={dev}")
    results = {}
    n_ok = 0
    n_fail = 0
    for cell in CELLS:
        scale = 1.0 / (cell["d"] ** 0.5)
        w = cell["w"]
        sls_mixed = [1, 512, 1024, 1500]
        pools = {
            "wide": build_pool(mq, cell, [2048], dev, seed=11),
            "mixed": build_pool(mq, cell, sls_mixed, dev, seed=22),
            "edge": build_pool(mq, cell, [1024, 1025, 1], dev, seed=33),
        }
        for tag, sls in (("wide", [2048]), ("mixed", sls_mixed),
                         ("edge", [1024, 1025, 1])):
            cache, bt, kref, vref = pools[tag]
            g = torch.Generator(device="cpu").manual_seed(44)
            q = (torch.randn(len(sls), cell["hq"], cell["d"],
                             generator=g).to(dev) * 0.5)
            ref = ref_attn(kref, vref, q, sls, w, scale)
            ref0 = ref_attn(kref, vref, q, sls, 0, scale)
            base = tmd.mx_decode(
                q, cache, bt,
                torch.tensor(sls, dtype=torch.int32, device=dev), scale,
            )
            ok, d, cos = check(f"{cell['name']}.base", base, ref0)
            n_ok += ok
            n_fail += not ok
            results[f"{cell['name']}.base"] = dict(d=d, cos=cos, ok=ok)
            win = tmd.mx_decode(
                q, cache, bt,
                torch.tensor(sls, dtype=torch.int32, device=dev), scale,
                sliding_window=w,
            )
            ok, d, cos = check(f"{cell['name']}.{tag}", win, ref)
            n_ok += ok
            n_fail += not ok
            results[f"{cell['name']}.{tag}"] = dict(d=d, cos=cos, ok=ok)
            if tag == "wide":
                idn = tmd.mx_decode(
                    q, cache, bt,
                    torch.tensor(sls, dtype=torch.int32, device=dev),
                    scale, sliding_window=8192,
                )
                ok, d, _ = ident_check(f"{cell['name']}.ident", idn, base)
                n_ok += ok
                n_fail += not ok
                results[f"{cell['name']}.ident"] = dict(d=d, ok=ok)
                for dec in ("v3", "v1"):
                    lane = tmd.mx_decode(
                        q, cache, bt,
                        torch.tensor(sls, dtype=torch.int32, device=dev),
                        scale, sliding_window=w, decoder=dec,
                    )
                    ok, d, cos = check(f"{cell['name']}.{dec}lane", lane,
                                       ref)
                    n_ok += ok
                    n_fail += not ok
                    results[f"{cell['name']}.{dec}lane"] = dict(
                        d=d, cos=cos, ok=ok
                    )
        # mixed lanes for v3 (per-row floors on the gqa kernel)
        cache, bt, kref, vref = pools["mixed"]
        q = (torch.randn(len(sls_mixed), cell["hq"], cell["d"],
                         generator=g).to(dev) * 0.5)
        ref = ref_attn(kref, vref, q, sls_mixed, w, scale)
        lane = tmd.mx_decode(
            q, cache, bt,
            torch.tensor(sls_mixed, dtype=torch.int32, device=dev),
            scale, sliding_window=w, decoder="v3",
        )
        ok, d, cos = check(f"{cell['name']}.mixedv3", lane, ref)
        n_ok += ok
        n_fail += not ok
        results[f"{cell['name']}.mixedv3"] = dict(d=d, cos=cos, ok=ok)
        # expand-view shared block table (the synth-path stride law):
        # row 0's block row, stride-0 expanded to B rows, vs its own
        # MATERIALIZED copy. The kernel must honor the stride (every
        # row reads the shared row) -- never pitch-address (rows 1+
        # would walk past the [1, nb] tensor). The identity between
        # the two launch forms discriminates exactly that.
        cache, bt, kref, vref = pools["mixed"]
        q = (torch.randn(len(sls_mixed), cell["hq"], cell["d"],
                         generator=g).to(dev) * 0.5)
        sl_t = torch.tensor(sls_mixed, dtype=torch.int32, device=dev)
        one = bt[:1]
        exp = tmd.mx_decode(
            q, cache, one.expand(len(sls_mixed), -1), sl_t, scale,
            sliding_window=w,
        )
        expm = tmd.mx_decode(
            q, cache, one.expand(len(sls_mixed), -1).contiguous(), sl_t,
            scale, sliding_window=w,
        )
        ok, d, _ = ident_check(f"{cell['name']}.expand", exp, expm)
        n_ok += ok
        n_fail += not ok
        results[f"{cell['name']}.expand"] = dict(d=d, ok=ok)

    verdict = dict(
        triton_md5=tri_md5, n_ok=n_ok, n_fail=n_fail,
        tol=dict(d=D_TOL, cos=COS_TOL, ident=IDENT_TOL), faces=results,
    )
    with open(f"{outdir}/p278_canary.json", "w", newline="\n") as f:
        json.dump(verdict, f, indent=1)
        f.write("\n")
    if n_fail:
        print(f"P278_CANARY_FAIL n_fail={n_fail}")
        return 1
    print(f"P278_CANARY_OK n_faces={n_ok}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: p278_canary.py <overlay-dir> <out-dir>")
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
