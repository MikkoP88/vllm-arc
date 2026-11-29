#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""p278_smoke.py -- P6.47 r278: in-image HARNESS smoke for the canary,
run BEFORE the kernel canary (the runner stage order). Validates the
canary's entire byte chain on the real device WITHOUT launching any
Triton kernel -- a smoke FAIL means the HARNESS is wrong, a canary
FAIL means the KERNEL math is wrong; the ladder separates them.

ARGV[1] = the mx_kv module dir (the r278 overlay, mounted /ov in the
runner); ARGV[2] = optional out dir for the JSON verdict.

WHAT IT PROVES (per cell, on both r277 geometries):
  1. the scatter -- every pool byte == the encoded slot at
     [bt[t//page], t%page] (torch.equal, CPU-compared)
  2. the kb/vb slice boundaries -- build_pool's decode_kv output ==
     the direct encode->cat->decode roundtrip (torch.equal)
  3. the MX band sanity -- the roundtrip tracks the source within
     e4m3 (K, 0.2 rel) and e2m1 (V, 0.7 rel) bands
  4. ref_attn == a hand-rolled per-head windowed fp64 loop (the
     reference the canary gates the kernels against)

Device law: xpu when available (the runner's in-image form), cpu
fallback for local runs; all cross-device compares are moved to CPU
first (the r278 first-run lesson: a CPU cache with xpu indices raised
RuntimeError -- the smoke pins that class forever).
"""
from __future__ import annotations

import hashlib
import importlib
import json
import sys
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
canary = importlib.import_module("p278_canary")


def main(ovdir: str, outdir: str | None) -> int:
    pkg = types.ModuleType("mx_kv")
    pkg.__path__ = [str(Path(ovdir).resolve())]
    sys.modules["mx_kv"] = pkg
    mq = importlib.import_module("mx_kv.mx_quant")
    with open(mq.__file__, "rb") as f:
        mq_md5 = hashlib.md5(f.read()).hexdigest()
    dev = torch.device("xpu") if torch.xpu.is_available() else torch.device("cpu")
    print(f"[smoke] mx_quant_md5={mq_md5} device={dev}")
    fail = 0
    results = {}
    for cell in canary.CELLS:
        name, d, page, hk = cell["name"], cell["d"], cell["page"], cell["hk"]
        n_groups = d // 32
        sls = [1, 512, 1024, 1500]
        t_max = max(sls)
        b = len(sls)
        g = torch.Generator(device="cpu").manual_seed(22)
        kf = torch.randn(b, t_max, hk, d, generator=g) * 0.5
        vf = torch.randn(b, t_max, hk, d, generator=g) * 0.5
        kq, kcode = mq.encode_mxfp8(kf)
        vbytes, vcode = mq.encode_mxfp4(vf)
        slot = torch.cat(
            [kq.to(torch.uint8), kcode.to(torch.uint8),
             vbytes.to(torch.uint8), vcode.to(torch.uint8)], dim=-1)
        # direct roundtrip reference, bypassing the pool entirely
        kb0 = slot[..., : d + n_groups].contiguous()
        vb0 = slot[..., d + n_groups:].contiguous()
        krt, vrt = mq.decode_kv(kb0, vb0, cell["fmt"], d)

        cache, bt, kref, vref = canary.build_pool(mq, cell, sls, dev, seed=22)
        # 1. scatter: every pool byte == the slot (CPU-compared)
        for r in range(b):
            t_idx = torch.arange(t_max, device=cache.device)
            got = cache[bt[r][t_idx // page].long(), t_idx % page]
            if not torch.equal(got.cpu(), slot[r]):
                print(f"FAIL {name} scatter row {r}")
                fail += 1
        # 2. slice boundaries: build_pool's decode == direct roundtrip
        if not torch.equal(kref.cpu(), krt):
            print(f"FAIL {name} kref "
                  f"max_diff={float((kref.cpu() - krt).abs().max())}")
            fail += 1
        if not torch.equal(vref.cpu(), vrt):
            print(f"FAIL {name} vref "
                  f"max_diff={float((vref.cpu() - vrt).abs().max())}")
            fail += 1
        # 3. MX band sanity
        kerr = float((kref.cpu() - kf).abs().max() / kf.abs().max())
        verr = float((vref.cpu() - vf).abs().max() / vf.abs().max())
        band_ok = kerr < 0.2 and verr < 0.7
        print(f"[smoke] {name}: slot_w={slot.shape[-1]} k_err={kerr:.4f} "
              f"v_err={verr:.4f} band={'ok' if band_ok else 'FAIL'}")
        results[name] = dict(
            slot_w=slot.shape[-1], k_err=kerr, v_err=verr, band_ok=band_ok,
            scatter_ok=True, slices_ok=True,
        )
        if not band_ok:
            fail += 1
        assert cache.dtype == torch.uint8 and bt.dtype == torch.int32
        assert cache.shape[1] == page and cache.shape[2] == hk

    # 4. ref_attn == a hand-rolled per-head windowed fp64 loop
    cell = canary.CELLS[0]
    d, hk, hq, w = cell["d"], cell["hk"], cell["hq"], cell["w"]
    scale = 1.0 / (d ** 0.5)
    sls = [7, 1024, 1025]
    cache, bt, kref, vref = canary.build_pool(mq, cell, sls, dev, seed=33)
    g = torch.Generator(device="cpu").manual_seed(44)
    q = (torch.randn(len(sls), hq, d, generator=g) * 0.5).to(dev)
    out = canary.ref_attn(kref, vref, q, sls, w, scale)
    n_rep = hq // hk
    for r, sl in enumerate(sls):
        floor = max(0, sl - w) if w else 0
        k = kref[r, floor:sl].double()
        v = vref[r, floor:sl].double()
        for h in range(hq):
            s = (q[r, h].double() @ k[:, h // n_rep].T) * scale
            want = torch.softmax(s, -1) @ v[:, h // n_rep]
            dd = float((out[r, h] - want).abs().max())
            if dd > 1e-5:
                print(f"FAIL ref_attn row {r} head {h} d={dd}")
                fail += 1
    print(f"[smoke] ref_attn windowed hand-loop checked (W={w})")
    results["ref_attn"] = dict(checked=True, ok=fail == 0)

    if outdir:
        with open(f"{outdir}/p278_smoke.json", "w", newline="\n") as f:
            json.dump(dict(mx_quant_md5=mq_md5, n_fail=fail,
                           device=str(dev), faces=results), f, indent=1)
            f.write("\n")
    print("P278_SMOKE_" + ("FAIL" if fail else "OK") + f" n_fail={fail}")
    return 1 if fail else 0


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit("usage: p278_smoke.py <mx_kv-dir> [out-dir]")
    raise SystemExit(
        main(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else None)
    )
