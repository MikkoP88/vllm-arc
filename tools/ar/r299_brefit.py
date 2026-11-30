#!/usr/bin/env python3
"""r299_brefit.py -- the fp8-continuation-override b-coefficient refit.

The r296 burst analysis fit the prefill cost P = c0 + a*ctx + b*ctx^2 over
the clean conc-n1 cold faces and found the fp8-KV lanes' quadratic at
2.69-2.92e-9 s/token^2 vs the MX-KV lanes' 1.47-1.53e-9 (the 2x headroom
finding). The r298 probe closed the mechanism (the in-kernel fp8 dtype
path of the paged-fp8 flash walk) and the r299 override replaces that walk
with the MX-proven dequant -> dense-varlen-fp16 sequence, projecting b
into the MX class.

This tool refits the same quadratic on the r299 leg's faces vs the r290 qf3
baseline faces (identical probe bytes, image, protocol, n1 t0.0 cold) and
prints the per-rung delta table plus the coefficient comparison.

Usage: python tools/ar/r299_brefit.py [r299_bank_dir]
  (default bank: results/2026-12-01-p649-r299-fp8cont; faces under out/)
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r296_burst_analysis import fit_prefill  # noqa: E402

R290 = Path("results/2026-11-30-p649-r290-conc-qwen/qf3")
RUNGS = [8192, 32768, 65536, 131072]
MX_CLASS = (1.47e-9, 1.53e-9)


def faces(d, pat):
    """Cold n1 faces as {ctx: json}, excluding the t1.0 twins."""
    out = {}
    for f in sorted(Path(d).glob(pat)):
        if "_t1.0" in f.name:
            continue
        j = json.loads(f.read_text())
        out[int(j["ctx"])] = j
    return out


def show_fit(name, fit):
    c0, a, b, rms = fit
    print("{} fit: c0={:.3f}s a={:.4e}s/token b={:.4e}s/token^2 rms={:.3f}s".format(name, c0, a, b, rms))
    return b


def main():
    bank = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/2026-12-01-p649-r299-fp8cont")
    base = faces(R290, "p139_conc_qf3_c*_n1.json")
    new = faces(bank / "out", "p139_conc_r299f_c*_n1.json")
    print("== r299 b-refit: fp8 continuation override vs r290 qf3 baseline ==")
    print("   (n1 t0.0 cold faces, same probe bytes / image / protocol)")
    rows = []
    for c in RUNGS:
        if c not in base or c not in new:
            print("ctx={:6d}  MISSING (base={} new={})".format(c, c in base, c in new))
            continue
        bt = float(base[c]["ttft_mean_s"])
        nt = float(new[c]["ttft_mean_s"])
        delta = (nt - bt) / bt * 100.0
        rows.append((c, bt, nt))
        print(
            "ctx={:6d}  base={:7.2f}s  r299={:7.2f}s  delta={:+.1f}%  n_ok={}  mx_class_ref=72-80s@128K".format(
                c, bt, nt, delta, new[c].get("n_ok")
            )
        )
    if len(rows) < 3:
        print("FIT_INSUFFICIENT ({} points, need >=3)".format(len(rows)))
        return
    fb = fit_prefill([(c, t) for c, t, _ in rows])
    fn = fit_prefill([(c, n) for c, _, n in rows])
    if fb is None or fn is None:
        print("FIT_FAILED (singular Gram matrix)")
        return
    bb = show_fit("base", fb)
    bn = show_fit("r299", fn)
    ratio = bn / bb
    in_class = MX_CLASS[0] <= bn <= MX_CLASS[1]
    print("b ratio (r299/base) = {:.3f}  (target ~0.5x: the r298 1.9x flash-stage cut)".format(ratio))
    print(
        "r299 b = {:.4e} vs MX class {:.2f}-{:.2f}e-9 -> {} ".format(
            bn, MX_CLASS[0] * 1e9, MX_CLASS[1] * 1e9, "IN MX CLASS" if in_class else "NOT in MX class"
        )
    )
    print("BREFIT_DONE points={} b_base={:.4e} b_r299={:.4e} ratio={:.3f}".format(len(rows), bb, bn, ratio))


if __name__ == "__main__":
    main()
