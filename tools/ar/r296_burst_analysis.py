#!/usr/bin/env python3
"""r296 — the burst-queue + prefill-cost analysis over the cert31 banks.

Zero-rig improvement-loop leg (the always-loop directive): quantify the
TTFT-under-burst bottleneck from the banked faces before any lever is
picked.  Reads only banked JSON; shares no code with the p139 generator.

Banks (cert31, the reports-completion law's owners):
  results/2026-11-29-p649-r287-complete/   solo gold cold + warm twins
  results/2026-11-30-p649-r290-conc-qwen/  qwen conc grids
  results/2026-11-30-p649-r288-conc-gemma/  gemma conc grids

Three laws computed per lane family:

  1. SERIAL-QUEUE LAW.  If the engine serves the barrier burst's prefills
     strictly one-at-a-time (FIFO), request k's TTFT is k*P with P the solo
     cold prefill time, so ttft_mean(n) = P*(n+1)/2 and ttft_max(n) = n*P.
     Ratio ~1.0 means the ramp is exactly serial: no overlap pathology and
     no overlap credit -- TTFT-under-burst IS prefill throughput.
     Ratio > 1 means something serializes worse than the prefill work
     itself (a scheduler defect worth a leg); < 0.9 means real overlap.

  2. PREFILL SCALING LAW.  P(ctx) fit to c0 + a*ctx + b*ctx^2 (least
     squares over the rungs): the GEMM-linear term, the attention-
     quadratic term, and the per-boot overhead.  The 128K split says
     whether long-context prefill is GEMM-bound (weights lane floor) or
     attention-bound (a kernel lane).  Client-observed times include the
     chunk drain + decode-transition tail (METHODOLOGY) -- the split is a
     shape, not an engine-side FLOP audit.

  3. DECODE-UNDER-LOAD LAW.  per_user_mean_tps(n) vs the same context's
     solo decode speed (600 / (total_s - ttft_s), the per-user spec): the
     interference fraction at each n.  Separates the ramp ITL artifact
     (ramp-interleaved ITL law) from a real decode deficit.
"""

import json
import math
import sys
from pathlib import Path

R287 = Path("results/2026-11-29-p649-r287-complete")
R290 = Path("results/2026-11-30-p649-r290-conc-qwen")
R288 = Path("results/2026-11-30-p649-r288-conc-gemma")
RUNGS = [1024, 8192, 32768, 65536, 131072]


def solo_faces(bank, cell):
    """Cold solo faces per ctx from the r287 bank (t0.0, not warm)."""
    out = {}
    d = bank / cell
    if not d.is_dir():
        return out
    for f in d.glob("p138_face_*_t0.0.json"):
        j = json.loads(f.read_text())
        out[int(j["ctx"])] = j
    return out


def conc_faces(bank, cell):
    """t0.0 conc faces as {(ctx, n): json}."""
    out = {}
    d = bank / cell
    if not d.is_dir():
        return out
    for f in d.glob("p139_conc_*_n[0-9]*.json"):
        if "_t1.0" in f.name:
            continue
        j = json.loads(f.read_text())
        out[(int(j["ctx"]), int(j["conc"]))] = j
    return out


def solo_tps(face):
    """Per-user decode speed from a solo face (600 / decode window)."""
    return 600.0 / (face["total_s"] - face["ttft_s"])


def fit_prefill(pts):
    """Least-squares fit P = c0 + a*ctx + b*ctx^2 over (ctx, P) points.

    Normal equations on the 3x3 Gram matrix; returns (c0, a, b, resid).
    """
    n_p = len(pts)
    A = [[1.0, c, float(c) * c] for c, _ in pts]
    y = [p for _, p in pts]
    G = [[0.0] * 3 for _ in range(3)]
    for row in A:
        for i in range(3):
            for k in range(3):
                G[i][k] += row[i] * row[k]
    b = [sum(A[r][i] * y[r] for r in range(n_p)) for i in range(3)]
    # Gaussian elimination (3x3, tiny)
    M = [G[i][:] + [b[i]] for i in range(3)]
    for i in range(3):
        piv = max(range(i, 3), key=lambda r: abs(M[r][i]))
        if abs(M[piv][i]) < 1e-12:
            return None
        M[i], M[piv] = M[piv], M[i]
        for r in range(i + 1, 3):
            f = M[r][i] / M[i][i]
            for k in range(i, 4):
                M[r][k] -= f * M[i][k]
    x = [0.0] * 3
    for i in (2, 1, 0):
        s = M[i][3] - sum(M[i][k] * x[k] for k in range(i + 1, 3))
        x[i] = s / M[i][i]
    resid = 0.0
    for r in range(n_p):
        pred = x[0] + x[1] * pts[r][0] + x[2] * float(pts[r][0]) * pts[r][0]
        resid += (pts[r][1] - pred) ** 2
    return x[0], x[1], x[2], math.sqrt(resid / n_p)


def lane_report(name, sbank, cbank, cell, lines):
    solos = solo_faces(sbank, cell)
    concs = conc_faces(cbank, cell)
    if not solos or not concs:
        lines.append("{}: no faces in banks, skipped".format(name))
        return
    lines.append("")
    lines.append("=== {} ===".format(name))

    # -- Law 2: prefill scaling --------------------------------------------
    pts = sorted(solos.items())
    lines.append("prefill scaling (solo cold P = ttft_s, client-observed):")
    for ctx, j in pts:
        lines.append(
            "  ctx={:6d}  P={:7.2f} s   {:8.0f} tok/s   solo decode {:6.1f} tok/s".format(
                ctx, j["ttft_s"], ctx / j["ttft_s"], solo_tps(j)
            )
        )
    # The solo 1K faces carry boot-first-gen warmup in TTFT (the conc cells
    # warm before their faces: conc n1 at 1K is 0.2-0.7 s vs the solo 8-16 s
    # on the same lane) -- the SCALING fit uses the conc n1 P, the clean
    # post-warmup prefill measurement at every rung, same boot per cell.
    cpts = sorted(
        (ctx, j["ttft_mean_s"]) for (ctx, n), j in concs.items() if n == 1
    )
    lines.append(
        "prefill scaling fit over the conc n1 P (post-warmup, same boot):"
    )
    fit = fit_prefill(cpts)
    if fit and len(cpts) >= 3:
        c0, a, b, resid = fit
        lines.append(
            "  fit P = {:.3f} + {:.3e}*ctx + {:.3e}*ctx^2  (rms {:.2f} s)".format(
                c0, a, b, resid
            )
        )
        for ctx, _ in cpts:
            lin = a * ctx
            quad = b * float(ctx) * ctx
            tot = c0 + lin + quad
            if tot > 0:
                lines.append(
                    "  ctx={:6d}  P={:7.2f} s  quad share {:5.1f}%  lin {:5.1f}%"
                    "  c0 {:4.1f}%  ({:8.0f} tok/s)".format(
                        ctx,
                        tot,
                        100 * quad / tot,
                        100 * lin / tot,
                        100 * c0 / tot,
                        ctx / tot,
                    )
                )

    # -- Law 1: serial-queue ------------------------------------------------
    lines.append("serial-queue law (P from the conc n1 face, same boot):")
    for ctx in RUNGS:
        n1 = concs.get((ctx, 1))
        if n1 is None:
            continue
        P = n1["ttft_mean_s"]
        row = []
        for n in (2, 3, 4, 8):
            j = concs.get((ctx, n))
            if j is None:
                continue
            pm = P * (n + 1) / 2.0
            px = P * n
            row.append(
                "n{}: mean {:.1f}/{:.1f}={:.2f} max {:.1f}/{:.1f}={:.2f}".format(
                    n,
                    j["ttft_mean_s"],
                    pm,
                    j["ttft_mean_s"] / pm,
                    j["ttft_max_s"],
                    px,
                    j["ttft_max_s"] / px,
                )
            )
        if row:
            lines.append(
                "  ctx={:6d} P={:.2f} s  {}".format(ctx, P, "  ".join(row))
            )

    # -- Law 3: decode under load -------------------------------------------
    lines.append("decode-under-load (per_user_mean_tps(n) vs solo decode):")
    for ctx in RUNGS:
        s = solos.get(ctx)
        if s is None:
            continue
        st = solo_tps(s)
        row = []
        for n in (1, 2, 3, 4, 8):
            j = concs.get((ctx, n))
            if j is None:
                continue
            row.append(
                "n{}: {:.1f} tok/s ({:.0f}%)".format(
                    n, j["per_user_mean_tps"], 100 * j["per_user_mean_tps"] / st
                )
            )
        if row:
            lines.append(
                "  ctx={:6d}  solo {:.1f}  {}".format(
                    ctx, st, "  ".join(row)
                )
            )


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    lines = [
        "r296 burst-queue + prefill-cost analysis (cert31 banks, zero rig)",
        "P = client-observed solo cold TTFT; serial-queue prediction:",
        "ttft_mean(n)=P*(n+1)/2, ttft_max(n)=n*P  (FIFO one-at-a-time)",
    ]
    qwen = [("qf3", R287, R290, "qf3"), ("qf0", R287, R290, "qf0"),
            ("q43", R287, R290, "q43"), ("q40", R287, R290, "q40"),
            ("q83", R287, R290, "q83"), ("q80", R287, R290, "q80"),
            ("kvm4", R287, R290, "kvm4"), ("kvm8", R287, R290, "kvm8"),
            ("kvmk", R287, R290, "kvmk")]
    for name, sb, cb, cell in qwen:
        lane_report("qwen {}".format(name), sb, cb, cell, lines)
    gemma = [("gf8", "gf8"), ("gf8x64", "gf8x64"), ("gm4", "gm4"),
             ("gm4x", "gm4x"), ("gm8", "gm8"), ("gm8x64", "gm8x64"),
             ("gkv_m4", "gkv_m4"), ("gkv_m8", "gkv_m8"),
             ("gkv_mk", "gkv_mk")]
    for name, cell in gemma:
        lane_report("gemma {}".format(name), R287, R288, cell, lines)
    text = "\n".join(lines) + "\n"
    if out:
        out.write_text(text, encoding="utf-8", newline="\n")
        print("wrote {} ({})".format(out, len(lines)))
    else:
        print(text)


if __name__ == "__main__":
    main()
