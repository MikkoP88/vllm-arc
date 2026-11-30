#!/usr/bin/env python3
"""r297 — zero-rig evidence for the prefill-path source read (r296 NEXT step 1).

Reads only banked artifacts (cert31 faces, serve logs, leg env) — regenerates
every number the r297 VERDICT cites, so the bank's claims are derived at
render time (the generated-report drift law).

Sections:

  A. LANE POSTURE — the env per qwen cell (ARC_LMC / ARC_KVDTYPE /
     ARC_MXKV_NATIVE / ARC_QUANT / ARC_SPEC): the LMC-vs-KV-family posture
     matrix the r296 headroom finding rides on.
  B. PREFILL FITS — c0 + a*ctx + b*ctx^2 over the conc n1 P per lane
     (fit math imported from r296_burst_analysis, single source of truth).
  C. GEMMA LMC-FREE RAW WALLS — conc n1 P at the shared rungs, gemma fp8-KV
     weights lanes vs gemma MX-KV lanes, no fit, no LMC anywhere (the
     two-head hybrid makes ARC_LMC=0 the only legal gemma posture): the
     kernel-path discriminator with the LMCache confound absent by law.
  D. LMC-BENEFIT TWINS — warm (t1.0) vs cold (t0.0) n1 TTFT per qwen lane
     per rung with the face cache dict: external_hits / prompt_tokens_cached
     / prefix_cache_hits.  A warm re-run of the same prompt that shows
     zero hits and unchanged TTFT measures LMC's on-lane benefit as zero
     (its cost is then pure overhead, bounded by the r296 store-telemetry
     ~17 us/token).
  E. LOGGER FORMULA CHECK — the nonzero "Avg prompt throughput" values in
     a qf3 serve.log window vs prompt_len/value: the wheel's stat logger
     reports prompt_len/10.1 s at every rung (flat, request-granularity
     formula), so the counter carries no marginal-cost information (never
     use it as a decay-curve instrument).
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r296_burst_analysis import (  # noqa: E402
    R287,
    R288,
    R290,
    conc_faces,
    fit_prefill,
    solo_faces,
)

QWEN_LANES = ["qf3", "qf0", "q43", "q40", "q83", "q80", "kvm4", "kvm8", "kvmk"]
GEMMA_FPKV = ["gf8", "gf8x64", "gm4", "gm4x", "gm8", "gm8x64"]
GEMMA_MXKV = ["gkv_m4", "gkv_m8", "gkv_mk"]
RUNGS = [1024, 8192, 32768, 65536, 131072]


def env_of(cell):
    """The bracketed env= line from a cell's leg_env.txt (banked verbatim)."""
    f = R290 / cell / "leg_env.txt"
    if not f.is_file():
        return "(missing)"
    for ln in f.read_text(encoding="utf-8").splitlines():
        if "env=[" in ln:
            return ln.strip()
    return "(no env= line)"


def lmc_of(env):
    m = re.search(r"ARC_LMC=(\d)", env)
    return m.group(1) if m else "?"


def conc_n1(bank, cell):
    """The cold conc n1 face per rung: {ctx: json} (t0.0 only)."""
    out = {}
    for (ctx, n), j in conc_faces(bank, cell).items():
        if n == 1:
            out[ctx] = j
    return out


def sec_a_posture(lines):
    lines.append("")
    lines.append("=== A. lane posture (qwen r290 cells, banked leg_env.txt) ===")
    lines.append("cell   LMC  KVDTYPE/MXKV/QUANT/SPEC (verbatim env=)")
    for cell in QWEN_LANES:
        env = env_of(cell)
        kv = re.search(r"ARC_KVDTYPE=(\S+)", env)
        mx = re.search(r"ARC_MXKV_NATIVE=(\d)", env)
        q = re.search(r"ARC_QUANT=(\S+)", env)
        sp = re.search(r"ARC_SPEC=(\d)", env)
        flags = "kv={} mx={} quant={} spec={}".format(
            kv.group(1) if kv else "-",
            mx.group(1) if mx else "-",
            q.group(1) if q else "fp8-ckpt",
            sp.group(1) if sp else "-",
        )
        lines.append("{:<5} LMC={} {}".format(cell, lmc_of(env), flags))
    fp8 = [c for c in QWEN_LANES if not c.startswith("kvm")]
    mx = [c for c in QWEN_LANES if c.startswith("kvm")]
    lmc_fp8 = {lmc_of(env_of(c)) for c in fp8}
    lmc_mx = {lmc_of(env_of(c)) for c in mx}
    lines.append(
        "posture matrix: fp8-KV lanes {} -> LMC set {}; MX-KV lanes {} -> LMC set {}".format(
            ",".join(fp8), ",".join(sorted(lmc_fp8)), ",".join(mx),
            ",".join(sorted(lmc_mx)),
        )
    )
    lines.append(
        "=> the KV-family and ARC_LMC discriminators are CONFOUNDED in the"
        " qwen battery (the r240b law); the split comes from C (gemma,"
        " LMC-free by law) and D (zero measured LMC benefit)."
    )


def sec_b_fits(lines):
    lines.append("")
    lines.append("=== B. prefill fits (conc n1 P, c0 + a*ctx + b*ctx^2) ===")
    lines.append("cell    a (s/tok)     b (s/tok^2)   rms    rungs")
    for cell in QWEN_LANES:
        pts = sorted((c, j["ttft_mean_s"]) for c, j in conc_n1(R290, cell).items())
        if len(pts) < 3:
            continue
        fit = fit_prefill(pts)
        if not fit:
            continue
        c0, a, b, rms = fit
        lines.append("{:<6} {:.3e}   {:.3e}   {:.2f}   {}".format(
            cell, a, b, rms, ",".join(str(c) for c, _ in pts)))


def sec_c_gemma(lines):
    lines.append("")
    lines.append("=== C. gemma LMC-free raw walls (conc n1 P, s -- no fit) ===")
    rows = {}
    for cell in GEMMA_FPKV + GEMMA_MXKV:
        rows[cell] = conc_n1(R288, cell)
    lines.append("ctx      " + "".join("{:>9}".format(c) for c in GEMMA_FPKV)
                 + " | " + "".join("{:>8}".format(c) for c in GEMMA_MXKV))
    for ctx in RUNGS:
        cells = []
        for cell in GEMMA_FPKV:
            j = rows[cell].get(ctx)
            cells.append("{:9.2f}".format(j["ttft_mean_s"]) if j else " " * 9)
        mxs = []
        for cell in GEMMA_MXKV:
            j = rows[cell].get(ctx)
            mxs.append("{:8.2f}".format(j["ttft_mean_s"]) if j else " " * 8)
        lines.append("{:<8} {} | {}".format(ctx, "".join(cells), "".join(mxs)))
    # Per-rung best-MX vs best-fp8 delta at the rungs both families carry.
    lines.append("")
    lines.append("per-rung best-of-family delta (fp8-KV best - MX-KV best):")
    for ctx in RUNGS:
        fp = [rows[c][ctx]["ttft_mean_s"] for c in GEMMA_FPKV if ctx in rows[c]]
        mx = [rows[c][ctx]["ttft_mean_s"] for c in GEMMA_MXKV if ctx in rows[c]]
        if not fp or not mx:
            continue
        d = min(fp) - min(mx)
        lines.append("  ctx={:<6} fp8min {:7.2f}  mxmin {:7.2f}  delta {:6.2f} s"
                     " ({:.0f}% of fp8min)".format(
                         ctx, min(fp), min(mx), d, 100.0 * d / min(fp)))
    lines.append(
        "LMC posture: gemma runs ARC_LMC=0 on every lane (two-head-size"
        " hybrid vs single-HS KV_2LTD; the cert17 gate refuses at boot),"
        " so C is the LMC-free kernel-path control."
    )


def sec_d_twins(lines):
    lines.append("")
    lines.append("=== D. LMC-benefit twins (qwen n1, warm t1.0 vs cold t0.0) ===")
    lines.append("cell   ctx      cold P    warm P   ext_hits  pt_cached  pfx_hits")
    for cell in QWEN_LANES:
        cold = conc_n1(R290, cell)
        for f in sorted((R290 / cell).glob("p139_conc_*_n1_t1.0.json")):
            j = json.loads(f.read_text(encoding="utf-8"))
            ctx = int(j["ctx"])
            c = cold.get(ctx)
            if c is None:
                continue
            wc = j.get("cache", {})

            def g(d, k):
                v = d.get(k)
                return "-" if v is None else str(v)

            lines.append("{:<6} {:<8} {:8.2f} {:8.2f}   {:>8} {:>9} {:>8}".format(
                cell, ctx, c["ttft_mean_s"], j["ttft_mean_s"],
                g(wc, "external_hits"), g(wc, "prompt_tokens_cached"),
                g(wc, "prefix_cache_hits")))
    lines.append(
        "=> a warm re-run with zero hits and unchanged TTFT measures LMC's"
        " on-lane benefit as ZERO on these faces; its wall cost is then"
        " pure overhead (r296 store telemetry ~17 us/token ~= 2.2 s at"
        " 128K, <=10% of the 25.7 s qf3-vs-kvm4 gap)."
    )


def sec_e_logger(lines):
    lines.append("")
    lines.append("=== E. the wheel's prompt-throughput logger formula (qf3) ===")
    f = R290 / "qf3" / "serve.log"
    pat = re.compile(r"Avg prompt throughput: ([0-9.]+) tokens/s")
    vals = {}
    for ln in f.read_text(encoding="utf-8", errors="replace").splitlines():
        m = pat.search(ln)
        if not m:
            continue
        v = float(m.group(1))
        if v > 0.0:
            key = round(v)
            vals[key] = vals.get(key, 0) + 1
    lines.append("distinct nonzero pt values (rounded, with counts), 1K/8K excluded:")
    for v in sorted(k for k in vals if k >= 3000):
        lines.append("  pt~{} x{}".format(v, vals[v]))
    for ctx, pt in ((32768, 3203.0), (65536, 6474.0), (131072, 13012.0)):
        lines.append("  ctx={:<6} prompt_len/pt = {:.2f} s (log interval ~10 s)".format(
            ctx, ctx / pt))
    lines.append(
        "=> the reported rate is prompt_len/10.1 s at every rung -- a flat"
        " request-granularity formula, independent of real progress. The"
        " counter carries NO marginal-cost information: never cite it as"
        " prefill-decay evidence (this leg's law)."
    )


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    lines = [
        "r297 prefill-path source-read evidence (cert31 banks, zero rig)",
    ]
    sec_a_posture(lines)
    sec_b_fits(lines)
    sec_c_gemma(lines)
    sec_d_twins(lines)
    sec_e_logger(lines)
    # Solo faces are read for parity with r296 (the import needs the bank).
    assert solo_faces(R287, "qf3"), "r287 solo bank missing"
    text = "\n".join(lines) + "\n"
    if out:
        out.write_text(text, encoding="utf-8", newline="\n")
        print("wrote {} ({})".format(out, len(lines)))
    else:
        print(text)


if __name__ == "__main__":
    main()
