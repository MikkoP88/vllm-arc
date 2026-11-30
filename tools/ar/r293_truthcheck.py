#!/usr/bin/env python3
"""r293_truthcheck.py -- the phase-F truth-sweep instrument: independent
re-derivation of the docs/reports headline numbers from the banked face
JSONs (the config-parity law: every value traces to artifacts, no
shorthand, verify counts).

Independence is the point: this module shares NO code with the
generator (tools/ar/p139/p139_report.py). It re-implements the
DERIVATION SPEC from the raw artifacts:

  * solo decode (tok/s)     = max_tokens / (total_s - ttft_s) of the
                              owning bank's p138_face_<cell>_c<ctx>_t0.0.json
  * best @ conc             = max per_user_mean_tps over the owning
                              bank's OK t0.0 conc faces at that ctx
                              (OK = n_fail == 0 and n_ok > 0)
  * @ conc 8                = the n8 t0.0 conc face's per_user_mean_tps
  * success row             = requests/faces-green per requests_stats:
                              solo t0.0 faces count 1 each + the 8K
                              temperature-sweep faces (s8192, spec
                              cells) count 1 each; conc t0.0 faces
                              count every launched request (n_ok +
                              n_fail); conc t1.0 n1 solos count
                              n_ok/n_fail when OK
  * KV pool (this boot)     = the "XPU KV cache size: N tokens" echo in
                              the serve.log the row itself names

Checks per config report (the 10 slug->cell configs): the Banks footer
names real dirs; every numeric cell of the Per-user generation speed
table re-derives within displayed rounding; the Success rate row's
requests/faces/percent re-derive; the KV-pool row re-derives from the
named artifact. KV-dtype reports (multi-cell) get footer checks only
(their tables mix cells; SKIP lines say so).

Usage: python tools/ar/r293_truthcheck.py [--reports docs/reports]
Emits one line per check; exits 1 on any FAIL.
"""
import glob
import json
import os
import re
import sys

REPORTS = "docs/reports"
ROOT = os.getcwd()

# independent slug -> cell spec (mirrors the generator's CONFIGS table
# as a spec, not as code)
CONFIG_CELLS = {
    "qwen3.8-27b-fp8-k3": "qf3",
    "qwen3.8-27b-fp8-k0": "qf0",
    "qwen3.8-27b-mxfp4-k3": "q43",
    "qwen3.8-27b-mxfp4-k0": "q40",
    "qwen3.8-27b-mxfp8-k3": "q83",
    "qwen3.8-27b-mxfp8-k0": "q80",
    "gemma-4-31b-fp8": "gf8",
    "gemma-4-31b-mxfp8": "gm8",
    "gemma-4-31b-mxfp4": "gm4",
}

# annex cells (the gemma 64K/128K boots whose rungs merge into the
# main report's tables): main cell -> annex cell
ANNEX_CELLS = {"gf8": "gf8x64", "gm8": "gm8x64", "gm4": "gm4x"}

CTX_RE = re.compile(r"^(\d+) \((\d+)K\)$")
POOL_RE = re.compile(r"KV cache size: ([0-9,]+) tokens")


def fail(msg):
    print("FAIL {}".format(msg))
    return 1


def ok(msg):
    print("ok   {}".format(msg))
    return 0


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def parse_banks_footer(text):
    """The ordered bank dirs named in the report's last Banks: line."""
    hits = re.findall(r"`(results/[^`]+/?)`", text)
    seen, out = set(), []
    for h in hits:
        h = h.rstrip("/")
        if h.startswith("results/") and h not in seen:
            seen.add(h)
            out.append(h)
    return out


def owner_bank(banks, cell, kind):
    """First footer bank holding kind's files for the cell (the
    generator's argv-order precedence, independently implemented)."""
    pat = {
        "solo": "p138_face_{}_c*_t*.json".format(cell),
        "conc": "p139_conc_{}_c*_n*.json".format(cell),
    }[kind]
    for b in banks:
        if glob.glob(os.path.join(ROOT, b, cell, pat)):
            return b
    return None


def solo_faces(banks, cell, temp="0.0"):
    """{ctx: face} t0.0 (or t1.0) solo faces across the footer banks
    in order (first bank holding the rung wins; warm/spec faces never
    match -- the suffix forms differ)."""
    out = {}
    for b in banks:
        for p in glob.glob(os.path.join(ROOT, b, cell,
                                        "p138_face_{}_c*.json".format(cell))):
            base = os.path.basename(p)
            m = re.match(r"p138_face_.*_c(\d+)_t({})\.json".format(
                re.escape(temp)), base)
            if not m:
                continue
            d = load_json(p)
            if d.get("ttft_s", -1) <= 0 or d.get("total_s", -1) <= 0:
                continue
            out.setdefault(int(m.group(1)), d)
    return out


def conc_grid(banks, cell):
    """{ctx: {n: face}} -- the t0.0 concurrency grid of the owning
    bank (the owner supplies the whole rung; t1.0 files excluded)."""
    b = owner_bank(banks, cell, "conc")
    if not b:
        return {}
    grid = {}
    for p in glob.glob(os.path.join(ROOT, b, cell,
                                    "p139_conc_{}_c*_n*.json".format(cell))):
        base = os.path.basename(p)
        m = re.match(
            r"p139_conc_.*_c(\d+)_n(\d+)(?:_t(0\.0|1\.0))?\.json", base)
        if not m or m.group(3):
            continue
        grid.setdefault(int(m.group(1)), {})[int(m.group(2))] = load_json(p)
    return grid


def conc_t1_solos(banks, cell, ctxs):
    """{ctx: face} -- the t1.0 n1 conc solos at the given rungs."""
    b = owner_bank(banks, cell, "conc")
    if not b:
        return {}
    out = {}
    for ctx in ctxs:
        p = os.path.join(ROOT, b, cell,
                         "p139_conc_{}_c{}_n1_t1.0.json".format(cell, ctx))
        if os.path.isfile(p):
            out[ctx] = load_json(p)
    return out


def cok(d):
    return d is not None and d.get("n_fail", 1) == 0 and d.get("n_ok", 0) > 0


def parse_user_table(text):
    """Rows of the Per-user generation speed table:
    (ctx, solo, best, conc8) as displayed strings."""
    sec = re.search(
        r"## Per-user generation speed.*?\n\n(\| Context.*?)\n\n",
        text, re.S)
    if not sec:
        return None
    rows = []
    for line in sec.group(1).splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 6:
            continue
        m = CTX_RE.match(cells[0])
        if not m:          # header / separator rows fall through here
            continue
        rows.append((int(m.group(1)), cells[1], cells[3], cells[4]))
    return rows or None


def temp_faces(banks, cell):
    """{temp: face} -- the 8K temperature-sweep faces (s8192 naming)
    of the FIRST footer bank (the generator's banks[0] law; spec cells
    only -- k0/gemma cells bank none, so the count derives from what
    is banked, no config table needed)."""
    if not banks:
        return {}
    out = {}
    for p in glob.glob(os.path.join(
            ROOT, banks[0], cell,
            "p138_face_{}_s8192_t*.json".format(cell))):
        base = os.path.basename(p)
        m = re.match(r"p138_face_.*_s8192_t(0\.0|0\.2|0\.4|0\.6|0\.8|"
                     r"1\.0)\.json", base)
        if not m:
            continue
        d = load_json(p)
        if d.get("ttft_s", -1) <= 0 or d.get("total_s", -1) <= 0:
            continue
        out[m.group(1)] = d
    return out


def merged_scope(banks, cell):
    """The generator's counting scope, independently rebuilt:
    (solo t0.0 faces, temperature-sweep faces, conc t0.0 grid, t1.0
    conc solos) with the gemma annex rungs merged (annex conc grids at
    rungs the main cell lacks + annex t1.0 solos where the main's are
    missing)."""
    solo = solo_faces(banks, cell, "0.0")
    tfaces = temp_faces(banks, cell)
    grid = conc_grid(banks, cell)
    acell = ANNEX_CELLS.get(cell)
    if acell:
        agrid = conc_grid(banks, acell)
        for ctx, ng in agrid.items():
            if ctx not in grid:
                grid[ctx] = ng
        for ctx, d in solo_faces(banks, acell, "0.0").items():
            if ctx not in solo:
                solo[ctx] = d
    ctxs = set(grid) | set(solo)
    t1 = conc_t1_solos(banks, cell, ctxs)
    if acell:
        for ctx, d in conc_t1_solos(banks, acell, ctxs).items():
            if not cok(t1.get(ctx)) and cok(d):
                t1[ctx] = d
    return solo, tfaces, grid, t1


def near(shown, value):
    """Displayed 1-decimal cell vs re-derived value."""
    try:
        return abs(float(shown) - value) <= 0.05 + 1e-9
    except ValueError:
        return shown == "-"


def check_report(slug, cell):
    path = os.path.join(ROOT, REPORTS, slug + ".md")
    if not os.path.isfile(path):
        return fail("{}: no report file".format(slug))
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    banks = parse_banks_footer(text)
    bad = 0
    missing = [b for b in banks if not os.path.isdir(os.path.join(ROOT, b))]
    if missing:
        bad += fail("{}: footer names missing banks {}".format(
            slug, missing))
    else:
        ok("{}: footer banks exist ({})".format(slug, len(banks)))
    solo, tfaces, grid, t1 = merged_scope(banks, cell)
    # success row (solo + temp-sweep faces count 1 each; conc counts
    # every launched request; t1.0 conc solos count requests when OK
    # -- faces-green EXCLUDES the t1.0 conc solos)
    m = re.search(r"\| Success rate \| \*\*([\d.]+)%\*\* across (\d+) "
                  r"requests \((\d+) faces green\) \|", text)
    if not m:
        bad += fail("{}: no Success rate row".format(slug))
    else:
        pct, nreq, nfaces = (float(m.group(1)), int(m.group(2)),
                             int(m.group(3)))
        tot = len(solo) + len(tfaces)
        okc = tot
        for ng in grid.values():
            for d in ng.values():
                okc += d.get("n_ok", 0)
                tot += d.get("n_ok", 0) + d.get("n_fail", 0)
        for d in t1.values():
            if cok(d):
                okc += d.get("n_ok", 0)
                tot += d.get("n_ok", 0) + d.get("n_fail", 0)
        fg = len(solo) + len(tfaces) + sum(
            1 for ng in grid.values() for d in ng.values() if cok(d))
        if (tot, fg) != (nreq, nfaces) or abs(
                100.0 * okc / max(tot, 1) - pct) > 0.05:
            bad += fail("{}: success row shows {}req/{}faces/{:.1f}%, "
                        "banks say {}req/{}faces/{:.1f}%".format(
                            slug, nreq, nfaces, pct, tot, fg,
                            100.0 * okc / max(tot, 1)))
        else:
            ok("{}: success row traces ({} requests / {} faces / "
               "{:.1f}%)".format(slug, tot, fg, 100.0 * okc / max(tot, 1)))
    # per-user table
    rows = parse_user_table(text)
    if rows is None:
        print("SKIP {}: no per-user table (multi-cell report)".format(slug))
    else:
        for ctx, s_solo, s_best, s_c8 in rows:
            d = solo.get(ctx)
            v = (d["max_tokens"] / (d["total_s"] - d["ttft_s"])) if d else None
            if not (v is None and s_solo == "-") and not near(
                    s_solo, v if v is not None else 0.0):
                bad += fail("{} c{}: solo shows {} vs {}".format(
                    slug, ctx, s_solo,
                    "{:.1f}".format(v) if v else "-"))
            ng = grid.get(ctx)
            best = max(((cok(d) and d["per_user_mean_tps"]) or 0
                        for d in ng.values()), default=0) if ng else 0
            if not (best == 0 and s_best == "-") and not near(s_best, best):
                bad += fail("{} c{}: best@conc shows {} vs {:.1f}".format(
                    slug, ctx, s_best, best))
            c8 = (ng or {}).get(8)
            v8 = c8["per_user_mean_tps"] if cok(c8) else None
            if not (v8 is None and s_c8 == "-") and not near(
                    s_c8, v8 if v8 is not None else 0.0):
                bad += fail("{} c{}: @conc8 shows {} vs {}".format(
                    slug, ctx, s_c8,
                    "{:.1f}".format(v8) if v8 else "-"))
        ok("{}: per-user table traces ({} rungs)".format(slug, len(rows)))
    # KV pool row (src names an r-tag, e.g. "r287 serve.log"; the
    # footer bank whose basename carries that tag owns the boot log)
    pm = re.search(r"\| KV pool \(this boot\) \| ([\d,]+) tokens "
                   r"\(([^)]+)\) \|", text)
    if pm:
        pool, src = int(pm.group(1).replace(",", "")), pm.group(2)
        tags = re.findall(r"r\d+[a-z]?", src)
        srcbank = None
        if tags:
            for b in banks:
                base = os.path.basename(b.rstrip("/"))
                if all(t in base for t in tags):
                    srcbank = b
                    break
        log = (os.path.join(ROOT, srcbank, cell, "serve.log")
               if srcbank else None)
        if log and os.path.isfile(log):
            with open(log, encoding="utf-8", errors="replace") as fh:
                hits = POOL_RE.findall(fh.read())
            if hits and int(hits[0].replace(",", "")) == pool:
                ok("{}: KV pool traces to {} serve.log ({:,})".format(
                    slug, os.path.basename(srcbank), pool))
            else:
                bad += fail("{}: KV pool {} vs serve.log {}".format(
                    slug, pool, hits[:1]))
        else:
            print("SKIP {}: KV pool source log not found ({})".format(
                slug, src))
    return bad


def main():
    global REPORTS
    args = [a for a in sys.argv[1:]]
    if args and args[0] == "--reports":
        REPORTS = args[1]
    reports = sorted(CONFIG_CELLS)
    bad = 0
    checked = 0
    for slug in reports:
        bad += check_report(slug, CONFIG_CELLS[slug])
        checked += 1
    # multi-cell KV reports: footer existence only
    for slug in ("qwen3.8-27b-fp8-kv-cache-dtype",
                 "gemma-4-31b-kv-cache-dtype"):
        path = os.path.join(ROOT, REPORTS, slug + ".md")
        if not os.path.isfile(path):
            bad += fail("{}: no report file".format(slug))
            continue
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        banks = parse_banks_footer(text)
        missing = [b for b in banks
                   if not os.path.isdir(os.path.join(ROOT, b))]
        if missing:
            bad += fail("{}: footer names missing banks {}".format(
                slug, missing))
        else:
            ok("{}: footer banks exist ({}) [multi-cell: table checks "
               "SKIP]".format(slug, len(banks)))
        checked += 1
    if bad:
        print("R293_TRUTHCHECK_FAIL: {} failure(s) across {} "
              "reports".format(bad, checked))
        return 1
    print("R293_TRUTHCHECK_OK: {} reports, every traced value "
          "re-derives from the banked artifacts".format(checked))
    return 0


if __name__ == "__main__":
    sys.exit(main())
