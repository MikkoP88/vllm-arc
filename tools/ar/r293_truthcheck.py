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
named artifact; the temperature table + its interpretation sentence
re-derive from the s8192 sweep faces; the gemma reports' annex
sections trace (posture table, the 131072-point table + its capacity
and interpretation sentences, the same-contexts both-boots table +
agreement sentence). The multi-cell KV-dtype reports get the footer
check PLUS a row-by-row re-derivation of the main dtype table (TTFT
solo + warm, decode, Agg/Per-user @ c8, ITL p50, pool) and the qwen
TurboQuant preset table — exact displayed-string comparison, dashes
included (an honest KV_CAP clamp or refusal must render "-"). The
qwen report's cert32 fp8-KV continuation-override section gets its
own check (4-rung TTFT table from the section's cited banks, the
fpc re-read, the b-refit ratio). The derivation banks are the
report's footer Banks: line (whole-text scan only for the footerless
per-config reports — the r308 fix). The
Validated-invocation blocks get the config-parity byte-diff: the
ARC_* env token set against the cited cell's banked leg_env.txt (the
doc's env rides the generator's hardcoded CONFIGS table -- the
artifact is the truth), the image comment, and the exec block's
posture-derivable flags (--served-model-name / --max-model-len /
--max-num-batched-tokens / --max-num-seqs / the speculative-config
presence+K). The
remaining surfaces (charts per the ink-box audit law, methodology/
README prose) stay manual-sweep scope — SKIP lines say so.

Usage: python tools/ar/r293_truthcheck.py [--reports docs/reports]
Emits one line per check; exits 1 on any FAIL.
"""
import glob
import hashlib
import json
import os
import re
import sys

# failure messages quote the reports' own displayed strings, which
# carry UTF-8 (≈, —, ·, →); Windows cp1252 stdout would crash before
# the line prints, turning a caught FAIL into a traceback
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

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

# KV-dtype table specs (independent copies of the generator's maps —
# the derivation spec, not its code). src139 = rows whose @c8 columns
# read the conc bank; completion cells take solo gold + warm from the
# footer's first bank (the r287 completion law).
KVDTS_Q = [
    ("fp8_e4m3", "qf3"), ("auto", "kvauto131"), ("fp8", "kvfp8"),
    ("fp8_e5m2", "kve5m2"), ("mxfp4", "kvm4"), ("mxfp8", "kvm8"),
    ("mxk8v4", "kvmk"),
]
KVDTS_G = [
    ("fp8_e4m3", "gf8"), ("auto", "gkv_auto16"), ("mxfp4", "gkv_m4"),
    ("mxfp8", "gkv_m8"), ("mxk8v4", "gkv_mk"), ("fp8_e5m2", "gkv_e5m2"),
]
KV139_Q = {"qf3", "kvm4", "kvm8", "kvmk"}
KV139_G = {"gf8", "gkv_auto16", "gkv_m4", "gkv_m8", "gkv_mk"}
# banked pool facts for the r138-solo dtype cells that carry no parsed
# posture pool (the r240 bank's own posture holds a boot-day echo; the
# table quotes the banked P6.37 fact instead)
POOL_FACTS = {"kvauto131": 198735, "kvfp8": 397470}
# the TQ preset ratios are banked r240b facts (pool vs the era's fp8
# pool, the preset's own VERDICT); the numeric pool IS re-derived
TQ_ROWS = [("turboquant_k8v4", "tq_k8v4", "1.98x"),
           ("turboquant_4bit_nc", "tq_4bit", "2.86x"),
           ("turboquant_k3v4_nc", "tq_k3v4", "3.22x"),
           ("turboquant_3bit_nc", "tq_3bit", "3.68x")]
# completion-ladder lane maps (the section's lane label -> cell)
LANE_CELLS_Q = {"mxfp4": "kvm4", "mxfp8": "kvm8", "mxk8v4": "kvmk"}
LANE_CELLS_G = {"mxfp4": "gkv_m4", "mxfp8": "gkv_m8", "mxk8v4": "gkv_mk"}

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
    """The ordered bank dirs named in the report's last Banks: line;
    whole-text scan only for the reports that carry no Banks: line
    (the nine per-config slugs). The derivation-bank contract: a
    report's DERIVATION banks are its footer's, in footer order --
    mid-report evidence citations (e.g. the cert32 override section's
    r299/r301 cites) name evidence, not derivation sources; sections
    that cite their own banks get dedicated checks instead (the r308
    fix: a mid-report citation as the first text hit flipped banks[0]
    and mis-derived 83 rows against the wrong bank)."""
    bank_lines = [ln for ln in text.splitlines()
                  if ln.startswith("Banks:")]
    scan = bank_lines[-1] if bank_lines else text
    hits = re.findall(r"`(results/[^`]+/?)`", scan)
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


def ttft_str(v):
    """The generator's ttft_fmt spec: 2-decimals under 10 s, else 1."""
    if v is None:
        return "-"
    return "{:.2f}".format(v) if v < 10 else "{:.1f}".format(v)


def r138_face(banks, cell, ctx, temp="0.0"):
    """First footer bank holding the plain solo face (kv_solo_face's
    banks[0]-first fall-through, independently implemented)."""
    for b in banks:
        p = os.path.join(ROOT, b, cell, "p138_face_{}_c{}_t{}.json".format(
            cell, ctx, temp))
        if os.path.isfile(p):
            return load_json(p)
    return None


def kv_pool(banks, cell):
    """kv_pool_tokens= from the footer's first bank (the completion-
    bank absolute-precedence law), then any later footer bank holding
    the cell dir -- with the same serve-log fallback the era uses: a
    bank whose cell carries no parsed posture line yields its
    serve.log's own "KV cache size: N tokens" echo (the r287 gkv
    cells bank no posture.txt; their pools ARE the serve echoes).
    None when no artifact carries it."""
    chain = [banks[0]] if banks else []
    chain += [b for b in banks[1:]
              if os.path.isdir(os.path.join(ROOT, b, cell))]
    for b in chain:
        p = os.path.join(ROOT, b, cell, "posture.txt")
        if os.path.isfile(p):
            with open(p, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.startswith("kv_pool_tokens="):
                        v = int(line.split("=", 1)[1].strip())
                        if v > 0:
                            return v
                    if "POOL_PARSE_FAIL" in line or "BOOT_FAIL" in line:
                        break    # posture scan ends; serve echo may still
        log = os.path.join(ROOT, b, cell, "serve.log")
        if os.path.isfile(log):
            with open(log, encoding="utf-8", errors="replace") as fh:
                m = POOL_RE.search(fh.read())
            if m:
                return int(m.group(1).replace(",", ""))
    return None


def itl_median(d):
    """The generator's itl_agg p50: median of per-request p50s as a
    sorted-pick (upper middle on even counts), None-safe."""
    p50s = sorted(r["itl_ms_p50"] for r in d.get("requests", [])
                  if r.get("itl_ms_p50") is not None and not r.get("error"))
    return p50s[len(p50s) // 2] if p50s else None


def itl_p90(d):
    """The generator's itl_agg p90: the worst user's p90 over the same
    p50-present error-free request set (None-safe; the caller prints
    the literal 'nan' cell when absent, exactly as the generator's
    ia.get('p90', nan) does)."""
    rs = [r for r in d.get("requests", [])
          if r.get("itl_ms_p50") is not None and not r.get("error")]
    if not rs:
        return None
    return max(r["itl_ms_p90"] for r in rs)


def conc_face_count(banks, cell, ctx):
    """The generator's conc_face_count: every banked conc face JSON for
    (cell, ctx) across ALL footer banks, every temperature -- the
    refusal census's count, not the t0.0-only rung count."""
    n = 0
    for b in banks:
        n += len(glob.glob(os.path.join(
            ROOT, b, cell,
            "p139_conc_{}_c{}_n*.json".format(cell, ctx))))
    return n


def parse_md_table(text, header_prefix):
    """Rows of the first markdown table whose header starts with
    header_prefix: list of cell-lists (data rows only)."""
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith(header_prefix):
            rows = []
            for ln2 in lines[i + 2:]:      # skip header + separator
                if not ln2.startswith("|"):
                    break
                rows.append([c.strip() for c in ln2.strip("|").split("|")])
            return rows
    return None


def trace_kvdt_row(banks, entries, src139_set, dt, ctx, row):
    """One KV-dtype table row re-derived; returns a list of defect
    strings (empty = traces). Column layout: [dt, ctx, ttft_solo,
    (ttft_warm), decode, agg_c8, peruser_c8, itl_p50, pool, note]."""
    cell = dict((d, c) for d, c in entries)[dt]
    bad = []
    has_warm = len(row) >= 10          # warm column present (the r287 form)
    vals = row[2:-1]                   # every value cell between ctx and note
    got = dict(zip(
        ["ttft", "warm", "decode", "agg", "peruser", "itl", "pool"]
        if has_warm else
        ["ttft", "decode", "agg", "peruser", "itl", "pool"], vals))
    in_completion = bool(banks and os.path.isdir(
        os.path.join(ROOT, banks[0], cell)))
    exp = {}
    if cell in src139_set and in_completion:
        gold = r138_face(banks[:1], cell, ctx)
        warm = None
        wp = os.path.join(ROOT, banks[0], cell,
                          "p138_face_{}_c{}_t0.0_warm.json".format(cell, ctx))
        if os.path.isfile(wp):
            warm = load_json(wp)
        pool = kv_pool(banks, cell)
        exp["pool"] = "{:,}".format(pool) if pool else "-"
        if gold is None:
            exp.update(dict.fromkeys(
                ["ttft", "decode", "agg", "peruser", "itl"], "-"))
            exp["warm"] = "-"
        else:
            exp["ttft"] = ttft_str(gold["ttft_s"])
            exp["decode"] = "{:.1f}".format(
                gold["max_tokens"] / (gold["total_s"] - gold["ttft_s"]))
            exp["itl"] = "{:.1f}".format(gold["itl_ms_p50"])
            exp["warm"] = ttft_str(warm["ttft_s"]) if warm else "-"
            exp["agg"] = exp["peruser"] = "-"
        if cell in src139_set:
            b = owner_bank(banks, cell, "conc")
            if b:
                p8 = os.path.join(ROOT, b, cell,
                                  "p139_conc_{}_c{}_n8.json".format(cell, ctx))
                d8 = load_json(p8) if os.path.isfile(p8) else None
                if cok(d8):
                    exp["agg"] = "{:.0f}".format(d8["agg_tps_wall"])
                    exp["peruser"] = "{:.1f}".format(d8["per_user_mean_tps"])
    elif cell in src139_set:            # historical conc read (no r287)
        b = owner_bank(banks, cell, "conc")
        d1 = d8 = None
        if b:
            for fn, into in (("n1.json", "d1"), ("n8.json", "d8")):
                p = os.path.join(ROOT, b, cell, "p139_conc_{}_c{}_{}".format(
                    cell, ctx, fn))
                if os.path.isfile(p):
                    if into == "d1":
                        d1 = load_json(p)
                    else:
                        d8 = load_json(p)
        pool = kv_pool(banks, cell)
        exp["pool"] = "{:,}".format(pool) if pool else "-"
        if d1 is None and d8 is None:
            exp.update(dict.fromkeys(
                ["ttft", "decode", "agg", "peruser", "itl"], "-"))
        else:
            exp["ttft"] = ttft_str(d1["ttft_mean_s"]) if cok(d1) else "-"
            exp["decode"] = ("{:.1f}".format(d1["per_user_mean_tps"])
                             if cok(d1) else "-")
            exp["agg"] = ("{:.0f}".format(d8["agg_tps_wall"])
                          if cok(d8) else "-")
            exp["peruser"] = ("{:.1f}".format(d8["per_user_mean_tps"])
                              if cok(d8) else "-")
            m = itl_median(d1) if cok(d1) else None
            exp["itl"] = "{:.1f}".format(m) if m is not None else "-"
    else:                                # r138-solo dtype cell
        f = r138_face(banks, cell, ctx)
        pool = POOL_FACTS.get(cell)
        exp["pool"] = "{:,}".format(pool) if pool else "-"
        exp["agg"] = exp["peruser"] = "-"
        if f is None:
            exp.update(dict.fromkeys(["ttft", "decode", "itl"], "-"))
        else:
            exp["ttft"] = ttft_str(f["ttft_s"])
            exp["decode"] = "{:.1f}".format(
                f["max_tokens"] / (f["total_s"] - f["ttft_s"]))
            exp["itl"] = "{:.1f}".format(f["itl_ms_p50"])
    for k, v in exp.items():
        if got.get(k) != v:
            bad.append("{} {}: {} shows {!r}, artifacts say {!r}".format(
                dt, ctx, k, got.get(k), v))
    return bad


def check_fp8cont_section(slug, banks, text):
    """The cert32 fp8-KV continuation-override section of the qwen
    KV report (SKIP when absent -- the gemma companion + the
    pre-cert32 era carry none): the 4-rung TTFT table re-derived
    from the section's own evidence banks -- default column = the
    banked r290 qf3 n1 baseline faces, override column = the r299
    leg's launch5 faces (the VERDICT's leg of record; launch4 is
    the reproduction), delta = the raw-value ratio, pre-rounding
    (displayed 2.92/3.00 would give -2.7, the banked -2.9 proves
    the pre-rounding form) -- plus the fpc re-read sentence (the
    r301 battery's fpc face) and the b-refit line's internal
    consistency (the displayed ratio re-derived from the displayed
    b pair). Returns failure count."""
    sec = text.split("### The fp8-KV continuation override", 1)[1]
    # bound at the next top-level heading (## ...) -- the section's
    # own citations only, not the TQ section + footer that follow
    if "\n## " in sec:
        sec = sec.split("\n## ", 1)[0]
    bad = 0
    cites = [h.rstrip("/") for h in
             re.findall(r"`(results/[^`]+/?)`", sec)]
    missing = [b for b in cites
               if not os.path.isdir(os.path.join(ROOT, b))]
    if missing:
        bad += fail("{} fp8-cont: section cites missing banks {}".format(
            slug, missing))
    else:
        ok("{}: fp8-cont section banks exist ({})".format(
            slug, len(cites)))
    b299 = next((b for b in cites
                 if re.search(r"-r299($|-)", b)), None)
    b301 = next((b for b in cites
                 if re.search(r"-r301($|-)", b)), None)
    b290 = next((b for b in banks if "-r290-" in b), None)
    if not (b299 and b301 and b290):
        return bad + fail("{} fp8-cont: derivation banks unresolved "
                          "(r299 {} / r301 {} / r290 {})".format(
                              slug, b299, b301, b290))
    rows = parse_md_table(sec, "| Rung | TTFT default (s) |")
    if rows is None:
        return bad + fail("{} fp8-cont: no override TTFT table".format(
            slug))
    nrow = 0
    for row in rows:
        rung = row[0]
        if not rung.isdigit():
            continue
        nrow += 1
        ctx = int(rung)
        # default lane: the r290 qf3 n1 baseline (the footer bank)
        dpath = os.path.join(ROOT, b290, "qf3",
                             "p139_conc_qf3_c{}_n1.json".format(ctx))
        # override lane: the r299 launch5 face (the leg of record)
        opath = os.path.join(ROOT, b299, "launch5", "out",
                             "p139_conc_r299f_c{}_n1.json".format(ctx))
        d = load_json(dpath) if os.path.isfile(dpath) else None
        o = load_json(opath) if os.path.isfile(opath) else None
        exp = {}
        exp["default"] = ("{:.2f}".format(d["ttft_mean_s"])
                          if cok(d) else "-")
        exp["override"] = ("{:.2f}".format(o["ttft_mean_s"])
                           if cok(o) else "-")
        if cok(d) and cok(o):
            pct = abs(o["ttft_mean_s"] / d["ttft_mean_s"] - 1) * 100
            exp["delta"] = ("−{:.1f} %".format(pct)
                            if o["ttft_mean_s"] <= d["ttft_mean_s"]
                            else "+{:.1f} %".format(pct))
        else:
            exp["delta"] = "-"
        got = dict(zip(["default", "override", "delta"], row[1:4]))
        for k, v in exp.items():
            if got.get(k) != v:
                bad += fail("{} fp8-cont c{}: {} shows {!r}, "
                            "artifacts say {!r}".format(
                                slug, ctx, k, got.get(k), v))
    ok("{}: fp8-cont override table traces ({} rows)".format(slug, nrow))
    # the fpc re-read sentence: the r301 battery's fpc face
    m = re.search(r"re-reads the 131072 rung at\s+(\S+) s", sec)
    fpath = os.path.join(ROOT, b301, "fpc", "p139_conc_c32fpc.json")
    f = load_json(fpath) if os.path.isfile(fpath) else None
    if m is None or not cok(f):
        bad += fail("{} fp8-cont fpc re-read: sentence {} / face {}".format(
            slug, "present" if m else "absent",
            "present" if f else "absent"))
    else:
        want = "{:.2f}".format(f["ttft_mean_s"])
        if m.group(1) != want:
            bad += fail("{} fp8-cont fpc re-read: shows {!r}, "
                        "artifacts say {!r}".format(
                            slug, m.group(1), want))
        else:
            ok("{}: fp8-cont fpc re-read traces".format(slug))
    # the b-refit line: internal consistency (the displayed ratio
    # re-derived from the displayed b pair; the b constants are the
    # banked r296/r299 fit facts)
    m = re.search(r"b ([0-9.]+)e-9 → ([0-9.]+)e-9 s/token² "
                  r"\(ratio ([0-9.]+)", sec)
    if m is None:
        bad += fail("{} fp8-cont: no b-refit line".format(slug))
    else:
        want = "{:.2f}".format(float(m.group(2)) / float(m.group(1)))
        if m.group(3) != want:
            bad += fail("{} fp8-cont b-refit ratio: shows {!r}, "
                        "pair says {!r}".format(slug, m.group(3), want))
        else:
            ok("{}: fp8-cont b-refit ratio consistent".format(slug))
    return bad


def check_kvdt_report(slug, entries, src139_set, lane_map):
    """The multi-cell KV-dtype report: footer + the main dtype table
    + the r287 completion-ladder section, re-derived row by row.
    Returns failure count."""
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
    rows = parse_md_table(text, "| --kv-cache-dtype | Context |")
    if rows is None:
        bad += fail("{}: no KV-dtype table".format(slug))
    else:
        nrow = 0
        for row in rows:
            dt, ctxs = row[0], row[1]
            if not ctxs.endswith("K"):
                continue
            nrow += 1
            ctx = int(ctxs[:-1]) * 1024
            for msg in trace_kvdt_row(banks, entries, src139_set,
                                      dt, ctx, row):
                bad += fail("{} {}".format(slug, msg))
        ok("{}: KV-dtype table traces ({} rows)".format(slug, nrow))
    # the r287 completion ladder (solo gold + warm per banked rung;
    # cache proof = the warm face's own counter block: any prefix or
    # external hit is the hit proof)
    rows = parse_md_table(text, "| Lane | Context | TTFT gold (s) |")
    if rows is None:
        print("SKIP {}: no completion-ladder table".format(slug))
    else:
        nrow = 0
        for row in rows:
            lane, rung = row[0], row[1]
            cell = lane_map.get(lane)
            if not cell or not rung.endswith("K"):
                continue
            nrow += 1
            ctx = int(rung[:-1]) * 1024
            exp = {}
            gold = r138_face(banks[:1], cell, ctx)
            wp = os.path.join(ROOT, banks[0], cell,
                              "p138_face_{}_c{}_t0.0_warm.json".format(
                                  cell, ctx))
            warm = load_json(wp) if os.path.isfile(wp) else None
            if gold:
                exp["ttft_gold"] = ttft_str(gold["ttft_s"])
                exp["decode"] = "{:.1f}".format(
                    gold["max_tokens"] / (gold["total_s"] - gold["ttft_s"]))
            else:
                exp["ttft_gold"] = exp["decode"] = "-"
            exp["ttft_warm"] = ttft_str(warm["ttft_s"]) if warm else "-"
            if warm:
                cb = warm.get("cache", {})
                exp["proof"] = ("hit" if (cb.get("prefix_cache_hits", 0)
                                          + cb.get("external_hits", 0)) > 0
                                else "miss")
            else:
                exp["proof"] = "-"
            got = dict(zip(["ttft_gold", "decode", "ttft_warm", "proof"],
                           row[2:6]))
            for k, v in exp.items():
                if got.get(k) != v:
                    bad += fail("{} ladder {} c{}: {} shows {!r}, "
                                "artifacts say {!r}".format(
                                    slug, lane, ctx, k, got.get(k), v))
        ok("{}: completion ladder traces ({} rows)".format(slug, nrow))
    # the r336 overlay-section tables: every chart label in the
    # weights-comparison (gemma) and TQ-control (qwen) sections traces
    # to one of them -- the values must re-derive from the conc
    # batteries like every other table (SKIP when the page carries
    # none: each companion has only its own overlay section)
    gwh = "| Lane | Context (K) | TTFT solo (s) | Speed solo (tok/s) |"
    if gwh not in text:
        print("SKIP {}: no weights-comparison table".format(slug))
    else:
        # the full header as the parse key: an earlier table on the
        # page shares the "| Lane | Context (K) |" prefix
        rows = parse_md_table(text, gwh)
        exp = []
        for lab, cell in [("fp8 weights (gf8, maxlen 40960)", "gf8"),
                          ("W4A16 weights (gm4x, maxlen 131072)", "gm4x")]:
            grid = conc_grid(banks, cell)
            for c in sorted(grid):
                d = grid[c].get(1)
                if not cok(d):
                    continue
                exp.append([lab.split(" (")[0] + " ({})".format(cell),
                            str(c // 1024),
                            "{:.1f}".format(d["ttft_mean_s"]),
                            "{:.1f}".format(d["per_user_mean_tps"])])
        if rows != exp:
            first = next((i for i, (g, e) in enumerate(zip(rows, exp))
                          if g != e), None)
            bad += fail("{}: weights-comparison table row {} shows {!r}, "
                        "artifacts say {!r}".format(
                            slug, first,
                            rows[first] if first is not None else rows,
                            exp[first] if first is not None else exp))
        else:
            ok("{}: weights-comparison table traces ({} rows)".format(
                slug, len(exp)))
    qch = ("| Context (K) | Solo speed n1 (tok/s) | TTFT solo n1 (s) | "
           "Agg @ c8 (tok/s) | Worst-user TTFT @ c8 (s) |")
    if qch not in text:
        print("SKIP {}: no qf3 control table".format(slug))
    else:
        rows = parse_md_table(text, qch)
        grid = conc_grid(banks, "qf3")
        exp = []
        for c in sorted(grid):
            d1 = grid[c].get(1)
            if not cok(d1):
                continue
            d8 = grid[c].get(8)
            exp.append([str(c // 1024),
                        "{:.0f}".format(d1["per_user_mean_tps"]),
                        "{:.1f}".format(d1["ttft_mean_s"]),
                        "{:.0f}".format(d8["agg_tps_wall"])
                        if cok(d8) else "-",
                        "{:.1f}".format(d8["ttft_max_s"])
                        if cok(d8) else "-"])
        if rows != exp:
            first = next((i for i, (g, e) in enumerate(zip(rows, exp))
                          if g != e), None)
            bad += fail("{}: qf3 control table row {} shows {!r}, "
                        "artifacts say {!r}".format(
                            slug, first,
                            rows[first] if first is not None else rows,
                            exp[first] if first is not None else exp))
        else:
            ok("{}: qf3 control table traces ({} rows)".format(
                slug, len(exp)))
    # the cert32 fp8-KV continuation-override section (qwen report
    # only; SKIP when absent -- the gemma companion carries none)
    if "### The fp8-KV continuation override" not in text:
        print("SKIP {}: no fp8-cont override section".format(slug))
    else:
        bad += check_fp8cont_section(slug, banks, text)
    return bad


def check_tq_table(banks, slug):
    """The TurboQuant preset table of the qwen KV-dtype report."""
    path = os.path.join(ROOT, REPORTS, slug + ".md")
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    rows = parse_md_table(text, "| dtype | Context |")
    if rows is None:
        return fail("{}: no TQ table".format(slug))
    bad = 0
    nrow = 0
    for row in rows:
        m = re.match(r"`(\w+)`", row[0])
        if not m or not row[1].endswith("K"):
            continue
        nrow += 1
        dtype, ctx = m.group(1), int(row[1][:-1]) * 1024
        cell = dict((d, c) for d, c, _r in TQ_ROWS).get(dtype)
        if not cell:
            bad += fail("{}: TQ row {} has no cell".format(slug, dtype))
            continue
        ratio = dict((d, r) for d, _c, r in TQ_ROWS)[dtype]
        b = owner_bank(banks, cell, "conc")
        exp = {}
        for fn, which in (("n1.json", (1,)), ("n8.json", (2,))):
            p = os.path.join(ROOT, b, cell, "p139_conc_{}_c{}_{}".format(
                cell, ctx, fn))
            d = load_json(p) if os.path.isfile(p) else None
            if which == (1,):
                exp["ttft"] = ttft_str(d["ttft_mean_s"]) if cok(d) else "-"
                exp["decode"] = ("{:.1f}".format(d["per_user_mean_tps"])
                                 if cok(d) else "-")
            else:
                exp["agg"] = ("{:.0f}".format(d["agg_tps_wall"])
                              if cok(d) else "-")
                exp["peruser"] = ("{:.1f}".format(d["per_user_mean_tps"])
                                  if cok(d) else "-")
        pool = kv_pool(banks, cell)
        exp["pool"] = ("{:,} ({})".format(pool, ratio)
                       if pool else "-")
        got = dict(zip(["ttft", "decode", "agg", "peruser", "pool"],
                       row[2:7]))
        for k, v in exp.items():
            if got.get(k) != v:
                bad += fail("{} TQ {} c{}: {} shows {!r}, artifacts "
                            "say {!r}".format(slug, dtype, ctx, k,
                                              got.get(k), v))
    ok("{}: TQ preset table traces ({} rows)".format(slug, nrow))
    return bad


# the per-preset concurrency grids on the KV-dtype pages (r340): the
# r290 TQ battery's four presets (banked rung set each) + the MX KV
# lanes (the fixed ladder: qwen 1K..128K, gemma 1K..32K)
KV_TQ_PRESETS = [("turboquant_k8v4", "tq_k8v4"),
                 ("turboquant_4bit_nc", "tq_4bit"),
                 ("turboquant_k3v4_nc", "tq_k3v4"),
                 ("turboquant_3bit_nc", "tq_3bit")]
KV_MX_Q = [("mxfp4", "kvm4"), ("mxfp8", "kvm8"), ("mxk8v4", "kvmk")]
KV_MX_G = [("mxfp4", "gkv_m4"), ("mxfp8", "gkv_m8"), ("mxk8v4", "gkv_mk")]
KV_CONC_8COL = ("| Conc | TTFT mean (s) | TTFT max (s) | Per-user mean | "
                "Per-user worst | Aggregate (tok/s) | Scaling eff. | "
                "ITL p90 max (ms) |")
# the refusal-summary Outcome cell = the generator's refusal_note cut at
# the first ':' (the CURRENT-era notes). Both branches are unexercised on
# the shipped corpus (every MX pair serves post-r278); a future all-dead
# pair regen that re-words the note makes this pin fail loud -- the
# intended drift gate, disclosed in the r340 VERDICT.
KV_QWEN_REFUSED_SHORT = ("all-dead pair (renders only from the r240b bank, "
                         "never the r241 LMC-free re-measurement which "
                         "served 68/68 faces clean)")
KV_GEMMA_REFUSED_SHORT = "zero-served pair"


def _kvdt_conc_rows(ng):
    """The generator's per-preset row set for one (cell, ctx) rung map
    ({n: face}, t0.0, owner bank): dead faces as in-place dash rows,
    scaling against the n1 base's RAW agg, ITL p90 via the itl_agg
    mirror ('nan' when the face holds no p50-present requests)."""
    base = ng.get(1)
    base_agg = base["agg_tps_wall"] if cok(base) else None
    rows = []
    for n in sorted(ng):
        d = ng[n]
        if not cok(d):
            rows.append([str(n), "-", "-"] + ["-"] * 5)
            continue
        ip = itl_p90(d)
        rows.append([str(n), ttft_str(d["ttft_mean_s"]),
                     ttft_str(d["ttft_max_s"]),
                     "{:.1f}".format(d["per_user_mean_tps"]),
                     "{:.1f}".format(d["per_user_min_tps"]),
                     "{:.0f}".format(d["agg_tps_wall"]),
                     ("%.0f%%" % (100 * d["agg_tps_wall"] / (n * base_agg))
                      if base_agg else "-"),
                     "{:.1f}".format(ip) if ip is not None else "nan"])
    return rows


def check_kvdt_conc(slug, tq_lanes, mx_lanes, mx_ctxs, mx_model,
                    refused_short):
    """The per-preset concurrency grids (r340): every '### `{lab}`'
    detail table on the KV-dtype pages re-derived row-by-row from the
    owner bank's faces -- the TQ battery's four presets (a heading per
    banked rung) and the MX KV lanes (the fixed ladder, one heading per
    rung with banked faces; an all-dead MX pair renders into the
    refusal-summary table instead, its row re-derived with the face
    count). The biggest untraced measured class of the r340 census."""
    path = os.path.join(ROOT, REPORTS, slug + ".md")
    with open(path, encoding="utf8") as fh:
        text = fh.read()
    banks = parse_banks_footer(text)
    tq_set = set(tq_lanes)
    bad = ntab = 0
    refused = []
    for lab, cell in tq_lanes + mx_lanes:
        grid = conc_grid(banks, cell)
        ctxs = sorted(grid) if (lab, cell) in tq_set else mx_ctxs
        for cv in ctxs:
            ng = grid.get(cv, {})
            if not ng:
                continue
            if ((lab, cell) not in tq_set and
                    not any(cok(ng[n]) for n in ng)):
                refused.append((lab, cv, conc_face_count(banks, cell, cv)))
                continue
            heading = ("### `{}` — {}K context".format(lab, cv // 1024)
                       if (lab, cell) in tq_set else
                       "### `{}` — {} — {}K context".format(
                           lab, mx_model, cv // 1024))
            hm = re.search(re.escape(heading) + r"\n", text)
            if hm is None:
                bad += fail("{}: preset table heading {!r} absent".format(
                    slug, heading))
                continue
            rows = parse_md_table(text[hm.end():], KV_CONC_8COL)
            exp = _kvdt_conc_rows(ng)
            if rows is None or rows != exp:
                first = next((i for i, (g, e) in enumerate(
                    zip(rows or [], exp or [])) if g != e), None)
                bad += fail("{}: {} c{} conc table row {} shows {!r}, "
                            "artifacts say {!r}".format(
                                slug, lab, cv, first,
                                (rows or [None])[first]
                                if first is not None else rows,
                                (exp or [None])[first]
                                if first is not None else exp))
            else:
                ntab += 1
    if refused:
        rm = re.search(r"### Lane/ctx pairs with banked faces but zero "
                       r"served requests", text)
        rrows = parse_md_table(
            text[rm.end():] if rm else "",
            "| Lane | Context (K) | Banked faces | Outcome |")
        exp = [[lab, str(cv // 1024), str(cnt), refused_short]
               for lab, cv, cnt in refused]
        if rrows != exp:
            bad += fail("{}: refusal table shows {!r}, artifacts say "
                        "{!r}".format(slug, rrows, exp))
        else:
            ntab += 1
    ok("{}: preset conc tables trace ({} tables; the page's remaining "
       "untraced class is config/constants -- the r341 scope)".format(
           slug, ntab))
    return bad


# the gemma 64K closure table (r340): the 8-bit lanes' 64K
# measurements + the two refusal forms (the vacuous-CONC_OK re-audit
# and the 128K boot refusal)
KV_64K_ROWS = [("fp8_e4m3 (gf8x64)", "gf8x64", 65536),
               ("mxfp8 weights (gm8x64)", "gm8x64", 65536),
               ("mxfp8 KV (gkv_m8x64)", "gkv_m8x64", 65536),
               ("mxfp8 KV @128K (gkv_m8x131)", "gkv_m8x131", 131072)]


def check_kvdt_64k(slug):
    """The gemma '64K closure' table: per-lane the n1 t0.0 face (TTFT /
    decode / ITL p50) + the t1.0 twin + the outcome record; the
    refused forms mirror the generator's branches exactly (the 128K
    'refused' row; the 'decode-refused' row carrying the re-audited
    vacuous CONC_OK with the face count)."""
    path = os.path.join(ROOT, REPORTS, slug + ".md")
    with open(path, encoding="utf8") as fh:
        text = fh.read()
    hm = re.search(r"### The 64K closure", text)
    if hm is None:
        return fail("{}: 64K closure heading absent".format(slug))
    banks = parse_banks_footer(text)
    rows = parse_md_table(text[hm.end():],
                          "| Lane (cell) | TTFT n1 (s) |")
    if rows is None:
        return fail("{}: 64K closure table missing".format(slug))
    exp = []
    for lab, cell, cv in KV_64K_ROWS:
        oc = _outcome_txt(banks, cell)
        ng = conc_grid(banks, cell).get(cv, {})
        d = ng.get(1)
        if not cok(d):
            nbc = conc_face_count(banks, cell, cv)
            if cv == 131072:
                exp.append([lab, "refused", "-", "-", "-", oc])
            elif nbc:
                exp.append([lab, "decode-refused", "-", "-", "-",
                             "{} (vacuous — 0/{} faces served)".format(
                                 oc, nbc)])
            else:
                exp.append([lab, "-", "-", "-", "-", oc])
            continue
        d1 = conc_t1_solos(banks, cell, [cv]).get(cv)
        ip = itl_median(d)
        exp.append([lab, ttft_str(d["ttft_mean_s"]),
                    "{:.1f}".format(d["per_user_mean_tps"]),
                    "{:.1f}".format(ip) if ip is not None else "nan",
                    ("{:.1f}".format(d1["per_user_mean_tps"])
                     if cok(d1) else "-"), oc])
    if rows != exp:
        first = next((i for i, (g, e) in enumerate(zip(rows, exp))
                      if g != e), None)
        return fail("{}: 64K closure row {} shows {!r}, artifacts say "
                    "{!r}".format(
                        slug, first,
                        rows[first] if first is not None else rows,
                        exp[first] if first is not None else exp))
    ok("{}: 64K closure table traces ({} rows)".format(slug, len(exp)))
    return 0


def check_kvdt_prose(slug, tq_lanes, mx_lanes):
    """The derived interpretation sentences on the qwen KV-dtype page
    (r344): the TurboQuant cost-of-capacity sentence (worst relative
    solo delta over the contexts shared with the fp8 control), the
    MX-vs-fp8 band sentence (the solo-speed ratio band + the KV-pool
    multiple band), and the annex's prefill-quadratic fit constants
    (the b pair + the MX-class comparison band) -- re-derived
    bank-ward with the generator's own derivations (p139:4052-4066 /
    4137-4162); the conc loading rides the r340 bank-scope soundness
    proof (the full-footer conc_grid equals the generator's scoped
    cell owner); the fit constants trace to the r299 bank's fit table
    and the r296 bank's MX-KV fits (the same banked facts the r299
    landing shipped). Returns failure count."""
    path = os.path.join(ROOT, REPORTS, slug + ".md")
    with open(path, encoding="utf8") as fh:
        text = fh.read()
    banks = parse_banks_footer(text)
    bad = 0
    grid_q = conc_grid(banks, "qf3")
    # 1. the TurboQuant cost-of-capacity sentence: the worst relative
    #    per-user delta between the fp8 control and any TQ preset at
    #    any shared measured context (n1 conc faces, both green)
    tq_pairs = []
    for _lab, cell in tq_lanes:
        grid_p = conc_grid(banks, cell)
        for c in sorted(set(grid_q) & set(grid_p)):
            a = grid_q[c].get(1)
            b_ = grid_p[c].get(1)
            if cok(a) and cok(b_) and a["per_user_mean_tps"] > 0:
                tq_pairs.append(abs(b_["per_user_mean_tps"]
                                    - a["per_user_mean_tps"])
                                / a["per_user_mean_tps"])
    if tq_pairs:
        want = ("*Interpretation:* TurboQuant holds solo speed within "
                "{:.0f}% of fp8 at every measured context (worst "
                "relative delta) while multiplying the KV pool up to "
                "3.68x — the capacity table is the payoff; a line that "
                "stops before 128K is the pool cliff reached later, "
                "not sooner.".format(100 * max(tq_pairs)))
        if want not in text:
            bad += fail("{}: TQ cost-of-capacity sentence shows drift, "
                        "artifacts say {!r}".format(slug, want))
        else:
            ok("{}: TQ cost-of-capacity prose traces (worst delta "
               "{:.0f}%)".format(slug, 100 * max(tq_pairs)))
    # 2. the MX-vs-fp8 band sentence: the min/max solo-speed ratio
    #    over every green MX n1 face against the control at the same
    #    context, and the min/max pool multiple over the MX cells
    ratios, pools = [], []
    fp8_pool, _ps = pool_of_src(banks, "qf3")
    for _lab, cell in mx_lanes:
        p, _ps2 = pool_of_src(banks, cell)
        if p and fp8_pool:
            pools.append(p / fp8_pool)
        grid_m = conc_grid(banks, cell)
        for c in sorted(grid_m):
            d = grid_m[c].get(1)
            q = grid_q.get(c, {}).get(1)
            if cok(d) and cok(q) and q["per_user_mean_tps"] > 0:
                ratios.append(d["per_user_mean_tps"]
                              / q["per_user_mean_tps"])
    if ratios and pools:
        want = ("*Interpretation:* the MX lanes hold "
                "{:.2f}–{:.2f}× the fp8 control's solo speed across the "
                "measured ladder — the ratio decays with context (the "
                "dequant cost grows with the cached prefix), so the "
                "menu trades a context-growing slice of speed for "
                "{:.2f}–{:.2f}× the KV pool; a broken line is a banked "
                "engine-death face or the pool's KV_CAP point, never "
                "unmeasured coverage."
                .format(min(ratios), max(ratios),
                        min(pools), max(pools)))
        if want not in text:
            bad += fail("{}: MX-vs-fp8 band sentence shows drift, "
                        "artifacts say {!r}".format(slug, want))
        else:
            ok("{}: MX-vs-fp8 band prose traces ({:.2f}–{:.2f}× speed "
               "/ {:.2f}–{:.2f}× pool)".format(
                   slug, min(ratios), max(ratios),
                   min(pools), max(pools)))
    # 3. the annex's prefill-quadratic fit constants: the displayed b
    #    pair (default -> override) traces to the r299 bank's fit table
    #    (base 2.9184e-9 / launch-5 1.6140e-9) and the MX-class
    #    comparison band to the r296 bank's three qwen MX-KV fits
    #    (kvm4/kvm8/kvmk, min-max over the banked coefficients)
    v299 = os.path.join(ROOT, "results/2026-12-01-p649-r299-fp8cont",
                        "VERDICT.md")
    b296 = os.path.join(ROOT,
                        "results/2026-11-30-p649-r296-burst-analysis",
                        "burst_analysis.txt")
    mb = mo = None
    with open(v299, encoding="utf8") as fh:
        vtxt = fh.read()
    mb = re.search(r"base \(r290 qf3\).*?([0-9.]+)e-9", vtxt)
    mo = re.search(r"launch-5.*?([0-9.]+)e-9", vtxt)
    if not (mb and mo):
        bad += fail("{}: r299 fit-table lines not found".format(slug))
    else:
        b1m, b2m = mb.group(1), mo.group(1)
        with open(b296, encoding="utf8") as fh:
            btxt = fh.read()
        mx_b = []
        for sec in re.split(r"^=== ", btxt, flags=re.M):
            # section header form: "qwen kvm4 ===" -- split off the
            # trailing "===" before the name compare
            head = sec.split("\n", 1)[0].split("==")[0].strip()
            if head in ("qwen kvm4", "qwen kvm8", "qwen kvmk"):
                mm = re.search(r"fit P = .*?([0-9.]+)e-09\*ctx\^2", sec)
                if mm:
                    mx_b.append(float(mm.group(1)))
        if len(mx_b) != 3:
            bad += fail("{}: r296 MX-class fits: found {} of 3".format(
                slug, len(mx_b)))
        else:
            lo, hi = min(mx_b), max(mx_b)
            want3 = ("Prefill-quadratic fits: b {}e-9 → {}e-9 s/token² "
                     "(ratio {:.2f}\nvs the MX class {:.2f}–{:.2f}e-9; "
                     "the linear term preserved — the r296\nburst "
                     "fits).".format(b1m, b2m,
                                     float(b2m) / float(b1m), lo, hi))
            if want3 not in text:
                bad += fail("{}: b-refit constants sentence shows drift, "
                            "artifacts say {!r}".format(slug, want3))
            else:
                ok("{}: b-refit constants prose traces (b {} -> {}e-9, "
                   "MX class {:.2f}-{:.2f}e-9)".format(
                       slug, b1m, b2m, lo, hi))
    return bad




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


def warm_faces(banks, cell, annex_cell, rungs):
    """{ctx: warm} -- the completion bank's warm twins for the MAIN
    cell at every rung, with the annex cell's twins at annex-provided
    rungs the main cell does not hold (the generator's annex warm
    merge, spec-mirrored)."""
    out = {}
    if not banks:
        return out
    for ctx in rungs:
        p = os.path.join(ROOT, banks[0], cell,
                         "p138_face_{}_c{}_t0.0_warm.json".format(cell, ctx))
        if os.path.isfile(p):
            out[ctx] = load_json(p)
    if annex_cell:
        for ctx in rungs:
            if ctx in out:
                continue
            p = os.path.join(ROOT, banks[0], annex_cell,
                             "p138_face_{}_c{}_t0.0_warm.json".format(
                                 annex_cell, ctx))
            if os.path.isfile(p):
                out[ctx] = load_json(p)
    return out


def merged_scope(banks, cell):
    """The generator's counting scope, independently rebuilt:
    (solo t0.0 faces, temperature-sweep faces, conc t0.0 grid, t1.0
    conc solos, warm twins) with the gemma annex rungs merged (annex
    conc grids at rungs the main cell lacks + annex t1.0 solos where
    the main's are missing + annex warm at those rungs)."""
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
    warm = warm_faces(banks, cell, acell, ctxs)
    return solo, tfaces, grid, t1, warm


def near(shown, value):
    """Displayed 1-decimal cell vs re-derived value."""
    try:
        return abs(float(shown) - value) <= 0.05 + 1e-9
    except ValueError:
        return shown == "-"


def ttft_band(v):
    """The report's own TTFT bands (the 'How responsive is this?'
    table): <0.5 instant, <2 responsive, <5 noticeable, <10 slow,
    else frustrating."""
    if v is None:
        return "-"
    if v < 0.5:
        return "**instant**"
    if v < 2:
        return "responsive"
    if v < 5:
        return "noticeable"
    if v < 10:
        return "slow"
    return "frustrating"


def hit_proof(w):
    """The warm twin's hit proof: any prefix/external counter hit."""
    if not w:
        return "-"
    cb = w.get("cache") or {}
    return ("hit" if (cb.get("prefix_cache_hits", 0)
                      + cb.get("external_hits", 0)) > 0 else "miss")


def itl_cells(d):
    """(p50 med, p90 max) of a conc face's per-request ITLs (the
    generator's itl_agg spec: median of p50s as a sorted pick, max of
    per-request p90s)."""
    rs = [r for r in d.get("requests", [])
          if r.get("itl_ms_p50") is not None and not r.get("error")]
    if not rs:
        return None, None
    p50s = sorted(r["itl_ms_p50"] for r in rs)
    return p50s[len(p50s) // 2], max(r["itl_ms_p90"] for r in rs)


def ctx_label(ctx):
    return "{} ({}K)".format(ctx, ctx // 1024)


def check_tftt_table(slug, banks, cell, solo, warm, grid):
    """The '## Time to first token' table: solo/warm/@c8 TTFT cells +
    the class bands, exact displayed strings."""
    path = os.path.join(ROOT, REPORTS, slug + ".md")
    with open(path, encoding="utf-8") as fh:
        rows = parse_md_table(fh.read(), "| Context | Solo (s) | class |")
    if rows is None:
        return fail("{}: no TTFT table".format(slug))
    bad = nrow = 0
    has_warm = any(warm.values())
    for row in rows:
        if not row[0].endswith("K)"):
            continue
        nrow += 1
        ctx = int(row[0].split(" ")[0])
        exp = {}
        f = solo.get(ctx)
        w = warm.get(ctx)
        exp["solo"] = ttft_str(f["ttft_s"]) if f else "-"
        exp["sclass"] = ttft_band(f["ttft_s"]) if f else "-"
        vals = [exp["solo"], exp["sclass"]]
        if has_warm:
            exp["warm"] = ttft_str(w["ttft_s"]) if w else "-"
            exp["proof"] = hit_proof(w)
            vals += [exp["warm"], exp["proof"]]
        c8 = grid.get(ctx, {}).get(8)
        exp["c8m"] = ttft_str(c8["ttft_mean_s"]) if cok(c8) else "-"
        exp["c8w"] = ttft_str(c8["ttft_max_s"]) if cok(c8) else "-"
        exp["c8class"] = ttft_band(c8["ttft_max_s"]) if cok(c8) else "-"
        vals += [exp["c8m"], exp["c8w"], exp["c8class"]]
        for k, v, s in zip(exp, vals, row[1:]):
            if s != v:
                bad += fail("{} c{} TTFT: {} shows {!r}, artifacts "
                            "say {!r}".format(slug, ctx, k, s, v))
    ok("{}: TTFT table traces ({} rungs)".format(slug, nrow))
    return bad


def check_ctx_sweep(slug, cell, solo, tfaces, grid, t1, warm):
    """The '### Context sweep (solo, temperature 0.0)' detail table:
    TTFT (2-dec), warm, prefill, decode, tok/step, ITL percentiles,
    decode@t1.0 -- exact displayed strings, dashes included."""
    path = os.path.join(ROOT, REPORTS, slug + ".md")
    with open(path, encoding="utf-8") as fh:
        rows = parse_md_table(fh.read(), "| Context | TTFT (s) |")
    if rows is None:
        print("SKIP {}: no context-sweep table".format(slug))
        return 0
    bad = nrow = 0
    t1col = None
    for row in rows:
        if not row[0].endswith("K)"):
            continue
        nrow += 1
        ctx = int(row[0].split(" ")[0])
        if t1col is None:
            t1col = "Decode @ t1.0" in row
        f = solo.get(ctx)
        w = warm.get(ctx)
        exp = [ttft_str_2(f["ttft_s"]) if f else "-"]
        if any(warm.values()):
            exp.append("{:.2f}".format(w["ttft_s"]) if w else "-")
        exp += [
            "{:,.0f}".format(f["ctx"] / f["ttft_s"]) if f else "-",
            "{:.1f}".format(f["max_tokens"] / (f["total_s"] - f["ttft_s"]))
            if f else "-",
            "{:.2f}".format(f["max_tokens"] / f["n_stream_chunks"])
            if f and f.get("n_stream_chunks") else "-",
        ]
        for k in ("itl_ms_p50", "itl_ms_p90", "itl_ms_p99"):
            exp.append("{:.1f}".format(f[k]) if f else "-")
        if t1col:
            d1 = t1.get(ctx)
            exp.append("{:.1f}".format(d1["per_user_mean_tps"])
                       if cok(d1) else "-")
        for k, v, s in zip(range(len(exp)), exp, row[1:]):
            if s != v:
                bad += fail("{} c{} sweep: col {} shows {!r}, artifacts "
                            "say {!r}".format(slug, ctx, k + 1, s, v))
    ok("{}: context sweep traces ({} rungs)".format(slug, nrow))
    return bad


def check_conc_sweeps(slug, cell, grid):
    """Every '### Concurrency sweep -- <ctx> context' detail table:
    TTFT mean/max, per-user mean/worst, aggregate, scaling eff vs the
    n1 base, ITL p50 med / p90 max -- exact strings; the FACE_FAIL
    row form included."""
    path = os.path.join(ROOT, REPORTS, slug + ".md")
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    bad = ntab = 0
    for hm in re.finditer(
            r"### Concurrency sweep — (\d+) \((\d+)K\) context", text):
        ntab += 1
        ctx = int(hm.group(1))
        rows = parse_md_table(text[hm.end():],
                              "| Concurrency | TTFT mean (s) |")
        ng = grid.get(ctx, {})
        if rows is None:
            bad += fail("{} c{}: conc-sweep table missing".format(
                slug, ctx))
            continue
        base = ng.get(1)
        base_agg = base["agg_tps_wall"] if cok(base) else None
        for row in rows:
            m = re.match(r"\d+", row[0])
            if not m:
                continue
            n = int(row[0])
            d = ng.get(n)
            if not cok(d):
                exp = ["-", "FACE_FAIL ({})".format(
                    d.get("n_fail", "?") if d else "?")] + ["-"] * 6
            else:
                p50, p90 = itl_cells(d)
                eff = ("{:.0f}%".format(
                    100 * d["agg_tps_wall"] / (n * base_agg))
                    if base_agg else "-")
                exp = [ttft_str(d["ttft_mean_s"]),
                       ttft_str(d["ttft_max_s"]),
                       "{:.1f}".format(d["per_user_mean_tps"]),
                       "{:.1f}".format(d["per_user_min_tps"]),
                       "{:.0f}".format(d["agg_tps_wall"]), eff,
                       "{:.1f}".format(p50) if p50 is not None else "-",
                       "{:.1f}".format(p90) if p90 is not None else "-"]
            for k, (v, s) in enumerate(zip(exp, row[1:])):
                if s != v:
                    bad += fail("{} c{} n{}: col {} shows {!r}, artifacts "
                                "say {!r}".format(slug, ctx, n, k + 2,
                                                  s, v))
    if ntab:
        ok("{}: conc sweep tables trace ({} rungs)".format(slug, ntab))
    else:
        print("SKIP {}: no conc-sweep tables".format(slug))
    return bad


def check_temp_table(slug, tfaces):
    """The '## Temperature analysis' table (spec cells only; the
    generator gates it on cfg[temps] and banked s8192 faces): per
    temp -- TTFT 2-dec, decode 1-dec (max_tokens / decode window),
    tok/step 2-dec, ITL p50/p90 1-dec, dashes for missing faces --
    plus the fixed-template interpretation sentence re-derived as an
    exact string (the fall percentage, both tok/s, both tok/step)."""
    path = os.path.join(ROOT, REPORTS, slug + ".md")
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    hm = re.search(r"## Temperature analysis", text)
    if not hm:
        print("SKIP {}: no temperature section".format(slug))
        return 0
    rows = parse_md_table(text[hm.end():], "| Temp | TTFT (s) |")
    if rows is None:
        print("SKIP {}: no temperature table".format(slug))
        return 0
    bad = nrow = 0
    for row in rows:
        if not re.match(r"^[01]\.\d$", row[0]):
            continue
        nrow += 1
        f = tfaces.get(row[0])
        dw = f["total_s"] - f["ttft_s"] if f else 0
        exp = [
            "{:.2f}".format(f["ttft_s"]) if f else "-",
            "{:.1f}".format(f["max_tokens"] / dw) if f and dw > 0 else "-",
            "{:.2f}".format(f["max_tokens"] / f["n_stream_chunks"])
            if f and f.get("n_stream_chunks") else "-",
            "{:.1f}".format(f["itl_ms_p50"]) if f else "-",
            "{:.1f}".format(f["itl_ms_p90"]) if f else "-",
        ]
        for k, (v, s) in enumerate(zip(exp, row[1:])):
            if s != v:
                bad += fail("{} t{} temp: col {} shows {!r}, artifacts "
                            "say {!r}".format(slug, row[0], k + 2, s, v))
    t0f, t1f = tfaces.get("0.0"), tfaces.get("1.0")
    if t0f and t1f:
        w0 = t0f["total_s"] - t0f["ttft_s"]
        w1 = t1f["total_s"] - t1f["ttft_s"]
        if w0 > 0 and t0f["max_tokens"] / w0 > 0:
            d0 = t0f["max_tokens"] / w0
            d1 = (t1f["max_tokens"] / w1) if w1 > 0 else 0.0
            s0 = (t0f["max_tokens"] / t0f["n_stream_chunks"]
                  if t0f.get("n_stream_chunks") else 0.0)
            s1 = (t1f["max_tokens"] / t1f["n_stream_chunks"]
                  if t1f.get("n_stream_chunks") else 0.0)
            want = ("*Interpretation:* decode falls {:.0f}% from t0.0 "
                    "({:.1f} tok/s, {:.2f} tok/step) to t1.0 ({:.1f} "
                    "tok/s, {:.2f} tok/step) — hotter sampling lowers "
                    "draft acceptance, so fewer speculative tokens ride "
                    "each step; the target distribution stays exact at "
                    "every temperature.".format(
                        100 * (1 - d1 / d0), d0, s0, d1, s1))
            if want not in text:
                bad += fail("{}: temperature interpretation sentence "
                            "does not re-derive from the t0.0/t1.0 "
                            "faces".format(slug))
    ok("{}: temperature table traces ({} temps)".format(slug, nrow))
    return bad


def bank_src(b):
    """The generator pool_of's source label for a bank dir (e.g.
    2026-11-29-p649-r287-complete -> r287; the p637 legacy renames)."""
    src = os.path.basename(b.rstrip("/"))
    for pat in ("-reports", "-conc", "-gemma128k", "-mxkv-lmcfree",
                "-complete"):
        src = src.replace(pat, "")
    seg = src.split("-")
    seg = seg[3:] if len(seg) > 3 else seg
    if seg and seg[0] in ("p647", "p649"):
        seg = seg[1:]
    src = "-".join(seg) or "banked"
    return {"p637b": "r139", "p637": "r138"}.get(src, src)


def pool_of_src(banks, cell):
    """(pool, src) mirroring the generator's pool_of chain exactly:
    the completion bank (banks[0]) absolute precedence, then the
    cell's OWNER bank (conc-file preference, dir fallback); per bank
    the posture kv_pool_tokens line ('X posture'), else the serve.log
    'XPU KV cache size: N tokens' echo ('X serve.log')."""
    chain = [banks[0]] if banks else []
    ob = owner_bank(banks, cell, "conc")
    if not ob:
        for b in banks[1:]:
            if os.path.isdir(os.path.join(ROOT, b, cell)):
                ob = b
                break
    if ob and ob not in chain:
        chain.append(ob)
    for b in chain:
        src = bank_src(b)
        p = os.path.join(ROOT, b, cell, "posture.txt")
        if os.path.isfile(p):
            with open(p, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.startswith("kv_pool_tokens="):
                        v = int(line.split("=", 1)[1].strip())
                        if v > 0:
                            return v, "{} posture".format(src)
                    if "POOL_PARSE_FAIL" in line or "BOOT_FAIL" in line:
                        break
        log = os.path.join(ROOT, b, cell, "serve.log")
        if os.path.isfile(log):
            with open(log, encoding="utf-8", errors="replace") as fh:
                m = POOL_RE.search(fh.read())
            if m:
                return int(m.group(1).replace(",", "")), \
                    "{} serve.log".format(src)
    return None, ""


def cell_outcome(banks, cell):
    """The cell's banked outcome.txt (first footer bank holding it)."""
    for b in banks:
        p = os.path.join(ROOT, b, cell, "outcome.txt")
        if os.path.isfile(p):
            with open(p, encoding="utf-8", errors="replace") as fh:
                return fh.read().strip()
    return "MISSING"


def reqlab(n):
    """The generator's _reqlab."""
    return "1 request" if n == 1 else "{} requests".format(n)


def check_annex_section(slug, banks, cell, grid):
    """The gemma reports' '## 128K annex' section: the posture table
    (pool + source, contexts measured, cell outcome), the 131072-
    token point table (per-face TTFT/per-user/agg + the t1.0 solo),
    the capacity + interpretation sentences (fixed templates), and
    the same-contexts both-boots table (merged-grid main columns vs
    the annex cell's own faces) -- exact displayed strings."""
    path = os.path.join(ROOT, REPORTS, slug + ".md")
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    hm = re.search(r"## \d+K annex", text)
    acell = ANNEX_CELLS.get(cell)
    if not hm or not acell:
        print("SKIP {}: no annex section".format(slug))
        return 0
    bad = nchk = 0
    agrid = conc_grid(banks, acell)
    actxs = sorted(agrid)
    # posture table
    rows = parse_md_table(text[hm.end():], "| Field | Value |")
    if rows is None:
        bad += fail("{}: annex posture table missing".format(slug))
    else:
        vals = {r[0]: r[1] for r in rows if len(r) >= 2}
        apool, apool_src = pool_of_src(banks, acell)
        want_pool = ("{:,} tokens ({})".format(apool, apool_src)
                     if apool else "not parsed")
        want_ctxs = ", ".join("{}K".format(c // 1024)
                              for c in actxs) or "-"
        want_out = cell_outcome(banks, acell)
        for key, want in (("KV pool (annex boot)", want_pool),
                          ("Contexts measured", want_ctxs),
                          ("Cell outcome", want_out)):
            if vals.get(key) != want:
                bad += fail("{} annex posture: {} shows {!r}, artifacts "
                            "say {!r}".format(slug, key, vals.get(key),
                                              want))
        nchk += 1
        ok("{}: annex posture table traces".format(slug))
    # the 131072-token point
    pt = re.search(r"### The 131072-token point", text)
    if pt:
        prows = parse_md_table(text[pt.end():], "| Face (131K) |")
        if prows is None:
            bad += fail("{}: 131072-point table missing".format(slug))
        else:
            ng = agrid.get(131072, {})
            exp = []
            for n in sorted(ng):
                d = ng[n]
                exp.append([reqlab(n), ttft_str(d.get("ttft_mean_s"))
                            if cok(d) else "-",
                            "{:.1f}".format(d["per_user_mean_tps"])
                            if cok(d) else "-",
                            "{:.0f}".format(d["agg_tps_wall"])
                            if cok(d) else "-"])
            t1f = None
            for b in banks:
                p = os.path.join(ROOT, b, acell,
                                 "p139_conc_{}_c131072_n1_t1.0.json"
                                 .format(acell))
                if os.path.isfile(p):
                    t1f = load_json(p)
                    break
            if cok(t1f):
                exp.append(["1 request (t1.0)",
                            ttft_str(t1f["ttft_mean_s"]),
                            "{:.1f}".format(t1f["per_user_mean_tps"]),
                            "{:.0f}".format(t1f["agg_tps_wall"])])
            got = [r for r in prows if r[0] and not set(r[0]) <= {"-"}]
            if got != exp:
                bad += fail("{}: 131072-point table shows {} rows, "
                            "artifacts re-derive {} rows {}".format(
                                slug, len(got), len(exp),
                                "(mismatch)" if got[:1] == exp[:1]
                                else "starting {!r} vs {!r}".format(
                                    got[:1], exp[:1])))
            else:
                nchk += 1
                ok("{}: annex 131072-point table traces ({} faces)"
                   .format(slug, len(exp)))
        # capacity + interpretation sentences (exact substrings)
        cd = {n: d for n, d in agrid.get(131072, {}).items() if cok(d)}
        cap128 = apool // (131072 + 664) if apool else None
        if cap128 is not None:
            want_cap = ("A full-length session occupies ctx + 664 tokens, "
                        "so this boot holds **{} full-length sessions "
                        "(pool {:,} // 131072 + 664)**; the sweep measured "
                        "{} at 131072 — higher concurrencies exceed the "
                        "pool by design and are banked as `KV_CAP` rows, "
                        "not failures.".format(
                            cap128, apool,
                            " and ".join(reqlab(n) for n in sorted(cd))
                            or "no green faces"))
            if want_cap not in text:
                bad += fail("{}: annex capacity sentence does not "
                            "re-derive".format(slug))
            else:
                nchk += 1
        d1 = cd.get(1)
        if d1:
            ref = agrid.get(32768, {}).get(1)
            reftxt = ""
            if cok(ref) and ref["per_user_mean_tps"] > 0:
                reftxt = (" — {:.0f}% of the 32K figure; the cost of "
                          "128K is KV residency and prefill, not "
                          "decode".format(
                              100 * d1["per_user_mean_tps"]
                              / ref["per_user_mean_tps"]))
            want_i = ("*Interpretation:* a single 128K request streams "
                      "{:.1f} tok/s with a {} first-token wait{} — cold "
                      "prefill of the whole prompt dominates; interactive "
                      "turns on cached prefixes pay only the new tokens."
                      .format(d1["per_user_mean_tps"],
                              ttft_str(d1["ttft_mean_s"]), reftxt))
            if want_i not in text:
                bad += fail("{}: annex interpretation sentence does not "
                            "re-derive".format(slug))
            else:
                nchk += 1
    # same-contexts, both boots
    sc = re.search(r"### Same contexts, both boots", text)
    if sc:
        srows = parse_md_table(text[sc.end():],
                               "| Context | solo speed, maxlen 40960 |")
        if srows is None:
            bad += fail("{}: same-contexts table missing".format(slug))
        else:
            shared = [c for c in actxs if c in grid
                      and any(cok(d) for d in grid[c].values())]
            exp = []
            for c in shared:
                m1, a1 = grid[c].get(1), agrid[c].get(1)
                m8, a8 = grid[c].get(8), agrid[c].get(8)
                exp.append([c, "{:.1f}".format(m1["per_user_mean_tps"])
                            if cok(m1) else "-",
                            "{:.1f}".format(a1["per_user_mean_tps"])
                            if cok(a1) else "-",
                            ttft_str(m1["ttft_mean_s"]) if cok(m1) else "-",
                            ttft_str(a1["ttft_mean_s"]) if cok(a1) else "-",
                            "{:.1f}".format(m8["per_user_mean_tps"])
                            if cok(m8) else "-",
                            "{:.1f}".format(a8["per_user_mean_tps"])
                            if cok(a8) else "-"])
            got = [[int(r[0].split(" ")[0])] + r[1:]
                   for r in srows if r[0].endswith("K)")]
            if got != exp:
                first = next((i for i, (g, e) in enumerate(zip(got, exp))
                              if g != e), None)
                bad += fail("{}: same-contexts table row {} shows {!r}, "
                            "artifacts say {!r}".format(
                                slug, first, got[first] if first is not None
                                else got, exp[first] if first is not None
                                else exp))
            else:
                nchk += 1
                ok("{}: annex same-contexts table traces ({} rungs)"
                   .format(slug, len(exp)))
            pairs = [(grid[c].get(1), agrid[c].get(1)) for c in shared]
            pairs = [(m["per_user_mean_tps"], a["per_user_mean_tps"])
                     for m, a in pairs if cok(m) and cok(a)]
            if pairs:
                worst = max(abs(m - a) / max(m, 1e-9) for m, a in pairs)
                want_ag = ("Two boots, one lane: the shared contexts agree "
                           "within {:.0f}% on solo speed (worst relative "
                           "delta) — the maxlen change costs nothing at "
                           "short context; what it buys is the 128K point "
                           "above.".format(100 * worst))
                if want_ag not in text:
                    bad += fail("{}: annex agreement sentence does not "
                                "re-derive".format(slug))
                else:
                    nchk += 1
    return bad


CTX_LADDER = [1024, 8192, 32768, 65536, 131072]

USE_CASES = [
    ("Interactive chat", 8192, 10.0, 15.0),
    ("Long-context assistant (RAG)", 32768, 10.0, 15.0),
    ("Document processing (batch)", None, None, 15.0),
]


def ctx_axis(ctxs):
    """The generator's _ctx_axis: canonical-ladder expansion — when
    every measured context is a rung, the rows cover the whole ladder
    up to the highest measured one."""
    xs = sorted(set(ctxs))
    if len(xs) > 1 and all(c in CTX_LADDER for c in xs):
        xs = [c for c in CTX_LADDER if c <= max(xs)]
    return xs


def uc_verdict(cd, ttft_bar, speed_bar):
    """The generator's uc_verdict mirror: (cap, note) from the green
    faces' threshold checks, with the between-points linear estimate
    when exactly one bar breaks at the next concurrency."""
    ns = sorted(cd)
    ok = {n: ((ttft_bar is None or cd[n]["ttft_max_s"] < ttft_bar),
              cd[n]["per_user_mean_tps"] >= speed_bar) for n in ns}
    hold = [n for n in ns if all(ok[n])]
    if not hold:
        return 0, ("thresholds exceeded at concurrency 1 - "
                   "not recommended")
    cap = max(hold)
    nxt = min((n for n in ns if n > cap), default=None)
    if nxt is None:
        return cap, None
    t_ok, s_ok = ok[nxt]
    if s_ok or t_ok:
        d0, d1 = cd[cap], cd[nxt]
        if not s_ok:
            v0, v1 = d0["per_user_mean_tps"], d1["per_user_mean_tps"]
            bar = speed_bar
        else:
            v0, v1 = d0["ttft_max_s"], d1["ttft_max_s"]
            bar = ttft_bar
        if v0 != v1:
            est = cap + (v0 - bar) / (v0 - v1) * (nxt - cap)
            est = max(cap, min(nxt, est))
            return cap, ("~{} concurrent requests (estimated between "
                         "the measured {} and {} points)".format(
                             int(est), cap, nxt))
    return cap, ("{} concurrent requests (measured; the next point, "
                 "concurrency {}, exceeds the bars)".format(cap, nxt))


def check_capacity(slug, banks, cell, solo, grid):
    """The '## Capacity analysis' section: every use-case table (TTFT
    worst + per-user rows with their threshold marks, the @-columns =
    the green conc levels) + the capacity-limit verdict line, and the
    KV-pool whole-pool bound (intro line, the per-rung capacity table
    with the annex-pool substitution, the annex note) -- exact
    displayed strings."""
    path = os.path.join(ROOT, REPORTS, slug + ".md")
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    if "## Capacity analysis" not in text:
        print("SKIP {}: no capacity section".format(slug))
        return 0
    bad = nchk = 0
    pool, pool_src = pool_of_src(banks, cell)
    acell = ANNEX_CELLS.get(cell)
    apoolm = pool_of_src(banks, acell)[0] if acell else None
    annex_ctxs = set()
    if acell:
        mgrid = conc_grid(banks, cell)
        for c in conc_grid(banks, acell):
            if c not in mgrid:
                annex_ctxs.add(c)
        msolo = solo_faces(banks, cell, "0.0")
        for c in solo_faces(banks, acell, "0.0"):
            if c not in msolo:
                annex_ctxs.add(c)
    allctx = ctx_axis(set(solo) | set(grid))
    if not allctx or not pool:
        return bad
    lastc = max(allctx)
    for name, uctx_c, ttft_bar, speed_bar in USE_CASES:
        uctx = uctx_c if uctx_c is not None else lastc
        cd = {n: d for n, d in grid.get(uctx, {}).items() if cok(d)}
        header = "### {} ({}K context)".format(name, uctx // 1024)
        if not cd:
            if header in text:
                bad += fail("{}: {} section rendered without green "
                            "faces".format(slug, name))
            continue
        if header not in text:
            bad += fail("{}: {} section missing (green faces at {}K)"
                        .format(slug, name, uctx // 1024))
            continue
        nchk += 1
        want_thr = "Thresholds: {}.".format(" · ".join(
            (["TTFT < {:g}s".format(ttft_bar)]
             if ttft_bar is not None else []) +
            ["speed >= {:g} tok/s".format(speed_bar)]))
        if want_thr not in text:
            bad += fail("{}: {} thresholds line {!r} missing".format(
                slug, name, want_thr))
        rows = parse_md_table(text.split(header, 1)[1],
                              "| Metric | @ 1 |")
        if rows is None:
            bad += fail("{}: {} metric table missing".format(slug, name))
            continue
        ns = sorted(cd)
        exp_t = ["TTFT worst user (s)"]
        exp_s = ["Per-user mean speed (tok/s)"]
        for n in ns:
            d = cd[n]
            bad_t = ttft_bar is not None and d["ttft_max_s"] >= ttft_bar
            bad_s = d["per_user_mean_tps"] < speed_bar
            exp_t.append(ttft_str(d["ttft_max_s"])
                         + (" *(exceeded)*" if bad_t else ""))
            exp_s.append("{:.1f}".format(d["per_user_mean_tps"])
                         + (" *(below)*" if bad_s else ""))
        got = [r for r in rows if r[0].startswith(("TTFT worst",
                                                   "Per-user mean"))]
        if got != [exp_t, exp_s]:
            bad += fail("{}: {} metric rows show {}, artifacts "
                        "re-derive {}".format(slug, name, got,
                                              [exp_t, exp_s]))
        else:
            nchk += 1
        cap, note = uc_verdict(cd, ttft_bar, speed_bar)
        want_cap = "**Capacity limit: {}**".format(
            note if note else "{} concurrent requests".format(cap))
        if want_cap not in text:
            bad += fail("{}: {} capacity line {!r} not found".format(
                slug, name, want_cap))
        else:
            nchk += 1
    # KV pool (the whole-pool bound)
    want_intro = ("This boot exposed a KV pool of **{} tokens** ({}). A "
                  "session occupies ctx + {} (output + scheduler slack), "
                  "so the pool holds:".format(
                      "{:,}".format(pool), pool_src, 664))
    if want_intro not in text:
        bad += fail("{}: KV-pool intro line does not re-derive "
                    "(pool {}, src {})".format(slug, pool, pool_src))
    else:
        nchk += 1
    krows = parse_md_table(text.split("### KV pool (the whole-pool bound)",
                                      1)[1],
                           "| Context | Pool capacity (sessions) |")
    if krows is None:
        bad += fail("{}: KV-pool capacity table missing".format(slug))
    else:
        exp = []
        for c in allctx:
            p = apoolm if (c in annex_ctxs and apoolm) else pool
            fit = p // (c + 664)
            measured = max([n for n, d in grid.get(c, {}).items()
                            if cok(d)] or [0])
            exp.append(["{} ({:d}K)".format(c, c // 1024),
                        "{:,}".format(fit),
                        "{} (green)".format(measured) if measured else "-",
                        "yes" if fit >= 8 else
                        ("marginal" if fit >= 4 else "no")])
        got = [r for r in krows if r[0].endswith("K)")]
        if got != exp:
            first = next((i for i, (g, e) in enumerate(zip(got, exp))
                          if g != e), None)
            bad += fail("{}: KV-pool table row {} shows {!r}, artifacts "
                        "say {!r}".format(
                            slug, first,
                            got[first] if first is not None else got,
                            exp[first] if first is not None else exp))
        else:
            nchk += 1
        if annex_ctxs:
            want_note = ("*The {} row's pool is the annex boot's "
                         "({} tokens) — the main boot's pool cannot hold "
                         "that context.*".format(
                             ", ".join("{}K".format(c // 1024)
                                       for c in sorted(annex_ctxs)),
                             "{:,}".format(apoolm)))
            if want_note not in text:
                bad += fail("{}: KV-pool annex note does not "
                            "re-derive".format(slug))
            else:
                nchk += 1
    if nchk:
        ok("{}: capacity section traces ({} checks)".format(slug, nchk))
    return bad


def speed_band(v):
    """The generator's speed_class bands (the 'How fast is this?'
    table): <15 slow, <25 acceptable, <50 fast, else **very fast**."""
    if v is None:
        return "-"
    if v < 15:
        return "slow"
    if v < 25:
        return "acceptable"
    if v < 50:
        return "fast"
    return "**very fast**"


def fmt_hourly(tps):
    """The generator's _fmt_hourly: tokens/hour at human precision
    (2-dec M or K above the divisors, raw below 1K)."""
    v = tps * 3600
    for unit, div in (("M", 1e6), ("K", 1e3)):
        if v >= div:
            return "{:.2f} {} tokens/hour".format(v / div, unit)
    return "{} tokens/hour".format(v)


def cache_hit(w):
    """The generator's warm_face cache_hit flag."""
    if not w:
        return False
    cb = w.get("cache") or {}
    hits = sum(int(cb.get(k) or 0)
               for k in ("prefix_cache_hits", "external_hits"))
    return hits > 0


def check_exec_summary(slug, banks, cell, solo, tfaces, grid, t1,
                       warm):
    """The '## Executive summary' key-findings table: the derived
    headline rows (generation speed span, TTFT span, the warm-twin
    span, peak solo speed + class, peak system throughput + hourly
    figure, throughput scaling) and the '## Use case guidance' table
    (the capacity verdicts incl. the solo-only and not-measured
    forms) -- exact displayed strings."""
    path = os.path.join(ROOT, REPORTS, slug + ".md")
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    hm = re.search(r"## Executive summary", text)
    if not hm:
        print("SKIP {}: no executive summary".format(slug))
        return 0
    bad = nchk = 0
    allctx = ctx_axis(set(solo) | set(grid))
    if not allctx:
        print("SKIP {}: no measured rungs".format(slug))
        return 0
    firstc, lastc = min(allctx), max(allctx)
    rows = parse_md_table(text[hm.end():], "| Metric | Result |")
    vals = {r[0]: r[1] for r in rows} if rows else {}
    # generation speed span + TTFT span (firstc/lastc solo faces)
    if solo.get(firstc) and solo.get(lastc):
        want = "{:.1f} tok/s ({}K) → {:.1f} tok/s ({}K)".format(
            solo[firstc]["max_tokens"] /
            (solo[firstc]["total_s"] - solo[firstc]["ttft_s"]),
            firstc // 1024,
            solo[lastc]["max_tokens"] /
            (solo[lastc]["total_s"] - solo[lastc]["ttft_s"]),
            lastc // 1024)
        if vals.get("Generation speed, single request") != want:
            bad += fail("{}: gen-speed span {!r} != {!r}".format(
                slug, vals.get("Generation speed, single request"), want))
        else:
            nchk += 1
        want = "{} ({}K) → {} ({}K)".format(
            ttft_str(solo[firstc]["ttft_s"]), firstc // 1024,
            ttft_str(solo[lastc]["ttft_s"]), lastc // 1024)
        if vals.get("TTFT, single request") != want:
            bad += fail("{}: TTFT span {!r} != {!r}".format(
                slug, vals.get("TTFT, single request"), want))
        else:
            nchk += 1
    # warm-twin span (cache-hit warm faces only)
    wgd = {c: w for c, w in warm.items() if w and cache_hit(w)}
    if wgd:
        want = ("{} ({}K) → {} ({}K) — re-sent byte-identical "
                "prompts, cache-hit-proved".format(
                    ttft_str(wgd[min(wgd)]["ttft_s"]), min(wgd) // 1024,
                    ttft_str(wgd[max(wgd)]["ttft_s"]), max(wgd) // 1024))
        if vals.get("TTFT warm (prefix-cached twin)") != want:
            bad += fail("{}: warm span {!r} != {!r}".format(
                slug, vals.get("TTFT warm (prefix-cached twin)"), want))
        else:
            nchk += 1
    # peak per-user speed (solo)
    if solo:
        pk = max(solo.values(), key=lambda f: f["max_tokens"] /
                 max(f["total_s"] - f["ttft_s"], 1e-9))
        pv = pk["max_tokens"] / (pk["total_s"] - pk["ttft_s"])
        want = "**{:.1f} tok/s** @ {}K ctx ({})".format(
            pv, pk["ctx"] // 1024, speed_band(pv))
        if vals.get("Peak per-user speed (solo)") != want:
            bad += fail("{}: peak solo {!r} != {!r}".format(
                slug, vals.get("Peak per-user speed (solo)"), want))
        else:
            nchk += 1
    # peak system throughput + scaling
    peaks = [(d["agg_tps_wall"], c, n) for c, ng in grid.items()
             for n, d in ng.items() if cok(d)]
    if peaks:
        pagg, pc, pn = max(peaks)
        want = ("**{:.0f} tok/s** @ {} concurrent, {}K ctx — ≈ {}"
                .format(pagg, pn, pc // 1024, fmt_hourly(pagg)))
        if vals.get("Peak system throughput") != want:
            bad += fail("{}: peak throughput {!r} != {!r}".format(
                slug, vals.get("Peak system throughput"), want))
        else:
            nchk += 1
        base = grid.get(pc, {}).get(1)
        if cok(base) and pn > 1:
            want = ("{:.1f}x ({:.0f}% of ideal linear)".format(
                pagg / base["agg_tps_wall"],
                100 * pagg / (pn * base["agg_tps_wall"])))
            key = "Throughput scaling (1 → {}, {}K ctx)".format(
                pn, pc // 1024)
            if vals.get(key) != want:
                bad += fail("{}: scaling {!r} != {!r}".format(
                    slug, vals.get(key), want))
            else:
                nchk += 1
    # use-case guidance table
    gu = re.search(r"## Use case guidance", text)
    if gu:
        grows = parse_md_table(text[gu.end():], "| Use case | Context |")
        if grows is None:
            bad += fail("{}: use-case guidance table missing".format(slug))
        else:
            exp = []
            for name, uctx_c, ttft_bar, speed_bar in USE_CASES:
                uctx = uctx_c if uctx_c is not None else lastc
                thresh = []
                if ttft_bar is not None:
                    thresh.append("TTFT < {:g}s".format(ttft_bar))
                thresh.append("speed >= {:g} tok/s".format(speed_bar))
                cd = {n: d for n, d in grid.get(uctx, {}).items()
                      if cok(d)}
                if cd:
                    cap, note = uc_verdict(cd, ttft_bar, speed_bar)
                    verdict = (note if note else
                               "{} concurrent requests".format(cap))
                elif uctx in solo:
                    f = solo[uctx]
                    dv = f["max_tokens"] / (f["total_s"] - f["ttft_s"])
                    t_ok = (ttft_bar is None or
                            f["ttft_s"] < ttft_bar)
                    s_ok = dv >= speed_bar
                    verdict = ("1 request (solo meets the bars; "
                               "concurrency not measured here)"
                               if t_ok and s_ok else
                               "solo already below the bars - "
                               "not recommended")
                else:
                    verdict = "not measured at {}K".format(uctx // 1024)
                exp.append([name, "{}K".format(uctx // 1024),
                            " · ".join(thresh), verdict])
            got = [r for r in grows
                   if r[0] in ("Interactive chat",
                               "Long-context assistant (RAG)",
                               "Document processing (batch)")]
            if got != exp:
                first = next((i for i, (g, e) in enumerate(zip(got, exp))
                              if g != e), None)
                bad += fail("{}: guidance row {} shows {!r}, artifacts "
                            "say {!r}".format(
                                slug, first,
                                got[first] if first is not None else got,
                                exp[first] if first is not None else exp))
            else:
                nchk += 1
    ok("{}: executive summary traces ({} checks)".format(slug, nchk))
    return bad


def check_sys_tp(slug, grid):
    """The '## System throughput' highlight table (the agg-ctx chart's
    carrier, r340): the peak row (the max agg over every green conc
    face, tuple-max on (agg, ctx, n)) plus the saturated-burst rows
    (8K/32K/128K x n4/n8, present-when-green), every cell the
    generator's own derivation re-derived from the same faces -- the
    last untraced measured table class on the lane pages (the r338
    census's coverage defect, found by the r340 table census). Also
    the tokens/hour prose line (fmt_hourly on the RAW peak)."""
    path = os.path.join(ROOT, REPORTS, slug + ".md")
    with open(path, encoding="utf8") as fh:
        text = fh.read()
    hm = re.search(r"## System throughput", text)
    if not hm:
        return 0
    peaks = [(d["agg_tps_wall"], c, n) for c, ng in grid.items()
             for n, d in ng.items() if cok(d)]
    bad = 0
    if not peaks:
        return 0
    pagg, pc, pn = max(peaks)
    rows = parse_md_table(text[hm.end():],
                         "| Condition | Aggregate throughput |")
    if rows is None:
        return fail("{}: no System throughput table".format(slug))
    exp = [["Peak ({}K, {} req)".format(pc // 1024, pn),
            "{:.0f} tok/s".format(pagg)]]
    for c in (8192, 32768, 131072):
        for n in (4, 8):
            d = grid.get(c, {}).get(n)
            if cok(d):
                exp.append(["{}K ctx, {} req".format(c // 1024, n),
                            "{:.0f} tok/s".format(d["agg_tps_wall"])])
    if rows != exp:
        first = next((i for i, (g, e) in enumerate(zip(rows, exp))
                      if g != e), None)
        bad += fail("{}: system-throughput row {} shows {!r}, "
                    "artifacts say {!r}".format(
                        slug, first,
                        rows[first] if first is not None else rows,
                        exp[first] if first is not None else exp))
    else:
        ok("{}: system-throughput table traces ({} rows)".format(
            slug, len(exp)))
    prose = ("At the peak point this configuration produces "
             "approximately **{}** — the number that matters for batch "
             "workloads (document processing, synthetic-data generation, "
             "offline analysis).").format(fmt_hourly(pagg))
    if prose not in text[hm.end():]:
        bad += fail("{}: tokens/hour prose {!r} absent or drifted".format(
            slug, prose))
    else:
        ok("{}: tokens/hour prose traces ({})".format(
            slug, fmt_hourly(pagg)))
    return bad


def check_tech_tables(slug, cell, solo, grid):
    """The '## Technical analysis' prose tables: the queue+prefill
    decomposition table (added wait = ttft_mean(n) - ttft_mean(1) at
    n2/n3/n4/n8) + its interpretation sentence, and the per-user prefill
    speed table (ctx/ttft_mean at n1/n4/n8, the n1 solo-face
    fallback) + its interpretation -- exact displayed strings."""
    path = os.path.join(ROOT, REPORTS, slug + ".md")
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    if "## Technical analysis" not in text:
        print("SKIP {}: no technical analysis".format(slug))
        return 0
    bad = nchk = 0
    # queue + prefill decomposition
    qm = re.search(r"### Queue \+ prefill decomposition \(derived\)", text)
    if qm:
        rows = parse_md_table(text[qm.end():],
                              "| Context | added wait @ n2 |")
        if rows is None:
            bad += fail("{}: queue-decomposition table missing".format(
                slug))
        else:
            qmeas = {c for c in grid
                     if cok(grid[c].get(1)) and any(
                         cok(grid[c].get(n)) for n in (2, 3, 4, 8))}
            qxd = ctx_axis([c for c in set(solo) | set(grid)
                            if qmeas and c <= max(qmeas)])
            exp = []
            for c in (qxd or sorted(grid)):
                base = grid.get(c, {}).get(1)
                r = ["{} ({:d}K)".format(c, c // 1024)]
                for n in (2, 3, 4, 8):
                    d = grid.get(c, {}).get(n)
                    # r336 mirror: the generator signs INSIDE the spec
                    # ("{:+.1f} s" -- the pre-r336 "+{:.1f}" rendered
                    # "+-0.3 s") and the table gained the n3 column
                    r.append("{:+.1f} s".format(
                        d["ttft_mean_s"] - base["ttft_mean_s"])
                        if cok(d) and cok(base) else "-")
                exp.append(r)
            got = [r for r in rows if r[0].endswith("K)")]
            if got != exp:
                first = next((i for i, (g, e) in enumerate(zip(got, exp))
                              if g != e), None)
                bad += fail("{}: queue table row {} shows {!r}, artifacts "
                            "say {!r}".format(
                                slug, first,
                                got[first] if first is not None else got,
                                exp[first] if first is not None else exp))
            else:
                nchk += 1
            # interpretation: first/last non-None points of the MAX n
            # series (the generator's qseries[-1] = the largest qns n)
            qns = [n for n in (2, 3, 4, 8) if any(
                cok(grid[c].get(n)) and cok(grid[c].get(1))
                for c in grid)]
            if qns:
                qn = qns[-1]
                qpts = [(c, grid[c][qn]["ttft_mean_s"] -
                         grid[c][1]["ttft_mean_s"])
                        for c in (qxd or sorted(grid))
                        if cok(grid.get(c, {}).get(qn))
                        and cok(grid.get(c, {}).get(1))]
                if len(qpts) >= 2:
                    (qc1, q1), (qc2, q2) = qpts[0], qpts[-1]
                    want = ("*Interpretation:* the loaded-request stagger "
                            "grows from +{:.1f} s at {}K to +{:.1f} s at "
                            "{}K ({} requests) — the context-carrying "
                            "requests serialize behind each other's "
                            "prefill.".format(
                                q1, qc1 // 1024, q2, qc2 // 1024, qn))
                    if want not in text:
                        bad += fail("{}: queue interpretation sentence "
                                    "does not re-derive".format(slug))
                    else:
                        nchk += 1
    # per-user prefill speed
    pm = re.search(r"### Per-user prefill speed", text)
    if pm:
        rows = parse_md_table(text[pm.end():],
                              "| Context | prefill @ n1 (tok/s) |")
        if rows is None:
            bad += fail("{}: prefill table missing".format(slug))
        else:
            pxd = ctx_axis(set(solo) | set(grid))
            exp = []
            for c in pxd:
                cells = ["{} ({:d}K)".format(c, c // 1024)]
                for n in (1, 4, 8):
                    d = grid.get(c, {}).get(n)
                    if cok(d) and d["ttft_mean_s"] > 0:
                        cells.append("{:.0f}".format(c / d["ttft_mean_s"]))
                    elif n == 1 and solo.get(c) and \
                            solo[c].get("ctx") and solo[c]["ttft_s"] > 0:
                        cells.append("{:.0f}".format(
                            solo[c]["ctx"] / solo[c]["ttft_s"]))
                    else:
                        cells.append("-")
                exp.append(cells)
            got = [r for r in rows if r[0].endswith("K)")]
            if got != exp:
                first = next((i for i, (g, e) in enumerate(zip(got, exp))
                              if g != e), None)
                bad += fail("{}: prefill table row {} shows {!r}, "
                            "artifacts say {!r}".format(
                                slug, first,
                                got[first] if first is not None else got,
                                exp[first] if first is not None else exp))
            else:
                nchk += 1
            # interpretation: the peak point over the n1 series incl.
            # the solo-fill (max (c, ctx/ttft) over conc-n1 faces and
            # solo faces)
            pk = None
            for c in pxd:
                d = grid.get(c, {}).get(1)
                if cok(d) and d["ttft_mean_s"] > 0:
                    v = c / d["ttft_mean_s"]
                    if pk is None or v > pk[1]:
                        pk = (c, v)
                elif solo.get(c) and solo[c].get("ctx") \
                        and solo[c]["ttft_s"] > 0:
                    v = solo[c]["ctx"] / solo[c]["ttft_s"]
                    if pk is None or v > pk[1]:
                        pk = (c, v)
            if pk is not None:
                want = ("*Interpretation:* prefill peaks at "
                        "{:,.0f} tok/s ({}K) and eases as context grows "
                        "— chunked prefill batches more work per pass at "
                        "length, trading first-token wait for "
                        "decode-window protection.".format(
                            pk[1], pk[0] // 1024))
                if want not in text:
                    bad += fail("{}: prefill interpretation sentence "
                                "does not re-derive".format(slug))
                else:
                    nchk += 1
    if nchk:
        ok("{}: technical tables trace ({} checks)".format(slug, nchk))
    return bad


def itl_cells_full(d):
    """(p50 med, p90 max, p99 max) of a conc face's per-request ITLs
    (the generator's itl_agg spec extended to the p99)."""
    rs = [r for r in d.get("requests", [])
          if r.get("itl_ms_p50") is not None and not r.get("error")]
    if not rs:
        return None
    p50s = sorted(r["itl_ms_p50"] for r in rs)
    return (p50s[len(p50s) // 2], max(r["itl_ms_p90"] for r in rs),
            max(r["itl_ms_p99"] for r in rs))


def check_itl_span(slug, cell, grid):
    """The '### Inter-token latency' prose paragraph: the solo p50
    span (min p50 + its ctx, max p50) and the worst p99 (max p99 +
    its ctx) over the itl_agg of the grid's green n1 faces -- the
    exact displayed substring."""
    path = os.path.join(ROOT, REPORTS, slug + ".md")
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    im = re.search(r"### Inter-token latency", text)
    if not im:
        print("SKIP {}: no ITL section".format(slug))
        return 0
    pts = []
    for c in sorted(grid):
        d = grid[c].get(1)
        if not cok(d):
            continue
        ia = itl_cells_full(d)
        if ia:
            pts.append((c, ia))
    if not pts:
        print("SKIP {}: no green n1 faces with ITL".format(slug))
        return 0
    lo = min(ia[0] for _c, ia in pts)
    hi = max(ia[2] for _c, ia in pts)
    loc = [c for c, ia in pts if ia[0] == lo][0]
    hic = [c for c, ia in pts if ia[2] == hi][0]
    want = ("Time between consecutive streamed tokens — the smoothness "
            "of streaming. Solo p50 spans **{:.1f} ms** ({}K) to {:.1f} "
            "ms; the worst observed p99 is **{:.0f} ms** ({}K).".format(
                lo, loc // 1024,
                max(ia[0] for _c, ia in pts), hi, hic // 1024))
    if want not in text:
        return fail("{}: ITL span sentence does not re-derive "
                    "(p50 {}-{} / p99 {} over {} rungs)".format(
                        slug, lo, max(ia[0] for _c, ia in pts), hi,
                        len(pts)))
    ok("{}: ITL span traces ({} rungs)".format(slug, len(pts)))
    return 0


def ttft_str_2(v):
    """The context-sweep's fixed 2-decimal TTFT form."""
    return "-" if v is None else "{:.2f}".format(v)


# the invocation's template-path mapping: the banked boots carry the
# rig-side /root/build path; the doc renders the in-tree asset form
# (the PR #191 landing -- the asset IS the same bytes)
TMPL_RIG = "/root/build/chat_template_gemma4.jinja"
TMPL_REPO = "<repo>/assets/chat_template_gemma4.jinja"


def _reqlab(n):
    """The generator's _reqlab (1 stays singular)."""
    return "1 request" if n == 1 else "{} requests".format(n)


# the static prose sentences pinned at the generator's own bytes (the
# fixed strings p139_report emits verbatim on every lane page)
STATIC_PROSE_PINS = [
    ("*Sessions are the whole-pool bound; `--max-num-seqs 64` bounds "
     "the running batch above it. TurboQuant dtypes multiply the pool "
     "up to 3.68x: see the "
     "[KV-cache dtype report](qwen3.8-27b-fp8-kv-cache-dtype.md).*"),
    ("- The r240b 1K t0.0 face runs first after the boot warmup at a "
     "cold spec-verify batch shape — its acceptance (2.8 tok/step) "
     "sits below the family norm (3.8 at 8K); the 8K/32K faces are "
     "the steady reference. Temperature comparisons are within-harness "
     "(r240 sweep vs r240b faces, both reported)."),
    ("- Prefill rate is the client-observed ctx/TTFT; the engine-side "
     "device rate (P6.36 decomposition) is ~2.1–2.9k tok/s at fp8 — "
     "the client view includes chunk drain and the decode-transition "
     "tail."),
]


# r344: the residue prose pinned at full physical-line bytes -- the
# config/identity class (model-identity, test-parameter, and harness
# bullets, the gemma prompt-budget blockquotes) + the hand-annotated
# kv-page and index paragraphs. Each pin is one FULL line,
# prefix-anchored at freeze time (exactly one hit per page); the
# chunk-wrapped adjacent literals reassemble the exact bytes. Any
# edit, re-word, or re-wrap breaks the pin -- a legitimate generator
# regen re-freezes it consciously (provenance: the r343 census's
# 69-line residue, closed at r344).
PROSE_PINS = [
    ('qwen3.8-27b-fp8-k0',
     'This benchmark evaluates **Qwen3.8-27B** (Qwen (Alibaba); 27'
     'B parameters, dense hybrid-GDN) running **FP8 (fp8 checkpoin'
     't, compressed-tensors)** on **2x Intel Arc Pro B70** (32 GB '
     'each, TP2) — the MTP-off ablation of the incumbent.'
     ),
    ('qwen3.8-27b-fp8-k0',
     'Test parameters: context lengths 1K–128K tokens; concurrency'
     ' 1–8; 600 output tokens per request; unique seeded-random pr'
     'ompts (cold prefill, no prefix-cache hits); no speculative d'
     'ecoding; KV cache `fp8_e4m3`; temperature 0.0 with paired 1.'
     '0 faces.'
     ),
    ('qwen3.8-27b-fp8-k0',
     '- Concurrency sweeps: 1/2/3/4/8 at contexts 1K, 8K, 32K, 64K'
     ', 128K — barrier-started simultaneous requests, 600 output t'
     'okens each, temperature 0.0, plus one temperature-1.0 solo f'
     'ace per context.'
     ),
    ('qwen3.8-27b-fp8-k0',
     '- Client-side timing on the rig loopback; TTFT includes the '
     'full engine prefill window (at c=1 queue wait ~0; at c=N the'
     ' TTFT spread IS the queue+prefill stagger).'
     ),
    ('qwen3.8-27b-fp8-k0',
     '- Per-user speed = output tokens / decode window (spec-decod'
     'e aware; with MTP one stream chunk carries multiple accepted'
     ' tokens). Aggregate = n x 600 tokens / wall clock.'
     ),
    ('qwen3.8-27b-fp8-k0',
     '- Metric definitions, UX bands, use-case thresholds and the '
     'honest-limits statement: [METHODOLOGY.md](METHODOLOGY.md).'
     ),
    ('qwen3.8-27b-fp8-k3',
     'This benchmark evaluates **Qwen3.8-27B** (Qwen (Alibaba); 27'
     'B parameters, dense hybrid-GDN) running **FP8 (fp8 checkpoin'
     't, compressed-tensors)** on **2x Intel Arc Pro B70** (32 GB '
     'each, TP2) — the certified incumbent posture.'
     ),
    ('qwen3.8-27b-fp8-k3',
     'Test parameters: context lengths 1K–128K tokens; concurrency'
     ' 1–8; 600 output tokens per request; unique seeded-random pr'
     'ompts (cold prefill, no prefix-cache hits); MTP k3 (probabil'
     'istic drafting); KV cache `fp8_e4m3`; temperature 0.0 with p'
     'aired 1.0 faces.'
     ),
    ('qwen3.8-27b-fp8-k3',
     '- Concurrency sweeps: 1/2/3/4/8 at contexts 1K, 8K, 32K, 64K'
     ', 128K — barrier-started simultaneous requests, 600 output t'
     'okens each, temperature 0.0, plus one temperature-1.0 solo f'
     'ace per context.'
     ),
    ('qwen3.8-27b-fp8-k3',
     '- Client-side timing on the rig loopback; TTFT includes the '
     'full engine prefill window (at c=1 queue wait ~0; at c=N the'
     ' TTFT spread IS the queue+prefill stagger).'
     ),
    ('qwen3.8-27b-fp8-k3',
     '- Per-user speed = output tokens / decode window (spec-decod'
     'e aware; with MTP one stream chunk carries multiple accepted'
     ' tokens). Aggregate = n x 600 tokens / wall clock.'
     ),
    ('qwen3.8-27b-fp8-k3',
     '- Metric definitions, UX bands, use-case thresholds and the '
     'honest-limits statement: [METHODOLOGY.md](METHODOLOGY.md).'
     ),
    ('qwen3.8-27b-fp8-k3',
     '- Temperature sweep (MTP acceptance): 0.0, 0.2, 0.4, 0.6, 0.'
     '8, 1.0 at 8K context.'
     ),
    ('qwen3.8-27b-mxfp4-k0',
     'This benchmark evaluates **Qwen3.8-27B** (Qwen (Alibaba); 27'
     'B parameters, dense hybrid-GDN) running **MXFP4 W4A16 (onlin'
     'e, bf16 base checkpoint)** on **2x Intel Arc Pro B70** (32 G'
     'B each, TP2) — the MTP-off ablation of the MXFP4 lane.'
     ),
    ('qwen3.8-27b-mxfp4-k0',
     'Test parameters: context lengths 1K–128K tokens; concurrency'
     ' 1–8; 600 output tokens per request; unique seeded-random pr'
     'ompts (cold prefill, no prefix-cache hits); no speculative d'
     'ecoding; KV cache `fp8_e4m3`; temperature 0.0 with paired 1.'
     '0 faces.'
     ),
    ('qwen3.8-27b-mxfp4-k0',
     '- Concurrency sweeps: 1/2/3/4/8 at contexts 1K, 8K, 32K, 64K'
     ', 128K — barrier-started simultaneous requests, 600 output t'
     'okens each, temperature 0.0, plus one temperature-1.0 solo f'
     'ace per context.'
     ),
    ('qwen3.8-27b-mxfp4-k0',
     '- Client-side timing on the rig loopback; TTFT includes the '
     'full engine prefill window (at c=1 queue wait ~0; at c=N the'
     ' TTFT spread IS the queue+prefill stagger).'
     ),
    ('qwen3.8-27b-mxfp4-k0',
     '- Per-user speed = output tokens / decode window (spec-decod'
     'e aware; with MTP one stream chunk carries multiple accepted'
     ' tokens). Aggregate = n x 600 tokens / wall clock.'
     ),
    ('qwen3.8-27b-mxfp4-k0',
     '- Metric definitions, UX bands, use-case thresholds and the '
     'honest-limits statement: [METHODOLOGY.md](METHODOLOGY.md).'
     ),
    ('qwen3.8-27b-mxfp4-k3',
     'This benchmark evaluates **Qwen3.8-27B** (Qwen (Alibaba); 27'
     'B parameters, dense hybrid-GDN) running **MXFP4 W4A16 (onlin'
     'e, bf16 base checkpoint)** on **2x Intel Arc Pro B70** (32 G'
     'B each, TP2) — the decode champion posture (P6.35-V winner).'
     ),
    ('qwen3.8-27b-mxfp4-k3',
     'Test parameters: context lengths 1K–128K tokens; concurrency'
     ' 1–8; 600 output tokens per request; unique seeded-random pr'
     'ompts (cold prefill, no prefix-cache hits); MTP k3 (probabil'
     'istic drafting); KV cache `fp8_e4m3`; temperature 0.0 with p'
     'aired 1.0 faces.'
     ),
    ('qwen3.8-27b-mxfp4-k3',
     '- Concurrency sweeps: 1/2/3/4/8 at contexts 1K, 8K, 32K, 64K'
     ', 128K — barrier-started simultaneous requests, 600 output t'
     'okens each, temperature 0.0, plus one temperature-1.0 solo f'
     'ace per context.'
     ),
    ('qwen3.8-27b-mxfp4-k3',
     '- Client-side timing on the rig loopback; TTFT includes the '
     'full engine prefill window (at c=1 queue wait ~0; at c=N the'
     ' TTFT spread IS the queue+prefill stagger).'
     ),
    ('qwen3.8-27b-mxfp4-k3',
     '- Per-user speed = output tokens / decode window (spec-decod'
     'e aware; with MTP one stream chunk carries multiple accepted'
     ' tokens). Aggregate = n x 600 tokens / wall clock.'
     ),
    ('qwen3.8-27b-mxfp4-k3',
     '- Metric definitions, UX bands, use-case thresholds and the '
     'honest-limits statement: [METHODOLOGY.md](METHODOLOGY.md).'
     ),
    ('qwen3.8-27b-mxfp4-k3',
     '- Temperature sweep (MTP acceptance): 0.0, 0.2, 0.4, 0.6, 0.'
     '8, 1.0 at 8K context.'
     ),
    ('qwen3.8-27b-mxfp8-k0',
     'This benchmark evaluates **Qwen3.8-27B** (Qwen (Alibaba); 27'
     'B parameters, dense hybrid-GDN) running **MXFP8 (online, bf1'
     '6 base checkpoint)** on **2x Intel Arc Pro B70** (32 GB each'
     ', TP2) — the MTP-off ablation of the MXFP8 lane.'
     ),
    ('qwen3.8-27b-mxfp8-k0',
     'Test parameters: context lengths 1K–128K tokens; concurrency'
     ' 1–8; 600 output tokens per request; unique seeded-random pr'
     'ompts (cold prefill, no prefix-cache hits); no speculative d'
     'ecoding; KV cache `fp8_e4m3`; temperature 0.0 with paired 1.'
     '0 faces.'
     ),
    ('qwen3.8-27b-mxfp8-k0',
     '- Concurrency sweeps: 1/2/3/4/8 at contexts 1K, 8K, 32K, 64K'
     ', 128K — barrier-started simultaneous requests, 600 output t'
     'okens each, temperature 0.0, plus one temperature-1.0 solo f'
     'ace per context.'
     ),
    ('qwen3.8-27b-mxfp8-k0',
     '- Client-side timing on the rig loopback; TTFT includes the '
     'full engine prefill window (at c=1 queue wait ~0; at c=N the'
     ' TTFT spread IS the queue+prefill stagger).'
     ),
    ('qwen3.8-27b-mxfp8-k0',
     '- Per-user speed = output tokens / decode window (spec-decod'
     'e aware; with MTP one stream chunk carries multiple accepted'
     ' tokens). Aggregate = n x 600 tokens / wall clock.'
     ),
    ('qwen3.8-27b-mxfp8-k0',
     '- Metric definitions, UX bands, use-case thresholds and the '
     'honest-limits statement: [METHODOLOGY.md](METHODOLOGY.md).'
     ),
    ('qwen3.8-27b-mxfp8-k3',
     'This benchmark evaluates **Qwen3.8-27B** (Qwen (Alibaba); 27'
     'B parameters, dense hybrid-GDN) running **MXFP8 (online, bf1'
     '6 base checkpoint)** on **2x Intel Arc Pro B70** (32 GB each'
     ', TP2) — the online-MXFP8 lane.'
     ),
    ('qwen3.8-27b-mxfp8-k3',
     'Test parameters: context lengths 1K–128K tokens; concurrency'
     ' 1–8; 600 output tokens per request; unique seeded-random pr'
     'ompts (cold prefill, no prefix-cache hits); MTP k3 (probabil'
     'istic drafting); KV cache `fp8_e4m3`; temperature 0.0 with p'
     'aired 1.0 faces.'
     ),
    ('qwen3.8-27b-mxfp8-k3',
     '- Concurrency sweeps: 1/2/3/4/8 at contexts 1K, 8K, 32K, 64K'
     ', 128K — barrier-started simultaneous requests, 600 output t'
     'okens each, temperature 0.0, plus one temperature-1.0 solo f'
     'ace per context.'
     ),
    ('qwen3.8-27b-mxfp8-k3',
     '- Client-side timing on the rig loopback; TTFT includes the '
     'full engine prefill window (at c=1 queue wait ~0; at c=N the'
     ' TTFT spread IS the queue+prefill stagger).'
     ),
    ('qwen3.8-27b-mxfp8-k3',
     '- Per-user speed = output tokens / decode window (spec-decod'
     'e aware; with MTP one stream chunk carries multiple accepted'
     ' tokens). Aggregate = n x 600 tokens / wall clock.'
     ),
    ('qwen3.8-27b-mxfp8-k3',
     '- Metric definitions, UX bands, use-case thresholds and the '
     'honest-limits statement: [METHODOLOGY.md](METHODOLOGY.md).'
     ),
    ('qwen3.8-27b-mxfp8-k3',
     '- Temperature sweep (MTP acceptance): 0.0, 0.2, 0.4, 0.6, 0.'
     '8, 1.0 at 8K context.'
     ),
    ('gemma-4-31b-fp8',
     'This benchmark evaluates **Gemma-4-31B** (Google; 31B parame'
     'ters, dense hybrid) running **FP8 (online, bf16 base checkpo'
     'int)** on **2x Intel Arc Pro B70** (32 GB each, TP2) — the g'
     'emma online-FP8 capability lane.'
     ),
    ('gemma-4-31b-fp8',
     'Test parameters: context lengths 1K–64K tokens; concurrency '
     '1–8; 600 output tokens per request; unique seeded-random pro'
     'mpts (cold prefill, no prefix-cache hits); no speculative de'
     'coding; KV cache `fp8_e4m3`; temperature 0.0 with paired 1.0'
     ' faces.'
     ),
    ('gemma-4-31b-fp8',
     '- Concurrency sweeps: 1/2/3/4/8 at contexts 1K, 8K, 32K, 64K'
     ' — barrier-started simultaneous requests, 600 output tokens '
     'each, temperature 0.0, plus one temperature-1.0 solo face pe'
     'r context.'
     ),
    ('gemma-4-31b-fp8',
     '- Client-side timing on the rig loopback; TTFT includes the '
     'full engine prefill window (at c=1 queue wait ~0; at c=N the'
     ' TTFT spread IS the queue+prefill stagger).'
     ),
    ('gemma-4-31b-fp8',
     '- Per-user speed = output tokens / decode window (spec-decod'
     'e aware; with MTP one stream chunk carries multiple accepted'
     ' tokens). Aggregate = n x 600 tokens / wall clock.'
     ),
    ('gemma-4-31b-fp8',
     '- Metric definitions, UX bands, use-case thresholds and the '
     'honest-limits statement: [METHODOLOGY.md](METHODOLOGY.md).'
     ),
    ('gemma-4-31b-mxfp8',
     'This benchmark evaluates **Gemma-4-31B** (Google; 31B parame'
     'ters, dense hybrid) running **MXFP8 (online, bf16 base check'
     'point)** on **2x Intel Arc Pro B70** (32 GB each, TP2) — the'
     ' gemma MXFP8 lane.'
     ),
    ('gemma-4-31b-mxfp8',
     'Test parameters: context lengths 1K–64K tokens; concurrency '
     '1–8; 600 output tokens per request; unique seeded-random pro'
     'mpts (cold prefill, no prefix-cache hits); no speculative de'
     'coding; KV cache `fp8_e4m3`; temperature 0.0 with paired 1.0'
     ' faces.'
     ),
    ('gemma-4-31b-mxfp8',
     '- Concurrency sweeps: 1/2/3/4/8 at contexts 1K, 8K, 32K, 64K'
     ' — barrier-started simultaneous requests, 600 output tokens '
     'each, temperature 0.0, plus one temperature-1.0 solo face pe'
     'r context.'
     ),
    ('gemma-4-31b-mxfp8',
     '- Client-side timing on the rig loopback; TTFT includes the '
     'full engine prefill window (at c=1 queue wait ~0; at c=N the'
     ' TTFT spread IS the queue+prefill stagger).'
     ),
    ('gemma-4-31b-mxfp8',
     '- Per-user speed = output tokens / decode window (spec-decod'
     'e aware; with MTP one stream chunk carries multiple accepted'
     ' tokens). Aggregate = n x 600 tokens / wall clock.'
     ),
    ('gemma-4-31b-mxfp8',
     '- Metric definitions, UX bands, use-case thresholds and the '
     'honest-limits statement: [METHODOLOGY.md](METHODOLOGY.md).'
     ),
    ('gemma-4-31b-mxfp4',
     'This benchmark evaluates **Gemma-4-31B** (Google; 31B parame'
     'ters, dense hybrid) running **MXFP4 W4A16 (online, bf16 base'
     ' checkpoint)** on **2x Intel Arc Pro B70** (32 GB each, TP2)'
     ' — the gemma MXFP4 lane.'
     ),
    ('gemma-4-31b-mxfp4',
     'Test parameters: context lengths 1K–128K tokens; concurrency'
     ' 1–8; 600 output tokens per request; unique seeded-random pr'
     'ompts (cold prefill, no prefix-cache hits); no speculative d'
     'ecoding; KV cache `fp8_e4m3`; temperature 0.0 with paired 1.'
     '0 faces.'
     ),
    ('gemma-4-31b-mxfp4',
     '- Concurrency sweeps: 1/2/3/4/8 at contexts 1K, 8K, 32K, 64K'
     ', 128K — barrier-started simultaneous requests, 600 output t'
     'okens each, temperature 0.0, plus one temperature-1.0 solo f'
     'ace per context.'
     ),
    ('gemma-4-31b-mxfp4',
     '- Client-side timing on the rig loopback; TTFT includes the '
     'full engine prefill window (at c=1 queue wait ~0; at c=N the'
     ' TTFT spread IS the queue+prefill stagger).'
     ),
    ('gemma-4-31b-mxfp4',
     '- Per-user speed = output tokens / decode window (spec-decod'
     'e aware; with MTP one stream chunk carries multiple accepted'
     ' tokens). Aggregate = n x 600 tokens / wall clock.'
     ),
    ('gemma-4-31b-mxfp4',
     '- Metric definitions, UX bands, use-case thresholds and the '
     'honest-limits statement: [METHODOLOGY.md](METHODOLOGY.md).'
     ),
    ('gemma-4-31b-fp8',
     '> **Prompt-budget rule (banked).** The API server enforces p'
     'rompt + max_tokens <= max_model_len — the completion budget '
     "counts — and gemma's tokenizer round-trip inflates decoded t"
     'ext ~1.026x. The annex faces size the server-side prompt bud'
     'get as ctx - max_tokens - 64 (`p139_conc.py` v2, verify-and-'
     'trim); the boundary probes are banked in the r240c bank (`p1'
     '40_probe_gm4x_probe_b131000.json` = the server stating the r'
     'ule verbatim).'
     ),
    ('gemma-4-31b-mxfp8',
     '> **Prompt-budget rule (banked).** The API server enforces p'
     'rompt + max_tokens <= max_model_len — the completion budget '
     "counts — and gemma's tokenizer round-trip inflates decoded t"
     'ext ~1.026x. The annex faces size the server-side prompt bud'
     'get as ctx - max_tokens - 64 (`p139_conc.py` v2, verify-and-'
     'trim); the boundary probes are banked in the r240c bank (`p1'
     '40_probe_gm4x_probe_b131000.json` = the server stating the r'
     'ule verbatim).'
     ),
    ('gemma-4-31b-mxfp4',
     '> **Prompt-budget rule (banked).** The API server enforces p'
     'rompt + max_tokens <= max_model_len — the completion budget '
     "counts — and gemma's tokenizer round-trip inflates decoded t"
     'ext ~1.026x. The annex faces size the server-side prompt bud'
     'get as ctx - max_tokens - 64 (`p139_conc.py` v2, verify-and-'
     'trim); the boundary probes are banked in the r240c bank (`p1'
     '40_probe_gm4x_probe_b131000.json` = the server stating the r'
     'ule verbatim).'
     ),
    ('qwen3.8-27b-fp8-kv-cache-dtype',
     '`auto` (fp16 KV — 2 bytes/elem) refuses at the certified `ma'
     'x_model_len 262144`: one max-len request needs 8.73 GiB of K'
     'V against 6.78 GiB available at GMU 0.8 / TP2, so the engine'
     ' raises at boot (cell `kvauto` holds the refusal log). Its r'
     'ows below are measured at `max_model_len=131072` (cell `kvau'
     'to131`) — still covering the full 1K–128K report sweep; its '
     'pool (198,735) is **exactly half** the P6.37 fp8 pool (397,4'
     '70/2 — the fp16 byte-doubling law made measurable; the fp8 p'
     "ool column shows the current boot's pool, which moves with b"
     'oot-day free memory — the halving is structural, the absolut'
     'es are per-boot). `fp8_e5m2` is the second refusal and a har'
     'd engine boundary, not a capacity one: `NotImplementedError:'
     ' FlashAttention does not support fp8_e5m2 kv-cache on this d'
     'evice` (cell `kve5m2`) — the esimd FA2 backend ships no e5m2'
     ' KV dequant path on Xe2.'
     ),
    ('qwen3.8-27b-fp8-kv-cache-dtype',
     'The three `mxfp4`/`mxfp8`/`mxk8v4` rows are the P6.47 MX KV '
     'lane, native-certified on this image (`ARC_MXKV_NATIVE=1`; t'
     'he MX postures auto-off LMC by the e2m1-V law): microscaling'
     ' KV with E8M0 group scales, decoded by the native `mx_paged_'
     'decode` path. They trade a slice of decode speed for KV-toke'
     'n capacity per byte — the capacity table below carries the m'
     'easured pools. Full lane documentation: `docs/PATCHES-arc.md'
     '` (the mx_kv family), the P6.47 record in `docs/PERFORMANCE-'
     'arc.md`.'
     ),
    ('qwen3.8-27b-fp8-kv-cache-dtype',
     'MX-KV posture law: `ARC_LMC=0` (or unset — the serve script '
     'auto-offs) on every MX lane; the r240b deaths that ran `ARC_'
     'LMC=1` are banked as the posture-confound class (re-measured'
     ' LMC-free in r241). `ARC_MAXLEN` is what makes fp16-KV `auto'
     '` servable — the refusal is the capacity cliff itself. The f'
     'ull qwen3.8-27b-fp8-k3 invocation: [qwen3.8-27b-fp8-k3.md](q'
     'wen3.8-27b-fp8-k3.md). The gemma deltas: [gemma-4-31b-kv-cac'
     'he-dtype](gemma-4-31b-kv-cache-dtype.md).'
     ),
    ('gemma-4-31b-kv-cache-dtype',
     'The gemma-side answer to the question the qwen report asks ('
     '[qwen3.8-27b-fp8-kv-cache-dtype.md](qwen3.8-27b-fp8-kv-cache'
     '-dtype.md)): what the KV-cache dtype menu buys on the second'
     " model. Gemma's geometry sets the terms — no MTP head (every"
     ' row is spec-free k0 decode), maxlen 40960, and pools roughl'
     "y an order below qwen's, so high-ctx concurrency points can "
     'bank as KV_CAP rows rather than measurements. **The headline'
     ': the native MX-KV menu SERVES gemma on this image** — the r'
     "278 windowed-Triton reroute (PR #217) routes gemma's 10 hd51"
     '2 full-attention layers through the windowed Triton path ins'
     'tead of the arc7 compiled instantiations (`mx_paged_decode` '
     'covers head_size 128/256 only), closing the r240b/r240c firs'
     't-decode fatal (all 85 `gkv_m*` faces across those two banks'
     ' are connection-refused artifacts with zero served requests '
     '— the historical record the fix closed). `fp8_e4m3` remains '
     'the incumbent; the packed-capacity story also rides the weig'
     'hts lane (`gm4x`: W4A16 + fp8 KV serves the full 128K postur'
     'e). A `-` cell is a banked boot refusal, capacity cliff, or '
     'maxlen refusal — never unmeasured coverage.'
     ),
    ('gemma-4-31b-kv-cache-dtype',
     'On the r240b image (cert28) all three native MX lanes were a'
     'ttempted at maxlen 40960 (grid {1,2,4,8} at 1K/8K/32K + t1.0'
     ' solos) and zero faces served — every banked face the same f'
     'irst-decode engine refusal (head_size 512 outside the compil'
     'ed D=128/256 instantiations). **Fixed in the current release'
     "**: the r278 windowed-Triton reroute (PR #217) serves gemma'"
     's hd512 full-attention layers — the r287 completion ladder m'
     'easured the lanes SOLO (the dtype table above), and the r288'
     ' conc battery measured the full grids (the conc-completion g'
     'emma half; fresh boot per lane). The tables below are the r2'
     "88 grids: a `-` rung is the pool's KV_CAP point (the grid en"
     'ds where capacity ends), never unmeasured coverage.'
     ),
    ('gemma-4-31b-kv-cache-dtype',
     'The r240b gemma cells above run at the certified maxlen 4096'
     '0. The 64K/128K steps of the ladder need maxlen 131072, wher'
     'e fp8 KV no longer boots on this engine (r239: one 40K sessi'
     'on needs 5.83 GiB against a 5.64 GiB pool — est. max 120704 '
     'tokens). The native packed-KV lanes boot at the full 131072 '
     '(mxfp4-KV pool 238,497 tokens, mxk8v4-KV 162,180) — but both'
     ' then fatal on the same hd512 first-decode refusal as their '
     'r240b counterparts, so every `gkv_m4x`/`gkv_mkx` face banked'
     ' as zero-served refusal artifacts (superseded history — the '
     'update below carries the fix and the measured rows). The 128'
     'K capacity story that SERVES rides the weights lane: **`gm4x'
     '` — MXFP4 W4A16 weights + fp8_e4m3 KV at maxlen 131072, pool'
     ' 288,972 tokens — boots and serves the full 128K posture (26'
     '/26 faces: 28.3 tok/s single-stream decode @ c131072, TTFT 1'
     '75.6 s; 40.1 tok/s @ 1K)**: [gemma-4-31b-mxfp4.md](gemma-4-3'
     '1b-mxfp4.md). **Update (r287 + r288)**: the hd512 refusal th'
     'e r240c annex banked is FIXED by the r278 windowed-Triton re'
     'route (PR #217) — the r287 completion ladder measured `gkv_m'
     '4` and `gkv_mk` as SOLO ladders at maxlen 131072 (the KV-dty'
     'pe table above), and the r288 conc battery measured their 64'
     'K/128K conc grids (the measured rows below; a `-` rung is th'
     "e pool's KV_CAP point — the grid ends where capacity ends). "
     'The r240c `gkv_m4x`/`gkv_mkx` all-dash refusal rows are supe'
     'rseded history (the pools they banked at boot remain real ca'
     'pacity facts).'
     ),
    ('gemma-4-31b-kv-cache-dtype',
     'The 128K annex above is the 4-bit story. The 8-bit lanes clo'
     'se their ladders one rung down: at `ARC_MAXLEN=65536` a sing'
     'le 64K session fits every fp8-class pool, so 64K is a measur'
     'ement on the serving lanes (`gf8x64` 24.1, `gm8x64` 23.7 tok'
     '/s n1) — while 128K on these lanes is the refusal `gkv_m8x13'
     '1` banks from the KV side (mxfp8 KV = fp8 bytes, the 5.83-vs'
     '-5.64 GiB class) and `gm8x` from the weights side. The nativ'
     'e mxfp8-KV cell `gkv_m8x64` is in neither class: it boots, b'
     'anks the 78,175-token pool, and then fatals at the first dec'
     'ode request on the same hd512 layers (both its faces banked '
     'with zero served requests — the `-` row below). Only 4-bit b'
     'udgets buy the 128K pool:'
     ),
    ('gemma-4-31b-kv-cache-dtype',
     'Banks: `results/2026-11-29-p649-r287-complete/` (r287, the c'
     'ompletion bank: solo gold + warm twins — the solo/warm colum'
     'ns), `results/2026-11-30-p649-r288-conc-gemma/` (r288, the c'
     "onc-completion re-measurement of this table's @c8 columns), "
     '`results/2026-11-24-p647-r240c-gemma128k/` (the conc cells i'
     't owns), r240b `results/2026-11-24-p647-r240b-conc/` (the ge'
     'mma kv cells + the gf8 ladder), r240 `results/2026-11-24-p64'
     '7-r240-reports/`; knob: `ARC_KVDTYPE` in `tools/serve_arc_b7'
     '0.sh`. The qwen-side comparison: [qwen3.8-27b-fp8-kv-cache-d'
     'type.md](qwen3.8-27b-fp8-kv-cache-dtype.md).'
     ),
    ('README',
     'Shipped at the cert32 release (`rel/v0.30.0-b70-cert32`): ev'
     'ery default-posture ladder above is unchanged on cert32 (the'
     " release's only engine delta is the default-off fp8-KV conti"
     'nuation override), and the cert32-defining lane is the annex'
     ' section of [`qwen3.8-27b-fp8-kv-cache-dtype.md`](qwen3.8-27'
     'b-fp8-kv-cache-dtype.md) — opt-in `ARC_FP8_CONT=1`, TTFT −23'
     '.3 % at the 131072 rung (`results/2026-12-01-p649-r299-fp8co'
     'nt/` + `results/2026-12-01-p649-cert32-battery-r301/`, the f'
     'pc cell).'
     ),
    ('README',
     '- **TTFT**: < 0.5 s instant · 0.5–2 s responsive · 2–5 s not'
     'iceable · 5–10 s slow · > 10 s frustrating.'
     ),
    ('README',
     '- Solo faces: the r287 completion bank (gold cold + warm twi'
     'ns) — concurrency 1, 600 output tokens, temperature 0.0 unle'
     'ss stated; unique per-face prompts (cold prefill). MTP lanes'
     ' add the 6-point temperature sweep (r240 bank); the batterie'
     's add a t1.0 solo face per context on every config.'
     ),
]


def _pick_n1(cd):
    n = 1 if 1 in cd else min(cd)
    return n, cd[n]


def _pick_nmax(cd):
    n = max(cd)
    return n, cd[n]


def _ctx_edge(conc, ctxs, field, chooser):
    """The generator's _ctx_edge: one band edge over ctxs. chooser(cd)
    -> (n, face) picks the edge face per rung; a scheduled rung with
    no green face stays None (the edge breaks honestly); a rung the
    sweep never scheduled has no point."""
    pts, ns = [], {}
    for c in ctxs:
        cell_c = conc.get(c)
        if cell_c is None:
            continue
        cd = {n: d for n, d in cell_c.items() if cok(d)}
        if not cd:
            pts.append((c, None))
            continue
        n, d = chooser(cd)
        pts.append((c, d[field]))
        ns[c] = n
    return pts, ns


def _solo_fill_edge(pts, faces, sfield):
    """The generator's _solo_fill_edge: complete a band's single-request
    edge with the solo face where the grid failed or never scheduled."""
    out = [((c, faces[c][sfield]) if v is None and faces.get(c)
            and faces.get(c, {}).get(sfield) else (c, v))
           for c, v in pts]
    have = {c for c, _ in out}
    out += [(c, faces[c][sfield]) for c in sorted(faces)
            if c not in have and faces.get(c)
            and faces.get(c, {}).get(sfield)]
    return sorted(out)


def check_lane_prose(slug, solo, grid):
    """The lane pages' measured PROSE (r343): the generator's three
    face-derived sentences that live OUTSIDE every table -- the solo
    speed span under '## Per-user generation speed', the band
    interpretation sentence ('*Interpretation:* ... band tops ... /
    single request streams ... / the 8K spread'), and the TTFT
    interpretation sentence ('*Interpretation:* ... the first token
    takes ...'), all re-derived from the same banked faces with the
    generator's exact branch logic (the r287-era forms: the
    n_at_last==1 degenerate variants included)."""
    path = os.path.join(ROOT, REPORTS, slug + ".md")
    with open(path, encoding="utf8") as fh:
        text = fh.read()
    if "Solo speed spans" not in text:
        print("SKIP {}: no lane prose".format(slug))
        return 0
    bad = 0
    # the generator's face fields, computed: decode_tps = max_tokens /
    # decode window (the per-user table's own derivation)
    faces = {}
    for c, f in solo.items():
        dw = (f.get("total_s") or 0) - (f.get("ttft_s") or 0)
        faces[c] = {
            "ctx": c,
            "decode_tps": f["max_tokens"] / dw if dw > 0 else 0.0,
            "ttft_s": f.get("ttft_s"),
        }
    # 1. the solo speed span (generator: the '### How fast is this?'
    #    block that follows the per-user table)
    lo = min(faces.values(), key=lambda f: f["decode_tps"])
    hi = max(faces.values(), key=lambda f: f["decode_tps"])
    worst8 = [(c, d) for c, cd in grid.items()
              for n, d in cd.items() if n == 8 and cok(d)]
    extra = ""
    if worst8:
        wc, wd = min(worst8, key=lambda x: x[1]["per_user_mean_tps"])
        extra = ("; at concurrency 8 the floor is {:.1f} tok/s "
                 "({}K ctx)".format(wd["per_user_mean_tps"], wc // 1024))
    want_span = ("Solo speed spans **{:.1f}–{:.1f} tok/s** ({}K to {}K "
                 "context){}.".format(
                     lo["decode_tps"], hi["decode_tps"],
                     lo["ctx"] // 1024, hi["ctx"] // 1024, extra))
    if want_span not in text:
        bad += fail("{}: solo-span sentence shows drift, artifacts "
                    "say {!r}".format(slug, want_span))
    else:
        ok("{}: solo-span prose traces ({}–{} tok/s{})".format(
            slug, "{:.1f}".format(lo["decode_tps"]),
            "{:.1f}".format(hi["decode_tps"]), extra[:36]))
    # shared derivation context: the full chart domain and the last
    # rung (the generator's allctx/lastc over the axis expansion)
    allctx = ctx_axis(set(faces) | set(grid))
    if not allctx:
        return bad
    lastc = max(allctx)
    fctxs = sorted(set(grid) | set(faces))
    cctxs = sorted(grid)
    n8k = 8192 if 8192 in cctxs else cctxs[0]
    # 2. the band interpretation (the range chart's reading)
    top_e, _tn = _ctx_edge(grid, fctxs, "per_user_mean_tps", _pick_n1)
    top_e = _solo_fill_edge(top_e, faces, "decode_tps")
    bot_e, bn = _ctx_edge(grid, fctxs, "per_user_mean_tps", _pick_nmax)
    s_top = next((v for c, v in top_e if c == lastc), None)
    s_bot = next((v for c, v in bot_e if c == lastc), None)
    n_at_last = bn.get(lastc)
    s8t = next((v for c, v in top_e if c == n8k), None)
    s8b = next((v for c, v in bot_e if c == n8k), None)
    bits = []
    if (s_top is not None and s_bot is not None and s_top > 0
            and n_at_last):
        if n_at_last == 1:
            bits.append("at {}K a single request streams {:.1f} tok/s — "
                        "the conc grid at this rung measured "
                        "single-request faces only".format(
                            lastc // 1024, s_top))
        else:
            bits.append("at {}K the band tops at {:.1f} tok/s for "
                        "a single request while {} share down "
                        "to {:.1f} tok/s ({:.0f}% of the band "
                        "top)".format(
                            lastc // 1024, s_top, _reqlab(n_at_last),
                            s_bot, 100 * s_bot / s_top))
    if s8t is not None and s8b is not None and s8t > 0 and n8k != lastc:
        bits.append("at {}K the spread is {:.1f}-{:.1f} tok/s".format(
            n8k // 1024, s8b, s8t))
    if bits:
        want_band = ("*Interpretation:* {} — every concurrency you "
                     "deploy lands between the band edges; the bands "
                     "below classify the streaming feel.".format(
                         "; ".join(bits)))
        if want_band not in text:
            bad += fail("{}: band-interpretation sentence shows drift, "
                        "artifacts say {!r}".format(slug, want_band))
        else:
            ok("{}: band-interpretation prose traces ({} "
               "bit(s))".format(slug, len(bits)))
    # 3. the TTFT interpretation (the TTFT range chart's reading)
    tb_e, _tbn = _ctx_edge(grid, fctxs, "ttft_mean_s", _pick_n1)
    tb_e = _solo_fill_edge(tb_e, faces, "ttft_s")
    tt_e, ttn = _ctx_edge(grid, fctxs, "ttft_max_s", _pick_nmax)
    w1 = next((v for c, v in tb_e if c == lastc), None)
    wx = next((v for c, v in tt_e if c == lastc), None)
    wn_at_last = ttn.get(lastc)
    if w1 is not None and wx is not None and wx > 0 and wn_at_last:
        if wn_at_last == 1:
            want_ttft = ("*Interpretation:* at {}K the first token "
                         "takes {} for a single request — the conc "
                         "grid at this rung measured single-request "
                         "faces only; the sharing cost the capacity "
                         "tables price below is priced at the lower "
                         "rungs.".format(lastc // 1024, ttft_str(w1)))
        else:
            want_ttft = ("*Interpretation:* at {}K the first token "
                         "takes {} for a single request but up to {} "
                         "for the worst user under {} — {:.0f}% of "
                         "the loaded wait is queue+prefill stagger, "
                         "the sharing cost the capacity tables price "
                         "below.".format(
                             lastc // 1024, ttft_str(w1), ttft_str(wx),
                             _reqlab(wn_at_last), 100 * (wx - w1) / wx))
        if want_ttft not in text:
            bad += fail("{}: TTFT-interpretation sentence shows drift, "
                        "artifacts say {!r}".format(slug, want_ttft))
        else:
            ok("{}: TTFT-interpretation prose traces".format(slug))
    # 4. the static generator bytes (the pinned-constants class,
    #    r341's legend-pinning form): the pool note + the two Notes
    #    bullets -- fixed strings the generator emits verbatim on
    #    every lane page (their numbers -- 3.68x, 2.8 tok/step,
    #    3.8 at 8K, ~2.1-2.9k tok/s -- are static prose, not
    #    per-page face derivations)
    npin = 0
    for pin in STATIC_PROSE_PINS:
        if pin not in text:
            bad += fail("{}: static prose sentence absent or edited "
                        "(pinned generator bytes): {!r}".format(
                        slug, pin[:64]))
        else:
            npin += 1
    if npin:
        ok("{}: static prose pins hold ({} sentences)".format(
            slug, npin))
    return bad



def leg_env_of(banks, cell):
    """(image, tokens) from the first footer bank holding the cell's
    leg_env.txt -- the env=[...] assignment list, template-mapped to
    the doc's asset form."""
    for b in banks:
        p = os.path.join(ROOT, b, cell, "leg_env.txt")
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as fh:
                lines = fh.read().splitlines()
            mi = re.search(r"image=(\S+)", lines[0])
            me = None
            for ln in lines:
                # greedy to the line's LAST ']' -- the QUANTCFG JSON
                # carries inner brackets (an [^]]* class would truncate
                # at the first one)
                mm = re.search(r"env=\[(.*)\]", ln)
                if mm:
                    me = mm
                    break
            if not (mi and me):
                return None, None
            toks = ["ARC_TEMPLATE=" + TMPL_REPO
                    if t == "ARC_TEMPLATE=" + TMPL_RIG else t
                    for t in me.group(1).split()]
            return mi.group(1), toks
    return None, None


def posture_of(banks, cell):
    """The ARC_SERVE_LAUNCHED field dict from the first footer bank
    holding the cell's posture.txt."""
    for b in banks:
        p = os.path.join(ROOT, b, cell, "posture.txt")
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as fh:
                m = re.search(r"^ARC_SERVE_LAUNCHED (.+)$", fh.read(),
                              re.M)
            if m:
                d = {}
                for kv in m.group(1).split():
                    if "=" in kv:
                        k, v = kv.split("=", 1)
                        d[k] = v
                return d
    return None


def check_invocation(slug, banks, text):
    """Every '### Validated invocation (skin-law corrected)' block: the
    ARC_* env tokens set-compare against the cited cell's banked
    leg_env.txt env=[...] (the config-parity byte-diff treatment -- the
    doc's env comes from the generator's hardcoded CONFIGS table, the
    artifact is the banked truth), the '# image ...' comment against the
    banked image=, and the docker-exec block's posture-derivable engine
    flags (--served-model-name / --max-model-len / --max-num-batched-
    tokens / --max-num-seqs / --speculative-config presence+K) against
    the cited cell's posture.txt ARC_SERVE_LAUNCHED fields."""
    blocks = list(re.finditer(
        r"### Validated invocation \(skin-law corrected\)\n\n"
        r"```bash\n(.*?)\n```\n\nThe wrapper is the audited source of "
        r"truth \(banked posture echo: `([^`]+)`\)\. What it expands "
        r"to:\n\n```bash\n(.*?)\n```", text, re.S))
    if not blocks:
        return fail("{}: no Validated invocation block".format(slug))
    bad = 0
    for m in blocks:
        inv, cite, exp = m.group(1), m.group(2), m.group(3)
        cell = cite.split("/")[0]
        img, toks = leg_env_of(banks, cell)
        if toks is None:
            bad += fail("{}: invocation cites {} but no footer bank "
                        "holds its leg_env.txt".format(slug, cite))
            continue
        doc_toks = []
        for ln in inv.splitlines():
            s = ln.strip().rstrip("\\").strip()
            if s.startswith("ARC_"):
                # the fixed wrapper layer (ARC_IMAGE/ARC_NAME) is not
                # cell env -- leg_env banks only the cell-specific set
                doc_toks.extend(t for t in s.split()
                                if not t.startswith(("ARC_IMAGE=",
                                                     "ARC_NAME=")))
        errs = []
        # env token sets, both directions
        missing = [t for t in toks if t not in doc_toks]
        extra = [t for t in doc_toks if t not in toks]
        if missing or extra:
            errs.append("env tokens missing={} extra={}".format(
                missing, extra))
        mi = re.match(r"# image (\S+) ;", inv)
        if not mi:
            errs.append("no image comment line")
        elif mi.group(1) != img:
            errs.append("image {} vs banked {}".format(
                mi.group(1), img))
        pf = posture_of(banks, cell)
        if pf is None:
            errs.append("no posture.txt for cited cell")
        else:
            for flag, key in (("--served-model-name", "served"),
                              ("--max-model-len", "maxlen"),
                              ("--max-num-batched-tokens", "mnbt"),
                              ("--max-num-seqs", "seqs")):
                mf = re.search(re.escape(flag) + r" (\S+)", exp)
                if not mf:
                    errs.append("exec block lacks {}".format(flag))
                elif mf.group(1) != pf.get(key):
                    errs.append("{} {} vs posture {}={}".format(
                        flag, mf.group(1), key, pf.get(key)))
            spec = pf.get("spec")
            ms = re.search(r'"num_speculative_tokens":(\d+)', exp)
            if spec == "0":
                if ms:
                    errs.append("spec line present but posture spec=0")
            elif not ms:
                errs.append("no spec line but posture spec={}".format(
                    spec))
            elif ms.group(1) != spec:
                errs.append("spec K {} vs posture {}".format(
                    ms.group(1), spec))
        if errs:
            bad += fail("{}: invocation {} ({}) -- {}".format(
                slug, cell, cite, "; ".join(errs)))
        else:
            ok("{}: invocation {} traces ({} env tokens / image / "
               "exec flags)".format(slug, cell, len(toks)))
    return bad


# the lane pages' structural skeleton (r343): every heading and
# image-caption line, byte-pinned as one digest per page. A drifted
# section heading SILENTLY SKIPs its dependent checks (proven live:
# '### Inter-token latency' edited to '### Inter token latency' ->
# 'SKIP ... no ITL section' with the instrument still green), and no
# standing check holds the caption bytes at all. The digest is the
# r342 manifest law: a dropped/added/edited skeleton line is drift
# even when every survivor verifies. Re-freeze consciously on a
# legitimate regen (the notes lines list the frozen counts).
PAGE_SKELETON = {
    "qwen3.8-27b-fp8-k0": (64,
     "0a33d33cb68b5a5fca19596d9848cd3bbbd7eb4adb3d1b67f98420e9d839c467"),
    "qwen3.8-27b-fp8-k3": (67,
     "721ad2d3f3334d680a7ee5a4d8655431f386218355bb55604c08c36a7fea8cdb"),
    "qwen3.8-27b-mxfp4-k0": (64,
     "fbadeb4acb65bd8d5522ee6473cec222a03a0c60eba6228b1efb24bc37baa965"),
    "qwen3.8-27b-mxfp4-k3": (67,
     "f874493b5de900c37c5446eb4d720e20c3b3a64decbb2715e7ac4d9b69547b25"),
    "qwen3.8-27b-mxfp8-k0": (64,
     "88279af9b923334f5172567bf840d06fb3f74ec1e64049f40b949313897b9d68"),
    "qwen3.8-27b-mxfp8-k3": (67,
     "83781be908f0430241fa55e4a9601dbd748c095fadf324a55d4ee850cb92ad29"),
    "gemma-4-31b-fp8": (75,
     "a60a010d740eb55e070848c56df530ecb5815a3116601cf43dd11e3d47d49254"),
    "gemma-4-31b-mxfp8": (75,
     "1a24b5ff438371598693e149fcb048c5175f0219ebce43d0bc8bd6f0a0483439"),
    "gemma-4-31b-mxfp4": (77,
     "1fd1ac90269c55d23d086ced4ffd4421f7c842bb1e1bf69cbb67071c94257aa0"),
    # r344: the remaining walked pages join the pin -- the
    # silent-SKIP class closed corpus-wide (the kv pages'
    # section-regex checks + the index/METHODOLOGY pages ride the
    # same heading-drift risk the 9 lane pages carried)
    "qwen3.8-27b-fp8-kv-cache-dtype": (79,
     "b41acc221dcfa498071826f377230768e0eb4d2b5aa5990afe7d6723befb0274"),
    "gemma-4-31b-kv-cache-dtype": (40,
     "46347af08eeb4a7b4caf18e8c0dbe676c0e9fdf6b83003b406210bda7946cee9"),
    "README": (21,
     "aa1713d4d9cc6c58cf4e65477967f888eb754df8089dedff5fdec625c37ba630"),
    "METHODOLOGY": (11,
     "c0642042d38a4bafa12c056107a5800ba870ce24bbc4563757e382adf66a1c66"),
}


def check_page_skeleton(slug, text):
    """Pin the page's heading+caption skeleton (the frozen digest
    above); fires on any structural drift with the page named. The
    line-count prints alongside the digest so a count-only change
    (a heading added/removed) is diagnosable from the failure alone."""
    if slug not in PAGE_SKELETON:
        return 0
    in_f = False
    sk = []
    for ln in text.splitlines():
        st = ln.strip()
        if st.startswith("```"):
            in_f = not in_f
            continue
        if in_f:
            continue
        if st.startswith("#") or st.startswith("![") or st.startswith("<i>"):
            sk.append(st)
    want_n, want_h = PAGE_SKELETON[slug]
    h = hashlib.sha256("\n".join(sk).encode("utf-8")).hexdigest()
    if len(sk) != want_n or h != want_h:
        return fail("{}: structural skeleton drifted ({} lines, digest "
                    "{}...; pinned {} lines, {}...)".format(
                        slug, len(sk), h[:16], want_n, want_h[:16]))
    ok("{}: structural skeleton pinned ({} heading/caption lines)".format(
        slug, want_n))
    return 0


def check_prose_pins():
    """The r343 census residue pinned line-for-line (r344): every prose
    line the lane-prose sweep left untraced that is not a face- or
    bank-derived sentence -- the config/identity strings (model
    identity, test parameters, harness bullets, the gemma prompt-budget
    blockquotes) and the hand-annotated kv-page/index paragraphs (pool
    laws, posture notes, provenance bullets). Held to the shipped
    bytes as FULL-line pins: any edit, re-word, or re-wrap breaks the
    pin (a legitimate generator regen re-freezes it consciously).
    Returns failure count."""
    per, held = {}, {}
    bad = 0
    for slug, line in PROSE_PINS:
        if slug not in per:
            with open(os.path.join(ROOT, REPORTS, slug + ".md"),
                      encoding="utf8") as fh:
                per[slug] = fh.read().splitlines()
        if line not in per[slug]:
            bad += fail("{}: prose pin broken (line absent or edited): "
                        "{!r}".format(slug, line[:64]))
        else:
            held[slug] = held.get(slug, 0) + 1
    for slug in sorted(held):
        ok("{}: prose pins hold ({} lines)".format(slug, held[slug]))
    return bad


def check_report(slug, cell):
    path = os.path.join(ROOT, REPORTS, slug + ".md")
    if not os.path.isfile(path):
        return fail("{}: no report file".format(slug))
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    banks = parse_banks_footer(text)
    bad = 0
    # the structural skeleton pin (r343: headings + captions, the
    # silent-SKIP class -- runs before the section-regex checks so a
    # drifted heading cannot quietly zero them)
    bad += check_page_skeleton(slug, text)
    missing = [b for b in banks if not os.path.isdir(os.path.join(ROOT, b))]
    if missing:
        bad += fail("{}: footer names missing banks {}".format(
            slug, missing))
    else:
        ok("{}: footer banks exist ({})".format(slug, len(banks)))
    solo, tfaces, grid, t1, warm = merged_scope(banks, cell)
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
    # TTFT headline table (solo + warm + @c8 with the class bands)
    bad += check_tftt_table(slug, banks, cell, solo, warm, grid)
    # the detail tables (context sweep + per-ctx concurrency sweeps)
    bad += check_ctx_sweep(slug, cell, solo, tfaces, grid, t1, warm)
    bad += check_conc_sweeps(slug, cell, grid)
    # temperature analysis (spec cells only; SKIP elsewhere)
    bad += check_temp_table(slug, tfaces)
    # the gemma 128K-annex section (annex cells only)
    bad += check_annex_section(slug, banks, cell, grid)
    # capacity analysis (use-case tables + the whole-pool bound)
    bad += check_capacity(slug, banks, cell, solo, grid)
    # the executive summary + use-case guidance tables
    bad += check_exec_summary(slug, banks, cell, solo, tfaces, grid, t1,
                              warm)
    # the System throughput highlight table + the tokens/hour prose
    # (r340: the agg-ctx chart's own carrier, bank-ward traced)
    bad += check_sys_tp(slug, grid)
    # the technical-analysis prose tables
    bad += check_tech_tables(slug, cell, solo, grid)
    # the ITL prose span (itl_agg over the green n1 faces)
    bad += check_itl_span(slug, cell, grid)
    # the measured lane prose (r343: the solo span + the band and TTFT
    # interpretation sentences -- every face-derived sentence that
    # lives outside a table)
    bad += check_lane_prose(slug, solo, grid)
    # the validated-invocation blocks (config-parity byte-diff: env
    # tokens vs leg_env.txt, image, exec flags vs posture.txt)
    bad += check_invocation(slug, banks, text)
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


# the README leaderboard ladder's configured rungs and annex cells
# (the generator's CONFIGS: QCTX/GCTX + the annex wiring -- pinned
# config facts, same standing as CONFIG_CELLS)
LADDER_QCTX = [1024, 8192, 32768, 65536, 131072]
LADDER_GCTX = [1024, 8192, 32768]
README_ANNEX = {"gf8": "gf8x64", "gm8": "gm8x64", "gm4": "gm4x"}


def readme_ladder_tables(text, rungs):
    """Every leaderboard ladder-table instance in document order:
    (line_no, rows). The exact pinned header for the family's rungs
    (the r336 full-header parse-key law: a prefix key would grab a
    same-prefix table)."""
    lines = text.splitlines()
    hdr = "| Config | " + " | ".join(
        "{}K".format(r // 1024) for r in rungs) + " |"
    out = []
    for i, ln in enumerate(lines):
        if ln == hdr:
            rows = []
            for ln2 in lines[i + 2:]:        # skip header + separator
                if not ln2.startswith("|"):
                    break
                rows.append([c.strip() for c in ln2.strip("|").split("|")])
            out.append((i, rows))
    return out


def ladder_cell(banks, cell, ctx, annex_cell, met):
    """One README ladder cell re-derived: the same face the chart's
    marker draws, in the chart's own yfmt ('{:.0f}' decode / '{:.1f}'
    TTFT). Main rungs take the completion bank's r138 solo face (the
    generator's solo_face banks[0] path) with its conc-1 fallback;
    the 131072 rung takes the annex boot's conc-1 face. '-' when no
    face -- the generator's cells.get default."""
    if ctx == 131072 and annex_cell:
        d1 = conc_grid(banks[1:], annex_cell).get(131072, {}).get(1)
        if not cok(d1):
            return "-"
        if met == "decode_tps":
            return "{:.0f}".format(d1["per_user_mean_tps"])
        return "{:.1f}".format(d1["ttft_mean_s"])
    f = r138_face(banks[:1], cell, ctx)
    if f is None or f.get("ttft_s", 0) <= 0 or f.get("total_s", 0) <= 0:
        d1 = conc_grid(banks[1:], cell).get(ctx, {}).get(1)
        if not cok(d1):
            return "-"
        if met == "decode_tps":
            return "{:.0f}".format(d1["per_user_mean_tps"])
        return "{:.1f}".format(d1["ttft_mean_s"])
    if met == "decode_tps":
        return "{:.0f}".format(
            f["max_tokens"] / (f["total_s"] - f["ttft_s"]))
    return "{:.1f}".format(f["ttft_s"])


# --------------------------------------- r341: the config/constants class
# The r340 census residue (24 data-page tables) + the METHODOLOGY page
# (a walked page holding 4 more with zero r293 coverage before r341).
# One class is DERIVABLE bank-ward: the capacity cliffs (pool from the
# banked chain via pool_of_src, caps pool // (ctx + OVERHEAD)). The
# rest are config facts pinned against independent bytes (the r338
# pinned-lane-list convention): the UX-band legends (the generator's
# SPEED_BANDS/TTFT_BANDS constants, 18 duplicate sites), the two dtype
# Category menus, the two config-delta tables, and METHODOLOGY's four
# tables -- their provenance is the banked cells and harness files
# they name, existence-checked where the tree holds the artifact.
SPEED_BANDS = [
    ("< 15 tok/s", "Slow - may be slower than reading speed"),
    ("15-25 tok/s", "Acceptable - keeps pace with reading"),
    ("25-50 tok/s", "Fast - exceeds reading speed"),
    (">= 50 tok/s", "Very fast - text appears nearly instantly")]
TTFT_BANDS = [
    ("< 0.5 s", "Feels instant"),
    ("0.5-2 s", "Feels responsive"),
    ("2-5 s", "Noticeable but still acceptable"),
    ("5-10 s", "Feels slow; acceptable at higher context"),
    ("> 10 s", "Can be frustrating; users may retry or abandon")]

CLIFF_OVERHEAD = 600 + 64    # the generator's OVERHEAD (max_tokens +
#                              scheduler slack; the r139 gate)

# the generator's POOL_FACTS terminal fallback (pool_of's last resort:
# era-fixed halves and refusal facts; unexercised on the shipped
# cliffs -- every shipped row's pool comes from the chain -- disclosed)
CLIFF_POOL_FACTS = {
    "kvauto131": (198735,
                  "P6.37 G: exactly half the fp8 pool (fp16 law)"),
    "kvfp8": (397470,
              "P6.37 G: ~= fp8_e4m3 (boot-day free-memory variance)"),
    "kvauto": (None, "refusal: needs 8.73 GiB vs 6.78 GiB available"),
    "kve5m2": (None,
               "refusal: no e5m2 KV dequant path in esimd FA2 on Xe2"),
    "gkv_auto": (None,
                 "refusal expected at maxlen 40960 (needs ~28K-token pool)"),
}

CLIFF_CAP_CVS = (1024, 8192, 32768, 65536, 131072)
CLIFF_Q = [("fp8_e4m3", "qf3"),
           ("turboquant_k8v4", "tq_k8v4"),
           ("turboquant_4bit_nc", "tq_4bit"),
           ("turboquant_k3v4_nc", "tq_k3v4"),
           ("turboquant_3bit_nc", "tq_3bit"),
           ("fp8", "kvfp8"), ("auto@131072", "kvauto131"),
           ("mxfp4 (MX KV)", "kvm4"), ("mxfp8 (MX KV)", "kvm8"),
           ("mxk8v4 (MX KV)", "kvmk")]
CLIFF_G = [("fp8_e4m3", "gf8"), ("auto@16384", "gkv_auto16"),
           ("mxfp4 (MX KV)", "gkv_m4"), ("mxfp8 (MX KV)", "gkv_m8"),
           ("mxk8v4 (MX KV)", "gkv_mk"),
           ("mxfp4@128K (annex)", "gkv_m4x"),
           ("mxk8v4@128K (annex)", "gkv_mkx"),
           ("mxfp8@64K (annex)", "gkv_m8x64")]


def _cliff_rows(banks, entries):
    """The generator's capacity-cliff rows: pool + source label from
    the banked chain (pool_of), the POOL_FACTS terminal fallback, the
    no-pool dash row with the POOL_FACTS fact string (the gemma
    auto@16384 special case), caps pool // (ctx + OVERHEAD)."""
    exp = []
    for dt, cell in entries:
        pool, pool_src = pool_of_src(banks, cell)
        if not pool and cell in CLIFF_POOL_FACTS:
            pool, pool_src = CLIFF_POOL_FACTS[cell]
        if not pool:
            src = pool_src
            if cell == "gkv_auto16" and not src:
                src = ("banked BOOT_FAIL at both postures (r240b "
                       "gkv_auto/gkv_auto16: 8.23/6.9 GiB needed vs "
                       "5.63 available)")
            exp.append([dt] + ["-"] * 6 + [src])
            continue
        exp.append([dt, "{:,.0f}".format(pool)]
                   + [str(pool // (cv + CLIFF_OVERHEAD))
                      for cv in CLIFF_CAP_CVS]
                   + [pool_src])
    return exp


def check_kvdt_cliffs():
    """The two capacity-cliff tables re-derived bank-ward: pool from
    the banked posture/serve chain, caps whole-pool arithmetic."""
    bad = 0
    for slug, entries in (("qwen3.8-27b-fp8-kv-cache-dtype", CLIFF_Q),
                          ("gemma-4-31b-kv-cache-dtype", CLIFF_G)):
        path = os.path.join(ROOT, REPORTS, slug + ".md")
        with open(path, encoding="utf8") as fh:
            text = fh.read()
        rows = parse_md_table(text, "| dtype (cell) | Pool (tok) |")
        if rows is None:
            bad += fail("{}: capacity-cliff table missing".format(slug))
            continue
        exp = _cliff_rows(parse_banks_footer(text), entries)
        if rows != exp:
            i = next((i for i, (g, e) in enumerate(zip(rows, exp))
                      if g != e), None)
            got = rows[i] if i is not None and i < len(rows) else None
            want = exp[i] if i is not None else None
            bad += fail("{}: capacity-cliff row {} shows {!r}, artifacts "
                        "say {!r}".format(slug, i, got, want))
        else:
            ok("{}: capacity-cliff table traces bank-ward ({} rows; "
               "pool from the banked chain, caps pool // (ctx + {}))"
               .format(slug, len(exp), CLIFF_OVERHEAD))
    return bad


MENU_Q = [
    ["Byte-exact FP8 family", "fp8_e4m3 (incumbent), fp8, auto (fp16 KV)",
     "1- or 2-byte/elem KV with no lossy step; `auto` is fp16 KV "
     "and pays the 2-byte law — exactly half the pool",
     "fp8_e4m3, fp8; `auto` refuses at maxlen 262144 "
     "(8.73 > 6.78 GiB), serves at 131072"],
    ["MX microscaling KV", "mxfp4, mxfp8, mxk8v4",
     "OCP-MX format KV — e2m1/e4m3 data + E8M0 group scales, "
     "decoded by the native `mx_paged_decode` path "
     "(`ARC_MXKV_NATIVE=1`); trades a slice of decode speed for "
     "KV-token capacity per byte",
     "all three, native-certified (LMC-off posture)"],
    ["TurboQuant presets",
     "turboquant_k8v4, turboquant_4bit_nc, turboquant_k3v4_nc, "
     "turboquant_3bit_nc",
     "Wheel-side lossy KV presets on the same knob "
     "(`VLLM_ARC_TQ_SPEC_FIX=1` posture)",
     "all four"],
    ["Hard refusal", "fp8_e5m2",
     "No e5m2 KV dequant path in esimd FA2 on Xe2 — an "
     "engine-level kernel boundary, not a capacity one",
     "refuses at boot"]]
MENU_G = [
    ["Byte-exact FP8 family", "fp8_e4m3 (incumbent), auto (fp16 KV)",
     "1- or 2-byte/elem KV; `auto` pays the fp16 2-byte law on the 31B "
     "geometry — the pool cannot cover one 40K session",
     "fp8_e4m3 only; `auto` is a banked BOOT refusal at maxlen 40960 "
     "and at 16384 too (needs 6.9 GiB vs 5.63 GiB available — cells "
     "`gkv_auto`/`gkv_auto16`)"],
    ["MX microscaling KV", "mxfp4, mxfp8, mxk8v4",
     "OCP-MX KV (e2m1/e4m3 + E8M0 scales) via the native "
     "`mx_paged_decode` path; the pools prove the capacity thesis "
     "(mxfp4@131072 banks 238,497 tokens)",
     "**yes — serving on this image**: the r278 windowed-Triton "
     "reroute (PR #217) closed the r240b hd512 first-decode refusal; "
     "every lane measured at every banked rung below"],
    ["Weights-quant capacity lane", "mxfp4 W4A16 + fp8_e4m3 KV (`gm4x`)",
     "4-bit weights free the memory the KV pool needs — 5.15x the "
     "certified fp8 pool and the maxlen raise to 131072 in one posture",
     "**yes — the only lane that serves 128K** (26/26 faces, "
     "28.3 tok/s n1 @128K)"],
    ["Hard refusal", "fp8_e5m2",
     "No e5m2 KV dequant path in esimd FA2 on Xe2 — engine-level, "
     "same law as qwen",
     "refuses at boot"]]
MENU_Q_CELLS = ("qf3", "kvfp8", "kvauto", "kvauto131", "kvm4", "kvm8",
                "kvmk", "kve5m2", "tq_*")
MENU_G_CELLS = ("gf8", "gkv_auto", "gkv_auto16", "gkv_m4", "gkv_m8",
                "gkv_mk", "gkv_m4x", "gm4x", "gkv_e5m2")

DELTA_Q = [
    ["fp8_e4m3", "qf3", "(none — incumbent)", "262144"],
    ["fp8", "kvfp8", "ARC_KVDTYPE=fp8", "262144"],
    ["auto", "kvauto131", "ARC_KVDTYPE=auto", "131072"],
    ["auto", "kvauto", "ARC_KVDTYPE=auto — refuses", "262144"],
    ["mxfp4", "kvm4", "ARC_KVDTYPE=mxfp4 ARC_MXKV_NATIVE=1", "262144"],
    ["mxfp8", "kvm8", "ARC_KVDTYPE=mxfp8 ARC_MXKV_NATIVE=1", "262144"],
    ["mxk8v4", "kvmk", "ARC_KVDTYPE=mxk8v4 ARC_MXKV_NATIVE=1", "262144"],
    ["turboquant_*", "tq_*", "ARC_KVDTYPE=turboquant_<preset>", "262144"],
    ["fp8_e5m2", "kve5m2", "ARC_KVDTYPE=fp8_e5m2 — refuses (no kernel)",
     "-"]]
DELTA_G = [
    ["fp8_e4m3", "gf8", "(none — incumbent)"],
    ["auto", "gkv_auto16",
     "ARC_KVDTYPE=auto ARC_MAXLEN=16384 — banked BOOT_FAIL "
     "(refuses at 40960 too: 8.23 GiB needed)"],
    ["auto", "gkv_auto", "ARC_KVDTYPE=auto — refuses at 40960"],
    ["mxfp4", "gkv_m4",
     "ARC_QUANT=fp8 ARC_KVDTYPE=mxfp4 ARC_MXKV_NATIVE=1"],
    ["mxfp8", "gkv_m8",
     "ARC_QUANT=fp8 ARC_KVDTYPE=mxfp8 ARC_MXKV_NATIVE=1"],
    ["mxk8v4", "gkv_mk",
     "ARC_QUANT=fp8 ARC_KVDTYPE=mxk8v4 ARC_MXKV_NATIVE=1"],
    ["mxfp4@128K", "gkv_m4x",
     "ARC_QUANT=fp8 ARC_KVDTYPE=mxfp4 ARC_MXKV_NATIVE=1 "
     "ARC_MAXLEN=131072"],
    ["mxk8v4@128K", "gkv_mkx",
     "ARC_QUANT=fp8 ARC_KVDTYPE=mxk8v4 ARC_MXKV_NATIVE=1 "
     "ARC_MAXLEN=131072"],
    ["mxfp8@64K", "gkv_m8x64",
     "ARC_QUANT=fp8 ARC_KVDTYPE=mxfp8 ARC_MXKV_NATIVE=1 "
     "ARC_MAXLEN=65536 — the 64K closure"],
    ["mxfp8@128K", "gkv_m8x131",
     "ARC_QUANT=fp8 ARC_KVDTYPE=mxfp8 ARC_MXKV_NATIVE=1 "
     "ARC_MAXLEN=131072 — refusal probe"],
    ["fp8_e5m2", "gkv_e5m2", "ARC_KVDTYPE=fp8_e5m2 — refusal probe"]]


def _banked_cells():
    """Every cell dir that exists under any results/ bank (the
    existence derivation for config-fact cell names)."""
    cells = set()
    for bank in os.listdir(os.path.join(ROOT, "results")):
        bp = os.path.join(ROOT, "results", bank)
        if not os.path.isdir(bp):
            continue
        for cell in os.listdir(bp):
            if os.path.isdir(os.path.join(bp, cell)):
                cells.add(cell)
    return cells


def _cells_banked(cells, want, label):
    """Every named cell must exist under some bank; wildcard names
    (the tq_*/turboquant_* menu-delta rows) expand per prefix."""
    bad = 0
    for c in want:
        if "*" in c:
            pre = c.split("*")[0]
            if not any(x.startswith(pre) for x in cells):
                bad += fail("{}: no banked cell matches {!r}".format(
                    label, c))
        elif c not in cells:
            bad += fail("{}: cell {!r} is not banked".format(label, c))
    return bad


def _pinned_table(slug, text, hdr, exp, name):
    """Byte-compare one pinned table; returns bad-count."""
    rows = parse_md_table(text, hdr)
    if rows is None:
        return fail("{}: {} table missing (header {!r} not found)"
                    .format(slug, name, hdr))
    if rows != exp:
        i = next((i for i, (g, e) in enumerate(zip(rows or [], exp))
                  if g != e), None)
        got = rows[i] if i is not None and rows and i < len(rows) else None
        want = exp[i] if i is not None else None
        return fail("{}: {} row {} shows {!r}, pinned bytes say {!r}"
                    .format(slug, name, i, got, want))
    return 0


def check_config_pins():
    """The pinned config-facts class: the 18 data-page UX-band legends,
    the two dtype Category menus, and the two config-delta tables --
    independent bytes (the r338 pinned-lane-list convention), with the
    named banked cells existence-checked."""
    bad = 0
    cells = _banked_cells()
    lanes = [s for s in sorted(CONFIG_CELLS)
             if "kv-cache-dtype" not in s]
    nleg = 0
    for slug in lanes:
        path = os.path.join(ROOT, REPORTS, slug + ".md")
        with open(path, encoding="utf8") as fh:
            text = fh.read()
        for hdr, pairs, name in (
                ("| Speed | User experience |", SPEED_BANDS,
                 "UX speed-band legend"),
                ("| TTFT | User experience |", TTFT_BANDS,
                 "UX TTFT-band legend")):
            exp = [list(r) for r in pairs]
            b = _pinned_table(slug, text, hdr, exp, name)
            if b:
                bad += b
            else:
                nleg += 1
    if not bad:
        ok("UX band legends pinned at every lane site ({} tables)"
           .format(nleg))
    for slug, menu, menu_cells in (
            ("qwen3.8-27b-fp8-kv-cache-dtype", MENU_Q,
             MENU_Q_CELLS),
            ("gemma-4-31b-kv-cache-dtype", MENU_G, MENU_G_CELLS)):
        path = os.path.join(ROOT, REPORTS, slug + ".md")
        with open(path, encoding="utf8") as fh:
            text = fh.read()
        b = _pinned_table(slug, text, "| Category | dtypes |", menu,
                          "dtype category menu")
        b += _cells_banked(cells, menu_cells, slug + " menu cells")
        if b:
            bad += b
        else:
            ok("{}: dtype category menu pinned ({} rows; named cells "
               "banked)".format(slug, len(menu)))
    for slug, delta in (
            ("qwen3.8-27b-fp8-kv-cache-dtype", DELTA_Q),
            ("gemma-4-31b-kv-cache-dtype", DELTA_G)):
        path = os.path.join(ROOT, REPORTS, slug + ".md")
        with open(path, encoding="utf8") as fh:
            text = fh.read()
        dcells = [r[1] for r in delta]
        b = _pinned_table(slug, text, "| dtype | cell | delta |",
                          delta, "config-delta table")
        b += _cells_banked(cells, dcells, slug + " delta cells")
        if b:
            bad += b
        else:
            ok("{}: config-delta table pinned ({} rows; named cells "
               "banked)".format(slug, len(delta)))
    return bad


METH_IDENTITY = [
    ["Harnesses", "`tools/ar/p138/p138_face.py` (solo), "
     "`tools/ar/p139/p139_conc.py` (concurrency)"],
    ["Banks",
     "`results/2026-11-29-p649-r287-complete/` (r287, the completion "
     "bank), `results/2026-11-24-p647-r240-reports/` (r240), "
     "`results/2026-11-30-p649-r288-conc-gemma/`, "
     "`results/2026-11-30-p649-r290-conc-qwen/` (the conc-completion "
     "battery: the conc grids, gemma half r288 + qwen half r290), "
     "`results/2026-11-25-p647-r241-mxkv-lmcfree/` (r241, superseded "
     "by the conc-completion re-measurement), "
     "`results/2026-11-24-p647-r240b-conc/` (r240b, superseded), "
     "`results/2026-11-24-p647-r240c-gemma128k/` (gemma 128K annex + "
     "64K closure; the gm8x control rows stay this bank's)"],
    ["Engine", "vLLM v0.30.0 — vllm-arc fork, current certified image "
     "`vllm-arc:v0.30.0-b70-cert32` (the reports' measurement legs "
     "ran on its byte-identical default posture; per-report banks "
     "cited below), XPU graphs, TP2"],
    ["Hardware", "2x Intel Arc Pro B70 (BMG-G31, 32 GB each), host "
     "64 GB RAM, close-out F defaults"],
    ["Date", "2026-11-30"]]
METH_METRICS = [
    ["TTFT", "Request submission (common barrier) to the first "
     "streamed token, client-side on the rig loopback. At concurrency "
     "1 this is pure prefill (queue ~0)."],
    ["Per-user speed", "600 output tokens / decode window "
     "(`total - ttft`) per request — spec-aware: with MTP one stream "
     "chunk carries multiple accepted tokens, and the numerator is "
     "the true token count, not the chunk count."],
    ["Aggregate throughput", "n x 600 tokens / wall clock, where wall "
     "is the slowest request's total. Includes the staggered-start "
     "and slowest-user tail: the honest saturated-burst number."],
    ["Prefill rate", "Context length / TTFT at concurrency 1 "
     "(client-observed; includes chunk drain and the "
     "decode-transition tail — the engine-side device rate is "
     "higher)."],
    ["ITL p50/p90/p99", "Gaps between consecutive streamed chunks, "
     "per request; aggregated as median-of-p50s and max-of-p90/p99 "
     "(worst user)."],
    ["Added wait (n)", "ttft_mean(n) - ttft_mean(1): derived "
     "queue+prefill-share stagger under the barrier burst."],
    ["Scaling efficiency", "aggregate(n) / (n x aggregate(1)); "
     "100% = ideal linear scaling."],
    ["KV pool", "Parsed from the booted engine log "
     "(`KV cache size: N tokens`) and banked per cell in "
     "`posture.txt`."]]


def check_methodology():
    """The METHODOLOGY page -- a walked page that held four tables
    with zero r293 coverage before r341: the identity table (pinned,
    its banks + harness files existence-checked), the metric
    definitions (pinned), and the two Experience-header band legends
    (the same generator constants)."""
    path = os.path.join(ROOT, REPORTS, "METHODOLOGY.md")
    with open(path, encoding="utf8") as fh:
        text = fh.read()
    bad = 0
    b = _pinned_table("METHODOLOGY", text, "| Field | Value |",
                      METH_IDENTITY, "identity table")
    if not b:
        # existence derivation: every results/ bank named in the Banks
        # row + the two harness files must be real
        for m in re.findall(r"`(results/[^`]+/?)`", text):
            if not os.path.isdir(os.path.join(ROOT, m.rstrip("/"))):
                b += fail("METHODOLOGY: named bank {} is not in the "
                          "tree".format(m))
        for f in ("tools/ar/p138/p138_face.py",
                  "tools/ar/p139/p139_conc.py"):
            if not os.path.isfile(os.path.join(ROOT, f)):
                b += fail("METHODOLOGY: named harness {} absent"
                          .format(f))
    bad += b
    bad += _pinned_table("METHODOLOGY", text, "| Metric | Definition |",
                         METH_METRICS, "metric definitions")
    bad += _pinned_table("METHODOLOGY", text, "| Speed | Experience |",
                         [list(r) for r in SPEED_BANDS],
                         "UX speed-band legend")
    bad += _pinned_table("METHODOLOGY", text, "| TTFT | Experience |",
                         [list(r) for r in TTFT_BANDS],
                         "UX TTFT-band legend")
    if not bad:
        ok("METHODOLOGY: 4 tables pinned (identity + metrics + the two "
           "Experience legends; named banks + harness files exist)")
    return bad


def check_readme_ladders():
    """The r337 README leaderboard ladder tables re-derived
    cell-by-cell: every ladder cell on the reports index page traces
    to the same banked face its chart's label draws -- the bank ->
    table link (the table -> chart link is the check_currency r336/
    r337 carrier law). Returns a defect count."""
    with open(os.path.join(ROOT, REPORTS, "README.md"),
              encoding="utf8") as fh:
        text = fh.read()
    # the corpus footer is uniform: any lane page's Banks: line is the
    # full derivation-bank list (the standing footer law)
    with open(os.path.join(ROOT, REPORTS, "qwen3.8-27b-fp8-k3.md"),
              encoding="utf8") as fh:
        banks = parse_banks_footer(fh.read())
    bad = 0
    for tag, rungs, lanes in [
            ("qwen3.8-27b", LADDER_QCTX,
             [("FP8 MTP k3", "qf3"), ("FP8 no MTP", "qf0"),
              ("MXFP8 MTP k3", "q83"), ("MXFP8 no MTP", "q80"),
              ("MXFP4 W4A16 MTP k3", "q43"),
              ("MXFP4 W4A16 no MTP", "q40")]),
            ("gemma-4-31b", LADDER_GCTX,
             [("FP8 no MTP", "gf8"), ("MXFP8 no MTP", "gm8"),
              ("MXFP4 W4A16 no MTP", "gm4")])]:
        # the 131072 rung joins the ladder only when an annex face
        # banks it (the generator's lctxs union)
        rungs_full = list(rungs)
        for _, cell in lanes:
            acell = README_ANNEX.get(cell)
            if acell and cok(conc_grid(banks[1:], acell)
                             .get(131072, {}).get(1)):
                rungs_full = rungs + [131072]
                break
        inst = readme_ladder_tables(text, rungs_full)
        if len(inst) != 2:
            bad += fail("README: expected 2 {} ladder tables, "
                        "found {}".format(tag, len(inst)))
            continue
        for (i, rows), met in zip(inst, ["decode_tps", "ttft_s"]):
            # document order is the emission order: the decode chart
            # and its table precede the TTFT pair
            exp = []
            for lab, cell in lanes:
                row = [lab]
                for r in rungs_full:
                    row.append(ladder_cell(banks, cell, r,
                                           README_ANNEX.get(cell), met))
                exp.append(row)
            if rows != exp:
                first = next((k for k, (g, e) in
                              enumerate(zip(rows, exp)) if g != e), None)
                bad += fail("README {} {} ladder (line {}): row {} "
                            "shows {!r}, artifacts say {!r}".format(
                                tag, met, i + 1, first,
                                rows[first] if first is not None else rows,
                                exp[first] if first is not None else exp))
            else:
                ok("README {} {} ladder traces ({} rows x {} "
                   "rungs)".format(
                       tag, "decode" if met == "decode_tps" else "ttft",
                       len(exp), len(rungs_full)))
    return bad


# the README summary tables' pinned header (byte-exact; the gemma form
# is the qwen form + " 128K annex |") and lane facts (the generator's
# CONFIGS order and strings)
SUMMARY_HDR = ("| Report | Precision | MTP | Peak decode (solo) | "
               "Per-user @ c8, 8K | Agg @ c8, 8K | Tokens/hr @ c8 | "
               "TTFT max @ c8 (s) | Chat capacity (8K) | Outcome |")
SUMMARY_ANNEX_OVERHEAD = 600 + 64   # max_tokens + scheduler slack; the
#                                    generator's OVERHEAD (r139 gate)
SUMMARY_LANES = [
    ("qwen3.8-27b", LADDER_QCTX, [
        ("qwen3.8-27b-fp8-k3", "FP8 (fp8 checkpoint, compressed-tensors)",
         "MTP k3", "qf3"),
        ("qwen3.8-27b-fp8-k0", "FP8 (fp8 checkpoint, compressed-tensors)",
         "no MTP", "qf0"),
        ("qwen3.8-27b-mxfp8-k3", "MXFP8 (online, bf16 base checkpoint)",
         "MTP k3", "q83"),
        ("qwen3.8-27b-mxfp8-k0", "MXFP8 (online, bf16 base checkpoint)",
         "no MTP", "q80"),
        ("qwen3.8-27b-mxfp4-k3", "MXFP4 W4A16 (online, bf16 base checkpoint)",
         "MTP k3", "q43"),
        ("qwen3.8-27b-mxfp4-k0", "MXFP4 W4A16 (online, bf16 base checkpoint)",
         "no MTP", "q40")]),
    ("gemma-4-31b", LADDER_GCTX, [
        ("gemma-4-31b-fp8", "FP8 (online, bf16 base checkpoint)",
         "no MTP", "gf8"),
        ("gemma-4-31b-mxfp8", "MXFP8 (online, bf16 base checkpoint)",
         "no MTP", "gm8"),
        ("gemma-4-31b-mxfp4", "MXFP4 W4A16 (online, bf16 base checkpoint)",
         "no MTP", "gm4")]),
]


def _summary_rows(text, hdr):
    """Rows of the summary table whose header line is hdr byte-exact
    (the r336 full-header parse-key law: the qwen header is a strict
    prefix of the gemma header, so prefix matching would mis-grab)."""
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if ln == hdr:
            rows = []
            for ln2 in lines[i + 2:]:        # skip header + separator
                if not ln2.startswith("|"):
                    break
                rows.append([c.strip() for c in ln2.strip("|").split("|")])
            return rows
    return None


def _solo_decode(banks, cell, ctx):
    """decode_tps + the generator's solo_face precedence at one rung:
    the completion bank's r138 face, else the first footer conc bank's
    valid c-ctx n1 face. None when neither banks a face."""
    f = r138_face(banks[:1], cell, ctx)
    if f and f.get("ttft_s", 0) > 0 and f.get("total_s", 0) > 0:
        return f["max_tokens"] / (f["total_s"] - f["ttft_s"])
    for b in banks[1:]:
        p = os.path.join(ROOT, b, cell,
                         "p139_conc_{}_c{}_n1.json".format(cell, ctx))
        if os.path.isfile(p):
            d = load_json(p)
            if cok(d):
                return d["per_user_mean_tps"]
    return None


def _conc_n_face(banks, cell, ctx, n):
    """The first footer bank's c{ctx} n{n} conc face (the generator's
    load_conc argv-order precedence)."""
    for b in banks[1:]:
        p = os.path.join(ROOT, b, cell,
                         "p139_conc_{}_c{}_n{}.json".format(cell, ctx, n))
        if os.path.isfile(p):
            return load_json(p)
    return None


def _outcome_txt(banks, cell):
    """The generator's outcome(): first footer bank holding the cell's
    outcome.txt."""
    for b in banks:
        p = os.path.join(ROOT, b, cell, "outcome.txt")
        if os.path.isfile(p):
            with open(p, encoding="utf8", errors="replace") as fh:
                return fh.read().strip()
    return "MISSING"


def _hr_cell(tps):
    """The generator's _hr_col."""
    v = tps * 3600
    return "{:.2f}M".format(v / 1e6) if v >= 1e6 else "{:d}K".format(
        int(v / 1e3))


def _uc_short_cell(banks, cell, annex_cell):
    """The generator's _uc_short for USE_CASES[0] (Interactive chat,
    8K, TTFT < 10 s · speed >= 15 tok/s -- the README's Chat capacity
    (8K) column): the green 8K conc grid of the main cell, else the
    annex cell's, through the SAME uc_verdict mirror the lane pages'
    guidance check runs every pass; the note's short form (split at
    ' ('), else '{cap} req'; '-' when neither cell holds a green
    face. The recommendation cells therefore trace bank-ward like
    every other column -- the verdict mirror is a re-derivation of
    the banked faces, not a copy of any page prose."""
    for c2 in ([cell] + ([annex_cell] if annex_cell else [])):
        cd = {n: d for n, d in
              conc_grid(banks, c2).get(8192, {}).items() if cok(d)}
        if cd:
            cap, note = uc_verdict(cd, USE_CASES[0][2], USE_CASES[0][3])
            return note.split(" (")[0] if note else "{} req".format(cap)
    return "-"


def check_readme_summary():
    """The r338 README summary tables re-derived cell-by-cell: the two
    leaderboard tables' every cell traces to the same banked
    faces/records/derivations the generator reads -- the bank ->
    table link for the last untraced table class on the index page
    (the table -> chart link is the check_currency r336/r337 carrier
    law; the bar labels draw these columns). The Chat capacity
    column traces through the r339 _uc_short_cell mirror: the green
    8K conc grids through the same uc_verdict mirror the lane pages'
    guidance check runs (a re-derivation from the banked faces -- the
    r338 'by design' scoping was retired once the mirror's
    provenance was recognized: r293 already held and control-used
    the verdict engine for the lane pages). Returns a defect
    count."""
    with open(os.path.join(ROOT, REPORTS, "README.md"),
              encoding="utf8") as fh:
        text = fh.read()
    with open(os.path.join(ROOT, REPORTS, "qwen3.8-27b-fp8-k3.md"),
              encoding="utf8") as fh:
        banks = parse_banks_footer(fh.read())
    bad = 0
    for fam, rungs, lanes in SUMMARY_LANES:
        hdr = SUMMARY_HDR + (" 128K annex |" if fam == "gemma-4-31b" else "")
        rows = _summary_rows(text, hdr)
        if rows is None:
            bad += fail("README: {} summary table header absent".format(fam))
            continue
        if len(rows) != len(lanes):
            bad += fail("README: {} summary table shows {} rows, "
                        "expected {}".format(fam, len(rows), len(lanes)))
            continue
        for row, (slug, quant, mtp, cell) in zip(rows, lanes):
            d8 = _conc_n_face(banks, cell, 8192, 8)
            ok8 = cok(d8)
            # the peak cell: max decode over the lane's configured rungs
            pk = None
            for r in rungs:
                v = _solo_decode(banks, cell, r)
                if v is not None and (pk is None or v > pk[0]):
                    pk = (v, r)
            exp = ["[{}]({}.md)".format(slug, slug), quant, mtp,
                   ("{:.1f} tok/s @ {}K".format(pk[0], pk[1] // 1024)
                    if pk else "-"),
                   "{:.1f}".format(d8["per_user_mean_tps"]) if ok8 else "-",
                   "{:.0f}".format(d8["agg_tps_wall"]) if ok8 else "-",
                   _hr_cell(d8["agg_tps_wall"]) if ok8 else "-",
                   ttft_str(d8["ttft_max_s"]) if ok8 else "-",
                   _uc_short_cell(banks, cell, README_ANNEX.get(cell)),
                   _outcome_txt(banks, cell)]
            if fam == "gemma-4-31b":
                acell = README_ANNEX[cell]
                d1 = _conc_n_face(banks, acell, 131072, 1)
                if cok(d1):
                    pool = kv_pool(banks, acell)
                    cap = pool // (131072 + SUMMARY_ANNEX_OVERHEAD) \
                        if pool else None
                    exp.append("{:.1f} tok/s solo · cap {}".format(
                        d1["per_user_mean_tps"], cap if cap else "?"))
                else:
                    exp.append(_outcome_txt(banks, acell))
            for k, (g, e) in enumerate(zip(row, exp)):
                if e is None:
                    continue
                if g != e:
                    bad += fail("README {} summary row {}: col {} "
                                "shows {!r}, artifacts say {!r}".format(
                                    fam, slug, k, g, e))
        ok("README {} summary table traces ({} rows x every col; "
           "Chat capacity via the uc_verdict mirror)".format(
               fam, len(lanes)))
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
    # multi-cell KV reports: footer + main dtype table + ladder row-by-row
    bad += check_kvdt_report("qwen3.8-27b-fp8-kv-cache-dtype",
                             KVDTS_Q, KV139_Q, LANE_CELLS_Q)
    checked += 1
    bad += check_kvdt_report("gemma-4-31b-kv-cache-dtype",
                             KVDTS_G, KV139_G, LANE_CELLS_G)
    checked += 1
    # the qwen report's TurboQuant preset table
    qk = os.path.join(ROOT, REPORTS, "qwen3.8-27b-fp8-kv-cache-dtype.md")
    with open(qk, encoding="utf-8") as fh:
        bad += check_tq_table(parse_banks_footer(fh.read()),
                              "qwen3.8-27b-fp8-kv-cache-dtype")
    # the per-preset concurrency grids (r340) + the gemma 64K closure
    bad += check_kvdt_conc("qwen3.8-27b-fp8-kv-cache-dtype",
                           KV_TQ_PRESETS, KV_MX_Q,
                           (1024, 8192, 32768, 65536, 131072),
                           "qwen fp8 k3", KV_QWEN_REFUSED_SHORT)
    bad += check_kvdt_conc("gemma-4-31b-kv-cache-dtype", [],
                           KV_MX_G, (1024, 8192, 32768),
                           "gemma online-fp8", KV_GEMMA_REFUSED_SHORT)
    bad += check_kvdt_64k("gemma-4-31b-kv-cache-dtype")
    # r344: the two derived interpretation sentences on the qwen
    # KV-dtype page (the TQ cost-of-capacity sentence + the MX-vs-fp8
    # bands) -- the residue census's measured members, re-derived
    bad += check_kvdt_prose("qwen3.8-27b-fp8-kv-cache-dtype",
                            KV_TQ_PRESETS, KV_MX_Q)
    # the r337 README leaderboard ladders (the index page's own tables)
    bad += check_readme_ladders()
    checked += 1
    # the r338 README summary tables (the index leaderboard's
    # measured/artifact cells; the bar labels' carrier columns)
    bad += check_readme_summary()
    checked += 1
    # the r341 config/constants class: the two capacity cliffs
    # (bank-ward re-derivation), the pinned legends/menus/deltas,
    # and the METHODOLOGY page's four tables
    bad += check_kvdt_cliffs()
    checked += 1
    bad += check_config_pins()
    checked += 1
    bad += check_methodology()
    checked += 1
    # r344: the structural skeleton pin on the remaining walked pages
    # (the 9 lane pages pin inside check_report; the kv/index/
    # METHODOLOGY pages pin here -- the silent-SKIP class closed
    # corpus-wide)
    for slug in ("qwen3.8-27b-fp8-kv-cache-dtype",
                 "gemma-4-31b-kv-cache-dtype", "README", "METHODOLOGY"):
        with open(os.path.join(ROOT, REPORTS, slug + ".md"),
                  encoding="utf-8") as fh:
            bad += check_page_skeleton(slug, fh.read())
    # r344: the residue prose pins -- the config/identity strings and
    # the hand-annotated kv/index paragraphs held to the shipped bytes
    # line-for-line (the 69-line census residue's pinned share)
    bad += check_prose_pins()
    if bad:
        print("R293_TRUTHCHECK_FAIL: {} failure(s) across {} "
              "reports".format(bad, checked))
        return 1
    print("R293_TRUTHCHECK_OK: {} reports, every traced value "
          "re-derives from the banked artifacts".format(checked))
    return 0


if __name__ == "__main__":
    sys.exit(main())
