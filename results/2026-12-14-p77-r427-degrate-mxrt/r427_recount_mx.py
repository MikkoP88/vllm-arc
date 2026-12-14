# r427_recount_mx.py -- THE MX CENSUS SECTION: the idx / mamba round-trip
# registry (the r427 mx overlay at the two connector seats the r424 scope law
# named) over the banked windows -- WITH THE LINE-FORM DEFECT MODEL.
#   THE DEFECT (the leg's own honest RED, 6 of the 7 GATE_FAILs): the
#     shipped census reads `ln.startswith("[mxwrap] ")` / `("[r427mx]
#     store")` -- but the serve-log lines carry the vLLM logger prefix
#     "(Worker_TP0 pid=963) [mxwrap] ..." / "(EngineCore pid=719)
#     [r427mx] store ...", so the census read ZERO from logs that hold the
#     registry lines (the whole-log counts prove them present). The gate
#     lines honestly FAILED on the zeros; the fix is one derived line (a
#     prefix-stripping re.sub after the strip), never a retype.
#   THE EMBEDDED READER, VERBATIM: mx_census_all is extracted from the
#     AS-RUN runner bytes and re-executed with its own body on STDIN over
#     the bank's bat/win + serveC_afterbat.log; its stdout must be
#     BYTE-IDENTICAL to the banked mx_census.txt -- the ZERO-READ, the
#     defect's own output, reproduced by the reader's own bytes.
#   THE TRUE CENSUS, DERIVED: the SAME body with exactly ONE surgical
#     insertion (the prefix strip, its needle read off the shipped body
#     and its count asserted) -- the fix-forward reader -- executed the
#     same way; an independent PREFIX-TOLERANT regex twin re-derives every
#     term from the raw window bytes and must agree with it line by line.
#   THE REGISTRY'S OWN LAWS, asserted on the whole-log TRUE lines (each
#     follows from the as-run overlay's own bookkeeping): the si / li
#     counters are per tier per worker, monotone in event order across
#     the WHOLE LOG (the census windows are a SUBSET -- the boot warmup
#     consumed si 0..6 before the churn's first store, so si=7 at start=0
#     is the P2 load's own src_si); a miss carries the -1/0 forms; a
#     hit's src_start == the start of its first store line (si ==
#     src_si, same tier + worker); a load under the first store's start
#     reads pos=1 (that start is in every digest's starts set by
#     construction); pos=1 under another start needs nstarts>=2; p1n
#     implies hit, zhit implies hit+zero; and THE IDX-TIER KEY-LINEAGE
#     LAW: zero posm over every whole-log idx load. The mam tier's posm
#     is STRUCTURAL (its store seat records start=0 always while its
#     loads carry the true chunk start -- RECORDED, the r428 gate
#     restatement's subject).
#   THE GATE LINES: each R427_C_MX* line re-derived from the mx_gate terms
#     -- the SIX FAIL arms route on the SHIPPED zeros (the banked fact);
#     the TRUE-census routing is RECORDED beside them (the fix-forward
#     verdict, never gated this leg); the R427_MX_END string re-composed
#     from the runner's own MXV template with the runner's own vfield map
#     (both extracted); the verdict line's _mx_ term == it.
import collections
import re

WIN_TAGS = (["P1", "P2"] + ["L{}".format(n) for n in range(1, 11)] + ["N{}".format(n) for n in range(1, 11)]
            + ["LS{}".format(n) for n in range(1, 7)] + ["NS{}".format(n) for n in range(1, 7)]
            + ["R{}L".format(n) for n in range(1, 5)] + ["R{}N".format(n) for n in range(1, 5)])
LOADED = ({"P2"} | {"L{}".format(n) for n in range(1, 11)} | {"LS{}".format(n) for n in range(1, 7)}
          | {"R{}L".format(n) for n in range(1, 5)})
NATIVE = ({"P1"} | {"N{}".format(n) for n in range(1, 11)} | {"NS{}".format(n) for n in range(1, 7)}
          | {"R{}N".format(n) for n in range(1, 5)})

# the vLLM logger prefix the serve log puts before every overlay line
PREFIX = r"(?:\((?:Worker_TP\d|EngineCore) pid=\d+\) )?"


def overlay_fields(src, head):
    """the as-run overlay's own print statement: the output field names in
    order (every `<name>={` of its f-string parts), never typed."""
    i = src.index(head)
    j = src.index("flush=True)", i)
    return tuple(re.findall(r"(\w+)=\{", src[i:j]))


def line_rx(prefix, fields):
    """PREFIX-TOLERANT: the registry lines carry the logger prefix; the
    shipped census's startswith forms are the defect this module models."""
    return re.compile(r"^" + PREFIX + re.escape(prefix) + r" " + r" ".join(
        r"tier=(\w+)" if f == "tier" else re.escape(f) + r"=(-?\d+)" for f in fields) + r"$")


def find(text, prefix):
    m = re.search(re.escape(prefix) + ".*", text, re.M)
    return m.group(0) if m else ""


def run(H):
    leg, markers, leglog, runner = H["LEG"], H["markers"], H["leglog"], H["runner"]
    rd, raw, check = H["rd"], H["raw"], H["check"]
    bat = leg / "bat"
    print("  -- the mx census: the registry at the idx + mamba connector seats")
    body = H["grab_heredoc"]("mx_census_all")
    check('LOADED = {"P2"}' in body and 'elif ln.startswith("[r427mx] load"):' in body
          and "if hit and not zh:" in body and "sorted(LOADED | NATIVE, key=lambda t: (t not in LOADED, t))" in body,
          "mx_census_all extraction form")
    # the as-run overlay (its md5 pinned in the provenance block) names the
    # output fields; the census prints name their keys
    ov = rd(H["D"] / "as_run" / "r427_mxrt_probe_det.py")
    sf = overlay_fields(ov, 'print(f"[r427mx] store ')
    lf = overlay_fields(ov, 'print(f"[r427mx] load ')
    check(sf == ("tier", "si", "start", "bytes", "zero", "p1", "pid")
          and lf == ("tier", "li", "start", "bytes", "hit", "miss", "zero", "zhit", "pos", "p1n",
                     "src_si", "src_start", "nstarts", "pid"),
          "the registry line fields (read off the as-run overlay's print statements)",
          "store {} fields / load {} fields".format(len(sf), len(lf)))
    srx, lrx = line_rx("[r427mx] store", sf), line_rx("[r427mx] load", lf)
    ck = re.findall(r"(\w+)=\{\}", re.search(r'print\("mx_census \{\} \{\} (.*?)"\.format\(\n', body, re.S).group(1))
    gk = re.findall(r"(\w+)=\{\}", re.search(r'print\("mx_gate (.*?)"\.format\(\n', body, re.S).group(1))

    # ---- THE EMBEDDED READER, VERBATIM: the shipped census over the bank's
    # own windows == the banked bytes (the ZERO-READ, the defect's output)
    rc, out, err = H["run_stdin"](body, [bat / "win", leg / "serveC_afterbat.log"])
    o_txt = raw(leg / "mx_census.txt")
    check(rc == 0 and out == o_txt, "mx_census.txt == the verbatim census over the bank's windows",
          "lines={}".format(len(o_txt.split("\n")) - 1))
    check(o_txt.rstrip("\n") in markers, "markers.txt carries the census text (the tee'd span)")
    clines = o_txt.rstrip("\n").split("\n")
    per = {}
    for ln in clines:
        w = ln.split(" ")
        if w[0] == "mx_census":
            per[w[1]] = (w[2], dict(t.split("=", 1) for t in w[3:] if "=" in t))
    boot = {}
    for t in clines[-2].split(" ")[1:]:
        if t.startswith("("):
            break
        boot[t.split("=", 1)[0]] = t.split("=", 1)[1]
    mxg = H["census"]("mx_gate")
    check(clines[0].startswith("mx_census ") and clines[-2].startswith("mx_boot ")
          and clines[-1].startswith("mx_gate ") and sorted(per) == sorted(WIN_TAGS)
          and list(per) == sorted(per, key=lambda t: (t not in LOADED, t))
          and set(mxg) == set(gk) and all(set(v[1]) == set(ck) for v in per.values()),
          "the census shape: 42 windows in the runner's own order, keys == the print statements' own",
          "windows={} census keys={} gate keys={}".format(len(per), len(ck), len(gk)))

    # ---- THE DEFECT MODEL, part 1: the shipped census read ZERO because its
    # startswith forms cannot match the logger-prefixed serve-log lines. The
    # registry lines ARE in the banked bytes -- proven by the twin below; the
    # shipped mx_gate / mx_boot terms are the all-zero read.
    zero_boot = {"wrap_installed", "wfail", "deferred", "notinst", "wholelog_stores",
                 "wholelog_loads", "rtfail"}
    check(all(boot[k] == "0" for k in zero_boot)
          and all(v[1][k] == "0" for v in per.values() for k in ("stores", "loads", "hit",
                                                                 "armed", "idx_stores", "mam_stores")),
          "the shipped census is the ZERO-READ (the line-form defect's own output)",
          "boot zeros={} / every window stores=0 loads=0".format(len(zero_boot)))

    # ---- THE TRUE CENSUS, DERIVED (never retyped): the SAME shipped body
    # with exactly ONE surgical insertion -- the prefix strip after the
    # strip line (its needle read off the shipped body, its count asserted)
    fix_needle = 'ln = raw.decode("utf-8", "replace").strip()'
    fix_body = body.replace("import os\nimport sys",
                            "import os\nimport re\nimport sys").replace(
        fix_needle, fix_needle + '\n        ln = re.sub(r"^\\((?:Worker_TP\\d|EngineCore) pid=\\d+\\) ", "", ln)')
    check(body.count(fix_needle) == 1 and body.count("import os\nimport sys") == 1
          and fix_needle + "\n        ln = re.sub" in fix_body,
          "the one-line prefix fix DERIVED from the shipped body (the needle, not a retype)")
    rc2, out2, err2 = H["run_stdin"](fix_body, [bat / "win", leg / "serveC_afterbat.log"])
    check(rc2 == 0, "the fixed census executes (the same argv, the same inputs)", "rc=0")
    tlines = out2.rstrip("\n").split("\n")
    tper, tboot_ln, tgate_ln = {}, tlines[-2], tlines[-1]
    for ln in tlines:
        w = ln.split(" ")
        if w[0] == "mx_census":
            tper[w[1]] = (w[2], dict(t.split("=", 1) for t in w[3:] if "=" in t))
    tg = dict(t.split("=", 1) for t in tgate_ln.split(" ", 1)[1].split(" (")[0].split())
    tboot = dict(t.split("=", 1) for t in tboot_ln.split(" ", 1)[1].split(" (")[0].split())
    check(set(tg) == set(gk) and sorted(tper) == sorted(WIN_TAGS)
          and all(v[0] == "ok" for v in tper.values()),
          "the fixed census shape == the shipped shape (the same reader, the lines found)",
          "true stores={} loads={} wholelog {}+/{}".format(
              sum(int(v[1]["stores"]) for v in tper.values()),
              sum(int(v[1]["loads"]) for v in tper.values()),
              tboot["wholelog_stores"], tboot["wholelog_loads"]))
    print("  {:<44}    {}".format("RECORD: the line-form defect", "shipped mx_boot {} | fixed mx_boot {}".format(
        " ".join(boot[k] for k in sorted(zero_boot)), " ".join(tboot[k] for k in sorted(zero_boot)))))

    # ---- THE INDEPENDENT TWIN: prefix-tolerant regex field capture per
    # window == the TRUE census field by field; the BOOKKEEPING LAWS live
    # on the WHOLE LOG (the counters are per tier per worker, monotone in
    # event order, and the windows are a subset of the log's lines).
    tw = {}
    laws_bad = []
    n_missing = 0
    for tag in WIN_TAGS:
        t = collections.Counter()
        try:
            data = raw(bat / "win" / (tag + ".log"))
        except OSError:                           # a missing window: the count 0 it represents
            n_missing += 1
            tw[tag] = t
            continue
        for ln in data.split("\n"):
            ln = ln.strip()
            m = srx.match(ln)
            if m:
                d = dict(zip(sf, m.groups()))
                t["stores"] += 1
                t["armed"] += int(d["p1"])
                t["zero_store"] += int(d["zero"])
                if d["tier"] in ("idx", "mam"):
                    t[d["tier"] + "_stores"] += 1
                    t["a_" + d["tier"]] += int(d["p1"])
                continue
            m = lrx.match(ln)
            if m:
                d = dict(zip(lf, m.groups()))
                hit, zh, st = int(d["hit"]), int(d["zhit"]), int(d["start"])
                t["loads"] += 1
                t["hit"] += hit
                t["miss"] += int(d["miss"])
                t["pos"] += int(d["pos"])
                t["zhit"] += zh
                t["p1n"] += int(d["p1n"])
                if hit and not zh:
                    t["posunk" if st == -1 else ("posk" if int(d["pos"]) else "posm")] += 1
                if d["tier"] in ("idx", "mam"):
                    t[d["tier"] + "_loads"] += 1
                    t[d["tier"] + "_hit"] += hit
                    t[d["tier"] + "_zhit"] += zh
                continue
            if "[r427mx] RT-FAIL" in ln:
                t["rtfail"] += 1
            elif "[r427mx]" in ln:
                laws_bad.append(tag + " unformed-registry-line")
        tw[tag] = t
    bad = []
    for tag in WIN_TAGS:
        state, c = tper[tag]
        diff = [k for k in ck if int(c[k]) != tw[tag].get(k, 0)]
        if diff or state != "ok":
            bad.append("{}:{}".format(tag, ",".join(k + "!" + c[k] + "/" + str(tw[tag].get(k, 0)) for k in diff)))
    check(not bad, "the TRUE census == the prefix-tolerant regex twin, field by field",
          ("; ".join(bad)[:200] if bad else "stores={} loads={}".format(
              sum(tw[t]["stores"] for t in WIN_TAGS), sum(tw[t]["loads"] for t in WIN_TAGS))))
    # ---- THE WHOLE-LOG LAWS (the overlay's own bookkeeping, read from
    # the same serve log the census's boot terms read)
    wl_raw = raw(leg / "serveC_afterbat.log")
    seq_s, seq_l = collections.defaultdict(list), collections.defaultdict(list)
    si_start, wl_posm = {}, collections.Counter()
    mam_st_starts, mam_ld_starts = set(), set()
    for ln in wl_raw.split("\n"):
        m = srx.match(ln.strip())
        if m:
            d = dict(zip(sf, m.groups()))
            seq_s[(d["tier"], d["pid"])].append(int(d["si"]))
            si_start[(d["tier"], d["pid"], int(d["si"]))] = int(d["start"])
            if d["tier"] == "mam":
                mam_st_starts.add(int(d["start"]))
            continue
        m = lrx.match(ln.strip())
        if m:
            d = dict(zip(lf, m.groups()))
            seq_l[(d["tier"], d["pid"])].append(int(d["li"]))
            # the overlay's own per-load forms (_mx_load): a miss carries
            # the -1/0 forms; a hit names its FIRST store; the first
            # store's start is in every digest's starts set by
            # construction, so a load under it reads pos=1; pos=1 under
            # another start needs nstarts >= 2; p1n implies hit; zhit
            # implies hit+zero
            hit, st = int(d["hit"]), int(d["start"])
            if int(d["miss"]) == 1 and not (d["src_si"] == "-1" and d["src_start"] == "-1"
                                             and d["nstarts"] == "0" and d["pos"] == "0"
                                             and d["zhit"] == "0" and d["p1n"] == "0"):
                laws_bad.append("miss-carries-source")
            if hit == 1 and not (d["miss"] == "0" and int(d["src_si"]) >= 0 and int(d["nstarts"]) >= 1):
                laws_bad.append("hit-without-source")
            if hit == 1 and si_start.get((d["tier"], d["pid"], int(d["src_si"]))) != int(d["src_start"]):
                laws_bad.append("src_start-not-the-first-store")
            if hit == 1 and st == int(d["src_start"]) and d["pos"] != "1":
                laws_bad.append("pos-under-the-first-start")
            if hit == 1 and d["pos"] == "1" and st != int(d["src_start"]) and int(d["nstarts"]) < 2:
                laws_bad.append("pos-needs-a-second-start")
            if d["p1n"] == "1" and hit != 1:
                laws_bad.append("p1n-without-hit")
            if d["zhit"] == "1" and not (hit == 1 and d["zero"] == "1"):
                laws_bad.append("zhit-without-a-zero-hit")
            if hit == 1 and d["zero"] == "0" and d["pos"] == "0":
                wl_posm[d["tier"]] += 1
            if d["tier"] == "mam":
                mam_ld_starts.add(st)
    n_wl_s = sum(len(v) for v in seq_s.values())
    n_wl_l = sum(len(v) for v in seq_l.values())
    check(n_wl_s == int(tboot["wholelog_stores"]) and n_wl_l == int(tboot["wholelog_loads"]),
          "the whole-log registry counts == the fixed census's own boot terms",
          "stores={} loads={}".format(n_wl_s, n_wl_l))
    for name, seqs in (("si", seq_s), ("li", seq_l)):
        for key, seq in seqs.items():
            if seq != list(range(len(seq))):
                laws_bad.append("{}-not-monotone {}".format(name, key))
    check(not laws_bad, "the overlay's own bookkeeping laws hold on every whole-log line",
          "; ".join(sorted(set(laws_bad)))[:200] if laws_bad else
          "si/li monotone per tier+worker; miss/hit/src/pos/p1n/zhit forms clean")
    idx_ld = sum(len(v) for k, v in seq_l.items() if k[0] == "idx")
    check(wl_posm["idx"] == 0,
          "THE IDX-TIER KEY-LINEAGE LAW: every whole-log idx load under its own chunk start",
          "idx loads={} posm=0".format(idx_ld))
    print("  {:<44}    {}".format(
        "RECORD: the mam seat's start geometry",
        "mam stores start={} of {} starts; mam loads start={} -- every mam load cites an nstarts=1"
        " digest stored under 0 while its own start is the true chunk start: posm STRUCTURAL at this"
        " tier ({} loads), the MXPOS lposm==0 demand cannot hold as written (the r428 restatement)".format(
            sorted(mam_st_starts), len(mam_st_starts), sorted(mam_ld_starts), wl_posm["mam"])[:150]))
    # THE DEFECT MODEL, part 2: the twin's BARE-form counts (the shipped
    # reader's own startswith class) are the shipped zeros -- the proof the
    # six FAILs are the line-form class, and ONLY that
    bare_s = sum(1 for tag in WIN_TAGS for ln in raw(bat / "win" / (tag + ".log")).split("\n")
                 if ln.strip().startswith("[r427mx] store"))
    bare_b = sum(1 for ln in raw(leg / "serveC_afterbat.log").split("\n")
                 if ln.strip().startswith("[mxwrap] "))
    check(bare_s == 0 and bare_b == 0
          and sum(tw[t]["stores"] for t in WIN_TAGS) > 0,
          "the bare-form counts are ZERO while the prefix-tolerant counts are live (the defect class)",
          "bare store lines={} / bare boot lines={} / true stores={}".format(
              bare_s, bare_b, sum(tw[t]["stores"] for t in WIN_TAGS)))

    # ---- the population terms re-summed from the per-window twin
    lw = len(LOADED)
    sums = {"lw": lw, "lwin0": sum(1 for t in LOADED if tw[t]["loads"] == 0),
            "lloads": sum(tw[t]["loads"] for t in LOADED), "lhit": sum(tw[t]["hit"] for t in LOADED),
            "lmiss": sum(tw[t]["miss"] for t in LOADED), "lposk": sum(tw[t]["posk"] for t in LOADED),
            "lposm": sum(tw[t]["posm"] for t in LOADED), "lposunk": sum(tw[t]["posunk"] for t in LOADED),
            "lp1n": sum(tw[t]["p1n"] for t in LOADED), "nloads": sum(tw[t]["loads"] for t in NATIVE),
            "idx_hit": sum(tw[t]["idx_hit"] for t in WIN_TAGS), "idx_zhit": sum(tw[t]["idx_zhit"] for t in WIN_TAGS),
            "mam_hit": sum(tw[t]["mam_hit"] for t in WIN_TAGS), "mam_zhit": sum(tw[t]["mam_zhit"] for t in WIN_TAGS),
            "a_idx": sum(tw[t]["a_idx"] for t in WIN_TAGS), "a_mam": sum(tw[t]["a_mam"] for t in WIN_TAGS),
            "p1_stores": tw["P1"]["stores"], "p1_armed": tw["P1"]["armed"],
            "p1_idx": tw["P1"]["idx_stores"], "p1_mam": tw["P1"]["mam_stores"],
            "p2_loads": tw["P2"]["loads"], "p2_p1n": tw["P2"]["p1n"],
            "missing": n_missing, "wrap": int(tboot["wrap_installed"]), "wfail": int(tboot["wfail"]),
            "rtfail": int(tboot["rtfail"])}
    diff = [k for k in gk if int(tg[k]) != sums.get(k, 0)]
    check(not diff, "the TRUE mx_gate == the per-window twin re-summed (every key)",
          ",".join(k + "!" + tg[k] + "/" + str(sums.get(k)) for k in diff) if diff else
          "loaded {} windows / {} loads / miss {} / posk {} / p2 {}/{}".format(
              lw, sums["lloads"], sums["lmiss"], sums["lposk"], sums["p2_loads"], sums["p2_p1n"]))
    # the boot lines, read straight off the whole serve log with the
    # PREFIX-TOLERANT form (the census reads the same file)
    wl = [ln.strip() for ln in raw(leg / "serveC_afterbat.log").split("\n")
          if re.match(PREFIX + r"\[mxwrap\] ", ln.strip())]
    n_inst = sum(1 for ln in wl if re.match(PREFIX + r"\[mxwrap\] installed methods=4 ", ln.strip()))
    n_fail = sum(1 for ln in wl if re.match(PREFIX + r"\[mxwrap\] (SEAT-MISSING|PROBE-FAIL)", ln.strip()))
    n_def = sum(1 for ln in wl if re.match(PREFIX + r"\[mxwrap\] deferred", ln.strip()))
    check(len(wl) > 0 and n_inst == int(tboot["wrap_installed"]) and n_fail == int(tboot["wfail"])
          and n_def == int(tboot["deferred"]) and all(re.search(r" pid=\d+", ln) for ln in wl),
          "the [mxwrap] boot lines == the fixed census's installed / wfail / deferred terms",
          "installed={} deferred={} of {} lines".format(n_inst, n_def, len(wl)))
    check(tboot_ln.startswith("mx_boot " + " ".join(k + "=" + tboot[k] for k in (
        "wrap_installed", "wfail", "deferred", "notinst", "wholelog_stores", "wholelog_loads", "rtfail")) + " ("),
          "the fixed mx_boot line's terms == its own parse", tboot["wrap_installed"] + " installed")
    # the window-specific laws (the gates' own substance) over the TRUE lines
    p2 = [dict(zip(lf, m.groups())) for m in (lrx.match(ln.strip()) for ln in
                                              raw(bat / "win" / "P2.log").split("\n")) if m]
    check(p2 and all(d["hit"] == "1" and d["p1n"] == "1" and d["miss"] == "0" for d in p2),
          "the P2 window: every idx/mamba load a HIT carried by an ARMED pass-1 store (the MXP1"
          " gate's own substance; pos is the idx tier's own law -- the mam seat's start geometry"
          " is the recorded covariate)",
          "loads={} tiers={}".format(len(p2), dict(collections.Counter(d["tier"] for d in p2))))
    check(all(tw[t]["loads"] == 0 for t in NATIVE) and tw["P2"]["loads"] >= 1,
          "the native windows load-free; the P2 re-hit transferred at the idx/mamba seats",
          "nat loads={} / p2 loads={}".format(sums["nloads"], sums["p2_loads"]))
    # RECORDED (never a gate): the registry's object geometry + the
    # cross-registry term (the P2 window's idx loads beside the attention
    # tier's rt census load count -- one registry per tier, the same pages)
    geo = collections.defaultdict(lambda: collections.defaultdict(set))
    for tag in WIN_TAGS:
        for ln in raw(bat / "win" / (tag + ".log")).split("\n"):
            m = srx.match(ln.strip())
            if m:
                d = dict(zip(sf, m.groups()))
                geo[d["tier"]]["starts"].add(int(d["start"]))
                geo[d["tier"]]["bytes"].add(int(d["bytes"]))
    print("  {:<44}    {}".format("RECORD: mx object geometry", " | ".join(
        "{}: starts {} bytes {}".format(t, sorted(v["starts"])[:4], sorted(v["bytes"])[:3])
        for t, v in sorted(geo.items()))))
    rtc = H["census"]("rt_census")
    print("  {:<44}    P2 idx_loads={} mam_loads={} | rt (attn) load lines={}".format(
        "RECORD: the P2 window across the three registries", tper["P2"][1]["idx_loads"],
        tper["P2"][1]["mam_loads"], rtc["load"].split("_of_")[0]))

    # ---- the gate lines in leg.log: the SHIPPED terms route the banked
    # lines (the six FAILs are the zero-read's honest record); the TRUE
    # terms are RECORDED beside them (the fix-forward verdict)
    def conds(g):
        return {
            "MXWRAP": (int(g["wrap"]) >= 2 and g["wfail"] == "0" and g["rtfail"] == "0"),
            "MXARM": (int(g["a_idx"]) >= 1 and int(g["a_mam"]) >= 1),
            "MXLOAD": (g["lwin0"] == "0" and int(g["lloads"]) >= 1 and g["lmiss"] == "0"),
            "MXPOS": (g["lposm"] == "0" and int(g["lposk"]) >= 1),
            "MXP1": (int(g["p2_loads"]) >= 1 and g["p2_p1n"] == g["p2_loads"]),
            "MXNAT": (g["nloads"] == "0"),
            "MXVAC": (int(g["idx_hit"]) - int(g["idx_zhit"]) >= 1
                      and int(g["mam_hit"]) - int(g["mam_zhit"]) >= 1),
            "MXWINDOWS": (g["missing"] == "0"),
        }
    shipped, true = conds(mxg), conds(tg)
    routed = True
    for g, ok in shipped.items():
        want, other = "R427_C_{}_OK".format(g), "R427_C_{}: FAIL".format(g)
        ln = find(leglog, want if ok else other)
        routed = routed and ln != "" and (other not in leglog if ok else want not in leglog)
    check(routed, "the eight R427_C_MX* gate lines routed on the SHIPPED census (the banked zeros)",
          "OK={} / FAIL={}".format(",".join(g for g, ok in shipped.items() if ok) or "-",
                                   ",".join(g for g, ok in shipped.items() if not ok) or "-"))
    print("  {:<44}    {}".format("RECORD: the TRUE-census routing (the fix-forward verdict)",
                                  "all eight hold" if all(true.values()) else
                                  "OK={} FAIL={}".format(",".join(g for g, ok in true.items() if ok) or "-",
                                                         ",".join(g for g, ok in true.items() if not ok) or "-")))
    # the runner's eight MX threshold lines, read back VERBATIM (the
    # routing twin's sources -- the compound `&&` conditions exactly as the
    # runner wrote them, the `$(( ))` arithmetic form of MXVAC included)
    thr_ok = all(s in runner for s in (
        'if [ "${MXWRAP:-0}" -ge 2 ] && [ "${MXWFAIL:-1}" = "0" ] && [ "${MXRTF:-1}" = "0" ]; then',
        'if [ "${MXAI:-0}" -ge 1 ] && [ "${MXAM:-0}" -ge 1 ]; then',
        'if [ "${MXL0:-1}" = "0" ] && [ "${MXLL:-0}" -ge 1 ] && [ "${MXMISS:-1}" = "0" ]; then',
        'if [ "${MXPOSM:-1}" = "0" ] && [ "${MXPOSK:-0}" -ge 1 ]; then',
        'if [ "${MXP2L:-0}" -ge 1 ] && [ "${MXP2P:-0}" = "${MXP2L:-0}" ]; then',
        'if [ "${MXNL:-1}" = "0" ]; then',
        'if [ $(( ${MXIHP:-0} - ${MXIZH:-0} )) -ge 1 ] && [ $(( ${MXMHP:-0} - ${MXMZH:-0} )) -ge 1 ]; then',
        'if [ "${MXMIS:-0}" = "0" ]; then'))
    check(thr_ok, "the runner's eight MX threshold lines present verbatim (the routing twin's sources)")
    # the gate echo spellings: the FAIL forms' word spellings differ from
    # the census keys (loads=/windows=/empty=/miss=; armed idx=/mam=; P2
    # loads=/armed=) -- the map is per the runner's own echo lines
    exp_head = {
        "MXWRAP": "wrap={} wfail={} rtfail={}".format(mxg["wrap"], mxg["wfail"], mxg["rtfail"]),
        "MXARM": "armed idx={} mam={} P1 window stores={} armed={} idx={} mam={}".format(
            mxg["a_idx"], mxg["a_mam"], mxg["p1_stores"], mxg["p1_armed"], mxg["p1_idx"], mxg["p1_mam"]),
        "MXLOAD": "loads={} windows={} empty={} miss={}".format(
            mxg["lloads"], mxg["lw"], mxg["lwin0"], mxg["lmiss"]),
        "MXPOS": "posk={} posm={} posunk={}".format(mxg["lposk"], mxg["lposm"], mxg["lposunk"]),
        "MXP1": "P2 loads={} armed={}".format(mxg["p2_loads"], mxg["p2_p1n"]),
        "MXVAC": "idx_hit={} idx_zhit={} mam_hit={} mam_zhit={}".format(
            mxg["idx_hit"], mxg["idx_zhit"], mxg["mam_hit"], mxg["mam_zhit"]),
    }
    echo_ok = True
    for g, want in exp_head.items():
        ln = find(leglog, "R427_C_{}: FAIL".format(g))
        if ln:
            echo_ok = echo_ok and ln.split(" (", 1)[1].split(" -- ")[0] == want
    check(echo_ok, "the six MX FAIL lines' parentheticals == the shipped census terms in the runner's own spelling")
    # the MXV string: the runner's own template + its own vfield map, over
    # the SHIPPED terms == the banked END line (the zero-read)
    mxv_tpl = re.search(r'^MXV="(.*)"$', runner, re.M).group(1)
    vmap = dict(re.findall(r'^(MX\w+)=\$\(vfield "\$MXG" (\w+)\)$', runner, re.M))
    mxv = re.sub(r"\$\{(\w+):-NA\}", lambda m: mxg.get(vmap.get(m.group(1), m.group(1)), "NA"), mxv_tpl)
    end_w = find(leglog, "R427_MX_END ").split(" ")
    check(len(end_w) == 3 and end_w[1].endswith("Z") and end_w[2] == mxv,
          "R427_MX_END == the runner's MXV template over the SHIPPED census", mxv[:110])
    mxv_true = re.sub(r"\$\{(\w+):-NA\}", lambda m: tg.get(vmap.get(m.group(1), m.group(1)), "NA"), mxv_tpl)
    print("  {:<44}    {}".format("RECORD: the TRUE MXV (the fix-forward verdict)", mxv_true[:110]))
    verdict = find(leglog, "R427_DEGRATE_VERDICT ")
    check(verdict != "" and ("_mx_" + mxv + "_idv_") in verdict, "the verdict line's _mx_ term == the MXV string")
    mx_fail = sum(1 for ln in leglog.split("\n") if ln.startswith("R427_C_MX") and ": FAIL" in ln)
    check(mx_fail == sum(1 for ok in shipped.values() if not ok),
          "the FAIL arm count == the shipped-census negative conditions",
          "mx FAILs={}".format(mx_fail))
