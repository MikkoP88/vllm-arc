# r428_recount_chunk.py -- THE CHUNK SECTION: the chunk reader
# re-executed VERBATIM (PRE / P1WIN plan / load / the 42 free windows), the
# T==N law over the banked serve logs, THE P1WINDOW DECODE-BOUNDARY
# DECOMPOSITION (the r427 DRIFT RESOLVED GREEN -- the r428 reader's plan
# model carries the decode-boundary term and names the CROSSING CLASS), the
# dose-response covariate over all 42 battery windows, the gate census, the
# GREEN verdict template composed over the census terms, and the W14
# close-out timeline.
#   THE P1WINDOW RESOLUTION (the banked r427 FAIL, closed GREEN this leg):
#     the pass-1 window holds 22 Stored lines (11/worker: idx {8064, 4608,
#     1152, 1152} + attn the same + mam {1152 x3}) and the reader's
#     plan(pt, ct) emits 10 lines/worker (idx/att the same + mam x2) -- the
#     third mam is the DECODE PAGE CROSSING at 14976 (13 x 1152):
#     decode pages crossed = floor((pt-1+ct)/1152) - floor((pt-1)/1152)
#     = 1, mam_dec = observed - plan = 1 per worker. The r428 reader's
#     reference is the plan + the crossing term (exp3) when the walk LANDS
#     the computed count exactly on the boundary (cross=LAND -- this bank;
#     cross=SKIP the r426 bank; one worker alone = SPLIT, any other shape
#     OTHER -- both DRIFT): extra/missing == 0, mam3 == 2 x mam_dec,
#     stored == 2 x (plan + mam_dec), pre=EXACT and s1eq=1 -- the gate GREEN
#     over the TRUE model, the engine clean, the r427 reader-model gap closed.
#   THE TWIN: the regex census from the reader's own extracted RX
#     pattern (never retyped), the plan arithmetic re-implemented from
#     the walk -- asserted field by field on all 42 windows, the mtail
#     geometry re-derived from the same log bytes, plus the bank-true
#     window laws: NATIVE windows (loads==0) hold the plan's idx/att
#     shapes per worker (the completion page embedded); LOADED windows
#     hold the constant retrieval re-store shape idx{13824:1,1152:1}; the
#     mam tier is the OFF-THREAD LAG PATH (its flush lands in the gaps
#     between the tight request windows -- a window holds only the timing
#     stragglers, RECORDED as a covariate; the ONE window built to contain
#     the flush is P1, where mam == plan + mam_dec per worker).
import collections
import re

WIN_TAGS = (["L{}".format(n) for n in range(1, 11)] + ["N{}".format(n) for n in range(1, 11)]
            + ["LS{}".format(n) for n in range(1, 7)] + ["NS{}".format(n) for n in range(1, 7)]
            + ["R{}L".format(n) for n in range(1, 5)] + ["R{}N".format(n) for n in range(1, 5)])
ALL_TAGS = ["P1", "P2"] + WIN_TAGS   # the banked census order: P1/P2 first
GF_SITES = 70          # the runner's GATE_FAIL increment sites (derived, verified)
PT_BAT = 14931         # the battery corpus prompt (the manifest question)


def plan2(n, c):
    """the TWIN's chunk plan (the walk re-implemented): per-worker idx/att
    chunk sizes + the mam page-boundary objects."""
    P = 1152
    idx, att, mam, pos, before = [], [], [], 0, 0
    while pos < n:
        end = min(pos + 8192, n)
        if end < n:
            end = (end // P) * P
        lcp = max((n // P) * P - P, 0)
        if pos < lcp < end:
            end = lcp
        nf = end // P - before
        if nf > 0:
            idx.append(nf * P)
            att.append(nf * P)
        if end % P == 0 and end < n:
            mam.append(P)
        before = end // P
        pos = end
    g = ((n // P) + 1) * P - n
    while g <= c:
        idx.append(P)
        att.append(P)
        g += P
    return idx, att, mam


def mam_dec(n, c):
    """the DECODE-BOUNDARY term the pre-r428 plan model lacked: the pages
    the completion crosses past the prompt's last partial page."""
    return (n - 1 + c) // 1152 - (n - 1) // 1152


def shapes(counts):
    """the census shape parse: 'idx{8064:1,...}|attn{...}|mam{...}' ->
    {(tier, size): n}."""
    out = collections.Counter()
    for part in counts.split("|"):
        if not part or part == "-":
            continue
        t, rest = part.split("{", 1)
        for cell in rest.rstrip("}").split(","):
            if not cell:
                continue
            k, v = cell.split(":")
            out[(t, int(k))] = int(v)
    return out


def kvs(line):
    return dict(kv.split("=", 1) for kv in line.split(" ") if "=" in kv)


def run(H):
    leg, markers, leglog, runner = H["LEG"], H["markers"], H["leglog"], H["runner"]
    raw, check = H["raw"], H["check"]
    bat = leg / "bat"
    print("  -- the chunk reader: the windows, the plan, the crossing class")
    body = H["grab_heredoc"]("chunk_read")
    check("P = 1152" in body and "B = 8192" in body and "KS = [11]" in body
          and '"attn": {"1152": 1, "6912": 1}' in body and '"mam": {"1152": 1}' in body
          and "def plan(n, c):" in body and 'if kind == "free":' in body
          and 'elif kind == "plan" and pt <= 0:' in body
          and 'exp3 = exp + collections.Counter({("mam", P): 1})' in body
          and 'cross = "SKIP"' in body and 'cross = "LAND"' in body
          and 'cross = "SPLIT"' in body and 'cross = "OTHER"' in body
          and 'm3 = sum(1 for w in (w0, w1) if w.get(("mam", P), 0) == 3)' in body
          and "def mtail(lines):" in body,
          "chunk_read extraction form (its own constants + the four forms + the crossing class)")
    rx_lit = re.search(r"RX = re\.compile\((r?\"[^\n]+\")\)", body).group(1)
    ld_lit = re.search(r"LOAD = re\.compile\((r?\"[^\n]+\")\)", body).group(1)
    RX = re.compile(rx_lit[2:-1] if rx_lit.startswith('r"') else rx_lit[1:-1])
    LOADRX = re.compile(ld_lit[2:-1] if ld_lit.startswith('r"') else ld_lit[1:-1])

    # ---- THE EMBEDDED READER, VERBATIM over the bank's own windows (the
    # DRIVE-COLON law: bank-relative paths, the cwd at the bank root)
    D = H["D"]
    rel = lambda p: str(p.relative_to(D)).replace("\\", "/")  # noqa: E731
    rc_pre, out_pre, _ = H["run_stdin"](body, ["PRE=pre:" + rel(leg / "chunkwin" / "pre.log")], cwd=D)
    rc_win, out_win, _ = H["run_stdin"](
        body, ["P1WIN=plan:" + rel(leg / "chunkwin" / "win.log") + ":" + rel(leg / "cellC_churn_pass1.out")], cwd=D)
    rc_ld, out_ld, _ = H["run_stdin"](body, ["load:" + rel(leg / "cellC_load_event_lines.txt")], cwd=D)
    check(rc_pre == rc_win == rc_ld == 0
          and out_pre == raw(leg / "chunkwin" / "pre.txt")
          and out_win == raw(leg / "chunkwin" / "win.txt")
          and out_ld == raw(leg / "chunk_load.txt"),
          "the verbatim reader reproduces pre.txt + win.txt + chunk_load.txt byte-identically")
    outs = []
    for tag in ALL_TAGS:            # the banked order: P1, P2, then the marks
        _, o, _ = H["run_stdin"](body, [tag + "=free:" + rel(bat / "win" / (tag + ".log"))], cwd=D)
        outs.append(o)
    check("".join(outs) == raw(bat / "census.txt"),
          "the verbatim reader reproduces the 84-line bat/census.txt byte-identically"
          " (42 windows x census+class, P1/P2 first)")
    census_lines = {}
    for ln in raw(bat / "census.txt").split("\n"):
        if ln.startswith("chunk_census "):
            census_lines[ln.split(" ")[1]] = kvs(ln)
    check(list(census_lines) == ALL_TAGS,
          "the census holds the 42 windows in the banked free-call order",
          "n={}".format(len(census_lines)))
    check(all(raw(leg / f).rstrip("\n") in markers
              for f in ("chunkwin/pre.txt", "chunkwin/win.txt", "chunk_load.txt")),
          "markers.txt carries the chunkwin spans + the load term (the tee'd lines)")

    # ---- THE P1WINDOW DECOMPOSITION: the chunk_gate census line, the win
    # class line, the crossing class, the GREEN routing
    win_cls_ln = [ln for ln in out_win.split("\n") if ln.startswith("chunk_class P1WIN ")][0]
    pre_cls_ln = [ln for ln in out_pre.split("\n") if ln.startswith("chunk_class PRE ")][0]
    wcv = kvs(win_cls_ln)
    pt, ct = int(wcv["pt"]), int(wcv["ct"])
    win_cls, pre_cls = win_cls_ln.split(" ")[2], pre_cls_ln.split(" ")[2]
    cg = kvs(H["mline"]("chunk_gate "))
    s1eq = (int(cg["pre_stored"]) + int(cg["win_stored"]) == int(cg["stores1"]))
    check(win_cls == "EXACT" and pre_cls == "EXACT" and int(cg["s1eq"]) == 1 and s1eq,
          "the banked P1WINDOW shape: pre=EXACT win=EXACT s1eq=1 (the window + pre == stores1)",
          "pre_stored={} win_stored={} stores1={}".format(cg["pre_stored"], cg["win_stored"], cg["stores1"]))
    idx2, att2, mam2 = plan2(pt, ct)
    check(int(wcv["exp"]) == len(idx2) + len(att2) + len(mam2)
          and wcv["extra"] == "0" and wcv["missing"] == "0"
          and wcv["extra1"] == "0" and wcv["missing1"] == "0"
          and mam_dec(pt, ct) == 1
          and int(wcv["mam3"]) == 2 * mam_dec(pt, ct)
          and wcv["cross"] == "LAND"
          and int(wcv["stored"]) == 2 * (int(wcv["exp"]) + mam_dec(pt, ct)),
          "THE CROSSING-STEP DECOMPOSITION: stored == 2 x (plan + the decode page crossing at {})"
          " -- cross=LAND, mam3 == 2 x mam_dec, the exp3 reference exact".format(
              ((pt // 1152) + 1) * 1152),
          "plan {}/worker + mam_dec {} per worker = stored {}; mam3={} mtail={}".format(
              int(wcv["exp"]), mam_dec(pt, ct), wcv["stored"], wcv["mam3"], wcv["mtail"]))
    gate_ln = [ln for ln in leglog.split("\n") if ln.startswith("R428_A_P1WINDOW")][0]
    check(gate_ln.startswith("R428_A_P1WINDOW_OK")
          and re.search(r"pre={}".format(pre_cls), gate_ln) and "win=EXACT" in gate_ln
          and "cross=LAND" in gate_ln and "s1eq=1" in gate_ln,
          "R428_A_P1WINDOW routed OK on the EXACT/LAND class (the r427 DRIFT was a reader-model"
          " gap; the crossing term names the class)", gate_ln[:80])
    ld_ln = [ln for ln in out_ld.split("\n") if ln.startswith("chunk_load ")][0]
    ldv = kvs(ld_ln)
    check(ldv["cls"] == "EXACT" and ldv["loadbad"] == "0" and ldv["ks"] == "11"
          and any(ln.startswith("R428_A_CHUNKLOAD_OK ") for ln in leglog.split("\n")),
          "the pass-2 load term EXACT: every load event attn == idx == P*k on the banked k-set",
          "loads={} ks={} cls={}".format(ldv["loads"], ldv["ks"], ldv["cls"]))

    # ---- THE STORES1 ACCOUNTING (live at-gate vs whole-log) + THE T==N LAW
    pat_stored = H["grab_gcount"]("STORES1")
    n_fin = H["grep_count"](leg / "serveC_final.log", pat_stored)
    s1_kval = H["kval"]("churn_pass1_store_lines=", "churn_pass1_store_lines")
    check(s1_kval == cg["stores1"] and int(cg["pre_stored"]) + int(cg["win_stored"]) == int(cg["stores1"]),
          "STORES1: the census == the LIVE at-gate count == pre + window (the churn gate's own accounting)",
          "stores1={} ({}+{})".format(s1_kval, cg["pre_stored"], cg["win_stored"]))
    warm_pre_bat = H["kval"]("warm_trigger before the battery", "stores_now")
    check(str(n_fin) == warm_pre_bat,
          "serveC_final.log == the pre-battery snapshot (its STORES1 gcount == the warm trigger's stores_now)",
          "final={} warm={}".format(n_fin, warm_pre_bat))
    n_aft = H["grep_count"](leg / "serveC_afterbat.log", pat_stored)
    sum40 = sum(int(census_lines[t]["stored"]) for t in WIN_TAGS)
    check(n_aft - n_fin == sum40,
          "the battery conservation: afterbat - final == the 40 marks windows' stores"
          " (ZERO battery stores outside the windows)",
          "{} - {} == {}".format(n_aft, n_fin, sum40))
    for lg in ("serveC_final.log", "serveC_afterbat.log"):
        mism = 0
        n_st = 0
        for ln in raw(leg / lg).split("\n"):
            if "Stored" not in ln or "out of total" not in ln:
                continue
            n_st += 1
            m = RX.search(re.sub(r"\x1b\[[0-9;]*m", "", ln))
            if not m or m.group(4) != m.group(5):
                mism += 1
        check(mism == 0, "T==N holds on every Stored line of {} (N == the chunk size)".format(lg),
              "lines={} mismatches={}".format(n_st, mism))
    wt = [ln for ln in markers.split("\n") if ln.startswith("warm_trigger ")]
    check(len(wt) >= 2 and any("before cell churn" in ln for ln in wt)
          and any("before the battery" in ln for ln in wt),
          "the warm triggers recorded (the interlock flush + the churn arm)",
          "x{}".format(len(wt)))

    # ---- THE INDEPENDENT TWIN: the regex census over every window + the
    # bank-true window laws: (a) the census == the twin field by field on
    # all 42; (b) NATIVE windows hold the plan's idx/att shapes per worker
    # (the completion page embedded); (c) LOADED windows hold the retrieval
    # re-store shape -- idx == attn per worker, both workers symmetric, the
    # whole page always [+ the one partial page on the windows whose prefix
    # crossed it: 20 of 21 this leg], loads == 2; (d) the mam tier is the
    # off-thread lag path -- RECORDED as a covariate on the tight windows,
    # the full mam law gated only on P1 (the sleep-20 flush container);
    # (e) the P1 mtail geometry re-derived from the same bytes (the
    # per-worker stores after the last mam line).
    law_bad, mam_rows, nat_rows = [], [], []
    p1_mtail = None
    for tag in ALL_TAGS:
        st = {0: collections.Counter(), 1: collections.Counter()}
        seq = {0: [], 1: []}
        loads = 0
        for ln in raw(bat / "win" / (tag + ".log")).split("\n"):
            m = RX.search(re.sub(r"\x1b\[[0-9;]*m", "", ln))
            if m:
                tok, gb = int(m.group(4)), float(m.group(6))
                bpt = gb * 1e9 / tok if tok > 0 and gb > 0 else 0
                t = "idx" if bpt < 1000 else ("attn" if bpt < 10000 else "mam")
                st[int(m.group(1))][(t, tok)] += 1
                seq[int(m.group(1))].append(t)
            if LOADRX.search(ln):
                loads += 1
        c = census_lines[tag]
        if (str(sum(st[0].values()) + sum(st[1].values())) != c["stored"]
                or str(loads) != c["loads"]
                or shapes(c["w0"]) != st[0] or shapes(c["w1"]) != st[1]):
            law_bad.append(tag + " census-vs-twin")
        if st[0][("mam", 1152)] or st[1][("mam", 1152)]:
            mam_rows.append(tag)
        if tag == "P1":
            p1_mtail = ",".join(
                str(len(seq[w]) - 1 - max(i for i, t in enumerate(seq[w]) if t == "mam"))
                if "mam" in seq[w] else "-" for w in sorted(seq))
        if loads > 0:
            # the retrieval re-store shape: whole pages always (idx 13824),
            # + the one partial page (1152) on the windows whose prefix
            # crossed into it -- 20 of 21 this leg; LS6 holds 13824 only.
            # idx == attn per worker, both workers symmetric, loads == 2
            # (the r427 module pinned the 13824+1152 pair as a constant --
            # this bank honestly varies by the window's own prefix)
            s0 = {k: v for k, v in st[0].items() if k[0] != "mam"}
            s1 = {k: v for k, v in st[1].items() if k[0] != "mam"}
            if (loads != 2 or s0 != s1
                    or {k[1]: v for k, v in s0.items() if k[0] == "idx"}
                    != {k[1]: v for k, v in s0.items() if k[0] == "attn"}
                    or any(size not in (13824, 1152) for _, size in s0)
                    or s0.get(("idx", 13824), 0) < 1):
                law_bad.append(tag + " loaded-shape")
        else:
            ct_t = ct if tag == "P1" else int(
                re.search(r"completion_tokens (\d+)", raw(bat / (tag + ".out"))).group(1))
            idx2, att2, mam2 = plan2(PT_BAT, ct_t)
            want = {("idx", s): idx2.count(s) for s in set(idx2)}
            want.update({("attn", s): att2.count(s) for s in set(att2)})
            if any({k: v for k, v in st[w].items() if k[0] != "mam"} != want for w in (0, 1)):
                law_bad.append(tag + " plan-shape")
            nat_rows.append(tag)
            if tag == "P1" and any(st[w][("mam", 1152)] != len(mam2) + mam_dec(PT_BAT, ct_t)
                                   for w in (0, 1)):
                law_bad.append("P1 mam-lag-window (the flush container)")
    check(not law_bad,
          "the twin's census + the window laws hold (the plan shapes native, the retrieval shapes loaded)",
          "; ".join(sorted(set(law_bad)))[:200] if law_bad else
          "windows={} native={} loaded={} census-vs-twin clean".format(
              len(census_lines), len(nat_rows), len(census_lines) - len(nat_rows)))
    check(p1_mtail == wcv["mtail"],
          "the P1 mtail geometry re-derived from the same bytes == the reader's term"
          " (the stores after the last mam line per worker)",
          "twin={} reader={}".format(p1_mtail, wcv["mtail"]))
    print("  {:<44}    {}".format(
        "RECORD: the mam lag-path covariate",
        ("P1 (the sleep-20 window) holds the full 2+dec mam per worker; the tight windows hold only the"
         " timing stragglers: {} windows x1/worker ({})").format(
            len(mam_rows), ",".join(mam_rows))[:150]))

    # ---- the gate census: the increment sites + the FAIL arms + GATE_FAIL
    n_sites = runner.count("GATE_FAIL=$((GATE_FAIL+1))")
    fail_lines = [ln for ln in leglog.split("\n") if re.match(r"R428_[A-Z0-9_]+: FAIL", ln)]
    check(n_sites == GF_SITES, "the runner's GATE_FAIL increment sites == {}".format(GF_SITES),
          "sites={}".format(n_sites))
    check(len(fail_lines) == 0,
          "the leg's FAIL arms == 0 (GATE_FAIL=0 -- the r427 seven FAILs all resolved live:"
          " P1WINDOW EXACT/LAND, the nine mx gates over the true prefix-read census)",
          "; ".join(ln.split(":")[0] for ln in fail_lines) if fail_lines else "none")

    # ---- THE VERDICT TEMPLATE: the GREEN branch, composed over the SAME
    # census terms the other sections re-derive, == the banked verdict line
    tpl = re.search(r'echo "R428_GENFIX_VERDICT GREEN (.*?) \$\(date', runner, re.S).group(1)
    vline = [ln for ln in leglog.split("\n") if ln.startswith("R428_GENFIX_VERDICT GREEN ")][0]
    vbank = re.sub(r"^R428_GENFIX_VERDICT GREEN | \d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$", "", vline)
    fm = H["census"]("fm_census")
    r421 = H["census"]("r421_census")
    rtc = H["census"]("rt_census")
    fmwrap = H["census"]("fmwrap_seat")
    r43p = H["census"]("r43_presence_c")
    mtp_cls = re.search(r"\| class=([A-Z]+)$", H["mline"]("p1_acc=")).group(1)
    rep_cls = re.search(r" class=(\w+)$", H["mline"]("rep_guard ")).group(1)
    hyp = H["mline"]("r428_hypotheses:")
    idv_cls = re.search(r"identity_contract=(HELD[A-Z-]*|OPEN)", hyp).group(1)
    rtlg_cls = re.search(r"lineage=(\w+)", hyp).group(1)
    bv_line = H["mline"]("battery_verdict ")
    mxv_bank = re.search(r"^R428_MX_END \S+ (.*)$", leglog, re.M).group(1)
    # EXTHR_OKV_C re-derived the RUNNER'S OWN WAY (the -v excludes only
    # lines whose EXTERNAL rate reads 0.0% -- a line may hold the internal
    # Prefix rate 0.0% beside a live external 2.9%)
    exthr_hit = [ln for lg in ("serveC_final.log", "serveC_afterbat.log")
                 for ln in raw(leg / lg).split("\n")
                 if "External prefix cache hit rate" in ln
                 and "External prefix cache hit rate: 0.0%" not in ln]
    exthr_echo = [ln for ln in leglog.split("\n") if ln.startswith("R428_C_EXTHR_OK ")][0]
    check(bool(exthr_hit) and exthr_hit[0] in exthr_echo,
          "EXTHR_OKV_C: the first banked-log match == the gate echo's own recorded line",
          "matches={}".format(len(exthr_hit)))
    vals = {
        "FM2_CLN": fm["clean"], "FM2_N3B": fm["concurrent_writer"], "FM2_TOT": fm["fm2"],
        "FM2_SEAM": fm["seam"], "FM2_NZN": fm["nz"], "FM2_NULL": fm["nullblk"],
        "FM3_CLN": fm["clean3"], "FM3_TOT": fm["fm3"], "FM3_NULL": fm["nullblk3"],
        "R421_HOOK": r421["hook_ok"], "R421_WRAP": r421["wrap"], "R421_WALK": r421["walk_total"],
        "R421_WALK_EC": r421["walk_enginecore"], "R421_HM_OK": r421["hybrid_ok"],
        "R421_IDX11": r421["idx11"],
        "FMREG_TOT": H["census"]("fmreg_census")["tot"],
        "UNREG_C": H["census"]("unreg_census")["shadow_fallback"],
        "MTP_CLS_C": "class=" + mtp_cls, "REP_CLS": "class=" + rep_cls,
        "RT_HITS": rtc["hit"], "RT_MISS": rtc["miss"], "RT_ROWS": rtc["rows"],
        "RT_ZHIT": rtc["zero_hit"], "RT_STORE": rtc["store"].split("_of_")[0],
        "RT_LOAD": rtc["load"].split("_of_")[0], "RTLG_CLS": rtlg_cls,
        "BATV_CLS": re.search(r"contract=(\S+)", bv_line).group(1),
        "CP_CLS": win_cls, "CL_CLS": ldv["cls"], "MXV": mxv_bank, "IDV_CLS": idv_cls,
        "FMW": fmwrap["instance"], "FMSM": fmwrap["module"], "FMSP": fmwrap["pending"],
        "LOADS2_C": H["kval"]("load_events_after_pass2=", "load_events_after_pass2"),
        "CHURN_CUM_C": H["kval"]("churn_total_tokens=", "churn_total_tokens"),
        "CHURN_TARGET": re.search(r"churn_target=pool\*5/4=(\d+) tokens",
                                  H["mline"]("churn_target=")).group(1),
        "TOKC": H["kval"]("pool_c=", "pool_c"),
        "KVF_C": r43p["kvfmt"], "KVFS_C": r43p["strided"], "KVFF_C": r43p["form"],
        "XFERP_C": r43p["xfer"],
        "SEEDDROP_C": str(H["grep_count"](leg / "serveC_final.log", H["grab_gcount"]("SEEDDROP_C"))
                          + H["grep_count"](leg / "serveC_afterbat.log", H["grab_gcount"]("SEEDDROP_C"))),
        "SEEDGUARD_C": str(H["grep_count"](leg / "serveC_final.log", H["grab_gcount"]("SEEDGUARD_C"))
                           + H["grep_count"](leg / "serveC_afterbat.log", H["grab_gcount"]("SEEDGUARD_C"))),
        "EXTHR_OKV_C": "1" if exthr_hit else "0",
    }
    composed = re.sub(r"\$\{(\w+):-NA\}", lambda m: vals.get(m.group(1), "NA"), tpl)
    composed = re.sub(r"\$\{(\w+)\}", lambda m: vals.get(m.group(1), "NA"), composed)
    composed = re.sub(r"\$([A-Za-z_]\w*)", lambda m: vals.get(m.group(1), m.group(0)), composed)
    check(composed == vbank, "the verdict line == the GREEN template over the census terms",
          next(("DRIFT at +" + str(i) + ": ..." + composed[i:i + 50] + " vs ..." + vbank[i:i + 50]
                for i in range(min(len(composed), len(vbank)))
                if composed[i:i + 1] != vbank[i:i + 1]), "byte-equal")[:110])

    # ---- the R428_NEXT literal + the W14 close-out timeline
    nxt_lit = re.search(r'echo "R428_GENFIX_VERDICT GREEN.*?\n  echo "(R428_NEXT: [^"]+)"',
                        runner, re.S).group(1)
    nxt_expanded = nxt_lit.replace("$D", "/root/build/p77_r428_genfix_mxrt")
    check(nxt_expanded in leglog,
          "the GREEN-branch R428_NEXT literal is in leg.log ($D expanded at echo time)", nxt_lit[:70])
    pos = [leglog.index(m) for m in ("R428_LMC_BEGIN", "R428_W14_STOPPED", "R428_C_BOOT_OK",
                                     "R428_MX_END", "R428_KHEALTH_OK", "R428_GENFIX_VERDICT",
                                     "W14_ATTEMPT ", "W14_HEALTH_OK", "W14_RESTORE rc=0")]
    check(all(pos[i] < pos[i + 1] for i in range(len(pos) - 1)),
          "the leg.log order: BEGIN -> W14_STOPPED -> BOOT -> MX_END -> KHEALTH -> VERDICT"
          " -> the trap restore (ATTEMPT -> HEALTH_OK -> rc=0)")
    last = leglog.rstrip("\n").split("\n")[-1]
    check(last.startswith("W14_RESTORE rc=0 "),
          "leg.log's last line is the EXIT-trap restore rc=0 (the rig back on the incumbent)",
          last[:70])
