# r428_recount_cells.py -- the recount's CELL section: the cell C census
# (the boot census, the pool + churn arithmetic, the warm trigger's store
# arithmetic by log line, the rt bounds, the load events, the FM / FMREG /
# UNREG / FMWRAP / r421 / r43 censuses, the rt census + the rt_sum awk +
# the lineage) -- plus the four python3 -c embedded readers (mtp_class,
# rep_guard, contract_class, rt_lineage) each executed VERBATIM over the
# banked inputs, each paired with an independent re-derivation. Derived
# from the r427 recount's cell module (the same bank shape -- first-
# attempt single-pass leg): every leg-specific value re-derived from
# THIS bank's bytes. THE ONE TEMPLATE FLIP: the hypotheses ledger echo
# carries the FIXED single lineage=IDENTITY term (the r427 cosmetic
# doubled lineage=lineage= form asserted BOTH WAYS here -- the fix live).
import ast
import collections
import itertools
import json
import re
import zlib


def run(H):
    die, good, check, census, mline, kval = (
        H[k] for k in ("die", "good", "check", "census", "mline", "kval"))
    grep_count, occ_count, term, run_py, run_awk = (
        H[k] for k in ("grep_count", "occ_count", "term", "run_py", "run_awk"))
    grab_gcount, grab_local, grab_grep_e, grab_c, grep_bytes, rd = (
        H[k] for k in ("grab_gcount", "grab_local", "grab_grep_e", "grab_c", "grep_bytes", "rd"))
    LEG, pat, markers, leglog, runner = H["LEG"], H["pat"], H["markers"], H["leglog"], H["runner"]
    raw, nlines = H["raw"], H["nlines"]
    serve_p = LEG / "serveC_final.log"
    fmc_p = LEG / "fm_capture_lines.txt"
    rt_p = LEG / "rt_lines.txt"
    # the serve log is read as BYTES (bare CRs are not line breaks: the
    # mtp marks are wc -l line numbers of the container's own file)
    serve = raw(serve_p)
    rtl = raw(rt_p)
    sl = serve.split("\n")                       # log line k (1-based) == sl[k-1]
    STORED_RE = re.compile(r"Stored .* out of total .* tokens")
    LOAD_RE = re.compile(r"LMCache load event")
    RT_STORE_RE = re.compile(r"\[r424rt\] store si=")
    print("  serveC_final.log {:d} lines / fm_capture_lines.txt {:d} lines / rt_lines.txt"
          " {:d} lines".format(len(sl) - 1, nlines(fmc_p), nlines(rt_p)))
    crlf = serve.count("\r")
    print("  (the serve log holds {:d} bare-CR progress bytes -- line breaks ONLY to a"
          " universal-newline reader: the first draft's +216 line offset, caught by its own"
          " oracle; wc -l and this reader agree)".format(crlf) if crlf else "  (no bare CR)")

    def toks(ln):
        """the k=v tokens of an rt line, the LAST spelling of a key winning --
        the line's own tail pid= field over the (Worker_TPn pid=N) prefix."""
        d = {}
        for t in ln.split():
            if "=" in t:
                k, v = t.split("=", 1)
                d[k] = v.rstrip(")")
        return d

    # ---- the r421 BOOT census (the capture point the moment the boot was
    # healthy) over r421_boot_lines.txt + the extraction copy
    print("  -- the r421 boot census (r421_boot_lines.txt + the extraction copy)")
    for n in ("R421_BWALK", "R421_BWRAP", "R421_BHOOK", "R421_BHFAIL", "R421_BHBAD"):
        grab_local(n, "r421_boot_lines.txt")
    boot_p = LEG / "r421_boot_lines.txt"
    boot = rd(boot_p)
    b = census("r421_boot_census")
    for name, key in (("R421_BWALK", "walk_handoff"), ("R421_BWRAP", "wrap"),
                      ("R421_BHOOK", "hook_ok"), ("R421_BHFAIL", "hook_failed"),
                      ("R421_BHBAD", "hybrid_prefix")):
        a = grep_count(boot_p, pat[name])
        o = occ_count(boot, pat[name])
        check(str(a) == b[key] and o == a, "boot " + name,
              "census={} grepA={:d} occB={:d}".format(b[key], a, o))
    check(str(nlines(boot_p)) == b["lines"], "boot lines term",
          "census={} file={}".format(b["lines"], nlines(boot_p)))
    boot_ere = grab_grep_e("r421_boot_lines.txt")
    check(bool(boot_ere) and grep_bytes({"pat": boot_ere, "flags": ["-E"]}, serve_p) ==
          boot_p.read_bytes(), "boot file == grep -E over serveC_final.log")

    # ---- the pool read + the churn-target arithmetic (derived, never retyped)
    m = re.search(r"XPU KV cache size: ([0-9,]+) tokens", rd(LEG / "kv_pool_cellC.txt"))
    pool = int(m.group(1).replace(",", "")) if m else None
    pc = kval("pool_c=", "pool_c")
    ct_m = re.search(r"churn_target=pool\*5/4=(\d+) tokens", mline("churn_target="))
    pool_ok = (pool is not None and str(pool) == pc and ct_m is not None
               and int(ct_m.group(1)) == pool * 5 // 4)
    check(pool_ok, "pool_c + churn_target arithmetic",
          "pool={} census={} target={}".format(pool, pc, ct_m.group(1) if ct_m else None))

    # ---- the mtp marks (the window bounds every line-number twin reads)
    s1, e1 = int(kval("mtp_mark s1", "s1")), int(kval("mtp_mark e1", "e1"))
    s2, e2 = int(kval("mtp_mark s2", "s2")), int(kval("mtp_mark e2", "e2"))

    def nstored(lo, hi):
        """Stored lines among log lines (lo, hi] -- 1-based, both inclusive."""
        return sum(1 for ln in sl[lo:hi] if STORED_RE.search(ln))

    # ---- THE WARM TRIGGER + the pass-1 store arithmetic BY LOG LINE
    print("  -- the warm trigger + the store windows by log line")
    for n in ("STORES1", "LOADS0"):
        grab_gcount(n)
    check(pat["STORES1"] == "Stored .* out of total .* tokens", "the Stored pattern (the runner's own)")
    check(pat["LOADS0"] == "LMCache load event: req=", "the load-event pattern (the runner's own)")
    w1 = kval("warm_trigger before cell churn", "stores_now")
    check(w1 is not None and int(w1) == nstored(0, s1),
          "warm[pre-churn] stores_now == Stored lines 1..s1",
          "census={} by-line={:d}".format(w1, nstored(0, s1)))
    st1 = kval("churn_pass1_store_lines=", "churn_pass1_store_lines")
    check(st1 is not None and int(st1) == nstored(0, e1), "STORES1 == Stored lines 1..e1",
          "census={} by-line={:d} (pre {:d} + window {:d})".format(
              st1, nstored(0, e1), nstored(0, s1), nstored(s1, e1)))
    w2 = kval("warm_trigger before the battery", "stores_now")
    n_all = sum(1 for ln in sl if STORED_RE.search(ln))
    check(w2 is not None and int(w2) == n_all,
          "warm[pre-battery] stores_now == serveC_final Stored lines",
          "census={} file={:d}".format(w2, n_all))

    # ---- the rt bounds: the drain counts, the uniq -c tables, the arm
    # signals -- and the per-worker store-line count IN THE SERVE LOG at the
    # same log lines (an independent derivation of both bound tables)
    print("  -- the rt bounds (the armed window lo / hi)")
    lo_txt = rd(LEG / "rt_line_lo.txt")
    hi_txt = rd(LEG / "rt_line_hi.txt")

    def tbl(txt):
        c = collections.Counter()
        for ln in txt.splitlines():
            w = ln.split()
            if len(w) == 2 and w[0].isdigit():
                c[int(w[1])] = int(w[0])
        return c

    lo_t, hi_t = tbl(lo_txt), tbl(hi_txt)

    def workers_upto(n):
        c = collections.Counter()
        for ln in sl[:n]:
            if RT_STORE_RE.search(ln):
                c[int(toks(ln)["pid"])] += 1
        return c
    dl = kval("rt_drain_lo", "stores")
    dh = kval("rt_drain_hi", "stores")
    wl, wh = workers_upto(s1), workers_upto(e1)
    check(dl is not None and int(dl) == sum(lo_t.values()) == sum(wl.values()) and lo_t == wl,
          "rt_drain_lo stores == the lo table == the serve log at s1",
          "census={} table={} log={}".format(dl, dict(lo_t), dict(wl)))
    check(dh is not None and int(dh) == sum(hi_t.values()) == sum(wh.values()) and hi_t == wh,
          "rt_drain_hi stores == the hi table == the serve log at e1",
          "census={} table={} log={}".format(dh, dict(hi_t), dict(wh)))
    for tag, txt in (("lo", lo_txt), ("hi", hi_txt)):
        m2 = re.search(re.escape("rt_lineage_" + tag) + r" (.*?) arm=(\d) ", mline("rt_lineage_" + tag + " "))
        arm_file = rd(LEG / ("rt_arm_" + tag + ".txt")).split()
        check(m2 is not None and m2.group(1) == txt.replace("\n", ";")
              and int(m2.group(2)) == int(arm_file[0]) and arm_file[1] == "idle",
              "rt_lineage_{} == tr of its table; arm file [{}]".format(tag, " ".join(arm_file)),
              "table=[{}]".format(m2.group(1) if m2 else None))

    # ---- the churn total: the cumulative prompt tokens of the corpus loop
    cum_lines = rd(LEG / "cellC_churn_cum.txt")
    cums = re.findall(r"^CHURN i=(\d+) prompt_tokens=(\d+) cum=(\d+) ", cum_lines, re.M)
    tot = kval("churn_total_tokens=", "churn_total_tokens")
    last_cum = int(cums[-1][2]) if cums else None
    sum_pt = sum(int(c[1]) for c in cums)
    check(tot is not None and last_cum == int(tot) == sum_pt
          and [int(c[0]) for c in cums] == list(range(len(cums))),
          "churn_total_tokens == the last cum == the prompt-token sum",
          "census={} last_cum={} sum_pt={} over {:d} churn lines".format(tot, last_cum, sum_pt, len(cums)))
    m3 = re.search(r"churn_total_tokens=\d+ \(target (\d+); the GPU pool (\d+)", mline("churn_total_tokens="))
    check(m3 is not None and pool is not None and int(m3.group(1)) == pool * 5 // 4
          and int(m3.group(2)) == pool, "the churn_total line's target + pool terms")
    check(last_cum is not None and pool is not None and last_cum > pool,
          "cum exceeds the pool (the eviction margin)", "cum={} pool={}".format(last_cum, pool))

    # ---- the load events: zero through the native phase, two in pass 2
    l0 = kval("load_events_pre_pass2=", "load_events_pre_pass2")
    l2 = kval("load_events_after_pass2=", "load_events_after_pass2")
    load_lines = [(i + 1, ln) for i, ln in enumerate(sl) if LOAD_RE.search(ln)]
    check(l0 is not None and int(l0) == 0 == sum(1 for n, _ in load_lines if n <= s2),
          "load_events_pre_pass2 == 0 == the load lines at/before s2",
          "census={} by-line={:d}".format(l0, sum(1 for n, _ in load_lines if n <= s2)))
    le_file = rd(LEG / "cellC_load_event_lines.txt")
    le_nums = [int(x) for x in re.findall(r"(?m)^(\d+):", le_file)]
    check(l2 is not None and int(l2) == len(le_nums) == len(load_lines)
          and le_nums == [n for n, _ in load_lines],
          "load_events_after_pass2 == the capture file == the serve-log load lines",
          "census={} file={} log={}".format(l2, le_nums, [n for n, _ in load_lines]))
    check(bool(le_nums) and all(s2 < n <= e2 for n in le_nums), "every load line inside the pass-2 window",
          "s2={} e2={} loads={}".format(s2, e2, le_nums))
    pairs = re.findall(r"attn=(\d+) idx=(\d+)", le_file)
    check(len(pairs) == 2 and all(a == i for a, i in pairs), "LOADEQ: every load line attn == idx",
          str(pairs))

    # ---- the pass records: completion tokens, the known answer, byte identity
    # (the .out record reader AND the raw API response -- two inputs)
    print("  -- the pass records (.out + the raw response)")
    p1_out, p2_out = LEG / "cellC_churn_pass1.out", LEG / "cellC_churn_pass2.out"

    def lines_starting(path, tag):
        return [x for x in rd(path).split("\n") if x.startswith(tag)]

    for n, want in (("1", "native"), ("2", "lmc")):
        out_p = LEG / ("cellC_churn_pass" + n + ".out")
        ok_ln = lines_starting(out_p, "CHURN" + n + "_OK ")[0]
        full_ln = lines_starting(out_p, "CHURN" + n + "_FULL ")[0]
        resp = json.loads(rd(LEG / ("cellC_churn_pass" + n + "_resp.json")))
        ct_out = int(re.search(r"completion_tokens (\d+)", ok_ln).group(1))
        ct_json = resp["usage"]["completion_tokens"]
        kn_out = 1 if "1400" in full_ln else 0
        kn_json = 1 if "1400" in resp["choices"][0]["text"] else 0
        check(str(ct_out) == kval("churn_completion_tokens:", want) and ct_json == ct_out,
              "pass {} completion_tokens (.out == response == census)".format(n),
              "census={} out={} json={}".format(kval("churn_completion_tokens:", want), ct_out, ct_json))
        check(str(kn_out) == kval("churn_known_answer_1400:", want) and kn_json == kn_out,
              "pass {} the 1400 literal (.out == response == census)".format(n),
              "census={} out={} json={}".format(kval("churn_known_answer_1400:", want), kn_out, kn_json))
    t1 = ast.literal_eval(lines_starting(p1_out, "CHURN1_FULL ")[0][len("CHURN1_FULL "):])
    t2 = ast.literal_eval(lines_starting(p2_out, "CHURN2_FULL ")[0][len("CHURN2_FULL "):])
    check(t1 != t2 and mline("churn_identity:").startswith("churn_identity: byte-diverged"),
          "churn_identity byte-diverged == the decoded texts differ",
          "len {:d} vs {:d}".format(len(t1), len(t2)))

    # ---- THE EMBEDDED READER 1: mtp_class (python3 -c inside its function)
    print("  -- the embedded readers (executed VERBATIM + an independent twin)")
    mtp_body = grab_c("mtp_class", "python3 -c '", "' \"$1\" \"$2\" \"$3\" \"$4\"")
    check("import re, sys" in mtp_body and "ratio >= 0.5" in mtp_body and "DEGENERATE" in mtp_body,
          "mtp_class extraction form")
    win_p1, win_p2 = LEG / "spec_win_p1.txt", LEG / "spec_win_p2.txt"
    rc, out, err = run_py(mtp_body, [win_p1, win_p2, e1 - s1, e2 - s2])
    mtp_line = mline("p1_acc=")
    outs = out.splitlines()
    check(rc == 0 and bool(outs) and outs[-1] == mtp_line, "mtp_class verbatim == the markers line",
          (err or "")[-80:])
    for nm, a, z, fp in (("p1", s1, e1, win_p1), ("p2", s2, e2, win_p2)):
        want = "".join(ln + "\n" for ln in sl[a:z] if "SpecDecoding metrics" in ln)
        check(rd(fp) == want, "spec window {} == the SpecDecoding lines of ({},{}]".format(nm, a, z),
              "file={:d}B log-slice={:d}B".format(len(rd(fp)), len(want)))
    acc = []
    for fp in (win_p1, win_p2):
        txt = rd(fp)
        acc.append((sum(int(x) for x in re.findall(r"Accepted: (\d+) tokens", txt)),
                    sum(int(x) for x in re.findall(r"Drafted: (\d+) tokens", txt))))
    r1 = acc[0][0] / acc[0][1] if acc[0][1] else 0.0
    r2 = acc[1][0] / acc[1][1] if acc[1][1] else 0.0
    ratio = r2 / r1 if r1 else 0.0
    if acc[0][1] >= 60 and acc[1][1] >= 60 and ratio >= 0.5:
        cls = "RECOVERED"
    elif acc[0][1] >= 60 and acc[1][1] >= 60 and ratio < 0.1:
        cls = "DEGENERATE"
    else:
        cls = "UNRESOLVED"
    twin = ("p1_acc={} p1_dr={} p1_rate={:.4f} p1_win={} | p2_acc={} p2_dr={} p2_rate={:.4f}"
            " p2_win={} | ratio={:.4f} | class={}".format(
                acc[0][0], acc[0][1], r1, e1 - s1, acc[1][0], acc[1][1], r2, e2 - s2, ratio, cls))
    check(twin == mtp_line, "mtp_class twin (independent regex sums) == the markers line", twin[-40:])

    # ---- THE EMBEDDED READER 2: rep_guard (the standalone python3 -c in
    # the main body; anchored on the rt_boundary function that precedes it)
    repg_body = grab_c("rt_boundary", "REPG=$(python3 -c '", "' \"$D/churn_pass1.out\"")
    check("REP_DOM = 0.25" in repg_body and "grams.get" in repg_body and "zlib.compress" in repg_body,
          "rep_guard extraction form")
    rc, out, err = run_py(repg_body, [p1_out, p2_out])
    repg_line = mline("rep_guard ")
    check(rc == 0 and out.rstrip("\n") == repg_line, "rep_guard verbatim == the markers line",
          (err or "")[-80:])

    def repm(text):
        """the dominance / zlib-ratio pair, re-coded: the longest char run
        against the top 4-gram rate (whichever is larger) + the level-9 ratio."""
        runs = [len(list(grp)) for _, grp in itertools.groupby(text)]
        n = len(text)
        dom = (max(runs) if runs else 0) / n if n else 0.0
        four = collections.Counter(text[i:i + 4] for i in range(max(n - 3, 0)))
        if four and max(four.values()) / (n - 3) > dom:
            dom = max(four.values()) / (n - 3)
        data = text.encode("utf-8", errors="replace")
        return dom, (len(zlib.compress(data, 9)) / len(data) if data else 1.0)

    def raw_body(tag, path):
        """the reader's OWN extract() form: the raw repr body after 'FULL ',
        a leading AND a trailing single quote each stripped independently,
        the escapes INTACT (never the literal-decoded text)."""
        for ln in rd(path).split("\n"):
            if ln.startswith(tag + " "):
                s = ln[ln.index("FULL ") + 5:]
                q = chr(39)
                if s.startswith(q):
                    s = s[1:]
                if s.endswith(q):
                    s = s[:-1]
                return s
        return ""
    e1_txt, e2_txt = raw_body("CHURN1_FULL", p1_out), raw_body("CHURN2_FULL", p2_out)
    d1, z1 = repm(e1_txt)
    d2, z2 = repm(e2_txt)
    if not e1_txt or not e2_txt:
        rcls = "UNREADABLE"
    elif d1 >= 0.25 or z1 < 0.10 or d2 >= 0.25 or z2 < 0.10:
        rcls = "REPETITION"
    else:
        rcls = "CLEAN"
    rtwin = ("rep_guard len_p1={} len_p2={} p1_dom={:.4f} p1_zr={:.4f} p2_dom={:.4f} p2_zr={:.4f}"
             " class={}".format(len(e1_txt), len(e2_txt), d1, z1, d2, z2, rcls))
    check(rtwin == repg_line, "rep_guard twin (the raw repr body) == the markers line",
          "len {:d}/{:d}".format(len(e1_txt), len(e2_txt)))
    # THE READER-FORM NOTE (asserted both ways): this reader and the
    # contract classifier grade the RAW REPR BODY (escapes intact); the
    # battery oracle reader grades the LITERAL-DECODED text -- the rep metrics
    # differ BY FORM, the class is CLEAN / coherent on both forms.
    d1j, z1j = repm(t1)
    d2j, z2j = repm(t2)
    check(len(t1) < len(e1_txt) and len(t2) < len(e2_txt)
          and (d1, z1) != (round(d1j, 4), round(z1j, 4)) and d1j < 0.25 and z1j >= 0.10
          and d2j < 0.25 and z2j >= 0.10,
          "the two text forms: decoded shorter, metrics differ, both CLEAN",
          "raw {:.4f}/{:.4f} decoded {:.4f}/{:.4f}".format(d1, z1, d1j, z1j))

    # ---- THE EMBEDDED READER 3: contract_class (six argv; its OWN exit
    # protocol: rc 0 iff contract=HELD, rc 1 with its BROKEN verdict)
    cc_body = grab_c("contract_class", "python3 -c '",
                     "' \"$1\" \"$2\" \"$3\" \"$4\" \"$5\" \"${6:-contract_class}\"")
    check('sys.exit(0 if cls == "HELD" else 1)' in cc_body and "def stated(text)" in cc_body,
          "contract_class extraction form")
    cap_m = re.search(r"(?m)^PROBE_CAP=(\d+)", runner)
    cap = cap_m.group(1) if cap_m else ""
    check(cap == "1024", "PROBE_CAP read from the runner bytes", cap)
    ok1_ln, ok2_ln = lines_starting(p1_out, "CHURN1_OK")[0], lines_starting(p2_out, "CHURN2_OK")[0]
    f1 = lines_starting(p1_out, "CHURN1_FULL")[0]
    f2 = lines_starting(p2_out, "CHURN2_FULL")[0]
    rc, out, err = run_py(cc_body, [f1, f2, ok1_ln, ok2_ln, cap, "churn_class"], rcs=(0, 1))
    cc_line = mline("churn_class:")
    cc_cls = re.search(r"contract=(\w+)", cc_line)
    want_rc = 0 if cc_cls and cc_cls.group(1) == "HELD" else 1
    check(rc == want_rc and out.rstrip("\n") == cc_line,
          "contract_class verbatim (rc {:d} == its own {}) == the markers line".format(
              rc, cc_cls.group(1) if cc_cls else "?"), (err or "")[-80:])
    # the twin: the last digit run of each RAW repr body (the reader's own
    # answer() form) == the recorded answers; the DECODED text's run agrees
    a1 = re.findall(r"[0-9]+", e1_txt)[-1]
    a2 = re.findall(r"[0-9]+", e2_txt)[-1]
    check(("answer=" + a1 + " ") in cc_line and ("answer=" + a2 + " ") in cc_line
          and a1 == re.findall(r"[0-9]+", t1)[-1] and a2 == re.findall(r"[0-9]+", t2)[-1],
          "churn_class answer terms == the last digit runs (both forms)", a1 + " / " + a2)
    # the record shape, every term bank-derived: the cap, each side's ct ==
    # its OK line, each side's atcap == its finish word, the dec pair, and
    # the gate line of leg.log routed on the class
    ct1o = int(re.search(r"completion_tokens (\d+)", ok1_ln).group(1))
    ct2o = int(re.search(r"completion_tokens (\d+)", ok2_ln).group(1))
    fin1 = re.search(r"finish (\w+)", ok1_ln).group(1)
    fin2 = re.search(r"finish (\w+)", ok2_ln).group(1)
    s1m = re.search(r"p1 .*?atcap=(\d) ct=(-?\d+) ", cc_line)
    s2m = re.search(r"p2 .*?atcap=(\d) ct=(-?\d+) ", cc_line)
    check(("cap=" + cap + " ") in cc_line and s1m is not None and s2m is not None
          and int(s1m.group(2)) == ct1o and int(s2m.group(2)) == ct2o
          and int(s1m.group(1)) == int(fin1 == "length") and int(s2m.group(1)) == int(fin2 == "length")
          and ("term=p2-capped" in cc_line) == (fin2 == "length")
          and "dec=11" in cc_line and ct1o > 0 and ct2o > 0,
          "the churn_class record shape (cap / ct / atcap / term / dec -- bank-derived)",
          "ct {}/{} finish {}/{}".format(ct1o, ct2o, fin1, fin2))
    gate_cls = re.search(r"R428_A_CHURNSCORE class=(\w+) ", leglog)
    check(cc_cls is not None and gate_cls is not None and cc_cls.group(1) == gate_cls.group(1)
          and ("cause=" + ("-" if cc_cls.group(1) == "HELD" else "")) in cc_line,
          "R428_A_CHURNSCORE routed on the churn_class contract", gate_cls.group(1) if gate_cls else None)
    sc1 = re.search(r"p1 .*?stated=(\w+) ", cc_line)
    sc2 = re.search(r"p2 .*?stated=(\w+) ", cc_line)
    kn1 = kval("churn_known_answer_1400:", "native")
    kn2 = kval("churn_known_answer_1400:", "lmc")
    check(sc1 is not None and sc2 is not None
          and kn1 == ("1" if "1400" in t1 else "0") and kn2 == ("1" if "1400" in t2 else "0"),
          "the known-answer literals == the decoded texts",
          "stated {}/{} literal {}/{}".format(sc1.group(1) if sc1 else None, sc2.group(1) if sc2 else None,
                                              kn1, kn2))

    # ---- the FM / FMREG / UNREG / FMWRAP / r421 / r43 censuses
    print("  -- the FM census (serveC_final.log + the fm_capture copy)")
    for n in ("FM2_TOT", "FM2_SEAM", "FM2_CLN", "FM2_N3B", "FM2_NZN", "FM2_NULL", "FM3_TOT",
              "FM3_CLN", "FM3_NZN", "FM3_NULL", "FMCAPN", "FMSKIPN", "FMRTN", "FMREG_TOT",
              "FMREG_OK", "FMREG_FAILN", "UNREG_C", "UNREGV_C", "FMW", "FMSI", "FMSM", "FMSP",
              "FMSPF", "R421_HOOK", "R421_WRAP", "R421_WALK_TOT", "R421_WALK", "R421_WALK_EC",
              "R421_SRCFALL", "R421_HM_OK", "R421_HM_BAD", "R421_IDX11", "R421_IDX22",
              "R421_RAISE", "R421_HKFAIL", "R421_ATTRFAIL", "KVF_C", "KVFS_C", "KVFF_C",
              "XFERP_C", "SEEDDROP_C", "SEEDGUARD_C"):
        grab_gcount(n)
    fm, fmreg, unreg = census("fm_census"), census("fmreg_census"), census("unreg_census")
    fmwrap, r421, r43p = census("fmwrap_seat"), census("r421_census"), census("r43_presence_c")
    for name, key in (("FM2_TOT", "fm2"), ("FM2_SEAM", "seam"), ("FM2_CLN", "clean"),
                      ("FM2_N3B", "concurrent_writer"), ("FM2_NZN", "nz"), ("FM2_NULL", "nullblk"),
                      ("FM3_TOT", "fm3"), ("FM3_CLN", "clean3"), ("FM3_NZN", "nz3"),
                      ("FM3_NULL", "nullblk3"), ("FMCAPN", "fmcap"), ("FMSKIPN", "fmskip"),
                      ("FMRTN", "fmroute")):
        term(name, key, fm, serve_p, fmc_p, serve)
    print("  -- the FMREG + UNREG + FMWRAP-seat + r43 censuses")
    for name, key in (("FMREG_TOT", "tot"), ("FMREG_OK", "ok"), ("FMREG_FAILN", "fail")):
        term(name, key, fmreg, serve_p, fmc_p, serve)
    for name, key in (("UNREG_C", "shadow_fallback"), ("UNREGV_C", "readback_gap")):
        term(name, key, unreg, serve_p, None, serve)
    for name, key in (("FMSI", "instance"), ("FMSM", "module"), ("FMSP", "pending"),
                      ("FMSPF", "probe_fail")):
        term(name, key, fmwrap, serve_p, fmc_p, serve)
    for name, key in (("KVF_C", "kvfmt"), ("KVFS_C", "strided"), ("KVFF_C", "form"),
                      ("XFERP_C", "xfer")):
        term(name, key, r43p, serve_p, None, serve)
    fmw_a = grep_count(serve_p, pat["FMW"])
    fmw_leg = re.search(r"R428_C_FMWRAP_OK \(.* shadow x(\d+) ", leglog)
    check(str(fmw_a) == fmwrap["instance"] and occ_count(serve, pat["FMW"]) == fmw_a
          and grep_count(fmc_p, pat["FMW"]) == fmw_a
          and fmw_leg is not None and int(fmw_leg.group(1)) == fmw_a
          and ("fmwrap={} ".format(fmw_a)) in mline("cellC_record:"),
          "FMW (seat=instance shadow=True) == instance == cellC_record == the gate echo", str(fmw_a))
    check(fmwrap["instance"] == "3" and fmwrap["module"] == "0" and fmwrap["pending"] == "0"
          and fmwrap["probe_fail"] == "0",
          "the seat at THE INSTANCE attribute (module/pending/probe-fail 0)")

    print("  -- the r421 census (serveC_final.log + the filtered copy)")
    r421l_p = LEG / "r421_lines.txt"
    for name, key in (("R421_HOOK", "hook_ok"), ("R421_WRAP", "wrap"), ("R421_WALK_TOT", "walk_total"),
                      ("R421_WALK", "walk"), ("R421_WALK_EC", "walk_enginecore"),
                      ("R421_SRCFALL", "source_fallback"), ("R421_HM_OK", "hybrid_ok"),
                      ("R421_HM_BAD", "hybrid_prefix"), ("R421_IDX11", "idx11"), ("R421_IDX22", "idx22"),
                      ("R421_RAISE", "raise"), ("R421_HKFAIL", "hook_failed"),
                      ("R421_ATTRFAIL", "attach_failed")):
        want = r421[key]
        a = grep_count(serve_p, pat[name])
        o = occ_count(serve, pat[name])
        fb = grep_count(r421l_p, pat[name])
        check(str(a) == want and o == a and fb == a, "r421 " + name,
              "census={} serveA={:d} occB={:d} filtA={:d}".format(want, a, o, fb))
    check(str(nlines(r421l_p)) == r421["lines"], "r421 lines term", r421["lines"])
    r421_ere = grab_grep_e("r421_lines.txt")
    check(bool(r421_ere) and grep_bytes({"pat": r421_ere, "flags": ["-E"]}, serve_p) ==
          r421l_p.read_bytes(), "r421_lines.txt == grep -E over serveC_final.log")
    hk_leg = re.search(r"R428_C_R421HOOK_OK \(.* OK line x(\d+) \+ the wrap printed x(\d+) ", leglog)
    check(hk_leg is not None and hk_leg.groups() == (r421["hook_ok"], r421["wrap"]),
          "R428_C_R421HOOK_OK carries the census")
    for name in ("SEEDDROP_C", "SEEDGUARD_C"):
        a = grep_count(serve_p, pat[name])
        check(a == 0, name + " == 0", str(a))
    check("R428_C_SEEDDROP_QUIET" in leglog and "R428_C_SEEDGUARD_QUIET" in leglog,
          "the SEEDDROP / SEEDGUARD QUIET gate lines")
    grab_local("TBC", "serveC_final.log")
    a = grep_count(serve_p, pat["TBC"])
    check(a == 0, "TBC (traceback lines) == 0", str(a))
    kv_leg = re.search(r"R428_C_KVFMT_PRESENT_OK \(.* announce x(\d+) \+ the strided=True tail x(\d+) ",
                       leglog)
    check(kv_leg is not None and kv_leg.groups() == (r43p["kvfmt"], r43p["strided"]),
          "R428_C_KVFMT_PRESENT_OK carries the census")

    # ---- the fm capture copy: the line count, the extraction identity, the
    # class sum (fm2 + fm3 + fmreg + fmwrap == every [fm line)
    fcap = re.search(r"fm_captures=(\d+)", markers).group(1)
    n_fmc = nlines(fmc_p)
    class_sum = int(fm["fm2"]) + int(fm["fm3"]) + int(fmreg["tot"]) + int(fmwrap["instance"])
    check(str(n_fmc) == fcap and grep_bytes({"pat": "\\[fm"}, serve_p) ==
          (LEG / "fm_capture_lines.txt").read_bytes(), "fm_captures == the file == grep \\[fm",
          "census={} file={}".format(fcap, n_fmc))
    check(class_sum == n_fmc, "fm_captures == fm2 + fm3 + fmreg + fmwrap",
          "{} == {:d}".format(class_sum, n_fmc))

    # ---- THE RT CENSUS: the plain greps, the field sums through the
    # extracted awk VERBATIM (Reader A) + a regex twin (Reader B), the map
    print("  -- the rt census (rt_lines.txt: the greps + the rt_sum awk)")
    for n in ("RT_STORE", "RT_LOAD", "RT_SKIP", "RT_RTF", "RT_EMPTY"):
        grab_local(n, "rt_lines.txt")
    rtc = census("rt_census")
    rt_all = nlines(rt_p)
    for name, key in (("RT_STORE", "store"), ("RT_LOAD", "load"), ("RT_SKIP", "skip"),
                      ("RT_RTF", "rtfail"), ("RT_EMPTY", "empty")):
        want = rtc[key].split("_of_")[0]
        a = grep_count(rt_p, pat[name])
        o = occ_count(rtl, pat[name])
        check(str(a) == want and o == a, "rt " + name,
              "census={} grepA={:d} occB={:d}".format(want, a, o))
    check(str(rt_all) == rtc["lines"] and grep_count(rt_p, r"\[r424rt\]") == rt_all
          and occ_count(rtl, r"\[r424rt\]") == rt_all
          and grep_bytes({"pat": "\\[r424rt\\]"}, serve_p) == rt_p.read_bytes(),
          "rt lines == the file == every line an rt line == grep over serveC_final.log", rtc["lines"])
    # the store / load census terms carry their own cross-checks inside the
    # term: "<n>_of_<tot>_<label>" -- n == the rt line count, tot == the fm census
    st_n, ld_n = rtc["store"].split("_of_")[0], rtc["load"].split("_of_")[0]
    st_x = re.fullmatch(r"(\d+)_of_(\d+)_(\w+)", rtc["store"])
    ld_x = re.fullmatch(r"(\d+)_of_(\d+)_(\w+)", rtc["load"])
    unf = rt_all - int(st_n) - int(ld_n) - int(rtc["skip"]) - int(rtc["rtfail"]) - int(rtc["empty"])
    check(str(unf) == rtc["uncounted"] and unf == 0, "rt uncounted == all - the five classes", str(unf))
    check(st_x is not None and ld_x is not None and st_x.group(3) == "fm2"
          and st_x.group(2) == fm["fm2"] and ld_x.group(3) == "fm3" and ld_x.group(2) == fm["fm3"]
          and st_x.group(1) == st_n and ld_x.group(1) == ld_n,
          "rt store_of_fm2 / load_of_fm3 cross-terms (inside the term)")
    akw_i = runner.index('awk -v k="$1=" -v p="$2" \'')
    awk_prog = runner[akw_i + len('awk -v k="$1=" -v p="$2" \''):]
    awk_prog = awk_prog[:awk_prog.index("' \"$D/rt_lines.txt\"")]
    check("index($0, p)" in awk_prog and 'split($i, a, "=")' in awk_prog
          and "s += a[2]" in awk_prog, "rt_sum awk extraction form")
    LPFX, SPFX = r"\[r424rt\] load li=", r"\[r424rt\] store si="
    map_bytes = grep_bytes({"pat": LPFX}, rt_p) + grep_bytes({"pat": SPFX}, rt_p)
    check(map_bytes == (LEG / "rt_map.txt").read_bytes(),
          "rt_map.txt == the load lines + the store lines of rt_lines.txt")
    for fld, prefix, key in (("rows", LPFX, "rows"), ("hit", LPFX, "hit"), ("miss", LPFX, "miss"),
                             ("mzero", LPFX, "zero_miss"), ("muniq", LPFX, "distinct_miss"),
                             ("off_miss", LPFX, "off_miss"), ("zhit", LPFX, "zero_hit"),
                             ("srcn", LPFX, "srcsum"), ("sbhit", LPFX, "same_block_hit"),
                             ("zero", SPFX, "zero_stored")):
        a = run_awk(awk_prog, fld, prefix.replace("\\[", "[").replace("\\]", "]"), rt_p)
        rx = re.compile(r"(?<!\S)" + re.escape(fld) + r"=(-?[0-9]+)")
        plain = prefix.replace("\\[", "[").replace("\\]", "]")
        o = sum(int(v) for ln in rtl.split("\n") if plain in ln for v in rx.findall(ln))
        check(str(a) == rtc[key] and o == a, "rt_sum " + fld,
              "census={} awkA={:d} regexB={:d}".format(rtc[key], a, o))
    for gate, patx, vals in (
            ("R428_C_RTMISS_OK", r"(\d+) of (\d+) over (\d+) load events; (\d+) all-zero hits of (\d+)",
             (rtc["hit"], rtc["rows"], ld_n, rtc["zero_hit"], rtc["zero_stored"])),
            ("R428_A_CHURNSTORE_OK", r"fired x(\d+) ", (st1,)),
            ("R428_A_CHURNLOAD_OK", r"LOAD FIRED x(\d+) ", (l2,))):
        m4 = re.search(re.escape(gate) + r" \(.*?" + patx, leglog)
        check(m4 is not None and [int(x) for x in m4.groups()] == [int(v) for v in vals],
              "gate echo {} carries its census".format(gate), str(m4.groups() if m4 else None))
    m4 = re.search(r"R428_C_FM2_OK \(.*?x(\d+) store transfers", leglog)
    m4b = re.search(r"R428_C_FM3_OK \(.*?x(\d+) load transfers", leglog)
    check(m4 is not None and m4b is not None and int(m4.group(1)) == int(fm["fm2"])
          and int(m4b.group(1)) == int(fm["fm3"]), "R428_C_FM2_OK / FM3_OK carry the census")
    ex = next((ln for ln in sl if "External prefix cache hit rate" in ln
               and "External prefix cache hit rate: 0.0%" not in ln), None)
    m5 = re.search(r"R428_C_EXTHR_OK \(.*?-- (.*)\)$", leglog, re.M)
    tail = m5.group(1).split("NON-VACUOUS: ", 1)[1] if m5 and "NON-VACUOUS: " in m5.group(1) else None
    check(ex is not None and tail is not None and ex.endswith(tail),
          "R428_C_EXTHR_OK carries the first non-zero external hit-rate line",
          "hit-rate tail [{}]".format(tail[-40:] if tail else None))

    # ---- THE EMBEDDED READER 4: rt_lineage (seven argv) + the twin
    rt_body = grab_c("rt_boundary", "RTLINE=$(python3 -c '",
                     "' \"$D/rt_lines.txt\" \"$D/rt_line_lo.txt\"")
    check("zdef" in rt_body and "wnobound" not in rt_body and "lineage={}" in rt_body,
          "rt_lineage extraction form (the zero-count law)")
    rt_args = [rt_p, LEG / "rt_line_lo.txt", LEG / "rt_line_hi.txt", LEG / "rt_arm_lo.txt",
               LEG / "rt_arm_hi.txt", dl, dh]
    rc, out, err = run_py(rt_body, rt_args)
    rtg_line = mline("rt_lineage window=")
    check(rc == 0 and out.rstrip("\n") == rtg_line, "rt_lineage verbatim == the markers line",
          (err or "")[-80:])
    n_st = collections.Counter()
    armed = collections.defaultdict(list)
    loads = hits = p1 = nonp1 = seq_bad = early = late = 0
    smin_all = smax_all = None
    for ln in rtl.split("\n"):
        if " store si=" in ln:
            t = toks(ln)
            n_st[int(t["pid"])] += 1
            if int(t["si"]) != n_st[int(t["pid"])] - 1:
                seq_bad += 1
            if t.get("p1") == "1":
                armed[int(t["pid"])].append(int(t["si"]))
        elif " load li=" in ln:
            loads += 1
            t = toks(ln)
            hit, pn, pid = int(t["hit"]), int(t["p1n"]), int(t["pid"])
            hits += hit
            p1 += pn
            nonp1 += hit - pn
            smin_all = int(t["smin"]) if smin_all is None else min(smin_all, int(t["smin"]))
            smax_all = int(t["smax"]) if smax_all is None else max(smax_all, int(t["smax"]))
            if int(t["smin"]) < lo_t.get(pid, 0):
                early += 1
            if int(t["smax"]) >= hi_t.get(pid, 0):
                late += 1
    order = sorted(n_st, key=str)
    window = ",".join("{}:{}-{}".format(p, lo_t.get(p, 0), hi_t.get(p, 0)) for p in order)
    wbad = sum(1 for p in n_st if sorted(armed[p]) != list(range(lo_t.get(p, 0), hi_t.get(p, 0))))

    def g(k):
        return int(re.search(r"[ {]" + k + r"=(\d+)", rtg_line).group(1))
    mine = (hits, p1, nonp1, loads, smin_all, smax_all, early, late, wbad, seq_bad)
    lcls = "IDENTITY" if (nonp1 == 0 and hits > 0 and loads > 0 and wbad == 0 and seq_bad == 0) \
        else "NOT-IDENTITY"
    check(window == re.search(r"window=([^ ]+)", rtg_line).group(1)
          and mine == (g("hits"), g("p1"), g("nonp1"), g("loads"), g("smin"), g("smax"),
                       g("early"), g("late"), g("wbad"), g("seq_bad"))
          and rtg_line.rstrip(")").rsplit("lineage=", 1)[1] == lcls
          and g("zdef") == sum(1 for p in order if lo_t.get(p, 0) == 0) == 0 and g("unread") == 0,
          "rt_lineage twin (independent parse) == every term", window + " " + lcls)
    check(nonp1 == 0 and p1 == hits == int(rtc["rows"]) and lcls == "IDENTITY",
          "the lineage record: every hit carried by an ARMED pass-1 store",
          "hits={} p1={} rows={}".format(hits, p1, rtc["rows"]))
    # the armed store indices ARE the [lo, hi) window -- shown, not just counted
    for p in order:
        check(sorted(armed[p]) == list(range(lo_t[p], hi_t[p])),
              "armed si set worker {} == [{},{})".format(p, lo_t[p], hi_t[p]),
              "n={:d} stores={:d}".format(len(armed[p]), n_st[p]))
    n_armed = sum(len(armed[p]) for p in order)
    # the armed-set ARITHMETIC (the r425/r426 "n_armed == loads + 4" was a
    # typed constant): the P1 request arms pt // 1152 whole prompt pages +
    # the decode pages it crossed (floor((pt-1+ct)/1152) - floor((pt-1)/1152));
    # every load event carries the ks pages under the joint boundary (the
    # chunk_load line) -- loads == events x ks, armed == workers x pages
    pt1 = int(re.search(r"prompt_tokens (\d+)", ok1_ln).group(1))
    ksm = re.search(r"chunk_load loads=(\d+) ks=(\d+) ", leglog)
    n_ev, ks = (int(ksm.group(1)), int(ksm.group(2))) if ksm else (0, 0)
    pages = pt1 // 1152 + ((pt1 - 1 + ct1o) // 1152 - (pt1 - 1) // 1152)
    check(all(len(armed[p]) == pages for p in order) and hits == loads * 1152
          and loads == n_ev * ks and n_armed == len(order) * pages
          and n_armed - loads == len(order) * (pages - ks) and all(
              len([1 for ln in rtl.split("\n") if " load li=" in ln and ("pid={})".format(p)) in ln]) <= len(armed[p])
              for p in order),
          "every load carries 1152 rows; the armed-set arithmetic + the SUBSET law",
          "pages={} ks={} events={} loads={} x 1152 = {} armed={}".format(
              pages, ks, n_ev, loads, hits, n_armed))

    # ---- the cellC_record line: every term re-derived from the censuses.
    # Each needle is composed ONCE and read by both the condition and its
    # own detail -- the recount's own oracle caught a RETYPE here (the
    # condition's rt_miss_{3} underscore against the record's rt_miss=0
    # while the detail, composed separately, read True).
    cr = mline("cellC_record:")
    needles = [
        ("head", "fm2={}clean+{}concurrent/{} fm3={}/{} nullblk2={} nullblk3={}".format(
            fm["clean"], fm["concurrent_writer"], fm["fm2"], fm["clean3"], fm["fm3"],
            fm["nullblk"], fm["nullblk3"])),
        ("fmwrap", "fmwrap={} ".format(fmw_a)),
        ("loads_c", "loads_c={}".format(l2)),
        ("churn_cum_c", "churn_cum_c={}".format(tot)),
        ("rt", "rt_store={}_rt_load={}_rt_hit={}_rt_miss={}".format(
            st_n, ld_n, rtc["hit"], rtc["miss"])),
        ("rt_zhit", "_rt_zhit={}".format(rtc["zero_hit"])),
        ("zero_stored", "zero_stored={}".format(rtc["zero_stored"])),
        ("rt_lineage", "rt_lineage=IDENTITY"),
    ]
    found = [(k, n in cr) for k, n in needles]
    check(all(f for _, f in found), "cellC_record terms == the censuses",
          " ".join("{}={}".format(k, f) for k, f in found))
    # the hypotheses ledger: routed on the record of authority -- each
    # verdict's CLASS derived from this bank's own lines (identity_contract
    # on the churn_class contract + term: HELD / HELD-CAPPED / OPEN;
    # mtp_acceptance on the mtp_class + rep_guard classes; round_trip on the
    # rt census + the lineage class), its counts read back, its text present.
    # THE r428 FLIP: the ledger echo carries the FIXED single lineage= term
    # (the r427 cosmetic doubled lineage=lineage= form asserted ABSENT).
    hyp = mline("r428_hypotheses:")
    idv_cls = ("HELD" if "term=p2-completed" in cc_line else "HELD-CAPPED") \
        if (cc_cls and cc_cls.group(1) == "HELD") else "OPEN"
    # the mtp / rep classes off their OWN verified marker lines (each was
    # reproduced verbatim + twinned above)
    mtp_cls = re.search(r" class=(\w+)$", mtp_line).group(1)
    rep_cls = re.search(r" class=(\w+)$", mline("rep_guard ")).group(1)
    mtv_map = {"RECOVERED": {"CLEAN": "RECOVERED-CLEAN", "REPETITION": "REP-INFLATED"},
               "DEGENERATE": {"CLEAN": "DEGENERATE", "REPETITION": "DEGENERATE"}}
    mtv = mtv_map.get(mtp_cls, {}).get(rep_cls, "UNRESOLVED")
    check(hyp.startswith("r428_hypotheses: slot_plan={} (".format(
              "FIXED" if fm["nullblk"] == "0" and fm["nullblk3"] == "0" else "BROKEN"))
          and "round_trip=IDENTITY (" in hyp and lcls == "IDENTITY"
          and "{} of {} over {} load events".format(rtc["hit"], rtc["rows"], ld_n) in hyp
          and ("zero_hit={} of {}".format(rtc["zero_hit"], rtc["zero_stored"])) in hyp
          and ("srcsum={} same_block_hit={}".format(rtc["srcsum"], rtc["same_block_hit"])) in hyp
          and "lineage={}".format(lcls) in hyp
          and "lineage=lineage=" not in hyp
          and "mtp_acceptance={} (".format(mtv) in hyp
          and "identity_contract={} (".format(idv_cls) in hyp
          and "[{}]".format(idv_cls) in hyp
          and "fm2_postread=clean_{}_concurrent_writer_{}_of_{}".format(
              fm["clean"], fm["concurrent_writer"], fm["fm2"]) in hyp,
          "the hypotheses ledger class-routed on the bank's own lines (the r427 doubled"
          " lineage= echo FIXED)",
          "identity_contract={} mtp_acceptance={}".format(idv_cls, mtv))

    # ---- the kernel / RAM scans (the banked scan files are the evidence)
    for fname, key in (("oom_scan.txt", "oom_lines"), ("kernel_faults.txt", "kernel_fault_lines")):
        n = nlines(LEG / fname)
        check(n == 0 and kval(key + "=", key) == "0", fname + " empty == " + key + "=0", str(n))
