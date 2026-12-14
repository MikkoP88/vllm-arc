# r428_recount_mx.py -- THE MX CENSUS SECTION: THE PREFIX LAW reader
# re-executed VERBATIM (the shipped census IS the true read -- the r428 fix
# the r427 leg's line-form defect closed at the source), the independent
# prefix-tolerant regex twin field by field over every window + the whole
# serve log, THE ACCOUNTING LAW (pfx + nopfx + stray over every file read;
# stray == 0 -- the ninth gate's own substance), THE BLIND CONTROL (the
# r427 column-0 rule reads 0 of the same bytes), THE REAL-BANK PROOF (the
# r428 census over the r427 bank's OWN windows + serve log reads its whole
# registry -- 1888 stores / 504 loads, nine-gate GREEN -- where that bank's
# own as-run reader read 0 of 2392), the overlay's whole-log bookkeeping
# laws, THE IDX-TIER KEY-LINEAGE LAW (posm_idx == 0 whole-log), the mam
# seat's start geometry (RECORDED, never gated), the nine-gate routing +
# the threshold lines + the echo spellings, and the MXV recomposition.
import collections
import re

WIN_TAGS = (["P1", "P2"] + ["L{}".format(n) for n in range(1, 11)] + ["N{}".format(n) for n in range(1, 11)]
            + ["LS{}".format(n) for n in range(1, 7)] + ["NS{}".format(n) for n in range(1, 7)]
            + ["R{}L".format(n) for n in range(1, 5)] + ["R{}N".format(n) for n in range(1, 5)])
LOADED = ({"P2"} | {"L{}".format(n) for n in range(1, 11)} | {"LS{}".format(n) for n in range(1, 7)}
          | {"R{}L".format(n) for n in range(1, 5)})
NATIVE = ({"P1"} | {"N{}".format(n) for n in range(1, 11)} | {"NS{}".format(n) for n in range(1, 7)}
          | {"R{}N".format(n) for n in range(1, 5)})
R427_BANK = "2026-12-14-p77-r427-degrate-mxrt"

# the vLLM logger prefix (the PREFIX LAW's own form, read off the census body)
PREFIX = r"(?:\((?:Worker_TP\d|EngineCore) pid=\d+\) )?"
PFX_RE = re.compile(r"\((?P<name>[^()\s]+) pid=(?P<pid>\d+)\) ")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def overlay_fields(src, head):
    """the as-run overlay's own print statement: the output field names in
    order (every `<name>={` of its f-string parts), never typed."""
    i = src.index(head)
    j = src.index("flush=True)", i)
    return tuple(re.findall(r"(\w+)=\{", src[i:j]))


def line_rx(prefix, fields):
    """PREFIX-TOLERANT: the registry lines carry the logger prefix; the r427
    shipped census's column-0 startswith forms were the defect class."""
    return re.compile(r"^" + PREFIX + re.escape(prefix) + r" " + r" ".join(
        r"tier=(\w+)" if f == "tier" else re.escape(f) + r"=(-?\d+)" for f in fields) + r"$")


def find(text, prefix):
    m = re.search(re.escape(prefix) + ".*", text, re.M)
    return m.group(0) if m else ""


def kvparse(ln):
    return dict(t.split("=", 1) for t in ln.split() if "=" in t)


def namestr(counter):
    return ",".join("{}:{}".format(k, v) for k, v in sorted(counter.items())) or "-"


def run(H):
    leg, markers, leglog, runner = H["LEG"], H["markers"], H["leglog"], H["runner"]
    raw, check = H["raw"], H["check"]
    bat = leg / "bat"
    print("  -- the mx census: THE PREFIX LAW reader at the idx + mamba seats")
    body = H["grab_heredoc"]("mx_census_all")
    check('LOADED = {"P2"}' in body
          and r'ANSI = re.compile(r"\x1b\[[0-9;]*m")' in body
          and r'PFX = re.compile(r"\((?P<name>[^()\s]+) pid=(?P<pid>\d+)\) ")' in body
          and 'if "[r427mx]" not in s and "[mxwrap]" not in s:' in body
          and 'if s.startswith("[mxwrap] "):' in body
          and 'elif s.startswith("[r427mx] store"):' in body
          and 'elif s.startswith("[r427mx] load"):' in body
          and 'elif "[r427mx] RT-FAIL" in s:' in body
          and 'if hit and not zh:' in body
          and 'st["mam_s0"] += 1' in body and 'st["mam_s1"] += 1' in body
          and 'st["pfx"] += 1' in body and 'st["stray"] += 1' in body
          and 'tot["lposki"] += st["posk_idx"]' in body
          and 'sorted(LOADED | NATIVE, key=lambda t: (t not in LOADED, t))' in body,
          "mx_census_all extraction form (the v2 PREFIX LAW census)")
    ov = H["rd"](H["D"] / "as_run_tools" / "r427_mxrt_probe_det.py")
    sf = overlay_fields(ov, 'print(f"[r427mx] store ')
    lf = overlay_fields(ov, 'print(f"[r427mx] load ')
    check(sf == ("tier", "si", "start", "bytes", "zero", "p1", "pid")
          and lf == ("tier", "li", "start", "bytes", "hit", "miss", "zero", "zhit", "pos", "p1n",
                     "src_si", "src_start", "nstarts", "pid"),
          "the registry line fields (read off the as-run overlay's print statements)",
          "store {} fields / load {} fields".format(len(sf), len(lf)))
    srx, lrx = line_rx("[r427mx] store", sf), line_rx("[r427mx] load", lf)
    ck = re.findall(r"(\w+)=\{\}", re.search(r'print\("mx_census \{\} \{\} (.*?)"\.format\(',
                                             body, re.S).group(1))
    gk = re.findall(r"(\w+)=\{\}", re.search(r'print\("mx_gate (.*?)"\.format\(',
                                             body, re.S).group(1))
    wrx = [re.compile(r"^\[mxwrap\] installed methods=(\d+)"),
           re.compile(r"^\[mxwrap\] (SEAT-MISSING|PROBE-FAIL)"),
           re.compile(r"^\[mxwrap\] deferred"), re.compile(r"^\[mxwrap\] NOT-INSTALLED")]

    # ---- THE EMBEDDED READER, VERBATIM: the shipped v2 census over the
    # bank's own windows + serve log == the banked bytes (the census IS the
    # true read this leg -- the fix the r427 defect closed at the source)
    rc, out, err = H["run_stdin"](body, [bat / "win", leg / "serveC_afterbat.log"])
    o_txt = raw(leg / "mx_census.txt")
    check(rc == 0 and out == o_txt, "mx_census.txt == the verbatim v2 census over the bank's windows",
          "lines={}".format(len(o_txt.split("\n")) - 1))
    check(o_txt.rstrip("\n") in markers, "markers.txt carries the census text (the tee'd span)")
    clines = o_txt.rstrip("\n").split("\n")
    per = {}
    for ln in clines:
        w = ln.split(" ")
        if w[0] == "mx_census":
            per[w[1]] = (w[2], kvparse(" ".join(w[3:])))
    boot_ln = clines[-2]
    boot = kvparse(boot_ln.split(" (", 1)[0].split(" ", 1)[1])
    mxg = H["census"]("mx_gate")
    check(clines[0].startswith("mx_census ") and boot_ln.startswith("mx_boot ")
          and clines[-1].startswith("mx_gate ") and sorted(per) == sorted(WIN_TAGS)
          and list(per) == sorted(per, key=lambda t: (t not in LOADED, t))
          and set(mxg) == set(gk) and all(set(v[1]) == set(ck) for v in per.values())
          and all(v[0] == "ok" for v in per.values()),
          "the census shape: 42 windows in the runner's own order, keys == the print statements' own",
          "windows={} census keys={} gate keys={}".format(len(per), len(ck), len(gk)))

    # ---- THE INDEPENDENT TWIN (the regex reader): ANSI-strip, the prefix
    # matched and stripped, the bare forms parsed by regex field capture --
    # the accounting (pfx / nopfx / stray) re-derived per line, the tiers
    # and the position classes re-classified from the captured fields.
    def twin(path):
        st = collections.Counter()
        names = collections.Counter()
        loads_f = []
        try:
            data = raw(path)
        except OSError:
            return st, names, "missing"
        for rline in data.split("\n"):
            s = ANSI_RE.sub("", rline).strip()
            m = PFX_RE.match(s)
            if m:
                s = s[m.end():]
            if "[r427mx]" not in s and "[mxwrap]" not in s:
                continue
            parsed = False
            mm = srx.match(s)
            if mm:
                d = dict(zip(sf, mm.groups()))
                tier = d["tier"]
                st["stores"] += 1
                ar = int(d["p1"])
                st["armed"] += ar
                st["zero_store"] += int(d["zero"])
                parsed = True
                if tier in ("idx", "mam"):
                    st[tier + "_stores"] += 1
                    st["a_" + tier] += ar
                    if tier == "mam":
                        if d["start"] == "0":
                            st["mam_s0"] += 1
                        elif d["start"] != "-1":
                            st["mam_s1"] += 1
            else:
                mm = lrx.match(s)
                if mm:
                    d = dict(zip(lf, mm.groups()))
                    tier = d["tier"]
                    st["loads"] += 1
                    hit, zh, po = int(d["hit"]), int(d["zhit"]), int(d["pos"])
                    st["hit"] += hit
                    st["miss"] += int(d["miss"])
                    st["pos"] += po
                    st["zhit"] += zh
                    st["p1n"] += int(d["p1n"])
                    loads_f.append(d)
                    parsed = True
                    if hit and not zh:
                        if d["start"] == "-1":
                            cls = "posunk"
                        elif po:
                            cls = "posk"
                        else:
                            cls = "posm"
                        st[cls] += 1
                        if tier in ("idx", "mam"):
                            st[cls + "_" + tier] += 1
                    if tier in ("idx", "mam"):
                        st[tier + "_loads"] += 1
                        st[tier + "_hit"] += hit
                        st[tier + "_zhit"] += zh
                elif s.startswith("[mxwrap] "):
                    if wrx[0].match(s):
                        st["wrap" if wrx[0].match(s).group(1) == "4" else "wfail"] += 1
                        parsed = True
                    elif wrx[1].match(s):
                        st["wfail"] += 1
                        parsed = True
                    elif wrx[2].match(s):
                        st["deferred"] += 1
                        parsed = True
                    elif wrx[3].match(s):
                        st["notinst"] += 1
                        parsed = True
                elif "[r427mx] RT-FAIL" in s:
                    st["rtfail"] += 1
                    parsed = True
            if parsed:
                if m:
                    st["pfx"] += 1
                    names[m.group("name")] += 1
                else:
                    st["nopfx"] += 1
            else:
                st["stray"] += 1
        return st, names, "ok"

    tw, tnames = {}, collections.Counter()
    bad = []
    for tag in WIN_TAGS:
        st, nms, state = twin(bat / "win" / (tag + ".log"))
        tw[tag] = st
        for k, v in nms.items():
            tnames[k] += v
        diff = [k for k in ck if int(per[tag][1][k]) != st.get(k, 0)]
        if diff or state != per[tag][0]:
            bad.append("{}:{}".format(tag, ",".join(diff)))
    check(not bad, "the census == the regex twin field by field over all 42 windows (every v2 key)",
          "; ".join(bad)[:200] if bad else "stores={} loads={} pfx={}".format(
              sum(tw[t]["stores"] for t in WIN_TAGS), sum(tw[t]["loads"] for t in WIN_TAGS),
              sum(tw[t]["pfx"] for t in WIN_TAGS)))
    sst, snames, _ = twin(leg / "serveC_afterbat.log")
    boot_keys = ("wrap", "wfail", "deferred", "notinst", "stores", "loads", "rtfail",
                 "pfx", "nopfx", "stray", "mam_s0", "mam_s1")
    boot_want = {"wrap": "wrap_installed", "wfail": "wfail", "deferred": "deferred",
                 "notinst": "notinst", "stores": "wholelog_stores", "loads": "wholelog_loads"}
    bad_boot = [k for k in boot_keys
                if str(sst.get(k, 0)) != boot[boot_want.get(k, k)]]
    check(not bad_boot and namestr(snames) == boot["names"],
          "the mx_boot line == the twin over the whole serve log (the registry totals + the"
          " [mxwrap] seat lines + the line forms)",
          "wholelog {}+/{} names={}".format(sst["stores"], sst["loads"], boot["names"]))
    check(sst["idx_stores"] + sst["mam_stores"] == sst["stores"]
          and sst["idx_loads"] + sst["mam_loads"] == sst["loads"]
          and sst["mam_stores"] == sst["mam_s0"] + sst["mam_s1"],
          "the whole-log tier split closes: idx+mam == the registry totals; the mam stores all start=0",
          "idx {}+{} mam | loads idx {}+{} mam".format(
              sst["idx_stores"], sst["mam_stores"], sst["idx_loads"], sst["mam_loads"]))

    # ---- THE ACCOUNTING LAW + THE BLIND CONTROL: every tagged line in every
    # file read is pfx / nopfx / stray; the live form is prefixed, nopfx is
    # the bare offline-proof form, stray == 0. The r427 column-0 rule (the
    # shipped blind) reads ZERO of the same bytes -- the class, reproduced.
    n_tagged_win = sum(tw[t]["pfx"] + tw[t]["nopfx"] + tw[t]["stray"] for t in WIN_TAGS)
    n_tagged_all = n_tagged_win + sst["pfx"] + sst["nopfx"] + sst["stray"]
    check(all(tw[t]["stray"] == 0 for t in WIN_TAGS) and sst["stray"] == 0
          and all(tw[t]["nopfx"] == 0 for t in WIN_TAGS) and sst["nopfx"] == 0
          and n_tagged_all == int(mxg["pfx"]) + int(mxg["nopfx"]) + int(mxg["stray"]),
          "THE ACCOUNTING LAW: pfx+nopfx+stray over every file read == the gate's own terms;"
          " nopfx=0 stray=0 (the silent-shortfall class CLOSED)",
          "tagged={} pfx={}".format(n_tagged_all, mxg["pfx"]))
    for k, v in snames.items():
        tnames[k] += v
    check(namestr(tnames) == mxg["names"] and namestr(snames) == mxg["bnames"],
          "the per-process prefix census: names over every file read + bnames the serve log's own",
          mxg["names"])
    bare_s = sum(1 for t in WIN_TAGS for ln in raw(bat / "win" / (t + ".log")).split("\n")
                 if ln.strip().startswith("[r427mx] store"))
    bare_all = sum(1 for ln in raw(leg / "serveC_afterbat.log").split("\n")
                   if ln.strip().startswith("[r427mx] "))
    check(bare_s == 0 and bare_all == 0 and sst["stores"] > 0,
          "THE BLIND CONTROL: the r427 column-0 rule reads 0 of {} registry lines while the"
          " prefix-tolerant census reads them all (the r427 defect class)".format(
              sst["stores"] + sst["loads"]),
          "bare window stores={} / bare serve registry={}".format(bare_s, bare_all))

    # ---- THE REAL-BANK PROOF: the same v2 census body over the r427 bank's
    # OWN windows + serve log reads its whole registry -- where that bank's
    # own as-run reader (the column-0 blind) read 0 of 2392 and banked 0/0.
    r427leg = H["D"].parent / R427_BANK / "leg" / "releg"
    rc3, out3, _ = H["run_stdin"](body, [r427leg / "bat" / "win", r427leg / "serveC_afterbat.log"])
    check(rc3 == 0, "the v2 census executes over the r427 bank's own bytes (the real-bank input)")
    t3 = out3.rstrip("\n").split("\n")
    b3 = kvparse([ln for ln in t3 if ln.startswith("mx_boot ")][0].split(" (", 1)[0].split(" ", 1)[1])
    g3 = kvparse([ln for ln in t3 if ln.startswith("mx_gate ")][0].split(" ", 1)[1])
    g427_banked = kvparse(find(raw(r427leg / "mx_census.txt"), "mx_gate ").split(" ", 1)[1].split(" (")[0])
    check(b3["wholelog_stores"] == "1888" and b3["wholelog_loads"] == "504"
          and b3["stray"] == "0" and b3["mam_s0"] == "134"
          and g3["lloads"] == "504" and g3["lwin0"] == "0" and g3["lmiss"] == "0"
          and g3["lposki"] == "462" and g3["lposmi"] == "0" and g3["lposmm"] == "42"
          and g3["missing"] == "0" and g3["p2_p1n"] == g3["p2_loads"] == "24",
          "THE REAL-BANK PROOF: the r428 census reads the r427 bank's own registry whole"
          " (1888+504, stray=0, the gate terms as that bank's VERDICT restated them)",
          "wholelog {}+{} over win={} | the r427 bank's own reader banked {}+{}".format(
              b3["wholelog_stores"], b3["wholelog_loads"], g3["lw"],
              g427_banked["lloads"], g427_banked["lwin0"]))
    check(g427_banked["lloads"] == "0" and g427_banked["lwin0"] == "21",
          "the r427 bank's own shipped census read 0 of its own bytes (the banked zero-read)",
          "its mx_gate lloads={} lwin0={}".format(g427_banked["lloads"], g427_banked["lwin0"]))

    # ---- the population terms re-summed from the per-window twin + the
    # serve twin == the mx_gate line, every key (the independent re-grade)
    sums = {"lw": len(LOADED),
            "lwin0": sum(1 for t in LOADED if tw[t]["loads"] == 0),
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
            "missing": 0, "lposki": sum(tw[t]["posk_idx"] for t in LOADED),
            "lposmi": sum(tw[t]["posm_idx"] for t in LOADED),
            "lposuki": sum(tw[t]["posunk_idx"] for t in LOADED),
            "lposkm": sum(tw[t]["posk_mam"] for t in LOADED),
            "lposmm": sum(tw[t]["posm_mam"] for t in LOADED),
            "lposukm": sum(tw[t]["posunk_mam"] for t in LOADED),
            "pfx": int(mxg["pfx"]), "nopfx": 0, "stray": 0, "names": mxg["names"],
            "bnames": mxg["bnames"], "wrap": sst["wrap"], "wfail": sst["wfail"],
            "rtfail": sst["rtfail"], "mam_s0": sst["mam_s0"], "mam_s1": sst["mam_s1"]}
    diff = [k for k in gk if str(sums.get(k, 0)) != mxg[k]]
    check(not diff, "the mx_gate line == the twin re-summed (every key, the independent re-grade)",
          ",".join(k + "!" + mxg[k] + "/" + str(sums.get(k)) for k in diff) if diff else
          "loaded {} windows / {} loads / miss {} / posk {} / posm {} / p2 {}/{}".format(
              sums["lw"], sums["lloads"], sums["lmiss"], sums["lposk"], sums["lposm"],
              sums["p2_loads"], sums["p2_p1n"]))

    # ---- THE OVERLAY'S OWN BOOKKEEPING LAWS on every whole-log line (the
    # r427 module's law set, over this bank's bytes): si/li monotone per
    # tier+worker; a miss carries the -1/0 forms; a hit names its FIRST
    # store (src_start == that store's start, src_si == its si); pos=1
    # under the first start; pos=1 under another start needs nstarts >= 2;
    # p1n implies hit; zhit implies hit+zero -- AND THE IDX-TIER
    # KEY-LINEAGE LAW: posm_idx == 0 over every whole-log idx load.
    wl_raw = raw(leg / "serveC_afterbat.log")
    seq_s, seq_l = collections.defaultdict(list), collections.defaultdict(list)
    si_start, wl_posm = {}, collections.Counter()
    mam_st_starts, mam_ld_starts = set(), set()
    laws_bad = []
    for ln in wl_raw.split("\n"):
        mm = srx.match(ANSI_RE.sub("", ln).strip())
        if mm:
            d = dict(zip(sf, mm.groups()))
            seq_s[(d["tier"], d["pid"])].append(int(d["si"]))
            si_start[(d["tier"], d["pid"], int(d["si"]))] = int(d["start"])
            if d["tier"] == "mam":
                mam_st_starts.add(int(d["start"]))
            continue
        mm = lrx.match(ANSI_RE.sub("", ln).strip())
        if mm:
            d = dict(zip(lf, mm.groups()))
            seq_l[(d["tier"], d["pid"])].append(int(d["li"]))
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
    for name, seqs in (("si", seq_s), ("li", seq_l)):
        for key, seq in seqs.items():
            if seq != list(range(len(seq))):
                laws_bad.append("{}-not-monotone {}".format(name, key))
    n_wl_s = sum(len(v) for v in seq_s.values())
    n_wl_l = sum(len(v) for v in seq_l.values())
    check(not laws_bad and n_wl_s == int(boot["wholelog_stores"]) and n_wl_l == int(boot["wholelog_loads"]),
          "the overlay's bookkeeping laws hold on every whole-log line; the twin's whole-log"
          " counts == the boot terms",
          "; ".join(sorted(set(laws_bad)))[:160] if laws_bad else
          "si/li monotone per tier+worker over {}+{} lines; the miss/hit/src/pos/p1n/zhit forms clean".format(
              n_wl_s, n_wl_l))
    idx_ld = sum(len(v) for k, v in seq_l.items() if k[0] == "idx")
    check(wl_posm["idx"] == 0,
          "THE IDX-TIER KEY-LINEAGE LAW: every whole-log idx load stored under ITS OWN chunk start",
          "idx loads={} posm_idx=0".format(idx_ld))
    check(int(mxg["lposmi"]) == 0 and int(mxg["lposki"]) == idx_ld,
          "the gate's idx position terms == the whole-log law (posk_idx == the idx load count)",
          "posk_idx={} == idx loads={}".format(mxg["lposki"], idx_ld))
    print("  {:<44}    {}".format(
        "RECORD: the mam seat's start geometry",
        "mam stores start=0 {} start>0 {} whole-log; mam loads start={} -- the adapter's mamba"
        " store rides the hashes branch (the CUMULATIVE DUMMY span, start_idx=0), so pos=0 is"
        " STRUCTURAL at that seat ({} mam loads pos=0); the key-lineage term at this tier is"
        " r429's registry".format(sst["mam_s0"], sst["mam_s1"], sorted(mam_ld_starts)[:4],
                                  wl_posm["mam"])[:150]))

    # ---- the window-specific laws (the gates' own substance)
    p2 = [dict(zip(lf, m.groups())) for m in (lrx.match(ANSI_RE.sub("", ln).strip()) for ln in
                                              raw(bat / "win" / "P2.log").split("\n")) if m]
    check(p2 and all(d["hit"] == "1" and d["p1n"] == "1" and d["miss"] == "0" for d in p2),
          "the P2 window: every idx/mamba load a HIT carried by an ARMED pass-1 store (the MXP1"
          " gate's own substance)",
          "loads={} tiers={}".format(len(p2), dict(collections.Counter(d["tier"] for d in p2))))
    check(all(tw[t]["loads"] == 0 for t in NATIVE) and tw["P2"]["loads"] >= 1,
          "the native windows load-free; the P2 re-hit transferred at the idx/mamba seats",
          "nat loads={} / p2 loads={}".format(sums["nloads"], sums["p2_loads"]))
    check(tw["P1"]["stores"] == tw["P1"]["armed"] and tw["P1"]["idx_stores"] + tw["P1"]["mam_stores"]
          == tw["P1"]["stores"],
          "the P1 window: every store armed (the armed-lineage term's own substance)",
          "stores={} armed={} idx={} mam={}".format(tw["P1"]["stores"], tw["P1"]["armed"],
                                                    tw["P1"]["idx_stores"], tw["P1"]["mam_stores"]))
    rtc = H["census"]("rt_census")
    print("  {:<44}    P2 idx_loads={} mam_loads={} | rt (attn) load lines={}".format(
        "RECORD: the P2 window across the three registries", tw["P2"]["idx_loads"],
        tw["P2"]["mam_loads"], rtc["load"].split("_of_")[0]))

    # ---- the nine-gate routing on the SHIPPED census (== the true read):
    # every condition holds, every gate line OK, zero FAIL arms
    def conds(g):
        return {
            "MXFORM": (g["stray"] == "0"),
            "MXWRAP": (int(g["wrap"]) >= 2 and g["wfail"] == "0" and g["rtfail"] == "0"),
            "MXARM": (int(g["a_idx"]) >= 1 and int(g["a_mam"]) >= 1),
            "MXLOAD": (g["lwin0"] == "0" and int(g["lloads"]) >= 1 and g["lmiss"] == "0"),
            "MXPOS": (g["lposmi"] == "0" and int(g["lposki"]) >= 1),
            "MXP1": (int(g["p2_loads"]) >= 1 and g["p2_p1n"] == g["p2_loads"]),
            "MXNAT": (g["nloads"] == "0"),
            "MXVAC": (int(g["idx_hit"]) - int(g["idx_zhit"]) >= 1
                      and int(g["mam_hit"]) - int(g["mam_zhit"]) >= 1),
            "MXWINDOWS": (g["missing"] == "0"),
        }
    shipped = conds(mxg)
    control = conds(g3)
    routed = True
    for g, ok in shipped.items():
        want, other = "R428_C_{}_OK".format(g), "R428_C_{}: FAIL".format(g)
        routed = routed and find(leglog, want) != "" and other not in leglog
    check(routed and all(shipped.values()),
          "the NINE R428_C_MX* gates all routed OK on the census (stray=0 the ninth gate;"
          " MXPOS idx-scoped)",
          "OK=" + ",".join(shipped))
    check(all(control.values()),
          "the same nine conditions hold over the r427 CONTROL census (the real-bank proof's"
          " nine-gate GREEN over win=21 windows)",
          "OK=" + ",".join(g for g, ok in control.items() if ok))
    mx_fail = sum(1 for ln in leglog.split("\n") if ln.startswith("R428_C_MX") and ": FAIL" in ln)
    check(mx_fail == 0, "zero MX FAIL arms in leg.log (the r427 six-FAIL escape closed)", "mx FAILs=0")
    # the runner's NINE threshold lines, read back VERBATIM (the routing
    # twin's sources, the MXFORM + idx-scoped MXPOS forms included)
    thr_ok = all(s in runner for s in (
        'if [ "${MXSTRAY:-1}" = "0" ]; then',
        'if [ "${MXWRAP:-0}" -ge 2 ] && [ "${MXWFAIL:-1}" = "0" ] && [ "${MXRTF:-1}" = "0" ]; then',
        'if [ "${MXAI:-0}" -ge 1 ] && [ "${MXAM:-0}" -ge 1 ]; then',
        'if [ "${MXL0:-1}" = "0" ] && [ "${MXLL:-0}" -ge 1 ] && [ "${MXMISS:-1}" = "0" ]; then',
        'if [ "${MXPOSMI:-1}" = "0" ] && [ "${MXPOSKI:-0}" -ge 1 ]; then',
        'if [ "${MXP2L:-0}" -ge 1 ] && [ "${MXP2P:-0}" = "${MXP2L:-0}" ]; then',
        'if [ "${MXNL:-1}" = "0" ]; then',
        'if [ $(( ${MXIHP:-0} - ${MXIZH:-0} )) -ge 1 ] && [ $(( ${MXMHP:-0} - ${MXMZH:-0} )) -ge 1 ]; then',
        'if [ "${MXMIS:-0}" = "0" ]; then'))
    check(thr_ok, "the runner's nine MX threshold lines present verbatim (the routing twin's sources)")
    # the gate echo spellings: each OK line's parenthetical == the census
    # terms in the runner's own spelling
    echo_ok = all(s in find(leglog, "R428_C_{}_OK".format(g)) for g, s in {
        "MXFORM": "pfx={} nopfx={} stray=0 names={}".format(mxg["pfx"], mxg["nopfx"], mxg["names"]),
        "MXWRAP": "wrap={} wfail=0 rtfail=0".format(mxg["wrap"]),
        "MXARM": "armed stores idx={} mam={}".format(mxg["a_idx"], mxg["a_mam"]),
        "MXLOAD": "loads={} over {} loaded windows [{} empty] miss=0".format(
            mxg["lloads"], mxg["lw"], mxg["lwin0"]),
        "MXPOS": "posk_idx={} posm_idx=0 posunk_idx={}".format(mxg["lposki"], mxg["lposuki"]),
        "MXP1": "P2 loads={} armed={}".format(mxg["p2_loads"], mxg["p2_p1n"]),
        "MXVAC": "idx_hit-zhit={} mam_hit-zhit={}".format(
            int(mxg["idx_hit"]) - int(mxg["idx_zhit"]),
            int(mxg["mam_hit"]) - int(mxg["mam_zhit"])),
    }.items())
    check(echo_ok and "P1 window stores={} armed={} idx={} mam={}".format(
        mxg["p1_stores"], mxg["p1_armed"], mxg["p1_idx"], mxg["p1_mam"]) in find(leglog, "R428_C_MXARM_OK"),
        "the gate echo parentheticals == the census terms in the runner's own spelling")
    posmam = find(leglog, "R428_C_MXPOSMAM")
    check(posmam != ""
          and "mam loads pos=1 {} pos=0 {} posunk {}".format(
              mxg["lposkm"], mxg["lposmm"], mxg["lposukm"]) in posmam
          and "start=0 {} start>0 {}".format(mxg["mam_s0"], mxg["mam_s1"]) in posmam,
          "the MXPOSMAM record line carries the mam position classes + the start geometry"
          " (RECORDED, never gated)")

    # ---- the MXV string: the runner's own template + its own vfield map
    # over the census == the banked R428_MX_END line; the verdict's _mx_
    # term == it
    mxv_tpl = re.search(r'^MXV="(.*)"$', runner, re.M).group(1)
    vmap = dict(re.findall(r'^(MX\w+)=\$\(vfield "\$MXG" (\w+)\)$', runner, re.M))
    mxv = re.sub(r"\$\{(\w+):-NA\}", lambda m: mxg.get(vmap.get(m.group(1), m.group(1)), "NA"), mxv_tpl)
    end_w = find(leglog, "R428_MX_END ").split(" ")
    check(len(end_w) == 3 and end_w[1].endswith("Z") and end_w[2] == mxv,
          "R428_MX_END == the runner's MXV template over the census", mxv[:110])
    verdict = find(leglog, "R428_GENFIX_VERDICT ")
    check(verdict != "" and ("_mx_" + mxv + "_idv_") in verdict,
          "the verdict line's _mx_ term == the MXV string")
