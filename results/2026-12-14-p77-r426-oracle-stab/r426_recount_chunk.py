# r426_recount_chunk.py -- the recount's CHUNK section (the third module).
#   A. THE CHUNK READER VERBATIM: chunk_read (a heredoc) re-executed over the
#      pass-1 pre / window captures, the load capture and all 21 battery
#      windows -- their concatenation must be the banked census BYTE for byte;
#   B. READER B: an independent regex census of every window against its
#      banked census line; the chunk plan by PAGE ARITHMETIC (never the
#      reader's own loop); THE T==N LAW through a real grep back-reference;
#   C. THE WINDOW IDENTITY, through the BYTES: every window file == the
#      serve log's own lines at its marks; the warm-trigger accounting;
#   D. THE GATE LINES: the runner's own echo templates over the derived
#      values (THE SINGLE-COMPOSITION NEEDLE LAW);
#   E. THE WARM PAYLOADS;
#   F. THE W14 CLOSE-OUT RECORD (the trap's own grep ERE, the as-run
#      recipe's own kernel ERE);
#   G. THE GATE CENSUS (every increment site paired with its FAIL echo; the
#      ': FAIL' lines == GATE_FAIL; every R426_ line classified) + THE
#      VERDICT LINE == the runner's RED template over the census terms.
# THE DRIVE-COLON LAW: chunk_read splits its argv on '=' and ':', so a
# Windows absolute path would be cut at its drive colon -- every verbatim
# re-execution runs over bank-RELATIVE paths with the cwd at the bank root.
# THE BARE-CR LINE LAW: the serve logs carry bare CR progress bytes; every
# line-number twin here reads the BYTES (LF == the line, as wc -l reads it).
import ast
import collections
import json
import re
from datetime import datetime

TS = "%Y-%m-%dT%H:%M:%SZ"


def run(H):
    check, kval, census, rd = (H[k] for k in ("check", "kval", "census", "rd"))
    grab_heredoc, grab_gcount = H["grab_heredoc"], H["grab_gcount"]
    run_stdin, grep_count, grep_bytes = H["run_stdin"], H["grep_count"], H["grep_bytes"]
    LEG, D, leglog, runner = H["LEG"], H["D"], H["leglog"], H["runner"]
    raw, RIG_PREFIX = H["raw"], H["RIG_PREFIX"]
    cw, bat, cf = LEG / "chunkwin", LEG / "bat", LEG / "cellF"
    f_stored = grab_gcount("F_STORED")
    ll = leglog.split("\n")

    def ml(prefix):
        """a markers line by its LINE head (never a mid-line mention)."""
        m = re.search(r"^" + re.escape(prefix) + r".*$", H["markers"], re.M)
        return m.group(0) if m else ""

    def legline(prefix):
        m = re.search(r"^" + re.escape(prefix) + r".*$", leglog, re.M)
        return m.group(0) if m else None

    def ts(txt):
        return datetime.strptime(re.search(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)", txt).group(1), TS)

    print("== THE CHUNK SECTION: the chunk reader VERBATIM + Reader B, the window")
    print("   identity, the warm accounting, the gate census, the W14 record")

    # ---- A. THE CHUNK READER, VERBATIM ------------------------------------
    print("  -- the chunk reader re-executed VERBATIM (its heredoc body on stdin)")
    body = grab_heredoc("chunk_read")
    check('tag, rest = a0.split("=", 1)' in body and "def plan(n, c):" in body
          and "def census(lines):" in body and "def ptct(rec):" in body,
          "chunk_read: the heredoc body extracted from the as-run runner")

    def site(pattern):
        m = re.search(pattern, runner)
        return m.group(1) if m else None

    def to_bank(literal, pairs=()):
        """the call site's quoted argv -> the bank: $D/ -> leg/ (bank RELATIVE:
        the drive-colon law), then the caller's variables ($4 -> the pass-1
        record, $tag -> the pass tag); the pull's cellC_ rename on the load
        capture."""
        if literal is None:
            return None
        arg = literal.replace("$D/", "leg/")
        for k, v in pairs:
            arg = arg.replace("$" + k, v)
        return arg.replace("leg/load_event_lines.txt", "leg/cellC_load_event_lines.txt")

    def cread(arg):
        return run_stdin(body, [arg], cwd=D)[1] if arg else ""

    marks = [ln.split() for ln in rd(bat / "marks.txt").splitlines() if ln.strip()]
    order = ["P1", "P2"] + [t[0] for t in marks]
    a_pre = to_bank(site(r'chunk_read "(PRE=pre:[^"]+)" > "\$D/chunkwin/pre\.txt"'))
    a_win = to_bank(site(r'chunk_read "(P1WIN=plan:[^"]+)" > "\$D/chunkwin/win\.txt"'),
                    [("4", "leg/cellC_churn_pass1.out")])
    a_load = to_bank(site(r'chunk_read "(load:[^"]+)" > "\$D/chunk_load\.txt"'))
    a_p1 = to_bank(site(r'chunk_read "(P1=free:[^"]+)" >> "\$D/bat/census\.txt"'))
    a_p2 = to_bank(site(r'chunk_read "(P2=free:[^"]+)" >> "\$D/bat/census\.txt"'))
    a_tag = site(r'chunk_read "(\$tag=free:[^"]+)" >> "\$D/bat/census\.txt"')
    ctext = rd(bat / "census.txt")
    parts = [cread(a_p1), cread(a_p2)] + [cread(to_bank(a_tag, [("tag", t[0])])) for t in marks]
    check(a_tag is not None and len(marks) == 19 and "".join(parts) == ctext,
          "chunk_read VERBATIM over P1 + P2 + the 19 battery windows",
          "== bat/census.txt, {:d} chars".format(len(ctext)))
    check(cread(a_pre) == rd(cw / "pre.txt"), "chunk_read VERBATIM (PRE) == chunkwin/pre.txt")
    check(cread(a_win) == rd(cw / "win.txt"), "chunk_read VERBATIM (P1WIN) == chunkwin/win.txt")
    check(cread(a_load) == rd(LEG / "chunk_load.txt"), "chunk_read VERBATIM (load) == chunk_load.txt")

    # ---- B. READER B --------------------------------------------------------
    print("  -- Reader B: an independent regex census of every window + the plan by page arithmetic")
    P = int(re.search(r"^P = (\d+)$", body, re.M).group(1))
    B = int(re.search(r"^B = (\d+)$", body, re.M).group(1))
    KS = json.loads(re.search(r"^KS = (\[.*\])$", body, re.M).group(1))
    ILK = json.loads(re.search(r"json\.loads\('([^']*)'\)", body).group(1))
    ANSIB = re.compile(r"\x1b\[[0-9;]*m")
    RB = re.compile(r"Worker_TP(\d) pid=\d+\).*?\] LMCache INFO.*?Stored (\d+) out of total"
                    r" (\d+) tokens. size: ([\d.]+) GB")

    def bcensus(lines):
        """per-worker per-tier chunk sizes + the load / fm2 / fm3 / Retrieved
        line counts: a regex of its own, the same tier law (bytes per token)."""
        st = {}
        ks = set()
        loads = loadbad = fm2 = fm3 = fm2exp = retr = 0
        for ln in lines:
            s = ANSIB.sub("", ln)
            m = RB.search(s)
            if m:
                w, n, g = int(m.group(1)), int(m.group(2)), float(m.group(4))
                bpt = g * 1e9 / n if n > 0 and g > 0 else 0.0
                t = "zero" if bpt <= 0 else ("idx" if bpt < 1000 else ("attn" if bpt < 10000 else "mam"))
                st.setdefault(w, {}).setdefault(t, collections.Counter())[n] += 1
                fm2exp += n // P if t == "idx" and n % P == 0 else 0
            if "LMCache load event: req=" in s:
                loads += 1
                lm = re.search(r"attn=(\d+) idx=(\d+)", s)
                if lm:
                    a = int(lm.group(1))
                    ks.add(a // P)
                    bad = a != int(lm.group(2)) or a % P != 0 or a // P not in KS
                else:
                    bad = True
                loadbad += int(bad)
            fm3 += 1 if "[fm3]" in s else 0
            fm2 += 1 if "[fm2]" in s else 0
            retr += 1 if "Retrieved" in s else 0
        return dict(stored=sum(c for tiers in st.values() for cnt in tiers.values() for c in cnt.values()),
                    loads=loads, loadk=ks, loadbad=loadbad, fm3=fm3, fm2=fm2, fm2exp=fm2exp,
                    retrieved=retr, w0=st.get(0, {}), w1=st.get(1, {}))

    CLINE = re.compile(r"chunk_census (\S+) stored=(\d+) loads=(\d+) loadk=(\S+) loadbad=(\d+) fm3=(\d+) "
                       r"fm2=(\d+) fm2exp=(\d+) retrieved=(\d+) w0=(\S+) w1=(\S+)$")

    def shape_of(txt):
        if txt == "-":
            return {}
        out = {}
        for part in txt.split("|"):
            tier, _, cells = part.partition("{")
            out[tier] = {int(c.split(":")[0]): int(c.split(":")[1]) for c in cells.rstrip("}").split(",")}
        return out

    def census_line(ln):
        m = CLINE.match(ln)
        if not m:
            return None
        tag, stored, loads, loadk, loadbad, fm3, fm2, fm2exp, retr, w0, w1 = m.groups()
        return dict(tag=tag, stored=int(stored), loads=int(loads),
                    loadk=set() if loadk == "-" else {int(x) for x in loadk.split(",")},
                    loadbad=int(loadbad), fm3=int(fm3), fm2=int(fm2), fm2exp=int(fm2exp),
                    retrieved=int(retr), w0=shape_of(w0), w1=shape_of(w1))

    clines = ctext.splitlines()
    census_lns = [ln for ln in clines if ln.startswith("chunk_census ")]
    pre_lns = rd(cw / "pre.txt").splitlines()
    win_lns = rd(cw / "win.txt").splitlines()
    wins = [(cw / "pre.log", pre_lns[0]), (cw / "win.log", win_lns[0])]
    wins += [(bat / "win" / (tag + ".log"), ln) for tag, ln in zip(order, census_lns)]
    got = []
    for path, ln in wins:
        g = bcensus(raw(path).split("\n"))
        want = census_line(ln)
        got.append(g)
        check(want is not None and {k: v for k, v in want.items() if k != "tag"} == g,
              "window {:<5} == its chunk_census line (Reader B)".format(
                  want["tag"] if want else path.name),
              "stored={:d} loads={:d} fm2={:d} fm3={:d}".format(g["stored"], g["loads"], g["fm2"], g["fm3"]))
    check(len(census_lns) == 21 == len(order) and all(
        path.name == census_line(ln)["tag"] + ".log" for path, ln in wins[2:]),
        "the battery census: exactly the 21 windows, each file the one its tag names")
    check(all(g[w].get("idx") == g[w].get("attn") for g in got for w in ("w0", "w1")),
          "every window: the attn tier's chunk sizes == the idx tier's, per worker")

    # the plan by PAGE arithmetic
    p1out = rd(LEG / "cellC_churn_pass1.out")
    pt_out = int(re.search(r"prompt_tokens (\d+)", p1out).group(1))
    ct_out = int(re.search(r"completion_tokens (\d+)", p1out).group(1))
    p1usage = json.loads(rd(LEG / "cellC_churn_pass1_resp.json"))["usage"]
    check(pt_out == p1usage["prompt_tokens"] and ct_out == p1usage["completion_tokens"],
          "pass-1 pt / ct: the .out text == the raw response's usage (the reader read the .out)",
          "pt={:d} ct={:d}".format(pt_out, ct_out))

    def page_twin(n, c):
        """the chunk plan of a COLD request by PAGE arithmetic -- an
        independent route to the reader's plan() loop, valid when the prompt
        has a partial last page and more whole pages than one batch: the
        first batch ends at B // P whole pages, the prefix cut stands the
        last whole page alone, then that last page; the partial page closes
        on the first decode-driven page (its free slots <= the decode
        length), then every further page of decode. A mamba object at every
        pre-decode boundary that is not the prompt's end."""
        whole = n // P
        free = (whole + 1) * P - n
        pre = [B // P, whole - 1 - B // P, 1]
        dec = 0 if c < free else 1 + (c - free) // P
        return collections.Counter(p * P for p in pre + [1] * dec), len(pre) - 1

    check(pt_out % P != 0 and pt_out // P - 1 > B // P, "the page twin's shape guards hold",
          "pt={:d} P={:d} B={:d}".format(pt_out, P, B))
    pages, nmam = page_twin(pt_out, ct_out)
    ref = collections.Counter({("idx", s): v for s, v in pages.items()})
    ref.update({("attn", s): v for s, v in pages.items()})
    ref.update(collections.Counter({("mam", P): nmam}))

    def flat(w):
        return collections.Counter({(t, k): v for t, d in w.items() for k, v in d.items()})

    ilk = collections.Counter({(t, int(k)): v for t, d in ILK.items() for k, v in d.items()})
    pre_g, win_g = got[0], got[1]
    pre_exact = flat(pre_g["w0"]) == ilk and flat(pre_g["w1"]) == ilk
    win_exact = flat(win_g["w0"]) == ref and flat(win_g["w1"]) == ref
    check(pre_exact, "PRE: both workers == the interlock census ILK (the warm trigger flushed every lagged span)",
          str(sorted((t, k, v) for (t, k), v in ilk.items())))
    check(win_exact, "P1WIN: both workers == the page-arithmetic plan",
          "pages={} mam=1152x{:d}".format(sorted(pages), nmam))
    whole_pages = (pt_out // P) * P
    check(all(all(g[w]["idx"] == pages for w in ("w0", "w1")) if g["loads"] == 0 else
              all(g[w]["idx"] == collections.Counter({whole_pages: 1, P: 1}) for w in ("w0", "w1"))
              for g in got[2:]),
          "every battery window: a NATIVE window's idx tier == the cold page plan;"
          " a LOADED one == the whole pages + one page",
          "whole pages = {:d}".format(whole_pages))
    check(all(sum(k * v for k, v in g[w]["idx"].items()) == (pt_out // P + 1) * P
              for g in got[1:] for w in ("w0", "w1")),
          "every probe window's idx tier sums to the prompt rounded UP to pages",
          "{:d} == ({:d} // {:d} + 1) * {:d}".format((pt_out // P + 1) * P, pt_out, P, P))

    # THE T==N LAW
    PAT_EQ = r"Stored \([0-9][0-9]*\) out of total \1 tokens"
    for name in ("serveC_final.log", "serveC_afterbat.log", "serveF_final.log"):
        p = LEG / name
        pairs = re.findall(r"Stored (\d+) out of total (\d+) tokens", raw(p))
        a_all, a_eq = grep_count(p, f_stored), grep_count(p, PAT_EQ)
        b_eq = sum(1 for x, y in pairs if x == y)
        check(a_all == a_eq == len(pairs) == b_eq, "T==N, every Stored line of " + name,
              "lines={:d} back-reference A={:d} pairwise B={:d}".format(a_all, a_eq, b_eq))

    # the class lines recomposed
    def dshape(d):
        return ",".join("{}{}:{}".format(k[0], k[1], v) for k, v in sorted(d.items())) or "0"

    def diff(a, b):
        """extra = what the window holds beyond the plan, missing = the reverse."""
        return +(a - b), +(b - a)

    def class_line(tag, cls, pt, ct, stored, w0, w1, ref):
        e0, m0 = diff(flat(w0), ref)
        e1, m1 = diff(flat(w1), ref)
        return ("chunk_class {} {} pt={} ct={} stored={} exp={} extra={} missing={} extra1={} "
                "missing1={}".format(tag, cls, pt, ct, stored, sum(ref.values()), dshape(e0), dshape(m0),
                                     dshape(e1), dshape(m1)))

    pre_cls = "EXACT" if pre_exact else ("EMPTY" if pre_g["stored"] == 0 else "DRIFT")
    check(pre_cls == "EXACT" and class_line("PRE", pre_cls, -1, -1, pre_g["stored"], pre_g["w0"],
                                            pre_g["w1"], ilk) == pre_lns[1],
          "the PRE class line == Reader B's composition", pre_lns[1])
    w0f, w1f = flat(win_g["w0"]), flat(win_g["w1"])
    win_cls = "EXACT" if win_exact else ("UNREAD" if pt_out <= 0 else
                                         ("ILK+PLAN" if w0f == ref + ilk and w1f == ref + ilk else "DRIFT"))
    win_ref = (ref + ilk) if win_cls == "ILK+PLAN" else ref
    check(win_cls == "EXACT" and class_line("P1WIN", win_cls, pt_out, ct_out, win_g["stored"], win_g["w0"],
                                            win_g["w1"], win_ref) == win_lns[1],
          "the P1WIN class line == Reader B's composition (EXACT)",
          "exp={} stored={:d}".format(sum(ref.values()), win_g["stored"]))
    free_bad = []
    for i, (path, ln) in enumerate(wins[2:]):
        g = got[2 + i]
        comp = "chunk_class {} FREE stored={} wsplit={}".format(census_line(ln)["tag"], g["stored"],
                                                                int(g["w0"] != g["w1"]))
        if clines[2 * i + 1] != comp:
            free_bad.append(path.name)
    check(not free_bad, "every battery window's chunk_class FREE line == Reader B's (stored, wsplit)",
          "21 lines" if not free_bad else ",".join(free_bad))

    # the chunk_gate + chunk_load lines
    pw, ww = pre_g["stored"], win_g["stored"]
    stores1 = int(kval("churn_pass1_store_lines=", "churn_pass1_store_lines"))
    gate = ("chunk_gate pre={} win={} pre_stored={} win_stored={} stores1={} s1eq={}".format(
        pre_cls, win_cls, pw, ww, stores1, int(pw + ww == stores1)))
    check(gate == ml("chunk_gate ") and pw + ww == stores1,
          "the chunk_gate line == the two window classes + the store arithmetic", gate)
    lcap = LEG / "cellC_load_event_lines.txt"
    lg = bcensus(raw(lcap).split("\n"))
    lcls = ("EMPTY" if lg["loads"] == 0 else
            ("UNREADABLE" if lg["loadbad"] == lg["loads"] else ("EXACT" if lg["loadbad"] == 0 else "DRIFT")))
    load_line = "chunk_load loads={} ks={} loadbad={} cls={} allowed={}".format(
        lg["loads"], ",".join(str(k) for k in sorted(lg["loadk"])), lg["loadbad"], lcls, sorted(KS))
    check(load_line == ml("chunk_load ") == rd(LEG / "chunk_load.txt").rstrip("\n"),
          "the chunk_load line == Reader B over the load capture", load_line)
    check(lg["loads"] == 2 and lcls == "EXACT" and lg["loadk"] == {11},
          "the load capture: two load events, every attn == idx == 11 whole pages (12672 tokens)")

    # ---- C. THE WINDOW IDENTITY (the BYTES) --------------------------------
    print("  -- the window identity: every window file == the serve log's own lines at its marks")

    def blines(p):
        return p.read_bytes().split(b"\n")

    def cut(lines, lo, hi):
        """log lines (lo, hi] -- 1-based, both inclusive -- re-joined exactly
        as the runner's sed -n printed them."""
        return b"\n".join(lines[lo:hi]) + b"\n"

    s1, e1 = int(kval("mtp_mark s1", "s1")), int(kval("mtp_mark e1", "e1"))
    s2, e2 = int(kval("mtp_mark s2", "s2")), int(kval("mtp_mark e2", "e2"))
    lf, la, lF = blines(LEG / "serveC_final.log"), blines(LEG / "serveC_afterbat.log"), blines(LEG / "serveF_final.log")
    check(lf[:-1] == la[:len(lf) - 1] and lf[-1] == b"" == la[-1] == lF[-1],
          "the two cell-C snapshots agree on every shared line; all three logs LF-terminated",
          "{:d} of {:d} lines".format(len(lf) - 1, len(la) - 1))
    check((cw / "pre.log").read_bytes() == cut(lf, 0, s1) and (cw / "win.log").read_bytes() == cut(lf, s1, e1),
          "chunkwin pre.log + win.log == serveC_final lines 1..s1 and s1+1..e1",
          "s1={:d} e1={:d}".format(s1, e1))
    check((bat / "win" / "P1.log").read_bytes() == (cw / "win.log").read_bytes()
          and (bat / "win" / "P2.log").read_bytes() == cut(la, s2, e2),
          "bat/win/P1.log == chunkwin/win.log (two captures, one window); P2 == its afterbat slice")
    bad_w = [t[0] for t, s, e in marks
             if (bat / "win" / (t + ".log")).read_bytes() != cut(la, int(s), int(e))
             or len(blines(bat / "win" / (t + ".log"))) - 1 != int(e) - int(s)]
    check(not bad_w, "every battery window file == serveC_afterbat lines (s, e] at its marks",
          "{:d} of {:d}".format(len(marks) - len(bad_w), len(marks)))
    fm_rows = [ln.split() for ln in rd(cf / "marks.txt").splitlines() if ln.strip()]
    # the cell-F windows live as serveF slices at their marks (the runner's
    # cellf_reads mkdir'd cellF/win but never sliced into it -- the bank
    # honestly carries the empty dir; the F windows are the serveF slices)
    check(all(int(e) - int(s) == len(lF[int(s):int(e)]) for t, s, e in fm_rows) and
          int(fm_rows[-1][2]) == len(lF) - 1,
          "the nine cell-F marks span the whole serveF snapshot",
          "{:d} rows, {:d} lines".format(len(fm_rows), len(lF) - 1))
    lg_marks = re.findall(r"^bat_mark (\S+) s=(\d+) e=(\d+)$", leglog, re.M)
    check(lg_marks == [tuple(t) for t in marks] + [tuple(t) for t in fm_rows],
          "bat/marks.txt + cellF/marks.txt == the leg.log bat_mark lines, in order",
          "{:d} rows".format(len(lg_marks)))
    check(all(int(marks[i][1]) == int(marks[i - 1][2]) for i in range(1, len(marks)))
          and int(marks[0][1]) > e2 and int(marks[-1][2]) == len(la) - 1
          and all(int(fm_rows[i][1]) == int(fm_rows[i - 1][2]) for i in range(1, len(fm_rows)))
          and int(fm_rows[-1][2]) == len(lF) - 1,
          "the marks are contiguous; the battery opens after the pass-2 window; each chain ends at its log's last line")

    # the warm-trigger accounting
    STB = re.compile(rb"Stored [0-9]+ out of total [0-9]+ tokens")
    fma = LEG / "serveC_afterbat.log"
    tot_a = grep_count(fma, f_stored)

    def nst(lines):
        return sum(1 for x in lines if STB.search(x))

    w2 = int(kval("warm_trigger before the battery", "stores_now"))
    sL1 = int(marks[0][1])
    win_sum = sum(g["stored"] for g in got[4:])
    check(nst(la[:sL1]) == w2 and nst(la[sL1:]) == win_sum and nst(la) == tot_a == w2 + win_sum,
          "the warm trigger's accounting: the lines before the first mark == its stores_now; "
          "after == the 19 window sums",
          "before={:d} (warm {:d}) windows={:d} file={:d}".format(nst(la[:sL1]), w2, win_sum, tot_a))
    per_w = collections.Counter()
    for x in la:
        m = RB.search(ANSIB.sub("", x.decode("utf-8", "replace")))
        if m:
            per_w[m.group(1)] += 1
    check(sum(per_w.values()) == tot_a and per_w["0"] == per_w["1"],
          "every Stored line is a per-worker transfer line; both workers stored the same count", str(dict(per_w)))
    FM = re.compile(rb"Stored [0-9]+ out of total|LMCache load event|\[fm2\]|\[fm3\]")
    hit_f = [t[0] for t, s, e in fm_rows if any(FM.search(x) for x in lF[int(s):int(e)])]
    check(not hit_f, "every cell-F window: ZERO Stored / load / fm2 / fm3 lines (the LMC-off control)",
          "{:d} windows".format(len(fm_rows)))

    # ---- D. THE GATE LINES: the runner's own templates ---------------------
    def echo(head):
        m = re.search(r'echo "(' + re.escape(head) + r'[^"]*)"', runner)
        return m.group(1) if m else None

    def subst(tmpl, vals):
        """the bash expansions of an echo template over derived values:
        ${VAR:-NA} (an empty variable reads NA) and the bare $VAR form."""
        def rep(m):
            return str(vals.get(m.group(1) or m.group(2), m.group(0)))
        return re.sub(r"\$\{(\w+)(?::-NA)?\}|\$(\w+)", rep, tmpl)

    def vfield(line, key):
        m = re.search(r"(?<!\S)" + re.escape(key) + r"=(\S+)", line)
        return m.group(1) if m else ""

    pw_t, cl_t = echo("chunk_gate pre="), echo("R426_A_P1WINDOW_OK")
    check(pw_t is not None and cl_t is not None
          and subst(pw_t, {"CP_PRE": pre_cls, "CP_CLS": win_cls, "pw": pw, "ww": ww, "3": stores1,
                           "s1eq": int(pw + ww == stores1)}) == ml("chunk_gate ")
          and subst(cl_t, {"CP_PRE": pre_cls}) == legline("R426_A_P1WINDOW_OK"),
          "the chunk_gate echo + R426_A_P1WINDOW_OK == the runner's templates over Reader B's classes")
    check(echo("R426_A_CHUNKLOAD_OK") == legline("R426_A_CHUNKLOAD_OK") and lcls == "EXACT",
          "R426_A_CHUNKLOAD_OK == the runner's literal (the load class EXACT)")
    bv = ml("battery_verdict")
    fail_t, nv_t, sg_t = echo("R426_BAT_CONTRACT: FAIL"), echo("R426_BAT_NONVACUOUS"), echo("R426_BAT_SIGNATURE")
    fail_lines = [x for x in ll if ": FAIL" in x]
    check(fail_t is not None and nv_t is not None and sg_t is not None and len(fail_lines) == 1
          and subst(fail_t, {"BATV_CLS": vfield(bv, "contract"), "D": RIG_PREFIX.rstrip("/")}) == fail_lines[0]
          and subst(nv_t, {"pn": vfield(bv, "parsed_n"), "pl": vfield(bv, "parsed_l")})
          == legline("R426_BAT_NONVACUOUS") and sg_t == legline("R426_BAT_SIGNATURE"),
          "the ONE FAIL line + the battery's NONVACUOUS / SIGNATURE lines == their echo templates",
          fail_lines[0][:70] if fail_lines else "no FAIL line")
    loads2 = vfield(ml("load_events_after_pass2"), "load_events_after_pass2")
    st_t, ld_t = echo("R426_A_CHURNSTORE_OK"), echo("R426_A_CHURNLOAD_OK")
    check(st_t is not None and ld_t is not None
          and subst(st_t, {"STORES1": stores1}) == legline("R426_A_CHURNSTORE_OK")
          and subst(ld_t, {"LOADS2": loads2}) == legline("R426_A_CHURNLOAD_OK"),
          "the CHURNSTORE + CHURNLOAD OK lines == their echoes over the store / load counts")

    # ---- E. THE WARM PAYLOADS ---------------------------------------------
    # build_warm_payloads' heredoc opens with `python3 - "$1"` (the "$@" form
    # is chunk_read / oracle_read's) -- extracted by its own head here
    i0 = runner.index("build_warm_payloads() {")
    s0 = runner.index("<<'PYEOF'\n", i0) + len("<<'PYEOF'\n")
    wbody = runner[s0:runner.index("\nPYEOF\n", s0)]
    wlits = dict(re.findall(r"^(warm|chaser) = (\{.*\})$", wbody, re.M))
    wj, cj = json.loads(rd(LEG / "bat_warm.json")), json.loads(rd(LEG / "bat_chaser.json"))
    check(ast.literal_eval(wlits.get("warm", "{}")) == wj and ast.literal_eval(wlits.get("chaser", "{}")) == cj,
          "the warm + chaser payloads: the runner's literals == the banked JSONs")
    wprint = re.search(r'print\("warm_payloads", d, "warm_max_tokens", warm\["max_tokens"\], '
                       r'"chaser_max_tokens", chaser\["max_tokens"\]\)', wbody)
    wline = " ".join(["warm_payloads", RIG_PREFIX.rstrip("/"), "warm_max_tokens", str(wj["max_tokens"]),
                      "chaser_max_tokens", str(cj["max_tokens"])])
    check(wprint is not None and wline == rd(LEG / "warm_payloads.txt").strip(),
          "the warm_payloads line == the runner's print form over the JSON values", wline)
    wr = json.loads(rd(LEG / "bat_warm_resp.json"))
    check(wr["usage"]["prompt_tokens"] < P and wr["usage"]["completion_tokens"] == wj["max_tokens"]
          and wr["choices"][0]["finish_reason"] == "length",
          "the warm request: a SUB-CHUNK prompt by the engine's own count, run to its length cap",
          "prompt_tokens={} completion_tokens={}".format(wr["usage"]["prompt_tokens"],
                                                        wr["usage"]["completion_tokens"]))

    # ---- F. THE W14 CLOSE-OUT RECORD ---------------------------------------
    print("  -- the W14 close-out record (the trap's own grep ERE; the as-run recipe's own kernel ERE)")
    recipe = rd(D / "as_run" / "r262_w14_restore.asrun.sh")
    w14p = LEG / "w14_restore.log"
    w14 = [x for x in rd(w14p).split("\n") if x]
    check(all(x.startswith("W14_") for x in w14) and len(w14) == 9,
          "the w14_restore.log: nine W14_ marker lines, nothing else", "{:d} lines".format(len(w14)))
    m = re.search(r'grep -hE "(\^W14_[^"]*)"', runner[runner.index("w14_restore() {"):])
    ere = m.group(1) if m else ""
    a_rows = [x for x in grep_bytes({"pat": ere, "flags": ["-h", "-E"]}, w14p).decode(
        "utf-8", "replace").split("\n") if x]
    b_rows = [x for x in w14 if re.match(ere, x)]
    ridx = [i for i, x in enumerate(ll) if x.startswith("W14_RESTORE rc=")]
    check(ere and a_rows == b_rows == w14 and len(ridx) == 1
          and ll[ridx[0] - len(a_rows):ridx[0]] == a_rows,
          "the trap's marker rows (real grep -E == python) == the whole record, echoed right before W14_RESTORE",
          "{:d} rows".format(len(a_rows)))

    def one(prefix):
        rows = [x for x in w14 if x.startswith(prefix + " ")]
        return rows[0] if len(rows) == 1 else None

    att, set_, srv, hlt, ker, gen, fin = (
        one(p) for p in ("W14_ATTEMPT", "W14_ENGINE_SETTLE", "W14_SERVE_LAUNCHED", "W14_HEALTH_OK",
                         "W14_KERNEL_EVENTS", "W14_GEN_OK", "W14_FINAL"))
    stl = [x for x in w14 if x.startswith("W14_STALE_BATON_DIRS_REMOVED=")]
    bad_rows = [x for x in w14 if x.startswith(("W14_BOOT_STALL", "W14_RESTORE_FAIL", "W14_GEN_FAIL",
                                                "W14_ALREADY_HEALTHY", "W14_ATTEMPT 2"))]
    check(att and stl and set_ and srv and hlt and ker and gen and fin and not bad_rows,
          "every marker once -- ATTEMPT 1, STALE_BATON, ENGINE_SETTLE, SERVE_LAUNCHED, HEALTH_OK, "
          "KERNEL_EVENTS, GEN_OK, FINAL -- and NO stall / fail / retry")
    settle = int(re.search(r"^SETTLE=\$\{ARC_W14_SETTLE:-(\d+)\}", recipe, re.M).group(1))
    sm = re.search(r"^W14_ENGINE_SETTLE (\S+) attempt=(\d+) since_restart=(\d+)s \(no boot inside (\d+)s ", set_)
    if not (att and sm):
        check(False, "the ENGINE-SETTLE lines parse")
        return
    a_ts, set_ts, h_ts = ts(att), ts(sm.group(1)), ts(hlt)
    check(int(sm.group(2)) == 1 and int(sm.group(3)) == int((set_ts - a_ts).total_seconds())
          and int(sm.group(3)) >= settle == int(sm.group(4)) and ts(srv) == set_ts,
          "the ENGINE-SETTLE law: since_restart == settle line - attempt >= the"
          " recipe's SETTLE; the boot at that second",
          "since_restart={}s SETTLE={:d}".format(sm.group(3), settle))
    ev = re.search(r"evidence=(\S+)", fin).group(1)
    evd = D / "closeout" / ev.rsplit("/", 1)[-1]
    check(evd.is_dir() and ("/" + evd.name + "/") in srv,
          "the FINAL evidence dir == the banked closeout dir == the serve log's dir", evd.name)
    kere = re.search(r"grep -cE '([^']+)' \"\$EV/dmesg_new", recipe).group(1)
    kn = int(re.search(r"n=(\d+)", ker).group(1))
    dnew = evd / "dmesg_new.txt"
    a_k = int(grep_bytes({"pat": kere, "flags": ["-c", "-E"]}, dnew).decode("utf-8", "replace").strip() or 0)
    check(kn == a_k == len(re.findall(kere, rd(dnew))) and dnew.stat().st_size == 0,
          "the kernel window: KERNEL_EVENTS n == grep -E over dmesg_new == python; the window file EMPTY",
          "n={} dmesg_new={:d} B".format(kn, dnew.stat().st_size))
    check(ker == rd(evd / "kernel.txt").strip("\n") and stl[0] == rd(evd / "cleanup.txt").strip("\n")
          and gen == rd(evd / "gen.txt").strip("\n"),
          "the evidence files kernel.txt / cleanup.txt / gen.txt == the record's own lines")
    pids = [x for x in rd(evd / "pids_after.txt").split("\n") if x.strip()]
    check(len(pids) == 3 and sum("VLLM::EngineCor" in x for x in pids) == 1
          and sum("VLLM::Worker_TP" in x for x in pids) == 2,
          "the W14 engine's process set after the restore: one EngineCore + two workers", str(len(pids)))
    mt = re.search(r'echo "(W14_RESTORE rc=[^"]*)"', runner)
    rline = ll[ridx[0]] if ridx else ""
    frc = re.search(r"rc=(\d+)", fin).group(1) if fin else ""
    check(mt is not None and fin and frc == "0" and subst(
        mt.group(1).replace("$(date -u +%Y-%m-%dT%H:%M:%SZ)", str(ts(rline).strftime(TS))),
        {"rc": frc, "D": RIG_PREFIX.rstrip("/")}) == rline,
        "the W14_RESTORE line == the runner's echo over the recipe's own FINAL rc", rline[:60])
    begin = re.search(r"^R426_LMC_BEGIN (\S+)", leglog, re.M).group(1)
    stop_t = re.search(r"^R426_W14_STOPPED (\d\d:\d\d:\d\dZ)", leglog, re.M).group(1)
    stopped = datetime.strptime(begin[:10] + "T" + stop_t, TS)
    cellf_end = re.search(r"^R426_CELLF_END (\S+) (\S+)$", leglog, re.M)
    chain = [ts(begin), stopped, ts(cellf_end.group(1)), a_ts, set_ts, h_ts, ts(rline)]
    outage = int((h_ts - stopped).total_seconds())
    check(all(chain[i] <= chain[i + 1] for i in range(len(chain) - 1)) and outage > 0,
          "the timeline: BEGIN <= W14_STOPPED <= CELLF_END <= ATTEMPT <= SETTLE <= HEALTH_OK <= W14_RESTORE",
          "the W14 outage {:d} s = {:d} min {:d} s".format(outage, outage // 60, outage % 60))

    # ---- G. THE GATE CENSUS + THE VERDICT LINE -----------------------------
    print("  -- the gate census (the static invariant, the ': FAIL' lines, every R426_ line classified)")
    a_fail = grep_count(LEG / "leg.log", ": FAIL")
    check(a_fail == len(fail_lines) == 1 and fail_lines[0].startswith("R426_BAT_CONTRACT: FAIL (BROKEN-DEGENERATE"),
          "the ': FAIL' lines of leg.log (real grep == python): exactly ONE, the battery's contract",
          "grep A={:d} list B={:d}".format(a_fail, len(fail_lines)))
    rl = runner.split("\n")
    inc = [i for i, x in enumerate(rl) if "GATE_FAIL=$((GATE_FAIL+1))" in x]
    unpaired = [i + 1 for i in inc if ": FAIL" not in rl[i] and ": FAIL" not in rl[i - 1]]
    check(len(inc) == 75 and not unpaired,
          "the static invariant: every one of the 75 increment sites carries its ': FAIL' echo",
          "unpaired {}".format(unpaired))
    kinds = collections.Counter()
    by_kind = collections.defaultdict(list)
    odd, unowned = [], []
    for head, rest in re.findall(r"^(R426_[A-Z0-9_]+)(.*)$", leglog, re.M):
        if rest.startswith(": FAIL"):
            kind = "FAIL"
        elif head.endswith("_QUIET"):
            kind = "QUIET"
        elif head.endswith("_OK") or (head in ("R426_BAT_NONVACUOUS", "R426_BAT_SIGNATURE")
                                      and not rest.startswith(": ")):
            kind = "OK"
        elif head.endswith(("_RECORD", "_DET", "_XBOOT")) or head == "R426_A_CHURNSCORE":
            kind = "RECORDED"
        elif head.endswith(("_BEGIN", "_END", "_STOPPED")):
            kind = "MARKER"
        elif head == "R426_ORACLE_VERDICT":
            kind = "VERDICT"
        elif head == "R426_NEXT":
            kind = "NEXT"
        else:
            odd.append(head + rest[:30])
            continue
        kinds[kind] += 1
        by_kind[kind].append(head)
        if kind in ("OK", "QUIET", "FAIL") and ('"' + head) not in runner:
            unowned.append(head)
    check(not odd and not unowned and kinds["FAIL"] == 1 and kinds["VERDICT"] == 1 and kinds["NEXT"] == 1,
          "every R426_ line of leg.log classified; every gate's head a quoted literal of the runner",
          " ".join("{}={}".format(k, v) for k, v in sorted(kinds.items())))
    print("     recorded: " + " ".join(by_kind["RECORDED"]))
    print("     markers : " + " ".join(by_kind["MARKER"]))

    # THE VERDICT LINE: the runner's RED template over the census terms
    vm = re.search(r"^R426_ORACLE_VERDICT (GREEN|RED) GATE_FAIL=(\d+) (.+) (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)$",
                   leglog, re.M)
    if not (vm and cellf_end):
        check(False, "the verdict + the CELLF_END lines parse")
        return
    sc, rt_lines = LEG / "serveC_final.log", LEG / "rt_lines.txt"
    p_store = re.search(r'RT_STORE=\$\(grep -c "([^"]+)" "\$D/rt_lines\.txt"', runner).group(1)
    p_load = re.search(r'RT_LOAD=\$\(grep -c "([^"]+)" "\$D/rt_lines\.txt"', runner).group(1)

    def line_x(prefix):
        """the markers line whose HEAD is the prefix itself (followed by a
        NON-WORD char: `p1_acc=240`, `rt_lineage window=`), never a longer
        key sharing the head -- `rt_lineage` is also the head of
        `rt_lineage_lo` / `_hi`, and a re.M prefix search returns the first."""
        for ln in H["markers"].splitlines():
            if re.match(re.escape(prefix) + r"(?![\w])", ln):
                return ln
        return ""

    def tail_of(prefix, key):
        m2 = re.search(key + r"=([A-Z-]*)$", line_x(prefix))
        return m2.group(1) if m2 else ""

    sc_raw = raw(sc)
    exthr_a = grep_count(sc, "External prefix cache hit rate") - grep_count(sc, "External prefix cache hit rate: 0.0%")
    exthr_b = len([x for x in re.findall(r"External prefix cache hit rate: [0-9.]+%", sc_raw)
                   if not x.endswith(": 0.0%")])
    cc = ml("churn_class")
    idv = ("HELD" if "contract=HELD" in cc and "term=p2-completed" in cc else
           ("HELD-CAPPED" if "contract=HELD" in cc and "term=p2-capped" in cc else "OPEN"))
    # the runner's `grep -o "class=[A-Z]*$"` captures the class= prefix itself
    # (the verdict reads _mtp=class=RECOVERED_, never _mtp=RECOVERED_)
    mtp_v = re.search(r"class=[A-Z]*$", line_x("p1_acc")).group(0)
    rep_v = re.search(r"class=[A-Z]*$", line_x("rep_guard")).group(0)
    fc, r21, fr, ur, rtc = (census(n) for n in
                            ("fm_census", "r421_census", "fmreg_census", "unreg_census", "rt_census"))
    fw, k43, cg, cl = (census(n) for n in ("fmwrap_seat", "r43_presence_c", "chunk_gate", "chunk_load"))
    check(ur.get("shadow_fallback") == str(grep_count(sc, grab_gcount("UNREG_C")))
          and grep_count(sc, grab_gcount("SEEDDROP_C")) == 0 and "R426_C_SEEDDROP_QUIET" in leglog
          and (exthr_a > 0) == (exthr_b > 0) and ("R426_C_EXTHR_OK" in leglog) == (exthr_a > 0)
          and rtc.get("store", "").split("_")[0] == str(grep_count(rt_lines, p_store))
          and rtc.get("load", "").split("_")[0] == str(grep_count(rt_lines, p_load)),
          "the verdict's grep-sourced terms re-read: UNREG, SEEDDROP (zero), EXTHR (non-zero), rt store / load lines",
          "unreg={} exthr A={:d} B={:d} rt_store={} rt_load={}".format(
              ur.get("shadow_fallback"), exthr_a, exthr_b, grep_count(rt_lines, p_store),
              grep_count(rt_lines, p_load)))
    vals = {
        "GATE_FAIL": vm.group(2),
        "FM2_CLN": fc.get("clean"), "FM2_N3B": fc.get("concurrent_writer"), "FM2_TOT": fc.get("fm2"),
        "FM2_SEAM": fc.get("seam"), "FM2_NZN": fc.get("nz"), "FM2_NULL": fc.get("nullblk"),
        "FM3_CLN": fc.get("clean3"), "FM3_TOT": fc.get("fm3"), "FM3_NULL": fc.get("nullblk3"),
        "R421_HOOK": r21.get("hook_ok"), "R421_WRAP": r21.get("wrap"), "R421_WALK": r21.get("walk"),
        "R421_WALK_EC": r21.get("walk_enginecore"), "R421_HM_OK": r21.get("hybrid_ok"),
        "R421_IDX11": r21.get("idx11"), "FMREG_TOT": fr.get("tot"),
        "UNREG_C": str(grep_count(sc, grab_gcount("UNREG_C"))),
        "MTP_CLS_C": mtp_v, "REP_CLS": rep_v,
        "RT_HITS": rtc.get("hit"), "RT_MISS": rtc.get("miss"), "RT_ROWS": rtc.get("rows"),
        "RT_ZHIT": rtc.get("zero_hit"),
        "RT_STORE": str(grep_count(rt_lines, p_store)), "RT_LOAD": str(grep_count(rt_lines, p_load)),
        "RTLG_CLS": tail_of("rt_lineage", "lineage"), "BATV_CLS": vfield(bv, "contract"),
        "CP_CLS": cg.get("win"), "CL_CLS": cl.get("cls"), "CELLF_V": cellf_end.group(2), "IDV_CLS": idv,
        "FMW": fw.get("instance"), "FMSM": fw.get("module"), "FMSP": fw.get("pending"),
        "LOADS2_C": loads2, "KVF_C": k43.get("kvfmt"), "KVFF_C": k43.get("form"), "XFERP_C": k43.get("xfer"),
        "SEEDDROP_C": str(grep_count(sc, grab_gcount("SEEDDROP_C"))),
        "EXTHR_OKV_C": "1" if exthr_a > 0 else "0",
    }
    vt = echo("R426_ORACLE_VERDICT RED")
    composed = vt.replace("$(date -u +%Y-%m-%dT%H:%M:%SZ)", vm.group(4)) if vt else ""
    got_line = subst(composed, vals) if composed else ""
    banked_line = vm.group(0)
    d0 = next((k for k in range(min(len(got_line), len(banked_line)))
               if got_line[k] != banked_line[k]), None)
    vdetail = ("colour={} GATE_FAIL={} identical {:d} bytes".format(
                   vm.group(1), vm.group(2), len(banked_line))
               if got_line and d0 is None else
               "colour={} GATE_FAIL={} at={} got={!r} want={!r}".format(
                   vm.group(1), vm.group(2), d0,
                   (got_line or "")[max(0, (d0 or 0) - 30):(d0 or 0) + 30],
                   banked_line[max(0, (d0 or 0) - 30):(d0 or 0) + 30]))
    check(got_line and got_line == banked_line,
          "THE VERDICT LINE == the runner's RED template over {:d} census terms".format(len(vals)),
          vdetail)
    check((vm.group(1) == "RED") == (int(vm.group(2)) > 0) and int(vm.group(2)) == a_fail
          and ts(cellf_end.group(1)) <= ts(vm.group(4)) <= a_ts,
          "the verdict colour == GATE_FAIL > 0 == the FAIL-line count; its stamp"
          " sits between CELLF_END and the restore")
    nt = echo("R426_NEXT: read the corpora FIRST")
    nxt = re.search(r"^R426_NEXT: .*$", leglog, re.M)
    check(nt is not None and nxt is not None and nt.replace("$D", RIG_PREFIX.rstrip("/")) == nxt.group(0),
          "the R426_NEXT line == the runner's RED-branch literal")
