import ast
import collections
import hashlib
import json
import math
import re
import sys
import unicodedata
import zlib

# THE ORACLE READER: the r426 classifier defs carried VERBATIM (REP_DOM
# .. capped), then the r427 record layer -- every completion (the r425
# .out record form OR the raw API JSON) graded on ONE scale. KNOWN = the
# probe's known answer. Voters = grade >= 1 with a stated value; the
# answer term is the MAJORITY over voters. The r426 banked pair md5s +
# the two r426 degenerate text md5s are the CROSS-BOOT REPRO terms
# (recorded, never gates); PRIOR is the r426 degenerate census carried as
# context, derived from the r426 bank never typed.
REP_DOM = 0.25
REP_ZR = 0.10
def rep_guard(text):
    best = 0
    cur = 0
    prev = None
    for ch in text:
        if ch == prev:
            cur += 1
        else:
            cur = 1
        prev = ch
        if cur > best:
            best = cur
    n = len(text)
    dom = best / n if n else 0.0
    grams = {}
    for i in range(n - 3):
        g = text[i:i + 4]
        grams[g] = grams.get(g, 0) + 1
    if grams:
        top = max(grams.values()) / (n - 3)
        if top > dom:
            dom = top
    data = text.encode("utf-8", errors="replace")
    zr = len(zlib.compress(data, 9)) / len(data) if data else 1.0
    return dom, zr
def is_rep(text):
    dom, zr = rep_guard(text)
    return dom >= REP_DOM or zr < REP_ZR
def extract(line):
    i = line.find("FULL ")
    s = line[i + 5:] if i >= 0 else line
    q = chr(39)
    if s.startswith(q):
        s = s[1:]
    if s.endswith(q):
        s = s[:-1]
    return s
def sclass(ch):
    o = ord(ch)
    if o < 128:
        return "A"
    try:
        name = unicodedata.name(ch)
    except ValueError:
        return "O"
    if "LATIN" in name:
        return "L"
    for k in ("CJK", "HIRAGANA", "KATAKANA", "HANGUL", "YI", "TANGUT"):
        if k in name:
            return "C"
    for k, tag in (("ARABIC", "R"), ("CYRILLIC", "Y"),
                   ("GREEK", "G"), ("HEBREW", "H")):
        if k in name:
            return tag
    for k in ("THAI", "LAO", "DEVANAGARI"):
        if k in name:
            return "T"
    return "O"
def metrics(text):
    seq = []
    for ch in text:
        s = sclass(ch)
        if s != "A":
            seq.append(s)
    trans = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
    return len(seq), len(set(seq)), trans
def answer(text):
    best = None
    cur = ""
    for ch in text:
        if "0" <= ch <= "9":
            cur = cur + ch
        else:
            if cur:
                best = cur
            cur = ""
    if cur:
        best = cur
    return best
NUM = r"(?![0-9])(?!\s*[-+/]\s*[0-9])(?!\s*\*(?!\*))"
CA = r"(?:count is[:*\s]{0,10}(?P<c_count>\d{3,6})"
CB = r"|number of (?:items|integers|lines|entries)[^\n\d]{0,12}?is[:*\s=]{0,10}(?P<c_num>\d{3,6})"
CC = r"|answer[:*.\s]{0,12}(?P<c_ans>\d{3,6})"
CD = r"|=\s*\**\s*(?P<c_eq>\d{3,6})"
CE = r"|^[ \t]*\**(?P<c_line>\d{3,6})\**[ \t]*\.?[ \t]*$)"
CUE = re.compile(CA + NUM + CB + NUM + CC + NUM + CD + NUM + CE, re.M | re.I)


def stated(text):
    last = None
    for m in CUE.finditer(text):
        for name in ("c_count", "c_num", "c_ans", "c_eq", "c_line"):
            g = m.group(name)
            if g is not None:
                last = int(g)
    return last


def body(line):
    i = line.find("FULL ")
    return line[i + 5:] if i >= 0 else ""


def decode(line):
    try:
        t = ast.literal_eval(body(line))
    except (ValueError, SyntaxError):
        return None
    return t if isinstance(t, str) else None


def ctof(ok):
    m = re.search(r"completion_tokens (\d+)", ok)
    return int(m.group(1)) if m else -1


def capped(ok, ct, cap):
    i = ok.find("finish ")
    if i >= 0:
        w = ok[i + 7:].split()
        return bool(w) and w[0] == "length"
    return ct >= cap


CAP = 1024
KNOWN = 1400
P1_MD5 = "2fa1e600775a36a4f1050d2926bb516a"
P2_MD5 = "68724289fb7f208766f0e363b1443575"
L4_MD5 = "e5a6efa97f67629de06f491f89e88e3d"
LS2_MD5 = "eb9608d24d0d0c23e0c480ed29607a59"
PRIOR = (
    "contract=BROKEN-DEGENERATE why=deg_n=0_deg_l=2 parsed_n=10 parsed_l=11 "
    "nat_det=NONDET nat_fd=1 ld_det=NONDET ld_fd=1 x_det=NONDET x_fd=1 known_n=9 "
    "known_l=8 maj_n=1400 maj_l=1400 deg_n=0 deg_l=2 cap_n=3 cap_l=6 sigbad=0"
)
EXP = {"C": (21, 21), "FISHER": (17, 17), "ISO": (4, 4)}


def md5(t):
    return hashlib.md5(t.encode("utf-8", "replace")).hexdigest()


def na(v):
    return "NA" if v is None else str(v)


def why_json(path, tag):
    # an unreadable record NAMES itself: an API error body carries its message
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            r = json.load(fh)
        if isinstance(r, dict):
            print("oracle_err {} {} {} {}".format(tag, r.get("object") or "-", r.get("code") or "-",
                                                   str(r.get("message")).replace("\n", " ")[:240]))
            return
    except (OSError, ValueError):
        pass
    print("oracle_err {} unreadable-json {}".format(tag, path))


def read_json(path):
    # the RAW API response; a record without a choice + usage is UNREADABLE
    # (an error body is never a parsed completion)
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            r = json.load(fh)
        if not isinstance(r, dict) or not isinstance(r.get("usage"), dict):
            return None
        c = r["choices"][0]
        if not isinstance(c, dict):
            return None
        u = r["usage"]
        lp = c.get("logprobs") or {}
        if not isinstance(lp, dict):
            lp = {}
        tl = lp.get("token_logprobs") or []
    except (OSError, ValueError, AttributeError, IndexError, TypeError, KeyError):
        return None
    return {"src": "json", "text": c.get("text") or "", "finish": c.get("finish_reason") or "",
            "ct": u.get("completion_tokens"), "pt": u.get("prompt_tokens"),
            "nan": sum([1 for v in tl if isinstance(v, float) and math.isnan(v)]),
            "ids": [str(x) for x in (lp.get("tokens") or [])],
            "tops": lp.get("top_logprobs") or [], "ok": ""}


def read_out(path, tag):
    ok = None
    full = None
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for ln in fh.read().split("\n"):
                if ln.startswith(tag + "_OK "):
                    ok = ln
                elif ln.startswith(tag + "_FULL "):
                    full = ln
    except OSError:
        return None
    if ok is None or full is None:
        return None
    m = re.search(r"prompt_tokens (\d+)", ok)
    if m is None:
        return None
    q = decode(full)
    p = extract(full)
    n = re.search(r"LP_NAN (\d+)", ok)
    return {"src": "out", "text": q if q is not None else p, "finish": "", "ct": ctof(ok),
            "pt": int(m.group(1)), "nan": int(n.group(1)) if n else 0,
            "ids": [], "tops": [], "ok": ok}


def read_rec(path, tag):
    if path.endswith(".json"):
        r = read_json(path)
        if r is None:
            why_json(path, tag)
        return r
    r = read_out(path, tag)
    if r is None:
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                head = fh.read(240).replace("\n", " ")
        except OSError:
            head = "missing"
        print("oracle_err {} {}".format(tag, head or "empty"))
    return r


def grade(r):
    if r is None:
        return None
    text = r["text"]
    ct = r["ct"] if isinstance(r.get("ct"), int) else -1
    rep = is_rep(text)
    na_, d, t = metrics(text)
    coh = t < 8 and d <= 2
    fin = ""
    if r["src"] == "out":
        i = r["ok"].find("finish ")
        if i >= 0:
            w = r["ok"][i + 7:].split()
            fin = w[0] if w else ""
        capd = capped(r["ok"], ct, CAP)
    else:
        fin = r["finish"]
        capd = fin == "length" or (fin == "" and ct >= CAP)
    st = stated(text)
    if rep or not coh:
        g = 0
    elif fin == "stop" and st is not None and not capd:
        g = 2
    else:
        g = 1
    dom, zr = rep_guard(text)
    r.update(fin=fin, ctv=ct, capd=bool(capd), st=st, ans=answer(text), g=g, dom=dom, zr=zr,
             cls="repetition" if rep else ("coherent" if coh else "salad"))
    return r


def rline(tag, r):
    if r is None:
        return "oracle {} ok=0 src=unreadable".format(tag)
    tm = md5(r["text"])
    im = hashlib.md5(",".join(r["ids"]).encode("utf-8", "replace")).hexdigest()[:12] if r["ids"] else "-"
    return ("oracle {} ok=1 src={} finish={} ct={} pt={} cls={} rep={}/{} answer={} stated={} "
            "grade={} nan={} n_ids={} ids_md5={} text_md5={} p1={} p2={}".format(
                tag, r["src"], r["fin"] or "-", r["ctv"], r["pt"], r["cls"], round(r["dom"], 4),
                round(r["zr"], 4), na(r["ans"]), na(r["st"]), r["g"], r["nan"], len(r["ids"]),
                im, tm, "match" if tm == P1_MD5 else "differ",
                "match" if tm == P2_MD5 else "differ"))


def pop_det(recs):
    ids = [r["ids"] for r in recs if r and r["ids"]]
    if len(ids) < 2:
        return "NA", -1
    if all(i == ids[0] for i in ids):
        return "DET", -1
    m = min([len(i) for i in ids])
    p = 0
    while p < m and all(i[p] == ids[0][p] for i in ids):
        p += 1
    return ("TAIL-DET" if p >= 0.9 * m else "NONDET"), p


def margin(r, p):
    tops = (r or {}).get("tops") or []
    if p < 0 or p >= len(tops) or not isinstance(tops[p], dict) or not tops[p]:
        return "-"
    v = sorted(tops[p].values(), reverse=True)
    return round(v[0] - v[1], 4) if len(v) >= 2 else "1tok"


def fd_line(name, pairs, p):
    if p < 0:
        return
    cells = ["{}={}".format(tag, margin(r, p)) for tag, r in pairs]
    print("oracle_fd {} idx={} {}".format(name, p, " ".join(cells)))


def iv(c, k):
    return int(c.get(k, "-1"))


def read_census(path):
    c = {}
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for ln in fh.read().split("\n"):
                if not ln.startswith("chunk_census "):
                    continue
                f = ln.split()
                d = {}
                for kv in f[2:]:
                    if "=" in kv:
                        k, v = kv.split("=", 1)
                        d[k] = v
                c[f[1]] = d
    except OSError:
        pass
    return c


def sig(cls, c):
    if c is None:
        return "MISSING"
    if cls == "nat":
        return "OK" if iv(c, "loads") == 0 and iv(c, "fm3") == 0 else "BAD"
    return "OK" if iv(c, "loads") >= 1 and iv(c, "fm3") >= 1 and iv(c, "loadbad") == 0 else "BAD"


def majority(pop):
    votes = [r["st"] for r in pop if r["g"] >= 1 and r["st"] is not None]
    top = sorted(collections.Counter(votes).items(), key=lambda kv: (-kv[1], kv[0]))
    if not top:
        return "NA", 0
    if len(top) > 1 and top[0][1] == top[1][1]:
        return "TIE({},{})".format(top[0][0], top[1][0]), len(votes)
    return str(top[0][0]), len(votes)


def load_manifest(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for ln in fh.read().split("\n"):
            if ln.strip():
                tag, cls, mode_, p = ln.split("\t")
                rows.append((tag, cls, mode_, p))
    return rows


def fisher_p(k1, n1, k2, n2):
    # the one-sided hypergeometric tail: conditioning on the pooled
    # degenerate count T, P(X >= k1) for X ~ Hypergeom(n1+n2, T, n1).
    # At or below the null expectation the enrichment is absent (p=1).
    t = k1 + k2
    if t == 0 or k1 * n2 <= k2 * n1:
        return 1.0
    num = 0
    for k in range(k1, min(t, n1) + 1):
        num += math.comb(n1, k) * math.comb(n2, t - k)
    return num / math.comb(n1 + n2, t)


def tmd5(recs, tag):
    for t, c, m, r in recs:
        if t == tag and r is not None:
            return md5(r["text"])
    return "NA"


def repro(recs, tag, want):
    got = tmd5(recs, tag)
    if got == "NA" or want == "NA":
        return "NA"
    return "match" if got == want else "differ"


def battery(census_path, manifest):
    cen = read_census(census_path)
    recs = []
    for tag, cls, mode_, path in load_manifest(manifest):
        r = grade(read_rec(path, tag))
        recs.append((tag, cls, mode_, r))
        print(rline(tag, r))
    sigbad = []
    for tag, cls, mode_, r in recs:
        c = cen.get(tag)
        s = sig(cls, c)
        print("battery_sig {} {} loads={} fm3={} loadbad={} stored={} fm2={} sig={}".format(
            tag, cls, c.get("loads", "NA") if c else "NA", c.get("fm3", "NA") if c else "NA",
            c.get("loadbad", "NA") if c else "NA", c.get("stored", "NA") if c else "NA",
            c.get("fm2", "NA") if c else "NA", s))
        if s != "OK":
            sigbad.append(tag)
    nat = [x for x in recs if x[1] == "nat"]
    ldr = [x for x in recs if x[1] == "ld"]
    n_ok = [x[3] for x in nat if x[3] is not None]
    l_ok = [x[3] for x in ldr if x[3] is not None]
    unread = [x[0] for x in recs if x[3] is None]
    # THE FISHER POPULATION (mode != iso) + THE ISOLATION CENSUS (mode == iso)
    n_f = [x[3] for x in nat if x[2] != "iso" and x[3] is not None]
    l_f = [x[3] for x in ldr if x[2] != "iso" and x[3] is not None]
    n_i = [x[3] for x in nat if x[2] == "iso" and x[3] is not None]
    l_i = [x[3] for x in ldr if x[2] == "iso" and x[3] is not None]
    deg_n = sum([1 for r in n_f if r["g"] == 0])
    deg_l = sum([1 for r in l_f if r["g"] == 0])
    iso_n_deg = sum([1 for r in n_i if r["g"] == 0])
    iso_l_deg = sum([1 for r in l_i if r["g"] == 0])
    fp = round(fisher_p(deg_l, len(l_f), deg_n, len(n_f)), 4)
    ip = round(fisher_p(iso_l_deg, len(l_i), iso_n_deg, len(n_i)), 4)
    cap_n = sum([1 for r in n_ok if r["capd"]])
    cap_l = sum([1 for r in l_ok if r["capd"]])
    kn_n = sum([1 for r in n_ok if r["st"] == KNOWN])
    kn_l = sum([1 for r in l_ok if r["st"] == KNOWN])
    maj_n, vn = majority(n_ok)
    maj_l, vl = majority(l_ok)
    # the token-level determinism classes cover every greedy-ids carrier
    # (the Fisher greedy rows AND the iso rows)
    gn = [x for x in nat if x[2] != "sampled" and x[3] and x[3]["ids"]]
    gl = [x for x in ldr if x[2] != "sampled" and x[3] and x[3]["ids"]]
    gnr = [x[3] for x in gn]
    glr = [x[3] for x in gl]
    nd, nfd = pop_det(gnr)
    ld_, lfd = pop_det(glr)
    xd, xfd = pop_det(gnr + glr)
    deg_an = sum([1 for r in n_ok if r["g"] == 0])
    deg_al = sum([1 for r in l_ok if r["g"] == 0])
    print("battery_pop nat n={} parsed={} degenerate={} capped={} known={} maj={} voters={}".format(
        len(nat), len(n_ok), deg_an, cap_n, kn_n, maj_n, vn))
    print("battery_pop ld n={} parsed={} degenerate={} capped={} known={} maj={} voters={}".format(
        len(ldr), len(l_ok), deg_al, cap_l, kn_l, maj_l, vl))
    print("battery_fisher nat={}/{} ld={}/{} p={} (one-sided: the loaded-side degenerate "
          "enrichment; convicts only at p < 0.05)".format(deg_n, len(n_f), deg_l, len(l_f), fp))
    print("battery_iso nat={}/{} ld={}/{} p={} (the R*L vs R*N repeats: a deterministic "
          "loaded-content class reads 4/0)".format(iso_n_deg, len(n_i), iso_l_deg, len(l_i), ip))
    print("battery_prior " + PRIOR)
    print("r426_repro L4={} LS2={} (the r426 banked degenerate texts vs THIS boot: match = the "
          "same degenerate trajectory across boots)".format(
              repro(recs, "L4", L4_MD5), repro(recs, "LS2", LS2_MD5)))
    print("battery_det nat_greedy={}:{} ld_greedy={}:{} cross_greedy={}:{}".format(nd, nfd, ld_, lfd, xd, xfd))
    fd_line("nat_greedy", [(x[0], x[3]) for x in gn], nfd)
    fd_line("ld_greedy", [(x[0], x[3]) for x in gl], lfd)
    fd_line("cross_greedy", [(x[0], x[3]) for x in gn + gl], xfd)
    exp_n, exp_l = EXP["C"]
    exp_fn, exp_fl = EXP["FISHER"]
    if unread or len(n_ok) != exp_n or len(l_ok) != exp_l \
            or len(n_f) != exp_fn or len(l_f) != exp_fl or len(n_i) != 4 or len(l_i) != 4:
        cls = "UNREADABLE"
        why = "unread={} parsed_n={}/{} parsed_l={}/{} fisher_n={}/{} fisher_l={}/{} iso={}/{}".format(
            ",".join(unread) or "-", len(n_ok), exp_n, len(l_ok), exp_l, len(n_f), exp_fn,
            len(l_f), exp_fl, len(n_i), len(l_i))
    elif sigbad:
        cls = "SIGNATURE-BROKEN"
        why = "sigbad=" + ",".join(sigbad)
    elif iso_l_deg == len(l_i) and iso_n_deg == 0 and len(l_i) >= 3:
        cls = "ISOLATION-CONVICTED"
        why = "the L4 class isolated: {}/{} loaded repeats degenerate, {}/{} native".format(
            iso_l_deg, len(l_i), iso_n_deg, len(n_i))
    elif deg_l > deg_n and fp < 0.05:
        cls = "BROKEN-DEGENERATE-RATE"
        why = "deg_n={}/{} deg_l={}/{} p={}".format(deg_n, len(n_f), deg_l, len(l_f), fp)
    elif not any(r["g"] >= 1 for r in n_ok):
        cls = "ORACLE-UNSTABLE"
        why = "no coherent native record"
    elif maj_l == str(KNOWN) and kn_l >= 1 and kn_l >= kn_n:
        cls = "HELD-KNOWN"
        why = "the loaded majority states the known answer"
    elif kn_l / len(l_ok) < kn_n / len(n_ok) - 0.15:
        cls = "BROKEN-INFERIOR"
        why = "known ld {}/{} < nat {}/{}".format(kn_l, len(l_ok), kn_n, len(n_ok))
    else:
        cls = "HELD-NONINF"
        why = "the loaded side is not inferior to native (majority {} vs {})".format(maj_l, maj_n)
    print("battery_verdict contract={} why={} parsed_n={} parsed_l={} fisher_n={} fisher_l={} "
          "iso_n={} iso_l={} deg_n={} deg_l={} iso_n_deg={} iso_l_deg={} fisher_p={} iso_p={} "
          "r426_l4={} r426_ls2={} nat_det={} nat_fd={} ld_det={} ld_fd={} x_det={} x_fd={} "
          "known_n={} known_l={} maj_n={} maj_l={} cap_n={} cap_l={} sigbad={}".format(
              cls, why.replace(" ", "_"), len(n_ok), len(l_ok), len(n_f), len(l_f), len(n_i),
              len(l_i), deg_n, deg_l, iso_n_deg, iso_l_deg, fp, ip,
              repro(recs, "L4", L4_MD5), repro(recs, "LS2", LS2_MD5),
              nd, nfd, ld_, lfd, xd, xfd, kn_n, kn_l, maj_n, maj_l, cap_n, cap_l,
              ",".join(sigbad) or "0"))
    sys.exit(0 if cls.startswith("HELD") else 1)


mode = sys.argv[1]
if mode == "X":
    for tag, path in (("CHURN1", sys.argv[2]), ("CHURN2", sys.argv[3])):
        print(rline(tag, grade(read_rec(path, tag))))
    sys.exit(0)
if mode == "C":
    battery(sys.argv[2], sys.argv[3])
sys.exit(2)
