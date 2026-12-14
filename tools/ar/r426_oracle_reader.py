"""r426 -- THE ORACLE READER text (the robust-answer battery's record layer).

The heredoc python below is spliced VERBATIM into the r426 runner as the body
of its ``oracle_read`` shell function. The generator fills ``@@DEFS@@`` with
the r425 ``contract_class`` classifier definitions extracted BYTE-IDENTICAL
from the r425 runner (REP_DOM .. capped -- the twin law: one grading scale,
the r425 pair classifier and the r426 battery never disagree on a record),
and the constants (CAP, KNOWN, the two r425 text md5s derived from the bank
pair, the expected record counts) from the r425 bank BEFORE emitting.

ONE record scale (the r425 classes, unchanged):
  grade 0  degenerate: repetition (rep_guard), or not coherent (script
           transitions >= 8 or > 2 script categories)
  grade 1  coherent
  grade 2  coherent AND finish stop AND a stated value AND not capped
Voters = grade >= 1 records with a stated value. The answer term is the
MAJORITY over voters (ties -> TIE(a,b)), never a single native read -- the
r425 lesson: the native pass stated 1001 on one boot, 1400 on another.

Modes (argv):  X <p1.out> <p2.out>            the twin proof over the r425 pair
               C <census.txt> <manifest>      the cell-C battery (exit 0 iff
                                             the contract class is HELD-*)
               F <manifest> <ref> <cmaj>      the LMC-off cell F (exit 0 iff
                                             every record parsed, the greedy
                                             natives non-degenerate, no nan)
A manifest line: tag<TAB>nat|ld<TAB>greedy|sampled<TAB>path (.json = the raw
API response, anything else = the r425 .out record form).
"""

ORACLE_PY = r'''import ast
import collections
import hashlib
import json
import math
import re
import sys
import unicodedata
import zlib

# THE ORACLE READER: the r425 content-contract classifier defs carried
# VERBATIM (REP_DOM .. capped), then the r426 record layer -- every
# completion (the r425 .out record form OR the raw API JSON) graded on
# ONE scale. KNOWN = the probe's known answer. Voters = grade >= 1 with a
# stated value; the answer term is the MAJORITY over voters.
@@DEFS@@
CAP = @@CAP@@
KNOWN = @@KNOWN@@
P1_MD5 = "@@P1_MD5@@"
P2_MD5 = "@@P2_MD5@@"
EXP = {"C": (@@EXP_N@@, @@EXP_L@@), "F": (@@EXP_F@@, 0)}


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
            for l in fh.read().split("\n"):
                if l.startswith(tag + "_OK "):
                    ok = l
                elif l.startswith(tag + "_FULL "):
                    full = l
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
    if r["ids"]:
        im = hashlib.md5(",".join(r["ids"]).encode("utf-8", "replace")).hexdigest()[:12]
    else:
        im = "-"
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
            for l in fh.read().split("\n"):
                if not l.startswith("chunk_census "):
                    continue
                f = l.split()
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
        for l in fh.read().split("\n"):
            if l.strip():
                tag, cls, mode_, p = l.split("\t")
                rows.append((tag, cls, mode_, p))
    return rows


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
    gn = [x for x in nat if x[2] == "greedy" and x[3] and x[3]["ids"]]
    gl = [x for x in ldr if x[2] == "greedy" and x[3] and x[3]["ids"]]
    gnr = [x[3] for x in gn]
    glr = [x[3] for x in gl]
    deg_n = sum([1 for r in n_ok if r["g"] == 0])
    deg_l = sum([1 for r in l_ok if r["g"] == 0])
    cap_n = sum([1 for r in n_ok if r["capd"]])
    cap_l = sum([1 for r in l_ok if r["capd"]])
    kn_n = sum([1 for r in n_ok if r["st"] == KNOWN])
    kn_l = sum([1 for r in l_ok if r["st"] == KNOWN])
    maj_n, vn = majority(n_ok)
    maj_l, vl = majority(l_ok)
    nd, nfd = pop_det(gnr)
    ld_, lfd = pop_det(glr)
    xd, xfd = pop_det(gnr + glr)
    print("battery_pop nat n={} parsed={} degenerate={} capped={} known={} maj={} voters={}".format(
        len(nat), len(n_ok), deg_n, cap_n, kn_n, maj_n, vn))
    print("battery_pop ld n={} parsed={} degenerate={} capped={} known={} maj={} voters={}".format(
        len(ldr), len(l_ok), deg_l, cap_l, kn_l, maj_l, vl))
    print("battery_det nat_greedy={}:{} ld_greedy={}:{} cross_greedy={}:{}".format(nd, nfd, ld_, lfd, xd, xfd))
    fd_line("nat_greedy", [(x[0], x[3]) for x in gn], nfd)
    fd_line("ld_greedy", [(x[0], x[3]) for x in gl], lfd)
    fd_line("cross_greedy", [(x[0], x[3]) for x in gn + gl], xfd)
    exp_n, exp_l = EXP["C"]
    if unread or len(n_ok) != exp_n or len(l_ok) != exp_l:
        cls = "UNREADABLE"
        why = "unread={} parsed_n={}/{} parsed_l={}/{}".format(
            ",".join(unread) or "-", len(n_ok), exp_n, len(l_ok), exp_l)
    elif sigbad:
        cls = "SIGNATURE-BROKEN"
        why = "sigbad=" + ",".join(sigbad)
    elif deg_l > deg_n or (any(r["g"] == 0 for r in glr) and all(r["g"] >= 1 for r in gnr)):
        cls = "BROKEN-DEGENERATE"
        why = "deg_n={} deg_l={}".format(deg_n, deg_l)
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
    print("battery_verdict contract={} why={} parsed_n={} parsed_l={} nat_det={} nat_fd={} "
          "ld_det={} ld_fd={} x_det={} x_fd={} known_n={} known_l={} maj_n={} maj_l={} "
          "deg_n={} deg_l={} cap_n={} cap_l={} sigbad={}".format(
              cls, why.replace(" ", "_"), len(n_ok), len(l_ok), nd, nfd, ld_, lfd, xd, xfd,
              kn_n, kn_l, maj_n, maj_l, deg_n, deg_l, cap_n, cap_l, ",".join(sigbad) or "0"))
    sys.exit(0 if cls.startswith("HELD") else 1)


def cellf(manifest, ref, cmaj):
    recs = []
    for tag, cls, mode_, path in load_manifest(manifest):
        r = grade(read_rec(path, tag))
        recs.append((tag, mode_, r))
        print(rline(tag, r))
    ok = [x[2] for x in recs if x[2] is not None]
    exp_n, _ = EXP["F"]
    deg = sum([1 for r in ok if r["g"] == 0])
    cap = sum([1 for r in ok if r["capd"]])
    nan = sum([r["nan"] for r in ok])
    gd = {x[0]: x[2] for x in recs if x[1] == "greedy" and x[2] and x[2]["ids"]}
    grec = [x[2] for x in recs if x[1] == "greedy" and x[2] is not None]
    gdeg = sum([1 for r in grec if r["g"] == 0])
    cref = []
    for t, c, m, p in load_manifest(ref):
        if c == "nat" and m == "greedy":
            r = grade(read_rec(p, t))
            if r and r["ids"]:
                cref.append((t, r))
    wd, wfd = pop_det([gd[t] for t in ("F0", "F0b") if t in gd])
    sd, sfd = pop_det([gd[t] for t in ("F0", "F1") if t in gd])
    ordered = cref + [(t, gd[t]) for t in sorted(gd)]
    xbd, xbfd = pop_det([r for t, r in ordered])
    cd, cfd = pop_det([r for t, r in cref])
    maj, voters = majority(ok)
    kn = sum([1 for r in ok if r["st"] == KNOWN])
    print("f_det warm={}:{} salt={}:{} xboot={}:{} cellc_greedy={}:{}".format(wd, wfd, sd, sfd, xbd, xbfd, cd, cfd))
    fd_line("xboot", ordered, xbfd)
    fd_line("f_warm", [("F0", gd["F0"]), ("F0b", gd["F0b"])] if "F0" in gd and "F0b" in gd else [], wfd)
    fd_line("f_salt", [("F0", gd["F0"]), ("F1", gd["F1"])] if "F0" in gd and "F1" in gd else [], sfd)
    print("f_verdict parsed={} expected={} degenerate={} greedy_degenerate={} capped={} nan={} "
          "known={} majority={} voters={} cellc_maj={} warm={} wfd={} salt={} sfd={} xboot={} "
          "xbfd={} cellc_det={} cellc_fd={}".format(
              len(ok), exp_n, deg, gdeg, cap, nan, kn, maj, voters, cmaj, wd, wfd, sd, sfd,
              xbd, xbfd, cd, cfd))
    sys.exit(0 if (len(ok) == exp_n and gdeg == 0 and nan == 0) else 1)


mode = sys.argv[1]
if mode == "X":
    for tag, path in (("CHURN1", sys.argv[2]), ("CHURN2", sys.argv[3])):
        print(rline(tag, grade(read_out(path, tag))))
    sys.exit(0)
if mode == "C":
    battery(sys.argv[2], sys.argv[3])
if mode == "F":
    cellf(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "NA")
sys.exit(2)
'''
