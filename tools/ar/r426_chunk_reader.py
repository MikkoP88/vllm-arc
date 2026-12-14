"""r426 -- THE CHUNK READER text (the adapter chunk-accounting answer).

The heredoc python below is spliced VERBATIM into the r426 runner as the body
of its ``chunk_read`` shell function. The generator (r426_make_runner.py)
fills the four derived constants -- the page P, the scheduler batch B, the
load k-set KS, the interlock census ILK -- from the r425 bank BEFORE emitting,
and proves the reader over the REAL bank slices (the as-run window class
ILK+PLAN; the synthetic clean window EXACT) beside an independent census of
its own.

THE LAW (bank-verified, results/2026-12-13-p77-r425-lmc-cells): for a COLD
request the LMCache "Stored N out of total T" line carries the CHUNK SIZE N
(tokens in that transfer), never a cumulative offset -- and T the CHUNK's
own total, T==N on every banked line. The cold 14,931-token probe prints
idx {8064, 4608, 1152, 1152} + attn the same + mamba {1152, 1152} per
worker -- ten lines, twenty for the pair. ``plan`` reproduces the banked
shapes (the cold probe + the interlock: the FIRST-REQUEST WARMUP's own
max-batch stage, its stores the window's ILK half -- the fork file's lorem
x max(2, mnbt//5+1) prompt chars on the stage's own done line, its store
shape plan(N, 0) over the stage's page count). The tier is read off bytes
per token: the banked lines sit in three clusters (~330 / ~5200 / ~14000
bytes per token) and the cuts at 1000 / 10000 separate them with margin.

CLI (one argument, the record path optional):
  chunk_read <tag>=pre:<slice>             the window BEFORE the pass-1 mark
  chunk_read <tag>=plan:<slice>:<rec>      the pass-1 window vs plan(pt, ct)
  chunk_read <tag>=free:<slice>            a battery window -- census only
  chunk_read load:<lines>                  the load term over a load capture
Every run exits 0; an unreadable input is a CLASS, never a silent pass.
"""

CHUNK_PY = r'''import collections
import json
import re
import sys

# ONE window census over serve-log lines (ANSI-stripped first). Every
# "Stored N out of total T" line is a per-worker per-tier transfer whose N
# is the CHUNK SIZE (tokens in that transfer); the tier by bytes per token
# (idx < 1000 <= attn < 10000 <= mam). plan(n, c) is the chunk plan of a
# COLD request, proven over three banked shapes.
ANSI = re.compile(r"\x1b\[[0-9;]*m")
RX = re.compile(r"\(Worker_TP(\d) pid=\d+\).*?(\d\d:\d\d:\d\d),(\d+)\] LMCache INFO.*Stored (\d+) out of total
+ (\d+) tokens. size: ([\d.]+) GB")
LOAD = re.compile(r"LMCache load event: req=\S+ attn=(\d+) idx=(\d+)")
P = @@P@@
B = @@B@@
KS = @@KS@@
ILK = {t: {int(k): v for k, v in d.items()} for t, d in json.loads(@@ILK@@).items()}


def plan(n, c):
    idx = []
    att = []
    mam = []
    pos = 0
    before = 0
    while pos < n:
        end = min(pos + B, n)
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


def census(lines):
    st = {}
    loads = 0
    loadbad = 0
    ks = set()
    fm2 = 0
    fm2exp = 0
    fm3 = 0
    retrieved = 0
    for l in lines:
        s = ANSI.sub("", l)
        m = RX.search(s)
        if m:
            w = int(m.group(1))
            tok = int(m.group(4))
            gb = float(m.group(6))
            if tok <= 0 or gb <= 0:
                t = "zero"
            else:
                bpt = gb * 1e9 / tok
                t = "idx" if bpt < 1000 else ("attn" if bpt < 10000 else "mam")
            st.setdefault(w, {}).setdefault(t, collections.Counter())[tok] += 1
            if t == "idx" and tok % P == 0:
                fm2exp += tok // P
        if "LMCache load event: req=" in s:
            loads += 1
            lm = LOAD.search(s)
            if lm:
                a = int(lm.group(1))
                b = int(lm.group(2))
                ks.add(a // P)
                if a != b or a % P != 0 or a // P not in KS:
                    loadbad += 1
            else:
                loadbad += 1
        if "[fm3]" in s:
            fm3 += 1
        if "[fm2]" in s:
            fm2 += 1
        if "Retrieved" in s:
            retrieved += 1
    return st, loads, loadbad, ks, fm2, fm2exp, fm3, retrieved


def flat(c):
    return collections.Counter({(t, k): v for t, d in c.items() for k, v in d.items()})


def shape(c):
    parts = []
    for t in ("idx", "attn", "mam", "zero"):
        if c.get(t):
            cells = ["{}:{}".format(k, v) for k, v in sorted(c[t].items(), reverse=True)]
            parts.append(t + "{" + ",".join(cells) + "}")
    return "|".join(parts) or "-"


def dshape(c):
    return ",".join(["{}{}:{}".format(k[0], k[1], v) for k, v in sorted(c)]) or "0"


def diff(a, b):
    extra = {}
    missing = {}
    for k in set(a) | set(b):
        d = a.get(k, 0) - b.get(k, 0)
        if d > 0:
            extra[k] = d
        elif d < 0:
            missing[k] = -d
    return extra, missing


def read(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read().split("\n")


def ptct(rec):
    with open(rec, encoding="utf-8", errors="replace") as fh:
        t = fh.read()
    m1 = re.search(r"prompt_tokens (\d+)", t)
    m2 = re.search(r"completion_tokens (\d+)", t)
    return (int(m1.group(1)) if m1 else -1, int(m2.group(1)) if m2 else -1)


def main():
    a0 = sys.argv[1]
    if a0.startswith("load:"):
        st, loads, loadbad, ks, fm2, fm2exp, fm3, retrieved = census(read(a0[5:]))
        if loads == 0:
            cls = "EMPTY"
        elif loadbad == loads:
            cls = "UNREADABLE"
        elif loadbad == 0:
            cls = "EXACT"
        else:
            cls = "DRIFT"
        kt = ",".join([str(k) for k in sorted(ks)])
        print("chunk_load loads={} ks={} loadbad={} cls={} allowed={}".format(
            loads, kt, loadbad, cls, sorted(KS)))
        return
    tag, rest = a0.split("=", 1)
    kind, rest = rest.split(":", 1)
    path, rec = (rest.split(":", 1) + [""])[:2]
    st, loads, loadbad, ks, fm2, fm2exp, fm3, retrieved = census(read(path))
    stored = sum([sum(c.values()) for d in st.values() for c in d.values()])
    c0 = st.get(0, {})
    c1 = st.get(1, {})
    w0 = flat(c0)
    w1 = flat(c1)
    kt = "-" if not ks else ",".join([str(k) for k in sorted(ks)])
    print("chunk_census {} stored={} loads={} loadk={} loadbad={} fm3={} fm2={} fm2exp={} "
          "retrieved={} w0={} w1={}".format(
              tag, stored, loads, kt, loadbad, fm3, fm2, fm2exp, retrieved,
              shape(c0), shape(c1)))
    if kind == "free":
        print("chunk_class {} FREE stored={} wsplit={}".format(tag, stored, int(w0 != w1)))
        return
    ilk = collections.Counter({(t, k): v for t, d in ILK.items() for k, v in d.items()})
    if kind == "pre":
        pt = -1
        ct = -1
        exp = ilk
    else:
        pt, ct = ptct(rec)
        idx, att, mam = plan(pt, ct)
        exp = collections.Counter([("idx", s) for s in idx])
        exp.update([("attn", s) for s in att])
        exp.update([("mam", s) for s in mam])
    asrun = exp + ilk if kind == "plan" else None
    if w0 == exp and w1 == exp:
        cls = "EXACT"
    elif kind == "pre" and stored == 0:
        cls = "EMPTY"
    elif kind == "plan" and pt <= 0:
        cls = "UNREAD"
    elif asrun is not None and w0 == asrun and w1 == asrun:
        cls = "ILK+PLAN"
    else:
        cls = "DRIFT"
    ref = asrun if cls == "ILK+PLAN" else exp
    e0, m0 = diff(w0, ref)
    e1, m1 = diff(w1, ref)
    print("chunk_class {} {} pt={} ct={} stored={} exp={} extra={} missing={} "
          "extra1={} missing1={}".format(
              tag, cls, pt, ct, stored, sum(exp.values()), dshape(e0), dshape(m0),
              dshape(e1), dshape(m1)))


main()
'''
