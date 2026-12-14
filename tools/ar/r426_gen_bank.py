"""r426 -- the r425-BANK DERIVATION layer of r426_make_runner.py.

Every constant the r426 readers and gates embed is DERIVED from the banked
r425 re-leg bytes (each file md5-gated before a byte is read), never typed:

  the window marks s1/e1     markers.txt, the LAST mtp_mark pair (the file
                             carries attempt-1 + the re-leg, appended -- the
                             stale-legdir defect the r426 guard fixes)
  pt/ct                       cellC_churn_pass1.out's own CHURN1_OK line
  P / B                       the serve log's LMCache chunk_size (the r425
                             bank proof: the token is NOT in bootC.txt) +
                             the boot's mnbt token
  KS                          cellC_load_event_lines.txt (attn // P)
  ILK                         the window census minus plan(pt, ct), per
                             worker, CROSS-VALIDATED two ways: the window's
                             first-n_per-per-worker transfers == ILK, and
                             THE WARMUP-STAGE LAW -- the ILK half is the
                             FIRST-REQUEST WARMUP's own max-batch stage
                             (the fork file's own prompt-CHARS law: the
                             stage's "done" line inside the interlock
                             half carries len(lorem) x max(2, mnbt//5+1)
                             chars) whose store shape reads plan(N, 0)
                             over the stage's page count N//P
  P1_MD5 / P2_MD5             the pair's decoded text md5s (ast.literal_eval
                             over the _FULL records -- never retyped)
  KNOWN / the stated pair     markers.txt's own churn_known_answer token +
                             the churn_class line's two stated= terms
  the classifier defs         the r425 runner's contract_class defs,
                             extracted BYTE-IDENTICAL (REP_DOM .. capped)
  CAP                         the runner's own PROBE_CAP constant
  F_TOKENS / F_SKIN           the banked cell-C boot oracle's own tokens
  MX                          the banked cell-C serve log's own MX-backend
                             line count (the qwen4 fp8 posture: zero)

reader_proof() then runs the FILLED shipped readers (the chunk reader + the
oracle reader) over the REAL bank slices through a temp dir: the as-run
window class must read ILK+PLAN, the synthetic split EXACT on both halves,
the load term EXACT at KS, and the r425 pair must grade exactly as the bank
records it -- the two-reader law applied to the r426 instruments BEFORE
they ship.
"""
import ast
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import r425_make_runner as prev  # noqa: E402  (the r425 generator: helpers + _fail)

BANK = "results/2026-12-13-p77-r425-lmc-cells/leg/releg/"
LOG_REL = BANK + "serveC_final.log"
LOG_MD5 = "cf06586008027c7ed07cf7de07403d91"
MARK_REL = BANK + "markers.txt"
MARK_MD5 = "2ea8852992af192c04eeb0f052c5541a"
BOOTC_REL = BANK + "bootC.txt"
BOOTC_MD5 = "8d783ab4ec6753319d4f6903780c045d"
P1_REL = BANK + "cellC_churn_pass1.out"
P1_MD5 = "f411ec7cc8af422baaec91aaef072356"
P2_REL = BANK + "cellC_churn_pass2.out"
P2_MD5 = "9290d8d03b02e5d5f2c22abb6d83f420"
LOADS_REL = BANK + "cellC_load_event_lines.txt"
LOADS_MD5 = "ec4ecda7223f195941597b0e4b03d5c2"
# the r425 bank's own two-reader recount output (the whole-log store census
# terms the r426 derivation re-derives as its reader B)
RECOUNT_REL = "results/2026-12-13-p77-r425-lmc-cells/recount.txt"
RECOUNT_MD5 = "9f4db099b018393c9c60f35b11941325"
# the interlock's SOURCE (the warmup-stage law): the tracked fork file that
# builds the first-request warmup stages -- pinned like every source a
# derivation reads
WARM_FORK_REL = "vllm_gaudi/xpu/patches/first_request_warmup.py"
WARM_FORK_MD5 = "56c2363e1592ca67ceb417d17cff28c2"

# the transfer-line law (bank-verified): the "Stored N out of total T" line
# carries the CHUNK SIZE N; the tier by bytes per token (idx < 1000 <=
# attn < 10000 <= mam). This is the GENERATOR'S OWN census (reader A) --
# the shipped chunk reader (reader B) must agree over the same slices.
ANSI = re.compile(r"\x1b\[[0-9;]*m")
RXS = re.compile(r"\(Worker_TP(\d) pid=\d+\).*?(\d\d:\d\d:\d\d),(\d+)\] LMCache INFO.*"
                 r"Stored (\d+) out of total (\d+) tokens. size: ([\d.]+) GB")
RXL = re.compile(r"LMCache load event: req=\S+ attn=(\d+) idx=(\d+)")


def _fail(what, detail):
    prev._fail(what, detail)


def _tier(tok, gb):
    if tok <= 0 or gb <= 0:
        return "zero"
    bpt = gb * 1e9 / tok
    return "idx" if bpt < 1000 else ("attn" if bpt < 10000 else "mam")


def _pcensus(lines):
    """-> ({worker: Counter{(tier, size)}}, [(line_index, w, tier, size, total)])"""
    out = {}
    raws = []
    for i, ln in enumerate(lines):
        m = RXS.search(ANSI.sub("", ln))
        if not m:
            continue
        w = int(m.group(1))
        tok = int(m.group(4))
        t = _tier(tok, float(m.group(6)))
        out.setdefault(w, Counter())[(t, tok)] += 1
        raws.append((i, w, t, tok, int(m.group(5))))
    return out, raws


def plan(n, c, p, b):
    """The chunk plan of a COLD request (the bank law: P = the LMCache
    chunk_size, B = mnbt; a full-prefill batch boundary, the last-chunk
    prefix boundary, then the decode tail in P-sized pages)."""
    idx = []
    att = []
    mam = []
    pos = 0
    before = 0
    while pos < n:
        end = min(pos + b, n)
        if end < n:
            end = (end // p) * p
        lcp = max((n // p) * p - p, 0)
        if pos < lcp < end:
            end = lcp
        nf = end // p - before
        if nf > 0:
            idx.append(nf * p)
            att.append(nf * p)
        if end % p == 0 and end < n:
            mam.append(p)
        before = end // p
        pos = end
    g = ((n // p) + 1) * p - n
    while g <= c:
        idx.append(p)
        att.append(p)
        g += p
    return idx, att, mam


def _pplan(n, c, p, b):
    idx, att, mam = plan(n, c, p, b)
    return (Counter([("idx", s) for s in idx]) + Counter([("attn", s) for s in att])
            + Counter([("mam", s) for s in mam]))


def _ilk_json(ilk):
    """The ILK constant the chunk reader embeds: {tier: {"size": count}}."""
    return json.dumps({t: {str(k[1]): v for k, v in sorted(ilk.items()) if k[0] == t}
                       for t in ("idx", "attn", "mam")}, sort_keys=True)


def _out_text(rec, tag):
    """The pair record's decoded text + its md5 (the _FULL literal)."""
    full = None
    okline = None
    for ln in rec.split("\n"):
        if ln.startswith(tag + "_FULL "):
            full = ln
        elif ln.startswith(tag + "_OK "):
            okline = ln
    if full is None or okline is None:
        _fail("the banked pair record " + tag, "the _OK/_FULL lines are absent")
        return ""
    try:
        t = ast.literal_eval(full[full.index("FULL ") + 5:])
    except (ValueError, SyntaxError):
        _fail("the banked pair record " + tag, "the _FULL literal does not decode")
        return ""
    if not isinstance(t, str):
        _fail("the banked pair record " + tag, "the _FULL literal is not text")
        return ""
    return hashlib.md5(t.encode("utf-8", "replace")).hexdigest()


def derive_bank(body, report):
    """Every embedded constant, read off the bank bytes."""
    log = prev.read_bank(LOG_REL, LOG_MD5)
    marks = prev.read_bank(MARK_REL, MARK_MD5)
    bootc = prev.read_bank(BOOTC_REL, BOOTC_MD5)
    p1f = prev.read_bank(P1_REL, P1_MD5)
    p2f = prev.read_bank(P2_REL, P2_MD5)
    loads = prev.read_bank(LOADS_REL, LOADS_MD5)

    # the window marks: the LAST pair (markers carries attempt-1 + the re-leg)
    s1s = re.findall(r"(?m)^mtp_mark s1=(\d+)", marks)
    e1s = re.findall(r"(?m)^mtp_mark e1=(\d+)", marks)
    if not s1s or not e1s:
        _fail("the window marks", "no mtp_mark s1/e1 lines in markers.txt")
        return {}
    s1, e1 = int(s1s[-1]), int(e1s[-1])

    # pt/ct off the pass-1 record's own line
    m = re.search(r"prompt_tokens (\d+) completion_tokens (\d+)", p1f)
    if not m:
        _fail("the pass-1 record", "no prompt/completion token terms")
        return {}
    pt, ct = int(m.group(1)), int(m.group(2))

    # P off the banked SERVE LOG (the chunk-size token rides the LMCache
    # config dump in serveC_final.log, never bootC.txt), B off the boot's
    # own LAUNCHED line
    mps = re.findall(r"'chunk_size': (\d+)", log)
    if not mps or len(set(mps)) != 1:
        _fail("the banked serve log",
              f"no single LMCache 'chunk_size' value in serveC_final.log ({sorted(set(mps))})")
        return {}
    otoks = prev.line_tokens(bootc, "ARC_SERVE_LAUNCHED ", "the banked cell-C boot")
    if "mnbt" not in otoks:
        _fail("the banked boot", "no mnbt token on the LAUNCHED line")
        return {}
    p, b = int(mps[0]), int(otoks["mnbt"])

    # KS off the banked load capture
    ks = set()
    for ln in loads.split("\n"):
        mm = RXL.search(ANSI.sub("", ln))
        if mm:
            ks.add(int(mm.group(1)) // p)
    if not ks:
        _fail("the banked load capture", "no readable load-event lines")
        return {}

    # the window decomposition: per-worker census minus the probe's plan
    lines = log.split("\n")
    win = lines[s1:e1]
    wc, raws = _pcensus(win)
    if len(raws) != 30:
        _fail("the window census", f"{len(raws)} transfer lines in the window (want 30)")
        return {}
    if set(wc) != {0, 1}:
        _fail("the window census", f"workers {sorted(wc)} (want both)")
        return {}
    planc = _pplan(pt, ct, p, b)
    ilks = {}
    for w in (0, 1):
        ilks[w] = wc[w] - planc
        if not ilks[w] or wc[w] - ilks[w] != planc:
            _fail("the window census", f"worker {w} is not plan+interlock")
            return {}
    if ilks[0] != ilks[1]:
        _fail("the window census", "the two workers hold different interlock terms")
        return {}
    ilk = ilks[0]
    n_per = sum(ilk.values())
    # cross-validation 1: the window's FIRST n_per transfers per worker are
    # exactly the interlock, and the rest exactly the probe's plan
    head_n = 2 * n_per
    ilk_lines = win[:raws[head_n - 1][0] + 1]
    probe_lines = win[raws[head_n - 1][0] + 1:]
    ic, _ = _pcensus(ilk_lines)
    pc2, _ = _pcensus(probe_lines)
    for w in (0, 1):
        if ic.get(w, Counter()) != ilk or pc2.get(w, Counter()) != planc:
            _fail("the window split", f"worker {w}: the interlock/probe halves do not read ILK/PLAN")
            return {}
    # cross-validation 2 -- THE WARMUP-STAGE LAW (the r426 interlock
    # identification; the r425-era second-N reading was a READER DEFECT: the
    # "out of total" term carries the CHUNK's own total, T==N on every
    # banked line -- {1152, 6912} "totals", never a request's token count).
    # The ILK half is the FIRST-REQUEST WARMUP's own max-batch stage: the
    # tracked fork file builds the stage prompt as the lorem literal x
    # max(2, mnbt//5+1) reps, so the stage's own "done" line must sit
    # inside the interlock half with chars == len(lorem) x reps and the
    # small stage's chars == the file's own constant; the ILK shape then
    # reads plan(N, 0) over the stage's page count (a RANGE, not a point --
    # the exact token count is a tokenizer property no bank byte records)
    wintxt = "\n".join(win)
    wsm = re.search(r"first-request warmup stage small done in [\d.]+s "
                    r"\(2 outputs, (\d+) prompt chars\)", wintxt)
    wmb = re.search(r"first-request warmup stage max-batch done in [\d.]+s "
                    r"\(2 outputs, (\d+) prompt chars\)", wintxt)
    if not wsm or not wmb:
        _fail("the warmup stage law", "no first-request warmup stage line inside the window")
        return {}
    wk = prev.read_src(WARM_FORK_REL, WARM_FORK_MD5)
    msmall = re.search(r"_WARMUP_SMALL_CHARS = (\d+)", wk)
    mlor = re.search(r'"(lorem ipsum dolor sit amet +)"', wk)
    mrep = re.search(r"max\(2, _max_batched_tokens\(engine\) // (\d+) \+ (\d+)\)", wk)
    if not msmall or not mlor or not mrep:
        _fail("the warmup stage law", "the fork file's stage constants are unreadable")
        return {}
    reps = max(2, b // int(mrep.group(1)) + int(mrep.group(2)))
    if int(msmall.group(1)) != int(wsm.group(1)) or len(mlor.group(1)) * reps != int(wmb.group(1)):
        _fail("the warmup stage law",
              "small {} != the fork {} or max-batch chars {} != lorem({}) x reps({})".format(
                  wsm.group(1), msmall.group(1), wmb.group(1), len(mlor.group(1)), reps))
        return {}
    mb_i = next(i for i, ln in enumerate(win) if "first-request warmup stage max-batch done" in ln)
    if mb_i > raws[head_n - 1][0]:
        _fail("the warmup stage law", "the max-batch stage's done line sits past the interlock half")
        return {}
    npages = sum(k[1] for k in ilk if k[0] == "idx") // p
    if (_pplan(npages * p, 0, p, b) != ilk
            or _pplan((npages + 1) * p - 1, 0, p, b) != ilk
            or _pplan((npages + 1) * p, 0, p, b) == ilk):
        _fail("the interlock shape",
              f"ILK is not plan(N, 0) constant over the stage's page-count range "
              f"[{npages * p}, {(npages + 1) * p - 1}] (P={p})")
        return {}
    # the pre window is EMPTY of transfers (the as-run window opened clean)
    prec, _ = _pcensus(lines[:s1])
    if sum(c.total() for c in prec.values()) != 0:
        _fail("the pre window", "transfer lines before the s1 mark")
        return {}
    # the whole-log store census == the banked r425 recount's OWN terms (the
    # two-reader law: reader A the recount's banked census line, reader B
    # this census over the same log bytes -- lines + the N histogram + the N
    # sum; the r425-era page reading was a READER DEFECT: fm2 counts the
    # probe overlay's per-transfer events, 714, a different instrument from
    # the LMCache chunk lines, 472)
    _, raws_all = _pcensus(lines)
    rec = prev.read_bank(RECOUNT_REL, RECOUNT_MD5)
    mr = re.search(r"store census\s+whole log: (\d+) lines / hist ([^\n]+) / sum ([\d,]+)", rec)
    if not mr:
        _fail("the whole-log census", "the recount's store-census line is unreadable")
        return {}
    hist = Counter(r[3] for r in raws_all)
    hist_txt = " ".join("{}x{}".format(k, v) for k, v in sorted(hist.items()))
    wsum = sum(r[3] for r in raws_all)
    if int(mr.group(1)) != len(raws_all) or mr.group(2).strip() != hist_txt or mr.group(3) != format(wsum, ","):
        _fail("the whole-log census",
              f"the log's {len(raws_all)} lines / hist {hist_txt} / sum {format(wsum, ',')} != "
              f"the banked recount's {mr.group(1)} / {mr.group(2)} / {mr.group(3)}")
        return {}
    wholelog = len(raws_all)
    # the banked cell-C serve log's own MX-backend line count (the qwen4 fp8
    # posture: zero -- the r301 MX pattern is the GEMMA lane's, never qwen4's)
    mx = len([ln for ln in lines if "Using MX KV attention backend" in ln])

    # the pair's texts + md5s + the known answer + the stated pair + the cap
    p1m = _out_text(p1f, "CHURN1")
    p2m = _out_text(p2f, "CHURN2")
    mk = re.search(r"churn_known_answer_(\d+)", marks)
    ms = re.search(r"churn_class:[^\n]*?p1 [^\n]*?stated=(\d+)[^\n]*?p2 [^\n]*?stated=(\d+)", marks)
    mc = re.search(r"(?m)^PROBE_CAP=(\d+)", body)
    if not mk or not ms or not mc:
        _fail("the known/stated/cap terms", "a markers/body term is absent")
        return {}
    st1, st2 = ms.group(1), ms.group(2)

    # the classifier defs, carried BYTE-IDENTICAL out of the r425 runner
    i = body.index("contract_class() {")
    j = body.index("\n}\n", i)
    fn = body[i:j]
    head = "REP_DOM = 0.25\n"
    tail = "l1, l2, o1, o2 = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]\n"
    try:
        defs = fn[fn.index(head):fn.index(tail)]
    except ValueError:
        _fail("the classifier defs", "the REP_DEFS head / argv tail not found in contract_class")
        return {}
    for need in ("def extract(line):", "def decode(", "def metrics(", "def is_rep(",
                 "def rep_guard(", "def stated(", "def answer(", "def ctof(", "def capped("):
        if need not in defs:
            _fail("the classifier defs", f"{need!r} is not inside the extracted slice")
            return {}

    # the cell-C posture oracle: F_TOKENS (the boot_has args) + F_SKIN
    oracle = dict(otoks)
    oracle["kvdtype"] = prev.knob(bootc, "kvdtype", "the banked cell-C boot")
    ftokens = [k + "=" + oracle[k] for k in ("served", "model", "quant", "graph", "spec",
                                             "gmu", "maxlen", "mnbt", "seqs", "tmpl", "rp", "tp")]
    ftokens.append("kvdtype=" + oracle["kvdtype"])
    fskin = prev.skin_prefix(bootc, "the banked cell-C boot")
    if "family=qwen4 " not in fskin:
        _fail("the qwen4 skin line", f"{fskin!r} is not family=qwen4")
        return {}
    d = {"s1": s1, "e1": e1, "pt": pt, "ct": ct, "p": p, "b": b, "ks": sorted(ks),
         "ilk": ilk, "ilk_json": _ilk_json(ilk), "npages": npages, "n_per": n_per, "mx": mx,
         "p1_md5": p1m, "p2_md5": p2m, "known": mk.group(1), "st1": st1, "st2": st2,
         "cap": mc.group(1), "defs": defs, "f_tokens": " ".join(ftokens), "f_skin": fskin,
         "log_lines": lines, "ilk_lines": ilk_lines, "probe_lines": probe_lines,
         "p1f": p1f, "p2f": p2f, "loads": loads}
    report.append("R426_BANK_OK s1={} e1={} pt={} ct={} P={} B={} ks={} ilk={} npages={} "
                  "reps={} wchars={} wholelog={} mx={} p1={} p2={} known={} stated={}/{} cap={}".format(
                      s1, e1, pt, ct, p, b, ",".join(str(k) for k in sorted(ks)), _ilk_json(ilk),
                      npages, reps, wmb.group(1), wholelog, mx, p1m, p2m, mk.group(1), st1, st2,
                      mc.group(1)))
    return d


def _want(what, out, *frags):
    for f in frags:
        if f not in out:
            _fail("the reader proof", f"{what}: {f!r} not in the reader output")
            return 0
    return len(frags)


def reader_proof(chunk_py, oracle_py, d, report):
    """The FILLED shipped readers, run over the REAL bank slices: every
    class the as-run bank records must come out of the readers themselves."""
    tmp = Path(tempfile.mkdtemp(prefix="r426readers_"))

    def w(name, text):
        (tmp / name).write_text(text, encoding="utf-8", newline="\n")

    w("pre.log", "\n".join(d["log_lines"][:d["s1"]]))
    w("win.log", "\n".join(d["log_lines"][d["s1"]:d["e1"]]))
    w("ilk.log", "\n".join(d["ilk_lines"]))
    w("probe.log", "\n".join(d["probe_lines"]))
    w("cellC_churn_pass1.out", d["p1f"])
    w("cellC_churn_pass2.out", d["p2f"])
    w("cellC_load_event_lines.txt", d["loads"])
    (tmp / "chunk_reader.py").write_text(chunk_py, encoding="utf-8", newline="\n")
    (tmp / "oracle_reader.py").write_text(oracle_py, encoding="utf-8", newline="\n")
    cw = str(tmp / "chunk_reader.py")
    ow = str(tmp / "oracle_reader.py")

    def run(script, *args):
        # cwd=tmp + RELATIVE slice names: the reader's colon-spec CLI would
        # read a windows drive colon (C:/...) as a separator -- the emitted
        # bytes stay byte-identical to the rig form; only the generator-time
        # proof runs this way
        r = subprocess.run([sys.executable, script] + list(args), capture_output=True,
                           text=True, cwd=str(tmp))
        if r.returncode != 0:
            _fail("the reader proof", f"{script} {args} rc={r.returncode}: {r.stderr[-400:]}")
            return ""
        return r.stdout

    checks = 0
    checks += _want("PRE", run(cw, "PRE=pre:pre.log"), "chunk_class PRE EMPTY", "stored=0")
    checks += _want("P1WIN", run(cw, "P1WIN=plan:win.log:cellC_churn_pass1.out"),
                    "chunk_class P1WIN ILK+PLAN")
    checks += _want("ILKPRE", run(cw, "ILKPRE=pre:ilk.log"), "chunk_class ILKPRE EXACT")
    checks += _want("P2PROBE", run(cw, "P2PROBE=plan:probe.log:cellC_churn_pass1.out"),
                   "chunk_class P2PROBE EXACT")
    out = run(cw, "load:cellC_load_event_lines.txt")
    checks += _want("load", out, "cls=EXACT",
                   "ks=" + ",".join(str(k) for k in d["ks"]),
                   "allowed=" + str(d["ks"]).replace(" ", ""))
    out = run(ow, "X", "cellC_churn_pass1.out", "cellC_churn_pass2.out")
    checks += _want("CHURN1", out, "oracle CHURN1 ok=1 src=out finish=stop ct=" + str(d["ct"]),
                    "text_md5=" + d["p1_md5"] + " p1=match", "stated=" + d["st1"] + " grade=2")
    checks += _want("CHURN2", out, "oracle CHURN2 ok=1 src=out finish=stop",
                    "text_md5=" + d["p2_md5"], "p2=match",
                    "stated=" + d["st2"] + " grade=2")
    report.append("R426_READER_OK checks={} (the shipped readers over the bank slices: the "
                   "window as-run ILK+PLAN; the split halves EXACT; the load term EXACT at "
                   "ks={}; the r425 pair stated {}/{} both grade 2)".format(
                       checks, ",".join(str(k) for k in d["ks"]), d["st1"], d["st2"]))
