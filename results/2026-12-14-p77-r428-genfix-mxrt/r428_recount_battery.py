# r428_recount_battery.py -- THE BATTERY SECTION: the degenerate-rate
# resolution battery v2 on the cell-C engine (42 records: the pair P1/P2 +
# 10 loaded greedy + 10 native greedy + 6 loaded sampled + 6 native sampled
# = the 17+17 Fisher population, + 4 loaded iso + 4 native iso = the
# isolation arm). The r428 leg's carried verdict: contract=HELD-NONINF
# (no isolation conviction, no rate enrichment, both sides coherent 1400
# atcap=0 -- the r427 RED battery's resolution banked GREEN live).
#   THE EMBEDDED READER, VERBATIM: oracle_read (the runner's heredoc python
#     reader v2) is extracted from the AS-RUN runner bytes and re-executed
#     with its own body on STDIN in both modes -- C (the battery) and X (the
#     churn pair's .out records) -- over a REBUILT manifest whose every row is
#     the banked row with the rig-absolute record path remapped to the bank's
#     leg/ copy (each path must EXIST). Its stdout must be BYTE-IDENTICAL to
#     the banked oracle.txt; its rc the recorded contract (1 = not HELD-*).
#   THE INDEPENDENT RE-GRADE (a twin written fresh, never extracted): every
#     record re-graded from the RAW API JSON -- the rep metrics by groupby /
#     Counter, the script-class census, a RUN-CENTRED stated-cue finder
#     against the reader's cue-centred regex, the grade rule -- and compared
#     to the banked oracle line field by field.
#   THE POPULATIONS: the class sums, the Fisher + iso populations, the
#     hypergeometric tail by an INDEPENDENT path (the pmf ratio recursion
#     against the reader's comb() sum), the token-determinism classes, the
#     majority, the contract ladder (first match -- the twin's own rule, the
#     reader's own `why` literal executed over the twin's numbers), the
#     signature lines re-composed from the census; the r426 cross-bank terms
#     (PRIOR == the r426 bank's verdict line; L4/LS2 md5 == the r426 bank's
#     texts); the payload posture per tag from the builder's OWN loop bytes;
#     the leg.log gate lines re-derived from the verdict line (the vfield twin).
import ast
import collections
import hashlib
import itertools
import json
import math
import os
import re
import tempfile
import unicodedata
import zlib

R426_BANK = "2026-12-14-p77-r426-oracle-stab"
FIELDS = ("ok", "src", "finish", "ct", "pt", "cls", "rep", "answer", "stated", "grade", "nan", "n_ids",
          "ids_md5", "text_md5", "p1", "p2")
VK2 = ("contract", "why", "parsed_n", "parsed_l", "fisher_n", "fisher_l", "iso_n", "iso_l", "deg_n", "deg_l",
       "iso_n_deg", "iso_l_deg", "fisher_p", "iso_p", "r426_l4", "r426_ls2", "nat_det", "nat_fd", "ld_det",
       "ld_fd", "x_det", "x_fd", "known_n", "known_l", "maj_n", "maj_l", "cap_n", "cap_l", "sigbad")


def btags():
    return (["P1", "P2"] + ["L{}".format(n) for n in range(1, 11)] + ["N{}".format(n) for n in range(1, 11)]
            + ["LS{}".format(n) for n in range(1, 7)] + ["NS{}".format(n) for n in range(1, 7)]
            + ["R{}L".format(n) for n in range(1, 5)] + ["R{}N".format(n) for n in range(1, 5)])


def bpop(tag):
    """the runner's own manifest printf loops: tag -> (population, mode)"""
    if tag in ("P1", "P2"):
        return ("nat" if tag == "P1" else "ld"), "greedy"
    side = "nat" if tag.startswith("N") or tag.endswith("N") else "ld"
    if tag.startswith(("LS", "NS")):
        return side, "sampled"
    return side, ("iso" if tag[0] == "R" else "greedy")


# ---- the twin (written fresh)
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
    if any(k in name for k in ("CJK", "HIRAGANA", "KATAKANA", "HANGUL", "YI", "TANGUT")):
        return "C"
    for k, tag in (("ARABIC", "R"), ("CYRILLIC", "Y"), ("GREEK", "G"), ("HEBREW", "H")):
        if k in name:
            return tag
    if any(k in name for k in ("THAI", "LAO", "DEVANAGARI")):
        return "T"
    return "O"


def rep2(text):
    n = len(text)
    dom = max((len(list(g)) for _, g in itertools.groupby(text)), default=0) / n if n else 0.0
    if n >= 4:
        dom = max(dom, max(collections.Counter(text[i:i + 4] for i in range(n - 3)).values()) / (n - 3))
    data = text.encode("utf-8", "replace")
    return dom, (len(zlib.compress(data, 9)) / len(data) if data else 1.0)


def coh2(text):
    seq = [c for c in (sclass(ch) for ch in text) if c != "A"]
    return sum(1 for a, b in zip(seq, seq[1:]) if a != b) < 8 and len(set(seq)) <= 2


def stated2(text):
    """RUN-CENTRED: every 3-6 digit run that passes the reader's NUM guards,
    its preceding context examined for one of the five cues (the last wins)"""
    best = None
    for m in re.finditer(r"(?<![0-9])[0-9]{3,6}(?![0-9])(?!\s*[-+/]\s*[0-9])(?!\s*\*(?!\*))", text):
        before = text[:m.start()]
        if (re.search(r"count is[:*\s]{0,10}$", before, re.I)
                or re.search(r"number of (?:items|integers|lines|entries)[^\n\d]{0,12}?is[:*\s=]{0,10}$",
                             before, re.I)
                or re.search(r"answer[:*.\s]{0,12}$", before, re.I)
                or re.search(r"=\s*\**$", before)
                or re.search(r"^[ \t]*\**" + re.escape(m.group(0)) + r"\**[ \t]*\.?[ \t]*$", text, re.M)):
            best = m.group(0)
    return best


def rec2(rd, path):
    r = json.loads(rd(path))
    c = r["choices"][0]
    lp = c.get("logprobs") or {}
    tl = lp.get("token_logprobs") or []
    return {"text": c.get("text") or "", "finish": c.get("finish_reason") or "",
            "ct": r["usage"].get("completion_tokens"), "pt": r["usage"].get("prompt_tokens"),
            "nan": sum(1 for v in tl if isinstance(v, float) and math.isnan(v)),
            "ids": [str(x) for x in (lp.get("tokens") or [])], "tops": lp.get("top_logprobs") or []}


def grade2(r, refs, cap):
    text = r["text"]
    dom, zr = rep2(text)
    rep = dom >= 0.25 or zr < 0.10
    coh = coh2(text)
    fin, ct = r["finish"], r["ct"]
    capd = fin == "length" or (fin == "" and ct >= cap)
    st = stated2(text)
    g = 0 if (rep or not coh) else (2 if (fin == "stop" and st is not None and not capd) else 1)
    runs = re.findall(r"[0-9]+", text)
    tm = hashlib.md5(text.encode("utf-8", "replace")).hexdigest()
    out = {"ok": "1", "src": "json", "finish": fin or "-", "ct": str(ct), "pt": str(r["pt"]),
           "cls": "repetition" if rep else ("coherent" if coh else "salad"),
           "rep": "{}/{}".format(round(dom, 4), round(zr, 4)), "answer": runs[-1] if runs else "NA",
           "stated": st if st is not None else "NA", "grade": str(g), "nan": str(r["nan"]),
           "n_ids": str(len(r["ids"])),
           "ids_md5": hashlib.md5(",".join(r["ids"]).encode("utf-8", "replace")).hexdigest()[:12]
           if r["ids"] else "-",
           "text_md5": tm, "p1": "match" if tm == refs[0] else "differ",
           "p2": "match" if tm == refs[1] else "differ"}
    r.update(fin=fin, capd=capd, st=int(st) if st is not None else None, g=g, dom=dom, zr=zr)
    return out


def kv(line, skip):
    return dict(t.split("=", 1) for t in line.split(" ")[skip:] if "=" in t)


def det2(idlists):
    if len(idlists) < 2:
        return "NA", -1
    if all(i == idlists[0] for i in idlists):
        return "DET", -1
    m = min(len(i) for i in idlists)
    p = len(os.path.commonprefix([min(idlists), max(idlists)]))
    return ("TAIL-DET" if p >= 0.9 * m else "NONDET"), p


def margin2(tops, p):
    if p < 0 or p >= len(tops) or not isinstance(tops[p], dict) or not tops[p]:
        return "-"
    v = sorted(tops[p].values(), reverse=True)
    return round(v[0] - v[1], 4) if len(v) >= 2 else "1tok"


def fdline(name, pairs, p):
    if p < 0:
        return None
    return "oracle_fd {} idx={} {}".format(name, p, " ".join(
        "{}={}".format(t, margin2(r["tops"], p)) for t, r in pairs))


def maj2(recs):
    votes = [r["st"] for r in recs if r["g"] >= 1 and r["st"] is not None]
    if not votes:
        return "NA", 0
    cnt = collections.Counter(votes)
    top = max(cnt.values())
    lead = sorted(v for v, c in cnt.items() if c == top)
    if len(lead) > 1:
        return "TIE({},{})".format(lead[0], lead[1]), len(votes)
    return str(lead[0]), len(votes)


def fisher_tail(k1, n1, k2, n2):
    """P(X >= k1) for X ~ Hypergeom(n1+n2, t=k1+k2, n1) by the pmf RATIO
    recursion from the support floor -- a path independent of the reader's
    comb() sum; at or below the null expectation the tail is 1."""
    t = k1 + k2
    if t == 0 or k1 * n2 <= k2 * n1:
        return 1.0
    lo = max(0, t - n2)
    p = math.comb(n1, lo) * math.comb(n2, t - lo) / math.comb(n1 + n2, t)
    tail = p if lo >= k1 else 0.0
    for k in range(lo, min(t, n1)):
        p = p * (n1 - k) * (t - k) / ((k + 1) * (n2 - t + k + 1))
        if k + 1 >= k1:
            tail += p
    return tail


def vfield(line, key):
    m = re.search(r" " + re.escape(key) + r"=([^ ]*)(?: |$)", line)
    return m.group(1) if m else ""


def remapped(H, manifest):
    """the REBUILT manifest: each banked row with its rig-absolute record path
    remapped to the bank copy -- ONE prefix substitution; the churn pair
    additionally carries its post-battery cellC_ basename. Every remapped
    path must EXIST (a missing record is a bank hole, never a skip)."""
    rows = []
    for row in H["rd"](manifest).split("\n"):
        if not row.strip():
            continue
        tag, cls, mode, p = row.split("\t")
        if not p.startswith(H["RIG_PREFIX"]):
            H["die"]("manifest row outside the rig prefix: " + tag)
        rel = p[len(H["RIG_PREFIX"]):]
        if rel in ("churn_pass1_resp.json", "churn_pass2_resp.json"):
            rel = "cellC_" + rel
        bank = H["LEG"] / rel
        if not bank.exists():
            H["die"]("manifest record missing from the bank: {} {}".format(tag, rel))
        rows.append((tag, cls, mode, bank))
    fd, tmp = tempfile.mkstemp(prefix="r428man_", suffix=".txt")
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("".join("{}\t{}\t{}\t{}\n".format(*r) for r in rows))
    return tmp, rows


def out_vs_json(H, tag, out_path, resp_path, rec):
    """the banked .out record (the runner's own text capture) == the raw API
    response: the decoded FULL body, prompt/completion tokens, finish, the
    nan count."""
    mark = {"P1": "CHURN1", "P2": "CHURN2"}.get(tag, tag)
    ok = full = None
    for ln in H["raw"](out_path).split("\n"):
        if ln.startswith(mark + "_OK "):
            ok = ln
        elif ln.startswith(mark + "_FULL "):
            full = ln
    if ok is None or full is None:
        H["check"](False, tag + " .out record carries OK + FULL")
        return
    body = full[full.index("FULL ") + 5:]
    try:
        text = ast.literal_eval(body)
    except (ValueError, SyntaxError):
        text = None
    m = re.search(r"prompt_tokens (\d+) completion_tokens (\d+) finish (\S+) LP_N (\d+) LP_NAN (\d+)", ok)
    g = m.groups() if m else None
    H["check"](g is not None and text == rec["text"] and g[0] == str(rec["pt"]) and g[1] == str(rec["ct"])
               and g[2] == rec["finish"] and g[3] == str(len(rec["ids"])) and g[4] == str(rec["nan"]),
               tag + " .out == the raw response (text/ct/pt/finish)",
               "ct={} finish={}".format(g[1] if g else None, g[2] if g else None))


def payload_posture(H, tag, ppath, probe, salt, tagstr, seed, mode):
    """the builder's write(): the payload carries the salt under cache_salt
    and the lmcache tag string under kv_transfer_params (None = absent)"""
    want_tag = {"lmcache.tag.arc": tagstr} if tagstr else None
    p = json.loads(H["rd"](ppath))
    base = (p.get("prompt") == probe["prompt"] and p.get("max_tokens") == probe["max_tokens"]
            and p.get("cache_salt") == salt and p.get("kv_transfer_params") == want_tag)
    if mode != "sampled":
        base = base and p.get("temperature") == 0 and p.get("logprobs") == 2 and "seed" not in p
    else:
        base = base and (p.get("temperature") == 1.0 and p.get("top_k") == 20 and p.get("top_p") == 0.95
                         and p.get("seed") == seed and p.get("logprobs") == 1)
    H["check"](base, tag + " payload posture ({} {} seed={})".format(mode, salt, seed),
               "tag={}".format(tagstr))
    return p


def builder_rows(body):
    """the payload builder's OWN loop bytes (the write() calls between its
    first `for n in range` and its closing print), executed with a recording
    stub: the (name, salt, tag, seed) table, never retyped."""
    i = body.index("for n in range(")
    j = body.index('print("battery_payloads"')
    rows = []
    exec(compile(body[i:j], "<builder loops>", "exec"), {"write": lambda *a: rows.append(a), "range": range})
    return rows


def why_text(body, cls_):
    """the reader's OWN `why` statement for a class: the expression after
    its `cls = "<cls>"` line, through the end of that statement (paren
    balance, so a two-line .format() is carried whole) -- executed over
    the twin's numbers, never retyped."""
    i = body.index('cls = "{}"'.format(cls_))
    j = body.index("why = ", i) + len("why = ")
    k = j
    while True:
        nl = body.index("\n", k)
        if body[j:nl].count("(") <= body[j:nl].count(")"):
            return body[j:nl]
        k = nl + 1


def builder_body(runner):
    """the payload builder's heredoc body, extracted verbatim (its head is
    `python3 - "$1" "$2" <<'PYEOF'`, NOT the "$@" form grab_heredoc reads)"""
    i = runner.index("build_battery_payloads() {")
    s = runner.index("<<'PYEOF'\n", i) + len("<<'PYEOF'\n")
    return runner[s:runner.index("\nPYEOF\n", s)]


def run(H):
    leg, markers, leglog = H["LEG"], H["markers"], H["leglog"]
    rd, check = H["rd"], H["check"]
    bat = leg / "bat"
    mlines = markers.split("\n")
    body = H["grab_heredoc"]("oracle_read")
    md5s = dict(re.findall(r'^(P1_MD5|P2_MD5|L4_MD5|LS2_MD5) = "([0-9a-f]{32})"$', body, re.M))
    cap = int(re.search(r"^CAP = (\d+)$", body, re.M).group(1))
    known = int(re.search(r"^KNOWN = (\d+)$", body, re.M).group(1))
    exp = {k: tuple(int(x) for x in v.split(",")) for k, v in re.findall(
        r'"(\w+)": \(([\d, ]+)\)', re.search(r'^EXP = \{(.*)\}$', body, re.M).group(1))}
    prior_i = body.index("PRIOR = (")
    prior_txt = ast.literal_eval(body[prior_i + len("PRIOR = "):body.index("\n)\n", prior_i) + 2])
    refs = (md5s["P1_MD5"], md5s["P2_MD5"])
    probe = json.loads(rd(leg / "cellC_churn" / "churn_probe.json"))
    KNOWN = str(known)

    # ================= THE BATTERY (cell C, the LMCache-on engine) ==========
    print("  -- the battery v2: the oracle reader re-executed VERBATIM (modes C + X)")
    TAGS = btags()
    tmp_c, rows_c = remapped(H, bat / "manifest.txt")
    try:
        rc_c, out_c, err_c = H["run_stdin"](body, ["C", bat / "census.txt", tmp_c], rcs=(0, 1))
        rc_x, out_x, _ = H["run_stdin"](body, ["X", leg / "cellC_churn_pass1.out", leg / "cellC_churn_pass2.out"])
    finally:
        os.unlink(tmp_c)
    o_txt = rd(bat / "oracle.txt")
    check(rc_c == (0 if "contract=HELD" in o_txt else 1) and out_c == o_txt,
          "oracle.txt == the verbatim reader (mode C), rc == its own contract",
          "lines={}".format(len(o_txt.split("\n")) - 1))
    check([r[0] for r in rows_c] == TAGS and all((r[1], r[2]) == bpop(r[0]) for r in rows_c),
          "the manifest: 42 rows, the populations per the printf loops")
    check(rd(bat / "records.txt") == "".join(ln + "\n" for ln in o_txt.split("\n") if ln.startswith("oracle ")),
          "records.txt == the oracle lines of oracle.txt")
    # the markers span: the census lines, then the oracle lines, then the
    # R428_BAT_RECORD line (the two tee'd files, in the runner's own order)
    o_lines = o_txt.rstrip("\n").split("\n")
    c_lines = rd(bat / "census.txt").rstrip("\n").split("\n")
    i_rec = next((i for i, ln in enumerate(mlines) if ln.startswith("R428_BAT_RECORD ")), -1)
    bv_line = H["mline"]("battery_verdict ")
    check(i_rec >= len(o_lines) and mlines[i_rec - len(o_lines):i_rec] == o_lines
          and "\n".join(c_lines) in markers and mlines[i_rec] == "R428_BAT_RECORD " + bv_line,
          "markers: the oracle.txt span + the census block + the R428_BAT_RECORD line",
          "census {} / oracle {} lines".format(len(c_lines), len(o_lines)))

    # ---- the independent re-grade, record by record
    oline = {ln.split(" ")[1]: ln for ln in o_lines if ln.startswith("oracle ")}
    recs = []
    for tag, cls, mode, path in rows_c:
        r = rec2(rd, path)
        twin = grade2(r, refs, cap)
        banked = kv(oline[tag], 2)
        bad = [k for k in FIELDS if banked.get(k) != twin[k]]
        r["tag"], r["cls"], r["mode"] = tag, cls, mode
        recs.append(r)
        check(not bad and len(r["ids"]) == r["ct"], "re-grade {} ({}/{}) == the oracle line".format(tag, cls, mode),
              "grade={} stated={} answer={}".format(twin["grade"], twin["stated"], twin["answer"][:12])
              + ("" if not bad else " DRIFT=" + ",".join(bad)))
        out_vs_json(H, tag, path.with_name(path.name.replace("_resp.json", ".out")), path, r)
    nat = [r for r in recs if r["cls"] == "nat"]
    ldr = [r for r in recs if r["cls"] == "ld"]
    n_ok = [r for r in nat if r["g"] >= 0]
    l_ok = [r for r in ldr if r["g"] >= 0]
    n_f = [r for r in n_ok if r["mode"] != "iso"]
    l_f = [r for r in l_ok if r["mode"] != "iso"]
    n_i = [r for r in n_ok if r["mode"] == "iso"]
    l_i = [r for r in l_ok if r["mode"] == "iso"]
    gnr = [r for r in nat if r["mode"] != "sampled" and r["ids"]]
    glr = [r for r in ldr if r["mode"] != "sampled" and r["ids"]]
    deg_n, deg_l = sum(r["g"] == 0 for r in n_f), sum(r["g"] == 0 for r in l_f)
    deg_an, deg_al = sum(r["g"] == 0 for r in n_ok), sum(r["g"] == 0 for r in l_ok)
    iso_n_deg, iso_l_deg = sum(r["g"] == 0 for r in n_i), sum(r["g"] == 0 for r in l_i)
    fp = round(fisher_tail(deg_l, len(l_f), deg_n, len(n_f)), 4)
    ip = round(fisher_tail(iso_l_deg, len(l_i), iso_n_deg, len(n_i)), 4)
    cap_n, cap_l = sum(r["capd"] for r in n_ok), sum(r["capd"] for r in l_ok)
    kn_n, kn_l = sum(r["st"] == int(KNOWN) for r in n_ok), sum(r["st"] == int(KNOWN) for r in l_ok)
    maj_n, vn = maj2(n_ok)
    maj_l, vl = maj2(l_ok)
    nd, nfd = det2([r["ids"] for r in gnr])
    ldd, lfd = det2([r["ids"] for r in glr])
    xd, xfd = det2([r["ids"] for r in gnr + glr])
    pop_nat = "battery_pop nat n={} parsed={} degenerate={} capped={} known={} maj={} voters={}".format(
        len(nat), len(n_ok), deg_an, cap_n, kn_n, maj_n, vn)
    pop_ld = "battery_pop ld n={} parsed={} degenerate={} capped={} known={} maj={} voters={}".format(
        len(ldr), len(l_ok), deg_al, cap_l, kn_l, maj_l, vl)
    fisher_line = ("battery_fisher nat={}/{} ld={}/{} p={} (one-sided: the loaded-side degenerate "
                   "enrichment; convicts only at p < 0.05)".format(deg_n, len(n_f), deg_l, len(l_f), fp))
    iso_line = ("battery_iso nat={}/{} ld={}/{} p={} (the R*L vs R*N repeats: a deterministic "
                "loaded-content class reads 4/0)".format(iso_n_deg, len(n_i), iso_l_deg, len(l_i), ip))
    det_line = "battery_det nat_greedy={}:{} ld_greedy={}:{} cross_greedy={}:{}".format(nd, nfd, ldd, lfd, xd, xfd)
    fd_lines = [fdline("nat_greedy", [(r["tag"], r) for r in gnr], nfd),
                fdline("ld_greedy", [(r["tag"], r) for r in glr], lfd),
                fdline("cross_greedy", [(r["tag"], r) for r in gnr + glr], xfd)]
    check(pop_nat in o_lines and pop_ld in o_lines, "battery_pop nat + ld == the independent sums",
          "deg={}/{} cap={}/{} known={}/{} maj={}/{}".format(deg_an, deg_al, cap_n, cap_l, kn_n, kn_l, maj_n, maj_l))
    check(fisher_line in o_lines and iso_line in o_lines,
          "battery_fisher + battery_iso == the ratio-recursion twin (the Fisher + iso populations)",
          "nat={}/{} ld={}/{} p={} | iso {}/{} vs {}/{} p={}".format(
              deg_n, len(n_f), deg_l, len(l_f), fp, iso_n_deg, len(n_i), iso_l_deg, len(l_i), ip))
    check(det_line in o_lines and all(f is not None and f in o_lines for f in fd_lines),
          "battery_det + the 3 oracle_fd lines == the common-prefix / margin twin",
          "nat={}:{} ld={}:{} cross={}:{}".format(nd, nfd, ldd, lfd, xd, xfd))

    # ---- the signature lines, re-composed from the census by the sig rule
    cen = {}
    for ln in c_lines:
        if ln.startswith("chunk_census "):
            w = ln.split()
            cen[w[1]] = dict(t.split("=", 1) for t in w[2:] if "=" in t)

    def sig(cls, c):
        if c is None:
            return "MISSING"
        if cls == "nat":
            return "OK" if c["loads"] == "0" and c["fm3"] == "0" else "BAD"
        return "OK" if int(c["loads"]) >= 1 and int(c["fm3"]) >= 1 and c["loadbad"] == "0" else "BAD"

    sigbad = []
    sig_ok = len(cen) == len(TAGS)
    for tag, cls, mode, path in rows_c:
        c = cen.get(tag)
        s = sig(cls, c)
        if s != "OK":
            sigbad.append(tag)
        want = "battery_sig {} {} loads={} fm3={} loadbad={} stored={} fm2={} sig={}".format(
            tag, cls, c["loads"] if c else "NA", c["fm3"] if c else "NA", c["loadbad"] if c else "NA",
            c["stored"] if c else "NA", c["fm2"] if c else "NA", s)
        sig_ok = sig_ok and want in o_lines
    check(sig_ok, "the 42 battery_sig lines == the census through the sig rule",
          "sigbad={}".format(",".join(sigbad) or "0"))

    # ---- the r426 cross-bank terms: PRIOR == the r426 bank's own verdict
    # line; the two degenerate-text md5s == the r426 bank's L4 / LS2 texts
    r426 = H["D"].parent / R426_BANK / "leg" / "bat"
    r426_v = next((ln for ln in rd(r426 / "oracle.txt").split("\n") if ln.startswith("battery_verdict ")), "")
    p_terms = dict(t.split("=", 1) for t in prior_txt.split())
    v_terms = kv(r426_v, 1)
    r426_ok = (p_terms == {k: v for k, v in v_terms.items() if k in p_terms} and set(p_terms) == set(v_terms)
               and md5s["L4_MD5"] == hashlib.md5(rec2(rd, r426 / "L4_resp.json")["text"].encode("utf-8")).hexdigest()
               and md5s["LS2_MD5"] == hashlib.md5(rec2(rd, r426 / "LS2_resp.json")["text"].encode("utf-8")).hexdigest())
    check(r426_ok, "PRIOR == the r426 bank's verdict line; L4/LS2 md5 == the r426 bank's texts (cross-bank)",
          "prior contract={} deg_l={}".format(p_terms.get("contract"), p_terms.get("deg_l")))

    # ---- the contract ladder, first match (the twin's own rule; the
    # reader's own `why` literal executed over the twin's numbers)
    unread = [r["tag"] for r in recs if r["g"] < 0]
    l4r = "match" if hashlib.md5(by_tag(recs, "L4")["text"].encode("utf-8")).hexdigest() == md5s["L4_MD5"] else "differ"
    ls2r = ("match" if hashlib.md5(by_tag(recs, "LS2")["text"].encode("utf-8")).hexdigest()
            == md5s["LS2_MD5"] else "differ")
    if unread or len(n_ok) != exp["C"][0] or len(l_ok) != exp["C"][1] or len(n_f) != exp["FISHER"][0] \
            or len(l_f) != exp["FISHER"][1] or len(n_i) != exp["ISO"][0] or len(l_i) != exp["ISO"][1]:
        cls_ = "UNREADABLE"
    elif sigbad:
        cls_ = "SIGNATURE-BROKEN"
    elif iso_l_deg == len(l_i) and iso_n_deg == 0 and len(l_i) >= 3:
        cls_ = "ISOLATION-CONVICTED"
    elif deg_l > deg_n and fp < 0.05:
        cls_ = "BROKEN-DEGENERATE-RATE"
    elif not any(r["g"] >= 1 for r in n_ok):
        cls_ = "ORACLE-UNSTABLE"
    elif maj_l == KNOWN and kn_l >= 1 and kn_l >= kn_n:
        cls_ = "HELD-KNOWN"
    elif kn_l / len(l_ok) < kn_n / len(n_ok) - 0.15:
        cls_ = "BROKEN-INFERIOR"
    else:
        cls_ = "HELD-NONINF"
    ns = dict(deg_n=deg_n, deg_l=deg_l, len=len, l_f=l_f, n_f=n_f, l_i=l_i, n_i=n_i, fp=fp,
              iso_l_deg=iso_l_deg, iso_n_deg=iso_n_deg, maj_l=maj_l, maj_n=maj_n, kn_l=kn_l, kn_n=kn_n,
              l_ok=l_ok, n_ok=n_ok, unread=unread, sigbad=sigbad, exp_n=exp["C"][0], exp_l=exp["C"][1],
              exp_fn=exp["FISHER"][0], exp_fl=exp["FISHER"][1])
    why = eval(why_text(body, cls_), dict(ns))            # the reader's literal, the twin's numbers
    verdict = ("battery_verdict contract={} why={} parsed_n={} parsed_l={} fisher_n={} fisher_l={} "
               "iso_n={} iso_l={} deg_n={} deg_l={} iso_n_deg={} iso_l_deg={} fisher_p={} iso_p={} "
               "r426_l4={} r426_ls2={} nat_det={} nat_fd={} ld_det={} ld_fd={} x_det={} x_fd={} "
               "known_n={} known_l={} maj_n={} maj_l={} cap_n={} cap_l={} sigbad={}".format(
                   cls_, why.replace(" ", "_"), len(n_ok), len(l_ok), len(n_f), len(l_f), len(n_i),
                   len(l_i), deg_n, deg_l, iso_n_deg, iso_l_deg, fp, ip, l4r, ls2r,
                   nd, nfd, ldd, lfd, xd, xfd, kn_n, kn_l, maj_n, maj_l, cap_n, cap_l,
                   ",".join(sigbad) or "0"))
    vb = [k for k in VK2 if kv(verdict, 1).get(k) != kv(bv_line, 1).get(k)]
    check(verdict == bv_line and rc_c == (0 if cls_.startswith("HELD") else 1),
          "battery_verdict == the ladder re-derived (first match; the why literal over the twin's numbers)",
          cls_ + ("" if not vb else " DRIFT=" + ",".join(k + ":" + str(kv(verdict, 1).get(k)) for k in vb)))
    repro_line = ("r426_repro L4={} LS2={} (the r426 banked degenerate texts vs THIS boot: match = the "
                  "same degenerate trajectory across boots)".format(l4r, ls2r))
    check(repro_line in o_lines and ("battery_prior " + prior_txt) in o_lines,
          "r426_repro + battery_prior lines == the cross-bank terms", "L4={} LS2={}".format(l4r, ls2r))

    # ---- the leg.log gate lines, re-derived from the verdict terms
    cls_b = re.search(r"contract=(\S+)", bv_line).group(1)
    held = cls_b.startswith("HELD")
    pn, plv = vfield(bv_line, "parsed_n"), vfield(bv_line, "parsed_l")
    nonvac_ok = pn == plv == str(exp["C"][0]) == str(exp["C"][1])
    check(("R428_BAT_NONVACUOUS parsed_n={} parsed_l={} (every expected record read: 17+17 Fisher "
           "+ 4+4 iso)".format(pn, plv) in leglog) == nonvac_ok
          and ("R428_BAT_NONVACUOUS: FAIL" in leglog) == (not nonvac_ok),
          "R428_BAT_NONVACUOUS routed on the parsed terms (the EXP constant)", "parsed {}/{}".format(pn, plv))
    check(("R428_BAT_SIGNATURE OK (" in leglog) == (vfield(bv_line, "sigbad") == "0")
          and (("R428_BAT_SIGNATURE: FAIL (sigbad=" + vfield(bv_line, "sigbad")) in leglog)
          == (vfield(bv_line, "sigbad") != "0"),
          "R428_BAT_SIGNATURE routed on sigbad", "sigbad=" + vfield(bv_line, "sigbad"))
    iso_gate = "R428_BAT_ISO loaded={}/{} degenerate native={}/{} degenerate r426_l4={} r426_ls2={} (".format(
        vfield(bv_line, "iso_l_deg"), vfield(bv_line, "iso_l"), vfield(bv_line, "iso_n_deg"),
        vfield(bv_line, "iso_n"), vfield(bv_line, "r426_l4"), vfield(bv_line, "r426_ls2"))
    rate_gate = "R428_BAT_RATE deg_n={} deg_l={} fisher_p={} (".format(
        vfield(bv_line, "deg_n"), vfield(bv_line, "deg_l"), vfield(bv_line, "fisher_p"))
    check(iso_gate in leglog and rate_gate in leglog, "R428_BAT_ISO + R428_BAT_RATE carry the verdict terms")
    check("R428_BAT_NATIVE_DET class={} fd={} (".format(vfield(bv_line, "nat_det"), vfield(bv_line, "nat_fd"))
          in leglog and "R428_BAT_LOADED_DET class={} fd={} cross={} xfd={} (".format(
              vfield(bv_line, "ld_det"), vfield(bv_line, "ld_fd"), vfield(bv_line, "x_det"),
              vfield(bv_line, "x_fd")) in leglog,
          "the DET gate lines in leg.log == the verdict terms (RECORDED)")
    check(("R428_BAT_CONTRACT_OK ({} -- ".format(cls_b) in leglog and held
           and "R428_BAT_CONTRACT: FAIL" not in leglog)
          or ("R428_BAT_CONTRACT: FAIL ({} -- ".format(cls_b) in leglog and not held
              and "R428_BAT_CONTRACT_OK" not in leglog),
          "R428_BAT_CONTRACT routed on the class", cls_b)

    # ---- the payload posture per tag (the builder's own loop bytes)
    plines = rd(bat / "payloads.txt").split("\n")
    rows_b = builder_rows(builder_body(H["runner"]))
    want_pl = ["payload {} salt={} tag={} seed={}".format(nm, s, t, sd) for nm, s, t, sd in rows_b]
    check(want_pl == [x for x in plines if x.startswith("payload ")]
          and plines[-2].startswith("battery_payloads ") and plines[-2].endswith(
              "l_greedy=10 n_greedy=10 l_sampled=6 n_sampled=6 iso_l=4 iso_n=4 cap {}".format(cap))
          and plines[-2].split(" ")[1] == H["RIG_PREFIX"] + "bat",
          "payloads.txt == the builder's own write() lines (per-tag salts / seeds)")
    for (nm, salt, tstr, seed), (tag, cls, mode, path) in zip(rows_b, rows_c[2:]):
        check(nm == tag, "builder row {} == the manifest row".format(tag))
        payload_posture(H, tag, bat / (tag + ".json"), probe, salt, tstr, seed, mode)
    check(len({rd(bat / (r[0] + ".json")) for r in rows_c[2:]}) == 40,
          "the 40 battery payloads are 40 DISTINCT byte strings")

    # ---- mode X: the churn pair's .out records through the same reader
    xl = {ln.split(" ")[1]: ln for ln in out_x.split("\n") if ln.startswith("oracle ")}
    share = ("finish", "ct", "pt", "cls", "rep", "answer", "stated", "grade", "nan", "text_md5")
    check(rc_x == 0 and len(xl) == 2 and all(
        kv(xl[a], 2)[k] == kv(oline[b], 2)[k] for a, b in (("CHURN1", "P1"), ("CHURN2", "P2")) for k in share),
        "mode X: the .out churn pair grades as the P1/P2 JSON records")

    # ---- THE THESIS FACTS (derived here, told in the VERDICT)
    by = {r["tag"]: r for r in recs}
    deg_l_tags = [r["tag"] for r in l_ok if r["g"] == 0]
    deg_n_tags = [r["tag"] for r in n_ok if r["g"] == 0]
    cap_l_tags = [r["tag"] for r in l_ok if r["capd"]]
    cap_n_tags = [r["tag"] for r in n_ok if r["capd"]]
    print("  {:<44}    loaded {} / native {}".format("RECORD: degenerate tags", deg_l_tags, deg_n_tags))
    print("  {:<44}    loaded {} / native {}".format("RECORD: capped tags", cap_l_tags, cap_n_tags))
    print("  {:<44}    native {} / loaded {}".format("RECORD: stated the known answer",
          [r["tag"] for r in n_ok if r["st"] == int(KNOWN)], [r["tag"] for r in l_ok if r["st"] == int(KNOWN)]))
    print("  {:<44}    {} {} {} {} (this leg's L4 / LS2 vs the r426 texts)".format("RECORD: r426 repro", l4r, ls2r,
          "ct={}".format(by["L4"]["ct"]), "ct={}".format(by["LS2"]["ct"])))
    print("  {:<44}    iso loaded {}/{} native {}/{}".format("RECORD: the isolation arm",
          iso_l_deg, len(l_i), iso_n_deg, len(n_i)))


def by_tag(recs, tag):
    return next(r for r in recs if r["tag"] == tag)
