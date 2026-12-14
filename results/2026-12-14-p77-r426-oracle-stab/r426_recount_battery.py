# r426_recount_battery.py -- THE BATTERY SECTION: the robust-answer battery
# on the cell-C engine (21 records) + the cell-F LMC-off native control
# (9 records).
#   THE EMBEDDED READER, VERBATIM: oracle_read (the runner's heredoc python
#     reader) is extracted from the AS-RUN runner bytes and re-executed with
#     its own body on STDIN in all THREE modes -- C (the battery), F (the
#     cell-F control), X (the churn pair's .out records) -- over a REBUILT
#     manifest whose every row is the banked row with the rig-absolute record
#     path remapped to the bank's leg/ copy (each path must EXIST). Its stdout
#     must be BYTE-IDENTICAL to the banked oracle.txt; its rc the recorded
#     contract (1 = BROKEN, 0 = HELD / the native control OK).
#   THE INDEPENDENT RE-GRADE (a twin written fresh, never extracted): every
#     record re-graded from the RAW API JSON -- the rep metrics by groupby /
#     Counter, the script-class census, a RUN-CENTRED stated-cue finder
#     against the reader's cue-centred regex, the grade rule -- and compared
#     to the banked oracle line field by field.
#   THE POPULATIONS: the class sums, the token-determinism classes (the
#     common prefix through commonprefix), the majority, the top-2 margins at
#     the first divergence, the contract rule (first match), the signature
#     lines re-composed from the census; the payload posture per tag; the
#     leg.log gate lines re-derived from the verdict lines (the vfield twin).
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

BTAGS = (["P1", "P2"] + ["L{}".format(n) for n in range(1, 5)] + ["N{}".format(n) for n in range(1, 4)]
         + ["LS{}".format(n) for n in range(1, 7)] + ["NS{}".format(n) for n in range(1, 7)])
FTAGS = ["F0", "F0b", "F1"] + ["FS{}".format(n) for n in range(1, 7)]
KNOWN = "1400"
CAP = 1024
FIELDS = ("ok", "src", "finish", "ct", "pt", "cls", "rep", "answer", "stated", "grade", "nan", "n_ids",
          "ids_md5", "text_md5", "p1", "p2")


def bpop(tag):
    """the runner's own printf loops: tag -> (population, mode)"""
    if tag == "P1" or tag in ("N1", "N2", "N3"):
        return "nat", "greedy"
    if tag in ("P2", "L1", "L2", "L3", "L4"):
        return "ld", "greedy"
    if tag.startswith("LS"):
        return "ld", "sampled"
    return "nat", "sampled"                      # NS1..NS6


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


def grade2(r, refs):
    text = r["text"]
    dom, zr = rep2(text)
    rep = dom >= 0.25 or zr < 0.10
    coh = coh2(text)
    fin, ct = r["finish"], r["ct"]
    capd = fin == "length" or (fin == "" and ct >= CAP)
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


def vfield(line, key):
    m = re.search(r" " + re.escape(key) + r"=([^ ]*)(?: |$)", line)
    return m.group(1) if m else ""


def remapped(H, manifest):
    """the REBUILT manifest: each banked row with its rig-absolute record path
    remapped to the bank copy -- ONE prefix substitution; the churn pair
    additionally carries its post-restore cellC_ basename. Every remapped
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
    fd, tmp = tempfile.mkstemp(prefix="r426man_", suffix=".txt")
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("".join("{}\t{}\t{}\t{}\n".format(*r) for r in rows))
    return tmp, rows


def out_vs_json(H, tag, out_path, resp_path, rec):
    """the banked .out record (the runner's own text capture) == the raw API
    response: the decoded FULL body, prompt/completion tokens, finish, the
    nan count."""
    # the churn pair's records carry the probe pass's own tags (CHURN1 / CHURN2)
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
    """the builder's write(): the printed tag is the BARE lmcache tag string
    (n1 / ns1 / None); the payload carries it under kv_transfer_params"""
    want_tag = {"lmcache.tag.arc": tagstr} if tagstr else None
    p = json.loads(H["rd"](ppath))
    base = (p.get("prompt") == probe["prompt"] and p.get("max_tokens") == probe["max_tokens"]
            and p.get("cache_salt") == salt and p.get("kv_transfer_params") == want_tag)
    if mode == "greedy":
        base = base and p.get("temperature") == 0 and p.get("logprobs") == 2 and "seed" not in p
    else:
        base = base and (p.get("temperature") == 1.0 and p.get("top_k") == 20 and p.get("top_p") == 0.95
                         and p.get("seed") == seed and p.get("logprobs") == 1)
    H["check"](base, tag + " payload posture ({} {} seed={})".format(mode, salt, seed),
               "tag={}".format(tagstr))
    return p


def run(H):
    leg, markers, leglog = H["LEG"], H["markers"], H["leglog"]
    rd, check = H["rd"], H["check"]
    bat, cf = leg / "bat", leg / "cellF"
    mlines = markers.split("\n")
    body = H["grab_heredoc"]("oracle_read")
    refs = (re.search(r'^P1_MD5 = "([0-9a-f]{32})"$', body, re.M).group(1),
            re.search(r'^P2_MD5 = "([0-9a-f]{32})"$', body, re.M).group(1))
    probe = json.loads(rd(leg / "cellC_churn" / "churn_probe.json"))

    # ================= THE BATTERY (cell C, the LMCache-on engine) ==========
    print("  -- the battery: the oracle reader re-executed VERBATIM (mode C)")
    tmp_c, rows_c = remapped(H, bat / "manifest.txt")
    tmp_f, rows_f = remapped(H, cf / "manifest.txt")
    tmp_r, rows_r = remapped(H, cf / "ref_manifest.txt")
    try:
        rc_c, out_c, err_c = H["run_stdin"](body, ["C", bat / "census.txt", tmp_c], rcs=(0, 1))
        rc_x, out_x, _ = H["run_stdin"](body, ["X", leg / "cellC_churn_pass1.out", leg / "cellC_churn_pass2.out"])
        bv_line = H["mline"]("battery_verdict ")
        cmaj = vfield(bv_line, "maj_n")
        rc_f, out_f, err_f = H["run_stdin"](body, ["F", tmp_f, tmp_r, cmaj], rcs=(0, 1))
    finally:
        for t in (tmp_c, tmp_f, tmp_r):
            os.unlink(t)
    o_txt, f_txt = rd(bat / "oracle.txt"), rd(cf / "oracle.txt")
    check(rc_c == 1 and out_c == o_txt, "oracle.txt == the verbatim reader (mode C), rc=1 BROKEN",
          "lines={}".format(len(o_txt.split("\n")) - 1))
    check([r[0] for r in rows_c] == BTAGS and all((r[1], r[2]) == bpop(r[0]) for r in rows_c),
          "the manifest: 21 rows, the populations per the printf loops")
    check(rd(bat / "records.txt") == "".join(ln + "\n" for ln in o_txt.split("\n") if ln.startswith("oracle ")),
          "records.txt == the oracle lines of oracle.txt")
    check("\n".join(mlines[81:130]) == o_txt.rstrip("\n"), "markers lines 82-130 == oracle.txt")
    check("\n".join(mlines[39:81]) == rd(bat / "census.txt").rstrip("\n"),
          "markers lines 40-81 == the battery census.txt")

    # ---- the independent re-grade, record by record
    oline = {ln.split(" ")[1]: ln for ln in o_txt.split("\n") if ln.startswith("oracle ")}
    recs = []
    for tag, cls, mode, path in rows_c:
        r = rec2(rd, path)
        twin = grade2(r, refs)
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
    gnr = [r for r in nat if r["mode"] == "greedy" and r["ids"]]
    glr = [r for r in ldr if r["mode"] == "greedy" and r["ids"]]
    deg_n, deg_l = sum(r["g"] == 0 for r in n_ok), sum(r["g"] == 0 for r in l_ok)
    cap_n, cap_l = sum(r["capd"] for r in n_ok), sum(r["capd"] for r in l_ok)
    kn_n, kn_l = sum(r["st"] == int(KNOWN) for r in n_ok), sum(r["st"] == int(KNOWN) for r in l_ok)
    maj_n, vn = maj2(n_ok)
    maj_l, vl = maj2(l_ok)
    nd, nfd = det2([r["ids"] for r in gnr])
    ldd, lfd = det2([r["ids"] for r in glr])
    xd, xfd = det2([r["ids"] for r in gnr + glr])
    pop_nat = "battery_pop nat n={} parsed={} degenerate={} capped={} known={} maj={} voters={}".format(
        len(nat), len(n_ok), deg_n, cap_n, kn_n, maj_n, vn)
    pop_ld = "battery_pop ld n={} parsed={} degenerate={} capped={} known={} maj={} voters={}".format(
        len(ldr), len(l_ok), deg_l, cap_l, kn_l, maj_l, vl)
    det_line = "battery_det nat_greedy={}:{} ld_greedy={}:{} cross_greedy={}:{}".format(nd, nfd, ldd, lfd, xd, xfd)
    fd_lines = [fdline("nat_greedy", [(r["tag"], r) for r in gnr], nfd),
                fdline("ld_greedy", [(r["tag"], r) for r in glr], lfd),
                fdline("cross_greedy", [(r["tag"], r) for r in gnr + glr], xfd)]
    o_lines = o_txt.split("\n")
    check(pop_nat in o_lines and pop_ld in o_lines, "battery_pop nat + ld == the independent sums",
          "deg={}/{} cap={}/{} known={}/{} maj={}/{}".format(deg_n, deg_l, cap_n, cap_l, kn_n, kn_l, maj_n, maj_l))
    check(det_line in o_lines and all(f is not None and f in o_lines for f in fd_lines),
          "battery_det + the 3 oracle_fd lines == the common-prefix / margin twin",
          "nat={}:{} ld={}:{} cross={}:{}".format(nd, nfd, ldd, lfd, xd, xfd))

    # ---- the signature lines, re-composed from the census by the sig rule
    cen = {}
    for ln in rd(bat / "census.txt").split("\n"):
        if ln.startswith("chunk_census "):
            w = ln.split()
            cen[w[1]] = dict(t.split("=", 1) for t in w[2:] if "=" in t)

    def sig(cls, c):
        if cls == "nat":
            return "OK" if c["loads"] == "0" and c["fm3"] == "0" else "BAD"
        return "OK" if int(c["loads"]) >= 1 and int(c["fm3"]) >= 1 and c["loadbad"] == "0" else "BAD"

    sigbad = []
    sig_ok = True
    for tag, cls, mode, path in rows_c:
        c = cen[tag]
        s = sig(cls, c)
        if s != "OK":
            sigbad.append(tag)
        want = "battery_sig {} {} loads={} fm3={} loadbad={} stored={} fm2={} sig={}".format(
            tag, cls, c["loads"], c["fm3"], c["loadbad"], c["stored"], c["fm2"], s)
        sig_ok = sig_ok and want in o_lines
    check(sig_ok and not sigbad, "the 21 battery_sig lines == the census through the sig rule (sigbad=0)")

    # ---- the contract rule, first match (the twin's own composition)
    unread = [r["tag"] for r in recs if r["g"] < 0]
    if unread or len(n_ok) != 10 or len(l_ok) != 11:
        cls_, why = "UNREADABLE", "unread={} parsed_n={}/10 parsed_l={}/11".format(",".join(unread) or "-",
                                                                                    len(n_ok), len(l_ok))
    elif sigbad:
        cls_, why = "SIGNATURE-BROKEN", "sigbad=" + ",".join(sigbad)
    elif deg_l > deg_n or (any(r["g"] == 0 for r in glr) and all(r["g"] >= 1 for r in gnr)):
        cls_, why = "BROKEN-DEGENERATE", "deg_n={} deg_l={}".format(deg_n, deg_l)
    elif not any(r["g"] >= 1 for r in n_ok):
        cls_, why = "ORACLE-UNSTABLE", "no coherent native record"
    elif maj_l == KNOWN and kn_l >= 1 and kn_l >= kn_n:
        cls_, why = "HELD-KNOWN", "the loaded majority states the known answer"
    elif kn_l / len(l_ok) < kn_n / len(n_ok) - 0.15:
        cls_, why = "BROKEN-INFERIOR", "known ld {}/{} < nat {}/{}".format(kn_l, len(l_ok), kn_n, len(n_ok))
    else:
        cls_, why = "HELD-NONINF", "the loaded majority is not inferior to native (majority {} vs {})".format(
            maj_l, maj_n)
    verdict = ("battery_verdict contract={} why={} parsed_n={} parsed_l={} nat_det={} nat_fd={} "
               "ld_det={} ld_fd={} x_det={} x_fd={} known_n={} known_l={} maj_n={} maj_l={} "
               "deg_n={} deg_l={} cap_n={} cap_l={} sigbad={}".format(
                   cls_, why.replace(" ", "_"), len(n_ok), len(l_ok), nd, nfd, ldd, lfd, xd, xfd,
                   kn_n, kn_l, maj_n, maj_l, deg_n, deg_l, cap_n, cap_l, ",".join(sigbad) or "0"))
    vk = ("contract", "why", "parsed_n", "parsed_l", "nat_det", "nat_fd", "ld_det", "ld_fd", "x_det", "x_fd",
          "known_n", "known_l", "maj_n", "maj_l", "deg_n", "deg_l", "cap_n", "cap_l", "sigbad")
    vb = [k for k in vk if kv(verdict, 1).get(k) != kv(bv_line, 1).get(k)]
    check(verdict == bv_line and rc_c == (0 if cls_.startswith("HELD") else 1),
          "battery_verdict == the contract rule re-derived (first match)",
          cls_ + ("" if not vb else " DRIFT=" + ",".join(k + ":" + str(kv(verdict, 1).get(k)) for k in vb)))
    check(mlines[130] == "R426_BAT_RECORD " + bv_line, "R426_BAT_RECORD == the verdict line")
    check(vfield(bv_line, "parsed_n") == "10" and vfield(bv_line, "parsed_l") == "11"
          and "R426_BAT_NONVACUOUS parsed_n=10 parsed_l=11 (every expected record read)" in leglog
          and vfield(bv_line, "sigbad") == "0" and "R426_BAT_SIGNATURE OK (" in leglog
          and "R426_BAT_CONTRACT: FAIL ({} -- ".format(cls_) in leglog
          and "R426_BAT_CONTRACT_OK" not in leglog and "R426_BAT_PAYLOADS" not in leglog,
          "the BAT gate lines in leg.log == the verdict terms (the honest RED)",
          "GATE_FAIL +1 on the contract leg only")
    check("R426_BAT_NATIVE_DET class={} fd={} (".format(vfield(bv_line, "nat_det"), vfield(bv_line, "nat_fd"))
          in leglog and "R426_BAT_LOADED_DET class={} fd={} cross={} xfd={} (".format(
              vfield(bv_line, "ld_det"), vfield(bv_line, "ld_fd"), vfield(bv_line, "x_det"),
              vfield(bv_line, "x_fd")) in leglog,
          "the DET gate lines in leg.log == the verdict terms (RECORDED)")

    # ---- the payload posture per tag (the builder's own write() rule)
    plines = rd(bat / "payloads.txt").split("\n")
    want_pl = []
    for tag, cls, mode, path in rows_c:
        if tag in ("P1", "P2"):
            continue
        n = int(tag[-1])
        if tag.startswith("LS"):
            salt, tstr, seed = "arc" + tag, None, 42600 + n
        elif tag.startswith("NS"):
            salt, tstr, seed = "arc" + tag, "ns{}".format(n), 42620 + n
        elif tag[0] == "L":
            salt, tstr, seed = "arc" + tag, None, None
        else:                                   # N1..N3
            salt, tstr, seed = "arc" + tag, "n{}".format(n), None
        payload_posture(H, tag, bat / (tag + ".json"), probe, salt, tstr, seed, mode)
        want_pl.append("payload {} salt={} tag={} seed={}".format(tag, salt, tstr, seed))
    check(want_pl == [x for x in plines if x.startswith("payload ")]
          and plines[-2].startswith("battery_payloads ") and plines[-2].endswith(
              "l_greedy=4 n_greedy=3 l_sampled=6 n_sampled=6 cap 1024"),
          "payloads.txt == the builder's write() lines (per-tag salts / seeds)")
    check(len({rd(bat / (r[0] + ".json")) for r in rows_c[2:]}) == 19,
          "the 19 battery payloads are 19 DISTINCT byte strings")

    # ---- mode X: the churn pair's .out records through the same reader
    xl = {ln.split(" ")[1]: ln for ln in out_x.split("\n") if ln.startswith("oracle ")}
    share = ("finish", "ct", "pt", "cls", "rep", "answer", "stated", "grade", "nan", "text_md5")
    check(rc_x == 0 and len(xl) == 2 and all(
        kv(xl[a], 2)[k] == kv(oline[b], 2)[k] for a, b in (("CHURN1", "P1"), ("CHURN2", "P2")) for k in share),
          "mode X: the .out churn pair grades as the P1/P2 JSON records")

    # ---- THE THESIS FACTS (derived here, told in the VERDICT)
    by = {r["tag"]: r for r in recs}
    deg_tags = [r["tag"] for r in l_ok if r["g"] == 0]
    check(deg_tags == ["L4", "LS2"] and all(by[t]["zr"] < 0.10 and by[t]["dom"] < 0.25 for t in deg_tags),
          "the loaded degenerates: L4 (greedy) + LS2 (sampled), both by the zr leg",
          "L4 zr={:.4f} LS2 zr={:.4f}".format(by["L4"]["zr"], by["LS2"]["zr"]))
    n1001 = [r["tag"] for r in n_ok if r["st"] == 1001]
    check(by["P1"]["st"] == 1001 and maj_n == KNOWN and n1001 == ["P1"],
          "P1's 1001 is a MINORITY native read (1 of {} voters; the majority 1400)".format(vn),
          "natives stating 1001: " + ",".join(n1001))

    # ================= CELL F: the LMC-off native control ==================
    print("  -- cell F: the oracle reader re-executed VERBATIM (mode F)")
    fv_line = H["mline"]("f_verdict ")
    check(rc_f == 0 and out_f == f_txt, "cellF/oracle.txt == the verbatim reader (mode F), rc=0",
          "cmaj={} lines={}".format(cmaj, len(f_txt.split("\n")) - 1))
    check([r[0] for r in rows_f] == FTAGS and all(r[1] == "nat" for r in rows_f)
          and all(r[2] == ("sampled" if r[0].startswith("FS") else "greedy") for r in rows_f)
          and [r[0] for r in rows_r] == ["P1", "N1", "N2", "N3"]
          and all(r[1] == "nat" and r[2] == "greedy" for r in rows_r),
          "the cell-F manifest: 9 native rows + the 4-row greedy reference")
    check("\n".join(mlines[133:147]) == f_txt.rstrip("\n"), "markers lines 134-147 == cellF/oracle.txt")
    fline = {ln.split(" ")[1]: ln for ln in f_txt.split("\n") if ln.startswith("oracle ")}
    frecs = []
    for tag, cls, mode, path in rows_f:
        r = rec2(rd, path)
        twin = grade2(r, refs)
        bad = [k for k in FIELDS if kv(fline[tag], 2).get(k) != twin[k]]
        r["tag"], r["mode"] = tag, mode
        frecs.append(r)
        check(not bad and len(r["ids"]) == r["ct"], "re-grade {} (LMC-off {}) == the oracle line".format(tag, mode),
              "grade={} stated={} answer={}".format(twin["grade"], twin["stated"], twin["answer"][:12])
              + ("" if not bad else " DRIFT=" + ",".join(bad)))
        out_vs_json(H, tag, path.with_name(path.name.replace("_resp.json", ".out")), path, r)
    fok = [r for r in frecs if r["g"] >= 0]
    fdeg = sum(r["g"] == 0 for r in fok)
    fcap = sum(r["capd"] for r in fok)
    fnan = sum(r["nan"] for r in fok)
    gd = {r["tag"]: r for r in frecs if r["mode"] == "greedy" and r["ids"]}
    gdeg = sum(r["g"] == 0 for r in frecs if r["mode"] == "greedy")
    cref = [(t, next(r for r in recs if r["tag"] == t)) for t, _c, _m, _p in rows_r]
    (wd, wfd), (sd, sfd) = det2([gd["F0"]["ids"], gd["F0b"]["ids"]]), det2([gd["F0"]["ids"], gd["F1"]["ids"]])
    ordered = cref + [(t, gd[t]) for t in sorted(gd)]
    xbd, xbfd = det2([r["ids"] for _t, r in ordered])
    cd, cfd = det2([r["ids"] for _t, r in cref])
    fmaj, fvl = maj2(fok)
    fkn = sum(r["st"] == int(KNOWN) for r in fok)
    f_lines = f_txt.split("\n")
    check("f_det warm={}:{} salt={}:{} xboot={}:{} cellc_greedy={}:{}".format(wd, wfd, sd, sfd, xbd, xbfd, cd, cfd)
          in f_lines and all(x is not None and x in f_lines for x in (
              fdline("xboot", ordered, xbfd), fdline("f_warm", [("F0", gd["F0"]), ("F0b", gd["F0b"])], wfd),
              fdline("f_salt", [("F0", gd["F0"]), ("F1", gd["F1"])], sfd))),
          "f_det + the 3 oracle_fd lines == the common-prefix / margin twin",
          "warm={}:{} salt={}:{} xboot={}:{} cellc={}:{}".format(wd, wfd, sd, sfd, xbd, xbfd, cd, cfd))
    fverdict = ("f_verdict parsed={} expected=9 degenerate={} greedy_degenerate={} capped={} nan={} known={} "
                "majority={} voters={} cellc_maj={} warm={} wfd={} salt={} sfd={} xboot={} xbfd={} "
                "cellc_det={} cellc_fd={}".format(len(fok), fdeg, gdeg, fcap, fnan, fkn, fmaj, fvl, cmaj, wd, wfd,
                                                  sd, sfd, xbd, xbfd, cd, cfd))
    check(fverdict == fv_line and rc_f == (0 if (len(fok) == 9 and gdeg == 0 and fnan == 0) else 1),
          "f_verdict == the control rule re-derived (9 parsed, greedy clean, no nan)")
    check(mlines[147] == "R426_F_RECORD " + fv_line and "R426_F_NATIVE_OK (" in leglog
          and "R426_F_NATIVE: FAIL" not in leglog, "R426_F_RECORD == f_verdict; the native gate OK")
    check("R426_F_XBOOT class={} fd={} (".format(vfield(fv_line, "xboot"), vfield(fv_line, "xbfd")) in leglog
          and "R426_F_DET warm={}/{} salt={}/{} cellc={}/{} known={} majority={} (".format(
              vfield(fv_line, "warm"), vfield(fv_line, "wfd"), vfield(fv_line, "salt"), vfield(fv_line, "sfd"),
              vfield(fv_line, "cellc_det"), vfield(fv_line, "cellc_fd"), vfield(fv_line, "known"),
              vfield(fv_line, "majority")) in leglog,
          "the F DET gate lines in leg.log == the f_verdict terms (RECORDED)")

    # ---- the cell-F payload posture (no payload carries kv_transfer_params)
    fpl = rd(cf / "payloads.txt").split("\n")
    payload_posture(H, "F1", cf / "F1.json", probe, "arcF1", None, None, "greedy")
    for n in range(1, 7):
        payload_posture(H, "FS{}".format(n), cf / "FS{}.json".format(n), probe, "arcFS{}".format(n), None,
                        42640 + n, "sampled")
    check(fpl == ["cellf_payloads " + H["RIG_PREFIX"] + "cellF f0=probe-verbatim f0b=probe-verbatim "
                  "f1=salt+greedy fs_sampled=6 cap 1024", ""],
          "cellF/payloads.txt == the builder's closing line")
    # ---- THE THESIS FACTS, cell F (the warm nondeterminism on the LMC-off path)
    fby = {r["tag"]: r for r in frecs}
    check(fby["F0"]["text"] == by["P1"]["text"],
          "cell F's F0 text == cell C's P1 text (byte-identical across boots)",
          hashlib.md5(fby["F0"]["text"].encode("utf-8", "replace")).hexdigest()[:12])
    check(fby["F0"]["st"] == 1001 and fby["F0b"]["st"] == int(KNOWN) and fby["F0"]["g"] == 2
          and fby["F0b"]["g"] == 2 and fby["F0"]["fin"] == "stop" and fby["F0b"]["fin"] == "stop"
          and wd == "NONDET" and wfd == 22,
          "THE WARM NONDET: the same LMC-off greedy request answered 1001 then 1400 (both coherent)",
          "common prefix {} tokens; F0 ct={} F0b ct={}".format(wfd, fby["F0"]["ct"], fby["F0b"]["ct"]))
    check(fmaj == KNOWN and fvl == 8 and fdeg == 1 and "FS3" in [r["tag"] for r in fok if r["g"] == 0],
          "cell F: majority 1400 over 8 of 9; one SAMPLED native degenerate (FS3)")
