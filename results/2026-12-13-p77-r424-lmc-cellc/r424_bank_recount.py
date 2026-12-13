# r424_bank_recount.py -- the BANK-TIME TWO-READER RECOUNT (the r397 law:
# derived, never retyped; the two-reader law: grep -c counts LINES,
# occurrences count every match). Re-derives every census term of the
# banked markers.txt from the bank's own bytes with the as-run runner's
# own patterns and readers (extracted from the BANKED as_run_tools copy,
# whose md5 is pinned against md5s.txt AND the tracked tree) and asserts
# the census echo.
#   Reader A: REAL GREP -c with the pattern bytes fed through a PATTERN
#     FILE (grep -f) -- byte-exact, no argv element for the pattern at
#     all (the r423 recount's proven trap pair: a python re.compile of a
#     BRE is a DIFFERENT language -- BRE parens are literal -- and a
#     short unquoted argv element reaches MSYS grep.exe mangled). The
#     pattern file carries the bytes verbatim, no trailing newline.
#   Reader B: the python occurrence count over the BRE-translated
#     pattern (parens escaped; char classes identical in both; re.M so
#     a ^ anchor is per-line, as grep reads it).
#   THE FOUR EMBEDDED READERS (r424's own): the runner's rt_census awk,
#     the rt_lineage python, the mtp_class python, the rep_guard python
#     and the churn_class python are EXTRACTED from the as-run runner
#     bytes and EXECUTED VERBATIM over the banked inputs -- each must
#     reproduce its banked markers line BYTE-IDENTICALLY. The second
#     reader for each is an independent re-derivation of the arithmetic.
#   THE ZERO-COUNT LAW (the r424 record): the as-run lineage reader
#     treats a bound file with no row for a worker as wnobound -- but
#     uniq -c prints NOTHING for a count of 0, so a readable empty lo
#     bound file IS the count 0. Reader B applies that one law (the
#     armed-set equality stays the cross-check: a lost NON-empty bound
#     file mis-sets a bound and the armed indices fail range(lo, hi))
#     and the same bytes then read lineage=IDENTITY with every content
#     term unchanged. Both readings are asserted: A byte-identical to
#     the banked line (the as-run record), B the corrected class.
#   Second corpus: the FM census counts ran over the container's live
#     /root/serve_full.log via gcount; the bank copies are
#     serveC_final.log (the full log) + fm_capture_lines.txt (the "[fm"
#     extraction) -- both must agree with the census; any post-census
#     drift shows as a delta and is REPORTED, never silently re-pinned.
#     grep -c exits 1 on zero matches (the law): rc 1 + "0" is a valid
#     zero, rc>1 is a tool death.
import hashlib
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unicodedata
import zlib

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
D = pathlib.Path(__file__).resolve().parent      # the BANK ROOT (no
RIG = D                                          # rig_logs/ this bank)
RUNNER_BANK = D / "as_run_tools" / "r424_lmc_cellc_p74t.sh"
RUNNER_TRACKED = D.parents[1] / "tools" / "ar" / "r424_lmc_cellc_p74t.sh"
MD5S = D / "as_run_tools" / "md5s.txt"
GREP = r"C:\Program Files\Git\usr\bin\grep.exe"

fails = []
ok = 0


def die(msg):
    fails.append(msg)
    print("RECOUNT_FAIL " + msg)


def good():
    global ok
    ok += 1


# ---- provenance: the recount reads the AS-RUN bytes, pinned both ways
rb_bytes = RUNNER_BANK.read_bytes()
rb_md5 = hashlib.md5(rb_bytes).hexdigest()
md5_pin = None
for ln in MD5S.read_text(encoding="utf-8").splitlines():
    w = ln.split()
    # the MSYS md5sum form prints *path (the binary-indicator star --
    # the two-space sidecar law): strip it before the name compare
    if len(w) == 2 and w[1].lstrip("*") == "r424_lmc_cellc_p74t.sh":
        md5_pin = w[0]
tr_md5 = hashlib.md5(RUNNER_TRACKED.read_bytes()).hexdigest()
print("== r424 bank two-reader recount (patterns and embedded readers")
print("   extracted from the AS-RUN runner bytes; reader A = real grep")
print("   -c over the verbatim pattern bytes, reader B = independent")
print("   re-derivation; the embedded readers run verbatim)")
if rb_md5 == md5_pin and md5_pin == tr_md5:
    good()
    print("  provenance     as-run md5 {} == md5s.txt pin == tracked"
          .format(rb_md5))
else:
    die("runner md5 as-run={} md5s={} tracked={}"
        .format(rb_md5, md5_pin, tr_md5))

runner = rb_bytes.decode("utf-8")
serve = (RIG / "serveC_final.log").read_text(encoding="utf-8",
                                             errors="replace")
fmc = (RIG / "fm_capture_lines.txt").read_text(encoding="utf-8",
                                               errors="replace")
boot = (RIG / "r421_boot_lines.txt").read_text(encoding="utf-8",
                                               errors="replace")
r421l = (RIG / "r421_lines.txt").read_text(encoding="utf-8",
                                           errors="replace")
rtl = (RIG / "rt_lines.txt").read_text(encoding="utf-8",
                                        errors="replace")
markers = (RIG / "markers.txt").read_text(encoding="utf-8")
serve_p = str(RIG / "serveC_final.log")
fmc_p = str(RIG / "fm_capture_lines.txt")
boot_p = str(RIG / "r421_boot_lines.txt")
r421l_p = str(RIG / "r421_lines.txt")
rtl_p = str(RIG / "rt_lines.txt")


# ---- the pattern extraction (never retyped)
pat = {}


def grab_gcount(name):
    m = re.search(re.escape(name) + r'=\$\(gcount "([^"]+)"\)', runner)
    if not m:
        die("runner gcount pattern not found: " + name)
        return None
    pat[name] = m.group(1)
    return m.group(1)


def grab_boot(name):
    m = re.search(re.escape(name) + r'=\$\(grep -c "([^"]+)" '
                  r'"\$D/r421_boot_lines\.txt"', runner)
    if not m:
        die("runner boot pattern not found: " + name)
        return None
    pat[name] = m.group(1)
    return m.group(1)


def grab_rt(name):
    m = re.search(re.escape(name) + r'=\$\(grep -c "([^"]+)" '
                  r'"\$D/rt_lines\.txt"', runner)
    if not m:
        die("runner rt pattern not found: " + name)
        return None
    pat[name] = m.group(1)
    return m.group(1)


for n in ("FM2_TOT", "FM2_SEAM", "FM2_CLN", "FM2_N3B", "FM2_NZN",
          "FM2_NULL", "FM3_TOT", "FM3_CLN", "FM3_NZN", "FM3_NULL",
          "FMCAPN", "FMSKIPN", "FMRTN", "FMREG_TOT", "FMREG_OK",
          "FMREG_FAILN", "UNREG_C", "UNREGV_C", "FMSI", "FMSP", "FMSPF",
          "R421_HOOK", "R421_WRAP", "R421_WALK_TOT", "R421_WALK",
          "R421_WALK_EC", "R421_SRCFALL", "R421_HM_OK", "R421_HM_BAD",
          "R421_IDX11", "R421_IDX22", "R421_RAISE", "R421_HKFAIL",
          "R421_ATTRFAIL", "KVF_C", "KVFS_C", "KVFF_C", "XFERP_C"):
    grab_gcount(n)
for n in ("R421_BWALK", "R421_BWRAP", "R421_BHOOK", "R421_BHFAIL",
          "R421_BHBAD"):
    grab_boot(n)
for n in ("RT_STORE", "RT_LOAD", "RT_SKIP", "RT_RTF", "RT_EMPTY"):
    grab_rt(n)
m = re.search(r'RT_LPFX="([^"]+)"', runner)
RT_LPFX = m.group(1) if m else None
m = re.search(r'RT_SPFX="([^"]+)"', runner)
RT_SPFX = m.group(1) if m else None
if RT_LPFX is None or RT_SPFX is None:
    die("rt line prefixes not found in the runner")


def grab_py(start, end):
    """an embedded python reader, extracted verbatim between its unique
    bash call markers (start inclusive is skipped; the body runs to the
    argv end marker -- the slice-head carry law: the markers are the
    bash quote forms, the body is everything between)."""
    i = runner.index(start) + len(start)
    j = runner.index(end, i)
    return runner[i:j]


rtline_body = grab_py("RTLINE=$(python3 -c '", "' \"$D/rt_lines.txt\"")
repg_body = grab_py("REPG=$(python3 -c '", "' \"$D/churn_pass1.out\"")
pyout_body = grab_py("PYOUT=$(python3 -c '", "' \"$P1C\"")
# mtp_class is a bash FUNCTION whose python3 -c body sits inside it --
# the extraction must start at the function head, never at the runner's
# first python3 -c (an earlier embedded reader owns that position)
_mtp_i = runner.index("mtp_class() {")
_mtp_s = runner.index("python3 -c '", _mtp_i) + len("python3 -c '")
_mtp_e = runner.index("' \"$1\" \"$2\" \"$3\" \"$4\"", _mtp_s)
mtp_body = runner[_mtp_s:_mtp_e]
if ("import re, sys" not in mtp_body or "p1_acc=" not in mtp_body
        or "class=" not in mtp_body):
    die("mtp_class extraction form check failed")
akw_i = runner.index("awk -v k=\"$1=\" -v p=\"$2\" '")
awk_prog = runner[akw_i + len("awk -v k=\"$1=\" -v p=\"$2\" '"):]
awk_prog = awk_prog[:awk_prog.index("' \"$D/rt_lines.txt\"")]
# the form pin: the census's own field-sum awk carries exactly the
# index()/split() semantics the awk_sum reader twin implements
if ("index($0, p)" not in awk_prog
        or 'split($i, a, "=")' not in awk_prog
        or "s += a[2]" not in awk_prog):
    die("rt_sum awk extraction form check failed")


def grep_count(path, pattern):
    """Reader A: the census's own reader, the pattern bytes through a
    pattern FILE (grep -f) -- byte-exact, immune to the argv mangling
    class. No trailing newline (an empty last pattern matches all)."""
    fd, pfile = tempfile.mkstemp(prefix="r424pat_", suffix=".txt")
    try:
        with os.fdopen(fd, "wb") as h:
            h.write(pattern.encode("utf-8"))
        r = subprocess.run([GREP, "-c", "-f", pfile, "--", path],
                           capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
    finally:
        os.unlink(pfile)
    if r.returncode not in (0, 1):
        die("grep rc={:d} pat={}".format(r.returncode, pattern[:50]))
        return -1
    v = (r.stdout or "").strip()
    return int(v.splitlines()[0]) if v else 0


def occ_count(text, pattern):
    """Reader B: python occurrences over the BRE-translated pattern
    (BRE parens are literal; \\[ \\] char classes identical in both;
    re.M so ^ anchors per line, as grep reads it)."""
    esc = pattern.replace("(", r"\(").replace(")", r"\)")
    return len(re.findall(esc, text, re.M))


def awk_sum(field, prefix):
    """Reader A for the rt_sum fields: the extracted awk's exact
    semantics -- a line counts when the prefix appears anywhere
    (index($0, p)); among the line's whitespace tokens a token STARTING
    WITH 'field=' contributes its split-on-'=' SECOND element, read as
    awk reads a string in arithmetic (the leading numeric prefix)."""
    k = field + "="
    s = 0
    for ln in rtl.splitlines():
        if prefix not in ln:
            continue
        for tok in ln.split():
            if tok.startswith(k):
                v = tok.split("=")[1] if "=" in tok else ""
                mm = re.match(r"\s*-?[0-9]+", v)
                if mm:
                    s += int(mm.group(0))
    return s


def re_sum(field, prefix):
    """Reader B for the rt_sum fields: a word-boundary regex over the
    same prefix-selected lines (an independent derivation of the same
    sums -- (?<!\\S) holds the token head exactly as index() == 1 did,
    so zhit/sbhit never answer to hit=)."""
    s = 0
    rx = re.compile(r"(?<!\S)" + re.escape(field) + r"=(-?[0-9]+)")
    for ln in rtl.splitlines():
        if prefix in ln:
            s += sum(int(v) for v in rx.findall(ln))
    return s


def run_body(body, args, rcs=(0,)):
    """execute an embedded reader VERBATIM. rcs carries the reader's
    OWN exit protocol: the churn_class reader ends in sys.exit(0 if ok
    else 1) -- rc 1 with the contract=BROKEN line on stdout is its
    verdict, not a death (a real crash carries stderr)."""
    r = subprocess.run([sys.executable, "-c", body]
                       + [str(a) for a in args],
                       capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode not in rcs:
        die("embedded reader rc={:d}: {}".format(r.returncode,
                                                 (r.stderr or "")[:200]))
    return r.returncode, r.stdout


# ---- the census echoes to assert against (parsed from markers.txt)


def census(name):
    m = re.search(re.escape(name) + " (.*)", markers)
    if not m:
        die("markers census line not found: " + name)
        return {}
    return dict(kv.split("=", 1) for kv in m.group(1).split() if "=" in kv)


def mline(prefix):
    m = re.search(re.escape(prefix) + ".*", markers, re.M)
    if not m:
        die("markers line not found: " + prefix)
        return ""
    return m.group(0)


fm = census("fm_census")
fmreg = census("fmreg_census")
unreg = census("unreg_census")
fmwrap = census("fmwrap_seat")
r421 = census("r421_census")
r421b = census("r421_boot_census")
r43p = census("r43_presence_c")
rtc = census("rt_census")

print("  serveC_final.log {:d} lines / fm_capture_lines.txt {:d} lines"
      " / rt_lines.txt {:d} lines"
      .format(len(serve.split("\n")) - 1, len(fmc.split("\n")) - 1,
              len(rtl.split("\n")) - 1))


def term(name, key, cens, corpus_a, corpus_b, text_b):
    a = grep_count(corpus_a, pat[name])
    b = occ_count(text_b, pat[name])
    fa = grep_count(corpus_b, pat[name]) if corpus_b else None
    want = cens[key]
    tg = str(a) == want and (fa is None or fa == a)
    if tg:
        good()
    else:
        die("{} census={} grepA={:d} grepB_corpus={} occB={:d}"
            .format(name, want, a, fa, b))
    print("  {:<14} census={:<4} grepA={:<4d} occB={:<4d} {}{}"
          .format(name, want, a, b,
                  "grepB={:d} ".format(fa) if fa is not None else "",
                  "OK" if tg else "DRIFT"))
    return tg


print("  -- the FM census (serveC_final.log + the fm_capture copy)")
for name, key in (("FM2_TOT", "fm2"), ("FM2_SEAM", "seam"),
                  ("FM2_CLN", "clean"), ("FM2_N3B", "concurrent_writer"),
                  ("FM2_NZN", "nz"), ("FM2_NULL", "nullblk"),
                  ("FM3_TOT", "fm3"), ("FM3_CLN", "clean3"),
                  ("FM3_NZN", "nz3"), ("FM3_NULL", "nullblk3"),
                  ("FMCAPN", "fmcap"), ("FMSKIPN", "fmskip"),
                  ("FMRTN", "fmroute")):
    term(name, key, fm, serve_p, fmc_p, serve)

print("  -- the FMREG + UNREG + FMWRAP-seat census")
for name, key in (("FMREG_TOT", "tot"), ("FMREG_OK", "ok"),
                  ("FMREG_FAILN", "fail")):
    term(name, key, fmreg, serve_p, fmc_p, serve)
for name, key in (("UNREG_C", "shadow_fallback"),
                  ("UNREGV_C", "readback_gap")):
    term(name, key, unreg, serve_p, None, serve)
for name, key in (("FMSI", "instance"), ("FMSP", "pending"),
                  ("FMSPF", "probe_fail")):
    term(name, key, fmwrap, serve_p, fmc_p, serve)

print("  -- the r421 census (serveC_final.log + the filtered copy)")
for name, key in (("R421_HOOK", "hook_ok"), ("R421_WRAP", "wrap"),
                  ("R421_WALK_TOT", "walk_total"), ("R421_WALK", "walk"),
                  ("R421_WALK_EC", "walk_enginecore"),
                  ("R421_SRCFALL", "source_fallback"),
                  ("R421_HM_OK", "hybrid_ok"),
                  ("R421_HM_BAD", "hybrid_prefix"),
                  ("R421_IDX11", "idx11"), ("R421_IDX22", "idx22"),
                  ("R421_RAISE", "raise"), ("R421_HKFAIL", "hook_failed"),
                  ("R421_ATTRFAIL", "attach_failed")):
    want = r421[key]
    a = grep_count(serve_p, pat[name])
    b = occ_count(serve, pat[name])
    fb = grep_count(r421l_p, pat[name])
    tg = str(a) == want and fb == a
    if tg:
        good()
    else:
        die("{} census={} serveA={:d} filteredA={:d}"
            .format(name, want, a, fb))
    print("  {:<14} census={:<4} grepA={:<4d} occB={:<4d} filtA={:<3d} {}"
          .format(name, want, a, b, fb, "OK" if tg else "DRIFT"))

print("  -- the r421 BOOT census (over r421_boot_lines.txt)")
for name, key in (("R421_BWALK", "walk_handoff"), ("R421_BWRAP", "wrap"),
                  ("R421_BHOOK", "hook_ok"),
                  ("R421_BHFAIL", "hook_failed"),
                  ("R421_BHBAD", "hybrid_prefix")):
    want = r421b[key]
    a = grep_count(boot_p, pat[name])
    b = occ_count(boot, pat[name])
    tg = str(a) == want
    if tg:
        good()
    else:
        die("{} census={} bootA={:d}".format(name, want, a))
    print("  {:<14} census={:<4} grepA={:<4d} occB={:<4d} {}"
          .format(name, want, a, b, "OK" if tg else "DRIFT"))
if boot == r421l:
    good()
    print("  boot==filtered copy byte-identical ({:d} bytes) OK"
          .format(len(boot.encode("utf-8"))))
else:
    die("boot file vs filtered copy diverged")

print("  -- the r43 presence census (serveC_final.log)")
for name, key in (("KVF_C", "kvfmt"), ("KVFS_C", "strided"),
                  ("KVFF_C", "form"), ("XFERP_C", "xfer")):
    term(name, key, r43p, serve_p, None, serve)

# the fm_captures member count + the byte census of the capture file
fcap = re.search(r"fm_captures=(\d+)", markers).group(1)
n_fmc = len([ln for ln in fmc.split("\n") if ln.strip()])
if str(n_fmc) == fcap:
    good()
else:
    die("fm_captures census={} file={:d}".format(fcap, n_fmc))
print("  fm_captures   census={:<4} file_lines={:d} {}"
      .format(fcap, n_fmc, "OK" if str(n_fmc) == fcap else "DRIFT"))

# ---- THE RT CENSUS (the round-trip registry census: plain grep -c over
# rt_lines.txt -- the extraction copy -- plus the field sums through
# the extracted awk semantics)
print("  -- the rt census (rt_lines.txt + the serve-log cross-read)")
rt_all = len(rtl.split("\n")) - (1 if rtl.endswith("\n") else 0)
want_all = int(rtc["lines"])
srv_rt = grep_count(serve_p, r"\[r424rt\]")
if rt_all == want_all and srv_rt == want_all and rtl.endswith("\n"):
    good()
else:
    die("rt lines census={} file={:d} serve_cross={:d}"
        .format(want_all, rt_all, srv_rt))
print("  rt lines       census={:<4} file={:<4d} serve_cross={:<4d} OK"
      .format(want_all, rt_all, srv_rt))
for name, key in (("RT_STORE", "store"), ("RT_LOAD", "load"),
                  ("RT_SKIP", "skip"), ("RT_RTF", "rtfail"),
                  ("RT_EMPTY", "empty")):
    # store/load echo as compounds (store=714_of_714_fm2): the count is
    # the head; the compound identity is its own asserted term below
    want = rtc[key].split("_of_")[0]
    a = grep_count(rtl_p, pat[name])
    b = occ_count(rtl, pat[name])
    sa = occ_count(serve, pat[name])
    tg = str(a) == want and b == a and sa == a
    if tg:
        good()
    else:
        die("{} census={} grepA={:d} occB={:d} serve_occ={:d}"
            .format(name, want, a, b, sa))
    print("  {:<14} census={:<4} grepA={:<4d} occB={:<4d} srv={:<4d} {}"
          .format(name, want, a, b, sa, "OK" if tg else "DRIFT"))
for fld_, key in (("rows", "rows"), ("hit", "hit"), ("miss", "miss"),
                  ("mzero", "zero_miss"), ("muniq", "distinct_miss"),
                  ("off_miss", "off_miss"), ("zhit", "zero_hit"),
                  ("srcn", "srcsum"), ("sbhit", "same_block_hit")):
    a = awk_sum(fld_, RT_LPFX)
    b = re_sum(fld_, RT_LPFX)
    want = rtc[key]
    tg = str(a) == want and a == b
    if tg:
        good()
    else:
        die("rt_sum {} census={} awkA={:d} reB={:d}".format(fld_, want,
                                                           a, b))
    print("  rt_sum {:<9} census={:<6} awkA={:<6d} reB={:<6d} {}"
          .format(fld_, want, a, b, "OK" if tg else "DRIFT"))
a = awk_sum("zero", RT_SPFX)
b = re_sum("zero", RT_SPFX)
want = rtc["zero_stored"]
if str(a) == want and a == b:
    good()
else:
    die("rt_sum zero census={} awkA={:d} reB={:d}".format(want, a, b))
print("  rt_sum zero    census={:<6} awkA={:<6d} reB={:<6d} OK"
      .format(want, a, b))

# the compound census identities: store/load vs the fm census + the
# uncounted arithmetic
rt_store = int(rtc["store"].split("_of_")[0])
rt_load = int(rtc["load"].split("_of_")[0])
if (rtc["store"] == "{}_of_{}_fm2".format(rt_store, fm["fm2"])
        and rtc["load"] == "{}_of_{}_fm3".format(rt_load, fm["fm3"])
        and str(want_all - rt_store - rt_load - int(rtc["skip"])
                - int(rtc["rtfail"]) - int(rtc["empty"]))
        == rtc["uncounted"]):
    good()
    print("  rt compounds   store={}_of_{} load={}_of_{} uncounted={} OK"
          .format(rt_store, fm["fm2"], rt_load, fm["fm3"],
                  rtc["uncounted"]))
else:
    die("rt compound identity broken: {} {}".format(rtc["store"],
                                                    rtc["load"]))

# ---- THE ARMED WINDOW bounds (the boundary artifacts)
print("  -- the armed-window bounds (the boundary artifacts)")
lo_bytes = (RIG / "rt_line_lo.txt").read_bytes()
hi_text = (RIG / "rt_line_hi.txt").read_text(encoding="utf-8",
                                             errors="replace")
alo_text = (RIG / "rt_arm_lo.txt").read_text(encoding="utf-8")
ahi_text = (RIG / "rt_arm_hi.txt").read_text(encoding="utf-8")
m = re.search(r"rt_drain_lo stores=(\d+) polls=(\d+) drain=(\w+)",
              markers)
drain_lo = (int(m.group(1)), m.group(3)) if m else None
m = re.search(r"rt_drain_hi stores=(\d+) polls=(\d+) drain=(\w+)",
              markers)
drain_hi = (int(m.group(1)), m.group(3)) if m else None
m = re.search(r"rt_lineage_lo\s+arm=(\d+)", markers)
arm_lo_echo = int(m.group(1)) if m else -1
# the echo's own form is 'rt_lineage_hi <tr-output> arm=0' with SINGLE
# spaces -- the tr output's leading uniq -c spaces are payload, never
# whitespace to absorb
m = re.search(r"rt_lineage_hi (.*?) arm=(\d+)", markers)
hi_echo = (m.group(1), int(m.group(2))) if m else ("", -1)
hi_rows = {}
for ln in hi_text.splitlines():
    w = ln.split()
    if len(w) == 2:
        hi_rows[w[1]] = int(w[0])
lo_ok = (lo_bytes == b"" and drain_lo == (0, "idle")
         and arm_lo_echo == 1 and alo_text.split()[:2] == ["1", "idle"])
hi_ok = (hi_rows == {"1074": 20, "962": 20} and drain_hi == (40, "idle")
         and hi_echo[1] == 0 and ahi_text.split()[:2] == ["0", "idle"]
         and hi_echo[0] == hi_text.replace("\n", ";"))
if lo_ok:
    good()
    print("  lo bound       EMPTY file == stores=0 drain=idle arm=1 OK"
          " (THE ZERO-COUNT BOUND)")
else:
    die("lo bound: bytes={} drain={} arm_echo={}"
        .format(len(lo_bytes), drain_lo, arm_lo_echo))
if hi_ok:
    good()
    print("  hi bound       rows=1074:20,962:20 == stores=40 arm=0 "
          "tr-echo OK")
else:
    die("hi bound: rows={} drain={} echo={}".format(hi_rows, drain_hi,
                                                    hi_echo))

# the armed-set derivation (the two-reader law on the bound itself:
# reader A = the boundary count file, reader B = the armed store
# indices the probe's own lines carry)
armed = {}
n_st = {}
for ln in rtl.splitlines():
    if "[r424rt] store si=" not in ln:
        continue
    pid = si = p1 = None
    for t in reversed(ln.split()):
        if pid is None and t.startswith("pid="):
            pid = t[4:].rstrip(")")
        if si is None and t.startswith("si="):
            si = t[3:]
        if p1 is None and t.startswith("p1="):
            p1 = t[3:]
    n_st[pid] = n_st.get(pid, 0) + 1
    if p1 == "1" and si is not None:
        armed.setdefault(pid, []).append(int(si))
lo_b = {p: 0 for p in hi_rows}        # THE ZERO-COUNT LAW over the lo file
set_ok = True
for p in sorted(hi_rows, key=str):
    a = sorted(armed.get(p, []))
    if a != list(range(lo_b[p], hi_rows[p])):
        set_ok = False
        die("armed set worker {} {} != range({},{})"
            .format(p, a[:3], lo_b[p], hi_rows[p]))
if set_ok:
    good()
    print("  armed sets     worker si == range(0,20) x2 == the window "
          "[lo,hi) both bounds OK ({:d} stores/worker of {:d} total)"
          .format(sum(len(v) for v in armed.values()),
                  sum(n_st.values())))

# ---- THE LINEAGE PAIR: reader A byte-identical, reader B the
# corrected-law class
print("  -- the rt_lineage pair (A: the as-run reader, byte-identical;"
      " B: the zero-count law)")
_, out_a = run_body(rtline_body, [rtl_p, RIG / "rt_line_lo.txt",
                                  RIG / "rt_line_hi.txt",
                                  RIG / "rt_arm_lo.txt",
                                  RIG / "rt_arm_hi.txt"])
out_a = out_a.rstrip("\n")
banked_line = mline("rt_lineage window=")
if out_a == banked_line:
    good()
    print("  reader A       as-run reader over the banked five files =="
          " the banked line BYTE-IDENTICAL OK")
    print("    " + out_a[:150])
else:
    die("reader A drift:\n    A {}\n    B {}".format(out_a, banked_line))


def parse_lineage(line):
    m = re.match(r"rt_lineage window=(\S+) sig=(\d+) loads=(\d+) "
                 r"hits=(\d+) p1=(\d+) nonp1=(\d+) smin=(-?\d+) "
                 r"smax=(-?\d+) early=(\d+) late=(\d+) wbad=(\d+) "
                 r"ex=(\[[^\]]*\]) seq_bad=(\d+) unread=(\d+) "
                 r"lineage=(\w+)", line)
    if not m:
        die("lineage line unparseable: " + line[:120])
        return None
    k = ("window", "sig", "loads", "hits", "p1", "nonp1", "smin",
         "smax", "early", "late", "wbad", "ex", "seq_bad", "unread",
         "lineage")
    return dict(zip(k, m.groups()))


la = parse_lineage(out_a)
INSERTION = (
    "# THE ZERO-COUNT LAW (this recount's reader B): an absent bound "
    "ROW is\n"
    "# the count 0 it represents -- uniq -c prints nothing for a zero "
    "count;\n"
    "# the armed-set equality below stays the cross-check: a lost "
    "NON-empty\n"
    "# bound file mis-sets a bound and the armed indices fail "
    "range(lo, hi).\n"
    "for ln in rd(sys.argv[1]).splitlines():\n"
    "    if \"[r424rt] store si=\" in ln or \"[r424rt] load li=\" in ln:\n"
    "        _p = fld(ln, \"pid\")\n"
    "        if _p is not None:\n"
    "            bnd.setdefault(_p, [None, None])\n"
    "for _p in list(bnd):\n"
    "    if bnd[_p][0] is None:\n"
    "        bnd[_p][0] = 0\n"
    "    if bnd[_p][1] is None:\n"
    "        bnd[_p][1] = 0\n"
)
anchor = "alo = rd(sys.argv[4]).split()"
rtline_b = rtline_body.replace(anchor, INSERTION + anchor, 1)
if rtline_b == rtline_body:
    die("reader-B insertion anchor not found")
_, out_b = run_body(rtline_b, [rtl_p, RIG / "rt_line_lo.txt",
                               RIG / "rt_line_hi.txt",
                               RIG / "rt_arm_lo.txt",
                               RIG / "rt_arm_hi.txt"])
out_b = out_b.rstrip("\n")
lb = parse_lineage(out_b)
content_keys = ("sig", "loads", "hits", "p1", "nonp1", "smin", "smax",
                "early", "late", "seq_bad")
if la and lb:
    same = all(la[k] == lb[k] for k in content_keys)
    if same:
        good()
        print("  content terms  identical across A and B: {} OK"
              .format(" ".join(k + "=" + la[k] for k in
                               ("sig", "loads", "hits", "p1", "nonp1",
                                "smin", "smax", "early", "late",
                                "seq_bad"))))
    else:
        die("content terms moved between readers: {} vs {}"
            .format({k: la[k] for k in content_keys},
                    {k: lb[k] for k in content_keys}))
    fixed = (lb["wbad"] == "0" and lb["unread"] == "0"
             and lb["lineage"] == "IDENTITY"
             and lb["window"] == "1074:0-20,962:0-20" and lb["ex"] == "[]")
    if fixed:
        good()
        print("  reader B       wbad=0 unread=0 window=1074:0-20,962:0-20"
              " lineage=IDENTITY OK (THE ZERO-COUNT LAW)")
    else:
        die("reader B corrected class not IDENTITY: " + out_b)
    print("    " + out_b[:150])

# ---- THE MTP DISCRIMINATOR
print("  -- the MTP discriminator (the extracted mtp_class, verbatim)")
s1 = int(re.search(r"mtp_mark s1=(\d+)", markers).group(1))
e1 = int(re.search(r"mtp_mark e1=(\d+)", markers).group(1))
s2 = int(re.search(r"mtp_mark s2=(\d+)", markers).group(1))
e2 = int(re.search(r"mtp_mark e2=(\d+)", markers).group(1))
mtp = dict(kv.split("=", 1) for kv in
           mline("p1_acc=").replace(" | ", " ").split() if "=" in kv)
w1, w2 = str(e1 - s1), str(e2 - s2)
if w1 == mtp["p1_win"] and w2 == mtp["p2_win"]:
    good()
    print("  window spans   e1-s1={} p1_win={} / e2-s2={} p2_win={} OK"
          .format(w1, mtp["p1_win"], w2, mtp["p2_win"]))
else:
    die("window spans {} {} vs census {} {}".format(w1, w2,
                                                    mtp["p1_win"],
                                                    mtp["p2_win"]))
_, out_m = run_body(mtp_body, [RIG / "spec_win_p1.txt",
                               RIG / "spec_win_p2.txt", w1, w2])
out_m = out_m.rstrip("\n")
if out_m == mline("p1_acc="):
    good()
    print("  reader A       extracted mtp_class over the banked windows "
          "== the banked line BYTE-IDENTICAL OK")
    print("    " + out_m)
else:
    die("mtp reader drift: {} vs {}".format(out_m, mline("p1_acc=")))


def spec_sums(path):
    acc = dr = 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            ma = re.search(r"Accepted: (\d+) tokens", ln)
            md = re.search(r"Drafted: (\d+) tokens", ln)
            if ma and md:
                acc += int(ma.group(1))
                dr += int(md.group(1))
    return acc, dr


a1, d1 = spec_sums(RIG / "spec_win_p1.txt")
a2, d2 = spec_sums(RIG / "spec_win_p2.txt")
r1 = (a1 / d1) if d1 else 0.0
r2 = (a2 / d2) if d2 else 0.0
ratio = (r2 / r1) if r1 else 0.0
cls = ("RECOVERED" if d1 >= 60 and d2 >= 60 and ratio >= 0.5 else
       ("DEGENERATE" if d1 >= 60 and d2 >= 60 and ratio < 0.1
        else "UNRESOLVED"))
mt_ok = ("{:.4f}".format(r1) == mtp["p1_rate"]
         and "{:.4f}".format(r2) == mtp["p2_rate"]
         and "{:.4f}".format(ratio) == mtp["ratio"]
         and cls == mtp["class"]
         and str(a1) == mtp["p1_acc"] and str(d1) == mtp["p1_dr"]
         and str(a2) == mtp["p2_acc"] and str(d2) == mtp["p2_dr"])
if mt_ok:
    good()
    print("  reader B       acc/dr sums + rates + ratio + class ladder "
          "re-derived OK ({}/{:.4f} vs {}/{:.4f} ratio {:.4f})"
          .format(a1, r1, a2, r2, ratio))
else:
    die("mtp reader B arithmetic: {} {} {} {}".format(a1, d1, a2, d2))

# ---- THE REP GUARD
print("  -- the repetition guard (the extracted REPG, verbatim)")
_, out_g = run_body(repg_body, [RIG / "cellC_churn_pass1.out",
                                RIG / "cellC_churn_pass2.out"])
out_g = out_g.rstrip("\n")
if out_g == mline("rep_guard "):
    good()
    print("  reader A       extracted rep_guard over the banked pass "
          "files == the banked line BYTE-IDENTICAL OK")
    print("    " + out_g)
else:
    die("rep_guard reader drift: {} vs {}".format(out_g,
                                                  mline("rep_guard ")))
repg = census("rep_guard")


def body_text(path, tag):
    with open(path, encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if ln.startswith(tag + " "):
                s = ln.rstrip("\n")
                i = s.find("FULL ")
                s = s[i + 5:] if i >= 0 else s
                q = chr(39)
                if s.startswith(q):
                    s = s[1:]
                if s.endswith(q):
                    s = s[:-1]
                return s
    return ""


t1 = body_text(RIG / "cellC_churn_pass1.out", "CHURN1_FULL")
t2 = body_text(RIG / "cellC_churn_pass2.out", "CHURN2_FULL")


def rep_guard_twin(text):
    """Reader B: an independent re-derivation of the guard's arithmetic
    (run-length via a scan, 4-gram top via a Counter, zlib ratio
    direct) -- same definitions, different derivation."""
    best = 0
    prev = None
    run = 0
    for ch in text:
        run = run + 1 if ch == prev else 1
        prev = ch
        best = max(best, run)
    n = len(text)
    dom = best / n if n else 0.0
    grams = {}
    for i in range(n - 3):
        g = text[i:i + 4]
        grams[g] = grams.get(g, 0) + 1
    if grams:
        top = max(grams.values()) / (n - 3)
        dom = max(dom, top)
    data = text.encode("utf-8", errors="replace")
    zr = len(zlib.compress(data, 9)) / len(data) if data else 1.0
    return dom, zr


d1, z1 = rep_guard_twin(t1)
d2, z2 = rep_guard_twin(t2)
g_ok = ("{:.4f}".format(d1) == repg["p1_dom"]
        and "{:.4f}".format(z1) == repg["p1_zr"]
        and "{:.4f}".format(d2) == repg["p2_dom"]
        and "{:.4f}".format(z2) == repg["p2_zr"]
        and repg["class"] == "CLEAN"
        and d1 < 0.25 and z1 >= 0.10 and d2 < 0.25 and z2 >= 0.10)
if g_ok:
    good()
    print("  reader B       dom/zr twins re-derived, class=CLEAN under "
          "the bands (dom<0.25 zr>=0.10 both) OK")
else:
    die("rep_guard twin: {:.4f}/{:.4f} {:.4f}/{:.4f}"
        .format(d1, z1, d2, z2))

# ---- THE CLASSIFIER + THE ANSWER IDENTITY
print("  -- the churn classifier (the extracted PYOUT, verbatim) + the"
      " answer identity")
P1C = ""
P2C = ""
with open(RIG / "cellC_churn_pass1.out", encoding="utf-8",
          errors="replace") as fh:
    for ln in fh:
        if ln.startswith("CHURN1_FULL"):
            P1C = ln.rstrip("\n")
            break
with open(RIG / "cellC_churn_pass2.out", encoding="utf-8",
          errors="replace") as fh:
    for ln in fh:
        if ln.startswith("CHURN2_FULL"):
            P2C = ln.rstrip("\n")
            break


def ok_ct(path, tag):
    with open(path, encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if ln.startswith(tag):
                m = re.search(r"completion_tokens (\d+)", ln)
                if m:
                    return m.group(1)
    return ""


ct1 = ok_ct(RIG / "cellC_churn_pass1.out", "CHURN1_OK")
ct2 = ok_ct(RIG / "cellC_churn_pass2.out", "CHURN2_OK")
m = re.search(r"churn_completion_tokens: native=(\d+) lmc=(\d+)",
              markers)
if m and m.group(1) == ct1 and m.group(2) == ct2 and ct1 == "512":
    good()
    print("  completion     native={} lmc={} re-derived from the OK "
          "lines OK (BOTH passes ran to the 512 cap)".format(ct1, ct2))
else:
    die("completion tokens census={} file {}/{}".format(
        m.groups() if m else None, ct1, ct2))
rc_c, out_c = run_body(pyout_body, [P1C, P2C, ct2, "churn_class"],
                       rcs=(0, 1))
out_c = out_c.rstrip("\n")
if out_c == mline("churn_class:"):
    good()
    print("  reader A       extracted churn_class over the banked FULL "
          "records == the banked line BYTE-IDENTICAL OK")
    print("    " + out_c)
else:
    die("churn_class reader drift: {} vs {}".format(out_c,
                                                    mline("churn_class:")))
if rc_c == (0 if "contract=HELD" in out_c else 1):
    good()
    print("  exit protocol  rc={:d} matches the reader's own "
          "sys.exit(0 if HELD else 1) verdict OK".format(rc_c))
else:
    die("churn_class exit protocol: rc={:d} vs {}"
        .format(rc_c, "BROKEN" if "contract=BROKEN" in out_c else "HELD"))


def seg_kv(seg):
    return dict(kv.split("=", 1) for kv in seg.split() if "=" in kv)


csegs = mline("churn_class:").split(" | ")
c1 = seg_kv(csegs[0])
c2 = seg_kv(csegs[1])


def sclass_twin(ch):
    """Reader B's script-class table: an independent transcription of
    the spec the extracted classifier encodes (ASCII -> A; the script
    families; everything else O)."""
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
    for k, tag in (("ARABIC", "R"), ("CYRILLIC", "Y"), ("GREEK", "G"),
                   ("HEBREW", "H")):
        if k in name:
            return tag
    for k in ("THAI", "LAO", "DEVANAGARI"):
        if k in name:
            return "T"
    return "O"


def answer_twin(text):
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


def cls_twin(text):
    seq = [sclass_twin(ch) for ch in text if sclass_twin(ch) != "A"]
    trans = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
    return len(seq), len(set(seq)), trans


n1, dis1, tr1 = cls_twin(t1)
n2, dis2, tr2 = cls_twin(t2)
cl_ok = (str(n1) == c1["nonascii"] and str(dis1) == c1["distinct"]
         and str(tr1) == c1["trans"] and str(n2) == c2["nonascii"]
         and str(dis2) == c2["distinct"] and str(tr2) == c2["trans"]
         and answer_twin(t1) == c1["answer"]
         and answer_twin(t2) == c2["answer"]
         and c1["class"] == "coherent" and c2["class"] == "coherent")
if cl_ok:
    good()
    print("  reader B       nonascii {}/{} distinct {}/{} trans {}/{} "
          "answer {}/{} re-derived OK".format(n1, n2, dis1, dis2, tr1,
                                              tr2, answer_twin(t1),
                                              answer_twin(t2)))
else:
    die("classifier twin: {}/{}/{}/{} vs {}/{}/{}/{}".format(
        n1, dis1, tr1, answer_twin(t1), c1, n2, dis2, c2))
m = re.search(r"churn_known_answer_1400: native=(\d+) lmc=(\d+)",
              markers)
if m and m.group(1) == ("1" if "1400" in P1C else "0") \
        and m.group(2) == ("1" if "1400" in P2C else "0"):
    good()
    print("  known answer   1400 stated in BOTH records (native={} "
          "lmc={}; occurrences {}/{} -- BANKED secondary evidence) OK"
          .format(m.group(1), m.group(2), t1.count("1400"),
                  t2.count("1400")))
else:
    die("known answer census vs bytes")
print("  ANSWER-TERM RECORD (never a gate): the classifier's answer= is"
      " the LAST digit-run of each record -- p1 ends {} -> answer={}; "
      "p2 ends the capped JSON re-listing -> answer={}; BOTH records "
      "STATE the known answer 1400 mid-text, so the answer SPLIT is a "
      "capped-tail artifact, not a content split (ct 512/512: BOTH "
      "passes ran to the cap)"
      .format(repr(t1[-24:]), c1["answer"], c2["answer"]))
if P1C != P2C and ("native=" + chr(39) + P1C + chr(39) + " lmc="
                   + chr(39) + P2C + chr(39) + ")") in markers:
    good()
    print("  identity rec   byte-diverged recorded + the banked "
          "churn_identity line embeds the same P1C/P2C bytes OK")
else:
    die("churn_identity record embeds different bytes")

# ---- the load events + the oom/kernel zero terms + the cum
print("  -- the load events, oom/kernel, and the churn cum")
lev = (RIG / "cellC_load_event_lines.txt").read_text(encoding="utf-8",
                                                     errors="replace")
lev_n = len([ln for ln in lev.splitlines() if ln.strip()])
mism = 0
for ln in lev.splitlines():
    ma = re.search(r"attn=(\d+)", ln)
    mi = re.search(r"idx=(\d+)", ln)
    if ma and mi and ma.group(1) != mi.group(1):
        mism += 1
m = re.search(r"load_events_after_pass2=(\d+)", markers)
if m and int(m.group(1)) == lev_n and lev_n >= 1 and mism == 0:
    good()
    print("  load events    {} fired, every line attn==idx (the "
          "LOADEQ law) OK".format(lev_n))
else:
    die("load events census={} file={} mism={}".format(
        m.group(1) if m else None, lev_n, mism))
oom_n = len((RIG / "oom_scan.txt").read_text(encoding="utf-8",
                                             errors="replace")
            .splitlines())
kf_n = len((RIG / "kernel_faults.txt").read_text(encoding="utf-8",
                                                 errors="replace")
           .splitlines())
if (oom_n == 0 and kf_n == 0
        and re.search(r"oom_lines=0", markers)
        and re.search(r"kernel_fault_lines=0", markers)):
    good()
    print("  oom/kernel     oom_lines=0 kernel_fault_lines=0 (the "
          "banked scans are empty files) OK")
else:
    die("oom/kernel: {}/{}".format(oom_n, kf_n))
cum_last = ""
for ln in (RIG / "cellC_churn_cum.txt").read_text(encoding="utf-8",
                                                  errors="replace") \
        .splitlines():
    # no $ anchor: the file's line form ends with the dt= tail, and the
    # LAST cum= in file order is the leg's final cumulative count
    m = re.search(r"cum=(\d+)", ln)
    if m:
        cum_last = m.group(1)
m = re.search(r"churn_total_tokens=(\d+)", markers)
pool_m = re.search(r"XPU KV cache size: ([\d,]+) tokens",
                   (RIG / "kv_pool_cellC.txt").read_text(encoding="utf-8",
                                                         errors="replace"))
pool_c = re.search(r"pool_c=(\d+)", markers).group(1)
if (m.group(1) == cum_last and pool_m
        and pool_m.group(1).replace(",", "") == pool_c):
    good()
    print("  cum/pool       churn cum={} == the cum file's last line / "
          "pool_c={} == the pool read OK".format(cum_last, pool_c))
else:
    die("cum/pool: census={} file={} pool={}"
        .format(m.group(1), cum_last, pool_c))

# ---- the census-exhaustive identities the gates depend on
print("  -- the census-exhaustive identities")
if int(fm["clean"]) + int(fm["concurrent_writer"]) == int(fm["fm2"]):
    good()
else:
    die("fm2 census not exhaustive")
if (int(fm["fm2"]) == int(fm["seam"]) and int(fm["seam"]) == int(fm["nz"])
        and int(fm["nullblk"]) == 0 and int(fm["nullblk3"]) == 0):
    good()
else:
    die("fm null/nz identities broken")
rt_rows = int(rtc["rows"])
rt_hit = int(rtc["hit"])
rt_zhit = int(rtc["zero_hit"])
if (rt_hit == rt_rows and rt_rows >= 1 and rt_zhit == 0
        and rt_rows - rt_zhit >= 1
        and int(rtc["miss"]) == 0 and int(rtc["zero_miss"]) == 0
        and int(rtc["distinct_miss"]) == 0
        and int(rtc["off_miss"]) == 0
        and int(rtc["zero_stored"]) == 0
        and rt_store == int(fm["fm2"]) and rt_load == int(fm["fm3"])):
    good()
    print("  rt identities  hit==rows=={} non-vacuous (zhit=0), zero "
          "miss/muniq/off_miss, store==fm2 load==fm3 OK".format(rt_rows))
else:
    die("rt identities broken")
m = re.search(r"cellC_record: (.*)", markers)
cr = dict(kv.split("=", 1) for kv in m.group(1).split() if "=" in kv)
if (cr["fm2"] == "{}clean+{}concurrent/{}".format(fm["fm2"],
                                                  fm["concurrent_writer"],
                                                  fm["fm2"])
        and cr["fm3"] == "{}/{}".format(fm["fm3"], fm["fm3"])
        and cr["nullblk2"] == "0" and cr["nullblk3"] == "0"
        and cr["fmwrap"] == fmwrap["instance"]
        and cr["loads_c"] == str(lev_n) and cr["churn_cum_c"] == cum_last
        and cr["rt_store"] == "{}_rt_load={}_rt_hit={}_rt_miss=0"
        .format(rt_store, rt_load, rt_hit)
        and cr["_rt_zhit"] == "0" and cr["zero_stored"] == "0"
        and cr["rt_lineage"] == la["lineage"]):
    good()
    print("  cellC_record   every compound rebuilt from the primary "
          "censuses OK (rt_lineage={} the as-run class)"
          .format(la["lineage"]))
else:
    die("cellC_record cross-check: {}".format(cr))

print("RECOUNT_OK terms={:d} fails={:d}".format(ok, len(fails)))
sys.exit(1 if fails else 0)
