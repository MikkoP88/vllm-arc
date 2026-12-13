# r425_bank_recount.py -- the BANK-TIME TWO-READER RECOUNT (the r397 law:
# derived, never retyped; the two-reader law: grep -c counts LINES,
# occurrences count every match). Re-derives every census term of the
# banked markers.txt from the bank's own bytes with the as-run runner's
# own patterns and readers (extracted from the BANKED as_run_tools copy,
# whose md5 is pinned against md5s.txt AND the tracked tree) and asserts
# the census echo.
#   THE TWO-ATTEMPT MARKERS LAW (r425's own): markers.txt carries BOTH
#     attempts -- the orphaned-env attempt (its block byte-identical to
#     the banked attempt-1 snapshot) + the re-leg (the census block every
#     echo below reads). Both proven at bank time, re-proven here.
#   Reader A: REAL GREP -c with the pattern bytes fed through a PATTERN
#     FILE (grep -f) -- byte-exact, no argv element for the pattern at
#     all (the r423 recount's proven trap pair: a python re.compile of a
#     BRE is a DIFFERENT language -- BRE parens are literal -- and a
#     short unquoted argv element reaches MSYS grep.exe mangled). The
#     pattern file carries the bytes verbatim, no trailing newline.
#   Reader B: the python occurrence count over the BRE-translated
#     pattern (parens escaped; char classes identical in both; re.M so
#     a ^ anchor is per-line, as grep reads it).
#   THE FIVE EMBEDDED READERS (the r425 runner's own): the rt_census
#     awk, the SEVEN-ARG rt_lineage python (the zero-count law IN the
#     shipped reader -- reader A now reads lineage=IDENTITY directly,
#     the r424 FAIL 1 closed at the source), the mtp_class python, the
#     rep_guard python and the contract_class python (a bash FUNCTION
#     in the r425 round, six argv) are EXTRACTED from the as-run runner
#     bytes and EXECUTED VERBATIM over the banked inputs -- each must
#     reproduce its banked markers line BYTE-IDENTICALLY. The second
#     reader for each is an independent re-derivation of the arithmetic.
#   THE r424 CROSS-READ (the fix-round law proven on the PRIOR bank's
#     own bytes): the same seven-arg reader over the r424 bank's five rt
#     files reads lineage=IDENTITY -- while the r424 banked line itself
#     carries the as-run UNREADABLE record (the pre-fix reader's
#     wnobound class; the r424 leg's FAIL 1). BOTH readings asserted.
#   THE NEW r425 SECTIONS: the probe manifest (the builder extracted +
#     executed, the formula->bytes->sha256-pin triple), the load
#     coverage (the retrieval census + the EXTHR lifetime rate), the
#     cells D + E walk-line censuses (serveD/E + the filtered copies),
#     the cross-leg classifier table (the extracted reader over the
#     r423/r424/attempt-1/re-leg pass pairs), the attempt-1 census (the
#     orphaned-env conviction), and the close-out W14 record (the
#     trap-restore failure + the bootgap census + the outage clock).
#   Second corpus: the FM census counts ran over the container's live
#     /root/serve_full.log via gcount; the bank copies are
#     serveC_final.log (the full log) + fm_capture_lines.txt (the "[fm"
#     extraction) -- both must agree with the census; any post-census
#     drift shows as a delta and is REPORTED, never silently re-pinned.
#     grep -c exits 1 on zero matches (the law): rc 1 + "0" is a valid
#     zero, rc>1 is a tool death.
import ast
import hashlib
import json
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
RIG = D / "leg" / "releg"                         # the re-leg corpus
A1 = D / "leg" / "attempt1"                       # the orphaned-env leg
R424B = D.parent / "2026-12-13-p77-r424-lmc-cellc"
R423B = D.parent / "2026-12-13-p77-r423-lmc-cellc"
RUNNER_BANK = D / "as_run_tools" / "r425_lmc_cells_p74t.sh"
RUNNER_TRACKED = D.parents[1] / "tools" / "ar" / "r425_lmc_cells_p74t.sh"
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
    if len(w) == 2 and w[1].lstrip("*").endswith("r425_lmc_cells_p74t.sh"):
        md5_pin = w[0]
tr_md5 = hashlib.md5(RUNNER_TRACKED.read_bytes()).hexdigest()
print("== r425 bank two-reader recount (patterns and embedded readers")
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
serveD = (RIG / "serveD_final.log").read_text(encoding="utf-8",
                                              errors="replace")
serveE = (RIG / "serveE_final.log").read_text(encoding="utf-8",
                                              errors="replace")
fmc = (RIG / "fm_capture_lines.txt").read_text(encoding="utf-8",
                                               errors="replace")
boot = (RIG / "r421_boot_lines.txt").read_text(encoding="utf-8",
                                               errors="replace")
r421l = (RIG / "r421_lines.txt").read_text(encoding="utf-8",
                                          errors="replace")
r421lD = (RIG / "r421_lines_D.txt").read_text(encoding="utf-8",
                                             errors="replace")
r421lE = (RIG / "r421_lines_E.txt").read_text(encoding="utf-8",
                                             errors="replace")
rtl = (RIG / "rt_lines.txt").read_text(encoding="utf-8",
                                       errors="replace")

# ---- THE TWO-ATTEMPT MARKERS LAW: markers.txt carries both attempts --
# the orphaned-env attempt 1 + the re-leg; every census echo below reads
# the RE-LEG block, and the attempt-1 block must be byte-identical to
# the banked attempt-1 snapshot (the recount's own head law)
markers_all = (RIG / "markers.txt").read_text(encoding="utf-8")
snap = (A1 / "r424_dir" / "markers.txt").read_text(encoding="utf-8")
heads = [m.start() for m
         in re.finditer(r"(?m)^r421_boot_census walk_handoff",
                        markers_all)]
if (len(heads) == 2 and markers_all[:heads[1]] == snap
        and markers_all.endswith("\n")
        and len(markers_all.splitlines()) == 74
        and len(snap.splitlines()) == 37):
    good()
    print("  markers law   TWO blocks: attempt-1 == its banked snapshot"
          " byte-identical + the re-leg census block (74 lines) OK")
else:
    die("the two-attempt markers law: heads={} lines={} snap={}"
        .format(len(heads), len(markers_all.splitlines()),
                len(snap.splitlines())))
markers = markers_all[heads[1]:] if len(heads) == 2 else markers_all
serve_p = str(RIG / "serveC_final.log")
serveD_p = str(RIG / "serveD_final.log")
serveE_p = str(RIG / "serveE_final.log")
fmc_p = str(RIG / "fm_capture_lines.txt")
boot_p = str(RIG / "r421_boot_lines.txt")
r421l_p = str(RIG / "r421_lines.txt")
r421lD_p = str(RIG / "r421_lines_D.txt")
r421lE_p = str(RIG / "r421_lines_E.txt")
rtl_p = str(RIG / "rt_lines.txt")


# ---- the pattern extraction (never retyped)
pat = {}


def grab_gcount(name):
    # TWO call-site quote forms: the double-quoted patterns and the r425
    # E-census SINGLE-quoted patterns (E_LMC/E_MX/E_SKIN -- the needle
    # needs no $ expansion and the runner quotes it so)
    m = (re.search(re.escape(name) + r'=\$\(gcount "([^"]+)"\)', runner)
         or re.search(re.escape(name) + r"=\$\(gcount '([^']+)'",
                      runner))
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
          "R421_ATTRFAIL", "KVF_C", "KVFS_C", "KVFF_C", "XFERP_C",
          "R421D_HOOK", "R421D_WRAP", "R421D_WALK_TOT", "R421D_WALK",
          "R421D_WALK_EC", "R421D_SRCFALL", "R421D_HM_OK",
          "R421D_HM_BAD", "R421D_IDX", "R421D_RAISE", "R421D_HKFAIL",
          "R421D_ATTRFAIL", "D_STORE", "D_LOADEV",
          "R421E_HOOK", "R421E_WRAP", "R421E_WALK_TOT", "R421E_RAISE",
          "R421E_HKFAIL", "R421E_ATTRFAIL", "E_LMC", "E_MX", "E_SKIN"):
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
# contract_class is a bash FUNCTION (the r425 round moved the inline
# PYOUT python into it): the extraction starts at the function head and
# ends at the function's own six-arg call marker -- the runner's own
# PYOUT call site passes SIX argv (P1C P2C OK1C OK2C cap tag)
_cc_i = runner.index("contract_class() {")
_cc_s = runner.index("python3 -c '", _cc_i) + len("python3 -c '")
_cc_e = runner.index("' \"$1\" \"$2\" \"$3\" \"$4\" \"$5\" "
                     "\"${6:-contract_class}\"", _cc_s)
pyout_body = runner[_cc_s:_cc_e]
if ("import ast, re, sys, unicodedata, zlib" not in pyout_body
        or "stated=" not in pyout_body
        or 'sys.exit(0 if cls == "HELD" else 1)' not in pyout_body):
    die("contract_class extraction form check failed")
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
    fd, pfile = tempfile.mkstemp(prefix="r425pat_", suffix=".txt")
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


def fldi(line, key):
    """the last k=v integer token on a probe line (the tail token often
    carries a trailing paren from the logger prefix)"""
    for t in reversed(line.split()):
        if t.startswith(key + "="):
            try:
                return int(t.split("=", 1)[1].rstrip(")"))
            except ValueError:
                return None
    return None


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
    OWN exit protocol: the contract_class reader ends in sys.exit(0 if
    ok else 1) -- rc 1 with the contract=BROKEN line on stdout is its
    verdict, not a death (a real crash carries stderr)."""
    r = subprocess.run([sys.executable, "-c", body]
                       + [str(a) for a in args],
                       capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode not in rcs:
        die("embedded reader rc={:d}: {}".format(r.returncode,
                                                 (r.stderr or "")[:200]))
    return r.returncode, r.stdout


def ok_line(path, tag):
    with open(path, encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if ln.startswith(tag):
                return ln.rstrip("\n")
    return ""

# ---- the census echoes to assert against (parsed from the RE-LEG block)


def census(name):
    m = re.search(re.escape(name) + " (.*)", markers)
    if not m:
        die("markers census line not found: " + name)
        return {}
    # the trailing "(...)" prose note is NEVER a census term -- a note can
    # restate a key (the E line restates skin_template_lines) and the
    # dict's last-wins would clobber the real term with the note's own
    # "value)" spelling; read only the term span before the note
    return dict(kv.split("=", 1) for kv in m.group(1).split(" (")[0].split()
                if "=" in kv)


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
cD = census("r421_census_D")
cE = census("r421_census_E")
m = re.search(r"cellD_record: store_lines_nonzero=(\d+) load_events=(\d+)",
             markers)
cDr = {"store": m.group(1), "load": m.group(2)} if m else {}

print("  serveC_final.log {:d} lines / serveD {:d} / serveE {:d} lines /"
      " fm_capture_lines.txt {:d} lines / rt_lines.txt {:d} lines"
      .format(len(serve.split("\n")) - 1, len(serveD.split("\n")) - 1,
              len(serveE.split("\n")) - 1, len(fmc.split("\n")) - 1,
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
hi_ok = (hi_rows == {"1068": 20, "962": 20} and drain_hi == (40, "idle")
         and hi_echo[1] == 0 and ahi_text.split()[:2] == ["0", "idle"]
         and hi_echo[0] == hi_text.replace("\n", ";"))
if lo_ok:
    good()
    print("  lo bound       EMPTY file == stores=0 drain=idle arm=1 OK"
          " (THE ZERO-COUNT BOUND, the law now IN the shipped reader)")
else:
    die("lo bound: bytes={} drain={} arm_echo={}"
        .format(len(lo_bytes), drain_lo, arm_lo_echo))
if hi_ok:
    good()
    print("  hi bound       rows=1068:20,962:20 == stores=40 arm=0 "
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

# ---- THE LINEAGE PAIR: reader A byte-identical (the zero-count law IN
# the shipped reader -- the r424 FAIL 1 closed at the source), reader B
# the independent set-arithmetic twin, and the r424-bank cross-read
print("  -- the rt_lineage pair (A: the as-run SEVEN-ARG reader,"
      " byte-identical; B: independent)")
lo_stores = drain_lo[0] if drain_lo else -1
hi_stores = drain_hi[0] if drain_hi else -1
_, out_a = run_body(rtline_body,
                    [rtl_p, RIG / "rt_line_lo.txt",
                     RIG / "rt_line_hi.txt", RIG / "rt_arm_lo.txt",
                     RIG / "rt_arm_hi.txt", str(lo_stores),
                     str(hi_stores)])
out_a = out_a.rstrip("\n")
banked_line = mline("rt_lineage window=")
if out_a == banked_line:
    good()
    print("  reader A       the as-run seven-arg reader over the banked"
          " five files + the drain stores == the banked line"
          " BYTE-IDENTICAL OK")
    print("    " + out_a[:150])
else:
    die("reader A drift:\n    A {}\n    B {}".format(out_a, banked_line))


def parse_lineage(line):
    m = re.match(r"rt_lineage window=(\S+) sig=(\d+) loads=(\d+) "
                 r"hits=(\d+) p1=(\d+) nonp1=(\d+) smin=(-?\d+) "
                 r"smax=(-?\d+) early=(\d+) late=(\d+) wbad=(\d+) "
                 r"ex=(\[[^\]]*\]) seq_bad=(\d+) unread=(\d+) "
                 r"nofile=(\d+) sumbad=(\d+) tbl_extra=(\d+) "
                 r"zdef=(\d+) lineage=(\w+)", line)
    if not m:
        die("lineage line unparseable: " + line[:120])
        return None
    k = ("window", "sig", "loads", "hits", "p1", "nonp1", "smin",
         "smax", "early", "late", "wbad", "ex", "seq_bad", "unread",
         "nofile", "sumbad", "tbl_extra", "zdef", "lineage")
    return dict(zip(k, m.groups()))


la = parse_lineage(out_a)

# reader B: an independent set-arithmetic twin -- the window from the
# hi rows + the zero-count lo law, the content terms from the load
# lines' OWN fields, the class from every load's [smin, smax] falling
# inside its worker's armed window (mechanics disjoint from the
# shipped reader's per-lineage table walk)
lb = {"loads": 0, "hits": 0, "p1": 0, "nonp1": 0, "outside": 0,
      "smin": None, "smax": None}
for ln in rtl.splitlines():
    if "[r424rt] load li=" not in ln:
        continue
    lb["loads"] += 1
    pid = None
    for t in reversed(ln.split()):
        if t.startswith("pid="):
            pid = t[4:].rstrip(")")
            break
    hit = fldi(ln, "hit")
    p1n = fldi(ln, "p1n")
    smin = fldi(ln, "smin")
    smax = fldi(ln, "smax")
    if None in (hit, p1n, smin, smax) or pid is None:
        die("reader B load line unparseable: " + ln[:100])
        continue
    lb["hits"] += hit
    lb["p1"] += p1n
    lb["nonp1"] += hit - p1n
    lb["smin"] = smin if lb["smin"] is None else min(lb["smin"], smin)
    lb["smax"] = smax if lb["smax"] is None else max(lb["smax"], smax)
    if smin < lo_b.get(pid, 1 << 30) or smax >= hi_rows.get(pid, -1):
        lb["outside"] += 1
lb_win = ",".join("{}:{}-{}".format(p, 0, hi_rows[p]) for p in hi_rows)
if (la and lb["loads"] == int(la["loads"])
        and lb["hits"] == int(la["hits"]) and lb["p1"] == int(la["p1"])
        and lb["nonp1"] == int(la["nonp1"])
        and str(lb["smin"]) == la["smin"]
        and str(lb["smax"]) == la["smax"] and lb["outside"] == 0
        and lb_win == la["window"] and la["lineage"] == "IDENTITY"
        and la["wbad"] == "0" and la["unread"] == "0"
        and la["ex"] == "[]" and la["zdef"] == "2"
        and la["nofile"] == "0" and la["sumbad"] == "0"
        and la["tbl_extra"] == "0"):
    good()
    print("  reader B       set-arithmetic twin: loads={} hits={} p1={}"
          " nonp1=0 smin/smax={}/{} window={} every load inside its"
          " armed window OK (lineage=IDENTITY, zdef=2 the two"
          " legitimate-0 lo bounds)".format(
              lb["loads"], lb["hits"], lb["p1"], lb["smin"],
              lb["smax"], lb_win))
else:
    die("reader B twin: lb={} la={}".format(lb, la))

# THE r424 CROSS-READ: the same seven-arg reader over the PRIOR bank's
# five rt files reads lineage=IDENTITY with every content term equal to
# the r424 banked line's own -- while the r424 banked line itself carries
# the as-run UNREADABLE record (the pre-fix reader's wnobound class;
# the r424 leg's FAIL 1). BOTH readings asserted: the fix round proven
# on the prior bank's own bytes.
m24 = (R424B / "markers.txt").read_text(encoding="utf-8")
m = re.search(r"rt_drain_lo stores=(\d+)", m24)
d24_lo = int(m.group(1)) if m else -1
m = re.search(r"rt_drain_hi stores=(\d+)", m24)
d24_hi = int(m.group(1)) if m else -1
_, out_24 = run_body(rtline_body,
                     [str(R424B / "rt_lines.txt"),
                      R424B / "rt_line_lo.txt", R424B / "rt_line_hi.txt",
                      R424B / "rt_arm_lo.txt", R424B / "rt_arm_hi.txt",
                      str(d24_lo), str(d24_hi)])
out_24 = out_24.rstrip("\n")
l24 = parse_lineage(out_24)
b24_line = re.search(r"(?m)^rt_lineage window=.*$", m24).group(0)
ct_keys = ("sig", "loads", "hits", "p1", "nonp1", "smin", "smax",
           "early", "late", "seq_bad")
b24_ct = dict(zip(ct_keys, re.search(
    r"sig=(\d+) loads=(\d+) hits=(\d+) p1=(\d+) nonp1=(\d+) "
    r"smin=(-?\d+) smax=(-?\d+) early=(\d+) late=(\d+) "
    r"wbad=(?:\d+) ex=\[[^\]]*\] seq_bad=(\d+)",
    b24_line).groups()))
if (l24 and l24["lineage"] == "IDENTITY"
        and l24["window"] == "1074:0-20,962:0-20"
        and all(l24[k] == b24_ct[k] for k in ct_keys)
        and "wbad=2" in b24_line and "unread=22" in b24_line
        and "lineage=UNREADABLE" in b24_line
        and "ex=['1074:wnobound', '962:wnobound']" in b24_line):
    good()
    print("  r424 cross    the FIXED reader over the r424 bank's five"
          " files: IDENTITY window=1074:0-20,962:0-20, every content"
          " term == the r424 banked line's own; the banked line itself"
          " the as-run UNREADABLE record (wbad=2 unread=22) -- BOTH"
          " readings OK (THE FIX-ROUND LAW, the r424 FAIL 1 closed)")
    print("    banked (r424): " + b24_line[:140])
else:
    die("r424 cross-read: {} vs banked {}".format(out_24, b24_line))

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

# ---- THE CLASSIFIER (the extracted contract_class, six argv, verbatim)
print("  -- the churn classifier (the extracted contract_class, verbatim;"
      " the re-leg cell-C pair)")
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
OK1C = ok_line(RIG / "cellC_churn_pass1.out", "CHURN1_OK")
OK2C = ok_line(RIG / "cellC_churn_pass2.out", "CHURN2_OK")
cap = re.search(r"\bcap=(\d+)", mline("churn_class:")).group(1)
ct1 = re.search(r"completion_tokens (\d+)", OK1C).group(1)
ct2 = re.search(r"completion_tokens (\d+)", OK2C).group(1)
m = re.search(r"churn_completion_tokens: native=(\d+) lmc=(\d+)", markers)
if (m and m.group(1) == ct1 and m.group(2) == ct2
        and "finish stop" in OK1C and "finish stop" in OK2C
        and ct1 != cap and ct2 != cap):
    good()
    print("  completion     native={} lmc={} both finish stop, NEITHER at"
          " the {} cap (THE r425 PROBE-CAP HEADROOM: the answer terms read"
          " COMPLETED tails) OK".format(ct1, ct2, cap))
else:
    die("completion census={} file {}/{}".format(
        m.groups() if m else None, ct1, ct2))
rc_c, out_c = run_body(pyout_body, [P1C, P2C, OK1C, OK2C, cap,
                                    "churn_class"], rcs=(0, 1))
out_c = out_c.rstrip("\n")
if out_c == mline("churn_class:"):
    good()
    print("  reader A       extracted contract_class over the banked FULL"
          " + OK records == the banked line BYTE-IDENTICAL OK")
    print("    " + out_c[:170])
else:
    die("churn_class reader drift: {} vs {}"
        .format(out_c, mline("churn_class:")))
if rc_c == (0 if "contract=HELD" in out_c else 1):
    good()
    print("  exit protocol  rc={:d} matches the reader's own "
          "sys.exit(0 if HELD else 1) verdict (BROKEN -> rc 1) OK"
          .format(rc_c))
else:
    die("churn_class exit protocol: rc={:d}".format(rc_c))


def seg_kv(seg):
    return dict(kv.split("=", 1) for kv in seg.split() if "=" in kv)


csegs = mline("churn_class:").split(" | ")
c1 = seg_kv(csegs[0])
c2 = seg_kv(csegs[1])
c3 = seg_kv(csegs[2])
c4 = seg_kv(csegs[3])
c5 = seg_kv(csegs[4])


def sclass_twin(ch):
    """Reader B's script-class table: an independent transcription of the
    spec the extracted classifier encodes (ASCII -> A; the script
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
if (str(n1) == c1["nonascii"] and str(dis1) == c1["distinct"]
        and str(tr1) == c1["trans"] and str(n2) == c2["nonascii"]
        and str(dis2) == c2["distinct"] and str(tr2) == c2["trans"]
        and answer_twin(t1) == c1["answer"]
        and answer_twin(t2) == c2["answer"]
        and c1["class"] == "coherent" and c2["class"] == "coherent"):
    good()
    print("  reader B       nonascii {}/{} distinct {}/{} trans {}/{} "
          "answers {}/{} class coherent/coherent re-derived OK"
          .format(n1, n2, dis1, dis2, tr1, tr2, answer_twin(t1),
                  answer_twin(t2)))
else:
    die("classifier twin: {}/{}/{}/{} vs {}/{}"
        .format(n1, dis1, tr1, answer_twin(t1), c1, c2))


# the stated twins: the SAME cue bytes (extracted from the runner, never
# retyped), an independent last-match derivation -- the classifier walks
# finditer overwriting a scalar; the twin collects (position, group-order)
# tuples and takes the maximum, over the SAME literal-decoded bodies
def grab_cue(name):
    mm = re.search(r"(?m)^" + name + r' = r"([^"]*)"', pyout_body)
    if not mm:
        die("cue pattern not found: " + name)
        return None
    return mm.group(1)


_cue_names = ("c_count", "c_num", "c_ans", "c_eq", "c_line")
CUE_B = re.compile(grab_cue("CA") + grab_cue("NUM") + grab_cue("CB")
                   + grab_cue("NUM") + grab_cue("CC") + grab_cue("NUM")
                   + grab_cue("CD") + grab_cue("NUM") + grab_cue("CE"),
                   re.M | re.I)


def _body(line):
    i = line.find("FULL ")
    return line[i + 5:] if i >= 0 else ""


def stated_twin(line):
    try:
        t = ast.literal_eval(_body(line))
    except (ValueError, SyntaxError):
        return None
    if not isinstance(t, str):
        return None
    best = None
    for m in CUE_B.finditer(t):
        for gi, name in enumerate(_cue_names):
            g = m.group(name)
            if g is not None:
                best = (m.start(), gi, int(g))
    return best[2] if best else None


def capped_twin(ok, ct, capv):
    mm = re.search(r"finish (\w+)", ok)
    if mm:
        return mm.group(1) == "length"
    return int(ct) >= int(capv)


st_ok = (str(stated_twin(P1C)) == c1["stated"]
         and str(stated_twin(P2C)) == c2["stated"]
         and c1["stated"] == "1001" and c2["stated"] == "1400"
         and not capped_twin(OK1C, ct1, cap)
         and not capped_twin(OK2C, ct2, cap)
         and c1["atcap"] == "0" and c2["atcap"] == "0"
         and c3 == {"cap": "1024", "dec": "11"}
         and c4["contract"] == "BROKEN"
         and c4["cause"] == "answer-split"
         and c5["term"] == "p2-completed")
if st_ok:
    good()
    print("  stated twins   p1 stated={} p2 stated={} re-derived over the"
          " decoded bodies; atcap 0/0 (both finish stop) OK -- the honest"
          " RED: contract=BROKEN cause=answer-split term=p2-completed"
          .format(stated_twin(P1C), stated_twin(P2C)))
else:
    die("stated/atcap twins: {}/{} vs {}/{}"
        .format(stated_twin(P1C), stated_twin(P2C), c1["stated"],
                c2["stated"]))

# the known-answer census (BANKED secondary evidence, never gated)
m = re.search(r"churn_known_answer_1400: native=(\d+) lmc=(\d+)", markers)
if m and m.group(1) == ("1" if "1400" in P1C else "0") \
        and m.group(2) == ("1" if "1400" in P2C else "0"):
    good()
    print("  known answer   census native={} lmc={} (the literal 1400"
          " stated by the LOADED record only -- the r409b law: the proof"
          " is answer-IDENTITY, never the literal) OK"
          .format(m.group(1), m.group(2)))
else:
    die("known answer census vs bytes")

# ---- THE PASS-TEXT NEEDLES: the oracle finding's own anchors, re-read
# from the DECODED bodies (the same literal_eval the classifier's stated
# reads through)
dec1 = ast.literal_eval(_body(P1C))
dec2 = ast.literal_eval(_body(P2C))
needles = (
    ("p1", dec1, "hotel-1000-1565", 3, "the manifest's 1000th entry -- the "
     "last one the native pass ever read"),
    ("p1", dec1, "mike-1399-3347", 0, "the manifest's TRUE last entry: NEVER "
     "read by the native pass"),
    ("p1", dec1, "1001", 4, "the misread answer (0..1000 inclusive counted "
     "as 1001)"),
    ("p1", dec1, "1400", 0, "the known answer: never stated natively"),
    ("p2", dec2, "mike-1399-3347", 2, "the manifest's TRUE last entry -- READ "
     "by the loaded pass"),
    ("p2", dec2, "1400", 4, "the known answer stated by the loaded pass"),
    ("p2", dec2, "1001", 0, "the native misread never appears"),
    ("p2", dec2, "hotel-1000-1565", 0, "the native pass's last-read entry"
     " never appears"),
)
for lbl, body_, needle, want, why in needles:
    got = body_.count(needle)
    if got == want:
        good()
        print("  needle         {} {:<16} x{:<2d} == {} ({}) OK"
              .format(lbl, needle, got, want, why))
    else:
        die("needle {} {} x{:d} != {:d}".format(lbl, needle, got, want))
print("  ANSWER-TERM RECORD (never a gate): the contract FAIL is REAL and"
      " its direction CONVICTS THE NATIVE PASS, not the loaded path --"
      " p1 (native, ct 558) read the manifest only to entry 1000"
      " (hotel-1000-1565 x3, mike-1399-3347 ABSENT) and stated 1001"
      " (0..1000 counted inclusive); p2 (loaded, ct 390) read the FULL"
      " manifest (mike-1399-3347 x2) and stated 1400 -- CORRECT, the"
      " known answer. The loaded path read MORE of the manifest than"
      " native on identical prompt+seed. Across legs the native oracle"
      " answered 1401 (r423) / 1399-at-the-512-cap (r424) / 1001 (both"
      " r425 attempts) and loaded answered 2200..0-salad (r423) / 18"
      " (r424 capped) / 9583-on-repetition (attempt 1) / 1400 (re-leg)"
      " -- the ORACLE ITSELF is the unstable term, and the r426"
      " robust-answer battery (native-oracle control legs) is the fix")
if P1C != P2C and ("native=" + chr(39) + P1C + chr(39) + " lmc="
                   + chr(39) + P2C + chr(39) + ")") in markers:
    good()
    print("  identity rec   byte-diverged recorded + the banked "
          "churn_identity line embeds the same P1C/P2C bytes OK")
else:
    die("churn_identity record embeds different bytes")

# ---- THE DENSE CHURND RECORD (cell D's own probe: the same 14,931-token
# manifest on the DENSE lane -- the oracle's SELF-CORRECTION witness)
print("  -- the dense CHURND record (cell D probe: the same manifest,"
      " self-corrected)")
OKD = ok_line(RIG / "cellD_probe.out", "CHURND_OK")
PD = ""
with open(RIG / "cellD_probe.out", encoding="utf-8",
          errors="replace") as fh:
    for ln in fh:
        if ln.startswith("CHURND_FULL"):
            PD = ln.rstrip("\n")
            break
ctd = re.search(r"completion_tokens (\d+)", OKD).group(1)
dd = ast.literal_eval(_body(PD))
d_needles = (
    ("mike-1399-3347", 1, "the manifest's TRUE last entry -- READ by the"
     " dense lane"),
    ("1400", 3, "the self-corrected answer, stated three times"),
    ("1001", 0, "the qwen4 cell-C native misread never fires here"),
    ("hotel-1000-1565", 0, "the early 0..1000 read left no wrong-entry"
     " anchor"),
)
d_ok = (ctd == "163" and "finish stop" in OKD
        and dd.endswith("1400") and "= 1400." in dd
        and "1399 - 0 + 1 = 1400" in dd)
for needle, want, why in d_needles:
    got = dd.count(needle)
    d_ok = d_ok and got == want
    if got == want:
        good()
        print("  needle         D {:<16} x{:<2d} == {} ({}) OK"
              .format(needle, got, want, why))
    else:
        die("needle D {} x{:d} != {:d}".format(needle, got, want))
if d_ok:
    good()
    print("  CHURND         ct={} finish stop, the text walks 0..1000"
          " then VERIFIES via mike-1399-3347 and self-corrects to"
          " 1400 (ends '= 1400.') -- the dense lane makes the SAME"
          " initial read as the qwen4 native pass and CORRECTS it: the"
          " misread is an oracle-mode artifact, not a lane defect OK"
          .format(ctd))
else:
    die("CHURND record form: ct={} tail={!r}".format(ctd, dd[-24:]))

# ---- THE PROBE-MANIFEST PAIR (the banked probe json + the extracted
# builder executed VERBATIM: formula -> bytes -> sha256 pin)
print("  -- the probe manifest (the banked probe json + the extracted"
      " builder, verbatim)")
pin_c = (RIG / "cellC_churn_probe.sha256").read_text(
    encoding="utf-8").split()[0]
probe_json_banked = RIG / "cellC_churn" / "churn" / "churn_probe.json"
sha_a = hashlib.sha256(probe_json_banked.read_bytes()).hexdigest()
if sha_a == pin_c == "a3f4c317f5e8e8af6cddcc3ae8884319ae01030cc5a375d23c" \
        "4f7b0bc7b7d14a":
    good()
    print("  reader A       sha256(banked churn_probe.json) == the banked"
          " pin a3f4c317... OK")
else:
    die("probe pin: banked {} vs pin {}".format(sha_a, pin_c))
_hb_head = ("python3 - \"$1\" \"$MIXMIXW\" \"$PROBE_CAP\" <<'PYEOF'")
_i = runner.index(_hb_head) + len(_hb_head) + 1
_j = runner.index("\nPYEOF", _i)
probe_builder = runner[_i:_j]
mm = re.search(r"(?m)^MIXMIXW=(\d+)", runner)
mixw = mm.group(1) if mm else None
mm = re.search(r"(?m)^PROBE_CAP=(\d+)", runner)
pcap = mm.group(1) if mm else None
if mixw == "600" and pcap == cap:
    good()
    print("  builder knobs  MIXMIXW={} PROBE_CAP={} (extracted from the"
          " as-run runner; == the banked cap={}) OK".format(mixw, pcap,
                                                            cap))
else:
    die("builder knobs: mixw={} pcap={} vs cap={}".format(mixw, pcap,
                                                          cap))
with tempfile.TemporaryDirectory() as td:
    _, out_b = run_body(probe_builder, [td, mixw, pcap])
    gen = pathlib.Path(td) / "churn_probe.json"
    sha_b = hashlib.sha256(gen.read_bytes()).hexdigest()
    n_gen = len([p for p in pathlib.Path(td).iterdir() if p.is_file()])
    sent = json.loads(gen.read_text(encoding="utf-8"))["prompt"].split()
if sha_b == pin_c and n_gen == 112:
    good()
    print("  reader B       the extracted builder EXECUTED VERBATIM ->"
          " churn_probe.json sha256 == the same pin + {:d} corpus members"
          " (110 ledger probes + the probe + the MIX1 prefix) OK"
          .format(n_gen))
else:
    die("probe regen: sha {} vs pin {} n={:d}".format(sha_b, pin_c, n_gen))
entries = sent[7:7 + 1400]
if (sent[0] == "The" and len(entries) == 1400
        and entries[0] == "juliet-0-429"
        and entries[999] == "quebec-999-9666"
        and entries[1000] == "hotel-1000-1565"
        and entries[1399] == "mike-1399-3347"):
    good()
    print("  sentinels      entry[0]=juliet-0-429 entry[999]=quebec-999-9666"
          " entry[1000]=hotel-1000-1565 entry[1399]=mike-1399-3347 -- the"
          " four anchors the answer-term record reads OK")
else:
    die("probe sentinels: {} .. {}".format(entries[0], entries[-1]))
pin_d = (RIG / "cellD" / "probe.sha256").read_text(
    encoding="utf-8").split()[0]
pin_e = (RIG / "cellE" / "probe.sha256").read_text(
    encoding="utf-8").split()[0]
sha_d = hashlib.sha256((RIG / "cellD" / "probe.out").read_bytes()).hexdigest()
sha_e = hashlib.sha256((RIG / "cellE" / "probe.out").read_bytes()).hexdigest()
if (sha_d == pin_d == "163e5f735d7ea30da33d0e16f8d0dfca1a65173d74f7b601116"
        "818f4dfb7f0fd"
        and sha_e == pin_e == "a948dd3f0ece4347bc021cb4aeb8c2c654f32e287"
        "cb09428a82cc20d3843b1a0"):
    good()
    print("  cellD/E pins   banked probe.out bytes hash to the banked pins"
          " 163e5f73... / a948dd3f... OK")
else:
    die("cellD/E probe pins: {} {} vs {} {}".format(sha_d, sha_e, pin_d,
                                                    pin_e))

# ---- THE LOAD COVERAGE (the retrieval census + the EXTHR lifetime rate +
# the STORES1 temporal count re-derived content-wise from the window's own
# timestamp span -- the live logmark numbering never survives into the
# banked capture, the timestamps do)
print("  -- the load coverage (the pass-2 retrieval + EXTHR + STORES1)")
pt1 = re.search(r"prompt_tokens (\d+)", OK1C).group(1)
pt2 = re.search(r"prompt_tokens (\d+)", OK2C).group(1)
if pt1 == pt2 == "14931":
    good()
    print("  prompt_tokens  {} == {} both passes OK".format(pt1, pt2))
else:
    die("prompt_tokens {}/{}".format(pt1, pt2))
retr = (
    ("Retrieved 12672 out of 12672 required tokens (from 12672 total "
     "tokens)", 4, "the full-prefix lookups"),
    ("Retrieved 1152 out of 1152 required tokens (from 12672 total "
     "tokens)", 2, "the tail-chunk lookups"),
)
for needle, want, why in retr:
    a = grep_count(serve_p, needle)
    b = occ_count(serve, needle)
    if a == want and b == want:
        good()
        print("  retrieval      {} x{:<2d} grep/occ both ({}) OK"
              .format(needle[:44], a, why))
    else:
        die("retrieval {} grepA={:d} occB={:d}".format(needle[:30], a, b))
lev_t = (RIG / "cellC_load_event_lines.txt").read_text(
    encoding="utf-8", errors="replace")
lev_lines = [ln_ for ln_ in lev_t.splitlines() if ln_.strip()]
m = re.search(r"load_events_pre_pass2=(\d+)", markers)
m2 = re.search(r"load_events_after_pass2=(\d+)", markers)
ev_ok = (len(lev_lines) == 2
         and m and m.group(1) == "0"
         and m2 and m2.group(1) == str(len(lev_lines)))
for ln in lev_lines:
    ma = re.search(r"attn=(\d+)", ln)
    mi = re.search(r"idx=(\d+)", ln)
    ev_ok = ev_ok and ma and mi and ma.group(1) == mi.group(1) == "12672"
if ev_ok:
    good()
    print("  load events    pre_pass2={} after={} ({} lines, every one"
          " attn==idx==12672 -- the retrieval fired at BOTH workers and"
          " they survived) OK".format(m.group(1), m2.group(1),
                                      len(lev_lines)))
else:
    die("load events: file={:d} census={}/{}"
        .format(len(lev_lines), m.group(1) if m else "?",
                m2.group(1) if m2 else "?"))
pt_n = int(pt1)
cov_n = 12672
if "{:.4f}".format(cov_n / pt_n) == "0.8487" and pt_n - cov_n == 2259:
    good()
    print("  coverage       12672/{} = {:.4f}, the {}-token tail computed"
          " natively (the fresh-store tail) OK".format(pt_n, cov_n / pt_n,
                                                       pt_n - cov_n))
else:
    die("coverage arithmetic")
grab_gcount("STORES1")
st_pat = pat["STORES1"]
st_a = grep_count(serve_p, st_pat)
st_ts = []
for mm_ in re.finditer(r"\[2026-12-13 (\d\d):(\d\d):(\d\d),\d+\]"
                      r"[^\n]*Stored (\d+) out of total (\d+) tokens",
                      serve):
    st_ts.append((int(mm_.group(1)) * 3600 + int(mm_.group(2)) * 60
                  + int(mm_.group(3)), int(mm_.group(4))))
sw1 = (RIG / "spec_win_p1.txt").read_text(encoding="utf-8",
                                         errors="replace")
tsp = re.findall(r"12-13 (\d\d):(\d\d):(\d\d)", sw1)
w_t0 = int(tsp[0][0]) * 3600 + int(tsp[0][1]) * 60 + int(tsp[0][2])
w_t1 = int(tsp[-1][0]) * 3600 + int(tsp[-1][1]) * 60 + int(tsp[-1][2])
st_inside = [x for x in st_ts if w_t0 <= x[0] <= w_t1]
st_hist = {}
for _, n in st_ts:
    st_hist[n] = st_hist.get(n, 0) + 1
m = re.search(r"churn_pass1_store_lines=(\d+)", markers)
if (st_a == 472 == len(st_ts)
        and st_hist == {1152: 240, 4608: 112, 6912: 4, 8064: 112,
                        13824: 4}
        and sum(x[1] for x in st_ts) == 1778688
        and m and int(m.group(1)) == len(st_inside) == 30):
    good()
    print("  store census   whole log: {:d} lines / hist"
          " 1152x240 4608x112 6912x4 8064x112 13824x4 / sum 1,778,688"
          " OK".format(st_a))
    print("  STORES1        the temporal gcount re-derived CONTENT-WISE:"
          " the pass-1 window's own SpecDecoding timestamp span"
          " [{}:{}-{}:{}] holds exactly {:d} Stored lines (the next at"
          " +{:d}s -- the churn batch); the live logmark line numbering"
          " never survives into the banked capture, the timestamps do OK"
          .format(tsp[0][0], tsp[0][1], tsp[-1][0], tsp[-1][1],
                  len(st_inside), st_ts[len(st_inside)][0] - w_t1))
else:
    die("store census: grepA={:d} py={:d} hist={} inside={:d} banked={}"
        .format(st_a, len(st_ts), st_hist, len(st_inside),
                m.group(1) if m else "?"))
ex_all = re.findall(r"External prefix cache hit rate[^\n]*", serve)
ex_a = grep_count(serve_p, "External prefix cache hit rate")
ex_zero = [ln_ for ln_ in ex_all if "External prefix cache hit rate: 0.0%" in ln_]
ex_nz = [ln_ for ln_ in ex_all if "External prefix cache hit rate: 0.0%" not in ln_]
ex_vals = set(re.findall(r"hit rate: ([0-9.]+%)", "\n".join(ex_nz)))
if (ex_a == len(ex_all) == 63 and len(ex_zero) == 59
        and len(ex_nz) == 4 and ex_vals == {"2.9%"}):
    good()
    print("  EXTHR          {:d} lifetime-rate lines: {:d} at 0.0% + {:d}"
          " nonzero, ALL 2.9% (the engine's CUMULATIVE request-level rate"
          " -- the capture point is NON-VACUOUSITY, never cost evidence)"
          " OK".format(ex_a, len(ex_zero), len(ex_nz)))
else:
    die("EXTHR census: {} {} {}".format(ex_a, len(ex_zero), ex_nz))
sd_a = grep_count(serve_p, "LMC seed mismatch")
sd_b = occ_count(serve, "LMC seed mismatch")
if sd_a == 0 and sd_b == 0:
    good()
    print("  SEEDDROP       zero 'LMC seed mismatch' lines (the _lmc_seed_"
          "write want_idx branch never fired) OK")
else:
    die("SEEDDROP {} {}".format(sd_a, sd_b))
cum_t = (RIG / "cellC_churn_cum.txt").read_text(encoding="utf-8",
                                                errors="replace")
cum_rows = re.findall(r"CHURN i=(\d+) prompt_tokens=(\d+) cum=(\d+)"
                      r" dt=(\d+)s", cum_t)
cum_last = int(cum_rows[-1][2]) if cum_rows else -1
cum_sum = sum(int(r[1]) for r in cum_rows)
kv_t = (RIG / "kv_pool_cellC.txt").read_text(encoding="utf-8",
                                             errors="replace")
m = re.search(r"XPU KV cache size: ([0-9,]+) tokens", kv_t)
pool_c = int(m.group(1).replace(",", "")) if m else -1
m = re.search(r"(?m)^pool_c=(\d+) tokens", markers)
m2 = re.search(r"(?m)^churn_target=pool\*5/4=(\d+) tokens", markers)
m3 = re.search(r"(?m)^churn_total_tokens=(\d+) ", markers)
tgt_c = pool_c * 5 // 4
if (len(cum_rows) == 27 and cum_last == cum_sum
        and [int(r[0]) for r in cum_rows] == list(range(27))
        and m and m.group(1) == str(pool_c) == "316888"
        and m2 and m2.group(1) == str(tgt_c) == "396110"
        and m3 and m3.group(1) == str(cum_last) == "402566"
        and cum_last >= tgt_c):
    good()
    print("  churn clock    pool_c={} target=pool*5/4={} cum={} over {:d}"
          " batch prompts (each row's prompt_tokens sums to the cum; the"
          " loop stopped at cum >= target) OK"
          .format(pool_c, tgt_c, cum_last, len(cum_rows)))
else:
    die("churn clock: pool={} target={} cum={} rows={:d}"
        .format(pool_c, tgt_c, cum_last, len(cum_rows)))

# ---- THE CELLS D + E (the walk-line gates on the dense + gemma lanes)
print("  -- the cells D + E (the unconditional-hook forward gate on the"
      " dense qwen3.8 + gemma4 lanes)")
print("  cell D (dense qwen3.8-27b-fp8, serveD_final.log + the filtered"
      " copy):")
for name, key in (("R421D_HOOK", "hook_ok"), ("R421D_WRAP", "wrap"),
                  ("R421D_WALK_TOT", "walk_total"), ("R421D_WALK", "walk"),
                  ("R421D_WALK_EC", "walk_enginecore"),
                  ("R421D_SRCFALL", "source_fallback"),
                  ("R421D_HM_OK", "hybrid_ok"),
                  ("R421D_HM_BAD", "hybrid_prefix"),
                  ("R421D_IDX", "idx_any"), ("R421D_RAISE", "raise"),
                  ("R421D_HKFAIL", "hook_failed"),
                  ("R421D_ATTRFAIL", "attach_failed")):
    want = cD[key]
    a = grep_count(serveD_p, pat[name])
    b = occ_count(serveD, pat[name])
    fb = grep_count(r421lD_p, pat[name])
    tg = str(a) == want and fb == a
    if tg:
        good()
    else:
        die("{} census={} serveA={:d} filtA={:d}"
            .format(name, want, a, fb))
    print("  {:<14} census={:<4} grepA={:<4d} occB={:<4d} filtA={:<3d} {}"
          .format(name, want, a, b, fb, "OK" if tg else "DRIFT"))
want = cDr["store"]
a = grep_count(serveD_p, pat["D_STORE"])
b = occ_count(serveD, pat["D_STORE"])
dsl = (RIG / "cellD_store_lines.txt").read_text(encoding="utf-8",
                                                errors="replace")
c = len([ln_ for ln_ in dsl.splitlines() if ln_.strip()])
if str(a) == want == "20" and b == a and c == a:
    good()
    print("  D_STORE        census={} grepA={:d} occB={:d} the banked"
          " extraction file carries the same {:d} nonzero-store lines OK"
          .format(want, a, b, c))
else:
    die("D_STORE {} {} {} {}".format(want, a, b, c))
want = cDr["load"]
a = grep_count(serveD_p, pat["D_LOADEV"])
b = occ_count(serveD, pat["D_LOADEV"])
if str(a) == want == "0" and b == 0:
    good()
    print("  D_LOADEV       census={} zero load events on the fresh store"
          " (the r417 control oracle shape: stores live, loads vacuous)"
          " OK".format(want))
else:
    die("D_LOADEV {} {} {}".format(want, a, b))
print("  cell E (gemma4-31b at the certified LMC-off GEMMA_NAT posture,"
      " serveE_final.log):")
for name, key in (("R421E_HOOK", "hook_ok"), ("R421E_WRAP", "wrap"),
                  ("R421E_WALK_TOT", "walk_total"),
                  ("R421E_RAISE", "raise"),
                  ("R421E_HKFAIL", "hook_failed"),
                  ("R421E_ATTRFAIL", "attach_failed")):
    want = cE[key]
    a = grep_count(serveE_p, pat[name])
    b = occ_count(serveE, pat[name])
    fb = grep_count(r421lE_p, pat[name])
    tg = str(a) == want and fb == a
    if tg:
        good()
    else:
        die("{} census={} serveA={:d} filtA={:d}"
            .format(name, want, a, fb))
    print("  {:<14} census={:<4} grepA={:<4d} occB={:<4d} filtA={:<3d} {}"
          .format(name, want, a, b, fb, "OK" if tg else "DRIFT"))
for name, key in (("E_LMC", "lmc_lines"), ("E_MX", "mx_lines"),
                 ("E_SKIN", "skin_template_lines")):
    want = cE[key]
    a = grep_count(serveE_p, pat[name])
    b = occ_count(serveE, pat[name])
    tg = str(a) == want and b == a
    if tg:
        good()
    else:
        die("{} census={} serveA={:d} occB={:d}".format(name, want, a, b))
    print("  {:<14} census={:<4} grepA={:<4d} occB={:<4d} {}"
          .format(name, want, a, b, "OK" if tg else "DRIFT"))
bat_ok = True
for f, want_ok, want_full in (("cellD/probe.out", 3, 3),
                              ("cellE/probe.out", 3, 0)):
    t_ = (RIG / f).read_text(encoding="utf-8", errors="replace")
    n_ok = len(re.findall(r"(?m)^PROMPT_OK ", t_))
    n_nan0 = len(re.findall(r"LP_NAN 0", t_))
    n_nan1 = len(re.findall(r"LP_NAN [1-9]", t_))
    n_full = len(re.findall(r"(?m)^PROMPT_FULL ", t_))
    row_ok = (n_ok == want_ok and n_nan0 == want_ok and n_nan1 == 0
              and n_full == want_full)
    bat_ok = bat_ok and row_ok
    if row_ok:
        good()
    else:
        die("battery {} ok={:d} nan0={:d} full={:d}"
            .format(f, n_ok, n_nan0, n_full))
    print("  battery        {} PROMPT_OK x{:d} LP_NAN 0 x{:d} (no NaN"
          " logprobs){} OK".format(f, n_ok, n_nan0,
                                  ", PROMPT_FULL x{:d}".format(n_full)
                                  if want_full else ""))
if not bat_ok:
    die("battery rows drifted")
for f, model, extra in (("bootD.txt", "/models/qwen3.8-27b-fp8", "spec=3"),
                        ("bootE.txt", "/models/gemma4-31b", "spec=0")):
    b_ = (RIG / f).read_text(encoding="utf-8", errors="replace")
    lm = re.search(r"(?m)^ARC_SERVE_LAUNCHED .*$", b_)
    row_ok = lm and "image=vllm-arc:v0.30.0-b70-p74t" in lm.group(0) \
        and "name=arc-p74t" in lm.group(0) \
        and ("model=" + model) in lm.group(0) \
        and "graph=1" in lm.group(0) and extra in lm.group(0)
    if row_ok:
        good()
        print("  posture        {} the p74t image + arc-p74t name +"
              " model={} + graph=1 + {} reached bash -- THE LAUNCH-CHAIN"
              " FIX live on the re-leg OK".format(f, model, extra))
    else:
        die("posture {} : {}".format(f, lm.group(0)[:120] if lm else "NONE"))

# ---- THE CROSS-LEG CLASSIFIER TABLE (the SAME extracted reader over every
# banked cell-C pass pair: re-leg + attempt-1 byte-pinned; r423/r424 are
# OLD-FORM lines -- the per-pass content terms compared, the structural
# fields recorded as the pre-r425 reader's own limits)
print("  -- the cross-leg classifier table (the extracted reader over")
print("     every banked cell-C pass pair)")


def full_line(path, tag):
    with open(path, encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if ln.startswith(tag):
                return ln.rstrip("\n")
    return ""


def cap_of(path):
    return str(json.loads(pathlib.Path(path).read_text(
        encoding="utf-8"))["max_tokens"])


def pass_kv(seg):
    return dict(kv.split("=", 1) for kv in seg.split() if "=" in kv)


a1_class = re.search(r"(?m)^churn_class: .*$", snap).group(0)
m23 = (R423B / "rig_logs" / "markers.txt").read_text(encoding="utf-8",
                                                    errors="replace")
r23_class = re.search(r"(?m)^churn_class: .*$", m23).group(0)
r24_class = re.search(r"(?m)^churn_class: .*$", m24).group(0)
xrows = (
    ("re-leg", RIG, cap, mline("churn_class:"), True),
    ("attempt-1", A1 / "r424_dir",
     cap_of(A1 / "r424_dir" / "cellC_churn" / "churn_probe.json"),
     a1_class, True),
    ("r424", R424B, cap_of(R424B / "cellC_churn" / "churn_probe.json"),
     r24_class, False),
    ("r423", R423B / "rig_logs",
     cap_of(R423B / "rig_logs" / "cellC_churn" / "churn_probe.json"),
     r23_class, False),
)
CK = ("nonascii", "distinct", "trans", "answer")
for label, dirp, cap_x, banked_line, byte_pin in xrows:
    P1x = full_line(dirp / "cellC_churn_pass1.out", "CHURN1_FULL")
    P2x = full_line(dirp / "cellC_churn_pass2.out", "CHURN2_FULL")
    O1x = ok_line(dirp / "cellC_churn_pass1.out", "CHURN1_OK")
    O2x = ok_line(dirp / "cellC_churn_pass2.out", "CHURN2_OK")
    # the tag argv is the reader's own line prefix -- every row runs the
    # SAME reader under its banked tag "churn_class", so the byte-pin
    # rows compare honestly and the label lives in the table's own print
    rc_x, out_x = run_body(pyout_body, [P1x, P2x, O1x, O2x, cap_x,
                                        "churn_class"], rcs=(0, 1))
    out_x = out_x.rstrip("\n")
    if byte_pin:
        tg = out_x == banked_line
        if tg:
            good()
            print("  table {:<10} cap={:<4} BYTE-IDENTICAL to its banked"
                  " markers line OK".format(label, cap_x))
        else:
            die("table {} byte pin:\n  A {}\n  B {}"
                .format(label, out_x[:160], banked_line[:160]))
    else:
        nb = [pass_kv(s) for s in out_x.split(" | ")[:2]]
        bb = [pass_kv(s) for s in banked_line.split(" | ")[:2]]
        tg = all(nb[i][k] == bb[i][k] for i in (0, 1) for k in CK)
        # THE CLASS DELTA, recorded never failed: the old lines carry the
        # pre-rep-arm byte-class only; the extracted reader's rep arm
        # re-derives the true class over the same corpus
        if label == "r423":
            tg = tg and bb[0]["class"] == "coherent" \
                and bb[1]["class"] == "coherent" \
                and nb[0]["class"] == "coherent" \
                and nb[1]["class"] == "REPETITION" \
                and float(nb[1]["rep"].split("/")[0]) >= 0.9
            delta = ("class delta RECORDED: banked p2 coherent (the r423"
                     " byte-classifier's repetition blind spot) vs"
                     " REPETITION re-derived (rep {}) -- THE r425 REP ARM"
                     " CATCHING WHAT THE r423 READER MISSED"
                     .format(nb[1]["rep"]))
        else:
            tg = tg and all(nb[i]["class"] == bb[i]["class"] == "coherent"
                            for i in (0, 1))
            delta = ("class coherent on all four derivations (the r424"
                     " p2 tail is mid-JSON at the cap, non-repetitive)")
        if tg:
            good()
            print("  table {:<10} cap={:<4} old-form line: every"
                  " comparable per-pass byte term equal ({} / {}); {} --"
                  " the old line's own limits recorded: no rep/stated/"
                  "atcap fields, no finish word on the OK line (the"
                  " capped() ct>=cap branch) OK"
                  .format(label, cap_x, nb[0]["answer"], nb[1]["answer"],
                          delta))
        else:
            die("table {} content: {} vs {}".format(label, nb, bb))
print("  ORACLE-TERM INSTABILITY RECORD (never a gate): the native pass's"
      " answer across legs = 1401 (r423) / 1399-at-the-512-cap (r424) /"
      " 1001 (attempt 1) / 1001 (re-leg); the loaded pass's = the"
      " 22000..0 salad (r423) / 18-at-the-512-cap (r424) / 9583 on the"
      " zulu-alpha repetition (attempt 1) / 1400 CORRECT (re-leg) -- the"
      " 512-cap legs truncated before ANY answer term existed (the r424"
      " contract-BROKEN class), the r425 cap headroom moved the failure"
      " to a REAL answer-split between two coherent completions, and the"
      " native oracle is the unstable term -- the r426 native-oracle"
      " control legs + the robust-answer battery are the fix")

# ---- THE ATTEMPT-1 CENSUS (the orphaned-env leg: its own banked log + the
# boot files that convicted the launch-chain vehicle defect)
print("  -- the attempt-1 census (the orphaned-env leg, its own banked"
      " log)")
a1log = (A1 / "leg.log").read_text(encoding="utf-8", errors="replace")
a1_checks = (
    (r"(?m)^R425_LMC_VERDICT ", 1, "the verdict line"),
    (r"(?m)^R425_.*: FAIL", 21, "the FAIL census"),
    (r"(?m)^R425_.*_OK", 32, "the OK census"),
    (r"(?m)^TEXT_BATTERY: FAIL", 2, "the no-PROMPT_OK failures"),
    (r"(?m)^W14_RESTORE_SKIPPED", 1, "the skipped W14 restore"),
    (r"(?m)^ARC_IMAGE=vllm-arc:v0\.30\.0-b70-p74t$", 2, "the p74t image"
     " declarations"),
)
a1_ok = True
for rx, want, why in a1_checks:
    a = len(re.findall(rx, a1log))
    b = grep_count(A1 / "leg.log", rx.replace("(?m)", ""))
    if a == want and b == want:
        good()
        print("  a1 census      {:<34} = {:<3d} (grep + occ both) OK"
              .format(why, a))
    else:
        a1_ok = False
        die("a1 census {} occ={:d} grep={:d} want={:d}"
            .format(why, a, b, want))
a1v = re.search(r"(?m)^R425_LMC_VERDICT .*$", a1log).group(0)
if ("GATE_FAIL=21" in a1v and "celld_hook_0_wrap_0" in a1v
        and "celle_hook_0" in a1v and "live_0" in a1v
        and "rt_lineage_IDENTITY" in a1v):
    good()
    print("  a1 verdict     RED GATE_FAIL=21 with the cellD/cellE"
          " all-zero terms (no boot ever happened on the cells -- the"
          " runner polled containers that never existed) OK")
else:
    die("a1 verdict form: " + a1v[:150])
orphan = ("image=vllm-arc:v0.30.0-b70 ", "name=arc-test",
          "model=/models/qwen3.8-27b-fp8", "graph=0")
for f in ("bootD.txt", "bootD_tail.txt", "bootE.txt", "bootE_tail.txt"):
    p = A1 / "r424_dir" / f
    b_ = p.read_text(encoding="utf-8", errors="replace")
    lm = re.search(r"(?m)^ARC_SERVE_LAUNCHED .*$", b_)
    o_ok = lm and all(s in lm.group(0) for s in orphan) \
        and b_.count("p74t") == 0
    if o_ok:
        good()
    else:
        die("a1 orphan posture {}: {}".format(f, lm.group(0)[:120]
                                              if lm else "NONE"))
bd = (A1 / "r424_dir" / "bootD.txt").read_bytes()
bt = (A1 / "r424_dir" / "bootD_tail.txt").read_bytes()
ed = (A1 / "r424_dir" / "bootE.txt").read_bytes()
et = (A1 / "r424_dir" / "bootE_tail.txt").read_bytes()
if bd == bt and ed == et:
    good()
    print("  a1 orphan      bootD==tail md5 {} / bootE==tail md5 {} --"
          " both launches PRINTED THE ENVIRONMENT AND RAN BARE at script"
          " defaults: the base image, the arc-test name, the DEFAULT"
          " qwen3.8 model on BOTH cells (cell E never saw gemma),"
          " graph=0 -- the blank-line-in-the-env-continuation conviction"
          " OK".format(hashlib.md5(bd).hexdigest()[:8],
                       hashlib.md5(ed).hexdigest()[:8]))
else:
    die("a1 boot vs tail identity")

# ---- THE CLOSE-OUT W14 RECORD (the trap-restore failure + the manual
# retry + the bootgap census + the outage clock)
print("  -- the close-out W14 record (the failed trap restore + the"
      " manual retry)")
CLO = D / "closeout"
pys = (CLO / "w14_restore_20261213_145827" / "pyspy_after_fail.txt").read_text(
    encoding="utf-8", errors="replace")
if (len(pys.splitlines()) == 101
        and pys.startswith("=== py-spy dump hostpid=373099")
        and pys.count("weight_loader") == 2
        and pys.count("load_eagle_model") == 2
        and pys.count("vocab_parallel_embedding.py:507") == 2
        and pys.count("wait_for_ready") == 1):
    good()
    print("  pyspy          the stuck EngineCore dump: weight_loader x2"
          " + load_eagle_model x2 + vocab_parallel_embedding.py:507 x2"
          " -- the failed restore's boot sat mid WEIGHT LOAD when the"
          " 840 s health wait expired OK")
else:
    die("pyspy form: {:d} lines".format(len(pys.splitlines())))
dme = (CLO / "dmesg_window_698400_698700.txt").read_text(
    encoding="utf-8", errors="replace")
if (len(dme.splitlines()) == 6
        and dme.count("Engine reset: engine_class=bcs") == 2
        and dme.count("Xe device coredump") == 2
        and dme.count("guc_id=17") == 1 and dme.count("guc_id=22") == 1
        and "698617.669512" in dme and "698618.638523" in dme):
    good()
    print("  dmesg          BOTH cards reset (b1:00.0 guc_id=17 @698617 +"
          " da:00.0 guc_id=22 @698618, both with coredumps) -- the"
          " arc-p74t kill hit a genuine two-card bcs engine reset OK")
else:
    die("dmesg form: {:d} lines".format(len(dme.splitlines())))
evp = (CLO / "w14_arc_events_probe2.txt").read_text(
    encoding="utf-8", errors="replace")
if (len(evp.splitlines()) == 15 and "rc=0" in evp
        and "14:58:26 kill     arc-p74t" in evp
        and "14:58:27 die      arc-p74t" in evp
        and "14:58:27 destroy  arc-p74t" in evp):
    good()
    print("  events probe   kill 14:58:26 -> die 14:58:27 -> destroy"
          " 14:58:27 on arc-p74t, the action histogram banked OK")
else:
    die("events probe form: {:d} lines".format(len(evp.splitlines())))
r1 = (CLO / "w14_restore.log").read_text(encoding="utf-8",
                                         errors="replace")
r2 = (CLO / "w14_restore2.log").read_text(encoding="utf-8",
                                          errors="replace")
rf = (RIG / "w14_restore.log").read_text(encoding="utf-8",
                                          errors="replace")
if ("W14_SERVE_LAUNCHED 2026-12-13T14:00:12Z" in r1
        and "W14_HEALTH_OK 2026-12-13T14:04:32Z" in r1
        and "W14_FINAL rc=0" in r1
        and "w14_restore_20261213_140005" in r1):
    good()
    print("  restore 1      the mid-leg CLEAN restore 14:00:12 ->"
          " HEALTH_OK 14:04:32 rc=0 (BEFORE the leg began) OK")
else:
    die("restore1 form")
if ("W14_SERVE_LAUNCHED 2026-12-13T15:22:36Z" in r2
        and "W14_HEALTH_OK 2026-12-13T15:26:56Z" in r2
        and "W14_FINAL rc=0" in r2
        and "w14_restore_20261213_152218" in r2):
    good()
    print("  restore 2      the manual retry 15:22:36 -> HEALTH_OK"
          " 15:26:56 rc=0 -- THE CLEAN RECIPE RESTORED THE INCUMBENT OK")
else:
    die("restore2 form")
if (len(rf.splitlines()) == 15
        and "W14_SERVE_LAUNCHED 2026-12-13T14:58:34Z" in rf
        and "W14_RESTORE_FAIL 2026-12-13T15:12:35Z" in rf
        and "(no health after 840 s)" in rf):
    good()
    print("  trap restore   FAILED: launched 14:58:34 (the wrapper's"
          " EXIT-trap restore), no health after 840 s at 15:12:35 --"
          " the restore waited 7x past the largest legitimate boot"
          " silence; the boot died mid weight-load (the two-card reset)"
          " OK")
else:
    die("trap restore form: {:d} lines".format(len(rf.splitlines())))
smk = (CLO / "w14_recipe_smoke.txt").read_text(encoding="utf-8",
                                               errors="replace")
if ("W14_ALREADY_HEALTHY 2026-12-13T15:49:10Z" in smk
        and "SMOKE_RC=0" in smk):
    good()
    print("  smoke          W14_ALREADY_HEALTHY 15:49:10Z + SMOKE_RC=0"
          " (the recipe re-run at close-out) OK")
else:
    die("smoke form")
bgp = (CLO / "w14_bootgap_census.txt").read_text(encoding="utf-8",
                                                errors="replace")
bands = ("BAND >= 120s: 0 of 89", "BAND >= 240s: 0 of 89",
         "BAND >= 300s: 0 of 89", "BAND >= 420s: 0 of 89",
         "BAND >= 600s: 0 of 89")
inc_rows = [ln_ for ln_ in bgp.splitlines() if ln_.startswith("INC ")]
bg_ok = ("W14_BOOTGAP logs=94 complete=89 incomplete=5 unreadable=0" in bgp
         and all(b in bgp for b in bands)
         and "GAP  116s boot= 428s" in bgp
         and "n=89 boot_s min=249 median=251 max=428" in bgp
         and "median=61 p90=61 max=116" in bgp
         and len(inc_rows) == 5
         and inc_rows[-1].startswith("INC first=14:58:36")
         and inc_rows[-1].endswith("w14_restore_20261213_152218"))
if bg_ok:
    good()
    print("  bootgap        89 healthy boots, largest intra-boot silence"
          " 116 s, EVERY band 0 of 89 -- the failed restore did NOT die"
          " of a slow boot; the 5 INC rows include the failed trap"
          " restore's own boot (first=14:58:36, last line 15:00:17 mid"
          " weight-load, read through the 152218 retry's capture of the"
          " SAME long-lived W14 container) OK")
else:
    die("bootgap form: bands {} inc {:d}".format(
        [b for b in bands if b not in bgp], len(inc_rows)))
clo_log = (CLO / "leg.log").read_text(encoding="utf-8",
                                      errors="replace")
m = re.search(r"R425_W14_STOPPED (\d\d):(\d\d):(\d\d)Z", clo_log)
stop_s = (int(m.group(1)) * 3600 + int(m.group(2)) * 60
          + int(m.group(3))) if m else -1
m = re.search(r"W14_HEALTH_OK 2026-12-13T(\d\d):(\d\d):(\d\d)Z", r2)
ok_s = (int(m.group(1)) * 3600 + int(m.group(2)) * 60
        + int(m.group(3))) if m else -1
if ok_s > stop_s > 0 and ok_s - stop_s == 4724:
    good()
    print("  outage clock   14:08:12Z -> 15:26:56Z = {:d} s = 78 min"
          " 44 s (the longest W14 outage of the P7 lane, banked"
          " honestly) OK".format(ok_s - stop_s))
else:
    die("outage clock: {} -> {} = {:d}".format(stop_s, ok_s,
                                               ok_s - stop_s))

# ---- THE MACHINE VERDICT CROSS-READ (every term of the runner's own
# verdict line re-derived above from the bank bytes)
vline = re.search(r"(?m)^R425_LMC_VERDICT .*$", clo_log).group(0)
loads_c = re.search(r"load_events_after_pass2=(\d+)", markers).group(1)
vterms = (
    "RED GATE_FAIL=1 ",
    "CELLC=fm2_{}clean+{}concurrent_of_{}_seam_{}_nz_{}_null_{}"
    .format(fm["fm2"], fm["concurrent_writer"], fm["fm2"], fm["seam"],
            fm["nz"], fm["nullblk"]),
    "fm3_{}/{}_null3_{}".format(fm["fm3"], fm["fm3"], fm["nullblk3"]),
    "r421_hook_{}_wrap_{}_walk_{}_ec_{}_hmok_{}_idx11_{}_reg={}"
    "_unreg={}".format(r421["hook_ok"], r421["wrap"], r421["walk"],
                       r421["walk_enginecore"], r421["hybrid_ok"],
                       r421["idx11"], fmreg["tot"], unreg["shadow_fallback"]),
    "mtp=class={}_rep=class={}".format(mtp["class"], repg["class"]),
    "rt_hit_{}_rt_miss_{}_rt_rows_{}_rt_zhit_{}_rt_store_{}_rt_load_{}"
    "_rt_lineage_{}".format(rtc["hit"], rtc["miss"], rtc["rows"],
                            rtc["zero_hit"],
                            rtc["store"].split("_of_")[0],
                            rtc["load"].split("_of_")[0], la["lineage"]),
    "_idv_OPEN_",
    "celld_hook_{}_wrap_{}_walk_{}_ec_{}_hmok_{}_idx_{}_store_{}_load_{}"
    "_live_1".format(cD["hook_ok"], cD["wrap"], cD["walk"],
                     cD["walk_enginecore"], cD["hybrid_ok"],
                     cD["idx_any"], cDr["store"], cDr["load"]),
    "celle_hook_{}_wrap_{}_walktot_{}_lmc_{}_mx_{}_skin_{}_live_1"
    .format(cE["hook_ok"], cE["wrap"], cE["walk_total"], cE["lmc_lines"],
            cE["mx_lines"], cE["skin_template_lines"]),
    "seat_instance_{}_module_{}_pending_{}".format(fmwrap["instance"],
                                                  fmwrap["module"],
                                                  fmwrap["pending"]),
    "loads_c={}".format(loads_c),
    "KVFMT_C={}_FORM_C={}_XFER_C={}".format(r43p["kvfmt"], r43p["form"],
                                            r43p["xfer"]),
    "SEEDDROP_C={}_EXTHR_C={}".format(sd_a, 1 if ex_nz else 0),
    " 2026-12-13T14:58:27Z",
)
v_ok = True
for vt in vterms:
    if vt not in vline:
        v_ok = False
        die("verdict term missing: " + vt[:80])
if v_ok:
    good()
    print("  verdict x-read every census term of R425_LMC_VERDICT RED"
          " GATE_FAIL=1 re-derived from the bank bytes and present in"
          " the runner's own line OK")

# ---- THE MD5 PIN RECORD (the as-run corpus pinned; the one honest
# divergence recorded, never failed)
md5s = {}
for ln in MD5S.read_text(encoding="utf-8").splitlines():
    w = ln.split()
    if len(w) == 2:
        md5s[w[1].lstrip("*").split("/")[-1]] = w[0]
if len(md5s) == 14:
    good()
else:
    die("md5s.txt rows: {:d}".format(len(md5s)))
asr = D / "as_run_tools"
as_ok = True
n_asr = 0
for p in sorted(asr.iterdir()):
    if p.name == "md5s.txt" or p.name == "rig_md5_at_closeout.txt":
        continue
    n_asr += 1
    h = hashlib.md5(p.read_bytes()).hexdigest()
    if md5s.get(p.name) == h:
        good()
    else:
        as_ok = False
        die("as-run md5 {} = {} pin {}".format(p.name, h,
                                               md5s.get(p.name)))
if as_ok and n_asr == len(md5s) - 3:
    print("  as-run md5s    all {:d} as_run_tools members byte-equal to"
          " their md5s.txt pins OK".format(n_asr))
else:
    if as_ok:
        die("as-run md5 count {:d} != {:d}".format(n_asr, len(md5s) - 3))
# rig_md5_at_closeout.txt is the rig-state EVIDENCE snapshot, never a
# shipped tool -- unpinned by design; its own four probe rows restate the
# md5s.txt pins for the four prior-leg harness tools
clo_md5 = (asr / "rig_md5_at_closeout.txt").read_text(
    encoding="utf-8")
clo_probe_ok = all(
    md5s[name] in clo_md5 and ("/" + name) in clo_md5
    for name in ("r424_rt_probe_det.py", "r416_probe_det.py",
                 "r420_probeproof_p74s.py", "r424_rtproof.py"))
if clo_probe_ok:
    good()
    print("  closeout md5   the rig-state snapshot's four probe rows"
          " restate the md5s.txt pins (evidence member, unpinned by"
          " design) OK")
else:
    die("closeout md5 snapshot probe rows")
tr_map = (
    ("r425_lmc_cells_p74t.sh", "r425_lmc_cells_p74t.sh"),
    ("r425_make_runner.py", "r425_make_runner.py"),
    ("r425_ship_cells.sh", "r425_ship_cells.sh"),
)
tr_ok = True
for banked, tracked in tr_map:
    hb = hashlib.md5((asr / banked).read_bytes()).hexdigest()
    ht = hashlib.md5(
        (D.parents[1] / "tools" / "ar" / tracked).read_bytes()).hexdigest()
    if hb == ht:
        good()
    else:
        tr_ok = False
        die("tracked twin {} banked={} tracked={}".format(banked, hb, ht))
pb_ok = True
for banked in ("r424_rt_probe_det.py", "r416_probe_det.py",
               "r420_probeproof_p74s.py", "r424_rtproof.py"):
    # the four prior-leg harness tools are NOT tracked tree members --
    # their honest twin is the PRIOR bank's own banked copy (the r424
    # ship, provenance by cross-bank identity + the md5s.txt pin)
    hb = hashlib.md5((asr / banked).read_bytes()).hexdigest()
    hp = hashlib.md5((R424B / "as_run_tools" / banked).read_bytes()
                     ).hexdigest()
    if hb == hp == md5s[banked]:
        good()
    else:
        pb_ok = False
        die("prior-bank twin {} banked={} r424={} pin={}"
            .format(banked, hb, hp, md5s[banked]))
if tr_ok and pb_ok:
    print("  tracked twins  the runner + maker + ship: banked == tracked"
          " byte-identical; the four prior-leg probe/proof tools: banked"
          " == the r424 bank's own copies == the pins (cross-bank"
          " identity) OK")
clo_ok = True
for name in ("r262_w14_restore.sh", "r425_w14_restore_selftest.sh",
             "r425_w14_bootgap_census.py"):
    h = hashlib.md5((D / "closeout_tools" / name).read_bytes()).hexdigest()
    ht = hashlib.md5(
        (D.parents[1] / "tools" / "ar" / name).read_bytes()).hexdigest()
    if h == md5s.get(name) and h == ht:
        good()
    else:
        clo_ok = False
        die("closeout tool {} banked={} pin={} tracked={}"
            .format(name, h, md5s.get(name), ht))
if clo_ok:
    print("  closeout trio  the restore + its selftest + the bootgap"
          " census: banked == pin == tracked OK")
gs_a = hashlib.md5((asr / "r425_gate_selftest.py").read_bytes()).hexdigest()
gs_t = hashlib.md5(
    (D.parents[1] / "tools" / "ar" / "r425_gate_selftest.py").read_bytes()
).hexdigest()
if gs_a == md5s["r425_gate_selftest.py"]:
    good()
    print("  gate selftest  as-run {} == pin (banked); tracked {} =="
          " the POST-LEG B-PIN RE-DERIVATION over the enlarged corpus"
          " (the tool commit carries it -- the divergence RECORDED,"
          " never failed; the selftest ran GREEN post-pin:"
          " R425_GATES_OK A 49 + B 16 + C 28 + D 19 + E 71 + F 13"
          " + G 18) OK".format(gs_a, gs_t))
else:
    die("gate selftest as-run {} vs pin {}".format(gs_a,
                                                   md5s["r425_gate_selftest.py"]))

# ---- THE CENSUS-EXHAUSTIVE IDENTITIES (the cross-census compounds)
id_ok = (int(fm["clean"]) + int(fm["concurrent_writer"]) == int(fm["fm2"])
         == int(fm["seam"]) == int(fm["nz"])
         and int(fm["fm3"]) == int(fm["clean3"]) == int(fm["nz3"])
         and int(fm["nullblk"]) == 0 and int(fm["nullblk3"]) == 0
         and int(rtc["hit"]) == int(rtc["rows"])
         and int(rtc["zero_hit"]) == 0 and int(rtc["miss"]) == 0
         and int(rtc["distinct_miss"]) == 0 and int(rtc["off_miss"]) == 0
         and int(rtc["zero_stored"]) == 0
         and int(rtc["store"].split("_of_")[0]) == int(fm["fm2"])
         and int(rtc["load"].split("_of_")[0]) == int(fm["fm3"]))
if id_ok:
    good()
    print("  identities     fm2 clean+concurrent == fm2 == seam == nz;"
          " fm3 == clean3 == nz3; null-blocks 0/0; rt hit == rows"
          " (non-vacuous), zero-hit/miss/distinct/off-miss 0, rt_store"
          " == fm2, rt_load == fm3 OK")
else:
    die("census-exhaustive identities")
oom_f = (RIG / "oom_scan.txt").read_bytes()
kf_f = (RIG / "kernel_faults.txt").read_bytes()
m = re.search(r"(?m)^oom_lines=(\d+)", markers)
m2 = re.search(r"(?m)^kernel_fault_lines=(\d+)", markers)
if (oom_f == b"" and kf_f == b"" and m and m.group(1) == "0"
        and m2 and m2.group(1) == "0"):
    good()
    print("  hygiene        oom_lines=0 kernel_fault_lines=0 (both scan"
          " files banked EMPTY, the censuses honest) OK")
else:
    die("hygiene scans: {} {}".format(len(oom_f), len(kf_f)))
cr_line = re.search(r"(?m)^cellC_record: (.*)$", markers).group(1)
cr = dict(kv.split("=", 1) for kv in cr_line.split() if "=" in kv)
cr_ok = (cr["fm2"] == "{}clean+{}concurrent/{}".format(
             fm["fm2"], fm["concurrent_writer"], fm["fm2"])
         and cr["fm3"] == "{}/{}".format(fm["fm3"], fm["fm3"])
         and cr["nullblk2"] == fm["nullblk"] and cr["nullblk3"] == fm["nullblk3"]
         and cr["fmwrap"] == fmwrap["instance"]
         and cr["loads_c"] == "2"
         and cr["churn_cum_c"] == str(cum_last)
         and cr["rt_store"] == "{}_rt_load={}_rt_hit={}_rt_miss={}".format(
             rtc["store"].split("_of_")[0], rtc["load"].split("_of_")[0],
             rtc["hit"], rtc["miss"])
         and cr["_rt_zhit"] == rtc["zero_hit"]
         and cr["zero_stored"] == rtc["zero_stored"]
         and cr["rt_lineage"] == la["lineage"])
if cr_ok:
    good()
    print("  cellC_record   rebuilt from the census dicts, byte-equal"
          " term for term OK")
else:
    die("cellC_record rebuild: {}".format(cr))

print("RECOUNT_OK terms={:d} fails={:d}".format(ok, len(fails)))
sys.exit(1 if fails else 0)
