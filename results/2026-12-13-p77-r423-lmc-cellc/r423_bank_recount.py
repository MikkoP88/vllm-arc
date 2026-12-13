# r423_bank_recount.py -- the BANK-TIME TWO-READER RECOUNT (the r397 law:
# derived, never retyped; the two-reader law: grep -c counts LINES,
# occurrences count every match). Re-derives every census term of the
# banked markers.txt from the bank's own bytes with the runner's own
# patterns (extracted from the DERIVED runner, the same subject the
# gate self-test certified) and asserts the census echo.
#   Reader A: REAL GREP -c with the pattern bytes fed through a PATTERN
#     FILE (grep -f) -- byte-exact, no argv element for the pattern at
#     all. The argv path is a proven trap both ways: the first draft's
#     python re.compile of a BRE is a DIFFERENT language (BRE parens
#     are literal; it drifted FMREG_OK/R421_WALK on the literal parens
#     and crashed on R421_HM_OK's unbalanced one), and the second
#     draft's subprocess argv lost the backslashes of every SHORT
#     pattern (unquoted argv elements reach MSYS grep.exe mangled:
#     \[fm2\] -> [fm2] -> a char class counting 2108 lines; only the
#     space-bearing patterns survived -- subprocess quotes those).
#     The pattern file carries the bytes verbatim (no trailing
#     newline -- an empty last pattern matches every line).
#   Reader B: the python occurrence count over the BRE-translated
#     pattern (parens escaped; char classes and .* identical in both;
#     re.M so a ^ anchor is per-line, as grep reads it -- the second
#     draft's occB missed the EngineCore ^-anchor line for exactly
#     this reason).
#   Second corpus: the FM census counts ran over the container's live
#     /root/serve_full.log via gcount; the bank copies are
#     serveC_final.log (the full log) + fm_capture_lines.txt (the
#     "[fm" extraction) -- both must agree with the census; any
#     post-census drift shows as a delta and is REPORTED, never
#     silently re-pinned. grep -c exits 1 on zero matches (the law):
#     rc 1 + "0" is a valid zero, rc>1 is a tool death.
import os
import pathlib
import re
import subprocess
import sys
import tempfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
D = pathlib.Path(__file__).resolve().parent
RIG = D / "rig_logs"
RUNNER = D.parent.parent / "tools" / "ar" / "r423_lmc_cellc_p74t.sh"
GREP = r"C:\Program Files\Git\usr\bin\grep.exe"

fails = []


def die(msg):
    fails.append(msg)
    print("RECOUNT_FAIL " + msg)


# ---- the patterns, EXTRACTED from the derived runner (never retyped)
runner = RUNNER.read_text(encoding="utf-8")
pat = {}


def grab(name, rx=None):
    m = re.search(re.escape(name) + r'=\$\(gcount "([^"]+)"\)', runner)
    if not m:
        die("runner pattern not found: " + name)
        return None
    pat[name] = m.group(1)
    return m.group(1)


for n in ("FMW", "FMSI", "FSM_UNUSED", "FMSP", "FMSPF",
          "FM2_TOT", "FM2_SEAM", "FM2_CLN", "FM2_N3B", "FM2_NZN",
          "FM2_NULL", "FM3_TOT", "FM3_CLN", "FM3_NZN", "FM3_NULL",
          "FMCAPN", "FMSKIPN", "FMRTN", "FMREG_TOT", "FMREG_OK",
          "FMREG_FAILN", "UNREG_C", "UNREGV_C", "R421_HOOK",
          "R421_WRAP", "R421_WALK_TOT", "R421_WALK", "R421_WALK_EC",
          "R421_SRCFALL", "R421_HM_OK", "R421_HM_BAD", "R421_IDX11",
          "R421_IDX22", "R421_RAISE", "R421_HKFAIL", "R421_ATTRFAIL"):
    if n != "FSM_UNUSED":
        grab(n)

# the boot-census block greps r421_boot_lines.txt directly (plain grep -c)
boot_pat = {}
for n in ("R421_BWALK", "R421_BWRAP", "R421_BHOOK", "R421_BHFAIL",
          "R421_BHBAD"):
    m = re.search(re.escape(n) + r'=\$\(grep -c "([^"]+)" '
                  r'"\$D/r421_boot_lines\.txt"', runner)
    if not m:
        die("runner boot pattern not found: " + n)
    else:
        boot_pat[n] = m.group(1)

serve = (RIG / "serveC_final.log").read_text(encoding="utf-8",
                                            errors="replace")
fmc = (RIG / "fm_capture_lines.txt").read_text(encoding="utf-8",
                                              errors="replace")
boot = (RIG / "r421_boot_lines.txt").read_text(encoding="utf-8",
                                              errors="replace")
r421l = (RIG / "r421_lines.txt").read_text(encoding="utf-8",
                                           errors="replace")
serve_p = str(RIG / "serveC_final.log")
fmc_p = str(RIG / "fm_capture_lines.txt")
boot_p = str(RIG / "r421_boot_lines.txt")
r421l_p = str(RIG / "r421_lines.txt")


def grep_count(path, pattern):
    """Reader A: the census's own reader, the pattern bytes through a
    pattern FILE (grep -f) -- byte-exact, immune to the argv mangling
    class. No trailing newline (an empty last pattern matches all)."""
    fd, pfile = tempfile.mkstemp(prefix="r423pat_", suffix=".txt")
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


# ---- the census echoes to assert against (parsed from markers.txt)
markers = (RIG / "markers.txt").read_text(encoding="utf-8")


def census(name):
    m = re.search(re.escape(name) + " (.*)", markers)
    return dict(kv.split("=", 1) for kv in m.group(1).split() if "=" in kv)


fm = census("fm_census")
fmreg = census("fmreg_census")
unreg = census("unreg_census")
fmwrap = census("fmwrap_seat")
r421 = census("r421_census")
r421b = census("r421_boot_census")

ok = 0
print("== r423 bank two-reader recount (patterns extracted from the")
print("   derived runner; reader A = real grep -c over the verbatim")
print("   pattern bytes, reader B = python occurrences)")
print("   serveC_final.log {:d} lines / fm_capture_lines.txt {:d} lines"
      .format(len(serve.split("\n")) - 1, len(fmc.split("\n")) - 1))


def term(name, key, cens, corpus_a, corpus_b, text_b):
    global ok
    a = grep_count(corpus_a, pat[name])
    b = occ_count(text_b, pat[name])
    fa = grep_count(corpus_b, pat[name]) if corpus_b else None
    want = cens[key]
    good = str(a) == want and (fa is None or fa == a)
    if good:
        ok += 1
    else:
        die("{} census={} grepA={:d} grepB_corpus={} occB={:d}"
            .format(name, want, a, fa, b))
    print("  {:<14} census={:<4} grepA={:<4d} occB={:<4d} {}{}"
          .format(name, want, a, b,
                  "grepB={:d} ".format(fa) if fa is not None else "",
                  "OK" if good else "DRIFT"))
    return good


print("  -- the FM census (serveC_final.log + the fm_capture copy)")
for name, key in (("FM2_TOT", "fm2"), ("FM2_SEAM", "seam"),
                  ("FM2_CLN", "clean"), ("FM2_N3B", "concurrent_writer"),
                  ("FM2_NZN", "nz"), ("FM2_NULL", "nullblk"),
                  ("FM3_TOT", "fm3"), ("FM3_CLN", "clean3"),
                  ("FM3_NZN", "nz3"), ("FM3_NULL", "nullblk3"),
                  ("FMCAPN", "fmcap"), ("FMSKIPN", "fmskip"),
                  ("FMRTN", "fmroute"), ("FMW", None)):
    if name == "FMW":
        continue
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
    good = str(a) == want and fb == a
    if good:
        ok += 1
    else:
        die("{} census={} serveA={:d} filteredA={:d}"
            .format(name, want, a, fb))
    print("  {:<14} census={:<4} grepA={:<4d} occB={:<4d} filtA={:<3d} {}"
          .format(name, want, a, b, fb, "OK" if good else "DRIFT"))

print("  -- the r421 BOOT census (over r421_boot_lines.txt)")
for name, key in (("R421_BWALK", "walk_handoff"), ("R421_BWRAP", "wrap"),
                  ("R421_BHOOK", "hook_ok"),
                  ("R421_BHFAIL", "hook_failed"),
                  ("R421_BHBAD", "hybrid_prefix")):
    want = r421b[key]
    a = grep_count(boot_p, boot_pat[name])
    b = occ_count(boot, boot_pat[name])
    good = str(a) == want
    if good:
        ok += 1
    else:
        die("{} census={} bootA={:d}".format(name, want, a))
    print("  {:<14} census={:<4} grepA={:<4d} occB={:<4d} {}"
          .format(name, want, a, b, "OK" if good else "DRIFT"))

# the fm_captures member count + the byte census of the capture file
fcap = re.search(r"fm_captures=(\d+)", markers).group(1)
n_fmc = len([ln for ln in fmc.split("\n") if ln.strip()])
good = str(n_fmc) == fcap
print("  fm_captures   census={:<4} file_lines={:d} {}"
      .format(fcap, n_fmc, "OK" if good else "DRIFT"))
if not good:
    die("fm_captures census={} file={:d}".format(fcap, n_fmc))
else:
    ok += 1

# the census-exhaustive identities the gates depend on, from the bytes
if int(fm["clean"]) + int(fm["concurrent_writer"]) != int(fm["fm2"]):
    die("fm2 census not exhaustive")
else:
    ok += 1
if (int(fm["fm2"]) != int(fm["seam"]) or int(fm["seam"]) != int(fm["nz"])
        or int(fm["nullblk"]) != 0 or int(fm["nullblk3"]) != 0):
    die("fm null/nz identities broken")
else:
    ok += 1

print("RECOUNT_OK terms={:d} fails={:d}".format(ok, len(fails)))
sys.exit(1 if fails else 0)
