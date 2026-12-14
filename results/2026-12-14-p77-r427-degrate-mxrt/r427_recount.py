# r427_recount.py -- THE BANK-TIME TWO-READER RECOUNT, the driver (the r397
# law: derived, never retyped; the two-reader law: grep -c counts LINES,
# occurrences count every match). Every census term of the banked
# markers.txt is re-derived from the bank's own bytes with the AS-RUN
# runner's own patterns and embedded readers -- extracted from the banked
# as_run copy, whose md5 is pinned THREE ways (the rig's close-out record,
# the tracked tree, the ship tool's own pin) -- and asserted against the
# census echo. The sections live in five sibling modules (the small-files
# law): r427_recount_cells (the cell C census -- cell F RETIRED in the r426
# bank -- + the four python3 -c embedded readers), r427_recount_battery (the
# v2 oracle reader re-executed VERBATIM + the independent re-grade + the
# isolation arm + the contract ladder), r427_recount_chunk (the chunk reader
# re-executed VERBATIM, the T==N law, the P1WINDOW decode-boundary
# decomposition, the W14 close-out, the gate census), r427_recount_mx (the
# mx registry census re-executed VERBATIM + its twins), r427_recount_attempt1
# (the attempt-1 as-run record: the launch-chain RED, its pins, its bytes).
#   Reader A: REAL GREP -c with the pattern bytes fed through a PATTERN
#     FILE (grep -f) -- byte-exact, no argv element for the pattern at all
#     (the r423 recount's proven trap pair: a python re.compile of a BRE is
#     a DIFFERENT language -- BRE parens are literal -- and a short
#     unquoted argv element reaches MSYS grep.exe mangled).
#   Reader B: the python occurrence count over the BRE-translated pattern
#     (parens escaped; char classes identical in both; re.M so a ^ anchor
#     is per-line, as grep reads it) -- and, where a term has arithmetic,
#     an independent re-derivation of the arithmetic.
#   THE EMBEDDED READERS (the runner's own bytes): the python3 -c readers
#     (mtp_class, rep_guard, contract_class, the rt_lineage reader) run
#     with THEIR OWN -c body over the banked inputs; the heredoc readers
#     (oracle_read, chunk_read, mx_census_all) run with their own body on
#     STDIN -- the
#     same python3 - argv form the runner used. Each must reproduce its
#     banked line BYTE-IDENTICALLY.
#   THE RIG-PATH REMAP: the manifests carry the runner's own rig-absolute
#     record paths. A verbatim re-execution reads a REBUILT manifest whose
#     every row equals the banked row with exactly ONE prefix substituted
#     (the bank's leg/ dir) -- asserted row by row, never a retype.
#   grep -c exits 1 on zero matches (the law): rc 1 + "0" is a valid zero,
#   rc>1 is a tool death.
import hashlib
import os
import pathlib
import re
import subprocess
import sys
import tempfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
D = pathlib.Path(__file__).resolve().parent                 # the BANK ROOT
LEG = D / "leg" / "releg"                                 # the re-leg's pull
A1 = D / "leg" / "attempt1"                                # the attempt-1 record
sys.path.insert(0, str(D))

RUNNER_BANK = D / "as_run" / "r427_degrate_mxrt_p74t.sh"
RIGMD5 = D / "as_run" / "rig_md5_at_closeout.txt"
REPO = D.parents[1]
# the rig's close-out record names each file as the ship tool scp'd it
TRACKED = {
    "r427_degrate_mxrt_p74t.sh": REPO / "tools" / "ar" / "r427_degrate_mxrt_p74t.sh",
    "r424/r424_rt_probe_det.py": REPO / "tools" / "ar" / "r424_overlays" / "r424_rt_probe_det.py",
    "r424/r416_probe_det.py": REPO / "tools" / "ar" / "r416_overlays" / "r416_probe_det.py",
    "r424/r420_probeproof_p74s.py": REPO / "tools" / "ar" / "r420_probeproof_p74s.py",
    "r424/r424_rtproof.py": REPO / "tools" / "ar" / "r424_rtproof.py",
    "r427/r427_mxrt_probe_det.py": REPO / "tools" / "ar" / "r427_overlays" / "r427_mxrt_probe_det.py",
    "r427/r427_mxproof.py": REPO / "tools" / "ar" / "r427_mxproof.py",
    "r262_w14_restore.sh": REPO / "tools" / "ar" / "r262_w14_restore.sh",
}
SHIP = REPO / "tools" / "ar" / "r427_ship_degrate.sh"
GREP = r"C:\Program Files\Git\usr\bin\grep.exe"
AWK = r"C:\Program Files\Git\usr\bin\awk.exe"
RIG_PREFIX = "/root/build/p77_r427_degrate_mxrt/"
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")

fails = []
ok = 0


def die(msg):
    fails.append(msg)
    print("RECOUNT_FAIL " + msg)


def good():
    global ok
    ok += 1


def md5f(path):
    return hashlib.md5(pathlib.Path(path).read_bytes()).hexdigest()


def rd(path):
    return pathlib.Path(path).read_text(encoding="utf-8", errors="replace")


def raw(path):
    """the BYTES decoded, NO newline translation: the serve logs carry bare
    CR bytes (progress bars) that universal-newline reading would turn into
    extra lines -- every line-number twin must count lines as wc -l does."""
    return pathlib.Path(path).read_bytes().decode("utf-8", "replace")


def nlines(path):
    """the line count as wc -l reads it (the number of LF bytes)."""
    return len(raw(path).split("\n")) - 1


# ---- provenance: the recount reads the AS-RUN bytes, pinned three ways
print("== r427 bank two-reader recount (patterns and embedded readers")
print("   extracted from the AS-RUN runner bytes; reader A = real grep")
print("   -c over the verbatim pattern bytes, reader B = independent")
print("   re-derivation; the embedded readers run verbatim)")
prov_bad = []
for ln in rd(RIGMD5).splitlines():
    w = ln.split()
    if len(w) != 2:
        continue
    pin, name = w
    bank_path = D / "as_run" / name.split("/")[-1]
    if name == "r262_w14_restore.sh":
        bank_path = D / "as_run" / "r262_w14_restore.asrun.sh"
    bank_md5 = md5f(bank_path) if bank_path.exists() else "MISSING"
    tr_md5 = md5f(TRACKED[name]) if TRACKED[name].exists() else "MISSING"
    same3 = (pin == bank_md5 == tr_md5)
    if same3:
        good()
    else:
        prov_bad.append(name)
    print("  {:<34} rig={} bank={} tracked={} {}".format(
        name, pin[:8], bank_md5[:8], tr_md5[:8], "OK" if same3 else "DRIFT"))
if prov_bad:
    die("provenance drift: " + ",".join(prov_bad))
else:
    print("  provenance     EIGHT files: the rig close-out record == the bank"
          " as_run copy == the tracked tree, OK")
# the runner's own pin in the ship tool (the md5 the scp verified)
ship_pin = re.search(r"^RUNNER_MD5=([0-9a-f]{32})", rd(SHIP), re.M)
runner_md5 = md5f(RUNNER_BANK)
if ship_pin and ship_pin.group(1) == runner_md5:
    good()
    print("  ship pin       RUNNER_MD5 {} == the as-run runner, OK".format(runner_md5))
else:
    die("ship pin runner: ship={} as-run={}".format(
        ship_pin.group(1) if ship_pin else None, runner_md5))

runner = rd(RUNNER_BANK)
markers = rd(LEG / "markers.txt")
leglog = rd(LEG / "leg.log")


# ---- the pattern extraction (never retyped)
pat = {}


def grab(name, regex):
    m = re.search(regex, runner)
    if not m:
        die("runner pattern not found: " + name)
        return None
    val = m.group(1) if m.group(1) is not None else m.group(2)
    pat[name] = val
    return val


# a double-quoted bash word: backslash escapes consumed in PAIRS (a pattern
# may hold \[ \] and a literal single quote inside the double quotes)
QD = r'"((?:[^"\\]|\\.)*)"'


def grab_gcount(name):
    # TWO call-site quote forms: the double-quoted BRE and the r426
    # single-quoted needles (F_LMC / F_MX / F_STORED / F_LOADEV)
    return grab(name, re.escape(name) + r"=\$\(gcount (?:" + QD + r"|'([^']*)')\)")


def grab_local(name, fname):
    return grab(name, re.escape(name) + r"=\$\(grep -c " + QD + r' "\$D/' + re.escape(fname) + r'"')


def grab_grep_e(dest):
    """the `docker exec ... grep -E "<ERE>" /root/serve_full.log > "$D/<dest>"`
    extraction copies: returns the ERE bytes (r421_lines / _F / boot)."""
    m = re.search(r'grep -E "([^"]+)" /root/serve_full\.log > "\$D/'
                  + re.escape(dest) + r'"', runner)
    return m.group(1) if m else None


def grab_heredoc(fn_name):
    """a heredoc python reader, extracted verbatim: the function head, then
    its own `python3 - <argv> <<'PYEOF'` line (the argv varies: "$@" for the
    stdin-fed readers, explicit paths for the mx census), the body up to the
    PYEOF terminator (excluded). The slice-head carry law: the extraction
    starts at the FUNCTION head -- never at the runner's first heredoc."""
    i = runner.index(fn_name + "() {")
    m = re.search(r"python3 - [^\n]*<<'PYEOF'\n", runner[i:])
    s = i + m.end()
    e = runner.index("\nPYEOF\n", s)
    return runner[s:e]


def grab_c(fn_name, head, end):
    """a python3 -c reader inside a bash FUNCTION: the body from its first
    line (the head marker, excluded) to its argv end marker (excluded)."""
    i = runner.index(fn_name + "() {")
    s = runner.index(head, i) + len(head)
    e = runner.index(end, s)
    return runner[s:e]


def _pfile(pattern):
    fd, pfile = tempfile.mkstemp(prefix="r427pat_", suffix=".txt")
    with os.fdopen(fd, "wb") as h:
        h.write(pattern.encode("utf-8"))
    return pfile


def grep_count(path, pattern):
    """Reader A: the census's own reader, the pattern bytes through a
    pattern FILE (grep -f) -- byte-exact, immune to the argv mangling
    class. No trailing newline (an empty last pattern matches all)."""
    pfile = _pfile(pattern)
    try:
        r = subprocess.run([GREP, "-c", "-f", pfile, "--", str(path)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
    finally:
        os.unlink(pfile)
    if r.returncode not in (0, 1):
        die("grep rc={:d} pat={}".format(r.returncode, pattern[:50]))
        return -1
    v = (r.stdout or "").strip()
    return int(v.splitlines()[0]) if v else 0


def grep_bytes(args, path):
    """a real grep over a corpus with ARBITRARY flags, the pattern through a
    pattern file -- the extraction-copy checks (grep -E over a serve log):
    the raw matched LINES as bytes, exactly what the runner's redirect
    banked."""
    pfile = _pfile(args["pat"])
    try:
        r = subprocess.run([GREP] + args.get("flags", []) + ["-f", pfile, "--", str(path)],
                           capture_output=True)
    finally:
        os.unlink(pfile)
    if r.returncode not in (0, 1):
        die("grep rc={:d} flags={} pat={}".format(r.returncode, args.get("flags"), args["pat"][:40]))
        return b""
    return r.stdout


def occ_count(text, pattern):
    """Reader B: python occurrences over the BRE-translated pattern
    (BRE parens are literal; \\[ \\] char classes identical in both; re.M
    so ^ anchors per line, as grep reads it)."""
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


def run_py(body, args, rcs=(0,)):
    """execute an embedded python3 -c reader VERBATIM (its own -c body).
    rcs carries the reader's OWN exit protocol: a contract reader ends in
    sys.exit(0 if ok else 1) -- rc 1 with its verdict line on stdout is
    its verdict, not a death (a real crash carries stderr)."""
    r = subprocess.run([sys.executable, "-c", body] + [str(a) for a in args],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=ENV)
    if r.returncode not in rcs:
        die("embedded reader rc={:d}: {}".format(r.returncode, (r.stderr or "")[:300]))
    return r.returncode, r.stdout, r.stderr


def run_stdin(body, args, rcs=(0,), cwd=None):
    """execute an embedded heredoc reader VERBATIM: its body on STDIN, the
    same `python3 - <argv>` form the runner used. cwd: a reader that parses
    its argv on ':' (chunk_read) cannot take an absolute Windows path (the
    drive colon splits it) -- it runs over bank-RELATIVE paths with the cwd
    at the bank root."""
    r = subprocess.run([sys.executable, "-"] + [str(a) for a in args], input=body.encode("utf-8"),
                       capture_output=True, env=ENV, cwd=cwd)
    out = r.stdout.decode("utf-8", errors="replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", errors="replace").replace("\r\n", "\n")
    if r.returncode not in rcs:
        die("embedded heredoc reader rc={:d}: {}".format(r.returncode, err[:300]))
    return r.returncode, out, err


def run_awk(prog, k, p, path):
    """the rt_sum awk program VERBATIM (extracted from the runner) through
    the MSYS awk, a WINDOWS path for the file argument (an MSYS program
    converts a POSIX-looking argv element -- never a C:\\ path)."""
    r = subprocess.run([AWK, "-v", "k=" + k, "-v", "p=" + p, prog, str(path)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        die("awk rc={:d}: {}".format(r.returncode, (r.stderr or "")[:200]))
        return -1
    v = (r.stdout or "").strip()
    return int(v.splitlines()[-1]) if v else 0


def census(name):
    """the k=v terms of a markers census line. The trailing "(...)" prose
    note is NEVER a census term -- a note can restate a key and the dict's
    last-wins would clobber the real term with the note's own "value)"
    spelling (THE CENSUS-NOTE LAW): only the term span before the note."""
    m = re.search(re.escape(name) + " (.*)", markers)
    if not m:
        die("markers census line not found: " + name)
        return {}
    return dict(kv.split("=", 1) for kv in m.group(1).split(" (")[0].split() if "=" in kv)


def mline(prefix):
    m = re.search(re.escape(prefix) + ".*", markers, re.M)
    if not m:
        die("markers line not found: " + prefix)
        return ""
    return m.group(0)


def kval(prefix, key):
    """ONE key=value term off a markers line (the colon / free-word forms
    census() cannot read: warm_trigger, churn_completion_tokens:, ...)"""
    ln = mline(prefix)
    m = re.search(r"(?<![A-Za-z0-9_])" + re.escape(key) + r"=(-?[A-Za-z0-9_.]+)", ln)
    return m.group(1) if m else None


def remap(rig_path):
    """a manifest row's rig-absolute record path -> the bank's leg/ copy.
    Exactly ONE prefix substitution; anything else is not a bank row."""
    if not rig_path.startswith(RIG_PREFIX):
        return None
    return LEG / rig_path[len(RIG_PREFIX):]


def term(name, key, cens, corpus_a, corpus_b, text_b):
    """one census term through both readers: Reader A = real grep -c over
    the primary corpus (+ the filtered copy when the census had one);
    Reader B = the python occurrence count. The census echo must equal
    Reader A; the filtered copy must equal the primary count."""
    a = grep_count(corpus_a, pat[name])
    b = occ_count(text_b, pat[name])
    fa = grep_count(corpus_b, pat[name]) if corpus_b else None
    want = cens[key]
    tg = str(a) == want and (fa is None or fa == a)
    if tg:
        good()
    else:
        die("{} census={} grepA={:d} grepB_corpus={} occB={:d}".format(name, want, a, fa, b))
    print("  {:<14} census={:<4} grepA={:<4d} occB={:<4d} {}{}".format(
        name, want, a, b, "filtA={:d} ".format(fa) if fa is not None else "", "OK" if tg else "DRIFT"))
    return tg


def check(cond, label, detail=""):
    """a derived term: one line, one tally."""
    if cond:
        good()
        print("  {:<44} OK{}".format(label, (" " + detail) if detail else ""))
    else:
        die("{} {}".format(label, detail))
        print("  {:<44} DRIFT {}".format(label, detail))
    return cond


# ---- the sections
import r427_recount_battery  # noqa: E402  (after the helper definitions)
import r427_recount_cells  # noqa: E402
import r427_recount_chunk  # noqa: E402
import r427_recount_mx  # noqa: E402
import r427_recount_attempt1  # noqa: E402

H = dict(D=D, LEG=LEG, A1=A1, REPO=REPO, runner=runner, markers=markers, leglog=leglog, pat=pat,
         RUNNER_BANK=RUNNER_BANK,
         grab_gcount=grab_gcount, grab_local=grab_local, grab_grep_e=grab_grep_e,
         grab_heredoc=grab_heredoc, grab_c=grab_c, grep_count=grep_count,
         grep_bytes=grep_bytes, occ_count=occ_count, fldi=fldi, run_py=run_py,
         run_stdin=run_stdin, run_awk=run_awk, census=census, mline=mline,
         kval=kval, remap=remap, term=term, check=check, die=die, good=good,
         rd=rd, raw=raw, nlines=nlines, md5f=md5f, RIG_PREFIX=RIG_PREFIX)

r427_recount_cells.run(H)
r427_recount_battery.run(H)
r427_recount_chunk.run(H)
r427_recount_mx.run(H)
r427_recount_attempt1.run(H)

print("== the tally: terms={} fails={}".format(ok, len(fails)))
for f in fails:
    print("   FAIL " + f)
if fails:
    print("RECOUNT_FAIL terms={} fails={}".format(ok, len(fails)))
    sys.exit(1)
print("RECOUNT_OK terms={} fails=0".format(ok))
