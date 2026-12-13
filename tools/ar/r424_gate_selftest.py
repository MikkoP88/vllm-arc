#!/usr/bin/env python3
"""r424_gate_selftest.py -- THE SELF-TEST of the r424 runner's NEW gate
surfaces (tools/ar/r424_lmc_cellc_p74t.sh, derived by
tools/ar/r424_make_runner.py from the banked r423 as-run).

A gate is worth what its refusals are worth. Every arm below re-creates
the defect class its gate was born from -- on the DERIVED runner's own
extracted bytes, in REAL bash (the MSYS bash proven by its own
--version, never the WSL shim) and REAL python (the extracted reader
bodies), never against this tool's own model of bash or grep:

  A  THE RT PATTERNS vs THE OVERLAY'S OWN LINE FORMS: the round-trip
     census patterns ([r424rt] store / load / skip / RT-FAIL / empty)
     are EXTRACTED from the derived runner and grepped (through the
     proven bash) against exemplar lines whose field order is checked
     against the emitted overlay's own f-string templates (the two
     derived files stay coupled: a drifted line form dies here); the
     worker-prefix law and the drain's regex-vs-awk equality hold
  B  THE REPETITION GUARD + THE CLASSIFIER: BOTH readers (the cell's
     own classifier + the independent rep_guard) EXTRACTED from the
     runner and run over the REAL bank bytes -- the r423 record (the
     blind spot: p2 the uniform repetition string the byte bands
     alone read coherent) now classifies REPETITION with the contract
     BROKEN, the r420 p2-SALAD stays the classifier's SALAD and is
     NOT a repetition (the guard's own scope); the synthetic GREEN
     pair holds the contract; and THE CALIBRATION CENSUS over every
     banked *_FULL record: exactly ONE repetition body (the r423 p2,
     its md5 == the bank file's own bytes), every other body clean
     with wide margins -- the bands are not tight against the corpus
  C  THE RT CENSUS + LINEAGE READER: the extracted census (rt_sum /
     RTCOUNT / RTMISS) runs in real bash over synthetic serve logs --
     green over the full-form corpus, and each defect class (skip /
     RT-FAIL / empty / uncounted / store-mismatch / miss / off_miss /
     vacuous / rows-drift) trips exactly its FAIL arm; the extracted
     lineage reader runs over synthetic window fixtures -- IDENTITY /
     FOREIGN / VACUOUS / UNREADABLE (sig / wbad / seq_bad / missing
     bound / form drift / no loads), the reverse-token pid law (the
     line's OWN pid= tag, never the worker prefix), and the
     RTC:RTLG case never green over a broken census
  D  THE ARMED-WINDOW BOUNDARY + THE MTP-BEHIND-THE-GUARD CASES: the
     extracted rt_boundary() under a stubbed docker (the drain polls
     the store count until it holds still, the arm file carries
     arm+drain, the uniq -c bound form) -- lo arms, hi disarms, a
     flowing counter refuses; the extracted MTP case discriminates
     OK / REP-INFLATED / GUARD-UNREADABLE / collapse-PERSISTED /
     thin-windows; the extracted r424_hypotheses ledger derives
     slot_plan / round_trip / mtp_acceptance / identity_contract from
     the counts -- FIXED+IDENTITY only over the green inputs
  E  THE STRICT-MODE STATIC SCAN: every NEW shell name the runner
     reads is ASSIGNED before its first read (the r394i
     unbound-variable death class)
  F  THE WIRING: the runner + the ship + the rt overlay + the r416
     control + the vehicle proof + the rt proof + the three
     derivation diffs at their pinned md5s; bash -n green on the
     runner + the ship; every file pin inside the SHIP equals the
     EMITTED bytes' computed md5 (parse-vs-compute, never a retyped
     pin); the overlay derivation diff is a PURE INSERTION (zero
     minus body lines); the proof's indented check-site count == its
     printed checks=33; the bracket-class liveness name; the
     image-agnostic law; the verdict marker

usage: python tools/ar/r424_gate_selftest.py    -> prints R424_GATES_OK
"""

import hashlib
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RUNNER = os.path.join(HERE, "r424_lmc_cellc_p74t.sh")
SHIP = os.path.join(HERE, "r424_ship_cellc.sh")
OVERLAY = os.path.join(HERE, "r424_overlays", "r424_rt_probe_det.py")
R416 = os.path.join(HERE, "r416_overlays", "r416_probe_det.py")
PROOF = os.path.join(HERE, "r420_probeproof_p74s.py")
RTPROOF = os.path.join(HERE, "r424_rtproof.py")
GEN = os.path.join(HERE, "r424_make_runner.py")
DIFF_RUNNER = os.path.join(HERE, "r424_overlays",
                           "DERIVATION-r424_lmc_cellc_p74t.sh.diff")
DIFF_OVERLAY = os.path.join(HERE, "r424_overlays",
                            "DERIVATION-r424_rt_probe_det.py.diff")
DIFF_SHIP = os.path.join(HERE, "r424_overlays",
                         "DERIVATION-r424_ship_cellc.sh.diff")
# the REAL bank bytes (tracked, force-added): the exemplar corpus -- the
# banks are part of the tree, a moved corpus dies loudly below
BANK423 = os.path.join(ROOT, "results", "2026-12-13-p77-r423-lmc-cellc")
BANK420 = os.path.join(ROOT, "results", "2026-12-12-p77-r420-lmc-cellc")
P1_423 = os.path.join(BANK423, "rig_logs", "cellC_churn_pass1.out")
P2_423 = os.path.join(BANK423, "rig_logs", "cellC_churn_pass2.out")
MK423 = os.path.join(BANK423, "rig_logs", "markers.txt")
P1_420 = os.path.join(BANK420, "cellC_churn_pass1.out")
P2_420 = os.path.join(BANK420, "cellC_churn_pass2.out")
MK420 = os.path.join(BANK420, "markers.txt")

RUNNER_MD5 = "9e0de289d5d43570b4fb8e0d9adb1ba0"
SHIP_MD5 = "4b7edccccf62466ccaba2aa22175f42e"
OVERLAY_MD5 = "7efb846eb1563d9e356d0db29e038f2d"
R416_MD5 = "eb7a54157215e5c90bc9b72cd5237bbe"
PROOF_MD5 = "c79136a8be650be7059fea1a45be73da"
RTPROOF_MD5 = "069a8539e39e6b353e17b43b3386c3db"
DIFF_RUNNER_MD5 = "b6d21a0ee9a6a9902db4a8ed29304820"
DIFF_OVERLAY_MD5 = "99860065c2ec5b7948f95f0a4c140d9d"
DIFF_SHIP_MD5 = "4b347e1dfc46d2c45b383655c1ec2962"

# the calibration census pins (derived over every banked *_FULL record
# in results/**/*.out at authoring time: 151 raw records / 23 banks;
# the r423 p2 body the ONLY repetition body, emitted-code dom 0.9883 /
# zr 0.0369 over its 515-byte repr form; every other body dom <=
# 0.0729 / zr >= 0.1706 -- the margins below hold the bands away from
# the whole historical corpus)
CAL_MIN_RECORDS = 151
CAL_MIN_BANKS = 23
CAL_DOM_REP = (0.98, 1.00)
CAL_ZR_REP = (0.03, 0.05)
CAL_DOM_OTHER = 0.075
CAL_ZR_OTHER = 0.17

# the composed exemplar lines: filled at the overlay's own f-string
# field order (checked against the emitted template tokens below --
# the composition seam), values composed; the prefix is the bank's own
# worker form (no timestamp middle -- the r423 bank's captured lines
# carry the prefix directly on the message)
STORE_A = ("(Worker_TP0 pid=963) [r424rt] store si=8 rows=12 blk=9-10 "
           "zero=0 p1=1 dev=xpu:0 pid=963")
STORE_B = ("(Worker_TP1 pid=1075) [r424rt] store si=2 rows=12 blk=4-5 "
           "zero=0 p1=1 dev=xpu:1 pid=1075")
LOAD_A = ("(Worker_TP0 pid=963) [r424rt] load li=3 rows=12 hit=12 miss=0 "
          "mzero=0 muniq=0 off_miss=0 zhit=1 p1n=12 srcn=1 sbhit=12 "
          "smin=8 smax=11 blk=9-10 src0=8 srcblk=9 src=8.9x12 "
          "dev=xpu:0 pid=963")
SKIP_ST = ("(Worker_TP0 pid=963) [r424rt] store skip (no frozen snapshot: "
           "the freeze returned None or a non-tensor view)")
RTFAIL = "(Worker_TP1 pid=1075) [r424rt] RT-FAIL ValueError('boom')"
EMPTY = "(Worker_TP1 pid=1075) [r424rt] skip empty"
WEIRD = "(Worker_TP0 pid=963) [r424rt] weird-form"


def _die(msg):
    raise SystemExit("R424_GATES_FAIL: " + msg)


def _rd(path):
    with open(path, "rb") as fh:
        return fh.read().replace(b"\r\n", b"\n").decode("utf-8")


def _md5(path):
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def _posix(path):
    return os.path.abspath(path).replace("\\", "/")


def _msys_bash():
    """the bash of the oracle: an ABSOLUTE path, never the bare name (on
    Windows CreateProcess reaches System32's WSL shim before the PATH) --
    proven by its own --version before any snippet runs"""
    if os.name != "nt":
        return shutil.which("bash") or "/bin/bash"
    cands = []
    which = shutil.which("bash")
    if which:
        cands.append(which)
    git = shutil.which("git")
    root = git
    for _ in range(3):
        root = os.path.dirname(root) if root else None
        if root:
            cands.append(os.path.join(root, "usr", "bin", "bash.exe"))
    expath = os.environ.get("EXEPATH")
    if expath:
        cands.append(os.path.join(expath, "usr", "bin", "bash.exe"))
    for cand in cands:
        if not os.path.isfile(cand):
            continue
        proc = subprocess.run([cand, "--version"], stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=60)
        if b"GNU bash" in proc.stdout and b"msys" in proc.stdout:
            return cand
    _die("no MSYS bash for the oracle (tried {})".format(cands))


def _slice_between(text, start, end):
    i = text.index(start)
    j = text.index(end, i)
    return text[i:j]


def _py_body(runner_text, open_marker, close_marker):
    """the python body of an embedded `NAME=$(python3 -c '...' ...)`
    reader -- the EMITTED bytes, never a retyped copy"""
    i = runner_text.index(open_marker) + len(open_marker)
    j = runner_text.index(close_marker, i)
    return runner_text[i:j]


def _run_bash(bash, tmp, script, timeout=180):
    path = os.path.join(tmp, "scenario.sh")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(script)
    proc = subprocess.run([bash, "--norc", path], stdin=subprocess.DEVNULL,
                          capture_output=True, timeout=timeout,
                          cwd=tmp, env=dict(os.environ))
    return (proc.stdout + proc.stderr).decode("utf-8", "replace")


def _run_py(body, argv, timeout=120):
    proc = subprocess.run([sys.executable, "-c", body] + argv,
                          stdin=subprocess.DEVNULL, capture_output=True,
                          timeout=timeout, cwd=os.getcwd())
    return proc.returncode, (proc.stdout + proc.stderr).decode(
        "utf-8", "replace")


def _bank_line(path, needles, label):
    """the first line of a tracked bank file carrying every needle -- the
    REAL exemplar bytes, never a retyped copy (dies if the corpus moved)"""
    if not os.path.isfile(path):
        _die("bank corpus absent: {} (the {} exemplar source)".format(
            path, label))
    with open(path, "rb") as fh:
        for raw in fh:
            ln = raw.replace(b"\r\n", b"\n").decode("utf-8",
                                                    "replace").rstrip("\n")
            if all(n in ln for n in needles):
                return ln
    _die("no {} line in {} carrying {!r}".format(label, path, needles))


def _bank_full(path, tag):
    """the banked `<TAG>_FULL '<body>'` record line, verbatim (the runner's
    own grep -m1 form)"""
    return _bank_line(path, [tag + " '"], "the {} record".format(tag))


def _bank_ct2(path, label):
    """the banked churn_class line's p2_ct term (the 512-cap leg of the
    identity contract -- derived from the bank, never typed)"""
    ln = _bank_line(path, ["churn_class:", "p2_ct="], label)
    m = re.search(r"p2_ct=([0-9]+)", ln)
    if m is None:
        _die("no p2_ct term on the {} churn_class line".format(label))
    return m.group(1)


# the harness header: the stub gcount mirrors the runner's own gcount
# (grep -c prints 0 and exits 1 on zero matches; ${c:-0} holds the line)
# and the stub docker exec rewrites the LAST argument (the serve-log
# path) to the synth log; the caller's redirection stands
_HARNESS_HEAD = """set -uo pipefail
PY3={py3}
python3() {{ "$PY3" "$@"; }}
GATE_FAIL=0
CNAME=stub-container
D={dir}
SYNTH={synth}
touch "$D/markers.txt"
docker() {{
  local n=$#
  local a=("$@")
  a[$((n-1))]=$SYNTH
  "${{a[@]:2}}"
}}
gcount() {{
  local c
  c=$(grep -c "$1" "$SYNTH" 2>/dev/null)
  echo "${{c:-0}}" | head -1
}}
"""


def _head(tmp, synth):
    return _HARNESS_HEAD.format(
        py3=shlex.quote(_posix(sys.executable)),
        dir=shlex.quote(_posix(tmp)),
        synth=shlex.quote(_posix(synth)))


def _wf(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


# ---------------------------------------------------------------------------
# A -- the rt patterns vs the overlay's own line forms
# ---------------------------------------------------------------------------
A_PAT_NAMES = ("RT_STORE", "RT_LOAD", "RT_SKIP", "RT_RTF", "RT_EMPTY")


def _census_patterns(runner_text):
    pats = {}
    for name in A_PAT_NAMES:
        m = re.search(re.escape(name) +
                      r'=\$\(grep -c "([^"]+)" "\$D/rt_lines\.txt"',
                      runner_text)
        if m is None:
            _die("A: the {} census pattern not found in the derived "
                 "runner".format(name))
        pats[name] = m.group(1)
    m = re.search(r'docker exec \$CNAME grep "(\\\[r424rt\\\])" '
                  r'/root/serve_full\.log', runner_text)
    if m is None:
        _die("A: the rt extraction grep not found in the derived runner")
    pats["RTX"] = m.group(1)
    m = re.search(r"grep -c '(r424rt\. store si=)'", runner_text)
    if m is None:
        _die("A: the drain grep pattern not found in the derived runner")
    pats["DRAIN"] = m.group(1)
    m = re.search(r"awk '/(r424rt\. store si=)/", runner_text)
    if m is None:
        _die("A: the boundary awk pattern not found in the derived runner")
    if m.group(1) != pats["DRAIN"]:
        _die("A: the drain grep {} != the boundary awk {} -- the two "
             "readers of one count must be ONE number".format(
                 pats["DRAIN"], m.group(1)))
    return pats


def _rt_tokens(line):
    """the key= token names of an rt line FROM its [r424rt] marker on, in
    order (the prefix's pid= tag never enters the form)"""
    body = line[line.index("[r424rt]"):]
    return re.findall(r"([a-z_0-9]+)=", body)


def _overlay_template_tokens(overlay_text, start):
    """the emitted overlay's own capture-template field order -- the
    composition seam the exemplar lines below are checked against; the
    slice carries its end marker (the line's OWN pid tail tag is part of
    the form, never a dropped head)"""
    blk = _slice_between(overlay_text, "def _rt_capture(", "    except "
                         "Exception as e:")
    i = blk.index(start)
    j = blk.index("pid={_RT_PID}", i) + len("pid={_RT_PID}")
    return re.findall(r"([a-z_0-9]+)=\{", blk[i:j])


def section_a(bash, tmp, runner_text, overlay_text):
    pats = _census_patterns(runner_text)
    # the composition seam: every composed exemplar's field order == the
    # emitted overlay's own f-string field order (the two derived files
    # coupled; a drifted line form dies here before any rig byte moves)
    for line, start in ((STORE_A, "[r424rt] store si="),
                        (LOAD_A, "[r424rt] load li=")):
        want = _overlay_template_tokens(overlay_text, start)
        got = _rt_tokens(line)
        if got != want:
            _die("A: the composed exemplar\n  {!r}\nfield order {} != the "
                 "overlay template {} -- the line form drifted".format(
                     line, got, want))
    lines = {"STORE_A": STORE_A, "STORE_B": STORE_B, "LOAD_A": LOAD_A,
             "SKIP_ST": SKIP_ST, "RTFAIL": RTFAIL, "EMPTY": EMPTY,
             "WEIRD": WEIRD}
    for key, text in lines.items():
        _wf(os.path.join(tmp, "a_{}.txt".format(key)), text + "\n")
    rows = []
    for key in lines:
        for pat in ("RTX",) + A_PAT_NAMES + ("DRAIN",):
            # the census greps the extracted rt_lines (already
            # [r424rt]-prefixed); the drain/awk regexes the raw serve log
            want = 1 if (pat != "DRAIN" or key in ("STORE_A", "STORE_B")) \
                else 0
            if pat != "DRAIN" and pat != "RTX":
                want = 1 if (key, pat) in (
                    ("STORE_A", "RT_STORE"), ("STORE_B", "RT_STORE"),
                    ("LOAD_A", "RT_LOAD"), ("SKIP_ST", "RT_SKIP"),
                    ("RTFAIL", "RT_RTF"), ("EMPTY", "RT_EMPTY")) else 0
            rows.append((pat, key, want))
    script = [_head(tmp, os.path.join(tmp, "a_SYNTH.log"))]
    for pat, key, want in rows:
        script.append(
            "n=$(grep -c -- '{}' \"$D/a_{}.txt\" 2>/dev/null || true)\n"
            "if [ \"${{n:-0}}\" -eq {} ]; then "
            "echo \"A_ROW OK {} {} $n\"; else "
            "echo \"A_ROW FAIL {} {} $n want {}\"; fi".format(
                pats[pat], key, want, pat, key, pat, key, want))
    out = _run_bash(bash, tmp, "\n".join(script) + "\n")
    bad = [ln for ln in out.splitlines() if "A_ROW FAIL" in ln]
    if bad:
        _die("A: pattern/line drift:\n    " + "\n    ".join(bad))
    nok = len([ln for ln in out.splitlines() if "A_ROW OK" in ln])
    if nok != len(rows):
        _die("A: {} of {} rows ran".format(nok, len(rows)))
    print("  A: {} pattern/line rows green -- the census patterns count "
          "exactly the overlay's own line forms (field order checked "
          "against the emitted templates; drain == awk one number)".format(
              len(rows)))
    return len(rows)


# ---------------------------------------------------------------------------
# B -- the repetition guard + the classifier over the real bank bytes
# ---------------------------------------------------------------------------
def _rep_defs(body):
    """the emitted guard's own definition block (REP_DOM .. is_rep) -- the
    twin-copy comparison unit"""
    return _slice_between(body, "REP_DOM = ", "return dom >= REP_DOM or "
                          "zr < REP_ZR")


def section_b(runner_text):
    # the two embedded readers, extracted from the emitted runner
    pyout = _py_body(runner_text, "PYOUT=$(python3 -c '",
                     "' \"$P1C\" \"$P2C\" \"$CT2C\"")
    repg = _py_body(runner_text, "REPG=$(python3 -c '",
                    "' \"$D/churn_pass1.out\" \"$D/churn_pass2.out\"")
    # THE TWIN LAW: both copies of the guard's definitions byte-identical
    # (the two-reader law: the definitions shared, the readers differ)
    if _rep_defs(pyout) != _rep_defs(repg):
        _die("B: the cell classifier's guard definitions != the "
             "independent reader's -- the two copies drifted")
    nb = 0
    # THE r423 RECORD RE-CLASSIFIED: the blind-spot record the r423 leg
    # banked (p2 the uniform repetition string the byte bands alone read
    # coherent) now reads REPETITION + the contract BROKEN
    p1 = _bank_full(P1_423, "CHURN1_FULL")
    p2 = _bank_full(P2_423, "CHURN2_FULL")
    ct2 = _bank_ct2(MK423, "the r423 bank")
    rc, out = _run_py(pyout, [p1, p2, ct2])
    segs = [s for s in out.split(" | ")]
    if rc == 0 or "contract=BROKEN" not in segs[-1] \
            or "class=REPETITION" not in segs[1] \
            or "class=coherent" not in segs[0]:
        _die("B: the r423 record not re-classified:\n  rc={} out={!r}"
             .format(rc, out))
    nb += 1
    # the independent reader over the same bank files: REPETITION, and
    # the p2 metrics inside the calibration bands (derived from the
    # emitted code's own arithmetic over the banked repr form)
    rc, out = _run_py(repg, [P1_423, P2_423])
    m = re.search(r"p2_dom=([0-9.]+) p2_zr=([0-9.]+) class=([A-Z]+)", out)
    if m is None or m.group(3) != "REPETITION":
        _die("B: the guard over the r423 bank not REPETITION: {!r}".format(
            out))
    if not (CAL_DOM_REP[0] <= float(m.group(1)) <= CAL_DOM_REP[1]) \
            or not (CAL_ZR_REP[0] <= float(m.group(2)) <= CAL_ZR_REP[1]):
        _die("B: the r423 p2 metrics {} / {} outside the calibration "
             "bands {} / {}".format(m.group(1), m.group(2), CAL_DOM_REP,
                                    CAL_ZR_REP))
    nb += 1
    # THE r420 RECORD: the SALAD class is the CLASSIFIER's, not the
    # guard's -- the guard stays CLEAN on a non-repetitive corruption
    # (the two readers cover the two classes together)
    q1 = _bank_full(P1_420, "CHURN1_FULL")
    q2 = _bank_full(P2_420, "CHURN2_FULL")
    qct = _bank_ct2(MK420, "the r420 bank")
    rc, out = _run_py(pyout, [q1, q2, qct])
    segs = [s for s in out.split(" | ")]
    if rc == 0 or "contract=BROKEN" not in segs[-1] \
            or "class=SALAD" not in segs[1]:
        _die("B: the r420 SALAD record lost its class:\n  rc={} out={!r}"
             .format(rc, out))
    rc, out = _run_py(repg, [P1_420, P2_420])
    if "class=CLEAN" not in out:
        _die("B: the guard fired on the r420 SALAD (out of scope -- the "
             "SALAD is not a repetition): {!r}".format(out))
    nb += 1
    # THE SYNTHETIC GREEN PAIR: two coherent records, one answer, no cap
    # -- the contract HELD, both readers CLEAN (exit 0)
    green1 = ("CHURN1_FULL 'The list has 1400 rows and the answer is "
              "1401 because the count includes the header row.'")
    green2 = ("CHURN2_FULL 'Re-counting the same list: 1400 rows, so the "
              "answer is 1401 with the header row included.'")
    with tempfile.TemporaryDirectory(prefix="r424g1") as td:
        f1 = os.path.join(td, "p1.out")
        f2 = os.path.join(td, "p2.out")
        _wf(f1, green1 + "\n")
        _wf(f2, green2 + "\n")
        rc, out = _run_py(pyout, [green1, green2, "443"])
        if rc != 0 or "contract=HELD" not in out:
            _die("B: the synthetic green pair broke the contract: rc={} "
                 "{!r}".format(rc, out))
        rc, out = _run_py(repg, [f1, f2])
        if rc != 0 or "class=CLEAN" not in out:
            _die("B: the guard not CLEAN on the green pair: {!r}".format(
                out))
    nb += 2
    # THE UNREADABLE CLASS: no records -> never green over an unread
    # guard
    with tempfile.TemporaryDirectory(prefix="r424g2") as td:
        f1 = os.path.join(td, "empty1.out")
        f2 = os.path.join(td, "empty2.out")
        _wf(f1, "")
        _wf(f2, "")
        rc, out = _run_py(repg, [f1, f2])
        if "class=UNREADABLE" not in out:
            _die("B: the empty-record class not UNREADABLE: {!r}".format(
                out))
    nb += 1
    # THE CALIBRATION CENSUS: the emitted guard's own rep_guard (extracted
    # + exec'd, never retyped) over EVERY banked *_FULL record
    ns = {}
    # the guard's OWN prefix, emitted bytes verbatim: the import + the two
    # calibration constants + the completed def (the slice ends INSIDE the
    # return line -- the def lands in ns complete, and the argv-reading
    # main code after it never runs)
    j = repg.index("return dom, zr") + len("return dom, zr")
    exec(repg[:j], ns)
    rep_guard = ns["rep_guard"]
    seen = {}
    banks = set()
    nraw = 0
    base = os.path.join(ROOT, "results")
    for dirpath, _dirs, files in os.walk(base):
        rel = os.path.relpath(dirpath, base)
        top = rel.split(os.sep)[0] if rel != "." else ""
        for fn in files:
            if not fn.endswith(".out"):
                continue
            path = os.path.join(dirpath, fn)
            try:
                text = _rd(path)
            except OSError:
                continue
            for m in re.finditer(r"^([A-Z0-9]+_FULL) '(.*)'[ \t]*$", text,
                                 re.M):
                nraw += 1
                banks.add(top)
                body = m.group(2)
                seen.setdefault(hashlib.md5(body.encode()).hexdigest(),
                                (m.group(1), body))
    reps = []
    mx_dom = 0.0
    mn_zr = 9.9
    for h, (tag, body) in sorted(seen.items()):
        dom, zr = rep_guard(body)
        if dom >= 0.25 or zr < 0.10:
            reps.append((h, tag, dom, zr))
        else:
            mx_dom = max(mx_dom, dom)
            mn_zr = min(mn_zr, zr)
    if nraw < CAL_MIN_RECORDS or len(banks) < CAL_MIN_BANKS:
        _die("B: the calibration corpus shrank: {} records / {} banks "
             "(floor {}/{})".format(nraw, len(banks), CAL_MIN_RECORDS,
                                    CAL_MIN_BANKS))
    want_h = hashlib.md5(
        _bank_full(P2_423, "CHURN2_FULL").split("FULL '", 1)[1]
        .rstrip("'").encode()).hexdigest()
    if len(reps) != 1 or reps[0][0] != want_h:
        _die("B: the calibration census found {} repetition bodies "
             "(want exactly 1, the r423 p2 record): {}".format(
                 len(reps), reps))
    if reps[0][2] < CAL_DOM_REP[0] or reps[0][2] > CAL_DOM_REP[1] \
            or reps[0][3] < CAL_ZR_REP[0] or reps[0][3] > CAL_ZR_REP[1]:
        _die("B: the one repetition body's metrics {} / {} outside the "
             "bands".format(reps[0][2], reps[0][3]))
    if mx_dom > CAL_DOM_OTHER or mn_zr < CAL_ZR_OTHER:
        _die("B: the corpus margins moved: max_dom={} min_zr={} (pins "
             "{}/{}) -- re-derive the calibration".format(
                 mx_dom, mn_zr, CAL_DOM_OTHER, CAL_ZR_OTHER))
    nb += 1
    print("  B: {} arms green -- the r423 blind spot re-classified "
          "REPETITION + BROKEN, the r420 SALAD stays the classifier's "
          "class (the guard CLEAN on it), the green pair HELD, the "
          "unread class UNREADABLE, the guard definitions twin-identical, "
          "and the calibration census: {} records / {} banks, 1 "
          "repetition body (the r423 p2, dom {} / zr {}), every other "
          "body dom<={} zr>={}".format(
              nb, nraw, len(banks), round(reps[0][2], 4),
              round(reps[0][3], 4), CAL_DOM_OTHER, CAL_ZR_OTHER))
    return nb


# ---------------------------------------------------------------------------
# C -- the rt census + the lineage reader in real bash / real python
# ---------------------------------------------------------------------------
CENSUS_START = ('docker exec $CNAME grep "\\[r424rt\\]" /root/serve_full.log'
               ' > "$D/rt_lines.txt" 2>/dev/null || true')
CENSUS_END = "# ---- THE LINEAGE GATE"


def _census_scenario(bash, tmp, runner_text, head, synth_text, fm2, fm3,
                     wants):
    synth = os.path.join(tmp, "c_synth.log")
    _wf(synth, synth_text)
    block = _slice_between(runner_text, CENSUS_START, CENSUS_END)
    script = [head(tmp, synth), "FM2_TOT={} FM3_TOT={}".format(fm2, fm3),
              block, 'echo "GF=$GATE_FAIL"']
    out = _run_bash(bash, tmp, "\n".join(script) + "\n")
    for w in wants:
        if w not in out:
            _die("C: the census scenario missed {!r}:\n{}".format(
                w, out))
    return out


def _lineage_fixture(tmp, name, stores, loads, lo, hi, arm_lo, arm_hi):
    d = os.path.join(tmp, name)
    os.makedirs(d, exist_ok=True)
    _wf(os.path.join(d, "rt_lines.txt"),
        "".join(s + "\n" for s in stores + loads))
    _wf(os.path.join(d, "rt_line_lo.txt"),
        "".join(" ".join(map(str, b)) + "\n" for b in lo))
    _wf(os.path.join(d, "rt_line_hi.txt"),
        "".join(" ".join(map(str, b)) + "\n" for b in hi))
    _wf(os.path.join(d, "rt_arm_lo.txt"), arm_lo + "\n")
    _wf(os.path.join(d, "rt_arm_hi.txt"), arm_hi + "\n")
    return d


def _run_lineage(body, d):
    return _run_py(body, [os.path.join(d, p) for p in
                          ("rt_lines.txt", "rt_line_lo.txt",
                           "rt_line_hi.txt", "rt_arm_lo.txt",
                           "rt_arm_hi.txt")])


def section_c(bash, tmp, runner_text, head):
    # ---- the census block in real bash ----
    warm = ("(Worker_TP0 pid=963) [r424rt] store si=0 rows=12 blk=1-2 "
            "zero=0 p1=0 dev=xpu:0 pid=963")
    warm2 = ("(Worker_TP1 pid=1075) [r424rt] store si=0 rows=12 blk=1-2 "
             "zero=0 p1=0 dev=xpu:1 pid=1075")
    load_m = LOAD_A.replace("hit=12 miss=0", "hit=10 miss=2")
    load_o = LOAD_A.replace("off_miss=0", "off_miss=1")
    load_z = ("(Worker_TP0 pid=963) [r424rt] load li=9 rows=2 hit=2 "
              "miss=0 mzero=0 muniq=0 off_miss=0 zhit=2 p1n=2 srcn=1 "
              "sbhit=2 smin=8 smax=11 blk=9-10 src0=8 srcblk=9 "
              "src=8.9x2 dev=xpu:0 pid=963")
    load_d = LOAD_A.replace("hit=12", "hit=10")
    store_base = [warm, warm2, STORE_A, STORE_B]
    base = store_base + [LOAD_A]
    green = _census_scenario(
        bash, tmp, runner_text, head,
        "".join(x + "\n" for x in base), 4, 1,
        ["R424_C_RTCOUNT_OK", "R424_C_RTMISS_OK", "GF=0",
         "rt_census store=4_of_4_fm2 load=1_of_1_fm3 rows=12 hit=12 "
         "miss=0 zero_miss=0 distinct_miss=0 off_miss=0 zero_hit=1 "
         "zero_stored=0 srcsum=1 same_block_hit=12 skip=0 rtfail=0 "
         "empty=0 uncounted=0 lines=5"])
    if "R424_C_RTCOUNT: FAIL" in green or "R424_C_RTMISS: FAIL" in green:
        _die("C: the green census scenario tripped a FAIL arm:\n{}".format(
            green))
    scenarios = [
        # (label, lines, fm2, wants) -- the line-class scenarios keep the
        # load census green and break ONE census term each; the
        # load-class scenarios replace the load line so the census stays
        # green and only the identity gate trips
        ("a store without its frozen snapshot", base + [SKIP_ST], 4,
         ["R424_C_RTCOUNT: FAIL", "R424_C_RTMISS: FAIL", "GF=2"]),
        ("a capture that raised", base + [RTFAIL], 4,
         ["R424_C_RTCOUNT: FAIL", "R424_C_RTMISS: FAIL", "GF=2"]),
        ("an armed transfer with an empty valid set", base + [EMPTY], 4,
         ["R424_C_RTCOUNT: FAIL", "R424_C_RTMISS: FAIL", "GF=2"]),
        ("a line form this census cannot read", base + [WEIRD], 4,
         ["R424_C_RTCOUNT: FAIL", "R424_C_RTMISS: FAIL", "GF=2"]),
        ("a transfer without its registry line", base, 5,
         ["R424_C_RTCOUNT: FAIL", "R424_C_RTMISS: FAIL", "GF=2"]),
        ("rows handed back never stored", store_base + [load_m], 4,
         ["R424_C_RTCOUNT_OK", "R424_C_RTMISS: FAIL", "GF=1"]),
        ("hit rows stored at another intra-block position",
         store_base + [load_o], 4,
         ["R424_C_RTCOUNT_OK", "R424_C_RTMISS: FAIL", "GF=1"]),
        ("only all-zero rows matched", store_base + [load_z], 4,
         ["R424_C_RTCOUNT_OK", "R424_C_RTMISS: FAIL", "GF=1"]),
        ("a census/line-form drift on the sums", store_base + [load_d],
         4, ["R424_C_RTCOUNT_OK", "R424_C_RTMISS: FAIL", "GF=1"]),
    ]
    nc = 0
    for label, lines, fm2, wants in scenarios:
        _census_scenario(bash, tmp, runner_text, head,
                         "".join(x + "\n" for x in lines), fm2, 1, wants)
        nc += 1
    # ---- the lineage reader (the emitted python body) ----
    body = _py_body(runner_text, "RTLINE=$(python3 -c '",
                    "' \"$D/rt_lines.txt\" \"$D/rt_line_lo.txt\" "
                    "\"$D/rt_line_hi.txt\" \"$D/rt_arm_lo.txt\" "
                    "\"$D/rt_arm_hi.txt\"")


    def st(pid, si, p1):
        n = 0 if pid == 963 else 1
        return ("(Worker_TP{n} pid={p}) [r424rt] store si={si} rows=12 "
                "blk=9-10 zero=0 p1={a} dev=xpu:{n} pid={p}").format(
                    n=n, p=pid, si=si, a=p1)


    def ld(pid, hit, p1n, smin, smax):
        n = 0 if pid == 963 else 1
        return ("(Worker_TP{n} pid={p}) [r424rt] load li=3 rows={r} "
                "hit={h} miss=0 mzero=0 muniq=0 off_miss=0 zhit=1 "
                "p1n={pn} srcn=1 sbhit=12 smin={mi} smax={ma} "
                "blk=9-10 src0=8 srcblk=9 src=8.9x12 dev=xpu:{n} "
                "pid={p}").format(n=n, p=pid, r=hit, h=hit, pn=p1n,
                                  mi=smin, ma=smax)


    w963 = [st(963, i, 0) for i in range(8)]
    a963 = [st(963, i, 1) for i in range(8, 12)]
    w1075 = [st(1075, i, 0) for i in range(2)]
    a1075 = [st(1075, i, 1) for i in range(2, 6)]
    lo = [(8, 963), (2, 1075)]
    hi = [(12, 963), (6, 1075)]
    cases = [
        # (label, stores, loads, lo, hi, arm_lo, arm_hi, want-substrings)
        ("IDENTITY (two workers, warmup + armed window)",
         w963 + a963 + w1075 + a1075, [ld(963, 12, 12, 8, 11),
                                       ld(1075, 4, 4, 2, 5)],
         lo, hi, "1 idle", "0 idle",
         ["lineage=IDENTITY", "p1=16", "nonp1=0", "wbad=0",
          "seq_bad=0", "unread=0", "sig=1", "loads=2", "hits=16",
          "early=0", "late=0"]),
        ("FOREIGN (hits an armed store did not carry)",
         w963 + a963 + w1075 + a1075, [ld(963, 12, 8, 3, 11)],
         lo, hi, "1 idle", "0 idle",
         ["lineage=FOREIGN", "nonp1=4", "early=1"]),
        ("VACUOUS (no hit at all)",
         w963 + a963, [ld(963, 0, 0, 8, 11)],
         lo, hi, "1 idle", "0 idle", ["lineage=VACUOUS", "hits=0"]),
        ("UNREADABLE (the arm signal never read)",
         w963 + a963, [ld(963, 12, 12, 8, 11)],
         lo, hi, "0 idle", "0 idle", ["lineage=UNREADABLE", "sig=0"]),
        ("UNREADABLE (the armed indices != the window)",
         w963 + a963, [ld(963, 12, 12, 8, 11)],
         lo, [(11, 963), (6, 1075)], "1 idle", "0 idle",
         ["lineage=UNREADABLE", "wbad=1"]),
        ("UNREADABLE (si is not the line ordinal)",
         w963[:7] + [st(963, 9, 0)], [ld(963, 12, 12, 9, 11)],
         lo, hi, "1 idle", "0 idle",
         ["lineage=UNREADABLE", "seq_bad=1"]),
        ("UNREADABLE (a bound file is missing a worker)",
         w963 + a963, [ld(963, 12, 12, 8, 11)],
         [(2, 1075)], [(6, 1075)], "1 idle", "0 idle",
         ["lineage=UNREADABLE", "wnobound"]),
        ("UNREADABLE (a load form drifted -- no p1n)",
         w963 + a963, [ld(963, 12, 12, 8, 11).replace(" p1n=12", "")],
         lo, hi, "1 idle", "0 idle", ["lineage=UNREADABLE", "unread=1"]),
        ("UNREADABLE (no load events)",
         w963 + a963, [], lo, hi, "1 idle", "0 idle",
         ["lineage=UNREADABLE"]),
        ("the reverse-token pid law (the line's OWN pid, never the "
         "worker prefix)",
         w963 + a963, [ld(963, 12, 12, 8, 11).replace(
             "(Worker_TP0 pid=963)", "(Worker_TP1 pid=1075)")],
         lo, hi, "1 idle", "0 idle",
         ["lineage=IDENTITY", "wbad=0", "unread=0"]),
    ]
    nreader = 0
    for label, stores, loads, lob, hib, arm_lo, arm_hi, wants in cases:
        d = _lineage_fixture(tmp, "L{}".format(nreader), stores, loads,
                             lob, hib, arm_lo, arm_hi)
        rc, out = _run_lineage(body, d)
        for w in wants:
            if w not in out:
                _die("C: the lineage case {!r} missed {!r}:\n{}".format(
                    label, w, out))
        nreader += 1
    # ---- the RTL gate case: never green over a broken census ----
    rtl_block = _slice_between(runner_text, "RTL=0",
                               'case "$MTP_CLS_C:$REP_CLS" in')
    for rtc, rtlg, want, gf in (
            ("1", "lineage=IDENTITY", "R424_C_RTLINE_OK", "GF=0"),
            ("0", "lineage=IDENTITY", "R424_C_RTLINE: FAIL", "GF=1"),
            ("1", "lineage=FOREIGN", "R424_C_RTLINE: FAIL", "GF=1"),
            ("1", "", "R424_C_RTLINE: FAIL", "GF=1")):
        out = _run_bash(bash, tmp, _head(tmp, os.path.join(tmp, "c0.log"))
                       + 'RTC={} RTLG="{}" RTLG_CLS="{}" RTLINE="rt_lineage'\
                       ' window=NA sig=1 lineage={}"\n'.format(
                           rtc, rtlg, rtlg.replace("lineage=", ""),
                           rtlg) + rtl_block + '\necho "GF=$GATE_FAIL"\n')
        if want not in out or gf not in out:
            _die("C: the RTL case RTC={} RTLG={!r} missed {!r}:\n{}".format(
                rtc, rtlg, want, out))
        nc += 1
    print("  C: {} census scenarios + {} lineage-reader cases + 4 RTL "
          "case arms green -- every defect class trips exactly its FAIL "
          "arm, and the lineage classes IDENTITY / FOREIGN / VACUOUS / "
          "UNREADABLE land per the window arithmetic".format(
              1 + len(scenarios), nreader))
    return 1 + len(scenarios) + nreader + 4


# ---------------------------------------------------------------------------
# D -- the armed-window boundary + the MTP-behind-the-guard cases
# ---------------------------------------------------------------------------
def section_d(bash, tmp, runner_text, head):
    bnd = _slice_between(runner_text, "rt_boundary() {", "churn_cell() {")
    nd = 0
    stub = """
sleep() { :; }   # the drain loop's 3 s waits: the arm under test
FLAGD="$D"
docker() {
  case "$*" in
    *'rt_p1.on'*)
      case "$*" in
        *'touch /root/rt_p1.on'*) touch "$FLAGD/rt_p1.on" ;;
        *'rm -f /root/rt_p1.on'*) rm -f "$FLAGD/rt_p1.on" ;;
        *'test -f /root/rt_p1.on'*) [ -f "$FLAGD/rt_p1.on" ] ;;
      esac
      return
      ;;
  esac
  local n=$#
  local a=("$@")
  a[$((n-1))]=$SYNTH
  "${a[@]:2}"
}
"""
    # lo arms (8 stores on 963 + 4 on 1075 in the synthetic serve log)
    synth = os.path.join(tmp, "d_lo.log")
    _wf(synth, "".join(x + "\n" for x in
                       [STORE_A.replace("si=8", "si={}".format(i))
                        .replace("p1=1", "p1=0") for i in range(8)] +
                       [STORE_B.replace("si=2", "si={}".format(i))
                        .replace("p1=1", "p1=0") for i in range(4)]))
    out = _run_bash(bash, tmp, head(tmp, synth) + stub + bnd +
                    '\nrt_boundary lo "BEFORE pass 1" lower\n'
                    'echo "ARM_LO=$(cat "$D/rt_arm_lo.txt")"\n'
                    'echo "LINE_LO=$(awk "{print \\$1, \\$2}" '
                    '"$D/rt_line_lo.txt" | tr "\\n" ";")"\n')
    for w in ("rt_drain_lo stores=12 polls=4 drain=idle", "arm=1",
              "ARM_LO=1 idle", "LINE_LO=4 1075;8 963;"):
        if w not in out:
            _die("D: the lo boundary missed {!r}:\n{}".format(w, out))
    nd += 1
    # hi disarms (the window's stores landed: 16 on 963 + 8 on 1075)
    synth = os.path.join(tmp, "d_hi.log")
    _wf(synth, "".join(x + "\n" for x in
                       [STORE_A.replace("si=8", "si={}".format(i))
                        for i in range(16)] +
                       [STORE_B.replace("si=2", "si={}".format(i))
                        for i in range(8)]))
    out = _run_bash(bash, tmp, head(tmp, synth) + stub +
                    'touch "$D/rt_p1.on"\n' + bnd +
                    '\nrt_boundary hi "by the end of pass 1" upper\n'
                    'echo "ARM_HI=$(cat "$D/rt_arm_hi.txt")"\n'
                    'echo "LINE_HI=$(awk "{print \\$1, \\$2}" '
                    '"$D/rt_line_hi.txt" | tr "\\n" ";")"\n')
    for w in ("rt_drain_hi stores=24 polls=4 drain=idle", "arm=0",
              "ARM_HI=0 idle", "LINE_HI=8 1075;16 963;"):
        if w not in out:
            _die("D: the hi boundary missed {!r}:\n{}".format(w, out))
    nd += 1
    # a flowing counter refuses (the lag path never idle at the cap)
    flow_stub = """
sleep() { :; }
FLAGD="$D"
docker() {
  case "$*" in
    *'rt_p1.on'*)
      case "$*" in
        *'touch /root/rt_p1.on'*) touch "$FLAGD/rt_p1.on" ;;
        *'rm -f /root/rt_p1.on'*) rm -f "$FLAGD/rt_p1.on" ;;
        *'test -f /root/rt_p1.on'*) [ -f "$FLAGD/rt_p1.on" ] ;;
      esac
      return
      ;;
  esac
  c=$(cat "$D/count" 2>/dev/null || echo 0)
  c=$((c + 1))
  echo "$c" > "$D/count"
  echo "$c"
}
"""
    out = _run_bash(bash, tmp, head(tmp, os.path.join(tmp, "d0.log"))
                    + flow_stub + bnd +
                    '\nrt_boundary lo "BEFORE pass 1" lower\n'
                    'echo "ARM_LO=$(cat "$D/rt_arm_lo.txt")"\n')
    if "drain=flowing" not in out or "ARM_LO=1 flowing" not in out:
        _die("D: the flowing counter did not refuse:\n{}".format(out))
    nd += 1
    # the MTP-behind-the-guard case (the first case block)
    # the MTP gate case: sliced INCLUSIVELY of its closing esac (the flat
    # five-arm case at the first `case "$MTP_CLS_C:$REP_CLS" in` -- the
    # ledger's twin at the second occurrence is never this slice's start)
    i = runner_text.index('case "$MTP_CLS_C:$REP_CLS" in')
    mtp = runner_text[i:runner_text.index("\nesac", i) + len("\nesac")]
    for cls, rep, want, gf in (
            ("class=RECOVERED", "class=CLEAN", "R424_C_MTPACC_OK", "GF=0"),
            ("class=RECOVERED", "class=REPETITION", "REP-INFLATED",
             "GF=1"),
            ("class=RECOVERED", "class=UNREADABLE", "GUARD-UNREADABLE",
             "GF=1"),
            ("class=DEGENERATE", "class=CLEAN",
             "the acceptance collapse PERSISTED", "GF=1"),
            ("class=UNRESOLVED", "class=CLEAN",
             "the windows are too thin", "GF=1")):
        out = _run_bash(bash, tmp, head(tmp, os.path.join(tmp, "d0.log"))
                        + 'MTP_CLS_C="{}" REP_CLS="{}" MTPCLS="m" '
                        'REPG="r"\n'.format(cls, rep) + mtp +
                        '\necho "GF=$GATE_FAIL"\n')
        if want not in out or gf not in out:
            _die("D: the MTP case {}:{} missed {!r}:\n{}".format(
                cls, rep, want, out))
        nd += 1
    # the r424_hypotheses ledger: the verdicts DERIVED from the counts
    ledger = _slice_between(runner_text, "SPFIX=0", "# ---- THE r43 "
                            "PRESENCE")
    green_pre = ("R421_WALK_EC=1 R421_WALK=1 FM2_NULL=0 FM3_NULL=0 "
                 "FM2_NZN=714 FM2_TOT=714 FM3_NZN=22 FM3_TOT=22 "
                 "RTC=1 RTM=1 RTL=1 RT_HITS=714 RT_ROWS=714 RT_LOAD=22 "
                 "RT_ZHIT=0 RT_SZERO=0 RT_MISS=0 RT_MZERO=0 RT_MUNIQ=0 "
                 "RT_MOFF=0 RT_SRCN=1 RT_SBHIT=714 RT_STORE=714 "
                 "RT_SKIP=0 RT_RTF=0 RT_EMPTY=0 RT_UNF=0 "
                 "RTLG=lineage=IDENTITY RTLG_CLS=IDENTITY "
                 "MTP_CLS_C=class=RECOVERED REP_CLS=class=CLEAN "
                 "PYOUT='p1: class=coherent | p2: class=coherent | "
                 "p2_ct=443 | contract=HELD' MTPCLS='m' REPG='r'\n")
    for label, pre, wants in (
            ("all green", green_pre,
             ["slot_plan=FIXED", "round_trip=IDENTITY",
              "mtp_acceptance=RECOVERED-CLEAN", "identity_contract=HELD"]),
            ("the r423 class (the guard names the repetition, the "
             "contract broke)",
             green_pre.replace("REP_CLS=class=CLEAN",
                               "REP_CLS=class=REPETITION")
             .replace("MTP_CLS_C=class=RECOVERED",
                      "MTP_CLS_C=class=RECOVERED")
             .replace("contract=HELD", "contract=BROKEN"),
             ["slot_plan=FIXED", "round_trip=IDENTITY",
              "mtp_acceptance=REP-INFLATED", "identity_contract=OPEN"]),
            ("the wrong-object class at the store",
             green_pre.replace("RTM=1", "RTM=0").replace("RT_MISS=0",
                                                         "RT_MISS=3"),
             ["round_trip=BROKEN"]),
            ("the census not green",
             green_pre.replace("RTC=1", "RTC=0"),
             ["round_trip=UNRESOLVED"]),
            ("the walk never engaged",
             green_pre.replace("R421_WALK=1", "R421_WALK=0"),
             ["slot_plan=BROKEN"])):
        out = _run_bash(bash, tmp, head(tmp, os.path.join(tmp, "d0.log"))
                        + pre + ledger)
        for w in wants:
            if w not in out:
                _die("D: the ledger case {!r} missed {!r}:\n{}".format(
                    label, w, out))
        nd += 1
    print("  D: {} arms green -- rt_boundary lo/hi/flowing under the "
          "stubbed docker (the drain counts, the arm file carries "
          "arm+drain, the uniq -c bound form), the 5 MTP-behind-the-guard "
          "case arms, and the 5 ledger derivations (FIXED+IDENTITY only "
          "over the green inputs)".format(nd))
    return nd


# ---------------------------------------------------------------------------
# E -- the strict-mode static scan
# ---------------------------------------------------------------------------
NEW_NAMES = [
    "RTPROOF", "RT_ALL", "RT_STORE", "RT_LOAD", "RT_SKIP", "RT_RTF",
    "RT_EMPTY", "RT_UNF", "RT_LPFX", "RT_SPFX", "RT_ROWS", "RT_HITS",
    "RT_MISS", "RT_MZERO", "RT_MUNIQ", "RT_MOFF", "RT_ZHIT", "RT_SRCN",
    "RT_SBHIT", "RT_SZERO", "RTC", "RTM", "RTLINE", "RTLG", "RTLG_CLS",
    "RTL", "REPG", "REP_CLS", "RT_ARM", "RT_DRAIN", "RTV",
]


def section_e(runner_text):
    bad = []
    for name in NEW_NAMES:
        assigned = None
        flagged = False
        for i, ln in enumerate(runner_text.split("\n"), 1):
            if ln.lstrip().startswith("#"):
                continue
            # the assignment forms the r424 runner itself uses: NAME= at a
            # line head, after ; / && / || / ) / &, and after the three shell
            # keywords that head a command (then/else/do -- the runner's
            # RT_DRAIN/RTC/RTM sit right after `then` inside if-fi)
            if re.search(r"(?:^|;|&&|\|\||[)&]|then\s|else\s|do\s)\s*"
                         r"(?:local\s+)?" + re.escape(name) + r"=",
                         ln) and assigned is None:
                assigned = i
                continue
            if assigned is None and re.search(
                    r"\$\{?" + re.escape(name) + r"\b", ln):
                bad.append("{}: read at line {} before any assignment"
                           .format(name, i))
                flagged = True
                break
        if assigned is None and not flagged:
            bad.append("{}: never assigned".format(name))
    if bad:
        _die("E: unassigned-before-read:\n    " + "\n    ".join(bad))
    print("  E: all {} new shell names assigned before first "
          "read".format(len(NEW_NAMES)))


# ---------------------------------------------------------------------------
# F -- the wiring
# ---------------------------------------------------------------------------
def section_f(bash, runner_text, overlay_text):
    wires = ((RUNNER, RUNNER_MD5), (SHIP, SHIP_MD5), (OVERLAY, OVERLAY_MD5),
             (R416, R416_MD5), (PROOF, PROOF_MD5), (RTPROOF, RTPROOF_MD5),
             (DIFF_RUNNER, DIFF_RUNNER_MD5), (DIFF_OVERLAY,
                                              DIFF_OVERLAY_MD5),
             (DIFF_SHIP, DIFF_SHIP_MD5))
    for path, md5r in wires:
        if not os.path.isfile(path):
            _die("F: {} absent".format(path))
        got = _md5(path)
        if got != md5r:
            _die("F: {} md5 {} != {}".format(path, got, md5r))
    for path, label in ((RUNNER, "runner"), (SHIP, "ship tool")):
        proc = subprocess.run([bash, "--norc", "-c",
                               "bash -n " + shlex.quote(_posix(path))],
                              stdin=subprocess.DEVNULL, capture_output=True,
                              timeout=60)
        if proc.returncode != 0:
            _die("F: bash -n failed on the {}:\n{}".format(
                label, proc.stderr.decode("utf-8", "replace")))
    ship = _rd(SHIP)
    # every LOCAL file pin inside the ship == the EMITTED bytes' computed
    # md5 (parse-vs-compute; SERVE_MD5 / SERVE_BAK_MD5 are RIG-SIDE pins
    # with no local file, deliberately excluded)
    files = {"OVERLAY_MD5": (OVERLAY, OVERLAY_MD5),
             "R416_MD5": (R416, R416_MD5),
             "PROOF_MD5": (PROOF, PROOF_MD5),
             "RTPROOF_MD5": (RTPROOF, RTPROOF_MD5),
             "RUNNER_MD5": (RUNNER, RUNNER_MD5)}
    for name, (path, want) in files.items():
        m = re.search(r"^{}=([0-9a-f]{{32}})$".format(name), ship, re.M)
        if m is None:
            _die("F: the ship tool carries no {} pin".format(name))
        if m.group(1) != _md5(path) or m.group(1) != want:
            _die("F: the ship's {} pin {} != the emitted md5 {}".format(
                name, m.group(1), _md5(path)))
    # the generator's own proof pin == the proof bytes (the full chain:
    # proof -> generator pin -> ship pin)
    gen = _rd(GEN)
    m = re.search(r'^RTP_MD5 = "([0-9a-f]{32})"$', gen, re.M)
    if m is None or m.group(1) != _md5(RTPROOF):
        _die("F: the generator's RTP_MD5 pin {} != the proof's computed "
             "md5 {}".format(m.group(1) if m else "absent", _md5(RTPROOF)))
    # the overlay derivation diff is a PURE INSERTION (the ship's own
    # claim: zero minus body lines)
    diff = _rd(DIFF_OVERLAY).split("\n")
    minus = [ln for ln in diff if ln.startswith("-") and
             not ln.startswith("---")]
    if minus:
        _die("F: the overlay derivation diff carries {} minus body "
             "lines -- not a pure insertion".format(len(minus)))
    # the proof's check-site count == its printed checks value (each
    # indented call site increments CHECKS exactly once)
    proof = _rd(RTPROOF)
    sites = len(re.findall(r"(?m)^\s+check\(", proof))
    m = re.search(r'print\(f"\{OK\} checks=\{CHECKS\} '
                  r'fails=\{len\(FAILS\)\}"', proof)
    if m is None:
        _die("F: the proof never prints its checks counter")
    if sites != 33:
        _die("F: the proof carries {} indented check sites (want 33 == "
             "the rehearsed checks=33)".format(sites))
    # the bracket-class liveness probe reads the r424 name, never a
    # stale one
    if "pgrep -fc '[r]424_lmc_cellc_p74t.sh'" not in ship:
        _die("F: the ship's liveness probe does not read the r424 "
             "bracket-class name")
    if "[r]423_lmc" in ship or "[r]420_lmc" in ship:
        _die("F: the ship's liveness probe names a stale runner")
    if "vllm-arc:v0.30.0-b70-p74t" not in ship:
        _die("F: the ship does not pin the p74t image")
    # the image-agnostic law: the p74s token sits ONLY inside the proof
    # vehicle's own file name
    if ship.count("p74s") != ship.count("r420_probeproof_p74s.py"):
        _die("F: a p74s token sits outside the proof vehicle's own name")
    if "R424_LMC_VERDICT" not in runner_text:
        _die("F: the runner never prints its verdict marker")
    # the overlay's capture seat: the appended block carries the
    # registry + the armed-window law, and the seat call sits inside the
    # fm print arm (the derived files coupled)
    for needle in ("_RT_ROWS", "_RT_P1", "_rt_index_rows",
                   "_rt_lookup_rows", "_rt_capture",
                   "/root/rt_p1.on"):
        if needle not in overlay_text:
            _die("F: the overlay's capture block lost {!r}".format(
                needle))
    print("  F: {} wires green -- the runner + the ship + the overlay + "
          "the r416 control + the vehicle proof + the rt proof + the "
          "three derivation diffs at their pinned md5s; bash -n green on "
          "both tools; all 5 local ship pins + the generator's proof pin "
          "== the emitted bytes' computed md5s; the overlay diff a pure "
          "insertion; the proof's {} check sites == checks=33; the "
          "bracket-class liveness name + the image-agnostic law + the "
          "verdict marker green".format(len(wires) + 8, sites))


def main():
    for path in (RUNNER, SHIP, OVERLAY, R416, PROOF, RTPROOF, GEN,
                 DIFF_RUNNER, DIFF_OVERLAY, DIFF_SHIP):
        if not os.path.isfile(path):
            _die("absent: {} (run the generator first)".format(path))
    runner_text = _rd(RUNNER)
    overlay_text = _rd(OVERLAY)
    bash = _msys_bash()
    tmp = tempfile.mkdtemp(prefix="r424gates")
    try:
        head = _head
        na = section_a(bash, tmp, runner_text, overlay_text)
        nb = section_b(runner_text)
        nc = section_c(bash, tmp, runner_text, head)
        nd = section_d(bash, tmp, runner_text, head)
        section_e(runner_text)
        section_f(bash, runner_text, overlay_text)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("R424_GATES_OK: A {} + B {} + C {} + D {} + E {} + F {} "
          "(the real-bash + real-python oracle over the EMITTED "
          "bytes)".format(na, nb, nc, nd, len(NEW_NAMES), 5 + 8))
    return 0


if __name__ == "__main__":
    sys.exit(main())
