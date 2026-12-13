#!/usr/bin/env python3
"""r425_gate_selftest.py -- THE SELF-TEST of the r425 three-cell runner's
NEW gate surfaces (tools/ar/r425_lmc_cells_p74t.sh + tools/ar/r425_ship_cells.sh,
both derived by tools/ar/r425_make_runner.py from the tracked r424 runner).

A gate is worth what its refusals are worth. Every arm below re-creates the
defect class its gate was born from -- on the DERIVED runner's own extracted
bytes, in REAL bash (the MSYS bash proven by its own --version, never the WSL
shim) and REAL python (the extracted reader bodies), never against this
tool's own model of bash or grep:

  A  THE RT PATTERNS vs THE OVERLAY'S OWN LINE FORMS: the round-trip
     census patterns are EXTRACTED from the derived runner and grepped
     against exemplar lines whose field order is checked against the
     emitted overlay's own f-string templates; the drain's regex-vs-awk
     equality holds
  B  THE CONTENT CONTRACT CLASSIFIER (r425's heart) over the REAL banked
     churn pairs: the shared contract_class function EXTRACTED and run in
     real bash at the as-run cap 512 -- the r424 record (both passes at
     the cap, the LAST-digit-run answers 1399 vs 18, BOTH stating 1400)
     now reads contract=HELD term=p2-capped (THE STATED-ANSWER TERM: the
     r424 FAIL 2 retired on content, the cap a recorded covariate); at
     the r425 cap 1024 the same record reads term=p2-completed (THE
     PROBE-CAP HEADROOM); the r423 pair REPETITION+BROKEN, the r420 pair
     SALAD+BROKEN, the r394c pair unstated-p1, the r394g pair HELD
     completed; the synthetic defect arms (empty-p2 / answer-split /
     unstated-p2) trip exactly their causes; the cap-covariate arm: the
     SAME records, the term flips with the cap, the contract never does;
     the rep-guard definitions twin-identical across both embedded
     readers; the calibration census over EVERY banked *_FULL record
  C  THE RT CENSUS + BOTH LINEAGE READERS over the REAL r424 bank bytes:
     the census scenarios trip exactly their FAIL arms; READER A (the
     r424 as-run reader, extracted from the tracked r424 runner) over
     the bank's five rt files reproduces the bank's own rt_lineage line
     byte-exact -- lineage=UNREADABLE, unread=22, wnobound x2 (the r424
     leg's FAIL 1); READER B (the r425 zero-count-bound reader, extracted
     from the emitted runner) over the SAME five files + the boundary's
     own counts (0, 40) reads lineage=IDENTITY -- THE ZERO-COUNT-BOUND
     LAW: the empty lo table is the count 0 it represents, never an
     absent bound; reader B's own defect arms (nofile / sumbad /
     tbl_extra / unread / seq_bad / wbad / sig=0 / loads=0 / VACUOUS /
     FOREIGN / the zero-row definition) each land their class; the
     RTL gate case never green over a broken census
  D  THE ARMED-WINDOW BOUNDARY + THE MTP CASES + THE CLASS-ROUTED LEDGER:
     rt_boundary under a stubbed docker -- lo arms, hi disarms, THE
     ZERO-COUNT BOUND (an empty serve log: stores=0, the boundary keeps
     RT_STORES_LO=0, the table legitimately empty), the flowing refusal;
     the MTP-behind-the-guard case arms; the r425_hypotheses ledger:
     SPFIX / RTV / MTV / IDV derived from synthetic counts -- and the
     r425 ROUTING FIX convicted on the UNREADABLE class: RTLG_CLS=
     UNREADABLE routes LINEAGE-UNREADABLE, never FOREIGN-LINEAGE
  E  THE STRICT-MODE STATIC SCAN: every NEW shell name the runner reads
     is ASSIGNED before its first read (the r394i unbound-variable death
     class)
  F  THE WIRING: the runner + the ship + the four kit files + both
     derivation diffs at their pinned md5s; bash -n green on the runner
     + the ship; every local file pin inside the SHIP equals the
     EMITTED bytes' computed md5; the three launch-witness lines one
     command byte-equal; the statement-boundary seam pin (the splice-
     fusion law); the bracket-class liveness name; the image-agnostic
     law; the verdict marker; the MIX dead-code honesty pin
     (churn_cell_mixed defined exactly once, never called)
  G  THE CELL D + CELL E SURFACES (the unconditional-hook forward gate):
     boot_has over the runner's own expected posture strings (the pass
     line passes, the drifted line refuses); the gemma chat battery
     under a stub curl (3x PROMPT_OK, the nan-logprob arm, the
     empty-answer arm); the dense r421 census block over a synthetic
     serve log at the r417 oracle counts (hook/wrap/walk/hybrid-3/
     idx-0) and its defect arms (a second walk line, a fallback-source
     line); the gemma census block over a synthetic serve log at the
     r301 g0 oracle counts (lmc-0/mx-0/skin-1) and its defect arm; the
     REAL cross-reads: the extracted dense patterns over the r417
     banked control log (hybrid x3, stores 142, loads 0) and the gemma
     patterns over the r301 banked g0 boot (LMCacheConnector 0, MX 0)
     + the banked g0 census markers; THE LAUNCH-CHAIN LAW (the first
     r425 leg's convicted class): the blank-line continuation scan +
     the joined-chain census needles + the extracted D + E env-prefix
     chains EXECUTED in real bash against a stub serve script -- the
     stub must RECEIVE the exact posture env (the orphaned-env class
     runs the serve script bare at script defaults: the wrong image,
     the arc-test name, the wrong model) and its stdout must land in
     the chain's own redirect

usage: python tools/ar/r425_gate_selftest.py    -> prints R425_GATES_OK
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
RUNNER = os.path.join(HERE, "r425_lmc_cells_p74t.sh")
SHIP = os.path.join(HERE, "r425_ship_cells.sh")
GEN = os.path.join(HERE, "r425_make_runner.py")
R424_RUNNER = os.path.join(HERE, "r424_lmc_cellc_p74t.sh")
# the r424 kit (carried byte-identical into the r425 ship)
OVERLAY = os.path.join(HERE, "r424_overlays", "r424_rt_probe_det.py")
R416 = os.path.join(HERE, "r416_overlays", "r416_probe_det.py")
PROOF = os.path.join(HERE, "r420_probeproof_p74s.py")
RTPROOF = os.path.join(HERE, "r424_rtproof.py")
DIFF_RUNNER = os.path.join(HERE, "r425_overlays",
                           "DERIVATION-r425_lmc_cells_p74t.sh.diff")
DIFF_SHIP = os.path.join(HERE, "r425_overlays",
                         "DERIVATION-r425_ship_cells.sh.diff")

# the REAL bank bytes (tracked, force-added): the exemplar corpus
RES = os.path.join(ROOT, "results")
BANK424 = os.path.join(RES, "2026-12-13-p77-r424-lmc-cellc")
BANK423 = os.path.join(RES, "2026-12-13-p77-r423-lmc-cellc", "rig_logs")
BANK420 = os.path.join(RES, "2026-12-12-p77-r420-lmc-cellc")
BANK394C = os.path.join(RES, "2026-12-09-p77-r394c-lmc-releg")
BANK394G = os.path.join(RES, "2026-12-11-p77-r394g-lmc-releg")
R417_FORK = os.path.join(RES, "2026-12-11-p77-r417-upstream-comparison",
                         "fork_control")
R301_G0 = os.path.join(RES, "2026-12-01-p649-cert32-battery-r301", "g0")
P1_423 = os.path.join(BANK423, "cellC_churn_pass1.out")
P2_423 = os.path.join(BANK423, "cellC_churn_pass2.out")
MK423 = os.path.join(BANK423, "markers.txt")
P1_420 = os.path.join(BANK420, "cellC_churn_pass1.out")
P2_420 = os.path.join(BANK420, "cellC_churn_pass2.out")
MK420 = os.path.join(BANK420, "markers.txt")
P1_424 = os.path.join(BANK424, "cellC_churn_pass1.out")
P2_424 = os.path.join(BANK424, "cellC_churn_pass2.out")
MK424 = os.path.join(BANK424, "markers.txt")
P1_394C = os.path.join(BANK394C, "churn_pass1.out")
P2_394C = os.path.join(BANK394C, "churn_pass2.out")
P1_394G = os.path.join(BANK394G, "churn_pass1.out")
P2_394G = os.path.join(BANK394G, "churn_pass2.out")
RT_LINES_424 = os.path.join(BANK424, "rt_lines.txt")
RT_LO_424 = os.path.join(BANK424, "rt_line_lo.txt")
RT_HI_424 = os.path.join(BANK424, "rt_line_hi.txt")
RT_ARMLO_424 = os.path.join(BANK424, "rt_arm_lo.txt")
RT_ARMHI_424 = os.path.join(BANK424, "rt_arm_hi.txt")
R417_BOOT = os.path.join(R417_FORK, "boot.txt")
R417_LOG = os.path.join(R417_FORK, "serve_full.log")
R301_BOOT = os.path.join(R301_G0, "boot.txt")
R301_MARK = os.path.join(R301_G0, "markers.txt")

RUNNER_MD5 = "1890fdaab535ebe58355d03bc313b044"
SHIP_MD5 = "0ba04dca9813e57efd374672b010d419"
R424_RUNNER_MD5 = "9e0de289d5d43570b4fb8e0d9adb1ba0"
OVERLAY_MD5 = "7efb846eb1563d9e356d0db29e038f2d"
R416_MD5 = "eb7a54157215e5c90bc9b72cd5237bbe"
PROOF_MD5 = "c79136a8be650be7059fea1a45be73da"
RTPROOF_MD5 = "069a8539e39e6b353e17b43b3386c3db"
DIFF_RUNNER_MD5 = "2c0c5c5d94393a534c9ae5f777a90e6a"
DIFF_SHIP_MD5 = "c1d7b226b8244960edbdcd101bdcc031"

# the five banked rt fixtures at their bank md5s (the r424 leg's own bytes;
# a moved corpus dies loudly below -- the readers run over the REAL class)
RT_BANK_MD5S = (
    (RT_LINES_424, "28d38a7161ca53b4a49b617b7048def5"),
    (RT_LO_424, "d41d8cd98f00b204e9800998ecf8427e"),
    (RT_HI_424, "8302307704f0b0615a925fcdd51f6acd"),
    (RT_ARMLO_424, "4ab1adcf42f3b70a246a8e45aad4c395"),
    (RT_ARMHI_424, "e1157ca3e07d902436cb8f75df91619d"),
)

# the calibration census pins (re-derived over every banked *_FULL record
# in results/**/*.out WITH the r425 bank: 160 raw records / 25 banks / 51
# unique bodies; the r423 p2 body still the ONLY repetition body, dom
# 0.9883 / zr 0.0369; every other body dom <= 0.1667 / zr >= 0.1706 -- the
# r425 max is the dense cell-D PROMPT_FULL '\n\nParis' record, a 9-char
# body whose top 4-gram is 1/6 of it: degenerate-short arithmetic, never a
# repetition; the r424-era margin 0.0729 moved only through that one record)
CAL_MIN_RECORDS = 160
CAL_MIN_BANKS = 25
CAL_DOM_REP = (0.98, 1.00)
CAL_ZR_REP = (0.03, 0.05)
CAL_DOM_OTHER = 0.17
CAL_ZR_OTHER = 0.17

# the composed exemplar lines (carried from the r424 selftest: the overlay
# is byte-identical, so its f-string templates govern the same forms)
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

# the r424 bank's own as-run rt_lineage line (reader A's expected record,
# byte-exact -- extracted from the bank's markers, never retyped)
RTA_MARK = "^rt_lineage "


def _die(msg):
    raise SystemExit("R425_GATES_FAIL: " + msg)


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


def _py_body(text, open_marker, close_marker):
    """the python body of an embedded `NAME=$(python3 -c '...')` reader --
    the EMITTED bytes, never a retyped copy"""
    i = text.index(open_marker) + len(open_marker)
    j = text.index(close_marker, i)
    return text[i:j]


def _fn_block(text, start, what):
    """a shell function's full body: from its `name() {` line through the
    first column-0 `}` line (inclusive) -- the emitted bytes verbatim"""
    i = text.index(start)
    j = text.index("\n}\n", i) + len("\n}\n")
    if "\n}" in text[i + 1:j - 3]:
        _die("{}: a column-0 close before the end".format(what))
    return text[i:j]


def _case_block(text, start, what):
    """a case block INCLUSIVE of its closing esac (the start needle must be
    unique; the first later line-lead `esac` closes it)"""
    i = text.index(start)
    j = text.index("\nesac", i) + len("\nesac")
    if "case " in text[i + 1:j] or "esac" in text[i + 1:j - 5]:
        _die("{}: a nested case/esac inside the block".format(what))
    return text[i:j]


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
    return _bank_line(path, [tag + " '"], "the {} record".format(tag))


def _bank_ok(path, tag):
    return _bank_line(path, [tag + "_OK "], "the {} ok record".format(tag))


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
    body = line[line.index("[r424rt]"):]
    return re.findall(r"([a-z_0-9]+)=", body)


def _overlay_template_tokens(overlay_text, start):
    blk = _slice_between(overlay_text, "def _rt_capture(", "    except "
                         "Exception as e:")
    i = blk.index(start)
    j = blk.index("pid={_RT_PID}", i) + len("pid={_RT_PID}")
    return re.findall(r"([a-z_0-9]+)=\{", blk[i:j])


def section_a(bash, tmp, runner_text, overlay_text):
    pats = _census_patterns(runner_text)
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
            want = 1 if (pat != "DRAIN" or key in ("STORE_A", "STORE_B")) \
                else 0
            if pat not in ("DRAIN", "RTX"):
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
    # the r425 zero-count statements: wnobound RETIRED from the emitted
    # reader (only the FAIL-text teaching mentions remain), the boundary
    # keeps its own count
    if "wnobound" in _py_body(runner_text, "RTLINE=$(python3 -c '",
                              "' \"$D/rt_lines.txt\""):
        _die("A: the emitted lineage reader still carries the retired "
             "wnobound state")
    for needle, want in (("RT_STORES_LO=$prev", 1), ("RT_STORES_HI=$prev", 1),
                         ("wnobound", 4), ("uniq -c", 6)):
        if runner_text.count(needle) != want:
            _die("A: the boundary count wiring: {!r} x{} (want {})".format(
                needle, runner_text.count(needle), want))
    print("  A: {} pattern/line rows green -- the census patterns count "
          "exactly the overlay's own line forms; the boundary keeps its "
          "own store count; wnobound retired from the reader".format(
              len(rows)))
    return len(rows)


# ---------------------------------------------------------------------------
# B -- the content-contract classifier over the real bank bytes
# ---------------------------------------------------------------------------
def _contract_fn(runner_text):
    return _fn_block(runner_text, "contract_class() {", "contract_class")


def _cls_bash(bash, tmp, fn, p1, p2, ok1, ok2, cap, tag="churn_class"):
    """the extracted classifier called through REAL bash at the call
    sites' own form (PYOUT=$(contract_class ...)) over record files"""
    d = tempfile.mkdtemp(prefix="r425cls", dir=tmp)
    _wf(os.path.join(d, "p1.txt"), p1 + "\n")
    _wf(os.path.join(d, "p2.txt"), p2 + "\n")
    _wf(os.path.join(d, "ok1.txt"), ok1 + "\n")
    _wf(os.path.join(d, "ok2.txt"), ok2 + "\n")
    synth = os.path.join(d, "s.log")
    _wf(synth, "")
    script = (_head(d, synth) + fn +
              'P1=$(cat "$D/p1.txt"); P2=$(cat "$D/p2.txt")\n'
              'OK1=$(cat "$D/ok1.txt"); OK2=$(cat "$D/ok2.txt")\n'
              'PYOUT=$(contract_class "$P1" "$P2" "$OK1" "$OK2" {} {})\n'
              'printf \'%s\\n\' "$PYOUT"\n'.format(cap, tag))
    out = _run_bash(bash, tmp, script)
    shutil.rmtree(d, ignore_errors=True)
    return out


def _seg(out, idx):
    return [s for s in out.split(" | ")][idx]


def _rep_defs(body):
    return _slice_between(body, "REP_DOM = ", "return dom >= REP_DOM or "
                          "zr < REP_ZR")


def section_b(bash, tmp, runner_text):
    fn = _contract_fn(runner_text)
    inner = _py_body(fn, "python3 -c '", "' \"$1\"")
    if "'" in inner:
        _die("B: the embedded classifier body carries a single quote (the "
             "no-single-quote law)")
    nb = 0
    # THE r424 RECORD AT THE AS-RUN CAP 512: both passes AT the cap, the
    # LAST-digit-run answers 1399 vs 18, BOTH records stating 1400 -- the
    # stated term holds the contract, the cap a recorded covariate
    p1 = _bank_full(P1_424, "CHURN1_FULL")
    p2 = _bank_full(P2_424, "CHURN2_FULL")
    ok1 = _bank_ok(P1_424, "CHURN1")
    ok2 = _bank_ok(P2_424, "CHURN2")
    out = _cls_bash(bash, tmp, fn, p1, p2, ok1, ok2, 512)
    if "contract=HELD cause=- | term=p2-capped" not in out:
        _die("B: the r424 record lost its HELD-at-the-cap class:\n  "
             "{}".format(out))
    if "answer=1399 stated=1400" not in _seg(out, 0) \
            or "answer=18 stated=1400" not in _seg(out, 1):
        _die("B: the r424 stated-answer terms drifted:\n  {}".format(out))
    nb += 1
    # THE PROBE-CAP HEADROOM: the SAME record at the r425 cap 1024 reads
    # p2 COMPLETED (ct=512 < 1024) -- the term flips, the contract never
    out2 = _cls_bash(bash, tmp, fn, p1, p2, ok1, ok2, 1024)
    if "contract=HELD cause=- | term=p2-completed" not in out2:
        _die("B: the r424 record at cap 1024 not HELD-completed:\n  "
             "{}".format(out2))
    nb += 1
    # the r423 record: REPETITION + BROKEN (the class the r423 leg banked)
    q1 = _bank_full(P1_423, "CHURN1_FULL")
    q2 = _bank_full(P2_423, "CHURN2_FULL")
    qok1 = _bank_ok(P1_423, "CHURN1")
    qok2 = _bank_ok(P2_423, "CHURN2")
    out = _cls_bash(bash, tmp, fn, q1, q2, qok1, qok2, 512)
    if "class=REPETITION" not in _seg(out, 1) \
            or "contract=BROKEN cause=repetition-p2+unstated-p2" not in out:
        _die("B: the r423 record lost its repetition class:\n  {}".format(
            out))
    nb += 1
    # the r420 record: SALAD + BROKEN
    r1 = _bank_full(P1_420, "CHURN1_FULL")
    r2 = _bank_full(P2_420, "CHURN2_FULL")
    rok1 = _bank_ok(P1_420, "CHURN1")
    rok2 = _bank_ok(P2_420, "CHURN2")
    out = _cls_bash(bash, tmp, fn, r1, r2, rok1, rok2, 512)
    if "class=SALAD" not in _seg(out, 1) \
            or "contract=BROKEN cause=salad-p2+unstated-p2" not in out:
        _die("B: the r420 record lost its salad class:\n  {}".format(out))
    nb += 1
    # the r394c record: the BASE itself never stated its count
    c1 = _bank_full(P1_394C, "CHURN1_FULL")
    c2 = _bank_full(P2_394C, "CHURN2_FULL")
    cok1 = _bank_ok(P1_394C, "CHURN1")
    cok2 = _bank_ok(P2_394C, "CHURN2")
    out = _cls_bash(bash, tmp, fn, c1, c2, cok1, cok2, 512)
    if "contract=BROKEN cause=unstated-p1 | term=p2-completed" not in out:
        _die("B: the r394c record lost its unstated-p1 class:\n  "
             "{}".format(out))
    nb += 1
    # the r394g rig record: HELD with p2 COMPLETED under the cap
    g1 = _bank_full(P1_394G, "CHURN1_FULL")
    g2 = _bank_full(P2_394G, "CHURN2_FULL")
    gok1 = _bank_ok(P1_394G, "CHURN1")
    gok2 = _bank_ok(P2_394G, "CHURN2")
    out = _cls_bash(bash, tmp, fn, g1, g2, gok1, gok2, 512)
    if "contract=HELD cause=- | term=p2-completed" not in out:
        _die("B: the r394g record lost its HELD-completed class:\n  "
             "{}".format(out))
    nb += 1
    # THE SYNTHETIC DEFECT ARMS: each trips exactly its cause (the green
    # pair states its count through the calibrated cue form "count is N")
    green1 = ("CHURN1_FULL 'The count is 1400 rows and the answer is 1401 "
              "because the header row is included in the tally.'")
    green2 = ("CHURN2_FULL 'Re-counting the same list: the count is 1400 "
              "rows, so the answer is 1401 with the header row included.'")
    okline = ("CHURN1_OK prompt_tokens 100 completion_tokens 512 "
              "finish stop")
    for label, p2rec, want in (
            ("an empty p2 record", "CHURN2_FULL ''",
             "contract=BROKEN cause=empty-p2+unstated-p2"),
            ("a coherent p2 that never states its count",
             "CHURN2_FULL 'Some other reasoning entirely, with no tally "
             "anywhere in it.'", "cause=unstated-p2"),
            ("the stated counts DISAGREE",
             "CHURN2_FULL 'A different tally: the count is 1399 rows "
             "here.'", "cause=answer-split")):
        out = _cls_bash(bash, tmp, fn, green1, p2rec, okline,
                        okline.replace("CHURN1", "CHURN2"), 512)
        if want not in out or "contract=BROKEN" not in out:
            _die("B: the {} arm missed {!r}:\n  {}".format(label, want,
                                                            out))
        nb += 1
    # THE CAP-COVARIATE LAW (the r424 record's own OK form -- no finish
    # field, capped() falls to ct >= cap): the SAME records at ct=512
    # CAP at 512 and COMPLETE under the 1024 headroom -- the term flips,
    # the contract never does; a finish=length record STAYS capped at
    # 1024 (the record's own termination truth outranks the headroom);
    # a genuine early stop (finish stop) stays completed at cap 512
    okplain = ("CHURN1_OK prompt_tokens 100 completion_tokens 512")
    out = _cls_bash(bash, tmp, fn, green1, green2, okplain,
                    okplain.replace("CHURN1", "CHURN2"), 512)
    if "contract=HELD cause=- | term=p2-capped" not in out:
        _die("B: the plain pair at cap 512 not HELD-capped:\n  {}".format(
            out))
    out = _cls_bash(bash, tmp, fn, green1, green2, okplain,
                    okplain.replace("CHURN1", "CHURN2"), 1024)
    if "contract=HELD cause=- | term=p2-completed" not in out:
        _die("B: the plain pair at cap 1024 not HELD-completed (THE "
             "PROBE-CAP HEADROOM):\n  {}".format(out))
    oklen = okline.replace("finish stop", "finish length")
    out = _cls_bash(bash, tmp, fn, green1, green2, oklen,
                    oklen.replace("CHURN1", "CHURN2"), 1024)
    if "contract=HELD cause=- | term=p2-capped" not in out:
        _die("B: the finish-length pair not HELD-capped at cap 1024 (the "
             "record's own termination outranks the headroom):\n  "
             "{}".format(out))
    out = _cls_bash(bash, tmp, fn, green1, green2, okline,
                    okline.replace("CHURN1", "CHURN2"), 512)
    if "contract=HELD cause=- | term=p2-completed" not in out:
        _die("B: the early-stop pair at cap 512 not HELD-completed:\n  "
             "{}".format(out))
    nb += 4
    # THE TWIN LAW: the guard's definitions byte-identical across the
    # classifier's embedded reader and the independent reader
    inner = _py_body(fn, "python3 -c '", "' \"$1\"")
    repg = _py_body(runner_text, "REPG=$(python3 -c '",
                    "' \"$D/churn_pass1.out\" \"$D/churn_pass2.out\"")
    if _rep_defs(inner) != _rep_defs(repg):
        _die("B: the guard definitions drifted between the readers")
    # the independent reader stays CLEAN on the green pair, UNREADABLE on
    # empty records (carried from the r424 record)
    with tempfile.TemporaryDirectory(prefix="r425g1") as td:
        f1 = os.path.join(td, "p1.out")
        f2 = os.path.join(td, "p2.out")
        _wf(f1, green1 + "\n")
        _wf(f2, green2 + "\n")
        rc, out = _run_py(repg, [f1, f2])
        if rc != 0 or "class=CLEAN" not in out:
            _die("B: the guard not CLEAN on the green pair: {!r}".format(
                out))
        _wf(f1, "")
        _wf(f2, "")
        rc, out = _run_py(repg, [f1, f2])
        if "class=UNREADABLE" not in out:
            _die("B: the empty-record class not UNREADABLE: {!r}".format(
                out))
    nb += 2
    # THE CALIBRATION CENSUS: the emitted guard's own rep_guard over
    # EVERY banked *_FULL record (with the r424 bank)
    ns = {}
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
        for fn_ in files:
            if not fn_.endswith(".out"):
                continue
            path = os.path.join(dirpath, fn_)
            try:
                text = _rd(path)
            except OSError:
                continue
            for m in re.finditer(r"^([A-Z0-9]+_FULL) '(.*)'[ \t]*$",
                                 text, re.M):
                nraw += 1
                banks.add(top)
                seen.setdefault(hashlib.md5(
                    m.group(2).encode()).hexdigest(), (m.group(1),
                                                       m.group(2)))
    reps = []
    mx_dom = 0.0
    mn_zr = 9.9
    for h, (_tag, body) in sorted(seen.items()):
        dom, zr = rep_guard(body)
        if dom >= 0.25 or zr < 0.10:
            reps.append((h, dom, zr))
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
             "(want exactly 1, the r423 p2 record): {}".format(len(reps),
                                                               reps))
    if not (CAL_DOM_REP[0] <= reps[0][1] <= CAL_DOM_REP[1]) \
            or not (CAL_ZR_REP[0] <= reps[0][2] <= CAL_ZR_REP[1]):
        _die("B: the one repetition body's metrics {} / {} outside the "
             "bands".format(reps[0][1], reps[0][2]))
    if mx_dom > CAL_DOM_OTHER or mn_zr < CAL_ZR_OTHER:
        _die("B: the corpus margins moved: max_dom={} min_zr={} (pins "
             "{}/{}) -- re-derive the calibration".format(
                 mx_dom, mn_zr, CAL_DOM_OTHER, CAL_ZR_OTHER))
    nb += 1
    print("  B: {} arms green -- the r424 record HELD at the cap with the "
          "stated term (1399/18 answers, 1400/1400 stated), HELD-completed "
          "at cap 1024; the r423 REPETITION + r420 SALAD + r394c "
          "unstated-p1 + r394g HELD records re-classified; 3 defect arms; "
          "the cap covariate flips the term never the contract; the guard "
          "twins byte-identical; the calibration census {} records / {} "
          "banks, 1 repetition body, margins dom<={} zr>={}".format(
              nb, nraw, len(banks), CAL_DOM_OTHER, CAL_ZR_OTHER))
    return nb


def base_close(fn):
    """the classifier body's shell tail close -- retired with the
    PYOUT-extraction form (the function invokes python3 -c directly);
    kept as the no-op guard so the module reads as one piece"""
    return None


# ---------------------------------------------------------------------------
# C -- the rt census + BOTH lineage readers over the real r424 bank bytes
# ---------------------------------------------------------------------------
CENSUS_START = ('docker exec $CNAME grep "\\[r424rt\\]" /root/serve_full.log'
               ' > "$D/rt_lines.txt" 2>/dev/null || true')
CENSUS_END = "# ---- THE LINEAGE GATE"
RTB_CLOSE = ("' \"$D/rt_lines.txt\" \"$D/rt_line_lo.txt\" "
             "\"$D/rt_line_hi.txt\" \"$D/rt_arm_lo.txt\" "
             "\"$D/rt_arm_hi.txt\" \"${RT_STORES_LO:-}\" "
             "\"${RT_STORES_HI:-}\" 2>&1 || true)")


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
            _die("C: the census scenario missed {!r}:\n{}".format(w, out))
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


def _run_lineage(body, d, tots=()):
    return _run_py(body, [os.path.join(d, p) for p in
                          ("rt_lines.txt", "rt_line_lo.txt",
                           "rt_line_hi.txt", "rt_arm_lo.txt",
                           "rt_arm_hi.txt")] + list(tots))


def section_c(bash, tmp, runner_text, r424_text, head):
    # ---- the census block in real bash (carried scenarios) ----
    warm = ("(Worker_TP0 pid=963) [r424rt] store si=0 rows=12 blk=1-2 "
            "zero=0 p1=0 dev=xpu:0 pid=963")
    warm2 = ("(Worker_TP1 pid=1075) [r424rt] store si=0 rows=12 blk=1-2 "
             "zero=0 p1=1 dev=xpu:1 pid=1075")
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
        ["R425_C_RTCOUNT_OK", "R425_C_RTMISS_OK", "GF=0",
         "rt_census store=4_of_4_fm2 load=1_of_1_fm3 rows=12 hit=12 "
         "miss=0 zero_miss=0 distinct_miss=0 off_miss=0 zero_hit=1 "
         "zero_stored=0 srcsum=1 same_block_hit=12 skip=0 rtfail=0 "
         "empty=0 uncounted=0 lines=5"])
    if "R425_C_RTCOUNT: FAIL" in green or "R425_C_RTMISS: FAIL" in green:
        _die("C: the green census scenario tripped a FAIL arm:\n{}".format(
            green))
    scenarios = [
        ("a store without its frozen snapshot", base + [SKIP_ST], 4,
         ["R425_C_RTCOUNT: FAIL", "R425_C_RTMISS: FAIL", "GF=2"]),
        ("a capture that raised", base + [RTFAIL], 4,
         ["R425_C_RTCOUNT: FAIL", "R425_C_RTMISS: FAIL", "GF=2"]),
        ("an armed transfer with an empty valid set", base + [EMPTY], 4,
         ["R425_C_RTCOUNT: FAIL", "R425_C_RTMISS: FAIL", "GF=2"]),
        ("a line form this census cannot read", base + [WEIRD], 4,
         ["R425_C_RTCOUNT: FAIL", "R425_C_RTMISS: FAIL", "GF=2"]),
        ("a transfer without its registry line", base, 5,
         ["R425_C_RTCOUNT: FAIL", "R425_C_RTMISS: FAIL", "GF=2"]),
        ("rows handed back never stored", store_base + [load_m], 4,
         ["R425_C_RTCOUNT_OK", "R425_C_RTMISS: FAIL", "GF=1"]),
        ("hit rows stored at another intra-block position",
         store_base + [load_o], 4,
         ["R425_C_RTCOUNT_OK", "R425_C_RTMISS: FAIL", "GF=1"]),
        ("only all-zero rows matched", store_base + [load_z], 4,
         ["R425_C_RTCOUNT_OK", "R425_C_RTMISS: FAIL", "GF=1"]),
        ("a census/line-form drift on the sums", store_base + [load_d], 4,
         ["R425_C_RTCOUNT_OK", "R425_C_RTMISS: FAIL", "GF=1"]),
    ]
    nc = 1
    for label, lines, fm2, wants in scenarios:
        _census_scenario(bash, tmp, runner_text, head,
                         "".join(x + "\n" for x in lines), fm2, 1, wants)
        nc += 1
    # ---- READER A (the r424 as-run reader) over the REAL bank bytes ----
    for path, want in RT_BANK_MD5S:
        if _md5(path) != want:
            _die("C: the banked rt fixture {} moved (md5 {})".format(
                path, _md5(path)))
    rta = _py_body(r424_text, "RTLINE=$(python3 -c '",
                   "' \"$D/rt_lines.txt\" \"$D/rt_line_lo.txt\" "
                   "\"$D/rt_line_hi.txt\" \"$D/rt_arm_lo.txt\" "
                   "\"$D/rt_arm_hi.txt\" 2>&1 || true)")
    bank_line = _bank_line(MK424, ["rt_lineage window=", "lineage="],
                           "the as-run rt_lineage record")
    rc, out = _run_py(rta, [RT_LINES_424, RT_LO_424, RT_HI_424,
                            RT_ARMLO_424, RT_ARMHI_424])
    if out.strip() != bank_line:
        _die("C: reader A over the real bank bytes != the banked "
             "record:\n  got  {!r}\n  want {!r}".format(out.strip(),
                                                       bank_line))
    if "lineage=UNREADABLE" not in bank_line or "wnobound" not in bank_line:
        _die("C: the banked as-run record lost the UNREADABLE/wnobound "
             "class: {!r}".format(bank_line))
    nc += 1
    # ---- READER B (the zero-count-bound reader) over the SAME bytes ----
    rtb = _py_body(runner_text, "RTLINE=$(python3 -c '", RTB_CLOSE)
    want = ("rt_lineage window=1074:0-20,962:0-20 sig=1 loads=22 "
            "hits=25344 p1=25344 nonp1=0 smin=7 smax=17 early=0 late=0 "
            "wbad=0 ex=[] seq_bad=0 unread=0 nofile=0 sumbad=0 "
            "tbl_extra=0 zdef=2 lineage=IDENTITY")
    rc, out = _run_py(rtb, [RT_LINES_424, RT_LO_424, RT_HI_424,
                            RT_ARMLO_424, RT_ARMHI_424, "0", "40"])
    if out.strip() != want:
        _die("C: reader B over the real bank bytes:\n  got  {!r}\n  want "
             "{!r} -- the zero-count-bound law broke on the r424 "
             "fixture".format(out.strip(), want))
    nc += 1
    # ---- reader B's own defect arms (the new reader states) ----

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
    idd = w963 + a963 + w1075 + a1075
    # tots = each table's OWN row-count sum (the boundary's kept count
    # RT_STORES_LO / RT_STORES_HI cross-checks it per slot: sumbad)
    cases = [
        # (label, stores, loads, lo, hi, arm_lo, arm_hi, tots, wants)
        ("IDENTITY (two workers, warmup + armed window)", idd,
         [ld(963, 12, 12, 8, 11), ld(1075, 4, 4, 2, 5)],
         lo, hi, "1 idle", "0 idle", ("10", "18"),
         ["lineage=IDENTITY", "p1=16", "nonp1=0", "wbad=0", "seq_bad=0",
          "unread=0", "nofile=0", "sumbad=0", "tbl_extra=0", "zdef=0",
          "sig=1", "loads=2", "hits=16", "early=0", "late=0"]),
        ("THE ZERO-COUNT BOUND (the lo table legitimately empty -- the "
         "r424 class FIXED FORWARD)", [st(963, i, 1) for i in range(8)]
         + [st(1075, i, 1) for i in range(4)],
         [ld(963, 8, 8, 0, 7), ld(1075, 4, 4, 0, 3)],
         [], [(8, 963), (4, 1075)], "1 idle", "0 idle", ("0", "12"),
         ["lineage=IDENTITY", "window=1075:0-4,963:0-8", "wbad=0",
          "zdef=2", "sumbad=0", "nofile=0", "unread=0", "seq_bad=0"]),
        ("nofile (the lo table file unreadable)", idd,
         [ld(963, 12, 12, 8, 11)], None, hi, "1 idle", "0 idle",
         ("10", "18"), ["lineage=UNREADABLE", "nofile=1"]),
        ("sumbad (the hi table does not sum to its boundary count)", idd,
         [ld(963, 12, 12, 8, 11)], lo, hi, "1 idle", "0 idle",
         ("10", "9"), ["lineage=UNREADABLE", "sumbad=1"]),
        ("tbl_extra (a table names a worker the registry never saw)", idd,
         [ld(963, 12, 12, 8, 11)], lo, hi + [(6, 999)], "1 idle", "0 idle",
         ("10", "24"), ["lineage=UNREADABLE", "tbl_extra=1"]),
        ("unread (a load form drifted -- no smin)", idd,
         [ld(963, 12, 12, 8, 11).replace(" smin=8", "")],
         lo, hi, "1 idle", "0 idle", ("10", "18"),
         ["lineage=UNREADABLE", "unread=1"]),
        ("FOREIGN (hits an armed store did not carry)", idd,
         [ld(963, 12, 8, 3, 11)], lo, hi, "1 idle", "0 idle",
         ("10", "18"), ["lineage=FOREIGN", "nonp1=4", "early=1"]),
        ("VACUOUS (no hit at all)", idd,
         [ld(963, 0, 0, 8, 11), ld(1075, 0, 0, 2, 5)],
         lo, hi, "1 idle", "0 idle", ("10", "18"),
         ["lineage=VACUOUS", "hits=0"]),
        ("sig=0 (the arm signal never read)", w963 + a963,
         [ld(963, 12, 12, 8, 11)], [(8, 963)], [(12, 963)],
         "0 idle", "0 idle", ("8", "12"),
         ["lineage=UNREADABLE", "sig=0"]),
        ("wbad (the armed indices != the store-line window)", idd,
         [ld(963, 12, 12, 8, 11), ld(1075, 4, 4, 2, 5)], lo,
         [(11, 963), (6, 1075)], "1 idle", "0 idle", ("10", "17"),
         ["lineage=UNREADABLE", "wbad=1"]),
        ("seq_bad (a drifted unarmed store line outside the ordinal)",
         w963 + a963 + [st(963, 11, 0)], [ld(963, 12, 12, 8, 11)],
         [(8, 963)], [(12, 963)], "1 idle", "0 idle", ("8", "12"),
         ["lineage=UNREADABLE", "seq_bad=1"]),
        ("loads=0 (no load events at all)", idd, [],
         lo, hi, "1 idle", "0 idle", ("10", "18"),
         ["lineage=UNREADABLE", "loads=0"]),
        ("the reverse-token pid law (the line's OWN pid, never the "
         "worker prefix)", idd,
         [ld(963, 12, 12, 8, 11).replace(
             "(Worker_TP0 pid=963)", "(Worker_TP1 pid=1075)")],
         lo, hi, "1 idle", "0 idle", ("10", "18"),
         ["lineage=IDENTITY", "wbad=0", "unread=0"]),
    ]
    nreader = 0
    for label, stores, loads, lob, hib, arm_lo, arm_hi, tots, wants in cases:
        d = _lineage_fixture(tmp, "L{}".format(nreader), stores, loads,
                             lob or [], hib, arm_lo, arm_hi)
        if lob is None:
            os.remove(os.path.join(d, "rt_line_lo.txt"))
        rc, out = _run_lineage(rtb, d, tots)
        for w in wants:
            if w not in out:
                _die("C: the reader B case {!r} missed {!r}:\n{}".format(
                    label, w, out))
        nreader += 1
    # ---- the RTL gate case: never green over a broken census ----
    rtl_block = _slice_between(runner_text, "RTLG=$(printf",
                               'case "$MTP_CLS_C:$REP_CLS" in')
    for rtc, cls, want, gf in (
            ("1", "IDENTITY", "R425_C_RTLINE_OK", "GF=0"),
            ("0", "IDENTITY", "R425_C_RTLINE: FAIL", "GF=1"),
            ("1", "FOREIGN", "R425_C_RTLINE: FAIL", "GF=1"),
            ("1", "UNREADABLE", "R425_C_RTLINE: FAIL", "GF=1"),
            ("1", "", "R425_C_RTLINE: FAIL", "GF=1")):
        out = _run_bash(bash, tmp, _head(tmp, os.path.join(tmp, "c0.log"))
                       + 'RTC={} RTLG_CLS="{}" RTLINE="rt_lineage window=NA'
                       ' sig=1 lineage={}"\n'.format(rtc, cls, cls)
                       + rtl_block + '\necho "GF=$GATE_FAIL"\n')
        if want not in out or gf not in out:
            _die("C: the RTL case RTC={} CLS={!r} missed {!r}:\n{}".format(
                rtc, cls, want, out))
        nc += 1
    print("  C: {} census scenarios + reader A byte-equal to the banked "
          "UNREADABLE record + reader B IDENTITY over the SAME bytes "
          "(THE ZERO-COUNT-BOUND LAW) + {} reader-B state cases + 5 RTL "
          "case arms green".format(1 + len(scenarios), nreader))
    return 1 + len(scenarios) + nreader + 5


# ---------------------------------------------------------------------------
# D -- the armed-window boundary + the MTP cases + the class-routed ledger
# ---------------------------------------------------------------------------
def section_d(bash, tmp, runner_text, head):
    bnd = _slice_between(runner_text, "rt_boundary() {", "contract_class() {")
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
                    'echo "STORES_LO=$RT_STORES_LO"\n'
                    'echo "LINE_LO=$(awk "{print \\$1, \\$2}" '
                    '"$D/rt_line_lo.txt" | tr "\\n" ";")"\n')
    for w in ("rt_drain_lo stores=12 polls=4 drain=idle", "arm=1",
              "ARM_LO=1 idle", "STORES_LO=12", "LINE_LO=4 1075;8 963;"):
        if w not in out:
            _die("D: the lo boundary missed {!r}:\n{}".format(w, out))
    nd += 1
    # THE ZERO-COUNT BOUND: an empty serve log -- stores=0, the boundary
    # keeps its own zero, the uniq -c table legitimately EMPTY
    synth = os.path.join(tmp, "d_zero.log")
    _wf(synth, "")
    out = _run_bash(bash, tmp, head(tmp, synth) + stub + bnd +
                    '\nrt_boundary lo "BEFORE pass 1" lower\n'
                    'echo "STORES_LO=$RT_STORES_LO"\n'
                    'echo "EMPTY=$([ -s "$D/rt_line_lo.txt" ] && echo no '
                    '|| echo yes)"\n')
    for w in ("rt_drain_lo stores=0 polls=4 drain=idle", "arm=1",
              "STORES_LO=0", "EMPTY=yes"):
        if w not in out:
            _die("D: the zero-count bound missed {!r}:\n{}".format(w, out))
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
                    'echo "STORES_HI=$RT_STORES_HI"\n'
                    'echo "LINE_HI=$(awk "{print \\$1, \\$2}" '
                    '"$D/rt_line_hi.txt" | tr "\\n" ";")"\n')
    for w in ("rt_drain_hi stores=24 polls=4 drain=idle", "arm=0",
              "ARM_HI=0 idle", "STORES_HI=24", "LINE_HI=8 1075;16 963;"):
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
    mtp = _case_block(runner_text, 'case "$MTP_CLS_C:$REP_CLS" in',
                      "the MTP gate case")
    for cls, rep, want, gf in (
            ("class=RECOVERED", "class=CLEAN", "R425_C_MTPACC_OK", "GF=0"),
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
    # the r425_hypotheses ledger: the verdicts DERIVED from the counts
    ledger = _slice_between(runner_text, "SPFIX=0", "# ---- THE r43 "
                            "PRESENCE")
    green_pre = ("R421_WALK_EC=1 R421_WALK=1 FM2_NULL=0 FM3_NULL=0 "
                 "FM2_NZN=714 FM2_TOT=714 FM3_NZN=22 FM3_TOT=22 "
                 "RTC=1 RTM=1 RT_HITS=714 RT_ROWS=714 RT_LOAD=22 "
                 "RT_ZHIT=0 RT_SZERO=0 RT_MISS=0 RT_MZERO=0 RT_MUNIQ=0 "
                 "RT_MOFF=0 RT_SRCN=1 RT_SBHIT=714 RT_STORE=714 "
                 "RT_SKIP=0 RT_RTF=0 RT_EMPTY=0 RT_UNF=0 "
                 "RTLG=lineage=IDENTITY RTLG_CLS=IDENTITY "
                 "MTP_CLS_C=class=RECOVERED REP_CLS=class=CLEAN "
                 "PYOUT='p1: class=coherent | p2: class=coherent | "
                 "cap=512 dec=11 | contract=HELD cause=- | "
                 "term=p2-completed' MTPCLS='m' REPG='r'\n")
    for label, pre, wants, nots in (
            ("all green (HELD completed)", green_pre,
             ["slot_plan=FIXED", "round_trip=IDENTITY",
              "mtp_acceptance=RECOVERED-CLEAN", "identity_contract=HELD "
              "(p2 coherent", "[HELD]"], []),
            ("HELD at the cap (the covariate recorded)", green_pre
             .replace("term=p2-completed", "term=p2-capped"),
             ["identity_contract=HELD-CAPPED (the content contract held",
              "[HELD-CAPPED]", "a recorded covariate, never a contract "
              "leg"], []),
            ("THE ROUTING FIX: UNREADABLE routes LINEAGE-UNREADABLE, "
             "never FOREIGN", green_pre
             .replace("RTLG_CLS=IDENTITY", "RTLG_CLS=UNREADABLE"),
             ["round_trip=LINEAGE-UNREADABLE",
              "A READER STATE, NEVER A VERDICT ON THE ENGINE"],
             ["round_trip=FOREIGN"]),
            ("VACUOUS names its own state inside the UNREADABLE arm",
             green_pre.replace("RTLG_CLS=IDENTITY", "RTLG_CLS=VACUOUS"),
             ["round_trip=LINEAGE-UNREADABLE", "VACUOUS = no hit at all"],
             ["round_trip=FOREIGN"]),
            ("FOREIGN stays the same-worker class", green_pre
             .replace("RTLG_CLS=IDENTITY", "RTLG_CLS=FOREIGN"),
             ["round_trip=FOREIGN-LINEAGE",
              "THE SAME-WORKER WRONG-OBJECT CLASS"], []),
            ("the wrong-object class at the store", green_pre
             .replace("RTM=1", "RTM=0").replace("RT_MISS=0",
                                                "RT_MISS=3"),
             ["round_trip=BROKEN"], []),
            ("the census not green", green_pre
             .replace("RTC=1", "RTC=0"), ["round_trip=UNRESOLVED"], []),
            ("the walk never engaged", green_pre
             .replace("R421_WALK=1", "R421_WALK=0"),
             ["slot_plan=BROKEN"], []),
            ("the r423 class (REP-INFLATED + OPEN)", green_pre
             .replace("REP_CLS=class=CLEAN", "REP_CLS=class=REPETITION")
             .replace("contract=HELD", "contract=BROKEN"),
             ["mtp_acceptance=REP-INFLATED", "identity_contract=OPEN (the "
              "contract broke", "[OPEN]"], []),
            ("HELD without the walk fix (a run-to-run class, not a "
             "proof)", green_pre.replace("R421_WALK=1", "R421_WALK=0"),
             ["held WITHOUT the walk fix engaged"], [])):
        out = _run_bash(bash, tmp, head(tmp, os.path.join(tmp, "d0.log"))
                        + pre + ledger)
        for w in wants:
            if w not in out:
                _die("D: the ledger case {!r} missed {!r}:\n{}".format(
                    label, w, out))
        for w in nots:
            if w in out:
                _die("D: the ledger case {!r} wrongly carries {!r}:\n"
                     "{}".format(label, w, out))
        nd += 1
    print("  D: {} arms green -- rt_boundary lo/zero-count/hi/flowing "
          "under the stubbed docker (the boundary KEEPS its own count, "
          "the empty table the legitimate zero), the 5 MTP-behind-the-"
          "guard case arms, and the 10 ledger derivations (THE ROUTING "
          "FIX: UNREADABLE routes LINEAGE-UNREADABLE never FOREIGN)".format(
              nd))
    return nd


# ---------------------------------------------------------------------------
# E -- the strict-mode static scan
# ---------------------------------------------------------------------------
NEW_NAMES = [
    # carried r424 names
    "RTPROOF", "RT_ALL", "RT_STORE", "RT_LOAD", "RT_SKIP", "RT_RTF",
    "RT_EMPTY", "RT_UNF", "RT_LPFX", "RT_SPFX", "RT_ROWS", "RT_HITS",
    "RT_MISS", "RT_MZERO", "RT_MUNIQ", "RT_MOFF", "RT_ZHIT", "RT_SRCN",
    "RT_SBHIT", "RT_SZERO", "RTC", "RTM", "RTLINE", "RTLG", "RTLG_CLS",
    "REPG", "REP_CLS", "RT_ARM", "RT_DRAIN", "MTP_CLS_C",
    # r425 names: the boundary counts, the ledger, the covariate classes
    "RT_STORES_LO", "RT_STORES_HI", "RTV", "SPFIX", "SPV", "MTV", "IDV",
    "IDV_CLS", "HELD_TXT", "OPEN_TXT", "PROBE_CAP",
    # r425 names: the dense cell (D)
    "R421D_HOOK", "R421D_WRAP", "R421D_WALK", "R421D_WALK_TOT",
    "R421D_WALK_EC", "R421D_SRCFALL", "R421D_HM_OK", "R421D_HM_BAD",
    "R421D_IDX", "R421D_RAISE", "R421D_HKFAIL", "R421D_ATTRFAIL",
    "D_LIVE", "D_STORE", "D_LOADEV", "D_TB", "GF0", "CELLD_V",
    # r425 names: the gemma cell (E)
    "R421E_HOOK", "R421E_WRAP", "R421E_WALK_TOT", "R421E_RAISE",
    "R421E_HKFAIL", "R421E_ATTRFAIL", "E_LMC", "E_MX", "E_SKIN",
    "E_LIVE", "E_TB", "CELLE_V",
]


def section_e(runner_text):
    bad = []
    for name in NEW_NAMES:
        assigned = None
        flagged = False
        for i, ln in enumerate(runner_text.split("\n"), 1):
            if ln.lstrip().startswith("#"):
                continue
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
def section_f(bash, runner_text, ship_text):
    wires = ((RUNNER, RUNNER_MD5), (SHIP, SHIP_MD5),
             (R424_RUNNER, R424_RUNNER_MD5),
             (OVERLAY, OVERLAY_MD5), (R416, R416_MD5), (PROOF, PROOF_MD5),
             (RTPROOF, RTPROOF_MD5), (DIFF_RUNNER, DIFF_RUNNER_MD5),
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
    # every LOCAL file pin inside the ship == the EMITTED bytes' computed
    # md5 (parse-vs-compute; SERVE_MD5 / SERVE_BAK_MD5 are RIG-SIDE pins
    # with no local file, deliberately excluded)
    files = {"OVERLAY_MD5": (OVERLAY, OVERLAY_MD5),
             "R416_MD5": (R416, R416_MD5),
             "PROOF_MD5": (PROOF, PROOF_MD5),
             "RTPROOF_MD5": (RTPROOF, RTPROOF_MD5),
             "RUNNER_MD5": (RUNNER, RUNNER_MD5)}
    for name, (path, want) in files.items():
        m = re.search(r"^{}=([0-9a-f]{{32}})$".format(name), ship_text,
                      re.M)
        if m is None:
            _die("F: the ship tool carries no {} pin".format(name))
        if m.group(1) != _md5(path) or m.group(1) != want:
            _die("F: the ship's {} pin {} != the emitted md5 {}".format(
                name, m.group(1), _md5(path)))
    # THE THREE LAUNCH WITNESSES one command byte-equal (the ship header
    # line, the ship's echoed launch line, the runner's own header)
    e = [ln for ln in ship_text.split("\n") if
         ln.startswith("echo \"  ssh ")][0]
    payload = e[e.index('"') + 1:e.rindex('"')]
    if not payload.startswith("  ssh "):
        _die("F: the launch payload lost its 2-space lead: {!r}".format(
            payload))
    legdir = re.search(r"^LEGDIR=(\S+)$", ship_text, re.M).group(1)
    want = "#   " + payload[2:].replace("$LEGDIR", legdir)
    hits = [ln for ln in ship_text.split("\n") if ln == want]
    if len(hits) != 1:
        _die("F: the ship header witness {} not exactly once".format(
            want[:60]))
    hits = [ln for ln in runner_text.split("\n") if ln == want]
    if len(hits) != 1:
        _die("F: the runner header witness {} not exactly once".format(
            want[:60]))
    # THE SPLICE-FUSION LAW: the statement boundary at the reader seam
    # (a fused `true)printf` drops the newline -- the census pin + this
    # re-proof; bash -n is blind to the class)
    if "|| true)\nprintf '%s\\n' \"$RTLINE\" | tee -a" not in runner_text:
        _die("F: the reader-seam statement boundary lost its newline")
    if re.search(r"true\)[^ \n]", runner_text):
        fused = re.findall(r"(?m)^.*true\)[^ \n].*$", runner_text)
        legal = [ln for ln in fused
                 if '|| true)" = "3" ]' in ln or "true)]" in ln]
        if len(fused) != len(legal):
            _die("F: a fused statement boundary survived:\n    " +
                 "\n    ".join(set(fused) - set(legal)))
    # the bracket-class liveness probe reads the r425 name, never a stale
    # one
    if "pgrep -fc '[r]425_lmc_cells_p74t.sh'" not in ship_text:
        _die("F: the ship's liveness probe does not read the r425 "
             "bracket-class name")
    for stale in ("[r]424_lmc", "[r]423_lmc", "[r]420_lmc"):
        if stale in ship_text:
            _die("F: the ship's liveness probe names a stale runner")
    if "vllm-arc:v0.30.0-b70-p74t" not in ship_text:
        _die("F: the ship does not pin the p74t image")
    # THE IMAGE-AGNOSTIC LAW, on the IMAGE form (a bare p74s token also
    # rides the proof vehicle's file name + narrative comments -- the
    # IMAGE form is the thing a docker run would read): the retired p74s
    # image NEVER named, the p74t image exactly the header-comment + the
    # IMG= pin (runner x2) / the operative run pin (ship x1)
    for label, text, want_t in (("runner", runner_text, 2),
                                ("ship", ship_text, 1)):
        if text.count("vllm-arc:v0.30.0-b70-p74s"):
            _die("F: a p74s IMAGE form in the {} (the retired image)"
                 .format(label))
        got_t = text.count("vllm-arc:v0.30.0-b70-p74t")
        if got_t != want_t:
            _die("F: the {} carries {} p74t image pins (want {})".format(
                label, got_t, want_t))
    if "R425_LMC_VERDICT" not in runner_text:
        _die("F: the runner never prints its verdict marker")
    # THE MIX DEAD-CODE HONESTY PIN: churn_cell_mixed defined exactly
    # once and NEVER called (the census pins the same count; the PYMIX
    # call site rides inside the defined-but-uncalled function)
    if runner_text.count("churn_cell_mixed") != 1 \
            or "churn_cell_mixed() {" not in runner_text:
        _die("F: the mix-cell honesty pin moved: {} mentions (want "
             "exactly the one definition)".format(
                 runner_text.count("churn_cell_mixed")))
    # the derivation diffs are real udiffs between the named pair
    for diff, a, b in ((DIFF_RUNNER, "tools/ar/r424_lmc_cellc_p74t.sh",
                        "tools/ar/r425_lmc_cells_p74t.sh"),
                       (DIFF_SHIP, "tools/ar/r424_ship_cellc.sh",
                        "tools/ar/r425_ship_cells.sh")):
        head = _rd(diff).split("\n")[:2]
        if head != ["--- a/" + a, "+++ b/" + b]:
            _die("F: the {} derivation header {} != the expected "
                 "pair".format(os.path.basename(diff), head))
    print("  F: {} wires green -- the runner + the ship + the r424 source "
          "+ the four kit files + both derivation diffs at their pinned "
          "md5s; bash -n green on both tools; all 5 local ship pins == "
          "the emitted bytes' computed md5s; the three launch witnesses "
          "byte-equal; the reader-seam statement boundary + the "
          "splice-fusion scan; the bracket-class liveness name + the "
          "image-agnostic law + the verdict marker + the mix dead-code "
          "honesty pin".format(len(wires) + 8))


# ---------------------------------------------------------------------------
# G -- the cell D + cell E surfaces (the unconditional-hook forward gate)
# ---------------------------------------------------------------------------
def _boot_expect(runner_text, boot):
    m = re.search(r'if boot_has "\$D/{}" "([^"]+)"; then'.format(boot),
                  runner_text)
    if m is None:
        _die("G: the {} posture expectation not found".format(boot))
    return m.group(1)


def section_g(bash, tmp, runner_text, head):
    ng = 0
    boot_has = _fn_block(runner_text, "boot_has() {", "boot_has")
    d_exp = _boot_expect(runner_text, "bootD.txt")
    e_exp = _boot_expect(runner_text, "bootE.txt")
    # the pass line: every token on ONE ARC_SERVE_ line; the drifted
    # line refuses
    for label, exp, bad_tok in (("dense", d_exp, "seqs=65"),
                                ("gemma", e_exp, "maxlen=40961")):
        good = "ARC_SERVE_KNOBS " + exp + "\n"
        drift = "ARC_SERVE_KNOBS " + exp.replace(
            [t for t in exp.split() if t.startswith("seqs=")]
            [0] if label == "dense"
            else [t for t in exp.split() if t.startswith("maxlen=")][0],
            bad_tok) + "\n"
        f = os.path.join(tmp, "g_boot{}.txt".format(label))
        _wf(f, good + drift)
        out = _run_bash(bash, tmp, head(tmp, os.path.join(tmp, "g0.log"))
                        + boot_has +
                        'if boot_has "$D/g_boot{lg}.txt" "{e}"; then '
                        'echo "BH_PASS {lg}"; else echo "BH_FAIL {lg}"; '
                        'fi\n'
                        'head -1 "$D/g_boot{lg}.txt" > "$D/g_one.txt"\n'
                        'if boot_has "$D/g_one.txt" "{e}"; then '
                        'echo "BH_ONE_PASS {lg}"; '
                        'else echo "BH_ONE_FAIL {lg}"; fi\n'.format(
                            lg=label, e=exp))
        if "BH_PASS {}".format(label) not in out \
                or "BH_ONE_PASS {}".format(label) not in out:
            _die("G: the {} posture pass line refused:\n{}".format(label,
                                                                   out))
        _wf(f, drift + good)
        out = _run_bash(bash, tmp, head(tmp, os.path.join(tmp, "g0.log"))
                        + boot_has +
                        'head -1 "$D/g_boot{lg}.txt" > "$D/g_one.txt"\n'
                        'if boot_has "$D/g_one.txt" "{e}"; then '
                        'echo "BH_DRIFT_PASS {lg}"; '
                        'else echo "BH_DRIFT_FAIL {lg}"; fi\n'.format(
                            lg=label, e=exp))
        if "BH_DRIFT_FAIL {}".format(label) not in out:
            _die("G: the {} drifted posture line did not refuse:\n"
                 "{}".format(label, out))
        ng += 2
    # the gemma chat battery under a stub curl
    gem = _fn_block(runner_text, "gemma_chat_battery() {",
                    "gemma_chat_battery")
    chat_json = ('{"choices":[{"message":{"content":"Paris is the capital '
                 'of France."},"logprobs":{"content":[{"logprob":-0.25}]},'
                 '"finish_reason":"stop"}]}')
    curl_stub = "curl() {{ printf '%s\\n' '{}'; }}\n".format(chat_json)
    d = os.path.join(tmp, "g_cellE")
    os.makedirs(d, exist_ok=True)
    out = _run_bash(bash, tmp, head(tmp, os.path.join(tmp, "g0.log"))
                    + curl_stub + gem +
                    '\ngemma_chat_battery "{}" gemma4-31b\n'
                    'echo "GF=$GATE_FAIL"\n'
                    'echo "SHA=$([ -f "{cd}/probe.sha256" ] && echo '
                    'yes || echo no)"\n'.format(_posix(d), cd=_posix(d)))
    for w in ("GF=0", "SHA=yes", "PROMPT_OK"):
        if w not in out:
            _die("G: the gemma battery green arm missed {!r}:\n{}".format(
                w, out))
    if out.count("PROMPT_OK") < 3:
        _die("G: the gemma battery printed {} PROMPT_OK (want 3):\n"
             "{}".format(out.count("PROMPT_OK"), out))
    ng += 1
    # the nan-logprob arm
    nan_json = chat_json.replace("-0.25", "NaN")
    out = _run_bash(bash, tmp, head(tmp, os.path.join(tmp, "g0.log"))
                    + "curl() {{ printf '%s\\n' '{}'; }}\n".format(
                        nan_json) + gem +
                    '\ngemma_chat_battery "{}" gemma4-31b\n'
                    'echo "GF=$GATE_FAIL"\n'.format(_posix(d)))
    if "LP_NAN: FAIL" not in out or "GF=1" not in out:
        _die("G: the nan-logprob arm did not refuse:\n{}".format(out))
    ng += 1
    # the empty-answer arm
    empty_json = chat_json.replace(
        "Paris is the capital of France.", "")
    out = _run_bash(bash, tmp, head(tmp, os.path.join(tmp, "g0.log"))
                    + "curl() {{ printf '%s\\n' '{}'; }}\n".format(
                        empty_json) + gem +
                    '\ngemma_chat_battery "{}" gemma4-31b\n'
                    'echo "GF=$GATE_FAIL"\n'.format(_posix(d)))
    if "TEXT_BATTERY: FAIL" not in out or "GF=1" not in out:
        _die("G: the empty-answer arm did not refuse:\n{}".format(out))
    ng += 1
    # ---- the dense r421 census block over a synthetic serve log ----
    dcensus = _slice_between(runner_text, "R421D_HOOK=$(gcount",
                             "# ---- the dense battery")
    dlog_lines = [
        "arc r421: generate_scheduler_kv_cache_config wrapped",
        "ArcXpuPlatform: wheel hook core <- patches.sched_kv_config_handoff OK",
        "(EngineCore pid=4242) INFO LMCache scheduler walk source=handoff "
        "(fa_gidx=3 fa_gidxs=[3] idx_layers=0)",
        "LMCache hybrid mode: attn layers=17 mamba layers=48 "
        "(fa_gidx=3 fa_gidxs=[3] mamba_len=1)",
        "LMCache hybrid mode: attn layers=17 mamba layers=48 "
        "(fa_gidx=3 fa_gidxs=[3] mamba_len=1)",
        "LMCache hybrid mode: attn layers=17 mamba layers=48 "
        "(fa_gidx=3 fa_gidxs=[3] mamba_len=1)",
        "Stored 1024 out of total 2048 tokens",
    ]
    synth = os.path.join(tmp, "g_dserve.log")
    _wf(synth, "".join(x + "\n" for x in dlog_lines))
    out = _run_bash(bash, tmp, head(tmp, synth) + "D_LIVE=1\n" + dcensus +
                    '\necho "GF=$GATE_FAIL"\n')
    for w in ("R425_D_R421HOOK_OK", "R425_D_R421WALK_OK",
              "R425_D_R421QUIET_OK", "r421_census_D hook_ok=1 wrap=1 "
              "walk=1 walk_total=1 walk_enginecore=1 source_fallback=0 "
              "hybrid_ok=3 hybrid_prefix=0 idx_any=0", "GF=0"):
        if w not in out:
            _die("G: the dense census green arm missed {!r}:\n{}".format(
                w, out))
    ng += 1
    # the defect arms: a second walk line + a fallback-source line
    _wf(synth, "".join(x + "\n" for x in dlog_lines +
                       [dlog_lines[2]]))
    out = _run_bash(bash, tmp, head(tmp, synth) + "D_LIVE=1\n" + dcensus +
                    '\necho "GF=$GATE_FAIL"\n')
    if "R425_D_R421WALK: FAIL" not in out or "GF=1" not in out:
        _die("G: the dense double-walk arm did not refuse:\n{}".format(
            out))
    ng += 1
    _wf(synth, "".join(x + "\n" for x in dlog_lines +
                       ["(EngineCore pid=4242) INFO LMCache scheduler "
                        "walk source=scheduler-config (fa_gidx=0 "
                        "fa_gidxs=[] idx_layers=0)"]))
    out = _run_bash(bash, tmp, head(tmp, synth) + "D_LIVE=1\n" + dcensus +
                    '\necho "GF=$GATE_FAIL"\n')
    # the r423 pre-fix class: the fallback line doubles the walk census
    # (total=2) AND fires the quiet gate (source_fallback + the
    # fa_gidx=0 hybrid prefix) -- BOTH gates refuse
    if "R425_D_R421WALK: FAIL" not in out \
            or "R425_D_R421QUIET: FAIL" not in out or "GF=2" not in out:
        _die("G: the dense fallback-source arm did not refuse:\n{}"
             .format(out))
    ng += 1
    # ---- the gemma census block over a synthetic serve log ----
    ecensus = _slice_between(runner_text, "E_LMC=$(gcount 'LMCacheConnector')",
                             "# ---- the certified gemma chat battery")
    elog_lines = [
        "arc r421: generate_scheduler_kv_cache_config wrapped",
        "ArcXpuPlatform: wheel hook core <- patches.sched_kv_config_handoff OK",
        "INFO chat_template_gemma4.jinja loaded",
    ]
    synth = os.path.join(tmp, "g_eserve.log")
    _wf(synth, "".join(x + "\n" for x in elog_lines))
    out = _run_bash(bash, tmp, head(tmp, synth) + "E_LIVE=1\n" + ecensus +
                    '\necho "GF=$GATE_FAIL"\n')
    for w in ("R425_E_LMCOFF_OK", "R425_E_HOOK_OK", "R425_E_QUIET_OK",
              "lmc_lines=0 mx_lines=0 skin_template_lines=1", "GF=0"):
        if w not in out:
            _die("G: the gemma census green arm missed {!r}:\n{}".format(
                w, out))
    ng += 1
    # the defect arm: an LMCacheConnector line under the LMC-off posture
    _wf(synth, "".join(x + "\n" for x in elog_lines +
                       ["INFO LMCacheConnector v1 attached"]))
    out = _run_bash(bash, tmp, head(tmp, synth) + "E_LIVE=1\n" + ecensus +
                    '\necho "GF=$GATE_FAIL"\n')
    if "R425_E_LMCOFF: FAIL" not in out or "GF=1" not in out:
        _die("G: the gemma lmc-on arm did not refuse:\n{}".format(out))
    ng += 1
    # ---- THE REAL CROSS-READS: the extracted patterns over the banked
    # oracle logs (the r417 control log + the r301 g0 boot) ----
    for path in (R417_BOOT, R417_LOG, R301_BOOT, R301_MARK):
        if not os.path.isfile(path):
            _die("G: the banked oracle corpus absent: {}".format(path))
    dpats = {}
    for name in ("R421D_HM_OK", "R421D_WALK"):
        m = re.search(re.escape(name) +
                      r'=\$\(gcount "([^"]+)"\)', runner_text)
        if m is None:
            _die("G: the dense census pattern {} not found".format(name))
        dpats[name] = m.group(1)
    m = re.search(r'D_STORE=\$\(gcount "([^"]+)"\)', runner_text)
    if m is None:
        _die("G: the dense store pattern not found")
    dpats["D_STORE"] = m.group(1)
    m = re.search(r'D_LOADEV=\$\(gcount "([^"]+)"\)', runner_text)
    if m is None:
        _die("G: the dense load pattern not found")
    dpats["D_LOADEV"] = m.group(1)
    # the r417 banked control log at its own oracle counts: hybrid x3,
    # 142 nonzero store lines, ZERO load events (the r425 cell-D record
    # cites these numbers)
    script = [_head(tmp, R417_LOG)]
    for name in ("R421D_HM_OK", "R421D_WALK", "D_STORE", "D_LOADEV"):
        script.append('n=$(grep -c -- "{}" "$SYNTH" 2>/dev/null || true);'
                      '\necho "X_{}=${{n:-0}}"'.format(dpats[name], name))
    out = _run_bash(bash, tmp, "\n".join(script) + "\n")
    for w in ("X_R421D_HM_OK=3", "X_R421D_WALK=0", "X_D_STORE=142",
              "X_D_LOADEV=0"):
        if w not in out:
            _die("G: the r417 cross-read missed {!r}:\n{}".format(w, out))
    ng += 1
    # the r301 g0 boot: the certified gemma LMC-off posture (zero
    # LMCacheConnector, zero MX-backend) + the banked census markers
    epats = {}
    for name, form in (("E_LMC", "'{}'"), ("E_MX", "'{}'"),
                       ("E_SKIN", "'{}'")):
        m = re.search(re.escape(name) + r"=\$\(gcount " +
                      form.format(r"([^']+)") + r"\)", runner_text)
        if m is None:
            _die("G: the gemma census pattern {} not found".format(name))
        epats[name] = m.group(1)
    script = [_head(tmp, R301_BOOT)]
    for name in ("E_LMC", "E_MX", "E_SKIN"):
        script.append('n=$(grep -c -- "{}" "$SYNTH" 2>/dev/null || true);'
                      '\necho "X_{}=${{n:-0}}"'.format(epats[name], name))
    out = _run_bash(bash, tmp, "\n".join(script) + "\n")
    for w in ("X_E_LMC=0", "X_E_MX=0", "X_E_SKIN=2"):
        if w not in out:
            _die("G: the r301 cross-read missed {!r}:\n{}".format(w, out))
    mark = _rd(R301_MARK)
    for w in ("lmcache_lines=0", "skin_template_lines=1"):
        if w not in mark:
            _die("G: the r301 g0 markers lost the census line {!r}"
                 .format(w))
    ng += 1
    # ---- THE LAUNCH-CHAIN LAW (the first r425 leg's convicted class):
    # the env-prefix serve launch must reach bash as ONE logical command.
    # A blank line inside the backslash continuation ORPHANS the prefix
    # (env-with-no-command PRINTS the environment; the serve script then
    # runs BARE at script defaults -- the base image, the arc-test name,
    # the wrong model: cells D + E never booted on their launch) ----
    if re.findall(r"\\\n\n", runner_text):
        _die("G: a blank line follows a backslash continuation (the "
             "orphaned-env class)")
    ng += 1
    for needle in ("ARC_MAXSEQS=64 \\\n    bash $R/serve_arc_b70.sh > "
                   '"$D/bootD.txt" 2>&1',
                   "ARC_TPARSER= \\\n    bash $R/serve_arc_b70.sh > "
                   '"$D/bootE.txt" 2>&1'):
        if runner_text.count(needle) != 1:
            _die("G: the joined launch chain missing: {!r}".format(needle))
    ng += 1
    # the extracted chains EXECUTED in real bash against a stub serve
    # script: the stub must RECEIVE the posture env (the orphan class
    # runs it bare), exactly the expected var set, and its stdout must
    # land in the chain's own redirect
    for bootfile, envout, nvars, wantvars, notvars in (
            ("bootD.txt", "stub_d.env", 10,
             ("ARC_IMAGE=stubimg", "ARC_NAME=arc-stub", "ARC_GRAPH=1",
              "ARC_SPEC=3", "ARC_LMC=1", "ARC_KVDTYPE=fp8_e4m3",
              "ARC_GMU=0.8", "ARC_MAXLEN=262144", "ARC_MNBT=8192",
              "ARC_MAXSEQS=64"),
             ("ARC_MODEL",)),
            ("bootE.txt", "stub_e.env", 15,
             ("ARC_IMAGE=stubimg", "ARC_NAME=arc-stub",
              "ARC_MODEL=/models/gemma4-31b", "ARC_SERVED=gemma4-31b",
              "ARC_QUANT=fp8", "ARC_GMU=0.8", "ARC_GRAPH=1", "ARC_SPEC=0",
              "ARC_LMC=0", "ARC_RPC_TIMEOUT=1200", "ARC_MAXLEN=40960",
              "ARC_FP8=0",
              "ARC_TEMPLATE=/root/build/chat_template_gemma4.jinja",
              "ARC_RPARSER=", "ARC_TPARSER="),
             ())):
        tail = 'bash $R/serve_arc_b70.sh > "$D/{}" 2>&1'.format(bootfile)
        end = runner_text.find(tail)
        start = runner_text.rfind("env ARC_IMAGE=$IMG ARC_NAME=$CNAME \\",
                                  0, end)
        if start < 0 or end < 0:
            _die("G: the {} launch chain not found".format(bootfile))
        chain = runner_text[start:end + len(tail)]
        rdir = os.path.join(tmp, "rstub_" + bootfile)
        ddir = os.path.join(tmp, "dstub_" + bootfile)
        os.makedirs(rdir, exist_ok=True)
        os.makedirs(ddir, exist_ok=True)
        stub = os.path.join(rdir, "serve_arc_b70.sh")
        _wf(stub, "#!/bin/bash\n"
                  "env | grep '^ARC_' | sort > \"$STUB_ENV_OUT\"\n"
                  "echo STUB_RAN\n")
        envpath = os.path.join(tmp, envout)
        script = ("IMG=stubimg\nCNAME=arc-stub\nR={}\nD={}\n"
                  "STUB_ENV_OUT={}\nexport STUB_ENV_OUT\n"
                  "mkdir -p \"$R\" \"$D\"\n{}\necho CHAIN_DONE\n"
                  .format(_posix(rdir), _posix(ddir), _posix(envpath),
                          chain))
        out = _run_bash(bash, tmp, script)
        if "CHAIN_DONE" not in out:
            _die("G: the {} chain did not run to its end:\n{}"
                 .format(bootfile, out))
        if re.search(r"(?m)^ARC_IMAGE=stubimg", out):
            _die("G: the {} chain ORPHANED its env prefix (env printed "
                 "to stdout):\n{}".format(bootfile, out))
        stubenv = _rd(envpath) if os.path.isfile(envpath) else ""
        got_n = len([ln for ln in stubenv.split("\n") if ln.startswith(
            "ARC_")])
        if got_n != nvars:
            _die("G: the {} stub env carries {} ARC_ vars (want {}):\n{}"
                 .format(bootfile, got_n, nvars, stubenv))
        for w in wantvars:
            if w not in stubenv:
                _die("G: the {} stub env missing {!r} (the serve script "
                     "ran bare at defaults):\n{}".format(bootfile, w,
                                                          stubenv))
        for w in notvars:
            if w in stubenv:
                _die("G: the {} stub env unexpectedly carries {!r}:\n{}"
                     .format(bootfile, w, stubenv))
        bootpath = os.path.join(ddir, bootfile)
        bootrd = _rd(bootpath) if os.path.isfile(bootpath) else ""
        if "STUB_RAN" not in bootrd:
            _die("G: the {} redirect did not capture the serve script's "
                 "stdout:\n{}".format(bootfile, bootrd))
        ng += 1
    print("  G: {} arms green -- boot_has pass/refuse on the dense + "
          "gemma postures, the gemma battery green/nan/empty under the "
          "stub curl, the dense census green + double-walk + fallback "
          "arms, the gemma census green + lmc-on arm, the REAL "
          "cross-reads: the r417 control log at hybrid x3 / stores 142 / "
          "loads 0 + the r301 g0 boot at lmc 0 / mx 0 + the banked g0 "
          "census markers, and THE LAUNCH-CHAIN LAW: the blank-line scan "
          "+ the joined-chain census + the extracted D + E chains "
          "EXECUTED in real bash against a stub serve script (the "
          "orphaned-env class the first leg convicted live)".format(ng))
    return ng


# ---------------------------------------------------------------------------
def main():
    for path in (RUNNER, SHIP, GEN, R424_RUNNER, OVERLAY, R416, PROOF,
                 RTPROOF, DIFF_RUNNER, DIFF_SHIP):
        if not os.path.isfile(path):
            _die("absent: {} (run the generator first)".format(path))
    runner_text = _rd(RUNNER)
    ship_text = _rd(SHIP)
    r424_text = _rd(R424_RUNNER)
    overlay_text = _rd(OVERLAY)
    bash = _msys_bash()
    tmp = tempfile.mkdtemp(prefix="r425gates")
    try:
        head = _head
        na = section_a(bash, tmp, runner_text, overlay_text)
        nb = section_b(bash, tmp, runner_text)
        nc = section_c(bash, tmp, runner_text, r424_text, head)
        nd = section_d(bash, tmp, runner_text, head)
        section_e(runner_text)
        section_f(bash, runner_text, ship_text)
        ng = section_g(bash, tmp, runner_text, head)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("R425_GATES_OK: A {} + B {} + C {} + D {} + E {} + F {} + G {} "
          "(the real-bash + real-python oracle over the EMITTED bytes)"
          .format(na, nb, nc, nd, len(NEW_NAMES), 13, ng))
    return 0


if __name__ == "__main__":
    sys.exit(main())
