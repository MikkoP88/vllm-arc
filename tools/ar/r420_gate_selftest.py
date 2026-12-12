#!/usr/bin/env python3
"""r420_gate_selftest.py -- THE SELF-TEST of the r420 runner's NEW gate
surfaces (tools/ar/r420_lmc_cellc_p74s.sh, derived by
tools/ar/r420_make_runner.py from the banked r394i as-run).

A gate is worth what its refusals are worth. Every arm below re-creates
the defect class its gate was born from -- on the DERIVED runner's own
extracted bytes, in REAL bash (the MSYS bash proven by its own
--version, never the WSL shim), never against this tool's own model of
bash or grep:

  A  THE FM GATE PATTERNS vs THE OVERLAY'S REAL LINE FORMAT: every
     clean pattern is EXTRACTED from the derived runner and grepped
     (through the proven bash) against the proof tool's pinned
     exemplars -- the single source of truth, parsed from its bytes
     via the AST (never imported: the proof tool needs torch, and this
     host has none by law): the full-shape clean lines AND the clean
     fragmented lines (n=61) match, and every
     red shape misses (the nz=0 vacuity control, the list form [the
     live form must be ptrs -- the r418 oracle], the RESHAPE-COPY
     refusal, the N3b churn-class EQ+SLICE divergence, the N1a/N4a
     UNREG-READBACK lines, the wrong-strides announce, the announce's
     own failure, the capture fail, the shadow's loud fallback)
  B  THE FM GATE BLOCK IN REAL BASH: the extracted FM2/FM3/FMREG/
     UNREGISTERED gate block runs over a synthetic serve log (the stub
     gcount mirroring the runner's own gcount semantics over a local
     file) -- green over the full-shape AND the fragmented clean
     populations, and each red shape trips exactly its FAIL arm(s)
     and GATE_FAIL
  C  THE MTP DISCRIMINATOR IN REAL BASH: the extracted mtp_class runs
     over synthetic SpecDecoding windows -- the banked calibration
     (p1 native 238-of-426 vs p2 loaded 1-of-1,338) discriminates
     RECOVERED / DEGENERATE / UNRESOLVED with the parsed numbers
  D  THE MTP GATE + HYPOTHESIS LEDGER IN REAL BASH: the extracted
     MTPACC gate + the ledger derive H1/H2/H3/IDV from the counts in
     each class -- RECOVERED lands OK, DEGENERATE and UNRESOLVED land
     FAIL, and the ledger line carries each verdict; the red
     composition lands every FIRED/REFUTED/OPEN arm
  E  THE STRICT-MODE STATIC SCAN: every NEW name the runner reads is
     ASSIGNED before its first read (textual walk, both $NAME and
     ${NAME read forms) -- the r394i unbound-variable death class
  F  THE WIRING: the derived runner + the overlay + the proof exist
     at their pinned md5s, the derivation diff exists, and the runner
     passes bash -n

usage: python tools/ar/r420_gate_selftest.py    -> prints R420_GATES_OK
"""

import ast
import hashlib
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import types

sys.dont_write_bytecode = True

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RUNNER = os.path.join(HERE, "r420_lmc_cellc_p74s.sh")
SHIP = os.path.join(HERE, "r420_ship_cellc.sh")
OVERLAY = os.path.join(HERE, "r420_overlays", "r420_probe_det.py")
PROOF = os.path.join(HERE, "r420_probeproof_p74s.py")
DIFF = os.path.join(HERE, "r420_overlays",
                   "DERIVATION-r420_lmc_cellc_p74s.sh.diff")

OVERLAY_MD5 = "e249f56e1db9ce48e5cafa6ac78c93c6"
PROOF_MD5 = "c79136a8be650be7059fea1a45be73da"

# the synthesized red shapes (the overlay's own line format; every one
# re-creates a defect class the gates must catch -- the N3b/N1a/N4a
# shapes come from the proof tool's own pinned tuples/checks)
FM3_TWIN = ("[fm3] H2D layers=10/11 views=11/11 n=1152 form=ptrs "
            "readback=reg=11/11 slice=10/11 frozen=0/0 nz=1 "
            "blk=150-150of301 fails=['L3 SLICE']")
FMREG_WRONG = ("[fmreg] reg_n=11 shape=(301, 1152, 2, 256) "
               "strides=(589824, 512, 256, 1) fromptr_strides=(589824, "
               "512, 256, 1) pitch0_ratio=1.0000")
FMREG_FAIL = "[fmreg] FROMPTR-FAIL RuntimeError('boom')"
FMCAP = "[fmcap] CAPTURE-FAIL RuntimeError('boom')"


def _die(msg):
    raise SystemExit("R420_GATES_FAIL: " + msg)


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


# the proof tool's pinned exemplar lines, PARSED from its bytes via the
# AST -- never imported (the proof tool imports torch, and this host has
# no local torch by law; the constants are plain implicit-concatenation
# string literals, one Constant node each)
EXEMPLAR_NAMES = ("FM2_150", "FM2_ZERO", "FM2_PLAN", "FM2_LIST",
                  "FM2_COPY", "FMREG", "FM3_150", "FM3_PLAN", "UNREG4",
                  "UNREG_LINE")


def _proof_constants(path, names):
    out = {}
    for node in ast.parse(_rd(path)).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name):
            nm = node.targets[0].id
            if nm in names and isinstance(node.value, ast.Constant) \
                    and isinstance(node.value.value, str):
                out[nm] = node.value.value
    missing = [n for n in names if n not in out]
    if missing:
        _die("the proof tool's exemplar constants not found: {}".format(
            missing))
    return out


def _slice_between(text, start, end):
    i = text.index(start)
    j = text.index(end, i)
    return text[i:j]


def _run_bash(bash, tmp, script, timeout=180):
    path = os.path.join(tmp, "scenario.sh")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(script)
    proc = subprocess.run([bash, "--norc", path], stdin=subprocess.DEVNULL,
                          capture_output=True, timeout=timeout,
                          cwd=tmp, env=dict(os.environ))
    return (proc.stdout + proc.stderr).decode("utf-8", "replace")


# the harness header: the stub gcount mirrors the runner's own gcount
# (grep -c prints 0 and exits 1 on zero matches; ${c:-0} holds the line)
_HARNESS_HEAD = """set -uo pipefail
PY3={py3}
python3() {{ "$PY3" "$@"; }}
GATE_FAIL=0
D={dir}
SYNTH={synth}
touch "$D/markers.txt"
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


# ---------------------------------------------------------------------------
# A -- the FM gate patterns vs the overlay's real line format
# ---------------------------------------------------------------------------
def section_a(bash, runner_text, proof):
    fm_block = _slice_between(runner_text, "FM2_TOT=$(gcount",
                              "MTPCLS=$(mtp_class")
    names = ("FM2_OKN", "FM2_NZN", "FM3_OKN", "FM3_NZN", "FMREG_OK",
             "FMREG_TOT", "FMREG_FAILN", "FMCAPN", "UNREG_C", "UNREGV_C")
    pats = {}
    for name in names:
        m = re.search(re.escape(name) + r'=\$\(gcount "([^"]+)"\)',
                      fm_block)
        if m is None:
            _die("A: the {} pattern not found in the derived runner".format(
                name))
        pats[name] = m.group(1)

    # the red corpus: the proof tool's own pins + this tool's synthesized
    # announce/capture failures (shapes the live log must never carry)
    n3b = ("[fm2] D2H layers=10/11 views=11/11 n=1152 form=ptrs "
           "readback=reg=11/11 slice=10/11 frozen=11/11 nz=1 "
           "blk=150-150of301 fails=['L5 EQ', 'L5 SLICE']")
    n1a = ("[fm2] D2H layers=0/11 views=0/11 n=1152 form=ptrs "
           "readback=reg=0/11 slice=0/11 frozen=0/11 nz=1 "
           "blk=150-150of301 " + proof.UNREG4)
    n4a = ("[fm3] H2D layers=0/11 views=0/11 n=1152 form=ptrs "
           "readback=reg=0/11 slice=0/11 frozen=0/0 nz=1 "
           "blk=74-74of301 " + proof.UNREG4)
    lines = {
        "FM2_150": proof.FM2_150, "FM2_ZERO": proof.FM2_ZERO,
        "FM2_PLAN": proof.FM2_PLAN, "FM2_LIST": proof.FM2_LIST,
        "FM2_COPY": proof.FM2_COPY, "FM3_150": proof.FM3_150,
        "FM3_PLAN": proof.FM3_PLAN, "FMREG": proof.FMREG,
        "UNREG_LINE": proof.UNREG_LINE, "N3B": n3b, "N1A": n1a,
        "N4A": n4a, "FM3_TWIN": FM3_TWIN, "FMREG_WRONG": FMREG_WRONG,
        "FMREG_FAIL": FMREG_FAIL, "FMCAP": FMCAP,
    }
    # pattern -> {line: the expected grep count}; the green lines match
    # the clean patterns (the fragmented n=61 shape included -- the churn
    # corpus emits it), every red shape misses its gate's clean pattern
    want = {
        "FM2_OKN": {"FM2_150": 1, "FM2_PLAN": 1, "FM2_ZERO": 0,
                    "FM2_LIST": 0, "FM2_COPY": 0, "N3B": 0, "N1A": 0},
        "FM2_NZN": {"FM2_150": 1, "FM2_PLAN": 1, "FM2_ZERO": 0,
                    "FM2_LIST": 1, "FM2_COPY": 1, "N3B": 1, "N1A": 1},
        "FM3_OKN": {"FM3_150": 1, "FM3_PLAN": 1, "FM3_TWIN": 0, "N4A": 0},
        "FM3_NZN": {"FM3_150": 1, "FM3_PLAN": 1, "FM3_TWIN": 1, "N4A": 1},
        "FMREG_OK": {"FMREG": 1, "FMREG_WRONG": 0, "FMREG_FAIL": 0},
        "FMREG_TOT": {"FMREG": 1, "FMREG_FAIL": 0},
        "FMREG_FAILN": {"FMREG": 0, "FMREG_FAIL": 1},
        "FMCAPN": {"FMCAP": 1, "FM2_150": 0},
        "UNREG_C": {"UNREG_LINE": 1, "N1A": 0, "FM2_150": 0},
        "UNREGV_C": {"N1A": 1, "N4A": 1, "UNREG_LINE": 0},
    }
    bad = []
    n_greps = 0
    for pname, table in want.items():
        for lname, expect in table.items():
            n_greps += 1
            proc = subprocess.run(
                [bash, "--norc", "-c", "grep -c -- " + shlex.quote(
                    pats[pname])],
                input=lines[lname].encode(), capture_output=True,
                timeout=60)
            got = int(proc.stdout or b"0")
            if got != expect:
                bad.append("{} x {}: grep={} want={}".format(
                    pname, lname, got, expect))
    if bad:
        _die("A: pattern/format mismatches:\n    " + "\n    ".join(bad))
    print("  A: {} gate patterns x {} lines ({} real-bash greps) -- the "
          "clean full-shape + fragmented lines match, every red shape "
          "misses".format(len(pats), len(lines), n_greps))
    return fm_block, pats, lines


# ---------------------------------------------------------------------------
# B -- the FM gate block in real bash over a synthetic serve log
# ---------------------------------------------------------------------------
def section_b(bash, tmp, runner_text, proof, fm_block, lines):
    green = "\n".join([proof.FM2_150, proof.FM2_150, proof.FM3_150,
                       proof.FM3_150, proof.FMREG])
    frag = "\n".join([proof.FM2_PLAN, proof.FM3_PLAN, proof.FMREG])
    # the green companion pair keeps the untouched gates quiet while a
    # red shape isolates one gate (FM3_150 + FMREG)
    comp = "\n" + proof.FM3_150 + "\n" + proof.FMREG
    no_fail = ["R420_C_FM2: FAIL", "R420_C_FM3: FAIL",
               "R420_C_FMREG: FAIL", "R420_C_UNREGISTERED: FAIL"]
    scenarios = [
        # (label, log, must-contain, must-NOT-contain, GATE_FAIL)
        ("GREEN-FULL", green,
         ["R420_C_FM2_OK", "R420_C_FM3_OK", "R420_C_FMREG_OK",
          "R420_C_UNREGISTERED_QUIET"], no_fail, 0),
        ("GREEN-FRAG", frag,
         ["R420_C_FM2_OK", "R420_C_FM3_OK"], no_fail, 0),
        ("FM2-ABSENT", proof.FM3_150 + "\n" + proof.FMREG,
         ["R420_C_FM2: FAIL"], ["R420_C_FM2_OK", "R420_C_FM3: FAIL"], 1),
        ("VACUOUS-nz0", proof.FM2_ZERO + comp,
         ["R420_C_FM2: FAIL"], ["R420_C_FM2_OK"], 1),
        ("LIVE-FORM-LIST", proof.FM2_LIST + comp,
         ["R420_C_FM2: FAIL"], ["R420_C_FM2_OK"], 1),
        ("RESHAPE-COPY", proof.FM2_COPY + comp,
         ["R420_C_FM2: FAIL"], ["R420_C_FM2_OK"], 1),
        ("CHURN-CLASS", lines["N3B"] + comp,
         ["R420_C_FM2: FAIL"], ["R420_C_FM2_OK"], 1),
        ("UNREG-READBACK", lines["N1A"] + comp,
         ["R420_C_FM2: FAIL", "R420_C_UNREGISTERED: FAIL"],
         ["R420_C_FM2_OK", "R420_C_UNREGISTERED_QUIET"], 2),
        ("FM3-LOAD-DIVERGENCE",
         proof.FM2_150 + "\n" + FM3_TWIN + "\n" + proof.FMREG,
         ["R420_C_FM3: FAIL"], ["R420_C_FM3_OK", "R420_C_FM2: FAIL"], 1),
        ("FM3-BLIND", proof.FM2_150 + "\n" + lines["N4A"] + "\n" +
         proof.FMREG,
         ["R420_C_FM3: FAIL", "R420_C_UNREGISTERED: FAIL"],
         ["R420_C_FM3_OK", "R420_C_UNREGISTERED_QUIET"], 2),
        ("FMREG-WRONG-STRIDES",
         proof.FM2_150 + "\n" + proof.FM3_150 + "\n" + FMREG_WRONG,
         ["R420_C_FMREG: FAIL"], ["R420_C_FMREG_OK"], 1),
        ("FMREG-FROMPTR-FAIL",
         proof.FM2_150 + "\n" + proof.FM3_150 + "\n" + FMREG_FAIL,
         ["R420_C_FMREG: FAIL"], ["R420_C_FMREG_OK"], 1),
        ("SHADOW-FALLBACK", green + "\n" + proof.UNREG_LINE,
         ["R420_C_UNREGISTERED: FAIL"],
         ["R420_C_UNREGISTERED_QUIET"], 1),
        ("CAPTURE-FAIL", green + "\n" + FMCAP,
         ["R420_C_FM2: FAIL"], ["R420_C_FM2_OK"], 1),
    ]
    synth = os.path.join(tmp, "serve_synth.log")
    for label, log, want, want_not, gf in scenarios:
        with open(synth, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(log + "\n")
        script = (_head(tmp, synth) + fm_block +
                  '\necho "HARNESS_GATE_FAIL=$GATE_FAIL"\n')
        out = _run_bash(bash, tmp, script)
        for piece in want:
            if piece not in out:
                _die("B {}: the gate never said {!r}; output:\n{}".format(
                    label, piece, out[-2000:]))
        for piece in want_not:
            if piece in out:
                _die("B {}: the gate WRONGLY said {!r}; output:\n{}".format(
                    label, piece, out[-2000:]))
        m = re.search(r"HARNESS_GATE_FAIL=(\d+)", out)
        if m is None or int(m.group(1)) != gf:
            _die("B {}: GATE_FAIL {} != {}: output:\n{}".format(
                label, m.group(1) if m else "ABSENT", gf, out[-2000:]))
        if "Traceback" in out or "unbound variable" in out:
            _die("B {}: the harness itself broke:\n{}".format(
                label, out[-2000:]))
        verdicts = " ".join(sorted(set(re.findall(r"R420_C_[A-Z0-9_]+",
                                                  out)))) or "clean"
        print("  B: {:22s} -> GATE_FAIL={} [{}]".format(
            label, gf, verdicts))
    return len(scenarios)


# ---------------------------------------------------------------------------
# C + D -- the MTP discriminator and the gate + ledger in real bash
# ---------------------------------------------------------------------------
def _spec_lines(pairs):
    return "\n".join(
        "INFO SpecDecoding metrics: Accepted: {} tokens, Drafted: {} tokens"
        .format(a, d) for a, d in pairs) + "\n"


def _mtp_script(tmp, helpers, block, p1, p2, pyout, fm2_okn, unreg_c):
    d = os.path.join(tmp, "d")
    os.makedirs(d, exist_ok=True)
    w1 = os.path.join(d, "spec_win_p1.txt")
    w2 = os.path.join(d, "spec_win_p2.txt")
    for path, pairs in ((w1, p1), (w2, p2)):
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(_spec_lines(pairs))
    pre = ("MTP_S1=100\nMTP_E1=200\nMTP_S2=300\nMTP_E2=400\n"
           "PYOUT='{pyout}'\n"
           "FM2_TOT=2\nFM2_OKN={fm2_okn}\n"
           "UNREG_C={unreg_c}\nUNREGV_C=0\n").format(
               pyout=pyout, fm2_okn=fm2_okn, unreg_c=unreg_c)
    return (_head(d, w1) + helpers + "\n" + pre + block +
            '\necho "HARNESS_GATE_FAIL=$GATE_FAIL"\n')


def sections_cd(bash, tmp, runner_text):
    helpers = _slice_between(runner_text, "logmark() {", "churn_cell() {")
    mtp_block = _slice_between(runner_text, "MTPCLS=$(mtp_class",
                               "# ---- THE r43 PRESENCE")

    # C -- the discriminator itself on the banked calibration shape
    native = [(119, 213), (119, 213)]  # acc 238 / dr 426 -> rate 0.5587
    loaded_collapse = [(1, 569), (0, 569)]  # acc 1 / dr 1138
    cases = [
        ("RECOVERED", native, native,
         ["p1_acc=238 p1_dr=426", "p2_acc=238 p2_dr=426",
          "class=RECOVERED"]),
        ("DEGENERATE", native, loaded_collapse,
         ["p2_acc=1 p2_dr=1138", "class=DEGENERATE"]),
        ("UNRESOLVED-thin", [(5, 10)], native,
         ["p1_acc=5 p1_dr=10", "class=UNRESOLVED"]),
    ]
    for label, p1, p2, want in cases:
        block = ('echo "[$(mtp_class "$D/spec_win_p1.txt" '
                 '"$D/spec_win_p2.txt" 100 100)]"\n')
        out = _run_bash(bash, tmp, _mtp_script(tmp, helpers, block, p1, p2,
                                               "contract=HELD", 2, 0))
        for piece in want:
            if piece not in out:
                _die("C {}: the discriminator never said {!r}; "
                     "output:\n{}".format(label, piece, out[-800:]))
        print("  C: {:16s} -> {}".format(label, want[-1]))

    # D -- the MTP gate + the hypothesis ledger (the pre sets the counts
    # the ledger derives its verdicts from: FM2_TOT/OKN, UNREG_C, PYOUT)
    dcases = [
        ("M-RECOVERED", native, native, "contract=HELD", 2, 0,
         ["R420_C_MTPACC_OK", "H3_mtp_acceptance=CONFIRMED",
          "H1_frozen_snapshot=CLEAN", "H2_registration=COMPLETE",
          "identity_contract=HELD", "r420_hypotheses:"], 0),
        ("M-DEGENERATE", native, loaded_collapse, "contract=HELD", 2, 0,
         ["R420_C_MTPACC: FAIL", "H3_mtp_acceptance=REFUTED",
          "identity_contract=HELD"], 1),
        ("M-UNRESOLVED", [(5, 10)], native, "contract=HELD", 2, 0,
         ["R420_C_MTPACC: FAIL", "H3_mtp_acceptance=UNRESOLVED"], 1),
        ("M-LEDGER-RED", native, loaded_collapse, "p2_class=SALAD", 1, 1,
         ["H1_frozen_snapshot=FIRED", "H2_registration=FIRED",
          "H3_mtp_acceptance=REFUTED", "identity_contract=OPEN"], None),
    ]
    for label, p1, p2, pyout, fm2_okn, unreg_c, want, gf in dcases:
        out = _run_bash(bash, tmp, _mtp_script(
            tmp, helpers, mtp_block, p1, p2, pyout, fm2_okn, unreg_c))
        for piece in want:
            if piece not in out:
                _die("D {}: missing {!r}; output:\n{}".format(
                    label, piece, out[-2000:]))
        if gf is not None:
            m = re.search(r"HARNESS_GATE_FAIL=(\d+)", out)
            if m is None or int(m.group(1)) != gf:
                _die("D {}: GATE_FAIL {} != {}: output:\n{}".format(
                    label, m.group(1) if m else "ABSENT", gf, out[-2000:]))
        print("  D: {:16s} -> {}".format(label, want[0]))
    return len(cases), len(dcases)


# ---------------------------------------------------------------------------
# E -- the strict-mode static scan: assigned before first read
# ---------------------------------------------------------------------------
NEW_NAMES = [
    "MTP_S1", "MTP_E1", "MTP_S2", "MTP_E2", "MTPCLS", "MTP_CLS_C",
    "H1V", "H2V", "H3V", "IDV", "UNREG_C", "UNREGV_C", "FM2_NZN",
    "FM3_NZN", "FMREG_TOT", "FMREG_OK", "FMREG_FAILN", "FMCAPN",
    "FMSKIPN", "FMRTN", "R416_DET", "R416_DET_MD5", "PROOF",
    "PROOF_MD5", "OVERLAY_DET", "OVERLAY_DET_MD5", "XFER_MD5",
    "KITMD5_D", "OMD", "RMD", "PMD", "CHURN_CUM", "CHURN_CUM_C",
    "STORES1_C", "LOADS0_C", "LOADS2_C",
]


def section_e(runner_text):
    bad = []
    for name in NEW_NAMES:
        assigned = None
        flagged = False
        for i, ln in enumerate(runner_text.split("\n"), 1):
            if ln.lstrip().startswith("#"):
                continue
            # the assignment forms: line start, after ;/&&/||, and the
            # case-arm terminators ") NAME=" / "*) NAME="
            if re.search(r"(?:^|;|&&|\|\||[)&])\s*(?:local\s+)?" +
                         re.escape(name) + r"=", ln) and assigned is None:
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
    print("  E: all {} new names assigned before first read".format(
        len(NEW_NAMES)))


# ---------------------------------------------------------------------------
# F -- the wiring
# ---------------------------------------------------------------------------
def section_f(bash, runner_text):
    for path, md5r in ((OVERLAY, OVERLAY_MD5), (PROOF, PROOF_MD5)):
        if not os.path.isfile(path):
            _die("F: {} absent".format(path))
        got = _md5(path)
        if got != md5r:
            _die("F: {} md5 {} != {}".format(path, got, md5r))
    for path in (RUNNER, SHIP, DIFF):
        if not os.path.isfile(path):
            _die("F: {} absent".format(path))
    for path, label in ((RUNNER, "runner"), (SHIP, "ship tool")):
        proc = subprocess.run([bash, "--norc", "-c",
                               "bash -n " + shlex.quote(_posix(path))],
                              stdin=subprocess.DEVNULL, capture_output=True,
                              timeout=60)
        if proc.returncode != 0:
            _die("F: bash -n failed on the {}:\n{}".format(
                label, proc.stderr.decode("utf-8", "replace")))
    print("  F: the runner (md5 {}, {} lines) + the overlay + the proof "
          "+ the ship tool + the derivation diff all in place; bash -n "
          "green".format(_md5(RUNNER), runner_text.count("\n") + 1))


def main():
    for path in (RUNNER, OVERLAY, PROOF):
        if not os.path.isfile(path):
            _die("absent: {} (run the generators first)".format(path))
    runner_text = _rd(RUNNER)
    proof = types.SimpleNamespace(
        **_proof_constants(PROOF, EXEMPLAR_NAMES))
    bash = _msys_bash()
    tmp = tempfile.mkdtemp(prefix="r420gates")
    try:
        fm_block, pats, lines = section_a(bash, runner_text, proof)
        nb = section_b(bash, tmp, runner_text, proof, fm_block, lines)
        nc, nd = sections_cd(bash, tmp, runner_text)
        section_e(runner_text)
        section_f(bash, runner_text)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("R420_GATES_OK: A {} + B {} + C {} + D {} + E {} + F 1 "
          "(the real-bash oracle: {} MSYS-bash scenario runs)".format(
              len(pats), nb, nc, nd, len(NEW_NAMES), nb + nc + nd))
    return 0


if __name__ == "__main__":
    sys.exit(main())
