#!/usr/bin/env python3
"""r423_gate_selftest.py -- THE SELF-TEST of the r423 runner's NEW gate
surfaces (tools/ar/r423_lmc_cellc_p74t.sh, derived by
tools/ar/r423_make_runner.py from the banked r420 as-run).

A gate is worth what its refusals are worth. Every arm below re-creates
the defect class its gate was born from -- on the DERIVED runner's own
extracted bytes, in REAL bash (the MSYS bash proven by its own
--version, never the WSL shim), never against this tool's own model of
bash or grep:

  A  THE GATE PATTERNS vs THE REAL LINE FORMS: the r421 walk/hook/wrap/
     hybrid/idx patterns and the corrected FM census patterns are
     EXTRACTED from the derived runner and grepped (through the proven
     bash) against REAL bank bytes -- the r420 live serve log's own
     convicted shapes (the EngineCore buggy hybrid/idx lines), the r420
     bank's FM capture lines (a clean null-block label, the N3B
     concurrent-writer pair, a block-0 load), the r421 replay's fixed
     walk + wrap lines, the r422 bank's in-image hook-OK marker --
     plus the composed red forms (the scheduler-config fallback walk,
     both hook FAILED lines, the fail-loud raise/attach classes) and
     the proof tool's pinned exemplars (parsed from its bytes via the
     AST, never imported): every green form matches exactly once and
     every red shape hits exactly its red pattern and misses the green
  B  THE r421 GATE BLOCK + BOOT CENSUS IN REAL BASH: the extracted
     census + R421HOOK/R421WALK/R421QUIET gates run over synthetic
     serve logs (the stub gcount + the stub docker exec mirroring the
     runner's own forms) -- green fires all three OK gates, and each
     defect class trips exactly its FAIL arm(s) and GATE_FAIL; the
     boot census is proven a CAPTURE POINT (the pre-fix hybrid shape
     is COUNTED at boot and never gates)
  C  THE FM GATES UNDER THE CORRECTED CENSUS LAW IN REAL BASH: the
     SEAM/CLN/N3B/NZN/NULL census with the post-read EXHAUSTIVE check
     -- green over the proof's fixed-leg shapes, green WITH the banked
     N3B concurrent-writer class, and RED over THE REAL r420 BANK
     CORPUS (clean=712 of 714 but nullblk=368 -- the r421 conviction's
     368 wrong-slot store events -- + nz=346: the census the r420
     leg's embedded nz=1 pattern hid as 344/714), and every
     null/vacuous/plan-span/list/copy/absent/fmreg/fallback shape
     trips exactly its FAIL arm
  D  THE MTP DISCRIMINATOR + THE r423 HYPOTHESIS LEDGER IN REAL BASH:
     the extracted mtp_class discriminates RECOVERED/DEGENERATE/
     UNRESOLVED over synthetic SpecDecoding windows, and the extracted
     ledger derives slot_plan/mtp_acceptance/identity_contract from
     the counts -- SPFIX=1 only over the green slot-plan counts, and
     every verdict arm lands
  E  THE STRICT-MODE STATIC SCAN: every NEW name the runner reads is
     ASSIGNED before its first read (the r394i unbound-variable death
     class)
  F  THE WIRING: the runner + the ship tool + the r420 overlay + the
     r416 control + the offline proof at their pinned md5s, both
     derivation diffs in place, bash -n green on both tools, the
     ship's RUNNER_MD5 pin == the EMITTED runner's computed md5, the
     ship's liveness probe reading the NEW bracket-class name (the
     wrap-blind rename law), and the p74s token confined to the
     image-agnostic proof vehicle's own name

usage: python tools/ar/r423_gate_selftest.py    -> prints R423_GATES_OK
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

sys.dont_write_bytecode = True

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RUNNER = os.path.join(HERE, "r423_lmc_cellc_p74t.sh")
SHIP = os.path.join(HERE, "r423_ship_cellc.sh")
OVERLAY = os.path.join(HERE, "r420_overlays", "r420_probe_det.py")
R416 = os.path.join(HERE, "r416_overlays", "r416_probe_det.py")
PROOF = os.path.join(HERE, "r420_probeproof_p74s.py")
DIFF_RUNNER = os.path.join(HERE, "r423_overlays",
                           "DERIVATION-r423_lmc_cellc_p74t.sh.diff")
DIFF_SHIP = os.path.join(HERE, "r423_overlays",
                         "DERIVATION-r423_ship_cellc.sh.diff")
# the REAL bank bytes (tracked, force-added): the exemplar corpus. The
# banks are part of the tree -- a moved corpus dies loudly below
SERVE = os.path.join(ROOT, "results", "2026-12-12-p77-r420-lmc-cellc",
                     "serveC_final.log")
FMBANK = os.path.join(ROOT, "results", "2026-12-12-p77-r420-lmc-cellc",
                      "fm_capture_lines.txt")
A14LOG = os.path.join(ROOT, "results", "2026-12-12-p77-r421-sched-slotplan",
                      "attempts", "run_a14.log")
CTLBLOG = os.path.join(ROOT, "results", "2026-12-12-p77-r421-sched-slotplan",
                       "attempts", "ctl_b.log")

RUNNER_MD5 = "5613384de7cdbcaa99f8ff55b9a045b2"
SHIP_MD5 = "29a8007629311e5655e3a27ee3739072"
OVERLAY_MD5 = "e249f56e1db9ce48e5cafa6ac78c93c6"
R416_MD5 = "eb7a54157215e5c90bc9b72cd5237bbe"
PROOF_MD5 = "c79136a8be650be7059fea1a45be73da"
DIFF_RUNNER_MD5 = "4cc44133cab4dd10d03b2507c302d538"
DIFF_SHIP_MD5 = "992323fb7067cb271cff4372e4afe7ba"

# the composed red forms: the platform's own logger formats (platform.py
# "wheel hook %s <- patches.%s FAILED: %r" / its in-place twin), the
# adapter's fail-loud raise and the hook's attach failure (their exact
# message prefixes, grep-pinned), and the r420 selftest's synthesized
# announce/capture shapes -- every one re-creates a defect class the
# gates must catch; the HOOK_OK marker is the r422 bank's own in-image
# assert line, byte-identical
HOOK_OK = ("ArcXpuPlatform: wheel hook core <- "
           "patches.sched_kv_config_handoff OK")
HOOK_FAIL = ("ArcXpuPlatform: wheel hook core <- "
             "patches.sched_kv_config_handoff FAILED: RuntimeError('boom')")
HOOK_FAIL2 = ("ArcXpuPlatform: in-place wheel hook core <- "
              "patches.sched_kv_config_handoff FAILED: RuntimeError('boom')")
RAISE = ("ValueError: arc r421: LMCache scheduler-role walk classified 22 "
         "idx layers but NO full-attention group, and the walked config "
         "holds no UniformTypeKVCacheSpecs wrapper -- the walk consumed "
         "the FLATTENED scheduler config (the exact pre-r421 state)")
ATTACH = ("RuntimeError: arc r421: sched_kv_config_handoff could not "
          "attach arc_worker_kv_cache_config to the scheduler "
          "KVCacheConfig (AttributeError('arc_worker_kv_cache_config')) "
          "-- the lmcint scheduler walk would use the FLATTENED config "
          "and misaddress every attention transfer")
FM3_TWIN = ("[fm3] H2D layers=10/11 views=11/11 n=1152 form=ptrs "
            "readback=reg=11/11 slice=10/11 frozen=0/0 nz=1 "
            "blk=150-150of301 fails=['L3 SLICE']")
FMREG_WRONG = ("[fmreg] reg_n=11 shape=(301, 1152, 2, 256) "
               "strides=(589824, 512, 256, 1) fromptr_strides=(589824, "
               "512, 256, 1) pitch0_ratio=1.0000")
FMREG_FAIL = "[fmreg] FROMPTR-FAIL RuntimeError('boom')"
FMCAP = "[fmcap] CAPTURE-FAIL RuntimeError('boom')"


def _die(msg):
    raise SystemExit("R423_GATES_FAIL: " + msg)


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


def _reprefix(line, marker, prefix):
    """a real bank line re-seated on another process prefix (the live
    EngineCore logger form): prefix + the line's body from the marker on"""
    return prefix + line[line.index(marker):]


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
# and the stub docker exec mirrors the runner's own census capture (the
# LAST argument -- /root/serve_full.log -- becomes the synth log; the
# caller's redirection stands)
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


# ---------------------------------------------------------------------------
# A -- the gate patterns vs the real line forms
# ---------------------------------------------------------------------------
R421_PAT_NAMES = ("R421_HOOK", "R421_WRAP", "R421_WALK_TOT", "R421_WALK",
                  "R421_WALK_EC", "R421_SRCFALL", "R421_HM_OK",
                  "R421_HM_BAD", "R421_IDX11", "R421_IDX22", "R421_RAISE",
                  "R421_HKFAIL", "R421_ATTRFAIL")
FM_PAT_NAMES = ("FM2_TOT", "FM2_SEAM", "FM2_CLN", "FM2_N3B", "FM2_NZN",
                "FM2_NULL", "FM3_TOT", "FM3_CLN", "FM3_NZN", "FM3_NULL",
                "FMCAPN", "FMSKIPN", "FMRTN")
FMREG_PAT_NAMES = ("FMREG_TOT", "FMREG_OK", "FMREG_FAILN")
UNREG_PAT_NAMES = ("UNREG_C", "UNREGV_C")


def _extract_patterns(block, names, label):
    pats = {}
    for name in names:
        m = re.search(re.escape(name) + r'=\$\(gcount "([^"]+)"\)', block)
        if m is None:
            _die("{}: the {} pattern not found in the derived "
                 "runner".format(label, name))
        pats[name] = m.group(1)
    return pats


def _build_lines(proof):
    """the exemplar corpus: REAL bank bytes wherever a real form exists
    (the r420 live convicted shapes, the r420 FM capture lines, the r421
    replay's fixed lines), the proof tool's pins, and the composed red
    forms -- every composed line built FROM a real body at a documented
    seam (a re-seat on the live process prefix, or the adapter's own
    alternative source string)"""
    walk = _bank_line(A14LOG, ["LMCache scheduler walk source=handoff"],
                      "r421 fixed walk")
    wrap = _bank_line(A14LOG,
                      ["generate_scheduler_kv_cache_config wrapped"],
                      "r421 wrap")
    w_hyb = _bank_line(SERVE, ["(Worker_TP0", "hybrid mode: "
                               "attn layers=11 mamba layers=31 (fa_gidx=5"],
                       "worker fixed hybrid")
    w_idx = _bank_line(SERVE, ["(Worker_TP0", "idx layers: 11 "],
                       "worker fixed idx")
    ec_hyb_bug = _bank_line(SERVE, ["(EngineCore pid=",
                                     "hybrid mode: attn layers=0"],
                            "EngineCore buggy hybrid")
    ec_idx_bug = _bank_line(SERVE, ["(EngineCore pid=", "idx layers: 22"],
                            "EngineCore buggy idx")
    ctl_hyb_bug = _bank_line(CTLBLOG, ["hybrid mode: attn layers=0"],
                             "ctl_b buggy hybrid")
    ctl_idx_bug = _bank_line(CTLBLOG, ["idx layers: 22"], "ctl_b buggy idx")
    fm2_cln0 = _bank_line(FMBANK, ["[fm2] D2H layers=11/11 views=11/11 "
                                   "n=1152 form=ptrs readback=reg=11/11 "
                                   "slice=11/11 frozen=11/11 nz=0 "
                                   "blk=0-0of301 fails=[]"],
                          "bank clean null-block fm2")
    fm2_n3b = _bank_line(FMBANK, ["[fm2]", "fails=['"],
                         "bank concurrent-writer fm2")
    fm3_cln0 = _bank_line(FMBANK, ["[fm3] H2D layers=11/11 views=11/11 "
                                   "n=1152 form=ptrs readback=reg=11/11 "
                                   "slice=11/11 frozen=0/0 nz=0 "
                                   "blk=0-0of301 fails=[]"],
                          "bank clean block-0 fm3")
    n1a = ("[fm2] D2H layers=0/11 views=0/11 n=1152 form=ptrs "
           "readback=reg=0/11 slice=0/11 frozen=0/11 nz=1 "
           "blk=150-150of301 " + proof["UNREG4"])
    n4a = ("[fm3] H2D layers=0/11 views=0/11 n=1152 form=ptrs "
           "readback=reg=0/11 slice=0/11 frozen=0/0 nz=1 "
           "blk=74-74of301 " + proof["UNREG4"])
    return {
        # the r421 forms (the replay's own lines + the live re-seats)
        "A14_WALK": walk,
        "EC_WALK": "(EngineCore pid=718) " + walk,
        "WALK_WORKER": "(Worker_TP0 pid=963) " + walk,
        "WALK_FALLBACK": "(EngineCore pid=718) " + walk.replace(
            "source=handoff", "source=scheduler-config"),
        "A14_WRAP": wrap,
        "HOOK_OK": HOOK_OK, "HOOK_FAIL": HOOK_FAIL,
        "HOOK_FAIL2": HOOK_FAIL2, "RAISE": RAISE, "ATTACH": ATTACH,
        "W_HYB_FIX": w_hyb,
        "EC_HYB_FIX": _reprefix(w_hyb, "LMCache hybrid mode:",
                                "(EngineCore pid=718) "),
        "EC_HYB_BUG": ec_hyb_bug, "CTL_HYB_BUG": ctl_hyb_bug,
        "W_IDX_FIX": w_idx,
        "EC_IDX_FIX": _reprefix(w_idx, "LMCache compressed idx layers:",
                                "(EngineCore pid=718) "),
        "EC_IDX_BUG": ec_idx_bug, "CTL_IDX_BUG": ctl_idx_bug,
        # the FM forms (the proof's pins + the bank's own real labels)
        "FM2_150": proof["FM2_150"], "FM2_ZERO": proof["FM2_ZERO"],
        "FM2_PLAN": proof["FM2_PLAN"], "FM2_LIST": proof["FM2_LIST"],
        "FM2_COPY": proof["FM2_COPY"], "FM3_150": proof["FM3_150"],
        "FM3_PLAN": proof["FM3_PLAN"], "FMREG": proof["FMREG"],
        "UNREG_L": proof["UNREG_LINE"], "FM2_CLN0": fm2_cln0,
        "FM2_N3B": fm2_n3b, "FM3_CLN0": fm3_cln0, "N1A": n1a,
        "N4A": n4a, "FM3_TWIN": FM3_TWIN, "FMREG_WRONG": FMREG_WRONG,
        "FMREG_FAIL": FMREG_FAIL, "FMCAP": FMCAP,
    }


# the want-table: (pattern, line, count) -- every cell derived from the
# real form (the measured bank census: TOT=714 SEAM=714 CLN=712 N3B=2
# NZN=346 NULL=368; fm3 22/22/2/20) or from the composed half, verified
# through the real bash at run time
A_WANT = [
    # the r421 gates -- the green forms
    ("R421_HOOK", "HOOK_OK", 1), ("R421_WRAP", "A14_WRAP", 1),
    ("R421_WALK_TOT", "A14_WALK", 1), ("R421_WALK_TOT", "EC_WALK", 1),
    ("R421_WALK_TOT", "WALK_WORKER", 1),
    ("R421_WALK_TOT", "WALK_FALLBACK", 1),
    ("R421_WALK", "A14_WALK", 1), ("R421_WALK", "EC_WALK", 1),
    ("R421_WALK", "WALK_WORKER", 1),
    ("R421_WALK_EC", "EC_WALK", 1), ("R421_HM_OK", "W_HYB_FIX", 1),
    ("R421_HM_OK", "EC_HYB_FIX", 1), ("R421_IDX11", "W_IDX_FIX", 1),
    ("R421_IDX11", "EC_IDX_FIX", 1),
    # ... and the red shapes: each hits exactly its red pattern
    ("R421_HOOK", "HOOK_FAIL", 0), ("R421_HOOK", "HOOK_FAIL2", 0),
    ("R421_HKFAIL", "HOOK_FAIL", 1), ("R421_HKFAIL", "HOOK_FAIL2", 1),
    ("R421_HKFAIL", "HOOK_OK", 0), ("R421_HKFAIL", "ATTACH", 0),
    ("R421_WALK", "WALK_FALLBACK", 0), ("R421_WALK", "EC_HYB_FIX", 0),
    ("R421_WALK_EC", "A14_WALK", 0), ("R421_WALK_EC", "WALK_WORKER", 0),
    # the EC term counts ANY walk line on the EngineCore process (the
    # source discriminator is the SRCFALL term), so the EC-prefixed
    # fallback walk legitimately matches it
    ("R421_WALK_EC", "WALK_FALLBACK", 1),
    ("R421_WALK_EC", "EC_HYB_FIX", 0),
    ("R421_SRCFALL", "WALK_FALLBACK", 1), ("R421_SRCFALL", "EC_WALK", 0),
    ("R421_SRCFALL", "A14_WALK", 0),
    ("R421_HM_BAD", "EC_HYB_BUG", 1), ("R421_HM_BAD", "CTL_HYB_BUG", 1),
    ("R421_HM_BAD", "W_HYB_FIX", 0), ("R421_HM_BAD", "EC_HYB_FIX", 0),
    ("R421_HM_BAD", "EC_IDX_BUG", 0), ("R421_HM_BAD", "RAISE", 0),
    ("R421_HM_OK", "EC_HYB_BUG", 0), ("R421_HM_OK", "CTL_HYB_BUG", 0),
    ("R421_IDX22", "EC_IDX_BUG", 1), ("R421_IDX22", "CTL_IDX_BUG", 1),
    ("R421_IDX22", "W_IDX_FIX", 0), ("R421_IDX22", "EC_IDX_FIX", 0),
    ("R421_IDX11", "EC_IDX_BUG", 0), ("R421_IDX11", "CTL_IDX_BUG", 0),
    ("R421_RAISE", "RAISE", 1), ("R421_RAISE", "ATTACH", 0),
    ("R421_RAISE", "A14_WALK", 0),
    ("R421_ATTRFAIL", "ATTACH", 1), ("R421_ATTRFAIL", "RAISE", 0),
    ("R421_ATTRFAIL", "HOOK_FAIL", 0),
    ("R421_WRAP", "HOOK_OK", 0),
    # the corrected FM census -- the green forms (the proof's pins)
    ("FM2_TOT", "FM2_150", 1), ("FM2_TOT", "FM2_ZERO", 1),
    ("FM2_TOT", "FM2_PLAN", 1), ("FM2_TOT", "FM2_LIST", 1),
    ("FM2_TOT", "FM2_COPY", 1), ("FM2_TOT", "N1A", 1),
    ("FM2_SEAM", "FM2_150", 1), ("FM2_SEAM", "FM2_ZERO", 1),
    ("FM2_SEAM", "FM2_PLAN", 1), ("FM2_SEAM", "FM2_LIST", 0),
    ("FM2_SEAM", "FM2_COPY", 0), ("FM2_SEAM", "N1A", 0),
    ("FM2_CLN", "FM2_150", 1), ("FM2_CLN", "FM2_ZERO", 1),
    ("FM2_CLN", "FM2_PLAN", 1), ("FM2_CLN", "FM2_LIST", 0),
    ("FM2_CLN", "FM2_COPY", 0), ("FM2_CLN", "N1A", 0),
    ("FM2_NZN", "FM2_150", 1), ("FM2_NZN", "FM2_PLAN", 1),
    ("FM2_NZN", "FM2_LIST", 1), ("FM2_NZN", "FM2_COPY", 1),
    ("FM2_NZN", "N1A", 1),
    ("FM3_TOT", "FM3_150", 1), ("FM3_TOT", "FM3_PLAN", 1),
    ("FM3_TOT", "FM3_CLN0", 1), ("FM3_TOT", "N4A", 1),
    ("FM3_TOT", "FM2_150", 0),
    ("FM3_CLN", "FM3_150", 1), ("FM3_CLN", "FM3_PLAN", 1),
    ("FM3_CLN", "FM3_CLN0", 1), ("FM3_CLN", "N4A", 0),
    ("FM3_CLN", "FM2_CLN0", 0),
    ("FM3_NZN", "FM3_150", 1), ("FM3_NZN", "FM3_PLAN", 1),
    ("FM3_NZN", "N4A", 1), ("FM3_NZN", "FM3_CLN0", 0),
    # ... the REAL bank labels (the r421 conviction in the census's own
    # numbers: the clean lines ARE null-block lines -- CLN and NULL are
    # separate terms by design)
    ("FM2_TOT", "FM2_CLN0", 1), ("FM2_TOT", "FM2_N3B", 1),
    ("FM2_SEAM", "FM2_CLN0", 1), ("FM2_SEAM", "FM2_N3B", 1),
    ("FM2_CLN", "FM2_CLN0", 1), ("FM2_CLN", "FM2_N3B", 0),
    ("FM2_N3B", "FM2_N3B", 1), ("FM2_N3B", "FM2_150", 0),
    ("FM2_N3B", "FM2_CLN0", 0), ("FM2_N3B", "N1A", 0),
    ("FM2_N3B", "FM2_COPY", 0),
    ("FM2_NZN", "FM2_CLN0", 0), ("FM2_NZN", "FM2_ZERO", 0),
    ("FM2_NZN", "FM3_150", 0),
    ("FM2_NULL", "FM2_CLN0", 1), ("FM2_NULL", "FM2_ZERO", 1),
    ("FM2_NULL", "FM2_PLAN", 1), ("FM2_NULL", "FM2_150", 0),
    ("FM2_NULL", "FM2_N3B", 0), ("FM2_NULL", "FM3_CLN0", 0),
    ("FM2_NULL", "FM3_150", 0),
    ("FM3_NULL", "FM3_CLN0", 1), ("FM3_NULL", "FM3_PLAN", 1),
    ("FM3_NULL", "FM3_150", 0), ("FM3_NULL", "FM2_ZERO", 0),
    ("FM3_NULL", "FM2_CLN0", 0), ("FM3_TOT", "FMREG", 0),
    # ... the announce/fallback/capture shapes
    ("FMREG_TOT", "FMREG", 1), ("FMREG_TOT", "FMREG_WRONG", 1),
    ("FMREG_TOT", "FMREG_FAIL", 0), ("FMREG_TOT", "FM2_150", 0),
    ("FMREG_OK", "FMREG", 1), ("FMREG_OK", "FMREG_WRONG", 0),
    ("FMREG_OK", "FMREG_FAIL", 0),
    ("FMREG_FAILN", "FMREG_FAIL", 1), ("FMREG_FAILN", "FMREG", 0),
    ("FMREG_FAILN", "FMREG_WRONG", 0),
    ("FMCAPN", "FMCAP", 1), ("FMCAPN", "FMREG", 0),
    ("FMCAPN", "FM2_150", 0),
    ("FMSKIPN", "FMCAP", 0), ("FMSKIPN", "FMREG", 0),
    ("FMRTN", "FMCAP", 0), ("FMRTN", "FM2_150", 0),
    ("UNREG_C", "UNREG_L", 1), ("UNREG_C", "N1A", 0),
    ("UNREG_C", "N4A", 0), ("UNREG_C", "FMREG", 0),
    ("UNREGV_C", "N1A", 1), ("UNREGV_C", "N4A", 1),
    ("UNREGV_C", "UNREG_L", 0), ("UNREGV_C", "FMREG", 0),
]


def section_a(bash, tmp, runner_text, proof):
    g1 = _slice_between(runner_text, "R421_HOOK=$(gcount",
                        "# ---- THE FM2/FM3 FIDELITY")
    fm = _slice_between(runner_text, "FM2_TOT=$(gcount",
                        "# ---- THE FMREG GEOMETRY GATE")
    gr = _slice_between(runner_text, "FMREG_TOT=$(gcount",
                        "# ---- THE UNREGISTERED-FALLBACK")
    ug = _slice_between(runner_text, "UNREG_C=$(gcount",
                        "# ---- THE MTP ACCEPTANCE")
    pats = {}
    pats.update(_extract_patterns(g1, R421_PAT_NAMES, "A(r421)"))
    pats.update(_extract_patterns(fm, FM_PAT_NAMES, "A(fm)"))
    pats.update(_extract_patterns(gr, FMREG_PAT_NAMES, "A(fmreg)"))
    pats.update(_extract_patterns(ug, UNREG_PAT_NAMES, "A(unreg)"))
    lines = _build_lines(proof)
    ldir = os.path.join(tmp, "lines")
    os.makedirs(ldir)
    for name, text in lines.items():
        with open(os.path.join(ldir, name + ".txt"), "wb") as fh:
            fh.write(text.encode("utf-8") + b"\n")
    # the oracle: every want cell grepped through the REAL bash, one
    # line file per exemplar (exact bytes, ANSI and quotes intact)
    script = [_head(tmp, os.path.join(tmp, "synth.log")), "declare -A PATS"]
    for k, v in pats.items():
        script.append("PATS[{}]={}".format(k, shlex.quote(v)))
    script.append("for pair in " + " ".join(
        "{}:{}".format(p, li) for p, li, _ in A_WANT) + "; do")
    script.append('  p=${pair%%:*}; l=${pair##*:}')
    script.append('  c=$(grep -c -- "${PATS[$p]}" "$D/lines/$l.txt" '
                  "2>/dev/null || true)")
    script.append('  echo "PAIR $p $l ${c:-0}"')
    script.append("done")
    out = _run_bash(bash, tmp, "\n".join(script) + "\n")
    got = {}
    for ln in out.split("\n"):
        parts = ln.split(" ")
        if len(parts) == 4 and parts[0] == "PAIR":
            got[(parts[1], parts[2])] = parts[3]
    for pat, lin, want in A_WANT:
        g = got.get((pat, lin))
        if g is None:
            _die("A: the ({}, {}) pair never ran; output:\n{}".format(
                pat, lin, out[-1500:]))
        if int(g) != want:
            _die("A: {} x {} = {} != {} -- the pattern or the exemplar "
                 "drifted".format(pat, lin, g, want))
    print("  A: {} pattern x line cells verified ({} patterns over {} "
          "real/composed exemplar lines)".format(
              len(A_WANT), len(pats), len(lines)))
    return lines, {"g1": g1, "fm": fm, "gr": gr, "ug": ug}


# ---------------------------------------------------------------------------
# the scenario runner: each case builds its synth serve log from the
# named exemplar line files (exact bytes -- the cat composes the log),
# runs the extracted slices in REAL bash, then the want substrings and
# the GATE_FAIL arithmetic are asserted on the real output
# ---------------------------------------------------------------------------
def _scenario(bash, tmp, head, slices, synth, want, gf, label, bank=None):
    parts = [head]
    if bank is not None:
        parts.append("cat {} > \"$SYNTH\"".format(shlex.quote(_posix(bank))))
    else:
        parts.append("cat " + " ".join('"$D/lines/{}.txt"'.format(n)
                                       for n in synth) + ' > "$SYNTH"')
    parts.extend(slices)
    parts.append('echo "HARNESS_GATE_FAIL=$GATE_FAIL"')
    out = _run_bash(bash, tmp, "\n".join(parts))
    for piece in want:
        if piece not in out:
            _die("{}: missing {!r}; output:\n{}".format(
                label, piece, out[-2000:]))
    m = re.search(r"HARNESS_GATE_FAIL=(\d+)", out)
    if m is None:
        _die("{}: the GATE_FAIL count never printed; output:\n{}".format(
            label, out[-1500:]))
    if int(m.group(1)) != gf:
        _die("{}: GATE_FAIL {} != {}".format(
            label, m.group(1), gf))
    print("  {}: {:16s} -> {}".format(label[:1], label,
                                       want[0][:72]))
    return out


def section_b(bash, tmp, runner_text, head):
    boot = _slice_between(runner_text, "# ---- the r421 BOOT census",
                          "# ---- THE CHURN-TARGET RE-HOME")
    g1 = _slice_between(runner_text, "R421_HOOK=$(gcount",
                        "# ---- THE FM2/FM3 FIDELITY")
    # the green boot: the hook armed, the wrap printed, the walk line in
    # its handoff form on the EngineCore, the fixed sibling trio (two
    # workers + the EngineCore)
    green = ["HOOK_OK", "A14_WRAP", "EC_WALK", "EC_HYB_FIX", "W_HYB_FIX",
             "W_HYB_FIX", "EC_IDX_FIX", "W_IDX_FIX", "W_IDX_FIX"]
    cases = [
        ("B", "GREEN", [g1], green,
         ["R423_C_R421HOOK_OK", "R423_C_R421WALK_OK", "R423_C_R421QUIET_OK",
          "r421_census hook_ok=1 wrap=1 walk=1 walk_total=1 "
          "walk_enginecore=1 source_fallback=0 hybrid_ok=3 "
          "hybrid_prefix=0 idx11=3 idx22=0 raise=0 hook_failed=0 "
          "attach_failed=0 lines=9"], 0, None),
        ("B", "BOOT-GREEN", [boot], green,
         ["r421_boot_census walk_handoff=1 wrap=1 hook_ok=1 "
          "hook_failed=0 hybrid_prefix=0 lines=9"], 0, None),
        ("B", "BOOT-PREFIX", [boot],
         ["CTL_HYB_BUG", "CTL_IDX_BUG", "HOOK_OK", "A14_WRAP"],
         ["r421_boot_census walk_handoff=0 wrap=1 hook_ok=1 "
          "hook_failed=0 hybrid_prefix=1 lines=4"], 0, None),
        ("B", "HOOK-FAILED", [g1], ["HOOK_FAIL"] + green[1:],
         ["R423_C_R421HOOK: FAIL", "R423_C_R421WALK_OK",
          "R423_C_R421QUIET: FAIL", "hook_ok=0", "hook_failed=1"], 2, None),
        ("B", "WRAP-ABSENT", [g1],
         [n for n in green if n != "A14_WRAP"],
         ["R423_C_R421HOOK: FAIL", "wrap=0", "R423_C_R421WALK_OK",
          "R423_C_R421QUIET_OK"], 1, None),
        ("B", "WALK-ABSENT", [g1],
         [n for n in green if n != "EC_WALK"],
         ["R423_C_R421HOOK_OK", "R423_C_R421WALK: FAIL", "walk_total=0",
          "R423_C_R421QUIET_OK"], 1, None),
        ("B", "WALK-NOT-EC", [g1],
         ["WALK_WORKER" if n == "EC_WALK" else n for n in green],
         ["R423_C_R421HOOK_OK", "R423_C_R421WALK: FAIL",
          "walk_enginecore=0", "R423_C_R421QUIET_OK"], 1, None),
        ("B", "WALK-FALLBACK", [g1],
         ["WALK_FALLBACK" if n == "EC_WALK" else n for n in green],
         ["R423_C_R421HOOK_OK", "R423_C_R421WALK: FAIL",
          "R423_C_R421QUIET: FAIL", "source_fallback=1"], 2, None),
        ("B", "DOUBLE-WALK", [g1], green + ["EC_WALK"],
         ["R423_C_R421HOOK_OK", "R423_C_R421WALK: FAIL", "walk_total=2",
          "R423_C_R421QUIET_OK"], 1, None),
        ("B", "PREFIX-SHAPE", [g1], green + ["EC_HYB_BUG", "EC_IDX_BUG"],
         ["R423_C_R421HOOK_OK", "R423_C_R421WALK_OK",
          "R423_C_R421QUIET: FAIL", "hybrid_prefix=1", "idx22=1"], 1, None),
        ("B", "RAISE-FIRED", [g1], green + ["RAISE"],
         ["R423_C_R421HOOK_OK", "R423_C_R421WALK_OK",
          "R423_C_R421QUIET: FAIL", "raise=1"], 1, None),
        ("B", "ATTACH-FAILED", [g1], green + ["ATTACH"],
         ["R423_C_R421HOOK_OK", "R423_C_R421WALK_OK",
          "R423_C_R421QUIET: FAIL", "attach_failed=1"], 1, None),
    ]
    for sec, label, slices, synth, want, gf, bank in cases:
        _scenario(bash, tmp, head, slices, synth, want, gf,
                  sec + "-" + label, bank)
    print("  B: {} r421 gate-block scenarios (the boot census proven a "
          "capture point, never a gate)".format(len(cases)))
    return len(cases)


def section_c(bash, tmp, runner_text, head):
    fm = _slice_between(runner_text, "FM2_TOT=$(gcount",
                        "# ---- THE FMREG GEOMETRY GATE")
    gr = _slice_between(runner_text, "FMREG_TOT=$(gcount",
                        "# ---- THE UNREGISTERED-FALLBACK")
    ug = _slice_between(runner_text, "UNREG_C=$(gcount",
                        "# ---- THE MTP ACCEPTANCE")
    slices = [fm, gr, ug]
    green = ["FM2_150", "FM2_150", "FM3_150", "FM3_150", "FMREG"]
    cases = [
        ("GREEN-FULL", slices, green,
         ["R423_C_FM2_OK", "R423_C_FM3_OK", "R423_C_FMREG_OK",
          "R423_C_UNREGISTERED_QUIET",
          "fm_census fm2=2 seam=2 clean=2 concurrent_writer=0 nz=2 "
          "nullblk=0 fm3=2 clean3=2 nz3=2 nullblk3=0 fmcap=0 fmskip=0 "
          "fmroute=0"], 0, None),
        ("GREEN-N3B", slices, ["FM2_150", "FM2_N3B", "FM3_150", "FMREG"],
         ["R423_C_FM2_OK", "R423_C_FM3_OK", "R423_C_FMREG_OK",
          "R423_C_UNREGISTERED_QUIET", "concurrent_writer=1"], 0, None),
        ("THE-R420-BANK", slices, [],
         ["R423_C_FM2: FAIL (lines=714 seam=714 clean=712 "
          "concurrent_writer=2 nz=346 nullblk=368 fmcap=0",
          "R423_C_FM3: FAIL (lines=22 clean=22 nz=2 nullblk=20",
          "R423_C_FMREG_OK", "R423_C_UNREGISTERED_QUIET",
          "fm_census fm2=714 seam=714 clean=712 concurrent_writer=2 "
          "nz=346 nullblk=368 fm3=22 clean3=22 nz3=2 nullblk3=20 "
          "fmcap=0 fmskip=0 fmroute=0",
          "fmreg_census tot=2 ok=2 fail=0",
          "unreg_census shadow_fallback=0 readback_gap=0"], 2, FMBANK),
        ("NULL-LABEL", slices, ["FM2_CLN0", "FM3_150", "FMREG"],
         ["R423_C_FM2: FAIL", "nz=0 nullblk=1", "R423_C_FM3_OK",
          "R423_C_FMREG_OK", "R423_C_UNREGISTERED_QUIET"], 1, None),
        ("FM3-NULL", slices, ["FM2_150", "FM3_CLN0", "FMREG"],
         ["R423_C_FM2_OK", "R423_C_FM3: FAIL", "nullblk3=1",
          "R423_C_FMREG_OK"], 1, None),
        ("VACUOUS", slices, ["FM2_ZERO", "FM3_150", "FMREG"],
         ["R423_C_FM2: FAIL", "nz=0 nullblk=1", "R423_C_FM3_OK"], 1, None),
        ("PLAN-SPAN", slices, ["FM2_PLAN", "FM3_150", "FMREG"],
         ["R423_C_FM2: FAIL", "nullblk=1", "R423_C_FM3_OK"], 1, None),
        ("FM3-PLAN-SPAN", slices, ["FM2_150", "FM3_PLAN", "FMREG"],
         ["R423_C_FM2_OK", "R423_C_FM3: FAIL", "nullblk3=1"], 1, None),
        ("N3B-ONLY", slices, ["FM2_N3B", "FM3_150", "FMREG"],
         ["R423_C_FM2: FAIL", "clean=0", "R423_C_FM3_OK"], 1, None),
        ("LIVE-FORM-LIST", slices, ["FM2_LIST", "FM3_150", "FMREG"],
         ["R423_C_FM2: FAIL", "seam=0", "R423_C_FM3_OK"], 1, None),
        ("RESHAPE-COPY", slices, ["FM2_COPY", "FM3_150", "FMREG"],
         ["R423_C_FM2: FAIL", "seam=0 clean=0", "R423_C_FM3_OK"], 1, None),
        ("FM2-ABSENT", slices, ["FM3_150", "FMREG"],
         ["R423_C_FM2: FAIL", "fm2=0", "R423_C_FM3_OK"], 1, None),
        ("FM3-ABSENT", slices, ["FM2_150", "FMREG"],
         ["R423_C_FM2_OK", "R423_C_FM3: FAIL", "fm3=0"], 1, None),
        ("CAPTURE-FAIL", slices, ["FM2_150", "FMCAP", "FM3_150", "FMREG"],
         ["R423_C_FM2: FAIL", "fmcap=1", "R423_C_FM3_OK"], 1, None),
        ("FMREG-WRONG", slices, ["FM2_150", "FM3_150", "FMREG_WRONG"],
         ["R423_C_FMREG: FAIL", "true-stride=0", "R423_C_FM2_OK",
          "R423_C_FM3_OK"], 1, None),
        ("FMREG-FAIL", slices, ["FM2_150", "FM3_150", "FMREG_FAIL"],
         ["R423_C_FMREG: FAIL", "fail=1", "R423_C_FM2_OK",
          "R423_C_FM3_OK"], 1, None),
        ("SHADOW-FALLBACK", slices, green + ["UNREG_L"],
         ["R423_C_UNREGISTERED: FAIL", "shadow_fallback=1",
          "R423_C_FM2_OK", "R423_C_FM3_OK", "R423_C_FMREG_OK"], 1, None),
        ("READBACK-GAP", slices, green + ["N1A"],
         ["R423_C_UNREGISTERED: FAIL", "readback_gap=1",
          "R423_C_FM2: FAIL (lines=3 seam=2 clean=2 "
          "concurrent_writer=0 nz=3 nullblk=0 fmcap=0"], 2, None),
    ]
    for label, slices_, synth, want, gf, bank in cases:
        _scenario(bash, tmp, head, slices_, synth, want, gf, "C-" + label,
                  bank)
    print("  C: {} corrected-census scenarios (the REAL r420 bank corpus "
          "RED at nullblk=368 -- the conviction in the census's own "
          "numbers)".format(len(cases)))
    return len(cases)


# ---------------------------------------------------------------------------
# D -- the MTP discriminator + the r423 hypothesis ledger
# ---------------------------------------------------------------------------
def _specline(acc, dr):
    return ("INFO 12-13 00:00:00 [spec_decode.py:300] SpecDecoding "
            "metrics: Accepted: {} tokens, Drafted: {} tokens, "
            "Spec draft rate: 0.0".format(acc, dr))


def section_d(bash, tmp, runner_text, head):
    helpers = _slice_between(runner_text, "mtp_class() {", "churn_cell() {")
    mtp = _slice_between(runner_text, "MTPCLS=$(mtp_class",
                         "# ---- THE HYPOTHESIS LEDGER")
    ledger = _slice_between(runner_text, "SPFIX=0", "# ---- THE r43 PRESENCE")
    p1_native = [_specline(119, 213), _specline(119, 213)]  # 238 of 426
    p2_recovered = [_specline(300, 569), _specline(300, 569)]  # 600 of 1138
    p2_collapse = [_specline(0, 768), _specline(0, 768)]  # 0 of 1536
    p1_thin = [_specline(5, 10)]
    # the post-gate counts the ledger derives its verdicts from (a green
    # slot-plan leg; SPFIX reads exactly these names)
    green_counts = {
        "R421_HOOK": "1", "R421_WRAP": "1", "R421_WALK_TOT": "1",
        "R421_WALK": "1", "R421_WALK_EC": "1", "R421_SRCFALL": "0",
        "R421_HM_OK": "3", "R421_HM_BAD": "0", "R421_IDX11": "3",
        "R421_IDX22": "0", "R421_RAISE": "0", "R421_HKFAIL": "0",
        "R421_ATTRFAIL": "0", "FM2_TOT": "2", "FM2_SEAM": "2",
        "FM2_CLN": "2", "FM2_N3B": "0", "FM2_NZN": "2", "FM2_NULL": "0",
        "FM3_TOT": "2", "FM3_CLN": "2", "FM3_NZN": "2", "FM3_NULL": "0",
        "FMCAPN": "0", "FMSKIPN": "0", "FMRTN": "0",
        "FMREG_TOT": "1", "FMREG_OK": "1", "FMREG_FAILN": "0",
        "UNREG_C": "0", "UNREGV_C": "0",
    }

    def script(p1, p2, pyout, counts):
        parts = [head, helpers,
                 "MTP_S1=100; MTP_E1=200; MTP_S2=300; MTP_E2=400",
                 "printf '%s\\n' " + " ".join(shlex.quote(x) for x in p1)
                 + ' > "$D/spec_win_p1.txt"',
                 "printf '%s\\n' " + " ".join(shlex.quote(x) for x in p2)
                 + ' > "$D/spec_win_p2.txt"']
        parts.extend("{}={}".format(k, v) for k, v in counts.items())
        parts.append("PYOUT=" + shlex.quote(pyout))
        parts.extend([mtp, ledger])
        parts.append('echo "HARNESS_GATE_FAIL=$GATE_FAIL"')
        return "\n".join(parts)

    dcases = [
        ("D-RECOVERED-FIXED", p1_native, p2_recovered, "contract=HELD",
         green_counts,
         ["R423_C_MTPACC_OK", "class=RECOVERED", "slot_plan=FIXED",
          "mtp_acceptance=RECOVERED", "identity_contract=HELD",
          "CLOSED by the r421 fix", "r423_hypotheses:"], 0),
        ("D-DEGENERATE-FIXED", p1_native, p2_collapse, "contract=HELD",
         green_counts,
         ["R423_C_MTPACC: FAIL", "class=DEGENERATE", "slot_plan=FIXED",
          "mtp_acceptance=DEGENERATE", "a NEW class beyond the slot plan"],
         1),
        ("D-UNRESOLVED", p1_thin, p2_recovered, "contract=HELD",
         green_counts,
         ["R423_C_MTPACC: FAIL", "class=UNRESOLVED",
          "mtp_acceptance=UNRESOLVED (thin windows)"], 1),
        ("D-SPV-BROKEN", p1_native, p2_recovered, "contract=HELD",
         dict(green_counts, R421_WALK_EC="0"),
         ["R423_C_MTPACC_OK", "slot_plan=BROKEN",
          "held WITHOUT the walk fix engaged"], 0),
        ("D-IDV-OPEN", p1_native, p2_recovered, "p2_class=SALAD",
         green_counts,
         ["identity_contract=OPEN", "re-opens on real evidence"], 0),
        ("D-R420-STATE", p1_native, p2_collapse, "p2_class=SALAD",
         dict(green_counts, R421_WALK_EC="0", FM2_NULL="1",
              FM3_NULL="1"),
         ["slot_plan=BROKEN", "mtp_acceptance=DEGENERATE",
          "the r420 state can reproduce"], 1),
    ]
    for label, p1, p2, pyout, counts, want, gf in dcases:
        out = _run_bash(bash, tmp, script(p1, p2, pyout, counts))
        for piece in want:
            if piece not in out:
                _die("{}: missing {!r}; output:\n{}".format(
                    label, piece, out[-2000:]))
        m = re.search(r"HARNESS_GATE_FAIL=(\d+)", out)
        if m is None or int(m.group(1)) != gf:
            _die("{}: GATE_FAIL {} != {}: output:\n{}".format(
                label, m.group(1) if m else "ABSENT", gf, out[-1500:]))
        print("  D: {:20s} -> {}".format(label, want[0]))
    print("  D: {} MTP-discriminator + ledger arms (SPFIX derives only "
          "from the green slot-plan counts)".format(len(dcases)))
    return len(dcases)


# ---------------------------------------------------------------------------
# E -- the strict-mode static scan: assigned before first read
# ---------------------------------------------------------------------------
NEW_NAMES = [
    "R421_BWALK", "R421_BWRAP", "R421_BHOOK", "R421_BHFAIL", "R421_BHBAD",
    "R421_HOOK", "R421_WRAP", "R421_WALK_TOT", "R421_WALK", "R421_WALK_EC",
    "R421_SRCFALL", "R421_HM_OK", "R421_HM_BAD", "R421_IDX11",
    "R421_IDX22", "R421_RAISE", "R421_HKFAIL", "R421_ATTRFAIL",
    "FM2_TOT", "FM2_SEAM", "FM2_CLN", "FM2_N3B", "FM2_NZN", "FM2_NULL",
    "FM3_TOT", "FM3_CLN", "FM3_NZN", "FM3_NULL", "FMCAPN", "FMSKIPN",
    "FMRTN", "FMREG_TOT", "FMREG_OK", "FMREG_FAILN", "UNREG_C",
    "UNREGV_C", "FMW", "FMSI", "FMSM", "FMSP", "FMSPF", "FMP",
    "MTPCLS", "MTP_CLS_C", "SPFIX", "SPV", "MTV", "HELD_TXT", "OPEN_TXT",
    "IDV", "CHURN_TARGET", "CHURN_CUM_C", "STORES1_C",
    "LOADS0_C", "LOADS2_C",
]
# TOKC is deliberately absent: its first textual read sits inside
# churn_cell() (invoked AFTER the L1321 assignment) -- the textual walk
# cannot see call order; the runtime order is green and was proven by
# the r420 live leg (the name is r420-carried, not r423-new)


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
    wires = ((RUNNER, RUNNER_MD5), (SHIP, SHIP_MD5), (OVERLAY, OVERLAY_MD5),
             (R416, R416_MD5), (PROOF, PROOF_MD5),
             (DIFF_RUNNER, DIFF_RUNNER_MD5), (DIFF_SHIP, DIFF_SHIP_MD5))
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
    # the ship's RUNNER_MD5 pin == the EMITTED runner's computed md5
    # (parse-vs-compute, never a retyped pin)
    m = re.search(r"^RUNNER_MD5=([0-9a-f]{32})$", ship, re.M)
    if m is None:
        _die("F: the ship tool carries no RUNNER_MD5 pin")
    if m.group(1) != _md5(RUNNER):
        _die("F: the ship's RUNNER_MD5 pin {} != the emitted runner's "
             "md5 {}".format(m.group(1), _md5(RUNNER)))
    # the wrap-blind rename law: the liveness probe reads the NEW
    # bracket-class name, never the stale one
    if "pgrep -fc '[r]423_lmc_cellc_p74t.sh'" not in ship:
        _die("F: the ship's liveness probe does not read the r423 "
             "bracket-class name")
    if "[r]420_lmc" in ship:
        _die("F: the ship's liveness probe still names the r420 runner")
    if "vllm-arc:v0.30.0-b70-p74t" not in ship:
        _die("F: the ship does not pin the p74t image")
    # the image-agnostic law: the p74s token appears ONLY inside the
    # proof vehicle's own file name
    if ship.count("p74s") != ship.count("r420_probeproof_p74s.py"):
        _die("F: a p74s token sits outside the proof vehicle's own name")
    if "R423_LMC_VERDICT" not in runner_text:
        _die("F: the runner never prints its verdict marker")
    print("  F: {} wires green -- the runner + the ship + the overlay + "
          "the r416 control + the proof + both derivation diffs at their "
          "pinned md5s; bash -n green on both tools; the ship pins the "
          "EMITTED runner's own md5; the bracket-class liveness name + "
          "the image-agnostic vehicle law green".format(len(wires) + 4))


def main():
    for path in (RUNNER, SHIP, OVERLAY, R416, PROOF, DIFF_RUNNER,
                 DIFF_SHIP):
        if not os.path.isfile(path):
            _die("absent: {} (run the generator first)".format(path))
    runner_text = _rd(RUNNER)
    proof = _proof_constants(PROOF, EXEMPLAR_NAMES)
    bash = _msys_bash()
    tmp = tempfile.mkdtemp(prefix="r423gates")
    try:
        head = _head(tmp, os.path.join(tmp, "synth.log"))
        section_a(bash, tmp, runner_text, proof)
        nb = section_b(bash, tmp, runner_text, head)
        nc = section_c(bash, tmp, runner_text, head)
        nd = section_d(bash, tmp, runner_text, head)
        section_e(runner_text)
        section_f(bash, runner_text)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("R423_GATES_OK: A {} + B {} + C {} + D {} + E {} + F 11 "
          "(the real-bash oracle: {} MSYS-bash scenario runs)".format(
              len(A_WANT), nb, nc, nd, len(NEW_NAMES), nb + nc + nd))
    return 0


if __name__ == "__main__":
    sys.exit(main())
