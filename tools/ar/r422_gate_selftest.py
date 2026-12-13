#!/usr/bin/env python3
"""r422_gate_selftest.py -- THE SELF-TEST of the generation-time gates
of the r422 generator (tools/ar/r422_make_tool_pair.py): the three
carried machinery gates (main() steps 5c/5d/5e), THE MACHINERY GATE, the
three r422 slice gates (step 6b), THE SLICE-HEAD GATE (5f) and THE PARSE
GATE (5g) -- a gate is worth what its
refusals are worth. Every refusal arm below re-creates the defect its
gate was born from -- on the REAL as-run bytes where the rig caught it
(the bank's as_run_tools copies, pinned by md5: the branch commits that
carried them do not survive the squash-merge), else by a mutation that
must APPLY -- and requires the gate to refuse. The bash-name census is
cross-checked against a REAL bash under set -u (the oracle), never
against its own model of bash.

  A  THE PROBE-EXTRACTION GATE (5c): the probe's own awk program, run
     for real on the emitted build tool, reproduces the pin
  B  THE TRANSIENT-MIRROR GATE (5d): the probe's transient rides only
     docker-run forms the build tool carries
  C  THE SHELL-NAME GATE (5e): the strict mode first, no bare read of a
     name the tool never assigns, arithmetic refused, never vacuous
  D  THE BREADTH SWEEP: the census stays silent on every shipped runner,
     and every runner in the corpus PARSES (a real bash -n)
  E  THE WIRING: main() calls each gate exactly once, before the first
     tool is written (a gate nobody calls refuses nothing)
  F  THE SLICE GATES (6b): the carrier ambient law, the carrier
     collision law, the carrier env law -- every one of the r422
     handoff-slice contracts refuses its own born-from mutation
  G  THE MACHINERY GATE: the generator's carried machinery region is
     re-derived from the r419 blob + the counted renames at every run;
     a hand edit to the region (or to a rename's new form) refuses
  H  THE SLICE-HEAD GATE (5f) + THE PARSE GATE (5g), born at the r422
     ship: the first trio passed every text gate and two of its three
     tools did not parse (four carry slices dropped their start marker,
     the ship tail echoed a literal quote one backslash short). Every
     convicted form refuses: the dropped head, the doubled head, the
     short-backslash tail, a head-table row without its carry, a carry
     reverted to a raw slice_once

The arms read the tools from the WORKING TREE, so this runs against an
edited generator before anything is shipped.

usage: python tools/ar/r422_gate_selftest.py     -> prints R422_GATES_OK
"""

import ast
import contextlib
import glob
import hashlib
import importlib.util
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types

REPO =os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AR = os.path.join(REPO, "tools", "ar")
GEN_REL = "tools/ar/r422_make_tool_pair.py"
# the AS_RUN arms read the r419 BANK deliberately: those are the bytes the
# rig caught during the r419 build (rc=127 / BUILT-unbound / no-strict) --
# the gate classes live on, and the r419 bank is md5-pinned
ATTEMPTS = os.path.join(REPO, "results", "2026-12-12-p77-r419-p74s-build",
                        "as_run_tools", "attempts")
AS_RUN = (
    # the ship of attempts 1-3: no strict mode at all
    ("attempt1_ship.sh", "36985b04d5687104845467cba664b99b"),
    # the probe of attempt 1: rc=127, the venv bash the image never had
    ("attempt1_probe.sh", "493ff8b81fbbeec621385556c9123b67"),
    # the build runner of attempt 2: died "BUILT: unbound variable"
    ("attempt2_build.sh", "53adb3710192804a5874630dbdd923e2"),
)
# the H7-H11 arms read the r422 attempt-1 bank: the FIRST-CUT trio the
# ship run of 2026-12-13 died on at the bash parse (four dropped slice
# heads + a one-backslash-short tail) -- it never reached the rig
ATTEMPTS_422 = os.path.join(REPO, "results", "2026-12-12-p77-r422-p74t-build",
                            "as_run_tools", "attempts")
AS_RUN_422 = (
    ("attempt1_ship.sh", "f03830c6c889dd6a72a4a95690ddf8af"),
    ("attempt1_build.sh", "1ccae4f9ce8487da3cbb368cd3bf1d4d"),
    ("attempt1_probe.sh", "30b202394b2b94db154f22075ee913d3"),
)
TOOLS = (
    ("ship", "r422_ship_p74t.sh", "DST=/root/build/p74stage_r422\n", "DST"),
    ("build", "r422_build_p74t.sh",
     "BUILT=$(date -u +%Y-%m-%dT%H:%M:%SZ)\n", "BUILT"),
    ("probe", "r422_probe_p74t.sh", "PDIR=/root/build/p74probe_r422\n", "PDIR"),
)
GATES = ("_probe_extraction_gate", "_transient_mirror_gate", "_shell_name_gate",
         "_head_gate", "_parse_gate", "_ambient_gate", "_collision_gate",
         "_env_gate", "machinery_gate")

_SPEC = importlib.util.spec_from_file_location(
    "r422_make_tool_pair", os.path.join(REPO, GEN_REL))
G = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = G
_SPEC.loader.exec_module(G)


# ---- the unit corpus of the name census: every snippet runs under a
# ---- REAL set -euo pipefail beside the census. LEGAL must stay silent
# ---- and survive; FLAGGED must be flagged with exactly these names and
# ---- die "unbound variable"; ARITH is refused by the census and alive
# ---- in bash (the census never claims arithmetic)
LEGAL = (
    ("quoted heredoc",
     "X=1\ncat <<'EOF'\n$UNBOUND_IN_HEREDOC ${ALSO} $(( 1 ))\nEOF\necho \"$X\"\n"),
    ("single-quoted", "X=1\nawk '$1 == \"a\" { print $3 }' \"$X\"\n"),
    ("default forms", "echo \"${U:-d} ${V-d} ${W:?msg} ${Z:+z}\"\n"),
    ("export", "export A=1 B=2\necho \"$A $B\"\n"),
    ("for", "for f in a b; do echo \"$f\"; done\n"),
    ("read", "while read -r ln; do echo \"$ln\"; done < /etc/hostname\n"),
    ("local", "f() { local n; n=$(echo 1); echo \"$n\"; }\nf\n"),
    ("dq cmdsubst",
     "X=\"$(cmd -c 'echo $HOME' 2>/dev/null || true)\"\necho \"$X\"\n"),
    ("braced default", "RIG=${ARC_RIG:?set it}\necho \"$RIG\"\n"),
    ("escaped dollar", "X=1\n grep -q \"^x=$X\\$\" file\n"),
    ("dq heredoc-like", "X=1\ngrep \"<<\" \"$X\"\n"),
    ("assignment value read", "A=1\nB=$A\necho \"$B\"\n"),
    ("case", "X=a\ncase \"$X\" in\n  a) echo ok ;;\n  *) echo bad ;;\nesac\n"),
    ("prefix two assigns", "A=1 B=2 bash -c 'echo \"$A $B\"'\n"),
    ("assign after cmdsubst", "A=$(echo 1) B=2 bash -c 'echo \"$A $B\"'\n"),
    ("value bare name", "X=force Y=1 bash -c 'echo \"$X $Y\"'\n"),
    ("quoted value then assign", "X=\"a b\" Y=1 bash -c 'echo \"$X $Y\"'\n"),
    ("value continuation", "X=foo\\\nbar\necho \"$X\"\n"),
    ("export value then assign",
     "export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0\n"
     "echo \"$SSH_ASKPASS $SSH_ASKPASS_REQUIRE $DISPLAY\"\n"),
    ("quoted heredoc", "cat <<'EOF'\n$NOPE ${Q} $(( 1 ))\nEOF\n"),
    ("unquoted heredoc legal",
     "X=1 Y=2\ncat <<EOF\n$X ${Y:-d} \\$Z \"a;b\" 'c'\nEOF\n"),
    ("unquoted heredoc cmdsubst assign",
     "cat <<EOF\n$( NOPE=1; echo \"$NOPE\" )\nEOF\n"),
    ("dash heredoc", "X=1\ncat <<-EOF\n\t$X\n\tEOF\n"),
    ("double-quote heredoc", "cat <<\"EOF\"\n$NOPE $(( 1 ))\nEOF\n"),
    ("prefix then plain assign", "A=1 cmd\nA=2\necho \"$A\"\n"),
    ("cmdsubst then plain assigns", "A=$(echo 1) B=2 cmd\nA=3 B=4\necho \"$A $B\"\n"),
    ("export then cmd", "export A=1\ncmd\necho \"$A\"\n"),
    ("cmdsubst inner assign", "X=\"$( Y=1; echo \"$Y\" )\"\necho \"$X\"\n"),
    ("then prefix then assign", "if true; then A=1 cmd; fi\nA=2\necho \"$A\"\n"),
    ("braced default read", "A=1\nB=${C:-$A}\necho \"$B\"\n"),
    ("braced nested read", "A=1\nB=${C:-x${A}y}\necho \"$B\"\n"),
    ("usage message then cmd",
     "FORK_SHA=${1:?usage: tool.sh <FORK_SHA>}\necho \"$FORK_SHA\"\n"),
)

FLAGGED = (
    ("bare unassigned", "echo \"$NOPE\"\n", ("NOPE",)),
    ("braced bare", "echo \"${NOPE}\"\n", ("NOPE",)),
    ("braced default unbound", "B=${C:-$NOPE}\necho \"$B\"\n", ("NOPE",)),
    ("braced nested unbound", "B=${C:-x${NOPE}y}\necho \"$B\"\n", ("NOPE",)),
    ("dq cmdsubst read", "X=\"$(cat $NOPE)\"\necho \"$X\"\n", ("NOPE",)),
    ("argument is no assign", "cmd FOO=1\necho \"$FOO\"\n", ("FOO",)),
    ("export value no name", "export A=force\necho \"$force\"\n", ("force",)),
    ("unquoted heredoc read", "X=1\ncat <<EOF\n$NOPE\nEOF\n", ("NOPE",)),
    ("heredoc body assign no assign",
     "cat <<EOF\nARG BUILT=unknown\nEOF\necho \"$BUILT\"\n", ("BUILT",)),
    ("heredoc body quote assign",
     "cat <<EOF\na\"; BUILT=x\nEOF\necho \"$BUILT\"\n", ("BUILT",)),
    ("heredoc body paren assign",
     "cat <<EOF\nfoo) BUILT=x\nEOF\necho \"$BUILT\"\n", ("BUILT",)),
    ("heredoc hash no comment", "X=1\ncat <<EOF\n# $NOPE\nEOF\n", ("NOPE",)),
    ("prefix scope ended", "A=1 B=2 cmd\necho \"$A $B\"\n", ("A", "B")),
    ("prefix cmdsubst scope", "A=$(echo 1) B=2 cmd\necho \"$A $B\"\n", ("A", "B")),
    ("prefix value scope", "X=force Y=1 cmd\necho \"$X $Y\"\n", ("X", "Y")),
    ("prefix quoted scope", "X=\"a b\" Y=1 cmd\necho \"$X $Y\"\n", ("X", "Y")),
    ("env arg no assign", "env A=1 true\necho \"$A\"\n", ("A",)),
    ("then prefix unbound", "if true; then A=1 cmd; fi\necho \"$A\"\n", ("A",)),
)

ARITH = (
    ("arith", "echo \"$(( 1 + 2 ))\"\n"),
    ("arith cmd", "(( X = 1 ))\n"),
    ("unquoted heredoc arith", "cat <<EOF\n$(( 1 + 2 ))\nEOF\n"),
    ("braced arith", "B=${C:-$(( 1 + 2 ))}\necho \"$B\"\n"),
)

# the MEASURED FLOOR of the census, a tripwire: each snippet kills a real
# bash while the census stays silent. A census that ever closes one of
# these makes this file fail -- on purpose, so the gain gets recorded
FLOOR = (
    ("flow order: the read precedes its assignment",
     "cmd \\\n  --opt BUILT=\"$B\"\nB=1\n"),
    ("positional parameters", "echo \"$1 $# $? $@ $* $$ $! $0 $-\"\n"),
)


def _rd(path):
    """the text at LF identity (a CRLF checkout reads as the blob bytes)"""
    with open(path, "rb") as fh:
        return fh.read().replace(b"\r\n", b"\n").decode("utf-8")


def _die(msg):
    raise SystemExit("R422_GATES_FAIL: " + msg)


def _load_attempts(table, where, what):
    """the bank copies, every one verified by md5 before any arm reads
    them (the branch commits that carried these bytes do not survive
    the squash-merge; the bank does)"""
    out = {}
    for rel, want in table:
        path = os.path.join(where, rel)
        if not os.path.isfile(path):
            _die("the bank copy is missing: {} ({} read the banked"
                 " bytes)".format(
                     os.path.relpath(path, REPO).replace("\\", "/"), what))
        out[rel] = _rd(path)
        got = hashlib.md5(out[rel].encode("utf-8")).hexdigest()
        if got != want:
            _die("the bank copy {} is not the as-run bytes: md5 {} != {}".format(
                rel, got, want))
    print("bank bytes verified by md5 ({}): {}".format(
        what, ", ".join(rel for rel, _w in table)))
    return out


def _refuses(label, gate, args, *want):
    """the gate must refuse -- through fail(), naming every want piece"""
    caught = []
    with contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()):
        try:
            gate(*args)
        except SystemExit as exc:
            caught.append(str(exc))
    if not caught:
        _die("{} PASSED -- the gate is VACUOUS".format(label))
    msg = caught[0]
    if not msg.startswith("R422_MAKE_FAIL: "):
        _die("{} refused outside fail(): {!r}".format(label, msg[:200]))
    for piece in want:
        if piece not in msg:
            _die("{} refused without {!r}: {}".format(label, piece, msg[:400]))
    print("  REFUSED {:38s} | {}".format(
        label, msg[len("R422_MAKE_FAIL: "):].split("\n")[0][:110]))


def _unbound(text):
    return G._shell_unbound(text)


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


def _bash_kills(bash, snippet):
    """does a REAL set -euo pipefail die on an unbound variable? (cmd is
    defined so a command-not-found never masks the verdict)"""
    text = "set -euo pipefail\ncmd() { :; }\n" + snippet
    proc = subprocess.run([bash, "--norc", "-c", text],
                          stdin=subprocess.DEVNULL, capture_output=True,
                          timeout=60)
    return b"unbound variable" in proc.stdout + proc.stderr


# ---- A: the probe-extraction gate
def _section_a(build, probe):
    head = "awk 'inf && /^ASSERT_EOF$/ { exit }"
    pin = re.search(r"(?m)^ASSERT_MD5=([0-9a-f]{32})$", probe)
    if pin is None or probe.count("ASSERT_MD5=" + pin.group(1)) != 1:
        _die("the probe pins its ASSERT_MD5 {} != 1 times".format(
            probe.count("ASSERT_MD5=")))
    pin = pin.group(1)
    if probe.count(head) != 1:
        _die("the probe carries {} extraction heads != 1".format(
            probe.count(head)))

    # A0 the shipped probe passes: its own awk program, run for real
    G._probe_extraction_gate(probe, build, pin)
    print("A0 the shipped probe passes (awk extraction == the pin {})".format(pin))

    # A1 the first draft's pattern: the fence's closing quote unmatched
    #    -- it extracted NOTHING while an emulation of its intent read green
    old = probe.replace(r"p74t_image_assert\.py. <<.ASSERT_EOF",
                        r"p74t_image_assert\.py <<.ASSERT_EOF", 1)
    if old == probe:
        _die("the old-pattern mutation did not apply")
    _refuses("A1 the old fence pattern", G._probe_extraction_gate,
             (old, build, pin), "!= the pin")

    # A2 a wrong pin
    _refuses("A2 a wrong pin", G._probe_extraction_gate,
             (probe, build, "0" * 32), "!= the pin")

    # A3 an EDITED build runner: a byte inside the fence moved -- the
    #    stale-runner class (a re-generated assert must never ride the
    #    earlier probe's pin)
    a = build.index(G.FENCE_OPEN) + len(G.FENCE_OPEN)
    edited = build[:a] + "# one edited byte\n" + build[a:]
    _refuses("A3 a byte edited inside the fence", G._probe_extraction_gate,
             (probe, edited, pin), "!= the pin")

    # A4 the same bytes three ways: the pin == the fence content's md5
    #    (the generator's definition, re-derived here) and the fenced
    #    assert carries each of the 32 markers once -- 25 print-form +
    #    the 7 HANDOFF slice markers in _ho_gate form, the census LAST
    b = build.index(G.FENCE_CLOSE, a)
    fence = build[a:b]
    if hashlib.md5((fence + "\n").encode("utf-8")).hexdigest() != pin:
        _die("the fence content's md5 != the probe pin")
    names = re.findall(r'print\("P74T_([A-Z0-9_]+)', fence)
    ho = re.findall(r'_ho_gate\("P74T_(HANDOFF_[A-Z0-9_]+)"', fence)
    want = [n for n in G.MARKERS if not n.startswith("HANDOFF_")]
    if sorted(names) != sorted(want) or len(names) != 25:
        _die("the fenced assert prints {} markers != the 25".format(len(names)))
    if sorted(ho) != sorted(n for n in G.MARKERS
                            if n.startswith("HANDOFF_")) or len(ho) != 7:
        _die("the fenced assert carries {} slice markers != the 7".format(
            len(ho)))
    if not fence.rstrip().endswith('print("P74T_IMAGE_ASSERTS_OK")'):
        _die("the fenced assert does not close on IMAGE_ASSERTS_OK")
    print("A4 pin == fence md5; 32 markers each once (25 print + 7 slice),"
          " IMAGE_ASSERTS_OK last")


# ---- A5: the build's probe front gate, LIFTED from its bytes (never
# ---- copied), under a real bash
def _front_gate(bash, build):
    head = '[ -f "$STAGE/p74t_probe_ok" ] \\\n'
    if build.count(head) != 1:
        _die("the build carries {} probe-gate heads != 1".format(
            build.count(head)))
    a = build.index(head)
    b = build.index('echo "R422_PROBE_GATE_OK', a)
    gate = build[a:build.index("\n", b) + 1]
    tmp = tempfile.mkdtemp()
    stage = os.path.join(tmp, "stage")
    os.mkdir(stage)
    marker = os.path.join(stage, "p74t_probe_ok")
    for tag, content, want, rc in (
            ("both md5s its own", "TARMD5 RUNNERMD5\n", "R422_PROBE_GATE_OK", 0),
            ("the runner changed", "TARMD5 OLDRUNNER\n", "R422_PROBE_STALE", 1),
            ("the tarball changed", "OLDTAR RUNNERMD5\n", "R422_PROBE_STALE", 1),
            ("no marker at all", None, "R422_NO_PROBE", 1)):
        if os.path.exists(marker):
            os.remove(marker)
        if content is not None:
            with open(marker, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(content)
        # concatenation, never .format: the function body carries braces
        script = ('set -euo pipefail\nmd5sum() { echo "RUNNERMD5  x"; }\n'
                  'STAGE="' + stage.replace("\\", "/")
                  + '"\nGOT_MD5=TARMD5\n' + gate)
        proc = subprocess.run([bash, "--norc", "-c", script], cwd=tmp,
                              stdin=subprocess.DEVNULL, capture_output=True,
                              timeout=60)
        out = proc.stdout.decode("utf-8", "replace")
        if proc.returncode != rc or not out.startswith(want + " "):
            _die("the probe front gate on {}: rc {} stdout {!r} (want {})"
                 .format(tag, proc.returncode, out[:120], want))
        print("A5 front gate, {}: -> {}".format(tag, want))


# ---- B: the transient-mirror gate
def _section_b(build, probe, probe1):
    G._transient_mirror_gate(probe, build)
    print("B0 the shipped probe passes")
    _refuses("B1 the as-run rc=127 probe", G._transient_mirror_gate,
             (probe1, build), "names an entrypoint the build tool never uses",
             "/opt/venv/bin/bash")
    wipe = ("      find $SP/vllm_gaudi -name __pycache__ -type d"
            " -exec rm -rf {} + || true; \\\n")
    m = probe.replace(wipe, "", 1)
    if m == probe:
        _die("the wipe-drop mutation did not apply")
    _refuses("B2 the wipe dropped", G._transient_mirror_gate, (m, build),
             "drops the RUN seat statement")
    m = probe.replace("export LD_LIBRARY_PATH=/opt/venv/lib:$SP/torch/lib;",
                      "export LD_LIBRARY_PATH=/opt/venv/lib;", 1)
    if m == probe:
        _die("the ld-path mutation did not apply")
    _refuses("B3 the LD_LIBRARY_PATH rewritten", G._transient_mirror_gate,
             (m, build), "drops the RUN seat statement")
    _refuses("B4 a foreign build entrypoint", G._transient_mirror_gate,
             (probe, build + "\ndocker run --rm --entrypoint /bin/sh \"$IMG\""
              " -c 'true'\n"), "names entrypoints")
    m = probe.replace("--entrypoint /bin/bash ", "")
    if m == probe or "--entrypoint" in m:
        _die("the entrypoint-less mutation did not apply")
    _refuses("B5 a probe with no entrypoint at all", G._transient_mirror_gate,
             (m, build), "names no --entrypoint")
    # ONE transient without an entrypoint passes the set-level law (its
    # siblings still name the build's shell) -- the per-transient arm
    # owns it: that docker run would ride the image's own entrypoint
    m = probe.replace("--entrypoint /bin/bash ", "", 1)
    if m == probe or "--entrypoint /bin/bash" not in m:
        _die("the one-entrypoint-less mutation did not apply")
    _refuses("B6 ONE transient without an entrypoint",
             G._transient_mirror_gate, (m, build),
             "carries no --entrypoint of its own", "docker run --rm")


# ---- C: the shell-name gate
def _section_c(ship, build, probe, as_run):
    text = {"ship": ship, "build": build, "probe": probe}
    for name, _rel, drop, _var in TOOLS:
        G._shell_name_gate("the " + name + " tool", text[name], drop,
                           _var)
        if _unbound(text[name]) != [] or text[name].count(drop) != 1:
            _die("the {} tool: unbound {} / canonical line {} times".format(
                name, _unbound(text[name]), text[name].count(drop)))
    print("C1 the tracked trio passes (strict-first, no unbound name,"
          " each canonical drop self-mutates)")
    # the name gate is silent on the as-run rc=127 probe: an entrypoint
    # defect is the mirror gate's to catch (and B1 shows it does); the
    # drop line is the ATTEMPT's own era -- the as-run bytes are the r419
    # attempt, not the r422 shipped tool
    G._shell_name_gate("the as-run probe", as_run["attempt1_probe.sh"],
                       "PDIR=/root/build/p74probe_r419\n", "PDIR")

    def named(label, text, tool, *want):
        # the name gate's FIRST argument is the label its message leads
        # with; the tool index selects the canonical line + name
        _refuses(label, G._shell_name_gate, (label, text) + TOOLS[tool][2:],
                 *want)

    named("C2 the as-run build (BUILT)", as_run["attempt2_build.sh"], 1,
          "reads ['BUILT'] the tool never assigns")
    named("C3 the as-run ship (no strict mode)", as_run["attempt1_ship.sh"], 0,
          "the first command is 'export SSH_ASKPASS", "not set -euo pipefail")

    m = probe.replace(TOOLS[2][2], TOOLS[2][2] + 'echo "$GHOST"\n', 1)
    named("C4 a ghost bare read", m, 2, "reads ['GHOST']")
    named("C5 an arithmetic context",
          build + '\necho "$(( 1 + 2 ))"\n', 1,
          "arithmetic context lies outside")
    # a drop that flags NOTHING (a comment line): the canonical drop
    # self-mutates, so this arm needs a line the census never reads
    first = probe.split("\n", 1)[0] + "\n"
    _refuses("C6 the vacuity arm", G._shell_name_gate,
             ("C6 the vacuity arm", probe, first, TOOLS[2][3]), "VACUOUS")
    named("C7a the canonical stamp gone",
          build.replace(TOOLS[1][2], "", 1), 1, "reads ['BUILT']")
    named("C7b the canonical stamp reformatted",
          build.replace(TOOLS[1][2], "BUILT=x\n", 1), 1, "!= 1 times")
    moved = ship.replace("set -euo pipefail\n", "", 1)
    a = moved.index("export SSH_ASKPASS")
    moved = moved[:a] + moved[a:].replace("\n", "\nset -euo pipefail\n", 1)
    named("C8 the strict line moved", moved, 0,
          "the first command is 'export SSH_ASKPASS")

    # the three census corrections, each on a REAL tool's bytes
    df = 'cat > "$CTX/Dockerfile" <<DOCKERFILE_EOF\n'
    if build.count(df) != 1:
        _die("the build carries {} Dockerfile heredoc opens != 1".format(
            build.count(df)))
    m = build.replace(df, df + 'RUN echo "$GHOSTBODY"\n', 1)
    named("C9 a bare read in a heredoc BODY", m, 1, "reads ['GHOSTBODY']")
    m = probe + "X1=1 bash -c 'true'\necho \"$X1\"\n"
    named("C10 a prefix assignment read later", m, 2, "reads ['X1']")
    # a ${NAME<op>...} word is an EXPANSION context: the words of its
    # own message are not shell words, so an assignment-looking piece
    # of that message must not count (the first draft counted it)
    m = ship.replace(TOOLS[0][2], "X9=${ARC_DST:?usage: DST=/x}\n", 1)
    named("C11 an assignment-looking brace message", m, 0,
          "reads ['DST'] the tool never assigns")

    bash = _msys_bash()
    for tag, snip in LEGAL:
        got = G._shell_name_census(snip)
        if got is None or _unbound(snip) != []:
            _die("the census flags a LEGAL snippet: {} -> {}".format(tag, got))
        if _bash_kills(bash, snip):
            _die("a REAL bash dies on a snippet the corpus calls legal: " + tag)
    for tag, snip, want in FLAGGED:
        if _unbound(snip) != list(want):
            _die("the census flags {} != {} on {!r}".format(
                _unbound(snip), list(want), tag))
        if not _bash_kills(bash, snip):
            _die("a REAL bash SURVIVES a snippet the census flags: " + tag)
    for tag, snip in ARITH:
        if G._shell_name_census(snip) is not None or _bash_kills(bash, snip):
            _die("the arithmetic contract broke on " + tag)
    for tag, snip in FLOOR:
        if _unbound(snip) != [] or not _bash_kills(bash, snip):
            _die("the census FLOOR moved on {!r} -- unbound {}, real bash"
                 " dies {}: record the gain".format(
                     tag, _unbound(snip), _bash_kills(bash, snip)))
    print("C12 oracle: {} legal silent + survive, {} flagged + die,"
          " {} arithmetic refused + alive, floor {} (silent + lethal)".format(
              len(LEGAL), len(FLAGGED), len(ARITH), len(FLOOR)))


# ---- D: the breadth sweep
def _section_d():
    arithmetic = []
    silent = 0
    parsed = 0
    bash = _msys_bash()
    for path in sorted(glob.glob(os.path.join(AR, "*.sh"))):
        base = os.path.basename(path)
        if not re.search(r"_(ship|build|probe)_", base):
            continue
        text = _rd(path)
        # THE PARSE SWEEP (born at the r422 ship): a name-clean runner
        # can still fail to PARSE -- quote parity is invisible to the
        # census -- so every runner in the corpus goes through a real
        # bash -n, the arithmetic refusals included
        proc = subprocess.run([bash, "--norc", "-n"],
                              input=text.encode("utf-8"),
                              capture_output=True, timeout=120)
        if proc.returncode != 0:
            _die("{} does not parse (bash -n rc={}): {}".format(
                base, proc.returncode,
                proc.stderr.decode("utf-8", "replace").strip()[:200]))
        parsed += 1
        got = G._shell_name_census(text)
        if got is None:
            arithmetic.append(base)
            continue
        unbound = sorted(set(got[0]) - set(got[1]) - G._BASH_SPECIAL)
        if unbound:
            _die("the census flags {}: {} -- a false flag on a shipped"
                 " runner or a real unbound read: decide which".format(
                     base, unbound))
        silent += 1
    if silent < len(TOOLS):
        _die("the sweep found {} silent runners".format(silent))
    print("D breadth: {} shipped runners silent, {} parse-swept clean"
          " (bash -n over the corpus), {} arithmetic refusals ({})".format(
              silent, parsed, len(arithmetic), ", ".join(arithmetic)))
    return silent, arithmetic


# ---- E: the wiring
def _section_e():
    with open(os.path.join(REPO, GEN_REL), encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), GEN_REL)
    main = [n for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "main"]
    if len(main) != 1:
        _die("the generator carries {} main() definitions".format(len(main)))
    lines = {name: [] for name in GATES}
    writes = []
    for node in ast.walk(main[0]):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id in lines:
            lines[node.func.id].append(node.lineno)
        if node.func.id == "wr":
            writes.append(node.lineno)
    if not writes:
        _die("main() writes nothing -- the first-write line is unknown")
    for name in GATES:
        if len(lines[name]) != 1:
            _die("main() calls {} {} != 1 times".format(name, len(lines[name])))
        if lines[name][0] >= min(writes):
            _die("main() calls {} at line {}, after the first write at {}"
                 .format(name, lines[name][0], min(writes)))
    print("E wiring: each gate called once in main(), all before the first"
          " tool write (line {})".format(min(writes)))


# ---- F: the slice gates (the r422 additions, main() step 6b)
def _section_f(build):
    a = build.index(G.FENCE_OPEN) + len(G.FENCE_OPEN)
    z = build.index(G.FENCE_CLOSE, a)
    assert_text = build[a:z]
    i = assert_text.index(G.SLICE_BEG)
    j = assert_text.index(G.SLICE_END, i) + len(G.SLICE_END)
    slice_all = assert_text[i:j]

    # F0 the shipped bytes hold all three contracts
    G._ambient_gate(assert_text, slice_all)
    G._collision_gate(assert_text, slice_all)
    G._env_gate(assert_text, slice_all)
    print("F0 the shipped assert+slice pass the ambient, collision and"
          " env contracts")

    # F1 the slice reads a free name beyond the AMBIENT five (the class
    #    the r422 scope-aware census was born from: a name that resolves
    #    in the proof's own tree but never in the carrier's)
    m = slice_all.replace("os.environ", "o2s.environ", 1)
    if m == slice_all:
        _die("the F1 mutation did not apply")
    _refuses("F1 a free name beyond AMBIENT", G._ambient_gate,
             (assert_text, m), "beyond the AMBIENT contract", "'o2s'")

    # F2 the carrier drops an ambient bind before the slice
    m = assert_text.replace("import torch  # noqa: E402\n", "", 1)
    if m == assert_text:
        _die("the F2 mutation did not apply")
    _refuses("F2 the carrier loses an ambient name", G._ambient_gate,
             (m, slice_all), "does not module-bind the ambient names",
             "'torch'")

    # F3 the carrier binds a slice-owned _ho_ name (the except-as class
    #    the r422 handoff proof itself had to fix: an unprefixed bind in
    #    the carrier colliding with the slice's own naming class)
    m = assert_text.replace(G.SLICE_BEG, "_ho_ghost = 1\n" + G.SLICE_BEG, 1)
    if m == assert_text:
        _die("the F3 mutation did not apply")
    _refuses("F3 a slice-owned name in the carrier", G._collision_gate,
             (m, slice_all), "slice-owned name class", "'_ho_ghost'")

    # F4 the slice rebinds a carrier module name (its own subprocess
    #    import colliding with an injected carrier import)
    m = assert_text.replace(G.SLICE_BEG, "import subprocess\n" + G.SLICE_BEG,
                            1)
    if m == assert_text:
        _die("the F4 mutation did not apply")
    _refuses("F4 the slice rebinds a carrier module", G._collision_gate,
             (m, slice_all), "rebinds carrier module names", "'subprocess'")

    # F5 the env block lands after the first engine import (the singleton
    #    would read the lane's posture too late)
    m = "import vllm_gaudi.platform as _zz\n" + assert_text
    _refuses("F5 the env block after the engine import", G._env_gate,
             (m, slice_all), "does not precede the first engine import")

    # F6 the carrier env dict drifts one item from the slice's own
    m = assert_text.replace(
        '_ARC_LMC_ENV = {\n    "LMCACHE_USE_EXPERIMENTAL_API"',
        '_ARC_LMC_ENV = {\n    "DOCTORED_LMCACHE_USE_EXPERIMENTAL_API"', 1)
    if m == assert_text:
        _die("the F6 mutation did not apply")
    _refuses("F6 the env dict drifts", G._env_gate,
             (m, slice_all), "diverges from the slice's own")


# ---- G: the machinery gate (the carried region == the r419 blob + the
# ---- counted renames, re-proven against the generator's own text)
# the mutated copy lives INSIDE tools/ar (a dotfile): the generator
# derives REPO as three dirnames up from its own __file__, so a
# temp-dir copy dies on the git call (exit 128) instead of the drift --
# and the copy is removed in a finally, leaving nothing behind
MUT_REL = os.path.join(AR, ".r422_gate_selftest_mut.py")


def _mutated_generator(old, new):
    """a repo-depth copy of the generator carrying ONE counted mutation.
    The module is built by compile() + exec over the mutated text, NEVER
    through a path loader: a loader consults the bytecode cache keyed by
    (source mtime to the SECOND, source size), and two same-size
    mutations written within one second hand the SECOND module the
    FIRST one's bytecode -- constant tables included -- while the gate
    under test reads the NEW source off the disk by path: the G2 arm
    went VACUOUS on exactly that (the re-run of 2026-12-13; it had
    passed at the commit by a second's luck). exec leaves no
    __pycache__ entry either"""
    src = _rd(os.path.join(REPO, GEN_REL))
    if src.count(old) != 1:
        _die("the G mutation needle {!r} x{} != 1".format(
            old, src.count(old)))
    mutated = src.replace(old, new, 1)
    with open(MUT_REL, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(mutated)
    mod = types.ModuleType("r422_make_tool_pair_mut")
    mod.__file__ = MUT_REL
    sys.modules[mod.__name__] = mod
    exec(compile(mutated, MUT_REL, "exec"), mod.__dict__)
    return mod


def _section_g():
    # G0 the shipped generator passes (the region re-derives clean)
    G.machinery_gate()
    print("G0 the shipped generator's machinery region re-derives clean")
    try:
        # G1 a hand edit inside the carried region (one byte): the region
        #    no longer equals the blob + the renames
        M = _mutated_generator("def dry_run(c, assert_text):",
                               "def dry_run(c, assert_textX):")
        _refuses("G1 a hand-edited machinery region", M.machinery_gate, (),
                 "drifted")

        # G2 a drifted rename table (the new form grew one byte): the
        #    blob + the mutated renames no longer rebuild the region
        M = _mutated_generator("'ST = pathlib.Path(\"/tmp/p74t_st\")', 1),",
                               "'ST = pathlib.Path(\"/tmp/p74t_stX\")', 1),")
        _refuses("G2 a drifted MACHINERY_RENAMES new form", M.machinery_gate,
                 (), "drifted")
    finally:
        if os.path.exists(MUT_REL):
            os.remove(MUT_REL)
        sys.modules.pop("r422_make_tool_pair_mut", None)


# ---- H: the slice-head gate (5f) + the parse gate (5g) -- born at the r422
# ---- ship: the first trio passed every text gate and two of its three tools
# ---- did not parse (the ship died at the bash parse BEFORE its first ssh)
# the ship tail's line continuation: TWO backslashes is the r419 template's
# form (an escaped backslash, then the closing quote); ONE is the convicted
# form (an escaped quote -- the string runs on past its newline and the
# quote parity flips through the rest of the file)
GOOD_TAIL = "r422_probe_p74t.sh " + "\\" * 2 + '"' + "\n"
SHORT_TAIL = "r422_probe_p74t.sh " + "\\" + '"' + "\n"


def _section_h(ship, build, probe, a22):
    tools = {"ship": ship, "build": build}

    # H0 the shipped trio: every head stands once and every tool parses
    G._head_gate(tools)
    G._parse_gate(ship, build, probe)
    print("H0 the shipped trio: every slice head stands once, all three"
          " tools parse (bash -n)")

    # H1 the convicted ship tail: one backslash short
    if ship.count(GOOD_TAIL) != 1:
        _die("the ship carries the two-backslash tail {} != 1 times".format(
            ship.count(GOOD_TAIL)))
    _refuses("H1 the one-backslash-short ship tail", G._parse_gate,
             (ship.replace(GOOD_TAIL, SHORT_TAIL, 1), build, probe),
             "ship tool does not parse", "bash -n")

    # H2/H3 the convicted dropped heads (each leaves its ' (...' or bare
    #    word remainder unquoted): the head gate counts 0, the parse dies
    for tag, tool, head in (
            ("H2 the ship's dropped serve-law header", "ship",
             "# the serve build law, RIG-SIDE"),
            ("H3 the build's dropped staged-delta header", "build",
             "# --- staged delta refuses")):
        if tools[tool].count(head) != 1:
            _die("the {} tool carries the head {!r} {} != 1 times".format(
                tool, head, tools[tool].count(head)))
        m = dict(tools)
        m[tool] = tools[tool].replace(head, "", 1)
        _refuses(tag + " [head gate]", G._head_gate, (m,),
                 "0 != 1 times", head)
        _refuses(tag + " [parse gate]", G._parse_gate,
                 (m["ship"], m["build"], probe),
                 tool + " tool does not parse", "bash -n")

    # H4 a doubled carry (the head re-emitted twice)
    m = dict(tools)
    m["build"] = build.replace(
        "# --- base image refuses:",
        "# --- base image refuses:\n# --- base image refuses:", 1)
    _refuses("H4 a doubled head", G._head_gate, (m,), "2 != 1 times")

    try:
        # H5 a head-table row without its carry (the table drifted one
        #    byte): the census of the census refuses
        M = _mutated_generator(
            '("# the serve build law, RIG-SIDE", "# the serve build law, RIG-SIDE"),',
            '("# the serve build law, RIG-SIDEX", "# the serve build law, RIG-SIDE"),')
        _refuses("H5 a head-table row without its carry", M._head_gate,
                 (tools,), "census of the census", "RIG-SIDEX")

        # H6 a carry reverted to a raw slice_once: THE READER LAW fires
        #    first, where the table census could mask it
        M = _mutated_generator("serve, _, _ = slice_with_head(",
                               "serve, _, _ = slice_once(")
        _refuses("H6 a carry reverted to a raw slice_once", M._head_gate,
                 (tools,), "raw slice_once", "'ship_serve_carry'")
    finally:
        if os.path.exists(MUT_REL):
            os.remove(MUT_REL)
        sys.modules.pop("r422_make_tool_pair_mut", None)

    # H7-H11 THE REAL BYTES: the first-cut trio the ship run of 2026-12-13
    #    died on (bank attempt 1, md5-pinned above). Each tool dies on its
    #    own, at the line the run reported
    a_ship = a22["attempt1_ship.sh"]
    a_build = a22["attempt1_build.sh"]
    _refuses("H7 the attempt-1 ship, real bytes", G._parse_gate,
             (a_ship, build, probe), "ship tool does not parse", "line 730")
    _refuses("H8 the attempt-1 build, real bytes", G._parse_gate,
             (ship, a_build, probe), "build tool does not parse", "line 85")
    _refuses("H9 the attempt-1 trio, real bytes", G._head_gate,
             ({"ship": a_ship, "build": a_build},), "0 != 1 times")
    real = {"ship": a_ship, "build": a_build}
    missing = sorted(final for tool, rows in G.SLICE_HEADS.items()
                     for _call, final in rows
                     if real[tool].count(final) == 0)
    # exactly the four carry heads; the probe-gate head (the one site
    # that re-emitted by hand) stood
    if len(missing) != 4 or any(
            "p74t_probe_ok" in m for m in missing):
        _die("the attempt-1 bytes miss {} heads != the four carry heads: {}"
             .format(len(missing), missing))
    if a_ship.count(SHORT_TAIL) != 1:
        _die("the attempt-1 ship carries the short tail {} != 1 times".format(
            a_ship.count(SHORT_TAIL)))
    print("H9 census: the attempt-1 bytes miss exactly the four carry heads"
          " + carry the one-backslash tail")

    # H10/H11 each ship defect is fatal ON ITS OWN: the tail repaired
    #     alone still dies on the dropped header (the unclosed subshell
    #     runs to end of file); the header repaired alone still dies at
    #     line 730
    head_needle = "\n (the r388/r391 precedent: the r386 build\n"
    if a_ship.count(head_needle) != 1:
        _die("the attempt-1 ship carries the headless serve header {} != 1"
             " times".format(a_ship.count(head_needle)))
    _refuses("H10 the attempt-1 ship, ONLY the tail repaired",
             G._parse_gate,
             (a_ship.replace(SHORT_TAIL, GOOD_TAIL, 1), build, probe),
             "ship tool does not parse", "unexpected end of file")
    _refuses("H11 the attempt-1 ship, ONLY the header repaired",
             G._parse_gate,
             (a_ship.replace(
                 head_needle,
                 "\n# the serve build law, RIG-SIDE (the r388/r391 precedent:"
                 " the r386 build\n", 1), build, probe),
             "ship tool does not parse", "line 730")


def main():
    text = {}
    for name, rel, _drop, _var in TOOLS:
        text[rel] = _rd(os.path.join(AR, rel))
    as_run = _load_attempts(AS_RUN, ATTEMPTS, "the as-run refusal arms")
    a22 = _load_attempts(AS_RUN_422, ATTEMPTS_422, "the attempt-1 arms")
    build, probe, ship = (text[TOOLS[1][1]], text[TOOLS[2][1]],
                          text[TOOLS[0][1]])
    _section_a(build, probe)
    _front_gate(_msys_bash(), build)
    _section_b(build, probe, as_run["attempt1_probe.sh"])
    _section_c(ship, build, probe, as_run)
    silent, arithmetic = _section_d()
    _section_e()
    _section_f(build)
    _section_g()
    _section_h(ship, build, probe, a22)
    print("R422_GATES_OK (A 6 + B 7 + C 13 + F 7 + G 3 + H 12 + the {}-snippet"
          " oracle; D {} runners silent / {} arithmetic; E wired over the"
          " {} gates)".format(
              len(LEGAL) + len(FLAGGED) + len(ARITH) + len(FLOOR),
              silent, len(arithmetic), len(GATES)))


if __name__ == "__main__":
    main()
