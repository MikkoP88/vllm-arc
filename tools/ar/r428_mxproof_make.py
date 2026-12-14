#!/usr/bin/env python3
"""r428_mxproof_make.py -- derive the r428 mx registry proof from the
tracked r427 proof by counted exact-once edits (the as-run identity law:
r428 ships its OWN proof, never the prior leg's bytes under a new name).

Input (md5-gated before a byte is read):
  tools/ar/r427_mxproof.py             the r427 proof (45 checks)
Outputs (DERIVED, never hand-edited):
  tools/ar/r428_mxproof.py             + ARM T THE PREFIX COUPLING (7 checks
                                       -> 52), the marker ids swapped, the
                                       --runner / --runner-md5 operands
  tools/ar/r428_overlays/DERIVATION-r428_mxproof.py.diff

ARM T closes the r427 escape at its source: the r427 census matched its
forms at column 0 while every live registry line carries the image's own
log prefix there (vllm/utils/system_utils.py:_add_prefix -- the import
proven in the transient, banked at logform/logform7.txt: 5.1 s, module md5
03fbcb99e68dac3619abb41050633df7, envs the real module). The proof mounts
the leg's runner, extracts the census seat from its bytes, prints its OWN
registry lines through the IMAGE'S prefixer on a real file (plain /
colored / bare) and reads them back through that census.
"""
import hashlib
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import r424_make_runner as base  # noqa: E402

base.FAIL = "R428_MXPROOF_MAKE_FAIL"
base.OK = "R428_MXPROOF_MAKE_OK"

SRC_REL = "tools/ar/r427_mxproof.py"
SRC_MD5 = "9e2a35bf955cad52900011a5c7cbb4ba"
OUT_REL = "tools/ar/r428_mxproof.py"
DIFF_REL = "tools/ar/r428_overlays/DERIVATION-r428_mxproof.py.diff"
WANT_CHECKS = 52

DOC_HEAD_OLD = (
    '"""r427_mxproof.py -- the offline CPU proof of the r427 IDX/MAMBA\n'
    "ROUND-TRIP REGISTRY (the block the r427 generator APPENDS to the r424\n"
    "probe overlay).\n")
DOC_HEAD_NEW = (
    '"""r428_mxproof.py -- the offline CPU proof of the r427 IDX/MAMBA\n'
    "ROUND-TRIP REGISTRY + ARM T THE PREFIX COUPLING. DERIVED, never\n"
    "hand-edited: the output of tools/ar/r428_mxproof_make.py over the\n"
    "tracked r427 proof tools/ar/r427_mxproof.py (md5 " + SRC_MD5 + ") -- the\n"
    "r427 arms ride byte-identical under the r428 marker ids.\n")

ARM_G_TAIL_OLD = (
    "  G   the LINE-FORM census: every line the arms printed starts with a\n"
    "      prefix the runner's census parses\n"
    "\n"
    "Its FAIL is a REFUSAL:")
ARM_G_TAIL_NEW = (
    "  G   the LINE-FORM census: every line the arms printed starts with a\n"
    "      prefix the runner's census parses\n"
    "  T   ARM T -- THE PREFIX COUPLING (the r427 escape: its census matched\n"
    "      the registry forms at column 0 and read 0 of 2392 live lines, every\n"
    "      one prefixed by the image's own log prefixer). THIS proof mounts the\n"
    "      leg's runner (md5 == the pin), extracts the census seat from its\n"
    "      bytes (the heredoc under mx_census_all), prints its OWN registry\n"
    "      lines through the IMAGE'S vllm.utils.system_utils._add_prefix on a\n"
    "      real file (plain / colored / bare) and reads them back through that\n"
    "      census: pfx == the lines printed, nopfx and stray exactly what the\n"
    "      form dictates; the r427 column-0 rule runs beside as the blind\n"
    "      control (0 of N -- the escape reproduced on the same bytes)\n"
    "\n"
    "Its FAIL is a REFUSAL:")

USAGE_OLD = (
    "    --r424-md5 <md5>'\n"
    "Prints R428_MXPROOF_OK checks=<n> fails=<m> on the green path.\n")
USAGE_NEW = (
    "    --r424-md5 <md5> --adapter <adapter> --adapter-md5 <md5> \\\n"
    "     --runner /tmp/runner.sh --runner-md5 <md5>'\n"
    "Prints R428_MXPROOF_OK checks=<n> fails=<m> on the green path.\n")

BLOCK_ONLY_OLD = "the proof-of-record marker -- and the runner does not run it.\n\"\"\"\n"
BLOCK_ONLY_NEW = (
    "the proof-of-record marker -- and the runner does not run it; arm T is\n"
    "skipped on that path (no runner mounted).\n"
    "\"\"\"\n")

IMPORTS_OLD = "import os\nimport sys\nimport tempfile\n"
IMPORTS_NEW = "import os\nimport re\nimport subprocess\nimport sys\nimport tempfile\n"

ARGS_OLD = '    ap.add_argument("--block-only", action="store_true",\n'
ARGS_NEW = (
    '    ap.add_argument("--runner", default=None,\n'
    "                    help=\"the leg's runner, mounted read-only: arm T extracts the mx \"\n"
    "                         \"census seat from these bytes and reads this proof's own \"\n"
    "                         \"prefixed lines back through it\")\n"
    '    ap.add_argument("--runner-md5", default=None,\n'
    "                    help=\"the md5 the mounted runner must carry (the ship's pin)\")\n"
    '    ap.add_argument("--block-only", action="store_true",\n')

RESTORE_OLD = "    sys.stdout = REAL\n    sys.stderr = REAL_ERR\n    for nm in FAILS:\n"

ARM_T = r'''    # ---- T: ARM T -- THE PREFIX COUPLING (the r427 escape, closed at the
    # source). The authoring pre-check has no runner mounted: skipped.
    if not args.block_only:
        mx_lines = [ln for ln in sink.lines if ln.startswith("[r427mx]")]
        bt_lines = [ln for ln in boot_sink.lines if ln.startswith("[mxwrap]")]
        runner = b""
        if args.runner is not None:
            with open(args.runner, "rb") as fh:
                runner = fh.read()
        check("T1 the mounted runner is the shipped bytes (md5 == the pin; no CR byte)",
              args.runner is not None and bool(args.runner_md5)
              and md5(runner) == args.runner_md5 and b"\r" not in runner)
        seat = '  python3 - "$D/bat/win" "$D/serveC_afterbat.log" <<\'PYEOF\'\n'
        rlines = runner.decode("utf-8", "replace").split("\n")
        seats = [i for i, ln in enumerate(rlines) if ln + "\n" == seat]
        census_src = ""
        if len(seats) == 1:
            end = rlines.index("PYEOF", seats[0] + 1)
            census_src = "\n".join(rlines[seats[0] + 1:end]) + "\n"
        check("T2 the census seat is in the mounted runner EXACTLY once (the heredoc "
              "under mx_census_all, its body closed by the first PYEOF)",
              len(seats) == 1 and len(census_src) > 1000)
        try:
            compile(census_src, "runner_census", "exec")  # noqa: S102
            t3 = True
        except SyntaxError:
            t3 = False
        check("T3 the extracted census seat compiles", t3)
        tdir = tempfile.mkdtemp(prefix="r428_mxproof_")
        wdir = os.path.join(tdir, "win")
        os.mkdir(wdir)
        p2 = os.path.join(wdir, "P2.log")
        p1 = os.path.join(wdir, "P1.log")
        serve = os.path.join(tdir, "serve.log")

        def emit(path, lines, name, pidx, colored):
            """Print lines through the IMAGE'S OWN prefixer on a real file
            (the object decorate_logs installs on stdout AND stderr)."""
            import vllm.utils.system_utils as su
            old = (su.envs.NO_COLOR, su.envs.VLLM_LOGGING_COLOR)
            if colored:
                su.envs.NO_COLOR, su.envs.VLLM_LOGGING_COLOR = False, "1"
            try:
                with open(path, "a", encoding="utf-8", newline="\n") as fh:
                    su._add_prefix(fh, name, pidx)
                    for ln in lines:
                        print(ln, file=fh)
            finally:
                su.envs.NO_COLOR, su.envs.VLLM_LOGGING_COLOR = old

        def readback():
            """The extracted census over the temp window dir + serve log
            (python - : the program on stdin, the heredoc's own form)."""
            proc = subprocess.run([sys.executable, "-", wdir, serve],
                                  input=census_src.encode("utf-8"),
                                  capture_output=True, timeout=120)
            out = proc.stdout.decode("utf-8", "replace").split("\n")

            def kv(ln):
                d = {}
                for w in ln.split():
                    if "=" in w:
                        k, v = w.split("=", 1)
                        d[k] = v
                return d
            win = [kv(ln) for ln in out if ln.startswith("mx_census P2 ")]
            nat = [kv(ln) for ln in out if ln.startswith("mx_census P1 ")]
            boot = [kv(ln) for ln in out if ln.startswith("mx_boot ")]
            gate = [kv(ln) for ln in out if ln.startswith("mx_gate ")]
            return (proc.returncode, (win[0] if len(win) == 1 else {}),
                    (nat[0] if len(nat) == 1 else {}), (boot[0] if len(boot) == 1 else {}),
                    (gate[0] if len(gate) == 1 else {}))

        n = len(mx_lines)
        b = len(bt_lines)

        # T4 PLAIN: the redirected-stream form the live serve log carries
        emit(p2, mx_lines, "Worker_TP0", 4242, False)
        emit(serve, bt_lines, "EngineCore", 4243, False)
        rc, win, nat, boot, gate = readback()
        check("T4 THE PLAIN FORM: this proof's own registry lines printed through "
              "the image's _add_prefix (Worker_TP0) + its boot lines (EngineCore) "
              "read back by the extracted census -- pfx == the lines printed, "
              "nopfx = stray = 0, names exact",
              rc == 0 and n >= 20 and b >= 5
              and (win.get("pfx"), win.get("nopfx"), win.get("stray")) == (str(n), "0", "0")
              and (boot.get("pfx"), boot.get("nopfx"), boot.get("stray")) == (str(b), "0", "0")
              and (gate.get("pfx"), gate.get("nopfx"), gate.get("stray"))
              == (str(n + b), "0", "0")
              and gate.get("names") == f"EngineCore:{b},Worker_TP0:{n}")
        # T5 COLORED: the tty form (CYAN / RESET wrapped), ANSI-stripped first
        emit(p2, mx_lines, "Worker_TP1", 5252, True)
        with open(p2, "rb") as fh:
            data = fh.read()
        rc, win, nat, boot, gate = readback()
        check("T5 THE COLORED FORM: the CYAN/RESET-wrapped prefix is stripped "
              "(ANSI first) -- pfx doubles, stray stays 0, the escape bytes in "
              "the file",
              rc == 0 and b"\x1b[0;36m" in data
              and (win.get("pfx"), win.get("nopfx"), win.get("stray"))
              == (str(2 * n), "0", "0")
              and gate.get("names") == f"EngineCore:{b},Worker_TP0:{n},Worker_TP1:{n}")
        # T6 BARE: the offline proof's own form (the r427 tests printed this)
        with open(p1, "w", encoding="utf-8", newline="\n") as fh:
            for ln in mx_lines:
                print(ln, file=fh)
        rc, win, nat, boot, gate = readback()
        check("T6 THE BARE TWIN: unprefixed lines read as nopfx, never stray -- "
              "the census reads both forms",
              rc == 0 and (nat.get("pfx"), nat.get("nopfx"), nat.get("stray"))
              == ("0", str(n), "0")
              and (gate.get("pfx"), gate.get("nopfx"), gate.get("stray"))
              == (str(2 * n + b), str(n), "0"))
        # T7 THE BLIND CONTROL: the r427 column-0 rule on the same bytes
        ansi = re.compile(rb"\x1b\[[0-9;]*m")
        raws = data.split(b"\n")
        col0 = [r for r in raws if ansi.sub(b"", r).startswith(b"[r427mx]")]
        anywhere = [r for r in raws if b"[r427mx]" in r]
        check("T7 THE BLIND CONTROL: the r427 column-0 rule reads 0 of the "
              "prefixed registry lines (the escape reproduced on these very "
              "bytes) while the stripped rule reads them all",
              len(anywhere) == 2 * n and not col0)

'''


def derive():
    data = (ROOT / SRC_REL).read_bytes()
    got = hashlib.md5(data).hexdigest()
    if got != SRC_MD5:
        raise SystemExit(f"{base.FAIL}: the r427 proof md5 {got} != the pinned {SRC_MD5}")
    if b"\r" in data:
        raise SystemExit(f"{base.FAIL}: CR bytes in the r427 proof")
    src = data.decode("utf-8")
    out = re.sub(r"R427_", "R428_", src)
    for what, old, new in (
            ("the docstring head", DOC_HEAD_OLD, DOC_HEAD_NEW),
            ("the arm T paragraph", ARM_G_TAIL_OLD, ARM_G_TAIL_NEW),
            ("the usage", USAGE_OLD, USAGE_NEW),
            ("the block-only note", BLOCK_ONLY_OLD, BLOCK_ONLY_NEW),
            ("the imports", IMPORTS_OLD, IMPORTS_NEW),
            ("the runner operands", ARGS_OLD, ARGS_NEW),
            ("the p1 flag name", '"r427_mxproof_p1.on"', '"r428_mxproof_p1.on"'),
            ("arm T", RESTORE_OLD, ARM_T + RESTORE_OLD)):
        out = base.replace_once(out, old, new, what)
    if "@@" in out:
        raise SystemExit(f"{base.FAIL}: an unresolved @@PLACEHOLDER@@ survived")
    checks = len(re.findall(r"(?m)^\s*(?:check\()", out))
    if checks != WANT_CHECKS:
        raise SystemExit(f"{base.FAIL}: check sites {checks} (want {WANT_CHECKS})")
    compile(out, OUT_REL, "exec")
    return src, out, checks


def main():
    src, out, checks = derive()
    md5 = hashlib.md5(out.encode("utf-8")).hexdigest()
    (ROOT / OUT_REL).write_bytes(out.encode("utf-8"))
    (ROOT / DIFF_REL).write_bytes(
        base.udiff(src, out, "a/" + SRC_REL, "b/" + OUT_REL).encode("utf-8"))
    print(f"{base.OK} md5={md5} checks={checks} src={SRC_MD5} diff={DIFF_REL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
