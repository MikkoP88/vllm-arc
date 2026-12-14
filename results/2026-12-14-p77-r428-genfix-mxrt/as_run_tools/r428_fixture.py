#!/usr/bin/env python3
"""r428 -- THE PREFIX FIXTURE: the image's OWN log prefixer, extracted.

THE CENSUS LINE-FORM DEFECT (the r427 verdict): every worker print() in the
live serve log carries a process prefix at column 0 --
``(Worker_TP0 pid=963) [r427mx] store tier=mam si=1 start=0 ...`` -- and the
r427 census matched ``startswith("[r427mx] store")`` at column 0, reading 0
of 2392 registry lines. The prefix is written by
``vllm/utils/system_utils.py:_add_prefix``, installed on sys.stdout AND
sys.stderr by ``decorate_logs()`` (the EngineCore: ``vllm/v1/engine/core.py``
1301-1303; each TP worker: ``vllm/v1/executor/multiproc_executor.py`` 1062
``setup_proc_title_and_log_prefix`` -> ``"Worker" + "_TP{rank}"``).

This tool EXTRACTS that function from the banked capture of the image's own
bytes (never a retype) and emits it as a standalone module the r428 census
is proven against -- on the host (the selftest's prefix-coupling arm) and in
the image (the mx proof's arm H prints through the image's OWN
``system_utils._add_prefix``, the very object the engine runs).

PROVENANCE:
  image vllm-arc:v0.30.0-b70-p74t (tools/ar/r428_overlays/logform/image.txt)
  file  /opt/venv/lib/python3.12/site-packages/vllm/utils/system_utils.py
        md5 03fbcb99e68dac3619abb41050633df7, 333 lines
  body  file lines 201-234 == logform5.txt display rows L52+149..L85+149
        (tools/ar/r428_overlays/r428_logform_capture5.sh -- the in-image
        transient: docker run --rm --network none, NO engine boot, NO GPU)
  seat  file line 17 ``import vllm.envs as envs`` (the MODULE: the names are
        read at call time -- vllm/envs.py 829-843, defaults "1" / "auto" /
        "0"), file lines 27-28 CYAN / RESET (logform6.txt,
        r428_logform_capture6.sh).

STUBS for the names the function resolves at call time (the image binds them
at its import seat): ``envs`` -- any object carrying NO_COLOR and
VLLM_LOGGING_COLOR (the image defaults: a NON-TTY stream takes the plain
branch -- the serve log is a redirected file); CYAN / RESET -- the image's
own values; TextIO (typing).

THE PREFIX SEMANTICS (derived from the body and checked by the self-test
below): the prefix is written at the head of EVERY line; a write spanning
several newlines gets the prefix after each inner newline; a bare ``"\\n"``
write gets a prefix too (the r427 bank: 2 such lines); an empty write
writes nothing; consecutive partial writes share one prefix (the
``_original_write`` seat also makes repeated calls non-nesting).
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OV = ROOT / "tools" / "ar" / "r428_overlays"
LOG5 = OV / "logform" / "logform5.txt"
LOG6 = OV / "logform" / "logform6.txt"
OUT = OV / "system_utils_add_prefix.py"

LOG5_MD5 = "78b28bdb2d1f9dd8ac97a9242af534ff"
LOG6_MD5 = "a801bbfc12bc01f63cef71747b9b7f32"
SRC_MD5 = "03fbcb99e68dac3619abb41050633df7"
FIRST, LAST = 52, 85
ROW = re.compile(r"^L(\d+)\+149\t(.*)$")
NUM = re.compile(r"^ +(\d+)\t(.*)$")

OK = "R428_FIXTURE_OK"
FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    if not ok:
        FAILS.append(f"{name} {detail}".strip())
    return ok


def md5(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


HEAD = '''"""THE vllm 0.30.0 LOG PREFIXER -- the image's OWN bytes, extracted.

The live serve log's registry lines carry a process prefix at column 0:
``(Worker_TP0 pid=963) [r427mx] store tier=mam si=1 start=0 ...`` -- written
by vllm/utils/system_utils.py:_add_prefix, installed on sys.stdout AND
sys.stderr by decorate_logs() (the EngineCore: vllm/v1/engine/core.py
1301-1303; each TP worker: vllm/v1/executor/multiproc_executor.py 1062
setup_proc_title_and_log_prefix). The r427 census matched
startswith("[r427mx] store") at column 0 and read 0 of 2392 registry lines.
The r428 census strips this prefix once per line; THIS module is the
prefixer it is proven against (the host twin of the mx proof's arm H, which
prints through the image's own object).

PROVENANCE (never a retype -- extracted by tools/ar/r428_fixture.py):
image vllm-arc:v0.30.0-b70-p74t, file
/opt/venv/lib/python3.12/site-packages/vllm/utils/system_utils.py
md5 03fbcb99e68dac3619abb41050633df7 (333 lines): the function body = file
lines 201-234, captured by tools/ar/r428_overlays/r428_logform_capture5.sh
(tools/ar/r428_overlays/logform/logform5.txt, display rows L52+149-L85+149);
CYAN / RESET = file lines 27-28 and the envs seat = file line 17
("import vllm.envs as envs" -- the MODULE; NO_COLOR / VLLM_LOGGING_COLOR
are read at call time, vllm/envs.py 829-843: defaults "0" / "auto"), captured
by r428_logform_capture6.sh (logform6.txt).

STUBS for the names the function resolves at call time: ``envs`` -- set by
the caller to any object carrying NO_COLOR and VLLM_LOGGING_COLOR (the
image defaults below: a non-tty stream takes the plain branch); CYAN /
RESET -- the image's own values; TextIO (typing).
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import TextIO

CYAN = "\\033[0;36m"
RESET = "\\033[0;0m"
envs = SimpleNamespace(NO_COLOR=False, VLLM_LOGGING_COLOR="auto")


'''


def rows(text: str, rx: re.Pattern[str]) -> dict[int, str]:
    out: dict[int, str] = {}
    for ln in text.split("\n"):
        m = rx.match(ln)
        if m:
            check(f"row {m.group(1)} twice", int(m.group(1)) not in out)
            out[int(m.group(1))] = m.group(2)
    return out


def extract() -> tuple[str, str, str, str]:
    """The function body + CYAN + RESET + the envs seat, from the captures."""
    t5 = LOG5.read_bytes()
    check("logform5 md5", md5(t5) == LOG5_MD5, md5(t5))
    t6 = LOG6.read_bytes()
    check("logform6 md5", md5(t6) == LOG6_MD5, md5(t6))
    s5 = t5.decode("utf-8")
    s6 = t6.decode("utf-8")
    check("CR bytes", b"\r" not in t5 and b"\r" not in t6)
    check(
        "the capture's own provenance line",
        f"FILE vllm/utils/system_utils.py md5={SRC_MD5} lines=333" in s5
        and f"FILE vllm/utils/system_utils.py md5={SRC_MD5} lines=333" in s6,
    )
    r5 = rows(s5, ROW)
    body = []
    for n in range(FIRST, LAST + 1):
        check(f"row L{n}+149 present", n in r5)
        if n in r5:
            body.append(r5[n])
    body_text = "\n".join(body) + "\n"
    r6 = rows(s6, NUM)
    check("CYAN seat", r6.get(27) == 'CYAN = "\\033[0;36m"', repr(r6.get(27)))
    check("RESET seat", r6.get(28) == 'RESET = "\\033[0;0m"', repr(r6.get(28)))
    check(
        "the envs seat",
        r6.get(17) == "import vllm.envs as envs",
        repr(r6.get(17)),
    )
    check("envs defaults", 'lambda: os.getenv("VLLM_LOGGING_COLOR", "auto")' in s6)
    return body_text, r6.get(27, ""), r6.get(28, ""), r6.get(17, "")


def self_test(text: str) -> None:
    """The emitted module, executed: the prefix semantics on a Sink."""
    ns: dict = {"__name__": "fixture"}
    exec(compile(text, str(OUT.name), "exec"), ns)  # noqa: S102
    fn = ns["_add_prefix"]

    class Sink:
        def __init__(self) -> None:
            self.out: list[str] = []

        def write(self, s: str) -> None:
            self.out.append(s)

        def flush(self) -> None:
            pass

        def isatty(self) -> bool:
            return False

    # plain branch (the image defaults: a non-tty stream)
    k = Sink()
    fn(k, "Worker_TP0", 963)
    k.write("[r427mx] store tier=idx\n")
    k.write("a\nb\n")
    k.write("\n")
    k.write("")
    k.write("x")
    k.write("y\n")
    got = "".join(k.out)
    want = (
        "(Worker_TP0 pid=963) [r427mx] store tier=idx\n"
        "(Worker_TP0 pid=963) a\n"
        "(Worker_TP0 pid=963) b\n"
        "(Worker_TP0 pid=963) \n"
        "(Worker_TP0 pid=963) xy\n"
    )
    check("plain branch", got == want, repr(got))
    # non-nesting: a second call reuses the original write
    fn(k, "Worker_TP0", 963)
    k.write("z\n")
    check("non-nesting", "".join(k.out) == want + "(Worker_TP0 pid=963) z\n")
    # colored branch (the tty / VLLM_LOGGING_COLOR=1 twin)
    ns["envs"].NO_COLOR = False
    ns["envs"].VLLM_LOGGING_COLOR = "1"
    c = Sink()
    fn(c, "EngineCore", 719)
    c.write("[mxwrap] installed\n")
    check(
        "colored branch",
        "".join(c.out) == "\x1b[0;36m(EngineCore pid=719)\x1b[0;0m [mxwrap] installed\n",
        repr("".join(c.out)),
    )
    # NO_COLOR forces the plain branch even with VLLM_LOGGING_COLOR=1
    ns["envs"].NO_COLOR = True
    p = Sink()
    fn(p, "EngineCore", 719)
    p.write("q\n")
    check("NO_COLOR wins", "".join(p.out) == "(EngineCore pid=719) q\n")


def main() -> int:
    body, cyan, reset, seat = extract()
    if FAILS:
        print("R428_FIXTURE_FAIL " + " | ".join(FAILS))
        return 1
    # HEAD carries the provenance + the stubs (the image order: the
    # constants at 27-28, the envs seat at 17, the function at 201-234);
    # the body follows VERBATIM and nothing follows the body.
    text = HEAD + body
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(text.encode("utf-8"))
    self_test(text)
    if FAILS:
        print("R428_FIXTURE_FAIL " + " | ".join(FAILS))
        return 1
    back = OUT.read_bytes()
    print(
        f"{OK} body_lines={len(body.splitlines())} "
        f"src_md5={SRC_MD5} out_md5={md5(back)} "
        f"seat='{seat}' cyan='{cyan}' reset='{reset}'"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
