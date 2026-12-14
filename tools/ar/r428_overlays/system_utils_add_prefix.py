"""THE vllm 0.30.0 LOG PREFIXER -- the image's OWN bytes, extracted.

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

CYAN = "\033[0;36m"
RESET = "\033[0;0m"
envs = SimpleNamespace(NO_COLOR=False, VLLM_LOGGING_COLOR="auto")


def _add_prefix(file: TextIO, worker_name: str, pid: int) -> None:
    """Add colored prefix to file output for log decoration."""
    is_tty = hasattr(file, "isatty") and file.isatty()
    if (
        envs.NO_COLOR
        or envs.VLLM_LOGGING_COLOR == "0"
        or (envs.VLLM_LOGGING_COLOR != "1" and not is_tty)
    ):
        prefix = f"({worker_name} pid={pid}) "
    else:
        prefix = f"{CYAN}({worker_name} pid={pid}){RESET} "
    # Use the original write to avoid nesting prefixes on repeated calls.
    file_write = getattr(file, "_original_write", file.write)

    def write_with_prefix(s: str):
        if not s:
            return
        if file.start_new_line:  # type: ignore[attr-defined]
            file_write(prefix)
        idx = 0
        while (next_idx := s.find("\n", idx)) != -1:
            next_idx += 1
            file_write(s[idx:next_idx])
            if next_idx == len(s):
                file.start_new_line = True  # type: ignore[attr-defined]
                return
            file_write(prefix)
            idx = next_idx
        file_write(s[idx:])
        file.start_new_line = False  # type: ignore[attr-defined]

    file.start_new_line = True  # type: ignore[attr-defined]
    file._original_write = file_write  # type: ignore[attr-defined]
    file.write = write_with_prefix  # type: ignore[method-assign]
