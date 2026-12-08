#!/usr/bin/env python3
"""r383_freeze_splice.py -- the bankchain freeze-splice helper for the
r383 close-out (the r342/r346/r347 sequence; r348 splices the same
way). Runs <tool> --freeze, captures the emitted blocks, and replaces
EXACTLY the named blocks in the tool's own source -- never a manual
re-assembly (the FROZEN_WIRING 3x-bite law: r348's FROZEN_WIRING is
NEVER touched here; its moves go by sha-line Edits per the r381
convention).

The CRLF law (the bankchain freeze-splice trap): a Windows console
capture carries CRLF; every emitted line is normalized to LF before
the splice, and the splice is verified NON-vacuously -- each replaced
block must differ from the old one in content, and the tool's gate
must go GREEN after the splice.
"""

import re
import subprocess
import sys

REPO = __file__.rsplit("tools", 1)[0].replace("\\", "/")


def _block_forms(name):
    # the two emitted forms: the triple-quoted blob and the brace dict
    # (r346's FROZEN_BLOCKS; the closer must end its line alone)
    return [
        (r"^{} = \"\"\"\n.*?^\"\"\"$".format(name)),
        (r"^{} = {{\n.*?^\}}$".format(name)),
    ]


def _find(text, name):
    for pat in _block_forms(name):
        m = re.search(pat, text, re.M | re.S)
        if m:
            return m
    return None


def splice(tool_rel, blocks):
    tool_path = REPO + tool_rel
    out = subprocess.run([sys.executable, tool_path, "--freeze"],
                         capture_output=True)
    if out.returncode != 0:
        print("FREEZE_FAIL {} ({})".format(tool_rel, out.stderr.decode(
            "utf-8", "replace").strip()))
        return 1
    frozen = out.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    with open(tool_path, encoding="utf-8", newline="") as fh:
        src = fh.read()
    changed = 0
    for name in blocks:
        new = _find(frozen, name)
        old = _find(src, name)
        if not new or not old:
            print("BLOCK_MISS {} (frozen={} src={})".format(
                name, bool(new), bool(old)))
            return 1
        if old.group(0) == new.group(0):
            print("  - {} unchanged (no splice needed)".format(name))
            continue
        src = src[:old.start()] + new.group(0) + src[old.end():]
        old_lines = old.group(0).count("\n")
        new_lines = new.group(0).count("\n")
        print("  - {} spliced ({} -> {} lines)".format(
            name, old_lines, new_lines))
        changed += 1
    if changed:
        with open(tool_path, "w", encoding="utf-8", newline="") as fh:
            fh.write(src)
    rc = subprocess.run([sys.executable, tool_path],
                        capture_output=True)
    tail = rc.stdout.decode("utf-8", "replace").strip().splitlines()
    print("  gate: {}".format(tail[-1] if tail else "(no output)"))
    return rc.returncode


def main(argv):
    if len(argv) != 2:
        print("usage: r383_freeze_splice.py <tool> <BLOCK[,BLOCK...]>")
        return 2
    return splice(argv[0], argv[1].split(","))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
