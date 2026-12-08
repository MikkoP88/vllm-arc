#!/usr/bin/env python3
"""r383_bank_assemble.py -- the born-redaction + bank assembly for the
P7.7 MTP k=3 GREEN bank (results/2026-12-08-p77-r383-mtpk3-green/).

The r381 redaction law: banked serve logs carry the engine's own
multiproc_executor.py:153 `mq_connect_ip=<literal>` DP-group-leader
line; the literal is swapped byte-exactly for the `<rig-addr>` token
(python BINARY mode -- no newline translation, no MSYS sed CRLF
injection), each file verified to carry the literal exactly once
before the replace and zero after. The SHA256SUMS are cut over the
REDACTED bytes (born-redacted, the r380/r381 precedent).

Run-1's RED bank is preserved VERBATIM as run1_red/ (the r380
run1_red/ convention: the honest two-run record -- run 1 proved the
spec core live, went RED on the instrument's wrong expected-forms +
the delta's set -u bug, and its recorded bytes are the ground truth
run 2's corrected gates were derived from).
"""

import hashlib
import os
import shutil
import sys

WORK = os.path.join(os.environ["LOCALAPPDATA"], "Temp", "r383_work")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BANK = os.path.join(REPO, "results", "2026-12-08-p77-r383-mtpk3-green")
RUN2 = os.path.join(WORK, "p77_r383_mtpk3_run2")
RUN1 = os.path.join(WORK, "p77_r383_mtpk3")
LITERAL = ("mq_connect_ip=" + os.environ["ARC_RIG"] + " (local)").encode()
REDACTED = b"mq_connect_ip=<rig-addr> (local)"
# the uvicorn access-log class (caught by the staged leak_sweep on the
# first banking pass -- the AMC amend below): the host-side /v1/models
# polls render as `<addr>:<port> - "GET /v1/models HTTP/1.1" 200 OK`
ADDR = os.environ["ARC_RIG"].encode()
ADDR_TOKEN = b"<rig-addr>"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", newline="\n")


def redact(path):
    with open(path, "rb") as fh:
        data = fh.read()
    n = data.count(LITERAL)
    if n != 1:
        print("REDACT_REFUSED ({} carries {} occurrences of the literal, "
              "want exactly 1)".format(path, n))
        return False
    with open(path, "wb") as fh:
        fh.write(data.replace(LITERAL, REDACTED))
    with open(path, "rb") as fh:
        if LITERAL in fh.read():
            print("REDACT_VERIFY_FAIL ({})".format(path))
            return False
    print("REDACTED {} (1 literal -> <rig-addr> token, byte-exact)".format(
        os.path.basename(path)))
    return True


def sha256_file(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def main():
    if os.path.isdir(BANK):
        print("BANK_REFUSED ({} already exists -- banks are built once)".format(
            BANK))
        return 1
    os.makedirs(os.path.join(BANK, "run1_red"))

    # run 2 (the GREEN leg) at the bank top level
    n2 = 0
    for name in sorted(os.listdir(RUN2)):
        shutil.copy2(os.path.join(RUN2, name), os.path.join(BANK, name))
        n2 += 1

    # run 1 (the RED run) verbatim under run1_red/
    n1 = 0
    for name in sorted(os.listdir(RUN1)):
        shutil.copy2(os.path.join(RUN1, name),
                     os.path.join(BANK, "run1_red", name))
        n1 += 1

    # the three r383 tools banked with the leg (the r380 convention)
    tools = ["r383_mtp_k3_ab.sh", "r383_serve_delta.py",
             "r383_delta_selftest.py"]
    for name in tools:
        src = os.path.join(REPO, "tools", "ar", name)
        if not os.path.exists(src):
            print("TOOL_MISSING ({})".format(src))
            return 1
        shutil.copy2(src, os.path.join(BANK, name))

    # the born-redaction: the three serve logs carry the mq_connect_ip
    # literal (one each); run1_red/serve.log ALSO carries the uvicorn
    # access-log class (7 host-side /v1/models poll lines -- caught by
    # the staged leak_sweep on the first banking pass, the residue pass
    # below extended to the bare-address class from that lesson)
    targets = [os.path.join(BANK, "serve.log"),
               os.path.join(BANK, "serveB.log"),
               os.path.join(BANK, "run1_red", "serve.log")]
    for t in targets:
        if not redact(t):
            return 1
    acc = os.path.join(BANK, "run1_red", "serve.log")
    with open(acc, "rb") as fh:
        adata = fh.read()
    an = adata.count(ADDR)
    if an:
        with open(acc, "wb") as fh:
            fh.write(adata.replace(ADDR, ADDR_TOKEN))
        print("REDACTED run1_red/serve.log access lines ({} bare-address "
              "occurrences -> the token)".format(an))

    # the residue sweep: NO other member of the bank carries the literal
    # OR the bare address (the staged-sweep lesson: the residue pass
    # must cover every address form, not only the mq_connect_ip shape)
    residue = []
    for root, _dirs, files in os.walk(BANK):
        for name in files:
            p = os.path.join(root, name)
            with open(p, "rb") as fh:
                blob = fh.read()
            if LITERAL in blob or ADDR in blob:
                residue.append(p)
    if residue:
        print("RESIDUE_FAIL ({})".format(residue))
        return 1
    print("RESIDUE_CLEAN (the direct literal grep over every bank member: "
          "zero matches after the three redactions)")

    # SHA256SUMS over the REDACTED bytes (everything except SHA256SUMS
    # itself and VERDICT.md, which the close-out writes next)
    sums = os.path.join(BANK, "SHA256SUMS")
    with open(sums, "w", newline="\n") as fh:
        for root, _dirs, files in os.walk(BANK):
            for name in sorted(files):
                if name == "SHA256SUMS" or name == "VERDICT.md":
                    continue
                p = os.path.join(root, name)
                rel = os.path.relpath(p, BANK).replace(os.sep, "/")
                fh.write("{}  {}\n".format(sha256_file(p), rel))
    print("SHA256SUMS cut over the REDACTED bytes: run2={} files "
          "run1_red={} files tools={} ({} total members)".format(
              n2, n1, len(tools), n2 + n1 + len(tools)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
