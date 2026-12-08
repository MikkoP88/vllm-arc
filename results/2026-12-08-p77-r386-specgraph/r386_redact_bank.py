#!/usr/bin/env python3
"""r386_redact_bank.py -- the born-redaction pass for the r386 bank.

Law: CLAUDE.local.md rule 8 (publishing hygiene) -- no real host
addresses (rig/client IPs) in TRACKED files. The r383 class: the
serve logs carry (a) the engine's own multiproc_executor.py:153 DP-
group-leader line's `mq_connect_ip=<rig>` literal, and (b) the uvicorn
ACCESS-LOG form -- client probes rendered as `<client>:<port> - "GET
..."`. This leg's inventory (the direct digit-form grep at pull time):

  serve.log   1x the mq_connect_ip literal + 7x the access-log client
  serveB.log  1x the mq_connect_ip literal + 0x the access-log form

The byte-exact BINARY-MODE replace (never MSYS sed -- CRLF injection),
counts verified before/after; the rig originals keep the literals
(the rig is not a publish surface). Addresses come from the
environment (ARC_RIG, ARC_CLIENT) -- never a tracked literal (the
r383 standing tool law). The residue pass greps the digit form over
EVERY bank member and must exit clean (the sweep is the arbiter; this
residue check is the convenience).

Prints: R386_REDACT_OK <n_rig> <n_client> on success.
"""

import os
import re
import sys

BANK = sys.argv[1] if len(sys.argv) > 1 else "."
RIG = os.environ.get("ARC_RIG", "").encode("ascii")
CLIENT = os.environ.get("ARC_CLIENT", "").encode("ascii")
RIG_TOKEN = b"<rig-addr>"
CLIENT_TOKEN = b"<client-addr>"
DIGIT_FORM = re.compile(rb"\b10\.[0-9]+\.[0-9]+\.[0-9]+\b")

if not RIG:
    print("R386_REDACT_REFUSED (ARC_RIG unset -- the address comes from "
          "the environment, never a tracked literal)")
    sys.exit(1)
if not CLIENT:
    print("R386_REDACT_REFUSED (ARC_CLIENT unset)")
    sys.exit(1)


def main():
    n_rig = n_client = 0
    for name in sorted(os.listdir(BANK)):
        path = os.path.join(BANK, name)
        if not os.path.isfile(path):
            continue
        with open(path, "rb") as fh:
            data = fh.read()
        if RIG not in data and CLIENT not in data:
            continue
        c_rig = data.count(RIG)
        c_client = data.count(CLIENT)
        out = data.replace(RIG, RIG_TOKEN).replace(CLIENT, CLIENT_TOKEN)
        with open(path, "wb") as fh:            # binary mode -- no newline translation
            fh.write(out)
        n_rig += c_rig
        n_client += c_client
        print("redacted {}: rig={} client={}".format(name, c_rig, c_client))

    if n_rig != 2 or n_client != 7:
        print("R386_REDACT_COUNT_UNEXPECTED (rig={} want 2, client={} "
              "want 7 -- re-derive the inventory before any bank move)"
              .format(n_rig, n_client))
        sys.exit(1)

    # the residue pass over EVERY bank member (the digit form)
    residues = []
    for name in sorted(os.listdir(BANK)):
        path = os.path.join(BANK, name)
        if not os.path.isfile(path):
            continue
        with open(path, "rb") as fh:
            for m in DIGIT_FORM.finditer(fh.read()):
                residues.append("{}: {}".format(name, m.group(0).decode()))
    if residues:
        print("R386_REDACT_RESIDUE_DIRTY ({}): {}".format(
            len(residues), "; ".join(residues[:8])))
        sys.exit(1)
    print("R386_REDACT_OK {} {} (residue: zero digit-form matches "
          "across every bank member)".format(n_rig, n_client))
    return 0


if __name__ == "__main__":
    sys.exit(main())
