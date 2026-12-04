#!/usr/bin/env python3
"""r348 - the tool-bytes freeze + the gate-wiring decomposition.

The r347 close-out asked the always-loop question: what watches the law
tools themselves? The census split the answer honestly. (1) The GATE
WIRING -- the set of law tools tools/check_currency.sh actually invokes
(exactly three at r347: r342/r346/r347) -- held NO standing watch: a
dropped `if !` block is a silent green, and dropping one call defeats
that entire law forever; nothing anywhere would notice. That is the
keystone silent-defeat scenario of the whole r308-r347 edifice. (2) The
STANDING TOOL BYTES -- check_currency's inline ck() laws, the trio files
(validate_docs.py, leak_sweep.sh, leak_sweep.allow), the standing
instruments (r293/r318/r319), and the gate-invoked digest tools -- could
be weakened in a landed PR with no firing check: the r318 ungated-drift
class, on the most load-bearing bytes in the system. (3) The one-shot
historical corpus (the r/p scripts, never invoked by anything standing)
is git-watched provenance only -- out of scope by design, proven by the
C6 scoping control.

So this law: sha256 freezes every STANDING tool file (the detection arm
-- any byte change in any law-carrier fires), plus the mechanical wiring
parse of check_currency's invocation set (the diagnostic arm -- a
dropped law call is NAMED, not just sha-fired: "wiring missing:
tools/ar/rNNN..." vs a generic drift line). The wiring arm is honest
about what it adds: check_currency's own sha pin already detects every
wiring change; the parse is the decomposition that diagnoses WHICH law
went missing and carries the conscious-refreeze --diff narrative.

The legitimate-move set (named, the r347 convention -- a freeze that
fights its own close-out convention is a defect):
- tools/ar/r342_bank_digests.py's sha moves at EVERY bank landing (the
  manifest re-freeze: the bankchain re-freezes r342, then re-freezes
  r348 -- the chained step, standing from this landing on).
- tools/ar/r347_history_digests.py's sha moves at every increment's
  records re-tell (the r347 living-set re-freeze).
- tools/check_currency.sh's sha moves at every new law wiring (and any
  conscious inline-law edit).
- the wiring list grows +1 entry per law landing.
- an edited instrument's sha moves when that instrument is consciously
  extended (r293's own r337/r339/r340/r341 history).
- the r349 cross-pins: r342/r346/r347 each also freeze the gate's own
  bytes (their FROZEN_GATE), so at every new law wiring ALL THREE of
  their shas move (their --freeze re-emits FROZEN_GATE) and r348
  re-freezes to carry the moved pins -- the survivor set that closes
  this law's own invocation catch-22 (the one call r348 cannot watch is
  its own: with every gate-invoked law holding the gate's bytes, removing
  any subset of the four invocations short of all four leaves a survivor
  that fires on the changed gate bytes).
Anything else is a drift to disposition before the push.

Self-exclusion, disclosed: r348's OWN bytes are not in the sha set -- a
file cannot embed its own sha (the fixpoint impossibility, the r342
precedent: its own bytes are not covered by its own manifest pins). The
C9 control proves the boundary live. The watch on r348's bytes is git
itself -- the one surface whose tamper model requires a commit.

Modes: default = gate verify (RC 0 clean / RC 1 with the defect list);
--freeze = emit both frozen blocks as of the current tree (the conscious
re-freeze path); --diff = print the deltas vs the frozen blocks (the
legitimate-move-set proof at every re-freeze).
"""

import hashlib
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# frozen-block prose bytes are pure ASCII hex paths, but keep the
# stdout discipline uniform with the r342/r346/r347 law tools: never let
# the console codepage or the Windows text layer touch the --freeze
# bytes that get spliced back into this file.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", newline="\n")

# the standing set this law watches (the 2026-12-04 census): the gate
# trio + the allowlist + the three gate-invoked digest laws + the three
# standing instruments. NOT the 116-file one-shot corpus (never invoked
# standing, git-watched provenance -- the C6 boundary), NOT r348 itself
# (the self-exclusion above), NOT pyproject.toml (upstream-shared
# infra; its per-file ignores are law-10 lint scope). A new standing law
# joins this list at its own landing (a git-visible code edit -- the
# file-set growth convention).
STANDING_FILES = [
    "tools/check_currency.sh",
    "tools/validate_docs.py",
    "tools/leak_sweep.sh",
    "tools/leak_sweep.allow",
    "tools/ar/r293_truthcheck.py",
    "tools/ar/r318_reverify.py",
    "tools/ar/r319_form_census.py",
    "tools/ar/r342_bank_digests.py",
    "tools/ar/r346_guide_digests.py",
    "tools/ar/r347_history_digests.py",
]

# the sha256 pins over those files' bytes, frozen at the r348 landing and
# re-frozen consciously at every legitimate move (see the docstring).
FROZEN_TOOLS = {
    'tools/check_currency.sh': '7d781888671940b3086829add309b144ca6d867a827629b28510917e4933de10',
    'tools/validate_docs.py': 'e8725935d40b3eeaa4319cedbd47abd3456acc110d686d5f6bc44b188ab77f61',
    'tools/leak_sweep.sh': '3d132036688d4d9f05086e24d12f44af05c65098ed99b1adffdd1536ded30f42',
    'tools/leak_sweep.allow': '8c8c8e4cc7c0fb5d2df158121cacc0aa3ece66fc8732c85a9c519a6c76e6fe7f',
    'tools/ar/r293_truthcheck.py': '3dfe000f1e2bc847cba56acfaceee515ff8d4bf7fd89603f2fa4b7c82ec54ef0',
    'tools/ar/r318_reverify.py': '92d01bea0a1ddf820ecee1a08e92eb22c0d1c4817da3e58249e4267a75a7107e',
    'tools/ar/r319_form_census.py': '9f05c839888bc2c7880077310f295fc668361d961ec305f8e3b616746bbbc149',
    'tools/ar/r342_bank_digests.py': 'f82b24d8987b6533f53622ce7a21859e8d63dcdf9deac378c2c96630063809ee',
    'tools/ar/r346_guide_digests.py': 'f52728588941283af40e48fbe02215679d703f29064d22a2e700d62c8723da97',
    'tools/ar/r347_history_digests.py': 'd0e2758fdd57b183925ef206749cc4f74fbff1eafb16d18eac3f8b8dc8dd4678',
}

# the wiring decomposition: (invoked tool path, argv tokens) parsed
# mechanically from check_currency's non-comment bytes. The argv is
# pinned so a sneaked flag on a law invocation fires.
FROZEN_WIRING = [
    ('tools/ar/r342_bank_digests.py', ''),
    ('tools/ar/r346_guide_digests.py', ''),
    ('tools/ar/r347_history_digests.py', ''),
    ('tools/ar/r348_gate_wiring.py', ''),
]

_CALL = re.compile(r"python\s+(tools/[A-Za-z0-9_./-]+\.py)($|[^A-Za-z0-9_./-])")


def sha_file(rel):
    with open(os.path.join(ROOT, rel), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def parse_wiring():
    """The invocation set of the gate, derived from its current bytes:
    every non-comment line carrying `python tools/...py` yields
    (path, argv). Commented-out calls drop out of the set -- a law
    silenced by a `#` fires as missing wiring, exactly the scenario
    this law exists for."""
    out = []
    with open(os.path.join(ROOT, "tools", "check_currency.sh"),
              encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            st = line.lstrip()
            if st.startswith("#"):
                continue
            m = re.search(r"python\s+tools/", st)
            if not m:
                continue
            m2 = _CALL.search(st)
            if not m2:
                continue  # a mangled invocation -- NOT in the set; a
                # pinned call lost this way fires as missing wiring
            path = m2.group(1)
            rest = st[m2.end(1):].split(";")[0].strip()
            out.append((path, rest))
    return out


def gate():
    fail = 0
    for rel in STANDING_FILES:
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p):
            print("  - tool file MISSING from the tree: {}".format(rel))
            fail += 1
            continue
        if rel not in FROZEN_TOOLS:
            print("  - unpinned standing tool: {} (a new standing law "
                  "joins STANDING_FILES only with the conscious "
                  "--freeze)".format(rel))
            fail += 1
            continue
        have = sha_file(rel)
        if have != FROZEN_TOOLS[rel]:
            print("  - tool bytes drifted: {} (conscious re-freeze via "
                  "--freeze; anything else is drift to disposition "
                  "before the push)".format(rel))
            fail += 1
    for rel in sorted(FROZEN_TOOLS):
        if rel not in STANDING_FILES:
            print("  - stale sha pin: {} (not in STANDING_FILES)".format(rel))
            fail += 1
    wiring = parse_wiring()
    for entry in FROZEN_WIRING:
        if entry not in wiring:
            print("  - wiring missing: {} -- a standing law is no "
                  "longer invoked by check_currency".format(entry[0]))
            fail += 1
    for entry in wiring:
        if entry not in FROZEN_WIRING:
            print("  - unpinned wiring: {} argv={!r} -- a new law call "
                  "must land with the conscious --freeze".format(*entry))
            fail += 1
    if fail:
        print("r348 gate-wiring verify: FAIL ({})".format(fail))
        return 1
    print("r348 gate-wiring verify: clean ({} wiring entries pinned, "
          "{} tool files sha-frozen)".format(
              len(FROZEN_WIRING), len(FROZEN_TOOLS)))
    return 0


def cmd_diff():
    """The legitimate-move-set proof: deltas vs the frozen blocks, run
    at every re-freeze. The delta must be exactly the named set (the
    module docstring); anything else is a drift to disposition."""
    for rel in sorted(set(STANDING_FILES) | set(FROZEN_TOOLS)):
        p = os.path.join(ROOT, rel)
        have = sha_file(rel) if os.path.exists(p) else None
        want = FROZEN_TOOLS.get(rel)
        if rel not in STANDING_FILES:
            print("  - stale pin removed from STANDING_FILES: {}".format(rel))
        elif rel not in FROZEN_TOOLS:
            print("  + sha pin to add: {}".format(rel))
        elif have is None:
            print("  - tool file gone: {}".format(rel))
        elif want != have:
            print("  - sha moved: {}".format(rel))
    wiring = parse_wiring()
    for entry in FROZEN_WIRING:
        if entry not in wiring:
            print("  - wiring missing: {} argv={!r}".format(*entry))
    for entry in wiring:
        if entry not in FROZEN_WIRING:
            print("  + wiring added: {} argv={!r}".format(*entry))
    for want in FROZEN_WIRING:
        for have in wiring:
            if want[0] == have[0] and want[1] != have[1]:
                print("  - wiring argv changed: {} {!r} -> {!r}"
                      .format(want[0], want[1], have[1]))
    print("r348 diff done")
    return 0


def cmd_freeze():
    print("FROZEN_TOOLS = {")
    for rel in STANDING_FILES:
        print("    {!r}: {!r},".format(rel, sha_file(rel)))
    print("}")
    print("FROZEN_WIRING = [")
    for path, argv in parse_wiring():
        print("    ({!r}, {!r}),".format(path, argv))
    print("]")
    return 0


def main(argv):
    if "--freeze" in argv:
        return cmd_freeze()
    if "--diff" in argv:
        return cmd_diff()
    return gate()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
