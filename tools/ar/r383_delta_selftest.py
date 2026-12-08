#!/usr/bin/env python3
"""r383_delta_selftest.py -- the local self-test of the delta's proof
machinery (no rig access needed): the OLD/NEW region literals source
cleanly in bash UNDER THE SERVE SCRIPT'S OWN set -u POSTURE, the
default-identity holds at every lawful combo, the knob-on output is the
recipe-exact composed form, the knob is inert at ARC_SPEC=0, and every
expected OUTPUT is free of backslashes (the shell-source escapes are
consumed by bash quoting -- the first-draft lesson this file holds; the
set -u posture law is the second: the first application's knob line was
a bare $VAR reference that passed every posture-less proof and then
killed the live cell-B boot with `unbound variable`).
"""

import importlib.util
import os
import sys

# the standing interop law: bare `bash` from Windows python resolves to
# the WSL launcher -- the self-test pins the MSYS bash explicitly. On the
# rig (linux) R383_BASH stays unset and spec_flag_of uses bare `bash`.
if sys.platform == "win32":
    os.environ.setdefault("R383_BASH", r"C:\Program Files\Git\bin\bash.exe")

spec = importlib.util.spec_from_file_location(
    "r383d", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "r383_serve_delta.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

fail = 0

# the anchors carry the shell-source escapes (backslash+quote bytes)
for name, region in (("OLD_SPEC", m.OLD_SPEC), ("NEW_SPEC", m.NEW_SPEC)):
    if '\\"' not in region:
        print("SELFTEST FAIL: {} lost its shell-source escapes".format(name))
        fail += 1

# the set -u posture law (the first application's defect class): the knob
# reference must be the ${:-} default form -- a bare $ARC_SPEC_INDEX_SHARE
# reference passes posture-less proofs and then kills every knob-unset
# boot of the set -u serve script with `unbound variable`.
if '${ARC_SPEC_INDEX_SHARE:-}' not in m.NEW_SPEC:
    print("SELFTEST FAIL: NEW_SPEC lost the ${ARC_SPEC_INDEX_SHARE:-} "
          "default form -- the set -u death class of the first application")
    fail += 1
if '$ARC_SPEC_INDEX_SHARE' in m.NEW_SPEC.replace(
        '${ARC_SPEC_INDEX_SHARE:-}', ''):
    print("SELFTEST FAIL: NEW_SPEC carries a bare $ARC_SPEC_INDEX_SHARE "
          "reference outside the ${:-} form")
    fail += 1

# default-identity at every lawful combo (spec_flag_of runs `set -u` --
# the serve script's own posture -- so every combo below also proves the
# region sources clean posture-live with the knob absent)
for s in (0, 3, 4, 5):
    for meth in ("", "greedy"):
        try:
            old = m.spec_flag_of(m.OLD_SPEC, s, meth, False)
            new = m.spec_flag_of(m.NEW_SPEC, s, meth, False)
        except RuntimeError as exc:
            print("SELFTEST FAIL: region sourcing died under set -u at "
                  "spec={} method={}: {}".format(s, meth, exc))
            fail += 1
            continue
        if old != new:
            print("SELFTEST FAIL: default-identity broken at spec={} "
                  "method={}: {!r} vs {!r}".format(s, meth, old, new))
            fail += 1
        if "\\" in old:
            print("SELFTEST FAIL: backslash in an OUTPUT form at spec={} "
                  "method={}: {!r}".format(s, meth, old))
            fail += 1

# the knob-on form: recipe-exact
for s in (3, 4, 5):
    old = m.spec_flag_of(m.OLD_SPEC, s, "", False)
    want = old[:-2] + m.KNOB_SUFFIX + "}'"
    got = m.spec_flag_of(m.NEW_SPEC, s, "", True)
    if got != want or "index_share_for_mtp_iteration" not in got:
        print("SELFTEST FAIL: knob-on at spec={}: got={!r} want={!r}".format(
            s, got, want))
        fail += 1

# the k=3 composed form, spelled out once for the record
k3 = m.spec_flag_of(m.NEW_SPEC, 3, "", True)
expect3 = ('--speculative-config \'{"method":"mtp",'
           '"num_speculative_tokens":3,"draft_sample_method":"probabilistic",'
           '"index_share_for_mtp_iteration":true}\'')
if k3 != expect3:
    print("SELFTEST FAIL: the k=3 recipe-composed form is {!r}".format(k3))
    fail += 1

# inert at ARC_SPEC=0 even with the knob on
if m.spec_flag_of(m.NEW_SPEC, 0, "", True) != "":
    print("SELFTEST FAIL: the knob leaked into ARC_SPEC=0")
    fail += 1

# the doc anchors are pure ASCII and single-occurrence-shaped
for name, doc in (("OLD_DOC", m.OLD_DOC), ("NEW_DOC", m.NEW_DOC)):
    try:
        doc.encode("ascii")
    except UnicodeEncodeError:
        print("SELFTEST FAIL: {} carries non-ASCII".format(name))
        fail += 1

if fail:
    print("R383_SELFTEST FAIL ({})".format(fail))
    sys.exit(1)
print("R383_SELFTEST_OK (default-identity 8 combos + recipe-exact knob-on "
      "+ inert-at-0 + escape-free outputs; the k=3 composed form: {})"
      .format(k3))
