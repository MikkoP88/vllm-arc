#!/usr/bin/env python3
"""r383_serve_delta.py -- the P7.7 serve-script delta: the recipe's
index_share_for_mtp_iteration knob.

The r382 pre-leg survey (bank results/2026-12-08-p77-r382-mtpsurvey)
derived the P7.7 serve-leg design from recorded values: the wheel's
SpeculativeConfig carries index_share_for_mtp_iteration (speculative.py:430,
R382_SPEC_HAS_INDEX_SHARE True) and the recipe command is
--speculative-config '{"method":"mtp","num_speculative_tokens":3,
"index_share_for_mtp_iteration":true}' (recipe_page.txt:34), but the staged
checkpoint's config.json carries ZERO index_share keys (the r353 capture) --
the recipe's `true` is a REAL CLI override, and the r372 serve build has NO
knob for it. This delta adds the minimal default-identical knob:

  ARC_SPEC_INDEX_SHARE=1  appends ,"index_share_for_mtp_iteration":true
  unset (or any other value)  byte-identical to the r372 build for every
                           ARC_SPEC x ARC_SPEC_METHOD combination

The default-identity is PROVEN EXECUTABLY here (the strongest form): the
NEW SPEC region and the OLD r372 region are both sourced in clean bash
snippets and their SPEC_FLAG outputs compared byte-for-byte at every
lawful depth x method combo with the knob unset; the knob-on output is
compared against the old output + the recipe suffix. The pre-delta bytes
are asserted exactly before any write; the r372 build is backed up first
(md5-verified backup, restored on any failure).

Runs on the rig HOST python3 (stdlib only, the r379 host-probe law).
Prints: R383_DELTA_OK <new md5> on success -- the new SERVE_MD5 for the
r383 runner's preflight pin.

Anchor-literal law (the lesson of this file's own first draft): the
regions are NON-RAW python strings -- python's \\" produces the literal
backslash+quote bytes the shell source carries; a RAW string cannot hold
a bare single quote before its terminator without injecting a spurious
backslash, so raw literals are reserved for the escape-free pieces.
"""

import hashlib
import os
import shutil
import subprocess
import sys

SERVE = "/root/build/serve_arc_b70.sh"
BAK = "/root/build/serve_arc_b70.sh.r372bak"

# The byte-exact r372 SPEC region (each \\" below is the file's literal
# backslash+quote; each \' is the file's bare single quote).
OLD_SPEC = (
    'SPEC_METHOD_FLAG=",\\"draft_sample_method\\":\\"probabilistic\\""\n'
    'if [ "$ARC_SPEC_METHOD" = "greedy" ]; then\n'
    '  SPEC_METHOD_FLAG=""\n'
    "fi\n"
    'SPEC_FLAG=""\n'
    'if [ "$ARC_SPEC" != 0 ]; then\n'
    '  SPEC_FLAG="--speculative-config \'{\\"method\\":\\"mtp\\",'
    '\\"num_speculative_tokens\\":$ARC_SPEC$SPEC_METHOD_FLAG}\'"\n'
    "fi\n"
)

NEW_SPEC = (
    'SPEC_METHOD_FLAG=",\\"draft_sample_method\\":\\"probabilistic\\""\n'
    'if [ "$ARC_SPEC_METHOD" = "greedy" ]; then\n'
    '  SPEC_METHOD_FLAG=""\n'
    "fi\n"
    "# r383 (P7.7): the recipe index-share knob. Default-identical: UNSET\n"
    "# (or any value other than 1) leaves the spec config at the r372 byte\n"
    "# form; ARC_SPEC_INDEX_SHARE=1 appends the qwen4 recipe field (the\n"
    "# r382 survey: the wheel has it at speculative.py:430, the staged\n"
    "# checkpoint config does NOT -- a real CLI override, never native).\n"
    'SPEC_INDEX_FLAG=""\n'
    'if [ "${ARC_SPEC_INDEX_SHARE:-}" = "1" ]; then\n'
    '  SPEC_INDEX_FLAG=",\\"index_share_for_mtp_iteration\\":true"\n'
    "fi\n"
    'SPEC_FLAG=""\n'
    'if [ "$ARC_SPEC" != 0 ]; then\n'
    '  SPEC_FLAG="--speculative-config \'{\\"method\\":\\"mtp\\",'
    '\\"num_speculative_tokens\\":$ARC_SPEC$SPEC_METHOD_FLAG'
    '$SPEC_INDEX_FLAG}\'"\n'
    "fi\n"
)

# The doc-block insertion site: the ARC_SPEC_METHOD doc's last line then
# the ARC_LMC doc's first line (both pure ASCII -- the em-dash lines are
# avoided by anchoring here).
OLD_DOC = (
    "#               Evidence: results/2026-11-03-p617a-probcert/ "
    "(+p616 lineage).\n"
    "#   ARC_LMC     0 no LMCache"
)
NEW_DOC = (
    "#               Evidence: results/2026-11-03-p617a-probcert/ "
    "(+p616 lineage).\n"
    "#   ARC_SPEC_INDEX_SHARE  r383 (P7.7 qwen4 recipe): 1 appends\n"
    "#               index_share_for_mtp_iteration:true to the spec config\n"
    "#               (recipes.vllm.ai/Qwen/Qwen4-35B-A3B; the r382 survey\n"
    "#               bank). Default UNSET = the r372 byte form (the\n"
    "#               default-identical law; the knob composes ONLY inside\n"
    "#               the ARC_SPEC!=0 branch -- inert at ARC_SPEC=0).\n"
    "#   ARC_LMC     0 no LMCache"
)

KNOB_SUFFIX = r',"index_share_for_mtp_iteration":true'


def spec_flag_of(region, spec, method, index_share):
    """Source the region in a clean bash and return its SPEC_FLAG value.

    The harness runs `set -u` -- the TARGET SCRIPT'S OWN POSTURE. The
    first application proved why this is law: the knob line
    `[ "$ARC_SPEC_INDEX_SHARE" = "1" ]` passed every posture-less proof
    and then killed the live cell-B boot with `unbound variable` (the
    serve script runs set -u; the r372 region only referenced variables
    the script itself defaults, so the bug class was invisible until a
    knob-unset boot). A region sourced without the target's posture can
    pass proofs while being fatal in the live script.

    The interpreter is R383_BASH when set (the local self-test on the
    Windows host -- bare `bash` from Windows python resolves to the WSL
    launcher, the standing interop law), bare `bash` otherwise (the rig,
    where this script actually runs).
    """
    env = {"PATH": "/usr/bin",
           "ARC_SPEC": str(spec), "ARC_SPEC_METHOD": method}
    if index_share:
        env["ARC_SPEC_INDEX_SHARE"] = "1"
    out = subprocess.run(
        [os.environ.get("R383_BASH", "bash"), "-c",
         "set -u; " + region + 'printf "%s" "$SPEC_FLAG"\n'],
        env=env, capture_output=True, text=True,
    )
    if out.returncode != 0:
        raise RuntimeError("region sourcing failed: " + out.stderr)
    return out.stdout


def main():
    with open(SERVE, "rb") as fh:
        data = fh.read()

    if b"ARC_SPEC_INDEX_SHARE" in data:
        print("R383_DELTA_REFUSED (the knob already present -- the delta "
              "is one-shot; restore from .r372bak to re-apply)")
        return 1
    if b"\r" in data:
        print("R383_DELTA_REFUSED (CRLF bytes in the serve script -- the "
              "MSYS law; refusing to touch a CRLF-contaminated build)")
        return 1

    n_spec = data.count(OLD_SPEC.encode("utf-8"))
    n_doc = data.count(OLD_DOC.encode("utf-8"))
    if n_spec != 1 or n_doc != 1:
        print("R383_DELTA_ANCHOR_MISS (spec_region={} doc_region={} -- the "
              "byte anchors must each be unique; a drifted serve build must "
              "be reconciled first)".format(n_spec, n_doc))
        return 1

    # ---- the executable proofs, BEFORE any write ----
    # (0) the set -u posture proof: the NEW region must source clean
    # under the serve script's own posture with the knob UNSET -- the
    # defect class of the first application (the unbound-variable death
    # of every knob-unset boot).
    try:
        spec_flag_of(NEW_SPEC, 0, "", False)
        spec_flag_of(NEW_SPEC, 3, "", False)
    except RuntimeError as exc:
        print("R383_DELTA_SETU_PROOF_FAIL (the NEW region dies under "
              "set -u with the knob absent: {})".format(exc))
        return 1
    print("R383_DELTA_SETU_PROOF_OK (the NEW region sources clean under "
          "set -u with the knob absent at spec=0 and spec=3)")
    # (1) default-identity: the NEW region reproduces the OLD region's
    # SPEC_FLAG byte-for-byte at every lawful depth x method combo with
    # the knob absent.
    for spec in (0, 3, 4, 5):
        for method in ("", "greedy"):
            old_out = spec_flag_of(OLD_SPEC, spec, method, False)
            new_out = spec_flag_of(NEW_SPEC, spec, method, False)
            if old_out != new_out:
                print("R383_DELTA_DEFAULT_PROOF_FAIL (spec={} method={} "
                      "old={!r} new={!r})".format(spec, method, old_out,
                                                  new_out))
                return 1
    # (2) knob-on: the recipe-exact composed form = the OLD output with
    # the recipe suffix inserted before the closing brace-quote.
    for spec in (3, 4, 5):
        old_out = spec_flag_of(OLD_SPEC, spec, "", False)
        want = old_out[:-2] + KNOB_SUFFIX + "}'"
        got = spec_flag_of(NEW_SPEC, spec, "", True)
        if got != want:
            print("R383_DELTA_KNOBON_PROOF_FAIL (spec={} got={!r} "
                  "want={!r})".format(spec, got, want))
            return 1
    # (3) the knob is INERT at ARC_SPEC=0 even when set (the only
    # interpolation site is inside the ARC_SPEC!=0 branch).
    got = spec_flag_of(NEW_SPEC, 0, "", True)
    if got != "":
        print("R383_DELTA_SPECOFF_PROOF_FAIL (got={!r} -- the knob must "
              "compose into NOTHING at ARC_SPEC=0)".format(got))
        return 1
    print("R383_DELTA_PROOFS_OK (default-identity at 0/3/4/5 x "
          "default/greedy + the recipe-exact knob-on form + inert-at-0)")

    # ---- backup (md5-verified), apply, bash -n ----
    shutil.copy2(SERVE, BAK)
    with open(BAK, "rb") as fh:
        bak_md5 = hashlib.md5(fh.read()).hexdigest()
    if bak_md5 != "e344f6fa95a20a626416155eab87a0bf":
        print("R383_DELTA_BACKUP_MD5_UNEXPECTED ({}) -- the backup is NOT "
              "the r372 build; refusing".format(bak_md5))
        return 1

    out = data.replace(OLD_SPEC.encode("utf-8"), NEW_SPEC.encode("utf-8"))
    out = out.replace(OLD_DOC.encode("utf-8"), NEW_DOC.encode("utf-8"))
    with open(SERVE, "wb") as fh:
        fh.write(out)

    rc = subprocess.run(["bash", "-n", SERVE], capture_output=True,
                        text=True)
    if rc.returncode != 0:
        shutil.copy2(BAK, SERVE)
        print("R383_DELTA_BASH_N_FAIL ({}) -- ROLLED BACK to the r372 "
              "build".format(rc.stderr.strip()))
        return 1

    with open(SERVE, "rb") as fh:
        new_md5 = hashlib.md5(fh.read()).hexdigest()
    print("R383_DELTA_OK backup={} new_md5={} (+{} bytes: the "
          "SPEC_INDEX_FLAG block + the doc lines; bash -n clean)".format(
              BAK, new_md5, len(out) - len(data)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
