#!/usr/bin/env python3
"""r386_serve_delta.py -- the P7.7 spec+graph serve-script delta: the
IEXP_W13B fused-draft arm passthrough.

The r385 pre-leg survey (bank results/2026-12-08-p77-r385-graphsurvey)
derived the r386 serve-leg design. Its compilation-config half turned
out ALREADY WIRED in the serve build: the ARC_GRAPH=1 knob (the r26
dense-lane lineage) composes VLLM_XPU_ENABLE_XPU_GRAPH=1 (:550) + the
exact r26 107-size FULL_DECODE_ONLY ladder (:553) + $COMPILATION_FLAG
in the CLI (:902) -- ZERO edits needed there. The one missing piece is
the ENGINE-side arm: draft_quant.py reads IEXP_W13B at MODULE level
(:48), inside the serve container's process -- and the rig-host env
never crosses a docker exec. This delta adds the minimal opt-in
passthrough line (the ${VAR:+...} class at :835-874):

  IEXP_W13B=1 (rig-host env) -> export IEXP_W13B=1 lands in the serve
                                command -> _install_fused_draft() arms
                                at the Qwen4ExpMTP.load_weights seam
                                (mtp.py:496): QSAMetadataBuilder gets
                                supports_draft_decode_metadata_update
                                =True + the per-metadata relaunch
                                closure -> the speculator's fused
                                multi-step draft loop (:605-645) runs
                                the k draft steps inside ONE captured
                                FULL decode graph, the :120 per-step
                                host-rebuild fallback bypassed
  unset                        -> NO env line, the served env
                                byte-identical to the r383 build

Default-identity is proven executably (the r383 strongest form): the
NEW region renders byte-identical to the OLD region with the knob
absent (comment lines aside), executes to an IDENTICAL environment in
the container sim (a clean env receiving only the rendered command's
exports), and contributes export IEXP_W13B=1 with the knob set -- the
OLD region contributing nothing (the rendered command is the ONLY
vehicle across docker exec). The expansion itself runs under the serve
script's own `set -euo pipefail` posture (:217, the r383 posture law).
The pre-delta bytes are asserted exactly before any write; the r383
build is backed up first (md5-verified backup, restored on any
failure).

Runs on the rig HOST python3 (stdlib only, the r379 host-probe law).
R386_SERVE/R386_BAK override the paths for the LOCAL SELF-TEST (a byte
copy of the pulled r383 build); R386_BASH names the bash for the
Windows host (bare `bash` from Windows python resolves to the WSL
launcher -- the standing interop law).
Prints: R386_DELTA_OK <new md5> on success -- the new SERVE_MD5 for
the r386 runner's preflight pin.

Anchor-literal law (the r383 lesson): both anchors are pure-ASCII
escape-free byte strings -- the em-dash-bearing ARC_LMC doc line is
deliberately NOT part of any anchor.
"""

import hashlib
import os
import shutil
import subprocess
import sys

SERVE = os.environ.get("R386_SERVE", "/root/build/serve_arc_b70.sh")
BAK = os.environ.get("R386_BAK", "/root/build/serve_arc_b70.sh.r383bak")
CURRENT_MD5 = "3039353f870d7912c489d1ee00357833"  # the r383 v2 build

# The byte-exact r383 env-passthrough site (:874-875) -- pure ASCII.
OLD_ENV = (
    "${ARC_PLE_NVME:+export VLLM_PLE_NVME_DIR=/pleoffload;}\n"
    "$PLE_CACHE_EXPORT\n"
)
NEW_ENV = (
    "${ARC_PLE_NVME:+export VLLM_PLE_NVME_DIR=/pleoffload;}\n"
    "# r386 (P7.7 spec+graph): the W13b fused-draft arm passthrough.\n"
    "# draft_quant.py reads IEXP_W13B at MODULE level (:48, inside the\n"
    "# serve process) -- the rig-host env never crosses docker exec;\n"
    "# this line is the only vehicle. 1 -> _install_fused_draft() at the\n"
    "# Qwen4ExpMTP.load_weights seam (mtp.py:496) patches\n"
    "# QSAMetadataBuilder: supports_draft_decode_metadata_update=True +\n"
    "# the per-metadata relaunch closure -> the speculator's fused draft\n"
    "# loop :605-645 runs the k steps inside ONE captured FULL decode\n"
    "# graph, the :120 per-step-rebuild fallback bypassed (the r385\n"
    "# survey bank, results/2026-12-08-p77-r385-graphsurvey). UNSET = no\n"
    "# env line, the served env byte-identical (the default-identity\n"
    "# law); the arm rides the draft load path -- inert on spec-off.\n"
    "${IEXP_W13B:+export IEXP_W13B=${IEXP_W13B};}\n"
    "$PLE_CACHE_EXPORT\n"
)

# The byte-exact r383 doc tail (:33) -- pure ASCII; the em-dash-bearing
# ARC_LMC doc line is NOT part of the anchor.
OLD_DOC = "#               the ARC_SPEC!=0 branch -- inert at ARC_SPEC=0).\n"
NEW_DOC = (
    "#               the ARC_SPEC!=0 branch -- inert at ARC_SPEC=0).\n"
    "#   IEXP_W13B  r386 (P7.7 qwen4 spec+graph): 1 arms the W13b fused\n"
    "#               draft decode (the r385 survey bank: the QSAMetadata\n"
    "#               Builder patch -> the speculator's fused draft loop\n"
    "#               in ONE captured FULL graph, the :120 fallback\n"
    "#               bypassed). Rig-host env, forwarded via the r386\n"
    "#               passthrough (the engine reads it in-container).\n"
    "#               Default UNSET = no env line, the served env\n"
    "#               byte-identical to the r383 build (the\n"
    "#               default-identity law).\n"
)

EXPORT_FORM = "export IEXP_W13B=1;"


def _bash():
    return os.environ.get("R386_BASH", "bash")


def render(region, w13b):
    """Render the region EXACTLY as the outer script's double-quote
    expansion does, under the serve script's own posture (set -euo
    pipefail, :217). Returns the rendered command-text bytes.

    The region fragments contain no double quotes (asserted by the
    anchor bytes), so embedding inside printf "%s" "..." is exact.
    PLE_CACHE_EXPORT is carried as "" -- the target script itself
    guarantees it set at expansion time (:625 defaults it empty
    unconditionally before the conditional fill at :627-630); the
    harness replicates the target's own state, never a weaker posture.
    """
    env = {"PATH": "/usr/bin", "PLE_CACHE_EXPORT": ""}
    if w13b:
        env["IEXP_W13B"] = "1"
    out = subprocess.run(
        [_bash(), "-c",
         'set -euo pipefail; printf "%s" "' + region + '"\n'],
        env=env, capture_output=True, text=True,
    )
    if out.returncode != 0:
        raise RuntimeError("region rendering failed: " + out.stderr)
    return out.stdout


def env_of(rendered):
    """Execute the rendered command-text in the CONTAINER SIM: a clean
    environment receiving ONLY the rendered command's exports (docker
    exec does not inherit the rig-host env). Returns the sorted
    export-lines the command contributes.
    """
    out = subprocess.run(
        [_bash(), "-c", rendered + "\nenv\n"],
        env={"PATH": "/usr/bin"}, capture_output=True, text=True,
    )
    if out.returncode != 0:
        raise RuntimeError("rendered command failed: " + out.stderr)
    return sorted(ln for ln in out.stdout.splitlines()
                  if "=" in ln and ln != "PATH=/usr/bin")


def main():
    with open(SERVE, "rb") as fh:
        data = fh.read()

    if b"IEXP_W13B" in data:
        print("R386_DELTA_REFUSED (the knob already present -- the delta "
              "is one-shot; restore from .r383bak to re-apply)")
        return 1
    if b"\r" in data:
        print("R386_DELTA_REFUSED (CRLF bytes in the serve script -- the "
              "MSYS law; refusing to touch a CRLF-contaminated build)")
        return 1

    n_env = data.count(OLD_ENV.encode("utf-8"))
    n_doc = data.count(OLD_DOC.encode("utf-8"))
    if n_env != 1 or n_doc != 1:
        print("R386_DELTA_ANCHOR_MISS (env_region={} doc_region={} -- the "
              "byte anchors must each be unique; a drifted serve build "
              "must be reconciled first)".format(n_env, n_doc))
        return 1

    cur_md5 = hashlib.md5(data).hexdigest()
    if cur_md5 != CURRENT_MD5:
        print("R386_DELTA_BUILD_MD5_UNEXPECTED ({}) -- the live build is "
              "NOT the r383 v2 ({}); refusing".format(cur_md5, CURRENT_MD5))
        return 1

    # ---- the executable proofs, BEFORE any write ----
    # (1) the posture proof: the NEW region renders clean under the
    # serve script's own set -euo pipefail with the knob UNSET and with
    # it set (the r383 posture law: every proof replicates the target
    # script's own shell posture; the ${VAR:+} form must be proven
    # executably, never assumed).
    try:
        new_off = render(NEW_ENV, False)
        new_on = render(NEW_ENV, True)
        old_off = render(OLD_ENV, False)
        old_on = render(OLD_ENV, True)
    except RuntimeError as exc:
        print("R386_DELTA_SETU_PROOF_FAIL (a region render died under the "
              "target posture: {})".format(exc))
        return 1
    print("R386_DELTA_SETU_PROOF_OK (both regions render clean under set "
          "-euo pipefail, knob absent and set)")

    # (2) default-identity, byte form: with the knob absent the NEW
    # region's rendering equals the OLD region's rendering plus ONLY the
    # inert inner-bash comment lines (they land in the inner command
    # text where bash treats them as comments) and an empty passthrough
    # line.
    new_lines = new_off.split("\n")
    stripped = [ln for ln in new_lines
                if not ln.startswith("#") and ln != ""]
    if "\n".join(stripped) != old_off.rstrip("\n"):
        print("R386_DELTA_DEFAULT_PROOF_FAIL (the knob-absent rendering "
              "carries non-comment deltas: old={!r} new_stripped={!r})"
              .format(old_off, "\n".join(stripped)))
        return 1
    # (3) knob-on form: the exact export text lands, appended after the
    # OLD rendering's lines.
    on_lines = [ln for ln in new_on.split("\n")
                if not ln.startswith("#") and ln != ""]
    if on_lines != [EXPORT_FORM]:
        print("R386_DELTA_KNOBON_PROOF_FAIL (got {!r} want {!r})"
              .format(on_lines, [EXPORT_FORM]))
        return 1
    # (4) the container-sim proof: with the knob absent the rendered
    # NEW command contributes an env IDENTICAL to the rendered OLD
    # command; with the knob set the NEW command contributes
    # IEXP_W13B=1 and the OLD command contributes nothing (the
    # rendered command is the only vehicle across docker exec).
    if env_of(new_off) != env_of(old_off):
        print("R386_DELTA_ENVSIM_PROOF_FAIL (the knob-absent rendered "
              "commands contribute different envs)")
        return 1
    new_envs = env_of(new_on)
    if "IEXP_W13B=1" not in new_envs:
        print("R386_DELTA_ENVSIM_PROOF_FAIL (the knob-on rendered NEW "
              "command does not contribute IEXP_W13B=1: {})".format(new_envs))
        return 1
    if "IEXP_W13B=1" in env_of(old_on):
        print("R386_DELTA_ENVSIM_PROOF_FAIL (the OLD region leaks the "
              "knob -- impossible by construction; investigate)")
        return 1
    print("R386_DELTA_PROOFS_OK (default-identity byte form + knob-on "
          "export form + the container-sim env identity, all under the "
          "target posture)")

    # ---- backup (md5-verified), apply, bash -n ----
    shutil.copy2(SERVE, BAK)
    with open(BAK, "rb") as fh:
        bak_md5 = hashlib.md5(fh.read()).hexdigest()
    if bak_md5 != CURRENT_MD5:
        print("R386_DELTA_BACKUP_MD5_UNEXPECTED ({}) -- the backup is NOT "
              "the r383 build; refusing".format(bak_md5))
        return 1

    out = data.replace(OLD_ENV.encode("utf-8"), NEW_ENV.encode("utf-8"))
    out = out.replace(OLD_DOC.encode("utf-8"), NEW_DOC.encode("utf-8"))
    with open(SERVE, "wb") as fh:
        fh.write(out)

    rc = subprocess.run([_bash(), "-n", SERVE], capture_output=True,
                        text=True)
    if rc.returncode != 0:
        shutil.copy2(BAK, SERVE)
        print("R386_DELTA_BASH_N_FAIL ({}) -- ROLLED BACK to the r383 "
              "build".format(rc.stderr.strip()))
        return 1

    with open(SERVE, "rb") as fh:
        new_md5 = hashlib.md5(fh.read()).hexdigest()
    print("R386_DELTA_OK backup={} new_md5={} (+{} bytes: the IEXP_W13B "
          "passthrough + the doc lines; bash -n clean)".format(
              BAK, new_md5, len(out) - len(data)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
