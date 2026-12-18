#!/usr/bin/env python3
"""r429_serve_delta.py -- the P7.7 kvtag-ladder serve-script delta: the
LMCache KV-dtype identity tag's two engine-side arm passthroughs.

THE DEFECT THIS DELTA CLOSES (caught before the r429 runner was authored):
the rig's serve build (the r386 build, md5 c02fa7a2ea0b...) composes the serve
process environment from EXPLICIT lines -- the docker exec -d ... bash -c
command text, one ${VAR:+export VAR=${VAR};} passthrough per forwarded
variable -- and the rig-host env never crosses a docker exec. The r429
runner's serve chain sets VLLM_ARC_R429_LADDER=1; without a passthrough
line the probe overlay's _KV_ARM reads nothing, the kvtag registry never
arms, and the leg would burn a full boot + a W14 outage to print
R429_TAG_BOOT: FAIL. Downstream of the serve script the channel is sound:
the p74t image's ray_env.get_env_vars_to_copy copies every VLLM_-prefixed
name into the EngineCore and the spawned workers inherit it. The missing
link was this file's env site alone.

This delta adds two opt-in passthrough lines (the ${VAR:+...} class at
:844-878 of the r386 build), placed after the r386 IEXP_W13B line:

  VLLM_ARC_R429_LADDER=1 (rig-host env)
      -> export VLLM_ARC_R429_LADDER=1 lands in the serve command
         -> the probe overlay (tools/ar/r429_overlays/r429_kvtag_probe_det.py)
         arms _KV_ARM: the [kvtag] / [kvtag-true] / [kvwrap] /
         [kvseedwrap] boot lines + the per-step poll seats
  VLLM_ARC_LMC_KVTAG=0
      -> the adapter's own falsification switch
         (vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py: the pre-r429
         untagged key space, recorded as sig=none). UNSET or 1 = the tag
         ON (the adapter default) -- this leg never sets it; the line is
         cut now so no later falsification leg needs another serve delta.
  either unset -> NO env line, the served env byte-identical to the r386
                   build

Default-identity is proven executably (the r383 strongest form, here
over the WHOLE knob matrix): with the two new knobs absent the NEW region
renders byte-identical to the OLD region (comment lines aside) under the
serve script's own set -euo pipefail posture, executes to an IDENTICAL
environment in the container sim (a clean env receiving only the rendered
command's exports), and the two splices are byte-reversible (NEW -> OLD
round-trips to the exact pre-delta bytes). With a knob set, the exact
export text lands and the OLD region contributes nothing for it. The
expansion itself runs under the target posture (set -euo pipefail, :226).
The pre-delta bytes are asserted exactly before any write; the r386 build
is backed up first (md5-verified backup; bash -n after the write, restored
on any failure).

Runs on the rig HOST python3 (stdlib only, the r379 host-probe law).
R429_SERVE/R429_BAK override the paths for the LOCAL SELF-TEST (a byte
copy of the pulled r386 build); R429_BASH names the bash for the Windows
host (bare `bash` from Windows python resolves to the WSL launcher -- the
standing interop law).
Prints: R429_DELTA_OK backup=<path> new_md5=<md5> on success -- the new
SERVE_MD5 for the r429 runner's and ship's preflight pins.

Anchor-literal law (the r383 lesson): both anchors are pure-ASCII
escape-free byte strings -- the em-dash-bearing ARC_LMC doc line is
deliberately NOT part of any anchor.
"""

import hashlib
import itertools
import os
import shutil
import subprocess
import sys

SERVE = os.environ.get("R429_SERVE", "/root/build/serve_arc_b70.sh")
BAK = os.environ.get("R429_BAK", "/root/build/serve_arc_b70.sh.r386bak")
CURRENT_MD5 = "c02fa7a2ea0b999eb6c74b3316e53ecc"  # the r386 build

# The byte-exact r386 env-passthrough tail (:896-897) -- pure ASCII.
OLD_ENV = (
    "${IEXP_W13B:+export IEXP_W13B=${IEXP_W13B};}\n"
    "$PLE_CACHE_EXPORT\n"
)
NEW_ENV = (
    "${IEXP_W13B:+export IEXP_W13B=${IEXP_W13B};}\n"
    "# r429 (P7.7 kvtag ladder): the LMCache KV-dtype identity tag arms.\n"
    "# The engine reads both names inside the serve process -- the\n"
    "# rig-host env never crosses docker exec; these lines are the only\n"
    "# vehicle. VLLM_ARC_R429_LADDER=1 arms the probe overlay's kvtag\n"
    "# registry (the kvtag / kvwrap / kvseedwrap boot lines + the poll\n"
    "# seats); unset = inert. VLLM_ARC_LMC_KVTAG=0 is the adapter's own\n"
    "# falsification switch (the pre-r429 untagged key space); unset or\n"
    "# 1 = the tag ON. UNSET = no env line, the served env byte-identical\n"
    "# to the r386 build (the default-identity law).\n"
    "${VLLM_ARC_R429_LADDER:+export VLLM_ARC_R429_LADDER=${VLLM_ARC_R429_LADDER};}\n"
    "${VLLM_ARC_LMC_KVTAG:+export VLLM_ARC_LMC_KVTAG=${VLLM_ARC_LMC_KVTAG};}\n"
    "$PLE_CACHE_EXPORT\n"
)

# The byte-exact r386 doc tail (:41-42) -- pure ASCII; the em-dash-bearing
# ARC_LMC doc line is NOT part of the anchor.
OLD_DOC = (
    "#               byte-identical to the r383 build (the\n"
    "#               default-identity law).\n"
)
NEW_DOC = (
    "#               byte-identical to the r383 build (the\n"
    "#               default-identity law).\n"
    "#   VLLM_ARC_R429_LADDER / VLLM_ARC_LMC_KVTAG  r429 (P7.7 kvtag\n"
    "#               ladder): the LMCache KV-dtype identity tag's two\n"
    "#               engine-side arms, forwarded (the probe overlay and\n"
    "#               the lmcint adapter read them in-container). LADDER=1\n"
    "#               arms the registry; KVTAG=0 is the tag's falsification\n"
    "#               switch. Default UNSET = no env line, the served env\n"
    "#               byte-identical to the r386 build (the default-\n"
    "#               identity law).\n"
)

# knob -> the exact export text its passthrough contributes
KNOBS = {
    "IEXP_W13B": "1",
    "VLLM_ARC_R429_LADDER": "1",
    "VLLM_ARC_LMC_KVTAG": "0",
}
NEW_KNOBS = ("VLLM_ARC_R429_LADDER", "VLLM_ARC_LMC_KVTAG")
LADDER_FORM = (
    "${VLLM_ARC_R429_LADDER:+"
    "export VLLM_ARC_R429_LADDER=${VLLM_ARC_R429_LADDER};}"
)
KVTAG_FORM = "${VLLM_ARC_LMC_KVTAG:+export VLLM_ARC_LMC_KVTAG=${VLLM_ARC_LMC_KVTAG};}"


def _bash():
    return os.environ.get("R429_BASH", "bash")


def render(region, knobs):
    """Render the region EXACTLY as the outer script's double-quote
    expansion does, under the serve script's own posture (set -euo
    pipefail, :226). Returns the rendered command-text.

    The region fragments contain no double quotes (asserted by the
    anchor bytes), so embedding inside printf "%s" "..." is exact.
    PLE_CACHE_EXPORT is carried as "" -- the target script itself
    guarantees it set at expansion time (defaulted empty before the
    conditional fill); the harness replicates the target's own state,
    never a weaker posture.
    """
    env = {"PATH": "/usr/bin", "PLE_CACHE_EXPORT": ""}
    env.update(knobs)
    out = subprocess.run(
        [_bash(), "-c", 'set -euo pipefail; printf "%s" "' + region + '"\n'],
        env=env,
        capture_output=True,
        text=True,
    )
    if out.returncode != 0:
        raise RuntimeError("region rendering failed: " + out.stderr)
    return out.stdout


def _strip(rendered):
    """The rendered command's effective lines: comments and empty lines
    are inert in the inner bash command text.
    """
    return [ln for ln in rendered.split("\n") if not ln.startswith("#") and ln != ""]


def env_of(rendered):
    """Execute the rendered command-text in the CONTAINER SIM: a clean
    environment receiving ONLY the rendered command's exports (docker
    exec does not inherit the rig-host env). Returns the sorted
    export-lines the command contributes.
    """
    out = subprocess.run(
        [_bash(), "-c", rendered + "\nenv\n"],
        env={"PATH": "/usr/bin"},
        capture_output=True,
        text=True,
    )
    if out.returncode != 0:
        raise RuntimeError("rendered command failed: " + out.stderr)
    return sorted(ln for ln in out.stdout.splitlines() if "=" in ln and ln != "PATH=/usr/bin")


def _expected(on):
    """The export lines the NEW region must contribute for a knob subset
    (source order: the carried r386 line, then the two r429 lines).
    """
    lines = []
    for name in ("IEXP_W13B",) + NEW_KNOBS:
        if name in on:
            lines.append(f"export {name}={KNOBS[name]};")
    return lines


def _subsets(names):
    for r in range(len(names) + 1):
        for on in itertools.combinations(names, r):
            yield {n: KNOBS[n] for n in on}


def _fail(marker, detail):
    print(f"{marker} ({detail})")
    return 1


def main():
    with open(SERVE, "rb") as fh:
        data = fh.read()

    if b"VLLM_ARC_R429_LADDER" in data:
        return _fail(
            "R429_DELTA_REFUSED",
            "the knob already present -- the delta is one-shot; restore from .r386bak to re-apply",
        )
    if b"\r" in data:
        return _fail(
            "R429_DELTA_REFUSED",
            "CRLF bytes in the serve script -- the MSYS law; refusing to touch a CRLF-contaminated build",
        )

    n_env = data.count(OLD_ENV.encode("utf-8"))
    n_doc = data.count(OLD_DOC.encode("utf-8"))
    if n_env != 1 or n_doc != 1:
        return _fail(
            "R429_DELTA_ANCHOR_MISS",
            f"env_region={n_env} doc_region={n_doc} -- the byte anchors must each be unique; "
            "a drifted serve build must be reconciled first",
        )
    for region in (NEW_ENV, NEW_DOC):
        if any(ch in region for ch in ('"', "$(", "`", "\\")):
            return _fail("R429_DELTA_REFUSED", "a NEW region carries a quote / command / backslash byte")

    cur_md5 = hashlib.md5(data).hexdigest()
    if cur_md5 != CURRENT_MD5:
        return _fail(
            "R429_DELTA_BUILD_MD5_UNEXPECTED",
            f"{cur_md5} -- the live build is NOT the r386 build ({CURRENT_MD5}); refusing",
        )

    # ---- the executable proofs, BEFORE any write ----
    # (1) the posture proof: BOTH regions render clean under the serve
    # script's own set -euo pipefail over the whole knob matrix (the r383
    # posture law: the ${VAR:+} form is proven executably, never assumed).
    old_r, new_r = {}, {}
    try:
        for on in _subsets(tuple(KNOBS)):
            new_r[frozenset(on)] = render(NEW_ENV, on)
            old_r[frozenset(on)] = render(OLD_ENV, on)
    except RuntimeError as exc:
        return _fail("R429_DELTA_SETU_PROOF_FAIL", f"a region render died under the target posture: {exc}")
    print("R429_DELTA_SETU_PROOF_OK (both regions render clean under set -euo pipefail over the 8 knob states)")

    # (2) default-identity, byte form: with the two new knobs absent the
    # NEW region's rendering equals the OLD region's rendering plus ONLY
    # inert comment lines (they land in the inner command text where bash
    # treats them as comments) -- with the carried r386 knob unset AND
    # set.
    for on in ({}, {"IEXP_W13B": "1"}):
        key = frozenset(on)
        if _strip(new_r[key]) != _strip(old_r[key]):
            return _fail(
                "R429_DELTA_DEFAULT_PROOF_FAIL",
                f"the new-knobs-absent rendering carries non-comment deltas for {sorted(on)}: "
                f"old={_strip(old_r[key])!r} new={_strip(new_r[key])!r}",
            )
    # (3) knob-on form: over the whole matrix the NEW region contributes
    # exactly the expected export lines in source order, and the OLD
    # region contributes nothing for either r429 knob.
    for on in _subsets(tuple(KNOBS)):
        key = frozenset(on)
        got = _strip(new_r[key])
        want = _expected(on)
        if got != want:
            return _fail("R429_DELTA_KNOBON_PROOF_FAIL", f"for {sorted(on)}: got {got!r} want {want!r}")
        # the OLD region knows only the carried r386 knob
        want_old = _expected({"IEXP_W13B": "1"} if "IEXP_W13B" in on else {})
        if _strip(old_r[key]) != want_old:
            return _fail(
                "R429_DELTA_KNOBON_PROOF_FAIL",
                f"the OLD region reacts to an r429 knob for {sorted(on)} -- impossible by construction; investigate",
            )
    # (4) the container-sim proof: knob-absent the rendered NEW command
    # contributes an env IDENTICAL to the rendered OLD command; each r429
    # knob set contributes exactly its variable through NEW and nothing
    # through OLD (the rendered command is the only vehicle across
    # docker exec).
    try:
        if env_of(new_r[frozenset()]) != env_of(old_r[frozenset()]):
            return _fail(
                "R429_DELTA_ENVSIM_PROOF_FAIL",
                "the knob-absent rendered commands contribute different envs",
            )
        for name in NEW_KNOBS:
            on = {name: KNOBS[name]}
            key = frozenset(on)
            got = env_of(new_r[key])
            if f"{name}={KNOBS[name]}" not in got:
                return _fail(
                    "R429_DELTA_ENVSIM_PROOF_FAIL",
                    f"the knob-on rendered NEW command does not contribute {name}={KNOBS[name]}: {got}",
                )
            if f"{name}={KNOBS[name]}" in env_of(old_r[key]):
                return _fail(
                    "R429_DELTA_ENVSIM_PROOF_FAIL",
                    f"the OLD region leaks {name} -- impossible by construction; investigate",
                )
    except RuntimeError as exc:
        return _fail("R429_DELTA_ENVSIM_PROOF_FAIL", f"the container sim died: {exc}")
    print(
        "R429_DELTA_PROOFS_OK (default-identity byte form + knob-on export form + the container-sim "
        "env identity, all under the target posture)"
    )

    # (5) the splice identity: the two replacements are byte-reversible
    # -- nothing outside the anchors moves.
    out = data.replace(OLD_ENV.encode("utf-8"), NEW_ENV.encode("utf-8"))
    out = out.replace(OLD_DOC.encode("utf-8"), NEW_DOC.encode("utf-8"))
    if out.replace(NEW_ENV.encode("utf-8"), OLD_ENV.encode("utf-8")).replace(
        NEW_DOC.encode("utf-8"), OLD_DOC.encode("utf-8")
    ) != data:
        return _fail("R429_DELTA_REFUSED", "the splices do not round-trip to the pre-delta bytes; refusing to write")
    forms = {
        "iexp": out.count(b"${IEXP_W13B:+export IEXP_W13B=${IEXP_W13B};}"),
        "ladder": out.count(LADDER_FORM.encode("utf-8")),
        "kvtag": out.count(KVTAG_FORM.encode("utf-8")),
    }
    if any(v != 1 for v in forms.values()):
        return _fail("R429_DELTA_REFUSED", f"a passthrough FORM count != 1 in the new bytes: {forms}")

    # ---- backup (md5-verified), apply, bash -n ----
    shutil.copy2(SERVE, BAK)
    with open(BAK, "rb") as fh:
        bak_md5 = hashlib.md5(fh.read()).hexdigest()
    if bak_md5 != CURRENT_MD5:
        return _fail(
            "R429_DELTA_BACKUP_MD5_UNEXPECTED",
            f"{bak_md5} -- the backup is NOT the r386 build; refusing",
        )

    with open(SERVE, "wb") as fh:
        fh.write(out)

    rc = subprocess.run([_bash(), "-n", SERVE], capture_output=True, text=True)
    if rc.returncode != 0:
        shutil.copy2(BAK, SERVE)
        return _fail(
            "R429_DELTA_BASH_N_FAIL",
            f"{rc.stderr.strip()} -- ROLLED BACK to the r386 build",
        )

    with open(SERVE, "rb") as fh:
        new_md5 = hashlib.md5(fh.read()).hexdigest()
    print(
        f"R429_DELTA_OK backup={BAK} new_md5={new_md5} (+{len(out) - len(data)} bytes: the two r429 "
        f"passthroughs + the doc lines; bash -n clean; forms iexp={forms['iexp']} ladder={forms['ladder']} "
        f"kvtag={forms['kvtag']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
