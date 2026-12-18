#!/usr/bin/env python3
"""r431_serve_delta.py -- the r431 gemma-lane serve-script delta: the
VLLM_ARC_R431_GEMMA arm's ONE engine-side passthrough.

THE DEFECT THIS DELTA CLOSES (the r429 chain's own class, caught there
before a boot was burned): the rig's serve build composes the serve
process environment from EXPLICIT lines -- the docker exec -d ...
bash -c command text, one ${VAR:+export VAR=${VAR};} passthrough per
forwarded variable -- and the rig-host env never crosses a docker exec.
The r431 runner's serve chain sets VLLM_ARC_R431_GEMMA=1 (the gemma
six-group extension overlay's arm, tools/ar/r431_overlays/
r431_gemma_probe_det.py -- appended to the r429 kvtag overlay per the
P0c prefix law, INERT unless armed); without a passthrough line the
overlay's _R431_ARM reads nothing, the per-pool [fmreg] announce and
the [fmcap1] store-event record never fire, and the leg would burn a
full boot + a W14 outage to print R431_C_BOOTINV: FAIL over an empty
fmreg_shapes.txt. Downstream of the serve script the channel is sound:
the p74t image's ray_env.get_env_vars_to_copy copies every VLLM_-
prefixed name into the EngineCore and the spawned workers inherit it.

This delta adds ONE opt-in passthrough line (the ${VAR:+...} class),
placed after the r429 LMC_KVTAG line:

  VLLM_ARC_R431_GEMMA=1 (rig-host env)
      -> export VLLM_ARC_R431_GEMMA=1 lands in the serve command
         -> the gemma six-group extension block arms _R431_ARM: the
            per-pool [fmreg] g=i/n announce (the r396 assembly's SIX
            pools read per page -- the once-per-process law would
            read only group 1) + the [fmcap1] per-store-event record
            (the zero-row census, the gemma fold's own discriminator)
  unset -> NO env line, the served env byte-identical to the r429
            build (the default-identity law -- every qwen-lane leg
            and the W14 incumbent are untouched; the pinned preflight
            proofs stay green over the extended serve bytes)

THE ANCHORS ARE IMPORTED, NEVER RETYPED (the never-retype law): the
OLD regions are r429_serve_delta.NEW_ENV / NEW_DOC -- the r429 delta's
own output, the exact bytes the r429 build carries (the r430 chain's
SERVE_MD5 pin 24017a9544c43d3b0397e3003bfcdbd3 cross-reads this file's
CURRENT_MD5). The r429 tool ships alongside this one (the wrapper
md5-pins both at their tracked pins; python puts the script's own dir
on sys.path, so the plain import resolves on the rig host).

Default-identity is proven executably (the r383 strongest form, over
the WHOLE knob matrix -- 16 states, the three carried knobs + the new
one): with the new knob absent the NEW region renders byte-identical
to the OLD region (comment lines aside) under the serve script's own
set -euo pipefail posture, executes to an IDENTICAL environment in the
container sim, and the two splices are byte-reversible. With the knob
set, the exact export text lands and the OLD region contributes
nothing for it. The pre-delta bytes are asserted exactly (the r429
build pin) before any write; the r429 build is backed up first at
.r429bak (md5-verified backup); bash -n after the write, restored on
any failure.

Runs on the rig HOST python3 (stdlib only, the r379 host-probe law).
R431_SERVE/R431_BAK override the paths for the LOCAL SELF-TEST (a
byte copy of the pulled r429 build); R431_BASH names the bash for the
Windows host (bare `bash` from Windows python resolves to the WSL
launcher -- the standing interop law).
Prints: R431_DELTA_OK backup=<path> new_md5=<md5> on success -- the
new SERVE_MD5 pin for the r431 runner's and ship's preflights.

Anchor-literal law (the r383 lesson): both anchors are pure-ASCII
escape-free byte strings -- the em-dash-bearing doc lines are
deliberately NOT part of any anchor.
"""

import hashlib
import itertools
import os
import shutil
import subprocess
import sys

import r429_serve_delta as r429d  # the anchors + the carried knob forms

SERVE = os.environ.get("R431_SERVE", "/root/build/serve_arc_b70.sh")
BAK = os.environ.get("R431_BAK", "/root/build/serve_arc_b70.sh.r429bak")
CURRENT_MD5 = "24017a9544c43d3b0397e3003bfcdbd3"  # the r429 build

# The byte-exact r429 build regions -- the r429 delta's own output
# (imported, never retyped). Pure ASCII; the PLE_CACHE_EXPORT tail
# closes the env region.
OLD_ENV = r429d.NEW_ENV
OLD_DOC = r429d.NEW_DOC

_R431_ENV_BLOCK = (
    "# r431 (P7.7 gemma LMC): the six-group extension overlay arms.\n"
    "# VLLM_ARC_R431_GEMMA=1 arms the r431 block appended to the r429\n"
    "# kvtag overlay (tools/ar/r431_overlays/r431_gemma_probe_det.py):\n"
    "# the per-pool [fmreg] g=i/n announce + the [fmcap1] per-store-\n"
    "# event zero-row record. UNSET = inert (the default-identity law:\n"
    "# the served env byte-identical to the r429 build).\n"
    "${VLLM_ARC_R431_GEMMA:+export VLLM_ARC_R431_GEMMA=${VLLM_ARC_R431_GEMMA};}\n"
)
_TAIL = "$PLE_CACHE_EXPORT\n"
NEW_ENV = OLD_ENV[: -len(_TAIL)] + _R431_ENV_BLOCK + _TAIL

_R431_DOC_BLOCK = (
    "#   VLLM_ARC_R431_GEMMA  r431 (P7.7 gemma LMC): the gemma six-\n"
    "#               group extension overlay's arm (the per-pool fmreg\n"
    "#               announce + the fmcap1 store-event record),\n"
    "#               forwarded. Default UNSET = no env line, the served\n"
    "#               env byte-identical to the r429 build (the default-\n"
    "#               identity law).\n"
)
NEW_DOC = OLD_DOC + _R431_DOC_BLOCK

# knob -> the exact export text its passthrough contributes
KNOBS = dict(r429d.KNOBS)
KNOBS["VLLM_ARC_R431_GEMMA"] = "1"
NEW_KNOBS = ("VLLM_ARC_R431_GEMMA",)
GEMMA_FORM = (
    "${VLLM_ARC_R431_GEMMA:+"
    "export VLLM_ARC_R431_GEMMA=${VLLM_ARC_R431_GEMMA};}"
)
CARRIED = ("IEXP_W13B",) + r429d.NEW_KNOBS


def _bash():
    return os.environ.get("R431_BASH", "bash")


def render(region, knobs):
    """Render the region EXACTLY as the outer script's double-quote
    expansion does, under the serve script's own posture (set -euo
    pipefail, the r386 build's :226). Returns the rendered command-text.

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
    (source order: the carried lines, then the r431 line).
    """
    lines = []
    for name in CARRIED + NEW_KNOBS:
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

    if b"VLLM_ARC_R431_GEMMA" in data:
        return _fail(
            "R431_DELTA_REFUSED",
            "the knob already present -- the delta is one-shot; restore from .r429bak to re-apply",
        )
    if b"\r" in data:
        return _fail(
            "R431_DELTA_REFUSED",
            "CRLF bytes in the serve script -- the MSYS law; refusing to touch a CRLF-contaminated build",
        )

    n_env = data.count(OLD_ENV.encode("utf-8"))
    n_doc = data.count(OLD_DOC.encode("utf-8"))
    if n_env != 1 or n_doc != 1:
        return _fail(
            "R431_DELTA_ANCHOR_MISS",
            f"env_region={n_env} doc_region={n_doc} -- the byte anchors must each be unique; "
            "a drifted serve build must be reconciled first",
        )
    for region in (NEW_ENV, NEW_DOC):
        if any(ch in region for ch in ('"', "$(", "`", "\\")):
            return _fail("R431_DELTA_REFUSED", "a NEW region carries a quote / command / backslash byte")

    cur_md5 = hashlib.md5(data).hexdigest()
    if cur_md5 != CURRENT_MD5:
        return _fail(
            "R431_DELTA_BUILD_MD5_UNEXPECTED",
            f"{cur_md5} -- the live build is NOT the r429 build ({CURRENT_MD5}); refusing",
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
        return _fail("R431_DELTA_SETU_PROOF_FAIL", f"a region render died under the target posture: {exc}")
    print("R431_DELTA_SETU_PROOF_OK (both regions render clean under set -euo pipefail over the 16 knob states)")

    # (2) default-identity, byte form: with the new knob absent the NEW
    # region's rendering equals the OLD region's rendering plus ONLY
    # inert comment lines -- over EVERY carried-knob state (the r431 knob
    # must not disturb any prior lane's env).
    for on in _subsets(CARRIED):
        key = frozenset(on)
        if _strip(new_r[key]) != _strip(old_r[key]):
            return _fail(
                "R431_DELTA_DEFAULT_PROOF_FAIL",
                f"the new-knob-absent rendering carries non-comment deltas for {sorted(on)}: "
                f"old={_strip(old_r[key])!r} new={_strip(new_r[key])!r}",
            )
    # (3) knob-on form: over the whole matrix the NEW region contributes
    # exactly the expected export lines in source order, and the OLD
    # region contributes nothing for the r431 knob.
    for on in _subsets(tuple(KNOBS)):
        key = frozenset(on)
        got = _strip(new_r[key])
        want = _expected(on)
        if got != want:
            return _fail("R431_DELTA_KNOBON_PROOF_FAIL", f"for {sorted(on)}: got {got!r} want {want!r}")
        # the OLD region knows only the carried knobs
        want_old = _expected({n: KNOBS[n] for n in on if n in CARRIED})
        if _strip(old_r[key]) != want_old:
            return _fail(
                "R431_DELTA_KNOBON_PROOF_FAIL",
                f"the OLD region reacts to the r431 knob for {sorted(on)} -- impossible by construction; investigate",
            )
    # (4) the container-sim proof: knob-absent the rendered NEW command
    # contributes an env IDENTICAL to the rendered OLD command; the r431
    # knob set contributes exactly its variable through NEW and nothing
    # through OLD (the rendered command is the only vehicle across
    # docker exec).
    try:
        if env_of(new_r[frozenset()]) != env_of(old_r[frozenset()]):
            return _fail(
                "R431_DELTA_ENVSIM_PROOF_FAIL",
                "the knob-absent rendered commands contribute different envs",
            )
        for name in NEW_KNOBS:
            on = {name: KNOBS[name]}
            key = frozenset(on)
            got = env_of(new_r[key])
            if f"{name}={KNOBS[name]}" not in got:
                return _fail(
                    "R431_DELTA_ENVSIM_PROOF_FAIL",
                    f"the knob-on rendered NEW command does not contribute {name}={KNOBS[name]}: {got}",
                )
            if f"{name}={KNOBS[name]}" in env_of(old_r[key]):
                return _fail(
                    "R431_DELTA_ENVSIM_PROOF_FAIL",
                    f"the OLD region leaks {name} -- impossible by construction; investigate",
                )
    except RuntimeError as exc:
        return _fail("R431_DELTA_ENVSIM_PROOF_FAIL", f"the container sim died: {exc}")
    print(
        "R431_DELTA_PROOFS_OK (default-identity byte form + knob-on export form + the container-sim "
        "env identity, all under the target posture)"
    )

    # (5) the splice identity: the two replacements are byte-reversible
    # -- nothing outside the anchors moves.
    out = data.replace(OLD_ENV.encode("utf-8"), NEW_ENV.encode("utf-8"))
    out = out.replace(OLD_DOC.encode("utf-8"), NEW_DOC.encode("utf-8"))
    if out.replace(NEW_ENV.encode("utf-8"), OLD_ENV.encode("utf-8")).replace(
        NEW_DOC.encode("utf-8"), OLD_DOC.encode("utf-8")
    ) != data:
        return _fail("R431_DELTA_REFUSED", "the splices do not round-trip to the pre-delta bytes; refusing to write")
    forms = {
        "iexp": out.count(b"${IEXP_W13B:+export IEXP_W13B=${IEXP_W13B};}"),
        "ladder": out.count(r429d.LADDER_FORM.encode("utf-8")),
        "kvtag": out.count(r429d.KVTAG_FORM.encode("utf-8")),
        "gemma": out.count(GEMMA_FORM.encode("utf-8")),
    }
    if any(v != 1 for v in forms.values()):
        return _fail("R431_DELTA_REFUSED", f"a passthrough FORM count != 1 in the new bytes: {forms}")

    # ---- backup (md5-verified), apply, bash -n ----
    shutil.copy2(SERVE, BAK)
    with open(BAK, "rb") as fh:
        bak_md5 = hashlib.md5(fh.read()).hexdigest()
    if bak_md5 != CURRENT_MD5:
        return _fail(
            "R431_DELTA_BACKUP_MD5_UNEXPECTED",
            f"{bak_md5} -- the backup is NOT the r429 build; refusing",
        )

    with open(SERVE, "wb") as fh:
        fh.write(out)

    rc = subprocess.run([_bash(), "-n", SERVE], capture_output=True, text=True)
    if rc.returncode != 0:
        shutil.copy2(BAK, SERVE)
        return _fail(
            "R431_DELTA_BASH_N_FAIL",
            f"{rc.stderr.strip()} -- ROLLED BACK to the r429 build",
        )

    with open(SERVE, "rb") as fh:
        new_md5 = hashlib.md5(fh.read()).hexdigest()
    print(
        f"R431_DELTA_OK backup={BAK} new_md5={new_md5} (+{len(out) - len(data)} bytes: the one r431 "
        f"passthrough + the doc lines; bash -n clean; forms iexp={forms['iexp']} ladder={forms['ladder']} "
        f"kvtag={forms['kvtag']} gemma={forms['gemma']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
