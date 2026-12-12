#!/usr/bin/env python3
"""r419_make_tool_pair.py -- GENERATE the r419 tool set (the r409b/r413
tracked-generator law: the set is assembled from mechanically EXTRACTED
verbatim blocks -- the r413 adapter needle region + the r413 in-image
assert heredoc -- plus replace-once patches and the authored r419
sections, so every carried needle line and every carried assert section
is TRANSCRIPTION-FREE).

Inputs (read at generation time, never guessed):
  - the r413 pair AS COMMITTED AT THE CONTENT PIN (tools/ar/
    r413_ship_p74r.sh + tools/ar/r413_build_p74r.sh -- the landed,
    as-run-proven bytes; read from the git blobs, never from disk)
  - the r419 needle-derivation output of tools/ar/r419_derive_needles.py
    (census.json + emitted_bash.txt + emitted_detector_python.txt +
    emitted_shadow_python.txt -- the r397 derivation, already run green)

Outputs: tools/ar/r419_ship_p74s.sh + tools/ar/r419_build_p74s.sh +
tools/ar/r419_probe_p74s.sh (the rig-side PRE-BUILD proof runner).

Every extraction asserts its exact boundary (a moved or edited marker
refuses generation); every replacement asserts its needle matches
exactly once. The census is re-verified against the committed blobs
(a stale derivation directory refuses). After writing, the gates:
  1) the six assert lists match the needle census exactly;
  2) the bash needles and the python rows pair by label (class, form,
     count) against the ASSEMBLED block;
  3) the tool-pair consistency law (the needle lines byte-identical
     across the assembled block + ship + build);
  4) the marker census (each of the 24 in-image markers printed once)
     + no era leftovers + no unresolved sentinels;
  5) the fence re-extraction (the build tool's heredoc IS the assert)
     + the probe pins that text's md5 and the 24 marker names;
  6) the static proof (compile + the undefined-name lint);
  7) the law-8 identity scan;
  8) THE LOCAL EMBEDDED-ASSERT DRY-RUN: sections 1-5 (14 markers) run
     green on this workstation against a materialized git-archive tree
     of the content pin BEFORE any rig contact -- section 6 needs the
     image's stack (lmcache + torch + vllm) and runs FIRST in the
     rig-side probe, before the docker build;
  9) the derivation diffs (the r413 blobs -> the emitted tools).

The r419 delta vs the r413 pair (each change authored or replace-once):
  ship: the 2-file overlay law (the detector + the r43 transfer shadow);
  the pin + clean-tree law widened to the shadow and the probe tool + a
  TRACKED gate (git diff --quiet is vacuous for an untracked path); the
  emitted needle block; the probe runner shipped beside the build tool.
  build: the p74r base refuses; the staged-delta 2 files; THE PRE-BUILD
  PROBE GATE (the build refuses unless the byte-identical assert passed
  on the base with this very tarball); the base adapter extraction +
  THE BASE-ERA PROOF (the base's installed detector + shadow pinned at
  the pre-r418 md5s, the two stale forms PRESENT in them); the same
  needle block; the assert heredoc patched: the 2-file BYTES law, the
  SEVEN inherited md5s (the shadow leaves the set), the emitted
  FORMS_DE/GONE_FORMS_DE + FORMS_TS/GONE_FORMS_TS, the r418 order
  chains, the extended DETECTOR route proof, THE PUBLISH PROOF (the
  single-install law), THE SHADOW ROUTE PROOF, THE R418 HANDSHAKE
  (CPU-only: the real adapter branch -> the real stock register path ->
  the installed shadow, registered D2H/H2D byte-true, the blind
  negative control, the fail-loud geometry guard), then the global
  P74R_ -> P74S_ rename; Dockerfile: the p74s manifest lineage; tail:
  the parent-manifest gate + the 3-file installed-md5 awk verify + the
  POST-BUILD installed-bytes assert re-run.
  probe: NEW -- the FULL assert extracted from the staged build runner
  (md5-pinned to the generator's bytes) and run on the base with the
  overlay bind-mounted read-only, in a transient mirroring the docker
  RUN seat for seat; the build gates on its ok-marker (the tarball +
  the build-runner md5s; every ship deletes it).
"""

import ast
import difflib
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AR = os.path.join(REPO, "tools", "ar")
D = os.path.join(tempfile.gettempdir(), "r419derive")
R413_SHIP_REL = "tools/ar/r413_ship_p74r.sh"
R413_BUILD_REL = "tools/ar/r413_build_p74r.sh"
R419_SHIP_REL = "tools/ar/r419_ship_p74s.sh"
R419_BUILD_REL = "tools/ar/r419_build_p74s.sh"
R419_PROBE_REL = "tools/ar/r419_probe_p74s.sh"
OUT_SHIP = os.path.join(REPO, R419_SHIP_REL)
OUT_BUILD = os.path.join(REPO, R419_BUILD_REL)
OUT_PROBE = os.path.join(REPO, R419_PROBE_REL)
DRYRUN_OUT = os.path.join(D, "p74s_dryrun.out")
SHIP_DIFF = os.path.join(D, "ship_derivation.diff")
BUILD_DIFF = os.path.join(D, "build_derivation.diff")
SHELL_CENSUS = os.path.join(D, "emitted_shell_census.txt")

R419_SHA = "0646e7066dceae57a1454660de5d1b714f6371eb"
P74R_SHA = "166e69b8f10557c14e3796fff67d6f8352dff0e8"
P74Q_SHA = "5b724a4fdef693300955621df4530ac93311d148"
P74P_SHA = "c95a9744eddb61184c7d3530bd8e1e24491ee8a5"
KITF_AD = "vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py"
KITF_DE = "vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py"
KITF_TS = "vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py"
INHERITED7 = (
    KITF_AD,
    "vllm_gaudi/xpu/patches/lmcint/__init__.py",
    "vllm_gaudi/xpu/patches/lmcint/utils.py",
    "vllm_gaudi/xpu/patches/lmcache_hma_connector.py",
    "vllm_gaudi/xpu/patches/mamba_lmcache_glue.py",
    "vllm_gaudi/xpu/patches/mamba_hybrid_snap_glue.py",
    "vllm_gaudi/xpu/patches/lmc_mx_boot_gate.py",
)
KIT_PATHS9 = INHERITED7 + (KITF_DE, KITF_TS)
# the two stale forms the build's base-era proof greps for: each must BE
# a derivation-proven stale needle of the emitted block (gate 1)
REWAP_GONE = "any pitch. (r412 correction: this note originally"
TS_GONE = ("paged = _TENSOR_FROM_PTR(ptr, layer_shape, key_value.dtype, "
           "paged_memory_device)")
SERVE_MD5 = "c02fa7a2ea0b999eb6c74b3316e53ecc"
SERVE_BAK_MD5 = "3039353f870d7912c489d1ee00357833"
IMG_TAG = "vllm-arc:v0.30.0-b70-p74s"
BASE_TAG = "vllm-arc:v0.30.0-b70-p74r"

TOKENS = ("needA", "needD", "needS", "GONEA", "GONED", "GONES")
# 19 carried + 5 NEW (PUBLISH, SHADOW, HANDSHAKE, the two R418 orders)
MARKERS = (
    "BYTES_OK", "INHERITED_OK", "KIT_FORM_OK", "AST_OK",
    "R398_ORDER_OK", "R400_ORDER_OK", "R402_ORDER_OK", "R405_ORDER_OK",
    "R407_ORDER_OK", "R410_ORDER_OK", "R412_ORDER_OK",
    "R418_DET_ORDER_OK", "R418_SHADOW_ORDER_OK", "PYCOMPILE_OK",
    "ITEMSIZE_OK", "REGISTRATION_OK", "ADAPTER_OK", "IMPORT_OK",
    "DETECTOR_OK", "PUBLISH_OK", "SHADOW_OK", "HANDSHAKE_OK",
    "IDXDTYPE_OK", "IMAGE_ASSERTS_OK",
)
DRYRUN_MARKERS = (
    "BYTES_OK", "INHERITED_OK", "KIT_FORM_OK", "AST_OK",
    "R398_ORDER_OK", "R400_ORDER_OK", "R402_ORDER_OK", "R405_ORDER_OK",
    "R407_ORDER_OK", "R410_ORDER_OK", "R412_ORDER_OK",
    "R418_DET_ORDER_OK", "R418_SHADOW_ORDER_OK", "PYCOMPILE_OK",
)
CUT = "# 6) the import smoke + the inherited chain re-proofs"
FENCE_OPEN = "cat > \"$CTX/p74s_image_assert.py\" <<'ASSERT_EOF'\n"
FENCE_CLOSE = "\nASSERT_EOF\n"


def J(*parts):
    """compose one line from parts (no .format on literal braces)"""
    return "".join(str(p) for p in parts)


def BL(*lines):
    """join complete bash lines with their trailing newlines"""
    return "".join(ln + "\n" for ln in lines)


def rd(p):
    with open(p, encoding="utf-8", newline="") as fh:
        return fh.read()


def wr(p, text):
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def fail(msg):
    raise SystemExit("R419_MAKE_FAIL: " + msg)


def replace_once(content, old, new, tag):
    n = content.count(old)
    if n != 1:
        fail("replace_once {}: needle count {} != 1 ({!r})".format(tag, n, old[:70]))
    return content.replace(old, new)


def replace_all(content, old, new, want, tag):
    n = content.count(old)
    if n != want:
        fail("replace_all {}: needle count {} != {} ({!r})".format(tag, n, want, old[:70]))
    return content.replace(old, new)


def slice_once(content, start_marker, end_marker, end_inclusive, tag):
    """(middle, before, after) with the start marker asserted unique in
    the whole text and the end marker asserted unique AFTER it. THE
    MIDDLE EXCLUDES THE START MARKER (the r413 namesake returned it
    INCLUDED): a site that means to carry its first line re-emits it --
    four r419 sites read the inclusive convention and each silently
    dropped a line (the ship's set -euo pipefail + its serve header
    comment, the build's BUILT= stamp + its preflight header comment;
    the shell-name gate refuses the functional class)"""
    if content.count(start_marker) != 1:
        fail("slice {}: start marker count {} != 1".format(tag, content.count(start_marker)))
    a = content.index(start_marker)
    rest = content[a + len(start_marker):]
    if rest.count(end_marker) != 1:
        fail("slice {}: end marker count {} != 1 after the start".format(
            tag, rest.count(end_marker)))
    b = rest.index(end_marker)
    if end_inclusive:
        b += len(end_marker)
    return rest[:b], content[:a], rest[b:]


def splice_list(text, head, new_block):
    """Replace the python list literal `head = [ ... ]` (closing bracket
    alone on its line) with new_block; the head is anchored by its
    preceding newline (FORMS_DE is a substring of GONE_FORMS_DE)."""
    anchor = "\n" + head + " = ["
    if text.count(anchor) != 1:
        fail("splice_list {}: anchor count {} != 1".format(head, text.count(anchor)))
    a = text.index(anchor) + 1
    b = text.index("\n]\n", a) + 3
    return text[:a] + new_block + text[b:]


def git_bytes(args):
    try:
        proc = subprocess.run(
            ["git", "-C", REPO] + args, capture_output=True, check=True)
    except subprocess.CalledProcessError as exc:
        fail("git {} exited {}".format(" ".join(args), exc.returncode))
    return proc.stdout


def blob_text(sha, rel):
    text = git_bytes(["show", sha + ":" + rel]).decode("utf-8")
    if "\r" in text:
        fail("blob {}:{} carries a CR byte".format(sha[:7], rel))
    return text


def blob_md5(sha, rel):
    return hashlib.md5(git_bytes(["show", sha + ":" + rel])).hexdigest()


def blob_lines(sha, rel):
    return git_bytes(["show", sha + ":" + rel]).count(b"\n")


def census_load():
    p = os.path.join(D, "census.json")
    if not os.path.isfile(p):
        fail("census.json missing -- run tools/ar/r419_derive_needles.py first")
    with open(p, encoding="utf-8") as fh:
        c = json.load(fh)
    # the census must describe the content pin (a stale derivation
    # directory refuses here, never at the rig)
    for key, sha, rel in (
        ("adapter_new", R419_SHA, KITF_AD),
        ("detector_new", R419_SHA, KITF_DE),
        ("shadow_new", R419_SHA, KITF_TS),
        ("adapter_old", P74R_SHA, KITF_AD),
        ("detector_old", P74R_SHA, KITF_DE),
        ("shadow_old", P74R_SHA, KITF_TS),
    ):
        got = blob_md5(sha, rel)
        if c["md5"][key] != got:
            fail("census md5 {} {} != the committed blob {}".format(key, c["md5"][key], got))
    for key, sha, rel in (
        ("detector_new", R419_SHA, KITF_DE),
        ("detector_old", P74R_SHA, KITF_DE),
        ("shadow_new", R419_SHA, KITF_TS),
        ("shadow_old", P74R_SHA, KITF_TS),
    ):
        if c["lines"][key] != blob_lines(sha, rel):
            fail("census lines {} != the committed blob line count".format(key))
    # the arithmetic identities the stale-image refusal rides on
    pos = (c["needA"] + c["needD_carried"] + c["needD_new"]
           + c["needS_carried"] + c["needS_new"])
    gone = c["GONEA"] + c["GONED_carried"] + c["GONED_new"] + c["GONES"]
    if pos != c["positive"] or gone != c["gone"] or pos + gone != c["pins"]:
        fail("census arithmetic broke (positive {}/{} gone {}/{})".format(
            pos, c["positive"], gone, c["gone"]))
    if c["needD_carried_r413"] + c["needD_extra"] != c["needD_carried"]:
        fail("census needD_carried split broke")
    if c["stale"]["p74r"]["missing"] != c["needD_new"] + c["needS_new"]:
        fail("census p74r missing != the NEW r418 forms")
    if c["stale"]["p74r"]["stale_present"] != c["GONED_new"] + c["GONES"]:
        fail("census p74r stale_present != the p74r-era GONE forms")
    return c


def emitted(name):
    p = os.path.join(D, name)
    if not os.path.isfile(p):
        fail(name + " missing -- run tools/ar/r419_derive_needles.py first")
    text = rd(p)
    if "\r" in text:
        fail(name + " carries a CR byte")
    return text


def split_lists(text, first, second):
    """Split an emitted python block into its two lists, each `NAME = [
    ... ]` and each closing bracket alone on its line."""
    mark = "]\n" + second + " = ["
    if text.count(mark) != 1:
        fail("emitted split {} / {} ambiguous".format(first, second))
    a = text.index(mark) + 1
    one, two = text[:a] + "\n", text[a + 1:]
    if not two.endswith("]\n"):
        fail("emitted {} does not end at its closing bracket".format(second))
    return one, two


def list_rows(block, head):
    body = block[len(head) + 3:].rstrip("\n")
    rows = ast.literal_eval(body)
    return [tuple(r) for r in rows]


def census_block(block):
    counts = dict.fromkeys(TOKENS, 0)
    for ln in block.splitlines():
        head = ln.split(" ", 1)[0]
        if head in counts:
            counts[head] += 1
    return counts


def needle_lines(text):
    return [ln for ln in text.splitlines()
            if ln.split(" ", 1)[0] in TOKENS]


def needle_block(c):
    ship = blob_text(R419_SHA, R413_SHIP_REL)
    region, _, _ = slice_once(
        ship,
        "# r389 anchors (inherited from p74j)",
        "# the detector needle block -- the r413 derivation output",
        False,
        "the r413 ship adapter needle region",
    )
    # the raw carried region must carry no stale leg reference; the ONE
    # comment patch the era note owes comes AFTER the scan (no needle
    # line changes: the derivation proved the adapter byte-identical
    # p74r -> pin, so every carried needle holds at its carried count)
    for token in ("r413", "R413", "p74r", "P74R", "R412_SHA"):
        if token in region:
            fail("an r413 leg reference survived inside the carried region: " + token)
    region = replace_once(
        region,
        "# refusals below add the p74q era)\n",
        "# refusals below add the p74q + p74r eras)\n",
        "the stale-era note",
    )
    # the era note's own "p74r eras" mention is the ONE sanctioned p74r
    # byte in the region (the stale-form refusals now span the p74r-era
    # rewrap line the r418 fix retired)
    if region.count("p74r") != 1:
        fail("the era note is not the only p74r reference in the region")
    emitted_bash = emitted("emitted_bash.txt")
    if not emitted_bash.startswith(
            "# the detector needle block -- the r419 derivation output (the r397\n"):
        fail("emitted_bash.txt does not open with the r419 derivation header")
    if not emitted_bash.endswith("\n"):
        fail("emitted_bash.txt does not end on a newline")
    block = region.rstrip("\n") + "\n\n" + emitted_bash
    got = census_block(block)
    want = {
        "needA": c["needA"], "needD": c["needD_carried"] + c["needD_new"],
        "needS": c["needS_carried"] + c["needS_new"],
        "GONEA": c["GONEA"], "GONED": c["GONED_carried"] + c["GONED_new"],
        "GONES": c["GONES"],
    }
    if got != want:
        fail("the needle block census {} != the derivation {}".format(got, want))
    total = sum(got.values())
    if total != c["pins"]:
        fail("the needle block carries {} pins != {}".format(total, c["pins"]))
    # the base-era proof's two stale forms ARE derivation-proven needles
    for form, token in ((REWAP_GONE, "GONED"), (TS_GONE, "GONES")):
        n = sum(1 for ln in block.splitlines()
                if ln.split(" ", 1)[0] == token and form in ln)
        if n != 1:
            fail("the base-era stale form is not a unique {} needle: {!r}".format(token, form))
    return block


# ---------------------------------------------------------------- the ship
def ship_tool(block, c):
    m = c["md5"]
    ad_lines = blob_lines(R419_SHA, KITF_AD)
    ship13 = blob_text(R419_SHA, R413_SHIP_REL)

    a8 = m["adapter_new"][:8]
    d8, s8 = m["detector_new"][:8], m["shadow_new"][:8]
    do8, so8 = m["detector_old"][:8], m["shadow_old"][:8]
    t = BL(
        "#!/bin/bash",
        "# r419_ship_p74s.sh -- ship the P7.7b r418-kit image delta to the rig:",
        "# vllm-arc:v0.30.0-b70-p74s = p74r + the 2-FILE lmcint kit overlay (the",
        "# detector + the r43 transfer shadow) of the 0646e706 content commit",
        "# (PR #405, the r418 tenth-defect fix -- the ONLY vllm_gaudi bytes",
        "# that differ from the p74r content commit 166e69b8):",
        "#   - r418 THE TENTH-DEFECT FIX (convicted in bytes OFFLINE on the",
        "#     p74r image's own environment, tools/ar/r418_ptrsproof.py,",
        "#     43/43): the stock XPU connector keeps only the ADDRESSES of",
        "#     the certified kit views (a uint64 pointer tensor,",
        "#     xpu_connectors.py:130) and hands THAT to multi_layer_kv_transfer",
        "#     -- the live form is always ptrs (the r394i bank: form=ptrs",
        "#     22/22). A pointer carries no stride: the shadow's ptrs branch",
        "#     rebuilt each layer through _tensor_from_ptr, the C-contiguous",
        "#     stride product -- page pitch 589,824 over a BLNHC pool whose",
        "#     page pitch is 6,893,568 -- so address'(l, p, t) =",
        "#     (l + p) * 589,824 + t * 512: the engine's own address ONLY at",
        "#     block 0. Every other stored and loaded row was a foreign row,",
        "#     self-consistent through the same view -- the served pass-2",
        "#     salad with zero draft acceptance.",
        "#   - THE FIX: the detector (the one seat that still sees the",
        "#     certified tensors) publishes the certified page views",
        "#     (NB, BS, 2, HS) keyed by data pointer into a per-process",
        "#     registry on lmcache_native; the shadow's ptrs branch consumes",
        "#     them shape-guarded (ValueError on a geometry disagreement --",
        "#     fail-loud) with a LOUD once-only C-contiguous fallback for",
        "#     unregistered pointers. The dense lanes stay behavior-preserving",
        "#     (a per-layer-contiguous pool: the e01 pitch IS the true pitch).",
        J("#   - Kit: the detector 155 -> ", c["lines"]["detector_new"],
          " lines (md5 ", do8, " -> ", d8, "); the shadow 130 -> ",
          c["lines"]["shadow_new"], " lines (md5 ", so8, " -> ", s8,
          "); the adapter BYTE-UNCHANGED (md5 ", a8,
          ", the p74r bytes). Bank results/2026-12-12-p77-r418-"),
        "#     ptrs-stride-loss/, PR #405.",
        "# This ship re-proves the overlay set against BOTH prior generations",
        "# (the r397 law: DERIVED, never asserted): tools/ar/",
        "# r419_derive_needles.py re-derived the r413 255-pin block against",
        J("#     the actual 0646e70 bytes: ", c["pins"], " pins = ",
          c["positive"], " positive [", c["needA"], " adapter carried + ",
          c["needD_carried"] + c["needD_new"], " detector: ", c["needD_carried"],
          " carried (", c["needD_carried_r413"],
          " r413-carried + the registry's shared lmcache_native import) + ",
          c["needD_new"], " NEW r418] + "),
        J("#     ", c["needS_carried"] + c["needS_new"], " shadow [",
          c["needS_carried"], " carried r43 + ", c["needS_new"],
          " NEW r418, the shadow's first needle set beyond its md5] + ",
          c["gone"], " stale GONE ["),
        J("#     ", c["GONEA"], " adapter carried + ", c["GONED_carried"] + c["GONED_new"],
          " detector: ", c["GONED_carried"], " carried + ", c["GONED_new"],
          " NEW p74r-era (the note heads the r418 rewrap retired) + ",
          c["GONES"], " shadow (the convicted from-ptr line)];"),
        "#     every r418 form PROVEN new=expected/old=0, every stale form",
        "#     PRESENT in the era it discriminates. The derivation CAUGHT",
        "#     two bad hand-authored NEW candidates at generation time (both",
        "#     already in the p74r bytes: the detector's lmcache_native",
        "#     import, the shadow's install global decl -- the r397/r413",
        "#     derive-defect class, reclassified carried). The p74r bytes",
        "#     (the INSTALLED base kit) fail this set with 35 missing + 3",
        "#     stale-present; the p74q bytes with 53 + 4 -- the stale-image",
        "#     refusal, proven at generation time, banked with this leg.",
        "# The overlay keeps the 2-FILE form (the p74q precedent): the DELTA",
        "# gate names exactly the detector + the shadow and the inherited",
        "# hard-gate stays at SEVEN files (the adapter + the 6 other kit",
        "# files byte-unchanged p74r -> pin, re-proven in-image on 7 md5s).",
        "# NEW at r419: the rig-side PRE-BUILD PROBE -- the FULL in-image",
        "# assert (all 24 markers, sections 1-6: the byte law, the census,",
        "# the ordering laws, py_compile, the import smoke, the publish +",
        "# shadow route proofs, the r418 handshake) runs on the p74r base",
        "# with the staged overlay bind-mounted read-only BEFORE the image",
        "# build (the r418 proof pattern, made standing -- section 6's first",
        "# execution is the probe's, never the docker build's); the build",
        "# gates on its ok-marker (the tarball + the build-runner md5s), and",
        "# every ship DELETES the marker",
        "# Provenance/laws: the overlay follows the r300 staged-delta pattern",
        "# (a CONTENT pin, never a HEAD pin). WORKING CANDIDATE, not a",
        "# certificate (law 11). Then probe + build in SEPARATE ssh calls:",
        "#   ARC_RIG=root@<rig> tools/ar/r419_ship_p74s.sh",
        "#   ssh rig: nohup setsid bash /root/build/r419_probe_p74s.sh \\",
        "#     > /root/build/p74s_r419_probe.log 2>&1 &",
        "#   ssh rig: (after the probe prints R419_PROBE_OK) nohup setsid \\",
        "#     bash /root/build/r419_build_p74s.sh \\",
        "#     > /root/build/p74s_r419_build.log 2>&1 &",
        "# Rig address from the caller's environment (law 8: never in-tree).",
    )
    carried, _, _ = slice_once(
        ship13, "set -euo pipefail\n", "DST=/root/build/p74stage_r413\n",
        True, "the r413 ship carried head",
    )
    carried = replace_once(carried, "p74stage_r413", "p74stage_r419", "the r419 stage dir")
    # slice_once drops its own start marker: the strict mode is the
    # tool's FIRST command, re-emitted here (the first three ships ran
    # WITHOUT it -- the shell-name gate refuses that at generation time)
    t += "set -euo pipefail\n" + carried
    t += BL(
        "R419_SHA=" + R419_SHA,
        "P74R_SHA=" + P74R_SHA,
        "KITF_AD=" + KITF_AD,
        "KITF_DE=" + KITF_DE,
        "KITF_TS=" + KITF_TS,
        "SERVE_MD5=" + SERVE_MD5 + "   # the rig-side r386 build pin",
        "SERVE_BAK_MD5=" + SERVE_BAK_MD5 + "  # the rig-side r383 backup",
        J("NEW_AD_MD5=", m["adapter_new"], "   # the kit adapter (UNCHANGED,",
          " the p74r bytes, ", ad_lines, " lines)"),
        J("NEW_DE_MD5=", m["detector_new"], "   # the r418 kit detector",
          " (0646e70, ", c["lines"]["detector_new"], " lines)"),
        J("NEW_TS_MD5=", m["shadow_new"], "   # the r418 kit shadow",
          " (0646e70, ", c["lines"]["shadow_new"], " lines)"),
        "",
        J('echo "== r419 P7.7b r418-kit ship (the 2-file lmcint kit delta',
          ' [the detector + the r43 transfer shadow] + the build runner +',
          ' the PRE-BUILD probe runner; the serve build UNCHANGED,',
          ' verified in place)"'),
        "# content-pin, never HEAD-pin (the r300 law); the five shipped files",
        "# TRACKED-COMMITTED-CLEAN: ls-files first (git diff --quiet is",
        "# vacuous for an untracked path -- the existence-only gate class),",
        "# then HEAD (a staged-but-uncommitted tool must refuse), then the pin",
        r'''for f in "$KITF_DE" "$KITF_TS" tools/ar/r419_ship_p74s.sh \
         tools/ar/r419_build_p74s.sh tools/ar/r419_probe_p74s.sh; do
  [ -f "$REPO/$f" ] || { echo "R419_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" ls-files --error-unmatch -- "$f" >/dev/null 2>&1 \
    || { echo "R419_SHIP_REFUSED ($f untracked -- commit first)"; exit 1; }
  git -C "$REPO" diff --quiet HEAD -- "$f" \
    || { echo "R419_SHIP_REFUSED ($f differs from HEAD -- commit first)"; exit 1; }
done''',
        r'''for f in "$KITF_DE" "$KITF_TS"; do
  git -C "$REPO" diff --quiet "$R419_SHA" -- "$f" \
    || { echo "R419_SHIP_REFUSED ($f differs from the content commit $R419_SHA)"; exit 1; }
done''',
        "# the 2-file overlay law, hard-gated: the vllm_gaudi delta from the",
        "# p74r content commit to the pin names EXACTLY the kit detector + the",
        "# r43 transfer shadow (the adapter + the 6 other kit files are the",
        "# inherited set -- byte-unchanged, re-proven in-image on 7 md5s)",
        '''DELTA_N=$(git -C "$REPO" diff --name-only "$P74R_SHA" "$R419_SHA" -- vllm_gaudi/ | wc -l)
[ "$DELTA_N" = "2" ] \\
  || { echo "R419_SHIP_REFUSED (the p74r->pin vllm_gaudi delta names $DELTA_N files, expected exactly 2)"; exit 1; }
DELTA_F=$(git -C "$REPO" diff --name-only "$P74R_SHA" "$R419_SHA" -- vllm_gaudi/ | sort | tr '\\n' ' ')
[ "$DELTA_F" = "$KITF_DE $KITF_TS " ] \\
  || { echo "R419_SHIP_REFUSED (the delta files are '$DELTA_F', expected exactly '$KITF_DE $KITF_TS ')"; exit 1; }''',
    )
    t += J('git -C "$REPO" diff --quiet "$P74R_SHA" "$R419_SHA" -- \\\n',
           "".join("  " + p + " \\\n" for p in INHERITED7),
           '  || { echo "R419_SHIP_REFUSED (an inherited kit file drifted'
           ' p74r->pin -- the overlay is 2 files)"; exit 1; }\n')
    t += BL(
        J('echo "R419_DELTA_OK (p74r $P74R_SHA -> pin $R419_SHA: exactly 2',
          ' vllm_gaudi files, the kit detector + the r43 transfer shadow --',
          ' the adapter + the 6 other kit files byte-unchanged, the shadow now',
          ' an overlay file)"', ),
        "",
        "# the pinned kit must really carry the CONVERGED repair set (r389 +",
        "# r390 inherited + r393 + r396 inherited + r398 inherited + r400",
        "# inherited + r402 inherited + r405 inherited + r407 inherited +",
        "# r410 inherited + the r412 ninth-defect fix inherited + THE NEW",
        "# r418 tenth-defect fix): every instrument byte-form at its expected",
        "# count + the p74j-era AND p74k-era AND p74l-era AND p74m-era AND",
        "# p74n-era AND p74o-era adapter forms AND the p74p-era + p74q-era +",
        "# p74r-era detector forms AND the convicted p74r shadow line PROVEN",
        "# GONE (byte-form keys, the r363b law -- the same set the build's",
        "# in-image assert re-proves on the installed bytes; the set was",
        "# DERIVED against the ACTUAL 0646e70 bytes and proven against BOTH",
        "# prior generations: every r418 form absent from the p74r-era and",
        "# p74q-era bytes, every stale form present in the era it",
        "# discriminates)",
        'PIN_AD=$(git -C "$REPO" show "$R419_SHA:$KITF_AD")',
        'PIN_DE=$(git -C "$REPO" show "$R419_SHA:$KITF_DE")',
        'PIN_TS=$(git -C "$REPO" show "$R419_SHA:$KITF_TS")',
    )
    # a slice_once region EXCLUDES its start marker -- the def line of the
    # first function in each slice -- so every def line is ONE constant,
    # prepended exactly once (the needD/GONED defs sit INSIDE the regions)
    def_a = "needA() {  # needA <count> <form> <label>\n"
    def_d = "needD() {  # needD <count> <form> <label>\n"
    def_ga = "GONEA() {  # GONEA <form> <label>\n"
    def_gd = "GONED() {  # GONED <form> <label>\n"
    funcs_a, _, after_a = slice_once(
        ship13, def_a, def_ga, False,
        "the r413 ship needle functions (needA + needD)",
    )
    funcs_b, _, _ = slice_once(
        after_a, def_ga, "# r389 anchors (inherited from p74j)\n", False,
        "the r413 ship needle functions (GONEA + GONED)",
    )
    funcs_a = def_a + replace_all(
        funcs_a, "R413_SHIP_REFUSED", "R419_SHIP_REFUSED", 2, "need fns")
    funcs_b = def_ga + replace_all(
        funcs_b, "R413_SHIP_REFUSED", "R419_SHIP_REFUSED", 2, "gone fns")
    # needS + GONES are DERIVED from the STANDALONE needD/GONED BODIES
    # (never the two-function slices: a rename on those would touch
    # needA/GONEA too): the carried body + an authored def line, the
    # detector source + the refusal noun swapped once each
    needd_fn, _, _ = slice_once(
        ship13, def_d, def_ga, False, "the r413 ship needD body",
    )
    goned_fn, _, _ = slice_once(
        after_a, def_gd, "# r389 anchors (inherited from p74j)\n", False,
        "the r413 ship GONED body",
    )
    needd_fn = replace_all(needd_fn, "R413_SHIP_REFUSED", "R419_SHIP_REFUSED", 1,
                           "the needS ship marker")
    goned_fn = replace_all(goned_fn, "R413_SHIP_REFUSED", "R419_SHIP_REFUSED", 1,
                           "the GONES ship marker")
    if "needD" in needd_fn or "GONED" in goned_fn:
        fail("a needle-fn body carries its own name -- the def-line law broke")
    needs_fn = ("needS() {  # needS <count> <form> <label>\n"
                + replace_once(needd_fn, '"$PIN_DE"', '"$PIN_TS"', "needS source"))
    needs_fn = replace_once(needs_fn, "pinned detector form wrong", "pinned shadow form wrong",
                            "needS refusal")
    gones_fn = ("GONES() {  # GONES <form> <label>\n"
                + replace_once(goned_fn, '"$PIN_DE"', '"$PIN_TS"', "GONES source"))
    gones_fn = replace_once(gones_fn, "stale detector form present",
                            "stale shadow form present", "GONES refusal")
    t += funcs_a + needs_fn + funcs_b + gones_fn
    t += BL(block if block.endswith("\n") else block + "\n", "")
    t += BL(
        J('echo "R419_PIN_KIT_OK (pinned kit carries the CONVERGED set: r389',
          ' walk + r390 third class + r393 itemsize + r396',
          ' per-attention-group + r398 mamba pool-view + r400',
          ' block-outermost stride + r402 per-layer seed-sizing + r405',
          ' load-path byte-view + r407 load-side seed-expectation + r410',
          ' FA2-pool view + fail-loud refusal + detector pair-row guard +',
          ' the r412 ninth-defect fix + THE r418 tenth-defect fix -- ',
          c["pins"], ' forms at expected counts [', c["needA"],
          ' adapter incl. the fall-through count law + ',
          c["needD_carried"] + c["needD_new"], ' detector: ', c["needD_carried"],
          ' carried + ', c["needD_new"], ' NEW r418 + ',
          c["needS_carried"] + c["needS_new"], ' shadow: ', c["needS_carried"],
          ' carried r43 + ', c["needS_new"], ' NEW r418], the ', c["gone"],
          ' stale forms GONE [', c["GONEA"], ' carried adapter: 3 p74j-era +',
          ' 3 p74k-era + 4 p74l-era + 3 p74m-era + 2 p74n-era + 1 p74o-era;',
          ' ', c["GONED_carried"] + c["GONED_new"], ' detector: 4 p74p-era',
          ' carried + 3 p74q-era + ', c["GONED_new"],
          ' NEW p74r-era; ', c["GONES"],
          ' shadow: the convicted stride-blind from-ptr line])"'),
        "",
    )
    serve, _, _ = slice_once(
        ship13,
        "# the serve build law, RIG-SIDE (the r388/r391 precedent: the r386 build\n",
        " -- VERIFIED IN PLACE, never re-shipped)\"\n",
        True, "the r413 ship serve block",
    )
    serve = replace_all(serve, "R413_", "R419_", 3, "the serve block tags")
    # slice_once drops its own start marker: the block's header line
    # rides again (the slice's own start marker)
    t += ("# the serve build law, RIG-SIDE (the r388/r391 precedent: the"
          " r386 build\n") + serve + "\n"
    t += r'''

TARBALL="$DST/p74s_delta_r419.tar"
LOCAL_TB=$(mktemp -d)/p74s_delta_r419.tar
# -o BEFORE the -- pathspec separator (the r357 archive-order law)
git -C "$REPO" archive --format=tar -o "$LOCAL_TB" "$R419_SHA" -- "$KITF_DE" "$KITF_TS"
NFILES=$(git -C "$REPO" archive --format=tar "$R419_SHA" -- "$KITF_DE" "$KITF_TS" | tar -tf - | grep -vc '/$')
[ "$NFILES" = "2" ] \
  || { echo "R419_SHIP_REFUSED (archive carries $NFILES files, expected 2)"; exit 1; }
TMD5=$(md5sum "$LOCAL_TB" | cut -d' ' -f1)

echo "== shipping (md5 verified in separate ssh calls)"
# every ship INVALIDATES the probe ok-marker: the build re-requires a
# probe pass on THIS shipped set (a re-generated assert over a
# byte-identical tarball must never ride an earlier probe's pass)
ssh "$RIG" "mkdir -p $DST && rm -f $DST/p74s_probe_ok" < /dev/null
scp -q "$LOCAL_TB" "$RIG:$TARBALL"
echo "$TMD5  p74s_delta_r419.tar" > "$LOCAL_TB.md5"
scp -q "$LOCAL_TB.md5" "$RIG:$TARBALL.md5"
scp -q "$REPO/tools/ar/r419_build_p74s.sh" "$RIG:/root/build/r419_build_p74s.sh"
scp -q "$REPO/tools/ar/r419_probe_p74s.sh" "$RIG:/root/build/r419_probe_p74s.sh"

R=$(ssh "$RIG" "md5sum $TARBALL | cut -d' ' -f1" < /dev/null)
[ "$R" = "$TMD5" ] \
  || { echo "R419_SHIP_MD5_MISMATCH p74s_delta_r419.tar rig=$R local=$TMD5"; exit 1; }
echo "R419_SHIP_MD5_OK p74s_delta_r419.tar $TMD5"
R=$(ssh "$RIG" "cat $TARBALL.md5" < /dev/null)
[ "$R" = "$TMD5  p74s_delta_r419.tar" ] \
  || { echo "R419_SHIP_MD5_MISMATCH sidecar rig='$R' local='$TMD5  p74s_delta_r419.tar'"; exit 1; }
L=$(md5sum "$REPO/tools/ar/r419_build_p74s.sh" | cut -d' ' -f1)
R=$(ssh "$RIG" "md5sum /root/build/r419_build_p74s.sh | cut -d' ' -f1" < /dev/null)
[ "$L" = "$R" ] \
  || { echo "R419_SHIP_MD5_MISMATCH r419_build_p74s.sh rig=$R local=$L"; exit 1; }
echo "R419_BUILD_MD5 $L (the rig-side build runner)"
P=$(md5sum "$REPO/tools/ar/r419_probe_p74s.sh" | cut -d' ' -f1)
R=$(ssh "$RIG" "md5sum /root/build/r419_probe_p74s.sh | cut -d' ' -f1" < /dev/null)
[ "$P" = "$R" ] \
  || { echo "R419_SHIP_MD5_MISMATCH r419_probe_p74s.sh rig=$R local=$P"; exit 1; }
echo "R419_PROBE_MD5 $P (the rig-side pre-build probe runner)"
'''
    t += BL(
        'echo "R419_SERVE_MD5 $SERVE_MD5 (the r386 serve build -- UNCHANGED this rung)"',
        'echo "R419_AD_MD5 $NEW_AD_MD5 (the kit adapter at the content pin -- the p74r bytes, UNCHANGED)"',
        'echo "R419_DE_MD5 $NEW_DE_MD5 (the r418 kit detector at the content pin)"',
        'echo "R419_TS_MD5 $NEW_TS_MD5 (the r418 kit shadow at the content pin)"',
        'echo "R419_SHIPPED $DST (2 files, tar md5 $TMD5)"',
        'echo "R419_NEXT: the PRE-BUILD PROBE in a SEPARATE ssh call:"',
        'echo "  ssh rig: nohup setsid bash /root/build/r419_probe_p74s.sh \\\\"',
        'echo "    > /root/build/p74s_r419_probe.log 2>&1 &"',
        J('echo "  (poll for R419_PROBE_OK; the probe runs the byte-identical',
          ' assert on the p74r base + the read-only overlay: --network none,',
          ' no GPU, no engine boot)"'),
        J('echo "  then the BUILD in a SEPARATE ssh call: nohup setsid bash',
          ' /root/build/r419_build_p74s.sh > /root/build/p74s_r419_build.log',
          ' 2>&1 & (poll for R419_DONE)"'),
        J('echo "  then the r420 qwen4 re-leg on THIS image (a separate leg:',
          ' the regenerated FM overlay -- the new detector pin, the readback',
          ' through the REGISTERED view -- + the derived runner: the churn',
          ' cell, the score-level identity contract, the MTP acceptance',
          ' discriminator, the EXTHR pattern fix, the UNREGISTERED-fallback',
          ' ABSENCE gate), then the frozen-snapshot compare, then the',
          ' per-lane LMC matrix (the MX menu), then the dense qwen3.8',
          ' churn-cell load proof, then the NEW gemma LMC leg."'),
        'echo "R419_DONE_SHIP"',
    )
    return t


# ---------------------------------------------------------------- the build
def build_tool(block, c, assert_text):
    m = c["md5"]
    build13 = blob_text(R419_SHA, R413_BUILD_REL)

    t = BL(
        "#!/bin/bash",
        "# r419_build_p74s.sh -- build the P7.7b r418-kit candidate image on the",
        "# rig: vllm-arc:v0.30.0-b70-p74s = the p74r image + the staged 2-file",
        "# lmcint kit overlay (the r418 detector + the r43 transfer shadow).",
        "# Derived from the as-run r413 build by tools/ar/r419_make_tool_pair.py",
        "# (every carried block extracted verbatim from the committed blob at",
        "# the content pin; every change a replace-once needle or an authored",
        "# block). The r419 delta vs the r413 build:",
        "#   - the base is p74r (built on 166e69b8 by r413 -- the lineage gates",
        "#     re-parented; NO p74o-era SHA variable: the lineage shifts up, the",
        "#     greatgrandparent becomes p74p)",
        "#   - the staged delta is TWO files (the detector + the shadow); the",
        "#     overlay.md5 parse is awk name-keyed (never line-ordered)",
        "#   - THE BASE-ERA PROOF (NEW): the base's installed detector +",
        "#     shadow are pinned at the PRE-r418 md5s with the convicted forms",
        "#     PRESENT -- the exact starting state the tenth-defect conviction",
        "#     names, proven BEFORE the overlay lands",
        "#   - THE PRE-BUILD PROBE GATE (NEW): this build REFUSES unless the",
        "#     byte-identical staged assert PASSED on the p74r base with THIS",
        "#     VERY tarball AND THIS VERY build runner (the probe runner's",
        "#     ok-marker carries both md5s and every ship deletes it; the",
        "#     r418 offline-proof pattern, made standing)",
        "#   - the in-image assert carries the r418 extensions (the 2-file",
        "#     BYTES law, the SEVEN inherited md5s, the FORMS_TS +",
        "#     GONE_FORMS_TS needle lists, the r418 ordering chains, the",
        "#     extended DETECTOR route proof, THE PUBLISH PROOF, THE SHADOW",
        "#     ROUTE PROOF, THE R418 HANDSHAKE -- all CPU-only, --network",
        "#     none-safe)",
        "#   - the tail adds: the installed-shadow md5 gate, the parent-",
        "#     lineage gate, the 3-file name-keyed awk set verify, and THE",
        "#     POST-BUILD INSTALLED-BYTES ASSERT RE-RUN (no cp: the image's",
        "#     OWN bytes must pass the same staged assert in a transient",
        "#     --network none container)",
        "# WORKING CANDIDATE, not a certificate (law 11). Run AFTER the",
        "# probe printed R419_PROBE_OK, in a SEPARATE ssh call:",
        "#   nohup setsid bash /root/build/r419_build_p74s.sh \\",
        "#     > /root/build/p74s_r419_build.log 2>&1 &",
    )
    t += BL(
        "set -euo pipefail",
        "R=/root/build",
        "CTX=$R/p74sctx_r419",
        "STAGE=$R/p74stage_r419",
        "IMG=" + IMG_TAG,
        "BASE=" + BASE_TAG,
        "FORK_SHA=" + R419_SHA,
        "P74R_SHA=" + P74R_SHA,
        "P74Q_SHA=" + P74Q_SHA,
        "P74P_SHA=" + P74P_SHA,
        "KITF_AD=" + KITF_AD,
        "KITF_DE=" + KITF_DE,
        "KITF_TS=" + KITF_TS,
        J("NEW_AD_MD5=", m["adapter_new"], "   # the kit adapter (UNCHANGED, the",
          " p74r bytes, ", blob_lines(R419_SHA, KITF_AD), " lines)"),
        J("NEW_DE_MD5=", m["detector_new"], "   # the r418 kit detector",
          " (0646e70, ", c["lines"]["detector_new"], " lines)"),
        J("NEW_TS_MD5=", m["shadow_new"], "   # the r418 kit shadow",
          " (0646e70, ", c["lines"]["shadow_new"], " lines)"),
        J("OLD_DE_MD5=", m["detector_old"], "   # the p74r-era kit detector",
          " (THE BASE-ERA PROOF pin)"),
        J("OLD_TS_MD5=", m["shadow_old"], "   # the p74r-era kit shadow",
          " (the convicted stride-blind bytes)"),
        "",
    )
    base_head = "# --- base image refuses: p74q built on the 5b724a4f content commit ---\n"
    base, _, _ = slice_once(
        build13, base_head,
        'echo "R413_STAGE_OK tarball md5-verified ($GOT_MD5)"\n',
        True, "the r413 build base block",
    )
    # the ordered re-parent recipe: every step an exact-count replace (the
    # step ORDER is load-bearing -- p74r_fork_sha must leave BEFORE the
    # p74q->p74r era shift re-creates it; the R413_ tag rename must land
    # BEFORE the R411->R413 built_by shift re-creates an R413_ token)
    base = replace_all(base, "p74r_fork_sha", "p74s_fork_sha", 2, "the old-image tag")
    base = replace_all(base, "P74R_TAG", "P74S_TAG", 1, "the unexpected-tag marker")
    base = replace_all(base, "p74r_delta_r413.tar", "p74s_delta_r419.tar", 4, "the tarball")
    base = replace_all(base, "r413_ship_p74r.sh", "r419_ship_p74s.sh", 1, "the ship tool")
    base = replace_all(base, "R413_", "R419_", 10, "the base-block markers")
    base = replace_once(base, "built_by=r411", "built_by=r413", "the base built_by")
    base = replace_once(base, "BASE_NOT_R411_BUILT", "BASE_NOT_R413_BUILT", "the built_by marker")
    base = replace_all(base, "p74q", "p74r", 6, "the base era")
    base = replace_all(base, "P74Q_SHA", "P74R_SHA", 1, "the base sha var")
    base = replace_all(base, "5b724a4f", "166e69b8", 1, "the base sha literal")
    base = replace_once(base, "(the r413 ship step)", "(the r419 ship step)", "the step comment")
    # the slice drops its own start marker -- the section header is
    # re-parented through the SAME two renames (era + content commit)
    t += base_head.replace("p74q", "p74r").replace("5b724a4f", "166e69b8") + base + "\n"
    t += r'''
# --- build context: extract the committed bytes + the md5 manifest ---
rm -rf "$CTX"
mkdir -p "$CTX"
tar -xf "$STAGE/p74s_delta_r419.tar" -C "$CTX"
[ -f "$CTX/$KITF_DE" ] \
  || { echo "R419_EXTRACT_MISSING $KITF_DE"; exit 1; }
[ -f "$CTX/$KITF_TS" ] \
  || { echo "R419_EXTRACT_MISSING $KITF_TS"; exit 1; }
NCTX=$(find "$CTX/vllm_gaudi" -type f | wc -l)
[ "$NCTX" = "2" ] \
  || { echo "R419_EXTRACT_UNEXPECTED ($NCTX files -- the overlay is 2 files)"; exit 1; }
( cd "$CTX" && md5sum "$KITF_DE" "$KITF_TS" ) > "$CTX/overlay.md5"
[ "$(wc -l < "$CTX/overlay.md5")" = "2" ] \
  || { echo "R419_OVERLAY_MANIFEST_LEN ($(wc -l < "$CTX/overlay.md5")) != 2"; exit 1; }
STAGE_DE_MD5=$(awk -v p="$KITF_DE" '$2 == p {print $1}' "$CTX/overlay.md5")
STAGE_TS_MD5=$(awk -v p="$KITF_TS" '$2 == p {print $1}' "$CTX/overlay.md5")
[ "$STAGE_DE_MD5" = "$NEW_DE_MD5" ] \
  || { echo "R419_STAGE_DE_MD5_WRONG (extracted $STAGE_DE_MD5 != the r418 detector" \
         "$NEW_DE_MD5 -- the tarball is not the 0646e70 bytes)"; exit 1; }
[ "$STAGE_TS_MD5" = "$NEW_TS_MD5" ] \
  || { echo "R419_STAGE_TS_MD5_WRONG (extracted $STAGE_TS_MD5 != the r418 shadow" \
         "$NEW_TS_MD5 -- the tarball is not the 0646e70 bytes)"; exit 1; }
# the 2-file overlay means the ADAPTER + the other 5 kit files arrive from
# the BASE image: the ship's delta gate proved them byte-identical p74r ->
# pin, and THIS gate pins the base's installed adapter bytes at the kit
# md5 BEFORE any needle reads them (the in-image 7-md5 assert re-proves
# the whole inherited set after the build)
docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'cat /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py' \
  > "$CTX/base_adapter.py"
BASE_AD_MD5=$(md5sum "$CTX/base_adapter.py" | cut -d' ' -f1)
[ "$BASE_AD_MD5" = "$NEW_AD_MD5" ] \
  || { echo "R419_BASE_ADAPTER_MD5_WRONG ($BASE_AD_MD5 != $NEW_AD_MD5 -- the" \
         "p74r base's adapter is not the kit bytes)"; exit 1; }
'''
    t += BL(
        "# --- THE BASE-ERA PROOF: the base's installed detector + shadow ARE",
        "# --- the pre-r418 bytes the tenth-defect conviction names -- the",
        "# --- exact starting state the probe's rehearsal + the overlay's",
        "# --- delta assume (the two greps are the SAME forms the needle set",
        "# --- proves GONE in the overlay: derivation-proven needles)",
        r'''docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'cat /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py' \
  > "$CTX/base_detector.py"
BASE_DE_MD5=$(md5sum "$CTX/base_detector.py" | cut -d' ' -f1)
[ "$BASE_DE_MD5" = "$OLD_DE_MD5" ] \
  || { echo "R419_BASE_ERA_MISMATCH (the p74r base's installed detector" \
         "$BASE_DE_MD5 != the pre-r418 kit $OLD_DE_MD5 -- the era assumption" \
         "broke)"; exit 1; }''',
        r'''docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'cat /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py' \
  > "$CTX/base_shadow.py"
BASE_TS_MD5=$(md5sum "$CTX/base_shadow.py" | cut -d' ' -f1)
[ "$BASE_TS_MD5" = "$OLD_TS_MD5" ] \
  || { echo "R419_BASE_ERA_MISMATCH (the p74r base's installed shadow" \
         "$BASE_TS_MD5 != the pre-r418 kit $OLD_TS_MD5 -- the era assumption" \
         "broke)"; exit 1; }''',
        J('NG=$(grep -cF -- "', REWAP_GONE, '" "$CTX/base_detector.py" || true)'),
        '[ "$NG" = "1" ] \\',
        J('  || { echo "R419_BASE_ERA_MISMATCH (the base detector\'s pre-rewrap',
          ' r412 note head count=$NG != 1)"; exit 1; }'),
        J('NG=$(grep -cF -- "', TS_GONE, '" "$CTX/base_shadow.py" || true)'),
        '[ "$NG" = "1" ] \\',
        J('  || { echo "R419_BASE_ERA_MISMATCH (the base shadow\'s convicted',
          ' stride-blind from-ptr line count=$NG != 1)"; exit 1; }'),
        J('echo "R419_BASE_ERA_OK (the p74r base holds the pre-r418 kit: the',
          ' detector $OLD_DE_MD5 with the pre-rewrap note + the shadow',
          ' $OLD_TS_MD5 with the convicted from-ptr line -- the overlay is',
          ' exactly the r418 delta)"'),
        "",
        "# --- THE PRE-BUILD PROBE GATE (NEW at r419): the byte-identical",
        "# --- FULL assert must have PASSED on the p74r base with THIS VERY",
        "# --- tarball AND THIS VERY build runner (the probe runner binds",
        "# --- the staged overlay read-only into a transient --network none",
        "# --- container on the base + runs the assert text this file",
        "# --- embeds, md5-pinned to the generator's bytes; its ok-marker",
        "# --- carries the tarball md5 + the build-runner md5, and every",
        "# --- ship deletes it -- a re-generated assert can never ride an",
        "# --- earlier probe's pass)",
        '[ -f "$STAGE/p74s_probe_ok" ] \\',
        J('  || { echo "R419_NO_PROBE (run the PRE-BUILD probe first:',
          ' nohup setsid bash /root/build/r419_probe_p74s.sh >',
          ' /root/build/p74s_r419_probe.log 2>&1 &)"; exit 1; }'),
        'PM=$(cat "$STAGE/p74s_probe_ok")',
        'SELF_MD5=$(md5sum "$0" | cut -d\' \' -f1)',
        '[ "$PM" = "$GOT_MD5 $SELF_MD5" ] \\',
        J('  || { echo "R419_PROBE_STALE (the probe passed for [$PM]; this',
          ' build is tarball $GOT_MD5 + runner $SELF_MD5 -- re-run the',
          ' probe)"; exit 1; }'),
        J('echo "R419_PROBE_GATE_OK (the pre-build probe passed for THIS',
          ' tarball md5 $GOT_MD5 + THIS build runner md5 $SELF_MD5)"'),
        "",
    )
    preflight, _, _ = slice_once(
        build13,
        "# the converged-repair FORM preflight on the EXTRACTED bytes (the same\n",
        "needA() {  # needA <count> <form> <label>\n",
        False, "the r413 build staged-form comment",
    )
    # slice_once drops its own start marker: the comment's header line
    # rides again (the slice's own start marker)
    t += ("# the converged-repair FORM preflight on the EXTRACTED bytes"
          " (the same\n") + preflight
    sdef_a = "needA() {  # needA <count> <form> <label>\n"
    sdef_d = "needD() {  # needD <count> <form> <label>\n"
    sdef_ga = "GONEA() {  # GONEA <form> <label>\n"
    sdef_gd = "GONED() {  # GONED <form> <label>\n"
    sfuncs_a, _, s_after_a = slice_once(
        build13, sdef_a, sdef_ga, False,
        "the r413 build staged forms (needA + needD)",
    )
    sfuncs_b, _, _ = slice_once(
        s_after_a, sdef_ga, "# r389 anchors (inherited from p74j)\n", False,
        "the r413 build staged forms (GONEA + GONED)",
    )
    sfuncs_a = sdef_a + replace_all(
        sfuncs_a, "R413_STAGED_KIT_FORM_WRONG", "R419_STAGED_KIT_FORM_WRONG",
        2, "the staged need fns")
    sfuncs_b = sdef_ga + replace_all(
        sfuncs_b, "R413_STAGED_KIT_FORM_WRONG", "R419_STAGED_KIT_FORM_WRONG",
        2, "the staged gone fns")
    # needS + GONES derived from the STANDALONE needD/GONED BODIES + an
    # authored def line (the ship pair's def-line law; the staged
    # refusal message is shared by all functions, so only the grep
    # source changes)
    sneedd_fn, _, _ = slice_once(
        build13, sdef_d, sdef_ga, False, "the r413 build staged needD body")
    sgoned_fn, _, _ = slice_once(
        s_after_a, sdef_gd, "# r389 anchors (inherited from p74j)\n", False,
        "the r413 build staged GONED body",
    )
    sneedd_fn = replace_all(sneedd_fn, "R413_STAGED_KIT_FORM_WRONG", "R419_STAGED_KIT_FORM_WRONG",
                            1, "the staged needS marker")
    sgoned_fn = replace_all(sgoned_fn, "R413_STAGED_KIT_FORM_WRONG", "R419_STAGED_KIT_FORM_WRONG",
                            1, "the staged GONES marker")
    if "needD" in sneedd_fn or "GONED" in sgoned_fn:
        fail("a staged needle-fn body carries its own name -- the def-line law broke")
    sneeds_fn = ("needS() {  # needS <count> <form> <label>\n"
                 + replace_once(sneedd_fn, '"$CTX/$KITF_DE"', '"$CTX/$KITF_TS"',
                                "needS source"))
    sgones_fn = ("GONES() {  # GONES <form> <label>\n"
                 + replace_once(sgoned_fn, '"$CTX/$KITF_DE"', '"$CTX/$KITF_TS"',
                                "GONES source"))
    t += sfuncs_a + sneeds_fn + sfuncs_b + sgones_fn
    t += (block if block.endswith("\n") else block + "\n") + "\n"
    t += BL(
        J('echo "R419_CONTEXT_OK (2 files extracted: the detector md5',
          ' $STAGE_DE_MD5 + the shadow md5 $STAGE_TS_MD5, both = the r418',
          ' kit; the base adapter extracted + pinned at the kit md5',
          ' $NEW_AD_MD5; THE BASE-ERA PROOF green -- the base holds the',
          ' pre-r418 bytes; THE PRE-BUILD PROBE GATE green -- this',
          ' tarball\'s assert passed on the base; the ', c["pins"],
          ' forms at expected counts -- ', c["positive"], ' positive [',
          c["needA"], ' adapter incl. the fall-through count law + ',
          c["needD_carried"] + c["needD_new"], ' detector: ', c["needD_carried"],
          ' carried + ', c["needD_new"], ' NEW r418 + ',
          c["needS_carried"] + c["needS_new"], ' shadow: ', c["needS_carried"],
          ' carried r43 + ', c["needS_new"], ' NEW r418], the ', c["gone"],
          ' stale forms GONE [', c["GONEA"], ' carried adapter + ',
          c["GONED_carried"] + c["GONED_new"], ' detector: ',
          c["GONED_carried"], ' carried + ', c["GONED_new"],
          ' NEW p74r-era + ', c["GONES"],
          ' shadow: the convicted from-ptr line])"'),
        "",
    )
    t += "# --- the in-image assert (staged as a FILE: no docker-arg escaping) ---\n"
    t += FENCE_OPEN + assert_text + FENCE_CLOSE + "\n"
    dmid, _, _ = slice_once(
        build13,
        'cat > "$CTX/Dockerfile" <<DOCKERFILE_EOF\n',
        "\nDOCKERFILE_EOF\n",
        True, "the r413 Dockerfile heredoc",
    )
    _, dbefore, _ = slice_once(
        dmid,
        "# Dockerfile.p74r (r413) -- the P7.7b R412-KIT CANDIDATE: p74q + the\n",
        "FROM vllm-arc:v0.30.0-b70-p74q\n",
        False, "the r413 Dockerfile narrative",
    )
    # the narrative is RE-AUTHORED (the r418 story; the SPDX line stays)
    narr_after = dmid[dmid.index("FROM vllm-arc:v0.30.0-b70-p74q\n"):]
    dmid = dbefore + BL(
        "# Dockerfile.p74s (r419) -- the P7.7b R418-KIT CANDIDATE: p74r + the",
        "# 2-file lmcint kit overlay (the detector + the r43 transfer",
        "# shadow) of the 0646e706 content commit (PR #405, the r418",
        "# tenth-defect fix): the stock XPU connector (xpu_connectors.py:130)",
        "# hands the transfer a uint64 POINTER TENSOR -- the live form is",
        "# always ptrs -- and the OLD shadow rebuilt each layer through",
        "# _tensor_from_ptr, the C-contiguous stride product over a BLNHC",
        "# pool whose true page pitch is 11.6875x the e01 pitch: every",
        "# stored and loaded row a foreign row, self-consistent through the",
        "# same view (the served pass-2 salad, zero draft acceptance).",
        "# THE FIX: the detector publishes the certified page views",
        "# (NB, BS, 2, HS) keyed by data pointer into a per-process registry",
        "# on lmcache_native; the shadow's ptrs branch consumes them",
        "# shape-guarded (ValueError on a geometry disagreement --",
        "# fail-loud) with a LOUD once-only C-contiguous fallback for",
        "# unregistered pointers; the dense lanes stay behavior-preserving",
        "# (a per-layer-contiguous pool: the e01 pitch IS the true pitch).",
        "# Convicted in bytes OFFLINE on the p74r image's own environment",
        "# (tools/ar/r418_ptrsproof.py, 43/43). Kit: the detector 155 ->",
        J("# 220 lines (md5 ", m["detector_old"][:8], " -> ", m["detector_new"][:8],
          "); the shadow 130 -> 191 lines (md5 ", m["shadow_old"][:8],
          " -> ", m["shadow_new"][:8], "); the adapter byte-unchanged (md5",
          " ", m["adapter_new"][:8], ")."),
        "# In-image asserts: the 2-file overlay installed byte-identical;",
        "# the 7 inherited kit md5s; the 312 forms at expected counts +",
        "# the 26 stale forms PROVEN GONE (the stale-image refusal); the",
        "# AST census + the r398/r400/r402/r405/r407/r410/r412/r418",
        "# ordering laws; py_compile over the whole kit; the import smoke +",
        "# the registration/adapter chain + the r372 resolver + THE",
        "# ITEMSIZE PROBE + THE DETECTOR ROUTE PROOF (extended with the",
        "# publish forms) + THE PUBLISH PROOF + THE SHADOW ROUTE PROOF +",
        "# THE R418 HANDSHAKE (CPU-only: the real adapter branch -> the",
        "# real stock register path -> the installed shadow, registered",
        "# D2H/H2D byte-true, the blind negative control, the fail-loud",
        "# geometry guard).",
        "# Serve vehicle UNCHANGED (the r386 build c02fa7a2). WORKING",
        "# CANDIDATE -- NOT a certificate (law 11).",
    ) + narr_after
    dmid = replace_once(dmid, "FROM vllm-arc:v0.30.0-b70-p74q", "FROM " + BASE_TAG,
                        "the r419 base image")
    dmid = replace_all(dmid, "p74rst", "p74sst", 5, "the staging dir")
    dmid = replace_all(dmid, "p74r_image_assert.py", "p74s_image_assert.py", 2,
                       "the staged assert name")
    det_cp = r'''    cp /tmp/p74sst/vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py \\
       \$SP/vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py; \\
'''
    dmid = replace_once(
        dmid, det_cp,
        det_cp + r'''    cp /tmp/p74sst/vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py \\
       \$SP/vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py; \\
''',
        "the shadow cp insert")
    _, mecho_before, mecho_after = slice_once(
        dmid,
        '      echo "p74r=P7.7b R412-KIT CANDIDATE -- p74q + the',
        r'      echo "p74r_fork_sha=\${FORK_SHA}"; \\' + "\n",
        False, "the r413 manifest echo",
    )
    mecho = J('      echo "p74s=P7.7b R418-KIT CANDIDATE -- p74r + the 2-file',
              ' lmcint kit overlay (the detector + the r43 transfer shadow)',
              ' of the ${FORK_SHA} content commit (PR #405, the r418',
              ' tenth-defect fix): the stock XPU connector',
              ' (xpu_connectors.py:130) hands the transfer a uint64 pointer',
              ' tensor (the live form is always ptrs) and the OLD shadow',
              ' rebuilt each layer through _tensor_from_ptr, the',
              ' C-contiguous stride product over a BLNHC pool whose true',
              ' page pitch is 11.6875x the e01 pitch -- every stored and',
              ' loaded row a foreign row, self-consistent through the same',
              ' view (the served pass-2 salad, zero draft acceptance); the',
              ' fix: the detector publishes the certified page views',
              ' (NB, BS, 2, HS) keyed by data pointer into a per-process',
              ' registry on lmcache_native, the shadow\'s ptrs branch',
              ' consumes them shape-guarded (fail-loud) with a loud',
              ' once-only C-contiguous fallback for unregistered pointers,',
              ' the dense lanes behavior-preserving; convicted in bytes',
              ' offline on the p74r image\'s own environment',
              ' (tools/ar/r418_ptrsproof.py, 43/43); kit: the detector 155',
              ' -> 220 lines (md5 ', m["detector_old"][:8], ' -> ',
              m["detector_new"][:8], '), the shadow 130 -> 191 lines (md5',
              ' ', m["shadow_old"][:8], ' -> ', m["shadow_new"][:8],
              '), the adapter byte-unchanged (md5 ',
              m["adapter_new"][:8], '). In-image asserts: the 2-file',
              ' overlay installed byte-identical; the 7 inherited kit',
              ' md5s; the 312 forms at expected counts + the 26 stale',
              ' forms PROVEN GONE; the AST census + the',
              ' r398/r400/r402/r405/r407/r410/r412/r418 ordering laws;',
              ' py_compile over the whole kit; the import smoke + the',
              ' registration/adapter chain + the r372 resolver + the',
              ' itemsize probe + the extended DETECTOR ROUTE PROOF + THE',
              ' PUBLISH PROOF + THE SHADOW ROUTE PROOF + THE R418',
              ' HANDSHAKE. Serve vehicle UNCHANGED (the r386 build',
              ' c02fa7a2). WORKING CANDIDATE -- NOT a certificate (law',
              ' 11)."; ', r'\\', "\n")
    dmid = mecho_before + mecho + mecho_after
    # the Dockerfile heredoc bytes carry TWO backslashes at every line
    # end (the unquoted-heredoc law): raw literals, the newline explicit
    for old, new, tag in (
        (r'      echo "p74r_fork_sha=\${FORK_SHA}"; \\' + "\n",
         r'      echo "p74s_fork_sha=\${FORK_SHA}"; \\' + "\n", "the fork_sha lineage"),
        (r'      echo "p74r_built=\${BUILT}"; \\' + "\n",
         r'      echo "p74s_built=\${BUILT}"; \\' + "\n", "the built lineage"),
        (r'      echo "p74r_built_by=r413"; \\' + "\n",
         r'      echo "p74s_built_by=r419"; \\' + "\n", "the built_by lineage"),
        (r'      echo "p74r_parent=p74q_fork_sha=$P74Q_SHA"; \\' + "\n",
         r'      echo "p74s_parent=p74r_fork_sha=$P74R_SHA"; \\' + "\n",
         "the parent lineage"),
        (r'      echo "p74r_grandparent=p74p_fork_sha=$P74P_SHA"; \\' + "\n",
         r'      echo "p74s_grandparent=p74q_fork_sha=$P74Q_SHA"; \\' + "\n",
         "the grandparent lineage"),
        (r'      echo "p74r_greatgrandparent=p74o_fork_sha=$P74O_SHA"; \\' + "\n",
         r'      echo "p74s_greatgrandparent=p74p_fork_sha=$P74P_SHA"; \\' + "\n",
         "the greatgrand lineage"),
    ):
        dmid = replace_once(dmid, old, new, tag)
    # the manifest tail -8 stays CARRIED (the six-generation convention:
    # the Dockerfile prints tail -8, the tool's own print tail -7)
    dmid = replace_all(dmid, "IMAGE_MANIFEST.p74r", "IMAGE_MANIFEST.p74s", 2,
                       "the manifest file")
    t += 'cat > "$CTX/Dockerfile" <<DOCKERFILE_EOF\n' + dmid + "\n"
    tail13, _, _ = slice_once(
        build13,
        "BUILT=$(date -u +%Y-%m-%dT%H:%M:%SZ)\n",
        '  || { echo "R413_INSTALLED_DE_MD5_MISMATCH (want $NEW_DE_MD5)"; exit 1; }\n',
        True, "the r413 build tail",
    )
    # slice_once drops its own start marker: the BUILT stamp is the
    # tail's first line, re-emitted here (dropped on the first rig run:
    # "BUILT: unbound variable" killed the build at its banner, before
    # docker build ever ran -- the shell-name gate replays exactly this
    # drop at every generation)
    tail13 = "BUILT=$(date -u +%Y-%m-%dT%H:%M:%SZ)\n" + tail13
    tail13 = replace_once(tail13, "=== [r413] building", "=== [r419] building", "the build banner")
    tail13 = replace_all(tail13, "R413_", "R419_", 4, "the tail markers")
    tail13 = replace_once(tail13, "P74R_BUILT", "P74S_BUILT", "the built marker")
    tail13 = replace_once(tail13, "p74r_fork_sha", "p74s_fork_sha", "the manifest gate")
    t += tail13 + "\n"
    t += r'''docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py' \
  | grep -q "$NEW_TS_MD5" \
  || { echo "R419_INSTALLED_TS_MD5_MISMATCH (want $NEW_TS_MD5)"; exit 1; }
# the manifest lineage: the parent's fork_sha must be readable in the
# built manifest (the tail -7 print shows the p74s block; this gate
# proves the parent line landed with it)
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'cat /etc/vllm-arc/IMAGE_MANIFEST' | grep -q "^p74s_parent=p74r_fork_sha=$P74R_SHA\$" \
  || { echo "R419_MANIFEST_PARENT_MISMATCH (want p74s_parent=p74r_fork_sha=$P74R_SHA)"; exit 1; }
# the installed kit proven as a SET, name-keyed (no line-order
# dependence; a missing file fails HERE, not silently)
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  "cd /opt/venv/lib/python3.12/site-packages && md5sum $KITF_AD $KITF_DE $KITF_TS" \
  > "$CTX/installed_kit.md5"
awk -v ad="$NEW_AD_MD5" -v de="$NEW_DE_MD5" -v ts="$NEW_TS_MD5" '
  $2 == "vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py" { got["ad"]=1; if ($1 != ad) bad=" adapter=" $1 bad }
  $2 == "vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py" { got["de"]=1; if ($1 != de) bad=" detector=" $1 bad }
  $2 == "vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py" { got["ts"]=1; if ($1 != ts) bad=" shadow=" $1 bad }
  END { if (bad != "" || got["ad"] != 1 || got["de"] != 1 ||
            got["ts"] != 1) { print "R419_INSTALLED_KIT_MISMATCH" bad; exit 1 } }
' "$CTX/installed_kit.md5" \
  || { echo "R419_INSTALLED_KIT_SET_MISMATCH (the name-keyed 3-file verify failed)"; exit 1; }
echo "R419_INSTALLED_KIT_OK (the 3 kit files installed at the expected md5s, name-keyed)"
# THE POST-BUILD INSTALLED-BYTES ASSERT RE-RUN: the same staged assert
# text, this time against the BUILT image's OWN installed bytes in a
# transient --network none container -- NO cp (a pure verification: the
# in-build assert ran after the RUN's cp; this re-run proves the cp
# STUCK, i.e. the image layer itself holds the overlay bytes; the CTX
# dir mounts read-only, the assert only ever reads it)
docker run --rm --network none \
  -v "$CTX:/tmp/p74sst:ro" \
  --entrypoint /bin/bash "$IMG" -c \
  'export LD_LIBRARY_PATH=/opt/venv/lib:/opt/venv/lib/python3.12/site-packages/torch/lib; \
   /opt/venv/bin/python /tmp/p74sst/p74s_image_assert.py' \
  || { echo "R419_INSTALLED_ASSERT_FAILED (the built image's own bytes failed the staged assert)"; exit 1; }
echo "R419_INSTALLED_ASSERT_OK (the staged assert re-proven against the BUILT" \
     "image's own installed bytes: the 2 overlay + the 7 inherited + the 312" \
     "forms + the routes + the handshake, --network none)"
'''
    t += BL(
        J('echo "R419_IMAGE_OK $IMG p74s_fork_sha=$FORK_SHA (the kit verified',
          ' installed as a SET: the inherited adapter md5 $NEW_AD_MD5',
          ' [byte-identical to the p74r bytes] + the overlay detector md5',
          ' $NEW_DE_MD5 + the overlay shadow md5 $NEW_TS_MD5 [both = the',
          ' r418 tenth-defect fix], name-keyed; the parent lineage',
          ' $P74R_SHA present; the POST-BUILD assert re-run green on the',
          ' image\'s OWN bytes -- the 312 forms at expected counts, the 26',
          ' stale forms GONE, the 7 inherited kit files byte-identical,',
          ' the r398/r400/r402/r405/r407/r410/r412/r418 ordering laws +',
          ' the itemsize probe + the extended DETECTOR ROUTE PROOF + THE',
          ' PUBLISH PROOF + THE SHADOW ROUTE PROOF + THE R418 HANDSHAKE',
          ' green)"'),
        J('echo "R419_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) -- P7.7b r418-kit',
          ' candidate cut; NEXT: the r420 qwen4 re-leg on THIS image (a',
          ' separate leg -- the regenerated FM overlay [the new detector',
          ' pin, the FM readback through the REGISTERED view] + the',
          ' derived runner: the churn cell, the score-level identity',
          ' contract, the MTP acceptance discriminator, the EXTHR',
          ' pattern fix [grep -v \\"External prefix cache hit rate:',
          ' 0.0%\\"], the UNREGISTERED-fallback ABSENCE gate -- the live',
          ' XPU proof of strided advanced indexing + the verdict on the',
          ' three r418 hypotheses), then the frozen-snapshot compare,',
          ' then the per-lane LMC matrix (the MX menu), then the dense',
          ' qwen3.8 churn-cell load proof, then the NEW gemma LMC leg,',
          ' then the multimodal + compile-lane rungs, P7.8 the faces',
          ' battery (the pre-upgrade baseline), P8 the v0.33.0 base',
          ' upgrade, P7.8b the professionalization sweep, P7.9 cert (the',
          ' WIDENED all-models precondition), P7.10 the docs-currency',
          ' final phase (the LAST phase)"'),
    )
    return t


# ------------------------------------------------------------ the assert
def assert_content(c):
    build13 = blob_text(R419_SHA, R413_BUILD_REL)
    fence_r = 'cat > "$CTX/p74r_image_assert.py" <<\'ASSERT_EOF\'\n'
    a0 = build13.index(fence_r) + len(fence_r)
    a1 = build13.index("\nASSERT_EOF\n", a0)
    t = build13[a0:a1]
    if "ASSERT_EOF" in t:
        fail("the r413 assert text carries an ASSERT_EOF byte")

    # A1: the docstring re-authored (the r418 story, 2-file overlay,
    # the SEVEN inherited md5s, the r418 order laws, the publish +
    # shadow + handshake proofs)
    _, ds_before, ds_after = slice_once(
        t,
        '"""p74r_image_assert.py -- the r413 P7.7b r412-kit candidate in-image\n',
        'CPU-only (no device dependency)."""',
        True, "the r413 assert docstring",
    )
    ds_new = "\n".join((
        '"""p74s_image_assert.py -- the r419 P7.7b r418-kit candidate in-image',
        "proof. Runs INSIDE the image build (byte-staged, not arg-templated).",
        "Proves against the image's OWN INSTALLED bytes: the 2-file kit overlay",
        "(the r418 detector + the r43 transfer shadow) installed byte-identical",
        "to the staged committed bytes; the SEVEN inherited kit md5s (the",
        "adapter -- byte-identical to the p74r bytes, proven by the ship's",
        "delta gate -- + the r387-proven 6; the shadow is an overlay file now,",
        "its installed md5 proven by the byte law); the converged-repair forms",
        "live (r389 walk + r390 third class + r393 itemsize + r396",
        "per-attention-group + r398 the mamba pool-view fix + r400 the",
        "block-outermost stride-law fix + r402 the per-layer seed-sizing fix +",
        "r405 the load-path byte-view fix + r407 the load-side",
        "seed-expectation fix + the r410 FA2-pool view + fail-loud refusal +",
        "detector pair-row guard + the r412 ninth-defect detector fix + THE",
        "r418 TENTH-DEFECT FIX: the detector publishes the certified page",
        "views keyed by data pointer + the shadow's ptrs branch consumes",
        "them) with the 26 stale forms PROVEN GONE (the stale-image",
        "refusal: 16 carried adapter + 9 detector [4 p74p-era + 3 p74q-era",
        "+ 2 NEW p74r-era] + 1 shadow [the convicted stride-blind from-ptr",
        "line]); the AST structure census; the r398 + r400 + r402 + r405 +",
        "r407 + r410 ORDERING LAWS (carried) + THE r412 DETECTOR ORDERING",
        "LAW (carried) + THE r418 DETECTOR + SHADOW ORDERING LAWS (the",
        "tenth-defect comment before the registry attr before the getter",
        "before the publish def before the registry write before the publish",
        "comment before the announce; the shadow's tenth-defect comment",
        "before its registry attr before its getter before the page-view def",
        "before the fallback announce before the refusal before the",
        "consumption); py_compile clean over the whole kit; the import",
        "smoke (the kit module imports through the ENGINE path, the new",
        "symbols live) + the inherited registration/adapter chain + THE",
        "DETECTOR ROUTE PROOF (extended with the r418 publish forms) + THE",
        "PUBLISH PROOF (the shared registry on lmcache_native + the",
        "reshape-refusal class + the single-install law) + THE SHADOW ROUTE",
        "PROOF (the registered-view consumption live, the convicted from-ptr",
        "line GONE) + THE R418 HANDSHAKE (the r410 register geometry at",
        "scaled size: the REAL stock register path [the r412 recovery",
        "inside] -> the INSTALLED detector publishing -> the INSTALLED",
        "shadow's ptrs branch, the registered D2H/H2D byte-true vs the",
        "engine's own addressing law, the stride-blind negative control",
        "convicted, the geometry guard fail-loud) + the r372 idx-dtype",
        "resolver + THE ITEMSIZE PROBE. CPU-only (no device dependency;",
        '--network none safe)."""',
    ))
    t = ds_before + ds_new + ds_after

    # A2: the staging dir
    t = replace_once(t, 'ST = pathlib.Path("/tmp/p74rst")',
                     'ST = pathlib.Path("/tmp/p74sst")', "the ST dir")

    # A3: the byte law goes 2-file
    t = replace_once(t, "# 1) the byte law: the staged file installed byte-identical (1 file)",
                     "# 1) the byte law: the staged files installed byte-identical (2 files)",
                     "the §1 comment")
    t = replace_once(t, 'assert len(man) == 1, "manifest files {} != 1".format(len(man))',
                     'assert len(man) == 2, "manifest files {} != 2".format(len(man))',
                     "the §1 manifest count")
    _, p1_before, p1_after = slice_once(
        t, 'print("P74R_BYTES_OK 1 file installed byte-identical (the r412"\n',
        '          hashlib.md5((SP / "vllm_gaudi/xpu/patches/lmcint/'
        'lmc_kvfmt_detector.py").read_bytes()).hexdigest()))\n',
        True, "the §1 print",
    )
    p1_new = J(
        'print("P74S_BYTES_OK 2 files installed byte-identical (the r418"\n',
        '      " detector md5 {} + the r43 shadow md5 {})".format(\n',
        '          hashlib.md5((SP / "vllm_gaudi/xpu/patches/lmcint/'
        'lmc_kvfmt_detector.py").read_bytes()).hexdigest(),\n',
        '          hashlib.md5((SP / "vllm_gaudi/xpu/patches/lmcint/'
        'lmc_twohs_transfer.py").read_bytes()).hexdigest()))\n',
    )
    t = p1_before + p1_new + p1_after

    # A4: the inherited list loses the shadow row (an overlay file now);
    #    EIGHT -> SEVEN
    t = replace_once(
        t,
        "# 2) the EIGHT inherited kit md5s (the adapter -- byte-identical\n"
        "#    to the p74q bytes, proven by the ship's delta gate -- + the\n"
        "#    r387-proven 7; a corrupted base refuses here)",
        "# 2) the SEVEN inherited kit md5s (the adapter -- byte-identical\n"
        "#    to the p74r bytes, proven by the ship's delta gate -- + the\n"
        "#    r387-proven 6; the shadow is an overlay file now, its installed\n"
        "#    md5 proven by the byte law; a corrupted base refuses here)",
        "the §2 comment")
    t = replace_once(
        t,
        '    ("vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py",\n'
        '     "51c89c6374d3e47d1fa37e1a73f63f7d"),\n',
        "", "the shadow row removal")
    _, p2_before, p2_after = slice_once(
        t, 'print("P74R_INHERITED_OK the 8 inherited kit files byte-identical (the"\n',
        '      " 1 file)")\n', True, "the §2 print",
    )
    p2_new = (
        'print("P74S_INHERITED_OK the 7 inherited kit files byte-identical'
        ' (the"\n'
        '      " adapter == the p74r bytes + the r387-proven 6 -- the overlay'
        ' is"\n'
        '      " 2 files, the shadow\'s installed md5 proven by the byte law"\n'
        '      " above)")\n'
    )
    t = p2_before + p2_new + p2_after

    # A5: the shadow module joins the form reads
    t = replace_once(
        t, 'text2 = KQD.read_text(encoding="utf-8")\n',
        'text2 = KQD.read_text(encoding="utf-8")\n'
        'KTS = SP / "vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py"\n'
        'text3 = KTS.read_text(encoding="utf-8")\n',
        "the KTS + text3 read")

    # A6: the emitted detector lists splice over the r413 lists
    de_py = emitted("emitted_detector_python.txt")
    forms_de, gone_de = split_lists(de_py, "FORMS_DE", "GONE_FORMS_DE")
    de_rows = list_rows(forms_de, "FORMS_DE")
    if len(de_rows) != c["needD_carried"] + c["needD_new"]:
        fail("the emitted FORMS_DE rows {} != the census detector pins {}".format(
            len(de_rows), c["needD_carried"] + c["needD_new"]))
    if len(list_rows(gone_de, "GONE_FORMS_DE")) != c["GONED_carried"] + c["GONED_new"]:
        fail("the emitted GONE_FORMS_DE rows != the census stale detector pins")
    # splice_list (not slice_once): the FORMS_DE head is a substring of
    # the GONE_FORMS_DE head -- the newline anchor is the disambiguator
    t = splice_list(t, "FORMS_DE", forms_de)
    t = splice_list(t, "GONE_FORMS_DE", gone_de)

    # A7: the shadow lists + loops insert before the kit-form print;
    #     the loops derive from the DE loops (text3, shadow wording)
    ts_py = emitted("emitted_shadow_python.txt")
    forms_ts, gone_ts = split_lists(ts_py, "FORMS_TS", "GONE_FORMS_TS")
    if len(list_rows(forms_ts, "FORMS_TS")) != c["needS_carried"] + c["needS_new"]:
        fail("the emitted FORMS_TS rows != the census shadow pins")
    if len(list_rows(gone_ts, "GONE_FORMS_TS")) != c["GONES"]:
        fail("the emitted GONE_FORMS_TS rows != the census stale shadow pins")
    ts_loop1 = J(
        "for label, form, want in FORMS_TS:\n",
        "    got = text3.count(form)\n",
        '    assert got == want, "shadow form {} count {} != {}'
        ' ({!r})".format(label, got, want, form)\n',
    )
    ts_loop2 = J(
        "for label, form in GONE_FORMS_TS:\n",
        "    got = text3.count(form)\n",
        '    assert got == 0, ("STALE SHADOW FORM STILL PRESENT: {} count'
        ' {} --"\n',
        '                      " this image would re-fire the'
        ' tenth-defect"\n',
        '                      " stride-loss class (the from-ptr"\n',
        '                      " reconstruction)".format(label, got))\n',
    )
    _, kf_before, kf_after = slice_once(
        t, 'print("P74R_KIT_FORM_OK the converged set lives in the installed kit"\n',
        '      " 3 NEW p74q-era])")\n', True, "the r413 kit-form print")
    kf_new = J(
        forms_ts, ts_loop1, gone_ts, ts_loop2,
        'print("P74S_KIT_FORM_OK the converged set lives in the installed kit"\n',
        '      " (312 forms at expected counts: the r389 wrapper-first walk,'
        ' the"\n',
        '      " r390 third cache class, the r393 itemsize law, the r396"\n',
        '      " per-attention-group engines end-to-end, the r398 mamba"\n',
        '      " pool-view fix end-to-end, the r400 block-outermost'
        ' stride-law"\n',
        '      " fix end-to-end, the r402 per-layer seed-sizing fix'
        ' end-to-end,"\n',
        '      " the r405 load-path byte-view fix end-to-end, the r407'
        ' load-side"\n',
        '      " seed-expectation fix end-to-end, the r410 FA2-pool view +"\n',
        '      " fail-loud refusal + detector pair-row guard end-to-end +'
        ' the"\n',
        '      " r412 ninth-defect detector fix + THE r418 TENTH-DEFECT FIX"\n',
        '      " [the 201 adapter forms incl. the fall-through count law +'
        ' the"\n',
        '      " 47 detector forms: 31 carried [12 r410 + 18 r412 + the'
        ' registry\'s"\n',
        '      " shared-object import] + 16 NEW r418 + the 38 shadow forms:'
        ' 19"\n',
        '      " carried r43 + 19 NEW r418]; the 26 stale forms GONE --"\n',
        '      " 16 carried adapter [3 p74j-era + 3 p74k-era + 4 p74l-era +"\n',
        '      " 3 p74m-era + 2 p74n-era + 1 p74o-era] + 9 detector [4'
        ' p74p-era"\n',
        '      " carried + 3 p74q-era + 2 NEW p74r-era] + 1 shadow [the"\n',
        '      " convicted stride-blind from-ptr reconstruction])")\n',
    )
    t = kf_before + kf_new + kf_after

    # A9a: before3 (the shadow's text3 order law) joins before2
    t = replace_once(
        t,
        'def before2(a, b):\n'
        '    ia = text2.index(a)\n'
        '    ib = text2.index(b)\n'
        '    assert ia < ib, "detector order law broke: {!r} ({}) !< {!r}'
        ' ({})".format(\n'
        '        a, ia, b, ib)\n',
        'def before2(a, b):\n'
        '    ia = text2.index(a)\n'
        '    ib = text2.index(b)\n'
        '    assert ia < ib, "detector order law broke: {!r} ({}) !< {!r}'
        ' ({})".format(\n'
        '        a, ia, b, ib)\n\n'
        'def before3(a, b):\n'
        '    ia = text3.index(a)\n'
        '    ib = text3.index(b)\n'
        '    assert ia < ib, "shadow order law broke: {!r} ({}) !< {!r}'
        ' ({})".format(\n'
        '        a, ia, b, ib)\n',
        "the before3 def")

    # A9b: the r418 ordering laws land after the r412 detector chains
    r418_order = r'''# 4h) THE r418 ORDERING LAWS (the tenth-defect fix, BOTH kit halves --
#     text-offset level, the COMPLETE chain: every r418 form in its
#     committed source order, each link anchored on its neighbour -- a
#     reorder that keeps every form but breaks a link refuses the build)
# the detector half: the import -> the tenth-defect comment head -> the
# connector cite -> the live-form law -> the registry attr -> the getter
# def -> the registry read -> the registry create -> the publish def ->
# the page-view reshape -> the copy refusal -> the registry write -> the
# correction note -> the r412 note rewrap -> the honest-correction tail
# -> the publish comment -> the strided= announce -> the form= tail
before2("import lmcache.lmcache_native as lmcache_native",
        "arc r418 (2026-12-12): the tenth defect -- the PTRS-FORM STRIDE LOSS.")
before2("arc r418 (2026-12-12): the tenth defect -- the PTRS-FORM STRIDE LOSS.",
        "xpu_connectors.py:130) and hands THAT to")
before2("xpu_connectors.py:130) and hands THAT to",
        "multi_layer_kv_transfer -- the live form is always ptrs (the r394i")
before2("multi_layer_kv_transfer -- the live form is always ptrs (the r394i",
        '_REG_ATTR = "_arc_pool_page_views"')
before2('_REG_ATTR = "_arc_pool_page_views"',
        "def _arc_pool_registry():")
before2("def _arc_pool_registry():",
        "reg = getattr(lmcache_native, _REG_ATTR, None)")
before2("reg = getattr(lmcache_native, _REG_ATTR, None)",
        "setattr(lmcache_native, _REG_ATTR, reg)")
before2("setattr(lmcache_native, _REG_ATTR, reg)",
        "def _arc_publish_pool_views(kv_caches, bs):")
before2("def _arc_publish_pool_views(kv_caches, bs):",
        "page = x.reshape(int(x.shape[0]), bs, 2, int(x.shape[4]))")
before2("page = x.reshape(int(x.shape[0]), bs, 2, int(x.shape[4]))",
        "arc r418: the page-view reshape COPIED (data_ptr ")
before2("arc r418: the page-view reshape COPIED (data_ptr ",
        "publish a third buffer to the transfer registry")
before2("publish a third buffer to the transfer registry",
        "reg[int(x.data_ptr())] = page")
before2("reg[int(x.data_ptr())] = page",
        "(r418 correction: that holds ONLY for the")
before2("(r418 correction: that holds ONLY for the",
        "the pointer. r412 correction: this note originally")
before2("the pointer. r412 correction: this note originally",
        "the register-time recovery proved otherwise,")
before2("the register-time recovery proved otherwise,",
        "arc r418: publish the certified views -- the")
before2("arc r418: publish the certified views -- the",
        "strided={not t.is_contiguous()}")
before2("strided={not t.is_contiguous()}",
        'f"form={_form})",')
print("P74S_R418_DET_ORDER_OK the r418 detector ordering chain live:"
      " the import -> the tenth-defect comment -> the connector cite ->"
      " the live-form law -> the registry attr -> the getter -> the"
      " registry read -> the registry create -> the publish def -> the"
      " page-view reshape -> the copy refusal -> the registry write ->"
      " the correction note -> the r412 note rewrap -> the"
      " honest-correction tail -> the publish comment -> the announce")
# the shadow half: the r43 header -> the tenth-defect comment head -> the
# connector cite -> the import -> the from-ptr capture slot -> the
# unregistered flag -> the registry attr -> the getter def -> the registry
# read -> the registry create -> the page-view def -> the unregistered
# global decl -> the registry lookup -> the fallback announce -> the
# fallback return -> the shape guard -> the refusal -> [the r43 body] ->
# the certified-view comment -> the consumption -> the store source view
before3("arc r43 (2026-10-29): TWO_HS interleaved-pool branch for the torch-baseline",
        "arc r418 (2026-12-12): the tenth defect -- the PTRS-FORM STRIDE LOSS. The")
before3("arc r418 (2026-12-12): the tenth defect -- the PTRS-FORM STRIDE LOSS. The",
        "uint64 pointer tensor at register time (xpu_connectors.py:130) and passes")
before3("uint64 pointer tensor at register time (xpu_connectors.py:130) and passes",
        "import lmcache.lmcache_native as lmcache_native")
before3("import lmcache.lmcache_native as lmcache_native",
        "_TENSOR_FROM_PTR = None")
before3("_TENSOR_FROM_PTR = None",
        "_UNREGISTERED_WARNED = False")
before3("_UNREGISTERED_WARNED = False",
        '_REG_ATTR = "_arc_pool_page_views"')
before3('_REG_ATTR = "_arc_pool_page_views"',
        "def _arc_pool_registry():")
before3("def _arc_pool_registry():",
        "reg = getattr(lmcache_native, _REG_ATTR, None)")
before3("reg = getattr(lmcache_native, _REG_ATTR, None)",
        "setattr(lmcache_native, _REG_ATTR, reg)")
before3("setattr(lmcache_native, _REG_ATTR, reg)",
        "def _arc_page_view(ptr, layer_shape, dtype, device):")
before3("def _arc_page_view(ptr, layer_shape, dtype, device):",
        "global _UNREGISTERED_WARNED")
before3("global _UNREGISTERED_WARNED",
        "page = _arc_pool_registry().get(ptr)")
before3("page = _arc_pool_registry().get(ptr)",
        '"[r43xfer] UNREGISTERED pool ptr -- C-contiguous fallback "')
before3('"[r43xfer] UNREGISTERED pool ptr -- C-contiguous fallback "',
        "return _TENSOR_FROM_PTR(ptr, layer_shape, dtype, device)")
before3("return _TENSOR_FROM_PTR(ptr, layer_shape, dtype, device)",
        "if tuple(page.shape) != tuple(layer_shape):")
before3("if tuple(page.shape) != tuple(layer_shape):",
        '"arc r418: the registered page view "')
before3('"arc r418: the registered page view "',
        '"refusing the transfer"')
before3('"refusing the transfer"',
        "paged = key_value_ptrs[layer_id]")
before3("paged = key_value_ptrs[layer_id]",
        "arc r418: the registered stride-true view, never the")
before3("arc r418: the registered stride-true view, never the",
        "paged = _arc_page_view(ptr, layer_shape, key_value.dtype, paged_memory_device)")
before3("paged = _arc_page_view(ptr, layer_shape, key_value.dtype, paged_memory_device)",
        "src = key_value[:, layer_id, valid_mask_kv, :].transpose(0, 1)")
print("P74S_R418_SHADOW_ORDER_OK the r418 shadow ordering chain live:"
      " the r43 header -> the tenth-defect comment -> the connector cite"
      " -> the import -> the capture slot -> the unregistered flag -> the"
      " registry attr -> the getter -> the registry read -> the registry"
      " create -> the page-view def -> the unregistered decl -> the"
      " registry lookup -> the fallback announce -> the fallback return"
      " -> the shape guard -> the refusal -> the list-form branch -> the"
      " certified-view comment -> the consumption -> the store source")
'''
    t = replace_once(
        t, '      " before the form= tail, the form= LAST)")\n',
        '      " before the form= tail, the form= LAST)")\n\n' + r418_order,
        "the r418 order insert")

    # A10: §5 py_compiles the shadow too + the reworded print
    t = replace_once(t, "py_compile.compile(str(KQD), doraise=True)\n",
                     "py_compile.compile(str(KQD), doraise=True)\n"
                     "py_compile.compile(str(KTS), doraise=True)\n",
                     "the KTS py_compile")
    t = replace_once(
        t,
        'print("P74R_PYCOMPILE_OK the r410+r412 kit + the whole lmcint tree'
        ' +"\n'
        '      " the inherited patch files")',
        'print("P74S_PYCOMPILE_OK the r410+r412+r418 kit + the whole lmcint'
        ' tree +"\n'
        '      " the inherited patch files")',
        "the pycompile print")
    # A11: the DETECTOR ROUTE PROOF extended with the r418 publish forms
    #     IN the discover source (the publish def + the registry write
    #     live OUTSIDE _arc_discover -- pinned module-level by FORMS_DE;
    #     _dsrc carries the CALL exactly once -- the def-first trap)
    a11_needle = (
        "assert 'f\"form={_form})\",' in _dsrc, \\\n"
        '    "the r412 form= announce tail missing from the installed override"\n'
    )
    a11_ins = r'''assert _dsrc.count("_arc_publish_pool_views(kv_caches, bs)") == 1, (
    "the r418 publish CALL missing from the override source (count {}"
    " -- the def-only class)".format(
        _dsrc.count("_arc_publish_pool_views(kv_caches, bs)")))
assert "arc r418: publish the certified views -- the" in _dsrc, \
    "the r418 publish comment missing from the installed override"
assert "(r418 correction: that holds ONLY for the" in _dsrc, \
    "the r418 correction note missing from the installed override"
'''
    t = replace_once(t, a11_needle, a11_needle + a11_ins,
                     "the r418 publish in-asserts")

    # A12: THE PUBLISH PROOF + THE SHADOW ROUTE PROOF before the r372
    #     resolver block (the §6 tail order: detector route -> publish
    #     -> shadow -> handshake -> resolver). The kit namespaces are
    #     the installed functions' own __globals__ (the wheel hook
    #     registers the kit under vllm_gaudi.xpu.patches.lmcint.<name>
    #     -- a bare "lmcint.<name>" key is never registered), and the
    #     shared registry is created ON DEMAND (the r419 desk-check:
    #     both assumptions were wrong in the first draft)
    a12_needle = "from vllm_gaudi.xpu.qwen4.indexer_qsa import (  # noqa: E402\n"
    a12_ins = r'''# THE PUBLISH PROOF (r418): the detector half single-installed, in the
# wheel-hook kit namespace; the shared page-view registry is the ONE
# dict both kit halves resolve from lmcache_native -- created ON
# DEMAND by whichever half lands first (never at import, never in
# _install), so it is proven THROUGH the halves' own resolvers, never
# assumed present (the r418 proof's F2 law: shared + empty until the
# first discover); the class-attr bind intact
import sys  # noqa: E402
import lmcache.lmcache_native as lmcache_native  # noqa: E402
_KITD = "vllm_gaudi.xpu.patches.lmcint.lmc_kvfmt_detector"
_KITS = "vllm_gaudi.xpu.patches.lmcint.lmc_twohs_transfer"
_dg = _disc.__globals__
assert _dg["__name__"] == _KITD, \
    "the installed discover runs outside the wheel-hook kit namespace: {}".format(
        _dg.get("__name__"))
assert sys.modules[_KITD].__dict__ is _dg, \
    "the registered kit detector module is not the discover's namespace"
assert _dg["_ORIG_DISCOVER"] is not _disc and callable(_dg["_ORIG_DISCOVER"]), \
    "the kit detector module never installed (the single-install law)"
assert vars(dmod.VLLM_Detector)["discover"] is _disc, \
    "the wheel hook bound a different discover than the class carries"
_reg_d = _dg["_arc_pool_registry"]()
assert getattr(lmcache_native, "_arc_pool_page_views", None) is _reg_d \
    and _reg_d == {}, \
    "the detector's resolver did not create the shared registry EMPTY" \
    " (before the first discover)"
print("P74S_PUBLISH_OK the r418 publish machinery live (the registry on"
      " lmcache_native created on demand + shared by both kit halves,"
      " the kit detector single-installed in the wheel-hook kit"
      " namespace, the class bound)")
# THE SHADOW ROUTE PROOF (r418): the transfer override installs through
# the same ENGINE-path wheel hook, the module globals show the
# single-install law + the from-ptr helper capture (the convicted
# stride-blind reconstruction line is GONE from the installed bytes,
# proven form-level above)
tmod = importlib.import_module("lmcache.v1.platform.torch_ops")
_xfer = tmod.multi_layer_kv_transfer
assert getattr(_xfer, "__qualname__", "") == "_arc_multi_layer_kv_transfer", \
    "the r43+r418 shadow override not installed on the ENGINE path"
_xg = _xfer.__globals__
assert _xg["__name__"] == _KITS, \
    "the installed transfer runs outside the wheel-hook kit namespace: {}".format(
        _xg.get("__name__"))
assert sys.modules[_KITS].__dict__ is _xg, \
    "the registered kit shadow module is not the transfer's namespace"
assert _xg is not _dg, \
    "the two kit halves share ONE namespace (the two-namespace law broke)"
assert _xg["_arc_pool_registry"]() is _reg_d, \
    "the shadow's resolver does not return the detector's shared registry"
assert _xg["_ORIG"] is not _xfer and callable(_xg["_ORIG"]), \
    "the kit shadow module never installed (the single-install law)"
assert "torch_ops" in getattr(_xg["_ORIG"], "__module__", ""), \
    "the captured ORIG is not the stock torch_ops transfer"
assert _xg["_TENSOR_FROM_PTR"] is tmod._tensor_from_ptr, \
    "the from-ptr capture slot not bound to the stock helper"
print("P74S_SHADOW_OK the r418 shadow override installs through the"
      " ENGINE-path wheel hook (multi_layer_kv_transfer ->"
      " _arc_multi_layer_kv_transfer, ORIG captured, the from-ptr helper"
      " bound, the stride-blind from-ptr reconstruction GONE from the"
      " installed bytes; the two kit halves run in SEPARATE kit"
      " namespaces over ONE shared registry)")
'''
    t = replace_once(t, a12_needle, a12_ins + a12_needle,
                     "the publish+shadow proofs")

    # A13: THE R418 HANDSHAKE (CPU-only, the r410 register geometry at
    #     scaled size) -- the real stock register path driving the
    #     INSTALLED kit end to end: publish -> consume, the registered
    #     D2H/H2D byte-true vs the engine's own addressing law, the
    #     stride-blind p74r law reproduced under the loud fallback as
    #     the negative control
    a13_ins = r'''# THE R418 HANDSHAKE (the tenth-defect fix end-to-end on the
# INSTALLED kit, CPU-only, no device dependency): the REAL stock
# register path (the pointer-tensor hand-off at xpu_connectors.py:130)
# -> the installed detector publishing -> the installed shadow's ptrs
# branch; the registered transfers byte-true vs the engine's own
# addressing law; the stride-blind p74r law reproduced under the LOUD
# fallback as the negative control (the r418_ptrsproof scaled form:
# NB=32 NL=11 BS=16 HS=128 -- the same page-pitch law, ratio NL)
import contextlib  # noqa: E402
import io  # noqa: E402
NB, NL, BS, HS = 32, 11, 16, 128
ROW = 2 * HS
LSPAN = BS * ROW
PPITCH = NL * LSPAN
POOL_BYTES = NB * PPITCH
from lmcache.utils import EngineType  # noqa: E402
from lmcache.v1.gpu_connector import gpu_connectors as gc_mod  # noqa: E402
from lmcache.v1.gpu_connector.utils import (  # noqa: E402
    get_block_size, get_num_blocks, normalize_kv_and_discover_format,
)
# the true-law bytes: the engine's row law at pool offset
# blk*PPITCH + l*LSPAN + tok*ROW + two*HS + hs -- PAT is (NL, NB, BS, 2, HS)
lay_g = ((torch.arange(NL).view(NL, 1, 1, 1, 1) * 251
          + torch.arange(NB).view(1, NB, 1, 1, 1) * 7
          + torch.arange(BS).view(1, 1, BS, 1, 1) * 3) & 0xFF).to(torch.uint8)
tw_g = (torch.arange(2).view(1, 1, 1, 2, 1) * 131
        + torch.arange(HS).view(1, 1, 1, 1, HS))
PAT = ((lay_g ^ tw_g) & 0xFF).to(torch.uint8)
# the pool backing: the (NB, NL, BS, 2, HS) page-pitch law (a reshape
# of PAT -- a fresh contiguous leaf)
pool_flat = PAT.permute(1, 0, 2, 3, 4).reshape(-1)
assert int(pool_flat.numel()) == POOL_BYTES, "the pool law broke"
lay_views = [
    pool_flat[l * LSPAN:].as_strided((NB, BS, 1, 2, HS),
                                     (PPITCH, ROW, LSPAN, HS, 1))
    for l in range(NL)
]
assert all(int(v.data_ptr()) == int(pool_flat.data_ptr()) + l * LSPAN
           for l, v in enumerate(lay_views)), "the per-layer view law broke"
ptrs = torch.empty(NL, dtype=torch.uint64)
ptrs.numpy()[:] = [w.data_ptr() for w in lay_views]
with contextlib.redirect_stdout(io.StringIO()) as reg_out:
    rec = gc_mod.attempt_permute_to_contiguous_view(list(lay_views))
    kvf, canon = normalize_kv_and_discover_format(rec, EngineType.VLLM)
_TWO = int(lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_TWO_HS)
assert int(kvf) == _TWO, \
    "the stock register path lost the TWO_HS format: {}".format(kvf)
assert "strided=True" in reg_out.getvalue() and "form=dim1rec" \
    in reg_out.getvalue(), "the announce did not carry the recovered form"
reg = getattr(lmcache_native, "_arc_pool_page_views")
assert reg is _reg_d and len(reg) == NL, \
    "the first register published {} keys != the {} layer views".format(
        len(reg), NL)
assert set(int(v.data_ptr()) for v in lay_views) == set(reg.keys()), \
    "the publish missed layer pointers"
for l in range(NL):
    page = reg[int(lay_views[l].data_ptr())]
    assert tuple(page.shape) == (NB, BS, 2, HS), \
        "the published page shape {} wrong".format(page.shape)
    assert tuple(page.stride()) == (PPITCH, ROW, HS, 1), \
        "the published page strides {} broke the page-pitch law".format(
            page.stride())
    assert int(page.data_ptr()) == int(lay_views[l].data_ptr()), \
        "the published page COPIED (data_ptr moved)"
assert (get_num_blocks(canon, kvf), get_block_size(canon, kvf)) == (NB, BS), \
    "the stock spec read {}/{} != {}/{}".format(
        get_num_blocks(canon, kvf), get_block_size(canon, kvf), NB, BS)
slots = torch.arange(NB * BS, dtype=torch.int64)
blk_i = slots // BS
tok_i = slots % BS
dir_d2h = int(lmcache_native.TransferDirection.D2H)
fx = tmod.multi_layer_kv_transfer
bundle = torch.zeros(2, NL, NB * BS, HS, dtype=torch.uint8)
real_tfp = _xg["_TENSOR_FROM_PTR"]
tfp_calls = []
def _counting_tfp(*a, **kw):
    tfp_calls.append(1)
    return real_tfp(*a, **kw)
_xg["_TENSOR_FROM_PTR"] = _counting_tfp
try:
    with contextlib.redirect_stdout(io.StringIO()) as d2h_out:
        fx(bundle, ptrs, slots, "cpu", NB * BS, dir_d2h, kvf,
           block_size=BS, head_size=HS)
finally:
    _xg["_TENSOR_FROM_PTR"] = real_tfp
assert len(tfp_calls) == 0, \
    "the registered D2H rebuilt a view through _tensor_from_ptr"
assert "UNREGISTERED" not in d2h_out.getvalue(), \
    "the registered D2H fired the loud fallback"
assert "TWO_HS interleaved branch live" in d2h_out.getvalue(), \
    "the transfer announce missing"
# the true law: bundle[two, l, i, :] == PAT[l, blk_i, tok_i, two, :]
exp_true = torch.zeros(2, NL, NB * BS, HS, dtype=torch.uint8)
for two in range(2):
    exp_true[two] = PAT[:, blk_i, tok_i, two, :]
assert torch.equal(bundle, exp_true), \
    "the registered D2H bytes differ from the engine's own law"
# the stride-blind p74r law (the tenth defect): the C-contiguous stride
# product over layer_shape reads address' = (l + blk) * LSPAN +
# tok * ROW -- WRONG at every block >= 1 (the page pitch folded)
off_blind = ((torch.arange(NL).view(NL, 1) + blk_i.view(1, -1)) * LSPAN
             + tok_i.view(1, -1) * ROW)
blind_rows = pool_flat[off_blind.unsqueeze(-1)
                       + torch.arange(ROW).view(1, 1, ROW)]
exp_blind = blind_rows.view(NL, NB * BS, 2, HS).permute(2, 0, 1, 3)
assert not torch.equal(bundle, exp_blind), \
    "the registered D2H equals the blind law (the fix is not live)"
# per ROW: the two laws agree on every block-0 row and differ on EVERY
# blk>=1 row (the pattern law is collision-free at this geometry)
_row_neq = (bundle != exp_blind).any(dim=3).any(dim=1).any(dim=0)
assert int(_row_neq.numel()) == NB * BS \
    and not bool(_row_neq[:BS].any()) and bool(_row_neq[BS:].all()), \
    "the two laws must agree on every block-0 row and differ on every" \
    " blk>=1 row (block-0 differing {}, blk>=1 differing {} of {})".format(
        int(_row_neq[:BS].sum()), int(_row_neq[BS:].sum()), NB * BS - BS)
# the geometry guard: a registered page viewed at the WRONG geometry
# refuses loudly, never transfers
try:
    fx(bundle, ptrs, slots, "cpu", NB * BS, dir_d2h, kvf,
       block_size=BS + 1, head_size=HS)
    raise AssertionError("the geometry mismatch did not refuse")
except ValueError as exc:
    assert "arc r418" in str(exc) and "refusing the transfer" in str(exc), \
        "the refusal is not the loud r418 form: {}".format(exc)
except AssertionError:
    raise
# the registered H2D into a second pool: a PARTIAL slot plan, so the
# residue rows prove no foreign bleed (residue + exactly the
# true-law writes)
RESIDUE = 0x5B
pool2 = torch.full((POOL_BYTES,), RESIDUE, dtype=torch.uint8)
lay_views2 = [
    pool2[l * LSPAN:].as_strided((NB, BS, 1, 2, HS),
                                 (PPITCH, ROW, LSPAN, HS, 1))
    for l in range(NL)
]
ptrs2 = torch.empty(NL, dtype=torch.uint64)
ptrs2.numpy()[:] = [w.data_ptr() for w in lay_views2]
with contextlib.redirect_stdout(io.StringIO()):
    rec2 = gc_mod.attempt_permute_to_contiguous_view(list(lay_views2))
    kvf2, canon2 = normalize_kv_and_discover_format(rec2, EngineType.VLLM)
assert int(kvf2) == _TWO, \
    "the second register lost the TWO_HS format"
h2d_blks = [0, 3, 7, 16, 31]
# the partial block: three tokens of block 11, through an explicit index
# tensor (the proof never leans on nested-tuple subscript semantics)
tok_part = torch.tensor([2, 5, 9], dtype=torch.int64)
slots2 = torch.tensor(
    [b * BS + t for b in h2d_blks for t in range(BS)]
    + [11 * BS + t for t in (2, 5, 9)], dtype=torch.int64)
n2 = int(slots2.numel())
hb = slots2 // BS
ht = slots2 % BS
bundle2 = torch.zeros(2, NL, n2, HS, dtype=torch.uint8)
for two in range(2):
    bundle2[two] = PAT[:, hb, ht, two, :]
dir_h2d = int(lmcache_native.TransferDirection.H2D)
with contextlib.redirect_stdout(io.StringIO()) as h2d_out:
    fx(bundle2, ptrs2, slots2, "cpu", NB * BS, dir_h2d, kvf2,
       block_size=BS, head_size=HS)
assert "UNREGISTERED" not in h2d_out.getvalue(), \
    "the registered H2D fired the loud fallback"
pool_law = PAT.permute(1, 0, 2, 3, 4)
exp_pool2 = torch.full((POOL_BYTES,), RESIDUE, dtype=torch.uint8)
exp2 = exp_pool2.view(NB, NL, BS, 2, HS)
exp2[h2d_blks] = pool_law[h2d_blks]
exp2[11, :, tok_part] = pool_law[11, :, tok_part]
assert torch.equal(pool2, exp_pool2), \
    "the registered H2D is not residue + exactly the true-law writes" \
    " (rows restored, no foreign bleed)"
# THE NEGATIVE CONTROL (the p74r law reproduced under the LOUD
# fallback): with the registry EMPTY the fallback announces ONCE,
# rebuilds every layer through the blind stride product, and the
# bundle equals the blind law -- the exact tenth-defect class the fix
# refuses
reg_save = dict(reg)
reg.clear()
tfp_calls2 = []
def _counting_tfp2(*a, **kw):
    tfp_calls2.append(1)
    return real_tfp(*a, **kw)
_xg["_TENSOR_FROM_PTR"] = _counting_tfp2
bundle3 = torch.zeros(2, NL, NB * BS, HS, dtype=torch.uint8)
try:
    with contextlib.redirect_stdout(io.StringIO()) as fb_out:
        fx(bundle3, ptrs, slots, "cpu", NB * BS, dir_d2h, kvf,
           block_size=BS, head_size=HS)
finally:
    _xg["_TENSOR_FROM_PTR"] = real_tfp
    reg.update(reg_save)
fb_s = fb_out.getvalue()
assert fb_s.count("UNREGISTERED pool ptr -- C-contiguous fallback") == 1, \
    "the fallback announce is not once-only ({} firings)".format(
        fb_s.count("UNREGISTERED"))
assert len(tfp_calls2) == NL, \
    "the fallback from-ptr calls {} != one per layer".format(len(tfp_calls2))
assert torch.equal(bundle3, exp_blind), \
    "the fallback did not reproduce the blind law (the tenth-defect bytes)"
print("P74S_HANDSHAKE_OK the r418 handshake live on the installed kit"
      " (the real stock register path -> the installed detector"
      " publishing -> the installed shadow's ptrs branch: the registered"
      " D2H byte-true vs the engine's own law with ZERO from-ptr"
      " reconstructions and every blk>=1 row discriminated from the"
      " blind law, the geometry mismatch refusing loudly, the registered"
      " H2D == residue + exactly the true-law writes, the unregistered"
      " fallback LOUD once + the blind law reproduced byte for byte)")
'''
    t = replace_once(t, a12_needle, a13_ins + a12_needle,
                     "the r418 handshake")

    # A14: the carried marker rename (the 15 remaining P74R_ prints --
    #     A3/A4/A8/A10 re-authored four natively; the 5 new markers
    #     PUBLISH/SHADOW/HANDSHAKE/R418_DET_ORDER/R418_SHADOW_ORDER are
    #     authored P74S_ natively)
    t = replace_all(t, "P74R_", "P74S_", 15, "the carried marker rename")
    return t


# ------------------------------------------------------------ the probe
def probe_tool(c, assert_text):
    # the FULL assert the build tool embeds is what the probe runs: its
    # md5 is pinned here, so the rig-side awk extraction must reproduce
    # THESE bytes (sections 1-6; the local dry-run covers 1-5 -- section
    # 6 needs the image's stack and runs FIRST in the probe)
    am = hashlib.md5((assert_text + "\n").encode("utf-8")).hexdigest()
    names = re.findall(r'^print\("(P74S_[A-Z0-9_]+)', assert_text, re.M)
    if sorted(names) != sorted("P74S_" + n for n in MARKERS):
        fail("the assert's print markers disagree with the MARKERS tuple")
    marker_block = 'EXPECT_MARKERS="\\\n' + "".join(
        n + " \\\n" for n in sorted(names)) + '"\n'
    p = r'''#!/usr/bin/env bash
# r419_probe_p74s.sh -- THE PRE-BUILD PROBE (the r419 p74s build's
# front gate, run BEFORE r419_build_p74s.sh; a fresh class at r419 --
# the r413 build validated only inside its own docker RUN, so a broken
# assert or a stale base burned a full image build to find out).
# CPU-only, no engine boot, no GPU, --network none everywhere. The
# probe proves on the BASE image, in a TRANSIENT container, everything
# the build would only have proven mid-RUN:
#   1) the base is the right era (the manifest carries
#      p74r_built_by=r413 and does NOT yet carry p74s_fork_sha);
#   2) the staged tarball matches its sidecar md5;
#   3) the staged delta extracts to exactly the 2 overlay files at the
#      committed md5s;
#   4) the assert embedded in the STAGED BUILD RUNNER extracts
#      BYTE-IDENTICAL to the text the generator authored + locally
#      dry-ran (md5-pinned below: the build's docker RUN and its
#      post-build re-run execute THESE bytes -- a dropped or edited
#      line refuses here);
#   5) THE FULL ASSERT (sections 1-6, all 24 markers) runs GREEN on
#      the base image with the 2 overlay files bound read-only at
#      their site-packages paths + the ctx at /tmp/p74sst (ro) + the
#      assert on its own ro path: the byte law, the SEVEN inherited
#      md5s, the 312-form census + the 26 GONE forms, the AST census,
#      the r398/r400/r402/r405/r407/r410/r412/r418 ordering laws,
#      py_compile over the whole kit, the import smoke, the
#      registration/adapter chain, the itemsize probe, the DETECTOR
#      route proof, THE PUBLISH PROOF, THE SHADOW ROUTE PROOF, THE R418
#      HANDSHAKE, the r372 resolver. The transient mirrors the docker
#      RUN seat for seat (the same __pycache__ wipe, LD_LIBRARY_PATH
#      and python call) -- section 6's first execution is the probe's,
#      never the docker build's (the base ships lmcache 0.5.6+arc1 +
#      torch; the assert is CPU-only and writes nothing but pyc files
#      into the writable __pycache__ dirs, discarded with the
#      transient).
# The probe writes $STAGE/p74s_probe_ok carrying the tarball md5 + the
# build-runner md5 -- THE PRE-BUILD PROBE GATE the build refuses
# without (R419_NO_PROBE / R419_PROBE_STALE); every ship DELETES the
# marker, so a re-generated assert can never ride an earlier pass.
# WORKING CANDIDATE validation only -- NOT a certificate (law 11: a
# certificate is cut only when EVERY certified model's lanes are ALL
# GREEN).
set -euo pipefail
BASE_TAG=vllm-arc:v0.30.0-b70-p74r
STAGE=/root/build/p74stage_r419
PDIR=/root/build/p74probe_r419
SP=/opt/venv/lib/python3.12/site-packages
TARBALL=$STAGE/p74s_delta_r419.tar
SIDECAR=$STAGE/p74s_delta_r419.tar.md5
KITF_DE=vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py
KITF_TS=vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py
NEW_DE_MD5=@@DEMD5@@
NEW_TS_MD5=@@TSMD5@@
ASSERT_MD5=@@ASSERT_MD5@@
# the 24 marker names the FULL assert must print (sorted, each once)
@@MARKERS@@
[ -d "$PDIR/ctx" ] || mkdir -p "$PDIR/ctx"

# 1) the base image present + the right era (built_by=r413, never
#    already-p74s)
docker image inspect "$BASE_TAG" >/dev/null 2>&1 \
  || { echo "R419_BASE_MISSING ($BASE_TAG absent -- restore the base image BEFORE this probe)"; exit 1; }
MBB=$(docker run --rm --network none --entrypoint /bin/bash "$BASE_TAG" \
  -c 'grep -o "p74r_built_by=[a-z0-9]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1' 2>/dev/null) || true
[ "$MBB" = "p74r_built_by=r413" ] \
  || { echo "R419_BASE_NOT_R413_BUILT (the manifest built_by is '$MBB')"; exit 1; }
MFOLD=$(docker run --rm --network none --entrypoint /bin/bash "$BASE_TAG" \
  -c 'grep -o "p74s_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1' 2>/dev/null) || true
[ -z "$MFOLD" ] \
  || { echo "R419_BASE_ALREADY_P74S (the manifest carries '$MFOLD')"; exit 1; }
echo "R419_BASE_ERA_OK (built_by=r413, no p74s fork sha)"

# 2) the staged tarball matches its sidecar
[ -f "$TARBALL" ] || { echo "R419_PROBE_NO_TARBALL ($TARBALL)"; exit 1; }
[ -f "$SIDECAR" ] || { echo "R419_PROBE_NO_SIDECAR ($SIDECAR)"; exit 1; }
EXP_MD5=$(cut -d' ' -f1 "$SIDECAR")
GOT_MD5=$(md5sum "$TARBALL" | cut -d' ' -f1)
[ "$GOT_MD5" = "$EXP_MD5" ] \
  || { echo "R419_PROBE_TARBALL_MD5_MISMATCH (rig=$GOT_MD5 sidecar=$EXP_MD5)"; exit 1; }
echo "R419_PROBE_TARBALL_OK ($GOT_MD5)"

# 3) the staged delta extracts to exactly the 2 overlay files at the
# committed md5s; overlay.md5 (2 lines) joins the ctx
tar -xf "$TARBALL" -C "$PDIR/ctx" "$KITF_DE" "$KITF_TS"
[ -f "$PDIR/ctx/$KITF_DE" ] || { echo "R419_PROBE_CTX_DE_MISSING"; exit 1; }
[ -f "$PDIR/ctx/$KITF_TS" ] || { echo "R419_PROBE_CTX_TS_MISSING"; exit 1; }
( cd "$PDIR/ctx" && md5sum "$KITF_DE" "$KITF_TS" ) > "$PDIR/ctx/overlay.md5"
[ "$(wc -l < "$PDIR/ctx/overlay.md5")" = "2" ] \
  || { echo "R419_PROBE_OVERLAY_LEN ($(wc -l < "$PDIR/ctx/overlay.md5")) != 2"; exit 1; }
PDE=$(awk -v p="$KITF_DE" '$2 == p { print $1 }' "$PDIR/ctx/overlay.md5")
PTS=$(awk -v p="$KITF_TS" '$2 == p { print $1 }' "$PDIR/ctx/overlay.md5")
[ "$PDE" = "$NEW_DE_MD5" ] \
  || { echo "R419_PROBE_CTX_DE_MD5_MISMATCH ($PDE != $NEW_DE_MD5)"; exit 1; }
[ "$PTS" = "$NEW_TS_MD5" ] \
  || { echo "R419_PROBE_CTX_TS_MD5_MISMATCH ($PTS != $NEW_TS_MD5)"; exit 1; }
echo "R419_PROBE_CTX_OK (the 2 overlay files at the committed md5s)"

# 4) the assert embedded in the STAGED BUILD RUNNER extracts
#    BYTE-IDENTICAL to the generator's bytes (md5-pinned above)
BUILDRUN=/root/build/r419_build_p74s.sh
[ -f "$BUILDRUN" ] \
  || { echo "R419_PROBE_NO_BUILD_RUNNER ($BUILDRUN)"; exit 1; }
BR_MD5=$(md5sum "$BUILDRUN" | cut -d' ' -f1)
awk 'inf && /^ASSERT_EOF$/ { exit }
     inf { print }
     /cat > .\$CTX\/p74s_image_assert\.py. <<.ASSERT_EOF.$/ { inf=1 }' \
  "$BUILDRUN" > "$PDIR/assert_full.py"
[ -s "$PDIR/assert_full.py" ] \
  || { echo "R419_PROBE_EXTRACT_EMPTY (the staged build runner carries no assert fence)"; exit 1; }
GAM=$(md5sum "$PDIR/assert_full.py" | cut -d' ' -f1)
[ "$GAM" = "$ASSERT_MD5" ] \
  || { echo "R419_PROBE_ASSERT_MD5_MISMATCH (the staged build runner's embedded"
         " assert extracts to $GAM != the generator-pinned $ASSERT_MD5 --"
         " re-ship the r419 tool set)"; exit 1; }
echo "R419_PROBE_ASSERT_OK (the embedded assert extracts byte-identical: md5 $GAM)"

# 5) THE FULL ASSERT (sections 1-6, all 24 markers) runs GREEN on the
#    base image -- the SAME __pycache__ wipe + LD_LIBRARY_PATH + python
#    call the build's docker RUN makes: the transient mirrors the RUN
#    seat for seat, with the overlay bound read-only instead of copied.
#    The entrypoint is the build tool's own /bin/bash -- NEVER a venv
#    path (the image carries no /opt/venv/bin/bash: the r419 first
#    probe run died rc=127 before section 6 ever ran; the generator's
#    transient-mirror gate now derives the token + the seat lines from
#    the build tool itself)
docker run --rm --network none \
  -v "$PDIR/ctx/$KITF_DE:$SP/$KITF_DE:ro" \
  -v "$PDIR/ctx/$KITF_TS:$SP/$KITF_TS:ro" \
  -v "$PDIR/ctx:/tmp/p74sst:ro" \
  -v "$PDIR/assert_full.py:/tmp/p74s_assert_full.py:ro" \
  --entrypoint /bin/bash "$BASE_TAG" \
  -c 'SP=/opt/venv/lib/python3.12/site-packages; \
      find $SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + || true; \
      export LD_LIBRARY_PATH=/opt/venv/lib:$SP/torch/lib; \
      /opt/venv/bin/python /tmp/p74s_assert_full.py' \
  > "$PDIR/probe_assert.log" 2>&1 \
  || { echo "R419_PROBE_FAILED rc=$? (the FULL assert refused on the base image)";
       echo "-- the log tail ($PDIR/probe_assert.log):";
       tail -30 "$PDIR/probe_assert.log"; exit 1; }
# the marker census: 24 P74S_ lines, the EXACT name set, each once
NMR=$(grep -c '^P74S_' "$PDIR/probe_assert.log" || true)
[ "$NMR" = "24" ] \
  || { echo "R419_PROBE_MARKER_CENSUS ($NMR P74S_ lines != 24 -- $PDIR/probe_assert.log)"; exit 1; }
GOTM=$(grep '^P74S_' "$PDIR/probe_assert.log" | cut -d' ' -f1 | sort | tr '\n' ' ')
[ "$GOTM" = "$EXPECT_MARKERS" ] \
  || { echo "R419_PROBE_MARKER_SET (got: $GOTM)"; exit 1; }
echo "R419_PROBE_ASSERT_RUN_OK (the FULL assert green on the base: 24 markers, each once)"

# the probe-ok marker: the build's front gate (the tarball md5 + the
# build-runner md5 -- the build compares BOTH against its own)
echo "$GOT_MD5 $BR_MD5" > "$STAGE/p74s_probe_ok"
echo "R419_PROBE_OK (the FULL assert green on the base, 24 markers -- --network none, no GPU, no engine boot)"
echo "NEXT: the build, in a SEPARATE ssh call --"
echo "  nohup setsid bash /root/build/r419_build_p74s.sh > /root/build/p74s_r419_build.log 2>&1 &"
echo "R419_DONE_PROBE"
'''
    p = replace_once(p, "@@DEMD5@@", c["md5"]["detector_new"], "the probe detector md5")
    p = replace_once(p, "@@TSMD5@@", c["md5"]["shadow_new"], "the probe shadow md5")
    p = replace_once(p, "@@ASSERT_MD5@@", am, "the embedded assert md5 pin")
    p = replace_once(p, "@@MARKERS@@\n", marker_block, "the marker set")
    if "@@" in p:
        fail("the probe tool carries an unresolved sentinel")
    return p


# ------------------------------------------------- the local dry-run
def _list_block(text, head):
    """the full `head = [ ... ]` list block (head line through the
    closing bracket line) -- anchored by its preceding newline (the
    FORMS_DE substring class)"""
    a = text.index("\n" + head + " = [") + 1
    b = text.index("\n]\n", a) + 3
    return text[a:b]


def _bash_needles(text):
    """(tok, label) -> (count-or-None, form) from the emitted needle
    lines; the POSIX splitter unescapes the shell-quoted forms"""
    out = {}
    for ln in text.splitlines():
        # needle-ness is decided on the FIRST blank-delimited word: the
        # POSIX splitter must never see a comment line (an apostrophe
        # inside a comment opens a quote -- "No closing quotation")
        if ln.split(" ", 1)[0] not in TOKENS:
            continue
        parts = shlex.split(ln)
        if not parts or parts[0] not in TOKENS:
            continue
        if parts[0] in ("GONEA", "GONED", "GONES"):
            if len(parts) != 3:
                fail("malformed bash GONE needle line: {!r}".format(ln))
            out[(parts[0], parts[2])] = (None, parts[1])
        else:
            if len(parts) != 4:
                fail("malformed bash needle line: {!r}".format(ln))
            out[(parts[0], parts[3])] = (int(parts[1]), parts[2])
    return out


def dry_run(c, assert_text):
    """THE LOCAL EMBEDDED-ASSERT DRY-RUN: the assert extracted verbatim,
    CUT before the torch import, only the two path constants re-pointed
    at a materialized git-archive tree of the content pin -- the 14
    §1-§5 markers must print on this workstation BEFORE any rig contact
    (§6 stays in-image: the wheel-hook route proofs + the r418
    handshake need the installed lmcache + the real engine tree)."""
    ci = assert_text.index(CUT)
    if not assert_text[:ci].endswith("\n"):
        fail("the §6 cut marker is not at a line start")
    cut = assert_text[:ci]
    tmp = tempfile.mkdtemp(prefix="r419dry_")
    for rel in KIT_PATHS9:
        dest = os.path.join(tmp, rel.replace("/", os.sep))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "wb") as fh:
            fh.write(git_bytes(["show", R419_SHA + ":" + rel]))
    ctx = os.path.join(tmp, "_ctx")
    os.makedirs(ctx)
    with open(os.path.join(ctx, "overlay.md5"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write("{}  {}\n".format(c["md5"]["detector_new"], KITF_DE))
        fh.write("{}  {}\n".format(c["md5"]["shadow_new"], KITF_TS))
    cut = replace_once(
        cut, 'SP = pathlib.Path("/opt/venv/lib/python3.12/site-packages")',
        "SP = pathlib.Path({!r})".format(tmp), "the dry-run SP")
    cut = replace_once(cut, 'ST = pathlib.Path("/tmp/p74sst")',
                       "ST = pathlib.Path({!r})".format(ctx), "the dry-run ST")
    apath = os.path.join(ctx, "p74s_image_assert.py")
    wr(apath, cut)
    proc = subprocess.run([sys.executable, apath], capture_output=True)
    out = proc.stdout.decode("utf-8", "replace")
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace")[-4000:]
        fail("the dry-run refused (rc {}): {}".format(proc.returncode, tail))
    for name in DRYRUN_MARKERS:
        if "P74S_" + name not in out:
            fail("the dry-run output lost the P74S_{} marker".format(name))
    if out.count("P74S_") != len(DRYRUN_MARKERS):
        fail("the dry-run printed {} P74S_ markers != {}".format(
            out.count("P74S_"), len(DRYRUN_MARKERS)))
    wr(DRYRUN_OUT, out)
    return out


def _probe_extraction_gate(probe, build, want_md5):
    """the probe's own awk program (lifted from its lines, never copied)
    run on the emitted build tool must reproduce the pinned md5 -- a
    REAL execution: the first draft's pattern dropped the fence's closing
    quote and extracted NOTHING while an emulation of its intent read
    green"""
    pl = probe.split("\n")
    head = "awk 'inf && /^ASSERT_EOF$/ { exit }"
    a = [k for k, ln in enumerate(pl) if ln.startswith(head)]
    if len(a) != 1:
        fail("the probe carries {} extraction heads != 1".format(len(a)))
    b = a[0]
    while not pl[b].startswith('  "$BUILDRUN" > "$PDIR/assert_full.py"'):
        b += 1
        if b - a[0] > 6:
            fail("the probe's awk program does not close")
    body = [pl[a[0]][len("awk '"):] + "\n"]
    body += [ln + "\n" for ln in pl[a[0] + 1:b]]
    last = body.pop()
    if not last.endswith("' \\\n"):
        fail("the probe's awk program closes on {!r}".format(last[-6:]))
    body.append(last[:-4])
    tmp = tempfile.mkdtemp()
    prog = os.path.join(tmp, "x.awk")
    bpath = os.path.join(tmp, "build.sh")
    out = os.path.join(tmp, "assert_full.py")
    wr(prog, "".join(body))
    wr(bpath, build)
    try:
        with open(out, "wb") as fh:
            proc = subprocess.run(["awk", "-f", prog, bpath], stdout=fh,
                                  stderr=subprocess.PIPE)
    except OSError as exc:
        fail("the probe-extraction gate needs awk on PATH: {}".format(exc))
    if proc.returncode != 0:
        fail("the probe's awk program refused (rc {}): {}".format(
            proc.returncode, proc.stderr.decode("utf-8", "replace")))
    with open(out, "rb") as fh:
        got = hashlib.md5(fh.read()).hexdigest()
    if got != want_md5:
        fail("the probe's awk extraction of the emitted build tool yields"
             " md5 {} != the pin {} -- the program does not match the"
             " fence".format(got, want_md5))


def _transient_mirror_gate(probe, build):
    """THE TRANSIENT-MIRROR GATE (the r419 first probe run): the probe's
    transient may ride ONLY docker-run forms the build tool itself
    carries -- the one --entrypoint every build transient uses (the
    shell as-run-proven on this image family) and each seat statement
    of the build's docker RUN (the __pycache__ wipe, the LD_LIBRARY_PATH
    export, the interpreter call). The first probe named
    /opt/venv/bin/bash, a path the image never had: rc=127 before
    section 6 ever ran (caught on the rig, before any image build --
    the probe's purpose; this gate moves the catch to generation time).
    The entrypoint law is PER TRANSIENT, never per set: a docker run
    that carries no --entrypoint of its own rides the image's entrypoint
    (the serve script on this family) even when every sibling transient
    is clean -- the r419 self-test's first run found the set-level form
    passing exactly that (and refusing, in one breath, with a message
    that blamed the build for the probe's emptiness)"""
    ep = re.compile(r"--entrypoint (\S+)")
    b_eps = set(ep.findall(build))
    if b_eps != {"/bin/bash"}:
        fail("the build tool names entrypoints {} != /bin/bash, the one"
             " shell every build transient rides".format(sorted(b_eps)))
    p_eps = set(ep.findall(probe))
    if not p_eps:
        fail("the probe names no --entrypoint: its transient would ride"
             " the image's own entrypoint, never the build's shell")
    if p_eps - b_eps:
        fail("the probe names an entrypoint the build tool never uses:"
             " {} (the build transients ride {})".format(
                 sorted(p_eps - b_eps), sorted(b_eps)))
    stmt = None
    for ln in probe.split("\n"):
        if stmt is None:
            if "docker run " not in ln or ln.lstrip().startswith("#"):
                continue
            stmt = ln
        else:
            stmt += " " + ln.strip()
        if stmt.rstrip().endswith("\\"):
            continue
        if "--entrypoint /bin/bash" not in stmt:
            fail("a probe transient carries no --entrypoint of its own:"
                 " {!r} (the image's own entrypoint would run)".format(
                     stmt[:90]))
        stmt = None

    def stmts(text):
        return [s.strip() for s in " ".join(
            text.replace("\\", "").split()).split(";") if s.strip()]

    r0 = build.index("RUN set -euxo pipefail;")
    df = build[r0:build.index("DOCKERFILE_EOF", r0)]
    seat = [s for s in stmts(df) if ("__pycache__" in s
                                     or "LD_LIBRARY_PATH=" in s
                                     or "/opt/venv/bin/python /tmp/p74sst/"
                                     in s)]
    if len(seat) != 3:
        fail("the build's docker RUN carries {} seat statements != 3:"
             " {}".format(len(seat), seat))
    head = "-c 'SP="
    a = probe.index(head) + len(head)
    tail = "p74s_assert_full.py'"
    body = probe[a:probe.index(tail, a) + len(tail) - 1]
    got = stmts(body)
    for want in seat:
        want = want.replace("/tmp/p74sst/p74s_image_assert.py",
                            "/tmp/p74s_assert_full.py")
        if want not in got:
            fail("the probe's transient drops the RUN seat statement"
                 " {!r} (carries {})".format(want, got))


_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_HEREDOC_RE = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")
_BASH_SPECIAL = frozenset((
    "PATH", "HOME", "PWD", "OLDPWD", "IFS", "SHELL", "USER", "LOGNAME",
    "TERM", "UID", "EUID", "PPID", "BASHPID", "RANDOM", "SECONDS", "LINENO",
    "PIPESTATUS", "BASH_VERSION", "BASH_SOURCE", "FUNCNAME", "HOSTNAME",
    "SHLVL", "LANG", "LC_ALL", "TMPDIR",
))
_ASSIGN_WORDS = frozenset(("export", "local", "readonly", "declare", "typeset"))
_CMD_WORDS = frozenset(("then", "do", "else", "if", "elif", "while", "until",
                        "time"))
_WORD_END = frozenset(" \t;|&({")
_ASSIGN_TAIL = frozenset(("=", ":="))


def _dollar_read(line, k, frames, reads, assigned, in_value, mark):
    """the $ at line[k]: (next k, frame-opened), or (-1, False) on $(('s
    arithmetic -- the one construct outside the census. A read is the
    BARE $NAME / ${NAME} form alone; the braced = and := forms ASSIGN"""
    if k + 1 >= len(line):
        return k + 1, False
    c2 = line[k + 1]
    if c2 == "(":
        if line.startswith("((", k + 1):
            return -1, False
        frames.append([None, 0, in_value, mark])
        return k + 2, True
    if c2 == "{":
        m = _NAME_RE.match(line, k + 2)
        if m is None:
            # ${1:?...} ${#A} ${!x} ${@}: no name -- still one brace
            return _brace_word(line, k + 2, reads), False
        tail = line[m.end():m.end() + 2]
        if tail[:1] == "}":
            reads.append(m.group(0))
            return m.end() + 1, False
        if tail in _ASSIGN_TAIL:
            assigned.append(m.group(0))
            return m.end(), False
        return _brace_word(line, m.end(), reads), False
    m = _NAME_RE.match(line, k + 1)
    if m is not None:
        reads.append(m.group(0))
        return m.end(), False
    return k + 1, False    # $$ $? $1 $@ -- the special and positional forms


def _brace_word(line, k, reads):
    """the default/alternate word of a ${NAME<op>...} parameter (k on the
    operator): an expansion context, not a command -- its bare reads are
    reads and its words are no words (a usage message must not read as
    one). The index after the matching brace, the line's end when the
    brace never closes there, or -1 on arithmetic"""
    depth = 0
    n = len(line)
    while k < n:
        c = line[k]
        if c == "\\":
            k += 2
        elif c == "'":
            j = line.find("'", k + 1)
            k = n if j < 0 else j + 1
        elif c == "$":
            if line.startswith("((", k + 1):
                return -1
            if line.startswith("{", k + 1):
                m = _NAME_RE.match(line, k + 2)
                end = m.end() if m is not None else k + 2
                if line[end:end + 1] == "}" and m is not None:
                    reads.append(m.group(0))
                    k = end + 1
                    continue
                end = _brace_word(line, end, reads)      # a nested word
                if end < 0:
                    return -1
                k = end
                continue
            m = _NAME_RE.match(line, k + 1)
            if m is not None:
                reads.append(m.group(0))
                k = m.end()
            else:
                k += 1
        elif c == "{":
            depth, k = depth + 1, k + 1
        elif c == "}":
            if depth == 0:
                return k + 1
            depth, k = depth - 1, k + 1
        else:
            k += 1
    return n


def _shell_name_census(text):
    """(reads, assigned) over a bash tool's OWN shell text, or None when
    the text carries an arithmetic context (outside this census). An
    UNQUOTED heredoc expands its body, so the body's bare reads are
    reads (a quoted delimiter makes the body literal); no word at the
    body's own level assigns -- a body's ARG X=unknown line assigns
    nothing. Every single-quoted region (awk programs, docker -c
    bodies) carries no shell names; a command substitution opens its
    own quoting frame. A read is the BARE $NAME / ${NAME} form alone --
    the only form set -u kills (the :- / :? / - / + braced forms are
    legal unset by construction; = and := ASSIGN); an assignment's
    value is no word, so a leading assignment prefix keeps handing on
    assignments -- until the command word: a PREFIX assignment (NAME=x
    cmd) binds that command alone and is withdrawn there. Assignments
    are flow-insensitive: no false flag on a well-formed tool, a
    possible miss on a scope error -- a generation-time floor, never a
    proof (the as-run leg stays it)"""
    reads, assigned = [], []
    # a frame is [quote, plain-paren depth, in_value, the command's mark]
    frames = [[None, 0, False, 0]]
    mark = 0       # where in assigned the current simple command began
    tag, dash, quoted = None, False, False
    cmd_start, cont, expect = True, False, None
    in_value = False
    for line in text.split("\n"):
        body = tag is not None
        if body:
            if line == tag or (dash and line.lstrip("\t") == tag):
                tag, cont = None, False
                continue
            if quoted:
                continue
        if not cont:
            cmd_start, expect, in_value = True, None, False
            mark = len(assigned)
        cont = False
        if body:
            # the body scans in a double-quote frame: its $ reads, its
            # backslash escapes, its $( a real frame -- while a word or
            # a quote mark at the body's own level is literal text
            cmd_start, expect, in_value = False, None, False
            frames.append(['"', 0, False])
        own = len(frames) if body else 1   # the level this line may not pop
        k, n = 0, len(line)
        while k < n:
            c = line[k]
            fr = frames[-1]
            if body and len(frames) == own and c in "'\"":
                k += 1             # a body's quote marks are literal text
            elif fr[0] == "'":
                if c == "'":
                    fr[0] = None
                k += 1
            elif c == "\\":
                cont = k + 2 >= n
                k += 2
            elif fr[0] == '"' and c == '"':
                fr[0] = None
                k += 1
            elif c == "$" and fr[0] != "'":
                k, opened = _dollar_read(line, k, frames, reads, assigned,
                                         in_value, mark)
                if k < 0:
                    return None
                if opened:
                    cmd_start, expect, in_value = True, None, False
                    mark = len(assigned)
            elif fr[0] == '"':
                k += 1
            elif c in "'\"":
                fr[0] = c
                k += 1
            elif c == "#" and (k == 0 or line[k - 1] in _WORD_END):
                break
            elif c in ";|&{":
                cmd_start, expect, in_value = True, None, False
                mark = len(assigned)
                k += 1
            elif c == "(":
                if line.startswith("((", k):
                    return None      # the arithmetic command -- outside
                fr[1] += 1
                cmd_start, expect, in_value = True, None, False
                mark = len(assigned)
                k += 1
            elif c == ")":
                if fr[1] > 0:
                    fr[1] -= 1
                elif len(frames) > own:
                    fr_closed = frames.pop()
                    in_value, mark = fr_closed[2], fr_closed[3]
                cmd_start, expect = False, None
                k += 1
            elif c == "<" and line.startswith("<<", k) \
                    and not line.startswith("<<<", k):
                m = _HEREDOC_RE.match(line, k)
                if m is None:
                    cmd_start = False
                    k += 1
                else:
                    tag, dash = m.group(2), line[k + 1] == "-"
                    quoted = bool(m.group(1))
                    k = m.end()
            elif c.isascii() and (c.isalpha() or c == "_"):
                m = _NAME_RE.match(line, k)
                word = m.group(0)
                k = m.end()
                nxt = line[k:k + 2]
                is_assign = nxt == "+=" or (nxt[:1] == "=" and nxt != "==")
                if in_value:
                    continue        # an assignment value's word is no word
                if expect == "read":
                    assigned.append(word)
                elif expect == "for":
                    assigned.append(word)
                    expect, cmd_start = None, False
                elif cmd_start and is_assign:
                    assigned.append(word)
                    k += 2 if nxt == "+=" else 1
                    expect, in_value = None, True
                elif expect == "assign":
                    assigned.append(word)
                elif cmd_start:
                    if word in _ASSIGN_WORDS:
                        expect = "assign"
                    elif word in ("for", "read"):
                        expect = word
                    elif word not in _CMD_WORDS:
                        cmd_start = False
                        # the command word: what this command assigned
                        # ahead of it was a PREFIX -- it binds this
                        # command alone
                        del assigned[mark:]
            elif c.isspace():
                if in_value:
                    cmd_start, in_value = True, False
                k += 1
            else:
                if not in_value:
                    cmd_start = False
                k += 1
        if body:
            del frames[own - 1:]
    return reads, assigned


def _shell_unbound(text):
    """the sorted names a bash tool reads bare but never assigns (None
    when the text lies outside the census)"""
    got = _shell_name_census(text)
    if got is None:
        return None
    return sorted(set(got[0]) - set(got[1]) - _BASH_SPECIAL)


def _shell_name_gate(label, text, drop, name):
    """THE SHELL-NAME GATE (the r419 build's first rig run): a tool's
    first command is the strict mode and it reads no name it never
    assigns -- set -u kills the first bare read at RUNTIME, in a stretch
    no dry-run covers (the build died "BUILT: unbound variable" at its
    banner, before docker build ever ran; the ship had lost its
    set -euo pipefail and ran three times without errexit/nounset). The
    census proves itself on THIS text: dropping the tool's canonical
    line must flag exactly the dropped name"""
    first = next((ln for ln in text.split("\n")
                  if ln.strip() and not ln.startswith("#")), "")
    if first != "set -euo pipefail":
        fail("{}: the first command is {!r}, not set -euo pipefail".format(
            label, first))
    unbound = _shell_unbound(text)
    if unbound is None:
        fail("{}: an arithmetic context lies outside the name census".format(
            label))
    if unbound:
        fail("{} reads {} the tool never assigns".format(label, unbound))
    if text.count(drop) != 1:
        fail("{}: the canonical line {!r} appears {} != 1 times".format(
            label, drop, text.count(drop)))
    unbound = _shell_unbound(text.replace(drop, "", 1))
    if unbound != [name]:
        fail("the name census is VACUOUS on {}: the dropped-line mutation"
             " flags {} != [{}]".format(label, unbound, name))



# ------------------------------------------------------------ main
def main():
    c = census_load()
    nb = needle_block(c)
    ship = ship_tool(nb, c)
    assert_text = assert_content(c)
    build = build_tool(nb, c, assert_text)
    probe = probe_tool(c, assert_text)

    # 1) the six assert lists match the census exactly
    for head, want in (
        ("FORMS_AD", c["needA"]),
        ("GONE_FORMS_AD", c["GONEA"]),
        ("FORMS_DE", c["needD_carried"] + c["needD_new"]),
        ("GONE_FORMS_DE", c["GONED_carried"] + c["GONED_new"]),
        ("FORMS_TS", c["needS_carried"] + c["needS_new"]),
        ("GONE_FORMS_TS", c["GONES"]),
    ):
        rows = list_rows(_list_block(assert_text, head), head)
        if len(rows) != want:
            fail("the assert {} rows {} != the census {}".format(
                head, len(rows), want))

    # 2) the bash needles and the python rows pair by label: same class,
    #    same form (the POSIX-unescaped bytes), same count -- against the
    #    ASSEMBLED block (the carried needA/GONEA lines live only there)
    bash_needles = _bash_needles(nb)
    for tok, head in (("needA", "FORMS_AD"), ("needD", "FORMS_DE"),
                      ("needS", "FORMS_TS"), ("GONEA", "GONE_FORMS_AD"),
                      ("GONED", "GONE_FORMS_DE"), ("GONES", "GONE_FORMS_TS")):
        rows = list_rows(_list_block(assert_text, head), head)
        for row in rows:
            label, form = row[0], row[1]
            want = row[2] if len(row) == 3 else None
            if (tok, label) not in bash_needles:
                fail("the {} row {!r} has no {} bash needle".format(
                    head, label, tok))
            bcount, bform = bash_needles[(tok, label)]
            if bform != form or bcount != want:
                fail("the {} row {!r} disagrees with its bash needle"
                     " (form {!r} vs {!r}, count {} vs {})".format(
                         head, label, form, bform, want, bcount))

    # 3) the tool-pair consistency law: the needle lines byte-identical
    #    across the assembled block (carried + emitted) + the ship tool
    #    + the build tool
    emb = needle_lines(nb)
    if not emb:
        fail("the assembled needle block carries no needle lines")
    if emb != needle_lines(ship) or emb != needle_lines(build):
        fail("the ship/build needle lines are not byte-identical to"
             " the assembled block (the tool-pair consistency law)")

    # 4) the 24 markers each print exactly once; no era leftovers
    for name in MARKERS:
        n = assert_text.count('print("P74S_' + name)
        if n != 1:
            fail("the P74S_{} marker prints {} != 1 in the assert".format(name, n))
    for bad in ("P74R_", "/tmp/p74rst", "p74r_image_assert.py"):
        if bad in assert_text:
            fail("the assert text still carries {!r}".format(bad))
    for name, text in (("ship", ship), ("build", build), ("probe", probe)):
        if '"R413_' in text or '"R411_' in text or "P74O" in text:
            fail("the {} tool carries a stale gate marker".format(name))
        if "@@" in text:
            fail("the {} tool carries an unresolved sentinel".format(name))

    # 5) the fence re-extraction: the build tool's heredoc is the assert
    a = build.index(FENCE_OPEN) + len(FENCE_OPEN)
    b = build.index(FENCE_CLOSE, a)
    if build[a:b] != assert_text:
        fail("the build tool's fence does not carry the assert byte-identical")
    if build.count("ASSERT_EOF") != 2:
        fail("the build tool carries {} ASSERT_EOF bytes != 2".format(
            build.count("ASSERT_EOF")))

    # 5b) the probe pins the embedded assert's md5 exactly once (the
    #     rig-side awk extraction must reproduce these bytes) + every
    #     one of the 24 marker names exactly once (its EXPECT_MARKERS)
    am = hashlib.md5((assert_text + "\n").encode("utf-8")).hexdigest()
    if probe.count(am) != 1:
        fail("the probe pins the embedded assert's md5 {} != 1 times".format(
            probe.count(am)))
    for name in MARKERS:
        if probe.count("P74S_" + name) != 1:
            fail("the probe carries P74S_{} {} != 1 times".format(
                name, probe.count("P74S_" + name)))

    # 5c) THE PROBE-EXTRACTION GATE: the probe's awk program, REALLY
    #     run on the emitted build tool, reproduces the pinned md5
    _probe_extraction_gate(probe, build, am)
    # 5d) THE TRANSIENT-MIRROR GATE: the probe's transient rides ONLY
    #     docker-run forms the build tool itself carries (the entrypoint
    #     token + the RUN's seat statements) -- never an image-absent path
    _transient_mirror_gate(probe, build)
    # 5e) THE SHELL-NAME GATE: every tool opens with the strict mode and
    #     reads no name it never assigns (set -u kills the first bare
    #     read at RUNTIME, in a stretch no dry-run covers -- the r419
    #     build died "BUILT: unbound variable" before docker build ran;
    #     the ship had lost its strict line); each tool's own canonical
    #     dropped line replays as the census's self-mutation
    for label, text, drop, name in (
        ("the ship tool", ship, "DST=/root/build/p74stage_r419\n", "DST"),
        ("the build tool", build,
         "BUILT=$(date -u +%Y-%m-%dT%H:%M:%SZ)\n", "BUILT"),
        ("the probe tool", probe, "PDIR=/root/build/p74probe_r419\n", "PDIR"),
    ):
        _shell_name_gate(label, text, drop, name)
    # 6) the assert compiles + passes the undefined-name/redefinition face
    try:
        compile(assert_text, "p74s_image_assert.py", "exec")
    except SyntaxError as exc:
        fail("the assert text does not compile: {}".format(exc))
    proc = subprocess.run(
        [sys.executable, "-m", "ruff", "check",
         "--stdin-filename", "p74s_image_assert.py",
         "--select", "F821,F811,F841", "--output-format", "concise", "-"],
        input=assert_text.encode("utf-8"), capture_output=True)
    if proc.returncode != 0:
        fail("ruff refused the assert (rc {}): {} {}".format(
            proc.returncode, proc.stdout.decode("utf-8", "replace"),
            proc.stderr.decode("utf-8", "replace")))

    # 7) the law-8 identity scan (tracked tools carry no addresses,
    #    no usernames, no workstation temp paths)
    user = os.environ.get("USERNAME", "")
    for name, text in (("ship", ship), ("build", build), ("probe", probe)):
        if "10.20.3." in text:
            fail("the {} tool carries a rig address".format(name))
        if user and user in text:
            fail("the {} tool carries the username".format(name))
        if os.path.basename(D) in text:
            fail("the {} tool carries the temp dir name".format(name))

    # 8) write the three tools (LF-pure)
    wr(OUT_SHIP, ship)
    wr(OUT_BUILD, build)
    wr(OUT_PROBE, probe)

    # 9) THE LOCAL EMBEDDED-ASSERT DRY-RUN (14 markers, no rig contact)
    dry_run(c, assert_text)

    # 10) the derivation diffs (the r413 blobs -> the emitted tools)
    ship13 = blob_text(R419_SHA, R413_SHIP_REL)
    d = "\n".join(difflib.unified_diff(
        ship13.splitlines(), ship.splitlines(),
        fromfile="r413_ship_p74r.sh", tofile="r419_ship_p74s.sh", lineterm=""))
    wr(SHIP_DIFF, d + "\n")
    build13 = blob_text(R419_SHA, R413_BUILD_REL)
    d = "\n".join(difflib.unified_diff(
        build13.splitlines(), build.splitlines(),
        fromfile="r413_build_p74r.sh", tofile="r419_build_p74s.sh", lineterm=""))
    wr(BUILD_DIFF, d + "\n")

    # 10b) the shell census record (what the name gate saw, for the bank)
    rows = []
    for name, text in (("ship", ship), ("build", build), ("probe", probe)):
        reads, assigned = _shell_name_census(text)
        rows.append("{}: {} bare reads, {} assignments".format(
            name, len(set(reads)), len(set(assigned))))
        rows.append("  read:     " + " ".join(sorted(set(reads))))
        rows.append("  assigned: " + " ".join(sorted(set(assigned))))
    wr(SHELL_CENSUS, "\n".join(rows) + "\n")

    print("R419_MAKE_OK (ship md5 {}, build md5 {}, probe md5 {})".format(
        hashlib.md5(ship.encode("utf-8")).hexdigest(),
        hashlib.md5(build.encode("utf-8")).hexdigest(),
        hashlib.md5(probe.encode("utf-8")).hexdigest()))


if __name__ == "__main__":
    main()
