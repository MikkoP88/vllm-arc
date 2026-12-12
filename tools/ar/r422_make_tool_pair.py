#!/usr/bin/env python3
"""r422_make_tool_pair.py -- derive the r422 p74t tool trio (ship +
build + probe) from the r419 p74s trio + the r422 needle derivation.

The r397 law applied to the PAIR: the r419 trio (committed at the
fad813da content commit, the same commit the overlay pins) is the
template; every r422 change is an authored block, a counted
replace_once/replace_all, or a byte-verified slice -- never a retype.
Inputs, all banked with this leg:
  - tools/ar/r419_ship_p74s.sh + tools/ar/r419_build_p74s.sh at the
    fad813da content commit (the r419 assert rides inside the build's
    ASSERT_EOF fence -- the same bytes the r419 probe md5-pinned);
  - the r422 derivation output dir (tempfile.gettempdir()/r422derive,
    written by tools/ar/r422_derive_needles.py, committed c2e4eb69):
    census.json + emitted_bash.txt (the COMPLETE 410-pin needle
    block: no carried region, the derivation re-emitted it end to end)
    + emitted_echo.txt (the PIN_KIT_OK census line) + the eight
    py_FORMS_* / py_GONE_FORMS_* list blocks;
  - tools/ar/r422_handoffproof_p74s.py at HEAD (committed 85a4f283):
    the ASSERT-SLICE region embeds VERBATIM in the in-image assert.

The r422 delta vs the r419 pair (each change authored or replace-once):
  ship: the 3-FILE overlay law (the r421 adapter + the NEW
  sched_kv_config_handoff wheel hook + the platform _WHEEL_HOOKS
  entry); the inherited hard-gate widens to EIGHT files (the detector
  + the shadow leave the overlay, the adapter leaves the inherited
  set); the needH/needP needle functions DERIVED from the standalone
  needD body (the def-line law); the emitted needle block verbatim;
  the PIN_KIT_OK echo = the derivation's own emitted line.
  build: the p74s base refuses (built_by=r419, the ordered re-parent
  p74s->p74t / p74r->p74s); the staged delta 3 files; the base's
  detector + shadow extracted and pinned at the r418 kit md5s (they
  are inherited now); THE BASE-ERA PROOF re-authored for the
  CONVICTED era (the base adapter carries the retired FLATTENED-config
  walk loop, the base platform carries NO r421 entry, the hook file
  absent); the needle functions read the STAGED overlay for A/H/P and
  the BASE-extracted bytes for D/S; Dockerfile: the 3 cp lines, the
  p74t manifest narrative + the SEVEN-line lineage (p74p enters),
  tail -9; tail: the 5-file name-keyed awk + the p74s parent gate.
  assert: the docstring; the 3-file byte law; the EIGHT inherited
  md5s; the KHK/KPF reads; the eight census lists + the NEW FORMS_HK /
  FORMS_PF loops; the KIT_FORM census line; py_compile + the hook +
  the platform; THE LMC ENV BLOCK (AST-derived from the slice's own
  _HO_LMC_ENV dict, set before any vllm import); THE HANDOFF SLICE
  embedded verbatim after the resolver with the proof's own tail (the
  7 P74T_HANDOFF markers) before the final marker; then the global
  P74S_ -> P74T_ rename.
  probe: the 3 overlay binds; the base-era checks p74s_built_by=r419 /
  no p74t fork sha; the 32-marker census (24 carried + R421_ORDER_OK +
  the 7 slice markers, the _ho_gate print form included in the scan).

Gates (the r419 ten + the slice laws): the eight list/needle pairing
gates with THE TWO-READER LAW; the tool-pair consistency; the 32
marker singles; era-leftover scans; the fence re-extraction; the
probe's awk extraction REALLY run; the transient-mirror gate; the
shell-name gate per tool; the slice byte law (md5 against the committed
proof blob) + the proof file's own md5 pin + tracked-committed-clean;
the ambient law; the carrier-collision law; the env-block law.
"""

import ast
import difflib
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AR = os.path.join(REPO, "tools", "ar")
D = os.path.join(tempfile.gettempdir(), "r422derive")
R419_SHIP_REL = "tools/ar/r419_ship_p74s.sh"
R419_BUILD_REL = "tools/ar/r419_build_p74s.sh"
R419_GEN_REL = "tools/ar/r419_make_tool_pair.py"
R422_SHIP_REL = "tools/ar/r422_ship_p74t.sh"
R422_BUILD_REL = "tools/ar/r422_build_p74t.sh"
R422_PROBE_REL = "tools/ar/r422_probe_p74t.sh"
OUT_SHIP = os.path.join(REPO, R422_SHIP_REL)
OUT_BUILD = os.path.join(REPO, R422_BUILD_REL)
OUT_PROBE = os.path.join(REPO, R422_PROBE_REL)
DRYRUN_OUT = os.path.join(D, "p74t_dryrun.out")
SHIP_DIFF = os.path.join(D, "ship_derivation.diff")
BUILD_DIFF = os.path.join(D, "build_derivation.diff")
SHELL_CENSUS = os.path.join(D, "emitted_shell_census.txt")

# fad813da is BOTH the content pin (the r421 three-file fix) and the
# commit the r419 trio lives at -- one sha, two roles, no drift window
R422_SHA = "fad813dae7e9aa82b0123c46dc614f4a6b6a99f3"
P74S_SHA = "0646e7066dceae57a1454660de5d1b714f6371eb"
P74R_SHA = "166e69b8f10557c14e3796fff67d6f8352dff0e8"
P74Q_SHA = "5b724a4fdef693300955621df4530ac93311d148"
P74P_SHA = "c95a9744eddb61184c7d3530bd8e1e24491ee8a5"
KITF_AD = "vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py"
KITF_DE = "vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py"
KITF_TS = "vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py"
KITF_HK = "vllm_gaudi/xpu/patches/sched_kv_config_handoff.py"
KITF_PF = "vllm_gaudi/xpu/platform.py"
# the EIGHT inherited kit files (the r422 flip: the adapter leaves --
# it is an overlay file now -- and the detector + the shadow join)
INHERITED8 = (
    KITF_DE,
    KITF_TS,
    "vllm_gaudi/xpu/patches/lmcint/__init__.py",
    "vllm_gaudi/xpu/patches/lmcint/utils.py",
    "vllm_gaudi/xpu/patches/lmcache_hma_connector.py",
    "vllm_gaudi/xpu/patches/mamba_lmcache_glue.py",
    "vllm_gaudi/xpu/patches/mamba_hybrid_snap_glue.py",
    "vllm_gaudi/xpu/patches/lmc_mx_boot_gate.py",
)
KIT_PATHS11 = (KITF_AD, KITF_HK, KITF_PF) + INHERITED8
# the md5s the era gates read (the new set from the census, re-proven
# against the blobs at census_load; the OLD pair is the CONVICTED era
# the base holds)
NEW_AD_MD5 = "49f4d10b7920539151493044fbaab328"
NEW_HK_MD5 = "83b4baa183958a4e44618fa0e3c0a062"
NEW_PF_MD5 = "6dc9ad4bab035cc5955ba2454011070e"
NEW_DE_MD5 = "563832177444610436af5d15639ed46c"   # inherited p74s -> pin
NEW_TS_MD5 = "6c4dd9f4372b895a8bfa7811b3ab9619"    # inherited p74s -> pin
OLD_AD_MD5 = "1c4ae5e92f6179db074c93952d89a869"   # the p74s-era adapter
OLD_PF_MD5 = "c92d5dc2d8212f29342364b9b6120604"   # the p74s-era platform
# the four forms the era/needle gates single out as unique needles:
# the retired walk loop (the r420 wrong-slot-plan defect, GONE in the
# overlay), the platform's r421 _WHEEL_HOOKS entry (needP), and the two
# r419-era base stale forms (GONED/GONES -- the p74s base still carries
# them, the overlay does not)
WALK_LOOP_GONE = "for g_idx, group in enumerate(kv_cache_config.kv_cache_groups):"
PLATFORM_ENTRY = '("vllm.v1.engine.core", "sched_kv_config_handoff")'
REWAP_GONE = "any pitch. (r412 correction: this note originally"
TS_GONE = ("paged = _TENSOR_FROM_PTR(ptr, layer_shape, key_value.dtype, "
           "paged_memory_device)")
SERVE_MD5 = "c02fa7a2ea0b999eb6c74b3316e53ecc"
SERVE_BAK_MD5 = "3039353f870d7912c489d1ee00357833"
IMG_TAG = "vllm-arc:v0.30.0-b70-p74t"
BASE_TAG = "vllm-arc:v0.30.0-b70-p74s"

# the handoff-proof slice: the committed proof file's ASSERT-SLICE
# region embeds VERBATIM in the in-image assert (with the proof's own
# tail lines); the md5s pin the bytes the r421 leg banked green
PROOF_REL = "tools/ar/r422_handoffproof_p74s.py"
PROOF_MD5 = "cb9f6cc9561a7385ee59a3a16dff9563"
SLICE_BEG = "# ---- ASSERT-SLICE-BEGIN ----\n"
SLICE_END = "# ---- ASSERT-SLICE-END ----\n"
SLICE_MD5 = "74cf3e5b634502278455b1b2dba97a93"
PROOF_TAIL = ('assert len(_HO_MARKERS) == 7, _HO_MARKERS\n'
              'print("R422_HANDOFFPROOF_OK (markers=7 checks={} fails=0'
              ' cp0=1)".format(_HO_CHECKS), flush=True)\n')
AMBIENT = ("SP", "os", "sys", "importlib", "torch")
HO_PREFIXES = ("_ho_", "_Ho", "_HO_")

TOKENS = ("needA", "needD", "needS", "needH", "needP", "GONEA", "GONED", "GONES")
# 24 carried (the r419 set renamed) + the NEW r421 hook-order chain +
# the 7 slice handoff markers = 32
MARKERS = (
    "BYTES_OK", "INHERITED_OK", "KIT_FORM_OK", "AST_OK",
    "R398_ORDER_OK", "R400_ORDER_OK", "R402_ORDER_OK", "R405_ORDER_OK",
    "R407_ORDER_OK", "R410_ORDER_OK", "R412_ORDER_OK",
    "R418_DET_ORDER_OK", "R418_SHADOW_ORDER_OK", "R421_ORDER_OK",
    "PYCOMPILE_OK",
    "ITEMSIZE_OK", "REGISTRATION_OK", "ADAPTER_OK", "IMPORT_OK",
    "DETECTOR_OK", "PUBLISH_OK", "SHADOW_OK", "HANDSHAKE_OK",
    "IDXDTYPE_OK", "IMAGE_ASSERTS_OK",
    "HANDOFF_REG_OK", "HANDOFF_LIVEORDER_OK", "HANDOFF_ROUTE_OK",
    "HANDOFF_IDENTITY_OK", "HANDOFF_WALK_OK", "HANDOFF_LOUD_OK",
    "HANDOFF_DENSE_OK",
)
# the dry-run runs the assert cut BEFORE the import smoke: the 14
# carried §1-§5 markers + the NEW r421 hook-order chain = 15
DRYRUN_MARKERS = (
    "BYTES_OK", "INHERITED_OK", "KIT_FORM_OK", "AST_OK",
    "R398_ORDER_OK", "R400_ORDER_OK", "R402_ORDER_OK", "R405_ORDER_OK",
    "R407_ORDER_OK", "R410_ORDER_OK", "R412_ORDER_OK",
    "R418_DET_ORDER_OK", "R418_SHADOW_ORDER_OK", "R421_ORDER_OK",
    "PYCOMPILE_OK",
)
CUT = "# 6) the import smoke + the inherited chain re-proofs"
FENCE_OPEN = "cat > \"$CTX/p74t_image_assert.py\" <<'ASSERT_EOF'\n"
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
    raise SystemExit("R422_MAKE_FAIL: " + msg)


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
    MIDDLE EXCLUDES THE START MARKER: a site that means to carry its
    first line re-emits it (the r419 lesson, four silent drops)"""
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


def slice_with_head(content, start_marker, end_marker, tag):
    """slice_once for a CARRY: the returned block re-emits its own first
    line BY CONSTRUCTION. slice_once's middle excludes the start marker
    (its docstring carries the r419 lesson, four silent drops) -- and
    the r422 generator dropped four MORE, one per carry site that forgot
    (the ship's stage banner + serve-law header, the build's
    base-refuses + staged-delta headers); two were fatal (a dropped
    COMMENT header leaves its ' (...' remainder unquoted: an unclosed
    subshell whose only ')' sits inside a comment swallows the rest of
    the tool, the parse dies at the first unquoted ')', and NOTHING
    after it executes). A site that means to carry its first line comes
    through HERE; raw slice_once is for reading a block OUT (the
    readers are frozen in SLICE_READERS, the heads censused by
    _head_gate). The start marker must be a string LITERAL -- the head
    census reads it off this file's own AST"""
    mid, before, after = slice_once(content, start_marker, end_marker,
                                    False, tag)
    return start_marker + mid, before, after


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


def git_clean(rel):
    """the path is tracked AND committed-clean at HEAD (the proof file's
    bytes must be the banked ones when the generator embeds them)"""
    proc = subprocess.run(
        ["git", "-C", REPO, "ls-files", "--error-unmatch", "--", rel],
        capture_output=True)
    if proc.returncode != 0:
        fail("{} is untracked -- commit it before generating".format(rel))
    proc = subprocess.run(
        ["git", "-C", REPO, "diff", "--quiet", "HEAD", "--", rel],
        capture_output=True)
    if proc.returncode != 0:
        fail("{} differs from HEAD -- commit it before generating".format(rel))


def blob_text(sha, rel):
    text = git_bytes(["show", sha + ":" + rel]).decode("utf-8")
    if "\r" in text:
        fail("blob {}:{} carries a CR byte".format(sha[:7], rel))
    return text


def blob_md5(sha, rel):
    return hashlib.md5(git_bytes(["show", sha + ":" + rel])).hexdigest()


def blob_lines(sha, rel):
    return git_bytes(["show", sha + ":" + rel]).count(b"\n")


def emitted(name):
    p = os.path.join(D, name)
    if not os.path.isfile(p):
        fail(name + " missing -- run tools/ar/r422_derive_needles.py first")
    text = rd(p)
    if "\r" in text:
        fail(name + " carries a CR byte")
    return text


def list_rows(block, head):
    """the rows of an emitted `head = [ ... ]` block -- the +3 law skips
    '<head> = ' leaving the '[' in the body so literal_eval sees a list
    literal (an ad-hoc splitter that pre- or post-slices the bracket
    dies on the 4-space row indents)"""
    body = block[len(head) + 3:].rstrip("\n")
    return [tuple(r) for r in ast.literal_eval(body)]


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


def census_load():
    p = os.path.join(D, "census.json")
    if not os.path.isfile(p):
        fail("census.json missing -- run tools/ar/r422_derive_needles.py first")
    with open(p, encoding="utf-8") as fh:
        c = json.load(fh)
    if c["derivation"] != "r422" or c["verdict"] != "R422_DERIVE_OK":
        fail("census.json is not the r422 derivation's own verdict")
    if c["base"]["era"] != "p74s" or c["base"]["sha"] != P74S_SHA:
        fail("census base era/sha mismatch")
    if c["new"]["era"] != "p74t" or c["new"]["sha"] != R422_SHA:
        fail("census new era/sha mismatch")
    if (c["template"] != {"sha": R422_SHA, "ship": R419_SHIP_REL,
                          "build": R419_BUILD_REL}):
        fail("census template identity mismatch")
    # the base/new md5 maps re-verified against the ACTUAL git blobs
    # (a stale derivation directory refuses here, never at the rig)
    if sorted(c["base"]["md5"]) != sorted((KITF_AD, KITF_DE, KITF_TS, KITF_PF)):
        fail("the census base md5 set is not the four known files")
    if sorted(c["new"]["md5"]) != sorted((KITF_AD, KITF_HK, KITF_PF)):
        fail("the census new md5 set is not the three overlay files")
    for rel, want in c["base"]["md5"].items():
        got = blob_md5(P74S_SHA, rel)
        if got != want:
            fail("census base md5 {} {} != the committed blob {}".format(
                rel, want, got))
    for rel, want in c["new"]["md5"].items():
        got = blob_md5(R422_SHA, rel)
        if got != want:
            fail("census new md5 {} {} != the committed blob {}".format(
                rel, want, got))
    bm = c["base"]["md5"]
    nm = c["new"]["md5"]
    if (bm[KITF_AD] != OLD_AD_MD5 or bm[KITF_PF] != OLD_PF_MD5
            or nm[KITF_AD] != NEW_AD_MD5 or nm[KITF_HK] != NEW_HK_MD5
            or nm[KITF_PF] != NEW_PF_MD5):
        fail("the era md5 constants disagree with the census")
    # the inherited law: the detector + the shadow byte-unchanged from
    # the base (the p74s bytes ARE the current kit bytes)
    if bm[KITF_DE] != NEW_DE_MD5 or bm[KITF_TS] != NEW_TS_MD5:
        fail("the base's detector/shadow are not the inherited kit bytes")
    # the arithmetic identities the stale-image refusal rides on
    counts = c["counts"]
    if sorted(counts) != sorted(TOKENS):
        fail("the census counts keys are not the eight classes")
    if sum(counts.values()) != len(c["pins"]):
        fail("the census counts sum {} != the {} pins".format(
            sum(counts.values()), len(c["pins"])))
    if c["input_pins"] != 312:
        fail("the census input pin set is not the r419 312-pin block")
    if (c["adapter"]["carried"] + c["adapter"]["new"] + c["adapter"]["remainder"]
            != counts["needA"]):
        fail("the adapter sub-census does not add up to needA")
    if c["hook"]["curated"] + c["hook"]["remainder"] != counts["needH"]:
        fail("the hook sub-census does not add up to needH")
    if (c["platform"]["entries"] + c["platform"]["route_forms"]
            != counts["needP"]):
        fail("the platform sub-census does not add up to needP")
    if (c["adapter"]["carried"] != 201 or c["adapter"]["new"] != 19
            or c["adapter"]["remainder"] != 17):
        fail("the adapter carry census drifted from the banked derivation")
    # THE TWO-READER LAW as a gate: the ship's grep -cF counts MATCHING
    # LINES (ln) and the in-image assert's str.count counts OCCURRENCES
    # (on); the census records both for every pin, and THIS set has 0
    # divergences -- a future pin that legitimately diverges must flip
    # this gate consciously, never silently
    gone_kinds = ("GONEA", "GONED", "GONES")
    for pin in c["pins"]:
        if pin["kind"] not in TOKENS:
            fail("a census pin carries an unknown class {!r}".format(pin["kind"]))
        if pin["kind"] in gone_kinds:
            if pin["ln"] != 0 or pin["on"] != 0:
                fail("a GONE pin carries a nonzero reader count: {!r}".format(pin))
        elif pin["ln"] != pin["on"]:
            fail("a pin diverges under the two-reader law (ln {} vs on {}):"
                 " {!r}".format(pin["ln"], pin["on"], pin["label"]))
    return c


def needle_block(c):
    """the r422 block is the derivation's OWN complete emission (no
    carried region: emitted_bash.txt re-emitted the whole r419 block
    against the actual fad813da bytes)"""
    block = emitted("emitted_bash.txt")
    if not block.startswith("needA "):
        fail("emitted_bash.txt does not open at the first needA needle")
    if not block.endswith("\n"):
        fail("emitted_bash.txt does not end on a newline")
    got = census_block(block)
    want = dict(c["counts"])
    if got != want:
        fail("the needle block census {} != the derivation {}".format(got, want))
    total = sum(got.values())
    if total != len(c["pins"]):
        fail("the needle block carries {} pins != {}".format(total, len(c["pins"])))
    # the era/needle uniqueness laws: the base-era proof's forms are
    # derivation-proven needles of the emitted block (a hand-typed grep
    # that misses the block would gate on nothing). The comparison is
    # SHLEX-PARSED, never a raw substring scan: the platform entry form
    # carries embedded double quotes, which the emitter bash-escapes
    # (\"vllm.v1.engine.core\"...) -- the raw bytes of the line are NOT
    # the form, and a substring check would count 0 and gate on
    # nothing
    parsed = _bash_needles(block)
    for form, token in ((WALK_LOOP_GONE, "GONEA"), (PLATFORM_ENTRY, "needP"),
                       (REWAP_GONE, "GONED"), (TS_GONE, "GONES")):
        hits = [label for (tok, label), (cnt, frm) in parsed.items()
                if tok == token and frm == form]
        if len(hits) != 1:
            fail("the era form is not a unique {} needle: {!r} (labels:"
                 " {})".format(token, form, hits))
    return block


# ---------------- the ship tool ----------------

SHIP_HEAD = """#!/bin/bash
# r422_ship_p74t.sh -- ship the P7.7 r421-fix image delta to the rig:
# vllm-arc:v0.30.0-b70-p74t = p74s + the 3-FILE overlay (the r421
# adapter + the NEW sched_kv_config_handoff wheel hook + the platform
# _WHEEL_HOOKS entry) of the fad813da content commit (PR #408, the
# r421 wrong-slot-plan fix -- the ONLY vllm_gaudi bytes that differ
# from the p74s content commit 0646e706):
#   - r421 THE WRONG-SLOT-PLAN FIX (convicted on the REAL scheduler
#     offline, tools/ar/r421_derive_oracle.py + the r422 handoff proof,
#     64/64): upstream v0.30.0's generate_scheduler_kv_cache_config
#     deep-copies the worker KVCacheConfig and FLATTENS every
#     UniformTypeKVCacheSpecs wrapper group to its FIRST per-layer
#     spec -- on qwen4 the group-5 wrapper over the 22 per-layer
#     attention specs has the 11 compressed idx MLAAttentionSpec
#     members first, so the scheduler config carries group 5 as a
#     bare idx spec, the adapter's scheduler-role walk takes the
#     plain-idx arm, _fa_group_idx stays at its MAMBA group-0
#     initializer and the slot formula reads the WRONG TABLE: 174 of
#     368 attention events per rank on the request's GDN rows, 194 on
#     the null block 0, NOT ONE on a block the request holds (the
#     r420 p2-SALAD + 0-of-1536 MTP acceptance over a byte-true
#     seam -- the plan wrong, the transfer faithful).
#   - THE FIX: the NEW wheel hook sched_kv_config_handoff wraps
#     generate_scheduler_kv_cache_config on vllm.v1.engine.core, lets
#     the upstream flatten STAND and attaches the ORIGINAL unflattened
#     worker config as arc_worker_kv_cache_config (NOT a backport of
#     43c1db8c, first released v0.35.0); one _WHEEL_HOOKS entry in
#     platform.py; the adapter's scheduler-role walk reads the handoff
#     and FAILS LOUD at boot on the unhooked flatten -- all 368 events
#     onto the request's REAL fa-group rows.
#   - Kit: the adapter 5431 -> 5514 lines (md5 1c4ae5e9 -> 49f4d10b);
#     the NEW hook 99 lines (md5 83b4baa1); the platform +1 entry
#     (md5 c92d5dc2 -> 6dc9ad4b). Bank results/2026-12-12-p77-r421-
#     sched-slotplan/, PR #408; the offline proof tools/ar/
#     r422_handoffproof_p74s.py 47/47.
# This ship re-proves the overlay set per the r397 law (DERIVED, never
# asserted): tools/ar/r422_derive_needles.py re-derived the r419
# 312-pin block against the actual fad813da bytes + the r421 fix:
#     410 pins = 383 positive [adapter 237: 201 carried byte-exact +
#     19 NEW r421 + 17 coverage-remainder; hook 37: 26 curated + 11
#     surface-remainder; platform 24: the 11-entry _WHEEL_HOOKS AST
#     census incl. the r421 entry + 13 installer-route forms; detector
#     47; shadow 38] + 27 stale GONE [adapter 17: the 16 r419-era + the
#     retired p74s FLATTENED-config walk loop; detector 9; shadow 1];
#     THE TWO-READER LAW new at r422: grep -cF counts MATCHING LINES,
#     str.count counts OCCURRENCES, every pin carries both numbers and
#     this set has 0 divergences; the stale-image refusal MECHANICAL
#     and two-sided on every old era (p74q 120 missing + 5 stale,
#     p74r 102 + 4, p74s 67 + 1 -- the retired walk loop).
# The overlay keeps the 3-FILE form: the DELTA gate names exactly the
# adapter + the hook + the platform and the inherited hard-gate
# widens to EIGHT files (the detector + the shadow leave the overlay
# -- they ARE the p74s kit bytes now -- re-proven in-image on 8 md5s).
# The PRE-BUILD PROBE is standing (the r419 pattern): the FULL
# in-image assert (all 32 markers) runs on the p74s base with the
# staged overlay bind-mounted read-only BEFORE the image build; the
# build gates on its ok-marker; every ship DELETES the marker.
# Provenance/laws: the overlay follows the r300 staged-delta pattern
# (a CONTENT pin, never a HEAD pin). WORKING CANDIDATE, not a
# certificate (law 11). Then probe + build in SEPARATE ssh calls:
#   ARC_RIG=root@<rig> tools/ar/r422_ship_p74t.sh
#   ssh rig: nohup setsid bash /root/build/r422_probe_p74t.sh \\
#     > /root/build/p74t_r422_probe.log 2>&1 &
#   ssh rig: (after the probe prints R422_PROBE_OK) nohup setsid \\
#     bash /root/build/r422_build_p74t.sh \\
#     > /root/build/p74t_r422_build.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/p74stage_r422
R422_SHA=fad813dae7e9aa82b0123c46dc614f4a6b6a99f3
P74S_SHA=0646e7066dceae57a1454660de5d1b714f6371eb
KITF_AD=vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py
KITF_HK=vllm_gaudi/xpu/patches/sched_kv_config_handoff.py
KITF_PF=vllm_gaudi/xpu/platform.py
KITF_DE=vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py
KITF_TS=vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py
SERVE_MD5=c02fa7a2ea0b999eb6c74b3316e53ecc   # the rig-side r386 build pin
SERVE_BAK_MD5=3039353f870d7912c489d1ee00357833  # the rig-side r383 backup
NEW_AD_MD5=49f4d10b7920539151493044fbaab328   # the r421 kit adapter (fad813da, 5514 lines)
NEW_HK_MD5=83b4baa183958a4e44618fa0e3c0a062   # the NEW r421 wheel hook (fad813da, 99 lines)
NEW_PF_MD5=6dc9ad4bab035cc5955ba2454011070e   # the r421 platform (+1 _WHEEL_HOOKS entry)
NEW_DE_MD5=563832177444610436af5d15639ed46c   # the r418 kit detector (INHERITED, the p74s bytes)
NEW_TS_MD5=6c4dd9f4372b895a8bfa7811b3ab9619   # the r418 kit shadow (INHERITED, the p74s bytes)

"""

SHIP_BANNER = ("""echo "== r422 P7.7 r421-fix ship (the 3-file overlay [the r421 adapter + the NEW """
"""sched_kv_config_handoff wheel hook + the platform _WHEEL_HOOKS entry] + the build runner + the PRE-BUILD """
"""probe runner; the serve build UNCHANGED, verified in place)"
""")

SHIP_GATES = ("""# content-pin, never HEAD-pin (the r300 law); the six shipped files
# TRACKED-COMMITTED-CLEAN: ls-files first (git diff --quiet is
# vacuous for an untracked path -- the existence-only gate class),
# then HEAD (a staged-but-uncommitted tool must refuse), then the pin
for f in "$KITF_AD" "$KITF_HK" "$KITF_PF" tools/ar/r422_ship_p74t.sh \\
         tools/ar/r422_build_p74t.sh tools/ar/r422_probe_p74t.sh; do
  [ -f "$REPO/$f" ] || { echo "R422_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" ls-files --error-unmatch -- "$f" >/dev/null 2>&1 \\
    || { echo "R422_SHIP_REFUSED ($f untracked -- commit first)"; exit 1; }
  git -C "$REPO" diff --quiet HEAD -- "$f" \\
    || { echo "R422_SHIP_REFUSED ($f differs from HEAD -- commit first)"; exit 1; }
done
for f in "$KITF_AD" "$KITF_HK" "$KITF_PF"; do
  git -C "$REPO" diff --quiet "$R422_SHA" -- "$f" \\
    || { echo "R422_SHIP_REFUSED ($f differs from the content commit $R422_SHA)"; exit 1; }
done
# the 3-file overlay law, hard-gated: the vllm_gaudi delta from the
# p74s content commit to the pin names EXACTLY the r421 adapter + the
# NEW wheel hook + the platform entry (the detector + the shadow +
# the 6 other kit files are the inherited set -- byte-unchanged,
# re-proven in-image on 8 md5s)
DELTA_N=$(git -C "$REPO" diff --name-only "$P74S_SHA" "$R422_SHA" -- vllm_gaudi/ | wc -l)
[ "$DELTA_N" = "3" ] \\
  || { echo "R422_SHIP_REFUSED (the p74s->pin vllm_gaudi delta names $DELTA_N files, expected exactly 3)"; exit 1; }
DELTA_F=$(git -C "$REPO" diff --name-only "$P74S_SHA" "$R422_SHA" -- vllm_gaudi/ | sort | tr '\\n' ' ')
[ "$DELTA_F" = "$KITF_AD $KITF_HK $KITF_PF " ] \\
  || { echo "R422_SHIP_REFUSED (the delta files are '$DELTA_F', expected exactly '$KITF_AD $KITF_HK $KITF_PF """
"""')"; exit 1; }
git -C "$REPO" diff --quiet "$P74S_SHA" "$R422_SHA" -- \\
  vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py \\
  vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py \\
  vllm_gaudi/xpu/patches/lmcint/__init__.py \\
  vllm_gaudi/xpu/patches/lmcint/utils.py \\
  vllm_gaudi/xpu/patches/lmcache_hma_connector.py \\
  vllm_gaudi/xpu/patches/mamba_lmcache_glue.py \\
  vllm_gaudi/xpu/patches/mamba_hybrid_snap_glue.py \\
  vllm_gaudi/xpu/patches/lmc_mx_boot_gate.py \\
  || { echo "R422_SHIP_REFUSED (an inherited kit file drifted p74s->pin -- the overlay is 3 files)"; exit 1; }
echo "R422_DELTA_OK (p74s $P74S_SHA -> pin $R422_SHA: exactly 3 vllm_gaudi files, the r421 adapter + the NEW """
"""wheel hook + the platform entry -- the detector + the shadow + the 6 other kit files byte-unchanged, the """
"""detector + the shadow now inherited p74s bytes)"

""")

SHIP_NEEDLE_COMMENT = """# the pinned kit must really carry the CONVERGED repair set + THE R421
# WRONG-SLOT-PLAN FIX: every instrument byte-form at its expected
# count (THE TWO-READER LAW: this grep -cF block counts MATCHING
# LINES, the in-image assert's str.count counts OCCURRENCES -- the
# derivation records both numbers per pin, and the two agree on every
# pin of this set) + the r419-era AND the retired p74s FLATTENED-config
# walk loop adapter forms AND the p74p/p74q/p74r-era detector forms AND
# the convicted p74r shadow line PROVEN GONE (byte-form keys, the
# r363b law -- the same set the build's in-image assert re-proves on
# the installed bytes; the set was DERIVED against the ACTUAL
# fad813da bytes by tools/ar/r422_derive_needles.py, committed
# c2e4eb69: the -U0 hunks rebuild the new adapter byte-exact from the
# old, all 36 added code lines pinned, the 8 cross-file wiring laws
# verified, the stale-image refusal proven two-sided on p74q/p74r/p74s)
PIN_AD=$(git -C "$REPO" show "$R422_SHA:$KITF_AD")
PIN_HK=$(git -C "$REPO" show "$R422_SHA:$KITF_HK")
PIN_PF=$(git -C "$REPO" show "$R422_SHA:$KITF_PF")
PIN_DE=$(git -C "$REPO" show "$R422_SHA:$KITF_DE")
PIN_TS=$(git -C "$REPO" show "$R422_SHA:$KITF_TS")
"""


def ship_needle_functions():
    """the eight needle functions: the six carried verbatim (R419_ ->
    R422_ refusal renames only) + needH/needP DERIVED from the
    standalone needD body (the def-line law: derive from the STANDALONE
    function so the rename can never touch needA/needD themselves).
    The r419 layout: needA + needD + needS contiguous, then GONEA +
    GONED + GONES, then the invocation block."""
    ship = blob_text(R422_SHA, R419_SHIP_REL)
    mid, _, _ = slice_once(
        ship, "needA() {", "GONEA() {", False, "the needA+needD+needS region")
    mid = replace_all(mid, "R419_SHIP_REFUSED", "R422_SHIP_REFUSED", 3,
                      "the need trio refusals")
    funcs_need = "needA() {" + mid
    mid, _, _ = slice_once(
        ship, "GONEA() {", "\n\nneedA 1 ", False,
        "the GONEA+GONED+GONES region")
    mid = replace_all(mid, "R419_SHIP_REFUSED", "R422_SHIP_REFUSED", 3,
                      "the GONE trio refusals")
    funcs_gone = "GONEA() {" + mid
    # the standalone needD body (the derivation source for needH/needP)
    needd, _, _ = slice_once(
        ship, "needD() {", "needS() {", False, "the standalone needD")
    if needd.count("R419_SHIP_REFUSED") != 1 or needd.count("$PIN_DE") != 1:
        fail("the standalone needD body does not carry its own seat tokens")

    def _derive(src_mid, def_name, pin_var, noun, tag):
        body = replace_all(src_mid, "R419_SHIP_REFUSED", "R422_SHIP_REFUSED",
                           1, tag + " refusal")
        body = replace_once(body, '"$PIN_DE"', '"$' + pin_var + '"',
                            tag + " pin var")
        body = replace_once(body, "pinned detector form wrong", noun,
                            tag + " refusal noun")
        body = replace_once(body, "# needD <count> <form> <label>",
                            "# {} <count> <form> <label>".format(def_name),
                            tag + " comment line")
        fn = "{}() {{".format(def_name) + body
        if "needD" in fn:
            fail(tag + " still carries the source def name (the def-line law)")
        return fn

    needh = _derive(needd, "needH", "PIN_HK", "pinned hook form wrong",
                    "needH")
    needp = _derive(needd, "needP", "PIN_PF", "pinned platform form wrong",
                    "needP")
    return funcs_need + needh + needp + funcs_gone


SHIP_TARBALL = ("""TARBALL="$DST/p74t_delta_r422.tar"
LOCAL_TB=$(mktemp -d)/p74t_delta_r422.tar
# -o BEFORE the -- pathspec separator (the r357 archive-order law)
git -C "$REPO" archive --format=tar -o "$LOCAL_TB" "$R422_SHA" -- "$KITF_AD" "$KITF_HK" "$KITF_PF"
NFILES=$(git -C "$REPO" archive --format=tar "$R422_SHA" -- "$KITF_AD" "$KITF_HK" "$KITF_PF" | tar -tf - | """
"""grep -vc '/$')
[ "$NFILES" = "3" ] \\
  || { echo "R422_SHIP_REFUSED (archive carries $NFILES files, expected 3)"; exit 1; }
TMD5=$(md5sum "$LOCAL_TB" | cut -d' ' -f1)

""")

SHIP_TAIL_NEW = ("""echo "R422_SERVE_MD5 $SERVE_MD5 (the r386 serve build -- UNCHANGED this rung)"
echo "R422_AD_MD5 $NEW_AD_MD5 (the r421 kit adapter at the content pin)"
echo "R422_HK_MD5 $NEW_HK_MD5 (the NEW r421 wheel hook at the content pin)"
echo "R422_PF_MD5 $NEW_PF_MD5 (the r421 platform, +1 _WHEEL_HOOKS entry, at the content pin)"
echo "R422_DE_MD5 $NEW_DE_MD5 (the r418 kit detector -- INHERITED, the p74s bytes)"
echo "R422_TS_MD5 $NEW_TS_MD5 (the r418 kit shadow -- INHERITED, the p74s bytes)"
echo "R422_SHIPPED $DST (3 files, tar md5 $TMD5)"
echo "R422_NEXT: the PRE-BUILD PROBE in a SEPARATE ssh call:"
echo "  ssh rig: nohup setsid bash /root/build/r422_probe_p74t.sh \\\\"
echo "    > /root/build/p74t_r422_probe.log 2>&1 &"
echo "  (poll for R422_PROBE_OK; the probe runs the byte-identical assert on the p74s base + the read-only """
"""overlay: --network none, no GPU, no engine boot)"
echo "  then the BUILD in a SEPARATE ssh call: nohup setsid bash /root/build/r422_build_p74t.sh > """
"""/root/build/p74t_r422_build.log 2>&1 & (poll for R422_DONE)"
echo "  then the r422 LIVE cell-C re-leg on THIS image (a separate leg: the PRESENCE gates [arc r421: """
"""generate_scheduler_kv_cache_config wrapped + LMCache scheduler walk source=handoff (fa_gidx=5 fa_gidxs=[5] """
"""idx_layers=11) in the EngineCore process only] + the ABSENCE gates [the r421 fail-loud ValueError, the r418 """
"""unregistered-fallback line, any wheel-hook FAILED line] + the FM overlay through the REGISTERED view + no """
"""null-block attention label + the score-level identity contract + the MTP acceptance discriminator + the """
"""EXTHR pattern), then the LIVE dense-lane walk-line gate, then the per-lane LMC matrix, then the dense """
"""qwen3.8 churn-cell load proof, then the NEW gemma LMC leg."
echo "R422_DONE_SHIP"
""")


def ship_tail_carry():
    """the md5 verify ladder carried from the r419 tail (the rig-side
    verify in separate ssh calls -- the ssh-ship-race law), through
    the PROBE_MD5 echo; the SERVE/AD/HK/PF/DE/TS + SHIPPED/NEXT/DONE
    echoes are authored for the r422 era"""
    ship = blob_text(R422_SHA, R419_SHIP_REL)
    tail, _, _ = slice_with_head(
        ship, 'echo "== shipping (md5 verified in separate ssh calls)"',
        '\necho "R419_SERVE_MD5', "the ship tail ladder")
    tail = replace_all(tail, "R419_", "R422_", 7, "the tail markers")
    tail = replace_all(tail, "p74s_delta_r419.tar", "p74t_delta_r422.tar", 5,
                       "the tarball name")
    tail = replace_once(tail, "rm -f $DST/p74s_probe_ok",
                        "rm -f $DST/p74t_probe_ok", "the probe marker name")
    tail = replace_all(tail, "r419_build_p74s.sh", "r422_build_p74t.sh", 5,
                       "the build tool name")
    tail = replace_all(tail, "r419_probe_p74s.sh", "r422_probe_p74t.sh", 5,
                       "the probe tool name")
    return tail


def ship_serve_carry():
    ship = blob_text(R422_SHA, R419_SHIP_REL)
    serve, _, _ = slice_with_head(
        ship, "# the serve build law, RIG-SIDE", "\nTARBALL=",
        "the serve block")
    serve = replace_all(serve, "R419_", "R422_", 3, "the serve block tags")
    return serve


def ship_tool(c, block, echo):
    """assemble the r422 ship; the needle block + the PIN_KIT_OK echo
    are the derivation's OWN emissions (never re-typed)"""
    text = (SHIP_HEAD + SHIP_BANNER + SHIP_GATES + SHIP_NEEDLE_COMMENT
            + ship_needle_functions() + "\n" + block + "\n\n" + echo
            + "\n\n" + ship_serve_carry() + "\n" + SHIP_TARBALL
            + ship_tail_carry() + "\n" + SHIP_TAIL_NEW)
    # the era-leftover law: no r419-era token may survive in the ship
    # 'print("P74S_' not the bare 'P74S_': the ship legitimately binds
    # P74S_SHA (the p74s content parent the DELTA gate reads)
    for bad in ("R419_", "R413_", "r419_ship", "r419_build", "r419_probe",
                "p74s_delta", "p74s_probe_ok", "p74stage_r419",
                'print("P74S_', "P74R_TAG", "p74s_image_assert"):
        if bad in text:
            i = text.index(bad)
            fail("the ship carries the r419-era token {!r} at {!r}".format(
                bad, text[max(0, i - 60):i + 60]))
    # the needle census over the FINAL text: the block is the only seat
    # of the class tokens at line starts after the function defs
    got = census_block(block)
    if got != dict(c["counts"]):
        fail("the ship needle census drifted")
    # the def census: all eight functions defined exactly once
    for tok in TOKENS:
        if text.count("\n{}() {{".format(tok)) + text.startswith(
                "{}() {{".format(tok)) != 1:
            fail("the ship defines {} not exactly once".format(tok))
    # the tarball + probe marker + DST renames all landed
    for needle, want in (("p74t_delta_r422.tar", 7),
                         ("p74t_probe_ok", 1),
                         ("p74stage_r422", 1),
                         ("R422_SHIP_REFUSED", 15),
                         ("R422_DELTA_OK", 1),
                         ("R422_PIN_KIT_OK", 1),
                         ("R422_DONE_SHIP", 1)):
        n = text.count(needle)
        if n != want:
            fail("the ship carries {} x{} != {}".format(needle, n, want))
    return text


# ---------------- the build tool ----------------

BUILD_HEAD = """#!/bin/bash
# r422_build_p74t.sh -- build the P7.7 R421-FIX CANDIDATE image:
# vllm-arc:v0.30.0-b70-p74t = p74s + the 3-FILE overlay (the r421
# adapter + the NEW sched_kv_config_handoff wheel hook + the platform
# _WHEEL_HOOKS entry) of the fad813da content commit (PR #408, the
# r421 wrong-slot-plan fix). The build:
#   - refuses on a wrong-era base (the manifest must carry
#     p74s_built_by=r419 + p74s_fork_sha=0646e706, never a p74t sha);
#   - refuses without the PRE-BUILD PROBE's ok-marker for THIS
#     tarball md5 + THIS build-runner md5 (the r419 probe-gate law);
#   - THE BASE-ERA PROOF: the base's installed adapter is the
#     CONVICTED bytes (md5 1c4ae5e9, still carrying the retired
#     FLATTENED-config walk loop), the base's platform carries NO
#     r421 _WHEEL_HOOKS entry (md5 c92d5dc2), the hook file ABSENT,
#     and the detector + the shadow at the inherited r418 kit md5s --
#     the exact starting state the r421 conviction + the overlay
#     delta assume;
#   - the 410-pin needle preflight on the EXTRACTED bytes (the
#     derivation's own emission, byte-identical to the ship's block;
#     the adapter/hook/platform needles read the STAGED overlay, the
#     detector/shadow needles read the BASE-extracted bytes);
#   - the in-image assert inside the docker RUN (all 32 markers:
#     the carried r419 sections + THE R421 HOOK-ORDER CHAIN + THE
#     HANDOFF SLICE -- the offline proof's own 47-check slice
#     embedded verbatim) + the 8-line lineage manifest;
#   - the installed-kit SET verify (5 files, name-keyed) + THE
#     POST-BUILD INSTALLED-BYTES ASSERT RE-RUN (no cp: the image's
#     OWN bytes must pass the same staged assert in a transient
#     --network none container)
# WORKING CANDIDATE, not a certificate (law 11). Run AFTER the
# probe printed R422_PROBE_OK, in a SEPARATE ssh call:
#   nohup setsid bash /root/build/r422_build_p74t.sh \\
#     > /root/build/p74t_r422_build.log 2>&1 &
set -euo pipefail
R=/root/build
CTX=$R/p74tctx_r422
STAGE=$R/p74stage_r422
IMG=vllm-arc:v0.30.0-b70-p74t
BASE=vllm-arc:v0.30.0-b70-p74s
FORK_SHA=fad813dae7e9aa82b0123c46dc614f4a6b6a99f3
P74S_SHA=0646e7066dceae57a1454660de5d1b714f6371eb
P74R_SHA=166e69b8f10557c14e3796fff67d6f8352dff0e8
P74Q_SHA=5b724a4fdef693300955621df4530ac93311d148
P74P_SHA=c95a9744eddb61184c7d3530bd8e1e24491ee8a5
KITF_AD=vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py
KITF_HK=vllm_gaudi/xpu/patches/sched_kv_config_handoff.py
KITF_PF=vllm_gaudi/xpu/platform.py
KITF_DE=vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py
KITF_TS=vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py
NEW_AD_MD5=49f4d10b7920539151493044fbaab328   # the r421 kit adapter (fad813da, 5514 lines)
NEW_HK_MD5=83b4baa183958a4e44618fa0e3c0a062   # the NEW r421 wheel hook (fad813da, 99 lines)
NEW_PF_MD5=6dc9ad4bab035cc5955ba2454011070e   # the r421 platform (+1 _WHEEL_HOOKS entry)
NEW_DE_MD5=563832177444610436af5d15639ed46c   # the r418 kit detector (INHERITED, the p74s bytes)
NEW_TS_MD5=6c4dd9f4372b895a8bfa7811b3ab9619   # the r418 kit shadow (INHERITED, the p74s bytes)
OLD_AD_MD5=1c4ae5e92f6179db074c93952d89a869   # the p74s-era adapter (THE BASE-ERA PROOF pin: the CONVICTED bytes)
OLD_PF_MD5=c92d5dc2d8212f29342364b9b6120604   # the p74s-era platform (NO r421 entry)
WALK_LOOP='for g_idx, group in enumerate(kv_cache_config.kv_cache_groups):'
HOOK_ENTRY='("vllm.v1.engine.core", "sched_kv_config_handoff")'

"""


def build_base_refuses():
    """the base image refuses, carried from the r419 text with the
    ORDERED RE-PARENT: the image era (p74s_fork_sha -> p74t_fork_sha)
    FIRST, then the base era (p74r_* -> p74s_*) -- the reverse order
    would rename the newly-written base tokens a second time"""
    b = blob_text(R422_SHA, R419_BUILD_REL)
    mid, _, _ = slice_with_head(b, "# --- base image refuses:",
                                "# --- staged delta refuses", "the base refuses")
    mid = replace_all(mid, "p74s_fork_sha", "p74t_fork_sha", 2, "the image tag")
    mid = replace_once(mid, "P74S_TAG", "P74T_TAG", "the unexpected-tag marker")
    mid = replace_all(mid, "p74r_fork_sha", "p74s_fork_sha", 2, "the base tag")
    mid = replace_once(mid, "$P74R_SHA", "$P74S_SHA", "the base sha var")
    mid = replace_all(mid, "p74r_built_by", "p74s_built_by", 2, "the base built_by")
    mid = replace_once(mid, "p74s_built_by=r413", "p74s_built_by=r419",
                       "the base built_by value")
    mid = replace_all(mid, "p74r", "p74s", 3, "the bare base era mentions")
    mid = replace_all(mid, "166e69b8", "0646e706", 2, "the base content sha")
    mid = replace_all(mid, "R419_", "R422_", 6, "the base-block markers")
    mid = replace_once(mid, "BASE_NOT_R413_BUILT", "BASE_NOT_R419_BUILT",
                       "the built_by marker")
    return mid + "\n"


def build_staged_delta():
    b = blob_text(R422_SHA, R419_BUILD_REL)
    mid, _, _ = slice_with_head(b, "# --- staged delta refuses",
                                "# --- build context", "the staged delta")
    mid = replace_all(mid, "R419_", "R422_", 4, "the staged-delta markers")
    mid = replace_all(mid, "p74s_delta_r419.tar", "p74t_delta_r422.tar", 4,
                      "the tarball name")
    mid = replace_once(mid, "(the r419 ship step)", "(the r422 ship step)",
                       "the step comment")
    mid = replace_once(mid, "r419_ship_p74s.sh", "r422_ship_p74t.sh",
                       "the no-tarball hint's ship-tool name")
    return mid + "\n"


BUILD_CTX = ("""# --- build context: extract the committed bytes + the md5 manifest
rm -rf "$CTX"
mkdir -p "$CTX"
tar -xf "$STAGE/p74t_delta_r422.tar" -C "$CTX"
[ -f "$CTX/$KITF_AD" ] \\
  || { echo "R422_EXTRACT_MISSING $KITF_AD"; exit 1; }
[ -f "$CTX/$KITF_HK" ] \\
  || { echo "R422_EXTRACT_MISSING $KITF_HK"; exit 1; }
[ -f "$CTX/$KITF_PF" ] \\
  || { echo "R422_EXTRACT_MISSING $KITF_PF"; exit 1; }
NCTX=$(find "$CTX/vllm_gaudi" -type f | wc -l)
[ "$NCTX" = "3" ] \\
  || { echo "R422_EXTRACT_UNEXPECTED ($NCTX files -- the overlay is 3 files)"; exit 1; }
( cd "$CTX" && md5sum "$KITF_AD" "$KITF_HK" "$KITF_PF" ) > "$CTX/overlay.md5"
[ "$(wc -l < "$CTX/overlay.md5")" = "3" ] \\
  || { echo "R422_OVERLAY_MANIFEST_LEN ($(wc -l < "$CTX/overlay.md5")) != 3"; exit 1; }
STAGE_AD_MD5=$(awk -v p="$KITF_AD" '$2 == p {print $1}' "$CTX/overlay.md5")
STAGE_HK_MD5=$(awk -v p="$KITF_HK" '$2 == p {print $1}' "$CTX/overlay.md5")
STAGE_PF_MD5=$(awk -v p="$KITF_PF" '$2 == p {print $1}' "$CTX/overlay.md5")
[ "$STAGE_AD_MD5" = "$NEW_AD_MD5" ] \\
  || { echo "R422_STAGE_AD_MD5_WRONG (extracted $STAGE_AD_MD5 != the r421 adapter" \\
         "$NEW_AD_MD5 -- the tarball is not the fad813da bytes)"; exit 1; }
[ "$STAGE_HK_MD5" = "$NEW_HK_MD5" ] \\
  || { echo "R422_STAGE_HK_MD5_WRONG (extracted $STAGE_HK_MD5 != the r421 wheel hook" \\
         "$NEW_HK_MD5 -- the tarball is not the fad813da bytes)"; exit 1; }
[ "$STAGE_PF_MD5" = "$NEW_PF_MD5" ] \\
  || { echo "R422_STAGE_PF_MD5_WRONG (extracted $STAGE_PF_MD5 != the r421 platform" \\
         "$NEW_PF_MD5 -- the tarball is not the fad813da bytes)"; exit 1; }
# --- THE BASE-ERA PROOF: the p74s base holds the CONVICTED bytes --
# --- the exact starting state the r421 conviction + the overlay's
# --- delta assume (the base adapter CARRIES the retired FLATTENED-
# --- config walk loop the r421 fix retires; the base platform
# --- carries NO r421 _WHEEL_HOOKS entry; the hook file ABSENT; the
# -- detector + the shadow at the inherited r418 kit md5s the needle
# --- preflight reads below)
docker run --rm --entrypoint /bin/bash "$BASE" -c \\
  'cat /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py' \\
  > "$CTX/base_adapter.py"
BASE_AD_MD5=$(md5sum "$CTX/base_adapter.py" | cut -d' ' -f1)
[ "$BASE_AD_MD5" = "$OLD_AD_MD5" ] \\
  || { echo "R422_BASE_ERA_MISMATCH (the p74s base's installed adapter" \\
         "$BASE_AD_MD5 != the convicted p74s bytes $OLD_AD_MD5 -- the era" \\
         "assumption broke)"; exit 1; }
NG=$(grep -cF -- "$WALK_LOOP" "$CTX/base_adapter.py" || true)
[ "$NG" = "1" ] \\
  || { echo "R422_BASE_ERA_MISMATCH (the base adapter's retired FLATTENED-config walk loop count=$NG != 1 -- """
"""the base is not the convicted era)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$BASE" -c \\
  'cat /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py' \\
  > "$CTX/base_detector.py"
BASE_DE_MD5=$(md5sum "$CTX/base_detector.py" | cut -d' ' -f1)
[ "$BASE_DE_MD5" = "$NEW_DE_MD5" ] \\
  || { echo "R422_BASE_ERA_MISMATCH (the p74s base's installed detector" \\
         "$BASE_DE_MD5 != the inherited r418 kit $NEW_DE_MD5 -- the era" \\
         "assumption broke)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$BASE" -c \\
  'cat /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py' \\
  > "$CTX/base_shadow.py"
BASE_TS_MD5=$(md5sum "$CTX/base_shadow.py" | cut -d' ' -f1)
[ "$BASE_TS_MD5" = "$NEW_TS_MD5" ] \\
  || { echo "R422_BASE_ERA_MISMATCH (the p74s base's installed shadow" \\
         "$BASE_TS_MD5 != the inherited r418 kit $NEW_TS_MD5 -- the era" \\
         "assumption broke)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$BASE" -c \\
  'cat /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/platform.py' \\
  > "$CTX/base_platform.py"
BASE_PF_MD5=$(md5sum "$CTX/base_platform.py" | cut -d' ' -f1)
[ "$BASE_PF_MD5" = "$OLD_PF_MD5" ] \\
  || { echo "R422_BASE_ERA_MISMATCH (the p74s base's installed platform" \\
         "$BASE_PF_MD5 != the pre-r421 platform $OLD_PF_MD5 -- the era" \\
         "assumption broke)"; exit 1; }
NG=$(grep -cF -- "$HOOK_ENTRY" "$CTX/base_platform.py" || true)
[ "$NG" = "0" ] \\
  || { echo "R422_BASE_ERA_MISMATCH (the base platform already carries the r421 entry count=$NG != 0)"; exit 1; }
if docker run --rm --entrypoint /bin/bash "$BASE" -c \\
     'test -e /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/sched_kv_config_handoff.py'; then
  echo "R422_BASE_ERA_MISMATCH (the p74s base already carries the hook file -- the base is not the convicted """
"""era)"; exit 1
fi
echo "R422_BASE_ERA_OK (the p74s base holds the convicted bytes: the adapter $OLD_AD_MD5 WITH the retired """
"""FLATTENED-config walk loop + the platform $OLD_PF_MD5 with NO r421 entry + the hook file ABSENT + the """
"""detector $NEW_DE_MD5 + the shadow $NEW_TS_MD5 at the inherited r418 kit md5s -- the overlay is exactly the """
"""r421 delta)"

""")


def build_probe_gate():
    b = blob_text(R422_SHA, R419_BUILD_REL)
    # the gate's own first line is the slice START MARKER -- the middle
    # EXCLUDES it, so the carry goes through slice_with_head (without
    # the head the probe_ok count is 1, not the 2 the gate reads)
    mid, _, _ = slice_with_head(b, "[ -f \"$STAGE/p74s_probe_ok\" ]",
                                "\n# the converged-repair FORM preflight",
                                "the probe gate")
    mid = replace_all(mid, "p74s_probe_ok", "p74t_probe_ok", 2,
                      "the probe marker name")
    mid = replace_once(mid, "r419_probe_p74s.sh", "r422_probe_p74t.sh",
                       "the probe tool name")
    mid = replace_once(mid, "p74s_r419_probe.log", "p74t_r422_probe.log",
                       "the probe log name")
    mid = replace_all(mid, "R419_", "R422_", 3, "the probe-gate markers")
    return mid + "\n"


BUILD_PROBE_GATE_COMMENT = """# --- THE PRE-BUILD PROBE GATE (the r419 standing law): the
# --- byte-identical FULL assert must have PASSED on the p74s base
# --- with THIS VERY tarball AND THIS VERY build runner (the probe
# --- runner binds the staged overlay read-only into a transient
# --- --network none container on the base + runs the assert text
# --- this file embeds, md5-pinned to the generator's bytes; its
# --- ok-marker carries the tarball md5 + the build-runner md5, and
# --- every ship deletes it -- a re-generated assert can never ride
# --- an earlier probe's pass)
"""



BUILD_STAGED_FUNCS = """# the converged-repair FORM preflight on the EXTRACTED bytes (the same
# needle set the ship proved on the pinned bytes, the r363b law -- and
# byte-identical to the ship's block: the tool-pair consistency; the
# adapter + the hook + the platform needles read the STAGED overlay,
# the detector + the shadow needles read the BASE-extracted bytes
# pinned at the inherited r418 kit md5s above)
needA() {  # needA <count> <form> <label>
  local n
  n=$(grep -cF -- "$2" "$CTX/$KITF_AD" || true)
  [ "$n" = "$1" ] || { echo "R422_STAGED_KIT_FORM_WRONG ($3 count=$n != $1)"; exit 1; }
}
needD() {  # needD <count> <form> <label>
  local n
  n=$(grep -cF -- "$2" "$CTX/base_detector.py" || true)
  [ "$n" = "$1" ] || { echo "R422_STAGED_KIT_FORM_WRONG ($3 count=$n != $1)"; exit 1; }
}
needS() {  # needS <count> <form> <label>
  local n
  n=$(grep -cF -- "$2" "$CTX/base_shadow.py" || true)
  [ "$n" = "$1" ] || { echo "R422_STAGED_KIT_FORM_WRONG ($3 count=$n != $1)"; exit 1; }
}
needH() {  # needH <count> <form> <label>
  local n
  n=$(grep -cF -- "$2" "$CTX/$KITF_HK" || true)
  [ "$n" = "$1" ] || { echo "R422_STAGED_KIT_FORM_WRONG ($3 count=$n != $1)"; exit 1; }
}
needP() {  # needP <count> <form> <label>
  local n
  n=$(grep -cF -- "$2" "$CTX/$KITF_PF" || true)
  [ "$n" = "$1" ] || { echo "R422_STAGED_KIT_FORM_WRONG ($3 count=$n != $1)"; exit 1; }
}
GONEA() {  # GONEA <form> <label>
  local n
  n=$(grep -cF -- "$1" "$CTX/$KITF_AD" || true)
  [ "$n" = "0" ] || { echo "R422_STAGED_KIT_FORM_WRONG ($2 STILL PRESENT count=$n -- stale bytes)"; exit 1; }
}
GONED() {  # GONED <form> <label>
  local n
  n=$(grep -cF -- "$1" "$CTX/base_detector.py" || true)
  [ "$n" = "0" ] || { echo "R422_STAGED_KIT_FORM_WRONG ($2 STILL PRESENT count=$n -- stale bytes)"; exit 1; }
}
GONES() {  # GONES <form> <label>
  local n
  n=$(grep -cF -- "$1" "$CTX/base_shadow.py" || true)
  [ "$n" = "0" ] || { echo "R422_STAGED_KIT_FORM_WRONG ($2 STILL PRESENT count=$n -- stale bytes)"; exit 1; }
}

"""


BUILD_DOCKERFILE = ("""cat > "$CTX/Dockerfile" <<DOCKERFILE_EOF
# SPDX-License-Identifier: Apache-2.0
# Dockerfile.p74t (r422) -- the P7.7 R421-FIX CANDIDATE: p74s + the
# 3-FILE overlay (the r421 adapter + the NEW sched_kv_config_handoff
# wheel hook + the platform _WHEEL_HOOKS entry) of the fad813da
# content commit (PR #408, the r421 wrong-slot-plan fix): upstream
# v0.30.0's generate_scheduler_kv_cache_config deep-copies the worker
# KVCacheConfig and FLATTENS every UniformTypeKVCacheSpecs wrapper
# group to its FIRST per-layer spec -- on qwen4 the group-5 wrapper
# over the 22 per-layer attention specs has the 11 compressed idx
# MLAAttentionSpec members first, so the scheduler config carries
# group 5 as a bare idx spec, the adapter's scheduler-role walk takes
# the plain-idx arm, _fa_group_idx stays at its MAMBA group-0
# initializer and the slot formula reads the WRONG TABLE (the r420
# p2-SALAD + 0-of-1536 MTP acceptance over a byte-true seam -- 174 of
# 368 attention events per rank on the request's GDN rows, 194 on the
# null block 0, NOT ONE on a block the request holds).
# THE FIX: the NEW wheel hook wraps generate_scheduler_kv_cache_config
# on vllm.v1.engine.core, lets the upstream flatten STAND and
# attaches the ORIGINAL unflattened worker config as
# arc_worker_kv_cache_config (NOT a backport of 43c1db8c, first
# released v0.35.0); one _WHEEL_HOOKS entry in platform.py; the
# adapter's scheduler-role walk reads the handoff and FAILS LOUD at
# boot on the unhooked flatten. Convicted on the REAL scheduler
# offline (tools/ar/r421_derive_oracle.py 64/64 + the handoff proof
# tools/ar/r422_handoffproof_p74s.py 47/47; the live re-leg owed by
# the r422 followup). Kit: the adapter 5431 -> 5514 lines (md5
# 1c4ae5e9 -> 49f4d10b); the NEW hook 99 lines (md5 83b4baa1); the
# platform +1 entry (md5 c92d5dc2 -> 6dc9ad4b).
# In-image asserts: the 3-file overlay installed byte-identical; the
# EIGHT inherited kit md5s; the 410 pins at expected counts (THE
# TWO-READER LAW: grep lines vs str.count occurrences, both recorded
# per pin) + the 27 stale forms PROVEN GONE (the stale-image
# refusal); the AST census + the r398/r400/r402/r405/r407/r410/r412/
# r418 ordering laws + THE R421 HOOK-ORDER LAW; py_compile over the
# whole kit; the import smoke + the registration/adapter chain + the
# r372 resolver + THE ITEMSIZE PROBE + THE DETECTOR ROUTE PROOF +
# THE PUBLISH PROOF + THE SHADOW ROUTE PROOF + THE R418 HANDSHAKE +
# THE HANDOFF SLICE (the offline proof's own 47-check slice embedded
# verbatim, CPU-only, --network none safe).
# Serve vehicle UNCHANGED (the r386 build c02fa7a2). WORKING
# CANDIDATE -- NOT a certificate (law 11).
FROM vllm-arc:v0.30.0-b70-p74s

ARG FORK_SHA=unknown
ARG BUILT=unknown

COPY vllm_gaudi /tmp/p74t_st/vllm_gaudi
COPY overlay.md5 p74t_image_assert.py /tmp/p74t_st/

RUN set -euxo pipefail; \\
    SP=/opt/venv/lib/python3.12/site-packages; \\
    cp /tmp/p74t_st/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py \\
       \\$SP/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py; \\
    cp /tmp/p74t_st/vllm_gaudi/xpu/patches/sched_kv_config_handoff.py \\
       \\$SP/vllm_gaudi/xpu/patches/sched_kv_config_handoff.py; \\
    cp /tmp/p74t_st/vllm_gaudi/xpu/platform.py \\
       \\$SP/vllm_gaudi/xpu/platform.py; \\
    find \\$SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + || true; \\
    export LD_LIBRARY_PATH=/opt/venv/lib:\\$SP/torch/lib; \\
    /opt/venv/bin/python /tmp/p74t_st/p74t_image_assert.py; \\
    { cat /etc/vllm-arc/IMAGE_MANIFEST; \\
      echo "p74t=P7.7 R421-FIX CANDIDATE -- p74s + the 3-file overlay (the r421 adapter + the NEW """
"""sched_kv_config_handoff wheel hook + the platform _WHEEL_HOOKS entry) of the \\${FORK_SHA} content commit """
"""(PR #408, the r421 wrong-slot-plan fix): upstream v0.30.0's generate_scheduler_kv_cache_config deep-copies """
"""the worker KVCacheConfig and FLATTENS every UniformTypeKVCacheSpecs wrapper group to its FIRST per-layer """
"""spec -- on qwen4 the group-5 wrapper over the 22 per-layer attention specs has the 11 compressed idx """
"""MLAAttentionSpec members first, so the scheduler config carries group 5 as a bare idx spec, the adapter's """
"""scheduler-role walk takes the plain-idx arm, _fa_group_idx stays at its MAMBA group-0 initializer and the """
"""slot formula reads the WRONG TABLE (the r420 p2-SALAD + 0-of-1536 MTP acceptance over a byte-true seam); the """
"""fix: the NEW wheel hook wraps generate_scheduler_kv_cache_config on vllm.v1.engine.core, lets the upstream """
"""flatten STAND and attaches the ORIGINAL unflattened worker config as arc_worker_kv_cache_config (NOT a """
"""backport of 43c1db8c, first released v0.35.0), one _WHEEL_HOOKS entry in platform.py, the adapter's """
"""scheduler-role walk reads the handoff and FAILS LOUD at boot on the unhooked flatten; convicted on the real """
"""scheduler offline (the r421 oracle 64/64 + the r422 handoff proof 47/47); kit: the adapter 5431 -> 5514 """
"""lines (md5 1c4ae5e9 -> 49f4d10b), the NEW hook 99 lines (md5 83b4baa1), the platform +1 entry (md5 c92d5dc2 """
"""-> 6dc9ad4b). In-image asserts: the 3-file overlay installed byte-identical; the EIGHT inherited kit md5s; """
"""the 410 pins + the 27 stale forms PROVEN GONE; the AST census + the ordering laws + THE R421 HOOK-ORDER LAW; """
"""py_compile over the whole kit; the import smoke + the registration/adapter chain + the r372 resolver + the """
"""itemsize probe + the detector route proof + THE PUBLISH PROOF + THE SHADOW ROUTE PROOF + THE R418 HANDSHAKE """
"""+ THE HANDOFF SLICE. Serve vehicle UNCHANGED (the r386 build c02fa7a2). WORKING CANDIDATE -- NOT a """
"""certificate (law 11)."; \\
      echo "p74t_fork_sha=\\${FORK_SHA}"; \\
      echo "p74t_built=\\${BUILT}"; \\
      echo "p74t_built_by=r422"; \\
      echo "p74t_parent=p74s_fork_sha=$P74S_SHA"; \\
      echo "p74t_grandparent=p74r_fork_sha=$P74R_SHA"; \\
      echo "p74t_greatgrandparent=p74q_fork_sha=$P74Q_SHA"; \\
      echo "p74t_greatgreatgrandparent=p74p_fork_sha=$P74P_SHA"; \\
    } > /etc/vllm-arc/IMAGE_MANIFEST.p74t; \\
    mv /etc/vllm-arc/IMAGE_MANIFEST.p74t /etc/vllm-arc/IMAGE_MANIFEST; \\
    rm -rf /tmp/p74t_st; \\
    tail -9 /etc/vllm-arc/IMAGE_MANIFEST
DOCKERFILE_EOF

""")

BUILD_TAIL = ("""BUILT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
echo "=== [r422] building $IMG FORK_SHA=$FORK_SHA BUILT=$BUILT (docker build only -- W14 undisturbed) ==="
docker build \\
  --build-arg FORK_SHA="$FORK_SHA" \\
  --build-arg BUILT="$BUILT" \\
  -t "$IMG" \\
  "$CTX"
echo "R422_P74T_BUILT $(date -u +%Y-%m-%dT%H:%M:%SZ)"
docker run --rm --entrypoint /bin/bash "$IMG" -c \\
  'tail -8 /etc/vllm-arc/IMAGE_MANIFEST'
docker run --rm --entrypoint /bin/bash "$IMG" -c \\
  'cat /etc/vllm-arc/IMAGE_MANIFEST' | grep -q "^p74t_fork_sha=$FORK_SHA\\$" \\
  || { echo "R422_MANIFEST_FORK_SHA_MISMATCH"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \\
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py' \\
  | grep -q "$NEW_AD_MD5" \\
  || { echo "R422_INSTALLED_AD_MD5_MISMATCH (want $NEW_AD_MD5)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \\
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/sched_kv_config_handoff.py' \\
  | grep -q "$NEW_HK_MD5" \\
  || { echo "R422_INSTALLED_HK_MD5_MISMATCH (want $NEW_HK_MD5)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \\
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/platform.py' \\
  | grep -q "$NEW_PF_MD5" \\
  || { echo "R422_INSTALLED_PF_MD5_MISMATCH (want $NEW_PF_MD5)"; exit 1; }
# the manifest lineage: the parent's fork_sha must be readable in the
# built manifest (the tail -8 print shows the p74t block; this gate
# proves the parent line landed with it)
docker run --rm --entrypoint /bin/bash "$IMG" -c \\
  'cat /etc/vllm-arc/IMAGE_MANIFEST' | grep -q "^p74t_parent=p74s_fork_sha=$P74S_SHA\\$" \\
  || { echo "R422_MANIFEST_PARENT_MISMATCH (want p74t_parent=p74s_fork_sha=$P74S_SHA)"; exit 1; }
# the installed kit proven as a SET, name-keyed (no line-order
# dependence; a missing file fails HERE, not silently)
docker run --rm --entrypoint /bin/bash "$IMG" -c \\
  "cd /opt/venv/lib/python3.12/site-packages && md5sum $KITF_AD $KITF_HK $KITF_PF $KITF_DE $KITF_TS" \\
  > "$CTX/installed_kit.md5"
awk -v ad="$NEW_AD_MD5" -v hk="$NEW_HK_MD5" -v pf="$NEW_PF_MD5" -v de="$NEW_DE_MD5" -v ts="$NEW_TS_MD5" '
  $2 == "vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py" { got["ad"]=1; if ($1 != ad) bad=" adapter=" $1 bad }
  $2 == "vllm_gaudi/xpu/patches/sched_kv_config_handoff.py" { got["hk"]=1; if ($1 != hk) bad=" hook=" $1 bad }
  $2 == "vllm_gaudi/xpu/platform.py" { got["pf"]=1; if ($1 != pf) bad=" platform=" $1 bad }
  $2 == "vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py" { got["de"]=1; if ($1 != de) bad=" detector=" $1 bad }
  $2 == "vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py" { got["ts"]=1; if ($1 != ts) bad=" shadow=" $1 bad }
  END { if (bad != "" || got["ad"] != 1 || got["hk"] != 1 || got["pf"] != 1 ||
            got["de"] != 1 || got["ts"] != 1) { print "R422_INSTALLED_KIT_MISMATCH" bad; exit 1 } }
' "$CTX/installed_kit.md5" \\
  || { echo "R422_INSTALLED_KIT_SET_MISMATCH (the name-keyed 5-file verify failed)"; exit 1; }
echo "R422_INSTALLED_KIT_OK (the 5 kit files installed at the expected md5s, name-keyed)"
# THE POST-BUILD INSTALLED-BYTES ASSERT RE-RUN: the same staged assert
# text, this time against the BUILT image's OWN installed bytes in a
# transient --network none container -- NO cp (a pure verification: the
# in-build assert ran after the RUN's cp; this re-run proves the cp
# STUCK, i.e. the image layer itself holds the overlay bytes; the CTX
# dir mounts read-only, the assert only ever reads it)
docker run --rm --network none \\
  -v "$CTX:/tmp/p74t_st:ro" \\
  --entrypoint /bin/bash "$IMG" -c \\
  'export LD_LIBRARY_PATH=/opt/venv/lib:/opt/venv/lib/python3.12/site-packages/torch/lib; \\
   /opt/venv/bin/python /tmp/p74t_st/p74t_image_assert.py' \\
  || { echo "R422_INSTALLED_ASSERT_FAILED (the built image's own bytes failed the staged assert)"; exit 1; }
echo "R422_INSTALLED_ASSERT_OK (the staged assert re-proven against the BUILT" \\
     "image's own installed bytes: the 3 overlay + the 8 inherited + the 410" \\
     "pins + the routes + the handshake + the handoff slice, --network none)"
echo "R422_IMAGE_OK $IMG p74t_fork_sha=$FORK_SHA (the kit verified installed as a SET: the overlay adapter """
"""md5 $NEW_AD_MD5 [the r421 fix] + the NEW hook md5 $NEW_HK_MD5 + the platform md5 $NEW_PF_MD5 [+1 """
"""_WHEEL_HOOKS entry] + the inherited detector md5 $NEW_DE_MD5 + the inherited shadow md5 $NEW_TS_MD5 [both = """
"""the r418 tenth-defect fix], name-keyed; the parent lineage $P74S_SHA present; the POST-BUILD assert re-run """
"""green on the image's OWN bytes -- the 410 pins at expected counts, the 27 stale forms GONE, the 8 inherited """
"""kit files byte-identical, the r398/r400/r402/r405/r407/r410/r412/r418 ordering laws + the r421 hook-order """
"""law + the itemsize probe + the detector route proof + THE PUBLISH PROOF + the shadow route proof + the r418 """
"""handshake + the handoff slice green)"
echo "R422_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) -- P7.7 r421-fix candidate cut; NEXT: the LIVE cell-C re-leg """
"""on THIS image (a separate leg -- the PRESENCE gates [arc r421: generate_scheduler_kv_cache_config wrapped + """
"""LMCache scheduler walk source=handoff (fa_gidx=5 fa_gidxs=[5] idx_layers=11) in the EngineCore process only] """
"""+ the ABSENCE gates [the r421 fail-loud ValueError, the r418 unregistered-fallback line, any wheel-hook """
"""FAILED line] + the FM overlay through the REGISTERED view + no null-block attention label + the score-level """
"""identity contract + the MTP acceptance discriminator + the EXTHR pattern), then the LIVE dense-lane """
"""walk-line gate, then the per-lane LMC matrix (the MX menu), then the dense qwen3.8 churn-cell load proof, """
"""then the NEW gemma LMC leg, then the multimodal + compile-lane rungs, P7.8 the faces battery (the """
"""pre-upgrade baseline), P8 the v0.33.0 base upgrade, P7.8b the professionalization sweep, P7.9 cert (the """
"""WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase)"
""")


def build_tool(c, block, assert_text):
    text = (BUILD_HEAD + build_base_refuses() + build_staged_delta()
            + BUILD_CTX + BUILD_PROBE_GATE_COMMENT + build_probe_gate()
            + BUILD_STAGED_FUNCS + "\n" + block + "\n\n"
            + FENCE_OPEN + assert_text + FENCE_CLOSE + "\n"
            + BUILD_DOCKERFILE + BUILD_TAIL)
    # the era-leftover law
    # 'print("P74S_' not the bare 'P74S_': the build legitimately binds
    # P74S_SHA/P74R_SHA/P74Q_SHA/P74P_SHA (the manifest lineage); the
    # QUOTED 'R419_'/'R413_' forms not the bare ones: the build's own
    # gate names legitimately name the era the base must carry
    # (R422_BASE_NOT_R419_BUILT) -- a bare scan would false-fire on
    # every era-naming gate
    for bad in ('"R419_', '"R413_', "r419_", "p74s_delta", "p74s_probe_ok",
                "p74sctx_r419", "p74stage_r419", "p74s_image_assert",
                "p74sst", 'print("P74S_', "P74R_TAG", "UNEXPECTED_P74S"):
        if bad in text:
            i = text.index(bad)
            fail("the build carries the r419-era token {!r} at {!r}".format(
                bad, text[max(0, i - 60):i + 60]))
    # the needle census: the block is byte-identical to the ship's
    if text.count("\nneedA 1 ") + text.startswith("needA 1 ") != block.count("needA 1 "):
        fail("the build's needle block is not the ship's block")
    # the lineage block: eight manifest echo lines + tail -9; the
    # p74t_fork_sha= census: 2 in the base-refuses (the image-era
    # gates) + the Dockerfile echo + the built-image grep + the
    # R422_IMAGE_OK line = 5
    for needle, want in (("p74t_fork_sha=", 5), ("p74t_parent=p74s_fork_sha=$P74S_SHA", 3),
                         ("p74t_built_by=r422", 1), ("tail -9 /etc/vllm-arc/IMAGE_MANIFEST", 1),
                         ("IMAGE_MANIFEST.p74t", 2), ("FROM vllm-arc:v0.30.0-b70-p74s", 1),
                         ("R422_BASE_ERA_OK", 1), ("R422_PROBE_GATE_OK", 1),
                         ("R422_DONE", 1), ("R422_IMAGE_OK", 1)):
        n = text.count(needle)
        if n != want:
            fail("the build carries {} x{} != {}".format(needle, n, want))
    # the transient-mirror seats: the docker RUN's three statements
    # (the __pycache__ wipe, the LD_LIBRARY_PATH export, the python
    # call) must be present exactly once each -- the build's ONLY
    # transient seat (the probe mirrors it; the post-build assert
    # re-run rides the already-wiped image layer, as in r419)
    if text.count("__pycache__ -type d -exec rm -rf {} +") != 1:
        fail("the build's __pycache__ wipe seat count is not 1")
    return text


# ---------------- the in-image assert ----------------

ASSERT_DOCSTRING = '''"""p74t_image_assert.py -- the r422 P7.7 R421-FIX CANDIDATE
in-image proof. Runs INSIDE the image build (byte-staged, not
arg-templated). Proves against the image's OWN INSTALLED bytes: the
3-FILE overlay (the r421 kit adapter + the NEW sched_kv_config_handoff
wheel hook + the platform _WHEEL_HOOKS entry) installed byte-identical
to the staged committed bytes; the EIGHT inherited kit md5s (the
r387-proven 6 + the detector + the shadow == the p74s kit bytes, both
the r418 tenth-defect fix); the converged-repair forms live (r389 walk
+ r390 third class + r393 itemsize + r396 per-attention-group + r398
the mamba pool-view fix + r400 the block-outermost stride-law fix +
r402 the per-layer seed-sizing fix + r405 the load-path byte-view fix +
r407 the load-side seed-expectation fix + the r410 FA2-pool view +
fail-loud refusal + detector pair-row guard + the r412 ninth-defect
detector fix + THE r418 TENTH-DEFECT FIX [the detector publishes the
certified page views keyed by data pointer + the shadow's ptrs branch
consumes them] + THE R421 WRONG-SLOT-PLAN FIX [the NEW wheel hook
attaches the ORIGINAL unflattened worker config as
arc_worker_kv_cache_config, the upstream flatten STANDING -- NOT a
backport of 43c1db8c, first released v0.35.0; the adapter's
scheduler-role walk reads the handoff and FAILS LOUD on the unhooked
flatten]) with the 27 stale forms PROVEN GONE (the stale-image
refusal: 16 carried adapter + the retired p74s FLATTENED-config walk
loop [the r420 wrong-slot-plan defect] + 9 detector + 1 shadow [the
convicted stride-blind from-ptr line]); THE TWO-READER LAW: the 383
positive forms at expected counts, this str.count census counting
OCCURRENCES where the ship's grep -cF block counts MATCHING LINES --
both numbers derived per pin, 0 divergences in this set; the AST
structure census; the r398 + r400 + r402 + r405 + r407 + r410 ORDERING
LAWS (carried) + THE r412 DETECTOR ORDERING LAW (carried) + THE r418
DETECTOR + SHADOW ORDERING LAWS (carried) + THE R421 HOOK-ORDER CHAIN
(the new hook's every structural form in its committed source order,
each link anchored on its neighbour); py_compile clean over the whole
kit + the NEW hook + the platform; the import smoke (the kit module
imports through the ENGINE path, the new symbols live) + the inherited
registration/adapter chain + THE DETECTOR ROUTE PROOF + THE PUBLISH
PROOF + THE SHADOW ROUTE PROOF + THE R418 HANDSHAKE + the r372
idx-dtype resolver + THE ITEMSIZE PROBE + THE HANDOFF SLICE (the r422
offline proof's own 47-check region embedded VERBATIM with its 7
P74T_HANDOFF markers: both install routes in fresh processes, the
handoff identity, the scheduler-role walk through the REAL connector
factory + THE SINGLETON-MUTATION LAW, the fail-loud on the unhooked
flatten, the dense-lane walk identity). CPU-only (no device
dependency; --network none safe)."""
'''

KIT_FORM_PRINT = '''print("P74T_KIT_FORM_OK the converged set + THE R421 WRONG-SLOT-PLAN FIX"
      " live in the installed kit (410 forms at expected counts, THE"
      " TWO-READER LAW: this str.count census counts OCCURRENCES where"
      " the ship's grep -cF block counts MATCHING LINES -- both numbers"
      " derived per pin, 0 divergences in this set: the 383 positive"
      " [adapter 237: 201 carried + 19 NEW r421 + 17 coverage-remainder;"
      " hook 37: 26 curated + 11 surface-remainder; platform 24: the"
      " 11-entry _WHEEL_HOOKS census incl. the r421 entry + 13"
      " installer-route forms; detector 47; shadow 38] + the 27 stale"
      " GONE [adapter 17: 16 r419-era + the retired p74s FLATTENED-config"
      " walk loop -- the r420 wrong-slot-plan defect; detector 9; shadow"
      " 1 -- the convicted stride-blind from-ptr reconstruction])")
'''

HKPF_LOOPS = '''for label, form, want in FORMS_HK:
    got = text4.count(form)
    assert got == want, "hook form {} count {} != {} ({!r})".format(label, got, want, form)
for label, form, want in FORMS_PF:
    got = text5.count(form)
    assert got == want, "platform form {} count {} != {} ({!r})".format(label, got, want, form)
'''

# 4i) THE R421 HOOK-ORDER CHAIN: every anchor is a needH census form
#     pinned at count 1 (the count>1 forms -- return, return cfg,
#     WORKER_CONFIG_ATTR, -- are never used); the generator gates each
#     anchor against the emitted census before the text lands
R421_CHAIN = '''# 4i) THE R421 HOOK-ORDER CHAIN (the wrong-slot-plan fix's NEW wheel
#     hook, text-offset level: the COMPLETE chain, every structural
#     form in its committed source order, each link anchored on its
#     neighbour -- a reorder that keeps every form but breaks a link
#     refuses the build)
before4("from __future__ import annotations", "import functools")
before4("import functools", 'logger = init_logger("vllm.platforms.arc")')
before4('logger = init_logger("vllm.platforms.arc")',
        'WORKER_CONFIG_ATTR = "arc_worker_kv_cache_config"')
before4('WORKER_CONFIG_ATTR = "arc_worker_kv_cache_config"',
        '_HOOK_MARKER = "_arc_r421_handoff"')
before4('_HOOK_MARKER = "_arc_r421_handoff"', "def _install(mod) -> None:")
before4("def _install(mod) -> None:",
        'fn = getattr(mod, "generate_scheduler_kv_cache_config", None)')
before4('fn = getattr(mod, "generate_scheduler_kv_cache_config", None)',
        "if fn is None:")
before4("if fn is None:", "raise AttributeError(")
before4("raise AttributeError(", "if getattr(fn, _HOOK_MARKER, False):")
before4("if getattr(fn, _HOOK_MARKER, False):", "orig = fn")
before4("orig = fn", "@functools.wraps(orig)")
before4("@functools.wraps(orig)",
        "def _sched_cfg_with_worker_cfg(kv_cache_configs, *args, **kwargs):")
before4("def _sched_cfg_with_worker_cfg(kv_cache_configs, *args, **kwargs):",
        "cfg = orig(kv_cache_configs, *args, **kwargs)")
before4("cfg = orig(kv_cache_configs, *args, **kwargs)", "if not kv_cache_configs:")
before4("if not kv_cache_configs:", "try:")
before4("try:", "setattr(cfg, WORKER_CONFIG_ATTR, kv_cache_configs[0])")
before4("setattr(cfg, WORKER_CONFIG_ATTR, kv_cache_configs[0])",
        "except Exception as e:  # noqa: BLE001")
before4("except Exception as e:  # noqa: BLE001", "raise RuntimeError(")
before4("raise RuntimeError(",
        "setattr(_sched_cfg_with_worker_cfg, _HOOK_MARKER, True)")
before4("setattr(_sched_cfg_with_worker_cfg, _HOOK_MARKER, True)",
        "mod.generate_scheduler_kv_cache_config = _sched_cfg_with_worker_cfg")
before4("mod.generate_scheduler_kv_cache_config = _sched_cfg_with_worker_cfg",
        "logger.info(")
before4("logger.info(",
        '"arc r421: generate_scheduler_kv_cache_config wrapped -- worker "')
before4('"arc r421: generate_scheduler_kv_cache_config wrapped -- worker "',
        '"config handoff attached as %s",')
print("P74T_R421_ORDER_OK the r421 hook ordering chain live (the future"
      " import -> functools -> the logger init -> the handoff literal ->"
      " the idempotence marker -> the install def -> the target read ->"
      " the wheel-drift gate -> the AttributeError raise -> the"
      " idempotence gate -> the orig capture -> the wraps decorator ->"
      " the wrapper def -> the wheel call FIRST (the upstream flatten"
      " stands) -> the empty-list gate -> THE HANDOFF try/setattr -> the"
      " loud seam -> the RuntimeError raise -> the wrapper marked -> THE"
      " INSTALL -> the wrap announce)")

'''

BEFORE4_DEF = '''def before4(a, b):
    ia = text4.index(a)
    ib = text4.index(b)
    assert ia < ib, "hook order law broke: {!r} ({}) !< {!r} ({})".format(
        a, ia, b, ib)
'''

ENV_BLOCK = '''# THE LMC ENV BLOCK (the H0a carrier contract): the banked serve env
# chain (the r420 posture: chunk 1024 -> the walk forces 1152;
# save_decode_cache on), DERIVED from the handoff slice's own
# _HO_LMC_ENV dict, set BEFORE any vllm/lmcache import so the lmcache
# config singleton sees the lane's posture -- the slice's H0a check
# refuses a carrier without it
_ARC_LMC_ENV = {
@@ENVROWS@@}
for _arc_k, _arc_v in _ARC_LMC_ENV.items():
    os.environ.setdefault(_arc_k, _arc_v)
'''


def replace_region(text, start, end, new, tag):
    """replace the [start, end) region -- start asserted unique in the
    whole text, end asserted unique after it (the KIT_FORM print class:
    a long block bounded by a unique head and a unique tail, where a
    full-block replace_once needle would itself be a retype)"""
    if text.count(start) != 1:
        fail("replace_region {}: start count {} != 1".format(tag, text.count(start)))
    a = text.index(start)
    rest = text[a:]
    if rest.count(end) != 1:
        fail("replace_region {}: end count {} != 1 after the start".format(
            tag, rest.count(end)))
    b = a + rest.index(end) + len(end)
    return text[:a] + new + text[b:]


def proof_file():
    """the committed proof file: tracked-clean at HEAD + the banked md5
    (the slice the assert embeds must be the exact bytes the r421 leg
    banked green) + its PINS dict (the INHERITED rows derive from it,
    never retyped)"""
    git_clean(PROOF_REL)
    text = rd(os.path.join(REPO, PROOF_REL))
    if hashlib.md5(text.encode("utf-8")).hexdigest() != PROOF_MD5:
        fail("the proof file drifted from the banked md5 " + PROOF_MD5)
    tree = ast.parse(text)
    pins = None
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "PINS"):
            pins = ast.literal_eval(node.value)
    if not isinstance(pins, dict) or len(pins) != 11:
        fail("the proof file carries no 11-entry PINS dict")
    return text, pins


def handoff_slice(proof):
    """the ASSERT-SLICE region: BEGIN marker inclusive through the END
    marker exclusive (the md5's own byte range), closed with the END
    marker line so the assert carries both fences"""
    mid, _, _ = slice_once(proof, SLICE_BEG, SLICE_END, False,
                           "the handoff slice")
    region = SLICE_BEG + mid
    got = hashlib.md5(region.encode("utf-8")).hexdigest()
    if got != SLICE_MD5:
        fail("the handoff slice md5 {} != the banked pin {}".format(got, SLICE_MD5))
    return region + SLICE_END


def env_block(slice_all):
    """the carrier's LMC env block, DERIVED from the slice's own
    _HO_LMC_ENV dict (never retyped); the carrier binds its own
    _ARC_LMC_ENV -- no name the slice owns"""
    tree = ast.parse(slice_all)
    env = None
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "_HO_LMC_ENV"):
            env = ast.literal_eval(node.value)
    if not isinstance(env, dict) or not env:
        fail("the handoff slice carries no _HO_LMC_ENV dict")
    rows = "".join('    "{}": "{}",\n'.format(k, v) for k, v in env.items())
    return replace_once(ENV_BLOCK, "@@ENVROWS@@", rows, "the env rows")


def inherited_block(pins):
    """the EIGHT inherited kit rows, md5s DERIVED from the proof's own
    PINS dict and re-proven against the content-pin blob (the 6
    r387-proven + the detector + the shadow -- the p74s kit bytes)"""
    order = (
        "vllm_gaudi/xpu/patches/lmcache_hma_connector.py",
        "vllm_gaudi/xpu/patches/mamba_lmcache_glue.py",
        "vllm_gaudi/xpu/patches/mamba_hybrid_snap_glue.py",
        "vllm_gaudi/xpu/patches/lmc_mx_boot_gate.py",
        "vllm_gaudi/xpu/patches/lmcint/__init__.py",
        "vllm_gaudi/xpu/patches/lmcint/utils.py",
        KITF_DE,
        KITF_TS,
    )
    if sorted(order) != sorted(INHERITED8):
        fail("the INHERITED emission order is not the inherited set")
    rows = []
    for rel in order:
        want = pins.get(rel[len("vllm_gaudi/"):])
        if want is None:
            fail("the proof PINS carry no md5 for " + rel)
        got = blob_md5(R422_SHA, rel)
        if got != want:
            fail("the proof PINS md5 for {} ({} != the pin blob {})".format(
                rel, want, got))
        rows.append('    ("{}",\n     "{}"),'.format(rel, want))
    return "INHERITED = [\n" + "".join(r + "\n" for r in rows) + "]\n"


def assert_content(c, slice_all, pins):
    """the r422 in-image assert: the r419 assert carried from the fad813da
    build blob with the marker rename FIRST (every authored edit lands in
    the P74T_ vocabulary -- no mixed-era window), then the §-level edits
    (each replace_once/replace_region on the carried bytes) + the eight
    emitted census lists spliced in + the slice embedded verbatim"""
    b = blob_text(R422_SHA, R419_BUILD_REL)
    fence = "cat > \"$CTX/p74s_image_assert.py\" <<'ASSERT_EOF'\n"
    mid, _, _ = slice_once(b, fence, "\nASSERT_EOF\n", False, "the r419 assert")
    mid = replace_all(mid, "P74S_", "P74T_", 24, "the carried marker rename")
    # the docstring: the r422 narrative (authored; the first '"""' from
    # position 3 is the original close -- the r419 close rides a line
    # END, so a '\n"""\n' needle would never find it)
    close = mid.index('"""', 3) + 3
    mid = ASSERT_DOCSTRING + mid[close:]
    # the staged dir (the build stages at /tmp/p74t_st)
    mid = replace_once(mid, 'ST = pathlib.Path("/tmp/p74sst")',
                       'ST = pathlib.Path("/tmp/p74t_st")', "the staged dir")
    # 1) the byte law: the 3-FILE overlay
    mid = replace_once(
        mid, 'assert len(man) == 2, "manifest files {} != 2".format(len(man))',
        'assert len(man) == 3, "manifest files {} != 3 (the r421 overlay:'
        ' the adapter + the hook + the platform)".format(len(man))',
        "the §1 manifest length")
    mid = replace_once(
        mid,
        'print("P74T_BYTES_OK 2 files installed byte-identical (the r418"\n'
        '      " detector md5 {} + the r43 shadow md5 {})".format(\n'
        '          hashlib.md5((SP / "vllm_gaudi/xpu/patches/lmcint/'
        'lmc_kvfmt_detector.py").read_bytes()).hexdigest(),\n'
        '          hashlib.md5((SP / "vllm_gaudi/xpu/patches/lmcint/'
        'lmc_twohs_transfer.py").read_bytes()).hexdigest()))',
        'print("P74T_BYTES_OK 3 files installed byte-identical (the r421"\n'
        '      " kit adapter md5 {} + the NEW sched_kv_config_handoff wheel"\n'
        '      " hook md5 {} + the platform md5 {} [+1 _WHEEL_HOOKS"\n'
        '      " entry])".format(\n'
        '          hashlib.md5((SP / "vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py").read_bytes()).hexdigest(),\n'
        '          hashlib.md5((SP / "vllm_gaudi/xpu/patches/sched_kv_config_handoff.py").read_bytes()).hexdigest(),\n'
        '          hashlib.md5((SP / "vllm_gaudi/xpu/platform.py").read_bytes()).hexdigest()))',
        "the §1 print")
    # 2) the EIGHT inherited md5s
    mid = splice_list(mid, "INHERITED", inherited_block(pins))
    mid = replace_once(
        mid,
        '# 2) the SEVEN inherited kit md5s (the adapter -- byte-identical\n'
        '#    to the p74r bytes, proven by the ship\'s delta gate -- + the\n'
        '#    r387-proven 6; the shadow is an overlay file now, its installed\n'
        '#    md5 proven by the byte law; a corrupted base refuses here)',
        '# 2) the EIGHT inherited kit md5s (the r387-proven 6 + the detector\n'
        '#    + the shadow == the p74s kit bytes, both the r418 tenth-defect\n'
        '#    fix; the adapter leaves the inherited set for the overlay, its\n'
        '#    installed md5 + the hook\'s + the platform\'s proven by the byte\n'
        '#    law above; a corrupted base refuses here)',
        "the §2 comment")
    mid = replace_once(
        mid,
        'print("P74T_INHERITED_OK the 7 inherited kit files byte-identical (the"\n'
        '      " adapter == the p74r bytes + the r387-proven 6 -- the overlay is"\n'
        '      " 2 files, the shadow\'s installed md5 proven by the byte law"\n'
        '      " above)")',
        'print("P74T_INHERITED_OK the 8 inherited kit files byte-identical (the"\n'
        '      " r387-proven 6 + the detector + the shadow == the p74s kit bytes"\n'
        '      " [the r418 tenth-defect fix] -- the overlay is 3 files: the"\n'
        '      " adapter + the NEW hook + the platform, their installed md5s"\n'
        '      " proven by the byte law above)")',
        "the §2 print")
    # 3) the wiring-form assert: the KHK/KPF reads + the eight lists
    mid = replace_once(
        mid,
        '# 3) THE LIVE WIRING-FORM ASSERT: the converged set present in the\n'
        '#    INSTALLED modules, the stale forms GONE (byte-form keys, never\n'
        '#    bare tokens)\n'
        'KQA = SP / "vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py"\n'
        'KQD = SP / "vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py"\n'
        'text = KQA.read_text(encoding="utf-8")\n'
        'text2 = KQD.read_text(encoding="utf-8")\n'
        'KTS = SP / "vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py"\n'
        'text3 = KTS.read_text(encoding="utf-8")',
        '# 3) THE LIVE WIRING-FORM ASSERT: the converged set + THE R421 FIX\n'
        '#    present in the INSTALLED modules, the stale forms GONE (byte-form\n'
        '#    keys, never bare tokens)\n'
        'KQA = SP / "vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py"\n'
        'KQD = SP / "vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py"\n'
        'text = KQA.read_text(encoding="utf-8")\n'
        'text2 = KQD.read_text(encoding="utf-8")\n'
        'KTS = SP / "vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py"\n'
        'text3 = KTS.read_text(encoding="utf-8")\n'
        'KHK = SP / "vllm_gaudi/xpu/patches/sched_kv_config_handoff.py"\n'
        'text4 = KHK.read_text(encoding="utf-8")\n'
        'KPF = SP / "vllm_gaudi/xpu/platform.py"\n'
        'text5 = KPF.read_text(encoding="utf-8")',
        "the §3 head")
    for head, name in (("FORMS_AD", "py_FORMS_AD.txt"),
                       ("FORMS_DE", "py_FORMS_DE.txt"),
                       ("GONE_FORMS_AD", "py_GONE_FORMS_AD.txt"),
                       ("GONE_FORMS_DE", "py_GONE_FORMS_DE.txt"),
                       ("FORMS_TS", "py_FORMS_TS.txt"),
                       ("GONE_FORMS_TS", "py_GONE_FORMS_TS.txt")):
        mid = splice_list(mid, head, emitted(name))
    mid = replace_once(
        mid, "]\nfor label, form in GONE_FORMS_TS:",
        "]\n" + emitted("py_FORMS_HK.txt") + emitted("py_FORMS_PF.txt")
        + "for label, form in GONE_FORMS_TS:", "the FORMS_HK/PF seats")
    mid = replace_once(
        mid,
        '                      " reconstruction)".format(label, got))\n'
        'print("P74T_KIT_FORM_OK',
        '                      " reconstruction)".format(label, got))\n'
        + HKPF_LOOPS + 'print("P74T_KIT_FORM_OK', "the HKPF loops")
    mid = replace_region(mid, 'print("P74T_KIT_FORM_OK',
                         'from-ptr reconstruction])")\n', KIT_FORM_PRINT,
                         "the §3 census print")
    # 4) the AST census carried; before4 joins the before trio; the
    #    4i chain lands after the r418 shadow chain
    mid = replace_once(
        mid,
        'def before3(a, b):\n'
        '    ia = text3.index(a)\n'
        '    ib = text3.index(b)\n'
        '    assert ia < ib, "shadow order law broke: {!r} ({}) !< {!r} ({})".format(\n'
        '        a, ia, b, ib)\n',
        'def before3(a, b):\n'
        '    ia = text3.index(a)\n'
        '    ib = text3.index(b)\n'
        '    assert ia < ib, "shadow order law broke: {!r} ({}) !< {!r} ({})".format(\n'
        '        a, ia, b, ib)\n\n' + BEFORE4_DEF, "the before4 def")
    mid = replace_once(
        mid,
        '      " certified-view comment -> the consumption -> the store source")\n\n'
        '# 5) py_compile the overlay + the whole kit tree',
        '      " certified-view comment -> the consumption -> the store source")\n\n'
        + R421_CHAIN + '# 5) py_compile the overlay + the hook + the platform'
        ' + the whole kit tree', "the 4i chain")
    # 5) py_compile: the hook + the platform join the kit
    mid = replace_once(
        mid,
        'py_compile.compile(str(KQA), doraise=True)\n'
        'py_compile.compile(str(KQD), doraise=True)\n'
        'py_compile.compile(str(KTS), doraise=True)\n',
        'py_compile.compile(str(KQA), doraise=True)\n'
        'py_compile.compile(str(KQD), doraise=True)\n'
        'py_compile.compile(str(KTS), doraise=True)\n'
        'py_compile.compile(str(KHK), doraise=True)\n'
        'py_compile.compile(str(KPF), doraise=True)\n',
        "the §5 compile set")
    mid = replace_once(
        mid,
        'print("P74T_PYCOMPILE_OK the r410+r412+r418 kit + the whole lmcint tree +"\n'
        '      " the inherited patch files")',
        'print("P74T_PYCOMPILE_OK the r410+r412+r418 kit + the NEW r421 hook +"\n'
        '      " the platform + the whole lmcint tree + the inherited patch"\n'
        '      " files")',
        "the §5 print")
    # 6) the LMC env block before any vllm/lmcache import (the H0a law)
    mid = replace_once(mid, "import vllm_gaudi.models as m  # noqa: E402\n",
                       env_block(slice_all) + "import vllm_gaudi.models as m  # noqa: E402\n",
                       "the LMC env block")
    # THE HANDOFF SLICE embedded verbatim after the resolver, with the
    # proof's own tail, before the final marker
    mid = replace_once(mid, 'print("P74T_IMAGE_ASSERTS_OK")',
                       slice_all + "\n" + PROOF_TAIL
                       + 'print("P74T_IMAGE_ASSERTS_OK")',
                       "the final marker seat")
    # the 4i anchors must all be census forms pinned at count 1 (every
    # before4 argument parsed as a literal -- the hook forms carry
    # embedded commas, so a string split would dice them)
    cnt = {r[1]: r[2] for r in list_rows(emitted("py_FORMS_HK.txt"), "FORMS_HK")}
    for node in ast.walk(ast.parse(R421_CHAIN)):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "before4"):
            if len(node.args) != 2:
                fail("a 4i chain link carries {} anchors".format(len(node.args)))
            for piece in node.args:
                if (not isinstance(piece, ast.Constant)
                        or not isinstance(piece.value, str)):
                    fail("a 4i anchor is not a plain string literal")
                if cnt.get(piece.value) != 1:
                    fail("a 4i anchor is not a count-1 census form: {!r}".format(
                        piece.value))
    return mid


# ---------------- the probe tool (authored; the 5c/5d/5e gates prove it) ---

def probe_tool(c, assert_text):
    # the FULL assert the build tool embeds is what the probe runs: its
    # md5 is pinned here, so the rig-side awk extraction must reproduce
    # THESE bytes (sections 1-6; the local dry-run covers 1-5 -- section
    # 6 needs the image's stack and runs FIRST in the probe)
    am = hashlib.md5((assert_text + "\n").encode("utf-8")).hexdigest()
    names = re.findall(r'^print\("(P74T_[A-Z0-9_]+)', assert_text, re.M)
    names += re.findall(r'_ho_gate\("(P74T_[A-Z0-9_]+)"', assert_text)
    if len(names) != len(MARKERS):
        fail("the assert carries {} marker names != the {} MARKERS".format(
            len(names), len(MARKERS)))
    if sorted(names) != sorted("P74T_" + n for n in MARKERS):
        fail("the assert's marker names disagree with the MARKERS tuple")
    marker_block = 'EXPECT_MARKERS="\\\n' + "".join(
        n + " \\\n" for n in sorted(names)) + '"\n'
    p = r'''#!/usr/bin/env bash
# r422_probe_p74t.sh -- THE PRE-BUILD PROBE (the r422 p74t build's front
# gate, run BEFORE r422_build_p74t.sh; the r419 standing law -- the class
# born at r419 after the r413 build validated only inside its own docker
# RUN, so a broken assert or a stale base burned a full image build).
# CPU-only, no engine boot, no GPU, --network none everywhere. The probe
# proves on the BASE image, in a TRANSIENT container, everything the
# build would only have proven mid-RUN:
#   1) the base is the right era (the manifest carries
#      p74s_built_by=r419 and does NOT yet carry p74t_fork_sha);
#   2) the staged tarball matches its sidecar md5;
#   3) the staged delta extracts to exactly the 3 overlay files at the
#      committed md5s (the r421 kit adapter + the NEW
#      sched_kv_config_handoff wheel hook + the platform [+1
#      _WHEEL_HOOKS entry]);
#   4) the assert embedded in the STAGED BUILD RUNNER extracts
#      BYTE-IDENTICAL to the text the generator authored + locally
#      dry-ran (md5-pinned below: the build's docker RUN and its
#      post-build re-run execute THESE bytes -- a dropped or edited
#      line refuses here);
#   5) THE FULL ASSERT (sections 1-6, all 32 markers: the 24 carried +
#      THE R421 HOOK-ORDER CHAIN + the 7 HANDOFF slice markers) runs
#      GREEN on the base image with the 3 overlay files bound
#      read-only at their site-packages paths + the ctx at /tmp/p74t_st
#      (ro) + the assert on its own ro path: the byte law, the EIGHT
#      inherited md5s, the 410-form census + the 27 GONE forms (THE
#      TWO-READER LAW), the AST census, the r398/r400/r402/r405/r407/
#      r410/r412/r418 ordering laws + THE R421 HOOK-ORDER LAW,
#      py_compile over the whole kit, the import smoke, the
#      registration/adapter chain, the itemsize probe, the DETECTOR
#      route proof, THE PUBLISH PROOF, THE SHADOW ROUTE PROOF, THE R418
#      HANDSHAKE, the r372 resolver, THE LMC ENV BLOCK + THE HANDOFF
#      SLICE (the r421 leg's own offline proof region: both install
#      routes in fresh processes, the wrap identity + the fail-loud on
#      the unhooked flatten, the scheduler-role walk through the REAL
#      connector factory, the dense-lane walk identity). The transient
#      mirrors the docker RUN seat for seat (the same __pycache__ wipe,
#      LD_LIBRARY_PATH and python call) -- section 6's first execution
#      is the probe's, never the docker build's.
# The probe writes $STAGE/p74t_probe_ok carrying the tarball md5 + the
# build-runner md5 -- THE PRE-BUILD PROBE GATE the build refuses without
# (R422_NO_PROBE / R422_PROBE_STALE); every ship DELETES the marker, so
# a re-generated assert can never ride an earlier pass.
# WORKING CANDIDATE validation only -- NOT a certificate (law 11: a
# certificate is cut only when EVERY certified model's lanes are ALL
# GREEN).
set -euo pipefail
BASE_TAG=vllm-arc:v0.30.0-b70-p74s
STAGE=/root/build/p74stage_r422
PDIR=/root/build/p74probe_r422
SP=/opt/venv/lib/python3.12/site-packages
TARBALL=$STAGE/p74t_delta_r422.tar
SIDECAR=$STAGE/p74t_delta_r422.tar.md5
KITF_AD=vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py
KITF_HK=vllm_gaudi/xpu/patches/sched_kv_config_handoff.py
KITF_PF=vllm_gaudi/xpu/platform.py
NEW_AD_MD5=@@ADMD5@@
NEW_HK_MD5=@@HKMD5@@
NEW_PF_MD5=@@PFMD5@@
ASSERT_MD5=@@ASSERT_MD5@@
# the 32 marker names the FULL assert must print (sorted, each once)
@@MARKERS@@
[ -d "$PDIR/ctx" ] || mkdir -p "$PDIR/ctx"

# 1) the base image present + the right era (built_by=r419, never
#    already-p74t)
docker image inspect "$BASE_TAG" >/dev/null 2>&1 \
  || { echo "R422_BASE_MISSING ($BASE_TAG absent -- restore the base image BEFORE this probe)"; exit 1; }
MBB=$(docker run --rm --network none --entrypoint /bin/bash "$BASE_TAG" \
  -c 'grep -o "p74s_built_by=[a-z0-9]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1' 2>/dev/null) || true
[ "$MBB" = "p74s_built_by=r419" ] \
  || { echo "R422_BASE_NOT_R419_BUILT (the manifest built_by is '$MBB')"; exit 1; }
MFOLD=$(docker run --rm --network none --entrypoint /bin/bash "$BASE_TAG" \
  -c 'grep -o "p74t_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1' 2>/dev/null) || true
[ -z "$MFOLD" ] \
  || { echo "R422_BASE_ALREADY_P74T (the manifest carries '$MFOLD')"; exit 1; }
echo "R422_BASE_ERA_OK (built_by=r419, no p74t fork sha)"

# 2) the staged tarball matches its sidecar
[ -f "$TARBALL" ] || { echo "R422_PROBE_NO_TARBALL ($TARBALL)"; exit 1; }
[ -f "$SIDECAR" ] || { echo "R422_PROBE_NO_SIDECAR ($SIDECAR)"; exit 1; }
EXP_MD5=$(cut -d' ' -f1 "$SIDECAR")
GOT_MD5=$(md5sum "$TARBALL" | cut -d' ' -f1)
[ "$GOT_MD5" = "$EXP_MD5" ] \
  || { echo "R422_PROBE_TARBALL_MD5_MISMATCH (rig=$GOT_MD5 sidecar=$EXP_MD5)"; exit 1; }
echo "R422_PROBE_TARBALL_OK ($GOT_MD5)"

# 3) the staged delta extracts to exactly the 3 overlay files at the
#    committed md5s; overlay.md5 (3 lines) joins the ctx
tar -xf "$TARBALL" -C "$PDIR/ctx" "$KITF_AD" "$KITF_HK" "$KITF_PF"
[ -f "$PDIR/ctx/$KITF_AD" ] || { echo "R422_PROBE_CTX_AD_MISSING"; exit 1; }
[ -f "$PDIR/ctx/$KITF_HK" ] || { echo "R422_PROBE_CTX_HK_MISSING"; exit 1; }
[ -f "$PDIR/ctx/$KITF_PF" ] || { echo "R422_PROBE_CTX_PF_MISSING"; exit 1; }
( cd "$PDIR/ctx" && md5sum "$KITF_AD" "$KITF_HK" "$KITF_PF" ) > "$PDIR/ctx/overlay.md5"
[ "$(wc -l < "$PDIR/ctx/overlay.md5")" = "3" ] \
  || { echo "R422_PROBE_OVERLAY_LEN ($(wc -l < "$PDIR/ctx/overlay.md5")) != 3"; exit 1; }
PAD=$(awk -v p="$KITF_AD" '$2 == p { print $1 }' "$PDIR/ctx/overlay.md5")
PHK=$(awk -v p="$KITF_HK" '$2 == p { print $1 }' "$PDIR/ctx/overlay.md5")
PPF=$(awk -v p="$KITF_PF" '$2 == p { print $1 }' "$PDIR/ctx/overlay.md5")
[ "$PAD" = "$NEW_AD_MD5" ] \
  || { echo "R422_PROBE_CTX_AD_MD5_MISMATCH ($PAD != $NEW_AD_MD5)"; exit 1; }
[ "$PHK" = "$NEW_HK_MD5" ] \
  || { echo "R422_PROBE_CTX_HK_MD5_MISMATCH ($PHK != $NEW_HK_MD5)"; exit 1; }
[ "$PPF" = "$NEW_PF_MD5" ] \
  || { echo "R422_PROBE_CTX_PF_MD5_MISMATCH ($PPF != $NEW_PF_MD5)"; exit 1; }
echo "R422_PROBE_CTX_OK (the 3 overlay files at the committed md5s)"

# 4) the assert embedded in the STAGED BUILD RUNNER extracts
#    BYTE-IDENTICAL to the generator's bytes (md5-pinned above)
BUILDRUN=/root/build/r422_build_p74t.sh
[ -f "$BUILDRUN" ] \
  || { echo "R422_PROBE_NO_BUILD_RUNNER ($BUILDRUN)"; exit 1; }
BR_MD5=$(md5sum "$BUILDRUN" | cut -d' ' -f1)
awk 'inf && /^ASSERT_EOF$/ { exit }
     inf { print }
     /cat > .\$CTX\/p74t_image_assert\.py. <<.ASSERT_EOF.$/ { inf=1 }' \
  "$BUILDRUN" > "$PDIR/assert_full.py"
[ -s "$PDIR/assert_full.py" ] \
  || { echo "R422_PROBE_EXTRACT_EMPTY (the staged build runner carries no assert fence)"; exit 1; }
GAM=$(md5sum "$PDIR/assert_full.py" | cut -d' ' -f1)
[ "$GAM" = "$ASSERT_MD5" ] \
  || { echo "R422_PROBE_ASSERT_MD5_MISMATCH (the staged build runner's embedded"
         " assert extracts to $GAM != the generator-pinned $ASSERT_MD5 --"
         " re-ship the r422 tool set)"; exit 1; }
echo "R422_PROBE_ASSERT_OK (the embedded assert extracts byte-identical: md5 $GAM)"

# 5) THE FULL ASSERT (sections 1-6, all 32 markers) runs GREEN on the
#    base image -- the SAME __pycache__ wipe + LD_LIBRARY_PATH + python
#    call the build's docker RUN makes: the transient mirrors the RUN
#    seat for seat, with the overlay bound read-only instead of copied.
#    The entrypoint is the build tool's own /bin/bash -- NEVER a venv
#    path (the image carries no /opt/venv/bin/bash: the r419 first
#    probe run died rc=127 before section 6 ever ran; the generator's
#    transient-mirror gate derives the token + the seat lines from the
#    build tool itself)
docker run --rm --network none \
  -v "$PDIR/ctx/$KITF_AD:$SP/$KITF_AD:ro" \
  -v "$PDIR/ctx/$KITF_HK:$SP/$KITF_HK:ro" \
  -v "$PDIR/ctx/$KITF_PF:$SP/$KITF_PF:ro" \
  -v "$PDIR/ctx:/tmp/p74t_st:ro" \
  -v "$PDIR/assert_full.py:/tmp/p74t_assert_full.py:ro" \
  --entrypoint /bin/bash "$BASE_TAG" \
  -c 'SP=/opt/venv/lib/python3.12/site-packages; \
      find $SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + || true; \
      export LD_LIBRARY_PATH=/opt/venv/lib:$SP/torch/lib; \
      /opt/venv/bin/python /tmp/p74t_assert_full.py' \
  > "$PDIR/probe_assert.log" 2>&1 \
  || { echo "R422_PROBE_FAILED rc=$? (the FULL assert refused on the base image)";
       echo "-- the log tail ($PDIR/probe_assert.log):";
       tail -30 "$PDIR/probe_assert.log"; exit 1; }
# the marker census: 32 P74T_ lines, the EXACT name set, each once
NMR=$(grep -c '^P74T_' "$PDIR/probe_assert.log" || true)
[ "$NMR" = "32" ] \
  || { echo "R422_PROBE_MARKER_CENSUS ($NMR P74T_ lines != 32 -- $PDIR/probe_assert.log)"; exit 1; }
GOTM=$(grep '^P74T_' "$PDIR/probe_assert.log" | cut -d' ' -f1 | sort | tr '\n' ' ')
[ "$GOTM" = "$EXPECT_MARKERS" ] \
  || { echo "R422_PROBE_MARKER_SET (got: $GOTM)"; exit 1; }
echo "R422_PROBE_ASSERT_RUN_OK (the FULL assert green on the base: 32 markers, each once)"

# the probe-ok marker: the build's front gate (the tarball md5 + the
# build-runner md5 -- the build compares BOTH against its own)
echo "$GOT_MD5 $BR_MD5" > "$STAGE/p74t_probe_ok"
echo "R422_PROBE_OK (the FULL assert green on the base, 32 markers -- --network none, no GPU, no engine boot)"
echo "NEXT: the build, in a SEPARATE ssh call --"
echo "  nohup setsid bash /root/build/r422_build_p74t.sh > /root/build/p74t_r422_build.log 2>&1 &"
echo "R422_DONE_PROBE"
'''
    nm = c["new"]["md5"]
    p = replace_once(p, "@@ADMD5@@", nm[KITF_AD], "the probe adapter md5")
    p = replace_once(p, "@@HKMD5@@", nm[KITF_HK], "the probe hook md5")
    p = replace_once(p, "@@PFMD5@@", nm[KITF_PF], "the probe platform md5")
    p = replace_once(p, "@@ASSERT_MD5@@", am, "the embedded assert md5 pin")
    p = replace_once(p, "@@MARKERS@@\n", marker_block, "the marker set")
    if "@@" in p:
        fail("the probe tool carries an unresolved sentinel")
    return p
# ---------------- the carried machinery ----------------
# THE CENSUS/EXTRACTION/MIRROR/DRY-RUN MACHINERY: carried from the
# r419 generator at the fad813da content commit (one sha, two
# roles) with the counted MACHINERY_RENAMES table -- the r397 law
# for generator-side machinery; machinery_gate() re-derives this
# file's own region from the blob at EVERY run, so a hand edit
# here refuses the generation
MACHINERY_RENAMES = (
    ('r419dry_', 'r422dry_', 1),
    ('for rel in KIT_PATHS9:', 'for rel in KIT_PATHS11:', 1),
    ('R419_SHA + ":" + rel', 'R422_SHA + ":" + rel', 1),
    ('    with open(os.path.join(ctx, "overlay.md5"), "w",\n'
     '              encoding="utf-8", newline="\\n") as fh:\n'
     '        fh.write("{}  {}\\n".format(c["md5"]["detector_new"], KITF_DE))\n'
     '        fh.write("{}  {}\\n".format(c["md5"]["shadow_new"], KITF_TS))\n',
     '    nm = c["new"]["md5"]\n'
     '    with open(os.path.join(ctx, "overlay.md5"), "w",\n'
     '              encoding="utf-8", newline="\\n") as fh:\n'
     '        fh.write("{}  {}\\n".format(nm[KITF_AD], KITF_AD))\n'
     '        fh.write("{}  {}\\n".format(nm[KITF_HK], KITF_HK))\n'
     '        fh.write("{}  {}\\n".format(nm[KITF_PF], KITF_PF))\n', 1),
    ('ST = pathlib.Path("/tmp/p74sst")', 'ST = pathlib.Path("/tmp/p74t_st")', 1),
    ('"p74s_image_assert.py")', '"p74t_image_assert.py")', 1),
    ('P74S_', 'P74T_', 5),
    ('the 14\n    §1-§5 markers', 'the 15\n    §1-§5 markers', 1),
    ('(§6 stays in-image: the wheel-hook route proofs + the r418\n'
     '    handshake need the installed lmcache + the real engine tree)."""',
     '(§6 stays in-image: the wheel-hook route proofs + the r418\n'
     '    handshake + THE HANDOFF SLICE need the installed lmcache + the real\n'
     '    engine tree)."""', 1),
    ('"/opt/venv/bin/python /tmp/p74sst/"', '"/opt/venv/bin/python /tmp/p74t_st/"', 1),
    ('p74s_assert_full.py', 'p74t_assert_full.py', 2),
    ('"/tmp/p74sst/p74s_image_assert.py"', '"/tmp/p74t_st/p74t_image_assert.py"', 1),
)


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
    at a materialized git-archive tree of the content pin -- the 15
    §1-§5 markers must print on this workstation BEFORE any rig contact
    (§6 stays in-image: the wheel-hook route proofs + the r418
    handshake + THE HANDOFF SLICE need the installed lmcache + the real
    engine tree)."""
    ci = assert_text.index(CUT)
    if not assert_text[:ci].endswith("\n"):
        fail("the §6 cut marker is not at a line start")
    cut = assert_text[:ci]
    tmp = tempfile.mkdtemp(prefix="r422dry_")
    for rel in KIT_PATHS11:
        dest = os.path.join(tmp, rel.replace("/", os.sep))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "wb") as fh:
            fh.write(git_bytes(["show", R422_SHA + ":" + rel]))
    ctx = os.path.join(tmp, "_ctx")
    os.makedirs(ctx)
    nm = c["new"]["md5"]
    with open(os.path.join(ctx, "overlay.md5"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write("{}  {}\n".format(nm[KITF_AD], KITF_AD))
        fh.write("{}  {}\n".format(nm[KITF_HK], KITF_HK))
        fh.write("{}  {}\n".format(nm[KITF_PF], KITF_PF))
    cut = replace_once(
        cut, 'SP = pathlib.Path("/opt/venv/lib/python3.12/site-packages")',
        "SP = pathlib.Path({!r})".format(tmp), "the dry-run SP")
    cut = replace_once(cut, 'ST = pathlib.Path("/tmp/p74t_st")',
                       "ST = pathlib.Path({!r})".format(ctx), "the dry-run ST")
    apath = os.path.join(ctx, "p74t_image_assert.py")
    wr(apath, cut)
    proc = subprocess.run([sys.executable, apath], capture_output=True)
    out = proc.stdout.decode("utf-8", "replace")
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace")[-4000:]
        fail("the dry-run refused (rc {}): {}".format(proc.returncode, tail))
    for name in DRYRUN_MARKERS:
        if "P74T_" + name not in out:
            fail("the dry-run output lost the P74T_{} marker".format(name))
    if out.count("P74T_") != len(DRYRUN_MARKERS):
        fail("the dry-run printed {} P74T_ markers != {}".format(
            out.count("P74T_"), len(DRYRUN_MARKERS)))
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
                                     or "/opt/venv/bin/python /tmp/p74t_st/"
                                     in s)]
    if len(seat) != 3:
        fail("the build's docker RUN carries {} seat statements != 3:"
             " {}".format(len(seat), seat))
    head = "-c 'SP="
    a = probe.index(head) + len(head)
    tail = "p74t_assert_full.py'"
    body = probe[a:probe.index(tail, a) + len(tail) - 1]
    got = stmts(body)
    for want in seat:
        want = want.replace("/tmp/p74t_st/p74t_image_assert.py",
                            "/tmp/p74t_assert_full.py")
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
# ---------------- the r422 gates + main (authored) ----------------

PAIRS8 = (("needA", "FORMS_AD"), ("GONEA", "GONE_FORMS_AD"),
          ("needD", "FORMS_DE"), ("GONED", "GONE_FORMS_DE"),
          ("needS", "FORMS_TS"), ("GONES", "GONE_FORMS_TS"),
          ("needH", "FORMS_HK"), ("needP", "FORMS_PF"))


def _is_builtin(nm):
    """True when the name resolves through the builtins table (no
    mid-file import: the generator keeps every import at the top)"""
    bi = globals().get("__builtins__")
    table = getattr(bi, "__dict__", bi)
    return nm in table


def _binds_anywhere(tree):
    """every name bound anywhere in the tree -- defs, assigns, args,
    imports, except-as, global/nonlocal, comprehension targets: the
    collision-class floor"""
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                            ast.ClassDef)):
            out.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            out.add(node.id)
        elif isinstance(node, ast.alias):
            out.add(node.asname or node.name.split(".")[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            out.add(node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            out.update(node.names)
        elif isinstance(node, ast.arg):
            out.add(node.arg)
    return out


def _module_binds(tree):
    """the MODULE-LEVEL binds only -- the names a later module-level
    statement can read without a forward reference; function, lambda,
    class and comprehension interiors are isolated scopes and skipped"""
    out = set()

    def visit(node):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            out.add(node.id)
            for child in ast.iter_child_nodes(node):
                visit(child)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            out.add(node.name)
            for child in ast.iter_child_nodes(node):
                visit(child)
        elif isinstance(node, (ast.Lambda, ast.FunctionDef,
                              ast.AsyncFunctionDef, ast.ClassDef,
                              ast.comprehension)):
            return
        else:
            for child in ast.iter_child_nodes(node):
                visit(child)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                            ast.ClassDef)):
            out.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                out.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                out.add(alias.asname or alias.name)
        else:
            visit(node)
    return out


def _ambient_gate(assert_text, slice_all):
    """THE AMBIENT LAW: every free name the slice reads is bound inside
    the slice, a builtin, or one of the five AMBIENT names -- and the
    carrier module-binds all five BEFORE the slice offset (the r422
    handoff proof's scope-aware census, re-proved on the embed at
    every generation)"""
    sl_tree = ast.parse(slice_all)
    sl_binds = _binds_anywhere(sl_tree)
    free = set()
    for sub in ast.walk(sl_tree):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            free.add(sub.id)
    free -= sl_binds
    free = {n for n in free if not _is_builtin(n)}
    extra = sorted(free - set(AMBIENT))
    if extra:
        fail("the slice reads free names beyond the AMBIENT contract:"
             " {}".format(extra))
    before = ast.parse(assert_text[:assert_text.index(slice_all)])
    missing = sorted(n for n in AMBIENT if n not in _module_binds(before))
    if missing:
        fail("the carrier does not module-bind the ambient names before"
             " the slice: {}".format(missing))


def _collision_gate(assert_text, slice_all):
    """THE CARRIER-COLLISION LAW: the carrier binds no _ho_/_Ho/_HO_
    name anywhere (the class the slice owns), the slice rebinds no
    carrier module name (the slice's json/logging/subprocess imports
    are its own -- the carrier holds none), and the after-part reads
    only slice-bound or builtin names, never a carrier name across
    the boundary"""
    a = assert_text.index(slice_all)
    z = a + len(slice_all)
    before = _binds_anywhere(ast.parse(assert_text[:a]))
    after = _binds_anywhere(ast.parse(assert_text[z:]))
    carrier_ho = sorted(n for n in (before | after)
                        if n.startswith(HO_PREFIXES))
    if carrier_ho:
        fail("the carrier binds a slice-owned name class: {}".format(
            carrier_ho))
    sl_mod = _module_binds(ast.parse(slice_all))
    car_mod = (_module_binds(ast.parse(assert_text[:a]))
               | _module_binds(ast.parse(assert_text[z:])))
    bad = sorted(sl_mod & car_mod)
    if bad:
        fail("the slice rebinds carrier module names: {}".format(bad))
    unresolved = set()
    for sub in ast.walk(ast.parse(assert_text[z:])):
        if (isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
                and sub.id not in sl_mod and not _is_builtin(sub.id)):
            unresolved.add(sub.id)
    if unresolved:
        fail("the after-part reads non-slice names across the boundary:"
             " {}".format(sorted(unresolved)))


def _dict_assign(text, name):
    """the module-level dict literal bound to `name` (literal_eval'd,
    insertion order preserved)"""
    for node in ast.parse(text).body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == name
                and isinstance(node.value, ast.Dict)):
            return ast.literal_eval(node.value)
    fail("no module-level dict bind named " + name)


def _env_gate(assert_text, slice_all):
    """THE CARRIER ENV LAW (H0a): the carrier's _ARC_LMC_ENV dict is
    item-for-item the slice's own _HO_LMC_ENV (AST-derived at emission,
    re-proved here) and is set BEFORE the first vllm/lmcache import so
    the lmcache config singleton sees the lane's posture"""
    car = _dict_assign(assert_text, "_ARC_LMC_ENV")
    sl = _dict_assign(slice_all, "_HO_LMC_ENV")
    if list(car.items()) != list(sl.items()):
        fail("the carrier env dict diverges from the slice's own")
    env_line = None
    first_engine = None
    for node in ast.parse(assert_text).body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "_ARC_LMC_ENV"):
            if env_line is not None:
                fail("the assert carries more than one _ARC_LMC_ENV bind")
            env_line = node.lineno
        if isinstance(node, ast.Import):
            mods = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = [node.module or ""]
        else:
            mods = []
        for m in mods:
            if m.split(".")[0] in ("vllm", "vllm_gaudi", "lmcache"):
                if first_engine is None:
                    first_engine = node.lineno
                break
    if env_line is None:
        fail("the assert carries no _ARC_LMC_ENV module bind")
    if first_engine is None or env_line > first_engine:
        fail("the LMC env block does not precede the first engine import")


# ---- THE SLICE-HEAD LAWS + THE PARSE GATE (born at the r422 ship) ----
# The first r422 trio passed every text gate and two of its three tools
# did not parse: four carry slices dropped their start marker (the class
# slice_once's own docstring records from r419) and the authored ship
# tail echoed a literal quote one backslash short ('\"' where the r419
# template emits '\\"'). The ship died at the bash parse BEFORE its
# first ssh -- the rig untouched -- so the class cost a run, not a
# build. Three laws make it structural:
#   1) a carry goes through slice_with_head (the head by construction);
#   2) _head_gate: every head stands in its tool EXACTLY once, the head
#      table is exactly this file's own slice_with_head sites, and raw
#      slice_once lives only in the frozen readers;
#   3) _parse_gate: bash -n over the exact bytes about to be written --
#      the only gate that sees quote parity.
# rows are (the call-site marker, the form the tool carries AFTER the
# counted renames)
SLICE_HEADS = {
    "ship": (
        ('echo "== shipping (md5 verified in separate ssh calls)"',
         'echo "== shipping (md5 verified in separate ssh calls)"'),
        ("# the serve build law, RIG-SIDE", "# the serve build law, RIG-SIDE"),
    ),
    "build": (
        ("# --- base image refuses:", "# --- base image refuses:"),
        ("# --- staged delta refuses", "# --- staged delta refuses"),
        ('[ -f "$STAGE/p74s_probe_ok" ]', '[ -f "$STAGE/p74t_probe_ok" ]'),
    ),
}
# the functions allowed a RAW slice_once: each reads a block OUT -- the
# needle functions' bodies (their defs are censused in ship_tool), the
# proof's handoff slice, the r419 assert, the machinery identity, and
# slice_with_head itself; a new raw slice is a reviewed edit HERE,
# never an accident
SLICE_READERS = ("slice_with_head", "ship_needle_functions", "handoff_slice",
                 "assert_content", "machinery_gate")


def _head_gate(tools):
    """THE HEAD GATE, three censuses in order: THE READER LAW (raw
    slice_once only from the frozen readers -- a carry reverted to a raw
    slice refuses HERE, where the table census cannot mask it), THE
    CENSUS OF THE CENSUS (the head table's call-site markers are EXACTLY
    the start markers of this file's own slice_with_head calls: a carry
    without a row, a row without a carry, a non-literal marker), THE
    COUNT (every head stands in its tool exactly once: 0 is a dropped
    head, 2 a doubled carry). Reads its own source, as machinery_gate
    does"""
    tree = ast.parse(rd(os.path.abspath(__file__)))
    heads, raw, stack = {}, {}, []

    class _Calls(ast.NodeVisitor):
        def visit_FunctionDef(self, node):
            stack.append(node.name)
            self.generic_visit(node)
            stack.pop()

        def visit_Call(self, node):
            if isinstance(node.func, ast.Name):
                if node.func.id == "slice_with_head":
                    arg = node.args[1] if len(node.args) > 1 else None
                    if not isinstance(arg, ast.Constant) or not isinstance(
                            arg.value, str):
                        fail("a slice_with_head start marker at line {} is"
                             " not a string literal".format(node.lineno))
                    heads.setdefault(arg.value, ".".join(stack))
                elif node.func.id == "slice_once":
                    raw.setdefault(".".join(stack), node.lineno)
            self.generic_visit(node)

    _Calls().visit(tree)
    for func, line in sorted(raw.items()):
        if func.split(".")[-1] not in SLICE_READERS:
            fail("a raw slice_once at line {} lives in {!r}, not one of the"
                 " readers {} -- a carry goes through slice_with_head"
                 .format(line, func, SLICE_READERS))
    table = {call for rows in SLICE_HEADS.values() for call, _final in rows}
    if set(heads) != table:
        fail("the census of the census: the slice_with_head sites and the"
             " head table disagree (rows without a carry {}; carries"
             " without a row {})".format(
                 sorted(table - set(heads)), sorted(set(heads) - table)))
    if sorted(tools) != sorted(SLICE_HEADS):
        fail("the head gate got the tools {} != the table's {}".format(
            sorted(tools), sorted(SLICE_HEADS)))
    for tool, rows in sorted(SLICE_HEADS.items()):
        for _call, final in rows:
            n = tools[tool].count(final)
            if n != 1:
                fail("the {} tool carries the slice head {!r} {} != 1 times"
                     " (0 is a dropped head, 2 a doubled carry)".format(
                         tool, final, n))


def _bash_exe():
    """the bash of the parse gate: an ABSOLUTE path, never the bare name
    (on Windows CreateProcess reaches System32's WSL shim before the
    PATH -- the bare-bash law), proven by its own --version; ARC_BASH
    may name one"""
    cands = [os.environ.get("ARC_BASH"), shutil.which("bash")]
    root = shutil.which("git")
    for _ in range(3):
        root = os.path.dirname(root) if root else None
        if root:
            cands.append(os.path.join(root, "usr", "bin", "bash.exe"))
    if os.environ.get("EXEPATH"):
        cands.append(os.path.join(os.environ["EXEPATH"], "usr", "bin",
                                  "bash.exe"))
    for cand in cands:
        if not cand or not os.path.isfile(cand):
            continue
        proc = subprocess.run([cand, "--version"], stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=60)
        if proc.returncode == 0 and b"GNU bash" in proc.stdout:
            return cand
    fail("the parse gate found no GNU bash (ARC_BASH may name one)")


def _parse_gate(ship, build, probe):
    """THE PARSE GATE: each emitted tool PARSES -- bash -n over the exact
    bytes the next step writes (stdin, no file, nothing executed)"""
    exe = _bash_exe()
    for name, text in (("ship", ship), ("build", build), ("probe", probe)):
        proc = subprocess.run([exe, "--norc", "-n"], input=text.encode("utf-8"),
                              capture_output=True, timeout=120)
        if proc.returncode != 0:
            fail("the emitted {} tool does not parse (bash -n rc={}): {}"
                 .format(name, proc.returncode,
                         proc.stderr.decode("utf-8", "replace").strip()[:400]))


def machinery_gate():
    """THE MACHINERY GATE: the carried machinery region is byte-identical
    to the fad813da blob region + the counted MACHINERY_RENAMES --
    proven against THIS file's own text at every run (the extractor was
    the one-off emission; this gate is the law, so a hand edit to the
    carried machinery refuses the generation). The slice markers are
    composed at run time so the gate's own needles never appear in
    the file"""
    start = "def _list_block" + "(text, head):"
    self_end = "\n" + "# ---------------- the r422 gates + main (authored)"
    blob_end = "\n" + "def main():"
    self_text = rd(os.path.abspath(__file__))
    region, _, _ = slice_once(self_text, start, self_end, False,
                              "the self machinery region")
    want, _, _ = slice_once(blob_text(R422_SHA, R419_GEN_REL), start,
                            blob_end, False, "the blob machinery")
    for old, new, count in MACHINERY_RENAMES:
        want = replace_all(want, old, new, count, "the machinery rename")
    for bad in ("p74sst", "P74S_", "r419dry_", "R419_", "r419_"):
        if bad in want:
            i = want.index(bad)
            fail("the re-derived machinery carries {!r} at {!r}".format(
                bad, want[max(0, i - 60):i + 60]))
    if want != region:
        fail("the generator's machinery region drifted from the blob +"
             " the counted renames (hand edit or stale emission)")


def main():
    machinery_gate()
    c = census_load()
    nb = needle_block(c)
    proof, pins = proof_file()
    slice_all = handoff_slice(proof)
    ship = ship_tool(c, nb, emitted("emitted_echo.txt"))
    assert_text = assert_content(c, slice_all, pins)
    build = build_tool(c, nb, assert_text)
    probe = probe_tool(c, assert_text)

    # 1) the eight assert lists match the census exactly
    for tok, head in PAIRS8:
        rows = list_rows(_list_block(assert_text, head), head)
        if len(rows) != c["counts"][tok]:
            fail("the assert {} rows {} != the census {}".format(
                head, len(rows), c["counts"][tok]))

    # 2) the bash needles and the python rows pair by (class, label):
    #    same form (the POSIX-unescaped bytes), same count (the GONE
    #    rows carry no count and their needles carry None) -- and the
    #    (class, label) keys are lossless (a duplicated label would
    #    silently drop a needle from the dict)
    bash_needles = _bash_needles(nb)
    if len(bash_needles) != len(c["pins"]):
        fail("the needle block carries {} (class, label) keys != the {}"
             " pins".format(len(bash_needles), len(c["pins"])))
    for tok, head in PAIRS8:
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
    #    across the emitted block + the ship tool + the build tool
    emb = needle_lines(nb)
    if not emb:
        fail("the emitted needle block carries no needle lines")
    if emb != needle_lines(ship) or emb != needle_lines(build):
        fail("the ship/build needle lines are not byte-identical to"
             " the emitted block (the tool-pair consistency law)")

    # 4) the 32 markers each fire exactly once (25 print-form + the 7
    #    _ho_gate slice markers); no era leftovers; no sentinels
    for name in MARKERS:
        if name.startswith("HANDOFF_"):
            n = assert_text.count('_ho_gate("P74T_' + name + '"')
        else:
            n = assert_text.count('print("P74T_' + name)
        if n != 1:
            fail("the P74T_{} marker fires {} != 1 in the assert".format(
                name, n))
    for bad in ("P74S_", "/tmp/p74sst", "p74s_image_assert.py"):
        if bad in assert_text:
            i = assert_text.index(bad)
            fail("the assert text still carries {!r} at {!r}".format(
                bad, assert_text[max(0, i - 60):i + 60]))
    for name, text in (("ship", ship), ("build", build), ("probe", probe)):
        if '"R419_' in text or '"R413_' in text or "P74O" in text:
            fail("the {} tool carries a stale gate marker".format(name))
        if "@@" in text:
            fail("the {} tool carries an unresolved sentinel".format(name))

    # 5) the fence re-extraction: the build tool's heredoc is the assert
    a = build.index(FENCE_OPEN) + len(FENCE_OPEN)
    b = build.index(FENCE_CLOSE, a)
    if build[a:b] != assert_text:
        fail("the build tool's fence does not carry the assert"
             " byte-identical")
    if build.count("ASSERT_EOF") != 2:
        fail("the build tool carries {} ASSERT_EOF bytes != 2".format(
            build.count("ASSERT_EOF")))

    # 5b) the probe pins the embedded assert's md5 exactly once (the
    #     rig-side awk extraction must reproduce these bytes) + every
    #     one of the 32 marker names exactly once (its EXPECT_MARKERS)
    am = hashlib.md5((assert_text + "\n").encode("utf-8")).hexdigest()
    if probe.count(am) != 1:
        fail("the probe pins the embedded assert's md5 {} != 1 times".format(
            probe.count(am)))
    for name in MARKERS:
        if probe.count("P74T_" + name) != 1:
            fail("the probe carries P74T_{} {} != 1 times".format(
                name, probe.count("P74T_" + name)))

    # 5c) THE PROBE-EXTRACTION GATE: the probe's awk program, REALLY
    #     run on the emitted build tool, reproduces the pinned md5
    _probe_extraction_gate(probe, build, am)
    # 5d) THE TRANSIENT-MIRROR GATE: the probe's transient rides ONLY
    #     docker-run forms the build tool itself carries
    _transient_mirror_gate(probe, build)
    # 5e) THE SHELL-NAME GATE: every tool reads no name it never
    #     assigns (set -u kills the first bare read at rig runtime,
    #     in a stretch no dry-run covers); each tool's own canonical
    #     dropped line replays as the census's self-mutation
    for label, text, drop, name in (
        ("the ship tool", ship, "DST=/root/build/p74stage_r422\n", "DST"),
        ("the build tool", build,
         "BUILT=$(date -u +%Y-%m-%dT%H:%M:%SZ)\n", "BUILT"),
        ("the probe tool", probe, "PDIR=/root/build/p74probe_r422\n", "PDIR"),
    ):
        _shell_name_gate(label, text, drop, name)
    # 5f) THE HEAD GATE: every slice start marker a carry consumes stands
    #     in its tool exactly once, the head table is exactly this file's
    #     own carry sites, and raw slice_once lives only in the readers
    _head_gate({"ship": ship, "build": build})
    # 5g) THE PARSE GATE: the three emitted tools PARSE (bash -n over
    #     the exact bytes about to be written -- the only gate that sees
    #     quote parity)
    _parse_gate(ship, build, probe)

    # 6) the assert compiles + passes the undefined-name/redefinition
    #    face (the slice rides inside it -- its ambient reads resolve
    #    through the carrier, its ho names are its own)
    try:
        compile(assert_text, "p74t_image_assert.py", "exec")
    except SyntaxError as exc:
        fail("the assert text does not compile: {}".format(exc))
    proc = subprocess.run(
        [sys.executable, "-m", "ruff", "check",
         "--stdin-filename", "p74t_image_assert.py",
         "--select", "F821,F811,F841", "--output-format", "concise", "-"],
        input=assert_text.encode("utf-8"), capture_output=True)
    if proc.returncode != 0:
        fail("ruff refused the assert (rc {}): {} {}".format(
            proc.returncode, proc.stdout.decode("utf-8", "replace"),
            proc.stderr.decode("utf-8", "replace")))

    # 6b) THE SLICE LAWS on the assembled assert (the r422 additions)
    _ambient_gate(assert_text, slice_all)
    _collision_gate(assert_text, slice_all)
    _env_gate(assert_text, slice_all)

    # 7) the law-8 identity scan (tracked tools carry no addresses, no
    #    usernames, no workstation temp paths)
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

    # 9) THE LOCAL EMBEDDED-ASSERT DRY-RUN (15 markers, no rig contact;
    #     the slice is §6-land and first executes in the probe)
    dry_run(c, assert_text)

    # 10) the derivation diffs (the r419 blobs at the content pin ->
    #     the emitted tools; banked with the leg)
    ship19 = blob_text(R422_SHA, R419_SHIP_REL)
    d = "\n".join(difflib.unified_diff(
        ship19.splitlines(), ship.splitlines(),
        fromfile="r419_ship_p74s.sh", tofile="r422_ship_p74t.sh",
        lineterm=""))
    wr(SHIP_DIFF, d + "\n")
    build19 = blob_text(R422_SHA, R419_BUILD_REL)
    d = "\n".join(difflib.unified_diff(
        build19.splitlines(), build.splitlines(),
        fromfile="r419_build_p74s.sh", tofile="r422_build_p74t.sh",
        lineterm=""))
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

    print("R422_MAKE_OK (ship md5 {}, build md5 {}, probe md5 {},"
          " assert md5 {}, the handoff slice {})".format(
              hashlib.md5(ship.encode("utf-8")).hexdigest(),
              hashlib.md5(build.encode("utf-8")).hexdigest(),
              hashlib.md5(probe.encode("utf-8")).hexdigest(),
              am, SLICE_MD5))


if __name__ == "__main__":
    main()
