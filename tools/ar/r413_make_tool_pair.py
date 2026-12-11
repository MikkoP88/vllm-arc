#!/usr/bin/env python3
"""r413_make_tool_pair.py -- GENERATE the r413 tool pair (the r409b
tracked-generator precedent: the pair is assembled from mechanically
EXTRACTED verbatim blocks -- the 201-line adapter needle region + the
r411 in-image assert -- plus the authored r413 sections, so every
carried needle line and every carried assert section is
TRANSCRIPTION-FREE).

Inputs (read at generation time, never guessed):
  - tools/ar/r411_ship_p74q.sh + tools/ar/r411_build_p74q.sh (the r411
    pair, the extraction sources)
  - the r413 needle-derivation output (emitted_detector_bash.txt +
    emitted_detector_python.txt from tools/ar/r413_derive_needles.py,
    the r397 derivation already run green)

Outputs: tools/ar/r413_ship_p74r.sh + tools/ar/r413_build_p74r.sh.

Every extraction asserts its exact boundary (a moved or edited marker
refuses generation); every replacement asserts the needle matches
exactly once. After writing, the tool-pair consistency gate re-parses
BOTH generated tools' needle lines and refuses on any byte difference
(the law the r411 landing established), and the needle census must
equal the derivation's own counts (201 adapter + 12 carried r410 + 19
new r412 + 16 GONEA + 7 GONED).

The r413 delta vs the r411 pair (each change authored or
replace-once, never blind-renamed):
  ship: the 1-file overlay law (the detector only; the adapter joins
  the inherited set -- 8 files) / the emitted detector needle block /
  the R413_PIN_KIT counts; build: the p74q base refuses / the
  staged-delta 1 file + the base-adapter extraction (needA greps the
  base's byte-identical bytes, pinned md5-first) / the same needle
  block / the assert heredoc patched: the 1-file BYTES, the EIGHT
  inherited md5s, the emitted FORMS_DE/GONE_FORMS_DE, the R412_ORDER
  chains, the extended DETECTOR_OK, then the global P74Q_ -> P74R_
  rename; Dockerfile: the p74r manifest (parent p74q / grandparent
  p74p / great-grandparent p74o).
"""

import os
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# env-derived, never a hard-coded user path (law 8: identities stay out
# of tracked bytes); under the MSYS shell gettempdir() resolves to the
# materialization dir the derive tool reads from.
D = os.path.join(tempfile.gettempdir(), "r413derive")
R411_SHIP = os.path.join(REPO, "tools", "ar", "r411_ship_p74q.sh")
R411_BUILD = os.path.join(REPO, "tools", "ar", "r411_build_p74q.sh")
OUT_SHIP = os.path.join(REPO, "tools", "ar", "r413_ship_p74r.sh")
OUT_BUILD = os.path.join(REPO, "tools", "ar", "r413_build_p74r.sh")

R412_SHA = "166e69b8f10557c14e3796fff67d6f8352dff0e8"
P74Q_SHA = "5b724a4fdef693300955621df4530ac93311d148"
P74P_SHA = "c95a9744eddb61184c7d3530bd8e1e24491ee8a5"
P74O_SHA = "6281109abd73a764179be7429bb4136c20d39298"
NEW_AD_MD5 = "1c4ae5e92f6179db074c93952d89a869"   # unchanged, the p74q bytes
NEW_DE_MD5 = "ed68d3793e481417bd5cfd8977b88169"   # the r412 detector


def rd(p):
    with open(p, encoding="utf-8", newline="") as fh:
        return fh.read()


def wr(p, text):
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def replace_once(content, old, new, tag):
    n = content.count(old)
    if n != 1:
        raise SystemExit("R413_MAKE_FAIL: {} needle matched {} times "
                         "(expected 1): {!r}".format(tag, n, old[:80]))
    return content.replace(old, new)


def slice_once(content, start_marker, end_marker, end_inclusive, tag):
    i = content.count(start_marker)
    if i != 1:
        raise SystemExit("R413_MAKE_FAIL: {} start marker matched {} "
                         "times".format(tag, i))
    a = content.index(start_marker)
    b = content.index(end_marker)
    if b < a:
        raise SystemExit("R413_MAKE_FAIL: {} end before start".format(tag))
    if end_inclusive:
        b += len(end_marker)
    return content[a:b], content[:a], content[b:]


# ---------------------------------------------------------------------------
# 1) the needle block (shared byte-identically by both tools)
# ---------------------------------------------------------------------------
def needle_block():
    ship = rd(R411_SHIP)
    region, _, _ = slice_once(
        ship,
        "# r389 anchors (inherited from p74j)",
        'echo "R411_PIN_KIT_OK',
        False,
        "ship needle region",
    )
    drop_lines = {
        "# r410 anchors (the detector half: the pair-row guard + the "
        "strided= announce)",
        "# the p74p-era detector stale forms (the r409b convicted sites)",
        "# rung, the adapter half)",
    }
    out = []
    for ln in region.splitlines():
        if ln.startswith("needD ") or ln.startswith("GONED "):
            continue  # replaced by the emitted r413 derivation block
        if ln in drop_lines:
            continue
        if ln == "# r410 anchors (the FA2-pool view + the fail-loud " \
                 "refusal -- new this":
            out.append("# r410 anchors (the FA2-pool view + the "
                       "fail-loud refusal -- CARRIED")
            out.append("# from p74q, the adapter half)")
            continue
        if ln == "# or any pre-r410 kit -- fails HERE, at ship time)":
            out.append("# or any pre-r410 ADAPTER -- fails HERE, at ship "
                       "time; the detector")
            out.append("# refusals below add the p74q era)")
            continue
        out.append(ln)
    out.append("# the detector needle block -- the r413 derivation output "
               "(the r397")
    out.append("# law: DERIVED against the actual {} bytes + proven "
               "against BOTH".format(R412_SHA[:7]))
    out.append("# prior generations; byte-identical to the build tool's "
               "block, the")
    out.append("# tool-pair consistency law)")
    emitted = rd(os.path.join(D, "emitted_detector_bash.txt")).rstrip("\n")
    out.extend(emitted.splitlines())
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# 2) the in-image assert heredoc (extracted from the r411 build tool +
#    the replace-once patch set)
# ---------------------------------------------------------------------------
def assert_content():
    build = rd(R411_BUILD)
    content, head, tail = slice_once(
        build,
        'cat > "$CTX/p74q_image_assert.py" <<\'ASSERT_EOF\'\n',
        "\nASSERT_EOF",
        True,
        "assert heredoc",
    )
    inner = content[len('cat > "$CTX/p74q_image_assert.py" '
                        "<<\'ASSERT_EOF\'\n"):]
    inner = inner[: -len("\nASSERT_EOF")]

    # R1: the docstring
    old_doc, pre, post = slice_once(
        inner, '"""p74q_image_assert.py',
        'CPU-only (no device dependency)."""', True, "docstring")
    new_doc = '''"""p74r_image_assert.py -- the r413 P7.7b r412-kit candidate in-image
proof. Runs INSIDE the image build (byte-staged, not arg-templated).
Proves against the image's OWN INSTALLED bytes: the 1-file kit overlay
(the r412 detector) installed byte-identical to the staged committed
bytes; the EIGHT inherited kit md5s (the adapter -- byte-identical to
the p74q bytes, proven by the ship's delta gate -- + the
r387-proven 7); the converged-repair forms live (r389 walk + r390
third class + r393 itemsize + r396 per-attention-group + r398 the
mamba pool-view fix + r400 the block-outermost stride-law fix + r402
the per-layer seed-sizing fix + r405 the load-path byte-view fix +
r407 the load-side seed-expectation fix + the r410 FA2-pool view +
fail-loud refusal + detector pair-row guard + THE r412 ninth-defect
detector fix) with the 23 stale forms PROVEN GONE (the stale-image
refusal: 16 carried adapter + 4 p74p-era detector + 3 NEW p74q-era
detector); the AST structure census; the r398 + r400 + r402 + r405 +
r407 + r410 ORDERING LAWS (carried) + THE r412 DETECTOR ORDERING LAW
(the r410 comment before the stride read before the r412
ninth-defect comment before the _nh2 flag before the _nh1 flag before
the disjunction gate before the metadata-only canonicalization before
the bs resolve before the announce -- the strided= tail before the
form= tail, the form= LAST); py_compile clean over the whole kit; the
import smoke (the kit module imports through the ENGINE path, the new
symbols live) + the inherited registration/adapter chain + THE
DETECTOR ROUTE PROOF (the r410+r412 override installs through the
ENGINE-path wheel hook: VLLM_Detector.discover IS _arc_discover, the
_nh1 flag + the metadata-only permute + the form= announce tail live
in its source, the p74p-era contiguity gate + the r410-era dim-1-only
triple GONE -- the exact registration route the ninth-defect fix
rides) + the r372 idx-dtype resolver + THE ITEMSIZE PROBE (the r393
law: the torch dtype-API assumption re-proven on THIS image before any
boot rides it). CPU-only (no device dependency)."""'''
    inner = pre + new_doc + post

    # R2: the staging dir
    inner = replace_once(inner, 'ST = pathlib.Path("/tmp/p74qst")',
                         'ST = pathlib.Path("/tmp/p74rst")', "ST path")

    # R3: section 1 (the 1-file byte law)
    old_s1, pre, post = slice_once(
        inner, "# 1) the byte law: the staged files installed byte-identical",
        "\n\n# 2) the SEVEN inherited kit md5s", False, "section 1")
    new_s1 = '''# 1) the byte law: the staged file installed byte-identical (1 file)
man = {}
for ln in (ST / "overlay.md5").read_text(encoding="utf-8").splitlines():
    md5, _, rel = ln.partition("  ")
    man[rel.lstrip("*").strip()] = md5
assert len(man) == 1, "manifest files {} != 1".format(len(man))
for rel in sorted(man):
    p = SP / rel
    assert p.is_file(), "missing installed {}".format(rel)
    got = hashlib.md5(p.read_bytes()).hexdigest()
    assert got == man[rel], "{}: installed {} != staged {}".format(rel, got, man[rel])
print("P74R_BYTES_OK 1 file installed byte-identical (the r412"
      " lmcint/lmc_kvfmt_detector.py md5 {})".format(
          hashlib.md5((SP / "vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py").read_bytes()).hexdigest()))'''
    inner = pre + new_s1 + post

    # R4a: the section-2 comment (SEVEN -> EIGHT)
    inner = replace_once(
        inner,
        "# 2) the SEVEN inherited kit md5s (the r387-proven set minus the\n"
        "#    detector, now an overlay file; a corrupted base refuses here)",
        "# 2) the EIGHT inherited kit md5s (the adapter -- byte-identical\n"
        "#    to the p74q bytes, proven by the ship's delta gate -- + the\n"
        "#    r387-proven 7; a corrupted base refuses here)",
        "section 2 comment")

    # R4b: the adapter joins the INHERITED list head
    inner = replace_once(
        inner,
        'INHERITED = [\n    ("vllm_gaudi/xpu/patches/lmcache_hma_connector.py",',
        'INHERITED = [\n    ("vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py",\n'
        '     "{}"),\n    ("vllm_gaudi/xpu/patches/lmcache_hma_connector.py",'.format(NEW_AD_MD5),
        "inherited adapter entry")

    # R4c: the section-2 print
    inner = replace_once(
        inner,
        'print("P74Q_INHERITED_OK the 7 inherited kit files byte-identical '
        'to"\n      " the r387-proven set (the overlay is 2 files)")',
        'print("P74R_INHERITED_OK the 8 inherited kit files byte-identical '
        '(the"\n      " adapter == the p74q bytes + the r387-proven 7 -- '
        'the overlay is"\n      " 1 file)")',
        "section 2 print")

    # R5 + R6: the emitted FORMS_DE / GONE_FORMS_DE
    emitted_py = rd(os.path.join(D, "emitted_detector_python.txt"))
    split_at = emitted_py.index("]\nGONE_FORMS_DE = [")
    forms_de = emitted_py[: split_at + 1]          # through the closing ]
    gone_de = "GONE_FORMS_DE = [" + emitted_py[split_at + len("]\nGONE_FORMS_DE = ["):]
    old_fd, pre, post = slice_once(
        inner, "\nFORMS_DE = [", "for label, form, want in FORMS_DE:",
        False, "FORMS_DE block")
    inner = pre + "\n" + forms_de + "\n" + post
    old_gd, pre, post = slice_once(
        inner, "GONE_FORMS_DE = [", "for label, form in GONE_FORMS_DE:",
        False, "GONE_FORMS_DE block")
    inner = pre + gone_de.rstrip("\n") + "\n" + post

    # R7: the KIT_FORM print
    old_kf, pre, post = slice_once(
        inner, 'print("P74Q_KIT_FORM_OK',
        'p74p-era detector)")', True, "KIT_FORM print")
    new_kf = '''print("P74R_KIT_FORM_OK the converged set lives in the installed kit"
      " (255 forms at expected counts: the r389 wrapper-first walk, the"
      " r390 third cache class, the r393 itemsize law, the r396"
      " per-attention-group engines end-to-end, the r398 mamba"
      " pool-view fix end-to-end, the r400 block-outermost stride-law"
      " fix end-to-end, the r402 per-layer seed-sizing fix end-to-end,"
      " the r405 load-path byte-view fix end-to-end, the r407 load-side"
      " seed-expectation fix end-to-end, the r410 FA2-pool view +"
      " fail-loud refusal + detector pair-row guard end-to-end + THE"
      " r412 ninth-defect detector fix [the 201 adapter forms incl."
      " the fall-through count law + the 31 detector forms: 12 carried"
      " r410 + 19 NEW r412]; the 23 stale forms GONE -- 16 carried"
      " adapter [3 p74j-era + 3 p74k-era + 4 p74l-era + 3 p74m-era +"
      " 2 p74n-era + 1 p74o-era] + 7 detector [4 p74p-era carried +"
      " 3 NEW p74q-era])")'''
    inner = pre + new_kf + post

    # R8a: the 4g section comment (carried, not NEW; the r413 derivation
    # re-proved the chains)
    inner = replace_once(
        inner,
        "# 4g) THE r410 ORDERING LAWS (NEW: the FA2-pool view + the "
        "fail-loud\n#     refusal -- the adapter half; the chains the "
        "r411 needle\n#     derivation proved on the committed bytes; "
        "re-proven here on the\n#     installed bytes at text-offset "
        "level)",
        "# 4g) THE r410 ORDERING LAWS (carried from p74q: the FA2-pool "
        "view +\n#     the fail-loud refusal -- the adapter half; the "
        "chains the r413\n#     needle derivation re-proved on the "
        "committed bytes; re-proven\n#     here on the installed bytes at "
        "text-offset level)",
        "4g section comment")

    # R8: the 4g-det ordering chains -> the r412 form
    old_ord, pre, post = slice_once(
        inner, "# 4g-det) the detector half:",
        '" branch)")', True, "4g-det chains")
    new_ord = '''print("P74R_R410_ORDER_OK the r410 ADAPTER ordering chains live (the"
      " r43 branch before the FA2 branch, the comment before the row-even"
      " guard before the view before the data_ptr proof, the in-branch"
      " refusal before the fail-loud tail refusal before the next"
      " method)")
# 4g-det) the detector half, the r412 form: the header lane-class
#     line before the function; the r410 comment before the stride read
#     before the r412 ninth-defect comment before the _nh2 flag before
#     the _nh1 flag before the disjunction gate before the
#     metadata-only canonicalization before the bs resolve before the
#     announce -- and the form= tail lands LAST in the announce (the
#     r394h re-leg presence gate order)
before2("BLNHC-strided on the r410 FlashAttention-wrapper lane",
        "def _arc_discover")
before2("arc r410: the OLD t.is_contiguous() gate here rejected",
        "_s = t.stride()")
before2("_s = t.stride()",
        "arc r412 (the ninth defect, located live at r394g): the")
before2("arc r412 (the ninth defect, located live at r394g): the",
        "_nh2 = int(_s[1]) == 2 * _hs")
before2("_nh2 = int(_s[1]) == 2 * _hs",
        "_nh1 = int(_s[2]) == 2 * _hs and int(t.shape[1]) == 1")
before2("_nh1 = int(_s[2]) == 2 * _hs and int(t.shape[1]) == 1",
        "and (_nh2 or _nh1):")
before2("and (_nh2 or _nh1):",
        "kv_caches = [x.permute(0, 2, 1, 3, 4) for x in kv_caches]")
before2("kv_caches = [x.permute(0, 2, 1, 3, 4) for x in kv_caches]",
        "if int(t.shape[2]) == 1 and int(t.shape[1]) >= 16:")
before2("if int(t.shape[2]) == 1 and int(t.shape[1]) >= 16:",
        "[r43kvfmt] arc interleaved attn pool -> ")
before2("[r43kvfmt] arc interleaved attn pool -> ",
        "strided={not t.is_contiguous()}")
before2("strided={not t.is_contiguous()}",
        "form={_form}")
print("P74R_R412_ORDER_OK the r412 detector ordering chains live (the"
      " header lane-class line before the function; the r410 comment"
      " before the stride read before the r412 ninth-defect comment"
      " before the _nh2 flag before the _nh1 flag before the"
      " disjunction gate before the metadata-only canonicalization"
      " before the bs resolve before the announce -- the strided= tail"
      " before the form= tail, the form= LAST)")'''
    inner = pre + new_ord + post

    # R9: the DETECTOR ROUTE PROOF -> the extended r412 form
    old_det, pre, post = slice_once(
        inner, "# THE DETECTOR ROUTE PROOF (the r411 addition",
        'p74p-era contiguity gate GONE)")', True, "DETECTOR_OK block")
    new_det = '''# THE DETECTOR ROUTE PROOF (extended at r413, probe-proven CPU-only
# on the p74q image pre-build): the ninth-defect fix's detector half
# installs through the ENGINE-path wheel hook -- the exact registration
# route the r394h re-leg's [r43kvfmt] presence gate watches live. A kit
# detector that compiles but never installs (the r409b shadow=False
# class) refuses HERE.
from vllm_gaudi.xpu.platform import _install_wheel_hooks  # noqa: E402
_install_wheel_hooks()
import inspect  # noqa: E402
dmod = importlib.import_module(
    "lmcache.v1.gpu_connector.kv_format.detectors.vllm")
_disc = dmod.VLLM_Detector.discover
assert getattr(_disc, "__qualname__", "") == "_arc_discover", \\
    "the r43 detector override not installed on the ENGINE path"
_dsrc = inspect.getsource(_disc)
assert "strided={not t.is_contiguous()}" in _dsrc, \\
    "the installed detector override is not the r410+r412 bytes"
assert "_nh1 = int(_s[2]) == 2 * _hs and int(t.shape[1]) == 1" in _dsrc, \\
    "the r412 recovered-form guard missing from the installed override"
assert "kv_caches = [x.permute(0, 2, 1, 3, 4) for x in kv_caches]" in _dsrc, \\
    "the r412 metadata-only canonicalization missing from the override"
assert 'f"form={_form})",' in _dsrc, \\
    "the r412 form= announce tail missing from the installed override"
assert "t.is_contiguous() and int(t.shape[0])" not in _dsrc, \\
    "the p74p-era contiguity gate still present in the override"
assert "int(_s[4]) == 1 and int(_s[3]) == _hs and int(_s[1]) == 2 * _hs" \\
    not in _dsrc, \\
    "the r410-era dim-1-only triple still present (the ninth-defect" \\
    " crash class)"
print("P74R_DETECTOR_OK the r412 detector override installs through"
      " the ENGINE-path wheel hook (VLLM_Detector.discover ->"
      " _arc_discover, the _nh1 flag + the metadata-only permute + the"
      " form= tail live in its source, the p74p-era contiguity gate +"
      " the r410-era dim-1-only triple GONE)")'''
    inner = pre + new_det + post

    # R10/R11: the two narrative patches (kit naming)
    inner = replace_once(
        inner, "P74Q_PYCOMPILE_OK the r410 kit + the whole lmcint tree +",
        "P74R_PYCOMPILE_OK the r410+r412 kit + the whole lmcint tree +",
        "pycompile print")
    inner = replace_once(
        inner, "P74Q_IMPORT_OK the r410 kit imports through the ENGINE path",
        "P74R_IMPORT_OK the r410+r412 kit imports through the ENGINE path",
        "import print")

    # global rename, last
    n = inner.count("P74Q_")
    inner = inner.replace("P74Q_", "P74R_")
    if "P74Q_" in inner or "p74qst" in inner:
        raise SystemExit("R413_MAKE_FAIL: a P74Q_/p74qst residue survived")
    print("   assert heredoc: {} P74Q_ markers renamed".format(n))
    return ('cat > "$CTX/p74r_image_assert.py" <<\'ASSERT_EOF\'\n'
            + inner + "\nASSERT_EOF"), head, tail


def main():
    block = needle_block()
    nA = block.count("\nneedA ") + (1 if block.startswith("needA ") else 0)
    nD = block.count("\nneedD ") + (1 if block.startswith("needD ") else 0)
    nGA = block.count("\nGONEA ") + (1 if block.startswith("GONEA ") else 0)
    nGD = block.count("\nGONED ") + (1 if block.startswith("GONED ") else 0)
    want = {"needA": 201, "needD": 31, "GONEA": 16, "GONED": 7}
    got = {"needA": nA, "needD": nD, "GONEA": nGA, "GONED": nGD}
    if got != want:
        raise SystemExit("R413_MAKE_FAIL: needle census {} != {} "
                         "(the derivation's own counts)".format(got, want))
    print("   needle block census: {} (matches the r413 derivation)".format(got))

    assert_txt, _, _ = assert_content()

    wr(OUT_SHIP, ship_tool(block))
    wr(OUT_BUILD, build_tool(block, assert_txt))

    # the tool-pair consistency gate (the law the r411 landing made)
    ship_lines = [ln for ln in rd(OUT_SHIP).splitlines()
                  if ln.split(" ", 1)[0] in ("needA", "needD", "GONEA", "GONED")]
    build_lines = [ln for ln in rd(OUT_BUILD).splitlines()
                   if ln.split(" ", 1)[0] in ("needA", "needD", "GONEA", "GONED")]
    if ship_lines != build_lines:
        raise SystemExit("R413_MAKE_FAIL: the tool-pair needle lines differ")
    print("   tool-pair consistency: {} needle lines byte-identical across "
          "the pair".format(len(ship_lines)))
    print("R413_MAKE_OK ({} + {} written)".format(
        os.path.basename(OUT_SHIP), os.path.basename(OUT_BUILD)))
    return 0


# ---------------------------------------------------------------------------
# the authored ship tool
# ---------------------------------------------------------------------------
def ship_tool(block):
    H = []
    A = H.append
    A("#!/bin/bash")
    A("# r413_ship_p74r.sh -- ship the P7.7b R412-KIT image delta to the "
      "rig:")
    A("# vllm-arc:v0.30.0-b70-p74r = p74q + the 1-FILE lmcint kit overlay "
      "(the")
    A("# detector) of the {} content".format(R412_SHA))
    A("# commit (PR #398, the r412 ninth-defect fix -- the ONLY "
      "vllm_gaudi bytes")
    A("# that differ from the p74q content commit {}):".format(P74Q_SHA[:12]))
    A("#   - r412 THE NINTH-DEFECT FIX (located live by the r394g re-leg "
      "on")
    A("#     p74q: the register-time stock recovery "
      "(initialize_kvcaches_ptr")
    A("#     -> attempt_permute_to_contiguous_view, "
      "gpu_connectors.py:137-145)")
    A("#     re-sorts the kit's strided 5-D views BEFORE discover() ever "
      "sees")
    A("#     them -- the size-1 head axis of the r410 unflatten+permute "
      "view")
    A("#     carries the torch-2.13 natural stride bs*row (589,824), "
      "EXCEEDING")
    A("#     the token stride (512), so the descending stride sort moves "
      "the")
    A("#     singleton NH dim-2 -> dim-1: discover receives (301, 1, "
      "1152, 2,")
    A("#     256) strides (6893568, 589824, 512, 256, 1), the r410 "
      "guard's")
    A("#     dim-1 token-stride pin rejects the recovered form, stock")
    A("#     discovery returns None -> ValueError detection.py:68 -> the "
      "first")
    A("#     attn store dies inside the kit's lagged-store wrapper -> the")
    A("#     two-traceback pattern -> ZERO attn-tier external stores -> "
      "zero")
    A("#     loads, ALL SIX LMC-path FAILs ONE root cause): the guard "
      "accepts")
    A("#     BOTH singleton-NH positions (_nh2 the r410 triple EXACTLY; "
      "_nh1")
    A("#     the stock-recovered form -- token stride at dim 2, NH "
      "singleton")
    A("#     at dim 1) with a METADATA-ONLY permute(0, 2, 1, 3, 4)")
    A("#     canonicalization back (data_ptr preserved, view-proven; the "
      "r396")
    A("#     silent-copy law forbids reshape on the strided class), "
      "stock")
    A("#     get_num_blocks/get_block_size reading 301/1152 through the "
      "format")
    A("#     spec on the RETURNED canonical structure (the "
      "un-canonicalized")
    A("#     counterfactual reads block_size 1 -- a proven wrong-answer")
    A("#     control), the [r43kvfmt] announce gaining the form=dim2 /")
    A("#     form=dim1rec tail (the r394h re-leg presence gate).")
    A("#     Construction-proven GREEN (R412_VERDICT:")
    A("#     tools/ar/r412_strideproof.py, 25/25 PASS on the p74q image's "
      "own")
    A("#     environment, as-run in a transient CPU container). Kit: the")
    A("#     detector 113 -> 155 lines (md5 bc109e47 -> ed68d379); the "
      "adapter")
    A("#     BYTE-UNCHANGED (md5 1c4ae5e9, the p74q bytes). Bank")
    A("#     results/2026-12-11-p77-r412-strideproof/, PR #398. A re-leg "
      "on")
    A("#     p74q reproduces the convicted crash (the r394g leg banked "
      "the")
    A("#     r410 bytes raising the LIVE ValueError replay).")
    A("#   - The needle set DERIVED NOT ASSERTED (the r397 law):")
    A("#     tools/ar/r413_derive_needles.py re-derived the r411 236-pin "
      "set")
    A("#     against BOTH detector generations and the actual {} "
      "bytes:".format(R412_SHA[:7]))
    A("#     201 adapter needles CARRIED at identical counts (the file")
    A("#     byte-identical, proven), 12 detector needles carried, 3 "
      "stale ->")
    A("#     the NEW p74q-era GONED refusal set (the r410 pair-row triple "
      "+")
    A("#     the convicted no-canonicalize header line + the "
      "silent-copy-law")
    A("#     tail), 19 NEW r412 forms each PROVEN new=expected/old=0 (the")
    A("#     derivation CAUGHT three bad hand-authored candidates at")
    A("#     generation time -- two already in the p74q bytes, one "
      "crossing a")
    A("#     newline -- exactly the r411 derive-defect class). A "
      "p74q-bytes")
    A("#     tarball fails this set: 19 missing + 3 stale-present; the "
      "p74p")
    A("#     bytes fail worse (31 + 4 detector, 32 adapter) -- the")
    A("#     stale-image refusal, proven at generation time, banked with "
      "the")
    A("#     leg.")
    A("#   - The overlay returns to the 1-FILE form (the "
      "p74j-through-p74p")
    A("#     convention; p74q was the 2-file exception): the DELTA gate "
      "names")
    A("#     exactly the detector and the inherited hard-gate widens to "
      "EIGHT")
    A("#     files (the adapter joins the inherited set -- byte-unchanged")
    A("#     p74q -> pin, re-proven in-image by the 8-md5 assert).")
    A("#   - The in-image assert set grows the R412_ORDER chains (the")
    A("#     detector: the r410 comment before the stride read before the")
    A("#     r412 ninth-defect comment before the _nh2 flag before the "
      "_nh1")
    A("#     flag before the disjunction gate before the metadata-only")
    A("#     canonicalization before the bs resolve before the announce --")
    A("#     the strided= tail before the form= tail, the form= LAST) + "
      "the")
    A("#     DETECTOR_OK extension (the _nh1 flag + the form= tail live "
      "in")
    A("#     the installed override source, the r410 pair-row triple "
      "GONE --")
    A("#     the ninth-defect crash class).")
    A("# Provenance/laws: the overlay follows the r300 staged-delta "
      "pattern (a")
    A("# CONTENT pin, never a HEAD pin). WORKING CANDIDATE, not a "
      "certificate")
    A("# (law 11). Then build + launch in SEPARATE ssh calls:")
    A("#   ARC_RIG=root@<rig> tools/ar/r413_ship_p74r.sh")
    A("#   ssh rig: nohup setsid bash /root/build/r413_build_p74r.sh \\")
    A("#     > /root/build/p74r_r413_build.log 2>&1 &")
    A("#   ssh rig: (after the build prints R413_DONE) the r394h re-leg")
    A("#     launch (a separate leg).")
    A("# Rig address from the caller's environment (law 8: never "
      "in-tree).")
    A("set -euo pipefail")
    A("export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force "
      "DISPLAY=:0")
    A("RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}")
    A('REPO=$(cd "$(dirname "$0")/../.." && pwd)')
    A("DST=/root/build/p74stage_r413")
    A("R412_SHA={}".format(R412_SHA))
    A("P74Q_SHA={}".format(P74Q_SHA))
    A("P74P_SHA={}".format(P74P_SHA))
    A("KITF_AD=vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py")
    A("KITF_DE=vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py")
    A("SERVE_MD5=c02fa7a2ea0b999eb6c74b3316e53ecc   # the rig-side r386 "
      "build pin")
    A("SERVE_BAK_MD5=3039353f870d7912c489d1ee00357833  # the rig-side "
      "r383 backup")
    A("NEW_AD_MD5={}   # the kit adapter (UNCHANGED, the p74q bytes, "
      "5431 lines)".format(NEW_AD_MD5))
    A("NEW_DE_MD5={}   # the r412 kit detector ({}, 155 "
      "lines)".format(NEW_DE_MD5, R412_SHA[:7]))
    A("")
    A('echo "== r413 P7.7b r412-kit ship (the 1-file lmcint detector '
      'delta + the build runner; the serve build UNCHANGED, verified '
      'in place)"')
    A("# content-pin, never HEAD-pin (the r300 law)")
    A('for f in "$KITF_DE" tools/ar/r413_ship_p74r.sh '
      "tools/ar/r413_build_p74r.sh; do")
    A('  [ -f "$REPO/$f" ] || { echo "R413_SHIP_NO_FILE $f"; exit 1; }')
    A('  git -C "$REPO" diff --quiet -- "$f" \\')
    A('    || { echo "R413_SHIP_REFUSED ($f dirty -- commit first)"; '
      "exit 1; }")
    A("done")
    A("# the overlay file must match the content pin EXACTLY (byte law)")
    A('git -C "$REPO" diff --quiet "$R412_SHA" -- "$KITF_DE" \\')
    A('  || { echo "R413_SHIP_REFUSED ($KITF_DE differs from the content '
      'commit $R412_SHA)"; exit 1; }')
    A("# the 1-file overlay law, hard-gated: the vllm_gaudi delta from "
      "the")
    A("# p74q content commit to the pin names EXACTLY the kit detector "
      "(the")
    A("# adapter joins the inherited set -- byte-unchanged, the "
      "inherited-bytes")
    A("# half the build re-proves in-image on EIGHT md5s)")
    A('DELTA_N=$(git -C "$REPO" diff --name-only "$P74Q_SHA" "$R412_SHA" '
      "-- vllm_gaudi/ | wc -l)")
    A('[ "$DELTA_N" = "1" ] \\')
    A('  || { echo "R413_SHIP_REFUSED (the p74q->pin vllm_gaudi delta '
      'names $DELTA_N files, expected exactly 1)"; exit 1; }')
    A('DELTA_F=$(git -C "$REPO" diff --name-only "$P74Q_SHA" "$R412_SHA" '
      "-- vllm_gaudi/ | sort | tr '\\n' ' ')")
    A('[ "$DELTA_F" = "$KITF_DE " ] \\')
    A("  || { echo \"R413_SHIP_REFUSED (the delta file is '$DELTA_F', "
      "expected exactly '$KITF_DE ')\"; exit 1; }")
    A('git -C "$REPO" diff --quiet "$P74Q_SHA" "$R412_SHA" -- \\')
    A("  vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py \\")
    A("  vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py \\")
    A("  vllm_gaudi/xpu/patches/lmcint/__init__.py \\")
    A("  vllm_gaudi/xpu/patches/lmcint/utils.py \\")
    A("  vllm_gaudi/xpu/patches/lmcache_hma_connector.py \\")
    A("  vllm_gaudi/xpu/patches/mamba_lmcache_glue.py \\")
    A("  vllm_gaudi/xpu/patches/mamba_hybrid_snap_glue.py \\")
    A("  vllm_gaudi/xpu/patches/lmc_mx_boot_gate.py \\")
    A('  || { echo "R413_SHIP_REFUSED (an inherited kit file drifted '
      'p74q->pin -- the overlay is 1 file)"; exit 1; }')
    A('echo "R413_DELTA_OK (p74q $P74Q_SHA -> pin $R412_SHA: exactly 1 '
      'vllm_gaudi file, the kit detector -- the adapter + the 7 other '
      'kit files byte-unchanged, the adapter now an inherited file)"')
    A("")
    A("# the pinned kit must really carry the CONVERGED repair set "
      "(r389 +")
    A("# r390 inherited + r393 + r396 inherited + r398 inherited + r400")
    A("# inherited + r402 inherited + r405 inherited + r407 inherited +")
    A("# r410 inherited + THE NEW r412 ninth-defect fix): every "
      "instrument")
    A("# byte-form at its expected count + the p74j-era AND p74k-era AND")
    A("# p74l-era AND p74m-era AND p74n-era AND p74o-era adapter forms "
      "AND")
    A("# the p74p-era + p74q-era detector forms PROVEN GONE (byte-form "
      "keys,")
    A("# the r363b law -- the same set the build's in-image assert "
      "re-proves")
    A("# on the installed bytes; the set was DERIVED against the ACTUAL")
    A("# {} bytes and proven against BOTH prior generations: every "
      "r412".format(R412_SHA[:7]))
    A("# form absent from the p74q-era and p74p-era bytes, every stale "
      "form")
    A("# present in the era it discriminates)")
    A('PIN_AD=$(git -C "$REPO" show "$R412_SHA:$KITF_AD")')
    A('PIN_DE=$(git -C "$REPO" show "$R412_SHA:$KITF_DE")')
    A("needA() {  # needA <count> <form> <label>")
    A("  local n")
    A("  n=$(printf '%s' \"$PIN_AD\" | grep -cF -- \"$2\" || true)")
    A('  [ "$n" = "$1" ] \\')
    A('    || { echo "R413_SHIP_REFUSED (pinned adapter form wrong: $3 '
      'count=$n != $1 -- \'$2\')"; exit 1; }')
    A("}")
    A("needD() {  # needD <count> <form> <label>")
    A("  local n")
    A("  n=$(printf '%s' \"$PIN_DE\" | grep -cF -- \"$2\" || true)")
    A('  [ "$n" = "$1" ] \\')
    A('    || { echo "R413_SHIP_REFUSED (pinned detector form wrong: $3 '
      'count=$n != $1 -- \'$2\')"; exit 1; }')
    A("}")
    A("GONEA() {  # GONEA <form> <label>")
    A("  local n")
    A("  n=$(printf '%s' \"$PIN_AD\" | grep -cF -- \"$1\" || true)")
    A('  [ "$n" = "0" ] \\')
    A('    || { echo "R413_SHIP_REFUSED (stale adapter form present: $2 '
      'count=$n -- \'$1\')"; exit 1; }')
    A("}")
    A("GONED() {  # GONED <form> <label>")
    A("  local n")
    A("  n=$(printf '%s' \"$PIN_DE\" | grep -cF -- \"$1\" || true)")
    A('  [ "$n" = "0" ] \\')
    A('    || { echo "R413_SHIP_REFUSED (stale detector form present: $2 '
      'count=$n -- \'$1\')"; exit 1; }')
    A("}")
    head, block_lines = block.split("\n", 1)
    A(head)
    A(block_lines.rstrip("\n"))
    A("echo \"R413_PIN_KIT_OK (pinned kit carries the CONVERGED set: "
      "r389 walk + r390 third class + r393 itemsize + r396 "
      "per-attention-group + r398 mamba pool-view + r400 "
      "block-outermost stride + r402 per-layer seed-sizing + r405 "
      "load-path byte-view + r407 load-side seed-expectation + r410 "
      "FA2-pool view + fail-loud refusal + detector pair-row guard + "
      "THE r412 ninth-defect fix -- 232 forms at expected counts [201 "
      "adapter incl. the fall-through count law + 31 detector: 12 "
      "carried r410 + 19 NEW r412], the 23 stale forms GONE [16 "
      "carried adapter: 3 p74j-era + 3 p74k-era + 4 p74l-era + 3 "
      "p74m-era + 2 p74n-era + 1 p74o-era; 7 detector: 4 p74p-era "
      "carried + 3 NEW p74q-era])\"")
    A("")
    A("# the serve build law, RIG-SIDE (the r388/r391 precedent: the "
      "r386 build")
    A("# is the rig's persisted file -- verified in place, NEVER "
      "re-shipped)")
    A('RSV=$(ssh "$RIG" "md5sum /root/build/serve_arc_b70.sh 2>/dev/null '
      "| cut -d' ' -f1\" < /dev/null)")
    A('[ "$RSV" = "$SERVE_MD5" ] \\')
    A("  || { echo \"R413_SERVE_REFUSED (the rig's serve_arc_b70.sh md5 "
      "'$RSV' != the r386 build $SERVE_MD5 -- restore per the r386 "
      "recipe BEFORE this ship; never ship the repo's r372-lineage "
      "copy over it)\"; exit 1; }")
    A('RBAK=$(ssh "$RIG" "md5sum /root/build/serve_arc_b70.sh.r383bak '
      "2>/dev/null | cut -d' ' -f1\" < /dev/null)")
    A('[ "$RBAK" = "$SERVE_BAK_MD5" ] \\')
    A('  || { echo "R413_SERVE_BAK_REFUSED (the rig\'s .r383bak md5 '
      "'$RBAK' != $SERVE_BAK_MD5 -- the restore path must stay "
      "byte-exact)\"; exit 1; }")
    A('echo "R413_SERVE_FORM_OK (the rig\'s serve_arc_b70.sh == the '
      'r386 build $SERVE_MD5 + the r383 backup restorable @ '
      '$SERVE_BAK_MD5 -- VERIFIED IN PLACE, never re-shipped)"')
    A("")
    A('TARBALL="$DST/p74r_delta_r413.tar"')
    A('LOCAL_TB=$(mktemp -d)/p74r_delta_r413.tar')
    A("# -o BEFORE the -- pathspec separator (the r357 archive-order "
      "law)")
    A('git -C "$REPO" archive --format=tar -o "$LOCAL_TB" "$R412_SHA" '
      '-- "$KITF_DE"')
    A('NFILES=$(git -C "$REPO" archive --format=tar "$R412_SHA" -- '
      '"$KITF_DE" | tar -tf - | grep -vc \'/$\')')
    A('[ "$NFILES" = "1" ] \\')
    A("  || { echo \"R413_SHIP_REFUSED (archive carries $NFILES files, "
      "expected 1)\"; exit 1; }")
    A('TMD5=$(md5sum "$LOCAL_TB" | cut -d\' \' -f1)')
    A("")
    A('echo "== shipping (md5 verified in separate ssh calls)"')
    A('ssh "$RIG" "mkdir -p $DST" < /dev/null')
    A('scp -q "$LOCAL_TB" "$RIG:$TARBALL"')
    A('echo "$TMD5  p74r_delta_r413.tar" > "$LOCAL_TB.md5"')
    A('scp -q "$LOCAL_TB.md5" "$RIG:$TARBALL.md5"')
    A('scp -q "$REPO/tools/ar/r413_build_p74r.sh" '
      '"$RIG:/root/build/r413_build_p74r.sh"')
    A("")
    A('R=$(ssh "$RIG" "md5sum $TARBALL | cut -d\' \' -f1" < /dev/null)')
    A('[ "$R" = "$TMD5" ] \\')
    A('  || { echo "R413_SHIP_MD5_MISMATCH p74r_delta_r413.tar rig=$R '
      'local=$TMD5"; exit 1; }')
    A('echo "R413_SHIP_MD5_OK p74r_delta_r413.tar $TMD5"')
    A('R=$(ssh "$RIG" "cat $TARBALL.md5" < /dev/null)')
    A('[ "$R" = "$TMD5  p74r_delta_r413.tar" ] \\')
    A("  || { echo \"R413_SHIP_MD5_MISMATCH sidecar rig='$R' "
      "local='$TMD5  p74r_delta_r413.tar'\"; exit 1; }")
    A('L=$(md5sum "$REPO/tools/ar/r413_build_p74r.sh" | cut -d\' \' '
      "-f1)")
    A('R=$(ssh "$RIG" "md5sum /root/build/r413_build_p74r.sh | '
      "cut -d' ' -f1\" < /dev/null)")
    A('[ "$L" = "$R" ] \\')
    A("  || { echo \"R413_SHIP_MD5_MISMATCH r413_build_p74r.sh rig=$R "
      "local=$L\"; exit 1; }")
    A('echo "R413_SHIP_MD5_OK tools/ar/r413_build_p74r.sh $L"')
    A('echo "R413_SERVE_MD5 $SERVE_MD5 (the r386 serve build -- '
      'UNCHANGED this rung; the leg\'s SERVE_MD5 pin)"')
    A('echo "R413_BUILD_MD5 $L (the rig-side build runner)"')
    A('echo "R413_AD_MD5 $NEW_AD_MD5 (the kit adapter at the $R412_SHA '
      'content commit -- the p74q bytes, UNCHANGED)"')
    A('echo "R413_DE_MD5 $NEW_DE_MD5 (the r412 kit detector at the '
      '$R412_SHA content commit)"')
    A('echo "R413_SHIPPED $DST (1 file, tar md5 $TMD5)"')
    A('echo "R413_NEXT: build in a SEPARATE ssh call:"')
    A('echo "  ssh rig: nohup setsid bash /root/build/r413_build_p74r.sh '
      '\\\\"')
    A('echo "    > /root/build/p74r_r413_build.log 2>&1 &"')
    A('echo "  then poll /root/build/p74r_r413_build.log for R413_DONE; '
      'then the"')
    A('echo "  r394h re-leg runner (a separate leg: the churn cell + THE '
      'LOAD"')
    A('echo "  with the score-level identity contract [pass-2 compared '
      'against"')
    A('echo "  pass-1\'s own content class with the known-answer check '
      'as"')
    A('echo "  secondary evidence, per the r409b greedy-divergence '
      'finding] +"')
    A('echo "  the [r43kvfmt] strided=True form=dim1rec + [r43xfer] '
      'presence"')
    A('echo "  gates + the FM2/FM3 store/load byte-fidelity probe at the '
      'shadow"')
    A('echo "  seam + the LMC-off control cell per the 2026-12-10 '
      'compare-test"')
    A('echo "  law), then the per-lane LMC matrix (the MX menu), then the '
      'dense"')
    A('echo "  qwen3.8 churn-cell load proof, then the NEW gemma LMC '
      'leg."')
    return "\n".join(H) + "\n"


# ---------------------------------------------------------------------------
# the authored build tool
# ---------------------------------------------------------------------------
def build_tool(block, assert_txt):
    H = []
    A = H.append
    A("#!/bin/bash")
    A("# r413_build_p74r.sh -- the P7.7b R412-KIT image (run on the "
      "rig):")
    A("# vllm-arc:v0.30.0-b70-p74r = p74q + the 1-FILE lmcint kit "
      "overlay (the")
    A("# detector) of the {} content".format(R412_SHA))
    A("# commit (PR #398, the r412 ninth-defect fix -- the ONLY "
      "vllm_gaudi bytes")
    A("# that differ from the p74q content commit {}):".format(P74Q_SHA[:12]))
    A("#   - r412 THE NINTH-DEFECT FIX (located live by the r394g "
      "re-leg on")
    A("#     p74q: the register-time stock recovery "
      "(initialize_kvcaches_ptr")
    A("#     -> attempt_permute_to_contiguous_view, "
      "gpu_connectors.py:137-145)")
    A("#     re-sorts the kit's strided 5-D views BEFORE discover() ever "
      "sees")
    A("#     them -- the size-1 head axis's torch-2.13 natural stride "
      "bs*row")
    A("#     (589,824) EXCEEDS the token stride (512), so the "
      "descending stride")
    A("#     sort moves the singleton NH dim-2 -> dim-1; the r410 "
      "guard's")
    A("#     dim-1 token-stride pin rejected the recovered form, stock "
      "discovery")
    A("#     returned None -> ValueError detection.py:68 -> the first "
      "attn store")
    A("#     died -> ZERO attn-tier external stores -> zero loads, ALL "
      "SIX")
    A("#     LMC-path FAILs ONE root cause): the guard accepts BOTH")
    A("#     singleton-NH positions (_nh2 the r410 triple EXACTLY; _nh1 "
      "the")
    A("#     stock-recovered form) with a METADATA-ONLY permute(0, 2, "
      "1, 3, 4)")
    A("#     canonicalization back (data_ptr preserved; the r396 "
      "silent-copy law")
    A("#     forbids reshape on the strided class), stock")
    A("#     get_num_blocks/get_block_size reading 301/1152 through the "
      "format")
    A("#     spec on the RETURNED canonical structure, the [r43kvfmt] "
      "announce")
    A("#     carrying the form=dim2 / form=dim1rec tail. "
      "Construction-proven")
    A("#     GREEN (tools/ar/r412_strideproof.py, 25/25 PASS on the p74q "
      "image's")
    A("#     own environment, as-run in a transient CPU container). Kit: "
      "the")
    A("#     detector 113 -> 155 lines (md5 bc109e47 -> ed68d379); the "
      "adapter")
    A("#     BYTE-UNCHANGED (md5 1c4ae5e9, the p74q bytes). Bank")
    A("#     results/2026-12-11-p77-r412-strideproof/, PR #398.")
    A("# This build re-proves the converged repair's FORM against the "
      "image's")
    A("# OWN INSTALLED bytes: the 255-pin needle set (232 positive forms "
      "at")
    A("# expected counts [201 carried adapter forms at IDENTICAL counts "
      "-- the")
    A("#     r413 derivation proved the file byte-identical to the p74q "
      "bytes --")
    A("#     + 31 detector forms: 12 carried r410 + 19 NEW r412] + 23 "
      "stale")
    A("#     forms GONE [16 carried adapter: 3 p74j-era + 3 p74k-era + 4 "
      "p74l-era")
    A("#     + 3 p74m-era + 2 p74n-era + 1 p74o-era; 7 detector: 4 "
      "p74p-era")
    A("#     carried + 3 NEW p74q-era]), proven against BOTH prior")
    A("#     generations: every r412 form absent from the p74q-era AND "
      "p74p-era")
    A("#     bytes, every stale form PRESENT in the era it discriminates")
    A("#     (the p74q bytes fail this set with 19 missing + 3 "
      "stale-present;")
    A("#     the p74p bytes fail worse -- the stale-image refusal, "
      "proven at")
    A("#     generation time by the r413 needle derivation, banked with "
      "this")
    A("#     leg).")
    A("# The in-image assert runs INSIDE the docker build (byte-staged, "
      "not")
    A("# arg-templated): BYTES (1 file installed byte-identical) + "
      "INHERITED")
    A("# (the 8 kit md5s -- the adapter + the 7) + KIT_FORM (the 232+23 "
      "set,")
    A("# per file) + AST (the connector's 8 methods + the walk isinstance "
      "LINE")
    A("# order in BOTH arms) + the R398_ORDER + R400_ORDER + R402_ORDER +")
    A("# R405_ORDER + R407_ORDER + R410_ORDER + THE NEW R412_ORDER chains "
      "(the")
    A("#     detector: comment -> stride read -> ninth-defect comment -> "
      "_nh2 ->")
    A("#     _nh1 -> disjunction gate -> metadata-only canonicalization "
      "-> bs")
    A("#     resolve -> announce with the form= tail LAST) + PYCOMPILE + "
      "the")
    A("# ITEMSIZE probe (the r393 law re-proven on THIS image) +")
    A("# REGISTRATION + ADAPTER + IMPORT (the ENGINE path, src-override")
    A("# finder first -- the resolution-order law) + the DETECTOR ROUTE")
    A("# PROOF (the wheel-hook install: VLLM_Detector.discover IS")
    A("# _arc_discover, the _nh1 flag + the metadata-only permute + the")
    A("# form= tail live in its source, the p74p-era gate + the r410 "
      "triple")
    A("# GONE) + IDXDTYPE (the r372 resolver). Then the manifest quintet")
    A("# verify + the installed-kit md5 verify (both files).")
    A("# Ship: ARC_RIG=root@<rig> tools/ar/r413_ship_p74r.sh")
    A("# (tools/ar/r413_make_tool_pair.py generated this pair; the "
      "needle set")
    A("# is DERIVED, never asserted).")
    A("set -euo pipefail")
    A("R=/root/build")
    A("CTX=$R/p74rctx_r413")
    A("STAGE=$R/p74stage_r413")
    A("IMG=vllm-arc:v0.30.0-b70-p74r")
    A("BASE=vllm-arc:v0.30.0-b70-p74q")
    A("FORK_SHA={}".format(R412_SHA))
    A("P74Q_SHA={}".format(P74Q_SHA))
    A("P74P_SHA={}".format(P74P_SHA))
    A("P74O_SHA={}".format(P74O_SHA))
    A("KITF_AD=vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py")
    A("KITF_DE=vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py")
    A("NEW_AD_MD5={}   # the kit adapter (UNCHANGED, the p74q bytes, "
      "5431 lines)".format(NEW_AD_MD5))
    A("NEW_DE_MD5={}   # the r412 kit detector ({}, 155 "
      "lines)".format(NEW_DE_MD5, R412_SHA[:7]))
    A("")
    A("# --- base image refuses: p74q built on the 5b724a4f content "
      "commit ---")
    A('docker image inspect "$BASE" >/dev/null 2>&1 \\')
    A('  || { echo "R413_NO_BASE (p74q)"; exit 1; }')
    A('MFB=$(docker run --rm --entrypoint /bin/bash "$BASE" -c \\')
    A('  \'grep -o "p74q_fork_sha=[0-9a-f]*" '
      "/etc/vllm-arc/IMAGE_MANIFEST | head -1')")
    A('[ "$MFB" = "p74q_fork_sha=$P74Q_SHA" ] \\')
    A("  || { echo \"R413_BASE_STALE ($MFB -- need p74q built on "
      "5b724a4f)\"; exit 1; }")
    A('MBB=$(docker run --rm --entrypoint /bin/bash "$BASE" -c \\')
    A('  \'grep -o "p74q_built_by=[a-z0-9]*" '
      "/etc/vllm-arc/IMAGE_MANIFEST | head -1')")
    A('[ "$MBB" = "p74q_built_by=r411" ] \\')
    A("  || { echo \"R413_BASE_NOT_R411_BUILT ($MBB)\"; exit 1; }")
    A('if docker image inspect "$IMG" >/dev/null 2>&1; then')
    A('  MFOLD=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \\')
    A("    'grep -o \"p74r_fork_sha=[0-9a-f]*\" "
      "/etc/vllm-arc/IMAGE_MANIFEST | head -1' 2>/dev/null) || "
      'MFOLD=""')
    A('  case "$MFOLD" in')
    A('    "p74r_fork_sha=$FORK_SHA")')
    A('      echo "R413_ALREADY_BUILT ($MFOLD) -- rebuilding the same '
      'content commit" ;;')
    A('    "")')
    A('      echo "R413_PRIOR_TAG_UNMARKED -- refusing to move an '
      'unknown image"; exit 1 ;;')
    A("    *)")
    A('      echo "R413_UNEXPECTED_P74R_TAG ($MFOLD) -- refusing"; '
      "exit 1 ;;")
    A("  esac")
    A("fi")
    A("")
    A("# --- staged delta refuses (the r413 ship step) ---")
    A('[ -f "$STAGE/p74r_delta_r413.tar" ] \\')
    A("  || { echo \"R413_NO_STAGED_TARBALL (run the ship step "
      "tools/ar/r413_ship_p74r.sh)\"; exit 1; }")
    A('[ -f "$STAGE/p74r_delta_r413.tar.md5" ] \\')
    A('  || { echo "R413_NO_STAGED_SIDECAR"; exit 1; }')
    A("EXP_MD5=$(cut -d' ' -f1 \"$STAGE/p74r_delta_r413.tar.md5\")")
    A("GOT_MD5=$(md5sum \"$STAGE/p74r_delta_r413.tar\" | cut -d' ' "
      "-f1)")
    A('[ "$GOT_MD5" = "$EXP_MD5" ] \\')
    A('  || { echo "R413_TARBALL_MD5_MISMATCH rig=$GOT_MD5 '
      'sidecar=$EXP_MD5"; exit 1; }')
    A('echo "R413_STAGE_OK tarball md5-verified ($GOT_MD5)"')
    A("")
    A("# --- build context: extract the committed bytes + the md5 "
      "manifest ---")
    A('rm -rf "$CTX"')
    A('mkdir -p "$CTX"')
    A('tar -xf "$STAGE/p74r_delta_r413.tar" -C "$CTX"')
    A('[ -f "$CTX/$KITF_DE" ] \\')
    A("  || { echo \"R413_EXTRACT_MISSING $KITF_DE\"; exit 1; }")
    A('NCTX=$(find "$CTX/vllm_gaudi" -type f | wc -l)')
    A('[ "$NCTX" = "1" ] \\')
    A("  || { echo \"R413_EXTRACT_UNEXPECTED ($NCTX files -- the "
      "overlay is 1 file)\"; exit 1; }")
    A('( cd "$CTX" && md5sum "$KITF_DE" ) > "$CTX/overlay.md5"')
    A('[ "$(wc -l < "$CTX/overlay.md5")" = "1" ] \\')
    A('  || { echo "R413_OVERLAY_MANIFEST_LEN ($(wc -l < '
      '"$CTX/overlay.md5")) != 1"; exit 1; }')
    A("STAGE_DE_MD5=$(sed -n '1p' \"$CTX/overlay.md5\" | cut -d' ' "
      "-f1)")
    A('[ "$STAGE_DE_MD5" = "$NEW_DE_MD5" ] \\')
    A("  || { echo \"R413_STAGE_DE_MD5_WRONG (extracted $STAGE_DE_MD5 != "
      "the r412 detector $NEW_DE_MD5 -- the tarball is not the "
      "166e69b8 bytes)\"; exit 1; }")
    A("# the 1-file overlay means the ADAPTER arrives from the BASE "
      "image: the")
    A("# ship's delta gate proved it byte-identical p74q -> pin, and "
      "THIS gate")
    A("# pins the base's installed bytes at the r410-kit md5 BEFORE any "
      "needle")
    A("# reads them (the in-image 8-md5 assert re-proves the whole "
      "inherited")
    A("# set after the build)")
    A('docker run --rm --entrypoint /bin/bash "$BASE" -c \\')
    A("  'cat "
      "/opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/"
      "lmcint/vllm_v1_adapter.py' \\")
    A('  > "$CTX/base_adapter.py"')
    A('BASE_AD_MD5=$(md5sum "$CTX/base_adapter.py" | cut -d\' \' -f1)')
    A('[ "$BASE_AD_MD5" = "$NEW_AD_MD5" ] \\')
    A("  || { echo \"R413_BASE_ADAPTER_MD5_WRONG ($BASE_AD_MD5 != "
      "$NEW_AD_MD5 -- the p74q base's adapter is not the r410-kit "
      "bytes)\"; exit 1; }")
    A("")
    A("# the converged-repair FORM preflight on the EXTRACTED bytes (the "
      "same")
    A("# needle set the ship proved on the pinned bytes, the r363b law "
      "-- and")
    A("# byte-identical to the ship's block: the tool-pair consistency; "
      "the")
    A("# adapter needles read the base's byte-identical bytes, pinned "
      "at the")
    A("# r410-kit md5 above)")
    A("needA() {  # needA <count> <form> <label>")
    A("  local n")
    A('  n=$(grep -cF -- "$2" "$CTX/base_adapter.py" || true)')
    A('  [ "$n" = "$1" ] || { echo "R413_STAGED_KIT_FORM_WRONG ($3 '
      'count=$n != $1)"; exit 1; }')
    A("}")
    A("needD() {  # needD <count> <form> <label>")
    A("  local n")
    A('  n=$(grep -cF -- "$2" "$CTX/$KITF_DE" || true)')
    A('  [ "$n" = "$1" ] || { echo "R413_STAGED_KIT_FORM_WRONG ($3 '
      'count=$n != $1)"; exit 1; }')
    A("}")
    A("GONEA() {  # GONEA <form> <label>")
    A("  local n")
    A('  n=$(grep -cF -- "$1" "$CTX/base_adapter.py" || true)')
    A('  [ "$n" = "0" ] || { echo "R413_STAGED_KIT_FORM_WRONG ($2 STILL '
      'PRESENT count=$n -- stale bytes)"; exit 1; }')
    A("}")
    A("GONED() {  # GONED <form> <label>")
    A("  local n")
    A('  n=$(grep -cF -- "$1" "$CTX/$KITF_DE" || true)')
    A('  [ "$n" = "0" ] || { echo "R413_STAGED_KIT_FORM_WRONG ($2 STILL '
      'PRESENT count=$n -- stale bytes)"; exit 1; }')
    A("}")
    head, block_lines = block.split("\n", 1)
    A(head)
    A(block_lines.rstrip("\n"))
    A('echo "R413_CONTEXT_OK (1 file extracted, detector md5 '
      '$STAGE_DE_MD5 = the r412 kit; the base adapter extracted + '
      'pinned at the r410-kit md5 $NEW_AD_MD5; the '
      'r389+r390+r393+r396+r398+r400+r402+r405+r407+r410+r412 forms at '
      'expected counts -- 232 positive [201 adapter incl. the '
      'fall-through count law + 31 detector: 12 carried r410 + 19 NEW '
      'r412], the 23 stale forms GONE [16 carried adapter + 4 '
      'p74p-era detector + 3 NEW p74q-era detector])"')
    A("")
    A("# --- the in-image assert (staged as a FILE: no docker-arg "
      "escaping) ---")
    for ln in assert_txt.splitlines():
        A(ln)
    A("")
    A(r'cat > "$CTX/Dockerfile" <<DOCKERFILE_EOF')
    for ln in dockerfile_lines():
        A(ln)
    A("DOCKERFILE_EOF")
    A("")
    A("BUILT=$(date -u +%Y-%m-%dT%H:%M:%SZ)")
    A('echo "=== [r413] building $IMG FORK_SHA=$FORK_SHA BUILT=$BUILT '
      '(docker build only -- W14 undisturbed) ==="')
    A("docker build \\")
    A('  --build-arg FORK_SHA="$FORK_SHA" \\')
    A('  --build-arg BUILT="$BUILT" \\')
    A('  -t "$IMG" \\')
    A('  "$CTX"')
    A('echo "R413_P74R_BUILT $(date -u +%Y-%m-%dT%H:%M:%SZ)"')
    A('docker run --rm --entrypoint /bin/bash "$IMG" -c \\')
    A("  'tail -7 /etc/vllm-arc/IMAGE_MANIFEST'")
    A('docker run --rm --entrypoint /bin/bash "$IMG" -c \\')
    A("  'cat /etc/vllm-arc/IMAGE_MANIFEST' | grep -q "
      '"^p74r_fork_sha=$FORK_SHA\\$" \\')
    A("  || { echo \"R413_MANIFEST_FORK_SHA_MISMATCH\"; exit 1; }")
    A('docker run --rm --entrypoint /bin/bash "$IMG" -c \\')
    A("  'md5sum "
      "/opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/"
      "lmcint/vllm_v1_adapter.py' \\")
    A("  | grep -q \"$NEW_AD_MD5\" \\")
    A('  || { echo "R413_INSTALLED_AD_MD5_MISMATCH (want $NEW_AD_MD5)"; '
      "exit 1; }")
    A('docker run --rm --entrypoint /bin/bash "$IMG" -c \\')
    A("  'md5sum "
      "/opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/"
      "lmcint/lmc_kvfmt_detector.py' \\")
    A("  | grep -q \"$NEW_DE_MD5\" \\")
    A('  || { echo "R413_INSTALLED_DE_MD5_MISMATCH (want $NEW_DE_MD5)"; '
      "exit 1; }")
    A('echo "R413_IMAGE_OK $IMG p74r_fork_sha=$FORK_SHA (2 files '
      'verified installed: the inherited adapter md5 $NEW_AD_MD5 '
      '[byte-identical to the p74q bytes] + the overlay detector md5 '
      '$NEW_DE_MD5 [the r412 ninth-defect fix]; the 255 forms at '
      'expected counts, the 23 stale forms GONE, the 8 inherited kit '
      'files byte-identical, the r398/r400/r402/r405/r407/r410/r412 '
      'ordering laws + the itemsize probe + the extended DETECTOR '
      'ROUTE PROOF green on this image)"')
    A("echo \"R413_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) -- P7.7b "
      "r412-kit candidate cut; NEXT: the r394h qwen4 re-leg on THIS "
      "image (a separate leg -- the churn cell [pass 1 store -> CHURN "
      "until native-GPU-prefix eviction -> pass 2 local hit 0, "
      "external full, THE LOAD FIRES] + the score-level identity "
      "contract [pass-2 compared against pass-1's OWN content class "
      "with the known-answer check as secondary evidence, per the "
      "r409b greedy-divergence finding] + the [r43kvfmt] "
      "strided=True form=dim1rec + [r43xfer] presence gates + the "
      "FM2/FM3 store/load byte-fidelity probe at the shadow seam + "
      "the LMC-off control cell per the 2026-12-10 compare-test law) "
      "on the champion env posture unchanged (the r370-established "
      "fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB "
      "tier + mamba align + the r386 graph posture), then the "
      "per-lane LMC matrix (the MX menu -- the r405+r407 fixes "
      "dtype-general so every lane inherits them), then the dense "
      "qwen3.8 churn-cell load proof (the zero-ring expectation), "
      "then the NEW gemma LMC leg (the excluded-layer register "
      "census + the gemma skin law), then the multimodal + "
      "compile-lane rungs, P7.8 the faces battery, P7.8b the "
      "professionalization sweep, P7.9 cert (the WIDENED all-models "
      "precondition), P7.10 the docs-currency final phase (the LAST "
      "phase)\"")
    return "\n".join(H) + "\n"


def dockerfile_lines():
    # NOTE: emitted as a bash heredoc with an UNQUOTED delimiter, so
    # \$ stays literal-$ in the Dockerfile while $P74*_SHA expand from
    # the build tool's env at heredoc-consumption time (the r411
    # pattern).
    L = []
    E = L.append
    E("# SPDX-License-Identifier: Apache-2.0")
    E("# Dockerfile.p74r (r413) -- the P7.7b R412-KIT CANDIDATE: p74q + "
      "the")
    E("# 1-file lmcint kit overlay (the detector) of the \\${FORK_SHA} "
      "content")
    E("# commit (PR #398, the r412 ninth-defect fix): the r394g re-leg "
      "on the")
    E("# p74q image located the ninth defect live -- the register-time "
      "stock")
    E("# recovery (initialize_kvcaches_ptr ->")
    E("# attempt_permute_to_contiguous_view, gpu_connectors.py:137-145)")
    E("# re-sorts the kit's strided 5-D views BEFORE discover() ever "
      "sees")
    E("# them; the size-1 head axis of the r410 unflatten+permute view "
      "carries")
    E("# the torch-2.13 natural stride bs*row (589,824), EXCEEDING the "
      "token")
    E("# stride (512), so the descending stride sort moves the "
      "singleton NH")
    E("# dim-2 -> dim-1: the r410 guard's dim-1 token-stride pin "
      "rejected the")
    E("# recovered form, stock discovery returned None -> ValueError")
    E("# detection.py:68 -> the first attn store died inside the kit's")
    E("# lagged-store wrapper -> zero attn-tier external stores -> "
      "zero loads")
    E("# (ALL SIX r394g LMC-path FAILs one root cause). The fix, "
      "contained to")
    E("# the detector: the guard accepts BOTH singleton-NH positions "
      "(_nh2")
    E("# the r410 triple exactly; _nh1 the stock-recovered form -- "
      "token")
    E("# stride at dim 2, NH singleton at dim 1) with a METADATA-ONLY")
    E("# permute(0, 2, 1, 3, 4) canonicalization back (data_ptr "
      "preserved;")
    E("# the r396 silent-copy law forbids reshape on the strided "
      "class),")
    E("# stock get_num_blocks/get_block_size reading 301/1152 through "
      "the")
    E("# format spec on the RETURNED canonical structure (the")
    E("# un-canonicalized counterfactual reads block_size 1), the")
    E("# [r43kvfmt] announce carrying the form=dim2 / form=dim1rec "
      "tail (the")
    E("# r394h re-leg presence gate). Construction-proven GREEN")
    E("# (tools/ar/r412_strideproof.py, 25/25 PASS on the p74q image's "
      "own")
    E("# environment, as-run in a transient CPU container). Kit: the")
    E("# detector 113 -> 155 lines (md5 bc109e47 -> ed68d379); the "
      "adapter")
    E("# byte-unchanged (md5 1c4ae5e9).")
    E("# In-image asserts: the 1-file overlay installed "
      "byte-identical; the 8")
    E("# inherited kit md5s (the adapter joins the inherited set); the "
      "255")
    E("# forms at expected counts + the 23 stale forms PROVEN GONE "
      "(the")
    E("# stale-image refusal); the AST census + the "
      "r398/r400/r402/r405/")
    E("# r407/r410 + THE r412 ordering laws; py_compile over the whole "
      "kit;")
    E("# the import smoke + the registration/adapter chain + the r372 "
      "resolver")
    E("# + THE ITEMSIZE PROBE (the r393 law re-proven on this image) + "
      "THE")
    E("# DETECTOR ROUTE PROOF (the wheel-hook install live, the r412 "
      "forms")
    E("# in the installed source, the r410 triple GONE).")
    E("# Serve vehicle UNCHANGED (the r386 build c02fa7a2). WORKING "
      "CANDIDATE")
    E("# -- NOT a certificate (law 11).")
    E("FROM vllm-arc:v0.30.0-b70-p74q")
    E("")
    E("ARG FORK_SHA=unknown")
    E("ARG BUILT=unknown")
    E("")
    E("COPY vllm_gaudi /tmp/p74rst/vllm_gaudi")
    E("COPY overlay.md5 p74r_image_assert.py /tmp/p74rst/")
    E("")
    E(r"RUN set -euxo pipefail; \\")
    E(r"    SP=/opt/venv/lib/python3.12/site-packages; \\")
    E(r"    cp /tmp/p74rst/vllm_gaudi/xpu/patches/lmcint/"
      r"lmc_kvfmt_detector.py \\")
    E(r"       \$SP/vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py; "
      r"\\")
    E(r"    find \$SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf "
      r"{} + || true; \\")
    E(r"    export LD_LIBRARY_PATH=/opt/venv/lib:\$SP/torch/lib; \\")
    E(r"    /opt/venv/bin/python /tmp/p74rst/p74r_image_assert.py; \\")
    E(r"    { cat /etc/vllm-arc/IMAGE_MANIFEST; \\")
    manifest_line = (
        '      echo "p74r=P7.7b R412-KIT CANDIDATE -- p74q + the 1-file '
        "lmcint kit overlay (the detector) of the \\${FORK_SHA} content "
        "commit (PR #398, the r412 ninth-defect fix): the r394g re-leg "
        "located the ninth defect live -- the register-time stock "
        "recovery (initialize_kvcaches_ptr -> "
        "attempt_permute_to_contiguous_view) re-sorts the kit's "
        "strided 5-D views BEFORE discover() sees them, the size-1 "
        "head axis's torch-2.13 natural stride (589,824) exceeding the "
        "token stride (512) moves the singleton NH dim-2 -> dim-1, the "
        "r410 guard's dim-1 token-stride pin rejected the recovered "
        "form, stock discovery returned None -> ValueError "
        "detection.py:68 -> the first attn store died -> zero external "
        "stores -> zero loads (all six r394g LMC-path FAILs one root "
        "cause); the fix: the guard accepts BOTH singleton-NH "
        "positions (_nh2 the r410 triple exactly, _nh1 the recovered "
        "form) with a metadata-only permute(0, 2, 1, 3, 4) "
        "canonicalization back (data_ptr preserved), stock "
        "get_num_blocks/get_block_size read 301/1152 through the "
        "format spec on the returned canonical structure, the "
        "[r43kvfmt] announce carries the form=dim2 / form=dim1rec "
        "tail; construction-proven GREEN (tools/ar/"
        "r412_strideproof.py, 25/25 PASS on the p74q image's own "
        "environment, as-run in a transient CPU container); kit: the "
        "detector 113 -> 155 lines (md5 bc109e47 -> ed68d379), the "
        "adapter byte-unchanged (md5 1c4ae5e9). In-image asserts: the "
        "1-file overlay installed byte-identical; the 8 inherited kit "
        "md5s; the 255 forms at expected counts + the 23 stale forms "
        "PROVEN GONE; the AST census + the "
        "r398/r400/r402/r405/r407/r410/r412 ordering laws; "
        "py_compile over the whole kit; the import smoke + the "
        "registration/adapter chain + the r372 resolver + the "
        "itemsize probe + the DETECTOR ROUTE PROOF (the wheel-hook "
        "install live, the r412 forms in the installed source, the "
        "r410 triple GONE). Serve vehicle UNCHANGED (the r386 build "
        'c02fa7a2). WORKING CANDIDATE -- NOT a certificate (law 11)."; '
        r"\\")
    E(manifest_line)
    E(r'      echo "p74r_fork_sha=\${FORK_SHA}"; \\')
    E(r'      echo "p74r_built=\${BUILT}"; \\')
    E(r'      echo "p74r_built_by=r413"; \\')
    E(r'      echo "p74r_parent=p74q_fork_sha=$P74Q_SHA"; \\')
    E(r'      echo "p74r_grandparent=p74p_fork_sha=$P74P_SHA"; \\')
    E(r'      echo "p74r_greatgrandparent=p74o_fork_sha=$P74O_SHA"; \\')
    E(r"    } > /etc/vllm-arc/IMAGE_MANIFEST.p74r; \\")
    E(r"    mv /etc/vllm-arc/IMAGE_MANIFEST.p74r "
      r"/etc/vllm-arc/IMAGE_MANIFEST; \\")
    E(r"    rm -rf /tmp/p74rst; \\")
    E(r"    tail -8 /etc/vllm-arc/IMAGE_MANIFEST")
    return L


if __name__ == "__main__":
    sys.exit(main())
