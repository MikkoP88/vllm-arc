#!/usr/bin/env python3
"""r419_derive_needles.py -- DERIVE the r419 p74s needle set.

The r397 law: a needle set is DERIVED against the actual committed bytes
of BOTH generations, never asserted from a reading of the diff. This tool
takes the r413 ship's own 255-pin block (the set the p74r image was built
and proved with) as its INPUT and re-derives every line against three
committed generations:

  OLD   = 166e69b8  the p74r content commit -- the INSTALLED base bytes
  PRIOR = 5b724a4f  the p74q content commit (the generation before)
  NEW   = 0646e706  the r418 content commit -- the p74s overlay

Classes:
  adapter  needA / GONEA   carried by proof: the file is byte-identical
                           OLD -> NEW (asserted) and every line is
                           re-proven on the NEW bytes
  detector needD           carried (new == n and old == n); REWRAPPED
                           (new == 0, old == n, and the declared
                           replacement form is new == 1 / old == 0 -- a
                           comment line the r418 edit re-wrapped: the
                           same claim, a different line break); else
                           stale -> GONED (new == 0, old == n); anything
                           else is UNCLASSIFIED and fails the run
           GONED           must stay gone in NEW (and was gone in OLD);
                           the PRIOR-era count is reported per form
           NEW r418 forms  each proven new == expected and old == 0
  shadow   needS / GONES   a NEW class (the shadow had no prior needles:
                           md5-only) -- the r43 contract forms carried
                           (new == old == n), the r418 forms proven
                           new == expected / old == 0, and the convicted
                           from-ptr line GONE (old == 1, new == 0)

Every count is taken BOTH ways the tools read it -- occurrences (the
in-image assert's str.count) and matching LINES (the ship's grep -c) --
and both must equal the expected value (the grep -c line law: a form
twice on one line reads 2 to the assert and 1 to the ship).

The stale-image refusal is then computed MECHANICALLY for the two prior
generations: a tarball of the OLD (p74r) or PRIOR (p74q) bytes, read
against this needle set, fails with the reported missing + stale-present
counts.

Outputs (under the system temp dir, r419derive/): emitted_bash.txt (the
detector + shadow needle lines), emitted_detector_python.txt and
emitted_shadow_python.txt (the in-image FORMS/GONE blocks),
derivation_report.txt and census.json. RC 0 prints R419_DERIVE_OK.
"""

import ast
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(tempfile.gettempdir(), "r419derive")
KIT = "vllm_gaudi/xpu/patches/lmcint/"
ADAPTER = KIT + "vllm_v1_adapter.py"
DETECTOR = KIT + "lmc_kvfmt_detector.py"
SHADOW = KIT + "lmc_twohs_transfer.py"
OLD_SHA = "166e69b8f10557c14e3796fff67d6f8352dff0e8"
PRIOR_SHA = "5b724a4fdef693300955621df4530ac93311d148"
NEW_SHA = "0646e7066dceae57a1454660de5d1b714f6371eb"
R413_SHIP = os.path.join(REPO, "tools", "ar", "r413_ship_p74r.sh")
ANCHOR_FIRST = "# r389 anchors (inherited from p74j)"
ANCHOR_DET = "# the detector needle block -- the r413 derivation output"
ANCHOR_END = 'echo "R413_PIN_KIT_OK'

# a comment line the r418 edit re-wrapped: the stale form -> the form the
# same claim now starts on (proven new == 1 / old == 0 by the run)
REWRAP = {
    "(r412 correction: this note originally":
        "the pointer. r412 correction: this note originally",
}

# the NEW r418 detector forms (label, form, expected count) -- candidates
# until this run proves each new == expected / old == 0
NEW_DE = [
    ("the r418 tenth-defect comment head",
     "arc r418 (2026-12-12): the tenth defect -- the PTRS-FORM STRIDE LOSS.", 1),
    ("the r418 connector-cite line",
     "xpu_connectors.py:130) and hands THAT to", 1),
    ("the r418 live-form law line",
     "multi_layer_kv_transfer -- the live form is always ptrs (the r394i", 1),
    ("the r418 registry attr",
     '_REG_ATTR = "_arc_pool_page_views"', 1),
    ("the r418 registry getter def",
     "def _arc_pool_registry():", 1),
    ("the r418 registry read",
     "reg = getattr(lmcache_native, _REG_ATTR, None)", 1),
    ("the r418 registry create",
     "setattr(lmcache_native, _REG_ATTR, reg)", 1),
    ("the r418 publish function def",
     "def _arc_publish_pool_views(kv_caches, bs):", 1),
    ("the r418 page-view reshape",
     "page = x.reshape(int(x.shape[0]), bs, 2, int(x.shape[4]))", 1),
    ("the r418 copy refusal head",
     "arc r418: the page-view reshape COPIED (data_ptr ", 1),
    ("the r418 copy refusal tail",
     "publish a third buffer to the transfer registry", 1),
    ("the r418 registry write",
     "reg[int(x.data_ptr())] = page", 1),
    ("the r418 publish def + call",
     "_arc_publish_pool_views(kv_caches, bs)", 2),
    ("the r418 publish comment",
     "arc r418: publish the certified views -- the", 1),
    ("the r418 correction note head",
     "(r418 correction: that holds ONLY for the", 1),
]

# the registry's shared object, pinned on the detector side: a form the
# file has carried since r43 (the first hand-authored r418 candidate list
# named it NEW; this run proved it present in all three generations and
# reclassified it -- the r397 catch, recorded in the report). Carried
# when new == old == n, and absent from nothing.
CARRIED_DE = [
    ("the lmcache_native import (the registry's shared object)",
     "import lmcache.lmcache_native as lmcache_native", 1),
]

# the NEW p74r-era GONE detector forms (label, form): present in the
# INSTALLED p74r bytes, absent from the overlay (proven by the run)
GONE_DE_NEW = [
    ("the p74r r412 note head (the line the r418 rewrap retired)",
     "any pitch. (r412 correction: this note originally"),
]

# the shadow class: the r43 contract forms (label, form, expected) --
# carried when new == old == expected
CARRIED_TS = [
    ("the r43 header",
     "arc r43 (2026-10-29): TWO_HS interleaved-pool branch for the torch-baseline", 1),
    ("the r43 source-override law",
     "Source-override kit file (p41b exec_module pattern); the installed", 1),
    ("the TWO_HS format pin",
     "_TWO_HS = int(EngineKVFormat.NL_X_NB_BS_NH_TWO_HS)", 1),
    ("the H2D direction pin",
     "_H2D = int(TransferDirection.H2D)", 1),
    ("the format pass-through guard",
     "if fmt != _TWO_HS or block_size <= 0:", 1),
    ("the layer shape derivation",
     "layer_shape = (num_blocks, block_size, 2, hidden_size)", 1),
    ("the block index derivation",
     "block_indices = valid_slots // block_size", 1),
    ("the block offset derivation",
     "block_offsets = valid_slots % block_size", 1),
    ("the h2d flag",
     "h2d = int(direction) == _H2D", 1),
    ("the presence announce",
     '"[r43xfer] TWO_HS interleaved branch live: "', 1),
    ("the list-form branch",
     "paged = key_value_ptrs[layer_id]", 1),
    ("the store source view",
     "src = key_value[:, layer_id, valid_mask_kv, :].transpose(0, 1)", 1),
    ("the h2d store index",
     "paged[block_indices, block_offsets, :, :] = src.to(paged_memory_device, non_blocking=False)", 1),
    ("the d2h load index",
     "gathered = paged[block_indices, block_offsets, :, :].to(kv_device, non_blocking=False)", 1),
    ("the load writeback",
     "key_value[:, layer_id, valid_mask_kv, :] = gathered.transpose(0, 1)", 1),
    ("the orig capture",
     "_ORIG = mod.multi_layer_kv_transfer", 1),
    ("the from-ptr install capture",
     "_TENSOR_FROM_PTR = mod._tensor_from_ptr", 1),
    ("the install global decl (the second hand-authored r418 candidate "
     "this run reclassified: the OLD shadow's _install already declared "
     "it)",
     "global _ORIG, _TENSOR_FROM_PTR", 1),
    ("the install hook",
     "mod.multi_layer_kv_transfer = _arc_multi_layer_kv_transfer", 1),
]

# the NEW r418 shadow forms (label, form, expected) -- the tenth-defect fix
NEW_TS = [
    ("the r418 tenth-defect comment head",
     "arc r418 (2026-12-12): the tenth defect -- the PTRS-FORM STRIDE LOSS. The", 1),
    ("the r418 connector-cite line",
     "uint64 pointer tensor at register time (xpu_connectors.py:130) and passes", 1),
    ("the r418 lmcache_native import",
     "import lmcache.lmcache_native as lmcache_native", 1),
    ("the r418 from-ptr capture slot",
     "_TENSOR_FROM_PTR = None", 1),
    ("the r418 unregistered flag",
     "_UNREGISTERED_WARNED = False", 1),
    ("the r418 registry attr",
     '_REG_ATTR = "_arc_pool_page_views"', 1),
    ("the r418 registry getter def",
     "def _arc_pool_registry():", 1),
    ("the r418 registry read",
     "reg = getattr(lmcache_native, _REG_ATTR, None)", 1),
    ("the r418 registry create",
     "setattr(lmcache_native, _REG_ATTR, reg)", 1),
    ("the r418 page-view function def",
     "def _arc_page_view(ptr, layer_shape, dtype, device):", 1),
    ("the r418 unregistered global decl",
     "global _UNREGISTERED_WARNED", 1),
    ("the r418 registry lookup",
     "page = _arc_pool_registry().get(ptr)", 1),
    ("the r418 fallback announce",
     '"[r43xfer] UNREGISTERED pool ptr -- C-contiguous fallback "', 1),
    ("the r418 fallback return",
     "return _TENSOR_FROM_PTR(ptr, layer_shape, dtype, device)", 1),
    ("the r418 shape guard",
     "if tuple(page.shape) != tuple(layer_shape):", 1),
    ("the r418 refusal head",
     '"arc r418: the registered page view "', 1),
    ("the r418 refusal tail",
     '"refusing the transfer"', 1),
    ("the r418 certified-view comment",
     "arc r418: the registered stride-true view, never the", 1),
    ("the r418 page-view consumption",
     "paged = _arc_page_view(ptr, layer_shape, key_value.dtype, paged_memory_device)", 1),
]

# the convicted line (label, form): the stride-blind from-ptr
# reconstruction -- present in the INSTALLED p74r shadow, absent from the
# overlay (proven by the run)
GONE_TS = [
    ("the p74r stride-blind from-ptr reconstruction (the tenth defect)",
     "paged = _TENSOR_FROM_PTR(ptr, layer_shape, key_value.dtype, paged_memory_device)"),
]


def git_show(sha, rel):
    """The blob bytes exactly as committed (no worktree, no eol rewrite)."""
    raw = subprocess.run(
        ["git", "-C", REPO, "show", sha + ":" + rel],
        capture_output=True, check=True,
    ).stdout
    return raw.decode("utf-8")


def occ(text, form):
    """Occurrences -- what the in-image assert's str.count reads."""
    return text.count(form)


def nlines(text, form):
    """Matching lines -- what the ship's grep -c reads."""
    return sum(1 for ln in text.split("\n") if form in ln)


def md5(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def parse_pin_block(path):
    """The r413 ship's pin block, line by line: (kind, count, form, label,
    raw line) for every needle line between the first anchor and the
    R413_PIN_KIT_OK echo."""
    with open(path, encoding="utf-8", newline="") as fh:
        lines = fh.read().split("\n")
    start = next(i for i, ln in enumerate(lines)
                 if ln.startswith(ANCHOR_FIRST))
    end = next(i for i, ln in enumerate(lines)
               if ln.startswith(ANCHOR_END))
    out = []
    for raw in lines[start:end]:
        st = raw.strip()
        if not st or st.startswith("#"):
            continue
        toks = shlex.split(raw)
        assert toks[0] in ("needA", "needD", "GONEA", "GONED"), raw
        n = int(toks[1]) if toks[0] in ("needA", "needD") else None
        if n is not None:
            assert len(toks) == 4, raw
            out.append((toks[0], n, toks[2], toks[3], raw))
        else:
            assert len(toks) == 3, raw
            out.append((toks[0], None, toks[1], toks[2], raw))
    return out


def q(form):
    """Double-quoted bash word: the ship's own quoting form (a backslash,
    a double quote, a dollar or a backtick escaped; a single quote needs
    nothing inside double quotes)."""
    esc = (form.replace("\\", "\\\\").replace('"', '\\"')
               .replace("$", "\\$").replace("`", "\\`"))
    return '"' + esc + '"'


def bash_line(kind, n, form, label):
    if n is None:
        return "{} {} {}".format(kind, q(form), q(label))
    return "{} {} {} {}".format(kind, n, q(form), q(label))


def check_line(line, kind, n, form, label):
    """The emit round-trip: shlex must read the line back as the
    (kind, count, form, label) it was built from."""
    toks = shlex.split(line)
    want = [kind] + ([str(n)] if n is not None else []) + [form, label]
    return toks == want


def py_block(name, rows):
    out = [name + " = ["]
    for label, form, n in rows:
        out.append("    ({!r}, {!r}, {}),".format(label, form, n))
    out.append("]")
    return "\n".join(out)


def py_gone_block(name, rows):
    out = [name + " = ["]
    for label, form in rows:
        out.append("    ({!r}, {!r}),".format(label, form))
    out.append("]")
    return "\n".join(out)


def fail(msg, report):
    report.append("FAIL " + msg)
    print("R419_DERIVE_FAIL " + msg)
    return 1


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace",
                               newline="\n")
    os.makedirs(D, exist_ok=True)
    report = []

    # ---- the blobs, straight from the committed bytes ----
    ad_old = git_show(OLD_SHA, ADAPTER)
    ad_new = git_show(NEW_SHA, ADAPTER)
    de_old = git_show(OLD_SHA, DETECTOR)
    de_prior = git_show(PRIOR_SHA, DETECTOR)
    de_new = git_show(NEW_SHA, DETECTOR)
    ts_old = git_show(OLD_SHA, SHADOW)
    ts_prior = git_show(PRIOR_SHA, SHADOW)
    ts_new = git_show(NEW_SHA, SHADOW)
    md5s = {
        "adapter_old": md5(ad_old), "adapter_new": md5(ad_new),
        "detector_prior": md5(de_prior), "detector_old": md5(de_old),
        "detector_new": md5(de_new),
        "shadow_prior": md5(ts_prior), "shadow_old": md5(ts_old),
        "shadow_new": md5(ts_new),
    }
    report.append("== the committed generations (md5 / lines) ==")
    report.append("OLD   {}  detector {} / {} lines; shadow {} / {} lines".format(
        OLD_SHA[:8], md5s["detector_old"], de_old.count("\n"),
        md5s["shadow_old"], ts_old.count("\n")))
    report.append("PRIOR {}  detector {} / {} lines; shadow {} / {} lines".format(
        PRIOR_SHA[:8], md5s["detector_prior"], de_prior.count("\n"),
        md5s["shadow_prior"], ts_prior.count("\n")))
    report.append("NEW   {}  detector {} / {} lines; shadow {} / {} lines".format(
        NEW_SHA[:8], md5s["detector_new"], de_new.count("\n"),
        md5s["shadow_new"], ts_new.count("\n")))
    report.append("      adapter OLD {} NEW {} ({})".format(
        md5s["adapter_old"], md5s["adapter_new"],
        "byte-identical" if ad_old == ad_new else "DIFFERENT"))

    pins = parse_pin_block(R413_SHIP)
    need_a = [p for p in pins if p[0] == "needA"]
    need_d = [p for p in pins if p[0] == "needD"]
    gone_a = [p for p in pins if p[0] == "GONEA"]
    gone_d = [p for p in pins if p[0] == "GONED"]
    report.append("")
    report.append("== the r413 input pin block ({} lines) ==".format(len(pins)))
    report.append("needA {} needD {} GONEA {} GONED {}".format(
        len(need_a), len(need_d), len(gone_a), len(gone_d)))

    rc = 0

    # ---- the adapter: carried by proof ----
    report.append("")
    report.append("== the adapter (needA / GONEA) ==")
    if ad_old != ad_new:
        rc = fail("the adapter is NOT byte-identical OLD -> NEW -- the "
                  "r419 overlay is 2 files; re-derive, do not carry", report)
    else:
        bad = []
        for _, n, form, label, _ in need_a:
            if not (occ(ad_new, form) == n and nlines(ad_new, form) == n):
                bad.append((label, occ(ad_new, form), nlines(ad_new, form), n))
        for _, _, form, label, _ in gone_a:
            if occ(ad_new, form) != 0 or nlines(ad_new, form) != 0:
                bad.append((label, occ(ad_new, form), nlines(ad_new, form), 0))
        if bad:
            rc = fail("adapter pins broke on the NEW bytes: {}".format(bad), report)
        else:
            report.append("the adapter is byte-identical OLD -> NEW (md5 {}): "
                          "{} needA lines carried at identical counts + {} "
                          "GONEA lines still gone, each re-proven on the NEW "
                          "bytes both ways (occurrences + lines)".format(
                              md5s["adapter_new"], len(need_a), len(gone_a)))

    # ---- the detector: classify every needD line ----
    report.append("")
    report.append("== the detector needD classification (occ new/old/prior | lines new/old/prior) ==")
    de_carried = []
    de_gone_new = list(GONE_DE_NEW)
    de_new_forms = []
    unclassified = []
    for _, n, form, label, raw in need_d:
        on, oo, op = occ(de_new, form), occ(de_old, form), occ(de_prior, form)
        ln, lo, lp = nlines(de_new, form), nlines(de_old, form), nlines(de_prior, form)
        counts = "occ {}/{}/{} | lines {}/{}/{}".format(on, oo, op, ln, lo, lp)
        if on == n and oo == n and ln == n and lo == n:
            de_carried.append((n, form, label, raw))
            report.append("CARRIED   {}  [{}]".format(counts, label))
        elif (form in REWRAP and on == 0 and ln == 0 and oo == n and lo == n):
            rep = REWRAP[form]
            if (occ(de_new, rep) == 1 and occ(de_old, rep) == 0
                    and nlines(de_new, rep) == 1 and nlines(de_old, rep) == 0):
                de_gone_new.append((label + " (the p74r line form, rewrapped at r418)", form))
                de_new_forms.append(("the r418 rewrap of the r412 correction note", rep, 1))
                report.append("REWRAPPED {}  [{}] -> the claim now starts {!r} "
                              "(occ new {}/old {})".format(
                                  counts, label, rep, occ(de_new, rep), occ(de_old, rep)))
            else:
                unclassified.append((label, counts,
                                     "the declared replacement {!r} reads new {}/old {} != 1/0".format(
                                         rep, occ(de_new, rep), occ(de_old, rep))))
        elif on == 0 and ln == 0 and oo == n and lo == n:
            de_gone_new.append((label + " (gone at r418)", form))
            report.append("STALE->GONE {}  [{}]".format(counts, label))
        else:
            unclassified.append((label, counts, "count moved or a line split"))

    # ---- the detector forms newly pinned at r419 (carried class) ----
    report.append("")
    report.append("== the detector forms newly pinned at r419, carried class "
                  "(want | occ new/old/prior | lines new/old) ==")
    de_extra = []
    for label, form, want in CARRIED_DE:
        on, oo, op = occ(de_new, form), occ(de_old, form), occ(de_prior, form)
        ln, lo = nlines(de_new, form), nlines(de_old, form)
        ok = on == want and oo == want and ln == want and lo == want
        report.append("{}  want {} | occ {}/{}/{} | lines {}/{}  [{}]".format(
            "CARRIED" if ok else "FAIL", want, on, oo, op, ln, lo, label))
        if ok:
            de_extra.append((label, form, want))
        else:
            unclassified.append((label, "want {} occ {}/{}/{}".format(want, on, oo, op),
                                 "a carried-class detector form is not new==old==n"))

    # ---- the detector GONED lines: stay gone ----
    report.append("")
    report.append("== the detector GONED lines (occ new/old/prior) ==")
    de_gone_carried = []
    for _, _, form, label, _ in gone_d:
        on, oo, op = occ(de_new, form), occ(de_old, form), occ(de_prior, form)
        report.append("{}  {}  [{}]".format(
            "STAYS-GONE" if (on == 0 and oo == 0) else "PRESENT",
            "occ {}/{}/{}".format(on, oo, op), label))
        if on == 0 and oo == 0:
            de_gone_carried.append((label, form))
        else:
            unclassified.append((label, "occ {}/{}/{}".format(on, oo, op),
                                 "a stale detector form is back"))

    # ---- the NEW p74r-era GONE detector forms ----
    report.append("")
    report.append("== the NEW p74r-era GONE detector forms (occ new/old/prior) ==")
    for label, form in GONE_DE_NEW:
        on, oo, op = occ(de_new, form), occ(de_old, form), occ(de_prior, form)
        report.append("{}  {}  [{}]".format(
            "PROVEN" if (on == 0 and oo >= 1) else "FAIL",
            "occ {}/{}/{}".format(on, oo, op), label))
        if not (on == 0 and oo >= 1):
            unclassified.append((label, "occ {}/{}/{}".format(on, oo, op),
                                 "a p74r-era stale form is not gone or never was"))

    # ---- the NEW r418 detector forms ----
    report.append("")
    report.append("== the NEW r418 detector forms (want | occ new/old/prior | lines new/old) ==")
    for label, form, want in NEW_DE:
        on, oo, op = occ(de_new, form), occ(de_old, form), occ(de_prior, form)
        ln, lo = nlines(de_new, form), nlines(de_old, form)
        ok = on == want and oo == 0 and op == 0 and ln == want and lo == 0
        report.append("{}  want {} | occ {}/{}/{} | lines {}/{}  [{}]".format(
            "PROVEN" if ok else "FAIL", want, on, oo, op, ln, lo, label))
        if ok:
            de_new_forms.append((label, form, want))
        else:
            unclassified.append((label, "want {} occ {}/{}/{}".format(want, on, oo, op),
                                 "a NEW detector candidate is not new=expected/old=0"))

    # ---- the shadow class ----
    report.append("")
    report.append("== the shadow needS class (want | occ new/old/prior | lines new/old) ==")
    if ts_prior != ts_old:
        report.append("NOTE the shadow differs p74q -> p74r ({}/{}); the OLD "
                      "generation governs".format(md5s["shadow_prior"], md5s["shadow_old"]))
    ts_carried = []
    ts_new_forms = []
    for label, form, want in CARRIED_TS:
        on, oo, op = occ(ts_new, form), occ(ts_old, form), occ(ts_prior, form)
        ln, lo = nlines(ts_new, form), nlines(ts_old, form)
        ok = on == want and oo == want and ln == want and lo == want
        report.append("{}  want {} | occ {}/{}/{} | lines {}/{}  [{}]".format(
            "CARRIED" if ok else "FAIL", want, on, oo, op, ln, lo, label))
        if ok:
            ts_carried.append((label, form, want))
        else:
            unclassified.append(("shadow " + label,
                                 "want {} occ {}/{}/{}".format(want, on, oo, op),
                                 "an r43 contract form is not old==new==n"))
    for label, form, want in NEW_TS:
        on, oo, op = occ(ts_new, form), occ(ts_old, form), occ(ts_prior, form)
        ln, lo = nlines(ts_new, form), nlines(ts_old, form)
        ok = on == want and oo == 0 and op == 0 and ln == want and lo == 0
        report.append("{}  want {} | occ {}/{}/{} | lines {}/{}  [{}]".format(
            "PROVEN" if ok else "FAIL", want, on, oo, op, ln, lo, label))
        if ok:
            ts_new_forms.append((label, form, want))
        else:
            unclassified.append(("shadow " + label,
                                 "want {} occ {}/{}/{}".format(want, on, oo, op),
                                 "an r418 shadow candidate is not new=expected/old=0"))
    report.append("")
    report.append("== the shadow GONES (occ new/old/prior) ==")
    for label, form in GONE_TS:
        on, oo, op = occ(ts_new, form), occ(ts_old, form), occ(ts_prior, form)
        report.append("{}  {}  [{}]".format(
            "PROVEN" if (on == 0 and oo >= 1) else "FAIL",
            "occ {}/{}/{}".format(on, oo, op), label))
        if not (on == 0 and oo >= 1):
            unclassified.append(("shadow " + label, "occ {}/{}/{}".format(on, oo, op),
                                 "the convicted from-ptr line is not gone"))

    if unclassified:
        for item in unclassified:
            report.append("UNCLASSIFIED {} -- {} ({})".format(*item))
        rc = fail("{} unclassified pin(s)".format(len(unclassified)), report)

    # ---- the mechanical stale-image refusal ----
    stale = {}
    for era, det, shd in (("p74r", de_old, ts_old), ("p74q", de_prior, ts_prior)):
        missing = 0
        for n, form, label, raw in de_carried:
            if occ(det, form) != n:
                missing += 1
        for label, form, want in de_extra:
            if occ(det, form) != want:
                missing += 1
        for _, form, want in de_new_forms:
            if occ(det, form) != want:
                missing += 1
        for _, form, want in ts_carried + ts_new_forms:
            if occ(shd, form) != want:
                missing += 1
        present = 0
        for _, form in de_gone_carried + de_gone_new:
            if occ(det, form) != 0:
                present += 1
        for _, form in GONE_TS:
            if occ(shd, form) != 0:
                present += 1
        stale[era] = {"missing": missing, "stale_present": present}
    report.append("")
    report.append("== the mechanical stale-image refusal (the kit pair read against this set) ==")
    report.append("the p74r bytes (the INSTALLED base kit): {} positive forms missing + "
                  "{} stale forms still present".format(
                      stale["p74r"]["missing"], stale["p74r"]["stale_present"]))
    report.append("the p74q bytes: {} positive forms missing + {} stale forms still present".format(
        stale["p74q"]["missing"], stale["p74q"]["stale_present"]))

    census = {
        "needA": len(need_a),
        "needD_carried": len(de_carried) + len(de_extra),
        "needD_carried_r413": len(de_carried),
        "needD_extra": len(de_extra),
        "needD_new": len(de_new_forms),
        "GONEA": len(gone_a),
        "GONED_carried": len(de_gone_carried),
        "GONED_new": len(de_gone_new),
        "needS_carried": len(ts_carried),
        "needS_new": len(ts_new_forms),
        "GONES": len(GONE_TS),
        "stale": stale,
        "md5": md5s,
        "lines": {
            "detector_new": de_new.count("\n"),
            "detector_old": de_old.count("\n"),
            "shadow_new": ts_new.count("\n"),
            "shadow_old": ts_old.count("\n"),
        },
    }
    census["positive"] = (census["needA"] + census["needD_carried"]
                          + census["needD_new"] + census["needS_carried"]
                          + census["needS_new"])
    census["gone"] = (census["GONEA"] + census["GONED_carried"]
                      + census["GONED_new"] + census["GONES"])
    census["pins"] = census["positive"] + census["gone"]

    if rc:
        with open(os.path.join(D, "derivation_report.txt"), "w",
                  encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(report) + "\n")
        return rc

    # ---- emit ----
    bash = []
    bash.append("# the detector needle block -- the r419 derivation output (the r397")
    bash.append("# law: the r413 pin block RE-DERIVED against the actual "
                + NEW_SHA[:8])
    bash.append("# bytes + proven against the p74r AND p74q generations; "
                "byte-identical to")
    bash.append("# the build tool's block, the tool-pair consistency law)")
    emitted = []  # (kind, count, form, label, raw line) -- the round-trip set

    def emit(kind, n, form, label, raw=None):
        raw = bash_line(kind, n, form, label) if raw is None else raw
        bash.append(raw)
        emitted.append((kind, n, form, label, raw))

    # the carried lines keep their r413 bytes exactly (the same form, the
    # same count, the same label)
    for n, form, label, raw in de_carried:
        emit("needD", n, form, label, raw)
    bash.append("# the detector forms newly pinned at r419, carried class (the "
                "registry's shared")
    bash.append("# object -- present in every generation, proven new==old==n)")
    for label, form, want in de_extra:
        emit("needD", want, form, label)
    bash.append("# the NEW r418 detector forms (the tenth-defect fix -- proven "
                "new=expected/old=0 by this derivation)")
    for label, form, want in de_new_forms:
        emit("needD", want, form, label)
    bash.append("# the stale-kit refusals: the p74p-era + p74q-era forms "
                "PROVEN GONE (carried) + the NEW")
    bash.append("# p74r-era form (the line the r418 rewrap retired -- "
                "present in the installed p74r bytes)")
    for label, form in de_gone_carried:
        emit("GONED", None, form, label)
    for label, form in de_gone_new:
        emit("GONED", None, form, label)
    bash.append("# the NEW shadow needle class (the shadow had no prior "
                "needles -- md5-only): the r43 contract")
    bash.append("# forms carried + the r418 forms proven new=expected/old=0")
    for label, form, want in ts_carried:
        emit("needS", want, form, label)
    for label, form, want in ts_new_forms:
        emit("needS", want, form, label)
    bash.append("# the tenth-defect refusal: the convicted stride-blind from-ptr "
                "reconstruction (present in the")
    bash.append("# installed p74r shadow, absent from the overlay)")
    for label, form in GONE_TS:
        emit("GONES", None, form, label)

    # the emit round-trip: every emitted line reads back as the tuple it
    # was built from
    for kind, n, form, label, raw in emitted:
        if not check_line(raw, kind, n, form, label):
            return fail("emit round-trip broke: {}".format(raw), report)

    # the emitted python must parse back to the same tuples, in the same
    # order as the bash lines (the tool-pair consistency law spans both
    # representations: one set, two readers)
    de_py = ([(label, form, n) for n, form, label, raw in de_carried]
             + de_extra + de_new_forms)
    py_de = (py_block("FORMS_DE", de_py)
             + "\n" + py_gone_block("GONE_FORMS_DE", de_gone_carried + de_gone_new))
    py_ts = (py_block("FORMS_TS", ts_carried + ts_new_forms)
             + "\n" + py_gone_block("GONE_FORMS_TS", GONE_TS))
    got_de = {}
    for stmt in ast.parse(py_de).body:
        got_de[stmt.targets[0].id] = ast.literal_eval(stmt.value)
    got_ts = {}
    for stmt in ast.parse(py_ts).body:
        got_ts[stmt.targets[0].id] = ast.literal_eval(stmt.value)
    assert [tuple(x) for x in got_de["FORMS_DE"]] == de_py
    assert [tuple(x) for x in got_de["GONE_FORMS_DE"]] == de_gone_carried + de_gone_new
    assert [tuple(x) for x in got_ts["FORMS_TS"]] == ts_carried + ts_new_forms
    assert [tuple(x) for x in got_ts["GONE_FORMS_TS"]] == GONE_TS
    # the two readers carry ONE set: positive + gone, form by form
    pos_bash = [(f, n) for kind, n, f, label, raw in emitted if n is not None]
    pos_py = [(f, n) for _, f, n in got_de["FORMS_DE"]] + [
        (f, n) for _, f, n in got_ts["FORMS_TS"]]
    gone_bash = [f for kind, n, f, label, raw in emitted if n is None]
    gone_py = ([f for _, f in got_de["GONE_FORMS_DE"]]
               + [f for _, f in got_ts["GONE_FORMS_TS"]])
    if sorted(pos_bash) != sorted(pos_py) or sorted(gone_bash) != sorted(gone_py):
        return fail("the bash and python emissions disagree", report)

    report.append("")
    report.append("== the census ==")
    for key in ("needA", "needD_carried", "needD_new", "needS_carried",
                "needS_new", "GONEA", "GONED_carried", "GONED_new", "GONES",
                "positive", "gone", "pins"):
        report.append("{} {}".format(key, census[key]))

    outs = {
        "emitted_bash.txt": "\n".join(bash) + "\n",
        "emitted_detector_python.txt": py_de + "\n",
        "emitted_shadow_python.txt": py_ts + "\n",
        "derivation_report.txt": "\n".join(report) + "\n",
        "census.json": json.dumps(census, indent=2, sort_keys=True) + "\n",
    }
    for name, txt in outs.items():
        with open(os.path.join(D, name), "w", encoding="utf-8",
                  newline="\n") as fh:
            fh.write(txt)
        print("R419_DERIVE_WROTE {} {} bytes md5 {}".format(
            name, len(txt.encode("utf-8")), md5(txt)))
    print("R419_DERIVE_OK (the r413 {}-pin block re-derived: {} positive "
          "[{} adapter + {} detector: {} carried + {} NEW r418 + {} shadow: "
          "{} carried + {} NEW r418], {} stale GONE [{} adapter + {} "
          "detector: {} carried + {} NEW p74r-era + {} shadow]; the p74r "
          "bytes fail with {} missing + {} stale-present, the p74q bytes "
          "with {} + {})".format(
              len(pins), census["positive"], census["needA"],
              census["needD_carried"] + census["needD_new"],
              census["needD_carried"], census["needD_new"],
              census["needS_carried"] + census["needS_new"],
              census["needS_carried"], census["needS_new"],
              census["gone"], census["GONEA"],
              census["GONED_carried"] + census["GONED_new"],
              census["GONED_carried"], census["GONED_new"], census["GONES"],
              stale["p74r"]["missing"], stale["p74r"]["stale_present"],
              stale["p74q"]["missing"], stale["p74q"]["stale_present"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
