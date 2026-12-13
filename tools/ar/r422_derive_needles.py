#!/usr/bin/env python3
"""r422_derive_needles.py -- the p74t needle set DERIVED (the r397 law:
derived, never asserted). The successor of the r419 derivation: the r419
pin block (the committed 312 pins) re-derived against the ACTUAL
fad813da bytes.

The r421 fix is a THREE-file overlay on the p74s installed bytes
(0646e706 -> fad813da, exactly 3 vllm_gaudi files):
  the lmcint adapter       +87/-4  the scheduler-role walk reads the
                                   worker-config handoff, the fail-loud
                                   gate, the walk-source INFO line
  sched_kv_config_handoff  +98/-0  the NEW wheel hook attaching the
                                   unflattened worker config
  platform.py               +5/-0  the 11th _WHEEL_HOOKS entry
The detector and the shadow are byte-identical 0646e706 -> fad813da.

THE TWO-READER LAW (new at r422; r419 never met it because every r419
pin had occurrences == lines): the ship's `grep -cF` counts MATCHING
LINES, the in-image assert's `str.count` counts OCCURRENCES. A form
that rides a line twice, or more than one line, reads differently in
the two readers, so every pin carries BOTH numbers -- lo/ln (matching
lines old/new: the bash needle count) and oo/on (occurrences old/new:
the python row count) -- and this derivation is the only place the two
are married (census.json records both; the generator gates bash == ln
and python == on by label).

THE ADAPTER CLASSES (every r419 needA line, classified by the bytes):
  CARRIED      lo == oo == n == ln == on   the raw line kept byte-exact
  COUNT-MOVED  lo == n, ln != 0, ln != n   the count digit edited IN
                                           PLACE (label + form kept)
  STALE->GONE  lo == n, ln == 0            the line REMOVED here and
                                           re-emitted as a GONEA line
  UNCLASSIFIED anything else               -> FAIL (re-derive; never
                                           carry by hand)
THE DIFF-ACCOUNTING GATES over `git diff -U0 OLD NEW -- <file>`: the
hunks are enumerated and APPLIED to the OLD lines -- the reconstruction
must equal the NEW lines exactly (every changed line accounted for,
none invented); for every changed adapter pin
  ln - lo == lines(added) - lines(removed)
  on - oo == occ(added) - occ(removed).
THE DIFF-COVERAGE LAW over the changed CODE lines: every ADDED code
line (not blank, first token not a comment, not a docstring line, not
bare bracket punctuation) contains at least one DISCRIMINATING form (a
NEW form, or a form whose count rose); every REMOVED code line contains
a form whose count fell or went GONE. Curated contract pins come first;
an added code line that no curated or count-moved form covers gets a
MECHANICAL pin (the stripped line itself, its count derived), so the
derivation -- not the hand -- completes the set. Comment-only lines
are reported unpinned: the md5 byte law owns prose.
THE HOOK SURFACE CENSUS: the same coverage law over EVERY code line of
the new file (curated contract pins + the mechanical remainder), every
curated form proven occurrences == lines == expected.
THE PLATFORM ENTRY CENSUS: every _WHEEL_HOOKS entry's source segment is
a pin (the carried entries old == new, the r421 entry NEW) + the
installer route contract; the diff is exactly the entry + its comment.
THE CROSS-FILE WIRING LAWS: the adapter's handoff attribute literal ==
the hook's; the platform entry's patch name == the hook file stem, and
its module == the target the hook's docstring declares.
THE CARRY-PROOF GATES: the input ship block and the r419 in-image assert
agree by label (form + count) for all six r419 classes; the re-emitted
detector/shadow python blocks are byte-identical to the r419 assert's
own; the carried adapter rows keep their r419 bytes.
THE STALE-IMAGE REFUSAL, MECHANICAL: the whole set read against the
p74s / p74r / p74q generations -- every era fails with >= 1 missing
positive form AND >= 1 stale form present (a vacuous refusal is a
defect).

Outputs (tempfile.gettempdir()/r422derive/): emitted_bash.txt (the
COMPLETE needle block: comments + the 8 needle classes), one python
list block per class (py_FORMS_AD.txt ...), emitted_echo.txt (the
ship's PIN_KIT_OK line, its counts derived), derivation_report.txt,
census.json (every pin with lo/ln/oo/on + its class). A failing run
writes no outputs and removes the previous outputs first (the
generator refuses without the census).

THE JOIN KEY is the (class, label) pair: the r419 block carries six
labels twice by design (the r418 shared-registry forms, pinned in the
detector AND the shadow), so a label is unique within its class, never
required unique across the block.

--selftest runs the positive controls (every class and every gate fired
on a deliberately broken input, the clean pair held silent): the
COUNT-MOVED / STALE->GONE / does-not-hold classes (all three EMPTY in
this derivation -- proven alive on mutated texts), the hunk
reconstruction refusing a doctored hunk and a doctored NEW, the two
readers diverging on a doubled occurrence, the word law, the one-sided
refusal, the join-key duplicates.

usage: python tools/ar/r422_derive_needles.py [--selftest]
"""
import ast
import copy
import hashlib
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import tokenize

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(tempfile.gettempdir(), "r422derive")
PATCH = "vllm_gaudi/xpu/patches/"
ADAPTER = PATCH + "lmcint/vllm_v1_adapter.py"
DETECTOR = PATCH + "lmcint/lmc_kvfmt_detector.py"
SHADOW = PATCH + "lmcint/lmc_twohs_transfer.py"
HOOK = PATCH + "sched_kv_config_handoff.py"
PLATFORM = "vllm_gaudi/xpu/platform.py"
R419_SHIP_REL = "tools/ar/r419_ship_p74s.sh"
R419_BUILD_REL = "tools/ar/r419_build_p74s.sh"

# the generations: the INSTALLED base (the p74s content commit) -> the
# r421 fix (main); the two earlier kit eras for the refusal arithmetic
OLD_SHA = "0646e7066dceae57a1454660de5d1b714f6371eb"
PRIOR_SHA = "166e69b8f10557c14e3796fff67d6f8352dff0e8"
PRIOR2_SHA = "5b724a4fdef693300955621df4530ac93311d148"
NEW_SHA = "fad813dae7e9aa82b0123c46dc614f4a6b6a99f3"
# the commit carrying the r419 tool trio (the input pin block + the
# in-image assert the python blocks are re-derived from)
TPL_SHA = NEW_SHA
ERAS = (("p74q", PRIOR2_SHA), ("p74r", PRIOR_SHA), ("p74s", OLD_SHA), ("p74t", NEW_SHA))
BASE, NEW = "p74s", "p74t"

# the image-side byte facts (re-proven on the rig by the build's base-era
# proof + the in-image byte law): the INSTALLED base kit + the overlay
BASE_MD5 = {
    ADAPTER: "1c4ae5e92f6179db074c93952d89a869",
    DETECTOR: "563832177444610436af5d15639ed46c",
    SHADOW: "6c4dd9f4372b895a8bfa7811b3ab9619",
    PLATFORM: "c92d5dc2d8212f29342364b9b6120604",
}
NEW_MD5 = {
    ADAPTER: "49f4d10b7920539151493044fbaab328",
    HOOK: "83b4baa183958a4e44618fa0e3c0a062",
    PLATFORM: "6dc9ad4bab035cc5955ba2454011070e",
}
# the overlay is exactly these three files (the ship's delta gate owns
# the repo-side proof; this is the derivation's own file set)
OVERLAY = (ADAPTER, HOOK, PLATFORM)

# the input block: the first pin line .. the PIN_KIT_OK echo
ANCHOR_FIRST = ('needA 1 "if isinstance(spec, UniformTypeKVCacheSpecs):"'
                ' "the r389 wrapper branch"')
ANCHOR_END = 'echo "R419_PIN_KIT_OK'
DET_HEADER = "# the detector needle block -- the r419 derivation output (the r397"
ERA_NOTE_OLD = "# refusals below add the p74q + p74r eras)"
ERA_NOTE_NEW = (
    "# refusals below add the p74q + p74r eras; the r421 delta under the",
    "# carried lines adds the p74s era -- the FLATTENED-config walk loop)",
)
FENCE_OPEN = "cat > \"$CTX/p74s_image_assert.py\" <<'ASSERT_EOF'\n"
FENCE_CLOSE = "\nASSERT_EOF\n"

# the needle kinds of the r419 block (parsed) and of the r422 block
# (emitted); the file each kind reads
R419_KINDS = ("needA", "needD", "needS", "GONEA", "GONED", "GONES")
GONE_KINDS = ("GONEA", "GONED", "GONES")
KIND_FILE = {
    "needA": ADAPTER, "GONEA": ADAPTER, "needD": DETECTOR, "GONED": DETECTOR,
    "needS": SHADOW, "GONES": SHADOW, "needH": HOOK, "needP": PLATFORM,
}

# ---- the curated r421 adapter contract (label, form, expected) -- each
# PROVEN new=expected / old=0 by the derivation; the diff-coverage law
# adds whatever code lines these do not reach
NEW_AD = (
    ("the r421 handoff attribute constant (the same literal in the hook)",
     '_ARC_WORKER_CONFIG_ATTR = "arc_worker_kv_cache_config"', 1),
    ("the r421 walk-source initializer (the no-handoff default)",
     '_arc_walk_source = "scheduler-config"', 1),
    ("the r421 walked-config initializer",
     "_walk_kv_cache_config = kv_cache_config", 1),
    ("the r421 scheduler-role handoff read gate",
     "if role == KVConnectorRole.SCHEDULER and kv_cache_config is not None:", 1),
    ("the r421 handoff getattr head",
     "_arc_handoff = getattr(", 1),
    ("the r421 handoff getattr tail (the attribute + the None default)",
     "kv_cache_config, _ARC_WORKER_CONFIG_ATTR, None", 1),
    ("the r421 handoff-present gate",
     "if _arc_handoff is not None:", 1),
    ("the r421 walked-config switch",
     "_walk_kv_cache_config = _arc_handoff", 1),
    ("the r421 walk-source switch (the handoff announce value the live leg greps)",
     '_arc_walk_source = "handoff"', 1),
    ("the r421 walk loop over the WALKED config",
     "for g_idx, group in enumerate(_walk_kv_cache_config.kv_cache_groups):", 1),
    ("the r421 record-correction comment head",
     "# failure mode). arc r421 RECORD CORRECTION: the old", 1),
    ("the r421 fail-loud ValueError head (the live leg ABSENCE needle)",
     '"arc r421: LMCache scheduler-role walk classified "', 1),
    ("the r421 fail-loud 'NO full-attention group' leg",
     "and not fa_group_ids", 1),
    ("the r421 fail-loud 'no wrapper group left' leg",
     "isinstance(g.kv_cache_spec, UniformTypeKVCacheSpecs)", 1),
    ("the r421 fail-loud text names the convicted plan",
     '"MAMBA group-0 slot plan (the r420 wrong-slot-plan "', 1),
    ("the r421 fail-loud text cites the hook module (the cross-file law)",
     '"from patches/sched_kv_config_handoff.py) never "', 1),
    ("the r421 fail-loud tail (the refuse-to-run sentence)",
     '"defect). Fix the wheel hook; do not run this lane."', 1),
    ("the r421 walk-source INFO format head (the live leg PRESENCE needle)",
     '"LMCache scheduler walk source=%s (fa_gidx=%d "', 1),
    ("the r421 walk-source INFO format tail",
     '"fa_gidxs=%s idx_layers=%d)",', 1),
)
# the convicted p74s-era form that MUST be in the emitted GONEA set
# (present in the installed p74s bytes, retired at r421)
GONE_AD_NEW = (
    ("the p74s walk loop over the FLATTENED scheduler config (the r420 "
     "wrong-slot-plan defect, retired at r421)",
     "for g_idx, group in enumerate(kv_cache_config.kv_cache_groups):"),
)

# ---- the curated hook contract (label, form, expected): occurrences ==
# lines == expected on the new file; the file is absent from every
# earlier generation
NEW_HK = (
    ("the wraps dependency",
     "import functools", 1),
    ("the fork logger tree (the vllm plugin logger law)",
     'logger = init_logger("vllm.platforms.arc")', 1),
    ("the handoff attribute literal (the same literal in the adapter)",
     'WORKER_CONFIG_ATTR = "arc_worker_kv_cache_config"', 1),
    ("the idempotence marker",
     '_HOOK_MARKER = "_arc_r421_handoff"', 1),
    ("the install entry (the name both platform routes call)",
     "def _install(mod) -> None:", 1),
    ("the wrap target read (the wheel function this hook wraps)",
     'fn = getattr(mod, "generate_scheduler_kv_cache_config", None)', 1),
    ("the wheel-drift gate",
     "if fn is None:", 1),
    ("the wheel-drift refusal head",
     '"sched_kv_config_handoff: target module has no "', 1),
    ("the idempotence gate",
     "if getattr(fn, _HOOK_MARKER, False):", 1),
    ("the transparent wrapper (the wheel function's name + docstring kept)",
     "@functools.wraps(orig)", 1),
    ("the wrapper def",
     "def _sched_cfg_with_worker_cfg(kv_cache_configs, *args, **kwargs):", 1),
    ("the wheel function called first (the upstream flatten stands)",
     "cfg = orig(kv_cache_configs, *args, **kwargs)", 1),
    ("the empty-list pass-through gate",
     "if not kv_cache_configs:", 1),
    ("THE HANDOFF (the unflattened worker config attached to the scheduler config)",
     "setattr(cfg, WORKER_CONFIG_ATTR, kv_cache_configs[0])", 1),
    ("the loud seam",
     "except Exception as e:  # noqa: BLE001", 1),
    ("the attach-refusal head",
     '"arc r421: sched_kv_config_handoff could not attach "', 1),
    ("the refusal raise chained to its cause (the loud seam stays diagnosable)",
     ") from e", 1),
    ("the attach-refusal raise",
     "raise RuntimeError(", 1),
    ("the logger import (the fork logger tree)",
     "from vllm.logger import init_logger", 1),
    ("the original wheel function kept (the wrap delegates to it)",
     "orig = fn", 1),
    ("the wheel-drift refusal raise",
     "raise AttributeError(", 1),
    ("the two pass-through / return sites of the wrapper",
     "return cfg", 2),
    ("the attribute read by the setattr and by the announce (the count law)",
     "WORKER_CONFIG_ATTR,", 2),
    ("the wrapper marked (the idempotence the second install route reads)",
     "setattr(_sched_cfg_with_worker_cfg, _HOOK_MARKER, True)", 1),
    ("THE INSTALL (the module attribute replaced)",
     "mod.generate_scheduler_kv_cache_config = _sched_cfg_with_worker_cfg", 1),
    ("the wrap announce (the live leg PRESENCE needle)",
     '"arc r421: generate_scheduler_kv_cache_config wrapped -- worker "', 1),
)

# ---- the platform installer route contract (label, form): carried,
# old == new (count derived); the entry lines themselves come from the
# AST census. The two FAILED lines are the live leg's ABSENCE needles
ROUTE_PF = (
    ("the patch loader def (the standalone sub-package route)",
     "def _load_wheel_patch(patch_name: str):"),
    ("the top-level patch import route (the hook has no dot)",
     'return import_module(f"vllm_gaudi.xpu.patches.{patch_name}")'),
    ("the finder's target set read off the hook table",
     "self._targets = {t for t, _ in _WHEEL_HOOKS}"),
    ("the exec-wrap route: the patch name looked up per target",
     "patch_name = dict(_WHEEL_HOOKS)[fullname]"),
    ("the exec-wrap route: the patch module loaded",
     "patch = _load_wheel_patch(patch_name)"),
    ("the exec-wrap route: the install call",
     "patch._install(module)"),
    ("the exec-wrap route: the OK line",
     '"ArcXpuPlatform: wheel hook %s <- patches.%s OK",'),
    ("the exec-wrap route: the FAILED line (the live leg ABSENCE needle)",
     '"ArcXpuPlatform: wheel hook %s <- patches.%s FAILED: %r", fullname, patch_name, e)'),
    ("the installer def (register-time, every vllm process)",
     "def _install_wheel_hooks() -> None:"),
    ("the finder installed at the meta-path head",
     "sys.meta_path.insert(0, _WheelHookFinder())"),
    ("the already-imported route: the table walk",
     "for target, patch_name in _WHEEL_HOOKS:"),
    ("the already-imported route: the install call",
     "_load_wheel_patch(patch_name)._install(mod)"),
    ("the already-imported route: the FAILED line (the live leg ABSENCE needle)",
     '"ArcXpuPlatform: in-place wheel hook %s <- patches.%s FAILED: %r",'),
)
R421_ENTRY = ("vllm.v1.engine.core", "sched_kv_config_handoff")

_SKIP_TOKS = (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
              tokenize.ENDMARKER, tokenize.ENCODING)
_TRIVIAL = re.compile(r"[()\[\]{},:\s]*")


# ---------------------------------------------------------------- readers
def occ(text, form):
    """the python reader: occurrences"""
    return text.count(form)


def nlines(text, form):
    """the bash reader (grep -cF): matching lines"""
    return sum(1 for ln in text.split("\n") if form in ln)


def md5(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def git_blob(sha, rel):
    """a committed blob's text straight from git (None when the path does
    not exist at that commit -- a file not yet born); CR bytes refuse"""
    p = subprocess.run(["git", "-C", REPO, "show", sha + ":" + rel],
                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if p.returncode != 0:
        return None
    assert b"\r" not in p.stdout, "CR byte in {} at {}".format(rel, sha[:8])
    return p.stdout.decode("utf-8")


_HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def git_diff(old, new, rel):
    """`git diff -U0` parsed: [{old: (start, count), new: (start, count),
    removed: [lines], added: [lines]}] -- every changed line enumerated"""
    p = subprocess.run(["git", "-C", REPO, "diff", "-U0", old, new, "--", rel],
                       capture_output=True)
    assert p.returncode == 0, p.stderr.decode("utf-8", "replace")
    out = p.stdout.decode("utf-8")
    assert "\r" not in out, "CR byte in the diff of " + rel
    hunks, cur = [], None
    for ln in out.split("\n"):
        m = _HUNK.match(ln)
        if m:
            cur = {"old": (int(m.group(1)), int(m.group(2) or 1)),
                   "new": (int(m.group(3)), int(m.group(4) or 1)),
                   "removed": [], "added": []}
            hunks.append(cur)
        elif cur is None or ln.startswith(("diff ", "index ", "--- ", "+++ ")):
            continue
        elif ln.startswith("-"):
            cur["removed"].append(ln[1:])
        elif ln.startswith("+"):
            cur["added"].append(ln[1:])
        elif ln == "":
            continue
        else:
            raise AssertionError("unexpected diff line {!r} in {}".format(ln[:60], rel))
    return hunks


def reconstruct(old_text, hunks, new_text, rel):
    """apply the -U0 hunks to the OLD lines -- the rebuild must equal NEW
    byte for byte (no changed line invented, none missed). -> the removed
    (old lineno, line) and the added (new lineno, line) code, in order"""
    out = old_text.split("\n")
    shift = 0
    removed, added = [], []
    for h in hunks:
        (a, b), (c, d) = h["old"], h["new"]
        assert len(h["removed"]) == b and len(h["added"]) == d, (rel, a)
        # a zero-count old range starts AFTER its start line
        at = a + shift if b == 0 else a - 1 + shift
        assert out[at:at + b] == h["removed"], "hunk context mismatch {} @ {}".format(rel, a)
        out[at:at + b] = h["added"]
        removed += [(a + i, ln) for i, ln in enumerate(h["removed"])]
        added += [(c + i, ln) for i, ln in enumerate(h["added"])]
        shift += d - b
    assert "\n".join(out) == new_text, "the hunks do not rebuild NEW: " + rel
    return removed, added


def string_stmt_lines(tree):
    """every line of a bare string statement (module / attribute /
    function docstrings) -- prose the pins never own"""
    out = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)):
            out.update(range(node.lineno, node.end_lineno + 1))
    return out


def line_kinds(text):
    """lineno -> blank | docstring | comment | trivial | code (the first
    token decides comment; a bare-bracket line is trivial)"""
    doc = string_stmt_lines(ast.parse(text))
    first = {}
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type not in _SKIP_TOKS:
            first.setdefault(tok.start[0], tok.type)
    kinds = {}
    for i, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            kinds[i] = "blank"
        elif i in doc:
            kinds[i] = "docstring"
        elif first.get(i) == tokenize.COMMENT:
            kinds[i] = "comment"
        elif _TRIVIAL.fullmatch(line.strip()):
            kinds[i] = "trivial"
        else:
            kinds[i] = "code"
    return kinds


# ---------------------------------------------------------------- emitters
def q(word):
    """double-quoted bash word (the ship's own quoting form): a backslash,
    a double quote, a dollar or a backtick escaped"""
    esc = (word.replace("\\", "\\\\").replace('"', '\\"')
               .replace("$", "\\$").replace("`", "\\`"))
    return '"' + esc + '"'


def word_law(kind, form, label):
    """a needle word this derivation refuses to BUILD: a newline (the two
    readers can never agree), a dollar or a backtick (bash expands them
    inside double quotes; shlex -- the round-trip oracle -- does not), a
    non-ASCII byte (the rig's grep runs under the image's own locale)"""
    for what, bad in (("a newline", "\n" in form or "\n" in label),
                      ("a dollar", "$" in form or "$" in label),
                      ("a backtick", "`" in form or "`" in label),
                      ("a non-ASCII byte",
                       not (form.isascii() and label.isascii()))):
        if bad:
            raise AssertionError("a {} pin carries {} -- re-curate: {!r} / {!r}".format(
                kind, what, form, label))


def bash_line(kind, n, form, label):
    word_law(kind, form, label)
    return "{} {} {} {}".format(kind, n, q(form), q(label)) if n is not None \
        else "{} {} {}".format(kind, q(form), q(label))


def check_line(line, kind, n, form, label):
    """the emit round-trip: shlex must read the line back as the
    (kind, count, form, label) it was built from -- for the carried raw
    lines too (a r419 line that fails here is a finding, not a carry)"""
    want = [kind] + ([str(n)] if n is not None else []) + [form, label]
    return shlex.split(line) == want


def py_block(name, rows):
    """the assert's list block exactly as it sits in the assert text"""
    out = [name + " = ["]
    for row in rows:
        out.append("    (" + ", ".join(repr(x) for x in row) + "),")
    out.append("]")
    return "\n".join(out) + "\n"


def list_block(text, head):
    """an assert's own list block: '<head> = [' through the closing ']'"""
    key = "\n" + head + " = [\n"
    assert text.count(key) == 1, "list head not unique: " + head
    a = text.index(key) + 1
    b = text.index("\n]\n", a) + len("\n]\n")
    return text[a:b]


def rows_of(block):
    """the rows of a list block as tuples (one row a line, literal-eval)"""
    rows = []
    for ln in block.split("\n")[1:]:
        st = ln.strip()
        if st not in ("]", ""):
            rows.append(tuple(ast.literal_eval(st.rstrip(","))))
    return rows


def parse_pin_block(lines, kinds=R419_KINDS):
    """a ship's pin block, entry by entry, from the first pin line
    (ANCHOR_FIRST) to the PIN_KIT_OK echo: ("pin", kind, count|None, form,
    label, raw) for a needle line; ("comment"|"blank", None, None, None,
    None, raw) for everything else -- the block's layout travels with its
    pins. The emitted r422 block re-reads through the same parser (its
    kinds passed in; a sentinel echo line closes it)"""
    start = next(i for i, ln in enumerate(lines) if ln == ANCHOR_FIRST)
    end = next(i for i, ln in enumerate(lines) if ln.startswith(ANCHOR_END))
    out = []
    for raw in lines[start:end]:
        st = raw.strip()
        if not st:
            out.append(("blank", None, None, None, None, raw))
            continue
        if st.startswith("#"):
            out.append(("comment", None, None, None, None, raw))
            continue
        toks = shlex.split(raw)
        kind = toks[0]
        assert kind in kinds, raw
        if kind in GONE_KINDS:
            assert len(toks) == 3, raw
            out.append(("pin", kind, None, toks[1], toks[2], raw))
        else:
            assert len(toks) == 4, raw
            out.append(("pin", kind, int(toks[1]), toks[2], toks[3], raw))
    return out


def wheel_hook_entries(text):
    """the _WHEEL_HOOKS table read off the AST: [(module, patch, source
    segment, lineno)], the entry's own source as its pin form"""
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "_WHEEL_HOOKS" for t in node.targets):
            out = []
            for elt in node.value.elts:
                assert (isinstance(elt, ast.Tuple) and len(elt.elts) == 2
                        and all(isinstance(e, ast.Constant) for e in elt.elts)), elt
                out.append((elt.elts[0].value, elt.elts[1].value,
                            ast.get_source_segment(text, elt), elt.lineno))
            return out
    raise AssertionError("no _WHEEL_HOOKS table")


def top_level_names(tree):
    """every module-scope binding name of a module (the census the hook's
    surface gate reports)"""
    names = []
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                for n in ast.walk(t):
                    if isinstance(n, ast.Name):
                        names.append(n.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
        elif isinstance(node, ast.Import):
            names += [(a.asname or a.name).split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names += [a.asname or a.name for a in node.names]
    return names


def str_assign(tree, name):
    """the value of the module-level `name = "literal"` (None when absent)"""
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == name for t in node.targets) \
                and isinstance(node.value, ast.Constant):
            return node.value.value
    return None


def classify(old_text, new_text, pins):
    """r419 needle lines classified by the bytes (the TWO-READER numbers:
    lo/ln = matching lines old/new, oo/on = occurrences old/new)
      CARRIED       lo == oo == n == ln == on   the raw line kept byte-exact
      COUNT-MOVED   lo == n, ln != 0, ln != n   the count edited in place
      STALE->GONE   lo == n, ln == 0            re-emitted as a GONE line
      UNCLASSIFIED  anything else (incl. a pin that does not hold on the
                    old bytes) -> a problem
    -> (cls by label, carried, moved, gone, problems)"""
    cls, carried, moved, gone, problems = {}, [], [], [], []
    for _p, _kind, n, form, label, _raw in pins:
        lo, ln, oo, on = (nlines(old_text, form), nlines(new_text, form),
                          occ(old_text, form), occ(new_text, form))
        d = {"kind": _kind, "label": label, "form": form,
             "lo": lo, "ln": ln, "oo": oo, "on": on}
        if (lo, oo) != (n, n):
            d["cls"] = "UNCLASSIFIED"
            problems.append("an r419 pin does not hold on the base bytes: lines/"
                            "occurrences {}/{} != {} [{}]".format(lo, oo, n, label))
        elif lo == oo == n == ln == on:
            d["cls"] = "carried"
            carried.append(d)
        elif lo == n and ln == 0:
            d["cls"] = "gone"
            gone.append(d)
        elif lo == n:
            d["cls"] = "moved"
            moved.append(d)
        else:
            d["cls"] = "UNCLASSIFIED"
            problems.append("an r419 pin is UNCLASSIFIED: lines {} -> {}, occurrences "
                            "{} -> {} (r419 count {}) [{}] {!r}".format(
                                lo, ln, oo, on, n, label, form))
        cls[label] = d
    return cls, carried, moved, gone, problems


def both_sides(missing, stale):
    """the stale-image refusal law: an era is refused only when the set
    reads >= 1 missing positive form AND >= 1 stale form present"""
    return missing >= 1 and stale >= 1


def vanished(lo, ln, oo, on):
    """the GONE proof (lo/ln = matching lines old/new, oo/on =
    occurrences old/new): the form was REALLY present in the old bytes
    and reads zero in the new, under both readers"""
    return lo >= 1 and lo == oo and ln == 0 and on == 0


def re_count(line, new_n):
    """a python list row's trailing count edited in place (the COUNT-MOVED
    class): ', N),' -> ', new_n),' -- the row's other bytes untouched"""
    m = re.search(r", (\d+)\),\s*$", line)
    assert m, "not a 3-tuple row: " + line
    return line[:m.start(1)] + str(new_n) + line[m.end(1):]


SHORT = {ADAPTER: "adapter", HOOK: "hook", PLATFORM: "platform",
         DETECTOR: "detector", SHADOW: "shadow"}
# the r419 assert's list blocks: needle kind -> list head
LISTS = (("needA", "FORMS_AD"), ("GONEA", "GONE_FORMS_AD"), ("needD", "FORMS_DE"),
         ("GONED", "GONE_FORMS_DE"), ("needS", "FORMS_TS"), ("GONES", "GONE_FORMS_TS"))
# the emitted block's python list blocks: kind -> file stem
PY_OUT = {"needA": "py_FORMS_AD", "GONEA": "py_GONE_FORMS_AD", "needH": "py_FORMS_HK",
          "needP": "py_FORMS_PF", "needD": "py_FORMS_DE", "GONED": "py_GONE_FORMS_DE",
          "needS": "py_FORMS_TS", "GONES": "py_GONE_FORMS_TS"}
PY_HEAD = {"needA": "FORMS_AD", "GONEA": "GONE_FORMS_AD", "needH": "FORMS_HK",
           "needP": "FORMS_PF", "needD": "FORMS_DE", "GONED": "GONE_FORMS_DE",
           "needS": "FORMS_TS", "GONES": "GONE_FORMS_TS"}
OUT_BASH = "emitted_bash.txt"
OUT_ECHO = "emitted_echo.txt"
# the emitted block's needle classes in block order
ORDER = ("needA", "GONEA", "needH", "needP", "needD", "GONED", "needS", "GONES")
OUTS = (OUT_BASH, OUT_ECHO, "derivation_report.txt", "census.json") + tuple(
    v + ".txt" for v in PY_OUT.values())
KIND_ORDER = ("code", "comment", "docstring", "trivial", "blank")


def numstat(old, new, rel):
    """git's own +- count of a file's diff (the cross-check of the hunk census)"""
    p = subprocess.run(["git", "-C", REPO, "diff", "--numstat", old, new, "--", rel],
                       stdout=subprocess.PIPE)
    assert p.returncode == 0
    add, rem = p.stdout.decode("utf-8").split("\t")[:2]
    return int(add), int(rem)


def main():
    if "--selftest" in sys.argv[1:]:
        return selftest()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", newline="\n")
    os.makedirs(D, exist_ok=True)
    for name in OUTS:  # a failing or crashed run leaves no stale outputs behind
        if os.path.exists(os.path.join(D, name)):
            os.remove(os.path.join(D, name))
    report = []
    fails = []

    def fail(msg):
        fails.append(msg)
        report.append("FAIL " + msg)
        print("R422_DERIVE_FAIL " + msg)

    def say(msg=""):
        report.append(msg)
        if msg:
            print(msg)

    def counts(text_old, text_new, form):
        """-> lo, ln, oo, on (matching lines old/new, occurrences old/new)"""
        return (nlines(text_old, form), nlines(text_new, form),
                occ(text_old, form), occ(text_new, form))

    def buildable(form, label):
        return "\n" not in form + label and "$" not in form + label \
            and "`" not in form + label and (form + label).isascii()

    # ---- 0. the committed generations
    files = {rel: {} for rel in SHORT}
    for era, sha in ERAS:
        for rel in files:
            files[rel][era] = git_blob(sha, rel)
    say("== the committed generations (md5 / lines; - = not yet born) ==")
    for era, sha in ERAS:
        cells = []
        for rel in files:
            t = files[rel][era]
            cells.append(SHORT[rel] + (" -" if t is None
                                       else " {} / {}".format(md5(t), t.count("\n"))))
        say("{:<5} {}  {}".format(era, sha[:8], "; ".join(cells)))

    ad_old, ad_new = files[ADAPTER][BASE], files[ADAPTER][NEW]
    de_new, ts_new = files[DETECTOR][NEW], files[SHADOW][NEW]
    hk_new, pf_old, pf_new = files[HOOK][NEW], files[PLATFORM][BASE], files[PLATFORM][NEW]

    # ---- 0b. the image-side byte facts: the INSTALLED base + the overlay
    say()
    say("== the byte facts (the installed base kit / the three overlay files) ==")
    for era, table, what in ((BASE, BASE_MD5, "the installed base"),
                             (NEW, NEW_MD5, "the overlay")):
        for rel, want in table.items():
            got = md5(files[rel][era])
            say("{}  {} {} {} want {}  [{}]".format(
                "OK  " if got == want else "FAIL", era, SHORT[rel], got, want, what))
            if got != want:
                fail("the {} {} is not the expected bytes: {} != {}".format(
                    era, SHORT[rel], got, want))
    if files[HOOK][BASE] is not None:
        fail("the hook already exists at the base commit -- the hook class is not NEW")
    for rel in (DETECTOR, SHADOW):
        if files[rel][BASE] != files[rel][NEW]:
            fail("the {} is not byte-identical base -> new -- re-derive its pins, "
                 "do not carry them".format(SHORT[rel]))
        else:
            say("OK    the {} is byte-identical base -> new (md5 {})".format(
                SHORT[rel], md5(files[rel][NEW])))

    # ---- 1. the input: the r419 ship's pin block
    ship19 = git_blob(TPL_SHA, R419_SHIP_REL)
    build19 = git_blob(TPL_SHA, R419_BUILD_REL)
    entries = parse_pin_block(ship19.split("\n"))
    by_kind = {k: [e for e in entries if e[0] == "pin" and e[1] == k] for k in R419_KINDS}
    n_in = sum(len(v) for v in by_kind.values())
    say()
    say("== the r419 input pin block ({} pins; the committed {}:{}) ==".format(
        n_in, TPL_SHA[:8], R419_SHIP_REL))
    say(" ".join("{} {}".format(k, len(by_kind[k])) for k in R419_KINDS))
    seen = {}
    for k in R419_KINDS:
        if len({e[4] for e in by_kind[k]}) != len(by_kind[k]):
            fail("the r419 {} class carries duplicate labels".format(k))
        for e in by_kind[k]:
            seen.setdefault(e[4], []).append(k)
    shared = sorted(lab for lab, ks in seen.items() if len(ks) > 1)
    say("labels shared across classes (the join key is the (class, label) pair): "
        "{} in {}".format(len(shared), sorted({tuple(seen[lab]) for lab in shared})))
    used = {(k, e[4]) for k in R419_KINDS for e in by_kind[k]}

    # ---- 2. the input two-reader law: the ship block vs the r419 assert
    a = build19.index(FENCE_OPEN) + len(FENCE_OPEN)
    b = build19.index(FENCE_CLOSE, a)
    assert19 = build19[a:b]
    blocks19 = {}
    say()
    say("== the input two-reader law: the ship block vs the r419 in-image assert, by label ==")
    for kind, head in LISTS:
        blocks19[kind] = list_block(assert19, head)
        rows = rows_of(blocks19[kind])
        got = {r[0]: tuple(r[1:]) for r in rows}
        want = {e[4]: ((e[3],) if e[2] is None else (e[3], e[2])) for e in by_kind[kind]}
        same_order = [r[0] for r in rows] == [e[4] for e in by_kind[kind]]
        say("{}  {:<5} {} {:>3} rows: form + count equal by label; order {}".format(
            "OK  " if got == want else "FAIL", kind, head, len(rows),
            "identical" if same_order else "DIFFERENT"))
        if got != want:
            fail("the r419 ship block and the r419 assert disagree on {} by label".format(kind))

    # ---- 3. the adapter: the diff + the classification of every r419 needA
    say()
    say("== the adapter diff ({} -> {}) ==".format(OLD_SHA[:8], NEW_SHA[:8]))
    hunks = git_diff(OLD_SHA, NEW_SHA, ADAPTER)
    removed, added = reconstruct(ad_old, hunks, ad_new, ADAPTER)
    kinds_new, kinds_old = line_kinds(ad_new), line_kinds(ad_old)
    tally = {}
    for side, pairs, kinds in (("added", added, kinds_new), ("removed", removed, kinds_old)):
        for ln, _line in pairs:
            key = (side, kinds[ln])
            tally[key] = tally.get(key, 0) + 1
    ns = numstat(OLD_SHA, NEW_SHA, ADAPTER)
    say("hunks {}; +{} / -{} lines (git numstat +{} / -{}); the hunks rebuild "
        "NEW byte-exact".format(len(hunks), len(added), len(removed), ns[0], ns[1]))
    for side in ("added", "removed"):
        say("  {}: ".format(side) + " ".join(
            "{} {}".format(k, tally[(side, k)]) for k in KIND_ORDER if (side, k) in tally))
    if ns != (len(added), len(removed)):
        fail("the hunk census {} != git numstat {}".format((len(added), len(removed)), ns))

    cls, carried, moved, gone_cls, problems = classify(ad_old, ad_new, by_kind["needA"])
    for problem in problems:
        fail(problem)
    say()
    say("== the adapter needA classification ({} r419 lines) ==".format(len(by_kind["needA"])))
    say("CARRIED {}  COUNT-MOVED {}  STALE->GONE {}".format(
        len(carried), len(moved), len(gone_cls)))
    for d in moved:
        say("MOVED [{}] {!r}  lines {} -> {}  occurrences {} -> {}".format(
            d["label"], d["form"], d["lo"], d["ln"], d["oo"], d["on"]))
    for d in gone_cls:
        say("GONE  [{}] {!r}  lines {} -> 0".format(d["label"], d["form"], d["lo"]))

    bad_acct = []
    for d in cls.values():
        la = sum(1 for _l, line in added if d["form"] in line)
        lr = sum(1 for _l, line in removed if d["form"] in line)
        oa = sum(line.count(d["form"]) for _l, line in added)
        orm = sum(line.count(d["form"]) for _l, line in removed)
        if not (d["ln"] - d["lo"] == la - lr and d["on"] - d["oo"] == oa - orm):
            bad_acct.append(d["label"])
    if bad_acct:
        fail("the diff-accounting identity broke for: {}".format(bad_acct))
    else:
        say("the diff-accounting identity holds for all {} adapter pins "
            "(lines and occurrences)".format(len(cls)))

    say()
    say("== the curated r421 adapter contract (want | occ new/old | lines new/old) ==")
    new_curated = []
    for label, form, want in NEW_AD:
        lo, ln, oo, on = counts(ad_old, ad_new, form)
        ok = on == want and oo == 0 and ln == want and lo == 0 and buildable(form, label)
        say("{}  want {} | occ {}/{} | lines {}/{}  [{}]".format(
            "PROVEN" if ok else "FAIL", want, on, oo, ln, lo, label))
        if ("needA", label) in used:
            fail("a duplicate label: {}".format(label))
        elif ok:
            new_curated.append({"kind": "needA", "label": label, "form": form,
                                "lo": lo, "ln": ln, "oo": oo, "on": on, "cls": "new"})
            used.add(("needA", label))
        else:
            fail("a curated adapter candidate is not new=expected/old=0 (or not "
                 "buildable): {}".format(label))

    up = [d["form"] for d in moved if d["on"] > d["oo"]] + [d["form"] for d in new_curated]
    down = ([d["form"] for d in moved if d["on"] < d["oo"]] + [d["form"] for d in gone_cls]
            + [form for _l, form in GONE_AD_NEW] + [e[3] for e in by_kind["GONEA"]])
    code_added = [(ln, line) for ln, line in added if kinds_new[ln] == "code"]
    code_removed = [(ln, line) for ln, line in removed if kinds_old[ln] == "code"]
    remainder = []
    say()
    say("== the diff-coverage law over the changed code lines "
        "({} added / {} removed) ==".format(len(code_added), len(code_removed)))
    for ln, line in code_added:
        hit = next((f for f in up if f in line), None)
        if hit is None:
            form = line.strip()
            lo, ln2, oo, on = counts(ad_old, ad_new, form)
            if ln2 < 1 or ln2 <= lo or not buildable(form, "x"):
                fail("an added code line no discriminating form reaches is not "
                     "buildable as its own pin: L{} {!r}".format(ln, form))
                report.append("  L{} {} <- UNCOVERED".format(ln, form))
                continue
            label = "the r421 coverage remainder (adapter line {}{})".format(
                ln, "; the count law {} -> {}".format(lo, ln2) if lo else "")
            remainder.append({"kind": "needA", "label": label, "form": form,
                              "lo": lo, "ln": ln2, "oo": oo, "on": on, "cls": "remainder"})
            up.append(form)
            hit = form
        report.append("  L{} {} <- {}".format(ln, line.strip(), hit))
    for ln, line in code_removed:
        hit = next((f for f in down if f in line), None)
        if hit is None:
            fail("a removed code line carries no falling / GONE form: L{} {!r}".format(ln, line))
        else:
            report.append("  L{} {} <- GONE {}".format(ln, line.strip(), hit))
    say("{} added code lines: {} under a curated / count-moved form + {} under the "
        "mechanical remainder; {} removed code lines under a falling / GONE form".format(
            len(code_added), len(code_added) - len(remainder), len(remainder),
            len(code_removed)))
    report.append("  unpinned (comment-only) added lines: {}; removed: {}".format(
        tally.get(("added", "comment"), 0), tally.get(("removed", "comment"), 0)))

    gone_new_pins = [dict(d, cls="gone",
                          label=d["label"] + " (the p74s line form, retired at r421)")
                     for d in gone_cls]
    gone_forms = {d["form"] for d in gone_new_pins}
    say()
    say("== the NEW p74s-era GONEA set (present in the installed p74s bytes, gone at "
        "fad813da) ==")
    for label, form in GONE_AD_NEW:
        lo, ln, oo, on = counts(ad_old, ad_new, form)
        ok = vanished(lo, ln, oo, on) and buildable(form, label)
        say("{}  lines {}/{} | occ {}/{}  [{}]".format(
            "PROVEN" if ok else "FAIL", ln, lo, on, oo, label))
        if not ok:
            fail("the convicted p74s-era form is not gone (or never was): {!r}".format(form))
        elif form not in gone_forms:
            if ("GONEA", label) in used:
                fail("a duplicate label: {}".format(label))
            gone_new_pins.append({"kind": "GONEA", "label": label, "form": form,
                                  "lo": lo, "ln": 0, "oo": oo, "on": 0, "cls": "new-gone"})
            gone_forms.add(form)
            used.add(("GONEA", label))

    # ---- 4. the detector + the shadow: CARRIED BY PROOF
    say()
    say("== the detector + the shadow: CARRIED BY PROOF (byte-identical base -> new) ==")
    ds_pins = {}
    py_ds = {}
    for kind, text in (("needD", de_new), ("GONED", de_new), ("needS", ts_new),
                       ("GONES", ts_new)):
        ds_pins[kind] = []
        for e in by_kind[kind]:
            n, form, label = e[2], e[3], e[4]
            gl, go = nlines(text, form), occ(text, form)
            ok = (gl == go == 0) if kind in GONE_KINDS else (gl == go == n)
            if not ok:
                fail("a {} pin broke on the new bytes: lines/occurrences {}/{} != {} "
                     "[{}]".format(kind, gl, go, n, label))
            ds_pins[kind].append({"kind": kind, "label": label, "form": form, "lo": gl,
                                  "ln": gl, "oo": go, "on": go,
                                  "cls": "carried-gone" if kind in GONE_KINDS else "carried"})
        py_ds[kind] = py_block(PY_HEAD[kind], [
            (d["label"], d["form"]) + (() if kind in GONE_KINDS else (d["on"],))
            for d in ds_pins[kind]])
        same = py_ds[kind] == blocks19[kind]
        say("{}  {} {} pins hold on the new bytes; the re-emitted python block is "
            "{}byte-identical to the r419 assert's".format(
                "OK  " if same else "FAIL", kind, len(ds_pins[kind]),
                "" if same else "NOT "))
        if not same:
            fail("the re-emitted {} python block differs from the r419 assert's".format(kind))


    # ---- 5. the hook: the curated contract + the surface census
    say()
    say("== the hook (a NEW file: absent from every earlier generation) ==")
    hk_tree = ast.parse(hk_new)
    hk_kinds = line_kinds(hk_new)
    hk_lines = hk_new.split("\n")
    hk_tally = {}
    for k in hk_kinds.values():
        hk_tally[k] = hk_tally.get(k, 0) + 1
    say("lines by kind: " + " ".join(
        "{} {}".format(k, hk_tally[k]) for k in KIND_ORDER if k in hk_tally))
    say("module-scope bindings: {}".format(top_level_names(hk_tree)))
    hk_curated = []
    for label, form, want in NEW_HK:
        on, ln = occ(hk_new, form), nlines(hk_new, form)
        on_code = any(hk_kinds[i] == "code" and form in hk_lines[i - 1]
                      for i in range(1, len(hk_lines)))
        ok = on == want and ln == want and on_code and buildable(form, label)
        say("{}  want {} | occ {} | lines {} | on a code line {}  [{}]".format(
            "PROVEN" if ok else "FAIL", want, on, ln, on_code, label))
        if ("needH", label) in used:
            fail("a duplicate label: {}".format(label))
        elif ok:
            hk_curated.append({"kind": "needH", "label": label, "form": form,
                               "lo": 0, "ln": ln, "oo": 0, "on": on, "cls": "new"})
            used.add(("needH", label))
        else:
            fail("a curated hook pin is not occ == lines == expected on a code "
                 "line: [{}]".format(label))
    hk_forms = [d["form"] for d in hk_curated]
    hk_code = sorted(i for i, k in hk_kinds.items() if k == "code")
    hk_remainder = []
    for ln in hk_code:
        line = hk_lines[ln - 1]
        if any(f in line for f in hk_forms):
            continue
        form = line.strip()
        _lo, ln2, _oo, on = counts("", hk_new, form)
        if not buildable(form, "x"):
            fail("a hook code line no curated form reaches is not buildable as "
                 "its own pin: L{} {!r}".format(ln, form))
            continue
        label = "the r421 hook surface-census remainder (hook line {})".format(ln)
        hk_remainder.append({"kind": "needH", "label": label, "form": form,
                             "lo": 0, "ln": ln2, "oo": 0, "on": on, "cls": "remainder"})
        hk_forms.append(form)
    hk_covered = sum(1 for ln in hk_code
                     if any(f in hk_lines[ln - 1] for f in hk_forms[:len(hk_curated)]))
    say("{} code lines: {} under a curated form + {} under the mechanical "
        "remainder; {} comment / docstring lines unpinned (the md5 byte law "
        "owns prose)".format(hk_tally.get("code", 0), hk_covered, len(hk_remainder),
                             hk_tally.get("comment", 0) + hk_tally.get("docstring", 0)))

    # ---- 6. the platform: the ENTRY CENSUS + the installer route contract
    say()
    say("== the platform: the _WHEEL_HOOKS ENTRY CENSUS (read off the AST) + the "
        "installer route contract ==")
    ent_old, ent_new = wheel_hook_entries(pf_old), wheel_hook_entries(pf_new)
    if ([t[:3] for t in ent_new[:-1]] != [t[:3] for t in ent_old]
            or ent_new[-1][:2] != R421_ENTRY):
        fail("the _WHEEL_HOOKS table is not 'the carried entries + the r421 entry "
             "appended last'")
    if (len({t[0] for t in ent_new}) != len(ent_new)
            or len({t[1] for t in ent_new}) != len(ent_new)):
        fail("the _WHEEL_HOOKS table does not carry unique modules / patches")
    pf_kinds = line_kinds(pf_new)
    pf_pins = []
    for i, (mod, patch, seg, _ln) in enumerate(ent_new, 1):
        lo, ln, oo, on = counts(pf_old, pf_new, seg)
        is_new = (mod, patch) == R421_ENTRY
        ok = (lo == oo and ln == on and buildable(seg, "x")
              and ((lo, ln) == (0, 1) if is_new else (lo, ln) == (1, 1)))
        label = "the _WHEEL_HOOKS entry {}/{}: {} <- patches.{}{}".format(
            i, len(ent_new), mod, patch, " (NEW at r421)" if is_new else "")
        say("{}  want {} | occ {}/{} | lines {}/{}  [{}]".format(
            "PROVEN" if ok and label not in used else "FAIL", 1 if is_new else "1->1",
            on, oo, ln, lo, label))
        if ("needP", label) in used:
            fail("a duplicate label: {}".format(label))
        elif ok:
            pf_pins.append({"kind": "needP", "label": label, "form": seg,
                            "lo": lo, "ln": ln, "oo": oo, "on": on,
                            "cls": "new" if is_new else "carried"})
            used.add(("needP", label))
        else:
            fail("a _WHEEL_HOOKS entry pin does not hold: [{}]".format(label))
    for label, form in ROUTE_PF:
        lo, ln, oo, on = counts(pf_old, pf_new, form)
        ok = lo == ln == oo == on == 1 and buildable(form, label)
        say("{}  want 1 | occ {}/{} | lines {}/{}  [{}]".format(
            "PROVEN" if ok and label not in used else "FAIL", on, oo, ln, lo, label))
        if ("needP", label) in used:
            fail("a duplicate label: {}".format(label))
        elif ok:
            pf_pins.append({"kind": "needP", "label": label, "form": form,
                            "lo": lo, "ln": ln, "oo": oo, "on": on, "cls": "carried"})
            used.add(("needP", label))
        else:
            fail("an installer route pin is not carried old == new == 1: "
                 "[{}]".format(label))
    pf_hunks = git_diff(OLD_SHA, NEW_SHA, PLATFORM)
    pf_removed, pf_added = reconstruct(pf_old, pf_hunks, pf_new, PLATFORM)
    pf_tally = {}
    for ln, _line in pf_added:
        pf_tally[pf_kinds[ln]] = pf_tally.get(pf_kinds[ln], 0) + 1
    pf_ns = numstat(OLD_SHA, NEW_SHA, PLATFORM)
    say("diff: hunks {}; +{} / -{} lines (added by kind: {}); git numstat "
        "+{} / -{}".format(len(pf_hunks), len(pf_added), len(pf_removed), " ".join(
            "{} {}".format(k, pf_tally[k]) for k in KIND_ORDER if k in pf_tally),
            pf_ns[0], pf_ns[1]))
    if (pf_removed or pf_ns != (5, 0) or len(pf_added) != 5
            or pf_tally.get("code") != 1 or pf_tally.get("comment") != 4):
        fail("the platform diff is not exactly '4 comment lines + the r421 entry'")
    if not any(ent_new[-1][2] in line for ln, line in pf_added if pf_kinds[ln] == "code"):
        fail("the one added platform code line is not the r421 _WHEEL_HOOKS entry")

    # ---- 6b. the cross-file wiring laws
    say()
    say("== the cross-file wiring laws (adapter <-> hook <-> platform) ==")
    ad_tree = ast.parse(ad_new)
    ad_attr = str_assign(ad_tree, "_ARC_WORKER_CONFIG_ATTR")
    hk_attr = str_assign(hk_tree, "WORKER_CONFIG_ATTR")
    hk_doc = ast.get_docstring(hk_tree) or ""
    m = re.search(r"Exec-hook target: ``([^`]+)``", hk_doc)
    mod, patch, _seg, _ln = ent_new[-1]
    wiring = (
        ("the adapter's handoff attribute literal == the hook's",
         ad_attr is not None and ad_attr == hk_attr),
        ("the hook's handoff literal is the banked r421 literal",
         hk_attr == "arc_worker_kv_cache_config"),
        ("the platform entry's patch name == the hook file stem",
         patch == os.path.basename(HOOK)[:-3]),
        ("the platform entry's module == the hook docstring's exec-hook target",
         m is not None and m.group(1) == mod),
        ("the hook binds _install at module scope (the name both platform "
         "routes call)", "_install" in top_level_names(hk_tree)),
        ("the hook is a top-level patch (no dot) -- the import_module route",
         "." not in patch and PATCH + patch + ".py" == HOOK),
        ("the adapter's fail-loud text cites the hook module",
         "patches/" + patch + ".py" in ad_new),
        ("the adapter reads the attribute by its constant (getattr)",
         any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
             and n.func.id == "getattr" and len(n.args) == 3
             and isinstance(n.args[1], ast.Name) and n.args[1].id == "_ARC_WORKER_CONFIG_ATTR"
             and isinstance(n.args[2], ast.Constant) and n.args[2].value is None
             for n in ast.walk(ad_tree))),
    )
    for label, ok in wiring:
        say("{}  {}".format("OK  " if ok else "FAIL", label))
        if not ok:
            fail("a cross-file wiring law broke: {}".format(label))

    # ---- 7. the classes in block order + the stale-image refusal
    gone_carried = []
    for e in by_kind["GONEA"]:
        form, label = e[3], e[4]
        lo, ln, oo, on = counts(ad_old, ad_new, form)
        if (lo, ln, oo, on) != (0, 0, 0, 0):
            fail("an r419 GONEA form is back in the adapter bytes: {!r} [{}]".format(
                form, label))
        gone_carried.append({"kind": "GONEA", "label": label, "form": form,
                             "lo": 0, "ln": 0, "oo": 0, "on": 0, "cls": "carried-gone"})
    needA_all = ([cls[e[4]] for e in by_kind["needA"]
                  if cls[e[4]]["cls"] in ("carried", "moved")]
                 + new_curated + remainder)
    all_pins = {
        "needA": needA_all,
        "GONEA": gone_carried + gone_new_pins,
        "needH": hk_curated + hk_remainder,
        "needP": pf_pins,
        "needD": ds_pins["needD"],
        "GONED": ds_pins["GONED"],
        "needS": ds_pins["needS"],
        "GONES": ds_pins["GONES"],
    }
    labels_all = [(k, d["label"]) for k in ORDER for d in all_pins[k]]
    if len(set(labels_all)) != len(labels_all):
        fail("the emitted set carries duplicate labels (the bash <-> python join key)")
    say()
    say("== the stale-image refusal, MECHANICAL (the bash reader: matching lines) ==")
    for era, _sha in ERAS:
        missing = wrong = stale = 0
        wrongs = []
        for kind in ORDER:
            text = files[KIND_FILE[kind]][era]
            for d in all_pins[kind]:
                hit = 0 if text is None else nlines(text, d["form"])
                if kind in GONE_KINDS:
                    stale += 1 if hit else 0
                elif hit == 0:
                    missing += 1
                elif hit != d["ln"]:
                    wrong += 1
                    wrongs.append("{} {} (base {}, new {}) [{}]".format(
                        kind, repr(d["form"])[:70], hit, d["ln"], d["label"]))
        say("{:<5} missing {:>3}  wrong-count {:>2}  stale-present {:>2}  -> {}".format(
            era, missing, wrong, stale,
            "REFUSED" if (missing or wrong or stale) else "passes (0/0)"))
        for w in wrongs:
            report.append("    " + w)
        if era == NEW:
            if missing or wrong or stale:
                fail("the new generation does not read 0 missing / 0 stale")
        elif not both_sides(missing, stale):
            fail("the {} era is not refused on BOTH sides (missing {}, stale "
                 "{}) -- a one-sided refusal is a defect".format(era, missing, stale))

    # ---- 8. the emission: the COMPLETE needle block + the python list blocks
    def bl(d):
        return bash_line(d["kind"], None if d["kind"] in GONE_KINDS else d["ln"],
                         d["form"], d["label"])

    delta_ad = [
        "# ---- the r421 delta (the r422 derivation output, the r397 law: derived,",
        "# never asserted -- the r419 block RE-DERIVED against the actual fad813da",
        "# bytes; THE TWO-READER LAW, new at r422: the ship's grep -cF counts",
        "# MATCHING LINES and the in-image assert's str.count counts OCCURRENCES,",
        "# so the derivation marries the two per pin -- the carried lines keep",
        "# their r419 bytes, a count-moved line carries its derived count, the",
        "# retired line is refused below): the scheduler-role walk reads the",
        "# worker-config handoff + the fail-loud gate + the walk-source INFO line",
    ] + [bl(d) for d in new_curated]
    if remainder:
        delta_ad += [
            "# the r421 coverage remainder (added code lines no curated form",
            "# reaches -- the stripped line itself, its count derived)",
        ] + [bl(d) for d in remainder]
    delta_gone = [
        "# the p74s-era refusal (NEW at r422, the r422 derivation output): the",
        "# form the INSTALLED p74s adapter carries and fad813da retires -- the",
        "# walk over the FLATTENED scheduler config (the r420 wrong-slot-plan",
        "# defect); a p74s image fails here, stale-present",
    ] + [bl(d) for d in gone_new_pins]
    hk_hdr = [
        "# the r421 wheel-hook needle block (NEW at r422 -- the r422 derivation",
        "# output, the r397 law: derived, never asserted): the hook file is",
        "# absent from every earlier generation; the curated contract + the",
        "# surface-census remainder over EVERY code line of the new file;",
        "# byte-identical to the build tool's block, the tool-pair consistency law",
    ]
    pf_hdr = [
        "# the r421 platform needle block (NEW at r422 -- the r422 derivation",
        "# output): the _WHEEL_HOOKS ENTRY CENSUS read off the AST (the carried",
        "# entries + the r421 entry) + the installer route contract both install",
        "# routes travel; byte-identical to the build tool's block",
    ]
    last_need_a = max(i for i, e in enumerate(entries) if e[0] == "pin" and e[1] == "needA")
    last_gone_a = max(i for i, e in enumerate(entries) if e[0] == "pin" and e[1] == "GONEA")
    out = []
    for i, e in enumerate(entries):
        if e[0] == "pin":
            _p, kind, n, form, label, raw = e
            if kind == "needA":
                if cls[label]["cls"] == "gone":
                    continue
                if cls[label]["cls"] == "moved":
                    raw = bl(cls[label])
            out.append(raw)
            if i == last_need_a:
                out += delta_ad
            if i == last_gone_a:
                out += delta_gone
        elif e[5] == ERA_NOTE_OLD:
            out += list(ERA_NOTE_NEW)
        else:
            out.append(e[5])
    if sum(1 for ln in out if ln == ERA_NOTE_OLD) != 0:
        fail("the era note was not replaced")
    while out and out[-1] == "":
        out.pop()
    out += [""] + hk_hdr + [bl(d) for d in all_pins["needH"]]
    out += [""] + pf_hdr + [bl(d) for d in all_pins["needP"]]
    emitted = "\n".join(out) + "\n"
    if "\r" in emitted or not emitted.endswith("\n"):
        fail("the emitted block carries a CR byte or no final newline")

    # the emit round-trip: every emitted needle line reads back as its pin; the
    # word law holds for the carried raw lines too
    parsed = parse_pin_block(out + ['echo "R419_PIN_KIT_OK (sentinel"'], ORDER)
    n_out = 0
    for e in parsed:
        if e[0] != "pin":
            continue
        n_out += 1
        _p, kind, n, form, label, raw = e
        d = next((x for x in all_pins[kind] if x["label"] == label), None)
        try:
            word_law(kind, form, label)
        except AssertionError as exc:
            fail(str(exc))
            continue
        if d is None or d["form"] != form or n != (None if kind in GONE_KINDS else d["ln"]):
            fail("an emitted line is not its derived pin: {} {!r} [{}]".format(
                kind, form, label))
            continue
        text = files[KIND_FILE[kind]][NEW]
        hit = nlines(text, form)
        if hit != (0 if kind in GONE_KINDS else n):
            fail("the emitted count is not the bash reader's on the new bytes: "
                 "[{}]".format(label))
    if n_out != len(labels_all):
        fail("the emitted block holds {} pins, the classes {}".format(n_out, len(labels_all)))

    # the python list blocks: the adapter's edited IN PLACE (the carried rows
    # keep their r419 bytes, a count-moved row's count digit is edited, a
    # retired row drops, the r421 rows append); the detector's and the
    # shadow's are the r419 assert's own bytes
    def edited(block, kind):
        rows = []
        for line in block.split("\n")[1:]:
            st = line.strip()
            if st in ("]", ""):
                continue
            row = ast.literal_eval(st.rstrip(","))
            d = cls.get(row[0])
            if d is not None and d["cls"] == "gone":
                continue
            if kind == "needA":
                mm = re.search(r", (\d+)\),\s*$", line)
                assert mm and int(mm.group(1)) == d["oo"], line
                if d["on"] != d["oo"]:
                    line = re_count(line, d["on"])
            rows.append(line)
        rows += ["    (" + ", ".join(repr(x) for x in (
            (p["label"], p["form"]) if kind in GONE_KINDS
            else (p["label"], p["form"], p["on"]))) + "),"
                 for p in all_pins[kind] if p["cls"] not in ("carried", "carried-gone", "moved")]
        return PY_HEAD[kind] + " = [\n" + "\n".join(rows) + "\n]\n"

    py_out = {"needA": edited(blocks19["needA"], "needA"),
              "GONEA": edited(blocks19["GONEA"], "GONEA"),
              "needH": py_block("FORMS_HK", [(d["label"], d["form"], d["on"])
                                             for d in all_pins["needH"]]),
              "needP": py_block("FORMS_PF", [(d["label"], d["form"], d["on"])
                                             for d in all_pins["needP"]])}
    for kind in ("needD", "GONED", "needS", "GONES"):
        py_out[kind] = blocks19[kind]
    say()
    say("== the emit gates: bash (matching lines) vs python (occurrences), by label ==")
    for kind in ORDER:
        rows = rows_of(py_out[kind])
        py = {r[0]: tuple(r[1:]) for r in rows}
        want = {d["label"]: ((d["form"],) if kind in GONE_KINDS else (d["form"], d["on"]))
                for d in all_pins[kind]}
        text = files[KIND_FILE[kind]][NEW]
        bash_n = dict((d["label"], d["ln"]) for d in all_pins[kind])
        read = all((occ(text, r[1]) == 0 if kind in GONE_KINDS else occ(text, r[1]) == r[2])
                   and nlines(text, r[1]) == (0 if kind in GONE_KINDS else bash_n[r[0]])
                   for r in rows)
        ok = py == want and read and len(rows) == len(all_pins[kind])
        say("{}  {:<5} {:<14} {:>3} rows; bash count == matching lines, python count "
            "== occurrences on the new bytes".format("OK  " if ok else "FAIL", kind,
                                                     PY_HEAD[kind], len(rows)))
        if not ok:
            fail("the {} class disagrees between the two readers".format(kind))
    moved_rows = sum(1 for d in needA_all if d["cls"] == "moved")
    say("the FORMS_AD block: {} r419 rows keep their bytes, {} count digits edited in "
        "place, {} retired, {} rows appended".format(
            len(carried), moved_rows, len(gone_cls), len(new_curated) + len(remainder)))

    # ---- 9. the outputs (a failing run writes none of them)
    counts = {kind: len(all_pins[kind]) for kind in ORDER}
    tot = sum(counts[k] for k in ORDER if k not in GONE_KINDS)
    tot_gone = sum(counts[k] for k in GONE_KINDS)
    echo = (
        'echo "R422_PIN_KIT_OK (pinned kit carries the CONVERGED set: the r419 block '
        "re-derived against the actual fad813da bytes + the r421 fix -- {tot} forms at "
        "expected counts [adapter {a}: {c} carried + {mv} count-moved + {nc} NEW r421 + "
        "{rm} coverage-remainder; hook {h}: {hc} curated + {hr} surface-remainder; "
        "platform {p}: {pe} _WHEEL_HOOKS entries incl. the r421 entry + {pr} installer "
        "route forms; detector {d}; shadow {s}], the {g} stale forms GONE [adapter {ga}: "
        '{gac} r419-era + {gn} retired at r421; detector {gd}; shadow {gs}])"'
    ).format(tot=tot, a=counts["needA"],
             c=len(carried), mv=moved_rows, nc=len(new_curated), rm=len(remainder),
             h=counts["needH"], hc=len(hk_curated), hr=len(hk_remainder),
             p=counts["needP"], pe=len(ent_new), pr=len(ROUTE_PF),
             d=counts["needD"], s=counts["needS"], g=tot_gone, ga=counts["GONEA"],
             gac=len(gone_carried), gn=len(gone_new_pins), gd=counts["GONED"],
             gs=counts["GONES"]) + "\n"
    if echo.count('"') != 2 or not echo.strip().isascii() or "$" in echo or "`" in echo:
        fail("the PIN_KIT_OK echo line is not a plain double-quoted bash word")

    def write(name, text):
        with open(os.path.join(D, name), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)

    if fails:
        write("derivation_report.txt", "\n".join(report) + "\n")
        print("R422_DERIVE_FAIL n={}".format(len(fails)))
        return 1
    census = {
        "derivation": "r422",
        "verdict": "R422_DERIVE_OK",
        "base": {"era": BASE, "sha": OLD_SHA, "md5": BASE_MD5},
        "new": {"era": NEW, "sha": NEW_SHA, "md5": NEW_MD5},
        "template": {"sha": TPL_SHA, "ship": R419_SHIP_REL, "build": R419_BUILD_REL},
        "input_pins": n_in,
        "adapter": {"hunks": len(hunks), "added": len(added), "removed": len(removed),
                    "added_by_kind": {k: tally[("added", k)] for k in KIND_ORDER
                                      if ("added", k) in tally},
                    "removed_by_kind": {k: tally[("removed", k)] for k in KIND_ORDER
                                        if ("removed", k) in tally},
                    "carried": len(carried), "moved": moved_rows,
                    "gone": len(gone_cls), "new": len(new_curated),
                    "remainder": len(remainder)},
        "hook": {"lines": hk_new.count("\n"), "code_lines": hk_tally.get("code", 0),
                 "curated": len(hk_curated), "remainder": len(hk_remainder)},
        "platform": {"entries": len(ent_new), "route_forms": len(ROUTE_PF)},
        "counts": counts,
        "pins": [dict(d, order=i) for kind in ORDER for i, d in enumerate(all_pins[kind])],
    }
    write(OUT_BASH, emitted)
    write(OUT_ECHO, echo)
    for kind in ORDER:
        write(PY_OUT[kind] + ".txt", py_out[kind])
    write("census.json", json.dumps(census, indent=1, ensure_ascii=True) + "\n")
    write("derivation_report.txt", "\n".join(report) + "\n")
    print("R422_DERIVE_OK (the p74t needle set derived: {} forms at expected counts "
          "[adapter {}: {} carried + {} count-moved + {} NEW r421 + {} coverage-remainder; "
          "hook {}: {} curated + {} surface-remainder; platform {}: {} _WHEEL_HOOKS entries "
          "incl. the r421 entry + {} installer route forms; detector {}; shadow {}], the "
          "{} stale forms GONE [adapter {}: {} r419-era + {} retired at r421; detector {}; "
          "shadow {}]; the r419 {} input pins re-proven on the p74s bytes; outputs in "
          "r422derive/)".format(tot, counts["needA"], len(carried), moved_rows,
                                len(new_curated), len(remainder), counts["needH"],
                                len(hk_curated), len(hk_remainder), counts["needP"],
                                len(ent_new), len(ROUTE_PF), counts["needD"],
                                counts["needS"], tot_gone, counts["GONEA"],
                                len(gone_carried), len(gone_new_pins), counts["GONED"],
                                counts["GONES"], n_in))
    return 0



def selftest():
    """the positive controls: every class and every gate FIRED on a
    deliberately broken input, the clean pair held silent"""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", newline="\n")
    results = []

    def arm(name, ok, note=""):
        results.append(bool(ok))
        print("{}  {}{}".format("OK  " if ok else "FAIL", name,
                                " -- " + note if note else ""))

    def refuses(fn):
        """True when fn() raises AssertionError (the gate refused)"""
        try:
            fn()
        except AssertionError:
            return True
        return False

    def bad_line(form):
        return lambda: bash_line("needA", 1, form, "label")

    ad_old = git_blob(OLD_SHA, ADAPTER)
    ad_new = git_blob(NEW_SHA, ADAPTER)
    pins = [e for e in parse_pin_block(git_blob(TPL_SHA, R419_SHIP_REL).split("\n"))
            if e[0] == "pin" and e[1] == "needA"]
    cls, carried, moved, gone, problems = classify(ad_old, ad_new, pins)
    arm("the clean pair classifies with no problem",
        not problems and len(carried) + len(moved) + len(gone) == len(pins),
        "{} pins: carried {} / moved {} / gone {}".format(
            len(pins), len(carried), len(moved), len(gone)))
    _p, _kind, n, form, lab, _raw = pins[0]
    line = next(x for x in ad_new.split("\n") if x.strip() == form)
    pad = " " * (len(line) - len(line.lstrip()))

    c2 = classify(ad_old, ad_new.replace(line + "\n", line + "\n" + line + "\n", 1), pins)
    d2 = c2[0][lab]
    built = bash_line("needA", d2["ln"], form, lab)
    arm("COUNT-MOVED fires on a duplicated pinned line (the clean pair: not moved)",
        d2["cls"] == "moved" and d2["ln"] == n + 1 and not c2[4]
        and shlex.split(built) == ["needA", str(n + 1), form, lab]
        and cls[lab]["cls"] == "carried", built)

    c3 = classify(ad_old, ad_new.replace(line + "\n", pad + "# retired by the selftest\n", 1),
                  pins)
    d3 = c3[0][lab]
    arm("STALE->GONE fires on a retired pinned line",
        d3["cls"] == "gone" and d3["ln"] == 0 and len(c3[3]) == 1 and not c3[4])

    c4 = classify(ad_old.replace(line + "\n", "", 1), ad_new, pins)
    arm("a pin that does not hold on the base bytes is UNCLASSIFIED + a problem",
        c4[0][lab]["cls"] == "UNCLASSIFIED" and len(c4[4]) == 1)

    hunks = git_diff(OLD_SHA, NEW_SHA, ADAPTER)
    arm("the hunk reconstruction accepts the clean triple",
        len(reconstruct(ad_old, hunks, ad_new, ADAPTER)[1]) > 0)
    arm("the hunk reconstruction refuses a doctored NEW", refuses(
        lambda: reconstruct(ad_old, hunks, ad_new.replace("arc r421", "arc r42X", 1),
                            ADAPTER)))
    bad = copy.deepcopy(hunks)
    next(h for h in bad if h["removed"])["removed"][0] += " "
    arm("the hunk reconstruction refuses a doctored removed line", refuses(
        lambda: reconstruct(ad_old, bad, ad_new, ADAPTER)))
    bad = copy.deepcopy(hunks)
    bad[0]["added"][0] += " "
    arm("the hunk reconstruction refuses a doctored added line", refuses(
        lambda: reconstruct(ad_old, bad, ad_new, ADAPTER)))

    arm("the two readers diverge on a doubled occurrence",
        nlines("a b a\n", "a") == 1 and occ("a b a\n", "a") == 2)
    arm("the word law refuses a dollar, a backtick, a newline, a non-ASCII byte",
        all(refuses(bad_line(f)) for f in ("a$b", "a`b", "a\nb", "caf" + chr(233))))
    good = bash_line("needA", 3, 'a "b" \\c', 'l "x"')
    arm("a double quote and a backslash round-trip through the ship's quoting",
        check_line(good, "needA", 3, 'a "b" \\c', 'l "x"') and "\\\\" in good, good)
    gone_line = bash_line("GONEA", None, "the form", "the label")
    arm("a GONE line carries no count and reads back as (kind, form, label)",
        gone_line == 'GONEA "the form" "the label"'
        and shlex.split(gone_line) == ["GONEA", "the form", "the label"], gone_line)
    re_read = parse_pin_block(
        [ANCHOR_FIRST, 'needH 5 "return" "l"', 'echo "R419_PIN_KIT_OK (x"'], ORDER)
    arm("the emitted block re-reads through the r419 parser (its kinds passed in)",
        len(re_read) == 2 and re_read[1][:5] == ("pin", "needH", 5, "return", "l"))

    arm("the refusal law is two-sided (a one-sided refusal is a defect)",
        both_sides(66, 1) and not both_sides(66, 0) and not both_sides(0, 1))
    arm("the GONE proof wants the form REALLY present before and zero after",
        vanished(1, 0, 1, 0) and not vanished(1, 0, 0, 0)
        and not vanished(0, 0, 0, 0) and not vanished(1, 1, 1, 1))
    row = '    ("the label", "the form", 1),'
    arm("a python row's count edits in place (the other bytes untouched)",
        re_count(row, 7) == '    ("the label", "the form", 7),'
        and ast.literal_eval(re_count(row, 7).strip().rstrip(","))
        == ("the label", "the form", 7)
        and refuses(lambda: re_count('    ("the label", "the form"),', 7)))
    arm("the join key is the (class, label) pair",
        len({("needD", "x"), ("needS", "x")}) == 2
        and len({("needA", "x"), ("needA", "x")}) == 1)
    if all(results):
        print("R422_DERIVE_SELFTEST_OK n={}".format(len(results)))
        return 0
    print("R422_DERIVE_SELFTEST_FAIL n={} of {}".format(
        results.count(False), len(results)))
    return 1


if __name__ == "__main__":
    sys.exit(main())
