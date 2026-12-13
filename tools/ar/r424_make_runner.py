#!/usr/bin/env python3
"""r424_make_runner.py -- derive the r424 cell-C leg's tool set.

THE LEG (r424): the qwen4 lane at the cell-A posture, cell C = the LMCache
churn cell, on the image vllm-arc:v0.30.0-b70-p74t. The r423 verdict left
exactly ONE unproven link between a byte-true transfer stack and a
degenerate loaded output: the OBJECT-IDENTITY ROUND TRIP ACROSS THE
EXTERNAL STORE -- is the content the lookup client hands back at load
time the content the store was given at store time? Every r420/r423
seam proof compares a seam against its OWN sides; none compares the two
ends of the store against each other.

THE r409b DERIVATION LAW (never a re-implementation, never a hand edit):

  - tools/ar/r424_overlays/r424_rt_probe_det.py derives from the
    committed r420 probe overlay (md5-gated source): ONE count-asserted
    insertion at the fm print seat (the _rt_capture call, inside the
    arm that printed an fm2/fm3 line) + the APPENDED round-trip registry
    block. A pure insertion: the unified diff carries zero minus lines.
    The detector prefix law holds by construction (the committed r418
    detector bytes, one blank line, then the capture block) and the r420
    proof is additive-inert to the [r424rt] lines (it reads the exec'd
    overlay's stdout only through prefix-filtered picks -- so the
    appended block PRINTS NOTHING at module level: its P2a seat check
    fullmatches that stdout against the single [fmwrap] line).
  - tools/ar/r424_lmc_cellc_p74t.sh derives from the BANKED r423 as-run
    (md5-gated; the tracked r423 runner is its byte-identical twin): six
    count-asserted id swaps, then the count-asserted anchor/block/line
    edits -- the overlay + rt-proof vehicles and their pins, the rt
    registry's offline proof preflight, the CELL C comment, the
    round-trip census + its three gates (count / content identity /
    lineage), the armed-window function (the arm signal + the per-worker
    store-line count at both bounds) + its two calls inside the carried
    churn cell, the repetition guard (the cell's
    own classifier edited INSIDE its unique region, the second
    classifier copy [PYMIX, a never-called sibling] proven byte-identical,
    plus an independent reader over the raw pass files -- the two-reader
    law), the MTP discriminator behind the guard, the ledger's round_trip
    verdict, the record/verdict/BEGIN/NEXT lines. The churn cell recipe,
    the r421 walk gates, the FM census under the corrected law and every
    r394i capture point are carried VERBATIM.
  - tools/ar/r424_ship_cellc.sh derives from the tracked r423 ship tool
    (md5-gated): a new header, the id swaps (the pgrep BRACKET class
    first -- the r423 lesson), the rt proof added to the committed-clean
    set, the scp set and the md5 verify, the banner and the tail. The
    runner md5 pin is computed from the EMITTED runner bytes.
  The derivation diffs ship beside the outputs in tools/ar/r424_overlays/.

THE IN-MEMORY GATES (the r422 law: refuse before the first file is
written): every source md5-gated, every edit count-asserted, the census
pinning every stale-id needle to zero and every gate marker to its
designed count, the emitted overlay COMPILED, the emitted runner and
ship tool PARSED (bash -n over the exact bytes through an ABSOLUTE bash
path -- the bare-bash law: on Windows the bare name reaches the WSL
shim), no continuation marker and no placeholder surviving.

RAW-STRING DISCIPLINE + THE UNWRAP: every bash block is a raw literal
that ends with a newline. An over-long emitted line is SPLIT: the
continuation line starts with the `+` marker and carries the boundary
space at its head (a token chain with no space -- the BEGIN line's knob
list -- splits after a delimiter instead); U() deletes exactly that
newline and the marker (a byte-exact join -- never at a backslash), and
main asserts no emitted line starts with `+`. The generator ships no
line over 118 columns. Every open(..., "w") is newline="\\n" (the p139
write-site law). Prints relative paths only (the identity-free law).

THE INDENTED-MARKER LAW (the r424 read-back, 2026-12-13): the first
lineage edit split its continuation lines as `  + ...` -- indented like
the lines they continue. U() joins only the column-0 marker, bash -n
PARSES the indented one (a `+ | sort ...` line is a pipeline whose first
command is named `+`), and the emitted-text gate looked for "\n+" only:
twelve markers survived into the emitted runner -- one breaking the
lineage boundary pipeline (the bound files would have been written
empty -> a false RTLINE FAIL). Two structural gates: U() refuses an
indented marker at the source, and plus_law() holds every indented `+`
line that survives in the emitted text to a python continuation the
SOURCE body or a classifier edit text already carries (never a new line).

THE REPETITION GUARD (REP_DEFS below, emitted into BOTH readers): the
r423 loaded output was uniform repetition -- coherent by the byte-class
bands (all-ASCII, zero non-ascii, zero distinct) and MTP-class RECOVERED
at 0.98 because a draft trivially predicts a repeated token. Two
detectors: DOMINANCE (the longest same-character run, or the top 4-gram
share, whichever is larger) and the ZLIB RATIO (deflate size / raw
size). REPETITION iff dominance >= 0.25 or zlib < 0.10. Calibrated on
the 151 banked literal records of 23 legs (the probe / churn / mix pass
files): the degenerate r423 record reads 0.992 / 0.033; every other
non-empty record reads dominance <= 0.073 and zlib >= 0.171. KNOWN
LIMIT: a loop of period beyond ~10 words compresses less than the band
sees -- that class keeps its own check (the run-to-cap term of the
identity contract). tools/ar/r424_gate_selftest.py re-derives the
population through the EMITTED readers at every run.

THE ARMED WINDOW (why hit + offset is not enough -- and why a first-store
INDEX is not the lineage either): a hit proves the row is THIS PROCESS's
content -- a row another request stored through the SAME TP worker also
hits, at the same intra-block offset. The registry keeps the FIRST
store's index per content, so a request-independent row (a shared prompt
head: same token, same position, same K/V) keeps an OLDER first store
while the probe's own store also carried it -- a two-sided "first store
inside [lo, hi)" law reads that healthy row FOREIGN (population-
dependent: exact on this leg only because the probe's first token is
unique among its requests). The armed window is exact by construction,
no threshold: churn_cell creates a flag file in the container right
before pass 1 (rt_boundary lo) and removes it after (rt_boundary hi);
both bounds first DRAIN the off-thread lag path (a store queued by
earlier traffic and executed inside the window would join another
request's rows to the armed set);
a store that sees the flag prints p1=1 and joins every row it carries
to the armed set, every load line counts the hits an armed store
carried (p1n), and the R424_C_RTLINE gate holds p1 == hits (FOREIGN
iff nonp1 > 0). TWO READERS OF ONE WINDOW: both bounds also take the
per-worker store-line count in the serve log, and the reader holds the
armed store indices EQUAL to [lo, hi) -- a disagreement, an arm signal
that did not read, or a store sequence that is not the line ordinal is
UNREADABLE, never a verdict. The first-store bracket smin..smax stays
on the load line as a RECORD (rt_lineage, in markers.txt).

usage: python tools/ar/r424_make_runner.py  -> prints R424_RUNNER_OK
"""

import ast
import difflib
import hashlib
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# THE RUNNER SOURCE: the banked r423 as-run (the tracked r423 runner is
# proven its byte-identical twin -- the source read through two readers)
SRC_REL = "results/2026-12-13-p77-r423-lmc-cellc/as_run_tools/r423_lmc_cellc_p74t.sh"
SRC = ROOT / SRC_REL
SRC_TWIN_REL = "tools/ar/r423_lmc_cellc_p74t.sh"
SRC_MD5 = "5613384de7cdbcaa99f8ff55b9a045b2"
SHIP_SRC_REL = "tools/ar/r423_ship_cellc.sh"
SHIP_SRC = ROOT / SHIP_SRC_REL
SHIP_SRC_MD5 = "29a8007629311e5655e3a27ee3739072"
# THE OVERLAY SOURCE: the committed r420 vehicle (detector + capture block)
OV_SRC_REL = "tools/ar/r420_overlays/r420_probe_det.py"
OV_SRC_MD5 = "e249f56e1db9ce48e5cafa6ac78c93c6"
DET_REL = "vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py"
RTP_REL = "tools/ar/r424_rtproof.py"
RTP_MD5 = "069a8539e39e6b353e17b43b3386c3db"
OV_OUT_REL = "tools/ar/r424_overlays/r424_rt_probe_det.py"
OV_OUT = ROOT / OV_OUT_REL
OV_DIFF_REL = "tools/ar/r424_overlays/DERIVATION-r424_rt_probe_det.py.diff"
OV_DIFF = ROOT / OV_DIFF_REL
OUT_REL = "tools/ar/r424_lmc_cellc_p74t.sh"
OUT = ROOT / OUT_REL
DIFF_REL = "tools/ar/r424_overlays/DERIVATION-r424_lmc_cellc_p74t.sh.diff"
DIFF = ROOT / DIFF_REL
SHIP_OUT_REL = "tools/ar/r424_ship_cellc.sh"
SHIP_OUT = ROOT / SHIP_OUT_REL
SHIP_DIFF_REL = "tools/ar/r424_overlays/DERIVATION-r424_ship_cellc.sh.diff"
SHIP_DIFF = ROOT / SHIP_DIFF_REL
BANK_KIT_REL = "results/2026-12-12-p77-r422-p74t-build/p74tctx_r422_installed_kit.md5"
BANK_KIT = ROOT / BANK_KIT_REL
BANK_BUILD_REL = "results/2026-12-12-p77-r422-p74t-build/p74t_r422_build.log"
BANK_BUILD = ROOT / BANK_BUILD_REL
BUILT_BY = "r422"
FAIL = "R424_DERIVE_FAIL"
OK = "R424_RUNNER_OK"

# the p74t pins (the r397 three-reader law: bank == tree == constant)
PIN_P74T = "fad813dae7e9aa82b0123c46dc614f4a6b6a99f3"
PIN_P74S = "0646e7066dceae57a1454660de5d1b714f6371eb"
PIN_P74R = "166e69b8f10557c14e3796fff67d6f8352dff0e8"
PIN_P74Q = "5b724a4fdef693300955621df4530ac93311d148"
PIN_P74P = "c95a9744eddb61184c7d3530bd8e1e24491ee8a5"
KIT_MD5_R421 = "49f4d10b7920539151493044fbaab328"
HOOK_MD5_R421 = "83b4baa183958a4e44618fa0e3c0a062"
PLAT_MD5_R421 = "6dc9ad4bab035cc5955ba2454011070e"
DET_MD5_R418 = "563832177444610436af5d15639ed46c"
XFER_MD5_R418 = "6c4dd9f4372b895a8bfa7811b3ab9619"
HMA_MD5 = "8348b5bbf3d1ea1d318594d2e7740ccf"
KIT_MD5_R420 = "1c4ae5e92f6179db074c93952d89a869"  # the STALE p74s adapter
R416_MD5 = "eb7a54157215e5c90bc9b72cd5237bbe"
PROOF_REL = "tools/ar/r420_probeproof_p74s.py"
PROOF_MD5 = "c79136a8be650be7059fea1a45be73da"
R416_REL = "tools/ar/r416_overlays/r416_probe_det.py"
SERVE_MD5 = "c02fa7a2ea0b999eb6c74b3316e53ecc"
SERVE_BAK_MD5 = "3039353f870d7912c489d1ee00357833"
# the names this leg introduces: ABSENT from both sources (the collision
# gate -- a name the source already uses would shadow a carried meaning)
NEW_NAMES = ("RTPROOF", "rt_lines", "rt_census", "rt_map", "REP_CLS", "REPG",
             "rep_guard", "RT_ALL", "rt_sum", "RTV=", "RTM=", "RTC=", "mzero",
             "off_miss", "[r424rt]", "RTLINE", "rt_lineage", "rt_boundary",
             "RTL=", "rt_line_lo", "smin", "smax",
             # the armed window (the second half): the arm flag path + the
             # arm-signal files + the reader's own terms
             "rt_p1.on", "rt_arm_", "RT_ARM", "p1n", "nonp1", "wbad")


def _die(msg):
    raise SystemExit(f"{FAIL}: {msg}")


def swap(text, old, new, expect):
    n = text.count(old)
    if n != expect:
        _die(f"swap {old[:60]!r} count={n} expect={expect}")
    return text.replace(old, new)


def _nearby(text, needle):
    """The source line sharing the longest common prefix with the needle's
    first line -- printed on a mismatch so every transcription slip is
    self-diagnosing (needle first line vs the real source bytes)."""
    first = needle.split("\n", 1)[0]
    best, n = "", -1
    for ln in text.split("\n"):
        k = 0
        for a, b in zip(ln, first):
            if a != b:
                break
            k += 1
        if k > n:
            best, n = ln, k
    return best


def replace_once(text, needle, repl, what):
    n = text.count(needle)
    if n != 1:
        raise SystemExit(
            f"{FAIL}: {what}: needle count={n} expect=1\n"
            f"    needle[0] = {needle.split(chr(10), 1)[0]!r}\n"
            f"    source   = {_nearby(text, needle)!r}")
    return text.replace(needle, repl)


def line_replace(text, prefix, new_line, what):
    lines = text.split("\n")
    hits = [i for i, ln in enumerate(lines) if ln.startswith(prefix)]
    if len(hits) != 1:
        _die(f"{what}: prefix hits={len(hits)} expect=1: {prefix!r}")
    lines[hits[0]] = new_line
    return "\n".join(lines)


def block_replace(text, start, end, new, what):
    """Replace the region from the START anchor through the END anchor,
    both INCLUSIVE (new re-emits the end line when it is to survive).
    start must occur exactly once in the text; end exactly once in the
    tail AFTER start (an earlier twin of the end line can never match)."""
    n = text.count(start)
    if n != 1:
        raise SystemExit(
            f"{FAIL}: {what}: start count={n} expect=1\n"
            f"    start[0]  = {start.split(chr(10), 1)[0]!r}\n"
            f"    source    = {_nearby(text, start)!r}")
    i = text.index(start)
    tail = text[i + len(start):]
    m = tail.count(end)
    if m != 1:
        _die(f"{what}: end count={m} expect=1 in the tail: {end[:70]!r}")
    j = tail.index(end)
    return text[:i] + new + tail[j + len(end):]


def edit_region(text, start, end, edits, what):
    """Apply replace_once edits INSIDE the region from the START anchor
    through the END anchor (both inclusive, each exactly once in the
    text). Every edit needle must occur exactly once INSIDE the region;
    a twin outside it (a sibling copy of the classifier that is never
    called) is deliberately left byte-identical -- the caller proves it."""
    n = text.count(start)
    if n != 1:
        _die(f"{what}: region start count={n} expect=1: {start[:60]!r}")
    i = text.index(start)
    tail = text[i + len(start):]
    m = tail.count(end)
    if m != 1:
        _die(f"{what}: region end count={m} expect=1 in the tail: {end[:60]!r}")
    cut = i + len(start) + tail.index(end) + len(end)
    region = text[i:cut]
    for needle, repl in edits:
        k = region.count(needle)
        if k != 1:
            raise SystemExit(
                f"{FAIL}: {what}: edit needle count={k} expect=1 in the region\n"
                f"    needle[0] = {needle.split(chr(10), 1)[0]!r}\n"
                f"    source   = {_nearby(region, needle)!r}")
        region = region.replace(needle, repl)
    return text[:i] + region + text[cut:]


def shell_fn(text, name):
    """The shell function from its `name() {` line through the closing
    brace at column 0 (inclusive) -- the byte-identity witness."""
    start = name + "() {"
    if text.count(start) != 1:
        _die(f"function {name} start count={text.count(start)} expect=1")
    i = text.index(start)
    j = text.index("\n}\n", i) + 3
    return text[i:j]


def U(block):
    """Unwrap: a line that starts with the `+` marker continues the line
    above -- exactly the newline + the marker deleted, the join
    byte-exact (the author splits at a space or a token boundary and
    carries the space on the continuation line). THE INDENTED-MARKER LAW:
    a marker behind whitespace is refused -- it would survive verbatim
    (this join reads the column-0 form only) and bash -n parses it."""
    out = []
    for ln in block.split("\n"):
        if ln[:1] in " \t" and ln.lstrip().startswith("+"):
            _die("an INDENTED + continuation marker (the join reads the column-0 "
                 f"form only): {ln[:60]!r}")
        if ln.startswith("+"):
            if not out or len(ln) < 2:
                _die("an empty or orphan + continuation")
            out[-1] = out[-1] + ln[1:]
        else:
            out.append(ln)
    return "\n".join(out)


IND_PLUS = re.compile(r"^[ \t]+\+.*$", re.M)


def plus_law(text, carried, edits):
    """THE INDENTED-MARKER LAW's emitted-text census (U() already refuses
    the marker at the source): an indented `+` line may survive in the
    emitted text ONLY as a python continuation the SOURCE body already
    carries or one a (needle, replacement) edit's replacement text
    carries -- never as a new line. -> the stray lines, sorted (empty =
    the law holds)."""
    allowed = Counter(IND_PLUS.findall(carried))
    for _, new in edits:
        allowed.update(IND_PLUS.findall(new))
    stray = Counter(IND_PLUS.findall(text)) - allowed
    return sorted(stray.elements())


def fill(text, mapping, used):
    """Resolve every @@NAME@@ placeholder from the pin mapping; refuse a
    leftover token and (at the end of main) an unused key."""
    for key, val in mapping.items():
        tok = "@@" + key + "@@"
        if text.count(tok):
            used.add(key)
            text = text.replace(tok, val)
    if "@@" in text:
        _die("an unresolved @@PLACEHOLDER@@ survived a fill")
    return text


def census(text, pairs, report, what):
    bad = []
    for needle, expect in pairs:
        got = text.count(needle)
        report.append(f"    {needle[:56]!r:<60} got={got} expect={expect}")
        if got != expect:
            bad.append(f"    {needle[:56]!r:<60} got={got} expect={expect}")
    if bad:
        raise SystemExit(f"{FAIL}: {what} census mismatches:\n" + "\n".join(bad))


def _md5_file(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def _bash_exe():
    """The bash of the parse gate: an ABSOLUTE path, never the bare name
    (on Windows CreateProcess reaches System32's WSL shim before the
    PATH -- the bare-bash law), proven by its own --version; ARC_BASH
    may name one."""
    cands = [os.environ.get("ARC_BASH"), shutil.which("bash")]
    root = shutil.which("git")
    for _ in range(3):
        root = os.path.dirname(root) if root else None
        if root:
            cands.append(os.path.join(root, "usr", "bin", "bash.exe"))
    if os.environ.get("EXEPATH"):
        cands.append(os.path.join(os.environ["EXEPATH"], "usr", "bin", "bash.exe"))
    for cand in cands:
        if not cand or not os.path.isfile(cand):
            continue
        proc = subprocess.run([cand, "--version"], stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=60)
        if proc.returncode == 0 and b"GNU bash" in proc.stdout:
            return cand
    _die("the parse gate found no GNU bash (ARC_BASH may name one)")


def _parse_gate(tools):
    """THE PARSE GATE: each emitted tool PARSES -- bash -n over the exact
    bytes the next step writes (stdin, no file, nothing executed)."""
    exe = _bash_exe()
    for name, text in tools:
        proc = subprocess.run([exe, "--norc", "-n"], input=text.encode("utf-8"),
                              capture_output=True, timeout=120)
        if proc.returncode != 0:
            _die(f"the emitted {name} does not parse (bash -n rc={proc.returncode}): "
                 f"{proc.stderr.decode('utf-8', 'replace').strip()[:400]}")


def derive_pins(src, ssrc, report):
    """The r397 three-reader law: bank == tree == const for every kit md5;
    the build log's own manifest lines for the lineage; the source
    runner's pins present exactly once (the stale-image refusal arm
    stays non-vacuous); the vehicles' tree bytes == the pins the source
    runner carries + the rt proof's tree bytes == its pin; the banked
    r423 as-run == the tracked r423 runner (the derivation source read
    through two readers); the new names absent from both sources.
    Returns the build timestamp."""
    rows = {}
    for ln in BANK_KIT.read_text(encoding="utf-8").splitlines():
        md5, _, rel = ln.strip().partition("  ")
        if rel:
            rows[rel.strip()] = md5
    want = {
        "vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py": KIT_MD5_R421,
        "vllm_gaudi/xpu/patches/sched_kv_config_handoff.py": HOOK_MD5_R421,
        "vllm_gaudi/xpu/platform.py": PLAT_MD5_R421,
        DET_REL: DET_MD5_R418,
        "vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py": XFER_MD5_R418,
    }
    if set(rows) != set(want):
        _die(f"the bank kit file rows {sorted(rows)} != the expected set")
    for rel, const in want.items():
        bank = rows[rel]
        tree = _md5_file(ROOT / rel)
        if not (bank == tree == const):
            _die(f"pin drift {rel}: bank={bank} tree={tree} const={const}")
        report.append(f"    {rel:<58} bank==tree==const {const[:8]}")
    log = BANK_BUILD.read_text(encoding="utf-8", errors="replace")
    lineage = {
        "p74t_fork_sha": PIN_P74T,
        "p74t_built_by": BUILT_BY,
        "p74t_parent": "p74s_fork_sha=" + PIN_P74S,
        "p74t_grandparent": "p74r_fork_sha=" + PIN_P74R,
        "p74t_greatgrandparent": "p74q_fork_sha=" + PIN_P74Q,
        "p74t_greatgreatgrandparent": "p74p_fork_sha=" + PIN_P74P,
    }
    for key, const in lineage.items():
        hits = re.findall(r"(?m)^" + re.escape(key) + r"=(.*)$", log)
        if hits != [const]:
            _die(f"build log line {key}={const[:12]}...: hits={hits}")
        report.append(f"    {key:<58} build log == const {const[:8]}")
    built = re.findall(r"(?m)^p74t_built=(.*)$", log)
    if len(built) != 1 or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", built[0]):
        _die(f"build log p74t_built lines: {built}")
    if KIT_MD5_R420 == KIT_MD5_R421:
        _die("the stale p74s adapter md5 equals the r421 adapter md5")
    for needle in (
        "KIT_MD5=" + KIT_MD5_R421,
        "HOOK_MD5=" + HOOK_MD5_R421,
        "PLAT_MD5=" + PLAT_MD5_R421,
        "DET_MD5=" + DET_MD5_R418,
        "XFER_MD5=" + XFER_MD5_R418,
        "HMA_MD5=" + HMA_MD5,
        "OVERLAY_DET_MD5=" + OV_SRC_MD5,
        "R416_DET_MD5=" + R416_MD5,
        "PROOF_MD5=" + PROOF_MD5,
    ):
        if src.count(needle) != 1:
            _die(f"the source runner pin {needle[:24]}... count != 1")
    if src.count(KIT_MD5_R420):
        _die("the r423 source runner carries the stale p74s adapter pin")
    for rel, const in (
        (OV_SRC_REL, OV_SRC_MD5),
        (R416_REL, R416_MD5),
        (PROOF_REL, PROOF_MD5),
        (RTP_REL, RTP_MD5),
    ):
        if _md5_file(ROOT / rel) != const:
            _die(f"vehicle drift: {rel} != {const}")
        report.append(f"    {rel:<58} tree == const {const[:8]}")
    if _md5_file(ROOT / SRC_TWIN_REL) != SRC_MD5:
        _die("the tracked r423 runner is not the banked as-run's twin")
    for name in NEW_NAMES:
        if src.count(name) or ssrc.count(name):
            _die(f"the new name {name!r} already occurs in a source")
    return built[0]


# ---- THE OVERLAY DERIVATION ------------------------------------------------
# The seat: the armed print arm's closing paren, right before the unarmed
# else. The call lands INSIDE the capture try, after the fm readback (the
# transfer is complete; on H2D the slab holds the loaded rows).
SEAT_OLD = r'''                    flush=True,
                )
        else:
            print(f"[fmroute] passthrough fmt={fmt}", flush=True)
'''

SEAT_NEW = r'''                    flush=True,
                )
                _rt_capture(key_value, slot_mapping, h2d, frozen,
                            int(block_size), int(skip_prefix_n_tokens))
        else:
            print(f"[fmroute] passthrough fmt={fmt}", flush=True)
'''

# THE REGISTRY BLOCK, appended after the r420 capture block. Nothing here
# prints at module level (the r420 proof fullmatches the overlay exec's
# whole stdout against its single [fmwrap] line). The line forms are the
# runner's census prefixes + the rt proof's checks: store si= / load li=
# / store skip / RT-FAIL / skip empty.
RT_BLOCK = r'''# ---- THE r424 CONTENT ROUND-TRIP REGISTRY (appended by the r424
# generator; the detector bytes + the r420 capture block above are the
# r420 vehicle, byte-identical) ----
# Every r420 readback proves a SEAM against its OWN sides: the stored
# bundle against the frozen pool rows, the written pool rows against the
# source bundle. This block closes the two ends of the EXTERNAL STORE by
# CONTENT: at every store it hashes each token row of the frozen
# pre-transfer snapshot (what the store was GIVEN); at every load it
# hashes each row the transfer handed back (what the store RETURNED).
# A HIT = a row this process handed the store; a MISS = a row it never
# stored (zero_miss = all-zero missed rows: unwritten memory); off_miss =
# NON-ZERO hit rows stored at ANOTHER intra-block offset (a token always
# sits at position % block_size, so a faithful restore is offset-true).
# The all-zero rows are counted on BOTH sides (store zero= / load zhit=):
# a zero row carries no position and its identity is vacuous -- the
# identity gate's non-vacuity term is hits - zhit >= 1. THE LINEAGE: a
# hit is the PROBE's own row only if one of the probe's OWN pass-1 store
# events CARRIED it. The runner ARMS this registry around pass 1 (the
# file _RT_P1_FLAG: created before pass 1, removed after): every store
# that sees it prints p1=1 and joins its rows to _RT_P1, and every load
# line counts the hits an armed store carried (p1n). First-store indices
# (src0 / smin..smax) are a RECORD, never the lineage: a
# request-independent row keeps its older first store while the probe's
# own store carried it (a row ANOTHER request stored through this SAME
# worker also hits, at the same intra-block offset). SCOPE: the armed
# TWO_HS attention-tier rows ONLY -- the idx + mamba tiers ride other
# routes; a green registry NARROWS the hunt, never clears them. One
# registry per TP worker (pid= + dev= tags on every line). Capture only:
# the worst case is an RT-FAIL line.
import itertools  # noqa: E402
import os  # noqa: E402

_RT_SI = itertools.count()  # the store-event index (per worker)
_RT_LI = itertools.count()  # the load-event index (per worker)
_RT_ROWS = {}  # row-content md5 -> (first store index, block, offset)
_RT_P1 = set()  # row-content md5s an ARMED store handed over (the probe's window)
_RT_P1_FLAG = "/root/rt_p1.on"  # the runner's arm signal (created before pass 1, removed after)
_RT_PID = os.getpid()


def _rt_slots(slot_mapping, kv_device, skip):
    """The fm mask: the valid slots (>= 0) minus the skip prefix -> the
    cpu slot list + the device mask (the fm verify's own construction)."""
    slots_kv = slot_mapping.to(dtype=torch.long).to(kv_device)
    valid = slots_kv >= 0
    if int(skip) > 0:
        valid[:int(skip)] = False
    return slots_kv[valid].to("cpu").tolist(), valid


def _rt_row_digest(parts):
    """md5 over ONE token row: its per-layer K/V byte slices, layer order."""
    return hashlib.md5(b"".join(parts)).digest()


def _rt_row_bytes(raws, n):
    """Per-layer bytes per row (len // rows), refusing a ragged layer."""
    rbs = [len(raw) // n for raw in raws]
    for raw, rb in zip(raws, rbs, strict=True):
        if rb * n != len(raw):
            raise ValueError(f"row size mismatch n={n} "
                             f"lens={[len(r) for r in raws]}")
    return rbs


def _rt_desc(item):
    return -item[1]


def _rt_row_parts(raws, rbs, j):
    return [raw[j * rb:(j + 1) * rb]
            for raw, rb in zip(raws, rbs, strict=True)]


def _rt_is_zero(parts):
    return all(not part.strip(b"\x00") for part in parts)


def _rt_index_rows(frozen, slots_cpu, block_size, si, armed=False):
    """The STORE pure core: index every frozen row -> (the row count,
    the all-zero row count: a zero row is a row the store was GIVEN
    empty -- unwritten pool memory, the arm state). The FIRST store of a
    content keeps its lineage (a re-store never overwrites: src0 always
    names the first time the row was handed over). An ARMED store (the
    runner's pass-1 window open) adds EVERY row it carries to _RT_P1 --
    the set the load side counts (p1n): a hit is the probe's own row
    iff an armed store carried it."""
    n = len(slots_cpu)
    if n == 0:
        return 0, 0, armed
    rbs = _rt_row_bytes(frozen, n)
    bs = int(block_size)
    zero = 0
    for j in range(n):
        parts = _rt_row_parts(frozen, rbs, j)
        if _rt_is_zero(parts):
            zero += 1
        dg = _rt_row_digest(parts)
        if dg not in _RT_ROWS:
            _RT_ROWS[dg] = (si, slots_cpu[j] // bs, slots_cpu[j] % bs)
        if armed:
            _RT_P1.add(dg)
    return n, zero, armed


def _rt_lookup_rows(raws, n, slots_cpu, block_size):
    """The LOAD pure core -> (hits, misses, zero_miss, distinct_miss,
    off_miss, srcn, sbhit, src0, srctop, zhit, smin, smax, p1n). An
    all-zero row carries no position information (zeros stored anywhere
    hit zeros loaded anywhere), so it never counts as an offset miss:
    every all-zero HIT is counted in zhit instead -- the identity's
    VACUITY term (the non-vacuity law is hits - zhit >= 1: at least one
    NON-ZERO row identified). smin/smax = the smallest/largest first-
    store index among the hit rows (-1 when nothing hits): a RECORD
    term. p1n = the hits an ARMED store carried -- THE LINEAGE (the
    runner's gate holds p1n == hits)."""
    rbs = _rt_row_bytes(raws, n)
    hits = zero = off = sbhit = zhit = p1n = 0
    smin = smax = -1
    missed = set()
    hist = {}
    src0 = (-1, -1)
    for j in range(n):
        parts = _rt_row_parts(raws, rbs, j)
        dg = _rt_row_digest(parts)
        got = _RT_ROWS.get(dg)
        if got is None:
            missed.add(dg)
            if _rt_is_zero(parts):
                zero += 1
            continue
        hits += 1
        if dg in _RT_P1:
            p1n += 1
        zrow = _rt_is_zero(parts)
        if zrow:
            zhit += 1
        hist[got[:2]] = hist.get(got[:2], 0) + 1
        if src0 == (-1, -1):
            src0 = got
        if smin < 0 or got[0] < smin:
            smin = got[0]
        if got[0] > smax:
            smax = got[0]
        if slots_cpu is not None:
            if got[1] == slots_cpu[j] // int(block_size):
                sbhit += 1
            if not zrow and got[2] != slots_cpu[j] % int(block_size):
                off += 1
    top = sorted(hist.items(), key=_rt_desc)[:3]
    srctop = "+".join(f"{k[0]}.{k[1]}x{v}" for k, v in top)
    return (hits, n - hits, zero, len(missed), off, len(hist), sbhit, src0,
            srctop, zhit, smin, smax, p1n)


def _rt_capture(key_value, slot_mapping, h2d, frozen, block_size,
                skip_prefix_n_tokens):
    """The rt seat: called INSIDE the fm print arm, after the fm readback
    (the transfer is complete; on H2D the slab holds the loaded rows).
    Adds capture only; its own exception is its own line class."""
    try:
        kv_device = key_value.device
        slots_cpu, valid = _rt_slots(slot_mapping, kv_device,
                                     skip_prefix_n_tokens)
        n = len(slots_cpu)
        if n == 0:
            print("[r424rt] skip empty", flush=True)
            return
        bs = int(block_size)
        lo = min(slots_cpu) // bs
        hi = max(slots_cpu) // bs
        if h2d:
            raws = [_fm_raw(key_value[:, lid, valid, :].transpose(0, 1))
                    for lid in range(int(key_value.size(1)))]
            (hits, misses, zero, muniq, off, srcn, sbhit, src0, src,
             zhit, smin, smax, p1n) = _rt_lookup_rows(raws, n, slots_cpu, bs)
            li = next(_RT_LI)
            print(f"[r424rt] load li={li} rows={n} hit={hits} "
                  f"miss={misses} mzero={zero} muniq={muniq} "
                  f"off_miss={off} zhit={zhit} p1n={p1n} srcn={srcn} "
                  f"sbhit={sbhit} smin={smin} smax={smax} "
                  f"blk={lo}-{hi} src0={src0[0]} srcblk={src0[1]} "
                  f"src={src} dev={kv_device} pid={_RT_PID}", flush=True)
        else:
            if not frozen or any(not fz for fz in frozen):
                print("[r424rt] store skip (no frozen snapshot: the "
                      "freeze returned None or a non-tensor view)",
                      flush=True)
                return
            si = next(_RT_SI)
            armed = os.path.exists(_RT_P1_FLAG)
            rows, zero, armed = _rt_index_rows(frozen, slots_cpu, bs, si,
                                               armed)
            print(f"[r424rt] store si={si} rows={rows} "
                  f"blk={lo}-{hi} zero={zero} p1={int(armed)} "
                  f"dev={kv_device} pid={_RT_PID}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[r424rt] RT-FAIL {e!r}", flush=True)
'''

# ---- THE REPETITION GUARD (shared definitions; NO single quote -- both
# readers live inside bash single-quoted python; emitted byte-identical
# into the cell's own classifier AND the independent reader) ------------
REP_DEFS = r'''REP_DOM = 0.25
REP_ZR = 0.10
def rep_guard(text):
    best = 0
    cur = 0
    prev = None
    for ch in text:
        if ch == prev:
            cur += 1
        else:
            cur = 1
        prev = ch
        if cur > best:
            best = cur
    n = len(text)
    dom = best / n if n else 0.0
    grams = {}
    for i in range(n - 3):
        g = text[i:i + 4]
        grams[g] = grams.get(g, 0) + 1
    if grams:
        top = max(grams.values()) / (n - 3)
        if top > dom:
            dom = top
    data = text.encode("utf-8", errors="replace")
    zr = len(zlib.compress(data, 9)) / len(data) if data else 1.0
    return dom, zr
def is_rep(text):
    dom, zr = rep_guard(text)
    return dom >= REP_DOM or zr < REP_ZR
'''


def compose_overlay(report):
    """The overlay: the committed r420 vehicle + ONE inserted call + the
    APPENDED registry block. Everything in memory first; -> (text, md5,
    diff text). The gates: the source md5, the detector-prefix law on the
    source AND the output, the single seat insertion, the compiled
    output, the module-level statement law, the pure-insertion diff."""
    raw = (ROOT / OV_SRC_REL).read_bytes()
    if b"\r" in raw:
        _die("the r420 overlay source carries a CR byte")
    if hashlib.md5(raw).hexdigest() != OV_SRC_MD5:
        _die("the r420 overlay source md5 != the pin")
    src = raw.decode("utf-8")
    det = (ROOT / DET_REL).read_bytes()
    if hashlib.md5(det).hexdigest() != DET_MD5_R418:
        _die("the tree detector != the r418 pin")
    if not raw.startswith(det):
        _die("the r420 overlay does not start with the detector bytes")
    if src.count(SEAT_OLD) != 1:
        _die(f"the seat needle count={src.count(SEAT_OLD)} expect=1")
    for name in ("_rt_", "_RT_", "r424rt", "itertools"):
        if name in src:
            _die(f"the r420 overlay already carries the name {name!r} "
                 "(the appended block would shadow it)")
    if not src.endswith("\n") or src.endswith("\n\n"):
        _die("the r420 overlay must end with exactly one newline")
    text = replace_once(src, SEAT_OLD, SEAT_NEW, "the rt seat")
    text += "\n" + RT_BLOCK
    for name, blob in (("the r420 overlay", src), ("the r424 overlay", text)):
        if "\r" in blob:
            _die(f"{name} carries a CR byte")
    out = text.encode("utf-8")
    if not out.startswith(det) or out[len(det):len(det) + 1] != b"\n" \
            or not out[len(det) + 1:].startswith(b"# ----"):
        _die("the r424 overlay broke the detector-prefix law (the P0b form)")
    if not text.startswith(src[:text.index(SEAT_NEW)]):
        _die("the r424 overlay's head moved")
    kinds = (ast.Import, ast.Assign, ast.FunctionDef)
    for node in ast.parse(RT_BLOCK).body:
        if not isinstance(node, kinds):
            _die(f"the rt block's module level carries a {type(node).__name__} "
                 "(the r420 proof fullmatches the exec'd overlay's stdout)")
    compile(text, OV_OUT_REL, "exec")
    diff = list(difflib.unified_diff(
        src.split("\n"), text.split("\n"), fromfile=OV_SRC_REL,
        tofile=OV_OUT_REL, lineterm="", n=3))
    added = sum(1 for ln in diff[2:] if ln.startswith("+"))
    removed = sum(1 for ln in diff[2:] if ln.startswith("-"))
    want = (SEAT_NEW.count("\n") - SEAT_OLD.count("\n")) + 1 + RT_BLOCK.count("\n")
    if removed or added != want:
        _die(f"the overlay diff is not the pure insertion: +{added} -{removed} "
             f"want +{want} -0")
    if "\n+" in text:
        _die("the r424 overlay carries a line starting with the + marker")
    md5 = hashlib.md5(out).hexdigest()
    report.append(f"    the overlay: {OV_SRC_REL} {OV_SRC_MD5[:8]} -> "
                  f"{OV_OUT_REL} {md5} (+{added} -{removed}: the seat call "
                  f"{SEAT_NEW.count(chr(10)) - SEAT_OLD.count(chr(10))} lines "
                  f"+ the appended block {RT_BLOCK.count(chr(10))} lines)")
    return text, md5, "\n".join(diff) + "\n"


def one(block):
    """U() a block down to ONE line (the block's own final newline is the
    only one dropped; a line_replace re-emits no newline)."""
    if not block.endswith("\n"):
        _die("a one-line block does not end with a newline")
    text = U(block[:-1])
    if "\n" in text:
        _die(f"a one-line block carries a newline: {text[:70]!r}")
    return text


# ---- THE RUNNER'S RAW BLOCKS (each ends with a newline; an over-long
# emitted line is split at a space: the continuation line starts with
# the `+` marker and carries the space -- U() joins them byte-exact; no
# emitted line starts with `+`) ---------------------------------------------

HEADER_RAW = r"""#!/usr/bin/env bash
# r424_lmc_cellc_p74t.sh -- THE r424 CELL-C LEG: THE CONTENT ROUND TRIP
# ACROSS THE EXTERNAL STORE + THE MTP DISCRIMINATOR BEHIND THE REPETITION
# GUARD
#
# DERIVED, NEVER HAND-EDITED (the r409b derivation law): the output of
# tools/ar/r424_make_runner.py over the BANKED r423 as-run (md5
# 5613384de7cdbcaa99f8ff55b9a045b2; the tracked
# tools/ar/r423_lmc_cellc_p74t.sh is its byte-identical twin -- the source
# read through two readers) -- every edit is a count-asserted anchor /
# block / line replace, the derivation diff ships beside it, and the
# generator's census pins every stale-id needle before the file is
# written. The overlay tools/ar/r424_overlays/r424_rt_probe_det.py is
# derived the same way from the committed r420 vehicle (a PURE insertion).
#
# THE LEG (r424): the qwen4 lane (qwen4-35b-a3b-fp8) at the cell-A
# posture (ARC_SPEC=3 kv=fp8_e4m3 idx=fp8 -- the champion KV posture
# unchanged), cell C = the LMCache churn cell, on the image
# vllm-arc:v0.30.0-b70-p74t (the r422 build; its pins below) -- a
# WORKING CANDIDATE, never a certificate (law 11).
#
# WHAT r423 PROVED, AND WHAT IT LEFT OPEN: the r421 slot-plan fix ENGAGED
# live -- the scheduler-role walk through the handoff (source=handoff
# fa_gidx=5 fa_gidxs=[5] idx_layers=11) exactly once in the EngineCore,
# ZERO null-block labels across 714 store + 22 load transfers, every
# transfer byte-true on the registered view + the independent slices +
# the frozen snapshot -- and the loaded output was STILL degenerate: the
# uniform repetition string the 512 cap terminated (two 2s and 509
# zeros), coherent by the byte bands, MTP acceptance 0.98 (a draft
# trivially predicts a repeated token). The transfer-and-addressing stack
# is bounded PAST. Every readback so far proves a SEAM against its OWN
# sides; NONE compares what the store was GIVEN with what it RETURNED.
#
# THE INSTRUMENT (tools/ar/r424_overlays/r424_rt_probe_det.py -- the r420
# vehicle + ONE ADDITION): the committed r418 detector bytes + the r420
# capture block BYTE-IDENTICAL + ONE inserted call at the fm print seat +
# the APPENDED round-trip registry. At every store the registry hashes
# each token row of the frozen pre-store snapshot (its per-layer K/V byte
# slices) and keeps the FIRST store's event index + block + intra-block
# offset; at every load it hashes each row the transfer handed back: a
# HIT = the content this worker handed the store; a MISS = a row this
# process never stored (zero_miss = all-zero: unwritten memory); off_miss
# = a hit row stored at ANOTHER intra-block offset (a token always sits
# at position % block_size, so a faithful restore is offset-true). THE
# LINEAGE, THE ARMED WINDOW: the runner ARMS the registry around pass 1
# (a flag file in the container: created right before pass 1, removed
# after it); a store that sees it prints p1=1 and joins its rows to the
# armed set, a load line counts the hits an armed store carried (p1n)
# -- a hit is the PROBE's own row iff an armed store CARRIED it (a row
# ANOTHER request stored through the SAME worker also hits, at the same
# offset; a shared prompt-head row is carried by the probe's own store
# too). Two readers of one window: the armed store indices must equal
# the per-worker store-line counts taken at the two bounds. SCOPE: the
# armed TWO_HS attention-tier rows ONLY -- the idx + mamba tiers ride
# other routes; a green registry NARROWS the hunt to them + the
# consumer side, never clears them. Capture only: the worst case is an
# RT-FAIL line.
#
# THE DECISION POINTS (each a gate marker; the ledger line
# r424_hypotheses derives every verdict from this leg's own counts):
#   R424_C_RTCOUNT     the registry saw EVERY transfer (rt store lines ==
#                      the fm2 census, rt load lines == the fm3 census,
#                      zero skip / RT-FAIL / empty / uncounted lines)
#   R424_C_RTMISS      THE CONTENT ROUND TRIP IS IDENTITY (every loaded
#                      row HIT, zero misses, zero offset misses) -- or
#                      THE WRONG-OBJECT CLASS AT THE STORE (miss > 0)
#   R424_C_RTLINE      THE LINEAGE: every hit was CARRIED by an ARMED
#                      pass-1 store event -- or FOREIGN (a hit no armed
#                      store carried: another request's rows through this
#                      same worker: the class hit + offset cannot see)
#   R424_A_CHURNSCORE  the identity contract p2 vs p1 BEHIND THE GUARD
#   R424_C_MTPACC      the MTP discriminator keyed on the guard's class
#
# THE REPETITION GUARD (why: the r423 byte bands read a uniform repetition
# coherent). Two detectors -- DOMINANCE (the longest same-character run,
# or the top 4-gram share, the larger) and the ZLIB RATIO (deflate size /
# raw size); REPETITION iff dominance >= 0.25 or zlib < 0.10; calibrated
# on the 151 banked literal records of 23 legs (the probe / churn / mix
# pass files: the degenerate r423 record the ONLY repetition, 0.992 /
# 0.033; every other non-empty record dominance <= 0.073, zlib >= 0.171).
# KNOWN LIMIT: a loop of period beyond ~10 words compresses less than the
# band sees (the run-to-cap term of the identity contract keeps that
# class's check). TWO READERS (the two-reader law): the cell's own
# classifier, edited INSIDE its unique region (the never-called mixed
# sibling proven byte-identical), + an independent reader over the raw
# pass files (the rep_guard line in markers.txt).
#
# CARRIED VERBATIM from the r423 runner: the churn cell recipe, the r421
# PRESENCE + SHAPE + ABSENCE gates, the FM census under the corrected
# law, the FMREG geometry + UNREGISTERED absence gates, every r394i
# capture point (SEEDDROP / SEEDGUARD / EXTHR / traceback / RAM /
# KHEALTH). THE KNOWN LIMIT, GATED FORWARD: the hook attaches on EVERY
# model (_WHEEL_HOOKS is unconditional); the dense qwen3.8 + gemma walk
# lines are gated by the FOLLOWING leg (r425) on this same image, never
# assumed.
#
# THE OFFLINE PROOF PREFLIGHTS gate both vehicles BEFORE any boot (each a
# docker run --rm --network none transient over the image's own bytes: NO
# engine boot, NO GPU; each prints ITS OWN marker, grepped by name):
#   the r420 proof  tools/ar/r420_probeproof_p74s.py -- byte-identical
#                   (image-agnostic: its installed-byte gate pins ONLY
#                   the detector + transfer shadow pair); R420_PROBEPROOF_OK
#   the rt proof    tools/ar/r424_rtproof.py -- the registry on the
#                   image's own torch (CPU): the store + load line forms
#                   in the census form, the HIT arm, the deliberate-miss
#                   control, the first-match law, the skip-prefix + the
#                   mixed-lineage arms, the zero-row arm, the
#                   ARMED-WINDOW arms (the flag joins / leaves the armed
#                   set; p1n names the per-process false-green class),
#                   the armed-gate silence; R424_RTPROOF_OK
#
# THE PIN SET (every value derived by the generator through THREE readers
# -- the r422 bank's installed-kit md5 file, the tree working files, the
# r422 build log -- the r397 law; a drift refuses the derivation):
#   image     vllm-arc:v0.30.0-b70-p74t    (CNAME arc-p74t)
#   fork sha  p74t_fork_sha=fad813da (the r422 build; parents p74s
#             0646e706 / p74r 166e69b8 / p74q 5b724a4f / p74p c95a9744)
#   kit       adapter 49f4d10b + hook 83b4baa1 + platform 6dc9ad4b (the
#             r422 3-FILE overlay) + detector 56383217 + transfer shadow
#             6c4dd9f4 (the r418 pair) + the HMA connector 8348b5bb
#   serve     SERVE_MD5 c02fa7a2 (the backup 3039353f)
#   vehicles  under $R/r424/: r424_rt_probe_det.py @@OV8@@ (the r420
#             vehicle + the r424 registry, DERIVED) + the r416 control
#             eb7a5415 + the r420 proof c79136a8 (byte-identical) + the
#             rt proof @@RTP8@@
#
# THE RECIPE (the rig; the launch in its OWN ssh call -- the ssh-ship-race
# law; the ship tool tools/ar/r424_ship_cellc.sh prints the exact line):
#   ARC_RIG=<user>@<rig-host> tools/ar/r424_ship_cellc.sh
@@LAUNCH@@
#   poll /root/build/p77_r424_lmc_cellc/leg.log for R424_LMC_VERDICT; the
#   EXIT trap runs the W14 CLEAN restore (r262_w14_restore.sh) at close-out
"""

# the vehicles (post-swap anchors; the body carries the full md5s)
VEHICLE_START = "OVERLAY_DET=$R/r424/r424_rt_probe_det.py  # the cell-C FM2/FM3\n"
VEHICLE_END = "OVERLAY_DET_MD5=" + OV_SRC_MD5 + "\n"
VEHICLE_BLOCK = r"""OVERLAY_DET=$R/r424/r424_rt_probe_det.py  # the cell-C FM2/FM3
                        # probe overlay + THE r424 ROUND-TRIP
                        # REGISTRY (DERIVED by tools/ar/
                        # r424_make_runner.py from the committed
                        # r420 vehicle, md5-gated: the committed r418
                        # detector bytes + the r420 capture block
                        # [SEAT-FIXED + REGISTERED-READBACK] + ONE
                        # inserted call + the APPENDED registry;
                        # container-layer bind, the image bytes
                        # never touched)
OVERLAY_DET_MD5=@@OVMD5@@
"""
PROOF_PIN_OLD = "PROOF_MD5=" + PROOF_MD5 + "\n"
PROOF_PIN_NEW = PROOF_PIN_OLD + r"""RTPROOF=$R/r424/r424_rtproof.py  # the rt registry's offline CPU
                      # proof (the same transient recipe -- NO
                      # engine boot, NO GPU; the registry proven on
                      # the image's own torch BEFORE the live leg)
RTPROOF_MD5=@@RTP_MD5@@
"""

# THE RT PROOF PREFLIGHT (inserted before the W14 stop; the r420 proof's
# own quoting form: the single-quoted command ENDS on the md5 argument --
# no trailing quote -- and the host redirect sits on the continued line)
RT_PREFLIGHT = r"""# ---- THE r424 RT PROOF PREFLIGHT (the registry's own offline CPU
# proof: the same transient class -- docker run --rm --network none, NO
# engine boot, NO GPU; its FAIL is a REFUSAL: no live leg on a registry
# the census cannot read. The docker block below is the r420 proof
# preflight's OWN bytes, re-derived by the generator [the r416 mount +
# arguments removed, the script + proof names swapped] -- the same
# quoting form: the single-quoted command ENDS on the md5 argument, the
# host redirect sits on the continued line) ----
RTMD=$(md5sum "$RTPROOF" 2>/dev/null | cut -d' ' -f1)
if [ "$RTMD" != "$RTPROOF_MD5" ]; then
  echo "R424_RTPROOF: REFUSED (rt proof=$RTMD want=$RTPROOF_MD5 -- ship tools/ar/r424_rtproof.py to
+ $R/r424/ first, md5-verified, in its own ssh call)"; exit 1
fi
@@RT_DOCKER@@  echo "R424_RTPROOF_OK (the rt registry's offline CPU proof GREEN on this image's own bytes +
+ the shipped overlay -- the store + load line forms in the census form, the HIT arm [stored-object ==
+ retrieved-object on the twin], the deliberate-miss control, the first-match law, the skip-prefix + the
+ mixed-lineage arms, the zero-row arm, the armed-window arms [the flag joins / leaves the armed set; p1n
+ names the per-process false-green class], the armed-gate silence, the line-form census; the full run banked
+ at $D/rtproof.txt)"
else
  echo "R424_RTPROOF: REFUSED (the rt proof did not reach R424_RTPROOF_OK -- read $D/rtproof.txt; NO live
+ leg on a registry the census cannot read: a deterministic FAIL convicts the shipped bytes [fix + re-ship], a
+ RAM-class death shows as the allocation error [re-run after free -g])"; exit 1
fi

"""
RT_PREFLIGHT_AT = "# ---- W14 stop (owns host port 8000; stopped, never killed) ----\n"

# ---- THE ARMED WINDOW's bounds: rt_boundary() (defined just before
# churn_cell; called twice inside it: lo ARMS the registry in the
# container right before pass 1, hi DISARMS it after; both take the
# per-worker store-line count -- the window's SECOND reader) ----
RT_BOUNDARY_FN_RAW = r"""rt_boundary() {  # rt_boundary <lo|hi> -- one bound of THE ARMED WINDOW (lo: the
  # arm signal CREATED in the container, hi: REMOVED) + the per-worker [r424rt]
  # store-line count in the serve log NOW (the uniq -c form: <count> <pid>). The
  # rt line's OWN last field is its pid= tag -- never the (Worker_TPn pid=N)
  # prefix, which would double every count.
  # THE DRAIN (both bounds): the off-thread lag path must be IDLE before the
  # signal moves -- a store queued by EARLIER traffic and executed inside the
  # window would join another request's rows to the armed set; one queued by
  # the probe and executed after it would drop the probe's own rows. The
  # store-line count must hold still over 4 polls x 3 s (cap 40 polls).
  prev=-1; same=0; polls=0
  while [ "$same" -lt 3 ] && [ "$polls" -lt 40 ]; do
    cur=$(docker exec $CNAME grep -c 'r424rt. store si=' /root/serve_full.log 2>/dev/null || true)
    case "$cur" in ''|*[!0-9]*) cur=-1;; esac
    if [ "$cur" = "$prev" ]; then same=$((same+1)); else same=0; fi
    prev=$cur
    polls=$((polls+1))
    [ "$same" -lt 3 ] && sleep 3
  done
  if [ "$same" -ge 3 ]; then RT_DRAIN=idle; else RT_DRAIN=flowing; fi
  echo "rt_drain_$1 stores=$prev polls=$polls drain=$RT_DRAIN (the off-thread lag path before the arm signal
+ moved: $2)" | tee -a "$D/markers.txt"
  if [ "$1" = "lo" ]; then
    docker exec $CNAME sh -c 'rm -f /root/rt_p1.on; touch /root/rt_p1.on' 2>/dev/null
  else
    docker exec $CNAME rm -f /root/rt_p1.on 2>/dev/null
  fi
  RT_ARM=0
  docker exec $CNAME test -f /root/rt_p1.on 2>/dev/null && RT_ARM=1
  echo "$RT_ARM $RT_DRAIN" > "$D/rt_arm_$1.txt"
  docker exec $CNAME awk '/r424rt. store si=/ { sub(/^pid=/, "", $NF); print $NF }' /root/serve_full.log 2>/dev/null
+ | sort | uniq -c > "$D/rt_line_$1.txt" || true
  echo "rt_lineage_$1 $(tr '\n' ';' < "$D/rt_line_$1.txt") arm=$RT_ARM (the per-worker store-line count $2 =
+ THE ARMED WINDOW's $3 bound: the armed store indices must equal [lo, hi))" | tee -a "$D/markers.txt"
}
"""
RT_BOUNDARY_AT = "churn_cell() {"
RT_BOUND_LO_OLD = '  churn_probe_pass CHURN1 "$D/churn_pass1.out"\n'
RT_BOUND_HI_OLD = ('  echo "churn_pass1_store_lines=$STORES1 (expect >= 1: the probe\'s prefix chunks '
                   'stored to the CPU tier)" | tee -a "$D/markers.txt"\n')
RT_BOUND_LO_NEW = '  rt_boundary lo "BEFORE pass 1" lower\n'
RT_BOUND_HI_NEW = '  rt_boundary hi "by the end of pass 1" upper\n'

# ---- CELL C: the comment (the title is built to exactly 80 columns) ----
CELLC_START = "# ===================== CELL C (r423: THE r421 FIX RE-LEG) =====================\n"
CELLC_END = "# FIXED plan is the honest result, the next hunt's input.\n"
CELLC_TITLE = "# " + "=" * 17 + " CELL C (r424: THE CONTENT ROUND-TRIP LEG) " + "=" * 18
CELLC_BODY = r"""# THE VEHICLE is the r420 leg's + ONE ADDITION: the probe derives from
# the COMMITTED r418 detector bytes + the appended SEAT-FIXED +
# REGISTERED-READBACK capture block (BYTE-IDENTICAL to the r420/r423
# vehicle, md5-gated at the preflight), mounted container-layer via the
# serve script's ARC_PD_LMCDIAG_DET knob (the r409b mechanism,
# probe-proven live at r420 + r423; the image bytes never touched) --
# plus ONE inserted call at the fm print seat + the APPENDED round-trip
# registry (the r424 addition; its own offline proof preflights it).
# The wrap ADDS capture, never behavior; the shadow runs as installed
# (the r418 fix pair); the seat is the DeviceOps INSTANCE attribute.
# A green [fm2]/[fm3] line is a TRUE byte-fidelity proof [reg= the
# registered page view, slice= the independent basic-indexing slices,
# frozen= the D2H-only pre-transfer snapshot] and nz=1 is the
# non-vacuity term.
# WHAT r423 PROVED, AND WHAT IT LEFT OPEN: the r421 fix ENGAGED live --
# the scheduler-role walk through the handoff (source=handoff fa_gidx=5
# fa_gidxs=[5] idx_layers=11) exactly once in the EngineCore, ZERO
# null-block labels across 714 store + 22 load transfers, every
# transfer byte-true on the three readbacks, every transfer
# non-vacuous -- and the loaded output was STILL degenerate: the uniform
# repetition string the 512 cap terminated (two 2s and 509 zeros),
# coherent by the byte bands, MTP acceptance 0.98 (a draft trivially
# predicts a repeated token). The transfer-and-addressing stack is
# bounded PAST; every readback so far proves a SEAM against its OWN
# sides.
# THIS LEG closes the two ends of the EXTERNAL STORE BY CONTENT: at
# every store the registry hashes each token row of the frozen snapshot
# (what the store was GIVEN); at every load it hashes each row the
# transfer handed back (what the store RETURNED). R424_C_RTCOUNT = the
# registry saw every transfer; R424_C_RTMISS = content identity, or
# THE WRONG-OBJECT CLASS AT THE STORE (a miss = a row this process
# never stored; zero_miss = unwritten all-zero rows; off_miss = a hit
# row restored at another intra-block position). R424_C_RTLINE = THE
# LINEAGE, THE ARMED WINDOW: rt_boundary lo ARMS the registry right
# before pass 1 (a flag file in the container), rt_boundary hi DISARMS
# it after; a store that sees the flag joins its rows to the armed set
# and every load line counts the hits an armed store carried (p1n) --
# every hit must be one (p1 == hits). A row ANOTHER request stored
# through this same worker also hits, at the same offset: hit + offset
# alone cannot see that class; the armed set can, with no threshold (a
# shared prompt-head row is carried by the probe's own store too).
# SCOPE: the armed TWO_HS attention-tier rows ONLY -- the idx + mamba
# tiers ride other routes (a green registry NARROWS the hunt to them +
# the consumer side, never clears them).
# THE REPETITION GUARD makes the identity contract + the MTP
# discriminator honest on a repetitive output (two readers: the cell's
# own classifier + the independent rep_guard reader over the raw pass
# files).
# THE CARRIED GATES, VERBATIM: the r421 PRESENCE + SHAPE + ABSENCE
# gates, the FM census under the corrected law, the FMREG geometry, the
# UNREGISTERED absence, the r43 presence/form/map, the SEEDDROP /
# SEEDGUARD / EXTHR capture points. The CPU store is container-local
# (LMCACHE_LOCAL_CPU=True in the serve environ): the fresh boot starts
# EMPTY, pass 1 native. The store->churn->load cycle runs the carried
# churn_cell recipe VERBATIM (the single call site); its internal gate
# echoes keep the _A_-tagged convention VERBATIM (cosmetic at a single
# call site; the attribution is the call position); the cellC_* copies
# stay banked as the probe evidence.
# THE EXPECTED HONEST SHAPE: content-IDENTITY at the attention tier
# with the probe's own lineage [the store exonerated THERE: the hunt
# moves to the idx/mamba tiers + the consumer side], or BROKEN [misses =
# the wrong-object class at the store, named by rt_map.txt], or
# FOREIGN-LINEAGE [hits, but NOT carried by any armed pass-1 store:
# another request's rows handed back through the same worker].
# A RED outcome verdict over a FIXED plan is the honest result, the next
# hunt's input.
"""

BEGIN_RAW = r"""echo "R424_LMC_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG
+ cellC=$MODELM+ARC_SPEC=3+ARC_SPEC_INDEX_SHARE=1+IEXP_W13B=1+ARC_GRAPH=1+ARC_LMC=1
++ARC_PD_LMCDIAG_DET(the-r420-probe+the-r424-round-trip-registry:instance-attr-wrap)
+ kv=fp8_e4m3 idx=fp8 bank=$D (the r424 LIVE CELL-C LEG ON p74t: THE CONTENT ROUND TRIP ACROSS THE EXTERNAL STORE --
+ the r424 rt registry at the fm seat
+ [every stored token row hashed from the frozen pre-store snapshot, every loaded row hashed from the handed-back
+ slab: HIT = the content this worker handed the store; MISS = the wrong-object class at the store; THE ARMED
+ WINDOW: every hit carried by an armed pass-1 store event [p1 == hits]] + THE REPETITION
+ GUARD [dominance + zlib ratio, two readers]
+ + THE MTP DISCRIMINATOR BEHIND THE GUARD [acceptance on a repetitive output is INFLATED, never a recovery] + the
+ r423 gates carried VERBATIM [the r421 walk + NO null-block label + the FM census under the
+ corrected law
+ + the score-level identity contract + the EXTHR pattern]; the offline proof preflights gate both
+ vehicles BEFORE the boot)"
"""
CELLC_BEGIN_RAW = r"""echo "R424_CELLC_BEGIN (the FM2/FM3 byte-fidelity probe boot + the r424 round-trip
+ registry: the cell-A posture + ARC_LMC=1 + the probe overlay via ARC_PD_LMCDIAG_DET;
+ the image untouched, the bind over the installed detector path)"
"""

# ---- the cell's own classifier: edits INSIDE its unique region (the
# never-called mixed sibling keeps its own twin lines byte-identical) ----
PYOUT_START = "  PYOUT=$(python3 -c 'import sys, unicodedata\n"
PYOUT_END = """sys.exit(0 if ok else 1)' "$P1C" "$P2C" "$CT2C" 2>&1 || true)\n"""
PYOUT_EDITS = [
    ("import sys, unicodedata\ndef extract(line):\n",
     "import sys, unicodedata, zlib\n" + REP_DEFS + "def extract(line):\n"),
    ("c1 = t1 < 8 and d1 <= 2\nc2 = t2 < 8 and d2 <= 2\n",
     "c1 = t1 < 8 and d1 <= 2\nc2 = t2 < 8 and d2 <= 2\n"
     "g1 = rep_guard(p1)\ng2 = rep_guard(p2)\n"
     "k1 = c1 and not is_rep(p1)\nk2 = c2 and not is_rep(p2)\n"),
    ("ok = (c1 and c2 and a1 is not None and a1 == a2\n",
     "ok = (k1 and k2 and a1 is not None and a1 == a2\n"),
    ("def fmt(tag, n, d, t, c, a):\n", "def fmt(tag, n, d, t, g, c, k, a):\n"),
    ('            + " trans=" + str(t)\n'
     '            + " class=" + ("coherent" if c else "SALAD")\n',
     '            + " trans=" + str(t) + " rep=" + "{:.3f}/{:.3f}".format(g[0], g[1])\n'
     '            + " class=" + ("coherent" if k else ("REPETITION" if c else "SALAD"))\n'),
    ('      + fmt("p1", n1, d1, t1, c1, a1) + " | "\n'
     '      + fmt("p2", n2, d2, t2, c2, a2)\n',
     '      + fmt("p1", n1, d1, t1, g1, c1, k1, a1) + " | "\n'
     '      + fmt("p2", n2, d2, t2, g2, c2, k2, a2)\n'),
]

CHURN_OK_PREFIX = '      echo "R424_A_CHURNSCORE_OK (the CALIBRATED identity contract held:'
CHURN_OK_RAW = r"""      echo "R424_A_CHURNSCORE_OK (the identity contract held BEHIND THE REPETITION GUARD: both
+ records coherent by the script-class bands AND non-repetitive
+ [dominance < 0.25, zlib ratio >= 0.10] + answer-identity + no run-to-cap -- the loaded attn+idx+mamba rows
+ preserved the ANSWER through the external path on a NON-REPETITIVE output;
+ the churn_class + rep_guard lines banked in markers.txt [two readers]; the KNOWN ANSWER figures banked as secondary
+ evidence)"
"""
CHURN_FAIL_PREFIX = '      echo "R424_A_CHURNSCORE: FAIL (the calibrated contract broke:'
CHURN_FAIL_RAW = r"""      echo "R424_A_CHURNSCORE: FAIL (the identity contract broke: read the churn_class +
+ rep_guard lines in markers.txt -- a SALAD or REPETITION class on p2 [or p1: the base itself, cross-read cell B
+ per the 2026-12-10 compare-test law] or an answer split or the 512 cap = RED; the r423 class was a REPETITION the
+ byte bands alone read coherent)"; GATE_FAIL=$((GATE_FAIL+1))
"""

# ---- THE MTP BLOCK (replaces the r423 MTP block whole; the three
# carried lines are byte-identical to the source's) ----
MTP_START = "# ---- THE MTP ACCEPTANCE DISCRIMINATOR GATE (r420 NEW; re-told r423: the\n"
MTP_END = ('    echo "R424_C_MTPACC: FAIL (the windows are too thin to discriminate -- '
           'never green over thin evidence; $MTPCLS)"; GATE_FAIL=$((GATE_FAIL+1))\n'
           "    ;;\nesac\n")
MTP_HEAD = r"""# ---- THE MTP ACCEPTANCE DISCRIMINATOR BEHIND THE REPETITION GUARD
# (r420 NEW; re-told r424: the marks bound the windows inside churn_cell;
# the class is a DECISION POINT cross-read against the round-trip verdict
# AND the repetition guard's class -- a draft trivially predicts a
# repeated token, so acceptance read on a REPETITIVE output is INFLATED,
# never a recovery [r423: 0.98 loaded acceptance on the uniform
# repetition string]. RECOVERED:CLEAN = the loaded path restored the
# draft's acceptance on a NON-REPETITIVE output; RECOVERED:REPETITION =
# the r423 class again (RED); an unreadable guard = RED (never green over
# an unread guard); DEGENERATE = the collapse persists; thin windows =
# never green) ----
MTPCLS=$(mtp_class "$D/spec_win_p1.txt" "$D/spec_win_p2.txt"
+ "$(( ${MTP_E1:-0} - ${MTP_S1:-0} ))" "$(( ${MTP_E2:-0} - ${MTP_S2:-0} ))" 2>&1 | tail -1)
printf '%s\n' "$MTPCLS" | tee -a "$D/markers.txt" >/dev/null
MTP_CLS_C=$(printf '%s\n' "$MTPCLS" | grep -o "class=[A-Z]*$" || true)
"""
REPG_A = r"""# ---- THE REPETITION GUARD, the independent reader (the two-reader law:
# the cell's own classifier carries the SAME definitions inside its
# unique region; this reader reads the raw pass files itself -- agreement
# is the record, a split is the hunt) ----
REPG=$(python3 -c 'import sys, zlib
"""
REPG_B = r"""def extract(line):
    s = line.rstrip("\n")
    i = s.find("FULL ")
    if i < 0:
        return ""
    s = s[i + 5:]
    q = chr(39)
    if s.startswith(q):
        s = s[1:]
    if s.endswith(q):
        s = s[:-1]
    return s
def text_of(path, tag):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                if ln.startswith(tag + " "):
                    return extract(ln)
    except OSError:
        pass
    return ""
t1 = text_of(sys.argv[1], "CHURN1_FULL")
t2 = text_of(sys.argv[2], "CHURN2_FULL")
d1, z1 = rep_guard(t1)
d2, z2 = rep_guard(t2)
if not t1 or not t2:
    cls = "UNREADABLE"
elif is_rep(t1) or is_rep(t2):
    cls = "REPETITION"
else:
    cls = "CLEAN"
print("rep_guard len_p1={} len_p2={} p1_dom={:.4f} p1_zr={:.4f} "
      "p2_dom={:.4f} p2_zr={:.4f} class={}".format(
          len(t1), len(t2), d1, z1, d2, z2, cls))' "$D/churn_pass1.out" "$D/churn_pass2.out" 2>&1
+ || true)
printf '%s\n' "$REPG" | tee -a "$D/markers.txt" >/dev/null
REP_CLS=$(printf '%s\n' "$REPG" | grep -o "class=[A-Z]*$" || true)
"""
# THE ROUND-TRIP CENSUS. The serve log prefixes every worker print with
# its (Worker_TPn pid=N) tag -- NO line-start anchor anywhere: every
# count is a substring count, the awk selector an index() test, the
# fields read BY NAME (never by position).
RT_CENSUS = r"""# ---- THE ROUND-TRIP CENSUS (the registry's lines from the merged serve
# log -- both TP workers; every line class counted and the classes
# summed against the line count: an UNCOUNTED line is a form this census
# cannot read = RED, never a silent shortfall. The serve log prefixes
# every worker print with its (Worker_TPn pid=N) tag -- NO line-start
# anchor anywhere: substring counts, an index() selector, fields read BY
# NAME. The bank: rt_lines.txt [every registry line] + rt_map.txt [the
# load + store lines in file order -- src= names each load's source
# store events + blocks; the pid= tag separates the two workers] +
# rt_line_lo.txt / rt_line_hi.txt / rt_arm_lo.txt / rt_arm_hi.txt [THE ARMED
# WINDOW's bounds + arm signals, taken by rt_boundary() inside churn_cell]) ----
docker exec $CNAME grep "\[r424rt\]" /root/serve_full.log > "$D/rt_lines.txt" 2>/dev/null || true
RT_ALL=$(grep -c "" "$D/rt_lines.txt" 2>/dev/null || true)
RT_STORE=$(grep -c "\[r424rt\] store si=" "$D/rt_lines.txt" 2>/dev/null || true)
RT_LOAD=$(grep -c "\[r424rt\] load li=" "$D/rt_lines.txt" 2>/dev/null || true)
RT_SKIP=$(grep -c "\[r424rt\] store skip" "$D/rt_lines.txt" 2>/dev/null || true)
RT_RTF=$(grep -c "\[r424rt\] RT-FAIL" "$D/rt_lines.txt" 2>/dev/null || true)
RT_EMPTY=$(grep -c "\[r424rt\] skip empty" "$D/rt_lines.txt" 2>/dev/null || true)
RT_UNF=$(( ${RT_ALL:-0} - ${RT_STORE:-0} - ${RT_LOAD:-0}
+ - ${RT_SKIP:-0} - ${RT_RTF:-0} - ${RT_EMPTY:-0} ))
RT_LPFX="[r424rt] load li="
RT_SPFX="[r424rt] store si="
rt_sum() {  # rt_sum <field> <line prefix> -> the summed value (index(), never a regex)
  awk -v k="$1=" -v p="$2" 'index($0, p) {
+ for (i = 1; i <= NF; i++) if (index($i, k) == 1) { split($i, a, "="); s += a[2] } }
+ END { print s + 0 }' "$D/rt_lines.txt" 2>/dev/null || true
}
RT_ROWS=$(rt_sum rows "$RT_LPFX")
RT_HITS=$(rt_sum hit "$RT_LPFX")
RT_MISS=$(rt_sum miss "$RT_LPFX")
RT_MZERO=$(rt_sum mzero "$RT_LPFX")
RT_MUNIQ=$(rt_sum muniq "$RT_LPFX")
RT_MOFF=$(rt_sum off_miss "$RT_LPFX")
RT_ZHIT=$(rt_sum zhit "$RT_LPFX")
RT_SRCN=$(rt_sum srcn "$RT_LPFX")
RT_SBHIT=$(rt_sum sbhit "$RT_LPFX")
RT_SZERO=$(rt_sum zero "$RT_SPFX")
{ grep "\[r424rt\] load li=" "$D/rt_lines.txt" 2>/dev/null || true
  grep "\[r424rt\] store si=" "$D/rt_lines.txt" 2>/dev/null || true
} > "$D/rt_map.txt"
echo "rt_census store=${RT_STORE:-NA}_of_${FM2_TOT:-NA}_fm2 load=${RT_LOAD:-NA}_of_${FM3_TOT:-NA}_fm3
+ rows=${RT_ROWS:-NA} hit=${RT_HITS:-NA}
+ miss=${RT_MISS:-NA} zero_miss=${RT_MZERO:-NA} distinct_miss=${RT_MUNIQ:-NA} off_miss=${RT_MOFF:-NA}
+ zero_hit=${RT_ZHIT:-NA} zero_stored=${RT_SZERO:-NA}
+ srcsum=${RT_SRCN:-NA} same_block_hit=${RT_SBHIT:-NA} skip=${RT_SKIP:-NA} rtfail=${RT_RTF:-NA} empty=${RT_EMPTY:-NA}
+ uncounted=${RT_UNF:-NA} lines=${RT_ALL:-NA}
+ (the content round trip across the external store: the attention-tier rows the registry saw)" | tee -a
+ "$D/markers.txt"
RTC=0
if [ "${RT_STORE:-x}" = "${FM2_TOT:-y}" ] && [ "${RT_LOAD:-x}" = "${FM3_TOT:-y}" ] && [ "${RT_STORE:-0}" -ge 1 ]
+ && [ "${RT_SKIP:-1}" = "0" ] && [ "${RT_RTF:-1}" = "0" ] && [ "${RT_EMPTY:-1}" = "0" ] && [ "${RT_UNF:-1}" = "0" ];
+ then RTC=1; fi
if [ "$RTC" = "1" ]; then
  echo "R424_C_RTCOUNT_OK (the registry saw EVERY transfer: rt store lines == the fm2 census AND rt load lines == the
+ fm3 census, zero skip / RT-FAIL / empty / uncounted lines
+ -- the identity verdict is non-vacuous; read the rt_census line in markers.txt)"
else
  echo "R424_C_RTCOUNT: FAIL (the registry did not see every transfer -- read the rt_census line + $D/rt_lines.txt:
+ store != fm2 or load != fm3 = a transfer without its registry line [cross-read the FM2/FM3 census];
+ skip>0 = a store without a frozen snapshot; rtfail>0 = the capture raised [read the RT-FAIL lines]; empty>0 = an
+ armed transfer with an empty valid set; uncounted>0 = a line form this census cannot read)";
+ GATE_FAIL=$((GATE_FAIL+1))
fi
RTM=0
if [ "$RTC" = "1" ] && [ "${RT_LOAD:-0}" -ge 1 ] && [ "${RT_MISS:-1}" = "0" ] && [ "${RT_MOFF:-1}" = "0" ]
+ && [ "${RT_HITS:-x}" = "${RT_ROWS:-y}" ] && [ "${RT_ROWS:-0}" -ge 1 ] && [ "$(( ${RT_HITS:-0} - ${RT_ZHIT:-0} ))"
+ -ge 1 ]; then RTM=1; fi
if [ "$RTM" = "1" ]; then
  echo "R424_C_RTMISS_OK (THE CONTENT ROUND TRIP IS IDENTITY at the armed attention tier: every loaded row HIT a row
+ this worker stored [$RT_HITS of $RT_ROWS over $RT_LOAD load events; $RT_ZHIT all-zero hits of $RT_SZERO all-zero
+ rows stored -- $(( ${RT_HITS:-0} - ${RT_ZHIT:-0} )) non-zero row identities],
+ zero misses, zero offset misses -- the external store handed back WHAT IT WAS GIVEN [PER PROCESS: R424_C_RTLINE
+ holds the per-request lineage]; SCOPE: idx + mamba tiers ride
+ other routes [a green registry NARROWS, never clears])"
else
  echo "R424_C_RTMISS: FAIL (THE WRONG-OBJECT CLASS AT THE STORE -- or a census the gate cannot read: miss>0 = rows
+ HANDED BACK THAT THIS PROCESS NEVER STORED [zero_miss = all-zero rows: unwritten memory; distinct_miss];
+ read $D/rt_lines.txt + $D/rt_map.txt: src= names each hit's store event + block]; off_miss>0 = non-zero hit rows
+ stored at ANOTHER intra-block position;
+ hit less than zero_hit+1 = the identity is VACUOUS (only all-zero rows matched: zeros stored, zeros returned); hit
+ != rows = a census/line-form drift; load=0 or the census not green = cross-read the rt_census line)";
+ GATE_FAIL=$((GATE_FAIL+1))
fi
"""
RT_LINEAGE = r"""# ---- THE LINEAGE GATE (the identity above is PER PROCESS: a row that
# ANOTHER request stored through the SAME worker also hits, at the same
# intra-block offset -- hit + offset alone cannot tell the probe's rows
# from anyone else's. THE ARMED WINDOW closes that false-green class
# with no threshold: rt_boundary lo ARMS the registry in the container
# right before pass 1 (the flag file rt_p1.on) and rt_boundary hi
# DISARMS it after; a store that sees the flag prints p1=1 and joins
# its rows to the armed set, and every load line counts the hits an
# armed store carried (p1n). A hit is the probe's OWN row iff an armed
# store carried it: p1 == hits (nonp1 == 0) -- a shared prompt-head row
# is carried by the probe's own store too. TWO READERS OF ONE WINDOW:
# both bounds also take the per-worker store-line count in the serve
# log (lo / hi), and the reader holds the armed store indices EQUAL to
# [lo, hi) per worker; a disagreement (wbad), an arm signal that did
# not read (sig=0: an arm file is not "1 idle" at lo / "0 idle" at hi:
# the flag never moved, or the lag path was still flowing at the drain
# cap) or a store sequence that is not the line ordinal (si == the line's ordinal among
# its worker's store lines: the boundary count and si are one number
# line) is UNREADABLE -- never a verdict. The first-store bracket
# smin..smax is a RECORD: early / late count the hits whose FIRST store
# lies outside the window (request-independent rows keep an older first
# store). Both bounds DRAIN first (the off-thread lag path idle: the
# store-line count holds still over 4 polls) -- a store queued by
# earlier traffic and executed inside the window would join another
# request's rows to the armed set. Fields are read in REVERSE token
# order -- the (Worker_TPn pid=N) prefix would otherwise answer to
# pid=. Classes: IDENTITY /
# FOREIGN / VACUOUS / UNREADABLE) ----
RTLINE=$(python3 -c 'import sys
def fld(line, key):
    for tok in reversed(line.split()):
        if tok.startswith(key + "="):
            try:
                return int(tok.split("=", 1)[1].rstrip(")"))
            except ValueError:
                return None
    return None
def rd(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return ""
bnd = {}
for path, slot in ((sys.argv[2], 0), (sys.argv[3], 1)):
    for ln in rd(path).splitlines():
        w = ln.split()
        if len(w) == 2:
            try:
                bnd.setdefault(int(w[1]), [None, None])[slot] = int(w[0])
            except ValueError:
                pass
alo = rd(sys.argv[4]).split()
ahi = rd(sys.argv[5]).split()
sig = alo[:2] == ["1", "idle"] and ahi[:2] == ["0", "idle"]
n_st = {}
armed = {}
seq_bad = loads = hits = p1 = nonp1 = early = late = unread = 0
smin_all = -1
smax_all = -1
ex = []
exw = []
for ln in rd(sys.argv[1]).splitlines():
    if "[r424rt] store si=" in ln:
        pid = fld(ln, "pid")
        si = fld(ln, "si")
        n_st[pid] = n_st.get(pid, 0) + 1
        if si is None or pid is None or si != n_st[pid] - 1:
            seq_bad += 1
        if fld(ln, "p1") == 1:
            armed.setdefault(pid, []).append(si)
    elif "[r424rt] load li=" in ln:
        loads += 1
        pid = fld(ln, "pid")
        hit = fld(ln, "hit")
        pn = fld(ln, "p1n")
        smin = fld(ln, "smin")
        smax = fld(ln, "smax")
        win = bnd.get(pid)
        if pid is None or hit is None or pn is None or smin is None or smax is None or win is None:
            unread += 1
        elif hit > 0:
            hits += hit
            if pn < 0 or pn > hit:
                unread += 1
            else:
                p1 += pn
                nonp1 += hit - pn
            if smin_all < 0 or smin < smin_all:
                smin_all = smin
            if smax > smax_all:
                smax_all = smax
            if win[0] is None or win[1] is None:
                unread += 1
            else:
                if smin < win[0]:
                    early += 1
                    ex.append(str(pid) + ":e" + str(smin))
                if smax >= win[1]:
                    late += 1
                    ex.append(str(pid) + ":l" + str(smax))
wbad = 0
for pid in sorted(n_st, key=str):
    lo, hi = bnd.get(pid, [None, None])
    a = sorted(x for x in armed.get(pid, []) if x is not None)
    if lo is None or hi is None:
        wbad += 1
        exw.append(str(pid) + ":wnobound")
        continue
    if a != list(range(lo, hi)):
        wbad += 1
        got = (str(a[0]) + "-" + str(a[-1])) if a else "none"
        exw.append(str(pid) + ":w" + got + "vs" + str(lo) + "-" + str(hi - 1))
if unread or seq_bad or wbad or not sig or not bnd or not loads:
    cls = "UNREADABLE"
elif hits == 0:
    cls = "VACUOUS"
elif nonp1:
    cls = "FOREIGN"
else:
    cls = "IDENTITY"
b = ",".join(str(p) + ":" + str(bnd[p][0]) + "-" + str(bnd[p][1]) for p in sorted(bnd, key=str))
print("rt_lineage window={} sig={} loads={} hits={} p1={} nonp1={} smin={} smax={} early={} late={} wbad={} ex={}
+ seq_bad={} unread={} lineage={}".format(b or "NA", int(sig), loads, hits, p1, nonp1, smin_all, smax_all,
+ early, late, wbad, exw[:3] + ex[:3], seq_bad, unread, cls))'
+ "$D/rt_lines.txt" "$D/rt_line_lo.txt" "$D/rt_line_hi.txt" "$D/rt_arm_lo.txt" "$D/rt_arm_hi.txt" 2>&1 || true)
printf '%s\n' "$RTLINE" | tee -a "$D/markers.txt" >/dev/null
RTLG=$(printf '%s\n' "$RTLINE" | grep -o "lineage=[A-Z]*$" || true)
RTLG_CLS=${RTLG#lineage=}; RTLG_CLS=${RTLG_CLS:-NA}
RTL=0
case "$RTC:$RTLG" in
  1:*"lineage=IDENTITY") RTL=1 ;;
esac
if [ "$RTL" = "1" ]; then
  echo "R424_C_RTLINE_OK (THE HITS ARE THE PROBE'S OWN ROWS: every hit was CARRIED by an ARMED pass-1 store event
+ [p1 == hits; the armed store indices == the store-line window at both bounds; the arm signal read 1 then 0]
+ [$RTLINE] -- no loaded row came from a store outside the probe's own pass 1; with R424_C_RTMISS this closes
+ THE CONTENT ROUND TRIP PER LINEAGE at the armed attention tier: stored-object == retrieved-object, THE PROBE'S
+ ROWS, across the external store)"
else
  echo "R424_C_RTLINE: FAIL (read the rt_lineage line in markers.txt: lineage=FOREIGN = hits an ARMED pass-1 store
+ did NOT carry [nonp1 > 0: a row another request stored through this same worker, or a row the probe's pass 1
+ never stored -- THE SAME-WORKER WRONG-OBJECT CLASS; rt_map.txt names each load + its sources; the record terms
+ early / late count the hits whose FIRST store lies outside the window]; lineage=VACUOUS = no hit at all
+ [cross-read R424_C_RTMISS]; UNREADABLE = the window did not read [sig=0: an arm file is not 1 idle at lo /
+ 0 idle at hi -- never reached, the flag did not move, or the lag path was still flowing at the drain cap;
+ wbad > 0: the armed store indices != the store-line counts at the bounds -- a store raced a bound, or a bound
+ file is missing; seq_bad > 0: si is not the line ordinal among its worker's store lines;
+ the rt_lineage_lo / rt_lineage_hi lines]; an empty class = the reader itself failed; RTCOUNT not green = never
+ evaluated over an unproven census)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
"""

MTP_CASE = r"""case "$MTP_CLS_C:$REP_CLS" in
  "class=RECOVERED:class=CLEAN")
    echo "R424_C_MTPACC_OK (the loaded path RESTORED the draft acceptance on a NON-REPETITIVE output -- the guard
+ CLEAN on both records [$REPG]; the r420 0-of-1536 collapse did not reproduce on this leg
+ [consistent with the wrong-slot-plan cause; ONE leg, cross-read the r421 walk gate + the round_trip verdict];
+ $MTPCLS)"
    ;;
  "class=RECOVERED:class=REPETITION")
    echo "R424_C_MTPACC: FAIL (REP-INFLATED -- acceptance read on a REPETITIVE output: a draft trivially predicts a
+ repeated token, so the rate is never a recovery; the r423 class [$REPG];
+ cross-read the round_trip verdict: IDENTITY moves the hunt past the store; $MTPCLS)"; GATE_FAIL=$((GATE_FAIL+1))
    ;;
  "class=RECOVERED:"*)
    echo "R424_C_MTPACC: FAIL (GUARD-UNREADABLE -- the repetition guard returned no class [$REPG]; never green over
+ an unread guard; $MTPCLS)"; GATE_FAIL=$((GATE_FAIL+1))
    ;;
  "class=DEGENERATE:"*)
    echo "R424_C_MTPACC: FAIL (the acceptance collapse PERSISTED over the corrected slot plan -- cross-read the r421
+ gates: a correct walk + DEGENERATE = a NEW class [the load path breaking the draft by a mechanism beyond the slot
+ plan
+ -- the next hunt's input]; a wrong walk = the fix never engaged live; $MTPCLS)"; GATE_FAIL=$((GATE_FAIL+1))
    ;;
  *)
    echo "R424_C_MTPACC: FAIL (the windows are too thin to discriminate -- never green over thin evidence; $MTPCLS)";
+ GATE_FAIL=$((GATE_FAIL+1))
    ;;
esac
"""

# ---- THE LEDGER ----
L1_START = ("# ---- THE HYPOTHESIS LEDGER (r423: the r421 wrong-slot-plan fix at the\n"
            "# live seam -- each verdict DERIVED from this leg's own counts -- the\n"
            "# bank's primary record; the docs re-tell reads it verbatim) ----\n")
L1_NEW = r"""# ---- THE HYPOTHESIS LEDGER (r424: the content round trip across the
# external store + the MTP acceptance behind the repetition guard, on
# the r423-fixed slot plan -- each verdict DERIVED from this leg's own
# counts -- the bank's primary record; the docs re-tell reads it
# verbatim) ----
"""
L2_START = ('case "$MTP_CLS_C" in\n'
            '  "class=RECOVERED")\n'
            '    MTV="RECOVERED (the loaded pass restored the draft acceptance -- the r420 '
            '0-of-1536 collapse did not reproduce on this leg; consistent with the '
            'wrong-slot-plan cause, ONE leg)"\n')
L2_END = '  *)\n    MTV="UNRESOLVED (thin windows)"\n    ;;\nesac\n'
L2_NEW = r"""if [ "$RTC" = "1" ] && [ "$RTM" = "1" ] && [ "$RTL" = "1" ]; then
  RTV="IDENTITY (every loaded row HIT the stored rows -- $RT_HITS of $RT_ROWS over $RT_LOAD load events, zero misses,
+ zero offset misses; zero_hit=$RT_ZHIT of $RT_SZERO all-zero rows stored [the non-zero identity count $((
+ ${RT_HITS:-0} - ${RT_ZHIT:-0} ))]; lineage=IDENTITY [every hit CARRIED by an ARMED pass-1 store event: the
+ probe's rows, not another request's]; SCOPE the armed TWO_HS attention tier ONLY [the idx + mamba
+ tiers ride other routes]:
+ the external store handed back WHAT IT WAS GIVEN at that tier -- the hunt moves to the other tiers + the consumer
+ side [the r409b set]; srcsum=$RT_SRCN same_block_hit=$RT_SBHIT)"
elif [ "$RTC" = "1" ] && [ "$RTM" = "1" ]; then
  RTV="FOREIGN-LINEAGE (every loaded row HIT + zero offset misses BUT $RTLG_CLS: hits no ARMED pass-1 store
+ carried [nonp1 > 0 in the rt_lineage line] -- THE SAME-WORKER WRONG-OBJECT CLASS: content this process
+ stored, but NOT the probe's [another request's rows]; read the rt_lineage line + rt_map.txt)"
elif [ "$RTC" = "1" ]; then
  RTV="BROKEN (misses=$RT_MISS of rows=$RT_ROWS over $RT_LOAD load events [zero_miss=$RT_MZERO
+ distinct_miss=$RT_MUNIQ off_miss=$RT_MOFF zero_hit=$RT_ZHIT] -- THE WRONG-OBJECT CLASS AT THE STORE:
+ rows handed back that this process never stored [zero_miss = all-zero rows: unwritten memory] or restored at
+ another intra-block offset; read rt_map.txt [src= names each hit's store event + block])"
else
  RTV="UNRESOLVED (the rt census not green: store=$RT_STORE/$FM2_TOT load=$RT_LOAD/$FM3_TOT skip=$RT_SKIP
+ rtfail=$RT_RTF empty=$RT_EMPTY uncounted=$RT_UNF -- no identity verdict over an unread registry)"
fi
case "$MTP_CLS_C:$REP_CLS" in
  "class=RECOVERED:class=CLEAN")
    MTV="RECOVERED-CLEAN (the loaded pass restored the draft acceptance on a NON-REPETITIVE output -- consistent with
+ the wrong-slot-plan cause, ONE leg; cross-read the round_trip verdict)"
    ;;
  "class=RECOVERED:class=REPETITION")
    MTV="REP-INFLATED (acceptance read on a REPETITIVE output -- a draft trivially predicts a repeated token; the
+ r423 class again: never a recovery)"
    ;;
  "class=RECOVERED:"*)
    MTV="GUARD-UNREADABLE (the repetition guard returned no class -- never green over an unread guard)"
    ;;
  "class=DEGENERATE:"*)
    MTV="DEGENERATE (the collapse persists over the corrected plan -- a NEW class beyond the slot plan: the next
+ hunt's input)"
    ;;
  *)
    MTV="UNRESOLVED (thin windows)"
    ;;
esac
"""
L3_OLD = ('  HELD_TXT="the p2-SALAD class CLOSED by the r421 fix"\n'
          '  OPEN_TXT="with the slot plan FIXED the r409b consumer set re-opens on real evidence"\n')
L3_NEW = r"""  HELD_TXT="held behind the repetition guard -- the r420 p2-SALAD class and the r423 p2-REPETITION class
+ both absent; cross-read the round_trip verdict"
  OPEN_TXT="with the slot plan FIXED -- cross-read the round_trip verdict: IDENTITY moves the hunt to the idx/mamba
+ tiers + the consumer side [the r409b set]; BROKEN is the wrong-object class at the store; FOREIGN-LINEAGE is
+ the same-worker wrong-object class [another request's rows through this worker: the hunt stays at the lookup
+ key lineage]"
"""
L4_OLD = '    IDV="HELD (p2 coherent + answer-identity + no run-to-cap -- $HELD_TXT)"\n'
L4_NEW = '    IDV="HELD (p2 coherent [byte bands + NO repetition] + answer-identity + no run-to-cap -- $HELD_TXT)"\n'
L5_PREFIX = 'echo "r424_hypotheses: slot_plan='
L5_RAW = r"""echo "r424_hypotheses: slot_plan=$SPV | round_trip=$RTV | lineage=${RTLG:-lineage=NA} |
+ mtp_acceptance=$MTV | identity_contract=$IDV |
+ fm2_postread=clean_${FM2_CLN:-NA}_concurrent_writer_${FM2_N3B:-NA}_of_${FM2_TOT:-NA}" | tee -a "$D/markers.txt"
"""
RECORD_OLD = 'churn_cum_c=${CHURN_CUM_C:-NA} (the seam-fidelity cross-check record)" | tee -a "$D/markers.txt"\n'
RECORD_NEW = ('churn_cum_c=${CHURN_CUM_C:-NA} rt_store=${RT_STORE:-NA}_rt_load=${RT_LOAD:-NA}'
              '_rt_hit=${RT_HITS:-NA}_rt_miss=${RT_MISS:-NA} '
              '_rt_zhit=${RT_ZHIT:-NA} zero_stored=${RT_SZERO:-NA} rt_lineage=${RTLG_CLS} '
              '(the seam-fidelity cross-check record)" | tee -a "$D/markers.txt"\n')
VERDICT_OLD = "_mtp=${MTP_CLS_C:-NA}_seat_instance_"
VERDICT_NEW = ("_mtp=${MTP_CLS_C:-NA}_rep=${REP_CLS:-NA}_rt_hit_${RT_HITS:-NA}_rt_miss_${RT_MISS:-NA}"
               "_rt_rows_${RT_ROWS:-NA}_rt_zhit_${RT_ZHIT:-NA}_rt_store_${RT_STORE:-NA}"
               "_rt_load_${RT_LOAD:-NA}_rt_lineage_${RTLG_CLS}_seat_instance_")
NEXT_GREEN_PREFIX = '  echo "R424_NEXT: the GREEN close-out through THE GATED LANDING TOOL'
NEXT_GREEN_RAW = r"""  echo "R424_NEXT: the GREEN close-out through THE GATED LANDING TOOL (pull, bank, VERDICT +
+ SHA256SUMS + born-redaction [the serve log carries the address classes -- the STAGED leak_sweep re-run is the
+ arbiter]
+ + the bank-time two-reader recounts over rt_lines.txt / rt_map.txt / rt_line_lo.txt / rt_line_hi.txt / rt_arm_lo.txt
+ / rt_arm_hi.txt / r421_boot_lines.txt / r421_lines.txt / fm_capture_lines.txt + the docs re-tells with the span
+ law + the freeze chain) -- THE LEG'S DELIVERABLES:
+ THE CONTENT ROUND-TRIP VERDICT (stored-object == retrieved-object at the armed attention tier: every loaded row
+ HIT, zero misses, zero offset misses -- the r423 verdict's ONE unproven link CLOSED at that tier) + THE LINEAGE
+ VERDICT (every hit CARRIED by an ARMED pass-1 store event: the probe's rows, never another request's -- the
+ false-green class hit + offset alone pass)
+ + THE IDENTITY CONTRACT HELD BEHIND THE GUARD (both records coherent AND non-repetitive + answer-identity + no
+ run-to-cap) + THE MTP DISCRIMINATOR CLEAN (acceptance restored on a NON-REPETITIVE output) + the r421 gates + the FM
+ census carried
+ -- then r425: the dense qwen3.8 + gemma walk-line gate on p74t (the hook attaches on EVERY model -- never assumed),
+ then the frozen-snapshot compare, then the EXTHR window-accounting capture point + the MIX1 CPU-LRU class,
+ then the per-lane LMC matrix (fp8/mxfp8/mxfp4/mxk8v4), then the dense qwen3.8 churn-cell load proof, then the NEW
+ gemma LMC leg, then the multimodal + compile-lane rungs, P7.8 the faces battery (the pre-upgrade baseline),
+ P8 the v0.33.0 base upgrade (P8.0-P8.6), P7.8b the professionalization sweep, P7.9 cert (the WIDENED all-models
+ precondition, ON THE UPGRADED BASE), P7.10 the docs-currency final phase (the LAST phase)"
"""
NEXT_RED_PREFIX = '  echo "R424_NEXT: read the corpora FIRST -- $D/probeproof.txt'
NEXT_RED_RAW = r"""  echo "R424_NEXT: read the corpora FIRST -- $D/rtproof.txt [the rt registry's preflight proof] +
+ $D/probeproof.txt [the vehicle preflight proof] + $D/markers.txt [the r421_boot_census + fmwrap_seat + r421_census +
+ fm_census + fmreg_census
+ + unreg_census + the mtp marks + the discriminator line + the rep_guard line + the rt_census line + the
+ rt_lineage + rt_lineage_lo + rt_lineage_hi lines +
+ r424_hypotheses ledger + the r43_presence_c record + the cellC_record] + $D/rt_lines.txt + $D/rt_map.txt +
+ $D/rt_line_lo.txt + $D/rt_line_hi.txt + $D/rt_arm_lo.txt + $D/rt_arm_hi.txt +
+ $D/r421_boot_lines.txt
+ + $D/r421_lines.txt + $D/fm_capture_lines.txt + $D/serveC_final.log + $D/spec_win_p1.txt + $D/spec_win_p2.txt +
+ $D/churn_pass1.out + $D/churn_pass2.out + $D/load_event_lines.txt + $D/bootC.txt -- the honest decomposition:
+ an RTPROOF REFUSAL = the shipped bytes (fix + re-ship, no boot happened); the RTCOUNT FAIL = the registry did not
+ see every transfer (read the rt_census line: skip>0 = stores without a frozen snapshot; rtfail>0 = the capture
+ raised [read the RT-FAIL lines];
+ uncounted>0 = a line form this census cannot read; load != the fm3 census = cross-read the FM3 census); the RTMISS
+ FAIL = THE WRONG-OBJECT CLASS AT THE STORE (miss>0 = rows HANDED BACK THAT THIS PROCESS NEVER STORED [zero_miss =
+ all-zero rows: unwritten memory; distinct_miss];
+ read rt_map.txt: src= names each hit's store event + block]; off_miss>0 = hit rows stored at ANOTHER intra-block
+ position; hit != rows = a census/line-form drift); the RTLINE FAIL = FOREIGN-LINEAGE [hits no armed pass-1
+ store carried: another request's rows through the same worker -- read the rt_lineage line + rt_map.txt; the
+ hunt stays at the lookup key lineage] / VACUOUS / UNREADABLE [the window did not read: sig / wbad / seq_bad;
+ the rt_lineage_lo + rt_lineage_hi lines]; the RTMISS + RTLINE green with a RED outcome =
+ the round trip is content-IDENTITY at the attention tier, the probe's own rows,
+ and the corruption sits PAST it [the idx/mamba tiers or the consumer side -- the frozen-snapshot compare is the
+ next instrument]; the MTPACC REP-INFLATED = the r423 class again; the MTPACC GUARD-UNREADABLE = the guard's own
+ reader failed (read the rep_guard line);
+ the CHURNSCORE RED = a SALAD or REPETITION class on p2 [or p1: the base itself, cross-read cell B per the
+ 2026-12-10 compare-test law] or an answer split or the 512 cap; the R421HOOK / R421WALK / R421QUIET FAIL = the hook,
+ the walk source, a pre-fix class (the r423 record);
+ the FM2/FM3 FAIL = the seam itself on the TRUE readbacks; the KVFMT/FORM/XFER presence FAIL = the fix never
+ engaged; the SEEDDROP/SEEDGUARD/EXTHR/traceback/RAM/KHEALTH classes carry the r394i capture points;
+ a boot death = the overlay/mount class or the r421 fail-loud raise (the preflight md5 + the knob + the serve
+ traceback), fix, re-leg (the honest record; the capture points name the class)"
"""


# ---- THE RUNNER DERIVATION ------------------------------------------------
# the r420 proof preflight's docker block: a derivation SOURCE (its
# shell-quoting form is the source's bytes -- never retyped)
DOCKER_START = "docker run --rm --network none \\\n"
DOCKER_END = 'if grep -q "^R420_PROBEPROOF_OK" "$D/probeproof.txt" 2>/dev/null; then\n'
TRI_START = 'R=$(ssh "$RIG" "md5sum $DST/r420_probeproof_p74s.py'
TRI_END = 'local=$PROOF_MD5"; exit 1; }\n'
# the never-called mixed sibling's classifier: the region whose bytes must
# not move (the cell's own classifier edits live in ITS unique region)
PYMIX_S = "  PYMIX=$(python3 -c 'import sys, unicodedata\n"
PYMIX_E = 'sys.exit(0 if ok else 1)\' "$P1C_MX" "$MIX2C" "$CT2" mix_class 2>&1 || true)\n'


def block_extract(text, start, end, what):
    """The region from the START anchor through the END anchor, both
    inclusive (start exactly once in the text; end exactly once in the
    tail after it) -- a derivation SOURCE, never an anchor to replace."""
    n = text.count(start)
    if n != 1:
        _die(f"{what}: extract start count={n} expect=1: {start[:60]!r}")
    i = text.index(start)
    tail = text[i + len(start):]
    m = tail.count(end)
    if m != 1:
        _die(f"{what}: extract end count={m} expect=1 in the tail: {end[:60]!r}")
    return text[i:i + len(start) + tail.index(end) + len(end)]


def rt_docker_block(body, report):
    """The r420 proof preflight's docker block (its docker run line through
    its grep -q line) re-derived for the rt proof: the r416 mount + the
    r416 arguments removed, the script + the proof names swapped. Every
    swap count-asserted; -> the block (it ends with the `if grep ...; then`
    line -- the caller appends the then/else arms)."""
    blk = block_extract(body, DOCKER_START, DOCKER_END, "the r420 proof preflight")
    blk = swap(blk, '  -v "$R416_DET":/tmp/r416.py:ro \\\n', "", 1)
    blk = swap(blk, "/tmp/x.py", "/tmp/rt.py", 2)
    blk = swap(blk, '"$PROOF":/tmp/rt.py:ro', '"$RTPROOF":/tmp/rt.py:ro', 1)
    # the r416 arguments go together with the single quote that opened
    # their segment: the single-quoted command still ENDS on the md5
    # argument and the host redirect still sits on the continued line (the
    # source's own quoting form -- a quote left open would swallow it)
    blk = swap(blk, "' --r416 /tmp/r416.py --r416-md5 '\"$R416_DET_MD5\"", "", 1)
    blk = swap(blk, "probeproof.txt", "rtproof.txt", 3)
    blk = swap(blk, "^R420_PROBEPROOF_OK", "^R424_RTPROOF_OK", 1)
    for stale in ("r416", "x.py", "$PROOF", "PROBEPROOF"):
        if stale in blk:
            _die(f"the rt proof's docker block carries a stale token {stale!r}")
    # the quoting-form witness on the command line: exactly one `'"`
    # junction + two double quotes, and the tail byte-exact (the single-
    # quoted command ENDS on the md5 argument; the redirect is the next line)
    cmdl = [ln for ln in blk.split("\n") if ln.startswith("  'SP=")]
    if (len(cmdl) != 1 or cmdl[0].count('"') != 2 or cmdl[0].count("'\"") != 1
            or not cmdl[0].endswith("--overlay-md5 '\"$OVERLAY_DET_MD5\" \\")):
        _die("the rt proof's docker block lost the source's quoting form")
    if not blk.endswith('if grep -q "^R424_RTPROOF_OK" "$D/rtproof.txt" 2>/dev/null; then\n'):
        _die("the rt proof's docker block does not end on its grep -q line")
    report.append(f"    the rt proof's docker block: the r420 proof preflight's own "
                  f"{blk.count(chr(10))} lines, 6 count-asserted swaps")
    return blk


def derive_runner(src, body_src, mapping, used, report):
    """The r424 runner: the banked r423 as-run BODY (from `set -uo
    pipefail`) through the six count-asserted id swaps, then the
    count-asserted anchor / block / line / region edits; the header is the
    filled HEADER_RAW. `mapping` gains the derived docker block. -> the
    full text (header + body)."""
    body = body_src

    # ---- the count-asserted id swaps (longest-first) ----
    body = swap(body, "R423_", "R424_", 130)
    body = swap(body, "p77_r423_lmc_cellc", "p77_r424_lmc_cellc", 1)
    body = swap(body, "$R/r423/", "$R/r424/", 6)
    body = swap(body, "tools/ar/r420_overlays/r420_probe_det.py",
                "tools/ar/r424_overlays/r424_rt_probe_det.py", 1)
    body = swap(body, "r420_probe_det.py", "r424_rt_probe_det.py", 1)
    body = swap(body, "r423_hypotheses", "r424_hypotheses", 4)
    swapped = body  # the carried functions' reference: the source + the id swaps

    def B(const):
        return fill(U(const), mapping, used)

    # ---- the vehicles + their pins + the rt proof preflight (the docker
    # block is derived BEFORE the preflight is inserted: the source's
    # docker run line is unique until then) ----
    body = block_replace(body, VEHICLE_START, VEHICLE_END, B(VEHICLE_BLOCK),
                         "the vehicle block")
    body = replace_once(body, PROOF_PIN_OLD, B(PROOF_PIN_NEW), "the rt proof pin")
    mapping["RT_DOCKER"] = rt_docker_block(body, report)
    body = replace_once(body, RT_PREFLIGHT_AT, B(RT_PREFLIGHT) + RT_PREFLIGHT_AT,
                        "the rt proof preflight")

    # ---- cell C: the comment, the BEGIN lines, the classifier, the score ----
    if len(CELLC_TITLE) != 80:
        _die(f"the CELL C title is {len(CELLC_TITLE)} columns, want 80")
    body = block_replace(body, CELLC_START, CELLC_END, CELLC_TITLE + "\n" + CELLC_BODY,
                         "the CELL C comment")
    body = line_replace(body, 'echo "R424_CELLC_BEGIN (the FM2/FM3 byte-fidelity probe boot:',
                        one(CELLC_BEGIN_RAW), "the CELLC_BEGIN echo")
    body = line_replace(body, 'echo "R424_LMC_BEGIN ', one(BEGIN_RAW), "the BEGIN echo")
    body = edit_region(body, PYOUT_START, PYOUT_END, PYOUT_EDITS, "the cell's own classifier")
    body = line_replace(body, CHURN_OK_PREFIX, one(CHURN_OK_RAW), "the CHURNSCORE_OK echo")
    body = line_replace(body, CHURN_FAIL_PREFIX, one(CHURN_FAIL_RAW), "the CHURNSCORE FAIL echo")

    # ---- the armed window: rt_boundary() defined before churn_cell,
    # called twice inside it (lo sets the arm signal right before pass 1,
    # hi clears it after; both take the per-worker store-line count --
    # the window the lineage gate holds the armed store indices equal
    # to) ----
    body = replace_once(body, RT_BOUNDARY_AT, U(RT_BOUNDARY_FN_RAW) + RT_BOUNDARY_AT,
                        "the armed-window function")
    body = replace_once(body, RT_BOUND_LO_OLD, RT_BOUND_LO_NEW + RT_BOUND_LO_OLD,
                        "the armed window's lower bound")
    body = replace_once(body, RT_BOUND_HI_OLD, RT_BOUND_HI_OLD + RT_BOUND_HI_NEW,
                        "the armed window's upper bound")

    # ---- the MTP block, replaced whole: the discriminator behind the
    # guard + the guard's independent reader + the round-trip census + the
    # lineage gate (it reads the container's serve log -- BEFORE the corpus
    # bank's docker rm) ----
    body = block_replace(
        body, MTP_START, MTP_END,
        U(MTP_HEAD) + U(REPG_A) + REP_DEFS + U(REPG_B) + U(RT_CENSUS) + U(RT_LINEAGE)
        + U(MTP_CASE),
        "the MTP block")

    # ---- the ledger + the record / verdict / NEXT lines ----
    body = replace_once(body, L1_START, L1_NEW, "the ledger comment")
    body = block_replace(body, L2_START, L2_END, U(L2_NEW), "the ledger's MTP verdict")
    body = replace_once(body, L3_OLD, U(L3_NEW), "the ledger's held/open texts")
    body = replace_once(body, L4_OLD, L4_NEW, "the ledger's identity verdict")
    body = line_replace(body, L5_PREFIX, one(L5_RAW), "the ledger line")
    body = replace_once(body, RECORD_OLD, RECORD_NEW, "the cellC_record rt terms")
    body = swap(body, VERDICT_OLD, VERDICT_NEW, 2)
    body = line_replace(body, NEXT_GREEN_PREFIX, one(NEXT_GREEN_RAW), "the GREEN NEXT")
    body = line_replace(body, NEXT_RED_PREFIX, one(NEXT_RED_RAW), "the RED NEXT")

    # ---- the carried-verbatim witnesses ----
    carried = [ln for ln in U(MTP_HEAD).split("\n") if ln.strip()][-3:]
    for ln in carried:
        if body_src.count(ln) != 1 or body.count(ln) != 1:
            _die(f"a carried MTP line is not the source's bytes: {ln[:70]!r}")
    for fn in ("churn_cell_mixed", "mtp_class"):
        # byte-identical to the source AFTER the id swaps (untouched regions)
        if shell_fn(body, fn) != shell_fn(swapped, fn):
            _die(f"the carried function {fn}() moved")

    # churn_cell() HOLDS the cell's classifier region + the two score-echo
    # lines (the edits above land inside it) + the two armed-window calls:
    # byte-identical to the source with exactly those pieces excised
    def drop_line(t, prefix):
        lines = t.split("\n")
        hits = [i for i, ln in enumerate(lines) if ln.startswith(prefix)]
        if len(hits) != 1:
            _die(f"the churn_cell witness: line prefix hits={len(hits)} want 1: {prefix[:50]!r}")
        del lines[hits[0]]
        return "\n".join(lines)

    def excised(fn_text, start, okp, failp, extra=()):
        t = block_replace(fn_text, start, PYOUT_END, "", "the classifier region")
        for prefix in extra:
            t = drop_line(t, prefix)
        return drop_line(drop_line(t, okp), failp)

    new_ok = '      echo "R424_A_CHURNSCORE_OK (the identity contract held BEHIND'
    new_fail = '      echo "R424_A_CHURNSCORE: FAIL (the identity contract broke:'
    new_c = excised(shell_fn(body, "churn_cell"), PYOUT_START.replace(
        "unicodedata\n", "unicodedata, zlib\n"), new_ok, new_fail,
        (RT_BOUND_LO_NEW[:-1], RT_BOUND_HI_NEW[:-1]))
    old_c = excised(shell_fn(swapped, "churn_cell"), PYOUT_START,
                    CHURN_OK_PREFIX, CHURN_FAIL_PREFIX)
    if new_c != old_c:
        _die("churn_cell() moved outside its classifier region + the two score echoes "
             "+ the two armed-window calls")
    for needle, repl in PYOUT_EDITS:
        # the old text survives in the twin (x1) and inside any repl that
        # keeps it as its own head (an edit that only ADDS lines)
        want_old = 1 + sum(1 for _, r in PYOUT_EDITS if needle in r)
        if body.count(needle) != want_old or body.count(repl) != 1:
            _die(f"the classifier edit {needle[:40]!r}: old count={body.count(needle)} "
                 f"new count={body.count(repl)} want {want_old}/1 (the twin keeps its bytes)")
    if block_extract(body, PYMIX_S, PYMIX_E, "the mixed sibling's classifier") \
            != block_extract(body_src, PYMIX_S, PYMIX_E, "the mixed sibling's classifier"):
        _die("the never-called mixed sibling's classifier moved")
    if body.count("churn_cell_mixed") != 1:
        _die("the mixed sibling is no longer never-called")
    report.append(f"    the carried-verbatim witnesses: {len(carried)} MTP lines + 2 untouched "
                  "functions + churn_cell byte-identical outside its classifier region + the two "
                  f"score echoes + the 2 armed-window calls + {len(PYOUT_EDITS)} classifier edits "
                  "[old x1 in the twin, new x1] + the mixed sibling's classifier byte-identical")

    # ---- the header ----
    header = fill(U(HEADER_RAW), mapping, used)
    for const in (PIN_P74T, PIN_P74S, PIN_P74R, PIN_P74Q, PIN_P74P, KIT_MD5_R421,
                  HOOK_MD5_R421, PLAT_MD5_R421, DET_MD5_R418, XFER_MD5_R418, HMA_MD5,
                  SERVE_MD5, SERVE_BAK_MD5, R416_MD5, PROOF_MD5, mapping["OVMD5"], RTP_MD5):
        if header.count(const[:8]) != 1:
            _die(f"the header short-form pin {const[:8]} count={header.count(const[:8])} want 1")
    if header.count(SRC_MD5) != 1:
        _die("the header's source-md5 pin count != 1")
    if header.count("'nohup setsid bash") != 1 or "2>&1 < /dev/null &' < /dev/null" not in header:
        _die("the header's launch recipe is not the single r423-form launch line")

    text = header + body
    if "\r" in text:
        _die("CR bytes in the derived runner")
    if "\n+" in text:
        _die("a line starting with the + continuation marker survived in the runner")
    stray = plus_law(text, body_src, PYOUT_EDITS)
    if stray:
        _die(f"indented + continuation markers survived in the runner, unaccounted: "
             f"{len(stray)} (first {stray[0][:60]!r})")
    report.append(f"    the indented-marker law: {len(IND_PLUS.findall(text))} python "
                  "continuations survive, every one carried by the source body or a "
                  "classifier edit text; zero from a U'd block")
    if "@@" in text:
        _die("an unresolved @@PLACEHOLDER@@ survived in the runner")
    return text


LAUNCH_ECHO_PREFIX = 'echo "  ssh <user>@<rig-host> '


def launch_recipe(ssrc, report):
    """The runner header's launch recipe line, DERIVED from the ship
    tool's OWN tail echo (the exact command the ship prints) with $LEGDIR
    expanded to the ship's own value and the leg ids swapped -- never a
    second typing of the launch line (the ssh-ship-race law's exact form)."""
    leg = re.search(r"^LEGDIR=(\S+)\n", ssrc, re.M)
    tails = [ln for ln in ssrc.split("\n") if ln.startswith(LAUNCH_ECHO_PREFIX)]
    if leg is None or len(tails) != 1 or not tails[0].endswith("' < /dev/null\""):
        _die("the ship tool's launch echo / LEGDIR line not found exactly once")
    cmd = tails[0][len('echo "'):-1]
    cmd = swap(cmd, "$LEGDIR", leg.group(1), 1)
    cmd = swap(cmd, "p77_r423_lmc_cellc", "p77_r424_lmc_cellc", 1)
    cmd = swap(cmd, "r423_lmc_cellc_p74t.sh", "r424_lmc_cellc_p74t.sh", 1)
    report.append("    the header's launch recipe: the ship tool's own tail echo, $LEGDIR expanded")
    return "#   " + cmd.strip()


# ---- THE SHIP TOOL BLOCKS (derived from the tracked r423 ship tool) ----
SHIP_INTRO_OLD = "ship the r423 LIVE cell-C re-leg tool set to\n"
SHIP_INTRO_NEW = "ship the r424 LIVE cell-C content round-trip leg tool set to\n"
SHIP_OVERLAY_OLD = """#   - the r420 probe overlay (r420_probe_det.py: BYTE-IDENTICAL to the
#     r420 leg's vehicle -- the committed r418 detector bytes + the
#     appended SEAT-FIXED + REGISTERED-READBACK capture block) --
#     container-layer bind, the image bytes never touched
"""
SHIP_OVERLAY_NEW = """#   - the r424 rt probe overlay (tools/ar/r424_overlays/
#     r424_rt_probe_det.py: DERIVED from the r420 vehicle -- the
#     committed r418 detector bytes + the appended SEAT-FIXED +
#     REGISTERED-READBACK capture block BYTE-IDENTICAL + ONE inserted
#     call at the fm print seat + the APPENDED content round-trip
#     registry; a PURE insertion, zero minus lines in its derivation
#     diff) -- container-layer bind, the image bytes never touched
"""
SHIP_RTPROOF_AT = """#     FAIL = REFUSAL, no live leg on a broken vehicle)
"""
SHIP_RTPROOF_NEW = SHIP_RTPROOF_AT + """#   - the rt registry's offline CPU proof (r424_rtproof.py: the same
#     transient recipe -- docker run --rm --network none, NO engine boot,
#     NO GPU -- the registry on the image's own torch (CPU): the line
#     forms, the HIT arm, the deliberate-miss control, the mixed-lineage
#     + the zero-row + THE ARMED-WINDOW arms; it prints ITS OWN
#     R424_RTPROOF_OK marker, which the runner greps by that name; a
#     FAIL = REFUSAL, no live leg on an unreadable registry)
"""
SHIP_RUNNER_OLD = """#     from the banked r420 as-run: the churn cell VERBATIM + the r421
#     slot-plan gates [R421HOOK / R421WALK / R421QUIET + the zero
#     null-block label terms] + the FM overlay under the CORRECTED
#     census law + the score-level identity contract + the MTP
#     acceptance discriminator + the r423_hypotheses ledger)
"""
SHIP_RUNNER_NEW = """#     from the banked r423 as-run: the churn cell VERBATIM + the r421
#     slot-plan gates + the FM census under the corrected law + THE
#     CONTENT ROUND-TRIP CENSUS and its three gates [RTCOUNT / RTMISS /
#     RTLINE -- the content identity AND the probe's own lineage] + THE
#     REPETITION GUARD (two readers) + the identity contract behind the
#     guard + the MTP discriminator behind the guard + the
#     r424_hypotheses ledger)
"""
SHIP_SRCD_OLD = ("(over the tracked r420 ship tool, md5\n"
                 "# 87dfe04227c612e9726f4f088bf8e4c2)")
SHIP_SRCD_NEW = ("(over the tracked r423 ship tool, md5\n# " + SHIP_SRC_MD5 + ")")
SHIP_BANNER_PREFIX = 'echo "== r423 live cell-C ship'
SHIP_BANNER = (
    'echo "== r424 live cell-C ship (the r420 vehicle + ONE ADDITION: the r424 rt probe overlay '
    '[the committed r420 probe bytes + the APPENDED round-trip registry] + the r416 control + the '
    'r420 proof + the rt proof + the derived runner carrying the r421 gates and the round-trip '
    'census; the p74t image UNTOUCHED)"')
SHIP_FILES_OLD = ("(4 files: the overlay $OVERLAY_MD5 + the r416 control $R416_MD5 + the proof "
                  "$PROOF_MD5 + the runner $RUNNER_MD5)")
SHIP_FILES_NEW = ("(5 files: the overlay $OVERLAY_MD5 + the r416 control $R416_MD5 + the r420 proof "
                  "$PROOF_MD5 + the rt proof $RTPROOF_MD5 + the runner $RUNNER_MD5)")
SHIP_PREFLIGHT_OLD = "the runner runs the offline CPU proof preflight itself:"
SHIP_PREFLIGHT_NEW = ("the runner runs BOTH offline CPU proof preflights itself [the r420 vehicle "
                      "proof + the rt registry proof]:")


def derive_ship(ssrc, out_md5, ov_md5, report):
    """The ship tool: the tracked r423 ship tool through the count-asserted
    id swaps (the pgrep BRACKET class first -- the r423 lesson: a rename
    swap cannot see a token hidden by a bracket class), the rt proof added
    to the committed-clean set / the local md5s / the scp set / the rig-side
    md5 verify (each line the r420 proof's OWN line, re-derived), the header
    bullets, the banner, the tail. -> the full text."""
    cut = ssrc.index("set -euo pipefail")
    hdr, sbody = ssrc[:cut], ssrc[cut:]

    # ---- the header: the renames, then the bullets ----
    hdr = swap(hdr, "r423_lmc_cellc_p74t.sh", "r424_lmc_cellc_p74t.sh", 2)
    hdr = swap(hdr, "p77_r423_lmc_cellc", "p77_r424_lmc_cellc", 2)
    hdr = swap(hdr, "tools/ar/r423_ship_cellc.sh", "tools/ar/r424_ship_cellc.sh", 1)
    hdr = swap(hdr, "r423_ship_cellc.sh", "r424_ship_cellc.sh", 2)
    hdr = swap(hdr, "tools/ar/r423_make_runner.py", "tools/ar/r424_make_runner.py", 1)
    hdr = swap(hdr, "tools/ar/r423_overlays/", "tools/ar/r424_overlays/", 1)
    hdr = swap(hdr, "R423_", "R424_", 1)
    hdr = replace_once(hdr, SHIP_INTRO_OLD, SHIP_INTRO_NEW, "the ship header intro")
    hdr = replace_once(hdr, SHIP_OVERLAY_OLD, SHIP_OVERLAY_NEW, "the overlay bullet")
    hdr = replace_once(hdr, SHIP_RTPROOF_AT, SHIP_RTPROOF_NEW, "the rt proof bullet")
    hdr = replace_once(hdr, SHIP_RUNNER_OLD, SHIP_RUNNER_NEW, "the runner bullet")
    hdr = replace_once(hdr, SHIP_SRCD_OLD, SHIP_SRCD_NEW, "the derived-from bullet")
    hdr = swap(hdr, "the five files are TRACKED-COMMITTED-CLEAN",
               "the six files are TRACKED-COMMITTED-CLEAN", 1)

    # ---- the body: the renames ----
    sbody = swap(sbody, "'[r]423_lmc_cellc_p74t.sh'", "'[r]424_lmc_cellc_p74t.sh'", 1)
    sbody = swap(sbody, "r423_lmc_cellc_p74t.sh", "r424_lmc_cellc_p74t.sh", 5)
    sbody = swap(sbody, "p77_r423_lmc_cellc", "p77_r424_lmc_cellc", 1)
    sbody = swap(sbody, "DST=/root/build/r423", "DST=/root/build/r424", 1)
    sbody = swap(sbody, "an r423 runner process is live", "an r424 runner process is live", 1)
    sbody = swap(sbody, "tools/ar/r420_overlays/r420_probe_det.py",
                 "tools/ar/r424_overlays/r424_rt_probe_det.py", 1)
    sbody = swap(sbody, "r420_probe_det.py", "r424_rt_probe_det.py", 3)
    sbody = swap(sbody, '"the probe overlay"', '"the rt probe overlay"', 1)
    sbody = swap(sbody, "tools/ar/r423_ship_cellc.sh", "tools/ar/r424_ship_cellc.sh", 1)
    sbody = swap(sbody, "R423_", "R424_", 23)

    # ---- the pins (computed from the EMITTED bytes, never typed) ----
    sbody = swap(sbody, "OVERLAY_MD5=" + OV_SRC_MD5 + "\n", "OVERLAY_MD5=" + ov_md5 + "\n", 1)
    sbody = swap(sbody, "PROOF_MD5=" + PROOF_MD5 + "\n",
                 "PROOF_MD5=" + PROOF_MD5 + "\nRTPROOF=" + RTP_REL + "\n"
                 "RTPROOF_MD5=" + RTP_MD5 + "\n", 1)
    sbody = swap(sbody, "RUNNER_MD5=" + SRC_MD5, "RUNNER_MD5=" + out_md5, 1)

    # ---- the committed-clean set, the local md5s, the scp set, the verify ----
    sbody = swap(sbody, "the five shipped/plumbed files", "the six shipped/plumbed files", 1)
    sbody = swap(sbody, '"$PROOF" "$RUNNER" tools/ar/r424_ship_cellc.sh; do',
                 '"$PROOF" "$RTPROOF" "$RUNNER" tools/ar/r424_ship_cellc.sh; do', 1)
    cm = 'check_md5 "$PROOF" "$PROOF_MD5" "the offline proof"\n'
    sbody = replace_once(sbody, cm, cm + 'check_md5 "$RTPROOF" "$RTPROOF_MD5" "the rt proof"\n',
                         "the rt proof's local md5")
    scp_l = 'scp -q "$REPO/$PROOF" "$RIG:$DST/r420_probeproof_p74s.py"\n'
    scp_rt = swap(scp_l, "$PROOF", "$RTPROOF", 1)
    scp_rt = swap(scp_rt, "r420_probeproof_p74s.py", "r424_rtproof.py", 1)
    sbody = replace_once(sbody, scp_l, scp_l + scp_rt, "the rt proof's scp")
    tri = block_extract(sbody, TRI_START, TRI_END, "the r420 proof's md5 triple")
    tri_rt = swap(tri, "r420_probeproof_p74s.py", "r424_rtproof.py", 2)
    tri_rt = swap(tri_rt, "$PROOF_MD5", "$RTPROOF_MD5", 2)
    sbody = replace_once(sbody, tri, tri + tri_rt, "the rt proof's md5 triple")
    sbody = swap(sbody, SHIP_FILES_OLD, SHIP_FILES_NEW, 1)
    sbody = line_replace(sbody, SHIP_BANNER_PREFIX, SHIP_BANNER, "the ship banner")
    sbody = swap(sbody, SHIP_PREFLIGHT_OLD, SHIP_PREFLIGHT_NEW, 1)

    stext = hdr + sbody
    if "\r" in stext:
        _die("CR bytes in the derived ship tool")
    if plus_law(stext, ssrc, []):
        _die("indented + continuation markers survived in the ship tool (its edits "
             "add no python)")
    report.append("    the ship: 7 header renames + 6 header edits + 10 body renames + 2 pins + "
                  "the rt proof's 5 lines [each the r420 proof's own line, re-derived]")
    return stext


def run_census(text, pairs, report, what):
    """census() with the full record printed on a mismatch (every needle's
    got/expect -- the operator judges the whole list in one read)."""
    try:
        census(text, pairs, report, what)
    except SystemExit:
        sys.stdout.write("\n".join(report) + "\n")
        raise


def ship_census(out_md5, ov_md5):
    """The ship tool's census pairs (the computed pins are arguments)."""
    return [
        # the stale ids: ZERO
        ("R423_", 0),
        ("[r]423", 0),
        ("[r]420", 0),
        ("b70-p74s", 0),
        ("/root/build/r420", 0),
        ("/root/build/r423", 0),
        ("p77_r420", 0),
        ("p77_r423", 0),
        ("r420_lmc_cellc_p74s.sh", 0),
        ("r423_lmc_cellc_p74t.sh", 0),
        ("r420_probe_det", 0),
        ("87dfe04227c612e9726f4f088bf8e4c2", 0),
        (SRC_MD5, 0),
        (OV_SRC_MD5, 0),
        ("the five", 0),
        ("[r]424_lmc_cellc_p74t.sh", 1),
        # the pins
        (SHIP_SRC_MD5, 1),
        ("RUNNER_MD5=" + out_md5, 1),
        ("OVERLAY_MD5=" + ov_md5, 1),
        ("RTPROOF_MD5=" + RTP_MD5, 1),
        ("RTPROOF=" + RTP_REL, 1),
        # the markers + the structure
        ("R424_SHIP_DONE", 1),
        ("R424_NEXT", 1),
        ("R424_SHIP_MD5_OK", 1),
        ("R424_LMC_VERDICT", 2),
        ('check_md5 "', 5),
        ('"$RTPROOF"', 2),
        ("$REPO/$RTPROOF", 1),
        ("r424_rtproof.py", 5),
        ("tools/ar/r424_ship_cellc.sh", 2),
        ("tools/ar/r424_overlays/r424_rt_probe_det.py", 1),  # the header wraps it over two lines
        ("#     r424_rt_probe_det.py: DERIVED", 1),
        ("r424_lmc_cellc_p74t.sh", 7),
        ("p77_r424_lmc_cellc", 3),
        ("DST=/root/build/r424", 1),
        ("the six shipped/plumbed files", 1),
        ("R424_RTPROOF_OK", 1),
        ("R420_PROBEPROOF_OK", 1),
    ]


# ---- THE RUNNER CENSUS (the full text: header + body). Every count is
# JUDGED against the measured source: a stale id ZERO; a carried pin
# unchanged (PROOF_MD5 grows by the rt pin's two: RTPROOF_MD5 is its
# substring); a new marker exactly once ------------------------------------------------
RUNNER_CENSUS = [
    # the stale ids: ZERO
    ("R423_", 0),
    ("p77_r423_lmc_cellc", 0),
    ("$R/r423/", 0),
    (OV_SRC_MD5, 0),
    ("r420_probe_det", 0),
    ("[r]423", 0),
    ("/root/build/r423", 0),
    ("LEDGER (r423", 0),
    ("CELL C (r423", 0),
    ("tools/ar/r423_", 1),  # the header's own provenance: the source's tracked twin
    ("CALIBRATED identity contract", 0),
    ("class=RECOVERED\")", 0),
    # the carried pins (the source's counts + the rt proof's docker copy:
    # DET_MD5 +1 and OVERLAY_DET_MD5 +1 are the same new command line)
    ("OVERLAY_DET_MD5", 5),
    ("R416_DET_MD5", 4),
    ("KIT_MD5", 4),
    ("HOOK_MD5", 4),
    ("PLAT_MD5", 4),
    ("DET_MD5", 13),
    ("XFER_MD5", 4),
    ("HMA_MD5", 4),
    ("SERVE_MD5", 5),
    ("SERVE_BAK_MD5", 4),
    ("contract=HELD", 3),
    ("mtp_class", 3),
    ("R420_PROBEPROOF_OK", 3),
    ("fm_census ", 2),
    # the rt proof + its pins
    ("RTPROOF_MD5", 3),
    ("RTPROOF=", 1),
    ('"$RTPROOF"', 2),
    ("R424_RTPROOF_OK", 4),
    ("R424_RTPROOF: REFUSED", 2),
    ("rtproof.txt", 6),
    ("probeproof.txt", 6),
    ("/tmp/rt.py", 2),
    ("/tmp/x.py", 2),
    ("docker run --rm --network none", 4),
    # the new gates + markers
    ("R424_C_RTCOUNT_OK", 1),
    ("R424_C_RTCOUNT: FAIL", 1),
    ("R424_C_RTMISS_OK", 1),
    ("R424_C_RTMISS: FAIL", 1),
    ("R424_C_RTLINE_OK", 1),
    ("R424_C_RTLINE: FAIL", 1),
    ("rt_lineage window=", 1),
    ("rt_lineage_$1", 1),
    # rt_boundary: the def line x2 + the two calls + the CELL C comment x2 +
    # the census comment + the lineage gate's comment x2
    ("rt_boundary", 9),
    ("rt_line_lo.txt", 4),  # the census comment + the reader argv + the two NEXT corpora lists
    ("rt_line_hi.txt", 4),
    ("rt_line_$1.txt", 2),  # the per-worker store-line count: the write + the rt_lineage echo
    # the drain + the arm signal (both bounds): the store-line count must
    # hold still before the flag moves; the arm file carries arm + drain
    ("rt_arm_lo.txt", 4),  # the census comment + the reader argv + the two NEXT corpora lists
    ("rt_arm_hi.txt", 4),
    ("rt_arm_$1.txt", 1),  # the one write site (the arm signal + the drain verdict)
    ("/root/rt_p1.on", 4),  # the create line x2 (rm -f; touch) + the remove + the readback test
    ("RT_ARM", 4),  # the init + the readback + the arm file + the rt_lineage echo
    ("RT_DRAIN", 4),  # both drain verdicts + the drain marker + the arm file
    ("rt_drain_", 1),
    # the lineage reader's own terms (the class selection + its record)
    ("nonp1", 8),  # a comment + the init + the accumulate + the class test + the print x2 + the FAIL + the RTV text
    ("wbad", 9),  # a comment + the init + the two increments + the class test + the print x2 + the FAIL + the NEXT
    ("seq_bad", 7),  # the init + the increment + the class test + the print x2 + the FAIL + the NEXT
    ("sig=", 3),  # a comment + the print + the FAIL
    ("p1n", 6),  # five comment sites + the reader's one fld read
    ("R424_C_MTPACC_OK", 1),
    ("R424_C_MTPACC: FAIL", 4),
    ("R424_A_CHURNSCORE_OK", 1),
    ("R424_A_CHURNSCORE: FAIL", 1),
    ("R424_LMC_VERDICT", 3),
    ("R424_LMC_BEGIN ", 1),
    ("R424_CELLC_BEGIN", 1),
    ("R424_NEXT", 2),
    ("R424_PROBEPROOF_OK", 1),
    ("rt_census store=", 1),
    ("rep_guard len_p1=", 1),
    ("r424_hypotheses", 3),
    ("r424_hypotheses: slot_plan=", 1),
    ("round_trip=$RTV", 1),
    ("lineage=${RTLG:-lineage=NA}", 1),
    ("_rep=${REP_CLS:-NA}_rt_hit_", 2),
    ("_rt_lineage_${RTLG_CLS}", 2),  # the verdict marker x2 (the record line carries the space-separated term)
    (" rt_lineage=${RTLG_CLS}", 1),
    ("REP_DOM = 0.25", 2),
    ("REP_ZR = 0.10", 2),
    ("def rep_guard", 2),
    ("def is_rep", 2),
    ("zlib.compress", 2),
    ("[r424rt]", 5),  # the bare prefixes: two in the census + two in the lineage reader + one comment
    ("\\[r424rt\\]", 8),
    ("$R/r424/", 9),
    # +1 over the source's 13: the drain's numeric guard
    ("case \"", 14),
    ("esac", 14),
]


# ---- THE RECORDS + MAIN ---------------------------------------------------
def udiff(atext, btext, afile, bfile):
    """A unified diff over whole lines (the bank reads it with diff tools;
    the header names the source and the output by their repo paths)."""
    return "".join(difflib.unified_diff(atext.splitlines(keepends=True),
                                        btext.splitlines(keepends=True),
                                        fromfile=afile, tofile=bfile, n=3))


def survivors(text, label):
    """Every stale-id survivor: the TOKEN + its context + its line number
    (no path -- each survivor is JUDGED by the operator against the
    source's own count; an unexplained one is a rename that never ran)."""
    rows = []
    for i, ln in enumerate(text.split("\n"), 1):
        for m in re.finditer("r420|p74s|r423|p74r|p74q", ln):
            a, b = max(0, m.start() - 20), min(len(ln), m.end() + 20)
            rows.append(f"      {label} L{i:<5} {m.group(0):<5} ...{ln[a:b]}...")
    return rows


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    pins, report = [], []

    # ---- the sources, each read as BYTES: the CR gate, then the md5 gate ----
    src_blob = SRC.read_bytes()
    if b"\r" in src_blob:
        _die("the banked r423 as-run carries a CR byte")
    if hashlib.md5(src_blob).hexdigest() != SRC_MD5:
        _die(f"the banked r423 as-run md5 != {SRC_MD5}")
    ship_blob = SHIP_SRC.read_bytes()
    if b"\r" in ship_blob:
        _die("the tracked r423 ship tool carries a CR byte")
    if hashlib.md5(ship_blob).hexdigest() != SHIP_SRC_MD5:
        _die(f"the tracked r423 ship tool md5 != {SHIP_SRC_MD5}")
    src, ssrc = src_blob.decode("utf-8"), ship_blob.decode("utf-8")
    built = derive_pins(src, ssrc, pins)

    # ---- the vehicles, in memory (nothing on disk before every gate) ----
    ov_text, ov_md5, ov_diff = compose_overlay(report)
    mapping = {"OVMD5": ov_md5, "RTP_MD5": RTP_MD5, "OV8": ov_md5[:8],
               "RTP8": RTP_MD5[:8], "LAUNCH": launch_recipe(ssrc, report)}
    used = set()
    text = derive_runner(src, src[src.index("set -uo pipefail"):], mapping, used, report)
    if used != set(mapping):
        _die(f"placeholder keys never used: {sorted(set(mapping) - used)}")
    out_md5 = hashlib.md5(text.encode("utf-8")).hexdigest()
    stext = derive_ship(ssrc, out_md5, ov_md5, report)

    # ---- the launch-recipe witness: the header's line IS the ship tool's
    # own printed launch command ($LEGDIR expanded) ----
    hl = [ln for ln in text.split("\n")
          if ln.startswith("#   ssh <user>@<rig-host> 'nohup setsid")]
    sl = [ln for ln in stext.split("\n") if ln.startswith(LAUNCH_ECHO_PREFIX)]
    leg = re.findall(r"(?m)^LEGDIR=(\S+)$", stext)
    if len(hl) != 1 or len(sl) != 1 or len(leg) != 1:
        _die(f"the launch witness counts: header={len(hl)} ship={len(sl)} "
             f"LEGDIR={len(leg)} want 1/1/1")
    if hl[0] != "#   " + sl[0][len('echo "'):-1].strip().replace("$LEGDIR", leg[0]):
        _die(f"the header's launch recipe != the ship tool's printed line\n"
             f"    header: {hl[0]}\n    ship:   {sl[0]}")
    report.append("    the launch recipe: header == the ship tool's own echo")

    # ---- the censuses (the full texts) ----
    run_census(text, RUNNER_CENSUS, report, "the runner")
    run_census(stext, ship_census(out_md5, ov_md5), report, "the ship tool")
    if stext.replace("r420_probeproof_p74s.py", "").count("p74s"):
        _die("the ship tool carries a p74s token outside the r420 proof's name")

    # ---- the diffs, in memory ----
    diff = udiff(src, text, SRC_REL, OUT_REL)
    sdiff = udiff(ssrc, stext, SHIP_SRC_REL, SHIP_OUT_REL)

    # ---- THE PARSE GATE over the exact bytes the next step writes ----
    _parse_gate([("runner", text), ("ship tool", stext)])

    # ---- the writes: every in-memory gate green; the p139 write law ----
    OV_OUT.parent.mkdir(parents=True, exist_ok=True)
    wrote = ((OV_OUT, ov_text), (OV_DIFF, ov_diff), (OUT, text), (DIFF, diff),
             (SHIP_OUT, stext), (SHIP_DIFF, sdiff))
    for path, blob in wrote:
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(blob)
    for path, blob in wrote:
        if path.read_bytes() != blob.encode("utf-8"):
            _die(f"the written bytes != the in-memory bytes: {path.name}")

    def plusminus(d):
        body = d.splitlines(keepends=True)[2:]
        return (sum(1 for ln in body if ln.startswith("+")),
                sum(1 for ln in body if ln.startswith("-")))

    print(OK)
    print(f"  the image vllm-arc:v0.30.0-b70-p74t built {built} by {BUILT_BY}")
    print("THE PIN DERIVATION (bank == tree == const; the sources' own pins):")
    print("\n".join(pins))
    print("THE DERIVATION RECORD:")
    print("\n".join(report))
    print("THE OUTPUTS (md5 of the written bytes; +N -M = the diff's footprint):")
    for path, blob, d, dpath in ((OV_OUT, ov_text, ov_diff, OV_DIFF),
                                 (OUT, text, diff, DIFF),
                                 (SHIP_OUT, stext, sdiff, SHIP_DIFF)):
        add, rem = plusminus(d)
        md5 = hashlib.md5(blob.encode("utf-8")).hexdigest()
        print(f"  md5={md5} lines={blob.count(chr(10)):<5} -> {path.relative_to(ROOT)}")
        print(f"  diff +{add} -{rem} ({d.count(chr(10))} lines) -> "
              f"{dpath.relative_to(ROOT)}")
    print("THE STALE-ID SURVIVORS (every one JUDGED against the source's count):")
    print("\n".join(survivors(text, "runner")))
    print("\n".join(survivors(stext, "ship")))


if __name__ == "__main__":
    main()
