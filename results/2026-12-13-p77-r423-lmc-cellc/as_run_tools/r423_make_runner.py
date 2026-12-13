#!/usr/bin/env python3
"""r423_make_runner.py -- derive the r423 LIVE cell-C re-leg tool set.

THE LEG: the cell-C re-leg of the qwen4 lane on the p74t image with the
r421 wrong-slot-plan fix's gates. The r420 leg proved the FM2/FM3 seam
byte-true (712/714 stores + 22/22 loads on the registered view) OVER a
wrong slot plan; r421 convicted the cause offline on the REAL scheduler
-- upstream v0.30.0's generate_scheduler_kv_cache_config flattens every
UniformTypeKVCacheSpecs wrapper group to its FIRST per-layer spec, so
the installed adapter's SCHEDULER-role walk classified idx layers with
NO full-attention group (_fa_group_idx=0, a MAMBA tracker table) and the
slot formula read the WRONG TABLE (per rank 174 of 368 attention events
on mamba group-0 rows, 194 on the null block 0, NOT ONE on a real
full-attention block). The p74t image (the r422 build) carries the fix:
the wheel hook patches/sched_kv_config_handoff.py attaches the ORIGINAL
unflattened worker config to the scheduler config, the adapter's
scheduler-role walk reads it (one INFO line naming the walk source) and
fails loud at boot on the unhooked flatten.

THE r409b DERIVATION LAW (never a re-implementation, never a hand edit):

  - tools/ar/r423_lmc_cellc_p74t.sh derives from the BANKED r420 as-run
    (results/2026-12-12-p77-r420-lmc-cellc/as_run_tools/
    r420_lmc_cellc_p74s.sh, md5-gated): five count-asserted swaps
    (R420_ -> R423_ x123, the leg dir, the vehicle dir x6, the image,
    the container), two proof-marker RESTORES (the proof file is the
    r420 bytes and prints ITS OWN R420_PROBEPROOF_OK marker), then the
    count-asserted anchor/block/line edits: the PIN block (the r421
    adapter + hook + platform md5s), six manifest stanzas (the r422
    lineage), the lineage comment, the KIT preamble + the hook and
    platform kit-md5 gates (the 5th and 6th), the MANIFEST_OK record,
    the CELL C comment, the r421 BOOT census (a capture point, never a
    gate), the r421 slot-plan gates + the FM overlay under the CORRECTED
    census law (the r420 lesson: the clean grep embedded the per-line
    nz=1, a POPULATION term), the MTP discriminator lines, the
    r423_hypotheses ledger, the verdict terms, the NEXT lines and the
    BEGIN record. The churn cell, the MTP window marks, the score-level
    identity contract, the EXTHR pattern and every r394i capture point
    are carried VERBATIM.
  - tools/ar/r423_ship_cellc.sh derives from the tracked r420 ship tool
    (tools/ar/r420_ship_cellc.sh, md5-gated): a new header, eleven
    count-asserted swaps, the banner and the tail (the FULL SAFE launch
    line; the runner md5 pin computed from the EMITTED runner bytes --
    never a hand edit, never a chicken-and-egg). Two of the eleven swap
    forms the first emission's census was GREEN over yet missed: a
    rename swap sees only its own literal, so the pgrep BRACKET class
    ('[r]420...' -- the liveness probe went on reading the OLD runner's
    name) and a bare comment ('# the p74s image present') survived it.
    Hence the stale-token TOTALS below (a rename cannot hide from a
    count) and the survivor print in the token + context form.

THE PIN SET IS DERIVED, NEVER ASSERTED (the r397 three-reader law): the
kit md5s are read from the r422 bank's installed-kit md5 file AND the
tree working files AND compared to the constants here; the lineage is
read from the r422 build log's own manifest lines. Any drift refuses the
derivation. The stale p74s adapter md5 must differ from the r421 adapter
(the stale-image refusal stays non-vacuous).

RAW-STRING DISCIPLINE (the house form, no E501 exception): every bash
block below is a raw literal that ends with a newline -- what you read
is what the runner emits, one backslash, no Python continuation hiding
a bash line. An over-long bash line is split into RAW PIECES by implicit
concatenation, each boundary at a space and never at a quote char or a
backslash (a piece edge never lands one), so the emitted line is the
pieces read in order. The generator itself ships no line over 118
columns, like the r419/r420 generators (the pyproject E501 ignores are
the DATA-pin freeze class only, no generator carries one), and the
restructure that introduced the pieces was proven behavior-preserving by
oracle diff: it re-emitted the runner, the ship tool and both derivation
diffs byte-identical.

Every open(..., "w") is newline="\\n" (the p139 write-site law). Prints
relative paths only (the tracked-tool identity-free law).
"""
import difflib
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC_REL = "results/2026-12-12-p77-r420-lmc-cellc/as_run_tools/r420_lmc_cellc_p74s.sh"
SRC = ROOT / SRC_REL
SRC_MD5 = "78ed6fb4a845acd28bd44b1d9fad09f1"
SHIP_SRC_REL = "tools/ar/r420_ship_cellc.sh"
SHIP_SRC = ROOT / SHIP_SRC_REL
SHIP_SRC_MD5 = "87dfe04227c612e9726f4f088bf8e4c2"
OUT_REL = "tools/ar/r423_lmc_cellc_p74t.sh"
OUT = ROOT / OUT_REL
DIFF_REL = "tools/ar/r423_overlays/DERIVATION-r423_lmc_cellc_p74t.sh.diff"
DIFF = ROOT / DIFF_REL
SHIP_OUT_REL = "tools/ar/r423_ship_cellc.sh"
SHIP_OUT = ROOT / SHIP_OUT_REL
SHIP_DIFF_REL = "tools/ar/r423_overlays/DERIVATION-r423_ship_cellc.sh.diff"
SHIP_DIFF = ROOT / SHIP_DIFF_REL
BANK_KIT_REL = "results/2026-12-12-p77-r422-p74t-build/p74tctx_r422_installed_kit.md5"
BANK_KIT = ROOT / BANK_KIT_REL
BANK_BUILD_REL = "results/2026-12-12-p77-r422-p74t-build/p74t_r422_build.log"
BANK_BUILD = ROOT / BANK_BUILD_REL
BUILT_BY = "r422"
FAIL = "R423_DERIVE_FAIL"
OK = "R423_RUNNER_OK"

# ---- the pins (each proven by THREE readers in derive_pins) ----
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
OVERLAY_MD5_R420 = "e249f56e1db9ce48e5cafa6ac78c93c6"
R416_MD5 = "eb7a54157215e5c90bc9b72cd5237bbe"
PROOF_MD5 = "c79136a8be650be7059fea1a45be73da"
SERVE_MD5 = "c02fa7a2ea0b999eb6c74b3316e53ecc"
SERVE_BAK_MD5 = "3039353f870d7912c489d1ee00357833"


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


def derive_pins(src, report):
    """The r397 three-reader law: bank == tree == constant for every kit
    md5; the build log's own manifest lines for the lineage; the source
    runner's stale pins present exactly once (the stale-image refusal
    arm stays non-vacuous); the three vehicles' tree bytes == the pins
    the source runner carries. Returns the build timestamp."""
    rows = {}
    for ln in BANK_KIT.read_text(encoding="utf-8").splitlines():
        md5, _, rel = ln.strip().partition("  ")
        if rel:
            rows[rel.strip()] = md5
    want = {
        "vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py": KIT_MD5_R421,
        "vllm_gaudi/xpu/patches/sched_kv_config_handoff.py": HOOK_MD5_R421,
        "vllm_gaudi/xpu/platform.py": PLAT_MD5_R421,
        "vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py": DET_MD5_R418,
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
        "KIT_MD5=" + KIT_MD5_R420,
        "DET_MD5=" + DET_MD5_R418,
        "XFER_MD5=" + XFER_MD5_R418,
        "HMA_MD5=" + HMA_MD5,
        "OVERLAY_DET_MD5=" + OVERLAY_MD5_R420,
        "R416_DET_MD5=" + R416_MD5,
        "PROOF_MD5=" + PROOF_MD5,
    ):
        if src.count(needle) != 1:
            _die(f"the source runner pin {needle[:24]}... count != 1")
    for rel, const in (
        ("tools/ar/r420_overlays/r420_probe_det.py", OVERLAY_MD5_R420),
        ("tools/ar/r416_overlays/r416_probe_det.py", R416_MD5),
        ("tools/ar/r420_probeproof_p74s.py", PROOF_MD5),
    ):
        if _md5_file(ROOT / rel) != const:
            _die(f"vehicle drift: {rel} != {const}")
    return built[0]


# ---- THE RAW BLOCKS (every one ends with a newline; @@NAME@@ = a pin) ----

HEADER = (r"""#!/usr/bin/env bash
# r423_lmc_cellc_p74t.sh -- THE r423 CELL-C RE-LEG: THE r421 WRONG-SLOT-PLAN
# FIX AT THE LIVE SEAM
#
# DERIVED, NEVER HAND-EDITED (the r409b derivation law): the output of
# tools/ar/r423_make_runner.py over the BANKED r420 as-run
# (results/2026-12-12-p77-r420-lmc-cellc/as_run_tools/
# r420_lmc_cellc_p74s.sh, md5 78ed6fb4a845acd28bd44b1d9fad09f1) -- every
# edit is a count-asserted anchor replace or a full-line replace, the
# derivation diff ships beside it, and the generator's census pins every
# stale-id needle to zero before the file is written.
#
# THE LEG (r423): the qwen4 lane (qwen4-35b-a3b-fp8) at the cell-A
# posture (ARC_SPEC=3 kv=fp8_e4m3 idx=fp8), cell C = the LMCache churn
# cell, on the image vllm-arc:v0.30.0-b70-p74t -- the r422 build: the
# p74s image + the 3-FILE overlay of the r421 content (the adapter + the
# NEW wheel hook patches/sched_kv_config_handoff.py + platform.py's
# _WHEEL_HOOKS entry), fork sha fad813da (the r421 landing). The r420
# vehicle is BYTE-IDENTICAL: the committed r418 detector overlay (the
# capture block: the SEAT-FIXED instance-attribute wrap + the
# REGISTERED-VIEW readback), the r416 control, and the offline CPU proof
# preflight.
#
# THE CONVICTION THIS LEG CLOSES (r421, the offline scheduler replay):
# upstream v0.30.0's generate_scheduler_kv_cache_config deep-copies the
# worker KVCacheConfig and flattens every UniformTypeKVCacheSpecs wrapper
# group to its FIRST per-layer spec; on qwen4 the group-5 wrapper over the
# 22 attention specs (the 11 compressed idx members first) became a bare
# idx spec, so the SCHEDULER-role walk of the installed adapter
# classified idx layers with NO full-attention group: _fa_group_idx left
# at its initializer 0 (a MAMBA tracker table), and the slot formula read
# the WRONG TABLE -- per rank 174 of 368 attention events on the
# request's mamba group-0 rows and 194 on the null block 0, NOT ONE on a
# block the request holds in its real full-attention group. The r420 leg
# had proven the SEAM byte-true (712/714 stores + 22/22 loads on the
# registered view) OVER that wrong plan.
#
# THE FIX'S GATES (each a gate line + a FAIL line, each FAIL counted):
#   R423_C_R421HOOK   the wheel hook armed (the platform OK line for
#                     patches/sched_kv_config_handoff) + the wrap printed
#   R423_C_R421WALK   the scheduler-role walk line in its handoff form
#                     (walk source=handoff, fa_gidx=5, fa_gidxs=[5],
#                     idx_layers=11) exactly once, on an (EngineCore
#                     pid=N) line, with the sibling hybrid/idx lines in
#                     their fixed shapes (11 attention layers, 11 idx
#                     layers, x3: two workers + the EngineCore)
#   R423_C_R421QUIET  six absences: the r421 fail-loud ValueError text,
#                     the scheduler-config fallback form of the walk
#                     line, the pre-fix hybrid prefix (fa_gidx=0 + an
#                     empty fa_gidxs list), the idx-22 shape, every
#                     wheel-hook FAILED line, the hook attach-failure
#                     text -- all under fail-closed defaults
#   the LABEL terms   zero null-block labels in the FM2/FM3 lines (the
#                     r420 bank held 368 zero-only stores + 20 zero-only
#                     loads) -- the VISIBLE half of the defect
# THE MAMBA-ROW HALF of the defect is INVISIBLE at the label level (real
# block ids): the walk gate + the outcome gates decide it.
#
# THE FM ORACLE + THE CORRECTED CENSUS LAW (the r420 lesson): one term,
# one meaning. fm2 lines (TOT) == the full route + readback form (SEAM)
# == the non-vacuous lines (NZN); the post-read census is EXHAUSTIVE
# (clean + concurrent_writer == TOT: a frozen=11/11 store with a
# non-empty fails list is the offline-proven N3b concurrent-writer class
# -- BANKED, never gated); green needs >= 1 fully clean store. The r420
# runner's clean grep embedded the per-line nz=1 (a POPULATION term) and
# printed 344/714 while the bytes held 712/714.
#
# THE OUTCOME GATES (the decision points, cross-read against the plan
# verdict in the r423_hypotheses ledger line): the score-level identity
# contract (the CHURNSCORE gate) + the MTP acceptance discriminator
# (R423_C_MTPACC). A RED outcome verdict over a FIXED plan is the honest
# result -- the next hunt's input.
#
# THE KNOWN LIMIT, GATED FORWARD: the hook attaches on EVERY model
# (_WHEEL_HOOKS is unconditional); the dense qwen3.8 + gemma walk lines
# are gated by the FOLLOWING leg (r424) on this same image, never assumed.
#
# THE OFFLINE PROOF PREFLIGHT gates the vehicle BEFORE any boot: the proof
# file is the r420 bytes (tools/ar/r420_probeproof_p74s.py --
# image-agnostic: its installed-byte gate pins ONLY the detector +
# transfer shadow pair, byte-identical on p74t) and prints ITS OWN
# R420_PROBEPROOF_OK marker, which this runner greps by that name.
#
# THE PIN SET (every value derived by the generator through THREE readers
# -- the r422 bank's installed-kit md5 file, the tree working files, the
# r422 build log -- the r397 law; a drift refuses the derivation):
#   image     vllm-arc:v0.30.0-b70-p74t    (CNAME arc-p74t)
#   fork sha  p74t_fork_sha=fad813dae7e9aa82b0123c46dc614f4a6b6a99f3
#             (the r422 build; parents p74s 0646e706 / p74r 166e69b8 /
#             p74q 5b724a4f / p74p c95a9744)
#   kit       adapter 49f4d10b + hook 83b4baa1 + platform 6dc9ad4b (the
#             r422 3-FILE overlay) + detector 56383217 + transfer shadow
#             6c4dd9f4 (the r418 pair, byte-identical to the p74s bytes)
#             + the HMA connector 8348b5bb (unchanged)
#   serve     SERVE_MD5 c02fa7a2 (the backup 3039353f)
#   vehicles  under $R/r423/: r420_probe_det.py e249f56e + the r416
#             control eb7a5415 + the proof c79136a8 (all byte-identical
#             to the tracked files)
#
# THE RECIPE (the rig; the launch in its OWN ssh call -- the ssh-ship-race
# law; the ship tool tools/ar/r423_ship_cellc.sh prints the exact line):
#   ARC_RIG=<user>@<rig-host> tools/ar/r423_ship_cellc.sh
#   ssh <user>@<rig-host> 'nohup setsid bash /root/build/r423_lmc_cellc_p74t.sh > """
          r"""/root/build/p77_r423_lmc_cellc/leg.log 2>&1 < /dev/null &' < /dev/null
#   poll /root/build/p77_r423_lmc_cellc/leg.log for R423_LMC_VERDICT; the
#   EXIT trap runs the W14 CLEAN restore (r262_w14_restore.sh) at close-out
""")

PIN_BLOCK = (r"""PIN=@@PIN_P74T@@      # p74t (the r422 build)
PARENT=@@PIN_P74S@@   # p74s
GRAND=@@PIN_P74R@@   # p74r
GREAT=@@PIN_P74Q@@   # p74q
GGREAT=@@PIN_P74P@@   # p74p
KIT_MD5=@@KIT_MD5_R421@@         # the r421 kit adapter (the p74s CONVERGED set + the r421 scheduler-role """
             r"""worker-config handoff walk + the fail-loud gate) -- the r422 3-FILE overlay
HOOK_MD5=@@HOOK_MD5_R421@@        # the r421 wheel hook patches/sched_kv_config_handoff.py (the worker-config """
             r"""handoff on vllm.v1.engine.core) -- the 5th kit-md5 gate
PLAT_MD5=@@PLAT_MD5_R421@@        # platform.py carrying the _WHEEL_HOOKS r421 entry -- the 6th kit-md5 gate
DET_MD5=@@DET_MD5_R418@@         # the r418 kit detector (the registry publish: the certified page views keyed by """
             r"""data_ptr into lmcache_native._arc_pool_page_views; byte-identical to the p74s bytes)
XFER_MD5=@@XFER_MD5_R418@@        # the r418 transfer shadow (the ptrs-branch page-view consume, shape-guarded + """
             r"""the loud unregistered fallback; byte-identical to the p74s bytes)
HMA_MD5=@@HMA_MD5@@          # the unchanged HMA connector
OVERLAY_DET=$R/r423/r420_probe_det.py  # the cell-C FM2/FM3
""")

STANZA_START = r"""docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74s_fork_sha=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
"""

STANZA_END = (r"""  || { echo "R423_GREATGRANDPARENT_PIN_MISMATCH (need the p74p great-grandparent pin c95a9744)"; """
              r"""exit 1; }
""")

STANZAS = r"""docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74t_fork_sha=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74t_fork_sha=$PIN" \
  || { echo "R423_MANIFEST_STALE (no p74t_fork_sha=$PIN -- not the r422 build)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74t_built_by=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74t_built_by=r422" \
  || { echo "R423_NOT_THE_R422_BUILD"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74t_parent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74t_parent=p74s_fork_sha=$PARENT" \
  || { echo "R423_PARENT_PIN_MISMATCH (need the p74s parent pin 0646e706)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74t_grandparent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74t_grandparent=p74r_fork_sha=$GRAND" \
  || { echo "R423_GRANDPARENT_PIN_MISMATCH (need the p74r grandparent pin 166e69b8)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74t_greatgrandparent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74t_greatgrandparent=p74q_fork_sha=$GREAT" \
  || { echo "R423_GREATGRANDPARENT_PIN_MISMATCH (need the p74q great-grandparent pin 5b724a4f)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74t_greatgreatgrandparent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74t_greatgreatgrandparent=p74p_fork_sha=$GGREAT" \
  || { echo "R423_GREATGREATGRANDPARENT_PIN_MISMATCH (need the p74p great-great-grandparent pin c95a9744)"; exit 1; }
"""

LINEAGE_START = r"""# the installed FORM pins the lane DEPENDS ON (the r363b law): the r383
"""

LINEAGE_END = r"""# transfer shadow -- the 2-FILE lmcint overlay of the r418 fix])
"""

LINEAGE = r"""# the installed FORM pins the lane DEPENDS ON (the r363b law): the r383
# trio verbatim (unchanged bytes -- the
# p74m/p74n/p74o/p74p/p74q/p74r/p74s/p74t
# overlays: p74q touched the adapter + the detector; p74r the detector
# only; p74s the detector + the transfer shadow -- the 2-FILE lmcint
# overlay of the r418 fix; p74t the adapter + the NEW r421 wheel hook
# + platform.py [the _WHEEL_HOOKS entry] -- the first overlay outside
# lmcint/, the three r383-pinned files untouched in every generation)
"""

KIT_PREAMBLE_START = r"""# THE LMC KIT SET (the stale-image refusal): the r410 adapter md5 +
"""

KIT_PREAMBLE_END = r"""# walk itself depends on
"""

KIT_PREAMBLE = r"""# THE LMC KIT SET (the stale-image refusal): the r421 adapter + hook +
# platform md5s + the r418 detector + transfer shadow md5s + the
# unchanged HMA connector -- the r422 build's in-image asserts
# re-proven the full derived needle set (410 pins = 383 positive + 27
# GONE, derived not asserted); the runner spot-checks the SIX files
# the register walk + the scheduler-role handoff walk depend on
"""

KITMD5_D_TAIL = (r"""[the ptrs-branch page-view consume + the loud unregistered fallback] did NOT land; the """
                 r"""stale-kit arm fired)"; exit 1; }
""")

KITMD5_EF = (r"""[the ptrs-branch page-view consume + the loud unregistered fallback] did NOT land; the stale-kit """
             r"""arm fired)"; exit 1; }
KITMD5_E=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/sched_kv_config_handoff.py 2>/dev/null | """
             r"""cut -d" " -f1' 2>/dev/null | head -1)
[ "${KITMD5_E:-x}" = "$HOOK_MD5" ] \
  || { echo "R423_LMCKIT_STALE (patches/sched_kv_config_handoff.py md5='$KITMD5_E' != $HOOK_MD5 -- the r421 wheel """
             r"""hook [the worker-config handoff on vllm.v1.engine.core] did NOT land; the stale-kit arm fired)"; """
             r"""exit 1; }
KITMD5_F=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/platform.py 2>/dev/null | cut -d" " -f1' """
             r"""2>/dev/null | head -1)
[ "${KITMD5_F:-x}" = "$PLAT_MD5" ] \
  || { echo "R423_LMCKIT_STALE (xpu/platform.py md5='$KITMD5_F' != $PLAT_MD5 -- the _WHEEL_HOOKS r421 entry did """
             r"""NOT land [the hook file would sit UNLOADED]; the stale-kit arm fired)"; exit 1; }
""")

MANIFEST_OK = (r"""echo "R423_MANIFEST_OK (p74t @ $PIN, the r422 build, p74s parent, p74r grandparent, p74q """
               r"""great-grandparent, p74p great-great-grandparent; the lane's installed-byte dependencies """
               r"""re-proven: the r383 trio + THE W13B ARM SET + THE LMC KIT SET [the r421 adapter $KIT_MD5 + the """
               r"""r421 hook $HOOK_MD5 + platform.py $PLAT_MD5 + the r418 detector $DET_MD5 + the r418 transfer """
               r"""shadow $XFER_MD5 + the HMA connector $HMA_MD5])"
""")

CELLC_START = r"""# ===================== CELL C (NEW r420): THE FM2/FM3 SEAM PROBE =====================
"""

CELLC_END = r"""free -g > "$D/ram_between_cellsBC.txt" 2>/dev/null || true
"""

CELLC_COMMENT = r"""# ===================== CELL C (r423: THE r421 FIX RE-LEG) =====================
# THE VEHICLE is the r420 leg's, BYTE-IDENTICAL: the probe derives from
# the COMMITTED r418 detector bytes + the appended SEAT-FIXED +
# REGISTERED-READBACK capture block, md5-gated at the preflight,
# mounted container-layer via the serve script's ARC_PD_LMCDIAG_DET knob
# (the r409b mechanism, probe-proven live at r420; the image bytes
# untouched). The wrap ADDS capture, never behavior; the shadow runs as
# installed (the r418 fix pair); the seat is the DeviceOps INSTANCE
# attribute (the e01 re-pin's own bind point, the route the stock
# caller walks -- the r394h conviction closed at r394i). A green
# [fm2]/[fm3] line is a TRUE byte-fidelity proof [reg= the registered
# page view, slice= the independent basic-indexing slices, frozen= the
# D2H-only pre-transfer snapshot] and nz=1 is the non-vacuity term.
# WHAT r420 PROVED, AND WHAT IT MISSED: the seam byte-true (712/714
# stores fully clean + 2 concurrent-writer stores; 22/22 loads; zero
# unregistered fallbacks) OVER A WRONG SLOT PLAN -- r421 convicted it
# offline on the REAL scheduler: the scheduler-role walk consumed
# upstream v0.30.0's FLATTENED config, _fa_group_idx stayed at 0 (a
# MAMBA tracker table), and per rank 174 of 368 attention events
# addressed mamba group-0 rows and 194 the null block 0 -- NOT ONE a
# block the request holds in its real full-attention group. THIS LEG
# reads the plan at TWO levels: the LABEL level (zero blk=0-x labels:
# the r420 bank held 368 zero-only stores + 20 zero-only loads -- an
# ABSENCE gate) and the walk level (the r421 gates: the hook armed,
# the handoff walk shape, six absences). The mamba-row half of the
# defect is INVISIBLE at the label level [real block ids] -- the walk
# gate + the outcome gates decide it. The CPU store is container-local
# (LMCACHE_LOCAL_CPU=True in the serve environ): the fresh boot starts
# EMPTY, pass 1 native. The store->churn->load cycle runs the carried
# churn_cell recipe VERBATIM (the single call site) with the MTP window
# marks + the discriminator at the cell gates; its internal gate echoes
# keep the _A_-tagged convention VERBATIM from r394h -- the labels are
# cosmetic at a single call site (the carried-convention record; the
# attribution is the call position); the cellA_* preserve/restore guards
# around the call are NO-OPS by construction (the cell never ran; every
# move is [ -f ]-guarded) and the cellC_* copies stay banked as the
# probe evidence. THE EXPECTED HONEST SHAPE: the r421 walk gates green
# [the scheduler-role connector's table selector is the REAL
# full-attention group] + zero null-block labels = the plan corrected
# LIVE at the walk + label levels [a per-event table identity is not
# observable at the label level]; the
# score-level identity contract and the MTP acceptance discriminator
# are THE DECISION POINTS (cross-read against the slot-plan verdict in
# the r423_hypotheses ledger line) -- a RED outcome verdict over a
# FIXED plan is the honest result, the next hunt's input.
free -g > "$D/ram_between_cellsBC.txt" 2>/dev/null || true
"""

IDENT_NEEDLE = r"""  echo "R423_C_IDENTITY: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi
"""

BOOT_CENSUS = (r"""  echo "R423_C_IDENTITY: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- the r421 BOOT census (r423: a CAPTURE POINT, never a gate -- the
# gated counts run post-churn over the full serve log; this copy is
# taken the moment the boot is healthy, so a LATER death still leaves
# the hook-install evidence banked. Expected shape here: the hook + the
# wrap installed, the walk line ALREADY printed [the scheduler-role
# connector inits at the END of the engine init -- the r420 bank: "init
# engine ... took 644.35 s" at 07:05:46, the walk's sibling lines at
# 07:05:48]) ----
docker exec $CNAME grep -E "arc r421: |LMCache scheduler walk source|LMCache hybrid mode|LMCache compressed idx """
               r"""layers|ArcXpuPlatform: .*wheel hook" /root/serve_full.log > "$D/r421_boot_lines.txt" """
               r"""2>/dev/null || true
R421_BWALK=$(grep -c "LMCache scheduler walk source=handoff" "$D/r421_boot_lines.txt" || true)
R421_BWRAP=$(grep -c "generate_scheduler_kv_cache_config wrapped" "$D/r421_boot_lines.txt" || true)
R421_BHOOK=$(grep -c "sched_kv_config_handoff OK" "$D/r421_boot_lines.txt" || true)
R421_BHFAIL=$(grep -c "wheel hook .* FAILED" "$D/r421_boot_lines.txt" || true)
R421_BHBAD=$(grep -c "fa_gidx=0 fa_gidxs=\[\]" "$D/r421_boot_lines.txt" || true)
echo "r421_boot_census walk_handoff=$R421_BWALK wrap=$R421_BWRAP hook_ok=$R421_BHOOK hook_failed=$R421_BHFAIL """
               r"""hybrid_prefix=$R421_BHBAD lines=$(wc -l < "$D/r421_boot_lines.txt" 2>/dev/null || echo 0)" | """
               r"""tee -a "$D/markers.txt"
""")

FM_START = r"""# ---- THE FM2/FM3 FIDELITY GATES (r420: THE REGISTERED-READBACK
"""

FM_END = r"""# ---- THE FMREG GEOMETRY GATE (r420: the registry's once-per-process
"""

FM_BLOCK = (r"""# ---- THE r421 SLOT-PLAN GATES (r423 NEW: THE FIX AT THE LIVE SEAM. The
# r420 leg proved the seam byte-true over a WRONG slot plan; r421
# convicted the cause offline on the REAL scheduler -- the scheduler-
# role walk of the installed adapter classified upstream v0.30.0's
# FLATTENED config with NO full-attention group [_fa_group_idx=0, a
# MAMBA tracker table] and the null block 0. The p74t image carries the
# fix: the wheel hook attaches the ORIGINAL worker config to the
# scheduler config and the scheduler-role walk reads it. THREE GATES:
# R421HOOK = the hook ARMED [the platform OK line for the hook module +
# the wrap line; counts BANKED, >= 1 each -- the hook-install line
# prints once per process that installs the wheel hooks]; R421WALK =
# the SHAPE -- the walk line [scheduler role only: one scheduler-role
# connector init per engine] in its handoff form, on an (EngineCore
# pid= line; the sibling hybrid + idx lines MUST follow -- they print
# the SAME classification variables [the adapter source], so the fixed
# walk forces the fixed shapes x3 [two workers + the EngineCore: the
# r420 bank's own x3 count]; R421QUIET = six absences under fail-closed
# defaults [an unset count reads 1, never a silent zero]. The LABEL
# half of the defect [null-block transfers] is gated by the FM2/FM3
# terms below. THE MAMBA-ROW HALF is INVISIBLE at the label level [real
# block ids]: the walk gate + the outcome gates decide it. The boot-
# time copy of this census [r421_boot_census, taken the moment the boot
# is healthy] is a CAPTURE POINT, never a gate) ----
R421_HOOK=$(gcount "wheel hook core <- patches.sched_kv_config_handoff OK")
R421_WRAP=$(gcount "arc r421: generate_scheduler_kv_cache_config wrapped")
R421_WALK_TOT=$(gcount "LMCache scheduler walk source=")
R421_WALK=$(gcount "LMCache scheduler walk source=handoff (fa_gidx=5 fa_gidxs=\[5\] idx_layers=11)")
R421_WALK_EC=$(gcount "^(EngineCore pid=[0-9]*) .*LMCache scheduler walk source=")
R421_SRCFALL=$(gcount "LMCache scheduler walk source=scheduler-config")
R421_HM_OK=$(gcount "LMCache hybrid mode: attn layers=11 mamba layers=31 (fa_gidx=5 fa_gidxs=\[5\] ")
R421_HM_BAD=$(gcount "fa_gidx=0 fa_gidxs=\[\]")
R421_IDX11=$(gcount "LMCache compressed idx layers: 11 ")
R421_IDX22=$(gcount "LMCache compressed idx layers: 22 ")
R421_RAISE=$(gcount "arc r421: LMCache scheduler-role walk classified")
R421_HKFAIL=$(gcount "wheel hook .* FAILED")
R421_ATTRFAIL=$(gcount "arc r421: sched_kv_config_handoff could not attach")
docker exec $CNAME grep -E "arc r421: |LMCache scheduler walk source|LMCache hybrid mode|LMCache compressed idx """
            r"""layers|ArcXpuPlatform: .*wheel hook" /root/serve_full.log > "$D/r421_lines.txt" 2>/dev/null || true
echo "r421_census hook_ok=$R421_HOOK wrap=$R421_WRAP walk=$R421_WALK walk_total=$R421_WALK_TOT """
            r"""walk_enginecore=$R421_WALK_EC source_fallback=$R421_SRCFALL hybrid_ok=$R421_HM_OK """
            r"""hybrid_prefix=$R421_HM_BAD idx11=$R421_IDX11 idx22=$R421_IDX22 raise=$R421_RAISE """
            r"""hook_failed=$R421_HKFAIL attach_failed=$R421_ATTRFAIL lines=$(wc -l < "$D/r421_lines.txt" """
            r"""2>/dev/null || echo 0)" | tee -a "$D/markers.txt"
if [ "${R421_HOOK:-0}" -ge 1 ] && [ "${R421_WRAP:-0}" -ge 1 ]; then
  echo "R423_C_R421HOOK_OK (the r421 hook ARMED: the platform wheel-hook OK line x$R421_HOOK + the wrap printed """
            r"""x$R421_WRAP -- the worker-config handoff is installed on this engine)"
else
  echo "R423_C_R421HOOK: FAIL (hook_ok=${R421_HOOK:-NA} wrap=${R421_WRAP:-NA} hook_failed=${R421_HKFAIL:-NA} """
            r"""attach_failed=${R421_ATTRFAIL:-NA} -- the r421 hook is NOT armed: zero = the _WHEEL_HOOKS entry or """
            r"""the hook file never loaded [the kit-md5 preflight names which]; a FAILED line = the patch raised """
            r"""at install = the unhooked flatten LIVE = RED)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${R421_WALK_TOT:-0}" = "1" ] && [ "${R421_WALK:-0}" = "1" ] && [ "${R421_WALK_EC:-0}" = "1" ] && ["""
            r""" "${R421_HM_OK:-0}" = "3" ] && [ "${R421_IDX11:-0}" = "3" ]; then
  echo "R423_C_R421WALK_OK (THE r421 FIX AT THE LIVE SEAM: the scheduler-role walk read the worker-config handoff """
            r"""-- walk source=handoff, fa_gidx=5 [the REAL full-attention group], fa_gidxs=[5], idx_layers=11 -- """
            r"""exactly once, in the EngineCore; the hybrid + idx sibling lines in their fixed shapes x$R421_HM_OK """
            r"""/ x$R421_IDX11 [two workers + the EngineCore])"
else
  echo "R423_C_R421WALK: FAIL (walk_total=${R421_WALK_TOT:-NA} handoff=${R421_WALK:-NA} """
            r"""enginecore=${R421_WALK_EC:-NA} source_fallback=${R421_SRCFALL:-NA} hybrid_fixed=${R421_HM_OK:-NA} """
            r"""hybrid_prefix=${R421_HM_BAD:-NA} idx11=${R421_IDX11:-NA} idx22=${R421_IDX22:-NA} -- total 0 = no """
            r"""scheduler-role walk line [never printed, or a pre-r421 adapter]; source_fallback>0 or the prefix """
            r"""shape = the WRONG-SLOT-PLAN CLASS LIVE [the walk consumed the flattened config]; total>1 = more """
            r"""than one scheduler-role init; read $D/r421_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${R421_RAISE:-1}" = "0" ] && [ "${R421_SRCFALL:-1}" = "0" ] && [ "${R421_HM_BAD:-1}" = "0" ] && ["""
            r""" "${R421_IDX22:-1}" = "0" ] && [ "${R421_HKFAIL:-1}" = "0" ] && [ "${R421_ATTRFAIL:-1}" = "0" ]; """
            r"""then
  echo "R423_C_R421QUIET_OK (six absences: no fail-loud raise, no scheduler-config fallback walk, no pre-fix """
            r"""hybrid prefix, no idx-22 shape, no wheel-hook FAILED line, no hook attach failure -- the """
            r"""unhooked-flatten class ABSENT)"
else
  echo "R423_C_R421QUIET: FAIL (raise=${R421_RAISE:-NA} source_fallback=${R421_SRCFALL:-NA} """
            r"""hybrid_prefix=${R421_HM_BAD:-NA} idx22=${R421_IDX22:-NA} hook_failed=${R421_HKFAIL:-NA} """
            r"""attach_failed=${R421_ATTRFAIL:-NA} -- a pre-fix class fired: read $D/r421_lines.txt + """
            r"""$D/serveC_final.log)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- THE FM2/FM3 FIDELITY GATES (the r420 REGISTERED-READBACK re-leg,
# re-told r423 under the CORRECTED CENSUS LAW -- the r420 lesson: the
# clean-count grep embedded the per-line nz=1, a POPULATION term, and
# printed 344/714 + 2/22 while the bytes held 712/714 + 22/22. ONE TERM,
# ONE MEANING: TOT = every transfer-verify line of the family [the only
# print site of the tag]; SEAM = the full route + readback form; CLN =
# fully clean [11/11 on every readback, empty fails]; N3B = the offline-
# proven concurrent-writer class [frozen=11/11 with a NON-EMPTY fails
# list -- a writer raced the snapshot mid-sweep; the bundle byte-
# faithful at gather time] -- BANKED, never gated, no bound invented;
# NZN = the non-vacuous population [nz=1: max block >= 1 -- block 0 is
# the one block both the true and the C-contiguous view address alike,
# so a clean line at nz=0 is NOT a stride proof]; NULL = a transfer
# whose block span starts at block 0 [vLLM's pinned null block, never
# allocated -- the r420 wrong-slot-plan signature: 368 zero-only stores
# + 20 zero-only loads]. The post-read census is EXHAUSTIVE [CLN + N3B
# == TOT]; FM2 green iff TOT >= 1 AND SEAM == TOT AND SEAM == NZN AND
# NULL == 0 AND zero capture fails AND the census exhaustive AND at
# least one fully clean store; FM3 green iff TOT == CLN == NZN >= 1 AND
# NULL == 0. The readbacks: the registered page view [reg=], the
# independent basic-indexing slices [slice=], and -- D2H only -- the
# frozen pre-transfer snapshot [frozen=; H2D lines print frozen=0/0]) ----
FM2_TOT=$(gcount "\[fm2\]")
FM2_SEAM=$(gcount "\[fm2\] D2H layers=[0-9]*/11 views=11/11 n=[0-9]* form=ptrs readback=reg=11/11 slice=[0-9]*/11 """
            r"""frozen=11/11 nz=[0-9] blk=[0-9]*-[0-9]*of[0-9]* fails=")
FM2_CLN=$(gcount "\[fm2\] D2H layers=11/11 views=11/11 n=[0-9]* form=ptrs readback=reg=11/11 slice=11/11 """
            r"""frozen=11/11 nz=[0-9] blk=[0-9]*-[0-9]*of[0-9]* fails=\[\]")
FM2_N3B=$(gcount "\[fm2\] D2H layers=[0-9]*/11 .*frozen=11/11 nz=[0-9] blk=[0-9]*-[0-9]*of[0-9]* fails=\['")
FM2_NZN=$(gcount "\[fm2\] D2H .*nz=1 blk=")
FM2_NULL=$(gcount "\[fm2\].*blk=0-[0-9]*of")
FM3_TOT=$(gcount "\[fm3\]")
FM3_CLN=$(gcount "\[fm3\] H2D layers=11/11 views=11/11 n=[0-9]* form=ptrs readback=reg=11/11 slice=11/11 """
            r"""frozen=0/0 nz=[0-9] blk=[0-9]*-[0-9]*of[0-9]* fails=\[\]")
FM3_NZN=$(gcount "\[fm3\] H2D .*nz=1 blk=")
FM3_NULL=$(gcount "\[fm3\].*blk=0-[0-9]*of")
FMCAPN=$(gcount "\[fmcap\]")
FMSKIPN=$(gcount "\[fmskip\]")
FMRTN=$(gcount "\[fmroute\]")
echo "fm_census fm2=$FM2_TOT seam=$FM2_SEAM clean=$FM2_CLN concurrent_writer=$FM2_N3B nz=$FM2_NZN """
            r"""nullblk=$FM2_NULL fm3=$FM3_TOT clean3=$FM3_CLN nz3=$FM3_NZN nullblk3=$FM3_NULL fmcap=$FMCAPN """
            r"""fmskip=$FMSKIPN fmroute=$FMRTN" | tee -a "$D/markers.txt"
if [ "${FM2_TOT:-0}" -ge 1 ] && [ "${FM2_TOT:-0}" = "${FM2_SEAM:-0}" ] && [ "${FM2_SEAM:-0}" = "${FM2_NZN:-0}" ] """
            r"""&& [ "${FM2_NULL:-1}" = "0" ] && [ "${FMCAPN:-1}" = "0" ] && [ "$(( ${FM2_CLN:-0} + ${FM2_N3B:-0} """
            r"""))" = "${FM2_TOT:-0}" ] && [ "${FM2_CLN:-0}" -ge 1 ]; then
  echo "R423_C_FM2_OK (the STORE seam byte-true, ZERO null-block labels: x$FM2_TOT store transfers, every one on """
            r"""the full route + readback form, $FM2_CLN fully clean [layers/views/reg/slice/frozen all 11/11, """
            r"""empty fails] + $FM2_N3B concurrent-writer class [frozen=11/11, banked not gated], every transfer """
            r"""NON-VACUOUS [nz=1 x$FM2_NZN], ZERO null-block labels [$FM2_NULL: no store spanned block 0 -- the """
            r"""label-visible half of the wrong slot plan] -- the stored object rows == the pool rows on every """
            r"""TRUE readback)"
else
  echo "R423_C_FM2: FAIL (lines=$FM2_TOT seam=$FM2_SEAM clean=$FM2_CLN concurrent_writer=$FM2_N3B nz=$FM2_NZN """
            r"""nullblk=$FM2_NULL fmcap=$FMCAPN -- nullblk>0 = a store addressed through the null block [the wrong """
            r"""slot plan LIVE: cross-read the r421 walk gate]; seam<lines = a line off the full route/readback """
            r"""form; clean+concurrent_writer<lines = an unclassified line [a frozen DIVERGENCE = a real """
            r"""store-side scramble: read the fails= entries]; clean=0 = no fully clean store; nz<lines = a """
            r"""vacuous transfer; fmcap>0 = a capture fail: read $D/fm_capture_lines.txt)"; """
            r"""GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${FM3_TOT:-0}" -ge 1 ] && [ "${FM3_TOT:-0}" = "${FM3_CLN:-0}" ] && [ "${FM3_CLN:-0}" = "${FM3_NZN:-0}" ] && """
            r"""[ "${FM3_NULL:-1}" = "0" ]; then
  echo "R423_C_FM3_OK (the LOAD fidelity on the REGISTERED readback: x$FM3_TOT load transfers, ALL byte-true per """
            r"""layer [the registered view + the independent slices 11/11, empty fails] AND every one non-vacuous """
            r"""[nz=1], ZERO null-block labels [$FM3_NULL: no load spanned block 0] -- the written pool rows == """
            r"""the source bytes on every TRUE readback -- THE LIVE XPU PROOF OF STRIDED ADVANCED INDEXING; the """
            r"""slot-plan verdict is the r421 walk gate's, cross-read in the ledger)"
else
  echo "R423_C_FM3: FAIL (lines=$FM3_TOT clean=$FM3_CLN nz=$FM3_NZN nullblk=$FM3_NULL -- nullblk>0 = a load """
            r"""addressed through the null block [the wrong slot plan LIVE: cross-read the r421 walk gate]; """
            r"""clean<lines = a load-side misplacement at the seam on the true readbacks; nz<clean = a vacuous """
            r"""load [block 0 is no stride proof]: read $D/fm_capture_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- THE FMREG GEOMETRY GATE (r420: the registry's once-per-process
""")

MTPACC_START = r"""# ---- THE MTP ACCEPTANCE DISCRIMINATOR GATE (r420 NEW: the marks bound
"""

MTPACC_END = (r"""MTPCLS=$(mtp_class "$D/spec_win_p1.txt" "$D/spec_win_p2.txt" "$(( ${MTP_E1:-0} - ${MTP_S1:-0} """
              r"""))" "$(( ${MTP_E2:-0} - ${MTP_S2:-0} ))" 2>&1 | tail -1)
""")

MTPACC_BLOCK = (r"""# ---- THE MTP ACCEPTANCE DISCRIMINATOR GATE (r420 NEW; re-told r423: the
# marks bound the windows inside churn_cell; the class is a DECISION
# POINT cross-read against the slot-plan verdict -- RECOVERED = the
# loaded path restored the draft's acceptance on this leg [the r420
# 0-of-1536 collapse did not reproduce -- CONSISTENT with the
# wrong-slot-plan cause, ONE leg, never a proof of it]; DEGENERATE = the
# collapse persists [a correct walk + DEGENERATE = a NEW class beyond the
# slot plan, the load path breaking the draft by another mechanism --
# the next hunt's input; a wrong walk = the fix never engaged live];
# UNRESOLVED = thin windows, never green over thin evidence) ----
MTPCLS=$(mtp_class "$D/spec_win_p1.txt" "$D/spec_win_p2.txt" "$(( ${MTP_E1:-0} - ${MTP_S1:-0} ))" "$(( """
                r"""${MTP_E2:-0} - ${MTP_S2:-0} ))" 2>&1 | tail -1)
""")

MTP_OK_PREFIX = '    echo "R423_C_MTPACC_OK (the loaded path RESTORED'
MTP_OK_LINE = ('    echo "R423_C_MTPACC_OK (the loaded path RESTORED the draft acceptance with the walk fix engaged '
               '-- the r420 0-of-1536 collapse did not reproduce on this leg [consistent with the wrong-slot-plan '
               'cause; ONE leg, cross-read the r421 walk gate]; $MTPCLS)"')
MTP_FAIL_PREFIX = '    echo "R423_C_MTPACC: FAIL (the acceptance collapse PERSISTED'
MTP_FAIL_LINE = (r"""    echo "R423_C_MTPACC: FAIL (the acceptance collapse PERSISTED over the corrected slot plan """
                 r"""-- cross-read the r421 gates: a correct walk + DEGENERATE = a NEW class [the load path """
                 r"""breaking the draft by a mechanism beyond the slot plan -- the next hunt's input]; a wrong """
                 r"""walk = the fix never engaged live; $MTPCLS)"; GATE_FAIL=$((GATE_FAIL+1))""")

LEDGER_START = r"""# ---- THE HYPOTHESIS LEDGER (r420: the three r418 UNPROVEN inferences +
"""

LEDGER_END = r"""# ---- THE r43 PRESENCE + FORM/MAP GATES RE-HOMED (r420: cell A's
"""

LEDGER = (r"""# ---- THE HYPOTHESIS LEDGER (r423: the r421 wrong-slot-plan fix at the
# live seam -- each verdict DERIVED from this leg's own counts -- the
# bank's primary record; the docs re-tell reads it verbatim) ----
SPFIX=0
if [ "${R421_WALK_EC:-0}" = "1" ] && [ "${R421_WALK:-0}" = "1" ] && [ "${FM2_NULL:-1}" = "0" ] && ["""
          r""" "${FM3_NULL:-1}" = "0" ] && [ "${FM2_NZN:-0}" = "${FM2_TOT:-x}" ] && [ "${FM2_TOT:-0}" -ge 1 ] && ["""
          r""" "${FM3_TOT:-0}" -ge 1 ]; then
  SPFIX=1
  SPV="FIXED (the scheduler-role walk through the handoff in the EngineCore -- fa_gidx=5, the REAL full-attention """
          r"""table, the selector the slot formula reads -- + ZERO null-block labels across $FM2_TOT store + """
          r"""$FM3_TOT load transfers; a per-event table identity is not observable at the label level -- the """
          r"""outcome verdicts are the cross-read)"
else
  SPV="BROKEN (walk_enginecore=${R421_WALK_EC:-NA} walk=${R421_WALK:-NA} nullblk2=${FM2_NULL:-NA} """
          r"""nullblk3=${FM3_NULL:-NA} nz2=${FM2_NZN:-NA}/${FM2_TOT:-NA} nz3=${FM3_NZN:-NA}/${FM3_TOT:-NA} -- the """
          r"""wrong plan or an unhooked walk: read the r421_census line)"
fi
case "$MTP_CLS_C" in
  "class=RECOVERED")
    MTV="RECOVERED (the loaded pass restored the draft acceptance -- the r420 0-of-1536 collapse did not reproduce """
          r"""on this leg; consistent with the wrong-slot-plan cause, ONE leg)"
    ;;
  "class=DEGENERATE")
    MTV="DEGENERATE (the collapse persists over the corrected plan -- a NEW class beyond the slot plan: the next """
          r"""hunt's input)"
    ;;
  *)
    MTV="UNRESOLVED (thin windows)"
    ;;
esac
if [ "$SPFIX" = "1" ]; then
  HELD_TXT="the p2-SALAD class CLOSED by the r421 fix"
  OPEN_TXT="with the slot plan FIXED the r409b consumer set re-opens on real evidence"
else
  HELD_TXT="held WITHOUT the walk fix engaged -- a run-to-run class, not a proof of the fix [the r420 SALAD did """
          r"""not reproduce]"
  OPEN_TXT="the r420 state can reproduce [the fix never engaged: the slot plan is not corrected]"
fi
case "${PYOUT:-}" in
  *"contract=HELD"*)
    IDV="HELD (p2 coherent + answer-identity + no run-to-cap -- $HELD_TXT)"
    ;;
  *)
    IDV="OPEN (the contract broke or fired partially -- $OPEN_TXT; read the churn_class line)"
    ;;
esac
echo "r423_hypotheses: slot_plan=$SPV | mtp_acceptance=$MTV | identity_contract=$IDV | """
          r"""fm2_postread=clean_${FM2_CLN:-NA}_concurrent_writer_${FM2_N3B:-NA}_of_${FM2_TOT:-NA}" | tee -a"""
          r""" "$D/markers.txt"

# ---- THE r43 PRESENCE + FORM/MAP GATES RE-HOMED (r420: cell A's
""")

CELLC_RECORD_OLD = "fm2=${FM2_OKN:-NA}/${FM2_TOT:-NA} fm3=${FM3_OKN:-NA}/${FM3_TOT:-NA} fmwrap=$FMW"
CELLC_RECORD_NEW = ("fm2=${FM2_CLN:-NA}clean+${FM2_N3B:-NA}concurrent/${FM2_TOT:-NA} "
                    "fm3=${FM3_CLN:-NA}/${FM3_TOT:-NA} nullblk2=${FM2_NULL:-NA} nullblk3=${FM3_NULL:-NA} fmwrap=$FMW")

CELLC_TERM_OLD = "CELLC=fm2_${FM2_OKN:-NA}/${FM2_TOT:-NA}_fm3_${FM3_OKN:-NA}/${FM3_TOT:-NA}_reg="
CELLC_TERM_NEW = (
    "CELLC=fm2_${FM2_CLN:-NA}clean+${FM2_N3B:-NA}concurrent_of_${FM2_TOT:-NA}"
    "_seam_${FM2_SEAM:-NA}_nz_${FM2_NZN:-NA}_null_${FM2_NULL:-NA}"
    "_fm3_${FM3_CLN:-NA}/${FM3_TOT:-NA}_null3_${FM3_NULL:-NA}"
    "_r421_hook_${R421_HOOK:-NA}_wrap_${R421_WRAP:-NA}_walk_${R421_WALK:-NA}"
    "_ec_${R421_WALK_EC:-NA}_hmok_${R421_HM_OK:-NA}_idx11_${R421_IDX11:-NA}_reg="
)

BEGIN = (r"""echo "R423_LMC_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG """
         r"""cellC=$MODELM+ARC_SPEC=3+ARC_SPEC_INDEX_SHARE=1+IEXP_W13B=1+ARC_GRAPH=1+ARC_LMC=1+ARC_PD_LMCDIAG_DET("""
         r"""the-r420-REGISTERED-READBACK-probe:instance-attr-wrap) kv=fp8_e4m3 idx=fp8 bank=$D (the r423 LIVE """
         r"""CELL-C RE-LEG ON p74t: THE r421 WRONG-SLOT-PLAN FIX AT THE LIVE SEAM -- the r421 PRESENCE gates [the """
         r"""hook installed + the wrap printed] + the SHAPE gate [the walk source=handoff fa_gidx=5 fa_gidxs=[5] """
         r"""idx_layers=11 exactly once, in the EngineCore] + the ABSENCE gates [the fail-loud ValueError, the """
         r"""scheduler-config fallback, every wheel-hook FAILED line] + NO null-block attention label + the FM """
         r"""overlay through the REGISTERED view under the CORRECTED census law + the score-level identity """
         r"""contract + the MTP acceptance discriminator + the EXTHR pattern; the offline proof preflight gates """
         r"""the vehicle BEFORE the boot)"
""")

NEXT_GREEN = (r"""  echo "R423_NEXT: the GREEN close-out through THE GATED LANDING TOOL (pull, bank, VERDICT + """
              r"""SHA256SUMS + born-redaction [the serve log carries the address classes -- the STAGED leak_sweep """
              r"""re-run is the arbiter] + the bank-time two-reader recounts over r421_boot_lines.txt / """
              r"""r421_lines.txt / fm_capture_lines.txt + the docs re-tells with the span law + the freeze chain) """
              r"""-- THE RE-LEG'S DELIVERABLES: THE r421 FIX PROVEN AT THE LIVE SEAM (the hook armed + the walk """
              r"""source=handoff fa_gidx=5 fa_gidxs=[5] idx_layers=11 exactly once in the EngineCore + six """
              r"""absences + ZERO null-block labels + the FM2/FM3 transfers byte-true on the registered view, the """
              r"""independent slices, the frozen pre-transfer snapshot, every transfer non-vacuous) + THE """
              r"""r423_hypotheses VERDICTS (the slot plan / the MTP acceptance / the identity contract -- a RED """
              r"""outcome verdict over a FIXED plan is the honest result, the next hunt's input) -- then r424: the """
              r"""dense qwen3.8 + gemma walk-line gate on p74t (the hook attaches on EVERY model -- never """
              r"""assumed), then the frozen-snapshot compare, then the EXTHR window-accounting capture point + the """
              r"""MIX1 CPU-LRU class, then the per-lane LMC matrix (fp8/mxfp8/mxfp4/mxk8v4), then the dense """
              r"""qwen3.8 churn-cell load proof, then the NEW gemma LMC leg, then the multimodal + compile-lane """
              r"""rungs, P7.8 the faces battery (the pre-upgrade baseline), P8 the v0.33.0 base upgrade """
              r"""(P8.0-P8.6), P7.8b the professionalization sweep, P7.9 cert (the WIDENED all-models """
              r"""precondition, ON THE UPGRADED BASE), P7.10 the docs-currency final phase (the LAST phase)"
""")

NEXT_RED = (r"""  echo "R423_NEXT: read the corpora FIRST -- $D/probeproof.txt [the preflight proof] + """
            r"""$D/markers.txt [the r421_boot_census + fmwrap_seat + r421_census + fm_census + fmreg_census + """
            r"""unreg_census + the mtp marks + the discriminator line + the r423_hypotheses ledger + the """
            r"""r43_presence_c record + the cellC_record] + $D/r421_boot_lines.txt + $D/r421_lines.txt + """
            r"""$D/fm_capture_lines.txt + $D/serveC_final.log + $D/spec_win_p1.txt + $D/spec_win_p2.txt + """
            r"""$D/churn_pass1.out + $D/churn_pass2.out + $D/load_event_lines.txt + $D/bootC.txt -- the honest """
            r"""decomposition: a PROBEPROOF REFUSAL = the shipped bytes (fix + re-ship, no boot happened); the """
            r"""R421HOOK FAIL = the r421 hook never armed (zero lines = the _WHEEL_HOOKS entry or the hook file """
            r"""absent [the kit-md5 preflight names which]; a FAILED line = the patch raised at install); the """
            r"""R421WALK FAIL = the scheduler-role walk is not the handoff form exactly once in the EngineCore """
            r"""(source_fallback>0 or the pre-fix hybrid shape = the WRONG-SLOT-PLAN CLASS LIVE; total 0 = no """
            r"""scheduler-role walk line; total>1 = more than one scheduler-role init); the R421QUIET FAIL = a """
            r"""pre-fix class fired (the fail-loud raise BLOCKED the boot on the unhooked flatten -- read the """
            r"""traceback); a null-block label with the walk gate green = the plan is right and a transfer still """
            r"""addressed block 0 (a NEW class: read the line's blk= span against the r421 replay's labels); the """
            r"""FMWRAP seat FAIL with module>0 = the class-delegate window (the e01 re-pin ABSENT); pending>0 = """
            r"""the shadow never landed; the FM2/FM3 FAIL = the seam itself on the TRUE readbacks (seam<lines = a """
            r"""line off the full route/readback form; clean+concurrent_writer<lines = a frozen DIVERGENCE = a """
            r"""real store-side scramble; nz<lines = a vacuous transfer; nullblk>0 = the wrong slot plan; read the """
            r"""fails= entries); the FMREG FAIL = the registry geometry or the announce class; the UNREGISTERED """
            r"""FAIL = the loud fallback FIRED (a pool ptr the registry never saw -- the C-contiguous class LIVE = """
            r"""RED); the MTPACC DEGENERATE with the plan FIXED = a NEW class (the load path breaks the draft by a """
            r"""mechanism beyond the slot plan); MTPACC UNRESOLVED = thin windows (never green); the CHURNSCORE """
            r"""RED with the plan FIXED = the r409b consumer set re-opens on real evidence (the identity contract """
            r"""is the decision point); the CHURNSCORE green = the p2-SALAD class CLOSED by the r421 fix; the """
            r"""KVFMT/FORM/XFER presence FAIL = the fix never engaged (read the kit-md5 preflight); the """
            r"""SEEDDROP/SEEDGUARD/EXTHR/ traceback/RAM/KHEALTH classes carry the r394i capture points; a boot """
            r"""death = the overlay/mount class or the r421 fail-loud raise (the preflight md5 + the knob + the """
            r"""serve traceback), fix, re-leg (the honest record; the capture points name the class)"
""")

# ---- THE SHIP TOOL BLOCKS (derived from the tracked r420 ship tool) ----

SHIP_HEADER = (r"""#!/bin/bash
# r423_ship_cellc.sh -- ship the r423 LIVE cell-C re-leg tool set to
# the rig. NO image, NO engine bytes: the p74t image is BUILT and in
# place (r422, PR #409); this ship moves only the leg's own instruments:
#   - the r420 probe overlay (r420_probe_det.py: BYTE-IDENTICAL to the
#     r420 leg's vehicle -- the committed r418 detector bytes + the
#     appended SEAT-FIXED + REGISTERED-READBACK capture block) --
#     container-layer bind, the image bytes never touched
#   - the r416 control overlay (the committed r416 bytes: the N2 twin --
#     the stride-blind readback stays INERT beside the wrap)
#   - the offline CPU proof (r420_probeproof_p74s.py: the r418 recipe,
#     42 checks; docker run --rm --network none, NO engine boot, NO GPU
#     -- IMAGE-AGNOSTIC for p74t: its installed-byte gate pins ONLY the
#     detector + transfer shadow pair, byte-identical on p74t; it prints
#     ITS OWN R420_PROBEPROOF_OK marker, which the runner greps by that
#     name; the runner's own preflight runs it BEFORE any live step; a
#     FAIL = REFUSAL, no live leg on a broken vehicle)
#   - the derived runner (r423_lmc_cellc_p74t.sh, the r409b derivation
#     from the banked r420 as-run: the churn cell VERBATIM + the r421
#     slot-plan gates [R421HOOK / R421WALK / R421QUIET + the zero
#     null-block label terms] + the FM overlay under the CORRECTED
#     census law + the score-level identity contract + the MTP
#     acceptance discriminator + the r423_hypotheses ledger)
# DERIVED, NEVER HAND-EDITED: this file too is the output of
# tools/ar/r423_make_runner.py (over the tracked r420 ship tool, md5
# 87dfe04227c612e9726f4f088bf8e4c2) -- the runner md5 pin below is
# computed from the EMITTED runner bytes, never typed; the derivation
# diff ships at tools/ar/r423_overlays/DERIVATION-r423_ship_cellc.sh.diff
# The ship REFUSES unless: the five files are TRACKED-COMMITTED-CLEAN
# (a staged-but-uncommitted tool never ships), the local md5s equal the
# pinned constants, the p74t image is present, NO arc leg is live, W14
# radiance-test is healthy at identity qwen3.8-flashnext, and the rig's
# serve build is byte-verified in place (the r386 build, NEVER
# re-shipped). Rig address from the caller's environment (law 8).
#   ARC_RIG=<user>@<rig-host> tools/ar/r423_ship_cellc.sh
# Then the LAUNCH in a SEPARATE ssh call (the ssh-ship-race law; the
# ship and the launch are never one call) -- ONE command, stdin from
# /dev/null, the & binds to nohup setsid alone (never over a whole
# &&-list):
#   ssh <user>@<rig-host> 'nohup setsid bash /root/build/r423_lmc_cellc_p74t.sh > """
               r"""/root/build/p77_r423_lmc_cellc/leg.log 2>&1 < /dev/null &' < /dev/null
#   (the log dir is pre-made by this ship [the launch-window law]; poll
#   /root/build/p77_r423_lmc_cellc/leg.log for R423_LMC_VERDICT; the
#   EXIT-trap W14 CLEAN restore fires at the runner's close-out)
""")

SHIP_BANNER = ('echo "== r423 live cell-C ship (the r420 vehicle BYTE-IDENTICAL: the probe overlay + the r416 '
               'control + the offline proof + the derived runner carrying the r421 gates; the p74t image UNTOUCHED)"')

SHIP_NEXT_START = 'echo "R423_NEXT: the LAUNCH in a SEPARATE ssh call (the ssh-ship-race law):"'

SHIP_DONE = 'echo "R423_SHIP_DONE"'

SHIP_TAIL = (r"""echo "R423_NEXT: the LAUNCH in a SEPARATE ssh call (the ssh-ship-race law) -- ONE command, stdin """
             r"""from /dev/null, the & binds to nohup setsid alone (never over a whole &&-list):"
echo "  ssh <user>@<rig-host> 'nohup setsid bash /root/build/r423_lmc_cellc_p74t.sh > $LEGDIR/leg.log 2>&1 < """
             r"""/dev/null &' < /dev/null"
echo "  (the log dir is pre-made above [the launch-window law]; the runner runs the offline CPU proof preflight """
             r"""itself: a REFUSAL line aborts before any engine boot; poll $LEGDIR/leg.log for R423_LMC_VERDICT; """
             r"""the EXIT-trap W14 CLEAN restore fires at close-out)"
echo "R423_SHIP_DONE"
""")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    pins, report = [], []
    src_bytes = SRC.read_bytes()
    if b"\r" in src_bytes:
        _die("CR bytes in the banked source")
    src_md5 = hashlib.md5(src_bytes).hexdigest()
    if src_md5 != SRC_MD5:
        _die(f"source md5 {src_md5} != {SRC_MD5}")
    src = src_bytes.decode("utf-8")
    built = derive_pins(src, pins)
    mapping = {
        "PIN_P74T": PIN_P74T, "PIN_P74S": PIN_P74S, "PIN_P74R": PIN_P74R,
        "PIN_P74Q": PIN_P74Q, "PIN_P74P": PIN_P74P,
        "KIT_MD5_R421": KIT_MD5_R421, "HOOK_MD5_R421": HOOK_MD5_R421,
        "PLAT_MD5_R421": PLAT_MD5_R421, "DET_MD5_R418": DET_MD5_R418,
        "XFER_MD5_R418": XFER_MD5_R418, "HMA_MD5": HMA_MD5,
    }
    used = set()

    def B(const):
        return fill(const, mapping, used)

    # the header's short-form pins are keyed on the CONSTANTS (a changed
    # constant without a header change refuses here, never at the rig)
    for const in (KIT_MD5_R421, HOOK_MD5_R421, PLAT_MD5_R421, DET_MD5_R418, XFER_MD5_R418,
                  HMA_MD5, OVERLAY_MD5_R420, R416_MD5, PROOF_MD5, SERVE_MD5, SERVE_BAK_MD5,
                  PIN_P74S, PIN_P74R, PIN_P74Q, PIN_P74P):
        if HEADER.count(const[:8]) != 1:
            _die(f"the header short-form pin {const[:8]} count != 1")
    if HEADER.count(PIN_P74T) != 1 or HEADER.count(SRC_MD5) != 1:
        _die("the header full-form pins (p74t fork sha / source md5) count != 1")

    cut = src.index("set -uo pipefail")
    body = src[cut:]

    # ---- the count-asserted swaps (longest-first) ----
    body = swap(body, "R420_", "R423_", 123)
    body = swap(body, "p77_r420_lmc_cellc", "p77_r423_lmc_cellc", 1)
    body = swap(body, "$R/r420/", "$R/r423/", 6)
    body = swap(body, "vllm-arc:v0.30.0-b70-p74s", "vllm-arc:v0.30.0-b70-p74t", 1)
    body = swap(body, "CNAME=arc-p74s", "CNAME=arc-p74t", 1)

    # ---- the two proof-marker RESTORES: the proof file is the r420 bytes
    # and prints ITS OWN R420_PROBEPROOF_OK marker ----
    body = replace_once(
        body,
        'if grep -q "^R423_PROBEPROOF_OK" "$D/probeproof.txt"',
        'if grep -q "^R420_PROBEPROOF_OK" "$D/probeproof.txt"',
        "the proof-marker grep restore")
    body = replace_once(
        body, "did not reach R423_PROBEPROOF_OK", "did not reach R420_PROBEPROOF_OK",
        "the proof-marker refusal restore")

    # ---- the pin block + the manifest stanzas + the lineage ----
    body = block_replace(
        body, STANZA_START, STANZA_END, B(STANZAS), "the manifest stanzas")
    body = block_replace(
        body, LINEAGE_START, LINEAGE_END, B(LINEAGE), "the FORM-pins lineage comment")
    body = block_replace(
        body, KIT_PREAMBLE_START, KIT_PREAMBLE_END, B(KIT_PREAMBLE), "the KITMD5 preamble")
    body = replace_once(body, KITMD5_D_TAIL, B(KITMD5_EF), "the hook + platform kit-md5 gates")
    body = block_replace(
        body,
        "PIN=0646e7066dceae57a1454660de5d1b714f6371eb      # p74s (the r419 build)\n",
        "OVERLAY_DET=$R/r423/r420_probe_det.py  # the cell-C FM2/FM3\n",
        B(PIN_BLOCK), "the PIN block")
    body = replace_once(
        body,
        "-- the r393+r396+r398+r400+r402+r405+r407+r410+r412 converged kit did NOT land; the stale-kit arm fired)",
        "-- the r421 adapter [the p74s CONVERGED set + the scheduler-role worker-config handoff walk + the fail-loud "
        "gate] did NOT land; the stale-kit arm fired)",
        "the KITMD5_A message")
    body = line_replace(
        body, 'echo "R423_MANIFEST_OK', B(MANIFEST_OK).rstrip("\n"), "the MANIFEST_OK echo")
    body = replace_once(
        body, "the p74s IMAGE bytes are never", "the p74t IMAGE bytes are never",
        "the preflight comment")

    # ---- cell C: the comment, the boot census, the r421 + FM gates, the
    # MTP lines, the ledger ----
    body = block_replace(body, CELLC_START, CELLC_END, B(CELLC_COMMENT), "the CELL C comment")
    body = replace_once(body, IDENT_NEEDLE, B(BOOT_CENSUS), "the r421 boot census insert")
    body = block_replace(body, FM_START, FM_END, B(FM_BLOCK), "the r421 + FM gates block")
    body = block_replace(body, MTPACC_START, MTPACC_END, B(MTPACC_BLOCK), "the MTP block")
    body = line_replace(body, MTP_OK_PREFIX, MTP_OK_LINE, "the MTPACC_OK echo")
    body = line_replace(body, MTP_FAIL_PREFIX, MTP_FAIL_LINE, "the MTPACC FAIL echo")
    body = block_replace(body, LEDGER_START, LEDGER_END, B(LEDGER), "the hypothesis ledger")

    # ---- the record + verdict terms + the BEGIN / NEXT lines ----
    body = replace_once(body, CELLC_RECORD_OLD, CELLC_RECORD_NEW, "the cellC_record fm terms")
    body = swap(body, CELLC_TERM_OLD, CELLC_TERM_NEW, 2)
    body = line_replace(body, 'echo "R423_LMC_BEGIN ', B(BEGIN).rstrip("\n"), "the BEGIN echo")
    body = line_replace(
        body, '  echo "R423_NEXT: the GREEN close-out', B(NEXT_GREEN).rstrip("\n"),
        "the GREEN NEXT")
    body = line_replace(
        body, '  echo "R423_NEXT: read the corpora FIRST', B(NEXT_RED).rstrip("\n"),
        "the RED NEXT")
    if used != set(mapping):
        _die(f"pin mapping keys never used by any block: {sorted(set(mapping) - used)}")

    text = HEADER + body
    if "\r" in text:
        _die("CR bytes in the derived runner")

    # ---- the honest census (full text: header + body) ----
    census(text, [
        # the stale ids: ZERO
        ("FM2_OKN", 0),
        ("FM3_OKN", 0),
        ("H1V", 0),
        ("H2V", 0),
        ("H3V", 0),
        ("r420_hypotheses", 0),
        ("p77_r420_lmc_cellc", 0),
        ("$R/r420/", 0),
        ("b70-p74s", 0),
        ("arc-p74s", 0),
        (KIT_MD5_R420, 0),
        ("R423_NOT_THE_R419_BUILD", 0),
        ("NEW r420", 0),
        ("r393+r396+r398", 0),
        # the proof's OWN marker survives by name (header + grep + refusal)
        ("R420_PROBEPROOF_OK", 3),
        ("R420_", 3),
        ("R423_PROBEPROOF_OK", 1),
        # the r421 gates
        ("R423_C_R421HOOK_OK", 1),
        ("R423_C_R421HOOK: FAIL", 1),
        ("R423_C_R421WALK_OK", 1),
        ("R423_C_R421WALK: FAIL", 1),
        ("R423_C_R421QUIET_OK", 1),
        ("R423_C_R421QUIET: FAIL", 1),
        ('echo "r421_census ', 1),
        ('echo "r421_boot_census ', 1),
        ("wheel hook core <- patches.sched_kv_config_handoff OK", 1),
        ("arc r421: generate_scheduler_kv_cache_config wrapped", 1),
        ("LMCache scheduler walk source=handoff (fa_gidx=5 fa_gidxs=\\[5\\] idx_layers=11)", 1),
        ("LMCache scheduler walk source=scheduler-config", 1),
        ("LMCache hybrid mode: attn layers=11 mamba layers=31 (fa_gidx=5 fa_gidxs=\\[5\\] ", 1),
        ("fa_gidx=0 fa_gidxs=\\[\\]", 2),
        ("LMCache compressed idx layers: 11 ", 1),
        ("LMCache compressed idx layers: 22 ", 1),
        ("arc r421: LMCache scheduler-role walk classified", 1),
        ("wheel hook .* FAILED", 2),
        ("arc r421: sched_kv_config_handoff could not attach", 1),
        # the corrected FM census law
        ("readback=reg=11/11 slice=11/11 frozen=11/11 nz=[0-9] blk=", 1),
        ("readback=reg=11/11 slice=[0-9]*/11 frozen=11/11 nz=[0-9]", 1),
        ("readback=reg=11/11 slice=11/11 frozen=0/0 nz=[0-9]", 1),
        ("R423_C_FM2_OK", 1),
        ("R423_C_FM3_OK", 1),
        ("r423_hypotheses", 5),
        ("contract=HELD", 3),
        ("R423_C_MTPACC", 4),
        ("mtp_class", 3),
        ("R423_CELLC_BEGIN", 1),
        # the lineage
        ("p74t_fork_sha", 4),
        ("p74t_built_by=r422", 1),
        ("p74t_parent=p74s_fork_sha", 1),
        ("p74t_grandparent=p74r_fork_sha", 1),
        ("p74t_greatgrandparent=p74q_fork_sha", 1),
        ("p74t_greatgreatgrandparent=p74p_fork_sha", 1),
        ("KITMD5_E", 3),
        ("KITMD5_F", 3),
        ("KIT_MD5", 4),
        ("HOOK_MD5", 4),
        ("PLAT_MD5", 4),
        ("$DET_MD5", 3),          # bare DET_MD5 is a substring of the two vehicle pins
        ("OVERLAY_DET_MD5", 4),
        ("R416_DET_MD5", 4),
        ("XFER_MD5", 4),
        ("HMA_MD5", 4),
        (PIN_P74T, 2),
        (PIN_P74S, 1),
        (PIN_P74R, 1),
        (PIN_P74Q, 1),
        (PIN_P74P, 1),
        (KIT_MD5_R421, 1),
        (HOOK_MD5_R421, 1),
        (PLAT_MD5_R421, 1),
        (DET_MD5_R418, 1),
        (XFER_MD5_R418, 1),
        (HMA_MD5, 1),
        (OVERLAY_MD5_R420, 1),   # full form at the pin line; the header carries the 8-char form
        (R416_MD5, 1),
        (PROOF_MD5, 1),
        (SERVE_MD5, 1),
        (SERVE_BAK_MD5, 1),
        # the records
        ("R423_LMC_BEGIN", 1),
        ("R423_LMC_VERDICT", 3),
        ("R423_NEXT", 2),
        ("R423_MANIFEST_OK", 1),
        ("R423_OVERLAY_OK", 1),
        ("R423_R416CONTROL_OK", 1),
        ("p77_r423_lmc_cellc", 3),   # header x2 (launch + poll) + the D= line
        ("$R/r423/", 7),
        ("r416_probe_det.py", 2),    # the R416_DET pin + the control-gate ship message
        ("MIXMIXW", 5),
        # the stale-token totals (the wrap-blind law: a rename swap cannot
        # see a token hidden by a bracket class or a bare comment -- the
        # totals can; every survivor is printed at the close in the
        # token + context form for the operator's read)
        ("[r]420", 0),                 # the pgrep bracket class
        ("[r]423_lmc_cellc_p74t.sh", 0),   # the runner has no self-name pgrep
        ("p74s", 17),
        ("r420", 43),
    ], report, "the runner")

    DIFF.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8", newline="\n")
    diff = "".join(difflib.unified_diff(
        src.splitlines(keepends=True),
        text.splitlines(keepends=True),
        fromfile=SRC_REL,
        tofile=OUT_REL,
    ))
    DIFF.write_text(diff, encoding="utf-8", newline="\n")
    out_md5 = _md5_file(OUT)
    nlines = text.count("\n") + (0 if text.endswith("\n") else 1)

    # ---- the ship tool, derived from the tracked r420 ship tool ----
    ship_bytes = SHIP_SRC.read_bytes()
    if b"\r" in ship_bytes:
        _die("CR bytes in the tracked ship source")
    ship_src_md5 = hashlib.md5(ship_bytes).hexdigest()
    if ship_src_md5 != SHIP_SRC_MD5:
        _die(f"ship source md5 {ship_src_md5} != {SHIP_SRC_MD5}")
    ssrc = ship_bytes.decode("utf-8")
    sbody = ssrc[ssrc.index("set -euo pipefail"):]
    sbody = swap(sbody, "R420_", "R423_", 22)
    sbody = swap(sbody, "p77_r420_lmc_cellc", "p77_r423_lmc_cellc", 1)
    sbody = swap(sbody, "r420_lmc_cellc_p74s.sh", "r423_lmc_cellc_p74t.sh", 5)
    # the two forms the rename swap above CANNOT see (found by the
    # wrap-blind grep on the first emitted ship tool -- its census was
    # green over a liveness probe still reading the OLD runner's name):
    # the pgrep BRACKET class '[r]420...' and the bare comment
    sbody = swap(sbody, "[r]420_lmc_cellc_p74s.sh", "[r]423_lmc_cellc_p74t.sh", 1)
    sbody = swap(sbody, "# the p74s image present", "# the p74t image present", 1)
    sbody = swap(sbody, "an r420 runner process is live", "an r423 runner process is live", 1)
    sbody = swap(sbody, "tools/ar/r420_ship_cellc.sh", "tools/ar/r423_ship_cellc.sh", 1)
    sbody = swap(sbody, "DST=/root/build/r420", "DST=/root/build/r423", 1)
    sbody = swap(sbody, "vllm-arc:v0.30.0-b70-p74s", "vllm-arc:v0.30.0-b70-p74t", 1)
    sbody = swap(sbody, "RUNNER_MD5=" + SRC_MD5, "RUNNER_MD5=" + out_md5, 1)
    sbody = swap(sbody, "run the r419 build first", "run the r422 build first", 1)
    sbody = line_replace(sbody, 'echo "== r420 live cell-C ship', SHIP_BANNER, "the ship banner")
    sbody = block_replace(sbody, SHIP_NEXT_START, SHIP_DONE, SHIP_TAIL, "the ship tail")
    stext = SHIP_HEADER + sbody
    if "\r" in stext:
        _die("CR bytes in the derived ship tool")
    census(stext, [
        ("R420_", 1),
        ("R420_PROBEPROOF_OK", 1),
        ("b70-p74s", 0),
        ("/root/build/r420", 0),
        ("p77_r420", 0),
        ("r420_lmc_cellc_p74s.sh", 0),
        ("[r]420", 0),                   # the pgrep bracket class reads the NEW name
        ("[r]423_lmc_cellc_p74t.sh", 1),
        ("# the p74t image present", 1),
        ("p74s", 5),                     # each inside the proof vehicle's own file name
        ("r420_probeproof_p74s.py", 5),
        ("r419 build", 0),
        (SRC_MD5, 0),                     # the r420 runner pin is GONE
        (SHIP_SRC_MD5, 1),                # the derived-from source md5 in the header
        ("RUNNER_MD5=" + out_md5, 1),
        ("R423_SHIP_DONE", 1),
        ("R423_NEXT", 1),
        ("R423_LMC_VERDICT", 2),
        ("tools/ar/r423_ship_cellc.sh", 2),
        ("r423_lmc_cellc_p74t.sh", 7),
        ("p77_r423_lmc_cellc", 3),
        ("r420", 16),
    ], report, "the ship tool")
    # the structural survivor law for the ship tool: the p74s token
    # lives NOWHERE but inside the proof vehicle's own file name
    if stext.replace("r420_probeproof_p74s.py", "").count("p74s"):
        _die("a p74s token outside the r420_probeproof_p74s.py vehicle name")
    SHIP_OUT.write_text(stext, encoding="utf-8", newline="\n")
    sdiff = "".join(difflib.unified_diff(
        ship_bytes.decode("utf-8").splitlines(keepends=True),
        stext.splitlines(keepends=True),
        fromfile=SHIP_SRC_REL,
        tofile=SHIP_OUT_REL,
    ))
    SHIP_DIFF.write_text(sdiff, encoding="utf-8", newline="\n")
    ship_md5 = _md5_file(SHIP_OUT)
    snlines = stext.count("\n") + (0 if stext.endswith("\n") else 1)

    print(OK)
    print(f"  source md5={src_md5} (the banked r420 as-run); p74t built {built}")
    print(f"  runner  md5={out_md5} lines={nlines} -> {OUT_REL}")
    print(f"  derivation diff ({diff.count(chr(10))} lines) -> {DIFF_REL}")
    print(f"  ship    md5={ship_md5} lines={snlines} -> {SHIP_OUT_REL}")
    print(f"  derivation diff ({sdiff.count(chr(10))} lines) -> {SHIP_DIFF_REL}")
    print("  the three-reader pin derivation (bank == tree == const; the build log):")
    for row in pins:
        print(row)
    print("  the honest census (every needle, got==expect):")
    for row in report:
        print(row)
    # the survivors, in the census-display form: the MATCHED TOKEN with
    # context on both sides and its line number -- never a truncated
    # line head (a head hides the token the reader is asked to judge)
    for label, body in (("runner", text), ("ship tool", stext)):
        occ = [(m.start(), m.group(0)) for m in re.finditer("r420|p74s", body)]
        print(f"  the carried history tokens in the {label} "
              f"({len(occ)} occurrences of r420/p74s), TOKEN + context:")
        for pos, tok in occ:
            ctx = body[max(0, pos - 40):pos + len(tok) + 40].replace("\n", "\\n")
            print(f"    {body.count(chr(10), 0, pos) + 1}: ...{ctx}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
