"""r428 -- the narrative constants for THE GENERATOR FIX ROUND + RE-LEG (the
runner header + banner + NEXT lines, the mx proof pin + preflight, the
chunk-plan reader's crossing-step class, and the ship's own header texts).
The carried prose is DERIVED from the tracked r427 constants by counted
exact-once edits (tools/ar/r427_gen_text.py); the retired texts are restated
here from the banks' own bytes (the r427 verdict's honest FAILs, its escape
analysis, the p41c wrap-live lines, the two chunk windows + the two load
captures -- none a guess). Every long shell line rides the column-0 ``+``
continuation idiom through ``J`` (the plus_law)."""

import r425_make_runner as prev
import r427_gen_splice as gs27
import r427_gen_text as gt27

base = prev.base
J = prev.J


def _ids(text):
    """The r427 marker ids -> the r428 ids (the spliced blocks land in a body
    whose id swap already ran; lowercase history citations never move)."""
    return text.replace("R427_", "R428_")


HEAD_A = r"""# r428_genfix_mxrt_p74t.sh -- THE r428 GENERATOR FIX ROUND + RE-LEG ON p74t
# (cell C + the battery v2 + THE MX CENSUS v2), ONE verdict. DERIVED, NEVER
# HAND-EDITED: the output of tools/ar/r428_make_runner.py over the tracked
# r427 runner (md5 @@SRC_MD5@@) -- the derivation diff ships at
# tools/ar/r428_overlays/DERIVATION-r428_genfix_mxrt_p74t.sh.diff
#
# CELL C -- the r427 cell-C leg carried VERBATIM (the r423 gates + the FM
# census + the fix-round reader laws + the warm trigger + the chunk-plan
# gate + the battery v2 [the oracle v2 BYTE-IDENTICAL]) with the r428
# fixes -- each one the r427 verdict's own honest FAIL or its escape
# analysis:
#   1. THE CENSUS LINE-FORM FIX: the r427 census matched its forms at
#      column 0 and the live serve log carries the vllm log prefix there
#      -- "(Worker_TP0 pid=963) [r427mx] store ..." (vllm/utils/
#      system_utils.py:_add_prefix, installed on stdout AND stderr by
#      decorate_logs: the EngineCore + every TP worker; the PLAIN form on
#      a redirected stream) -- so it read 0 of 2392 registry lines and
#      SIX of its eight gates FAILED over the empty read (the r427 escape
#      analysis: the offline proof arm printed BARE lines; the true census
#      re-derived at bank time). The r428 census strips the prefix once per
#      line and accounts EVERY tagged line as pfx / nopfx / stray; the
#      ninth gate MXFORM (stray == 0) makes the silent-shortfall class
#      itself a FAIL. The proof mounts THIS runner: arm T extracts the
#      census seat, prints its own registry lines through the IMAGE'S OWN
#      system_utils._add_prefix (plain + colored + bare) and reads them
#      back through the extracted census (the r427 column-0 tests run
#      beside as the blind control).
#   2. THE MXPOS RESTATEMENT: the r427 as-run posm=42 was THE MAMBA
#      SEAT'S START GEOMETRY -- all 134 live mam stores log start=0 (the
#      adapter's mamba store rides the hashes branch; lmcache 0.5.6's
#      ChunkedTokenDatabase.process_tokens yields a CUMULATIVE DUMMY span
#      per (hash, offset) pair) while every mam load carries the true
#      chunk start: pos=0 STRUCTURAL at that tier, never a wrong-object
#      defect (hit=1 on all 42). MXPOS is scoped to the idx tier; the mam
#      position terms + the store-start geometry are RECORDED
#      (R428_C_MXPOSMAM); the mamba key-lineage term is r429's registry.
#   3. THE CROSSING-STEP CLASS (the r427 P1WINDOW FAIL was a READER-MODEL
#      gap, the engine clean): the pass-1 window held 22 Stored lines
#      against the plan's 20 because the DECODE page crossing at 14976
#      = 13 x 1152 banked a THIRD mamba object per worker. The live snap
#      site is the fork's p41c V2 wrap (mamba_hybrid_snap_glue.py: snap
#      iff ncc % bs == 0; "[p41c] wrap live (pid=... bs=1152 gids=4)" in
#      the r425/r426/r427 serve logs, zero _warn tags), so the crossing
#      boundary is banked ONLY when the MTP acceptance walk LANDS the
#      computed count exactly on it: cross=LAND (the r427 bank: 22 lines,
#      the third mam store in the same wfs as the crossing block's idx /
#      attn store, mtail=2,2) or cross=SKIP (the r426 bank: 20 lines, the
#      walk jumped 14976, mtail=6,6). Both legitimate -- a per-request
#      coin toss of the acceptance trajectory, identical on both TP
#      workers (ONE scheduler count): a one-worker landing (cross=SPLIT)
#      or any other shape is DRIFT. The pass-2 load depth is 12672 = 11
#      pages in BOTH classes (attn hit 13824, bounded by the deepest
#      banked boundary; the 14976 object holds 45 GENERATED tokens, never
#      the identical prompt's prefix). The r427 verdict's mam_dec term
#      RETIRED with this record correction: it counted pages crossed,
#      not exact landings.
#   4. THREE RETIRED TEXTS restated (the contract class is SIDE-SPECIFIC:
#      the r427 isolation arm REVERSED -- iso_l_deg=0/4 loaded vs
#      iso_n_deg=2/4 native; the oracle v2 bytes UNTOUCHED) + THE LEDGER
#      ECHO fix (lineage=${RTLG:-lineage=NA} printed the value twice; RTLG
#      already carries lineage=IDENTITY).
# W14 is restored CLEAN at close-out (the EXIT trap; never left on an
# arc image).
#
# THE RECIPE:
#   ARC_RIG=<user>@<rig-host> tools/ar/r428_ship_genfix.sh
#   ssh <user>@<rig-host> '@@LAUNCH@@' < /dev/null
#
"""

HEAD_B = """#   (poll /root/build/p77_r428_genfix_mxrt/leg.log for R428_GENFIX_VERDICT)
#
"""

# ---- the banner + the NEXT lines (the r427 text, the deliverables restated)
BEGIN = _ids(gt27.BEGIN)
BEGIN = base.replace_once(
    BEGIN,
    "PROBE_CAP=$PROBE_CAP (THE r427 DEGENERATE-RATE RESOLUTION LEG ON p74t: CELL C = the r426",
    "PROBE_CAP=$PROBE_CAP (THE r428 GENERATOR FIX ROUND ON p74t: CELL C = the r427",
    "the banner leg line")
BEGIN = base.replace_once(
    BEGIN,
    "chunk-plan gate] + the r427 changes [THE BATTERY v2: the Fisher population 17+17 + THE ISOLATION ARM "
    "+ the contract ladder; THE MX REGISTRY: the idx + mamba round-trip gates at their connector seams under "
    "THE OBJECT LAW] -- cell F retired, GREEN in the r426 bank; ONE verdict; THREE offline proof preflights "
    "gate the vehicles BEFORE the boot)",
    "chunk-plan gate + the battery v2 + THE MX REGISTRY] + the r428 fixes [THE PREFIX LAW: the census strips "
    "the vllm log prefix once per line, every tagged registry line accounted, the ninth gate MXFORM; MXPOS "
    "idx-scoped + the mamba seat's start geometry RECORDED; the crossing-step class named (cross=SKIP / "
    "LAND, both EXACT)] -- cell F retired, GREEN in the r426 bank; ONE verdict; THREE offline proof "
    "preflights gate the vehicles BEFORE the boot [the mx proof mounts THIS runner: its own lines through "
    "the image's OWN log prefixer, read back by the extracted census])",
    "the banner deliverables")

NEXT_GREEN = _ids(gt27.NEXT_GREEN)
NEXT_GREEN = base.replace_once(
    NEXT_GREEN,
    "THE LEG'S DELIVERABLES: THE DEGENERATE-RATE RESOLUTION [the battery v2: 17+17 Fisher + the isolation "
    "arm, the contract ladder's verdict -- the r426 honest FAIL resolved as the small-population noise its "
    "verdict named OR convicted as a real loaded-side class] + THE MX CENSUS [the idx + mamba round trip at "
    "the connector seams: identity hit / key lineage pos / the armed lineage on the FIRST external load] + "
    "cell C's carried verdicts",
    "THE LEG'S DELIVERABLES: THE GENERATOR FIX ROUND PROVEN LIVE [THE PREFIX LAW: every tagged registry "
    "line READ, stray=0, the eight carried gates over the TRUE census; MXPOS idx-scoped + the mamba seat's "
    "start geometry RECORDED; the P1WINDOW EXACT with the crossing class named (cross=SKIP or LAND)] + the "
    "battery v2's carried verdict [the contract class side-specific: the r427 bank read iso_l_deg=0/4 "
    "loaded vs iso_n_deg=2/4 native] + cell C's carried verdicts",
    "the GREEN deliverables")
NEXT_GREEN = base.replace_once(
    NEXT_GREEN,
    "/ the mx census: the 42 window files + mx_census.txt + the whole-log mx_boot line]",
    "+ the mx census: the 42 window files + mx_census.txt + the mx_boot / mx_gate lines + the prefix census "
    "+ the mx_stray lines]",
    "the GREEN recount text")
NEXT_GREEN = base.replace_once(
    NEXT_GREEN,
    "-- then the frozen-snapshot compare -> the EXTHR window-accounting capture point",
    "-- then r429 the dtype-identity tag + the ladder + the mamba key-lineage registry -> the frozen-snapshot "
    "compare -> the EXTHR window-accounting capture point",
    "the GREEN next rung")

NEXT_RED = _ids(gt27.NEXT_RED)
NEXT_RED = base.replace_once(
    NEXT_RED,
    "$D/mxproof.txt [the mx registry's preflight proof]",
    "$D/mxproof.txt [the mx registry's preflight proof incl. arm T: the prefix coupling]",
    "the RED proof text")
NEXT_RED = base.replace_once(
    NEXT_RED,
    "+ the mx_census / mx_boot / mx_gate lines + the R428_C_MX* lines + R428_MX_END + r427_hypotheses]",
    "+ the mx_census / mx_stray / mx_boot / mx_gate lines + the R428_C_MX* lines + R428_MX_END + "
    "r428_hypotheses]",
    "the RED corpus list")
NEXT_RED = base.replace_once(
    NEXT_RED,
    "win DRIFT = a plan violation -- read $D/chunkwin/win.txt]",
    "win DRIFT = a store shape the plan does not model [the chunk_class line names the extra + missing "
    "cells per worker + the crossing class: cross=LAND / SKIP are the legitimate classes [the MTP walk "
    "lands on the first decode page boundary exactly or jumps it]; cross=SPLIT = ONE worker's third mamba "
    "object alone -- the two TP workers read ONE scheduler count, a real class to read] -- read "
    "$D/chunkwin/win.txt]",
    "the RED P1WINDOW text")
NEXT_RED = base.replace_once(
    NEXT_RED,
    "the R428_C_MX* FAILs = the mx census's own decomposition [MXWRAP = the registry seat died or a "
    "capture raised; MXARM = no ARMED store at a tier; MXLOAD = miss>0 [the wrong-object class at "
    "idx/mamba] or an empty loaded pass; MXPOS = posm>0 [the key-lineage class] or posk=0 [UNREADABLE on "
    "this leg]; MXP1",
    "the R428_C_MX* FAILs = the mx census's own decomposition [MXFORM = stray>0: a tagged registry line "
    "no known form parsed -- the census PARTIALLY BLIND, read the mx_stray lines; MXWRAP = the registry "
    "seat died or a capture raised; MXARM = no ARMED store at a tier; MXLOAD = miss>0 [the wrong-object "
    "class at idx/mamba] or an empty loaded pass; MXPOS = posm_idx>0 [the key-lineage class at the idx "
    "tier] or posk_idx=0 [UNREADABLE on this leg]; MXP1",
    "the RED mx decomposition")

# ---- the mx proof pin (replaces the r427 MXPROOF pin lines in the body) ----
# The span is DERIVED from the tracked r427 pin block (its first MXPROOF line
# through its MD5 line -- the EMITTED runner carries the filled md5).
_pin_lines = gt27.PINS_BLOCK.split("\n")
PINS_MXPROOF_START = [ln for ln in _pin_lines if ln.startswith("MXPROOF=$R/r427/")][0] + "\n"
PINS_MXPROOF_END = "MXPROOF_MD5=" + gs27.MXPROOF_MD5 + "\n"
PINS_MXPROOF_BLOCK = r"""MXPROOF=$R/r428/r428_mxproof.py  # the mx registry's offline CPU
                                # proof (the same transient recipe -- NO
                                # engine boot, NO GPU; the registry proven
                                # on the image's own torch over the
                                # installed kit adapter's two connector
                                # classes BEFORE the live leg; r428: it
                                # ALSO mounts THIS runner -- its census
                                # seat extracted, its own registry lines
                                # printed through the IMAGE'S OWN log
                                # prefixer, read back by that census)
MXPROOF_MD5=@@MXPROOF_MD5@@
RUNNER_SH=/root/build/r428_genfix_mxrt_p74t.sh  # the LAUNCH path: the ship
                                # asserts it == the shipped runner (md5);
                                # the mx proof's arm T reads the census
                                # seat from THESE bytes
"""

# ---- the mx proof preflight (counted edits over the r427 block's own bytes)
MX_HEAD_TITLE_OLD = "# ---- THE r427 MX PROOF PREFLIGHT (the idx/mamba registry's own offline\n"
MX_HEAD_TITLE_NEW = "# ---- THE r428 MX PROOF PREFLIGHT (the idx/mamba registry's own offline\n"
MX_HEAD_SHIP_OLD = "ship tools/ar/r427_mxproof.py to $R/r427/ first, md5-verified, in its own ssh call)\"; exit 1\n"
MX_HEAD_SHIP_NEW = "ship tools/ar/r428_mxproof.py to $R/r428/ first, md5-verified, in its own ssh call)\"; exit 1\n"
MX_HEAD_COMMENT_OLD = (
    "# it, the script + proof names swapped] -- the same quoting form: the\n"
    "# single-quoted command ENDS on the last md5 argument, the host redirect\n"
    "# sits on the continued line) ----\n")
MX_HEAD_COMMENT_NEW = (
    "# it, the script + proof names swapped; r428 mounts THIS RUNNER too --\n"
    "# its census seat extracted, the proof's OWN registry lines printed\n"
    "# through the IMAGE'S OWN log prefixer and read back by that census] --\n"
    "# the same quoting form: the single-quoted command ENDS on the runner-md5\n"
    "# argument [a fourth span: the runner operands ride INSIDE the command\n"
    "# string, their md5 double-quoted outside it], the host redirect sits on\n"
    "# the continued line) ----\n")
MX_R424_GATE_END = 'the mx proof mounts it for the prefix law)"; exit 1\nfi\n'
# THE RUNNER GATE: the proof's arm T reads the census seat from the launch
# path's bytes -- an unreadable runner is a REFUSAL before any engine byte
RSMD_GATE = J(r'''RSMD=$(md5sum "$RUNNER_SH" 2>/dev/null | cut -d' ' -f1)
if [ -z "$RSMD" ]; then
  echo "R428_MXPROOF: REFUSED (the launch-path runner $RUNNER_SH unreadable -- the mx proof's arm T extracts
+ THIS leg's census seat from those bytes; ship the runner to its launch path first, md5-verified)"; exit 1
fi
''')
MX_MOUNT_OLD = '  -v "$R424_DET":/tmp/r424.py:ro \\\n'
MX_MOUNT_NEW = '  -v "$R424_DET":/tmp/r424.py:ro \\\n  -v "$RUNNER_SH":/tmp/runner.sh:ro \\\n'
# THE OPERAND SEAT: the r427 line ends its -c command string on the adapter
# md5 (three single-quoted spans, each md5 double-quoted outside). The runner
# operands must ride INSIDE that command string -- after the closing quote
# they would be bash -c's positional parameters, never the proof's argv -- so
# the r428 line opens a FOURTH span for them, its md5 double-quoted outside
# like the other three: single quotes 6 -> 8 (the quote law's even count).
MX_OPERAND_OLD = (
    "--adapter $SP/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py --adapter-md5 '\"$KIT_MD5\" \\\n")
MX_OPERAND_NEW = (
    "--adapter $SP/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py --adapter-md5 '\"$KIT_MD5\"'"
    " --runner /tmp/runner.sh --runner-md5 '\"$RSMD\" \\\n")
MX_OK_OLD = "a raised engine]; the full run banked at $D/mxproof.txt)\"\n"
MX_OK_NEW = J(r'''a raised engine]; ARM T = THE PREFIX COUPLING: THIS runner's census seat extracted, the proof's OWN
+ registry lines printed through the image's system_utils._add_prefix [plain + colored + bare] and read
+ back by that census [the r427 column-0 tests run beside as the blind control]; the full run banked at
+ $D/mxproof.txt)"
''')

# ---- the chunk-plan reader (exact r427 bytes -> the crossing-step class) ----
# plan() is UNTOUCHED (the idx + attn cells are the plan always); the class
# ladder gains the LAND arm (the plan + ONE mamba object per worker: the MTP
# walk landed the computed count exactly on the first decode page boundary
# and the p41c exact-boundary snap banked it) and names the class on the
# chunk_class line (cross=SKIP / LAND / SPLIT / OTHER; mam3 = the workers
# holding a third mamba object; mtail = per worker the store lines AFTER its
# last mamba line -- the r427 bank 2,2, the r426 bank 6,6).
CHUNK_COMMENT_OLD = (
    "# (idx < 1000 <= attn < 10000 <= mam). plan(n, c) is the chunk plan of a\n"
    "# COLD request, proven over three banked shapes.\n")
CHUNK_COMMENT_NEW = (
    "# (idx < 1000 <= attn < 10000 <= mam). plan(n, c) is the chunk plan of a\n"
    "# COLD request, proven over three banked shapes. r428: THE CROSSING-STEP\n"
    "# CLASS -- the idx + attn cells are the plan ALWAYS; the mamba cells are\n"
    "# the plan's prefill boundaries + ONE more 1152 per worker iff the MTP\n"
    "# acceptance walk LANDS the computed count exactly on the first decode\n"
    "# page boundary (the p41c exact-boundary snap: ncc % bs == 0): cross=LAND\n"
    "# (the r427 bank, 22 lines) or cross=SKIP (the r426 bank, 20 lines), both\n"
    "# EXACT; one worker alone (cross=SPLIT) or any other shape is DRIFT. The\n"
    "# pass-2 load depth is 12672 = 11 pages in both classes (CHUNKLOAD).\n")
CHUNK_TAIL_OLD = (
    "def flat(c):\n")
CHUNK_TAIL_NEW = (
    "def mtail(lines):\n"
    "    seq = collections.defaultdict(list)\n"
    "    for l in lines:\n"
    "        m = RX.search(ANSI.sub(\"\", l))\n"
    "        if m:\n"
    "            tok = int(m.group(4))\n"
    "            gb = float(m.group(6))\n"
    "            bpt = gb * 1e9 / tok if tok > 0 and gb > 0 else 0\n"
    "            seq[int(m.group(1))].append(\"idx\" if bpt < 1000 else (\"attn\" if bpt < 10000 else \"mam\"))\n"
    "    out = []\n"
    "    for w in sorted(seq):\n"
    "        s = seq[w]\n"
    "        out.append(str(len(s) - 1 - max(i for i, t in enumerate(s) if t == \"mam\")) if \"mam\" in s else \"-\")\n"
    "    return \",\".join(out)\n"
    "\n"
    "\n"
    "def flat(c):\n")
CHUNK_READ_OLD = (
    "    st, loads, loadbad, ks, fm2, fm2exp, fm3, retrieved = census(read(path))\n")
CHUNK_READ_NEW = (
    "    lines = read(path)\n"
    "    st, loads, loadbad, ks, fm2, fm2exp, fm3, retrieved = census(lines)\n"
    "    mt = mtail(lines)\n")
CHUNK_PRE_OLD = (
    "        exp = ilk\n")
CHUNK_PRE_NEW = (
    "        exp = ilk\n"
    "        exp3 = ilk\n")
CHUNK_EXP_OLD = (
    "        exp.update([(\"mam\", s) for s in mam])\n")
CHUNK_EXP_NEW = (
    "        exp.update([(\"mam\", s) for s in mam])\n"
    "        exp3 = exp + collections.Counter({(\"mam\", P): 1})\n")
CHUNK_LADDER_OLD = (
    "    if w0 == exp and w1 == exp:\n"
    "        cls = \"EXACT\"\n"
    "    elif kind == \"pre\" and stored == 0:\n"
    "        cls = \"EMPTY\"\n"
    "    elif kind == \"plan\" and pt <= 0:\n"
    "        cls = \"UNREAD\"\n"
    "    elif asrun is not None and w0 == asrun and w1 == asrun:\n"
    "        cls = \"ILK+PLAN\"\n"
    "    else:\n"
    "        cls = \"DRIFT\"\n"
    "    ref = asrun if cls == \"ILK+PLAN\" else exp\n")
CHUNK_LADDER_NEW = (
    "    cross = \"NA\"\n"
    "    if w0 == exp and w1 == exp:\n"
    "        cls = \"EXACT\"\n"
    "        cross = \"SKIP\" if kind == \"plan\" else \"NA\"\n"
    "    elif kind == \"plan\" and w0 == exp3 and w1 == exp3:\n"
    "        cls = \"EXACT\"\n"
    "        cross = \"LAND\"\n"
    "    elif kind == \"pre\" and stored == 0:\n"
    "        cls = \"EMPTY\"\n"
    "    elif kind == \"plan\" and pt <= 0:\n"
    "        cls = \"UNREAD\"\n"
    "        cross = \"NA\"\n"
    "    elif asrun is not None and w0 == asrun and w1 == asrun:\n"
    "        cls = \"ILK+PLAN\"\n"
    "    elif kind == \"plan\" and ((w0 == exp3 and w1 == exp) or (w0 == exp and w1 == exp3)):\n"
    "        cls = \"DRIFT\"\n"
    "        cross = \"SPLIT\"\n"
    "    else:\n"
    "        cls = \"DRIFT\"\n"
    "        cross = \"OTHER\"\n"
    "    ref = asrun if cls == \"ILK+PLAN\" else (exp3 if cross == \"LAND\" else exp)\n"
    "    m3 = sum(1 for w in (w0, w1) if w.get((\"mam\", P), 0) == 3)\n")
CHUNK_PRINT_OLD = (
    "          \"extra1={} missing1={}\".format(\n"
    "              tag, cls, pt, ct, stored, sum(exp.values()), dshape(e0), dshape(m0),\n"
    "              dshape(e1), dshape(m1)))\n")
CHUNK_PRINT_NEW = (
    "          \"extra1={} missing1={} mam3={} mtail={} cross={}\".format(\n"
    "              tag, cls, pt, ct, stored, sum(exp.values()), dshape(e0), dshape(m0),\n"
    "              dshape(e1), dshape(m1), m3, mt, cross))\n")
CHUNK_WW_OLD = (
    "  ww=$(sed -n 's/^chunk_census P1WIN stored=\\([0-9]*\\) .*/\\1/p' "
    "\"$D/chunkwin/win.txt\" 2>/dev/null | head -1)\n")
CHUNK_WW_NEW = CHUNK_WW_OLD + (
    "  crs=$(sed -n 's/^chunk_class P1WIN [A-Z+]* .* cross=\\([A-Z]*\\)$/\\1/p' "
    "\"$D/chunkwin/win.txt\" 2>/dev/null | head -1)\n")
CHUNK_GATE_ECHO_PREFIX = '  echo "chunk_gate pre='
CHUNK_GATE_ECHO_NEW = (
    "  echo \"chunk_gate pre=$CP_PRE win=$CP_CLS cross=${crs:-NA} pre_stored=${pw:-NA} win_stored=${ww:-NA} "
    "stores1=$3 s1eq=$s1eq\" | tee -a \"$D/markers.txt\"")
P1WINDOW_OK_PREFIX = '    echo "R427_A_P1WINDOW_OK (pre='
P1WINDOW_OK_NEW = (
    "    echo \"R428_A_P1WINDOW_OK (pre=$CP_PRE win=EXACT cross=${crs:-NA} s1eq=1: the pass-1 window holds "
    "EXACTLY the probe's chunk plan per worker -- N Stored = the chunk SIZE, the lines = idx {8064, 4608, "
    "1152, 1152} + attn the same + mamba {1152, 1152} [cross=SKIP: the MTP walk jumped the 14976 boundary "
    "-- the r426 bank, 20 lines] or {1152, 1152, 1152} [cross=LAND: the walk landed the computed count "
    "exactly on 14976 and the p41c exact-boundary snap banked it -- the r427 bank, 22 lines] x 2 workers; "
    "both classes legitimate, a SPLIT or any other shape DRIFT)\"")
P1WINDOW_FAIL_PREFIX = '    echo "R427_A_P1WINDOW: FAIL (pre='
P1WINDOW_FAIL_NEW = (
    "    echo \"R428_A_P1WINDOW: FAIL (pre=$CP_PRE win=$CP_CLS cross=${crs:-NA} s1eq=$s1eq -- EXACT is the "
    "green class [cross=SKIP or LAND, both legitimate: the MTP acceptance walk either jumps the first "
    "decode page boundary or lands on it exactly]; ILK+PLAN = the interlock's lagged spans landed inside "
    "the window [the warm trigger did not flush them]; win DRIFT = a store shape the plan does not model "
    "[cross=SPLIT = one worker's third mamba object alone -- the two TP workers read ONE scheduler count; "
    "the chunk_class line names the extra + missing cells per worker]; read $D/chunkwin/win.txt)\"")
CHUNKLOAD_OK_PREFIX = '    echo "R427_A_CHUNKLOAD_OK ('
CHUNKLOAD_OK_NEW = (
    "    echo \"R428_A_CHUNKLOAD_OK (every load event attn == idx == P*k with k in the banked k-set: 12672 = "
    "11 pages x 1152 -- the deepest plan boundary not beyond the prompt; the crossing boundary 14976 [banked "
    "in the LAND class] lies past the 14931-token prompt, its object never the identical prompt's prefix; "
    "the joint lookup's answer in BOTH crossing classes)\"")
LEDGER_OLD = "| lineage=${RTLG:-lineage=NA} |"
LEDGER_NEW = "| ${RTLG:-lineage=NA} |"

# ---- the ship's own texts (the r427 header, the r428 ids + the arm T bullet)
SHIP_INTRO = r"""# r428_ship_genfix.sh -- ship the r428 GENERATOR FIX ROUND leg tool set to
# the rig. NO image, NO engine bytes: the p74t image is BUILT and in place
# (r422, PR #409); this ship moves only the leg's own instruments:
"""

SHIP_MX_BULLETS = base.replace_once(
    gt27.SHIP_MX_BULLETS,
    "#   - the mx registry's offline CPU proof (r427_mxproof.py: the same\n"
    "#     transient recipe -- docker run --rm --network none, NO engine boot,\n"
    "#     NO GPU -- the registry on the image's own torch over the installed\n"
    "#     kit adapter's two connector classes: the line forms, the HIT arm,\n"
    "#     the miss arm, the zero-row law, the batched delegation, the\n"
    "#     deferred install, the capture-failure law; it prints ITS OWN\n"
    "#     R427_MXPROOF_OK marker, which the runner greps by that name; a\n"
    "#     FAIL = REFUSAL, no live leg on an unreadable registry)\n",
    "#   - the mx registry's offline CPU proof (r428_mxproof.py: the r428\n"
    "#     derivation of the r427 proof + ARM T THE PREFIX COUPLING -- the\n"
    "#     same transient recipe, docker run --rm --network none, NO engine\n"
    "#     boot, NO GPU; the proof mounts THIS LEG'S RUNNER, extracts its\n"
    "#     census seat, prints its OWN registry lines through the image's\n"
    "#     OWN system_utils._add_prefix and reads them back by that census\n"
    "#     [plain + colored + bare; the r427 column-0 tests beside as the\n"
    "#     blind control]; it prints ITS OWN R428_MXPROOF_OK marker, which\n"
    "#     the runner greps by that name; a FAIL = REFUSAL, no live leg on a\n"
    "#     registry the census cannot read)\n",
    "the ship mx proof bullet")

SHIP_RUNNER_BULLET = r"""#   - the derived runner (r428_genfix_mxrt_p74t.sh, the r427 derivation:
#     the r427 cell-C leg VERBATIM [the churn cell + the r421 slot-plan
#     gates + the FM census + the round-trip census under the fix-round
#     reader laws + the warm trigger + the chunk-plan gate + the battery
#     v2 (the oracle v2 BYTE-IDENTICAL) + THE MX CENSUS] + THE r428 FIXES
#     [the census prefix law + the ninth gate MXFORM; MXPOS idx-scoped +
#     the mamba seat's start geometry RECORDED; the chunk reader's
#     crossing-step class (cross=SKIP / LAND, both EXACT); the retired
#     texts; the ledger echo] -- ONE verdict)
"""

SHIP_DERIVED = (
    "# DERIVED, NEVER HAND-EDITED: this file too is the output of\n"
    "# tools/ar/r428_make_runner.py (over the tracked r427 ship tool, md5\n"
    "# @@SHIP_SRC_MD5@@) -- the runner md5 pin below is computed from the\n"
    "# EMITTED runner bytes, never typed; the derivation diff ships at\n"
    "# tools/ar/r428_overlays/DERIVATION-r428_ship_genfix.sh.diff\n")

SHIP_BANNER = base.replace_once(
    _ids(gt27.SHIP_BANNER),
    'echo "== r427 degenerate-rate ship (the r427 vehicle [the r420 probe + the r424 round-trip registry ',
    'echo "== r428 generator-fix ship (the r427 vehicle [the r420 probe + the r424 round-trip registry ',
    "the ship banner head")
SHIP_BANNER = base.replace_once(
    SHIP_BANNER,
    "+ the r426 cell-C leg carried ",
    "+ the r427 cell-C leg carried ",
    "the ship banner carried leg")
SHIP_BANNER = base.replace_once(
    SHIP_BANNER,
    "+ THE BATTERY v2 + THE MX CENSUS -- cell F retired, GREEN in the r426 bank)",
    "+ THE BATTERY v2 + THE MX CENSUS v2 [THE PREFIX LAW + the crossing-step class] -- cell F retired, "
    "GREEN in the r426 bank)",
    "the ship banner census")

SHIP_MD5_OK = _ids(gt27.SHIP_MD5_OK)
SHIP_HARDSTOP = _ids(gt27.SHIP_HARDSTOP)
