"""r428 -- the splice flow: derive() over the tracked r427 runner + ship.

Order of edits (every count measured against the bytes AFTER the steps
above it):
  (0)  the sources, md5-gated: the tracked r427 runner (the cell-C body +
       the battery v2 + the mx census v1) + its ship tool
  (1)  the pins: the r427 pin set proven on the SOURCE body (the kit rows
       three-way, the vehicle files, the build log), the r427 vehicles
       RE-DERIVED by their own makers at emit time (the oracle v2 + the mx
       overlay -- they ride r428 BYTE-IDENTICAL) and the r428 mx proof
       derived by ITS OWN maker, each md5-gated against its pin and against
       the file on disk (two readers, one pin)
  (2a) the mx census heredoc -> MX_PY v2 (THE PREFIX LAW + the pfx / nopfx
       / stray accounting + the tier-scoped position terms + the start
       geometry; the r427 census matched at column 0 and read 0 of 2392)
  (2b) the mx gate block -> MX_MAIN v2 (the ninth gate MXFORM; MXPOS
       idx-scoped; MXPOSMAM RECORDED, never gated; the MXV terms)
  (2c) the mx proof pins (MXPROOF=$R/r428/r428_mxproof.py + its md5 +
       RUNNER_SH = the launch path the mx proof mounts for arm T)
  (2d) the three battery texts the live record retired (BAT_EDITS; the
       oracle v2 bytes UNTOUCHED)
  (3)  THE CHUNK EDITS on the R427_ bytes: the crossing-step class (cross =
       SKIP / LAND, both EXACT; SPLIT / OTHER = DRIFT; mam3 + mtail
       RECORDED), the gate echo + the P1WINDOW / CHUNKLOAD restatements,
       the ledger echo
  (4)  the R427_ id swap + the ledger id + the leg dir + the verdict
       marker rename
  (5)  the mx proof preflight: the RSMD gate (the launch-path runner's md5
       -- arm T reads the census seat from those bytes), the runner mount,
       the operands, the OK text; the proof command line re-proven to carry
       the r420 block's own SP/LD_LIBRARY_PATH prefix
  (6)  the banner + the NEXT lines (R428_ prefixes, read after the swap)
  (7)  THE QUOTE LAW over the final body
  (8)  the head + the ship (the pinned runner md5 from the EMITTED bytes;
       the launch-window witness + THE RUNNER_SH THREE-WAY WITNESS: the
       runner's pin == the ship's scp target == the LAUNCH path)
"""

import hashlib
import re

import r425_make_runner as prev
import r427_gen_splice as gs27
import r428_gen_text as text
import r428_shell_blocks as sb

base = prev.base

SRC_REL = "tools/ar/r427_degrate_mxrt_p74t.sh"
SRC_MD5 = "1886ecc86f08ac119f05cdb5b9cd3ddd"
SHIP_SRC_REL = "tools/ar/r427_ship_degrate.sh"
SHIP_SRC_MD5 = "5b7dbd4f3e0910762067acd80e0aae41"

OUT_REL = "tools/ar/r428_genfix_mxrt_p74t.sh"
SHIP_OUT_REL = "tools/ar/r428_ship_genfix.sh"
DIFF_DIR_REL = "tools/ar/r428_overlays"
DIFF_RUNNER_REL = DIFF_DIR_REL + "/DERIVATION-r428_genfix_mxrt_p74t.sh.diff"
DIFF_SHIP_REL = DIFF_DIR_REL + "/DERIVATION-r428_ship_genfix.sh.diff"

LEGDIR = "/root/build/p77_r428_genfix_mxrt"
RUNNER_SH = "/root/build/r428_genfix_mxrt_p74t.sh"
LAUNCH = ("nohup setsid bash " + RUNNER_SH + " > " + LEGDIR
          + "/leg.log 2>&1 < /dev/null &")

# THE VEHICLES' PINS (the r427 vehicles ride BYTE-IDENTICAL; the r428 proof
# is its maker's emitted bytes -- the in-image preflight is the proof of record)
MXRT_REL = gs27.MXRT_REL
MXRT_MD5 = gs27.MXRT_MD5
R424_REL = gs27.R424_REL
R424_MD5 = gs27.R424_MD5
ORACLE_REL = gs27.ORACLE_REL
ORACLE_MD5 = gs27.ORACLE_MD5
MXPROOF_REL = "tools/ar/r428_mxproof.py"
MXPROOF_MD5 = "32b40915eda205fce5852e53a59de784"
MXPROOF_MAKE = "tools/ar/r428_mxproof_make.py"

# ---- the r427 source anchors (every one a whole source line / region) ----
# the mx census heredoc seat + the r427 census's last python line
MX_SEAT = '  python3 - "$D/bat/win" "$D/serveC_afterbat.log" <<\'PYEOF\'\n'
MX_LAST27 = '          boot["rtfail"], tot["missing"]))\n'
# the r428 census's own last line (the gate print; its own fusion witness:
# the heredoc closes with a blank line + PYEOF right after it)
MX_LAST28 = '          tot["stray"], all_names, boot_names, boot["mam_s0"], boot["mam_s1"]))\n'
# the mx gate block: the r427 title line through the MX_END echo
MX_TITLE27 = base.U(gs27.sb.MX_MAIN).split("\n")[1]
MX_END27 = 'echo "R427_MX_END $(date -u +%Y-%m-%dT%H:%M:%SZ) $MXV"'
# the r428 gate block (its one R427_ id -- MX_END -- normalized; the raw
# block registered for the plus_law census like every J'd block)
MX_MAIN28 = re.sub(r"R427_", "R428_", prev.J(sb.MX_MAIN))
MX_CMD_HEAD = " /opt/venv/bin/python /tmp/mx.py "


def derive_vehicles(report):
    """THE VEHICLES by their OWN makers, re-derived at emit time and
    md5-gated against their pins (a drifted bank, runner or vehicle source
    refuses the emit); each maker's own reported md5 cross-read against the
    file on disk -- two readers, one pin. The r427 vehicles ride r428
    byte-identical; the r428 mx proof is its maker's output."""
    mxrt = gs27._maker("tools/ar/r427_mxrt_block.py", "R427_MXRT_BLOCK_OK", "the mx overlay maker")
    report.append("R428_MXRT " + mxrt)
    m = re.search(r" new=([0-9a-f]{32}) ", mxrt)
    if not m or m.group(1) != MXRT_MD5:
        prev._fail("the mx overlay maker", f"its own new= md5 {m.group(1) if m else None} != pin {MXRT_MD5}")
    bank = gs27._maker("tools/ar/r427_bank_defs.py", "R427_BANK_OK", "the oracle v2 maker")
    report.append("R428_BANK " + bank)
    m = re.search(r" oracle_v2_md5=([0-9a-f]{32}) ", bank)
    if not m or m.group(1) != ORACLE_MD5:
        prev._fail("the oracle v2 maker", f"its own md5 {m.group(1) if m else None} != pin {ORACLE_MD5}")
    mxp = gs27._maker(MXPROOF_MAKE, "R428_MXPROOF_MAKE_OK", "the mx proof maker")
    report.append("R428_MXPROOF_MAKE " + mxp)
    m = re.search(r" md5=([0-9a-f]{32}) ", mxp)
    if not m or m.group(1) != MXPROOF_MD5:
        prev._fail("the mx proof maker", f"its own md5 {m.group(1) if m else None} != pin {MXPROOF_MD5}")
    for rel, pin, what in ((MXRT_REL, MXRT_MD5, "the r427 probe overlay"),
                           (R424_REL, R424_MD5, "the r424 derivation source"),
                           (ORACLE_REL, ORACLE_MD5, "the oracle v2"),
                           (MXPROOF_REL, MXPROOF_MD5, "the r428 mx proof")):
        try:
            got = base._md5_file(prev.ROOT / rel)
        except OSError as exc:
            got = "UNREADABLE (" + str(exc.__class__.__name__) + ")"
        if got != pin:
            prev._fail(what, f"md5 {got} != the pinned {pin}")
    report.append("R428_VEHICLES_OK overlay=" + MXRT_MD5 + " r424=" + R424_MD5
                  + " oracle_v2=" + ORACLE_MD5 + " mxproof=" + MXPROOF_MD5)


def derive():
    src = prev.read_src(SRC_REL, SRC_MD5)
    stext = prev.read_src(SHIP_SRC_REL, SHIP_SRC_MD5)
    report = []
    body = src[src.index("set -uo pipefail"):]
    carried = body

    # ---- (1) the pins + the vehicles ----
    # THE r427 PIN SET on the SOURCE body: the r425 set with its overlay row
    # moved to the r427 vehicle (the r427 splice re-pinned OVERLAY_DET_MD5;
    # derive_pins reads the module tuple -- swapped for this call only)
    rc = list(prev.RUNNER_CONSTS)
    if sum(1 for n, _ in rc if n == "OVERLAY_DET_MD5") != 1:
        prev._fail("the pin set", "OVERLAY_DET_MD5 is not exactly one r425 runner constant")
    prev.RUNNER_CONSTS = tuple((n, MXRT_MD5 if n == "OVERLAY_DET_MD5" else m) for n, m in rc)
    try:
        prev.derive_pins(body, report)
    finally:
        prev.RUNNER_CONSTS = tuple(rc)
    derive_vehicles(report)
    oracle_v2 = gs27._oracle_text()
    mx_prefix = gs27._mx_prefix(body)
    report.append(f"R428_MXPREFIX_OK len={len(mx_prefix)} oracle_v2_bytes={len(oracle_v2)}")
    if not sb.MX_PY.endswith(MX_LAST28):
        prev._fail("the r428 census heredoc", "its last line is not the gate print's close (the fusion witness)")
    if not MX_MAIN28.startswith("\n# ") or not MX_MAIN28.endswith(
            'echo "R428_MX_END $(date -u +%Y-%m-%dT%H:%M:%SZ) $MXV"\n'):
        prev._fail("the r428 gate block", "its first byte / last line moved (the span witness)")

    # ---- (2a) the mx census heredoc -> MX_PY v2 ----
    if body.count(MX_SEAT) != 1:
        prev._fail("the mx census heredoc", f"the seat occurs {body.count(MX_SEAT)}x (want 1)")
    body = prev.brep(body, MX_SEAT, MX_LAST27, MX_SEAT + sb.MX_PY, "the mx census heredoc")
    if body.count(sb.MX_PY + "\nPYEOF\n") != 1:
        prev._fail("the mx census heredoc", "the new census is not closed by a blank line + PYEOF exactly once")

    # ---- (2b) the mx gate block -> MX_MAIN v2 ----
    body = prev.span_replace(body, MX_TITLE27, MX_END27, MX_MAIN28[1:], "the mx gate block")

    # ---- (2c) the mx proof pins ----
    pins = base.fill(text.PINS_MXPROOF_BLOCK, {"MXPROOF_MD5": MXPROOF_MD5}, set())
    body = prev.brep(body, text.PINS_MXPROOF_START, text.PINS_MXPROOF_END, pins, "the mx proof pins")

    # ---- (2d) the retired battery texts ----
    for what, old, new in sb.BAT_EDITS:
        body = prev.rep1(body, old, new, what)

    # ---- (3) THE CHUNK EDITS (R427_ bytes: before the id swap) ----
    for what, old, new in (
            ("the chunk-plan comment", text.CHUNK_COMMENT_OLD, text.CHUNK_COMMENT_NEW),
            ("the mtail reader", text.CHUNK_TAIL_OLD, text.CHUNK_TAIL_NEW),
            ("the chunk read", text.CHUNK_READ_OLD, text.CHUNK_READ_NEW),
            ("the pre expectation", text.CHUNK_PRE_OLD, text.CHUNK_PRE_NEW),
            ("the LAND expectation", text.CHUNK_EXP_OLD, text.CHUNK_EXP_NEW),
            ("the class ladder", text.CHUNK_LADDER_OLD, text.CHUNK_LADDER_NEW),
            ("the class line", text.CHUNK_PRINT_OLD, text.CHUNK_PRINT_NEW),
            ("the crossing read", text.CHUNK_WW_OLD, text.CHUNK_WW_NEW)):
        body = prev.rep1(body, old, new, what)
    for what, prefix, new in (
            ("the chunk_gate echo", text.CHUNK_GATE_ECHO_PREFIX, text.CHUNK_GATE_ECHO_NEW),
            ("the P1WINDOW OK line", text.P1WINDOW_OK_PREFIX, text.P1WINDOW_OK_NEW),
            ("the P1WINDOW FAIL line", text.P1WINDOW_FAIL_PREFIX, text.P1WINDOW_FAIL_NEW),
            ("the CHUNKLOAD OK line", text.CHUNKLOAD_OK_PREFIX, text.CHUNKLOAD_OK_NEW)):
        body = prev.lrep(body, prefix, new, what)
    body = prev.rep1(body, text.LEDGER_OLD, text.LEDGER_NEW, "the ledger echo")

    # ---- (4) the id swaps + the ledger id + the leg dir + the verdict marker ----
    body = re.sub(r"R427_", "R428_", body)
    body = prev.rep_n(body, "r427_hypotheses", "r428_hypotheses", 2, "the ledger id")
    body = prev.rep1(body, "D=$R/p77_r427_degrate_mxrt\n", "D=$R/p77_r428_genfix_mxrt\n", "the leg dir")
    body = prev.rep_n(body, "R428_DEGRATE_VERDICT", "R428_GENFIX_VERDICT", 2, "the verdict marker")

    # ---- (5) the mx proof preflight ----
    body = prev.rep1(body, text.MX_HEAD_TITLE_OLD, text.MX_HEAD_TITLE_NEW, "the mx preflight title")
    body = prev.rep1(body, text.MX_HEAD_SHIP_OLD, text.MX_HEAD_SHIP_NEW, "the mx preflight ship text")
    body = prev.rep1(body, text.MX_HEAD_COMMENT_OLD, text.MX_HEAD_COMMENT_NEW, "the mx preflight comment")
    body = prev.rep1(body, text.MX_R424_GATE_END, text.MX_R424_GATE_END + text.RSMD_GATE,
                     "the runner md5 gate")
    body = prev.rep1(body, text.MX_MOUNT_OLD, text.MX_MOUNT_NEW, "the runner mount")
    body = prev.rep1(body, text.MX_OPERAND_OLD, text.MX_OPERAND_NEW, "the proof operands")
    body = prev.rep1(body, text.MX_OK_OLD, text.MX_OK_NEW, "the mx preflight OK text")
    # THE OPERAND LAW: the runner operands ride INSIDE the -c command string
    # (a fourth single-quoted span; its md5 double-quoted outside) -- after
    # the closing quote they would be bash -c's positional parameters and the
    # proof would run without a runner (arm T REFUSED on the rig)
    mx_cmd = [ln for ln in body.split("\n") if ln.startswith("  '" + mx_prefix + MX_CMD_HEAD)]
    if len(mx_cmd) != 1 or not mx_cmd[0].endswith('--runner /tmp/runner.sh --runner-md5 \'"$RSMD" \\'):
        prev._fail("the mx proof command line",
                   f"{len(mx_cmd)} lines carry the prefix; "
                   f"tail={mx_cmd[0][-60:] if mx_cmd else None!r}")

    # ---- (6) the banner + the NEXT lines ----
    body = prev.lrep(body, 'echo "R428_LMC_BEGIN ', text.BEGIN, "the leg banner")
    body = prev.lrep(body, '  echo "R428_NEXT: the GREEN close-out through THE GATED LANDING TOOL',
                     text.NEXT_GREEN, "the GREEN next line")
    body = prev.lrep(body, '  echo "R428_NEXT: read the corpora FIRST -- ', text.NEXT_RED,
                     "the RED next line")

    # ---- (7) THE QUOTE LAW over the final body ----
    gs27.quote_law(body, report)

    # ---- (8) the head + the ship ----
    head = base.fill(text.HEAD_A, {"SRC_MD5": SRC_MD5, "LAUNCH": LAUNCH}, set()) + text.HEAD_B
    runner = "#!/bin/bash\n" + head + body
    ship, runner_md5 = build_ship(stext, runner)
    raw_extra = [text.HEAD_A, text.HEAD_B, text.PINS_MXPROOF_BLOCK, oracle_v2]
    return {"runner": runner, "ship": ship, "md5": runner_md5, "carried": carried,
            "report": report, "raw_extra": raw_extra, "oracle_v2": oracle_v2}


def build_ship(stext, runner):
    """The r428 ship: the r427 body under the id swaps, the pinned runner
    md5 computed from the EMITTED bytes, a fresh header whose unchanged
    bullets / refuse / launch blocks are EXTRACTED from the r427 header (the
    r427 overlay bullet rides beside the r424 one), the mx proof moved to
    its r428 dir + pin in the clean loop + the md5 checks + the scp set +
    the rig-side verify, and the launch echo."""
    runner_md5 = hashlib.md5(runner.encode("utf-8")).hexdigest()
    # SHIP_MX_BULLETS carries THREE bullets (the r427 probe overlay + its
    # offline proof + the r424 derivation source: the r427 header's L6-25, the
    # proof bullet restated for r428) -- extracted ONCE, beside the r416 /
    # r420 / rt bullets and the refuse + launch blocks, verbatim from r427
    b416 = prev.bext(stext, "#   - the r416 control overlay (the committed r416 bytes: the N2 twin --\n",
                     "#     the stride-blind readback stays INERT beside the wrap)\n", "the ship r416 bullet")
    b420 = prev.bext(stext, "#   - the offline CPU proof (r420_probeproof_p74s.py: the r418 recipe,\n",
                     "#     FAIL = REFUSAL, no live leg on a broken vehicle)\n", "the ship r420 proof bullet")
    brt = prev.bext(stext, "#   - the rt registry's offline CPU proof (r424_rtproof.py: the same\n",
                    "#     FAIL = REFUSAL, no live leg on an unreadable registry)\n", "the ship rt proof bullet")
    refuse = prev.bext(stext, "# The ship REFUSES unless: the eight files are TRACKED-COMMITTED-CLEAN\n",
                       "#   ARC_RIG=<user>@<rig-host> tools/ar/r427_ship_degrate.sh\n", "the ship refusal block")
    launch = prev.bext(stext, "# Then the LAUNCH in a SEPARATE ssh call (the ssh-ship-race law; the\n",
                       "#   EXIT-trap W14 CLEAN restore fires at the runner's close-out)\n", "the ship launch block")
    head = (text.SHIP_INTRO + text.SHIP_MX_BULLETS + b416 + b420 + brt
            + text.SHIP_RUNNER_BULLET
            + base.fill(text.SHIP_DERIVED, {"SHIP_SRC_MD5": SHIP_SRC_MD5}, set()) + refuse + launch
            + text.SHIP_HARDSTOP)
    # THE HEADER-BULLET CENSUS: every bullet exactly once (a doubled bullet
    # was the first draft's defect -- two extractions of the same r427 lines)
    for needle in ("#   - the r427 probe overlay (tools/ar/r427_overlays/\n",
                   "#   - the mx registry's offline CPU proof (r428_mxproof.py: the r428\n",
                   "#   - the r424 probe overlay (tools/ar/r424_overlays/r424_rt_probe_det.py\n",
                   "#   - the r416 control overlay (the committed r416 bytes: the N2 twin --\n",
                   "#   - the offline CPU proof (r420_probeproof_p74s.py: the r418 recipe,\n",
                   "#   - the rt registry's offline CPU proof (r424_rtproof.py: the same\n",
                   "#   - the derived runner (r428_genfix_mxrt_p74t.sh, the r427 derivation:\n"):
        if head.count(needle) != 1:
            prev._fail("the ship header bullets", f"{needle[:48]!r} occurs {head.count(needle)}x (want exactly 1)")
    head = prev.rep_n(head, "tools/ar/r427_ship_degrate.sh", "tools/ar/r428_ship_genfix.sh", 1,
                      "the header recipe id")
    head = prev.rep_n(head, "r427_degrate_mxrt_p74t.sh", "r428_genfix_mxrt_p74t.sh", 1,
                      "the header launch runner id")
    head = prev.rep_n(head, "p77_r427_degrate_mxrt", "p77_r428_genfix_mxrt", 2, "the header legdir id")
    head = prev.rep_n(head, "R427_DEGRATE_VERDICT", "R428_GENFIX_VERDICT", 1, "the header verdict id")

    body = stext[stext.index("set -euo pipefail"):]
    body = prev.rep1(body, "'[r]427_degrate_mxrt_p74t.sh'", "'[r]428_genfix_mxrt_p74t.sh'",
                     "the ship live-leg pattern")
    body = prev.rep_n(body, "r427_degrate_mxrt_p74t.sh", "r428_genfix_mxrt_p74t.sh", 5, "the ship runner id")
    body = prev.rep1(body, "an r427 runner process is live", "an r428 runner process is live",
                     "the live-leg refusal")
    body = prev.rep_n(body, "tools/ar/r427_ship_degrate.sh", "tools/ar/r428_ship_genfix.sh", 1,
                      "the ship self id")
    body = re.sub(r"R427_", "R428_", body)
    body = prev.rep_n(body, "R428_DEGRATE_VERDICT", "R428_GENFIX_VERDICT", 1, "the ship verdict poll id")
    body = prev.rep1(body, "LEGDIR=/root/build/p77_r427_degrate_mxrt\n",
                     "LEGDIR=/root/build/p77_r428_genfix_mxrt\n", "the ship legdir id")

    # ---- the r428 mx proof: dir + pin + scp + verify (the r427 overlay stays in $DST427) ----
    body = prev.rep1(body, "DST427=/root/build/r427\n", "DST427=/root/build/r427\nDST428=/root/build/r428\n",
                     "the ship r428 dir")
    body = prev.rep1(body, "MXPROOF=tools/ar/r427_mxproof.py\nMXPROOF_MD5=" + gs27.MXPROOF_MD5 + "\n",
                     "MXPROOF=" + MXPROOF_REL + "\nMXPROOF_MD5=" + MXPROOF_MD5 + "\n",
                     "the ship mx proof pin")
    body = prev.rep1(body, 'ssh "$RIG" "mkdir -p $DST $DST427 $LEGDIR" < /dev/null\n',
                     'ssh "$RIG" "mkdir -p $DST $DST427 $DST428 $LEGDIR" < /dev/null\n', "the ship mkdir")
    body = prev.rep1(body, 'scp -q "$REPO/$MXPROOF" "$RIG:$DST427/r427_mxproof.py"\n',
                     'scp -q "$REPO/$MXPROOF" "$RIG:$DST428/r428_mxproof.py"\n', "the ship mx proof scp")
    mxp_ver_old = ('R=$(ssh "$RIG" "md5sum $DST427/r427_mxproof.py | cut -d\' \' -f1" < /dev/null)\n'
                   '[ "$R" = "$MXPROOF_MD5" ] \\\n'
                   '  || { echo "R428_SHIP_MD5_MISMATCH r427_mxproof.py rig=$R local=$MXPROOF_MD5"; exit 1; }\n')
    mxp_ver_new = mxp_ver_old.replace("$DST427/", "$DST428/").replace("r427_mxproof.py", "r428_mxproof.py")
    body = prev.rep1(body, mxp_ver_old, mxp_ver_new, "the ship mx proof verify")
    body = prev.lrep(body, 'echo "R428_SHIP_MD5_OK (7 files: ', text.SHIP_MD5_OK, "the ship md5-ok line")
    body = prev.rep1(body, "the r427 mx registry proof]",
                     "the r428 mx registry proof incl. arm T: the prefix coupling -- the proof mounts "
                     "THIS runner's census seat]", "the ship proof text")
    body = prev.lrep(body, "RUNNER_MD5=", "RUNNER_MD5=" + runner_md5, "the emitted runner md5 pin")
    body = prev.lrep(body, 'echo "== r427 degenerate-rate ship (', text.SHIP_BANNER, "the ship banner")
    ship = "#!/bin/bash\n" + head + body

    # THE LAUNCH-WINDOW WITNESS: the header line, the ship's echo line and
    # the runner's own header carry ONE launch command, byte-equal.
    hl = [ln for ln in ship.split("\n") if ln.startswith("#   ssh <user>@<rig-host> 'nohup setsid")]
    sl = [ln for ln in ship.split("\n") if ln.startswith(base.LAUNCH_ECHO_PREFIX)]
    rl = [ln for ln in runner.split("\n") if ln.startswith("#   ssh <user>@<rig-host> 'nohup setsid")]
    if len(hl) != 1 or len(sl) != 1 or len(rl) != 1:
        prev._fail("the launch witness", f"header={len(hl)} ship={len(sl)} runner={len(rl)} (want 1 each)")
    else:
        payload = sl[0][sl[0].index('"') + 1:sl[0].rindex('"')]
        if not payload.startswith("  ssh "):
            prev._fail("the launch witness", f"the echo payload lost its 2-space lead: {payload!r}")
        want = "#   " + payload[2:].replace("$LEGDIR", LEGDIR)
        if hl[0] != want or rl[0] != want:
            prev._fail("the launch witness", f"the three launch lines disagree: hl={hl[0]!r} "
                                             f"rl={rl[0]!r} want={want!r}")
    # THE RUNNER_SH THREE-WAY WITNESS: the runner's pin == the ship's scp
    # target == the LAUNCH path (the mx proof mounts the launch-path bytes)
    pin = [ln for ln in runner.split("\n") if ln.startswith("RUNNER_SH=")]
    scp = [ln for ln in ship.split("\n") if ln.startswith('scp -q "$REPO/$RUNNER" ')]
    if (len(pin), len(scp)) != (1, 1):
        prev._fail("the runner_sh witness", f"pin lines={len(pin)} scp lines={len(scp)} (want 1 each)")
    else:
        pin_path = pin[0].split()[0].split("=", 1)[1]
        scp_path = scp[0].split('"')[-2].split(":", 1)[1]
        if not (pin_path == scp_path == RUNNER_SH and LAUNCH.startswith("nohup setsid bash " + RUNNER_SH)):
            prev._fail("the runner_sh witness",
                       f"pin={pin_path!r} scp={scp_path!r} launch={LAUNCH!r} (want all {RUNNER_SH!r})")
    return ship, runner_md5
