"""r427 -- the splice flow: derive() over the tracked r426 runner + ship.

Order of edits (every count measured against the bytes AFTER the steps
above it):
  (1)  the pins: the r426 pin set proven on the SOURCE body (the kit rows
       three-way, the vehicle files, the r422 build log -- its
       OVERLAY_DET_MD5 const names the r424 vehicle), then the r427
       vehicles RE-DERIVED by their own makers at emit time (the oracle v2
       from the r426 bank + the tracked r426 runner, the mx overlay from
       the committed r424 vehicle) and md5-gated against their pins
  (2)  the battery span (the r426 battery + cell-F functions) -> the
       battery v2 functions + THE MX CENSUS functions (the readers FILLED:
       the oracle v2 bytes = its maker's emitted file, byte-exact)
  (3)  the cell F main block -> THE MX CENSUS gates (cell F retired,
       GREEN in the r426 bank)
  (4)  the R426_ id swap + the ledger id + the leg dir + the verdict
       marker rename
  (5)  the overlay pins (the r427 vehicle in the bind seat + its r424
       derivation source + the mx proof) + the overlay refusal text
  (6)  the mx proof preflight BEFORE the W14 stop (its docker command
       carries the r420 proof block's own SP/LD_LIBRARY_PATH prefix,
       extracted from the body, never retyped) + THE VERIFIED W14 STOP
       (the attempt-1 record: the stop is a GATE -- no radiance-test
       process AND no listener on host port 8000, else exit 1)
  (6b) the identity gate -> A HARD STOP (the responder on host port 8000
       must be this leg's identity AND its own live EngineCore, else exit 1)
  (6c) THE QUOTE LAW over the final body: every proof command line ends
       OUTSIDE its single quotes and is followed by its host redirect
  (7)  the banner + the verdict terms + the NEXT lines + the head + the ship
"""

import hashlib
import re
import subprocess
import sys

import r425_make_runner as prev
import r427_bank_defs as bank_defs
import r427_gen_text as text
import r427_shell_blocks as sb

base = prev.base

SRC_REL = "tools/ar/r426_oracle_stab_p74t.sh"
SRC_MD5 = "431d86ccee221a4896b493d09ca16e3a"
SHIP_SRC_REL = "tools/ar/r426_ship_oracle.sh"
SHIP_SRC_MD5 = "873f69d3e47162daaf04b7b4132e30e6"

OUT_REL = "tools/ar/r427_degrate_mxrt_p74t.sh"
SHIP_OUT_REL = "tools/ar/r427_ship_degrate.sh"
DIFF_DIR_REL = "tools/ar/r427_overlays"
DIFF_RUNNER_REL = DIFF_DIR_REL + "/DERIVATION-r427_degrate_mxrt_p74t.sh.diff"
DIFF_SHIP_REL = DIFF_DIR_REL + "/DERIVATION-r427_ship_degrate.sh.diff"

LEGDIR = "/root/build/p77_r427_degrate_mxrt"
LAUNCH = ("nohup setsid bash /root/build/r427_degrate_mxrt_p74t.sh > " + LEGDIR
          + "/leg.log 2>&1 < /dev/null &")

# THE r427 VEHICLES' PINS (the in-image proofs ran over THESE bytes -- the
# staged transient banked at preflight_mx/; a changed vehicle = re-proof)
MXRT_REL = "tools/ar/r427_overlays/r427_mxrt_probe_det.py"
MXRT_MD5 = "52cef638be7e194a0e3baacf780c246f"
R424_REL = "tools/ar/r424_overlays/r424_rt_probe_det.py"
R424_MD5 = "7efb846eb1563d9e356d0db29e038f2d"
MXPROOF_REL = "tools/ar/r427_mxproof.py"
MXPROOF_MD5 = "9e2a35bf955cad52900011a5c7cbb4ba"
ORACLE_REL = "tools/ar/r427_overlays/r427_oracle_v2.py"
ORACLE_MD5 = "7b4fa12490dd853f96fe74e55a9bc34f"

# ---- the r426 source anchors (every one a whole source line / region) ----
BAT_START = ("build_battery_payloads() {  # $1 = the battery dir  $2 = the probe json "
             "-- the 13 battery payloads")
CHURN_CELL_DEF = "churn_cell() {  # THE CHURN-CELL GATE: pass 1 (native + store) ->"
CELLF_START = ('boot_has() {  # boot_has <boot file> "<key=value ...>" -- each on '
               'an ARC_SERVE_ line')
CELLF_END = 'echo "R426_CELLF_END $(date -u +%Y-%m-%dT%H:%M:%SZ) ${CELLF_V:-NA}"'
PINS_OLD_START = "OVERLAY_DET=$R/r424/r424_rt_probe_det.py  # the cell-C FM2/FM3\n"
PINS_OLD_END = "OVERLAY_DET_MD5=7efb846eb1563d9e356d0db29e038f2d\n"
OVERLAY_SHIP_OLD = "ship tools/ar/r424_overlays/r424_rt_probe_det.py to $R/r424/ first"
OVERLAY_SHIP_NEW = "ship tools/ar/r427_overlays/r427_mxrt_probe_det.py to $R/r427/ first"
W14_STOP = "# ---- W14 stop (owns host port 8000; stopped, never killed) ----\n"
# the whole carried stop (read AFTER the id swap of step 4): the comment +
# the bare docker stop + the unverified STOPPED echo -- the attempt-1 leg
# never reached these lines (a stray quote swallowed them), and had it
# reached them they carried no gate
W14_STOP_OLD = (W14_STOP + 'docker stop radiance-test\n'
                + 'echo "R427_W14_STOPPED $(date -u +%H:%M:%SZ)"\n')
# the carried cell-C identity gate (read after the id swap): counted its
# FAIL and ran on -- the attempt-1 leg measured W14's engine through it
IDENT_OLD = ('if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED"; then\n'
             '  echo "R427_C_IDENTITY_OK"\n'
             'else\n'
             '  echo "R427_C_IDENTITY: FAIL"; GATE_FAIL=$((GATE_FAIL+1))\n'
             'fi\n')
VTERMS_OLD = "_cellf_${CELLF_V:-NA}"
VTERMS_NEW = "_mx_${MXV:-NA}"

# the r420 proof preflight's docker command line: its single-quoted command
# opens on the SP=.../export LD_LIBRARY_PATH=... prefix -- the SAME prefix
# the r424 block carries; the mx proof block takes it from these bytes
R420_CMD_RE = re.compile(r"(?m)^  '(SP=[^\n]*?torch/lib;) /opt/venv/bin/python /tmp/x\.py ")

# THE QUOTE LAW's host-redirect line: the line that MUST follow every proof
# command (the proof output lands on the HOST; inside the -c operand it
# lands in the container -- the attempt-1 signature)
REDIRECT_RE = re.compile(r'  > "\$D/[a-z0-9]+proof\.txt" 2>&1 \|\| true')


def quote_law(body, report):
    """THE QUOTE LAW (the attempt-1 record): every offline-proof docker
    command opens its single-quoted -c operand on the  'SP=  line; that
    line must END OUTSIDE the single quotes (an even quote count) and the
    NEXT line must be its host redirect. ONE stray trailing quote re-opens
    the segment and swallows every host line through the next apostrophe
    (the OK echo, the W14 stop, the STOPPED echo). bash -n is BLIND to the
    class -- the total quoting balances later in the file; this reader is
    not: the attempt-1 line carried 7 quotes, the emitted line carries 6."""
    lines = body.split("\n")
    seats = [i for i, ln in enumerate(lines) if ln.startswith("  'SP=")]
    bad = []
    for i in seats:
        n = lines[i].count("'")
        if n % 2:
            bad.append("body line {} ENDS INSIDE its single quotes ({} quotes)".format(i + 1, n))
        nxt = lines[i + 1] if i + 1 < len(lines) else "<EOF>"
        if not REDIRECT_RE.fullmatch(nxt):
            bad.append("body line {}: the host redirect did not follow ({!r})".format(i + 2, nxt[:70]))
    report.append("    [quote law] proof command seats={} (want 3) violations={}".format(len(seats), len(bad)))
    for b in bad:
        report.append("    [quote law] " + b)
    if len(seats) != 3 or bad:
        prev._fail("the quote law", "{} seats (want 3), {} violations: {}".format(len(seats), len(bad), bad[:3]))


def _maker(tool, marker, what):
    """Run a vehicle's own maker from the repo root and return its OK line
    (the emitted bytes are RE-DERIVED here, never read from a stale file)."""
    proc = subprocess.run([sys.executable, "-B", tool], cwd=str(prev.ROOT),
                          stdin=subprocess.DEVNULL, capture_output=True, timeout=900)
    out = proc.stdout.decode("utf-8", "replace")
    ok = [ln for ln in out.split("\n") if ln.startswith(marker + " ")]
    if proc.returncode != 0 or len(ok) != 1:
        tail = (out + proc.stderr.decode("utf-8", "replace")).strip()[-600:]
        prev._fail(what, f"rc={proc.returncode} ok_lines={len(ok)}: {tail}")
        return marker + " <<FAIL>>"
    return ok[0]


def derive_r427(report):
    """THE r427 VEHICLES by their OWN makers, re-derived at emit time and
    md5-gated against their pins (a drifted bank, runner or vehicle source
    refuses the emit); each maker's own reported md5 cross-read against the
    file on disk -- two readers, one pin."""
    mxrt = _maker("tools/ar/r427_mxrt_block.py", "R427_MXRT_BLOCK_OK", "the mx overlay maker")
    report.append("R427_MXRT " + mxrt)
    m = re.search(r" new=([0-9a-f]{32}) ", mxrt)
    if not m or m.group(1) != MXRT_MD5:
        prev._fail("the mx overlay maker", f"its own new= md5 {m.group(1) if m else None} != pin {MXRT_MD5}")
    bank = _maker("tools/ar/r427_bank_defs.py", "R427_BANK_OK", "the oracle v2 maker")
    report.append("R427_BANK " + bank)
    m = re.search(r" oracle_v2_md5=([0-9a-f]{32}) ", bank)
    if not m or m.group(1) != ORACLE_MD5:
        prev._fail("the oracle v2 maker", f"its own md5 {m.group(1) if m else None} != pin {ORACLE_MD5}")
    for rel, pin, what in ((MXRT_REL, MXRT_MD5, "the r427 probe overlay"),
                           (R424_REL, R424_MD5, "the r424 derivation source"),
                           (MXPROOF_REL, MXPROOF_MD5, "the mx proof"),
                           (ORACLE_REL, ORACLE_MD5, "the oracle v2")):
        try:
            got = base._md5_file(prev.ROOT / rel)
        except OSError as exc:
            got = "UNREADABLE (" + str(exc.__class__.__name__) + ")"
        if got != pin:
            prev._fail(what, f"md5 {got} != the pinned {pin}")
    report.append("R427_VEHICLES_OK overlay=" + MXRT_MD5 + " r424=" + R424_MD5
                  + " mxproof=" + MXPROOF_MD5 + " oracle_v2=" + ORACLE_MD5)


def _oracle_text():
    """The oracle v2 = its maker's emitted file, byte-exact (the heredoc
    embeds these very bytes; the bank-time recount extracts them back)."""
    try:
        data = (prev.ROOT / ORACLE_REL).read_bytes()
    except OSError as exc:
        prev._fail("the oracle v2 read", str(exc))
        return "<<ORACLE_V2 MISSING>>\n"
    body = data.decode("utf-8")
    if b"\r" in data or not body.endswith("\n"):
        prev._fail("the oracle v2 bytes", "CR bytes or a missing trailing newline")
    if re.search(r"(?m)^\+", body):
        prev._fail("the oracle v2 bytes", "a column-0 + line: the heredoc splice would join it away")
    return body


def _mx_prefix(body):
    """The proof blocks' own SP/LD_LIBRARY_PATH prefix, from the r420 proof
    command line in the body; the r424 block must carry the same bytes."""
    hits = R420_CMD_RE.findall(body)
    if len(hits) != 1:
        prev._fail("the mx proof prefix", f"{len(hits)} r420 proof command lines (want 1)")
        return "SP=<<MISSING>>"
    twin = body.count("  '" + hits[0] + " /opt/venv/bin/python /tmp/rt.py ")
    if twin != 1:
        prev._fail("the mx proof prefix", f"the r424 proof command carries the prefix {twin}x (want 1)")
    return hits[0]


def derive():
    src = prev.read_src(SRC_REL, SRC_MD5)
    stext = prev.read_src(SHIP_SRC_REL, SHIP_SRC_MD5)
    report = []
    body = src[src.index("set -uo pipefail"):]
    carried = body

    # ---- (1) the pins: the r426 pin set on the SOURCE body, the r427 vehicles ----
    prev.derive_pins(body, report)
    derive_r427(report)
    oracle_v2 = _oracle_text()
    mx_prefix = _mx_prefix(body)
    report.append(f"R427_MXPREFIX_OK len={len(mx_prefix)} oracle_v2_bytes={len(oracle_v2)}")

    # ---- (2) the battery span -> the battery v2 + the mx census functions ----
    bat_fns = base.fill(prev.J(sb.BAT_FNS),
                        {"ORACLE_PY": oracle_v2, "EXP_N": str(bank_defs.EXP_N),
                         "EXP_L": str(bank_defs.EXP_L)}, set())
    mx_fns = base.fill(prev.J(sb.MX_FNS), {"MX_PY": sb.MX_PY}, set())
    body = prev.span_replace(body, BAT_START, CHURN_CELL_DEF,
                             bat_fns + "\n" + mx_fns + "\n" + CHURN_CELL_DEF, "the battery span")

    # ---- (3) the cell F main block -> THE MX CENSUS gates ----
    mx_main = prev.J(sb.MX_MAIN)
    if not mx_main.startswith("\n# "):
        prev._fail("the mx census block", "its first byte is not the one leading blank line")
        mx_main = "\n" + mx_main.lstrip("\n")
    body = prev.span_replace(body, CELLF_START, CELLF_END, mx_main[1:], "the cell F -> mx census")

    # ---- (4) the id swaps + the leg dir + the verdict marker ----
    body = re.sub(r"R426_", "R427_", body)
    body = prev.rep_n(body, "r426_hypotheses", "r427_hypotheses", 2, "the ledger id")
    body = prev.rep1(body, "D=$R/p77_r426_oracle_stab\n", "D=$R/p77_r427_degrate_mxrt\n", "the leg dir")
    body = prev.rep_n(body, "R427_ORACLE_VERDICT", "R427_DEGRATE_VERDICT", 2, "the verdict marker")

    # ---- (5) the overlay pins + the overlay refusal text ----
    pins = base.fill(text.PINS_BLOCK, {"MXRT_MD5": MXRT_MD5, "R424_MD5": R424_MD5,
                                       "MXPROOF_MD5": MXPROOF_MD5}, set())
    body = prev.brep(body, PINS_OLD_START, PINS_OLD_END, pins, "the overlay pins block")
    body = prev.rep1(body, OVERLAY_SHIP_OLD, OVERLAY_SHIP_NEW, "the overlay refusal text")

    # ---- (6) the mx proof preflight + THE VERIFIED W14 stop ----
    mx_block = (prev.J(text.MXPROOF_BLOCK_HEAD)
                + base.fill(text.MXPROOF_BLOCK_DOCKER, {"MX_PREFIX": mx_prefix}, set())
                + prev.J(text.MXPROOF_BLOCK_TAIL))
    body = prev.rep1(body, W14_STOP_OLD, mx_block + prev.J(text.W14_STOP_BLOCK), "the mx proof seat")

    # ---- (6b) the identity gate -> a hard stop ----
    body = prev.rep1(body, IDENT_OLD, prev.J(text.IDENTITY_BLOCK), "the identity hard stop")

    # ---- (7) the banner + the verdict terms + the NEXT lines ----
    body = prev.lrep(body, 'echo "R427_LMC_BEGIN ', text.BEGIN, "the leg banner")
    body = prev.rep_n(body, VTERMS_OLD, VTERMS_NEW, 2, "the verdict terms")
    body = prev.lrep(body, '  echo "R427_NEXT: the GREEN close-out through THE GATED LANDING TOOL',
                     text.NEXT_GREEN, "the GREEN next line")
    body = prev.lrep(body, '  echo "R427_NEXT: read the corpora FIRST -- ', text.NEXT_RED,
                     "the RED next line")

    # ---- (6c) THE QUOTE LAW over the final body (every proof command seat) ----
    quote_law(body, report)

    # ---- the head + the ship ----
    head = base.fill(text.HEAD_A, {"SRC_MD5": SRC_MD5, "LAUNCH": LAUNCH}, set()) + text.HEAD_B
    runner = "#!/bin/bash\n" + head + body
    ship, runner_md5 = build_ship(stext, runner)
    # the plain-text blocks that reached the runner WITHOUT the J() join (the
    # J'd constants + the derive-time J calls self-register in prev.RAW)
    raw_extra = [text.HEAD_A, text.HEAD_B, text.PINS_BLOCK, oracle_v2]
    return {"runner": runner, "ship": ship, "md5": runner_md5, "carried": carried,
            "report": report, "raw_extra": raw_extra, "oracle_v2": oracle_v2}


def build_ship(stext, runner):
    """The r427 ship: the r426 body under the id swaps, the pinned runner
    md5 computed from the EMITTED bytes, a fresh header whose unchanged
    bullets/refuse/launch blocks are EXTRACTED from the r426 header, the
    r427 vehicles added to the tracked-clean loop + the md5 checks + the
    scp set + the rig-side verifies (each new verify block DERIVED from the
    r426 ship's own rt verify block, the names + md5 variables swapped)."""
    runner_md5 = hashlib.md5(runner.encode("utf-8")).hexdigest()
    b416 = prev.bext(stext, "#   - the r416 control overlay (the committed r416 bytes: the N2 twin --\n",
                     "#     the stride-blind readback stays INERT beside the wrap)\n", "the ship r416 bullet")
    b420 = prev.bext(stext, "#   - the offline CPU proof (r420_probeproof_p74s.py: the r418 recipe,\n",
                     "#     FAIL = REFUSAL, no live leg on a broken vehicle)\n", "the ship r420 proof bullet")
    brt = prev.bext(stext, "#   - the rt registry's offline CPU proof (r424_rtproof.py: the same\n",
                    "#     FAIL = REFUSAL, no live leg on an unreadable registry)\n", "the ship rt proof bullet")
    refuse = prev.bext(stext, "# The ship REFUSES unless: the six files are TRACKED-COMMITTED-CLEAN\n",
                       "#   ARC_RIG=<user>@<rig-host> tools/ar/r426_ship_oracle.sh\n", "the ship refusal block")
    launch = prev.bext(stext, "# Then the LAUNCH in a SEPARATE ssh call (the ssh-ship-race law; the\n",
                       "#   EXIT-trap W14 CLEAN restore fires at the runner's close-out)\n", "the ship launch block")
    head = (text.SHIP_INTRO + text.SHIP_MX_BULLETS + b416 + b420 + brt + text.SHIP_RUNNER_BULLET
            + base.fill(text.SHIP_DERIVED, {"SHIP_SRC_MD5": SHIP_SRC_MD5}, set()) + refuse + launch
            + text.SHIP_HARDSTOP)
    head = prev.rep1(head, "the six files are TRACKED-COMMITTED-CLEAN",
                     "the eight files are TRACKED-COMMITTED-CLEAN", "the header file count")
    head = prev.rep_n(head, "r426_oracle_stab_p74t.sh", "r427_degrate_mxrt_p74t.sh", 1,
                      "the header launch runner id")
    head = prev.rep_n(head, "p77_r426_oracle_stab", "p77_r427_degrate_mxrt", 2, "the header legdir id")
    head = prev.rep_n(head, "tools/ar/r426_ship_oracle.sh", "tools/ar/r427_ship_degrate.sh", 1,
                      "the header recipe id")
    head = prev.rep_n(head, "R426_ORACLE_VERDICT", "R427_DEGRATE_VERDICT", 1, "the header verdict id")

    body = stext[stext.index("set -euo pipefail"):]
    body = prev.rep1(body, "'[r]426_oracle_stab_p74t.sh'", "'[r]427_degrate_mxrt_p74t.sh'",
                     "the ship live-leg pattern")
    body = prev.rep_n(body, "r426_oracle_stab_p74t.sh", "r427_degrate_mxrt_p74t.sh", 5, "the ship runner id")
    body = prev.rep_n(body, "p77_r426_oracle_stab", "p77_r427_degrate_mxrt", 1, "the ship legdir id")
    body = prev.rep_n(body, "tools/ar/r426_ship_oracle.sh", "tools/ar/r427_ship_degrate.sh", 1,
                      "the ship self id")
    body = prev.rep1(body, "an r426 runner process is live", "an r427 runner process is live",
                     "the live-leg refusal")
    body = re.sub(r"R426_", "R427_", body)
    body = prev.rep_n(body, "R427_ORACLE_VERDICT", "R427_DEGRATE_VERDICT", 1, "the ship verdict poll id")

    # ---- the r427 vehicles: dir + pins + loop + checks + scp + verifies ----
    body = prev.rep1(body, "DST=/root/build/r424\n", "DST=/root/build/r424\nDST427=/root/build/r427\n",
                     "the ship r427 dir")
    rt_pin = prev.line_at(body, "RTPROOF_MD5=", "the ship rt proof pin line")
    mxvars = ("MXOVERLAY=" + MXRT_REL + "\nMXOVERLAY_MD5=" + MXRT_MD5 + "\n"
              "MXPROOF=" + MXPROOF_REL + "\nMXPROOF_MD5=" + MXPROOF_MD5 + "\n")
    body = prev.rep1(body, rt_pin, rt_pin + mxvars, "the ship vehicle pins")
    body = prev.rep1(body, '"$RTPROOF" "$RUNNER" tools/ar/r427_ship_degrate.sh; do',
                     '"$RTPROOF" "$MXOVERLAY" "$MXPROOF" "$RUNNER" tools/ar/r427_ship_degrate.sh; do',
                     "the ship clean-loop set")
    body = prev.rep1(body, "# the six shipped/plumbed files TRACKED-COMMITTED-CLEAN",
                     "# the eight shipped/plumbed files TRACKED-COMMITTED-CLEAN", "the ship clean-loop count")
    rt_chk = 'check_md5 "$RTPROOF" "$RTPROOF_MD5" "the rt proof"\n'
    body = prev.rep1(body, rt_chk, rt_chk + 'check_md5 "$MXOVERLAY" "$MXOVERLAY_MD5" "the r427 probe overlay"\n'
                     'check_md5 "$MXPROOF" "$MXPROOF_MD5" "the mx proof"\n', "the ship md5 checks")
    body = prev.rep1(body, 'ssh "$RIG" "mkdir -p $DST $LEGDIR" < /dev/null\n',
                     'ssh "$RIG" "mkdir -p $DST $DST427 $LEGDIR" < /dev/null\n', "the ship mkdir")
    rt_scp = 'scp -q "$REPO/$RTPROOF" "$RIG:$DST/r424_rtproof.py"\n'
    body = prev.rep1(body, rt_scp, rt_scp + 'scp -q "$REPO/$MXOVERLAY" "$RIG:$DST427/r427_mxrt_probe_det.py"\n'
                     'scp -q "$REPO/$MXPROOF" "$RIG:$DST427/r427_mxproof.py"\n', "the ship scp set")
    rt_ver = base.block_extract(
        body, 'R=$(ssh "$RIG" "md5sum $DST/r424_rtproof.py | cut -d\' \' -f1" < /dev/null)\n',
        '  || { echo "R427_SHIP_MD5_MISMATCH r424_rtproof.py rig=$R local=$RTPROOF_MD5"; exit 1; }\n',
        "the ship rt verify block")
    if (rt_ver.count("r424_rtproof.py"), rt_ver.count("$DST/"), rt_ver.count("$RTPROOF_MD5")) != (2, 1, 2):
        prev._fail("the ship verify derivation",
                   f"the rt verify block's swappable tokens moved: {rt_ver!r}")
    mx_ver = rt_ver.replace("r424_rtproof.py", "r427_mxrt_probe_det.py")
    mx_ver = mx_ver.replace("$DST/", "$DST427/").replace("$RTPROOF_MD5", "$MXOVERLAY_MD5")
    mxp_ver = rt_ver.replace("r424_rtproof.py", "r427_mxproof.py")
    mxp_ver = mxp_ver.replace("$DST/", "$DST427/").replace("$RTPROOF_MD5", "$MXPROOF_MD5")
    body = prev.rep1(body, rt_ver, rt_ver + mx_ver + mxp_ver, "the ship rig-side verifies")
    body = prev.lrep(body, 'echo "R427_SHIP_MD5_OK (5 files: ', text.SHIP_MD5_OK, "the ship md5-ok line")
    body = prev.rep1(body, "the runner runs BOTH offline CPU proof preflights itself "
                     "[the r420 vehicle proof + the rt registry proof]",
                     "the runner runs THREE offline CPU proof preflights itself [the r420 vehicle proof + "
                     "the rt registry proof + the r427 mx registry proof]", "the ship proof count")
    body = prev.lrep(body, "RUNNER_MD5=", "RUNNER_MD5=" + runner_md5, "the emitted runner md5 pin")
    body = prev.lrep(body, 'echo "== r426 oracle-stability ship (', text.SHIP_BANNER, "the ship banner")
    ship = "#!/bin/bash\n" + head + body

    # THE LAUNCH-WINDOW WITNESS: the header line, the ship's echo line and
    # the runner's own header carry ONE launch command, byte-equal (the
    # echo payload carries a 2-space lead the header line drops).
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
    return ship, runner_md5
