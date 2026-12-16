"""r430 -- the splice flow: derive() over the tracked r429 runner + ship.

Order of edits (every count measured against the bytes AFTER the steps
above it):
  (0)  the sources, md5-gated: the tracked r429 runner (the qwen4 cell-C
       leg: the r423-r429 chain, fp8_e4m3 lane GREEN) + its ship tool
  (1)  the pins + the vehicles + the serve chain -- ALL the r429
       derivations, imported leg-over-leg and UNCHANGED (this leg ships
       NO new vehicle: the r429 probe overlay + the r427 vehicle + the
       four offline proofs + the patched adapter + the serve build are
       BYTE-IDENTICAL to the r429 leg's own bytes; the r429 splice's own
       two-reader laws prove them at emit time)
  (2)  THE LANE AXIS (pre-swap seats): the lane-argument block over the
       fixed legdir line (the matrix axis: ONE KV-dtype lane per
       invocation -- mxfp8 | mxk8v4 | mxfp4, the banked QSA construction
       constants as the case arms; the fp8_e4m3 lane is r429's own
       banked GREEN, never re-run), the serve env's ONE hardcoded
       ARC_KVDTYPE seat re-told to $KVD, the cell-C begin echo's lane
       term
  (2b) THE CRASH-EVIDENCE SALVAGE ROUND (the mxk8v4 honest red: the
       engine died at the first LMC store attempt and the --rm
       container took the traceback with it, the runner died at the
       bare C-preserve seat BEFORE its own verdict line): the C
       captures :-guarded like the pre-churn A row (NA on a FAIL arm --
       a FAIL arm MUST reach the verdict line, the honest-record law),
       THE LIVE SERVE-LOG MIRROR started at the launcher seat (a
       HOST-side redirect over docker exec tail -F -- every byte the
       engine already wrote is on the host when the engine dies, so a
       mid-leg crash leaves its traceback in the leg dir), and the
       trap's mirror close-out (the kill BEFORE the restore's docker rm
       + the byte-count salvage line, every deref guarded)
  (2c) THE D19+D21 FIX ROUND 2 (the mxk8v4 run-2 red: the r421
       full-census needles hard-pinned the fp8/mxfp8 group layout
       fa_gidx=5 and false-red'd the mxk8v4 lane whose attn group
       legitimately lands at index 6 [the group list is page-size
       ordered -- LANE GEOMETRY, never a truth; the banked run-2
       r421_lines.txt shows the walk fired CORRECTLY, the hybrid
       sibling printing the SAME index]; the needles re-pinned to the
       STRUCTURAL invariants + the fa_gidx CROSS-CHECK walk == hybrid
       sibling, the census echo + the gate + both prose arms + the SPV
       seat re-told; the bat_census MTP window markers read BARE under
       set -u on the crash arm [MTP_E1: unbound variable, the verdict
       never printed again] -- the skip-if-unset form banks a truly
       EMPTY window, never the naive :-0 backward sed range)
  (3)  THE FMREG RETIREMENT (the anchor slice: the r420 pinned-geometry
       announce gate RETIRED whole -- its fp8 pin is lane-specific; its
       law subsumed + lane-generalized by THE BOOT-INV ROW-WIDTH TRIAD;
       the verdict's reg= census term rides LIVE on the successor
       count)
  (4)  THE LANE-FORM GATES + THE F2 SCALE-COVERAGE RECORD + THE BOOT-SEAT
       ANNOUNCE CAPTURE (inserted after the identity gate, before the
       r421 boot census: the KNOBS render + the serve tool's own NOTE
       line [the MX auto-off posture overridden by EXPLICIT ARC_LMC=1] +
       the QSA packed-row construction record x2 TP ranks EXACT + the
       running image's OWN mx_layout read live in-container + the boot
       window's own [fmreg] capture banked to fmreg_shapes_boot.txt --
       DIAGNOSTIC ONLY, never a gate: the announce is a FIRST-STORE
       event and the MX lanes fire it after the boot)
  (4b) THE BOOT-INV TRIAD AT THE POST-FIRST-STORE SEAT (spliced inside
       the churn cell, immediately after the pass-1 chunk gate -- the
       earliest seat at which both ranks' [fmreg] announces are
       guaranteed: the [strides[1] == slot_bytes] law on the observed
       fp8-element pool view, RANK-JOINED -- both TP ranks exactly once
       each, missing/duplicate/malformed = FAIL; the verdict's reg=
       census term rides LIVE on this census's own total)
  (5)  THE VERDICT LANE TERMS (both verdict lines carry the lane +
       its packed-slot constants, so the poll line names the lane
       without a second read)
  (6)  THE r429_ id swap under TWO sentinels (the tag proof's OWN
       R429_TAGPROOF_OK marker -- the carried vehicle prints it, the
       runner greps by that name, exactly three tokens survive -- and
       the overlay's OWN arm env VLLM_ARC_R429_LADDER, fourteen
       tokens: the arm crosses docker exec only through the serve
       build's passthrough, and the overlay is BYTE-IDENTICAL) + the
       ledger id + the verdict marker rename
  (7)  the banner + the NEXT lines (R430_ prefixes, read after the
       swap): the banner re-told whole (the lane seat + the matrix
       narrative), the GREEN close-out's deliverable clause + ladder
       tail re-told, the RED read line's corpora + decomposition seats
       re-told (the five new lane classes)
  (8)  THE QUOTE LAW over the final body (carried verbatim from the
       r429 splice: FOUR seats; this leg adds NO docker -c seat)
  (9)  the head + the ship (the pinned runner md5 from the EMITTED
       bytes; the header re-tell + the lane launch + the per-lane log
       dirs PRE-MADE by the ship)

The emitted runner + ship are judged by tools/ar/r430_make_runner.py
(strict default; --measure the lenient report).
"""

import hashlib
import re

import r427_gen_splice as gs27  # noqa: E402  (the oracle v2's authoring source)
import r429_gen_splice as gs29
import r430_gen_text as text
import r430_shell_blocks as sb
import r425_make_runner as prev

base = prev.base

SRC_REL = "tools/ar/r429_kvtag_ladder_p74t.sh"
SRC_MD5 = "47668b9e3e75438b5ffc093ef2166f8e"
SHIP_SRC_REL = "tools/ar/r429_ship_kvtag.sh"
SHIP_SRC_MD5 = "2d97822869ace914d5952bbe49e93b48"

OUT_REL = "tools/ar/r430_lmc_matrix_p74t.sh"
SHIP_OUT_REL = "tools/ar/r430_ship_lmc_matrix.sh"
DIFF_DIR_REL = "tools/ar/r430_overlays"
DIFF_RUNNER_REL = DIFF_DIR_REL + "/DERIVATION-r430_lmc_matrix_p74t.sh.diff"
DIFF_SHIP_REL = DIFF_DIR_REL + "/DERIVATION-r430_ship_lmc_matrix.sh.diff"

LEGDIR_BASE = "/root/build/p77_r430_lmc"
RUNNER_SH = "/root/build/r430_lmc_matrix_p74t.sh"
LAUNCH = text.LAUNCH  # the launch command the runner's header + the ship carry

# ---- THE VEHICLES' PINS: every one the r429 chain's own, byte-identical
# (the imports are the law: this module types NO vehicle md5 of its own;
# the r429 splice's own derive_vehicles proves every one at emit time) ----
VEHICLE_MD5 = gs29.VEHICLE_MD5            # the r427 vehicle (the overlay's source)
R424_MD5 = gs29.R424_MD5
ORACLE_MD5 = gs29.ORACLE_MD5
MXPROOF_MD5 = gs29.MXPROOF_MD5
OVERLAY_MD5 = gs29.OVERLAY_MD5             # the r429 probe overlay
TAGPROOF_MD5 = gs29.TAGPROOF_MD5           # the tag proof (the carried vehicle)
ADAPTER_MD5 = gs29.ADAPTER_MD5             # the r429-patched adapter
SERVE_R429_MD5 = gs29.SERVE_R429_MD5       # the rig's serve build (in place)
SERVE_R386_MD5 = gs29.SERVE_R386_MD5       # the rig's .r386bak

# ---- THE SWAP'S SENTINELS (the id-free \x00 forms; the restore order is
# the protection order reversed -- the three never nest, the strings are
# disjoint) ----
SENT_TAG = "\x00THE-TAG-PROOF-S-OWN-MARKER\x00"
SENT_ENV = "\x00THE-OVERLAY-S-OWN-ARM-ENV\x00"
SENT_MX = "\x00THE-MX-PROOF-S-OWN-R428-MARKER\x00"   # the SHIP's header bullet cites it
N_TAGPROOF = 3   # measured body: the grep needle + the OK echo + the REFUSED prose
N_ARMENV = 12    # measured body: the banner + the cell-C begin echoes + the serve
                 # env (the other two ride with the retired r429 head)

# ---- the insertion anchor (the seat between the identity gate and the
# r421 boot census: unique, the block header) ----
R421_BOOT_HEAD = "\n# ---- the r421 BOOT census (r423: a CAPTURE POINT, never a gate -- the\n"

# ---- the ship's surgical anchors (the r429 ship's own bytes; the header
# seats are pre-swap, the marker seats post-swap) ----
SHIP_TITLE_OLD = ("# r429_ship_kvtag.sh -- ship the r429 KVTAG LADDER leg tool set to the\n")
SHIP_RUNNER_BULLET_OLD = (
    "#   - the derived runner (r429_kvtag_ladder_p74t.sh, the r428 derivation:\n"
    "#     the r428 cell-C leg VERBATIM [the churn cell + the r421 slot-plan\n"
    "#     gates + the FM census + the round-trip census under the fix-round\n"
    "#     reader laws + the warm trigger + the chunk-plan gate + the battery\n"
    "#     v2 (the oracle v2 BYTE-IDENTICAL) + THE MX CENSUS v2] + THE r429\n"
    "#     DELIVERABLE [the engine KV-dtype identity tag: the r429 overlay +\n"
    "#     the patched adapter bound, the arm env through the serve build's\n"
    "#     own passthrough, THE KVTAG CENSUS + its eight gates, the stale-\n"
    "#     container law, FOUR offline proof preflights] -- ONE verdict)\n")
SHIP_MAKER_OLD = (
    "# DERIVED, NEVER HAND-EDITED: this file too is the output of\n"
    "# tools/ar/r429_make_runner.py (over the tracked r428 ship tool, md5\n"
    "# 087c2ef5e6daf121ae69c1b914a71cdc) -- the runner md5 pin below is computed from the\n"
    "# EMITTED runner bytes, never typed; the derivation diff ships at\n"
    "# tools/ar/r429_overlays/DERIVATION-r429_ship_kvtag.sh.diff\n")
SHIP_SERVE_NOTE_OLD = (
    "#   ARC_RIG=<user>@<rig-host> tools/ar/r429_serve_delta.sh\n"
    "#   ARC_RIG=<user>@<rig-host> tools/ar/r429_ship_kvtag.sh\n")
SHIP_LAUNCH_OLD = (
    "#   ssh <user>@<rig-host> 'nohup setsid bash /root/build/r429_kvtag_ladder_p74t.sh"
    " > /root/build/p77_r429_kvtag_ladder/leg.log 2>&1 < /dev/null &' < /dev/null\n"
    "#   (the log dir is pre-made by this ship [the launch-window law]; poll\n"
    "#   /root/build/p77_r429_kvtag_ladder/leg.log for R429_KVTAG_VERDICT; the\n"
    "#   EXIT-trap W14 CLEAN restore fires at the runner's close-out)\n")


def _rep1(body, old, new, what):
    return prev.rep1(body, old, new, what)


def derive():
    src = prev.read_src(SRC_REL, SRC_MD5)
    stext = prev.read_src(SHIP_SRC_REL, SHIP_SRC_MD5)
    report = []
    body = src[src.index("set -uo pipefail"):]
    carried = body

    # ---- (1) the pins + the vehicles + the serve chain: the r429 chain's
    # own derivations, imported UNCHANGED (every vehicle byte-identical;
    # the report lines speak the r429 chain's own id -- the honest
    # provenance: THIS leg re-proves the r429 chain, it does not re-type it)
    # THE r430 PIN SET on the SOURCE body: the r425 set with its overlay +
    # serve rows re-pinned to the R429 SOURCE's own values -- the r429
    # chain's derive_pins_r429 pins the R428 source (its overlay row on the
    # r427 vehicle + the pre-r429 serve); THIS leg's source IS the r429
    # runner, whose pins are the r429 overlay + the r429 serve build + the
    # .r386bak it left in place. WITHOUT the adapter row (derive_adapter
    # proves that one by its own two blobs).
    rc = list(prev.RUNNER_CONSTS)
    rows = list(prev.KIT_ROWS)
    for nm in ("OVERLAY_DET_MD5", "SERVE_MD5", "SERVE_BAK_MD5"):
        if sum(1 for n, _ in rc if n == nm) != 1:
            prev._fail("the pin set", nm + " is not exactly one r425 runner constant")
    if sum(1 for r, _ in rows if r == gs29.ADAPTER_REL) != 1:
        prev._fail("the kit rows", "the adapter is not exactly one r425 kit row")
    repin = {"OVERLAY_DET_MD5": OVERLAY_MD5,
             "SERVE_MD5": SERVE_R429_MD5,
             "SERVE_BAK_MD5": SERVE_R386_MD5}
    prev.RUNNER_CONSTS = tuple((n, repin.get(n, m)) for n, m in rc)
    prev.KIT_ROWS = tuple((r, m) for r, m in rows if r != gs29.ADAPTER_REL)
    try:
        prev.derive_pins(body, report)
    finally:
        prev.RUNNER_CONSTS = tuple(rc)
        prev.KIT_ROWS = tuple(rows)
    gs29.derive_adapter(body, report)
    gs29.derive_vehicles_r429(report)
    serve_md5, bak_md5 = gs29.derive_serve(report)
    if (serve_md5, bak_md5) != (SERVE_R429_MD5, SERVE_R386_MD5):
        prev._fail("the serve chain", f"the replayed pins {serve_md5}/{bak_md5} != the r429 pins")
    report.append("R430_NO_VEHICLE_OK (this leg ships NO new vehicle: the r429 overlay + "
                  "the r427 vehicle + the four proofs + the patched adapter + the serve build "
                  "all byte-identical, re-proven above by the r429 chain's own derivations)")

    # ---- (2) THE LANE AXIS (pre-swap seats) ----
    body = _rep1(body, sb.D_OLD, sb.D_NEW, "the lane argument block")
    body = _rep1(body, sb.KVD_OLD, sb.KVD_NEW, "the serve env lane seat")
    body = _rep1(body, text.CELLC_BEGIN_LANE_OLD, text.CELLC_BEGIN_LANE_NEW,
                 "the cell-C begin lane term")
    # THE LOWERCASE SEATS (the R429_ -> R430_ regex never touches them, so
    # they are edited by name): the RUNNER_SH pin (the LAUNCH path -- the
    # mx + tag proofs mount THESE bytes; the three-way witness proves it)
    body = _rep1(body, "RUNNER_SH=/root/build/r429_kvtag_ladder_p74t.sh",
                 "RUNNER_SH=" + RUNNER_SH, "the runner_sh pin")
    # the NEXT_RED markers bracket still names the retired fmreg_census
    # echo -- the BOOT-INV triad's bootinv_census is the successor term
    body = _rep1(body, " fm_census + fmreg_census + unreg_census ",
                 " fm_census + bootinv_census + unreg_census ",
                 " the markers bracket census name")

    # ---- (2b) THE CRASH-EVIDENCE SALVAGE ROUND (the mxk8v4 honest red
    # 2026-12-15: the EngineCore died at the first LMC store attempt on the
    # 400-B asymmetric row, the --rm container took /root/serve_full.log and
    # the traceback with it, and the runner died at the bare C-preserve seat
    # on `STORES1: unbound variable` BEFORE its own verdict line -- churn_cell's
    # FAIL arms return with the store/load counters unset. Two runner defects
    # + one instrument, all authored in r430_shell_blocks: the C captures
    # guarded like the pre-churn A row [NA is the honest record on a FAIL arm
    # -- every reader of the _C row is itself :-guarded: the cellC_record +
    # both verdict lines; a FAIL arm MUST reach the verdict line]; the live
    # serve-log mirror [a HOST-side redirect over docker exec tail -F started
    # at the launcher seat -- the maximal-coverage seat: the boot window and
    # every later phase; the bytes already written survive the container's
    # death]; the trap's mirror close-out [the kill BEFORE the restore's
    # docker rm + the byte-count salvage line, every deref guarded -- the
    # lane-refusal path exits before D is set, and never `kill 0`, that would
    # signal the process group]. The trap seat is the FUNCTION OPENING, so the
    # kill lands ahead of the rm by construction) ----
    body = _rep1(body, sb.CHURN_GUARD_OLD, sb.CHURN_GUARD_NEW, "the C-preserve guard")
    body = _rep1(body, sb.TAIL_SEAT_OLD, sb.TAIL_SEAT_OLD + sb.TAIL_MIRROR,
                 "the live mirror seat")
    body = _rep1(body, sb.TRAP_HEAD_OLD, sb.TRAP_HEAD_OLD + sb.TAIL_TRAP,
                 "the trap mirror close-out")
    report.append("R430_SALVAGE_OK (the crash-evidence round: guard=1 mirror=1 trapkill=1"
                  " -- the FAIL arm reaches the verdict, the traceback survives the"
                  " container)")

    # ---- (2c) THE D19+D21 FIX ROUND 2 (the mxk8v4 run-2 red,
    # 2026-12-16): TWO reader defects the run-2 leg surfaced after the
    # salvage round's guard let the runner PAST the C-preserve seat --
    # D19: the r421 full-census needles hard-pinned the fp8/mxfp8 group
    # layout (fa_gidx=5) and false-red'd the mxk8v4 lane whose attn group
    # legitimately lands at index 6 (the group list is page-size ordered;
    # the banked run-2 r421_lines.txt shows the walk fired CORRECTLY:
    # source=handoff, exactly once, in the EngineCore, idx_layers=11,
    # the hybrid sibling printing the SAME index -- the slot plan is
    # RIGHT, the red is the reader's). The needles re-pinned to the
    # STRUCTURAL invariants + a fa_gidx CROSS-CHECK (walk == hybrid
    # sibling; the equality is the truth, the index is lane geometry --
    # the r427 form-tolerance law), the census echo + the gate + both
    # prose arms + the SPV seat re-told.
    # D21: bat_census read the MTP window markers BARE under set -u and
    # the crash arm killed the runner at its line 1322 (MTP_E1: unbound
    # variable -- the engine died before the P1 window opened; the
    # verdict never printed AGAIN). The skip-if-unset form banks a truly
    # EMPTY window on a FAIL arm -- never the naive :-0 backward sed
    # range (1,0 captures serve-log line 1, a vacuity trap) ----
    body = _rep1(body, sb.BATC_GUARD_OLD, sb.BATC_GUARD_NEW,
                 "the bat_census window guards")
    body = _rep1(body, sb.WALK_NEEDLE_OLD, sb.WALK_NEEDLE_NEW,
                 "the walk census needle")
    body = _rep1(body, sb.HM_NEEDLE_OLD, sb.HM_NEEDLE_NEW,
                 "the hybrid census needle")
    body = _rep1(body, sb.FA_ANCHOR, sb.FA_ANCHOR + sb.FA_EXTRACT,
                 "the fa cross-check extractions")
    body = _rep1(body, sb.CENSUS_ECHO_OLD, sb.CENSUS_ECHO_NEW,
                 "the census echo fa terms")
    body = _rep1(body, sb.GATE_COND_OLD, sb.GATE_COND_NEW,
                 "the walk gate condition")
    body = _rep1(body, sb.OK_PROSE_OLD, sb.OK_PROSE_NEW,
                 "the walk OK prose")
    body = _rep1(body, sb.FAIL_TERMS_OLD, sb.FAIL_TERMS_NEW,
                 "the walk FAIL terms")
    body = _rep1(body, sb.FAIL_PROSE_OLD, sb.FAIL_PROSE_NEW,
                 "the walk FAIL prose")
    body = _rep1(body, sb.SPV_OLD, sb.SPV_NEW, "the SPV fa term")
    report.append("R430_WALKFIX_OK (the D19+D21 round: needles=2 fa_xcheck=1"
                  " echo=1 gate=1 prose=3 spv=1 batc_guard=1 -- the lane"
                  " geometry unpinned, the equality cross-checked, every"
                  " FAIL arm reaches the verdict)")

    # ---- (3) THE FMREG RETIREMENT (the anchor slice: FMREG_HEAD through
    # the next block's header, replaced by the retirement note) ----
    if body.count(sb.FMREG_HEAD) != 1:
        prev._fail("the fmreg retire", f"FMREG_HEAD occurs {body.count(sb.FMREG_HEAD)}x (want 1)")
    if body.count(sb.FMREG_NEXT) != 1:
        prev._fail("the fmreg retire", f"FMREG_NEXT occurs {body.count(sb.FMREG_NEXT)}x (want 1)")
    i0 = body.index(sb.FMREG_HEAD)
    i1 = body.index(sb.FMREG_NEXT, i0)
    body = body[:i0] + sb.FMREG_RETIRE + body[i1:]
    report.append(f"R430_FMREG_RETIRE_OK sliced={i1 - i0} bytes note={len(sb.FMREG_RETIRE)}")

    # ---- (4) THE LANE-FORM GATES + THE BOOT-SEAT ANNOUNCE CAPTURE (the
    # seat between the identity gate and the r421 boot census -- the engine
    # is healthy + bootC.txt banked there; the block header is unique; the
    # BOOT-INV arm rides at the post-first-store seat below -- the boot
    # window banks only the diagnostic capture, never a gate) ----
    body = _rep1(body, R421_BOOT_HEAD,
                 "\n" + sb.LANE_GATES + R421_BOOT_HEAD[1:], "the lane-form gates seat")
    n_fail_arm = sb.LANE_GATES.count("GATE_FAIL=$((GATE_FAIL+1))")
    if n_fail_arm != 4:
        prev._fail("the lane gates", f"{n_fail_arm} FAIL arms (want 4: KNOBS + LMCFORCE + "
                   "MXREC + F2REC -- the BOOTINV arm rides at the post-first-store seat)")
    report.append("R430_LANE_GATES_OK arms=4 gates=kvobs,lmforce,mxrec,f2rec"
                  " + the bootinv_boot_capture diagnostic")

    # ---- (4b) THE BOOT-INV TRIAD AT THE POST-FIRST-STORE SEAT (inside the
    # churn cell, immediately after the pass-1 chunk gate: the [fmreg]
    # announce is a FIRST-STORE event [_FM_REG_SAID, once per process] --
    # the r430 mxfp8 honest red closed; the fp8 lanes store at the boot
    # probe, the MX lanes first store at the pass-1 chunk window, so the
    # boot-seat census read tot=0 on the mxfp8 lane and false-red'd a
    # CLEAN engine while the banked announce proved the triad HELD; THIS
    # seat is the earliest at which both ranks' announces are guaranteed
    # in the live log, and the verdict's reg= term reads this census) ----
    late_anchor = ('  chunk_gate "$MTP_S1" "$MTP_E1" "$STORES1" "$D/churn_pass1.out"\n'
                   '  rt_boundary hi "by the end of pass 1" upper\n')
    if body.count(late_anchor) != 1:
        prev._fail("the bootinv late seat",
                   f"the pass-1 chunk-gate anchor x{body.count(late_anchor)} (want 1)")
    body = body.replace(late_anchor, late_anchor + sb.LANE_BOOTINV_LATE, 1)
    n_late_arm = sb.LANE_BOOTINV_LATE.count("GATE_FAIL=$((GATE_FAIL+1))")
    if n_late_arm != 1:
        prev._fail("the bootinv late seat", f"{n_late_arm} FAIL arms (want 1: BOOTINV)")
    report.append("R430_BOOTINV_LATE_OK bytes={} arms=1 seat=post-first-store".format(
        len(sb.LANE_BOOTINV_LATE)))

    # ---- (5) THE VERDICT LANE TERMS (pre-swap, the R429_KVTAG_VERDICT forms;
    # the id swap turns them into the R430_ forms, the verdict-marker rename
    # carries them to the leg's own R430_LMC_VERDICT) ----
    body = _rep1(body, sb.V_OLD, sb.V_NEW, "the GREEN verdict lane term")
    body = _rep1(body, sb.VR_OLD, sb.VR_NEW, "the RED verdict lane term")

    # ---- (6) THE r429_ id swap under the two sentinels ----
    n_tag = body.count("R429_TAGPROOF_OK")
    n_env = body.count("VLLM_ARC_R429_LADDER")
    if n_tag != N_TAGPROOF:
        prev._fail("the id swap", f"{n_tag} tagproof markers before the swap (want {N_TAGPROOF})")
    if n_env != N_ARMENV:
        prev._fail("the id swap", f"{n_env} arm-env tokens before the swap (want {N_ARMENV})")
    body = body.replace("R429_TAGPROOF_OK", SENT_TAG)
    body = body.replace("VLLM_ARC_R429_LADDER", SENT_ENV)
    body = re.sub(r"R429_", "R430_", body)
    body = body.replace(SENT_ENV, "VLLM_ARC_R429_LADDER")
    body = body.replace(SENT_TAG, "R429_TAGPROOF_OK")
    n_survive = body.count("R429_")
    if n_survive != N_TAGPROOF + N_ARMENV:
        prev._fail("the id swap", f"{n_survive} R429_ tokens survive (want "
                   f"{N_TAGPROOF + N_ARMENV}: the tagproof marker + the arm env alone)")
    body = prev.rep_n(body, "r429_hypotheses", "r430_hypotheses", 2, "the ledger id")
    body = prev.rep_n(body, "R430_KVTAG_VERDICT", "R430_LMC_VERDICT", 2, "the verdict marker")

    # ---- (7) the banner + the NEXT lines (post-swap seats) ----
    body = prev.lrep(body, text.BEGIN_OLD_PREFIX, text.BEGIN, "the leg banner")
    body = _rep1(body, text.NEXT_GREEN_DELIV_OLD, text.NEXT_GREEN_DELIV_NEW,
                 "the GREEN close-out deliverable clause")
    body = _rep1(body, text.NEXT_GREEN_TAIL_OLD, text.NEXT_GREEN_TAIL_NEW,
                 "the GREEN close-out ladder tail")
    body = _rep1(body, text.NEXT_RED_CORPORA_OLD, text.NEXT_RED_CORPORA_NEW,
                 "the RED read line corpora seat")
    body = _rep1(body, text.NEXT_RED_DECOMP_OLD, text.NEXT_RED_DECOMP_NEW,
                 "the RED read line decomposition seat")

    # ---- (8) THE QUOTE LAW (carried verbatim: FOUR seats; this leg adds
    # no docker -c operand -- the F2 record's docker exec feeds a heredoc,
    # never a -c) ----
    gs29.quote_law(body, report)

    # ---- (9) the head + the ship ----
    head = base.fill(text.HEAD_A, {"SRC_MD5": SRC_MD5, "LAUNCH": LAUNCH}, set()) + text.HEAD_B
    runner = "#!/bin/bash\n" + head + body
    ship, runner_md5 = build_ship(stext, runner)
    oracle_v2 = gs27._oracle_text()
    raw_extra = [text.HEAD_A, text.HEAD_B, sb.LANE_ARG, sb.LANE_GATES, sb.FMREG_RETIRE,
                 sb.LANE_BOOTINV_LATE, sb.TAIL_MIRROR, sb.TAIL_TRAP, sb.CHURN_GUARD_NEW,
                 text.BEGIN, text.NEXT_GREEN_DELIV_NEW,
                 text.NEXT_GREEN_TAIL_NEW, text.NEXT_RED_CORPORA_NEW,
                 text.NEXT_RED_DECOMP_NEW, oracle_v2]
    report.append("R430_DERIVE_BODY_OK carried={} body={} runner_md5={}".format(
        len(carried), len(body), runner_md5))
    report.append("R430_SHIP_OK (the r429 ship under the three-sentinel id swap + the"
                  " lane launch; every vehicle bullet + the serve law carried byte-identical)")
    return {"runner": runner, "ship": ship, "md5": runner_md5, "carried": carried,
            "report": report, "raw_extra": raw_extra, "oracle_v2": oracle_v2,
            "serve_md5": serve_md5, "bak_md5": bak_md5}


def build_ship(stext, runner):
    """The r430 ship from the r429 ship's own bytes: the header's five
    surgical seats (the title, the runner bullet, the maker cite, the
    serve note, the launch block) + the body's lowercase path/dir/name
    seats + THE r429_ ID SWAP under THREE sentinels -- the tag proof's own
    marker, the overlay's own arm env and the MX PROOF'S OWN r428 marker
    (the header bullet cites each verbatim; a carried vehicle's identity is
    never re-ided) -- + the post-swap seats (the runner md5 pin, the
    banner, the NEXT launch echo). The vehicle bullets + the check/scp/
    verify loops + the rig-state gates + the serve law carry VERBATIM --
    every vehicle byte-identical, the serve build already in place on the
    rig. Returns (ship, runner_md5)."""
    runner_md5 = hashlib.md5(runner.encode("utf-8")).hexdigest()
    s = stext
    # the pre-swap header seats (id-free / lowercase anchors)
    s = _rep1(s, SHIP_TITLE_OLD,
              "# r430_ship_lmc_matrix.sh -- ship the r430 QWEN4 PER-LANE LMC\n"
              "# MATRIX leg tool set to the rig. NO image, NO engine bytes: the p74t\n"
              "# image is BUILT and in place (r422, PR #409); this ship moves only\n"
              "# the leg's own instruments -- every vehicle byte-identical to the\n"
              "# r429 leg's own (NO new vehicle this leg; the runner alone is new):\n",
              "the ship title")
    s = _rep1(s, SHIP_RUNNER_BULLET_OLD,
              "#   - the derived runner (r430_lmc_matrix_p74t.sh, the r429 derivation:\n"
              "#     the r429 chain carried VERBATIM [the churn cell + the r421 slot-plan\n"
              "#     gates + the FM census + the round-trip census + the warm trigger +\n"
              "#     the chunk-plan gate + the battery v2 + THE MX CENSUS v2 + THE KVTAG\n"
              "#     LADDER] + THE r430 DELIVERABLE [the lane axis: ONE KV-dtype lane\n"
              "#     per invocation -- mxfp8 | mxk8v4 | mxfp4, the FIRST MX packed-row\n"
              "#     ARC_LMC=1 boots on the qwen4 lane; the lane-form gates + THE\n"
              "#     BOOT-INV ROW-WIDTH TRIAD + THE F2 SCALE-COVERAGE RECORD; the\n"
              "#     stale-container law, FOUR offline proof preflights] -- ONE\n"
              "#     verdict per lane)\n",
              "the ship runner bullet")
    s = _rep1(s, SHIP_MAKER_OLD,
              "# DERIVED, NEVER HAND-EDITED: this file too is the output of\n"
              "# tools/ar/r430_make_runner.py (over the tracked r429 ship tool, md5\n"
              "# " + SHIP_SRC_MD5 + ") -- the runner md5 pin below is computed from the\n"
              "# EMITTED runner bytes, never typed; the derivation diff ships at\n"
              "# tools/ar/r430_overlays/DERIVATION-r430_ship_lmc_matrix.sh.diff\n",
              "the ship maker cite")
    s = _rep1(s, SHIP_SERVE_NOTE_OLD,
              "#   (the serve build gate below verifies the r429 build IN PLACE --\n"
              "#   applied at the r429 leg; run tools/ar/r429_serve_delta.sh ONLY\n"
              "#   if that gate refuses)\n"
              "#   ARC_RIG=<user>@<rig-host> tools/ar/r430_ship_lmc_matrix.sh\n",
              "the ship serve note")
    s = _rep1(s, SHIP_LAUNCH_OLD,
              "#   ssh <user>@<rig-host> 'nohup setsid bash /root/build/r430_lmc_matrix_p74t.sh mxfp8"
              " > /root/build/p77_r430_lmc_mxfp8/leg.log 2>&1 < /dev/null &' < /dev/null\n"
              "#   (the lane is the argv: mxfp8 | mxk8v4 | mxfp4, ONE lane per\n"
              "#   launch -- never a second leg while one is live; the log dirs\n"
              "#   for all three lanes are pre-made by this ship [the\n"
              "#   launch-window law]; poll\n"
              "#   /root/build/p77_r430_lmc_<lane>/leg.log for R430_LMC_VERDICT;\n"
              "#   the EXIT-trap W14 CLEAN restore fires at the runner's close-out)\n",
              "the ship launch block")
    # the pre-swap body seats (lowercase ids the regex never touches: after
    # the five header edits above, exactly the five runner-name sites + the
    # bracketed live-leg pattern + the legdir + the mkdir + the ship path +
    # the live-leg refusal remain -- MEASURED by the --measure pass)
    s = prev.rep1(s, "pgrep -fc '[r]429_kvtag_ladder_p74t.sh'",
                  "pgrep -fc '[r]430_lmc_matrix_p74t.sh'", "the ship live-leg pattern")
    s = prev.rep_n(s, "r429_kvtag_ladder_p74t.sh", "r430_lmc_matrix_p74t.sh", 5,
                   "the ship runner name")
    s = prev.rep_n(s, "LEGDIR=/root/build/p77_r429_kvtag_ladder",
                   "LEGDIR=" + LEGDIR_BASE, 1, "the legdir base")
    s = prev.rep_n(s, "mkdir -p $DST $DST427 $DST428 $DST429 $LEGDIR",
                   "mkdir -p $DST $DST427 $DST428 $DST429 ${LEGDIR}_mxfp8"
                   " ${LEGDIR}_mxk8v4 ${LEGDIR}_mxfp4", 1, "the per-lane log dirs")
    s = prev.rep_n(s, "tools/ar/r429_ship_kvtag.sh",
                   "tools/ar/r430_ship_lmc_matrix.sh", 1, "the ship's own tracked path")
    s = prev.rep_n(s, "an r429 runner process is live", "an r430 runner process is live", 1,
                   "the live-leg refusal")
    # THE SHIP'S ID SWAP under the three sentinels (measured: each x1 in the
    # r429 ship -- the header bullet's verbatim citations + the arm env's
    # INERT-unless-bound prose)
    for tok, sent in (("R429_TAGPROOF_OK", SENT_TAG),
                      ("VLLM_ARC_R429_LADDER", SENT_ENV),
                      ("R428_MXPROOF_OK", SENT_MX)):
        if s.count(tok) != 1:
            prev._fail("the ship swap", f"{tok} x{s.count(tok)} in the r429 ship (want 1)")
        s = s.replace(tok, sent)
    s = re.sub(r"R429_", "R430_", s)
    s = s.replace(SENT_MX, "R428_MXPROOF_OK")
    s = s.replace(SENT_ENV, "VLLM_ARC_R429_LADDER")
    s = s.replace(SENT_TAG, "R429_TAGPROOF_OK")
    if s.count("R429_") != 2 or s.count("R428_") != 1:
        prev._fail("the ship swap",
                   f"R429_ x{s.count('R429_')} R428_ x{s.count('R428_')} survive (want 2 + 1:"
                   " the tag proof's marker + the overlay's arm env + the mx proof's"
                   " r428 marker alone)")
    # the body's verdict poll id landed on the stale R430_KVTAG_VERDICT form
    # under the blanket swap -- THIS leg's poll line names THIS leg's marker
    # (the r429 splice's own law: the poll id is renamed by its own seat)
    s = prev.rep_n(s, "R430_KVTAG_VERDICT", "R430_LMC_VERDICT", 1, "the ship verdict poll id")
    # the footer's poll prose still named the r429 single-legdir form -- the
    # lane axis splits the log dir per lane (the launch command names it);
    # the prose names the lane dir too
    s = prev.rep1(s, "poll $LEGDIR/leg.log for R430_LMC_VERDICT",
                  "poll the launched lane's ${LEGDIR}_<lane>/leg.log"
                  " [mxfp8 | mxk8v4 | mxfp4] for R430_LMC_VERDICT",
                  "the ship poll prose")
    # the post-swap seats: the runner md5 pin + the banner + the NEXT echo
    s = prev.lrep(s, "RUNNER_MD5=", "RUNNER_MD5=" + runner_md5, "the emitted runner md5 pin")
    s = prev.lrep(s, 'echo "== r429 kvtag-ladder ship (',
                 'echo "== r430 lmc-matrix ship (the r429 chain\'s own vehicles'
                 ' byte-identical [the r429 overlay + the r429-patched adapter'
                 ' + the r427 vehicle + the r416 control + the FOUR offline'
                 ' proofs] + the r430 runner [the r429 derivation + THE LANE'
                 ' AXIS: the qwen4 MX packed lanes at ARC_LMC=1 -- ONE lane per'
                 ' launch, the fp8_e4m3 lane r429\'s own banked GREEN])"',
                 "the ship banner")
    s = prev.lrep(s, base.LAUNCH_ECHO_PREFIX,
                  'echo "  ssh <user>@<rig-host> \'nohup setsid bash /root/build/'
                  'r430_lmc_matrix_p74t.sh mxfp8 > ${LEGDIR}_mxfp8/leg.log 2>&1'
                  ' < /dev/null &\' < /dev/null"',
                  "the ship NEXT launch line")
    # THE LAUNCH-WINDOW WITNESS: the header line, the ship's echo line and
    # the runner's own header carry ONE launch command, byte-equal (the
    # echo names the pre-made lane dir through $LEGDIR).
    hl = [ln for ln in s.split("\n") if ln.startswith("#   ssh <user>@<rig-host> 'nohup setsid")]
    sl = [ln for ln in s.split("\n") if ln.startswith(base.LAUNCH_ECHO_PREFIX)]
    rl = [ln for ln in runner.split("\n") if ln.startswith("#   ssh <user>@<rig-host> 'nohup setsid")]
    if len(hl) != 1 or len(sl) != 1 or len(rl) != 1:
        prev._fail("the launch witness", f"header={len(hl)} ship={len(sl)} runner={len(rl)} (want 1 each)")
    else:
        payload = sl[0][sl[0].index('"') + 1:sl[0].rindex('"')]
        if not payload.startswith("  ssh "):
            prev._fail("the launch witness", f"the echo payload lost its 2-space lead: {payload!r}")
        want = "#   " + payload[2:].replace("${LEGDIR}_mxfp8", LEGDIR_BASE + "_mxfp8")
        if hl[0] != want or rl[0] != want:
            prev._fail("the launch witness", f"the three launch lines disagree: hl={hl[0]!r} "
                                             f"rl={rl[0]!r} want={want!r}")
    # THE RUNNER_SH THREE-WAY WITNESS: the runner's pin == the ship's scp
    # target == the LAUNCH path (the mx + tag proofs mount the launch-path
    # bytes)
    pin = [ln for ln in runner.split("\n") if ln.startswith("RUNNER_SH=")]
    scp = [ln for ln in s.split("\n") if ln.startswith('scp -q "$REPO/$RUNNER" ')]
    if (len(pin), len(scp)) != (1, 1):
        prev._fail("the runner_sh witness", f"pin lines={len(pin)} scp lines={len(scp)} (want 1 each)")
    else:
        pin_path = pin[0].split()[0].split("=", 1)[1]
        scp_path = scp[0].split('"')[-2].split(":", 1)[1]
        if not (pin_path == scp_path == RUNNER_SH and LAUNCH.startswith("nohup setsid bash " + RUNNER_SH)):
            prev._fail("the runner_sh witness",
                       f"pin={pin_path!r} scp={scp_path!r} launch={LAUNCH!r} (want all {RUNNER_SH!r})")
    return s, runner_md5
