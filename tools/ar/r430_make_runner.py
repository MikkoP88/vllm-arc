#!/usr/bin/env python3
"""r430_make_runner.py -- derive THE r430 QWEN4 PER-LANE LMC MATRIX runner
+ its ship over the tracked r429 runner + ship.

INPUTS (md5-gated by the splice): the tracked r429 runner (the r429 KVTAG
LADDER leg -- the qwen4 cell-C chain, fp8_e4m3 lane GREEN) + the tracked
r429 ship. The r429 chain (cell C + the battery v2 + THE MX CENSUS v2 +
THE KVTAG CENSUS) rides VERBATIM under the r430 id swap; this leg's own
axis (ONE KV-dtype lane per invocation) rides on top. The vehicles, the
proofs, the patched adapter and the serve build are ALL byte-identical --
the r429 chain's own derivations re-prove them at emit time.

OUTPUTS: tools/ar/r430_lmc_matrix_p74t.sh + tools/ar/r430_ship_lmc_matrix.sh
+ both derivation diffs under tools/ar/r430_overlays/.

  --measure   the lenient report: every census row's got= printed, anchor
              failures COUNTED in problems=N, nothing written -- the
              authoring aid (a failed anchor is recorded, never chained)
  (default)   strict: any failed anchor or census term refuses the write
"""
import hashlib
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import r429_make_runner as mr29  # noqa: E402  (the carried census)
import r429_shell_blocks as sb29  # noqa: E402  (the r429 census blocks)
import r430_gen_splice as gs  # noqa: E402  (chains r429 -> r425 -> r424)

base = gs.base  # r424_make_runner: fill / parse gate / udiff / plus_law
prev = gs.prev  # r425_make_runner: the helpers + LENIENT / PROBLEMS / RAW
sb = gs.sb  # r430_shell_blocks

# the splice chain re-set the shared markers at import time (prev sets
# base.FAIL/base.OK; mr29 re-sets them to the r429 values); THIS leg's
# failures speak r430:
base.FAIL = "R430_DERIVE_FAIL"
base.OK = "R430_RUNNER_OK"

KV_GATES = sb29.KV_GATES  # the eight carried gates (the re-id rides the swap)


def _swap(blk):
    """The splice's own id swap over an authored r429 block: the two
    sentinels protect the carried vehicles' identities (the tag proof's
    own marker + the overlay's own arm env), every other R429_ re-ids --
    the exact transformation the splice applies to those bytes in the
    runner, so the verbatim-embed law proves the blocks survived whole."""
    blk = blk.replace("R429_TAGPROOF_OK", gs.SENT_TAG)
    blk = blk.replace("VLLM_ARC_R429_LADDER", gs.SENT_ENV)
    blk = re.sub(r"R429_", "R430_", blk)
    blk = blk.replace(gs.SENT_ENV, "VLLM_ARC_R429_LADDER")
    blk = blk.replace(gs.SENT_TAG, "R429_TAGPROOF_OK")
    return blk


# the swapped embed forms (KV_MAIN + KV_BOOT carry the arm env -- the
# sentinel law is what keeps their carried identity)
KV_FUNC30 = _swap(sb29.KV_FUNC)
KV_MAIN30 = _swap(sb29.KV_MAIN)
KV_BOOT30 = _swap(sb29.KV_BOOT_BLOCK)
MX_MAIN30 = _swap(mr29.MX_MAIN29)

# ---- THE CARRIED CENSUS: every r429 row rides with its R429_ id swapped
# (the two carried vehicles' own identities excepted -- the SENTINEL law)
# EXCEPT the rows the r430 edits retire by NAME (each one restated in the
# r430 rows with its stale form pinned at 0 and its new form measured) ----
RUNNER_DROP = frozenset(set(sb.CENSUS_DROP) | {
    "R429_KVTAG_VERDICT",   # the verdict marker renamed (R430_LMC_VERDICT)
    "r429_hypotheses",      # the ledger id carried under r430
    "p77_r429_kvtag_ladder",  # the legdir id (the lane axis re-tells it)
    "r429_kvtag_ladder_p74t.sh",  # the runner name (the head + the RUNNER_SH pin)
    "nohup setsid bash /root/build/r429_kvtag_ladder_p74t.sh",  # the launch
    "THE r429 KVTAG LADDER",  # the head title + the banner re-told
    "GATE_FAIL=$((GATE_FAIL+1))",  # 79 -> 83 (the FMREG arm retired, 5 lane arms)
    "R429_TAG_BOOT: FAIL",  # the decomposition insert re-tells the clause
    "RUNNER_SH=/root/build/r429_kvtag_ladder_p74t.sh",  # re-told to the r430 pin
    "VLLM_ARC_R429_LADDER=1",  # the r429 head's seat retired with the head
    "512",  # the FMREG slice retired the pinned-strides seats; restated below
})


def carried(rows, drop):
    """The r429 census under the r430 id: an R429_ needle is swapped
    unless it names a carried vehicle's own identity (the tag proof's
    marker or the overlay's arm env -- the SENTINEL law); a dropped row
    is restated by name in the leg's own rows."""
    out = []
    for needle, expect in rows:
        if needle in drop:
            continue
        if "R429_" in needle and "R429_TAGPROOF_OK" not in needle \
                and "VLLM_ARC_R429_LADDER" not in needle:
            needle = needle.replace("R429_", "R430_")
        out.append((needle, expect))
    return tuple(out)


RUNNER_CENSUS = carried(mr29.RUNNER_CENSUS, RUNNER_DROP) + (
    # the id swaps are COMPLETE: beyond the two carried vehicles' own
    # identities (the tag proof's marker x3 + the overlay's arm env) no
    # r429 marker, legdir or source name survives; the verdict marker
    # renamed; the ledger id carried under r430. The arm env's x8 = the
    # r429 body's EIGHT seats carried whole (the banner + the cell-C begin
    # + the serve env + the boot gate x2 + the wrap FAIL + the NEXT
    # decomposition + the INERT comment) -- the r429 head's ninth seat
    # retired with the head.
    ("R429_TAGPROOF_OK", 3), ("VLLM_ARC_R429_LADDER=1", 8),
    ("R429_KVTAG_VERDICT", 0), ("R430_KVTAG_VERDICT", 0), ("R430_LMC_VERDICT", 3),
    ("r429_hypotheses", 0), ("r430_hypotheses", 2),
    ("p77_r429_kvtag_ladder", 0), ("p77_r430_lmc", 3),
    ("r429_kvtag_ladder_p74t.sh", 0), ("r430_lmc_matrix_p74t.sh", 4),
    ("nohup setsid bash /root/build/r429_kvtag_ladder_p74t.sh", 0),
    ("nohup setsid bash /root/build/r430_lmc_matrix_p74t.sh mxfp8", 1),
    ("THE r429 KVTAG LADDER", 0), ("THE r430 QWEN4 PER-LANE LMC MATRIX", 2),
    ("RUNNER_SH=" + gs.RUNNER_SH, 1),
    # THE LANE AXIS (the argv case arms + the serve env + the refusal); the
    # serve env seat x1 + the LMCFORCE gate's NOTE grep x2 (the OK arm +
    # the FAIL arm)
    ("ARC_KVDTYPE=fp8_e4m3", 0), ("ARC_KVDTYPE=$KVD", 3),
    ("R430_LANE_REFUSED", 2),  # the case arm + the RED decomposition prose
    ("mxfp8)  EXP_SLOT=528; EXP_PAGE=33792", 1),
    ("mxk8v4) EXP_SLOT=400; EXP_PAGE=25600", 1),
    ("mxfp4)  EXP_SLOT=272;  EXP_PAGE=17408", 1),
    ("D=$R/p77_r430_lmc_$KVD", 1),
    ("fm_census + bootinv_census + unreg_census", 1),
    # THE FMREG RETIREMENT's own record: the pinned-geometry gcount needle
    # GONE whole; the leg's own provenance prose quotes the banked r429
    # census (the retire note's x1 contiguous citation + the head's x1
    # split citation) + the strides[1]-law prose citations (the head x2 +
    # the retire note x3 + the late bootinv block x2) beside the two r429
    # prose comments the slice never touched (the 512-token cap)
    ("shape=(301, 1152, 2, 256) strides=(6893568, 512, 256, 1)", 0),
    ("fmreg_census tot=", 1), ("fmreg_census", 1), ("512", 9),
    # THE LANE-FORM GATES (four FAIL arms at the boot gate seat + the
    # BOOT-INV arm at the post-first-store seat inside the churn cell)
    ("R430_C_KNOBS_OK", 1), ("R430_C_KNOBS: FAIL", 1),
    ("R430_C_LMCFORCE_OK", 1), ("R430_C_LMCFORCE: FAIL", 1),
    ("R430_C_MXREC_OK", 1), ("R430_C_MXREC: FAIL", 1),
    ("R430_C_F2REC_OK", 1), ("R430_C_F2REC: FAIL", 1),
    ("R430_C_BOOTINV_OK", 1), ("R430_C_BOOTINV: FAIL", 1),
    ("lane_census rec_exact=$MXREC rec_fmt=$MXRECN rec_nosrc=$MXRECSRC", 1),
    ("bootinv_boot_capture lines=", 1),
    ("bootinv_census fmreg_row_ok=$FM_OKN fmreg_tot=$FM_TOTN tp0=$FM_TP0 tp1=$FM_TP1", 1),
    ("FMREG_TOT=$FM_TOTN", 1), ("seat=post-first-store", 1),
    ("R430_CELLC_BEGIN lane=$KVD", 1),
    # THE CRASH-EVIDENCE SALVAGE ROUND (the mxk8v4 honest red: the engine
    # died at the first LMC store and the --rm container took the traceback
    # with it, the runner died at the bare C-preserve seat before its own
    # verdict line -- the C captures :-guarded like the pre-churn A row [NA
    # on a FAIL arm, the verdict always reached], the live serve-log mirror
    # [a host-side redirect over docker exec tail -F started at the launcher
    # seat, killed by the trap BEFORE the restore's docker rm] + the trap's
    # byte-count salvage line)
    ("CHURN_CUM_C=$CHURN_CUM; STORES1_C=$STORES1; LOADS0_C=$LOADS0; LOADS2_C=$LOADS2", 0),
    ("CHURN_CUM_C=${CHURN_CUM:-NA}; STORES1_C=${STORES1:-NA}; LOADS0_C=${LOADS0:-NA}; "
     "LOADS2_C=${LOADS2:-NA}", 1),
    ("docker exec $CNAME tail -n +1 -F /root/serve_full.log", 1),
    ("serve_live_tail.log", 4), ("TAIL_PID", 4), ("SERVE_TAIL_MIRROR", 1),
    # THE D19+D21 FIX ROUND 2 (the mxk8v4 run-2 red: the r421 full-census
    # needles hard-pinned the fp8/mxfp8 group layout fa_gidx=5 and
    # false-red'd the mxk8v4 lane whose attn group legitimately lands at
    # index 6 [page-size-ordered group list -- LANE GEOMETRY, never a
    # truth; the banked run-2 r421_lines.txt shows the walk fired
    # CORRECTLY: source=handoff once in the EngineCore, the hybrid
    # sibling printing the SAME index]; the fixed needles pin the
    # STRUCTURAL invariants and CROSS-CHECK walk fa == hybrid fa. The
    # bat_census MTP window markers read BARE under set -u on the crash
    # arm [MTP_E1: unbound variable, the verdict never printed again] --
    # the skip-if-unset form banks a truly EMPTY window, never the naive
    # :-0 backward sed range [1,0 captures serve-log line 1]).
    # Pins: the two old needles GONE whole (the r423 leg's own historical
    # comment keeps its measured fa_gidx=5 -- the r423 lane's truth, not
    # a needle); the two new needles + the two extractions + the echo +
    # the gate + the prose seats each exactly once.
    ("fa_gidx=5 fa_gidxs=\\[5\\] idx_layers=11)", 0),
    ("mamba layers=31 (fa_gidx=5 fa_gidxs=\\[5\\] ", 0),
    ("fa_gidx=[1-9][0-9]* fa_gidxs=\\[[1-9][0-9]*\\] idx_layers=11)", 1),
    ("mamba layers=31 (fa_gidx=[1-9][0-9]* fa_gidxs=\\[[1-9][0-9]*\\] ", 1),
    ("R421_WALK_FA=$(sed -n", 1), ("R421_HM_FA=$(sed -n", 1),
    ("walk_fa=$R421_WALK_FA hm_fa=$R421_HM_FA", 1),
    ('[ "${R421_WALK_FA:-}" = "${R421_HM_FA:-}" ]; then', 1),
    ('if [ -n "${MTP_S1:-}" ] && [ -n "${MTP_E1:-}" ]; then', 1),
    ('sed -n "$((MTP_S1 + 1)),${MTP_E1}p" "$D/serveC_afterbat.log" > '
     '"$D/bat/win/P1.log"', 1),
    (": > \"$D/bat/win/P1.log\" 2>/dev/null", 1),
    (": > \"$D/bat/win/P2.log\" 2>/dev/null", 1),
    ("cross-checked EQUAL to the hybrid sibling", 1),
    ("the index itself is lane geometry -- the equality is the invariant", 1),
    ("fa_gidx=$R421_WALK_FA, the REAL full-attention table", 1),
    ("walk_fa=${R421_WALK_FA:-NA} hm_fa=${R421_HM_FA:-NA}", 1),
    # THE GATE-FAIL census: the retired FMREG arm's site replaced by the
    # five lane arms (four at the boot gate seat + the BOOT-INV arm at
    # the post-first-store seat; 79 - 1 + 5 = 83)
    ("GATE_FAIL=$((GATE_FAIL+1))", 83),
) + tuple(("R430_TAG_" + g + "_OK", 1) for g in KV_GATES) \
  + tuple(("R430_TAG_" + g + ": FAIL", 1) for g in KV_GATES)

# ---- THE SHIP CENSUS: the r429 ship's rows under the r430 id, the retired
# rows dropped by name and restated ----
SHIP_DROP = frozenset({
    "R429_KVTAG_VERDICT", "r429_kvtag_ladder_p74t.sh", "p77_r429_kvtag_ladder",
    "tools/ar/r429_ship_kvtag.sh", "R429_", "an r429 runner process is live",
    "$DST427 $DST428 $DST429 $LEGDIR", "pgrep -fc '[r]429_kvtag_ladder_p74t.sh'",
})

SHIP_CENSUS = carried(mr29.SHIP_CENSUS, SHIP_DROP) + (
    # the two carried vehicles' own identities + the re-id census; the
    # verdict marker x2 = the header's launch-block poll seat + the body's
    # poll narration (the blanket swap's stale form renamed by its own seat)
    ("R429_TAGPROOF_OK", 1), ("R428_", 1), ("R429_", 2),
    ("R429_KVTAG_VERDICT", 0), ("R430_KVTAG_VERDICT", 0), ("R430_LMC_VERDICT", 2),
    ("r429_kvtag_ladder_p74t.sh", 0), ("r430_lmc_matrix_p74t.sh", 7),
    ("p77_r429_kvtag_ladder", 0), ("p77_r430_lmc", 3),
    ("tools/ar/r429_ship_kvtag.sh", 0), ("tools/ar/r430_ship_lmc_matrix.sh", 2),
    ("an r429 runner process is live", 0), ("an r430 runner process is live", 1),
    ("$DST427 $DST428 $DST429 $LEGDIR", 0),
    ("mkdir -p $DST $DST427 $DST428 $DST429 ${LEGDIR}_mxfp8"
     " ${LEGDIR}_mxk8v4 ${LEGDIR}_mxfp4", 1),
    ("pgrep -fc '[r]429_kvtag_ladder_p74t.sh'", 0),
    ("pgrep -fc '[r]430_lmc_matrix_p74t.sh'", 1),
    ("poll $LEGDIR/leg.log", 0),
    ("poll the launched lane's ${LEGDIR}_<lane>/leg.log"
     " [mxfp8 | mxk8v4 | mxfp4] for R430_LMC_VERDICT", 1),
    ("LEGDIR=" + gs.LEGDIR_BASE, 1),
)

# the prior-leg ancestry mentions are REPORTED (r429 is this leg's
# provenance -- the carried chain's own narrative rides deliberately);
# STALE_RE is the carried provenance-naming law
STALE_RE = mr29.STALE_RE
OLD_RE = re.compile(r"(?m)^.*(?:\br423\b|\br424\b|\br426\b|\br427\b|\br428\b|\br429\b).*$")


def judge(out, report):
    runner, ship = out["runner"], out["ship"]
    for label, body, pairs in (("runner", runner, RUNNER_CENSUS), ("ship", ship, SHIP_CENSUS)):
        for needle, expect in pairs:
            got = body.count(needle)
            report.append(f"    {needle[:48]!r:<52} got={got} expect={expect}")
            if got != expect:
                prev._fail(f"the {label} census", f"{needle!r} got={got} expect={expect}")
        for i, ln in enumerate(STALE_RE.findall(body), 1):
            report.append(f"    {label} stale {i}: {ln.strip()[:100]}")
        for i, ln in enumerate(OLD_RE.findall(body), 1):
            report.append(f"    {label} old {i}: {ln.strip()[:100]}")
    # THE VERBATIM-EMBED LAW: the oracle v2 + the mx census reader (both
    # id-free) + the mx gate block + the kvtag census function + its gate
    # block + the boot gate -- the four latter under the splice's own id
    # swap (the swapped authoring forms) -- ride the runner BYTE-EXACT
    # (the bank-time recount extracts them back and diffs against this
    # tracked authoring set)
    embedded = (("the oracle v2", out["oracle_v2"]), ("the mx census reader", sb29.MX + "\nPYEOF\n"),
                ("the mx gate block", MX_MAIN30), ("the kvtag census function", KV_FUNC30),
                ("the kvtag gate block", KV_MAIN30), ("the kvtag boot gate", KV_BOOT30))
    for what, blk in embedded:
        got = runner.count(blk)
        report.append(f"    [embedded] {what:<26} got={got} expect=1")
        if got != 1:
            prev._fail("the verbatim-embed law", f"{what} embedded {got}x (want exactly 1)")
    # THE PROOF COMMAND LINES (carried verbatim from the r429 judge: the
    # four preflight blocks ride the swap untouched -- their python lines
    # INSIDE the -c command strings keep their operand forms)
    laws = (
        ("/tmp/x.py ", 4, '--overlay /tmp/ov.py --overlay-md5 \'"$OVERLAY_DET_MD5"\' --r416 /tmp/r416.py'
                       ' --r416-md5 \'"$R416_DET_MD5" \\'),
        ("/tmp/rt.py ", 2, '--overlay /tmp/ov.py --overlay-md5 \'"$OVERLAY_DET_MD5" \\'),
        ("/tmp/mx.py ", 8, '--overlay /tmp/ov.py --overlay-md5 \'"$VEHICLE_DET_MD5"\' --r424 /tmp/r424.py'
                       ' --r424-md5 \'"$R424_DET_MD5"\' --adapter /tmp/adapter.py --adapter-md5'
                       ' \'"$ADAPTER_PATCH_MD5"\' --runner /tmp/runner.sh --runner-md5 \'"$RSMD" \\'),
        ("/tmp/tag.py ", 8, '--overlay /tmp/ov.py --overlay-md5 \'"$OVERLAY_DET_MD5"\' --vehicle /tmp/veh.py'
                        ' --vehicle-md5 \'"$VEHICLE_DET_MD5"\' --adapter /tmp/adapter.py --adapter-md5'
                        ' \'"$ADAPTER_PATCH_MD5"\' --runner /tmp/runner.sh --runner-md5 \'"$RSMD" \\'),
    )
    for token, quotes_want, tail in laws:
        cmd = [ln for ln in runner.split("\n") if "/opt/venv/bin/python " + token in ln]
        if len(cmd) != 1:
            prev._fail("the proof command lines", f"{len(cmd)} lines carry {token!r} (want 1)")
            continue
        quotes = cmd[0].count("'")
        ok = cmd[0].startswith("  'SP=") and cmd[0].endswith(tail) and quotes == quotes_want
        report.append(f"    [cmd] {token!r} quotes={quotes} (want {quotes_want}) tail={cmd[0][-48:]!r}")
        if not ok:
            prev._fail("the proof command lines",
                       f"{token!r} quotes={quotes} head={cmd[0][:12]!r} tail={cmd[0][-90:]!r}")
    strays = base.plus_law(runner, out["carried"],
                           [(None, b) for b in list(prev.RAW) + list(out["raw_extra"]) + list(sb.RAW_NEW)])
    if strays:
        prev._fail("the plus law", f"{len(strays)} stray indented + lines: {strays[:3]}")
    for name, t in (("runner", runner), ("ship", ship)):
        if "@@" in t:
            prev._fail("the fill", f"an unresolved @@PLACEHOLDER@@ survived in {name}")
        if "\r" in t:
            prev._fail("the byte law", f"a CR byte in {name}")


def main():
    measure = "--measure" in sys.argv[1:]
    prev.LENIENT = measure
    out = gs.derive()
    report = list(out["report"])
    judge(out, report)
    if prev.PROBLEMS:
        report.append(f"PROBLEMS ({len(prev.PROBLEMS)}):")
        report += ["  " + p for p in prev.PROBLEMS]
    if measure:
        print("\n".join(report))
        print("R430_MEASURE_DONE problems=" + str(len(prev.PROBLEMS)))
        return 0
    if prev.PROBLEMS:
        print("\n".join(report))
        raise SystemExit(f"{base.FAIL}: {len(prev.PROBLEMS)} anchor problems (the report above)")
    runner, ship = out["runner"], out["ship"]
    tools = [("r430_lmc_matrix_p74t.sh", runner), ("r430_ship_lmc_matrix.sh", ship)]
    base._parse_gate(tools)
    diff_dir = ROOT / gs.DIFF_DIR_REL
    diff_dir.mkdir(parents=True, exist_ok=True)
    src = (ROOT / gs.SRC_REL).read_text(encoding="utf-8")
    ssrc = (ROOT / gs.SHIP_SRC_REL).read_text(encoding="utf-8")
    (ROOT / gs.OUT_REL).write_bytes(runner.encode("utf-8"))
    (ROOT / gs.SHIP_OUT_REL).write_bytes(ship.encode("utf-8"))
    (ROOT / gs.DIFF_RUNNER_REL).write_bytes(
        base.udiff(src, runner, "a/" + gs.SRC_REL, "b/" + gs.OUT_REL).encode("utf-8"))
    (ROOT / gs.DIFF_SHIP_REL).write_bytes(
        base.udiff(ssrc, ship, "a/" + gs.SHIP_SRC_REL, "b/" + gs.SHIP_OUT_REL).encode("utf-8"))
    print("\n".join(report))
    print("R430_EMIT_OK md5 runner=" + out["md5"]
          + " ship=" + hashlib.md5(ship.encode("utf-8")).hexdigest())
    print(base.OK + " (the lmc-matrix runner + the ship tool + both derivation diffs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
