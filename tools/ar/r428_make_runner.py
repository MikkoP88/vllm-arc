#!/usr/bin/env python3
"""r428_make_runner.py -- derive the r428 GENERATOR FIX ROUND + RE-LEG
runner + its ship tool.

Inputs (each md5-gated before a byte is read; the vehicles are RE-DERIVED
by their own makers at emit time, each maker's own md5 cross-read against
the file on disk -- two readers, one pin):
  tools/ar/r427_degrate_mxrt_p74t.sh     the tracked r427 runner (the cell-C
                                        body + the battery v2 + the mx
                                        census v1)
  tools/ar/r427_ship_degrate.sh          the tracked r427 ship tool
  tools/ar/r427_mxrt_block.py ->         the r427 probe overlay (BYTE-
                                        IDENTICAL on r428)
  tools/ar/r427_bank_defs.py ->          the oracle v2 (BYTE-IDENTICAL)
  tools/ar/r428_mxproof_make.py ->       the r428 mx proof (+ ARM T)
  the r428 authoring set                gen_splice + gen_text + shell_blocks

Outputs (DERIVED, never hand-edited; each derivation diff ships beside them):
  tools/ar/r428_genfix_mxrt_p74t.sh    the generator-fix leg runner
  tools/ar/r428_ship_genfix.sh         its ship tool
  tools/ar/r428_overlays/DERIVATION-r428_genfix_mxrt_p74t.sh.diff
  tools/ar/r428_overlays/DERIVATION-r428_ship_genfix.sh.diff

THE GENERATOR FIX ROUND -- each fix one honest FAIL of the r427 verdict or
one gap its escape analysis named:
  1. THE CENSUS LINE-FORM FIX  the r427 census matched its forms at column 0;
     the live serve log carries the vllm log prefix there and the census read
     0 of 2392 registry lines. The r428 census strips the prefix once per
     line and accounts EVERY tagged line (pfx / nopfx / stray); the ninth
     gate MXFORM makes the silent-shortfall class a FAIL.
  2. THE MX PROOF'S ARM T  the proof mounts THIS runner, extracts the census
     seat from its bytes, prints its own registry lines through the IMAGE'S
     OWN system_utils._add_prefix (plain / colored / bare) and reads them
     back through that census -- the coupling proven before any engine byte.
  3. THE CROSSING-STEP CLASS  the chunk reader names the class (cross = SKIP
     / LAND, both EXACT; SPLIT / OTHER = DRIFT) -- the r427 P1WINDOW FAIL was
     a reader-model gap (22 Stored lines = the decode page crossing banked a
     third mamba object per worker), the engine clean.
  4. MXPOS idx-scoped + the mamba seat's start geometry RECORDED; three
     retired battery texts restated; the ledger echo's doubled lineage term.

  --measure   the lenient pass: every anchor + census term MEASURED and
              printed (got vs the current expect), nothing written -- the
              authoring aid; a failed anchor is recorded, never chained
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

import r428_gen_splice as gs  # noqa: E402  (chains r427 -> r425 -> r424)

base = gs.base  # r424_make_runner: fill / parse gate / udiff / plus_law
prev = gs.prev  # r425_make_runner: the helpers + LENIENT / PROBLEMS / RAW

# the splice chain re-set the shared markers at import time (prev sets
# base.FAIL/base.OK to the r425 values); THIS leg's failures speak r428:
base.FAIL = "R428_DERIVE_FAIL"
base.OK = "R428_RUNNER_OK"

MX_GATES = gs.sb.MX_GATES  # the nine r428 gates (MXFORM the new first)
ORACLE_CONSTS = (
    "CAP = 1024", "KNOWN = 1400",
    'P1_MD5 = "2fa1e600775a36a4f1050d2926bb516a"',
    'P2_MD5 = "68724289fb7f208766f0e363b1443575"',
    'L4_MD5 = "e5a6efa97f67629de06f491f89e88e3d"',
    'LS2_MD5 = "eb9608d24d0d0c23e0c480ed29607a59"',
    'EXP = {"C": (21, 21), "FISHER": (17, 17), "ISO": (4, 4)}',
)

RUNNER_CENSUS = (
    # the id swaps are COMPLETE: no r427 marker, legdir or source name; the
    # verdict marker renamed; the ledger id carried under r428
    ("R427_", 0), ("R428_DEGRATE_VERDICT", 0), ("r427_degrate_mxrt_p74t.sh", 0),
    ("p77_r427_degrate_mxrt", 0), ("results/2026-12-14-p77-r427-degrate-mxrt", 0),
    ("R428_GENFIX_VERDICT", 3), ("r428_hypotheses", 2),
    ("p77_r428_genfix_mxrt", 3), ("r428_genfix_mxrt_p74t.sh", 4),
    ("nohup setsid bash /root/build/r428_genfix_mxrt_p74t.sh", 1),
    ("R428_NEXT:", 2), ("R428_LMC_BEGIN", 1),  # the name rides the r427 marker
    ("THE r428 GENERATOR FIX ROUND", 2), ("THE r427 DEGENERATE-RATE RESOLUTION LEG", 0),
    ("set -uo pipefail", 1), ("R428_STALE_LEGDIR: FAIL", 1),
    # the carried cell-C terms (the r427 cell-C body rides VERBATIM)
    ("PROBE_CAP=1024", 1), ("PROBE_CAP=$PROBE_CAP", 1),
    ("contract_class() {", 1), ('contract_class "$P1C"', 1),
    ("RT_STORES_LO=$prev", 1), ("RT_STORES_HI=$prev", 1),
    ("wnobound", 3), ("R424_RTPROOF_OK", 3), ("the RAM-budget gate", 1),
    ("churn_probe_pass CHURND", 0), ("Stored [1-9][0-9]* out of total .* tokens", 0),
    ("R428_A_CHURNSCORE class=HELD", 1), ("R428_A_CHURNSCORE class=BROKEN", 1),
    # THE WARM TRIGGER (its two seats: before the churn cell + before the battery)
    ("build_warm_payloads() {", 1), ("warm_trigger() {", 1),
    ('warm_trigger "before cell churn"', 1), ('warm_trigger "before the battery"', 1),
    ("stores_now=$n1 polls=$polls", 1),
    # THE CHUNK-PLAN GATE (the filled reader constants are the bank-derived
    # pins: P=1152 B=8192 KS=[11] ILK -- a bank change fails the emit)
    ("chunk_read() {", 1), ("chunk_gate() {", 1), ("chunk_load_term() {", 1),
    ('chunk_gate "$MTP_S1" "$MTP_E1" "$STORES1" "$D/churn_pass1.out"', 1),
    ("chunk_gate pre=$CP_PRE", 1),
    ("R428_A_P1WINDOW_OK", 1), ("R428_A_P1WINDOW: FAIL", 1),
    ("R428_A_CHUNKLOAD_OK", 1), ("R428_A_CHUNKLOAD: FAIL", 1),
    ("P = 1152", 1), ("B = 8192", 1), ("KS = [11]", 1),
    # THE CROSSING-STEP CLASS (r428): the mtail reader + the LAND expectation
    # + the class on the chunk_class line + the gate / verdict echoes
    ("def mtail(lines):", 1), ("exp3 = exp + collections.Counter({(\"mam\", P): 1})", 1),
    ("exp3 = ilk\n", 1), ('cross = "LAND"', 1), ('cross = "SPLIT"', 1),
    ('cross = "OTHER"', 1), ('cross = "SKIP" if kind == "plan" else "NA"', 1),
    ("m3 = sum(1 for w in (w0, w1) if w.get((\"mam\", P), 0) == 3)", 1),
    ("mam3={} mtail={} cross={}", 1), ("cross=${crs:-NA}", 3),
    ("crs=$(sed -n 's/^chunk_class P1WIN ", 1),
    ("| lineage=${RTLG:-lineage=NA} |", 0), ("| ${RTLG:-lineage=NA} |", 1),
    ("rt_lineage=${RTLG_CLS}", 1),
    # THE OVERLAY PINS (the r427 vehicle in the bind seat + its r424
    # derivation source + the r428 mx proof + the launch-path runner; every
    # md5 the generator's own pin)
    ("OVERLAY_DET=$R/r427/r427_mxrt_probe_det.py", 1), ("OVERLAY_DET_MD5=" + gs.MXRT_MD5, 1),
    ("R424_DET=$R/r424/r424_rt_probe_det.py", 1), ("R424_DET_MD5=" + gs.R424_MD5, 1),
    ("MXPROOF=$R/r428/r428_mxproof.py", 1), ("MXPROOF_MD5=" + gs.MXPROOF_MD5, 1),
    ("RUNNER_SH=" + gs.RUNNER_SH, 1),
    ("ARC_PD_LMCDIAG_DET=$OVERLAY_DET", 1),
    ("R428_OVERLAY: FAIL", 1),
    ("ship tools/ar/r427_overlays/r427_mxrt_probe_det.py to $R/r427/ first", 1),
    ("ship tools/ar/r428_mxproof.py to $R/r428/ first", 1),
    ("ship tools/ar/r427_mxproof.py", 0), ("$R/r427/r427_mxproof.py", 0),
    # THE MX PROOF PREFLIGHT (seated before the W14 stop; the three proof
    # blocks' own command forms: x.py / rt.py / mx.py over the SAME overlay;
    # r428: the runner mounted + the runner-md5 gate (arm T's source))
    ("R428_MXPROOF_OK", 3), ("R428_MXPROOF: REFUSED", 4),
    ('grep -q "^R428_MXPROOF_OK" "$D/mxproof.txt"', 1),
    ('-v "$MXPROOF":/tmp/mx.py:ro', 1), ('-v "$R424_DET":/tmp/r424.py:ro', 1),
    ('-v "$RUNNER_SH":/tmp/runner.sh:ro', 1),
    ("/tmp/mx.py --overlay /tmp/ov.py --overlay-md5 ", 1),
    ("/tmp/x.py --overlay /tmp/ov.py --overlay-md5 ", 1),
    ("/tmp/rt.py --overlay /tmp/ov.py --overlay-md5 ", 1),
    ("--r424 /tmp/r424.py --r424-md5 ", 1),
    ("--adapter $SP/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py --adapter-md5 ", 1),
    ('--runner /tmp/runner.sh --runner-md5 \'"$RSMD"', 1),  # INSIDE the -c string (the 4th span)
    ('--adapter-md5 \'"$KIT_MD5"\' --runner /tmp/runner.sh', 1),
    ('RSMD=$(md5sum "$RUNNER_SH"', 1),
    ("R420_PROBEPROOF_OK", 2),
    # THE BATTERY v2 (the oracle constants: every one a bank-derived pin,
    # re-derived by the oracle v2's own maker at emit time)
    ("build_battery_payloads() {", 1), ("bat_pass() {", 1), ("bat_census() {", 1),
    ("vfield() {", 1), ("oracle_read() {", 1), ("battery_cell() {", 1),
    ("battery_cell\n", 1), ("bat_mark $1 s=$s e=$e", 1),
    ("R428_BAT_PAYLOADS: WARN", 1),
    ("R428_BAT_NONVACUOUS", 2), ("R428_BAT_SIGNATURE", 2),
    ("R428_BAT_NATIVE_DET", 1), ("R428_BAT_LOADED_DET", 1),
    ("R428_BAT_CONTRACT_OK", 1), ("R428_BAT_CONTRACT: FAIL", 1),
    ("def majority(pop):", 1), ("def fisher_p(", 1),
    # the raw-response capture (pass records + the two preserve loops)
    ("local RAW=\"${2%.out}_resp.json\"", 1),
    ("-o \"$RAW\" 2>/dev/null || : > \"$RAW\"", 1),
    ("\"$1\" \"$RAW\" > \"$2\" 2>&1", 1),
    ("churn_pass1_resp.json churn_pass2_resp.json", 2),
    # the three retired battery texts (r428): the old forms GONE, the new in
    ("the L4 class reproduced 4/4 loaded and 0/4 native", 0),
    ("ISOLATION-CONVICTED = the R*L repeats degenerate 4/4 loaded and 0/4 native [a deterministic "
     "loaded-content class]", 1),
    ("The contract class is SIDE-SPECIFIC", 1), ("its REVERSE a native-side class, RECORDED", 1),
    # THE MX CENSUS v2 (the reader + the nine gates + the verdict term)
    ("mx_census_all() {", 1), ("mx_census_all > \"$D/mx_census.txt\"", 1),
    ("_mx_${MXV:-NA}", 2),
    ("_idv_${IDV_CLS:-NA}_seat_instance_", 2),
    ("R428_C_MXFORM_OK", 1), ("R428_C_MXFORM: FAIL", 1),
    ("R428_C_MXPOSMAM", 3),  # the header mention + the gate comment + the echo
    ("names={} bnames={}", 1), ("mx_stray {} {}", 1), ("mx_stray SERVE {}", 1),
    ("PFX = re.compile(", 1), ('s = s[m.end():]', 1),
    ('st[tier + "_stores"] += 1', 1), ('st[pcls + "_" + tier] += 1', 1),
    ('st["mam_s0"] += 1', 1), ('st["mam_s1"] += 1', 1),
    ('for nm, c in st["names"].items():', 1), ('for nm, c in boot["names"].items():', 1),
    ("the r427 bank: 134 mam stores at start=0, 42 mam loads pos=0 hit=1", 1),
    ("posk_idx=${MXPOSKI} posm_idx=0", 1), ("posk_idx=0 = the position term UNREADABLE", 1),
    # CELL F RETIRED (GREEN in the r426 bank -- every marker must be GONE;
    # the mix-arm function definition (r394) sits OUTSIDE the retired span)
    ("R428_CELLF_BEGIN", 0), ("R428_CELLF_END", 0), ("boot_has() {", 0),
    ("build_cellf_payloads() {", 0), ("cellf_reads() {", 0),
    ("r421_census_F", 0), ("R428_F_", 0), ("cellF", 0), ("CELLF", 0),
    ("cellf", 0), ("ARC_LMC=0", 0), ("f_verdict", 0),
    ("churn_cell_mixed", 1),
    # the hardened W14 trap grep
    ("ENGINE_SETTLE|BOOT_STALL|GPU_MEM_BEFORE_BOOT|KERNEL_EVENTS|ATTEMPT", 1),
    # the boot-death cleanup + the cell teardown + every FAIL gate's
    # increment (one row for the gate-count itself -- a new gate shifts it:
    # 70 = the carried 69 + the MXFORM gate)
    ("docker rm -f $CNAME", 2), ("GATE_FAIL=$((GATE_FAIL+1))", 70),
    # THE LAUNCH-CHAIN HARDENING (the attempt-1 record): the W14 stop is a
    # VERIFIED gate (x3 FAIL arms: still running / ss absent / port held,
    # + the NEXT_RED mention) and the identity gate a HARD STOP (its FAIL
    # echo + the NEXT_RED mention); the EngineCore liveness probe = the
    # boot_wait idiom + the identity gate
    ("docker stop radiance-test", 1), ("R428_W14_STOPPED", 1), ("R428_W14_STOP: FAIL", 4),
    ("command -v ss >/dev/null 2>&1", 1), ("ss -ltn 2>/dev/null | grep -qE ':8000[[:space:]]'", 1),
    ("R428_C_IDENTITY_OK", 1), ("R428_C_IDENTITY: FAIL", 2),
    ("docker exec $CNAME pgrep -f EngineCore >/dev/null 2>&1", 2),
    # the prior-image ancestry mentions, PINNED (carried provenance: the sha
    # rows + their grep/mismatch echoes + the lineage comments + the r420
    # proof filename) -- a NEW stale mention shifts the pin = the census
    # fails (512 = the carried cap/timeout bytes; gemma = NEXT_GREEN's leg name)
    ("p74s", 12), ("p74r", 6), ("p74q", 6), ("p74p", 5),
    ("512", 5), ("gemma", 1),
)
RUNNER_CENSUS += tuple(("R428_C_" + g + "_OK", 1) for g in MX_GATES)
RUNNER_CENSUS += tuple(("R428_C_" + g + ": FAIL", 1) for g in MX_GATES)
RUNNER_CENSUS += tuple((c, 1) for c in ORACLE_CONSTS)

SHIP_CENSUS = (
    ("R427_", 0), ("r427_degrate_mxrt_p74t.sh", 0), ("p77_r427_degrate_mxrt", 0),
    ("tools/ar/r427_ship_degrate.sh", 0),
    ("R428_DEGRATE_VERDICT", 0),
    ("R428_GENFIX_VERDICT", 2),
    # the runner name: the bullet + the header launch + the body five
    # (RUNNER= / the scp / the md5 poll / the mismatch echo / the launch echo)
    ("r428_genfix_mxrt_p74t.sh", 7),
    ("p77_r428_genfix_mxrt", 3), ("tools/ar/r428_ship_genfix.sh", 2),
    ("R428_", 30), ("RUNNER_MD5=", 1), ("set -euo pipefail", 1),
    ("an r428 runner process is live", 1),
    # the carried proof bullets + the r427 vehicle bullets; each vehicle
    # name x5 = its bullet + its variable + its scp + its md5 poll + its
    # mismatch echo; DST427 x4 = the definition + the mkdir + the overlay's
    # scp + its poll; DST428 x4 = the same four for the mx proof;
    # R428_ x30 = the carried markers + the mismatch echoes + the header's
    # poll marker + the mx proof bullet's marker mention + the hard-stop
    # note's two markers (the attempt-1 record)
    ("R424_RTPROOF_OK", 1), ("R420_PROBEPROOF_OK", 1), ("R428_MXPROOF_OK", 1),
    ("r424_rt_probe_det.py", 5), ("r424_rtproof.py", 5),
    ("r427_mxrt_probe_det.py", 5), ("r428_mxproof.py", 5), ("r427_mxproof.py", 0),
    ("DST427", 4), ("DST428", 4), ("check_md5 \"", 7), ("R428_LOCAL_MD5_OK", 1),
    # the five carried mismatch echoes + the two r427 vehicle verifies
    ("R428_SHIP_MD5_MISMATCH", 7),
    ("the eight files are TRACKED-COMMITTED-CLEAN", 1),
    ("the eight shipped/plumbed files TRACKED-COMMITTED-CLEAN", 1),
    ("THREE offline CPU proof preflights", 1),
    ("the r428 mx registry proof incl. arm T: the prefix coupling", 1),
    ("ARM T THE PREFIX COUPLING", 1), ("DST428/r428_mxproof.py", 2),  # the scp + the md5 read
    ("$DST427 $DST428 $LEGDIR", 1),
    ("p74s", 5),
)

# the prior-image ancestry mentions are PINNED in the census (the p74s/
# p74r/p74q/p74p rows: carried provenance, never an active seat); STALE_RE
# is the REPORT naming each line for the judgment, and r424/r423/r426 prose
# is REPORTED then pinned (r427 citations are this leg's provenance).
STALE_RE = re.compile(r"(?m)^.*(?:\bp74s\b|\bp74r\b|\bp74q\b|\bp74p\b).*$")
OLD_RE = re.compile(r"(?m)^.*(?:\br424\b|\br423\b|\br426\b).*$")


def judge(out, report):
    runner, ship = out["runner"], out["ship"]
    for label, body, pairs in (("runner", runner, RUNNER_CENSUS), ("ship", ship, SHIP_CENSUS)):
        for needle, expect in pairs:
            got = body.count(needle)
            report.append(f"    {needle[:48]!r:<52} got={got} expect={expect}")
            if got != expect and not prev.LENIENT:
                prev._fail(f"the {label} census", f"{needle!r} got={got} expect={expect}")
        for i, ln in enumerate(STALE_RE.findall(body), 1):
            report.append(f"    {label} stale {i}: {ln.strip()[:100]}")
        for i, ln in enumerate(OLD_RE.findall(body), 1):
            report.append(f"    {label} old {i}: {ln.strip()[:100]}")
    # THE VERBATIM-EMBED LAW: the oracle v2 + the mx census reader (closed by
    # a blank line + PYEOF -- the fusion witness) + the mx gate block ride
    # the runner BYTE-EXACT (the bank-time recount extracts them back and
    # diffs against the tracked authoring set)
    embedded = (("the oracle v2", out["oracle_v2"]), ("the mx census reader", gs.sb.MX_PY + "\nPYEOF\n"),
                ("the mx gate block", gs.MX_MAIN28[1:]))
    for what, blk in embedded:
        got = runner.count(blk)
        report.append(f"    [embedded] {what:<24} got={got} expect=1")
        if got != 1 and not prev.LENIENT:
            prev._fail("the verbatim-embed law", f"{what} embedded {got}x (want exactly 1)")
    # THE MX PROOF COMMAND LINE: the r420 block's own prefix (proven at the
    # splice by gs27._mx_prefix) + the runner operands INSIDE the -c command
    # string (a fourth single-quoted span, its md5 double-quoted outside);
    # the line's single quotes = 8 = the r427 6 + the operand span (the quote
    # law's even count alone would pass a reopened span closing later)
    cmd = [ln for ln in runner.split("\n") if " /opt/venv/bin/python /tmp/mx.py " in ln]
    if len(cmd) != 1:
        prev._fail("the mx proof command line", f"{len(cmd)} lines carry /tmp/mx.py (want 1)")
    else:
        quotes = cmd[0].count("'")
        ok = (cmd[0].startswith("  'SP=")
              and cmd[0].endswith('--adapter-md5 \'"$KIT_MD5"\' --runner /tmp/runner.sh --runner-md5 \'"$RSMD" \\')
              and quotes == 8)
        report.append(f"    [mx cmd] quotes={quotes} (want 8) tail={cmd[0][-64:]!r}")
        if not ok and not prev.LENIENT:
            prev._fail("the mx proof command line", f"quotes={quotes} head={cmd[0][:50]!r} tail={cmd[0][-70:]!r}")
    strays = base.plus_law(runner, out["carried"],
                           [(None, b) for b in list(prev.RAW) + list(out["raw_extra"])])
    if strays:
        prev._fail("the plus law", f"{len(strays)} stray indented + lines: {strays[:3]}")
    bad = [t for t in (runner, ship) if "@@" in t]
    if bad:
        prev._fail("the fill", "an unresolved @@PLACEHOLDER@@ survived")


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
        print("R428_MEASURE_DONE problems=" + str(len(prev.PROBLEMS)))
        return 0
    if prev.PROBLEMS:
        print("\n".join(report))
        raise SystemExit(f"{base.FAIL}: {len(prev.PROBLEMS)} anchor problems (the report above)")
    runner, ship = out["runner"], out["ship"]
    tools = [("r428_genfix_mxrt_p74t.sh", runner), ("r428_ship_genfix.sh", ship)]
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
    print("R428_EMIT_OK md5 runner=" + out["md5"]
          + " ship=" + hashlib.md5(ship.encode("utf-8")).hexdigest())
    print(base.OK + " (the generator-fix runner + the ship tool + both derivation diffs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
