#!/usr/bin/env python3
"""r427_make_runner.py -- derive the r427 DEGENERATE-RATE RESOLUTION leg
runner + its ship tool.

Inputs (each md5-gated before a byte is read; the vehicles are RE-DERIVED
by their own makers at emit time, each maker's own md5 cross-read against
the file on disk -- two readers, one pin):
  tools/ar/r426_oracle_stab_p74t.sh     the tracked r426 runner (the cell-C body)
  tools/ar/r426_ship_oracle.sh          the tracked r426 ship tool
  tools/ar/r427_mxrt_block.py ->        the r427 probe overlay (the r424
                                        vehicle + the idx/mamba registry)
  tools/ar/r427_bank_defs.py ->         the oracle v2 (the r426 bank's
                                        defs + the tracked runner's heredoc)
  tools/ar/r427_mxproof.py              the mx registry's offline CPU proof
  the r427 authoring set                gen_splice + gen_text + shell_blocks

Outputs (DERIVED, never hand-edited; each derivation diff ships beside them):
  tools/ar/r427_degrate_mxrt_p74t.sh    the degenerate-rate leg runner
  tools/ar/r427_ship_degrate.sh         its ship tool
  tools/ar/r427_overlays/DERIVATION-r427_degrate_mxrt_p74t.sh.diff
  tools/ar/r427_overlays/DERIVATION-r427_ship_degrate.sh.diff

THE DEGENERATE-RATE RESOLUTION ROUND the r426 verdict named (its honest
FAIL: two degenerate completions on the loaded side where the native side
carried none -- a small-population cross-read; the oracle itself convicted
nondeterministic at the source, the robust majority 1400 on every
population):
  1. THE BATTERY v2      the Fisher population grown to 17+17 (10+10 greedy
     + 6+6 sampled) + THE ISOLATION ARM (R*L = the same probe KV loaded four
     more times vs R*N = the same prompt native four more times); the
     contract ladder's first match decides (only HELD-* is green); the r426
     pair classifier rides BYTE-IDENTICAL as the RECORDED covariate.
  2. THE MX REGISTRY     the r409b consumer-side hunt at the idx + mamba
     tiers: the store/load round trip at the two connector seats under THE
     OBJECT LAW (whole-object digest = identity, the chunk start = key
     lineage, the pass-1 arm flag = armed lineage on the FIRST external
     load alone); eight gates, NEVER a pinned object count.
  3. CELL F RETIRED      GREEN in the r426 bank; the battery's own 21
     natives carry the control. Every cell-F marker must be GONE.
  4. THE MX PROOF        joins the preflight: three offline CPU proofs gate
     the vehicles BEFORE the W14 stop (a REFUSAL = the shipped bytes).
  5. THE LAUNCH-CHAIN    HARDENING (the attempt-1 record, banked at
     results/2026-12-14-p77-r427-degrate-mxrt/leg/attempt1): ONE stray quote
     on the mx proof command swallowed the host lines after it -- W14 was
     never stopped, the arc server died on the port W14 owns, and every cell
     measured W14's engine while the leg only COUNTED a failed identity
     gate. The W14 stop is now a VERIFIED gate and the identity gate a HARD
     STOP (exit 1; the EXIT trap restores W14); THE QUOTE LAW
     (r427_gen_splice.quote_law) reads every proof command line (the
     attempt-1 line: 7 quotes, odd; the emitted: 6, even) and the selftest's
     ARM F executes every proof block under a stubbed docker, convicting the
     banked attempt-1 bytes.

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

import r427_gen_splice as gs  # noqa: E402  (chains r425_make_runner -> r424)

base = gs.base  # r424_make_runner: fill / parse gate / udiff / plus_law
prev = gs.prev  # r425_make_runner: the helpers + LENIENT / PROBLEMS / RAW

# the splice chain re-set the shared markers at import time (prev sets
# base.FAIL/base.OK to the r425 values); THIS leg's failures speak r427:
base.FAIL = "R427_DERIVE_FAIL"
base.OK = "R427_RUNNER_OK"

MX_GATES = ("MXWRAP", "MXARM", "MXLOAD", "MXPOS", "MXP1", "MXNAT", "MXVAC", "MXWINDOWS")
ORACLE_CONSTS = (
    "CAP = 1024", "KNOWN = 1400",
    'P1_MD5 = "2fa1e600775a36a4f1050d2926bb516a"',
    'P2_MD5 = "68724289fb7f208766f0e363b1443575"',
    'L4_MD5 = "e5a6efa97f67629de06f491f89e88e3d"',
    'LS2_MD5 = "eb9608d24d0d0c23e0c480ed29607a59"',
    'EXP = {"C": (21, 21), "FISHER": (17, 17), "ISO": (4, 4)}',
)

RUNNER_CENSUS = (
    # the id swaps are COMPLETE: no r426 marker, legdir or source name; the
    # verdict marker renamed; the ledger id carried under r427
    ("R426_", 0), ("R427_ORACLE_VERDICT", 0), ("r426_oracle_stab_p74t.sh", 0),
    ("p77_r426_oracle_stab", 0), ("results/2026-12-14-p77-r426-oracle-stab", 0),
    ("R427_DEGRATE_VERDICT", 3), ("r427_hypotheses", 2),
    ("p77_r427_degrate_mxrt", 3), ("r427_degrate_mxrt_p74t.sh", 3),
    ("nohup setsid bash /root/build/r427_degrate_mxrt_p74t.sh", 1),
    ("R427_NEXT:", 2), ("R427_LMC_BEGIN", 1),  # the name rides the r426 marker
    ("THE r427 DEGENERATE-RATE RESOLUTION LEG ON p74t", 2),
    ("set -uo pipefail", 1), ("R427_STALE_LEGDIR: FAIL", 1),
    # the carried cell-C terms (the r426 cell-C body rides VERBATIM; the
    # r426 head is DROPPED -- its cell-F + 512-cap mentions are gone)
    ("PROBE_CAP=1024", 1), ("PROBE_CAP=$PROBE_CAP", 1),
    ("contract_class() {", 1), ('contract_class "$P1C"', 1),
    ("RT_STORES_LO=$prev", 1), ("RT_STORES_HI=$prev", 1),
    ("wnobound", 3), ("R424_RTPROOF_OK", 3), ("the RAM-budget gate", 1),
    ("churn_probe_pass CHURND", 0), ("Stored [1-9][0-9]* out of total .* tokens", 0),
    ("R427_A_CHURNSCORE class=HELD", 1), ("R427_A_CHURNSCORE class=BROKEN", 1),
    # THE WARM TRIGGER (its two seats: before the churn cell + before the battery)
    ("build_warm_payloads() {", 1), ("warm_trigger() {", 1),
    ('warm_trigger "before cell churn"', 1), ('warm_trigger "before the battery"', 1),
    ("stores_now=$n1 polls=$polls", 1),
    # THE CHUNK-PLAN GATE (the filled reader constants are the bank-derived
    # pins: P=1152 B=8192 KS=[11] ILK -- a bank change fails the emit)
    ("chunk_read() {", 1), ("chunk_gate() {", 1), ("chunk_load_term() {", 1),
    ('chunk_gate "$MTP_S1" "$MTP_E1" "$STORES1" "$D/churn_pass1.out"', 1),
    ("chunk_gate pre=$CP_PRE", 1),
    ("R427_A_P1WINDOW_OK", 1), ("R427_A_P1WINDOW: FAIL", 1),
    ("R427_A_CHUNKLOAD_OK", 1), ("R427_A_CHUNKLOAD: FAIL", 1),
    ("P = 1152", 1), ("B = 8192", 1), ("KS = [11]", 1),
    # THE OVERLAY PINS (the r427 vehicle in the bind seat + its r424
    # derivation source + the mx proof; every md5 the generator's own pin)
    ("OVERLAY_DET=$R/r427/r427_mxrt_probe_det.py", 1), ("OVERLAY_DET_MD5=" + gs.MXRT_MD5, 1),
    ("R424_DET=$R/r424/r424_rt_probe_det.py", 1), ("R424_DET_MD5=" + gs.R424_MD5, 1),
    ("MXPROOF=$R/r427/r427_mxproof.py", 1), ("MXPROOF_MD5=" + gs.MXPROOF_MD5, 1),
    ("ARC_PD_LMCDIAG_DET=$OVERLAY_DET", 1),
    ("R427_OVERLAY: FAIL", 1),
    ("ship tools/ar/r427_overlays/r427_mxrt_probe_det.py to $R/r427/ first", 1),
    # THE MX PROOF PREFLIGHT (seated before the W14 stop; the three proof
    # blocks' own command forms: x.py / rt.py / mx.py over the SAME overlay)
    ("R427_MXPROOF_OK", 3), ("R427_MXPROOF: REFUSED", 3),
    ('grep -q "^R427_MXPROOF_OK" "$D/mxproof.txt"', 1),
    ('-v "$MXPROOF":/tmp/mx.py:ro', 1), ('-v "$R424_DET":/tmp/r424.py:ro', 1),
    ("/tmp/mx.py --overlay /tmp/ov.py --overlay-md5 ", 1),
    ("/tmp/x.py --overlay /tmp/ov.py --overlay-md5 ", 1),
    ("/tmp/rt.py --overlay /tmp/ov.py --overlay-md5 ", 1),
    ("--r424 /tmp/r424.py --r424-md5 ", 1),
    ("--adapter $SP/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py --adapter-md5 ", 1),
    ("R420_PROBEPROOF_OK", 2),
    # THE BATTERY v2 (the oracle constants: every one a bank-derived pin,
    # re-derived by the oracle v2's own maker at emit time)
    ("build_battery_payloads() {", 1), ("bat_pass() {", 1), ("bat_census() {", 1),
    ("vfield() {", 1), ("oracle_read() {", 1), ("battery_cell() {", 1),
    ("battery_cell\n", 1), ("bat_mark $1 s=$s e=$e", 1),
    ("R427_BAT_PAYLOADS: WARN", 1),
    ("R427_BAT_NONVACUOUS", 2), ("R427_BAT_SIGNATURE", 2),
    ("R427_BAT_NATIVE_DET", 1), ("R427_BAT_LOADED_DET", 1),
    ("R427_BAT_CONTRACT_OK", 1), ("R427_BAT_CONTRACT: FAIL", 1),
    ("def majority(pop):", 1), ("def fisher_p(", 1),
    # the raw-response capture (pass records + the two preserve loops)
    ("local RAW=\"${2%.out}_resp.json\"", 1),
    ("-o \"$RAW\" 2>/dev/null || : > \"$RAW\"", 1),
    ("\"$1\" \"$RAW\" > \"$2\" 2>&1", 1),
    ("churn_pass1_resp.json churn_pass2_resp.json", 2),
    # THE MX CENSUS (the readers + the eight gates + the verdict term)
    ("mx_census_all() {", 1), ("mx_census_all > \"$D/mx_census.txt\"", 1),
    ("_mx_${MXV:-NA}", 2),
    ("_idv_${IDV_CLS:-NA}_seat_instance_", 2),
    # CELL F RETIRED (GREEN in the r426 bank -- every marker must be GONE;
    # the mix-arm function definition (r394) sits OUTSIDE the retired span)
    ("R427_CELLF_BEGIN", 0), ("R427_CELLF_END", 0), ("boot_has() {", 0),
    ("build_cellf_payloads() {", 0), ("cellf_reads() {", 0),
    ("r421_census_F", 0), ("R427_F_", 0), ("cellF", 0), ("CELLF", 0),
    ("cellf", 0), ("ARC_LMC=0", 0), ("f_verdict", 0),
    ("churn_cell_mixed", 1),
    # the hardened W14 trap grep
    ("ENGINE_SETTLE|BOOT_STALL|GPU_MEM_BEFORE_BOOT|KERNEL_EVENTS|ATTEMPT", 1),
    # the boot-death cleanup + the cell teardown + every FAIL gate's
    # increment (one row for the gate-count itself -- a new gate shifts it:
    # 69 = the carried 70 minus the identity gate's counted arm, now a
    # HARD STOP)
    ("docker rm -f $CNAME", 2), ("GATE_FAIL=$((GATE_FAIL+1))", 69),
    # THE LAUNCH-CHAIN HARDENING (the attempt-1 record): the W14 stop is a
    # VERIFIED gate (x3 FAIL arms: still running / ss absent / port held,
    # + the NEXT_RED mention) and the identity gate a HARD STOP (its FAIL
    # echo + the NEXT_RED mention); the EngineCore liveness probe = the
    # boot_wait idiom + the identity gate
    ("docker stop radiance-test", 1), ("R427_W14_STOPPED", 1), ("R427_W14_STOP: FAIL", 4),
    ("command -v ss >/dev/null 2>&1", 1), ("ss -ltn 2>/dev/null | grep -qE ':8000[[:space:]]'", 1),
    ("R427_C_IDENTITY_OK", 1), ("R427_C_IDENTITY: FAIL", 2),
    ("docker exec $CNAME pgrep -f EngineCore >/dev/null 2>&1", 2),
    # the prior-image ancestry mentions, PINNED (carried provenance: the sha
    # rows + their grep/mismatch echoes + the lineage comments + the r420
    # proof filename) -- a NEW stale mention shifts the pin = the census
    # fails (R420_PROBEPROOF_OK = the preflight grep + its REFUSED echo;
    # 512 = the carried cap/timeout bytes; gemma = NEXT_GREEN's leg name)
    ("p74s", 12), ("p74r", 6), ("p74q", 6), ("p74p", 5),
    ("512", 5), ("gemma", 1),
)
RUNNER_CENSUS += tuple(("R427_C_" + g + "_OK", 1) for g in MX_GATES)
RUNNER_CENSUS += tuple(("R427_C_" + g + ": FAIL", 1) for g in MX_GATES)
RUNNER_CENSUS += tuple((c, 1) for c in ORACLE_CONSTS)

SHIP_CENSUS = (
    ("R426_", 0), ("r426_oracle_stab_p74t.sh", 0), ("p77_r426_oracle_stab", 0),
    ("tools/ar/r426_ship_oracle.sh", 0),
    ("R427_ORACLE_VERDICT", 0),
    ("R427_DEGRATE_VERDICT", 2),
    # the runner name: the bullet + the header launch + the body five
    # (RUNNER= / the scp / the md5 poll / the mismatch echo / the launch echo)
    ("r427_degrate_mxrt_p74t.sh", 7),
    ("p77_r427_degrate_mxrt", 3), ("tools/ar/r427_ship_degrate.sh", 2),
    ("R427_", 30), ("RUNNER_MD5=", 1), ("set -euo pipefail", 1),
    ("an r427 runner process is live", 1),
    # the carried proof bullets + the r427 vehicle bullets; each vehicle
    # name x5 = its bullet + its variable + its scp + its md5 poll + its
    # mismatch echo; DST427 x6 = the definition + the mkdir + two scp + two
    # polls; R427_ x30 = the carried 24 + the two new mismatch echoes + the
    # header's poll marker + the mx proof bullet's marker mention + the
    # hard-stop note's two markers (the attempt-1 record)
    ("R424_RTPROOF_OK", 1), ("R420_PROBEPROOF_OK", 1), ("R427_MXPROOF_OK", 1),
    ("r424_rt_probe_det.py", 5), ("r424_rtproof.py", 5),
    ("r427_mxrt_probe_det.py", 5), ("r427_mxproof.py", 5),
    ("DST427", 6), ("check_md5 \"", 7), ("R427_LOCAL_MD5_OK", 1),
    # the five carried mismatch echoes + the two r427 vehicle verifies
    ("R427_SHIP_MD5_MISMATCH", 7),
    ("the eight files are TRACKED-COMMITTED-CLEAN", 1),
    ("the eight shipped/plumbed files TRACKED-COMMITTED-CLEAN", 1),
    ("THREE offline CPU proof preflights", 1),
    ("p74s", 5),
)

# the prior-image ancestry mentions are PINNED in the census (the p74s/
# p74r/p74q/p74p rows: carried provenance, never an active seat); STALE_RE
# is the REPORT naming each line for the judgment, and r424/r423/r426 prose
# is REPORTED then pinned (r425 + r426 citations are this leg's provenance).
STALE_RE = re.compile(r"(?m)^.*(?:\bp74s\b|\bp74r\b|\bp74q\b|\bp74p\b).*$")
OLD_RE = re.compile(r"(?m)^.*(?:\br424\b|\br423\b).*$")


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
    # THE VERBATIM-EMBED LAW: the oracle v2 + the mx census reader + the mx
    # gate block ride the runner BYTE-EXACT (the bank-time recount extracts
    # them back and diffs against the tracked authoring set)
    embedded = (("the oracle v2", out["oracle_v2"]), ("the mx census reader", gs.sb.MX_PY),
                ("the mx gate block", base.U(gs.sb.MX_MAIN)[1:]))
    for what, blk in embedded:
        got = runner.count(blk)
        report.append(f"    [embedded] {what:<24} got={got} expect=1")
        if got != 1 and not prev.LENIENT:
            prev._fail("the verbatim-embed law", f"{what} embedded {got}x (want exactly 1)")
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
        print("R427_MEASURE_DONE problems=" + str(len(prev.PROBLEMS)))
        return 0
    if prev.PROBLEMS:
        print("\n".join(report))
        raise SystemExit(f"{base.FAIL}: {len(prev.PROBLEMS)} anchor problems (the report above)")
    runner, ship = out["runner"], out["ship"]
    tools = [("r427_degrate_mxrt_p74t.sh", runner), ("r427_ship_degrate.sh", ship)]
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
    print("R427_EMIT_OK md5 runner=" + out["md5"]
          + " ship=" + hashlib.md5(ship.encode("utf-8")).hexdigest())
    print(base.OK + " (the degenerate-rate runner + the ship tool + both derivation diffs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
