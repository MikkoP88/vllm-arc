#!/usr/bin/env python3
"""r426_make_runner.py -- derive the r426 ORACLE-STABILITY leg runner + its
ship tool.

Inputs (each md5-gated before a byte is read; the banked oracles are read
byte-faithful after their own md5 gates):
  tools/ar/r425_lmc_cells_p74t.sh     the tracked r425 runner (the cell-C body)
  tools/ar/r425_ship_cells.sh         the tracked r425 ship tool
  the r425 banked oracles              serve log / markers / boot / records /
                                      the recount line / the warmup fork file
  the r426 authoring set               gen_bank + gen_splice + gen_text +
                                      shell_blocks + chunk_reader +
                                      oracle_reader + cellf_block

Outputs (DERIVED, never hand-edited; each derivation diff ships beside them):
  tools/ar/r426_oracle_stab_p74t.sh   the oracle-stability leg runner
  tools/ar/r426_ship_oracle.sh        its ship tool
  tools/ar/r426_overlays/DERIVATION-r426_oracle_stab_p74t.sh.diff
  tools/ar/r426_overlays/DERIVATION-r426_ship_oracle.sh.diff

THE ORACLE-STABILITY ROUND the r425 record named (the verdict's honest FAIL:
the pair's native pass stopped reading at manifest entry 1000 and stated
1001 while the loaded pass stated 1400 CORRECT -- THE ORACLE ITSELF was the
unstable term, never the loaded lane):
  1. THE WARM TRIGGER         a store span can sit PENDING in the worker and
     flush on the NEXT scheduler step (the r425 pass-1 window carried the
     interlock's 10 lagged lines): the trigger sends a short cold request +
     a chaser and polls the store-line count to stillness BEFORE a measured
     window opens; every battery pass runs its own chaser in its OWN window.
  2. THE CHUNK-PLAN GATE      the adapter chunk-accounting answer: the
     pass-1 window must hold EXACTLY plan(14,931, 558) per worker -- N
     Stored = the CHUNK SIZE (T==N on every banked line), the 11 slabs per
     tier = 4 full-prefill batch boundaries + the last-chunk prefix cut +
     the decode tail pages (P=1152, B=8192); the window's ILK half is the
     FIRST-REQUEST WARMUP's own max-batch stage (the fork file's lorem x
     max(2, mnbt//5+1) prompt chars), its shape plan(N,0) over the stage's
     page count.
  3. THE ROBUST-ANSWER BATTERY the answer term is the MAJORITY over
     coherent completions (10 native records vs 11 loaded), never a single
     native read; the r425 single-read pair score stays a RECORDED covariate.
  4. CELL F                   the qwen4 LMC-off native control at the same
     posture (ARC_LMC=0, NO probe overlay): nine native reads + the
     cross-boot token classes RECORDED + the hook-transparent gate; the r425
     cells D + E are RETIRED (both GREEN in the r425 bank).
  5. the trap-grep additions  the hardened r262 recipe's own markers
     (ENGINE_SETTLE / BOOT_STALL / GPU_MEM_BEFORE_BOOT / KERNEL_EVENTS /
     ATTEMPT) join the W14 EXIT-trap grep.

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

import r426_gen_splice as gs  # noqa: E402  (chains r425_make_runner -> r424)

base = gs.base  # r424_make_runner: fill / parse gate / udiff / plus_law
prev = gs.prev  # r425_make_runner: the helpers + LENIENT / PROBLEMS / RAW

# the splice chain re-set the shared markers at import time (prev sets
# base.FAIL/base.OK to the r425 values); THIS leg's failures speak r426:
base.FAIL = "R426_DERIVE_FAIL"
base.OK = "R426_RUNNER_OK"

RUNNER_CENSUS = (
    # the id swaps are COMPLETE: no r425 marker, legdir or source name; the
    # verdict marker renamed; the ledger id carried under r426
    ("R425_", 0), ("R426_LMC_VERDICT", 0), ("r425_lmc_cells_p74t.sh", 0),
    ("p77_r425_lmc_cells", 0), ("results/2026-12-13-p77-r425-lmc-cells", 0),
    ("R426_ORACLE_VERDICT", 3), ("r426_hypotheses", 2),
    ("p77_r426_oracle_stab", 3), ("r426_oracle_stab_p74t.sh", 3),
    ("nohup setsid bash /root/build/r426_oracle_stab_p74t.sh", 1),
    ("R426_NEXT:", 2), ("R426_LMC_BEGIN", 1),  # the name rides the r425 marker
    ("THE r426 ORACLE-STABILITY LEG ON p74t", 2),
    ("set -uo pipefail", 1), ("R426_STALE_LEGDIR: FAIL", 1),
    # the carried fix-round terms (the r425 cell-C body rides VERBATIM; the
    # r425 head is DROPPED -- its PROBE_CAP + wnobound mentions are gone)
    ("PROBE_CAP=1024", 1), ("PROBE_CAP=$PROBE_CAP", 1),
    ("contract_class() {", 1), ('contract_class "$P1C"', 1),
    ("RT_STORES_LO=$prev", 1), ("RT_STORES_HI=$prev", 1),
    ("wnobound", 3), ("R424_RTPROOF_OK", 3), ("the RAM-budget gate", 1),
    ("churn_probe_pass CHURND", 0), ("Stored [1-9][0-9]* out of total .* tokens", 0),
    ("R426_A_CHURNSCORE class=HELD", 1), ("R426_A_CHURNSCORE class=BROKEN", 1),
    # HEAD_A + the battery OK/FAIL + the three CHURNSCORE_NEW mentions + NEXT
    ("R426_BAT_CONTRACT", 7),
    # THE WARM TRIGGER (its two seats: before the churn cell + before the battery)
    ("build_warm_payloads() {", 1), ("warm_trigger() {", 1),
    ('warm_trigger "before cell churn"', 1), ('warm_trigger "before the battery"', 1),
    ("stores_now=$n1 polls=$polls", 1),
    # THE CHUNK-PLAN GATE (the filled reader constants are the bank-derived
    # pins: P=1152 B=8192 KS=[11] ILK -- a bank change fails the emit)
    ("chunk_read() {", 1), ("chunk_gate() {", 1), ("chunk_load_term() {", 1),
    ('chunk_gate "$MTP_S1" "$MTP_E1" "$STORES1" "$D/churn_pass1.out"', 1),
    ("chunk_gate pre=$CP_PRE", 1),
    ("R426_A_P1WINDOW_OK", 1), ("R426_A_P1WINDOW: FAIL", 1),
    ("R426_A_CHUNKLOAD_OK", 1), ("R426_A_CHUNKLOAD: FAIL", 1),
    ("P = 1152", 1), ("B = 8192", 1), ("KS = [11]", 1),
    ("json.loads('{\"attn\": {\"1152\": 1, \"6912\": 1}", 1),
    ("\"mam\": {\"1152\": 1}}", 1),
    # THE ROBUST-ANSWER BATTERY (the oracle constants: CAP/KNOWN/the pair
    # md5s/the record counts -- every one a bank-derived pin)
    ("build_battery_payloads() {", 1), ("bat_pass() {", 1),
    ("vfield() {", 1), ("oracle_read() {", 1), ("battery_cell() {", 1),
    ("battery_cell\n", 1), ("bat_mark $1 s=$s e=$e", 1),
    ("R426_BAT_PAYLOADS: WARN", 1), ("R426_BAT_RECORD", 1),
    ("R426_BAT_NONVACUOUS", 2), ("R426_BAT_SIGNATURE", 2),
    ("R426_BAT_NATIVE_DET", 1), ("R426_BAT_LOADED_DET", 1),
    ("R426_BAT_CONTRACT_OK", 1), ("R426_BAT_CONTRACT: FAIL", 1),
    ("parsed_n=${pn:-NA} of 10 parsed_l=${pl:-NA} of 11", 1),
    ("def majority(pop):", 1), ("CAP = 1024", 1), ("KNOWN = 1400", 1),
    ("P1_MD5 = \"4ece5753e2a777a5b6027d3d5f4b92ce\"", 1),
    ("P2_MD5 = \"976d9e0e310b54c7fed4439697cb8d8b\"", 1),
    ("EXP = {\"C\": (10, 11), \"F\": (9, 0)}", 1),
    # the verdict terms: the oracle reader's own parse/print sites + the
    # battery/cell greps + the NEXT_RED decomposition mentions
    ("battery_verdict ", 7), ("f_verdict ", 5),
    ("HELD-KNOWN", 2), ("HELD-NONINF", 2), ("BROKEN-INFERIOR", 3),
    ("ORACLE-UNSTABLE", 3),
    # the raw-response capture (pass records + the two preserve loops)
    ("local RAW=\"${2%.out}_resp.json\"", 1),
    ("-o \"$RAW\" 2>/dev/null || : > \"$RAW\"", 1),
    ("\"$1\" \"$RAW\" > \"$2\" 2>&1", 1),
    ("churn_pass1_resp.json churn_pass2_resp.json", 2),
    # CELL F (the LMC-off native control; the r425 cells D + E retired --
    # every D/E marker must be GONE)
    ("R426_CELLF_BEGIN", 1), ("R426_CELLF_END", 1),
    ("build_cellf_payloads() {", 1), ("cellf_reads() {", 1),
    ("r421_census_F hook_ok=", 1), ("ARC_LMC=0", 16),
    ("R426_F_POSTURE_OK", 1), ("R426_F_SKIN_OK", 1), ("R426_F_P7_OK", 1),
    ("R426_F_BOOT_OK", 1), ("R426_F_IDENTITY_OK", 1), ("R426_F_HOOK_OK", 1),
    ("R426_F_QUIET_OK", 1), ("R426_F_LMCOFF_OK", 1),
    ("R426_F_TRACEBACK_QUIET", 1), ("R426_F_XBOOT", 1), ("R426_F_DET", 1),
    ("R426_F_NATIVE_OK", 1), ("R426_F_NATIVE: FAIL", 3),
    ("R425_CELLD_BEGIN", 0), ("R425_CELLE_BEGIN", 0),
    ("R425_D_POSTURE_OK", 0), ("R425_E_POSTURE_OK", 0),
    ("R425_D_R421WALK_OK", 0), ("R425_E_LMCOFF_OK", 0),
    ("R425_D_NOLOAD_OK", 0), ("R425_E_QUIET_OK", 0),
    ("r421_census_D", 0), ("r421_census_E", 0),
    ("gemma_chat_battery", 0),
    # the mix-arm function definition (r394) sits OUTSIDE the retired span:
    # carried; the three residual "gemma" bytes are the HEAD_A retirement
    # note + the skin-law FAIL echo + NEXT_GREEN's gemma-leg name
    ("churn_cell_mixed", 1),
    ("cellD_record", 0), ("cellE_record", 0),
    # the hardened W14 trap grep (the r425 outage classes join the trap)
    ("ENGINE_SETTLE|BOOT_STALL|GPU_MEM_BEFORE_BOOT|KERNEL_EVENTS|ATTEMPT", 1),
    # the verdict terms (the leg's one-line verdict carries the new gates)
    ("_bat_${BATV_CLS:-NA}_chunk_${CP_CLS:-NA}_cload_${CL_CLS:-NA}_cellf_${CELLF_V:-NA}", 2),
    ("_idv_${IDV_CLS:-NA}_seat_instance_", 2),
    # the boot-death cleanup + the two cell teardowns + every FAIL gate's
    # increment (one row for the gate-count itself -- a new gate shifts it)
    ("docker rm -f $CNAME", 3), ("GATE_FAIL=$((GATE_FAIL+1))", 75),
    # the prior-image ancestry mentions, PINNED (carried provenance: the sha
    # rows + their grep/mismatch echoes + the lineage comments + the r420
    # proof filename) -- a NEW stale mention shifts the pin = the census
    # fails. IDENTICAL to the r425 pins: the D/E retirement removed none
    # (STALE_RE lists every line; R420_PROBEPROOF_OK = the preflight grep +
    # its REFUSED echo; 512 = the carried cap/timeout bytes)
    ("p74s", 12), ("p74r", 6), ("p74q", 6), ("p74p", 5),
    ("R420_PROBEPROOF_OK", 2), ("512", 5), ("gemma", 3),
)

SHIP_CENSUS = (
    ("R425_", 0), ("r425_lmc_cells_p74t.sh", 0), ("p77_r425_lmc_cells", 0),
    ("tools/ar/r425_ship_cells.sh", 0),
    ("R426_ORACLE_VERDICT", 2),
    # the runner name: the bullet + the header launch + the body five
    # (RUNNER= / the scp / the md5 poll / the mismatch echo / the launch echo)
    ("r426_oracle_stab_p74t.sh", 7),
    ("p77_r426_oracle_stab", 3), ("tools/ar/r426_ship_oracle.sh", 2),
    ("R426_", 25), ("RUNNER_MD5=", 1), ("set -euo pipefail", 1),
    ("an r426 runner process is live", 1),
    # the carried proof bullets (the r425 ship header rides VERBATIM)
    ("R424_RTPROOF_OK", 1), ("R420_PROBEPROOF_OK", 1),
    ("r424_rt_probe_det.py", 5), ("r424_rtproof.py", 5),
    ("p74s", 5),
)

# the prior-image ancestry mentions are PINNED in the census (the p74s/
# p74r/p74q/p74p rows: carried provenance, never an active seat); STALE_RE
# is the REPORT naming each line for the judgment, and r424/r423 prose is
# REPORTED then pinned (r425 citations are this leg's own provenance).
STALE_RE = re.compile(r"(?m)^.*(?:\bp74s\b|\bp74r\b|\bp74q\b|\bp74p\b).*$")
OLD_RE = re.compile(r"(?m)^.*(?:\br424\b|\br423\b).*$")

# the plain-text r426 blocks that reach the runner WITHOUT the J() join (the
# J'd text constants self-register at import; the derive()-time J calls
# register WARM_FNS + the filled chunk/bat fns + CELLF_FNS + the filled
# cellf block + the filled chunk reader) -- plus_law must still see every
# replacement block this leg splices:
RAW_EXTRA = (gs.text.STALE_GUARD, gs.text.BATTERY_BLOCK,
            gs.text.HEAD_A, gs.text.HEAD_B)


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
    strays = base.plus_law(runner, out["carried"],
                           [(None, b) for b in list(prev.RAW) + list(RAW_EXTRA)])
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
        print("R426_MEASURE_DONE problems=" + str(len(prev.PROBLEMS)))
        return 0
    if prev.PROBLEMS:
        print("\n".join(report))
        raise SystemExit(f"{base.FAIL}: {len(prev.PROBLEMS)} anchor problems (the report above)")
    runner, ship = out["runner"], out["ship"]
    tools = [("r426_oracle_stab_p74t.sh", runner), ("r426_ship_oracle.sh", ship)]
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
    print("R426_EMIT_OK md5 runner=" + out["md5"]
          + " ship=" + hashlib.md5(ship.encode("utf-8")).hexdigest())
    print(base.OK + " (the oracle-stability runner + the ship tool + both derivation diffs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
