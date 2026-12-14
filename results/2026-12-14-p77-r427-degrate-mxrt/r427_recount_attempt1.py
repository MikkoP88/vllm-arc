# r427_recount_attempt1.py -- THE ATTEMPT-1 RECORD: the launch-chain RED
# (the wrong-engine conviction), its pins, and its bytes under the
# generator's own quote law.
#   THE RECORD: attempt 1 launched 05:55:19Z with every preflight GREEN;
#     the probe boot answered on port 8000 with an engine that was NOT
#     this leg's -- the R427_C_IDENTITY gate fired at 05:57:09Z (the gate
#     did its job: the wrong model never convicted the lane). The leg's
#     own serve never bound the port (the quote-swallow defect made the
#     serve script run BARE at its defaults), so the incumbent kept
#     serving and every substantive gate honestly FAILED vacuous over
#     the wrong engine; the runner was Terminated mid-battery and the
#     EXIT trap found W14 ALREADY HEALTHY (the leg never stopped it --
#     NO outage, no verdict line). The fix (commit cbe18e32) is the
#     quote-law form: the attempt-1 'SP= proof-command seat carried 7
#     quotes (odd -- the segment re-opened and swallowed the host lines
#     through the next apostrophe: the OK echo, the W14 stop, the
#     STOPPED echo), the emitted form carries 6. bash -n is BLIND to the
#     class (the total quoting balances later in the file).
#   THE CONVICTION RE-RUN: the tracked selftest's OWN quote_read (the
#     generator's own quote_law in its lenient mode, IMPORTED from
#     tools/ar -- never retyped) over the banked as-run bytes: exactly 1
#     violation on the attempt-1 body, 0 on the current (re-leg) bytes;
#     the 7-vs-6 quote count read off both bodies' own 'SP= seats.
import re
import sys

# the attempt-1 ship tool's md5 (the pre-fix ship, banked with the leg)
ATT1_SHIP_MD5 = "53f2c8634e06d4b11361529af9510e0e"
# the 20 honest FAIL arms of the cascade (every substantive gate, vacuous
# over the wrong engine; the identity gate first)
FAIL_ARMS = ("C_IDENTITY", "A_P1WINDOW", "A_CHURNSTORE", "A_CHURNLOAD", "A_CHUNKLOAD",
             "C_FMWRAP", "C_R421HOOK", "C_R421WALK", "C_FM2", "C_FM3", "C_FMREG",
             "C_RTCOUNT", "C_RTMISS", "C_RTLINE", "C_MTPACC", "C_KVFMT_PRESENT",
             "C_FORM_PRESENT", "C_XFER_PRESENT", "C_EXTHR", "C_TRACEBACK")
PREFLIGHTS = ("R427_MANIFEST_OK", "R427_SERVESCRIPT_OK", "R427_NLAYERS_OK", "R427_MTPCFG_OK",
              "R427_FACOUNT_OK", "R427_PLESTORE_OK", "R427_OVERLAY_OK", "R427_R416CONTROL_OK",
              "R420_PROBEPROOF_OK", "R427_PROBEPROOF_OK", "R424_RTPROOF_OK", "R427_MXPROOF_OK")


def run(H):
    A1, raw, rd, check = H["A1"], H["raw"], H["rd"], H["check"]
    print("  -- the attempt-1 record: the launch-chain RED and its conviction")
    att1_run = A1 / "as_run_tools" / "r427_degrate_mxrt_p74t.sh"
    att1_ship = A1 / "as_run_tools" / "r427_ship_degrate.sh"
    a1_body = raw(att1_run)
    # (1) THE PINS: the attempt-1 runner's md5 pinned by the tracked
    # selftest's own ATT1_MD5 constant (extracted, never typed) + the
    # banked as-run bytes; the ship pinned as the banked pre-fix record
    st_path = H["REPO"] / "tools" / "ar" / "r427_gates_selftest.py"
    att1_pin = re.search(r'^ATT1_MD5 = "([0-9a-f]{32})"', rd(st_path), re.M).group(1)
    check(H["md5f"](att1_run) == att1_pin
          and att1_pin == "4a95b2c0f0010140c35df65f350f1f7e"
          and H["md5f"](att1_ship) == ATT1_SHIP_MD5,
          "the attempt-1 as-run pins (the selftest's own ATT1_MD5 + the banked ship)",
          "runner={} ship={}".format(att1_pin[:8], ATT1_SHIP_MD5[:8]))
    # (2) THE CONVICTION RE-RUN: the generator's own quote law (imported
    # through the tracked selftest's quote_read twin) over both bodies
    sys.path.insert(0, str(H["REPO"] / "tools" / "ar"))
    import r427_gates_selftest as st  # noqa: E402  (the tracked tool, imported)
    rep_a1, prob_a1 = st.quote_read(a1_body)
    rep_cur, prob_cur = st.quote_read(raw(H["RUNNER_BANK"]))
    check(len(prob_a1) == 1 and not prob_cur
          and any("7 quotes" in p for p in prob_a1 + rep_a1),
          "the quote law convicts the attempt-1 bytes alone (1 violation vs 0)",
          "attempt-1 {} / current {}".format(len(prob_a1), len(prob_cur)))
    # the 7-vs-6 seat count, read off both bodies' own 'SP= seats
    def seat_quotes(body):
        return [ln.count("'") for ln in body.split("\n") if ln.startswith("  'SP=")]
    check(seat_quotes(a1_body).count(7) == 1 and 7 not in seat_quotes(raw(H["RUNNER_BANK"]))
          and len(seat_quotes(a1_body)) == len(seat_quotes(raw(H["RUNNER_BANK"]))) == 3,
          "the attempt-1 'SP= seat carries the odd 7-quote form; the current carries 6",
          "attempt-1 seats {} / current seats {}".format(seat_quotes(a1_body),
                                                         seat_quotes(raw(H["RUNNER_BANK"]))))
    # (3) THE LEG.LOG STRUCTURE: every preflight GREEN, the boot, the
    # identity gate, the cascade, the kill, the W14 closeout -- and NO
    # verdict line (the leg died pre-verdict)
    lg = raw(A1 / "leg.log").rstrip("\n").split("\n")
    check(lg[0].startswith("R427_LMC_BEGIN 2026-12-14T05:55:19Z image=vllm-arc:v0.30.0-b70-p74t"),
          "the BEGIN line (the launch, 05:55:19Z)", lg[0][:80])
    check(all(any(ln.startswith(p + " ") or ln.startswith(p + "(") or ln.startswith(p + ":")
                  for ln in lg) for p in PREFLIGHTS),
          "all twelve preflights GREEN before the boot", "{} preflights".format(len(PREFLIGHTS)))
    check(any(ln.startswith("R427_C_BOOT_OK ") and "05:57:09Z" in ln for ln in lg)
          and any(ln.startswith("R427_C_IDENTITY: FAIL") for ln in lg),
          "the probe boot OK then the IDENTITY gate FAIL at 05:57:09Z (the wrong engine)")
    fails = {re.match(r"(R427_[A-Z0-9_]+): FAIL", ln).group(1) for ln in lg if ": FAIL" in ln}
    check(fails == {"R427_" + a for a in FAIL_ARMS},
          "the honest cascade: exactly the 20 substantive arms, every one vacuous",
          "fails={}".format(len(fails)))
    check(all(any(ln.startswith("R427_A_" + q) for ln in lg)
              for q in ("LOADVACUITY_OK", "LOADEQ_OK")) and any(
                  ln.startswith("R427_C_R421QUIET_OK") for ln in lg),
          "the honest QUIET gates held through the cascade")
    check(any(ln.startswith("churn_known_answer_1400: native=1 lmc=1") for ln in lg),
          "the known-answer line banked (secondary evidence, never gated)")
    check(any(ln == "Terminated" for ln in lg),
          "the runner Terminated mid-battery (the kill decision, ~06:14Z)")
    check(not any("R427_DEGRATE_VERDICT" in ln for ln in lg),
          "NO verdict line -- the leg died pre-verdict (the attempt-1 shape)")
    check(not any("W14_STOPPED" in ln for ln in lg)
          and any(ln.startswith("W14_ALREADY_HEALTHY 2026-12-14T06:15:03Z") for ln in lg)
          and lg[-1].startswith("W14_RESTORE rc=0 2026-12-14T06:15:03Z"),
          "the leg NEVER stopped the incumbent: the trap found W14 already healthy"
          " (NO outage) and its rc=0 line is the last line", lg[-1][:60])
    # (4) THE EMPTY CAPTURES: the wrong engine never produced the probe's
    # registry lines -- the capture files are the 0-byte record (the arm
    # boundary files still written, 7 B each)
    empt = {"rt_lines.txt": 0, "rt_map.txt": 0, "rt_line_lo.txt": 0, "rt_line_hi.txt": 0,
            "fm_capture_lines.txt": 0, "rt_arm_lo.txt": 7, "rt_arm_hi.txt": 7}
    bad = [n for n, sz in empt.items() if (A1 / n).stat().st_size != sz]
    check(not bad, "the capture files are the empty record (0 B each; the 7 B arm boundaries)",
          "checked={} files".format(len(empt)))
    # (5) RECORD: the shape the re-leg closed (the cbe18e32 fix + the
    # one-line launch-chain law: no blank line inside a backslash
    # continuation, the 'SP= seat even-quoted, the host redirect on the
    # next line)
    print("  {:<44}    {}".format(
        "RECORD: the attempt-1 wrong-engine shape",
        "identity gate fired 05:57:09Z; {} vacuous FAILs; W14 outage NONE; fix cbe18e32".format(len(fails))))
