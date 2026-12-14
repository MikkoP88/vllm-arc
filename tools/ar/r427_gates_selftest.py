#!/usr/bin/env python3
"""r427_gates_selftest.py -- every r427 gate block over SYNTHETIC corpora,
executed from the EMITTED runner bytes (THE AS-RUN IDENTITY LAW: each
reader and gate block is EXTRACTED from tools/ar/r427_degrate_mxrt_p74t.sh
-- the bytes the ship moves -- never re-read from the authoring set; each
extraction is then asserted byte-equal to its authoring constant, so the
derived file, the authoring set and this test all agree).

  ARM A  the five extractions (the mx census heredoc, the mx gate block,
         the oracle v2 heredoc == the tracked r427_oracle_v2.py, vfield,
         the battery_cell gate wrapper)
  ARM B  THE MX CENSUS over three synthetic corpora -- HEALTHY / BROKEN /
         UNREADABLE -- the mx_gate line exact against a hand-derived want
  ARM C  THE MX GATE BLOCK (the exact emitted bytes) under REAL bash over
         the same three censuses: the OK/FAIL sets + GATE_FAIL + MX_END
  ARM D  THE ORACLE v2 (the extracted heredoc, host python) over synthetic
         batteries: UNREADABLE / HELD-KNOWN / ISOLATION-CONVICTED /
         SIGNATURE-BROKEN -- each rc + class + its own term (the
         real-bank arms live in r427_bank_defs.py)
  ARM E  THE BATTERY GATE WRAPPER (the exact emitted bytes of
         battery_cell's census tail) under REAL bash, fed ARM D's OWN
         oracle output: the R427_BAT_* markers + GATE_FAIL per class

No engine, no GPU, no network: a pre-rig record, printed as
R427_GATES_SELFTEST_OK. Run from any cwd (every path is HERE-relative).
"""
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import r424_make_runner as base  # noqa: E402
import r427_shell_blocks as sb  # noqa: E402

RUNNER = HERE / "r427_degrate_mxrt_p74t.sh"
ORACLE_V2 = HERE / "r427_overlays" / "r427_oracle_v2.py"

TAGS = (["P1", "P2"] + ["L{}".format(n) for n in range(1, 11)] + ["N{}".format(n) for n in range(1, 11)]
        + ["LS{}".format(n) for n in range(1, 7)] + ["NS{}".format(n) for n in range(1, 7)]
        + ["R{}L".format(n) for n in range(1, 5)] + ["R{}N".format(n) for n in range(1, 5)])
LOADED = {"P2"} | {"L{}".format(n) for n in range(1, 11)} | {"LS{}".format(n) for n in range(1, 7)} \
    | {"R{}L".format(n) for n in range(1, 5)}
GATES = ("MXWRAP", "MXARM", "MXLOAD", "MXPOS", "MXP1", "MXNAT", "MXVAC", "MXWINDOWS")

# ---- the synthetic mx registry corpus ----
SERVE = ("[mxwrap] deferred adapter=initializing pid=1\n"
         "[mxwrap] installed methods=4 seats=QSAIdxPageConnector:2,MambaPageConnector:2 deferred=1 pid=1\n"
         "[mxwrap] installed methods=4 seats=QSAIdxPageConnector:2,MambaPageConnector:2 deferred=1 pid=2\n")
LD_IDX = ("[r427mx] load tier=idx li=0 start=0 bytes=64 hit=1 miss=0 zero=0 zhit=0 pos=1 "
          "p1n=0 src_si=1 src_start=0 nstarts=2 pid=1\n")
LD_MAM = ("[r427mx] load tier=mam li=0 start=1152 bytes=64 hit=1 miss=0 zero=1 zhit=1 pos=1 "
          "p1n=0 src_si=0 src_start=1152 nstarts=1 pid=1\n")


def put(d, tag, body):
    with open(os.path.join(d, "win", tag + ".log"), "wb") as fh:
        fh.write(body.encode())


def healthy(d):
    # P1: armed stores; P2: loads all armed + pos; L*: loads hit pos (p1n mixed);
    # natives: stores only
    put(d, "P1", "[r427mx] store tier=idx si=0 start=0 bytes=64 zero=0 p1=1 pid=1\n"
                 "[r427mx] store tier=mam si=0 start=1152 bytes=64 zero=0 p1=1 pid=1\n")
    put(d, "P2", "[r427mx] load tier=idx li=0 start=0 bytes=64 hit=1 miss=0 zero=0 zhit=0 pos=1 p1n=1 "
                 "src_si=0 src_start=0 nstarts=1 pid=1\n"
                 "[r427mx] load tier=mam li=0 start=1152 bytes=64 hit=1 miss=0 zero=0 zhit=0 pos=1 p1n=1 "
                 "src_si=0 src_start=1152 nstarts=1 pid=1\n"
                 "[r427mx] store tier=idx si=1 start=13824 bytes=64 zero=0 p1=0 pid=1\n")
    for tag in TAGS:
        if tag in ("P1", "P2"):
            continue
        if tag in LOADED:
            # a later loaded pass: the whole-page re-store carried unarmed, identity still true
            put(d, tag, LD_IDX + LD_MAM)
        else:
            put(d, tag, "[r427mx] store tier=idx si=2 start=0 bytes=64 zero=0 p1=0 pid=1\n")
    return SERVE


def broken(d):
    # a wrong-start hit + a foreign object (miss) + a native load + an empty
    # loaded window + a wrap SEAT-MISSING + a capture failure
    servelog = healthy(d)
    with open(os.path.join(d, "win", "L1.log"), "ab") as fh:
        fh.write(b"[r427mx] load tier=idx li=1 start=8064 bytes=64 hit=1 miss=0 zero=0 zhit=0 pos=0 "
                 b"p1n=0 src_si=1 src_start=0 nstarts=1 pid=1\n")
        fh.write(b"[r427mx] load tier=idx li=2 start=4608 bytes=64 hit=0 miss=1 zero=0 zhit=0 pos=0 "
                 b"p1n=0 src_si=-1 src_start=-1 nstarts=0 pid=1\n")
    put(d, "N1", "[r427mx] load tier=idx li=0 start=0 bytes=64 hit=1 miss=0 zero=0 zhit=0 pos=1 p1n=0 "
                 "src_si=1 src_start=0 nstarts=1 pid=1\n")
    put(d, "LS1", "nothing here\n")
    return servelog + ("[mxwrap] SEAT-MISSING methods=2 seats=x deferred=0 pid=3\n"
                       "[r427mx] RT-FAIL tier=idx m=to_gpu boom pid=1\n")


def unreadable(d):
    # every loaded window's loads carry NO start -> the position term cannot
    # read a single match; one window file absent
    servelog = healthy(d)
    for tag in sorted(LOADED):
        p = os.path.join(d, "win", tag + ".log")
        with open(p, "rb") as fh:
            body = fh.read()
        for a in (b"start=0 ", b"start=1152 "):
            body = body.replace(a, b"start=-1 ")
        body = body.replace(b"pos=1 ", b"pos=0 ")
        with open(p, "wb") as fh:
            fh.write(body)
    os.remove(os.path.join(d, "win", "R4L.log"))
    return servelog


CASES = (("healthy", healthy), ("broken", broken), ("unreadable", unreadable))

# the hand-derived populations: P2 + 20 later loaded windows (10 L + 6 LS + 4 R*L)
TAIL = [("a_idx", 1), ("a_mam", 1), ("p1_stores", 2), ("p1_armed", 2), ("p1_idx", 1), ("p1_mam", 1),
        ("p2_loads", 2), ("p2_p1n", 2)]
WANT = {
    "healthy": [("lw", 21), ("lwin0", 0), ("lloads", 42), ("lhit", 42), ("lmiss", 0), ("lposk", 22),
                ("lposm", 0), ("lposunk", 0), ("lp1n", 2), ("nloads", 0), ("idx_hit", 21),
                ("idx_zhit", 0), ("mam_hit", 21), ("mam_zhit", 20)] + TAIL
    + [("wrap", 2), ("wfail", 0), ("rtfail", 0), ("missing", 0)],
    # idx_hit totals EVERY window (loaded + native): 21 - 1 (the emptied LS1)
    # + 1 (L1's wrong-start hit) + 1 (N1's native-window load) = 22
    "broken": [("lw", 21), ("lwin0", 1), ("lloads", 42), ("lhit", 41), ("lmiss", 1), ("lposk", 21),
               ("lposm", 1), ("lposunk", 0), ("lp1n", 2), ("nloads", 1), ("idx_hit", 22),
               ("idx_zhit", 0), ("mam_hit", 20), ("mam_zhit", 19)] + TAIL
    + [("wrap", 2), ("wfail", 1), ("rtfail", 1), ("missing", 0)],
    # an absent window reads as the empty population it represents: lwin0 +1
    "unreadable": [("lw", 21), ("lwin0", 1), ("lloads", 40), ("lhit", 40), ("lmiss", 0), ("lposk", 0),
                   ("lposm", 0), ("lposunk", 21), ("lp1n", 2), ("nloads", 0), ("idx_hit", 20),
                   ("idx_zhit", 0), ("mam_hit", 20), ("mam_zhit", 19)] + TAIL
    + [("wrap", 2), ("wfail", 0), ("rtfail", 0), ("missing", 1)],
}
# (the OK set, the FAIL set, GATE_FAIL) -- every defect visible in its own term
GATE_WANT = {
    "healthy": (list(GATES), [], 0),
    "broken": (["MXARM", "MXP1", "MXVAC", "MXWINDOWS"], ["MXWRAP", "MXLOAD", "MXPOS", "MXNAT"], 4),
    "unreadable": (["MXWRAP", "MXARM", "MXP1", "MXNAT", "MXVAC"], ["MXLOAD", "MXPOS", "MXWINDOWS"], 3),
}
# (label, battery kwargs [None = the empty battery], the contract class, rc,
#  a term the verdict line must carry)
ORACLE_WANT = (
    ("UNREADABLE", None, "UNREADABLE", 1, ("parsed_n", "0")),
    ("HELD-KNOWN", {}, "HELD-KNOWN", 0, ("maj_l", "1400")),
    ("ISOLATION-CONVICTED", {"degenerate_iso": True}, "ISOLATION-CONVICTED", 1, ("iso_l_deg", "4")),
    ("SIGNATURE-BROKEN", {"bad_sig": True}, "SIGNATURE-BROKEN", 1, ("sigbad", "N1")),
)
# the wrapper's six markers: (CONTRACT_OK, CONTRACT: FAIL, SIGNATURE OK, SIGNATURE: FAIL,
# NONVACUOUS full, NONVACUOUS: FAIL) + GATE_FAIL
WRAP_WANT = {
    "HELD-KNOWN": ((True, False, True, False, True, False), 0),
    "ISOLATION-CONVICTED": ((False, True, True, False, True, False), 1),
    "SIGNATURE-BROKEN": ((False, True, False, True, True, False), 2),
    "UNREADABLE": ((False, True, True, False, False, True), 2),
}


def heredoc(text, fn_head):
    """The body of the <<'PYEOF' heredoc inside the function whose head line
    starts with fn_head (the terminator excluded) -- an extraction, never a
    re-type."""
    lines = text.split("\n")
    starts = [i for i, ln in enumerate(lines) if ln.startswith(fn_head)]
    assert len(starts) == 1, (fn_head, len(starts))
    i = starts[0]
    while not lines[i].endswith("<<'PYEOF'"):
        i += 1
        assert i < len(lines), fn_head
    j = i + 1
    while lines[j] != "PYEOF":
        j += 1
    return "\n".join(lines[i + 1:j]) + "\n"


def span(text, start_prefix, end_prefix):
    """The whole-line span from the unique start line through the first
    later line that starts with end_prefix (both inclusive)."""
    lines = text.split("\n")
    starts = [i for i, ln in enumerate(lines) if ln.startswith(start_prefix)]
    assert len(starts) == 1, (start_prefix, len(starts))
    i = starts[0]
    j = i + 1
    while not lines[j].startswith(end_prefix):
        j += 1
    return "\n".join(lines[i:j + 1]) + "\n"


def posix(t):
    # C:\\Users\\... -> /c/Users/... (MSYS bash resolves it; a Windows path in $D would not)
    return "/{}/{}".format(t[0].lower(), t[3:].replace("\\", "/")) if t[1:2] == ":" else t


def bash(script):
    """The script rides STDIN (the MSYS-argv law: a path argv element gets
    mangled; stdin never) through the ABSOLUTE bash of the parse gate."""
    exe = base._bash_exe()
    chk = subprocess.run([exe, "--norc", "-n"], input=script.encode("utf-8"), capture_output=True,
                         timeout=120)
    assert chk.returncode == 0, chk.stderr.decode("utf-8", "replace")
    p = subprocess.run([exe, "--norc"], input=script.encode("utf-8"), capture_output=True, timeout=120)
    txt = p.stdout.decode("utf-8", "replace")
    assert p.returncode == 0, txt[-600:] + p.stderr.decode("utf-8", "replace")[-400:]
    return txt, exe


def gate_fail(txt):
    m = re.search(r"SELFTEST_GATE_FAIL=(\d+)", txt)
    assert m, txt[-300:]
    return int(m.group(1))


def run_census(reader, case):
    """The EXTRACTED mx census over one synthetic corpus -- the reader's own
    argv contract (the window dir, the captured serve log)."""
    with tempfile.TemporaryDirectory(prefix="r427mx_") as d:
        os.mkdir(os.path.join(d, "win"))
        servelog = case(d)
        serve = os.path.join(d, "serve.log")
        with open(serve, "wb") as fh:
            fh.write(servelog.encode())
        out = io.StringIO()
        old = sys.argv
        sys.argv = ["-", os.path.join(d, "win"), serve]
        try:
            with contextlib.redirect_stdout(out):
                # the as-run law: the EXTRACTED bytes are the bytes executed
                exec(compile(reader, "MX_PY", "exec"), {"__name__": "mx"})
        finally:
            sys.argv = old
    return out.getvalue()


def run_mx_gates(vfield, gate_block, census_text):
    with tempfile.TemporaryDirectory(prefix="r427mxb_") as t:
        tp = posix(t)
        with open(os.path.join(t, "gate.txt"), "w", newline="\n") as fh:
            fh.write(census_text)
        script = ("#!/bin/bash\n" + vfield + "\nmx_census_all() { cat \"$GATE\"; }\nGATE_FAIL=0\n"
                  + "D=" + tp + "\nGATE=" + tp + "/gate.txt\n: > \"$D/markers.txt\"\n" + gate_block
                  + "\necho SELFTEST_GATE_FAIL=$GATE_FAIL\n")
        txt, exe = bash(script)
    ok = [g for g in GATES if ("R427_C_{}_OK".format(g)) in txt]
    bad = [g for g in GATES if ("R427_C_{}: FAIL".format(g)) in txt]
    end = [ln for ln in txt.split("\n") if ln.startswith("R427_MX_END ")]
    assert len(end) == 1 and "loaded_win_" in end[0] and "wrap_" in end[0], end
    return ok, bad, gate_fail(txt), txt, exe


def battery(tmp, degenerate_iso=False, bad_sig=False):
    """A synthetic v2 battery: 21 natives + 21 loaded, every record a
    coherent completion stating the known answer, the census signature true
    to each class (the manifest in the runner's own four-column form)."""
    rec_dir = Path(tmp, "rec")
    rec_dir.mkdir()
    good = "The manifest lists every entry in order and the final count is 1400."
    bad = "2" + "0" * 400  # the r423 uniform-repetition class
    man = []
    for tag in TAGS:
        text = bad if (degenerate_iso and tag in ("R1L", "R2L", "R3L", "R4L")) else good
        p = rec_dir / (tag + ".json")
        p.write_text(json.dumps({"choices": [{"text": text, "finish_reason": "stop"}],
                                 "usage": {"completion_tokens": 40, "prompt_tokens": 14931}}),
                     encoding="utf-8", newline="\n")
        cls = "ld" if tag in LOADED else "nat"
        if tag[0] == "R":
            mode = "iso"
        elif tag.startswith(("LS", "NS")):
            mode = "sampled"
        else:
            mode = "greedy"
        man.append("\t".join([tag, cls, mode, str(p)]))
    cen = []
    for row in man:
        tag, cls = row.split("\t")[:2]
        if cls == "nat":
            cen.append("chunk_census {} loads={} fm3=0 loadbad=0 stored=20 fm2=20".format(
                tag, 1 if (bad_sig and tag == "N1") else 0))
        else:
            cen.append("chunk_census {} loads=2 fm3=2 loadbad=0 stored=5 fm2=5".format(tag))
    cen_p = Path(tmp, "census.txt")
    man_p = Path(tmp, "manifest.txt")
    cen_p.write_text("\n".join(cen) + "\n", encoding="utf-8", newline="\n")
    man_p.write_text("\n".join(man) + "\n", encoding="utf-8", newline="\n")
    return cen_p, man_p


def run_oracle(oracle_path, cen, man):
    p = subprocess.run([sys.executable, str(oracle_path), "C", str(cen), str(man)],
                       capture_output=True, text=True, timeout=120, encoding="utf-8")
    v = [ln for ln in (p.stdout + p.stderr).split("\n") if ln.startswith("battery_verdict ")]
    assert len(v) == 1, (p.stdout[-400:], p.stderr[-400:])
    return p.returncode, v[0], p.stdout


def field(line, key):
    m = re.search(r"(?:^| )" + re.escape(key) + r"=(\S+)", line)
    return m.group(1) if m else None


def run_wrapper(vfield, wrap, oracle_out):
    """battery_cell's census tail (the exact emitted bytes) over the oracle's
    OWN output from ARM D -- the wrapper reads the real verdict line."""
    with tempfile.TemporaryDirectory(prefix="r427batw_") as t:
        tp = posix(t)
        os.mkdir(os.path.join(t, "bat"))
        with open(os.path.join(t, "bat", "oracle.txt"), "w", newline="\n") as fh:
            fh.write(oracle_out)
        script = ("#!/bin/bash\n" + vfield + "\nGATE_FAIL=0\nrc=0\nD=" + tp
                  + "\n: > \"$D/markers.txt\"\n" + wrap.rstrip("\n")
                  + "\necho SELFTEST_GATE_FAIL=$GATE_FAIL\n")
        txt, _exe = bash(script)
    got = ("R427_BAT_CONTRACT_OK" in txt, "R427_BAT_CONTRACT: FAIL" in txt,
           "R427_BAT_SIGNATURE OK" in txt, "R427_BAT_SIGNATURE: FAIL" in txt,
           "R427_BAT_NONVACUOUS parsed_n=21 parsed_l=21" in txt, "R427_BAT_NONVACUOUS: FAIL" in txt)
    return got, gate_fail(txt), txt


def main():
    assert len(TAGS) == 42 and len(LOADED) == 21, (len(TAGS), len(LOADED))
    runner = RUNNER.read_bytes().decode("utf-8")
    assert "\r" not in runner, "a CR byte in the emitted runner"
    print("ARM A: the extractions from {} (md5 {})".format(RUNNER.name, base._md5_file(RUNNER)))
    # ---- ARM A: the as-run identity
    # the heredoc bodies carry ONE blank line before the terminator (the
    # authoring constants end in a newline; the token seat adds its own)
    mx_py = heredoc(runner, "mx_census_all() {")
    assert mx_py == sb.MX_PY + "\n", "the embedded mx census reader != the authoring constant"
    print("  A1 mx census heredoc   lines={} == r427_shell_blocks.MX_PY + the blank terminator line"
          .format(mx_py.count("\n")))
    mx_main = span(runner, "# ==================== THE MX CENSUS (r427", 'echo "R427_MX_END ')
    assert mx_main == base.U(sb.MX_MAIN)[1:], "the embedded mx gate block != the authoring constant"
    assert not re.search(r"^[ \t]+\+", mx_main, re.M), "a stray + continuation survived the join"
    for g in GATES:
        assert mx_main.count("R427_C_{}_OK".format(g)) == 1, g
        assert mx_main.count("R427_C_{}: FAIL".format(g)) == 1, g
    assert mx_main.count("GATE_FAIL=$((GATE_FAIL+1))") == len(GATES), "every gate owns one GATE_FAIL arm"
    assert mx_main.count("R427_MX_END") == 1
    print("  A2 mx gate block       lines={} == the joined r427_shell_blocks.MX_MAIN; {} gates x (OK + FAIL)"
          .format(mx_main.count("\n"), len(GATES)))
    oracle = heredoc(runner, "oracle_read() {")
    assert oracle == ORACLE_V2.read_bytes().decode("utf-8") + "\n", \
        "the embedded oracle v2 != the tracked r427_oracle_v2.py"
    oracle = oracle[:-1]  # the tracked bytes: what ARM D executes and what the bank pins
    print("  A3 oracle v2 heredoc   lines={} == the tracked r427_oracle_v2.py + the blank terminator line"
          .format(oracle.count("\n") + 1))
    vf = span(runner, "vfield() {", "}")
    assert vf.count("\n") == 3 and vf.endswith("}\n"), vf
    print("  A4 vfield              the 3-line term reader extracted")
    wrap = span(runner, '  v=$(grep -m1 "^battery_verdict ', "}")
    assert wrap.endswith("  esac\n}\n"), wrap[-80:]
    wrap = wrap[:-2]  # the function's own closing brace is not the tail's
    for term, n in (("R427_BAT_NONVACUOUS", 2), ("R427_BAT_SIGNATURE", 2), ("R427_BAT_ISO", 1),
                    ("R427_BAT_RATE", 1), ("R427_BAT_NATIVE_DET", 1), ("R427_BAT_LOADED_DET", 1),
                    ("R427_BAT_CONTRACT_OK", 1), ("R427_BAT_CONTRACT: FAIL", 1)):
        assert wrap.count(term) == n, (term, wrap.count(term))
    assert wrap.count("GATE_FAIL=$((GATE_FAIL+1))") == 3, "NONVACUOUS + SIGNATURE + CONTRACT arms"
    print("  A5 battery gate wrapper lines={} == battery_cell's census tail; 3 GATE_FAIL arms".format(
        wrap.count("\n")))

    # ---- ARM B: the census (the EXTRACTED reader, host python)
    census = {}
    for name, case in CASES:
        census[name] = run_census(mx_py, case)
        gate = [ln for ln in census[name].split("\n") if ln.startswith("mx_gate ")]
        assert len(gate) == 1, census[name][-300:]
        w = "mx_gate " + " ".join("{}={}".format(k, v) for k, v in WANT[name])
        print("  B {} {}".format(name, gate[0]))
        assert gate[0] == w, "\nGOT  " + gate[0] + "\nWANT " + w
    print("ARM B: R427_MXCENSUS_SELFTEST_OK arms={} (healthy / broken / unreadable, every term exact)"
          .format(len(CASES)))

    # ---- ARM C: the gate block under real bash
    exe = ""
    for name, _case in CASES:
        ok, bad, n, txt, exe = run_mx_gates(vf, mx_main.rstrip("\n"), census[name])
        w_ok, w_bad, w_n = GATE_WANT[name]
        assert (ok, bad, n) == (w_ok, w_bad, w_n), (name, ok, bad, n)
        print("  C {} ok={} bad={} gate_fail={}".format(name, ",".join(ok) or "-", ",".join(bad) or "-", n))
        if name == "broken":
            assert "miss=1" in txt and "empty=1" in txt and "posm=1" in txt, "each defect named"
        if name == "unreadable":
            assert "UNREADABLE on this leg" in txt, "posk=0 must read UNREADABLE, never a green"
    print("ARM C: R427_MXMAIN_SELFTEST_OK arms={} gates={} under {}".format(len(CASES), len(GATES), exe))

    # ---- ARM D + ARM E: the oracle v2 (the EXTRACTED heredoc, host python) and the
    # battery gate wrapper over its own output
    with tempfile.TemporaryDirectory(prefix="r427orc_") as tmp:
        op = Path(tmp, "oracle_v2.py")
        op.write_text(oracle, encoding="utf-8", newline="\n")
        empty_c = Path(tmp, "empty_census.txt")
        empty_m = Path(tmp, "empty_manifest.txt")
        empty_c.write_text("", encoding="utf-8", newline="\n")
        empty_m.write_text("", encoding="utf-8", newline="\n")
        for label, kw, want_cls, want_rc, term in ORACLE_WANT:
            if kw is None:
                rc, v, out = run_oracle(op, empty_c, empty_m)
            else:
                with tempfile.TemporaryDirectory(prefix="r427bat_") as b:
                    cen, man = battery(b, **kw)
                    rc, v, out = run_oracle(op, cen, man)
            assert (rc, field(v, "contract")) == (want_rc, want_cls), (rc, v[:200])
            assert field(v, term[0]) == term[1], (label, v[:240])
            print("  D {} rc={} ({}={})".format(label, rc, term[0], term[1]))
            got, n, txt = run_wrapper(vf, wrap, out)
            assert (got, n) == WRAP_WANT[want_cls], (label, got, n, txt[-400:])
            if want_cls == "ISOLATION-CONVICTED":
                # the self-test's own catch: the first emitted form read
                # iso_l=4/4 (the population over ITSELF -- a vacuous term)
                assert "R427_BAT_ISO loaded=4/4 degenerate native=0/4 degenerate" in txt, txt[-400:]
            if want_cls == "SIGNATURE-BROKEN":
                assert "R427_BAT_SIGNATURE: FAIL (sigbad=N1" in txt, txt[-400:]
            print("  E {} wrapper gate_fail={} (contract {} / signature {} / nonvacuous {})".format(
                label, n, "OK" if got[0] else "FAIL", "OK" if got[2] else "FAIL",
                "full" if got[4] else "FAIL"))
    print("ARM D+E: R427_BATORACLE_SELFTEST_OK arms={} (the oracle classes x the wrapper's own markers)"
          .format(len(ORACLE_WANT)))
    print("R427_GATES_SELFTEST_OK A5 B3 C3 D4 E4 (runner md5 " + base._md5_file(RUNNER)
          + ", oracle v2 md5 " + base._md5_file(ORACLE_V2) + ")")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
