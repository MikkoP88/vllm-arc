#!/usr/bin/env python3
"""r427_gates_selftest.py -- every r427 gate block over SYNTHETIC corpora,
executed from the EMITTED runner bytes (THE AS-RUN IDENTITY LAW: each
reader and gate block is EXTRACTED from tools/ar/r427_degrate_mxrt_p74t.sh
-- the bytes the ship moves -- never re-read from the authoring set; each
extraction is then asserted byte-equal to its authoring constant, so the
derived file, the authoring set and this test all agree).

  ARM A  the six extractions (the mx census heredoc, the mx gate block,
         the oracle v2 heredoc == the tracked r427_oracle_v2.py, vfield,
         the battery_cell gate wrapper, THE VERIFIED W14 STOP + THE
         IDENTITY HARD STOP == their authoring constants)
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
  ARM F  THE LAUNCH-CHAIN HARDENING (the attempt-1 record: ONE stray quote
         on the mx proof command swallowed the host lines after it -- the
         host never ran its OK echo or `docker stop radiance-test`; the arc
         server died on the port W14 owns and every cell measured W14's
         engine while the leg only COUNTED a failed identity gate;
         bash -n is BLIND to the class): every docker proof block + the two
         hard-stop gates, the EXACT emitted bytes under REAL bash with a
         STUBBED docker (never the host's), each over its own cases --
         F1-F3 the three proof blocks (ONE -c operand, the host OK echo,
         the proof output ON THE HOST + each block's refusal twin), F4-F7
         the verified W14 stop (clean / still running / port held / ss
         absent), F8-F10 the identity hard stop (own / foreign / dead),
         F11 THE RED CONTROL -- the BANKED ATTEMPT-1 RUNNER under the same
         stubs is CONVICTED in the incident's own signature, F12 the
         generator's quote_law (the very reader the emit gates through)
         over both bodies: 1 violation on the attempt-1, 0 on the emitted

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
import r425_make_runner as prev  # noqa: E402  (LENIENT / PROBLEMS: the quote-law twin's lenient mode)
import r427_gen_splice as gs  # noqa: E402  (quote_law: the emit's own quote reader)
import r427_gen_text as gt  # noqa: E402  (the two new blocks' authoring constants)
import r427_shell_blocks as sb  # noqa: E402

RUNNER = HERE / "r427_degrate_mxrt_p74t.sh"
ORACLE_V2 = HERE / "r427_overlays" / "r427_oracle_v2.py"
# the attempt-1 as-run bytes (the launch that measured W14's engine): banked
# beside the leg evidence -- ARM F's red control convicts THESE bytes
ATT1 = (HERE.parents[1] / "results" / "2026-12-14-p77-r427-degrate-mxrt" / "leg" / "attempt1"
        / "as_run_tools" / "r427_degrate_mxrt_p74t.sh")
ATT1_MD5 = "4a95b2c0f0010140c35df65f350f1f7e"
MX_OK = "R427_MXPROOF_OK (the mx registry's offline CPU proof GREEN"
W14_STOP_OK = "R427_W14_STOPPED "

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


def span(text, start_prefix, end_prefix, extra=0):
    """The whole-line span from the unique start line through the first
    later line that starts with end_prefix (both inclusive) + `extra`
    further whole lines (the one-line ``fi`` that closes a gate block)."""
    lines = text.split("\n")
    starts = [i for i, ln in enumerate(lines) if ln.startswith(start_prefix)]
    assert len(starts) == 1, (start_prefix, len(starts))
    i = starts[0]
    j = i + 1
    while not lines[j].startswith(end_prefix):
        j += 1
    return "\n".join(lines[i:j + 1 + extra]) + "\n"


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


# ---- ARM F: the stubbed-docker harness (THE LAUNCH-CHAIN HARDENING) ----
# the stubs SHADOW the host's own docker/curl (a function beats PATH): the
# extracted blocks never reach a real daemon from this test
STUBS = r"""docker() {
  # every call recorded (its argc, then the argv NUL-separated) + the canned
  # proof output a transient would print
  printf '%s\n' "$#" >> "$STUB_NCALLS"
  printf '%s\0' "$@" >> "$STUB_ARGS"
  case "$1" in
    run) printf '%s\n' "STUB line one" "STUB line two" "$STUB_MARKER";;
    ps) if [ "$STUB_W14_UP" = 1 ]; then printf '%s\n' radiance-test vxk-arc3-builder; fi;;
    exec) return "$STUB_EXEC_RC";;
  esac
  return 0
}
ss() { if [ "$STUB_PORT_HELD" = 1 ]; then printf '%s\n' "LISTEN 0 4096 0.0.0.0:8000 0.0.0.0:*"; fi; return 0; }
curl() { if [ "$STUB_OWN" = 1 ]; then printf '%s\n' "qwen4-35b-a3b-fp8"; else printf '%s\n' "qwen3.8-flashnext"; fi; }
"""
VEHICLES = (("x.py", "PROOF"), ("rt.py", "RTPROOF"), ("mx.py", "MXPROOF"), ("ov.py", "OVERLAY_DET"),
            ("r416.py", "R416_DET"), ("r424.py", "R424_DET"))
# (the block's first line, its REFUSED echo, the proof file, the marker the
# block greps, the host OK echo, the -c operand's tail [a switch, its md5
# variable]): each block's OWN forms, read from the emitted bytes
PROOFS = (
    ("F1 x.py -- the r420 vehicle proof", "PMD=$(md5sum \"$PROOF\"",
     '  echo "R427_PROBEPROOF: REFUSED (the offline proof did not reach', "probeproof.txt",
     "R420_PROBEPROOF_OK checks=42 fails=0", "R427_PROBEPROOF_OK (the offline CPU proof GREEN",
     "--r416-md5 ", "R416_DET"),
    ("F2 rt.py -- the rt registry proof", "RTMD=$(md5sum \"$RTPROOF\"",
     '  echo "R427_RTPROOF: REFUSED (the rt proof did not reach', "rtproof.txt",
     "R424_RTPROOF_OK checks=33 fails=0", "R424_RTPROOF_OK (the rt registry's offline CPU proof GREEN",
     "--overlay-md5 ", "OVERLAY_DET"),
    ("F3 mx.py -- the mx registry proof", "MXMD=$(md5sum \"$MXPROOF\"",
     '  echo "R427_MXPROOF: REFUSED (the mx proof did not reach', "mxproof.txt",
     "R427_MXPROOF_OK checks=45 fails=0", MX_OK, "--adapter-md5 ", "KIT_MD5"),
)
MX_MARK = "R427_MXPROOF_OK checks=45 fails=0"
# (label, a script prefix, the stub case, rc, a line the output must carry,
#  the STOPPED line's witness [rc 0 only], the docker call verbs)
W14_CASES = (
    ("F4 W14 stop clean", "", {}, 0, W14_STOP_OK,
     "verified: no radiance-test process, host port 8000 unbound", ["run", "stop", "ps"]),
    ("F5 W14 still running", "", {"STUB_W14_UP": "1"}, 1,
     "R427_W14_STOP: FAIL (radiance-test still running after docker stop", None, ["run", "stop", "ps"]),
    ("F6 host port 8000 held", "", {"STUB_PORT_HELD": "1"}, 1,
     "R427_W14_STOP: FAIL (host port 8000 still has a listener after the W14 stop", None, ["run", "stop", "ps"]),
    ("F7 ss absent", "unset -f ss\n", {}, 1, "R427_W14_STOP: FAIL (ss absent", None, ["run", "stop", "ps"]),
)
ID_FAIL = "R427_C_IDENTITY: FAIL (the responder on host port 8000 is NOT this leg's"
ID_OK = ("R427_C_IDENTITY_OK (the responder on host port 8000 is arc-p74t's own live EngineCore at the "
         "identity qwen4-35b-a3b-fp8)")
ID_PROBE = [["exec", "arc-p74t", "pgrep", "-f", "EngineCore"]]
# (label, the stub case, rc, a line the output must carry, the docker calls)
ID_CASES = (
    ("F8 identity: this leg's own live EngineCore", {"STUB_OWN": "1"}, 0, ID_OK, ID_PROBE),
    ("F9 identity foreign -- the attempt-1 shape (W14 answers)", {}, 1, ID_FAIL, []),
    ("F10 identity this leg's, the engine dead", {"STUB_OWN": "1", "STUB_EXEC_RC": "1"}, 1, ID_FAIL, ID_PROBE),
)


def proof_vars(t):
    """The three proof blocks' own variables over REAL temp files with their
    REAL md5s (a block's md5 gate must pass for its docker command to be
    reached): the prelude + the md5 dict."""
    d = posix(t)
    md5 = {}
    for name, var in VEHICLES:
        with open(os.path.join(t, name), "wb") as fh:
            fh.write(("stub " + name + "\n").encode())
        md5[var] = base._md5_file(Path(t, name))
    os.mkdir(os.path.join(t, "leg"))
    md5["KIT_MD5"] = "49f4d10b7920539151493044fbaab328"  # the installed kit adapter's pin (a literal)
    pre = "".join("{}={}/{}\n{}_MD5={}\n".format(var, d, name, var, md5[var]) for name, var in VEHICLES)
    pre += "R={}\nD={}/leg\nIMG=vllm-arc:v0.30.0-b70-p74t\nKIT_MD5={}\n".format(d, d, md5["KIT_MD5"])
    return pre, md5


def stub_run(t, script, marker, **case):
    """The script (a variable prelude + an EXTRACTED block) under REAL bash
    with docker/ss/curl STUBBED and the STUB_* case variables set -- NO rc
    assertion (the hard stops must be able to return 1). Returns the rc, the
    output and the recorded docker calls, each its own argv."""
    calls_p, args_p = os.path.join(t, "ncalls.txt"), os.path.join(t, "args.bin")
    for p in (calls_p, args_p):
        with open(p, "wb") as fh:
            fh.write(b"")
    varz = {"STUB_NCALLS": posix(calls_p), "STUB_ARGS": posix(args_p), "STUB_MARKER": marker,
            "STUB_W14_UP": "0", "STUB_PORT_HELD": "0", "STUB_EXEC_RC": "0", "STUB_OWN": "0"}
    varz.update(case)
    pre = ("#!/bin/bash\n" + STUBS
           + "".join("{}='{}'\n".format(k, v) for k, v in varz.items()) + "set -uo pipefail\n")
    p = subprocess.run([base._bash_exe(), "--norc"],
                       input=(pre + script + "\necho SELFTEST_RC=0\n").encode("utf-8"),
                       capture_output=True, timeout=120)
    txt = p.stdout.decode("utf-8", "replace") + p.stderr.decode("utf-8", "replace")
    with open(calls_p, "rb") as fh:
        counts = [int(x) for x in fh.read().split()]
    with open(args_p, "rb") as fh:
        flat = fh.read().split(b"\0")
    calls, k = [], 0
    for n in counts:
        calls.append([a.decode("utf-8", "replace") for a in flat[k:k + n]])
        k += n
    return p.returncode, txt, calls


def quote_read(text):
    """The generator's OWN quote reader (the function the emit gates through)
    over a runner body in its lenient mode: its report lines + PROBLEMS."""
    prev.PROBLEMS.clear()
    prev.LENIENT = True
    rep = []
    gs.quote_law(text[text.index("set -uo pipefail"):], rep)
    return rep, list(prev.PROBLEMS)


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
    w14b = span(runner, "# ---- W14 stop (owns host port 8000; stopped, never killed) ----",
                'echo "R427_W14_STOPPED ')
    assert w14b == gt.W14_STOP_BLOCK, "the embedded W14 stop != the authoring constant"
    identb = span(runner, "# r427: THE IDENTITY GATE IS A HARD STOP", '  echo "R427_C_IDENTITY: FAIL', 1)
    assert identb == gt.IDENTITY_BLOCK, "the embedded identity gate != the authoring constant"
    for blk, what in ((w14b, "the W14 stop"), (identb, "the identity gate")):
        assert not re.search(r"^[ \t]+\+", blk, re.M), what
        assert "GATE_FAIL" not in blk, what + " must STOP the leg, never count it"
    assert (w14b.count("exit 1"), identb.count("exit 1")) == (3, 1), "3 + 1 hard stops"
    print("  A6 W14 stop + identity   lines={} + {} == the r427_gen_text constants; 3 + 1 hard stops, "
          "zero GATE_FAIL arms".format(w14b.count("\n"), identb.count("\n")))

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

    # ---- ARM F: THE LAUNCH-CHAIN HARDENING under a stubbed docker (the exact
    # emitted bytes; the hard stops must be able to return 1 -- no rc assert)
    exe = base._bash_exe()
    for label, start, end, pf, marker, ok_echo, tail, var in PROOFS:
        blk = span(runner, start, end, 1)
        # each block = its md5 gate(s) + the docker command + the grep gate:
        # every top-level if closes in its own fi, the last line the gate's
        assert blk.endswith("fi\n") and blk.count("\nif ") == blk.count("\nfi\n"), "the block's if/fi balance"
        with tempfile.TemporaryDirectory(prefix="r427f1_") as t:
            pre, md5 = proof_vars(t)
            rc, txt, calls = stub_run(t, pre + blk, marker)
            assert rc == 0 and "SELFTEST_RC=0" in txt, txt[-400:]
            assert len(calls) == 1 and calls[0][0] == "run", calls
            argv = calls[0]
            # THE OPERAND LAW: the -c operand is the command's LAST word (the
            # attempt-1 form carried 14 words after it)
            assert argv.count("-c") == 1 and len(argv) == argv.index("-c") + 2, \
                "{} words followed the -c operand".format(len(argv) - argv.index("-c") - 2)
            assert argv[-1].endswith(tail + md5[var]), argv[-1][-90:]
            assert ok_echo in txt, "the HOST never ran its OK echo -- the attempt-1 signature\n" + txt[-400:]
            proof = Path(t, "leg", pf)
            assert proof.is_file(), "the proof output never reached the HOST -- the attempt-1 signature"
            assert proof.read_bytes().decode("utf-8").split("\n") == ["STUB line one", "STUB line two",
                                                                     marker, ""], "the host redirect"
            assert txt.count(marker) == 1, "the host tail -3 prints the marker ONCE"
            # the refusal twin: the transient's marker is not the block's own
            rc2, txt2, _c2 = stub_run(t, pre + blk, "R999_NOT_THE_MARKER")
            refused = end.split('"', 1)[1]  # the block's own REFUSED echo (the span's end line)
            assert rc2 == 1 and refused in txt2 and ok_echo not in txt2 and "SELFTEST_RC=0" not in txt2, txt2[-400:]
        print("  {} ONE -c operand (…{}), the host OK echo, the proof ON the host, the tail -3; "
              "refusal twin rc=1".format(label, argv[-1][-22:]))
    print("ARM F1-F3: R427_PROOFBLOCK_SELFTEST_OK arms={} under {}".format(len(PROOFS), exe))

    mxw = span(runner, "MXMD=$(md5sum \"$MXPROOF\"", "# THE VEHICLE is the r420 leg's")
    assert mxw.count("docker stop radiance-test") == 1, "the span must carry the W14 stop"
    assert mxw.rstrip("\n").endswith("ONE ADDITION: the probe derives from"), mxw[-120:]
    for label, prefix, case, want_rc, needle, witness, want_calls in W14_CASES:
        with tempfile.TemporaryDirectory(prefix="r427f2_") as t:
            pre, _md5 = proof_vars(t)
            rc, txt, calls = stub_run(t, pre + prefix + mxw, MX_MARK, **case)
            assert MX_OK in txt, "the mx proof runs FIRST in every case\n" + txt[-300:]
            assert rc == want_rc and needle in txt, (label, rc, txt[-300:])
            assert [c[0] for c in calls] == want_calls, (label, calls)
            if want_rc:
                assert W14_STOP_OK not in txt and "SELFTEST_RC=0" not in txt, (label, txt[-200:])
            else:
                assert witness in txt and "SELFTEST_RC=0" in txt, txt[-300:]
        print("  {} rc={} docker_calls={}".format(label, rc, ",".join(c[0] for c in calls)))
    print("ARM F4-F7: R427_W14STOP_SELFTEST_OK arms={} (the stop is a GATE: three FAIL arms + the clean stop)"
          .format(len(W14_CASES)))

    for label, case, want_rc, needle, want_calls in ID_CASES:
        with tempfile.TemporaryDirectory(prefix="r427f3_") as t:
            pre, _md5 = proof_vars(t)
            rc, txt, calls = stub_run(t, pre + "CNAME=arc-p74t\nSERVED=qwen4-35b-a3b-fp8\n" + identb, "x", **case)
            assert rc == want_rc and needle in txt, (label, rc, txt[-400:])
            assert calls == want_calls, (label, calls)
            assert ("SELFTEST_RC=0" in txt) == (want_rc == 0), (label, txt[-200:])
        print("  {} rc={} docker_calls={}".format(label, rc, ",".join(c[0] for c in calls) or "-"))
    print("ARM F8-F10: R427_IDENTITY_SELFTEST_OK arms={} (a health-200 from ANY OTHER server stops the leg)"
          .format(len(ID_CASES)))

    # THE RED CONTROL: the banked attempt-1 runner -- the launch that measured
    # W14's engine -- under the SAME stubs, W14 still up (the incident's own
    # precondition): the conviction is the incident's own signature
    att1 = ATT1.read_bytes().decode("utf-8")
    assert base._md5_file(ATT1) == ATT1_MD5, "the banked attempt-1 runner drifted from its as-run md5"
    att1_span = span(att1, "MXMD=$(md5sum \"$MXPROOF\"", "# THE VEHICLE is the r420 leg's")
    assert att1_span.count("docker stop radiance-test") == 1, "the attempt-1 span carries the W14 stop"
    with tempfile.TemporaryDirectory(prefix="r427f4_") as t:
        pre, _md5 = proof_vars(t)
        rc, txt, calls = stub_run(t, pre + att1_span, MX_MARK, STUB_W14_UP="1")
        argv = calls[0] if calls else []
        i = argv.index("-c") if "-c" in argv else -1
        extra = argv[i + 2:] if i >= 0 else []
        script_lines = len(argv[i + 1].split("\n")) if i >= 0 else 0
        convicted = (rc == 0 and "SELFTEST_RC=0" in txt       # the leg RAN ON: no refusal, no stop
                     and MX_OK not in txt                     # the host never ran its OK echo
                     and W14_STOP_OK not in txt               # nor the stop confirmation
                     and [c[0] for c in calls] == ["run"]     # `docker stop radiance-test` was SWALLOWED
                     and extra[:1] == ["offline"]             # the incident's own bash $0
                     and script_lines == 5                    # a 5-line container-side script
                     and not Path(t, "leg", "mxproof.txt").is_file())  # the host redirect was swallowed
        assert convicted, (rc, txt[-300:], [c[0] for c in calls], extra[:3], script_lines)
    print("  F11 THE ATTEMPT-1 BYTES CONVICTED: the leg ran on (rc=0), NO host OK echo, NO docker stop call, "
          "{} words after the -c operand (the first: {}), a {}-line container-side script, no mxproof.txt"
          .format(len(extra), extra[0], script_lines))
    # the static twin: the generator's OWN reader (the emit's gate) over both
    # bodies -- the same verdict the stubs reached
    rep_att, prob_att = quote_read(att1)
    rep_new, prob_new = quote_read(runner)
    assert any("ENDS INSIDE its single quotes (7 quotes)" in r for r in rep_att) and prob_att, (rep_att, prob_att)
    assert any("seats=3 (want 3) violations=0" in r for r in rep_new) and not prob_new, (rep_new, prob_new)
    print("  F12 quote_law   attempt-1: {}".format([r.split("] ")[1] for r in rep_att if "violations" in r][0]))
    print("                  emitted  : {}".format([r.split("] ")[1] for r in rep_new if "violations" in r][0]))
    print("ARM F: R427_LAUNCHCHAIN_SELFTEST_OK arms=12 (3 proof blocks + 4 W14-stop cases + 3 identity cases "
          "+ the attempt-1 red control + the quote-law twin)")
    print("R427_GATES_SELFTEST_OK A6 B3 C3 D4 E4 F12 (runner md5 " + base._md5_file(RUNNER)
          + ", oracle v2 md5 " + base._md5_file(ORACLE_V2) + ", attempt-1 md5 " + ATT1_MD5 + ")")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
