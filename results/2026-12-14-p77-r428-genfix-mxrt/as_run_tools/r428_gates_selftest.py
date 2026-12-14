#!/usr/bin/env python3
"""r428_gates_selftest.py -- every r428 gate block over SYNTHETIC corpora +
the REAL r427 bank, executed from the EMITTED runner bytes (THE AS-RUN
IDENTITY LAW: each reader and gate block is EXTRACTED from
tools/ar/r428_genfix_mxrt_p74t.sh -- the bytes the ship moves -- never
re-read from the authoring set; each extraction is then asserted byte-equal
to its authoring constant, so the derived file, the authoring set and this
test all agree).

  ARM A  the extractions (the mx census heredoc == r428_shell_blocks.MX_PY,
         the mx gate block == r428_gen_splice.MX_MAIN28 [NINE gates], the
         oracle v2 heredoc == the tracked r427_oracle_v2.py, vfield, the
         battery_cell gate wrapper, the verified W14 stop + the identity
         hard stop == the r427 constants with the ids moved, the chunk
         reader heredoc, the mx preflight block [RSMD gate, the runner
         mount, the 8-quote operand line])
  ARM B  THE MX CENSUS (the EXTRACTED r428 reader, host python) over seven
         synthetic corpora -- HEALTHY / COLORED / BARE / MAMGEO / BROKEN /
         UNREADABLE / STRAY -- the mx_gate line exact against a hand-derived
         want; then THE REAL r427 RELEG BANK (42 windows + the after-bat
         serve log, both md5-pinned): the TRUE census 1888/504; then THE
         BLIND CONTROL: the r427 reader (r427_shell_blocks.MX_PY) over the
         same healthy corpus reads 0 of 68, over the real bank reproduces
         the bank's own as-run blind line BYTE-EQUAL
  ARM C  THE MX GATE BLOCK (the exact emitted bytes) under REAL bash over
         the same censuses: the OK/FAIL sets + GATE_FAIL + MX_END per case
  ARM D  THE ORACLE v2 (the extracted heredoc, host python) over synthetic
         batteries: UNREADABLE / HELD-KNOWN / ISOLATION-CONVICTED /
         SIGNATURE-BROKEN -- each rc + class + its own term
  ARM E  THE BATTERY GATE WRAPPER (the exact emitted bytes of
         battery_cell's census tail) under REAL bash, fed ARM D's OWN
         oracle output: the R428_BAT_* markers + GATE_FAIL per class
  ARM F  THE LAUNCH-CHAIN HARDENING: every docker proof block + the two
         hard-stop gates, the EXACT emitted bytes under REAL bash with a
         STUBBED docker -- F1-F3 the three proof blocks (F3 the r428 mx
         proof: the runner MOUNTED, the operands INSIDE the -c string, 17
         argv elements, the RSMD + md5 refusal twins), F4-F7 the verified
         W14 stop, F8-F10 the identity hard stop, F11 THE RED CONTROL (the
         banked attempt-1 runner convicted in the incident's own
         signature), F12 the generator's quote_law over both bodies
  ARM G  THE CHUNK READER (the EXTRACTED heredoc, host python) over the two
         REAL captures (the r427 releg LAND class + the r426 SKIP class,
         both md5-pinned; PRE + the load depth in both) + the SPLIT / OTHER
         synthetics + the chunk_gate sed seat over the reader's own output
  ARM H  THE PREFIX COUPLING on the host: the image's own
         system_utils._add_prefix (tools/ar/r428_overlays/
         system_utils_add_prefix.py, the extracted twin) writes the healthy
         / colored / bare corpora to disk -- the census reads each
         BYTE-EQUAL to ARM B's string-built twin; the r427 reader over the
         prefixer's own bytes reads 0
  ARM I  the [p41c] wrap-live lines in three banked serve logs (x2 each,
         the form exact, zero _warn)

No engine, no GPU, no network: a pre-rig record, printed as
R428_GATES_SELFTEST_OK. Run from any cwd (every path is HERE-relative).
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
import r427_gates_selftest as st27  # noqa: E402  (the r427-form want: a carried record, never a retype)
import r427_gen_splice as gs27  # noqa: E402  (quote_law: the emit's own quote reader)
import r427_gen_text as gt27  # noqa: E402  (the two hard-stop blocks' r427 constants)
import r427_shell_blocks as sb27  # noqa: E402  (MX_PY v1: the column-0 blind reader -- the control)
import r428_gen_splice as gs  # noqa: E402  (MX_MAIN28 / MXPROOF_MD5)
import r428_gen_text as gt  # noqa: E402  (RSMD_GATE / MX_MOUNT_NEW / MX_OPERAND_NEW / LEDGER_NEW / _ids)
import r428_shell_blocks as sb  # noqa: E402  (MX_PY v2 / MX_GATES)

ROOT = HERE.parents[1]
RUNNER = HERE / "r428_genfix_mxrt_p74t.sh"
RUNNER_MD5 = "0ec9f8d878617a534e283a0d864e1efb"
SHIP = HERE / "r428_ship_genfix.sh"
SHIP_MD5 = "087c2ef5e6daf121ae69c1b914a71cdc"
ORACLE_V2 = HERE / "r427_overlays" / "r427_oracle_v2.py"
ORACLE_MD5 = "7b4fa12490dd853f96fe74e55a9bc34f"
MXPROOF = HERE / "r428_mxproof.py"
FIXTURE = HERE / "r428_overlays" / "system_utils_add_prefix.py"
FIXTURE_MD5 = "4bf47b6bffaa317914c7224bc1ef31e9"
LOG7 = HERE / "r428_overlays" / "logform" / "logform7.txt"
LOG7_MD5 = "b8a048b4ab2feeda2104161555604b93"
# the attempt-1 as-run bytes (the launch that measured W14's engine): banked
# beside the leg evidence -- ARM F's red control convicts THESE bytes
ATT1 = (ROOT / "results" / "2026-12-14-p77-r427-degrate-mxrt" / "leg" / "attempt1"
        / "as_run_tools" / "r427_degrate_mxrt_p74t.sh")
ATT1_MD5 = "4a95b2c0f0010140c35df65f350f1f7e"
# the REAL r427 releg bank: the census reads it where the bank's own as-run
# reader read 0 (ARM B); the chunk reader names both crossing classes (ARM G)
R427 = ROOT / "results" / "2026-12-14-p77-r427-degrate-mxrt" / "leg" / "releg"
R426 = ROOT / "results" / "2026-12-14-p77-r426-oracle-stab" / "leg"
BANK_SERVE_MD5 = "84a9d8c0e918611ec78cae3e961d5966"
BANK_CENSUS_MD5 = "30bb36fd540f5e653c9264be2577faee"
R427_WIN = ("results/2026-12-14-p77-r427-degrate-mxrt/leg/releg/chunkwin/win.log",
            "results/2026-12-14-p77-r427-degrate-mxrt/leg/releg/cellC_churn_pass1.out",
            "9c12ecb963513edf8bc7d98c2a40a646", "12605c7faeca224dd515d9de009cc9f1")
R427_PRE = ("results/2026-12-14-p77-r427-degrate-mxrt/leg/releg/chunkwin/pre.log",
            "9937d59858fcade0d98b426ecfc5fb4b")
R427_LOAD = ("results/2026-12-14-p77-r427-degrate-mxrt/leg/releg/cellC_load_event_lines.txt",
             "266d7a0af6678f7544c0ea452cde1adc")
R426_WIN = ("results/2026-12-14-p77-r426-oracle-stab/leg/chunkwin/win.log",
            "results/2026-12-14-p77-r426-oracle-stab/leg/cellC_churn_pass1.out",
            "8a3da1dc8e6c90987fbcd8adb73ce36f", "77fd6627c7840b5bcf0455d726bdcbf0")
R426_LOAD = ("results/2026-12-14-p77-r426-oracle-stab/leg/cellC_load_event_lines.txt",
             "a6ac20b4096b0a11af9ab890c67ead08")
# the [p41c] wrap-live evidence: three banked serve logs (r425 releg / r426 / r427 releg)
P41C = ((ROOT / "results" / "2026-12-13-p77-r425-lmc-cells" / "leg" / "releg" / "serveC_final.log",
         "cf06586008027c7ed07cf7de07403d91"),
        (R426 / "serveC_final.log", "3733423db793dc432ca6c8391249a07a"),
        (R427 / "serveC_final.log", "5b078a3eb56cf583da1a56dca897450c"))

MX_MARK = "R428_MXPROOF_OK checks=52 fails=0"
MX_OK = "R428_MXPROOF_OK (the mx registry's offline CPU proof GREEN"
# the attempt-1 block's OWN marker + echo (the r427 forms: those bytes grep those)
MX_MARK27 = "R427_MXPROOF_OK checks=45 fails=0"
MX_OK27 = "R427_MXPROOF_OK (the mx registry's offline CPU proof GREEN"
W14_STOP_OK = "R428_W14_STOPPED "

TAGS = (["P1", "P2"] + ["L{}".format(n) for n in range(1, 11)] + ["N{}".format(n) for n in range(1, 11)]
        + ["LS{}".format(n) for n in range(1, 7)] + ["NS{}".format(n) for n in range(1, 7)]
        + ["R{}L".format(n) for n in range(1, 5)] + ["R{}N".format(n) for n in range(1, 5)])
LOADED = {"P2"} | {"L{}".format(n) for n in range(1, 11)} | {"LS{}".format(n) for n in range(1, 7)} \
    | {"R{}L".format(n) for n in range(1, 5)}
GATES = sb.MX_GATES

# ---- the synthetic mx registry corpus (a SPEC: every window + the serve log
# carry their lines and a prefix spec; the spec materializes either as
# concatenated bytes [ARM B] or THROUGH the image's own prefixer [ARM H]) ----
# prefix spec = ("plain", name, pid) | ("colored", name, pid) | ("bare",) | ("raw", literal)
PLAIN = ("plain", "Worker_TP0", 1)
EPLAIN = ("plain", "EngineCore", 3)
COLOR = ("colored", "Worker_TP1", 2)
BARE = ("bare",)
ST_IDX_ARMED = "[r427mx] store tier=idx si=0 start=0 bytes=64 zero=0 p1=1 pid=1"
ST_MAM_ARMED = "[r427mx] store tier=mam si=0 start=1152 bytes=64 zero=0 p1=1 pid=1"
P2_IDX = ("[r427mx] load tier=idx li=0 start=0 bytes=64 hit=1 miss=0 zero=0 zhit=0 pos=1 p1n=1 "
          "src_si=0 src_start=0 nstarts=1 pid=1")
P2_MAM = ("[r427mx] load tier=mam li=0 start=1152 bytes=64 hit=1 miss=0 zero=0 zhit=0 pos=1 p1n=1 "
          "src_si=0 src_start=1152 nstarts=1 pid=1")
P2_ST = "[r427mx] store tier=idx si=1 start=13824 bytes=64 zero=0 p1=0 pid=1"
LD_IDX = ("[r427mx] load tier=idx li=0 start=0 bytes=64 hit=1 miss=0 zero=0 zhit=0 pos=1 p1n=0 "
          "src_si=1 src_start=0 nstarts=2 pid=1")
LD_MAM = ("[r427mx] load tier=mam li=0 start=1152 bytes=64 hit=1 miss=0 zero=1 zhit=1 pos=1 p1n=0 "
          "src_si=0 src_start=1152 nstarts=1 pid=1")
NAT_ST = "[r427mx] store tier=idx si=2 start=0 bytes=64 zero=0 p1=0 pid=1"
SERVE = ["[mxwrap] deferred adapter=initializing pid=1",
         "[mxwrap] installed methods=4 seats=QSAIdxPageConnector:2,MambaPageConnector:2 deferred=1 pid=1",
         "[mxwrap] installed methods=4 seats=QSAIdxPageConnector:2,MambaPageConnector:2 deferred=1 pid=2"]
PFX_NS = None  # ARM H sets it: the fixture module's namespace (its _add_prefix)


def healthy():
    # P1: armed stores; P2: loads all armed + pos; L*: loads hit pos (p1n mixed);
    # natives: stores only -- every window line under the worker prefix, the
    # serve log under the EngineCore prefix (the live form)
    win = {"P1": ([ST_IDX_ARMED, ST_MAM_ARMED], PLAIN),
           "P2": ([P2_IDX, P2_MAM, P2_ST], PLAIN)}
    for tag in TAGS:
        if tag in ("P1", "P2"):
            continue
        if tag in LOADED:
            # a later loaded pass: the whole-page re-store carried unarmed, identity still true
            win[tag] = ([LD_IDX, LD_MAM], PLAIN)
        else:
            win[tag] = ([NAT_ST], PLAIN)
    return {"win": win, "serve": (list(SERVE), EPLAIN)}


def colored(spec):
    # P2's lines through the COLORED prefix (a tty / VLLM_LOGGING_COLOR=1 worker)
    spec["win"]["P2"] = (spec["win"]["P2"][0], COLOR)
    return spec


def bare(spec):
    # every line bare: the offline proof's form (no prefixer installed)
    for tag in spec["win"]:
        spec["win"][tag] = (spec["win"][tag][0], BARE)
    spec["serve"] = (spec["serve"][0], BARE)
    return spec


def mamgeo(spec):
    # THE MAMBA SEAT'S START GEOMETRY + the MXPOS restatement: P2's mam load
    # pos=0 (the adapter's dummy-span start) -- MXPOS is idx-scoped and must
    # HOLD; the serve log carries mam stores start=0 x3 + start>0 x1
    lines = list(spec["win"]["P2"][0])
    lines[1] = lines[1].replace("pos=1 ", "pos=0 ")
    spec["win"]["P2"] = (lines, spec["win"]["P2"][1])
    serve = list(spec["serve"][0])
    serve += ["[r427mx] store tier=mam si=3 start=0 bytes=64 zero=0 p1=0 pid=1"] * 3
    serve += ["[r427mx] store tier=mam si=3 start=1152 bytes=64 zero=0 p1=0 pid=1"]
    spec["serve"] = (serve, EPLAIN)
    return spec


def broken(spec):
    # a wrong-start hit + a foreign object (miss) + a native load + an empty
    # loaded window + a wrap SEAT-MISSING + a capture failure
    spec["win"]["L1"] = (spec["win"]["L1"][0] + [
        "[r427mx] load tier=idx li=1 start=8064 bytes=64 hit=1 miss=0 zero=0 zhit=0 pos=0 "
        "p1n=0 src_si=1 src_start=0 nstarts=1 pid=1",
        "[r427mx] load tier=idx li=2 start=4608 bytes=64 hit=0 miss=1 zero=0 zhit=0 pos=0 "
        "p1n=0 src_si=-1 src_start=-1 nstarts=0 pid=1"], PLAIN)
    spec["win"]["N1"] = (["[r427mx] load tier=idx li=0 start=0 bytes=64 hit=1 miss=0 zero=0 zhit=0 pos=1 "
                          "p1n=0 src_si=1 src_start=0 nstarts=1 pid=1"], PLAIN)
    spec["win"]["LS1"] = (["nothing here"], BARE)
    serve = list(spec["serve"][0]) + ["[mxwrap] SEAT-MISSING methods=2 seats=x deferred=0 pid=3",
                                      "[r427mx] RT-FAIL tier=idx m=to_gpu boom pid=1"]
    spec["serve"] = (serve, EPLAIN)
    return spec


def unreadable(spec):
    # every loaded window's loads carry NO start -> the position term cannot
    # read a single match; one window file absent
    for tag in LOADED:
        lines = [ln.replace("start=0 ", "start=-1 ").replace("start=1152 ", "start=-1 ")
                 .replace("pos=1 ", "pos=0 ") for ln in spec["win"][tag][0]]
        spec["win"][tag] = (lines, spec["win"][tag][1])
    del spec["win"]["R4L"]
    return spec


def stray(spec):
    # THE ACCOUNTING LAW: a tagged line no known form parses (frobnicate) + a
    # DOUBLE-prefixed line (a nested prefixer -- the strip-once law): both stray
    spec["win"]["L2"] = (spec["win"]["L2"][0] + ["[r427mx] frobnicate tier=idx"], PLAIN)
    spec["win"]["N1"] = ([NAT_ST], ("raw", "(EngineCore pid=3) (Worker_TP0 pid=1) "))
    return spec


CASES = (("healthy", healthy), ("colored", lambda: colored(healthy())), ("bare", lambda: bare(healthy())),
         ("mamgeo", lambda: mamgeo(healthy())), ("broken", lambda: broken(healthy())),
         ("unreadable", lambda: unreadable(healthy())), ("stray", lambda: stray(healthy())))

# the mx_gate term ORDER (the reader's own print order)
ORDER = ("lw", "lwin0", "lloads", "lhit", "lmiss", "lposk", "lposm", "lposunk", "lp1n", "nloads",
         "idx_hit", "idx_zhit", "mam_hit", "mam_zhit", "a_idx", "a_mam", "p1_stores", "p1_armed",
         "p1_idx", "p1_mam", "p2_loads", "p2_p1n", "wrap", "wfail", "rtfail", "missing", "lposki",
         "lposmi", "lposuki", "lposkm", "lposmm", "lposukm", "pfx", "nopfx", "stray", "names",
         "bnames", "mam_s0", "mam_s1")
# the hand-derived populations: P2 + 20 later loaded windows (10 L + 6 LS + 4 R*L)
HEAD = (("lw", "21"), ("lwin0", "0"), ("lloads", "42"), ("lhit", "42"), ("lmiss", "0"), ("lposk", "22"),
        ("lposm", "0"), ("lposunk", "0"), ("lp1n", "2"), ("nloads", "0"), ("idx_hit", "21"),
        ("idx_zhit", "0"), ("mam_hit", "21"), ("mam_zhit", "20"), ("a_idx", "1"), ("a_mam", "1"),
        ("p1_stores", "2"), ("p1_armed", "2"), ("p1_idx", "1"), ("p1_mam", "1"), ("p2_loads", "2"),
        ("p2_p1n", "2"), ("wrap", "2"), ("wfail", "0"), ("rtfail", "0"), ("missing", "0"),
        ("lposki", "21"), ("lposmi", "0"), ("lposuki", "0"), ("lposkm", "1"), ("lposmm", "0"),
        ("lposukm", "0"), ("pfx", "68"), ("nopfx", "0"), ("stray", "0"),
        ("names", "EngineCore:3,Worker_TP0:65"), ("bnames", "EngineCore:3"), ("mam_s0", "0"), ("mam_s1", "0"))
# every case = HEAD with its own deltas (each defect visible in its own term)
DELTA = {
    "healthy": {},
    "colored": {("names", "EngineCore:3,Worker_TP0:62,Worker_TP1:3")},
    "bare": {("pfx", "0"), ("nopfx", "68"), ("names", "-"), ("bnames", "-")},
    # P2's mam load pos=0: posm +1 per mam; the serve log's 4 mam stores
    "mamgeo": {("lposk", "21"), ("lposm", "1"), ("lposkm", "0"), ("lposmm", "1"), ("pfx", "72"),
               ("names", "EngineCore:7,Worker_TP0:65"), ("bnames", "EngineCore:7"), ("mam_s0", "3"),
               ("mam_s1", "1")},
    # idx_hit totals EVERY window (loaded + native): 21 - 1 (the emptied LS1)
    # + 2 (L1: the wrong-start hit; the li=2 line is a MISS) + 1 (N1's native-window load) = 23?
    # NO -- 21 - 1 + 1 + 1 = 22: L1's two extra lines are one hit + one miss
    "broken": {("lwin0", "1"), ("lhit", "41"), ("lmiss", "1"), ("lposk", "21"), ("lposm", "1"),
               ("nloads", "1"), ("idx_hit", "22"), ("mam_hit", "20"), ("mam_zhit", "19"),
               ("wfail", "1"), ("rtfail", "1"), ("lposki", "20"), ("lposmi", "1"), ("pfx", "70"),
               ("names", "EngineCore:5,Worker_TP0:65"), ("bnames", "EngineCore:5")},
    # an absent window reads as the empty population it represents: lwin0 +1;
    # P2's two loads are posunk (idx + mam); the 19 present later windows idx only
    "unreadable": {("lwin0", "1"), ("lloads", "40"), ("lhit", "40"), ("lposk", "0"), ("lposunk", "21"),
                   ("idx_hit", "20"), ("mam_hit", "20"), ("mam_zhit", "19"), ("missing", "1"),
                   ("lposki", "0"), ("lposuki", "20"), ("lposkm", "0"), ("lposukm", "1"), ("pfx", "66"),
                   ("names", "EngineCore:3,Worker_TP0:63")},
    # the two stray lines are counted in neither pfx nor nopfx (N1's lost its pfx)
    "stray": {("stray", "2"), ("pfx", "67"), ("names", "EngineCore:3,Worker_TP0:64")},
}
# THE REAL r427 RELEG BANK -- the TRUE census (measured by this very reader over
# the banked bytes: 1888 stores / 504 loads where the as-run r427 reader read 0)
BANK_GATE = ("mx_gate lw=21 lwin0=0 lloads=504 lhit=504 lmiss=0 lposk=462 lposm=42 lposunk=0 lp1n=504 "
             "nloads=0 idx_hit=462 idx_zhit=0 mam_hit=42 mam_zhit=0 a_idx=26 a_mam=6 p1_stores=32 "
             "p1_armed=32 p1_idx=26 p1_mam=6 p2_loads=24 p2_p1n=24 wrap=3 wfail=0 rtfail=0 missing=0 "
             "lposki=462 lposmi=0 lposuki=0 lposkm=0 lposmm=42 lposukm=0 pfx=4018 nopfx=0 stray=0 "
             "names=EngineCore:2,Worker_TP0:2008,Worker_TP1:2008 "
             "bnames=EngineCore:2,Worker_TP0:1198,Worker_TP1:1198 mam_s0=134 mam_s1=0")
BANK_BOOT = ("mx_boot ok wrap_installed=3 wfail=0 deferred=3 notinst=0 wholelog_stores=1888 "
             "wholelog_loads=504 rtfail=0 pfx=2398 nopfx=0 stray=0 "
             "names=EngineCore:2,Worker_TP0:1198,Worker_TP1:1198 mam_s0=134 mam_s1=0 (the [mxwrap] ")
# the bank's own as-run BLIND line (the r427 reader over the same bytes): 0 of 2392
BLIND_GATE = ("mx_gate lw=21 lwin0=21 lloads=0 lhit=0 lmiss=0 lposk=0 lposm=0 lposunk=0 lp1n=0 nloads=0 "
              "idx_hit=0 idx_zhit=0 mam_hit=0 mam_zhit=0 a_idx=0 a_mam=0 p1_stores=0 p1_armed=0 "
              "p1_idx=0 p1_mam=0 p2_loads=0 p2_p1n=0 wrap=0 wfail=0 rtfail=0 missing=0")
# (the OK set, the FAIL set, GATE_FAIL) -- every defect visible in its own term
GATE_WANT = {
    "healthy": (list(GATES), [], 0),
    "colored": (list(GATES), [], 0),
    "bare": (list(GATES), [], 0),
    # the restatement proven: mam pos=0 does NOT fail MXPOS (idx-scoped)
    "mamgeo": (list(GATES), [], 0),
    "broken": (["MXFORM", "MXARM", "MXP1", "MXVAC", "MXWINDOWS"],
               ["MXWRAP", "MXLOAD", "MXPOS", "MXNAT"], 4),
    "unreadable": (["MXFORM", "MXWRAP", "MXARM", "MXP1", "MXNAT", "MXVAC"],
                   ["MXLOAD", "MXPOS", "MXWINDOWS"], 3),
    "stray": ([g for g in GATES if g != "MXFORM"], ["MXFORM"], 1),
    "bank": (list(GATES), [], 0),
}
MXV_WANT = {
    "healthy": ("loaded_win_21_empty_0_loads_42_miss_0_posk_22_posm_0_posunk_0_p1n_2_nat_0_armed_idx_1_"
                "armed_mam_1_p2_2_2_p1win_2_2_1_1_wrap_2_poski_21_posmi_0_poskm_1_posmm_0_pfx_68_"
                "nopfx_0_stray_0_mam_s0_0_mam_s1_0"),
    "bank": ("loaded_win_21_empty_0_loads_504_miss_0_posk_462_posm_42_posunk_0_p1n_504_nat_0_"
             "armed_idx_26_armed_mam_6_p2_24_24_p1win_32_32_26_6_wrap_3_poski_462_posmi_0_poskm_0_"
             "posmm_42_pfx_4018_nopfx_0_stray_0_mam_s0_134_mam_s1_0"),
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

# ---- the chunk reader's REAL captures (ARM G) ----
LAND = ("chunk_class P1WIN EXACT pt=14931 ct=469 stored=22 exp=10 extra=0 missing=0 extra1=0 missing1=0 "
        "mam3=2 mtail=2,2 cross=LAND")
SKIP = ("chunk_class P1WIN EXACT pt=14931 ct=383 stored=20 exp=10 extra=0 missing=0 extra1=0 missing1=0 "
        "mam3=0 mtail=6,6 cross=SKIP")
PRE = ("chunk_class PRE EXACT pt=-1 ct=-1 stored=10 exp=5 extra=0 missing=0 extra1=0 missing1=0 "
       "mam3=0 mtail=4,4 cross=NA")
LOADT = "chunk_load loads=2 ks=11 loadbad=0 cls=EXACT allowed=[11]"


def want_line(deltas):
    d = dict(HEAD)
    for k, v in deltas:
        d[k] = v
    return "mx_gate " + " ".join("{}={}".format(k, d[k]) for k in ORDER)


def pfx_string(ps):
    if ps[0] == "plain":
        return "({} pid={}) ".format(ps[1], ps[2])
    if ps[0] == "colored":
        return "\x1b[0;36m({} pid={})\x1b[0;0m ".format(ps[1], ps[2])
    if ps[0] == "raw":
        return ps[1]
    return ""


def write(path, lines, ps, via):
    """One file of the corpus: concatenated bytes (ARM B) or THROUGH the image's
    own prefixer (ARM H: a real text handle, the prefixer installed, the lines
    written as the engine writes them)."""
    if via == "concat" or ps[0] in ("bare", "raw"):
        s = pfx_string(ps)
        with open(path, "wb") as fh:
            fh.write("".join(s + ln + "\n" for ln in lines).encode())
        return
    assert PFX_NS is not None, "ARM H sets PFX_NS first"
    PFX_NS["envs"].NO_COLOR = False
    PFX_NS["envs"].VLLM_LOGGING_COLOR = "1" if ps[0] == "colored" else "auto"
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        PFX_NS["_add_prefix"](fh, ps[1], ps[2])
        for ln in lines:
            fh.write(ln + "\n")


def materialize(d, spec, via="concat"):
    os.mkdir(os.path.join(d, "win"))
    for tag, (lines, ps) in spec["win"].items():
        write(os.path.join(d, "win", tag + ".log"), lines, ps, via)
    serve = os.path.join(d, "serve.log")
    write(serve, spec["serve"][0], spec["serve"][1], via)
    return os.path.join(d, "win"), serve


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


def run_census(reader, windir, serve):
    """The EXTRACTED mx census over one corpus -- the reader's own argv
    contract (the window dir, the captured serve log)."""
    out = io.StringIO()
    old = sys.argv
    sys.argv = ["-", windir, serve]
    try:
        with contextlib.redirect_stdout(out):
            # the as-run law: the EXTRACTED bytes are the bytes executed
            exec(compile(reader, "MX_PY", "exec"), {"__name__": "mx"})
    finally:
        sys.argv = old
    return out.getvalue()


def gate_line(census_text):
    gate = [ln for ln in census_text.split("\n") if ln.startswith("mx_gate ")]
    assert len(gate) == 1, census_text[-300:]
    return gate[0]


def run_mx_gates(vfield, gate_block, census_text):
    with tempfile.TemporaryDirectory(prefix="r428mxb_") as t:
        tp = posix(t)
        with open(os.path.join(t, "gate.txt"), "w", newline="\n") as fh:
            fh.write(census_text)
        script = ("#!/bin/bash\n" + vfield + "\nmx_census_all() { cat \"$GATE\"; }\nGATE_FAIL=0\n"
                  + "D=" + tp + "\nGATE=" + tp + "/gate.txt\n: > \"$D/markers.txt\"\n" + gate_block
                  + "\necho SELFTEST_GATE_FAIL=$GATE_FAIL\n")
        txt, exe = bash(script)
    ok = [g for g in GATES if ("R428_C_{}_OK".format(g)) in txt]
    bad = [g for g in GATES if ("R428_C_{}: FAIL".format(g)) in txt]
    end = [ln for ln in txt.split("\n") if ln.startswith("R428_MX_END ")]
    assert len(end) == 1 and "loaded_win_" in end[0] and "wrap_" in end[0], end
    return ok, bad, gate_fail(txt), txt, exe, end[0]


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
    with tempfile.TemporaryDirectory(prefix="r428batw_") as t:
        tp = posix(t)
        os.mkdir(os.path.join(t, "bat"))
        with open(os.path.join(t, "bat", "oracle.txt"), "w", newline="\n") as fh:
            fh.write(oracle_out)
        script = ("#!/bin/bash\n" + vfield + "\nGATE_FAIL=0\nrc=0\nD=" + tp
                  + "\n: > \"$D/markers.txt\"\n" + wrap.rstrip("\n")
                  + "\necho SELFTEST_GATE_FAIL=$GATE_FAIL\n")
        txt, _exe = bash(script)
    got = ("R428_BAT_CONTRACT_OK" in txt, "R428_BAT_CONTRACT: FAIL" in txt,
           "R428_BAT_SIGNATURE OK" in txt, "R428_BAT_SIGNATURE: FAIL" in txt,
           "R428_BAT_NONVACUOUS parsed_n=21 parsed_l=21" in txt, "R428_BAT_NONVACUOUS: FAIL" in txt)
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
     '  echo "R428_PROBEPROOF: REFUSED (the offline proof did not reach', "probeproof.txt",
     "R420_PROBEPROOF_OK checks=42 fails=0", "R428_PROBEPROOF_OK (the offline CPU proof GREEN",
     "--r416-md5 ", "R416_DET"),
    ("F2 rt.py -- the rt registry proof", "RTMD=$(md5sum \"$RTPROOF\"",
     '  echo "R428_RTPROOF: REFUSED (the rt proof did not reach', "rtproof.txt",
     "R424_RTPROOF_OK checks=33 fails=0", "R424_RTPROOF_OK (the rt registry's offline CPU proof GREEN",
     "--overlay-md5 ", "OVERLAY_DET"),
    ("F3 mx.py -- the r428 mx registry proof", "MXMD=$(md5sum \"$MXPROOF\"",
     '  echo "R428_MXPROOF: REFUSED (the mx proof did not reach', "mxproof.txt",
     MX_MARK, MX_OK, "--runner /tmp/runner.sh --runner-md5 ", "RSMD"),
)
# (label, a script prefix, the stub case, rc, a line the output must carry,
#  the STOPPED line's witness [rc 0 only], the docker call verbs)
W14_CASES = (
    ("F4 W14 stop clean", "", {}, 0, W14_STOP_OK,
     "verified: no radiance-test process, host port 8000 unbound", ["run", "stop", "ps"]),
    ("F5 W14 still running", "", {"STUB_W14_UP": "1"}, 1,
     "R428_W14_STOP: FAIL (radiance-test still running after docker stop", None, ["run", "stop", "ps"]),
    ("F6 host port 8000 held", "", {"STUB_PORT_HELD": "1"}, 1,
     "R428_W14_STOP: FAIL (host port 8000 still has a listener after the W14 stop", None,
     ["run", "stop", "ps"]),
    ("F7 ss absent", "unset -f ss\n", {}, 1, "R428_W14_STOP: FAIL (ss absent", None, ["run", "stop", "ps"]),
)
ID_FAIL = "R428_C_IDENTITY: FAIL (the responder on host port 8000 is NOT this leg's"
ID_OK = ("R428_C_IDENTITY_OK (the responder on host port 8000 is arc-p74t's own live EngineCore at the "
         "identity qwen4-35b-a3b-fp8)")
ID_PROBE = [["exec", "arc-p74t", "pgrep", "-f", "EngineCore"]]
# (label, the stub case, rc, a line the output must carry, the docker calls)
ID_CASES = (
    ("F8 identity: this leg's own live EngineCore", {"STUB_OWN": "1"}, 0, ID_OK, ID_PROBE),
    ("F9 identity foreign -- the attempt-1 shape (W14 answers)", {}, 1, ID_FAIL, []),
    ("F10 identity this leg's, the engine dead", {"STUB_OWN": "1", "STUB_EXEC_RC": "1"}, 1, ID_FAIL, ID_PROBE),
)
KIT_MD5 = "49f4d10b7920539151493044fbaab328"  # the installed kit adapter's pin (a literal)


def proof_vars(t, runner_name="runner.sh", make_runner=True):
    """The proof blocks' own variables over REAL temp files with their REAL
    md5s (a block's md5 gate must pass for its docker command to be
    reached): the prelude + the md5 dict. r428: the LAUNCH-PATH RUNNER is a
    vehicle too (the mx proof's RSMD gate reads it; make_runner=False leaves
    it absent -- the refusal twin)."""
    d = posix(t)
    md5 = {}
    for name, var in VEHICLES:
        with open(os.path.join(t, name), "wb") as fh:
            fh.write(("stub " + name + "\n").encode())
        md5[var] = base._md5_file(Path(t, name))
    os.mkdir(os.path.join(t, "leg"))
    md5["KIT_MD5"] = KIT_MD5
    if make_runner:
        with open(os.path.join(t, runner_name), "wb") as fh:
            fh.write(b"#!/bin/bash\necho stub runner\n")
        md5["RSMD"] = base._md5_file(Path(t, runner_name))
    pre = "".join("{}={}/{}\n{}_MD5={}\n".format(var, d, name, var, md5[var]) for name, var in VEHICLES)
    pre += "R={}\nD={}/leg\nIMG=vllm-arc:v0.30.0-b70-p74t\nKIT_MD5={}\nRUNNER_SH={}/{}\n".format(
        d, d, md5["KIT_MD5"], d, runner_name)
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
    gs27.quote_law(text[text.index("set -uo pipefail"):], rep)
    return rep, list(prev.PROBLEMS)


def run_chunk(chunk_py, args, cwd):
    """The EXTRACTED chunk reader over its own argv (THE DRIVE-COLON LAW: the
    argv is ':'-split, so the paths are RELATIVE to cwd -- never a drive
    letter inside them)."""
    out = io.StringIO()
    old_argv, old_cwd = sys.argv, os.getcwd()
    os.chdir(cwd)
    sys.argv = ["-"] + list(args)
    try:
        with contextlib.redirect_stdout(out):
            exec(compile(chunk_py, "chunk_read", "exec"), {"__name__": "chunk"})
    finally:
        sys.argv = old_argv
        os.chdir(old_cwd)
    return out.getvalue()


def class_line(text):
    v = [ln for ln in text.split("\n") if ln.startswith("chunk_class ")]
    assert len(v) == 1, text[-300:]
    return v[0]


def crs_seat(runner):
    """chunk_gate's own cross-class reader (the sed seat), extracted."""
    v = [ln for ln in runner.split("\n") if ln.startswith("  crs=$(sed -n 's/^chunk_class P1WIN")]
    assert len(v) == 1 and v[0].endswith("| head -1)"), v
    return v[0]


def sed_cross(crs, win_text):
    with tempfile.TemporaryDirectory(prefix="r428crs_") as t:
        tp = posix(t)
        os.mkdir(os.path.join(t, "chunkwin"))
        with open(os.path.join(t, "chunkwin", "win.txt"), "w", newline="\n") as fh:
            fh.write(win_text)
        txt, _exe = bash("#!/bin/bash\nD=" + tp + "\n" + crs + "\necho \"SELFTEST_CRS=$crs\"\n")
    v = [ln for ln in txt.split("\n") if ln.startswith("SELFTEST_CRS=")]
    assert len(v) == 1, txt
    return v[0][len("SELFTEST_CRS="):]


def main():
    assert len(TAGS) == 42 and len(LOADED) == 21, (len(TAGS), len(LOADED))
    assert len(GATES) == 9 and GATES[0] == "MXFORM", GATES
    runner = RUNNER.read_bytes().decode("utf-8")
    assert "\r" not in runner, "a CR byte in the emitted runner"
    assert base._md5_file(RUNNER) == RUNNER_MD5, "the emitted runner drifted from its pin"
    print("ARM A: the extractions from {} (md5 {})".format(RUNNER.name, RUNNER_MD5))
    # ---- ARM A: the as-run identity
    ship = SHIP.read_bytes().decode("utf-8")
    assert "\r" not in ship and base._md5_file(SHIP) == SHIP_MD5, "the emitted ship drifted"
    assert ship.count("RUNNER_MD5={}\n".format(RUNNER_MD5)) == 1, "the ship's runner pin"
    assert ship.count('"$RIG:/root/build/r428_genfix_mxrt_p74t.sh"') == 1, "the ship's launch-path copy"
    assert runner.count("RUNNER_SH=/root/build/r428_genfix_mxrt_p74t.sh") == 1, "the runner's launch path"
    print("  A0 runner + ship      md5 {} == the ship's pin; the launch path one seat in each".format(
        RUNNER_MD5))
    # the heredoc bodies carry ONE blank line before the terminator (the
    # authoring constants end in a newline; the token seat adds its own)
    mx_py = heredoc(runner, "mx_census_all() {")
    assert mx_py == sb.MX_PY + "\n", "the embedded mx census reader != the authoring constant"
    print("  A1 mx census heredoc   lines={} == r428_shell_blocks.MX_PY + the blank terminator line"
          .format(mx_py.count("\n")))
    mx_main = span(runner, "# ==================== THE MX CENSUS (r428", 'echo "R428_MX_END ')
    assert mx_main == gs.MX_MAIN28[1:], "the embedded mx gate block != the authoring constant"
    assert not re.search(r"^[ \t]+\+", mx_main, re.M), "a stray + continuation survived the join"
    for g in GATES:
        assert mx_main.count("R428_C_{}_OK".format(g)) == 1, g
        assert mx_main.count("R428_C_{}: FAIL".format(g)) == 1, g
    assert mx_main.count("GATE_FAIL=$((GATE_FAIL+1))") == len(GATES), "every gate owns one GATE_FAIL arm"
    assert mx_main.count("R428_MX_END") == 1
    assert "R427_C_MX" not in runner, "an r427 gate id survived"
    assert mx_main.count("R428_C_MXPOSMAM (RECORDED, never a gate") == 1, "the mam position term is recorded"
    print("  A2 mx gate block       lines={} == the joined r428_gen_splice.MX_MAIN28; {} gates x (OK + FAIL)"
          .format(mx_main.count("\n"), len(GATES)))
    oracle = heredoc(runner, "oracle_read() {")
    assert oracle == ORACLE_V2.read_bytes().decode("utf-8") + "\n", \
        "the embedded oracle v2 != the tracked r427_oracle_v2.py"
    assert base._md5_file(ORACLE_V2) == ORACLE_MD5, "the tracked oracle v2 drifted from its pin"
    oracle = oracle[:-1]  # the tracked bytes: what ARM D executes and what the bank pins
    print("  A3 oracle v2 heredoc   lines={} == the tracked r427_oracle_v2.py + the blank terminator line"
          .format(oracle.count("\n") + 1))
    vf = span(runner, "vfield() {", "}")
    assert vf.count("\n") == 3 and vf.endswith("}\n"), vf
    print("  A4 vfield              the 3-line term reader extracted")
    wrap = span(runner, '  v=$(grep -m1 "^battery_verdict ', "}")
    assert wrap.endswith("  esac\n}\n"), wrap[-80:]
    wrap = wrap[:-2]  # the function's own closing brace is not the tail's
    for term, n in (("R428_BAT_NONVACUOUS", 2), ("R428_BAT_SIGNATURE", 2), ("R428_BAT_ISO", 1),
                    ("R428_BAT_RATE", 1), ("R428_BAT_NATIVE_DET", 1), ("R428_BAT_LOADED_DET", 1),
                    ("R428_BAT_CONTRACT_OK", 1), ("R428_BAT_CONTRACT: FAIL", 1)):
        assert wrap.count(term) == n, (term, wrap.count(term))
    assert wrap.count("GATE_FAIL=$((GATE_FAIL+1))") == 3, "NONVACUOUS + SIGNATURE + CONTRACT arms"
    # the retired text: a 4/4-vs-0/4 isolation is a deterministic loaded-CONTENT class
    assert ("ISOLATION-CONVICTED = the R*L repeats degenerate 4/4 loaded and 0/4 native "
            "[a deterministic loaded-content class]") in wrap
    assert "[a deterministic loaded-content defect]" not in runner, "the r427 defect text survived"
    print("  A5 battery gate wrapper lines={} == battery_cell's census tail; 3 GATE_FAIL arms; "
          "the restated isolation text".format(wrap.count("\n")))
    w14b = span(runner, "# ---- W14 stop (owns host port 8000; stopped, never killed) ----",
                'echo "R428_W14_STOPPED ')
    assert w14b == gt._ids(gt27.W14_STOP_BLOCK), "the embedded W14 stop != the r427 constant (ids moved)"
    identb = span(runner, "# r427: THE IDENTITY GATE IS A HARD STOP", '  echo "R428_C_IDENTITY: FAIL', 1)
    assert identb == gt._ids(gt27.IDENTITY_BLOCK), "the embedded identity gate != the r427 constant (ids moved)"
    for blk, what in ((w14b, "the W14 stop"), (identb, "the identity gate")):
        assert not re.search(r"^[ \t]+\+", blk, re.M), what
        assert "GATE_FAIL" not in blk, what + " must STOP the leg, never count it"
    assert (w14b.count("exit 1"), identb.count("exit 1")) == (3, 1), "3 + 1 hard stops"
    print("  A6 W14 stop + identity   lines={} + {} == the r427_gen_text constants with the ids moved; "
          "3 + 1 hard stops, zero GATE_FAIL arms".format(w14b.count("\n"), identb.count("\n")))
    # the chunk reader: the crossing-step class + the ledger echo
    chunk_py = heredoc(runner, "chunk_read() {")
    for needle, n in (("def mtail(lines):", 1), ("exp3 = exp + collections.Counter({(\"mam\", P): 1})", 1),
                      # the NA init + the UNREAD branch's own reset
                      ("cross = \"NA\"", 2), ("cross = \"SKIP\" if kind == \"plan\" else \"NA\"", 1),
                      ("cross = \"LAND\"", 1), ("cross = \"SPLIT\"", 1), ("cross = \"OTHER\"", 1),
                      ("mam3={} mtail={} cross={}", 1)):
        assert chunk_py.count(needle) == n, (needle, chunk_py.count(needle))
    assert runner.count(gt.LEDGER_NEW) == 1 and "| lineage=${RTLG:-lineage=NA} |" not in runner, \
        "the ledger echo"
    print("  A7 chunk reader        lines={} == the crossing-step ladder (NA / SKIP / LAND / SPLIT / OTHER) "
          "+ the ledger echo fixed".format(chunk_py.count("\n")))
    # the mx preflight: the RSMD gate + the runner mount + the operand INSIDE -c
    assert gt.RSMD_GATE in runner, "the RSMD gate"
    assert runner.count(gt.MX_MOUNT_NEW) == 1, "the runner mount"
    assert runner.count(gt.MX_OPERAND_NEW) == 1, "the mx operand line"
    mxcmd = [ln for ln in runner.split("\n") if ln.startswith("  'SP=") and "/tmp/mx.py --overlay" in ln]
    assert len(mxcmd) == 1 and mxcmd[0].count("'") == 8, [ln.count("'") for ln in mxcmd]
    assert base._md5_file(MXPROOF) == gs.MXPROOF_MD5, "the mx proof drifted from its pin"
    mxsrc = MXPROOF.read_bytes().decode("utf-8")
    assert 'OK = "R428_MXPROOF_OK"' in mxsrc and "--runner /tmp/runner.sh --runner-md5 " in mxsrc
    print("  A8 mx preflight        the RSMD gate + the runner mount + the operand INSIDE -c (8 quotes); "
          "r428_mxproof.py md5 {}".format(gs.MXPROOF_MD5))

    # ---- ARM B: the census (the EXTRACTED reader, host python)
    census = {}
    with tempfile.TemporaryDirectory(prefix="r428mx_") as d:
        for name, make in CASES:
            sub = os.path.join(d, name)
            os.mkdir(sub)
            windir, serve = materialize(sub, make())
            census[name] = run_census(mx_py, windir, serve)
            got = gate_line(census[name])
            w = want_line(DELTA[name])
            print("  B {} {}".format(name, got[len("mx_gate "):]))
            assert got == w, "\nGOT  " + got + "\nWANT " + w
    # THE REAL BANK: the true census through the prefix law
    assert base._md5_file(R427 / "serveC_afterbat.log") == BANK_SERVE_MD5, "the banked serve log drifted"
    assert base._md5_file(R427 / "mx_census.txt") == BANK_CENSUS_MD5, "the banked as-run census drifted"
    assert len(os.listdir(R427 / "bat" / "win")) == 42, "the banked window set"
    census["bank"] = run_census(mx_py, str(R427 / "bat" / "win"), str(R427 / "serveC_afterbat.log"))
    got = gate_line(census["bank"])
    boot = [ln for ln in census["bank"].split("\n") if ln.startswith("mx_boot ")]
    assert len(boot) == 1 and boot[0].startswith(BANK_BOOT), boot[0][:400]
    print("  B bank {}".format(got[len("mx_gate "):]))
    assert got == BANK_GATE, "\nGOT  " + got + "\nWANT " + BANK_GATE
    # THE BLIND CONTROL: the r427 reader over the same bytes
    blind = {}
    with tempfile.TemporaryDirectory(prefix="r428mx0_") as d:
        windir, serve = materialize(d, healthy())
        blind["healthy"] = gate_line(run_census(sb27.MX_PY, windir, serve))
        assert blind["healthy"] == BLIND_GATE, blind["healthy"]
        # over the BARE form the r427 reader reads fully -- its own healthy want
        sub = os.path.join(d, "bare")
        os.mkdir(sub)
        windir, serve = materialize(sub, bare(healthy()))
        got = gate_line(run_census(sb27.MX_PY, windir, serve))
        w = "mx_gate " + " ".join("{}={}".format(k, v) for k, v in st27.WANT["healthy"])
        assert got == w, "\nGOT  " + got + "\nWANT " + w
    blind["bank"] = run_census(sb27.MX_PY, str(R427 / "bat" / "win"), str(R427 / "serveC_afterbat.log"))
    banked = (R427 / "mx_census.txt").read_bytes().decode("utf-8")
    bank_gate = [ln for ln in banked.split("\n") if ln.startswith("mx_gate ")]
    assert len(bank_gate) == 1 and bank_gate[0] == BLIND_GATE, bank_gate
    assert gate_line(blind["bank"]) == bank_gate[0], "the r427 reader over the bank != the bank's own line"
    bank_boot = [ln for ln in banked.split("\n") if ln.startswith("mx_boot ")]
    my_boot = [ln for ln in blind["bank"].split("\n") if ln.startswith("mx_boot ")]
    assert len(bank_boot) == 1 and len(my_boot) == 1 and bank_boot[0] == my_boot[0], (bank_boot, my_boot)
    print("  B blind control  r427 reader: healthy 0 of 68 read; bare 42 loads; the bank's own as-run "
          "mx_gate + mx_boot lines BYTE-EQUAL ({} of 2392 read)".format(
              field(bank_gate[0], "lwin0") and "0"))
    print("ARM B: R428_MXCENSUS_SELFTEST_OK arms=9 (7 synthetic + the real bank + the blind control, "
          "every term exact)")

    # ---- ARM C: the gate block under real bash
    exe = ""
    for name, _make in CASES + (("bank", None),):
        ok, bad, n, txt, exe, end = run_mx_gates(vf, mx_main.rstrip("\n"), census[name])
        w_ok, w_bad, w_n = GATE_WANT[name]
        assert (ok, bad, n) == (w_ok, w_bad, w_n), (name, ok, bad, n)
        print("  C {} ok={} bad={} gate_fail={}".format(name, ",".join(ok) or "-", ",".join(bad) or "-", n))
        if name == "mamgeo":
            # THE RESTATEMENT: the mam position term recorded, MXPOS idx-scoped HOLDING
            assert ("R428_C_MXPOSMAM (RECORDED, never a gate: mam loads pos=1 0 pos=0 1 posunk 0 "
                    "over the loaded windows; mam stores start=0 3 start>0 1 whole-log") in txt, txt[-600:]
        if name == "broken":
            assert "miss=1" in txt and "empty=1" in txt and "posm_idx=1" in txt, "each defect named"
        if name == "unreadable":
            assert "posk_idx=0" in txt and "UNREADABLE on this leg" in txt, \
                "posk=0 must read UNREADABLE, never a green"
        if name == "stray":
            need = ("R428_C_MXFORM: FAIL (stray=2", "mx_stray L2 [r427mx] frobnicate tier=idx",
                    "mx_stray N1 (Worker_TP0 pid=1) [r427mx] store tier=idx si=2")
            for needle in need:  # each stray line named with ONE prefix stripped
                assert needle in txt, (needle, txt[-400:])
        if name in MXV_WANT:
            assert end.endswith(" " + MXV_WANT[name]), end
    print("ARM C: R428_MXMAIN_SELFTEST_OK arms=8 gates={} under {}".format(len(GATES), exe))

    # ---- ARM D + ARM E: the oracle v2 (the EXTRACTED heredoc, host python) and the
    # battery gate wrapper over its own output
    with tempfile.TemporaryDirectory(prefix="r428orc_") as tmp:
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
                with tempfile.TemporaryDirectory(prefix="r428bat_") as b:
                    cen, man = battery(b, **kw)
                    rc, v, out = run_oracle(op, cen, man)
            assert (rc, field(v, "contract")) == (want_rc, want_cls), (rc, v[:200])
            assert field(v, term[0]) == term[1], (label, v[:240])
            print("  D {} rc={} ({}={})".format(label, rc, term[0], term[1]))
            got, n, txt = run_wrapper(vf, wrap, out)
            assert (got, n) == WRAP_WANT[want_cls], (label, got, n, txt[-400:])
            if want_cls == "ISOLATION-CONVICTED":
                assert "R428_BAT_ISO loaded=4/4 degenerate native=0/4 degenerate" in txt, txt[-400:]
            if want_cls == "SIGNATURE-BROKEN":
                assert "R428_BAT_SIGNATURE: FAIL (sigbad=N1" in txt, txt[-400:]
            print("  E {} wrapper gate_fail={} (contract {} / signature {} / nonvacuous {})".format(
                label, n, "OK" if got[0] else "FAIL", "OK" if got[2] else "FAIL",
                "full" if got[4] else "FAIL"))
    print("ARM D+E: R428_BATORACLE_SELFTEST_OK arms={} (the oracle classes x the wrapper's own markers)"
          .format(len(ORACLE_WANT)))

    # ---- ARM F: THE LAUNCH-CHAIN HARDENING under a stubbed docker (the exact
    # emitted bytes; the hard stops must be able to return 1 -- no rc assert)
    exe = base._bash_exe()
    for label, start, end, pf, marker, ok_echo, tail, var in PROOFS:
        blk = span(runner, start, end, 1)
        # each block = its md5 gate(s) + the docker command + the grep gate:
        # every top-level if closes in its own fi, the last line the gate's
        assert blk.endswith("fi\n") and blk.count("\nif ") == blk.count("\nfi\n"), "the block's if/fi balance"
        with tempfile.TemporaryDirectory(prefix="r428f1_") as t:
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
            assert rc2 == 1 and refused in txt2 and ok_echo not in txt2 and "SELFTEST_RC=0" not in txt2, \
                txt2[-400:]
            if var == "RSMD":
                # THE r428 OPERAND LAW: the runner operands ride INSIDE the -c
                # string (after the closing quote they would be bash -c
                # positional parameters -- the proof would run with no runner)
                assert len(argv) == 17, argv
                for mnt in (posix(str(Path(t, "mx.py"))) + ":/tmp/mx.py:ro",
                            posix(str(Path(t, "ov.py"))) + ":/tmp/ov.py:ro",
                            posix(str(Path(t, "r424.py"))) + ":/tmp/r424.py:ro",
                            posix(str(Path(t, "runner.sh"))) + ":/tmp/runner.sh:ro"):
                    assert argv.count(mnt) == 1, (mnt, argv)
                op = argv[-1]
                for part in ("--overlay /tmp/ov.py --overlay-md5 " + md5["OVERLAY_DET"],
                             " --r424 /tmp/r424.py --r424-md5 " + md5["R424_DET"],
                             " --adapter $SP/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py --adapter-md5 "
                             + md5["KIT_MD5"], " --runner /tmp/runner.sh --runner-md5 "):
                    assert op.count(part) == 1, (part, op[-400:])
                assert op.startswith("SP=/opt/venv/lib/python3.12/site-packages; "), op[:80]
                # the RSMD refusal twin: the launch-path runner absent
                with tempfile.TemporaryDirectory(prefix="r428f3b_") as t2:
                    pre2, _m2 = proof_vars(t2, runner_name="absent.sh", make_runner=False)
                    rc3, txt3, calls3 = stub_run(t2, pre2 + blk, marker)
                    assert rc3 == 1 and calls3 == [] and MX_OK not in txt3 and "SELFTEST_RC=0" not in txt3
                    assert "R428_MXPROOF: REFUSED (the launch-path runner" in txt3, txt3[-400:]
                # the md5 refusal twin: a foreign proof never reaches docker
                with tempfile.TemporaryDirectory(prefix="r428f3c_") as t2:
                    pre2, _m2 = proof_vars(t2)
                    rc4, txt4, calls4 = stub_run(t2, pre2 + "MXPROOF_MD5=" + "0" * 32 + "\n" + blk, marker)
                    assert rc4 == 1 and calls4 == [] and "R428_MXPROOF: REFUSED (mx proof=" in txt4, txt4[-400:]
        print("  {} ONE -c operand (…{}), the host OK echo, the proof ON the host, the tail -3; "
              "refusal twin rc=1".format(label, argv[-1][-22:]))
    print("ARM F1-F3: R428_PROOFBLOCK_SELFTEST_OK arms={} under {} (F3: 17 argv elements, the runner "
          "mounted, the operands inside; the RSMD + md5 refusal twins)".format(len(PROOFS), exe))

    mxw = span(runner, "MXMD=$(md5sum \"$MXPROOF\"", "# THE VEHICLE is the r420 leg's")
    assert mxw.count("docker stop radiance-test") == 1, "the span must carry the W14 stop"
    assert mxw.rstrip("\n").endswith("ONE ADDITION: the probe derives from"), mxw[-120:]
    for label, prefix, case, want_rc, needle, witness, want_calls in W14_CASES:
        with tempfile.TemporaryDirectory(prefix="r428f2_") as t:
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
    print("ARM F4-F7: R428_W14STOP_SELFTEST_OK arms={} (the stop is a GATE: three FAIL arms + the clean stop)"
          .format(len(W14_CASES)))

    for label, case, want_rc, needle, want_calls in ID_CASES:
        with tempfile.TemporaryDirectory(prefix="r428f3_") as t:
            pre, _md5 = proof_vars(t)
            rc, txt, calls = stub_run(t, pre + "CNAME=arc-p74t\nSERVED=qwen4-35b-a3b-fp8\n" + identb, "x", **case)
            assert rc == want_rc and needle in txt, (label, rc, txt[-400:])
            assert calls == want_calls, (label, calls)
            assert ("SELFTEST_RC=0" in txt) == (want_rc == 0), (label, txt[-200:])
        print("  {} rc={} docker_calls={}".format(label, rc, ",".join(c[0] for c in calls) or "-"))
    print("ARM F8-F10: R428_IDENTITY_SELFTEST_OK arms={} (a health-200 from ANY OTHER server stops the leg)"
          .format(len(ID_CASES)))

    # THE RED CONTROL: the banked attempt-1 runner -- the launch that measured
    # W14's engine -- under the SAME stubs, W14 still up (the incident's own
    # precondition): the conviction is the incident's own signature
    att1 = ATT1.read_bytes().decode("utf-8")
    assert base._md5_file(ATT1) == ATT1_MD5, "the banked attempt-1 runner drifted from its as-run md5"
    att1_span = span(att1, "MXMD=$(md5sum \"$MXPROOF\"", "# THE VEHICLE is the r420 leg's")
    assert att1_span.count("docker stop radiance-test") == 1, "the attempt-1 span carries the W14 stop"
    with tempfile.TemporaryDirectory(prefix="r428f4_") as t:
        pre, _md5 = proof_vars(t)
        rc, txt, calls = stub_run(t, pre + att1_span, MX_MARK27, STUB_W14_UP="1")
        argv = calls[0] if calls else []
        i = argv.index("-c") if "-c" in argv else -1
        extra = argv[i + 2:] if i >= 0 else []
        script_lines = len(argv[i + 1].split("\n")) if i >= 0 else 0
        convicted = (rc == 0 and "SELFTEST_RC=0" in txt       # the leg RAN ON: no refusal, no stop
                     and MX_OK27 not in txt                  # the host never ran its OK echo
                     and W14_STOP_OK not in txt              # nor the stop confirmation
                     and "R427_W14_STOPPED " not in txt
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
    # the quote census itself: the r427 emitted mx line 6, the attempt-1 7, the r428 8
    q27 = [ln.count("'") for ln in (HERE / "r427_degrate_mxrt_p74t.sh").read_bytes().decode("utf-8")
           .split("\n") if ln.startswith("  'SP=") and "/tmp/mx.py --overlay" in ln]
    assert q27 == [6], q27
    print("  F12 quote_law   attempt-1: {}".format([r.split("] ")[1] for r in rep_att if "violations" in r][0]))
    print("                  emitted  : {}".format([r.split("] ")[1] for r in rep_new if "violations" in r][0]))
    print("                  the mx operand line: r427 emitted 6 quotes, attempt-1 7, r428 8 (even)")
    print("ARM F: R428_LAUNCHCHAIN_SELFTEST_OK arms=12 (3 proof blocks + 4 W14-stop cases + 3 identity cases "
          "+ the attempt-1 red control + the quote-law twin)")

    # ---- ARM G: the chunk reader over the REAL captures (both crossing classes)
    for rel, md5w in ((R427_WIN[0], R427_WIN[2]), (R427_WIN[1], R427_WIN[3]), (R427_PRE[0], R427_PRE[1]),
                      (R427_LOAD[0], R427_LOAD[1]), (R426_WIN[0], R426_WIN[2]), (R426_WIN[1], R426_WIN[3]),
                      (R426_LOAD[0], R426_LOAD[1])):
        assert base._md5_file(ROOT / rel) == md5w, rel
    g = {}
    g["land"] = run_chunk(chunk_py, ["P1WIN=plan:{}:{}".format(R427_WIN[0], R427_WIN[1])], str(ROOT))
    assert class_line(g["land"]) == LAND, class_line(g["land"])
    print("  G1 the r427 releg  {}".format(class_line(g["land"])[len("chunk_class P1WIN "):]))
    g["skip"] = run_chunk(chunk_py, ["P1WIN=plan:{}:{}".format(R426_WIN[0], R426_WIN[1])], str(ROOT))
    assert class_line(g["skip"]) == SKIP, class_line(g["skip"])
    print("  G2 the r426 leg    {}".format(class_line(g["skip"])[len("chunk_class P1WIN "):]))
    g["pre"] = run_chunk(chunk_py, ["PRE=pre:" + R427_PRE[0]], str(ROOT))
    assert class_line(g["pre"]) == PRE, class_line(g["pre"])
    print("  G3 the pre window  {}".format(class_line(g["pre"])[len("chunk_class PRE "):]))
    for rel in (R427_LOAD[0], R426_LOAD[0]):
        out = run_chunk(chunk_py, ["load:" + rel], str(ROOT))
        assert out.rstrip("\n") == LOADT, out
    print("  G4 the load depth  {} (both legs)".format(LOADT))
    # the RX of the reader itself (extracted from the heredoc) names the mam lines
    rx_line = [ln for ln in chunk_py.split("\n") if ln.startswith("RX = re.compile(")]
    assert len(rx_line) == 1
    ns_rx = {"re": re}
    exec(compile(rx_line[0], "RX", "exec"), ns_rx)
    RX = ns_rx["RX"]
    ANSI = re.compile(r"\x1b\[[0-9;]*m")

    def mam_rows(path):
        rows = []
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        for i, ln in enumerate(text.split("\n")):
            m = RX.search(ANSI.sub("", ln))
            if m:
                bpt = float(m.group(6)) * 1e9 / int(m.group(4))
                rows.append((i, int(m.group(1)), "idx" if bpt < 1000 else ("attn" if bpt < 10000 else "mam")))
        return rows

    with tempfile.TemporaryDirectory(prefix="r428chk_") as t:
        lines27 = (ROOT / R427_WIN[0]).read_text(encoding="utf-8", errors="replace").split("\n")
        rows = mam_rows(ROOT / R427_WIN[0])
        w0mam = [i for i, w, tier in rows if w == 0 and tier == "mam"]
        assert len(w0mam) == 3, w0mam  # the LAND class: 3 mamba stores per worker
        # SPLIT: worker 0 alone drops its LAST mamba store -> the plan; worker 1 keeps the landing
        with open(os.path.join(t, "split.log"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(ln for i, ln in enumerate(lines27) if i != w0mam[-1]))
        with open(os.path.join(t, "rec.out"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write((ROOT / R427_WIN[1]).read_text(encoding="utf-8", errors="replace"))
        out = run_chunk(chunk_py, ["P1WIN=plan:split.log:rec.out"], t)
        v = class_line(out)
        assert " DRIFT " in v and v.endswith(" cross=SPLIT") and " stored=21 " in v and " mam3=1 " in v, v
        print("  G5 SPLIT synthetic {}".format(v[len("chunk_class P1WIN "):]))
        # OTHER: the r426 capture loses one worker-1 idx line -> neither twin
        lines26 = (ROOT / R426_WIN[0]).read_text(encoding="utf-8", errors="replace").split("\n")
        rows26 = mam_rows(ROOT / R426_WIN[0])
        w1idx = [i for i, w, tier in rows26 if w == 1 and tier == "idx"]
        assert w1idx, "the r426 capture carries worker-1 idx lines"
        with open(os.path.join(t, "other.log"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(ln for i, ln in enumerate(lines26) if i != w1idx[0]))
        with open(os.path.join(t, "rec26.out"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write((ROOT / R426_WIN[1]).read_text(encoding="utf-8", errors="replace"))
        out = run_chunk(chunk_py, ["P1WIN=plan:other.log:rec26.out"], t)
        v = class_line(out)
        assert " DRIFT " in v and v.endswith(" cross=OTHER"), v
        print("  G6 OTHER synthetic {}".format(v[len("chunk_class P1WIN "):]))
    # the chunk_gate seat: its own sed over the reader's own output
    crs = crs_seat(runner)
    for key, want in (("land", "LAND"), ("skip", "SKIP")):
        got = sed_cross(crs, g[key])
        assert got == want, (key, got)
    # the seat reads P1WIN lines only: the PRE window leaves it EMPTY -- the
    # gate's own ${crs:-NA} default, never a sed match
    assert sed_cross(crs, g["pre"]) == "", "the crs seat must read P1WIN only"
    print("  G7 the crs sed seat LAND / SKIP over the reader's own lines (the PRE window: empty -> ${crs:-NA})")
    print("ARM G: R428_CHUNKREAD_SELFTEST_OK arms=7 (the EXACT-LANDING + SKIP-OVER crossing classes on the "
          "real captures, PRE, the 11-page load depth x2, SPLIT, OTHER, the sed seat)")

    # ---- ARM H: THE PREFIX COUPLING on the host (the image's own prefixer)
    assert base._md5_file(FIXTURE) == FIXTURE_MD5 and "\r" not in FIXTURE.read_bytes().decode("utf-8")
    assert base._md5_file(LOG7) == LOG7_MD5
    log7 = LOG7.read_bytes().decode("utf-8")
    for needle in ("IMPORT_OK secs=5.1 file=/opt/venv/lib/python3.12/site-packages/vllm/utils/system_utils.py "
                   "md5=03fbcb99e68dac3619abb41050633df7 lines=333", "ENV module False 'auto'",
                   "PREFIX_BYTES '\\x1b[0;36m' '\\x1b[0;0m'"):
        assert needle in log7, needle
    print("  H0 the fixture md5 {} == the extracted _add_prefix; logform7: the image's own module imported "
          "in-transient, the prefix bytes measured".format(FIXTURE_MD5))
    global PFX_NS
    PFX_NS = {"__name__": "fixture"}
    exec(compile(FIXTURE.read_bytes().decode("utf-8"), FIXTURE.name, "exec"), PFX_NS)
    with tempfile.TemporaryDirectory(prefix="r428pfx_") as d:
        for name, make in CASES[:3]:
            sub = os.path.join(d, name)
            os.mkdir(sub)
            windir, serve = materialize(sub, make(), via="prefixer")
            if name == "colored":
                assert b"\x1b[0;36m(Worker_TP1 pid=2)\x1b[0;0m " in Path(
                    os.path.join(windir, "P2.log")).read_bytes(), "the colored branch never fired"
            assert b"\r" not in Path(serve).read_bytes()
            out = run_census(mx_py, windir, serve)
            assert out == census[name], name + ": the prefixer's bytes read differently from the string twin"
            print("  H{} {} through the image's own prefixer: the census BYTE-EQUAL to the string twin"
                  .format(("1", "2", "3")[[c[0] for c in CASES[:3]].index(name)], name))
        # the r427 reader over the prefixer's own healthy bytes: 0 of 68
        os.mkdir(os.path.join(d, "h4"))
        windir, serve = materialize(os.path.join(d, "h4"), healthy(), via="prefixer")
        got = gate_line(run_census(sb27.MX_PY, windir, serve))
        assert got == BLIND_GATE, got
        print("  H4 the r427 reader over the prefixer's own bytes: {}".format(got[len("mx_gate "):][:60]))

    # ---- ARM I: the [p41c] wrap-live lines in three banked serve logs
    ansi = re.compile(r"\x1b\[[0-9;]*m")
    live = re.compile(r"\(Worker_TP\d pid=\d+\) \[p41c\] wrap live \(pid=\d+ bs=1152 gids=4\)")
    for path, md5w in P41C:
        assert base._md5_file(path) == md5w, path
        allp = [ansi.sub("", ln) for ln in path.read_bytes().decode("utf-8", "replace").split("\n")
                if "[p41c]" in ln]
        rows = [r for r in allp if "wrap live" in r]
        assert len(rows) == 2 and all(live.search(r) for r in rows), (path.name, rows)
        # every [p41c] line accounted: the wrap-live pair + the snap-glue pair, zero _warn
        assert len(allp) == 4 and not any("_warn" in r for r in allp), (path.name, allp)
        assert all(re.search(r"\[p41c\] mamba_hybrid snap glue installed \(pid=\d+\)$", r)
                   for r in allp if r not in rows), (path.name, allp)
        print("  I {} [p41c] wrap live x2 (both workers, bs=1152 gids=4) + the snap-glue pair, zero _warn"
              .format(next(p for p in path.parts if re.match(r"^\d{4}-\d\d-\d\d", p))))
    print("ARM I: R428_P41C_SELFTEST_OK arms=3 (the wrap live on both workers in three serve logs)")
    print("R428_GATES_SELFTEST_OK A8 B9 C8 D4 E4 F12 G7 H4 I3 (runner md5 " + RUNNER_MD5
          + ", oracle v2 md5 " + ORACLE_MD5 + ", attempt-1 md5 " + ATT1_MD5 + ", bank serve md5 "
          + BANK_SERVE_MD5 + ")")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
