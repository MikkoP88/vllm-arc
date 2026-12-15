#!/usr/bin/env python3
"""r429_gates_selftest.py -- THE KVTAG LADDER's gates over SYNTHETIC corpora
+ the REAL banked proof outputs, executed from the EMITTED bytes (THE AS-RUN
IDENTITY LAW: every reader and gate block is EXTRACTED from
tools/ar/r429_kvtag_ladder_p74t.sh -- the bytes the ship moves -- never
re-read from the authoring set; each extraction is asserted byte-equal to
its authoring constant, so the derived file, the authoring set and this
test all agree).

  ARM A  the extractions + the pins: the kvtag census heredoc ==
         r429_shell_blocks.KV_PY (THE ROLE-SYMMETRY TERM included), the
         kvtag gate block == KV_MAIN [EIGHT gates], the boot gate ==
         KV_BOOT_BLOCK, the carried mx census + gate block + vfield, the
         four hardened proof greps, the nine vehicle pins == the tracked
         bytes they name (runner + ship), THE SERVE CHAIN replayed from
         tracked bytes (r372 -> r383 -> r386 -> r429) == the runner's /
         ship's / wrapper's serve pins
  ARM B  THE KVTAG CENSUS (the EXTRACTED reader, host python) over the
         synthetic corpora -- HEALTHY / COLORED / BARE + one defect twin per
         gate term -- the kvtag_gate + kvtag_boot lines exact against
         hand-derived wants; THE RED CONTROLS (the mx census over the kvtag
         corpus reads 0; the kvtag census over an mx corpus reads 0); the
         mode refusal
  ARM C  THE GATE BLOCK (the exact emitted bytes) under REAL bash over the
         same censuses: the OK/FAIL sets + GATE_FAIL + the R429_TAG_END KTV
  ARM D  THE BOOT GATE (the exact emitted bytes) under REAL bash with a
         stubbed docker over synthetic ENGINE logs
  ARM E  THE FOUR PROOF BLOCKS (the exact emitted bytes) under REAL bash
         with a stubbed docker: the mounts in order, the operands INSIDE
         the -c string, every md5 refusal twin, the marker refusal twin
  ARM F  THE HARDENED GREPS over the three REAL banked proof outputs (the
         r428 leg: md5-pinned) + a synthetic tag output + the reds
  ARM G  THE SERVE DELTA: the tool itself (a host subprocess over the
         replayed r386 bytes + its refusal twins; its own bash -n rollback
         arm is unreachable from this host -- it needs a failing bash BINARY
         and the wrapper's rollback below is the same copy), then the
         WRAPPER and the SHIP end-to-end under THE RIG SIMULATOR (ssh / scp
         / git stubs over a local mirror of the rig's filesystem -- the
         REAL delta tool runs on the mirror; every refusal arm, the
         rollback path, the swallowed-marker recovery)
  ARM H  THE PREFIX COUPLING on the host: the image's own
         system_utils._add_prefix writes the corpora -- the census reads
         each BYTE-EQUAL to ARM B's string-built twin

No engine, no GPU, no network: a pre-rig record, printed as
R429_GATES_SELFTEST_OK. Run from any cwd (every path is HERE-relative).
"""
import contextlib
import hashlib
import io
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
import r428_gates_selftest as st28  # noqa: E402  (the r428 harness + the mx corpus: the red control's input)
import r428_shell_blocks as sb28  # noqa: E402  (MX_PY: the carried mx census -- the red control)
import r429_gen_splice as gs  # noqa: E402  (the serve-chain replay helpers + the typed serve pins)
import r429_make_runner as mr  # noqa: E402  (MX_MAIN29: the carried mx gate block)
import r429_serve_delta as d429  # noqa: E402  (the delta tool's own regions + pin: the replay's last stage)
import r429_shell_blocks as sb  # noqa: E402  (KV_PY / KV_MAIN / KV_BOOT_BLOCK / KV_GATES)

span, heredoc, posix, bash, gate_fail, field = (st28.span, st28.heredoc, st28.posix, st28.bash, st28.gate_fail,
                                               st28.field)
ROOT = HERE.parents[1]
RUNNER = HERE / "r429_kvtag_ladder_p74t.sh"
RUNNER_MD5 = "47668b9e3e75438b5ffc093ef2166f8e"
SHIP = HERE / "r429_ship_kvtag.sh"
SHIP_MD5 = "2d97822869ace914d5952bbe49e93b48"
WRAP = HERE / "r429_serve_delta.sh"
WRAP_MD5 = "b2142b2a244de16c6f95e32e4a9706bb"
DELTA_TOOL = HERE / "r429_serve_delta.py"  # the serve-delta tool itself (not the per-case DELTA dict below)
DELTA_MD5 = "b9d909a31755329844576d1a01b6ce8a"
SERVE_R386 = "c02fa7a2ea0b999eb6c74b3316e53ecc"
SERVE_R429 = "24017a9544c43d3b0397e3003bfcdbd3"
FIXTURE = HERE / "r428_overlays" / "system_utils_add_prefix.py"
FIXTURE_MD5 = "4bf47b6bffaa317914c7224bc1ef31e9"
IMG = "vllm-arc:v0.30.0-b70-p74t"
LEGDIR = Path("root", "build", "p77_r429_kvtag_ladder")
# (the repo path, its pin, the runner's variable, the ship's variable) -- the
# nine vehicles the proofs + the leg bind: typed here, read from the tracked
# bytes, and carried by the emitted runner AND ship under their own names
VEHICLES = (
    ("tools/ar/r429_overlays/r429_kvtag_probe_det.py", "ea6156c4711f17c478417c97af0a713e", "OVERLAY_DET_MD5",
     "TAGOVERLAY_MD5"),
    ("tools/ar/r429_tagproof.py", "5f51503170439cb8aea0a65d21ea63a9", "TAGPROOF_MD5", "TAGPROOF_MD5"),
    ("vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py", "a7b3bbf6ac5d6f5270550bdc09dd444e", "ADAPTER_PATCH_MD5",
     "ADAPTER_MD5"),
    ("tools/ar/r427_overlays/r427_mxrt_probe_det.py", "52cef638be7e194a0e3baacf780c246f", "VEHICLE_DET_MD5",
     "MXOVERLAY_MD5"),
    ("tools/ar/r428_mxproof.py", "32b40915eda205fce5852e53a59de784", "MXPROOF_MD5", "MXPROOF_MD5"),
    ("tools/ar/r424_overlays/r424_rt_probe_det.py", "7efb846eb1563d9e356d0db29e038f2d", "R424_DET_MD5", "OVERLAY_MD5"),
    ("tools/ar/r416_overlays/r416_probe_det.py", "eb7a54157215e5c90bc9b72cd5237bbe", "R416_DET_MD5", "R416_MD5"),
    ("tools/ar/r420_probeproof_p74s.py", "c79136a8be650be7059fea1a45be73da", "PROOF_MD5", "PROOF_MD5"),
    ("tools/ar/r424_rtproof.py", "069a8539e39e6b353e17b43b3386c3db", "RTPROOF_MD5", "RTPROOF_MD5"),
)
# the ten files the ship moves (repo path -> the rig path, the ship's own
# source variable, its destination variable [None = the literal path]), in
# its own order
SHIPPED = (
    ("tools/ar/r424_overlays/r424_rt_probe_det.py", "/root/build/r424/r424_rt_probe_det.py", "OVERLAY", "DST"),
    ("tools/ar/r416_overlays/r416_probe_det.py", "/root/build/r424/r416_probe_det.py", "R416", "DST"),
    ("tools/ar/r420_probeproof_p74s.py", "/root/build/r424/r420_probeproof_p74s.py", "PROOF", "DST"),
    ("tools/ar/r424_rtproof.py", "/root/build/r424/r424_rtproof.py", "RTPROOF", "DST"),
    ("tools/ar/r427_overlays/r427_mxrt_probe_det.py", "/root/build/r427/r427_mxrt_probe_det.py", "MXOVERLAY",
     "DST427"),
    ("tools/ar/r428_mxproof.py", "/root/build/r428/r428_mxproof.py", "MXPROOF", "DST428"),
    ("tools/ar/r429_overlays/r429_kvtag_probe_det.py", "/root/build/r429/r429_kvtag_probe_det.py", "TAGOVERLAY",
     "DST429"),
    ("tools/ar/r429_tagproof.py", "/root/build/r429/r429_tagproof.py", "TAGPROOF", "DST429"),
    ("vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py", "/root/build/r429/vllm_v1_adapter.py", "ADAPTER", "DST429"),
    ("tools/ar/r429_kvtag_ladder_p74t.sh", "/root/build/r429_kvtag_ladder_p74t.sh", "RUNNER", None),
)
# the r428 leg's REAL proof outputs (the bank: the greps' real-bytes witnesses)
BANK = ROOT / "results" / "2026-12-14-p77-r428-genfix-mxrt" / "leg"
BANKED = (("probeproof.txt", "51ad4b99028d6bc0e2bc6ffc9de89bd3", "R420_PROBEPROOF_OK checks=42 fails=0"),
          ("rtproof.txt", "d91710ff584188ae0360cca9f67318c9", "R424_RTPROOF_OK checks=33 fails=0"),
          ("mxproof.txt", "13424b2554b2dbc4220053b6f8786909", "R428_MXPROOF_OK checks=52 fails=0"))
TAG_MARK = "R429_TAGPROOF_OK checks=47 fails=0"  # the tag proof's own (the preflight has not run yet)

# ---- ARM E: the four proof blocks (each its OWN forms, read from the
# emitted bytes): (the id, the label, the block's first line, its "did not
# reach" REFUSED output, the proof file, the marker the block greps, the
# host OK echo, the -c operand's tail, the md5 variable it ends on, the
# mounts in order [the prelude variable, the container path]) ----
PROOFS = (
    ("E1", "x.py -- the r420 vehicle proof", 'PMD=$(md5sum "$PROOF"',
     "R429_PROBEPROOF: REFUSED (the offline proof did not reach", "probeproof.txt",
     "R420_PROBEPROOF_OK checks=42 fails=0", "R429_PROBEPROOF_OK (the offline CPU proof GREEN",
     " --r416 /tmp/r416.py --r416-md5 ", "R416_DET",
     (("PROOF", "/tmp/x.py:ro"), ("OVERLAY_DET", "/tmp/ov.py:ro"), ("R416_DET", "/tmp/r416.py:ro"))),
    ("E2", "rt.py -- the rt registry proof", 'RTMD=$(md5sum "$RTPROOF"',
     "R429_RTPROOF: REFUSED (the rt proof did not reach", "rtproof.txt", "R424_RTPROOF_OK checks=33 fails=0",
     "R424_RTPROOF_OK (the rt registry's offline CPU proof GREEN", "--overlay /tmp/ov.py --overlay-md5 ",
     "OVERLAY_DET", (("RTPROOF", "/tmp/rt.py:ro"), ("OVERLAY_DET", "/tmp/ov.py:ro"))),
    ("E3", "mx.py -- the r428 mx registry proof", 'MXMD=$(md5sum "$MXPROOF"',
     "R429_MXPROOF: REFUSED (the mx proof did not reach", "mxproof.txt", "R428_MXPROOF_OK checks=52 fails=0",
     "R428_MXPROOF_OK (the mx registry's offline CPU proof GREEN", " --runner /tmp/runner.sh --runner-md5 ", "RSMD",
     (("MXPROOF", "/tmp/mx.py:ro"), ("VEHICLE_DET", "/tmp/ov.py:ro"), ("R424_DET", "/tmp/r424.py:ro"),
      ("ADAPTER_PATCH", "/tmp/adapter.py:ro"), ("RUNNER_SH", "/tmp/runner.sh:ro"))),
    ("E4", "tag.py -- the r429 tag proof", 'TAGMD=$(md5sum "$TAGPROOF"',
     "R429_TAGPROOF: REFUSED (the tag proof did not reach", "tagproof.txt", TAG_MARK,
     "R429_TAGPROOF_OK (THE KVTAG LADDER's offline CPU proof GREEN", " --runner /tmp/runner.sh --runner-md5 ",
     "RSMD",
     (("TAGPROOF", "/tmp/tag.py:ro"), ("OVERLAY_DET", "/tmp/ov.py:ro"), ("VEHICLE_DET", "/tmp/veh.py:ro"),
      ("ADAPTER_PATCH", "/tmp/adapter.py:ro"), ("RUNNER_SH", "/tmp/runner.sh:ro"))),
)
# the switch each proof names its mount by inside the -c operand (the proof's
# own file is named by the python invocation, not a switch)
SWITCH = {"/tmp/ov.py:ro": "--overlay /tmp/ov.py --overlay-md5 ",
          "/tmp/r416.py:ro": " --r416 /tmp/r416.py --r416-md5 ",
          "/tmp/r424.py:ro": " --r424 /tmp/r424.py --r424-md5 ",
          "/tmp/adapter.py:ro": " --adapter /tmp/adapter.py --adapter-md5 ",
          "/tmp/runner.sh:ro": " --runner /tmp/runner.sh --runner-md5 ",
          "/tmp/veh.py:ro": " --vehicle /tmp/veh.py --vehicle-md5 "}
# the md5 refusal twins per block: (the prelude variable to corrupt, the
# refusal output) -- the mx block's launch-path-runner gate is its own arm
MD5_TWINS = {
    "E1": (("PROOF_MD5", "R429_PROBEPROOF: REFUSED (proof="),),
    "E2": (("RTPROOF_MD5", "R429_RTPROOF: REFUSED (rt proof="),),
    "E3": (("MXPROOF_MD5", "R429_MXPROOF: REFUSED (mx proof="),
           ("R424_DET_MD5", "R429_MXPROOF: REFUSED (the r424 derivation source="),
           ("VEHICLE_DET_MD5", "R429_MXPROOF: REFUSED (the r427 vehicle="),
           ("ADAPTER_PATCH_MD5", "R429_MXPROOF: REFUSED (the r429-patched adapter=")),
    "E4": (("TAGPROOF_MD5", "R429_TAGPROOF: REFUSED (tag proof="),
           ("OVERLAY_DET_MD5", "R429_TAGPROOF: REFUSED (the r429 overlay="),
           ("VEHICLE_DET_MD5", "R429_TAGPROOF: REFUSED (the r427 vehicle="),
           ("ADAPTER_PATCH_MD5", "R429_TAGPROOF: REFUSED (the r429-patched adapter=")),
}
# (the prelude variable, its temp file) -- the <var>_MD5 pin of each is a gate
VEH_FILES = (("PROOF", "x.py"), ("OVERLAY_DET", "ov.py"), ("R416_DET", "r416.py"), ("RTPROOF", "rt.py"),
             ("MXPROOF", "mx.py"), ("R424_DET", "r424.py"), ("VEHICLE_DET", "veh.py"), ("ADAPTER_PATCH", "adapter.py"),
             ("TAGPROOF", "tag.py"))
MOUNT_NAME = dict(VEH_FILES) | {"RUNNER_SH": "runner.sh"}

TAGS = (["P1", "P2"] + ["L{}".format(n) for n in range(1, 11)] + ["N{}".format(n) for n in range(1, 11)]
        + ["LS{}".format(n) for n in range(1, 7)] + ["NS{}".format(n) for n in range(1, 7)]
        + ["R{}L".format(n) for n in range(1, 5)] + ["R{}N".format(n) for n in range(1, 5)])
LOADED = {"P2"} | {"L{}".format(n) for n in range(1, 11)} | {"LS{}".format(n) for n in range(1, 7)} \
    | {"R{}L".format(n) for n in range(1, 5)}
# the census's own iteration order: the loaded windows first, each set sorted
WIN_ORDER = sorted(LOADED | {t for t in TAGS if t not in LOADED}, key=lambda t: (t not in LOADED, t))
GATES = sb.KV_GATES

# ---- the synthetic kvtag registry corpus (a SPEC: every window + the serve
# log carry their lines and a prefix spec; the spec materializes either as
# concatenated bytes [ARM B] or THROUGH the image's own prefixer [ARM H]) ----
# prefix spec = ("plain", name, pid) | ("colored", name, pid) | ("bare",)
SIG = "v1,kv-fp8,dt-bf16,attn-L0G1Tfp8_e4m3,idx-L40Tuint8,mam-D0M0P0x0"
SIG2 = "v1,kv-fp8,dt-bf16,attn-L0G1Tfp8_e4m3,idx-L40Tfp8_e4m3,mam-D0M0P0x0"  # a worker that composed its own
# the patched adapter's logger lines: the tag MID-LINE (the vllm log record form)
ROLE = ("INFO 12-14 13:15:30 [vllm_v1_adapter.py:2587] [kvtag] role={} sig={} walk=chunk "
        "cache_dtype=fp8 model_dtype=bfloat16 attn_groups=1 idx_layers=1 mamba=0")
TRUE = "INFO 12-14 13:15:32 [vllm_v1_adapter.py:3911] [kvtag-true] sig={} engines=2 rows_eq=1 dt_ok=1"
ECORE = ("plain", "EngineCore_TP0", 900)
W0 = ("plain", "Worker_TP0", 962)
W1 = ("plain", "Worker_TP1", 1068)
W1C = ("colored", "Worker_TP1", 1068)
BARE = ("bare",)
KEY = "[kvkey] n=1 tag=1 lost=0"
STORE = "[kvop] op=store kn=8 kt=8 ku=0 ret=0 tag=1"
PFX = {"ns": None}  # ARM H sets it: the fixture module's namespace (its _add_prefix)

# the healthy serve log, ONE line per seat (the gate line's CONTENT terms
# come from this census -- the windows are its slices): the scheduler's
# role line under the EngineCore prefix, both workers' [kvwrap] installed
# (4/4) + [kvseedwrap] installed (5 seats), both worker role lines, both
# [kvtag-true] inventory lines, two keys + the KEYMAX CAP line, the lookup
# (EngineCore) + the retrieve (Worker_TP0) + the store (Worker_TP1 -- the OPS
# gate demands it), the hit, cap1-4 + THE CAP3 GET READBACK ON BOTH WORKERS
# (the D18 rank law: the CAPS gate demands both TP ranks' judged readback,
# ranks=2 -- one rank's line alone is the r430 bank's own RED class); the
# last line is the untagged noise every real log carries (filtered, counted
# nowhere)
I_SCHED, I_WRAP, I_SEED, I_WROLE, I_TRUE, I_KEY, I_CAP, I_LOOKUP, I_RETR, I_HIT, I_C3, I_C3B = (
    0, (1, 2), (3, 4), (5, 6), (7, 8), (9, 10), 11, 12, 13, 14, 17, 18)


def srv():
    return [
        (ROLE.format("scheduler", SIG), ECORE),
        ("[kvwrap] installed keys=1 ops=3 sm=2 conn=4/4 deferred=0 pid=962", W0),
        ("[kvwrap] installed keys=1 ops=3 sm=2 conn=4/4 deferred=0 pid=1068", W1),
        ("[kvseedwrap] installed seats=5 at=lmcache_v1.mdblend deferred=0 pid=962", W0),
        ("[kvseedwrap] installed seats=5 at=lmcache_v1.mdblend deferred=0 pid=1068", W1),
        (ROLE.format("worker", SIG), W0),
        (ROLE.format("worker", SIG), W1),
        (TRUE.format(SIG), W0),
        (TRUE.format(SIG), W1),
        ("[kvkey] n=60000 tag=1 lost=0", W0),
        ("[kvkey] n=60000 tag=1 lost=0", W0),
        ("[kvkey] CAP n=60000 kn=60003 kt=60003 ku=0", W0),
        ("[kvop] op=lookup kn=8 kt=8 ku=0 ret=1024 tag=1", ECORE),
        ("[kvop] op=retrieve kn=8 kt=8 ku=0 ret=1024 tag=1", W0),
        ("[kvhit] hit=1024 n=8", ECORE),
        ("[cap1] tier=idx blocks=8", W0),
        ("[cap2] obj=abc digest=deadbeef", W0),
        ("[cap3] judged=1 rt=1", W0),
        ("[cap3] judged=1 rt=1", W1),
        ("[kvop] op=store kn=8 kt=8 ku=0 ret=0 tag=1", W1),
        ("[cap4] tier=idx blocks=8", W1),
        ("INFO 12-14 13:15:33 [vllm_v1_adapter.py:400] init engine took 650 s", W0),
    ]


def healthy():
    return {"win": {tag: ([KEY, STORE], W0) for tag in TAGS}, "serve": srv()}


def colored(spec):
    # P2's lines + every Worker_TP1 serve line through the COLORED prefix (a
    # tty / VLLM_LOGGING_COLOR=1 worker)
    spec["win"]["P2"] = (spec["win"]["P2"][0], W1C)
    spec["serve"] = [(ln, W1C if ps == W1 else ps) for ln, ps in spec["serve"]]
    return spec


def bare(spec):
    # every line bare: the offline proof's form (no prefixer installed)
    for tag in spec["win"]:
        spec["win"][tag] = (spec["win"][tag][0], BARE)
    spec["serve"] = [(ln, BARE) for ln, _ps in spec["serve"]]
    return spec


def drop(spec, *idxs):
    spec["serve"] = [it for i, it in enumerate(spec["serve"]) if i not in idxs]
    return spec


def add(spec, idx, items):
    spec["serve"] = spec["serve"][:idx + 1] + list(items) + spec["serve"][idx + 1:]
    return spec


def sub(spec, idx, line):
    spec["serve"][idx] = (line, spec["serve"][idx][1])
    return spec


def deferred(spec):
    # the wrap seat DEFERRED on both workers (a mid-import process) and never final
    sub(spec, 1, "[kvwrap] deferred lmcache=absent conn=2/4 pid=962")
    return sub(spec, 2, "[kvwrap] deferred lmcache=absent conn=2/4 pid=1068")


def sigmismatch(spec):
    # Worker_TP1 composed its OWN signature (role line + inventory line)
    sub(spec, I_WROLE[1], ROLE.format("worker", SIG2))
    return sub(spec, I_TRUE[1], TRUE.format(SIG2))


def missingwin(spec):
    del spec["win"]["R4N"]
    return spec


CASES = (
    ("healthy", healthy),
    ("colored", lambda: colored(healthy())),
    ("bare", lambda: bare(healthy())),
    ("untagged", lambda: add(healthy(), I_CAP, [("[kvkey] n=5 tag=0 lost=0", W0)])),
    ("lost", lambda: add(healthy(), I_CAP, [("[kvkey] n=5 tag=1 lost=1", W0)])),
    ("keyfail", lambda: add(healthy(), I_CAP, [("[kvkey] KEY-FAIL boom", W0)])),
    ("keycap", lambda: add(healthy(), I_CAP, [("[kvkey] CAP n=60000 kn=60003 kt=60003 ku=0", W1)])),
    ("opbad", lambda: add(healthy(), I_RETR, [("[kvop] op=store kn=8 kt=6 ku=1 ret=0 tag=1", W0)])),
    ("opfail", lambda: add(healthy(), I_RETR, [("[kvop] OP-FAIL boom", W0)])),
    ("nolookup", lambda: drop(healthy(), I_LOOKUP)),
    ("noretrieve", lambda: drop(healthy(), I_RETR)),
    ("hitzero", lambda: add(healthy(), I_HIT, [("[kvhit] hit=0 n=4", ECORE)])),
    ("hitfail", lambda: add(healthy(), I_HIT, [("[kvhit] CAP-FAIL boom", ECORE)])),
    ("nohits", lambda: drop(healthy(), I_HIT)),
    ("caprt", lambda: sub(healthy(), I_C3, "[cap3] judged=1 rt=0")),
    ("capfail", lambda: add(healthy(), I_C3, [("[cap2] CAP-FAIL boom", W0)])),
    ("nocap3", lambda: drop(healthy(), I_C3)),
    ("nocap3b", lambda: drop(healthy(), I_C3B)),
    ("capjudged0", lambda: sub(healthy(), I_C3B, "[cap3] judged=0 rt=1")),
    ("caprtboth", lambda: sub(sub(healthy(), I_C3, "[cap3] judged=1 rt=0"), I_C3B, "[cap3] judged=1 rt=0")),
    ("stray", lambda: add(healthy(), I_WROLE[0], [("[kvtag] frobnicate x=1", W0)])),
    ("wrapfail", lambda: add(healthy(), I_WRAP[1], [("[kvwrap] PROBE-FAIL seat=x", W0)])),
    ("nowrap", lambda: drop(healthy(), *I_WRAP)),
    ("deferred", lambda: deferred(healthy())),
    ("signone", lambda: sub(healthy(), I_WROLE[1], ROLE.format("worker", "none"))),
    ("composeerr", lambda: add(healthy(), I_WROLE[1], [("[kvtag] compose_error=boom", W1)])),
    ("sigmismatch", lambda: sigmismatch(healthy())),
    ("noworker", lambda: drop(healthy(), *I_WROLE)),
    ("nosched", lambda: drop(healthy(), I_SCHED)),
    ("norole", lambda: drop(healthy(), I_SCHED, *I_WROLE)),
    ("truesig", lambda: sub(healthy(), I_TRUE[1], TRUE.format("none"))),
    ("truerows", lambda: sub(healthy(), I_TRUE[0], TRUE.format(SIG).replace("rows_eq=1", "rows_eq=0"))),
    ("truedt", lambda: sub(healthy(), I_TRUE[1], TRUE.format(SIG).replace("dt_ok=1", "dt_ok=0"))),
    ("notrue", lambda: drop(healthy(), *I_TRUE)),
    ("missingwin", lambda: missingwin(healthy())),
)

# the kvtag_gate term ORDER (the reader's own print order) + the hand-derived
# healthy population: the serve log's 21 tagged lines (EngineCore 3, Worker_TP0
# 11, Worker_TP1 7 -- the store op + the cap3 get-readback twin ride Worker_TP1)
# + 42 windows x 2 lines (all under Worker_TP0 -> 95). The OPS gate demands
# store >= 1 beside lookup / retrieve; the CAPS gate demands BOTH TP ranks'
# judged readback (bad3=0 ranks=2, capranks names who -- the D18 mask law; the
# healthy corpus is the gates' own healthy shape)
ORDER = ("keys", "tagged", "untagged", "lost", "keycap", "keyfail", "ops", "store", "lookup", "retrieve", "opfail",
         "op_tagged", "op_bad", "op_kn", "op_ret", "hits", "hit_sum", "hit_zero", "hitfail", "cap1", "cap2", "cap3",
         "cap4", "capfail", "judged", "rt", "miss3", "bad3", "ranks", "capranks", "wrap", "wrap_full", "wrap_fail",
         "seed", "seed_seats", "seed_fail", "adapter", "role_worker", "role_sched", "sig_none", "compose_err",
         "nsigs", "sigs", "true", "true_sig_none", "true_rows_bad", "true_dt_bad", "true_engines", "missing", "pfx",
         "nopfx", "stray", "names", "bnames")
HEAD = (("keys", "2"), ("tagged", "2"), ("untagged", "0"), ("lost", "0"), ("keycap", "1"), ("keyfail", "0"),
        ("ops", "3"), ("store", "1"), ("lookup", "1"), ("retrieve", "1"), ("opfail", "0"), ("op_tagged", "3"),
        ("op_bad", "0"), ("op_kn", "8"), ("op_ret", "1024"), ("hits", "1"), ("hit_sum", "1024"), ("hit_zero", "0"),
        ("hitfail", "0"), ("cap1", "1"), ("cap2", "1"), ("cap3", "2"), ("cap4", "1"), ("capfail", "0"),
        ("judged", "1"), ("rt", "1"), ("miss3", "0"), ("bad3", "0"), ("ranks", "2"),
        ("capranks", "Worker_TP0:1,Worker_TP1:1"), ("wrap", "2"), ("wrap_full", "2"), ("wrap_fail", "0"),
        ("wrap_deferred", "0"), ("seed", "2"), ("seed_seats", "5"), ("seed_fail", "0"), ("seed_deferred", "0"),
        ("adapter", "3"), ("role_worker", "2"), ("role_sched", "1"), ("sig_none", "0"), ("compose_err", "0"),
        ("nsigs", "1"), ("sigs", SIG), ("true", "2"), ("true_sig_none", "0"), ("true_rows_bad", "0"),
        ("true_dt_bad", "0"), ("true_engines", "2"), ("missing", "0"), ("pfx", "105"), ("nopfx", "0"),
        ("stray", "0"), ("names", "EngineCore_TP0:3,Worker_TP0:95,Worker_TP1:7"),
        ("bnames", "EngineCore_TP0:3,Worker_TP0:11,Worker_TP1:7"))


def names(w0, w1, ec=3):
    return "EngineCore_TP0:{},Worker_TP0:{},Worker_TP1:{}".format(ec, w0, w1)


# (the gate-line deltas, the boot line's own pfx, its nopfx) -- the boot
# census reads the serve log alone (21 prefixed lines healthy); every
# defect is visible in its own term. The per-name counts: the gate line's
# Worker_TP0 = 84 window lines + the serve log's own; the boot line's = the
# serve log's own (11 under Worker_TP0, 7 under Worker_TP1, 3 under the
# EngineCore, healthy)
ADD_W0 = {"pfx": "106", "names": names(96, 7), "bnames": names(12, 7)}
ADD_EC = {"pfx": "106", "names": names(95, 7, ec=4), "bnames": names(11, 7, ec=4)}
ADD_W1 = {"pfx": "106", "names": names(95, 8), "bnames": names(11, 8)}
DEL_EC = {"pfx": "104", "names": names(95, 7, ec=2), "bnames": names(11, 7, ec=2)}
DEL_W0 = {"pfx": "104", "names": names(94, 7), "bnames": names(10, 7)}
DEL_W1 = {"pfx": "104", "names": names(95, 6), "bnames": names(11, 6)}
DEL_W0_W1 = {"pfx": "103", "names": names(94, 6), "bnames": names(10, 6)}
DELTA = {
    "healthy": ({}, 21, 0),
    # P2's two window lines ride the colored Worker_TP1 prefix (84 -> 82 + 11)
    "colored": ({"names": names(93, 9)}, 21, 0),
    # the bare form (the offline proof's prefixer-less corpus): the rank join
    # is prefix-attributed, so it reads ranks=0 capranks=- -- the CAPS gate
    # FAILs there (unreadable != verified; the live engine always carries the
    # prefixer, ranks>=2 is a live-posture law)
    "bare": ({"pfx": "0", "nopfx": "105", "names": "-", "bnames": "-", "ranks": "0", "capranks": "-"}, 0, 21),
    "untagged": ({"keys": "3", "untagged": "1", **ADD_W0}, 22, 0),
    "lost": ({"keys": "3", "tagged": "3", "lost": "1", **ADD_W0}, 22, 0),  # tagged counts tag=1, lost its own term
    "keyfail": ({"keyfail": "1", **ADD_W0}, 22, 0),
    "keycap": ({"keycap": "2", **ADD_W1}, 22, 0),
    "opbad": ({"ops": "4", "store": "2", "op_tagged": "4", "op_bad": "1", **ADD_W0}, 22, 0),
    "opfail": ({"opfail": "1", **ADD_W0}, 22, 0),
    "nolookup": ({"ops": "2", "lookup": "0", "op_tagged": "2", **DEL_EC}, 20, 0),
    "noretrieve": ({"ops": "2", "retrieve": "0", "op_tagged": "2", **DEL_W0}, 20, 0),
    "hitzero": ({"hits": "2", "hit_zero": "1", **ADD_EC}, 22, 0),
    "hitfail": ({"hitfail": "1", **ADD_EC}, 22, 0),
    "nohits": ({"hits": "0", "hit_sum": "0", **DEL_EC}, 20, 0),
    # THE D18 MASK CASE: Worker_TP0's readback BROKEN, Worker_TP1's good -- the
    # max() terms still read judged=1 rt=1 (the healthy twin owns the max),
    # bad3=1 carries the broken object's OWN verdict; the OLD reader passed
    # this corpus (the mask), the new CAPS gate FAILs it
    "caprt": ({"bad3": "1"}, 21, 0),
    "capfail": ({"capfail": "1", **ADD_W0}, 22, 0),
    # the D18 rank family: a judged rank absent (either side) or an unjudged
    # get line -> ranks<2 + capranks names the survivor
    "nocap3": ({"cap3": "1", "ranks": "1", "capranks": "Worker_TP1:1", **DEL_W0}, 20, 0),
    "nocap3b": ({"cap3": "1", "ranks": "1", "capranks": "Worker_TP0:1", **DEL_W1}, 20, 0),
    "capjudged0": ({"bad3": "1", "ranks": "1", "capranks": "Worker_TP0:1"}, 21, 0),
    "caprtboth": ({"rt": "0", "bad3": "2"}, 21, 0),
    # the stray line is counted in neither pfx nor nopfx
    "stray": ({"stray": "1"}, 21, 0),
    "wrapfail": ({"wrap_fail": "1", **ADD_W0}, 22, 0),
    "nowrap": ({"wrap": "0", "wrap_full": "0", **DEL_W0_W1}, 19, 0),
    "deferred": ({"wrap": "0", "wrap_full": "0", "wrap_deferred": "2"}, 21, 0),
    "signone": ({"sig_none": "1"}, 21, 0),
    "composeerr": ({"compose_err": "1", **ADD_W1}, 22, 0),
    # idx-L40Tfp8_e4m3 sorts before idx-L40Tuint8: the census names both sigs
    "sigmismatch": ({"nsigs": "2", "sigs": SIG2 + "|" + SIG}, 21, 0),
    "noworker": ({"adapter": "1", "role_worker": "0", **DEL_W0_W1}, 19, 0),
    "nosched": ({"adapter": "2", "role_sched": "0", **DEL_EC}, 20, 0),
    "norole": ({"adapter": "0", "role_worker": "0", "role_sched": "0", "pfx": "102",
                "names": names(94, 6, ec=2), "bnames": names(10, 6, ec=2)}, 18, 0),
    "truesig": ({"true_sig_none": "1"}, 21, 0),
    "truerows": ({"true_rows_bad": "1"}, 21, 0),
    "truedt": ({"true_dt_bad": "1"}, 21, 0),
    "notrue": ({"true": "0", "true_engines": "0", **DEL_W0_W1}, 19, 0),
    # R4N absent: its two window lines gone too (82 + 21); recorded, never gated
    "missingwin": ({"missing": "1", "pfx": "103", "names": names(93, 7)}, 21, 0),
}
OTHERS = [g for g in GATES if g != "X"]  # the template every one-gate case slices
# (the OK set, the FAIL set, GATE_FAIL) -- every defect in its own gate
GATE_WANT = {
    "healthy": (list(GATES), [], 0), "colored": (list(GATES), [], 0), "keycap": (list(GATES), [], 0),
    "hitzero": (list(GATES), [], 0), "missingwin": (list(GATES), [], 0),
    "bare": ([g for g in GATES if g not in ("FORM", "CAPS")], ["FORM", "CAPS"], 2),
    "untagged": ([g for g in GATES if g != "KEYS"], ["KEYS"], 1),
    "lost": ([g for g in GATES if g != "KEYS"], ["KEYS"], 1),
    "keyfail": ([g for g in GATES if g != "KEYS"], ["KEYS"], 1),
    "opbad": ([g for g in GATES if g != "OPS"], ["OPS"], 1),
    "opfail": ([g for g in GATES if g != "OPS"], ["OPS"], 1),
    "nolookup": ([g for g in GATES if g != "OPS"], ["OPS"], 1),
    "noretrieve": ([g for g in GATES if g != "OPS"], ["OPS"], 1),
    "hitfail": ([g for g in GATES if g != "HITS"], ["HITS"], 1),
    "nohits": ([g for g in GATES if g != "HITS"], ["HITS"], 1),
    "caprt": ([g for g in GATES if g != "CAPS"], ["CAPS"], 1),
    "capfail": ([g for g in GATES if g != "CAPS"], ["CAPS"], 1),
    "nocap3": ([g for g in GATES if g != "CAPS"], ["CAPS"], 1),
    "nocap3b": ([g for g in GATES if g != "CAPS"], ["CAPS"], 1),
    "capjudged0": ([g for g in GATES if g != "CAPS"], ["CAPS"], 1),
    "caprtboth": ([g for g in GATES if g != "CAPS"], ["CAPS"], 1),
    "stray": ([g for g in GATES if g != "FORM"], ["FORM"], 1),
    "wrapfail": ([g for g in GATES if g != "WRAP"], ["WRAP"], 1),
    "nowrap": ([g for g in GATES if g != "WRAP"], ["WRAP"], 1),
    "deferred": ([g for g in GATES if g != "WRAP"], ["WRAP"], 1),
    "signone": ([g for g in GATES if g != "ADAPTER"], ["ADAPTER"], 1),
    "composeerr": ([g for g in GATES if g != "ADAPTER"], ["ADAPTER"], 1),
    "sigmismatch": ([g for g in GATES if g != "ADAPTER"], ["ADAPTER"], 1),
    "noworker": ([g for g in GATES if g != "ADAPTER"], ["ADAPTER"], 1),
    "nosched": ([g for g in GATES if g != "ADAPTER"], ["ADAPTER"], 1),
    "norole": ([g for g in GATES if g != "ADAPTER"], ["ADAPTER"], 1),
    "truesig": ([g for g in GATES if g != "TRUE"], ["TRUE"], 1),
    "truerows": ([g for g in GATES if g != "TRUE"], ["TRUE"], 1),
    "truedt": ([g for g in GATES if g != "TRUE"], ["TRUE"], 1),
    "notrue": ([g for g in GATES if g != "TRUE"], ["TRUE"], 1),
}
BOOT_ORDER = ("wrap", "wrap_full", "wrap_fail", "wrap_deferred", "seed", "seed_seats", "seed_fail", "seed_deferred",
              "adapter", "role_worker", "role_sched", "sig_none", "compose_err", "nsigs", "sigs", "true",
              "true_sig_none", "true_rows_bad", "true_dt_bad", "true_engines", "keys", "tagged", "untagged", "lost",
              "ops", "pfx", "nopfx", "stray", "names")


def want_line(deltas):
    d = dict(HEAD)
    d.update(deltas)
    return "kvtag_gate " + " ".join("{}={}".format(k, d[k]) for k in ORDER)


def want_boot(deltas, bpfx, bnopfx):
    d = dict(HEAD)
    d.update(deltas)
    d.update({"pfx": str(bpfx), "nopfx": str(bnopfx), "names": d["bnames"]})
    return ("kvtag_boot ok " + " ".join("{}={}".format(k, d[k]) for k in BOOT_ORDER)
            + " (the r429 registry's boot lines ")


def want_ktv(name):
    d = dict(HEAD)
    d.update(DELTA[name][0])
    return ("keys_{keys}_tagged_{tagged}_untagged_{untagged}_lost_{lost}_ops_{ops}_store_{store}_lookup_{lookup}"
            "_retrieve_{retrieve}_hits_{hits}_hitsum_{hit_sum}_cap_{cap1}_{cap2}_{cap3}_{cap4}_judged_{judged}"
            "_rt_{rt}_wrap_{wrap}_{wrap_full}_seed_{seed}_adapter_{adapter}_true_{true}_nsigs_{nsigs}"
            "_pfx_{pfx}_stray_{stray}").format(**d)


def win_want(tag, nopfx=0, missing=False):
    # the per-window line: one key + one store op under one prefix (an
    # absent window is the empty population it represents, named missing
    # -- and STILL printed)
    n = "0" if missing else "1"
    return ("kvtag_census {} {} keys={} tagged={} untagged=0 lost=0 keycap=0 keyfail=0 ops={n} store={n} lookup=0 "
            "retrieve=0 opfail=0 op_tagged={n} op_bad=0 hits=0 hit_sum=0 hit_zero=0 cap1=0 cap2=0 cap3=0 cap4=0 "
            "capfail=0 wrap=0 seed=0 adapter=0 pfx={pfx} nopfx={nopfx} stray=0").format(
                tag, "missing" if missing else "ok", n, n, n=n, pfx=0 if missing else 2 - nopfx, nopfx=nopfx)


def pfx_string(ps):
    if ps[0] == "plain":
        return "({} pid={}) ".format(ps[1], ps[2])
    if ps[0] == "colored":
        return "\x1b[0;36m({} pid={})\x1b[0;0m ".format(ps[1], ps[2])
    return ""


def write_lines(path, items):
    with open(path, "wb") as fh:
        for ln, ps in items:
            fh.write((pfx_string(ps) + ln + "\n").encode("utf-8"))


def write_prefixer(path, items):
    """ARM H: the lines THROUGH the image's own prefixer -- one append-mode
    handle per process (the prefixer decorates one handle for one process
    name; the serve log is three processes on one stream), the lines
    grouped by process in first-appearance order."""
    groups = []
    for ln, ps in items:
        for g in groups:
            if g[0] == ps:
                g[1].append(ln)
                break
        else:
            groups.append((ps, [ln]))
    for ps, lines in groups:
        assert PFX["ns"] is not None, "ARM H sets PFX first"
        PFX["ns"]["envs"].NO_COLOR = False
        PFX["ns"]["envs"].VLLM_LOGGING_COLOR = "1" if ps[0] == "colored" else "auto"
        with open(path, "a", encoding="utf-8", newline="\n") as fh:
            PFX["ns"]["_add_prefix"](fh, ps[1], ps[2])
            for ln in lines:
                fh.write(ln + "\n")


def materialize(d, spec, via="concat"):
    os.mkdir(os.path.join(d, "win"))
    for tag, (lines, ps) in spec["win"].items():
        (write_lines if via == "concat" else write_prefixer)(os.path.join(d, "win", tag + ".log"),
                                                             [(ln, ps) for ln in lines])
    serve = os.path.join(d, "serve.log")
    (write_lines if via == "concat" else write_prefixer)(serve, spec["serve"])
    return os.path.join(d, "win"), serve


def run_kv(windir, serve, mode="kvtag", reader=None):
    """The EXTRACTED kvtag census over one corpus -- the reader's own argv
    contract (the window dir, the captured serve log, the mode name)."""
    reader = KV_PY[0] if reader is None else reader
    out, err = io.StringIO(), io.StringIO()
    old = sys.argv
    sys.argv = ["-", windir, serve] + ([mode] if mode else [])
    rc = 0
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                # the as-run law: the EXTRACTED bytes are the bytes executed
                exec(compile(reader, "KV_PY", "exec"), {"__name__": "kv"})
            except SystemExit as exc:
                rc = exc.code
    finally:
        sys.argv = old
    return rc, out.getvalue(), err.getvalue()


def line_of(text, head):
    v = [ln for ln in text.split("\n") if ln.startswith(head)]
    assert len(v) == 1, (head, len(v), text[-300:])
    return v[0]


def run_kv_gates(vfield, gate_block, census_text):
    with tempfile.TemporaryDirectory(prefix="r429kvg_") as t:
        tp = posix(t)
        with open(os.path.join(t, "gate.txt"), "w", newline="\n") as fh:
            fh.write(census_text)
        script = ("#!/bin/bash\n" + vfield + "\nkvtag_census_all() { cat \"$GATE\"; }\nGATE_FAIL=0\n"
                  + "D=" + tp + "\nGATE=" + tp + "/gate.txt\n: > \"$D/markers.txt\"\n" + gate_block
                  + "\necho SELFTEST_GATE_FAIL=$GATE_FAIL\n")
        txt, exe = bash(script)
    ok = [g for g in GATES if ("R429_TAG_{}_OK".format(g)) in txt]
    bad = [g for g in GATES if ("R429_TAG_{}: FAIL".format(g)) in txt]
    end = [ln for ln in txt.split("\n") if ln.startswith("R429_TAG_END ")]
    assert len(end) == 1 and "keys_" in end[0] and "nsigs_" in end[0], end
    return ok, bad, gate_fail(txt), txt, exe, end[0]


def all_terms_zero(line, allow=()):
    """Every k=v term of a census line is 0 (or '-' for the name lists) save
    the allowed keys."""
    for k, v in re.findall(r"(?:^| )([a-z0-9_]+)=(\S+)", line):
        if k in allow:
            continue
        assert v in ("0", "-"), (k, v, line)


def md5(b):
    return hashlib.md5(b).hexdigest()


def grep_pat(marker):
    """The hardened grep's pattern for a proof marker (the runner's own form):
    the bare mark + _OK + checks=N + fails=0, line-anchored both ends."""
    return "^{}_OK checks=[0-9]* fails=0$".format(marker.split(" checks=")[0].removesuffix("_OK"))


# ---- ARM G: THE RIG SIMULATOR (ssh / scp / git stubs over a local mirror
# of the rig's filesystem; the REAL serve-delta tool runs on the mirror) ----
SIM_SSH = r"""#!/bin/bash
# THE RIG SIMULATOR's ssh: the remote command text (the LAST argv element)
# is dispatched on its own words onto a local mirror of the rig's filesystem
# (the mirror root = $SIM_ROOT); the counts the rig's own pipelines print
# (grep -c) are printed by the SIM_* flags; the serve-delta tool runs on
# the mirror through $SIM_PY with its own env overrides
printf '%s\n' "${*: -1}" >> "$(cygpath -u "$SIM_LOG")/ssh.log"
cmd="${*: -1}"
R=$(cygpath -u "$SIM_ROOT")
m() { printf '%s' "$1" | sed "s#^/#$R/#"; }
case "$cmd" in
  *"docker images"*) if [ "${SIM_IMAGE:-0}" = 1 ]; then echo 1; else echo 0; fi; exit 0 ;;
  *"docker ps"*) if [ "${SIM_ARC:-0}" = 1 ]; then echo 1; else echo 0; fi; exit 0 ;;
  *"pgrep -fc"*) echo "${SIM_PGREP:-0}"; exit 0 ;;
  *"docker exec radiance-test curl"*) if [ "${SIM_W14:-0}" = 1 ]; then echo 1; else echo 0; fi; exit 0 ;;
  *"md5sum "*)
    p=$(printf '%s\n' "$cmd" | sed -E 's/^md5sum ([^ ]+).*/\1/')
    md5sum "$(m "$p")" 2>/dev/null | cut -d' ' -f1; exit 0 ;;
  *"mkdir -p"*)
    for p in ${cmd#mkdir -p }; do mkdir -p "$(m "$p")"; done; exit 0 ;;
  *"cp -p "*)
    set -- ${cmd#cp -p }; cp -p "$(m "$1")" "$(m "$2")"; exit 0 ;;
  *"python3 /root/build/r429/r429_serve_delta.py"*)
    srv="$(m /root/build/serve_arc_b70.sh)"
    bak="$(m /root/build/serve_arc_b70.sh.r386bak)"
    if [ "${SIM_CORRUPT:-0}" = 1 ]; then
      cp -p "$srv" "$bak"; printf 'garbage\n' >> "$srv"
      echo "STUB the tool died without its marker"; exit 1
    fi
    R429_SERVE="$(cygpath -w "$srv")" R429_BAK="$(cygpath -w "$bak")" R429_BASH="$SIM_BASH" \
      "$(cygpath -u "$SIM_PY")" "$(cygpath -w "$(m /root/build/r429/r429_serve_delta.py)")" \
      > "$(cygpath -u "$SIM_LOG")/tool.out" 2>&1
    rc=$?
    [ "${SIM_SWALLOW:-0}" = 1 ] || cat "$(cygpath -u "$SIM_LOG")/tool.out"
    exit $rc ;;
esac
echo "SIM_UNHANDLED $cmd" >&2; exit 97
"""
SIM_SCP = r"""#!/bin/bash
# the rig simulator's scp: the source copied into the mirror;
# SIM_CORRUPT_SCP appends one byte after the copy (the md5-verify twin)
printf '%s\n' "$*" >> "$(cygpath -u "$SIM_LOG")/scp.log"
dst="${*: -1}"; src="${*: -2:1}"
dst="${dst#*:}"
d="$(printf '%s' "$dst" | sed "s#^/#$(cygpath -u "$SIM_ROOT")/#")"
mkdir -p "$(dirname "$d")"
cp "$src" "$d"
[ "${SIM_CORRUPT_SCP:-0}" = 1 ] && printf 'x' >> "$d"
exit 0
"""
SIM_GIT = r"""#!/bin/bash
# the rig simulator's git: tracked / clean per the SIM_TRACKED / SIM_CLEAN flags
printf '%s\n' "$*" >> "$(cygpath -u "$SIM_LOG")/git.log"
case "$*" in
  *"ls-files --error-unmatch"*) [ "${SIM_TRACKED:-1}" = 1 ]; exit $? ;;
  *"diff --quiet HEAD"*) [ "${SIM_CLEAN:-1}" = 1 ]; exit $? ;;
esac
exit 0
"""
SERVE_PATH = Path("root", "build", "serve_arc_b70.sh")
BAK_PATH = Path("root", "build", "serve_arc_b70.sh.r386bak")
FOREIGN = b"a foreign serve build\n"


def rig_sim(t, serve_bytes, bak_bytes=None, **flags):
    """A fresh mirror: the rig's serve script (None = absent) + its backup
    (None = absent), the three stubs FIRST on PATH (the exec bit set through
    bash -- MSYS stores it outside python's reach), the SIM_* flag env."""
    root = Path(t, "root")
    (root / "root" / "build").mkdir(parents=True)
    if serve_bytes is not None:
        (root / SERVE_PATH).write_bytes(serve_bytes)
    if bak_bytes is not None:
        (root / BAK_PATH).write_bytes(bak_bytes)
    bin_, log = Path(t, "bin"), Path(t, "log")
    bin_.mkdir()
    log.mkdir()
    for name, body in (("ssh", SIM_SSH), ("scp", SIM_SCP), ("git", SIM_GIT)):
        (bin_ / name).write_bytes(body.encode("utf-8"))
    bash("#!/bin/bash\nchmod +x {} {} {}\n".format(*[posix(str(bin_ / n)) for n in ("ssh", "scp", "git")]))
    env = dict(os.environ)
    # the rig's HEALTHY posture by default (W14 serving at identity, the image
    # present, no arc container, no runner, the tool tracked + clean); each
    # refusal case flips its own flag
    env.update({"SIM_ROOT": posix(str(root)), "SIM_LOG": posix(str(log)), "SIM_PY": sys.executable,
                "SIM_BASH": base._bash_exe(), "ARC_RIG": "sim@rig", "PATH": str(bin_) + ";" + os.environ["PATH"],
                "SIM_W14": "1", "SIM_IMAGE": "1"})
    env.update({k: str(v) for k, v in flags.items()})
    chk = subprocess.run([base._bash_exe(), "--norc", "-c", "command -v ssh; command -v scp; command -v git"],
                         env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=120)
    got = chk.stdout.decode("utf-8", "replace").split("\n")
    assert all(g.endswith("/bin/" + n) and Path(t).name in g for g, n in zip(got[:3], ("ssh", "scp", "git"),
                                                                            strict=True)), \
        "the stubs are not first on PATH: " + repr(got)
    return env, root, log


def sim_run(tool, env, timeout=900):
    # the tool sourced under bash with $0 = its own path (its REPO root)
    p = subprocess.run([base._bash_exe(), "--norc", "-c", 'source "$0"', posix(str(tool))], env=env,
                       stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)
    return p.returncode, p.stdout.decode("utf-8", "replace") + p.stderr.decode("utf-8", "replace")


def sim_log(log, name):
    p = log / name
    return p.read_bytes().decode("utf-8", "replace") if p.is_file() else ""


def tool_run(serve, bak):
    """The serve-delta tool itself, a host subprocess over the env overrides
    (R429_SERVE / R429_BAK / R429_BASH -- the rig HOST python3 law)."""
    env = dict(os.environ)
    env.update({"R429_SERVE": str(serve), "R429_BAK": str(bak), "R429_BASH": base._bash_exe()})
    p = subprocess.run([sys.executable, "-B", str(DELTA_TOOL)], env=env, stdin=subprocess.DEVNULL,
                       capture_output=True, timeout=600)
    return p.returncode, p.stdout.decode("utf-8", "replace")


def replay_serve():
    """THE SERVE CHAIN from tracked bytes (a second reader beside the
    generator's own derive_serve): r372 -> r383 -> r386 -> r429."""
    d383 = gs._load(gs.R383_REL, "selftest_r383_delta")
    d386 = gs._load(gs.R386_REL, "selftest_r386_delta")
    b372 = (ROOT / gs.R372_REL).read_bytes()
    b383 = gs._delta(b372, ((d383.OLD_SPEC, d383.NEW_SPEC), (d383.OLD_DOC, d383.NEW_DOC)), "the r383 delta")
    b386 = gs._delta(b383, ((d386.OLD_ENV, d386.NEW_ENV), (d386.OLD_DOC, d386.NEW_DOC)), "the r386 delta")
    b429 = gs._delta(b386, ((d429.OLD_ENV, d429.NEW_ENV), (d429.OLD_DOC, d429.NEW_DOC)), "the r429 delta")
    assert (md5(b372), md5(b383), md5(b386), md5(b429)) == (gs.R372_TOOL_MD5, gs.SERVE_R383_MD5, SERVE_R386,
                                                           SERVE_R429), "the replayed chain != the typed pins"
    assert d429.CURRENT_MD5 == SERVE_R386, "the tool's own CURRENT_MD5 pin"
    for form in (d429.LADDER_FORM, d429.KVTAG_FORM):
        assert b429.count(form.encode("utf-8")) == 1 and b386.count(form.encode("utf-8")) == 0, "the FORM census"
    assert b"\r" not in b429 and b"\r" not in b386
    return b386, b429


def proof_vars(t):
    """The proof blocks' own variables over REAL temp files with their REAL
    md5s (a block's md5 gate must pass for its docker command to be
    reached) + the launch-path runner (RSMD: the mx block re-reads it from
    $RUNNER_SH; the tag block inherits the prelude's)."""
    d = posix(t)
    md5s = {}
    for var, name in VEH_FILES:
        with open(os.path.join(t, name), "wb") as fh:
            fh.write(("stub " + name + "\n").encode())
        md5s[var] = base._md5_file(Path(t, name))
    with open(os.path.join(t, "runner.sh"), "wb") as fh:
        fh.write(b"#!/bin/bash\necho stub runner\n")
    md5s["RSMD"] = base._md5_file(Path(t, "runner.sh"))
    os.mkdir(os.path.join(t, "leg"))
    pre = "".join("{}={}/{}\n{}_MD5={}\n".format(var, d, name, var, md5s[var]) for var, name in VEH_FILES)
    # R = the ship dir the refusal texts NAME (set -u: an unset name kills the echo)
    pre += "R=/root/build/r424\nD={}/leg\nIMG={}\nRUNNER_SH={}/runner.sh\nRSMD={}\n".format(d, IMG, d, md5s["RSMD"])
    return pre, md5s


# ---- ARM D: the synthetic ENGINE logs (the in-container /root/serve_full.log) ----
E_SCHED = "(EngineCore_TP0 pid=900) " + ROLE.format("scheduler", SIG)
E_WRAP0 = "(Worker_TP0 pid=962) [kvwrap] installed keys=1 ops=3 sm=2 conn=4/4 deferred=0 pid=962"
E_WRAP1 = "\x1b[0;36m(Worker_TP1 pid=1068)\x1b[0;0m [kvwrap] installed keys=1 ops=3 sm=2 conn=4/4 deferred=0 pid=1068"
E_SEED0 = "(Worker_TP0 pid=962) [kvseedwrap] installed seats=5 at=lmcache_v1.mdblend deferred=0 pid=962"
E_SEED1 = "(Worker_TP1 pid=1068) [kvseedwrap] installed seats=5 at=lmcache_v1.mdblend deferred=0 pid=1068"
E_WR0 = "(Worker_TP0 pid=962) " + ROLE.format("worker", SIG)
E_WR1 = "(Worker_TP1 pid=1068) " + ROLE.format("worker", SIG)
E_DEF0 = "(Worker_TP0 pid=962) [kvwrap] deferred lmcache=absent conn=2/4 pid=962"
E_DEF1 = "(Worker_TP1 pid=1068) [kvwrap] deferred lmcache=absent conn=2/4 pid=1068"
E_NOISE = ["INFO 12-14 13:15:40 [loggers.py:44] init engine took 650 s",
           "(Worker_TP0 pid=962) INFO 12-14 13:15:41 [gpu_model_runner.py:1200] the kv cache is allocated"]
BOOT = {"wrap_installed": 2, "wrap_full": 2, "wrap_deferred_or_absent": 0, "wrap_probe_fail": 0,
        "seedwrap_installed": 2, "role_sched": 1, "role_worker": 2, "sig_none": 0, "compose_err": 0,
        "distinct_sigs": 1, "lines": 7}  # the healthy boot gate's own counters, in its print order


def boot_want(**changes):
    d = dict(BOOT)
    d.update(changes)
    return "kvtag_boot_live " + " ".join("{}={}".format(k, v) for k, v in d.items())


# (the label, the log lines [the NOISE first + last], the kvtag_boot_live want, the OK verdict)
BOOT_CASES = (
    ("D1  healthy (one COLORED worker line)", E_NOISE[:1] + [E_SCHED, E_WRAP0, E_WRAP1, E_SEED0, E_SEED1, E_WR0, E_WR1]
     + E_NOISE[1:], boot_want(), True),
    ("D2  the bare logger forms (no prefixer)", E_NOISE[:1] + [ROLE.format("scheduler", SIG),
                                                              E_WRAP0.split(") ", 1)[1], E_WRAP1.split("0m ", 1)[1],
                                                              E_SEED0.split(") ", 1)[1], E_SEED1.split(") ", 1)[1],
                                                              ROLE.format("worker", SIG), ROLE.format("worker", SIG)]
     + E_NOISE[1:], boot_want(), True),
    ("D3  the role sigs DISAGREE", E_NOISE[:1] + [E_SCHED, E_WRAP0, E_WRAP1, E_SEED0, E_SEED1, E_WR0,
                                                 E_WR1.replace(SIG, SIG2)] + E_NOISE[1:],
     boot_want(distinct_sigs=2), False),
    ("D4  a PROBE-FAIL seat", E_NOISE[:1] + [E_SCHED, E_WRAP0, E_WRAP1, E_SEED0, E_SEED1, E_WR0, E_WR1,
                                           "(Worker_TP0 pid=962) [kvwrap] PROBE-FAIL seat=x"] + E_NOISE[1:],
     boot_want(wrap_probe_fail=1, lines=8), False),
    ("D5  no worker role line", E_NOISE[:1] + [E_SCHED, E_WRAP0, E_WRAP1, E_SEED0, E_SEED1] + E_NOISE[1:],
     boot_want(role_worker=0, lines=5), False),
    ("D6  no scheduler role line", E_NOISE[:1] + [E_WRAP0, E_WRAP1, E_SEED0, E_SEED1, E_WR0, E_WR1] + E_NOISE[1:],
     boot_want(role_sched=0, lines=6), False),
    ("D7  a sig=none role line", E_NOISE[:1] + [E_SCHED, E_WRAP0, E_WRAP1, E_SEED0, E_SEED1, E_WR0,
                                               E_WR1.replace("sig=" + SIG, "sig=none")] + E_NOISE[1:],
     boot_want(sig_none=1, distinct_sigs=2), False),
    ("D8  a compose_error", E_NOISE[:1] + [E_SCHED, E_WRAP0, E_WRAP1, E_SEED0, E_SEED1, E_WR0, E_WR1,
                                          "(Worker_TP1 pid=1068) [kvtag] compose_error=boom"] + E_NOISE[1:],
     boot_want(compose_err=1, lines=8), False),
    ("D9  no [kvwrap] installed line", E_NOISE[:1] + [E_SCHED, E_SEED0, E_SEED1, E_WR0, E_WR1] + E_NOISE[1:],
     boot_want(wrap_installed=0, wrap_full=0, lines=5), False),
    ("D10 the wrap seat DEFERRED on both workers", E_NOISE[:1] + [E_SCHED, E_DEF0, E_DEF1, E_SEED0, E_SEED1, E_WR0,
                                                                 E_WR1] + E_NOISE[1:],
     boot_want(wrap_installed=0, wrap_full=0, wrap_deferred_or_absent=2), False),
    ("D11 an EMPTY engine log", [],
     boot_want(wrap_installed=0, wrap_full=0, seedwrap_installed=0, role_sched=0, role_worker=0, distinct_sigs=0,
               lines=0), False),
    ("D12 installed + one DEFERRED (recorded, never gated)", E_NOISE[:1] + [E_SCHED, E_WRAP0, E_WRAP1, E_SEED0,
                                                                            E_SEED1, E_WR0, E_WR1, E_DEF0]
     + E_NOISE[1:], boot_want(wrap_deferred_or_absent=1, lines=8), True),
    ("D13 two scheduler-role lines, ONE sig", E_NOISE[:1] + [E_SCHED, E_WRAP0, E_WRAP1, E_SEED0, E_SEED1, E_WR0, E_WR1,
                                                             ROLE.format("scheduler", SIG)] + E_NOISE[1:],
     boot_want(role_sched=2, lines=8), True),
)

# ---- ARM G: the wrapper + ship cases under the simulator ----
# (the id, the label, the serve state [r386 / r429 / foreign / None], the
# backup state [r386 / foreign / None], the SIM flags, rc, a line the output
# must carry, the serve state after, the backup state after)
WRAP_CASES = (
    ("W1", "the delta applies", "r386", None, {}, 0,
     "R429_SERVE_DELTA_DONE (the rig's serve_arc_b70.sh is the r429 build " + SERVE_R429, "r429", "r386"),
    ("W2", "already applied (idempotent)", "r429", "r386", {}, 0,
     "R429_SERVE_DELTA_ALREADY (the rig's serve_arc_b70.sh is already the r429 build " + SERVE_R429, "r429", "r386"),
    ("W3", "W14 not serving", "r386", None, {"SIM_W14": 0}, 1,
     "R429_DELTA_SHIP_REFUSED (W14 radiance-test not serving", "r386", None),
    ("W4", "an arc container live", "r386", None, {"SIM_ARC": 1}, 1, "R429_DELTA_SHIP_REFUSED (1 arc container(s) live",
     "r386", None),
    ("W5", "a runner process live", "r386", None, {"SIM_PGREP": 1}, 1,
     "R429_DELTA_SHIP_REFUSED (an r429 runner process is live)", "r386", None),
    ("W6", "a foreign serve build", "foreign", None, {}, 1,
     "R429_SERVE_DELTA_REFUSED (the rig's serve_arc_b70.sh md5 '", "foreign", None),
    ("W7", "the serve script absent", None, None, {}, 1,
     "R429_SERVE_DELTA_REFUSED (the rig's serve_arc_b70.sh md5 '' is neither", None, None),
    ("W8", "a foreign .r386bak", "r386", "foreign", {}, 1,
     "R429_SERVE_DELTA_REFUSED (a foreign .r386bak exists on the rig", "r386", "foreign"),
    ("W9", "the tool left the file at neither pin (ROLLBACK)", "r386", None, {"SIM_CORRUPT": 1}, 1,
     "R429_SERVE_DELTA_ROLLBACK (the serve script was left at neither pin; restored from .r386bak -> '" + SERVE_R386
     + "')", "r386", "r386"),
    ("W10", "the tool ran but its marker was swallowed (no rollback; the re-run = ALREADY)", "r386", None,
     {"SIM_SWALLOW": 1}, 1, "R429_SERVE_DELTA_REFUSED (the tool did not report the pinned r429 build: "
     "new_md5='absent'", "r429", "r386"),
    ("W11", "the tool untracked", "r386", None, {"SIM_TRACKED": 0}, 1,
     "R429_DELTA_SHIP_REFUSED (tools/ar/r429_serve_delta.py untracked -- commit first)", "r386", None),
    ("W12", "the tool differs from HEAD", "r386", None, {"SIM_CLEAN": 0}, 1,
     "R429_DELTA_SHIP_REFUSED (tools/ar/r429_serve_delta.py differs from HEAD -- commit first)", "r386", None),
    ("W13", "the shipped tool md5 mismatches (the tool never runs)", "r386", None, {"SIM_CORRUPT_SCP": 1}, 1,
     "R429_DELTA_SHIP_MD5_MISMATCH r429_serve_delta.py rig=", "r386", None),
)
# (the id, the label, the serve state, the backup state, the SIM flags, rc, a line the output must carry)
SHIP_CASES = (
    ("S1", "the ship (10 files, md5-verified in separate ssh calls)", "r429", "r386", {}, 0, "R429_SHIP_DONE"),
    ("S2", "a shipped file untracked", "r429", "r386", {"SIM_TRACKED": 0}, 1,
     "R429_SHIP_REFUSED (tools/ar/r424_overlays/r424_rt_probe_det.py untracked -- commit first)"),
    ("S3", "a shipped file differs from HEAD", "r429", "r386", {"SIM_CLEAN": 0}, 1,
     "R429_SHIP_REFUSED (tools/ar/r424_overlays/r424_rt_probe_det.py differs from HEAD -- commit first)"),
    ("S4", "the p74t image absent", "r429", "r386", {"SIM_IMAGE": 0}, 1,
     "R429_SHIP_REFUSED (the 0 " + IMG + " images on the rig -- expected exactly 1"),
    ("S5", "an arc leg live", "r429", "r386", {"SIM_ARC": 1}, 1, "R429_SHIP_REFUSED (1 arc container(s) live"),
    ("S6", "a runner process live", "r429", "r386", {"SIM_PGREP": 1}, 1,
     "R429_SHIP_REFUSED (an r429 runner process is live)"),
    ("S7", "W14 not serving", "r429", "r386", {"SIM_W14": 0}, 1, "R429_SHIP_REFUSED (W14 radiance-test not serving"),
    ("S8", "the serve build still r386 (the delta NOT applied)", "r386", None, {}, 1,
     "R429_SERVE_REFUSED (the rig's serve_arc_b70.sh md5 '" + SERVE_R386 + "' != the r429 build " + SERVE_R429),
    ("S9", "the .r386bak absent", "r429", None, {}, 1,
     "R429_SERVE_BAK_REFUSED (the rig's .r386bak md5 '' != " + SERVE_R386),
    ("S10", "a shipped file corrupted in flight", "r429", "r386", {"SIM_CORRUPT_SCP": 1}, 1,
     "R429_SHIP_MD5_MISMATCH r424_rt_probe_det.py rig="),
)
KV_PY = [None]  # ARM A fills it: the EXTRACTED census (the bytes every arm executes)


def sim_state(b386, b429, state):
    return {"r386": b386, "r429": b429, "foreign": b386 + FOREIGN, None: None}[state]


def sim_bak(b386, state):
    return {"r386": b386, "foreign": FOREIGN}.get(state)


def main():
    assert len(TAGS) == 42 and len(LOADED) == 21 and WIN_ORDER[:2] == ["L1", "L10"], (len(TAGS), WIN_ORDER[:3])
    assert len(GATES) == 8 and GATES[0] == "FORM" and GATES[-1] == "CAPS", GATES
    assert set(DELTA) == {c[0] for c in CASES} == set(GATE_WANT), "a case without its wants"
    runner = RUNNER.read_bytes().decode("utf-8")
    assert "\r" not in runner, "a CR byte in the emitted runner"
    assert base._md5_file(RUNNER) == RUNNER_MD5, "the emitted runner drifted from its pin"
    ship = SHIP.read_bytes().decode("utf-8")
    wrap = WRAP.read_bytes().decode("utf-8")
    assert "\r" not in ship and base._md5_file(SHIP) == SHIP_MD5, "the emitted ship drifted"
    assert "\r" not in wrap and base._md5_file(WRAP) == WRAP_MD5, "the emitted wrapper drifted"
    assert base._md5_file(DELTA_TOOL) == DELTA_MD5, "the delta tool drifted from the wrapper's pin"
    assert wrap.count("TOOL_MD5={}\n".format(DELTA_MD5)) == 1, "the wrapper's tool pin"
    assert ship.count("RUNNER_MD5={}\n".format(RUNNER_MD5)) == 1, "the ship's runner pin"
    print("ARM A: the extractions from {} (md5 {})".format(RUNNER.name, RUNNER_MD5))
    print("  A0 runner / ship / wrapper md5s == the pins; the ship's runner pin; the wrapper's tool pin")

    # ---- ARM A: the as-run identity
    kv_py = heredoc(runner, "kvtag_census_all() {")
    KV_PY[0] = kv_py
    assert kv_py.rstrip("\n") == sb.KV_PY.rstrip("\n"), "the embedded kvtag census reader != the authoring constant"
    assert kv_py.rstrip("\n").endswith(sb.KV_LAST.rstrip("\n")), \
        "the gate print's last line (the splice fusion witness)"
    assert kv_py.count('st["sigs"].add(d["sig"])') == 2 and '"sigs": set()' in kv_py, "THE ROLE-SYMMETRY TERM"
    kv_func = span(runner, "kvtag_census_all() {", "PYEOF", 1)
    assert kv_func == sb.KV_FUNC, "the census seat (the mode argv + the heredoc + the brace) != KV_FUNC"
    print("  A1 kvtag census heredoc lines={} == r429_shell_blocks.KV_PY; the seat == KV_FUNC [the mode argv]"
          .format(kv_py.count("\n")))
    kv_main = span(runner, "# ---- THE KVTAG CENSUS + GATES", 'echo "R429_TAG_END ')
    assert kv_main == sb.KV_MAIN, "the embedded kvtag gate block != the authoring constant"
    for g in GATES:
        assert kv_main.count("R429_TAG_{}_OK".format(g)) == 1 and kv_main.count("R429_TAG_{}: FAIL".format(g)) == 1, g
    assert kv_main.count("GATE_FAIL=$((GATE_FAIL+1))") == len(GATES), "every gate owns one GATE_FAIL arm"
    assert kv_main.count('vfield "$TGG" nsigs') == 1 and kv_main.count("nsigs=1") == 1, "the ADAPTER gate's nsigs term"
    assert '"${TGRV:-0}" -ge 1' in kv_main, "OPS gates the retrieve seat (a BLIND seat is never a green)"
    assert "R428_TAG" not in runner and "R428_C_KV" not in runner, "a stale gate id survived"
    print("  A2 kvtag gate block   lines={} == r429_shell_blocks.KV_MAIN; {} gates x (OK + FAIL); the retrieve + "
          "nsigs terms in".format(kv_main.count("\n"), len(GATES)))
    kv_boot = span(runner, "# ---- THE r429 KVTAG BOOT GATE", "  GATE_FAIL=$((GATE_FAIL+1))", 1)
    assert kv_boot == sb.KV_BOOT_BLOCK, "the embedded boot gate != the authoring constant"
    assert kv_boot.count("R429_TAG_BOOT_OK (") == 1 and kv_boot.count("R429_TAG_BOOT: FAIL (") == 1
    assert "/root/serve_full.log" in kv_boot and "$D/kvtag_boot_lines.txt" in kv_boot, "THE ENGINE-LOG SEAT LAW"
    print("  A3 kvtag boot gate     lines={} == r429_shell_blocks.KV_BOOT_BLOCK (the ENGINE log seat, one GATE_FAIL)"
          .format(kv_boot.count("\n")))
    vf = span(runner, "vfield() {", "}")
    assert runner.count(vf) == 1 and "sed -n" in vf and "head -1" in vf
    mx_py = heredoc(runner, "mx_census_all() {")
    assert mx_py.rstrip("\n") == sb.MX.rstrip("\n") == sb28.MX_PY.rstrip("\n"), "the carried mx census drifted"
    assert mr.MX_MAIN29 in runner, "the carried mx gate block (r428 -> r429 ids) drifted"
    print("  A4 vfield + the carried mx census heredoc (lines={}) + gate block == the authoring constants"
          .format(mx_py.count("\n")))
    for _pid, label, start, refused, pf, marker, ok_echo, _tail, _var, mounts in PROOFS:
        blk = span(runner, start, '  echo "' + refused, 1)
        assert blk.endswith("fi\n") and ok_echo.split(" (")[0] in blk and refused in blk, label
        assert blk.count('if grep -q "{}" "$D/{}" 2>/dev/null; then'.format(grep_pat(marker), pf)) == 1, (
            label, "the hardened grep")
        assert "docker run --rm --network none" in blk and "--entrypoint /bin/bash" in blk
    print("  A5 the four proof blocks: each its own md5 gate + docker run --rm --network none + the HARDENED grep"
          " (^marker checks=N fails=0$)")
    for rel, pin, rvar, svar in VEHICLES:
        assert base._md5_file(ROOT / rel) == pin, (rel, "the tracked bytes drifted from the pin")
        assert runner.count("{}={}\n".format(rvar, pin)) == 1, (rvar, "the runner's pin")
        assert ship.count("{}={}\n".format(svar, pin)) == 1, (svar, "the ship's pin")
    for text in (runner, ship, wrap):
        assert text.count("SERVE_MD5={}".format(SERVE_R429)) == 1
        assert text.count("SERVE_BAK_MD5={}".format(SERVE_R386)) == 1
    assert runner.count("RUNNER_SH=/root/build/r429_kvtag_ladder_p74t.sh") == 1
    for rel, rig, svar, dvar in SHIPPED:
        dst = "${}/{}".format(dvar, rig.rsplit("/", 1)[1]) if dvar else rig
        assert ship.count('scp -q "$REPO/$' + svar + '" "$RIG:' + dst + '"') == 1, (rel, "the ship's scp seat")
        if dvar:
            assert ship.count("{}={}\n".format(dvar, rig.rsplit("/", 1)[0])) == 1, (dvar, "the ship's dst var")
    print("  A6 the nine vehicle pins == the tracked bytes (runner + ship); the serve pins in all three; the launch"
          " path one seat in each; the ten scp seats")
    b386, b429 = replay_serve()
    assert (len(b386), len(b429)) == (56503, 57729), "the build sizes"
    print("  A7 THE SERVE CHAIN replayed from tracked bytes: r372 {} -> r383 {} -> r386 {} -> r429 {} ({} bytes,"
          " no CR, the two FORMs once each) == the runner's / ship's / wrapper's pins".format(
              gs.R372_TOOL_MD5, gs.SERVE_R383_MD5, SERVE_R386, SERVE_R429, len(b429)))
    print("ARM A: R429_EXTRACTION_SELFTEST_OK arms=8 (the as-run identity: every block extracted == its authoring "
          "constant; every pin == the tracked bytes)")

    # ---- ARM B: the kvtag census over the synthetic corpora
    census = {}
    n_win = 0
    for name, make in CASES:
        with tempfile.TemporaryDirectory(prefix="r429kv_") as d:
            windir, serve = materialize(d, make())
            rc, out, err = run_kv(windir, serve, reader=kv_py)
        assert rc == 0 and err == "", (name, rc, err)
        deltas, bpfx, bnopfx = DELTA[name]
        got = line_of(out, "kvtag_gate ")
        assert got == want_line(deltas), name + "\nGOT  " + got + "\nWANT " + want_line(deltas)
        assert line_of(out, "kvtag_boot ").startswith(want_boot(deltas, bpfx, bnopfx)), name + ": the boot line\n" + \
            line_of(out, "kvtag_boot ")
        wins = [ln for ln in out.split("\n") if ln.startswith("kvtag_census ")]
        want_wins = [win_want(t, 2 if name == "bare" else 0, missing=(name == "missingwin" and t == "R4N"))
                     for t in WIN_ORDER]
        assert wins == want_wins, name + "\nGOT  " + repr(wins[:2]) + "\nWANT " + repr(want_wins[:2])
        n_win += len(wins)
        if name == "sigmismatch":
            assert " nsigs=2 sigs=" + SIG2 + "|" + SIG + " " in got, "both sigs NAMED on the gate line"
        if name == "stray":
            assert line_of(out, "kvtag_stray SERVE ") == "kvtag_stray SERVE [kvtag] frobnicate x=1", "the stray named"
        census[name] = out
        print("  B {:10s} {}".format(name, got[len("kvtag_gate "):][:118]))
    print("ARM B: R429_KVTAGCENSUS_SELFTEST_OK arms={} ({} window lines read; every term exact)".format(
        len(CASES), n_win))
    # THE RED CONTROLS: the two registries are blind to each other's lines
    with tempfile.TemporaryDirectory(prefix="r429red_") as d:
        os.mkdir(os.path.join(d, "kv"))
        windir, serve = materialize(os.path.join(d, "kv"), healthy())
        mx_gate = st28.gate_line(st28.run_census(sb28.MX_PY, windir, serve))
        for term in ("lloads", "pfx", "stray"):
            assert field(mx_gate, term) == "0", (term, mx_gate)
        all_terms_zero(mx_gate, allow=("lw", "lwin0"))
        os.mkdir(os.path.join(d, "mx"))
        windir, serve = st28.materialize(os.path.join(d, "mx"), st28.healthy())
        rc, out, err = run_kv(windir, serve, reader=kv_py)
        assert rc == 0 and err == "", (rc, err)
        all_terms_zero(line_of(out, "kvtag_gate "), allow=("missing",))
        rc, out, err = run_kv(windir, serve, mode=None, reader=kv_py)
        assert (rc, err.strip(), out) == (2, "kvtag_refuse mode=absent", ""), "the mode refusal (absent)"
        rc, _out, err = run_kv(windir, serve, mode="mx", reader=kv_py)
        assert (rc, err.strip()) == (2, "kvtag_refuse mode=mx"), "the mode refusal (a foreign name)"
    print("  red controls: the mx census over the kvtag corpus reads 0 of 84; the kvtag census over the mx corpus"
          " reads 0; kvtag_refuse mode=absent / mode=mx rc 2")

    # ---- ARM C: the gate block under real bash
    exe = ""
    for name, _make in CASES:
        ok, bad, n, txt, exe, end = run_kv_gates(vf, kv_main, census[name])
        w_ok, w_bad, w_n = GATE_WANT[name]
        assert (ok, bad, n) == (w_ok, w_bad, w_n), (name, ok, bad, n)
        assert re.fullmatch(r"R429_TAG_END \d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ " + re.escape(want_ktv(name)), end), (
            name, end)
        if name == "sigmismatch":
            assert "nsigs=2 -- the funnel's own boot lines absent or degraded" in txt, txt[-500:]
        if name == "noretrieve":
            assert "R429_TAG_OPS: FAIL (ops=2 store=1 lookup=1 retrieve=0 " in txt, "the BLIND retrieve seat named"
        if name == "stray":
            assert "R429_TAG_FORM: FAIL (pfx=105 nopfx=0 stray=1" in txt, txt[-400:]
        if name == "caprt":
            # THE MASK CASE: the max() terms still read judged=1 rt=1 (the
            # healthy W1 twin owns both maxes) -- the FAIL prose must carry
            # the broken object's OWN verdict (bad3=1) + the mask class
            assert "judged=1 rt=1 bad3=1 ranks=2 -- a cap term" in txt, txt[-500:]
            assert "the D18 mask class" in txt, txt[-500:]
        print("  C {:10s} ok={} bad={} gate_fail={}".format(name, ",".join(ok) or "-", ",".join(bad) or "-", n))
    print("ARM C: R429_KVTAGMAIN_SELFTEST_OK arms={} gates={} under {}".format(len(CASES), len(GATES), exe))

    # ---- ARM D: the boot gate under real bash, a stubbed docker
    exe = ""
    for label, lines, want, ok in BOOT_CASES:
        with tempfile.TemporaryDirectory(prefix="r429boot_") as t:
            tp = posix(t)
            with open(os.path.join(t, "engine.log"), "w", encoding="utf-8", newline="\n") as fh:
                fh.write("".join(ln + "\n" for ln in lines))
            # the engine-log seat: docker exec $CNAME grep -E <pattern> /root/serve_full.log
            script = ("#!/bin/bash\nCNAME=stub-p74t\nGATE_FAIL=0\nD=" + tp + "\n: > \"$D/markers.txt\"\n"
                      "STUB_SERVELOG=" + tp + "/engine.log\n"
                      "docker() { shift 4; grep -E \"$1\" \"$STUB_SERVELOG\"; }\n" + kv_boot
                      + "\necho SELFTEST_GATE_FAIL=$GATE_FAIL\n")
            txt, exe = bash(script)
        assert line_of(txt, "kvtag_boot_live ") == want, label + "\nGOT  " + line_of(txt, "kvtag_boot_live ")
        assert ("R429_TAG_BOOT_OK (the overlay's [kvwrap] installed seat" in txt) == ok, label
        assert ("R429_TAG_BOOT: FAIL (wrap_installed=" in txt) != ok, label
        assert gate_fail(txt) == (0 if ok else 1), label
        print("  {} -> {}".format(label, "OK" if ok else "FAIL"))
    print("ARM D: R429_KVTAGBOOT_SELFTEST_OK arms={} under {} (the ENGINE-log seat, the role-symmetry term gated at "
          "the healthy boot)".format(len(BOOT_CASES), exe))

    # ---- ARM E: the four proof blocks under a stubbed docker (the exact
    # emitted bytes; the refusals must be able to return 1 -- no rc assert)
    n_e = 0
    for pid, label, start, refused, pf, marker, ok_echo, tail, var, mounts in PROOFS:
        blk = span(runner, start, '  echo "' + refused, 1)
        with tempfile.TemporaryDirectory(prefix="r429e_") as t:
            pre, md5s = proof_vars(t)
            rc, txt, calls = st28.stub_run(t, pre + blk, marker)
            assert rc == 0 and "SELFTEST_RC=0" in txt, txt[-400:]
            assert len(calls) == 1 and calls[0][0] == "run", calls
            argv = calls[0]
            d = posix(t)
            # THE OPERAND LAW: the -c operand is the command's LAST word
            assert argv.count("-c") == 1 and len(argv) == argv.index("-c") + 2, argv
            assert argv[1:4] == ["--rm", "--network", "none"], argv
            exp = [x for v, cpath in mounts for x in ("-v", "{}/{}:{}".format(d, MOUNT_NAME[v], cpath))]
            assert argv[4:4 + len(exp)] == exp, argv
            assert argv.count("-v") == len(mounts), argv
            assert argv[-5:-2] == ["--entrypoint", "/bin/bash", IMG], argv
            op = argv[-1]
            # the command rides INSIDE the -c string (the attempt-1 signature: words after it)
            assert op.startswith("SP=/opt/venv/lib/python3.12/site-packages; find $SP/vllm_gaudi -name __pycache__ "
                                 "-type d -exec rm -rf {} + 2>/dev/null || true; export "
                                 "LD_LIBRARY_PATH=/opt/venv/lib:$SP/torch/lib;"), op[:120]
            assert "/opt/venv/bin/python " + mounts[0][1].split(":")[0] + " " in op, op[200:320]
            for v, cpath in mounts:
                sw = SWITCH.get(cpath)
                if sw is not None:
                    assert op.count(sw + (md5s["RSMD"] if v == "RUNNER_SH" else md5s[v])) == 1, (cpath, op[-240:])
            assert op.endswith(tail + md5s[var]), op[-120:]
            assert ok_echo in txt, "the host never ran its OK echo\n" + txt[-400:]
            proof = Path(t, "leg", pf)
            assert proof.is_file() and proof.read_bytes().decode("utf-8").split("\n") == [
                "STUB line one", "STUB line two", marker, ""], "the host redirect"
            assert txt.count(marker) == 1, "the host tail -3 prints the marker ONCE"
            n_e += 1
            # the marker refusal twin: the transient's marker is not the block's own
            rc2, txt2, _c2 = st28.stub_run(t, pre + blk, "R999_NOT_THE_MARKER")
            assert rc2 == 1 and refused in txt2 and ok_echo not in txt2 and "SELFTEST_RC=0" not in txt2, txt2[-400:]
            n_e += 1
            # the md5 refusal twins: each gate its own (no docker call reached)
            for bad_var, refusal in MD5_TWINS[pid]:
                bad = pre.replace("{}={}\n".format(bad_var, md5s[bad_var.removesuffix("_MD5")]),
                                  "{}={}\n".format(bad_var, "0" * 32))
                assert bad != pre, bad_var
                rc3, txt3, calls3 = st28.stub_run(t, bad + blk, marker)
                assert rc3 == 1 and refusal in txt3 and not calls3 and "SELFTEST_RC=0" not in txt3, (
                    bad_var, txt3[-300:])
                n_e += 1
            if pid == "E3":
                # the launch-path runner unreadable: the RSMD gate (an empty md5) refuses before docker
                pre2 = pre.replace("RUNNER_SH={}/runner.sh\n".format(d), "RUNNER_SH={}/absent.sh\n".format(d))
                rc4, txt4, calls4 = st28.stub_run(t, pre2 + blk, marker)
                assert (rc4, len(calls4)) == (1, 0), (rc4, calls4)
                assert "R429_MXPROOF: REFUSED (the launch-path runner" in txt4, txt4[-300:]
                n_e += 1
        print("  {} {} mounts={} argv={} -> OK; the refusal twins held".format(pid, label, len(mounts), len(argv)))
    print("ARM E: R429_PROOFBLOCK_SELFTEST_OK arms={} (4 blocks x [the run + the marker twin + every md5 twin]; the "
          "operands INSIDE the -c string)".format(n_e))

    # ---- ARM F: the hardened greps over the REAL banked outputs + the reds
    n_f = 0
    for (_pid, _label, _start, _refused, pf, marker, _ok, _tail, _var, _m), (real, real_md5, real_mark) in zip(
            PROOFS, BANKED + ((None, None, None),), strict=True):
        pat = grep_pat(marker)
        assert '"{}" "$D/{}"'.format(pat, pf) in runner, "the grep pattern's literal form"
        rows = []
        if real is not None:
            path = BANK / real
            assert base._md5_file(path) == real_md5, (real, "the banked proof output drifted")
            text = path.read_bytes().decode("utf-8", "replace")
            assert text.count(real_mark + "\n") == 1 and real_mark == marker, real
            rows.append(("the REAL " + real, text, True))
        rows.append(("a synthetic output", "prelude\n" + marker + "\n", True))
        # (a CRLF row is NOT selftestable here: MSYS grep text-mode strips the
        # \r before the match, so a CRLF line MATCHES on this host and FAILS on
        # the rig -- the rig's own grep is the authority, never this host's)
        for name, body in (("fails=1", marker.replace("fails=0", "fails=1") + "\n"),
                           ("a prefix before the marker", "(Worker_TP0 pid=962) " + marker + "\n"),
                           ("trailing text", marker + " -- extra\n"), ("EMPTY", ""),
                           ("the marker mid-line", "x " + marker + "\n")):
            rows.append((name, body, False))
        with tempfile.TemporaryDirectory(prefix="r429grep_") as t:
            for name, body, want in rows:
                with open(os.path.join(t, "proof.txt"), "wb") as fh:
                    fh.write(body.encode("utf-8"))
                txt, _exe = bash("#!/bin/bash\ngrep -q '{}' {}/proof.txt 2>/dev/null && echo MATCH || echo NOMATCH\n"
                                 .format(pat, posix(t)))
                assert txt.strip() == ("MATCH" if want else "NOMATCH"), (marker, name, txt)
                n_f += 1
        print("  F {} x{} rows ({} real)".format(marker, len(rows), "banked" if real is not None else "synthetic only"))
    print("ARM F: R429_HARDENGREP_SELFTEST_OK arms={} (the three REAL r428 proof outputs match their own greps; "
          "fails=1 / prefixed / trailing / EMPTY / mid-line never match; a CRLF row is the rig's own grep's call)"
          .format(n_f))

    # ---- ARM G: the serve delta -- the tool, then the wrapper + the ship
    # under THE RIG SIMULATOR
    n_g = 0
    tool_ok = ("R429_DELTA_SETU_PROOF_OK (both regions render clean under set -euo pipefail over the 8 knob states)",
               "R429_DELTA_PROOFS_OK (default-identity byte form + knob-on export form + the container-sim "
               "env identity, all under the target posture)")
    with tempfile.TemporaryDirectory(prefix="r429tool_") as t:
        serve, bak = Path(t, "serve_arc_b70.sh"), Path(t, "serve_arc_b70.sh.r386bak")
        serve.write_bytes(b386)
        rc, out = tool_run(serve, bak)
        assert rc == 0 and all(m in out for m in tool_ok), (rc, out[-400:])
        assert ("R429_DELTA_OK backup={} new_md5={} (+1226 bytes: the two r429 passthroughs + the doc lines; bash -n "
                "clean; forms iexp=1 ladder=1 kvtag=1)").format(bak, SERVE_R429) in out, out[-300:]
        assert serve.read_bytes() == b429 and bak.read_bytes() == b386, "the written build != the replayed bytes"
        txt, _exe = bash('#!/bin/bash\n"{}" -n "{}"\necho SELFTEST_BASH_N_RC=$?\n'.format(
            posix(base._bash_exe()), posix(str(serve))))
        assert "SELFTEST_BASH_N_RC=0" in txt, txt
        n_g += 1
        print("  G1 the tool: rc 0, the three markers, the written build == the replayed r429 bytes (byte-equal),"
              " the backup == the r386 bytes, bash -n clean")
        rc, out = tool_run(serve, bak)
        assert rc == 1 and out.startswith("R429_DELTA_REFUSED (the knob already present"), (rc, out[:200])
        assert serve.read_bytes() == b429 and bak.read_bytes() == b386, "the refusal wrote"
        n_g += 1
        print("  G2 the knob already present -> R429_DELTA_REFUSED, nothing written")
        for name, data, refusal in (("CRLF", b386 + b"\r\n", "R429_DELTA_REFUSED (CRLF bytes"),
                                    ("a drifted byte", b386 + b"\n# drift\n", "R429_DELTA_BUILD_MD5_UNEXPECTED (")):
            serve.write_bytes(data)
            rc, out = tool_run(serve, bak)
            assert rc == 1 and out.startswith(refusal) and serve.read_bytes() == data, (name, rc, out[:200])
            n_g += 1
            print("  G  {} -> {} (nothing written)".format(name, refusal))
        i = b386.index(d429.OLD_ENV.encode("utf-8")) + len(d429.OLD_ENV)
        dup = b386[:i] + d429.OLD_ENV.encode("utf-8") + b386[i:]
        serve.write_bytes(dup)
        rc, out = tool_run(serve, bak)
        assert rc == 1 and out.startswith("R429_DELTA_ANCHOR_MISS (env_region=2 doc_region=1"), (rc, out[:200])
        n_g += 1
        print("  G  a duplicated anchor -> R429_DELTA_ANCHOR_MISS (env_region=2 doc_region=1)")
    for wid, label, state, bak_state, flags, want_rc, needle, want_srv, want_bak in WRAP_CASES:
        with tempfile.TemporaryDirectory(prefix="r429w_") as t:
            env, root, log = rig_sim(t, sim_state(b386, b429, state), sim_bak(b386, bak_state), **flags)
            rc, txt = sim_run(WRAP, env)
            assert rc == want_rc and needle in txt, (wid, rc, txt[-400:])
            after = (root / SERVE_PATH).read_bytes() if (root / SERVE_PATH).is_file() else None
            assert after == sim_state(b386, b429, want_srv), (wid, "the serve file after",
                                                             md5(after) if after else None)
            bak_after = (root / BAK_PATH).read_bytes() if (root / BAK_PATH).is_file() else None
            assert bak_after == sim_bak(b386, want_bak), (wid, "the backup after")
            if wid == "W1":
                assert all(m in txt for m in tool_ok), "the tool's own markers passed through the wrapper"
            if wid == "W6":
                assert md5(b386 + FOREIGN) in txt, "the foreign build's own md5 named in the refusal"
            if wid == "W2":
                assert sim_log(log, "scp.log") == "" and "python3" not in sim_log(log, "ssh.log"), "ALREADY shipped"
            if wid == "W9":
                assert "R429_SERVE_DELTA_REFUSED (the tool did not report the pinned r429 build" in txt, txt[-400:]
            if wid == "W10":
                assert "R429_SERVE_DELTA_ROLLBACK" not in txt, "a file AT the pin must never be rolled back"
                rc2, txt2 = sim_run(WRAP, env)
                assert rc2 == 0 and "R429_SERVE_DELTA_ALREADY (" in txt2, (rc2, txt2[-300:])
            if wid == "W13":
                assert "python3" not in sim_log(log, "ssh.log"), "the tool ran on a mismatched ship"
            n_g += 1
            print("  {} {} rc={} -> {}{}".format(wid, label, rc, needle[:88], " [the re-run ALREADY]"
                                                 if wid == "W10" else ""))
    for sid, label, state, bak_state, flags, want_rc, needle in SHIP_CASES:
        with tempfile.TemporaryDirectory(prefix="r429s_") as t:
            env, root, log = rig_sim(t, sim_state(b386, b429, state), sim_bak(b386, bak_state), **flags)
            rc, txt = sim_run(SHIP, env)
            assert rc == want_rc and needle in txt, (sid, rc, txt[-400:])
            n_g += 1
            if want_rc == 0:
                assert txt.count("R429_LOCAL_MD5_OK ") == 10, "the ten local md5 lines"
                for mark in ("R429_IMAGE_OK ", "R429_NO_LEG_LIVE", "R429_W14_OK (identity qwen3.8-flashnext)",
                             "R429_SERVE_FORM_OK (", "R429_SHIP_MD5_OK (10 files: ", "R429_NEXT: the LAUNCH in a "
                             "SEPARATE ssh call"):
                    assert txt.count(mark) == 1, mark
                assert (root / LEGDIR).is_dir(), "the log dir PRE-MADE"
                assert sim_log(log, "scp.log").count("\n") == 10, "ten scp calls"
                for rel, rig, _svar, _dvar in SHIPPED:
                    assert (root / rig.lstrip("/")).read_bytes() == (ROOT / rel).read_bytes(), (rel, "the mirror")
                print("  {} {} rc=0: the ten mirrored files == the repo bytes; the log dir pre-made".format(sid, label))
            else:
                assert "R429_SHIP_MD5_OK" not in txt, sid
                assert sim_log(log, "scp.log") == "" or sid == "S10", (sid, "a refused ship copied")
                print("  {} {} rc={} -> {}".format(sid, label, rc, needle[:88]))
    print("ARM G: R429_SERVEDELTA_SELFTEST_OK arms={} (the tool + the wrapper + the ship under the rig simulator; the"
          " rollback, the swallowed-marker recovery, every refusal)".format(n_g))

    # ---- ARM H: THE PREFIX COUPLING on the host (the image's own prefixer)
    assert base._md5_file(FIXTURE) == FIXTURE_MD5 and "\r" not in FIXTURE.read_bytes().decode("utf-8")
    PFX["ns"] = {"__name__": "fixture"}
    exec(compile(FIXTURE.read_bytes().decode("utf-8"), FIXTURE.name, "exec"), PFX["ns"])
    with tempfile.TemporaryDirectory(prefix="r429pfx_") as d:
        for h, (name, make) in enumerate(CASES[:2], 1):
            sub_ = os.path.join(d, name)
            os.mkdir(sub_)
            windir, serve = materialize(sub_, make(), via="prefixer")
            if name == "colored":
                assert b"\x1b[0;36m(Worker_TP1 pid=1068)\x1b[0;0m [kvwrap]" in Path(serve).read_bytes(), \
                    "the colored branch never fired"
            assert b"\r" not in Path(serve).read_bytes()
            rc, out, err = run_kv(windir, serve, reader=kv_py)
            assert rc == 0 and err == "" and out == census[name], name + ": the prefixer's bytes read differently"
            print("  H{} {} through the image's own prefixer: the census BYTE-EQUAL to the string twin".format(h, name))
    print("ARM H: R429_PREFIX_SELFTEST_OK arms=2 (the fixture md5 {} == the extracted _add_prefix)".format(FIXTURE_MD5))

    print("R429_GATES_SELFTEST_OK A8 B{} C{} D{} E{} F{} G{} H2 (runner md5 {}, ship md5 {}, wrapper md5 {})".format(
        len(CASES) + 3, len(CASES), len(BOOT_CASES), n_e, n_f, n_g, RUNNER_MD5, SHIP_MD5, WRAP_MD5))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
