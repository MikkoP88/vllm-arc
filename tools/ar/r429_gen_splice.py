"""r429 -- the splice flow: derive() over the tracked r428 runner + ship.

Order of edits (every count measured against the bytes AFTER the steps
above it):
  (0)  the sources, md5-gated: the tracked r428 runner (the cell-C body +
       the battery v2 + the mx census v2) + its ship tool
  (1)  the pins: the r428 pin set proven on the SOURCE body (the kit rows
       three-way MINUS the adapter -- the r429 patch moved the tracked
       adapter off the image's installed bytes: derive_adapter proves the
       installed pin is a COMMITTED version of the same path and HEAD is
       the patched blob, two readers each), the r427 / r428 vehicles
       RE-DERIVED by their own makers (they ride r429 BYTE-IDENTICAL), the
       r429 overlay by ITS OWN maker (the r427 vehicle + ONE blank line +
       the r429 block), the tag proof + the patched adapter + the serve
       delta tool disk == HEAD == pin, and THE SERVE CHAIN r372 -> r383 ->
       r386 -> r429 REPRODUCED from tracked bytes (each stage cross-read
       against the next tool's own CURRENT_MD5)
  (2)  the pin blocks: the leg dir, the serve pins (+ the two r429
       passthrough FORMs), the overlay pins (the r429 overlay in the bind
       seat + the r427 vehicle + the tag proof + the patched adapter), the
       mx proof pin comment, the launch-path runner
  (3)  the serve gate: the header, the refusal text, the r386 backup, the
       LADDER + KVTAG FORM gate (the no-op class: without the passthrough
       line the arm env never crosses docker exec), the OK text
  (4)  the three carried proofs' HARDENED greps (the OK marker with its
       checks= / fails=0 tail only) + the mx proof's operands (the r427
       VEHICLE as the overlay operand -- its P0c prefix law is the r424
       bytes + the r427 block, never the r429 overlay -- + the PATCHED
       adapter mounted from the leg's own ship dir) + the r429 tag proof
       preflight before the W14 stop (its own gates, docker block, echo)
  (5)  the kvtag census function + its main block (THE r429 DELIVERABLE's
       reader + eight gates) + the boot gate + the stale-container law +
       the cell-C serve env (the adapter bind + the arm env)
  (6)  THE r428_ id swap under the mx marker's SENTINEL (the proof prints
       ITS OWN R428_MXPROOF_OK; the runner greps by that name -- exactly
       three tokens survive) + the ledger id + the verdict marker rename
  (7)  the banner + the NEXT lines (R429_ prefixes, read after the swap)
  (8)  THE QUOTE LAW over the final body (FOUR seats)
  (9)  the head + the ship (the pinned runner md5 from the EMITTED bytes;
       the launch-window witness + THE RUNNER_SH THREE-WAY WITNESS)
"""

import hashlib
import importlib.util
import re
import subprocess
import sys

import r383_serve_delta as delta383
import r425_make_runner as prev
import r427_gen_splice as gs27
import r428_gen_splice as gs28
import r429_gen_text as text
import r429_serve_delta as delta429
import r429_shell_blocks as sb

base = prev.base

SRC_REL = "tools/ar/r428_genfix_mxrt_p74t.sh"
SRC_MD5 = "0ec9f8d878617a534e283a0d864e1efb"
SHIP_SRC_REL = "tools/ar/r428_ship_genfix.sh"
SHIP_SRC_MD5 = "087c2ef5e6daf121ae69c1b914a71cdc"

OUT_REL = "tools/ar/r429_kvtag_ladder_p74t.sh"
SHIP_OUT_REL = "tools/ar/r429_ship_kvtag.sh"
DELTA_OUT_REL = "tools/ar/r429_serve_delta.sh"
DIFF_DIR_REL = "tools/ar/r429_overlays"
DIFF_RUNNER_REL = DIFF_DIR_REL + "/DERIVATION-r429_kvtag_ladder_p74t.sh.diff"
DIFF_SHIP_REL = DIFF_DIR_REL + "/DERIVATION-r429_ship_kvtag.sh.diff"

LEGDIR = "/root/build/p77_r429_kvtag_ladder"
RUNNER_SH = "/root/build/r429_kvtag_ladder_p74t.sh"
LAUNCH = ("nohup setsid bash " + RUNNER_SH + " > " + LEGDIR
          + "/leg.log 2>&1 < /dev/null &")

# ---- THE VEHICLES' PINS (the r427 + r428 vehicles ride BYTE-IDENTICAL; the
# r429 overlay is its maker's emitted bytes; the tag proof + the patched
# adapter + the delta tool are tracked at HEAD -- the in-image proofs are
# the proofs of record) ----
VEHICLE_REL = gs27.MXRT_REL            # the r427 vehicle (the r429 overlay's source)
VEHICLE_MD5 = gs27.MXRT_MD5
R424_REL, R424_MD5 = gs27.R424_REL, gs27.R424_MD5
ORACLE_REL, ORACLE_MD5 = gs27.ORACLE_REL, gs27.ORACLE_MD5
MXPROOF_REL, MXPROOF_MD5 = gs28.MXPROOF_REL, gs28.MXPROOF_MD5
OVERLAY_REL = "tools/ar/r429_overlays/r429_kvtag_probe_det.py"
OVERLAY_MD5 = "ea6156c4711f17c478417c97af0a713e"
TAGPROOF_REL = "tools/ar/r429_tagproof.py"
TAGPROOF_MD5 = "5f51503170439cb8aea0a65d21ea63a9"
ADAPTER_REL = "vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py"
ADAPTER_MD5 = "a7b3bbf6ac5d6f5270550bdc09dd444e"
INSTALLED_ADAPTER_MD5 = "49f4d10b7920539151493044fbaab328"  # the r421 kit bytes the p74t image installed
KVTAG_BLOCK_MAKE = "tools/ar/r429_kvtag_block.py"
DELTA_REL = "tools/ar/r429_serve_delta.py"
DELTA_MD5 = "b9d909a31755329844576d1a01b6ce8a"

# ---- THE SERVE CHAIN (every stage a tracked file; the build md5s are
# DERIVED by replaying the deltas -- the typed pins here are the SECOND
# reader, cross-checked against the replay and against each tool's own
# CURRENT_MD5) ----
R372_REL, R372_TOOL_MD5 = "tools/serve_arc_b70.sh", "e344f6fa95a20a626416155eab87a0bf"
R383_REL, R383_TOOL_MD5 = "tools/ar/r383_serve_delta.py", "d4c7278621165fa1cef1902a24793f6d"
R386_REL = "results/2026-12-08-p77-r386-specgraph/r386_serve_delta.py"
R386_TOOL_MD5 = "21eed98d61ff0d34eadb8326850cb716"
SERVE_R383_MD5 = "3039353f870d7912c489d1ee00357833"
SERVE_R386_MD5 = "c02fa7a2ea0b999eb6c74b3316e53ecc"   # the rig's file before the r429 delta
SERVE_R429_MD5 = "24017a9544c43d3b0397e3003bfcdbd3"   # the rig's file after it (the leg's pin)

CONST_RE = re.compile(r"(?m)^([A-Z0-9_]+)=([0-9a-f]{32})(?:[ \t]+#.*)?$")

# ---- the r428 source anchors (every one a whole source line / region) ----
W14_STOP_HEAD = "# ---- W14 stop (owns host port 8000; stopped, never killed) ----\n"
MX_INSERT_ANCHOR = "fi\n\n" + W14_STOP_HEAD   # the mx proof block's close + the W14 header
RAM_HEAD = "# ---- the RAM-budget gate ----\n"
CHURN_DEF = "churn_cell() {  # THE CHURN-CELL GATE"
KV_FUNC_ANCHOR = "}\n\n" + CHURN_DEF
SENTINEL = "\x00THE-MX-PROOF-S-OWN-MARKER\x00"   # id-free: the swap must not touch it
RSMD_NOTE_OLD = "the mx proof's arm T extracts THIS leg's census seat from those bytes"
RSMD_NOTE_NEW = "the mx + tag proofs' arm T extract THIS leg's census seats from those bytes"

# ---- the ship body's r428 anchors (read AFTER its id swap where they carry
# an R429_ marker) ----
SHIP_SERVE_PINS_OLD = (
    "SERVE_MD5=c02fa7a2ea0b999eb6c74b3316e53ecc   # the rig-side r386 build pin\n"
    "SERVE_BAK_MD5=3039353f870d7912c489d1ee00357833  # the rig-side r383 backup\n")
SHIP_SERVE_COMMENT_OLD = (
    "# the serve build law, RIG-SIDE (the r388/r391 precedent: the r386 build\n"
    "# is the rig's persisted file -- verified in place, NEVER re-shipped)\n")
SHIP_SERVE_COMMENT_NEW = (
    "# the serve build law, RIG-SIDE (the r388/r391 precedent + the r429\n"
    "# delta: the r429 build is the rig's persisted file -- the r386 build +\n"
    "# the two r429 passthroughs, applied by tools/ar/r429_serve_delta.sh\n"
    "# BEFORE this ship; verified in place, NEVER re-shipped)\n")
SHIP_SERVE_REFUSE_OLD = (
    "!= the r386 build $SERVE_MD5 -- restore per the r386 recipe BEFORE this ship; never ship the repo's"
    " r372-lineage copy over it)")
SHIP_SERVE_REFUSE_NEW = (
    "!= the r429 build $SERVE_MD5 -- run tools/ar/r429_serve_delta.sh BEFORE this ship [the r386 build"
    " + the two r429 passthroughs]; never ship the repo's r372-lineage copy over it)")
SHIP_SERVE_OK_PREFIX = 'echo "R429_SERVE_FORM_OK ('
SHIP_SERVE_OK = (
    "echo \"R429_SERVE_FORM_OK (the rig's serve_arc_b70.sh == the r429 build $SERVE_MD5 [the r386 build"
    " + the two default-identical r429 passthroughs -- the runner counts both FORMs] + the r386 backup"
    " restorable @ $SERVE_BAK_MD5 -- VERIFIED IN PLACE, never re-shipped)\"")
SHIP_MX_VERIFY = (
    'R=$(ssh "$RIG" "md5sum $DST428/r428_mxproof.py | cut -d\' \' -f1" < /dev/null)\n'
    '[ "$R" = "$MXPROOF_MD5" ] \\\n'
    '  || { echo "R429_SHIP_MD5_MISMATCH r428_mxproof.py rig=$R local=$MXPROOF_MD5"; exit 1; }\n')


def _new_ship_lines(serve_md5, bak_md5):
    """The ship's r429 additions, every md5 the generator's own pin."""
    return {
        "pins": (
            "TAGOVERLAY=" + OVERLAY_REL + "\nTAGOVERLAY_MD5=" + OVERLAY_MD5 + "\n"
            "TAGPROOF=" + TAGPROOF_REL + "\nTAGPROOF_MD5=" + TAGPROOF_MD5 + "\n"
            "ADAPTER=" + ADAPTER_REL + "\nADAPTER_MD5=" + ADAPTER_MD5 + "\n"),
        "checks": (
            'check_md5 "$TAGOVERLAY" "$TAGOVERLAY_MD5" "the r429 probe overlay"\n'
            'check_md5 "$TAGPROOF" "$TAGPROOF_MD5" "the tag proof"\n'
            'check_md5 "$ADAPTER" "$ADAPTER_MD5" "the patched adapter"\n'),
        "scp": (
            'scp -q "$REPO/$TAGOVERLAY" "$RIG:$DST429/r429_kvtag_probe_det.py"\n'
            'scp -q "$REPO/$TAGPROOF" "$RIG:$DST429/r429_tagproof.py"\n'
            'scp -q "$REPO/$ADAPTER" "$RIG:$DST429/vllm_v1_adapter.py"\n'),
        "verify": (
            'R=$(ssh "$RIG" "md5sum $DST429/r429_kvtag_probe_det.py | cut -d\' \' -f1" < /dev/null)\n'
            '[ "$R" = "$TAGOVERLAY_MD5" ] \\\n'
            '  || { echo "R429_SHIP_MD5_MISMATCH r429_kvtag_probe_det.py rig=$R local=$TAGOVERLAY_MD5";'
            ' exit 1; }\n'
            'R=$(ssh "$RIG" "md5sum $DST429/r429_tagproof.py | cut -d\' \' -f1" < /dev/null)\n'
            '[ "$R" = "$TAGPROOF_MD5" ] \\\n'
            '  || { echo "R429_SHIP_MD5_MISMATCH r429_tagproof.py rig=$R local=$TAGPROOF_MD5"; exit 1; }\n'
            'R=$(ssh "$RIG" "md5sum $DST429/vllm_v1_adapter.py | cut -d\' \' -f1" < /dev/null)\n'
            '[ "$R" = "$ADAPTER_MD5" ] \\\n'
            '  || { echo "R429_SHIP_MD5_MISMATCH vllm_v1_adapter.py rig=$R local=$ADAPTER_MD5"; exit 1; }\n'),
        "serve_pins": (
            "SERVE_MD5=" + serve_md5 + "   # the rig-side r429 build pin\n"
            "SERVE_BAK_MD5=" + bak_md5 + "  # the rig-side r386 backup\n"),
    }


# ------------------------------------------------------------ the derivations
def _git(*args):
    proc = subprocess.run(["git", *args], cwd=str(prev.ROOT), stdin=subprocess.DEVNULL,
                          capture_output=True, timeout=300)
    if proc.returncode != 0:
        prev._fail("git " + args[0], proc.stderr.decode("utf-8", "replace").strip()[:200])
        return b""
    return proc.stdout


def _blob_md5(rev, rel):
    return hashlib.md5(_git("show", rev + ":" + rel)).hexdigest()


def derive_adapter(body, report):
    """THE ADAPTER'S TWO BLOBS: the p74t image installed the r421 kit adapter
    (the bank row == the runner's KIT_MD5 == a COMMITTED blob of this path);
    the r429 patch is HEAD's blob == the tracked tree. The leg binds the
    HEAD bytes over the installed path (ARC_PD_LMCDIAG_AD) -- never a
    re-pinned kit row: the installed bytes are the image's, the patch is
    the leg's own vehicle."""
    installed = base.KIT_MD5_R421
    if installed != INSTALLED_ADAPTER_MD5:
        prev._fail("the installed adapter pin", f"base.KIT_MD5_R421={installed} != {INSTALLED_ADAPTER_MD5}")
    disk = base._md5_file(prev.ROOT / ADAPTER_REL)
    head = _blob_md5("HEAD", ADAPTER_REL)
    if disk != ADAPTER_MD5 or head != ADAPTER_MD5:
        prev._fail("the patched adapter", f"disk={disk} HEAD={head} pin={ADAPTER_MD5}")
    consts = dict(CONST_RE.findall(body))
    if consts.get("KIT_MD5") != installed:
        prev._fail("the runner's KIT_MD5", f"{consts.get('KIT_MD5')!r} != the installed {installed}")
    row = [m for r, m in prev.KIT_ROWS if r == ADAPTER_REL]
    if row != [installed]:
        prev._fail("the bank's installed adapter row", f"{row!r} != [{installed}]")
    found = [c for c in _git("log", "--format=%H", "--", ADAPTER_REL).decode().split()
             if _blob_md5(c, ADAPTER_REL) == installed]
    if not found:
        prev._fail("the installed adapter pin", "not a COMMITTED version of " + ADAPTER_REL)
    if head == installed:
        prev._fail("the patched adapter", "HEAD still carries the pre-r429 adapter")
    if found:
        report.append(f"R429_ADAPTER_OK head={head} installed={installed} installed_at={found[0][:8]}")


def derive_pins_r429(body, report):
    """The r428 PIN SET on the SOURCE body: the r425 set with its overlay row
    on the r427 vehicle (the r428 splice's own re-pin) and WITHOUT the
    adapter row (derive_adapter proves that one by its own two blobs)."""
    rc = list(prev.RUNNER_CONSTS)
    rows = list(prev.KIT_ROWS)
    if sum(1 for n, _ in rc if n == "OVERLAY_DET_MD5") != 1:
        prev._fail("the pin set", "OVERLAY_DET_MD5 is not exactly one r425 runner constant")
    if sum(1 for r, _ in rows if r == ADAPTER_REL) != 1:
        prev._fail("the kit rows", "the adapter is not exactly one r425 kit row")
    prev.RUNNER_CONSTS = tuple((n, VEHICLE_MD5 if n == "OVERLAY_DET_MD5" else m) for n, m in rc)
    prev.KIT_ROWS = tuple((r, m) for r, m in rows if r != ADAPTER_REL)
    try:
        prev.derive_pins(body, report)
    finally:
        prev.RUNNER_CONSTS = tuple(rc)
        prev.KIT_ROWS = tuple(rows)
    derive_adapter(body, report)


def derive_vehicles_r429(report):
    """THE VEHICLES by their OWN makers, re-derived at emit time and
    md5-gated against their pins (two readers, one pin): the r427 / r428
    vehicles through the r428 splice's own derivation (byte-identical on
    r429), the r429 overlay by ITS maker (src= the r427 vehicle, new= the
    overlay), the tag proof + the patched adapter + the delta tool from the
    tracked tree == HEAD == pin."""
    kv = gs27._maker(KVTAG_BLOCK_MAKE, "R429_KVTAG_BLOCK_OK", "the r429 overlay maker")
    report.append("R429_KVTAG_BLOCK " + kv)
    m = re.search(r" src=([0-9a-f]{32}) new=([0-9a-f]{32}) ", kv)
    if not m or m.group(1) != VEHICLE_MD5 or m.group(2) != OVERLAY_MD5:
        prev._fail("the r429 overlay maker",
                   f"its own src=/new= md5s {m.groups() if m else None} != ({VEHICLE_MD5}, {OVERLAY_MD5})")
    gs28.derive_vehicles(report)
    for rel, pin, what in ((OVERLAY_REL, OVERLAY_MD5, "the r429 probe overlay"),
                           (TAGPROOF_REL, TAGPROOF_MD5, "the tag proof"),
                           (ADAPTER_REL, ADAPTER_MD5, "the patched adapter"),
                           (DELTA_REL, DELTA_MD5, "the serve delta tool")):
        try:
            data = (prev.ROOT / rel).read_bytes()
        except OSError as exc:
            prev._fail(what, str(exc))
            continue
        disk = hashlib.md5(data).hexdigest()
        head = _blob_md5("HEAD", rel)
        if disk != pin or head != pin:
            prev._fail(what, f"disk={disk} HEAD={head} pin={pin}")
        if b"\r" in data:
            prev._fail(what, "CR bytes")
    report.append("R429_VEHICLES_OK overlay=" + OVERLAY_MD5 + " vehicle=" + VEHICLE_MD5
                  + " tagproof=" + TAGPROOF_MD5 + " adapter=" + ADAPTER_MD5
                  + " mxproof=" + MXPROOF_MD5 + " r424=" + R424_MD5 + " oracle_v2=" + ORACLE_MD5
                  + " delta=" + DELTA_MD5)


def _load(path, name):
    # the bank-pyc law: exec_module writes a __pycache__/*.pyc beside the
    # source unless bytecode writing is off -- several of these sources live
    # INSIDE frozen results/ banks (r342's manifest covers every file), so a
    # stray pyc breaks the bank-digest gate; never import a banked file with
    # bytecode writing on
    was = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location(name, str(prev.ROOT / path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.dont_write_bytecode = was


def _delta(data, pairs, what):
    for old, new in pairs:
        n = data.count(old.encode("utf-8"))
        if n != 1:
            prev._fail(what, f"an anchor occurs {n}x (want 1): {old[:60]!r}")
        data = data.replace(old.encode("utf-8"), new.encode("utf-8"))
    return data


def derive_serve(report):
    """THE SERVE CHAIN reproduced from tracked bytes: the r372 repo form +
    the r383 delta -> the r383 build + the r386 delta -> the r386 build
    (the rig's file before this leg) + the r429 delta -> THE r429 BUILD.
    Each stage's md5 is cross-read against the NEXT tool's own CURRENT_MD5
    pin, then against the typed pins here (the second reader). -> (the r429
    build md5, the r386 build md5) = the runner's and ship's serve pins."""
    for rel, pin, what in ((R372_REL, R372_TOOL_MD5, "the r372 repo form"),
                           (R383_REL, R383_TOOL_MD5, "the r383 delta tool"),
                           (R386_REL, R386_TOOL_MD5, "the r386 delta tool"),
                           (DELTA_REL, DELTA_MD5, "the r429 delta tool")):
        got = base._md5_file(prev.ROOT / rel)
        if got != pin:
            prev._fail(what, f"md5 {got} != the pinned {pin}")
    delta386 = _load(R386_REL, "r386_serve_delta")
    b372 = (prev.ROOT / R372_REL).read_bytes()
    b383 = _delta(b372, ((delta383.OLD_SPEC, delta383.NEW_SPEC), (delta383.OLD_DOC, delta383.NEW_DOC)),
                  "the r383 delta")
    m383 = hashlib.md5(b383).hexdigest()
    if m383 != delta386.CURRENT_MD5:
        prev._fail("the r386 tool's own pin", f"CURRENT_MD5={delta386.CURRENT_MD5} != the replayed r383 build {m383}")
    b386 = _delta(b383, ((delta386.OLD_ENV, delta386.NEW_ENV), (delta386.OLD_DOC, delta386.NEW_DOC)),
                  "the r386 delta")
    m386 = hashlib.md5(b386).hexdigest()
    if m386 != delta429.CURRENT_MD5:
        prev._fail("the r429 tool's own pin", f"CURRENT_MD5={delta429.CURRENT_MD5} != the replayed r386 build {m386}")
    b429 = _delta(b386, ((delta429.OLD_ENV, delta429.NEW_ENV), (delta429.OLD_DOC, delta429.NEW_DOC)),
                  "the r429 delta")
    m429 = hashlib.md5(b429).hexdigest()
    if (m383, m386, m429) != (SERVE_R383_MD5, SERVE_R386_MD5, SERVE_R429_MD5):
        prev._fail("the typed serve pins", f"replayed r383/r386/r429 = {m383}/{m386}/{m429}")
    # the r429 build's own FORM census + the two bind knobs the leg's env
    # chain rides (each exactly once in the build)
    for form in (delta429.LADDER_FORM, delta429.KVTAG_FORM,
                 "${IEXP_W13B:+export IEXP_W13B=${IEXP_W13B};}",
                 "${ARC_PD_LMCDIAG_DET:+", "${ARC_PD_LMCDIAG_AD:+"):
        n = b429.count(form.encode("utf-8"))
        if n != 1:
            prev._fail("the r429 build", f"the form {form!r} occurs {n}x (want 1)")
    if b"\r" in b429:
        prev._fail("the r429 build", "CR bytes")
    report.append(f"R429_SERVE_CHAIN_OK r372={hashlib.md5(b372).hexdigest()} r383={m383} r386={m386}"
                  f" r429={m429} bytes={len(b372)}/{len(b383)}/{len(b386)}/{len(b429)}")
    return m429, m386


def quote_law(body, report):
    """THE QUOTE LAW at FOUR seats (the r427 law, the tag proof added):
    every offline-proof docker command opens its single-quoted -c operand
    on the  'SP=  line; that line must END OUTSIDE the single quotes (an
    even count) and the NEXT line must be its host redirect. bash -n is
    BLIND to the class; this reader is not."""
    lines = body.split("\n")
    seats = [i for i, ln in enumerate(lines) if ln.startswith("  'SP=")]
    bad = []
    for i in seats:
        n = lines[i].count("'")
        if n % 2:
            bad.append("body line {} ENDS INSIDE its single quotes ({} quotes)".format(i + 1, n))
        nxt = lines[i + 1] if i + 1 < len(lines) else "<EOF>"
        if not gs27.REDIRECT_RE.fullmatch(nxt):
            bad.append("body line {}: the host redirect did not follow ({!r})".format(i + 2, nxt[:70]))
    report.append("    [quote law] proof command seats={} (want 4) violations={}".format(len(seats), len(bad)))
    for b in bad:
        report.append("    [quote law] " + b)
    if len(seats) != 4 or bad:
        prev._fail("the quote law", "{} seats (want 4), {} violations: {}".format(len(seats), len(bad), bad[:3]))


def derive():
    src = prev.read_src(SRC_REL, SRC_MD5)
    stext = prev.read_src(SHIP_SRC_REL, SHIP_SRC_MD5)
    report = []
    body = src[src.index("set -uo pipefail"):]
    carried = body

    # ---- (1) the pins + the vehicles + the serve chain ----
    derive_pins_r429(body, report)
    derive_vehicles_r429(report)
    serve_md5, bak_md5 = derive_serve(report)
    oracle_v2 = gs27._oracle_text()
    mx_prefix = gs27._mx_prefix(body)
    report.append(f"R429_MXPREFIX_OK len={len(mx_prefix)} oracle_v2_bytes={len(oracle_v2)}")
    if not (sb.KV_MAIN.startswith("# ---- THE KVTAG CENSUS + GATES (")
            and sb.KV_MAIN.endswith('echo "R429_TAG_END $(date -u +%Y-%m-%dT%H:%M:%SZ) $KTV"\n')):
        prev._fail("the kvtag gate block", "its first line / last line moved (the span witness)")
    if not (sb.KV_FUNC.startswith("kvtag_census_all() {") and sb.KV_FUNC.endswith("PYEOF\n}\n")):
        prev._fail("the kvtag census function", "its first line / last close moved (the span witness)")
    n_fail_arm = sb.KV_MAIN.count("GATE_FAIL=$((GATE_FAIL+1))")
    if n_fail_arm != len(sb.KV_GATES):
        prev._fail("the kvtag gate block", f"{n_fail_arm} FAIL arms (want {len(sb.KV_GATES)})")
    n_seat = body.count("  'SP=")
    if n_seat != 3:
        prev._fail("the proof seats", f"the source carries {n_seat} seats (want 3)")
    pins = {"OVERLAY_DET_MD5": OVERLAY_MD5, "VEHICLE_DET_MD5": VEHICLE_MD5,
            "TAGPROOF_MD5": TAGPROOF_MD5, "ADAPTER_PATCH_MD5": ADAPTER_MD5}

    # ---- (2) the pin blocks (pre-swap bytes) ----
    body = prev.rep1(body, text.D_OLD, text.D_NEW, "the leg dir")
    body = prev.rep1(body, text.SERVE_PINS_OLD,
                     base.fill(text.SERVE_PINS_NEW, {"SERVE_MD5": serve_md5, "SERVE_BAK_MD5": bak_md5}, set()),
                     "the serve pins")
    body = prev.rep1(body, text.PINS_OVERLAY_OLD, base.fill(text.PINS_OVERLAY_NEW, pins, set()),
                     "the overlay pins")
    body = prev.rep1(body, text.MXPROOF_PIN_OLD, text.MXPROOF_PIN_NEW, "the mx proof pin comment")
    body = prev.lrep(body, text.RUNNER_SH_PREFIX, text.RUNNER_SH, "the runner_sh pin")
    body = prev.rep1(body, text.RUNNER_SH_NOTE_OLD, text.RUNNER_SH_NOTE_NEW, "the runner_sh note")

    # ---- (3) the serve gate ----
    body = prev.rep1(body, text.SERVE_HEAD_OLD, text.SERVE_HEAD_NEW, "the serve gate header")
    body = prev.rep1(body, text.SERVE_REFUSE_OLD, text.SERVE_REFUSE_NEW, "the serve refusal text")
    body = prev.rep1(body, text.BAK_OLD, text.BAK_NEW, "the serve backup path")
    body = prev.rep1(body, text.BAKTXT_OLD, text.BAKTXT_NEW, "the serve backup text")

    # ---- (4) the proofs: the overlay refusal, the hardened greps, the mx
    # operands, the tag proof preflight ----
    body = prev.rep1(body, text.OVERLAY_FAIL_OLD, text.OVERLAY_FAIL_NEW, "the overlay refusal text")
    body = prev.rep1(body, text.R420_GREP_OLD, text.R420_GREP_NEW, "the r420 proof grep")
    body = prev.rep1(body, text.RT_GREP_OLD, text.RT_GREP_NEW, "the rt proof grep")
    body = prev.rep1(body, text.MX_GREP_OLD, text.MX_GREP_NEW, "the mx proof grep")
    body = prev.rep1(body, text.MX_HEAD_COMMENT_OLD, text.MX_HEAD_COMMENT_NEW, "the mx preflight comment")
    body = prev.brep(body, text.MX_MOUNT_START, text.MX_MOUNT_END, text.mx_mount_new(mx_prefix),
                     "the mx proof docker block")
    body = prev.rep1(body, text.MX_OK_OLD, text.MX_OK_NEW, "the mx preflight OK text")

    # ---- (5) the kvtag census + the boot gate + the stale-container law +
    # the cell-C serve env ----
    body = prev.rep1(body, KV_FUNC_ANCHOR, "}\n\n" + sb.KV_FUNC[:-1] + "\n\n" + CHURN_DEF,
                     "the kvtag census function")
    body = prev.rep1(body, "\n" + RAM_HEAD, "\n" + sb.KV_MAIN + "\n" + RAM_HEAD,
                     "the kvtag gate block")
    # THE BOOT GATE'S SEAT: after the r421 boot census echo -- the engine's
    # own log is readable there (health + identity passed); bootC.txt
    # carries ONLY the serve script's echoes [the r428 bank: 6 lines].
    census_echo = prev.line_at(body, 'echo "r421_boot_census ', "the r421 boot census echo")
    body = prev.rep1(body, census_echo, census_echo + sb.KV_BOOT_BLOCK, "the kvtag boot gate")
    body = prev.rep1(body, text.SERVE_ENV_ANCHOR, text.STALE_CONTAINER + text.SERVE_ENV_ANCHOR,
                     "the stale-container law")
    body = prev.rep1(body, text.SERVE_ENV_OLD, text.SERVE_ENV_NEW, "the cell-C serve env")
    body = prev.rep_n(body, text.VERDICT_TERM_OLD, text.VERDICT_TERM_NEW, 2, "the verdict term")

    # ---- (6) THE r428_ id swap under the mx marker's sentinel ----
    if body.count("R428_MXPROOF_OK") != 3:
        prev._fail("the mx marker", f"{body.count('R428_MXPROOF_OK')} tokens before the swap (want 3)")
    body = body.replace("R428_MXPROOF_OK", SENTINEL)
    body = re.sub(r"R428_", "R429_", body)
    body = body.replace(SENTINEL, "R428_MXPROOF_OK")
    if body.count("R428_") != 3:
        prev._fail("the id swap", f"{body.count('R428_')} R428_ tokens survive (want 3: the mx marker alone)")
    body = prev.rep_n(body, "r428_hypotheses", "r429_hypotheses", 2, "the ledger id")
    body = prev.rep_n(body, "R429_GENFIX_VERDICT", "R429_KVTAG_VERDICT", 2, "the verdict marker")

    # ---- the post-swap seats (their anchors carry R429_ markers) ----
    body = prev.rep1(body, text.PASSN_LINE_OLD, text.PASSN_LINE_OLD + text.PASSN_KV_GATE,
                     "the r429 passthrough FORM gate")
    body = prev.lrep(body, text.SERVE_OK_PREFIX, text.SERVE_OK, "the serve OK text")
    body = prev.rep1(body, text.R4MD_GATE_END, text.R4MD_GATE_END + text.VEHMD_ADMD_GATES,
                     "the vehicle + adapter md5 gates")
    body = prev.rep1(body, MX_INSERT_ANCHOR, "fi\n\n" + text.tag_block(mx_prefix) + W14_STOP_HEAD,
                     "the tag proof preflight")
    body = prev.rep1(body, RSMD_NOTE_OLD, RSMD_NOTE_NEW, "the runner md5 gate text")
    body = prev.lrep(body, text.CELLC_BEGIN_PREFIX, text.CELLC_BEGIN, "the cell-C begin echo")

    # ---- (7) the banner + the NEXT lines ----
    body = prev.lrep(body, 'echo "R429_LMC_BEGIN ', text.BEGIN, "the leg banner")
    body = prev.lrep(body, '  echo "R429_NEXT: the GREEN close-out through THE GATED LANDING TOOL',
                     text.NEXT_GREEN, "the GREEN next line")
    body = prev.lrep(body, '  echo "R429_NEXT: read the corpora FIRST -- ', text.NEXT_RED,
                     "the RED next line")

    # ---- (8) THE QUOTE LAW over the final body ----
    quote_law(body, report)

    # ---- (9) the head + the ship ----
    head = base.fill(text.HEAD_A, {"SRC_MD5": SRC_MD5, "LAUNCH": LAUNCH}, set()) + text.HEAD_B
    runner = "#!/bin/bash\n" + head + body
    ship, runner_md5 = build_ship(stext, runner, serve_md5, bak_md5)
    delta_sh = base.fill(text.DELTA_SH, {"TOOL_MD5": DELTA_MD5, "SERVE_MD5": serve_md5,
                                         "SERVE_BAK_MD5": bak_md5}, set())
    raw_extra = [text.HEAD_A, text.HEAD_B, text.PINS_OVERLAY_NEW, text.PASSN_KV_GATE, text.VEHMD_ADMD_GATES,
                 text.tag_block(mx_prefix), text.STALE_CONTAINER, sb.KV_FUNC, sb.KV_MAIN, sb.KV_BOOT_BLOCK, oracle_v2]
    return {"runner": runner, "ship": ship, "delta_sh": delta_sh, "md5": runner_md5, "carried": carried,
            "report": report, "raw_extra": raw_extra, "oracle_v2": oracle_v2,
            "serve_md5": serve_md5, "bak_md5": bak_md5, "mx_prefix": mx_prefix}


def build_ship(stext, runner, serve_md5, bak_md5):
    """The r429 ship: the r428 body under the id swaps, the pinned runner
    md5 computed from the EMITTED bytes, a fresh header whose unchanged
    bullets / refuse / launch blocks are EXTRACTED from the r428 header
    (the refuse block's serve text + recipe re-told: THREE steps, the
    serve delta FIRST), the r429 vehicles in the clean loop + the md5
    checks + the scp set + the rig-side verify, the serve gates re-pointed
    at the r429 build + the r386 backup, and the launch echo."""
    runner_md5 = hashlib.md5(runner.encode("utf-8")).hexdigest()
    new = _new_ship_lines(serve_md5, bak_md5)
    b416 = prev.bext(stext, "#   - the r416 control overlay (the committed r416 bytes: the N2 twin --\n",
                     "#     the stride-blind readback stays INERT beside the wrap)\n", "the ship r416 bullet")
    b420 = prev.bext(stext, "#   - the offline CPU proof (r420_probeproof_p74s.py: the r418 recipe,\n",
                     "#     FAIL = REFUSAL, no live leg on a broken vehicle)\n", "the ship r420 proof bullet")
    brt = prev.bext(stext, "#   - the rt registry's offline CPU proof (r424_rtproof.py: the same\n",
                    "#     FAIL = REFUSAL, no live leg on an unreadable registry)\n", "the ship rt proof bullet")
    refuse = prev.bext(stext, text.REFUSE_START, text.REFUSE_END, "the ship refusal block")
    for old, repl in text.REFUSE_EDITS:
        refuse = prev.rep1(refuse, old, repl, "the ship refusal block edit")
    launch = prev.bext(stext, text.LAUNCH_START, text.LAUNCH_END, "the ship launch block")
    head = (text.SHIP_INTRO + text.SHIP_429_BULLETS + text.SHIP_VMX_BULLETS + b416 + b420 + brt
            + text.SHIP_RUNNER_BULLET
            + base.fill(text.SHIP_DERIVED, {"SHIP_SRC_MD5": SHIP_SRC_MD5}, set()) + refuse + launch
            + text.SHIP_HARDSTOP)
    # THE HEADER-BULLET CENSUS: every bullet exactly once
    for needle in ("#   - THE r429 probe overlay (tools/ar/r429_overlays/\n",
                   "#   - THE r429-PATCHED ADAPTER (vllm_gaudi/xpu/patches/lmcint/\n",
                   "#   - THE KVTAG LADDER's offline CPU proof (r429_tagproof.py: the same\n",
                   "#   - the r427 probe VEHICLE (tools/ar/r427_overlays/\n",
                   "#   - the mx registry's offline CPU proof (r428_mxproof.py: the r428\n",
                   "#   - the r424 probe overlay (tools/ar/r424_overlays/r424_rt_probe_det.py\n",
                   "#   - the r416 control overlay (the committed r416 bytes: the N2 twin --\n",
                   "#   - the offline CPU proof (r420_probeproof_p74s.py: the r418 recipe,\n",
                   "#   - the rt registry's offline CPU proof (r424_rtproof.py: the same\n",
                   "#   - the derived runner (r429_kvtag_ladder_p74t.sh, the r428 derivation:\n"):
        if head.count(needle) != 1:
            prev._fail("the ship header bullets", f"{needle[:48]!r} occurs {head.count(needle)}x (want exactly 1)")
    head = prev.rep_n(head, "r428_genfix_mxrt_p74t.sh", "r429_kvtag_ladder_p74t.sh", 1,
                      "the header launch runner id")
    head = prev.rep_n(head, "p77_r428_genfix_mxrt", "p77_r429_kvtag_ladder", 2, "the header legdir id")
    head = prev.rep_n(head, "R428_GENFIX_VERDICT", "R429_KVTAG_VERDICT", 1, "the header verdict id")
    if head.count("R428_") != 1:
        prev._fail("the ship header", f"{head.count('R428_')} R428_ tokens (want 1: the mx proof's own marker)")

    body = stext[stext.index("set -euo pipefail"):]
    body = prev.rep1(body, "'[r]428_genfix_mxrt_p74t.sh'", "'[r]429_kvtag_ladder_p74t.sh'",
                     "the ship live-leg pattern")
    body = prev.rep_n(body, "r428_genfix_mxrt_p74t.sh", "r429_kvtag_ladder_p74t.sh", 5, "the ship runner id")
    body = prev.rep1(body, "an r428 runner process is live", "an r429 runner process is live",
                     "the live-leg refusal")
    if "R428_MXPROOF_OK" in body:
        prev._fail("the ship body", "the mx marker lives in the header bullet only")
    body = re.sub(r"R428_", "R429_", body)
    body = prev.rep_n(body, "R429_GENFIX_VERDICT", "R429_KVTAG_VERDICT", 1, "the ship verdict poll id")
    body = prev.rep1(body, "LEGDIR=/root/build/p77_r428_genfix_mxrt\n",
                     "LEGDIR=/root/build/p77_r429_kvtag_ladder\n", "the ship legdir id")

    # ---- the r429 vehicles: dir + pins + scp + verify (the r427 / r428
    # vehicles stay in their own dirs) ----
    body = prev.rep1(body, "DST428=/root/build/r428\n", "DST428=/root/build/r428\nDST429=/root/build/r429\n",
                     "the ship r429 dir")
    body = prev.rep1(body, "MXPROOF_MD5=" + MXPROOF_MD5 + "\n",
                     "MXPROOF_MD5=" + MXPROOF_MD5 + "\n" + new["pins"], "the ship r429 vehicle pins")
    body = prev.rep1(body, SHIP_SERVE_PINS_OLD, new["serve_pins"], "the ship serve pins")
    body = prev.lrep(body, 'echo "== r428 generator-fix ship (', text.SHIP_BANNER, "the ship banner")
    body = prev.rep1(body, text.SHIP_FILES_COMMENT_OLD, text.SHIP_FILES_COMMENT_NEW, "the ship files comment")
    body = prev.rep1(body, text.SHIP_LOOP_OLD, text.SHIP_LOOP_NEW, "the ship clean loop")
    body = prev.rep1(body, 'check_md5 "$MXPROOF" "$MXPROOF_MD5" "the mx proof"\n',
                     'check_md5 "$MXPROOF" "$MXPROOF_MD5" "the mx proof"\n' + new["checks"],
                     "the ship md5 checks")
    # ---- the serve gates: the r429 build + the r386 backup ----
    body = prev.rep1(body, SHIP_SERVE_COMMENT_OLD, SHIP_SERVE_COMMENT_NEW, "the ship serve comment")
    body = prev.rep1(body, SHIP_SERVE_REFUSE_OLD, SHIP_SERVE_REFUSE_NEW, "the ship serve refusal")
    body = prev.rep_n(body, ".r383bak", ".r386bak", 2, "the ship backup path")
    body = prev.lrep(body, SHIP_SERVE_OK_PREFIX, SHIP_SERVE_OK, "the ship serve ok line")
    # ---- the ship set ----
    body = prev.rep1(body, 'ssh "$RIG" "mkdir -p $DST $DST427 $DST428 $LEGDIR" < /dev/null\n',
                     'ssh "$RIG" "mkdir -p $DST $DST427 $DST428 $DST429 $LEGDIR" < /dev/null\n',
                     "the ship mkdir")
    body = prev.rep1(body, 'scp -q "$REPO/$MXPROOF" "$RIG:$DST428/r428_mxproof.py"\n',
                     'scp -q "$REPO/$MXPROOF" "$RIG:$DST428/r428_mxproof.py"\n' + new["scp"],
                     "the ship scp set")
    body = prev.rep1(body, SHIP_MX_VERIFY, SHIP_MX_VERIFY + new["verify"], "the ship verify set")
    body = prev.lrep(body, 'echo "R429_SHIP_MD5_OK (7 files: ', text.SHIP_MD5_OK, "the ship md5-ok line")
    body = prev.rep1(body, text.SHIP_PREFLIGHTS_OLD, text.SHIP_PREFLIGHTS_NEW, "the ship proof text")
    body = prev.lrep(body, "RUNNER_MD5=", "RUNNER_MD5=" + runner_md5, "the emitted runner md5 pin")
    ship = "#!/bin/bash\n" + head + body

    # THE LAUNCH-WINDOW WITNESS: the header line, the ship's echo line and
    # the runner's own header carry ONE launch command, byte-equal.
    hl = [ln for ln in ship.split("\n") if ln.startswith("#   ssh <user>@<rig-host> 'nohup setsid")]
    sl = [ln for ln in ship.split("\n") if ln.startswith(base.LAUNCH_ECHO_PREFIX)]
    rl = [ln for ln in runner.split("\n") if ln.startswith("#   ssh <user>@<rig-host> 'nohup setsid")]
    if len(hl) != 1 or len(sl) != 1 or len(rl) != 1:
        prev._fail("the launch witness", f"header={len(hl)} ship={len(sl)} runner={len(rl)} (want 1 each)")
    else:
        payload = sl[0][sl[0].index('"') + 1:sl[0].rindex('"')]
        if not payload.startswith("  ssh "):
            prev._fail("the launch witness", f"the echo payload lost its 2-space lead: {payload!r}")
        want = "#   " + payload[2:].replace("$LEGDIR", LEGDIR)
        if hl[0] != want or rl[0] != want:
            prev._fail("the launch witness", f"the three launch lines disagree: hl={hl[0]!r} "
                                             f"rl={rl[0]!r} want={want!r}")
    # THE RUNNER_SH THREE-WAY WITNESS: the runner's pin == the ship's scp
    # target == the LAUNCH path (the mx + tag proofs mount the launch-path bytes)
    pin = [ln for ln in runner.split("\n") if ln.startswith("RUNNER_SH=")]
    scp = [ln for ln in ship.split("\n") if ln.startswith('scp -q "$REPO/$RUNNER" ')]
    if (len(pin), len(scp)) != (1, 1):
        prev._fail("the runner_sh witness", f"pin lines={len(pin)} scp lines={len(scp)} (want 1 each)")
    else:
        pin_path = pin[0].split()[0].split("=", 1)[1]
        scp_path = scp[0].split('"')[-2].split(":", 1)[1]
        if not (pin_path == scp_path == RUNNER_SH and LAUNCH.startswith("nohup setsid bash " + RUNNER_SH)):
            prev._fail("the runner_sh witness",
                       f"pin={pin_path!r} scp={scp_path!r} launch={LAUNCH!r} (want all {RUNNER_SH!r})")
    return ship, runner_md5
