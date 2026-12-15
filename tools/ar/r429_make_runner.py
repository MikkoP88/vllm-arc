#!/usr/bin/env python3
"""r429_make_runner.py -- derive THE r429 KVTAG LADDER runner + its ship
tool + the serve-delta wrapper.

Inputs (each md5-gated before a byte is read; the vehicles are RE-DERIVED
by their own makers at emit time, each maker's own md5 cross-read against
the file on disk -- two readers, one pin):
  tools/ar/r428_genfix_mxrt_p74t.sh     the tracked r428 runner (the cell-C
                                        body + the battery v2 + the mx
                                        census v2)
  tools/ar/r428_ship_genfix.sh          the tracked r428 ship tool
  tools/ar/r427_mxrt_block.py ->        the r427 probe overlay (the r429
                                        overlay's DERIVATION SOURCE; rides
                                        BYTE-IDENTICAL)
  tools/ar/r427_bank_defs.py ->         the oracle v2 (BYTE-IDENTICAL)
  tools/ar/r428_mxproof_make.py ->      the r428 mx proof (BYTE-IDENTICAL)
  tools/ar/r429_kvtag_block.py ->       the r429 probe overlay (the r427
                                        vehicle + ONE blank line + the
                                        r429 block)
  tools/ar/r429_tagproof.py             the r429 tag proof
  vllm_gaudi/xpu/patches/lmcint/
      vllm_v1_adapter.py                the r429-patched adapter
  tools/ar/r429_serve_delta.py          the serve-build delta tool
  the r429 authoring set                gen_splice + gen_text + shell_blocks

Outputs (DERIVED, never hand-edited; each derivation diff ships beside them):
  tools/ar/r429_kvtag_ladder_p74t.sh    the kvtag ladder leg runner
  tools/ar/r429_ship_kvtag.sh           its ship tool
  tools/ar/r429_serve_delta.sh          the rig-side serve-delta wrapper
  tools/ar/r429_overlays/DERIVATION-r429_kvtag_ladder_p74t.sh.diff
  tools/ar/r429_overlays/DERIVATION-r429_ship_kvtag.sh.diff

THE KVTAG LADDER -- the engine KV-dtype identity tag LIVE on the qwen4 lane
(cell C + the battery v2 + the mx census v2 carried VERBATIM under the r429
id; the r428 mx proof's own marker R428_MXPROOF_OK survives the id swap by
the SENTINEL law -- exactly three tokens):
  1. THE SERVE GATE  the rig's serve build is the r429 build (the r386
     build + two default-identical ${VAR:+} passthroughs), verified by md5 +
     BOTH passthrough FORMs; without the LADDER line the arm env never
     crosses docker exec (the no-op class, caught before the runner).
  2. THE KVTAG CENSUS  the reader (KV_FUNC) + eight gates (KV_GATES) over
     the whole serve log + its window slices: [kvkey] / [kvop] / [kvhit] /
     [cap1-4] / [kvwrap] / [kvseedwrap] / [kvtag] / [kvtag-true].
  3. THE BOOT GATE  a capture point over the ENGINE's own log
     (/root/serve_full.log -- the serve script's stdout carries ONLY its own
     echoes) at the healthy boot: the wrap seats installed, the role line
     in BOTH roles, ONE sig (the role-symmetry term).
  4. THE FOUR OFFLINE PROOFS  the r420 vehicle proof + the rt registry proof
     over the r429 overlay; the r428 mx registry proof over the r427 VEHICLE
     + the PATCHED adapter + THIS runner; the r429 tag proof over the r429
     overlay + the r427 vehicle + the patched adapter + THIS runner.

  --measure   the lenient pass: every anchor + census term MEASURED and
              printed (got vs the current expect) and every failed one
              COUNTED in problems=N, nothing written -- the authoring aid
              (a failed anchor is recorded, never chained)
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

import r428_gen_splice as gs28  # noqa: E402  (the r428 authoring chain)
import r428_make_runner as mr28  # noqa: E402  (the carried census)
import r429_gen_splice as gs  # noqa: E402  (chains r428 -> r425 -> r424)

base = gs.base  # r424_make_runner: fill / parse gate / udiff / plus_law
prev = gs.prev  # r425_make_runner: the helpers + LENIENT / PROBLEMS / RAW
sb = gs.sb  # r429_shell_blocks

# the splice chain re-set the shared markers at import time (prev sets
# base.FAIL/base.OK; mr28 re-sets them to the r428 values); THIS leg's
# failures speak r429:
base.FAIL = "R429_DERIVE_FAIL"
base.OK = "R429_RUNNER_OK"

KV_GATES = sb.KV_GATES  # the eight r429 gates
ORACLE_CONSTS = mr28.ORACLE_CONSTS  # the battery v2's bank-derived pins

# THE MX GATE BLOCK under the r429 id: the r428 block (its own maker's bytes,
# proven embedded at the r428 emit) + the id swap the splice applies -- a
# second reader of "the mx gates ride VERBATIM"
MX_MAIN29 = gs28.MX_MAIN28[1:].replace("R428_", "R429_")

# ---- THE CARRIED CENSUS: every r428 row rides with its R428_ id swapped
# (the mx proof's OWN marker excepted -- the SENTINEL law) EXCEPT the rows
# the r429 edits retire by NAME (each one restated in R429_ROWS with its
# stale form pinned at 0 and its new form measured) ----
RUNNER_DROP = frozenset({
    "R428_C_MXPOSMAM",  # 3 -> 2: the r428 HEADER mention left with the r428 head
    "names={} bnames={}", "PFX = re.compile(", "s = s[m.end():]",  # 1 -> 2: the kvtag census
    'for nm, c in st["names"].items():', 'for nm, c in boot["names"].items():',  # derives the same laws
    "R428_GENFIX_VERDICT",  # the verdict marker renamed
    "r428_hypotheses", "p77_r428_genfix_mxrt", "r428_genfix_mxrt_p74t.sh",
    "nohup setsid bash /root/build/r428_genfix_mxrt_p74t.sh",
    "THE r428 GENERATOR FIX ROUND",
    "OVERLAY_DET=$R/r427/r427_mxrt_probe_det.py",  # the bind seat is the r429 overlay
    "OVERLAY_DET_MD5=" + gs.VEHICLE_MD5,
    "RUNNER_SH=/root/build/r428_genfix_mxrt_p74t.sh",
    "ship tools/ar/r427_overlays/r427_mxrt_probe_det.py to $R/r427/ first",  # 1 -> 2 (mx + tag)
    "R428_MXPROOF: REFUSED",  # 4 -> 6 (the vehicle + adapter + runner arms)
    'grep -q "^R428_MXPROOF_OK" "$D/mxproof.txt"',  # the hardened grep
    '-v "$RUNNER_SH":/tmp/runner.sh:ro',  # 1 -> 2
    "--adapter $SP/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py --adapter-md5 ",  # the patched bind
    "--runner /tmp/runner.sh --runner-md5 '\"$RSMD\"",  # 1 -> 2 (mx + tag)
    "--adapter-md5 '\"$KIT_MD5\"' --runner /tmp/runner.sh",  # retired
    "docker rm -f $CNAME",  # 2 -> 3 (the stale-container law)
    "GATE_FAIL=$((GATE_FAIL+1))",  # 70 -> 79 (the eight kvtag gates + the boot gate)
})


def carried(rows, drop):
    """The r428 census under the r429 id: an R428_ needle is swapped unless
    it names the mx proof's own marker (the SENTINEL law); a dropped row is
    restated by name in the leg's own rows."""
    out = []
    for needle, expect in rows:
        if needle in drop:
            continue
        if "R428_" in needle and "R428_MXPROOF_OK" not in needle:
            needle = needle.replace("R428_", "R429_")
        out.append((needle, expect))
    return tuple(out)


RUNNER_CENSUS = carried(mr28.RUNNER_CENSUS, RUNNER_DROP) + (
    # the id swaps are COMPLETE: no r428 marker, legdir or source name beyond
    # the mx proof's own three; the verdict marker renamed; the ledger id
    # carried under r429
    ("R428_", 3), ("R429_GENFIX_VERDICT", 0), ("R429_DEGRATE_VERDICT", 0),
    ("R429_KVTAG_VERDICT", 3), ("r428_hypotheses", 0), ("r429_hypotheses", 2),
    ("p77_r428_genfix_mxrt", 0), ("p77_r429_kvtag_ladder", 3),
    ("r428_genfix_mxrt_p74t.sh", 0), ("r429_kvtag_ladder_p74t.sh", 4),
    ("nohup setsid bash /root/build/r428_genfix_mxrt_p74t.sh", 0),
    ("nohup setsid bash /root/build/r429_kvtag_ladder_p74t.sh", 1),
    ("THE r428 GENERATOR FIX ROUND", 0), ("THE r429 KVTAG LADDER", 2),
    # THE SERVE GATE (the r429 build pin + the r386 backup + the two
    # passthrough FORMs; three refusal arms + the NEXT_RED mention)
    ("SERVE_MD5=" + gs.SERVE_R429_MD5, 1), ("SERVE_BAK_MD5=" + gs.SERVE_R386_MD5, 1),
    ("PASS_FORM_KV='${VLLM_ARC_R429_LADDER:+export VLLM_ARC_R429_LADDER=${VLLM_ARC_R429_LADDER};}'", 1),
    ("PASS_FORM_KT='${VLLM_ARC_LMC_KVTAG:+export VLLM_ARC_LMC_KVTAG=${VLLM_ARC_LMC_KVTAG};}'", 1),
    ('grep -Fc "$PASS_FORM_KV"', 1), ('grep -Fc "$PASS_FORM_KT"', 1),
    ("R429_SERVESCRIPT_REFUSED", 4), ("R429_SERVESCRIPT_BAK_REFUSED", 1),
    ("R429_SERVESCRIPT_OK", 1),
    # THE OVERLAY PINS (the r429 overlay in the bind seat + its r427
    # derivation source + the tag proof + the patched adapter + the
    # launch-path runner; every md5 the generator's own pin)
    ("OVERLAY_DET=$R/r429/r429_kvtag_probe_det.py", 1),
    ("OVERLAY_DET=$R/r427/r427_mxrt_probe_det.py", 0), ("OVERLAY_DET_MD5=" + gs.OVERLAY_MD5, 1),
    ("OVERLAY_DET_MD5=" + gs.VEHICLE_MD5, 0),
    ("VEHICLE_DET=$R/r427/r427_mxrt_probe_det.py", 1), ("VEHICLE_DET_MD5=" + gs.VEHICLE_MD5, 1),
    ("TAGPROOF=$R/r429/r429_tagproof.py", 1), ("TAGPROOF_MD5=" + gs.TAGPROOF_MD5, 1),
    ("ADAPTER_PATCH=$R/r429/vllm_v1_adapter.py", 1), ("ADAPTER_PATCH_MD5=" + gs.ADAPTER_MD5, 1),
    ("RUNNER_SH=" + gs.RUNNER_SH, 1),
    ("ship tools/ar/r427_overlays/r427_mxrt_probe_det.py to $R/r427/ first", 2),
    ("ship tools/ar/r429_overlays/r429_kvtag_probe_det.py to $R/r429/ first", 2),
    ("ship vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py to $R/r429/ first", 2),
    # THE PROOF PREFLIGHTS (seated before the W14 stop; the four proof
    # blocks' own command forms: x.py / rt.py / mx.py / tag.py; the mx proof
    # over the r427 VEHICLE + the PATCHED adapter, the tag proof over the r429
    # overlay + the r427 vehicle + the patched adapter, both over THIS runner)
    ("R429_MXPROOF: REFUSED", 6),
    ('grep -q "^R420_PROBEPROOF_OK checks=[0-9]* fails=0$" "$D/probeproof.txt"', 1),
    ('grep -q "^R424_RTPROOF_OK checks=[0-9]* fails=0$" "$D/rtproof.txt"', 1),
    ('grep -q "^R428_MXPROOF_OK checks=[0-9]* fails=0$" "$D/mxproof.txt"', 1),
    ('grep -q "^R429_TAGPROOF_OK checks=[0-9]* fails=0$" "$D/tagproof.txt"', 1),
    ('-v "$RUNNER_SH":/tmp/runner.sh:ro', 2),
    ('-v "$VEHICLE_DET":/tmp/ov.py:ro', 1), ('-v "$VEHICLE_DET":/tmp/veh.py:ro', 1),
    ('-v "$ADAPTER_PATCH":/tmp/adapter.py:ro', 2), ('-v "$TAGPROOF":/tmp/tag.py:ro', 1),
    ("--adapter $SP/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py --adapter-md5 ", 0),
    ('--adapter /tmp/adapter.py --adapter-md5 \'"$ADAPTER_PATCH_MD5"\'', 2),
    ("--runner /tmp/runner.sh --runner-md5 '\"$RSMD\"", 2),
    ("--adapter-md5 '\"$KIT_MD5\"' --runner /tmp/runner.sh", 0),
    ('/tmp/mx.py --overlay /tmp/ov.py --overlay-md5 \'"$VEHICLE_DET_MD5"\'', 1),
    ("--r424 /tmp/r424.py --r424-md5 ", 1),
    ('/tmp/tag.py --overlay /tmp/ov.py --overlay-md5 \'"$OVERLAY_DET_MD5"\' --vehicle /tmp/veh.py', 1),
    ("--vehicle /tmp/veh.py --vehicle-md5 ", 1),
    ("R429_TAGPROOF_OK", 3), ("R429_TAGPROOF: REFUSED", 5),
    # THE MX CENSUS v2 rides VERBATIM; its five reader-law tokens now appear
    # TWICE (the kvtag census DERIVES the same prefix / names / stray laws
    # from the r428 body); MXPOSMAM's r428 header mention left with that head
    ("R429_C_MXPOSMAM", 2), ("names={} bnames={}", 2), ("PFX = re.compile(", 2),
    ("s = s[m.end():]", 2), ('for nm, c in st["names"].items():', 2),
    ('for nm, c in boot["names"].items():', 2),
    # THE KVTAG CENSUS (the reader + the eight gates + the verdict term)
    ("kvtag_census_all() {", 1), ('kvtag_census_all > "$D/kvtag_census.txt"', 1),
    ("_kvtag_${KTV:-NA}", 2), ("R429_TAG_END", 2),
    # THE ROLE-SYMMETRY TERM (the census's own: the distinct real sigs over
    # the role + [kvtag-true] inventory lines, gated nsigs == 1 in ADAPTER)
    ("TGNS=$(vfield ", 1), ("nsigs={}", 2), (" sigs={}", 2), ("nsigs=1", 2),
    ('st["sigs"].add(d["sig"])', 2), ("_nsigs_${TGNS:-NA}", 1),
    ("ARC_PD_LMCDIAG_AD=$ADAPTER_PATCH", 1),
    ("docker rm -f $CNAME", 3), ("GATE_FAIL=$((GATE_FAIL+1))", 79),
    # THE BOOT GATE (the ENGINE's own log at the healthy boot; the FAIL echo
    # + the NEXT_RED mention)
    ("R429_TAG_BOOT_OK", 1), ("R429_TAG_BOOT: FAIL", 2), ("kvtag_boot_live ", 1),
    ('/root/serve_full.log > "$D/kvtag_boot_lines.txt"', 1),
    ("KBT_WI=", 1), ("KBT_RS=", 1), ("KBT_RW=", 1), ("KBT_SIG=", 1),
    ("${KBT_WI:-NA}", 2), ("${KBT_RS:-NA}", 2), ("${KBT_RW:-NA}", 2), ("${KBT_SIG:-NA}", 2),
    # THE STALE-CONTAINER LAW (the cell-C serve env: the adapter bind + the
    # arm env through the serve passthrough)
    ("VLLM_ARC_R429_LADDER=1", 9),
) + tuple(("R429_TAG_" + g + "_OK", 1) for g in KV_GATES) \
  + tuple(("R429_TAG_" + g + ": FAIL", 1) for g in KV_GATES)

# ---- THE SHIP CENSUS: the r428 ship's rows under the r429 id, the retired
# rows dropped by name and restated ----
SHIP_DROP = frozenset({
    "R428_GENFIX_VERDICT", "r428_genfix_mxrt_p74t.sh", "p77_r428_genfix_mxrt",
    "tools/ar/r428_ship_genfix.sh", "R428_", "an r428 runner process is live",
    'check_md5 "', "R428_SHIP_MD5_MISMATCH",  # seven -> ten files
    "the eight files are TRACKED-COMMITTED-CLEAN", "the eight shipped/plumbed files TRACKED-COMMITTED-CLEAN",
    "THREE offline CPU proof preflights", "$DST427 $DST428 $LEGDIR",
    "the r428 mx registry proof incl. arm T: the prefix coupling",  # the r429 mx bullet re-told
})
SHIP_CENSUS = carried(mr28.SHIP_CENSUS, SHIP_DROP) + (
    ("R428_", 1), ("R429_", 34), ("R429_GENFIX_VERDICT", 0), ("R429_KVTAG_VERDICT", 2),
    ("r428_genfix_mxrt_p74t.sh", 0), ("r429_kvtag_ladder_p74t.sh", 7),
    ("p77_r428_genfix_mxrt", 0), ("p77_r429_kvtag_ladder", 3),
    ("tools/ar/r428_ship_genfix.sh", 0), ("tools/ar/r429_ship_kvtag.sh", 2),
    ("an r428 runner process is live", 0), ("an r429 runner process is live", 1),
    # the eleven files: the carried seven + the r429 overlay + the tag proof +
    # the patched adapter + the runner; each vehicle name x5 = its bullet +
    # its variable + its scp + its md5 poll + its mismatch echo
    ("r429_kvtag_probe_det.py", 5), ("r429_tagproof.py", 5), ("vllm_v1_adapter.py", 5),
    ("DST429", 8), ("$DST427 $DST428 $LEGDIR", 0), ("$DST427 $DST428 $DST429 $LEGDIR", 1),
    ('check_md5 "', 10), ("R429_SHIP_MD5_MISMATCH", 10),
    ("the eight files are TRACKED-COMMITTED-CLEAN", 0),
    ("the eleven files are TRACKED-COMMITTED-CLEAN", 1),
    ("the eight shipped/plumbed files TRACKED-COMMITTED-CLEAN", 0),
    ("the eleven shipped/plumbed files TRACKED-COMMITTED-CLEAN", 1),
    ("the r428 mx registry proof incl. arm T: the prefix coupling", 0),
    ("derivation of the r427 proof + ARM T THE PREFIX COUPLING", 1),  # the bullet's one-line form
    ("THREE offline CPU proof preflights", 0), ("FOUR offline CPU proof preflights", 1),
    # THE SERVE BUILD LAW RIG-SIDE: the r429 build verified in place, the
    # r386 backup, the wrapper applied BEFORE the ship
    (".r386bak", 2), (".r383bak", 0), ("R429_SERVE_FORM_OK", 1), ("R429_SERVE_REFUSED", 1),
    ("R429_SERVE_BAK_REFUSED", 1), ("tools/ar/r429_serve_delta.sh", 5),
    ("R429_TAGPROOF_OK", 1),
)

# the prior-image ancestry mentions are PINNED in the census (the p74s/
# p74r/p74q/p74p rows: carried provenance, never an active seat); STALE_RE
# is the REPORT naming each line for the judgment, and r424/r423/r426/r427/
# r428 prose is REPORTED (r427 + r428 are this leg's provenance).
STALE_RE = mr28.STALE_RE
OLD_RE = re.compile(r"(?m)^.*(?:\br424\b|\br423\b|\br426\b|\br427\b|\br428\b).*$")


def judge(out, report):
    runner, ship, delta_sh = out["runner"], out["ship"], out["delta_sh"]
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
    # THE VERBATIM-EMBED LAW: the oracle v2 + the mx census reader (closed by
    # a blank line + PYEOF -- the fusion witness) + the mx gate block under
    # the r429 id + the kvtag census function + its gate block + the boot
    # gate ride the runner BYTE-EXACT (the bank-time recount extracts them
    # back and diffs against the tracked authoring set)
    embedded = (("the oracle v2", out["oracle_v2"]), ("the mx census reader", sb.MX + "\nPYEOF\n"),
                ("the mx gate block", MX_MAIN29), ("the kvtag census function", sb.KV_FUNC),
                ("the kvtag gate block", sb.KV_MAIN), ("the kvtag boot gate", sb.KV_BOOT_BLOCK))
    for what, blk in embedded:
        got = runner.count(blk)
        report.append(f"    [embedded] {what:<26} got={got} expect=1")
        if got != 1:
            prev._fail("the verbatim-embed law", f"{what} embedded {got}x (want exactly 1)")
    # THE PROOF COMMAND LINES (the r420 block's own prefix, proven at the
    # splice by gs27._mx_prefix): each proof's python line INSIDE the -c
    # command string (the operands a fourth single-quoted span, its md5
    # double-quoted outside); the quote count is the line's own law (the
    # quote law's even count alone would pass a reopened span closing later)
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
    for name, t in (("runner", runner), ("ship", ship), ("delta_sh", delta_sh)):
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
        print("R429_MEASURE_DONE problems=" + str(len(prev.PROBLEMS)))
        return 0
    if prev.PROBLEMS:
        print("\n".join(report))
        raise SystemExit(f"{base.FAIL}: {len(prev.PROBLEMS)} anchor problems (the report above)")
    runner, ship, delta_sh = out["runner"], out["ship"], out["delta_sh"]
    tools = [("r429_kvtag_ladder_p74t.sh", runner), ("r429_ship_kvtag.sh", ship),
             ("r429_serve_delta.sh", delta_sh)]
    base._parse_gate(tools)
    diff_dir = ROOT / gs.DIFF_DIR_REL
    diff_dir.mkdir(parents=True, exist_ok=True)
    src = (ROOT / gs.SRC_REL).read_text(encoding="utf-8")
    ssrc = (ROOT / gs.SHIP_SRC_REL).read_text(encoding="utf-8")
    (ROOT / gs.OUT_REL).write_bytes(runner.encode("utf-8"))
    (ROOT / gs.SHIP_OUT_REL).write_bytes(ship.encode("utf-8"))
    (ROOT / gs.DELTA_OUT_REL).write_bytes(delta_sh.encode("utf-8"))
    (ROOT / gs.DIFF_RUNNER_REL).write_bytes(
        base.udiff(src, runner, "a/" + gs.SRC_REL, "b/" + gs.OUT_REL).encode("utf-8"))
    (ROOT / gs.DIFF_SHIP_REL).write_bytes(
        base.udiff(ssrc, ship, "a/" + gs.SHIP_SRC_REL, "b/" + gs.SHIP_OUT_REL).encode("utf-8"))
    print("\n".join(report))
    print("R429_EMIT_OK md5 runner=" + out["md5"]
          + " ship=" + hashlib.md5(ship.encode("utf-8")).hexdigest()
          + " delta=" + hashlib.md5(delta_sh.encode("utf-8")).hexdigest())
    print(base.OK + " (the kvtag ladder runner + the ship tool + the serve-delta wrapper"
          + " + both derivation diffs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
