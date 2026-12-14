"""r426 -- the splice flow: derive() over the tracked r425 runner + ship.

Order of edits (every count measured against the bytes AFTER the steps
above it):
  (1)  the cells D + E span retired -> the CELL F block (F_POST derived
       from the cell-C launch chain: ARC_LMC=0, the probe overlay line
       dropped; the posture checked against the banked bootC oracle)
  (2)  the R425_ id swap + the ledger id + the stale legdir fix + the
       verdict marker rename
  (3)  the stale-legdir guard after the mkdir
  (4)  the hardened W14 trap grep (ENGINE_SETTLE | BOOT_STALL |
       GPU_MEM_BEFORE_BOOT | KERNEL_EVENTS | ATTEMPT)
  (5)  the new functions before churn_cell (warm trigger + chunk reader
       + battery + cellf fns), the readers FILLED from the r425 bank and
       proven over the bank slices BEFORE the splice
  (6)  the churn_cell edits: the warm seat, the chunk gate, the chunk
       load term, the RECORDED score case
  (7)  the battery seat between the cell-C traceback gate and the
       container teardown
  (8)  the raw-response capture inside churn_probe_pass
  (9)  the two preserve loops gain the raw responses
  (10) the banner, the verdict terms, the NEXT lines, the head, the ship
"""

import hashlib
import re

import r425_make_runner as prev
import r426_gen_bank as gbank
import r426_gen_text as text
from r426_cellf_block import CELLF_BLOCK, CELLF_FNS
from r426_chunk_reader import CHUNK_PY as CHUNK_PY_SRC
from r426_oracle_reader import ORACLE_PY as ORACLE_PY_SRC
from r426_shell_blocks import BAT_FNS, CHUNK_FNS, WARM_FNS

base = prev.base

SRC_REL = "tools/ar/r425_lmc_cells_p74t.sh"
SRC_MD5 = "1890fdaab535ebe58355d03bc313b044"
SHIP_SRC_REL = "tools/ar/r425_ship_cells.sh"
SHIP_SRC_MD5 = "0ba04dca9813e57efd374672b010d419"

OUT_REL = "tools/ar/r426_oracle_stab_p74t.sh"
SHIP_OUT_REL = "tools/ar/r426_ship_oracle.sh"
DIFF_DIR_REL = "tools/ar/r426_overlays"
DIFF_RUNNER_REL = DIFF_DIR_REL + "/DERIVATION-r426_oracle_stab_p74t.sh.diff"
DIFF_SHIP_REL = DIFF_DIR_REL + "/DERIVATION-r426_ship_oracle.sh.diff"

LEGDIR = "/root/build/p77_r426_oracle_stab"
LAUNCH = ("nohup setsid bash /root/build/r426_oracle_stab_p74t.sh > " + LEGDIR
          + "/leg.log 2>&1 < /dev/null &")

EXP_N = 10   # the native records: P1 + N1..N3 greedy + NS1..NS6 sampled
EXP_L = 11   # the loaded records: P2 + L1..L4 greedy + LS1..LS6 sampled
EXP_F = 9    # the LMC-off native reads: F0 + F0b + F1 greedy + FS1..FS6

DE_START = 'boot_has() {  # boot_has <boot file> "<key=value ...>" -- each on an ARC_SERVE_ line'
DE_END = 'echo "R425_CELLE_END $(date -u +%Y-%m-%dT%H:%M:%SZ) $CELLE_V"'

CHURN_CELL_DEF = "churn_cell() {  # THE CHURN-CELL GATE: pass 1 (native + store) ->\n"
STORES1_ECHO = ('  echo "churn_pass1_store_lines=$STORES1 (expect >= 1: the probe\'s prefix '
                'chunks stored to the CPU tier)" | tee -a "$D/markers.txt"\n')
LOADEQ_TAIL = ('  || { echo "R426_A_LOADEQ: FAIL ($MISM mismatched load-event lines)"; '
               'GATE_FAIL=$((GATE_FAIL+1)); }\n')
TBC_GATE = ('[ "$TBC" = "0" ] \\\n'
            '  || { echo "R426_C_TRACEBACK: FAIL ($TBC in the probe cell serve log -- the overlay '
            'window)"; GATE_FAIL=$((GATE_FAIL+1)); }\n')
PYOUT_CASE = '  case "$PYOUT" in'
PYOUT_ESAC = '  esac'

PRESERVE_LIST = ('churn_pass1.out churn_pass2.out churn_cum.txt churn_hitrate.txt '
                 'churn_store_lines.txt spec_metrics_churn.txt churn_probe.sha256 load_event_lines.txt')
PRESERVE_LIST_NEW = PRESERVE_LIST + ' churn_pass1_resp.json churn_pass2_resp.json'

VTERMS_OLD = '_idv_${IDV_CLS:-NA}_celld_${CELLD_V:-NA}_celle_${CELLE_V:-NA}_seat_instance_'
VTERMS_NEW = ('_bat_${BATV_CLS:-NA}_chunk_${CP_CLS:-NA}_cload_${CL_CLS:-NA}_cellf_${CELLF_V:-NA}'
              '_idv_${IDV_CLS:-NA}_seat_instance_')

CPP_LOCAL_OLD = '  local J="${3:-$D/churn/churn_probe.json}"\n'
CPP_LOCAL_NEW = ('  local J="${3:-$D/churn/churn_probe.json}"\n'
                 '  local RAW="${2%.out}_resp.json"  # r426: the RAW API response saved beside the record\n')
CPP_PIPE_OLD = ('  curl -s -m 600 http://127.0.0.1:8000/v1/completions \\\n'
                "    -H 'Content-Type: application/json' --data-binary @\"$J\" \\\n"
                "    | python3 -c '\n")
CPP_PIPE_NEW = ('  curl -s -m 600 http://127.0.0.1:8000/v1/completions \\\n'
                "    -H 'Content-Type: application/json' --data-binary @\"$J\" \\\n"
                '    -o "$RAW" 2>/dev/null || : > "$RAW"\n'
                "  python3 -c '\n")
CPP_STDIN_OLD = 'import json, math, sys\ntag = sys.argv[1]\ntry:\n    r = json.load(sys.stdin)\n'
CPP_STDIN_NEW = ('import json, math, sys\ntag = sys.argv[1]\ntry:\n'
                 '    with open(sys.argv[2], encoding="utf-8", errors="replace") as fh:\n'
                 '        r = json.load(fh)\n')
CPP_ARGV_OLD = 'print(tag + "_FULL", repr(t))\' "$1" > "$2" 2>&1\n'
CPP_ARGV_NEW = 'print(tag + "_FULL", repr(t))\' "$1" "$RAW" > "$2" 2>&1\n'

# env tokens that never map 1:1 onto an ARC_SERVE_ oracle token: the arc
# plumbing (image/name), the VARIABLE-VALUED model/served pair (the chain
# carries $MODELM/$SERVED -- their literal values are the runner head's own
# constants, gated at runtime by the identity gates, never compared as the
# literal reference strings), the share knob (no oracle term), the
# host-side interleave + PLE + NVMe knobs (their oracle forms differ: 15
# vs 15g, fused vs topk=fused), the flipped LMC term and the dropped
# overlay line
POSTURE_SKIP = {"ARC_IMAGE", "ARC_NAME", "ARC_MODEL", "ARC_SERVED",
                "ARC_SPEC_INDEX_SHARE", "IEXP_W13B", "ARC_PLE_NVME",
                "ARC_PLE_CACHE_GB", "ARC_QSA_FUSED", "ARC_LMC",
                "ARC_INDEXER_KV_DTYPE", "ARC_PD_LMCDIAG_DET"}


def _p7_line(report):
    """The banked cell-C P7 expectation, derived never typed: the CANONICAL
    TOKEN FORM (the banked line's trailing HH:MM:SS stamp is the C boot's
    own -- the F boot stamps its own time; only the tokens are the posture,
    and the pinned form must be a prefix of the F boot's own line)."""
    bootc = prev.read_bank(gbank.BOOTC_REL, gbank.BOOTC_MD5)
    toks = prev.line_tokens(bootc, "ARC_SERVE_P7 ", "the banked cell-C P7 tokens")
    p7 = "ARC_SERVE_P7 " + " ".join(k + "=" + v for k, v in toks.items())
    report.append("R426_FP7_DERIVED " + p7)
    return p7, toks


def derive_fpost(body, report):
    """The cell-F launch chain: the cell-C chain with ARC_LMC=0 and the
    probe overlay line dropped -- derived from the runner bytes, never
    retyped, the posture checked against the banked bootC oracle."""
    first = "env ARC_IMAGE=$IMG ARC_NAME=$CNAME \\\n"
    tail = '    bash $R/serve_arc_b70.sh > "$D/bootC.txt" 2>&1\n'
    if body.count(tail) != 1:
        prev._fail("the cell-F launch chain", f"{body.count(tail)} bootC launch tails (want 1)")
        return "NA"
    j = body.index(tail)
    k = body.rfind(first, 0, j)
    if k < 0:
        prev._fail("the cell-F launch chain", "no env launch before the bootC tail")
        return "NA"
    mids = body[k + len(first):j].split("\n")[:-1]
    if not mids or any(not ln.endswith(" \\") for ln in mids):
        prev._fail("the cell-F launch chain", f"a mid line lost its continuation: {mids!r}")
        return "NA"
    det = [ln for ln in mids if "ARC_PD_LMCDIAG_DET" in ln]
    lmc = [ln for ln in mids if "ARC_LMC=1" in ln]
    if len(det) != 1 or len(lmc) != 1:
        prev._fail("the cell-F launch chain",
                   f"det={len(det)} lmc1={len(lmc)} (want 1 each) over {len(mids)} mid lines")
        return "NA"
    mids = [ln for ln in mids if "ARC_PD_LMCDIAG_DET" not in ln]
    mids = [ln.replace("ARC_LMC=1", "ARC_LMC=0") for ln in mids]
    return "\n".join(mids)


def _posture(fpost, d, p7tok, report):
    tokens = []
    for ln in fpost.split("\n"):
        for m in re.finditer(r"ARC_[A-Z0-9_]+=\S+", ln):
            tokens.append(m.group(0))
    oracle = {}
    for tok in d.get("f_tokens", "").split():
        if "=" in tok:
            k, v = tok.partition("=")[0], tok.partition("=")[2]
            oracle[k] = v
    oracle.update(p7tok)
    prev.posture_check(tokens, oracle, "the cell-F posture", skip=POSTURE_SKIP)
    m = re.search(r"ARC_INDEXER_KV_DTYPE=(\S+)", fpost)
    if m and p7tok.get("idxdtype") != m.group(1):
        prev._fail("the cell-F posture",
                   f"env ARC_INDEXER_KV_DTYPE={m.group(1)} vs the oracle idxdtype={p7tok.get('idxdtype')}")
    nskip = sum(1 for t in tokens if t.split("=")[0] in POSTURE_SKIP)
    report.append("R426_FPOST_OK env_tokens={} skipped={} checked={} (the cell-C chain, "
                  "ARC_LMC=0, no overlay)".format(len(tokens), nskip, len(tokens) - nskip))


def derive():
    src = prev.read_src(SRC_REL, SRC_MD5)
    stext = prev.read_src(SHIP_SRC_REL, SHIP_SRC_MD5)
    report = []
    body = src[src.index("set -uo pipefail"):]
    carried = body
    prev.derive_pins(body, report)
    d = gbank.derive_bank(body, report)
    p7line, p7tok = _p7_line(report)

    # ---- (1) the cells D + E retirement -> CELL F ----
    fpost = derive_fpost(body, report)
    if fpost != "NA":
        _posture(fpost, d, p7tok, report)
    cellf_block = base.fill(prev.J(CELLF_BLOCK), {"F_POST": fpost, "F_TOKENS": d.get("f_tokens", "NA"),
                                                 "F_SKIN": d.get("f_skin", "NA"), "F_P7": p7line}, set())
    body = prev.span_replace(body, DE_START, DE_END, cellf_block, "the cells D/E -> cell F")

    # ---- (2) the id swaps + the legdir + the verdict marker ----
    body = re.sub(r"R425_", "R426_", body)
    body = prev.rep_n(body, "r425_hypotheses", "r426_hypotheses", 2, "the ledger id")
    body = prev.rep1(body, "D=$R/p77_r424_lmc_cells\n", "D=$R/p77_r426_oracle_stab\n", "the leg dir")
    body = prev.rep_n(body, "R426_LMC_VERDICT", "R426_ORACLE_VERDICT", 2, "the verdict marker")

    # ---- (3) the stale-legdir guard ----
    body = prev.rep1(body, 'mkdir -p "$D"\n', 'mkdir -p "$D"\n' + text.STALE_GUARD,
                    "the stale-legdir guard")

    # ---- (4) the hardened W14 trap grep ----
    body = prev.rep1(body, text.TRAP_OLD, text.TRAP_NEW, "the W14 trap grep")

    # ---- (5) the filled + proven readers, then the new functions ----
    chunk_py = base.fill(prev.J(CHUNK_PY_SRC), {"P": str(d.get("p", 1152)), "B": str(d.get("b", 8192)),
                                               "KS": repr(d.get("ks") or [11]),
                                               "ILK": repr(d.get("ilk_json", "{}"))}, set())
    oracle_map = {"DEFS": d.get("defs", "NA"), "CAP": str(d.get("cap", 1024)),
                  "KNOWN": str(d.get("known", 1400)), "P1_MD5": d.get("p1_md5", "NA"),
                  "P2_MD5": d.get("p2_md5", "NA"), "EXP_N": str(EXP_N), "EXP_L": str(EXP_L),
                  "EXP_F": str(EXP_F)}
    oracle_py = base.fill(ORACLE_PY_SRC, oracle_map, set())
    if d.get("defs") and d.get("p1_md5"):
        gbank.reader_proof(chunk_py, oracle_py, d, report)
    else:
        prev._fail("the reader proof", "skipped: the bank derivation failed (read the R426_BANK lines)")
    chunk_fns = base.fill(CHUNK_FNS, {"CHUNK_PY": chunk_py}, set())
    bat_fns = base.fill(BAT_FNS, {"ORACLE_PY": oracle_py, "EXP_N": str(EXP_N), "EXP_L": str(EXP_L)},
                        set())
    fns = prev.J(WARM_FNS) + prev.J(chunk_fns) + prev.J(bat_fns) + prev.J(CELLF_FNS)
    body = prev.rep1(body, CHURN_CELL_DEF, fns + CHURN_CELL_DEF, "the new-function seat")

    # ---- (6) the churn_cell edits ----
    body = prev.rep1(body, '  build_churn_corpus "$D/churn"\n',
                     '  build_churn_corpus "$D/churn"\n'
                     '  build_warm_payloads "$D" > "$D/warm_payloads.txt" 2>&1 || true\n'
                     '  warm_trigger "before cell churn"\n', "the warm seat")
    body = prev.rep1(body, STORES1_ECHO,
                     STORES1_ECHO + '  chunk_gate "$MTP_S1" "$MTP_E1" "$STORES1" "$D/churn_pass1.out"\n',
                     "the chunk gate seat")
    body = prev.rep1(body, LOADEQ_TAIL, LOADEQ_TAIL + '  chunk_load_term\n', "the chunk load seat")
    body = prev.span_replace(body, PYOUT_CASE, PYOUT_ESAC, text.CHURNSCORE_NEW, "the recorded score case")

    # ---- (7) the battery seat ----
    body = prev.rep1(body, TBC_GATE, TBC_GATE + text.BATTERY_BLOCK, "the battery seat")

    # ---- (8) the raw-response capture in churn_probe_pass ----
    body = prev.rep1(body, CPP_LOCAL_OLD, CPP_LOCAL_NEW, "the raw capture declaration")
    body = prev.rep1(body, CPP_PIPE_OLD, CPP_PIPE_NEW, "the raw capture curl")
    body = prev.rep1(body, CPP_STDIN_OLD, CPP_STDIN_NEW, "the raw capture read")
    body = prev.rep1(body, CPP_ARGV_OLD, CPP_ARGV_NEW, "the raw capture argv")

    # ---- (9) the preserve loops gain the raw responses ----
    body = prev.rep_n(body, PRESERVE_LIST, PRESERVE_LIST_NEW, 2, "the preserve loops")

    # ---- (10) the banner + the verdict terms + the NEXT lines ----
    body = prev.lrep(body, 'echo "R426_LMC_BEGIN ', text.BEGIN, "the leg banner")
    body = prev.rep_n(body, VTERMS_OLD, VTERMS_NEW, 2, "the verdict terms")
    body = prev.lrep(body, '  echo "R426_NEXT: the GREEN close-out through THE GATED LANDING TOOL',
                     text.NEXT_GREEN, "the GREEN next line")
    body = prev.lrep(body, '  echo "R426_NEXT: read the corpora FIRST -- ', text.NEXT_RED,
                     "the RED next line")

    # ---- the head + the ship ----
    head = base.fill(text.HEAD_A, {"SRC_MD5": SRC_MD5, "LAUNCH": LAUNCH}, set()) + text.HEAD_B
    runner = "#!/bin/bash\n" + head + body
    ship, runner_md5 = build_ship(stext, runner)
    return {"runner": runner, "ship": ship, "md5": runner_md5, "carried": carried,
            "report": report, "d": d, "fpost": fpost}


def build_ship(stext, runner):
    """The r426 ship: the r425 body under the id swaps, the pinned runner
    md5 computed from the EMITTED bytes, a fresh header whose unchanged
    bullet/refuse/launch blocks are EXTRACTED from the r425 header."""
    runner_md5 = hashlib.md5(runner.encode("utf-8")).hexdigest()
    bullets = prev.bext(stext, "#   - the r424 rt probe overlay (tools/ar/r424_overlays/\n",
                        "#     FAIL = REFUSAL, no live leg on an unreadable registry)\n",
                        "the ship overlay bullets")
    refuse = prev.bext(stext, "# The ship REFUSES unless: the six files are TRACKED-COMMITTED-CLEAN\n",
                       "#   ARC_RIG=<user>@<rig-host> tools/ar/r425_ship_cells.sh\n",
                       "the ship refusal block")
    launch = prev.bext(stext, "# Then the LAUNCH in a SEPARATE ssh call (the ssh-ship-race law; the\n",
                       "#   EXIT-trap W14 CLEAN restore fires at the runner's close-out)\n",
                       "the ship launch block")
    head = (text.SHIP_INTRO + bullets + text.SHIP_RUNNER_BULLET + base.fill(
        text.SHIP_DERIVED, {"SHIP_SRC_MD5": SHIP_SRC_MD5}, set()) + refuse + launch)
    head = prev.rep_n(head, "r425_lmc_cells_p74t.sh", "r426_oracle_stab_p74t.sh", 1,
                      "the header launch runner id")
    head = prev.rep_n(head, "p77_r425_lmc_cells", "p77_r426_oracle_stab", 2, "the header legdir id")
    head = prev.rep_n(head, "tools/ar/r425_ship_cells.sh", "tools/ar/r426_ship_oracle.sh", 1,
                      "the header recipe id")
    head = prev.rep_n(head, "R425_LMC_VERDICT", "R426_ORACLE_VERDICT", 1, "the header verdict id")
    body = stext[stext.index("set -euo pipefail"):]
    body = prev.rep1(body, "'[r]425_lmc_cells_p74t.sh'", "'[r]426_oracle_stab_p74t.sh'",
                    "the ship live-leg pattern")
    body = prev.rep_n(body, "r425_lmc_cells_p74t.sh", "r426_oracle_stab_p74t.sh", 5,
                      "the ship runner id")
    body = prev.rep_n(body, "p77_r425_lmc_cells", "p77_r426_oracle_stab", 1, "the ship legdir id")
    body = prev.rep_n(body, "tools/ar/r425_ship_cells.sh", "tools/ar/r426_ship_oracle.sh", 1,
                      "the ship self id")
    body = prev.rep1(body, "an r425 runner process is live", "an r426 runner process is live",
                    "the live-leg refusal")
    body = re.sub(r"R425_", "R426_", body)
    body = prev.rep_n(body, "R426_LMC_VERDICT", "R426_ORACLE_VERDICT", 1, "the ship verdict poll id")
    body = prev.lrep(body, "RUNNER_MD5=", "RUNNER_MD5=" + runner_md5, "the emitted runner md5 pin")
    body = prev.lrep(body, 'echo "== r425 three-cell ship (', text.SHIP_BANNER, "the ship banner")
    ship = "#!/bin/bash\n" + head + body

    # THE LAUNCH-WINDOW WITNESS: the header line, the ship's echo line and
    # the runner's own header carry ONE launch command, byte-equal (the
    # echo payload carries a 2-space lead the header line drops).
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
    return ship, runner_md5
