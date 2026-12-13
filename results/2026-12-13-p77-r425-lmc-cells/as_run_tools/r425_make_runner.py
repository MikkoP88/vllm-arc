#!/usr/bin/env python3
"""r425_make_runner.py -- derive the r425 THREE-CELL leg runner + its ship tool.

Inputs (each md5-gated before a byte is read; banked oracles are read with
errors=replace after their own md5 gate):
  tools/ar/r424_lmc_cellc_p74t.sh     the tracked r424 runner (the cell-C body)
  tools/ar/r424_ship_cellc.sh         the tracked r424 ship tool
  tools/ar/r417_fork_control.sh       the dense control posture (cell D)
  tools/ar/r301_cert32_gate.sh        GEMMA_NAT + text_battery (cell E)
  the r417 + r301 banked oracles      boot lines / serve log / markers
  vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py  the walk-line format strings

Outputs (DERIVED, never hand-edited; each derivation diff ships beside them):
  tools/ar/r425_lmc_cells_p74t.sh     the three-cell leg runner
  tools/ar/r425_ship_cells.sh         its ship tool
  tools/ar/r425_overlays/DERIVATION-r425_lmc_cells_p74t.sh.diff
  tools/ar/r425_overlays/DERIVATION-r425_ship_cells.sh.diff

THE FIX ROUND the r424 record named (cell C, four items -- each its own
reader law, every expectation DERIVED from the banked bytes):
  1. THE ZERO-COUNT-BOUND LAW   an absent uniq -c row IS the count 0 it
     represents (the r424 lo bound was a legitimate zero, read BEFORE
     pass 1); each boundary keeps its own store-line count
     (RT_STORES_LO / RT_STORES_HI) and the lineage reader cross-checks
     every bound table against it. wnobound is retired.
  2. THE CLASS-ROUTED LEDGER     round_trip routes on the lineage CLASS;
     an UNREADABLE reader state is recorded LINEAGE-UNREADABLE -- never
     a FOREIGN verdict on the engine (the r424 routing defect).
  3. THE CONTENT CONTRACT        ONE shared classifier (contract_class):
     both records coherent by the script-class bands AND non-repetitive
     AND stating THE SAME LAST COUNT; the termination (term= / atcap=)
     a RECORDED COVARIATE, never a contract leg.
  4. THE PROBE CAP HEADROOM      PROBE_CAP=1024 (the longest COMPLETED
     banked record stops at 502); the pass record carries finish=.

Cells D + E are THE UNCONDITIONAL-HOOK FORWARD GATE the r421 record named:
the r421 wheel hook attaches on EVERY model, never assumed -- cell D boots
the DENSE qwen3.8-27b-fp8 at the r417 measured control posture and proves
the hook TRANSPARENT there (the scheduler-role walk reads the handoff once
in the EngineCore at the oracle's own fa-group shape; no idx tier, so the
fail-loud raise cannot fire); cell E boots gemma4-31b at the CERTIFIED
LMC-off posture (r301 GEMMA_NAT) and proves the hook INVISIBLE on a model
with NO LMCache walk at all. Every D/E expectation is derived from a
banked oracle (boot lines, serve log, markers) or the adapter's own format
strings -- the derived-never-asserted law, applied to the author.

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

import r424_make_runner as base  # noqa: E402

base.FAIL = "R425_DERIVE_FAIL"
base.OK = "R425_RUNNER_OK"

SRC_REL = "tools/ar/r424_lmc_cellc_p74t.sh"
SRC_MD5 = "9e0de289d5d43570b4fb8e0d9adb1ba0"
SHIP_SRC_REL = "tools/ar/r424_ship_cellc.sh"
SHIP_SRC_MD5 = "4b7edccccf62466ccaba2aa22175f42e"
R417_REL = "tools/ar/r417_fork_control.sh"
R417_MD5 = "269c84eaf3818f7f3c49399939ea4166"
R301_REL = "tools/ar/r301_cert32_gate.sh"
R301_MD5 = "587a778d3319fb37806b5c62d13f53d6"
ADAPTER_REL = "vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py"
DENSE_BOOT_REL = "results/2026-12-11-p77-r417-upstream-comparison/fork_control/boot.txt"
DENSE_BOOT_MD5 = "0670aa0a18007fe5d9af7663f56678a8"
DENSE_LOG_REL = "results/2026-12-11-p77-r417-upstream-comparison/fork_control/serve_full.log"
DENSE_LOG_MD5 = "17ad2401c4a570f1fe6652ab6618d0ab"
GEMMA_BOOT_REL = "results/2026-12-01-p649-cert32-battery-r301/g0/boot.txt"
GEMMA_BOOT_MD5 = "f02f015279b2645e20ba2c84aa988b7c"
GEMMA_MARK_REL = "results/2026-12-01-p649-cert32-battery-r301/g0/markers.txt"
GEMMA_MARK_MD5 = "d2eed851b5b36a31fa8e6fb227c0d344"

OUT_REL = "tools/ar/r425_lmc_cells_p74t.sh"
SHIP_OUT_REL = "tools/ar/r425_ship_cells.sh"
DIFF_DIR_REL = "tools/ar/r425_overlays"
DIFF_RUNNER_REL = DIFF_DIR_REL + "/DERIVATION-r425_lmc_cells_p74t.sh.diff"
DIFF_SHIP_REL = DIFF_DIR_REL + "/DERIVATION-r425_ship_cells.sh.diff"

LEGDIR = "/root/build/p77_r425_lmc_cells"
LAUNCH = ("nohup setsid bash /root/build/r425_lmc_cells_p74t.sh > " + LEGDIR
          + "/leg.log 2>&1 < /dev/null &")
PROBE_CAP = 1024
# the r424-EMITTED classifier opener (NOT the r423-era base.PYOUT_START: the
# r424 block imports zlib on its opener line; the r425 tail reuses
# base.PYOUT_END, byte-equal at the r424 runner's own tail)
PYOUT_S2 = "  PYOUT=$(python3 -c 'import sys, unicodedata, zlib\n"

# the kit rows: the banked r422 installed-kit manifest == the pinned base
# constants == the tracked tree, three-way (a drifted tree is a dead leg)
KIT_ROWS = (
    (ADAPTER_REL, base.KIT_MD5_R421),
    ("vllm_gaudi/xpu/patches/sched_kv_config_handoff.py", base.HOOK_MD5_R421),
    ("vllm_gaudi/xpu/platform.py", base.PLAT_MD5_R421),
    ("vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py", base.DET_MD5_R418),
    ("vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py", base.XFER_MD5_R418),
)
RUNNER_CONSTS = (
    ("KIT_MD5", base.KIT_MD5_R421), ("HOOK_MD5", base.HOOK_MD5_R421),
    ("PLAT_MD5", base.PLAT_MD5_R421), ("DET_MD5", base.DET_MD5_R418),
    ("XFER_MD5", base.XFER_MD5_R418), ("HMA_MD5", base.HMA_MD5),
    ("OVERLAY_DET_MD5", "7efb846eb1563d9e356d0db29e038f2d"),
    ("R416_DET_MD5", base.R416_MD5), ("PROOF_MD5", base.PROOF_MD5),
    ("RTPROOF_MD5", base.RTP_MD5), ("SERVE_MD5", base.SERVE_MD5),
    ("SERVE_BAK_MD5", base.SERVE_BAK_MD5),
)
VEHICLE_FILES = (
    (base.OV_OUT_REL, "7efb846eb1563d9e356d0db29e038f2d"),
    ("tools/ar/r416_overlays/r416_probe_det.py", base.R416_MD5),
    (base.PROOF_REL, base.PROOF_MD5), (base.RTP_REL, base.RTP_MD5),
)
SHAS = (("PIN", base.PIN_P74T), ("PARENT", base.PIN_P74S), ("GRAND", base.PIN_P74R),
        ("GREAT", base.PIN_P74Q), ("GGREAT", base.PIN_P74P))

NAME_MAP = {"ARC_MODEL": "model", "ARC_SERVED": "served", "ARC_TEMPLATE": "tmpl",
            "ARC_RPARSER": "rp", "ARC_TPARSER": "tp", "ARC_MAXSEQS": "seqs"}
HYB_RE = (r"LMCache hybrid mode: attn layers=\d+ mamba layers=\d+ "
          r"\(fa_gidx=\d+ fa_gidxs=\[[\d, ]+\] mamba_gidxs=\[[\d, ]+\] "
          r"page_bytes=\d+ tpp=\d+\)")

LENIENT = False
PROBLEMS = []
RAW = []


def _fail(what, detail):
    """The measure regime: a failed anchor is recorded, never chained."""
    if LENIENT:
        PROBLEMS.append(what + ": " + detail)
        return
    raise SystemExit(f"{base.FAIL}: {what}: {detail}")


def rep1(text, needle, repl, what):
    return _call(base.replace_once, text, needle, repl, what)


def lrep(text, prefix, new_line, what):
    return _call(base.line_replace, text, prefix, new_line, what)


def brep(text, start, end, new, what):
    return _call(base.block_replace, text, start, end, new, what)


def bext(text, start, end, what):
    return _call(base.block_extract, text, start, end, what)


def _call(fn, *args):
    try:
        return fn(*args)
    except SystemExit as exc:
        _fail(args[-1], str(exc).split("\n")[0])
        return args[0]


def rep_n(text, needle, repl, n, what):
    got = text.count(needle)
    if got != n:
        _fail(what, f"{needle!r} occurs {got}x (want {n})")
    return text.replace(needle, repl)


def J(block):
    """Join a raw block's column-0 + continuations, keeping the raw bytes
    for the plus_law census."""
    RAW.append(block)
    try:
        return base.U(block)
    except SystemExit as exc:
        _fail("the + join", str(exc))
        return block


def line_at(text, prefix, what):
    hits = [ln for ln in text.split("\n") if ln.startswith(prefix)]
    if len(hits) != 1:
        _fail(what, f"{len(hits)} lines start {prefix!r} (want 1)")
        return prefix + "<<MISSING>>"
    return hits[0] + "\n"


def span_replace(text, start, end, new, what):
    """Whole-line span: the unique `start` line through the first later
    line EQUAL to `end` (both inclusive, new replaces the span)."""
    lines = text.split("\n")
    starts = [i for i, ln in enumerate(lines) if ln == start]
    if len(starts) != 1:
        _fail(what, f"{len(starts)} lines equal {start!r} (want 1)")
        return text
    i = starts[0]
    try:
        j = lines.index(end, i + 1)
    except ValueError:
        _fail(what, f"no later line equals {end!r}")
        return text
    return "\n".join(lines[:i] + new.rstrip("\n").split("\n") + lines[j + 1:])


def block_prefix(text, start, end_prefix, what):
    """The block from the unique `start` needle through the END of the
    first later line that starts with `end_prefix` (trailing newline
    included) -- for single-line-span anchors a needle cannot bound."""
    n = text.count(start)
    if n != 1:
        _fail(what, f"start occurs {n}x (want 1)")
        return ""
    i = text.find(start)
    j = text.find("\n" + end_prefix, i + len(start))
    if j < 0:
        _fail(what, f"no later line starts {end_prefix!r}")
        return ""
    k = text.find("\n", j + 1)
    return text[i:k + 1]


def dedent(block, indent, expect, what):
    out = []
    n = 0
    for ln in block.split("\n"):
        if n < expect and ln.startswith(indent):
            ln = ln[len(indent):]
            n += 1
        out.append(ln)
    if n != expect:
        _fail(what, f"dedented {n} lines (want {expect})")
    return "\n".join(out)


def bre(text):
    """A BRE-safe literal: [ and ] escaped, nothing else touched."""
    return text.replace("[", "\\[").replace("]", "\\]")


def read_src(rel, md5):
    data = (ROOT / rel).read_bytes()
    got = hashlib.md5(data).hexdigest()
    if got != md5:
        _fail(rel, f"md5 {got} != the pinned {md5}")
    if b"\r" in data:
        _fail(rel, "CR bytes in an authored source")
    return data.decode("utf-8")


def read_bank(rel, md5):
    data = (ROOT / rel).read_bytes()
    got = hashlib.md5(data).hexdigest()
    if got != md5:
        _fail(rel, f"md5 {got} != the pinned {md5}")
    return data.decode("utf-8", errors="replace")


def line_tokens(boot, head, what):
    hits = [ln for ln in boot.split("\n") if ln.startswith(head)]
    if len(hits) != 1:
        _fail(what, f"{len(hits)} lines start {head!r} (want 1)")
        return {}
    out = {}
    for tok in hits[0].split()[1:]:
        k, _, v = tok.partition("=")
        if "=" in tok:
            out[k] = v
    return out


def knob(boot, key, what):
    m = re.search(r"(?m)^ARC_SERVE_KNOBS .*\b" + re.escape(key) + r"=(\S+)", boot)
    if not m:
        _fail(what, f"no ARC_SERVE_KNOBS {key}= token")
        return ""
    return m.group(1)


def skin_prefix(boot, what):
    hits = [ln for ln in boot.split("\n") if ln.startswith("ARC_SERVE_SKIN ")]
    if len(hits) != 1:
        _fail(what, f"{len(hits)} ARC_SERVE_SKIN lines (want 1)")
        return ""
    m = re.match(r"(ARC_SERVE_SKIN \S+ \S+ )", hits[0])
    if not m:
        _fail(what, f"the skin line does not read family=.. tmpl=.. : {hits[0]!r}")
        return ""
    return m.group(1)


def posture_check(tokens, oracle, what, skip):
    """Every env token maps to an ARC_SERVE_ token with the same value in
    the banked oracle boot -- the posture is DERIVED, never retyped."""
    for tok in tokens:
        k, _, v = tok.partition("=")
        if k in skip:
            continue
        name = NAME_MAP.get(k, k[4:].lower())
        if oracle.get(name) != v:
            _fail(what, f"env {tok!r} vs the oracle {name}={oracle.get(name)!r}")


def gcount_var(text, var, what):
    hits = re.findall(r"(?m)^" + re.escape(var) + r'=\$\(gcount "(.*)"\)$', text)
    if len(hits) != 1:
        _fail(what, f"{var}: {len(hits)} gcount patterns (want 1)")
        return "<<MISSING>>"
    return hits[0]


def bank_pattern(text, what):
    hits = re.findall(r"(?m)^docker exec \$CNAME grep -E \"(.*)\" /root/serve_full\.log "
                      r"> \"\$D/r421_lines\.txt\"", text)
    if len(hits) != 1:
        _fail(what, f"{len(hits)} bank grep lines (want 1)")
        return "<<MISSING>>"
    return hits[0]


def r301_gcount(text, key, what):
    # r301 DEFINES the same census twice (the g0 leg + the later gemma
    # legs): every site must carry the ONE pattern byte-identically.
    hits = re.findall(r"(?m)^ *echo \"" + re.escape(key) + r"=\$\(gcount '([^']+)'\)\"$", text)
    if not hits or len(set(hits)) != 1:
        _fail(what, f"{key}: {len(hits)} r301 gcount patterns, {len(set(hits))} distinct")
        return "<<MISSING>>"
    return hits[0]


# ---------------------------------------------------------------- the blocks

CAP_DEF = r"""# THE PROBE CAP (r425, the fix round's item 4): PROBE_CAP doubles the
# r388b-r424 cap of 512 completion tokens. In the 26-record banked churn
# population the longest COMPLETED record stops at 502 completion tokens.
# A RECORDED COVARIATE, never a contract leg: the r424 p2 record STATES
# the answer in its first sentence, then ENUMERATES all 1400 items as
# JSON (~26 tokens per item) -- NO sane cap terminates that class. The
# content contract (contract_class) gates CONTENT; its line carries
# term= / atcap=. build_churn_corpus reads this value as argv 3 (the
# churn probe only: mix1 stays 64 tokens, the churn_00-max_tokens stay 2).
PROBE_CAP=@@CAP@@
"""

FN_HEAD = r"""
contract_class() {  # contract_class <full-1> <full-2> <ok-1> <ok-2> <cap> [tag]
  # THE CONTENT CONTRACT, ONE CLASSIFIER (r425, the fix round's item 3 --
  # the r424 record's FAIL 2: BOTH passes ran to the cap and the old
  # answer term read the LAST digit-run of a CAPPED tail while both
  # records STATED the answer in their first sentence). A record passes
  # the script-class bands [coherent == transitions < 8 AND distinct
  # non-ascii script classes <= 2, the r394h calibration] AND the
  # repetition guard [dominance < 0.25, zlib ratio >= 0.10]; the pair
  # HELDS when both records pass AND state THE SAME LAST COUNT. The
  # stated count is read from the literal-decoded completion through
  # cue-calibrated patterns (count is N / the number of ... is N /
  # answer: N / = N / a bare N line; 3-6 digits; never an arithmetic
  # operand) -- calibrated on the 26 banked pass records: HELD = the
  # r394g cellC + rig pairs and the r424 cellC pair; every SALAD,
  # REPETITION, empty or unstated banked pair reads BROKEN with its
  # cause legs. The TERMINATION (term= / atcap=) is RECORDED, never a
  # leg. Prints ONE line; exit 0 only on contract=HELD.
  python3 -c 'import ast, re, sys, unicodedata, zlib
"""

# no trailing ")": the call sites do the capture (PYOUT=$(contract_class
# ...)); the $( opens at the CALL SITE, never inside the function
FN_TAIL = r"""sys.exit(0 if cls == "HELD" else 1)' "$1" "$2" "$3" "$4" "$5" "${6:-contract_class}" 2>&1 || true
}
"""

NEW_PY = r"""NUM = r"(?![0-9])(?!\s*[-+/]\s*[0-9])(?!\s*\*(?!\*))"
CA = r"(?:count is[:*\s]{0,10}(?P<c_count>\d{3,6})"
CB = r"|number of (?:items|integers|lines|entries)[^\n\d]{0,12}?is[:*\s=]{0,10}(?P<c_num>\d{3,6})"
CC = r"|answer[:*.\s]{0,12}(?P<c_ans>\d{3,6})"
CD = r"|=\s*\**\s*(?P<c_eq>\d{3,6})"
CE = r"|^[ \t]*\**(?P<c_line>\d{3,6})\**[ \t]*\.?[ \t]*$)"
CUE = re.compile(CA + NUM + CB + NUM + CC + NUM + CD + NUM + CE, re.M | re.I)


def stated(text):
    last = None
    for m in CUE.finditer(text):
        for name in ("c_count", "c_num", "c_ans", "c_eq", "c_line"):
            g = m.group(name)
            if g is not None:
                last = int(g)
    return last


def body(line):
    i = line.find("FULL ")
    return line[i + 5:] if i >= 0 else ""


def decode(line):
    try:
        t = ast.literal_eval(body(line))
    except (ValueError, SyntaxError):
        return None
    return t if isinstance(t, str) else None


def ctof(ok):
    m = re.search(r"completion_tokens (\d+)", ok)
    return int(m.group(1)) if m else -1


def capped(ok, ct, cap):
    i = ok.find("finish ")
    if i >= 0:
        w = ok[i + 7:].split()
        return bool(w) and w[0] == "length"
    return ct >= cap


l1, l2, o1, o2 = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
cap = int(sys.argv[5])
tag = sys.argv[6] if len(sys.argv) > 6 else "contract_class"
q1, q2 = decode(l1), decode(l2)
p1, p2 = extract(l1), extract(l2)
ct1, ct2 = ctof(o1), ctof(o2)
why = []
if not p1:
    why.append("empty-p1")
if not p2:
    why.append("empty-p2")
res = []
for n, (q, p, o, ct) in enumerate(((q1, p1, o1, ct1), (q2, p2, o2, ct2)), 1):
    na, d, t = metrics(p)
    coh = t < 8 and d <= 2
    g = rep_guard(p)
    rep = is_rep(p)
    if rep:
        why.append("repetition-p" + str(n))
    elif not coh:
        why.append("salad-p" + str(n))
    b = q if q is not None else p
    s = stated(b)
    if s is None:
        why.append("unstated-p" + str(n))
    res.append((na, d, t, g, coh, rep, answer(p), s, capped(o, ct, cap), ct, q is not None))
if res[0][7] is not None and res[1][7] is not None and res[0][7] != res[1][7]:
    why.append("answer-split")
cls = "HELD" if not why else "BROKEN"
term = "p2-capped" if res[1][8] else "p2-completed"


def fmt(n, r):
    na, d, t, g, coh, rep, a, s, capd, ct, dq = r
    k = "REPETITION" if rep else ("coherent" if coh else "SALAD")
    out = "p" + str(n) + " nonascii=" + str(na) + " distinct=" + str(d)
    out += " trans=" + str(t) + " rep=" + "{:.3f}/{:.3f}".format(g[0], g[1])
    out += " class=" + k + " answer=" + str(a) + " stated=" + str(s)
    out += " atcap=" + str(int(capd)) + " ct=" + str(ct)
    return out


dec = str(int(res[0][10])) + str(int(res[1][10]))
line = (tag + ": " + fmt(1, res[0]) + " | " + fmt(2, res[1]) + " | cap=" + str(cap)
        + " dec=" + dec + " | contract=" + cls + " cause=" + ("+".join(why) or "-")
        + " | term=" + term)
print(line)
"""
# not a base.U join (no column-0 continuations): its two INDENTED python
# concat lines are legal code, registered for the plus_law census
RAW.append(NEW_PY)

PYOUT_NEW = '''  OK1C=$(grep -m1 "^CHURN1_OK" "$D/churn_pass1.out" 2>/dev/null || true)
  OK2C=$(grep -m1 "^CHURN2_OK" "$D/churn_pass2.out" 2>/dev/null || true)
  PYOUT=$(contract_class "$P1C" "$P2C" "$OK1C" "$OK2C" "$PROBE_CAP" churn_class)
'''

PYMIX_NEW = '''  OK1M=$(grep -m1 "^CHURN1_OK" "$D/churn_pass1.out" 2>/dev/null || true)
  OK2M=$(grep -m1 "^MIX2_OK" "$D/mix2_pass.out" 2>/dev/null || true)
  PYMIX=$(contract_class "$P1C_MX" "$MIX2C" "$OK1M" "$OK2M" "$PROBE_CAP" mix_class)
'''

SCORE_COMMENT = r"""  # THE SCORE-LEVEL IDENTITY GATE -- r425: THE CONTENT CONTRACT through
  # ONE shared classifier (contract_class, defined above churn_cell; the
  # r394h calibration kept: coherent == script transitions < 8 AND
  # distinct non-ascii script classes <= 2, bands from full populations,
  # ZERO overlap). The r404 audit law F.1 + the r409b greedy-divergence
  # finding stand: the contract is CLASS + ANSWER-IDENTITY, never the
  # known-answer literal (the native pass-1 record on this probe class
  # answered 1400 [r394f] and 1001 [r409b]). r425 adds what the r424
  # record's FAIL 2 named: (a) the repetition guard IS the contract (the
  # r423 class was a REPETITION the byte bands alone read coherent);
  # (b) the answer term is the LAST STATED COUNT of the literal-decoded
  # completion, read through cue-calibrated patterns -- the r424 tail
  # term read the last digit-run of a CAPPED JSON enumeration (item 18)
  # while BOTH records stated 1400 up front; (c) THE TERMINATION IS A
  # RECORDED COVARIATE (term= / atcap=), never a contract leg: no sane
  # cap terminates a 1400-item JSON enumeration, and the cap doubled
  # (PROBE_CAP). The KNOWN ANSWER 1400 figures stay BANKED secondary
  # evidence; the BYTE comparison stays BANKED, never gated (the
  # twice-confirmed not-bit-exact law).
"""

CHURN_OK = J(r'''      echo "R425_A_CHURNSCORE_OK (THE CONTENT CONTRACT HELD: both records coherent
+ by the script-class bands AND
+ non-repetitive [dominance < 0.25, zlib ratio >= 0.10] + THE SAME LAST STATED COUNT [the stated= terms,
+ cue-calibrated on the 26 banked pass records] -- the loaded attn+idx+mamba rows preserved the ANSWER
+ through the external path on a NON-REPETITIVE output; the termination [term= / atcap=] is a RECORDED
+ COVARIATE, never a contract leg [p2-capped = a bounded evidence window: the ledger states HELD-CAPPED];
+ the churn_class + rep_guard lines banked in markers.txt [two readers]; the KNOWN ANSWER figures banked
+ as secondary evidence)"''')

CHURN_FAIL = J(r'''      echo "R425_A_CHURNSCORE: FAIL (the content contract broke: read
+ the churn_class + rep_guard lines in
+ markers.txt -- the cause= legs name it: salad-pN / repetition-pN [the r423 class] / unstated-pN /
+ answer-split / empty-pN [p1 = the base itself, cross-read cell B per the 2026-12-10 compare-test law];
+ the run-to-cap is NOT a leg [a recorded covariate: term= / atcap=])"; GATE_FAIL=$((GATE_FAIL+1))''')

MIX_OK = J(r'''      echo "R425_A_MIXSCORE_OK (the CALIBRATED mixed-source contract held
+ through the SHARED classifier: the
+ native anchor + the mixed-assembled record both coherent by the script-class bands AND non-repetitive +
+ THE SAME LAST STATED COUNT -- the #4247 corruption class closed at the score level on the fork kit;
+ byte + length comparisons banked; the termination a recorded covariate)"''')

MIX_FAIL = J(r'''      echo "R425_A_MIXSCORE: FAIL (the calibrated mixed-source contract broke:
+ read the mix_class line in
+ markers.txt -- the cause= legs name it: a SALAD or REPETITION class on MIX2 [or the anchor p1: the base
+ itself, cross-read cell B per the 2026-12-10 compare-test law] or an unstated count or an answer split =
+ the #4247 signature = RED; read $D/mix2_pass.out + $D/load_event_all.txt)"; GATE_FAIL=$((GATE_FAIL+1))''')

CT_ECHO = J(r'''  echo "churn_completion_tokens: native=$CT1C lmc=$CT2C (BANKED --
+ lengths may differ natively; the termination
+ is a RECORDED COVARIATE on the churn_class line [term= / atcap=], never a contract leg)" | tee -a "$D/markers.txt"''')

MIX_COMMENT_NEW = ("  # CLASS bands + the repetition guard + the SAME last stated count\n"
                   "  # [the shared contract_class; termination a recorded covariate],\n"
                   "  # never byte equality)\n")

ZCLAW = r"""  # THE ZERO-COUNT-BOUND LAW (r425 -- the r424 leg's FAIL 1, a READER
  # defect, never an engine defect): the drain poll's store-line count
  # is ALSO kept as this bound's own total and the lineage reader
  # cross-checks the uniq -c table against it. uniq -c prints NOTHING
  # for a count of zero: an EMPTY table is the legitimate zero it
  # represents (the r424 lo bound was read BEFORE pass 1: stores=0),
  # never an absent bound. wnobound is RETIRED.
"""

DRAIN_ECHO = ('  echo "rt_drain_$1 stores=$prev polls=$polls drain=$RT_DRAIN '
              '(the off-thread lag path before the arm signal moved: $2)" '
              '| tee -a "$D/markers.txt"\n')
DRAIN_NEW = DRAIN_ECHO + '  if [ "$1" = "lo" ]; then RT_STORES_LO=$prev; else RT_STORES_HI=$prev; fi\n'

LINEAGE_TAIL_OLD = ("# order -- the (Worker_TPn pid=N) prefix would otherwise answer to\n"
                    "# pid=. Classes: IDENTITY /\n"
                    "# FOREIGN / VACUOUS / UNREADABLE) ----\n")
LINEAGE_TAIL_NEW = ("""# order -- the (Worker_TPn pid=N) prefix would otherwise answer to
# pid=.
# THE ZERO-COUNT-BOUND LAW (r425 -- the r424 leg's FAIL 1, a READER
# defect, never an engine defect): uniq -c prints NOTHING for a count
# of zero. An ABSENT bound row IS the count 0 it represents (the r424
# lo bound was a legitimate zero, read BEFORE pass 1: stores=0), never
# an absent bound -- the as-run reader left win[0]=None over the empty
# lo table and fired unread x22 + wnobound x2 with every substantive
# term green in the same banked line. Each boundary now ALSO keeps its
# own store-line count (RT_STORES_LO / RT_STORES_HI) and the reader
# cross-checks every bound table against it (sumbad). wnobound is
# RETIRED. The reader states are named on the line: nofile (a bound /
# arm / rt file unreadable), sumbad, tbl_extra (a table names a worker
# the registry never saw), unread (a load line with an unreadable
# field or an out-of-range p1n), seq_bad, wbad (the armed store
# indices != the store-line window: a store raced a bound), sig=0
# (an arm file is not 1 idle at lo / 0 idle at hi), loads=0 -- each a
# READER STATE, never a verdict on the engine.
# zdef counts the workers whose lo bound is the legitimate zero.
# Classes: IDENTITY / FOREIGN / VACUOUS / UNREADABLE -- the ledger
# routes on the CLASS) ----
""")

RT_HEAD = "RTLINE=$(python3 -c 'import sys\n"

RT_BODY = J(r"""def num(x):
    return int(x) if x.lstrip("-").isdigit() else -1


bnd = {}
nofile = sumbad = tbl_extra = 0
tots = (num(sys.argv[6]), num(sys.argv[7]))
for slot, path in enumerate((sys.argv[2], sys.argv[3])):
    try:
        with open(path, errors="replace") as fh:
            rows = [ln.split() for ln in fh.read().splitlines() if ln.strip()]
    except OSError:
        nofile += 1
        continue
    tot = 0
    for w in rows:
        if len(w) != 2 or not w[0].isdigit() or not w[1].isdigit():
            sumbad += 1
            continue
        bnd.setdefault(int(w[1]), [None, None])[slot] = int(w[0])
        tot += int(w[0])
    if tots[slot] < 0 or tot != tots[slot]:
        sumbad += 1


def rdarm(path):
    try:
        with open(path, errors="replace") as fh:
            return fh.read().strip()
    except OSError:
        return None


arm = (rdarm(sys.argv[4]), rdarm(sys.argv[5]))
for a in arm:
    if a is None:
        nofile += 1
sig = arm[0] is not None and arm[1] is not None
sig = sig and arm[0].split()[:2] == ["1", "idle"] and arm[1].split()[:2] == ["0", "idle"]


def bounds(pid):
    lo, hi = bnd.get(pid) or (0, 0)
    return (0 if lo is None else lo, 0 if hi is None else hi)


try:
    with open(sys.argv[1], errors="replace") as fh:
        rt = fh.read().splitlines()
except OSError:
    rt = []
    nofile += 1
n_st = {}
armed = {}
loads = hits = p1 = nonp1 = unread = seq_bad = early = late = 0
smin_all = smax_all = None
ex = []


def note(tag, pid, v):
    if len(ex) < 3:
        ex.append(str(pid) + ":" + tag + str(v))


for ln in rt:
    si = fld(ln, "si")
    pid = fld(ln, "pid")
    if " store si=" in ln:
        if si is None or pid is None:
            unread += 1
            continue
        n_st[pid] = n_st.get(pid, 0) + 1
        if si != n_st[pid] - 1:
            seq_bad += 1
        if fld(ln, "p1") == 1:
            armed.setdefault(pid, []).append(si)
        continue
    if " load " not in ln:
        continue
    loads += 1
    pn = fld(ln, "p1n")
    hit = fld(ln, "hit")
    smin = fld(ln, "smin")
    smax = fld(ln, "smax")
    if None in (pn, hit, smin, smax, pid):
        unread += 1
        continue
    lo, hi = bounds(pid)
    if hit > 0:
        hits += hit
    if pn < 0 or pn > hit:
        unread += 1
        continue
    p1 += pn
    nonp1 += hit - pn
    smin_all = smin if smin_all is None else min(smin_all, smin)
    smax_all = smax if smax_all is None else max(smax_all, smax)
    if smin < lo:
        early += 1
        note("e", pid, smin)
    if smax >= hi:
        late += 1
        note("l", pid, smax)
tbl_extra = sum(1 for p in bnd if p not in n_st)
parts = []
zdef = wbad = 0
exw = []
for pid in sorted(n_st, key=str):
    lo, hi = bounds(pid)
    parts.append(str(pid) + ":" + str(lo) + "-" + str(hi))
    if lo == 0:
        zdef += 1
    a = sorted(x for x in armed.get(pid, []) if x is not None)
    if a != list(range(lo, hi)):
        wbad += 1
        if len(exw) < 3:
            exw.append(str(pid) + ":w" + str(len(a)) + "vs" + str(lo) + "-" + str(hi - 1))
if nofile or sumbad or tbl_extra or unread or seq_bad or wbad or not sig or not loads:
    cls = "UNREADABLE"
elif hits == 0:
    cls = "VACUOUS"
elif nonp1:
    cls = "FOREIGN"
else:
    cls = "IDENTITY"
b = ",".join(parts) or "NA"
FMT = ("rt_lineage window={} sig={} loads={} hits={} p1={} nonp1={} smin={} smax={} early={} late={}"
       " wbad={} ex={} seq_bad={} unread={} nofile={} sumbad={} tbl_extra={} zdef={} lineage={}")
print(FMT.format(b, int(sig), loads, hits, p1, nonp1, smin_all, smax_all, early, late, wbad,
                 exw[:3] + ex[:3], seq_bad, unread, nofile, sumbad, tbl_extra, zdef, cls))
+' "$D/rt_lines.txt" "$D/rt_line_lo.txt" "$D/rt_line_hi.txt" "$D/rt_arm_lo.txt"
+ "$D/rt_arm_hi.txt" "${RT_STORES_LO:-}" "${RT_STORES_HI:-}" 2>&1 || true)""")

RTLINE_OK = J(r'''  echo "R425_C_RTLINE_OK (THE HITS ARE THE PROBE'S OWN ROWS: every hit
+ was CARRIED by an ARMED pass-1 store event
+ [p1 == hits; the armed store indices == the store-line window at both bounds -- an ABSENT bound row read
+ as the count 0 it represents, the zero-count-bound law; each bound table cross-checked against its
+ boundary's own store-line count; the arm signal read 1 then 0] [$RTLINE] -- no loaded row came from a
+ store outside the probe's own pass 1; with R425_C_RTMISS this closes THE CONTENT ROUND TRIP PER LINEAGE
+ at the armed attention tier: stored-object == retrieved-object, THE PROBE'S ROWS, across the external
+ store)"''')

RTLINE_FAIL = J(r'''  echo "R425_C_RTLINE: FAIL (read the rt_lineage line in markers.txt: lineage=FOREIGN
+ = hits an ARMED pass-1
+ store did NOT carry [nonp1 > 0: a row another request stored through this same worker, or a row the
+ probe's pass 1 never stored -- THE SAME-WORKER WRONG-OBJECT CLASS; rt_map.txt names each load + its
+ sources; the record terms early / late count the hits whose FIRST store lies outside the window];
+ lineage=VACUOUS = no hit at all [cross-read R425_C_RTMISS]; UNREADABLE = a READER STATE, never a
+ verdict on the engine -- the line names it: nofile > 0 [a bound or arm file unreadable]; sumbad > 0
+ [a bound table's row counts do not sum to its boundary's own store-line count]; tbl_extra > 0 [a table
+ names a worker the registry never saw]; unread > 0 [a load line with an unreadable field or an
+ out-of-range p1n]; seq_bad > 0 [si is not the line ordinal among its worker's store lines]; wbad > 0
+ [the armed store indices != the store-line window: a store raced a bound]; sig=0 [an arm file is not
+ 1 idle at lo / 0 idle at hi]; loads=0; NA = no class read; RTCOUNT not green = never evaluated over
+ an unproven census)"''')

RTL_NEW = 'if [ "$RTC" = "1" ] && [ "$RTLG_CLS" = "IDENTITY" ]; then\n'

LEDGER_COMMENT = r"""# ---- THE HYPOTHESIS LEDGER, CLASS-ROUTED (r425: the r424 content round
# trip + MTP ledger re-told -- round_trip routes on the lineage CLASS
# from the rt_lineage line [IDENTITY / FOREIGN / VACUOUS / UNREADABLE /
# NA]; an UNREADABLE reader state is recorded LINEAGE-UNREADABLE, never
# a verdict on the engine -- the r424 leg routed it FOREIGN-LINEAGE:
# that text asserts nonp1 > 0, which the UNREADABLE class does not
# carry; identity_contract carries its own class [HELD / HELD-CAPPED /
# OPEN]; each verdict DERIVED from this leg's own counts -- the bank's
# primary record; the docs re-tell reads it verbatim) ----
"""

RTV_RAW = J(r"""case "$RTC:$RTM:$RTLG_CLS" in
  1:1:IDENTITY)
@@IDENTITY@@
    ;;
  1:1:FOREIGN)
@@FOREIGN@@
    ;;
  1:1:*)
    RTV="LINEAGE-UNREADABLE (every loaded row HIT + zero offset misses BUT the lineage reader returned
+ $RTLG_CLS -- A READER STATE, NEVER A VERDICT ON THE ENGINE [the r424 routing defect: UNREADABLE was
+ routed FOREIGN-LINEAGE; the zero-count-bound law fixed it forward]: read the rt_lineage line -- nofile /
+ sumbad / tbl_extra / unread / seq_bad / wbad / sig=0 / loads=0 name the state; VACUOUS = no hit at all;
+ NA = no class read)"
    ;;
  1:*)
@@BROKEN@@
    ;;
  *)
@@UNRESOLVED@@
    ;;
esac
""")

IDV_RAW = J(r"""case "${PYOUT:-}" in
  *"contract=HELD"*"term=p2-completed"*)
    IDV_CLS=HELD
    IDV="HELD (p2 coherent [byte bands + NO repetition] + the SAME last stated count + p2 COMPLETED
+ inside the cap -- $HELD_TXT)"
    ;;
  *"contract=HELD"*"term=p2-capped"*)
    IDV_CLS=HELD-CAPPED
    IDV="HELD-CAPPED (the content contract held -- p2 coherent [byte bands + NO repetition] + the
+ SAME last stated count -- but p2 ran to the PROBE_CAP cap: the evidence window is BOUNDED [the r424
+ p2 class: a coherent JSON enumeration no sane cap terminates]; a recorded covariate, never a contract
+ leg -- $HELD_TXT)"
    ;;
  *)
    IDV_CLS=OPEN
@@OPEN@@
    ;;
esac
""")

BEGIN = J(r'''echo "R425_LMC_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG
+ cellC=$MODELM+ARC_SPEC=3+ARC_SPEC_INDEX_SHARE=1
+ +IEXP_W13B=1+ARC_GRAPH=1+ARC_LMC=1+ARC_PD_LMCDIAG_DET(the-r420-probe+the-r424-round-trip-registry:instance-attr-wrap)
+ kv=fp8_e4m3 idx=fp8 bank=$D PROBE_CAP=$PROBE_CAP (THE r425 THREE-CELL LEG ON p74t: CELL C = the r424 cell-C
+ leg under THE FIX ROUND [the zero-count-bound reader law + the class-routed ledger + the content-only
+ identity contract + the probe cap headroom] + the r423 gates carried VERBATIM; CELL D = the dense qwen3.8
+ walk line at the r417 control posture; CELL E = gemma4-31b at the certified LMC-off posture [the
+ unconditional-hook forward gate: the r421 hook attaches on EVERY model -- never assumed]; ONE verdict;
+ the offline proof preflights gate both vehicles BEFORE the boot)"''')

NEXT_GREEN = J(r'''  echo "R425_NEXT: the GREEN close-out through THE GATED LANDING TOOL (pull, bank,
+ VERDICT + SHA256SUMS +
+ born-redaction [the serve logs carry the address classes -- the STAGED leak_sweep re-run is the arbiter]
+ + the bank-time two-reader recounts [rt_lines / rt_map / the bound + arm files / r421_lines + the D + E
+ copies / fm_capture_lines] + the docs re-tells with the span law + the freeze chain) -- THE LEG'S
+ DELIVERABLES: THE FIX ROUND PROVEN LIVE [the zero-count-bound reader law; the class-routed ledger; the
+ content-only identity contract with its recorded termination; the probe cap headroom] + cell C's
+ round-trip + lineage verdicts + the MTP discriminator + the r421 gates + the FM census carried + CELL D
+ [the dense qwen3.8 walk line: the hook TRANSPARENT at the r417 control posture] + CELL E [gemma4-31b at
+ the certified LMC-off posture: the hook INVISIBLE on a model with no LMCache walk] -- then r426: the
+ frozen-snapshot compare -> the EXTHR window-accounting capture point + the MIX1 CPU-LRU class -> the
+ per-lane LMC matrix (fp8 / mxfp8 / mxfp4 / mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW
+ gemma LMC leg -> the multimodal + compile-lane rungs -> P7.8 the faces battery (the pre-upgrade baseline)
+ -> P8.0-P8.6 the v0.33.0 base upgrade -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED
+ all-models precondition, ON THE UPGRADED BASE) -> P7.10 the docs-currency final phase (the LAST phase)"''')

NEXT_RED = J(r'''  echo "R425_NEXT: read the corpora FIRST -- $D/rtproof.txt [the rt registry's preflight proof]
+ + $D/probeproof.txt [the vehicle preflight proof] + $D/markers.txt [the r421_boot_census + fmwrap_seat +
+ r421_census + fm_census + fmreg_census + unreg_census + the mtp marks + the discriminator line + the
+ rep_guard line + the rt_census line + the rt_drain / rt_lineage lines + the churn_class line + the
+ r425_hypotheses ledger + the r43_presence_c record + the cellC_record + r421_census_D + cellD_record +
+ r421_census_E] + $D/rt_lines.txt + $D/rt_map.txt + $D/rt_line_lo.txt + $D/rt_line_hi.txt +
+ $D/rt_arm_lo.txt + $D/rt_arm_hi.txt + $D/r421_lines.txt + $D/r421_lines_D.txt + $D/r421_lines_E.txt +
+ $D/fm_capture_lines.txt + $D/serveC_final.log + $D/serveD_final.log + $D/serveE_final.log + $D/bootD.txt
+ + $D/bootE.txt + $D/spec_win_p1.txt + $D/spec_win_p2.txt + $D/churn_pass1.out + $D/churn_pass2.out +
+ $D/load_event_lines.txt + $D/bootC.txt -- the honest decomposition: an RTPROOF REFUSAL = the shipped
+ bytes (fix + re-ship, no boot happened); the RTCOUNT FAIL = the registry did not see every transfer
+ (read the rt_census line: skip>0 = stores without a frozen snapshot; rtfail>0 = the capture raised;
+ uncounted>0 = a line form this census cannot read); the RTMISS FAIL = THE WRONG-OBJECT CLASS AT THE
+ STORE (read rt_map.txt); the RTLINE FAIL = FOREIGN [hits no armed pass-1 store carried: another
+ request's rows through the same worker -- the hunt stays at the lookup key lineage] / VACUOUS /
+ UNREADABLE [a READER STATE the rt_lineage line names: nofile / sumbad / tbl_extra / unread / seq_bad /
+ wbad / sig=0 / loads=0 -- never a verdict on the engine]; the CHURNSCORE RED = the cause= legs name it
+ (salad-pN / repetition-pN / unstated-pN / answer-split / empty-pN; p1 = the base itself, cross-read
+ cell B); the MTPACC REP-INFLATED = the r423 class again; a CELL D FAIL = the hook is NOT transparent
+ on the dense lane (R425_D_BOOT = read bootD.txt + bootD_tail.txt; R425_D_R421WALK = read
+ r421_lines_D.txt); a CELL E FAIL = the certified gemma LMC-off posture moved under the hook
+ (R425_E_LMCOFF / R425_E_SKIN = the skin law: a RED); the R421HOOK / R421WALK / R421QUIET FAIL = the
+ r423 record; the FM2/FM3 FAIL = the seam itself on the TRUE readbacks; the SEEDDROP / SEEDGUARD /
+ EXTHR / traceback / RAM / KHEALTH classes carry the r394i capture points; a boot death = the
+ overlay/mount class or the r421 fail-loud raise, fix, re-leg (the honest record)"''')

CELLS = J(r"""boot_has() {  # boot_has <boot file> "<key=value ...>" -- each on an ARC_SERVE_ line
  local f=$1 t
  for t in $2; do
    grep -Eq "^ARC_SERVE_.* ${t//./\.}( |$)" "$f" 2>/dev/null || return 1
  done
  return 0
}
@@GEMMA_BATTERY@@
# ==================== CELL D (r425: THE DENSE QWEN3.8 WALK LINE) ====================
# THE UNCONDITIONAL-HOOK FORWARD GATE (the limit the r421 record named):
# platform._WHEEL_HOOKS is unconditional -- the r421 hook attaches on
# EVERY model. This cell boots the DENSE qwen3.8-27b-fp8 at the r417
# measured control posture (ARC_LMC=1, kv fp8_e4m3; the certified
# control leg's own posture, DERIVED from the r417 source + its banked
# oracle boot) on THIS image and proves the hook TRANSPARENT there:
# the wrap installed; the scheduler-role walk reading the handoff
# ONCE in the EngineCore at the oracle control shape (@@D_WALK_TEXT@@);
# NO compressed-idx line (the dense layout has no idx tier, so the
# r421 fail-loud raise cannot fire); stores non-vacuous; ZERO load
# events on a fresh store; the 3-prompt battery coherent. On this
# layout the upstream flatten is type-homogeneous per group, so the
# handoff moves NO slot plan: the functional gates are the transparency
# proof, the walk line the engagement proof. A boot death records FAIL
# and the leg CONTINUES (every cell ends with docker rm -f: the rig is
# never left on an arc image).
free -g > "$D/ram_before_cellD.txt" 2>/dev/null || true
echo "R425_CELLD_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG model=@@D_MODEL@@ posture=the-r417-fork-control
+ (the dense lane: ARC_LMC=1, NO probe overlay) PROBE_CAP=$PROBE_CAP"
sleep 20
D_LIVE=0
env ARC_IMAGE=$IMG ARC_NAME=$CNAME \
@@D_POST@@
    bash $R/serve_arc_b70.sh > "$D/bootD.txt" 2>&1
mkdir -p "$D/cellD"
if boot_has "$D/bootD.txt" "@@D_TOKENS@@"; then
  echo "R425_D_POSTURE_OK (the r417 control posture, read off the ARC_SERVE_ lines: @@D_TOKENS@@)"
else
  echo "R425_D_POSTURE: FAIL (read the ARC_SERVE_LAUNCHED / ARC_SERVE_KNOBS lines in $D/bootD.txt --
+ the r417 control posture is: @@D_TOKENS@@)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if grep -q "@@D_SKIN@@" "$D/bootD.txt"; then
  echo "R425_D_SKIN_OK (@@D_SKIN@@-- the qwen skin law on the dense lane)"
else
  echo "R425_D_SKIN: FAIL (family=qwen tmpl=__qwen_default__ REQUIRED on every qwen boot -- the skin
+ law: a gemma template under a qwen boot is a RED)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if boot_wait "cellD_walk"; then
  D_LIVE=1
  echo "R425_D_BOOT_OK (the dense lane reached health on THIS image under the unconditional hook) $(date -u +%H:%M:%SZ)"
else
  docker cp $CNAME:/root/serve_full.log "$D/serveD_final.log" >/dev/null 2>&1 || true
  tail -30 "$D/bootD.txt" > "$D/bootD_tail.txt" 2>/dev/null || true
  echo "R425_D_BOOT: FAIL (the dense lane did not reach health -- read $D/bootD.txt + $D/bootD_tail.txt:
+ the hook-install lines + any scheduler traceback) $(date -u +%H:%M:%SZ)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "$D_LIVE" = "1" ] && curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "@@D_SERVED@@"; then
  echo "R425_D_IDENTITY_OK (@@D_SERVED@@)"
else
  echo "R425_D_IDENTITY: FAIL (the served identity is not @@D_SERVED@@)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- the dense r421 census (the patterns EXTRACTED from the cell-C
# census lines; the walk + hybrid expectations DERIVED from the r417
# control oracle log + the adapter's own format strings) ----
R421D_HOOK=$(gcount "@@P_HOOK@@")
R421D_WRAP=$(gcount "@@P_WRAP@@")
R421D_WALK_TOT=$(gcount "@@P_WALK_TOT@@")
R421D_WALK=$(gcount "@@P_WALK_D@@")
R421D_WALK_EC=$(gcount "@@P_WALK_EC@@")
R421D_SRCFALL=$(gcount "@@P_SRCFALL@@")
R421D_HM_OK=$(gcount "@@P_HM_D@@")
R421D_HM_BAD=$(gcount "@@P_HM_BAD@@")
R421D_IDX=$(gcount "@@P_IDX@@")
R421D_RAISE=$(gcount "@@P_RAISE@@")
R421D_HKFAIL=$(gcount "@@P_HKFAIL@@")
R421D_ATTRFAIL=$(gcount "@@P_ATTRFAIL@@")
docker exec $CNAME grep -E "@@P_BANK@@" /root/serve_full.log > "$D/r421_lines_D.txt" 2>/dev/null || true
echo "r421_census_D hook_ok=$R421D_HOOK wrap=$R421D_WRAP walk=$R421D_WALK walk_total=$R421D_WALK_TOT
+ walk_enginecore=$R421D_WALK_EC source_fallback=$R421D_SRCFALL hybrid_ok=$R421D_HM_OK hybrid_prefix=$R421D_HM_BAD
+ idx_any=$R421D_IDX raise=$R421D_RAISE hook_failed=$R421D_HKFAIL attach_failed=$R421D_ATTRFAIL"
+ | tee -a "$D/markers.txt"
if [ "${R421D_HOOK:-0}" -ge 1 ] && [ "${R421D_WRAP:-0}" -ge 1 ]; then
  echo "R425_D_R421HOOK_OK (the r421 hook INSTALLED on the dense lane: hook=$R421D_HOOK wrap=$R421D_WRAP
+ -- the unconditional attach PROVEN, never assumed)"
else
  echo "R425_D_R421HOOK: FAIL (the hook did not install on the dense lane: hook=${R421D_HOOK:-NA}
+ wrap=${R421D_WRAP:-NA} hook_failed=${R421D_HKFAIL:-NA} attach_failed=${R421D_ATTRFAIL:-NA} -- zero =
+ the _WHEEL_HOOKS entry or the hook file never loaded [the kit-md5 preflight names which]; a FAILED
+ line = the patch raised at install = RED)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${R421D_WALK_TOT:-0}" = "1" ] && [ "${R421D_WALK:-0}" = "1" ] && [ "${R421D_WALK_EC:-0}" = "1" ] \
   && [ "${R421D_HM_OK:-0}" = "@@D_HM_N@@" ] && [ "${R421D_IDX:-0}" = "0" ]; then
  echo "R425_D_R421WALK_OK (THE HANDOFF READ ON THE DENSE LANE: the scheduler-role walk read the
+ worker-config handoff exactly once, in the EngineCore: walk=$R421D_WALK walk_total=$R421D_WALK_TOT
+ walk_enginecore=$R421D_WALK_EC hybrid_ok=$R421D_HM_OK [the oracle control count @@D_HM_N@@]
+ idx_any=$R421D_IDX -- @@D_WALK_TEXT@@)"
else
  echo "R425_D_R421WALK: FAIL (walk_total=${R421D_WALK_TOT:-NA} walk=${R421D_WALK:-NA}
+ walk_enginecore=${R421D_WALK_EC:-NA} hybrid_ok=${R421D_HM_OK:-NA} idx_any=${R421D_IDX:-NA}
+ source_fallback=${R421D_SRCFALL:-NA} -- total 0 = no scheduler-role walk line; source_fallback > 0 =
+ the walk consumed the FLATTENED scheduler config [the handoff never attached]; total > 1 = more than
+ one scheduler-role init; read $D/r421_lines_D.txt)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "$D_LIVE" = "1" ] && [ "${R421D_RAISE:-0}" = "0" ] && [ "${R421D_SRCFALL:-0}" = "0" ] \
   && [ "${R421D_HM_BAD:-0}" = "0" ] && [ "${R421D_HKFAIL:-0}" = "0" ] && [ "${R421D_ATTRFAIL:-0}" = "0" ]; then
  echo "R425_D_R421QUIET_OK (five absences on the dense lane: no fail-loud raise, no scheduler-config
+ fallback walk, no fa_gidx=0 hybrid prefix, no wheel-hook FAILED line, no hook attach failure)"
else
  echo "R425_D_R421QUIET: FAIL (raise=${R421D_RAISE:-NA} source_fallback=${R421D_SRCFALL:-NA}
+ hybrid_prefix=${R421D_HM_BAD:-NA} hook_failed=${R421D_HKFAIL:-NA} attach_failed=${R421D_ATTRFAIL:-NA}
+ live=$D_LIVE -- a pre-fix class fired, or the cell never reached health [an absence over a dead engine
+ is vacuous]: read $D/r421_lines_D.txt)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- the dense battery + the store probe (the functional transparency
# proof: the battery coherent; the store path non-vacuous; a fresh store
# unloaded -- the r417 control oracle's own counts) ----
GF0=$GATE_FAIL
text_battery "$D/cellD" @@D_SERVED@@
if [ "$GATE_FAIL" = "$GF0" ] && [ -f "$D/cellD/probe.sha256" ]; then
  echo "R425_D_TEXT_OK (the dense 3-prompt battery clean under the hook: $D/cellD)"
else
  GATE_FAIL=$GF0
  echo "R425_D_TEXT: FAIL (the dense battery broke under the hook -- read $D/cellD/probe.out)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
build_churn_corpus "$D/cellD_churn"
churn_probe_pass CHURND "$D/cellD_probe.out" "$D/cellD_churn/churn_probe.json"
sleep 20
docker exec $CNAME grep "Stored .* out of total .* tokens" /root/serve_full.log \
  > "$D/cellD_store_lines.txt" 2>/dev/null || true
D_STORE=$(gcount "Stored [1-9][0-9]* out of total .* tokens")
D_LOADEV=$(gcount "LMCache load event")
echo "cellD_record: store_lines_nonzero=$D_STORE load_events=$D_LOADEV (the r417 control oracle:
+ @@D_STORE_N@@ nonzero store lines, @@D_LOAD_N@@ load events on the fresh store)" | tee -a "$D/markers.txt"
if [ "$D_LIVE" = "1" ] && [ "${D_STORE:-0}" -ge 1 ]; then
  echo "R425_D_STORE_OK (the dense lane STORED through LMCache on THIS image: $D_STORE nonzero store lines)"
else
  echo "R425_D_STORE: FAIL (store_lines_nonzero=${D_STORE:-NA} live=$D_LIVE -- no nonzero store line:
+ the store path is dead on the dense lane, or the cell never reached health)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "$D_LIVE" = "1" ] && [ "${D_LOADEV:-0}" = "0" ]; then
  echo "R425_D_NOLOAD_OK (ZERO load events on the fresh dense store -- the r417 control oracle's own count)"
else
  echo "R425_D_NOLOAD: FAIL (load_events=${D_LOADEV:-NA} live=$D_LIVE -- a load on a fresh unique store,
+ or the cell never reached health)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
docker cp $CNAME:/root/serve_full.log "$D/serveD_final.log" >/dev/null 2>&1 || true
D_TB=$(grep -c "Traceback (most recent call last)" "$D/serveD_final.log" 2>/dev/null || true)
D_TB=$(echo "${D_TB:-0}" | head -1)
if [ ! -s "$D/serveD_final.log" ]; then
  echo "R425_D_TRACEBACK: FAIL (the dense serve log is MISSING or EMPTY -- an unreadable log is never quiet)"
  GATE_FAIL=$((GATE_FAIL+1))
elif [ "$D_TB" = "0" ]; then
  echo "R425_D_TRACEBACK_QUIET (no python traceback in the dense serve log)"
else
  echo "R425_D_TRACEBACK: FAIL ($D_TB traceback lines in the dense serve log)"; GATE_FAIL=$((GATE_FAIL+1))
fi
docker rm -f $CNAME >/dev/null 2>&1
free -g > "$D/ram_after_cellD.txt" 2>/dev/null || true
CELLD_V="hook_${R421D_HOOK:-NA}_wrap_${R421D_WRAP:-NA}_walk_${R421D_WALK:-NA}_ec_${R421D_WALK_EC:-NA}
+_hmok_${R421D_HM_OK:-NA}_idx_${R421D_IDX:-NA}_store_${D_STORE:-NA}_load_${D_LOADEV:-NA}_live_${D_LIVE:-NA}"
echo "R425_CELLD_END $(date -u +%Y-%m-%dT%H:%M:%SZ) $CELLD_V"
# ==================== CELL E (r425: THE GEMMA LMC-OFF CELL) ====================
# THE UNCONDITIONAL-HOOK FORWARD GATE, THE OTHER SIDE: a model with NO
# LMCache walk at all. gemma4-31b boots at the CERTIFIED LMC-OFF posture
# (r301 GEMMA_NAT, the g0 leg: ARC_LMC=0 -- the fp8-KV fallback
# posture, every token DERIVED from the r301 definition and cross-read
# against the banked g0 boot) on THIS image; the hook still attaches
# (unconditional) and must be INVISIBLE: ZERO LMCacheConnector lines,
# ZERO MX-backend lines, the gemma chat template in place (the skin
# law: gemma NEVER under a qwen template), NO walk line, the certified
# chat battery clean. A boot death records FAIL and the leg CONTINUES.
free -g > "$D/ram_before_cellE.txt" 2>/dev/null || true
echo "R425_CELLE_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG model=@@E_MODEL@@ posture=the-r301-GEMMA_NAT
+ (ARC_LMC=0: the certified LMC-off gemma posture)"
sleep 20
E_LIVE=0
env ARC_IMAGE=$IMG ARC_NAME=$CNAME \
@@E_POST@@
    bash $R/serve_arc_b70.sh > "$D/bootE.txt" 2>&1
mkdir -p "$D/cellE"
if boot_has "$D/bootE.txt" "@@E_TOKENS@@"; then
  echo "R425_E_POSTURE_OK (the r301 GEMMA_NAT posture, read off the ARC_SERVE_ lines: @@E_TOKENS@@)"
else
  echo "R425_E_POSTURE: FAIL (read the ARC_SERVE_LAUNCHED / ARC_SERVE_KNOBS lines in $D/bootE.txt --
+ the certified gemma posture is: @@E_TOKENS@@)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if grep -q "@@E_SKIN@@" "$D/bootE.txt"; then
  echo "R425_E_SKIN_OK (@@E_SKIN@@-- the gemma skin law)"
else
  echo "R425_E_SKIN: FAIL (family=gemma + the gemma chat template REQUIRED on every gemma boot -- the
+ skin law: a qwen template under a gemma boot is a RED)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if boot_wait "cellE_hook"; then
  E_LIVE=1
  echo "R425_E_BOOT_OK (the gemma lane reached health on THIS image under the unconditional hook) $(date -u +%H:%M:%SZ)"
else
  docker cp $CNAME:/root/serve_full.log "$D/serveE_final.log" >/dev/null 2>&1 || true
  tail -30 "$D/bootE.txt" > "$D/bootE_tail.txt" 2>/dev/null || true
  echo "R425_E_BOOT: FAIL (the gemma lane did not reach health -- read $D/bootE.txt + $D/bootE_tail.txt)
+ $(date -u +%H:%M:%SZ)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "$E_LIVE" = "1" ] && curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "@@E_SERVED@@"; then
  echo "R425_E_IDENTITY_OK (@@E_SERVED@@)"
else
  echo "R425_E_IDENTITY: FAIL (the served identity is not @@E_SERVED@@)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- the gemma census (the r301 g0 marker patterns, EXTRACTED from
# r301; the expected counts READ from the banked g0 markers file) ----
E_LMC=$(gcount '@@P_LMC@@')
E_MX=$(gcount '@@P_MX@@')
E_SKIN=$(gcount '@@P_SKINP@@')
R421E_HOOK=$(gcount "@@P_HOOK@@")
R421E_WRAP=$(gcount "@@P_WRAP@@")
R421E_WALK_TOT=$(gcount "@@P_WALK_TOT@@")
R421E_RAISE=$(gcount "@@P_RAISE@@")
R421E_HKFAIL=$(gcount "@@P_HKFAIL@@")
R421E_ATTRFAIL=$(gcount "@@P_ATTRFAIL@@")
docker exec $CNAME grep -E "@@P_BANK@@" /root/serve_full.log > "$D/r421_lines_E.txt" 2>/dev/null || true
echo "r421_census_E hook_ok=$R421E_HOOK wrap=$R421E_WRAP walk_total=$R421E_WALK_TOT raise=$R421E_RAISE
+ hook_failed=$R421E_HKFAIL attach_failed=$R421E_ATTRFAIL lmc_lines=$E_LMC mx_lines=$E_MX
+ skin_template_lines=$E_SKIN (the r301 g0 oracle: lmcache_lines=@@E_LMC_N@@ mx_backend_lines=@@E_MX_N@@
+ skin_template_lines=@@E_SKIN_N@@)"
+ | tee -a "$D/markers.txt"
if [ "$E_LIVE" = "1" ] && [ "$E_LMC" = "0" ] && [ "$E_MX" = "0" ] && [ "${E_SKIN:-0}" -ge 1 ]; then
  echo "R425_E_LMCOFF_OK (the certified gemma LMC-OFF posture intact on THIS image: lmc_lines=$E_LMC
+ mx_lines=$E_MX skin_template_lines=$E_SKIN -- the r301 g0 oracle counts)"
else
  echo "R425_E_LMCOFF: FAIL (lmc_lines=$E_LMC mx_lines=$E_MX skin_template_lines=${E_SKIN:-NA}
+ live=$E_LIVE -- the certified gemma posture is LMC OFF with the gemma template in place; read
+ $D/serveE_final.log)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${R421E_HOOK:-0}" -ge 1 ] && [ "${R421E_WRAP:-0}" -ge 1 ]; then
  echo "R425_E_HOOK_OK (the r421 hook INSTALLED on a model with NO LMCache walk: hook=$R421E_HOOK
+ wrap=$R421E_WRAP -- the unconditional attach PROVEN on gemma, never assumed)"
else
  echo "R425_E_HOOK: FAIL (the hook did not install on the gemma lane: hook=${R421E_HOOK:-NA}
+ wrap=${R421E_WRAP:-NA} hook_failed=${R421E_HKFAIL:-NA} attach_failed=${R421E_ATTRFAIL:-NA}
+ live=$E_LIVE)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "$E_LIVE" = "1" ] && [ "${R421E_WALK_TOT:-0}" = "0" ] && [ "${R421E_RAISE:-0}" = "0" ] \
   && [ "${R421E_HKFAIL:-0}" = "0" ] && [ "${R421E_ATTRFAIL:-0}" = "0" ]; then
  echo "R425_E_QUIET_OK (ARC_LMC=0: NO scheduler walk line, no fail-loud raise, no wheel-hook FAILED
+ line, no hook attach failure -- the hook INVISIBLE on a model with no walk)"
else
  echo "R425_E_QUIET: FAIL (walk_total=${R421E_WALK_TOT:-NA} raise=${R421E_RAISE:-NA}
+ hook_failed=${R421E_HKFAIL:-NA} attach_failed=${R421E_ATTRFAIL:-NA} live=$E_LIVE -- a walk line under
+ ARC_LMC=0 or a pre-fix class fired, or the cell never reached health [an absence over a dead engine is
+ vacuous]: read $D/r421_lines_E.txt)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- the certified gemma chat battery (the functional transparency
# proof; the chat-only shape gate: non-empty text on every answer) ----
GF0=$GATE_FAIL
gemma_chat_battery "$D/cellE" @@E_SERVED@@
if [ "$GATE_FAIL" = "$GF0" ] && [ -f "$D/cellE/probe.sha256" ]; then
  echo "R425_E_TEXT_OK (the certified gemma chat battery clean under the hook: $D/cellE)"
else
  GATE_FAIL=$GF0
  echo "R425_E_TEXT: FAIL (the gemma chat battery broke under the hook -- read $D/cellE/probe.out)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
docker cp $CNAME:/root/serve_full.log "$D/serveE_final.log" >/dev/null 2>&1 || true
E_TB=$(grep -c "Traceback (most recent call last)" "$D/serveE_final.log" 2>/dev/null || true)
E_TB=$(echo "${E_TB:-0}" | head -1)
if [ ! -s "$D/serveE_final.log" ]; then
  echo "R425_E_TRACEBACK: FAIL (the gemma serve log is MISSING or EMPTY -- an unreadable log is never quiet)"
  GATE_FAIL=$((GATE_FAIL+1))
elif [ "$E_TB" = "0" ]; then
  echo "R425_E_TRACEBACK_QUIET (no python traceback in the gemma serve log)"
else
  echo "R425_E_TRACEBACK: FAIL ($E_TB traceback lines in the gemma serve log)"; GATE_FAIL=$((GATE_FAIL+1))
fi
docker rm -f $CNAME >/dev/null 2>&1
free -g > "$D/ram_after_cellE.txt" 2>/dev/null || true
CELLE_V="hook_${R421E_HOOK:-NA}_wrap_${R421E_WRAP:-NA}_walktot_${R421E_WALK_TOT:-NA}_lmc_${E_LMC:-NA}
+_mx_${E_MX:-NA}_skin_${E_SKIN:-NA}_live_${E_LIVE:-NA}"
echo "R425_CELLE_END $(date -u +%Y-%m-%dT%H:%M:%SZ) $CELLE_V"
""")

HEAD_A = r"""# r425_lmc_cells_p74t.sh -- THE r425 THREE-CELL LEG ON p74t (cell C + cell
# D + cell E), ONE verdict. DERIVED, NEVER HAND-EDITED: the output of
# tools/ar/r425_make_runner.py over the tracked r424 runner (md5
# @@SRC_MD5@@) -- the derivation diff ships at
# tools/ar/r425_overlays/DERIVATION-r425_lmc_cells_p74t.sh.diff
#
# CELL C -- the r424 cell-C leg in its own vehicle, under THE FIX ROUND
# the r424 record named (each item its own reader law):
#   image vllm-arc:v0.30.0-b70-p74t (the r422 working candidate, fork
#   sha @@PIN@@), the installed kit md5-gated in-container, the r420
#   probe overlay + the r424 round-trip registry over the
#   container-layer bind, ZERO serve delta; the posture ARC_SPEC=3
#   kv=fp8_e4m3 idx=fp8.
#   1. THE ZERO-COUNT-BOUND LAW: an absent bound row IS the count 0 it
#      represents (uniq -c prints nothing for a zero count); each
#      boundary keeps its own store-line count (RT_STORES_LO / _HI)
#      and the lineage reader cross-checks the bound table against it.
#      wnobound is retired; the reader states are named on the line.
#   2. THE CLASS-ROUTED LEDGER: the round_trip verdict routes on the
#      lineage CLASS; an UNREADABLE reader state is recorded
#      LINEAGE-UNREADABLE -- never a FOREIGN verdict on the engine.
#   3. THE CONTENT CONTRACT through ONE shared classifier
#      (contract_class): both records coherent by the script-class
#      bands AND non-repetitive AND stating THE SAME LAST COUNT; the
#      termination (term= / atcap=) a RECORDED COVARIATE, never a
#      contract leg.
#   4. THE PROBE CAP HEADROOM: PROBE_CAP=1024 (the longest COMPLETED
#      banked record stops at 502); the pass record carries finish=.
# CELL D -- the dense qwen3.8-27b-fp8 at the r417 control posture: THE
#   UNCONDITIONAL-HOOK FORWARD GATE (the r421 hook attaches on EVERY
#   model; here it is proven TRANSPARENT on the dense lane).
# CELL E -- gemma4-31b at the certified LMC-off posture (r301
#   GEMMA_NAT): the hook INVISIBLE on a model with NO LMCache walk.
# The r423 gates ride cell C VERBATIM. W14 is restored CLEAN at
# close-out (the EXIT trap; never left on an arc image).
#
# THE RECIPE:
#   ARC_RIG=<user>@<rig-host> tools/ar/r425_ship_cells.sh
#   ssh <user>@<rig-host> '@@LAUNCH@@' < /dev/null
"""

HEAD_B = "#   (poll " + LEGDIR + "/leg.log for R425_LMC_VERDICT)\n#\n"

SHIP_INTRO = r"""# r425_ship_cells.sh -- ship the r425 THREE-CELL leg tool set to
# the rig. NO image, NO engine bytes: the p74t image is BUILT and in
# place (r422, PR #409); this ship moves only the leg's own instruments:
"""

SHIP_RUNNER_BULLET = r"""#   - the derived runner (r425_lmc_cells_p74t.sh, the r424 derivation
#     from the banked r424 as-run: the churn cell + the r421 slot-plan
#     gates + the FM census under the corrected law + THE CONTENT
#     ROUND-TRIP CENSUS and its three gates [RTCOUNT / RTMISS / RTLINE]
#     carried, under THE FIX ROUND [the zero-count-bound reader law +
#     the class-routed ledger + the shared content-contract classifier +
#     the probe cap headroom] + CELL D the dense qwen3.8 walk line at
#     the r417 control posture + CELL E the certified LMC-off gemma
#     cell -- the unconditional-hook forward gate; ONE verdict)
"""

SHIP_DERIVED = r"""# DERIVED, NEVER HAND-EDITED: this file too is the output of
# tools/ar/r425_make_runner.py (over the tracked r424 ship tool, md5
# @@SHIP_SRC_MD5@@) -- the runner md5 pin below is computed from the
# EMITTED runner bytes, never typed; the derivation diff ships at
""" + "# " + DIFF_SHIP_REL + "\n"

SHIP_BANNER = J(r'''echo "== r425 three-cell ship (the r424 vehicle + THE FIX ROUND
+ [the zero-count-bound reader law + the
+ class-routed ledger + the shared content-contract classifier + the probe cap headroom] + CELL D the
+ dense qwen3.8 walk line at the r417 control posture + CELL E the certified LMC-off gemma cell -- the
+ r416 control + the r420 proof + the rt proof carry the r424 bytes VERBATIM)"''')

# ------------------------------------------------------------ the derivations


def derive_pins(body, report):
    """The kit rows three-way (bank == pin == tree), the runner md5/sha
    constants, the vehicle files, the build-log tokens -- the leg's own
    provenance, proven before any byte is emitted."""
    kit = {}
    for ln in (ROOT / base.BANK_KIT_REL).read_text(encoding="utf-8").splitlines():
        md5, _, rel = ln.partition("  ")
        kit[rel] = md5
    for rel, md5 in KIT_ROWS:
        tree = base._md5_file(ROOT / rel)
        if kit.get(rel) != md5 or tree != md5:
            _fail(f"the kit row {rel}", f"bank={kit.get(rel)!r} tree={tree} pin={md5}")
    # the constants lines carry trailing "# ..." prose after the value -- the
    # pin reads the VALUE, the comment stays free prose
    consts = dict(re.findall(r"(?m)^([A-Z0-9_]+)=([0-9a-f]{32})(?:[ \t]+#.*)?$", body))
    for name, md5 in RUNNER_CONSTS:
        if consts.get(name) != md5:
            _fail("the runner constants", f"{name}={consts.get(name)!r} != {md5}")
    shas = dict(re.findall(r"(?m)^([A-Z0-9_]+)=([0-9a-f]{40})(?:[ \t]+#.*)?$", body))
    for name, sha in SHAS:
        if shas.get(name) != sha:
            _fail("the runner shas", f"{name}={shas.get(name)!r} != {sha}")
    for rel, md5 in VEHICLE_FILES:
        got = base._md5_file(ROOT / rel)
        if got != md5:
            _fail(f"the vehicle file {rel}", f"md5 {got} != {md5}")
    blog = (ROOT / base.BANK_BUILD_REL).read_text(encoding="utf-8", errors="replace")
    m = re.search(r"(?m)^IMG=(\S+)$", body)
    if not m:
        _fail("the runner image line", "no ^IMG= line")
        return
    for tok in ("p74t_fork_sha=" + base.PIN_P74T, "p74t_built_by=r422",
                "R422_IMAGE_OK " + m.group(1)):
        if tok not in blog:
            _fail("the r422 build log", f"missing {tok!r}")
    report.append(f"R425_PINS_OK kit_rows={len(KIT_ROWS)} consts={len(RUNNER_CONSTS) + len(SHAS)}"
                  f" image={m.group(1)}")


def derive_dense(r417, adapter, boot, log, report):
    """Cell D's posture + expectations, DERIVED from the r417 source, its
    banked oracle boot + log, and the adapter's own format strings."""
    post = bext(r417, "ARC_IMAGE=vllm-arc:v0.30.0-b70-cert32 \\\n",
                'bash "$R/serve_arc_b70.sh" > "$D/boot.txt" 2>&1\n',
                "the r417 control posture")
    mids = post.split("\n")[1:-2]
    if len(mids) != 2 or any(not ln.endswith(" \\") for ln in mids):
        _fail("the r417 control posture", f"the posture lines drifted: {mids!r}")
    toks = []
    for ln in mids:
        toks += ln[:-2].strip().split(" ")
    oracle = dict(line_tokens(boot, "ARC_SERVE_LAUNCHED ", "the r417 oracle boot"))
    oracle["kvdtype"] = knob(boot, "kvdtype", "the r417 oracle boot")
    posture_check(toks, oracle, "the r417 control posture", skip=("ARC_LMC",))
    tokens = [k + "=" + oracle[k] for k in ("served", "model", "quant", "graph", "spec", "gmu",
                                            "maxlen", "mnbt", "seqs", "tmpl", "rp", "tp")]
    tokens.append("kvdtype=" + oracle["kvdtype"])
    skinp = skin_prefix(boot, "the r417 oracle boot")
    if "family=qwen " not in skinp:
        _fail("the dense skin line", f"{skinp!r} is not family=qwen")
    hybs = re.findall(HYB_RE, log)
    if len(set(hybs)) != 1:
        _fail("the dense oracle log", f"{len(set(hybs))} distinct hybrid lines (want 1)")
    hm_n = len(hybs)
    hyb = hybs[0]
    mm = re.search(r"fa_gidx=(\d+) fa_gidxs=\[([\d, ]+)\]", hyb)
    if not mm or mm.group(2) != mm.group(1):
        _fail("the dense oracle log", f"the hybrid fa group is not the single expected shape: {hyb!r}")
    fa = mm.group(1)
    flat = re.sub(r"[\s\"']+", "", adapter)
    # the walk format string is SPLIT across two source strings in the
    # adapter ("...fa_gidx=%d " + "fa_gidxs=%s idx_layers=%d)") -- capture
    # BOTH fragments, compose the ONE format the engine prints (never
    # retyped)
    fm = re.search(r'"(LMCache scheduler walk source=%s \(fa_gidx=%d )"\s*"'
                   r'(fa_gidxs=%s idx_layers=%d\))"', adapter)
    hm_flat = ("LMCachehybridmode:attnlayers=%dmambalayers=%d(fa_gidx=%dfa_gidxs=%s"
               "mamba_gidxs=%spage_bytes=%dtpp=%d)")
    if not fm or hm_flat not in flat or "LMCachecompressedidxlayers:" not in flat:
        _fail("the adapter", "the walk / hybrid / idx format strings did not compose")
        return {}
    fa_i = int(fa)
    walk = (fm.group(1) + fm.group(2)) % ("handoff", fa_i, [fa_i], 0)
    hm_pat = bre(hyb[:hyb.index("mamba_gidxs=")])
    store_n = len([ln for ln in log.splitlines()
                   if re.match(r".*Stored [1-9][0-9]* out of total .* tokens", ln)])
    load_n = len([ln for ln in log.splitlines() if "LMCache load event" in ln])
    ec_n = len(set(re.findall(r"\(EngineCore pid=\d+\)", log)))
    report.append(f"R425_DENSE_OK fa={fa} hybrid_lines={hm_n} walk={walk!r} stores={store_n}"
                  f" loads={load_n} enginecores={ec_n}")
    # NO trailing newline: the template's own newline after @@D_POST@@
    # terminates the last posture line -- a trailing "\n" here fuses with
    # it into a BLANK line inside the continuation chain, orphaning the
    # env prefix (env-with-no-command PRINTS; the serve script then runs
    # bare at script defaults -- the r425 re-leg's cell-D/E class)
    return {"post": "\n".join("    " + ln for ln in mids), "tokens": " ".join(tokens),
            "skinp": skinp, "walk": walk, "hm_pat": hm_pat, "hm_n": str(hm_n),
            "store_n": str(store_n), "load_n": str(load_n),
            "served": oracle["served"], "model": oracle["model"]}


def derive_gemma(r301, boot, mark, report):
    """Cell E's posture + expectations, DERIVED from the r301 GEMMA_NAT
    definition, its banked g0 oracle boot + markers."""
    m = re.search(r'(?m)^GEMMA_NAT="([^"]+)"$', r301)
    if not m:
        _fail("the r301 GEMMA_NAT", "no GEMMA_NAT definition line")
        return {}
    toks = m.group(1).split(" ")
    oracle = dict(line_tokens(boot, "ARC_SERVE_LAUNCHED ", "the r301 g0 oracle boot"))
    oracle["kvdtype"] = knob(boot, "kvdtype", "the r301 g0 oracle boot")
    posture_check(toks, oracle, "the r301 GEMMA_NAT posture", skip=("ARC_LMC", "ARC_RPC_TIMEOUT"))
    tokens = [k + "=" + oracle[k] for k in ("served", "model", "quant", "graph", "spec", "gmu",
                                            "maxlen", "mnbt", "seqs", "fp8", "tmpl", "rp", "tp")]
    tokens.append("kvdtype=" + oracle["kvdtype"])
    pats = {k: r301_gcount(r301, k, "the r301 gcount patterns") for k in
            ("lmcache_lines", "mx_backend_lines", "skin_template_lines")}
    exp = {}
    for key in pats:
        mm = re.search(r"(?m)^" + re.escape(key) + r"=(\d+)$", mark)
        if not mm:
            _fail("the g0 markers", f"no {key}= line")
            exp[key] = -1
        else:
            exp[key] = int(mm.group(1))
    skinp = skin_prefix(boot, "the r301 g0 oracle boot")
    if "family=gemma " not in skinp:
        _fail("the gemma skin line", f"{skinp!r} is not family=gemma")
    report.append(f"R425_GEMMA_OK tokens={len(toks)} lmc={exp['lmcache_lines']}"
                  f" mx={exp['mx_backend_lines']} skin={exp['skin_template_lines']}")
    # same no-trailing-newline law as derive_dense: the template's own
    # newline terminates the last posture line
    return {"post": "\n".join("    " + t + " \\" for t in toks), "tokens": " ".join(tokens),
            "skinp": skinp, "pats": pats, "exp": exp,
            "served": oracle["served"], "model": oracle["model"]}


def gemma_battery(r301):
    """The certified gemma chat battery, DERIVED from r301 text_battery:
    the chat arm + the gemma shape gate, the completions arm and the abs
    (P1_PARIS) mode removed; the rest byte-identical."""
    try:
        fn = base.shell_fn(r301, "text_battery")
    except SystemExit as exc:
        _fail("the r301 text_battery", str(exc))
        return ""
    head = ("""gemma_chat_battery() {  # $1 = leg dir $2 = served model -- the r301 chat route
  # DERIVED from r301 text_battery (tools/ar/r301_cert32_gate.sh): the
  # chat arm + the gemma shape gate, with the completions arm and the
  # abs (P1_PARIS) mode REMOVED -- the certified gemma battery's own
  # bytes (gemma is chat-only: the raw /v1/completions endpoint has
  # document-continuation semantics there; the native baseline
  # degenerates into think-spam even on NATIVE fp8 KV, so the gate is
  # SHAPE: 3x PROMPT_OK with non-empty text, no nan logprob, no
  # traceback). The logprob gates ride exactly as in r301 (the r271
  # law).
  local CD=$1 mdl=$2
""")
    fn = brep(fn, "text_battery() {  # $1 = leg dir $2 = served model $3 = endpoint\n",
              "  local CD=$1 mdl=$2 EP=${3:-completions} MODE=${4:-abs}\n", head,
              "the battery head")
    fn = brep(fn, "    else\n      curl -s -m 180 http://127.0.0.1:8000/v1/completions -H",
              "n)' >> \"$CD/probe.out\" 2>&1\n    fi\n", "", "the completions arm")
    lines = fn.split("\n")
    if_line = '    if [ "$EP" = chat ]; then'
    if lines.count(if_line) != 1:
        _fail("the r301 text_battery", f"the EP arm line count={lines.count(if_line)}")
        return ""
    i = lines.index(if_line)
    end = ('print("PROMPT_OK", len(t), repr(t[:160]), "LP_N", len(vals), "LP_NAN", n)'
           "\' >> \"$CD/probe.out\" 2>&1")
    j = lines.index(end, i + 1) if end in lines[i + 1:] else -1
    if j < 0:
        _fail("the r301 text_battery", "the chat arm end line not found")
        return ""
    seg = dedent("\n".join(lines[i + 1:j + 1]), "      ", 3, "the chat arm")
    lines = lines[:i] + seg.split("\n") + lines[j + 1:]
    fn = "\n".join(lines)
    gate_region = bext(fn, "    # gemma shape gate: non-empty text on every answer (baseline\n",
                      "  fi\n", "the r301 shape gate")
    gate = dedent(gate_region[:gate_region.index("  fi\n")], "  ", 5, "the shape gate")
    fn = span_replace(fn, '  if [ "$MODE" = abs ]; then', "  fi", gate, "the gemma shape gate")
    return fn + "\n"


def derive():
    src = read_src(SRC_REL, SRC_MD5)
    stext = read_src(SHIP_SRC_REL, SHIP_SRC_MD5)
    r417 = read_src(R417_REL, R417_MD5)
    r301 = read_src(R301_REL, R301_MD5)
    adapter = read_src(ADAPTER_REL, base.KIT_MD5_R421)
    dboot = read_bank(DENSE_BOOT_REL, DENSE_BOOT_MD5)
    dlog = read_bank(DENSE_LOG_REL, DENSE_LOG_MD5)
    gboot = read_bank(GEMMA_BOOT_REL, GEMMA_BOOT_MD5)
    gmark = read_bank(GEMMA_MARK_REL, GEMMA_MARK_MD5)
    report = []
    body = src[src.index("set -uo pipefail"):]
    carried = body
    derive_pins(body, report)
    dense = derive_dense(r417, adapter, dboot, dlog, report)
    gemma = derive_gemma(r301, gboot, gmark, report)
    gem = gemma_battery(r301)

    # ---- the id swaps (RTPROOF_OK keeps its name: the tracked proof tool
    # prints it; the runner greps it by that name) ----
    body = re.sub(r"R424_(?!RTPROOF_OK)", "R425_", body)
    body = rep_n(body, "r424_hypotheses", "r425_hypotheses", 2, "the ledger id")
    body = rep_n(body, "lmc_cellc", "lmc_cells", 2, "the leg-dir id")

    # ---- (4) the probe cap ----
    body = rep1(body, 'mkdir -p "$D"\n',
                base.fill(CAP_DEF, {"CAP": str(PROBE_CAP)}, set()) + 'mkdir -p "$D"\n',
                "the probe cap definition")
    body = rep1(body, "  python3 - \"$1\" \"$MIXMIXW\" <<'PYEOF'\n",
                "  python3 - \"$1\" \"$MIXMIXW\" \"$PROBE_CAP\" <<'PYEOF'\n",
                "the corpus builder argv")
    body = rep1(body, "mixw = int(sys.argv[2])\n", "mixw = int(sys.argv[2])\ncap = int(sys.argv[3])\n",
                "the corpus builder cap read")
    body = rep1(body, '    json.dump({"prompt": probe, "max_tokens": 512, "temperature": 0,\n',
                '    json.dump({"prompt": probe, "max_tokens": cap, "temperature": 0,\n',
                "the churn probe cap")
    old_print = ('print(tag + "_OK", "prompt_tokens", u.get("prompt_tokens"),\n'
                 '      "completion_tokens", u.get("completion_tokens"),\n'
                 '      "LP_N", len(vals), "LP_NAN", n)\n')
    new_print = ('print(tag + "_OK", "prompt_tokens", u.get("prompt_tokens"),\n'
                 '      "completion_tokens", u.get("completion_tokens"),\n'
                 '      "finish", c.get("finish_reason"),\n'
                 '      "LP_N", len(vals), "LP_NAN", n)\n')
    body = rep1(body, old_print, new_print, "the pass record finish term")

    # ---- (3) the shared classifier ----
    blk = bext(body, PYOUT_S2, base.PYOUT_END, "the PYOUT classifier")
    off = len(PYOUT_S2) + len(base.REP_DEFS)
    if not blk.startswith(PYOUT_S2 + base.REP_DEFS + "def extract(line):\n"):
        _fail("the PYOUT classifier", "the REP_DEFS + extract head is not where the contract reads it")
    old_py = blk[off:blk.index("p1 = extract(sys.argv[1]")]
    if "'" in old_py:
        _fail("the PYOUT classifier", "the carried defs carry a single quote")
    fn = FN_HEAD + base.REP_DEFS + old_py + NEW_PY + FN_TAIL
    body = rep1(body, "churn_cell() {  # THE CHURN-CELL GATE: pass 1 (native + store) ->\n",
                fn + "churn_cell() {  # THE CHURN-CELL GATE: pass 1 (native + store) ->\n",
                "the contract_class seat")
    body = brep(body, PYOUT_S2, base.PYOUT_END, PYOUT_NEW, "the PYOUT call site")
    body = brep(body, base.PYMIX_S, base.PYMIX_E, PYMIX_NEW, "the PYMIX call site")

    # ---- the score-gate re-tells (the id swap already ran: R425_ names) ----
    body = brep(body, "  # THE SCORE-LEVEL IDENTITY GATE, r394h-CALIBRATED (the r404 audit\n",
                "  # not-bit-exact law).\n", SCORE_COMMENT, "the score comment")
    body = rep1(body, "  # CLASS bands + the answer split + the run-to-cap signature,\n"
                "  # never byte equality)\n", MIX_COMMENT_NEW, "the mix comment")
    body = lrep(body, "  echo \"churn_completion_tokens: native=", CT_ECHO, "the churn ct echo")
    body = lrep(body, "      echo \"R425_A_CHURNSCORE_OK (", CHURN_OK, "the churn score OK echo")
    body = lrep(body, "      echo \"R425_A_CHURNSCORE: FAIL (", CHURN_FAIL, "the churn score FAIL echo")
    body = lrep(body, "      echo \"R425_A_MIXSCORE_OK (", MIX_OK, "the mix score OK echo")
    body = lrep(body, "      echo \"R425_A_MIXSCORE: FAIL (", MIX_FAIL, "the mix score FAIL echo")

    # ---- (1) the boundary keeps its own count ----
    body = rep1(body, DRAIN_ECHO, DRAIN_NEW, "the boundary store count")
    body = rep1(body, "  prev=-1; same=0; polls=0\n", ZCLAW + "  prev=-1; same=0; polls=0\n",
                "the zero-count law comment")

    # ---- (1) the fixed lineage reader ----
    old_rt = block_prefix(body, "RTLINE=$(python3 -c 'import sys\n", 'print("rt_lineage window={}',
                          "the lineage reader")
    if old_rt:
        fld = old_rt[old_rt.index("def fld(line, key):\n"):old_rt.index("def rd(path):\n")]
        if "'" in fld:
            _fail("the lineage reader", "the carried fld carries a single quote")
        # block_prefix carries the needle's trailing newline; the J()-joined
        # block does not -- re-emit it or the next statement FUSES onto the
        # assignment word (bash -n still parses: `RTLINE=$(...)printf ...` is
        # a legal assignment+command line -- the r425 splice-fusion law)
        body = rep1(body, old_rt, RT_HEAD + fld + RT_BODY + "\n", "the lineage reader")
    body = rep1(body, LINEAGE_TAIL_OLD, LINEAGE_TAIL_NEW, "the lineage comment tail")

    # ---- the lineage gate on the CLASS ----
    body = brep(body, 'RTL=0\ncase "$RTC:$RTLG" in\n', 'if [ "$RTL" = "1" ]; then\n', RTL_NEW,
                "the lineage gate arm")
    body = lrep(body, "  echo \"R425_C_RTLINE_OK (", RTLINE_OK, "the lineage OK echo")
    body = lrep(body, "  echo \"R425_C_RTLINE: FAIL (read the rt_lineage line", RTLINE_FAIL,
                "the lineage FAIL echo")

    # ---- (2) the class-routed ledger ----
    ident = line_at(body, '  RTV="IDENTITY (every loaded row HIT the stored rows -- ',
                    "the IDENTITY verdict text")
    foreign = line_at(body, '  RTV="FOREIGN-LINEAGE (every loaded row HIT + zero offset misses BUT ',
                      "the FOREIGN verdict text")
    broken = line_at(body, '  RTV="BROKEN (misses=$RT_MISS of rows=', "the BROKEN verdict text")
    unres = line_at(body, '  RTV="UNRESOLVED (the rt census not green: ', "the UNRESOLVED verdict text")
    rtv_new = base.fill(RTV_RAW, {"IDENTITY": ident, "FOREIGN": foreign, "BROKEN": broken,
                                  "UNRESOLVED": unres}, set())
    body = span_replace(body, 'if [ "$RTC" = "1" ] && [ "$RTM" = "1" ] && [ "$RTL" = "1" ]; then',
                        "fi", rtv_new, "the RTV chain")
    body = brep(body, "# ---- THE HYPOTHESIS LEDGER (r424: the content round trip across the\n",
                "# verbatim) ----\n", LEDGER_COMMENT, "the ledger comment")
    open_line = line_at(body, '    IDV="OPEN (the contract broke or fired partially -- ',
                        "the OPEN verdict text")
    idv_new = base.fill(IDV_RAW, {"OPEN": open_line}, set())
    body = span_replace(body, 'case "${PYOUT:-}" in', "esac", idv_new, "the IDV case")
    body = rep1(body, " | identity_contract=$IDV | fm2_postread=",
                " | identity_contract=$IDV [${IDV_CLS:-NA}] | fm2_postread=", "the ledger echo")

    # ---- the banners, the cells, the verdict ----
    body = lrep(body, "echo \"R425_LMC_BEGIN ", BEGIN, "the leg banner")
    # measure mode: a failed derivation returns {} and the .get defaults
    # keep the census readable (strict mode raises at the _fail, never
    # reaching this fill with a hole)
    cells_map = {
        "CAP": str(PROBE_CAP), "GEMMA_BATTERY": gem + "\n",
        "D_MODEL": dense.get("model", "NA"), "D_POST": dense.get("post", "NA"),
        "D_TOKENS": dense.get("tokens", "NA"), "D_SKIN": dense.get("skinp", "NA"),
        "D_SERVED": dense.get("served", "NA"), "D_HM_N": dense.get("hm_n", "NA"),
        "D_WALK_TEXT": dense.get("walk", "NA"), "D_STORE_N": dense.get("store_n", "NA"),
        "D_LOAD_N": dense.get("load_n", "NA"),
        "E_MODEL": gemma.get("model", "NA"), "E_POST": gemma.get("post", "NA"),
        "E_TOKENS": gemma.get("tokens", "NA"), "E_SKIN": gemma.get("skinp", "NA"),
        "E_SERVED": gemma.get("served", "NA"),
        "E_LMC_N": str(gemma.get("exp", {}).get("lmcache_lines", "NA")),
        "E_MX_N": str(gemma.get("exp", {}).get("mx_backend_lines", "NA")),
        "E_SKIN_N": str(gemma.get("exp", {}).get("skin_template_lines", "NA")),
        "P_HOOK": gcount_var(body, "R421_HOOK", "the r421 census"),
        "P_WRAP": gcount_var(body, "R421_WRAP", "the r421 census"),
        "P_WALK_TOT": gcount_var(body, "R421_WALK_TOT", "the r421 census"),
        "P_WALK_EC": gcount_var(body, "R421_WALK_EC", "the r421 census"),
        "P_SRCFALL": gcount_var(body, "R421_SRCFALL", "the r421 census"),
        "P_HM_BAD": gcount_var(body, "R421_HM_BAD", "the r421 census"),
        "P_RAISE": gcount_var(body, "R421_RAISE", "the r421 census"),
        "P_HKFAIL": gcount_var(body, "R421_HKFAIL", "the r421 census"),
        "P_ATTRFAIL": gcount_var(body, "R421_ATTRFAIL", "the r421 census"),
        "P_BANK": bank_pattern(body, "the r421 census"),
        "P_LMC": gemma.get("pats", {}).get("lmcache_lines", "NA"),
        "P_MX": gemma.get("pats", {}).get("mx_backend_lines", "NA"),
        "P_SKINP": gemma.get("pats", {}).get("skin_template_lines", "NA"),
        "P_WALK_D": bre(dense.get("walk", "NA")), "P_HM_D": dense.get("hm_pat", "NA"),
        "P_IDX": "LMCache compressed idx layers",
    }
    cells = base.fill(CELLS, cells_map, set())
    gate = "# ---- the RAM-budget gate ----\n"  # re-emitted after the cells, never retyped
    body = rep1(body, "\n\n\n" + gate, "\n\n" + cells + "\n" + gate, "the cells seat")
    body = rep_n(body, "_rt_lineage_${RTLG_CLS}_seat_instance_",
                 "_rt_lineage_${RTLG_CLS}_idv_${IDV_CLS:-NA}_celld_${CELLD_V:-NA}"
                 "_celle_${CELLE_V:-NA}_seat_instance_", 2, "the verdict lineage terms")
    body = lrep(body, "  echo \"R425_NEXT: the GREEN close-out through THE GATED LANDING TOOL",
                NEXT_GREEN, "the GREEN next line")
    body = lrep(body, "  echo \"R425_NEXT: read the corpora FIRST -- ", NEXT_RED, "the RED next line")

    # ---- the header ----
    head_map = {"SRC_MD5": SRC_MD5, "PIN": base.PIN_P74T, "LAUNCH": LAUNCH}
    head = base.fill(HEAD_A, head_map, set()) + HEAD_B
    runner = "#!/bin/bash\n" + head + body

    # ---- the ship tool ----
    ship, runner_md5 = build_ship(stext, runner)
    return {"runner": runner, "ship": ship, "runner_md5": runner_md5,
            "carried": carried, "report": report}


def build_ship(stext, runner):
    """The r425 ship: the r424 body under the id swaps, the pinned runner
    md5 computed from the EMITTED bytes, a fresh header whose unchanged
    bullet blocks are EXTRACTED from the r424 header, never retyped."""
    runner_md5 = hashlib.md5(runner.encode("utf-8")).hexdigest()
    bullets = bext(stext, "#   - the r424 rt probe overlay (tools/ar/r424_overlays/\n",
                   "#     FAIL = REFUSAL, no live leg on an unreadable registry)\n",
                   "the ship overlay bullets")
    refuse = bext(stext, "# The ship REFUSES unless: the six files are TRACKED-COMMITTED-CLEAN\n",
                  "#   ARC_RIG=<user>@<rig-host> tools/ar/r424_ship_cellc.sh\n",
                  "the ship refusal block")
    launch = bext(stext, "# Then the LAUNCH in a SEPARATE ssh call (the ssh-ship-race law; the\n",
                  "#   EXIT-trap W14 CLEAN restore fires at the runner's close-out)\n",
                  "the ship launch block")
    head = (SHIP_INTRO + bullets + SHIP_RUNNER_BULLET + base.fill(
        SHIP_DERIVED, {"SHIP_SRC_MD5": SHIP_SRC_MD5}, set())
        + refuse + launch)
    head = rep_n(head, "r424_lmc_cellc_p74t.sh", "r425_lmc_cells_p74t.sh", 1,
                 "the header launch runner id")
    head = rep_n(head, "p77_r424_lmc_cellc", "p77_r425_lmc_cells", 2, "the header legdir id")
    head = rep_n(head, "tools/ar/r424_ship_cellc.sh", "tools/ar/r425_ship_cells.sh", 1,
                 "the header recipe id")
    head = rep_n(head, "R424_LMC_VERDICT", "R425_LMC_VERDICT", 1, "the header verdict id")
    body = stext[stext.index("set -euo pipefail"):]
    body = rep1(body, "'[r]424_lmc_cellc_p74t.sh'", "'[r]425_lmc_cells_p74t.sh'",
                "the ship live-leg pattern")
    body = rep_n(body, "r424_lmc_cellc_p74t.sh", "r425_lmc_cells_p74t.sh", 5, "the ship runner id")
    body = rep_n(body, "p77_r424_lmc_cellc", "p77_r425_lmc_cells", 1, "the ship legdir id")
    body = rep_n(body, "tools/ar/r424_ship_cellc.sh", "tools/ar/r425_ship_cells.sh", 1,
                 "the ship self id")
    body = rep1(body, "an r424 runner process is live", "an r425 runner process is live",
                "the live-leg refusal")
    body = re.sub(r"R424_(?!RTPROOF_OK|PROBEPROOF_OK)", "R425_", body)
    body = lrep(body, "RUNNER_MD5=", "RUNNER_MD5=" + runner_md5, "the emitted runner md5 pin")
    body = lrep(body, 'echo "== r424 live cell-C ship (', SHIP_BANNER, "the ship banner")
    ship = "#!/bin/bash\n" + head + body

    # THE LAUNCH-WINDOW WITNESS: the header line, the ship's echo line
    # and the runner's own header carry ONE launch command, byte-equal
    # (the echo payload carries a 2-space lead the header line drops).
    hl = [ln for ln in ship.split("\n") if ln.startswith("#   ssh <user>@<rig-host> 'nohup setsid")]
    sl = [ln for ln in ship.split("\n") if ln.startswith(base.LAUNCH_ECHO_PREFIX)]
    rl = [ln for ln in runner.split("\n") if ln.startswith("#   ssh <user>@<rig-host> 'nohup setsid")]
    if len(hl) != 1 or len(sl) != 1 or len(rl) != 1:
        _fail("the launch witness", f"header={len(hl)} ship={len(sl)} runner={len(rl)} (want 1 each)")
    else:
        s = sl[0]
        payload = s[s.index('"') + 1:s.rindex('"')]
        if not payload.startswith("  ssh "):
            _fail("the launch witness", f"the echo payload lost its 2-space lead: {payload!r}")
        want = "#   " + payload[2:].replace("$LEGDIR", LEGDIR)
        if hl[0] != want or rl[0] != want:
            _fail("the launch witness", f"the three launch lines disagree: hl={hl[0]!r} "
                                         f"rl={rl[0]!r} want={want!r}")
    return ship, runner_md5


# ------------------------------------------------------------ the census

RUNNER_CENSUS = (
    ("R424_RTPROOF_OK", 3), ("r424_hypotheses", 0), ("lmc_cellc", 0),
    ("r424_lmc_cellc_p74t.sh", 0), ("set -uo pipefail", 1),
    ("PROBE_CAP=1024", 2), ("PROBE_CAP=$PROBE_CAP", 2),
    ('"max_tokens": 512', 0), ('"max_tokens": cap', 1), ('"$MIXMIXW" "$PROBE_CAP"', 1),
    ("cap = int(sys.argv[3])", 1), ('"finish", c.get("finish_reason"),', 1),
    ("contract_class() {", 1), ('$(contract_class "', 2), ('contract_class "$P1C"', 1),
    ('contract_class "$P1C_MX"', 1),
    ('*"contract=HELD"*"term=p2-completed"*', 1), ('*"contract=HELD"*"term=p2-capped"*', 1),
    ("RT_STORES_LO=$prev", 1), ("RT_STORES_HI=$prev", 1), ("RT_STORES_LO:-", 1),
    ("RT_STORES_HI:-", 1), ("wnobound", 4), ('RTL=0', 0), ('"$RTL"', 0),
    # the statement boundary at the reader seam: the `$(...)-close
    # newline-guarded (a fused `true)printf` drops the newline -> count 0)
    ("|| true)\nprintf '%s\\n' \"$RTLINE\" | tee -a", 1),
    ("IDV_CLS=HELD\n", 1), ("IDV_CLS=HELD-CAPPED\n", 1), ("IDV_CLS=OPEN\n", 1),
    ("identity_contract=$IDV [${IDV_CLS:-NA}]", 1), ("LINEAGE-UNREADABLE", 3),
    ("FOREIGN-LINEAGE (", 1), ("churn_cell_mixed", 1), ("boot_has() {", 1),
    ('text_battery "$D/cellD"', 1), ('gemma_chat_battery() {', 1),
    ('gemma_chat_battery "$D/cellE"', 1), ("R425_CELLD_BEGIN", 1), ("R425_CELLD_END", 1),
    ("R425_CELLE_BEGIN", 1), ("R425_CELLE_END", 1), ("docker rm -f $CNAME", 4),
    ("the RAM-budget gate", 1), ("R425_LMC_VERDICT", 3), ("CT1C", 2), ("CT2C", 2), ('"$CT2"', 0),
    ("p2_ct", 0), ("run-to-cap", 1), ("answer-identity + no", 0), ("512", 5),
    ("_idv_${IDV_CLS:-NA}_celld_${CELLD_V:-NA}", 2),
    ("R425_D_POSTURE_OK", 1), ("R425_E_POSTURE_OK", 1), ("R425_D_R421WALK_OK", 1),
    ("R425_E_LMCOFF_OK", 1), ("R425_D_NOLOAD_OK", 1), ("R425_E_QUIET_OK", 1),
    ("r421_census_D", 2), ("r421_census_E", 2), ("cellD_record", 2),
    ("churn_probe_pass CHURND", 1),
    ("Stored [1-9][0-9]* out of total .* tokens", 1), ("r425_hypotheses", 2),
    # the PRIOR-image ancestry mentions, PINNED (carried provenance: the sha
    # rows + their grep/mismatch echoes + the lineage comments + the
    # MANIFEST line + the r420 proof filename) -- a NEW stale mention
    # shifts the pin = the census fails
    ("p74s", 12), ("p74r", 6), ("p74q", 6), ("p74p", 5),
)

SHIP_CENSUS = (
    ("R424_RTPROOF_OK", 1), ("R420_PROBEPROOF_OK", 1), ("r424_ship_cellc.sh", 0),
    ("r424_lmc_cellc_p74t.sh", 0),
    ("tools/ar/r425_ship_cells.sh", 2), ("r425_lmc_cells_p74t.sh", 7),
    ("p77_r424_lmc_cellc", 0), ("p77_r425_lmc_cells", 3), ("an r425 runner process is live", 1),
    ("R425_", 25), ("R424_", 1), ("r424_rt_probe_det.py", 5), ("r424_rtproof.py", 5),
    ("RUNNER_MD5=", 1), ("set -euo pipefail", 1),
    # the prior-image mentions in the ship: the r420 proof FILENAME
    # (r420_probeproof_p74s.py, the tracked tool's own name) -- pinned
    ("p74s", 5),
)

# the prior-image ancestry mentions are PINNED in the census (the p74s/
# p74r/p74q/p74p rows: the sha rows + their grep/mismatch echoes + the
# lineage comments + the r420 proof filename -- carried provenance, never
# an active seat); STALE_RE is the REPORT naming each line for the
# judgment, and r423/r424 prose + vehicle paths are REPORTED then pinned.
STALE_RE = re.compile(r"(?m)^.*(?:\bp74s\b|\bp74r\b|\bp74q\b|\bp74p\b).*$")
OLD_RE = re.compile(r"(?m)^.*(?:\br424\b|\br423\b).*$")


def judge(out, report):
    runner, ship = out["runner"], out["ship"]
    for label, text, pairs in (("runner", runner, RUNNER_CENSUS), ("ship", ship, SHIP_CENSUS)):
        for needle, expect in pairs:
            got = text.count(needle)
            report.append(f"    {needle[:48]!r:<52} got={got} expect={expect}")
            if got != expect and not LENIENT:
                _fail(f"the {label} census", f"{needle!r} got={got} expect={expect}")
        stale = STALE_RE.findall(text)
        for i, ln in enumerate(stale, 1):
            report.append(f"    {label} stale {i}: {ln.strip()[:100]}")
        for i, ln in enumerate(OLD_RE.findall(text), 1):
            report.append(f"    {label} old {i}: {ln.strip()[:100]}")
    strays = base.plus_law(runner, out["carried"], [(None, b) for b in RAW])
    if strays:
        _fail("the plus law", f"{len(strays)} stray indented + lines")
    bad = [t for t in (runner, ship) if "@@" in t]
    if bad:
        _fail("the fill", "an unresolved @@PLACEHOLDER@@ survived")


def main():
    global LENIENT
    measure = "--measure" in sys.argv[1:]
    LENIENT = measure
    out = derive()
    report = list(out["report"])
    judge(out, report)
    if PROBLEMS:
        report.append(f"PROBLEMS ({len(PROBLEMS)}):")
        report += ["  " + p for p in PROBLEMS]
    if measure:
        print("\n".join(report))
        print("R425_MEASURE_DONE problems=" + str(len(PROBLEMS)))
        return 0
    if PROBLEMS:
        print("\n".join(report))
        raise SystemExit(f"{base.FAIL}: {len(PROBLEMS)} anchor problems (the report above)")
    runner, ship = out["runner"], out["ship"]
    tools = [("r425_lmc_cells_p74t.sh", runner), ("r425_ship_cells.sh", ship)]
    base._parse_gate(tools)
    diff_dir = ROOT / DIFF_DIR_REL
    diff_dir.mkdir(parents=True, exist_ok=True)
    src = (ROOT / SRC_REL).read_text(encoding="utf-8")
    ssrc = (ROOT / SHIP_SRC_REL).read_text(encoding="utf-8")
    (ROOT / OUT_REL).write_bytes(runner.encode("utf-8"))
    (ROOT / SHIP_OUT_REL).write_bytes(ship.encode("utf-8"))
    (ROOT / DIFF_RUNNER_REL).write_bytes(
        base.udiff(src, runner, "a/" + SRC_REL, "b/" + OUT_REL).encode("utf-8"))
    (ROOT / DIFF_SHIP_REL).write_bytes(
        base.udiff(ssrc, ship, "a/" + SHIP_SRC_REL, "b/" + SHIP_OUT_REL).encode("utf-8"))
    print("\n".join(report))
    print("R425_EMIT_OK md5 runner=" + out["runner_md5"]
          + " ship=" + hashlib.md5(ship.encode("utf-8")).hexdigest())
    print(base.OK + " (the three-cell runner + the ship tool + both derivation diffs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
