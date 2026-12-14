"""r427 -- the ORACLE v2 fill from the r426 bank + the bank-time proof.

Every @@..@@ token in r427_oracle_reader.ORACLE_PY is DERIVED here (the
derive-never-type law): the classifier defs are extracted BYTE-IDENTICAL
from the tracked r426 runner's own oracle_read heredoc (the twin law --
one grading scale across the r426 pair classifier, the r427 battery, and
the reader-proof over the r426 banked records), and every constant is
read from the r426 bank bytes, asserted against its pin. The filled text
is emitted as tools/ar/r427_overlays/r427_oracle_v2.py and PROVEN there:
the banked-pair twin (arm A), the fisher twin (arm B), the contract
ladder over the REAL banked records (arm C, four synthetic batteries),
and the constant-carry census (arm D).

The r426 record map (the bank's own manifest + the banked pair):
  P1 = leg/cellC_churn_pass1_resp.json   (answer 1001 -- the r426 native)
  P2 = leg/cellC_churn_pass2_resp.json   (answer 1400 -- the known answer)
  L1..L4 / N1..N3 greedy, LS1..LS6 / NS1..NS6 sampled
  L4 + LS2 = the two r426 degenerate texts (grade 0; the cross-boot terms)
"""

import ast
import hashlib
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r427_oracle_reader as reader  # noqa: E402

BANK = Path("results/2026-12-14-p77-r426-oracle-stab")
ORACLE_TXT = BANK / "leg/bat/oracle.txt"
ORACLE_MD5 = "578ca09901fdd7f37ffb6eb70d4a538f"
MANIFEST_TXT = BANK / "leg/bat/manifest.txt"
MANIFEST_MD5 = "2841d0b483ee4cdb475cc04a36ff0999"
CENSUS_TXT = BANK / "leg/bat/census.txt"
CENSUS_MD5 = "09a7ac12a456d1098369cf217c231b7b"
P1_JSON = "leg/cellC_churn_pass1_resp.json"
P2_JSON = "leg/cellC_churn_pass2_resp.json"
BAT = "leg/bat"

RUNNER = Path("tools/ar/r426_oracle_stab_p74t.sh")
RUNNER_MD5 = "431d86ccee221a4896b493d09ca16e3a"
OUT = Path("tools/ar/r427_overlays/r427_oracle_v2.py")
DIFF = Path("tools/ar/r427_overlays/DERIVATION-r427-bank.txt")

P1_MD5 = "2fa1e600775a36a4f1050d2926bb516a"
P2_MD5 = "68724289fb7f208766f0e363b1443575"
L4_MD5 = "e5a6efa97f67629de06f491f89e88e3d"
LS2_MD5 = "eb9608d24d0d0c23e0c480ed29607a59"
CAP_PIN = 1024
KNOWN_PIN = 1400
EXP_N = 21
EXP_L = 21
EXP_FN = 17
EXP_FL = 17

# the synthetic-battery tag rows: (synthetic tag, source record, census source,
# class, mode). Every source is a REAL r426 banked record / census line.
COH_LD = "P2"      # the loaded coherent greedy (answer 1400)
COH_NAT = "NS1"     # a coherent native sampled record
HELD_ROWS = [
    # the Fisher population: 17 loaded coherent (P2 + L1..L3 + LS* + repeats)
    *[(f"LF{i}", r, "ld", "greedy") for i, r in
      enumerate(["P2", "L1", "L2", "L3", "LS1", "LS3", "LS4", "LS5", "LS6"] + ["P2"] * 8, 1)],
    # 17 native coherent (P1 + N1..N3 + NS1..NS6 + repeats)
    *[(f"NF{i}", r, "nat", "greedy" if i in (1, 2, 3, 4) else "sampled") for i, r in
      enumerate(["P1", "N1", "N2", "N3"] + [f"NS{i}" for i in range(1, 7)] + ["NS1"] * 7, 1)],
]
ISO_COH = [(f"R{i}L", "LS1", "ld", "iso") for i in range(1, 5)] + \
          [(f"R{i}N", "N1", "nat", "iso") for i in range(1, 5)]


def fail(msg):
    print("R427_BANK: FAIL " + msg)
    return 1


def md5f(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def field(line, key):
    m = re.search(r"\b" + key + r"=([^ ]+)", line)
    return m.group(1) if m else None


def extract_defs(runner_text):
    """the r426 runner's own classifier defs, BYTE-IDENTICAL: the span from
    ``REP_DOM = `` (the first classifier constant) inside the oracle_read
    heredoc to the ``CAP = `` line, tail-normalized to the two blank lines
    PEP8 wants."""
    seat = runner_text.find("oracle_read() {")
    if seat < 0:
        raise RuntimeError("the oracle_read seat is absent from the runner")
    heredoc = runner_text.find("<<'PYEOF'", seat)
    if heredoc < 0:
        raise RuntimeError("the oracle_read heredoc marker is absent")
    body = runner_text[heredoc:]
    end = body.find("\nPYEOF\n")
    body = body[:end] if end >= 0 else body
    i = body.find("REP_DOM = ")
    j = body.find("\nCAP = ")
    if i < 0 or j < 0 or j < i:
        raise RuntimeError("the DEFS span is absent (REP_DOM..CAP)")
    defs = body[i:j].rstrip("\n") + "\n\n\n"
    names = ["rep_guard", "is_rep", "extract", "metrics", "answer", "stated",
             "decode", "ctof", "capped"]
    for n in names:
        if ("def " + n + "(") not in defs:
            raise RuntimeError("the DEFS block is missing def " + n)
    ast.parse(defs)  # the census of the census: the extracted span compiles
    return defs, body


def banked_line(text, head):
    for ln in text.split("\n"):
        if ln.startswith(head + " "):
            return ln
    raise RuntimeError("the banked oracle line is absent: " + head)


def run_reader(cwd, *args):
    # the as-run identity law: the proof executes the EXACT emitted bytes
    r = subprocess.run([sys.executable, str(OUT.resolve()), *args],
                       capture_output=True, text=True, cwd=str(cwd))
    return r.returncode, r.stdout + r.stderr


def build_battery(tmp, bank, rows):
    """a synthetic v2 battery: retagged copies of the REAL banked census
    lines + a manifest over the REAL banked record files."""
    cen = CENSUS_TXT.read_text(encoding="utf-8")
    out = []
    for tag, src, _cls, _mode in rows:
        src_line = banked_line(cen, "chunk_census " + src)
        out.append(src_line.replace("chunk_census " + src, "chunk_census " + tag, 1))
    Path(tmp, "census.txt").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    man = []
    for tag, src, cls, mode in rows:
        rel = P1_JSON if src == "P1" else (P2_JSON if src == "P2" else BAT + "/" + src + "_resp.json")
        man.append("\t".join([tag, cls, mode, str((bank / rel).resolve())]))
    Path(tmp, "manifest.txt").write_text("\n".join(man) + "\n", encoding="utf-8", newline="\n")
    return Path(tmp, "census.txt"), Path(tmp, "manifest.txt")


def fisher_twin(k1, n1, k2, n2):
    """the independent SURVIVAL-form re-derivation: 1 - CDF(k1 - 1), a
    different loop than the emitted one-sided tail."""
    t = k1 + k2
    if t == 0 or k1 * n2 <= k2 * n1:
        return 1.0
    cdf = sum(math.comb(n1, k) * math.comb(n2, t - k) for k in range(0, k1))
    return 1.0 - cdf / math.comb(n1 + n2, t)


def prior_chunks(s, width=76):
    """The banked PRIOR as implicit-concatenation chunks (space-boundary
    wraps <= width): every non-final chunk keeps its trailing space INSIDE
    the quotes, so the concatenation re-joins to the banked string
    byte-exact -- asserted by the caller, re-evaluated by ARM D."""
    chunks, cur = [], ""
    for tok in s.split(" "):
        if cur and len(cur) + 1 + len(tok) > width:
            chunks.append(cur + " ")
            cur = tok
        else:
            cur = tok if not cur else cur + " " + tok
    chunks.append(cur)
    return chunks


def main():
    # ---- the md5 gates: the runner + the three bank files
    got = md5f(RUNNER)
    if got != RUNNER_MD5:
        return fail("the tracked r426 runner drifted: md5 {} != pin {}".format(got, RUNNER_MD5))
    for p, pin in ((ORACLE_TXT, ORACLE_MD5), (MANIFEST_TXT, MANIFEST_MD5), (CENSUS_TXT, CENSUS_MD5)):
        got = md5f(p)
        if got != pin:
            return fail("the r426 bank file {} drifted: md5 {} != pin {}".format(p, got, pin))
    runner_text = RUNNER.read_text(encoding="utf-8")

    # ---- the DEFS extraction (byte-identical from the tracked vehicle)
    defs, heredoc = extract_defs(runner_text)
    m = re.search(r"\nCAP = (\d+)\n", heredoc)
    if m is None:
        return fail("the CAP seat is absent from the runner heredoc")
    cap = int(m.group(1))
    m = re.search(r"\nKNOWN = (\d+)\n", heredoc)
    if m is None:
        return fail("the KNOWN seat is absent from the runner heredoc")
    known = int(m.group(1))
    if (cap, known) != (CAP_PIN, KNOWN_PIN):
        return fail("the runner constants moved: CAP={} KNOWN={} (pins {}, {})".format(
            cap, known, CAP_PIN, KNOWN_PIN))

    # ---- the constants from the BANK bytes (asserted against their pins)
    oracle_text = ORACLE_TXT.read_text(encoding="utf-8")
    p1 = field(banked_line(oracle_text, "oracle P1"), "text_md5")
    p2 = field(banked_line(oracle_text, "oracle P2"), "text_md5")
    l4 = field(banked_line(oracle_text, "oracle L4"), "text_md5")
    ls2 = field(banked_line(oracle_text, "oracle LS2"), "text_md5")
    for nm, got_v, pin in (("P1", p1, P1_MD5), ("P2", p2, P2_MD5),
                           ("L4", l4, L4_MD5), ("LS2", ls2, LS2_MD5)):
        if got_v != pin:
            return fail("the banked {} text_md5 {} != pin {}".format(nm, got_v, pin))
    prior = banked_line(oracle_text, "battery_verdict")[len("battery_verdict "):]
    if '"' in prior or "\\" in prior:
        return fail("the banked PRIOR line carries a quote or backslash byte: " + prior)
    chunks = prior_chunks(prior)
    if "".join(chunks) != prior:
        return fail("the PRIOR chunk wrap does not re-join to the banked string")

    # ---- the fill
    text = reader.ORACLE_PY
    text = text.replace("@@DEFS@@\n", defs)
    for tok, val in (("@@CAP@@", cap), ("@@KNOWN@@", known), ("@@P1_MD5@@", p1),
                     ("@@P2_MD5@@", p2), ("@@L4_MD5@@", l4), ("@@LS2_MD5@@", ls2),
                     ("@@PRIOR@@", "\n".join('    "' + c + '"' for c in chunks)),
                     ("@@EXP_N@@", EXP_N), ("@@EXP_L@@", EXP_L),
                     ("@@EXP_FN@@", EXP_FN), ("@@EXP_FL@@", EXP_FL)):
        if tok not in text:
            return fail("the token {} is absent from ORACLE_PY".format(tok))
        text = text.replace(tok, str(val))
    if "@@" in text:
        i = text.find("@@")
        return fail("an unfilled token survives at byte {}: {!r}".format(i, text[i:i + 30]))
    ast.parse(text)
    if "\r" in text:
        return fail("a CR byte in the emitted oracle v2")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8", newline="\n")
    DIFF.write_text(
        "the r427 oracle v2 = the r426 runner's own classifier defs (byte-identical,\n"
        "extracted from the oracle_read heredoc) + the constants read from the r426\n"
        "bank (oracle.txt md5 " + ORACLE_MD5 + ", manifest md5 " + MANIFEST_MD5 +
        ", census md5 " + CENSUS_MD5 + ").\n"
        "CAP=" + str(cap) + " KNOWN=" + str(known) + " P1_MD5=" + p1 + " P2_MD5=" + p2 +
        " L4_MD5=" + l4 + " LS2_MD5=" + ls2 + "\n"
        "PRIOR=" + prior + "\n"
        "the r426 shape on the v2 scale: fisher_p(2, 11, 0, 10) = " +
        str(round(fisher_twin(2, 11, 0, 10), 4)) + " -- the count monopoly's own counts\n"
        "read p >= 0.05 on the one-sided scale (the r426 FAIL 1 retired as the\n"
        "small-population comparison its verdict said it was).\n",
        encoding="utf-8", newline="\n",
    )

    bank = BANK.resolve()
    fails = []

    # ---- ARM A: the banked-pair twin (mode X over the r426 pair records)
    rc, outp = run_reader(bank, "X", P1_JSON, P2_JSON)
    if rc != 0:
        fails.append("arm A rc=" + str(rc))
    g1 = [ln for ln in outp.split("\n") if ln.startswith("oracle CHURN1 ")][0]
    g2 = [ln for ln in outp.split("\n") if ln.startswith("oracle CHURN2 ")][0]
    g1 = g1.replace("oracle CHURN1 ", "oracle P1 ", 1)
    g2 = g2.replace("oracle CHURN2 ", "oracle P2 ", 1)
    for got_l, head, pin, mt in ((g1, "oracle P1", p1, " p1=match"),
                                 (g2, "oracle P2", p2, " p2=match")):
        want = banked_line(oracle_text, head)
        # the substantive terms reproduce byte-identically (through text_md5);
        # the p1=/p2= tail terms flip differ->match because THIS pair IS the
        # reference the constants were derived from
        cut = want.find(" p1=")
        if got_l[:cut] != want[:cut]:
            fails.append("arm A {} drift: {} != {}".format(head, got_l[:cut], want[:cut]))
        if " text_md5=" + pin not in got_l or mt not in got_l:
            fails.append("arm A {}: the twin must carry its own banked md5 + {}".format(head, mt))

    # ---- ARM B: the fisher twin (the emitted function, executed verbatim)
    src = OUT.read_text(encoding="utf-8")
    i = src.find("def fisher_p(")
    j = src.find("\n\n\ndef tmd5", i)
    if i < 0 or j < 0:
        return fail("the emitted fisher_p seat is absent")
    ns = {}
    exec("import math\n" + src[i:j], ns)  # noqa: S102 -- the verbatim-reader law
    fp = ns["fisher_p"]
    for k1, n1, k2, n2 in ((2, 11, 0, 10), (6, 17, 0, 17), (0, 17, 2, 17),
                           (3, 17, 3, 17), (17, 17, 0, 17), (0, 17, 0, 17)):
        a = fp(k1, n1, k2, n2)
        b = fisher_twin(k1, n1, k2, n2)
        if abs(a - b) > 1e-12:
            fails.append("fisher twin {}: {} != {}".format((k1, n1, k2, n2), a, b))
        if (k1 * n2 <= k2 * n1) and a != 1.0:
            fails.append("the at-or-below-null law broken at {}".format((k1, n1, k2, n2)))
    r426_p = round(fp(2, 11, 0, 10), 4)
    if r426_p < 0.05:
        fails.append("the r426 count-monopoly counts must NOT convict at p < 0.05 (got {})".format(
            r426_p))

    # ---- ARM C: the ladder over the REAL banked records (four batteries)
    with tempfile.TemporaryDirectory() as tmp:
        # C1 HELD: every fisher row coherent, iso rows coherent -> HELD-*, rc 0
        cen, man = build_battery(tmp, bank, HELD_ROWS + ISO_COH)
        rc, outp = run_reader(bank, "C", str(cen), str(man))
        v = [ln for ln in outp.split("\n") if ln.startswith("battery_verdict ")][0]
        if rc != 0 or not field(v, "contract").startswith("HELD"):
            fails.append("C1 must read HELD rc=0 (rc={} v={})".format(rc, v[:160]))
        if field(v, "deg_l") != "0" or field(v, "iso_l_deg") != "0":
            fails.append("C1 deg terms must read 0/0 (v={})".format(v[:160]))
        if field(v, "fisher_n") != str(EXP_FN) or field(v, "iso_l") != "4":
            fails.append("C1 population terms drifted (v={})".format(v[:160]))
        # C2 ISOLATION: the iso loaded rows are the REAL r426 L4 degenerate x4
        rows = HELD_ROWS + [(f"R{i}L", "L4", "ld", "iso") for i in range(1, 5)] + \
              [(f"R{i}N", "N1", "nat", "iso") for i in range(1, 5)]
        cen, man = build_battery(tmp, bank, rows)
        rc, outp = run_reader(bank, "C", str(cen), str(man))
        v = [ln for ln in outp.split("\n") if ln.startswith("battery_verdict ")][0]
        if rc == 0 or field(v, "contract") != "ISOLATION-CONVICTED":
            fails.append("C2 must convict via isolation (rc={} v={})".format(rc, v[:160]))
        if field(v, "iso_l_deg") != "4" or field(v, "iso_n_deg") != "0":
            fails.append("C2 iso terms must read 4/0 (v={})".format(v[:160]))
        # C3 RATE: six REAL L4 copies inside the Fisher population, iso coherent
        rows = [r for r in HELD_ROWS if r[0] not in ("LF6", "LF7", "LF8", "LF9", "LF10", "LF11")]
        rows += [(f"LF{i}", "L4", "ld", "greedy") for i in range(6, 12)] + ISO_COH
        cen, man = build_battery(tmp, bank, rows)
        rc, outp = run_reader(bank, "C", str(cen), str(man))
        v = [ln for ln in outp.split("\n") if ln.startswith("battery_verdict ")][0]
        if rc == 0 or field(v, "contract") != "BROKEN-DEGENERATE-RATE":
            fails.append("C3 must convict via the rate (rc={} v={})".format(rc, v[:160]))
        if not (float(field(v, "fisher_p")) < 0.05 and field(v, "deg_l") == "6"):
            fails.append("C3 rate terms must read deg_l=6 p<0.05 (v={})".format(v[:160]))
        # C4 UNREADABLE: the r426 bank's own census + manifest (10/11 parsed
        # against the 21/21 v2 expectation) -- the honest count-mismatch arm
        rc, outp = run_reader(bank, "C", str(CENSUS_TXT.resolve()), str(MANIFEST_TXT.resolve()))
        v = [ln for ln in outp.split("\n") if ln.startswith("battery_verdict ")][0]
        if rc == 0 or field(v, "contract") != "UNREADABLE":
            fails.append("C4 must read UNREADABLE over the r426 bank (rc={} v={})".format(rc, v[:160]))

    # ---- ARM D: the constant-carry census (the emitted bytes carry the bank)
    src = OUT.read_text(encoding="utf-8")
    for nm, val in (("P1_MD5", p1), ("P2_MD5", p2), ("L4_MD5", l4), ("LS2_MD5", ls2)):
        if (nm + ' = "' + val + '"') not in src:
            fails.append("the emitted oracle v2 does not carry {} verbatim".format(nm))
    if "battery_prior " not in src:
        fails.append("the emitted oracle v2 does not carry the PRIOR print site")
    i = src.find("PRIOR = (\n")
    j = src.find("\n)\n", i) if i >= 0 else -1
    if i < 0 or j < 0:
        fails.append("the emitted oracle v2 does not carry the PRIOR block")
    else:
        ns = {}
        exec(src[i:j + 2], ns)  # noqa: S102 -- the verbatim-reader law
        if ns.get("PRIOR") != prior:
            fails.append("the emitted PRIOR block does not re-evaluate to the banked string")

    if fails:
        for f in fails:
            print("R427_BANK: FAIL " + f)
        return 1
    print("R427_BANK_OK defs_lines={} cap={} known={} p1={} p2={} l4={} ls2={} "
          "exp={}/{}/{}/{} prior_len={} oracle_v2_md5={} bytes={}".format(
              defs.count("\n"), cap, known, p1, p2, l4, ls2, EXP_N, EXP_L, EXP_FN, EXP_FL,
              len(prior), md5f(OUT), OUT.stat().st_size))
    return 0


if __name__ == "__main__":
    sys.exit(main())
