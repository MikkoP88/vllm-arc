#!/usr/bin/env python3
"""r421_derive_oracle.py -- DERIVE the r421 banked slot-plan oracle.

The r397 law (a needle set is DERIVED against the actual bytes, never
asserted from a reading). The r421 scheduler replay tool
(r421_schedproof_p74s.py) drives the REAL v0.30.0 scheduler over the
r420 cell-C request stream and gates its replay against the r420 bank's
own attention event labels. This tool takes that bank as its INPUT --
the 741-line fm_capture_lines.txt of
results/2026-12-12-p77-r420-lmc-cellc/, the r416 FM overlay's capture
lines pulled from the serve log -- and derives, per worker rank:

  the ordered event sequence   every [fm2]/[fm3] line's
                               blk=<lo>-<hi>of<pool> span, in serve
                               order (the five [fmwrap]/[fmreg] seat and
                               registry lines carry no span)
  the family segmentation      the leg's own event census: warmup 7
                               stores, pass1 13 stores, churn 27 x 12
                               stores, the p2 LOAD 11 loads, the
                               promotion's 12 re-stores, the decode
                               window 1
  the canonical signature      per family: span (0, 0) reads '0' (the
                               null block -- no real attention block),
                               every other distinct span an
                               equality-class letter in first-appearance
                               order; the churn family is 27 requests,
                               its classes scoped PER REQUEST (the
                               absolute block ids ride the pool's free
                               order)
  the absolute labels          per family: every label's own block ids
                               (<lo>-<hi>), in serve order -- the live
                               pool's actual slot plan

and emits what the replay tool embeds: BANKED_SIG (the six signatures,
the churn one PER REQUEST), BANKED_NULLS (the null-block events per
rank) and BANKED_ABS (the absolute label lists -- a python literal the
replay tool embeds verbatim, never a hand copy, pinned by ABS_MD5 over
the canonical text form). The replay tool
carries the SAME canonical() body (its md5 is printed here so the bank
can prove the two bodies agree) and never a hand-copied reading.

Gates (rc 1 on any miss):
  D1  exactly the two worker ranks, BANKED_TOTAL events each
  D2  every span reads the 301-block pool
  D3  the census segmentation holds in serve order on both ranks
  D4  the two ranks' (kind, lo, hi) sequences are identical
  D5  every one of the 27 churn requests carries the churn signature
  D6  the absolute oracle is STRICTLY STRONGER than the signature
      oracle: the 27 churn requests share one signature but carry at
      least two distinct absolute label lists (the free order moves)
  D7  the EMITTED BANKED_ABS literal evaluates back to the derived lists
      (a wrap that dropped a boundary space would fuse two labels)
  D8  with --check <replay tool>: the BANKED_ABS literal embedded in
      THAT file equals the derived lists and its ABS_MD5 line equals
      the derived md5 (the two tracked files agree -- run it after any
      edit to either, and before shipping the replay tool)

The absolute labels are GATED on the replay side (its CP3k3: the a8-a10
runs reproduced them block for block on three consecutive runs), and so
is the replay's own embedded constant (its CP3k2, the run-time twin of
this tool's D8).

Outputs (under the system temp dir, r421derive/): oracle.json and
banked_abs_block.txt (the emitted literal). RC 0 prints R421_DERIVE_OK.
Usage: r421_derive_oracle.py [--check <replay tool path>]
"""

import ast
import hashlib
import json
import os
import re
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(REPO, "results", "2026-12-12-p77-r420-lmc-cellc", "fm_capture_lines.txt")
OUT = os.path.join(tempfile.gettempdir(), "r421derive")
RANKS = ("Worker_TP0", "Worker_TP1")
NB = 301
CHURN_REQS = 27
CHURN_EVENTS_PER_REQ = 12

# the leg's own event census, in serve order: (family, events per rank, kind)
CENSUS = (
    ("warmup", 7, "fm2"),
    ("pass1", 13, "fm2"),
    ("churn", CHURN_REQS * CHURN_EVENTS_PER_REQ, "fm2"),
    ("load", 11, "fm3"),
    ("restore", 12, "fm2"),
    ("decode2", 1, "fm2"),
)
BANKED_TOTAL = sum(n for _, n, _ in CENSUS)
LETTERS = "abcdefghijklmnopqrstuvwxyz"

LINE = re.compile(
    r"^\((?P<who>Worker_TP\d+|EngineCore) pid=\d+\) \[(?P<kind>fm2|fm3)\] "
    r"(?P<body>.*?)\bblk=(?P<lo>\d+)-(?P<hi>\d+)of(?P<pool>\d+)\b"
)


def canonical(labels):
    """Spans -> the canonical signature: (0, 0) reads '0' (the null
    block), every other distinct span an equality-class letter in
    first-appearance order."""
    order = []
    out = []
    for lo, hi in labels:
        if (lo, hi) == (0, 0):
            out.append("0")
            continue
        if (lo, hi) not in order:
            order.append((lo, hi))
        k = order.index((lo, hi))
        if k >= len(LETTERS):
            raise ValueError(f"more than {len(LETTERS)} equality classes")
        out.append(LETTERS[k])
    return "".join(out)


def parse(path):
    """the per-rank ordered (kind, lo, hi, pool) sequences, in file order"""
    seqs = {}
    with open(path, encoding="utf-8") as f:
        for ln in f.read().split("\n"):
            m = LINE.match(ln)
            if m:
                ev = (m.group("kind"), int(m.group("lo")), int(m.group("hi")), int(m.group("pool")))
                seqs.setdefault(m.group("who"), []).append(ev)
    return seqs


def segment(seq):
    """the census split in serve order -> (families of (kind, lo, hi), mismatch or None)"""
    fams = {}
    pos = 0
    for name, n, kind in CENSUS:
        chunk = [(k, lo, hi) for k, lo, hi, _ in seq[pos : pos + n]]
        if len(chunk) != n:
            return fams, f"{name}: {len(chunk)} events, the census needs {n}"
        bad = [i for i, ev in enumerate(chunk) if ev[0] != kind]
        if bad:
            return fams, f"{name}: event {bad[0]} reads kind={chunk[bad[0]][0]}, the census needs {kind}"
        fams[name] = chunk
        pos += n
    if pos != len(seq):
        return fams, f"{len(seq) - pos} events beyond the census"
    return fams, None


def abs_text(banked_abs):
    """The absolute oracle's canonical text form -- one line per family in
    census order, '<family>:<lo>-<hi> <lo>-hi> ...', LF-terminated -- the
    bytes ABS_MD5 is taken over. The replay tool recomputes it over its own
    embedded BANKED_ABS, so a hand-edit on either side fails loud."""
    return "".join(name + ":" + banked_abs[name] + "\n" for name, _n, _k in CENSUS)


def banked_abs_block(banked_abs, width=96):
    """BANKED_ABS as the python literal the replay tool embeds: each
    family's labels as adjacent string literals, no physical line over
    8 + 2 + width + 2 chars. Every chunk but the last ENDS ON A SPACE (the
    label separator), so python's adjacent-literal concatenation re-joins
    the chunks to the EXACT string -- a wrap that drops the boundary
    space fuses two labels into one (0-0 + 0-0 -> 0-00-0). D7 evaluates
    the emitted text back and compares it to the derived lists."""
    out = ["BANKED_ABS = {"]
    for name, _n, _k in CENSUS:
        chunks = []
        cur = ""
        for lab in banked_abs[name].split():
            cand = f"{cur} {lab}" if cur else lab
            if len(cand) > width and cur:
                chunks.append(cur + " ")
                cur = lab
            else:
                cur = cand
        if cur:
            chunks.append(cur)
        out.append(f'    "{name}": (')
        for i, ch in enumerate(chunks):
            out.append(f'        "{ch}' + ('"),' if i == len(chunks) - 1 else '"'))
    out.append("}")
    return "\n".join(out) + "\n"


def main():
    with open(SRC, "rb") as f:
        src_md5 = hashlib.md5(f.read()).hexdigest()
    seqs = parse(SRC)
    fails = []

    def gate(name, ok, detail=""):
        print(f"[{name}] {'PASS' if ok else 'FAIL'} {detail}")
        if not ok:
            fails.append(name)

    gate("D1", tuple(sorted(seqs)) == RANKS and all(len(seqs[r]) == BANKED_TOTAL for r in RANKS),
         "ranks=" + ",".join(f"{r}:{len(seqs.get(r, []))}" for r in sorted(seqs))
         + f" census_total={BANKED_TOTAL}")

    pools = sorted({ev[3] for r in RANKS for ev in seqs.get(r, [])})
    gate("D2", pools == [NB], f"pools={pools} NB={NB}")

    per_rank = {}
    for r in RANKS:
        fams, why = segment(seqs.get(r, []))
        gate(f"D3:{r}", why is None, why or " + ".join(f"{k}={len(v)}" for k, v in fams.items()))
        per_rank[r] = fams

    flat = {r: [ev[:3] for ev in seqs.get(r, [])] for r in RANKS}
    gate("D4", flat[RANKS[0]] == flat[RANKS[1]],
         f"first_diff={next((i for i, (a, b) in enumerate(zip(flat[RANKS[0]], flat[RANKS[1]])) if a != b), None)}")

    tp0 = per_rank[RANKS[0]]
    # the churn family is 27 requests: the equality classes are scoped
    # PER REQUEST (the absolute block ids ride the pool's free order)
    slices = [tp0.get("churn", [])[i * CHURN_EVENTS_PER_REQ : (i + 1) * CHURN_EVENTS_PER_REQ]
              for i in range(CHURN_REQS)]
    per_req = [canonical([(lo, hi) for _, lo, hi in s]) for s in slices]
    churn_sig = per_req[0]
    gate("D5", len(slices) == CHURN_REQS and set(per_req) == {churn_sig},
         f"distinct_request_signatures={len(set(per_req))} requests={CHURN_REQS}")
    churn_abs = {tuple((lo, hi) for _, lo, hi in s) for s in slices}
    churn_spans = sorted({(lo, hi) for _, lo, hi in tp0.get("churn", [])})
    gate("D6", len(churn_abs) >= 2,
         f"distinct_request_signatures={len(set(per_req))} "
         f"distinct_request_absolute_label_lists={len(churn_abs)}")

    banked_sig = {}
    banked_nulls = 0
    print()
    print(f"source md5 {src_md5}  spans per rank {BANKED_TOTAL}")
    for name, n, _ in CENSUS:
        sig = churn_sig if name == "churn" else canonical([(lo, hi) for _, lo, hi in tp0.get(name, [])])
        banked_sig[name] = sig
        nulls = sum(1 for _, lo, hi in tp0.get(name, []) if (lo, hi) == (0, 0))
        banked_nulls += nulls
        print(f"{name:8s} n={n:3d} nulls={nulls:3d} sig={sig}")
        for r in RANKS:
            print(f"         {r} abs={[f'{lo}-{hi}' for _, lo, hi in per_rank[r].get(name, [])]}")
    print(f"churn    distinct_request_signatures={len(set(per_req))} "
          f"distinct_request_absolute_label_lists={len(churn_abs)} "
          f"distinct_spans={len(churn_spans)} spans={churn_spans}")
    print()
    print("BANKED_SIG = " + json.dumps(banked_sig))
    print(f"BANKED_NULLS = {banked_nulls}")

    os.makedirs(OUT, exist_ok=True)
    # the ABSOLUTE oracle: every label's own block ids per family (the
    # live pool's slot plan). Rank-identical by D3+D4; taken from TP0.
    banked_abs = {name: " ".join(f"{lo}-{hi}" for _, lo, hi in tp0.get(name, [])) for name, _n, _k in CENSUS}
    abs_block = banked_abs_block(banked_abs)
    abs_md5 = hashlib.md5(abs_text(banked_abs).encode()).hexdigest()
    _lit = ast.literal_eval(abs_block.split("=", 1)[1])
    gate("D7", _lit == banked_abs and abs_text(_lit) == abs_text(banked_abs),
         f"labels={sum(len(v.split()) for v in _lit.values())} lines={abs_block.count(chr(10))} "
         f"max_line={max(len(ln) for ln in abs_block.split(chr(10)))}")

    # D8: the replay tool's OWN embedded copy, read from ITS file text
    check_path = None
    argv = sys.argv[1:]
    if argv:
        if len(argv) != 2 or argv[0] != "--check":
            print("usage: r421_derive_oracle.py [--check <replay tool path>]")
            return 2
        check_path = argv[1]
    if check_path is not None:
        with open(check_path, encoding="utf-8") as f:
            their = f.read()
        m_lit = re.search(r"^BANKED_ABS = \{.*?^\}\n", their, re.M | re.S)
        m_pin = re.search(r'^ABS_MD5 = "([0-9a-f]{32})"\n', their, re.M)
        theirs = ast.literal_eval(m_lit.group(0).split("=", 1)[1]) if m_lit else None
        gate("D8", theirs == banked_abs and m_pin is not None and m_pin.group(1) == abs_md5,
             f"file={os.path.basename(check_path)} "
             f"labels={None if theirs is None else sum(len(v.split()) for v in theirs.values())} "
             f"pin={m_pin.group(1) if m_pin else None}")
    with open(os.path.join(OUT, "banked_abs_block.txt"), "w", newline="\n") as f:
        f.write(abs_block)
    print(abs_block, end="")
    print("ABS_MD5 = " + abs_md5)

    # the canonical() body the replay tool must carry verbatim
    with open(os.path.abspath(__file__), encoding="utf-8") as f:
        here = f.read()
    body = here[here.index("def canonical(") : here.index("def parse(")]
    canon_md5 = hashlib.md5(body.encode()).hexdigest()
    print("CANONICAL_MD5 = " + canon_md5)

    with open(os.path.join(OUT, "oracle.json"), "w", newline="\n") as f:
        json.dump({"source_md5": src_md5, "banked_sig": banked_sig, "banked_nulls": banked_nulls,
                   "canonical_md5": canon_md5, "banked_abs": banked_abs, "abs_md5": abs_md5,
                   "per_rank": {r: {k: [list(e) for e in v] for k, v in fams.items()}
                                for r, fams in per_rank.items()}}, f, indent=1)
        f.write("\n")

    if fails:
        print(f"R421_DERIVE_FAIL fails={len(fails)} {fails}")
        return 1
    print("R421_DERIVE_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
