#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""p277_join.py -- the r277 close-out join: the prefill-oracle +
ownership-registry lines (preq/preout/pfbl/btf) x the r276 oracle lines
(decxchk/storec) x disc cells -> the DECISION-TREE verdict per RED
cell, with the r276 instrument corrections applied.

Inputs (the r277 leg's banked artifacts):
  - disc.json (p274_mkg_disc.py): cells with ok/ts/ts_end brackets
  - trace file (trace_disc.txt = grep MXKVTRACE serve.log)

r276 CORRECTIONS THIS JOIN SHIPS (the PR #211 bank):
  - sdiff/dmax regexes accept `nan` (the r276 join silently dropped
    31,918 sdiff=nan lines: 13,442 parsed + 31,918 dropped = 45,360).
  - the decxchk nan-comparison trap is classified, not re-derived:
    the banked r276 emitter is byte-identical (kept for join
    compatibility), so nan-diff rows still print the zero signature
    (dmax=0.000000 hworst=-1 hmed=0.000000).  The verified split is
    applied: zero-sig + qfin=0 + oskip=0 = nan-QUERY rows;
    zero-sig + qfin=1 + oskip=0 = FINITE queries whose walked rows
    went nan = the poisoned-POOL transmission-victim census;
    oskip>0 = vacuous.
  - burst-window NO_DATA is annotated, not silent: a cell with no
    oracle lines reports which cell's bracket its own bracket falls
    inside (the r276 T4a_france artifact: the burst pair shares one
    bracket).

NEW AGGREGATES per cell:
  preq    entry-canary counts: qfin0/kfin0/vfin0 with first offender
  preout  per-tag counts (fast/fc/synth/bulk), ofin0/qfin0/kfin0/vfin0
          first offenders, finite omax max + omax_nan counts
  pfbl/btf the ownership registry: per-cell block-sets and their
          pairwise intersections (the r274 block-set law, now with
          holder evidence), plus the same-second DOUBLE_ALLOC census
          (same id, one second, one block under two request slots)

DECISION TREE (per RED cell, priority order):
  PREFILL_COMPUTE_BIRTH  preout ofin0 with qfin/kfin/vfin=1 -- nan
      born INSIDE first-chunk attention compute from finite inputs
      on a no-pool-read path (the r276 OUTSIDE_PERCALL_LANE
      narrowing, now inside the per-call lane)
  RESIDUAL_BIRTH         preq qfin0 (query nonfinite at entry;
      k/v finite or not) -- the birth is upstream of attention
      (MLP/norm/lateral); the preq first-offender id names the layer
  KERNEL_SKEW            preout omax > max(0.05, 10x clean-ref
      omax) with all-finite -- a prefill-kernel deviation (the
      xcheck3 bulk class on the first-chunk lane)
  DOUBLE_ALLOC           the registry flags this cell's window
  VICTIM_ONLY            only zero-sig-qfin1 (finite-query nan-walk)
      + inherited kfin0 stores -- the request was poisoned by a
      shared block, not a source (the block-set intersection story)
  OUTSIDE_INSTRUMENTED   all monitors clean -- next instrument

Printed per cell, never gated -- the banked raw numbers are the
evidence; the tree arms are the close-out reading.

Usage: python3 p277_join.py <disc.json> <trace_disc.txt>
Exit 0 always (anomalies are data; exit 3 = harness failure: no
cells or no oracle lines -- no verdict may be drawn).
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict

_TS = r"INFO \S+ (\d\d:\d\d:\d\d) \[engine\.py:\d+\] MXKVTRACE "

DECX_RE = re.compile(
    _TS + r"decx win=\S+ fmt=\S+ cache=\(([^)]*)\) "
    r"sl=\[[^\]]*\] bt0=\[[^\]]*\] .* id=(\d+)")
DECXCHK_RE = re.compile(
    _TS + r"decxchk lane=(\S+) fmt=\S+ q=(\d+) sl=\[[^\]]*\] "
    r"dmax=([\d.]+|nan) hworst=(-?\d+) hmed=([\d.]+|nan) oskip=(\d+) "
    r"qfin=(\d) ofin=(\d) id=(\d+)")
STOREC_RE = re.compile(
    _TS + r"storec fmt=\S+ n=(\d+) sdiff=([\d.]+|nan) kfin=(\d) "
    r"cache=\(([^)]*)\) id=(\d+)")
PREQ_RE = re.compile(
    _TS + r"preq q=(\d+) hq=(\d+) d=(\d+) qfin=(\d) kfin=(\d) "
    r"vfin=(\d) msl=(\d+) id=(\d+)")
PREOUT_FULL_RE = re.compile(
    _TS + r"preout tag=(.*?) q=(\d+) ofin=(\d) qfin=(\d) kfin=(\d) "
    r"vfin=(\d) omax=([\d.]+|nan) oh=(-?\d+) omed=([\d.]+|nan) "
    r"id=(\d+)")
PREOUT_SKIP_RE = re.compile(
    _TS + r"preout tag=(.*?) q=(\d+) ofin=(\d) qfin=(\d) kfin=(\d) "
    r"vfin=(\d) omax=SKIP id=(\d+)")
PFBL_RE = re.compile(
    _TS + r"pfbl i=(\d+) q=(\d+) sl=(\d+) cached=(\d+) "
    r"bt=\[([^\]]*)\] id=(\d+)")
BTF_RE = re.compile(
    _TS + r"btf i=(\d+) sl=(\d+) bt=\[([^\]]*)\] id=(\d+)")
ERR_RE = re.compile(_TS + r"(decxchk|storec|preq|preout|pfbl|btf) (.*ERR=)")


def _f(x: str) -> float:
    """nan-safe float(): 'nan' -> float('nan'), never ValueError."""
    try:
        return float(x)
    except ValueError:
        return float("nan")


def main() -> int:
    if len(sys.argv) != 3:
        print("P277_JOIN_FAIL usage: p277_join.py <disc.json> <trace>")
        return 3
    disc_path, trace_path = sys.argv[1], sys.argv[2]

    with open(disc_path, encoding="utf-8") as fh:
        disc = json.load(fh)
    cells = [c for c in disc.get("cells", []) if c.get("ts") and c.get("ts_end")]
    if not cells:
        print("P277_JOIN_FAIL (no cells with ts/ts_end)")
        return 3

    def window_of(ts: str) -> str:
        for c in cells:
            if c["ts"] <= ts < c["ts_end"]:
                return c["tag"]
        last = cells[-1]
        if last["ts_end"] == ts:
            return last["tag"]
        return "outside"

    id_cache: dict[int, str] = {}

    n_chk = n_sto = n_pre = n_pout = n_pf = n_btf = 0
    nan_sdiff = 0
    errs: dict[str, int] = defaultdict(int)
    # zero-signature classification (the r276 verified split)
    zsig_qfin0 = zsig_qfin1 = zsig_skip = 0
    A: dict[str, dict] = defaultdict(lambda: {
        "chk": 0, "dmax": 0.0, "nat": 0, "tri": 0,
        "qfin0": 0, "ofin0": 0, "first_q": None, "first_o": None,
        "zq0": 0, "zq1": 0,
        "sto": 0, "sdiff": 0.0, "sdiff_nan": 0, "kfin0": 0,
        "first_k": None,
        "pre": 0, "pq0": 0, "pk0": 0, "pv0": 0, "first_pq": None,
        "pout": 0, "pof0": 0, "pqf0": 0, "pkf0": 0, "pvf0": 0,
        "omax": 0.0, "omax_nan": 0, "tags": defaultdict(int),
        "first_po": None, "first_pofq": None,
        "blocks": set(), "first_blk": None,
    })
    # ownership registry: (id, ts) -> block -> set(slots); per-cell eras
    step_hold: dict[tuple, dict] = defaultdict(lambda: defaultdict(set))
    # block -> per-cell presence (the r274 block-set law, with holders)
    block_cells: dict[tuple, set] = defaultdict(set)

    with open(trace_path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = ERR_RE.search(line)
            if m:
                errs[m.group(2)] += 1
                continue
            m = DECX_RE.search(line)
            if m:
                id_cache[int(m.group(3))] = m.group(2)
                continue
            m = DECXCHK_RE.search(line)
            if m:
                (ts, lane, _q, dmax, hworst, hmed, oskip,
                 qfin, ofin, ident) = m.groups()
                n_chk += 1
                a = A[window_of(ts)]
                a["chk"] += 1
                d = _f(dmax)
                if d == d:  # nan-safe max
                    a["dmax"] = max(a["dmax"], d)
                a["nat" if lane == "nat" else "tri"] += 1
                # the r276 nan-comparison-trap signature (emitter is
                # byte-identical by design; classify, don't re-derive)
                if _f(dmax) == 0.0 and int(hworst) == -1 \
                        and _f(hmed) == 0.0:
                    if int(oskip) > 0:
                        zsig_skip += 1
                    elif qfin == "0":
                        zsig_qfin0 += 1
                        a["zq0"] += 1
                    else:
                        zsig_qfin1 += 1
                        a["zq1"] += 1
                if qfin == "0":
                    a["qfin0"] += 1
                    if a["first_q"] is None:
                        a["first_q"] = (ts, int(ident))
                if ofin == "0":
                    a["ofin0"] += 1
                    if a["first_o"] is None:
                        a["first_o"] = (ts, int(ident))
                continue
            m = STOREC_RE.search(line)
            if m:
                ts, _n, sdiff, kfin, _cache, ident = m.groups()
                n_sto += 1
                a = A[window_of(ts)]
                a["sto"] += 1
                s = _f(sdiff)
                if s == s:
                    a["sdiff"] = max(a["sdiff"], s)
                else:
                    a["sdiff_nan"] += 1
                    nan_sdiff += 1
                if kfin == "0":
                    a["kfin0"] += 1
                    if a["first_k"] is None:
                        a["first_k"] = (ts, int(ident))
                continue
            m = PREQ_RE.search(line)
            if m:
                (ts, _q, _hq, _d, qfin, kfin, vfin,
                 _msl, ident) = m.groups()
                n_pre += 1
                a = A[window_of(ts)]
                a["pre"] += 1
                if qfin == "0":
                    a["pq0"] += 1
                    if a["first_pq"] is None:
                        a["first_pq"] = (ts, int(ident))
                if kfin == "0":
                    a["pk0"] += 1
                if vfin == "0":
                    a["pv0"] += 1
                continue
            got = None
            m = PREOUT_FULL_RE.search(line)
            if m:
                (ts, tag, _q, ofin, qfin, kfin, vfin, omax, _oh,
                 _omed, ident) = m.groups()
                got = (ts, tag, ofin, qfin, kfin, vfin, omax, ident)
            else:
                m = PREOUT_SKIP_RE.search(line)
                if m:
                    (ts, tag, _q, ofin, qfin, kfin, vfin,
                     _ident) = m.groups()
                    got = (ts, tag, ofin, qfin, kfin, vfin, "SKIP",
                           _ident)
            if got:
                (ts, tag, ofin, qfin, kfin, vfin, omax, ident) = got
                n_pout += 1
                a = A[window_of(ts)]
                a["pout"] += 1
                a["tags"][tag.split()[0]] += 1
                if ofin == "0":
                    a["pof0"] += 1
                    if a["first_po"] is None:
                        a["first_po"] = (ts, int(ident), tag)
                if qfin == "0":
                    a["pqf0"] += 1
                if kfin == "0":
                    a["pkf0"] += 1
                if vfin == "0":
                    a["pvf0"] += 1
                if omax != "SKIP":
                    o = _f(omax)
                    if o == o:
                        a["omax"] = max(a["omax"], o)
                    else:
                        a["omax_nan"] += 1
                continue
            m = PFBL_RE.search(line)
            if m:
                (ts, i, _q, _sl, _cl, bt, ident) = m.groups()
                n_pf += 1
                cell = window_of(ts)
                a = A[cell]
                blocks = [int(x) for x in bt.split(",") if x.strip()]
                for b in blocks:
                    a["blocks"].add(b)
                    block_cells[(id_cache.get(int(ident), "?"), b)].add(cell)
                    step_hold[(int(ident), ts)][b].add(int(i))
                if a["first_blk"] is None and blocks:
                    a["first_blk"] = (ts, int(ident), blocks[:4])
                continue
            m = BTF_RE.search(line)
            if m:
                ts, i, _sl, bt, ident = m.groups()
                n_btf += 1
                cell = window_of(ts)
                a = A[cell]
                blocks = [int(x) for x in bt.split(",") if x.strip()]
                for b in blocks:
                    a["blocks"].add(b)
                    block_cells[(id_cache.get(int(ident), "?"), b)].add(cell)
                    step_hold[(int(ident), ts)][b].add(int(i))
                continue

    if n_chk == 0 and n_sto == 0 and n_pre == 0 and n_pout == 0:
        print("P277_JOIN_FAIL (no oracle lines -- overlay emission dead; "
              "inspect mount/import before any verdict)")
        return 3

    print(f"P277_INPUT decxchk={n_chk} storec={n_sto} "
          f"(sdiff_nan={nan_sdiff}) preq={n_pre} preout={n_pout} "
          f"pfbl={n_pf} btf={n_btf} "
          f"err={dict(errs)} "
          f"zsig_qfin0={zsig_qfin0} zsig_qfin1={zsig_qfin1} "
          f"zsig_skip={zsig_skip}")

    clean = [c["tag"] for c in cells if c.get("ok")]
    ref_dmax = max((A[t]["dmax"] for t in clean), default=0.0)
    ref_sdiff = max((A[t]["sdiff"] for t in clean), default=0.0)
    ref_omax = max((A[t]["omax"] for t in clean), default=0.0)

    print("P277_CELLS (preq=entry canary, preout=first-chunk oracle "
          "ofin/qfin, zq1=finite-query nan-walk victims, "
          "blocks=live block-set size):")
    for c in cells:
        t = c["tag"]
        a = A.get(t)
        if not a:
            cont = [x["tag"] for x in cells
                    if x["ts"] <= c["ts"] and c["ts_end"] <= x["ts_end"]
                    and x["tag"] != t]
            note = (f" (bracket inside {cont[0]}; burst-window overlap)"
                    if cont else "")
            print(f"  [{t} ok={c.get('ok')}] NO_DATA{note}")
            continue
        fpq = (f"first_pq={a['first_pq'][0]} id={a['first_pq'][1] % 100000}"
               if a["first_pq"] else "-")
        fpo = (f"first_po={a['first_po'][0]} tag={a['first_po'][2]}"
               if a["first_po"] else "-")
        print(
            f"  [{t} ok={c.get('ok')}] "
            f"preq={a['pre']} pq0={a['pq0']} {fpq} | "
            f"preout={a['pout']} tags={dict(a['tags'])} "
            f"pof0={a['pof0']} {fpo} omax={a['omax']:.6f} "
            f"omax_nan={a['omax_nan']} | "
            f"chk={a['chk']} dmax={a['dmax']:.6f} qfin0={a['qfin0']} "
            f"ofin0={a['ofin0']} zq0={a['zq0']} zq1={a['zq1']} | "
            f"sto={a['sto']} sdiff={a['sdiff']:.6f} "
            f"sdiff_nan={a['sdiff_nan']} kfin0={a['kfin0']} | "
            f"blocks={len(a['blocks'])}")

    print(f"P277_FLOORS clean_ref_dmax={ref_dmax:.6f} "
          f"clean_ref_sdiff={ref_sdiff:.6f} clean_ref_omax={ref_omax:.6f}")

    # ---- the ownership registry: DOUBLE_ALLOC census + block-set
    # intersections (r274 block-set law, now with holder evidence) --
    da: dict[tuple, list] = defaultdict(list)
    da_cells: dict[str, int] = defaultdict(int)
    for (ident, ts), holds in step_hold.items():
        for b, slots in holds.items():
            if len(slots) > 1:
                da[(b, ts)].append((ident % 100000, sorted(slots)))
                da_cells[window_of(ts)] += 1
    print("P277_REGISTRY:")
    print(f"  double_alloc_census n={len(da)} "
          f"(same id+second, one block under >1 request slot)")
    for (b, ts), ev in sorted(da.items(), key=lambda kv: kv[0][1]):
        print(f"    block={b} ts={ts} n_ids={len(ev)} "
              f"slots={sorted({s for _, ss in ev for s in ss})}")
    source_cells = {c["tag"] for c in cells
                    if not c.get("ok") and A.get(c["tag"], {}).get("kfin0")}
    print(f"  block_set_intersections (block seen in >1 cell; "
          f"sources={sorted(source_cells)}):")
    for (cache, b), cs in sorted(block_cells.items()):
        if len(cs) > 1:
            print(f"    cache=({cache}) block={b} cells={sorted(cs)}")

    print("P277_DECISION:")
    for c in cells:
        if c.get("ok"):
            continue
        t = c["tag"]
        a = A.get(t)
        if not a:
            print(f"  [{t}] NO_DATA (see registry note above)")
            continue
        if a["pof0"] and not (a["pqf0"] and a["pkf0"] and a["pvf0"]):
            arm = "PREFILL_COMPUTE_BIRTH (finite in-tensors, nan out " \
                  "on a no-pool-read first-chunk path)"
        elif a["pq0"]:
            arm = ("RESIDUAL_BIRTH (query nonfinite at prefill entry; "
                   "birth upstream of attention; first offender named)")
        elif a["omax"] > max(0.05, 10.0 * ref_omax) and not a["pof0"]:
            arm = "KERNEL_SKEW (prefill output deviates from SDPA ref)"
        elif da_cells.get(t, 0):
            arm = "DOUBLE_ALLOC (registry census fired in this cell's " \
                  "window: one block under >1 request slot, same id+second)"
        elif a["zq1"] and not a["pof0"]:
            arm = ("VICTIM_ONLY (finite-query nan-walks; poisoned pool "
                   "reads, not a source)")
        else:
            arm = ("OUTSIDE_INSTRUMENTED (all monitors clean; next "
                   "instrument: impl-caller residual hook)")
        print(f"  [{t}] {arm} omax={a['omax']:.6f} pof0={a['pof0']} "
              f"pq0={a['pq0']} zq1={a['zq1']} kfin0={a['kfin0']}")
    print("P277_JOIN_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
