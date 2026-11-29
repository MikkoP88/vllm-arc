#!/usr/bin/env python3
# SPDX-License-Identifier-Identifier: Apache-2.0
"""p276_join.py -- the r276 close-out join: decxchk/storec oracle lines
x disc cells -> the DECISION-TREE verdict per RED cell.

Inputs (the r276 leg's banked artifacts):
  - disc.json (p274_mkg_disc.py): cells with ok/ts/ts_end brackets
  - trace file (trace_disc.txt = grep MXKVTRACE serve.log)

Windows: each cell's HTTP bracket [ts, ts_end) -- second resolution.
The warmup interlock rides INSIDE T0's HTTP window (r274 bank fact);
its decxchk lines are fresh-pool reference-class and land in T0's
aggregate harmlessly.

Aggregates per cell: decxchk count, max dmax (shipping-vs-byte-law-
oracle), max hmed, per-lane counts, qfin=0 / ofin=0 counts (the
nonfinite monitor, with the first offender's pool id + cache), storec
count, max sdiff (pool-bytes-vs-raw readback), kfin=0 counts, ERR
counts per emitter.

DECISION TREE (r276's whole point -- read straight off the bank):
  ref floors = the CLEAN cells' own maxima (T0 / T4a_fib / T5b)
  STORE_CONTENT   sdiff_max > max(0.10, 3x ref_sdiff)   -- the store
                  chain wrote wrong BYTES at the right addresses
  READ_PATH       dmax_max  > max(0.05, 10x ref_dmax)   -- the
                  shipping decode disagrees with the byte-law
                  oracle over the SAME pool rows
  NONFINITE       qfin=0 / ofin=0 anywhere in the cell  -- the
                  monitor names the pool id (layer) locus
  OUTSIDE_LANE    all clean on a RED cell               -- the
                  corruption is upstream/downstream of the per-call
                  MX attention lane (next instrument: hidden-state
                  sweep)
Printed per cell, never gated -- the banked raw numbers are the
evidence; the tree arms are the close-out reading.

Usage: python3 p276_join.py <disc.json> <trace_disc.txt>
Exit 0 always (anomalies are data; exit 3 = harness failure: no
cells or no oracle lines -- no verdict may be drawn).
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict

DECXCHK_RE = re.compile(
    r"INFO \S+ (\d\d:\d\d:\d\d) \[engine\.py:\d+\] MXKVTRACE decxchk "
    r"lane=(\S+) fmt=\S+ q=(\d+) sl=\[[^\]]*\] "
    r"dmax=([\d.]+) hworst=(-?\d+) hmed=([\d.]+) oskip=(\d+) "
    r"qfin=(\d) ofin=(\d) id=(\d+)")
STOREC_RE = re.compile(
    r"INFO \S+ (\d\d:\d\d:\d\d) \[engine\.py:\d+\] MXKVTRACE storec "
    r"fmt=\S+ n=(\d+) sdiff=([\d.]+) kfin=(\d) cache=\(([^)]*)\) "
    r"id=(\d+)")
ERR_RE = re.compile(
    r"INFO \S+ (\d\d:\d\d:\d\d) \[engine\.py:\d+\] "
    r"MXKVTRACE (decxchk|storec) (.*ERR=)")
DECX_RE = re.compile(
    r"INFO \S+ (\d\d:\d\d:\d\d) \[engine\.py:\d+\] MXKVTRACE decx "
    r"win=\S+ fmt=\S+ cache=\(([^)]*)\) "
    r"sl=\[[^\]]*\] bt0=\[[^\]]*\] .* id=(\d+)")


def main() -> int:
    if len(sys.argv) != 3:
        print("P276_JOIN_FAIL usage: p276_join.py <disc.json> <trace>")
        return 3
    disc_path, trace_path = sys.argv[1], sys.argv[2]

    with open(disc_path, encoding="utf-8") as fh:
        disc = json.load(fh)
    cells = [c for c in disc.get("cells", []) if c.get("ts") and c.get("ts_end")]
    if not cells:
        print("P276_JOIN_FAIL (no cells with ts/ts_end)")
        return 3

    def window_of(ts: str) -> str:
        for c in cells:
            if c["ts"] <= ts < c["ts_end"]:
                return c["tag"]
        # the last cell's tail (second-resolution rounding)
        last = cells[-1]
        if last["ts_end"] == ts:
            return last["tag"]
        return "outside"

    # id -> cache shape (from decx lines) for the nonfinite locus report
    id_cache: dict[int, str] = {}

    n_chk = n_sto = 0
    errs: dict[str, int] = defaultdict(int)
    # cell -> aggregates
    A: dict[str, dict] = defaultdict(lambda: {
        "chk": 0, "dmax": 0.0, "hmed": 0.0, "nat": 0, "tri": 0,
        "qfin0": 0, "ofin0": 0, "first_q": None, "first_o": None,
        "sto": 0, "sdiff": 0.0, "kfin0": 0, "first_k": None,
    })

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
                (ts, lane, _q, dmax, _hw, hmed, _os,
                 qfin, ofin, ident) = m.groups()
                n_chk += 1
                a = A[window_of(ts)]
                a["chk"] += 1
                a["dmax"] = max(a["dmax"], float(dmax))
                a["hmed"] = max(a["hmed"], float(hmed))
                a["nat" if lane == "nat" else "tri"] += 1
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
                a["sdiff"] = max(a["sdiff"], float(sdiff))
                if kfin == "0":
                    a["kfin0"] += 1
                    if a["first_k"] is None:
                        a["first_k"] = (ts, int(ident))

    if n_chk == 0 and n_sto == 0:
        print("P276_JOIN_FAIL (no decxchk/storec lines -- overlay "
              "emission dead; inspect mount/import before any verdict)")
        return 3

    print(f"P276_INPUT decxchk={n_chk} storec={n_sto} "
          f"err_decxchk={errs.get('decxchk', 0)} "
          f"err_storec={errs.get('storec', 0)}")

    clean = [c["tag"] for c in cells if c.get("ok")]
    ref_dmax = max((A[t]["dmax"] for t in clean), default=0.0)
    ref_sdiff = max((A[t]["sdiff"] for t in clean), default=0.0)

    print("P276_CELLS (chk=dmax count, dmax=shipping-vs-oracle, "
          "sdiff=pool-vs-raw):")
    for c in cells:
        t = c["tag"]
        a = A.get(t)
        if not a:
            print(f"  [{t} ok={c.get('ok')}] NO ORACLE LINES")
            continue
        fq = (f"first_q={a['first_q'][0]} id={a['first_q'][1] % 100000} "
              f"cache={id_cache.get(a['first_q'][1], '?')}"
              if a["first_q"] else "-")
        fo = (f"first_o={a['first_o'][0]} id={a['first_o'][1] % 100000} "
              f"cache={id_cache.get(a['first_o'][1], '?')}"
              if a["first_o"] else "-")
        print(f"  [{t} ok={c.get('ok')}] chk={a['chk']} "
              f"dmax={a['dmax']:.6f} hmed={a['hmed']:.6f} "
              f"nat={a['nat']} tri={a['tri']} qfin0={a['qfin0']} "
              f"ofin0={a['ofin0']} {fq} {fo} | sto={a['sto']} "
              f"sdiff={a['sdiff']:.6f} kfin0={a['kfin0']}")

    print(f"P276_FLOORS clean_ref_dmax={ref_dmax:.6f} "
          f"clean_ref_sdiff={ref_sdiff:.6f}")
    print("P276_DECISION:")
    for c in cells:
        if c.get("ok"):
            continue
        t = c["tag"]
        a = A.get(t)
        if not a:
            print(f"  [{t}] NO_DATA")
            continue
        if a["sdiff"] > max(0.10, 3.0 * ref_sdiff):
            arm = "STORE_CONTENT (bytes wrong at right addresses)"
        elif a["dmax"] > max(0.05, 10.0 * ref_dmax):
            arm = "READ_PATH (shipping disagrees with byte-law oracle)"
        elif a["qfin0"] or a["ofin0"] or a["kfin0"]:
            arm = ("NONFINITE_LOCUS (monitor fired; first offender "
                   "named above)")
        else:
            arm = ("OUTSIDE_PERCALL_LANE (store+decode+content all "
                   "clean per-call; hunt moves upstream/downstream)")
        print(f"  [{t}] {arm} dmax={a['dmax']:.6f} sdiff={a['sdiff']:.6f}")
    print("P276_JOIN_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
