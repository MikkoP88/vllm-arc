#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""p274_trace_join.py -- the r274 close-out analyzer: join the banked
disc cells against the banked MXKVTRACE lines and NAME the wrong
metadata value on the RED cells.

Inputs are the r274 leg's banked artifacts:
  - disc.json   (p274_mkg_disc.py): cells with ts/ts_end brackets (UTC,
    second resolution -- the rig clock) + ok/lp_nan/len flags
  - trace file  (trace_disc.txt = grep MXKVTRACE serve.log; the lines
    keep their original INFO timestamps)

Windows: each cell brackets the trace lines fired during its request
(+- --grace seconds, default 1 -- boundary prefill of the next
request is the only overlap source at this resolution).

Detectors (the r271 RED classes translated to trace signatures):
  OUT_OF_RANGE_BT   a decx bt row value > the pool's max written block
                    (+margin) or negative -- decode walked past the
                    written prefix into never-written/0xFF territory
                    = the 400-nan class (store smap is last-8-truncated,
                    so the range check is the provable form of the
                    never-written test; smax bounds it lawfully)
  ROUTE_CACHE_MISMATCH  a slide-route id (win=1024) whose cache shows
                    the glob page (128) or vice versa -- the r268c
                    pool-cross class
  ROUTE_MISMATCH    one id flipping win= or cache= across the leg
  FMT_FLIP          a decx fmt != the expected lane fmt
  SEQ_ANOMALY       within a cell, a (id,row) seq_lens value that is
                    non-increasing or jumps >3 -- a stale seq_lens
                    read (the graph-replay refresh class)
  ROUTE_MAP         the leg's per-id map (win/cache/fmt/n_decx) --
                    T0's rows are the reference; per-cell decx counts
                    are printed for the T0-vs-RED comparison

Usage: python3 p274_trace_join.py <disc.json> <trace_disc.txt>
       [--fmt mxk8v4] [--grace 1] [--margin 2]
Exit 0 = joined (anomalies are DATA, printed + counted in the
P274_JOIN_OK line); exit 3 = harness failure (no trace lines, no
parseable cells) -- no verdict may be drawn from a failed join.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict

TRACE_RE = re.compile(
    r"(?:\((\w+) pid=(\d+)\) )?INFO \d\d-\d\d (\d\d:\d\d:\d\d) "
    r"\[engine\.py:\d+\] MXKVTRACE (\w+) (.*)")
FIELD_RE = re.compile(r"(\w+)=(\[[^\]]*\]|\([^)]*\)|\S+)")
INTS_RE = re.compile(r"-?\d+")


def hms(t: str) -> int:
    h, m, s = (int(x) for x in t.split(":"))
    return h * 3600 + m * 60 + s


def parse_fields(rest: str) -> dict:
    return {k: v for k, v in FIELD_RE.findall(rest)}


def ints_of(v: str) -> list:
    return [int(x) for x in INTS_RE.findall(v)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("disc_json")
    ap.add_argument("trace")
    ap.add_argument("--fmt", default="mxk8v4")
    ap.add_argument("--grace", type=int, default=1)
    ap.add_argument("--margin", type=int, default=2)
    args = ap.parse_args()

    with open(args.disc_json, encoding="utf-8") as fh:
        doc = json.load(fh)
    cells = [c for c in doc.get("cells", []) if c.get("ts") and c.get("ts_end")]
    if not cells:
        print("P274_JOIN_FAIL (no cells with ts/ts_end brackets)")
        return 3

    events = []  # (sec, tag, fields, raw)
    n_lines = 0
    with open(args.trace, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = TRACE_RE.search(line)
            if not m:
                continue
            n_lines += 1
            events.append((hms(m.group(3)), m.group(4),
                           parse_fields(m.group(5)), line.rstrip()))
    if not events:
        print("P274_JOIN_FAIL (no parseable MXKVTRACE lines)")
        return 3

    # ---- leg-level pools: id -> route/cache/fmt + written bound ---- #
    pools: dict = defaultdict(lambda: {"win": set(), "cache": set(),
                                       "fmt": set(), "smax": -1,
                                       "page": None, "n_decx": 0,
                                       "n_store": 0})
    for sec, tag, f, _ in events:
        pid = f.get("id")
        if pid is None:
            continue
        p = pools[pid]
        if tag == "store":
            p["n_store"] += 1
            p["smax"] = max(p["smax"], ints_of(f.get("smax", "-1") or "-1")[0]
                            if f.get("smax") else -1)
            if "cache" in f:
                p["cache"].add(f["cache"])
                pg = ints_of(f["cache"])
                if len(pg) >= 2:
                    p["page"] = pg[1]
            if "bs_from_shape1" in f and p["page"] is None:
                p["page"] = ints_of(f["bs_from_shape1"])[0]

    anomalies: list[str] = []
    max_block = {pid: (p["smax"] // p["page"]) if p["page"] else -1
                 for pid, p in pools.items()}

    # ---- per-cell windows ---- #
    print(f"== CELLS (windows +-{args.grace}s)")
    last_sl: dict = {}
    no_store_flagged: set = set()
    for c in sorted(cells, key=lambda c: c["ts"]):
        lo = hms(c["ts"]) - args.grace
        hi = hms(c["ts_end"]) + args.grace
        win = [e for e in events if lo <= e[0] <= hi]
        n_decx = n_store = 0
        cell_anom = 0
        for sec, tag, f, raw in win:
            pid = f.get("id")
            if pid is None:
                continue
            if tag == "store":
                n_store += 1
                continue
            if tag != "decx":
                continue
            n_decx += 1
            pools[pid]["n_decx"] += 1
            if pid in pools and "win" in f:
                pools[pid]["win"].add(f["win"])
            fmt = f.get("fmt")
            if fmt and fmt != args.fmt:
                anomalies.append(f"FMT_FLIP ts_cell={c['ts']} id={pid} fmt={fmt}")
                cell_anom += 1
            pg = ints_of(f.get("cache", "")) if "cache" in f else []
            if len(pg) >= 2:
                pools[pid]["cache"].add(f["cache"])
                if pools[pid]["page"] is None:
                    pools[pid]["page"] = pg[1]
            # OUT_OF_RANGE_BT (the provable never-written form); a decx
            # id with NO store lines this leg = a pool that decodes but
            # never stored = foreign-pool read, its own anomaly class
            if pid not in max_block or not pools[pid]["n_store"]:
                if pid not in no_store_flagged:
                    no_store_flagged.add(pid)
                    anomalies.append(
                        f"DECX_NO_STORE ts={sec//3600:02d}:{sec//60%60:02d}:{sec%60:02d} "
                        f"cell={c['ts']} id={pid} (decodes a pool with zero "
                        f"store lines this leg = foreign-pool read)")
                    cell_anom += 1
                continue
            for bk in ("bt0", "bt1"):
                for v in ints_of(f.get(bk, "") or ""):
                    mb = max_block[pid]
                    if v < 0 or v > mb + args.margin:
                        anomalies.append(
                            f"OUT_OF_RANGE_BT ts={sec//3600:02d}:{sec//60%60:02d}:{sec%60:02d} "
                            f"cell={c['ts']} id={pid} {bk}={v} max_written_block={mb}")
                        cell_anom += 1
            # SEQ_ANOMALY per (id,row) inside the cell
            for row, v in enumerate(ints_of(f.get("sl", "") or "")):
                k = (c["ts"], pid, row)
                if k in last_sl and not (last_sl[k] < v <= last_sl[k] + 3):
                    anomalies.append(
                        f"SEQ_ANOMALY ts={sec//3600:02d}:{sec//60%60:02d}:{sec%60:02d} "
                        f"cell={c['ts']} id={pid} row={row} "
                        f"sl {last_sl[k]} -> {v}")
                    cell_anom += 1
                last_sl[k] = v
        flag = "RED" if (not c["ok"] or c.get("lp_nan", 0) > 0
                         or c.get("len", 0) == 0) else "CLEAN"
        print(f"  [{c['tag']}] ts={c['ts']}..{c['ts_end']} {flag} "
              f"decx={n_decx} store={n_store} cell_anom={cell_anom}")

    # leg-level: win/cache must be constant per id (n_decx is final now)
    print("== ROUTE_MAP + LEG CHECKS")
    for pid, p in sorted(pools.items(), key=lambda kv: sorted(kv[1]["win"] or [""])[0]):
        print(f"  id={pid} win={'|'.join(sorted(p['win'])) or '?'} "
              f"cache={'|'.join(sorted(p['cache'])) or '?'} page={p['page']} "
              f"smax={p['smax']} n_decx={p['n_decx']}")
        if len(p["win"]) > 1:
            anomalies.append(f"ROUTE_MISMATCH id={pid} win flipped {sorted(p['win'])}")
        if len(p["cache"]) > 1:
            anomalies.append(f"ROUTE_MISMATCH id={pid} cache flipped {sorted(p['cache'])}")
        if p["win"] and p["page"]:
            w = sorted(p["win"])[0]
            pg = p["page"]
            # the slide route pages 64, the glob route pages 128 (r268c shapes)
            if w != "None" and pg != 64:
                anomalies.append(
                    f"ROUTE_CACHE_MISMATCH id={pid} win={w} on page={pg} "
                    "(slide route must ride the 64-page pool)")
            if w == "None" and pg != 128:
                anomalies.append(
                    f"ROUTE_CACHE_MISMATCH id={pid} win=None on page={pg} "
                    "(glob route must ride the 128-page pool)")

    print("== ANOMALIES" if anomalies else "== ANOMALIES (none)")
    for a in anomalies:
        print(f"  {a}")
    uniq = sorted(set(anomalies))
    print(f"P274_JOIN_OK lines={n_lines} cells={len(cells)} "
          f"anomalies={len(anomalies)} classes={[a.split()[0] for a in uniq]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
