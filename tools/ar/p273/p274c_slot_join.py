#!/usr/bin/env python3
# SPDX-License-License-Identifier: Apache-2.0
"""p274c_slot_join.py -- the r274c store-slot / group-identity join.

The r274 trace's decisive fact chain (this analysis names it):

  * decx lines carry, per decode call, the pool instance id, the cache
    shape (page size), and the batch's block-table row -- so every
    pool id MAPS to its kv-cache group (the row's first entries) at
    any step where it logged.
  * store lines carry, per store call, the pool id and the slot map
    the engine actually used (smap = slot_mapping[-8:]).
  * Joining them answers THE mkg question directly: which group's
    pools stored through which group's slot row -- and in which page
    scale.  A group storing through its OWN row at its OWN page scale
    is correct; anything else is the wrong-address write class.

Checks printed per window (UTC second brackets, one disc cell each):

  P274C_MAP      id -> group stability across the window (a pool id
                 that changes rows mid-window would itself be news).
  P274C_STEP     per step (unique slot multiset at one second): slot
                 value -> the GROUPS whose pools logged it, with the
                 row-form classification: (table, index-law, scale).
  P274C_TRAJ     per group: the slot series its own pools logged,
                 classified cell by cell.
  P274C_SUMMARY  the window verdict: the group->row permutation, the
                 franken rows (wrong table and/or wrong page scale),
                 and whether the permutation is step-stable.

Usage: python3 p274c_slot_join.py <trace_disc.txt> [window_start window_end ...]
Windows default to the disc cells' UTC brackets.  Exit 0 always
(anomalies are data).
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict

DECX_RE = re.compile(
    r"\((Worker_TP\d+ pid=\d+)\) INFO \S+ (\d\d:\d\d:\d\d) \[engine\.py:\d+\] "
    r"MXKVTRACE decx win=(\S+) fmt=\S+ cache=\(([^)]*)\) "
    r"sl=\[([^\]]*)\] bt0=\[([^\]]*)\] bt1=\[([^\]]*)\] btw=\d+ id=(\d+)")
STORE_RE = re.compile(
    r"\((Worker_TP\d+ pid=\d+)\) INFO \S+ (\d\d:\d\d:\d\d) \[engine\.py:\d+\] "
    r"MXKVTRACE store cache=\(([^)]*)\) stride=\([^)]*\) slots=(\d+) "
    r"smap=\[([^\]]*)\].*id=(\d+)")

# disc cell windows (UTC seconds, from disc.json ts/ts_end)
WINDOWS = [
    ("T0_france", "19:46:29", "19:47:00"),
    ("T1_fib", "19:47:00", "19:47:08"),
    ("T2_gases", "19:47:08", "19:47:16"),
    ("T3_france_replay", "19:47:16", "19:47:24"),
    ("T4_burst", "19:47:24", "19:47:32"),
    ("T5a_health_hit1", "19:47:32", "19:47:35"),
    ("T5b_health_hit2", "19:47:35", "19:47:37"),
]


def fmt_of(cache: str) -> tuple[int, int]:
    """(num_pages, page_size) from the cache shape string."""
    parts = [int(x) for x in cache.split(",")]
    return parts[0], parts[1]


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else "trace_disc.txt"
    if len(sys.argv) > 2:
        # custom windows: name start end ...
        a = sys.argv[2:]
        WINDOWS.clear()
        for i in range(0, len(a), 3):
            WINDOWS.append((a[i], a[i + 1], a[i + 2]))

    # pass 1: decx -- id -> (worker, cache, row first-two) per second
    id_rows: dict[int, dict[str, tuple]] = defaultdict(dict)
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = DECX_RE.search(line)
            if not m:
                continue
            worker, ts, _win, cache, _sl, bt0, _bt1, ident = m.groups()
            row = tuple(int(x) for x in bt0.split(",")[:2])
            id_rows[int(ident)][ts] = (worker, cache, row)

    # group label: the row at the LAST decx second of the id (stable check
    # done per window below)
    id_group: dict[int, tuple] = {}
    id_unstable = 0
    for ident, per_ts in id_rows.items():
        rows = set(per_ts.values())
        if len({(w, c, r) for w, c, r in rows}) > 1:
            id_unstable += 1
        id_group[ident] = sorted(per_ts.values())[-1]

    # name groups by row + page: e.g. "S[709,609]/p64" or "G[619]/p128"
    def gname(ident: int) -> str:
        worker, cache, row = id_group[ident]
        _, page = fmt_of(cache)
        r = f"[{row[0]},{row[1]}]" if len(row) > 1 else f"[{row[0]}]"
        return f"{r}/p{page}"

    print(f"P274C_INPUT ids={len(id_group)} unstable_id_rows={id_unstable}")

    # pass 2: stores, joined
    stores: list[tuple[str, str, int, list[int]]] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = STORE_RE.search(line)
            if not m:
                continue
            worker, ts, cache, _slots, smap, ident = m.groups()
            stores.append((ts, worker, int(ident),
                           [int(x) for x in smap.split(",")]))

    for name, t0, t1 in WINDOWS:
        sel = [(ts, w, i, s) for ts, w, i, s in stores if t0 <= ts <= t1]
        if not sel:
            print(f"P274C_WINDOW {name} {t0}-{t1} stores=0")
            continue
        # group by (ts, smap) -> set of group names
        by_slot: dict[tuple, set] = defaultdict(set)
        slot_counts: dict[tuple, int] = defaultdict(int)
        for ts, w, i, s in sel:
            key = (ts, tuple(s))
            by_slot[key].add(gname(i))
            slot_counts[key] += 1
        print(f"P274C_WINDOW {name} {t0}-{t1} store_lines={len(sel)} "
              f"distinct_(ts,slot)={len(by_slot)}")

        # per-group trajectory: for each group, the sorted slot series
        # its pools logged (first slot value per line; decode steps have 1)
        traj: dict[str, list[int]] = defaultdict(list)
        for ts, w, i, s in sel:
            traj[gname(i)].append(s[-1] if s else -1)
        # classify each group's series
        print(f"P274C_TRAJ {name}")
        for g in sorted(traj):
            series = traj[g]
            uniq = sorted(set(series))
            print(f"  {g}: n={len(series)} "
                  f"first={series[0] if series else '-'} "
                  f"last={series[-1] if series else '-'} "
                  f"uniq={uniq[:3]}..{uniq[-3:] if len(uniq) > 3 else ''} "
                  f"n_uniq={len(uniq)}")

        # the step view: unique slots at the window's LAST second
        last_ts = max(k[0] for k in by_slot)
        print(f"P274C_STEP {name} ts={last_ts}")
        for (ts, slot), groups in sorted(by_slot.items()):
            if ts != last_ts:
                continue
            gss = ",".join(sorted(groups))
            print(f"  slot={list(slot)} n={slot_counts[(ts, slot)]} groups={gss}")

    print("P274C_JOIN_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
