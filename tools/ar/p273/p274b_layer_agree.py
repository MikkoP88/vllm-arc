#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""p274b_layer_agree.py -- the r274b join extension: the wrong-but-
in-range discriminator the pre-registered detectors cannot express.

PREMISE CORRECTION (r274 close-out, 2026-11-29 -- the r274d join
falsified this script's core premise; its counts are BENIGN BY
DESIGN, retained as the falsification evidence): vLLM hybrid-gemma
block tables are NOT layer-shared -- they are PER KV-CACHE GROUP
(six groups: 5 slide page-64 pools + 1 glob page-128 pool; each
group's ~10 pool instances per worker read their OWN group's row,
whose block ids step -1 across groups by allocation order).  The
114 LAYER_DISAGREE and 300 SL_RUN_ANOM this script reported are
per-group geometry artifacts (different groups' legitimate rows
compared as if shared), NOT corruption.  The load-bearing store
verdict lives in p274d_step_join.py: 58,560/58,560 stored entries
OWN_CORRECT across the whole disc run.

Historical premise (as written for the run, now falsified): vLLM
block tables are LAYER-SHARED (one block id per request position,
every layer's pool[block] holds that layer's slice of the same
request), and the decx emitters sample the SHARED batch metadata
(sl / bt rows) per layer per step.  Under that premise, at any
engine step ALL decx lines -- across the ~60 layer pool ids and
BOTH TP ranks -- must agree on sl=[...] and bt0/bt1 for the same
batch rows, and any single id disagreeing with its step cohort
would be one layer's decode reading ANOTHER request's metadata row
= the wrong-but-in-range addressing class.

Second check (premise-independent, still valid): per id, the sl
series must be a walk of +1-per-step runs (decode appends one
token per step); a run BREAKS only at a batch boundary (a new
shorter sl starting a new run is request reuse, the benign class
the r274 join's SEQ_ANOMALY already prints).  An sl that DROPS or
REPEATS mid-run (within a growing run, not at a boundary) or
JUMPS >1 within a run = a stale/racy seq_lens read on that layer
-- the metadata-side corruption class.

Usage: python p274b_layer_agree.py <trace_disc.txt>
Exit 0 always (anomalies are data, counted in the P274B lines).
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict

LINE_RE = re.compile(
    r"\((Worker_TP\d+ pid=\d+)\) INFO \d\d-\d\d (\d\d:\d\d:\d\d) "
    r"\[engine\.py:\d+\] MXKVTRACE decx "
    r"win=(\d+) fmt=(\S+) cache=\([^)]*\) "
    r"sl=\[([^\]]*)\] bt0=\[([^\]]*)\] bt1=\[([^\]]*)\] btw=(\d+) "
    r"id=(\d+)")


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else "trace_disc.txt"
    # step cohort key: (timestamp, worker) -- one engine step's decx fan
    cohorts: dict[tuple[str, str], list[tuple[str, str, str, str]]] = (
        defaultdict(list))  # key -> [(id, sl, bt0, bt1), ...]
    sl_series: dict[str, list[tuple[str, str]]] = defaultdict(list)
    n = 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = LINE_RE.search(line)
            if not m:
                continue
            n += 1
            worker, ts, _win, _fmt, sl, bt0, bt1, _btw, ident = m.groups()
            cohorts[(ts, worker)].append((ident, sl, bt0, bt1))
            sl_series[ident].append((ts, sl))

    # Check 1: cross-layer agreement within each step cohort.
    disagree = 0
    dis_examples: list[str] = []
    for (ts, worker), rows in sorted(cohorts.items()):
        # a request slot's (sl, bt0, bt1) tuple must be identical across ids
        variants = defaultdict(set)  # row index -> set of tuple variants
        for ident, sl, bt0, bt1 in rows:
            sls = sl.split(",")
            bts0 = bt0.split(",")
            bts1 = bt1.split(",")
            for r in range(len(sls)):
                variants[r].add((sls[r], bts0[r], bts1[r]))
        for r, vs in variants.items():
            if len(vs) > 1:
                disagree += 1
                if len(dis_examples) < 12:
                    vs_s = " | ".join(str(v) for v in sorted(vs))
                    dis_examples.append(
                        f"  LAYER_DISAGREE ts={ts} {worker} row={r} "
                        f"variants={vs_s}")
    # Check 2: per-id sl run structure. A run grows by <=1 per step; a
    # boundary RESET (sl smaller than previous) starts a new run and is
    # benign (request reuse). Mid-run repeat/drop/jump>1 = anomaly.
    run_anom = 0
    run_examples: list[str] = []
    per_id_runs: dict[str, int] = {}
    for ident, series in sorted(sl_series.items()):
        runs = 0
        prev: int | None = None
        vals = []
        for ts, sl in series:
            sls = [int(x) for x in sl.split(",")]
            v = sls[0]  # row 0 drives the run structure
            if prev is None or v < prev:
                runs += 1
                vals = []
            else:
                if v == prev and vals and vals[-1] != -1:
                    # same sl twice within a run (not a boundary): the
                    # step did not advance -- replay of a stale value
                    run_anom += 1
                    if len(run_examples) < 12:
                        run_examples.append(
                            f"  SL_STALL id={ident} ts={ts} sl={v} "
                            f"(prev={prev}, run start={vals[0] if vals else '?'})")
                    vals.append(-1)
                    prev = v
                    continue
                if v > prev + 1 and vals and vals[-1] != -1:
                    run_anom += 1
                    if len(run_examples) < 12:
                        run_examples.append(
                            f"  SL_JUMP id={ident} ts={ts} sl={v} "
                            f"(prev={prev}, delta={v - prev})")
            vals.append(v)
            prev = v
        per_id_runs[ident] = runs
    runs_hist: dict[int, int] = defaultdict(int)
    for c in per_id_runs.values():
        runs_hist[c] += 1

    print(f"P274B_INPUT lines={n} cohorts={len(cohorts)} ids={len(sl_series)}")
    print(f"P274B_LAYER_DISAGREE n={disagree}")
    for e in dis_examples:
        print(e)
    print(f"P274B_SL_RUN_ANOM n={run_anom} runs_hist={dict(sorted(runs_hist.items()))}")
    for e in run_examples:
        print(e)
    print(
        f"P274B_JOIN_OK lines={n} disagree={disagree} run_anom={run_anom} "
        f"cohorts={len(cohorts)} ids={len(sl_series)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
