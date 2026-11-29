#!/usr/bin/env python3
# SPDX-License-Identifier-Identifier: Apache-2.0
"""p274d_step_join.py -- the r274d per-step store/decx join: names WHICH
pool stored through WHICH address at every step, against that pool's
own row, page, and position.

Pairing law (vLLM V1: the KV write precedes the attention call; the
r274 trace proves it -- backward pairing produced 35k off-by-one
offset anomalies, zero correct): within one step of one pool, the
store line (_store_kv) fires BEFORE that step's decx line
(_decode_attention entry).  EVERY store pairs FORWARD with the id's
next decx, which carries that same step's seq_lens and the request's
block-table row.  Exact position: p = sl-1 (seq_lens counts the
token being stored).  The one exception: a request's FINAL decode
token has no forward partner (next decx belongs to the next step) --
consumed at its own last decx like every other token; orphans arise
only at skipped-decx boundaries (warmup), which this v2 drops.

v2 CORRECTIONS (v1's three artifact classes, each falsified by raw
line checks this window):
  * multi-request steps misrouted: v1's step branch paired only
    slots==1; the T4 burst's slots=2 joint decode steps ([france
    slot, fib slot]) fell into the prefill branch and were classified
    against request-0's row -> the IDX_SWAP/OFF_ANOM/FOREIGN
    "pre_" populations.  All raw pairs decompose as BOTH requests'
    own-row correct positions (fib crossing 709*64+63 -> 609*64+0;
    france crossing into its real block 614).
  * window-boundary spill: v1 used closed windows; the :24 burst
    lines landed in T3.  v2 windows are half-open ENGINE phases.
  * up-jump run-break hole: v1 broke runs only on sl0 DOWN-jumps;
    warmup small->max-batch up-jumps mispaired.  v2 breaks on ANY
    non-continuation (len change, or any sl != prev+1 / compaction).
Prompt-length ground truth (corrected assignment; v1's summary note
inverted fib/gases): warmup-small 3; health 34 (T5a+T5b); gases 37
(T2); france 40 (T0/T3/T4a); fib 41 (T1/T4a) -- first-decode sl
{4-skipped, 35 x2, 38, 41 x3, 42 x2} -- every disc request page-0.

NEW FACT the join now tracks: block-table row buffers carry STALE
entries beyond the live block count (T4 france: bt0[1]=622 stale
junk until the crossing step made it 614; 515/516 tail junk; zeros
after unallocated entries).  P274D_ROW1_CHANGE prints every
row[1] stale->real transition.

Step shapes handled (a store's slots = the STEP's whole token set:
decode tokens first, then the arriving prefill's tokens):
  slots == len(sls)      joint decode, per-request k: smap-visible
                         entry k <-> sls[k]-1, rows[k]
  slots > len(sls)       MIXED step (decodes + a new request's
                         prefill in one step): visible decode
                         entries classify per-request; the visible
                         prefill tail is DEFERRED to the new
                         request's first decx row (bt1)
  break + slots == sls[0]-1   SOLO prefill (the whole prompt in one
                         chunk) <-> rows[new_index]
  skipped: sl0 > 4096 (warmup max-batch class) and ts < cutoff;
           multi-chunk prefills -> MULTI_CHUNK_UNCLASS (none in the
           disc cells; warmup guard)

Classification per stored token (position p, pool page, request row):
  expected = row[p//page]*page + p%page
  OWN_CORRECT / OWN_ROW_IDX_SWAP / OWN_ROW_SCALE_MIX (64<->128) /
  FOREIGN_BLOCK / OWN_ROW_OFF_ANOM / PAGE_TAIL (p//page beyond the
  visible 4 entries -- warmup max-batch decode only).

Usage: python3 p274d_step_join.py <trace_disc.txt>
Exit 0 always (anomalies are data).
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict

DECX_RE = re.compile(
    r"\((Worker_TP\d+ pid=\d+)\) INFO \S+ (\d\d:\d\d:\d\d) \[engine\.py:\d+\] "
    r"MXKVTRACE decx win=\S+ fmt=\S+ cache=\(([^)]*)\) "
    r"sl=\[([^\]]*)\] bt0=\[([^\]]*)\] bt1=\[([^\]]*)\] btw=\d+ id=(\d+)")
STORE_RE = re.compile(
    r"\((Worker_TP\d+ pid=\d+)\) INFO \S+ (\d\d:\d\d:\d\d) \[engine\.py:\d+\] "
    r"MXKVTRACE store cache=\(([^)]*)\) stride=\([^)]*\) slots=(\d+) "
    r"smap=\[([^\]]*)\] smax=(-?\d+).*id=(\d+)")

# disc-cell engine-phase windows, half-open [start, end): the warmup
# interlock runs INSIDE T0's HTTP window (T0 wall 31.48s; france's
# first decx 19:46:53), so the phases are engine time, not ts/ts_end.
WARMUP_TS_CUT = "19:46:50"      # everything earlier = warmup stages
WINDOWS = [
    ("T0_france", "19:46:53", "19:47:00"),
    ("T1_fib", "19:47:00", "19:47:08"),
    ("T2_gases", "19:47:08", "19:47:16"),
    ("T3_france_replay", "19:47:16", "19:47:24"),
    ("T4_burst", "19:47:24", "19:47:32"),
    ("T5a_health_hit1", "19:47:32", "19:47:35"),
    ("T5b_health_hit2", "19:47:35", "19:47:38"),
]


def page_of(cache: str) -> int:
    return int(cache.split(",")[1])


def window_of(ts: str) -> str:
    for n, a, b in WINDOWS:
        if a <= ts < b:
            return n
    return "outside"


def parse_row(src: str) -> list:
    rr = [int(x) for x in src.split(",") if x.strip()]
    rr += [None] * (4 - len(rr))
    return rr


def classify(slot: int, p: int, page: int, row: list) -> tuple[str, str]:
    if p // page >= len(row) or row[p // page] is None:
        return "PAGE_TAIL", f"p={p} blk={slot // page}"
    expected = row[p // page] * page + p % page
    if slot == expected:
        return "OWN_CORRECT", ""
    blk = slot // page
    if blk in row:
        j = row.index(blk)
        if slot % page == p % page:
            return "OWN_ROW_IDX_SWAP", (
                f"row[{j}]={row[j]}@{page} (want row[{p // page}]="
                f"{row[p // page]})")
        return "OWN_ROW_OFF_ANOM", f"blk={blk} off={slot % page} (p%page={p % page})"
    other = 128 if page == 64 else 64
    for j, r in enumerate(row):
        if r is not None and slot == r * other + p % other:
            return "OWN_ROW_SCALE_MIX", (
                f"row[{j}]={r}@{other} (pool page {page}, want "
                f"row[{p // page}]={row[p // page]}@{page})")
    return "FOREIGN_BLOCK", f"blk={blk} off={slot % page} row={row[:4]}"


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else "trace_disc.txt"

    events: dict[tuple, list] = defaultdict(list)
    n_decx = n_store = 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = DECX_RE.search(line)
            if m:
                worker, ts, cache, sl, bt0, bt1, ident = m.groups()
                events[(worker, int(ident))].append(
                    ("decx", ts, [int(x) for x in sl.split(",") if x.strip()],
                     [parse_row(bt0), parse_row(bt1)], page_of(cache)))
                n_decx += 1
                continue
            m = STORE_RE.search(line)
            if m:
                worker, ts, cache, slots, smap, smax, ident = m.groups()
                events[(worker, int(ident))].append(
                    ("store", ts, page_of(cache), int(slots),
                     [int(x) for x in smap.split(",") if x.strip()],
                     int(smax)))
                n_store += 1

    print(f"P274D_INPUT decx={n_decx} store={n_store} ids={len(events)}")

    dec_hist: dict[str, int] = defaultdict(int)      # decode classes
    pre_hist: dict[str, int] = defaultdict(int)      # prefill classes
    # window -> class -> n   (decode and prefill merged, prefixed)
    cls_win: dict[str, dict[str, int]] = defaultdict(
        lambda: defaultdict(int))
    examples: dict[str, list[str]] = defaultdict(list)
    first_sl_hist: dict[int, int] = defaultdict(int)
    # (window, first_sl) -> worker -> group(row0[0]) -> row[:2]
    run_rows: dict[tuple, dict[str, dict[int, tuple]]] = defaultdict(dict)
    skipped_warmup = skipped_max = smax_viol = unpaired_tail = 0
    mixed_invis_dec = multi_chunk = defer_unconsumed = defer_mismatch = 0
    row1_changes: list[str] = []

    def note(cls: str, why: str, ev: str, window: str):
        (dec_hist if ev == "dec" else pre_hist)[cls] += 1
        cls_win[window][ev + ":" + cls] += 1
        if cls != "OWN_CORRECT" and len(examples[ev + ":" + cls]) < 10:
            examples[ev + ":" + cls].append(why)

    for (worker, ident), evs in events.items():
        prev_sls: list | None = None
        pending: list = []
        hold: dict | None = None     # deferred prefill tail of a mixed step
        row1_prev: int | None = None
        for ev in evs:
            if ev[0] == "store":
                _, ts, spage, sslots, smap, smax = ev
                if ts < WARMUP_TS_CUT:
                    skipped_warmup += 1
                    continue
                if smax < max(smap):
                    smax_viol += 1
                pending.append(ev)
                continue

            # decx
            _, ts, sls, rows, dpage = ev
            if (sls and sls[0] > 4096) or ts < WARMUP_TS_CUT:
                skipped_max += 1
                pending = []
                prev_sls = None
                hold = None
                continue
            window = window_of(ts)

            # exact continuation: same count and every sl grew by +1
            cont = prev_sls is not None and len(sls) == len(prev_sls) and all(
                sls[k] == prev_sls[k] + 1 for k in range(len(sls)))
            run_break = not cont
            # per-index continuation (compaction moves a request to 0)
            idx_cont = [
                (prev_sls is not None and any(
                    sls[k] == prev_sls[j] + 1 for j in range(len(prev_sls))))
                for k in range(len(sls))]
            new_idx = [k for k in range(len(sls)) if not idx_cont[k]]

            # consume a deferred mixed-step prefill tail at the new
            # request's first decx: its row is rows[new_idx[0]]
            if hold is not None and new_idx:
                k = new_idx[0]
                if k < len(rows) and rows[k][0] is not None:
                    n_pref, tail, hts = hold["n"], hold["tail"], hold["ts"]
                    if k != hold["k"]:
                        defer_mismatch += 1
                    base = max(0, n_pref - len(tail))
                    for i, sv in enumerate(tail):
                        c, why = classify(sv, base + i, dpage, rows[k])
                        why = (f"{worker[-4:]} id={ident % 100000} ts={hts} "
                               f"deferred n_pref={n_pref} pos={base + i} "
                               f"slot={sv} {why}")
                        note(c, why, "pre", window_of(hts))
                else:
                    defer_unconsumed += 1
                hold = None

            # row[1] stale->real transition tracker (row buffer junk)
            r1 = rows[0][1] if rows[0][1] is not None else None
            if r1 is not None and r1 != row1_prev:
                p0 = sls[0] - 1 if sls else -1
                row1_changes.append(
                    f"{worker[-4:]} id={ident % 100000} ts={ts} win={window} "
                    f"sl0={sls[0] if sls else '-'} p0={p0} "
                    f"row1 {row1_prev} -> {r1}")
                row1_prev = r1

            # first-decode bookkeeping at the break
            if run_break:
                for k in new_idx:
                    first_sl_hist[sls[k]] += 1
                    g = rows[k][0]
                    run_rows.setdefault((window, sls[k]), {}).setdefault(
                        worker[-4:], {})[g] = tuple(rows[k][:2])

            # classify pending stores.  CO-PENDING LAW (the probe
            # proved it): a pure-prefill step logs no decx, and the
            # store precedes its own step's decx -- so at a new
            # request's FIRST decx the pending pair is always
            # [prefill store, first-decode store], both correct and
            # both classifiable.  Only the LAST pending store belongs
            # to THIS decx's step; earlier ones are earlier steps of
            # this same batch.
            for si, st in enumerate(pending):
                _, sts, spage, sslots, smap, smax = st
                last = si == len(pending) - 1
                if not last:
                    if sslots > 1:
                        # earlier pure-prefill step of the new request
                        if run_break and new_idx and len(new_idx) == 1:
                            k = new_idx[0]
                            base = max(0, sslots - len(smap))
                            for i2, sv in enumerate(smap):
                                c, why = classify(sv, base + i2, spage,
                                                  rows[k])
                                why = (f"{worker[-4:]} "
                                       f"id={ident % 100000} ts={sts} "
                                       f"solo-pre n={sslots} "
                                       f"pos={base + i2} slot={sv} {why}")
                                note(c, why, "pre", window_of(sts))
                        else:
                            multi_chunk += 1
                    else:
                        unpaired_tail += 1  # prior-step orphan
                    continue

                # LAST store: this decx's own step
                n_pref = sslots - len(sls) if sslots > len(sls) else 0
                if n_pref == 0:
                    # joint decode: visible entry k <-> request k
                    for k, sv in enumerate(smap):
                        if k >= len(sls):
                            break
                        p = sls[k] - 1
                        c, why = classify(sv, p, spage, rows[k])
                        why = (f"{worker[-4:]} id={ident % 100000} "
                               f"ts={sts} dec k={k} sl={sls[k]} p={p} "
                               f"slot={sv} {why}")
                        note(c, why, "dec", window_of(sts))
                else:
                    # mixed step: decode tokens first, prefill tail
                    n_dec_vis = max(0, len(smap) - min(8, n_pref))
                    for k in range(min(n_dec_vis, len(sls))):
                        p = sls[k] - 1
                        c, why = classify(smap[k], p, spage, rows[k])
                        why = (f"{worker[-4:]} id={ident % 100000} "
                               f"ts={sts} mixed-dec k={k} sl={sls[k]} "
                               f"p={p} slot={smap[k]} {why}")
                        note(c, why, "dec", window_of(sts))
                    mixed_invis_dec += max(0, len(sls) - n_dec_vis)
                    tail = smap[len(smap) - min(8, n_pref):]
                    if hold is not None:
                        defer_unconsumed += 1
                    hold = {"n": n_pref, "tail": list(tail), "ts": sts,
                            "k": len(sls)}
            pending = []
            prev_sls = sls

    print(f"P274D_SKIPPED warmup_ts={skipped_warmup} maxdec={skipped_max}")
    print(f"P274D_FIRST_DECODE_SL_HIST {dict(sorted(first_sl_hist.items()))}")
    print(f"P274D_DECODE_CLASSES {dict(sorted(dec_hist.items()))}")
    print(f"P274D_PREFILL_CLASSES {dict(sorted(pre_hist.items()))}")
    print(f"P274D_MIXED_INVISIBLE_DECODE {mixed_invis_dec} "
          f"UNPAIRED_TAIL {unpaired_tail} MULTI_CHUNK {multi_chunk} "
          f"DEFER_UNCONSUMED {defer_unconsumed} "
          f"DEFER_MISMATCH {defer_mismatch} SMAX_VIOL {smax_viol}")
    print("P274D_RUN_ROWS (window, first_sl) -> worker -> group -> row[:2]:")
    for k in sorted(run_rows, key=lambda x: (x[0], x[1])):
        print(f"  {k} {run_rows[k]}")
    print("P274D_WINDOW_CLASSES:")
    for wname, _a, _b in WINDOWS:
        gg = cls_win.get(wname)
        if not gg:
            continue
        print(f"  [{wname}] {dict(sorted(gg.items()))}")
    for c, exs in sorted(examples.items()):
        print(f"P274D_EXAMPLES {c}")
        for e in exs:
            print(f"  {e}")
    print("P274D_ROW1_CHANGES (stale row-buffer entry -> real allocation):")
    for e in row1_changes[:40]:
        print(f"  {e}")
    print("P274D_JOIN_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
