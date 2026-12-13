#!/usr/bin/env python3
"""r425_w14_bootgap_census.py -- the W14 boot log-silence census.

THE QUESTION: how long can a HEALTHY W14 boot stay silent?  The r425
close-out convicted a new hang class -- the W14 workers waited forever in
the MTP draft-model weight load after an xe blitter engine reset -- and the
CLEAN recipe only noticed it when its 840 s health budget expired.  A boot
stall fast-fail needs a silence threshold that NO healthy boot ever
crosses; this census derives it from the banked posture logs instead of a
guess.

Each `serve_posture_before.log` under the rig's /root/build/logs/w14_restore_*
is the full posture log of ONE boot (the restore copies it before restarting
the container).  A boot is COMPLETE when it logged "Application startup
complete"; the request-serving lines after that marker are idle-dependent
and are not part of the boot.

Reads (override with ARC_W14_LOG_GLOB):
    /root/build/logs/w14_restore_*/serve_posture_before.log

Prints one row per log and a summary.  Exit 0 always (a census reports; it
does not gate).
"""
from __future__ import annotations

import glob
import os
import re
import sys

# the vLLM log stamp "12-13 14:59:30"; NOT a bare HH:MM:SS -- the oneCCL
# lines ("2026:12:07-00:08:01:") would match as 26:12:07 and wrap the day
TS = re.compile(r"\b(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)\b")
DONE_MARK = "Application startup complete"


def _secs(match: re.Match[str]) -> int:
    _, _, h, m, s = (int(g) for g in match.groups())
    return h * 3600 + m * 60 + s


def _clean(line: str, width: int = 104) -> str:
    return line[:width].encode("ascii", "replace").decode("ascii")


def scan(path: str) -> dict:
    """One posture log -> its boot timeline facts."""
    row = {
        "path": path,
        "first": None,
        "boot_s": None,
        "max_gap": 0,
        "gap_lo": "",
        "gap_hi": "",
        "complete": False,
        "last": "",
        "points": 0,
    }
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            lines = handle.read().split("\n")
    except OSError:
        row["error"] = "unreadable"
        return row
    pts: list[tuple[int, str]] = []
    prev = None
    done = False
    for line in lines:
        if DONE_MARK in line:  # the uvicorn marker carries no timestamp
            done = True
            break
        match = TS.search(line[:44])
        if not match:
            continue
        t = _secs(match)
        if prev is not None and t < prev - 3600:  # midnight wrap
            t += 86400
        prev = t
        pts.append((t, line))
    if not pts:
        return row
    row["first"] = pts[0][0]
    row["complete"] = done
    row["last"] = _clean(pts[-1][1])
    row["points"] = len(pts)
    if done:
        row["boot_s"] = pts[-1][0] - pts[0][0]
    for (t0, l0), (t1, l1) in zip(pts, pts[1:]):
        gap = t1 - t0
        if gap > row["max_gap"]:
            row["max_gap"] = gap
            row["gap_lo"] = _clean(l0)
            row["gap_hi"] = _clean(l1)
    return row


def hms(secs: int | None) -> str:
    if secs is None:
        return "--:--:--"
    secs %= 86400
    return "{:02d}:{:02d}:{:02d}".format(secs // 3600, secs % 3600 // 60, secs % 60)


def main() -> int:
    pattern = os.environ.get(
        "ARC_W14_LOG_GLOB",
        "/root/build/logs/w14_restore_*/serve_posture_before.log",
    )
    paths = sorted(glob.glob(pattern))
    rows = [scan(p) for p in paths]
    complete = [r for r in rows if r["complete"]]
    hung = [r for r in rows if r["first"] is not None and not r["complete"]]
    print("W14_BOOTGAP logs={} complete={} incomplete={} unreadable={}".format(
        len(rows), len(complete), len(hung),
        sum(1 for r in rows if r.get("error"))))
    top = sorted(complete, key=lambda r: -r["max_gap"])[:8]
    print("--- the 8 largest INTRA-BOOT silences among COMPLETE boots")
    for r in top:
        print("GAP {:>4}s boot={:>4}s first={} {}".format(
            r["max_gap"], r["boot_s"] or 0, hms(r["first"]),
            os.path.basename(os.path.dirname(r["path"]))))
        print("      after: {}".format(r["gap_lo"]))
        print("      before: {}".format(r["gap_hi"]))
    if complete:
        boots = sorted(r["boot_s"] or 0 for r in complete)
        gaps = sorted(r["max_gap"] for r in complete)
        print("--- COMPLETE boots: n={} boot_s min={} median={} max={}".format(
            len(complete), boots[0], boots[len(boots) // 2], boots[-1]))
        print("--- per-boot max silence: median={} p90={} max={}".format(
            gaps[len(gaps) // 2], gaps[int(len(gaps) * 0.9)], gaps[-1]))
        for band in (120, 240, 300, 420, 600):
            n = sum(1 for g in gaps if g >= band)
            print("BAND >= {:>3}s: {} of {} healthy boots".format(band, n, len(gaps)))
    print("--- INCOMPLETE boots (never logged the startup marker): {}".format(
        len(hung)))
    for r in hung[-6:]:
        print("INC first={} last_line={} {}".format(
            hms(r["first"]), r["last"][:90],
            os.path.basename(os.path.dirname(r["path"]))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
